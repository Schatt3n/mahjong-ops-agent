"""微信外发交付与托管群传输适配器模块。

本模块从 ``scripts/agent_runtime_app.py`` 拆离而来，集中承载：
- 托管群与派生私聊传输适配器（``WechatyGroupMessenger``，含看板三层防线审查）；
- 延迟批次外发交付（``deliver_delayed_wechaty_reply``）；
- 崩溃/中断恢复后的安全幂等交付（``deliver_recovered_agent_result``）；
- 入站队列外发回调交付（``deliver_queued_channel_reply``）与受控表情包补发；
- Puppet 运行期等待回执投递（``deliver_runtime_wait``）。

通过传入宿主应用模块 ``app_mod`` 读取可被测试 ``monkeypatch`` 的适配器请求与策略回调，
在不改变任何既有单测契约的前提下完成模块分层。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import time
from datetime import datetime
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import unquote

from ..customer_visible_contract import customer_visible_text_contract_violations
from ..customer_visible_review import customer_visible_content_review_approved
from ..domains.context_builders.sticker_rag import resolve_sticker_index_db_path, resolve_sticker_pack_id
from ..domains.group_friend_evolution import get_group_room_role
from ..input_aggregation import (
    NATIVE_CASUAL_QUIET_MODE,
    PrivateInputScopeError,
    aggregate_pending_input_batch,
)
from ..domains.full_table_notice import FULL_TABLE_NOTICE_TASK_TYPE
from ..group_chat.board_engine import EMPTY_BOARD_TEXT
from ..group_chat.late_arrival_delivery import LATE_ARRIVAL_DELIVERY_TYPES
from ..group_chat.projections import board_registration_facts, public_group_game_summary
from ..group_chat.smoke_confirmation import SMOKE_DELIVERY_TYPES
from ..group_chat.table_condition_delivery import TABLE_CONDITION_DELIVERY_TYPES
from ..group_chat.table_departure_delivery import TABLE_DEPARTURE_FOLLOW_UP, TableDepartureFollowUpNeedsOwner
from ..group_chat.waiting_match_delivery import WAITING_MATCH_NOTICE_TASK_TYPE
from ..hooks import HookEvent
from ..budget import TokenBudget
from ..models import (
    AgentAction,
    AgentRuntimeResult,
    ConversationRole,
    PendingInputBatch,
    PendingInputBatchStatus,
    UserMessage,
    now,
)
from ..runtime import AgentRuntime, CUSTOMER_EXECUTION_FAILURE_REPLY
from ..group_chat import BoardPublicationError
from ..scheduled_tasks import ScheduledTaskDeferred

BRIDGE_BINDING_FIELDS = (
    "agent_wechat_account",
    "agent_wechat_revision",
    "agent_wechat_setup_hash",
)


def deliver_casual_sticker_if_selected(
    app_mod: Any,
    runtime: AgentRuntime,
    *,
    conversation_id: str,
    recipient_id: str,
    trace_id: str,
    raw_payload: dict[str, Any],
    explicit_sticker_id: str = "",
    target_type: str = "direct",
) -> None:
    """在私聊（闲聊/主业务）或托管群暖场文字回复确认送达后，受控补发经白名单与冷却校验的收藏表情。"""
    if not recipient_id or not app_mod.env_bool("MAHJONG_WECHATY_CASUAL_STICKER_RAG_ENABLED", True):
        return
    sticker_id = str(explicit_sticker_id or "").strip()
    if not sticker_id and target_type == "direct":
        for turn in reversed(runtime.store.recent_turns(conversation_id, limit=20)):
            if turn.role == ConversationRole.ASSISTANT and turn.trace_id == trace_id:
                candidate = turn.metadata.get("sticker_id")
                if isinstance(candidate, str) and candidate.strip():
                    sticker_id = candidate.strip()
                break
    if not sticker_id or not app_mod.CASUAL_STICKER_COOLDOWN.can_send(conversation_id):
        return
    # 独立原生适配器（channel == "agent-wechat"）严禁附带备用桥接的 account/revision 字段，
    # 否则 control.mjs 会直接按跨传输变更拦截为 HTTP 409。
    if hasattr(app_mod, "wechat_reply_binding"):
        binding = {k: v for k, v in (app_mod.wechat_reply_binding(raw_payload) or {}).items() if v}
    elif raw_payload.get("channel") == "agent-wechat" or raw_payload.get("platform_name") != "agent-wechat":
        binding = {}
    else:
        binding = {key: raw_payload.get(key) for key in BRIDGE_BINDING_FIELDS if raw_payload.get(key)}
    primary = os.getenv("MAHJONG_AGENT_WECHAT_ACCOUNT", "").strip()
    pack_id = resolve_sticker_pack_id(resolve_sticker_index_db_path(), sticker_id)
    # 适配 control.mjs requireManualMediaEnvelope 对 source_trace_id 的正则校验（^[A-Za-z0-9_-]{8,128}$），
    # 严禁拼入冒号等非法字符，否则会被 8793 控制面直接拒成 HTTP 400（逐字符过滤避免破坏语义边界）。
    raw_chars = [ch if (ch.isascii() and (ch.isalnum() or ch in "_-")) else "_" for ch in str(trace_id or "")]
    safe_trace = "_".join(part for part in "".join(raw_chars).split("_") if part)
    if len(safe_trace) < 4:
        safe_trace = f"sticker_{safe_trace or 'auto'}"
    sticker_trace_id = f"{safe_trace[:118]}_sticker"
    try:
        resp, status = app_mod.wechat_console_bridge(
            "/send-sticker",
            payload={
                "to": recipient_id,
                "target_type": target_type,
                "exact_target": True,
                "source_trace_id": sticker_trace_id,
                "sticker_id": sticker_id,
                **({"pack_id": pack_id} if pack_id else {}),
                **binding,
                **({"agent_wechat_primary_account": primary} if binding and primary else {}),
            },
            timeout_seconds=15.0,
        )
        ok = status == 200 and resp.get("ok") is True and not resp.get("suppressed")
        if ok:
            app_mod.CASUAL_STICKER_COOLDOWN.mark_sent(conversation_id)
        trace_payload: dict[str, Any] = {
            "sticker_id": sticker_id,
            "target_type": target_type,
            "ok": ok,
            "status": status,
        }
        if not ok and isinstance(resp, dict):
            if resp.get("error"):
                trace_payload["error"] = str(resp.get("error"))[:160]
            if resp.get("message"):
                trace_payload["message"] = str(resp.get("message"))[:160]
        runtime.trace_recorder.record(
            trace_id,
            "agent_wechat_casual_sticker_delivered",
            trace_payload,
            level="INFO" if ok else "WARN",
        )
    except Exception as exc:
        runtime.trace_recorder.record(
            trace_id,
            "agent_wechat_casual_sticker_failed",
            {"sticker_id": sticker_id, "target_type": target_type, "error_type": type(exc).__name__, "error": str(exc)},
            level="WARN",
        )


def deliver_queued_channel_reply(app_mod: Any, runtime: AgentRuntime, observation: dict) -> None:
    """调用适配器既有外发审查边界；响应丢失后用同一源消息重试交接。"""
    evidence = observation["payload"]
    reply = evidence["deferred_reply"]
    attempts = reply.get("attempts", 0) + 1
    route_reply = app_mod._channel_reply_for_delivery(evidence["route_result"])
    submitted_text = (
        route_reply.get("scoped_group_reply", {}).get("text")
        if observation["is_room"]
        else route_reply.get("agent_result", {}).get("final_reply")
    )
    rejection = {}
    receipt = {}
    runtime.trace_recorder.record(observation["trace_id"], "agent_wechat_ingress_reply_started", {})
    try:
        result = app_mod.request_local_json(
            "/deliver-ingress-reply",
            payload={
                "payload": evidence["raw_payload"],
                "result": {
                    "ok": True,
                    "trace_id": observation["trace_id"],
                    "channel": observation["channel"],
                    "route_result": route_reply,
                },
            },
            timeout_seconds=app_mod.env_float("MAHJONG_AGENT_WECHAT_DEFERRED_REPLY_TIMEOUT_SECONDS", 90.0),
        )
        state = result.get("delivery_state")
        if result.get("ok") is not True or not isinstance(state, str) or state not in {
            "accepted", "failed", "needs_review", "withheld", "cancelled", "skipped",
            "already_delivered", "owner_already_replied", "not_applicable",
        }:
            raise RuntimeError("agent-wechat did not acknowledge deferred delivery")
        if state == "accepted" and isinstance(result.get("message_id"), str) and result["message_id"]:
            receipt = {"message_id": result["message_id"]}
    except (OSError, ValueError, RuntimeError) as exc:
        if isinstance(exc, HTTPError) and exc.code in {400, 413}:
            state = "withheld"
            rejection = {"reason": "adapter_rejected_callback", "http_status": exc.code}
        else:
            reply.update(attempts=attempts, retry_at=time.time() + min(60, 2 ** min(6, attempts)))
            runtime.store.upsert_channel_observation(observation)
            runtime.trace_recorder.record(
                observation["trace_id"],
                "agent_wechat_ingress_reply_retry_scheduled",
                {"attempts": attempts, "error_type": type(exc).__name__},
            )
            return
    if submitted_text and state in {"accepted", "already_delivered", "needs_review"}:
        receipt["text"] = submitted_text.strip()
    evidence["deferred_reply"] = {"delivery_state": state, "attempts": attempts, **rejection, **receipt}
    observation["route_mode"] = reply["final_route_mode"]
    runtime.store.upsert_channel_observation(observation)
    if state in {"accepted", "already_delivered"}:
        conversation_id, trace_id = observation["conversation_id"], observation["trace_id"]
        if observation["is_room"] or app_mod._confirm_delivered_private_game_offer(
            runtime,
            evidence["route_result"].get("agent_result") or {},
            conversation_id=conversation_id,
            sender_id=observation["sender_id"],
            trace_id=trace_id,
            text=submitted_text or "",
            has_platform_receipt=bool(state == "accepted" and receipt.get("message_id") and submitted_text),
        ) is False:
            runtime.store.mark_assistant_reply_delivered(conversation_id, trace_id=trace_id)
        if state == "accepted" and not observation["is_room"]:
            app_mod._schedule_customer_memory_consolidation(
                runtime,
                conversation_id=conversation_id,
                customer_id=observation["sender_id"],
            )
            agent_result_payload = evidence.get("route_result", {}).get("agent_result")
            explicit_sticker = (
                str(agent_result_payload.get("sticker_id") or "").strip()
                if isinstance(agent_result_payload, dict)
                else ""
            )
            app_mod._deliver_casual_sticker_if_selected(
                runtime,
                conversation_id=conversation_id,
                recipient_id=str(observation.get("sender_id") or "").strip(),
                trace_id=trace_id,
                raw_payload=evidence.get("raw_payload") if isinstance(evidence.get("raw_payload"), dict) else {},
                explicit_sticker_id=explicit_sticker,
                target_type="direct",
            )
            app_mod.CASUAL_STICKER_COOLDOWN.record_turn(conversation_id)
        elif state == "accepted" and observation["is_room"]:
            scoped_payload = evidence.get("route_result", {}).get("scoped_group_reply")
            group_sticker = (
                str(scoped_payload.get("sticker_id") or "").strip()
                if isinstance(scoped_payload, dict)
                else ""
            )
            group_room_id = (
                str(scoped_payload.get("room_id") or "").strip()
                if isinstance(scoped_payload, dict)
                else ""
            ) or str(observation.get("room_id") or "").strip()
            reply_text = str(
                receipt.get("text")
                or (scoped_payload.get("text") if isinstance(scoped_payload, dict) else "")
                or ""
            ).strip()
            reply_msg_id = str(receipt.get("message_id") or "").strip()
            if group_room_id and reply_text and hasattr(runtime.store, "upsert_channel_observation"):
                runtime.store.upsert_channel_observation({
                    "channel": str(observation.get("channel") or "agent-wechat"),
                    "source_message_id": f"agent_group_reply:{reply_msg_id or trace_id}",
                    "conversation_id": conversation_id,
                    "room_id": group_room_id,
                    "room_topic": str(observation.get("room_topic") or ""),
                    "sender_id": "agent_self",
                    "sender_name": "我",
                    "text": reply_text,
                    "message_type": "7",
                    "is_room": True,
                    "self_message": True,
                    "route_status": "sent",
                    "route_mode": "agent_reply",
                    "route_reason": "group_agent_reply_sent",
                    "received_at": now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
                })
                room_role_cfg = get_group_room_role(app_mod._group_room_roles_path(runtime), group_room_id)
                if room_role_cfg.get("evolution_enabled"):
                    ctx_before = app_mod._recent_public_group_messages_for_banter(
                        runtime=runtime,
                        room_id=group_room_id,
                        conversation_id=conversation_id,
                        current_source_message_id=f"agent_group_reply:{reply_msg_id or trace_id}",
                        limit=8,
                    )
                    app_mod.GROUP_FRIEND_EVOLUTION.record_agent_group_reply(
                        room_id=group_room_id,
                        room_name=str(observation.get("room_topic") or room_role_cfg.get("room_name") or ""),
                        reply_text=reply_text,
                        context_messages=ctx_before,
                    )
            if group_sticker and group_room_id:
                app_mod._deliver_casual_sticker_if_selected(
                    runtime,
                    conversation_id=conversation_id,
                    recipient_id=group_room_id,
                    trace_id=trace_id,
                    raw_payload=evidence.get("raw_payload") if isinstance(evidence.get("raw_payload"), dict) else {},
                    explicit_sticker_id=group_sticker,
                    target_type="group",
                )
            app_mod.CASUAL_STICKER_COOLDOWN.record_turn(conversation_id)
    runtime.trace_recorder.record(
        observation["trace_id"],
        "agent_wechat_ingress_reply_completed",
        {"delivery_state": state, **rejection, **receipt},
    )


class BaseWechatyGroupMessenger:
    """Wechaty 传输适配器基类，显式声明房间策略和桥接开关，依赖由宿主 ``_app_module`` 提供。"""

    _app_module: Any = None

    def __init__(self, runtime: AgentRuntime, *, publication_guard=None, suppress_group_reply: bool = False) -> None:
        """绑定同一运行时的权限和交付审计，不在适配器内打开外发开关。"""
        self.runtime = runtime
        self.store = runtime.store
        self.publication_guard = publication_guard
        self.suppress_group_reply = suppress_group_reply
        self._confirmed_group_replies: set[tuple[str, str]] = set()

    def confirmed_group_reply_id(self, room_id: str, message_id: str) -> bool:
        """核对本次适配器实例确实收到的平台群回复编号，临时返回值不能用于后续引用。"""
        return (room_id, message_id) in self._confirmed_group_replies

    def send_group_message(self, room_id: str, text: str, *, metadata: dict | None = None) -> str:
        """按群策略发送；看板受阻交由调度延期，不能用假回执清除持久任务。"""
        app_mod = self._app_module
        if self.suppress_group_reply and (metadata or {}).get("message_type") != "game_board":
            return self._suppressed_id(
                target=room_id,
                text=text,
                target_type="room",
                reason="group_reply_controlled_separately",
                metadata=metadata,
            )
        policy = self.store.get_group_room_policy(room_id)
        details = metadata or {}
        if room_id.startswith("bridge:"):
            _, encoded_account, platform_room = room_id.split(":", 2)
            setup = app_mod.agent_wechat_setup() or {}
            permitted = (
                setup.get("account") == unquote(encoded_account)
                and setup.get("rooms", {}).get(platform_room) == "managed"
                and details.get("message_type") == "agent_reply"
                and bool(details.get("source_message_id"))
                and details.get("agent_wechat_account") == setup["account"]
                and details.get("agent_wechat_revision") == setup["revision"]
                and app_mod.bridge_group_reply_after_authorization(setup, platform_room, details)
                and any(row["id"] == platform_room and row.get("auto_reply") is True for row in setup["selections"])
            )
        else:
            permitted = policy is not None and policy.outbound_enabled
        if policy is None or not policy.managed or not permitted:
            return self._suppressed_id(
                target=room_id,
                text=text,
                target_type="room",
                reason="managed_room_outbound_disabled",
                metadata=metadata,
            )
        if (metadata or {}).get("message_type") == "game_board" and not policy.board_enabled:
            return self._suppressed_id(
                target=room_id,
                text=text,
                target_type="room",
                reason="managed_room_board_disabled",
                metadata=metadata,
            )
        return self._send(
            target=room_id,
            text=text,
            target_type="room",
            metadata=metadata,
        )

    def send_private_message(self, external_user_id: str, text: str, *, metadata: dict | None = None) -> str:
        """定向业务通知必须绑定受控房间、稳定交付键及精确收件人。"""
        details = metadata or {}
        origin_room_id = str(details.get("origin_room_id") or "").strip()
        message_type = details.get("message_type")
        exact_notice = message_type == FULL_TABLE_NOTICE_TASK_TYPE or message_type in (
            LATE_ARRIVAL_DELIVERY_TYPES | SMOKE_DELIVERY_TYPES | TABLE_CONDITION_DELIVERY_TYPES
            | {WAITING_MATCH_NOTICE_TASK_TYPE, TABLE_DEPARTURE_FOLLOW_UP}
        )
        notice_key = "full_table_notice" if message_type == FULL_TABLE_NOTICE_TASK_TYPE else message_type
        if message_type == TABLE_DEPARTURE_FOLLOW_UP and self.publication_guard is None:
            raise RuntimeError("table departure follow-up requires revalidation of its delivery claim")
        if exact_notice and (not origin_room_id or not details.get("draft_id")):
            raise RuntimeError(f"{notice_key.replace('_', ' ')} requires an authorized origin room and stable delivery key")
        if origin_room_id:
            policy = self.store.get_group_room_policy(origin_room_id)
            if exact_notice and (policy is None or (not policy.board_enabled and message_type != TABLE_DEPARTURE_FOLLOW_UP)):
                raise ScheduledTaskDeferred(f"{notice_key}_room_paused")
            if policy is not None and (not policy.managed or not policy.outbound_enabled):
                return self._suppressed_id(
                    target=external_user_id,
                    text=text,
                    target_type="contact",
                    reason="origin_managed_room_outbound_disabled",
                    metadata=metadata,
                )
        return self._send(
            target=external_user_id,
            text=text,
            target_type="contact",
            metadata=metadata,
        )

    def _send(self, *, target: str, text: str, target_type: str, metadata: dict | None) -> str:
        """校验桥接开关并发送；看板网络失败须上抛，重试沿用持久业务锚点。"""
        app_mod = self._app_module
        trace_id = str((metadata or {}).get("trace_id") or f"trace_group_send_{secrets.token_hex(6)}")
        origin_room = target if target_type == "room" else str((metadata or {}).get("origin_room_id") or "").strip()
        scoped_bridge = origin_room.startswith("bridge:")
        message_type = (metadata or {}).get("message_type")
        exact_notice = (
            target_type == "contact"
            and (
                message_type == FULL_TABLE_NOTICE_TASK_TYPE
                or message_type in (
                    LATE_ARRIVAL_DELIVERY_TYPES | SMOKE_DELIVERY_TYPES | TABLE_CONDITION_DELIVERY_TYPES
                    | {WAITING_MATCH_NOTICE_TASK_TYPE, TABLE_DEPARTURE_FOLLOW_UP}
                )
            )
        )
        notice_key = "full_table_notice" if message_type == FULL_TABLE_NOTICE_TASK_TYPE else message_type

        def room_paused() -> bool:
            """群定时任务和派生私聊沿用同一份托管限制。"""
            return bool(origin_room) and not scoped_bridge and app_mod.agent_wechat_group_managed_paused(origin_room)

        if room_paused():
            return self._suppressed_id(
                target=target,
                text=text,
                target_type=target_type,
                reason="group_permission_observe_only",
                metadata=metadata,
            )
        delivery_id = secrets.token_hex(16)
        outbound = {
            "delivery_id": delivery_id,
            "target_type": target_type,
            "text": text,
            "metadata": dict(metadata or {}),
        }
        try:
            health = app_mod.request_local_json(
                "/health",
                timeout_seconds=app_mod.env_float("MAHJONG_WECHATY_OUTBOUND_TIMEOUT_SECONDS", 3.0),
            )
            if exact_notice and (scoped_bridge or "agent-wechat" in (health.get("adapter"), health.get("transport"))):
                if message_type == TABLE_DEPARTURE_FOLLOW_UP:
                    raise TableDepartureFollowUpNeedsOwner("table_departure_follow_up_native_proactive_unsupported")
                raise ScheduledTaskDeferred(f"{notice_key}_native_proactive_unsupported")
            if scoped_bridge and health.get("transport") != "agent-wechat":
                return self._suppressed_id(
                    target=target,
                    text=text,
                    target_type=target_type,
                    reason="bridge_account_transport_mismatch",
                    metadata=metadata,
                    delivery_id=delivery_id,
                )
            if not bool(health.get("send_channel_enabled")) or not bool(health.get("auto_send_reply")):
                return self._suppressed_id(
                    target=target,
                    text=text,
                    target_type=target_type,
                    reason="wechaty_outbound_switch_disabled",
                    metadata=metadata,
                    delivery_id=delivery_id,
                )
            if (metadata or {}).get("message_type") == "game_board":
                self._review_group_board(target, text, metadata=dict(metadata or {}), trace_id=trace_id)
                policy = self.store.get_group_room_policy(target)
                if policy is None or not policy.managed or not policy.board_enabled or not policy.outbound_enabled:
                    return self._suppressed_id(
                        target=target,
                        text=text,
                        target_type=target_type,
                        reason="managed_room_outbound_disabled",
                        metadata=metadata,
                        delivery_id=delivery_id,
                    )
                if self.publication_guard is not None:
                    self.publication_guard()
            if room_paused():
                return self._suppressed_id(
                    target=target,
                    text=text,
                    target_type=target_type,
                    reason="group_permission_observe_only",
                    metadata=metadata,
                    delivery_id=delivery_id,
                )
            if exact_notice and self.publication_guard is not None:
                recipient = self.publication_guard()
                if (
                    recipient is None
                    or recipient.external_user_id != target
                    or recipient.private_conversation_id != (metadata or {}).get("conversation_id")
                ):
                    raise ScheduledTaskDeferred(f"{notice_key}_recipient_changed")
            self.runtime.trace_recorder.record(trace_id, "managed_group_outbound_started", outbound)
            response = app_mod.request_local_json(
                "/send",
                payload={
                    "to": target.split(":", 2)[2] if scoped_bridge and target_type == "room" else target,
                    "target_type": target_type,
                    "text": text,
                    "source": "managed_group_domain",
                    "source_trace_id": (metadata or {}).get("draft_id") if exact_notice else trace_id,
                    **({"exact_target": True} if exact_notice else {}),
                    **{key: value for key, value in (metadata or {}).items() if key != "trace_id"},
                },
                timeout_seconds=app_mod.env_float("MAHJONG_WECHATY_OUTBOUND_TIMEOUT_SECONDS", 5.0),
            )
        except (HTTPError, URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            return self._suppressed_id(
                target=target,
                text=text,
                target_type=target_type,
                reason="wechaty_outbound_request_failed",
                metadata={**dict(metadata or {}), "error_type": type(exc).__name__, "error": str(exc)},
                delivery_id=delivery_id,
            )
        if not bool(response.get("ok")):
            return self._suppressed_id(
                target=target,
                text=text,
                target_type=target_type,
                reason="wechaty_outbound_rejected",
                metadata={**dict(metadata or {}), "bridge_response": response},
                delivery_id=delivery_id,
            )
        if response.get("suppressed") is True:
            return self._suppressed_id(
                target=target,
                text=text,
                target_type=target_type,
                reason=str(response.get("reason") or "wechaty_outbound_suppressed"),
                metadata=metadata,
                delivery_id=delivery_id,
            )
        platform_identifier = response.get("message_id") or response.get("external_message_id")
        platform_message_id = str(platform_identifier or "")
        message_id = platform_message_id or str(response.get("source_message_id") or "")
        if exact_notice:
            label = notice_key.replace("_", " ")
            if response.get("delivery_uncertain") or response.get("send_state") in {"queued", "pending", "sending", "needs_review"}:
                raise RuntimeError(f"{label} bridge has not confirmed delivery")
            if response.get("contact_id") != target:
                raise RuntimeError(f"{label} bridge did not confirm the exact recipient")
            if not message_id and response.get("deduplicated") is True:
                message_id = str((metadata or {}).get("draft_id") or "")
            if not message_id:
                raise RuntimeError(f"{label} bridge acknowledged no delivery identity")
        if not message_id and (metadata or {}).get("message_type") == "game_board":
            if response.get("deduplicated") is True or response.get("reference_pending") is True:
                message_id = str((metadata or {}).get("source_message_id") or "")
            if not message_id:
                raise BoardPublicationError("group board bridge acknowledged no delivery identity")
        if (
            target_type == "room"
            and (metadata or {}).get("message_type") == "agent_reply"
            and isinstance(platform_identifier, str)
            and platform_identifier.strip()
            and not response.get("delivery_uncertain")
            and not response.get("reference_pending")
            and response.get("send_state") in (None, "", "sent", "accepted", "delivered")
            and response.get("room_id") in (None, target.split(":", 2)[2] if scoped_bridge else target)
        ):
            self._confirmed_group_replies.add((target, platform_message_id))
        message_id = message_id or f"wechaty_out_{secrets.token_hex(8)}"
        self.runtime.trace_recorder.record(
            trace_id,
            "managed_group_outbound_delivered",
            {
                **outbound,
                "target": target,
                "message_id": message_id,
                "platform_message_id": platform_message_id,
            },
        )
        return message_id

    def _review_group_board(
        self, room_id: str, text: str, *, metadata: dict, trace_id: str, conversation_id: str | None = None,
    ) -> None:
        """只向统一审查器投影公开看板事实，再执行确定性末端过滤。"""
        sensitive_rules = self._board_sensitive_rules(text)
        if sensitive_rules:
            self.runtime.trace_recorder.record(
                trace_id,
                "group_board_terminal_filter",
                {"approved": False, "rule_ids": sensitive_rules},
                level="WARN",
            )
            raise BoardPublicationError("group board contains credential-like data")
        source_id = str(metadata.get("source_message_id") or "")
        board_conversation_id = conversation_id or f"wechaty:room:{room_id}"
        reference = self.store.resolve_message_reference(conversation_id=board_conversation_id, message_id=source_id)
        if reference is None or reference.business_ref_type != "group_board_snapshot" or reference.text != text:
            raise BoardPublicationError("group board text has no matching persisted projection")
        projected_at = reference.metadata.get("board_projected_at") or reference.created_at.isoformat()
        as_of = datetime.fromisoformat(projected_at)
        game_ids = reference.metadata.get("item_game_ids") or []
        public_games = []
        for game_id in game_ids:
            game = self.store.require_game(str(game_id))
            public = public_group_game_summary(game)
            public.pop("game_id", None)
            public["board_registration"] = board_registration_facts(game, at=as_of)
            public_games.append(public)
        clears_snapshot = reference.metadata.get("clears_board_snapshot_id")

        def validate_empty_board_transition() -> None:
            """空版必须撤下同群实际发布的有内容版本，审查期间出现新局或新版本就重新投影。"""
            latest = self.store.get_latest_board_snapshot(room_id)
            if (
                text != EMPTY_BOARD_TEXT
                or reference.recipient_id != room_id
                or reference.metadata.get("room_id") != room_id
                or reference.metadata.get("item_game_ids") != []
                or latest is None
                or latest.snapshot_id != clears_snapshot
                or latest.conversation_id != board_conversation_id
                or not latest.items
                or self.store.get_board_eligible_games(room_id)
            ):
                raise BoardPublicationError("empty board projection has no current transition from a delivered board")

        if not public_games:
            validate_empty_board_transition()
        message = UserMessage(
            conversation_id=board_conversation_id,
            sender_id="system",
            sender_name="麻将馆",
            text=(
                "按已授权的群看板节奏更新公开缺人局。当前没有可报名的缺人局，更新先前显示有缺人的看板。"
                if not public_games
                else "按已授权的群看板节奏发布公开缺人局，供有意向的客户按编号联系。"
            ),
            metadata={"source": "group", "is_room": True},
        )
        action = AgentAction(
            goal="发布真实公开缺人局看板",
            objective_status="completed",
            reasoning_summary="按公开条件、人数、编号和当前报名资格核对。原定开场时间过去不表示已经开打或成局。",
            reply_to_user=text,
        )
        result = self.runtime.action_processor.review_customer_visible_content(
            message=message,
            trace_id=trace_id,
            action=action,
            review_items=[{"item_id": "group_board", "source": "group_board", "recipient_id": room_id, "text": text}],
            context_payload={
                "customer_visibility_contract": {"audience": "public_group", "private_identities_allowed": False},
                "active_game_visible_summaries": public_games,
                "turn_tool_evidence": [
                    {
                        "name": "public_board_projection",
                        "called": True,
                        "allowed": True,
                        "result": {
                            "public_games": public_games,
                            "board_text": text,
                            **({"no_recruiting_games": True} if not public_games else {}),
                        },
                    }
                ],
            },
            turn_budget=TokenBudget(max_tokens_per_call=64000, max_calls_per_turn=1),
            review_scope="group_board",
        )
        if result is None or not customer_visible_content_review_approved(result):
            raise BoardPublicationError("group board content review did not approve publication")
        send_at = now()
        if not public_games:
            validate_empty_board_transition()
        for game_id, public in zip(game_ids, public_games):
            if board_registration_facts(self.store.require_game(str(game_id)), at=send_at) != public["board_registration"]:
                raise BoardPublicationError("group board registration changed during review")
        violations = customer_visible_text_contract_violations(text)
        self.runtime.trace_recorder.record(
            trace_id,
            "group_board_terminal_filter",
            {"approved": not violations, "rule_ids": violations},
            level="WARN" if violations else "INFO",
        )
        if violations:
            raise BoardPublicationError("group board deterministic terminal filter rejected publication")

    def _board_sensitive_rules(self, text: str) -> list[str]:
        """识别可枚举认证风险，不判断招募语义；只返回稳定规则编号，不输出敏感原文。"""
        rules = []
        clients = [
            self.runtime.llm_client,
            self.runtime.reply_self_review_client,
            self.runtime.customer_visible_text_generation_client,
        ]
        visited = set()
        while clients:
            client = clients.pop()
            if client is None or id(client) in visited:
                continue
            visited.add(id(client))
            key = getattr(getattr(client, "config", None), "api_key", None)
            if isinstance(key, str) and key and key in text:
                if "group_board.credential_echo" not in rules:
                    rules.append("group_board.credential_echo")
            clients.append(getattr(client, "fallback_client", None))
        if re.search(
            r"(?i)\b(?:sk-[a-z0-9_-]{16,}|bearer\s+[a-z0-9._~-]{16,}|(?:api[_ -]?key|access[_ -]?token)\s*[:=]\s*\S{8,})",
            text,
        ):
            rules.append("group_board.credential_pattern")
        return rules

    def _suppressed_id(
        self,
        *,
        target: str,
        text: str,
        target_type: str,
        reason: str,
        metadata: dict | None,
        delivery_id: str | None = None,
    ) -> str:
        """记录未外发事实；看板暂停与失败以不同异常保留对应调度责任。"""
        trace_id = str((metadata or {}).get("trace_id") or f"trace_group_send_{secrets.token_hex(6)}")
        digest = hashlib.sha256(f"{target}\x1f{text}\x1f{trace_id}".encode("utf-8")).hexdigest()[:16]
        self.runtime.trace_recorder.record(
            trace_id,
            "managed_group_outbound_suppressed",
            {
                "delivery_id": delivery_id or secrets.token_hex(16),
                "target": target,
                "target_type": target_type,
                "reason": reason,
                "text": text,
                "metadata": dict(metadata or {}),
            },
            level="WARN",
        )
        if (metadata or {}).get("message_type") == "game_board":
            if reason in {
                "managed_room_outbound_disabled",
                "managed_room_board_disabled",
                "wechaty_outbound_switch_disabled",
                "group_permission_observe_only",
            }:
                raise ScheduledTaskDeferred(reason, delay_seconds=60)
            raise BoardPublicationError(reason)
        if (metadata or {}).get("message_type") == TABLE_DEPARTURE_FOLLOW_UP and reason in {
            "origin_managed_room_outbound_disabled",
            "wechaty_outbound_switch_disabled",
            "group_permission_observe_only",
        }:
            raise TableDepartureFollowUpNeedsOwner(reason)
        return f"suppressed:{digest}"


def deliver_delayed_wechaty_reply(
    app_mod: Any,
    runtime: AgentRuntime,
    batch: PendingInputBatch,
    route_result: dict,
    *,
    trace_id: str,
) -> dict:
    """仅当两个 Wechaty 出站开关均允许时，才发送延迟结果。"""
    result = route_result.get("agent_result") if isinstance(route_result.get("agent_result"), dict) else {}
    reply = str(result.get("final_reply") or "").strip()
    if not reply:
        delivery = {"sent": False, "reason": "no_customer_visible_reply"}
        runtime.trace_recorder.record(trace_id, "delayed_reply_delivery_skipped", delivery)
        return delivery
    immediate_ack = str(batch.decision.get("immediate_ack_text") or "").strip()
    if immediate_ack and reply == immediate_ack:
        delivery = {"sent": False, "reason": "duplicate_of_immediate_ack", "reply": reply}
        runtime.trace_recorder.record(trace_id, "delayed_reply_delivery_skipped", delivery)
        return delivery
    try:
        aggregate = aggregate_pending_input_batch(batch, quiet_period_elapsed=True, trigger="quiet_period_elapsed")
    except PrivateInputScopeError as exc:
        delivery = {"sent": False, "reason": str(exc)}
        runtime.trace_recorder.record(trace_id, "delayed_reply_delivery_skipped", delivery, level="WARN")
        return delivery
    metadata = aggregate.metadata if isinstance(aggregate.metadata, dict) else {}
    if not app_mod.is_bridge_channel(batch.source_channel):
        delivery = {"sent": False, "reason": "source_channel_has_no_delayed_sender", "channel": batch.source_channel}
        runtime.trace_recorder.record(trace_id, "delayed_reply_delivery_skipped", delivery)
        return delivery
    if metadata.get("conversation_target_type") == "room":
        delivery = {"sent": False, "reason": "delayed_room_send_not_supported_by_current_bridge"}
        runtime.trace_recorder.record(trace_id, "delayed_reply_delivery_skipped", delivery, level="WARN")
        return delivery
    target = str(metadata.get("reply_target_id") or batch.sender_id).strip()
    delivery_evidence = {"delivery_id": secrets.token_hex(16), "text": reply, "target_type": "contact"}
    native_casual_quiet = batch.decision.get("dispatch_mode") == NATIVE_CASUAL_QUIET_MODE
    native_source = metadata.get("native_reply_source") if batch.source_channel == "agent-wechat" else None
    reply_trace_id = str(result.get("trace_id") or trace_id) if native_casual_quiet else trace_id
    native_claimed = False
    try:
        health = app_mod.request_local_json(
            "/health",
            timeout_seconds=app_mod.env_float("MAHJONG_WECHATY_OUTBOUND_TIMEOUT_SECONDS", 3.0),
        )
        if not bool(health.get("send_channel_enabled")) or not bool(health.get("auto_send_reply")):
            delivery = {
                "sent": False,
                "reason": "wechaty_outbound_switch_disabled",
                "send_channel_enabled": bool(health.get("send_channel_enabled")),
                "auto_send_reply": bool(health.get("auto_send_reply")),
            }
            runtime.trace_recorder.record(trace_id, "delayed_reply_delivery_skipped", {**delivery, **delivery_evidence})
            return delivery
        if native_casual_quiet:
            if (
                health.get("adapter") != "agent-wechat"
                or not isinstance(native_source, dict)
                or not native_source.get("account_id")
                or health.get("account_id") != native_source["account_id"]
                or native_source.get("thread_id") != target
            ):
                delivery = {"sent": False, "reason": "native_reply_source_mismatch"}
                runtime.trace_recorder.record(trace_id, "delayed_reply_delivery_skipped", {**delivery, **delivery_evidence})
                return delivery
            native_claimed = runtime.store.claim_assistant_reply_delivery(
                batch.conversation_id,
                trace_id=reply_trace_id,
                pending_ingress_channel=batch.source_channel,
            )
            if not native_claimed:
                delivery = {"sent": False, "reason": "reply_no_longer_deliverable"}
                runtime.trace_recorder.record(trace_id, "delayed_reply_delivery_skipped", {**delivery, **delivery_evidence})
                return delivery
        is_native_adapter = batch.source_channel == "agent-wechat"
        target_binding = (
            {"target_type": "contact", "exact_target": True}
            if is_native_adapter
            else app_mod.wechat_reply_binding(metadata)
        )
        send_timeout = (
            app_mod.env_float("MAHJONG_AGENT_WECHAT_DEFERRED_REPLY_TIMEOUT_SECONDS", 90.0)
            if is_native_adapter
            else app_mod.env_float("MAHJONG_WECHATY_OUTBOUND_TIMEOUT_SECONDS", 3.0)
        )
        raw_reply_bubbles = result.get("reply_bubbles")
        reply_bubbles_payload = (
            {"reply_bubbles": raw_reply_bubbles}
            if is_native_adapter and isinstance(raw_reply_bubbles, list) and len(raw_reply_bubbles) >= 2
            else {}
        )
        raw_reply_quote = result.get("reply_quote")
        reply_quote_payload = (
            {"quote": raw_reply_quote}
            if (
                is_native_adapter
                and isinstance(raw_reply_quote, dict)
                and raw_reply_quote.get("message_id")
                and raw_reply_quote.get("server_id")
            )
            else {}
        )
        runtime.trace_recorder.record(trace_id, "delayed_reply_delivery_started", delivery_evidence)
        response = app_mod.request_local_json(
            "/send",
            payload={
                "to": target,
                "text": reply,
                "source": "delayed_input_batch_reply",
                "source_trace_id": reply_trace_id,
                "source_message_id": aggregate.message_id,
                **target_binding,
                **reply_bubbles_payload,
                **reply_quote_payload,
                **({"native_reply_source": native_source} if native_source is not None else {}),
                **({"runtime_wait_origin_source": metadata.get("source_message_id")}
                    if metadata.get("_trusted_puppet_wait_reply") is True else {}),
            },
            timeout_seconds=send_timeout,
        )
        if response.get("suppressed") is True:
            delivery = {"sent": False, "reason": response.get("reason"), "target": target}
            if native_claimed:
                runtime.store.mark_assistant_reply_delivery_unsuccessful(
                    batch.conversation_id,
                    trace_id=reply_trace_id,
                    state="withheld",
                )
                delivery["delivery_state"] = "withheld"
            runtime.trace_recorder.record(trace_id, "delayed_reply_delivery_skipped", {**delivery, **delivery_evidence})
            return delivery
        sent = bool(response.get("ok"))
        offer_receipt = (
            response.get("ok") is True
            and response.get("state") == "accepted"
            and response.get("thread_id") == target
            and isinstance(response.get("message_id"), str)
            and bool(response["message_id"])
        )
        if native_casual_quiet:
            sent = sent and response.get("state") == "accepted" and response.get("thread_id") == target
        delivery = {"sent": sent, "target": target, "response": response}
        if native_claimed:
            if sent:
                if app_mod._confirm_delivered_private_game_offer(
                    runtime,
                    result,
                    conversation_id=batch.conversation_id,
                    sender_id=batch.sender_id,
                    trace_id=reply_trace_id,
                    text=reply,
                    has_platform_receipt=offer_receipt,
                ) is False:
                    runtime.store.mark_assistant_reply_delivered(batch.conversation_id, trace_id=reply_trace_id)
                delivery["delivery_state"] = "accepted"
            else:
                state = "failed" if response.get("state") in ("failed", "cancelled") else "needs_review"
                runtime.store.mark_assistant_reply_delivery_unsuccessful(
                    batch.conversation_id,
                    trace_id=reply_trace_id,
                    state=state,
                )
                delivery["delivery_state"] = state
        elif offer_receipt:
            app_mod._confirm_delivered_private_game_offer(
                runtime,
                result,
                conversation_id=batch.conversation_id,
                sender_id=batch.sender_id,
                trace_id=reply_trace_id,
                text=reply,
            )
        if delivery["sent"]:
            app_mod._schedule_customer_memory_consolidation(
                runtime,
                conversation_id=batch.conversation_id,
                customer_id=batch.sender_id,
            )
        runtime.trace_recorder.record(
            trace_id,
            "delayed_reply_delivered" if delivery["sent"] else "delayed_reply_delivery_failed",
            {**delivery, **delivery_evidence},
            level="INFO" if delivery["sent"] else "ERROR",
        )
        return delivery
    except (HTTPError, URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        delivery = {
            "sent": False,
            "reason": "wechaty_outbound_request_failed",
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
        if native_claimed:
            state = (
                "withheld"
                if isinstance(exc, HTTPError) and exc.code in {400, 401, 403, 409, 413}
                else "needs_review"
            )
            runtime.store.mark_assistant_reply_delivery_unsuccessful(
                batch.conversation_id,
                trace_id=reply_trace_id,
                state=state,
            )
            delivery["delivery_state"] = state
        runtime.trace_recorder.record(
            trace_id,
            "delayed_reply_delivery_failed",
            {**delivery, **delivery_evidence},
            level="ERROR",
        )
        return delivery


def runtime_wait_target(app_mod: Any, message: dict) -> tuple[str, str] | None:
    """入口和主循环共用精确的联系人及原始来话绑定，禁止群或原生通道借用。"""
    metadata = message.get("metadata") or {}
    source = metadata.get("source_message_id")
    recipient = message.get("sender_id")
    if (
        not app_mod.valid_wechat_contact_id(recipient)
        or not isinstance(source, str)
        or not source
        or metadata.get("reply_target_id") != recipient
        or message.get("conversation_id") != f"wechaty:contact:{recipient}"
        or metadata.get("internal_event")
        or metadata.get("is_room") is not False
        or metadata.get("self_message")
        or metadata.get("_trusted_puppet_wait_reply") is not True
        or customer_visible_text_contract_violations(CUSTOMER_EXECUTION_FAILURE_REPLY)
    ):
        return None
    return recipient, source


def puppet_runtime_wait_enabled(app_mod: Any) -> bool:
    """原生外发尚无独立顺序证明，只有具备证明的 Puppet 才允许早发。"""
    health = app_mod.request_local_json("/health", timeout_seconds=1.0)
    return all(health.get(key) is True for key in ("send_channel_enabled", "auto_send_reply", "puppet_runtime_wait_proof"))


def send_puppet_runtime_wait(app_mod: Any, recipient: str, source: str, trace_id: str) -> str | None:
    """复用桥接按原始来话去重的固定话术，并核对接收人和平台回执。"""
    response = app_mod.request_local_json(
        "/send",
        payload={
            "to": recipient,
            "target_type": "contact",
            "exact_target": True,
            "text": CUSTOMER_EXECUTION_FAILURE_REPLY,
            "source": "agent_runtime_wait",
            "source_trace_id": f"{trace_id}:runtime-wait",
            "source_message_id": source,
        },
        timeout_seconds=2.0,
    )
    receipt = response.get("message_id")
    if response.get("ok") is True and response.get("contact_id") == recipient and isinstance(receipt, str) and receipt:
        return receipt
    return None


def deliver_puppet_input_gate_wait(app_mod: Any, runtime: Any, message: Any, batch: Any, trace_id: str) -> bool:
    """批次已打开店家待办且仍在接收保护内，按真实通道尝试一次等待回执。"""
    target = app_mod._runtime_wait_target(message.to_dict())
    receipt = app_mod._send_puppet_runtime_wait(*target, trace_id) if target and app_mod._puppet_runtime_wait_enabled() else None
    if receipt:
        runtime.trace_recorder.record(
            trace_id,
            "input_gate_wait_delivered",
            {"batch_id": batch.batch_id, "platform_message_id": receipt},
        )
    return receipt is not None


def deliver_runtime_wait(app_mod: Any, runtime: AgentRuntime, event: HookEvent) -> None:
    """尝试通过当前授权的私聊投递固定等待回执，保留独立的交付键和确证结果。"""
    facts = event.payload
    if facts.get("retrying") is not True:
        return
    run = runtime.store.agent_run(facts["run_id"])
    if (
        run is None
        or not run.handoff_reason
        or run.handoff_wait_delivered
        or run.run_version != facts["run_version"]
    ):
        return
    target = app_mod._runtime_wait_target(run.message)
    if target is None:
        return
    try:
        if not app_mod._puppet_runtime_wait_enabled():
            return
        with runtime.input_receipt_lock(run.conversation_id):
            current = runtime.store.agent_run(run.run_id)
            if (
                current is None
                or current.handoff_wait_delivered
                or not current.lease_owner
                or current.status.value != "running"
                or runtime.store.conversation_version(run.conversation_id) != run.run_version
            ):
                return
            receipt = app_mod._send_puppet_runtime_wait(*target, run.trace_id)
            if receipt is None:
                return
            current.handoff_wait_delivered = True
            if runtime.store.save_agent_run(current, expected_lease_owner=current.lease_owner):
                runtime.trace_recorder.record(
                    run.trace_id,
                    "agent_runtime_wait_delivered",
                    {"run_id": run.run_id, "platform_message_id": receipt},
                )
    except (OSError, ValueError) as exc:
        runtime.trace_recorder.record(
            run.trace_id,
            "agent_runtime_wait_unconfirmed",
            {"run_id": run.run_id, "error_type": type(exc).__name__},
            level="WARN",
        )


def recovered_delivery_should_retry(delivery: dict) -> bool:
    """仅重试可安全恢复的传输失败，原生通道无法确认结果时交人工核对。"""
    if bool(delivery.get("sent")) or delivery.get("delivery_state") in {"withheld", "failed", "needs_review"}:
        return False
    reason = str(delivery.get("reason") or "")
    return reason == "wechaty_outbound_request_failed" or (
        not reason and isinstance(delivery.get("response"), dict)
    )


def deliver_recovered_agent_result(
    app_mod: Any,
    runtime: AgentRuntime,
    message: UserMessage,
    result: AgentRuntimeResult,
    run_state: Any,
) -> None:
    """在 Agent 运行恢复后，继续原始通道的交接并保持桥接幂等。"""
    reply = str(result.final_reply or "").strip()
    metadata = dict(message.metadata or {})
    if (
        not reply
        or metadata.get("internal_event")
        or str(metadata.get("delivery_mode") or "") == "internal_only"
        or not app_mod.is_bridge_channel(metadata.get("channel"))
    ):
        return
    if metadata.get("conversation_target_type") == "room":
        runtime.trace_recorder.record(
            run_state.trace_id,
            "recovered_reply_delivery_skipped",
            {"run_id": run_state.run_id, "reason": "recovered_room_send_not_supported"},
        )
        return

    window = metadata.get("input_window") if isinstance(metadata.get("input_window"), dict) else {}
    batch_id = str(window.get("batch_id") or "")
    batch_version = int(window.get("batch_version") or 0)
    batch = runtime.store.pending_input_batch(message.conversation_id, message.sender_id)
    if (
        batch is not None
        and batch.batch_id == batch_id
        and batch.version == batch_version
    ):
        delivery = app_mod.deliver_delayed_wechaty_reply(
            runtime,
            batch,
            {"agent_result": result.to_dict()},
            trace_id=run_state.trace_id,
        )
        if app_mod._recovered_delivery_should_retry(delivery):
            raise RuntimeError(f"recovered WeChat delivery failed: {delivery}")
        runtime.store.finish_pending_input_batch(
            batch_id=batch.batch_id,
            expected_version=batch.version,
            status=PendingInputBatchStatus.COMPLETED,
            trace_id=run_state.trace_id,
            decision={
                **dict(batch.decision),
                "agent_run_recovered": True,
                "recovered_run_id": run_state.run_id,
                "delivery": delivery,
            },
        )
        return

    immediate_ack = (
        metadata.get("delivery_context")
        if isinstance(metadata.get("delivery_context"), dict)
        else {}
    )
    if reply == str(immediate_ack.get("immediate_ack_text") or "").strip():
        return
    health = app_mod.request_local_json(
        "/health",
        timeout_seconds=app_mod.env_float("MAHJONG_WECHATY_OUTBOUND_TIMEOUT_SECONDS", 3.0),
    )
    if not bool(health.get("send_channel_enabled")) or not bool(health.get("auto_send_reply")):
        runtime.trace_recorder.record(
            run_state.trace_id,
            "recovered_reply_delivery_skipped",
            {
                "run_id": run_state.run_id,
                "reason": "wechaty_outbound_switch_disabled",
                "send_channel_enabled": bool(health.get("send_channel_enabled")),
                "auto_send_reply": bool(health.get("auto_send_reply")),
            },
        )
        return
    target = str(metadata.get("reply_target_id") or message.sender_id).strip()
    is_native_recovered = metadata.get("channel") == "agent-wechat"
    response = app_mod.request_local_json(
        "/send",
        payload={
            "to": target,
            "text": reply,
            "source": "recovered_agent_run_reply",
            "source_trace_id": run_state.trace_id,
            "source_message_id": f"agent-run-recovery:{run_state.run_id}",
            **app_mod.wechat_reply_binding(metadata),
            **({"reply_bubbles": list(result.reply_bubbles)}
               if is_native_recovered and len(result.reply_bubbles) >= 2 else {}),
            **({"quote": dict(result.reply_quote)}
               if is_native_recovered and isinstance(result.reply_quote, dict)
               and result.reply_quote.get("message_id") and result.reply_quote.get("server_id") else {}),
            **({"native_reply_source": metadata["native_reply_source"]}
                if is_native_recovered and "native_reply_source" in metadata else {}),
            **({"runtime_wait_origin_source": metadata.get("source_message_id")}
                if metadata.get("_trusted_puppet_wait_reply") is True else {}),
        },
        timeout_seconds=app_mod.env_float("MAHJONG_WECHATY_OUTBOUND_TIMEOUT_SECONDS", 3.0),
    )
    if response.get("suppressed") is True:
        runtime.trace_recorder.record(
            run_state.trace_id,
            "recovered_reply_delivery_skipped",
            {"run_id": run_state.run_id, "reason": response.get("reason")},
        )
        return
    if not bool(response.get("ok")):
        raise RuntimeError(f"recovered WeChat delivery failed: {response}")
    if (
        response.get("ok") is True
        and response.get("state") == "accepted"
        and response.get("thread_id") == target
        and isinstance(response.get("message_id"), str)
        and response["message_id"]
    ):
        app_mod._confirm_delivered_private_game_offer(
            runtime,
            result.to_dict(),
            conversation_id=message.conversation_id,
            sender_id=message.sender_id,
            trace_id=run_state.trace_id,
            text=reply,
        )
    runtime.trace_recorder.record(
        run_state.trace_id,
        "recovered_reply_delivered",
        {
            "run_id": run_state.run_id,
            "target": target,
            "deduplicated": bool(response.get("deduplicated")),
            "platform_message_id": str(response.get("message_id") or ""),
        },
    )
