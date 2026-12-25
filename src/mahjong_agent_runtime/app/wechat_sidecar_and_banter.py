"""微信群聊暖场上下文、防抖合批、旁路进化与老板自聊控制编排模块。

本模块从 ``scripts/agent_runtime_app.py`` 拆离而来，遵循依赖注入原则：
外部可被测试 ``monkeypatch`` 的适配器请求、识图与目录查询回调由调用方显式传入，
从而实现应用层逻辑归位 ``src/`` 且对既有单测保持 100% 兼容。
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import subprocess
import threading
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

from ..customer_visible_contract import customer_visible_text_contract_violations
from ..domains.context_builders.sticker_rag import resolve_sticker_index_db_path
from ..domains.cross_channel_context import (
    contains_private_leak_for_group_reply,
    detect_group_to_dm_intent,
    extract_dm_context_for_group_comprehension,
)
from ..domains.group_friend_evolution import (
    get_group_room_role,
    record_owner_group_speech_and_maybe_summarize,
    run_sidecar_group_reflection,
)
from ..domains.owner_quote_feedback import (
    analyze_and_record_owner_quote_feedback,
    extract_owner_quoted_self_reply,
)
from ..domains.owner_self_chat_sidecar import handle_owner_self_chat_command
from ..llm import OpenAICompatibleAgentClient, llm_conversation_scope
from ..models import ConversationRole, DEFAULT_TZ, UserMessage, now


def parse_observation_timestamp(raw_ts: str, *, tz: Any) -> datetime | None:
    """解析观测表中的本地时间或 ISO 时间戳，解析失败时返回 None。"""
    text = str(raw_ts or "").strip()
    if not text:
        return None
    normalized = text.replace(" ", "T", 1) if "T" not in text else text
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=tz)


def extract_native_wechat_sent_at(payload: dict, raw_payload: dict | None) -> datetime | None:
    """优先提取微信原生消息发送时间（createdAt）并折算到系统默认时区，缺失或非法时返回 None。"""
    candidates: list[str] = []
    if isinstance(raw_payload, dict):
        candidates.append(str(raw_payload.get("createdAt") or ""))
    if isinstance(payload, dict):
        native_src = payload.get("native_reply_source")
        if isinstance(native_src, dict):
            candidates.append(str(native_src.get("created_at") or ""))
        candidates.append(str(payload.get("createdAt") or ""))
    for raw_ts in candidates:
        parsed = parse_observation_timestamp(raw_ts, tz=DEFAULT_TZ)
        if parsed is not None:
            return parsed.astimezone(DEFAULT_TZ)
    return None


def observation_event_timestamp(row: dict, raw_payload: dict | None, *, tz: Any) -> datetime | None:
    """优先提取微信消息真实原始发送时间（createdAt），缺失时回退到本机落库时间，避免补读乱序。"""
    if isinstance(raw_payload, dict):
        inner = raw_payload.get("payload")
        if isinstance(inner, dict):
            parsed = parse_observation_timestamp(str(inner.get("createdAt") or ""), tz=tz)
            if parsed is not None:
                return parsed
        native_src = raw_payload.get("native_reply_source")
        if isinstance(native_src, dict):
            parsed = parse_observation_timestamp(str(native_src.get("created_at") or ""), tz=tz)
            if parsed is not None:
                return parsed
    return parse_observation_timestamp(str(row.get("received_at") or ""), tz=tz)


def is_stale_group_message_for_banter(
    payload: dict,
    *,
    max_age_seconds: float = 300.0,
    current_time: datetime | None = None,
) -> tuple[bool, float]:
    """检查群消息原始发送时间是否已过时（如休眠唤醒/断网重连补读的旧消息），防止挖坟刷屏。"""
    if max_age_seconds <= 0:
        return False, 0.0
    raw = payload.get("payload") if isinstance(payload.get("payload"), dict) else {}
    native_src = payload.get("native_reply_source") if isinstance(payload.get("native_reply_source"), dict) else {}
    raw_ts = str(raw.get("createdAt") or native_src.get("created_at") or "").strip()
    if not raw_ts:
        return False, 0.0
    ref_now = current_time if current_time is not None else now()
    created_at = parse_observation_timestamp(raw_ts, tz=ref_now.tzinfo)
    if created_at is None:
        return False, 0.0
    age_seconds = (ref_now - created_at).total_seconds()
    return age_seconds > max_age_seconds, age_seconds


def owner_recently_spoke_in_group(
    *,
    runtime: Any,
    room_id: str,
    window_seconds: float = 300.0,
    current_time: datetime | None = None,
) -> bool:
    """检查老板本人是否在近期（默认 5 分钟内）亲自在该群发言，若是则群聊暖场主动退场避让。"""
    if window_seconds <= 0:
        return False
    list_obs = getattr(runtime.store, "list_channel_observations", None)
    if not callable(list_obs):
        return False
    ref_now = current_time if current_time is not None else now()
    for row in list_obs(room_id=room_id, limit=20):
        if not isinstance(row, dict):
            continue
        if not bool(row.get("self_message")):
            continue
        if str(row.get("route_reason") or "").strip() != "group_owner_reply_observed":
            continue
        spoke_at = parse_observation_timestamp(str(row.get("received_at") or ""), tz=ref_now.tzinfo)
        if spoke_at is None:
            continue
        delta = (ref_now - spoke_at).total_seconds()
        if -30.0 <= delta < window_seconds:
            return True
        return False
    return False


class GroupVibeDebounceGate:
    """群聊暖场短防抖合批器：在 HTTP 入站落库时登记最新消息，支持同群串行队列下的真实合批。

    采用 Condition 等待而非死睡：一旦静默窗内 HTTP 入口落库了更新的同群消息，
    立刻唤醒前一条处理线程提前让位并释放同群串行锁，由最后一条带完整上下文统一评估。
    """

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._latest_id: dict[str, str] = {}
        self._seq: dict[str, int] = {}

    def mark_arrived(self, room_id: str, message_id: str) -> None:
        """在 HTTP 入站刚落库时登记同群最新消息 ID，并立即唤醒正在等待的前序消息。"""
        rid = str(room_id or "").strip()
        mid = str(message_id or "").strip()
        if not rid or not mid:
            return
        with self._cond:
            self._latest_id[rid] = mid
            self._seq[rid] = self._seq.get(rid, 0) + 1
            self._cond.notify_all()

    def wait_and_claim(
        self,
        room_id: str,
        *,
        delay_seconds: float,
        message_id: str = "",
    ) -> bool:
        """等待静默窗；若期间同群已有更新消息落库，则立刻提前醒来让位返回 False。"""
        rid = str(room_id or "").strip()
        if not rid or delay_seconds <= 0.0:
            return True
        mid = str(message_id or "").strip()
        deadline = time.monotonic() + delay_seconds
        with self._cond:
            if mid:
                current_latest = self._latest_id.get(rid)
                if current_latest and current_latest != mid:
                    return False
                self._latest_id[rid] = mid
                target_id = mid
            else:
                seq = self._seq.get(rid, 0) + 1
                self._seq[rid] = seq
                target_id = f"__seq__:{seq}"
                self._latest_id[rid] = target_id
            while True:
                if self._latest_id.get(rid) != target_id:
                    return False
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return self._latest_id.get(rid) == target_id
                self._cond.wait(timeout=remaining)


def recent_public_group_messages_for_banter(
    *,
    runtime: Any,
    room_id: str,
    conversation_id: str,
    group_media_placeholder: Callable[[dict, dict | None], tuple[str, bool]],
    group_public_sender_label: Callable[..., str],
    describe_group_image_if_needed: Callable[..., str],
    vision_summary_cache: dict[str, str],
    current_source_message_id: str = "",
    limit: int = 10,
    recognize_recent_images: bool = False,
    internal_remark_map: dict[str, str] | None = None,
    room_nickname_map: dict[str, str] | None = None,
    reference_dt: datetime | None = None,
    max_gap_minutes: float = 30.0,
    max_age_minutes: float = 90.0,
    trace_id: str = "group-vibe-banter",
) -> list[dict[str, str]]:
    """按微信真实发送时间正序提取本群当前活跃话题段的公开消息，整窗复用识图缓存并对紧邻新图按需识图。"""
    list_obs = getattr(runtime.store, "list_channel_observations", None)
    if callable(list_obs):
        rows = list_obs(room_id=room_id, limit=max(limit * 3, 20))
        candidates: list[dict[str, Any]] = []
        ref_tz = now().tzinfo
        for seq, row in enumerate(reversed(rows)):
            if not isinstance(row, dict):
                continue
            src_id = str(row.get("source_message_id") or "").strip()
            if current_source_message_id and src_id == current_source_message_id:
                continue
            obs_payload = row.get("payload") if isinstance(row.get("payload"), dict) else {}
            raw_payload = obs_payload.get("raw_payload") if isinstance(obs_payload.get("raw_payload"), dict) else None
            text = str(row.get("text") or row.get("message_text") or "").strip()
            placeholder, is_image = ("", False)
            if not text:
                placeholder, is_image = group_media_placeholder(row, raw_payload)
                if not placeholder:
                    continue
            sender = group_public_sender_label(
                sender_name=str(row.get("sender_name") or ""),
                sender_id=str(row.get("sender_id") or ""),
                self_message=bool(row.get("self_message")),
                raw_payload=raw_payload,
                internal_remark_map=internal_remark_map,
                room_nickname_map=room_nickname_map,
            )
            event_dt = observation_event_timestamp(row, raw_payload, tz=ref_tz)
            sort_ts = event_dt.timestamp() if event_dt is not None else float(seq)
            time_label = event_dt.astimezone(ref_tz).strftime("%H:%M") if event_dt is not None else ""
            candidates.append({
                "sender": sender,
                "text": text or placeholder,
                "time": time_label,
                "event_ts": event_dt.timestamp() if event_dt is not None else None,
                "sort_key": (sort_ts, seq),
                "is_image": is_image,
                "source_message_id": src_id,
                "raw_payload": raw_payload,
            })
        candidates.sort(key=lambda item: item["sort_key"])
        window = candidates[-limit:]
        if window and max_gap_minutes > 0:
            ref_ts = reference_dt.timestamp() if reference_dt is not None else None
            max_gap_sec = max_gap_minutes * 60.0
            max_age_sec = max_age_minutes * 60.0 if max_age_minutes > 0 else None
            active_segment: list[dict[str, Any]] = []
            next_ts = ref_ts
            for entry in reversed(window):
                ets = entry.get("event_ts")
                if ets is not None:
                    if not active_segment and ref_ts is not None and max_age_sec is not None and (ref_ts - ets) > max_age_sec:
                        break
                    if next_ts is not None and (next_ts - ets) > max_gap_sec:
                        break
                    next_ts = ets
                active_segment.append(entry)
            active_segment.reverse()
            window = active_segment
        if window:
            for entry in window:
                if entry["is_image"] and entry["source_message_id"] in vision_summary_cache:
                    entry["text"] = vision_summary_cache[entry["source_message_id"]]
        if recognize_recent_images and window:
            vision_budget = 2
            for entry in reversed(window[-4:]):
                if vision_budget <= 0:
                    break
                if not entry["is_image"]:
                    continue
                if entry["source_message_id"] and entry["source_message_id"] in vision_summary_cache:
                    continue
                entry["text"] = describe_group_image_if_needed(
                    source_message_id=entry["source_message_id"],
                    raw_payload=entry["raw_payload"],
                    placeholder=entry["text"],
                    trace_id=trace_id,
                )
                vision_budget -= 1
        if window:
            return [
                {
                    "sender": item["sender"],
                    "text": item["text"],
                    **({"time": item["time"]} if item.get("time") else {}),
                }
                for item in window
            ]
    fallback: list[dict[str, str]] = []
    for turn in runtime.store.recent_turns(conversation_id, limit=limit):
        content = str(getattr(turn, "content", "") or "").strip()
        if not content:
            continue
        sender = "我" if turn.role == ConversationRole.ASSISTANT else "群友"
        fallback.append({"sender": sender, "text": content})
    return fallback


def dispatch_group_evolution_reflection(
    *,
    runtime: Any,
    room_id: str,
    sender: str,
    text: str,
    is_owner_intervention: bool,
    trace_id: str,
    evolution_tracker: Any,
    room_roles_path: Path,
    lessons_path: Path,
    state_path: Path,
) -> None:
    """在朋友群收到后续评价或老板介入时，异步触发旁路复盘，绝不阻塞主消息链路。"""
    room_role_cfg = get_group_room_role(room_roles_path, room_id)
    if not room_role_cfg.get("evolution_enabled"):
        return
    snapshot = evolution_tracker.collect_reflection_snapshot(
        room_id=room_id,
        sender=sender,
        text=text,
        is_owner_intervention=is_owner_intervention,
    )
    if snapshot is None:
        return

    def _worker() -> None:
        with llm_conversation_scope(f"group-evolution:{room_id}"):
            run_sidecar_group_reflection(
                snapshot=snapshot,
                llm_client=runtime.llm_client,
                lessons_jsonl_path=lessons_path,
                state_path=state_path,
                room_background=str(room_role_cfg.get("room_background") or ""),
                trace_recorder=runtime.trace_recorder,
                trace_id=trace_id,
            )

    threading.Thread(target=_worker, name="group-evolution-sidecar", daemon=True).start()


def dispatch_owner_interest_harvest(
    *,
    runtime: Any,
    room_id: str,
    room_name: str,
    conversation_id: str,
    text: str,
    source_message_id: str,
    trace_id: str,
    room_roles_path: Path,
    samples_path: Path,
    topics_path: Path,
    load_recent_context: Callable[..., list[dict[str, str]]],
) -> None:
    """异步记录老板在朋友群的主动发言/回复，攒够阈值后自动提炼兴趣话题，绝不阻塞主链路。"""
    room_role_cfg = get_group_room_role(room_roles_path, room_id)
    if room_role_cfg.get("role") != "friends_casual":
        return
    clean_text = str(text or "").strip()
    if len(clean_text) < 4:
        return
    ctx_before = load_recent_context(
        runtime=runtime,
        room_id=room_id,
        conversation_id=conversation_id,
        current_source_message_id=source_message_id,
        limit=4,
    )
    resolved_room_name = room_name or str(room_role_cfg.get("room_name") or "")

    def _worker() -> None:
        with llm_conversation_scope(f"owner-interest:{room_id}"):
            record_owner_group_speech_and_maybe_summarize(
                room_id=room_id,
                room_name=resolved_room_name,
                text=clean_text,
                context_before=ctx_before,
                samples_jsonl_path=samples_path,
                topics_path=topics_path,
                llm_client=runtime.llm_client,
                trace_recorder=runtime.trace_recorder,
                trace_id=trace_id,
            )

    threading.Thread(target=_worker, name="owner-interest-sidecar", daemon=True).start()


def build_speaker_dm_comprehension_context(runtime: Any, sender_id: str) -> dict[str, Any] | None:
    """提取当前群发言人本人的长期熟人画像、记忆事实与近期私聊背景，仅供内部理解、严禁公屏泄密。"""
    sid = str(sender_id or "").strip()
    if not sid:
        return None
    dm_conv_id = f"wechaty:contact:{sid}"
    recent_dm_turns = runtime.store.recent_turns(dm_conv_id, limit=8)
    profile_facts: list[str] = []
    get_customer = getattr(runtime.store, "get_customer_profile", None) or getattr(runtime.store, "get_customer", None)
    if callable(get_customer):
        try:
            cust = get_customer(sid)
            if cust is not None:
                profile_facts.extend(list(getattr(cust, "profile_facts", []) or []))
                if getattr(cust, "notes", ""):
                    profile_facts.append(str(cust.notes))
        except Exception:
            pass
    list_mem = getattr(runtime.store, "list_customer_memory_facts", None)
    if callable(list_mem):
        try:
            for item in list_mem(customer_id=sid, limit=6):
                content = str(getattr(item, "content", "") or (item.get("content") if isinstance(item, dict) else "") or "").strip()
                if content and content not in profile_facts:
                    profile_facts.append(content)
        except Exception:
            pass
    return extract_dm_context_for_group_comprehension(
        recent_dm_turns=recent_dm_turns,
        customer_profile_facts=profile_facts,
    )


def dispatch_group_to_dm_handoff(
    *,
    runtime: Any,
    payload: dict,
    room_id: str,
    room_name: str,
    conversation_id: str,
    text: str,
    sender_id: str,
    is_owner: bool,
    source_message_id: str,
    trace_id: str,
    room_roles_path: Path,
    cross_channel_context: Any,
    lookup_contact_directory: Callable[..., tuple[dict[str, str], set[str]]],
    load_recent_context: Callable[..., list[dict[str, str]]],
    run_casual_reply: Callable[..., dict[str, Any]],
    request_local_json: Callable[..., dict[str, Any]],
    get_room_role: Callable[[Path, str], dict[str, Any]] = get_group_room_role,
) -> bool:
    """识别群内「引用/@ + 转私聊」并校验好友后交接群前文；已是好友时异步发起私聊跟进。"""
    is_friends_group = get_room_role(room_roles_path, room_id).get("role") == "friends_casual"
    if not is_friends_group:
        return False
    raw = payload.get("payload") if isinstance(payload.get("payload"), dict) else {}
    quote_obj = raw.get("quote") if isinstance(raw.get("quote"), dict) else {}
    mentions_obj = raw.get("mentions") if isinstance(raw.get("mentions"), dict) else {}
    own_username = str(
        (payload.get("sender_id") if is_owner else "")
        or os.getenv("MAHJONG_AGENT_WECHAT_OWN_USERNAME", "")
    ).strip()
    intent = detect_group_to_dm_intent(
        text=text,
        is_owner=is_owner,
        sender_id=sender_id,
        own_username=own_username,
        quoted_sender_id=str(quote_obj.get("senderId") or ""),
        mentioned_user_ids=list(mentions_obj.get("userIds") or []),
    )
    if intent is None:
        return False
    target_uid = intent["target_user_id"]
    remark_map, friends = lookup_contact_directory(runtime, allow_cache=False)
    if not friends or target_uid not in friends:
        runtime.trace_recorder.record(
            trace_id,
            "group_to_dm_skipped_not_friend",
            {
                "room_id": room_id,
                "target_user_id": target_uid,
                "direction": intent["direction"],
                "friends_available": bool(friends),
            },
        )
        return False
    public_ctx = load_recent_context(
        runtime=runtime,
        room_id=room_id,
        conversation_id=conversation_id,
        current_source_message_id="",
        limit=6,
        internal_remark_map=remark_map,
    )
    handoff = cross_channel_context.record_group_to_dm_handoff(
        target_user_id=target_uid,
        room_id=room_id,
        room_name=room_name,
        direction=intent["direction"],
        trigger_text=intent["trigger_text"],
        public_context_messages=public_ctx,
    )
    runtime.trace_recorder.record(
        trace_id,
        "group_to_dm_handoff_recorded",
        {
            "room_id": room_id,
            "target_user_id": target_uid,
            "direction": intent["direction"],
            "context_count": len((handoff or {}).get("public_group_context") or []),
        },
    )

    def _worker() -> None:
        try:
            dm_conv = f"wechaty:contact:{target_uid}"
            dm_msg = UserMessage(
                conversation_id=dm_conv,
                sender_id=target_uid,
                sender_name=remark_map.get(target_uid, target_uid),
                text=f"[从群聊「{room_name or room_id}」转私聊] {intent['trigger_text']}",
                message_id=f"group_to_dm:{source_message_id}",
            )
            gate_stub = {"action": "process_casual", "category": "casual", "reason": "group_to_dm_handoff"}
            reply_plan = run_casual_reply(
                dm_msg,
                gate_decision=gate_stub,
                trace_id=f"{trace_id}:dm",
                runtime=runtime,
            )
            dm_text = str((reply_plan or {}).get("reply_to_user") or "").strip()
            if not dm_text or (reply_plan or {}).get("needs_human"):
                return
            if customer_visible_text_contract_violations(dm_text):
                return
            leak_reason = contains_private_leak_for_group_reply(
                dm_text,
                internal_remarks=list(remark_map.values()),
            )
            if leak_reason:
                runtime.trace_recorder.record(
                    trace_id,
                    "group_to_dm_blocked_private_leak",
                    {"target_user_id": target_uid, "reason": leak_reason},
                    level="WARN",
                )
                return
            request_local_json(
                "/send",
                payload={
                    "to": target_uid,
                    "text": dm_text,
                    "source": "group_to_dm_handoff",
                    "source_trace_id": trace_id,
                    "source_message_id": f"group-to-dm:{source_message_id}",
                },
                timeout_seconds=10.0,
            )
            runtime.trace_recorder.record(
                trace_id,
                "group_to_dm_message_sent",
                {"target_user_id": target_uid, "text": dm_text},
            )
        except Exception as exc:  # noqa: BLE001 - 旁路主动私聊绝不阻塞群消息主链路
            runtime.trace_recorder.record(
                trace_id,
                "group_to_dm_send_failed",
                {"target_user_id": target_uid, "error": str(exc)},
                level="WARN",
            )

    threading.Thread(target=_worker, name="group-to-dm-handoff", daemon=True).start()
    return True


def resolve_owner_self_chat_contact(
    runtime: Any,
    query: str,
    *,
    request_local_json: Callable[..., dict[str, Any]],
) -> list[dict[str, str]]:
    """按备注名/昵称/ID 精准匹配熟客，供老板自聊旁路写入记忆时防歧义。"""
    needle = str(query or "").strip().lower()
    if not needle:
        return []
    candidates: dict[str, dict[str, str]] = {}
    try:
        resolved = request_local_json(
            "/contacts/resolve",
            payload={"query": query, "kind": "direct"},
            timeout_seconds=3.0,
        )
        for item in (resolved.get("matches") or []):
            if not isinstance(item, dict):
                continue
            cid = str(item.get("id") or "").strip()
            name = str(item.get("displayName") or item.get("remark") or item.get("nickname") or cid).strip()
            if cid:
                candidates[cid] = {"customer_id": cid, "display_name": name}
    except Exception:
        pass
    for cid, profile in getattr(runtime.store, "customers", {}).items():
        names = [
            str(getattr(profile, "display_name", "") or ""),
            str(getattr(profile, "nickname", "") or ""),
            str(getattr(profile, "remark", "") or ""),
            str(cid),
        ]
        if any(needle == n.strip().lower() for n in names if n.strip()):
            candidates.setdefault(
                str(cid),
                {"customer_id": str(cid), "display_name": str(getattr(profile, "display_name", "") or cid)},
            )
    return list(candidates.values())


def resolve_quoted_source_trace_id(
    *,
    runtime: Any,
    conversation_id: str,
    is_room: bool,
    thread_id: str,
    quoted_text: str,
    quoted_server_id: str,
) -> str:
    """按 server_id 或近期助手回复反查被引用消息的原始生成 trace_id，供 Coding Agent 一秒定位现场。"""
    target_text = str(quoted_text or "").strip()
    target_sid = str(quoted_server_id or "").strip()
    try:
        if is_room and hasattr(runtime.store, "list_channel_observations"):
            rows = runtime.store.list_channel_observations(room_id=thread_id, limit=40)
            for row in rows:
                if not isinstance(row, dict):
                    continue
                obs_payload = row.get("payload") if isinstance(row.get("payload"), dict) else {}
                raw_payload = obs_payload.get("raw_payload") if isinstance(obs_payload.get("raw_payload"), dict) else {}
                inner = raw_payload.get("payload") if isinstance(raw_payload.get("payload"), dict) else {}
                row_sid = str(inner.get("serverId") or obs_payload.get("server_id") or "").strip()
                row_text = str(row.get("text") or row.get("message_text") or "").strip()
                row_trace = str(row.get("trace_id") or obs_payload.get("trace_id") or "").strip()
                if target_sid and row_sid == target_sid and row_trace:
                    return row_trace
                if target_text and row_text == target_text and row.get("self_message") and row_trace:
                    return row_trace
        for turn in reversed(runtime.store.recent_turns(conversation_id, limit=20)):
            if turn.role != ConversationRole.ASSISTANT:
                continue
            turn_trace = str(getattr(turn, "trace_id", "") or "").strip()
            turn_text = str(getattr(turn, "content", "") or "").strip()
            if target_text and turn_text == target_text and turn_trace:
                return turn_trace
    except Exception:
        return ""
    return ""


def dispatch_owner_quote_feedback_sidecar(
    *,
    runtime: Any,
    payload: dict[str, Any],
    conversation_id: str,
    is_room: bool,
    thread_id: str,
    owner_text: str,
    trace_id: str,
    output_path: Path,
    default_trace_log_path: Path,
    load_recent_group_context: Callable[..., list[dict[str, str]]],
) -> bool:
    """只要老板在私聊或群聊中引用了 Agent（本账号）的回复，即异步进入旁路分析落盘。"""
    quoted = extract_owner_quoted_self_reply(payload)
    if not quoted or not str(owner_text or "").strip():
        return False
    quoted_source_trace_id = resolve_quoted_source_trace_id(
        runtime=runtime,
        conversation_id=conversation_id,
        is_room=is_room,
        thread_id=thread_id,
        quoted_text=quoted["quoted_text"],
        quoted_server_id=quoted["quoted_server_id"],
    )
    trace_log_path = str(getattr(runtime.trace_recorder, "path", "") or default_trace_log_path)
    recent_context: list[dict[str, str]] = []
    try:
        if is_room:
            recent_context = load_recent_group_context(
                runtime=runtime,
                room_id=thread_id,
                conversation_id=conversation_id,
                limit=8,
                recognize_recent_images=False,
                trace_id=trace_id,
            )
        else:
            for turn in runtime.store.recent_turns(conversation_id, limit=8):
                content = str(getattr(turn, "content", "") or "").strip()
                if content:
                    sender = "我" if turn.role == ConversationRole.ASSISTANT else "对方"
                    recent_context.append({"sender": sender, "text": content})
    except Exception:
        recent_context = []

    llm_client = getattr(runtime, "llm_client", None)

    def _run() -> None:
        try:
            analyze_and_record_owner_quote_feedback(
                llm_client=llm_client,
                conversation_id=conversation_id,
                is_room=is_room,
                thread_id=thread_id,
                quoted_text=quoted["quoted_text"],
                quoted_server_id=quoted["quoted_server_id"],
                quoted_source_trace_id=quoted_source_trace_id,
                trace_log_path=trace_log_path,
                owner_text=str(owner_text).strip(),
                recent_context=recent_context,
                output_jsonl_path=output_path,
                trace_recorder=runtime.trace_recorder,
                trace_id=f"{trace_id}:quote-feedback",
            )
        except Exception as exc:
            runtime.trace_recorder.record(
                trace_id,
                "owner_quote_feedback_failed",
                {"conversation_id": conversation_id, "error": str(exc)},
                level="WARN",
            )

    threading.Thread(target=_run, daemon=True, name=f"owner-quote-feedback-{thread_id[:12]}").start()
    return True


def dispatch_owner_self_chat_sidecar(
    runtime: Any,
    *,
    thread_id: str,
    source_id: str,
    text: str,
    trace_id: str,
    repo_root: Path,
    outreach_manager: Any,
    request_local_json: Callable[..., dict[str, Any]],
    resolve_contact: Callable[[Any, str], list[dict[str, str]]],
) -> None:
    """在独立后台守护线程执行老板自聊/filehelper 旁路指令，并在完成后发回极简确认。"""
    def _worker() -> None:
        try:
            def _set_switch(path: str, enabled: bool) -> bool:
                try:
                    resp = request_local_json(path, payload={"enabled": bool(enabled)}, timeout_seconds=4.0)
                    return bool(resp.get("ok"))
                except Exception:
                    return False

            def _get_health() -> dict:
                try:
                    return request_local_json("/health", timeout_seconds=3.0)
                except Exception:
                    return {}

            def _get_allowed_recipients() -> list[dict[str, str]]:
                try:
                    policy = request_local_json("/contact-policy", timeout_seconds=3.0)
                    out: list[dict[str, str]] = []
                    for entry in (policy.get("recipients") or []):
                        if isinstance(entry, dict):
                            cid = str(entry.get("id") or entry.get("thread_id") or "").strip()
                            name = str(entry.get("displayName") or entry.get("name") or cid).strip()
                            if cid and not cid.endswith("@chatroom"):
                                out.append({"customer_id": cid, "display_name": name})
                        elif isinstance(entry, str) and entry.strip() and not entry.endswith("@chatroom"):
                            out.append({"customer_id": entry.strip(), "display_name": entry.strip()})
                    return out
                except Exception:
                    return []

            def _send_outreach_dm(customer_id: str, msg_text: str, idem_key: str) -> bool:
                try:
                    resp = request_local_json(
                        "/send",
                        payload={
                            "to": customer_id,
                            "target_type": "contact",
                            "exact_target": True,
                            "text": msg_text,
                            "source": "human_approved_invite",
                            "source_trace_id": f"{trace_id}:{idem_key}",
                        },
                        timeout_seconds=12.0,
                    )
                    return bool(resp.get("ok"))
                except Exception:
                    return False

            def _toggle_takeover(target_kind: str, query: str, enabled: bool) -> tuple[bool, str]:
                """经适配器 /permission-roster 全量搜索（含未授权/观察会话），唯一匹配后接管或取消接管。"""
                clean_q = str(query or "").strip()
                if not clean_q:
                    return False, "请指定要接管的群名或好友名"

                views = ["groups", "contacts"] if target_kind == "auto" else (["groups"] if target_kind == "group" else ["contacts"])
                query_variants = [clean_q]
                compact_q = "".join(clean_q.split())
                if compact_q and compact_q != clean_q:
                    query_variants.append(compact_q)

                def _search_candidates(search_text: str) -> list[tuple[str, dict[str, Any]]]:
                    found: list[tuple[str, dict[str, Any]]] = []
                    seen_ids: set[str] = set()
                    for view_name in views:
                        encoded = urlencode({"view": view_name, "query": search_text, "limit": 20})
                        resp = request_local_json(f"/permission-roster?{encoded}", timeout_seconds=8.0)
                        item_kind = "group" if view_name == "groups" else "direct"
                        for item in resp.get("items") or []:
                            if not isinstance(item, dict):
                                continue
                            tid = str(item.get("id") or item.get("thread_id") or item.get("threadId") or "").strip()
                            if not tid or tid in seen_ids:
                                continue
                            seen_ids.add(tid)
                            found.append((item_kind, item))
                    return found

                candidates: list[tuple[str, dict[str, Any]]] = []
                try:
                    for variant in query_variants:
                        candidates = _search_candidates(variant)
                        if candidates:
                            break
                except Exception as exc:
                    return False, f"查询微信目录失败：{exc}"
                if not candidates:
                    return False, f"未找到「{clean_q}」"

                chosen: tuple[str, dict[str, Any]] | None = None
                if len(candidates) == 1:
                    chosen = candidates[0]
                else:
                    norm_targets = {clean_q.lower(), compact_q.lower()}
                    exact = []
                    for item_kind, item in candidates:
                        fields = [
                            str(item.get("displayName") or "").strip(),
                            str(item.get("label") or "").strip(),
                            str(item.get("remark") or "").strip(),
                            str(item.get("nickname") or "").strip(),
                            str(item.get("name") or "").strip(),
                        ]
                        norm_fields = {f.lower() for f in fields if f} | {"".join(f.split()).lower() for f in fields if f}
                        if norm_targets & norm_fields:
                            exact.append((item_kind, item))
                    if len(exact) == 1:
                        chosen = exact[0]
                if chosen is None:
                    names = "、".join(
                        str(c.get("displayName") or c.get("label") or c.get("name") or c.get("id") or "")
                        for _, c in candidates[:5]
                    )
                    return False, f"「{clean_q}」命中多个目标，请发全名：{names}"

                resolved_kind, chosen_item = chosen
                target_id = str(chosen_item.get("id") or chosen_item.get("thread_id") or chosen_item.get("threadId") or "").strip()
                label = str(chosen_item.get("displayName") or chosen_item.get("label") or chosen_item.get("name") or clean_q).strip()
                if not target_id:
                    return False, f"未能识别「{label}」的会话 ID"
                try:
                    if resolved_kind == "group":
                        resp = request_local_json(
                            "/group-permission",
                            payload={
                                "recipient_id": target_id,
                                "mode": "allowlist" if enabled else "observe",
                                "auto_reply": bool(enabled),
                            },
                            timeout_seconds=5.0,
                        )
                    else:
                        resp = request_local_json(
                            "/contact-policy",
                            payload={
                                "recipient_id": target_id,
                                "mode": "allowlist" if enabled else "observe",
                                "managed": bool(enabled),
                                "auto_reply": bool(enabled),
                            },
                            timeout_seconds=5.0,
                        )
                    if not resp.get("ok"):
                        return False, f"更新权限失败：{resp.get('error') or '未知错误'}"
                except Exception as exc:
                    return False, f"更新权限失败：{exc}"
                action_zh = "已接管" if enabled else "已取消接管"
                kind_zh = "群" if resolved_kind == "group" else "私聊"
                hint = ""
                if enabled:
                    health = _get_health() or {}
                    if not health.get("auto_send_reply"):
                        hint = "（当前全局自动回复为暂停，发「恢复」即可生效）"
                return True, f"{action_zh}{kind_zh}「{label}」{hint}"

            def _add_pack_stickers(pack_query: str, captions: list[str]) -> tuple[bool, str]:
                """从已添加的微信表情商店专辑按名称匹配并入库到 wechat_sticker_index。"""
                wx_bin = repo_root / "runtime_data" / "agent-wechat-mahjong-listener" / "bin-v4.8.0" / "wx-v4.8.0-darwin-arm64"
                data_dir = repo_root / "runtime_data" / "agent-wechat-mahjong-listener" / "profile-v3.2.0"
                if not wx_bin.is_file() or not data_dir.is_dir():
                    return False, "本机未找到 wx 表情工具路径"
                try:
                    packs_raw = subprocess.check_output(
                        [str(wx_bin), "--data-dir", str(data_dir), "--json", "stickers", "packs", "list"],
                        text=True,
                        timeout=10.0,
                    )
                    packs_data = json.loads(packs_raw)
                    packs = [p for p in (packs_data.get("items") or []) if isinstance(p, dict)]
                except Exception as exc:
                    return False, f"读取表情商店专辑失败：{exc}"
                matched_packs = [p for p in packs if pack_query in str(p.get("name") or "")]
                if not matched_packs:
                    return False, f"未在已添加专辑中找到「{pack_query}」"
                if len(matched_packs) > 1:
                    exact_packs = [p for p in matched_packs if str(p.get("name") or "").strip() == pack_query]
                    if len(exact_packs) == 1:
                        matched_packs = exact_packs
                    else:
                        names = "、".join(str(p.get("name") or "") for p in matched_packs[:5])
                        return False, f"命中多个专辑，请发更全名称：{names}"
                pack = matched_packs[0]
                pack_id = str(pack.get("id") or "").strip()
                pack_name = str(pack.get("name") or pack_query).strip()
                try:
                    items_raw = subprocess.check_output(
                        [str(wx_bin), "--data-dir", str(data_dir), "--json", "stickers", "packs", "items", pack_id],
                        text=True,
                        timeout=10.0,
                    )
                    items_data = json.loads(items_raw)
                    items = items_data if isinstance(items_data, list) else (items_data.get("items") or items_data.get("stickers") or [])
                except Exception as exc:
                    return False, f"读取「{pack_name}」表情列表失败：{exc}"
                selected: list[dict[str, Any]] = []
                if captions:
                    for item in items:
                        cap = str(item.get("caption") or "").strip()
                        if cap and any(want in cap for want in captions):
                            selected.append(item)
                else:
                    selected = [item for item in items if isinstance(item, dict) and item.get("id")][:24]
                if not selected:
                    return False, f"在「{pack_name}」中未找到匹配表情：{'、'.join(captions)}"
                db_path = resolve_sticker_index_db_path()
                account_id = os.getenv("MAHJONG_AGENT_WECHAT_ACCOUNT", "").strip() or "account-9110236870301850423"
                added_names: list[str] = []
                try:
                    with sqlite3.connect(db_path, timeout=5.0) as conn:
                        cols = {r[1] for r in conn.execute("PRAGMA table_info(wechat_sticker_index)").fetchall()}
                        if "pack_id" not in cols:
                            conn.execute("ALTER TABLE wechat_sticker_index ADD COLUMN pack_id TEXT NOT NULL DEFAULT ''")
                        for item in selected:
                            sid = str(item.get("id") or "").strip()
                            cap = str(item.get("caption") or "表情").strip()
                            if not sid:
                                continue
                            meaning = f"{pack_name}「{cap}」表情，用于熟人私聊或群聊中自然表达{cap}情绪与接梗。"
                            suitable = json.dumps([f"熟人或老铁群聊中表达{cap}情绪或接梗斗图"], ensure_ascii=False)
                            avoid = json.dumps(["处理严肃投诉或正式纠纷时不用"], ensure_ascii=False)
                            conn.execute(
                                """INSERT OR REPLACE INTO wechat_sticker_index
                                   (account_id, sticker_id, meaning, suitable_contexts, avoid_contexts, enabled, revision, pack_id)
                                   VALUES (?, ?, ?, ?, ?, 1, 1, ?)""",
                                (account_id, sid, meaning, suitable, avoid, pack_id),
                            )
                            added_names.append(cap)
                        conn.commit()
                except Exception as exc:
                    return False, f"写入表情索引库失败：{exc}"
                preview = "、".join(added_names[:8]) + ("等" if len(added_names) > 8 else "")
                return True, f"已从「{pack_name}」入库 {len(added_names)} 张表情：{preview}"

            llm = runtime.llm_client if isinstance(runtime.llm_client, OpenAICompatibleAgentClient) else None
            outcome = handle_owner_self_chat_command(
                text=text,
                store=runtime.store,
                llm_client=llm,
                overlay_path=runtime.owner_style_profile_path,
                resolve_contact=lambda q: resolve_contact(runtime, q),
                set_auto_send=lambda en: _set_switch("/auto-send", en),
                set_send_channel=lambda en: _set_switch("/send-channel", en),
                get_health=_get_health,
                outreach_manager=outreach_manager,
                get_allowed_recipients=_get_allowed_recipients,
                send_outreach_dm=_send_outreach_dm,
                toggle_takeover=_toggle_takeover,
                add_pack_stickers=_add_pack_stickers,
            )
            try:
                if outcome.ack_text:
                    try:
                        request_local_json(
                            "/send",
                            payload={
                                "to": thread_id,
                                "text": outcome.ack_text,
                                "source": "owner_self_chat_ack",
                                "source_trace_id": trace_id,
                                "source_message_id": f"self-ack:{source_id}",
                            },
                            timeout_seconds=8.0,
                        )
                    except Exception as exc:
                        runtime.trace_recorder.record(
                            trace_id,
                            "owner_self_chat_ack_failed",
                            {"action": outcome.action, "error": str(exc)},
                            level="WARN",
                        )
            finally:
                if outcome.post_ack_callback is not None:
                    outcome.post_ack_callback()
        except Exception as exc:  # noqa: BLE001 - 旁路线程绝不影响主服务
            runtime.trace_recorder.record(
                trace_id,
                "owner_self_chat_sidecar_failed",
                {"error_type": type(exc).__name__, "error": str(exc)},
                level="WARN",
            )

    threading.Thread(target=_worker, name="owner-self-chat-sidecar", daemon=True).start()
