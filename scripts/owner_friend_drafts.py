"""老板工作台的群好友申请草稿流程，确切选人、Agent 起草和手动外发分别授权。"""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
import re

from mahjong_agent_runtime import AgentRuntime, TokenBudget, ToolCall, ToolGateway, ToolResult
from mahjong_agent_runtime.customer_visible_contract import (
    credential_text_contract_violations, customer_visible_text_contract_violations,
)
from mahjong_agent_runtime.domains.tools.registry import ToolDefinition
from mahjong_agent_runtime.friend_request_drafts import FriendRequestDraft
from mahjong_agent_runtime.llm import llm_conversation_scope
from mahjong_agent_runtime.models import now
from wechat_friend_requests import owner_friend_request


OWNER_FRIEND_DRAFTS_PATH = "/api/wechat/friend-drafts"
_TOOL_NAME = "prepare_wechat_friend_draft"
_DRAFT_ID = re.compile(r"friend_draft_[a-f0-9]{32}\Z")
_REQUEST_ID = re.compile(r"[A-Za-z0-9_-]{8,128}\Z")
_IN_FLIGHT = {"submitting", "pending", "unknown"}
_OPERATION_STATES = {"pending", "succeeded", "failed", "unknown"}
_DRAFT_INSTRUCTION = (
    "你为本机老板准备一笔微信好友申请。收件人是老板已经选中的群成员，由后端核验。"
    "理解老板的指令，明确委托添加这位成员时，拟一条简短自然的验证消息。只使用老板给出的事实，"
    "避免涉及其他顾客、群聊原文、内部信息、未经证实的经营动作和额外承诺。"
    "老板要求留空时可以返回空招呼语。指令与申请无关、指向其他人或目标不明确时，选择 clarify。"
    "你只负责起草。老板稍后确认，系统才可以提交。"
    "只返回 JSON 对象，字段 action 为 draft 或 clarify，greeting 为字符串。"
    "选择 clarify 时 greeting 为空。"
)


def _error(code: str, message: str, status: int) -> tuple[dict, int]:
    """向本机老板展示可恢复错误，避免泄漏上游内容和未授权身份。"""
    return {"ok": False, "error": code, "message": message}, status


def _draft_view(draft: FriendRequestDraft) -> dict:
    """确认卡只投影原样招呼语、已核对的显示名和进度。"""
    state = draft.state
    if state == "awaiting_confirmation" and draft.expires_at <= now():
        state = "expired"
    return {"draft_id": draft.draft_id, "display_name": draft.display_name,
            "display_id": f"草稿 {draft.draft_id[-10:].upper()}",
            "greeting": draft.greeting, "state": state,
            "expires_at": draft.expires_at.isoformat(), "trace_id": draft.trace_id}


def _current_adapter(runtime: AgentRuntime, call_adapter) -> tuple[dict, int]:
    """使用现有通道握手获取账号范围，缺失权限或改绑时不投影其他账号的草稿。"""
    result, status = owner_friend_request(runtime, {"action": "capabilities"}, call_adapter=call_adapter)
    if status == 200 and not result.get("scope"):
        return _error("friend_unsupported", "当前微信通道没有好友申请入口。", 409)
    return result, status


def list_owner_friend_drafts(runtime: AgentRuntime, *, call_adapter) -> tuple[dict, int]:
    """按当前适配器账号读取已落库的审批卡，切换通道后仍保持账户隔离。"""
    current, status = _current_adapter(runtime, call_adapter)
    if status != 200:
        return current, status
    drafts = runtime.store.list_friend_request_drafts(scope=current["scope"], limit=20)
    return {"ok": True, "items": [_draft_view(draft) for draft in drafts]}, 200


def _agent_greeting(runtime: AgentRuntime, instruction: str, trace_id: str) -> tuple[str | None, bool]:
    """Agent 只看到老板这次的指令，群消息、身份、收件凭据均留在可信应用层。"""
    if credential_text_contract_violations(instruction):
        return None, False
    messages = [
        {"role": "system", "content": _DRAFT_INSTRUCTION},
        {"role": "user", "content": json.dumps({"owner_instruction": instruction}, ensure_ascii=False)},
    ]
    budget = TokenBudget(max_tokens_per_call=runtime.token_budget.max_tokens_per_call, max_calls_per_turn=1)
    if not budget.reserve(messages).allowed:
        runtime.trace_recorder.record(trace_id, "owner_friend_draft_budget_denied", {}, level="WARN")
        return None, True
    try:
        with llm_conversation_scope(f"owner:friend_draft:{trace_id}"):
            reply = runtime.llm_client.complete(
                messages, trace_id=trace_id, timeout_seconds=min(runtime.llm_timeout_seconds, 30.0),
            )
        choice = json.loads(reply)
        if not isinstance(choice, dict) or set(choice) != {"action", "greeting"}:
            raise ValueError("invalid owner friend draft decision")
        greeting = choice["greeting"]
        if choice["action"] == "clarify" and greeting == "":
            return None, False
        if (choice["action"] != "draft" or not isinstance(greeting, str) or len(greeting) > 256
                or (greeting and not greeting.isprintable())):
            raise ValueError("invalid owner friend greeting")
    except (OSError, ValueError, TypeError, RuntimeError) as error:
        runtime.trace_recorder.record(trace_id, "owner_friend_draft_model_failed",
                                      {"error_type": type(error).__name__}, level="WARN")
        return None, True
    if rules := customer_visible_text_contract_violations(greeting):
        runtime.trace_recorder.record(trace_id, "owner_friend_draft_text_blocked", {"rule_ids": rules}, level="WARN")
        return None, False
    return greeting, False


def _save_agent_proposal(runtime: AgentRuntime, draft: FriendRequestDraft) -> FriendRequestDraft | None:
    """仅给已鉴权的老板入口装配草稿工具，可信目标在工具参数之外绑定。"""
    conversation_id = f"owner:wechat_friend_draft:{draft.draft_id}"

    def persist(call: ToolCall, trace_id: str, conversation: str, sender_id: str, _sender_name: str) -> ToolResult:
        """只有该老板会话可以保存这份准确绑定的草稿，工具没有外发权限。"""
        if conversation != conversation_id or sender_id != "owner" or call.arguments["greeting"] != draft.greeting:
            return ToolResult(name=call.name, called=False, allowed=False, error="owner_friend_draft_binding")
        saved = runtime.store.save_friend_request_draft(draft)
        return ToolResult(name=call.name, called=True, allowed=True, result={"draft_id": saved.draft_id})

    definition = ToolDefinition(
        name=_TOOL_NAME, description="保存老板指定群成员的待确认好友申请。", risk_level="medium",
        execution_mode="draft_write",
        schema={"type": "object", "properties": {"greeting": {"type": "string", "maxLength": 256}},
                "required": ["greeting"], "additionalProperties": False},
        handler=persist,
    )
    gateway = ToolGateway(
        store=runtime.store, trace_recorder=runtime.trace_recorder, tools={definition.name: definition},
        allowed_execution_modes=runtime.tool_gateway.allowed_execution_modes,
        allowed_risk_levels=runtime.tool_gateway.allowed_risk_levels,
    )
    result = gateway.execute(
        ToolCall(name=definition.name, arguments={"greeting": draft.greeting}),
        trace_id=draft.trace_id, conversation_id=conversation_id, sender_id="owner",
        sender_name="老板", step_index=1, source_message_id=draft.draft_id,
    )
    if result.allowed and not result.error:
        return runtime.store.get_friend_request_draft(draft.draft_id)
    return None


def _prepare_draft(runtime: AgentRuntime, payload: dict, *, scope: str, group_members: bool,
                   call_adapter) -> tuple[dict, int]:
    """由适配器核对唯一来源。群名单选人和群消息选人共用原样确认流程。"""
    fields = {"action", "room_id", "instruction", "request_id"}
    sources = {"message_id", "member_ref"} & payload.keys()
    invalid_source = "请选择一个群成员或一条群消息，并填写给 Agent 的指令。"
    if len(sources) != 1 or set(payload) != fields | sources or not all(isinstance(value, str) for value in payload.values()):
        return _error("invalid_friend_draft", invalid_source, 400)
    source = sources.pop()
    reference = payload[source]
    from_member_list = source == "member_ref"
    room = payload["room_id"]
    instruction = payload["instruction"].strip()
    request_id = payload["request_id"]
    limit = 8192 if from_member_list else 512
    if (not re.fullmatch(r"[A-Za-z0-9_-]{1,245}@chatroom", room)
            or not 0 < len(reference) <= limit
            or not all(character.isprintable() and not character.isspace() for character in reference)
            or len(reference.encode("utf-8")) > limit
            or not 0 < len(instruction) <= 280 or not instruction.isprintable() or not _REQUEST_ID.fullmatch(request_id)):
        return _error("invalid_friend_draft", invalid_source, 400)
    if from_member_list and not group_members:
        return _error("friend_unsupported", "当前微信通道未提供群成员名单选人。", 409)
    # 保留已有群消息草稿的编号；群名单引用用独立来源标签，避免不同来源混成同一草稿。
    identity = [scope, room, reference, request_id, instruction]
    if from_member_list:
        identity.append(source)
    digest = hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:32]
    draft_id = f"friend_draft_{digest}"
    saved = runtime.store.get_friend_request_draft(draft_id)
    if saved is not None:
        return {"ok": True, "draft": _draft_view(saved)}, 200
    trace_id = f"trace_owner_wechat_friend_draft_{digest}"
    result, status = owner_friend_request(runtime, {
        "action": "resolve_group_member" if from_member_list else "resolve_group_message",
        "scope": scope, "room_id": room, source: reference,
    }, call_adapter=call_adapter)
    if status != 200:
        return result, status
    target = result.get("item") or {}
    if not target.get("recipient_ref"):
        return _error("friend_group_source_unavailable", "微信暂未提供向这位群成员申请好友的凭据。", 409)
    try:
        expires_at = datetime.fromisoformat(target.get("expires_at", "").replace("Z", "+00:00"))
        if expires_at.tzinfo is None or expires_at <= now():
            raise ValueError("invalid friend recipient expiry")
    except (ValueError, TypeError, AttributeError):
        return _error("friend_recipient_expired", "好友申请凭据已失效，请重新选中群成员。", 409)
    runtime.trace_recorder.record(trace_id, "owner_friend_draft_target_verified", {})
    greeting, failed = _agent_greeting(runtime, instruction, trace_id)
    if failed:
        return _error("friend_draft_model_unavailable", "Agent 暂时无法起草，请稍后重试。", 502)
    if greeting is None:
        return _error("friend_draft_needs_instruction", "请明确让 Agent 为选中的群成员起草好友申请。", 422)
    if expires_at <= now():
        return _error("friend_recipient_expired", "好友申请凭据已失效，请重新选中群成员。", 409)
    saved = _save_agent_proposal(runtime, FriendRequestDraft(
        draft_id=draft_id, scope=scope, room_id=room, message_id="" if from_member_list else reference,
        display_name=target["display_name"] or "群成员", recipient_ref=target["recipient_ref"],
        greeting=greeting, expires_at=expires_at, trace_id=trace_id,
    ))
    if saved is None:
        return _error("friend_draft_unavailable", "暂时无法保存好友申请，请稍后查看待确认列表。", 503)
    return {"ok": True, "draft": _draft_view(saved)}, 200


def _apply_operation(runtime: AgentRuntime, draft: FriendRequestDraft, result: dict, status: int,
                     *, submitting: bool) -> tuple[dict, int]:
    """按实际回执更新草稿，传输异常及其他入口读失败均保留原操作供核对。"""
    state = (result.get("operation") or {}).get("state")
    if state not in _OPERATION_STATES and submitting:
        state = "unknown" if status >= 500 else "failed"
    if state in _OPERATION_STATES:
        draft = runtime.store.record_friend_request_draft_result(
            draft.draft_id, state=state, trace_id=result.get("trace_id") or draft.trace_id,
        ) or draft
    response = {"ok": status == 200, "draft": _draft_view(draft)}
    if status != 200:
        response.update({key: result[key] for key in ("error", "message") if key in result})
    return response, status


def owner_friend_draft_action(runtime: AgentRuntime, payload: object, *, call_adapter) -> tuple[dict, int]:
    """老板确认后才领取并提交原样草稿，回执核对始终走同一操作锚点。"""
    if not isinstance(payload, dict) or payload.get("action") not in ("prepare", "approve", "status"):
        return _error("invalid_friend_draft", "请选择一个有效的好友申请操作。", 400)
    action = payload["action"]
    if action == "approve" and payload.get("confirmed") is not True:
        return _error("friend_confirmation_required", "请核对申请卡后确认发送。", 400)
    if action != "prepare":
        keys = {"action", "draft_id", "confirmed"} if action == "approve" else {"action", "draft_id"}
        draft_id = payload.get("draft_id")
        if set(payload) != keys or not isinstance(draft_id, str) or not _DRAFT_ID.fullmatch(draft_id):
            return _error("invalid_friend_draft", "请选择一条有效的好友申请草稿。", 400)
    current, status = _current_adapter(runtime, call_adapter)
    if status != 200:
        return current, status
    scope = current["scope"]
    if action == "prepare":
        if current["capabilities"]["send"] is not True:
            return _error("friend_unsupported", "当前微信通道不支持发送好友申请。", 409)
        return _prepare_draft(runtime, payload, scope=scope,
                              group_members=current["capabilities"].get("group_members") is True,
                              call_adapter=call_adapter)
    draft = runtime.store.get_friend_request_draft(draft_id)
    if draft is None or draft.scope != scope:
        return _error("friend_draft_unavailable", "当前微信账号下没有这条好友申请草稿。", 404)
    command = {"scope": draft.scope, "request_id": draft.draft_id}
    if action == "status":
        if draft.state not in _IN_FLIGHT:
            return {"ok": True, "draft": _draft_view(draft)}, 200
        result, status = owner_friend_request(runtime, {**command, "action": "status"}, call_adapter=call_adapter)
        return _apply_operation(runtime, draft, result, status, submitting=False)
    if draft.state != "awaiting_confirmation" or draft.expires_at <= now():
        return {"ok": True, "draft": _draft_view(draft)}, 200
    if current["capabilities"]["send"] is not True or current["send_enabled"] is not True:
        result, status = _error("friend_send_disabled", "当前微信通道不能发送申请，请检查发送总闸和账号权限。", 409)
        return {**result, "draft": _draft_view(draft)}, status
    claimed = runtime.store.claim_friend_request_draft(draft.draft_id, at=now())
    if claimed is None:
        latest = runtime.store.get_friend_request_draft(draft.draft_id) or draft
        return {"ok": True, "draft": _draft_view(latest)}, 200
    runtime.trace_recorder.record(claimed.trace_id, "owner_friend_draft_approved", {})
    result, status = owner_friend_request(runtime, {
        **command, "action": "send", "recipient_ref": claimed.recipient_ref, "message": claimed.greeting,
        "confirmed": True,
    }, call_adapter=call_adapter)
    runtime.trace_recorder.record(claimed.trace_id, "owner_friend_draft_submit_result", {
        "delivery_trace_id": result.get("trace_id"), "http_status": status,
    })
    return _apply_operation(runtime, claimed, result, status, submitting=True)
