"""实现工具域中的草稿tools能力，供可信工具网关调用。

"""

from __future__ import annotations

from ...models import ToolCall, ToolResult
from ...stores import AgentStore
from ..invitation_policy import INVITE_AGREED_DURATION_REQUIRED, invite_duration_terms, invite_includes_agreed_duration
from ..model_context import invite_draft_for_model_context, outbound_message_draft_for_model_context
from .continuation import invite_draft_continuation

def create_invite_drafts(store: AgentStore, call: ToolCall, trace_id: str, conversation_id: str, sender_id: str, sender_name: str) -> ToolResult:
    """创建邀约drafts，并返回持久化后的权威结果。"""
    game_id = str(call.arguments.get("game_id") or "")
    invitations = list(call.arguments.get("invitations") or [])
    duration = invite_duration_terms(store.require_game(game_id))["duration_hours"]
    if any(not invite_includes_agreed_duration(str(item.get("message_text") or ""), duration) for item in invitations):
        instruction = "这条邀约漏写或写错了同桌已约时长。保留必要条件，写清要打多久，再提交草稿。"
        return ToolResult(name=call.name, called=False, allowed=False, error=instruction, result={
            "validation_error": {"code": INVITE_AGREED_DURATION_REQUIRED, "agreed_duration_hours": duration},
            "instruction": instruction,
        })
    drafts, transitions = store.create_invite_drafts(
        game_id=game_id,
        invitations=invitations,
        trace_id=trace_id,
    )
    return ToolResult(
        name=call.name,
        called=True,
        allowed=True,
        result={
            "drafts": [invite_draft_for_model_context(item, store.customers) for item in drafts],
            "continuation": invite_draft_continuation(str(call.arguments.get("game_id") or ""), len(drafts)),
        },
        state_transitions=transitions,
    )

def create_outbound_message_drafts(store: AgentStore, call: ToolCall, trace_id: str, conversation_id: str, sender_id: str, sender_name: str) -> ToolResult:
    """创建外发消息drafts，并返回持久化后的权威结果。"""
    drafts, transitions = store.create_outbound_message_drafts(
        conversation_id=conversation_id,
        drafts=list(call.arguments.get("drafts") or []),
        trace_id=trace_id,
    )
    return ToolResult(
        name=call.name,
        called=True,
        allowed=True,
        result={"drafts": [outbound_message_draft_for_model_context(item, store.customers) for item in drafts]},
        state_transitions=transitions,
    )
