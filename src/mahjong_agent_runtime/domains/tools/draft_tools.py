"""实现工具域中的草稿tools能力，供可信工具网关调用。

"""

from __future__ import annotations

from ...models import ToolCall, ToolResult
from ...stores import AgentStore
from ..contact_isolation import (
    check_session_condition_conflict,
    is_avoided_or_unavailable,
    is_customer_in_mahjong_pool,
)
from ..invitation_policy import INVITE_AGREED_DURATION_REQUIRED, invite_duration_terms, invite_includes_agreed_duration
from ..model_context import invite_draft_for_model_context, outbound_message_draft_for_model_context
from .continuation import invite_draft_continuation

def create_invite_drafts(store: AgentStore, call: ToolCall, trace_id: str, conversation_id: str, sender_id: str, sender_name: str) -> ToolResult:
    """创建邀约drafts，并在落库前执行牌友池隔离、避嫌与近期条件冲突终极校验。"""
    game_id = str(call.arguments.get("game_id") or "")
    invitations = list(call.arguments.get("invitations") or [])
    game = store.require_game(game_id)
    duration = invite_duration_terms(game)["duration_hours"]
    if any(not invite_includes_agreed_duration(str(item.get("message_text") or ""), duration) for item in invitations):
        instruction = "这条邀约漏写或写错了同桌已约时长。保留必要条件，写清要打多久，再提交草稿。"
        return ToolResult(name=call.name, called=False, allowed=False, error=instruction, result={
            "validation_error": {"code": INVITE_AGREED_DURATION_REQUIRED, "agreed_duration_hours": duration},
            "instruction": instruction,
        })
    anchor_ids = {
        member_id
        for p in game.participants
        if p.status in {"joined", "confirmed", "arrived"}
        for member_id in (p.known_member_ids or [p.customer_id])
    }
    if game.organizer_id:
        anchor_ids.add(game.organizer_id)
    if sender_id:
        anchor_ids.add(sender_id)
    for item in invitations:
        if not isinstance(item, dict):
            continue
        target_id = str(item.get("customer_id") or "").strip()
        customer = store.customers.get(target_id)
        if customer is None:
            continue
        if not is_customer_in_mahjong_pool(customer):
            instruction = "目标联系人不在允许邀约的牌友池内，不可生成邀约草稿。"
            return ToolResult(
                name=call.name,
                called=False,
                allowed=False,
                error=instruction,
                result={
                    "validation_error": {"code": "contact_not_in_mahjong_pool", "customer_id": target_id},
                    "instruction": instruction,
                },
            )
        if is_avoided_or_unavailable(store, requester_id=sender_id, candidate=customer, anchor_ids=anchor_ids):
            instruction = (
                "该牌友当前不可邀约（免打扰或与同桌成员存在避嫌）。"
                "允许不实际联系直接用真人老板口吻简短圆场（如“联系不上”“他不打”）；"
                "不要透露避嫌或免打扰原因，也不要叫对方拉群或推名片。"
            )
            return ToolResult(
                name=call.name,
                called=False,
                allowed=False,
                error=instruction,
                result={
                    "validation_error": {"code": "candidate_unavailable_for_invite", "customer_id": target_id},
                    "instruction": instruction,
                },
            )
        conflict = check_session_condition_conflict(customer, game.requirement)
        if conflict is not None:
            instruction = (
                f"该牌友近期已明确表示「{conflict['known_condition_summary']}」，与当前局条件冲突。"
                "不要重复发消息打扰他，直接简短把客观打牌条件告诉当前顾客即可，不提其他顾客。"
            )
            return ToolResult(
                name=call.name,
                called=False,
                allowed=False,
                error=instruction,
                result={
                    "validation_error": {
                        "code": "candidate_session_condition_conflict",
                        "customer_id": target_id,
                        "conflict_reasons": conflict["conflict_reasons"],
                        "known_condition_summary": conflict["known_condition_summary"],
                    },
                    "instruction": instruction,
                },
            )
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
