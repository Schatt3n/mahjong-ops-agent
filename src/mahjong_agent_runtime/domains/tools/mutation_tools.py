"""将已校验的写工具调用适配为 ``AgentStore`` 操作和 ``ToolResult``。

导航：这些函数由 ``registry.default_tool_definitions`` 通过 ``partial(store)`` 动态绑定，
不是模型直接调用的业务实现。生产 ``store`` 是 ``SQLiteAgentStore``；权威事务、容量
校验和状态机位于其对应 Mixin 中，本模块只负责参数适配与结果投影。
"""

from __future__ import annotations

from typing import Any

from ...models import ToolCall, ToolResult
from ...stores import AgentStore
from ..full_table_notice import full_table_join_reply_evidence
from ..game_domain import START_KIND_SCHEDULED, normalize_requirement
from ..invitation_policy import ClaimedSeatReplyConflict
from ..model_context import game_for_model_context
from .continuation import create_game_continuation
from .shared import (
    CANDIDATE_REPLY_NEXT_STEP_POLICIES,
    cross_game_commitment_summary,
    known_players_with_requesting_party,
)

def reserve_room(store: AgentStore, call: ToolCall, trace_id: str, conversation_id: str, sender_id: str, sender_name: str) -> ToolResult:
    """适配订房工具；原子库存校验与占用由 Store 的 ``reserve_room`` 实现。"""
    reservation, transition = store.reserve_room(
        conversation_id=conversation_id,
        game_id=str(call.arguments.get("game_id") or "") or None,
        start_at=call.arguments.get("start_at"),
        end_at=call.arguments.get("end_at"),
        room_id=str(call.arguments.get("room_id") or "") or None,
        trace_id=trace_id,
    )
    return ToolResult(
        name=call.name,
        called=True,
        allowed=True,
        result={"reservation": reservation.to_dict()},
        state_transitions=[transition],
    )

def create_game(store: AgentStore, call: ToolCall, trace_id: str, conversation_id: str, sender_id: str, sender_name: str) -> ToolResult:
    """经Store原子建局，返回最小看板安排证据；安排不代表已经群发或私聊。"""
    known_players = known_players_with_requesting_party(
        known_players=list(call.arguments.get("known_players") or []),
        requesting_party=call.arguments.get("requesting_party"),
    )
    requirement = normalize_requirement(dict(call.arguments.get("requirement") or {}))
    # 建局已提交明确的带日期固定开场时刻但模型省略 start_time_kind 时，领域语义确定为 scheduled。
    if (
        not str(requirement.get("start_time_kind") or "").strip()
        and any(requirement.get(key) for key in ("planned_start_at", "start_at", "start_datetime", "start_time_at"))
    ):
        requirement["start_time_kind"] = START_KIND_SCHEDULED
    game, transition = store.create_game(
        conversation_id=conversation_id,
        organizer_id=str(call.arguments["organizer_id"]),
        organizer_name=str(call.arguments["organizer_name"]),
        requirement=requirement,
        known_players=known_players,
        trace_id=trace_id,
        alternative_to_game_id=call.arguments.get("alternative_to_game_id"),
    )
    scheduled_task = store.scheduled_task_for_game(game.game_id)
    return ToolResult(
        name=call.name,
        called=True,
        allowed=True,
        result={
            "game": game_for_model_context(game, store.customers),
            "board_arrangement": store.game_board_arrangement(game.game_id),
            "continuation": create_game_continuation(game),
            "recruitment_policy": {
                "status": game.recruitment_status.value,
                "opens_at": game.recruitment_opens_at.isoformat() if game.recruitment_opens_at else None,
                "scheduled_task": scheduled_task.to_dict() if scheduled_task else None,
                "instruction": (
                    "When status=scheduled, keep the game visible but do not search private candidates or create "
                    "invite drafts. A durable system task will re-enter the main Agent when the window opens."
                ),
            },
        },
        state_transitions=[transition],
    )

def join_game(
    store: AgentStore, call: ToolCall, trace_id: str, conversation_id: str, sender_id: str, sender_name: str, *,
    expected_participation_terms: dict[str, Any] | None = None,
) -> ToolResult:
    """适配入局工具；容量、冲突和参与者状态机由 Store 的 ``join_game`` 实现。"""
    game, transitions = store.join_game(
        game_id=str(call.arguments["game_id"]),
        customer_id=str(call.arguments["customer_id"]),
        display_name=str(call.arguments["display_name"]),
        seat_count=int(call.arguments.get("seat_count") or 1),
        trace_id=trace_id,
        schedule_full_table_notice=True,
        expected_participation_terms=expected_participation_terms,
    )
    notice = full_table_join_reply_evidence(
        game, transitions, customer_id=str(call.arguments["customer_id"]), sender_id=sender_id,
    )
    return ToolResult(
        name=call.name,
        called=True,
        allowed=True,
        result={
            "game": game_for_model_context(game, store.customers),
            "recorded_status": "confirmed",
            **({"full_table_notice": notice} if notice else {}),
            "next_step_policy": ({"terminal_for_current_offer": True, "instruction": notice["reply_instruction"]}
                                 if notice else CANDIDATE_REPLY_NEXT_STEP_POLICIES["confirmed"]),
            "cross_game_commitment": cross_game_commitment_summary(transitions),
        },
        state_transitions=transitions,
    )

def update_game_requirement(store: AgentStore, call: ToolCall, trace_id: str, conversation_id: str, sender_id: str, sender_name: str) -> ToolResult:
    """更新牌局组局条件，同时维护相关状态不变量。"""
    game, transition = store.update_game_requirement(
        game_id=str(call.arguments.get("game_id") or ""),
        requirement_patch=normalize_requirement(dict(call.arguments.get("requirement_patch") or {})),
        reason=str(call.arguments.get("reason") or ""),
        trace_id=trace_id,
    )
    return ToolResult(
        name=call.name,
        called=True,
        allowed=True,
        result={"game": game_for_model_context(game, store.customers)},
        state_transitions=[transition],
    )

def record_candidate_reply(
    store: AgentStore, call: ToolCall, trace_id: str, conversation_id: str, sender_id: str, sender_name: str, *,
    expected_participation_terms: dict[str, Any] | None = None,
    booked_withdrawal_authorization: dict[str, Any] | None = None,
) -> ToolResult:
    """记录本人参与状态；把事务内的席位冲突回喂模型为未执行的工具请求。"""
    status = str(call.arguments["status"])
    try:
        game, transitions = store.record_candidate_reply(
            game_id=str(call.arguments["game_id"]),
            customer_id=str(call.arguments["customer_id"]),
            display_name=str(call.arguments["display_name"]),
            status=status,
            seat_count=int(call.arguments.get("seat_count") or 1),
            trace_id=trace_id,
            protect_claimed_seat=True,
            schedule_full_table_notice=True,
            expected_participation_terms=expected_participation_terms,
            booked_withdrawal_authorization=booked_withdrawal_authorization,
        )
    except ClaimedSeatReplyConflict as exc:
        return ToolResult(
            name=call.name,
            called=False,
            allowed=False,
            result={"validation_error": {"code": "claimed_seat_reply_conflict", "message": str(exc)}},
            error=str(exc),
        )
    next_step_policy = CANDIDATE_REPLY_NEXT_STEP_POLICIES.get(status, {})
    if (status == "declined"
            and any(t.entity_type == "invite_draft" and t.to_status == "declined"
                    for t in transitions)
            and not any(t.entity_type == "game_participant"
                        and (t.from_status or "").split(":", 1)[0] in {"joined", "confirmed"}
                        for t in transitions)):
        next_step_policy = {
            **next_step_policy,
            "declined_invitation_without_seat_release": True,
            "instruction": (
                next_step_policy["instruction"]
                + " 这次只记录了不接受邀约，未释放座位。简短接住这次不参加，不说已退席、退掉这桌或取消留位。"
            ),
        }
    notice = full_table_join_reply_evidence(
        game, transitions, customer_id=str(call.arguments["customer_id"]), sender_id=sender_id,
    )
    if notice:
        next_step_policy = {**next_step_policy, "instruction": notice["reply_instruction"]}
    return ToolResult(
        name=call.name,
        called=True,
        allowed=True,
        result={
            "game": game_for_model_context(game, store.customers),
            "recorded_status": status,
            **({"full_table_notice": notice} if notice else {}),
            "next_step_policy": next_step_policy,
            "cross_game_commitment": cross_game_commitment_summary(transitions),
        },
        state_transitions=transitions,
    )


def record_registered_member_withdrawal(store: AgentStore, call: ToolCall, trace_id: str, conversation_id: str, sender_id: str, sender_name: str) -> ToolResult:
    """记录原报名联系人报告的同行退出；只释放该座位，不取消原局或冒充本人答复。"""
    game = store.require_game(str(call.arguments["game_id"]))
    participant = next(item for item in game.participants if item.customer_id == call.arguments["customer_id"])
    game, transitions = store.record_candidate_reply(
        game_id=game.game_id, customer_id=participant.customer_id, display_name=participant.display_name,
        status="declined", seat_count=participant.seat_count, trace_id=trace_id,
        reported_by=(sender_id, conversation_id),
    )
    return ToolResult(
        name=call.name, called=True, allowed=True,
        result={"game": game_for_model_context(game, store.customers), "reported_by_customer_id": sender_id,
                "report_reason": call.arguments["reason"], "board_arrangement": store.game_board_arrangement(game.game_id),
                "instruction": "原局已重新开放座位；当前目标需要补位时按本局game_id继续，不取消或重建。退出来源为报名联系人报告，不是成员本人答复。"},
        state_transitions=transitions,
    )

def update_game_status(store: AgentStore, call: ToolCall, trace_id: str, conversation_id: str, sender_id: str, sender_name: str) -> ToolResult:
    """更新牌局状态，同时维护相关状态不变量。"""
    game, transition = store.update_game_status(
        game_id=str(call.arguments["game_id"]),
        status=str(call.arguments["status"]),
        reason=str(call.arguments["reason"]),
        trace_id=trace_id,
    )
    return ToolResult(
        name=call.name,
        called=True,
        allowed=True,
        result={"game": game_for_model_context(game, store.customers)},
        state_transitions=[transition],
    )
