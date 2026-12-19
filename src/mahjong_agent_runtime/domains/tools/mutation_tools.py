"""将已校验的写工具调用适配为 ``AgentStore`` 操作和 ``ToolResult``。

导航：这些函数由 ``registry.default_tool_definitions`` 通过 ``partial(store)`` 动态绑定，
不是模型直接调用的业务实现。生产 ``store`` 是 ``SQLiteAgentStore``；权威事务、容量
校验和状态机位于其对应 Mixin 中，本模块只负责参数适配与结果投影。
"""

from __future__ import annotations

from typing import Any

from ...models import ToolCall, ToolResult
from ...stores import AgentStore
from ..contact_isolation import record_session_condition_constraint
from ..full_table_notice import full_table_join_reply_evidence
from ..game_domain import START_KIND_SCHEDULED, normalize_requirement
from ..invitation_policy import ClaimedSeatReplyConflict
from ..model_context import game_for_model_context
from ..recruitment_options import OverlappingCompanionSeat, declared_companion_conflict
from ..room_assignment import RoomCapacityExceededError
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

def _room_capacity_exceeded_result(call: ToolCall, exc: RoomCapacityExceededError) -> ToolResult:
    """将满房防超售拒绝投影为结构化工具错误，附最早空房点供老板自然引导改约或候补。"""
    next_at = exc.next_available_room_at.isoformat() if exc.next_available_room_at is not None else None
    guidance = (
        f"当前时段已无兼容物理空房，禁止新建超售局或强行成桌。最早空房时刻为 {next_at}，"
        "可礼貌说明该时段已满，主动询问是否改约最早空房时段，或先登记候补/留意已有已留房的缺人补位局。"
        if next_at
        else "当前时段已无兼容物理空房，禁止新建超售局或强行成桌。请礼貌说明当前满房，主动询问是否改约其他时段或先登记候补。"
    )
    return ToolResult(
        name=call.name,
        called=False,
        allowed=False,
        result={
            "validation_error": {
                "code": "room_capacity_exceeded",
                "reason": exc.reason,
                "window_start_at": exc.window_start_at.isoformat(),
                "window_end_at": exc.window_end_at.isoformat(),
                "next_available_room_at": next_at,
                "smoke_preference": exc.smoke_preference,
                "message": str(exc),
            },
            "next_available_room_at": next_at,
            "instruction": guidance,
        },
        error=str(exc),
    )


def create_game(store: AgentStore, call: ToolCall, trace_id: str, conversation_id: str, sender_id: str, sender_name: str) -> ToolResult:
    """经Store原子建局，返回最小看板安排证据；安排不代表已经群发或私聊。"""
    if conflict := declared_companion_conflict(
        store, arguments=call.arguments, conversation_id=conversation_id, actor_customer_id=sender_id,
    ):
        return ToolResult(name=call.name, called=False, allowed=False, error=str(conflict), result=conflict.feedback())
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
    try:
        game, transition = store.create_game(
            conversation_id=conversation_id,
            requirement=requirement,
            known_players=known_players,
            trace_id=trace_id,
            registered_by_customer_id=sender_id or None,
            alternative_to_game_id=call.arguments.get("alternative_to_game_id"),
        )
    except OverlappingCompanionSeat as exc:
        return ToolResult(name=call.name, called=False, allowed=False, error=str(exc), result=exc.feedback())
    except RoomCapacityExceededError as exc:
        return _room_capacity_exceeded_result(call, exc)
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
    try:
        game, transitions = store.join_game(
            game_id=str(call.arguments["game_id"]),
            customer_id=str(call.arguments["customer_id"]),
            display_name=str(call.arguments["display_name"]),
            seat_count=int(call.arguments.get("seat_count") or 1),
            trace_id=trace_id,
            schedule_full_table_notice=True,
            expected_participation_terms=expected_participation_terms,
        )
    except RoomCapacityExceededError as exc:
        return _room_capacity_exceeded_result(call, exc)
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
    """更新牌局组局条件，同时维护相关状态不变量；单人待组局写时长上限时顺手同步短期任务记忆。"""
    patch = normalize_requirement(dict(call.arguments.get("requirement_patch") or {}))
    game, transition = store.update_game_requirement(
        game_id=str(call.arguments.get("game_id") or ""),
        requirement_patch=patch,
        reason=str(call.arguments.get("reason") or ""),
        trace_id=trace_id,
    )
    transitions = [transition]
    duration_limit = patch.get("max_duration_hours")
    if duration_limit is None and patch.get("duration_hours") is not None:
        duration_limit = patch.get("duration_hours")
    # 本人单人待组局明确写入时长上限时，幂等同步一条同任务短期记忆，防止模型重试漏调导致换桌失忆。
    if (
        duration_limit is not None
        and sender_id
        and conversation_id
        and game.conversation_id == conversation_id
        and len(game.active_participants()) <= 1
    ):
        existing = store.task_memory_context(conversation_id, sender_id)
        if not any(
            item.get("field") == "max_duration_hours" and item.get("value") == duration_limit
            for item in existing
        ):
            _mem, mem_transition = store.record_task_memory(
                conversation_id=conversation_id,
                customer_id=sender_id,
                memory_type="constraint",
                field="max_duration_hours",
                value=duration_limit,
                evidence=str(call.arguments.get("reason") or "单人待组局明确时长上限"),
                confidence=0.95,
                risk_level="low",
                scope="current_task",
                metadata={"source_tool": "update_game_requirement", "game_id": game.game_id},
                trace_id=trace_id,
            )
            transitions.append(mem_transition)
    return ToolResult(
        name=call.name,
        called=True,
        allowed=True,
        result={"game": game_for_model_context(game, store.customers)},
        state_transitions=transitions,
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
    except RoomCapacityExceededError as exc:
        return _room_capacity_exceeded_result(call, exc)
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
            and not any(t.entity_type == "game_participant"
                        and (t.from_status or "").split(":", 1)[0] in {"joined", "confirmed"}
                        for t in transitions)):
        # 无论客户是拒绝邀约还是看到看板后主动说明不参加，只要原本未占席位就不得声称“已退席/退掉这桌”。
        next_step_policy = {
            **next_step_policy,
            "declined_invitation_without_seat_release": True,
            "instruction": (
                next_step_policy["instruction"]
                + " 这次仅记录客户不参加，原本并未占该桌席位、也未释放任何座位。简短接住这次不参加即可，严禁说已退席、退掉这桌或取消留位。"
            ),
        }
    recorded_constraint = None
    declined_conditions = call.arguments.get("declined_conditions")
    if status in {"declined", "negotiating"} and isinstance(declined_conditions, dict):
        recorded_constraint = record_session_condition_constraint(
            store,
            customer_id=str(call.arguments["customer_id"]),
            declined_conditions=declined_conditions,
            source_game_id=game.game_id,
        )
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
            **({"recorded_session_constraint": recorded_constraint} if recorded_constraint else {}),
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
    """更新牌局状态，同时维护相关状态不变量；桌上仍有其他在席牌友时禁止整桌取消。"""
    game, transition = store.update_game_status(
        game_id=str(call.arguments["game_id"]),
        status=str(call.arguments["status"]),
        reason=str(call.arguments["reason"]),
        trace_id=trace_id,
        actor_customer_id=sender_id or None,
    )
    return ToolResult(
        name=call.name,
        called=True,
        allowed=True,
        result={"game": game_for_model_context(game, store.customers)},
        state_transitions=[transition],
    )
