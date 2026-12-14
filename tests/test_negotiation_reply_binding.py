"""验证同一私聊里，晚到和改条件的实际待答共享原话绑定边界。"""

from datetime import timedelta

import pytest

from mahjong_agent_runtime import ToolCall
from mahjong_agent_runtime.domains.table_condition_negotiation import ANSWER_TABLE_CONDITION, record_table_condition_decision
from mahjong_agent_runtime.late_arrival import (
    LATE_ARRIVAL_QUESTION_TASK_TYPE, record_late_arrival_decision, request_late_arrival,
)
from mahjong_agent_runtime.models import QuotedMessageRef

from .test_late_arrival import _query, _receipt
from .test_table_condition_negotiation import (
    AT, _delivered, _input, _private, _questions, _request, _seed, _verify, store,
)


def _open_questions(store):
    """从两桌通过各自正常合同登记问题，询问送达由个案决定。"""
    condition_game_id = _seed(store, count=1)
    assert _request(store, condition_game_id, mode="negotiate_only").allowed
    late_game, _ = store.create_game(conversation_id=_private("second"), requirement={"game_type": "red_center_mahjong", "stake": "1",
                     "planned_start_at": (AT + timedelta(minutes=10)).isoformat(),
                     "start_time_kind": "scheduled", "duration_hours": 3}, trace_id="late-table", known_players=[{"customer_id": "second", "display_name": "第二位"}, *([{"customer_id": "first", "display_name": "第一位", "seat_count": 1}])], registered_by_customer_id="second")
    store.ensure_game_board_arrangement(late_game.game_id, trace_id="late-board")
    arrival = AT.replace(hour=20, minute=0)
    _input(store, "guest", "我大概20:00到，红中那桌能等吗？", "late-ask", "late-trace")
    _query(store, late_game, "late-trace")
    call = ToolCall("request_late_arrival", {"game_id": late_game.game_id, "arrival_at": arrival.isoformat()})
    assert request_late_arrival(store, call, "late-trace", _private("guest"), "guest", "客人").allowed
    late, = [task for task in store.scheduled_tasks.values()
             if task.task_type == LATE_ARRIVAL_QUESTION_TASK_TYPE and task.subject_id == "first"]
    return {"late": late, "condition": _questions(store)["first"]}


def _send_question(store, question_type, task):
    """记录正确收件人的实际投递，返回此收件人可引用的通道消息 ID。"""
    if question_type == "late":
        return _receipt(store, task).metadata["delivery_id"]
    _delivered(store, task, "七点半那桌改八点开、打无烟，你行吗？")
    return f"sent:{task.task_id}"


def _vote(store, question_type, task, source, trace):
    """给两个公开入口完全相同的原始来话，只有通用协商须额外复核本人授权。"""
    common = {"decision": "accepted", "evidence_message_id": source.message_id}
    if question_type == "late":
        call = ToolCall("record_late_arrival_decision", {"decision_task_id": task.task_id, **common})
        return record_late_arrival_decision(store, call, trace, source.conversation_id, source.sender_id, "本人")
    call = ToolCall(ANSWER_TABLE_CONDITION, {"question_task_id": task.task_id, **common})
    _verify(store, call, source, trace, "accepted")
    return record_table_condition_decision(store, call, trace, source.conversation_id, source.sender_id, "本人")


@pytest.mark.parametrize("referenced_type", ["late", "condition"])
def test_short_reply_needs_reference_when_both_question_types_are_delivered(store, referenced_type):
    """同一人看见两条实际问题时，没引用不落票；明确引用时只记所选问题。"""
    tasks = _open_questions(store)
    receipts = {kind: _send_question(store, kind, task) for kind, task in tasks.items()}
    before = {game_id: game.to_dict() for game_id, game in store.games.items()}

    source = _input(store, "first", "可以", "no-quote", "no-quote-trace")
    for kind, task in tasks.items():
        assert not _vote(store, kind, task, source, "no-quote-trace").allowed
        assert "decision" not in store.scheduled_tasks[task.task_id].payload

    chosen = tasks[referenced_type]
    quote = QuotedMessageRef(message_id=receipts[referenced_type], conversation_id=chosen.conversation_id)
    source = _input(store, "first", "可以", "own-quote", "own-quote-trace", quoted=quote)
    other_type = "condition" if referenced_type == "late" else "late"
    other = tasks[other_type]
    assert not _vote(store, other_type, other, source, "own-quote-trace").allowed
    result = _vote(store, referenced_type, chosen, source, "own-quote-trace")
    assert result.allowed, result.error
    assert store.scheduled_tasks[chosen.task_id].payload["evidence_message_id"] == "own-quote"
    assert "decision" not in store.scheduled_tasks[other.task_id].payload
    assert {game_id: game.to_dict() for game_id, game in store.games.items()} == before


@pytest.mark.parametrize("first_type", ["late", "condition"])
def test_single_delivered_question_accepts_short_reply_and_consumes_it_across_types(store, first_type):
    """只有一条已送达时保留短答，另一份后来补送也不能认领已使用的来话。"""
    tasks = _open_questions(store)
    chosen = tasks[first_type]
    other_type = "condition" if first_type == "late" else "late"
    other = tasks[other_type]

    _send_question(store, first_type, chosen)
    source = _input(store, "first", "可以", "already-used", "already-used-trace")
    assert _vote(store, first_type, chosen, source, "already-used-trace").allowed
    # 两个发送记录处于同一虚拟时刻，拒绝依据是来话已用，时间比较不足以拦住它。
    _send_question(store, other_type, other)
    assert not _vote(store, other_type, other, source, "already-used-trace").allowed
    assert "decision" not in store.scheduled_tasks[other.task_id].payload

    fresh = _input(store, "first", "这桌也行", "fresh-answer", "fresh-trace")
    assert _vote(store, other_type, other, fresh, "fresh-trace").allowed
    assert store.scheduled_tasks[chosen.task_id].payload["evidence_message_id"] == "already-used"
    assert store.scheduled_tasks[other.task_id].payload["evidence_message_id"] == "fresh-answer"
