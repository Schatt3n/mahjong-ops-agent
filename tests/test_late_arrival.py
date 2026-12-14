"""验证晚到征询跨私聊的实际送达和多方答复，不代桌改期或占席。"""

from datetime import datetime, timedelta
import json
from unittest.mock import Mock

import pytest

from mahjong_agent_runtime import (
    AgentAction, AgentRuntime, InMemoryAgentStore, InMemoryTraceRecorder, SQLiteAgentStore, StaticAgentClient,
    ToolCall, ToolGateway, UserMessage,
)
from mahjong_agent_runtime.domains.context_builders.tool_results import tool_result_for_context
from mahjong_agent_runtime.domains.game_participants import LateParticipationRequiresConfirmation
from mahjong_agent_runtime.group_chat.late_arrival_delivery import handle_late_arrival_delivery
from mahjong_agent_runtime.group_chat.models import ChannelIdentity, GroupRoomPolicy
from mahjong_agent_runtime.late_arrival import (
    LATE_ARRIVAL_QUESTION_TASK_TYPE, LATE_ARRIVAL_UPDATE_TASK_TYPE, TABLE_ETA_REMINDER_TASK_TYPE, late_arrival_context,
    late_arrival_delivery_context, late_arrival_delivery_receipt, late_arrival_seat_status,
    record_late_arrival_decision, request_late_arrival,
    schedule_table_eta_reminder,
)
from mahjong_agent_runtime.models import MessageReference, ScheduledTaskStatus, using_clock
from mahjong_agent_runtime.scheduled_tasks import ScheduledAgentTaskScheduler
from mahjong_agent_runtime.services import ToolExecutionService


TOUCH = datetime.fromisoformat("2026-11-26T11:39:30+08:00")
START = TOUCH.replace(hour=17, minute=30, second=0)
ETA = START + timedelta(hours=1)
ROOM = "room"
CHANNEL = "wechaty"


@pytest.fixture(params=["memory", "sqlite"])
def store(request, tmp_path):
    if request.param == "memory":
        yield InMemoryAgentStore()
        return
    db = SQLiteAgentStore(tmp_path / "consultation.sqlite")
    try:
        yield db
    finally:
        db._connection.close()


def _private(account):
    return "private:" + account


def _seed(store, *, peer=False, reachable=True, duration_hours=4, start=START, flexible=False):
    accounts = ["host", "guest"] + (["peer"] if peer else [])
    store.upsert_group_room_policy(GroupRoomPolicy(room_id=ROOM, channel=CHANNEL))
    for account in accounts:
        store.upsert_channel_identity(ChannelIdentity(channel=CHANNEL, external_user_id=account,
            customer_id=account, public_name=account, private_conversation_id=_private(account),
            can_private_message=account != "peer" or reachable))
    opening = ({"start_time_kind": "asap_when_full", "opening_not_before_at": start.isoformat()} if flexible
               else {"start_time_kind": "scheduled", "planned_start_at": start.isoformat()})
    game, _ = store.create_game(conversation_id=_private("host"), requirement={"game_type": "hangzhou_mahjong", "stake": "2", **opening,
                     **({"duration_hours": duration_hours} if duration_hours is not None else {})}, trace_id="setup-table", known_players=[{"customer_id": "host", "display_name": "桌主"}, *([{"customer_id": account, "display_name": account, "seat_count": 1}
                       for account in accounts if account != "guest"])], registered_by_customer_id="host")
    store.ensure_game_board_arrangement(game.game_id, trace_id="setup-board")
    return game


def _input(store, account, text, message_id, trace_id, at, *, metadata=None):
    store.append_user_turn(UserMessage(_private(account), account, account, text, message_id, at,
                                       metadata=metadata or {}), trace_id)


def _query(store, game, trace_id, *, other_match=False, truncated=False, scope="specific_table"):
    matches = [{"match_kind": "exact", "game": game.to_dict()}]
    if other_match:
        matches.append({"match_kind": "exact", "game": {"game_id": "other"}})
    store.append_tool_turn(_private("guest"), json.dumps([{"name": "search_current_games", "called": True,
        "allowed": True, "result": {"matches": matches, "selection_truncated": truncated, "lookup_scope": scope}}]), trace_id)


def _request(store, game, trace_id="inquiry", eta=ETA):
    call = ToolCall(name="request_late_arrival", arguments={"game_id": game.game_id, "arrival_at": eta.isoformat()})
    return request_late_arrival(store, call, trace_id, _private("guest"), "guest", "客人")


def _receipt(store, task, *, recipient=None):
    reference = MessageReference(message_id=task.idempotency_key, conversation_id=task.conversation_id,
        business_ref_type=task.task_type, business_ref_id=task.aggregate_id, text="这桌到这个点来行吗？",
        channel=CHANNEL, recipient_id=recipient or task.subject_id,
        metadata={"delivery_id": f"sent:{task.task_id}", "negotiation_id": task.payload["negotiation_id"]})
    store.register_message_reference(reference)
    return reference


def _answer(store, account, task, decision="accepted"):
    trace = f"answer:{account}"
    source = f"answer-msg:{account}"
    call = ToolCall(name="record_late_arrival_decision", arguments={
        "decision_task_id": task.task_id, "decision": decision, "evidence_message_id": source,
    })
    return record_late_arrival_decision(store, call, trace, _private(account), account, account)


def _tasks(store, task_type):
    return [task for task in store.scheduled_tasks.values() if task.task_type == task_type]


def _review_result(task_type, *, violations=(), suggestion=""):
    approved = not violations
    return json.dumps({
        "approved": approved, "needs_human": False, "reasoning_summary": "核对当前桌况",
        "violations": list(violations), "item_reviews": [{
            "item_id": task_type, "approved": approved, "violations": list(violations),
            "suggested_safe_text": suggestion, "external_action_attributions": [], "follow_up_commitments": [],
        }],
    }, ensure_ascii=False)


def _delivery_scheduler(store, planner, reviewer, messenger):
    runtime = AgentRuntime(
        llm_client=planner, store=store, reply_self_review_enabled=True, reply_self_review_client=reviewer,
        trace_recorder=InMemoryTraceRecorder(),
    )
    return ScheduledAgentTaskScheduler(
        store, lambda task, trace_id: handle_late_arrival_delivery(runtime, messenger, task, trace_id),
        runtime.trace_recorder,
    )


def test_flexible_wait_and_eta_reminder_are_two_non_booked_responsibilities(store):
    """原桌人齐开时可单独征询等候，另由本人要求到点按实际缺口提醒。"""
    at = datetime.fromisoformat("2026-11-26T19:35:00+08:00")
    eta = at.replace(hour=20, minute=3)
    with using_clock(lambda: at):
        game = _seed(store, flexible=True, start=at.replace(minute=30), duration_hours=None)
        _input(store, "guest", "老板 看到19:30后红中1块那桌 还有位吗 我现在出门大概20:03到 能等到那时候吗",
               "ask-0022", "inquiry", at)
        _query(store, game, "inquiry", scope="personal")
        assert not _request(store, game, eta=eta).called
        _query(store, game, "inquiry")
        requested = _request(store, game, eta=eta)
        assert requested.allowed and requested.result["contact_started"] is False
        question, = _tasks(store, LATE_ARRIVAL_QUESTION_TASK_TYPE)
        assert question.subject_id == "host" and question.payload["arrival_is_estimate"] is True
        assert question.payload["expires_at"] == eta.isoformat()
        assert requested.result["late_arrival_request"]["planned_start_at"] is None
        assert _request(store, game, eta=eta).state_transitions == []
        assert not _tasks(store, TABLE_ETA_REMINDER_TASK_TYPE)
        _receipt(store, question)

    second = at + timedelta(minutes=2)
    args = {"game_id": game.game_id, "arrival_at": eta.isoformat(), "condition": "not_ready_or_no_seat"}
    call = ToolCall("schedule_table_eta_reminder", args)
    with using_clock(lambda: second):
        _input(store, "guest", "行 那我20:03左右到 要是人没齐或者没位了跟我说一声",
               "remind-0022", "remind", second)
        _query(store, game, "remind")
        result = schedule_table_eta_reminder(store, call, "remind", _private("guest"), "guest", "客人")
        assert result.called and result.allowed
        reminder, = _tasks(store, TABLE_ETA_REMINDER_TASK_TYPE)
        assert reminder.due_at == eta and reminder.subject_id == "guest" and reminder.payload["source_message_id"] == "remind-0022"
        assert not schedule_table_eta_reminder(store, call, "remind", _private("guest"), "guest", "客人").state_transitions
        assert late_arrival_delivery_context(store, reminder, at=second) is None
        assert late_arrival_context(store, conversation_id=_private("host"), sender_id="host", at=second).keys() == {
            "pending_late_arrival_decisions"
        }
        _input(store, "host", "可以等到八点零三", "answer-msg:host", "answer:host", second)
        assert _answer(store, "host", question).allowed
        update, = _tasks(store, LATE_ARRIVAL_UPDATE_TASK_TYPE)
        assert update.subject_id == "guest" and late_arrival_delivery_context(store, update, at=second)["decision"] == "accepted"
        assert late_arrival_seat_status(store, game=game, customer_id="guest", at=second) == "pending"
        update_text = "可以等到八点零三左右，还差三位，你先别出门。"
        planner = StaticAgentClient([json.dumps({"text": update_text}, ensure_ascii=False)])
        reviewer = StaticAgentClient([_review_result(update.task_type, suggestion=update_text)])
        messenger = Mock()
        messenger.send_private_message.return_value = "update-delivered"
        scheduler = _delivery_scheduler(store, planner, reviewer, messenger)
        assert scheduler.run_task_once(update.task_id, at=second) == 1
        prompt = planner.calls[0]["messages"]
        facts = json.loads(prompt[1]["content"])
        assert facts["missing_players"] == 3 and facts["departure_guidance"] == "wait_for_table_to_fill"
        assert "先别出门" in prompt[0]["content"]
        assert "不重复问顾客来不来" in prompt[0]["content"] and "你还来吗" not in prompt[0]["content"]
        assert messenger.send_private_message.call_args.args == ("guest", update_text)
        assert store.resolve_message_reference(conversation_id=_private("guest"), message_id="update-delivered").text == update_text
        assert not store.require_game(game.game_id).planned_start_at and store.require_game(game.game_id).remaining_seats() == 3
        assert late_arrival_seat_status(store, game=game, customer_id="guest", at=second) == "accepted"
    with using_clock(lambda: eta - timedelta(minutes=1)):
        store.join_game(game_id=game.game_id, customer_id="visitor", display_name="另一顾客", trace_id="control-roster-change")
    with using_clock(lambda: eta):
        target = late_arrival_delivery_context(store, reminder, at=eta)
        assert target["reminder_status"] == "not_ready" and target["reminder_remaining_seats"] == 2
        assert target["recipient"].customer_id == "guest"
        after = store.require_game(game.game_id)
        assert after.planned_start_at is None and after.planned_end_at is None and after.remaining_seats() == 2
        assert "guest" not in {person.customer_id for person in after.participants}
        assert late_arrival_delivery_context(store, reminder, at=eta + timedelta(minutes=10)) is None
        store.upsert_group_room_policy(GroupRoomPolicy(room_id=ROOM, channel=CHANNEL, outbound_enabled=False))
        assert late_arrival_delivery_context(store, reminder, at=eta) is None


def test_declined_wait_delivery_can_offer_another_table_after_actual_answer(store):
    """原桌实际拒绝才向询局人回告并征询另组意愿，原桌和席位保持。"""
    stamp = START - timedelta(minutes=10)
    text = "这桌等不到你，要不要按你的时间另组？"
    with using_clock(lambda: stamp):
        game = _seed(store, flexible=True, duration_hours=None)
        before = store.require_game(game.game_id).to_dict()
        _input(store, "guest", "我大概18:30到，这桌能等吗？", "wait-ask", "inquiry", stamp)
        _query(store, game, "inquiry")
        assert _request(store, game).allowed
        question, = _tasks(store, LATE_ARRIVAL_QUESTION_TASK_TYPE)
        _receipt(store, question)
        _input(store, "host", "我等不了这么晚", "answer-msg:host", "answer:host", stamp)
        assert _answer(store, "host", question, decision="declined").allowed
        update, = _tasks(store, LATE_ARRIVAL_UPDATE_TASK_TYPE)
        planner = StaticAgentClient([json.dumps({"text": text}, ensure_ascii=False)])
        reviewer = StaticAgentClient([_review_result(update.task_type, suggestion=text)])
        messenger = Mock()
        messenger.send_private_message.return_value = "decline-delivered"
        scheduler = _delivery_scheduler(store, planner, reviewer, messenger)

        assert scheduler.run_task_once(update.task_id, at=stamp) == 1
        assert scheduler.run_task_once(update.task_id, at=stamp) == 0
        receipt = late_arrival_delivery_receipt(store, update, at=stamp)
        assert receipt.recipient_id == "guest" and receipt.text == text
        messenger.send_private_message.assert_called_once()
        assert messenger.send_private_message.call_args.args == ("guest", text)
        assert "问要不要按顾客的时间另组一桌" in planner.calls[0]["messages"][0]["content"]
        assert "另组须等顾客同意" in planner.calls[0]["messages"][0]["content"]
        assert store.require_game(game.game_id).to_dict() == before and set(store.games) == {game.game_id}


@pytest.mark.parametrize(("condition", "fills", "should_deliver"), [
    ("not_ready_or_no_seat", False, True),
    ("not_ready_or_no_seat", True, False),
    ("no_seat", False, False),
])
def test_eta_reminder_after_guest_joins_uses_remaining_seats_and_actual_ownership(store, condition, fills, should_deliver):
    """已经占位的本人仍收到约好的缺人提醒，不能把满桌当作他没座。"""
    stamp = START - timedelta(minutes=10)
    text = "这桌现在还差两位，先别出门。"
    with using_clock(lambda: stamp):
        game = _seed(store, flexible=True, duration_hours=None)
        request = ("我大概18:30到 没位了跟我说" if condition == "no_seat"
                   else "我大概18:30到 人没齐或者没位了跟我说")
        _input(store, "guest", request, "eta-before-seat", "remind-before-seat", stamp)
        _query(store, game, "remind-before-seat")
        task, _ = store.ensure_table_eta_reminder(game_id=game.game_id, sender_id="guest",
            conversation_id=_private("guest"), at=stamp, condition=condition,
            arrival_at=ETA, trace_id="remind-before-seat")
    with using_clock(lambda: stamp + timedelta(minutes=1)):
        store.join_game(game_id=game.game_id, customer_id="guest", display_name="客人", trace_id="guest-joins-later")
        if fills:
            for visitor in ("third", "fourth"):
                store.join_game(game_id=game.game_id, customer_id=visitor, display_name=visitor, trace_id=visitor)
    planner = StaticAgentClient([json.dumps({"text": text}, ensure_ascii=False)])
    reviewer = StaticAgentClient([_review_result(task.task_type, suggestion=text)])
    messenger = Mock()
    messenger.send_private_message.return_value = "eta-after-seat"
    scheduler = _delivery_scheduler(store, planner, reviewer, messenger)
    with using_clock(lambda: ETA):
        assert scheduler.run_task_once(task.task_id, at=ETA) == 1
        assert scheduler.run_task_once(task.task_id, at=ETA) == 0
        receipt = late_arrival_delivery_receipt(store, task, at=ETA)
    if should_deliver:
        assert receipt.recipient_id == "guest" and receipt.text == text
        assert messenger.send_private_message.call_args.args == ("guest", text)
        facts = json.loads(planner.calls[0]["messages"][1]["content"])
        assert facts == {"availability": "not_ready", "missing_players": 2, "seat_reserved": True}
    else:
        assert receipt is None and not planner.calls
        messenger.send_private_message.assert_not_called()
    assert store.require_game(game.game_id).remaining_seats() == (0 if fills else 2)


@pytest.mark.parametrize("second_draft", ["approved", "unsafe", "repeated", "unrelated"])
def test_eta_reminder_rewrites_unverified_action_and_delivers_only_fresh_approval(store, second_draft):
    """到点的真实桌况可重新写成短提醒，未经独立复审的原稿和建议均不会发出。"""
    stamp = START - timedelta(minutes=10)
    with using_clock(lambda: stamp):
        game = _seed(store, flexible=True, duration_hours=None)
        _input(store, "guest", "我大概18:30到 人没齐或没位跟我说", "eta-0022", "remind-0022", stamp)
        _query(store, game, "remind-0022")
        task, _ = store.ensure_table_eta_reminder(game_id=game.game_id, sender_id="guest",
            conversation_id=_private("guest"), at=stamp, condition="not_ready_or_no_seat",
            arrival_at=ETA, trace_id="remind-0022")
    original = "刚帮你复查了下，11月26日17:30后这桌还差三位，没开。"
    suggestion = "这桌没凑齐。"
    revised = original if second_draft == "repeated" else "这桌现在还差三位。"
    violations = ("unsupported_action_claim", "unrequested_query_action")
    if second_draft == "unrelated":
        violations = ("semantic_contradiction", "unverified_external_action")
    planner = StaticAgentClient([json.dumps({"text": body}, ensure_ascii=False) for body in (original, revised)])
    reviews = [_review_result(task.task_type, violations=violations, suggestion=suggestion)]
    if second_draft == "approved":
        reviews.append(_review_result(task.task_type, suggestion=revised))
    elif second_draft == "unsafe":
        reviews.append(_review_result(task.task_type, violations=("semantic_contradiction",), suggestion=suggestion))
    reviewer = StaticAgentClient(reviews)
    messenger = Mock()
    messenger.send_private_message.return_value = "eta-delivered"
    scheduler = _delivery_scheduler(store, planner, reviewer, messenger)
    with using_clock(lambda: ETA):
        assert scheduler.run_task_once(task.task_id, at=ETA - timedelta(seconds=1)) == 0
        assert scheduler.run_task_once(task.task_id, at=ETA) == 1
        assert scheduler.run_task_once(task.task_id, at=ETA) == 0
    assert len(planner.calls) == (1 if second_draft == "unrelated" else 2)
    first_prompt = planner.calls[0]["messages"]
    assert json.loads(first_prompt[1]["content"]) == {
        "availability": "not_ready", "missing_players": 3, "seat_reserved": False,
    }
    if second_draft != "unrelated":
        second_prompt = planner.calls[1]["messages"]
        assert first_prompt == second_prompt[:2]
        assert original not in str(second_prompt) and suggestion not in str(second_prompt)
        assert set(json.loads(second_prompt[2]["content"])["violations"]) == set(violations)
    review_payloads = [json.loads(call["messages"][-1]["content"]) for call in reviewer.calls]
    assert [payload["review_items"][0]["text"] for payload in review_payloads] == (
        [original] if second_draft in {"repeated", "unrelated"} else [original, revised])
    for payload in review_payloads:
        message = payload["current_message"]
        assert message["text"] == "" and message["metadata"]["input_source"] == "system_trigger"
        assert payload["review_items"][0]["recipient_id"] == "guest"
    saved = store.scheduled_tasks[task.task_id]
    if second_draft == "approved":
        assert saved.status == ScheduledTaskStatus.COMPLETED
        messenger.send_private_message.assert_called_once()
        assert messenger.send_private_message.call_args.args == ("guest", revised)
        receipt = store.resolve_message_reference(conversation_id=_private("guest"), message_id="eta-delivered")
        assert receipt.recipient_id == "guest" and receipt.text == revised
    else:
        assert saved.status == ScheduledTaskStatus.PENDING
        messenger.send_private_message.assert_not_called()
        assert store.resolve_message_reference(conversation_id=_private("guest"), message_id=task.idempotency_key) is None
    assert store.require_game(game.game_id).remaining_seats() == 3


def test_eta_reminder_conditions_replacement_and_scope(store):
    """改约时间保留一份新任务，未命中或过期时不外发，当前查到的只能是原桌。"""
    stamp = START - timedelta(minutes=10)
    with using_clock(lambda: stamp):
        game = _seed(store, flexible=True, duration_hours=None)
        _input(store, "guest", "我大概18:30到 没位了跟我说", "eta-1", "eta-trace-1", stamp)
        _query(store, game, "eta-trace-1", scope="personal")
        args = dict(game_id=game.game_id, sender_id="guest", conversation_id=_private("guest"),
                    at=stamp, condition="no_seat")
        with pytest.raises(ValueError, match="唯一一张原桌"):
            store.ensure_table_eta_reminder(**args, arrival_at=ETA, trace_id="eta-trace-1")
        _query(store, game, "eta-trace-1")
        first, _ = store.ensure_table_eta_reminder(**args, arrival_at=ETA, trace_id="eta-trace-1")
        assert late_arrival_delivery_context(store, first, at=ETA) is None  # 仍有空席，不命中没位
        _input(store, "guest", "改一下 我大概18:31到 没位了跟我说", "eta-2", "eta-trace-2", stamp)
        _query(store, game, "eta-trace-2")
        later, _ = store.ensure_table_eta_reminder(**args, arrival_at=ETA + timedelta(minutes=1), trace_id="eta-trace-2")
        assert later.payload["previous_reminder_id"] == first.task_id
        store.update_game_status(game_id=game.game_id, status="cancelled", reason="受控原桌取消", trace_id="control-cancel")
        assert late_arrival_delivery_context(store, first, at=ETA) is None
        target = late_arrival_delivery_context(store, later, at=later.due_at)
        assert target["reminder_status"] == "unavailable" and target["recipient"].customer_id == "guest"
        assert late_arrival_delivery_context(store, later, at=later.due_at + timedelta(minutes=10)) is None


@pytest.mark.parametrize(("text", "asked", "expected"), [
    ("老板好 今晚七点半那桌杭麻一块的底 还有位吗 我到七点半稍晚一点 能先留一个吗", None, None),
    ("我19:45才下班 可能晚点到 这桌能等吗？", None, None),
    ("我朋友19:45能到，我还不确定。", None, None),
    ("我朋友要19:45才到，我还没定", None, None),
    ("同伴最早19:45到，我还没定", None, None),
    ("我不会19:45到", None, None),
    ("我带朋友19:45到", None, False),
    ("我跟朋友19:45到", None, False),
    ("我朋友19:40到，我19:45到", None, False),
    ("我19:45左右能到", None, True),
    ("我19:45到不了，帮我问下。", None, None),
    ("我大概19:45能到，能不能等一下？", None, True),
    ("大概19:45", "same_table", True),
    ("大概19:45", "another_table", None),
    ("大概19:45", None, None),
])
def test_late_arrival_requires_actual_customer_time_and_preserves_an_estimate(store, text, asked, expected):
    """原话不含精确到店或同桌问话时，不能将模型指定的19:45写成待派发时点。"""
    at = datetime.fromisoformat("2026-11-26T19:05:00+08:00")
    arrival = at.replace(minute=45)
    with using_clock(lambda: at):
        game = _seed(store, duration_hours=None, start=at.replace(minute=30))
        if asked:
            lookup = {"game_type": "hangzhou_mahjong", "stake": "2", "base_stake": 2.0, "stake_label": "2",
                      "start_time_kind": "scheduled"}
            store.append_assistant_turn(_private("guest"), "七点半那桌还有位。你大概几点能到？", "prior",
                metadata={"delivery_status": "delivered", "delivered_game_offer": {
                    "recipient_id": "guest", "game_id": game.game_id if asked == "same_table" else "different",
                    "terms": {**lookup, "planned_start_at": game.planned_start_at.isoformat()},
                    "game_reference_only": True,
                }})
        _input(store, "guest", text, "v8-0235", "inquiry", at)
        _query(store, game, "inquiry")
        before = store.require_game(game.game_id).to_dict()
        request = _request(store, game, eta=arrival)
        assert store.require_game(game.game_id).to_dict() == before
        questions = _tasks(store, LATE_ARRIVAL_QUESTION_TASK_TYPE)
        if expected is None:
            assert not request.called and not request.allowed and not questions
            assert request.result["validation_error"]["code"] == "late_arrival_customer_clock_required"
        else:
            question, = questions
            assert request.called and request.result["contact_started"] is False
            assert request.result["late_arrival_request"].get("arrival_is_estimate", False) is expected
            context = tool_result_for_context(request)["result"]["late_arrival_request"]
            assert context.get("arrival_is_estimate", False) is expected
            assert question.payload["arrival_at"] == arrival.isoformat()
            assert question.payload.get("arrival_is_estimate", False) is expected


def test_late_arrival_hides_unagreed_duration_and_rejects_incomplete_lookup(store):
    """截断搜索不能证明唯一，同桌的内部占用预估也不能冒充约定散场。"""
    with using_clock(lambda: TOUCH):
        game = _seed(store, duration_hours=None)
        _input(store, "guest", "我六点半到，能搭就算我。", "ask-msg", "inquiry", TOUCH)
        _query(store, game, "inquiry", truncated=True)
        refused = _request(store, game)
        assert not refused.called and not refused.allowed
        assert not _tasks(store, LATE_ARRIVAL_QUESTION_TASK_TYPE)
        assert tool_result_for_context(refused)["result"]["late_arrival_request"]["status"] == "unavailable"

        _query(store, game, "inquiry")
        result = _request(store, game)
        assert result.called and result.allowed and game.planned_end_at is not None
        assert "planned_end_at" not in result.result["late_arrival_request"]
        assert "remaining_play_minutes" not in result.result["late_arrival_request"]


@pytest.mark.parametrize("reachable", [True, False])
def test_v4_0022_missing_current_lookup_can_retry_same_key_without_double_arranging(store, reachable):
    """按同一来话补查原桌后可重领尚无副作用的调用，仍由后端核对联系人边界。"""
    at = datetime.fromisoformat("2026-11-25T19:37:00+08:00")
    start, arrival = at.replace(minute=30), at.replace(minute=52)
    message = UserMessage(_private("guest"), "guest", "客人", "要的 麻烦帮我问下这桌能不能等到我19:52到 谢谢",
                          message_id="late-arrival-input", sent_at=at)
    trace = InMemoryTraceRecorder()
    gateway = ToolGateway(store, trace_recorder=trace)
    service = ToolExecutionService(store, gateway, trace)

    def submit(call, step):
        goal = AgentAction("核实顾客晚到", "needs_tool", "按同桌现状核对", tool_calls=[call])
        result, = service.execute_tool_calls(goal, message=message, trace_id="v4-late-arrival",
            previous_step_tool_results=[], step_index=step, run_id="v4-late-run",
            run_version=store.conversation_version(message.conversation_id)).tool_results
        return result

    with using_clock(lambda: at):
        game = _seed(store, peer=not reachable, reachable=reachable, duration_hours=None, start=start)
        store.update_game_requirement(game_id=game.game_id, requirement_patch={"max_duration_hours": 2.5},
            reason="原桌约定最迟可用时间", trace_id="table-cap")
        game_before = store.require_game(game.game_id)
        assert game_before.planned_end_at == at.replace(hour=22, minute=0)
        store.append_user_turn(message, "v4-late-arrival")

        def request(step):
            return submit(ToolCall("request_late_arrival", {"game_id": game.game_id, "arrival_at": arrival.isoformat()},
                                   call_id=f"late-{step}"), step)

        first = request(1)
        assert not first.called and not first.allowed and not first.deduplicated
        assert first.result["retryable_no_effect"] is True
        assert first.result["validation_error"]["code"] == "late_arrival_current_table_lookup_required"
        assert "无需再问" in tool_result_for_context(first)["result"]["instruction"]
        assert not _tasks(store, LATE_ARRIVAL_QUESTION_TASK_TYPE)

        wrong = submit(ToolCall("search_current_games", {"lookup_scope": "specific_table",
            "requirement": {"game_type": "sichuan_mahjong"}}, call_id="not-this-table"), 2)
        assert wrong.called and wrong.allowed and not wrong.result["matches"]
        absent = request(3)
        assert not absent.called and not absent.allowed and not absent.deduplicated
        assert absent.result["retryable_no_effect"] is True and not _tasks(store, LATE_ARRIVAL_QUESTION_TASK_TYPE)

        read = submit(ToolCall("search_current_games", {"lookup_scope": "specific_table", "requirement": {
            "game_type": "hangzhou_mahjong", "planned_start_at": start.isoformat(), "start_time_kind": "scheduled",
        }}, call_id="original-table"), 4)
        assert read.called and read.allowed
        only, = read.result["matches"]
        assert only["match_kind"] == "exact" and only["game"]["game_id"] == game.game_id
        retried = request(5)
        replay = request(6)

        assert retried.called is retried.allowed is reachable and not retried.deduplicated
        assert "retryable_no_effect" not in retried.result
        assert replay.called is replay.allowed is reachable and replay.deduplicated
        assert first.idempotency_key == absent.idempotency_key == retried.idempotency_key == replay.idempotency_key
        assert store.require_game(game.game_id).to_dict() == game_before.to_dict()
        if reachable:
            assert retried.result["late_arrival_request"]["status"] == "queued"
            assert retried.result["contact_started"] is False
            question, = _tasks(store, LATE_ARRIVAL_QUESTION_TASK_TYPE)
            assert question.subject_id == "host" and question.payload["source_message_id"] == message.message_id
            assert question.payload["arrival_at"] == arrival.isoformat()
        else:
            assert "联系人授权不足" in retried.error and not _tasks(store, LATE_ARRIVAL_QUESTION_TASK_TYPE)


@pytest.mark.parametrize("same_instant_duplicate", [False, True])
def test_v8_0022_dated_lookup_disambiguates_late_arrival_without_changing_seats(store, same_instant_duplicate):
    """同钟点的隔日桌不能混入确切日期查局，同一瞬时仍有两桌时继续拒绝联系。"""
    at = datetime.fromisoformat("2026-11-26T19:35:00+08:00")
    start = "2026-11-26T19:30:00+08:00"
    next_start = "2026-11-27T19:30:00+08:00"
    arrival = "2026-11-26T20:03:00+08:00"
    trace_id = "dated-late-arrival"
    message = UserMessage(_private("guest"), "guest", "客人",
        "老板好 七点半那桌杭麻1到3块无烟的我20点03分能到 晚一点还能搭吗",
        message_id="dated-inquiry", sent_at=at)
    trace = InMemoryTraceRecorder()
    service = ToolExecutionService(store, ToolGateway(store, trace_recorder=trace), trace)
    terms = {"game_type": "hangzhou_mahjong", "stake_range": {"min": 1, "max": 3},
             "smoke_preference": "no_smoking", "start_time_kind": "scheduled", "start_time": "19:30"}

    def submit(name, arguments, step):
        action = AgentAction("核实晚到", "needs_tool", "沿用当前原桌条件", tool_calls=[
            ToolCall(name, arguments, call_id=f"step-{step}"),
        ])
        return service.execute_tool_calls(action, message=message, trace_id=trace_id,
            previous_step_tool_results=[], step_index=step, run_id="dated-inquiry-run",
            run_version=store.conversation_version(message.conversation_id)).tool_results[0]

    def lookup(requirement, step):
        report = submit("search_current_games", {"lookup_scope": "specific_table", "requirement": requirement}, step)
        assert report.called and report.allowed
        return report.result, {row["game"]["game_id"] for row in report.result["matches"]}

    with using_clock(lambda: at):
        original = _seed(store, duration_hours=None, start=datetime.fromisoformat(start))
        store.update_game_requirement(game_id=original.game_id, requirement_patch={**terms, "max_duration_hours": 2.5},
            reason="写入原桌条件", trace_id="table-terms")
        tomorrow, _ = store.create_game(conversation_id=_private("tomorrow"), requirement={**terms, "stake_range": {"min": 2, "max": 3}, "planned_start_at": next_start}, trace_id="tomorrow-table", known_players=[{"customer_id": "tomorrow", "display_name": "另一桌"}], registered_by_customer_id="tomorrow")
        store.append_user_turn(message, trace_id)
        request = {"game_id": original.game_id, "arrival_at": arrival}
        _, undated = lookup(terms, 1)
        assert undated == {original.game_id, tomorrow.game_id}
        denied = submit("request_late_arrival", request, 2)
        assert denied.result["validation_error"]["code"] == "late_arrival_current_table_lookup_required"
        assert not _tasks(store, LATE_ARRIVAL_QUESTION_TASK_TYPE)
        _, other_day = lookup({**terms, "planned_start_at": next_start}, 3)
        assert other_day == {tomorrow.game_id}
        duplicate_ids = set()
        if same_instant_duplicate:
            duplicate, _ = store.create_game(conversation_id=_private("duplicate"), requirement={**terms, "planned_start_at": start}, trace_id="same-opening-table", known_players=[{"customer_id": "duplicate", "display_name": "同一晚另一桌"}], registered_by_customer_id="duplicate")
            duplicate_ids.add(duplicate.game_id)
        before = {key: game.to_dict() for key, game in store.games.items()}
        precise, exact = lookup({**terms, "planned_start_at": start}, 4)
        assert exact == {original.game_id} | duplicate_ids
        assert "planned_start_at" in precise["customer_reply_contract"]["evidence_scope"]["applied_filter_fields"]
        _, equivalent = lookup({**terms, "planned_start_at": "2026-11-26T11:30:00+00:00"}, 5)
        assert equivalent == exact
        result = submit("request_late_arrival", request, 6)
        assert result.called is result.allowed is not same_instant_duplicate
        assert result.result["contact_started"] is False
        assert {key: game.to_dict() for key, game in store.games.items()} == before
        if same_instant_duplicate:
            assert result.result["validation_error"]["code"] == "late_arrival_current_table_lookup_required"
            assert not _tasks(store, LATE_ARRIVAL_QUESTION_TASK_TYPE)
        else:
            assert result.result["late_arrival_request"]["status"] == "queued"
            question, = _tasks(store, LATE_ARRIVAL_QUESTION_TASK_TYPE)
            assert question.aggregate_id == original.game_id and question.subject_id == "host"
            assert question.payload["source_message_id"] == message.message_id
            assert question.payload["arrival_at"] == arrival


def test_late_arrival_requires_real_receipts_and_all_confirmed_contacts(store):
    with using_clock(lambda: TOUCH):
        game = _seed(store, peer=True)
        before = store.require_game(game.game_id).to_dict()
        _input(store, "guest", "我六点半到，能帮我问问这桌能否补吗？", "ask-msg", "inquiry", TOUCH)
        _query(store, game, "inquiry")
        first = _request(store, game)
        assert first.result["late_arrival_request"]["status"] == "queued"
        assert first.result["contact_started"] is False
        own, = late_arrival_context(store, conversation_id=_private("guest"), sender_id="guest",
                                           at=TOUCH)["current_late_arrival_requests"]
        assert own == first.result["late_arrival_request"]
        assert own["planned_end_at"] == (START + timedelta(hours=4)).isoformat()
        assert own["remaining_play_minutes"] == 180
        compact = tool_result_for_context(first)
        assert compact["result"]["late_arrival_request"] == own
        assert compact["result"]["contact_started"] is False
        assert all(item["entity_id"] is None for item in compact["state_transitions"])
        assert len(first.state_transitions) == 2
        assert not _request(store, game).state_transitions
        questions = {task.subject_id: task for task in _tasks(store, LATE_ARRIVAL_QUESTION_TASK_TYPE)}
        assert set(questions) == {"peer", "host"}
        for role, task in questions.items():
            assert task.conversation_id == _private(role)
            assert late_arrival_delivery_context(store, task, at=TOUCH)["recipient"].customer_id == role
        assert late_arrival_context(store, conversation_id=_private("host"), sender_id="host", at=TOUCH) == {}
        assert late_arrival_seat_status(store, game=game, customer_id="guest", at=TOUCH) == "queued"
        with pytest.raises(LateParticipationRequiresConfirmation) as pending_seat:
            store.join_game(game_id=game.game_id, customer_id="guest", display_name="客人", trace_id="before-receipts")
        assert pending_seat.value.status == "queued"
    delivered_at = TOUCH + timedelta(hours=3)
    with using_clock(lambda: delivered_at):
        for account, question in questions.items():
            _receipt(store, question)
            own = late_arrival_context(store, conversation_id=_private(account), sender_id=account, at=delivered_at)
            pending, = own["pending_late_arrival_decisions"]
            assert pending["question_message_id"] == question.idempotency_key
            assert "客人" not in json.dumps(own, ensure_ascii=False)
        assert _request(store, game).result["contact_started"] is True
        assert not _answer(store, "host", questions["host"]).allowed
        assert not late_arrival_context(store, conversation_id=_private("host"), sender_id="guest", at=delivered_at)
    reply_at = delivered_at + timedelta(minutes=1)
    with using_clock(lambda: reply_at):
        _input(store, "host", "可以", "answer-msg:host", "answer:host", reply_at)
        host = _answer(store, "host", questions["host"])
        assert host.result["late_arrival_decision"]["status"] == "pending"
        assert not _tasks(store, LATE_ARRIVAL_UPDATE_TASK_TYPE)
        _input(store, "peer", "我同意", "answer-msg:peer", "answer:peer", reply_at)
        assert not _answer(store, "peer", questions["host"]).allowed
        peer = _answer(store, "peer", questions["peer"])
        assert peer.result["late_arrival_decision"]["status"] == "accepted"
        assert not _answer(store, "peer", questions["peer"]).state_transitions
        update, = _tasks(store, LATE_ARRIVAL_UPDATE_TASK_TYPE)
        assert update.subject_id == "guest"
        assert update.payload["decision"] == "accepted"
        assert late_arrival_seat_status(store, game=game, customer_id="guest", at=reply_at) == "pending"
        _receipt(store, update)
        assert late_arrival_seat_status(store, game=game, customer_id="guest", at=reply_at) == "accepted"
        assert late_arrival_seat_status(store, game=game, customer_id="other", at=reply_at) is None
        assert late_arrival_seat_status(store, game=game, customer_id="guest", at=ETA) == "stale"
        expired_context = late_arrival_context(store, conversation_id=_private("guest"), sender_id="guest", at=ETA)
        old_request, = expired_context["current_late_arrival_requests"]
        assert old_request["game_id"] == game.game_id and old_request["status"] == "arrival_elapsed"
        assert store.require_game(game.game_id).to_dict() == before

    confirmed_at = START + timedelta(minutes=20)
    with using_clock(lambda: confirmed_at):
        with pytest.raises(LateParticipationRequiresConfirmation) as wrong_candidate:
            store.join_game(game_id=game.game_id, customer_id="other", display_name="另一位客户", trace_id="foreign")
        assert wrong_candidate.value.status == "unverified"
        with pytest.raises(LateParticipationRequiresConfirmation) as two_seats:
            store.join_game(game_id=game.game_id, customer_id="guest", display_name="客人", seat_count=2, trace_id="two")
        assert two_seats.value.status == "seat_count_not_approved"
        assert store.require_game(game.game_id).to_dict() == before

        _input(store, "guest", "那我六点半到，给我留一个。", "guest-confirmed", "candidate-join", confirmed_at)
        joined = ToolGateway(store).execute(ToolCall("join_game", {
            "game_id": game.game_id, "customer_id": "guest", "display_name": "客人", "seat_count": 1,
        }), trace_id="candidate-join", conversation_id=_private("guest"), sender_id="guest", sender_name="客人",
            source_message_id="guest-confirmed", step_index=1)
        assert joined.called and joined.allowed and joined.error is None
        persisted = store.require_game(game.game_id)
        assert persisted.planned_start_at == START and persisted.actual_started_at is None
        assert persisted.remaining_seats() == 1
        assert [person.status for person in persisted.participants if person.customer_id == "guest"] == ["confirmed"]


@pytest.mark.parametrize("condition", ["no_search", "ambiguous", "other_trace", "no_channel", "past_eta", "group_source"])
def test_late_arrival_denies_untrusted_source_or_unworkable_request(store, condition):
    with using_clock(lambda: TOUCH):
        game = _seed(store, peer=condition == "no_channel", reachable=condition != "no_channel")
        _input(store, "guest", "我六点半到，能问问吗？", "ask-msg", "inquiry", TOUCH,
               metadata={"source": "group", "room_id": ROOM} if condition == "group_source" else None)
        if condition != "no_search":
            _query(store, game, "unrelated" if condition == "other_trace" else "inquiry",
                   other_match=condition == "ambiguous")
        result = _request(store, game, eta=TOUCH if condition == "past_eta" else ETA)
        assert not result.allowed and not result.called and not result.state_transitions
        assert result.result["contact_started"] is False
        assert not _tasks(store, LATE_ARRIVAL_QUESTION_TASK_TYPE)


@pytest.mark.parametrize("private", [True, False])
def test_booked_late_arrival_needs_no_open_pool_lookup_and_keeps_original_seat(store, private):
    """原桌已经满席时，本人私聊的晚到误调用可直接停止；群消息无权获得席位结论。"""
    with using_clock(lambda: TOUCH):
        game = _seed(store, peer=True)
        for customer in ("guest", "fourth"):
            store.join_game(game_id=game.game_id, customer_id=customer, display_name=customer, trace_id="booked")
        booked = store.require_game(game.game_id)
        assert booked.status.value == "ready" and booked.remaining_seats() == 0
        _input(store, "guest", "我赶不上五点半，六点半到行吗？", "late-booked", "inquiry", TOUCH,
               metadata=None if private else {"source": "group", "room_id": ROOM})
        prior_tasks = store.scheduled_tasks.copy()
        result = _request(store, game)
        code = "late_arrival_already_seated" if private else "late_arrival_current_table_lookup_required"
        assert result.result["validation_error"]["code"] == code
        assert result.result.get("retryable_no_effect", False) is (not private)
        assert not result.allowed and not result.called and not result.state_transitions
        assert not result.result["contact_started"] and store.scheduled_tasks == prior_tasks
        assert store.require_game(game.game_id).to_dict() == booked.to_dict()


def test_wrong_recipient_receipt_cannot_enable_answer(store):
    with using_clock(lambda: TOUCH):
        game = _seed(store)
        _input(store, "guest", "我六点半到，问问这桌吧。", "ask-msg", "inquiry", TOUCH)
        _query(store, game, "inquiry")
        assert _request(store, game).allowed
        question, = _tasks(store, LATE_ARRIVAL_QUESTION_TASK_TYPE)
        _receipt(store, question, recipient="other")
        _input(store, "host", "可以", "answer-msg:host", "answer:host", TOUCH)
        assert not _answer(store, "host", question).allowed
        assert not _tasks(store, LATE_ARRIVAL_UPDATE_TASK_TYPE)


def test_new_arrival_proposal_supersedes_old_questions_at_same_clock(store):
    with using_clock(lambda: TOUCH):
        game = _seed(store)
        _input(store, "guest", "六点半我能到，问问吧", "old-ask", "inquiry", TOUCH)
        _query(store, game, "inquiry")
        assert _request(store, game).allowed
        old, = _tasks(store, LATE_ARRIVAL_QUESTION_TASK_TYPE)
        _receipt(store, old)
        new_eta = ETA + timedelta(minutes=10)
        _input(store, "guest", "来不及，问下六点四十行么", "new-ask", "revised-inquiry", TOUCH)
        _query(store, game, "revised-inquiry")
        assert _request(store, game, trace_id="revised-inquiry", eta=new_eta).allowed
        current = next(task for task in _tasks(store, LATE_ARRIVAL_QUESTION_TASK_TYPE) if task.task_id != old.task_id)
        assert late_arrival_delivery_context(store, old, at=TOUCH) is None
        assert late_arrival_delivery_context(store, current, at=TOUCH)["arrival_at"] == new_eta
        own = late_arrival_context(store, conversation_id=_private("guest"), sender_id="guest", at=TOUCH)
        assert [row["arrival_at"] for row in own["current_late_arrival_requests"]] == [new_eta.isoformat()]
        _input(store, "host", "可以", "answer-msg:host", "answer:host", TOUCH)
        assert not _answer(store, "host", old).allowed
        assert not _tasks(store, LATE_ARRIVAL_UPDATE_TASK_TYPE)


def test_revoked_host_consent_cannot_support_seat_after_result_delivery(store):
    with using_clock(lambda: TOUCH):
        game = _seed(store)
        _input(store, "guest", "六点半能到，问下还能补不", "ask-msg", "inquiry", TOUCH)
        _query(store, game, "inquiry")
        assert _request(store, game).allowed
        question, = _tasks(store, LATE_ARRIVAL_QUESTION_TASK_TYPE)
        _receipt(store, question)
    at = TOUCH + timedelta(minutes=1)
    with using_clock(lambda: at):
        _input(store, "host", "六点半可以", "answer-msg:host", "answer:host", at)
        assert _answer(store, "host", question).allowed
        update, = _tasks(store, LATE_ARRIVAL_UPDATE_TASK_TYPE)
        _receipt(store, update)
        assert late_arrival_seat_status(store, game=game, customer_id="guest", at=at) == "accepted"
        assert store.invalidate_message_context(_private("host"), "host", "answer-msg:host", trace_id="recall")
        assert late_arrival_seat_status(store, game=game, customer_id="guest", at=at) != "accepted"
