"""用真实任务、送达回执和两个存储验证逐席协商的私聊边界。"""

from datetime import datetime, timedelta
from hashlib import sha256
import json
from unittest.mock import Mock

import pytest

from mahjong_agent_runtime import AgentRuntime, InMemoryAgentStore, SQLiteAgentStore, StaticAgentClient, UserMessage
from mahjong_agent_runtime.domains.table_condition_negotiation import (
    TABLE_CONDITION_QUESTION,
    TABLE_CONDITION_UPDATE,
    _conditions,
    _roster,
    table_condition_delivery_receipt,
)
from mahjong_agent_runtime.group_chat.models import ChannelIdentity, GameConversationLink, GroupRoomPolicy
from mahjong_agent_runtime.group_chat.table_condition_delivery import handle_table_condition_delivery
from mahjong_agent_runtime.models import ScheduledAgentTask, ScheduledTaskStatus, using_clock
from mahjong_agent_runtime.scheduled_tasks import ScheduledAgentTaskScheduler


AT = datetime.fromisoformat("2026-11-26T19:05:00+08:00")
ORIGINAL = AT.replace(minute=30)
PROPOSED = AT.replace(hour=20, minute=0)
CHANGES = {"start_time": PROPOSED.isoformat(), "smoke_preference": "no_smoking"}


@pytest.fixture(params=["memory", "sqlite"])
def store(request, tmp_path):
    with using_clock(lambda: AT):
        if request.param == "memory":
            yield InMemoryAgentStore()
            return
        db = SQLiteAgentStore(tmp_path / "delivery.sqlite")
        try:
            yield db
        finally:
            db._connection.close()


def _seed_notice(store, outcome):
    joined = outcome == "joined"
    store.upsert_group_room_policy(GroupRoomPolicy(room_id="group", channel="wechaty"))
    for user in ("host", "guest"):
        store.upsert_channel_identity(ChannelIdentity("wechaty", f"channel-{user}", user,
            public_name=f"private-name-{user}", private_conversation_id=f"dm:{user}", can_private_message=True))
    game, _ = store.create_game(conversation_id="dm:host", requirement={"game_type": "hangzhou_mahjong", "stake": "1",
                     "start_time_kind": "scheduled", "planned_start_at": (PROPOSED if joined else ORIGINAL).isoformat(),
                     "smoke_preference": "no_smoking" if joined else "any"}, trace_id="seed-table", known_players=[{"customer_id": "host", "display_name": "private-name-host"}, *([{"customer_id": user, "display_name": f"private-name-{user}", "seat_count": 1}
                       for user in (("host", "guest") if joined else ("host",))])], registered_by_customer_id="host")
    store.link_game_conversation(GameConversationLink(
        "origin", game.game_id, "dm:host", "group", "host", "private_board_created",
    ))
    store.append_user_turn(UserMessage("dm:guest", "guest", "private-name-guest", "不能投影的顾客来话",
                                       "candidate-source", AT), "candidate-trace")
    question = outcome == "pending"
    task_type = TABLE_CONDITION_QUESTION if question else TABLE_CONDITION_UPDATE
    recipient = "host" if question else "guest"
    recipient_key = sha256(recipient.encode()).hexdigest()[:24]
    task_id = f"proposal:question:{recipient_key}" if question else "proposal:update"
    task = ScheduledAgentTask(task_id, task_type, "game", game.game_id, f"dm:{recipient}",
        recipient, f"private-name-{recipient}", AT, task_id, {
            "proposal_id": "proposal", "room_id": "group", "candidate_id": "guest", "candidate_conversation_id": "dm:guest",
            "candidate_name": "private-name-guest", "proposed_conditions": CHANGES, "table_conditions": _conditions(game),
            "accepted_conditions": _conditions(game), "roster": _roster(game), "source_message_id": "candidate-source",
            "source_trace_id": "candidate-trace", "join_authorized": outcome != "accepted_for_inquiry",
            "expires_at": (AT + timedelta(minutes=5)).isoformat(), "outcome": outcome,
        })
    store.save_follow_up_task(task, trace_id="seed-notice")
    return game, task


def _review(task_type, text, violation=None):
    violations = [violation] if violation else []
    return json.dumps({
        "approved": not violations, "needs_human": False, "reasoning_summary": "核对当前提案",
        "violations": violations, "item_reviews": [{
            "item_id": task_type, "approved": not violations,
            "violations": violations, "suggested_safe_text": text, "external_action_attributions": [],
            "follow_up_commitments": [],
        }],
    }, ensure_ascii=False)


def _delivery(store, planner, reviewer, messenger):
    runtime = AgentRuntime(llm_client=planner, store=store, reply_self_review_enabled=True,
                           reply_self_review_client=reviewer)
    return ScheduledAgentTaskScheduler(store,
        lambda task, trace_id: handle_table_condition_delivery(runtime, messenger, task, trace_id),
        runtime.trace_recorder)


@pytest.mark.parametrize(("outcome", "text"), [
    ("pending", "七点半那桌，有人问能不能改八点、无烟，你可以吗？"),
    ("joined", "八点无烟给你记上了，还差两位，你先别跑。"),
    ("accepted_for_inquiry", "同桌接受八点无烟，你要按这个条件加入吗？"),
    ("declined", "这桌时间谈不拢，要不要按你的时间另组？"),
])
def test_condition_notices_bind_actual_private_receipt_to_proposal(store, outcome, text):
    """对外送达的原提案字段、当前真实席位和收件人由各自证据支撑。"""
    game, task = _seed_notice(store, outcome)
    before = store.require_game(game.game_id).to_dict()
    planner = StaticAgentClient([json.dumps({"text": text}, ensure_ascii=False)])
    reviewer = StaticAgentClient([_review(task.task_type, text)])
    messenger = Mock()
    messenger.send_private_message.return_value = "confirmed-delivery"
    scheduler = _delivery(store, planner, reviewer, messenger)
    assert scheduler.run_task_once(task.task_id, at=AT - timedelta(seconds=1)) == 0
    assert scheduler.run_task_once(task.task_id, at=AT) == 1
    assert store.scheduled_tasks[task.task_id].status == ScheduledTaskStatus.COMPLETED
    assert scheduler.run_task_once(task.task_id, at=AT) == 0
    messenger.send_private_message.assert_called_once()
    assert messenger.send_private_message.call_args.args == (f"channel-{task.subject_id}", text)
    assert messenger.send_private_message.call_args.kwargs["metadata"]["draft_id"] == task.idempotency_key
    receipt = table_condition_delivery_receipt(store, task, at=AT)
    assert receipt.metadata["delivery_id"] == "confirmed-delivery"
    linked = store.resolve_message_reference(conversation_id=task.conversation_id, message_id="confirmed-delivery")
    assert linked.metadata["linked_from_message_id"] == receipt.message_id
    assert receipt.metadata["proposal_id"] == linked.metadata["proposal_id"] == "proposal"
    assert receipt.recipient_id == linked.recipient_id == task.subject_id and linked.text == text
    other = "guest" if task.subject_id == "host" else "host"
    assert receipt.conversation_id == linked.conversation_id == task.conversation_id
    assert not any(turn.content == text for turn in store.recent_turns(f"dm:{other}", limit=10))
    facts = json.loads(planner.calls[0]["messages"][1]["content"])
    if outcome in {"pending", "accepted_for_inquiry"}:
        assert facts["proposed_conditions"] == CHANGES
    if outcome == "pending":
        assert set(facts["current_conditions"]) <= {"game_type", "start_time"}
        assert "不得说已经改了" in planner.calls[0]["messages"][0]["content"]
    if outcome == "joined":
        assert facts["seat_reserved"] is True and facts["remaining_seats"] == 2
    if outcome == "accepted_for_inquiry":
        assert facts["seat_reserved"] is False
    review_payload = json.loads(reviewer.calls[0]["messages"][-1]["content"])
    assert review_payload["current_message"]["metadata"]["input_source"] == "system_trigger"
    assert review_payload["review_items"][0]["recipient_id"] == task.subject_id
    if outcome == "joined":
        assert review_payload["review_items"][0]["seat_claim_evidence"][0]["remaining_seats"] == 2
    assert "不能投影的顾客来话" not in str(review_payload)
    assert f"private-name-{other}" not in str(review_payload)
    assert store.require_game(game.game_id).to_dict() == before


@pytest.mark.parametrize("accept_redraft", [True, False])
@pytest.mark.parametrize("first_violation", ["semantic_fact_loss", "unsupported_conclusion"])
def test_condition_notice_redraft_requires_fresh_independent_review(store, accept_redraft, first_violation):
    """一次补写也要重新过审，拒绝后的原稿和建议均无外发回执。"""
    _, task = _seed_notice(store, "pending")
    old = "这桌八点开，能行吗？"
    suggestion = "八点无烟可以吗？"
    revised = "七点半这桌，改八点开无烟你行吗？"
    planner = StaticAgentClient([json.dumps({"text": text}, ensure_ascii=False) for text in (old, revised)])
    reviewer = StaticAgentClient([
        _review(task.task_type, suggestion, first_violation),
        _review(task.task_type, revised if accept_redraft else suggestion, None if accept_redraft else "semantic_contradiction"),
    ])
    messenger = Mock()
    messenger.send_private_message.return_value = "reviewed-delivery"
    scheduler = _delivery(store, planner, reviewer, messenger)
    assert scheduler.run_task_once(task.task_id, at=AT) == 1
    assert len(reviewer.calls) == 2
    assert old not in str(planner.calls[1]["messages"]) and suggestion not in str(planner.calls[1]["messages"])
    if accept_redraft:
        messenger.send_private_message.assert_called_once()
        assert messenger.send_private_message.call_args.args == ("channel-host", revised)
        assert table_condition_delivery_receipt(store, task, at=AT).text == revised
    else:
        messenger.send_private_message.assert_not_called()
        assert table_condition_delivery_receipt(store, task, at=AT) is None


def test_condition_notice_redrafts_internal_game_term_before_review_and_send(store):
    """内部枚举在发前拦下，只有同一提议的重写正文通过独立审查才真正发送。"""
    _, task = _seed_notice(store, "pending")
    bad = "原来是asap_when_full，八点开无烟行吗？"
    clean = "这桌想商量八点开，无烟，你行吗？"
    planner = StaticAgentClient([json.dumps({"text": text}, ensure_ascii=False) for text in (bad, clean)])
    reviewer = StaticAgentClient([_review(task.task_type, clean)])
    messenger = Mock()
    messenger.send_private_message.return_value = "regenerated-notice"
    scheduler = _delivery(store, planner, reviewer, messenger)

    assert scheduler.run_task_once(task.task_id, at=AT) == 1
    assert len(planner.calls) == 2 and len(reviewer.calls) == 1
    assert bad not in str(planner.calls[1]["messages"])
    messenger.send_private_message.assert_called_once()
    assert messenger.send_private_message.call_args.args == ("channel-host", clean)
    assert table_condition_delivery_receipt(store, task, at=AT).text == clean


def test_condition_notice_does_not_release_approved_but_wrong_seat_count(store):
    """已经报名的余席由同桌权威记录核对，审查模型误批也不能外发。"""
    _, task = _seed_notice(store, "joined")
    wrong = "现在还缺3人。"
    planner = StaticAgentClient([json.dumps({"text": wrong}, ensure_ascii=False)])
    reviewer = StaticAgentClient([_review(task.task_type, wrong)])
    messenger = Mock()
    scheduler = _delivery(store, planner, reviewer, messenger)

    assert scheduler.run_task_once(task.task_id, at=AT) == 1
    assert store.scheduled_tasks[task.task_id].status == ScheduledTaskStatus.PENDING
    assert table_condition_delivery_receipt(store, task, at=AT) is None
    messenger.send_private_message.assert_not_called()
