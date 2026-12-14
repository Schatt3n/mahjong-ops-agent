"""验证退群后的定向私聊、实际回执和店家待办，桥接只使用本地测试桩。"""

from dataclasses import replace
from datetime import datetime, timedelta
import json

import pytest

from mahjong_agent_runtime import AgentRuntime, InMemoryAgentStore, SQLiteAgentStore, StaticAgentClient, UserMessage
from mahjong_agent_runtime.group_chat.models import ChannelIdentity, GameConversationLink, GroupRoomPolicy
from mahjong_agent_runtime.group_chat.table_departure_delivery import TABLE_DEPARTURE_FOLLOW_UP, plan_table_departure_follow_up
from mahjong_agent_runtime.models import CustomerProfile, ScheduledTaskStatus, using_clock
from mahjong_agent_runtime.scheduled_tasks import ScheduledAgentTaskScheduler
from scripts import agent_runtime_app as app


AT = datetime.fromisoformat("2026-12-02T19:00:00+08:00")
TEXT = "刚看到你退了这桌的群，方便说说是时间不合适、这桌安排没顾到，还是有别的情况？"


@pytest.fixture(params=["memory", "sqlite"])
def store(request, tmp_path):
    with using_clock(lambda: AT):
        if request.param == "memory":
            yield InMemoryAgentStore()
            return
        db = SQLiteAgentStore(tmp_path / "departure.sqlite")
        try:
            yield db
        finally:
            db._connection.close()


def _task(store, *, channel="wechaty", outbound=True, friend=True):
    room_id = "bridge:account:table-room" if channel == "agent-wechat" else "table-room"
    store.upsert_group_room_policy(GroupRoomPolicy(room_id=room_id, channel=channel, board_enabled=False,
        outbound_enabled=outbound))
    store.upsert_channel_identity(ChannelIdentity(channel, "exact-contact", "guest", "退群顾客", "dm:guest",
        can_private_message=friend, is_friend=friend))
    game, _ = store.create_game(conversation_id="private-host-origin", requirement={"game_type": "hangzhou_mahjong", "stake": 1, "start_time_kind": "asap_when_full"}, trace_id="game-created", known_players=[{"customer_id": "host", "display_name": "其他客户"}], registered_by_customer_id="host")
    store.link_game_conversation(GameConversationLink("table-link", game.game_id, "table-conversation", room_id, None,
        "table_group"))
    task = plan_table_departure_follow_up(store, room_id=room_id, game_id=game.game_id, customer_id="guest",
        external_user_id="exact-contact", channel=channel, event_id="private-source-event", at=AT, trace_id="released")
    assert task is not None
    store.save_follow_up_task(task, trace_id="released")
    return task


def _run_context(store, monkeypatch, *, approved=True, malformed=False):
    violations = [] if approved else ["privacy_disclosure"]
    planner = StaticAgentClient(["{malformed" if malformed else json.dumps({"text": TEXT}, ensure_ascii=False)] * 2)
    reviewer = StaticAgentClient([json.dumps({
        "approved": approved, "needs_human": False, "reasoning_summary": "核对收件人及单次询问",
        "violations": violations, "item_reviews": [{"item_id": TABLE_DEPARTURE_FOLLOW_UP,
            "approved": approved, "violations": violations, "suggested_safe_text": TEXT}],
    }, ensure_ascii=False)] * 2)
    runtime = AgentRuntime(llm_client=planner, store=store, reply_self_review_enabled=True, reply_self_review_client=reviewer)
    monkeypatch.setattr(app, "get_runtime", lambda: runtime)
    monkeypatch.setattr(app, "agent_wechat_group_managed_paused", lambda room_id: False)
    scheduler = ScheduledAgentTaskScheduler(store, app.handle_due_scheduled_agent_task, runtime.trace_recorder)
    return runtime, scheduler, planner, reviewer


@pytest.mark.parametrize("transient_timeout", [False, True])
def test_private_departure_follow_up_uses_exact_friend_and_reuses_send_key(store, monkeypatch, transient_timeout):
    task = _task(store)
    _, scheduler, planner, reviewer = _run_context(store, monkeypatch)
    sends = []

    def bridge(path, *, payload=None, **_):
        if path == "/health":
            return {"transport": "wechaty", "send_channel_enabled": True, "auto_send_reply": True}
        assert path == "/send"
        sends.append(payload)
        if transient_timeout and len(sends) == 1:
            raise TimeoutError("test lost receipt")
        return {"ok": True, "contact_id": "exact-contact", "message_id": "actual-receipt"}

    monkeypatch.setattr(app, "request_local_json", bridge)
    assert scheduler.run_task_once(task.task_id, at=AT) == 1
    if transient_timeout:
        assert store.resolve_message_reference(conversation_id="dm:guest", message_id=task.idempotency_key) is None
        assert scheduler.run_task_once(task.task_id, at=AT + timedelta(seconds=60)) == 1
    assert scheduler.run_task_once(task.task_id, at=AT + timedelta(minutes=2)) == 0
    assert len(planner.calls) == len(reviewer.calls) == 1
    assert len(sends) == 1 + transient_timeout
    assert all(send["to"] == "exact-contact" and send["target_type"] == "contact" and send["exact_target"]
               and send["source_trace_id"] == task.idempotency_key and send["text"] == TEXT for send in sends)
    assistant, = store.recent_turns("dm:guest", limit=10)
    assert assistant.metadata["delivery_status"] == "delivered"
    assert assistant.metadata["message_type"] == TABLE_DEPARTURE_FOLLOW_UP
    receipt = store.resolve_message_reference(conversation_id="dm:guest", message_id=task.idempotency_key)
    assert receipt.metadata["delivery_id"] == "actual-receipt" and receipt.recipient_id == "guest"
    prompts = str(planner.calls) + str(reviewer.calls)
    assert all(secret not in prompts for secret in ("其他客户", "table-room", "exact-contact", "private-source-event"))


@pytest.mark.parametrize("unavailable", ["room_outbound", "friend", "native", "bridge_switch", "review_rejects", "bad_generation"])
def test_unsafe_private_outbound_becomes_one_owner_handoff_without_delivery(store, monkeypatch, unavailable):
    task = _task(store, channel="agent-wechat" if unavailable == "native" else "wechaty",
                 outbound=unavailable != "room_outbound", friend=unavailable != "friend")
    runtime, scheduler, planner, reviewer = _run_context(store, monkeypatch, approved=unavailable != "review_rejects",
                                                        malformed=unavailable == "bad_generation")

    def bridge(path, **_):
        assert unavailable == "bridge_switch" and path == "/health"
        return {"transport": "wechaty", "send_channel_enabled": False, "auto_send_reply": False}

    monkeypatch.setattr(app, "request_local_json", bridge)
    assert scheduler.run_task_once(task.task_id, at=AT) == (1 if unavailable in {"bridge_switch", "review_rejects", "bad_generation"} else 0)
    if unavailable == "bad_generation":
        assert len(planner.calls) == 2 and not reviewer.calls
    assert store.scheduled_tasks[task.task_id].status == ScheduledTaskStatus.NEEDS_OWNER
    item, = app.owner_agent_handoffs(runtime)
    assert item["kind"] == TABLE_DEPARTURE_FOLLOW_UP and item["customer"] == "退群顾客"
    assert item["wait_delivered"] is False and item["trace_id"] == "released"
    state_before = store.conversation_version("dm:guest")
    payload = {"run_id": item["run_id"], "run_version": item["run_version"]}
    assert app.claim_owner_agent_handoff(runtime, payload)[1] == 200
    assert app.claim_owner_agent_handoff(runtime, payload)[1] == 409
    assert store.conversation_version("dm:guest") == state_before
    assert app.owner_agent_handoffs(runtime) == []
    assert store.resolve_message_reference(conversation_id="dm:guest", message_id=task.idempotency_key) is None


def test_friend_remapping_cannot_send_to_another_customer(store, monkeypatch):
    task = _task(store)
    runtime, scheduler, planner, _reviewer = _run_context(store, monkeypatch)
    original = store.get_channel_identity("wechaty", "exact-contact")
    assert original is not None
    store.upsert_channel_identity(replace(original, customer_id="other", private_conversation_id="dm:other"))
    monkeypatch.setattr(app, "request_local_json", lambda *_args, **_kwargs: pytest.fail("没有本人收件授权"))
    assert scheduler.run_task_once(task.task_id, at=AT) == 1
    assert not planner.calls
    assert app.owner_agent_handoffs(runtime)[0]["customer"] == "退群顾客"


def test_unconfirmed_delivery_goes_to_owner_for_reconciliation_after_retries(store, monkeypatch):
    task = _task(store)
    runtime, scheduler, planner, _reviewer = _run_context(store, monkeypatch)
    sent_keys = []

    def bridge(path, *, payload=None, **_):
        if path == "/health":
            return {"transport": "wechaty", "send_channel_enabled": True, "auto_send_reply": True}
        sent_keys.append(payload["source_trace_id"])
        raise TimeoutError("test lost receipt")

    monkeypatch.setattr(app, "request_local_json", bridge)
    for offset in (0, 60, 120):
        assert scheduler.run_task_once(task.task_id, at=AT + timedelta(seconds=offset)) == 1
    assert len(planner.calls) == 1 and sent_keys == [task.idempotency_key] * 3
    assert store.scheduled_tasks[task.task_id].status == ScheduledTaskStatus.FAILED
    item, = app.owner_agent_handoffs(runtime)
    assert "核对跟进是否已发出" in item["request"] and item["wait_delivered"] is False
    assert store.resolve_message_reference(conversation_id="dm:guest", message_id=task.idempotency_key) is None
    assert app.claim_owner_agent_handoff(runtime, {"run_id": item["run_id"], "run_version": item["run_version"]})[1] == 200


@pytest.mark.parametrize("before_enqueue", [True, False])
def test_declining_outreach_blocks_automatic_and_manual_contact(store, monkeypatch, before_enqueue):
    if before_enqueue:
        store.upsert_customer(CustomerProfile("guest", "退群顾客", no_contact=True))
    task = _task(store)
    if not before_enqueue:
        store.upsert_customer(CustomerProfile("guest", "退群顾客", no_contact=True))
    runtime, scheduler, planner, reviewer = _run_context(store, monkeypatch)
    monkeypatch.setattr(app, "request_local_json", lambda *_args, **_kwargs: pytest.fail("本人不接受主动联系"))
    assert scheduler.run_task_once(task.task_id, at=AT) == (0 if before_enqueue else 1)
    assert not planner.calls and not reviewer.calls
    item, = app.owner_agent_handoffs(runtime)
    assert item["outreach_blocked"] is True and "请勿主动发消息" in item["request"]
    assert not store.recent_turns("dm:guest", limit=10)


def test_private_input_gate_only_sees_delivered_departure_question(store, monkeypatch):
    runtime, _scheduler, _planner, _reviewer = _run_context(store, monkeypatch)
    for state in ("dispatching", "delivered"):
        store.append_assistant_turn("dm:guest", state, f"trace-{state}", metadata={
            "message_type": TABLE_DEPARTURE_FOLLOW_UP, "delivery_status": state,
        })
    message = UserMessage("dm:guest", "guest", "顾客", "有点不舒服", "reaction", AT)
    context = app.build_wechaty_input_gate_payload(message, runtime)
    assert [turn["content"] for turn in context["recent_conversation"]] == ["delivered"]
    assert context["recent_conversation"][0]["metadata"]["message_type"] == TABLE_DEPARTURE_FOLLOW_UP
