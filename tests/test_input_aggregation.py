from __future__ import annotations

import datetime as dt
import importlib.util
import threading
from pathlib import Path

import pytest

from mahjong_agent_runtime import (
    AgentRuntimeResult,
    InMemoryAgentStore,
    InMemoryTraceRecorder,
    PendingInputBatchStatus,
    PendingInputScheduler,
    SQLiteAgentStore,
    UserMessage,
    aggregate_pending_input_batch,
)
from mahjong_agent_runtime.services import input_batch_run_is_stale


ROOT = Path(__file__).resolve().parents[1]
APP_PATH = ROOT / "scripts" / "agent_runtime_app.py"
spec = importlib.util.spec_from_file_location("agent_runtime_app_input_aggregation_test", APP_PATH)
assert spec is not None and spec.loader is not None
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)


def message(text: str, message_id: str, *, sender_id: str = "zhang") -> UserMessage:
    return UserMessage(
        conversation_id="group_001",
        sender_id=sender_id,
        sender_name=sender_id,
        text=text,
        message_id=message_id,
        metadata={"channel": "wechaty"},
    )


def test_fragments_are_ordered_deduplicated_and_scoped_by_sender() -> None:
    store = InMemoryAgentStore()
    base = dt.datetime.now().astimezone()

    first, _, added = store.upsert_pending_input_fragment(
        message("老板", "m1"), trace_id="trace_1", quiet_deadline=base + dt.timedelta(seconds=30)
    )
    second, _, added_second = store.upsert_pending_input_fragment(
        message("帮我组个局", "m2"), trace_id="trace_2", quiet_deadline=base + dt.timedelta(seconds=35)
    )
    duplicate, transition, duplicate_added = store.upsert_pending_input_fragment(
        message("帮我组个局", "m2"), trace_id="trace_2_retry", quiet_deadline=base + dt.timedelta(seconds=40)
    )
    other_sender, _, _ = store.upsert_pending_input_fragment(
        message("我也想打", "m3", sender_id="wang"),
        trace_id="trace_3",
        quiet_deadline=base + dt.timedelta(seconds=30),
    )

    assert added is True
    assert added_second is True
    assert second.batch_id == first.batch_id
    assert second.version == 2
    assert [item["text"] for item in second.fragments] == ["老板", "帮我组个局"]
    assert duplicate_added is False
    assert transition is None
    assert duplicate.version == 2
    assert other_sender.batch_id != second.batch_id
    assert len(store.pending_input_batches) == 2


def test_aggregate_preserves_fragments_and_marks_quiet_trigger() -> None:
    store = InMemoryAgentStore()
    deadline = dt.datetime.now().astimezone() + dt.timedelta(seconds=30)
    batch, _, _ = store.upsert_pending_input_fragment(
        message("老板", "m1"), trace_id="trace_1", quiet_deadline=deadline
    )
    batch, _, _ = store.upsert_pending_input_fragment(
        message("0.5，无烟，人齐开", "m2"), trace_id="trace_2", quiet_deadline=deadline
    )

    aggregate = aggregate_pending_input_batch(batch, quiet_period_elapsed=True, trigger="quiet_period_elapsed")

    assert aggregate.text == "老板\n0.5，无烟，人齐开"
    assert aggregate.metadata["input_window"]["quiet_period_elapsed"] is True
    assert aggregate.metadata["input_window"]["source_message_ids"] == ["m1", "m2"]
    assert aggregate.metadata["input_window"]["batch_version"] == 2


def test_new_fragment_invalidates_claimed_batch_version() -> None:
    store = InMemoryAgentStore()
    deadline = dt.datetime.now().astimezone() + dt.timedelta(seconds=30)
    batch, _, _ = store.upsert_pending_input_fragment(
        message("帮我组个局", "m1"), trace_id="trace_1", quiet_deadline=deadline
    )
    claimed, _ = store.claim_pending_input_batch(
        batch_id=batch.batch_id,
        expected_version=batch.version,
        trace_id="trace_claim",
    )
    assert claimed is not None
    aggregate = aggregate_pending_input_batch(claimed, quiet_period_elapsed=False, trigger="message_arrived")

    current, transition, added = store.upsert_pending_input_fragment(
        message("0.5，无烟", "m2"), trace_id="trace_2", quiet_deadline=deadline
    )
    finished, _ = store.finish_pending_input_batch(
        batch_id=batch.batch_id,
        expected_version=claimed.version,
        status=PendingInputBatchStatus.COMPLETED,
        trace_id="trace_old_finish",
    )

    assert added is True
    assert transition is not None and transition.from_status == PendingInputBatchStatus.PROCESSING.value
    assert current.version == 2
    assert current.status == PendingInputBatchStatus.PENDING
    assert finished is None
    assert input_batch_run_is_stale(store, aggregate) is True


def test_sqlite_pending_batch_survives_restart_and_claim_is_compare_and_set(tmp_path: Path) -> None:
    path = tmp_path / "input_batches.sqlite3"
    deadline = dt.datetime.now().astimezone() - dt.timedelta(seconds=1)
    first_store = SQLiteAgentStore(path)
    batch, _, _ = first_store.upsert_pending_input_fragment(
        message("老板", "m1"), trace_id="trace_1", quiet_deadline=deadline
    )

    second_store = SQLiteAgentStore(path)
    recovered = second_store.pending_input_batch("group_001", "zhang")
    assert recovered is not None
    assert recovered.batch_id == batch.batch_id
    assert second_store.due_pending_input_batches(at=dt.datetime.now().astimezone())[0].batch_id == batch.batch_id

    claimed_by_first, _ = first_store.claim_pending_input_batch(
        batch_id=batch.batch_id,
        expected_version=1,
        trace_id="trace_claim_1",
    )
    claimed_by_second, _ = second_store.claim_pending_input_batch(
        batch_id=batch.batch_id,
        expected_version=1,
        trace_id="trace_claim_2",
    )

    assert claimed_by_first is not None
    assert claimed_by_second is None


def test_scheduler_replays_due_batch_once() -> None:
    store = InMemoryAgentStore()
    trace = InMemoryTraceRecorder()
    deadline = dt.datetime.now().astimezone() - dt.timedelta(seconds=1)
    batch, _, _ = store.upsert_pending_input_fragment(
        message("帮我组个局", "m1"), trace_id="trace_1", quiet_deadline=deadline
    )
    handled: list[str] = []

    def handler(due_batch, trace_id: str) -> None:
        claimed, _ = store.claim_pending_input_batch(
            batch_id=due_batch.batch_id,
            expected_version=due_batch.version,
            trace_id=trace_id,
        )
        assert claimed is not None
        store.finish_pending_input_batch(
            batch_id=claimed.batch_id,
            expected_version=claimed.version,
            status=PendingInputBatchStatus.COMPLETED,
            trace_id=trace_id,
        )
        handled.append(due_batch.batch_id)

    scheduler = PendingInputScheduler(store=store, handler=handler, trace_recorder=trace)

    assert scheduler.run_due_once() == 1
    assert scheduler.run_due_once() == 0
    assert handled == [batch.batch_id]


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_scheduler_runs_other_conversation_while_preserving_local_order(tmp_path: Path, backend: str) -> None:
    store = InMemoryAgentStore() if backend == "memory" else SQLiteAgentStore(tmp_path / "due.sqlite3")
    deadline = dt.datetime.now().astimezone() - dt.timedelta(seconds=10)
    inputs = [("slow", "owner"), ("slow", "second_sender"), ("ready", "guest")]
    for index, (conversation_id, sender_id) in enumerate(inputs):
        store.upsert_pending_input_fragment(
            UserMessage(
                conversation_id=conversation_id, sender_id=sender_id, sender_name=sender_id,
                text="到期", message_id=f"m{index}",
            ),
            trace_id=f"trace_{index}", quiet_deadline=deadline + dt.timedelta(seconds=index),
        )

    trace = InMemoryTraceRecorder()
    first_started = threading.Event()
    first_can_finish = threading.Event()
    first_completed = threading.Event()
    second_started = threading.Event()
    other_completed = threading.Event()
    second_completed = threading.Event()

    def handler(due_batch, trace_id: str) -> None:
        claimed, _ = store.claim_pending_input_batch(
            batch_id=due_batch.batch_id, expected_version=due_batch.version, trace_id=trace_id,
        )
        assert claimed is not None
        if due_batch.sender_id == "owner":
            first_started.set()
            assert first_can_finish.wait(5)
        elif due_batch.sender_id == "second_sender":
            second_started.set()
            assert first_completed.is_set()
        completed, _ = store.finish_pending_input_batch(
            batch_id=claimed.batch_id, expected_version=claimed.version,
            status=PendingInputBatchStatus.COMPLETED, trace_id=trace_id,
        )
        assert completed is not None
        if due_batch.sender_id == "owner":
            first_completed.set()
        elif due_batch.conversation_id == "ready":
            other_completed.set()
        elif due_batch.sender_id == "second_sender":
            second_completed.set()

    scheduler = PendingInputScheduler(
        store=store, handler=handler, trace_recorder=trace,
        poll_interval_seconds=0.05, batch_limit=1, max_workers=2,
    )
    scheduler.start()
    try:
        assert first_started.wait(3)
        assert other_completed.wait(3)
        assert not second_started.is_set()
        first_can_finish.set()
        assert second_completed.wait(3)
    finally:
        first_can_finish.set()
        scheduler.stop()
    assert not any(event.level == "ERROR" for event in trace.events)


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_due_batch_waits_for_its_own_agent_wechat_immediate_ack(tmp_path: Path, backend: str) -> None:
    """回执仍在入站或待发时，同批次后续回复等待，扫描名额留给其他会话。"""
    store = InMemoryAgentStore() if backend == "memory" else SQLiteAgentStore(tmp_path / "ack_order.sqlite3")
    at = dt.datetime.now().astimezone()
    origin_trace_id = "trace_immediate_ack"
    for conversation_id, age in (("first", 2), ("other", 1)):
        due_at = at - dt.timedelta(seconds=age)
        batch, _, _ = store.upsert_pending_input_fragment(
            UserMessage(
                conversation_id=conversation_id, sender_id=conversation_id, sender_name=conversation_id,
                text="帮我看一下", message_id=f"source-{conversation_id}", metadata={"channel": "agent-wechat"},
            ),
            trace_id=origin_trace_id, quiet_deadline=due_at,
        )
        assert store.queue_pending_input_batch(
            batch_id=batch.batch_id, expected_version=batch.version, due_at=due_at,
            decision={"dispatch_mode": "background_after_immediate_ack", "origin_trace_id": origin_trace_id},
        ) is not None
    observation = {
        "channel": "agent-wechat", "source_message_id": "source-first", "trace_id": origin_trace_id,
        "conversation_id": "first", "route_mode": "ingress_queue",
    }
    store.upsert_channel_observation(observation)
    assert [batch.conversation_id for batch in store.due_pending_input_batches(at=at, limit=1)] == ["other"]

    handled = []

    def handler(batch, trace_id: str) -> None:
        claimed, _ = store.claim_pending_input_batch(
            batch_id=batch.batch_id, expected_version=batch.version, trace_id=trace_id,
        )
        assert claimed is not None
        completed, _ = store.finish_pending_input_batch(
            batch_id=claimed.batch_id, expected_version=claimed.version,
            status=PendingInputBatchStatus.COMPLETED, trace_id=trace_id,
        )
        assert completed is not None
        handled.append(batch.conversation_id)

    scheduler = PendingInputScheduler(
        store=store, handler=handler, trace_recorder=InMemoryTraceRecorder(), batch_limit=1,
    )
    store.upsert_channel_observation({**observation, "route_mode": "ingress_reply_pending"})
    assert scheduler.run_due_once(at=at) == 1
    assert scheduler.run_due_once(at=at) == 0
    assert handled == ["other"]

    store.upsert_channel_observation({**observation, "route_mode": "agent"})
    assert scheduler.run_due_once(at=at) == 1
    assert scheduler.run_due_once(at=at) == 0
    assert handled == ["other", "first"]


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_due_batch_waits_for_in_flight_agent_wechat_ingress_under_background_accept(
    tmp_path: Path, backend: str,
) -> None:
    """无固定确认的后台批次在同会话尚有未处理完的入站记录时等待，防止与后续新分片抢跑。"""
    store = InMemoryAgentStore() if backend == "memory" else SQLiteAgentStore(tmp_path / "accept_order.sqlite3")
    at = dt.datetime.now().astimezone()
    due_at = at - dt.timedelta(seconds=1)
    batch, _, _ = store.upsert_pending_input_fragment(
        UserMessage(
            conversation_id="first", sender_id="first", sender_name="first",
            text="今晚有人打麻将吗", message_id="source-1", metadata={"channel": "agent-wechat"},
        ),
        trace_id="trace_origin_1", quiet_deadline=due_at,
    )
    assert store.queue_pending_input_batch(
        batch_id=batch.batch_id, expected_version=batch.version, due_at=due_at,
        decision={"dispatch_mode": "background_after_accept", "origin_trace_id": "trace_origin_1"},
    ) is not None
    follow_up_observation = {
        "channel": "agent-wechat", "source_message_id": "source-2", "trace_id": "trace_origin_2",
        "conversation_id": "first", "route_mode": "ingress_queue",
    }
    store.upsert_channel_observation(follow_up_observation)
    assert store.due_pending_input_batches(at=at, limit=5) == []

    store.upsert_channel_observation({**follow_up_observation, "route_mode": "background_agent"})
    assert [item.batch_id for item in store.due_pending_input_batches(at=at, limit=5)] == [batch.batch_id]


class FakeRuntime:
    def __init__(self) -> None:
        self.store = InMemoryAgentStore()
        self.trace_recorder = InMemoryTraceRecorder()
        self.received: list[UserMessage] = []

    def input_receipt_lock(self, conversation_id):
        return self.store._lock

    def handle_user_message(self, incoming: UserMessage, *, trace_id: str) -> AgentRuntimeResult:
        self.received.append(incoming)
        return AgentRuntimeResult(
            trace_id=trace_id,
            conversation_id=incoming.conversation_id,
            final_reply="好的，我帮你看看。",
        )


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_expired_input_claim_is_recovered_after_gate_classification(tmp_path: Path, monkeypatch, backend: str) -> None:
    store = InMemoryAgentStore() if backend == "memory" else SQLiteAgentStore(tmp_path / "expired.sqlite3")
    backend_module = importlib.import_module(f"mahjong_agent_runtime.stores.{backend}.input_aggregation")
    current_time = dt.datetime.now().astimezone()
    old_time = current_time - dt.timedelta(seconds=backend_module.PENDING_INPUT_PROCESSING_LEASE_SECONDS + 1)
    monkeypatch.setattr(backend_module, "now", lambda: old_time)
    batch, _, _ = store.upsert_pending_input_fragment(
        message("帮我组个局", "m1"), trace_id="trace_receive", quiet_deadline=old_time,
    )
    old_decision = {"action": "process_business", "category": "operational"}
    assert store.record_pending_input_decision(
        batch_id=batch.batch_id, expected_version=batch.version, decision=old_decision,
    ) is not None
    claimed, _ = store.claim_pending_input_batch(
        batch_id=batch.batch_id, expected_version=batch.version, trace_id="trace_interrupted",
    )
    assert claimed is not None

    monkeypatch.setattr(backend_module, "now", lambda: current_time)
    due = store.due_pending_input_batches(at=current_time)
    assert [item.batch_id for item in due] == [batch.batch_id]
    new_decision = {**old_decision, "confidence": 0.9}
    assert store.record_pending_input_decision(
        batch_id=batch.batch_id, expected_version=batch.version, decision=new_decision,
    ) is None
    still_due = store.due_pending_input_batches(at=current_time)
    assert still_due[0].updated_at == claimed.updated_at
    assert still_due[0].decision == old_decision

    runtime = FakeRuntime()
    runtime.store = store
    result = app.dispatch_pending_input_batch(
        runtime, still_due[0], trace_id="trace_recovery", quiet_period_elapsed=True,
        trigger="quiet_period_elapsed", gate_decision_override=new_decision, allow_immediate_ack=False,
    )
    assert result["input_status"] == PendingInputBatchStatus.COMPLETED.value
    assert len(runtime.received) == 1
    assert store.due_pending_input_batches(at=current_time) == []


def test_effective_quiet_period_includes_boundary_grace(monkeypatch) -> None:
    monkeypatch.setenv("MAHJONG_INPUT_QUIET_PERIOD_SECONDS", "30")
    monkeypatch.setenv("MAHJONG_INPUT_QUIET_BOUNDARY_GRACE_SECONDS", "5")

    assert app.input_quiet_period_seconds() == 30
    assert app.input_quiet_boundary_grace_seconds() == 5
    assert app.input_effective_quiet_period_seconds() == 35


def test_api_business_input_is_accepted_then_completed_in_background(monkeypatch) -> None:
    runtime = FakeRuntime()
    monkeypatch.setenv("MAHJONG_API_BACKGROUND_PROCESSING_ENABLED", "true")

    def gate(*args, **kwargs):
        return {
            "action": "process_business",
            "should_route": True,
            "should_wait": False,
            "category": "operational",
            "confidence": 0.99,
            "reasoning_summary": "信息已经完整。",
            "evidence": [],
            "input_completeness": "complete",
            "expects_more_fragments": False,
            "missing_information": [],
            "errors": [],
        }

    monkeypatch.setattr(app, "run_wechaty_input_gate", gate)
    accepted = app.route_user_message_with_aggregation(
        runtime,
        message("十一点\n杭麻\n可以抽烟\n1块的\n我一个人", "m_background"),
        trace_id="trace_accept",
        channel="api",
        audit={"channel": "api"},
    )

    assert accepted["input_status"] == "queued"
    assert accepted["background_processing"] is True
    assert accepted["agent_result"]["final_reply"] == ""

    queued = runtime.store.pending_input_batch("group_001", "zhang")
    assert queued is not None
    assert queued.decision["dispatch_mode"] == "background_after_accept"

    completed = app.dispatch_pending_input_batch(
        runtime,
        queued,
        trace_id="trace_background_complete",
        quiet_period_elapsed=False,
        trigger="background_after_accept",
        gate_decision_override=queued.decision,
        allow_immediate_ack=False,
    )

    assert completed["input_status"] == PendingInputBatchStatus.COMPLETED.value
    assert len(runtime.received) == 1
    finished = runtime.store.pending_input_batch("group_001", "zhang")
    assert finished is not None
    assert finished.decision["completed_trace_id"] == "trace_background_complete"
    assert finished.decision["agent_result"]["final_reply"] == "好的，我帮你看看。"


@pytest.mark.parametrize("channel", ["wechaty", "agent-wechat"])
def test_bridge_business_input_defaults_to_background_accept_without_fixed_ack(
    monkeypatch, channel: str,
) -> None:
    """桥接私聊默认不外发机械固定确认，直接将业务批次异步放入后台处理。"""
    runtime = FakeRuntime()
    monkeypatch.delenv("MAHJONG_WECHATY_IMMEDIATE_ACK_ENABLED", raising=False)
    monkeypatch.delenv("MAHJONG_AGENT_WECHAT_IMMEDIATE_ACK_ENABLED", raising=False)

    monkeypatch.setattr(
        app,
        "run_wechaty_input_gate",
        lambda *args, **kwargs: {
            "action": "process_business",
            "should_route": True,
            "should_wait": False,
            "category": "operational",
            "confidence": 0.96,
            "reasoning_summary": "ready",
            "evidence": [],
            "errors": [],
        },
    )
    accepted = app.route_user_message_with_aggregation(
        runtime,
        message("今晚有人打麻将吗", "m_default"),
        trace_id="trace_default",
        channel=channel,
    )

    assert accepted["input_status"] == "queued"
    assert accepted["background_processing"] is True
    assert accepted["agent_result"]["final_reply"] == ""
    assert len(runtime.received) == 0

    queued = runtime.store.pending_input_batch("group_001", "zhang")
    assert queued is not None
    assert queued.decision["dispatch_mode"] == "background_after_accept"
    assert queued.decision["immediate_ack_text"] == ""

    background = app.dispatch_pending_input_batch(
        runtime,
        queued,
        trace_id="trace_default_bg",
        quiet_period_elapsed=False,
        trigger="background_after_accept",
        gate_decision_override=queued.decision,
        allow_immediate_ack=False,
    )
    assert background["input_status"] == PendingInputBatchStatus.COMPLETED.value
    assert len(runtime.received) == 1
    assert "delivery_context" not in (runtime.received[0].metadata or {})


def test_model_can_wait_then_release_one_merged_message(monkeypatch) -> None:
    runtime = FakeRuntime()
    monkeypatch.setenv("MAHJONG_WECHATY_IMMEDIATE_ACK_ENABLED", "true")
    actions = iter(["wait_for_more_input", "wait_for_more_input", "process_business"])

    def gate(*args, **kwargs):
        action = next(actions)
        return {
            "action": action,
            "should_route": action == "process_business",
            "should_wait": action == "wait_for_more_input",
            "category": "operational",
            "confidence": 0.95,
            "reasoning_summary": "test",
            "evidence": [],
            "errors": [],
        }

    monkeypatch.setattr(app, "run_wechaty_input_gate", gate)
    first = app.route_user_message_with_aggregation(
        runtime, message("老板", "m1"), trace_id="trace_1", channel="wechaty"
    )
    second = app.route_user_message_with_aggregation(
        runtime, message("帮我组个局", "m2"), trace_id="trace_2", channel="wechaty"
    )
    third = app.route_user_message_with_aggregation(
        runtime, message("0.5，无烟，人齐开", "m3"), trace_id="trace_3", channel="wechaty"
    )

    assert first["waiting_for_more_input"] is True
    assert second["waiting_for_more_input"] is True
    assert third["waiting_for_more_input"] is False
    assert third["background_processing"] is True
    assert third["agent_result"]["final_reply"] == "好的，我看看"
    assert len(runtime.received) == 0

    queued = runtime.store.pending_input_batch("group_001", "zhang")
    assert queued is not None
    assert queued.decision["dispatch_mode"] == "background_after_immediate_ack"
    background = app.dispatch_pending_input_batch(
        runtime,
        queued,
        trace_id="trace_background",
        quiet_period_elapsed=False,
        trigger="background_after_immediate_ack",
        gate_decision_override=queued.decision,
        allow_immediate_ack=False,
    )

    assert background["input_status"] == PendingInputBatchStatus.COMPLETED.value
    assert len(runtime.received) == 1
    assert runtime.received[0].text == "老板\n帮我组个局\n0.5，无烟，人齐开"
    assert runtime.received[0].metadata["delivery_context"]["mode"] == "follow_up_after_immediate_ack"
    assert runtime.received[0].metadata["delivery_context"]["immediate_ack_text"] == "好的，我看看"


def test_immediate_ack_queue_survives_sqlite_restart(tmp_path: Path) -> None:
    path = tmp_path / "immediate_ack.sqlite3"
    store = SQLiteAgentStore(path)
    deadline = dt.datetime.now().astimezone() + dt.timedelta(seconds=30)
    batch, _, _ = store.upsert_pending_input_fragment(
        message("帮我组个局", "m1"),
        trace_id="trace_input",
        quiet_deadline=deadline,
    )
    due_at = dt.datetime.now().astimezone() + dt.timedelta(seconds=1)
    queued = store.queue_pending_input_batch(
        batch_id=batch.batch_id,
        expected_version=batch.version,
        decision={
            "action": "process_business",
            "dispatch_mode": "background_after_immediate_ack",
            "queued_batch_version": batch.version,
            "immediate_ack_text": "好的，我看看",
        },
        due_at=due_at,
    )

    assert queued is not None
    reopened = SQLiteAgentStore(path)
    recovered = reopened.pending_input_batch("group_001", "zhang")
    assert recovered is not None
    assert recovered.decision["dispatch_mode"] == "background_after_immediate_ack"
    assert reopened.due_pending_input_batches(at=due_at + dt.timedelta(seconds=1))[0].batch_id == batch.batch_id


def test_duplicate_platform_message_does_not_repeat_immediate_ack(monkeypatch) -> None:
    runtime = FakeRuntime()
    monkeypatch.setenv("MAHJONG_WECHATY_IMMEDIATE_ACK_ENABLED", "true")

    monkeypatch.setattr(
        app,
        "run_wechaty_input_gate",
        lambda *args, **kwargs: {
            "action": "process_business",
            "should_route": True,
            "should_wait": False,
            "category": "operational",
            "confidence": 0.99,
            "reasoning_summary": "ready",
            "evidence": [],
            "errors": [],
        },
    )
    first = app.route_user_message_with_aggregation(
        runtime,
        message("0.5无烟人齐开", "same-message"),
        trace_id="trace_first",
        channel="wechaty",
    )
    duplicate = app.route_user_message_with_aggregation(
        runtime,
        message("0.5无烟人齐开", "same-message"),
        trace_id="trace_duplicate",
        channel="wechaty",
    )

    assert first["agent_result"]["final_reply"] == "好的，我看看"
    assert duplicate["input_status"] == "duplicate"
    assert duplicate["agent_result"] is None


def test_queued_business_input_is_observed_as_background_agent_work() -> None:
    observation = app.build_wechaty_channel_observation(
        payload={
            "source_message_id": "m1",
            "conversation_id": "wechaty:contact:a",
            "sender_id": "a",
            "raw_text": "帮我组个局",
        },
        record={
            "source_message_id": "m1",
            "trace_id": "trace_queued",
            "received_at": dt.datetime.now().astimezone().isoformat(),
        },
        route_result={
            "routed_to_agent": True,
            "background_processing": True,
            "audit": {
                "reason": "business_input_queued_after_immediate_ack",
                "input_gate": {"action": "process_business", "category": "operational", "confidence": 0.99},
            },
        },
    )

    assert observation["route_status"] == "queued"
    assert observation["route_mode"] == "background_agent"
    assert observation["business_message_detected"] is True


def test_delayed_reply_does_not_repeat_exact_immediate_ack() -> None:
    runtime = FakeRuntime()
    deadline = dt.datetime.now().astimezone()
    batch, _, _ = runtime.store.upsert_pending_input_fragment(
        message("帮我组个局", "m1"),
        trace_id="trace_input",
        quiet_deadline=deadline,
    )
    batch = runtime.store.queue_pending_input_batch(
        batch_id=batch.batch_id,
        expected_version=batch.version,
        decision={
            "action": "process_business",
            "dispatch_mode": "background_after_immediate_ack",
            "immediate_ack_text": "好的，我看看",
        },
        due_at=deadline,
    )
    assert batch is not None

    delivery = app.deliver_delayed_wechaty_reply(
        runtime,
        batch,
        {"agent_result": {"final_reply": "好的，我看看"}},
        trace_id="trace_background",
    )

    assert delivery == {
        "sent": False,
        "reason": "duplicate_of_immediate_ack",
        "reply": "好的，我看看",
    }


def test_quiet_elapsed_cannot_wait_forever(monkeypatch) -> None:
    runtime = FakeRuntime()
    deadline = dt.datetime.now().astimezone() - dt.timedelta(seconds=1)
    batch, _, _ = runtime.store.upsert_pending_input_fragment(
        message("帮我组个局", "m1"), trace_id="trace_1", quiet_deadline=deadline
    )

    def gate(*args, **kwargs):
        assert kwargs["quiet_period_elapsed"] is True
        return {
            "action": "process_business",
            "should_route": True,
            "should_wait": False,
            "category": "operational",
            "confidence": 0.8,
            "reasoning_summary": "静默期已结束，进入主流程补充信息。",
            "evidence": [],
            "errors": [],
        }

    monkeypatch.setattr(app, "run_wechaty_input_gate", gate)
    result = app.dispatch_pending_input_batch(
        runtime,
        batch,
        trace_id="trace_due",
        quiet_period_elapsed=True,
        trigger="quiet_period_elapsed",
    )

    assert result["input_status"] == PendingInputBatchStatus.COMPLETED.value
    assert len(runtime.received) == 1
    assert runtime.received[0].metadata["input_window"]["quiet_period_elapsed"] is True


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("actual_ack", ["delivered", "pending", "other_sender"])
def test_main_context_projects_only_the_same_batch_delivered_ack(tmp_path, backend, actual_ack):
    """模型看得到已经送达的前序确认，命中待发或其他收件人时仍保留原输入事实。"""
    from mahjong_agent_runtime import ToolGateway
    from mahjong_agent_runtime.domains.context_builders.builder import AgentContextBuilder

    store = InMemoryAgentStore() if backend == "memory" else SQLiteAgentStore(tmp_path / "prompt-input.sqlite3")
    deadline = dt.datetime.now().astimezone()
    first = message("老板", "prompt-first")
    batch, _, _ = store.upsert_pending_input_fragment(first, trace_id="first", quiet_deadline=deadline)
    batch, _, _ = store.upsert_pending_input_fragment(
        message("八点杭麻还有位吗", "prompt-next"), trace_id="next", quiet_deadline=deadline,
    )
    claimed, _ = store.claim_pending_input_batch(
        batch_id=batch.batch_id, expected_version=batch.version, trace_id="input-batch",
    )
    received = aggregate_pending_input_batch(claimed, quiet_period_elapsed=True, trigger="quiet_period_elapsed")
    received.metadata["delivery_context"] = {
        "mode": "follow_up_after_immediate_ack", "immediate_ack_text": "来话元数据中的内容",
    }
    store.accept_user_input(received, trace_id="accepted", message_key="actual-input")
    store.append_assistant_turn(received.conversation_id, "行，我看看", "actual-ack", metadata={
        "message_type": "input_received_ack",
        "recipient_id": "someone-else" if actual_ack == "other_sender" else received.sender_id,
        "delivery_status": "pending_operator_send" if actual_ack == "pending" else "delivered",
        "input_window": {"batch_id": batch.batch_id, "batch_version": batch.version},
    })

    payload = AgentContextBuilder(store, ToolGateway(store)).build(received, trace_id="context").payload
    input_options = payload["current_message"]["metadata"]
    assert [row["text"] for row in input_options["input_window"]["fragments"]] == ["老板", "八点杭麻还有位吗"]
    assert input_options["input_sequence_guidance"]
    if actual_ack == "delivered":
        assert input_options["delivered_input_ack"]["text"] == "行，我看看"
    else:
        assert "delivered_input_ack" not in input_options
    assert "来话元数据中的内容" not in str(input_options)
