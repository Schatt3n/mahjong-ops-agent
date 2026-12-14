"""从候补登记到真实私聊收件，覆盖审查误批、送达重试和撤销。"""

from datetime import datetime, timedelta
import json
from unittest.mock import Mock

import pytest

from mahjong_agent_runtime import InMemoryAgentStore, SQLiteAgentStore, ToolCall
from mahjong_agent_runtime.group_chat.waiting_match_delivery import (
    WAITING_MATCH_NOTICE_TASK_TYPE, delivered_waiting_game_ids,
)
from mahjong_agent_runtime.models import using_clock

from .group_transport import SimulationMessenger
from .sim_adapter import build_runtime
from .venue_channel import SandboxChannel
from .venue_fixture import VenueFixtureAgent, _reply


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("outcome", ["delivered", "ack_lost", "cancelled"])
def test_waiting_match_is_reviewed_and_delivered_once(tmp_path, monkeypatch, backend, outcome):
    """坚持精确收件人和人数，回执丢失时复用原稿，撤销后停止外发。"""
    attempted = []
    reviewed = []
    wrong = "晚上八点开，杭麻1块打3小时，现在三缺一，打吗？"
    correct = "晚上八点开，杭麻1块打3小时，还差三位，打吗？"

    class NoticeAgent(VenueFixtureAgent):
        def complete(self, messages, **kwargs):
            context = self._context_payload(messages)
            trigger = context.get("system_trigger") or {}
            if trigger.get("trigger_type") != "waiting_demand_match_found":
                return super().complete(messages, **kwargs)
            attempted.append(trigger)
            return _reply(wrong if len(attempted) == 1 else correct)

    def approve(messages, **_):
        payload = json.loads(messages[-1]["content"])
        assert payload["semantic_fidelity_contract"]["seat_count_evidence"][0]["remaining_seats"] == 3
        reviewed.extend(item["text"] for item in payload["review_items"])
        return json.dumps({"approved": True, "needs_human": False, "reasoning_summary": "可发",
            "violations": [], "item_reviews": [{"item_id": item["item_id"], "approved": True, "violations": [],
                "suggested_safe_text": item["text"], "reasoning_summary": "可发", "follow_up_commitments": []}
                for item in payload["review_items"]]})

    store = InMemoryAgentStore() if backend == "memory" else SQLiteAgentStore(tmp_path / "agent.sqlite3")
    runtime, _ = build_runtime(store, "mock", offline_client=NoticeAgent(seed=23))
    runtime.action_processor.reply_self_review_enabled = True
    runtime.action_processor.reply_self_review_client = Mock(complete=Mock(side_effect=approve))
    channel = SandboxChannel(runtime, room_id="lobby", identities={"a": "甲", "b": "乙", "z": "旁观"},
        archive_path=tmp_path / "chat.sqlite3")
    recipient = channel.private_conversation_id("a")
    at = datetime.fromisoformat("2026-11-26T18:00:00+08:00")
    with using_clock(lambda: at):
        registration = runtime.tool_gateway.execute(ToolCall("register_waiting_demand", {
            "stake": "1", "game_type": "hangzhou_mahjong", "preferred_duration_hours": 3,
        }), trace_id="register-delegation", conversation_id=recipient, sender_id="a", sender_name="甲",
        step_index=1, source_message_id="authorized-wait")
        demand_id = registration.result["waiting_demand"]["demand_id"]
        new_table, _ = store.create_game(conversation_id=channel.private_conversation_id("b"), requirement={"game_type": "hangzhou_mahjong", "stake": "1",
                "start_time_kind": "scheduled", "planned_start_at": (at + timedelta(hours=2)).isoformat(),
                "duration_hours": 3}, trace_id="open-table", known_players=[{"customer_id": "b", "display_name": "乙"}], registered_by_customer_id="b")
        assert runtime.match_trigger.match_game(new_table.game_id, trace_id="match", source_tool="create_game") == [demand_id]
        task, = [task for task in store.scheduled_tasks.values() if task.task_type == WAITING_MATCH_NOTICE_TASK_TYPE]
        assert delivered_waiting_game_ids(store, conversation_id=recipient, sender_id="a") == set()
        if outcome == "cancelled":
            store.cancel_waiting_demands(conversation_id=recipient, sender_id="a")

    original = SimulationMessenger.send_private_message
    calls = []

    def capture(self, target, text, **kwargs):
        receipt = original(self, target, text, **kwargs)
        calls.append((target, text, receipt))
        if outcome == "ack_lost" and len(calls) == 1:
            raise OSError("fixture lost the acknowledgment after archival")
        return receipt

    monkeypatch.setattr(SimulationMessenger, "send_private_message", capture)
    channel.deliver_late_arrival_notice(task.task_id, source_message_id="first-due", sent_at=at)
    if outcome == "cancelled":
        assert not calls and not reviewed and not channel.events()
        return
    if outcome == "ack_lost":
        pending = store.scheduled_tasks[task.task_id]
        channel.deliver_late_arrival_notice(task.task_id, source_message_id="retry-due", sent_at=pending.due_at)
        assert len(calls) == 2 and calls[0] == calls[1]
    else:
        assert len(calls) == 1, (store.scheduled_tasks[task.task_id].last_error, len(attempted), reviewed)
    assert len(attempted) == 2 and correct in reviewed
    assert store.scheduled_tasks[task.task_id].status.value == "completed"
    message, = channel.events_for("a")
    assert message["text"] == correct and message["recipient_id"] == "a"
    assert channel.events_for("z") == []
    assert delivered_waiting_game_ids(store, conversation_id=recipient, sender_id="a") == {new_table.game_id}
    assert all(row.customer_id != "a" for row in store.require_game(new_table.game_id).participants)
