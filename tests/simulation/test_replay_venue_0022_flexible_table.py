"""用离线合同输出验证原桌征询、答复和到点提醒的真实沙盒投递。"""

from datetime import datetime, timedelta
import json

import pytest

from mahjong_agent_runtime import AgentRuntime, SQLiteAgentStore, StaticAgentClient
from mahjong_agent_runtime.tracing import JsonlTraceRecorder
from scripts.replay_venue_0022_flexible_table import BYSTANDER, CASE, GUEST, HOST, SOURCE_ID, _execute, _input_source_binding, _seed
from scripts.replay_venue_consent import ReplaySource

from .sim_adapter import StaticAgentLLMClient
from .venue_actors import ModelActor, generate_personas
from .venue_channel import AGENT_ID, MessageEnvelope, SandboxChannel
from .venue_fixture import _call, _reply
from .venue_scenario import VENUE
from .venue_write_guard import VenueWriteGuard


@pytest.mark.parametrize("route", [
    "direct", "aggregation", "aggregation-retry", "aggregation-update-fact-repair",
    "model-accepted", "model-declined", "model-waits",
])
def test_exact_flexible_table_replay_has_three_independent_private_receipts(tmp_path, monkeypatch, route):
    """对照固定输入与角色模型入口，通过实际通道和 SQLite 核对结果。"""
    first_at = datetime.fromisoformat("2026-11-26T19:35:00+08:00")
    second_at = first_at.replace(minute=37)
    eta = first_at.replace(hour=20, minute=3).isoformat()
    texts = ("老板 看到19:30后红中1块那桌 还有位吗 我现在出门大概20:03到 能等到那时候吗",
             "行 那我20:03左右到 要是人没齐或者没位了跟我说一声")
    messages = tuple(MessageEnvelope(f"source-{index}", GUEST, text, stamp, "private", AGENT_ID)
                     for index, (text, stamp) in enumerate(zip(texts, (first_at, second_at))))
    histories = (
        MessageEnvelope("sender-private-history", HOST, "老板，那就帮我组一桌吧，我七点半能到。",
                        first_at - timedelta(minutes=25), "private", AGENT_ID),
        MessageEnvelope("guest-private-history", GUEST, "我自己住得远，先不出门。",
                        first_at - timedelta(minutes=24), "private", AGENT_ID),
    )
    terms = {"game_type": "red_center_mahjong", "stake": "1", "start_time_kind": "asap_when_full"}
    source = ReplaySource(42, {HOST: "桌主", GUEST: "顾客", BYSTANDER: "旁观者"}, VENUE, {
        "source_game_id": SOURCE_ID, "requirement": terms | {"opening_not_before_at": first_at.replace(minute=30).isoformat()},
        "status": "inviting", "created_at": first_at.replace(minute=7).isoformat(), "eta": eta,
        "source_sha256": {}, "source_turns": [], "historical_responses": [],
    }, (*histories, *messages), source_kind=CASE)
    consent = json.dumps({"permissions": [{"scope": "table_eta_reminder", "evidence": texts[1],
                                          "offer_message_id": None, "offer_evidence": None}]}, ensure_ascii=False)
    guard = VenueWriteGuard(StaticAgentClient(['{"permissions":[]}', consent, '{"permissions":[]}']),
                            tmp_path / "write_authorization.jsonl")
    store = SQLiteAgentStore(tmp_path / "agent.sqlite3")
    responses = []
    production_private_aggregation = route != "direct"
    repair_update = route == "aggregation-update-fact-repair"
    actor_mode = route.startswith("model-")
    waits = route == "model-waits"
    outcome = "declined" if route == "model-declined" else "accepted"
    actor_reply = "我八点没法等。" if outcome == "declined" else "我能等到八点过一点，先别留位。"
    omitted_decision = "这桌人齐开。你估20:03左右到。你还来吗？"
    suggested_text = "这桌答应可以等到20:03左右，收到请本人确认。"
    accepted_update = ("原桌等不到八点，没给你留位。如果要另外找可以告诉我。" if outcome == "declined" else
                      "这桌我问过了，可以等到大概20:03。你还来吗？现在没给你留位。")
    repair_prompts = []
    host_gate_calls = []
    if production_private_aggregation:
        from scripts import agent_runtime_app

        def input_gate(message, *, trace_id, runtime, quiet_period_elapsed, **kwargs):
            if message.sender_id == HOST:
                host_gate_calls.append(quiet_period_elapsed)
                if route == "aggregation-retry" and not quiet_period_elapsed:
                    failure = {"action": "wait_for_more_input", "technical_failure": "read_timeout",
                               "completion_diagnostics": {"attempts": [
                                   {"transport_timeout": True, "body_complete": False,
                                    "failure_reason": "timeout_reading_response_body"},
                                   {"transport_timeout": True, "body_complete": False,
                                    "failure_reason": "timeout_waiting_for_response_headers"},
                               ]}}
                    runtime.trace_recorder.record(trace_id, "wechaty_input_gate_error", failure, level="WARN")
                    return failure
            return {"action": "process_business"}

        monkeypatch.setattr(agent_runtime_app, "run_wechaty_input_gate", input_gate)

    class Planner:
        """只有桌主回复依赖前面真正生成的任务编号，其他输出全部冻结。"""

        def complete(self, supplied_messages, **kwargs):
            if "semantic_fact_loss" in supplied_messages[-1]["content"]:
                repair_prompts.append(supplied_messages)
            response = responses.pop(0)
            if response is not None:
                return response
            payload = StaticAgentLLMClient._context_payload(supplied_messages)
            item, = payload["pending_late_arrival_decisions"]
            return _call("record_late_arrival_decision", {"decision_task_id": item["decision_task_id"],
                "decision": outcome, "evidence_message_id": payload["current_message"]["message_id"]})

    seen = []

    class Reviewer:
        """只模拟审查结论，保留审查输入投影与承诺引用检查。"""

        def complete(self, supplied_messages, **kwargs):
            payload = json.loads(supplied_messages[-1]["content"])
            item, = payload["review_items"]
            seen.append((payload["review_scope"], item["recipient_id"], payload))
            commitments = []
            quote = "到时还缺人或没位，我就跟你说一声"
            if quote in item["text"]:
                proof, = [row for row in payload["follow_up_commitment_evidence"]
                          if row["ref"].startswith("table_eta_reminder:")]
                commitments.append({"quote": quote, "kind": "finite_recheck", "arrangement_ref": proof["ref"]})
            approved = item["text"] != omitted_decision
            violations = [] if approved else ["semantic_fact_loss"]
            return json.dumps({"approved": approved, "needs_human": False, "reasoning_summary": "数据据实",
                "violations": violations, "item_reviews": [{"item_id": item["item_id"], "approved": approved, "violations": violations,
                    "suggested_safe_text": item["text"] if approved else suggested_text, "external_action_attributions": [],
                    "follow_up_commitments": commitments}]}, ensure_ascii=False)

    try:
        runtime = AgentRuntime(llm_client=Planner(), store=store, tool_gateway=guard.guarded_gateway(store),
                               reply_self_review_enabled=True, reply_self_review_client=Reviewer(),
                               trace_recorder=JsonlTraceRecorder(tmp_path / "agent_trace.log"))
        channel = SandboxChannel(runtime, room_id="venue-group", identities=source.identities,
                                 archive_path=tmp_path / "chat.sqlite3", write_guard=guard,
                                 production_private_routing=production_private_aggregation,
                                 production_private_aggregation=production_private_aggregation)
        game_id = _seed(store, channel, source)
        lookup = _call("search_current_games", {"lookup_scope": "specific_table", "requirement": terms, "include_nearby": False})
        timing = {"game_id": game_id, "arrival_at": eta}
        responses[:] = [
            lookup, _call("request_late_arrival", timing), _reply("现在还差三位，能不能等你到八点零三还没定，也没留位。"),
            json.dumps({"text": "这桌有个人大概20:03到，能等吗？"}, ensure_ascii=False),
            lookup, _call("schedule_table_eta_reminder", timing | {"condition": "not_ready_or_no_seat"}),
            _reply("那我记下20:03看这桌。到时还缺人或没位，我就跟你说一声。"),
            *([] if waits else [None, _reply("好，收到。")]),
            *([json.dumps({"text": omitted_decision}, ensure_ascii=False)] if repair_update else []),
            *([] if waits else [json.dumps({"text": accepted_update}, ensure_ascii=False)]),
            json.dumps({"text": "现在这桌还没凑齐，还差三个人。现在没有给你留位。"}, ensure_ascii=False),
        ]
        options = {"controlled_reply": True}
        if actor_mode:
            action = {"action": "wait"} if waits else {"action": "send", "text": actor_reply}
            options = {"recipient_actor": ModelActor(StaticAgentClient([json.dumps(action, ensure_ascii=False)])),
                       "personas": {person.sender_id: person for person in generate_personas(source.seed)
                                    if person.sender_id in source.identities}}
        report = _execute(store, channel, source, game_id, tmp_path / "events.jsonl", **options)
        assert report["checks"] and all(report["checks"].values()), report
        assert not responses and report["status"] == "inconclusive" and guard.healthy()
        assert [row["recipient_id"] for row in report["actual_replies"]] == [GUEST, GUEST]
        if actor_mode:
            assert report["recipient_reply_mode"] == "recipient_model" and "controlled_host_inbound" not in report
            actor_round = report["recipient_round"]
            assert actor_round["recipient_id"] == HOST and actor_round["visible_receipt_verified"]
            assert actor_round["caused_by"] == report["actual_receipts"]["host_question"]["message_id"]
            assert actor_round["decision"]["context"]["delivery"]["message_id"] == actor_round["caused_by"]
            assert {row["message_id"] for row in actor_round["decision"]["context"]["history"]} == {
                "sender-private-history", actor_round["caused_by"],
            }
            assert report["recipient_outcome"] == ("pending" if waits else outcome)
            assert report["recipient_inbound"] is None if waits else report["recipient_inbound"]["text"] == actor_reply
        else:
            assert report["recipient_reply_mode"] == "controlled_input" and report["recipient_round"] is None
            assert report["controlled_host_inbound"]["quoted_message_id"] == report["actual_receipts"]["host_question"]["message_id"]
        if route == "aggregation-retry":
            retry = report["controlled_host_gate_retry"]
            assert host_gate_calls == [False, True] and retry["retry_receipt_count"] == 1
            assert retry["source_message_id"] == report["controlled_host_inbound"]["message_id"]
            assert datetime.fromisoformat(retry["original_at"]) == datetime.fromisoformat(report["controlled_host_inbound"]["sent_at"])
            assert datetime.fromisoformat(retry["retry_at"]) == datetime.fromisoformat(
                report["actual_receipts"]["requester_decision_update"]["sent_at"])
        else:
            assert report["recipient_input_gate_retry"] is None
        bindings = report["input_source_bindings"]
        expected_bindings = {"wait_question", "eta_reminder"} if waits else {"wait_question", "eta_reminder", "organizer_answer"}
        assert set(bindings) == expected_bindings
        expected_kind = "single_fragment_batch" if production_private_aggregation else "direct"
        assert all(row["source_kind"] == expected_kind for row in bindings.values())
        wait, eta_reminder = bindings["wait_question"], bindings["eta_reminder"]
        assert (wait["raw_message_id"], eta_reminder["raw_message_id"]) == tuple(msg.message_id for msg in messages)
        assert _input_source_binding(store, channel, messages[0], "input_batch_forged:v1", wait["trace_id"]) is None
        assert _input_source_binding(store, channel, messages[1], wait["runtime_source_message_id"], wait["trace_id"]) is None
        reminder, = [(recipient, context) for scope, recipient, context in seen if scope == "table_eta_reminder"]
        assert reminder[0] == GUEST
        table_facts, = reminder[1]["active_game_visible_summaries"]
        assert table_facts["availability"] == "not_ready" and table_facts["missing_players"] == 3
        assert table_facts["seat_reserved"] is False
        notice_evidence = {scope: context["review_items"][0].get("action_evidence") for scope, _, context in seen
                           if scope in {"late_arrival_question", "late_arrival_update", "table_eta_reminder"}}
        assert notice_evidence["late_arrival_question"] is None and notice_evidence["table_eta_reminder"] is None
        if not waits:
            assert notice_evidence["late_arrival_update"]["contact_started"] is True
            assert notice_evidence["late_arrival_update"]["source"] == "late_arrival_question_delivery_receipts"
        updates = [context for scope, _, context in seen if scope == "late_arrival_update"]
        assert all(context["current_message"]["metadata"]["input_source"] == "system_trigger" for context in updates)
        assert [context["review_items"][0]["text"] for context in updates] == (
            [omitted_decision, accepted_update] if repair_update else [] if waits else [accepted_update])
        result_receipt = report["actual_receipts"]["requester_decision_update"]
        assert result_receipt is None if waits else result_receipt["text"] == accepted_update
        assert len(repair_prompts) == int(repair_update)
        if repair_update:
            repair_input = json.dumps(repair_prompts[0], ensure_ascii=False)
            assert "原桌同意等到给定的本人到店时间" in repair_input
            assert omitted_decision not in repair_input and suggested_text not in repair_input
        assert any(row["ref"].startswith("table_eta_reminder:") for scope, recipient, context in seen
                   if scope == "reply_to_user" and recipient == GUEST for row in context["follow_up_commitment_evidence"])
    finally:
        store._connection.close()
