"""用正式运行时和独立模拟消息账本核对多人协商，不预置提问、答复或回告的回执。"""

from dataclasses import dataclass
from datetime import datetime, timedelta
import json

import pytest

from mahjong_agent_runtime import AgentRuntime, SQLiteAgentStore
from mahjong_agent_runtime.domains.table_condition_negotiation import (
    ANSWER_TABLE_CONDITION,
    REQUEST_TABLE_CONDITION,
    TABLE_CONDITION_QUESTION,
    TABLE_CONDITION_UPDATE,
    table_condition_delivery_receipt,
)
from mahjong_agent_runtime.models import using_clock
from mahjong_agent_runtime.tracing import JsonlTraceRecorder
from scripts import agent_runtime_app

from .sim_adapter import StaticAgentLLMClient
from .venue_channel import AGENT_ID, MessageEnvelope, SandboxChannel
from .venue_fixture import _call, _reply

AT = datetime.fromisoformat("2026-11-26T19:05:00+08:00")
ORIGINAL_START = AT.replace(minute=30)
NEW_START = AT.replace(hour=20, minute=0)
ROOM = "venue-condition-flow"
PLAYERS = {"first": "阿青", "second": "小李", "guest": "阿成", "observer": "小吴"}
SOURCE = "老板，七点半杭麻2块那桌帮我问下，能改八点开无烟的话我一个人参加。"
FIRST_VOTE = "八点可以，无烟也行。"
SECOND_VOTE = {"accepted": "我也行，八点开无烟。", "declined": "八点我等不了。"}
PROPOSAL = {"start_time": NEW_START.isoformat(), "smoke_preference": "no_smoking"}
QUESTION = "七点半杭麻那桌，改八点开、无烟你行吗？"
RESULT = {
    "joined": "八点无烟给你记上了。还缺一个，先别出门。",
    "declined": "这桌时间没谈拢，要不要按你的时间另组？",
}
LOOKUP = {
    "lookup_scope": "specific_table",
    "requirement": {
        "game_type": "hangzhou_mahjong",
        "stake": "2",
        "start_time_kind": "scheduled",
        "planned_start_at": ORIGINAL_START.isoformat(),
    },
    "include_nearby": False,
}


@dataclass(frozen=True)
class _Scenario:
    source: str = SOURCE
    proposal: dict | None = None
    question: str = QUESTION
    first_vote: str = FIRST_VOTE
    members: tuple = ("first", "second")
    joined_reply: str = RESULT["joined"]
    second_clock_role: str = "opening"
    allow_proposal: bool = True
    recover_before_lookup: bool = False

    @property
    def terms(self):
        return PROPOSAL if self.proposal is None else self.proposal


EARLIEST = _Scenario(
    source="老板，七点半杭麻2块那桌，我最早八点才能到，能等就算我。",
    proposal={"start_time": NEW_START.isoformat()}, question="七点半杭麻那桌，改八点开你行吗？",
    first_vote="行，八点开。", members=("first",), joined_reply="八点开给你记上了。还缺两位，先别出门。",
    second_clock_role="arrival_not_before", recover_before_lookup=True,
)
ESTIMATE = _Scenario(
    source="老板，七点半杭麻2块那桌，我大概20:03到，能等到那时候吗？",
    proposal={"start_time": NEW_START.replace(minute=3).isoformat()}, members=("first",),
    second_clock_role="arrival_estimate", allow_proposal=False,
)


def _json(value):
    return json.dumps(value, ensure_ascii=False)


class _Planner:
    """按实际查询和实际送达后的上下文选登记动作，桩内不访问业务库。"""

    def __init__(self, scenario):
        self.scenario = scenario
        self.original_game_id = None

    def complete(self, messages, **_options):
        context = StaticAgentLLMClient._context_payload(messages)
        case = self.scenario
        if context.get("outcome") == "pending":
            assert context["proposed_conditions"] == case.terms
            return _json({"text": case.question})
        if context.get("outcome") in RESULT:
            if context["outcome"] == "joined":
                assert context["remaining_seats"] == 3 - len(case.members) and context["seat_reserved"]
                assert all(context["current_conditions"][key] == value for key, value in case.terms.items())
                return _json({"text": case.joined_reply})
            return _json({"text": RESULT[context["outcome"]]})

        message = context["current_message"]
        previous = context.get("turn_tool_evidence") or []
        if message["text"] == case.source:
            if not previous:
                if case.recover_before_lookup:
                    return _call(REQUEST_TABLE_CONDITION, {"game_id": self.original_game_id,
                        "proposed_conditions": case.terms})
                return _call("search_current_games", LOOKUP)
            outcome = previous[-1]
            if outcome["name"] == REQUEST_TABLE_CONDITION and outcome["result"].get("retryable_no_effect"):
                return _call("search_current_games", LOOKUP)
            if outcome["name"] == "search_current_games":
                match, = outcome["result"]["matches"]
                assert outcome["allowed"] and outcome["result"]["lookup_scope"] == "specific_table"
                return _call(REQUEST_TABLE_CONDITION, {
                    "game_id": match["game"]["game_id"], "proposed_conditions": case.terms,
                })
            assert outcome["name"] == REQUEST_TABLE_CONDITION and outcome["allowed"] is case.allow_proposal, outcome
            if not case.allow_proposal:
                return _reply("这桌还缺三位，先别出门。")
            assert outcome["result"]["table_condition_request"]["contact_started"] is False
            return _reply("我去问问这桌，先别出门。")

        if previous:
            outcome = previous[-1]
            assert outcome["name"] == ANSWER_TABLE_CONDITION and outcome["allowed"], outcome
            return _reply("行，知道了。")

        pending, = context["pending_table_condition_questions"]
        assert pending["proposed_conditions"] == case.terms
        assert pending["delivery_id"] == message["quoted_message"]["message_id"]
        decision = "declined" if message["text"] == SECOND_VOTE["declined"] else "accepted"
        return _call(ANSWER_TABLE_CONDITION, {
            "question_task_id": pending["question_task_id"],
            "evidence_message_id": message["message_id"],
            "decision": decision,
        })


class _Consent:
    """独立核对原话，答复必须带同一私聊真实发出的完整问题。"""

    def __init__(self, scenario):
        self.scenario = scenario
        self.verified = []

    def complete(self, messages, **_options):
        payload = json.loads(messages[-1]["content"])
        case = self.scenario
        if "current_clock_observation" in payload:
            cite, = [entry for entry in payload["conversation"] if entry["current"]]
            assert cite["text"] == case.source
            return _json({
                "clock_role": "other", "clock_roles": [{"clock_ref": 1, "role": "other"},
                                                       {"clock_ref": 2, "role": case.second_clock_role}],
                "lookup_scope": "specific_table", "opening_window": None, "opening_dayparts": None,
                "accepted_stake_range": None, "known_cap_score": None, "max_duration_hours": None,
                "agreed_duration_hours": None, "has_fixed_opening_authority": False,
                "opening_customer_ref": None, "current_ref": cite["ref"], "supporting_customer_refs": [cite["ref"]],
            })
        current = payload["current"]
        if current == case.source:
            assert payload["question"] is None and payload["proposed_conditions"] == case.terms
            assert payload["applicable_table_conditions"]["start_time"] == ORIGINAL_START.isoformat()
            meaning = "conditional_join"
        else:
            assert current in (case.first_vote, *SECOND_VOTE.values())
            assert payload["question"] == case.question and payload["proposed_conditions"] == case.terms
            assert payload["applicable_table_conditions"]["start_time"] == ORIGINAL_START.isoformat()
            meaning = "declined" if current == SECOND_VOTE["declined"] else "accepted"
        self.verified.append((current, meaning))
        return _json({"meaning": meaning, "quote": current})


class _Reviewer:
    """只替换语义模型结果，保留独立审查发起和末端合同。"""

    def __init__(self, scenario):
        self.scenario = scenario
        self.notices = []

    def complete(self, messages, **_options):
        context = json.loads(messages[-1]["content"])
        item, = context["review_items"]
        if context["review_scope"] in {TABLE_CONDITION_QUESTION, TABLE_CONDITION_UPDATE}:
            assert context["current_message"]["metadata"]["input_source"] == "system_trigger"
            assert self.scenario.source not in str(context) and self.scenario.first_vote not in str(context)
            self.notices.append((item["recipient_id"], item["text"]))
        return _json({
            "approved": True, "needs_human": False, "reasoning_summary": "原桌证据明确", "violations": [],
            "item_reviews": [{
                "item_id": item["item_id"], "approved": True, "violations": [],
                "suggested_safe_text": item["text"], "external_action_attributions": [], "follow_up_commitments": [],
            }],
        })


@pytest.mark.parametrize("scenario,last_decision", [
    (_Scenario(), "accepted"), (_Scenario(), "declined"), (EARLIEST, "accepted"), (ESTIMATE, None),
], ids=["two-agree", "one-declines", "hard-arrival-and-one-seat", "approximate-arrival-cannot-fix-opening"])
def test_venue_table_condition_flow(tmp_path, monkeypatch, scenario, last_decision):
    """原桌顾客各自收到同一提议。只有明确、可靠的提议获全体同意才改时并加一席。"""

    def process_complete_message(*_args, **_options):
        return {"action": "process_business"}

    monkeypatch.setattr(agent_runtime_app, "run_wechaty_input_gate", process_complete_message)
    consent = _Consent(scenario)
    reviewer = _Reviewer(scenario)
    store = SQLiteAgentStore(tmp_path / "tables.sqlite3")
    try:
        planner = _Planner(scenario)
        runtime = AgentRuntime(llm_client=planner, store=store, table_availability_client=consent,
                               reply_self_review_enabled=True, reply_self_review_client=reviewer,
                               trace_recorder=JsonlTraceRecorder(tmp_path / "trace.jsonl"))
        channel = SandboxChannel(runtime, room_id=ROOM, identities=PLAYERS, archive_path=tmp_path / "receipts.sqlite3",
                                 production_private_routing=True, production_private_aggregation=True)
        with using_clock(lambda: AT - timedelta(minutes=5)):
            game, _ = store.create_game(conversation_id=channel.private_conversation_id("first"),
                organizer_id="first", organizer_name=PLAYERS["first"],
                requirement=LOOKUP["requirement"] | {"smoke_preference": "any"},
                known_players=[{"customer_id": member, "display_name": PLAYERS[member], "seat_count": 1}
                               for member in scenario.members], trace_id="starting-table")
            store.ensure_game_board_arrangement(game.game_id, trace_id="starting-table")
        planner.original_game_id = game.game_id
        original = store.require_game(game.game_id).to_dict()

        request = MessageEnvelope("guest-request", "guest", scenario.source, AT, "private", AGENT_ID)
        request_response = channel.send(request)
        search, = [row for row in request_response["tool_results"] if row["name"] == "search_current_games"]
        exact, = search["result"]["matches"]
        assert exact["match_kind"] == "exact" and exact["game"]["game_id"] == game.game_id
        if scenario.recover_before_lookup:
            first, retried = [row for row in request_response["tool_results"] if row["name"] == REQUEST_TABLE_CONDITION]
            assert not first["called"] and not first["allowed"] and first["state_transitions"] == []
            assert first["result"]["retryable_no_effect"] is True
            assert retried["allowed"] and not retried["deduplicated"]
            assert first["idempotency_key"] == retried["idempotency_key"]
        assert store.require_game(game.game_id).to_dict() == original

        questions = {task.subject_id: task for task in store.scheduled_tasks.values()
                     if task.task_type == TABLE_CONDITION_QUESTION}
        if not scenario.allow_proposal:
            proposal, = [row for row in request_response["tool_results"] if row["name"] == REQUEST_TABLE_CONDITION]
            assert not proposal["allowed"]
            assert request_response["final_reply"] == "这桌还缺三位，先别出门。", request_response
            assert consent.verified == [(scenario.source, "conditional_join")]
            assert not questions and not channel.events_for("first")
            return
        assert request_response["final_reply"] == "我去问问这桌，先别出门。", request_response
        assert set(questions) == set(scenario.members)
        assert len({task.payload["proposal_id"] for task in questions.values()}) == 1
        deliveries = {}
        for member, task in questions.items():
            receipt = table_condition_delivery_receipt(store, task, at=AT)
            assert receipt is not None and receipt.conversation_id == channel.private_conversation_id(member)
            row, = [row for row in channel.events_for(member) if row["message_id"] == receipt.metadata["delivery_id"]]
            assert (row["recipient_id"], row["kind"], row["direction"], row["text"]) == (
                member, "private", "outbound", scenario.question,
            )
            deliveries[member] = row["message_id"]
        assert not set(deliveries.values()).intersection(row["message_id"] for row in channel.events_for("guest"))
        assert not channel.events_for("observer")

        def vote(member, text, minutes_after):
            return channel.send(MessageEnvelope(f"vote-{member}", member, text, AT + timedelta(minutes=minutes_after),
                                               "private", AGENT_ID, deliveries[member]))

        expected_verifications = [(scenario.source, "conditional_join")]
        final_member = scenario.members[-1]
        final_vote = scenario.first_vote
        if len(scenario.members) == 2:
            first_response = vote("first", scenario.first_vote, 1)
            assert first_response["final_reply"] == "行，知道了。", first_response
            assert store.require_game(game.game_id).to_dict() == original
            assert not any(task.task_type == TABLE_CONDITION_UPDATE for task in store.scheduled_tasks.values())
            expected_verifications.append((scenario.first_vote, "accepted"))
            final_vote = SECOND_VOTE[last_decision]

        final_response = vote(final_member, final_vote, len(scenario.members))
        assert final_response["final_reply"] == "行，知道了。", final_response
        assert consent.verified == [*expected_verifications, (final_vote, last_decision)]
        update, = [task for task in store.scheduled_tasks.values() if task.task_type == TABLE_CONDITION_UPDATE]
        result = update.payload["outcome"]
        changed = store.require_game(game.game_id)
        if last_decision == "accepted":
            assert result == "joined"
            assert changed.planned_start_at == NEW_START
            if "smoke_preference" in scenario.terms:
                assert changed.requirement["smoke_preference"] == scenario.terms["smoke_preference"]
            assert changed.remaining_seats() == 3 - len(scenario.members)
            assert {player.customer_id for player in changed.participants if player.status in {"joined", "confirmed"}} == {
                *scenario.members, "guest",
            }
            assert store.get_board_eligible_games(ROOM)[0].planned_start_at == NEW_START
        else:
            assert result == "declined" and changed.to_dict() == original
        assert set(store.games) == {game.game_id}

        update_receipt = table_condition_delivery_receipt(store, update, at=AT + timedelta(minutes=2))
        assert update_receipt is not None
        delivery_id = update_receipt.metadata["delivery_id"]
        received, = [row for row in channel.events_for("guest") if row["message_id"] == delivery_id]
        result_text = scenario.joined_reply if result == "joined" else RESULT[result]
        assert (received["kind"], received["direction"], received["text"]) == ("private", "outbound", result_text)
        assert not any(row["message_id"] == delivery_id for row in channel.events_for(final_member))
        assert not channel.events_for("observer")
        expected_notices = [(member, scenario.question) for member in scenario.members] + [("guest", result_text)]
        assert sorted(reviewer.notices) == sorted(expected_notices)

        before_replay = channel.events()
        assert vote(final_member, final_vote, len(scenario.members))["delivery_deduplicated"] is True
        assert channel.events() == before_replay
        assert store.require_game(game.game_id).to_dict() == changed.to_dict()
    finally:
        store._connection.close()
