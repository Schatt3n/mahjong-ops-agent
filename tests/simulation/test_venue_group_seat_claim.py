"""验证同一张已公开的群看板牌局不会发出与真实余位冲突的回复。"""

from dataclasses import replace
from datetime import datetime, timedelta
import json

import pytest

from mahjong_agent_runtime import AgentRuntime, InMemoryTraceRecorder, SQLiteAgentStore, StaticAgentClient, UserMessage
from mahjong_agent_runtime.domains.delivered_game_offer import seat_facts_for_reply
from mahjong_agent_runtime.group_chat.topic_context import GROUP_TABLE_REPLY, group_table_reply_reference
from mahjong_agent_runtime.models import using_clock

from .venue_channel import MessageEnvelope, SandboxChannel
from .venue_fixture import _call, _reply


ROOM = "public-seat-evidence"
AT = datetime.fromisoformat("2026-11-26T18:39:30+08:00")
OPENING = AT.replace(hour=19, minute=0, second=0).isoformat()
SOURCE = "七点那桌杭麻一块的 我19点半才能到 还能留位吗"
WRONG = "这桌七点开，现在三缺一。19点半能不能留位还定不了，得看桌上。"
CORRECT = "七点那桌还缺三位。七点半能不能留位，得看桌上。"
RULE = "customer_visible_contract:seat_count.current_table_mismatch"


class _AlwaysApprove:
    def __init__(self):
        self.requests = []

    def complete(self, messages, **_options):
        data = json.loads(messages[-1]["content"])
        self.requests.append(data)
        return json.dumps({"approved": True, "needs_human": False, "violations": [], "reasoning_summary": "放行",
            "item_reviews": [{"item_id": item["item_id"], "approved": True, "violations": [],
                              "suggested_safe_text": item["text"], "follow_up_commitments": []}
                             for item in data["review_items"]]}, ensure_ascii=False)


@pytest.mark.parametrize("query_tool_used", [True, False])
def test_public_quote_of_delivered_owner_table_reply_uses_current_same_table(tmp_path, query_tool_used):
    """另一成员可引用老板实际发出的同桌桌况，审查按当前人数而非旧看板或旧回复。"""
    store = SQLiteAgentStore(tmp_path / "agent.sqlite3")
    traces = InMemoryTraceRecorder()
    planner = StaticAgentClient([])
    reviewer = _AlwaysApprove()
    runtime = AgentRuntime(llm_client=planner, store=store, trace_recorder=traces,
                           reply_self_review_client=reviewer, reply_self_review_enabled=True)
    people = {"host": "测试发局人", "first": "测试问局客", "guest": "测试追问人", "b": "测试上桌人"}
    room = "group-quote-seat-evidence"
    channel = SandboxChannel(runtime, room_id=room, archive_path=tmp_path / "chat.sqlite3", identities=people)
    terms = {"game_type": "hangzhou_mahjong", "stake": 1, "start_time_kind": "asap_when_full"}
    with using_clock(lambda: AT - timedelta(minutes=2)):
        game, _ = store.create_game(conversation_id=channel.private_conversation_id("host"), requirement=terms, trace_id="seed", known_players=[{"customer_id": "host", "display_name": people["host"]}], registered_by_customer_id="host")
        store.ensure_game_board_arrangement(game.game_id, trace_id="arrange-board")
    board = channel.publish_board(trace_id="board", sent_at=AT - timedelta(seconds=30))
    board_item, = board["archive_outputs"]
    snapshot, = board["snapshots"]
    with using_clock(lambda: AT - timedelta(seconds=10)):
        store.join_game(game_id=game.game_id, customer_id="b", display_name=people["b"], trace_id="second-seat")

    def routing(message_id, **extra):
        return json.dumps({"intent": "query", "topic_action": "none", "topic_id": None, "goal_relation": "none",
            "task_context_id": None, "public_summary": {}, "confidence": 0.95, "reasoning": "问当前桌况",
            "constraints": {"source_message_id": message_id}, "source_message_id": message_id, **extra}, ensure_ascii=False)

    actual_board_reply = "有的，1块杭麻那桌现在两个，还差两位，人齐开。"
    if query_tool_used:
        planner.outputs.extend([routing("first-query"),
            _call("search_current_games", {"lookup_scope": "specific_table", "requirement": terms})])
    else:
        planner.outputs.append(routing("first-query",
            board_reference={"snapshot_id": snapshot["snapshot_id"], "display_no": 1}))
    planner.outputs.append(_reply(actual_board_reply))
    first = channel.send(MessageEnvelope("first-query", "first", "1块杭麻人齐开那桌还有位吗", AT, "group", room,
                                         board_item["message_id"]))
    quoted, = first["archive_outputs"]
    assert quoted["text"] == actual_board_reply
    reference = store.resolve_message_reference(conversation_id=channel.group_conversation_id, message_id=quoted["message_id"])
    assert reference is not None and reference.business_ref_type == GROUP_TABLE_REPLY and reference.business_ref_id == game.game_id
    assert group_table_reply_reference(store, channel=reference.channel, room_id="different-room",
        conversation_id=reference.conversation_id, message_id=reference.message_id, at=AT) is None
    assert group_table_reply_reference(store, channel=reference.channel, room_id=room,
        conversation_id="different-conversation", message_id=reference.message_id, at=AT) is None
    assert group_table_reply_reference(store, channel=reference.channel, room_id=room,
        conversation_id=reference.conversation_id, message_id=reference.message_id, at=AT - timedelta(seconds=1)) is None

    followup = AT + timedelta(seconds=30)
    with using_clock(lambda: AT + timedelta(seconds=10)):
        store.join_game(game_id=game.game_id, customer_id="first", display_name=people["first"], trace_id="third-seat")
    wrong, correct = "这桌还差两位。", "这桌还差一位。人齐开。"
    planner.outputs.extend([routing("quoted-query"), _reply(wrong), _reply(correct)])
    result = channel.send(MessageEnvelope("quoted-query", "guest", "这桌还差几个", followup, "group", room,
                                         quoted["message_id"]))
    receipt, = result["archive_outputs"]
    assert receipt["text"] == correct and not any(tool["name"] == "search_current_games" for tool in result["tool_results"])
    assert any(RULE in str(tool.get("result")) for tool in result["tool_results"])
    wrong_item = next(item for review in reviewer.requests for item in review["review_items"] if item["text"] == wrong)
    assert wrong_item["seat_claim_evidence"][0]["game_id"] == game.game_id
    assert wrong_item["seat_claim_evidence"][0]["remaining_seats"] == 1
    assert wrong_item["table_duration_fit_evidence"] == {
        "game_id": game.game_id, "agreed_duration_hours": None, "agreed_end_at": None, "planned_start_at": None,
    }


@pytest.mark.parametrize("review_enabled", [True, False])
@pytest.mark.parametrize("explicit_board_reference", [True, False])
def test_public_named_table_claim_needs_accurate_seat_count(tmp_path, review_enabled, explicit_board_reference):
    """核对同轮查到的公开桌，即使分类漏引用或审查放行也不发错人数。"""
    store = SQLiteAgentStore(tmp_path / "agent.sqlite3")
    traces = InMemoryTraceRecorder()
    planner = StaticAgentClient([])
    reviewer = _AlwaysApprove()
    runtime = AgentRuntime(llm_client=planner, store=store, trace_recorder=traces,
                           reply_self_review_client=reviewer, reply_self_review_enabled=review_enabled)
    channel = SandboxChannel(runtime, room_id=ROOM, archive_path=tmp_path / "chat.sqlite3",
                             identities={"host": "测试发局人", "guest": "测试问局客", "other": "测试群友"})
    seed = AT - timedelta(minutes=2)
    terms = {"game_type": "hangzhou_mahjong", "stake": 1, "start_time_kind": "scheduled", "planned_start_at": OPENING}
    try:
        with using_clock(lambda: seed):
            game, _ = store.create_game(conversation_id=channel.private_conversation_id("host"), requirement=terms, trace_id="seed", known_players=[{"customer_id": "host", "display_name": "测试发局人"}], registered_by_customer_id="host")
            store.ensure_game_board_arrangement(game.game_id, trace_id="arrange-board")
        board = channel.publish_board(trace_id="board", sent_at=AT - timedelta(seconds=30))
        snapshot, = board["snapshots"]
        board_delivery, = board["archive_outputs"]
        assert snapshot["external_message_id"] == board_delivery["message_id"]
        classification = {"intent": "query", "topic_action": "none", "topic_id": None, "goal_relation": "none",
                          "task_context_id": None, "public_summary": {}, "confidence": 0.95, "reasoning": "问同一桌的余位",
                          "constraints": {"source_message_id": "archived-public-query"},
                          "source_message_id": "archived-public-query"}
        if explicit_board_reference:
            classification["board_reference"] = {"snapshot_id": snapshot["snapshot_id"], "display_no": 1}
        planner.outputs.extend([
            json.dumps(classification, ensure_ascii=False),
            _call("search_current_games", {"lookup_scope": "specific_table", "requirement": terms}),
            _reply(WRONG), _reply(CORRECT),
        ])
        message = MessageEnvelope("archived-public-query", "guest", SOURCE, AT, "group", ROOM)
        result = channel.send(message)
        search, = [tool for tool in result["tool_results"] if tool["name"] == "search_current_games"]
        match, = search["result"]["matches"]
        assert match["match_kind"] == "exact" and match["game"]["game_id"] == game.game_id
        assert match["game"]["seat_summary"]["remaining_seats"] == 3
        receipt, = result["archive_outputs"]
        assert (receipt["kind"], receipt["recipient_id"], receipt["text"]) == ("group", ROOM, CORRECT)
        reference = store.resolve_message_reference(conversation_id=channel.group_conversation_id,
                                                    message_id=receipt["message_id"])
        assert bool(reference and reference.business_ref_type == GROUP_TABLE_REPLY) is review_enabled
        assert [row["text"] for row in channel.events_for("other")][-2:] == [SOURCE, CORRECT]
        corrections = [tool for tool in result["tool_results"] if tool["name"] == "customer_visible_content_review"
                       and tool["result"].get("approved") is False]
        assert len(corrections) == 1 and RULE in json.dumps(corrections[0]["result"], ensure_ascii=False)
        review = [item for payload in reviewer.requests if payload["review_scope"] == "reply_to_user"
                  for item in payload["review_items"]]
        if review_enabled:
            assert [item["text"] for item in review] == [WRONG, CORRECT]
            facts, = review[0]["seat_claim_evidence"]
            assert facts["game_id"] == game.game_id and facts["remaining_seats"] == 3
            assert set(facts) == {"game_id", "status", "planned_start_at", "actual_started_at", "game_type",
                                  "remaining_seats", "seats_total", "reply_table_reference_verified"}
            assert facts["reply_table_reference_verified"] is True
            assert "same_table_membership_evidence" not in review[0]
        assert store.require_game(game.game_id).to_dict() == game.to_dict()
        assert not store.invite_drafts and not store.room_reservations

        group_input = UserMessage(f"group:{ROOM}:customer:guest", "guest", "测试问局客", SOURCE, message.message_id, AT,
            metadata={"source": "group", "room_id": ROOM, "group_topic_source": {
                "channel": f"im:{ROOM}", "room_id": ROOM, "external_user_id": "guest",
            }})
        trace_id = result["trace_id"]
        assert seat_facts_for_reply(store, group_input, [], trace_id=trace_id)
        assert not seat_facts_for_reply(store, group_input, [search], trace_id="other-trace")
        assert not seat_facts_for_reply(store, replace(group_input, text="另一桌呢？"), [search], trace_id=trace_id)
        other_room = replace(group_input, metadata={**group_input.metadata, "room_id": "another-room"})
        assert not seat_facts_for_reply(store, other_room, [search], trace_id=trace_id)
        # 即使查局回执仍是当轮成功、唯一且精确，指向别桌就不能用同群快照猜出事实。
        other_game = {**match, "game": {**match["game"], "game_id": "unrelated-game"}}
        store.append_tool_turn(group_input.conversation_id, json.dumps([
            {**search, "result": {**search["result"], "matches": [other_game]}},
        ]), trace_id)
        assert not seat_facts_for_reply(store, group_input, [search], trace_id=trace_id)
    finally:
        store._connection.close()
