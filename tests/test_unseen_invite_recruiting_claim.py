"""未送达邀约不能提供另一张桌的席位或证明当前组局已经登记。"""

from datetime import datetime, timedelta
import json

import pytest

from mahjong_agent_runtime import AgentRuntime, InMemoryTraceRecorder, SQLiteAgentStore, StaticAgentClient
from mahjong_agent_runtime.customer_visible_contract import customer_visible_current_recruiting_declaration
from mahjong_agent_runtime.domains.context_builders.game_context import build_game_context
from mahjong_agent_runtime.models import using_clock
from tests.simulation.venue_channel import AGENT_ID, MessageEnvelope, SandboxChannel
from tests.simulation.venue_fixture import _reply
from tests.simulation.venue_minimal_invites import deliver_invites

AT = datetime.fromisoformat("2026-11-25T19:35:00+08:00")
ASSERTED = "这桌目前一位，还差三位，一块的照旧。人齐了开，具体几点还没定。"
CLARIFICATION = "这桌还没登记。你想打哪种麻将？"
RULE = "customer_visible_contract:table_recruitment.no_registered_table"


@pytest.mark.parametrize("delivered", [False, True])
def test_unseen_draft_cannot_supply_private_table_facts(tmp_path, delivered):
    """待审批草稿不可投影给收件人，实际送达邀约仍保有正常相关性。"""
    store = SQLiteAgentStore(tmp_path / "agent.sqlite3")
    runtime = AgentRuntime(llm_client=StaticAgentClient([]), store=store)
    channel = SandboxChannel(runtime, room_id="invite-control", identities={"owner": "原桌顾客", "guest": "当前顾客"},
                             archive_path=tmp_path / "chat.sqlite3")
    private = channel.private_conversation_id("guest")
    with using_clock(lambda: AT - timedelta(minutes=10)):
        game, _ = store.create_game(conversation_id=channel.private_conversation_id("owner"), requirement={"game_type": "sichuan_mahjong", "stake": 1, "start_time_kind": "asap_when_full"}, trace_id="other-customer-game", known_players=[{"customer_id": "owner", "display_name": "原桌顾客"}], registered_by_customer_id="owner")
        drafts, _ = store.create_invite_drafts(game_id=game.game_id, trace_id="other-customer-invite", invitations=[{
            "customer_id": "guest", "display_name": "当前顾客", "message_text": "一块川麻来吗？",
            "metadata": {"content_review_approved": True},
        }])
        if delivered:
            receipts = deliver_invites(runtime=runtime, channel=channel, game=game, candidate_ids=("guest",),
                                       at=AT - timedelta(minutes=3), checkpoint=lambda _: None)
            assert receipts["guest"]["conversation_id"] == private
    with using_clock(lambda: AT):
        view = build_game_context(store, conversation_id=private, sender_id="guest", allow_private_public_roster=True)
    assert store.invite_drafts[drafts[0].draft_id].status.value == ("sent" if delivered else "pending_approval")
    assert [table.game_id for table in view.games] == ([game.game_id] if delivered else [])
    assert [item["game_id"] for item in view.visible_summaries] == ([game.game_id] if delivered else [])
    assert bool(view.current_sender_invites) == delivered
    assert not view.sender_memberships
    assert [row["text"] for row in channel.events_for("guest")] == (["一块川麻来吗？"] if delivered else [])


def test_actual_approved_wrong_claim_is_still_blocked_before_delivery(tmp_path):
    """独立审查误放行时，发前检查纠正只有待发邀约而没有原桌的情况。"""
    trace = InMemoryTraceRecorder()
    model = StaticAgentClient([_reply(s, status="waiting_user") for s in (ASSERTED, CLARIFICATION)])
    review = StaticAgentClient([json.dumps({
        "approved": True, "needs_human": False, "violations": [], "reasoning_summary": "同意",
        "item_reviews": [{"item_id": "reply_to_user", "approved": True, "violations": [],
                          "reasoning_summary": "同意", "suggested_safe_text": s, "follow_up_commitments": []}],
    }, ensure_ascii=False) for s in (ASSERTED, CLARIFICATION)])
    store = SQLiteAgentStore(tmp_path / "agent.sqlite3")
    runtime = AgentRuntime(llm_client=model, store=store, trace_recorder=trace, reply_self_review_enabled=True,
                           reply_self_review_client=review)
    channel = SandboxChannel(runtime, room_id="group", identities={"owner": "其他顾客", "guest": "来问进度的顾客"},
                             archive_path=tmp_path / "channel.sqlite3")
    with using_clock(lambda: AT):
        other, _ = store.create_game(conversation_id=channel.private_conversation_id("owner"), requirement={"game_type": "sichuan_mahjong", "stake": 1,
            "start_time_kind": "asap_when_full"}, trace_id="fixture-other-game", known_players=[{"customer_id": "owner", "display_name": "其他顾客"}], registered_by_customer_id="owner")
        store.create_invite_drafts(game_id=other.game_id, trace_id="fixture-awaiting-invite", invitations=[{
            "customer_id": "guest", "display_name": "来问进度的顾客", "message_text": "川麻一块来吗？",
        }])
        result = channel.send(MessageEnvelope("guest-source", "guest", "刚才说帮我凑的那桌有几个人？",
            AT, "private", AGENT_ID))
    review_steps = [event.content for event in trace.get_trace(result["trace_id"])
                    if event.step == "customer_visible_content_review_result"]
    assert len(review_steps) == 2 and all(item["approved"] for item in review_steps)
    history = trace.get_trace(result["trace_id"])
    denials = [event.content["result"] for event in history if event.step == "tool_result"
               and RULE in (event.content.get("result") or {}).get("violations", [])]
    rejection, = denials
    assert rejection["registered_table_in_private_scope"] is False
    actual, = result["archive_outputs"]
    assert actual["text"] == CLARIFICATION and actual["source_message_id"] == "guest-source"
    assert [row["text"] for row in channel.events_for("guest") if row["direction"] == "outbound"] == [CLARIFICATION]
    assert list(store.games) == [other.game_id]


@pytest.mark.parametrize(("text", "declaration"), [
    (ASSERTED, True),
    ("本桌现在两席。你想来吗？", True),
    ("现在还是你一个，还差三个人。", True),
    ("七点半那桌现在还是你一位，还缺三位。", True),
    ("七点半那桌现在还是你一位，还缺三位吗？", False),
    ("这桌现在还是你一位，还缺三位，对吗？", False),
    ("「这桌现在还是你一位，还缺三位」是这个意思吗？", False),
    ("如果这桌现在只有你一个，还缺三位，我再问问。", False),
    ("另外那桌现在只有你一个，还缺三位。", False),
    ("这桌目前一位吗？", False),
    ("这桌目前一位，还差三位？", False),
    ("这桌目前一位，如果你来就两位。", False),
    ("他说「这桌目前一位」。", False),
    ("另外那桌目前一位。", False),
    ("这桌目前一块。", False),
])
def test_current_table_explicit_count_grammar_has_a_narrow_assertion_boundary(text, declaration):
    """只阻断明确陈述当前所指桌已有席位的语法。"""
    assert customer_visible_current_recruiting_declaration(text) is declaration
