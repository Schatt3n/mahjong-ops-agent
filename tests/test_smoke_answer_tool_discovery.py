"""验证规划器只有在本人已有真实烟况征询时才看到专用答复工具。"""

from datetime import datetime, timedelta

import pytest

from mahjong_agent_runtime import AgentContextBuilder, InMemoryAgentStore, SQLiteAgentStore, ToolGateway, UserMessage
from mahjong_agent_runtime.domains.context_builders.builder import read_main_agent_system_contract
from mahjong_agent_runtime.group_chat.models import ChannelIdentity, GameConversationLink, GroupRoomPolicy
from mahjong_agent_runtime.group_chat.smoke_confirmation import ANSWER_SMOKE, SMOKE_QUESTION
from mahjong_agent_runtime.models import MessageReference, ScheduledAgentTask, using_clock


@pytest.mark.parametrize("store_type", [InMemoryAgentStore, SQLiteAgentStore])
def test_own_formation_reply_does_not_offer_cross_customer_smoke_answer(tmp_path, store_type):
    """普通组局确认保留原桌修改工具，隐藏未发生的跨客户代问入口。"""
    store = store_type(tmp_path / "agent.sqlite3") if store_type is SQLiteAgentStore else store_type()
    try:
        message = UserMessage("private:host", "host", "顾客", "这桌烟不限，还是打原来的时间。")
        store.create_game(conversation_id=message.conversation_id, requirement={"game_type": "hangzhou_mahjong"}, trace_id="formation", known_players=[{"customer_id": message.sender_id, "display_name": message.sender_name}], registered_by_customer_id=message.sender_id)
        gateway = ToolGateway(store)
        built = AgentContextBuilder(store, gateway).build(message, trace_id="own-confirmation")
        tools = {spec["name"] for spec in read_main_agent_system_contract(built.messages[0])["available_tools"]}
        assert "pending_table_smoke_questions" not in built.payload
        assert ANSWER_SMOKE not in tools and ANSWER_SMOKE in gateway.tools
        assert "update_game_requirement" in tools
        assert not tools & {
            "record_table_condition_decision", "cancel_table_condition_negotiation",
            "record_board_candidate_decision", "cancel_waiting_demand",
            "cancel_follow_up", "clear_participation_deadline",
        }
    finally:
        if store_type is SQLiteAgentStore:
            store._connection.close()


@pytest.mark.parametrize("case", ["pending_delivery", "wrong_recipient", "before_delivery", "expired", "delivered"])
def test_smoke_answer_discovery_reuses_current_recipient_delivery(case):
    """已投递且仍有效的本人问题同时出现在动态上下文与正式工具合同。"""
    now = datetime.fromisoformat("2026-11-26T18:50:00+08:00")
    delivered_at = now - timedelta(minutes=2)
    responder_sent_at = delivered_at + timedelta(seconds=-1 if case == "before_delivery" else 1)
    store = InMemoryAgentStore()
    with using_clock(lambda: now):
        store.upsert_group_room_policy(GroupRoomPolicy("club"))
        for uid in ("host", "guest"):
            store.upsert_channel_identity(ChannelIdentity("wechaty", uid, uid, uid, f"private:{uid}",
                                                          can_private_message=True))
        game, _ = store.create_game(conversation_id="private:host", requirement={"game_type": "hangzhou_mahjong", "start_time_kind": "asap_when_full"}, trace_id="formation", known_players=[{"customer_id": "host", "display_name": "顾客"}], registered_by_customer_id="host")
        store.link_game_conversation(GameConversationLink("origin", game.game_id, "private:host", "club", "host", "origin"))
        task = ScheduledAgentTask("smoke-question", SMOKE_QUESTION, "game", game.game_id, "private:host", "host", "顾客",
            delivered_at, "smoke-question", payload={"request_id": "smoke-request", "room_id": "club",
                "requester_id": "guest", "requester_conversation_id": "private:guest", "contact_ids": ["host"],
                "expires_at": (now + timedelta(minutes=-1 if case == "expired" else 5)).isoformat()})
        store.scheduled_tasks[task.task_id] = task
        if case != "pending_delivery":
            store.register_message_reference(MessageReference(message_id=task.idempotency_key, created_at=delivered_at,
                conversation_id=task.conversation_id, business_ref_type=SMOKE_QUESTION, business_ref_id=game.game_id,
                text="这桌无烟吗？", recipient_id="someone-else" if case == "wrong_recipient" else "host",
                metadata={"delivery_id": "actual-smoke-question", "request_id": task.payload["request_id"]}))
        message = UserMessage("private:host", "host", "顾客", "打无烟的。", sent_at=responder_sent_at)
        built = AgentContextBuilder(store, ToolGateway(store)).build(message, trace_id="inbound")
    tools = {spec["name"] for spec in read_main_agent_system_contract(built.messages[0])["available_tools"]}
    pending = built.payload.get("pending_table_smoke_questions")
    if case == "delivered":
        assert [record["question_task_id"] for record in pending] == [task.task_id]
        assert ANSWER_SMOKE in tools
    else:
        assert pending is None
        assert ANSWER_SMOKE not in tools
