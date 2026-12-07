"""核对新组桌的烟况缺项和明确不限都由真实写入、规划和审查如实呈现。"""

import pytest

from mahjong_agent_runtime import (
    AgentAction, AgentContextBuilder, InMemoryAgentStore, SQLiteAgentStore, ToolCall, ToolGateway, UserMessage,
)
from mahjong_agent_runtime.customer_visible_review import build_reply_self_review_payload
from mahjong_agent_runtime.domains.context_builders.builder import read_main_agent_system_contract


@pytest.fixture(params=["memory", "sqlite"])
def formation_store(request, tmp_path):
    """两种事实存储都须区分烟况待定与本人明确不限。"""
    store = InMemoryAgentStore() if request.param == "memory" else SQLiteAgentStore(tmp_path / "formation.sqlite3")
    yield store
    if request.param == "sqlite":
        store._connection.close()


@pytest.mark.parametrize(("smoke", "addition", "reply", "status"), [
    (None, "", "好，帮你凑。打无烟的吗？", "waiting_user"),
    ("any", "，这桌有烟没烟都行", "好，帮你凑。", "completed"),
])
def test_delegated_table_smoke_evidence_reaches_planning_and_review(formation_store, smoke, addition, reply, status):
    """正式工具仍能先记待组桌，审查读取同一规则、真实回执和本人原话。"""
    gateway = ToolGateway(formation_store)
    message = UserMessage(conversation_id="private-new-table", sender_id="guest", sender_name="顾客",
                          text="帮我凑桌人齐开的川麻，我一个人，1块" + addition, message_id="delegate")
    built = AgentContextBuilder(formation_store, gateway).build(message, trace_id="new-table")
    requirement = {"game_type": "sichuan_mahjong", "stake": "1", "start_time_kind": "asap_when_full"}
    if smoke is not None:
        requirement["smoke_preference"] = smoke
    result = gateway.execute(ToolCall(name="create_game", arguments={
        "requirement": requirement, "organizer_id": message.sender_id, "organizer_name": message.sender_name,
        "requesting_party": {"seat_count": 1, "contact_id": message.sender_id,
                             "contact_name": message.sender_name, "known_member_ids": [message.sender_id]},
    }), trace_id="new-table", conversation_id=message.conversation_id, sender_id=message.sender_id,
        sender_name=message.sender_name, source_message_id=message.message_id, step_index=1)
    assert result.called and result.allowed and result.error is None
    game = formation_store.games[result.result["game"]["game_id"]]
    assert game.remaining_seats() == 3 and game.requirement.get("smoke_preference") == smoke

    built.payload["turn_tool_evidence"] = [result.to_dict()]
    action = AgentAction(goal="办理本人请店家另组的新桌", objective_status=status, reasoning_summary="",
                         reply_to_user=reply)
    review = build_reply_self_review_payload(message=message, action=action, context_payload=built.payload,
        review_scope="reply_to_user", review_items=[{"item_id": "reply_to_user", "recipient_id": message.sender_id,
                                                    "text": reply}])
    system = read_main_agent_system_contract(built.messages[0])
    strategy = system["planning_contract"]["game_query_strategy_contract"]
    assert review["game_query_strategy_contract"] == strategy
    assert review["current_message"]["text"] == message.text
    assert review["turn_tool_evidence"][0]["result"]["game"]["requirement"].get("smoke_preference") == smoke
    assert any("本轮成功登记的原桌没有已知烟况" in rule and "semantic_fact_loss" in rule
               for rule in review["semantic_fidelity_contract"]["rules"]) is (smoke is None)
    assert review["action_boundary"]["turn_state_semantics"]["current_user_answer_requirement"] == (
        "required" if smoke is None else "absent"
    )


def test_smoke_intake_rule_preserves_delegation_and_channel_boundaries():
    """主模型和独立审查都接同一业务规则，例外覆盖已知条件、查询和自招。"""
    from mahjong_agent_runtime.domains.query_contract import game_query_strategy_contract

    progress = game_query_strategy_contract()["delegation_acceptance"]["progress_review"]
    scope = progress["smoke_clarification"]
    for clue in ("首次安排", "同一私聊", "可靠唯一画像", "同轮", "烟况待定", "waiting_user", "本人明确对此桌不限",
                 "同一问题已实际问出", "仅查现成桌", "群友自发招募", "个人抽烟习惯", "同桌协商"):
        assert clue in scope
    assert "smoke_clarification" in progress["opening_clarification"]
    store = InMemoryAgentStore()
    message = UserMessage(conversation_id="formation-policy", sender_id="customer", sender_name="顾客",
                          text="老板晚上帮我组一桌。", message_id="formation-policy-input")
    built = AgentContextBuilder(store, ToolGateway(store)).build(message, trace_id="formation-policy")
    policy = read_main_agent_system_contract(built.messages[0])["planning_contract"]["game_query_strategy_contract"]
    assert policy["delegation_acceptance"]["progress_review"]["smoke_clarification"] == scope
    action = AgentAction(goal="处理组桌请求", objective_status="waiting_user", reasoning_summary="", reply_to_user="几点开？")
    review = build_reply_self_review_payload(message=message, action=action, context_payload=built.payload,
        review_scope="reply_to_user", review_items=[{"item_id": "reply_to_user", "recipient_id": message.sender_id,
                                                    "text": action.reply_to_user}])
    assert review["game_query_strategy_contract"]["delegation_acceptance"]["progress_review"]["smoke_clarification"] == scope
    assert not any("本轮成功登记的原桌没有已知烟况" in rule for rule in review["semantic_fidelity_contract"]["rules"])
