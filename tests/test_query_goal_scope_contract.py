"""公开查询与个人适配先判断目标再判断缺项，合同存在不代替真实模型回放。"""

from mahjong_agent_runtime import AgentContextBuilder, InMemoryAgentStore, ToolGateway, UserMessage
from mahjong_agent_runtime.domains.context_builders.builder import read_main_agent_system_contract
from mahjong_agent_runtime.domains.query_contract import game_query_strategy_contract


def system_planning_contract(source: str):
    """核对公开盘点范围和工具授权同实际通道所收到的规划合同一致。"""
    store = InMemoryAgentStore()
    message = UserMessage(conversation_id="inventory", sender_id="customer", sender_name="顾客",
                          text="现在都有哪些局？", message_id="inventory-input", metadata={"source": source})
    built = AgentContextBuilder(store, ToolGateway(store)).build(message, trace_id="inventory")
    return read_main_agent_system_contract(built.messages[0])["planning_contract"]


def test_public_query_scope_precedes_personal_matching_preconditions():
    """公开查询保留范围边界，个人需求不足时也按共享合同选择查询或澄清。"""
    planning = system_planning_contract("private")
    scope = planning["context_scope"]["requested_inventory_scope"]
    assert "game_query_strategy_contract" in scope
    strategy = planning["game_query_strategy_contract"]
    assert strategy["request_scope_contract"]["decision_order"][0] == "apply_explicit_limits"
    inventory = strategy["inventory_query_arguments"]
    assert "明确限制才写入requirement" in inventory
    assert "删除计划之外的附加条件" in inventory
    assert strategy == game_query_strategy_contract()
    assert strategy["strategy_owner"] == "main_agent"
    assert "未知值保持未知" in strategy["unknown_fact_boundary"]
    assert "不阻断公开库存查询" in strategy["unknown_fact_boundary"]
    assert "不能声称已经适配" in strategy["evidence_boundary"]


def test_group_source_neither_forces_query_nor_grants_personal_side_effects():
    """群消息仍区分公开查询、实际个人请求和非查询，不靠来源字段决定业务意图。"""
    planning = system_planning_contract("group")
    scope = planning["context_scope"]["requested_inventory_scope"]
    assert planning["game_query_strategy_contract"]["request_scope_contract"]["channel_changes_scope"] is False
    assert "消息来自群聊不自动要求查询" in scope
    assert "个人约局或加入仍需必要事实和授权" in scope
    assert "非查询不顺手检索" in scope
