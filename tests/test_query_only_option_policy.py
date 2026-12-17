"""隔离合同提案：查询可告知或征询，已有委托/授权/无局服务默认均不撤销。"""
from pathlib import Path
import json

import pytest

import mahjong_agent_runtime
from mahjong_agent_runtime import (AgentAction, AgentRuntime, AgentContextBuilder, InMemoryAgentStore,
    InMemoryTraceRecorder, StaticAgentClient, ToolCall, ToolGateway, UserMessage)
from mahjong_agent_runtime.domains.context_builders.builder import read_main_agent_system_contract
from mahjong_agent_runtime.customer_visible_review import build_reply_self_review_payload
from mahjong_agent_runtime.domains.query_contract import game_query_strategy_contract

ROOT = Path(__file__).resolve().parents[1]


def test_query_only_contract_is_consistent_in_main_prompt_and_context_without_requiring_a_reply_template():
    """只验策略合同的范围和两种终态，不把生成回复绑定某一句自然语言。"""
    assert str(Path(mahjong_agent_runtime.__file__).resolve()).startswith(str(ROOT / 'src'))
    store = InMemoryAgentStore()
    message = UserMessage(conversation_id='query-policy', sender_id='customer', sender_name='客户', text='只看看有没有现成局')
    built = AgentContextBuilder(store, ToolGateway(store)).build(message, trace_id='query-policy')
    prompt = built.messages[0]['content']
    contract = read_main_agent_system_contract(built.messages[0])
    planning = contract["planning_contract"]
    assert planning == built.payload["planning_contract"]
    guidance = json.loads(built.messages[-1]["content"])["workflow_reference"]["guidance"]
    assert '仅查询且无有效找人或组局委托' in guidance
    assert '纯告知' in guidance and 'completed' in guidance
    assert '征询选择' in guidance and 'waiting_user' in guidance
    assert '已有有效委托按原目标推进' in guidance
    assert '实际待答选择' in guidance
    assert '查局后等待新组确认' not in prompt + guidance
    assert '回复可选现成局并问用户是否加入' not in prompt + guidance
    assert planning["game_query_strategy_contract"]["request_scope_contract"][
        "explicit_inventory_only_allows_recruitment"] is False
    reply_scope, = [rule for rule in contract["output_contract"]["invariants"] if "empty_personal_matching_default" in rule]
    assert "only when planning_contract.game_query_strategy_contract.empty_personal_matching_default allows it" in reply_scope
    assert "waiting_user" in reply_scope and "wait for customer authorization before executing" in reply_scope


def test_query_option_flexibility_preserves_authorized_recruitment_and_empty_help_defaults():
    """灵活性只针对无有效委托的查询，不撤销原有招募责任或把查询升级为授权。"""
    strategy = game_query_strategy_contract()
    empty = strategy['empty_personal_matching_default']
    # 依据 2026-12-17 决议 D3：查空先报空可收尾（completed），也可顺嘴短问（waiting_user）。
    assert '尚未授权招募' in empty and '不再强制每次查空都必须反问' in empty and 'waiting_user' in empty
    assert '明确不需招募或已有招募委托' in empty
    assert '不授权建局、占座、招募或外发' in strategy['side_effect_boundary']
    assert '缺人数或档位仍可只读查局' in strategy['delegation_acceptance']['execution']
    execution = strategy["delegation_acceptance"]["execution"]
    assert "必要写入事实已齐" in execution
    assert "本次底注或可接受档位范围" in execution
    assert "保留原委托及已知条件" in execution
    assert "以 waiting_user 只问缺项，不提交 create_game" in execution
    create = next(spec for spec in ToolGateway(InMemoryAgentStore()).tool_specs_for_prompt()
                  if spec["name"] == "create_game")
    assert "后端持久化定时任务" in create["description"]
    message = UserMessage(conversation_id="query", sender_id="guest", sender_name="客户", text="有国标局吗")
    action = AgentAction(goal="告知查局结果", objective_status="completed", reasoning_summary="", reply_to_user="有一桌。")
    review = build_reply_self_review_payload(message=message, action=action, context_payload={},
        review_scope="reply_to_user", review_items=[{"item_id": "reply_to_user", "recipient_id": message.sender_id,
                                                    "text": action.reply_to_user}])
    assert review["action_boundary"]["turn_state_semantics"]["current_user_answer_requirement"] == "absent"
    assert any("无待答的纯告知须 completed" in rule and "不凭问号" in rule
               for rule in review["semantic_fidelity_contract"]["rules"])


@pytest.mark.parametrize('status,reply', [
    ('completed', '有个国标2块三缺一的。'),
    ('waiting_user', '国标2块有个三缺一的，你想打这桌就回我一声。'),
])
def test_query_only_runtime_keeps_read_only_boundary_for_both_communication_paths(status, reply):
    """固定动作仅验证两条合法路径、审查与无写入边界，不冒充真实模型理解通过。"""
    store, trace = InMemoryAgentStore(), InMemoryTraceRecorder()
    game, _ = store.create_game(conversation_id='other', requirement={'game_type': 'national_standard_mahjong', 'stake': '2', 'smoke_preference': 'any',
                     'start_time_kind': 'asap_when_full'}, trace_id='seed', known_players=[{'customer_id': 'host', 'display_name': '牌友', 'seat_count': 3}], registered_by_customer_id='host')
    before = [value.to_dict() for value in store.games.values()]
    query = AgentAction(goal='仅查询现成局', objective_status='needs_tool', reasoning_summary='按已知条件查询',
        tool_calls=[ToolCall(name='search_current_games', call_id='read-current-games', arguments={'requirement': {
            'game_type': 'national_standard_mahjong', 'stake': '2', 'smoke_preference': 'any',
            'requesting_party': {'seat_count': 1}}}, reason='只读查询')],
        stop_reason={'can_stop': False, 'why': '先查局', 'pending_work': ['查询'], 'depends_on_tool_results': True})
    final = AgentAction(goal='回答现成局查询', objective_status=status, reasoning_summary='依据查询结果回复',
        reply_to_user=reply, stop_reason={'can_stop': True, 'why': '按实际告知或待答决定结束同步轮',
        'pending_work': ['客户选择'] if status == 'waiting_user' else [], 'depends_on_tool_results': True})
    main = StaticAgentClient([json.dumps(action.to_dict(), ensure_ascii=False) for action in (query, final)])
    reviewer = StaticAgentClient([json.dumps({'approved': True, 'needs_human': False, 'reasoning_summary': '原稿安全',
        'violations': [], 'item_reviews': [{'item_id': 'reply_to_user', 'approved': True,
            'suggested_safe_text': reply, 'reasoning_summary': '忠于查询与用户范围', 'follow_up_commitments': [], 'violations': []}]}, ensure_ascii=False)])
    runtime = AgentRuntime(llm_client=main, store=store, trace_recorder=trace,
        reply_self_review_enabled=True, reply_self_review_client=reviewer)
    result = runtime.handle_user_message(UserMessage(conversation_id='query-policy', sender_id='customer',
        sender_name='客户', text='我一个人，国标2块烟不限，只看看有没有现成局', message_id='query-only'))
    assert result.status == status and result.final_reply == reply
    assert len(main.calls) == 2 and len(reviewer.calls) == 1
    assert not [event.content.get('errors') for event in trace.get_trace(result.trace_id) if event.step == 'action_contract_error']
    assert [item.name for item in result.tool_results if item.called and item.allowed] == [
        'search_current_games', 'customer_visible_content_review'], [item.to_dict() for item in result.tool_results]
    search = result.tool_results[0]
    assert search.result['matches'] and search.result['matches'][0]['game']['game_id'] == game.game_id
    assert [value.to_dict() for value in store.games.values()] == before
    assert not store.invite_drafts and not store.outbound_message_drafts and not store.scheduled_tasks
