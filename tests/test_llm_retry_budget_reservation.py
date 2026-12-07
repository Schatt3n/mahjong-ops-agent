"""#18 回归：一次慢读不能耗尽所有尝试，传输重试不产生额外业务副作用。"""

import json
import io
from datetime import timedelta
from urllib.error import HTTPError

import pytest

from mahjong_agent_runtime import (
    AgentAction, AgentRuntime, InMemoryAgentStore, InMemoryTraceRecorder,
    OpenAICompatibleAgentClient, SQLiteAgentStore, StaticAgentClient, TokenBudget, ToolCall, ToolGateway, UserMessage,
)
from mahjong_agent_runtime.llm import completion_diagnostics
from mahjong_agent_runtime.models import now, using_clock
from mahjong_agent_runtime.services import action_service
from tests.test_llm_diagnostics_trace import _Client as ReviewFixtureClient
from tests.test_llm_resilience import FakeClock, IncrementalResponse, config, encoded_response


def timed_out_body(clock, timeout, content='{"ignored_partial_action":true}'):
    response = IncrementalResponse(clock, [(0, encoded_response(content)[:-3]), (timeout, b'')])
    response.status = 200
    return response


def confirmed_opening_reviewer(planned, *, duration_hours=None):
    """为已明确开场的传输回归提供独立时间核验，主模型仍走受控 HTTP 响应。"""
    timestamp = planned.isoformat()
    return StaticAgentClient([json.dumps({
        "clock_role": "opening", "lookup_scope": "personal",
        "opening_window": {"start_at": timestamp, "end_at": timestamp},
        "accepted_stake_range": None, "known_cap_score": None,
        "agreed_duration_hours": duration_hours, "has_fixed_opening_authority": True,
        "current_ref": 1, "supporting_customer_refs": [1],
    })])


@pytest.mark.parametrize('attempt_cap', [None, 60, 45, 10])
def test_attempt_upper_bound_leaves_time_for_read_timeout_recovery(attempt_cap):
    clock = FakeClock()
    requests, responses = [], []

    def urlopen(request, *, timeout):
        requests.append((timeout, request.data))
        response = timed_out_body(clock, timeout) if len(requests) == 1 else IncrementalResponse(
            clock, [(.01, encoded_response('{"recovered":true}'))])
        responses.append(response)
        return response

    client = OpenAICompatibleAgentClient(config=config(attempt_timeout_seconds=attempt_cap, retry_attempts=3),
        urlopen=urlopen, monotonic_fn=clock, sleep_fn=clock.advance)
    value = client.complete([{'role':'user','content':'bounded-request'}], trace_id='read-timeout-recovery', timeout_seconds=45)
    assert value == '{"recovered":true}'
    assert len(requests) == 2
    assert 0 < requests[0][0] < 45
    if attempt_cap is not None:
        assert requests[0][0] <= attempt_cap
    if attempt_cap == 10:
        assert requests[0][0] == 10, '较短的显式cap仍是有效上限，不能被自动预算放大'
    assert 0 < requests[1][0] <= 45 - requests[0][0]
    assert requests[0][1] == requests[1][1], '重试不能换提示词、模型或悄悄改授权'
    assert clock.elapsed <= 45 and all(response.closed for response in responses)
    attempts = completion_diagnostics(value)['attempts']
    assert attempts[0]['http_status'] == 200 and attempts[0]['body_complete'] is False
    assert attempts[0]['error_type'] == 'TimeoutError'
    assert attempts[1]['body_complete'] is True
    assert client.concurrency_metrics()['http_recoveries'] == 1


@pytest.mark.parametrize('attempt_cap', [None, 60, 10])
def test_repeated_timeouts_obey_attempt_and_absolute_deadline_limits(attempt_cap):
    clock = FakeClock()
    timeouts, responses, starts = [], [], []

    def urlopen(request, *, timeout):
        starts.append(clock.elapsed)
        timeouts.append(timeout)
        response = timed_out_body(clock, timeout)
        responses.append(response)
        return response

    client = OpenAICompatibleAgentClient(config=config(attempt_timeout_seconds=attempt_cap, retry_attempts=3,
        retry_base_delay_seconds=.5, retry_max_delay_seconds=.5), urlopen=urlopen,
        monotonic_fn=clock, sleep_fn=clock.advance, random_fn=lambda:0)
    with pytest.raises(RuntimeError, match='TimeoutError') as failure:
        client.complete([], trace_id='all-read-timeouts', timeout_seconds=45)
    assert 2 <= len(timeouts) <= 3, '已配置重试次数必须有实际剩余预算，而不只是名义上允许'
    assert all(0 < timeout <= 45-start for timeout,start in zip(timeouts, starts))
    assert clock.elapsed <= 45
    assert all(response.closed for response in responses)
    assert len(completion_diagnostics(failure.value)['attempts']) == len(timeouts)
    metrics = client.concurrency_metrics()
    assert metrics['http_attempts'] == metrics['http_timeouts'] == len(timeouts)
    assert metrics['active_provider_requests'] == metrics['waiting_provider_requests'] == 0


@pytest.mark.parametrize('attempt_cap', [None, 60])
def test_single_attempt_may_use_whole_budget_without_hidden_retry(attempt_cap):
    clock = FakeClock()
    requested = []
    def urlopen(request, *, timeout):
        requested.append(timeout)
        return IncrementalResponse(clock, [(44, encoded_response())])
    client = OpenAICompatibleAgentClient(config=config(retry_attempts=1, attempt_timeout_seconds=attempt_cap),
        urlopen=urlopen, monotonic_fn=clock)
    assert client.complete([], trace_id='single-attempt', timeout_seconds=45) == '{"ok":true}'
    assert requested == [45] and clock.elapsed == 44


@pytest.mark.parametrize('kind', ['memory', 'sqlite'])
@pytest.mark.parametrize('attempt_cap', [None, 10, 60])
def test_partial_model_write_response_never_executes_and_recovery_writes_once(kind, attempt_cap, tmp_path):
    store = InMemoryAgentStore() if kind == 'memory' else SQLiteAgentStore(tmp_path/'retry-effects.sqlite3')
    clock = FakeClock()
    planned = (now() + timedelta(days=1)).replace(hour=19, minute=30, second=0, microsecond=0)
    create = AgentAction(goal='登记本人的已授权新局', objective_status='needs_tool', reasoning_summary='条件明确后登记',
        tool_calls=[ToolCall(name='create_game', call_id='create-once', arguments={
            'organizer_id':'owner', 'organizer_name':'本人',
            'requirement':{'game_type':'hangzhou_mahjong','stake':'0.5','smoke_preference':'no_smoking',
                           'start_time_kind':'scheduled','start_time':'19:30','planned_start_at':planned.isoformat()},
            'requesting_party':{'contact_id':'owner','contact_name':'本人','seat_count':1}}, reason='登记本人需求')],
        stop_reason={'can_stop':False,'why':'等登记结果','pending_work':['登记'],'depends_on_tool_results':True})
    final = AgentAction(goal='登记本人的已授权新局', objective_status='completed', reasoning_summary='真实工具已登记',
        reply_to_user='登记好了。', stop_reason={'can_stop':True,'why':'登记完成','pending_work':[], 'depends_on_tool_results':True})
    calls, responses = [], []
    def urlopen(request, *, timeout):
        calls.append(request.data)
        body = json.dumps((create if len(calls) <= 2 else final).to_dict(), ensure_ascii=False)
        response = timed_out_body(clock, timeout, body) if len(calls) == 1 else IncrementalResponse(
            clock, [(0, encoded_response(body))])
        responses.append(response)
        return response
    client = OpenAICompatibleAgentClient(config=config(attempt_timeout_seconds=attempt_cap, retry_attempts=3),
        urlopen=urlopen, monotonic_fn=clock, sleep_fn=clock.advance)
    trace = InMemoryTraceRecorder()
    authorization_requests = []

    def authorize(request, *, timeout):
        authorization_requests.append(request.data)
        body = '{"scope":"create","customer_ref":1,"shop_offer_ref":null}'
        return IncrementalResponse(clock, [(0, encoded_response(body))])

    reviewer = OpenAICompatibleAgentClient(config=config(), urlopen=authorize, monotonic_fn=clock)
    runtime = AgentRuntime(llm_client=client, store=store, tool_gateway=ToolGateway(store), trace_recorder=trace,
        creation_authorization_client=reviewer, table_availability_client=confirmed_opening_reviewer(planned),
        llm_timeout_seconds=45, token_budget=TokenBudget(max_tokens_per_call=64000,max_calls_per_turn=4),
        reply_self_review_enabled=False, customer_visible_text_generation_enabled=False)
    try:
        result = runtime.handle_user_message(UserMessage(conversation_id='own-chat',sender_id='owner',sender_name='本人',
            message_id='create-source',text='帮我登记明晚七点半杭麻0.5无烟的新局，我一个人'), trace_id='partial-write')
        assert result.status == 'completed'
        executed = [tool for tool in result.tool_results if tool.name == 'create_game' and tool.called and tool.allowed]
        assert len(executed) == len(store.games) == 1
        assert len([item for item in store.transitions if item.entity_type == 'game' and item.from_status is None]) == 1
        assert calls[0] == calls[1] and len(calls) == 3
        assert len(authorization_requests) == 1
        assert client.concurrency_metrics()['http_timeouts'] == client.concurrency_metrics()['http_recoveries'] == 1
        assert all(response.closed for response in responses)
        assert len([event for event in trace.get_trace('partial-write') if event.step == 'tool_called']) == 1
    finally:
        if kind == 'sqlite':
            store._connection.close()


@pytest.mark.parametrize("kind", ["memory", "sqlite"])
@pytest.mark.parametrize("outcome", [
    "slow_headers", "recovered", "all_timeout", "retryable_http_error", "unauthorized", "no_budget", "superseded",
])
def test_post_create_timeout_retries_the_model_step_without_replaying_writes(kind, outcome, tmp_path, monkeypatch):
    """复现四小时局建成、查人结果已回灌而模型慢读，验证每条恢复和失败路径。"""
    store = InMemoryAgentStore() if kind == "memory" else SQLiteAgentStore(tmp_path / "post-create-timeout.db")
    clock = FakeClock()
    monkeypatch.setattr(action_service.time, "monotonic", clock)
    trace = InMemoryTraceRecorder()
    planned = (now() + timedelta(days=1)).replace(hour=19, minute=0, second=0, microsecond=0)
    create = AgentAction(goal="为顾客登记四小时局", objective_status="needs_tool", reasoning_summary="明确委托开桌",
        tool_calls=[ToolCall(name="create_game", call_id="create-once", arguments={"organizer_id": "owner",
            "organizer_name": "顾客", "requirement": {"game_type": "hangzhou_mahjong", "stake": "1",
                "smoke_preference": "no_smoking", "start_time_kind": "scheduled", "start_time": "19:00",
                "planned_start_at": planned.isoformat(), "duration_hours": 4},
            "requesting_party": {"contact_id": "owner", "contact_name": "顾客", "seat_count": 1}}, reason="本人明确委托")],
        stop_reason={"can_stop": False, "why": "等待建局结果", "pending_work": ["建桌"],
            "depends_on_tool_results": True})
    final = AgentAction(goal="为顾客登记四小时局", objective_status="completed", reasoning_summary="确有一次建局，无合适人选",
        reply_to_user="七点那桌已登记，目前还缺三位。", stop_reason={"can_stop": True, "why": "已登记，暂无人选",
            "pending_work": [], "depends_on_tool_results": True})
    requests = []

    def urlopen(request, *, timeout):
        requests.append((clock.elapsed, timeout, request.data))
        index = len(requests)
        if index == 1:
            action = create
        elif index == 2:
            game_id, = store.games
            action = AgentAction(goal="继续查找本桌候选人", objective_status="needs_tool", reasoning_summary="按权威局编号查询",
                tool_calls=[ToolCall(name="search_customers", call_id="find-candidates", arguments={"game_id": game_id},
                    reason="查询符合四小时局条件的人")], stop_reason={"can_stop": False, "why": "等待查人结果",
                    "pending_work": ["查人"], "depends_on_tool_results": True})
        elif outcome == "unauthorized":
            raise HTTPError("https://example.invalid", 401, "unauthorized", {}, io.BytesIO(b"{}"))
        elif index == 3 and outcome == "retryable_http_error":
            raise HTTPError("https://example.invalid", 503, "service unavailable", {}, io.BytesIO(b"{}"))
        elif outcome == "all_timeout" or (index == 3 and outcome in {"recovered", "no_budget", "superseded"}):
            if outcome == "superseded":
                runtime.receive_user_message(UserMessage(conversation_id="owner-private", sender_id="owner",
                    sender_name="顾客", message_id="new-input", text="先等一下，时间我再看下。"))
            clock.advance(timeout)
            raise TimeoutError("The read operation timed out")
        else:
            if outcome == "slow_headers":
                # 同一请求需要约 35 秒才收到头。原先嵌套分时每次只给约 15 秒。
                clock.advance(min(35, timeout))
                if timeout <= 35:
                    raise TimeoutError("The read operation timed out")
            action = final
        return IncrementalResponse(clock, [(0, encoded_response(json.dumps(action.to_dict(), ensure_ascii=False)))])

    authorization = OpenAICompatibleAgentClient(config=config(), monotonic_fn=clock,
        urlopen=lambda request, timeout: IncrementalResponse(clock, [(0, encoded_response(
            '{"scope":"create","customer_ref":1,"shop_offer_ref":null}'))]))
    client = OpenAICompatibleAgentClient(config=config(retry_attempts=2), urlopen=urlopen,
        monotonic_fn=clock, sleep_fn=clock.advance, random_fn=lambda: 0)
    review = ReviewFixtureClient("review")
    runtime = AgentRuntime(llm_client=client, store=store, trace_recorder=trace, creation_authorization_client=authorization,
        table_availability_client=confirmed_opening_reviewer(planned, duration_hours=4),
        llm_timeout_seconds=45, token_budget=TokenBudget(max_calls_per_turn=3 if outcome == "no_budget" else 5),
        reply_self_review_enabled=True, reply_self_review_client=review)
    message = UserMessage(conversation_id="owner-private", sender_id="owner", sender_name="顾客", message_id="lifecycle-create",
        text="麻烦帮我组一桌吧 我算一个 七点开场 底注一块 打四小时 杭州麻将 无烟的",
        sent_at=planned - timedelta(minutes=35))
    try:
        with using_clock(lambda: message.sent_at):
            result = runtime.handle_user_message(message, trace_id="post-create-timeout")
        events = trace.get_trace(result.trace_id)
        reissues = [event for event in events if event.step == "llm_transport_timeout_before_recovery"]
        assert len(store.games) == 1
        assert [(tool.name, tool.called, tool.allowed, tool.error) for tool in result.tool_results
                if tool.name in {"create_game", "search_customers"}] == [("create_game", True, True, None), ("search_customers", True, True, None)]
        assert len([item for item in store.transitions if item.entity_type == "game" and item.from_status is None]) == 1
        assert len(requests) == {
            "slow_headers": 3, "recovered": 4, "all_timeout": 4, "retryable_http_error": 4,
            "unauthorized": 3, "no_budget": 3, "superseded": 3,
        }[outcome]
        assert requests[2][1] == (45 if outcome == "no_budget" else 36)
        assert clock.elapsed <= 45
        assert all(raw == requests[2][2] for _, _, raw in requests[2:]), "恢复只重新请求原步骤的真实模型"
        assert bool(reissues) == (outcome in {"recovered", "all_timeout"})
        if reissues:
            assert [entry["error_type"] for entry in reissues[0].content["completion_diagnostics"]["attempts"]] == ["TimeoutError"]
            assert requests[3][1] == 9
        received_reply = outcome in {"slow_headers", "recovered", "retryable_http_error"}
        expected_status = "completed" if received_reply else (
            "superseded" if outcome == "superseded" else "needs_human"
        )
        assert result.status == expected_status
        assert len(review.calls) == int(received_reply)
        if received_reply:
            assert result.final_reply == final.reply_to_user
        if outcome == "superseded":
            assert not result.final_reply
        with using_clock(lambda: message.sent_at):
            assert runtime.handle_user_message(message).to_dict() == result.to_dict()
        assert len(store.games) == 1
    finally:
        if kind == "sqlite":
            store._connection.close()


@pytest.mark.parametrize("kind", ["memory", "sqlite"])
@pytest.mark.parametrize("outcome", ["slow_headers", "recovered", "attempt_cap", "denied"])
def test_post_read_uses_contiguous_window_without_repeating_query(kind, outcome, tmp_path, monkeypatch):
    """已执行的只读查询也给后续规划留连续时间，失败的工具不触发这项预算分配。"""
    store = InMemoryAgentStore() if kind == "memory" else SQLiteAgentStore(tmp_path / "post-read-timeout.db")
    clock = FakeClock()
    monkeypatch.setattr(action_service.time, "monotonic", clock)
    trace = InMemoryTraceRecorder()
    lookup = AgentAction(goal="查询杭麻局", objective_status="needs_tool", reasoning_summary="先查现成桌",
        tool_calls=[ToolCall(name="search_current_games", call_id="lookup-table",
                            arguments={"requirement": {"game_type": "hangzhou_mahjong"}}, reason="查询杭麻桌")],
        stop_reason={"can_stop": False, "why": "等查局结果", "pending_work": ["查局"], "depends_on_tool_results": True})
    final = AgentAction(goal="回复现成桌查局结果", objective_status="completed", reasoning_summary="已经查询",
        reply_to_user="目前没查到杭麻桌。", stop_reason={"can_stop": True, "why": "已回复", "pending_work": [],
                                                    "depends_on_tool_results": True})
    if outcome == "denied":
        final.reasoning_summary = "查询未执行，尚未取得桌况"
        final.reply_to_user = "这会儿还没查到结果。"
    requests = []

    def urlopen(request, *, timeout):
        requests.append((timeout, request.data))
        index = len(requests)
        if index == 2 and outcome == "recovered":
            clock.advance(timeout)
            raise TimeoutError("The read operation timed out")
        if index == 2 and outcome in {"slow_headers", "denied"}:
            clock.advance(min(35, timeout))
            if outcome == "denied":
                raise TimeoutError("The read operation timed out")
            assert timeout > 35
        action = lookup if index == 1 else final
        return IncrementalResponse(clock, [(0, encoded_response(json.dumps(action.to_dict(), ensure_ascii=False)))])

    gateway = ToolGateway(store)
    if outcome == "denied":
        gateway.allowed_execution_modes.remove("read_only")
    client = OpenAICompatibleAgentClient(
        config=config(retry_attempts=2, attempt_timeout_seconds=10 if outcome == "attempt_cap" else None),
        urlopen=urlopen, monotonic_fn=clock, sleep_fn=clock.advance, random_fn=lambda: 0,
    )
    review = ReviewFixtureClient("review")
    runtime = AgentRuntime(llm_client=client, store=store, trace_recorder=trace, tool_gateway=gateway,
        llm_timeout_seconds=45, token_budget=TokenBudget(max_calls_per_turn=4),
        reply_self_review_enabled=True, reply_self_review_client=review)
    try:
        result = runtime.handle_user_message(UserMessage(conversation_id="lookup-chat", sender_id="guest",
            sender_name="顾客", message_id="lookup-source", text="有杭麻桌吗？"), trace_id="post-read-timeout")
        lookup_result, = [tool for tool in result.tool_results if tool.name == "search_current_games"]
        assert lookup_result.called is (outcome != "denied")
        assert lookup_result.allowed is (outcome != "denied")
        assert not store.games and not store.invite_drafts
        assert requests[1][0] == {"slow_headers": 36, "recovered": 36, "attempt_cap": 10, "denied": 22.5}[outcome]
        recovery = [event.content["recovery"] for event in trace.get_trace("post-read-timeout")
                    if event.step == "llm_request_started" and "recovery" in event.content]
        assert recovery == (["after_read_result"] if outcome == "recovered" else [])
        if outcome == "recovered":
            assert requests[2] == (9, requests[1][1])
        assert result.status == "completed"
        assert result.final_reply == final.reply_to_user
        assert len(review.calls) == 1
        assert clock.elapsed <= 45
    finally:
        if kind == "sqlite":
            store._connection.close()
