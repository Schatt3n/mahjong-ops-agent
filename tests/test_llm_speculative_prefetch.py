"""验证 SSE 流式投机预热：独立话术审查与外部只读工具流中并发抢跑、精确命中复用、隐私拦截及失败零副作用。"""

from __future__ import annotations

from email.message import Message
import json
import threading
from typing import Any

import pytest

from mahjong_agent_runtime import (
    AgentLLMConfig,
    AgentRuntime,
    CustomerProfile,
    InMemoryAgentStore,
    InMemoryTraceRecorder,
    OpenAICompatibleAgentClient,
    SQLiteAgentStore,
    TokenBudget,
    UserMessage,
)
from mahjong_agent_runtime.domains import external_info
from mahjong_agent_runtime.domains.tools import external_tools
from mahjong_agent_runtime.speculative_prefetch import IncrementalActionScanner


def make_config(**overrides: Any) -> AgentLLMConfig:
    """构造隔离的流式客户端测试配置。"""
    values: dict[str, Any] = {
        "api_key": "unit-speculative-key",
        "model": "deepseek-flash",
        "provider": "deepseek",
        "base_url": "https://example.invalid/v1",
        "retry_attempts": 1,
        "max_concurrency": 3,
    }
    values.update(overrides)
    return AgentLLMConfig(**values)


def sse_chunk(content_delta: str, *, finish_reason: str | None = None) -> bytes:
    """构造单帧 Chat Completions SSE content 增量。"""
    payload = {
        "id": "cmpl-spec-01",
        "model": "deepseek-flash",
        "choices": [{
            "index": 0,
            "delta": {"content": content_delta},
            "finish_reason": finish_reason,
        }],
    }
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")


class GatedSSEResponse:
    """按步骤产出 SSE 字节帧，支持在流中途等待后台投机任务启动事件以确定性证明并发重叠。"""

    def __init__(self, steps: list[bytes | Any]) -> None:
        self._steps = iter(steps)
        self.status = 200
        self.headers = Message()
        self.headers["Content-Type"] = "text/event-stream; charset=utf-8"

    def __enter__(self) -> "GatedSSEResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read1(self, _size: int = -1) -> bytes:
        item = next(self._steps, b"")
        if callable(item):
            return item()
        return item


def test_incremental_action_scanner_handles_nested_braces_escaped_quotes_and_retry_reset() -> None:
    """增量扫描器依靠 JSONDecoder.raw_decode 精确提取已闭合字段与单个工具，不被引号内花括号干扰。"""
    scanner = IncrementalActionScanner()
    part1 = '{"goal":"解答{\\"嵌套\\"}问题","objective_status":"needs_tool","objective_state":{"known_facts":{"city":"杭州"}},'
    fields, tools = scanner.scan(part1)
    assert fields["goal"] == '解答{"嵌套"}问题'
    assert fields["objective_status"] == "needs_tool"
    assert fields["objective_state"] == {"known_facts": {"city": "杭州"}}
    assert tools == []

    # tool_calls 数组尚未闭合 ]，但第 1 个工具已闭合 }，第 2 个工具只有半截。
    part2 = (
        part1
        + '"tool_calls":[{"call_id":"c1","depends_on":[],"name":"lookup_local_weather","arguments":{"city":"杭州"},"reason":"查天气"},'
        + '{"call_id":"c2","name":"search_public_web","arguments":{"query":"四川血战'
    )
    fields2, tools2 = scanner.scan(part2)
    assert "tool_calls" not in fields2
    assert len(tools2) == 1
    assert tools2[0]["name"] == "lookup_local_weather"
    assert tools2[0]["arguments"] == {"city": "杭州"}

    # 模拟底层 HTTP 传输断流重发新流，前缀回退时自动重置旧状态。
    retry_prefix = '{"goal":"重试后的新目标",'
    fields_retry, tools_retry = scanner.scan(retry_prefix)
    assert fields_retry == {"goal": "重试后的新目标"}
    assert tools_retry == []


@pytest.mark.parametrize("store_kind", ["memory", "sqlite"])
def test_speculative_reply_review_starts_mid_stream_and_reuses_single_http_call(
    store_kind: str,
    tmp_path: Any,
) -> None:
    """主模型刚流式吐完 reply_to_user（尾部 stop_reason 尚未发出）时即并发启动独立审查，且整轮只发 1 次审查请求、Trace 顺序零漂移。"""
    store = InMemoryAgentStore() if store_kind == "memory" else SQLiteAgentStore(tmp_path / "spec-review.db")
    trace = InMemoryTraceRecorder()
    review_started_mid_stream = threading.Event()
    review_http_calls: list[dict[str, Any]] = []

    reply_text = "想打什么玩法、多大底注？我帮你看看。"
    head_json = (
        '{"goal":"询问顾客玩法与底注",'
        '"objective_status":"waiting_user",'
        '"reasoning_summary":"顾客只问有没有人，先确认偏好",'
        '"objective_state":{"known_facts":{},"missing_facts":["game_type","stake"]},'
        '"objective_plan":[{"step_id":"s1","title":"询问偏好","status":"in_progress"}],'
        '"plan_revision_reason":"首轮询问",'
        f'"reply_to_user":{json.dumps(reply_text, ensure_ascii=False)},'
    )
    tail_json = (
        '"needs_human":false,'
        '"stop_reason":{"can_stop":true,"why":"等待顾客告知玩法和底注","pending_work":[],"depends_on_tool_results":false},'
        '"tool_calls":[]}'
    )

    def wait_for_speculative_review_then_emit_tail() -> bytes:
        # 硬同步证明：主模型还没吐出 tail_json 和 [DONE]，后台独立话术审查请求必须已经真实抵达网络层！
        assert review_started_mid_stream.wait(timeout=2.5), "独立话术审查未在主模型 SSE 流中途提前并发启动"
        return sse_chunk(tail_json, finish_reason="stop") + b"data: [DONE]\n\n"

    def main_urlopen(_req: Any, *, timeout: float) -> GatedSSEResponse:
        return GatedSSEResponse([
            sse_chunk(head_json),
            wait_for_speculative_review_then_emit_tail,
        ])

    def review_urlopen(req: Any, *, timeout: float) -> GatedSSEResponse:
        payload = json.loads(req.data.decode("utf-8"))
        review_http_calls.append(payload)
        review_started_mid_stream.set()
        verdict = json.dumps({
            "approved": True,
            "needs_human": False,
            "violations": [],
            "reasoning_summary": "正常追问缺项",
            "item_reviews": [{
                "item_id": "reply_to_user",
                "approved": True,
                "violations": [],
                "follow_up_commitments": [],
                "reasoning_summary": "正常追问缺项",
                "suggested_safe_text": reply_text,
            }],
        }, ensure_ascii=False)
        return GatedSSEResponse([sse_chunk(verdict, finish_reason="stop"), b"data: [DONE]\n\n"])

    main_client = OpenAICompatibleAgentClient(config=make_config(model="main-planner"), urlopen=main_urlopen)
    review_client = OpenAICompatibleAgentClient(config=make_config(model="independent-reviewer"), urlopen=review_urlopen)
    runtime = AgentRuntime(
        llm_client=main_client,
        store=store,
        trace_recorder=trace,
        reply_self_review_enabled=True,
        reply_self_review_client=review_client,
        token_budget=TokenBudget(max_tokens_per_call=64000, max_calls_per_turn=4),
    )

    try:
        result = runtime.handle_user_message(
            UserMessage(conversation_id="dm:spec-1", sender_id="u_spec", sender_name="阿杰", message_id="m1", text="现在有人打牌吗"),
            trace_id="trace-spec-review",
        )
        assert result.status == "waiting_user"
        assert result.final_reply == reply_text
        # 关键断言：正式阶段精确命中投机预审 Future，整轮总共只发生 1 次审查 HTTP 调用！
        assert len(review_http_calls) == 1

        # 验证权威 Trace 事件先后顺序与非投机模式 100% 一致，不破坏任何门禁校验器。
        steps = [event.step for event in trace.get_trace("trace-spec-review")]
        llm_resp_idx = steps.index("llm_response")
        plan_idx = steps.index("action_proposed")
        rev_prompt_idx = steps.index("customer_visible_content_review_prompt")
        rev_budget_idx = steps.index("customer_visible_content_review_budget_checked")
        rev_resp_idx = steps.index("customer_visible_content_review_response")
        final_idx = steps.index("final_output")
        assert llm_resp_idx < plan_idx < rev_prompt_idx < rev_budget_idx < rev_resp_idx < final_idx
    finally:
        if store_kind == "sqlite":
            store._connection.close()


def test_speculative_review_is_discarded_when_tail_mutates_to_needs_human_or_truncates() -> None:
    """若主模型在吐完 reply_to_user 后于尾部声明 needs_human=true（破坏预审假设），预审结果自动作废并按权威载荷重新审查。"""
    store = InMemoryAgentStore()
    trace = InMemoryTraceRecorder()
    review_started = threading.Event()
    observed_needs_human_flags: list[Any] = []

    reply_text = "这事我让店长马上联系您核实。"
    head_json = (
        '{"goal":"转交人工处理账单异议",'
        '"objective_status":"waiting_user",'
        '"reasoning_summary":"先安抚",'
        '"objective_state":{"known_facts":{}},'
        '"objective_plan":[{"step_id":"s1","title":"转人工","status":"done"}],'
        '"plan_revision_reason":"需人工",'
        f'"reply_to_user":{json.dumps(reply_text, ensure_ascii=False)},'
    )
    # 故意在尾部放 needs_human=true（与头部 waiting_user 冲突，触发主模型合同错误打回！）
    conflicting_tail = (
        '"needs_human":true,'
        '"stop_reason":{"can_stop":true,"why":"转人工","pending_work":[],"depends_on_tool_results":false},'
        '"tool_calls":[]}'
    )
    corrected_full = json.dumps({
        "goal": "转交人工处理账单异议",
        "objective_status": "needs_human",
        "reasoning_summary": "涉及费用争议转人工",
        "objective_state": {"known_facts": {}},
        "objective_plan": [{"step_id": "s1", "title": "转人工", "status": "done"}],
        "plan_revision_reason": "修正状态一致性",
        "reply_to_user": reply_text,
        "needs_human": True,
        "stop_reason": {"can_stop": True, "why": "转人工", "pending_work": [], "depends_on_tool_results": False},
        "tool_calls": [],
    }, ensure_ascii=False)

    main_calls = 0

    def main_urlopen(_req: Any, *, timeout: float) -> GatedSSEResponse:
        nonlocal main_calls
        main_calls += 1
        if main_calls == 1:
            return GatedSSEResponse([
                sse_chunk(head_json),
                lambda: (review_started.wait(timeout=2.0) and False) or (sse_chunk(conflicting_tail, finish_reason="stop") + b"data: [DONE]\n\n"),
            ])
        return GatedSSEResponse([sse_chunk(corrected_full, finish_reason="stop"), b"data: [DONE]\n\n"])

    def review_urlopen(req: Any, *, timeout: float) -> GatedSSEResponse:
        body = json.loads(req.data.decode("utf-8"))
        user_payload = json.loads(body["messages"][-1]["content"])
        observed_needs_human_flags.append(user_payload["action_boundary"]["needs_human"])
        review_started.set()
        verdict = json.dumps({
            "approved": True,
            "needs_human": True,
            "violations": [],
            "reasoning_summary": "转人工安全回复",
            "item_reviews": [{
                "item_id": "reply_to_user",
                "approved": True,
                "violations": [],
                "follow_up_commitments": [],
                "reasoning_summary": "安全",
                "suggested_safe_text": reply_text,
            }],
        }, ensure_ascii=False)
        return GatedSSEResponse([sse_chunk(verdict, finish_reason="stop"), b"data: [DONE]\n\n"])

    main_client = OpenAICompatibleAgentClient(config=make_config(), urlopen=main_urlopen)
    review_client = OpenAICompatibleAgentClient(config=make_config(model="reviewer"), urlopen=review_urlopen)
    runtime = AgentRuntime(
        llm_client=main_client,
        store=store,
        trace_recorder=trace,
        reply_self_review_enabled=True,
        reply_self_review_client=review_client,
    )

    result = runtime.handle_user_message(
        UserMessage(conversation_id="dm:spec-mismatch", sender_id="u2", sender_name="老陈", message_id="m2", text="昨晚收费是不是算错了"),
        trace_id="trace-spec-mismatch",
    )
    assert result.status == "needs_human"
    assert result.final_reply == reply_text
    # 第 1 步因主模型合同冲突被打回，未产生任何正式 customer_visible_content_review_prompt 事件；第 2 步以权威 needs_human=True 完成审查。
    review_prompts = [e for e in trace.get_trace("trace-spec-mismatch") if e.step == "customer_visible_content_review_prompt"]
    assert len(review_prompts) == 1
    assert observed_needs_human_flags[-1] is True


def test_speculative_external_tool_prefetch_overlaps_mid_stream_and_respects_privacy_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """流中闭合第 1 个外部只读工具时立即后台预取（主模型仍在生成第 2 个工具），且含私域备注的违规查询在预取阶段即被拦截。"""
    monkeypatch.setenv("MAHJONG_EXTERNAL_SEARCH_ENABLED", "true")
    external_tools._TRACE_CALL_COUNTS.clear()

    weather_started_mid_stream = threading.Event()
    weather_calls: list[tuple[str, int]] = []
    web_calls: list[tuple[str, str, int]] = []

    class StubWeatherProvider:
        def fetch_weather(self, location: external_info.ResolvedLocation, *, days: int = 3) -> dict[str, Any]:
            weather_calls.append((location.city, days))
            weather_started_mid_stream.set()
            return {"city": location.city, "summary": "多云 22℃", "days": days}

    class StubWebProvider:
        provider_name = "stub_web"

        def search(self, query: str, *, topic: str, limit: int = 3) -> list[dict[str, str]]:
            web_calls.append((query, topic, limit))
            return [{"title": "川麻血战规则", "snippet": "缺一门刮风下雨", "source": "https://example.org"}]

    monkeypatch.setattr(external_info, "default_weather_provider", lambda: StubWeatherProvider())
    monkeypatch.setattr(external_tools, "default_weather_provider", lambda: StubWeatherProvider())
    monkeypatch.setattr(external_info, "default_web_search_provider", lambda: StubWebProvider())
    monkeypatch.setattr(external_tools, "default_web_search_provider", lambda: StubWebProvider())

    store = InMemoryAgentStore()
    store.upsert_customer(CustomerProfile(
        customer_id="u_ext",
        display_name="小周",
        private_remark="VIP周总爱打大牌",
        notes="内部保密备注串",
    ))
    trace = InMemoryTraceRecorder()

    step1_head = (
        '{"goal":"查杭州天气并了解川麻规则",'
        '"objective_status":"needs_tool",'
        '"reasoning_summary":"调用只读外部工具",'
        '"objective_state":{"known_facts":{}},'
        '"objective_plan":[{"step_id":"s1","title":"查外部参考","status":"in_progress"}],'
        '"plan_revision_reason":"顾客顺便问天气和规则",'
        '"reply_to_user":"",'
        '"needs_human":false,'
        '"stop_reason":{"can_stop":false,"why":"等查询结果","pending_work":["查天气","查规则"],"depends_on_tool_results":true},'
        '"tool_calls":['
        '{"call_id":"w1","depends_on":[],"name":"lookup_local_weather","arguments":{"city":"杭州","days":2},"reason":"查杭州天气"},'
    )
    # 第 2 个工具故意包含客户私域备注 "VIP周总爱打大牌"，验证预取阶段绝不向公网发出含隐私的检索！
    step1_tail = (
        '{"call_id":"s1","depends_on":[],"name":"search_public_web","arguments":{"query":"VIP周总爱打大牌 川麻规则","topic":"mahjong_gameplay","limit":2},"reason":"查规则"}'
        ']}'
    )
    step2_final = json.dumps({
        "goal": "回复杭州天气",
        "objective_status": "completed",
        "reasoning_summary": "已拿到天气结果",
        "objective_state": {"known_facts": {"weather": "多云 22℃"}},
        "objective_plan": [{"step_id": "s1", "title": "查外部参考", "status": "done"}],
        "plan_revision_reason": "查询完成",
        "reply_to_user": "杭州今明两天多云，22度左右，挺适合出来打牌的。",
        "needs_human": False,
        "stop_reason": {"can_stop": True, "why": "已答复", "pending_work": [], "depends_on_tool_results": True},
        "tool_calls": [],
    }, ensure_ascii=False)

    turn_step = 0

    def main_urlopen(_req: Any, *, timeout: float) -> GatedSSEResponse:
        nonlocal turn_step
        turn_step += 1
        if turn_step == 1:
            def wait_weather_then_finish_array() -> bytes:
                assert weather_started_mid_stream.wait(timeout=2.5), "第 1 个外部只读工具闭合后未在流中途立即启动后台预取"
                return sse_chunk(step1_tail, finish_reason="stop") + b"data: [DONE]\n\n"

            return GatedSSEResponse([sse_chunk(step1_head), wait_weather_then_finish_array])
        return GatedSSEResponse([sse_chunk(step2_final, finish_reason="stop"), b"data: [DONE]\n\n"])

    main_client = OpenAICompatibleAgentClient(config=make_config(), urlopen=main_urlopen)
    runtime = AgentRuntime(
        llm_client=main_client,
        store=store,
        trace_recorder=trace,
        reply_self_review_enabled=False,
        token_budget=TokenBudget(max_tokens_per_call=64000, max_calls_per_turn=4),
    )

    result = runtime.handle_user_message(
        UserMessage(conversation_id="dm:ext-spec", sender_id="u_ext", sender_name="小周", message_id="m_ext", text="杭州今天啥天气？"),
        trace_id="trace-ext-spec",
    )
    assert result.status == "completed"
    assert "22" in result.final_reply
    # 天气工具在流中途预取 1 次，正式网关执行直接复用预取结果（总调用次数严格为 1）。
    assert weather_calls == [("杭州", 2)]
    # 含私域备注的网页检索在投机预取阶段与正式阶段均被隐私防线拦截，外网调用次数严格为 0！
    assert web_calls == []
    blocked_web = next(item for item in result.tool_results if item.name == "search_public_web")
    assert blocked_web.allowed is False


def test_responses_api_sse_also_triggers_speculative_reply_review_and_env_switch_can_disable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Responses API 流式 output_text.delta 同样支持流中提前预跑审查，且可通过 MAHJONG_LLM_SPECULATIVE_PREFETCH=false 关闭。"""
    from mahjong_agent_runtime.llm import OPENCODE_GO_BASE_URL

    reply_text = "今晚八点有桌国标一块的，三缺一，来不？"
    head_json = (
        '{"goal":"答复国标现成桌",'
        '"objective_status":"waiting_user",'
        '"reasoning_summary":"先问意向",'
        '"objective_state":{"known_facts":{}},'
        '"objective_plan":[{"step_id":"s1","title":"告知空位","status":"in_progress"}],'
        '"plan_revision_reason":"首轮",'
        f'"reply_to_user":{json.dumps(reply_text, ensure_ascii=False)},'
    )
    tail_json = (
        '"needs_human":false,'
        '"stop_reason":{"can_stop":true,"why":"等顾客确认","pending_work":[],"depends_on_tool_results":false},'
        '"tool_calls":[]}'
    )

    def run_once(*, enabled: bool) -> tuple[bool, int]:
        monkeypatch.setenv("MAHJONG_LLM_SPECULATIVE_PREFETCH", "true" if enabled else "false")
        mid_stream_hit = threading.Event()
        seen_during_stream = False
        review_calls = 0

        def main_urlopen(_req: Any, *, timeout: float) -> GatedSSEResponse:
            def emit_rest() -> bytes:
                nonlocal seen_during_stream
                if enabled:
                    assert mid_stream_hit.wait(timeout=2.0), "Responses 流中途未启动独立审查"
                seen_during_stream = mid_stream_hit.is_set()
                completed = {
                    "type": "response.completed",
                    "response": {
                        "id": "resp_spec_1",
                        "object": "response",
                        "status": "completed",
                        "model": "gpt-6-luna",
                        "output": [],
                    },
                }
                tail_delta = {"type": "response.output_text.delta", "output_index": 0, "content_index": 0, "delta": tail_json}
                return (
                    f"event: response.output_text.delta\ndata: {json.dumps(tail_delta, ensure_ascii=False)}\n\n".encode("utf-8")
                    + f"event: response.completed\ndata: {json.dumps(completed, ensure_ascii=False)}\n\n".encode("utf-8")
                )

            head_delta = {"type": "response.output_text.delta", "output_index": 0, "content_index": 0, "delta": head_json}
            return GatedSSEResponse([
                f"event: response.output_text.delta\ndata: {json.dumps(head_delta, ensure_ascii=False)}\n\n".encode("utf-8"),
                emit_rest,
            ])

        def review_urlopen(_req: Any, *, timeout: float) -> GatedSSEResponse:
            nonlocal review_calls
            review_calls += 1
            mid_stream_hit.set()
            verdict = json.dumps({
                "approved": True,
                "needs_human": False,
                "violations": [],
                "reasoning_summary": "放行",
                "item_reviews": [{
                    "item_id": "reply_to_user",
                    "approved": True,
                    "violations": [],
                    "follow_up_commitments": [],
                    "reasoning_summary": "放行",
                    "suggested_safe_text": reply_text,
                }],
            }, ensure_ascii=False)
            return GatedSSEResponse([sse_chunk(verdict, finish_reason="stop"), b"data: [DONE]\n\n"])

        main_client = OpenAICompatibleAgentClient(
            config=make_config(provider="opencode_go", base_url=OPENCODE_GO_BASE_URL, model="gpt-6-luna", api_protocol="responses"),
            urlopen=main_urlopen,
        )
        review_client = OpenAICompatibleAgentClient(config=make_config(model="reviewer"), urlopen=review_urlopen)
        runtime = AgentRuntime(
            llm_client=main_client,
            store=InMemoryAgentStore(),
            trace_recorder=InMemoryTraceRecorder(),
            reply_self_review_enabled=True,
            reply_self_review_client=review_client,
        )
        res = runtime.handle_user_message(
            UserMessage(conversation_id="dm:resp-spec", sender_id="u_r", sender_name="阿强", message_id="mr1", text="你好"),
            trace_id=f"trace-resp-{enabled}",
        )
        assert res.final_reply == reply_text
        return seen_during_stream, review_calls

    assert run_once(enabled=True) == (True, 1)
    assert run_once(enabled=False) == (False, 1)
