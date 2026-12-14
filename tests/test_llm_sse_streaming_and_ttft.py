"""验证 LLM 客户端 SSE 流式收包拼包、首字超时（TTFT）快速熔断切备用及离线桩向后兼容。"""

from __future__ import annotations

from email.message import Message
import json
import time
from typing import Any

import pytest

from mahjong_agent_runtime.llm import (
    DEFAULT_FALLBACK_FIRST_TOKEN_TIMEOUT_SECONDS,
    OPENCODE_GO_BASE_URL,
    AgentLLMConfig,
    LLMResponseFormatError,
    OpenAICompatibleAgentClient,
    completion_diagnostics,
    eval_transport_failure,
    fallback_client_from_env,
    model_response_source,
    validate_model_response_source,
)
from mahjong_agent_runtime.review_config import build_reply_review_client
from tests.semantic_http_stub import raise_semantic_http_timeout, semantic_http_completion
from tests.test_llm_resilience import (
    FakeClock,
    FakeResponse,
    IncrementalResponse,
    assert_connections_closed,
    local_http_server,
    tracked_local_opener,
)


class SSEResponse:
    """支持分片读取与假时钟推进的确定性 SSE 响应替身。"""

    def __init__(
        self,
        clock: FakeClock,
        fragments: list[tuple[float, bytes]],
        *,
        status: int = 200,
        content_type: str | None = "text/event-stream; charset=utf-8",
        headers: dict[str, str] | None = None,
    ) -> None:
        self.clock = clock
        self._fragments = iter(fragments)
        self.status = status
        self.closed = False
        self.headers = Message()
        if content_type is not None:
            self.headers["Content-Type"] = content_type
        for key, value in (headers or {}).items():
            self.headers[key] = value

    def __enter__(self) -> "SSEResponse":
        return self

    def __exit__(self, *args: object) -> None:
        self.closed = True

    def read1(self, _size: int = -1) -> bytes:
        delay, chunk = next(self._fragments, (0.0, b""))
        self.clock.advance(delay)
        return chunk


def make_config(**overrides: Any) -> AgentLLMConfig:
    """构造隔离的测试配置，默认启用流式且不等待真实退避时间。"""
    values: dict[str, Any] = {
        "api_key": "unit-sse-secret-key",
        "model": "deepseek-flash",
        "provider": "deepseek",
        "base_url": "https://example.invalid/v1",
        "retry_attempts": 3,
        "retry_base_delay_seconds": 0.0,
        "retry_max_delay_seconds": 0.0,
    }
    values.update(overrides)
    return AgentLLMConfig(**values)


def sse_data(payload: dict[str, Any] | str, *, event: str | None = None) -> bytes:
    """将单个字典或标记序列化为标准 SSE 事件帧字节。"""
    prefix = f"event: {event}\n" if event else ""
    text = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    return f"{prefix}data: {text}\n\n".encode("utf-8")


@pytest.mark.parametrize(
    ("provider", "protocol", "expected_include_usage"),
    [
        ("deepseek", "chat_completions", True),
        ("openai_compatible", "chat_completions", True),
        ("opencode_go", "chat_completions", True),
        ("zai", "chat_completions", False),
        ("glm", "chat_completions", False),
        ("bigmodel", "chat_completions", False),
        ("opencode_go", "responses", False),
    ],
)
def test_stream_and_provider_stream_options_wire_contract(
    provider: str,
    protocol: str,
    expected_include_usage: bool,
) -> None:
    """按协议与厂商发送 stream=True 及 stream_options.include_usage，Responses 与 GLM 不发多余字段。"""
    captured: dict[str, Any] = {}
    headers_seen: dict[str, str] = {}
    clock = FakeClock()

    def urlopen(request: Any, *, timeout: float) -> Any:
        captured.update(json.loads(request.data.decode("utf-8")))
        headers_seen.update({k.lower(): v for k, v in request.header_items()})
        if protocol == "responses":
            frames = [
                (0.01, sse_data({
                    "type": "response.completed",
                    "response": {
                        "id": "resp_wire",
                        "object": "response",
                        "status": "completed",
                        "model": "gpt-6-luna",
                        "output": [{
                            "type": "message",
                            "role": "assistant",
                            "status": "completed",
                            "content": [{"type": "output_text", "text": '{"ok":true}'}],
                        }],
                    },
                }, event="response.completed")),
            ]
        else:
            frames = [
                (0.01, sse_data({
                    "id": "cmpl_wire",
                    "model": "wire-model",
                    "choices": [{"index": 0, "delta": {"content": '{"ok":true}'}, "finish_reason": "stop"}],
                })),
                (0.0, sse_data("[DONE]")),
            ]
        return SSEResponse(clock, frames)

    base_url = OPENCODE_GO_BASE_URL if provider == "opencode_go" else "https://example.invalid/v1"
    client = OpenAICompatibleAgentClient(
        config=make_config(provider=provider, api_protocol=protocol, base_url=base_url),
        urlopen=urlopen,
        monotonic_fn=clock,
    )
    assert client.complete([{"role": "user", "content": "hi"}], trace_id="wire-test", timeout_seconds=5) == '{"ok":true}'
    assert captured["stream"] is True
    assert "text/event-stream" in headers_seen.get("accept", "")
    if expected_include_usage:
        assert captured["stream_options"] == {"include_usage": True}
    else:
        assert "stream_options" not in captured


def test_stream_can_be_disabled_or_usage_overridden_via_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """支持通过环境变量显式关闭流式或覆盖 stream_options，非法配置显式报错。"""
    monkeypatch.setenv("MAHJONG_LLM_API_KEY", "unit-key")
    monkeypatch.setenv("MAHJONG_LLM_MODEL", "unit-model")
    monkeypatch.setenv("MAHJONG_LLM_PROVIDER", "zai")
    monkeypatch.setenv("MAHJONG_LLM_STREAM", "false")
    monkeypatch.setenv("MAHJONG_LLM_FIRST_TOKEN_TIMEOUT_SECONDS", "6.5")
    cfg = AgentLLMConfig.from_env()
    assert cfg is not None
    assert cfg.stream is False
    assert cfg.first_token_timeout_seconds == 6.5
    _, payload = cfg._request_payload([{"role": "user", "content": "ping"}])
    assert "stream" not in payload and "stream_options" not in payload

    monkeypatch.setenv("MAHJONG_LLM_STREAM", "true")
    monkeypatch.setenv("MAHJONG_LLM_STREAM_INCLUDE_USAGE", "true")
    cfg_override = AgentLLMConfig.from_env()
    assert cfg_override is not None
    _, payload_override = cfg_override._request_payload([{"role": "user", "content": "ping"}])
    assert payload_override["stream"] is True
    assert payload_override["stream_options"] == {"include_usage": True}

    for env_key, bad_val in [
        ("MAHJONG_LLM_STREAM", "auto"),
        ("MAHJONG_LLM_STREAM_INCLUDE_USAGE", "maybe"),
        ("MAHJONG_LLM_FIRST_TOKEN_TIMEOUT_SECONDS", "0"),
        ("MAHJONG_LLM_FIRST_TOKEN_TIMEOUT_SECONDS", "-3"),
        ("MAHJONG_LLM_FIRST_TOKEN_TIMEOUT_SECONDS", "nan"),
    ]:
        monkeypatch.setenv(env_key, bad_val)
        with pytest.raises(ValueError, match=env_key):
            AgentLLMConfig.from_env()
        monkeypatch.delenv(env_key, raising=False)


def test_review_client_does_not_inherit_short_primary_ttft_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    """独立审查客户端默认拥有 180s 长预算，不隐式继承主模型较短的 TTFT 熔断阈值。"""
    monkeypatch.delenv("MAHJONG_REPLY_REVIEW_LLM_FIRST_TOKEN_TIMEOUT_SECONDS", raising=False)
    monkeypatch.delenv("MAHJONG_REPLY_REVIEW_LLM_STREAM", raising=False)
    primary = make_config(first_token_timeout_seconds=6.0)
    review_client = build_reply_review_client(primary)
    assert review_client is not None
    assert review_client.config.first_token_timeout_seconds is None
    assert review_client.config.stream is True

    monkeypatch.setenv("MAHJONG_REPLY_REVIEW_LLM_FIRST_TOKEN_TIMEOUT_SECONDS", "15")
    monkeypatch.setenv("MAHJONG_REPLY_REVIEW_LLM_STREAM", "false")
    explicit_review = build_reply_review_client(primary)
    assert explicit_review is not None
    assert explicit_review.config.first_token_timeout_seconds == 15.0
    assert explicit_review.config.stream is False


def test_chat_completions_sse_reassembles_split_utf8_crlf_and_separates_reasoning() -> None:
    """跨分片 UTF-8 中文、CRLF 折行、独立 usage 帧正常拼包，且 reasoning_content 与 content 严格分离。"""
    clock = FakeClock()
    secret_reasoning = "这段内部长思考推理原文绝对不能混入正文也不能泄露进诊断日志"
    expected_text = '{"reply":"今晚七点杭州麻将三缺一，来不？"}'

    raw_stream = (
        b": gateway-keep-alive\r\n\r\n"
        + f'data: {{"id":"chatcmpl-sse-01","model":"deepseek-v4-flash","choices":[{{"index":0,"delta":{{"role":"assistant","content":"","reasoning_content":"{secret_reasoning[:10]}"}},"finish_reason":null}}]}}\r\n\r\n'.encode("utf-8")
        + f'data: {{"id":"chatcmpl-sse-01","model":"deepseek-v4-flash","choices":[{{"index":0,"delta":{{"content":null,"reasoning_content":"{secret_reasoning[10:]}"}},"finish_reason":null}}]}}\r\n\r\n'.encode("utf-8")
        + f'data: {{"id":"chatcmpl-sse-01","model":"deepseek-v4-flash","choices":[{{"index":0,"delta":{{"content":{json.dumps(expected_text[:14], ensure_ascii=False)}}},"finish_reason":null}}]}}\r\n\r\n'.encode("utf-8")
        + f'data: {{"id":"chatcmpl-sse-01","model":"deepseek-v4-flash","choices":[{{"index":0,"delta":{{"content":{json.dumps(expected_text[14:], ensure_ascii=False)}}},"finish_reason":"stop"}}]}}\r\n\r\n'.encode("utf-8")
        + b'data: {"id":"chatcmpl-sse-01","model":"deepseek-v4-flash","choices":[],"usage":{"prompt_tokens":210,"completion_tokens":58,"total_tokens":268,"prompt_tokens_details":{"cached_tokens":192},"completion_tokens_details":{"reasoning_tokens":40}}}\r\n\r\n'
        + b"data: [DONE]\r\n\r\n"
    )
    # 故意在“杭”字的 3 字节 UTF-8 中间以及 \r\n 中间切分字节流。
    utf8_mid = raw_stream.index("杭".encode("utf-8")) + 1
    crlf_mid = raw_stream.index(b"\r\n", utf8_mid) + 1
    fragments = [
        (0.4, raw_stream[:24]),       # 仅心跳注释行，尚未出现实质 token
        (0.8, raw_stream[24:utf8_mid]),  # 第 1.2s 收到思考首字与半个汉字
        (0.3, raw_stream[utf8_mid:crlf_mid]),  # 补齐汉字并停在 \r 与 \n 之间
        (0.5, raw_stream[crlf_mid:]),
    ]
    response = SSEResponse(clock, fragments, headers={"X-Request-ID": "req-sse-01"})
    client = OpenAICompatibleAgentClient(
        config=make_config(thinking_mode="enabled", reasoning_effort="high", first_token_timeout_seconds=5.0),
        urlopen=lambda *_a, **_kw: response,
        monotonic_fn=clock,
    )

    result = client.complete([{"role": "user", "content": "有局吗"}], trace_id="sse-chat-ok", timeout_seconds=20)
    assert result == expected_text
    assert secret_reasoning not in result
    assert response.closed

    diagnostics = completion_diagnostics(result)
    (attempt,) = diagnostics["attempts"]
    assert attempt["streamed"] is True
    assert attempt["first_token_received"] is True
    assert attempt["ttft_ms"] == pytest.approx(1200.0)
    assert attempt["stream_stage"] == "completed"
    assert attempt["sse_event_count"] == 5
    assert attempt["response_id"] == "chatcmpl-sse-01"
    assert attempt["returned_model"] == "deepseek-v4-flash"
    assert attempt["finish_reason"] == "stop"
    assert attempt["request_ids"] == {"x-request-id": "req-sse-01"}
    assert attempt["choice_count"] == 1
    assert attempt["body_complete"] is True and attempt["response_json_parsed"] is True
    assert attempt["usage"] == {
        "prompt_tokens": 210,
        "completion_tokens": 58,
        "total_tokens": 268,
        "prompt_tokens_details": {"cached_tokens": 192},
        "completion_tokens_details": {"reasoning_tokens": 40},
    }
    assert attempt["content"]["length"] == len(expected_text)
    assert attempt["reasoning_fields"]["reasoning_content"]["length"] == len(secret_reasoning)
    assert attempt["partial_content_length"] == len(expected_text)
    assert attempt["partial_reasoning_length"] == len(secret_reasoning)
    assert secret_reasoning not in json.dumps(diagnostics, ensure_ascii=False)

    source = model_response_source(result, trace_id="sse-chat-ok", step_index=1)
    assert source["http_response_complete"] is True
    assert validate_model_response_source(
        source, raw_response=result, trace_id="sse-chat-ok", step_index=1, require_http=True
    )


def test_chat_completions_sse_only_reasoning_without_content_preserves_contract() -> None:
    """仅流式返回 reasoning_content 而无字符串 content 时拒绝伪造正文，并保留完整脱敏诊断。"""
    clock = FakeClock()
    frames = [
        (0.1, sse_data({
            "id": "cmpl-only-think",
            "model": "ark-deepseek-r1",
            "choices": [{"index": 0, "delta": {"reasoning_content": "PRIVATE_THINK_1"}}],
        })),
        (0.1, sse_data({
            "id": "cmpl-only-think",
            "model": "ark-deepseek-r1",
            "choices": [{"index": 0, "delta": {"reasoning": "PRIVATE_THINK_2"}, "finish_reason": "length"}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 32, "total_tokens": 52},
        })),
        (0.0, sse_data("[DONE]")),
    ]
    client = OpenAICompatibleAgentClient(
        config=make_config(retry_attempts=1),
        urlopen=lambda *_a, **_kw: SSEResponse(clock, frames),
        monotonic_fn=clock,
    )
    with pytest.raises(LLMResponseFormatError, match="no text content") as caught:
        client.complete([{"role": "user", "content": "test"}], trace_id="only-reasoning", timeout_seconds=5)

    diagnostics = completion_diagnostics(caught.value)
    (attempt,) = diagnostics["attempts"]
    assert attempt["finish_reason"] == "length"
    assert attempt["reasoning_fields"]["reasoning_content"]["length"] == len("PRIVATE_THINK_1")
    assert attempt["reasoning_fields"]["reasoning"]["length"] == len("PRIVATE_THINK_2")
    encoded = json.dumps(diagnostics, ensure_ascii=False)
    assert "PRIVATE_THINK_1" not in encoded and "PRIVATE_THINK_2" not in encoded


@pytest.mark.parametrize("include_output_in_completed", [True, False])
def test_responses_api_sse_streaming_reassembles_and_verifies_source(include_output_in_completed: bool) -> None:
    """兼容 Responses API 流式增量事件，无论终端事件是否内联完整 output 数组均能准确拼包并通过来源校验。"""
    clock = FakeClock()
    secret_summary = "RESPONSES_PRIVATE_REASONING_SUMMARY"
    part_a = '{"goal":"查局",'
    part_b = '"reply_to_user":"稍等"}'
    full_text = part_a + part_b

    completed_output = [
        {"type": "reasoning", "summary": [{"type": "summary_text", "text": secret_summary}]},
        {
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "phase": "commentary",
            "content": [{"type": "output_text", "text": "中间说明不应进入动作解析"}],
        },
        {
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": full_text}],
        },
    ] if include_output_in_completed else []

    frames = [
        (0.2, sse_data({
            "type": "response.created",
            "response": {"id": "resp_sse_01", "object": "response", "status": "in_progress", "model": "gpt-6-luna", "output": []},
        }, event="response.created")),
        (0.5, sse_data({
            "type": "response.reasoning_summary_text.delta",
            "output_index": 0,
            "delta": secret_summary,
        }, event="response.reasoning_summary_text.delta")),
        (0.1, sse_data({
            "type": "response.output_item.added",
            "output_index": 1,
            "item": {"type": "message", "role": "assistant", "status": "completed", "phase": "commentary",
                     "content": [{"type": "output_text", "text": "中间说明不应进入动作解析"}]},
        }, event="response.output_item.added")),
        (0.1, sse_data({
            "type": "response.output_item.added",
            "output_index": 2,
            "item": {"type": "message", "role": "assistant", "status": "in_progress", "content": []},
        }, event="response.output_item.added")),
        (0.1, sse_data({
            "type": "response.content_part.added",
            "output_index": 2,
            "content_index": 0,
            "part": {"type": "output_text", "text": ""},
        }, event="response.content_part.added")),
        (0.3, sse_data({
            "type": "response.output_text.delta",
            "output_index": 2,
            "content_index": 0,
            "delta": part_a,
        }, event="response.output_text.delta")),
        (0.3, sse_data({
            "type": "response.output_text.delta",
            "output_index": 2,
            "content_index": 0,
            "delta": part_b,
        }, event="response.output_text.delta")),
        (0.1, sse_data({
            "type": "response.completed",
            "response": {
                "id": "resp_sse_01",
                "object": "response",
                "status": "completed",
                "model": "gpt-6-luna",
                "output": completed_output,
                "usage": {
                    "input_tokens": 80,
                    "output_tokens": 25,
                    "total_tokens": 105,
                    "input_tokens_details": {"cached_tokens": 64},
                    "output_tokens_details": {"reasoning_tokens": 11},
                },
            },
        }, event="response.completed")),
    ]

    client = OpenAICompatibleAgentClient(
        config=make_config(
            provider="opencode_go",
            base_url=OPENCODE_GO_BASE_URL,
            model="gpt-6-luna",
            api_protocol="responses",
            first_token_timeout_seconds=3.0,
        ),
        urlopen=lambda *_a, **_kw: SSEResponse(clock, frames, headers={"x-opencode-log-id": "log_sse_1"}),
        monotonic_fn=clock,
    )
    result = client.complete([{"role": "user", "content": "查局"}], trace_id="sse-resp-ok", timeout_seconds=15)
    assert result == full_text
    diagnostics = completion_diagnostics(result)
    (attempt,) = diagnostics["attempts"]
    assert attempt["api"] == "responses"
    assert attempt["streamed"] is True
    assert attempt["first_token_received"] is True
    assert attempt["ttft_ms"] == pytest.approx(700.0)
    assert attempt["response_status"] == "completed"
    assert attempt["usage"]["prompt_tokens"] == 80
    assert attempt["usage"]["completion_tokens_details"] == {"reasoning_tokens": 11}
    assert secret_summary not in json.dumps(diagnostics, ensure_ascii=False)
    source = model_response_source(result, trace_id="sse-resp-ok", step_index=1)
    assert validate_model_response_source(
        source, raw_response=result, trace_id="sse-resp-ok", step_index=1, require_http=True
    )


@pytest.mark.parametrize(
    ("protocol", "truncated_frames"),
    [
        (
            "chat_completions",
            [
                # 即使已拼接的文本本身碰巧是合法 JSON，缺少 data: [DONE] 也绝不能放行。
                (0.1, sse_data({
                    "id": "cmpl-trunc",
                    "model": "deepseek-flash",
                    "choices": [{"index": 0, "delta": {"reasoning_content": "HALF_THINK"}}],
                })),
                (0.1, sse_data({
                    "id": "cmpl-trunc",
                    "model": "deepseek-flash",
                    "choices": [{"index": 0, "delta": {"content": '{"dangerous_partial":true}'}, "finish_reason": "stop"}],
                })),
            ],
        ),
        (
            "chat_completions",
            [
                # 连接在半截 JSON 帧处直接 EOF 断开。
                (0.1, sse_data({"id": "cmpl-half-line", "choices": [{"index": 0, "delta": {"content": '{"a":'}}]})),
                (0.1, b'data: {"id":"cmpl-half-line","choices":[{"index":0,"del'),
            ],
        ),
        (
            "responses",
            [
                # Responses 流收到 output_text.delta 和 [DONE]，但缺少 response.completed 终端状态证明。
                (0.1, sse_data({
                    "type": "response.output_text.delta",
                    "output_index": 0,
                    "content_index": 0,
                    "delta": '{"dangerous_partial":true}',
                }, event="response.output_text.delta")),
                (0.0, sse_data("[DONE]")),
            ],
        ),
    ],
)
def test_truncated_sse_stream_never_returns_partial_text_and_recovers_on_retry(
    protocol: str,
    truncated_frames: list[tuple[float, bytes]],
) -> None:
    """半截断流必须按 IncompleteRead 拒绝并保留已生成长度诊断，绝不把未闭合流交给业务层。"""
    clock = FakeClock()
    calls = 0

    def urlopen(_request: Any, *, timeout: float) -> SSEResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            return SSEResponse(clock, list(truncated_frames))
        if protocol == "responses":
            return SSEResponse(clock, [
                (0.1, sse_data({
                    "type": "response.completed",
                    "response": {
                        "id": "resp_recovered",
                        "object": "response",
                        "status": "completed",
                        "model": "gpt-6-luna",
                        "output": [{
                            "type": "message",
                            "role": "assistant",
                            "status": "completed",
                            "content": [{"type": "output_text", "text": '{"recovered":true}'}],
                        }],
                    },
                }, event="response.completed")),
            ])
        return SSEResponse(clock, [
            (0.1, sse_data({
                "id": "cmpl-recovered",
                "model": "deepseek-flash",
                "choices": [{"index": 0, "delta": {"content": '{"recovered":true}'}, "finish_reason": "stop"}],
            })),
            (0.0, sse_data("[DONE]")),
        ])

    base_url = OPENCODE_GO_BASE_URL if protocol == "responses" else "https://example.invalid/v1"
    provider = "opencode_go" if protocol == "responses" else "deepseek"
    client = OpenAICompatibleAgentClient(
        config=make_config(provider=provider, base_url=base_url, api_protocol=protocol, retry_attempts=2),
        urlopen=urlopen,
        monotonic_fn=clock,
    )
    result = client.complete([{"role": "user", "content": "test"}], trace_id="sse-trunc-recover", timeout_seconds=10)
    assert result == '{"recovered":true}'
    assert calls == 2

    diagnostics = completion_diagnostics(result)
    first_attempt, second_attempt = diagnostics["attempts"]
    assert first_attempt["body_complete"] is False
    assert first_attempt["response_json_parsed"] is False
    assert first_attempt["error_type"] == "IncompleteRead"
    assert first_attempt["failure_reason"] == "incomplete_response_body"
    assert first_attempt["streamed"] is True
    assert first_attempt["partial_content_length"] > 0
    assert "HALF_THINK" not in json.dumps(diagnostics, ensure_ascii=False)
    assert second_attempt["body_complete"] is True and second_attempt["stream_stage"] == "completed"
    assert client.concurrency_metrics()["http_recoveries"] == 1


def test_truncated_sse_exhausted_is_classified_as_retryable_eval_transport_failure() -> None:
    """所有重试均发生 SSE 半截断流时，评测失败归因保持 incomplete_response_body 可补试状态。"""
    clock = FakeClock()
    client = OpenAICompatibleAgentClient(
        config=make_config(retry_attempts=1),
        urlopen=lambda *_a, **_kw: SSEResponse(clock, [
            (0.1, sse_data({"id": "cmpl-cut", "choices": [{"index": 0, "delta": {"content": "半截"}}]})),
        ]),
        monotonic_fn=clock,
    )
    with pytest.raises(RuntimeError, match="IncompleteRead") as caught:
        client.complete([{"role": "user", "content": "test"}], trace_id="sse-cut-eval", timeout_seconds=5)
    assert eval_transport_failure(caught.value) == {
        "category": "unattributed_transport_failure",
        "retryable": True,
        "reason": "incomplete_response_body",
    }


@pytest.mark.parametrize("stall_mode", ["connect_or_headers", "keepalive_without_tokens"])
def test_ttft_circuit_breaker_fast_fails_to_fallback_without_wasting_primary_retries(stall_mode: str) -> None:
    """主模型在 TTFT 窗口内无首字（无论卡响应头还是只发心跳/空角色帧）均立即熔断切备用模型，不耗尽整轮超时。"""
    clock = FakeClock()
    primary_timeouts: list[float] = []
    fallback_timeouts: list[float] = []

    def primary_urlopen(_request: Any, *, timeout: float) -> SSEResponse:
        primary_timeouts.append(timeout)
        if stall_mode == "connect_or_headers":
            clock.advance(timeout)
            raise TimeoutError("timed out waiting for upstream headers")
        # 秒回 200 OK 且不断发心跳与空 content 握手帧，但始终没有实质推理或正文 token。
        return SSEResponse(clock, [
            (2.0, b": keep-alive\n\n"),
            (2.0, sse_data({"id": "stalled-1", "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]})),
            (3.0, b": still-stalled\n\n"),
        ])

    def fallback_urlopen(_request: Any, *, timeout: float) -> SSEResponse:
        fallback_timeouts.append(timeout)
        return SSEResponse(clock, [
            (0.4, sse_data({
                "id": "ark-fb-01",
                "model": "volc-ark-deepseek",
                "choices": [{"index": 0, "delta": {"content": '{"from":"volc_fallback"}'}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60},
            })),
            (0.0, sse_data("[DONE]")),
        ])

    fallback = OpenAICompatibleAgentClient(
        config=make_config(provider="openai_compatible", model="volc-ark-deepseek", retry_attempts=2),
        urlopen=fallback_urlopen,
        monotonic_fn=clock,
    )
    # 主模型配置 retry_attempts=3 且不显式传 first_token_timeout_seconds，验证挂载备用时默认启用 8s TTFT 快速熔断；
    # 同时验证显式传 6.0s 时严格按 6.0s 熔断。
    configured_ttft = None if stall_mode == "connect_or_headers" else 6.0
    expected_ttft = DEFAULT_FALLBACK_FIRST_TOKEN_TIMEOUT_SECONDS if configured_ttft is None else configured_ttft
    client = OpenAICompatibleAgentClient(
        config=make_config(retry_attempts=3, first_token_timeout_seconds=configured_ttft),
        urlopen=primary_urlopen,
        fallback_client=fallback,
        monotonic_fn=clock,
        sleep_fn=clock.advance,
    )

    result = client.complete([{"role": "user", "content": "组局"}], trace_id="ttft-failover", timeout_seconds=45)
    assert result == '{"from":"volc_fallback"}'
    # 主模型只尝试 1 次即快速熔断切备用，绝不重复卡 3 次！
    assert len(primary_timeouts) == 1
    assert primary_timeouts[0] == pytest.approx(expected_ttft)
    assert len(fallback_timeouts) == 1
    assert clock.elapsed < 10.0

    diagnostics = completion_diagnostics(result)
    assert diagnostics["route"] == "fallback"
    primary_attempts = diagnostics["primary"]["attempts"]
    assert len(primary_attempts) == 1
    primary_attempt = primary_attempts[0]
    assert primary_attempt["first_token_timeout_seconds"] == pytest.approx(expected_ttft)
    assert primary_attempt["first_token_received"] is False
    assert primary_attempt["ttft_timeout_triggered"] is True
    assert primary_attempt["transport_timeout"] is True
    expected_stage = "waiting_headers" if stall_mode == "connect_or_headers" else "waiting_first_token"
    assert primary_attempt["stream_stage"] == expected_stage

    source = model_response_source(result, trace_id="ttft-failover", step_index=1)
    assert source["route"] == "fallback" and source["http_response_complete"] is True
    assert validate_model_response_source(
        source, raw_response=result, trace_id="ttft-failover", step_index=1, require_http=True
    )


def test_once_first_token_arrives_long_thinking_uses_full_attempt_window_without_false_failover() -> None:
    """一旦在 TTFT 窗口内开始吐出思考或正文 token，立即放宽至整包总超时，不会在长思考期间误切备用。"""
    clock = FakeClock()
    fallback_called = False

    def unexpected_fallback(*_a: Any, **_kw: Any) -> Any:
        nonlocal fallback_called
        fallback_called = True
        raise AssertionError("主模型已在 TTFT 内正常吐字，不应误切备用模型")

    # TTFT 限制 6 秒，单次整包窗口 40 秒：第 1.8 秒开始吐思考 token，随后思考持续 22 秒（远超 6 秒 TTFT），第 26 秒完成。
    stream = SSEResponse(clock, [
        (1.8, sse_data({"id": "long-think", "choices": [{"index": 0, "delta": {"reasoning_content": "开始深入推理..."}}]})),
        (11.0, sse_data({"id": "long-think", "choices": [{"index": 0, "delta": {"reasoning_content": "继续核对房态与人数..."}}]})),
        (11.0, sse_data({"id": "long-think", "choices": [{"index": 0, "delta": {"content": '{"reply":"安排好了"}'}, "finish_reason": "stop"}]})),
        (0.2, sse_data("[DONE]")),
    ])
    fallback = OpenAICompatibleAgentClient(config=make_config(model="backup"), urlopen=unexpected_fallback, monotonic_fn=clock)
    client = OpenAICompatibleAgentClient(
        config=make_config(retry_attempts=1, first_token_timeout_seconds=6.0, attempt_timeout_seconds=40.0),
        urlopen=lambda *_a, **_kw: stream,
        fallback_client=fallback,
        monotonic_fn=clock,
    )

    result = client.complete([{"role": "user", "content": "长思考请求"}], trace_id="ttft-widened", timeout_seconds=45)
    assert result == '{"reply":"安排好了"}'
    assert not fallback_called
    assert clock.elapsed == pytest.approx(24.0)
    attempt = completion_diagnostics(result)["attempts"][0]
    assert attempt["first_token_received"] is True
    assert attempt["ttft_ms"] == pytest.approx(1800.0)
    assert "ttft_timeout_triggered" not in attempt


def test_mid_stream_timeout_after_first_token_records_partial_progress_without_leaking_text() -> None:
    """首字到达后若在整包上限处仍未吐完，按整包超时中止并记录阶段与已生成长度，不标记为 TTFT 熔断且不泄露原文。"""
    clock = FakeClock()
    secret_partial_think = "SENSITIVE_MID_STREAM_THINKING"
    secret_partial_reply = "SENSITIVE_MID_STREAM_CONTENT"
    stream = SSEResponse(clock, [
        (1.0, sse_data({"id": "mid-timeout-id", "model": "m1", "choices": [{"index": 0, "delta": {"reasoning_content": secret_partial_think}}]})),
        (2.0, sse_data({"id": "mid-timeout-id", "model": "m1", "choices": [{"index": 0, "delta": {"content": secret_partial_reply}}]})),
        (10.0, sse_data({"id": "mid-timeout-id", "model": "m1", "choices": [{"index": 0, "delta": {"content": "迟到帧"}}]})),
    ])
    client = OpenAICompatibleAgentClient(
        config=make_config(retry_attempts=1, first_token_timeout_seconds=3.0, attempt_timeout_seconds=10.0),
        urlopen=lambda *_a, **_kw: stream,
        monotonic_fn=clock,
    )
    with pytest.raises(RuntimeError, match="TimeoutError") as caught:
        client.complete([{"role": "user", "content": "test"}], trace_id="mid-timeout", timeout_seconds=10)

    diagnostics = completion_diagnostics(caught.value)
    (attempt,) = diagnostics["attempts"]
    assert attempt["first_token_received"] is True
    assert attempt["ttft_ms"] == pytest.approx(1000.0)
    assert "ttft_timeout_triggered" not in attempt
    assert attempt["stream_stage"] == "streaming_content"
    assert attempt["partial_reasoning_length"] == len(secret_partial_think)
    assert attempt["partial_content_length"] == len(secret_partial_reply)
    assert attempt["response_id"] == "mid-timeout-id"
    assert attempt["body_complete"] is False
    serialized = json.dumps(diagnostics, ensure_ascii=False)
    assert secret_partial_think not in serialized and secret_partial_reply not in serialized


def test_real_socket_sse_ttft_breaker_and_post_first_token_deadline_extension() -> None:
    """在真实回环 TCP socket 上验证：无首字按短 TTFT 熔断切备用，有首字后 _DeadlineSocket 动态放宽期限完成收流。"""
    def stalled_primary_handler(handler: Any, _attempt: int, stop: Any) -> None:
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.send_header("Transfer-Encoding", "chunked")
        handler.end_headers()
        keepalive = b": keep-alive\r\n\r\n"
        handler.wfile.write(f"{len(keepalive):x}\r\n".encode("ascii") + keepalive + b"\r\n")
        handler.wfile.flush()
        stop.wait(1.5)

    def healthy_slow_stream_handler(handler: Any, _attempt: int, stop: Any) -> None:
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.send_header("Transfer-Encoding", "chunked")
        handler.end_headers()
        first = sse_data({"id": "real-sse", "model": "real-m", "choices": [{"index": 0, "delta": {"reasoning_content": "先想一下"}}]})
        second = sse_data({"id": "real-sse", "model": "real-m", "choices": [{"index": 0, "delta": {"content": '{"real_sse":true}'}, "finish_reason": "stop"}]})
        done = sse_data("[DONE]")
        handler.wfile.write(f"{len(first):x}\r\n".encode("ascii") + first + b"\r\n")
        handler.wfile.flush()
        # 间隔 0.18s 超过 0.12s 的 TTFT 阈值，验证真实 socket 截止时间在收到首字后已放宽到整包期限。
        stop.wait(0.18)
        for frame in (second, done):
            handler.wfile.write(f"{len(frame):x}\r\n".encode("ascii") + frame + b"\r\n")
            handler.wfile.flush()
        handler.wfile.write(b"0\r\n\r\n")
        handler.wfile.flush()

    open_primary, primary_sources = tracked_local_opener()
    open_fallback, fallback_sources = tracked_local_opener()
    with local_http_server(stalled_primary_handler) as (stalled_url, stalled_reqs), local_http_server(
        healthy_slow_stream_handler
    ) as (healthy_url, healthy_reqs):
        fallback_client = OpenAICompatibleAgentClient(
            config=make_config(base_url=healthy_url, retry_attempts=1, first_token_timeout_seconds=0.12),
            urlopen=open_fallback,
        )
        client = OpenAICompatibleAgentClient(
            config=make_config(base_url=stalled_url, retry_attempts=3, first_token_timeout_seconds=0.12),
            urlopen=open_primary,
            fallback_client=fallback_client,
        )
        started = time.monotonic()
        output = client.complete([{"role": "user", "content": "real"}], trace_id="real-socket-sse", timeout_seconds=1.2)
        elapsed = time.monotonic() - started
        assert output == '{"real_sse":true}'
        assert elapsed < 0.9
        assert len(stalled_reqs) == 1 and len(healthy_reqs) == 1
        assert_connections_closed(primary_sources)
        assert_connections_closed(fallback_sources)
        diagnostics = completion_diagnostics(output)
        assert diagnostics["route"] == "fallback"
        assert diagnostics["primary"]["attempts"][0]["ttft_timeout_triggered"] is True
        assert diagnostics["fallback"]["attempts"][0]["streamed"] is True


def test_backward_compatibility_with_semantic_http_stub_and_legacy_urlopen_doubles(monkeypatch: pytest.MonkeyPatch) -> None:
    """默认 stream=True 下完全兼容现有离线 JSON 桩（semantic_http_stub.py）及无 headers 的 FakeResponse/IncrementalResponse。"""
    cfg = make_config(attempt_timeout_seconds=5.0)
    stub_result = semantic_http_completion('{"verdict":"clear"}', config=cfg, trace_id="compat-stub")
    assert stub_result == '{"verdict":"clear"}'
    stub_source = model_response_source(stub_result, trace_id="compat-stub", step_index=1)
    assert validate_model_response_source(
        stub_source, raw_response=stub_result, trace_id="compat-stub", step_index=1, require_http=True
    )

    with pytest.raises(RuntimeError, match="TimeoutError") as timeout_exc:
        raise_semantic_http_timeout([{"role": "user", "content": "x"}], config=cfg, trace_id="compat-timeout", timeout_seconds=1.0)
    assert completion_diagnostics(timeout_exc.value)["attempts"][0]["failure_reason"] == "timeout_waiting_for_response_headers"

    # 无 Content-Type 头但返回裸 JSON 的 FakeResponse 与返回裸 SSE 文本的 read()-only 替身均能自动识别。
    legacy_json_client = OpenAICompatibleAgentClient(config=make_config(), urlopen=lambda *_a, **_kw: FakeResponse('{"legacy":1}'))
    assert legacy_json_client.complete([], trace_id="legacy-json", timeout_seconds=2) == '{"legacy":1}'

    class ReadOnlySSEResponse:
        def __enter__(self) -> "ReadOnlySSEResponse":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self) -> bytes:
            return (
                sse_data({"id": "ro-1", "choices": [{"index": 0, "delta": {"content": '{"ro_sse":1}'}, "finish_reason": "stop"}]})
                + sse_data("[DONE]")
            )

    legacy_sse_client = OpenAICompatibleAgentClient(config=make_config(), urlopen=lambda *_a, **_kw: ReadOnlySSEResponse())
    assert legacy_sse_client.complete([], trace_id="legacy-sse", timeout_seconds=2) == '{"ro_sse":1}'

    # fallback_client_from_env 支持独立读取流式与 TTFT 环境变量。
    monkeypatch.setenv("MAHJONG_LLM_FALLBACK_MODEL", "ep-volc-ark")
    monkeypatch.setenv("MAHJONG_LLM_FALLBACK_API_KEY", "unit-ark-key")
    monkeypatch.setenv("MAHJONG_LLM_FALLBACK_FIRST_TOKEN_TIMEOUT_SECONDS", "7.5")
    monkeypatch.setenv("MAHJONG_LLM_FALLBACK_STREAM", "true")
    fb = fallback_client_from_env()
    assert fb is not None
    assert fb.config.stream is True and fb.config.first_token_timeout_seconds == 7.5


def test_sse_in_stream_error_and_responses_incomplete_event_boundaries() -> None:
    """HTTP 200 SSE 流内推送上游 error 事件或 Responses incomplete 事件时准确分类，绝不放行半截输出。"""
    clock = FakeClock()
    calls = 0

    def retryable_error_urlopen(_req: Any, *, timeout: float) -> SSEResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            return SSEResponse(clock, [
                (0.1, sse_data({"error": {"code": 503, "message": "upstream overloaded unit-sse-secret-key"}})),
            ])
        return SSEResponse(clock, [
            (0.1, sse_data({"id": "ok-2", "choices": [{"index": 0, "delta": {"content": '{"ok":2}'}, "finish_reason": "stop"}]})),
            (0.0, sse_data("[DONE]")),
        ])

    client = OpenAICompatibleAgentClient(config=make_config(retry_attempts=2), urlopen=retryable_error_urlopen, monotonic_fn=clock)
    res = client.complete([], trace_id="sse-err-retry", timeout_seconds=5)
    assert res == '{"ok":2}' and calls == 2
    diag = completion_diagnostics(res)
    assert diag["attempts"][0]["failure_reason"] == "retryable_http_status"
    assert "unit-sse-secret-key" not in json.dumps(diag, ensure_ascii=False)

    # Responses 流式返回 response.incomplete 时保留 max_output_tokens 诊断并抛 LLMResponseFormatError。
    incomplete_client = OpenAICompatibleAgentClient(
        config=make_config(provider="opencode_go", base_url=OPENCODE_GO_BASE_URL, api_protocol="responses", retry_attempts=1),
        urlopen=lambda *_a, **_kw: SSEResponse(clock, [
            (0.1, sse_data({
                "type": "response.incomplete",
                "response": {
                    "id": "resp_inc",
                    "object": "response",
                    "status": "incomplete",
                    "incomplete_details": {"reason": "max_output_tokens"},
                    "output": [{
                        "type": "message",
                        "role": "assistant",
                        "status": "incomplete",
                        "content": [{"type": "output_text", "text": '{"partial":'}],
                    }],
                },
            }, event="response.incomplete")),
        ]),
        monotonic_fn=clock,
    )
    with pytest.raises(LLMResponseFormatError, match="not completed") as inc_exc:
        incomplete_client.complete([], trace_id="sse-resp-inc", timeout_seconds=5)
    inc_attempt = completion_diagnostics(inc_exc.value)["attempts"][0]
    assert inc_attempt["response_status"] == "incomplete"
    assert inc_attempt["incomplete_reason"] == "max_output_tokens"

