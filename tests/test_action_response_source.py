"""逐次返回值的来源必须贯穿拒绝、反馈、下一上下文与持久恢复，不改变执行合同。"""

from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
import json
from uuid import UUID
from threading import Barrier

import pytest

from mahjong_agent_runtime import AgentAction, AgentRuntime, InMemoryAgentStore, InMemoryTraceRecorder, SQLiteAgentStore, ToolCall, UserMessage
from mahjong_agent_runtime.budget import TokenBudget
from mahjong_agent_runtime.domains.context_builders import output_contract
from mahjong_agent_runtime.domains.context_builders.tool_results import compact_tool_payload
from mahjong_agent_runtime.llm import (
    AgentLLMConfig, LLMCompletionText, OpenAICompatibleAgentClient, compact_model_response_source,
    completion_diagnostics, model_response_source, validate_model_response_source,
)
from mahjong_agent_runtime.models import now, using_clock
from mahjong_agent_runtime.responses_api import parse_responses_output
from mahjong_agent_runtime.services.run_state_service import AgentRunStateManager


def _id(prefix, number):
    return prefix + UUID(int=number).hex


def _diagnostics(raw="", number=1):
    return {"schema_version": 1, "call_id": _id("llm_call_", number), "route": "primary",
        "provider": "DIAGNOSTIC_PRIVATE_CANARY", "request": {"max_tokens": 16384},
        "reasoning_content": "DIAGNOSTIC_PRIVATE_CANARY", "authorization": "DIAGNOSTIC_PRIVATE_CANARY",
        "attempts": [{"attempt_id": _id("llm_attempt_", number), "attempt_index": 1,
            "http_status": 200, "body_complete": True, "response_json_parsed": True, "choice_count": 1,
            "finish_reason": "stop", "content": {"present": True, "kind": "string", "length": len(raw),
                "empty": raw == "", "whitespace_only": bool(raw) and not raw.strip()}}]}


def _text(raw="", number=1):
    return LLMCompletionText(raw, _diagnostics(raw, number))


def _fallback_diagnostics(returned, number=1, *, queued_failure=False):
    primary = _diagnostics(number=number)
    primary["error_type"] = "TimeoutError"
    if queued_failure:
        primary["attempts"] = []
    else:
        primary["attempts"][0].update(body_complete=False, response_json_parsed=False, error_type="TimeoutError")
    return {"schema_version": 1, "call_id": primary["call_id"], "route": "fallback",
            "primary": primary, "fallback": returned}


def _source(raw):
    return model_response_source(raw, trace_id="source-trace", step_index=1)


def _valid(source, raw, **kwargs):
    return validate_model_response_source(source, raw_response=raw, trace_id="source-trace", step_index=1, **kwargs)


def _waiting():
    return json.dumps(AgentAction(goal="询问当前未知条件", objective_status="waiting_user",
        reasoning_summary="等待客户提供玩法", reply_to_user="想打什么玩法？",
        stop_reason={"can_stop": True, "why": "缺少玩法", "pending_work": [], "depends_on_tool_results": False}).to_dict(), ensure_ascii=False)


@pytest.fixture(params=["memory", "sqlite"])
def store(request, tmp_path):
    current = InMemoryAgentStore() if request.param == "memory" else SQLiteAgentStore(tmp_path / "source.sqlite3")
    yield current
    if isinstance(current, SQLiteAgentStore):
        current._connection.close()


def test_source_has_only_safe_identity_and_hash_without_full_diagnostics():
    raw = _text()
    source = _source(raw)
    assert source == {"schema_version": 1, "trace_id": "source-trace", "step_index": 1,
        "raw_response_sha256": hashlib.sha256(b"").hexdigest(), "call_id": _id("llm_call_", 1),
        "terminal_attempt_id": _id("llm_attempt_", 1), "route": "primary", "response_route": [],
        "http_response_complete": True}
    assert _valid(source, raw) and _valid(source, "", diagnostics=completion_diagnostics(raw), require_http=True)
    assert "CANARY" not in json.dumps(source)


@pytest.mark.parametrize("raw", ["not-json", " \n\t", "答复"])
def test_source_validates_exact_nonempty_text_and_rejects_modified_content(raw):
    response = _text(raw)
    source = _source(response)
    assert _valid(source, raw, diagnostics=completion_diagnostics(response))
    assert not _valid(source, raw + "changed", diagnostics=completion_diagnostics(response))
    assert not validate_model_response_source(source, raw_response=response, trace_id="different", step_index=1)
    assert not validate_model_response_source(source, raw_response=response, trace_id="source-trace", step_index=2)


def test_plain_static_text_has_text_identity_but_no_http_provenance():
    source = _source("not-json")
    assert source["call_id"] is None and source["terminal_attempt_id"] is None
    assert source["route"] is None and source["response_route"] is None and not source["http_response_complete"]
    assert _valid(source, "not-json")
    assert not _valid(source, "not-json", require_http=True)
    assert not _valid(_source(""), "")
    assert not _valid(_source(_text()), "", diagnostics={})


@pytest.mark.parametrize("fault", ["call_id", "attempt_id", "attempt_index", "duplicate_attempt", "http_status",
    "body_complete", "response_json_parsed", "content_length", "content_missing", "content_null", "content_empty_type",
    "terminal_error", "schema_bool", "length_bool"])
@pytest.mark.parametrize("raw", ["", "not-json"])
def test_incomplete_or_inconsistent_diagnostics_never_upgrade_to_http_source(fault, raw):
    diag = _diagnostics(raw)
    attempt = diag["attempts"][0]
    if fault == "call_id": diag["call_id"] = "diagnostic-only-main"
    elif fault == "attempt_id": attempt["attempt_id"] = "diagnostic-only-attempt"
    elif fault == "attempt_index": attempt["attempt_index"] = True
    elif fault == "duplicate_attempt":
        diag["attempts"].append(deepcopy(attempt)); diag["attempts"][-1]["attempt_index"] = 2
    elif fault == "http_status": attempt["http_status"] = 500
    elif fault in {"body_complete", "response_json_parsed"}: attempt[fault] = False
    elif fault == "content_length": attempt["content"]["length"] = len(raw) + 1
    elif fault == "content_missing": attempt["content"]["present"] = False
    elif fault == "content_null": attempt["content"] = {"present": True, "kind": "null", "length": None, "empty": None, "whitespace_only": None}
    elif fault == "content_empty_type": attempt["content"]["empty"] = int(raw == "")
    elif fault == "terminal_error": attempt["error_type"] = "TimeoutError"
    elif fault == "schema_bool": diag["schema_version"] = True
    elif fault == "length_bool": attempt["content"]["length"] = False
    response = LLMCompletionText(raw, diag)
    assert _source(response)["http_response_complete"] is False
    assert not _valid(_source(response), response)


@pytest.mark.parametrize("field,value", [
    ("api", None), ("choice_count", 1), ("output_count", True),
    ("response_status", "incomplete"), ("incomplete_reason", "max_output_tokens"), ("refusal_count", 1),
])
def test_responses_source_requires_native_completed_output_evidence(field, value):
    """原生 Responses 空正文需要确切的完成证据，不能退化成聊天接口的选择项。"""
    parsed = parse_responses_output({
        "object": "response", "status": "completed", "output": [{
            "type": "message", "role": "assistant", "status": "completed", "phase": "final_answer",
            "content": [{"type": "output_text", "text": ""}],
        }],
    })
    diag = _diagnostics()
    attempt = diag["attempts"][0]
    attempt.update(parsed.diagnostics)
    result = LLMCompletionText(parsed.text, diag)
    assert parsed.error is None and result == "" and _valid(_source(result), result, require_http=True)

    attempt[field] = value
    tampered = LLMCompletionText(parsed.text, diag)
    assert not _source(tampered)["http_response_complete"]
    assert not _valid(_source(tampered), tampered)


def test_retry_uses_only_last_complete_successful_attempt():
    diag = _diagnostics()
    first = diag["attempts"][0]
    first.update(body_complete=False, response_json_parsed=False, error_type="TimeoutError")
    second = _diagnostics(number=2)["attempts"][0]
    second["attempt_index"] = 2
    diag["attempts"].append(second)
    response = LLMCompletionText("", diag)
    assert _source(response)["terminal_attempt_id"] == _id("llm_attempt_", 2)
    assert _valid(_source(response), response)
    diag["attempts"][-1]["error_type"] = "TimeoutError"
    bad = LLMCompletionText("", diag)
    assert not _valid(_source(bad), bad)


def test_fallback_source_binds_actual_returning_leaf_not_failed_primary():
    leaf = _diagnostics(number=2)
    diag = _fallback_diagnostics(leaf)
    response = LLMCompletionText("", diag)
    source = _source(response)
    assert source["call_id"] == _id("llm_call_", 2) and source["terminal_attempt_id"] == _id("llm_attempt_", 2)
    assert source["route"] == "fallback" and source["response_route"] == ["fallback"]
    assert _valid(source, response)
    diag["fallback"] = _diagnostics("not-empty", number=2)
    mismatch = LLMCompletionText("", diag)
    assert not _valid(_source(mismatch), mismatch)
    diag["fallback"] = {}
    unknown = LLMCompletionText("", diag)
    assert not _valid(_source(unknown), unknown)


@pytest.mark.parametrize("fault", ["no_primary", "outer_id_mismatch", "successful_primary", "primary_schema",
    "primary_route", "leaf_reuses_call_id", "leaf_reuses_attempt_id", "failed_wrapper", "malformed_attempts"])
def test_fallback_requires_exact_failed_primary_provenance_and_distinct_returning_identity(fault):
    diag = _fallback_diagnostics(_diagnostics(number=2))
    if fault == "no_primary": del diag["primary"]
    elif fault == "outer_id_mismatch": diag["call_id"] = _id("llm_call_", 9)
    elif fault == "successful_primary": diag["primary"] = _diagnostics(number=1)
    elif fault == "primary_schema": diag["primary"]["schema_version"] = True
    elif fault == "primary_route": diag["primary"]["route"] = "fallback"
    elif fault == "leaf_reuses_call_id": diag["fallback"]["call_id"] = diag["call_id"]
    elif fault == "leaf_reuses_attempt_id": diag["fallback"]["attempts"][0]["attempt_id"] = diag["primary"]["attempts"][0]["attempt_id"]
    elif fault == "failed_wrapper": diag["error_type"] = "RuntimeError"
    elif fault == "malformed_attempts": diag["primary"]["attempts"] = None
    response = LLMCompletionText("", diag)
    assert not _source(response)["http_response_complete"]
    assert not _valid(_source(response), response)


def test_queued_primary_failure_without_http_attempt_can_have_valid_fallback():
    response = LLMCompletionText("", _fallback_diagnostics(_diagnostics(number=2), queued_failure=True))
    assert _valid(_source(response), response)
    assert _source(response)["call_id"] == _id("llm_call_", 2)


def test_nested_fallback_checks_every_primary_binding_and_identity():
    diag = _fallback_diagnostics(_fallback_diagnostics(_diagnostics(number=3), number=2), number=1)
    response = LLMCompletionText("", diag)
    assert _source(response)["response_route"] == ["fallback", "fallback"]
    assert _source(response)["call_id"] == _id("llm_call_", 3) and _valid(_source(response), response)
    for fault in ("no_inner_failure", "inner_outer_mismatch", "inner_call_reused", "inner_attempt_reused"):
        broken = deepcopy(diag)
        if fault == "no_inner_failure": del broken["fallback"]["primary"]["error_type"]
        elif fault == "inner_outer_mismatch": broken["fallback"]["primary"]["call_id"] = _id("llm_call_", 99)
        elif fault == "inner_call_reused":
            broken["fallback"]["call_id"] = broken["call_id"]
            broken["fallback"]["primary"]["call_id"] = broken["call_id"]
        else:
            broken["fallback"]["primary"]["attempts"][0]["attempt_id"] = broken["primary"]["attempts"][0]["attempt_id"]
        invalid = LLMCompletionText("", broken)
        assert not _valid(_source(invalid), invalid)


def test_source_compaction_is_allowlisted_detached_and_rejects_malformed_identity():
    source = _source(_text())
    polluted = {**source, "raw_response": "PRIVATE_RAW", "reasoning_content": "PRIVATE_REASONING",
                "completion_diagnostics": {"authorization": "PRIVATE_AUTH"}}
    compacted = compact_tool_payload({"response_source": polluted})["response_source"]
    assert compacted == source and "PRIVATE_" not in json.dumps(compacted)
    compacted["response_route"].append("fallback")
    assert source["response_route"] == []
    assert not _valid(polluted, _text())
    for key, value in (("schema_version", True), ("step_index", True), ("route", []), ("call_id", "PRIVATE_AUTH"),
                       ("raw_response_sha256", "PRIVATE_RAW"), ("http_response_complete", 1)):
        assert compact_model_response_source({**source, key: value}) is None


class HTTPResponse:
    status = 200
    headers = {}

    def __init__(self, raw):
        self.body = json.dumps({"model": "test-model", "choices": [{"finish_reason": "stop",
            "message": {"content": raw, "reasoning_content": "PRIVATE_HTTP_REASONING"}}]}).encode()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return self.body


def _http_client(urlopen):
    return OpenAICompatibleAgentClient(config=AgentLLMConfig(api_key="private-test-auth", model="test-model",
        base_url="https://unreachable.invalid", provider="deepseek", retry_attempts=1, max_concurrency=2), urlopen=urlopen)


def test_real_http_parse_result_has_source_before_action_parsing_without_retry():
    calls = []
    client = _http_client(lambda request, **kwargs: calls.append(request) or HTTPResponse(""))
    raw = client.complete([{"role": "user", "content": "only-test"}], trace_id="source-trace", timeout_seconds=3)
    source = _source(raw)
    assert raw == "" and source["http_response_complete"] and _valid(source, raw)
    assert len(calls) == 1 and client.concurrency_metrics()["http_retries"] == 0
    assert "PRIVATE_HTTP_REASONING" not in json.dumps(source)
    assert "private-test-auth" not in json.dumps(source)


@pytest.mark.parametrize("queue_failure", [False, True])
def test_real_client_fallback_wrapper_produces_valid_returning_leaf_source(queue_failure):
    def primary_failure(*args, **kwargs):
        raise TimeoutError("synthetic primary transport timeout")

    primary = _http_client(primary_failure)
    primary.fallback_client = _http_client(lambda *args, **kwargs: HTTPResponse(""))
    if queue_failure:
        class UnavailableSlot:
            def acquire(self, **kwargs):
                return False
        primary._concurrency_gate = UnavailableSlot()
    raw = primary.complete([{"role": "user", "content": "fallback-test"}], trace_id="source-trace", timeout_seconds=3)
    diagnostics = completion_diagnostics(raw)
    source = _source(raw)
    assert source["route"] == "fallback" and source["response_route"] == ["fallback"]
    assert diagnostics["primary"]["call_id"] == diagnostics["call_id"]
    assert diagnostics["primary"]["error_type"]
    assert source["call_id"] == diagnostics["fallback"]["call_id"] != diagnostics["call_id"]
    assert _valid(source, raw)
    if queue_failure:
        assert diagnostics["primary"]["attempts"] == []


def test_shared_client_concurrent_completions_never_borrow_other_response_identity():
    barrier = Barrier(2)

    def urlopen(request, **kwargs):
        marker = json.loads(request.data)["messages"][0]["content"]
        barrier.wait(timeout=3)
        return HTTPResponse("" if marker == "empty" else "not-json")

    client = _http_client(urlopen)

    def call(marker):
        trace_id = "source-" + marker
        raw = client.complete([{"role": "user", "content": marker}], trace_id=trace_id, timeout_seconds=5)
        source = model_response_source(raw, trace_id=trace_id, step_index=1)
        assert validate_model_response_source(source, raw_response=raw, trace_id=trace_id, step_index=1)
        return raw, source

    with ThreadPoolExecutor(max_workers=2) as pool:
        result = list(pool.map(call, ("empty", "nonempty")))
    assert [str(raw) for raw, _ in result] == ["", "not-json"]
    assert len({source["call_id"] for _, source in result}) == 2
    assert len({source["terminal_attempt_id"] for _, source in result}) == 2
    assert result[0][1]["raw_response_sha256"] != result[1][1]["raw_response_sha256"]


class RecordingClient:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.contexts = []
        self.messages = []

    def complete(self, messages, **kwargs):
        self.contexts.append(json.loads(messages[-1]["content"]))
        self.messages.append(deepcopy(messages))
        return self.outputs.pop(0)


def test_model_step_preserves_return_object_and_observation_sources_are_independent(store):
    raw = _text()
    trace = InMemoryTraceRecorder()
    runtime = AgentRuntime(store=store, llm_client=RecordingClient([raw]), trace_recorder=trace)
    message = UserMessage(conversation_id="source-chat", sender_id="customer", sender_name="客户", text="帮我看看")
    step = runtime.action_processor.call_agent_action(message, trace_id="source-trace", built_messages=[{"role": "user", "content": "{}"}],
        step_index=1, budget=TokenBudget(max_tokens_per_call=64000), run_id="source-run", run_version=0)
    assert step.raw_response is raw and step.errors
    feedback = runtime.action_processor.record_action_contract_feedback(message, trace_id="source-trace", raw_response=step.raw_response,
        errors=step.errors, step_index=1)[0]
    expected = _source(raw)
    assert all(event.content["response_source"] == expected for event in trace.events if event.step in {"llm_response", "action_contract_error"})
    assert next(event.content for event in trace.events if event.step == "contract_error_feedback")["result"]["response_source"] == expected
    feedback.result["response_source"]["call_id"] = _id("llm_call_", 99)
    assert all(event.content["response_source"] == expected for event in trace.events if event.step in {"llm_response", "action_contract_error"})
    assert next(event.content for event in trace.events if event.step == "contract_error_feedback")["result"]["response_source"] == expected


def test_consecutive_empty_responses_keep_distinct_exact_sources_through_real_runtime(store):
    trace = InMemoryTraceRecorder()
    client = RecordingClient([_text(number=1), _text(number=2), _text(_waiting(), number=3)])
    runtime = AgentRuntime(store=store, llm_client=client, trace_recorder=trace)
    result = runtime.handle_user_message(UserMessage(conversation_id="source-chat", sender_id="customer", sender_name="客户",
        text="帮我看看", message_id="source-input"), trace_id="source-trace")
    assert result.status == "waiting_user" and len(client.contexts) == 3
    responses = [event.content for event in trace.events if event.step == "llm_response"]
    errors = [event.content for event in trace.events if event.step == "action_contract_error"]
    feedback = [event.content for event in trace.events if event.step == "contract_error_feedback"]
    assert len(errors) == len(feedback) == 2
    for index in range(2):
        source = responses[index]["response_source"]
        assert errors[index]["response_source"] == feedback[index]["result"]["response_source"] == source
        assert validate_model_response_source(source, raw_response="", trace_id="source-trace", step_index=index + 1,
            diagnostics=responses[index]["completion_diagnostics"])
        matching = [item for item in client.contexts[index + 1]["turn_tool_evidence"]
                    if item["name"] == "agent_action_contract" and item["result"]["response_source"] == source]
        assert len(matching) == 1
    assert errors[0]["errors"] == errors[1]["errors"]
    assert errors[0]["response_source"]["raw_response_sha256"] == errors[1]["response_source"]["raw_response_sha256"]
    assert errors[0]["response_source"]["call_id"] != errors[1]["response_source"]["call_id"]
    assert "DIAGNOSTIC_PRIVATE_CANARY" not in json.dumps(client.contexts)
    assert not store.games and not store.invite_drafts and not store.outbound_message_drafts
    turns = [turn.to_dict() for turn in store.recent_turns("source-chat", limit=100)]
    assert "DIAGNOSTIC_PRIVATE_CANARY" not in json.dumps(turns)


def test_completed_plan_only_response_requests_full_action_without_executing_the_plan(store):
    message = UserMessage(conversation_id="action-envelope", sender_id="customer", sender_name="客户",
        text="七点以后带朋友打杭州麻将，帮我组一桌吧，打到十点左右。", message_id="envelope-input")
    plan_only = {
        "goal": "按原话处理组局委托",
        "objective_status": "needs_tool",
        "reasoning_summary": "先查现成桌，再核对人数。",
        "objective_state": {"missing_facts": ["实际同行人数"]},
        "objective_plan": [{"step_id": "s1", "title": "查现成桌", "status": "pending", "tool": "search_current_games"},
                           {"step_id": "s2", "title": "建候选桌", "status": "pending", "tool": "create_game"}],
    }
    raw = _text(json.dumps(plan_only, ensure_ascii=False), number=4)
    repeated = _text(json.dumps({**plan_only, "reply_scope": {"requested_information": "能否组到"}}, ensure_ascii=False),
        number=5)
    valid = json.loads(_waiting())
    valid["reply_to_user"] = "你们一共几个人？"
    valid["reasoning_summary"] = "核实同行人数后再安排。"
    valid["stop_reason"]["why"] = "需要核实同行人数"
    client = RecordingClient([raw, repeated, _text(json.dumps(valid, ensure_ascii=False), number=6)])
    trace = InMemoryTraceRecorder()
    result = AgentRuntime(store=store, llm_client=client, trace_recorder=trace).handle_user_message(message,
        trace_id="source-trace")

    assert result.status == "waiting_user"
    assert result.final_reply == "你们一共几个人？"
    assert len(client.messages) == 3
    assert client.messages[0][0] == client.messages[1][0] == client.messages[2][0]
    for request in client.messages[1:]:
        prompt = next(item["content"] for item in request if item["content"].startswith("【补齐主模型动作】"))
        shape, _ = json.JSONDecoder().raw_decode(prompt[prompt.index('{"goal"'):])
        assert shape.keys() == set(output_contract()["required_keys"])
        assert shape["stop_reason"].keys() == {
            key for key, description in output_contract()["stop_reason_contract"].items()
            if description.startswith("required ")
        }
        assert request[-1]["role"] == "user"
    assert all(not item["content"].startswith("【补齐主模型动作】") for item in client.messages[0])
    rejected = [event.content for event in trace.events if event.step == "action_contract_error"]
    hints = [event.content for event in trace.events if event.step == "agent_action_envelope_retry_prompt"]
    assert [(row["step_index"], row["rejected_response_source"]) for row in hints] == [
        (idx + 1, row["response_source"]) for idx, row in enumerate(rejected, start=1)
    ]
    assert [row["response_source"] for row in rejected] == [
        model_response_source(value, trace_id="source-trace", step_index=idx)
        for idx, value in enumerate((raw, repeated), start=1)
    ]
    assert not store.games and not store.invite_drafts and not store.outbound_message_drafts
    assert not [event for event in trace.events if event.step == "tool_called"]


@pytest.mark.parametrize("qualifying_http", [False, True])
def test_action_envelope_hint_requires_complete_http_and_the_missing_execution_fields(store, qualifying_http):
    if qualifying_http:
        partial = json.loads(_waiting())
        partial.pop("reply_to_user")
        rejected = _text(json.dumps(partial, ensure_ascii=False))
    else:
        rejected = '{"goal":"组局","objective_status":"needs_tool","reasoning_summary":"先查"}'
    client = RecordingClient([rejected, _text(_waiting(), number=2)])
    trace = InMemoryTraceRecorder()
    message = UserMessage(conversation_id="action-envelope-negative", sender_id="customer", sender_name="客户", text="帮我看看")
    result = AgentRuntime(store=store, llm_client=client, trace_recorder=trace).handle_user_message(message,
        trace_id="source-trace")

    assert result.status == "waiting_user"
    assert any(event.step == "action_contract_error" for event in trace.events)
    assert not any(event.step == "agent_action_envelope_retry_prompt" for event in trace.events)
    assert not any(item["content"].startswith("【补齐主模型动作】") for item in client.messages[1])


@pytest.mark.parametrize("complete_http", [True, False])
def test_v6_0402_contract_hint_precedes_loop_abort_without_inventing_an_action(store, complete_http):
    """完整正文的空调用和重复键都能在现有重试内重写，原用户权限和业务状态不变。"""
    message = UserMessage(conversation_id="v6-action-envelope", sender_id="customer", sender_name="顾客",
        text="老板，一底到三底都行，你帮我组一桌吧。我七点四十能到。", message_id="v6-exact-input")
    expected = json.loads(_waiting())
    expected["reply_to_user"] = "你想打哪种麻将？"
    without_call = json.dumps({
        **expected, "objective_status": "needs_tool", "reply_to_user": "",
        "stop_reason": {"can_stop": False, "why": "还没有查局", "pending_work": ["查现成桌"],
                        "depends_on_tool_results": True},
    }, ensure_ascii=False)
    terminal = json.dumps(expected, ensure_ascii=False)
    duplicate = terminal[:-1] + ',"objective_state":{"active_game_id":null,"active_game_id":null}}'
    responses = [without_call, duplicate]
    if complete_http:
        responses = [_text(raw, number=index) for index, raw in enumerate(responses, start=4)]
    client = RecordingClient([*responses, _text(terminal, number=6)])
    trace = InMemoryTraceRecorder()
    result = AgentRuntime(store=store, llm_client=client, trace_recorder=trace).handle_user_message(
        message, trace_id="source-trace",
    )

    assert result.status == "waiting_user" and result.final_reply == "你想打哪种麻将？"
    assert len(client.messages) == 3
    rejected = [event.content for event in trace.events if event.step == "action_contract_error"]
    assert [row["errors"] for row in rejected] == [
        ["needs_tool requires at least one tool_call"], ["response is not valid JSON: duplicate JSON key: active_game_id"],
    ]
    hints = [event.content for event in trace.events if event.step == "agent_action_envelope_retry_prompt"]
    assert [(hint["step_index"], hint["rejected_response_source"]) for hint in hints] == (
        [(step + 1, rejected[step - 1]["response_source"]) for step in (1, 2)] if complete_http else []
    )
    for request in client.messages[1:]:
        guidance = [item["content"] for item in request if item["content"].startswith("【补齐主模型动作】")]
        assert bool(guidance) is complete_http
        if guidance:
            assert "每个 JSON 对象内同名键只写一次" in guidance[0]
    assert not store.games and not store.room_reservations and not store.invite_drafts
    assert not any(event.step == "tool_called" for event in trace.events)


@pytest.mark.parametrize("case", [
    "truthful", "wrong_seats", "wrong_bare_seats", "no_http", "unseen_scope", "current_call",
    "multiple_same_scope", "multiple_mixed_scopes",
])
def test_v6_0402_stale_scope_guidance_uses_only_an_executed_receipt_and_keeps_reply_review(store, case):
    """实际查局后仍须生成合法终态，不能靠旧调用绑定或错误座位话术放行。"""
    at = datetime.fromisoformat("2026-11-26T09:09:30+08:00")
    message = UserMessage(conversation_id="v6-0402-scope", sender_id="customer", sender_name="顾客",
        text="老板，红中那桌还在凑吗？底2到3都能打。", message_id="v6-0402-source", sent_at=at)
    correct = "还在凑呢，红中底2～3元，现在一缺三，人齐就开。"
    wrong = "三缺一，你打吗？" if case == "wrong_bare_seats" else "还在凑呢，红中底2～3元，现在三缺一，你打吗？"
    scope_id = "lookup_unknown" if case == "unseen_scope" else "lookup_table"
    game_assertion = {"field": "game_type", "value": "red_center_mahjong", "role": "current",
                      "source_message_id": message.message_id, "scope": {"call_id": scope_id}}
    stake_assertion = {"field": "stake_range", "value": {"min": 2, "max": 3}, "role": "condition",
                       "source_message_id": message.message_id}
    lookup = ToolCall("search_current_games", {"lookup_scope": "specific_table", "requirement": {
        "game_type": "red_center_mahjong", "start_time_kind": "asap_when_full"}}, "核对余位", call_id="lookup_table")
    look = AgentAction(goal="查原桌还缺几人", objective_status="needs_tool", reasoning_summary="先查实",
        objective_state={"fact_assertions": [game_assertion | {"scope": {"call_id": "lookup_table"}}, stake_assertion]},
        tool_calls=[lookup], stop_reason={"can_stop": False, "why": "要查实际余位", "pending_work": ["查询当前局况"],
                                         "depends_on_tool_results": True})
    terminal = AgentAction(goal=look.goal, objective_status="completed", reasoning_summary="按查局结果回复",
        objective_state={"fact_assertions": [stake_assertion]}, reply_to_user=correct,
        stop_reason={"can_stop": True, "why": "实际查询已完成", "pending_work": [], "depends_on_tool_results": False}).to_dict()
    stale = terminal | {"reply_to_user": "还在凑，红中桌现在1缺3，底2～3元，人齐就开。",
                        "objective_state": {"fact_assertions": [game_assertion, stake_assertion]}}
    if case in {"multiple_same_scope", "multiple_mixed_scopes"}:
        extra_scope_id = "lookup_unknown" if case == "multiple_mixed_scopes" else "lookup_table"
        stale["objective_state"]["fact_assertions"].append(stake_assertion | {"scope": {"call_id": extra_scope_id}})
    if case == "current_call":
        stale["tool_calls"] = [ToolCall(lookup.name, lookup.arguments, "重查余位", call_id="new_lookup").to_dict()]
    raw_rejected = json.dumps(stale, ensure_ascii=False)
    rejected = raw_rejected if case == "no_http" else _text(raw_rejected, number=2)
    outputs = [_text(json.dumps(look.to_dict(), ensure_ascii=False), number=1), rejected]
    reviews = [(correct, True)]
    if case in {"wrong_seats", "wrong_bare_seats"}:
        outputs.append(_text(json.dumps(terminal | {"objective_status": "waiting_user", "reply_to_user": wrong},
                                        ensure_ascii=False), number=3))
        reviews.insert(0, (wrong, case == "wrong_bare_seats"))
    outputs.append(_text(json.dumps(terminal, ensure_ascii=False), number=4))
    review_outputs = []
    for draft, approved in reviews:
        violations = [] if approved else ["semantic_contradiction"]
        reasoning = "同意发送" if approved else "真实回执还差三人"
        review_outputs.append(json.dumps({"approved": approved, "needs_human": False, "violations": violations,
            "reasoning_summary": reasoning, "item_reviews": [{"item_id": "reply_to_user", "approved": approved,
                "violations": violations, "reasoning_summary": reasoning, "suggested_safe_text": draft if approved else correct,
                "follow_up_commitments": []}]}, ensure_ascii=False))
    reviewer = RecordingClient(review_outputs)
    client, trace = RecordingClient(outputs), InMemoryTraceRecorder()
    runtime = AgentRuntime(store=store, llm_client=client, trace_recorder=trace, reply_self_review_enabled=True,
                           reply_self_review_client=reviewer)
    with using_clock(lambda: at):
        game, _ = store.create_game(conversation_id="v6-red-center-organizer", requirement={"game_type": "red_center_mahjong", "stake_range": {"min": 2, "max": 3},
                         "start_time_kind": "asap_when_full"}, trace_id="seed-table", known_players=[{"customer_id": "host", "display_name": "牌友"}], registered_by_customer_id="host")
        result = runtime.handle_user_message(message, trace_id="source-trace")

    assert result.final_reply == correct and result.status == "completed"
    assert len(client.messages) == len(outputs)
    assert len(reviewer.messages) == len(reviews)
    receipt, = [row for row in result.tool_results if row.name == "search_current_games"]
    assert receipt.called and receipt.allowed and receipt.call_id == lookup.call_id
    assert [(row["game"]["game_id"], row["game"]["seat_summary"]["remaining_seats"])
            for row in receipt.result["matches"]] == [(game.game_id, 3)]
    assert set(store.games) == {game.game_id} and store.require_game(game.game_id).remaining_seats() == 3
    assert not store.invite_drafts and not store.room_reservations
    errors = [event.content for event in trace.events if event.step == "action_contract_error"]
    assert len(errors) == 1 and any("must reference exactly one" in reason for reason in errors[0]["errors"])
    hinted = case in {"truthful", "wrong_seats", "wrong_bare_seats", "multiple_same_scope"}
    hints = [event.content for event in trace.events if event.step == "agent_action_stale_fact_scope_retry_prompt"]
    guidance = [item["content"] for item in client.messages[2] if item["content"].startswith("【修正终态的旧工具绑定】")]
    if hinted:
        assert hints == [{"step_index": 3, "historical_call_id": lookup.call_id,
                          "rejected_response_source": errors[0]["response_source"]}]
        assert "只省略带该旧 scope.call_id" in guidance[0] and "turn_tool_evidence 的成功回执" in guidance[0]
    else:
        assert not hints and not guidance
    tool_calls = [event.content["call"]["call_id"] for event in trace.events if event.step == "tool_called"]
    assert tool_calls == [lookup.call_id]
    if case in {"wrong_seats", "wrong_bare_seats"}:
        reviewed_item, = json.loads(reviewer.messages[0][-1]["content"])["review_items"]
        assert reviewed_item["text"] == wrong and reviewed_item["seat_claim_evidence"][0]["remaining_seats"] == 3
        expected_error = "semantic_contradiction" if case == "wrong_seats" else "seat_count.current_table_mismatch"
        assert any(expected_error in json.dumps(item.result) and not item.result.get("approved")
                   for item in result.tool_results if item.name == "customer_visible_content_review")


@pytest.mark.parametrize(("mode", "hint_steps"), [
    ("actual_read", [2, 3]),
    ("denied_write", [2, 3]),
    ("partial_initial", []),
    ("untrusted_initial", []),
    ("untrusted_partial", [2]),
])
def test_v4_0038_retains_action_contract_hint_only_for_same_trace_http_recovery(store, mode, hint_steps):
    message = UserMessage(conversation_id="v4-action-envelope", sender_id="guest", sender_name="顾客",
        text="老板 那就帮我组一桌吧 杭州麻将一点底 我八点以后到", message_id="v4-exact-input")
    plan = {"goal": "按八点以后查一点底杭麻", "objective_status": "needs_tool",
            "reasoning_summary": "先查现成桌再承接组局",
            "objective_plan": [{"step_id": "lookup", "title": "查杭麻", "status": "pending",
                                "tool": "search_current_games"}]}
    restored = {**plan, "reply_to_user": "", "needs_human": False,
        "stop_reason": {"can_stop": False, "why": "还没有查局", "pending_work": ["查现成桌"],
                        "depends_on_tool_results": True}}
    initial_text = json.dumps(plan, ensure_ascii=False)
    restored_text = json.dumps(restored, ensure_ascii=False)
    initial = initial_text if mode == "untrusted_initial" else _text(initial_text, number=4)
    partial = restored_text if mode == "untrusted_partial" else _text(restored_text, number=5)
    outputs = [partial] if mode == "partial_initial" else [initial, partial]
    write_authority = RecordingClient(['{"scope":"inquire","customer_ref":1,"shop_offer_ref":null}'])
    if mode in {"actual_read", "denied_write"}:
        terms = {"game_type": "hangzhou_mahjong", "stake": 1}
        if mode == "actual_read":
            tool = ToolCall("search_current_games", {"requirement": terms}, "按顾客档位查客席", call_id="lookup")
        else:
            tool = ToolCall("create_game", {"requirement": terms | {"start_time_kind": "asap_when_full"}, "known_players": [{"customer_id": "guest", "display_name": "顾客"}]}, "申请组局", call_id="create")
        corrected = AgentAction(goal=plan["goal"], objective_status="needs_tool", reasoning_summary="提交实际工具",
            tool_calls=[tool], stop_reason=restored["stop_reason"])
        outputs.append(_text(json.dumps(corrected.to_dict(), ensure_ascii=False), number=6))
    terminal = json.loads(_waiting())
    terminal["reply_to_user"] = "你八点以后到，想定几点开？"
    outputs.append(_text(json.dumps(terminal, ensure_ascii=False), number=7))
    client = RecordingClient(outputs)
    trace = InMemoryTraceRecorder()
    result = AgentRuntime(store=store, llm_client=client, trace_recorder=trace,
        creation_authorization_client=write_authority).handle_user_message(message, trace_id="source-trace")

    hints = [event.content for event in trace.events if event.step == "agent_action_envelope_retry_prompt"]
    assert [row["step_index"] for row in hints] == hint_steps
    assert len(client.messages) == len(outputs), [event.content["errors"] for event in trace.events
        if event.step == "action_contract_error"]
    for step, request in enumerate(client.messages, start=1):
        attached = [item["content"] for item in request if item["content"].startswith("【补齐主模型动作】")]
        assert bool(attached) == (step in hint_steps)
        if attached:
            assert attached[0].index('"tool_calls"') < attached[0].index('"objective_plan"')
    assert result.status == "waiting_user" and not store.games and not store.invite_drafts and not store.room_reservations
    tool_attempts = [event.content for event in trace.events if event.step == "tool_called"]
    if mode in {"actual_read", "denied_write"}:
        assert hints[1]["rejected_response_source"] == model_response_source(partial, trace_id="source-trace", step_index=2)
        assert hints[1]["initial_rejected_response_source"] == hints[0]["rejected_response_source"] == (
            model_response_source(initial, trace_id="source-trace", step_index=1)
        )
        attempt, = tool_attempts
        assert attempt["step_index"] == 3
        executed, = [item for item in result.tool_results if item.name == attempt["call"]["name"]]
        assert executed.called is executed.allowed is (mode == "actual_read")
        assert len(write_authority.messages) == (1 if mode == "denied_write" else 0)
    else:
        assert not tool_attempts and not write_authority.messages


def test_source_survives_post_rejection_checkpoint_and_restart(store, monkeypatch):
    trace = InMemoryTraceRecorder()
    runtime = AgentRuntime(store=store, llm_client=RecordingClient([_text()]), trace_recorder=trace)
    original = AgentRunStateManager.checkpoint

    def checkpoint_then_crash(self, state, **kwargs):
        saved = original(self, state, **kwargs)
        if self is runtime.run_state_manager and kwargs["next_step_index"] == 2:
            raise RuntimeError("crash after rejection checkpoint")
        return saved

    monkeypatch.setattr(AgentRunStateManager, "checkpoint", checkpoint_then_crash)
    with pytest.raises(RuntimeError, match="crash after rejection checkpoint"):
        runtime.handle_user_message(UserMessage(conversation_id="source-chat", sender_id="customer", sender_name="客户",
            text="帮我看看", message_id="recover-source"), trace_id="source-trace")
    expected = next(event.content["response_source"] for event in trace.events if event.step == "llm_response")
    current = SQLiteAgentStore(store.path) if isinstance(store, SQLiteAgentStore) else store
    try:
        state = current.recoverable_agent_runs(at=now(), limit=5)[0]
        assert state.turn_tool_evidence[0]["result"]["response_source"] == expected
        assert "DIAGNOSTIC_PRIVATE_CANARY" not in json.dumps(state.turn_tool_evidence)
        client = RecordingClient([_waiting()])
        restored = AgentRuntime(store=current, llm_client=client, trace_recorder=InMemoryTraceRecorder())
        results = restored.resume_recoverable_runs()
        assert len(results) == 1 and results[0].status == "waiting_user"
        assert client.contexts[0]["turn_tool_evidence"][0]["result"]["response_source"] == expected
        assert "DIAGNOSTIC_PRIVATE_CANARY" not in json.dumps(client.contexts)
        assert not current.games and not current.invite_drafts and not current.outbound_message_drafts
    finally:
        if current is not store:
            current._connection.close()
