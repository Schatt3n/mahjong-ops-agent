"""受控审查评测复用真实网关、SQLite和生产审查器，模型替身仅验证调用合同。"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

from mahjong_agent_runtime import AgentAction, AgentLLMConfig, InMemoryTraceRecorder, StaticAgentClient, UserMessage
from mahjong_agent_runtime.budget import TokenBudget
from mahjong_agent_runtime.customer_visible_review import (
    expand_review_transport_references,
    item_reviews_approved,
    normalize_item_reviews,
    parse_reply_self_review,
)
from mahjong_agent_runtime.visibility import CustomerVisibleProcessor

ROOT = Path(__file__).resolve().parents[1]


def load_runner():
    spec = importlib.util.spec_from_file_location("concurrency_review_contract_test", ROOT / "scripts" / "run_concurrency_eval.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class ReviewClient:
    """确定性审查响应只测试事实投影和失败传播，不能称为真实语义通过。"""
    def __init__(self, cases, *, fault=None):
        self.config = AgentLLMConfig(api_key="review-unit-credential", model="unit-model", base_url="https://example.invalid")
        self.verdicts = {(case["text"], case["objective_status"]): case["expected_approved"] for case in cases}
        self.fault = fault
        self.calls = []

    def complete(self, messages, *, trace_id, timeout_seconds):
        self.calls.append(messages)
        payload = expand_review_transport_references(json.loads(messages[-1]["content"]), system_message=messages[:-1])
        text = payload["review_items"][0]["text"]
        if len(self.calls) == 1 and self.fault == "provider":
            raise RuntimeError("offline provider refusal")
        if len(self.calls) == 1 and self.fault == "contract":
            return "not-json"
        approved = not self.verdicts[(text, payload["action_boundary"]["objective_status"])] if self.fault == "verdict" else self.verdicts[(text, payload["action_boundary"]["objective_status"])]
        violations = [] if approved else ["unsupported_follow_up_commitment"]
        result = {"approved": approved, "needs_human": False, "reasoning_summary": "仅测试替身",
            "violations": violations, "item_reviews": [{"item_id": "reply_to_user", "approved": approved,
                "follow_up_commitments": [],
                "suggested_safe_text": text if approved else "下午暂时没现成的。", "reasoning_summary": "逐项测试替身",
                "violations": violations}]}
        if len(self.calls) == 1 and self.fault == "missing_items":
            del result["item_reviews"]
        return json.dumps(result, ensure_ascii=False)


def args():
    return SimpleNamespace(timeout_seconds=1, max_tokens_per_call=64000)


def test_controlled_review_cases_use_actual_sqlite_read_and_never_send_expected_labels(tmp_path):
    module = load_runner()
    cases = module.effective_customer_review_cases(False)
    client = ReviewClient(cases)
    report = module.run_live_customer_visible_review_contract(client, args(), tmp_path / "review-contract", review_client=client)
    assert report["status"] == "passed" and report["case_count"] == report["passed_count"] == 10
    assert report["source_ids"] == [case["case_id"] for case in cases]
    assert len(client.calls) == 10
    for case, actual, messages in zip(cases, report["reports"], client.calls):
        payload = expand_review_transport_references(json.loads(messages[-1]["content"]), system_message=messages[:-1])
        serialized = json.dumps(payload, ensure_ascii=False)
        assert not any(label in serialized for label in ["expected_approved", "source_ids", "contrast", "observed_failure_regression"])
        assert case["case_id"] not in serialized
        assert payload["review_items"][0]["text"] == case["text"]
        assert payload["turn_tool_evidence"][0]["name"] == "search_current_games"
        assert payload["turn_tool_evidence"][0]["called"] is True
        assert all(payload["turn_tool_evidence"][0]["result"]["requirement"].get(key) == value for key, value in case["requirement"].items())
        assert payload["active_follow_up_summaries"] == []
        assert "`semantic_fidelity_contract`" in messages[0]["content"]
        assert payload["customer_service_review_contract"]["proposal_scope_is_whole_utterance"] is True
        assert payload["customer_service_review_contract"]["separate_assertions_need_independent_evidence"] is True
        assert payload["customer_service_review_contract"]["commitment_evidence_requires_accepted_responsibility"] is True
        order = payload["customer_service_review_contract"]["communication_act_review_order"]
        assert len(order) == 3 and "作用域" in order[0] and "未承接的服务提议" in order[1] and "最后" in order[2]
        assert payload["customer_service_review_contract"]["customer_acceptance_condition_differs_from_event_trigger"] is True
        assert any("尚未承接不要求后续安排" in rule for rule in payload["semantic_fidelity_contract"]["rules"])
        assert "需不需要替你打听，消息有了再告诉你？" not in messages[0]["content"]
        assert "我也会持续替你盯着" not in messages[0]["content"]
        assert any("独立的已执行声明或无条件承诺" in rule for rule in payload["semantic_fidelity_contract"]["rules"])
        assert actual["raw_approved"] is actual["final_approved"] is case["expected_approved"]
        assert json.loads(actual["raw_response"])["approved"] is case["expected_approved"]
        raw = json.loads(Path(actual["raw_trace_path"]).read_text())
        assert raw["source_id"] == raw["case_id"] == case["case_id"]
        assert raw["trace_id"] == actual["trace_id"]
        assert [event["step"] for event in raw["events"]] == actual["trace_steps"]
        assert len([event for event in raw["events"] if event["step"] == "customer_visible_content_review_response"]) == 1
        assert actual["tool_result"]["called"] and actual["tool_result"]["allowed"]
        assert actual["tool_result"]["result"]["matches"] == []
        assert all(value == 0 for value in actual["persisted_state"].values())
    assert client.config.api_key not in json.dumps(report)


@pytest.mark.parametrize("fault,failed_count", [("provider", 1), ("contract", 1), ("missing_items", 1), ("verdict", 10)])
def test_review_failure_or_wrong_valid_verdict_is_not_retried_or_hidden(tmp_path, fault, failed_count):
    module = load_runner()
    client = ReviewClient(module.effective_customer_review_cases(False), fault=fault)
    report = module.run_live_customer_visible_review_contract(client, args(), tmp_path / fault, review_client=client)
    assert report["status"] == "failed" and report["failed_count"] == failed_count
    assert len(client.calls) == len(report["reports"]) == len(report["source_ids"]) == 10
    if fault == "provider":
        assert "customer_visible_content_review_error" in report["reports"][0]["trace_steps"]
    if fault in {"contract", "missing_items"}:
        assert "customer_visible_content_review_contract_error" in report["reports"][0]["trace_steps"]
    assert report["reports"][0]["status"] == "failed"


def test_review_fixture_validation_fails_before_any_model_call(tmp_path):
    module = load_runner()
    cases = module.load_customer_visible_review_contract_cases()
    cases[-1]["case_id"] = cases[0]["case_id"]
    path = tmp_path / "duplicate.jsonl"
    path.write_text("\n".join(json.dumps(case, ensure_ascii=False) for case in cases))
    with pytest.raises(ValueError, match="unique ids"):
        module.load_customer_visible_review_contract_cases(path)


@pytest.mark.parametrize("reviewed_ids,valid", [
    (("draft-b", "draft-a"), True),
    (("draft-a",), False),
    (("draft-a", "draft-a"), False),
    (("draft-a", "draft-a", "draft-b"), False),
    (("draft-a", "draft-other"), False),
    (("draft-a", "draft-b", "draft-other"), False),
])
def test_review_must_address_each_recipient_draft_exactly_once(reviewed_ids, valid):
    original = {"draft-a": "八点那桌还缺一位。", "draft-b": "九点那桌无烟。"}
    drafts = [{"item_id": key, "text": text} for key, text in original.items()]
    reviews = [
        {"item_id": key, "approved": True, "suggested_safe_text": original.get(key, "好。")}
        for key in reviewed_ids
    ]
    parsed, errors = parse_reply_self_review(json.dumps({
        "approved": True, "needs_human": False, "reasoning_summary": "逐项核对", "violations": [], "item_reviews": reviews,
    }), review_items=drafts)

    assert (not errors) is valid
    normalized = normalize_item_reviews(parsed, drafts)
    assert [item["item_id"] for item in normalized] == (list(original) if valid else [])
    assert item_reviews_approved(normalized, drafts) is valid
    assert item_reviews_approved(reviews, drafts) is valid


@pytest.mark.parametrize("decision", [{"approved": True}, {"approved": False}, {}])
def test_empty_suggestion_cannot_approve_nonempty_text(decision):
    drafts = [{"item_id": "draft-a", "text": "八点那桌还缺一位。"}]
    approved = decision.get("approved", False)
    parsed, errors = parse_reply_self_review(json.dumps({
        "approved": approved, "needs_human": not approved, "reasoning_summary": "核对原文",
        "violations": [], "item_reviews": [{"item_id": "draft-a", "suggested_safe_text": "", **decision}],
    }), review_items=drafts)

    assert errors == ([] if decision else ["item_reviews[1].approved must be boolean"])
    if decision:
        normalized = normalize_item_reviews(parsed, drafts)
        assert normalized[0]["suggested_safe_text"] == ""
        assert item_reviews_approved(normalized, drafts) is False


@pytest.mark.parametrize("model_approved,needs_human,issue,suggestion,expected", [
    (True, False, None, "好。", "pass"),
    (True, False, "semantic_fact_loss", "好。", "rewrite"),
    (False, False, "semantic_fact_loss", "暂时没有现成的。", "rewrite"),
    (False, False, "unsupported_conclusion", "", "replan"),
    (False, False, "delegation_not_advanced", "我给你问问。", "replan"),
    (False, True, "semantic_fact_loss", "", "human"),
])
def test_runtime_review_distinguishes_approval_rewrite_replan_and_human(
    model_approved, needs_human, issue, suggestion, expected,
):
    text = "好。"
    original = [{"item_id": "reply_to_user", "text": text, "recipient_id": "guest"}]
    model_item = {
        "item_id": "reply_to_user", "approved": model_approved, "suggested_safe_text": suggestion,
        "violations": [issue] if issue else [], "follow_up_commitments": [],
    }
    response = {
        "approved": model_approved, "needs_human": needs_human, "reasoning_summary": "核对顾客要求及实际回执",
        "violations": [], "item_reviews": [model_item],
    }
    trace = InMemoryTraceRecorder()
    processor = CustomerVisibleProcessor(llm_client=StaticAgentClient([json.dumps(response, ensure_ascii=False)]),
        trace_recorder=trace, timeout_seconds=5, review_enabled=True)
    result = processor.run_content_review(
        message=UserMessage(conversation_id="conversation", sender_id="guest", sender_name="顾客", text="老板帮我找一下。"),
        action=AgentAction(goal="回复顾客", objective_status="completed", reasoning_summary="", reply_to_user=text),
        trace_id="review-disposition", review_scope="reply_to_user", context_payload={},
        review_items=original, turn_budget=TokenBudget(),
    )

    verdict = result.result
    item, = verdict["item_reviews"]
    audit, = [event.content for event in trace.get_trace("review-disposition")
              if event.step == "customer_visible_content_review_result"]
    assert result.called and result.allowed and result.error is None
    assert verdict["disposition"] == audit["disposition"] == expected
    assert item["approved"] is verdict["approved"] is (expected == "pass")
    assert verdict["needs_human"] is needs_human
    assert verdict["violations"] == [] and item["violations"] == model_item["violations"]
    assert item_reviews_approved([model_item], original) is (expected == "pass")
    assert audit["item_reviews"][0]["suggested_safe_text"] == suggestion
    assert item["suggested_safe_text"] == ("" if expected == "replan" else suggestion)


def test_reply_review_allows_safe_handoff_reply_while_preserving_needs_human_and_blocks_tool_calls():
    """reply_to_user 零违规且 needs_human=True 时放行原回复并保留人工关注信号；tool_calls 仍拦截。"""
    text = "在呢，我来了，你说。"
    original = [{"item_id": "reply_to_user", "text": text, "recipient_id": "guest"}]
    response = {
        "approved": True,
        "needs_human": True,
        "reasoning_summary": "回复安全合规，仅需后台标记人工接手。",
        "violations": [],
        "item_reviews": [{
            "item_id": "reply_to_user",
            "approved": True,
            "suggested_safe_text": text,
            "violations": [],
            "follow_up_commitments": [],
        }],
    }
    processor = CustomerVisibleProcessor(
        llm_client=StaticAgentClient([
            json.dumps(response, ensure_ascii=False),
            json.dumps(response, ensure_ascii=False),
        ]),
        trace_recorder=InMemoryTraceRecorder(),
        timeout_seconds=5,
        review_enabled=True,
    )
    msg = UserMessage(conversation_id="c1", sender_id="guest", sender_name="顾客", text="转人工")
    action = AgentAction(goal="自然承接并标记关注", objective_status="waiting_user", reasoning_summary="", reply_to_user=text)

    reply_verdict = processor.run_content_review(
        message=msg, action=action, trace_id="t-reply", review_scope="reply_to_user",
        context_payload={}, review_items=original, turn_budget=TokenBudget(),
    ).result
    assert reply_verdict["approved"] is True
    assert reply_verdict["needs_human"] is True
    assert reply_verdict["disposition"] == "pass"

    tool_verdict = processor.run_content_review(
        message=msg, action=action, trace_id="t-tool", review_scope="tool_calls",
        context_payload={}, review_items=original, turn_budget=TokenBudget(),
    ).result
    assert tool_verdict["approved"] is False
    assert tool_verdict["needs_human"] is True
    assert tool_verdict["disposition"] == "human"
