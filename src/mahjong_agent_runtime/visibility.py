"""客户可见文本生成与审查。

设计理念：
- 主 agent 可以提出回复和邀约草稿，但凡是客户可能看到的文本，都必须走统一处理链路。
- 话术生成负责把结构化、僵硬的文本改得更像老板说话。
- 内容审查负责信息泄露、未验证动作和语义一致性风险，不做业务规划，不决定工具调用。
- 这一层是生产安全边界，不应该散落在主 loop 或具体工具里。
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .budget import TokenBudget
from .copywriting import (
    DEFAULT_CUSTOMER_VISIBLE_TEXT_PROMPT_PATH,
    build_customer_visible_text_generation_payload,
    parse_customer_visible_text_generation,
)
from .customer_visible_contract import customer_visible_completed_seat_ack
from .customer_visible_review import (
    CUSTOMER_VISIBLE_CONTENT_REVIEW_TOOL_NAME,
    build_reply_self_review_payload,
    customer_visible_content_review_approved,
    customer_visible_items_for_action,
    item_reviews_approved,
    normalize_item_reviews,
    normalize_review_item_contract,
    parse_reply_self_review,
    reply_review_system_messages,
    reply_review_user_message,
)
from .domains.invitation_policy import INVITE_AGREED_DURATION_REQUIRED
from .group_chat.tool_scope import is_full_table_notice_trigger
from .llm import (
    AgentLLMClient,
    OpenAICompatibleAgentClient,
    completion_diagnostics,
    is_completion_transport_timeout,
    should_escalate_thinking_for_client,
)
from .models import AgentAction, ToolResult, UserMessage
from .review_config import reply_review_runtime_config
from .speculative_prefetch import current_speculative_session


DEFAULT_REPLY_SELF_REVIEW_PROMPT_PATH = Path(__file__).with_name("prompts").joinpath("agent_runtime_reply_self_review.md")
DEFAULT_REPLY_POLISH_PROMPT_PATH = Path(__file__).with_name("prompts").joinpath("reply_polish_mouth.md")
REPLY_SELF_REVIEW_TOOL_NAME = CUSTOMER_VISIBLE_CONTENT_REVIEW_TOOL_NAME
CUSTOMER_VISIBLE_TEXT_GENERATION_NAME = "customer_visible_text_generation"

# 这些审查标签表示已授权的业务仍缺执行，改写正文不能代替实际补办。
_MISSING_EXECUTION_REVIEW_VIOLATIONS = frozenset({"delegation_not_advanced", "unsupported_participation_deadline"})


_STABLE_NUMERIC_TOKEN_RE = re.compile(r"\d+(?:\.\d+)?(?::\d{2})?")


def _polish_preserves_stable_numeric_tokens(original: str, polished: str) -> bool:
    """校验润色后未丢弃、篡改或凭空新增原稿中的稳定数字与时间表达式。"""
    orig_tokens = set(_STABLE_NUMERIC_TOKEN_RE.findall(original))
    polished_tokens = set(_STABLE_NUMERIC_TOKEN_RE.findall(polished))
    return orig_tokens == polished_tokens


@dataclass(slots=True)
class CustomerVisibleProcessor:
    """客户可见文本处理器。

    它把“话术生成”和“安全审查”从主 runtime 中拆出来。
    runtime 只负责判断什么时候调用它；它负责构建专用上下文、调用模型、校验返回合同和写 trace。
    """

    llm_client: AgentLLMClient
    trace_recorder: Any
    timeout_seconds: float
    text_generation_enabled: bool = False
    text_generation_client: AgentLLMClient | None = None
    text_generation_prompt_path: Path = DEFAULT_CUSTOMER_VISIBLE_TEXT_PROMPT_PATH
    review_enabled: bool = False
    review_client: AgentLLMClient | None = None
    review_timeout_seconds: float | None = None
    review_prompt_path: Path = DEFAULT_REPLY_SELF_REVIEW_PROMPT_PATH
    reply_polish_client: AgentLLMClient | None = None
    reply_polish_prompt_path: Path = DEFAULT_REPLY_POLISH_PROMPT_PATH
    reply_polish_timeout_seconds: float = 4.5

    def polish_customer_reply(
        self,
        *,
        message: UserMessage,
        trace_id: str,
        draft: str,
        relationship: str = "熟客",
        turn_budget: TokenBudget | None = None,
    ) -> str:
        """用独立轻量化“嘴巴”模型把主流程业务草稿润色为极简老板微信短句。

        不改事实、不阻断主流程：未配置客户端、原稿已极短（<=4字）、本轮预算不足、或
        润色超时/异常/返回异常长度/数字漂移时，均静默退回原稿；润色结果随后仍须经过
        独立审查与确定性过滤。
        """
        original = str(draft or "").strip()
        if self.reply_polish_client is None or len(original) <= 4:
            return original
        prompt_text = self.reply_polish_prompt_path.read_text(encoding="utf-8")
        payload = json.dumps(
            {
                "relationship": relationship,
                "customer_said": str(message.text or "").strip()[:300],
                "draft": original,
            },
            ensure_ascii=False,
        )
        messages = [
            {"role": "system", "content": prompt_text},
            {"role": "user", "content": payload},
        ]
        if turn_budget is not None:
            budget = turn_budget.reserve(messages)
            if not budget.allowed:
                self.trace_recorder.record(
                    trace_id,
                    "reply_polish_fallback",
                    {"reason": f"turn_budget_exhausted:{budget.reason}"},
                    level="WARN",
                )
                return original
        started = time.monotonic()
        try:
            raw = self.reply_polish_client.complete(
                messages,
                trace_id=f"{trace_id}:reply_polish",
                timeout_seconds=max(1.0, float(self.reply_polish_timeout_seconds)),
            )
        except Exception as exc:
            self.trace_recorder.record(
                trace_id,
                "reply_polish_fallback",
                {"reason": f"llm_error:{type(exc).__name__}", "elapsed_ms": int((time.monotonic() - started) * 1000)},
                level="WARN",
            )
            return original
        polished = str(raw or "").strip().strip('"').strip("「」")
        if not polished or len(polished) > max(len(original) * 2 + 20, 120):
            self.trace_recorder.record(
                trace_id,
                "reply_polish_fallback",
                {"reason": "invalid_length_or_empty", "elapsed_ms": int((time.monotonic() - started) * 1000)},
                level="WARN",
            )
            return original
        if not _polish_preserves_stable_numeric_tokens(original, polished):
            self.trace_recorder.record(
                trace_id,
                "reply_polish_fallback",
                {
                    "reason": "stable_numeric_token_drift",
                    "original": original,
                    "polished": polished,
                    "elapsed_ms": int((time.monotonic() - started) * 1000),
                },
                level="WARN",
            )
            return original
        self.trace_recorder.record(
            trace_id,
            "reply_polish_applied",
            {
                "original": original,
                "polished": polished,
                "elapsed_ms": int((time.monotonic() - started) * 1000),
            },
        )
        return polished

    def run_text_generation(
        self,
        *,
        message: UserMessage,
        trace_id: str,
        action: AgentAction,
        items: list[dict[str, Any]],
        context_payload: dict[str, Any],
        turn_budget: TokenBudget,
        generation_scope: str,
    ) -> ToolResult | None:
        """运行客户可见话术生成。

        generation_scope 用来区分是最终回复还是工具参数里的邀约草稿。
        如果开关关闭、没有文本或预算不足，就不阻断主流程，直接返回 None。
        """

        if not self.text_generation_enabled or not items:
            return None
        client = self.text_generation_client or self.llm_client
        generation_payload = build_customer_visible_text_generation_payload(
            message=message,
            action=action,
            items=items,
            context_payload=context_payload,
            generation_scope=generation_scope,
        )
        messages = [
            {"role": "system", "content": self.text_generation_prompt_path.read_text(encoding="utf-8")},
            {"role": "user", "content": json.dumps(generation_payload, ensure_ascii=False, sort_keys=True)},
        ]
        self.trace_recorder.record(trace_id, "customer_visible_text_generation_prompt", {"messages": messages})
        budget = turn_budget.reserve(messages)
        self.trace_recorder.record(trace_id, "customer_visible_text_generation_budget_checked", budget.to_dict())
        if not budget.allowed:
            self.trace_recorder.record(
                trace_id,
                "customer_visible_text_generation_skipped",
                {"reason": budget.reason, "generation_scope": generation_scope, "items": items},
                level="WARN",
            )
            return None
        started = time.perf_counter()
        try:
            raw_response = client.complete(messages, trace_id=trace_id, timeout_seconds=self.timeout_seconds)
        except Exception as exc:
            self.trace_recorder.record(
                trace_id,
                "customer_visible_text_generation_error",
                {
                    "generation_scope": generation_scope,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "completion_diagnostics": completion_diagnostics(exc),
                    "elapsed_ms": int((time.perf_counter() - started) * 1000),
                },
                level="ERROR",
            )
            return None
        self.trace_recorder.record(
            trace_id,
            "customer_visible_text_generation_response",
            {"content": raw_response, "elapsed_ms": int((time.perf_counter() - started) * 1000), "generation_scope": generation_scope,
             "completion_diagnostics": completion_diagnostics(raw_response)},
        )
        generation, errors = parse_customer_visible_text_generation(raw_response, items)
        if errors:
            self.trace_recorder.record(
                trace_id,
                "customer_visible_text_generation_contract_error",
                {"errors": errors, "raw_response": raw_response, "generation_scope": generation_scope},
                level="WARN",
            )
            return None
        result = ToolResult(
            name=CUSTOMER_VISIBLE_TEXT_GENERATION_NAME,
            called=True,
            allowed=True,
            result={
                "generation_scope": generation_scope,
                "items": items,
                "reasoning_summary": generation.reasoning_summary,
                "item_rewrites": generation.item_rewrites,
            },
        )
        self.trace_recorder.record(trace_id, "customer_visible_text_generation_result", result.to_dict())
        return result

    def prepare_content_review_request(
        self,
        *,
        message: UserMessage,
        action: AgentAction,
        review_items: list[dict[str, Any]],
        context_payload: dict[str, Any],
        review_scope: str,
    ) -> tuple[AgentLLMClient, float, dict[str, Any], list[dict[str, str]]] | None:
        """以纯只读方式构建独立内容审查请求载荷，供正式审查与流式投机预审共享。"""
        if not self.review_enabled or not review_items:
            return None
        client = self.review_client or self.llm_client
        timeout_seconds = self.timeout_seconds if self.review_timeout_seconds is None else self.review_timeout_seconds
        review_payload = build_reply_self_review_payload(
            message=message,
            action=action,
            review_items=review_items,
            context_payload=context_payload,
            review_scope=review_scope,
        )
        review_prompt = self.review_prompt_path.read_text(encoding="utf-8")
        messages = [
            *reply_review_system_messages(review_prompt, review_payload),
            reply_review_user_message(review_payload),
        ]
        return client, timeout_seconds, review_payload, messages

    def run_content_review(
        self,
        *,
        message: UserMessage,
        trace_id: str,
        action: AgentAction,
        review_items: list[dict[str, Any]],
        context_payload: dict[str, Any],
        turn_budget: TokenBudget,
        review_scope: str,
        on_failure: Callable[[str, bool], None] | None = None,
        may_retry: Callable[[], bool] | None = None,
    ) -> ToolResult | None:
        """运行客户可见内容审查。

        审查结果以 ToolResult 形式返回给主 loop：通过则继续执行，失败则作为工具结果回喂主模型修正。
        当审查模型异常或预算不足时，返回 allowed=False，要求主流程走安全兜底或人工。
        """

        prepared = self.prepare_content_review_request(
            message=message,
            action=action,
            review_items=review_items,
            context_payload=context_payload,
            review_scope=review_scope,
        )
        if prepared is None:
            return None
        client, timeout_seconds, review_payload, messages = prepared
        self.trace_recorder.record(trace_id, "customer_visible_content_review_prompt", {
            "messages": messages,
            "review_runtime_config": reply_review_runtime_config(client, timeout_seconds),
        })
        budget = turn_budget.reserve(messages)
        self.trace_recorder.record(trace_id, "customer_visible_content_review_budget_checked", budget.to_dict())
        if not budget.allowed:
            self.trace_recorder.record(trace_id, "customer_visible_content_review_failed", {"reason": budget.reason}, level="WARN")
            return ToolResult(
                name=CUSTOMER_VISIBLE_CONTENT_REVIEW_TOOL_NAME,
                called=False,
                allowed=False,
                result={
                    "review_scope": review_scope,
                    "items": review_items,
                    "instruction": "Customer-visible content review could not run because the turn budget was exhausted. Use needs_human with a short safe handoff reply.",
                },
                error=budget.reason,
            )
        started = time.perf_counter()
        attempted_retry = False
        transport_timed_out = False
        spec_session = current_speculative_session()
        try:
            try:
                prefetched = (
                    spec_session.consume_prefetched_reply_review(client=client, messages=messages)
                    if spec_session is not None
                    else None
                )
                raw_response = (
                    prefetched
                    if prefetched is not None
                    else client.complete(messages, trace_id=trace_id, timeout_seconds=timeout_seconds)
                )
            except Exception as first_error:
                if on_failure is None:
                    raise
                if not is_completion_transport_timeout(first_error):
                    on_failure("reply_review_error", False)
                    raise
                transport_timed_out = True
                retry_budget = turn_budget.reserve(messages)
                may_attempt = retry_budget.allowed and (may_retry is None or may_retry())
                self.trace_recorder.record(trace_id, "customer_visible_content_review_timeout", {
                    "review_scope": review_scope, "retrying": may_attempt,
                    "completion_diagnostics": completion_diagnostics(first_error),
                    "budget": retry_budget.to_dict(),
                }, level="WARN")
                on_failure("reply_review_timeout", may_attempt)
                if not may_attempt or (may_retry is not None and not may_retry()):
                    raise
                # 审查超时没有获得判决，复用原稿和证据，以免重复执行已经完成的业务动作。
                complete = client.complete_once if isinstance(client, OpenAICompatibleAgentClient) else client.complete
                attempted_retry = True
                raw_response = complete(messages, trace_id=trace_id, timeout_seconds=timeout_seconds)
        except Exception as exc:
            if attempted_retry:
                self.trace_recorder.record(trace_id, "customer_visible_content_review_retry_result", {
                    "review_scope": review_scope, "response_received": False,
                    "completion_diagnostics": completion_diagnostics(exc),
                }, level="WARN")
            self.trace_recorder.record(
                trace_id,
                "customer_visible_content_review_error",
                {"error_type": type(exc).__name__, "error": str(exc), "elapsed_ms": int((time.perf_counter() - started) * 1000),
                 "completion_diagnostics": completion_diagnostics(exc)},
                level="ERROR",
            )
            return ToolResult(
                name=CUSTOMER_VISIBLE_CONTENT_REVIEW_TOOL_NAME,
                called=False,
                allowed=False,
                result={
                    "review_scope": review_scope,
                    "items": review_items,
                    **({"transport_timeout_exhausted": True} if transport_timed_out else {}),
                    "instruction": "Customer-visible content review failed. Use needs_human with a short safe handoff reply.",
                },
                error=f"{type(exc).__name__}: {exc}",
            )
        if attempted_retry:
            self.trace_recorder.record(trace_id, "customer_visible_content_review_retry_result", {
                "review_scope": review_scope, "response_received": True,
                "completion_diagnostics": completion_diagnostics(raw_response),
            })
        self.trace_recorder.record(
            trace_id,
            "customer_visible_content_review_response",
            {"content": raw_response, "elapsed_ms": int((time.perf_counter() - started) * 1000),
             # 只记允许列表中的调用诊断；推理原文与认证信息不进入业务或客户上下文。
             "completion_diagnostics": completion_diagnostics(raw_response)},
        )
        review, errors = parse_reply_self_review(raw_response, review_items=review_items)
        if errors and not attempted_retry and should_escalate_thinking_for_client(client):
            retry_budget = turn_budget.reserve(messages)
            if retry_budget.allowed:
                self.trace_recorder.record(
                    trace_id,
                    "customer_visible_content_review_contract_error",
                    {"errors": errors, "escalating_thinking_retry": True},
                    level="WARN",
                )
                try:
                    raw_response = client.complete_once(
                        messages,
                        trace_id=trace_id,
                        timeout_seconds=timeout_seconds,
                        thinking_mode_override="enabled",
                        reasoning_effort_override="low",
                    )
                    self.trace_recorder.record(
                        trace_id,
                        "customer_visible_content_review_response",
                        {
                            "content": raw_response,
                            "elapsed_ms": int((time.perf_counter() - started) * 1000),
                            "thinking_escalated": True,
                            "completion_diagnostics": completion_diagnostics(raw_response),
                        },
                    )
                    review, errors = parse_reply_self_review(raw_response, review_items=review_items)
                except Exception as retry_exc:
                    self.trace_recorder.record(
                        trace_id,
                        "customer_visible_content_review_error",
                        {
                            "error_type": type(retry_exc).__name__,
                            "error": str(retry_exc),
                            "thinking_escalated": True,
                            "completion_diagnostics": completion_diagnostics(retry_exc),
                        },
                        level="ERROR",
                    )
        if errors:
            self.trace_recorder.record(trace_id, "customer_visible_content_review_contract_error", {"errors": errors}, level="WARN")
            return ToolResult(
                name=CUSTOMER_VISIBLE_CONTENT_REVIEW_TOOL_NAME,
                called=True,
                allowed=False,
                result={
                    "review_scope": review_scope,
                    "items": review_items,
                    "errors": list(errors),
                    "raw_response": raw_response,
                    "instruction": "Customer-visible content review returned an invalid contract. Use needs_human with a short safe handoff reply.",
                },
                error="Customer-visible content review contract invalid: " + "; ".join(errors),
            )
        attribution_context = review_payload.get("external_action_attribution_context")
        follow_up_evidence = review_payload.get("follow_up_commitment_evidence")
        item_reviews = normalize_item_reviews(review, review_items, attribution_context=attribution_context,
            follow_up_evidence=follow_up_evidence,
            decline_without_seat_release=review_payload.get("current_invite_decline_without_seat_release") is True)
        blocked_registration = (review_payload.get("semantic_fidelity_contract") or {}).get("seat_registration_evidence")
        unrecorded_seat = "customer_visible_contract:seat_registration.not_recorded"
        if blocked_registration:
            for item in item_reviews:
                if customer_visible_completed_seat_ack(item["suggested_safe_text"]):
                    item["approved"] = False
                    item["violations"].append(unrecorded_seat)
        needs_human = bool(review.get("needs_human"))
        top_level_violations = (
            list(review.get("violations") or [])
            if isinstance(review.get("violations"), list)
            else []
        )
        item_level_approved = item_reviews_approved(item_reviews, review_items, attribution_context=attribution_context,
                                                    follow_up_evidence=follow_up_evidence)
        # 条目审查是面向具体接收者的判定，因此是聚合结果的权威来源。
        # 模型偶尔会在所有条目均通过、未改写且无违规时，仍输出冲突的顶层
        # approved=false。这里确定性派生聚合值，避免冗余布尔值让循环重试到上限。
        # 对 reply_to_user 而言，文案本身安全合规（无违规）与后台是否需要老板关注
        # （needs_human）是正交概念：允许已通过审查的自然回复外发，再由运行态透传
        # needs_human，避免强行否决引发死循环退化为“稍等一下”；tool_calls 等副作用
        # 动作一旦标记 needs_human 仍必须严格拦截。
        safe_handoff_reply = review_scope == "reply_to_user" and item_level_approved and not top_level_violations
        approved = item_level_approved and not top_level_violations and (not needs_human or safe_handoff_reply)
        aggregate_repaired = approved != bool(review.get("approved"))
        whole_review_needs_replan = bool(_MISSING_EXECUTION_REVIEW_VIOLATIONS.intersection(top_level_violations))
        replan_item_ids = {
            item["item_id"] for item in item_reviews
            if not item["approved"] and (
                _MISSING_EXECUTION_REVIEW_VIOLATIONS.intersection(item["violations"])
                or not item["suggested_safe_text"].strip()
            )
        }
        if approved:
            disposition = "pass"
            instruction = "Review approved all customer-visible content. You may continue with the original action."
        elif needs_human:
            disposition = "human"
            instruction = "Human handling is required. Stop the unsafe action or give a short safe handoff reply."
        elif whole_review_needs_replan or replan_item_ids:
            disposition = "replan"
            instruction = (
                "Review requires replanning. Check the missing evidence or execution and continue within existing "
                "authorization. Do not repeat completed actions or use a wording change to stand in for execution."
            )
        else:
            disposition = "rewrite"
            instruction = (
                "Review requires a wording correction. Read the violations and any safe suggestions, then prepare "
                "revised text for review without repeating completed actions."
            )
        if not approved:
            instruction += " Do not expose review details to the customer."
        detail_instruction = ""
        if "unsupported_follow_up_commitment" in top_level_violations or any(
            "unsupported_follow_up_commitment" in item["violations"] for item in item_reviews
        ):
            # 纠错只根据审查的结构化责任标签，不读取回复中的动词或改变本轮已落库的业务。
            if review_scope == "reply_to_user" and is_full_table_notice_trigger(message):
                detail_instruction += (
                    " 本条就是当前的成局回告。保留已人齐和有依据的开场安排，去掉缺少独立安排依据的未来通知承诺。"
                    "此前让人齐后叫他的请求在本次成局回告中已回应，无需重新问或转换成另一次开场通知。"
                )
            else:
                detail_instruction += (
                    " Do not replace an unsupported promise with another promise. If the customer expressly requested "
                    "future notification, address that separate request by asking for the missing scope or explaining "
                    "the limitation. Prior preference memory does not arrange notifications."
                )
        seat_mismatch = "customer_visible_contract:seat_count.current_table_mismatch"
        has_wrong_seat_suggestion = any(seat_mismatch in item["violations"] for item in item_reviews)
        feedback_items = item_reviews
        feedback_summary = str(review.get("reasoning_summary") or "")
        if has_wrong_seat_suggestion:
            # 保留独立审查原样供追踪。回灌时移除已知错人数的改写及互相矛盾的解释，让模型读同桌余席重新起草。
            feedback_summary = "审查建议中的人数与同桌最新实际余席不符，以同桌余席数据为准。"
            feedback_items = [
                {**item, "suggested_safe_text": "", "reasoning_summary": feedback_summary}
                if seat_mismatch in item["violations"] else item for item in item_reviews
            ]
            detail_instruction += (" 查阅本项 seat_claim_evidence。当前余席用 remaining_seats，"
                            "同一顾客的一席确实纳入假设后才用 remaining_seats_after_join。"
                            "顾客未问具体人数时可略去。保留其他审查要求，不重复业务写入。")
        if any(unrecorded_seat in item["violations"] for item in item_reviews):
            feedback_summary = "这桌的报名写入未执行，不能按审查建议说已记上。"
            feedback_items = [
                {**item, "suggested_safe_text": "", "reasoning_summary": feedback_summary}
                if unrecorded_seat in item["violations"] else item for item in feedback_items
            ]
            detail_instruction += (" 如实说明还没确认席位。若顾客是否愿意在不能等时仍报名不明确，只澄清该项。"
                            "顾客已明确这两件事独立时不用重问，也不重复写入。")
        unverified_external = "customer_visible_contract:unverified_external_action:"
        if any(rule.startswith(unverified_external) for item in item_reviews for rule in item["violations"]):
            # 审查建议也可能包含没送达的外发声明。回灌保留违规理由，避免主模型照抄拒绝的正文。
            feedback_summary = "审查建议用了没有实际送达回执的完成表述。"
            feedback_items = [
                {**item, "suggested_safe_text": "", "reasoning_summary": feedback_summary}
                if any(rule.startswith(unverified_external) for rule in item["violations"]) else item
                for item in feedback_items
            ]
            detail_instruction += (" 按实有的回执重写。只有已排队的征询可简短说『我去问下，等回话』，"
                            "去掉『问了』『问过』『发了』这类无回执的完成说法，不重复登记。")
        invite_rules = {
            "customer_visible_contract:seat_count.candidate_invite_disclosure",
            f"customer_visible_contract:{INVITE_AGREED_DURATION_REQUIRED}",
        }
        if any(invite_rules.intersection(item["violations"]) for item in feedback_items):
            # 原始审查仍留痕；已知不合规的建议不能作为下一步客户文案的模板。
            feedback_summary = "候选邀约须按该桌的已约条件写，座位缺口仅给有权了解的当前顾客。"
            feedback_items = [
                {**item, "suggested_safe_text": "", "reasoning_summary": feedback_summary}
                if invite_rules.intersection(item["violations"]) else item for item in feedback_items
            ]
            detail_instruction += (" 按同桌权威候选邀约条件重写当前草稿。适用的已约时长按原值写，"
                            "去掉约数、上限和范围替换；省略人数、缺口与其他成员。保留已有合法动作，不重复写入。")
        if disposition == "replan":
            # 原始模型结果继续写入 trace。业务尚未办妥的建议不交给调用方反复改稿。
            feedback_items = [
                {**item, "suggested_safe_text": ""}
                if whole_review_needs_replan or item["item_id"] in replan_item_ids else item
                for item in feedback_items
            ]
        if disposition != "human":
            instruction += detail_instruction
        self.trace_recorder.record(
            trace_id,
            "customer_visible_content_review_result",
            {
                "approved": approved,
                "raw_approved": bool(review.get("approved")),
                "aggregate_repaired": aggregate_repaired,
                "disposition": disposition,
                "needs_human": needs_human,
                "review_scope": review_scope,
                "item_reviews": item_reviews,
                "reasoning_summary": str(review.get("reasoning_summary") or ""),
                "violations": top_level_violations,
            },
            level="WARN" if not approved else "INFO",
        )
        return ToolResult(
            name=CUSTOMER_VISIBLE_CONTENT_REVIEW_TOOL_NAME,
            called=True,
            allowed=True,
            result={
                "approved": approved,
                "raw_approved": bool(review.get("approved")),
                "aggregate_repaired": aggregate_repaired,
                "disposition": disposition,
                "needs_human": needs_human,
                "review_scope": review_scope,
                "items": review_items,
                "item_reviews": feedback_items,
                "reasoning_summary": feedback_summary,
                "violations": top_level_violations,
                "instruction": instruction,
            },
        )
