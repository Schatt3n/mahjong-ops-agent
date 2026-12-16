"""解析并分派模型提出的动作，将模型建议转换为受控的应用层操作。

"""

from __future__ import annotations

import json
import time
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from ..customer_visible_contract import CUSTOMER_EXECUTION_FAILURE_REPLY

from ..action_contract import contract_error_action, parse_action_with_repairs
from ..budget import TokenBudget
from ..copywriting import DEFAULT_CUSTOMER_VISIBLE_TEXT_PROMPT_PATH
from ..domains.tools.validation import validate_schema
from ..hooks import HookManager
from ..llm import (
    AgentLLMClient, LLMResponseFormatError, OpenAICompatibleAgentClient, completion_diagnostics,
    is_completion_transport_timeout, model_response_source, should_escalate_thinking_for_client,
)
from ..models import AgentAction, ToolResult, UserMessage
from ..runtime_components import ActionProcessingResult, ModelActionStep, TurnBudgets
from ..speculative_prefetch import current_speculative_session
from ..stores import AgentStore
from ..visibility import (
    DEFAULT_REPLY_POLISH_PROMPT_PATH,
    DEFAULT_REPLY_SELF_REVIEW_PROMPT_PATH,
    CustomerVisibleProcessor,
)
from .tool_service import ToolExecutionService
from .objective_continuation import continuation_feedback
from .visible_action_service import (
    CustomerVisibleActionService,
    attach_content_review_proof,
    customer_visible_rewrites,
)


def _planner_recovery_reason(error: Exception, diagnostics: dict[str, Any]) -> str:
    """只恢复未拿到完整动作的已知技术故障，不按错误文本识别，也不重试有效业务判决。"""
    if is_completion_transport_timeout(error):
        return "transport_timeout"
    route = diagnostics.get("fallback", {}) if diagnostics.get("route") == "fallback" else diagnostics
    attempts = route.get("attempts") or []
    last = attempts[-1] if attempts else {}
    if (isinstance(error, LLMResponseFormatError) and last.get("http_status") == 200
            and last.get("body_complete") is True and last.get("response_json_parsed") is True
            and last.get("response_status") == "incomplete" and last.get("incomplete_reason") == "max_output_tokens"):
        return "max_output_tokens"
    return ""


@dataclass(slots=True)
class ActionProcessor:
    """主模型与受控应用动作之间的适配层。

    上游：``AgentLoopStepService``。下游：``AgentLLMClient.complete``、动作合同解析，
    以及 ``CustomerVisibleActionService``。模型返回的是提议；工具和外发仍需后端校验。
    """

    llm_client: AgentLLMClient
    store: AgentStore
    trace_recorder: Any
    tool_execution_service: ToolExecutionService
    llm_timeout_seconds: float = 45.0
    customer_visible_text_generation_enabled: bool = False
    customer_visible_text_generation_client: AgentLLMClient | None = None
    customer_visible_text_generation_prompt_path: Path = DEFAULT_CUSTOMER_VISIBLE_TEXT_PROMPT_PATH
    reply_self_review_enabled: bool = False
    reply_self_review_client: AgentLLMClient | None = None
    reply_self_review_timeout_seconds: float | None = None
    reply_self_review_prompt_path: Path = DEFAULT_REPLY_SELF_REVIEW_PROMPT_PATH
    reply_polish_client: AgentLLMClient | None = None
    reply_polish_prompt_path: Path = DEFAULT_REPLY_POLISH_PROMPT_PATH
    reply_polish_timeout_seconds: float = 8.0
    hook_manager: HookManager | None = None
    attention_handler: Callable[[UserMessage, str, str, int, str, bool], None] | None = None

    def call_agent_action(
        self,
        message: UserMessage,
        *,
        trace_id: str,
        built_messages: list[dict[str, str]],
        step_index: int,
        budget: TokenBudget,
        run_id: str,
        run_version: int,
        turn_tool_evidence: list[ToolResult] | None = None,
        previous_step_tool_results: list[ToolResult] | None = None,
        allow_checkpoint_recovery: bool = False,
        checkpoint_recovery: str = "",
    ) -> ModelActionStep:
        """调用主模型，并在不可信 JSON 边界解析出 ``AgentAction``。

        本方法只产生或拒绝动作，不直接执行工具，也不直接把文本发给客户。
        历史依赖规范化只接收步骤服务提供的真实结果，不反解析模型上下文或计划自述。
        """

        self._emit(
            "before_llm_call",
            trace_id=trace_id,
            payload={"step_index": step_index, "message": message.to_dict(), "run_id": run_id},
        )
        if checkpoint_recovery == "max_output_tokens":
            built_messages = [*built_messages, {"role": "system", "content": (
                "上次主模型输出达到上限，未得到可执行动作。请只输出一个完整 AgentAction JSON，"
                "压缩解释和计划回顾，保留必填字段、实际工具证据和原有业务约束。"
            )}]
        if checkpoint_recovery:
            self.trace_recorder.record(trace_id, "llm_checkpoint_recovery_prompt", {
                "step_index": step_index, "reason": checkpoint_recovery, "messages": built_messages,
            })
        budget_decision = budget.reserve(built_messages)
        self.trace_recorder.record(trace_id, "budget_checked", budget_decision.to_dict())
        if not budget_decision.allowed:
            return self._stop_for_human(
                message,
                trace_id=trace_id,
                reason=budget_decision.reason,
                run_id=run_id,
                run_version=run_version,
            )

        started = time.perf_counter()
        calls_before_request = budget.calls_this_turn
        follows_commit = any(
            result.called and result.allowed and not result.error and not result.deduplicated
            and result.state_transitions for result in turn_tool_evidence or ()
        )
        # 只认上一步网关实际查得的结果，防止旧查询或话术审查反馈反复触发这段传输预算。
        follows_read = any(
            result.called and result.allowed and not result.error and not result.deduplicated
            and (definition := self.tool_execution_service.tool_gateway.tools.get(result.name)) is not None
            and definition.execution_mode == "read_only" for result in previous_step_tool_results or ()
        )
        continuation = "after_committed_transition" if follows_commit else "after_read_result" if follows_read else ""
        recovery_reserved = (
            not checkpoint_recovery and bool(continuation) and calls_before_request < budget.max_calls_per_turn
        )
        escalate_thinking = self._should_escalate_thinking(
            checkpoint_recovery=checkpoint_recovery,
            previous_step_tool_results=previous_step_tool_results,
        )
        request_started_payload: dict[str, Any] = {"step_index": step_index}
        if escalate_thinking:
            request_started_payload["thinking_escalated"] = True
        self.trace_recorder.record(trace_id, "llm_request_started", request_started_payload)
        spec_session = current_speculative_session()
        progress_callback = spec_session.on_stream_content_progress if spec_session is not None else None
        try:
            if checkpoint_recovery and isinstance(self.llm_client, OpenAICompatibleAgentClient):
                raw_response = self.llm_client.complete_once(
                    built_messages,
                    trace_id=trace_id,
                    timeout_seconds=self.llm_timeout_seconds,
                    thinking_mode_override="enabled" if escalate_thinking else None,
                    reasoning_effort_override="low" if escalate_thinking else None,
                    on_content_progress=progress_callback,
                )
            else:
                raw_response = self._complete_action_request(
                    message, built_messages=built_messages, trace_id=trace_id, run_id=run_id, run_version=run_version,
                    step_index=step_index, budget=budget, continuation=continuation,
                    recovery_reserved=recovery_reserved, escalate_thinking=escalate_thinking,
                    on_content_progress=progress_callback,
                )
        except Exception as exc:
            diagnostics = completion_diagnostics(exc)
            failure = {
                "error_type": type(exc).__name__, "error": str(exc), "completion_diagnostics": diagnostics,
                "elapsed_ms": int((time.perf_counter() - started) * 1000), "step_index": step_index,
            }
            if (allow_checkpoint_recovery and not checkpoint_recovery
                    and budget.calls_this_turn == calls_before_request < budget.max_calls_per_turn
                    and not self.run_is_stale(message, run_version)
                    and (reason := _planner_recovery_reason(exc, diagnostics))):
                self.trace_recorder.record(trace_id, "llm_planner_recovery_requested", {
                    **failure, "reason": reason,
                }, level="WARN")
                self.notify_runtime_attention(message, trace_id=trace_id, run_id=run_id, run_version=run_version,
                                              reason="planner_timeout" if reason == "transport_timeout" else reason,
                                              retrying=True)
                return ModelActionStep(action=None, planner_recovery_reason=reason)
            self.trace_recorder.record(
                trace_id,
                "llm_error",
                failure,
                level="ERROR",
            )
            return self._stop_for_human(
                message,
                trace_id=trace_id,
                reason="llm_error",
                run_id=run_id,
                run_version=run_version,
            )

        elapsed_ms = int((time.perf_counter() - started) * 1000)
        self.trace_recorder.record(
            trace_id,
            "llm_response",
            {"content": raw_response, "elapsed_ms": elapsed_ms, "step_index": step_index,
             # 元数据随本次返回值流转，不读取共享客户端“最后响应”，避免并发串记录。
             "completion_diagnostics": completion_diagnostics(raw_response),
             "response_source": model_response_source(raw_response, trace_id=trace_id, step_index=step_index)},
        )
        self._emit(
            "after_llm_response",
            trace_id=trace_id,
            payload={"step_index": step_index, "elapsed_ms": elapsed_ms, "raw_response": raw_response},
        )
        action, errors, repairs = parse_action_with_repairs(
            raw_response, turn_tool_evidence=turn_tool_evidence,
            previous_step_tool_results=previous_step_tool_results,
        )
        if repairs:
            self.trace_recorder.record(
                trace_id,
                "action_contract_repaired",
                {"repairs": repairs, "step_index": step_index},
                level="WARN",
            )
        if not errors and (duplicate_reason := self._duplicate_tool_reason_error(action)):
            action = contract_error_action()
            errors = [duplicate_reason]
        return ModelActionStep(action=action, raw_response=raw_response, errors=errors)

    def _should_escalate_thinking(
        self,
        *,
        checkpoint_recovery: str,
        previous_step_tool_results: list[ToolResult] | None,
    ) -> bool:
        """主 Agent 常规轮保持无思考；仅在恢复重试、合同纠偏、审查打回或工具报错时按需开启低强度思考。"""
        if not should_escalate_thinking_for_client(self.llm_client):
            return False
        if checkpoint_recovery:
            return True
        for result in previous_step_tool_results or ():
            if result.name in {"action_contract_error", "objective_continuation_guard", "progress_guard"}:
                return True
            if (
                result.name == "customer_visible_content_review"
                and isinstance(result.result, dict)
                and result.result.get("approved") is False
            ):
                return True
            if not result.allowed or bool(result.error):
                return True
        return False

    def _complete_action_request(
        self, message: UserMessage, *, built_messages: list[dict[str, str]], trace_id: str,
        run_id: str, run_version: int, step_index: int, budget: TokenBudget, continuation: str,
        recovery_reserved: bool, escalate_thinking: bool = False,
        on_content_progress: Callable[[str], None] | None = None,
    ) -> str:
        """收到真实读取或写入结果后优先完成一次主请求，必要时在原期限内重投同一输入。"""
        deadline = time.monotonic() + self.llm_timeout_seconds
        # 后续步骤带有已执行工具的结果。给首请求连续的时间，避免外层预留和 HTTP
        # 层重试各拆一次，使供应商始终来不及返回响应头。重投只使用剩余时间和额度。
        first_timeout = self.llm_timeout_seconds * 0.8 if recovery_reserved else self.llm_timeout_seconds
        is_http_client = isinstance(self.llm_client, OpenAICompatibleAgentClient)
        extra_kwargs: dict[str, Any] = {}
        if is_http_client:
            if escalate_thinking:
                extra_kwargs.update(thinking_mode_override="enabled", reasoning_effort_override="low")
            if on_content_progress is not None:
                extra_kwargs["on_content_progress"] = on_content_progress
        try:
            if continuation and is_http_client:
                return self.llm_client.complete(
                    built_messages, trace_id=trace_id, timeout_seconds=first_timeout,
                    reserve_retry_time=False, **extra_kwargs,
                )
            if extra_kwargs:
                return self.llm_client.complete(
                    built_messages, trace_id=trace_id, timeout_seconds=first_timeout, **extra_kwargs,
                )
            return self.llm_client.complete(built_messages, trace_id=trace_id, timeout_seconds=first_timeout)
        except Exception as error:
            if (not recovery_reserved or not is_completion_transport_timeout(error)
                    or self.run_is_stale(message, run_version) or time.monotonic() >= deadline):
                raise
            decision = budget.reserve(built_messages)
            self.trace_recorder.record(trace_id, "budget_checked", decision.to_dict())
            if not decision.allowed:
                raise
            self.trace_recorder.record(trace_id, "llm_transport_timeout_before_recovery", {
                "step_index": step_index, "error_type": type(error).__name__,
                "completion_diagnostics": completion_diagnostics(error),
            }, level="WARN")
            self.notify_runtime_attention(message, trace_id=trace_id, run_id=run_id, run_version=run_version,
                                          reason="planner_timeout", retrying=True)
            remaining = deadline - time.monotonic()
            if remaining <= 0 or self.run_is_stale(message, run_version):
                raise
            self.trace_recorder.record(trace_id, "llm_request_started", {
                "step_index": step_index, "recovery": continuation, "timeout_seconds": remaining,
                **({"thinking_escalated": True} if escalate_thinking else {}),
            })
            # 给保留的一次网络请求使用剩余时限，避免在最后一个短窗口内再对半拆分。
            if is_http_client:
                return self.llm_client.complete_once(
                    built_messages, trace_id=trace_id, timeout_seconds=max(0.0, deadline - time.monotonic()),
                    **extra_kwargs,
                )
            return self.llm_client.complete(built_messages, trace_id=trace_id, timeout_seconds=max(0.0, deadline - time.monotonic()))

    def _duplicate_tool_reason_error(self, action: AgentAction) -> str | None:
        """仅识别复制到业务参数的外层理由，保留原提案并要求模型重提完整动作。"""
        # 只处理单工具动作，批次中的其他调用仍按原来的独立网关规则执行。
        if len(action.tool_calls) != 1:
            return None
        call = action.tool_calls[0]
        duplicate = call.arguments.get("reason")
        if not isinstance(duplicate, str) or not duplicate.strip() or duplicate != call.reason:
            return None
        definition = self.tool_execution_service.tool_gateway.tools.get(call.name)
        if definition is None:
            return None
        schema = definition.schema
        if schema.get("additionalProperties") is not False or "reason" in (schema.get("properties") or {}):
            return None
        # 副本仅用来确认其余参数均有效，实际参数不改写；其他参数错误仍由网关处理。
        business_arguments = {key: value for key, value in call.arguments.items() if key != "reason"}
        if validate_schema(business_arguments, schema) is not None:
            return None
        return (
            f"tool_calls[1].arguments.reason duplicates the outer reason for {call.name}. "
            "Regenerate the complete action with reason only on the outer tool call; preserve the business arguments."
        )

    def record_action_contract_feedback(
        self,
        message: UserMessage,
        *,
        trace_id: str,
        raw_response: str,
        errors: list[str],
        step_index: int,
    ) -> list[ToolResult]:
        """把拒绝和修复反馈绑定到同一次返回值；连续相同错误不能冒用先前步骤的来源。"""

        response_source = model_response_source(raw_response, trace_id=trace_id, step_index=step_index)
        self.trace_recorder.record(
            trace_id,
            "action_contract_error",
            {"errors": errors, "step_index": step_index, "response_source": deepcopy(response_source)},
            level="WARN",
        )
        feedback = ToolResult(
            name="agent_action_contract",
            called=False,
            allowed=False,
            result={
                "errors": list(errors),
                "raw_response": raw_response,
                "response_source": deepcopy(response_source),
                "instruction": (
                    "Regenerate one complete AgentAction JSON object from scratch; do not copy malformed fragments. "
                    "Every JSON object member must be key:value. objective_state.known_facts must be an object such as "
                    "{\"fact_name\": \"fact value\"}; never use set-like {\"fact A\", \"fact B\"}. "
                    "All list fields, including objective_plan[].depends_on, must use arrays. "
                    "Each fact_assertions[].scope.call_id must exactly match one actual tool_calls[].call_id in this new action; "
                    "use the error's valid IDs, never a plan step ID or an earlier action's ID. Do not silently reassign facts to a different target. "
                    "If waiting for user, use objective_status=waiting_user; an explicit silent decision needs response_mode=silent and silence_reason. "
                    "No tool call from this rejected action executed. Keep the original customer goal and any still-needed "
                    "authorized operation. If a tool is still needed, submit it in a valid action with "
                    "objective_status=needs_tool and reply_to_user=\"\". Wait for its real result before replying."
                ),
            },
            error="AgentAction contract invalid: " + "; ".join(errors),
        )
        # 反馈对象还会进入后续执行和checkpoint；审计事件必须保留独立来源快照。
        self.trace_recorder.record(trace_id, "contract_error_feedback", deepcopy(feedback.to_dict()), level="WARN")
        self.store.append_tool_turn(
            message.conversation_id,
            json.dumps([feedback.to_dict()], ensure_ascii=False),
            trace_id,
        )
        return [feedback]

    def record_objective_continuation_feedback(
        self,
        message: UserMessage,
        *,
        trace_id: str,
        action: AgentAction,
        continuation: dict[str, Any],
        step_index: int,
    ) -> ToolResult:
        """记录objectivecontinuationfeedback，形成后续决策和审计所需的持久证据。

"""

        feedback = continuation_feedback(action, continuation)
        payload = {
            "step_index": step_index,
            "action_status": action.objective_status,
            "continuation": continuation,
        }
        self.trace_recorder.record(trace_id, "objective_continuation_rejected", payload, level="WARN")
        self.trace_recorder.record(trace_id, "tool_result", feedback.to_dict(), level="WARN")
        self.store.append_tool_turn(
            message.conversation_id,
            json.dumps([feedback.to_dict()], ensure_ascii=False),
            trace_id,
        )
        return feedback

    def trace_action_plan(
        self,
        action: AgentAction,
        *,
        trace_id: str,
        step_index: int,
        previous_tool_result_count: int,
    ) -> None:
        """记录模型的目标、计划和选定的工具以供审计。"""

        self.trace_recorder.record(trace_id, "action_proposed", action.to_dict())
        self.trace_recorder.record(
            trace_id,
            "objective_plan_proposed",
            {
                "step_index": step_index,
                "goal": action.goal,
                "objective_status": action.objective_status,
                "objective_state": dict(action.objective_state),
                "objective_plan": [dict(item) for item in action.objective_plan],
                "plan_revision_reason": action.plan_revision_reason,
                "previous_tool_result_count": previous_tool_result_count,
                "tool_call_names": [call.name for call in action.tool_calls],
            },
        )
        self._emit(
            "after_action_proposed",
            trace_id=trace_id,
            payload={"step_index": step_index, "action": action.to_dict()},
        )

    def process_action(
        self,
        action: AgentAction,
        *,
        message: UserMessage,
        trace_id: str,
        context_payload: dict[str, Any],
        previous_pending_tool_results: list[ToolResult],
        step_index: int,
        budgets: TurnBudgets,
        run_id: str,
        run_version: int,
    ) -> ActionProcessingResult:
        """按动作形态动态分流：有 ``tool_calls`` 走工具链，否则走最终回复链。"""

        if action.tool_calls:
            return self.process_tool_action(
                action,
                message=message,
                trace_id=trace_id,
                context_payload=context_payload,
                previous_pending_tool_results=previous_pending_tool_results,
                step_index=step_index,
                budgets=budgets,
                run_id=run_id,
                run_version=run_version,
            )
        return self.process_reply_action(
            action,
            message=message,
            trace_id=trace_id,
            context_payload=context_payload,
            budgets=budgets,
            step_index=step_index,
            run_id=run_id,
            run_version=run_version,
        )

    def process_tool_action(self, action: AgentAction, **kwargs: Any) -> ActionProcessingResult:
        """处理工具动作，将输入转换为受控的下一步结果。

"""

        return self._visible_service().process_tool_action(
            action,
            processor=self.customer_visible_processor(),
            **kwargs,
        )

    def process_reply_action(self, action: AgentAction, **kwargs: Any) -> ActionProcessingResult:
        """处理reply动作，将输入转换为受控的下一步结果。

"""

        return self._visible_service().process_reply_action(
            action,
            processor=self.customer_visible_processor(),
            **kwargs,
        )

    @staticmethod
    def attach_content_review_proof(action: AgentAction, *, trace_id: str) -> AgentAction:
        return attach_content_review_proof(action, trace_id=trace_id)

    def apply_customer_visible_rewrites(
        self, action: AgentAction, result: ToolResult, *, trace_id: str
    ) -> AgentAction:
        """应用客户客户可见rewrites规则，并保持领域状态合法。"""
        return self._visible_service().apply_customer_visible_rewrites(
            action, result, trace_id=trace_id
        )

    @staticmethod
    def customer_visible_rewrites(result: ToolResult) -> dict[str, str]:
        return customer_visible_rewrites(result)

    def run_is_stale(self, message: UserMessage, run_version: int) -> bool:
        return self._visible_service().run_is_stale(message, run_version)

    def append_pending_assistant_turn(
        self,
        conversation_id: str,
        text: str,
        trace_id: str,
        *,
        run_id: str,
        run_version: int,
        source_message: UserMessage,
    ) -> None:
        """追加pendingassistantturn，保留原有时间顺序和审计信息。"""
        self._visible_service().append_pending_assistant_turn(
            conversation_id,
            text,
            trace_id,
            run_id=run_id,
            run_version=run_version,
            source_message=source_message,
        )

    def customer_visible_processor(self) -> CustomerVisibleProcessor:
        """为此动作构建一次性文本生成/审核处理器。"""

        return CustomerVisibleProcessor(
            llm_client=self.llm_client,
            trace_recorder=self.trace_recorder,
            timeout_seconds=self.llm_timeout_seconds,
            text_generation_enabled=self.customer_visible_text_generation_enabled,
            text_generation_client=self.customer_visible_text_generation_client,
            text_generation_prompt_path=self.customer_visible_text_generation_prompt_path,
            review_enabled=self.reply_self_review_enabled,
            review_client=self.reply_self_review_client,
            review_timeout_seconds=self.reply_self_review_timeout_seconds,
            review_prompt_path=self.reply_self_review_prompt_path,
            reply_polish_client=self.reply_polish_client,
            reply_polish_prompt_path=self.reply_polish_prompt_path,
            reply_polish_timeout_seconds=self.reply_polish_timeout_seconds,
        )

    def review_customer_visible_content(
        self,
        *,
        message: UserMessage,
        trace_id: str,
        action: AgentAction,
        review_items: list[dict[str, Any]],
        context_payload: dict[str, Any],
        turn_budget: TokenBudget,
        review_scope: str,
    ) -> ToolResult | None:
        """为应用入口执行统一的客户可见内容审查，返回结构化安全结果。"""

        return self.customer_visible_processor().run_content_review(
            message=message,
            trace_id=trace_id,
            action=action,
            review_items=review_items,
            context_payload=context_payload,
            turn_budget=turn_budget,
            review_scope=review_scope,
        )

    def build_speculative_review_preparer(
        self,
        *,
        message: UserMessage,
        trace_id: str,
        context_payload: dict[str, Any],
        review_budget: TokenBudget,
    ) -> Callable[[AgentAction], tuple[Any, list[dict[str, str]], float, TokenBudget | None] | None] | None:
        """为主循环步骤提供无副作用的独立话术审查预热构造器。

        仅当审查器使用真实 HTTP 客户端且不与单并发槽位的主客户端自竞争时启用，
        避免消耗单测 ``StaticAgentClient`` 的顺序队列或阻塞唯一的提供方信号量。
        """
        if not self.reply_self_review_enabled:
            return None
        review_client = self.reply_self_review_client or self.llm_client
        if not isinstance(review_client, OpenAICompatibleAgentClient):
            return None
        if review_client is self.llm_client and int(review_client.config.max_concurrency) < 2:
            return None
        processor = self.customer_visible_processor()
        visible_service = self._visible_service()

        def prepare(preview_action: AgentAction) -> tuple[Any, list[dict[str, str]], float, TokenBudget | None] | None:
            result = visible_service.prepare_speculative_reply_review(
                preview_action,
                processor=processor,
                message=message,
                trace_id=trace_id,
                context_payload=context_payload,
            )
            if result is None:
                return None
            client, timeout_seconds, messages = result
            return client, messages, timeout_seconds, review_budget

        return prepare

    def _visible_service(self) -> CustomerVisibleActionService:
        return CustomerVisibleActionService(
            store=self.store,
            trace_recorder=self.trace_recorder,
            tool_execution_service=self.tool_execution_service,
            hook_manager=self.hook_manager,
            attention_handler=self.attention_handler,
        )

    def notify_runtime_attention(self, message: UserMessage, *, trace_id: str, run_id: str, run_version: int,
                                 reason: str, retrying: bool) -> None:
        """把运行故障交给持久待办和通道，独立于店家业务意图。"""
        if self.attention_handler is not None:
            self.attention_handler(message, trace_id, run_id, run_version, reason, retrying)

    def _stop_for_human(
        self,
        message: UserMessage,
        *,
        trace_id: str,
        reason: str,
        run_id: str,
        run_version: int,
    ) -> ModelActionStep:
        self.notify_runtime_attention(message, trace_id=trace_id, run_id=run_id, run_version=run_version,
                                      reason=reason.split(":", 1)[0], retrying=False)
        reply = CUSTOMER_EXECUTION_FAILURE_REPLY
        self.trace_recorder.record(
            trace_id,
            "final_output",
            {"reply": reply, "reason": reason},
            level="WARN",
        )
        self.append_pending_assistant_turn(
            message.conversation_id,
            reply,
            trace_id,
            run_id=run_id,
            run_version=run_version,
            source_message=message,
        )
        return ModelActionStep(action=None, final_reply=reply, stop_loop=True)

    def _emit(self, event_name: str, *, trace_id: str, payload: dict[str, Any]) -> None:
        if self.hook_manager is not None:
            self.hook_manager.emit(event_name, trace_id=trace_id, payload=payload)


__all__ = ["ActionProcessor"]
