"""组装并驱动麻将运营智能体运行时，负责消息入口、会话协调、幂等恢复和主循环调度。

导航：生产环境由 ``scripts.agent_runtime_app.build_runtime`` 构造本模块的
``AgentRuntime``；需要开放式主 Agent 决策的消息进入 ``handle_user_message``，再由
``AgentLoop`` 迭代；托管群的确定性动作可能在群 Handler 提前结束。这里负责可靠性
机制和组件连线，不承载具体麻将规则。
"""

from __future__ import annotations

import os
import uuid
import math
from copy import deepcopy
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from .agent_state import AgentRunState, AgentRunStatus, restore_user_message, restore_transition
from .budget import TokenBudget
from .customer_visible_contract import CUSTOMER_EXECUTION_FAILURE_REPLY
from .channel_events import handle_channel_event
from .domains.context_builders import AgentContextBuilder
from .coordination import CoordinationManager, default_coordination_manager
from .copywriting import DEFAULT_CUSTOMER_VISIBLE_TEXT_PROMPT_PATH
from .forwarded_reference import FORWARDED_SOURCE, forwarded_reference_digest
from .hooks import HookManager
from .group_chat import GroupBoardTrigger
from .llm import AgentLLMClient, OpenAICompatibleAgentClient
from .matching import MatchTrigger, OutboundDispatcher
from .models import AgentAction, AgentRuntimeResult, SystemTriggerMessage, UserMessage
from .services import (
    ActionProcessor,
    AgentLoop,
    AgentRunStateManager,
    ContextLifecycleManager,
    ToolExecutionService,
)
from .stores import AgentStore
from .stores.memory import InMemoryAgentStore
from .summary import ContextSummaryManager
from .task_context import TaskContextManager
from .domains.tools import ToolGateway
from .tracing import InMemoryTraceRecorder
from .visibility import (
    DEFAULT_REPLY_POLISH_PROMPT_PATH,
    DEFAULT_REPLY_SELF_REVIEW_PROMPT_PATH,
    build_reply_self_review_payload,
    normalize_item_reviews,
)


@dataclass(slots=True)
class AgentRuntime:
    """麻将运营智能体的统一运行入口，负责可靠接收消息并把决策交给主循环。

    上游：私聊/API 聚合结果、群聊 Handler 与系统调度任务。下游：``AgentLoop``、
    Store、上下文和工具服务。生产实现注入 ``SQLiteAgentStore``；字段默认的
    ``InMemoryAgentStore`` 主要方便测试和本地嵌入。
    """

    llm_client: AgentLLMClient
    store: AgentStore = field(default_factory=InMemoryAgentStore)
    tool_gateway: ToolGateway | None = None
    trace_recorder: Any = field(default_factory=InMemoryTraceRecorder)
    token_budget: TokenBudget = field(default_factory=TokenBudget)
    review_token_budget: TokenBudget = field(default_factory=TokenBudget)
    customer_visible_text_generation_token_budget: TokenBudget = field(default_factory=TokenBudget)
    max_steps: int = 8
    repeated_observation_limit: int = 2
    consecutive_no_progress_limit: int = 2
    max_progress_replans: int = 1
    max_cycle_period: int = 3
    max_parallel_read_tools: int = 4
    llm_timeout_seconds: float = 45.0
    agent_run_lease_seconds: int = 120
    agent_run_max_attempts: int = 3
    context_summary_preemptive_ratio: float = 0.85
    task_context_idle_seconds: int = 4 * 60 * 60
    # 独立话术生成只用于工具邀请/外发草稿；最终主回复由主Agent原稿直接进入独立审查。
    customer_visible_text_generation_enabled: bool = False
    customer_visible_text_generation_client: AgentLLMClient | None = None
    customer_visible_text_generation_prompt_path: Path = DEFAULT_CUSTOMER_VISIBLE_TEXT_PROMPT_PATH
    owner_style_profile_path: Path | None = None
    reply_self_review_enabled: bool = False
    reply_self_review_client: AgentLLMClient | None = None
    reply_self_review_timeout_seconds: float | None = None
    reply_self_review_prompt_path: Path = DEFAULT_REPLY_SELF_REVIEW_PROMPT_PATH
    reply_polish_client: AgentLLMClient | None = None
    reply_polish_prompt_path: Path = DEFAULT_REPLY_POLISH_PROMPT_PATH
    reply_polish_timeout_seconds: float = 8.0
    creation_authorization_client: AgentLLMClient | None = None
    table_availability_client: AgentLLMClient | None = None
    participation_authorization_client: AgentLLMClient | None = None
    context_summary_manager: ContextSummaryManager | None = None
    recovered_result_handler: Callable[[UserMessage, AgentRuntimeResult, AgentRunState], None] | None = None
    hook_manager: HookManager = field(default_factory=HookManager)
    coordination_manager: CoordinationManager | None = None
    context_builder: AgentContextBuilder = field(init=False)
    context_lifecycle: ContextLifecycleManager = field(init=False)
    task_context_manager: TaskContextManager = field(init=False)
    tool_execution_service: ToolExecutionService = field(init=False)
    action_processor: ActionProcessor = field(init=False)
    run_state_manager: AgentRunStateManager = field(init=False)
    agent_loop: AgentLoop = field(init=False)
    outbound_dispatcher: OutboundDispatcher = field(init=False)
    match_trigger: MatchTrigger = field(init=False)
    group_board_trigger: GroupBoardTrigger = field(init=False)

    def __post_init__(self) -> None:
        """组装一次运行所需的可靠性组件，并把业务能力挂到统一主循环上。

        导航：dataclass 构造完成后 Python 自动调用本方法；所有 ``init=False``
        组件都在这里获得真实实现。``AgentRuntime`` 是组合根而不是业务决策者：
        模型决策、上下文构建、
        工具执行、运行检查点、主动通知分别由独立组件承担，这里只负责连线，
        从而避免把麻将领域判断重新堆回运行时入口。
        """
        if self.reply_self_review_timeout_seconds is not None and (
            isinstance(self.reply_self_review_timeout_seconds, bool)
            or not isinstance(self.reply_self_review_timeout_seconds, (int, float))
            or not math.isfinite(self.reply_self_review_timeout_seconds)
            or self.reply_self_review_timeout_seconds <= 0
        ):
            raise ValueError("reply_self_review_timeout_seconds must be finite and positive")
        if self.tool_gateway is None:
            self.tool_gateway = ToolGateway(self.store)
        if self.coordination_manager is None:
            self.coordination_manager = default_coordination_manager(self.store)
        if self.context_summary_manager is not None:
            self.context_summary_manager.input_receipt_lock = self.input_receipt_lock
        if self.tool_gateway.trace_recorder is None:
            self.tool_gateway.trace_recorder = self.trace_recorder
        self.context_builder = AgentContextBuilder(
            self.store,
            self.tool_gateway,
            owner_style_profile_path=self.owner_style_profile_path,
        )
        self.task_context_manager = TaskContextManager(
            self.store,
            idle_reset_seconds=self.task_context_idle_seconds,
        )
        self.context_lifecycle = ContextLifecycleManager(
            context_builder=self.context_builder,
            trace_recorder=self.trace_recorder,
            context_summary_manager=self.context_summary_manager,
            context_summary_preemptive_ratio=self.context_summary_preemptive_ratio,
            hook_manager=self.hook_manager,
        )
        # 真实 HTTP 链路用独立的短上下文核对写授权，话术审查开关不影响写边界。
        # 支持透传观测/指标包装器（如并发评测的 ObservedLLMClient.delegate），避免包装层导致独立核验器静默缺失。
        base_http_client = self.llm_client
        for _ in range(4):
            if isinstance(base_http_client, OpenAICompatibleAgentClient):
                break
            base_http_client = getattr(base_http_client, "delegate", None)
        if isinstance(base_http_client, OpenAICompatibleAgentClient):
            # 独立写授权小判定默认关闭思考以控延迟与开销；排障或回放需要时可通过环境变量显式开启。
            auth_thinking_mode = os.getenv("MAHJONG_AUTH_REVIEW_LLM_THINKING_MODE", "disabled")
            auth_reasoning_effort = (
                os.getenv("MAHJONG_AUTH_REVIEW_LLM_REASONING_EFFORT", "low")
                if auth_thinking_mode == "enabled"
                else None
            )
            auth_max_tokens = 4096 if auth_thinking_mode == "enabled" else 1200
            config = replace(
                base_http_client.config,
                max_tokens=auth_max_tokens,
                temperature=0,
                response_format="json_object",
                thinking_mode=auth_thinking_mode,
                reasoning_effort=auth_reasoning_effort,
            )
            if self.creation_authorization_client is None:
                self.creation_authorization_client = OpenAICompatibleAgentClient(config)
            if self.table_availability_client is None:
                # 开场核验需要辨别多个钟点的用途，开启思考时保留 4096 输出额度，常规关思考保留 1600。
                avail_max_tokens = 4096 if auth_thinking_mode == "enabled" else 1600
                self.table_availability_client = OpenAICompatibleAgentClient(replace(config, max_tokens=avail_max_tokens))
            if self.participation_authorization_client is None:
                self.participation_authorization_client = OpenAICompatibleAgentClient(config)
        # 生产默认 llm_timeout_seconds<=90s 时维持建局 45s、开场/退席 20s 时限；
        # 调用方显式拉高总时限（>90s，如慢网关评测）时统一放宽至 180s，避免慢响应触发假性核验不可用。
        elevated = self.llm_timeout_seconds > 90.0
        creation_cap = 180.0 if elevated else 45.0
        short_auth_cap = 180.0 if elevated else 20.0
        creation_review_timeout = min(self.llm_timeout_seconds, creation_cap) if self.creation_authorization_client else 0.0
        availability_review_timeout = min(self.llm_timeout_seconds, short_auth_cap) if self.table_availability_client else 0.0
        participation_review_timeout = min(self.llm_timeout_seconds, short_auth_cap)
        self.tool_execution_service = ToolExecutionService(
            store=self.store,
            tool_gateway=self.tool_gateway,
            trace_recorder=self.trace_recorder,
            hook_manager=self.hook_manager,
            max_parallel_read_tools=self.max_parallel_read_tools,
            input_receipt_lock=self.input_receipt_lock,
            creation_authorization_client=self.creation_authorization_client,
            creation_authorization_timeout_seconds=creation_review_timeout,
            table_availability_client=self.table_availability_client,
            table_availability_timeout_seconds=availability_review_timeout,
            participation_authorization_client=self.participation_authorization_client,
            participation_authorization_timeout_seconds=participation_review_timeout,
        )
        self.action_processor = ActionProcessor(
            llm_client=self.llm_client,
            store=self.store,
            trace_recorder=self.trace_recorder,
            tool_execution_service=self.tool_execution_service,
            llm_timeout_seconds=self.llm_timeout_seconds,
            customer_visible_text_generation_enabled=self.customer_visible_text_generation_enabled,
            customer_visible_text_generation_client=self.customer_visible_text_generation_client,
            customer_visible_text_generation_prompt_path=self.customer_visible_text_generation_prompt_path,
            reply_self_review_enabled=self.reply_self_review_enabled,
            reply_self_review_client=self.reply_self_review_client,
            reply_self_review_timeout_seconds=self.reply_self_review_timeout_seconds,
            reply_self_review_prompt_path=self.reply_self_review_prompt_path,
            reply_polish_client=self.reply_polish_client,
            reply_polish_prompt_path=self.reply_polish_prompt_path,
            reply_polish_timeout_seconds=self.reply_polish_timeout_seconds,
            hook_manager=self.hook_manager,
            attention_handler=self._request_runtime_attention,
        )
        # 审查启用时覆盖首次调用和一次传输超时后的重试，避免恢复器接管仍在审查的执行。
        # 未配置专用超时时，审查沿用主模型的单次超时；关闭审查时保留主执行和授权检查的租约。
        review_timeout = 0.0
        if self.reply_self_review_enabled:
            review_timeout = self.reply_self_review_timeout_seconds or self.llm_timeout_seconds
        self.run_state_manager = AgentRunStateManager(
            store=self.store,
            trace_recorder=self.trace_recorder,
            lease_seconds=max(
                int(self.agent_run_lease_seconds),
                int(self.llm_timeout_seconds * 2) + 30,
                math.ceil(self.llm_timeout_seconds + 2 * review_timeout + creation_review_timeout
                          + availability_review_timeout) + 30,
            ),
            max_attempts=self.agent_run_max_attempts,
        )
        self.agent_loop = AgentLoop(
            store=self.store,
            trace_recorder=self.trace_recorder,
            context_lifecycle=self.context_lifecycle,
            action_processor=self.action_processor,
            task_context_manager=self.task_context_manager,
            token_budget=self.token_budget,
            review_token_budget=self.review_token_budget,
            text_generation_token_budget=self.customer_visible_text_generation_token_budget,
            max_steps=self.max_steps,
            repeated_observation_limit=self.repeated_observation_limit,
            consecutive_no_progress_limit=self.consecutive_no_progress_limit,
            max_progress_replans=self.max_progress_replans,
            max_cycle_period=self.max_cycle_period,
            hook_manager=self.hook_manager,
            run_state_manager=self.run_state_manager,
        )
        self.outbound_dispatcher = OutboundDispatcher(
            store=self.store,
            system_trigger_handler=self.handle_system_trigger,
            trace_recorder=self.trace_recorder,
        )
        self.match_trigger = MatchTrigger(
            store=self.store,
            dispatcher=self.outbound_dispatcher,
            trace_recorder=self.trace_recorder,
        )
        self.group_board_trigger = GroupBoardTrigger(
            store=self.store,
            trace_recorder=self.trace_recorder,
        )
        # 导航：这是间接调用关系。工具执行服务 emit 后，HookManager 才依次调用
        # 匹配触发器和群看板触发器，所以 VSCode 的“查找引用”未必能显示完整链路。
        self.hook_manager.register("after_tool_execute", self.match_trigger)
        self.hook_manager.register("after_tool_execute", self.group_board_trigger)

    def conversation_lock(self, conversation_id: str) -> Any:
        """返回所有消息入口共用的会话协调锁，保证同会话有序。"""

        manager = self.coordination_manager
        if manager is None:
            raise RuntimeError("AgentRuntime coordination manager is not initialized")
        return manager.lock(f"conversation:{conversation_id or 'default'}")

    def input_receipt_lock(self, conversation_id: str) -> Any:
        """短接收锁与长运行锁分离，使新输入可在旧模型请求尚未返回时持久化。"""
        return self.coordination_manager.lock(f"conversation-input:{conversation_id or 'default'}")

    def _cached_message_result(self, message: UserMessage, *, message_key: str, trace_id: str) -> AgentRuntimeResult | None:
        """返回已完成的幂等结果；接收锁前后共用同一审计语义。"""
        cached = self.store.idempotent_message_result(message_key)
        if cached is None:
            return None
        self.trace_recorder.record(trace_id, "user_input", {"message": message.to_dict()})
        self.trace_recorder.record(trace_id, "message_deduplicated", {
            "message_id": message.message_id, "message_idempotency_key": message_key,
            "original_trace_id": cached.trace_id,
        })
        self.trace_recorder.record(trace_id, "final_output", {"reply": cached.final_reply, "reason": "message_deduplicated"})
        return cached

    def receive_user_message(self, message: UserMessage, *, trace_id: str | None = None,
                             expected_conversation_version: int | None = None) -> dict[str, Any]:
        """仅短锁持久接收原文和版本，不调用模型、网络、Hook 或长运行锁。

        调用方可在自己的顺序边界内提前接收，再将同一来源 ID 交给 handle。返回值
        只用于审计，不作为外部票据；handle 不接受调用方传入的版本或 receipt。
        """
        public_metadata = dict(message.metadata or {})
        for name in ("_trusted_source_task_context_id", "input_receipt_key", "input_receipt_quoted_message",
                     "conversation_version", "task_context_id", "run_id", "run_version",
                     "input_receipt_preparation", "input_receipt_hooks_dispatched"):
            public_metadata.pop(name, None)
        message.metadata = public_metadata
        actual_trace_id = trace_id or f"trace_{uuid.uuid4().hex[:12]}"
        message_key = message_idempotency_key(message)
        transitions = []
        prepared = None
        preparation_snapshot = None
        event_handled = False
        with self.input_receipt_lock(message.conversation_id):
            existing = self.store.find_conversation_turn(message.conversation_id, message_id=message.message_id or message_key)
            received = existing is not None and existing.sender_id == message.sender_id and existing.metadata.get("input_receipt_key") == message_key
            current_version = self.store.conversation_version(message.conversation_id)
            if (expected_conversation_version is not None and current_version != expected_conversation_version
                    and (not received or existing.metadata.get("conversation_version") != current_version)):
                # 入口重试的分类不持接收锁，较新的来话若抢先到达，旧结果不可反过来覆盖它。
                return {"superseded": True, "conversation_version": current_version}
            if received:
                metadata = {key: value for key, value in existing.metadata.items() if key not in {
                    "input_receipt_key", "input_receipt_quoted_message", "input_receipt_preparation", "input_receipt_hooks_dispatched",
                    "conversation_version", "task_context_id", "source_message_id",
                }}
                # 预受理及重试都使用首条回执。只有本次附带的资料与受理指纹一致，才恢复给本轮模型。
                digest = metadata.pop("_forwarded_reference_digest", None)
                reference = message.metadata.get(FORWARDED_SOURCE)
                if digest and isinstance(reference, dict) and forwarded_reference_digest(reference) == digest:
                    metadata[FORWARDED_SOURCE] = reference
                message = restore_user_message({
                    "conversation_id": message.conversation_id, "sender_id": existing.sender_id,
                    "sender_name": existing.sender_name, "text": existing.content, "message_id": message.message_id,
                    "sent_at": existing.occurred_at.isoformat(), "metadata": metadata,
                    "quoted_message": existing.metadata.get("input_receipt_quoted_message"),
                })
            cached = self.store.idempotent_message_result(message_key)
            if cached is not None:
                version = int(existing.metadata["conversation_version"]) if received else self.store.conversation_version(message.conversation_id)
                return {"conversation_id": message.conversation_id, "message_id": message.message_id,
                        "trace_id": existing.trace_id if received else cached.trace_id, "conversation_version": version,
                        "accepted": False, "message": message.to_dict(), "task_preparation": None,
                        "state_transitions": [], "event_handled": False}
            event_result = handle_channel_event(self, message, trace_id=actual_trace_id)
            if event_result is not None:
                self.store.remember_message_result(message_key, event_result)
                version = self.store.conversation_version(message.conversation_id)
                added = True
                event_handled = True
                transitions.extend(event_result.state_transitions)
            else:
                if not received:
                    prepared = self.task_context_manager.prepare(message, trace_id=actual_trace_id)
                    preparation_snapshot = prepared.to_dict()
                    transitions.extend(prepared.transitions)
                    self.trace_recorder.record(actual_trace_id, "task_context_prepared", preparation_snapshot)
                version, version_transition, added, counts, superseded = self.store.accept_user_input(
                    message, trace_id=actual_trace_id, message_key=message_key,
                    preparation=preparation_snapshot,
                )
                if added:
                    transitions.append(version_transition)
                    self.trace_recorder.record(actual_trace_id, "user_input", {"message": message.to_dict()})
                    # Store已原子接收并废弃旧pending；这里只回放真实迁移，不另做第二次清理。
                    transitions.extend(superseded)
                    self.trace_recorder.record(actual_trace_id, "conversation_version_advanced", {
                        "conversation_id": message.conversation_id, "run_version": version, "transition": version_transition.to_dict(),
                    })
                    self.trace_recorder.record(actual_trace_id, "pending_outputs_superseded", {
                        "conversation_id": message.conversation_id, "run_version": version, "counts": counts,
                        "transitions": [item.to_dict() for item in superseded],
                    })
        return {"conversation_id": message.conversation_id, "message_id": message.message_id,
                "trace_id": existing.trace_id if received else actual_trace_id, "conversation_version": version,
                "accepted": added, "message": message.to_dict(), "task_preparation": preparation_snapshot,
                "state_transitions": [item.to_dict() for item in transitions], "event_handled": event_handled}

    def handle_user_message(self, message: UserMessage, *, trace_id: str | None = None,
                            expected_conversation_version: int | None = None) -> AgentRuntimeResult:
        """复用无慢调用的接收入口，再按持久 receipt 串行执行最新目标。

        外部只提供原消息及可选审计 trace，不能提供版本票据；提前接收或同 ID 重试
        都读取首次原文和后端版本，不重复推进版本，也不等待旧计划全部完成。
        """
        actual_trace_id = trace_id or f"trace_{uuid.uuid4().hex[:12]}"
        receipt = self.receive_user_message(message, trace_id=actual_trace_id,
            **({"expected_conversation_version": expected_conversation_version}
               if expected_conversation_version is not None else {}))
        if receipt.get("superseded"):
            self.trace_recorder.record(actual_trace_id, "final_output", {"reply": "", "reason": "input_receipt_superseded"})
            return AgentRuntimeResult(trace_id=actual_trace_id, conversation_id=message.conversation_id,
                                      final_reply="", status="superseded")
        message = restore_user_message(receipt["message"])
        message_key = message_idempotency_key(message)
        run_version = receipt["conversation_version"]
        run_id = f"run_{uuid.uuid4().hex[:12]}"
        receipt_transitions = [restore_transition(item) for item in receipt["state_transitions"]]
        self._emit_hook("message_received", actual_trace_id, {"message": message.to_dict()})
        if receipt["event_handled"]:
            return self.store.idempotent_message_result(message_key)
        cached = self._cached_message_result(message, message_key=message_key, trace_id=actual_trace_id)
        if cached is not None:
            self._emit_hook("message_deduplicated", actual_trace_id, {"message_key": message_key})
            return cached
        notice = self.store.claim_user_input_hooks(message.conversation_id, sender_id=message.sender_id, message_key=message_key)
        if notice is not None:
            # 提前 receive 或跨 Runtime 执行也只通知一次；回调永远位于短锁之外。
            if notice["preparation"]:
                self._emit_hook("after_task_context_prepared", notice["trace_id"], notice["preparation"])
            self._emit_hook("after_user_turn_appended", notice["trace_id"], {"message": message.to_dict()})
        with self.conversation_lock(message.conversation_id):
            cached = self._cached_message_result(message, message_key=message_key, trace_id=actual_trace_id)
            if cached is not None:
                self._emit_hook("message_deduplicated", actual_trace_id, {"message_key": message_key})
                return cached
            if self.action_processor.run_is_stale(message, run_version):
                result = AgentRuntimeResult(trace_id=actual_trace_id, conversation_id=message.conversation_id,
                                            final_reply="", status="superseded", state_transitions=receipt_transitions)
                self.trace_recorder.record(actual_trace_id, "final_output", {"reply": "", "reason": "conversation_run_stale"})
                self.store.remember_message_result(message_key, result)
                return result
            run_superseded_transitions = self.run_state_manager.supersede_stale(
                message.conversation_id, current_version=run_version, trace_id=actual_trace_id,
            )
            self._emit_hook(
                "before_agent_loop",
                actual_trace_id,
                {"run_id": run_id, "run_version": run_version, "message": message.to_dict()},
            )
            result = self._execute_agent_loop(
                message,
                trace_id=actual_trace_id,
                run_id=run_id,
                run_version=run_version,
            )
            self._emit_hook(
                "after_agent_loop",
                actual_trace_id,
                {"run_id": run_id, "run_version": run_version, "result": result.to_dict()},
            )
            result.state_transitions = [*receipt_transitions, *run_superseded_transitions, *result.state_transitions]
            # 失效运行不更新会话摘要；已提交工具事实仍保留在领域 Store 和审计轮次。
            stale = self.action_processor.run_is_stale(message, run_version)
            if stale:
                result.final_reply = ""
                result.status = "superseded"
            try:
                summary_result = None if stale else self.context_lifecycle.maybe_summarize_after_turn(
                    conversation_id=message.conversation_id,
                    trace_id=actual_trace_id,
                    task_context_id=self.context_lifecycle.summary_task_context_id(message),
                    expected_run_version=run_version,
                )
                if summary_result is not None and summary_result.transition is not None:
                    result.state_transitions.append(summary_result.transition)
            except Exception as exc:
                self.trace_recorder.record(
                    actual_trace_id,
                    "context_summary_error",
                    {"error_type": type(exc).__name__, "error": str(exc)},
                    level="ERROR",
                )
            self._finish_run(message, trace_id=actual_trace_id, run_id=run_id, run_version=run_version,
                             message_key=message_key, result=result)
            self._emit_hook(
                "after_turn_finished",
                actual_trace_id,
                {"run_id": run_id, "run_version": run_version, "result": result.to_dict()},
            )
            return result

    def handle_system_event(self, message: UserMessage, *, trace_id: str | None = None) -> AgentRuntimeResult:
        """让定时任务等可信内部事件复用主循环，但不制造一轮新的客户对话。

        内部事件不会推进会话版本，也不会废弃待发送的客户文本；它仍然接受会话锁、
        幂等和审计约束。主循环产生的终止回复仅供内部记录，但事件触发的邀约草稿等
        客户可见内容仍须经过正常审查；主回复不另行润色，工具草稿保留独立生成。
        """

        metadata = dict(message.metadata or {})
        metadata.update({"internal_event": True, "delivery_mode": "internal_only"})
        source_task_context_id = str(metadata.get("task_context_id") or "")
        if source_task_context_id:
            metadata["_trusted_source_task_context_id"] = source_task_context_id
        message.metadata = metadata
        with self.conversation_lock(message.conversation_id):
            actual_trace_id = trace_id or f"trace_system_{uuid.uuid4().hex[:12]}"
            message_key = message_idempotency_key(message)
            cached = self.store.idempotent_message_result(message_key)
            if cached is not None:
                self.trace_recorder.record(
                    actual_trace_id,
                    "system_event_deduplicated",
                    {"message_id": message.message_id, "original_trace_id": cached.trace_id},
                )
                return cached

            run_id = f"run_system_{uuid.uuid4().hex[:12]}"
            run_version = self.store.conversation_version(message.conversation_id)
            self.trace_recorder.record(
                actual_trace_id,
                "system_event_received",
                {
                    "message": message.to_dict(),
                    "run_id": run_id,
                    "run_version": run_version,
                },
            )
            result = self._execute_agent_loop(
                message,
                trace_id=actual_trace_id,
                run_id=run_id,
                run_version=run_version,
            )
            try:
                summary_result = self.context_lifecycle.maybe_summarize_after_turn(
                    conversation_id=message.conversation_id,
                    trace_id=actual_trace_id,
                    task_context_id=self.context_lifecycle.summary_task_context_id(message),
                    expected_run_version=run_version,
                )
                if summary_result is not None and summary_result.transition is not None:
                    result.state_transitions.append(summary_result.transition)
            except Exception as exc:
                self.trace_recorder.record(
                    actual_trace_id,
                    "context_summary_error",
                    {"error_type": type(exc).__name__, "error": str(exc), "trigger": "system_event"},
                    level="ERROR",
                )
            self._finish_run(message, trace_id=actual_trace_id, run_id=run_id, run_version=run_version,
                             message_key=message_key, result=result)
            self.trace_recorder.record(
                actual_trace_id,
                "system_event_completed",
                {"result": result.to_dict(), "delivery_mode": "internal_only"},
            )
            return result

    def handle_system_trigger(
        self,
        trigger: SystemTriggerMessage,
        *,
        trace_id: str | None = None,
    ) -> AgentRuntimeResult:
        """处理会主动联系客户的系统触发，并沿用正常的生成、审查与发送链路。

        它与内部事件的区别是最终文本要给客户看；与新用户消息的区别是它不会推进
        会话版本，也不能覆盖更新的客户输入。跨会话匹配唤醒目标客户时，仍先获取
        目标会话锁，保证主动通知和该客户正在发送的消息顺序一致。

        上游：群转私聊、匹配通知等可信系统组件；用户输入不能直接伪造本入口。
        """

        message = trigger.to_user_message()
        source_task_context_id = str(trigger.payload.get("task_context_id") or "")
        if source_task_context_id:
            message.metadata = {
                **dict(message.metadata),
                "_trusted_source_task_context_id": source_task_context_id,
            }
        with self.conversation_lock(trigger.conversation_id):
            actual_trace_id = trace_id or f"trace_trigger_{uuid.uuid4().hex[:12]}"
            if trigger.trigger_type == "conversation_follow_up_due":
                from .follow_up import follow_up_trigger_is_current
                if not follow_up_trigger_is_current(self, trigger):
                    self.trace_recorder.record(actual_trace_id, "follow_up_skipped", {"task_id": trigger.payload.get("task_id"), "reason": "cancelled_expired_or_goal_changed"})
                    action = AgentAction(goal="跳过已失效的复查", objective_status="completed", reasoning_summary="复查已取消、过期或目标已改变，不再联系客户。",
                                         response_mode="silent", silence_reason="follow_up_no_longer_applicable")
                    self.trace_recorder.record(actual_trace_id, "final_output", {"reply": "", "response_mode": "silent", "reason": action.silence_reason})
                    return AgentRuntimeResult(trace_id=actual_trace_id, conversation_id=trigger.conversation_id, final_reply="", status="skipped", actions=[action])
            message_key = message_idempotency_key(message)
            cached = self.store.idempotent_message_result(message_key)
            if cached is not None:
                self.trace_recorder.record(
                    actual_trace_id,
                    "system_trigger_deduplicated",
                    {
                        "trigger_id": trigger.trigger_id,
                        "message_id": message.message_id,
                        "original_trace_id": cached.trace_id,
                    },
                )
                return cached

            run_id = f"run_trigger_{uuid.uuid4().hex[:12]}"
            run_version = self.store.conversation_version(trigger.conversation_id)
            self.trace_recorder.record(
                actual_trace_id,
                "system_trigger_received",
                {
                    "trigger": trigger.to_dict(),
                    "run_id": run_id,
                    "run_version": run_version,
                },
            )
            self._emit_hook(
                "before_agent_loop",
                actual_trace_id,
                {"run_id": run_id, "run_version": run_version, "message": message.to_dict()},
            )
            result = self._execute_agent_loop(
                message,
                trace_id=actual_trace_id,
                run_id=run_id,
                run_version=run_version,
            )
            self._emit_hook(
                "after_agent_loop",
                actual_trace_id,
                {"run_id": run_id, "run_version": run_version, "result": result.to_dict()},
            )
            try:
                summary_result = self.context_lifecycle.maybe_summarize_after_turn(
                    conversation_id=trigger.conversation_id,
                    trace_id=actual_trace_id,
                    task_context_id=self.context_lifecycle.summary_task_context_id(message),
                    expected_run_version=run_version,
                )
                if summary_result is not None and summary_result.transition is not None:
                    result.state_transitions.append(summary_result.transition)
            except Exception as exc:
                self.trace_recorder.record(
                    actual_trace_id,
                    "context_summary_error",
                    {"error_type": type(exc).__name__, "error": str(exc), "trigger": "system_trigger"},
                    level="ERROR",
                )
            self._finish_run(message, trace_id=actual_trace_id, run_id=run_id, run_version=run_version,
                             message_key=message_key, result=result)
            self.trace_recorder.record(
                actual_trace_id,
                "system_trigger_completed",
                {"trigger_id": trigger.trigger_id, "result": result.to_dict()},
            )
            self._emit_hook(
                "after_turn_finished",
                actual_trace_id,
                {"run_id": run_id, "run_version": run_version, "result": result.to_dict()},
            )
            return result

    def resume_recoverable_runs(
        self,
        limit: int = 20,
        *,
        at: datetime | None = None,
    ) -> list[AgentRuntimeResult]:
        """领取租约过期或中断的检查点，从最后一个已完成步骤继续执行。

        上游：``AgentRunRecoveryScheduler`` 中注册的 lambda 后台回调。恢复前会再次
        核对会话版本；如果客户已经发送了更新消息，旧运行会被标记为
        过期而不是重放，避免宕机恢复把旧条件重新写回当前局。

        顺序：领取过期 lease -> 核对会话版本 -> 恢复消息和 checkpoint -> 从下一步
        续跑 -> ``_finalize_recovered_result`` 持久化并调用恢复投递回调。失败会保留最近
        完整步骤的 checkpoint 供有界重试；若中断发生在步骤内部，工具可能重新发起，
        写副作用由 ToolGateway 幂等收敛。
        """

        recovered: list[AgentRuntimeResult] = []
        candidates = self.run_state_manager.recoverable(at=at, limit=limit)
        for candidate in candidates:
            with self.conversation_lock(candidate.conversation_id):
                claimed = self.run_state_manager.claim(candidate.run_id, at=at)
                if claimed is None:
                    continue
                current_version = self.store.conversation_version(claimed.conversation_id)
                if current_version != claimed.run_version:
                    self.run_state_manager.supersede_stale(
                        claimed.conversation_id,
                        current_version=current_version,
                        trace_id=claimed.trace_id,
                    )
                    continue
                message = restore_user_message(claimed.message)
                message_key = message_idempotency_key(message)
                cached = self.store.idempotent_message_result(message_key)
                try:
                    result = deepcopy(cached) if cached is not None else self._execute_agent_loop(
                        message,
                        trace_id=claimed.trace_id,
                        run_id=claimed.run_id,
                        run_version=claimed.run_version,
                        run_state=claimed,
                    )
                    self._finalize_recovered_result(
                        run_state=claimed,
                        message=message,
                        message_key=message_key,
                        result=result,
                        already_durable=cached is not None,
                    )
                    recovered.append(result)
                except Exception as exc:
                    # 无论失败发生在主循环、持久化还是恢复后的通道投递，都保留同一个
                    # 终止检查点供有界重试，避免重复执行已经成功的前序工具。
                    self.run_state_manager.mark_recoverable(claimed.run_id, error=exc)
                    continue
        return recovered

    def _finalize_recovered_result(
        self,
        *,
        run_state: AgentRunState,
        message: UserMessage,
        message_key: str,
        result: AgentRuntimeResult,
        already_durable: bool,
    ) -> None:
        """持久化恢复结果并补齐投递、钩子和运行终态，不重复已落库的工作。"""

        stale = self.action_processor.run_is_stale(message, run_state.run_version)
        if stale:
            result.final_reply = ""
            result.status = "superseded"
        if not already_durable:
            try:
                summary_result = None if stale else self.context_lifecycle.maybe_summarize_after_turn(
                    conversation_id=message.conversation_id,
                    trace_id=run_state.trace_id,
                    task_context_id=self.context_lifecycle.summary_task_context_id(message),
                    expected_run_version=run_state.run_version,
                )
                if summary_result is not None and summary_result.transition is not None:
                    result.state_transitions.append(summary_result.transition)
            except Exception as exc:
                self.trace_recorder.record(
                    run_state.trace_id,
                    "context_summary_error",
                    {
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "trigger": "agent_run_recovery",
                    },
                    level="ERROR",
                )

        self._emit_hook(
            "after_agent_loop",
            run_state.trace_id,
            {
                "run_id": run_state.run_id,
                "run_version": run_state.run_version,
                "recovered": True,
                "result": result.to_dict(),
            },
        )
        if self.action_processor.run_is_stale(message, run_state.run_version):
            result.final_reply = ""
            result.status = "superseded"
        if result.final_reply == CUSTOMER_EXECUTION_FAILURE_REPLY:
            current = self.store.agent_run(run_state.run_id)
            if current is not None:
                if current.handoff_reason and result.status in {"completed", "waiting_user"}:
                    result.status = "needs_human"
                if current.handoff_wait_delivered:
                    result.final_reply = ""
        if self.recovered_result_handler is not None and result.status != "superseded":
            self.recovered_result_handler(message, result, run_state)
        self._finish_run(message, trace_id=run_state.trace_id, run_id=run_state.run_id, run_version=run_state.run_version,
                         message_key=message_key, result=result, remember=not already_durable)
        self.trace_recorder.record(
            run_state.trace_id,
            "agent_run_recovery_completed",
            {
                "run_id": run_state.run_id,
                "run_version": run_state.run_version,
                "result": result.to_dict(),
            },
        )
        self._emit_hook(
            "after_turn_finished",
            run_state.trace_id,
            {
                "run_id": run_state.run_id,
                "run_version": run_state.run_version,
                "recovered": True,
                "result": result.to_dict(),
            },
        )

    def _finish_run(self, message: UserMessage, *, trace_id: str, run_id: str, run_version: int,
                    message_key: str, result: AgentRuntimeResult, remember: bool = True) -> None:
        """所有执行入口在同一短提交门禁核对版本、写结果与终态，不提前缓存旧回复。"""
        with self.input_receipt_lock(message.conversation_id):
            if self.action_processor.run_is_stale(message, run_version):
                result.final_reply = ""
                result.status = "superseded"
                self.trace_recorder.record(trace_id, "run_finalization_superseded", {"run_version": run_version})
                state = self.store.agent_run(run_id)
                if state is not None and state.status == AgentRunStatus.SUPERSEDED:
                    if remember:
                        self.store.remember_message_result(message_key, result)
                    return
            if result.final_reply == CUSTOMER_EXECUTION_FAILURE_REPLY:
                state = self.store.agent_run(run_id)
                if state is not None:
                    if state.handoff_reason and result.status in {"completed", "waiting_user"}:
                        result.status = "needs_human"
                    if state.handoff_wait_delivered:
                        result.final_reply = ""
            if remember:
                self.store.remember_message_result(message_key, result)
            self.run_state_manager.complete(run_id, final_reply=result.final_reply, runtime_status=result.status)

    def _execute_agent_loop(
        self,
        message: UserMessage,
        *,
        trace_id: str,
        run_id: str,
        run_version: int,
        run_state: AgentRunState | None = None,
    ) -> AgentRuntimeResult:
        """调用主循环；运行时只负责可靠性外壳，不在这里编写业务语义分支。

"""

        state = run_state or self.run_state_manager.start(
            message,
            trace_id=trace_id,
            run_id=run_id,
            run_version=run_version,
        )
        try:
            return self.agent_loop.run(
                message,
                trace_id=trace_id,
                run_id=run_id,
                run_version=run_version,
                run_state=state,
            )
        except Exception as exc:
            if self.action_processor.run_is_stale(message, run_version):
                return AgentRuntimeResult(trace_id=trace_id, conversation_id=message.conversation_id,
                                          final_reply="", status="superseded")
            self._request_runtime_attention(message, trace_id, run_id, run_version, "runtime_exception",
                                            state.attempts < self.run_state_manager.max_attempts)
            self.run_state_manager.mark_recoverable(run_id, error=exc)
            raise

    def _request_runtime_attention(self, message: UserMessage, trace_id: str, run_id: str, run_version: int,
                                   reason: str, retrying: bool) -> None:
        """先持久打开店家待办，再交给通道发送等待提示，不占用业务写入锁执行外发。"""
        if message.metadata.get("internal_event"):
            return
        with self.input_receipt_lock(message.conversation_id):
            if self.action_processor.run_is_stale(message, run_version):
                return
            if not self.run_state_manager.request_handoff(run_id, reason=reason):
                return
        evidence = {"message_id": message.message_id, "run_id": run_id, "run_version": run_version,
                    "reason": reason, "retrying": retrying}
        self.trace_recorder.record(trace_id, "agent_runtime_attention", evidence, level="WARN")
        self._emit_hook("agent_runtime_attention", trace_id, {**evidence, "message": message.to_dict()})

    def _emit_hook(self, event_name: str, trace_id: str, payload: dict[str, Any]) -> None:
        self.hook_manager.emit(event_name, trace_id=trace_id, payload=payload)


def message_idempotency_key(message: UserMessage) -> str:
    """从通道、会话和消息标识生成稳定幂等键，防止同一输入被重复处理。

"""

    return f"conversation:{message.conversation_id}:sender:{message.sender_id}:message:{message.message_id}"
