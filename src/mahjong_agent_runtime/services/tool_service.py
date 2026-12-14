"""在可信边界内执行模型提出的工具调用，并整理下一轮需要的证据。

"""

from __future__ import annotations

import json
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass, field, replace
from datetime import time
from hashlib import sha256
from time import monotonic
from typing import Any

from ..group_chat.parsing import explicit_numeric_cap_candidates, explicit_own_party_candidates, parse_explicit_need
from ..group_chat.tool_scope import tool_execution_scope
from ..group_chat.topic_context import verified_board_claim_reference
from ..hooks import HookManager
from ..knowledge import default_terminology_repository
from ..llm import AgentLLMClient
from ..models import AgentAction, ToolCall, ToolResult, UserMessage, now
from ..runtime_components import ActionProcessingResult
from ..stores import AgentStore
from ..tool_consistency import (
    EXPLICIT_PARTY_FACT_FIELDS,
    apply_approximate_opening_search_evidence,
    explicit_fact_sources_for_call,
    latest_read_requirement,
    named_table_smoke_filter,
    superseded_read_duration_evidence,
    validate_explicit_task_fact_consistency,
    validate_model_create_game_stake,
    submits_game_duration,
    validate_table_availability,
    validate_tool_call_consistency,
    verified_approximate_duration_creation_reference,
    verified_flexible_arrival_floor,
    verified_hard_departure_creation_blocker,
    verified_hard_departure_lookup_reference,
)
from ..domains.tools import ToolGateway
from ..domains.creation_authorization import (
    check_creation_authorization, creation_clock_conflict, customer_authorization_evidence,
    delegated_private_creation_needs_gameplay, is_verified_trusted_proxy_creation,
    private_creation_needs_party_review, private_proxy_creation_requires_lookup,
)
from ..domains.customer_play_preference import attendance_preference_agrees
from ..domains.delivered_game_offer import DELIVERED_GAME_OFFER, ordinary_private_message
from ..domains.full_table_notice import full_table_notice_creation_receipt
from ..domains.game_domain import OPENING_NOT_BEFORE, START_KIND_ASAP_WHEN_FULL
from ..domains.game_participants import (
    BOOKED_WITHDRAWAL_CONTRACT, CREATION_PARTY_UNCONFIRMED, BookedWithdrawalRejected, booked_withdrawal_state,
    validate_game_accepts_confirmation,
)
from ..domains.model_context import has_agreed_game_duration
from ..domains.invitation_policy import tool_confirms_seat
from ..domains.participation_authorization import (
    check_booked_withdrawal, check_unknown_duration_participation, customer_participation_deadline,
    ordinary_private_withdrawal,
)
from ..domains.recruitment_options import declared_companion_conflict
from ..domains.stake_values import parse_number, stake_options
from ..domains.table_availability_authorization import (
    check_table_availability, has_table_duration_mention, qualified_table_clock, requires_table_clock_review,
)
from ..domains.tools.participation_access import participation_access_source
from ..domains.tools.validation import validate_schema
from .contracts import SingleToolExecution
from .tool_scheduler import ToolCallScheduler
from .future_responsibility import resolve_replaced_follow_up


def input_batch_run_is_stale(store: Any, message: UserMessage) -> bool:
    """返回更新的分片批次是否取代了本次运行。"""

    metadata = message.metadata if isinstance(message.metadata, dict) else {}
    window = metadata.get("input_window") if isinstance(metadata.get("input_window"), dict) else {}
    batch_id = str(window.get("batch_id") or "")
    try:
        batch_version = int(window.get("batch_version"))
    except (TypeError, ValueError):
        return False
    if not batch_id:
        return False
    current = store.pending_input_batch(message.conversation_id, message.sender_id)
    return current is None or current.batch_id != batch_id or current.version != batch_version


def _normalized_unique_profile_game(customer: Any) -> str | None:
    """将客户画像中的唯一常打玩法归一为标准玩法标识（如『杭州麻将』-> hangzhou_mahjong）。"""
    prefs = {
        parse_explicit_need(str(v)).get("requested_game", str(v))
        for v in (getattr(customer, "preferred_games", None) or [])
        if str(v).strip()
    }
    return next(iter(prefs)) if len(prefs) == 1 else None


def _label_exploratory_gameplay(
    store: AgentStore,
    message: UserMessage,
    result: ToolResult,
    verified: dict | None,
    context: dict,
    observed_results: list[ToolResult] | None = None,
) -> ToolResult:
    """本人范围无玩法来源时保留实际查询，将玩法筛选仅作为候选探索。"""
    metadata = message.metadata or {}
    if (result.name != "search_current_games" or not result.called or not result.allowed or result.error
            or result.result.get("lookup_scope") != "personal" or not verified or not ordinary_private_message(message)
            or message.quoted_message is not None or metadata.get("source") == "group_private_continuation"
            or metadata.get("group_topic_source")):
        return result
    game_type = (result.result.get("requirement") or {}).get("game_type")
    terminology = default_terminology_repository()
    # 开放玩法的词表可能没有对应表达，继续由主模型和独立审查解释。
    if not isinstance(game_type, str) or not any(term.canonical.get("requested_game") == game_type for term in terminology.terms):
        return result
    customer = store.customers.get(message.sender_id)
    if customer is not None:
        if _normalized_unique_profile_game(customer) == game_type:
            return result
        preference = store.completed_game_preference(message.sender_id)
        if preference and preference["game_type"] == game_type and attendance_preference_agrees(customer, preference):
            return result
    for obs in observed_results or []:
        if obs.name != "search_customers" or not obs.called or not obs.allowed or obs.error:
            continue
        eligible_ids = [
            str((c.get("customer") or {}).get("customer_id") or "")
            for c in ((obs.result or {}).get("candidates") or [])
            if isinstance(c, dict) and c.get("trusted_proxy_booking_eligible") is True
        ]
        if len(eligible_ids) == 1 and (beneficiary := store.customers.get(eligible_ids[0])) is not None:
            if _normalized_unique_profile_game(beneficiary) == game_type:
                return result
    prior_offer = context.get(DELIVERED_GAME_OFFER) or {}
    if (prior_offer.get("terms") or {}).get("game_type") == game_type:
        return result
    texts = [row["text"] for row in customer_authorization_evidence(store, message) if row["speaker"] == "customer"]
    terms = terminology.relevant_terms(texts, categories={"game_type", "game_variant"})
    if (any(item.term.canonical.get("requested_game") == game_type for item in terms)
            or any(game_type in text.casefold().split() for text in texts)):
        return result
    return replace(result, result={**result.result, "exploratory_game_type": game_type, "instruction": (
        "本次实际按该玩法探查选项，仍缺已核实的本人玩法来源。若查到桌，可以按其实际条件作为备选征求意见。"
        "这类筛选查空不能代替顾客未限定玩法的找桌请求。按已核实的其他条件不带玩法重查，或只问本人想打什么玩法。"
        "新组局不能把备选玩法当成已确认条件。"
    )})


@dataclass(slots=True)
class ToolExecutionService:
    """在动作层与可信工具网关之间执行一致性、版本和调度守卫。

    上游：``CustomerVisibleActionService.process_tool_action``。下游：
    ``ToolCallScheduler`` 与 ``ToolGateway``；Scheduler 持有的 ``execute_one`` 回调实际
    指向本类的 :meth:`_execute_one`，这是静态“查找引用”容易漏掉的调用关系。
    """

    store: AgentStore
    tool_gateway: ToolGateway
    trace_recorder: Any
    hook_manager: HookManager | None = None
    max_parallel_read_tools: int = 4
    input_receipt_lock: Any = None
    creation_authorization_client: AgentLLMClient | None = None
    creation_authorization_timeout_seconds: float = 45.0
    table_availability_client: AgentLLMClient | None = None
    table_availability_timeout_seconds: float = 20.0
    participation_authorization_client: AgentLLMClient | None = None
    participation_authorization_timeout_seconds: float = 20.0
    sandbox_flexible_opening_closes_at: time | None = None
    _scheduler: ToolCallScheduler = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """完成数据类初始化后的依赖组装和不变量校验。"""
        self.max_parallel_read_tools = max(1, int(self.max_parallel_read_tools))
        self._scheduler = ToolCallScheduler(
            tool_gateway=self.tool_gateway,
            trace_recorder=self.trace_recorder,
            max_parallel_read_tools=self.max_parallel_read_tools,
        )

    def execute_tool_calls(
        self,
        action: AgentAction,
        *,
        message: UserMessage,
        trace_id: str,
        previous_step_tool_results: list[ToolResult],
        step_index: int,
        run_id: str,
        run_version: int,
        context_payload: dict[str, Any] | None = None,
    ) -> ActionProcessingResult:
        """调度本步工具，并把结果写成 conversation tool turn 供下一模型步读取。"""

        # 语义角色由主模型声明；只绑定同一客户有效原话支持的当前断言，不绑定参加条件。
        context_payload = dict(context_payload or {})
        assertions = action.objective_state.get("fact_assertions") or []
        bound_assertions = []
        for assertion in assertions:
            if not isinstance(assertion, dict) or assertion.get("role") != "current":
                continue
            source_id = str(assertion.get("source_message_id") or "")
            source = self.store.find_conversation_turn(message.conversation_id, message_id=source_id) if source_id else None
            if source is not None and source.sender_id == message.sender_id and not source.metadata.get("context_invalidated"):
                # 保留每条断言及其对象范围；相同字段的多个值不能由dict后写覆盖。
                # scope是模型声明的语义归属，来源鉴权仍由这里和Gateway分别保障。
                bound = deepcopy(assertion)
                if context_payload.get("group_topic_context") and bound.get("field") in EXPLICIT_PARTY_FACT_FIELDS:
                    bound["source_own_party_candidates"] = explicit_own_party_candidates(source.content)
                if bound.get("field") == "cap_score":
                    bound["source_cap_candidates"] = explicit_numeric_cap_candidates(source.content)
                bound_assertions.append(bound)
        context_payload["explicit_task_facts"] = {
            "facts": {}, "bound_assertions": bound_assertions,
            "binding_call_ids": [call.call_id for call in action.tool_calls if call.call_id],
            "binding_fields": list(dict.fromkeys(str(item.get("field")) for item in bound_assertions)),
        }
        context_payload.pop("verified_table_availability", None)
        context_payload.pop("verified_named_table_smoke", None)
        context_payload.pop("verified_table_read_rechecks", None)
        context_payload.pop("verified_creation_timing", None)
        if (self.table_availability_client is not None
                and tool_execution_scope(self.store, message) is None
                and not self.stale_tool_result(call_name="table_availability", message=message,
                                               run_id=run_id, run_version=run_version)):
            self._review_table_availability(action, message, trace_id, step_index, context_payload)
        results_by_index, consistency_blocked, stale_blocked = self._scheduler.execute(
            action,
            execute_one=self._execute_one,
            message=message,
            trace_id=trace_id,
            previous_step_tool_results=previous_step_tool_results,
            step_index=step_index,
            run_id=run_id,
            run_version=run_version,
            context_payload=context_payload,
        )
        tool_results = [results_by_index[index] for index in sorted(results_by_index)]
        pending_tool_results = list(tool_results)
        self.store.append_tool_turn(
            message.conversation_id,
            json.dumps([item.to_dict() for item in pending_tool_results], ensure_ascii=False),
            trace_id,
        )
        if stale_blocked:
            self.trace_recorder.record(
                trace_id,
                "final_output",
                {
                    "reply": "",
                    "reason": "conversation_run_stale",
                    "run_id": run_id,
                    "run_version": run_version,
                    "current_version": self.store.conversation_version(message.conversation_id),
                },
                level="WARN",
            )
            return ActionProcessingResult(
                action=action,
                tool_results=tool_results,
                pending_tool_results=pending_tool_results,
                final_reply="",
                stop_loop=True,
            )
        if consistency_blocked:
            self.trace_recorder.record(
                trace_id,
                "tool_argument_consistency_feedback",
                {"results": [item.to_dict() for item in pending_tool_results]},
                level="WARN",
            )
        return ActionProcessingResult(
            action=action,
            tool_results=tool_results,
            pending_tool_results=pending_tool_results,
        )

    def _review_table_availability(
        self, action: AgentAction, message: UserMessage, trace_id: str, step_index: int, context_payload: dict[str, Any],
    ) -> None:
        """在锁外核验来话；另一个可信只读范围仍须由独立复核确认。"""
        relevant_calls = [call for call in action.tool_calls if call.name in {"search_current_games", "create_game"}
                          and (definition := self.tool_gateway.tools.get(call.name)) is not None
                          and validate_schema(call.arguments, definition.schema) is None]
        review_clock = requires_table_clock_review(message)
        private = ordinary_private_message(message)
        review_duration = private and (has_table_duration_mention(message) or any(map(submits_game_duration, relevant_calls)))
        review_smoke = private and any(
            call.arguments.get("lookup_scope") == "specific_table" and named_table_smoke_filter(call)
            for call in relevant_calls
        )
        if not relevant_calls or not (review_clock or review_duration or review_smoke):
            return
        deadline = monotonic() + self.table_availability_timeout_seconds
        if (review_duration and not review_clock and not review_smoke
                and all(call.name == "create_game" and not call.arguments.get("alternative_to_game_id")
                        for call in relevant_calls)):
            # 原条件只缺玩法时，从本人同一任务取已约定的起止。旧排期不作为另查库存的授权或筛项。
            earlier_timing = check_table_availability(
                self.store, self.table_availability_client, message, trace_id=trace_id, step_index=step_index,
                timeout_seconds=self.table_availability_timeout_seconds, trace_recorder=self.trace_recorder,
                review_prior_play_until=True,
            )
            if earlier_timing and earlier_timing.get("agreed_table_end_at"):
                context_payload["verified_creation_timing"] = earlier_timing
                return
        if (remaining := deadline - monotonic()) <= 0:
            return
        verified = check_table_availability(
            self.store, self.table_availability_client, message, trace_id=trace_id, step_index=step_index,
            timeout_seconds=remaining, trace_recorder=self.trace_recorder,
            review_named_smoke=review_smoke, review_duration=review_duration,
        )
        verified_availability = review_clock or (review_duration and verified is not None)
        if verified_availability:
            context_payload["verified_table_availability"] = verified
        elif review_smoke:
            # 单独核对烟况时，不能借用返回的其他字段来确认个人时段或写入授权。
            context_payload["verified_named_table_smoke"] = (verified or {}).get("specific_table_smoke")
        remaining = deadline - monotonic()
        if not verified or verified.get("also_requests_personal_options") is True or remaining <= 0:
            return
        primary_scope = verified.get("lookup_scope")
        requested_scopes = {scope for call in relevant_calls if call.name == "search_current_games"
                            and (scope := call.arguments.get("lookup_scope")) in ("personal", "specific_table")}
        if primary_scope == "specific_table" and "personal" in requested_scopes:
            recheck_scope = "personal"
        elif primary_scope == "personal" and "specific_table" in requested_scopes:
            if "personal" in requested_scopes:
                # 两项读调用分开复核，不改写任一用途的来话证据。
                recheck_scope = "specific_table"
            elif verified.get("verified_delivered_table_reference") is True:
                # 本人实际收到过单桌引用，可独立复核这次是否只是在接续该桌。
                recheck_scope = "delivered_specific_table"
            else:
                return
        else:
            return
        # 复核只读取原话，与首次核验共用时限；未挑战的范围和写工具继续使用首次证据。
        rechecked = check_table_availability(
            self.store, self.table_availability_client, message, trace_id=trace_id, step_index=step_index,
            timeout_seconds=remaining, trace_recorder=self.trace_recorder, recheck_lookup_scope=recheck_scope,
            review_named_smoke=review_smoke, review_duration=review_duration,
        )
        if not rechecked:
            return
        if recheck_scope == "delivered_specific_table":
            if (rechecked.get("lookup_scope") != "specific_table"
                    or rechecked.get("verified_delivered_table_reference") is not True):
                return
            recheck_scope = "specific_table"
        elif rechecked.get("also_requests_personal_options") is not True:
            # 实收原桌只是引用。复核明确只另找时，单独放行个人读取，不让它覆盖原桌或写工具的主核验。
            if not (recheck_scope == "personal" and rechecked.get("lookup_scope") == "personal"
                    and verified.get("verified_delivered_table_reference") is True
                    and rechecked.get("verified_delivered_table_reference") is True
                    and rechecked.get("current_ref") in (rechecked.get("supporting_customer_refs") or ())):
                return
        if verified_availability:
            context_payload["verified_table_read_rechecks"] = {recheck_scope: rechecked}
        elif recheck_scope == "specific_table":
            # 无钟点的原桌复核只提供这张桌的烟况，另一查询继续使用自身条件。
            context_payload["verified_named_table_smoke"] = rechecked.get("specific_table_smoke")

    def _execute_one(
        self,
        call: ToolCall,
        *,
        call_index: int,
        call_id: str | None,
        observed_results: list[ToolResult],
        message: UserMessage,
        trace_id: str,
        step_index: int,
        run_id: str,
        run_version: int,
        context_payload: dict[str, Any] | None,
    ) -> SingleToolExecution:
        """在一次网关调用前校验明确事实、前序证据和运行版本。

        校验通过后才进入 ``ToolGateway.execute``；执行完成时发出的
        ``after_tool_execute`` Hook 会间接唤起 Runtime 注册的匹配和群看板触发器。
        """

        # 原席仍被占用时无需先修复建局人数。先回填原桌事实，待顾客厘清再进入写入校验。
        if call.name == "create_game" and ordinary_private_message(message):
            definition = self.tool_gateway.tools.get(call.name)
            if definition is not None and validate_schema(call.arguments, definition.schema) is None:
                conflict = declared_companion_conflict(
                    self.store, arguments=call.arguments, conversation_id=message.conversation_id,
                    actor_customer_id=message.sender_id,
                )
                if conflict:
                    result = ToolResult(
                        name=call.name, called=False, allowed=False, call_id=call_id,
                        error=str(conflict), result=conflict.feedback(),
                    )
                    self.trace_recorder.record(trace_id, "tool_result", result.to_dict(), level="WARN")
                    return SingleToolExecution(result=result, blocked_by_consistency=True)

        explicit_fact_error, explicit_fact_reference = validate_explicit_task_fact_consistency(
            call,
            context_payload,
        )
        if explicit_fact_error:
            result = ToolResult(
                name=call.name,
                called=False,
                allowed=False,
                call_id=call_id,
                result={
                    "instruction": (
                        "This tool was NOT executed. Recheck the proposed requirement and the complete current-fact "
                        "reference against their source messages and assertion roles. If the reference itself is invalid, "
                        "reconcile which assertions remain current using the actual user context; do not silently drop "
                        "facts, copy a conflicting requirement, or repeat it unchanged. Submit a valid corrected action "
                        "only after resolving the source/role or argument conflict."
                    ),
                    "call": call.to_dict(),
                    "reference_tool_name": "explicit_task_facts",
                    "reference_requirement": deepcopy(explicit_fact_reference),
                    "reference_fact_sources": explicit_fact_sources_for_call(call, context_payload),
                    "validation_error": {"code": "explicit_task_fact_consistency_rejected", "message": explicit_fact_error},
                },
                error=explicit_fact_error,
            )
            self.trace_recorder.record(
                trace_id,
                "tool_explicit_fact_consistency_error",
                {"call": call.to_dict(), "error": explicit_fact_error, "step_index": step_index},
                level="WARN",
            )
            self.trace_recorder.record(trace_id, "tool_result", result.to_dict(), level="WARN")
            return SingleToolExecution(result=result, blocked_by_consistency=True)

        verified_floor = None
        metadata = message.metadata or {}
        if (self.sandbox_flexible_opening_closes_at is not None and call.name == "create_game"
                and self.creation_authorization_client is not None and ordinary_private_message(message)
                and not (metadata.get("source") == "group_private_continuation"
                         or metadata.get("group_topic_source") or metadata.get("input_source") == "system_trigger")
                and tool_execution_scope(self.tool_gateway.store, message) is None):
            availability = (context_payload or {}).get("verified_table_availability") or {}
            if floor := verified_flexible_arrival_floor(
                call, availability, clock_observation=qualified_table_clock(message) or {},
                at=now(), venue_closes_at=self.sandbox_flexible_opening_closes_at,
            ):
                verified_floor = floor.isoformat()
                call = replace(call, arguments={**call.arguments, "requirement": {
                    **call.arguments["requirement"], OPENING_NOT_BEFORE: verified_floor,
                }})
                self.trace_recorder.record(trace_id, "sandbox_flexible_opening_bound_verified", {
                    "source_message_id": message.message_id, "opening_not_before_at": verified_floor,
                })

        context = context_payload or {}
        primary = context.get("verified_table_availability")
        if call.name == "create_game" and not primary:
            primary = context.get("verified_creation_timing")
        superseded_duration = superseded_read_duration_evidence(call, observed_results, primary)
        consistency_error = validate_tool_call_consistency(
            call, observed_results, read_duration_superseded=superseded_duration,
        ) or validate_model_create_game_stake(call)
        if consistency_error:
            timing = primary
            # 跨工具约束仍拒绝原调用。若已知硬离店和实际缺项，让本轮先澄清开场，不再尝试人齐开。
            requirement = call.arguments.get("requirement")
            opening_blocker = (
                verified_hard_departure_creation_blocker(call, timing)
                if isinstance(requirement, dict) and requirement.get("start_time_kind") == START_KIND_ASAP_WHEN_FULL
                else None
            )
            result = ToolResult(
                name=call.name,
                called=False,
                allowed=False,
                call_id=call_id,
                result={
                    "instruction": opening_blocker or (
                        "Preserve explicit requirement fields from previous read-only tool results unless the user "
                        "has clearly changed them. When a required customer fact is still unknown, keep the current "
                        "goal and ask for that fact before proposing another write. Otherwise correct the arguments "
                        "and call the tool again."
                    ),
                    "call": call.to_dict(),
                    "reference_tool_name": "search_current_games",
                    "reference_requirement": latest_read_requirement(
                        observed_results, tool_name="search_current_games"
                    ) or {},
                    **({"table_availability_evidence": timing} if opening_blocker else {}),
                    "validation_error": {"code": "tool_requirement_consistency_rejected", "message": consistency_error},
                },
                error=consistency_error,
            )
            self.trace_recorder.record(
                trace_id,
                "tool_argument_consistency_error",
                {"call": call.to_dict(), "error": consistency_error, "step_index": step_index},
                level="WARN",
            )
            self.trace_recorder.record(trace_id, "tool_result", result.to_dict(), level="WARN")
            return SingleToolExecution(result=result, blocked_by_consistency=True)

        if call.name == "create_game" and (clock_conflict := creation_clock_conflict(self.store, call, message)):
            error = "拟开场把顾客唯一的未明确时段钟点翻到了相反半天，缺少明确的开场依据。"
            result = ToolResult(name=call.name, called=False, allowed=False, call_id=call_id, error=error, result={
                "validation_error": {"code": "create_game_half_day_time_conflict", "message": error},
                "reference_clock_observation": clock_conflict,
                "instruction": "此建局未执行。保留原来明确的组桌委托；区分到店和开场。若开场未定，请只问顾客想几点开，不要默认任一半天或重提同一时间。",
            })
            self.trace_recorder.record(trace_id, "tool_argument_consistency_error",
                {"call": call.to_dict(), "error": error, "step_index": step_index, **clock_conflict}, level="WARN")
            self.trace_recorder.record(trace_id, "tool_result", result.to_dict(), level="WARN")
            return SingleToolExecution(result=result, blocked_by_consistency=True)

        stale_result = self.stale_tool_result(
            call_name=call.name,
            message=message,
            run_id=run_id,
            run_version=run_version,
        )
        if stale_result is not None:
            stale_result.call_id = call_id
            self.trace_recorder.record(trace_id, "conversation_run_stale", stale_result.to_dict(), level="WARN")
            self.trace_recorder.record(trace_id, "tool_result", stale_result.to_dict(), level="WARN")
            return SingleToolExecution(result=stale_result, blocked_by_stale_run=True)

        proposed_requirement = call.arguments.get("requirement")
        has_query_end_deadline = isinstance(proposed_requirement, dict) and "must_end_by" in proposed_requirement
        lookup_scope = call.arguments.get("lookup_scope")
        specific = lookup_scope == "specific_table" or (
            lookup_scope is None and primary and primary.get("lookup_scope") == "specific_table"
            and not primary.get("also_requests_personal_options")
        )
        named_smoke = named_table_smoke_filter(call) if specific and ordinary_private_message(message) else set()
        # 固定时长始终单独核对。上限另可来自同目标已核实的开场和离店时间，
        # 只补玩法的来话无需以时长核验替换先前有效的边界。
        duration_write = (self.table_availability_client is not None and ordinary_private_message(message)
                          and submits_game_duration(call, include_cap="verified_table_availability" in context
                                                       or has_table_duration_mention(message)))
        verified = None
        if primary or "verified_table_availability" in context or has_query_end_deadline or named_smoke or duration_write:
            # 校验本轮来话支持的时间用途。拒绝条件只回灌，不擅自改写模型查询或替它选桌。
            rechecked = (context.get("verified_table_read_rechecks", {}).get(lookup_scope)
                         if call.name == "search_current_games" and lookup_scope in ("personal", "specific_table") else None)
            verified = rechecked or primary
            effective_verified = (
                {**(verified or {}), "lookup_scope": "personal"}
                if (call.name in {"search_current_games", "create_game"}
                    and is_verified_trusted_proxy_creation(self.store, call, message))
                else verified
            )
            error = validate_table_availability(call, effective_verified, require_duration_evidence=duration_write)
            smoke_source = (verified or {}).get("specific_table_smoke") or context.get("verified_named_table_smoke") or {}
            smoke_question_conflict = not error and named_smoke and smoke_source and named_smoke != {smoke_source["value"]}
            if smoke_question_conflict:
                error = "核实的原桌线索不支持这个烟况筛选。保留原桌的其他线索，移除 smoke_preference 后再查这桌。"
            unverified_personal_opening = (
                not error and rechecked and lookup_scope == "personal" and isinstance(proposed_requirement, dict)
                and any(key in proposed_requirement for key in ("start_time_range", "planned_start_at", "start_time"))
                and not (rechecked.get("opening_window") or rechecked.get("arrival_lookup_floor_at")
                         or rechecked.get("nearby_opening_search"))
            )
            unverified_personal_duration = (
                not error and rechecked and lookup_scope == "personal" and rechecked.get("lookup_scope") == "personal"
                and isinstance(proposed_requirement, dict)
                and any(key in proposed_requirement and (rechecked.get(field) is None
                        or parse_number(proposed_requirement[key]) != rechecked[field])
                        for key, field in (("max_duration_hours", "max_duration_hours"),
                                           ("duration_hours", "agreed_duration_hours"), ("duration", "agreed_duration_hours")))
            )
            if unverified_personal_opening:
                error = (
                    "原话支持另查，但拟查的开场时间没有核实依据。保留 lookup_scope=personal，"
                    "去掉 requirement 中现有的 start_time_range、planned_start_at、start_time，保留其他已核实条件。"
                )
            elif unverified_personal_duration:
                error = (
                    "原话支持另查，但不支持拟查的固定时长或最多可打时长。"
                    "只查本人已明确的条件，不沿用原桌的时长上限或把平时打多久当作固定筛选。"
                )
            if error:
                duration_reference = verified_approximate_duration_creation_reference(call, verified)
                instruction = (
                    "本次工具未执行。先按原桌已有条件查当前状态与余位，再说顾客何时到是否需要另行确认。"
                    "人齐开不代表已经约定开场或能等，查到空位也不代表已有报名授权。"
                    if call.name == "search_current_games" and specific
                    else "本次工具未执行。用核实过的档位、时段和最长可打多久查现成桌，保留顾客原先的委托。"
                         "到店估计之前的临近备选只供顾客确认，不能答应一定赶得上或同桌愿意等。"
                         "有可选桌就先反馈。需要建新桌但尚未确认固定开场时只问开场时间。"
                )
                if unverified_personal_opening or unverified_personal_duration:
                    instruction = (
                        "本次另查未执行。继续查个人选项时按上面的修正重新提交，不沿用原桌时间或时长。"
                        "原桌回执只能回答原桌。另查没有实际回执前不要说没有合适的桌。"
                    )
                if smoke_question_conflict:
                    instruction = (
                        "本次原桌查询未执行。按原桌的真实线索重新提交，查到烟况未定就据实说明，"
                        "不要把未核实的原桌说成符合无烟条件。空位只说明当前桌况，仍需实际参加授权才可占座。"
                        "顾客另找桌时，个人条件只用于独立的个人查询。"
                    )
                time_reference = verified_hard_departure_lookup_reference(call, verified)
                if time_reference:
                    nearby_instruction = (
                        "最早到店是硬下界，设置 include_nearby=false。"
                        if verified["clock_role"] == "arrival_not_before" else
                        "到店只是估计，可保留临近备选；仍需单独核对能否赶上。"
                    )
                    instruction = (
                        "本次查询未执行。将 reference_requirement 中的全部时间条件放在同一条个人查局的 requirement，"
                        "同时保留开场区间和 must_end_by，有已核实的 max_duration_hours 也一并保留。"
                        f"{nearby_instruction}按具体拒绝原因修正其他冲突，"
                        "保留其余已核实条件，不另填固定开场。离店截止按每桌真实结束时间核对。"
                    )
                if duration_reference is not None:
                    instruction = (
                        "本次建局未执行。顾客的大致时长是本人偏好，整桌时长留待同桌确认。"
                        "保留原委托、联系人、原来合法的开场方式和其他条件。"
                        "下一步输出完整 needs_tool 动作并重新提交 create_game，"
                        "用 reference_requirement 替换本次建局的 requirement。"
                        "不要把客人的大致时长改成硬上限。等实际工具结果再回复。"
                    )
                validation_code = "named_table_smoke_question_conflict" if smoke_question_conflict else "verified_table_availability_conflict"
                result = ToolResult(name=call.name, called=False, allowed=False, call_id=call_id, error=error, result={
                    "validation_error": {"code": validation_code, "message": error},
                    "table_availability_evidence": verified,
                    **({"reference_requirement": time_reference} if time_reference else {}),
                    **({"reference_requirement": duration_reference, "reference_tool_name": "create_game"}
                       if duration_reference is not None else {}),
                    **({"lookup_scope": lookup_scope} if lookup_scope in ("specific_table", "personal") else {}),
                    "instruction": instruction,
                })
                self.trace_recorder.record(trace_id, "tool_table_availability_rejected",
                    {"call": call.to_dict(), "error": error, "step_index": step_index}, level="WARN")
                self.trace_recorder.record(trace_id, "tool_result", result.to_dict(), level="WARN")
                return SingleToolExecution(result=result, blocked_by_consistency=True)

        definition = self.tool_gateway.tools.get(call.name)
        creation_scope = None
        if (call.name == "create_game" and tool_execution_scope(self.tool_gateway.store, message) is None
                and definition is not None and validate_schema(call.arguments, definition.schema) is None):
            if private_proxy_creation_requires_lookup(self.store, call, message, observed_results):
                error = "替熟客代约建局前，尚未查询核验该熟客的关系与画像。"
                result = ToolResult(name=call.name, called=False, allowed=False, call_id=call_id, error=error, result={
                    "validation_error": {"code": "proxy_booking_relationship_unverified", "message": error},
                    "instruction": "先调用 search_customers(name_query=...) 核验熟客关系与画像；确认 trusted_proxy_booking_eligible=true 且条件明确后，再将对方放入 known_players（占1席）调用 create_game。",
                })
                self.trace_recorder.record(trace_id, "tool_result", result.to_dict(), level="WARN")
                return SingleToolExecution(result=result, blocked_by_consistency=True)
            if self.creation_authorization_client is not None:
                # 审核可能等待模型，必须在输入栅栏之外执行。写入前重新核对运行版本。
                creation_scope = check_creation_authorization(
                    self.store, self.creation_authorization_client, call, message, trace_id=trace_id,
                    step_index=step_index * 100 + call_index, timeout_seconds=self.creation_authorization_timeout_seconds,
                    trace_recorder=self.trace_recorder, observed_tool_results=observed_results, require_gameplay_evidence=True,
                )
            elif private_creation_needs_party_review(call, message):
                creation_scope = CREATION_PARTY_UNCONFIRMED
        continued_play_until = None
        if (creation_scope == "create" and self.table_availability_client is not None and not verified
                and ordinary_private_message(message)
                and not call.arguments.get("alternative_to_game_id") and isinstance(proposed_requirement, dict)):
            # 带回同一待组桌的已约定时间，或只给本人解释的旧偏好。
            continued_play_until = check_table_availability(
                self.store, self.table_availability_client, message, trace_id=trace_id, step_index=step_index,
                timeout_seconds=self.table_availability_timeout_seconds, trace_recorder=self.trace_recorder,
                review_prior_play_until=True,
            )
            if (continued_play_until and continued_play_until.get("agreed_table_end_at")
                    and (error := validate_table_availability(call, continued_play_until))):
                result = ToolResult(name=call.name, called=False, allowed=False, call_id=call_id, error=error, result={
                    "validation_error": {"code": "verified_table_availability_conflict", "message": error},
                    "table_availability_evidence": continued_play_until,
                    "instruction": "保留原委托和已确认的起止时间，按前述排期修正建局条件后重试，等工具结果再回复。",
                })
                self.trace_recorder.record(trace_id, "tool_table_availability_rejected",
                    {"call": call.to_dict(), "error": error, "step_index": step_index}, level="WARN")
                self.trace_recorder.record(trace_id, "tool_result", result.to_dict(), level="WARN")
                return SingleToolExecution(result=result, blocked_by_consistency=True)
        participation_scope = departure_deadline = None
        if (tool_confirms_seat(call)
                and tool_execution_scope(self.tool_gateway.store, message) is None and definition is not None
                and validate_schema(call.arguments, definition.schema) is None):
            participation_scope, departure_deadline = self._review_participation(
                call, message, trace_id=trace_id, step_index=step_index * 100 + call_index,
            )
        withdrawal_scope = None
        withdrawal_rejection = None
        if (ordinary_private_withdrawal(self.store, call, message)
                and definition is not None and validate_schema(call.arguments, definition.schema) is None
                and tool_execution_scope(self.tool_gateway.store, message) is None):
            withdrawal_scope, withdrawal_rejection = self._review_booked_withdrawal(
                call, message, trace_id=trace_id, run_version=run_version, step_index=step_index * 100 + call_index,
            )
        from ..group_chat.smoke_confirmation import SMOKE_TOOLS, verify_smoke_tool_source
        from ..domains.table_condition_negotiation import (
            ANSWER_TABLE_CONDITION, CANCEL_TABLE_CONDITION, REQUEST_TABLE_CONDITION, verify_table_condition_tool_source,
        )

        if (call.name in SMOKE_TOOLS and definition is not None and ordinary_private_message(message)
                and validate_schema(call.arguments, definition.schema) is None):
            # 独立复核在输入锁外，Store 写入时再核对同一版本的真实来话和原桌。
            verify_smoke_tool_source(self.store, self.table_availability_client, call, message,
                trace_id=trace_id, timeout_seconds=self.table_availability_timeout_seconds,
                trace_recorder=self.trace_recorder)
        if (call.name in {REQUEST_TABLE_CONDITION, ANSWER_TABLE_CONDITION, CANCEL_TABLE_CONDITION} and definition is not None
                and ordinary_private_message(message) and tool_execution_scope(self.tool_gateway.store, message) is None
                and validate_schema(call.arguments, definition.schema) is None):
            # 独立核验协商或报名授权。读模型不持输入锁，落库时再复查本人来话与实际桌况。
            verify_table_condition_tool_source(self.store, self.table_availability_client, call, message,
                trace_id=trace_id, timeout_seconds=self.table_availability_timeout_seconds,
                trace_recorder=self.trace_recorder)
        self._emit(
            "before_tool_execute",
            trace_id=trace_id,
            payload={"call": call.to_dict(), "step_index": step_index, "call_index": call_index},
        )
        writes_state = definition is not None and definition.execution_mode in {"state_write", "draft_write"}
        # 本地写入与输入接收共享短提交边界；模型、审查和只读网络调用均不持此锁。
        fence = self.input_receipt_lock(message.conversation_id) if writes_state and self.input_receipt_lock else nullcontext()
        with fence:
            stale_result = self.stale_tool_result(call_name=call.name, message=message, run_id=run_id, run_version=run_version)
            if stale_result is not None:
                stale_result.call_id = call_id
                return SingleToolExecution(result=stale_result, blocked_by_stale_run=True)
            if participation_scope and participation_scope.get("scope") == "stake_mismatch":
                error = "顾客本轮核实的档位范围未覆盖这张桌的实际档位。"
                result = ToolResult(name=call.name, called=False, allowed=False, call_id=call_id, error=error, result={
                    "validation_error": {"code": "participation_stake_mismatch", "scope": "participate",
                                         "game_id": call.arguments["game_id"]},
                    "instruction": "没有占席。告诉顾客这桌实际的档位，先确认能不能接受。不要重复提交报名。",
                })
                self.trace_recorder.record(trace_id, "tool_result", result.to_dict(), level="WARN")
                return SingleToolExecution(result=result, blocked_by_consistency=True)
            if withdrawal_rejection is not None:
                result = ToolResult(name=call.name, called=False, allowed=False, call_id=call_id,
                                    error=str(withdrawal_rejection), result=withdrawal_rejection.feedback())
                self.trace_recorder.record(trace_id, "tool_result", result.to_dict(), level="WARN")
                return SingleToolExecution(result=result, blocked_by_consistency=True)
            if delegated_private_creation_needs_gameplay(call, message, creation_scope):
                error = "已核实顾客委托组局，但缺少这桌的具体玩法。"
                result = ToolResult(name=call.name, called=False, allowed=False, call_id=call_id, error=error, result={
                    "validation_error": {"code": "create_game_gameplay_required", "message": error},
                    "instruction": (
                        "本次未建局。保留原有组局委托、已核实的时间和其他条件。确认本人原话或可靠画像是否已有唯一玩法；"
                        "如果玩法仍未知，只问顾客想打哪种麻将，以 waiting_user 等回复。不要重问委托或已确认的时间，"
                        "不要用只读通配值、默认玩法、查局筛项或摘要猜测代替顾客玩法。"
                    ),
                })
                self.trace_recorder.record(trace_id, "tool_result", result.to_dict(), level="WARN")
                return SingleToolExecution(result=result, blocked_by_consistency=True)
            reference_contract = dict((context_payload or {}).get("message_reference_contract") or {})
            reference_contract.pop(OPENING_NOT_BEFORE, None)
            if verified_floor is not None:
                reference_contract[OPENING_NOT_BEFORE] = verified_floor
            reference_contract.pop("game_creation_authorization", None)
            if creation_scope is not None:
                reference_contract["game_creation_authorization"] = creation_scope
            reference_contract.pop("unknown_duration_participation", None)
            if participation_scope is not None:
                reference_contract["unknown_duration_participation"] = participation_scope
            reference_contract.pop("customer_departure_deadline", None)
            if departure_deadline is not None:
                reference_contract["customer_departure_deadline"] = departure_deadline
            reference_contract.pop(BOOKED_WITHDRAWAL_CONTRACT, None)
            if withdrawal_scope is not None:
                reference_contract[BOOKED_WITHDRAWAL_CONTRACT] = withdrawal_scope
            # 报名目标只从本条输入的持久群路由事实恢复，不接受模型上下文或消息 metadata 提议的目标。
            reference_contract.pop("group_board_claim", None)
            if call.name in {"join_game", "record_candidate_reply"}:
                board_claim = verified_board_claim_reference(self.tool_gateway.store, message)
                if board_claim is not None:
                    reference_contract["group_board_claim"] = board_claim
            self.trace_recorder.record(trace_id, "tool_called", {"call": call.to_dict(), "step_index": step_index, "call_index": call_index})
            result = self.tool_gateway.execute(
                call, trace_id=trace_id, conversation_id=message.conversation_id,
                sender_id=message.sender_id, sender_name=message.sender_name,
                step_index=step_index * 100 + call_index, source_message_id=message.message_id,
                message_reference_contract=reference_contract,
                execution_scope=tool_execution_scope(self.tool_gateway.store, message),
            )
        result.call_id = call_id
        result = apply_approximate_opening_search_evidence(result, verified)
        result = _label_exploratory_gameplay(self.store, message, result, verified, context, observed_results)
        if (call.name == "search_current_games" and result.called and result.allowed and not result.error
                and result.result.get("lookup_scope") == "specific_table" and ordinary_private_message(message)
                and ((verified or {}).get("conditional_opening_quote") or (primary or {}).get("conditional_opening_quote"))):
            matches = result.result.get("matches") or []
            if len(matches) == 1 and not result.result.get("alternatives") and not result.result.get("nearby_options"):
                matched = matches[0]["game"]
                if matched.get("planned_start_at") is None and matched.get("remaining_seats", 0) > 0:
                    has_bounds = bool((verified or {}).get("opening_bounds_supplied") or
                                      (primary or {}).get("opening_bounds_supplied"))
                    result = replace(result, result={**result.result, "table_availability_evidence": {
                        "opening_clarification_game_id": matched["game_id"],
                        **({"opening_bounds_supplied": True} if has_bounds else {}),
                        "reply_instruction": (
                            "顾客要开场合适才决定报名，本轮已明确可到及可接受的开场范围。"
                            "在范围内只问一个具体时间，如直接问这个时间开顾客本人能不能来。"
                            "别只问是否允许帮着问，不承诺留位。本人同意后再跟同桌商量，所有人同意才算约好。"
                            if has_bounds else
                            "顾客要开场合适才决定报名。这桌没有定开场。问他最晚几点开还打，"
                            "或请他确认一个确切可讨论的开场。笼统问愿不愿意留位不能解决开场，不先占席。"
                        ),
                    }})
        if (call.name == "create_game" and result.called and result.allowed and not result.error
                and ordinary_private_message(message)):
            # 只回灌给本人。成局提醒按已提交的局况核对当前资格；柔性时点仍须有本轮或同目标原话。
            game = result.result.get("game")
            if isinstance(game, dict) and (game_id := game.get("game_id")):
                notice = full_table_notice_creation_receipt(
                    self.store, game_id, conversation_id=message.conversation_id, customer_id=message.sender_id, at=now(),
                )
                if notice is not None:
                    result = replace(result, result={**result.result, "full_table_notice": notice})
            verified_schedule = verified or {}
            if (continued_play_until and continued_play_until.get("play_until_at") and isinstance(game, dict)
                    and game.get("planned_start_at") == continued_play_until["opening_at"]
                    and not has_agreed_game_duration(game.get("requirement") or {})):
                verified_schedule = continued_play_until
            timing_receipt = {}
            if verified_schedule.get("play_until_at") and not verified_schedule.get("must_end_by"):
                timing_receipt["play_until_at"] = verified_schedule["play_until_at"]
                if prior := verified_schedule.get("prior_play_until"):
                    timing_receipt["prior_play_until"] = prior
                else:
                    timing_receipt["current_play_until"] = {"source_message_id": message.message_id}
            if (verified_schedule.get("approximate_play_duration_only") is True and isinstance(game, dict)
                    and not has_agreed_game_duration(game.get("requirement") or {})):
                # 约数只承接给说这句话的本人，不能进入整桌时长或对其他顾客投影。
                timing_receipt.update(approximate_play_duration_only=True, source_message_id=message.message_id,
                                     agreed_duration_hours=None,
                                     reply_instruction="可简短承接顾客说的约数。明确这桌打多久还没约定。")
                if preference := verified_schedule.get("personal_duration_quote"):
                    timing_receipt["personal_duration_quote"] = preference
            if ((prior_duration := verified_schedule.get("prior_personal_duration")) and isinstance(game, dict)
                    and not has_agreed_game_duration(game.get("requirement") or {})):
                # 回执只解释未约定时长，来源是那条较早来话，不能用本轮开场答复的编号替代。
                timing_receipt.update(personal_play_duration_only=True, prior_personal_duration=prior_duration,
                                     agreed_duration_hours=None,
                                     reply_instruction="顾客此前说的是本人可打时长。说明这桌打多久还没约定。")
            if (superseded_duration or {}).get("reason") == "personal_search_duration_not_agreed":
                timing_receipt.update(personal_play_duration_only=True, source_message_id=message.message_id,
                                     agreed_duration_hours=None,
                                     reply_instruction="顾客说的是本人想打多久。这桌还没约定打多久，回复要讲清。")
            if timing_receipt:
                result = replace(result, result={**result.result, "table_availability_evidence": timing_receipt})
        if superseded_duration is not None and result.called and result.allowed and not result.error:
            self.trace_recorder.record(trace_id, "tool_read_duration_superseded", {
                **superseded_duration,
                "source_message_id": message.message_id,
                "run_version": run_version,
                "step_index": step_index,
                "create_call_id": call_id,
            })
        resolve_replaced_follow_up(self.store, result, observed_results, message, trace_id)
        self.trace_recorder.record(trace_id, "tool_result", result.to_dict())
        self._emit(
            "after_tool_execute",
            trace_id=trace_id,
            payload={
                "call": call.to_dict(),
                "result": result.to_dict(),
                "conversation_id": message.conversation_id,
                "sender_id": message.sender_id,
                "source_message_id": message.message_id,
                "step_index": step_index,
                "call_index": call_index,
            },
        )
        for transition in result.state_transitions:
            event = "state_transition_replayed" if result.deduplicated else "state_transition"
            self.trace_recorder.record(trace_id, event, transition.to_dict())
        return SingleToolExecution(result=result)

    def _review_booked_withdrawal(self, call: ToolCall, message: UserMessage, *, trace_id: str,
                                   run_version: int, step_index: int) -> tuple[dict[str, Any], BookedWithdrawalRejected | None]:
        """锁外独立核对明确退席，始终向事务标明本轮是否已取得占座者授权。"""
        game_id = call.arguments["game_id"]
        source = {"message_id": message.message_id, "conversation_id": message.conversation_id,
                  "sender_id": message.sender_id, "trace_id": trace_id, "conversation_version": int(run_version),
                  "message_sha256": sha256(message.text.encode()).hexdigest()}
        scope = {"game_id": game_id, "source": source, "state": None}
        revision = self.store.game_participation_revision(game_id, message.sender_id)
        try:
            game = self.store.require_game(game_id)
        except ValueError:
            return scope, None
        participant = next((item for item in game.participants if item.customer_id == message.sender_id), None)
        state = booked_withdrawal_state(game, participant)
        if state is None:
            return scope, None
        if self.store.game_participation_revision(game_id, message.sender_id) != revision:
            return scope, BookedWithdrawalRejected(stale=True)
        state["audit_revision"] = revision
        if self.participation_authorization_client is None:
            self.trace_recorder.record(trace_id, "booked_withdrawal_authorization_unavailable", {
                "step_index": step_index, "reason": "no_client_configured",
                "game_id": game_id, "source_message_id": message.message_id,
            }, level="WARN")
            return scope, BookedWithdrawalRejected()
        confirmed = check_booked_withdrawal(
            self.store, self.participation_authorization_client, message, game, source=source, state=state,
            step_index=step_index, timeout_seconds=self.participation_authorization_timeout_seconds,
            trace_recorder=self.trace_recorder,
        )
        if not confirmed:
            return scope, BookedWithdrawalRejected()
        scope["state"] = state
        return scope, None

    def _review_participation(self, call: ToolCall, message: UserMessage, *, trace_id: str,
                              step_index: int) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        """在锁外绑定本人时限及留位授权，写入事务按当前桌况重查。"""
        if call.arguments.get("customer_id") != message.sender_id:
            return {"scope": "unconfirmed"} if self.participation_authorization_client is not None else None, None
        return self.review_table_participation(call.arguments["game_id"], message, trace_id=trace_id, step_index=step_index)

    def review_table_participation(self, game_id: str, message: UserMessage, *, trace_id: str,
                                   step_index: int) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        """核对本人来话对指定桌的授权及时限；可供规划重做判断，不执行占席。"""
        unavailable = {"scope": "unconfirmed"} if self.participation_authorization_client is not None else None
        try:
            game = self.store.require_game(game_id)
            validate_game_accepts_confirmation(game)
        except ValueError:
            return unavailable, None
        if not participation_access_source(
            self.store, game, conversation_id=message.conversation_id, sender_id=message.sender_id,
        ):
            return unavailable, None
        deadline = customer_participation_deadline(self.store, message, game)
        if (self.table_availability_client is not None and ordinary_private_message(message)
                and requires_table_clock_review(message)):
            # 采用当前本人原话的首轮查局核验。只读补查可能没有档位证据，
            # 不能用它覆盖原判断，也不能把其他局的筛选范围作为同桌限制。
            evidence = check_table_availability(
                self.store, self.table_availability_client, message, trace_id=trace_id, step_index=step_index,
                timeout_seconds=self.table_availability_timeout_seconds, trace_recorder=self.trace_recorder,
                cached_only=True,
            ) or {}
            bounds = evidence.get("accepted_stake_range")
            if (bounds and evidence.get("lookup_scope") == "specific_table"
                    and not evidence.get("also_requests_personal_options")
                    and evidence.get("supporting_customer_refs") == [evidence.get("current_ref")]
                    and any(lower < bounds["min"] or upper > bounds["max"]
                            for lower, upper, _ in stake_options(game.requirement))):
                # 搜索只要求区间相交；占席必须接受现行桌况的整个档位。
                return {"scope": "stake_mismatch"}, deadline
        if has_agreed_game_duration(game.requirement) or self.participation_authorization_client is None:
            return unavailable, deadline
        scope = check_unknown_duration_participation(
            self.store, self.participation_authorization_client, message, game, trace_id=trace_id,
            step_index=step_index, timeout_seconds=self.participation_authorization_timeout_seconds,
            trace_recorder=self.trace_recorder,
        )
        return scope, deadline

    def stale_tool_result(
        self,
        *,
        call_name: str,
        message: UserMessage,
        run_id: str,
        run_version: int,
    ) -> ToolResult | None:
        """拒绝旧版本尚未执行的工具提案；已提交的工具事实不回滚。"""
        current_version = self.store.conversation_version(message.conversation_id)
        stale_input_batch = input_batch_run_is_stale(self.store, message)
        if current_version == int(run_version) and not stale_input_batch:
            return None
        return ToolResult(
            name=call_name,
            called=False,
            allowed=False,
            result={
                "run_id": run_id,
                "run_version": run_version,
                "current_version": current_version,
                "stale_input_batch": stale_input_batch,
                "instruction": (
                    "This run is stale because a newer user fragment or conversation turn arrived. "
                    "Do not write state or create drafts from the old version; rebuild context from the latest user input."
                ),
            },
            error="stale run: input batch or conversation version changed before the tool could execute",
        )

    def _emit(self, event_name: str, *, trace_id: str, payload: dict[str, Any]) -> None:
        if self.hook_manager is not None:
            self.hook_manager.emit(event_name, trace_id=trace_id, payload=payload)


__all__ = ["ToolExecutionService", "input_batch_run_is_stale"]
