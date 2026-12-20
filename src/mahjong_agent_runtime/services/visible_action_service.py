"""统一处理客户可见文本的生成、审查、持久化和最终回复。

"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable

from ..customer_visible_contract import (
    CUSTOMER_EXECUTION_FAILURE_REPLY, customer_visible_arrival_play_violations, customer_visible_current_recruiting_declaration,
    customer_visible_duration_fit_violations, customer_visible_fixed_opening_mode_violations, customer_visible_own_seat_violations,
    customer_visible_seat_claim_violations, customer_visible_waiting_match_seat_violations, customer_visible_table_smoke_violations, customer_visible_table_start_violations,
)

from ..copywriting import action_with_customer_visible_rewrites
from ..domains.context_builders.game_context import build_game_context
from ..domains.full_table_notice import (
    DIRECT_FULL_TABLE_NOTICE, full_table_notice_creation_receipt, full_table_task_for_direct_reply,
)
from ..domains.invitation_policy import (
    INVITE_DECLINE_NOT_WITHDRAWAL, invite_decline_claims_seat_release, invite_decline_without_seat_release,
    invite_duration_terms,
)
from ..domains.delivered_game_offer import (
    DELIVERED_GAME_OFFER, carried_game_reference_for_review, game_offer_for_review, latest_table_query_index,
    ordinary_private_message, own_seat_fact_for_private_reply,
    seat_facts_for_reply,
    table_duration_facts_for_reply, table_opening_fact_for_private_reply,
)
from ..domains.model_context import public_game_lookup_projection
from ..group_chat.tool_scope import waiting_match_notice_game
from ..hooks import HookManager
from ..models import AgentAction, Game, ToolResult, UserMessage, now
from ..runtime_components import ActionProcessingResult, TurnBudgets
from ..stores import AgentStore
from ..visibility import (
    CustomerVisibleProcessor,
    customer_visible_content_review_approved,
    customer_visible_items_for_action,
)
from ..customer_visible_review import CUSTOMER_VISIBLE_CONTENT_REVIEW_TOOL_NAME, external_action_evidence_from_tool_results
from .tool_service import ToolExecutionService, input_batch_run_is_stale


_DRAFT_REVIEW_FIELDS = {"content_review_approved", "content_review_trace_id"}
_PENDING_TABLE_SIGNUP = "pending_same_table_signup"
_UNREGISTERED_RECRUITMENT = "table_recruitment.no_registered_table"


def _private_reply_table_scope_is_empty(
    store: AgentStore, message: UserMessage, context: dict[str, Any], tool_evidence: list[dict[str, Any]],
) -> bool:
    """在私聊无其他桌引用时复查库内相关桌，投影或查询的缺失本身不证明没有桌。"""
    metadata = message.metadata or {}
    if (not ordinary_private_message(message) or message.quoted_message is not None
            or metadata.get("source") == "group_private_continuation" or metadata.get("group_topic_source")
            or metadata.get("input_source") == "system_trigger"
            or context.get("quoted_message_context") or context.get(DELIVERED_GAME_OFFER)
            or any(context.get(key) != [] for key in (
                "active_game_visible_summaries", "sender_active_game_memberships", "group_room_board_games",
            ))):
        return False
    for entry in tool_evidence:
        if entry.get("called") is True and entry.get("allowed") is True and not entry.get("error"):
            result = entry.get("result")
            # 完整空查没有提供另一张可指认的桌，仍以库内相关桌为准。缺回执、截断或查到桌时保持不确定。
            if entry.get("name") == "search_current_games":
                if (not isinstance(result, dict) or result.get("matches") != [] or result.get("selection_truncated")
                        or result.get("match_count") not in (None, 0)
                        or any(result.get(key) for key in ("alternatives", "nearby_options"))):
                    return False
            elif (entry.get("name") in {"create_game", "join_game", "record_candidate_reply"}
                    or isinstance(result, dict) and (result.get("game_id") or result.get("game"))):
                return False
    return not build_game_context(store, conversation_id=message.conversation_id, sender_id=message.sender_id).games


def _with_draft_review_proof(action: AgentAction, *, approved_trace_id: str | None = None) -> AgentAction:
    """清理草稿中的保留审核字段，只接纳当前后端独立审核的成功凭证。"""

    payload = action.to_dict()
    changed = False
    for call in payload.get("tool_calls") or []:
        if not isinstance(call, dict) or not isinstance(call.get("arguments"), dict):
            continue
        item_key = {
            "create_invite_drafts": "invitations",
            "create_outbound_message_drafts": "drafts",
        }.get(str(call.get("name") or ""))
        items = call["arguments"].get(item_key) if item_key else None
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            raw_metadata = item.get("metadata")
            metadata = raw_metadata if isinstance(raw_metadata, dict) else {}
            if approved_trace_id is None and _DRAFT_REVIEW_FIELDS.isdisjoint(metadata):
                continue
            metadata = {key: value for key, value in metadata.items() if key not in _DRAFT_REVIEW_FIELDS}
            if approved_trace_id is not None:
                metadata.update({"content_review_approved": True, "content_review_trace_id": approved_trace_id})
            item["metadata"] = metadata
            changed = True
    return AgentAction.from_payload(payload) if changed else action


def attach_content_review_proof(action: AgentAction, *, trace_id: str) -> AgentAction:
    """为已批准的外发草稿加盖后端持有的审核证据。"""

    return _with_draft_review_proof(action, approved_trace_id=trace_id)


def customer_visible_rewrites(result: ToolResult) -> dict[str, str]:
    """从生成工具结果中读取条目标识到最终文本的重写映射。"""

    return {
        str(item.get("item_id") or ""): str(item.get("final_text") or "")
        for item in result.result.get("item_rewrites", [])
        if isinstance(item, dict)
    }


def _tool_visible_items(store: AgentStore, action: AgentAction, message: UserMessage) -> list[dict[str, Any]]:
    """为每条邀约绑定原会话中的匿名桌况，原会话以外的牌局不提供事实。"""
    items = customer_visible_items_for_action(action)
    games: dict[str, Game | None] = {}
    for item in items:
        game_id = item.get("game_id")
        if item.get("source") != "create_invite_drafts" or not isinstance(game_id, str):
            continue
        if game_id not in games:
            try:
                game = store.require_game(game_id)
            except ValueError:
                games[game_id] = None
            else:
                games[game_id] = game if game.conversation_id == message.conversation_id else None
        game = games[game_id]
        if game is None:
            continue
        public = public_game_lookup_projection(game.to_dict())
        # 候选人只能看到做决定所需的桌况。公开看板上可看的席位，也不进入私邀。
        table = {key: public[key] for key in ("game_id", "planned_start_at", "planned_end_at") if key in public}
        terms = public["requirement"]
        table["requirement"] = {key: terms[key] for key in (
            "requested_game", "game_type", "game_variant", "variant", "ruleset", "stake",
            "base_stake", "cap_score", "stake_label", "stake_range", "stakes", "smoke_preference",
            "start_time_kind", "start_time", "duration_kind", "duration_hours", "duration",
        ) if key in terms}
        item["recipient_visible_table"] = table
        if (duration := invite_duration_terms(game)["duration_hours"]) is not None:
            item["invite_agreed_duration_hours"] = duration
    return items


@dataclass(slots=True)
class CustomerVisibleActionService:
    """统一收口可能让客户看到的工具草稿和最终回复。

    上游：``ActionProcessor.process_action``。这里负责文本生成/审查和持久化边界；
    真正执行工具委托 ``ToolExecutionService``，真正通道发送仍由应用层完成。
    """

    store: AgentStore
    trace_recorder: Any
    tool_execution_service: ToolExecutionService
    hook_manager: HookManager | None = None
    attention_handler: Callable[[UserMessage, str, str, int, str, bool], None] | None = None

    def process_tool_action(
        self,
        action: AgentAction,
        *,
        processor: CustomerVisibleProcessor,
        message: UserMessage,
        trace_id: str,
        context_payload: dict[str, Any],
        previous_pending_tool_results: list[ToolResult],
        step_index: int,
        budgets: TurnBudgets,
        run_id: str,
        run_version: int,
    ) -> ActionProcessingResult:
        """仅对邀请/外发草稿保留独立生成与审查，再为获批动作加凭证并执行工具。

        审查失败时只把结构化反馈回灌给下一模型步，不会执行包含外发草稿的工具。
        """

        # 即使当前关闭独立审核，模型提出的草稿也不能自行取得人工外发所依赖的审核凭证。
        action = _with_draft_review_proof(action)
        collected_results: list[ToolResult] = []
        stale = self._stop_superseded(action, message=message, trace_id=trace_id, run_id=run_id, run_version=run_version)
        if stale is not None:
            return stale
        review_items = _tool_visible_items(self.store, action, message)
        original_text = {
            str(item.get("item_id") or ""): str(item.get("text") or "") for item in review_items
        }
        generation_result = processor.run_text_generation(
            message=message,
            trace_id=trace_id,
            action=action,
            items=review_items,
            context_payload=context_payload,
            turn_budget=budgets.text_generation,
            generation_scope="tool_calls",
        )
        if generation_result is not None:
            collected_results.append(generation_result)
            action = self.apply_customer_visible_rewrites(action, generation_result, trace_id=trace_id)
            review_items = _tool_visible_items(self.store, action, message)
        review_items = [
            {
                **item,
                "source_text": original_text.get(
                    str(item.get("item_id") or ""),
                    str(item.get("text") or ""),
                ),
            }
            for item in review_items
        ]

        stale = self._stop_superseded(action, message=message, trace_id=trace_id, run_id=run_id, run_version=run_version,
                                      tool_results=collected_results)
        if stale is not None:
            return stale
        review_result = processor.run_content_review(
            message=message,
            trace_id=trace_id,
            action=action,
            review_items=review_items,
            context_payload=context_payload,
            turn_budget=budgets.review,
            review_scope="tool_calls",
            on_failure=lambda reason, retrying: self._notify_review_failure(
                message, trace_id, run_id, run_version, reason, retrying),
            may_retry=lambda: not self.run_is_stale(message, run_version),
        )
        if review_result is not None:
            collected_results.append(review_result)
            self.trace_recorder.record(trace_id, "tool_result", review_result.to_dict())
            self.store.append_tool_turn(
                message.conversation_id,
                json.dumps([review_result.to_dict()], ensure_ascii=False),
                trace_id,
            )
            stale = self._stop_superseded(action, message=message, trace_id=trace_id, run_id=run_id, run_version=run_version,
                                          tool_results=collected_results)
            if stale is not None:
                return stale
            if review_result.result.get("transport_timeout_exhausted"):
                return self._stop_after_review_timeout(action, message=message, trace_id=trace_id,
                    run_id=run_id, run_version=run_version, tool_results=collected_results)
            if not customer_visible_content_review_approved(review_result):
                return ActionProcessingResult(
                    action=action,
                    tool_results=collected_results,
                    pending_tool_results=[review_result],
                    continue_loop=True,
                )
            action = attach_content_review_proof(action, trace_id=trace_id)

        execution = self.tool_execution_service.execute_tool_calls(
            action,
            message=message,
            trace_id=trace_id,
            previous_step_tool_results=list(previous_pending_tool_results),
            step_index=step_index,
            run_id=run_id,
            run_version=run_version,
            context_payload=context_payload,
        )
        collected_results.extend(execution.tool_results)
        if execution.stop_loop:
            return ActionProcessingResult(
                action=action,
                tool_results=collected_results,
                pending_tool_results=execution.pending_tool_results,
                final_reply=execution.final_reply,
                stop_loop=True,
            )
        return ActionProcessingResult(
            action=action,
            tool_results=collected_results,
            pending_tool_results=execution.pending_tool_results,
            continue_loop=True,
        )

    def _may_require_pending_signup_check(
        self,
        *,
        action: AgentAction,
        message: UserMessage,
        offer: dict[str, Any] | None,
        context_payload: dict[str, Any],
        tool_evidence: list[dict[str, Any]],
    ) -> bool:
        """纯只读判断是否需要先调用参与授权小模型核对原桌漏报名，避免投机阶段产生额外模型调用。"""
        scope = action.objective_state.get("request_scope") or {}
        prior_offer = context_payload.get(DELIVERED_GAME_OFFER) or {}
        if (not offer or not isinstance(scope, dict) or scope.get("kind") != "specific_game_choice"
                or prior_offer.get("game_id") != offer["game_id"] or prior_offer.get("terms") != offer["terms"]
                or message.message_id not in (scope.get("source_message_ids") or [])
                or self.tool_execution_service.participation_authorization_client is None
                or not any(tool["name"] == "join_game" for tool in context_payload.get("available_tools") or [])):
            return False
        if any(tool.get("name") in {"join_game", "record_candidate_reply", "request_late_arrival",
                                   "request_table_condition_negotiation"} for tool in tool_evidence):
            return False
        lookup_index = latest_table_query_index(tool_evidence)
        lookup = tool_evidence[lookup_index] if lookup_index is not None else None
        if (not lookup or (lookup.get("result") or {}).get("lookup_scope") != "specific_table"
                or any(row.get("game_id") == offer["game_id"] and row.get("participation_already_recorded") is True
                       for row in context_payload.get("sender_active_game_memberships") or [])):
            return False
        return True

    def build_reply_review_target(
        self,
        action: AgentAction,
        *,
        message: UserMessage,
        trace_id: str,
        context_payload: dict[str, Any],
        proposed_reply: str,
        tool_evidence: list[dict[str, Any]],
        offer: dict[str, Any] | None,
    ) -> tuple[dict[str, Any], dict[str, Any], Any]:
        """以纯只读方式构建对客回复的待审条目、审查上下文及满桌通知引用，供投机与正式审查共用。"""
        private = ordinary_private_message(message)
        seat_facts = seat_facts_for_reply(self.store, message, tool_evidence, trace_id=trace_id)
        own_seat = own_seat_fact_for_private_reply(self.store, message,
            context_payload.get("active_game_visible_summaries") or [], tool_evidence, seat_facts)
        # 同一私聊可重新核对本人委托的原桌及渠道。只提供当前条件路径，不生成通知任务。
        review_context = {**context_payload, "existing_own_full_table_notice": None}
        if own_seat and own_seat.get("participation_already_recorded") is True:
            game_id = own_seat["game_id"]
            notice = full_table_notice_creation_receipt(
                self.store, game_id, conversation_id=message.conversation_id, customer_id=message.sender_id, at=now(),
            )
            if notice:
                review_context["existing_own_full_table_notice"] = {"game_id": game_id, **notice}
        table_duration = table_duration_facts_for_reply(self.store, seat_facts, own_seat)
        lookup_index = latest_table_query_index(tool_evidence) if private and table_duration else None
        opening_clarification = False
        opening_bounds_supplied = False
        if lookup_index is not None and table_duration["planned_start_at"] is None:
            lookup = tool_evidence[lookup_index].get("result") or {}
            availability = lookup.get("table_availability_evidence") or {}
            question_game = availability.get("opening_clarification_game_id")
            opening_clarification = question_game == table_duration["game_id"] and not any(
                tool.get("name") in {"request_table_condition_negotiation", "request_late_arrival",
                                     "join_game", "record_candidate_reply"}
                and tool.get("called") is True and tool.get("allowed") is True and not tool.get("error")
                for tool in tool_evidence[lookup_index + 1:]
            )
            opening_bounds_supplied = opening_clarification and availability.get("opening_bounds_supplied") is True
        full_notice = full_table_task_for_direct_reply(self.store, message, tool_evidence, trace_id=trace_id) if private else None
        review_item = {
            "item_id": "reply_to_user",
            "source": "reply_to_user",
            "recipient_id": message.sender_id,
            "recipient_name": message.sender_name,
            "text": proposed_reply,
            "source_text": proposed_reply,
            "action_evidence": external_action_evidence_from_tool_results(tool_evidence),
            **({"game_offer_candidate": offer} if offer else {}),
            **({"seat_claim_evidence": seat_facts} if seat_facts else {}),
            **({"same_table_membership_evidence": own_seat} if own_seat else {}),
            **({"table_duration_fit_evidence": table_duration} if table_duration else {}),
            **({"opening_clarification": True} if opening_clarification else {}),
            **({"opening_bounds_supplied": True} if opening_bounds_supplied else {}),
            **({"full_table_notice_game_id": full_notice.aggregate_id} if full_notice else {}),
        }
        return review_item, review_context, full_notice

    def prepare_speculative_reply_review(
        self,
        action: AgentAction,
        *,
        processor: CustomerVisibleProcessor,
        message: UserMessage,
        trace_id: str,
        context_payload: dict[str, Any],
    ) -> tuple[Any, float, list[dict[str, str]]] | None:
        """在主模型 SSE 流吐出 ``reply_to_user`` 后只读构造审查消息；有前置副作用风险时返回 None。"""
        if not processor.review_enabled or bool(message.metadata.get("internal_event")) or action.response_mode == "silent":
            return None
        proposed_reply = action.reply_to_user.strip()
        if not proposed_reply:
            return None
        tool_evidence = list(context_payload.get("turn_tool_evidence") or context_payload.get("previous_tool_results") or [])
        offer = game_offer_for_review(self.store, message, action, tool_evidence)
        if offer is None:
            offer = carried_game_reference_for_review(
                self.store, message, action, context_payload.get(DELIVERED_GAME_OFFER), tool_evidence,
            )
        if self._may_require_pending_signup_check(
            action=action,
            message=message,
            offer=offer,
            context_payload=context_payload,
            tool_evidence=tool_evidence,
        ):
            return None
        review_item, review_context, _ = self.build_reply_review_target(
            action,
            message=message,
            trace_id=trace_id,
            context_payload=context_payload,
            proposed_reply=proposed_reply,
            tool_evidence=tool_evidence,
            offer=offer,
        )
        prepared = processor.prepare_content_review_request(
            message=message,
            action=action,
            review_items=[review_item],
            context_payload=review_context,
            review_scope="reply_to_user",
        )
        if prepared is None:
            return None
        client, timeout_seconds, _, messages = prepared
        return client, timeout_seconds, messages
    def process_reply_action(
        self,
        action: AgentAction,
        *,
        processor: CustomerVisibleProcessor,
        message: UserMessage,
        trace_id: str,
        context_payload: dict[str, Any],
        budgets: TurnBudgets,
        step_index: int,
        run_id: str,
        run_version: int,
    ) -> ActionProcessingResult:
        """把主Agent最终原稿直接交独立审查并持久化，不再由第二模型改写业务沟通行为。

        普通回复写为待运营发送的 assistant turn；``internal_event`` 只写内部记录，
        新版本已到达时则拦截当前陈旧运行的输出。审查拒绝仅回灌主Agent重新生成，
        不采纳审查器的建议文本作为客户回复；通道发送仍由应用层负责。
        """

        collected_results: list[ToolResult] = []
        stale = self._stop_superseded(action, message=message, trace_id=trace_id, run_id=run_id, run_version=run_version)
        if stale is not None:
            return stale
        proposed_reply = action.reply_to_user.strip()
        if action.needs_human and not proposed_reply:
            proposed_reply = CUSTOMER_EXECUTION_FAILURE_REPLY

        if bool(message.metadata.get("internal_event")):
            return self._complete_internal_event(
                action,
                message=message,
                trace_id=trace_id,
                proposed_reply=proposed_reply,
                run_id=run_id,
                run_version=run_version,
            )

        # 静默是明确的终止决策，不生成空的发送草稿，也不消耗话术/审查调用。
        if action.response_mode == "silent":
            self.trace_recorder.record(trace_id, "final_output", {
                "reply": "", "response_mode": "silent", "silence_reason": action.silence_reason,
                "objective_status": action.objective_status,
            })
            self.store.append_assistant_turn(message.conversation_id, "", trace_id,
                                             metadata={"delivery_status": "intentionally_silent",
                                                       "silence_reason": action.silence_reason})
            return ActionProcessingResult(action=action, final_reply="", stop_loop=True)

        tool_evidence = list(context_payload.get("turn_tool_evidence") or context_payload.get("previous_tool_results") or [])
        private = ordinary_private_message(message)
        offer = game_offer_for_review(self.store, message, action, tool_evidence)
        if offer is None:
            offer = carried_game_reference_for_review(
                self.store, message, action, context_payload.get(DELIVERED_GAME_OFFER), tool_evidence,
            )
        signup = self._pending_signup_feedback(action=action, message=message, offer=offer, context_payload=context_payload,
                                               tool_evidence=tool_evidence, trace_id=trace_id, step_index=step_index)
        if signup is not None:
            stale = self._stop_superseded(action, message=message, trace_id=trace_id, run_id=run_id,
                                          run_version=run_version)
            if stale is not None:
                return stale
            self.trace_recorder.record(trace_id, "tool_result", signup.to_dict())
            self.store.append_tool_turn(message.conversation_id, json.dumps([signup.to_dict()], ensure_ascii=False), trace_id)
            return ActionProcessingResult(action=action, tool_results=[signup], pending_tool_results=[signup], continue_loop=True)
        already_review_rejected = any(
            isinstance(item, dict)
            and item.get("name") == CUSTOMER_VISIBLE_CONTENT_REVIEW_TOOL_NAME
            and isinstance(item.get("result"), dict)
            and item["result"].get("approved") is False
            for item in tool_evidence
        )
        if (
            private
            and processor.reply_polish_client is not None
            and proposed_reply
            and proposed_reply != CUSTOMER_EXECUTION_FAILURE_REPLY
            and not already_review_rejected
        ):
            # 仅在私聊首次出稿时由轻量化“嘴巴”模型润色，润色后照常进入独立审查与确定性校验；
            # 若被审查打回，后续由主模型按审查指令精确重写，不再二次改写以免循环。
            relationship = "熟客" if message.sender_id in self.store.customers else "陌生新客"
            proposed_reply = processor.polish_customer_reply(
                message=message,
                trace_id=trace_id,
                draft=proposed_reply,
                relationship=relationship,
                turn_budget=budgets.review,
            )
        review_item, review_context, full_notice = self.build_reply_review_target(
            action,
            message=message,
            trace_id=trace_id,
            context_payload=context_payload,
            proposed_reply=proposed_reply,
            tool_evidence=tool_evidence,
            offer=offer,
        )
        stale = self._stop_superseded(action, message=message, trace_id=trace_id, run_id=run_id, run_version=run_version,
                                      tool_results=collected_results)
        if stale is not None:
            return stale
        review_result = processor.run_content_review(
            message=message,
            trace_id=trace_id,
            action=action,
            review_items=[review_item],
            context_payload=review_context,
            turn_budget=budgets.review,
            review_scope="reply_to_user",
            on_failure=lambda reason, retrying: self._notify_review_failure(
                message, trace_id, run_id, run_version, reason, retrying),
            may_retry=lambda: not self.run_is_stale(message, run_version),
        )
        if review_result is not None:
            collected_results.append(review_result)
            self.trace_recorder.record(trace_id, "tool_result", review_result.to_dict())
            self.store.append_tool_turn(
                message.conversation_id,
                json.dumps([review_result.to_dict()], ensure_ascii=False),
                trace_id,
            )
            stale = self._stop_superseded(action, message=message, trace_id=trace_id, run_id=run_id, run_version=run_version,
                                          tool_results=collected_results)
            if stale is not None:
                return stale
            if review_result.result.get("transport_timeout_exhausted"):
                return self._stop_after_review_timeout(action, message=message, trace_id=trace_id,
                    run_id=run_id, run_version=run_version, tool_results=collected_results)
            if not customer_visible_content_review_approved(review_result):
                return ActionProcessingResult(
                    action=action,
                    tool_results=collected_results,
                    pending_tool_results=[review_result],
                    continue_loop=True,
                )

        if self.run_is_stale(message, run_version):
            self._trace_stale_reply(message, trace_id=trace_id, run_id=run_id, run_version=run_version)
            return ActionProcessingResult(
                action=action,
                tool_results=collected_results,
                final_reply="",
                stop_loop=True,
            )

        # 审查可能关闭，也可能在另一个会话补位或开打后才返回。发送前复核与本轮查询绑定的局况。
        fresh_seat_facts = seat_facts_for_reply(self.store, message, tool_evidence, trace_id=trace_id)
        own_seat = own_seat_fact_for_private_reply(self.store, message,
            context_payload.get("active_game_visible_summaries") or [], tool_evidence, fresh_seat_facts)
        fresh_duration = table_duration_facts_for_reply(self.store, fresh_seat_facts, own_seat)
        seat_violations = customer_visible_seat_claim_violations(proposed_reply, fresh_seat_facts)
        if waiting_game := waiting_match_notice_game(message):
            # 系统通知只谈一桌；独审即使漏过反写的缺口，也要回喂实际人数让模型重写。
            seat_violations += customer_visible_waiting_match_seat_violations(
                proposed_reply, waiting_game.get("remaining_seats"),
            )
            fresh_seat_facts = [waiting_game]
        membership_violations = customer_visible_own_seat_violations(proposed_reply, own_seat)
        smoke_violations = customer_visible_table_smoke_violations(proposed_reply, own_seat)
        start_violations = customer_visible_table_start_violations(proposed_reply, fresh_seat_facts) if private else []
        opening_mode_violations = customer_visible_fixed_opening_mode_violations(
            proposed_reply, table_opening_fact_for_private_reply(self.store, fresh_seat_facts, own_seat),
        ) if private else []
        duration_violations = customer_visible_duration_fit_violations(proposed_reply, fresh_duration)
        readiness_violations = customer_visible_arrival_play_violations(proposed_reply, own_seat)
        recruitment_violations = (
            [_UNREGISTERED_RECRUITMENT]
            if customer_visible_current_recruiting_declaration(proposed_reply)
            and _private_reply_table_scope_is_empty(self.store, message, context_payload, tool_evidence)
            else []
        )
        decline_violations = (
            [INVITE_DECLINE_NOT_WITHDRAWAL] if private and invite_decline_without_seat_release(tool_evidence)
            and invite_decline_claims_seat_release(proposed_reply) else []
        )
        if violations := (seat_violations + membership_violations + smoke_violations + start_violations + opening_mode_violations
                          + duration_violations + readiness_violations + recruitment_violations + decline_violations):
            rejection = ToolResult(name=CUSTOMER_VISIBLE_CONTENT_REVIEW_TOOL_NAME, called=True, allowed=True, result={
                "approved": False, "review_scope": "reply_to_user",
                "violations": [f"customer_visible_contract:{rule}" for rule in violations],
                "seat_claim_evidence": fresh_seat_facts,
                **({"same_table_membership_evidence": own_seat}
                   if own_seat and (membership_violations or smoke_violations or readiness_violations or opening_mode_violations)
                   else {}),
                **({"table_duration_fit_evidence": fresh_duration} if duration_violations else {}),
                **({"registered_table_in_private_scope": False} if recruitment_violations else {}),
                "instruction": (
                    ("按本轮真实核对的同桌余位重写。若同时说现在缺几位和顾客加入后缺几位，逐项按对应事实核对。"
                     "不能重复报名或用旧话术推断余位。" if seat_violations else "")
                    + ("当前这桌没有确认顾客本人已占席。可以报已核实的匿名桌况，或者如实说明他的登记还没办好。"
                       if membership_violations else "")
                    + ("当前原桌的烟况与待发稿不一致。顾客确认的是本桌条件且有权改变时，先更新原局再回；"
                       "没更新就按原桌实际状态说，不能报成已生效。" if smoke_violations else "")
                    + ("这桌仍在凑人，还未实际开打。按当前局况重写，不把原定开场当成已开打。" if start_violations else "")
                    + ("这桌已有原定开场。按实际原定时间和当前缺口答复。到点仍未齐可等人或与同桌协商；"
                       "人数凑齐不改变原定开场。" if opening_mode_violations else "")
                    + ("这桌没约好打多久。可以承接顾客说的到店和可打时间，但不能保证这些时间与本桌相容。"
                       if duration_violations else "")
                    + ("本人席位已登记，这桌仍缺人，还不能确认到店即可开打。请保留原席，说清还要等人。"
                       if readiness_violations else "")
                    + ("当前私聊没有已登记的相关牌桌。保留顾客已委托的目标；如仍缺开场条件，只问缺项，"
                       "不能把尚未建局说成已经在凑人。" if recruitment_violations else "")
                    + ("本次仅记下拒邀，未释放座位。请简短接住这次不参加。" if decline_violations else "")
                ),
            })
            self.trace_recorder.record(trace_id, "tool_result", rejection.to_dict())
            self.store.append_tool_turn(message.conversation_id, json.dumps([rejection.to_dict()], ensure_ascii=False), trace_id)
            return ActionProcessingResult(action=action, tool_results=[*collected_results, rejection],
                                          pending_tool_results=[rejection], continue_loop=True)

        # 独立审查必须绑定整条原样放行的可见回复。这里只记录待发送牌局引用，渠道回执前不可读作已送达。
        offer_receipt = None
        if offer and review_result is not None:
            reviews = review_result.result.get("item_reviews") or []
            if len(reviews) == 1:
                if (action.objective_status == "waiting_user"
                        and reviews[0].get("reviewed_game_offer_id") == offer["game_id"]
                        and not offer.get("game_reference_only")):
                    offer_receipt = {**offer, "recipient_id": message.sender_id}
                elif (reviews[0].get("reviewed_game_reference_id") == offer["game_id"]
                      or (action.objective_status == "waiting_user"
                          and reviews[0].get("reviewed_game_offer_id") == offer["game_id"]
                          and offer.get("game_reference_only"))):
                    offer_receipt = {**offer, "recipient_id": message.sender_id, "game_reference_only": True}
        full_notice_id = None
        if full_notice and review_result is not None:
            reviews = review_result.result.get("item_reviews") or []
            if len(reviews) == 1 and reviews[0].get("full_table_notice_quote"):
                full_notice_id = full_notice.task_id
        self.append_pending_assistant_turn(
            message.conversation_id,
            proposed_reply,
            trace_id,
            run_id=run_id,
            run_version=run_version,
            source_message=message,
            game_offer=offer_receipt,
            full_notice_id=full_notice_id,
        )
        self.trace_recorder.record(
            trace_id,
            "final_output",
            {"reply": proposed_reply, "objective_status": action.objective_status},
        )
        self._emit(
            "before_reply_send",
            trace_id=trace_id,
            payload={"reply": proposed_reply, "action": action.to_dict()},
        )
        review_needs_human = bool(review_result is not None and review_result.result.get("needs_human"))
        return ActionProcessingResult(
            action=action,
            tool_results=collected_results,
            final_reply=proposed_reply,
            stop_loop=True,
            runtime_status="needs_human" if (action.needs_human or review_needs_human) else None,
        )

    def _pending_signup_feedback(
        self, *, action: AgentAction, message: UserMessage, offer: dict[str, Any] | None, context_payload: dict[str, Any],
        tool_evidence: list[dict[str, Any]], trace_id: str, step_index: int,
    ) -> ToolResult | None:
        """只接续上一轮确实送达过的原桌；初次咨询由主模型正常回答。"""
        if not self._may_require_pending_signup_check(
            action=action,
            message=message,
            offer=offer,
            context_payload=context_payload,
            tool_evidence=tool_evidence,
        ):
            return None
        assert offer is not None
        authorization, hard_deadline = self.tool_execution_service.review_table_participation(
            offer["game_id"], message, trace_id=trace_id, step_index=step_index * 100,
        )
        if hard_deadline or not authorization or authorization.get("scope") not in {"direct_now", "accept_delivered_offer"}:
            return None
        return ToolResult(name=_PENDING_TABLE_SIGNUP, called=False, allowed=False, result={
            "validation_error": {"code": _PENDING_TABLE_SIGNUP, "game_id": offer["game_id"]},
            "instruction": (
                "同轮实际查到了原桌，独立校验已确认顾客这一轮授权加入这张桌。"
                "无需再问要不要报名。按原桌 ID 提交 join_game，先看执行回执再回复。"
                "本人到店和大概能打到几点是个人安排，保留原话，不承诺整桌开散场或到店前已经开打。"
            ),
        }, error="本轮已核实的原桌报名还没办理。")

    def apply_customer_visible_rewrites(
        self, action: AgentAction, result: ToolResult, *, trace_id: str
    ) -> AgentAction:
        """应用客户客户可见rewrites规则，并保持领域状态合法。"""
        rewrites = customer_visible_rewrites(result)
        if not rewrites:
            return action
        rewritten = action_with_customer_visible_rewrites(action, rewrites)
        self.trace_recorder.record(
            trace_id, "action_after_customer_visible_text_generation", rewritten.to_dict()
        )
        return rewritten

    def _stop_after_review_timeout(self, action: AgentAction, *, message: UserMessage, trace_id: str,
                                   run_id: str, run_version: int, tool_results: list[ToolResult]) -> ActionProcessingResult:
        """一次原样复审仍拿不到结果时保留店家待办，终止且不执行原草稿。"""
        self.append_pending_assistant_turn(message.conversation_id, CUSTOMER_EXECUTION_FAILURE_REPLY,
            trace_id, run_id=run_id, run_version=run_version, source_message=message)
        self.trace_recorder.record(trace_id, "final_output", {
            "reply": CUSTOMER_EXECUTION_FAILURE_REPLY, "reason": "reply_review_timeout_exhausted",
        }, level="WARN")
        return ActionProcessingResult(action=action, tool_results=tool_results,
            final_reply=CUSTOMER_EXECUTION_FAILURE_REPLY, stop_loop=True, runtime_status="needs_human")

    def _notify_review_failure(self, message: UserMessage, trace_id: str, run_id: str,
                               run_version: int, reason: str, retrying: bool) -> None:
        """审查故障和店家待办使用同一运行身份，重试仍须经过完整审查。"""
        if self.attention_handler is not None:
            self.attention_handler(message, trace_id, run_id, run_version, reason, retrying)

    def _stop_superseded(self, action: AgentAction, *, message: UserMessage, trace_id: str,
                         run_id: str, run_version: int, tool_results: list[ToolResult] | None = None) -> ActionProcessingResult | None:
        """生成/审查边界让旧输入静默停止；不会把旧审查反馈交回模型重试。"""
        if not self.run_is_stale(message, run_version):
            return None
        self._trace_stale_reply(message, trace_id=trace_id, run_id=run_id, run_version=run_version)
        return ActionProcessingResult(action=action, tool_results=list(tool_results or []), final_reply="", stop_loop=True)

    def run_is_stale(self, message: UserMessage, run_version: int) -> bool:
        return (
            self.store.conversation_version(message.conversation_id) != int(run_version)
            or input_batch_run_is_stale(self.store, message)
        )

    def append_pending_assistant_turn(
        self,
        conversation_id: str,
        text: str,
        trace_id: str,
        *,
        run_id: str,
        run_version: int,
        source_message: UserMessage,
        game_offer: dict[str, Any] | None = None,
        full_notice_id: str | None = None,
    ) -> None:
        """在当前输入版本下保存已审回执凭据；满桌任务只有看到实际送达才可结算。"""
        from contextlib import nullcontext
        fence = self.tool_execution_service.input_receipt_lock
        with fence(conversation_id) if fence else nullcontext():
            if self.run_is_stale(source_message, run_version):
                return
            if text == CUSTOMER_EXECUTION_FAILURE_REPLY:
                state = self.store.agent_run(run_id)
                if state is not None and state.handoff_wait_delivered:
                    return
            metadata = {"delivery_status": "pending_operator_send", "run_id": run_id, "conversation_version": run_version}
            if game_offer is not None:
                metadata[DELIVERED_GAME_OFFER] = game_offer
            if full_notice_id is not None:
                metadata[DIRECT_FULL_TABLE_NOTICE] = full_notice_id
            window = source_message.metadata.get("input_window")
            if isinstance(window, dict) and window.get("batch_id"):
                if type(window.get("batch_version")) is not int:
                    return
                metadata["input_window"] = {"batch_id": window["batch_id"], "batch_version": window["batch_version"],
                                            "sender_id": source_message.sender_id}
            self.store.append_assistant_turn(conversation_id, text, trace_id, metadata=metadata)

    def _complete_internal_event(
        self,
        action: AgentAction,
        *,
        message: UserMessage,
        trace_id: str,
        proposed_reply: str,
        run_id: str,
        run_version: int,
    ) -> ActionProcessingResult:
        summary = proposed_reply or "内部定时任务已完成。"
        self.store.append_assistant_turn(
            message.conversation_id,
            summary,
            trace_id,
            metadata={
                "internal_event": True,
                "delivery_mode": "internal_only",
                "run_id": run_id,
                "run_version": run_version,
            },
        )
        self.trace_recorder.record(
            trace_id,
            "final_output",
            {
                "reply": summary,
                "delivery_mode": "internal_only",
                "run_id": run_id,
                "run_version": run_version,
            },
        )
        return ActionProcessingResult(action=action, final_reply=summary, stop_loop=True)

    def _trace_stale_reply(
        self, message: UserMessage, *, trace_id: str, run_id: str, run_version: int
    ) -> None:
        payload = {
            "run_id": run_id,
            "run_version": run_version,
            "current_version": self.store.conversation_version(message.conversation_id),
        }
        self.trace_recorder.record(
            trace_id,
            "conversation_run_stale",
            {**payload, "blocked": "final_reply"},
            level="WARN",
        )
        self.trace_recorder.record(
            trace_id,
            "final_output",
            {**payload, "reply": "", "reason": "conversation_run_stale"},
            level="WARN",
        )

    def _emit(self, event_name: str, *, trace_id: str, payload: dict[str, Any]) -> None:
        if self.hook_manager is not None:
            self.hook_manager.emit(event_name, trace_id=trace_id, payload=payload)


__all__ = [
    "CustomerVisibleActionService",
    "attach_content_review_proof",
    "customer_visible_rewrites",
]
