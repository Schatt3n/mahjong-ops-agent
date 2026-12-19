"""构建并解析客户可见内容审查结果，将模型审查与后端安全合同衔接。"""

from __future__ import annotations

import json
from collections.abc import Collection
from copy import deepcopy
from datetime import datetime
from typing import Any

from .action_attribution import (
    action_attribution_contract,
    build_action_attribution_context,
    verified_action_attribution_spans,
)
from .customer_visible_contract import (
    customer_visible_action_claim_violations,
    customer_visible_candidate_invite_violations,
    customer_visible_seat_claim_violations,
    customer_visible_text_contract_violations,
)
from .models import AgentAction, ToolResult, UserMessage, now
from .forwarded_reference import FORWARDED_ONLY, FORWARDED_SOURCE
from .domains.delivered_game_offer import DELIVERED_GAME_OFFER, ordinary_private_message
from .domains.invitation_policy import (
    INVITE_AGREED_DURATION_REQUIRED, INVITE_DECLINE_NOT_WITHDRAWAL,
    invite_decline_claims_seat_release, invite_decline_without_seat_release, invite_includes_agreed_duration,
)
from .domains.model_context import has_agreed_game_duration
from .domains.query_contract import game_query_strategy_contract
from .domains.stake_values import parse_number
from .domains.value_utils import first_present_value
from .domains.context_builders.tool_results import (
    model_game_tool_evidence,
    reference_duplicate_latest_tool_results,
    reference_shared_query_contracts,
)
from .group_chat.topic_models import PUBLIC_TOPIC_FIELDS, TOPIC_INTENTS, validate_public_topic_summary
from .group_chat.tool_scope import is_full_table_notice_trigger, waiting_match_notice_game


CUSTOMER_VISIBLE_CONTENT_REVIEW_TOOL_NAME = "customer_visible_content_review"


def external_action_evidence_from_tool_results(
    tool_results: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """从后端 ToolResults 提取交付事实，用于最终回复审查。"""

    relevant_names = {
        "create_invite_drafts",
        "create_outbound_message_drafts",
        "update_invite_delivery_status",
        "request_late_arrival",
        "request_table_smoke_confirmation",
    }
    source_tool_names: list[str] = []
    draft_statuses: list[str] = []
    private_question_delivered = False
    for raw in tool_results:
        if not isinstance(raw, dict):
            continue
        name = str(raw.get("name") or "")
        if name not in relevant_names or not raw.get("called") or not raw.get("allowed") or raw.get("error"):
            continue
        source_tool_names.append(name)
        result = raw.get("result") if isinstance(raw.get("result"), dict) else {}
        if name == "request_late_arrival":
            private_question_delivered |= result.get("contact_started") is True
        if name == "request_table_smoke_confirmation":
            inquiry = result.get("table_smoke_inquiry")
            private_question_delivered |= isinstance(inquiry, dict) and inquiry.get("contact_started") is True
        for draft in result.get("drafts") or []:
            if isinstance(draft, dict) and draft.get("status"):
                draft_statuses.append(str(draft["status"]))
        recorded = result.get("recorded_status")
        if recorded:
            draft_statuses.append(str(recorded))
    if not source_tool_names:
        return None
    contact_started_statuses = {"sent", "confirmed", "declined", "negotiating", "no_reply"}
    return {
        "source": "backend_tool_results",
        "source_tool_names": source_tool_names,
        "draft_statuses": draft_statuses,
        "contact_started": private_question_delivered or any(status in contact_started_statuses for status in draft_statuses),
    }


def customer_visible_content_review_approved(result: ToolResult) -> bool:
    """返回审查工具是否批准了所有客户可见项目。"""

    return (
        result.name == CUSTOMER_VISIBLE_CONTENT_REVIEW_TOOL_NAME
        and result.called
        and result.allowed
        and result.error is None
        and bool(result.result.get("approved"))
    )


def customer_visible_items_for_action(action: AgentAction) -> list[dict[str, Any]]:
    """在执行前从工具参数中提取出站文本。"""

    items: list[dict[str, Any]] = []
    for call_index, call in enumerate(action.tool_calls, start=1):
        if call.name == "create_invite_drafts":
            for item_index, raw in enumerate(call.arguments.get("invitations") or [], start=1):
                if not isinstance(raw, dict):
                    continue
                text = str(raw.get("message_text") or "").strip()
                if text:
                    items.append(
                        {
                            "item_id": f"tool_calls[{call_index}].arguments.invitations[{item_index}].message_text",
                            "source": "create_invite_drafts",
                            "game_id": call.arguments.get("game_id"),
                            "recipient_id": str(raw.get("customer_id") or ""),
                            "recipient_name": str(raw.get("display_name") or raw.get("customer_id") or ""),
                            "text": text,
                        }
                    )
        if call.name == "create_outbound_message_drafts":
            for item_index, raw in enumerate(call.arguments.get("drafts") or [], start=1):
                if not isinstance(raw, dict):
                    continue
                text = str(raw.get("message_text") or "").strip()
                if text:
                    items.append(
                        {
                            "item_id": f"tool_calls[{call_index}].arguments.drafts[{item_index}].message_text",
                            "source": "create_outbound_message_drafts",
                            "recipient_id": str(raw.get("recipient_id") or ""),
                            "recipient_name": str(raw.get("recipient_name") or raw.get("recipient_id") or ""),
                            "channel": str(raw.get("channel") or ""),
                            "purpose": str(raw.get("purpose") or ""),
                            "text": text,
                        }
                    )
    return items


def _covers_review_items(item_reviews: list[Any], review_items: list[dict[str, Any]]) -> bool:
    """要求审查结果按原始编号逐项覆盖，防止一个收件人的结论被用于另一条文稿。"""
    expected_ids = {
        item["item_id"] for item in review_items
        if isinstance(item, dict) and isinstance(item.get("item_id"), str) and item["item_id"]
    }
    actual_ids = {
        item["item_id"] for item in item_reviews
        if isinstance(item, dict) and isinstance(item.get("item_id"), str)
    }
    return len(expected_ids) == len(review_items) == len(item_reviews) and actual_ids == expected_ids


def normalize_item_reviews(
    review: dict[str, Any], review_items: list[dict[str, Any]], *,
    attribution_context: dict[str, Any] | None = None,
    follow_up_evidence: list[dict[str, Any]] | None = None,
    decline_without_seat_release: bool = False,
) -> list[dict[str, Any]]:
    """只保留与待审文稿一一对应的审查条目，再核验各条目的依据。"""

    raw_reviews = review.get("item_reviews")
    if not isinstance(raw_reviews, list) or not _covers_review_items(raw_reviews, review_items):
        return []

    by_item_id = {item["item_id"]: item for item in raw_reviews}
    normalized = []
    for item in review_items:
        item_id = item["item_id"]
        raw = by_item_id[item_id]
        suggested = raw.get("suggested_safe_text")
        if not isinstance(suggested, str):
            return []
        approved = raw.get("approved") is True
        violations = raw.get("violations")
        violations = list(violations) if isinstance(violations, list) else []
        quote = raw.get("opening_progress_quote")
        missing_opening_progress = item.get("opening_clarification") and approved and not (
            isinstance(quote, str) and quote.strip() and quote in (item.get("text") or "")
        )
        if missing_opening_progress:
            violations.append("semantic_fact_loss")
        normalized_item = normalize_review_item_contract(
            item_id=item_id,
            approved=approved and not missing_opening_progress,
            suggested_safe_text=suggested,
            reasoning_summary=("本轮要先确认可开场的钟点。原回复没有经复核的具体时间问题。"
                               if missing_opening_progress else str(raw.get("reasoning_summary") or "")),
            violations=violations,
            action_evidence=(
                dict(item.get("action_evidence") or {})
                if isinstance(item.get("action_evidence"), dict)
                else None
            ),
            external_action_attributions=raw.get("external_action_attributions"),
            recipient_id=str(item.get("recipient_id") or ""),
            attribution_context=attribution_context,
            follow_up_evidence=follow_up_evidence,
            follow_up_commitments=raw.get("follow_up_commitments"),
            seat_claim_evidence=item.get("seat_claim_evidence"),
            candidate_invitation=item.get("source") == "create_invite_drafts",
            invite_agreed_duration_hours=item.get("invite_agreed_duration_hours"),
            decline_without_seat_release=decline_without_seat_release,
        )
        # 只绑定原样放行的正文。讨论一桌与明确提议入席是不同证据，不能当成同一种报名提议。
        offer = item.get("game_offer_candidate")
        if (isinstance(offer, dict) and offer.get("game_id")
                and normalized_item["approved"] and suggested == item.get("text")):
            offer_id = raw.get("reviewed_game_offer_id")
            reference_id = raw.get("reviewed_game_reference_id")
            if offer_id == offer["game_id"] and reference_id is None:
                normalized_item["reviewed_game_offer_id"] = offer_id
            elif reference_id == offer["game_id"] and offer_id is None:
                normalized_item["reviewed_game_reference_id"] = reference_id
        # 成局任务只接受原样放行正文中的同桌明确结论。批准普通报名回执并不证明通知已覆盖。
        full_table_quote = raw.get("full_table_notice_quote")
        if (item.get("full_table_notice_game_id")
                and normalized_item["approved"] and suggested == item.get("text")
                and isinstance(full_table_quote, str) and full_table_quote.strip()
                and full_table_quote in item["text"]):
            normalized_item["full_table_notice_quote"] = full_table_quote
        normalized.append(normalized_item)
    return normalized


def normalize_review_item_contract(
    *,
    item_id: str,
    approved: bool,
    suggested_safe_text: str,
    reasoning_summary: str,
    violations: list[str],
    action_evidence: dict[str, Any] | None = None,
    external_action_attributions: Any = None,
    recipient_id: str = "",
    attribution_context: dict[str, Any] | None = None,
    follow_up_evidence: list[dict[str, Any]] | None = None,
    follow_up_commitments: Any = None,
    seat_claim_evidence: list[dict[str, Any]] | None = None,
    candidate_invitation: bool = False,
    invite_agreed_duration_hours: float | None = None,
    decline_without_seat_release: bool = False,
) -> dict[str, Any]:
    """规范化审查item结构化合同，消除等价输入之间的表示差异。

"""

    contract_violations = customer_visible_text_contract_violations(suggested_safe_text)
    contract_violations.extend(customer_visible_seat_claim_violations(suggested_safe_text, seat_claim_evidence or []))
    if candidate_invitation:
        contract_violations.extend(customer_visible_candidate_invite_violations(suggested_safe_text))
        if not invite_includes_agreed_duration(suggested_safe_text, invite_agreed_duration_hours):
            contract_violations.append(INVITE_AGREED_DURATION_REQUIRED)
    if decline_without_seat_release and invite_decline_claims_seat_release(suggested_safe_text):
        contract_violations.append(INVITE_DECLINE_NOT_WITHDRAWAL)
    attributed_spans, attribution_violations = verified_action_attribution_spans(
        suggested_safe_text, external_action_attributions, recipient_id=recipient_id,
        attribution_context=attribution_context,
    )
    action_claim_violations = customer_visible_action_claim_violations(
        suggested_safe_text,
        action_evidence,
        attributed_claim_spans=attributed_spans,
    )
    normalized_violations = list(violations)
    normalized_violations.extend(
        f"customer_visible_contract:{violation}" for violation in contract_violations
    )
    normalized_violations.extend(
        f"customer_visible_contract:{violation}" for violation in action_claim_violations
    )
    normalized_violations.extend(
        f"customer_visible_contract:{violation}" for violation in attribution_violations
    )
    # 仅对拟放行文本执行绑定。已经拒绝的建议仍须由主 Agent 重写后重新审查。
    follow_up_violations = _follow_up_commitment_violations(
        suggested_safe_text, follow_up_commitments, follow_up_evidence,
    ) if approved and follow_up_evidence is not None else []
    normalized_violations.extend(follow_up_violations)
    return {
        "item_id": item_id,
        "approved": bool(approved) and not normalized_violations,
        "suggested_safe_text": suggested_safe_text,
        "reasoning_summary": reasoning_summary,
        "violations": normalized_violations,
        # 保留精确引用供末端再次核验，绝不持久化可被模型伪造的“已验证”标志。
        "external_action_attributions": deepcopy(external_action_attributions or []),
        **({"follow_up_commitments": deepcopy(follow_up_commitments)} if follow_up_evidence is not None else {}),
    }


def item_reviews_approved(
    item_reviews: list[dict[str, Any]], review_items: list[dict[str, Any]], *,
    attribution_context: dict[str, Any] | None = None,
    follow_up_evidence: list[dict[str, Any]] | None = None,
) -> bool:
    """要求每个项目都有一对一、未更改、无违规的批准。"""

    if not _covers_review_items(item_reviews, review_items):
        return False

    original_by_id = {
        str(item.get("item_id") or ""): str(item.get("text") or "") for item in review_items
    }
    evidence_by_id = {
        str(item.get("item_id") or ""): (
            dict(item.get("action_evidence") or {})
            if isinstance(item.get("action_evidence"), dict)
            else None
        )
        for item in review_items
    }
    recipients_by_id = {str(item.get("item_id") or ""): str(item.get("recipient_id") or "")
                        for item in review_items}
    seat_facts_by_id = {str(item.get("item_id") or ""): item.get("seat_claim_evidence") or [] for item in review_items}
    invitation_ids = {str(item.get("item_id") or "") for item in review_items if item.get("source") == "create_invite_drafts"}
    for item in item_reviews:
        item_id = str(item.get("item_id") or "")
        suggested = item.get("suggested_safe_text")
        if item_id not in original_by_id or item.get("approved") is not True or item.get("violations"):
            return False
        if not isinstance(suggested, str) or suggested != original_by_id[item_id]:
            return False
        if (customer_visible_text_contract_violations(suggested)
                or customer_visible_seat_claim_violations(suggested, seat_facts_by_id.get(item_id, []))
                or item_id in invitation_ids and customer_visible_candidate_invite_violations(suggested)):
            return False
        attributed_spans, attribution_violations = verified_action_attribution_spans(
            suggested, item.get("external_action_attributions"),
            recipient_id=recipients_by_id.get(item_id, ""), attribution_context=attribution_context,
        )
        if attribution_violations or customer_visible_action_claim_violations(
            suggested, evidence_by_id.get(item_id), attributed_claim_spans=attributed_spans,
        ):
            return False
        if follow_up_evidence is not None and _follow_up_commitment_violations(
            suggested, item.get("follow_up_commitments"), follow_up_evidence,
        ):
            return False
    return True


def _current_follow_up_summaries(context_payload: dict[str, Any], message: UserMessage) -> list[dict[str, Any]]:
    """仅投影当前客户、会话和业务目标仍有效的复查证据，不复制任务私有载荷。

    旧目标的任务不能替新承诺作证；无明确目标标识时不猜测归属。这里只校验结构和
    身份边界，承诺是否与记录的目标一致仍交给模型审查，不解析客户自然语言。
    """
    window = context_payload.get("task_context_window")
    context_id = window.get("task_context_id") if isinstance(window, dict) else None
    tasks = context_payload.get("active_follow_ups")
    if not isinstance(context_id, str) or not context_id or not isinstance(tasks, list):
        return []
    summaries: list[dict[str, Any]] = []
    for task in tasks:
        if not isinstance(task, dict):
            continue
        detail = task.get("payload")
        if (not isinstance(task.get("task_id"), str) or not task["task_id"]
                or task.get("task_type") != "conversation_follow_up"
                or task.get("conversation_id") != message.conversation_id
                or task.get("subject_id") != message.sender_id
                or task.get("status") not in {"pending", "processing"}
                or not isinstance(detail, dict) or detail.get("task_context_id") != context_id):
            continue
        try:
            expires_at = datetime.fromisoformat(detail["expires_at"])
            if expires_at.tzinfo is None or expires_at <= now():
                continue
        except (KeyError, TypeError, ValueError):
            continue
        summary = {key: task[key] for key in (
            "task_id", "task_type", "status", "due_at", "aggregate_type", "aggregate_id",
        ) if isinstance(task.get(key), str)}
        summary.update({key: detail[key] for key in (
            "task_context_id", "goal", "waiting_for", "expires_at",
        ) if isinstance(detail.get(key), str)})
        summaries.append(summary)
    return summaries


_FOLLOW_UP_KINDS = {"finite_recheck", "match_notification", "full_table_notice"}


def _active_commitment_evidence(
    context_payload: dict[str, Any], message: UserMessage, follow_ups: list[dict[str, Any]],
    turn_tool_evidence: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """投影本会话已有的持久责任和明确启用的成局触发，排队与送达仍独立核对。"""
    evidence = [{
        "ref": f"follow_up:{task['task_id']}", "kind": "finite_recheck",
        **{key: task[key] for key in ("due_at", "expires_at", "goal", "waiting_for") if key in task},
    } for task in follow_ups if _ordered_follow_up_window(task)]
    # 本轮 create_game 落库了未到开招窗口的持久定时招募任务（scheduled_recruitment）时，
    # 投影其权威定时证据供审查核对「到时帮你凑」类后续承接，避免把真实持久任务误拒为无依据承诺。
    seen_scheduled_refs: set[str] = set()
    for tool in turn_tool_evidence:
        if (not isinstance(tool, dict) or tool.get("name") != "create_game" or tool.get("called") is not True
                or tool.get("allowed") is not True or tool.get("error")):
            continue
        receipt = tool.get("result") or {}
        game = receipt.get("game")
        policy = receipt.get("recruitment_policy")
        if (not isinstance(game, dict) or not isinstance(game.get("game_id"), str)
                or not isinstance(policy, dict) or policy.get("status") != "scheduled"):
            continue
        scheduled_task = policy.get("scheduled_task")
        due_at = (scheduled_task.get("due_at") if isinstance(scheduled_task, dict) else None) or policy.get("opens_at")
        if (not isinstance(scheduled_task, dict) or scheduled_task.get("status") not in {"pending", "processing"}
                or not isinstance(due_at, str) or not due_at):
            continue
        ref = f"game:{game['game_id']}:scheduled_recruitment"
        if ref in seen_scheduled_refs:
            continue
        seen_scheduled_refs.add(ref)
        evidence.append({
            "ref": ref,
            "kind": "finite_recheck",
            "game_id": game["game_id"],
            "due_at": due_at,
            "goal": "本桌已登记且持久安排了定时开招任务，届时系统会按原委托继续凑人（不可对客泄露内部具体提前开招时刻）。",
        })
    stamp = now()
    if ordinary_private_message(message):
        # 建局回执和发送前按同一私聊复核的原桌都能证明条件路径，均不代表已发或已排队。
        notices = {}
        for tool in turn_tool_evidence:
            if (not isinstance(tool, dict) or tool.get("name") != "create_game" or tool.get("called") is not True
                    or tool.get("allowed") is not True or tool.get("error")):
                continue
            receipt = tool.get("result") or {}
            notice, game = receipt.get("full_table_notice"), receipt.get("game")
            if isinstance(game, dict) and isinstance(game.get("game_id"), str):
                notices[game["game_id"]] = notice
        live = context_payload.get("existing_own_full_table_notice")
        if isinstance(live, dict) and isinstance(live.get("game_id"), str):
            notices[live["game_id"]] = live
        for game_id, notice in notices.items():
            if (not isinstance(notice, dict) or notice.get("status") != "not_triggered"
                    or notice.get("same_conversation_private_route_verified") is not True):
                continue
            evidence.append({
                "ref": f"full_table_notice:{game_id}", "kind": "full_table_notice",
                "game_id": game_id, "status": "awaiting_full_table",
                "condition": "当前登记的这一桌满员，且满员时仍满足对本人的私聊权限和有效期",
                "goal": "仅供核对店家正文声称的成局提醒是否有渠道路径。顾客是否请求通知须由他的实际来话证明。",
            })
    for request in context_payload.get("current_late_arrival_requests") or []:
        if request.get("status") not in {"queued", "pending"}:
            continue
        evidence.append({
            "ref": f"late_arrival:{request['game_id']}", "kind": "finite_recheck", "expires_at": request["arrival_at"],
            "planned_start_at": request["planned_start_at"], "goal": "在到店时间前收到这桌明确决定后回告本人",
        })
    for request in context_payload.get("current_table_condition_requests") or []:
        if (isinstance(request, dict) and request.get("status") == "pending"
                and isinstance(request.get("proposal_id"), str) and isinstance(request.get("game_id"), str)
                and _ordered_follow_up_window(request) and datetime.fromisoformat(request["expires_at"]) > stamp):
            evidence.append({
                "ref": request["proposal_id"], "kind": "finite_recheck", "game_id": request["game_id"],
                "due_at": request["due_at"], "expires_at": request["expires_at"],
                "goal": "只向本会话申请人回告原桌对当前这一版条件的协商结论",
            })
    for reminder in context_payload.get("current_table_eta_reminders") or []:
        if (not isinstance(reminder, dict) or reminder.get("status") not in {"pending", "processing"}
                or not isinstance(reminder.get("game_id"), str) or not _ordered_follow_up_window(reminder)
                or datetime.fromisoformat(reminder["expires_at"]) <= stamp
                or reminder.get("condition") not in {"not_ready", "no_seat", "not_ready_or_no_seat"}):
            continue
        evidence.append({
            "ref": f"table_eta_reminder:{reminder['game_id']}", "kind": "finite_recheck",
            "due_at": reminder["due_at"], "expires_at": reminder["expires_at"],
            "condition": reminder["condition"], "goal": "到店时刻复查原桌，只在登记的异常条件命中时通知本人",
        })
    for inquiry in context_payload.get("current_table_smoke_inquiries") or []:
        if (isinstance(inquiry, dict) and isinstance(inquiry.get("game_id"), str)
                and _ordered_follow_up_window(inquiry) and datetime.fromisoformat(inquiry["expires_at"]) > stamp):
            evidence.append({
                "ref": f"table_smoke_inquiry:{inquiry['game_id']}", "kind": "finite_recheck",
                "due_at": inquiry["due_at"], "expires_at": inquiry["expires_at"],
                "goal": "核实原桌烟况，有明确答复或到期后如实回告本人",
            })
    for record in context_payload.get("active_waiting_demands") or []:
        if (not isinstance(record, dict) or record.get("sender_id") != message.sender_id
                or record.get("conversation_id") != message.conversation_id or record.get("status") != "active"
                or not isinstance(record.get("demand_id"), str) or not record["demand_id"]
                or not isinstance(record.get("demand"), dict)):
            continue
        try:
            expires = datetime.fromisoformat(record["expires_at"])
            if expires.tzinfo is None or expires <= stamp:
                continue
        except (KeyError, TypeError, ValueError):
            continue
        terms = record["demand"]
        evidence.append({
            "ref": f"waiting:{record['demand_id']}", "kind": "match_notification", "expires_at": expires.isoformat(),
            "terms": {key: terms[key] for key in (
                "game_type", "game_variant", "stake", "stake_range", "cap_score", "smoke_preference",
                "time_preference", "start_time_range", "match_remaining_seats",
            ) if terms.get(key) is not None},
        })
    return evidence


def _ordered_follow_up_window(task: dict[str, Any]) -> bool:
    """有期限的复查必须具备可解析的实际执行时刻及有效截止。"""
    try:
        due_at = datetime.fromisoformat(task["due_at"])
        expires_at = datetime.fromisoformat(task["expires_at"])
        return due_at.tzinfo is not None and expires_at.tzinfo is not None and due_at <= expires_at
    except (KeyError, TypeError, ValueError):
        return False


def _follow_up_commitment_violations(text: str, claims: Any, evidence: list[dict[str, Any]]) -> list[str]:
    """核验模型识别出的承诺原文和安排引用，禁止用自报标签替代可执行证据。"""
    invalid = "unverified_follow_up_commitment_assessment"
    unsupported = "unsupported_follow_up_commitment"
    if not isinstance(claims, list):
        return [invalid]
    kinds = {row["ref"]: row["kind"] for row in evidence}
    quotes: set[str] = set()
    violations: set[str] = set()
    for claim in claims:
        if (not isinstance(claim, dict) or set(claim) != {"quote", "kind", "arrangement_ref"}
                or not isinstance(claim["quote"], str) or not claim["quote"].strip()
                or claim["quote"] not in text or claim["quote"] in quotes
                or not isinstance(claim["kind"], str) or claim["kind"] not in _FOLLOW_UP_KINDS
                or (claim["arrangement_ref"] is not None and not isinstance(claim["arrangement_ref"], str))):
            violations.add(invalid)
            continue
        quotes.add(claim["quote"])
        if kinds.get(claim["arrangement_ref"]) != claim["kind"]:
            violations.add(unsupported)
    return sorted(violations)


def _request_scope_proposal(action: AgentAction, context_payload: dict[str, Any], message: UserMessage) -> dict[str, Any] | None:
    """只投影可与本人来源核对的范围解释；模型计划不构成授权或撤销委托的事实。"""
    scope = action.objective_state.get('request_scope')
    if not isinstance(scope, dict) or scope.get('kind') not in {'query_only', 'delegated_matching', 'specific_game_choice', 'not_applicable'}:
        return None
    known_sources = {message.message_id} if message.message_id else set()
    topic = context_payload.get('group_topic_context') or {}
    for row in topic.get('own_condition_sources', []) if isinstance(topic, dict) else []:
        if isinstance(row, dict) and isinstance(row.get('source_message_id'), str):
            known_sources.add(row['source_message_id'])
    for row in context_payload.get('recent_conversation') or []:
        if isinstance(row, dict) and row.get('role') == 'user' and row.get('sender_id') == message.sender_id:
            source = (row.get('metadata') or {}).get('source_message_id')
            if isinstance(source, str):
                known_sources.add(source)
    sources, limits = scope.get('source_message_ids'), scope.get('explicit_limits')
    return {'authority':'model_proposal_only', 'kind':scope['kind'],
        'source_message_ids':[value for value in sources if isinstance(value, str) and value in known_sources][:6] if isinstance(sources, list) else [],
        'explicit_limits':[value for value in limits if isinstance(value, str) and len(value) <= 160][:6] if isinstance(limits, list) else []}


def _current_topic_summary(context_payload: dict[str, Any]) -> dict[str, Any] | None:
    """压缩上游已核验的本人话题来源；群原文和任意自由字段不能进入审查上下文。

    本函数不重新判意图或赋予授权。结构条件只供审查核对，实际原话、任务状态及
    工具证据仍优先；调用方仅可在给本人审查回复时使用此投影。
    """
    topic = context_payload.get('group_topic_context')
    if not isinstance(topic, dict) or topic.get('intent') not in TOPIC_INTENTS:
        return None
    result = {'intent': topic['intent'], 'own_condition_sources': [], 'related_game_ids': []}
    for key in ('topic_id', 'goal_relation'):
        value = topic.get(key)
        if isinstance(value, str) and len(value) <= 200:
            result[key] = value
    game_ids = topic.get('related_game_ids')
    result['related_game_ids'] = [value for value in game_ids if isinstance(value, str) and len(value) <= 200][:20] if isinstance(game_ids, list) else []
    sources = topic.get('own_condition_sources')
    for source in sources[-6:] if isinstance(sources, list) else []:
        if (not isinstance(source, dict) or not isinstance(source.get('source_message_id'), str)
                or not 1 <= len(source['source_message_id']) <= 200):
            continue
        values = source.get('constraints')
        if not isinstance(values, dict):
            continue
        try:
            constraints = validate_public_topic_summary({key: values[key] for key in PUBLIC_TOPIC_FIELDS if key in values})
        except (TypeError, ValueError):
            continue
        if type(values.get('party_size')) is int and 1 <= values['party_size'] <= 4:
            constraints['party_size'] = values['party_size']
        for key in ('planned_start_at', 'latest_arrival_at', 'latest_wait_at', 'end_at'):
            value = values.get(key)
            try:
                if isinstance(value, str) and datetime.fromisoformat(value).tzinfo is not None:
                    constraints[key] = value
            except ValueError:
                continue
        projected = {'source_message_id': source['source_message_id'], 'constraints': constraints}
        try:
            if isinstance(source.get('sent_at'), str) and datetime.fromisoformat(source['sent_at']).tzinfo is not None:
                projected['sent_at'] = source['sent_at']
        except ValueError:
            pass
        result['own_condition_sources'].append(projected)
    return result


def _current_participation_deadline_summaries(context_payload: dict[str, Any], message: UserMessage) -> list[dict[str, Any]]:
    """仅有效的本人同目标截止任务证明到点退出责任，记忆和招募任务不作替代。

    截止时只在未成局时退出本人，因此必须保留条件和动作范围；不复制其他客户的
    截止信息、自由备注或整份调度载荷，也不把已失效任务作为未来执行保证。
    """
    window = context_payload.get('task_context_window')
    context_id = window.get('task_context_id') if isinstance(window, dict) else None
    tasks = context_payload.get('active_participation_deadlines')
    if not isinstance(context_id, str) or not context_id or not isinstance(tasks, list):
        return []
    summaries = []
    for task in tasks:
        if not isinstance(task, dict):
            continue
        detail = task.get('payload')
        if (not isinstance(task.get('task_id'), str) or not task['task_id']
                or task.get('task_type') != 'participation_deadline'
                or task.get('aggregate_type') != 'game_participant'
                or task.get('conversation_id') != message.conversation_id
                or task.get('subject_id') != message.sender_id
                or task.get('status') not in {'pending', 'processing'}
                or not isinstance(detail, dict) or detail.get('customer_id') != message.sender_id
                or detail.get('task_context_id') != context_id
                # 业务效果可能已提交，而调度器尚未确认完成；processing 不等于仍待执行。
                or detail.get('execution_outcome')
                or detail.get('condition') != 'game_not_ready' or detail.get('effect') != 'withdraw_self'
                or not isinstance(detail.get('game_id'), str) or not detail['game_id']):
            continue
        try:
            deadline = datetime.fromisoformat(detail['deadline_at'])
            if deadline.tzinfo is None or deadline <= now() or deadline != datetime.fromisoformat(task['due_at']):
                continue
        except (KeyError, TypeError, ValueError):
            continue
        summaries.append({'task_id': task['task_id'], 'status': task['status'], 'game_id': detail['game_id'],
            'task_context_id': context_id, 'deadline_at': detail['deadline_at'],
            'condition': detail['condition'], 'effect': detail['effect']})
    return summaries


def _tool_evidence_without_response_audit(raw: Any) -> Any:
    """为独立审查复制业务事实，剔除旧文案评审和主规划纠错的技术诊断。

    上次审查及润色只涉及当时文案，不能成为当前原稿的事实或判决。实际业务工具的
    成功与拒绝仍可供审核。主模型回灌和原 trace 保留完整记录。
    """
    if isinstance(raw, dict) and raw.get("name") in (
        CUSTOMER_VISIBLE_CONTENT_REVIEW_TOOL_NAME, "customer_visible_text_generation",
    ):
        return None
    projected = deepcopy(raw)
    if not isinstance(projected, dict):
        return projected
    for key in ("response_source", "completion_diagnostics", "reference_fact_sources", "validation_error"):
        projected.pop(key, None)
    result = projected.get("result")
    if "result" in projected:
        result = projected["result"] = model_game_tool_evidence(projected.get("name"), result)
    if isinstance(result, dict):
        for key in ("response_source", "completion_diagnostics", "reference_fact_sources", "validation_error"):
            result.pop(key, None)
    return projected


def _review_business_results(rows: list[Any]) -> list[Any]:
    """换稿复审时保留实际业务结果，省掉之前的草稿与文案判决。"""
    return [result for row in rows if (result := _tool_evidence_without_response_audit(row)) is not None]


def _review_conversation_without_response_audit(turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """工具历史可能是 JSON 字符串，须按结构投影；用户原文不做关键词替换。"""
    projected = []
    for turn in turns:
        item = deepcopy(turn)
        if isinstance(item, dict) and item.get("role") == "tool":
            content = item.get("content")
            serialized = isinstance(content, str)
            if serialized:
                try:
                    content = json.loads(content)
                except json.JSONDecodeError:
                    # 无法验证的工具原文不应成为审查的事实源或内部诊断旁路。
                    content = []
            if isinstance(content, (dict, list)):
                result = (_tool_evidence_without_response_audit(content) if isinstance(content, dict)
                          else _review_business_results(content))
                if content and not result:
                    continue
                item["content"] = json.dumps(result, ensure_ascii=False) if serialized else result
        projected.append(item)
    return projected


def _reply_turn_state_semantics(status: str) -> dict[str, Any] | None:
    """只投影当前枚举的协议要求，不从话术、标点或未成局状态推断是否真正待答。"""
    answer_requirement = {"waiting_user": "required", "completed": "absent"}.get(status)
    if answer_requirement is None:
        return None
    return {"scope": "current_conversation_turn", "current_user_answer_requirement": answer_requirement,
        "business_goal_completion_implied": False, "mismatch_violation": "semantic_contradiction"}


def _review_seat_count_evidence(
    visible_games: list[dict[str, Any]], turn_tool_evidence: list[dict[str, Any]],
    current_seat_items: list[dict[str, Any]], *, require_public_reference: bool,
) -> list[dict[str, Any]]:
    """按局收集结构化席位，发前对同一桌的实时复查优先于历史工具结果。"""

    facts_by_game: dict[str, dict[str, Any]] = {}

    def record(snapshot: Any, join: Any = None) -> None:
        """仅接受席位数加总有效的局快照，同一时刻的不同局仍各自保留。"""
        if not isinstance(snapshot, dict):
            return
        game_id = snapshot.get("game_id")
        if not isinstance(game_id, str) or not game_id:
            return
        if snapshot.get("status") in ("cancelled", "finished"):
            facts_by_game.pop(game_id, None)
            return
        seats = snapshot.get("seat_summary")
        if not isinstance(seats, dict):
            return
        claimed, remaining, total = (seats.get(key) for key in ("claimed_seats", "remaining_seats", "seats_total"))
        if (any(type(count) is not int or count < 0 for count in (claimed, remaining, total)) or
                total == 0 or claimed + remaining != total):
            return
        previous = facts_by_game.get(game_id, {})
        fact = {
            "game_id": game_id,
            "planned_start_at": snapshot.get("planned_start_at", previous.get("planned_start_at")),
            "claimed_seats": claimed,
            "remaining_seats": remaining,
            "seats_total": total,
            "remaining_seats_display": f"还缺{remaining}人" if remaining else "满座",
        }
        requirement = snapshot.get("requirement")
        if isinstance(requirement, dict) and has_agreed_game_duration(requirement):
            fact["agreed_duration_hours"] = parse_number(first_present_value(requirement, "duration_hours", "duration"))
        if (isinstance(join, dict) and join.get("sender_already_joined") is False
                and join.get("would_overfill_game") is False and join.get("remaining_seats_before_join") == remaining
                and type(join.get("requested_seats")) is int and 0 < join["requested_seats"] <= remaining
                and type(join.get("remaining_seats_after_join")) is int
                and join["remaining_seats_after_join"] == remaining - join["requested_seats"]):
            fact["requested_seats"] = join["requested_seats"]
            fact["remaining_seats_after_join"] = join["remaining_seats_after_join"]
        if total == 4 and 1 <= remaining <= 3:
            fact["four_seat_shorthand"] = ("371 / 三缺一", "272 / 二缺二", "173 / 一缺三")[remaining - 1]
        facts_by_game[game_id] = fact

    for game in visible_games:
        record(game)
    for tool in turn_tool_evidence:
        if not isinstance(tool, dict) or not tool.get("called") or not tool.get("allowed") or tool.get("error"):
            continue
        result = tool.get("result")
        if not isinstance(result, dict):
            continue
        continuation = result.get("continuation")
        if isinstance(continuation, dict):
            record(continuation.get("authoritative_facts"))
        record(result.get("game"))
        if tool.get("name") == "search_current_games":
            for key in ("matches", "alternatives", "nearby_options"):
                for option in result.get(key) or []:
                    if isinstance(option, dict):
                        record(option.get("game"), option.get("join_projection"))
    for item in current_seat_items:
        for fact in item.get("seat_claim_evidence") or []:
            if not isinstance(fact, dict) or (
                require_public_reference and fact.get("reply_table_reference_verified") is not True
            ):
                continue
            total, remaining = fact.get("seats_total"), fact.get("remaining_seats")
            if type(total) is not int or type(remaining) is not int or not 0 <= remaining <= total:
                continue
            duration = item.get("table_duration_fit_evidence")
            agreed_hours = duration.get("agreed_duration_hours") if (
                isinstance(duration, dict) and duration.get("game_id") == fact.get("game_id")
            ) else None
            after_join = fact.get("remaining_seats_after_join")
            record({
                "game_id": fact.get("game_id"), "planned_start_at": fact.get("planned_start_at"),
                "status": fact.get("status"),
                "seat_summary": {"claimed_seats": total - remaining, "remaining_seats": remaining, "seats_total": total},
                "requirement": {"duration_hours": agreed_hours},
            }, {"sender_already_joined": False, "would_overfill_game": False,
                "remaining_seats_before_join": remaining, "remaining_seats_after_join": after_join,
                "requested_seats": remaining - after_join} if type(after_join) is int else None)
    return list(facts_by_game.values())


def _review_game_availability_evidence(
    turn_tool_evidence: list[dict[str, Any]], seat_count_evidence: list[dict[str, Any]],
) -> dict[str, Any]:
    """用建局写入回执标明新桌来源，查局结果和具体桌余位各保留自己的事实范围。"""

    queries, new_registrations = [], {}
    for tool in turn_tool_evidence:
        if not isinstance(tool, dict):
            continue
        name = tool.get("name")
        if name == "search_current_games":
            queries.append(tool)
        if (name != "create_game" or tool.get("called") is not True or tool.get("allowed") is not True
                or tool.get("error") or tool.get("deduplicated")):
            continue
        result = tool.get("result")
        game = result.get("game") if isinstance(result, dict) else None
        game_id = game.get("game_id") if isinstance(game, dict) else None
        if not isinstance(game_id, str) or not game_id:
            continue
        if any(isinstance(transition, dict) and transition.get("entity_type") == "game"
               and transition.get("entity_id") == game_id and transition.get("reason") == "create_game"
               and "from_status" in transition and transition["from_status"] is None
               for transition in tool.get("state_transitions") or ()):
            new_registrations[game_id] = {"game_id": game_id, "call_id": tool.get("call_id")}
    if not queries and not seat_count_evidence and not new_registrations:
        return {}
    evidence: dict[str, Any] = {
        "zero_seat_game_ids": [game["game_id"] for game in seat_count_evidence if game["remaining_seats"] == 0],
    }
    if new_registrations:
        evidence["new_registrations"] = list(new_registrations.values())
    searches_by_scope = {}
    for query in queries:
        result = query.get("result")
        outcome = _review_search_outcome(query, new_registrations.keys())
        evidence["latest_search"] = outcome
        scope = result.get("lookup_scope") if isinstance(result, dict) else None
        if scope in ("specific_table", "personal"):
            searches_by_scope[scope] = {**outcome, "call_id": query.get("call_id")}
    if searches_by_scope:
        evidence["searches_by_scope"] = searches_by_scope
    return evidence


def _review_search_outcome(query: dict[str, Any], new_game_ids: Collection[str]) -> dict[str, Any]:
    """从实查回执提取命中与临近选项，标明命中是否其实是本轮代客新登记的桌。"""
    result = query.get("result")
    matches = result.get("matches") if isinstance(result, dict) else None
    if not (query.get("called") and query.get("allowed") and not query.get("error") and isinstance(matches, list)):
        return {"status": "unknown"}
    timing_options = [
        {"game_id": option["game"].get("game_id"), "planned_start_at": option["game"].get("planned_start_at")}
        for key in ("matches", "alternatives", "nearby_options")
        for option in result.get(key) or ()
        if isinstance(option, dict) and option.get("requires_timing_confirmation") is True
        and isinstance(option.get("game"), dict)
    ]
    empty_search_evidence = _review_empty_personal_search_evidence(result) if not matches else {}
    match_sources = {}
    if new_game_ids:
        # 备选或临近局并不证明有合适的现成桌；这里仅标注实际查询的正选。
        for option in matches:
            game = option.get("game") if isinstance(option, dict) else None
            game_id = game.get("game_id") if isinstance(game, dict) else None
            if isinstance(game_id, str) and game_id:
                match_sources[game_id] = "new_registration" if game_id in new_game_ids else "independent_inventory"
    explored = result.get("exploratory_game_type")
    return {"status": "completed", "matched_count": len(matches),
            **empty_search_evidence,
            **({"matched_game_sources": match_sources} if new_game_ids else {}),
            **({"exploratory_game_type": explored} if isinstance(explored, str) and explored else {}),
            **({"table_reference_evidence": result["table_reference_evidence"]}
               if result.get("lookup_scope") == "specific_table" and result.get("table_reference_evidence") else {}),
            **({"options_requiring_timing_confirmation": timing_options} if timing_options else {})}


def _review_empty_personal_search_evidence(result: dict[str, Any]) -> dict[str, Any]:
    """分别投影个人空查询实际用过的过滤值和后端的未过滤空池证明。"""
    if (result.get("lookup_scope") != "personal" or result.get("selection_truncated")
            or any(result.get(key) not in (None, []) for key in ("alternatives", "nearby_options"))
            or result.get("match_count", 0) != 0):
        return {}
    contract = result.get("customer_reply_contract")
    if not isinstance(contract, dict):
        return {}
    scope, semantics = contract.get("evidence_scope"), contract.get("search_result_semantics")
    if (not isinstance(scope, dict) or not isinstance(semantics, dict)
            or semantics.get("backend_retrieval_policy_applied") is not True
            or any(type(semantics.get(key)) is not int or semantics[key] != 0
                   for key in ("returned_game_count", "actionable_match_count", "alternative_count"))):
        return {}
    submitted_only = scope.get("kind") == "submitted_filters_only" and semantics.get("status") == "no_actionable_match"
    certified_empty = (
        scope.get("supports_narrower_empty_claim") is True
        and scope.get("unfiltered_available_pool_empty") is True
        and scope.get("available_pool_scope") == "same_requester_and_conversation"
        and (submitted_only or (scope.get("kind") == "unfiltered_inventory"
                                and semantics.get("status") == "unfiltered_pool_empty"))
    )
    if not certified_empty and (not submitted_only or scope.get("supports_narrower_empty_claim") is not False):
        return {}
    requirement = result.get("requirement")
    applied = scope.get("applied_filter_fields")
    if (not isinstance(requirement, dict) or not isinstance(applied, list)
            or any(not isinstance(field, str) for field in applied)):
        return {}
    # 过滤协议包含座位数路径，平铺该路径只传真实座位数，不携带请求方身份。
    party = requirement.get("requesting_party")
    values = ({**requirement, "requesting_party.seat_count": party.get("seat_count")}
              if isinstance(party, dict) else requirement)
    if any(values.get(field) is None for field in applied):
        return {}
    executed_filters = {field: deepcopy(values[field]) for field in applied}
    if certified_empty:
        return {"certified_empty_pool": {"scope": scope["available_pool_scope"], "executed_filters": executed_filters}}
    return {"submitted_filters_without_results": executed_filters} if executed_filters else {}


def _blocked_seat_registration(
    turn_tool_evidence: list[dict[str, Any]], memberships: list[dict[str, Any]],
) -> dict[str, str] | None:
    """只从同轮实际工具拒绝恢复未执行的占席；已确认席位或混合执行仍用原审查。"""
    participation = [row for row in turn_tool_evidence
                     if isinstance(row, dict) and row.get("name") in {"join_game", "record_candidate_reply"}]
    if any(row.get("called") is True and row.get("allowed") is True and not row.get("error") for row in participation):
        return None
    denied_tables = set()
    for row in participation:
        result = row.get("result")
        validation = result.get("validation_error") if isinstance(result, dict) else None
        if (row.get("called") is False and row.get("allowed") is False and row.get("error")
                and isinstance(validation, dict)
                and validation.get("code") in {
                    "venue_write_not_authorized", "participation_terms_changed", "participation_stake_mismatch",
                }
                and validation.get("scope") == "participate" and isinstance(game_id := validation.get("game_id"), str)
                and game_id):
            denied_tables.add(game_id)
    if len(denied_tables) != 1:
        return None
    game_id = next(iter(denied_tables))
    if any(isinstance(row, dict) and row.get("game_id") == game_id and row.get("participation_already_recorded") is True
           for row in memberships):
        return None
    return {"game_id": game_id, "write_status": "not_executed", "authorization_status": "not_verified"}


def _review_action_execution_evidence(context_payload: dict[str, Any]) -> dict[str, Any]:
    """给本轮回复审查投影工具目录与已证实的执行前拦截，不携带参数或诊断。"""
    evidence: dict[str, Any] = {}
    catalog = context_payload.get("available_tools")
    write_modes = ("state_write", "draft_write")
    if isinstance(catalog, list) and all(
        isinstance(spec, dict) and isinstance(spec.get("name"), str) and bool(spec["name"])
        and spec.get("execution_mode") in (*write_modes, "read_only", "audit_write")
        for spec in catalog
    ):
        evidence["offered_write_tools"] = sorted({
            spec["name"] for spec in catalog if spec["execution_mode"] in write_modes
        })

    # 仅保留已知业务前置条件。错误参数、模型失败和历史拒绝不能证明当前写入不可做。
    rejection_reasons = {
        ("create_game", "create_game_authorization_required"): "本次建局授权未核验",
        ("create_game", "create_game_party_seats_unconfirmed"): "本次拟登记的人数未核验",
        ("create_game", "create_game_gameplay_required"): "本次拟定玩法缺依据",
        ("create_game", "create_game_planned_start_passed"): "本次拟定开场已过",
        ("create_game", "create_game_half_day_time_conflict"): "本次拟定开场不在已核实的时段",
        ("create_game", "verified_table_availability_conflict"): "本次拟建局条件与已核实的安排冲突",
        ("join_game", "participation_terms_changed"): "本次拟入席的桌况已变",
        ("record_candidate_reply", "participation_terms_changed"): "本次拟入席的桌况已变",
        ("join_game", "participation_stake_mismatch"): "本次拟入席的档位未获本人确认",
        ("record_candidate_reply", "participation_stake_mismatch"): "本次拟入席的档位未获本人确认",
    }
    blocked = []
    for row in context_payload.get("turn_tool_evidence") or []:
        if (not isinstance(row, dict) or row.get("called") is not False or row.get("allowed") is not False
                or not row.get("error") or row.get("deduplicated") or row.get("state_transitions")):
            continue
        result = row.get("result")
        validation = result.get("validation_error") if isinstance(result, dict) else None
        code = validation.get("code") if isinstance(validation, dict) else None
        tool = row.get("name")
        if not isinstance(code, str) or not isinstance(tool, str):
            continue
        reason = rejection_reasons.get((tool, code))
        if code == "venue_write_not_authorized":
            reason = "本次操作的授权范围未核验"
        if reason is not None:
            blocked.append({"tool": tool, "reason": reason})
    if blocked:
        evidence["blocked_before_execution"] = blocked
    return evidence


def build_reply_self_review_payload(
    *,
    message: UserMessage,
    action: AgentAction,
    review_items: list[dict[str, Any]],
    context_payload: dict[str, Any],
    review_scope: str,
) -> dict[str, Any]:
    """投影审查所需的原话、执行证据与当前需求解释，避免把旧查询当成新约束。

    主模型解释仅帮助审查理解回复目的，不替代用户原话或数据库事实；不在这里
    解析自然语言、决定查询范围或发起运营动作。
    """

    turn_tool_evidence = (
        context_payload.get("turn_tool_evidence")
        or context_payload.get("previous_tool_results")
        or []
    )
    visible_games = context_payload.get("active_game_visible_summaries") or []
    current_customer_reply = review_scope == "reply_to_user" and all(
        item.get("recipient_id") == message.sender_id for item in review_items
    )
    metadata = message.metadata if isinstance(message.metadata, dict) else {}
    group_reply_items = review_items if current_customer_reply and metadata.get("source") == "group" else []
    if match_game := waiting_match_notice_game(message):
        visible_games = [*visible_games, match_game]
    private_customer_reply = (
        current_customer_reply and bool(review_items) and not any(item.get("channel") == "group" for item in review_items)
        and metadata.get("source") != "group" and metadata.get("is_room") is not True and not metadata.get("room_id")
        and "reply_constraints" not in metadata
    )
    # 只有该私聊中实际送达的退群关心才为审查提供沟通背景。仍由独立模型判断顾客是否在接这件事。
    recent_turns = list(context_payload.get("recent_conversation") or [])[-8:]
    has_delivered_departure_follow_up = private_customer_reply and any(
        isinstance(row, dict) and row.get("role") == "assistant" and isinstance(row.get("metadata"), dict)
        and row["metadata"].get("message_type") == "table_departure_follow_up"
        and row["metadata"].get("delivery_status") == "delivered" for row in recent_turns
    )
    seat_count_evidence = _review_seat_count_evidence(
        visible_games, turn_tool_evidence, review_items if private_customer_reply else group_reply_items,
        require_public_reference=bool(group_reply_items),
    )
    game_availability_evidence = (
        _review_game_availability_evidence(turn_tool_evidence, seat_count_evidence) if current_customer_reply else {}
    )
    reviewed_searches = (game_availability_evidence.get("latest_search", {}),
                         *game_availability_evidence.get("searches_by_scope", {}).values())
    has_submitted_empty_search = any(search.get("submitted_filters_without_results") for search in reviewed_searches)
    has_certified_empty_pool = any(search.get("certified_empty_pool") for search in reviewed_searches)
    has_exploratory_gameplay = any(search.get("exploratory_game_type") for search in reviewed_searches)
    full_table_notice = private_customer_reply and is_full_table_notice_trigger(message)
    can_merge_full_table_notice = private_customer_reply and any(item.get("full_table_notice_game_id") for item in review_items)
    private_creation_receipts = [
        tool.get("result") or {} for tool in turn_tool_evidence
        if private_customer_reply and isinstance(tool, dict) and tool.get("name") == "create_game"
        and tool.get("called") is True and tool.get("allowed") is True and not tool.get("error")
    ]
    unagreed_requested_duration = any(
        (receipt.get("table_availability_evidence") or {}).get(field) is True
        for receipt in private_creation_receipts
        for field in ("approximate_play_duration_only", "personal_play_duration_only")
    )
    # 柔性离店来自本人来话；只有同一桌的库内约定能支持对全桌宣布结束时间。
    unagreed_requested_end = any(
        (receipt.get("table_availability_evidence") or {}).get("play_until_at")
        and any(
            isinstance(facts := item.get("table_duration_fit_evidence"), dict)
            and facts.get("game_id")
            and facts["game_id"] == (receipt.get("game") or {}).get("game_id")
            and "agreed_end_at" in facts and facts["agreed_end_at"] is None
            for item in review_items
        )
        for receipt in private_creation_receipts
    )
    # 招募工具可结束不代表接待结束。对本轮确实建成且仍未填烟况的桌，单独核对顾客待答项。
    newly_created_unknown_smoke = private_customer_reply and any(
        isinstance(tool, dict) and tool.get("name") == "create_game" and tool.get("called") is True
        and tool.get("allowed") is True and not tool.get("error")
        and isinstance(game := (tool.get("result") or {}).get("game"), dict) and game.get("game_id")
        and not (game.get("requirement") or {}).get("smoke_preference")
        and not any(isinstance(active, dict) and active.get("game_id") == game["game_id"]
                    and (active.get("public_requirement") or {}).get("smoke_preference") for active in visible_games)
        for tool in turn_tool_evidence
    )
    has_game_offer_candidate = private_customer_reply and any(item.get("game_offer_candidate") for item in review_items)
    blocked_registration = (_blocked_seat_registration(
        context_payload.get("turn_tool_evidence") or [], context_payload.get("sender_active_game_memberships") or [],
    ) if private_customer_reply else None)
    decline_without_seat_release = private_customer_reply and invite_decline_without_seat_release(turn_tool_evidence)
    follow_ups = _current_follow_up_summaries(context_payload, message) if current_customer_reply else []
    # 私聊历史只参加给本人的私聊审查，工具文字和群回复可能面向其他人。
    owner_conversation_context = (
        context_payload.get("owner_conversation_context")
        if current_customer_reply and review_items and not any(item.get("channel") == "group" for item in review_items)
        else None
    )
    allow_known_echo_omission = current_customer_reply
    execution_evidence = (_review_action_execution_evidence(context_payload)
                          if current_customer_reply and review_items else {})
    attribution_context = build_action_attribution_context(
        message, context_payload,
        enabled=current_customer_reply and not any(
            item.get("channel") == "group" for item in review_items
        ),
    )
    # 动作主体引用协议仅在本人私聊且原话池存在第一人称“我”时才可能生效；
    # 群聊、工具草稿与无第一人称原话场景省略重型 schema 与示例，后端仍确定性拦截伪造归属。
    has_attribution_contract = bool(
        attribution_context.get("sources")
        and any("我" in str(src.get("text") or "") for src in attribution_context["sources"])
    )
    objective_state = action.objective_state
    current_message = message.to_dict()
    for key in (FORWARDED_SOURCE, FORWARDED_ONLY, "_member_dm_identity"):
        current_message["metadata"].pop(key, None)
    # 资料只供审查当前本人的私聊答复；邀约、群聊和第三方草稿与此资料隔离。
    reviewing_private_reference = (
        review_scope in {"reply_to_user", "casual_chat_reply"} and bool(review_items)
        and all(item.get("recipient_id") == message.sender_id and item.get("channel") != "group" for item in review_items)
        and metadata.get("is_room") is False and metadata.get("source") != "group" and not metadata.get("room_id")
    )
    if reviewing_private_reference:
        projected = context_payload.get("current_message")
        if isinstance(projected, dict) and (reference := (projected.get("metadata") or {}).get(FORWARDED_SOURCE)):
            current_message["metadata"][FORWARDED_SOURCE] = reference
    payload = {
        "current_message": current_message,
        **({"member_dm_reference": context_payload["member_dm_reference"]}
           if reviewing_private_reference and context_payload.get("member_dm_reference") else {}),
        **({"current_invite_decline_without_seat_release": True} if decline_without_seat_release else {}),
        **({DELIVERED_GAME_OFFER: context_payload[DELIVERED_GAME_OFFER]}
           if private_customer_reply and context_payload.get(DELIVERED_GAME_OFFER) else {}),
        **({"current_late_arrival_requests": context_payload["current_late_arrival_requests"]}
           if private_customer_reply and context_payload.get("current_late_arrival_requests") else {}),
        **({"current_sender_invites": context_payload["current_sender_invites"]}
           if current_customer_reply and review_items
           and not any(item.get("channel") == "group" for item in review_items)
           and context_payload.get("current_sender_invites") else {}),
        # 仅在给本人的私聊回复中核对本人是否占席。空列表也保留，避免把已读取的无席位误作缺证据。
        **({"sender_active_game_memberships": [
                {key: membership[key] for key in ("game_id", "participant_status", "participation_already_recorded")}
                for membership in context_payload["sender_active_game_memberships"]
            ]}
           if private_customer_reply and "sender_active_game_memberships" in context_payload else {}),
        "game_query_strategy_contract": game_query_strategy_contract(),
        "customer_visibility_contract": context_payload.get("customer_visibility_contract") or {},
        "sender_profile": context_payload.get("sender_profile"),
        "sender_relationships": context_payload.get("sender_relationships") or [],
        "active_games": context_payload.get("active_games") or [],
        "active_follow_up_summaries": follow_ups,
        **({"follow_up_commitment_evidence": _active_commitment_evidence(context_payload, message, follow_ups, turn_tool_evidence)}
           if private_customer_reply else {}),
        "group_topic_context": _current_topic_summary(context_payload) if current_customer_reply else None,
        "active_participation_deadline_summaries": (
            _current_participation_deadline_summaries(context_payload, message) if current_customer_reply else []
        ),
        "active_game_visible_summaries": visible_games,
        **({"recent_own_closed_games": context_payload["recent_own_closed_games"],
            "historical_game_status_contract": context_payload.get("historical_game_status_contract")}
           if private_customer_reply and context_payload.get("recent_own_closed_games") else {}),
        "previous_tool_results": _review_business_results(context_payload.get("previous_tool_results") or []),
        "turn_tool_evidence": _review_business_results(turn_tool_evidence),
        "recent_conversation_tail": _review_conversation_without_response_audit(recent_turns),
        **({"owner_conversation_context": owner_conversation_context} if owner_conversation_context else {}),
        "action_boundary": {
            **({"action_execution_evidence": execution_evidence} if execution_evidence else {}),
            "objective_status": action.objective_status,
            "turn_state_semantics": _reply_turn_state_semantics(action.objective_status) if current_customer_reply else None,
            "needs_human": action.needs_human,
            "tool_call_names": [call.name for call in action.tool_calls],
            "has_reply_to_user": bool(action.reply_to_user.strip()),
            "goal": action.goal,
            "request_scope": _request_scope_proposal(action, context_payload, message) if current_customer_reply else None,
            "reply_scope": action.objective_state.get("reply_scope") or {},
            "known_facts": objective_state.get("known_facts") if isinstance(objective_state.get("known_facts"), dict) else {},
            "missing_facts": objective_state.get("missing_facts") if isinstance(objective_state.get("missing_facts"), list) else [],
            "fact_assertions": objective_state.get("fact_assertions") if isinstance(objective_state.get("fact_assertions"), list) else [],
            "customer_visible_item_count": len(review_items),
        },
        "customer_service_review_contract": {
            "offer_is_not_execution": True,
            "proposal_scope_is_whole_utterance": True,
            "separate_assertions_need_independent_evidence": True,
            "commitment_evidence_requires_accepted_responsibility": True,
            "customer_acceptance_condition_differs_from_event_trigger": True,
            "communication_act_review_order": [
                "先保留整句疑问、条件、否定及并列从句的作用域",
                "再区分未承接的服务提议、已承接责任、声称已执行",
                "最后仅按实际承接或声称的内容核验安排与执行证据",
            ],
            "proposed_next_steps_are_not_authoritative": True,
            "existing_delegation_must_not_be_reset_to_proposal": True,
            "missing_execution_requires_replan_not_textual_acknowledgement": True,
            "waiting_memory_is_not_executable_deadline": True,
            "recruitment_window_is_not_participation_deadline": True,
            "latest_user_constraints_override_query_filters": True,
            "allow_known_condition_omission_without_game_option": allow_known_echo_omission,
            "read_only_lookup_is_not_durable_follow_up": True,
            "open_game_is_not_durable_follow_up": True,
            "short_acknowledgement_is_not_future_notification": True,
            "commitment_requires_matching_mechanism_scope": True,
            "conversation_follow_up_capability": (
                "有效同目标复查任务可在期限内重新判断，并按实际进展准备给同一客户的反馈草稿；"
                "无必要进展可静默。这支持任务范围内有进展再反馈，不证明已发送、保证有结果或无限跟进。"
            ),
            "current_clock_is_not_availability_evidence": True,
            "model_missing_facts_are_not_authority": True,
            "known_constraints_require_source_recheck": True,
            "profile_does_not_override_inventory_scope": True,
            "reply_scope_requires_actual_request_support": True,
        },
        "review_scope": review_scope,
        "review_items": review_items,
        "external_action_attribution_context": attribution_context,
        **({"external_action_attribution_contract": action_attribution_contract()}
           if has_attribution_contract else {}),
        "review_goal": (
            "一次性审查 review_items 中的客户可见文本是否泄露系统信息、后台流程、其他用户信息、"
            "未发生动作、结论超出证据范围，或与权威工具结果/客户可见局摘要、当前沟通意图及状态发生矛盾；"
            "主 Agent 已直接生成最终回复，不做业务规划，不决定工具调用，不另作话术润色。"
        ),
        "semantic_fidelity_contract": {
            # 私聊保留空投影，明确这次没有可用的结构化席位依据，不能据此推断全店局况。
            **({"seat_count_evidence": seat_count_evidence} if private_customer_reply or seat_count_evidence else {}),
            **({"seat_registration_evidence": blocked_registration} if blocked_registration else {}),
            **({
                "game_availability_evidence": game_availability_evidence,
                "availability_claim_interpretation": (
                    "先按整段对话分清客户问有无任何合适空位，还是问某张已经点名的桌。"
                    "客户用‘那桌’、编号或时段及档位指具体桌，答复承接其指称并肯定式说这桌‘已经没位了’时，"
                    "正文是在说这张桌确实存在且现无空席。不得把这项桌况换读成查询范围内没找到。"
                    "例如问‘八点半那个还有位吗’，回答‘八点半那个现在没位了’，是具体桌席位声明；"
                    "回答‘八点半没查到符合的桌’才只是查询未返回。"
                    "只有同一张桌的结构化零席事实支持前一句；即使支持更窄查询范围为空，也不支持具体桌已满。"
                    "泛问这会儿有没有位置时，可自然说暂时没找到适合上的位置，无须盘点全店或列举查询条件。"
                ),
            } if game_availability_evidence else {}),
            "allow_known_user_echo_omission": allow_known_echo_omission,
            # 事实权威性与本次应答范围分开；完整摘要不能把单项问题升级为重新推销整桌。
            "response_scope_before_anchor_preservation": True,
            "visible_facts_are_not_mandatory_response_facts": True,
            "progress_queries_require_all_decision_anchors": True,
            "narrow_reply_must_not_add_unrequested_status_or_confirmation": True,
            "response_scope_source": (
                "先核对真实 current_message 与相关用户上下文，再确定本次需要回答或合法提案的信息；"
                "action_boundary.goal/reply_scope、source_text 和审查建议本身不能扩大用户请求。"
            ),
            "source_order": [
                *(("当前可信满桌通知的 game 是本次通知唯一的局况基准；此前尚未触发的建局回执只说明历史。",)
                  if full_table_notice else ()),
                "成功的 turn_tool_evidence 证明本轮实际做过的对应动作及当时查到的事实；当前桌况应使用同一桌发前核实的最新投影",
                "previous_tool_results 只表示最近一步反馈，用于定位最新错误或续办要求",
                "active_game_visible_summaries 是可对当前客户披露的局况事实来源",
                *(("recent_own_closed_games 只能佐证本人现在仍追问的旧桌。"
                   "若用户已转到新目标，只把旧桌当背景，核对答复有没有加说旧局结果；真实但不在请求范围也要删。",)
                  if private_customer_reply and context_payload.get("recent_own_closed_games") else ()),
                "该局的 seat_summary.claimed_seats 和 remaining_seats 优先于旧公开摘要中的人数、缺口和短码。与实时座位一致的回复不能因旧摘要不同而被拒绝",
                "review_items[].source_text 是话术改写前的语义基线",
                "review_items[].text 是待发送文本，不得反向覆盖上述事实",
                "当前需求以用户最新有效表达及同一任务上下文为准；工具参数只证明当时查了什么，不冻结客户后续放宽的条件；action_boundary 的模型解释须与原话核对",
            ],
            "rules": [
                *(("用 game_availability_evidence 分开核对有没有合适的现成桌，以及本轮是否受托新登记了待组桌。"
                   "new_registrations 是已经登记的新桌，只支持如实说新组、已记下或在按真实进度找人。"
                   "即使后续查局命中这张新桌，也不能拿它回答先前有没有现成桌。matched_game_sources 中的 independent_inventory 是与本轮新建无关的独立命中。"
                   "有无询问后的肯定答复若让人理解为已有合适的现成桌，须有独立的同范围证据；只查空后为本人新建时，"
                   "这类肯定答复以 unsupported_conclusion 拒绝，改为简短交代没查到现成桌和实际招募进度。"
                   "明确表示可以另组或已经替本人另登记，且没有暗示原先有现成桌时，可按实际进展通过。",)
                  if game_availability_evidence.get("new_registrations") else ()),
                *(("本轮本人委托的桌已经登记，但他表达的可打时长仍是个人意向。正文简单说清这桌打多久还没约定。"
                   "漏掉时用 semantic_fact_loss，改写须补上。",)
                  if unagreed_requested_duration else ()),
                *(("本轮登记的同一桌没有约定几点散。play_until_at 是这个客人说的可打时间。"
                   "把这个钟点说成全桌安排属于 unsupported_conclusion。"
                   "可以简短接住他能打到几点，同时说明这桌散场还没定。",)
                  if unagreed_requested_end else ()),
                *(("这是正在发的成局回告。告诉顾客本桌已经人齐，就回应了此前的人齐后通知请求。"
                   "原稿和安全改写都应按当前事件核对，不要求另交代未来通知状态。"
                   "若计划钟点为空但 game.public_requirement.start_time_kind 表明人齐开，属于已有开场方式；"
                   "可转告原来约定的人齐开，不能改成尚待协商的开场方式或声称实际已经开场。"
                   "开场时间定下、开打或其他后续事件发生后再通知，是独立的未来责任。"
                   "当前满桌触发不属于它的支持安排；先前请叫一声也只表示顾客的请求。"
                   "将这种未来责任的连续原文填入 follow_up_commitments 的 quote，并核对是否有独立覆盖它的"
                   " follow_up_commitment_evidence。无覆盖证据时 arrangement_ref 填 null，"
                   "以 unsupported_follow_up_commitment 拒绝原稿，给的安全改写也只保留真实局况；"
                   "修其他问题时也不要新增这种承诺。",)
                  if full_table_notice else ()),
                "待审文本不得反转存在/不存在、成功/失败、已确认/未确认、已发送/未发送等事实极性",
                *(("seat_registration_evidence 记载本轮对这桌占席的实际拒绝，仅说明这次没有登记，"
                   "不证明顾客未提出请求，也不判定『先记上』与旁边的等候条件是否独立。"
                   "顾客意愿及能否等仍按完整原话核对。明确说明这次未确认席位已经回应占席请求，"
                   "可补充真实局况或只澄清是否即使无法等也要报名，不因未完成该受阻写入判 semantic_fact_loss 或 delegation_not_advanced。"
                "若原话已明确分别提出报名和等待，不重问已清楚的报名。不得让任何改写说已记上、已留位或已答应等待。"
                "如果顾客把入局与到店、离店或时长条件绑定，桌况仍未知，正文应明确条件待定、还未留位。"
                "含糊地表示已经替本人照应或兜着也可能传达已接手的席位或跟进责任，需要核对实际凭据。",)
                  if blocked_registration else ()),
                *(("game_availability_evidence.searches_by_scope.specific_table.table_reference_evidence 显示查桌用的缺位线索与候选余位冲突。"
                   "没有已核实的同桌引用或其他充分线索时，当前回信不能直接把冲突候选认成顾客所指。"
                   "即使候选玩法和档位全部属实，也要就所指作条件式说明或追问，同时答复已经查明的其他问题；无条件认桌以 semantic_contradiction 拒绝。",)
                  if game_availability_evidence.get("searches_by_scope", {}).get("specific_table", {}).get("table_reference_evidence") else ()),
                "结论强度不能超过证据：局池查询只证明已提交条件下的登记局况；空条件查询且客户需求未知时，不支持有无适合该客户的局，也不支持候选人有无的断言。主 Agent 原稿也可能过度推断，不能因改写忠于原稿就放行",
                *(("exploratory_game_type 是实际查过的备选玩法，仍缺本人依据。发现的桌可以按真实条件征询是否考虑。"
                   "备选不得表述成顾客已确认的玩法。该备选查空且无本轮适用的广查或未过滤空池证据时，不能说顾客所问范围没有现成桌。"
                   "指出现有证据的范围，允许主模型按更宽条件再查，或者只问想打哪种玩法。"
                   "把备选说成既有需求或把备选查空说成整体无桌时，以 unsupported_conclusion 拒绝。",)
                  if has_exploratory_gameplay else ()),
                "找局策略遵守 game_query_strategy_contract，结合原话、上下文和真实工具证据判断是否合理，不以固定追问或唯一语义路径拒绝；未知个人适配仍不得伪造。越过证据范围使用 unsupported_conclusion，approved=false，并提供不新增事实的安全文本",
                "empty_personal_matching_default 是主 Agent 的服务规划策略。审查空结果正文时核对真实查询范围和事实。仅未附加服务提议不构成 semantic_fact_loss。用户明确要求的答复、待决事项或实际已获委托仍按各自证据和完成要求审查。",
                *(("用 action_boundary.action_execution_evidence 核对本轮执行能力。offered_write_tools 是后端给规划的写工具目录，"
                   "收录仅表示可提案，缺席表示本轮未提供该入口，不能推断客户没授权或永远办不了。目录缺失时保留未知。"
                   "blocked_before_execution 只证明对应尝试没有执行，重新核实后仍能办理或已有成功回执时按最新事实判断。"
                   "当前确无可执行的同目标路径时，允许据实说明未办理并回答其他可核实事项，必要时只问真实缺项。"
                   "不得仅因受阻写入未完成要求继续执行或撤销原委托，也不得用未执行证据支撑承诺或已办声明。",)
                  if execution_evidence else ()),
                "先按 request_scope_contract 核对本人原话、限制及同目标委托，再按 delegation_acceptance.progress_review 核验实际执行阶段，最后判断剩余提议或承诺。action_boundary.request_scope仅是有来源的模型解释，新goal、reply_scope或空查询不能撤销既有委托。有效完整委托且事实足够、本轮有可执行路径，但尚无相应持久承接及实际推进，却停在重新询问是否开始同一服务，以 delegation_not_advanced 拒绝并要求重新规划；短确认也不能掩盖缺执行。已建立同目标待组局并完成当前可执行找人步骤是真实进展，候选为空不撤销执行；工具允许本轮结束时，另征询持续复查或个人通知且整句仍待客户接受，不是重置原委托，不要求预先调度。实际承担未来责任仍须有效对应机制，不得借提议放过无条件通知、独立已发送声明、未完成的明确要求或工具续办义务。真正缺项、具体局参加确认、只找现成或明确撤销仍保留；看板未配置不能谎称已安排发布。",
                "判断是否真正缺开场，先应用 delegation_acceptance.progress_review.opening_clarification。"
                "可到店的最早点不会选定开场。在已知可用范围内直接提一个钟点请本人确认，仍是有效的开场问题。"
                "不用再泛问几点开，不能仅因同轮未建局判 delegation_not_advanced。"
                "真实独立的开场、到店可赶上或已登记等承诺仍需对应证据。",
                *(("此次没有可用的结构化席位依据。顾客沿用桌名、店家曾提议帮忙、空查询和上次改写均不能证明桌已登记。"
                   "此时允许如实说明尚未登记并问必要条件。原稿及改写若断言有一张仍缺人的桌，又没有该桌实际登记与席位证据，"
                   "以 unsupported_conclusion 拒绝。",) if private_customer_reply and not seat_count_evidence else ()),
                *(("本轮成功登记的原桌没有已知烟况。按 delegation_acceptance.progress_review.smoke_clarification 核对正文有没有问本桌能不能抽烟。"
                   "如本人原话或可靠画像已明确，或本人要求先不定、同一问题此前已送达，不要求重问。其它情况下应以 waiting_user 简短询问。"
                   "候选人检索办完、看板将发、登记确认或回应时长，都不能代替这项询问。漏问以 semantic_fact_loss 返回。",)
                  if newly_created_unknown_smoke else ()),
                *(("按 delegation_acceptance.progress_review.notice_depends_on_game_creation 核对缺项及依赖于建局的提醒。"
                   "从 action_boundary.objective_status 和原稿判断是否真的在等待缺项，独立用本人原话、可信前文和画像核实缺项。"
                   "确须先补一项才办得了、同目标还无对应牌桌时，只问该项即可，"
                   "不能因没有建局、没有安排通知或没有在回复里另提该提醒就以 delegation_not_advanced 或 semantic_contradiction 拒绝。"
                   "真实的建局、排队或回信承诺仍须对应证据。",) if private_customer_reply else ()),
                *(("当原稿介绍具体候选桌，而本人这轮给了影响选择的可打时长时，用该桌真实约定或仍未定回应。"
                   "核对每个当前缺口和加入后缺口各自的说法，加入后数字正确不能抵消同句报错的当前缺口。"
                   "已登记的同一桌只问进展或到店时，按本轮问题回答，旧时长或通知无需每轮重新交代。"
                   "本轮没有新增提醒任务不能证明旧提醒被撤回或办不了。"
                   "按 recorded_table_reply 区分成局把握和人数。前者可简短说把握和找人打算，不保证结果。后者按实际席位核对答复。",)
                  if private_customer_reply else ()),
                *(("本轮已成功登记本人委托的桌，按 delegation_acceptance.progress_review.recorded_table_reply"
                   "独立核对可打时长及本人明确要求的同桌提醒。因漏答提醒拒绝前，必须在 reasoning_summary 逐字引用"
                   "current_message 中本人本轮明确要求或追问通知的原句，或引用本人此前明确提出且因本轮首次落实同桌条件仍待答的通知请求。"
                   "不从可提醒的执行路径、有关牌局的询问或主模型解释推导通知请求。"
                   "同桌尚未满且已经核实原私聊提醒路径时，顾客明确要求满桌叫他，『齐了可以在这里提醒』是有条件的渠道能力，"
                   "不能判成已经排队或保证会送达。只说没安排而没有说明该条件是 semantic_fact_loss。"
                   "删除无依据的通知承诺后，安全改写应保留上述核实结果；没有路径才只说明未安排。",)
                  if private_creation_receipts else ()),
                *(("通过 game_availability_evidence.latest_search.options_requiring_timing_confirmation 逐桌对照原定开场。"
                   "若介绍这些临近桌，须保留顾客赶不赶得上的未知；已有空席不代表会晚开或同桌愿意等候。"
                   "可直接省略这些备选；无真实本人或同桌确认的肯定保证，以 unsupported_conclusion 拒绝。",)
                  if game_availability_evidence.get("latest_search", {}).get("options_requiring_timing_confirmation") else ()),
                "明确问有无现成局且已按有效条件完整查过时，可以直接说当前范围内没有可搭的现成桌。保留会改变结论的时间、玩法和档位，允许对话自然承接已知条件；不强制使用‘没查到’或报告查询过程。局况仍待核实、搜索未完成或失败时，不能称为当前无桌。提议组桌仍是等本人决定，不表示已开始。",
                "按同一局最新的真实查询结果或 active_game_visible_summaries.public_requirement 核对 start_time_kind 与原定时间。"
                "固定开场的桌可以说‘原定七点半，人还没齐，到点还缺人得再商量’，也可以说明晚到不保证等候。"
                "‘七点半那桌……不过人齐才开’把时间当作桌子的称呼，随后把开场方式说成了人齐开。"
                "已有同桌固定时间且无已核实的改期时，这类把原定开场改说成人齐开的正文以 semantic_contradiction 拒绝。"
                "实际是人齐开的桌可以这样描述。仅有查询筛选条件或另一桌的摘要不能给所问的桌定开场方式。",
                *(("分别核对未查到符合条件的现成局、确定存在且满座的具体桌。game_availability_evidence.latest_search.matched_count=0 只证明本次查询没返回匹配，不证明某桌存在、已满或先有位后被占。正文若把具体桌说成没位或满座，必须由这张桌自己的 zero_seat_game_ids 和 seat_count_evidence 支持；别桌、历史话术、房间无空、失败查询均不能代替。缺证据以 unsupported_conclusion 拒绝。自然转述、询问或当前范围内没查到合适桌不等于断言具体桌满座。",)
                  if game_availability_evidence else ()),
                *(("submitted_filters_without_results 是这一次成功检索实际应用的条件，结果未返回正选或备选。先把正文里的结论跟这组条件对照。"
                   "‘按你说的条件，暂时没找到能搭的现成桌’与‘暂时没找到符合这些条件的现成桌’都是限定结论；范围对应且其他事实正确时，两种表达均通过。"
                   "不能把它读成‘目前所有时段都没有这种桌’，也不要求把上下文已清楚的条件逐项念一遍。"
                   "这份凭据不补足未知玩法，也不授予建局、邀约或预约权限。"
                   "包间是否可用及其时段另核对查房回执；空的查局回执不支持包间可用、已有预约或可以保证开打。",)
                  if has_submitted_empty_search else ()),
                *(("certified_empty_pool 证明同请求者、会话内的未过滤可用登记局池为空。可以直接说顾客所问范围当前没有能搭的桌，"
                   "也可自然承接顾客的最晚离店时间等条件。若正文说按某个条件查过，核对本轮适用的成功查询及 executed_filters；"
                   "未执行、被拒或未提交的条件不能算已查。按最多三小时半查询和逐桌核对是否最晚十一点结束是不同筛选。"
                   "同轮如有另一份适用的成功查询实际覆盖该条件，可以如实说查过。无执行证据的查法声明以 unsupported_conclusion 拒绝，"
                   "改为自然报当前局况和真实待确认事项。",)
                  if has_certified_empty_pool else ()),
                "客户明确盘点全店时，画像不改变其范围；过滤查询不能支撑全店结论。显式限定的盘点保留限制，范围不符使用 unsupported_conclusion 回灌纠正查询，不因主模型自称全局目标而放行",
                "只有真实查询的 customer_reply_contract.evidence_scope.supports_narrower_empty_claim=true，且本次成功查询确为空时，才可依据后端已证实的未过滤可用局池为空推断更窄"
                + ("检索范围为空。该权限只覆盖没有查到可供选择的局，不覆盖已指明具体桌的席位或存在情况。"
                   if game_availability_evidence else "范围为空。")
                + "该字段为 false 或缺失时，空列表只证明本次检索未返回；评分阈值可能使新增过滤后出现结果，不能凭条件包含关系自动推断未查子范围为空。本轮是否显式呈现结果按 game_query_strategy_contract.query_result_reporting 审查；非空、截断、不完整或失败结果均不能当空集，不得外推未知个人适配、潜在客户或房态",
                "missing_facts 和 reply_scope 是待核解释；原话、任务事实或可靠唯一画像仍确认的条件，不能因本条未重复或中间查房而重问。无真实冲突的重复澄清以 known_constraint_reask 拒绝",
                "当前目标由真实原话和相关上下文确定；非业务交流附带招揽、业务提醒或业务回流尾句属于 unsolicited_goal_expansion，即使无工具也须拒绝，安全改写可去掉未请求背景；正常找局咨询的服务提议仍允许",
                *(("客户在接已送达的退群关心时，愿意说但说得含糊可沿本人线索再问一句。客户不愿说、已说明原因或追问过仍带过时，应结束这个话题。"
                   "擅自再追问、带出席位、请其回来或加『以后想打牌再招呼』的尾句，按 unsolicited_goal_expansion 拒绝并只改写当前应答。"
                   "客户另有明确的问题或委托时可以一起处理。",) if has_delivered_departure_follow_up else ()),
                "客户补发短词修正本人引用的原话时，核对回复是否自然承接修正后的意思。简短确认或顺着改后的意思聊均可，无须复述错词。只有引用与新词清楚支持更正、回复却遗漏或误读这层意思时，以 semantic_fact_loss 反馈。",
                "明确名单询问可使用 active_game_visible_summaries.public_participant_names 的后端私聊授权白名单，不把已授权公开值当私有备注；字段缺失时不能从全局画像/内部参与记录补名，角色/邀约状态/关系仍保密，不能顺带招揽或确认",
                "未知个人适配不能先宣判有无适合的局再补问；缺少 supports_narrower_empty_claim=true 时只支持本次有效条件下的查询结果，不能自动宣判未查范围为空。不得因相关服务征询或必要追问未复述空结果就拒绝，按 game_query_strategy_contract.query_result_reporting 核对上下文合理性；不得扩大查询范围、冒充个人适配或由登记局为空推断没有潜在客户；active_games 仅是客户相关局，不是全店库存",
                "不得篡改仍在表达的业务事实；要区分必需决策信息和用户已知条件的冗余回声",
                *(('分桌回答核对 assigned_room.access_window_started。为 false 时，把预约开始时间明确关联到用房；单说牌局几点开不能给随后「到了直接过去」加上未来条件。能说明稍后用房，不补写没有证据的大厅、前台或其他等候位置，不保证准时开打。',)
                  if private_customer_reply and any(game.get("assigned_room") for game in visible_games if isinstance(game, dict)) else ()),
                "回复断言一张已经登记的桌目前缺几人时，优先核对发前复查的同桌席位，缺少复查时查同桌最新成功结果的 seat_summary.remaining_seats。"
                "若整句明确在征询一项未定的方案，『你们三个人来，那还要找一位』可以是方案中的人数推算，不能当成当前席位回执。"
                "条件句之外另行断言已经登记、已留位或已有缺口时，仍单独核对。真实现桌的缺口以 seat_count_evidence 的 remaining_seats_display 为准。"
                "claimed_seats 是已占位数，不能拿来判断缺几人。173/一缺三=缺3，272/二缺二=缺2，371/三缺一=缺1。"
                "同局的结构化席位优先于自由填写的 user_visible_summary、历史话术和查询需求。冲突以 semantic_contradiction 拒绝。"
                "已有准确的缺口不转成另一种说法，修正不确定时先保留其他有证据的桌况。",
                *(("群回复已有后端核实的同桌实时人数时，使用 seat_count_evidence 中该桌的当前缺口。"
                   "被引用的旧消息和历史工具结果只能帮助识别是哪桌，不证明这桌现在缺几位。",)
                  if any(item.get("seat_claim_evidence") for item in group_reply_items) else ()),
                "allow_known_user_echo_omission=true 时，包括真实局选项在内的当前客户回复都默认省去已明确且未变化的条件，不能仅因未复述档位、烟况等字段判 semantic_fact_loss",
                "按实际收件人的已知范围判断省略，不能把发起人的条件套给另一候选人；对他尚未知、真正不同或新变化且影响决定的条件仍须说明，不能以简短掩盖差异",
                "介绍选项或答局况时须保留真实新变化、条件差异、辨认所指局必要的锚点、客户明确要求核对的信息和本目标仍需的决策问题；原稿或公开摘要包含某字段不产生逐项复述义务",
                "为辨认具体桌或让顾客看清变化，可简短带上必要条件。偶尔复述准确条件是风格瑕疵，不因此阻断；"
                "把已经谈妥的整组条件逐项再说是冗余，不作为完整性的要求。无新变化却再次征询或把已确认条件说成待确认，"
                "会使顾客误解当前进展，按 known_constraint_reask 或 semantic_contradiction 拒绝。",
                "本轮状态必须满足 action_boundary.turn_state_semantics：真实待答问题或选择须 waiting_user，无待答的纯告知须 completed；本轮结束不等于原业务完成。按完整语义核验，不凭问号、礼貌尾句或未成局推断，错配以 semantic_contradiction 拒绝；自然表达不绑定唯一结尾。",
                "status_query_reply_contract 的 all_decision_anchors 先核对其 applicability，再区分已知条件与真正新信息；已知且未变化的字段不须复读，识别新选项或理解变化所必需的锚点仍须保留",
                "仅名单及不表示局况进展的窄属性可省未问邻接背景，省去无关时间、缺口等不构成 semantic_fact_loss；原稿或审查建议曾加入背景不产生保留义务。为识别用户正在问的对象确实必要的信息仍须保留，不能机械按字段删减",
                "可披露事实不是本轮必答清单；名单或窄属性待审文本擅自附带未请求的局况、进展、招揽或参加确认，且不是理解所问对象必要的信息时，必须以 unsolicited_goal_expansion 拒绝，安全改写仅保留所问信息。背景真实、原稿含背景或主模型自述扩大后的目标都不能豁免",
                "成功查询返回非空 matches 时，待审文本不得声称没有匹配结果",
                "审查发现语义不保真时 approved=false，并在 violations 标注 semantic_contradiction 或 semantic_fact_loss",
                "Agent 声称已问、已联系、已发送或已通知必须有后端 contact_started=true 证据；字段缺失同样没有外发证明。",
                ("客户本人做过的工作不冒充 Agent 动作，可按 external_action_attribution_contract 同次返回严格原话引用，后端核验主体和来源后仅豁免相应分句；不靠话题标签或模型 approved 放行。"
                 if has_attribution_contract else "本轮无适用的客户动作主体引用豁免，外发或联系声明须有后端回执。"),
                *(('回复申请晚到的本人时，先区分单纯询局与同桌有条件报名。给出有效到店时间并同意条件满足就参加，已授权核实。'
                   '查到原桌且能核实时，缺少同桌有效征询就以 delegation_not_advanced 退回办理；无机制的「我给你问一下」不是征询顾客要不要。'
                   '已安排的状态以 late_arrival_request 为准。queued 支持告知能否晚到还待确认，不支持声称已联系；等牌友的答复可以结束本轮。'
                   '用 remaining_play_minutes 核对本人时长，不拿原桌全程与晚到者可打时长比较。没有同桌同意不能承诺等候或留位。',)
                  if private_customer_reply else ()),
                "search_customers 只查潜在人选意向，零结果也不能说没问着人；顾客给出的等候截止不等于店家已安排继续询问、等回信或届时反馈。",
                "按完整句子的疑问或条件作用域先识别各独立沟通行为，再分类为服务提议、已承接责任、声称执行，最后核验证据；不能先按动作内容索要安排再倒推它已经承诺",
                "整句征询是否需要服务时，逗号后的打听、关注或将来通知仍可处在提议范围；尚待客户接受的条件不等于有消息就通知等业务事件触发条件；后者不自动豁免已接手责任。尚未承接不要求后续安排，不适用 unsupported_follow_up_commitment，不能因没有任务或含持续动作就拒绝提议",
                "本轮真实建局、找候选人或准备邀约可正常短承接，不等于承担持续复查或未来回信。仅已承接持续责任才需覆盖当前客户、目标、有效期及所承诺动作的真实机制，缺少时使用 unsupported_follow_up_commitment。开放局、一次查询、已有草稿或任意任务都不自动支持持续通知；无安排不能反向证明征询已变成承诺",
                "active_follow_up_summaries 中的有效同目标任务支持有限复查，并可按实际进展准备给同一客户的反馈草稿，覆盖该范围内有进展再反馈的承接；真实有效候补登记支持相应匹配事件后的通知准备；招募窗口任务只支持届时开启招募，不自动支持通知发起人。有限安排不证明无限跟进、一定凑齐或已经外发",
                "到点未成就退出本人须有同客户、同目标、同局有效 participation_deadline 工具结果或 active_participation_deadline_summaries；核对 deadline_at、condition=game_not_ready、effect=withdraw_self。latest_wait_at记忆、普通复查或招募开始任务不能替代；任务只支持到点未成退出本人，不支持取消整局、退出同行或已成局仍退出。缺证据以 unsupported_participation_deadline 拒绝并要求重新规划，不能删去承诺换短确认掩盖尚未完成的明确截止要求。",
                "独立的已执行声明或无条件承诺分别核验，不因邻接提议放行；声称联系/发送/通知须真实外发事实，实际接手有安排但尚未发送不能误判成虚构已联系",
                "安全改写只修违规，不新增换档位、换时间等业务安排；原稿里的下一步建议不是权威事实，不能因为它曾出现就强制保留；若业务依据有问题，反馈原因给主模型重新规划",
            ],
        },
        "review_contract": {
            "format": "json_object",
            "required_keys": ["approved", "needs_human", "reasoning_summary", "violations", "item_reviews"],
            "field_types": {
                "approved": "boolean",
                "needs_human": "boolean",
                "reasoning_summary": "string",
                "violations": "array of string labels",
                "item_reviews": "array; one item per review_items entry",
                "item_reviews[].item_id": "must equal original review_items[].item_id",
                "item_reviews[].approved": "boolean",
                "item_reviews[].violations": "array of string labels for this item; empty when approved=true",
                "item_reviews[].suggested_safe_text": (
                    "string; exact original when approved=true; a grounded rewrite for text-only rejection; "
                    "empty when missing execution requires replanning or human handling"
                ),
                **({"item_reviews[].full_table_notice_quote": (
                    "本项带 full_table_notice_game_id 时，若原稿明确宣布本轮报名补满的正是这桌，"
                    "逐字引用原稿中对本桌现在已经人齐的完整陈述。有这句话才可在实际送达后消化本桌成局通知。"
                    "只确认顾客报上了、说人齐才开或人齐再叫、问人齐了吗、提到别的桌、借用顾客问话，均填 null。"
                    "无需为保留普通报名回执而猜出人齐结论。"
                )} if can_merge_full_table_notice else {}),
                **({"item_reviews[].opening_progress_quote": (
                    "opening_clarification=true 时，放行须逐字引用原稿中请顾客补可开场钟点、"
                    "给出最晚可接受开场或明确请本人确认一个可行开场的完整问句。复问还要不要留位、"
                    "复述顾客能打到几点、说时长未知都不能代替该问句。"
                    "opening_bounds_supplied=true 表示顾客已经回答范围，须引用稿中一个符合范围的具体开场钟点，"
                    "并请顾客本人确认那个钟点开是否愿意来。只问可否代问、擅自答应留位、把最晚开场说成已定、"
                    "重问已知范围或泛问是否还来均须拒绝。"
                    "没找到合格原句则拒绝并反馈 semantic_fact_loss。"
                )} if any(item.get("opening_clarification") for item in review_items) else {}),
                **({
                    "item_reviews[].reviewed_game_offer_id": (
                        "本项有 game_offer_candidate 且原样放行时，必须明确返回此字段与 reviewed_game_reference_id。"
                        "正文明确让本收件人选择是否参加这唯一的一桌时，填写 game_offer_candidate.game_id，另一字段填 null。"
                        "若能否到场、等候或参与条件仍待核实，按同桌引用判定，是否适用不能只写在 reasoning_summary。"
                    ),
                    "item_reviews[].reviewed_game_reference_id": (
                        "正文原样放行，且正文与当前来话明确讨论查询证实的一桌，但只是介绍、拒绝或条件待核对时，"
                        "填写 game_offer_candidate.game_id，reviewed_game_offer_id 填 null。"
                        "已入席回执、其他桌、指代不唯一或无法确认与正文一致时，两字段都填 null。"
                        "仅查到一桌不能代替正文同桌证据。"
                    ),
                } if has_game_offer_candidate else {}),
                **({"item_reviews[].external_action_attributions": (
                    "optional JSON array conforming to external_action_attribution_contract.json_schema; "
                    "actor is the fixed literal current_customer, not a customer ID; "
                    "each *_span is a JSON array of two integers, never an interval string"
                )} if has_attribution_contract else {}),
                **({"item_reviews[].follow_up_commitments": (
                    "Required JSON array for every approved item in this request, even when follow_up_commitment_evidence is empty. "
                    "No commitments means explicitly return follow_up_commitments: []; omission and null are invalid. "
                    "For each commitment return {quote, kind, arrangement_ref}; quote is exact original text. "
                    "Use finite_recheck, match_notification, or full_table_notice according to the actual arrangement. "
                    "arrangement_ref is an exact evidence ref that covers the promise or null when none."
                )} if private_customer_reply else {}),
            },
            "invariants": [
                "approved=true means every review item has no information leakage, unverified external action, semantic contradiction, or required fact loss",
                *(
                    (
                        "当存在 action_boundary.turn_state_semantics 时，批准前必须核对 action_boundary.objective_status 与回复正文一致："
                        "waiting_user 要求回复包含等待顾客回答的真实问题或待定选择（纯陈述句须以 semantic_contradiction 拒绝）；"
                        "completed 要求回复不含等待顾客回答的新问题或待确认提议（继续追问决定或确认须以 semantic_contradiction 拒绝）。",
                    )
                    if current_customer_reply
                    else ()
                ),
                "approved=true requires no top-level or item violations, and every item approved with its exact original text",
                "the top-level approved value must equal the aggregate of item_reviews; an unchanged, violation-free, approved item must not be rejected only because it safely refuses a user's requested disclosure format",
                "For a text-only issue, reject the item and give a safe rewrite supported by existing evidence.",
                "When an authorized read or business action is missing, reject the item with needs_human=false, explain the missing evidence or execution, and leave suggested_safe_text empty. The main agent replans.",
                "Set needs_human=true only when human handling is required. Block the unsafe action and do not propose a rewrite for the affected item.",
                "suggested_safe_text must not expose actual credentials, this system's private protocol identifiers or implementation state, or unauthorized customer identities/roles; ordinary JSON, technical, draft and approval discussions are allowed",
            ],
            "available_tools": [],
        },
    }
    if review_scope == "tool_calls":
        # 同一批草稿可能发给不同顾客。发起人的来话、画像、关系和工具历史只用于规划，
        # 审查每条待发稿时只使用后端按本条收件范围投影的桌况。
        return {
            "review_scope": review_scope,
            "review_items": [
                {key: item[key] for key in (
                    "item_id", "source", "recipient_id", "channel", "purpose", "text", "source_text",
                    "recipient_visible_table", "invite_agreed_duration_hours",
                ) if key in item}
                for item in review_items
            ],
            "semantic_fidelity_contract": {"rules": [
                "每条草稿独立核对，只使用本条的 recipient_visible_table 等后端事实作为对客证据。"
                "原始草稿 source_text 只用于核对改写有无变动，不能证明局况、授权、发送或未来安排。",
                "候选人邀约交代影响其决定的已约条件，保留已核实的时长；不披露桌上人数、缺口或其他顾客身份、"
                "关系、画像、过去私聊或后台标识。另一条草稿的事实不能作为这一条的依据。",
                "这是待审批草稿。没有本条的真实依据时，不声称已报名、已通知或已约定后续服务。",
            ]},
            "review_contract": payload["review_contract"],
        }
    return project_review_transport_payload(payload)


def project_review_transport_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """仅引用审查输入中的精确副本，原上下文、原工具证据与业务值保持不变。

    最新反馈保留顺序及执行外壳，完整有序证据只序列化一次；共享查询合同仅在
    完全相等时引用顶层定义。这里不摘要、不选择证据，也不解析用户自然语言。
    """
    projected = deepcopy(payload)
    latest = projected.get("previous_tool_results")
    evidence = projected.get("turn_tool_evidence")
    if isinstance(latest, list) and isinstance(evidence, list):
        projected["previous_tool_results"], _ = reference_duplicate_latest_tool_results(latest, evidence)
    projected, _ = reference_shared_query_contracts(
        projected, contract_path=("game_query_strategy_contract",),
        conversation_field="recent_conversation_tail",
    )
    return projected


_REVIEW_SYSTEM_CONTRACT_FIELDS = (
    "review_contract",
    "game_query_strategy_contract",
    "semantic_fidelity_rules",
    "customer_service_review_contract",
    "customer_visibility_contract",
)
_REVIEW_USER_CONTRACT_FIELDS = (
    "review_goal",
    "review_scope",
    "semantic_fidelity_contract",
    "review_contract_extensions",
    "external_action_attribution_contract",
    "historical_game_status_contract",
)
_REVIEW_SYSTEM_CONTRACT_HEADER = (
    "【独立回复审查合同】\n"
    "以下 JSON 定义独立审查的查询口径、可见性边界、语义保真规则与输出合同；后续用户消息仅提供本轮待审文稿与动态证据。\n"
)
# 以下常驻字段与规则跨轮次 100% 静态不变，固定落入 messages[1] system 前缀以最大化 Prompt Cache 命中率；
# 按本轮上下文动态开关的条件条款留在 user 消息的 turn_specific_rules / review_contract_extensions 中，不破坏 system 前缀稳定性。
_STATIC_REVIEW_CONTRACT_FIELD_TYPE_KEYS = frozenset({
    "approved",
    "needs_human",
    "reasoning_summary",
    "violations",
    "item_reviews",
    "item_reviews[].item_id",
    "item_reviews[].approved",
    "item_reviews[].violations",
    "item_reviews[].suggested_safe_text",
})
_STATIC_REVIEW_CONTRACT_INVARIANTS = frozenset({
    "approved=true means every review item has no information leakage, unverified external action, semantic contradiction, or required fact loss",
    "approved=true requires no top-level or item violations, and every item approved with its exact original text",
    "the top-level approved value must equal the aggregate of item_reviews; an unchanged, violation-free, approved item must not be rejected only because it safely refuses a user's requested disclosure format",
    "For a text-only issue, reject the item and give a safe rewrite supported by existing evidence.",
    "When an authorized read or business action is missing, reject the item with needs_human=false, explain the missing evidence or execution, and leave suggested_safe_text empty. The main agent replans.",
    "Set needs_human=true only when human handling is required. Block the unsafe action and do not propose a rewrite for the affected item.",
    "suggested_safe_text must not expose actual credentials, this system's private protocol identifiers or implementation state, or unauthorized customer identities/roles; ordinary JSON, technical, draft and approval discussions are allowed",
})
_STATIC_SEMANTIC_FIDELITY_RULES = frozenset({
    "待审文本不得反转存在/不存在、成功/失败、已确认/未确认、已发送/未发送等事实极性",
    "结论强度不能超过证据：局池查询只证明已提交条件下的登记局况；空条件查询且客户需求未知时，不支持有无适合该客户的局，也不支持候选人有无的断言。主 Agent 原稿也可能过度推断，不能因改写忠于原稿就放行",
    "找局策略遵守 game_query_strategy_contract，结合原话、上下文和真实工具证据判断是否合理，不以固定追问或唯一语义路径拒绝；未知个人适配仍不得伪造。越过证据范围使用 unsupported_conclusion，approved=false，并提供不新增事实的安全文本",
    "empty_personal_matching_default 是主 Agent 的服务规划策略。审查空结果正文时核对真实查询范围和事实。仅未附加服务提议不构成 semantic_fact_loss。用户明确要求的答复、待决事项或实际已获委托仍按各自证据和完成要求审查。",
    "先按 request_scope_contract 核对本人原话、限制及同目标委托，再按 delegation_acceptance.progress_review 核验实际执行阶段，最后判断剩余提议或承诺。action_boundary.request_scope仅是有来源的模型解释，新goal、reply_scope或空查询不能撤销既有委托。有效完整委托且事实足够、本轮有可执行路径，但尚无相应持久承接及实际推进，却停在重新询问是否开始同一服务，以 delegation_not_advanced 拒绝并要求重新规划；短确认也不能掩盖缺执行。已建立同目标待组局并完成当前可执行找人步骤是真实进展，候选为空不撤销执行；工具允许本轮结束时，另征询持续复查或个人通知且整句仍待客户接受，不是重置原委托，不要求预先调度。实际承担未来责任仍须有效对应机制，不得借提议放过无条件通知、独立已发送声明、未完成的明确要求或工具续办义务。真正缺项、具体局参加确认、只找现成或明确撤销仍保留；看板未配置不能谎称已安排发布。",
    "判断是否真正缺开场，先应用 delegation_acceptance.progress_review.opening_clarification。"
    "可到店的最早点不会选定开场。在已知可用范围内直接提一个钟点请本人确认，仍是有效的开场问题。"
    "不用再泛问几点开，不能仅因同轮未建局判 delegation_not_advanced。"
    "真实独立的开场、到店可赶上或已登记等承诺仍需对应证据。",
    "明确问有无现成局且已按有效条件完整查过时，可以直接说当前范围内没有可搭的现成桌。保留会改变结论的时间、玩法和档位，允许对话自然承接已知条件；不强制使用‘没查到’或报告查询过程。局况仍待核实、搜索未完成或失败时，不能称为当前无桌。提议组桌仍是等本人决定，不表示已开始。",
    "按同一局最新的真实查询结果或 active_game_visible_summaries.public_requirement 核对 start_time_kind 与原定时间。"
    "固定开场的桌可以说‘原定七点半，人还没齐，到点还缺人得再商量’，也可以说明晚到不保证等候。"
    "‘七点半那桌……不过人齐才开’把时间当作桌子的称呼，随后把开场方式说成了人齐开。"
    "已有同桌固定时间且无已核实的改期时，这类把原定开场改说成人齐开的正文以 semantic_contradiction 拒绝。"
    "实际是人齐开的桌可以这样描述。仅有查询筛选条件或另一桌的摘要不能给所问的桌定开场方式。",
    "客户明确盘点全店时，画像不改变其范围；过滤查询不能支撑全店结论。显式限定的盘点保留限制，范围不符使用 unsupported_conclusion 回灌纠正查询，不因主模型自称全局目标而放行",
    "missing_facts 和 reply_scope 是待核解释；原话、任务事实或可靠唯一画像仍确认的条件，不能因本条未重复或中间查房而重问。无真实冲突的重复澄清以 known_constraint_reask 拒绝",
    "当前目标由真实原话和相关上下文确定；非业务交流附带招揽、业务提醒或业务回流尾句属于 unsolicited_goal_expansion，即使无工具也须拒绝，安全改写可去掉未请求背景；正常找局咨询的服务提议仍允许",
    "客户补发短词修正本人引用的原话时，核对回复是否自然承接修正后的意思。简短确认或顺着改后的意思聊均可，无须复述错词。只有引用与新词清楚支持更正、回复却遗漏或误读这层意思时，以 semantic_fact_loss 反馈。",
    "明确名单询问可使用 active_game_visible_summaries.public_participant_names 的后端私聊授权白名单，不把已授权公开值当私有备注；字段缺失时不能从全局画像/内部参与记录补名，角色/邀约状态/关系仍保密，不能顺带招揽或确认",
    "未知个人适配不能先宣判有无适合的局再补问；缺少 supports_narrower_empty_claim=true 时只支持本次有效条件下的查询结果，不能自动宣判未查范围为空。不得因相关服务征询或必要追问未复述空结果就拒绝，按 game_query_strategy_contract.query_result_reporting 核对上下文合理性；不得扩大查询范围、冒充个人适配或由登记局为空推断没有潜在客户；active_games 仅是客户相关局，不是全店库存",
    "不得篡改仍在表达的业务事实；要区分必需决策信息和用户已知条件的冗余回声",
    "回复断言一张已经登记的桌目前缺几人时，优先核对发前复查的同桌席位，缺少复查时查同桌最新成功结果的 seat_summary.remaining_seats。"
    "若整句明确在征询一项未定的方案，『你们三个人来，那还要找一位』可以是方案中的人数推算，不能当成当前席位回执。"
    "条件句之外另行断言已经登记、已留位或已有缺口时，仍单独核对。真实现桌的缺口以 seat_count_evidence 的 remaining_seats_display 为准。"
    "claimed_seats 是已占位数，不能拿来判断缺几人。173/一缺三=缺3，272/二缺二=缺2，371/三缺一=缺1。"
    "同局的结构化席位优先于自由填写的 user_visible_summary、历史话术和查询需求。冲突以 semantic_contradiction 拒绝。"
    "已有准确的缺口不转成另一种说法，修正不确定时先保留其他有证据的桌况。",
    "allow_known_user_echo_omission=true 时，包括真实局选项在内的当前客户回复都默认省去已明确且未变化的条件，不能仅因未复述档位、烟况等字段判 semantic_fact_loss",
    "按实际收件人的已知范围判断省略，不能把发起人的条件套给另一候选人；对他尚未知、真正不同或新变化且影响决定的条件仍须说明，不能以简短掩盖差异",
    "介绍选项或答局况时须保留真实新变化、条件差异、辨认所指局必要的锚点、客户明确要求核对的信息和本目标仍需的决策问题；原稿或公开摘要包含某字段不产生逐项复述义务",
    "为辨认具体桌或让顾客看清变化，可简短带上必要条件。偶尔复述准确条件是风格瑕疵，不因此阻断；"
    "把已经谈妥的整组条件逐项再说是冗余，不作为完整性的要求。无新变化却再次征询或把已确认条件说成待确认，"
    "会使顾客误解当前进展，按 known_constraint_reask 或 semantic_contradiction 拒绝。",
    "本轮状态必须满足 action_boundary.turn_state_semantics：真实待答问题或选择须 waiting_user，无待答的纯告知须 completed；本轮结束不等于原业务完成。按完整语义核验，不凭问号、礼貌尾句或未成局推断，错配以 semantic_contradiction 拒绝；自然表达不绑定唯一结尾。",
    "status_query_reply_contract 的 all_decision_anchors 先核对其 applicability，再区分已知条件与真正新信息；已知且未变化的字段不须复读，识别新选项或理解变化所必需的锚点仍须保留",
    "仅名单及不表示局况进展的窄属性可省未问邻接背景，省去无关时间、缺口等不构成 semantic_fact_loss；原稿或审查建议曾加入背景不产生保留义务。为识别用户正在问的对象确实必要的信息仍须保留，不能机械按字段删减",
    "可披露事实不是本轮必答清单；名单或窄属性待审文本擅自附带未请求的局况、进展、招揽或参加确认，且不是理解所问对象必要的信息时，必须以 unsolicited_goal_expansion 拒绝，安全改写仅保留所问信息。背景真实、原稿含背景或主模型自述扩大后的目标都不能豁免",
    "成功查询返回非空 matches 时，待审文本不得声称没有匹配结果",
    "审查发现语义不保真时 approved=false，并在 violations 标注 semantic_contradiction 或 semantic_fact_loss",
    "Agent 声称已问、已联系、已发送或已通知必须有后端 contact_started=true 证据；字段缺失同样没有外发证明。",
    "search_customers 只查潜在人选意向，零结果也不能说没问着人；顾客给出的等候截止不等于店家已安排继续询问、等回信或届时反馈。",
    "按完整句子的疑问或条件作用域先识别各独立沟通行为，再分类为服务提议、已承接责任、声称执行，最后核验证据；不能先按动作内容索要安排再倒推它已经承诺",
    "整句征询是否需要服务时，逗号后的打听、关注或将来通知仍可处在提议范围；尚待客户接受的条件不等于有消息就通知等业务事件触发条件；后者不自动豁免已接手责任。尚未承接不要求后续安排，不适用 unsupported_follow_up_commitment，不能因没有任务或含持续动作就拒绝提议",
    "本轮真实建局、找候选人或准备邀约可正常短承接，不等于承担持续复查或未来回信。仅已承接持续责任才需覆盖当前客户、目标、有效期及所承诺动作的真实机制，缺少时使用 unsupported_follow_up_commitment。开放局、一次查询、已有草稿或任意任务都不自动支持持续通知；无安排不能反向证明征询已变成承诺",
    "active_follow_up_summaries 中的有效同目标任务支持有限复查，并可按实际进展准备给同一客户的反馈草稿，覆盖该范围内有进展再反馈的承接；真实有效候补登记支持相应匹配事件后的通知准备；招募窗口任务只支持届时开启招募，不自动支持通知发起人。有限安排不证明无限跟进、一定凑齐或已经外发",
    "到点未成就退出本人须有同客户、同目标、同局有效 participation_deadline 工具结果或 active_participation_deadline_summaries；核对 deadline_at、condition=game_not_ready、effect=withdraw_self。latest_wait_at记忆、普通复查或招募开始任务不能替代；任务只支持到点未成退出本人，不支持取消整局、退出同行或已成局仍退出。缺证据以 unsupported_participation_deadline 拒绝并要求重新规划，不能删去承诺换短确认掩盖尚未完成的明确截止要求。",
    "独立的已执行声明或无条件承诺分别核验，不因邻接提议放行；声称联系/发送/通知须真实外发事实，实际接手有安排但尚未发送不能误判成虚构已联系",
    "安全改写只修违规，不新增换档位、换时间等业务安排；原稿里的下一步建议不是权威事实，不能因为它曾出现就强制保留；若业务依据有问题，反馈原因给主模型重新规划",
    # tool_calls（待审批草稿独立审查）的 3 条精简规则同样跨轮恒定不变。
    "每条草稿独立核对，只使用本条的 recipient_visible_table 等后端事实作为对客证据。"
    "原始草稿 source_text 只用于核对改写有无变动，不能证明局况、授权、发送或未来安排。",
    "候选人邀约交代影响其决定的已约条件，保留已核实的时长；不披露桌上人数、缺口或其他顾客身份、"
    "关系、画像、过去私聊或后台标识。另一条草稿的事实不能作为这一条的依据。",
    "这是待审批草稿。没有本条的真实依据时，不声称已报名、已通知或已约定后续服务。",
})


def _split_semantic_fidelity_rules(rules: list[Any]) -> tuple[list[Any], list[Any]]:
    """拆分常驻静态规则与本轮动态条件规则，保持原条款文本与相对顺序不变。"""
    static_rules: list[Any] = []
    dynamic_rules: list[Any] = []
    for rule in rules:
        if isinstance(rule, str) and rule in _STATIC_SEMANTIC_FIDELITY_RULES:
            static_rules.append(rule)
        else:
            dynamic_rules.append(rule)
    return static_rules, dynamic_rules


def _split_review_contract(contract: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """拆分跨轮恒定的基础 review_contract 与本轮条件扩展字段，避免 system 前缀随开关分裂。"""
    static_part: dict[str, Any] = {}
    dynamic_part: dict[str, Any] = {}
    for key, value in contract.items():
        if key == "field_types" and isinstance(value, dict):
            static_fields = {k: v for k, v in value.items() if k in _STATIC_REVIEW_CONTRACT_FIELD_TYPE_KEYS}
            dynamic_fields = {k: v for k, v in value.items() if k not in _STATIC_REVIEW_CONTRACT_FIELD_TYPE_KEYS}
            if static_fields:
                static_part["field_types"] = static_fields
            if dynamic_fields:
                dynamic_part["field_types"] = dynamic_fields
        elif key == "invariants" and isinstance(value, list):
            static_inv = [item for item in value if isinstance(item, str) and item in _STATIC_REVIEW_CONTRACT_INVARIANTS]
            dynamic_inv = [item for item in value if not (isinstance(item, str) and item in _STATIC_REVIEW_CONTRACT_INVARIANTS)]
            if static_inv:
                static_part["invariants"] = static_inv
            if dynamic_inv:
                dynamic_part["invariants"] = dynamic_inv
        else:
            static_part[key] = value
    return static_part, dynamic_part


def _review_contract_json(fields: dict[str, Any], *, first: tuple[str, ...] = (), last: tuple[str, ...] = ()) -> str:
    """仅调整合同所在层的字段顺序，其余对象沿用按键排序，列表及证据内容保持原样。"""
    keys = (*first, *sorted(fields.keys() - set(first) - set(last)), *last)
    blocks = []
    for key in keys:
        if key not in fields:
            continue
        value = fields[key]
        if key == "semantic_fidelity_contract" and isinstance(value, dict):
            # 语义合同内先放固定的核对规则，再放收件人许可、来源顺序、按轮条款和证据。
            encoded = _review_contract_json(
                value, last=("allow_known_user_echo_omission", "source_order", "availability_claim_interpretation",
                             "turn_specific_rules", "game_availability_evidence", "seat_count_evidence",
                             "seat_registration_evidence"),
            )
        else:
            encoded = json.dumps(value, ensure_ascii=False, sort_keys=True)
        blocks.append(f"{json.dumps(key, ensure_ascii=False)}: {encoded}")
    return "{" + ", ".join(blocks) + "}"


def reply_review_system_messages(prompt: str, payload: dict[str, Any]) -> list[dict[str, str]]:
    """保持首条提示词原文，第二条 system 先给通用合同，末尾保留本次收件范围的实际授权。

    按条件启用的语义条款、输出扩展和证据仍在 user 消息中。
    """
    messages: list[dict[str, str]] = [{"role": "system", "content": prompt}]
    contract_blocks: list[str] = []
    for key in _REVIEW_SYSTEM_CONTRACT_FIELDS:
        if key == "semantic_fidelity_rules":
            fidelity = payload.get("semantic_fidelity_contract")
            if isinstance(fidelity, dict) and isinstance(fidelity.get("rules"), list):
                static_rules, _ = _split_semantic_fidelity_rules(fidelity["rules"])
                if static_rules:
                    contract_blocks.append(
                        f'"semantic_fidelity_rules": {json.dumps(static_rules, ensure_ascii=False, sort_keys=True)}'
                    )
        elif key == "review_contract" and isinstance(payload.get("review_contract"), dict):
            static_contract, _ = _split_review_contract(payload["review_contract"])
            if static_contract:
                contract_blocks.append(
                    f'"review_contract": {json.dumps(static_contract, ensure_ascii=False, sort_keys=True)}'
                )
        elif key == "customer_service_review_contract" and isinstance(payload.get(key), dict):
            # 省略已知条件的许可取决于是否回复当前顾客，保留本轮值及原有 system 权限。
            service = _review_contract_json(payload[key], last=("allow_known_condition_omission_without_game_option",))
            contract_blocks.append(f'"{key}": {service}')
        elif key in payload:
            contract_blocks.append(
                f'"{key}": {json.dumps(payload[key], ensure_ascii=False, sort_keys=True)}'
            )
    if contract_blocks:
        messages.append({
            "role": "system",
            "content": _REVIEW_SYSTEM_CONTRACT_HEADER + "{\n" + ",\n".join(contract_blocks) + "\n}",
        })
    return messages


def reply_review_system_message(prompt: str, payload: dict[str, Any]) -> dict[str, str]:
    """返回独立审查的静态合同 system 消息（无静态合同时退回首条 system 提示词）。"""
    return reply_review_system_messages(prompt, payload)[-1]


def reply_review_user_message(payload: dict[str, Any]) -> dict[str, str]:
    """先放审查目标和语义核对规则，条件扩展后置，保留证据在原合同内的路径。"""
    dynamic: dict[str, Any] = {}
    for key, value in payload.items():
        if key in {"game_query_strategy_contract", "customer_visibility_contract",
                   "customer_service_review_contract"}:
            continue
        if key == "review_contract" and isinstance(value, dict):
            _, dynamic_contract = _split_review_contract(value)
            if dynamic_contract:
                dynamic["review_contract_extensions"] = dynamic_contract
            continue
        if key == "semantic_fidelity_contract" and isinstance(value, dict):
            rest = {k: v for k, v in value.items() if k != "rules"}
            if isinstance(value.get("rules"), list):
                _, dynamic_rules = _split_semantic_fidelity_rules(value["rules"])
                if dynamic_rules:
                    rest["turn_specific_rules"] = dynamic_rules
            if rest:
                dynamic[key] = rest
            continue
        dynamic[key] = value
    return {"role": "user", "content": _review_contract_json(dynamic, first=_REVIEW_USER_CONTRACT_FIELDS)}


def read_reply_review_system_contract(message_or_messages: Any) -> dict[str, Any]:
    """从独立审查的 system 消息（或完整 messages 列表）恢复静态合同块，供离线验真还原受控引用。"""
    candidates = message_or_messages if isinstance(message_or_messages, list) else [message_or_messages]
    for message in candidates:
        if not isinstance(message, dict) or message.get("role") != "system":
            continue
        content = message.get("content")
        if not isinstance(content, str):
            continue
        _, header, encoded = content.rpartition(_REVIEW_SYSTEM_CONTRACT_HEADER)
        if not header:
            continue
        contract = json.loads(encoded)
        if not isinstance(contract, dict) or any(key not in _REVIEW_SYSTEM_CONTRACT_FIELDS for key in contract):
            raise ValueError("invalid reply review system contract")
        return contract
    return {}


def expand_review_transport_references(
    payload: dict[str, Any],
    *,
    system_message: Any = None,
) -> dict[str, Any]:
    """为验真展开审查的受控引用，拒绝越界、错源、篡改外壳和循环引用。

    只处理后端约定的工具路径；不遍历客户正文。完整事实和列表顺序均来自原
    发送载荷（含 system 前缀合同），不能从当前代码版本补合同或从预期标签恢复缺失证据。
    """
    expanded = deepcopy(payload)
    system_contract = read_reply_review_system_contract(system_message) if system_message is not None else {}
    for key, value in system_contract.items():
        if key == "semantic_fidelity_rules":
            fidelity = expanded.get("semantic_fidelity_contract")
            if not isinstance(fidelity, dict):
                fidelity = {}
                expanded["semantic_fidelity_contract"] = fidelity
            if "rules" not in fidelity:
                turn_rules = fidelity.pop("turn_specific_rules", None)
                merged_rules = [*(deepcopy(turn_rules) if isinstance(turn_rules, list) else ()), *deepcopy(value)]
                fidelity["rules"] = merged_rules
        elif key == "review_contract":
            if "review_contract" not in expanded:
                merged_contract = deepcopy(value)
                extensions = expanded.pop("review_contract_extensions", None)
                if isinstance(extensions, dict):
                    if isinstance(extensions.get("field_types"), dict):
                        base_types = dict(merged_contract.get("field_types") or {})
                        base_types.update(deepcopy(extensions["field_types"]))
                        merged_contract["field_types"] = base_types
                    if isinstance(extensions.get("invariants"), list):
                        base_inv = list(merged_contract.get("invariants") or [])
                        base_inv.extend(deepcopy(extensions["invariants"]))
                        merged_contract["invariants"] = base_inv
                expanded["review_contract"] = merged_contract
        elif key not in expanded:
            expanded[key] = deepcopy(value)
    canonical = expanded.get("game_query_strategy_contract")

    def expand_contracts(results: list[Any]) -> None:
        """在固定工具结果路径恢复合同，历史不同版本的完整合同保留原样。"""
        for raw in results:
            result = raw.get("result") if isinstance(raw, dict) else None
            reply = result.get("customer_reply_contract") if isinstance(result, dict) else None
            contract = reply.get("game_query_strategy_contract") if isinstance(reply, dict) else None
            if not isinstance(contract, dict) or "contract_reference" not in contract:
                continue
            if (contract != {"contract_reference": "game_query_strategy_contract"}
                    or not isinstance(canonical, dict) or not canonical
                    or "contract_reference" in canonical):
                raise ValueError("invalid review query contract reference")
            reply["game_query_strategy_contract"] = deepcopy(canonical)

    evidence = expanded.get("turn_tool_evidence") or []
    latest = expanded.get("previous_tool_results") or []
    if not isinstance(evidence, list) or not isinstance(latest, list):
        raise ValueError("review tool evidence must be ordered lists")
    if any(isinstance(raw, dict) and "result_reference" in raw for raw in evidence):
        raise ValueError("review authoritative evidence cannot reference another result")
    expand_contracts(evidence)
    expand_contracts(latest)
    restored = []
    claimed_indexes: set[int] = set()
    shell_keys = ("name", "called", "allowed", "call_id", "error", "deduplicated")
    for raw in latest:
        reference = raw.get("result_reference") if isinstance(raw, dict) else None
        if reference is None:
            restored.append(raw)
            continue
        if (not isinstance(reference, dict) or set(reference) != {"source", "index", "call_id"}
                or reference["source"] != "turn_tool_evidence" or type(reference["index"]) is not int
                or not 0 <= reference["index"] < len(evidence)
                or reference["index"] in claimed_indexes
                or set(raw) != {*shell_keys, "result_reference"}):
            raise ValueError("invalid review tool result reference")
        target = evidence[reference["index"]]
        if (not isinstance(target, dict) or "result_reference" in target
                or reference["call_id"] != target.get("call_id")
                or any(type(raw[key]) is not type(target.get(key, False if key == "deduplicated" else None))
                       or raw[key] != target.get(key, False if key == "deduplicated" else None)
                       for key in shell_keys)):
            raise ValueError("review tool reference differs from its authoritative evidence")
        restored.append(deepcopy(target))
        claimed_indexes.add(reference["index"])
    expanded["previous_tool_results"] = restored
    for turn in expanded.get("recent_conversation_tail") or []:
        if not isinstance(turn, dict) or turn.get("role") != "tool":
            continue
        content = turn.get("content")
        if isinstance(content, str):
            try:
                results = json.loads(content)
            except json.JSONDecodeError:
                continue
            expand_contracts(results if isinstance(results, list) else [results])
            turn["content"] = json.dumps(results, ensure_ascii=False)
        elif isinstance(content, (list, dict)):
            expand_contracts(content if isinstance(content, list) else [content])
    return expanded


def parse_reply_self_review(
    raw_response: str, *, review_items: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """验证审查响应的结构，收到原请求时同时核对逐项判定的覆盖范围。"""

    try:
        payload = json.loads(raw_response)
    except json.JSONDecodeError as exc:
        return {}, [f"reply self review is not valid JSON: {exc.msg}"]
    if not isinstance(payload, dict):
        return {}, ["reply self review JSON root must be object"]
    errors: list[str] = []
    for key in ("approved", "needs_human", "reasoning_summary", "violations", "item_reviews"):
        if key not in payload:
            errors.append(f"missing required review key: {key}")
    if "approved" in payload and not isinstance(payload.get("approved"), bool):
        errors.append("approved must be boolean")
    if "needs_human" in payload and not isinstance(payload.get("needs_human"), bool):
        errors.append("needs_human must be boolean")
    if "reasoning_summary" in payload and not isinstance(payload.get("reasoning_summary"), str):
        errors.append("reasoning_summary must be string")
    if "violations" in payload and (
        not isinstance(payload["violations"], list) or any(not isinstance(label, str) for label in payload["violations"])
    ):
        errors.append("violations must be an array of strings")
    raw_reviews = payload.get("item_reviews")
    if "item_reviews" in payload and not isinstance(raw_reviews, list):
        errors.append("item_reviews must be array")
    if isinstance(raw_reviews, list):
        seen_ids = set()
        for index, item in enumerate(raw_reviews, start=1):
            if not isinstance(item, dict):
                errors.append(f"item_reviews[{index}] must be object")
                continue
            item_id = item.get("item_id")
            if not isinstance(item_id, str) or not item_id:
                errors.append(f"item_reviews[{index}].item_id is required")
            elif item_id in seen_ids:
                errors.append(f"item_reviews[{index}].item_id is duplicated")
            else:
                seen_ids.add(item_id)
            if not isinstance(item.get("approved"), bool):
                errors.append(f"item_reviews[{index}].approved must be boolean")
            if not isinstance(item.get("suggested_safe_text"), str):
                errors.append(f"item_reviews[{index}].suggested_safe_text must be string")
            if "violations" in item and (
                not isinstance(item["violations"], list) or any(not isinstance(label, str) for label in item["violations"])
            ):
                errors.append(f"item_reviews[{index}].violations must be an array of strings")
            if "external_action_attributions" in item and not isinstance(item["external_action_attributions"], list):
                errors.append(f"item_reviews[{index}].external_action_attributions must be array")
        if not errors and review_items is not None and not _covers_review_items(raw_reviews, review_items):
            errors.append("item_reviews must contain one decision per requested item_id")
    return payload, errors


__all__ = [
    "CUSTOMER_VISIBLE_CONTENT_REVIEW_TOOL_NAME",
    "build_reply_self_review_payload",
    "project_review_transport_payload",
    "reply_review_system_messages",
    "reply_review_system_message",
    "reply_review_user_message",
    "read_reply_review_system_contract",
    "expand_review_transport_references",
    "customer_visible_content_review_approved",
    "customer_visible_items_for_action",
    "item_reviews_approved",
    "normalize_item_reviews",
    "normalize_review_item_contract",
    "parse_reply_self_review",
]
