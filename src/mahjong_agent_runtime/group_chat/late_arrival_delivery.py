"""交付晚到征询和回告，只把受审文本送给持久责任指定的私聊收件人。"""

from __future__ import annotations

import json

from ..budget import TokenBudget
from ..customer_visible_contract import customer_visible_text_contract_violations
from ..customer_visible_review import customer_visible_content_review_approved
from ..domains.game_domain import START_KIND_ASAP_WHEN_FULL
from ..domains.table_availability_authorization import stated_arrival_estimate
from ..late_arrival import (
    LATE_ARRIVAL_QUESTION_TASK_TYPE,
    LATE_ARRIVAL_UPDATE_TASK_TYPE,
    TABLE_ETA_REMINDER_TASK_TYPE,
    late_arrival_delivery_context,
)
from ..models import AgentAction, ConversationRole, MessageReference, ScheduledAgentTask, SystemTriggerMessage, now
from ..scheduled_tasks import ScheduledTaskDeferred
from .projections import public_game_start_display


LATE_ARRIVAL_DELIVERY_TYPES = frozenset({
    LATE_ARRIVAL_QUESTION_TASK_TYPE, LATE_ARRIVAL_UPDATE_TASK_TYPE, TABLE_ETA_REMINDER_TASK_TYPE,
})


def verify_late_arrival_delivery_claim(store, task: ScheduledAgentTask, *, room_paused=None):
    """在声明交付及调用桥接前检查真实桌况、收件范围和仍有效的领取代次。"""
    at = now()
    target = late_arrival_delivery_context(store, task, at=at)
    if target is None:
        return None
    if room_paused is not None and room_paused(task.payload["room_id"]):
        raise ScheduledTaskDeferred("late_arrival_delivery_paused")
    claim = store.scheduled_tasks.get(task.task_id)
    if (claim is None or task.lease_until is None or task.lease_until <= at
            or not claim.matches_claim(expected_attempts=task.attempts, expected_lease_until=task.lease_until)):
        raise ScheduledTaskDeferred("late_arrival_delivery_claim_changed", delay_seconds=5)
    return target


def _review_message(runtime, task, target, trace_id: str) -> str:
    """只提供这桌和到店时间，牌友看不到询局人身份、私聊原文或其他人的答复。"""
    game, recipient = target["game"], target["recipient"]
    with_question = task.task_type == LATE_ARRIVAL_QUESTION_TASK_TYPE
    with_reminder = task.task_type == TABLE_ETA_REMINDER_TASK_TYPE
    with_update = task.task_type == LATE_ARRIVAL_UPDATE_TASK_TYPE
    approximate = target.get("arrival_is_estimate") is True
    facts = {
        "table_start": public_game_start_display(game),
        "table_type": game.requirement.get("ruleset") or game.requirement.get("game_type"),
        "candidate_arrival_time": target["arrival_at"].astimezone(now().tzinfo).strftime("%H:%M"),
        "seat_reserved": False,
    }
    if with_reminder:
        # 原桌的开场标签和玩法仍参与重试比对，提醒正文只需这次实读得到的缺口或无位状态。
        facts = {key: value for key, value in _reminder_facts(target).items() if key not in {"table_start", "table_type"}}
        scope = (
            "用一句微信直接报当前这桌的结果。not_ready 就按 missing_players 报还差几位。"
            "unavailable 就说这桌现在没可确认的位置。省掉日期、开场介绍和「刚帮你查」这类动作表述。"
            "按给定状态说，不从缺人推断没位，也不推断已经开打、满座或取消。不约到店、留位或下次提醒。"
        )
        goal, status = "告知本人到店时点核对的原桌桌况", "completed"
    elif with_question:
        timing_question = "这桌有个人大概×点到，能等吗？" if approximate else "这桌有个人要到×点才来，能等吗？"
        scope = (
            "当前收件人就是这桌已经报名的牌友。直接问收件人是否接受有位顾客在这个钟点到店。"
            f"请采用「{timing_question}」的直接问法，清楚区分原定开场与到店时间。"
            "禁止写「问下这桌」「我帮你问」或声称要转问第三方，本条就是直接发给牌友的问题。"
        )
        goal = "向同桌牌友确认能否接受顾客晚到"
        status = "waiting_user"
    elif target["decision"] == "accepted":
        clock = facts["candidate_arrival_time"] + ("左右" if approximate else "")
        # 持久任务只会回告仍在招募的原桌。能等到某个钟点与已能开局是两件事。
        facts["missing_players"] = game.remaining_seats()
        facts["departure_guidance"] = "wait_for_table_to_fill"
        scope = (
            f"先直接说这桌可以等到{clock}，再按 missing_players 报还差几位，让顾客先别出门。"
            "位子尚未留，可以据实说明。不重复问顾客来不来，不从能等推断已经凑齐、留位或改了开场。"
        )
        goal = "告知询局人这桌接受这个到店时间"
        status = "completed"
        facts["late_arrival_decision"] = "accepted"
    else:
        scope = (
            "告知这桌目前没谈妥这个到店时间，问要不要按顾客的时间另组一桌。"
            "另组须等顾客同意，不说已开始找人、建局或留位，不透露是谁拒绝。"
        )
        goal = "回告到店时间没谈妥并询问是否另外组局"
        status = "waiting_user"
        facts["late_arrival_decision"] = target["decision"]
    if not with_reminder and game.requirement.get("start_time_kind") == START_KIND_ASAP_WHEN_FULL:
        scope += "这桌是人齐开，没有约定开场时刻。开场下界只是不早于该时点，等人意愿不保证留座或改整桌开场。"
    if approximate:
        facts["candidate_arrival_is_estimate"] = True
        scope += "这是本人给出的到店估计，提到该钟点时说明大概或左右，不说确定会到或到此时才来。"
    review_item = {"item_id": task.task_type, "source": "scheduled_private_notice",
                   "recipient_id": recipient.customer_id}
    if with_update and target.get("contact_started") is True:
        review_item["action_evidence"] = {"source": "late_arrival_question_delivery_receipts", "contact_started": True,
            "verified_action": "已向本次原桌的责任联系人征询能否等候该到店时点"}
        scope += "若提到问过，只能指本次同一原桌的等候征询。"
    boundary = "像麻将馆老板发微信，简短自然。使用给定事实，不提其他人的身份，不说已经占位、开打或改开场，不附带无关问题。"
    messages = [
        {"role": "system", "content": scope + boundary + "只输出一个 JSON 对象，唯一字段是字符串 text。"},
        {"role": "user", "content": json.dumps(facts, ensure_ascii=False)},
    ]
    # 所有征询和回告都由持久任务触发，审查上下文不伪装成收件人的新来话。
    system_message = SystemTriggerMessage(
        task.task_id, task.task_type, task.conversation_id, recipient.customer_id, recipient.public_name, {},
    ).to_user_message()
    review_budget = TokenBudget(max_calls_per_turn=2)
    rejected_text = None
    for attempt in range(2):
        runtime.trace_recorder.record(trace_id, "late_arrival_message_prompt",
                                      {"messages": messages, "task_type": task.task_type, "attempt": attempt + 1})
        raw = runtime.llm_client.complete(messages, trace_id=trace_id, timeout_seconds=min(20, runtime.llm_timeout_seconds))
        payload = json.loads(str(raw))
        text = payload.get("text") if isinstance(payload, dict) and set(payload) == {"text"} else None
        if not isinstance(text, str) or not 0 < len(text.strip()) <= 100 or customer_visible_text_contract_violations(text):
            raise RuntimeError("late arrival message failed the text contract")
        text = text.strip()
        if text == rejected_text:
            break
        if with_question and approximate and not stated_arrival_estimate(
            text, sent_at=now(), estimate=target["arrival_at"],
        ):
            raise RuntimeError("late arrival question omitted the customer's estimated arrival qualification")
        action = AgentAction(goal=goal, objective_status=status, reasoning_summary=goal, reply_to_user=text)
        review = runtime.action_processor.review_customer_visible_content(
            message=system_message, trace_id=trace_id, action=action,
            review_items=[{**review_item, "text": text}],
            context_payload={
                "active_game_visible_summaries": [facts],
                "customer_visibility_contract": {
                    "audience": "private", "private_identities_allowed": False, "message_scope": scope + boundary,
                },
            },
            # 这是同桌协商的主动消息，审查仍走统一链路，但不把系统任务说明当成收件人的来话。
            turn_budget=review_budget, review_scope=task.task_type,
        )
        if review is not None and customer_visible_content_review_approved(review):
            return text
        rejected = review.result if review is not None else {}
        violations = set(rejected.get("violations") or ())
        if attempt or rejected.get("needs_human") or not violations:
            break
        if violations == {"semantic_fact_loss"}:
            if (not with_update or target["decision"] != "accepted" or target.get("contact_started") is not True
                    or not _has_structured_rejection(review, task.task_type, violations)):
                break
            instruction = ("从原始桌况重新写一句私聊回告。开头直接说原桌同意等到给定的本人到店时间，"
                           "按证据保留大概或左右，说明还差几位，请顾客先别出门。")
        elif with_reminder and violations <= {
            "unsupported_action_claim", "unrequested_query_action", "unverified_external_action",
        }:
            if not _has_structured_rejection(review, task.task_type, violations):
                break
            instruction = "按原始桌况重新写一句提醒，直接报缺人或无位。去掉关于查询、复查及其他已办理动作的表述。"
        elif not with_reminder and violations <= {"semantic_contradiction", "unverified_external_action"}:
            instruction = "重写正文，直接与当前收件人说话。删除对第三方询问、联络或执行业务的声称。"
        else:
            break
        # 只回灌受控错误类别，不复制旧稿或审查建议。新稿需完整复审。
        rejected_text = text
        messages = [*messages, {"role": "user", "content": json.dumps({
            "violations": sorted(violations),
            "instruction": instruction,
        }, ensure_ascii=False)}]
    raise RuntimeError("late arrival message content review did not approve delivery")


def _has_structured_rejection(review, item_id: str, violations: set[str]) -> bool:
    """核对这次完整审查确实拒绝了当前正文，且只报本次准备处理的错误。"""
    if review is None or not review.called or not review.allowed or review.error is not None:
        return False
    items = review.result.get("item_reviews") or ()
    return (review.result.get("approved") is False and len(items) == 1 and items[0].get("item_id") == item_id
            and items[0].get("approved") is False and set(items[0].get("violations") or ()) == violations)


def _reminder_facts(target):
    """持久记录可对客的盘点事实，确保重试不会发送过时的座位或缺口描述。"""
    game = target["game"]
    facts = {
        "table_start": public_game_start_display(game),
        "table_type": game.requirement.get("ruleset") or game.requirement.get("game_type"),
        "availability": target["reminder_status"],
        "seat_reserved": target["reminder_seat_reserved"],
    }
    if target["reminder_status"] == "not_ready":
        facts["missing_players"] = target["reminder_remaining_seats"]
    return facts


def handle_late_arrival_delivery(runtime, messenger, task: ScheduledAgentTask, trace_id: str, *, room_paused=None):
    """发送已审查的同一份文本，通道回执才能建立待答引用或证明结果已回告。"""
    store = runtime.store
    target = verify_late_arrival_delivery_claim(store, task, room_paused=room_paused)
    if target is None:
        runtime.trace_recorder.record(trace_id, "late_arrival_delivery_skipped", {"task_id": task.task_id})
        return
    if not runtime.reply_self_review_enabled:
        raise ScheduledTaskDeferred("late_arrival_delivery_review_disabled")
    reference_scope = ({"request_message_id": task.payload["source_message_id"]}
                       if task.task_type == TABLE_ETA_REMINDER_TASK_TYPE
                       else {"negotiation_id": task.payload["negotiation_id"]})
    existing = store.resolve_message_reference(conversation_id=task.conversation_id, message_id=task.idempotency_key)
    if existing is not None:
        if not (existing.conversation_id == task.conversation_id and existing.business_ref_type == task.task_type
                and existing.business_ref_id == task.aggregate_id and existing.recipient_id == task.subject_id
                and all(existing.metadata.get(key) == value for key, value in reference_scope.items())
                and existing.metadata.get("delivery_id") and existing.metadata.get("trace_id")):
            raise RuntimeError("late arrival delivery reference conflicts with its task")
        store.mark_assistant_reply_delivered(task.conversation_id, trace_id=existing.metadata["trace_id"])
        return

    game, recipient = target["game"], target["recipient"]
    conversation_version = store.conversation_version(task.conversation_id)
    # 发送失败后沿用原有正文和业务键，避免网络超时、桥接已发时产生第二条消息。
    prior = next((turn for turn in reversed(store.recent_turns(task.conversation_id, limit=60))
                  if turn.role == ConversationRole.ASSISTANT
                  and turn.metadata.get("source_message_id") == task.idempotency_key), None)
    reminder_facts = _reminder_facts(target) if task.task_type == TABLE_ETA_REMINDER_TASK_TYPE else None
    if reminder_facts is not None and prior is not None and prior.metadata.get("eta_reminder_facts") != reminder_facts:
        runtime.trace_recorder.record(trace_id, "late_arrival_delivery_skipped",
            {"task_id": task.task_id, "reason": "table_eta_reminder_facts_changed_since_prior_attempt"})
        return
    if prior is None:
        text, reply_trace = _review_message(runtime, task, target, trace_id), trace_id
    else:
        text, reply_trace = prior.content, prior.trace_id

    with runtime.input_receipt_lock(task.conversation_id):
        latest = verify_late_arrival_delivery_claim(store, task, room_paused=room_paused)
        if latest is None:
            return
        if latest != target or store.conversation_version(task.conversation_id) != conversation_version:
            raise ScheduledTaskDeferred("late_arrival_delivery_context_changed", delay_seconds=5)
        if prior is None:
            store.append_assistant_turn(task.conversation_id, text, reply_trace, metadata={
                "delivery_status": "pending_operator_send",
                "conversation_version": conversation_version,
                "source_message_id": task.idempotency_key,
                **({"eta_reminder_facts": reminder_facts} if reminder_facts is not None else {}),
            })
        if not store.claim_assistant_reply_delivery(task.conversation_id, trace_id=reply_trace):
            raise RuntimeError("late arrival reviewed reply is no longer deliverable")
    receipt = messenger.send_private_message(recipient.external_user_id, text, metadata={
        "trace_id": reply_trace,
        "draft_id": task.idempotency_key,
        "source_message_id": task.idempotency_key,
        "origin_room_id": task.payload["room_id"],
        "conversation_id": task.conversation_id,
        "message_type": task.task_type,
    })
    if not isinstance(receipt, str) or not receipt or receipt.startswith("suppressed:"):
        raise RuntimeError("late arrival delivery was not acknowledged")
    store.register_message_reference(MessageReference(
        message_id=task.idempotency_key, conversation_id=task.conversation_id,
        business_ref_type=task.task_type, business_ref_id=game.game_id, text=text, channel=recipient.channel,
        recipient_id=recipient.customer_id, recipient_name=recipient.public_name,
        metadata={"delivery_id": receipt, "trace_id": reply_trace, **reference_scope},
    ))
    if receipt != task.idempotency_key:
        store.link_message_reference(conversation_id=task.conversation_id, message_id=receipt,
                                     source_message_id=task.idempotency_key)
    store.mark_assistant_reply_delivered(task.conversation_id, trace_id=reply_trace)
    runtime.trace_recorder.record(trace_id, "late_arrival_delivery_sent",
                                  {"task_id": task.task_id, "game_id": game.game_id, "delivery_id": receipt})
