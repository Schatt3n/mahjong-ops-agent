"""使用已授权私聊向原桌问烟况和回告，以真实通道收据证明送达。"""

from __future__ import annotations

import json

from ..budget import TokenBudget
from ..customer_visible_contract import customer_visible_text_contract_violations
from ..customer_visible_review import customer_visible_content_review_approved
from ..models import AgentAction, ConversationRole, MessageReference, SystemTriggerMessage, now
from ..scheduled_tasks import ScheduledTaskDeferred
from .projections import public_game_start_display
from .smoke_confirmation import SMOKE_QUESTION, _receipt, smoke_delivery_target, smoke_update_contact_evidence


def verify_smoke_delivery_claim(store, task, *, room_paused=None):
    """复核最新同桌范围、当前领取和实际通道授权，旧代次不能发送。"""
    at = now()
    target = smoke_delivery_target(store, task, at=at)
    if target is None:
        return None
    if room_paused is not None and room_paused(task.payload["room_id"]):
        raise ScheduledTaskDeferred("table_smoke_delivery_paused")
    claim = store.scheduled_tasks.get(task.task_id)
    if (claim is None or task.lease_until is None or task.lease_until <= at
            or not claim.matches_claim(expected_attempts=task.attempts, expected_lease_until=task.lease_until)):
        raise ScheduledTaskDeferred("table_smoke_delivery_claim_changed", delay_seconds=5)
    return target


def _write_smoke_message(runtime, task, target, trace_id):
    """只给生成和审查传公开桌况，不附原来话、询局人身份或个人答复。"""
    game, recipient, outcome = target
    question = task.task_type == SMOKE_QUESTION
    evidence = smoke_update_contact_evidence(runtime.store, task)
    scope = {
        "question": "直接问一句这桌打不打无烟。问桌况，不问收件人本人是否抽烟，也不用换个说法重复问。",
        "no_smoking": "如实告诉原询局人本次联系到的同桌都回复说这桌无烟。只报告本次答复，不保证之后的实际情况或留位。",
        "smoking": "如实告诉原询局人本次联系到的同桌都回复说这桌有烟或可以抽烟，不替原询局人决定是否参加。",
        "conflicting": "如实告诉原询局人对方回复没对上，仍不能确认是否无烟。",
        "unconfirmed": "告诉原询局人这桌烟况仍没定。查到问题确实送达时，可以说「问过了，这桌烟况还没定」。"
                       "只回个人习惯也可能没有可登记的桌况。不要提还有谁没回、几位没回、或者几位回复。",
    }[outcome]
    scope += "用一句简短私聊，不重复日期和场次条件。同桌难以分辨时只补必要线索。"
    scope += "不说谁问、谁回答，不提内部状态，不说已留位、开打或保证成局，不加其他邀约。"
    facts = {"table_start": public_game_start_display(game),
             "table_type": game.requirement.get("ruleset") or game.requirement.get("game_type"),
             "smoke_outcome": outcome, "seat_reserved": False}
    if evidence:
        # 已登记的桌况答复数不能证明谁回过消息。生成只用是否发过这条问题的证据。
        facts["smoke_question_delivered"] = True
    prompt = [{"role": "system", "content": scope + "只输出 JSON 对象，唯一字段 text 为正文。"},
              {"role": "user", "content": json.dumps(facts, ensure_ascii=False)}]
    # 后端任务借用审查入口，只有 review_items 的正文才是拟发送内容。
    message = SystemTriggerMessage(
        task.task_id, task.task_type, task.conversation_id, recipient.customer_id, recipient.public_name, {},
    ).to_user_message()
    item = {"item_id": task.task_type, "source": "scheduled_private_notice", "recipient_id": recipient.customer_id}
    if evidence:
        item["action_evidence"] = evidence
    context = {"active_game_visible_summaries": [facts], "customer_visibility_contract": {
        "audience": "private", "private_identities_allowed": False, "message_scope": scope,
        "content_under_review": "review_items[].text",
    }}
    review_budget = TokenBudget(max_calls_per_turn=2)
    rejected_text = None
    for attempt in range(2):
        runtime.trace_recorder.record(trace_id, "table_smoke_message_prompt", {
            "messages": prompt, "task_type": task.task_type, "attempt": attempt + 1,
        })
        raw = runtime.llm_client.complete(prompt, trace_id=trace_id, timeout_seconds=min(20, runtime.llm_timeout_seconds))
        payload = json.loads(str(raw))
        text = payload.get("text") if isinstance(payload, dict) and set(payload) == {"text"} else None
        if not isinstance(text, str) or not 0 < len(text.strip()) <= 100 or customer_visible_text_contract_violations(text):
            raise RuntimeError("table smoke draft failed text contract")
        text = text.strip()
        if text == rejected_text:
            break
        action = AgentAction(goal="原桌烟况核实", objective_status="waiting_user" if question else "completed",
                             reasoning_summary="核对当前烟况事实和私聊收件人", reply_to_user=text)
        review = runtime.action_processor.review_customer_visible_content(
            message=message, trace_id=trace_id, action=action, review_items=[{**item, "text": text}],
            context_payload=context, turn_budget=review_budget, review_scope=task.task_type,
        )
        if review is not None and customer_visible_content_review_approved(review):
            return text
        if attempt or review is None or review.error or review.result.get("needs_human"):
            break
        findings = review.result.get("item_reviews") or ()
        if len(findings) != 1 or findings[0].get("item_id") != task.task_type:
            break
        finding = findings[0]
        suggestion = finding.get("suggested_safe_text", "").strip()
        if (finding.get("approved") is not False or not finding.get("violations") or not 0 < len(suggestion) <= 100
                or suggestion == text or customer_visible_text_contract_violations(suggestion)):
            break
        # 明确拒绝且有不同的可用改写建议，才允许重新生成。旧正文和审查改写都不进入生成或发送。
        rejected_text = text
        prompt = [*prompt, {"role": "user", "content": json.dumps({
            "review_status": "revise_rejected_body",
            "instruction": "按原任务和桌况重写一条可直接发给收件人的私聊正文。只写正文，不抄任务说明，不增加没有证据的动作或结论。",
        }, ensure_ascii=False)}]
    raise RuntimeError("table smoke draft needs approved content review")


def handle_smoke_delivery(runtime, messenger, task, trace_id, *, room_paused=None):
    """仅发送已经审查的正文；重试复用业务键和正文，拒绝未确认的通道结果。"""
    store = runtime.store
    target = verify_smoke_delivery_claim(store, task, room_paused=room_paused)
    if target is None:
        return
    if not runtime.reply_self_review_enabled:
        raise ScheduledTaskDeferred("table_smoke_review_disabled")
    if receipt := _receipt(store, task):
        store.mark_assistant_reply_delivered(task.conversation_id, trace_id=receipt.metadata["trace_id"])
        return
    game, recipient, outcome = target
    context = {"game_updated_at": game.updated_at.isoformat(), "outcome": outcome}
    if evidence := smoke_update_contact_evidence(store, task):
        context["contact_progress"] = evidence
    version = store.conversation_version(task.conversation_id)
    prior = next((turn for turn in reversed(store.recent_turns(task.conversation_id, limit=60))
                  if turn.role == ConversationRole.ASSISTANT
                  and turn.metadata.get("source_message_id") == task.idempotency_key), None)
    # 交付结果未知时保留原正文及业务键。若事实已变，旧正文不能再提交给通道。
    if prior and prior.metadata.get("smoke_delivery_context") != context:
        raise ScheduledTaskDeferred("table_smoke_pending_body_stale", delay_seconds=60)
    text, reply_trace = ((prior.content, prior.trace_id) if prior else
                         (_write_smoke_message(runtime, task, target, trace_id), trace_id))
    with runtime.input_receipt_lock(task.conversation_id):
        current = verify_smoke_delivery_claim(store, task, room_paused=room_paused)
        if current is None:
            return
        if current != target or store.conversation_version(task.conversation_id) != version:
            raise ScheduledTaskDeferred("table_smoke_delivery_context_changed", delay_seconds=5)
        if smoke_update_contact_evidence(store, task) != evidence:
            raise ScheduledTaskDeferred("table_smoke_delivery_context_changed", delay_seconds=5)
        if prior is None:
            store.append_assistant_turn(task.conversation_id, text, reply_trace, metadata={
                "delivery_status": "pending_operator_send", "conversation_version": version,
                "source_message_id": task.idempotency_key, "smoke_delivery_context": context,
            })
        if not store.claim_assistant_reply_delivery(task.conversation_id, trace_id=reply_trace):
            raise ScheduledTaskDeferred("table_smoke_delivery_not_claimed", delay_seconds=5)
    delivery_id = messenger.send_private_message(recipient.external_user_id, text, metadata={
        "trace_id": reply_trace, "draft_id": task.idempotency_key, "message_type": task.task_type,
        "source_message_id": task.idempotency_key, "origin_room_id": task.payload["room_id"],
        "conversation_id": task.conversation_id,
    })
    if not isinstance(delivery_id, str) or not delivery_id or delivery_id.startswith("suppressed:"):
        raise RuntimeError("table smoke delivery was not acknowledged")
    store.register_message_reference(MessageReference(
        message_id=task.idempotency_key, conversation_id=task.conversation_id,
        business_ref_type=task.task_type, business_ref_id=game.game_id, text=text, channel=recipient.channel,
        recipient_id=recipient.customer_id, recipient_name=recipient.public_name,
        metadata={"delivery_id": delivery_id, "trace_id": reply_trace, "delivered_at": now().isoformat(),
                  "request_id": task.payload["request_id"], "outcome": outcome},
    ))
    if delivery_id != task.idempotency_key:
        store.link_message_reference(conversation_id=task.conversation_id, message_id=delivery_id,
                                     source_message_id=task.idempotency_key)
    store.mark_assistant_reply_delivered(task.conversation_id, trace_id=reply_trace)
    runtime.trace_recorder.record(trace_id, "table_smoke_delivery_sent",
                                  {"task_id": task.task_id, "game_id": game.game_id, "delivery_id": delivery_id})
