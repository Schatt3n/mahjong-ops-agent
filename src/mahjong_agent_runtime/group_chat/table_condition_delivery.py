"""发送逐席协商的问题与结果，以实际私聊回执关联同一份提议。"""

from __future__ import annotations

import json

from ..budget import TokenBudget
from ..customer_visible_contract import customer_visible_text_contract_violations
from ..customer_visible_review import customer_visible_content_review_approved
from ..domains.table_condition_negotiation import (
    TABLE_CONDITION_DELIVERY_TYPES,
    TABLE_CONDITION_QUESTION,
    table_condition_delivery_context,
    table_condition_delivery_receipt,
)
from ..models import AgentAction, ConversationRole, MessageReference, ScheduledAgentTask, SystemTriggerMessage, now
from ..scheduled_tasks import ScheduledTaskDeferred


def verify_table_condition_delivery_claim(store, task: ScheduledAgentTask, *, room_paused=None):
    """每次把正文交给通道前，核对原提议、收件范围和本次任务租约。"""
    at = now()
    target = table_condition_delivery_context(store, task, at=at)
    if target is None:
        return None
    if room_paused is not None and room_paused(task.payload["room_id"]):
        raise ScheduledTaskDeferred("table_condition_delivery_paused")
    current = store.scheduled_tasks.get(task.task_id)
    if (current is None or task.lease_until is None or task.lease_until <= at
            or not current.matches_claim(expected_attempts=task.attempts, expected_lease_until=task.lease_until)):
        raise ScheduledTaskDeferred("table_condition_delivery_claim_changed", delay_seconds=5)
    return target


def _notice_facts(task: ScheduledAgentTask, target) -> dict:
    """只投影可对客的桌况、待商量的变更和结果，绝不投影某位牌友的私聊或身份。"""
    outcome = target["status"]
    facts = {
        "outcome": outcome,
        "current_conditions": target["current_conditions"],
    }
    if task.task_type == TABLE_CONDITION_QUESTION or outcome == "accepted_for_inquiry":
        facts["proposed_conditions"] = target["proposed_conditions"]
    if outcome in {"joined", "accepted_for_inquiry"}:
        facts["remaining_seats"] = target["remaining_seats"]
        facts["seat_reserved"] = outcome == "joined"
    return facts


def _review_notice(runtime, task: ScheduledAgentTask, target, facts: dict, trace_id: str) -> str:
    """由模型按同一份证据拟写短私聊，审查失败时只允许在原范围内重新生成一次。"""
    recipient = target["recipient"]
    outcome = facts["outcome"]
    if task.task_type == TABLE_CONDITION_QUESTION:
        goal = "询问已报名的收件人能否接受同一桌的条件变更"
        guidance = (
            "直接问当前收件人能否接受 proposed_conditions 中列出的每项变更，明确是拟议条件。"
            "必要时用 current_conditions 的原时间或玩法辨认这桌。只问拟改的条件，"
            "不得说已经改了、已经订好或让人出发。不透露谁提出，不说其他人已经同意。"
        )
    elif outcome == "joined":
        goal = "告知原询局人已经完成同桌协商和本人报名"
        guidance = (
            "本人意见和原桌同意已落实，告诉他同桌按当前条件、本人位置已经记上。"
            "有缺口就按 remaining_seats 说清还差几位并请先别出门。"
            "缺口为零只说人齐，开场时点按实际已约的条件说明。不再问要不要加入。"
        )
    elif outcome == "accepted_for_inquiry":
        goal = "告知原询局人同桌接受提议，等本人决定是否参加"
        guidance = (
            "原桌的人接受了 proposed_conditions 中的提议。直接告诉本人并问是否按这套条件加入。"
            "提议仍未写成整桌已定条件，也还未给本人留位或确认开打。"
        )
    elif outcome == "declined":
        goal = "告诉原询局人本次原桌协商没谈拢，询问是否单独组局"
        guidance = (
            "直接说这桌的条件没谈拢，询问要不要按顾客自己的条件另外组一桌。"
            "本条只征询本人意愿，不说已经新建、开始找人、留位或重新调整原桌。也不提是谁不同意。"
        )
    else:
        raise RuntimeError("unsupported table condition delivery outcome")

    guidance += (
        "用麻友平时的微信短句。条件数据只作为事实，别抄内部字段或标识。时间和档位按证据表达，"
        "不推定成局、占房或实际开打，不添加没有安排的后续承诺。"
    )
    generation_facts = facts
    if task.task_type == TABLE_CONDITION_QUESTION:
        # 私聊征询需要辨认牌桌和看清改动。旧开场模式及无关档位不用于说服牌友。
        generation_facts = {**facts, "current_conditions": {
            name: value for name, value in facts["current_conditions"].items() if name in {"game_type", "start_time"}
        }}
    messages = [
        {"role": "system", "content": guidance + "只输出一个 JSON 对象，唯一字段是字符串 text。"},
        {"role": "user", "content": json.dumps(generation_facts, ensure_ascii=False)},
    ]
    trigger = SystemTriggerMessage(
        task.task_id, task.task_type, task.conversation_id, recipient.customer_id, recipient.public_name, {},
    ).to_user_message()
    item = {"item_id": task.task_type, "source": "scheduled_private_notice", "recipient_id": recipient.customer_id}
    review_game = dict(facts)
    if "remaining_seats" in facts:
        game = target["game"]
        seats = game.seat_summary()
        seat_summary = {key: seats[key] for key in ("seats_total", "claimed_seats", "remaining_seats")}
        table = {
            "game_id": game.game_id,
            "planned_start_at": facts["current_conditions"].get("start_time"),
            "game_type": facts["current_conditions"].get("game_type"),
        }
        review_game.update(table, seat_summary=seat_summary)
        item["seat_claim_evidence"] = [{**table, **seat_summary}]
        item["same_table_membership_evidence"] = {
            **table,
            "participation_already_recorded": facts["seat_reserved"],
        }
    review_context = {
        "active_game_visible_summaries": [review_game],
        "customer_visibility_contract": {
            "audience": "private", "private_identities_allowed": False, "message_scope": guidance,
        },
    }
    budget = TokenBudget(max_calls_per_turn=2)
    rejected_text = None
    for attempt in range(2):
        runtime.trace_recorder.record(trace_id, "table_condition_message_prompt", {
            "messages": messages, "task_type": task.task_type, "attempt": attempt + 1,
        })
        raw = runtime.llm_client.complete(messages, trace_id=trace_id, timeout_seconds=min(20, runtime.llm_timeout_seconds))
        payload = json.loads(str(raw))
        text = payload.get("text") if isinstance(payload, dict) and set(payload) == {"text"} else None
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError("table condition notice failed the text contract")
        text = text.strip()
        if violations := customer_visible_text_contract_violations(text):
            runtime.trace_recorder.record(trace_id, "table_condition_message_contract_rejected", {
                "task_type": task.task_type, "attempt": attempt + 1, "violations": sorted(violations),
            }, level="WARN")
            if attempt:
                break
            messages = [*messages, {"role": "user", "content": "上一稿没有通过对客用语检查。只用自然短句和已提供的条件重新写，不写内部字段名或枚举。"}]
            continue
        if text == rejected_text:
            break
        action = AgentAction(goal=goal, objective_status="completed" if outcome == "joined" else "waiting_user",
                             reasoning_summary=goal, reply_to_user=text)
        review = runtime.action_processor.review_customer_visible_content(
            message=trigger, trace_id=trace_id, action=action, review_items=[{**item, "text": text}],
            context_payload=review_context, turn_budget=budget, review_scope=task.task_type,
        )
        if review is not None and customer_visible_content_review_approved(review):
            return text
        if attempt or review is None or not review.called or not review.allowed or review.error:
            break
        result = review.result
        findings = result.get("item_reviews") or ()
        violations = set(result.get("violations") or ())
        if (result.get("needs_human") or result.get("approved") is not False or not violations
                or violations - {"semantic_contradiction", "semantic_fact_loss", "unsupported_action_claim",
                                 "unsupported_conclusion", "unverified_external_action"}
                or len(findings) != 1 or findings[0].get("item_id") != task.task_type
                or findings[0].get("approved") is not False or set(findings[0].get("violations") or ()) != violations):
            break
        # 旧稿与审查拟稿均不回喂。重新写完还要单独受审，提交不合格时保留未发送。
        rejected_text = text
        messages = [*messages, {"role": "user", "content": json.dumps({
            "violations": sorted(violations),
            "instruction": "按原始证据重写。补齐同一提案的关键信息，删掉无证据的结论或动作，只向当前收件人说话。",
        }, ensure_ascii=False)}]
    raise RuntimeError("table condition notice requires independent approval")


def handle_table_condition_delivery(runtime, messenger, task: ScheduledAgentTask, trace_id: str, *, room_paused=None):
    """复用已审正文和幂等键进行实际外发，只有同收件人的真实回执才能证明协商已告知。"""
    store = runtime.store
    target = verify_table_condition_delivery_claim(store, task, room_paused=room_paused)
    if target is None:
        return
    if not runtime.reply_self_review_enabled:
        raise ScheduledTaskDeferred("table_condition_review_disabled")
    existing = store.resolve_message_reference(conversation_id=task.conversation_id, message_id=task.idempotency_key)
    if existing is not None:
        if not table_condition_delivery_receipt(store, task, at=now()) or not existing.metadata.get("trace_id"):
            raise RuntimeError("table condition receipt does not match its proposal and recipient")
        store.mark_assistant_reply_delivered(task.conversation_id, trace_id=existing.metadata["trace_id"])
        return
    recipient = target["recipient"]
    facts = _notice_facts(task, target)
    version = store.conversation_version(task.conversation_id)
    prior = next((turn for turn in reversed(store.recent_turns(task.conversation_id, limit=60))
                  if turn.role == ConversationRole.ASSISTANT
                  and turn.metadata.get("source_message_id") == task.idempotency_key), None)
    # 桥接结果未知时不能用同一发送键替换正文。牌局事实若已变化，旧草稿宁可暂停。
    if prior and prior.metadata.get("table_condition_notice_facts") != facts:
        raise ScheduledTaskDeferred("table_condition_reviewed_body_stale")
    text, reply_trace = ((prior.content, prior.trace_id) if prior else
                         (_review_notice(runtime, task, target, facts, trace_id), trace_id))
    with runtime.input_receipt_lock(task.conversation_id):
        current = verify_table_condition_delivery_claim(store, task, room_paused=room_paused)
        if current is None:
            return
        if current != target or store.conversation_version(task.conversation_id) != version:
            raise ScheduledTaskDeferred("table_condition_delivery_context_changed", delay_seconds=5)
        if prior is None:
            store.append_assistant_turn(task.conversation_id, text, reply_trace, metadata={
                "delivery_status": "pending_operator_send", "conversation_version": version,
                "source_message_id": task.idempotency_key, "table_condition_notice_facts": facts,
            })
        if not store.claim_assistant_reply_delivery(task.conversation_id, trace_id=reply_trace):
            raise ScheduledTaskDeferred("table_condition_delivery_not_claimed", delay_seconds=5)
    delivery_id = messenger.send_private_message(recipient.external_user_id, text, metadata={
        "trace_id": reply_trace, "draft_id": task.idempotency_key, "source_message_id": task.idempotency_key,
        "origin_room_id": task.payload["room_id"], "conversation_id": task.conversation_id,
        "message_type": task.task_type,
    })
    if not isinstance(delivery_id, str) or not delivery_id or delivery_id.startswith("suppressed:"):
        raise RuntimeError("table condition delivery was not acknowledged")
    store.register_message_reference(MessageReference(
        message_id=task.idempotency_key, conversation_id=task.conversation_id, business_ref_type=task.task_type,
        business_ref_id=task.aggregate_id, text=text, channel=recipient.channel,
        recipient_id=recipient.customer_id, recipient_name=recipient.public_name,
        metadata={"delivery_id": delivery_id, "trace_id": reply_trace, "proposal_id": task.payload["proposal_id"]},
    ))
    if delivery_id != task.idempotency_key:
        store.link_message_reference(conversation_id=task.conversation_id, message_id=delivery_id,
                                     source_message_id=task.idempotency_key)
    store.mark_assistant_reply_delivered(task.conversation_id, trace_id=reply_trace)
    runtime.trace_recorder.record(trace_id, "table_condition_delivery_sent", {
        "task_id": task.task_id, "game_id": task.aggregate_id, "delivery_id": delivery_id,
    })
