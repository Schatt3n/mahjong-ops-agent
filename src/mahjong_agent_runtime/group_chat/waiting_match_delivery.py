"""把本人已授权的候补命中交给受控私聊，区分匹配、审查和实际送达。"""

from hashlib import sha256
import json

from ..customer_visible_contract import customer_visible_text_contract_violations, customer_visible_waiting_match_seat_violations
from ..customer_visible_review import CUSTOMER_VISIBLE_CONTENT_REVIEW_TOOL_NAME, customer_visible_content_review_approved
from ..matching import _waiting_demand_context, public_match_game_context, waiting_demand_mismatch_reason, waiting_match_key
from ..models import GameStatus, MessageReference, ScheduledAgentTask, SystemTriggerMessage, WaitingDemandStatus, now
from ..scheduled_tasks import ScheduledTaskDeferred

WAITING_MATCH_NOTICE_TASK_TYPE = "waiting_match_notice"


def _contact(store, demand, room_id):
    """同一私聊会话且仍可主动联系，禁止从一个通道的订阅推导另一账号的收件许可。"""
    policy = store.get_group_room_policy(room_id)
    if policy is None or not policy.managed or not policy.board_enabled or not policy.outbound_enabled:
        raise ScheduledTaskDeferred("waiting_match_room_paused")
    contact = store.get_channel_identity_for_customer(demand.sender_id, channel=policy.channel)
    profile = store.customers.get(demand.sender_id)
    if (contact is not None and contact.is_friend and contact.can_private_message
            and contact.private_conversation_id == demand.conversation_id and not getattr(profile, "no_contact", False)):
        return contact
    return None


def plan_waiting_match_notice(store, demand, game) -> ScheduledAgentTask | None:
    """从候补本人会话和同店已关联房间中选择一条允许主动私聊的精确路线。"""
    rooms = sorted({link.room_id for link in store.game_conversation_links(game_id=game.game_id)})
    for room_id in rooms:
        try:
            contact = _contact(store, demand, room_id)
        except ScheduledTaskDeferred:
            continue
        if contact is not None:
            key = waiting_match_key(demand.demand_id, game.game_id)
            return ScheduledAgentTask(
                task_id=key, task_type=WAITING_MATCH_NOTICE_TASK_TYPE, aggregate_type="waiting_demand",
                aggregate_id=demand.demand_id, conversation_id=demand.conversation_id, subject_id=demand.sender_id,
                subject_name=demand.sender_name, due_at=now(), idempotency_key=key,
                payload={"room_id": room_id, "game_id": game.game_id, "channel": contact.channel},
            )
    return None


def _current_target(store, task):
    """检查需求仍有效、桌仍可搭、本人条件仍匹配，并解析原私聊的精确好友。"""
    demand = store.waiting_demand(task.aggregate_id)
    game = store.games.get(task.payload["game_id"])
    if (demand is None or demand.status != WaitingDemandStatus.MATCHED or demand.expires_at <= now()
            or demand.matched_game_id != task.payload["game_id"] or demand.sender_id != task.subject_id
            or demand.conversation_id != task.conversation_id or game is None
            or game.status not in {GameStatus.FORMING, GameStatus.INVITING} or game.remaining_seats() <= 0
            or game.actual_started_at is not None or game.expires_at is not None and game.expires_at <= now()
            or game.requirement.get("recruitment_mode") == "board_only"
            or waiting_demand_mismatch_reason(demand, game, at=now())):
        return None
    room_id = task.payload["room_id"]
    if not any(link.room_id == room_id for link in store.game_conversation_links(game_id=game.game_id)):
        return None
    contact = _contact(store, demand, room_id)
    if contact is None or contact.channel != task.payload["channel"]:
        return None
    return demand, game, contact


def verify_waiting_match_claim(store, task, *, room_paused=None):
    """模型生成后和桥接实际发出前分别复查，失效的领取不得借用新任务授权。"""
    if room_paused is not None and room_paused(task.payload["room_id"]):
        raise ScheduledTaskDeferred("waiting_match_room_paused")
    target = _current_target(store, task)
    claim = store.scheduled_tasks.get(task.task_id)
    if (target is None or claim is None or task.lease_until is None or task.lease_until <= now()
            or not claim.matches_claim(expected_attempts=task.attempts, expected_lease_until=task.lease_until)):
        raise ScheduledTaskDeferred("waiting_match_claim_or_table_changed", delay_seconds=5)
    return target


def handle_waiting_match_notice(runtime, messenger, task, trace_id: str, *, room_paused=None) -> None:
    """按当前权威桌况生成经审查的通知，只认同一客户的实际桥接回执。"""
    from ..runtime import message_idempotency_key

    store = runtime.store
    prior = store.resolve_message_reference(conversation_id=task.conversation_id, message_id=task.idempotency_key)
    if (prior is not None and prior.business_ref_type == WAITING_MATCH_NOTICE_TASK_TYPE
            and prior.recipient_id == task.subject_id and prior.metadata.get("delivery_id")):
        store.mark_assistant_reply_delivered(task.conversation_id, trace_id=prior.metadata["trace_id"])
        return
    if _current_target(store, task) is None:
        store.release_waiting_demand_match(task.aggregate_id, task.payload["game_id"])
        runtime.trace_recorder.record(trace_id, "waiting_match_notice_skipped", {"task_id": task.task_id})
        return
    demand, game, contact = verify_waiting_match_claim(store, task, room_paused=room_paused)
    facts = public_match_game_context(game)
    fingerprint = sha256(json.dumps(facts, sort_keys=True).encode()).hexdigest()
    payload = {
        "waiting_demand": _waiting_demand_context(demand), "game": facts,
        "response_contract": {
            "must": "告诉顾客出现了符合需求的桌，简短给出玩法、开场、已约时长及必要识别信息，问他打不打。"
                    "可省略缺口，若报缺口以 remaining_seats 为准。",
            "must_not": "不得代报名、说已留位或叫顾客出门。烟况未知时只能说没定。",
        },
    }
    for attempt in range(1, task.attempts + 1):
        trigger = SystemTriggerMessage(
            trigger_id=f"{task.idempotency_key}:{fingerprint}:{attempt}",
            trigger_type="waiting_demand_match_found", conversation_id=task.conversation_id,
            sender_id=contact.customer_id, sender_name=contact.public_name, payload=payload,
        )
        # 桥接可能已送出而回执丢失。同一桌况重试须复用已审正文和稳定发送键。
        result = (runtime.handle_system_trigger(trigger, trace_id=trace_id) if attempt == task.attempts
                  else store.idempotent_message_result(message_idempotency_key(trigger.to_user_message())))
        if result is None or not _approved_notice(result, remaining=facts["remaining_seats"]):
            continue
        with runtime.input_receipt_lock(task.conversation_id):
            _, latest_game, contact = verify_waiting_match_claim(store, task, room_paused=room_paused)
            if public_match_game_context(latest_game) != facts:
                raise ScheduledTaskDeferred("waiting_match_notice_facts_changed", delay_seconds=5)
            if store.claim_assistant_reply_delivery(task.conversation_id, trace_id=result.trace_id):
                break
    else:
        raise RuntimeError("waiting match had no reviewed deliverable notification")
    receipt = messenger.send_private_message(contact.external_user_id, result.final_reply, metadata={
        "trace_id": result.trace_id, "draft_id": task.idempotency_key, "source_message_id": task.idempotency_key,
        "origin_room_id": task.payload["room_id"], "conversation_id": task.conversation_id,
        "message_type": WAITING_MATCH_NOTICE_TASK_TYPE,
    })
    if not receipt or receipt.startswith("suppressed:"):
        raise RuntimeError("waiting match notification was not acknowledged")
    store.register_message_reference(MessageReference(
        message_id=task.idempotency_key, conversation_id=task.conversation_id,
        business_ref_type=WAITING_MATCH_NOTICE_TASK_TYPE, business_ref_id=game.game_id, text=result.final_reply,
        channel=contact.channel, recipient_id=contact.customer_id, recipient_name=contact.public_name,
        metadata={"delivery_id": receipt, "trace_id": result.trace_id},
    ))
    store.mark_assistant_reply_delivered(task.conversation_id, trace_id=result.trace_id)
    runtime.trace_recorder.record(trace_id, "waiting_match_notice_sent", {
        "task_id": task.task_id, "game_id": game.game_id, "demand_id": demand.demand_id, "delivery_id": receipt,
    })


def _approved_notice(result, *, remaining: int) -> bool:
    """必须有明确审查批准及与唯一目标桌相符的可交付正文。"""
    review = next((tool for tool in reversed(result.tool_results)
                   if tool.name == CUSTOMER_VISIBLE_CONTENT_REVIEW_TOOL_NAME), None)
    return (bool(result.final_reply) and result.status in {"completed", "waiting_user"}
            and not customer_visible_text_contract_violations(result.final_reply)
            and not customer_visible_waiting_match_seat_violations(result.final_reply, remaining)
            and review is not None and customer_visible_content_review_approved(review))


def delivered_waiting_game_ids(store, *, conversation_id: str, sender_id: str) -> set[str]:
    """短回话只能绑定本人该私聊确已收到的候补牌局，待发任务不能用来授予占席权限。"""
    return {
        reference.business_ref_id
        for task in store.scheduled_tasks.values()
        if task.task_type == WAITING_MATCH_NOTICE_TASK_TYPE and task.subject_id == sender_id
        and task.conversation_id == conversation_id
        and (reference := store.resolve_message_reference(conversation_id=conversation_id, message_id=task.idempotency_key))
        and reference.business_ref_type == WAITING_MATCH_NOTICE_TASK_TYPE and reference.recipient_id == sender_id
        and reference.metadata.get("delivery_id")
    }
