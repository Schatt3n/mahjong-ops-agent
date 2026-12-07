"""把已办结的本人退席交给获授权的同渠道私聊，单独审查并确认交付。"""

from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path

from ..budget import TokenBudget
from ..customer_visible_contract import customer_visible_text_contract_violations
from ..customer_visible_review import customer_visible_content_review_approved
from ..models import AgentAction, ConversationRole, MessageReference, ScheduledAgentTask, ScheduledTaskStatus, SystemTriggerMessage, now
from ..scheduled_tasks import ScheduledTaskDeferred


TABLE_DEPARTURE_FOLLOW_UP = "table_departure_follow_up"
_PROMPT = Path(__file__).resolve().parents[1] / "prompts" / "table_departure_follow_up.md"
_PURPOSE = "私聊关心本人：刚看到对方退出这桌的群，体谅地问时间、安排或别的原因，给对方不答的空间。"
_BOUNDARY = (
    "口气自然、平和，给对方不答的空间。只问这一件事。"
    "不猜退群原因，不指责，不要求回群、回桌或重新确认报名。"
    "不提席位、补人、他人身份、内部流程或后续承诺。"
)


class TableDepartureFollowUpNeedsOwner(RuntimeError):
    """没有主动私聊的收件或通道授权，把尚未发送的跟进移交店家。"""


def _has_table_group(store, room_id: str, game_id: str) -> bool:
    """只认可独立牌桌群绑定，不能用大厅、看板或私聊关联代替。"""
    return any(link.link_type == "table_group" for link in store.game_conversation_links(game_id=game_id, room_id=room_id))


def _private_contact(store, *, channel: str, customer_id: str, external_user_id: str):
    """严格按退群人原渠道身份解析好友，换绑和免打扰都停止触达。"""
    identity = store.get_channel_identity(channel, external_user_id)
    if (identity is not None and identity.customer_id == customer_id and identity.private_conversation_id
            and identity.is_friend and identity.can_private_message
            and not getattr(store.customers.get(customer_id), "no_contact", False)):
        return identity
    return None


def plan_table_departure_follow_up(
    store, *, room_id: str, game_id: str, customer_id: str, external_user_id: str, channel: str, event_id: str, at: datetime,
    trace_id: str = "",
) -> ScheduledAgentTask | None:
    """成功释放本人席位的事务可以登记一份同桌同人同事件的主动私聊责任。"""
    policy = store.get_group_room_policy(room_id)
    if (not event_id or policy is None or policy.channel != channel or not policy.managed
            or not _has_table_group(store, room_id, game_id)):
        return None
    identity = store.get_channel_identity(channel, external_user_id)
    if identity is None or identity.customer_id != customer_id:
        return None
    contact = _private_contact(store, channel=channel, customer_id=customer_id, external_user_id=external_user_id)
    automatic = bool(contact and policy.outbound_enabled and channel != "agent-wechat" and not room_id.startswith("bridge:"))
    anchor = json.dumps([channel, room_id, game_id, customer_id, external_user_id, event_id], ensure_ascii=False)
    key = f"{TABLE_DEPARTURE_FOLLOW_UP}-{sha256(anchor.encode()).hexdigest()}"
    return ScheduledAgentTask(
        task_id=key, task_type=TABLE_DEPARTURE_FOLLOW_UP, aggregate_type="game", aggregate_id=game_id,
        conversation_id=identity.private_conversation_id, subject_id=customer_id, subject_name=identity.public_name,
        due_at=at, idempotency_key=key, created_at=at, updated_at=at,
        status=ScheduledTaskStatus.PENDING if automatic else ScheduledTaskStatus.NEEDS_OWNER,
        payload={"room_id": room_id, "channel": channel, "external_user_id": external_user_id, "event_id": event_id,
                 "source_trace_id": trace_id},
    )


def verify_table_departure_follow_up_claim(store, task: ScheduledAgentTask, *, room_paused=None):
    """实际发送前重新核对租约、群权限、同一好友和当前本人席位。"""
    clock = now()
    claim = store.scheduled_tasks.get(task.task_id)
    if (claim is None or task.lease_until is None or task.lease_until <= clock
            or not claim.matches_claim(expected_attempts=task.attempts, expected_lease_until=task.lease_until)):
        raise ScheduledTaskDeferred("table_departure_follow_up_claim_changed", delay_seconds=5)
    room_id, channel = task.payload["room_id"], task.payload["channel"]
    policy = store.get_group_room_policy(room_id)
    if policy is None or policy.channel != channel or not _has_table_group(store, room_id, task.aggregate_id):
        return None
    if not policy.managed or not policy.outbound_enabled or (room_paused is not None and room_paused(room_id)):
        raise TableDepartureFollowUpNeedsOwner("table_departure_follow_up_room_paused")
    contact = _private_contact(store, channel=channel, customer_id=task.subject_id,
                               external_user_id=task.payload["external_user_id"])
    game = store.games.get(task.aggregate_id)
    if game is None or any(p.customer_id == task.subject_id and p.status in {"joined", "confirmed"} for p in game.participants):
        return None
    if contact is None or contact.private_conversation_id != task.conversation_id:
        raise TableDepartureFollowUpNeedsOwner("table_departure_follow_up_private_unavailable")
    return contact


def _review_follow_up(runtime, task: ScheduledAgentTask, trace_id: str) -> str:
    """生成和独审只知道本人退出这桌群，不读取原群、人际和其他牌桌。"""
    facts = {"recipient_left_this_table_group": True}
    prompt = [
        {"role": "system", "content": _PROMPT.read_text(encoding="utf-8")},
        {"role": "user", "content": json.dumps(facts)},
    ]
    message = SystemTriggerMessage(task.task_id, task.task_type, task.conversation_id, task.subject_id, "", facts)
    budget = TokenBudget(max_calls_per_turn=2)
    for attempt in range(2):
        runtime.trace_recorder.record(trace_id, "table_departure_follow_up_prompt", {"messages": prompt, "attempt": attempt + 1})
        try:
            raw = runtime.llm_client.complete(prompt, trace_id=trace_id, timeout_seconds=min(20, runtime.llm_timeout_seconds))
        except (RuntimeError, OSError) as exc:
            runtime.trace_recorder.record(trace_id, "table_departure_follow_up_generation_unavailable",
                                          {"error_type": type(exc).__name__, "attempt": attempt + 1}, level="WARN")
            continue
        try:
            payload = json.loads(str(raw))
        except json.JSONDecodeError:
            payload = None
        value = payload.get("text") if isinstance(payload, dict) and set(payload) == {"text"} else None
        text = value.strip() if isinstance(value, str) else ""
        violations = (customer_visible_text_contract_violations(text) if 0 < len(text) <= 100
                      else ["invalid_generated_text_contract"])
        if not violations:
            review = runtime.action_processor.review_customer_visible_content(
                message=message.to_user_message(), trace_id=trace_id,
                action=AgentAction(goal=_PURPOSE, objective_status="waiting_user", reasoning_summary="", reply_to_user=text),
                review_items=[{"item_id": task.task_type, "source": "scheduled_private_notice",
                               "recipient_id": task.subject_id, "text": text}],
                context_payload={"customer_visibility_contract": {
                    "audience": "private", "private_identities_allowed": False, "message_scope": _PURPOSE + _BOUNDARY,
                }},
                turn_budget=budget, review_scope=task.task_type,
            )
            if review is not None and customer_visible_content_review_approved(review):
                return text
            if review is None or review.result.get("needs_human") or review.error:
                break
            violations = sorted({
                *review.result.get("violations", []),
                *(violation for item in review.result.get("item_reviews", []) for violation in item.get("violations", [])),
            })
        if attempt or not violations:
            break
        # 只回灌规则类别，不复制不合规原话、改写建议或新增牌桌资料。
        prompt.append({"role": "user", "content": json.dumps({
            "violations": violations, "instruction": "按原来的私聊范围重新写一句关心和询问，不扩大事实或责任。",
        }, ensure_ascii=False)})
    raise TableDepartureFollowUpNeedsOwner("table_departure_follow_up_no_approved_text")


def handle_table_departure_follow_up(runtime, messenger, task: ScheduledAgentTask, trace_id: str, *, room_paused=None) -> None:
    """只给原退出人发一次私聊，失败重试复用稳定发送键和已审正文。"""
    store = runtime.store
    existing = store.resolve_message_reference(conversation_id=task.conversation_id, message_id=task.idempotency_key)
    if existing is not None:
        if not (existing.business_ref_type == task.task_type and existing.business_ref_id == task.aggregate_id
                and existing.recipient_id == task.subject_id and existing.channel == task.payload["channel"]
                and existing.metadata.get("delivery_id") and existing.metadata.get("trace_id")):
            raise RuntimeError("table departure follow-up receipt conflicts with its task")
        store.mark_assistant_reply_delivered(task.conversation_id, trace_id=existing.metadata["trace_id"])
        return
    recipient = verify_table_departure_follow_up_claim(store, task, room_paused=room_paused)
    if recipient is None:
        runtime.trace_recorder.record(trace_id, "table_departure_follow_up_skipped", {"task_id": task.task_id})
        return
    if not runtime.reply_self_review_enabled:
        raise TableDepartureFollowUpNeedsOwner("table_departure_follow_up_review_disabled")
    version = store.conversation_version(task.conversation_id)
    prior = next((turn for turn in reversed(store.recent_turns(task.conversation_id, limit=60))
                  if turn.role == ConversationRole.ASSISTANT and turn.metadata.get("source_message_id") == task.idempotency_key), None)
    text, reply_trace = (prior.content, prior.trace_id) if prior else (_review_follow_up(runtime, task, trace_id), trace_id)
    if customer_visible_text_contract_violations(text):
        raise RuntimeError("table departure follow-up failed the final text contract")
    with runtime.input_receipt_lock(task.conversation_id):
        latest = verify_table_departure_follow_up_claim(store, task, room_paused=room_paused)
        if latest is None:
            return
        if store.conversation_version(task.conversation_id) != version:
            raise ScheduledTaskDeferred("table_departure_follow_up_conversation_changed", delay_seconds=5)
        if prior is None:
            store.append_assistant_turn(task.conversation_id, text, reply_trace, metadata={
                "delivery_status": "pending_operator_send", "conversation_version": version,
                "source_message_id": task.idempotency_key, "message_type": task.task_type,
            })
        if not store.claim_assistant_reply_delivery(task.conversation_id, trace_id=reply_trace):
            runtime.trace_recorder.record(trace_id, "table_departure_follow_up_skipped", {
                "task_id": task.task_id, "reason": "reply_no_longer_current",
            })
            return
    receipt = messenger.send_private_message(recipient.external_user_id, text, metadata={
        "trace_id": reply_trace, "draft_id": task.idempotency_key, "source_message_id": task.idempotency_key,
        "origin_room_id": task.payload["room_id"], "conversation_id": task.conversation_id, "message_type": task.task_type,
    })
    if not isinstance(receipt, str) or not receipt or receipt.startswith("suppressed:"):
        raise RuntimeError("table departure follow-up delivery was not acknowledged")
    store.register_message_reference(MessageReference(
        message_id=task.idempotency_key, conversation_id=task.conversation_id, business_ref_type=task.task_type,
        business_ref_id=task.aggregate_id, text=text, channel=recipient.channel, recipient_id=recipient.customer_id,
        recipient_name=recipient.public_name, metadata={"delivery_id": receipt, "trace_id": reply_trace},
    ))
    store.mark_assistant_reply_delivered(task.conversation_id, trace_id=reply_trace)
    runtime.trace_recorder.record(trace_id, "table_departure_follow_up_sent", {"task_id": task.task_id, "delivery_id": receipt})
