"""恢复持久化消息引用及业务对象 ID，并生成状态写入约束。"""

from __future__ import annotations

from typing import Any

from ...models import UserMessage
from ...stores import AgentStore
from ..model_context import customer_visible_name
from .sanitization import (
    message_reference_for_context,
    sanitize_quoted_message_metadata_for_context,
)


def resolve_quoted_message_context(
    store: AgentStore,
    message: UserMessage,
    current_message: dict[str, Any],
) -> dict[str, Any] | None:
    """通过 Store 索引恢复 ``MessageReference``、原文和业务对象 ID。

    本函数不加载对应 Game/Invite 的当前状态；可变业务状态仍要通过 Store/工具复查。
    """

    quoted = message.quoted_message
    if quoted is None or not quoted.message_id:
        return None
    group_input = (message.metadata.get("source") == "group" or message.metadata.get("is_room") is True
                   or message.conversation_id.startswith(("group:", "wechaty:room:")))
    if group_input and quoted.conversation_id and quoted.conversation_id != message.conversation_id:
        current_message["quoted_message"] = None
        return None
    resolver = getattr(store, "resolve_message_reference", None)
    if not callable(resolver):
        return None
    reference = resolver(
        conversation_id=quoted.conversation_id or message.conversation_id,
        message_id=quoted.message_id,
    )
    # Store 的平台回执索引可回退到全局消息号；群投影只能读取本会话命中的凭据。
    if reference is None or (group_input and reference.conversation_id != message.conversation_id):
        return None
    reference_payload = message_reference_for_context(reference, store.customers)
    quoted_payload = dict(current_message.get("quoted_message") or quoted.to_dict())
    quoted_payload["business_ref_type"] = quoted_payload.get("business_ref_type") or reference.business_ref_type
    quoted_payload["business_ref_id"] = quoted_payload.get("business_ref_id") or reference.business_ref_id
    quoted_payload["conversation_id"] = quoted_payload.get("conversation_id") or reference.conversation_id
    quoted_payload["text"] = quoted_payload.get("text") or reference.text
    if reference.sender_id:
        quoted_payload["sender_name"] = customer_visible_name(
            store.customers,
            reference.sender_id,
            quoted_payload.get("sender_name") or reference.sender_name,
        )
    quoted_payload["metadata"] = {
        **dict(quoted_payload.get("metadata") or {}),
        "resolved_message_reference": {
            "business_ref_type": reference.business_ref_type,
            "business_ref_id": reference.business_ref_id,
            "channel": reference.channel,
            "recipient_id": reference.recipient_id,
            "recipient_name": customer_visible_name(
                store.customers,
                reference.recipient_id or "",
                reference.recipient_name,
            ),
            "source": reference.metadata.get("source"),
        },
    }
    quoted_payload["metadata"] = sanitize_quoted_message_metadata_for_context(quoted_payload.get("metadata"))
    current_message["quoted_message"] = quoted_payload
    return reference_payload


def build_message_reference_contract(
    message: UserMessage,
    quoted_message_context: dict[str, Any] | None,
) -> tuple[dict[str, Any], str]:
    """生成供 ToolGateway 授权使用的引用合同。

    既未从 Store 解析、也未随 quote 提供 business_ref 的引用只能作为解释线索，不能
    仅凭附近牌局推断接受、拒绝或取消等状态写入。
    """

    quoted_message = message.quoted_message
    quoted_message_present = quoted_message is not None
    has_provided_business_ref = bool(
        quoted_message
        and (
            quoted_message.business_ref_type
            or quoted_message.business_ref_id
        )
    )
    reference_status = "absent"
    if quoted_message_present:
        reference_status = "resolved" if quoted_message_context is not None else "unresolved"
        if quoted_message_context is None and has_provided_business_ref:
            reference_status = "provided_business_ref"
    contract = {
        "primary_binding": "quoted_message" if quoted_message_present else "current_message",
        "quoted_message_present": quoted_message_present,
        "business_reference_status": reference_status,
        "business_reference_resolved": bool(
            quoted_message_context is not None or has_provided_business_ref
        ),
        "interpretation_instruction": (
            "Interpret the current reply against current_message.quoted_message before recent_conversation or active_games."
            if quoted_message_present
            else "Interpret the current reply from current_message, then use recent context only to resolve omissions."
        ),
        "state_write_instruction": (
            "The quote has no authoritative business reference. Do not infer a state-changing acceptance, rejection, "
            "arrival, cancellation, or participant update solely from this short reply plus a nearby active game. "
            "Resolve the business object with a read tool or ask the user before a write."
            if quoted_message_present
            and quoted_message_context is None
            and not has_provided_business_ref
            else "Any state write must still be supported by the current message and authoritative business state."
        ),
    }
    if message.metadata.get("_trusted_forwarded_reference_only") is True:
        contract["forwarded_reference_only"] = True
    return contract, reference_status


__all__ = [
    "build_message_reference_contract",
    "resolve_quoted_message_context",
]
