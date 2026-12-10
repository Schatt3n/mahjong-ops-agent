"""构建sanitization上下文，并执行作用域裁剪与隐私隔离。

"""

from __future__ import annotations

from typing import Any

from ...input_aggregation import aggregate_pending_input_batch
from ...forwarded_reference import FORWARDED_ONLY, FORWARDED_SOURCE, normalize_forwarded_reference, private_reference_account
from ...models import ConversationRole, MessageReference, PendingInputBatchStatus, UserMessage
from ...stores import AgentStore
from ..model_context import customer_visible_name


SAFE_CONTEXT_MESSAGE_METADATA_KEYS = {
    "channel",
    "platform_name",
    "source",
    "message_type",
    "source_message_id",
    "is_room",
    "self_message",
    "has_text",
    "text_source",
    "modalities",
    "media_candidates",
    "visual_observations",
    "raw_observation_summary",
    "media_requires_transcription",
    "media_requires_ocr",
    "transcript_confidence",
    "ocr_confidence",
    "language",
}

SAFE_CONTEXT_QUOTED_METADATA_KEYS = {
    "source",
    "raw_chatusr",
    "platform_message_id",
    "platformMessageId",
    "source_message_id",
    "sourceMessageId",
    "message_type",
    "text_source",
    "channel",
    "resolved_message_reference",
}


def message_reference_for_context(
    reference: MessageReference,
    customers: dict[str, Any],
) -> dict[str, Any]:
    """仅暴露客户可见名称和安全引用元数据。"""

    payload = reference.to_dict()
    payload["sender_name"] = customer_visible_name(customers, reference.sender_id or "", reference.sender_name)
    payload["recipient_name"] = customer_visible_name(
        customers,
        reference.recipient_id or "",
        reference.recipient_name,
    )
    payload["metadata"] = sanitize_quoted_message_metadata_for_context(payload.get("metadata"))
    return payload


def context_text_preview(value: Any, limit: int = 160) -> str:
    text = str(value or "").strip()
    if len(text) <= limit:
        return text
    return text[:limit] + "..."


def sanitize_context_media_candidates(value: Any) -> list[dict[str, Any]]:
    """清洗上下文mediacandidates，移除不允许进入当前边界的字段。"""
    if not isinstance(value, list):
        return []
    sanitized: list[dict[str, Any]] = []
    for item in value[:12]:
        if not isinstance(item, dict):
            continue
        safe_item = {
            "path": context_text_preview(item.get("path"), 160),
            "kind": context_text_preview(item.get("kind"), 40),
            "value_type": context_text_preview(item.get("value_type"), 40),
        }
        text_preview = context_text_preview(item.get("text_preview"), 120)
        if text_preview:
            safe_item["text_preview"] = text_preview
        sanitized.append({key: val for key, val in safe_item.items() if val not in {"", None}})
    return sanitized


def sanitize_context_observation_summary(value: Any) -> dict[str, int]:
    """清洗上下文observation摘要，移除不允许进入当前边界的字段。"""
    if not isinstance(value, dict):
        return {}
    sanitized: dict[str, int] = {}
    for key in ("quote_candidate_count", "media_candidate_count"):
        try:
            sanitized[key] = max(int(value.get(key) or 0), 0)
        except (TypeError, ValueError):
            continue
    return sanitized


def sanitize_message_metadata_for_context(metadata: Any) -> dict[str, Any]:
    """清洗消息metadatafor上下文，移除不允许进入当前边界的字段。"""
    if not isinstance(metadata, dict):
        return {}
    sanitized: dict[str, Any] = {}
    for key, value in metadata.items():
        if key not in SAFE_CONTEXT_MESSAGE_METADATA_KEYS:
            continue
        if key == "modalities":
            if isinstance(value, list):
                sanitized[key] = [
                    context_text_preview(item, 40)
                    for item in value[:12]
                    if str(item or "").strip()
                ]
            continue
        if key == "media_candidates":
            sanitized[key] = sanitize_context_media_candidates(value)
            continue
        if key == "visual_observations":
            if isinstance(value, list):
                sanitized[key] = [
                    {
                        "kind": observation["kind"],
                        "source_message_id": context_text_preview(observation.get("source_message_id"), 512),
                        "description": context_text_preview(observation.get("description"), 512),
                        "visible_text": context_text_preview(observation.get("visible_text"), 512),
                    }
                    for observation in value[-8:]
                    if isinstance(observation, dict) and observation.get("kind") in ("image", "sticker")
                ]
            continue
        if key == "raw_observation_summary":
            sanitized[key] = sanitize_context_observation_summary(value)
            continue
        if isinstance(value, bool) or value is None:
            sanitized[key] = value
        elif isinstance(value, (int, float)):
            sanitized[key] = value
        elif isinstance(value, str):
            sanitized[key] = context_text_preview(value, 160)
    return sanitized


def sanitize_resolved_message_reference_for_context(value: Any) -> dict[str, Any]:
    """清洗resolved消息引用for上下文，移除不允许进入当前边界的字段。"""
    if not isinstance(value, dict):
        return {}
    sanitized: dict[str, Any] = {}
    for key in ("business_ref_type", "business_ref_id", "channel", "recipient_id", "recipient_name", "source"):
        raw_value = value.get(key)
        if raw_value is None:
            sanitized[key] = None
        elif isinstance(raw_value, (int, float, bool)):
            sanitized[key] = raw_value
        else:
            sanitized[key] = context_text_preview(raw_value, 160)
    return sanitized


def sanitize_quoted_message_metadata_for_context(metadata: Any) -> dict[str, Any]:
    """清洗quoted消息metadatafor上下文，移除不允许进入当前边界的字段。"""
    if not isinstance(metadata, dict):
        return {}
    sanitized: dict[str, Any] = {}
    for key, value in metadata.items():
        if key not in SAFE_CONTEXT_QUOTED_METADATA_KEYS:
            continue
        if key == "resolved_message_reference":
            sanitized_reference = sanitize_resolved_message_reference_for_context(value)
            if sanitized_reference:
                sanitized[key] = sanitized_reference
            continue
        if isinstance(value, bool) or value is None:
            sanitized[key] = value
        elif isinstance(value, (int, float)):
            sanitized[key] = value
        elif isinstance(value, str):
            sanitized[key] = context_text_preview(value, 160)
    return sanitized


def sanitize_current_message_for_context(current_message: dict[str, Any]) -> dict[str, Any]:
    """按当前会话投影消息；本轮私聊卡片不加入可复用于历史和引用的元数据清单。"""

    sanitized = dict(current_message)
    metadata = sanitized.get("metadata") or {}
    sanitized["metadata"] = sanitize_message_metadata_for_context(metadata)
    # 仅当前私聊调用附上受控卡片，历史、引用、系统事件沿用原有允许列表。
    if (isinstance(metadata, dict) and type(metadata.get(FORWARDED_ONLY)) is bool
            and private_reference_account(current_message)
            and (reference := normalize_forwarded_reference(metadata.get(FORWARDED_SOURCE))) is not None):
        sanitized["metadata"][FORWARDED_SOURCE] = reference
    quoted_message = sanitized.get("quoted_message")
    if isinstance(quoted_message, dict):
        quoted_payload = dict(quoted_message)
        quoted_payload["metadata"] = sanitize_quoted_message_metadata_for_context(quoted_payload.get("metadata"))
        sanitized["quoted_message"] = quoted_payload
    return sanitized


def project_verified_input_window(store: AgentStore, message: UserMessage) -> dict[str, Any] | None:
    """仅从已接收的同会话当前批次投影少量原始片段，不把调用方元数据直接给模型。"""
    window = message.metadata.get("input_window")
    if not isinstance(window, dict) or type(window.get("quiet_period_elapsed")) is not bool:
        return None
    batch = store.pending_input_batch(message.conversation_id, message.sender_id)
    if (batch is None or batch.status not in {PendingInputBatchStatus.PROCESSING, PendingInputBatchStatus.COMPLETED}
            or (batch.batch_id, batch.version) != (window.get("batch_id"), window.get("batch_version"))):
        return None
    receipt = store.find_conversation_turn(message.conversation_id, message_id=message.message_id)
    if (receipt is None or receipt.role != ConversationRole.USER or receipt.sender_id != message.sender_id
            or not receipt.metadata.get("input_receipt_key") or receipt.metadata.get("input_window") != window):
        return None
    quiet = window["quiet_period_elapsed"]
    aggregate = aggregate_pending_input_batch(batch, quiet_period_elapsed=quiet, trigger="")
    verified = aggregate.metadata["input_window"]
    fragments = verified["fragments"]
    if (batch.decision.get("gate_recovery") or {}).get("route") == "complete_message" and len(fragments) == 1:
        aggregate.message_id = fragments[0]["message_id"]
    if (message.message_id != aggregate.message_id or message.text != aggregate.text
            or message.sent_at != aggregate.sent_at or verified["source_message_ids"] != window.get("source_message_ids")):
        return None
    # 当前消息正文已有完整原话。这里限制分片副本大小，同时说明该批总片数和实际静默状态。
    visible = [{**fragment, "text": context_text_preview(fragment["text"], 512)} for fragment in fragments[-8:]]
    return {"fragment_count": len(fragments), "quiet_period_elapsed": quiet, "fragments": visible}


__all__ = [
    "SAFE_CONTEXT_MESSAGE_METADATA_KEYS",
    "SAFE_CONTEXT_QUOTED_METADATA_KEYS",
    "context_text_preview",
    "message_reference_for_context",
    "project_verified_input_window",
    "sanitize_context_media_candidates",
    "sanitize_context_observation_summary",
    "sanitize_current_message_for_context",
    "sanitize_message_metadata_for_context",
    "sanitize_quoted_message_metadata_for_context",
    "sanitize_resolved_message_reference_for_context",
]
