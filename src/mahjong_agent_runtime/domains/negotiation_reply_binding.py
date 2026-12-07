"""用两类实际送达的协商问题和同一私聊原来话绑定本人答复。"""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

from ..models import ConversationTurn, MessageReference, ScheduledAgentTask

if TYPE_CHECKING:
    from ..stores import AgentStore


def matches_delivered_negotiation_reply(
    store: AgentStore, task: ScheduledAgentTask, receipt: MessageReference,
    source: ConversationTurn, *, at: datetime,
) -> bool:
    """来话只能投一次票；无引用时仅接收本人唯一已送达且有效的待答。"""
    # 两个领域都调用本函数。等领域已加载后再借用各自已有的送达与过期判定。
    from ..late_arrival import (
        LATE_ARRIVAL_QUESTION_TASK_TYPE, late_arrival_delivery_context, late_arrival_delivery_receipt,
    )
    from .table_condition_negotiation import (
        TABLE_CONDITION_QUESTION, table_condition_delivery_context, table_condition_delivery_receipt,
    )

    checks = {
        LATE_ARRIVAL_QUESTION_TASK_TYPE: (late_arrival_delivery_context, late_arrival_delivery_receipt),
        TABLE_CONDITION_QUESTION: (table_condition_delivery_context, table_condition_delivery_receipt),
    }
    other_questions = [
        other for other in store.scheduled_tasks.values()
        if other.task_id != task.task_id and other.task_type in checks
        and other.subject_id == task.subject_id and other.conversation_id == task.conversation_id
    ]
    source_id = source.metadata["source_message_id"]
    if any(other.payload.get("evidence_message_id") == source_id for other in other_questions):
        return False
    quoted = source.metadata.get("input_receipt_quoted_message")
    if isinstance(quoted, dict):
        return (quoted.get("conversation_id") in {None, task.conversation_id}
                and quoted.get("message_id") in {receipt.message_id, receipt.metadata["delivery_id"]})
    for other in other_questions:
        current_context, delivered_receipt = checks[other.task_type]
        # 晚于这条来话才送达的问题，顾客当时没有看到。
        if (not other.payload.get("decision") and delivered_receipt(store, other, at=source.occurred_at)
                and current_context(store, other, at=at)):
            return False
    return True
