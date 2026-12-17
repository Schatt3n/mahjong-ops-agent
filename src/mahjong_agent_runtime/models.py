"""定义麻将运营智能体使用的领域对象、消息合同和运行结果数据结构。"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any
from zoneinfo import ZoneInfo


DEFAULT_TZ = ZoneInfo("Asia/Shanghai")
_runtime_clock: ContextVar[Callable[[], datetime] | None] = ContextVar("runtime_clock", default=None)


def now() -> datetime:
    """读取本次执行的业务时钟，默认使用上海时区的系统时间。"""
    clock = _runtime_clock.get()
    if clock is None:
        return datetime.now(DEFAULT_TZ)
    stamp = clock()
    if stamp.tzinfo is None or stamp.utcoffset() is None:
        raise ValueError("runtime clock must return a timezone-aware datetime")
    return stamp.astimezone(DEFAULT_TZ)


@contextmanager
def using_clock(clock: Callable[[], datetime]) -> Iterator[None]:
    """为当前执行上下文注入时钟，调用线程池时由调用方显式传递上下文。"""
    token = _runtime_clock.set(clock)
    try:
        yield
    finally:
        _runtime_clock.reset(token)


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


class ConversationRole(StrEnum):
    """区分对话记录来自用户、助手还是工具执行结果。"""

    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class GameStatus(StrEnum):
    """一场局从组建、邀约到完成或取消的生命周期状态。"""

    FORMING = "forming"
    INVITING = "inviting"
    READY = "ready"
    CANCELLED = "cancelled"
    FINISHED = "finished"


class InviteStatus(StrEnum):
    """候选人邀约从待审批到确认、拒绝或失效的状态。"""

    PENDING_APPROVAL = "pending_approval"
    SENT = "sent"
    CONFIRMED = "confirmed"
    DECLINED = "declined"
    NEGOTIATING = "negotiating"
    NO_REPLY = "no_reply"
    SUPERSEDED = "superseded"


OPEN_INVITE_STATUSES = frozenset(
    {
        InviteStatus.PENDING_APPROVAL,
        InviteStatus.SENT,
        InviteStatus.CONFIRMED,
        InviteStatus.NEGOTIATING,
    }
)


class OutboundDraftStatus(StrEnum):
    """客户可见外发草稿的审批、发送与终止状态。"""

    PENDING_APPROVAL = "pending_approval"
    SENT = "sent"
    CANCELLED = "cancelled"
    SUPERSEDED = "superseded"


class PendingInputBatchStatus(StrEnum):
    """碎片化输入批次在到达主 Agent 之前的生命周期。"""

    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    IGNORED = "ignored"
    FAILED = "failed"


class ScheduledTaskStatus(StrEnum):
    """将重新进入主 Agent 的持久系统事件的生命周期。"""

    PENDING = "pending"
    PROCESSING = "processing"
    NEEDS_OWNER = "needs_owner"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    FAILED = "failed"


class WaitingDemandStatus(StrEnum):
    """客户被动匹配请求的生命周期。"""

    ACTIVE = "active"
    MATCHED = "matched"
    EXPIRED = "expired"
    CANCELLED = "cancelled"


class RecruitmentStatus(StrEnum):
    """牌局是否可主动联系私聊候选人。"""

    SCHEDULED = "scheduled"
    OPEN = "open"
    ACTIVE = "active"
    COMPLETED = "completed"
    CANCELLED = "cancelled"


@dataclass(slots=True)
class QuotedMessageRef:
    """用户消息显式引用的原消息及其可验证业务定位信息。"""

    message_id: str
    sender_id: str | None = None
    sender_name: str | None = None
    text: str = ""
    conversation_id: str | None = None
    business_ref_type: str | None = None
    business_ref_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """转换为只包含可序列化字段的字典表示。"""
        return asdict(self)


@dataclass(slots=True)
class MessageReference:
    """跨任务恢复时使用的持久消息引用，连接原消息与业务对象。"""

    message_id: str
    conversation_id: str
    business_ref_type: str
    business_ref_id: str
    text: str = ""
    channel: str | None = None
    sender_id: str | None = None
    sender_name: str | None = None
    recipient_id: str | None = None
    recipient_name: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=now)

    def to_dict(self) -> dict[str, Any]:
        """转换为只包含可序列化字段的字典表示。"""
        data = asdict(self)
        data["created_at"] = self.created_at.isoformat()
        return data


@dataclass(slots=True)
class UserMessage:
    """进入运行时的规范化用户消息，携带渠道、引用和时间元数据。"""

    conversation_id: str
    sender_id: str
    sender_name: str
    text: str
    message_id: str = field(default_factory=lambda: new_id("msg"))
    sent_at: datetime = field(default_factory=now)
    quoted_message: QuotedMessageRef | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """转换为只包含可序列化字段的字典表示。"""
        data = asdict(self)
        data["sent_at"] = self.sent_at.isoformat()
        data["quoted_message"] = self.quoted_message.to_dict() if self.quoted_message else None
        return data


@dataclass(slots=True)
class SystemTriggerMessage:
    """一个系统发起的持久原因，用于重新进入某个客户会话。

    触发器仅携带目标客户决策所需的事实。它特意不伪装成客户消息，且本身从不授权状态变更。
    """

    trigger_id: str
    trigger_type: str
    conversation_id: str
    sender_id: str
    sender_name: str
    payload: dict[str, Any]
    created_at: datetime = field(default_factory=now)

    def to_dict(self) -> dict[str, Any]:
        """转换为只包含可序列化字段的字典表示。"""
        data = {
            "trigger_id": self.trigger_id,
            "trigger_type": self.trigger_type,
            "conversation_id": self.conversation_id,
            "sender_id": self.sender_id,
            "sender_name": self.sender_name,
            "payload": dict(self.payload),
            "created_at": self.created_at.isoformat(),
        }
        data.update(self.payload)
        return data

    def to_user_message(self) -> UserMessage:
        """将事件适配到现有循环，而不将其标记为仅内部。"""

        return UserMessage(
            conversation_id=self.conversation_id,
            sender_id=self.sender_id,
            sender_name=self.sender_name,
            text="",
            message_id=f"system-trigger:{self.trigger_id}",
            sent_at=self.created_at,
            metadata={
                "input_source": "system_trigger",
                "system_trigger": self.to_dict(),
            },
        )


@dataclass(slots=True)
class WaitingDemand:
    """一个有界请求，可由后续牌局变更匹配。"""

    demand_id: str
    conversation_id: str
    sender_id: str
    sender_name: str
    demand: dict[str, Any]
    expires_at: datetime
    status: WaitingDemandStatus = WaitingDemandStatus.ACTIVE
    created_at: datetime = field(default_factory=now)
    matched_game_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """转换为只包含可序列化字段的字典表示。"""
        return {
            "demand_id": self.demand_id,
            "conversation_id": self.conversation_id,
            "sender_id": self.sender_id,
            "sender_name": self.sender_name,
            "demand": dict(self.demand),
            "status": self.status.value,
            "created_at": self.created_at.isoformat(),
            "expires_at": self.expires_at.isoformat(),
            "matched_game_id": self.matched_game_id,
        }


@dataclass(slots=True)
class PendingInputBatch:
    """等待模型驱动输入边界决策的持久化碎片。

    批次以 ``conversation_id + sender_id`` 为作用域，因此群聊中多人可同时输入而不会混淆未完成的语句。``version`` 在每个新碎片时递增，并作为延迟工作者的乐观并发令牌。
    """

    batch_id: str
    conversation_id: str
    sender_id: str
    sender_name: str
    fragments: list[dict[str, Any]] = field(default_factory=list)
    version: int = 1
    status: PendingInputBatchStatus = PendingInputBatchStatus.PENDING
    quiet_deadline: datetime = field(default_factory=now)
    source_channel: str = ""
    decision: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=now)
    updated_at: datetime = field(default_factory=now)

    @property
    def batch_key(self) -> str:
        return f"{self.conversation_id}\x1f{self.sender_id}"

    def to_dict(self) -> dict[str, Any]:
        """转换为只包含可序列化字段的字典表示。"""
        return {
            "batch_id": self.batch_id,
            "batch_key": self.batch_key,
            "conversation_id": self.conversation_id,
            "sender_id": self.sender_id,
            "sender_name": self.sender_name,
            "fragments": [dict(item) for item in self.fragments],
            "version": self.version,
            "status": self.status.value,
            "quiet_deadline": self.quiet_deadline.isoformat(),
            "source_channel": self.source_channel,
            "decision": dict(self.decision),
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
        }


@dataclass(slots=True)
class ScheduledAgentTask:
    """用于未来 Agent 工作的持久、基于租约的触发器。

    该任务存储应唤醒的时间及重评估聚合。普通复查由主Agent判断；个人截止保存已授权
    的条件责任，到期仍须在人数事务内重读成局状态，不能存入无条件的预计算动作。
    attempts与lease_until组成一次领取凭证；完成、失败和延期均须核对，旧worker不能改写新领取。
    权限暂停的pending任务可保留lease_until作为下次领取的唯一性水位，只有processing拥有执行租约。
    """

    task_id: str
    task_type: str
    aggregate_type: str
    aggregate_id: str
    conversation_id: str
    subject_id: str
    subject_name: str
    due_at: datetime
    idempotency_key: str
    payload: dict[str, Any] = field(default_factory=dict)
    status: ScheduledTaskStatus = ScheduledTaskStatus.PENDING
    attempts: int = 0
    lease_until: datetime | None = None
    last_error: str = ""
    created_at: datetime = field(default_factory=now)
    updated_at: datetime = field(default_factory=now)
    completed_at: datetime | None = None

    def matches_claim(self, *, expected_attempts: int, expected_lease_until: datetime) -> bool:
        """只认可当前处理代次的完整领取凭证，不允许仅凭task_id结束或改写任务。"""
        return (
            self.status == ScheduledTaskStatus.PROCESSING
            and type(expected_attempts) is int
            and self.attempts == expected_attempts
            and isinstance(expected_lease_until, datetime)
            and self.lease_until == expected_lease_until
        )

    def apply_owner_handoff(
        self, *, trace_id: str, reason: str, expected_attempts: int, expected_lease_until: datetime,
    ) -> StateTransition | None:
        """仅从当前有效领取移交店家，让旧领取和调度都不能继续外发。"""
        stamp = now()
        if not self.matches_claim(
            expected_attempts=expected_attempts, expected_lease_until=expected_lease_until,
        ) or expected_lease_until <= stamp:
            return None
        self.status = ScheduledTaskStatus.NEEDS_OWNER
        self.last_error = reason
        self.lease_until = None
        self.updated_at = stamp
        return StateTransition("scheduled_agent_task", self.task_id, "processing", self.status.value,
                               "scheduled_agent_task_handed_to_owner", trace_id)

    def apply_owner_acknowledgement(self, *, trace_id: str) -> StateTransition | None:
        """确认店家接手是内部事项结算，客户消息的发送状态由桥接回执另行证明。"""
        if self.status not in {ScheduledTaskStatus.NEEDS_OWNER, ScheduledTaskStatus.FAILED}:
            return None
        previous = self.status.value
        self.status = ScheduledTaskStatus.COMPLETED
        self.updated_at = self.completed_at = now()
        return StateTransition("scheduled_agent_task", self.task_id, previous, self.status.value,
                               "scheduled_agent_task_owner_acknowledged", trace_id)

    def to_dict(self) -> dict[str, Any]:
        """转换为只包含可序列化字段的字典表示。"""
        return {
            "task_id": self.task_id,
            "task_type": self.task_type,
            "aggregate_type": self.aggregate_type,
            "aggregate_id": self.aggregate_id,
            "conversation_id": self.conversation_id,
            "subject_id": self.subject_id,
            "subject_name": self.subject_name,
            "due_at": self.due_at.isoformat(),
            "idempotency_key": self.idempotency_key,
            "payload": dict(self.payload),
            "status": self.status.value,
            "attempts": self.attempts,
            "lease_until": self.lease_until.isoformat() if self.lease_until else None,
            "last_error": self.last_error,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
        }


@dataclass(slots=True)
class ConversationTurn:
    """单轮持久化对话记录，供上下文回放、任务隔离和摘要使用。"""

    role: ConversationRole
    content: str
    trace_id: str
    sender_id: str | None = None
    sender_name: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    occurred_at: datetime = field(default_factory=now)

    def to_dict(self) -> dict[str, Any]:
        """转换为只包含可序列化字段的字典表示。"""
        return {
            "role": self.role.value,
            "content": self.content,
            "trace_id": self.trace_id,
            "sender_id": self.sender_id,
            "sender_name": self.sender_name,
            "metadata": dict(self.metadata),
            "occurred_at": self.occurred_at.isoformat(),
        }


@dataclass(slots=True)
class ConversationCheckpoint:
    """压缩历史对话后保留的结构化任务事实、待办和来源。"""

    conversation_id: str
    summary: str
    facts: dict[str, Any] = field(default_factory=dict)
    open_questions: list[str] = field(default_factory=list)
    task_context_id: str | None = None
    source_trace_id: str | None = None
    updated_at: datetime = field(default_factory=now)

    def to_dict(self) -> dict[str, Any]:
        """转换为只包含可序列化字段的字典表示。"""
        return {
            "conversation_id": self.conversation_id,
            "summary": self.summary,
            "facts": dict(self.facts),
            "open_questions": list(self.open_questions),
            "task_context_id": self.task_context_id,
            "source_trace_id": self.source_trace_id,
            "updated_at": self.updated_at.isoformat(),
        }


@dataclass(slots=True)
class ConversationTaskContext:
    """稳定通道会话中的一个有界业务片段。

    ``conversation_id`` 标识微信/私聊/群聊路由渠道，可长期存在。``task_context_id`` 标识一个临时操作目标，例如一场早间牌局或独立的下午牌局。
    """

    task_context_id: str
    conversation_id: str
    customer_id: str
    status: str = "active"
    reset_reason: str = "first_message"
    previous_task_context_id: str | None = None
    source_trace_id: str | None = None
    started_at: datetime = field(default_factory=now)
    updated_at: datetime = field(default_factory=now)
    closed_at: datetime | None = None

    def to_dict(self) -> dict[str, Any]:
        """转换为只包含可序列化字段的字典表示。"""
        return {
            "task_context_id": self.task_context_id,
            "conversation_id": self.conversation_id,
            "customer_id": self.customer_id,
            "status": self.status,
            "reset_reason": self.reset_reason,
            "previous_task_context_id": self.previous_task_context_id,
            "source_trace_id": self.source_trace_id,
            "started_at": self.started_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "closed_at": self.closed_at.isoformat() if self.closed_at else None,
        }


@dataclass(slots=True)
class CustomerProfile:
    """可跨会话复用的客户偏好、行为统计和触达状态。"""

    customer_id: str
    display_name: str
    public_name: str | None = None
    private_remark: str = ""
    gender: str | None = None
    preferred_games: list[str] = field(default_factory=list)
    preferred_stakes: list[str] = field(default_factory=list)
    preferred_time_tags: list[str] = field(default_factory=list)
    profile_facts: list[str] = field(default_factory=list)
    smoke_preference: str | None = None
    usual_party_size: int | None = None
    is_test_profile: bool = False
    response_score: float = 0.5
    fatigue_score: float = 0.0
    no_contact: bool = False
    notes: str = ""
    # 数据域隔离与客户池标签：private_only 表示老板私人联系人，严禁 Agent 检索与外发。
    contact_scope: str = "mahjong_pool"
    contact_tags: list[str] = field(default_factory=list)
    # 近期有效打牌条件限制（带 TTL，只保存结构化客观条件，绝不存私聊原文）。
    recent_session_constraints: list[dict[str, Any]] = field(default_factory=list)

    def visible_name(self) -> str:
        return str(self.public_name or self.display_name or self.customer_id)

    def to_dict(self) -> dict[str, Any]:
        """转换为只包含可序列化字段的字典表示。"""
        return asdict(self)

    def to_model_context(self) -> dict[str, Any]:
        private_fields = []
        if self.private_remark:
            private_fields.append("private_remark")
        if self.notes:
            private_fields.append("notes")
        context = {
            "customer_id": self.customer_id,
            "display_name": self.visible_name(),
            "public_name": self.visible_name(),
            "gender": self.gender,
            "preferred_games": list(self.preferred_games),
            "preferred_stakes": list(self.preferred_stakes),
            "preferred_time_tags": list(self.preferred_time_tags),
            "profile_facts": list(self.profile_facts),
            "smoke_preference": self.smoke_preference,
            "response_score": self.response_score,
            "fatigue_score": self.fatigue_score,
            "no_contact": self.no_contact,
            "private_fields_omitted": private_fields,
        }
        if self.usual_party_size is not None:
            context["usual_party_size"] = self.usual_party_size
        return context


@dataclass(slots=True)
class CustomerRelationship:
    """两位客户之间的同桌历史以及明确的关系约束。"""

    customer_a_id: str
    customer_b_id: str
    played_together_count: int = 0
    avoid_playing: bool = False
    notes: str = ""
    # 记录明确主动提出“不想和对方一起打”的客户 ID（可单向或双向）。
    # 为空时表示历史无向记录，按隐私优先保守处理，不主动对外披露。
    avoid_initiated_by_customer_ids: list[str] = field(default_factory=list)
    updated_at: datetime = field(default_factory=now)

    def to_dict(self) -> dict[str, Any]:
        """转换为只包含可序列化字段的字典表示。"""
        data = asdict(self)
        data["updated_at"] = self.updated_at.isoformat()
        return data


@dataclass(slots=True)
class TaskMemory:
    """仅在当前业务任务有效的事实、约束和执行进度记忆。"""

    memory_id: str
    conversation_id: str
    customer_id: str
    memory_type: str
    field: str
    value: Any
    target_customer_id: str | None = None
    evidence: str = ""
    confidence: float = 0.0
    risk_level: str = "medium"
    scope: str = "current_task"
    status: str = "active"
    source_trace_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=now)
    updated_at: datetime = field(default_factory=now)

    def to_dict(self) -> dict[str, Any]:
        """转换为只包含可序列化字段的字典表示。"""
        data = asdict(self)
        data["created_at"] = self.created_at.isoformat()
        data["updated_at"] = self.updated_at.isoformat()
        return data


@dataclass(slots=True)
class PendingMemoryCandidate:
    """从对话抽取、等待校验后写入长期画像的候选事实。"""

    candidate_id: str
    conversation_id: str
    customer_id: str
    memory_type: str
    field: str
    value: Any
    operation: str = "set"
    target_customer_id: str | None = None
    evidence: str = ""
    confidence: float = 0.0
    risk_level: str = "medium"
    scope: str = "long_term"
    status: str = "pending_review"
    source_trace_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=now)
    updated_at: datetime = field(default_factory=now)

    def to_dict(self) -> dict[str, Any]:
        """转换为只包含可序列化字段的字典表示。"""
        data = asdict(self)
        data["created_at"] = self.created_at.isoformat()
        data["updated_at"] = self.updated_at.isoformat()
        return data


@dataclass(slots=True)
class CustomerMemoryFact:
    """按单个熟客隔离的原子化长期记忆事实（L2 核心卡 / L3 长期事件事实库）。

    不变量：
    - 严格按 ``customer_id`` 强隔离，任何查询都不得返回其他客户的记忆；
    - 权威分级为 ``owner_confirmed > customer > agent``，用于防止前后口径打架；
    - 临时近况/约定携带 ``expires_at``，到期自动失效；被新事实更新时标 ``superseded`` 并记录 ``superseded_by``。
    """

    fact_id: str
    customer_id: str
    tier: str  # core | episodic
    category: str  # preference | status | commitment | owner_statement | background
    content: str
    source_role: str = "customer"  # owner_confirmed | customer | agent
    source_message_id: str = ""
    valid_from: str = ""
    expires_at: datetime | None = None
    status: str = "active"  # active | superseded | expired
    superseded_by: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=now)
    updated_at: datetime = field(default_factory=now)

    def is_expired_at(self, current: datetime | None = None) -> bool:
        """判断本条记忆在给定时间点是否已过期。"""
        if self.status == "expired":
            return True
        if self.expires_at is None:
            return False
        ref = current or now()
        return self.expires_at <= ref

    def to_dict(self) -> dict[str, Any]:
        """转换为可序列化字典表示。"""
        return {
            "fact_id": self.fact_id,
            "customer_id": self.customer_id,
            "tier": self.tier,
            "category": self.category,
            "content": self.content,
            "source_role": self.source_role,
            "source_message_id": self.source_message_id,
            "valid_from": self.valid_from,
            "expires_at": self.expires_at.isoformat() if self.expires_at is not None else None,
            "status": self.status,
            "superseded_by": self.superseded_by,
            "metadata": dict(self.metadata),
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
        }


@dataclass(slots=True)
class GameParticipant:
    """局中的一个席位承诺，独立记录联系人、人数和确认状态。"""

    customer_id: str
    display_name: str
    status: str = "joined"
    source: str = "participant"
    seat_count: int = 1
    party_id: str | None = None
    known_member_ids: list[str] = field(default_factory=list)
    anonymous_seat_count: int = 0
    joined_at: datetime = field(default_factory=now)
    # 登记联系人由Store写入；客户独立答复后接管本人座位，模型不能自授代办权。
    registered_by_customer_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """转换为只包含可序列化字段的字典表示。"""
        data = asdict(self)
        data["joined_at"] = self.joined_at.isoformat()
        return data


@dataclass(slots=True)
class Party:
    """一个联系人代表的同行小组及其占用席位数量。"""

    party_id: str
    contact_id: str
    contact_name: str
    seat_count: int = 1
    known_member_ids: list[str] = field(default_factory=list)
    anonymous_seat_count: int = 0
    status: str = "joined"
    source: str = "requester"

    def to_dict(self) -> dict[str, Any]:
        """转换为只包含可序列化字段的字典表示。"""
        return asdict(self)


@dataclass(slots=True)
class Game:
    """组局聚合根，维护需求、参与者、生命周期和招募窗口。

    麻将馆场景中组织者始终是门店（老板），所有顾客均以 ``participants`` 表示，
    不设顾客侧 ``organizer_id``；席位、避嫌、通知与散局权限统一按在席参与者判定。
    """

    game_id: str
    conversation_id: str
    requirement: dict[str, Any]
    status: GameStatus = GameStatus.FORMING
    participants: list[GameParticipant] = field(default_factory=list)
    parties: list[Party] = field(default_factory=list)
    seats_total: int = 4
    planned_start_at: datetime | None = None
    planned_end_at: datetime | None = None
    expires_at: datetime | None = None
    recruitment_opens_at: datetime | None = None
    recruitment_status: RecruitmentStatus = RecruitmentStatus.OPEN
    closed_reason: str = ""
    created_at: datetime = field(default_factory=now)
    updated_at: datetime = field(default_factory=now)
    # 根方案使用None；备选保存根game_id，属于同一需求而非另一条客户会话。
    option_root_game_id: str | None = None
    actual_started_at: datetime | None = None
    expected_play_end_at: datetime | None = None
    actual_ended_at: datetime | None = None
    actual_attendee_ids: tuple[str, ...] = ()
    play_reservation_id: str | None = None
    # 仅供后端核对建局时的委托任务，随牌局持久化，不授予席位权限或进入工具投影。
    creation_task_context_id: str | None = None

    @property
    def is_playing(self) -> bool:
        """权威开局记录尚未办结时为真，席位已确认的 READY 状态无需变更。"""
        return self.actual_started_at is not None and self.actual_ended_at is None

    def __post_init__(self) -> None:
        """完成数据类初始化后的依赖组装和不变量校验。"""
        if not self.parties:
            self.parties = parties_from_participants(self.participants)

    def active_participants(self) -> list[GameParticipant]:
        """返回当前仍在席（joined/confirmed）的参与者列表。"""
        return [item for item in self.participants if item.status in {"joined", "confirmed"}]

    def active_participant_ids(self) -> set[str]:
        """返回当前仍在席的所有已知客户 ID（含同行已知成员）。"""
        ids: set[str] = set()
        for item in self.active_participants():
            if str(item.customer_id or "").strip():
                ids.add(str(item.customer_id).strip())
            for member_id in item.known_member_ids or []:
                if str(member_id or "").strip():
                    ids.add(str(member_id).strip())
        return ids

    def has_active_participant(self, customer_id: str) -> bool:
        """判断指定客户当前是否为本局在席参与者。"""
        target = str(customer_id or "").strip()
        return bool(target) and target in self.active_participant_ids()

    def primary_participant(self) -> GameParticipant | None:
        """返回首位在席参与者；若当前无在席者则回退首位历史参与者，空桌返回 None。"""
        active = self.active_participants()
        if active:
            return active[0]
        return self.participants[0] if self.participants else None

    def remaining_seats(self) -> int:
        confirmed = sum(
            max(1, int(item.seat_count))
            for item in self.participants
            if item.status in {"joined", "confirmed"}
        )
        return max(0, self.seats_total - confirmed)

    def seat_claims(self) -> list[dict[str, Any]]:
        return [
            {
                "party_id": item.party_id or f"party_{item.customer_id}",
                "contact_id": item.customer_id,
                "contact_name": item.display_name,
                "seat_count": max(1, int(item.seat_count)),
                "known_member_ids": list(item.known_member_ids or [item.customer_id]),
                "anonymous_seat_count": max(0, int(item.anonymous_seat_count)),
                "status": item.status,
                "source": item.source,
            }
            for item in self.participants
            if item.status in {"joined", "confirmed"}
        ]

    def seat_summary(self) -> dict[str, Any]:
        claimed = sum(item["seat_count"] for item in self.seat_claims())
        active_parties = [item for item in self.parties if item.status in {"joined", "confirmed"}]
        return {
            "seats_total": self.seats_total,
            "claimed_seats": claimed,
            "remaining_seats": max(0, self.seats_total - claimed),
            "party_count": len(active_parties),
            "known_contact_count": len({item.contact_id for item in active_parties if item.contact_id}),
            "anonymous_seat_count": sum(max(0, int(item.anonymous_seat_count)) for item in active_parties),
        }

    def to_dict(self) -> dict[str, Any]:
        """转换为只包含可序列化字段的字典表示。"""
        data = {
            "game_id": self.game_id,
            "option_root_game_id": self.option_root_game_id,
            "conversation_id": self.conversation_id,
            "requirement": dict(self.requirement),
            "status": self.status.value,
            "participants": [item.to_dict() for item in self.participants],
            "parties": [item.to_dict() for item in self.parties],
            "seat_claims": self.seat_claims(),
            "seat_summary": self.seat_summary(),
            "seats_total": self.seats_total,
            "remaining_seats": self.remaining_seats(),
            "planned_start_at": self.planned_start_at.isoformat() if self.planned_start_at else None,
            "planned_end_at": self.planned_end_at.isoformat() if self.planned_end_at else None,
            "expires_at": self.expires_at.isoformat() if self.expires_at else None,
            "recruitment_opens_at": self.recruitment_opens_at.isoformat() if self.recruitment_opens_at else None,
            "recruitment_status": self.recruitment_status.value,
            "closed_reason": self.closed_reason,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
        }
        if self.actual_started_at is not None:
            data.update(
                actual_started_at=self.actual_started_at.isoformat(),
                expected_play_end_at=self.expected_play_end_at.isoformat() if self.expected_play_end_at else None,
                actual_ended_at=self.actual_ended_at.isoformat() if self.actual_ended_at else None,
                actual_attendee_ids=list(self.actual_attendee_ids),
                play_reservation_id=self.play_reservation_id,
            )
        return data


def parties_from_participants(participants: list[GameParticipant]) -> list[Party]:
    parties: list[Party] = []
    seen: set[str] = set()
    for participant in participants:
        party_id = participant.party_id or f"party_{participant.customer_id}"
        if party_id in seen:
            continue
        seen.add(party_id)
        known_member_ids = list(participant.known_member_ids or [participant.customer_id])
        seat_count = max(1, int(participant.seat_count))
        parties.append(
            Party(
                party_id=party_id,
                contact_id=participant.customer_id,
                contact_name=participant.display_name,
                seat_count=seat_count,
                known_member_ids=known_member_ids,
                anonymous_seat_count=max(0, int(participant.anonymous_seat_count or max(0, seat_count - len(known_member_ids)))),
                status=participant.status,
                source=participant.source,
            )
        )
    return parties


@dataclass(slots=True)
class InviteDraft:
    """面向单个候选人的邀约草稿及其业务处理状态。"""

    draft_id: str
    game_id: str
    customer_id: str
    display_name: str
    message_text: str
    status: InviteStatus = InviteStatus.PENDING_APPROVAL
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=now)
    updated_at: datetime = field(default_factory=now)

    def to_dict(self) -> dict[str, Any]:
        """转换为只包含可序列化字段的字典表示。"""
        return {
            "draft_id": self.draft_id,
            "game_id": self.game_id,
            "customer_id": self.customer_id,
            "display_name": self.display_name,
            "message_text": self.message_text,
            "status": self.status.value,
            "metadata": dict(self.metadata),
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
        }


@dataclass(slots=True)
class OutboundMessageDraft:
    """跨渠道客户可见消息的审批、审查和发送记录。"""

    draft_id: str
    conversation_id: str
    recipient_id: str
    recipient_name: str
    channel: str
    message_text: str
    purpose: str
    status: OutboundDraftStatus = OutboundDraftStatus.PENDING_APPROVAL
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=now)
    updated_at: datetime = field(default_factory=now)

    def to_dict(self) -> dict[str, Any]:
        """转换为只包含可序列化字段的字典表示。"""
        return {
            "draft_id": self.draft_id,
            "conversation_id": self.conversation_id,
            "recipient_id": self.recipient_id,
            "recipient_name": self.recipient_name,
            "channel": self.channel,
            "message_text": self.message_text,
            "purpose": self.purpose,
            "status": self.status.value,
            "metadata": dict(self.metadata),
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
        }


@dataclass(slots=True)
class RoomReservation:
    """确定性的包间占用；只有店家为同局显式分配才记录可对参加者说的房名。"""

    reservation_id: str
    room_id: str
    conversation_id: str
    game_id: str | None
    start_at: datetime
    end_at: datetime
    status: str = "held"
    source_trace_id: str | None = None
    created_at: datetime = field(default_factory=now)
    updated_at: datetime = field(default_factory=now)
    public_room_label: str | None = None
    smoked_during_session: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        """转换为只包含可序列化字段的字典表示。"""
        data = asdict(self)
        if self.public_room_label is None:
            data.pop("public_room_label")
        if self.smoked_during_session is None:
            data.pop("smoked_during_session")
        data["start_at"] = self.start_at.isoformat()
        data["end_at"] = self.end_at.isoformat()
        data["created_at"] = self.created_at.isoformat()
        data["updated_at"] = self.updated_at.isoformat()
        return data


@dataclass(slots=True)
class StateTransition:
    """一次合法状态迁移及其追踪标识和审计原因。"""

    entity_type: str
    entity_id: str
    from_status: str | None
    to_status: str
    reason: str
    trace_id: str
    occurred_at: datetime = field(default_factory=now)

    def to_dict(self) -> dict[str, Any]:
        """转换为只包含可序列化字段的字典表示。"""
        return {
            "entity_type": self.entity_type,
            "entity_id": self.entity_id,
            "from_status": self.from_status,
            "to_status": self.to_status,
            "reason": self.reason,
            "trace_id": self.trace_id,
            "occurred_at": self.occurred_at.isoformat(),
        }


@dataclass(slots=True)
class ToolCall:
    """模型提出的结构化工具调用请求，不直接代表后端已授权执行。"""

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    reason: str = ""
    idempotency_key: str | None = None
    call_id: str | None = None
    depends_on: list[str] | None = None

    def to_dict(self) -> dict[str, Any]:
        """转换为只包含可序列化字段的字典表示。"""
        return asdict(self)


@dataclass(slots=True)
class ToolResult:
    """工具网关回喂主模型的执行结果、错误和状态变化。"""

    name: str
    called: bool
    allowed: bool
    call_id: str | None = None
    result: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    idempotency_key: str | None = None
    deduplicated: bool = False
    state_transitions: list[StateTransition] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """转换为只包含可序列化字段的字典表示。"""
        return {
            "name": self.name,
            "called": self.called,
            "allowed": self.allowed,
            "call_id": self.call_id,
            "result": dict(self.result),
            "error": self.error,
            "idempotency_key": self.idempotency_key,
            "deduplicated": self.deduplicated,
            "state_transitions": [item.to_dict() for item in self.state_transitions],
        }


@dataclass(slots=True)
class AgentSelfAssessment:
    """可选模型诊断，判断当前循环是否仍在推进。"""

    progress: str
    should_escalate: bool = False

    def to_dict(self) -> dict[str, Any]:
        """转换为只包含可序列化字段的字典表示。"""
        return {
            "progress": self.progress,
            "should_escalate": self.should_escalate,
        }


@dataclass(slots=True)
class AgentAction:
    """模型一轮决策的合同化结果，包含目标、计划、回复或工具请求。"""

    goal: str
    objective_status: str
    reasoning_summary: str
    objective_state: dict[str, Any] = field(default_factory=dict)
    objective_plan: list[dict[str, Any]] = field(default_factory=list)
    plan_revision_reason: str = ""
    reply_to_user: str = ""
    reply_bubbles: list[str] = field(default_factory=list)
    quote_ref: str = ""
    sticker_id: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    needs_human: bool = False
    stop_reason: dict[str, Any] = field(default_factory=dict)
    self_assessment: AgentSelfAssessment | None = None
    badcase: dict[str, Any] | None = None
    response_mode: str = "reply"
    silence_reason: str = ""

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "AgentAction":
        calls: list[ToolCall] = []
        for raw in payload.get("tool_calls") or []:
            if not isinstance(raw, dict):
                continue
            calls.append(
                ToolCall(
                    name=str(raw.get("name") or ""),
                    arguments=dict(raw.get("arguments") or {}) if isinstance(raw.get("arguments"), dict) else {},
                    reason=str(raw.get("reason") or ""),
                    idempotency_key=(
                        str(raw.get("idempotency_key"))
                        if raw.get("idempotency_key") not in {None, ""}
                        else None
                    ),
                    call_id=(str(raw.get("call_id")) if raw.get("call_id") not in {None, ""} else None),
                    depends_on=(
                        [str(item) for item in raw.get("depends_on") or []]
                        if isinstance(raw.get("depends_on"), list)
                        else None
                    ),
                )
            )
        badcase = payload.get("badcase") if isinstance(payload.get("badcase"), dict) else None
        raw_self_assessment = payload.get("self_assessment")
        self_assessment = (
            AgentSelfAssessment(
                progress=str(raw_self_assessment.get("progress") or ""),
                should_escalate=bool(raw_self_assessment.get("should_escalate")),
            )
            if isinstance(raw_self_assessment, dict)
            else None
        )
        return cls(
            goal=str(payload.get("goal") or ""),
            objective_status=str(payload.get("objective_status") or "unknown"),
            reasoning_summary=str(payload.get("reasoning_summary") or ""),
            objective_state=dict(payload.get("objective_state") or {}) if isinstance(payload.get("objective_state"), dict) else {},
            objective_plan=[
                dict(item)
                for item in payload.get("objective_plan") or []
                if isinstance(item, dict)
            ],
            plan_revision_reason=str(payload.get("plan_revision_reason") or ""),
            reply_to_user=str(payload.get("reply_to_user") or ""),
            reply_bubbles=[
                item.strip()
                for item in (payload.get("reply_bubbles") or [])
                if isinstance(item, str) and item.strip()
            ] if isinstance(payload.get("reply_bubbles"), list) else [],
            quote_ref=str(payload.get("quote_ref") or "").strip() if isinstance(payload.get("quote_ref"), str) else "",
            sticker_id=str(payload.get("sticker_id") or "").strip() if isinstance(payload.get("sticker_id"), str) else "",
            response_mode=str(payload.get("response_mode") or "reply"),
            silence_reason=str(payload.get("silence_reason") or ""),
            tool_calls=calls,
            needs_human=bool(payload.get("needs_human")),
            stop_reason=dict(payload.get("stop_reason") or {}) if isinstance(payload.get("stop_reason"), dict) else {},
            self_assessment=self_assessment,
            badcase=badcase,
        )

    def to_dict(self) -> dict[str, Any]:
        """转换为只包含可序列化字段的字典表示。"""
        payload = {
            "goal": self.goal,
            "objective_status": self.objective_status,
            "reasoning_summary": self.reasoning_summary,
            "objective_state": dict(self.objective_state),
            "objective_plan": [dict(item) for item in self.objective_plan],
            "plan_revision_reason": self.plan_revision_reason,
            "reply_to_user": self.reply_to_user,
            "response_mode": self.response_mode,
            "silence_reason": self.silence_reason,
            "tool_calls": [item.to_dict() for item in self.tool_calls],
            "needs_human": self.needs_human,
            "stop_reason": dict(self.stop_reason),
            "badcase": self.badcase,
        }
        if self.self_assessment is not None:
            payload["self_assessment"] = self.self_assessment.to_dict()
        if self.reply_bubbles:
            payload["reply_bubbles"] = list(self.reply_bubbles)
        if self.quote_ref:
            payload["quote_ref"] = self.quote_ref
        if self.sticker_id:
            payload["sticker_id"] = self.sticker_id
        return payload


@dataclass(slots=True)
class AgentRuntimeResult:
    """一次 Agent 运行结束后返回渠道层的回复、动作和审计结果。"""

    trace_id: str
    conversation_id: str
    final_reply: str
    status: str = "completed"
    actions: list[AgentAction] = field(default_factory=list)
    tool_results: list[ToolResult] = field(default_factory=list)
    state_transitions: list[StateTransition] = field(default_factory=list)
    reply_bubbles: list[str] = field(default_factory=list)
    reply_quote: dict[str, str] | None = None
    sticker_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        """转换为只包含可序列化字段的字典表示。"""
        payload: dict[str, Any] = {
            "trace_id": self.trace_id,
            "conversation_id": self.conversation_id,
            "final_reply": self.final_reply,
            "status": self.status,
            "actions": [item.to_dict() for item in self.actions],
            "tool_results": [item.to_dict() for item in self.tool_results],
            "state_transitions": [item.to_dict() for item in self.state_transitions],
        }
        if self.reply_bubbles:
            payload["reply_bubbles"] = list(self.reply_bubbles)
        if isinstance(self.reply_quote, dict) and self.reply_quote.get("message_id") and self.reply_quote.get("server_id"):
            payload["reply_quote"] = {
                "message_id": str(self.reply_quote["message_id"]),
                "server_id": str(self.reply_quote["server_id"]),
            }
        if self.sticker_id:
            payload["sticker_id"] = self.sticker_id
        return payload
