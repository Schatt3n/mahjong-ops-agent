"""保存老板确认所需的好友申请原文和范围，并限制写操作回执的状态推进。"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import UTC, datetime

from .models import now


_RESULT_STATES = {"unknown", "pending", "succeeded", "failed"}
_DRAFT_STATES = {"awaiting_confirmation", "submitting", *_RESULT_STATES}
_ADVANCE = {
    "submitting": _RESULT_STATES,
    "unknown": {"pending", "succeeded", "failed"},
    "pending": {"succeeded", "failed"},
}


@dataclass(frozen=True, slots=True)
class FriendRequestDraft:
    """绑定群内收件人和特定通道的好友申请。草稿对象不可就地修改。"""

    draft_id: str
    scope: str
    room_id: str
    message_id: str  # 从群名单选人时为空，来源绑定在适配器签发的收件引用中。
    display_name: str
    recipient_ref: str = field(repr=False)
    greeting: str = field(repr=False)
    expires_at: datetime
    trace_id: str
    state: str = "awaiting_confirmation"
    updated_at: datetime = field(default_factory=now)

    def __post_init__(self) -> None:
        """统一校验状态与时间，保证两个存储后端按同一绝对时刻判断。"""
        if self.state not in _DRAFT_STATES:
            raise ValueError(f"invalid friend request draft state: {self.state}")
        if self.expires_at.utcoffset() is None or self.updated_at.utcoffset() is None:
            raise ValueError("friend request draft timestamps must be timezone-aware")

    def claim(self, *, at: datetime) -> FriendRequestDraft | None:
        """只有未过期且仍待老板确认的草稿能领取一次外发机会。"""
        if at.utcoffset() is None:
            raise ValueError("friend request confirmation time must be timezone-aware")
        if self.state != "awaiting_confirmation" or at.astimezone(UTC) >= self.expires_at.astimezone(UTC):
            return None
        return replace(self, state="submitting", updated_at=max(at.astimezone(UTC), self.updated_at.astimezone(UTC)))

    def with_result(self, *, state: str, trace_id: str) -> FriendRequestDraft:
        """结果仅能前进。读回不确定时保留既有受理证据，确定终态保持原回执。"""
        if state not in _RESULT_STATES:
            raise ValueError(f"invalid friend request result state: {state}")
        if state not in _ADVANCE.get(self.state, ()):
            return self
        return replace(self, state=state, trace_id=trace_id,
                       updated_at=max(now().astimezone(UTC), self.updated_at.astimezone(UTC)))
