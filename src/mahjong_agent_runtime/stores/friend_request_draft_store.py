"""约束老板工作台读写好友申请草稿的存储接口。"""

from __future__ import annotations

from datetime import datetime
from typing import Protocol

from ..friend_request_drafts import FriendRequestDraft


class FriendRequestDraftStore(Protocol):
    """内存和 SQLite 共用草稿幂等、领取和结果推进合同。"""

    def save_friend_request_draft(self, draft: FriendRequestDraft) -> FriendRequestDraft:
        """首次写入草稿；重复编号返回最先落库的快照。"""
        ...

    def get_friend_request_draft(self, draft_id: str) -> FriendRequestDraft | None:
        """按精确编号查询草稿及其最近确认的状态。"""
        ...

    def list_friend_request_drafts(self, *, scope: str | None = None, limit: int = 20) -> list[FriendRequestDraft]:
        """按通道范围筛选后，按更新时间从近到远返回有界的草稿和回执。"""
        ...

    def claim_friend_request_draft(self, draft_id: str, *, at: datetime) -> FriendRequestDraft | None:
        """仅首次有效确认可原子领取草稿。"""
        ...

    def record_friend_request_draft_result(
        self, draft_id: str, *, state: str, trace_id: str,
    ) -> FriendRequestDraft | None:
        """原子推进提交后的状态，并返回已经持久化的最可信结果。"""
        ...
