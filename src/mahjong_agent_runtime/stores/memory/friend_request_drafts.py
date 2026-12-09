"""在内存 Store 的共享锁内保存好友申请草稿并推进结果。"""

from __future__ import annotations

from datetime import UTC, datetime

from ...friend_request_drafts import FriendRequestDraft


class InMemoryFriendRequestDraftsStoreMixin:
    """为离线测试提供与 SQLite 相同的草稿幂等和原子领取语义。"""

    __slots__ = ()

    def save_friend_request_draft(self, draft: FriendRequestDraft) -> FriendRequestDraft:
        """保留初次生成的内容和归属，重复提交不能用新文稿覆盖旧草稿。"""
        with self._lock:
            return self._friend_request_drafts.setdefault(draft.draft_id, draft)

    def get_friend_request_draft(self, draft_id: str) -> FriendRequestDraft | None:
        """按精确编号读取，调用方只能持有不可变快照。"""
        with self._lock:
            return self._friend_request_drafts.get(draft_id)

    def list_friend_request_drafts(self, *, scope: str | None = None, limit: int = 20) -> list[FriendRequestDraft]:
        """先过滤账号范围，再按更新时间和编号取最近的一页。"""
        with self._lock:
            matching = (row for row in self._friend_request_drafts.values() if scope is None or row.scope == scope)
            return sorted(matching,
                          key=lambda row: (row.updated_at.astimezone(UTC), row.draft_id), reverse=True)[:max(0, limit)]

    def claim_friend_request_draft(self, draft_id: str, *, at: datetime) -> FriendRequestDraft | None:
        """在同一锁内检查与领取，只有一个确认请求能进入提交阶段。"""
        with self._lock:
            draft = self._friend_request_drafts.get(draft_id)
            claimed = draft.claim(at=at) if draft is not None else None
            if claimed is not None:
                self._friend_request_drafts[draft_id] = claimed
            return claimed

    def record_friend_request_draft_result(
        self, draft_id: str, *, state: str, trace_id: str,
    ) -> FriendRequestDraft | None:
        """在同一锁内核对现状并推进回执，等待中的读取异常不覆盖更强的证据。"""
        with self._lock:
            draft = self._friend_request_drafts.get(draft_id)
            if draft is None:
                return None
            updated = draft.with_result(state=state, trace_id=trace_id)
            self._friend_request_drafts[draft_id] = updated
            return updated
