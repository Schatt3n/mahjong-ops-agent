"""通过 SQLite 持久化好友申请草稿与老板确认产生的回执。"""

from __future__ import annotations

from datetime import UTC, datetime
import sqlite3

from ...friend_request_drafts import FriendRequestDraft


class SQLiteFriendRequestDraftsStoreMixin:
    """以本地写事务保护草稿快照、一次领取和单调回执。"""

    __slots__ = ()

    def save_friend_request_draft(self, draft: FriendRequestDraft) -> FriendRequestDraft:
        """用主键去重并在同一事务读取原件，重放保留先前确认与回执。"""
        with self._write_transaction():
            self._connection.execute(
                """
                INSERT INTO runtime_friend_request_drafts(
                    draft_id, scope, room_id, message_id, display_name, recipient_ref, greeting, expires_at,
                    trace_id, state, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(draft_id) DO NOTHING
                """,
                (draft.draft_id, draft.scope, draft.room_id, draft.message_id, draft.display_name,
                 draft.recipient_ref, draft.greeting, draft.expires_at.isoformat(), draft.trace_id,
                 draft.state, _sort_timestamp(draft.updated_at)),
            )
            saved = self.get_friend_request_draft(draft.draft_id)
            if saved is None:
                raise RuntimeError("friend request draft insert did not persist a record")
            return saved

    def get_friend_request_draft(self, draft_id: str) -> FriendRequestDraft | None:
        """按精确编号读取原范围与回执，适配器替换时仍可核对原始归属。"""
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM runtime_friend_request_drafts WHERE draft_id = ?", (draft_id,),
            ).fetchone()
        return _draft_from_row(row) if row is not None else None

    def list_friend_request_drafts(self, *, scope: str | None = None, limit: int = 20) -> list[FriendRequestDraft]:
        """在查询范围内按绝对更新时间取最近一页，避免跨账号占用名单配额。"""
        clause, params = ("", ()) if scope is None else (" WHERE scope = ?", (scope,))
        with self._lock:
            rows = self._connection.execute(
                f"SELECT * FROM runtime_friend_request_drafts{clause} ORDER BY updated_at DESC, draft_id DESC LIMIT ?",
                (*params, max(0, limit)),
            ).fetchall()
        return [_draft_from_row(row) for row in rows]

    def claim_friend_request_draft(self, draft_id: str, *, at: datetime) -> FriendRequestDraft | None:
        """事务持有写锁后检查有效期与旧状态，多个 SQLite 连接也只有一个领取者。"""
        with self._write_transaction():
            draft = self.get_friend_request_draft(draft_id)
            claimed = draft.claim(at=at) if draft is not None else None
            if claimed is not None:
                self._update_friend_request_draft_receipt(claimed)
            return claimed

    def record_friend_request_draft_result(
        self, draft_id: str, *, state: str, trace_id: str,
    ) -> FriendRequestDraft | None:
        """重新读取后按单调规则推进，最后返回当前已持久化的快照。"""
        with self._write_transaction():
            draft = self.get_friend_request_draft(draft_id)
            if draft is None:
                return None
            updated = draft.with_result(state=state, trace_id=trace_id)
            if updated is not draft:
                self._update_friend_request_draft_receipt(updated)
            return updated

    def _update_friend_request_draft_receipt(self, draft: FriendRequestDraft) -> None:
        """仅在调用方事务内更新回执字段，发送目标、来源和原文保持初始版本。"""
        self._connection.execute(
            """
            UPDATE runtime_friend_request_drafts SET state = ?, trace_id = ?, updated_at = ?
            WHERE draft_id = ?
            """,
            (draft.state, draft.trace_id, _sort_timestamp(draft.updated_at), draft.draft_id),
        )


def _sort_timestamp(value: datetime) -> str:
    """统一以等宽的 UTC 时间写入排序列，字典序与时间先后保持一致。"""
    return value.astimezone(UTC).isoformat(timespec="microseconds")


def _draft_from_row(row: sqlite3.Row) -> FriendRequestDraft:
    """恢复不可变快照，保持有效期和更新时间的时区语义。"""
    fields = dict(row)
    fields["expires_at"] = datetime.fromisoformat(fields["expires_at"])
    fields["updated_at"] = datetime.fromisoformat(fields["updated_at"])
    return FriendRequestDraft(**fields)
