"""实现 SQLite 存储层的候补数据访问与事务操作。

"""

from __future__ import annotations

from datetime import datetime
import sqlite3

from ...models import ScheduledAgentTask, StateTransition, WaitingDemand, WaitingDemandStatus, now
from .serialization import _dumps, _loads


class SQLiteWaitingDemandStoreMixin:
    """持久化并原子认领被动匹配请求。"""

    __slots__ = ()

    @property
    def waiting_demands(self) -> dict[str, WaitingDemand]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM waiting_demands ORDER BY created_at, id"
            ).fetchall()
            return {
                str(row["id"]): _waiting_demand_from_row(row)
                for row in rows
            }

    def waiting_demand(self, demand_id: str) -> WaitingDemand | None:
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM waiting_demands WHERE id = ?",
                (str(demand_id),),
            ).fetchone()
            return _waiting_demand_from_row(row) if row is not None else None

    def insert_waiting_demand(self, demand: WaitingDemand) -> str:
        """新增候补需求，由存储层保证主键和事务约束。"""
        with self._write_transaction():
            try:
                self._connection.execute(
                    """
                    INSERT INTO waiting_demands(
                        id, conversation_id, sender_id, sender_name, demand,
                        status, created_at, expires_at, matched_game_id
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        demand.demand_id,
                        demand.conversation_id,
                        demand.sender_id,
                        demand.sender_name,
                        _dumps(demand.demand),
                        demand.status.value,
                        demand.created_at.isoformat(),
                        demand.expires_at.isoformat(),
                        demand.matched_game_id,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise ValueError(f"waiting demand already exists: {demand.demand_id}") from exc
        return demand.demand_id

    def list_active_demands(
        self, *, at: datetime | None = None, conversation_id: str | None = None, sender_id: str | None = None,
    ) -> list[WaitingDemand]:
        """常规匹配可读取全店需求，私聊审查可只读指定会话和客户。"""
        stamp = at or now()
        conditions = ["status = ?"]
        arguments = [WaitingDemandStatus.ACTIVE.value]
        if conversation_id is not None:
            conditions.append("conversation_id = ?")
            arguments.append(conversation_id)
        if sender_id is not None:
            conditions.append("sender_id = ?")
            arguments.append(sender_id)
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM waiting_demands WHERE " + " AND ".join(conditions) + " ORDER BY created_at, id",
                arguments,
            ).fetchall()
            # ISO 字符串的字典序不能比较不同时区偏移的同一时刻，也会误差亚秒边界。
            return [_waiting_demand_from_row(row) for row in rows
                    if datetime.fromisoformat(row["expires_at"]) > stamp]

    def update_demand_status(
        self,
        demand_id: str,
        status: WaitingDemandStatus | str,
        matched_game_id: str | None = None,
    ) -> WaitingDemand:
        """更新需求状态，同时维护相关状态不变量。"""
        target = status if isinstance(status, WaitingDemandStatus) else WaitingDemandStatus(str(status))
        with self._write_transaction():
            row = self._connection.execute(
                "SELECT * FROM waiting_demands WHERE id = ?",
                (str(demand_id),),
            ).fetchone()
            if row is None:
                raise ValueError(f"waiting demand not found: {demand_id}")
            final_game_id = matched_game_id if matched_game_id is not None else row["matched_game_id"]
            self._connection.execute(
                "UPDATE waiting_demands SET status = ?, matched_game_id = ? WHERE id = ?",
                (target.value, final_game_id, str(demand_id)),
            )
            updated = self._connection.execute(
                "SELECT * FROM waiting_demands WHERE id = ?",
                (str(demand_id),),
            ).fetchone()
            return _waiting_demand_from_row(updated)

    def claim_waiting_demand_match(
        self,
        demand_id: str,
        game_id: str,
        *,
        at: datetime | None = None,
        delivery_task: ScheduledAgentTask | None = None,
        trace_id: str = "",
    ) -> WaitingDemand | None:
        """同一事务认领候补和待发任务，成功重投不会产生第二份通知。"""
        stamp = at or now()
        with self._write_transaction():
            if delivery_task is not None and delivery_task.task_id in self.scheduled_tasks:
                return None
            cursor = self._connection.execute(
                """
                UPDATE waiting_demands
                SET status = ?, matched_game_id = ?
                WHERE id = ? AND status = ? AND expires_at > ?
                """,
                (
                    WaitingDemandStatus.MATCHED.value,
                    str(game_id),
                    str(demand_id),
                    WaitingDemandStatus.ACTIVE.value,
                    stamp.isoformat(),
                ),
            )
            if cursor.rowcount != 1:
                return None
            if delivery_task is not None:
                self._save_scheduled_agent_task(delivery_task)
                self._append_transition(StateTransition("scheduled_agent_task", delivery_task.task_id, None,
                    delivery_task.status.value, "waiting_match_notice_queued", trace_id))
            row = self._connection.execute(
                "SELECT * FROM waiting_demands WHERE id = ?",
                (str(demand_id),),
            ).fetchone()
            return _waiting_demand_from_row(row)

    def release_waiting_demand_match(self, demand_id: str, game_id: str) -> WaitingDemand | None:
        """释放候补需求match，使其他任务能够继续竞争该资源。

"""

        with self._write_transaction():
            cursor = self._connection.execute(
                """
                UPDATE waiting_demands
                SET status = ?, matched_game_id = NULL
                WHERE id = ? AND status = ? AND matched_game_id = ?
                """,
                (
                    WaitingDemandStatus.ACTIVE.value,
                    str(demand_id),
                    WaitingDemandStatus.MATCHED.value,
                    str(game_id),
                ),
            )
            if cursor.rowcount != 1:
                return None
            row = self._connection.execute(
                "SELECT * FROM waiting_demands WHERE id = ?",
                (str(demand_id),),
            ).fetchone()
            return _waiting_demand_from_row(row)

    def cancel_waiting_demands(
        self,
        *,
        conversation_id: str,
        sender_id: str,
        demand_id: str | None = None,
    ) -> list[WaitingDemand]:
        """取消候补demands，同步终止后续不应再执行的动作。"""
        with self._write_transaction():
            clauses = [
                "conversation_id = ?",
                "sender_id = ?",
                "status IN (?, ?)",
            ]
            parameters: list[str] = [
                str(conversation_id),
                str(sender_id),
                WaitingDemandStatus.ACTIVE.value,
                WaitingDemandStatus.MATCHED.value,
            ]
            if demand_id:
                clauses.append("id = ?")
                parameters.append(str(demand_id))
            where = " AND ".join(clauses)
            rows = self._connection.execute(
                f"SELECT * FROM waiting_demands WHERE {where}",
                tuple(parameters),
            ).fetchall()
            ids = [str(row["id"]) for row in rows]
            if ids:
                placeholders = ",".join("?" for _ in ids)
                self._connection.execute(
                    f"UPDATE waiting_demands SET status = ? WHERE id IN ({placeholders})",
                    (WaitingDemandStatus.CANCELLED.value, *ids),
                )
            cancelled: list[WaitingDemand] = []
            for row in rows:
                item = _waiting_demand_from_row(row)
                item.status = WaitingDemandStatus.CANCELLED
                cancelled.append(item)
            return cancelled

    def expire_stale_demands(
        self,
        *,
        at: datetime | None = None,
        trace_id: str | None = None,
    ) -> list[WaitingDemand]:
        """将过期的staledemands标记为终态并保留审计记录。"""
        del trace_id
        stamp = at or now()
        with self._write_transaction():
            rows = self._connection.execute(
                """
                SELECT * FROM waiting_demands
                WHERE status IN (?, ?) AND expires_at <= ?
                ORDER BY created_at, id
                """,
                (
                    WaitingDemandStatus.ACTIVE.value,
                    WaitingDemandStatus.MATCHED.value,
                    stamp.isoformat(),
                ),
            ).fetchall()
            ids = [str(row["id"]) for row in rows]
            if ids:
                placeholders = ",".join("?" for _ in ids)
                self._connection.execute(
                    f"UPDATE waiting_demands SET status = ? WHERE id IN ({placeholders})",
                    (WaitingDemandStatus.EXPIRED.value, *ids),
                )
            expired: list[WaitingDemand] = []
            for row in rows:
                item = _waiting_demand_from_row(row)
                item.status = WaitingDemandStatus.EXPIRED
                expired.append(item)
            return expired


def _waiting_demand_from_row(row: sqlite3.Row) -> WaitingDemand:
    return WaitingDemand(
        demand_id=str(row["id"]),
        conversation_id=str(row["conversation_id"]),
        sender_id=str(row["sender_id"]),
        sender_name=str(row["sender_name"] or ""),
        demand=dict(_loads(row["demand"])),
        status=WaitingDemandStatus(str(row["status"])),
        created_at=datetime.fromisoformat(str(row["created_at"])),
        expires_at=datetime.fromisoformat(str(row["expires_at"])),
        matched_game_id=str(row["matched_game_id"] or "") or None,
    )


__all__ = ["SQLiteWaitingDemandStoreMixin"]
