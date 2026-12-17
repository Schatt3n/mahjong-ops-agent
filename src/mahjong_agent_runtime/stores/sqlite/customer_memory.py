"""SQLite Store 的熟客长期记忆 Mixin，提供事务持久化、过期清理与 FTS5 召回。"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from ...models import CustomerMemoryFact, new_id, now
from ..customer_memory_common import (
    VALID_MEMORY_CATEGORIES,
    VALID_MEMORY_TIERS,
    VALID_SOURCE_ROLES,
    project_customer_memory_context,
)
from .serialization import _dumps, _loads, datetime_from_payload


def _fact_from_row(row: Any) -> CustomerMemoryFact:
    """将数据库行反序列化为 ``CustomerMemoryFact``。"""
    expires_raw = row["expires_at"]
    return CustomerMemoryFact(
        fact_id=str(row["fact_id"]),
        customer_id=str(row["customer_id"]),
        tier=str(row["tier"]),
        category=str(row["category"]),
        content=str(row["content"]),
        source_role=str(row["source_role"]),
        source_message_id=str(row["source_message_id"] or ""),
        valid_from=str(row["valid_from"] or ""),
        expires_at=datetime_from_payload(expires_raw) if expires_raw else None,
        status=str(row["status"]),
        superseded_by=str(row["superseded_by"]) if row["superseded_by"] else None,
        metadata=_loads(row["metadata_json"]) if row["metadata_json"] else {},
        created_at=datetime_from_payload(row["created_at"]),
        updated_at=datetime_from_payload(row["updated_at"]),
    )


class SQLiteCustomerMemoryStoreMixin:
    """在 SQLite 事实源上持久化按客户强隔离的熟客长期记忆。"""

    __slots__ = ()

    def add_customer_memory_fact(
        self,
        *,
        customer_id: str,
        content: str,
        tier: str = "episodic",
        category: str = "background",
        source_role: str = "customer",
        source_message_id: str = "",
        valid_from: str = "",
        expires_at: datetime | None = None,
        metadata: dict[str, Any] | None = None,
        fact_id: str | None = None,
    ) -> CustomerMemoryFact:
        """事务写入单条熟客长期记忆；同客户同内容活跃事实时做幂等刷新。"""
        cid = str(customer_id or "").strip()
        text = str(content or "").strip()
        if not cid or not text:
            raise ValueError("customer_id and content are required for customer memory fact")
        norm_tier = tier if tier in VALID_MEMORY_TIERS else "episodic"
        norm_category = category if category in VALID_MEMORY_CATEGORIES else "background"
        norm_role = source_role if source_role in VALID_SOURCE_ROLES else "customer"
        ts = now()
        with self._write_transaction():
            existing_row = self._connection.execute(
                """
                SELECT * FROM customer_memory_facts
                WHERE customer_id = ? AND status = 'active' AND content = ?
                LIMIT 1
                """,
                (cid, text),
            ).fetchone()
            if existing_row is not None:
                existing = _fact_from_row(existing_row)
                resolved_role = "owner_confirmed" if norm_role == "owner_confirmed" else existing.source_role
                resolved_expires = expires_at if expires_at is not None else existing.expires_at
                self._connection.execute(
                    """
                    UPDATE customer_memory_facts
                    SET tier = ?, category = ?, source_role = ?, expires_at = ?, updated_at = ?
                    WHERE fact_id = ?
                    """,
                    (
                        norm_tier,
                        norm_category,
                        resolved_role,
                        resolved_expires.isoformat() if resolved_expires is not None else None,
                        ts.isoformat(),
                        existing.fact_id,
                    ),
                )
                existing.tier = norm_tier
                existing.category = norm_category
                existing.source_role = resolved_role
                existing.expires_at = resolved_expires
                existing.updated_at = ts
                return existing

            fact = CustomerMemoryFact(
                fact_id=fact_id or new_id("mem"),
                customer_id=cid,
                tier=norm_tier,
                category=norm_category,
                content=text,
                source_role=norm_role,
                source_message_id=str(source_message_id or ""),
                valid_from=str(valid_from or ts.date().isoformat()),
                expires_at=expires_at,
                status="active",
                metadata=dict(metadata or {}),
                created_at=ts,
                updated_at=ts,
            )
            self._connection.execute(
                """
                INSERT INTO customer_memory_facts(
                    fact_id, customer_id, tier, category, content, source_role,
                    source_message_id, valid_from, expires_at, status, superseded_by,
                    metadata_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    fact.fact_id,
                    fact.customer_id,
                    fact.tier,
                    fact.category,
                    fact.content,
                    fact.source_role,
                    fact.source_message_id,
                    fact.valid_from,
                    fact.expires_at.isoformat() if fact.expires_at is not None else None,
                    fact.status,
                    fact.superseded_by,
                    _dumps(fact.metadata),
                    fact.created_at.isoformat(),
                    fact.updated_at.isoformat(),
                ),
            )
            return fact

    def supersede_customer_memory_fact(
        self,
        *,
        customer_id: str,
        old_fact_id: str,
        new_content: str,
        tier: str | None = None,
        category: str | None = None,
        source_role: str = "customer",
        source_message_id: str = "",
        valid_from: str = "",
        expires_at: datetime | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> CustomerMemoryFact:
        """事务替换同一客户的旧事实，并将旧记录标为 ``superseded``。"""
        cid = str(customer_id or "").strip()
        text = str(new_content or "").strip()
        if not cid or not text:
            raise ValueError("customer_id and new_content are required")
        ts = now()
        with self._write_transaction():
            old_row = self._connection.execute(
                "SELECT * FROM customer_memory_facts WHERE fact_id = ? AND customer_id = ? LIMIT 1",
                (old_fact_id, cid),
            ).fetchone()
            old_fact = _fact_from_row(old_row) if old_row is not None else None
            resolved_tier = tier or (old_fact.tier if old_fact is not None else "episodic")
            resolved_category = category or (old_fact.category if old_fact is not None else "background")
            norm_tier = resolved_tier if resolved_tier in VALID_MEMORY_TIERS else "episodic"
            norm_category = resolved_category if resolved_category in VALID_MEMORY_CATEGORIES else "background"
            norm_role = source_role if source_role in VALID_SOURCE_ROLES else "customer"
            new_fact = CustomerMemoryFact(
                fact_id=new_id("mem"),
                customer_id=cid,
                tier=norm_tier,
                category=norm_category,
                content=text,
                source_role=norm_role,
                source_message_id=str(source_message_id or ""),
                valid_from=str(valid_from or ts.date().isoformat()),
                expires_at=expires_at,
                status="active",
                metadata=dict(metadata or {}),
                created_at=ts,
                updated_at=ts,
            )
            self._connection.execute(
                """
                INSERT INTO customer_memory_facts(
                    fact_id, customer_id, tier, category, content, source_role,
                    source_message_id, valid_from, expires_at, status, superseded_by,
                    metadata_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    new_fact.fact_id,
                    new_fact.customer_id,
                    new_fact.tier,
                    new_fact.category,
                    new_fact.content,
                    new_fact.source_role,
                    new_fact.source_message_id,
                    new_fact.valid_from,
                    new_fact.expires_at.isoformat() if new_fact.expires_at is not None else None,
                    new_fact.status,
                    new_fact.superseded_by,
                    _dumps(new_fact.metadata),
                    new_fact.created_at.isoformat(),
                    new_fact.updated_at.isoformat(),
                ),
            )
            if old_fact is not None:
                self._connection.execute(
                    """
                    UPDATE customer_memory_facts
                    SET status = 'superseded', superseded_by = ?, updated_at = ?
                    WHERE fact_id = ? AND customer_id = ?
                    """,
                    (new_fact.fact_id, ts.isoformat(), old_fact.fact_id, cid),
                )
            return new_fact

    def list_customer_memory_facts(
        self,
        customer_id: str,
        *,
        active_only: bool = True,
        current_time: datetime | None = None,
    ) -> list[CustomerMemoryFact]:
        """仅列举指定客户的熟客记忆，严格隔离其他客户。"""
        cid = str(customer_id or "").strip()
        if not cid:
            return []
        ref_time = current_time or now()
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT * FROM customer_memory_facts
                WHERE customer_id = ?
                ORDER BY updated_at DESC
                """,
                (cid,),
            ).fetchall()
        items = [_fact_from_row(row) for row in rows]
        if active_only:
            items = [fact for fact in items if fact.status == "active" and not fact.is_expired_at(ref_time)]
        return items

    def expire_stale_customer_memory_facts(self, *, current_time: datetime | None = None) -> int:
        """将已到期记忆统一更新为 ``expired``。"""
        ref_time = current_time or now()
        with self._write_transaction():
            rows = self._connection.execute(
                "SELECT fact_id, expires_at FROM customer_memory_facts WHERE status = 'active' AND expires_at IS NOT NULL"
            ).fetchall()
            expired_ids = [
                str(row["fact_id"])
                for row in rows
                if datetime_from_payload(row["expires_at"]) <= ref_time
            ]
            for fid in expired_ids:
                self._connection.execute(
                    "UPDATE customer_memory_facts SET status = 'expired', updated_at = ? WHERE fact_id = ?",
                    (ref_time.isoformat(), fid),
                )
            return len(expired_ids)

    def customer_memory_context(
        self,
        customer_id: str,
        *,
        query: str = "",
        core_limit: int = 8,
        episodic_limit: int = 5,
        current_time: datetime | None = None,
    ) -> dict[str, Any]:
        """返回指定客户的 L2 常驻核心卡 + L3 FTS5 动态召回上下文。"""
        facts = self.list_customer_memory_facts(customer_id, active_only=True, current_time=current_time)
        return project_customer_memory_context(
            facts,
            query=query,
            core_limit=core_limit,
            episodic_limit=episodic_limit,
            current_time=current_time,
        )
