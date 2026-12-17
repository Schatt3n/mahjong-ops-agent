"""内存 Store 的熟客长期记忆 Mixin，保证与 SQLite 实现语义完全一致。"""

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


class InMemoryCustomerMemoryStoreMixin:
    """提供按客户强隔离的熟客长期记忆读写、替换与分层召回能力。"""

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
        """新增一条熟客长期记忆事实；自动做字段规范化与按客户去重。"""
        cid = str(customer_id or "").strip()
        text = str(content or "").strip()
        if not cid or not text:
            raise ValueError("customer_id and content are required for customer memory fact")
        norm_tier = tier if tier in VALID_MEMORY_TIERS else "episodic"
        norm_category = category if category in VALID_MEMORY_CATEGORIES else "background"
        norm_role = source_role if source_role in VALID_SOURCE_ROLES else "customer"
        ts = now()
        with self._lock:
            # 同一客户若已有完全相同的活跃事实，刷新更新时间与权威度而不重复插入。
            for existing in self.customer_memory_facts.values():
                if existing.customer_id == cid and existing.status == "active" and existing.content == text:
                    existing.updated_at = ts
                    existing.tier = norm_tier
                    existing.category = norm_category
                    if norm_role == "owner_confirmed":
                        existing.source_role = "owner_confirmed"
                    if expires_at is not None:
                        existing.expires_at = expires_at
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
            self.customer_memory_facts[fact.fact_id] = fact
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
        """用新事实替换同一客户的旧事实，旧记录标 ``superseded`` 留痕。"""
        cid = str(customer_id or "").strip()
        with self._lock:
            old_fact = self.customer_memory_facts.get(old_fact_id)
            resolved_tier = tier or (old_fact.tier if old_fact and old_fact.customer_id == cid else "episodic")
            resolved_category = category or (old_fact.category if old_fact and old_fact.customer_id == cid else "background")
            created = self.add_customer_memory_fact(
                customer_id=cid,
                content=new_content,
                tier=resolved_tier,
                category=resolved_category,
                source_role=source_role,
                source_message_id=source_message_id,
                valid_from=valid_from,
                expires_at=expires_at,
                metadata=metadata,
            )
            if old_fact is not None and old_fact.customer_id == cid and old_fact.fact_id != created.fact_id:
                old_fact.status = "superseded"
                old_fact.superseded_by = created.fact_id
                old_fact.updated_at = now()
            return created

    def list_customer_memory_facts(
        self,
        customer_id: str,
        *,
        active_only: bool = True,
        current_time: datetime | None = None,
    ) -> list[CustomerMemoryFact]:
        """仅列举指定客户的记忆事实，绝不返回其他客户的数据。"""
        cid = str(customer_id or "").strip()
        if not cid:
            return []
        ref_time = current_time or now()
        with self._lock:
            items = [fact for fact in self.customer_memory_facts.values() if fact.customer_id == cid]
            if active_only:
                items = [fact for fact in items if fact.status == "active" and not fact.is_expired_at(ref_time)]
            items.sort(key=lambda item: item.updated_at, reverse=True)
            return items

    def expire_stale_customer_memory_facts(self, *, current_time: datetime | None = None) -> int:
        """将已到期的临时记忆统一标为 ``expired``，返回变更条数。"""
        ref_time = current_time or now()
        changed = 0
        with self._lock:
            for fact in self.customer_memory_facts.values():
                if fact.status == "active" and fact.expires_at is not None and fact.expires_at <= ref_time:
                    fact.status = "expired"
                    fact.updated_at = ref_time
                    changed += 1
        return changed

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
