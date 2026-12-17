"""熟客长期记忆的共享投影与 FTS5 召回逻辑（Memory / SQLite 双 Store 共用）。"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from ..models import CustomerMemoryFact, now
from ..retrieval import LocalSearchDocument, SemanticScorer, rank_documents_fts5

VALID_MEMORY_TIERS = frozenset({"core", "episodic"})
VALID_MEMORY_CATEGORIES = frozenset({"preference", "status", "commitment", "owner_statement", "background"})
VALID_SOURCE_ROLES = frozenset({"owner_confirmed", "customer", "agent"})

_AUTHORITY_WEIGHT = {
    "owner_confirmed": 1.35,
    "customer": 1.0,
    "agent": 0.85,
}
_AUTHORITY_RANK = {
    "owner_confirmed": 3,
    "customer": 2,
    "agent": 1,
}


def fact_for_model_context(fact: CustomerMemoryFact) -> dict[str, Any]:
    """将单条熟客记忆压缩为最小、清晰、无内部噪音的模型可读结构。"""
    payload: dict[str, Any] = {
        "fact_id": fact.fact_id,
        "category": fact.category,
        "content": fact.content,
        "source_role": fact.source_role,
    }
    if fact.valid_from:
        payload["valid_from"] = fact.valid_from
    if fact.expires_at is not None:
        payload["expires_at"] = fact.expires_at.date().isoformat()
    return payload


def project_customer_memory_context(
    facts: list[CustomerMemoryFact],
    *,
    query: str = "",
    core_limit: int = 8,
    episodic_limit: int = 5,
    fallback_recent_limit: int = 2,
    current_time: datetime | None = None,
    semantic_scorer: SemanticScorer | None = None,
) -> dict[str, Any]:
    """从单个客户的全部有效记忆中分层投影 L2 常驻核心卡 + L3 FTS5 动态召回。

    - 仅保留 ``status == "active"`` 且未过期的记忆；
    - L2 ``core_facts`` 按权威度（老板亲口 > 客户本人 > Agent）与更新时间取前 ``core_limit`` 条；
    - L3 ``recalled_facts`` 基于 SQLite FTS5 按当前来话动态召回最相关的 ``episodic_limit`` 条；
      若当前话题没有词法命中，则兜底带入最近 ``fallback_recent_limit`` 条未过期的近况/老板口径。
    """
    ref_time = current_time or now()
    active = [
        fact
        for fact in facts
        if fact.status == "active" and not fact.is_expired_at(ref_time) and fact.content.strip()
    ]
    if not active:
        return {"core_facts": [], "recalled_facts": [], "total_active_count": 0}

    core_all = [fact for fact in active if fact.tier == "core"]
    core_all.sort(
        key=lambda f: (_AUTHORITY_RANK.get(f.source_role, 0), f.updated_at.timestamp()),
        reverse=True,
    )
    core_selected = core_all[:core_limit]
    core_ids = {fact.fact_id for fact in core_selected}

    episodic_pool = [fact for fact in active if fact.fact_id not in core_ids]
    recalled_facts: list[CustomerMemoryFact] = []
    if episodic_pool and episodic_limit > 0:
        query_text = str(query or "").strip()
        if query_text:
            docs: list[LocalSearchDocument] = []
            for fact in episodic_pool:
                age_days = max(0.0, (ref_time - fact.updated_at).total_seconds() / 86400.0)
                docs.append(
                    LocalSearchDocument(
                        doc_id=fact.fact_id,
                        text=fact.content,
                        tags=f"{fact.category} {fact.source_role}",
                        weight=_AUTHORITY_WEIGHT.get(fact.source_role, 1.0),
                        age_days=age_days,
                        payload=fact,
                    )
                )
            hits = rank_documents_fts5(
                query_text,
                docs,
                top_k=episodic_limit,
                semantic_scorer=semantic_scorer,
            )
            recalled_facts = [hit.payload for hit in hits if isinstance(hit.payload, CustomerMemoryFact)]
        if not recalled_facts and fallback_recent_limit > 0:
            # 兜底带入最近更新的近况/老板表态，避免刚说过不久的事因词面不同被漏掉。
            fallback = sorted(
                episodic_pool,
                key=lambda f: (
                    1 if f.category in {"status", "commitment", "owner_statement"} else 0,
                    _AUTHORITY_RANK.get(f.source_role, 0),
                    f.updated_at.timestamp(),
                ),
                reverse=True,
            )
            recalled_facts = fallback[:fallback_recent_limit]

    return {
        "core_facts": [fact_for_model_context(fact) for fact in core_selected],
        "recalled_facts": [fact_for_model_context(fact) for fact in recalled_facts],
        "total_active_count": len(active),
    }
