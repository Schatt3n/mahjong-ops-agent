"""统一轻量本地检索引擎（基于 Python 内置 SQLite FTS5）。

设计目标：
- 零外部依赖、零独立进程、16G 常规 Mac 开箱即用；
- 通过中文 CJK 2/3-gram + 英文/数字词元归一化，让内置 FTS5 原生支持中文口语 BM25 召回；
- 统一服务话术库（Style RAG）、表情包库（Sticker RAG）和熟客长期记忆库（Episodic Memory）；
- 预留 ``SemanticScorer`` 协议扩展点，后续接入 ``sqlite-vec`` 或云端 Embedding 时无需改动上层调用方。
"""

from __future__ import annotations

import math
import re
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
_ASCII_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_SAFE_FTS_TOKEN_RE = re.compile(r"^[\u4e00-\u9fffa-z0-9_]+$")


class SemanticScorer(Protocol):
    """可选的语义打分扩展协议（如 sqlite-vec / Embedding 余弦相似度）。"""

    def score(self, query: str, documents: Sequence["LocalSearchDocument"]) -> dict[str, float]:
        """返回 ``{doc_id: 0.0..1.0}`` 语义相似度分值，供混合重排使用。"""
        ...


@dataclass(slots=True)
class LocalSearchDocument:
    """待检索文档条目，可附带时间衰减权重与权威权重。"""

    doc_id: str
    text: str
    tags: str = ""
    weight: float = 1.0
    age_days: float = 0.0
    payload: Any = None


@dataclass(slots=True)
class LocalSearchHit:
    """单条检索命中结果。"""

    doc_id: str
    score: float
    payload: Any = None


def tokenize_for_fts(text: str) -> list[str]:
    """将中英文混合文本切分为适合 SQLite FTS5 索引与查询的词元序列。"""
    normalized = str(text or "").strip().lower()
    if not normalized:
        return []
    tokens: list[str] = []
    for run in _CJK_RUN_RE.findall(normalized):
        length = len(run)
        if length == 1:
            tokens.append(run)
            continue
        for idx in range(length - 1):
            tokens.append(run[idx : idx + 2])
        if length >= 3:
            for idx in range(length - 2):
                tokens.append(run[idx : idx + 3])
    for word in _ASCII_TOKEN_RE.findall(normalized):
        if len(word) >= 1:
            tokens.append(word)
    return tokens


def _fts_or_query(tokens: Sequence[str], *, max_terms: int = 32) -> str:
    """构造安全的 FTS5 OR 查询串，严格过滤非法语法字符防止 OperationalError。"""
    unique: list[str] = []
    seen: set[str] = set()
    for token in tokens:
        if token in seen or not _SAFE_FTS_TOKEN_RE.fullmatch(token):
            continue
        seen.add(token)
        unique.append(f'"{token}"')
        if len(unique) >= max_terms:
            break
    return " OR ".join(unique)


class LocalTextSearchIndex:
    """基于内存 SQLite FTS5 的轻量全文检索引擎（单次构建毫秒级，支持复用）。"""

    def __init__(self, documents: Sequence[LocalSearchDocument]) -> None:
        self._docs: dict[str, LocalSearchDocument] = {doc.doc_id: doc for doc in documents}
        self._conn = sqlite3.connect(":memory:")
        self._conn.execute(
            "CREATE VIRTUAL TABLE docs_fts USING fts5(doc_id UNINDEXED, body, tags, tokenize='unicode61')"
        )
        rows = [
            (
                doc.doc_id,
                " ".join(tokenize_for_fts(doc.text)),
                " ".join(tokenize_for_fts(doc.tags)),
            )
            for doc in documents
        ]
        if rows:
            self._conn.executemany("INSERT INTO docs_fts(doc_id, body, tags) VALUES (?, ?, ?)", rows)

    def close(self) -> None:
        """关闭内部内存 SQLite 连接。"""
        self._conn.close()

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        recency_half_life_days: float = 30.0,
        semantic_scorer: SemanticScorer | None = None,
        semantic_weight: float = 0.35,
    ) -> list[LocalSearchHit]:
        """执行 BM25 + 时间衰减 + 权威加权（及可选语义混合）检索。"""
        if top_k <= 0 or not self._docs:
            return []
        query_tokens = tokenize_for_fts(query)
        fts_query = _fts_or_query(query_tokens)
        bm25_scores: dict[str, float] = {}
        if fts_query:
            try:
                # SQLite bm25() 越小越相关（通常为负数），取 -bm25 并按正数尺度归一化。
                rows = self._conn.execute(
                    "SELECT doc_id, bm25(docs_fts, 1.0, 1.5) AS rank "
                    "FROM docs_fts WHERE docs_fts MATCH ? ORDER BY rank LIMIT ?",
                    (fts_query, max(top_k * 4, 20)),
                ).fetchall()
                for doc_id, raw_rank in rows:
                    bm25_scores[str(doc_id)] = max(0.0, -float(raw_rank)) + 0.05
            except sqlite3.OperationalError:
                bm25_scores = {}

        semantic_scores: dict[str, float] = {}
        if semantic_scorer is not None:
            try:
                semantic_scores = semantic_scorer.score(query, list(self._docs.values()))
            except Exception:
                semantic_scores = {}

        candidate_ids = set(bm25_scores) | {doc_id for doc_id, val in semantic_scores.items() if val > 0}
        if not candidate_ids:
            return []

        max_bm25 = max(bm25_scores.values(), default=1.0) or 1.0
        hits: list[LocalSearchHit] = []
        for doc_id in candidate_ids:
            doc = self._docs.get(doc_id)
            if doc is None:
                continue
            lexical_norm = bm25_scores.get(doc_id, 0.0) / max_bm25
            sem_norm = max(0.0, min(1.0, float(semantic_scores.get(doc_id, 0.0))))
            base_score = (
                (1.0 - semantic_weight) * lexical_norm + semantic_weight * sem_norm
                if semantic_scores
                else lexical_norm
            )
            # 时间衰减：近期事实自然略占优，但不会彻底淹没高相关长期事实。
            age = max(0.0, float(doc.age_days))
            recency_factor = (
                0.7 + 0.3 * math.exp(-math.log(2.0) * age / recency_half_life_days)
                if recency_half_life_days > 0
                else 1.0
            )
            final_score = base_score * max(0.1, float(doc.weight)) * recency_factor
            if final_score > 0:
                hits.append(LocalSearchHit(doc_id=doc_id, score=final_score, payload=doc.payload))

        hits.sort(key=lambda item: item.score, reverse=True)
        return hits[:top_k]


def rank_documents_fts5(
    query: str,
    documents: Sequence[LocalSearchDocument],
    *,
    top_k: int = 5,
    recency_half_life_days: float = 30.0,
    semantic_scorer: SemanticScorer | None = None,
    semantic_weight: float = 0.35,
) -> list[LocalSearchHit]:
    """一次性执行 FTS5 检索并自动释放连接，适合单轮熟客记忆/小库召回。"""
    if not documents or top_k <= 0:
        return []
    index = LocalTextSearchIndex(documents)
    try:
        return index.search(
            query,
            top_k=top_k,
            recency_half_life_days=recency_half_life_days,
            semantic_scorer=semantic_scorer,
            semantic_weight=semantic_weight,
        )
    finally:
        index.close()
