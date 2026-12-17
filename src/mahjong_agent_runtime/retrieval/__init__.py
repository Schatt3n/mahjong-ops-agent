"""统一轻量本地检索包：基于内置 SQLite FTS5，服务话术、表情包与熟客记忆召回。"""

from .local_text_search import (
    LocalSearchDocument,
    LocalSearchHit,
    LocalTextSearchIndex,
    SemanticScorer,
    rank_documents_fts5,
    tokenize_for_fts,
)

__all__ = [
    "LocalSearchDocument",
    "LocalSearchHit",
    "LocalTextSearchIndex",
    "SemanticScorer",
    "rank_documents_fts5",
    "tokenize_for_fts",
]
