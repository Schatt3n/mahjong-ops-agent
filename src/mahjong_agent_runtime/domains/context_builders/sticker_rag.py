"""微信私聊与托管群表情包候选供给（小库全量直给 / 大库动态召回）与冷却频控。

职责边界：
- 数据源为本机只读 SQLite 索引（``wechat_sticker_index``），按文件元信息缓存索引；
- 启用表情数在紧凑目录阈值内（默认 ≤40）时全量直给模型，由大模型结合完整多轮语境自主挑选，
  避免词面 TF-IDF 漏掉潜台词；超过阈值时自动回退为按当前来话毫秒级召回 Top-K 候选；
- 后端确定性校验白名单归属、会话冷却轮数与冷却时间，防止模型幻觉编造 ID 或刷屏。
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .owner_style_profile import _extract_terms

STICKER_INDEX_DB_ENV_VAR = "MAHJONG_WECHAT_STICKER_INDEX_DB_PATH"
DEFAULT_STICKER_INDEX_DB_PATH = Path("data/agent_runtime.stickers.sqlite3")
_STICKER_ID_RE = re.compile(r"^[0-9a-fA-F]{16,64}$")
_DEFAULT_TOP_K = 3
_MIN_SCORE_THRESHOLD = 1.6
_FULL_CATALOG_MAX_SIZE = 40


@dataclass(slots=True, frozen=True)
class _IndexedSticker:
    """单条已启用并完成词项切分的收藏表情语用记录。"""

    sticker_id: str
    meaning: str
    suitable_contexts: tuple[str, ...]
    avoid_contexts: tuple[str, ...]
    weighted_terms: dict[str, float]

    def to_candidate_dict(self) -> dict[str, Any]:
        """投影为注入当前轮动态上下文的紧凑候选结构，附带适用与禁忌语境供模型自主决策。"""
        return {
            "sticker_id": self.sticker_id,
            "meaning": self.meaning,
            "suitable": list(self.suitable_contexts[:2]),
            "avoid": list(self.avoid_contexts[:2]),
        }


@dataclass(slots=True)
class _StickerLibraryIndex:
    """按文件版本缓存的表情包内存检索索引与 IDF 表。"""

    stickers: tuple[_IndexedSticker, ...]
    idf: dict[str, float]


_INDEX_CACHE: dict[tuple[str, int, int], _StickerLibraryIndex] = {}


def resolve_sticker_index_db_path(env_value: str | None = None) -> Path | None:
    """解析本机表情包语用索引 SQLite 路径；默认指向 ``data/agent_runtime.stickers.sqlite3``。"""
    raw = os.getenv(STICKER_INDEX_DB_ENV_VAR, "") if env_value is None else env_value
    cleaned = str(raw or "").strip()
    target = Path(cleaned).expanduser() if cleaned else DEFAULT_STICKER_INDEX_DB_PATH
    return target if target.is_file() else None


def _parse_json_str_list(raw: Any, *, limit: int = 6) -> tuple[str, ...]:
    """安全解析 SQLite 中以 JSON 数组存放的适用/禁忌场景列表。"""
    if not isinstance(raw, str) or not raw.strip():
        return ()
    try:
        parsed = json.loads(raw)
    except (ValueError, TypeError):
        return ()
    if not isinstance(parsed, list):
        return ()
    items = [" ".join(str(x).strip().split())[:120] for x in parsed if isinstance(x, str) and x.strip()]
    return tuple(items[:limit])


def _load_sticker_index(db_path: Path | None) -> _StickerLibraryIndex | None:
    """按文件元信息加载并缓存启用中的表情包语用索引，数据库异常时安全降级为 ``None``。"""
    if db_path is None:
        return None
    try:
        resolved = db_path.expanduser()
        stat_result = resolved.stat()
    except OSError:
        return None
    if not resolved.is_file():
        return None
    cache_key = (str(resolved), stat_result.st_mtime_ns, stat_result.st_size)
    cached = _INDEX_CACHE.get(cache_key)
    if cached is not None:
        return cached

    rows: list[tuple[Any, ...]] = []
    try:
        with sqlite3.connect(f"file:{resolved}?mode=ro", uri=True, timeout=2.0) as conn:
            cols = {row[1] for row in conn.execute("PRAGMA table_info(wechat_sticker_index)").fetchall()}
            if "pack_id" in cols:
                rows = conn.execute(
                    "SELECT sticker_id, meaning, suitable_contexts, avoid_contexts, pack_id "
                    "FROM wechat_sticker_index WHERE enabled = 1"
                ).fetchall()
            else:
                rows = [
                    (*row, "")
                    for row in conn.execute(
                        "SELECT sticker_id, meaning, suitable_contexts, avoid_contexts "
                        "FROM wechat_sticker_index WHERE enabled = 1"
                    ).fetchall()
                ]
    except sqlite3.Error:
        return None

    indexed: list[_IndexedSticker] = []
    doc_freq: dict[str, int] = {}
    for sticker_id, meaning, suitable_raw, avoid_raw, _pack_id in rows:
        sid = str(sticker_id or "").strip()
        meaning_text = " ".join(str(meaning or "").strip().split())[:200]
        if not sid or not _STICKER_ID_RE.fullmatch(sid) or not meaning_text:
            continue
        suitable = _parse_json_str_list(suitable_raw)
        avoid = _parse_json_str_list(avoid_raw)

        # 适用场景权重高于纯画面释义，让情绪和关系语境更容易精准命中。
        weighted: dict[str, float] = {}
        for field_text, weight in ((" ".join(suitable), 3.0), (meaning_text, 2.0)):
            for term in _extract_terms(field_text):
                if weight > weighted.get(term, 0.0):
                    weighted[term] = weight
        for term in weighted:
            doc_freq[term] = doc_freq.get(term, 0) + 1
        indexed.append(
            _IndexedSticker(
                sticker_id=sid,
                meaning=meaning_text,
                suitable_contexts=suitable,
                avoid_contexts=avoid,
                weighted_terms=weighted,
            )
        )

    total = max(1, len(indexed))
    idf = {term: math.log((total + 1.0) / (freq + 0.5)) + 1.0 for term, freq in doc_freq.items()}
    index = _StickerLibraryIndex(stickers=tuple(indexed), idf=idf)
    if len(_INDEX_CACHE) > 16:
        _INDEX_CACHE.clear()
    _INDEX_CACHE[cache_key] = index
    return index


def retrieve_sticker_candidates(
    db_path: Path | None,
    query: str,
    *,
    top_k: int = _DEFAULT_TOP_K,
    min_score: float = _MIN_SCORE_THRESHOLD,
    full_catalog_max_size: int = _FULL_CATALOG_MAX_SIZE,
) -> list[dict[str, Any]]:
    """获取本轮可供模型自主挑选的启用表情候选。

    小库（启用数 ≤ ``full_catalog_max_size``）直接全量返回，避免词面检索漏掉潜台词与多轮情绪；
    大库（启用数 > ``full_catalog_max_size``）自动回退为按当前来话 TF-IDF 动态召回 Top-K。
    """
    if db_path is None or top_k <= 0:
        return []
    index = _load_sticker_index(db_path)
    if index is None or not index.stickers:
        return []
    if full_catalog_max_size > 0 and len(index.stickers) <= full_catalog_max_size:
        return [item.to_candidate_dict() for item in index.stickers]
    query_terms = _extract_terms(query)
    if not query_terms:
        return []

    scored: list[tuple[float, int, _IndexedSticker]] = []
    for idx, sticker in enumerate(index.stickers):
        score = 0.0
        for term in query_terms:
            weight = sticker.weighted_terms.get(term)
            if weight:
                gram_bonus = 2.2 if len(term) >= 2 else 0.5
                score += weight * gram_bonus * index.idf.get(term, 1.0)
        if score >= min_score:
            norm = math.sqrt(max(6, len(sticker.weighted_terms)))
            scored.append((score / norm, -idx, sticker))

    if not scored:
        return []
    scored.sort(key=lambda pair: (pair[0], pair[1]), reverse=True)
    return [item.to_candidate_dict() for _, _, item in scored[:top_k]]


class StickerCooldownTracker:
    """按会话控制自动发表情包的冷却频率（最小轮数 + 最小时间间隔），防止刷屏。"""

    def __init__(self, *, min_turns: int = 2, min_seconds: float = 180.0) -> None:
        self.min_turns = max(0, int(min_turns))
        self.min_seconds = max(0.0, float(min_seconds))
        self._lock = threading.Lock()
        self._turns_since_sent: dict[str, int] = {}
        self._last_sent_at: dict[str, float] = {}

    def record_turn(self, conversation_id: str) -> None:
        """记录该会话完成一轮闲聊，推进轮次冷却计数。"""
        with self._lock:
            if conversation_id in self._turns_since_sent:
                self._turns_since_sent[conversation_id] += 1

    def can_send(self, conversation_id: str, *, now_ts: float | None = None) -> bool:
        """判断当前会话是否已过轮次与时间双重冷却，允许附带表情包。"""
        now_value = time.monotonic() if now_ts is None else float(now_ts)
        with self._lock:
            last_ts = self._last_sent_at.get(conversation_id)
            if last_ts is None:
                return True
            turns = self._turns_since_sent.get(conversation_id, 0)
            if turns < self.min_turns:
                return False
            if (now_value - last_ts) < self.min_seconds:
                return False
            return True

    def mark_sent(self, conversation_id: str, *, now_ts: float | None = None) -> None:
        """在表情包实际发出后重置该会话的冷却计数与时间戳。"""
        now_value = time.monotonic() if now_ts is None else float(now_ts)
        with self._lock:
            self._turns_since_sent[conversation_id] = 0
            self._last_sent_at[conversation_id] = now_value


def resolve_sticker_pack_id(db_path: Path | None, sticker_id: str) -> str:
    """查询启用中表情对应的官方商店专辑 pack_id；自定义收藏表情或缺失时返回空串。"""
    sid = str(sticker_id or "").strip()
    if db_path is None or not sid or not _STICKER_ID_RE.fullmatch(sid):
        return ""
    try:
        resolved = db_path.expanduser()
        if not resolved.is_file():
            return ""
        with sqlite3.connect(f"file:{resolved}?mode=ro", uri=True, timeout=2.0) as conn:
            cols = {row[1] for row in conn.execute("PRAGMA table_info(wechat_sticker_index)").fetchall()}
            if "pack_id" not in cols:
                return ""
            row = conn.execute(
                "SELECT pack_id FROM wechat_sticker_index WHERE sticker_id = ? AND enabled = 1 LIMIT 1",
                (sid,),
            ).fetchone()
            return str(row[0] or "").strip() if row else ""
    except sqlite3.Error:
        return ""


def validate_selected_sticker(
    selected_id: Any,
    candidates: list[dict[str, Any]],
) -> str:
    """校验模型选出的 sticker_id 确实命中本轮候选白名单；不合法或未选返回空串。"""
    if not isinstance(selected_id, str):
        return ""
    cleaned = selected_id.strip()
    if not cleaned or not _STICKER_ID_RE.fullmatch(cleaned):
        return ""
    allowed = {str(item.get("sticker_id") or "").strip() for item in candidates if isinstance(item, dict)}
    return cleaned if cleaned in allowed else ""


def roll_sticker_send_dice(
    *,
    min_roll: int = 4,
    sides: int = 6,
    randint_fn: Callable[[int, int], int] = random.randint,
) -> tuple[bool, int]:
    """在已有合法候选且模型选中表情后掷骰子决定是否发送（默认 1~6 点，>3 即 >=4 发）。"""
    sides_value = max(1, int(sides))
    roll = int(randint_fn(1, sides_value))
    return roll >= int(min_roll), roll


__all__ = [
    "DEFAULT_STICKER_INDEX_DB_PATH",
    "STICKER_INDEX_DB_ENV_VAR",
    "StickerCooldownTracker",
    "resolve_sticker_index_db_path",
    "retrieve_sticker_candidates",
    "roll_sticker_send_dice",
    "validate_selected_sticker",
]
