"""熟客长期记忆异步抽取与冲突合并器（ADD / UPDATE / NOOP）。

借鉴 Mem0 抽取合并范式与时间轴失效机制，完全运行在既有 SQLite/Memory Store 上：
- 不阻塞主回复：由后台守护线程在私聊回合后异步执行，带会话级最小增量/冷却防抖；
- 严格按 ``customer_id`` 隔离：任何抽取与替换操作只作用于当前私聊客户；
- 支持 ``owner_confirmed`` 权威标注：老板本人手机插话确认的口径直接沉淀为最高权威事实。
"""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from ..models import ConversationRole, CustomerMemoryFact, now
from ..stores.customer_memory_common import (
    VALID_MEMORY_CATEGORIES,
    VALID_MEMORY_TIERS,
    VALID_SOURCE_ROLES,
    fact_for_model_context,
)

LOGGER = logging.getLogger(__name__)
CONSOLIDATION_PROMPT_PATH = Path(__file__).resolve().parent.parent / "prompts" / "customer_memory_consolidation.md"
_MAX_OPS_PER_RUN = 5
_MAX_CONTENT_CHARS = 120


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """从模型返回文本中容错提取首个 JSON object（兼容 markdown 代码块）。"""
    text = str(raw_text or "").strip()
    if not text:
        return None
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3 and lines[-1].strip().startswith("```"):
            text = "\n".join(lines[1:-1]).strip()
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            try:
                parsed = json.loads(text[start : end + 1])
                return parsed if isinstance(parsed, dict) else None
            except json.JSONDecodeError:
                return None
        return None


def parse_consolidation_operations(raw_text: str) -> list[dict[str, Any]]:
    """校验并规范化模型输出的记忆合并操作列表（仅保留合法 ADD / UPDATE）。"""
    payload = _extract_json_object(raw_text)
    if not isinstance(payload, dict):
        return []
    raw_ops = payload.get("operations")
    if not isinstance(raw_ops, list):
        return []
    cleaned: list[dict[str, Any]] = []
    for item in raw_ops:
        if not isinstance(item, dict):
            continue
        op = str(item.get("op") or "").strip().upper()
        if op not in {"ADD", "UPDATE"}:
            continue
        content = str(item.get("content") or "").strip()
        if len(content) < 2 or len(content) > _MAX_CONTENT_CHARS:
            continue
        tier = str(item.get("tier") or "episodic").strip().lower()
        if tier not in VALID_MEMORY_TIERS:
            tier = "episodic"
        category = str(item.get("category") or "background").strip().lower()
        if category not in VALID_MEMORY_CATEGORIES:
            category = "background"
        source_role = str(item.get("source_role") or "customer").strip().lower()
        if source_role not in VALID_SOURCE_ROLES:
            source_role = "customer"
        target_fact_id = str(item.get("target_fact_id") or "").strip() if op == "UPDATE" else ""
        if op == "UPDATE" and not target_fact_id:
            op = "ADD"
        raw_days = item.get("expires_in_days")
        expires_in_days: int | None = None
        if isinstance(raw_days, (int, float)) and not isinstance(raw_days, bool):
            days_int = int(raw_days)
            if 1 <= days_int <= 365:
                expires_in_days = days_int
        cleaned.append(
            {
                "op": op,
                "target_fact_id": target_fact_id or None,
                "tier": tier,
                "category": category,
                "content": content,
                "source_role": source_role,
                "expires_in_days": expires_in_days,
            }
        )
        if len(cleaned) >= _MAX_OPS_PER_RUN:
            break
    return cleaned


def apply_consolidation_operations(
    store: Any,
    *,
    customer_id: str,
    operations: list[dict[str, Any]],
    source_message_id: str = "",
    current_time: datetime | None = None,
) -> list[CustomerMemoryFact]:
    """将校验后的 ADD / UPDATE 记忆操作安全落库到指定客户名下。"""
    if not customer_id or not operations:
        return []
    ref_time = current_time or now()
    existing_ids = {fact.fact_id for fact in store.list_customer_memory_facts(customer_id, active_only=True, current_time=ref_time)}
    written: list[CustomerMemoryFact] = []
    for item in operations:
        expires_at = (
            ref_time + timedelta(days=int(item["expires_in_days"]))
            if item.get("expires_in_days") is not None
            else None
        )
        if item["op"] == "UPDATE" and item.get("target_fact_id") in existing_ids:
            fact = store.supersede_customer_memory_fact(
                customer_id=customer_id,
                old_fact_id=str(item["target_fact_id"]),
                new_content=item["content"],
                tier=item["tier"],
                category=item["category"],
                source_role=item["source_role"],
                source_message_id=source_message_id,
                valid_from=ref_time.date().isoformat(),
                expires_at=expires_at,
            )
            existing_ids.discard(str(item["target_fact_id"]))
            existing_ids.add(fact.fact_id)
            written.append(fact)
        else:
            fact = store.add_customer_memory_fact(
                customer_id=customer_id,
                content=item["content"],
                tier=item["tier"],
                category=item["category"],
                source_role=item["source_role"],
                source_message_id=source_message_id,
                valid_from=ref_time.date().isoformat(),
                expires_at=expires_at,
            )
            existing_ids.add(fact.fact_id)
            written.append(fact)
    return written


def _known_profile_facts_for_customer(store: Any, customer_id: str) -> list[str]:
    """读取当前客户已建档的稳定画像事实（只读参考，避免记忆整理器与既有档案冲突或重复抽取）。"""
    customers = getattr(store, "customers", None)
    if not isinstance(customers, dict):
        return []
    profile = customers.get(customer_id)
    raw_facts = getattr(profile, "profile_facts", None) if profile is not None else None
    if not isinstance(raw_facts, list):
        return []
    cleaned: list[str] = []
    for item in raw_facts:
        text = str(item or "").strip()
        if text:
            cleaned.append(text[:160])
        if len(cleaned) >= 20:
            break
    return cleaned


def _turn_role_for_consolidation(turn: Any) -> str | None:
    """将历史轮次映射为记忆抽取可见的权威角色（owner_confirmed / customer / agent）。"""
    meta = turn.metadata if isinstance(getattr(turn, "metadata", None), dict) else {}
    if meta.get("context_invalidated") or meta.get("exclude_from_future_context"):
        return None
    if meta.get("reply_author") == "owner" or meta.get("owner_message") is True or meta.get("self_message") is True:
        return "owner_confirmed"
    role = getattr(turn, "role", None)
    if role == ConversationRole.USER:
        return "customer"
    if role == ConversationRole.ASSISTANT:
        return "agent"
    return None


def consolidate_customer_memory(
    *,
    store: Any,
    llm_client: Any,
    conversation_id: str,
    customer_id: str,
    recent_turn_limit: int = 12,
    current_time: datetime | None = None,
) -> list[CustomerMemoryFact]:
    """同步执行一次单客户近期私聊的记忆抽取与合并，返回本次写入/更新的事实列表。"""
    cid = str(customer_id or "").strip()
    if not cid or store is None or llm_client is None:
        return []
    if str(conversation_id or "").startswith(("group:", "wechaty:room:")):
        return []
    ref_time = current_time or now()
    store.expire_stale_customer_memory_facts(current_time=ref_time)

    raw_turns = store.recent_turns(conversation_id, limit=recent_turn_limit)
    dialogue: list[dict[str, str]] = []
    latest_message_id = ""
    for turn in raw_turns:
        mapped_role = _turn_role_for_consolidation(turn)
        text = str(getattr(turn, "content", "") or "").strip()
        if not mapped_role or not text:
            continue
        meta = turn.metadata if isinstance(getattr(turn, "metadata", None), dict) else {}
        if mapped_role in {"customer", "owner_confirmed"} and meta.get("source_message_id"):
            latest_message_id = str(meta["source_message_id"])
        dialogue.append({"role": mapped_role, "text": text[:300]})
    if not dialogue:
        return []

    existing = store.list_customer_memory_facts(cid, active_only=True, current_time=ref_time)
    known_profile_facts = _known_profile_facts_for_customer(store, cid)
    prompt_text = CONSOLIDATION_PROMPT_PATH.read_text(encoding="utf-8")
    user_payload = {
        "current_date": ref_time.date().isoformat(),
        "weekday": ["周一", "周二", "周三", "周四", "周五", "周六", "周日"][ref_time.weekday()],
        "existing_facts": [fact_for_model_context(fact) for fact in existing[:30]],
        **({"known_profile_facts": known_profile_facts} if known_profile_facts else {}),
        "recent_turns": dialogue,
    }
    response = llm_client.complete(
        [
            {"role": "system", "content": prompt_text},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
        ],
        trace_id=f"mem-consolidate:{cid}",
        timeout_seconds=25.0,
    )
    raw_content = response if isinstance(response, str) else str(getattr(response, "content", "") or "")
    operations = parse_consolidation_operations(raw_content)
    if not operations:
        return []
    return apply_consolidation_operations(
        store,
        customer_id=cid,
        operations=operations,
        source_message_id=latest_message_id,
        current_time=ref_time,
    )


class AsyncMemoryConsolidator:
    """后台守护线程异步记忆整理器：防抖触发，零阻塞主回复。"""

    def __init__(self, *, min_interval_seconds: float = 45.0, min_turns_between_runs: int = 2) -> None:
        self._min_interval_seconds = max(0.0, float(min_interval_seconds))
        self._min_turns_between_runs = max(1, int(min_turns_between_runs))
        self._lock = threading.Lock()
        self._pending_counts: dict[str, int] = {}
        self._last_run_at: dict[str, float] = {}
        self._in_flight: set[str] = set()
        self._queue: queue.Queue[tuple[Any, Any, str, str]] = queue.Queue(maxsize=64)
        self._worker: threading.Thread | None = None

    def _ensure_worker(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        self._worker = threading.Thread(target=self._run_loop, name="customer-memory-consolidator", daemon=True)
        self._worker.start()

    def _run_loop(self) -> None:
        while True:
            store, llm_client, conversation_id, customer_id = self._queue.get()
            try:
                consolidate_customer_memory(
                    store=store,
                    llm_client=llm_client,
                    conversation_id=conversation_id,
                    customer_id=customer_id,
                )
            except Exception as exc:  # noqa: BLE001 - 后台记忆整理绝不影响主服务稳定性
                LOGGER.warning("async customer memory consolidation failed customer=%s: %s", customer_id, exc)
            finally:
                with self._lock:
                    self._in_flight.discard(customer_id)
                    self._last_run_at[customer_id] = time.monotonic()
                self._queue.task_done()

    def schedule(
        self,
        *,
        store: Any,
        llm_client: Any,
        conversation_id: str,
        customer_id: str,
        force: bool = False,
    ) -> bool:
        """按防抖策略决定是否投递后台记忆整理任务；返回 True 表示已入队。"""
        cid = str(customer_id or "").strip()
        if not cid or str(conversation_id or "").startswith(("group:", "wechaty:room:")):
            return False
        now_mono = time.monotonic()
        with self._lock:
            self._pending_counts[cid] = self._pending_counts.get(cid, 0) + 1
            if cid in self._in_flight:
                return False
            elapsed = now_mono - self._last_run_at.get(cid, 0.0)
            count = self._pending_counts[cid]
            if not force and count < self._min_turns_between_runs and elapsed < self._min_interval_seconds:
                return False
            self._pending_counts[cid] = 0
            self._in_flight.add(cid)
            self._ensure_worker()
        try:
            self._queue.put_nowait((store, llm_client, conversation_id, cid))
            return True
        except queue.Full:
            with self._lock:
                self._in_flight.discard(cid)
            return False
