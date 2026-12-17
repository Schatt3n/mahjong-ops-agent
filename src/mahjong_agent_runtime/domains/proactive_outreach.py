"""私聊主动摇人凑局引擎（ProactiveOutreach）。

支持老板在微信 ``filehelper`` / 自聊里随时发「摇人」或由定时巡检触发，自动筛出合适熟客并生成极简老板口吻问候：
- **双场景**：有缺口桌时精准补位（按档位/烟况/缺口），空池时轻松暖场起局；
- **三道确定性硬底线**：
  1. 深夜免打扰（23:00 ~ 次日 10:00 绝不主动打扰）；
  2. 熟客冷却频控（默认 24 小时内同一人最多主动问 1 次）；
  3. 联动熟客长期记忆（出差/暂不打牌自动跳过）与避嫌关系（桌上有避嫌对象绝不喊）；
- **手机端一键批复**：推极简编号清单到 ``filehelper``，老板回「发」或「发 1 2」按安全间隔逐条发出。
"""

from __future__ import annotations

import random
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from ..models import GameStatus, now

_UNAVAILABLE_MEMORY_RE = re.compile(r"出差|不在本地|在外地|不打牌|打不了|带娃|住院|手术|生病|免打扰|别喊")
_SELECT_INDICES_RE = re.compile(r"^发(?:\s+([0-9\s,，]+))?$")
_CANCEL_OUTREACH_WORDS = frozenset({"算了", "取消", "不发", "取消摇人", "算了不发"})


@dataclass(slots=True)
class OutreachProposalItem:
    """单条待老板批复的主动摇人提案。"""

    index: int
    customer_id: str
    display_name: str
    text: str
    reason: str
    game_id: str = ""


@dataclass(slots=True)
class PendingOutreachBatch:
    """一批待老板在手机端一键批复的主动摇人草案。"""

    batch_id: str
    items: list[OutreachProposalItem]
    created_at: datetime = field(default_factory=now)
    expires_at: datetime = field(default_factory=lambda: now() + timedelta(minutes=30))


class OutreachBatchManager:
    """管理当前待批复的主动摇人批次与客户级防骚扰冷却账本。"""

    def __init__(self, *, cooldown_hours: float = 24.0) -> None:
        self._cooldown_seconds = max(0.0, float(cooldown_hours) * 3600.0)
        self._lock = threading.Lock()
        self._pending: PendingOutreachBatch | None = None
        self._last_contacted: dict[str, datetime] = {}

    def is_in_cooldown(self, customer_id: str, *, current_time: datetime | None = None) -> bool:
        """检查指定熟客是否仍处于主动问候冷却期内。"""
        ref = current_time or now()
        with self._lock:
            last = self._last_contacted.get(customer_id)
            if last is None:
                return False
            return (ref - last).total_seconds() < self._cooldown_seconds

    def mark_contacted(self, customer_id: str, *, current_time: datetime | None = None) -> None:
        """记录已向该熟客发送过一次主动问候，启动冷却计时。"""
        ref = current_time or now()
        with self._lock:
            self._last_contacted[customer_id] = ref

    def set_pending(self, batch: PendingOutreachBatch | None) -> None:
        """保存或清空当前待老板批复的摇人批次。"""
        with self._lock:
            self._pending = batch

    def get_pending(self, *, current_time: datetime | None = None) -> PendingOutreachBatch | None:
        """获取尚未过期的待批复批次；若已过期则自动清理并返回 ``None``。"""
        ref = current_time or now()
        with self._lock:
            if self._pending is None:
                return None
            if self._pending.expires_at <= ref:
                self._pending = None
                return None
            return self._pending


def is_quiet_hours(current_time: datetime | None = None, *, start_hour: int = 23, end_hour: int = 10) -> bool:
    """判断当前是否处于深夜免打扰时段（默认 23:00 ~ 次日 10:00）。"""
    ref = current_time or now()
    hour = ref.hour
    if start_hour > end_hour:
        return hour >= start_hour or hour < end_hour
    return start_hour <= hour < end_hour


def _customer_has_unavailable_memory(store: Any, customer_id: str, *, current_time: datetime) -> bool:
    """检查熟客长期记忆中是否存在出差、暂不打牌或免打扰等不可打状态。"""
    if store is None or not hasattr(store, "list_customer_memory_facts"):
        return False
    try:
        facts = store.list_customer_memory_facts(customer_id, active_only=True, current_time=current_time)
    except Exception:
        return False
    for fact in facts:
        if _UNAVAILABLE_MEMORY_RE.search(str(getattr(fact, "content", "") or "")):
            return True
    return False


def _has_avoid_conflict(store: Any, candidate_id: str, participant_ids: set[str]) -> bool:
    """检查候选人与目标桌已有参与者之间是否存在单向或双向避嫌关系。"""
    if not participant_ids or store is None:
        return False
    rels = getattr(store, "customer_relationships", None)
    if isinstance(rels, dict):
        for rel in rels.values():
            if not getattr(rel, "avoid_playing", False):
                continue
            a = str(getattr(rel, "customer_a_id", "") or "")
            b = str(getattr(rel, "customer_b_id", "") or "")
            if (a == candidate_id and b in participant_ids) or (b == candidate_id and a in participant_ids):
                return True
    if hasattr(store, "relationships_for_customer"):
        try:
            for rel in store.relationships_for_customer(candidate_id):
                if not getattr(rel, "avoid_playing", False):
                    continue
                a = str(getattr(rel, "customer_a_id", "") or "")
                b = str(getattr(rel, "customer_b_id", "") or "")
                if (a == candidate_id and b in participant_ids) or (b == candidate_id and a in participant_ids):
                    return True
        except Exception:
            pass
    return False


def _game_joined_seats(game: Any) -> int:
    """按真实 Game 聚合的在席参与者统计当前已占座位数。"""
    participants = getattr(game, "participants", None) or []
    return sum(
        int(getattr(p, "seat_count", 1) or 1)
        for p in participants
        if getattr(p, "status", "joined") in {"joined", "confirmed"}
    )


def _format_gap_invite_text(game: Any, *, custom_hint: str = "") -> str:
    """基于缺口桌事实拼出极简自然老板口吻短句。"""
    if custom_hint:
        return f"{custom_hint}，来不？"
    parts: list[str] = []
    start_time = getattr(game, "planned_start_at", None)
    if isinstance(start_time, datetime):
        parts.append(f"{start_time.hour}点" if start_time.minute == 0 else start_time.strftime("%H:%M"))
    req = getattr(game, "requirement", None) if isinstance(getattr(game, "requirement", None), dict) else {}
    stake = str(req.get("stake_level") or req.get("stake") or "").strip()
    if stake:
        parts.append(stake)
    smoking = str(req.get("smoking_policy") or req.get("smoking") or "").strip()
    if smoking in {"non_smoking", "no_smoking", "无烟"}:
        parts.append("无烟")
    elif smoking in {"smoking_allowed", "smoking", "有烟"}:
        parts.append("有烟")
    current_count = _game_joined_seats(game)
    max_players = int(getattr(game, "seats_total", 4) or 4)
    missing = max(1, max_players - current_count)
    gap_label = f"{current_count}缺{missing}" if current_count > 0 else "起桌"
    parts.append(gap_label)
    prefix = "".join(parts)
    return f"今晚{prefix}，打不？" if prefix else "今晚有局缺人，打不？"


def _format_empty_pool_text(current_time: datetime, *, custom_hint: str = "") -> str:
    """空池暖场时的极简老板问候短句。"""
    if custom_hint:
        return f"{custom_hint}，打不？"
    if current_time.hour < 16:
        return "下午有空出来摸两把不？"
    return "今晚打不打？"


def build_proactive_outreach_batch(
    *,
    store: Any,
    manager: OutreachBatchManager,
    allowed_recipients: list[dict[str, str]] | None = None,
    custom_hint: str = "",
    max_candidates: int = 5,
    current_time: datetime | None = None,
    enforce_quiet_hours: bool = True,
) -> tuple[PendingOutreachBatch | None, str]:
    """生成一批经过防骚扰、冷却、避嫌与熟客记忆过滤的主动摇人提案。

    返回 ``(batch, status_reason)``：``batch`` 为 ``None`` 时 ``status_reason`` 说明具体跳过原因。
    """
    ref = current_time or now()
    if enforce_quiet_hours and is_quiet_hours(ref):
        return None, "quiet_hours"

    # 1. 查找最需要补位的 forming 缺口桌（如有）。
    target_game = None
    participant_ids: set[str] = set()
    active_games = []
    if hasattr(store, "list_games"):
        try:
            active_games = list(store.list_games())
        except Exception:
            active_games = []
    elif hasattr(store, "games") and isinstance(store.games, dict):
        active_games = list(store.games.values())
    forming = [
        g for g in active_games
        if getattr(g, "status", None) == GameStatus.FORMING
        and _game_joined_seats(g) < int(getattr(g, "seats_total", 4) or 4)
    ]
    if forming:
        forming.sort(key=_game_joined_seats, reverse=True)
        target_game = forming[0]
        participant_ids = {
            str(getattr(p, "customer_id", "") or "")
            for p in (getattr(target_game, "participants", None) or [])
            if getattr(p, "status", "joined") in {"joined", "confirmed"}
        }

    # 2. 收集候选熟客：显式传入授权名单时严格 fail-closed（空名单直接返回，绝不回退全量客户池）。
    raw_pool: list[tuple[str, str]] = []
    seen_ids: set[str] = set()
    if allowed_recipients is not None:
        for item in allowed_recipients:
            cid = str(item.get("customer_id") or item.get("id") or "").strip()
            name = str(item.get("display_name") or item.get("displayName") or cid).strip()
            if cid and cid != "filehelper" and not cid.endswith("@chatroom") and cid not in seen_ids:
                seen_ids.add(cid)
                raw_pool.append((cid, name))
    else:
        for cid, profile in getattr(store, "customers", {}).items():
            cid_str = str(cid or "").strip()
            if not cid_str or cid_str == "filehelper" or cid_str.endswith("@chatroom") or cid_str in seen_ids:
                continue
            seen_ids.add(cid_str)
            name = str(getattr(profile, "display_name", "") or cid_str).strip()
            raw_pool.append((cid_str, name))

    if not raw_pool:
        return None, "no_candidates"

    proposals: list[OutreachProposalItem] = []
    for cid, name in raw_pool:
        if len(proposals) >= max_candidates:
            break
        if cid in participant_ids:
            continue
        if manager.is_in_cooldown(cid, current_time=ref):
            continue
        if _customer_has_unavailable_memory(store, cid, current_time=ref):
            continue
        if target_game is not None and _has_avoid_conflict(store, cid, participant_ids):
            continue
        text = (
            _format_gap_invite_text(target_game, custom_hint=custom_hint)
            if target_game is not None
            else _format_empty_pool_text(ref, custom_hint=custom_hint)
        )
        proposals.append(
            OutreachProposalItem(
                index=len(proposals) + 1,
                customer_id=cid,
                display_name=name,
                text=text,
                reason="缺口桌补位" if target_game is not None else "空池暖场",
                game_id=str(getattr(target_game, "game_id", "") or "") if target_game is not None else "",
            )
        )

    if not proposals:
        return None, "all_filtered_by_safety_guards"

    batch = PendingOutreachBatch(
        batch_id=f"outreach_{int(ref.timestamp())}",
        items=proposals,
        created_at=ref,
        expires_at=ref + timedelta(minutes=30),
    )
    manager.set_pending(batch)
    return batch, "ok"


def format_outreach_batch_for_owner(batch: PendingOutreachBatch) -> str:
    """将待批复的主动摇人清单格式化为适合微信 ``filehelper`` 阅读的极简短消息。"""
    lines = [f"[旁路] 拟主动问打牌（{len(batch.items)}人）："]
    for item in batch.items:
        lines.append(f"{item.index}. {item.display_name}：{item.text}")
    lines.append("回「发」全发，或「发 1 2」选发，回「算了」取消")
    return "\n".join(lines)


def parse_owner_outreach_approval(text: str) -> tuple[str, list[int]]:
    """解析老板在 ``filehelper`` 对待发清单的批复：返回 ``(action, selected_indices)``。"""
    raw = str(text or "").strip()
    if raw in _CANCEL_OUTREACH_WORDS:
        return "cancel", []
    match = _SELECT_INDICES_RE.match(raw)
    if not match:
        return "none", []
    num_part = (match.group(1) or "").strip()
    if not num_part:
        return "send_all", []
    indices: list[int] = []
    for tok in re.split(r"[\s,，]+", num_part):
        if tok.isdigit():
            val = int(tok)
            if val >= 1 and val not in indices:
                indices.append(val)
    return ("send_selected", indices) if indices else ("none", [])


def execute_outreach_batch(
    *,
    batch: PendingOutreachBatch,
    selected_indices: list[int] | None,
    manager: OutreachBatchManager,
    send_dm: Callable[[str, str, str], bool],
    min_delay_seconds: float = 2.0,
    max_delay_seconds: float = 4.0,
    current_time: datetime | None = None,
) -> dict[str, Any]:
    """按安全间隔逐条发送老板批复的主动摇人消息，并写入冷却账本。"""
    targets = (
        [item for item in batch.items if item.index in set(selected_indices)]
        if selected_indices
        else list(batch.items)
    )
    sent_names: list[str] = []
    failed_names: list[str] = []
    ref = current_time or now()
    for idx, item in enumerate(targets):
        if idx > 0 and max_delay_seconds > 0:
            delay = random.uniform(max(0.0, min_delay_seconds), max(min_delay_seconds, max_delay_seconds))
            if delay > 0:
                time.sleep(delay)
        ok = False
        try:
            ok = bool(send_dm(item.customer_id, item.text, f"{batch.batch_id}:{item.index}"))
        except Exception:
            ok = False
        if ok:
            manager.mark_contacted(item.customer_id, current_time=ref)
            sent_names.append(item.display_name)
        else:
            failed_names.append(item.display_name)
    manager.set_pending(None)
    return {"sent_count": len(sent_names), "sent_names": sent_names, "failed_names": failed_names}
