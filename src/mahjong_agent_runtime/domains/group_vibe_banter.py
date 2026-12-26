"""受控群聊活人暖场引擎（GroupVibeBanter）。

设计边界：
- **绝对隔离**：仅接收群内最近公开消息与公开看板摘要，零私聊上下文、零客户记忆、零工具写权限；
- **强冷却防刷屏**：同群在冷却窗口（默认 20 分钟）内最多暖场 1 句，且必须间隔足够多新群消息，
  点热气氛后立刻退场把舞台让给群友；
- **确定性前置拦截**：点名他人（``@某人``）、收款/转账/二维码、撤回消息、纯短表情直接跳过不调模型；
- **全过公开审查**：生成的 1 句暖场话术必须通过外层 ``review_customer_visible_content`` 与末端合同过滤。
"""

from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path
from typing import Any

from .context_builders.sticker_rag import validate_selected_sticker
from .owner_voice_harvester import _extract_json_object

GROUP_VIBE_PROMPT_PATH = Path(__file__).resolve().parent.parent / "prompts" / "group_vibe_banter.md"

# 确定性前置静默规则：点名具体他人、收款/扫码、撤回或纯占位一律不插嘴。
_MENTION_OTHER_RE = re.compile(r"@(?!所有人\b|all\b)\S+", re.IGNORECASE)
_PAYMENT_OR_PRIVATE_RE = re.compile(r"收款码|二维码|转账|微信转|支付宝|发红包|🐴发出来|码发出来|我扫|转给你|AA")
_RECALL_OR_SYSTEM_RE = re.compile(r"^\s*\[(?:message recalled|撤回|系统|type=\d+)\]\s*$", re.IGNORECASE)
_HAS_MEANINGFUL_CHAR_RE = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]")
_SPAM_NORM_RE = re.compile(r"[\s，。！？、,.!?;；:：\"'“”‘’\[\]（）()~\-—…]+")


def _is_repeated_short_spam_bait(
    current_text: str,
    recent_public_messages: list[dict[str, str]],
) -> bool:
    """确定性密集同词刷屏退场护栏：仅在短窗口内连续刷屏（已出现 >=2 次）且我方已回应过时才硬拦截，避免把普通调侃词变成机械停止器。"""
    norm_cur = _SPAM_NORM_RE.sub("", str(current_text or "")).lower()
    if not norm_cur or len(norm_cur) > 8:
        return False
    recent = [item for item in (recent_public_messages or [])[-8:] if isinstance(item, dict)]
    last_same_idx = -1
    same_count = 0
    for idx, item in enumerate(recent):
        norm_msg = _SPAM_NORM_RE.sub("", str(item.get("text") or "")).lower()
        if norm_msg == norm_cur:
            same_count += 1
            last_same_idx = idx
    if same_count < 2 or last_same_idx < 0:
        return False
    # 仅在短窗口内已被连续刷过 >=2 次且我方发过言时，第 3 次起才确定性冷处理，前两次交给模型按心情自主判断。
    return any(str(item.get("sender") or "").strip() == "我" for item in recent[last_same_idx + 1 :])


class GroupVibeCooldownTracker:
    """按群维护暖场冷却：防止老板在群里连刷抢话，确保点热气氛即退场。

    支持可选的连续发言衰减阻尼（``burst_cooldown_schedule``）：当同一群在
    ``burst_window_seconds`` 内连续发言多次时，按档位逐步拉长冷静时间，
    避免把群聊变成句句必回的辩论发球机。
    """

    def __init__(
        self,
        *,
        min_seconds: float = 1200.0,
        min_messages_between: int = 3,
        burst_window_seconds: float = 0.0,
        burst_cooldown_schedule: tuple[float, ...] = (),
    ) -> None:
        self._min_seconds = max(0.0, float(min_seconds))
        self._min_messages_between = max(1, int(min_messages_between))
        self._burst_window_seconds = max(0.0, float(burst_window_seconds))
        self._burst_cooldown_schedule = tuple(max(0.0, float(item)) for item in burst_cooldown_schedule)
        self._lock = threading.Lock()
        self._last_sent_at: dict[str, float] = {}
        self._cooldown_until: dict[str, float] = {}
        self._messages_since_sent: dict[str, int] = {}
        self._recent_sent_times: dict[str, list[float]] = {}

    def record_group_message(self, room_id: str) -> None:
        """记录群内收到一条非老板新消息。"""
        rid = str(room_id or "").strip()
        if not rid:
            return
        with self._lock:
            self._messages_since_sent[rid] = self._messages_since_sent.get(rid, 0) + 1

    def can_banter(self, room_id: str, *, now_monotonic: float | None = None) -> bool:
        """判断当前群是否已过暖场冷却期。"""
        rid = str(room_id or "").strip()
        if not rid:
            return False
        now_val = time.monotonic() if now_monotonic is None else float(now_monotonic)
        with self._lock:
            last_at = self._last_sent_at.get(rid)
            if last_at is None:
                return True
            until = self._cooldown_until.get(rid, last_at + self._min_seconds)
            if now_val < until:
                return False
            return self._messages_since_sent.get(rid, 0) >= self._min_messages_between

    def mark_sent(self, room_id: str, *, now_monotonic: float | None = None) -> None:
        """记录本群刚发过一次暖场接梗，立即锁定本次冷却截止时间。"""
        rid = str(room_id or "").strip()
        if not rid:
            return
        now_val = time.monotonic() if now_monotonic is None else float(now_monotonic)
        with self._lock:
            self._last_sent_at[rid] = now_val
            self._messages_since_sent[rid] = 0
            required_seconds = self._min_seconds
            if self._burst_window_seconds > 0.0 and self._burst_cooldown_schedule:
                history = [
                    ts for ts in self._recent_sent_times.get(rid, ())
                    if (now_val - ts) <= self._burst_window_seconds
                ]
                history.append(now_val)
                self._recent_sent_times[rid] = history
                idx = min(len(history) - 1, len(self._burst_cooldown_schedule) - 1)
                required_seconds = max(self._min_seconds, self._burst_cooldown_schedule[idx])
            self._cooldown_until[rid] = now_val + required_seconds


def precheck_group_vibe_candidate(
    text: str,
    *,
    min_length: int = 3,
    self_mention_names: list[str] | tuple[str, ...] = (),
    mentions_self: bool | None = None,
    mentioned_user_ids: list[str] | tuple[str, ...] = (),
) -> tuple[bool, str]:
    """确定性前置过滤：点名具体他人、要收款码、撤回或极短无意义文本直接静默跳过；点名老板本人放行。

    优先依据微信协议底层的结构化 ``mentions_self`` / ``mentioned_user_ids``（精确到 wxid），
    避免纯不可见空白昵称在文本正则下误判；无结构化数据时回退到清洗控制字符后的文本 @ 匹配。
    """
    raw = str(text or "").strip()
    if len(raw) < max(1, int(min_length)):
        return False, "too_short"
    if _RECALL_OR_SYSTEM_RE.match(raw):
        return False, "recalled_or_system"
    if not _HAS_MEANINGFUL_CHAR_RE.search(raw):
        return False, "pure_punctuation"
    has_structured_mentions = bool(mentioned_user_ids) or (mentions_self is True)
    if has_structured_mentions:
        if mentions_self is not True:
            return False, "mentions_specific_person"
    elif _MENTION_OTHER_RE.search(raw):
        # 清洗消息原文中的不可见控制字符（如微信群名片开头携带的 \x7f DEL），避免 @老板本人 被误判为 @他人。
        cleaned_raw = "".join(ch for ch in raw if ord(ch) >= 32 and ord(ch) != 127)
        self_names = [
            "".join(ch for ch in str(n or "") if ord(ch) >= 32 and ord(ch) != 127).strip()
            for n in (self_mention_names or ())
        ]
        self_names = [n for n in self_names if n]
        mentions_self_by_text = any(
            (f"@{name}" in cleaned_raw) or (f"@ {name}" in cleaned_raw) or (f"@\u2005{name}" in cleaned_raw)
            for name in self_names
        )
        if not mentions_self_by_text:
            return False, "mentions_specific_person"
    if _PAYMENT_OR_PRIVATE_RE.search(raw):
        return False, "payment_or_qr_code"
    return True, "ok"


def evaluate_group_vibe_banter(
    *,
    llm_client: Any,
    room_id: str,
    current_text: str,
    recent_public_messages: list[dict[str, str]],
    room_name: str = "",
    room_role: str = "mahjong_venue",
    room_background: str = "",
    owner_mood_context: str = "",
    current_sender: str = "",
    current_time: str = "",
    board_summary: str = "",
    cooldown: GroupVibeCooldownTracker | None = None,
    sticker_candidates: list[dict[str, Any]] | None = None,
    banter_mode_hint: str = "",
    owner_persona_hints: list[str] | None = None,
    evolution_lessons: list[str] | None = None,
    room_member_hints: list[str] | None = None,
    self_mention_names: list[str] | tuple[str, ...] = (),
    mentions_self: bool | None = None,
    mentioned_user_ids: list[str] | tuple[str, ...] = (),
    mentioned_targets: list[str] | None = None,
    dm_private_context: dict[str, Any] | None = None,
    min_text_length: int = 3,
    trace_id: str = "group-vibe-banter",
) -> dict[str, Any]:
    """评估是否值得在托管群轻松接 1 句活跃气氛；返回 ``{should_reply, reply_to_user, sticker_id, reasoning_summary, reason}``。"""
    allowed, reason = precheck_group_vibe_candidate(
        current_text,
        min_length=min_text_length,
        self_mention_names=self_mention_names,
        mentions_self=mentions_self,
        mentioned_user_ids=mentioned_user_ids,
    )
    if not allowed:
        return {"should_reply": False, "reply_to_user": "", "sticker_id": "", "reasoning_summary": "", "reason": reason}
    if _is_repeated_short_spam_bait(current_text, recent_public_messages):
        return {"should_reply": False, "reply_to_user": "", "sticker_id": "", "reasoning_summary": "", "reason": "repeated_spam_bait"}
    if cooldown is not None and not cooldown.can_banter(room_id):
        return {"should_reply": False, "reply_to_user": "", "sticker_id": "", "reasoning_summary": "", "reason": "cooldown_active"}
    if llm_client is None:
        return {"should_reply": False, "reply_to_user": "", "sticker_id": "", "reasoning_summary": "", "reason": "llm_unavailable"}

    prompt_text = GROUP_VIBE_PROMPT_PATH.read_text(encoding="utf-8")
    candidates = [item for item in (sticker_candidates or []) if isinstance(item, dict)]
    persona_hints = [str(item).strip() for item in (owner_persona_hints or []) if str(item or "").strip()][:24]
    lessons = [str(item).strip() for item in (evolution_lessons or []) if str(item or "").strip()][:12]
    member_hints = [str(item).strip() for item in (room_member_hints or []) if str(item or "").strip()][:12]
    resolved_mentions = [str(item).strip()[:80] for item in (mentioned_targets or []) if str(item or "").strip()][:8]
    payload = {
        **({"room_name": str(room_name).strip()[:60]} if str(room_name or "").strip() else {}),
        **({"room_role": str(room_role).strip()} if str(room_role or "").strip() else {}),
        **({"room_background": str(room_background).strip()[:240]} if str(room_background or "").strip() else {}),
        **({"owner_mood_context": str(owner_mood_context).strip()[:160]} if str(owner_mood_context or "").strip() else {}),
        "board_summary": str(board_summary or "").strip()[:400],
        "recent_public_messages": [
            {
                "sender": str(item.get("sender") or "群友")[:48],
                "text": str(item.get("text") or "").strip()[:160],
                **({"time": str(item.get("time") or "").strip()[:16]} if str(item.get("time") or "").strip() else {}),
            }
            for item in recent_public_messages[-18:]
            if str(item.get("text") or "").strip()
        ],
        **({"current_sender": str(current_sender).strip()[:48]} if str(current_sender or "").strip() else {}),
        **({"current_time": str(current_time).strip()[:16]} if str(current_time or "").strip() else {}),
        "current_message": str(current_text).strip()[:200],
        **({"mentioned_targets": resolved_mentions} if resolved_mentions else {}),
        **({"owner_persona_hints": persona_hints} if persona_hints else {}),
        **({"room_member_hints": member_hints} if member_hints else {}),
        **({"dm_private_context_for_comprehension": dm_private_context} if isinstance(dm_private_context, dict) and dm_private_context else {}),
        **({"evolution_lessons": lessons} if lessons else {}),
        **({"sticker_candidates": candidates} if candidates else {}),
        **({"banter_mode": "sichuan_roast_enabled", "banter_mode_hint": banter_mode_hint} if banter_mode_hint else {}),
    }
    response = llm_client.complete(
        [
            {"role": "system", "content": prompt_text},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        trace_id=trace_id,
        timeout_seconds=15.0,
    )
    raw_content = response if isinstance(response, str) else str(getattr(response, "content", "") or "")
    parsed = _extract_json_object(raw_content)
    inner_feeling = str((parsed or {}).get("inner_feeling") or "").strip()[:80]
    if not isinstance(parsed, dict) or parsed.get("should_reply") is not True:
        return {
            "should_reply": False,
            "reply_to_user": "",
            "sticker_id": "",
            "inner_feeling": inner_feeling,
            "reasoning_summary": str((parsed or {}).get("reasoning_summary") or ""),
            "reason": "model_declined",
        }
    reply = str(parsed.get("reply_to_user") or "").strip()
    # 群聊暖场强制单句短文本（≤40 字、不换行），防止长篇大论。
    if not reply or len(reply) > 40 or "\n" in reply:
        return {
            "should_reply": False,
            "reply_to_user": "",
            "sticker_id": "",
            "inner_feeling": inner_feeling,
            "reasoning_summary": str(parsed.get("reasoning_summary") or ""),
            "reason": "reply_exceeds_single_short_line",
        }
    selected_sticker_id = validate_selected_sticker(parsed.get("sticker_id"), candidates) if candidates else ""
    raw_should_quote = parsed.get("should_quote")
    should_quote = raw_should_quote if isinstance(raw_should_quote, bool) else None
    return {
        "should_reply": True,
        "reply_to_user": reply,
        "sticker_id": selected_sticker_id,
        "should_quote": should_quote,
        "inner_feeling": inner_feeling,
        "reasoning_summary": str(parsed.get("reasoning_summary") or ""),
        "reason": "approved_candidate",
    }
