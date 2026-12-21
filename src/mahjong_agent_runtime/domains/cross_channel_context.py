"""跨群聊/私聊受控上下文交接模块（群转私聊 + 私聊转群聊脱敏感知）。

设计边界与安全不变量：
- **群转私聊（Group -> DM）**：仅搬运双方都在场的公开群聊前文（最多 6 条），严禁串入第三人私聊；
  触发前必须校验目标是否为已有好友，非好友绝不强发私聊；
- **私聊转群聊（DM -> Group）**：仅对**当前群发言人本人**最近 30 分钟内的私聊提供最小理解背景，
  明确标记 ``private_only_do_not_disclose=True``，供模型听懂指代但不允许在群公屏复述原文或隐私；
  绝不跨人串入其他人的私聊。
"""

from __future__ import annotations

import re
import threading
import time
from typing import Any

from ..models import now

_DEFAULT_HANDOFF_TTL_SECONDS = 1800.0
_DM_TO_GROUP_RE = re.compile(
    r"(?:私聊|私发|私信|私你|私我|我加你|加你微信|单独聊|单独说|去私聊|私下聊|私下说|私一下)"
)
_BARE_DM_RE = re.compile(r"^(?:@\S+\s*)?私(?:一下|聊|发|你|我)?[啦哈吧呀哦啊！!。.\s]*$")


def detect_group_to_dm_intent(
    *,
    text: str,
    is_owner: bool,
    sender_id: str,
    own_username: str = "",
    quoted_sender_id: str = "",
    mentioned_user_ids: list[str] | None = None,
) -> dict[str, str] | None:
    """识别群内明确的「引用/@ + 转私聊」请求；命中时返回目标用户与触发方向，否则返回 ``None``。"""
    raw = str(text or "").strip()
    if not raw:
        return None
    if not (_DM_TO_GROUP_RE.search(raw) or _BARE_DM_RE.match(raw)):
        return None

    clean_sender = str(sender_id or "").strip()
    clean_owner = str(own_username or "").strip()
    clean_quoted = str(quoted_sender_id or "").strip()
    mentions = [
        str(uid).strip()
        for uid in (mentioned_user_ids or [])
        if str(uid or "").strip()
    ]

    if is_owner:
        # 老板在群里引用某人或 @ 某人说「私聊/私发/我加你」→ 锁定被引用或被 @ 的非本人目标。
        target = ""
        if clean_quoted and clean_quoted != clean_owner:
            target = clean_quoted
        else:
            for uid in mentions:
                if uid != clean_owner:
                    target = uid
                    break
        if not target:
            return None
        return {
            "direction": "owner_to_member",
            "target_user_id": target,
            "trigger_text": raw[:200],
        }

    # 群友在群里引用老板、@ 老板，或无指向其他人的前提下发「私聊/私我/私发」→ 目标是该群友本人。
    other_mentions = [uid for uid in mentions if clean_owner and uid != clean_owner]
    if other_mentions:
        return None
    if clean_quoted and clean_owner and clean_quoted != clean_owner:
        return None
    if not clean_sender or clean_sender == clean_owner:
        return None
    return {
        "direction": "member_to_owner",
        "target_user_id": clean_sender,
        "trigger_text": raw[:200],
    }


def extract_dm_context_for_group_comprehension(
    *,
    recent_dm_turns: list[Any],
    customer_profile_facts: list[str] | None = None,
    max_turns: int = 4,
    max_age_seconds: float = 7 * 86400.0,
    current_time: Any = None,
) -> dict[str, Any] | None:
    """提取当前发言人本人的长期画像事实与近期私聊（默认 7 天内），供内部听懂话题、严禁在公屏泄露。"""
    ref_now = current_time if current_time is not None else now()
    items: list[dict[str, str]] = []
    for turn in (recent_dm_turns or [])[-max(max_turns * 2, 6):]:
        content = str(getattr(turn, "content", "") or "").strip()
        if not content:
            continue
        role_raw = getattr(turn, "role", "")
        role_val = getattr(role_raw, "value", str(role_raw)).lower()
        if role_val not in {"user", "assistant"}:
            continue
        occurred_at = getattr(turn, "occurred_at", None)
        if occurred_at is not None and hasattr(ref_now, "__sub__"):
            try:
                delta = (ref_now - occurred_at).total_seconds()
                if delta > max_age_seconds:
                    continue
            except TypeError:
                pass
        items.append({
            "speaker": "我" if role_val == "assistant" else "对方",
            "text": content[:140],
        })
    selected = items[-max_turns:]
    profile_facts = [
        str(fact).strip()[:160]
        for fact in (customer_profile_facts or [])
        if str(fact or "").strip()
    ][:8]
    if not selected and not profile_facts:
        return None
    return {
        "private_only_do_not_disclose": True,
        "usage_rule": (
            "以下是当前发言人本人的长期熟人画像与近期私聊背景，仅用于你内部全面理解对方是谁、前几天聊过什么；"
            "严禁在群公屏复述私聊原文、泄露任何私人隐私（薪资/婚育/避嫌关系/私人理由/未公开备注或私密背景）；"
            "若内容不宜公开，只泛化轻接或切回私聊。"
        ),
        **({"speaker_profile_facts": profile_facts} if profile_facts else {}),
        **({"recent_dm_turns": selected} if selected else {}),
    }


def contains_private_leak_for_group_reply(
    reply_text: str,
    *,
    internal_remarks: list[str] | None = None,
    dm_private_context: dict[str, Any] | None = None,
) -> str | None:
    """确定性末端防泄密过滤：若群回复照念老板私有备注或复述私聊原句长片段，返回命中原因并禁发。"""
    text = str(reply_text or "").strip()
    if not text:
        return None
    for remark in internal_remarks or []:
        clean_remark = str(remark or "").strip()
        # 完整备注（尤其是带分隔符或 ≥4 字的私有备注）严禁出现在群公屏回复中。
        if len(clean_remark) >= 4 and clean_remark in text:
            return "private_remark_leak"
    if isinstance(dm_private_context, dict):
        for turn in dm_private_context.get("recent_dm_turns") or []:
            raw_dm = str((turn or {}).get("text") or "").strip()
            if len(raw_dm) >= 8 and raw_dm in text:
                return "private_dm_verbatim_leak"
            # 检查 8 字以上连续非空子句片段，防止直接照抄私聊原话。
            for clause in re.split(r"[，。！？!?,.\s]+", raw_dm):
                clean_clause = clause.strip()
                if len(clean_clause) >= 8 and clean_clause in text:
                    return "private_dm_clause_leak"
    return None


class CrossChannelContextTracker:
    """按目标用户维护短期「群转私聊」公开前文交接上下文，带 TTL 自动过期。"""

    def __init__(self, *, ttl_seconds: float = _DEFAULT_HANDOFF_TTL_SECONDS) -> None:
        self._ttl = max(60.0, float(ttl_seconds))
        self._lock = threading.Lock()
        self._handoffs: dict[str, dict[str, Any]] = {}

    def record_group_to_dm_handoff(
        self,
        *,
        target_user_id: str,
        room_id: str,
        room_name: str,
        direction: str,
        trigger_text: str,
        public_context_messages: list[dict[str, str]],
        now_monotonic: float | None = None,
    ) -> dict[str, Any] | None:
        """保存从公开群切到私聊时的公开上下文，供私聊无缝续聊（绝不包含第三人私聊）。"""
        uid = str(target_user_id or "").strip()
        if not uid:
            return None
        ts = time.monotonic() if now_monotonic is None else float(now_monotonic)
        entry = {
            "target_user_id": uid,
            "room_id": str(room_id or "").strip(),
            "room_name": str(room_name or "").strip(),
            "direction": str(direction or "").strip(),
            "trigger_text": str(trigger_text or "").strip()[:200],
            "public_group_context": [
                {
                    "sender": str(item.get("sender") or "群友")[:40],
                    "text": str(item.get("text") or "").strip()[:160],
                }
                for item in (public_context_messages or [])[-6:]
                if str(item.get("text") or "").strip()
            ],
            "recorded_at": now().isoformat(),
            "_monotonic": ts,
        }
        with self._lock:
            self._handoffs[uid] = entry
        return {k: v for k, v in entry.items() if not k.startswith("_")}

    def get_group_to_dm_handoff(
        self,
        target_user_id: str,
        *,
        now_monotonic: float | None = None,
    ) -> dict[str, Any] | None:
        """读取目标用户有效的群转私聊公开前文；超过 TTL 自动清理返回 ``None``。"""
        uid = str(target_user_id or "").strip()
        if not uid:
            return None
        ts = time.monotonic() if now_monotonic is None else float(now_monotonic)
        with self._lock:
            entry = self._handoffs.get(uid)
            if entry is None:
                return None
            if (ts - float(entry["_monotonic"])) > self._ttl:
                self._handoffs.pop(uid, None)
                return None
            return {k: v for k, v in entry.items() if not k.startswith("_")}
