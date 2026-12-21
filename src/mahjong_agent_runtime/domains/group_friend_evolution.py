"""普通朋友群角色配置、老板兴趣画像投影与旁路自进化复盘模块。

设计边界：
- **严格隔离**：仅作用于本机私有配置（``group-room-roles.json``）显式标记为 ``friends_casual`` 的测试群，
  绝不污染正经麻将馆约牌群与陌生客户私聊；
- **放开固定窗口、由模型自主收放**：测试朋友群不强制 20 分钟死冷却，结合老板兴趣画像自主决定何时加入、
  何时自然收尾退场；
- **防自劣化两级沉淀**：旁路复盘只落本机 ``group-evolution-lessons.jsonl``，绝不直接改写仓库提示词；
  定期蒸馏压缩为最多 6 条去重、通用的避坑要点写入 ``group-evolution-state.json``，仅回灌给朋友群。
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

from ..models import now
from .owner_voice_harvester import _extract_json_object

_LOCK = threading.Lock()
_MAX_DISTILLED_LESSONS = 6
_DISTILL_EVERY_N = 3
_OBSERVATION_TTL_SECONDS = 600.0
_SUSPECT_FEEDBACK_RE = re.compile(
    r"假人|伪人|人机|机器人|\bAI\b|串台|好假|太假|怪怪的|有点怪|答非所问|没看图|没读图|露馅|不像本人|开智|人工",
    re.IGNORECASE,
)

_REFLECT_SYSTEM_PROMPT = (
    "你是微信群聊拟真度旁路复盘助手。你会看到：Agent 刚才以群主/本人身份在朋友群里发的一句话、"
    "发送前的群聊上下文，以及发送后群友的真实反馈（或本人的介入解释）。\n"
    "请客观判断这次发言是否被群友看出来是 AI、或者显得很假/答非所问/抢话串台。\n"
    "注意区分：\n"
    "- 真实露馅/显得怪（例如没看懂图、接错对象、语气端着、强行端水、莫名其妙扯无关话题）→ exposed_as_ai=true；\n"
    "- 群友只是日常互损拿“假人/人机”开玩笑，但回复本身其实很自然 → reaction_type=teasing_joke, exposed_as_ai=false；\n"
    "- 群友自然接梗或正常聊下去 → reaction_type=natural_accepted, exposed_as_ai=false。\n\n"
    "只输出 JSON object：\n"
    '{"exposed_as_ai": false, "reaction_type": "natural_accepted", "why_exposed": "", "avoid_next_time": ""}\n'
    "要求：avoid_next_time 仅在 exposed_as_ai=true 或 reaction_type=awkward_context 时填写，"
    "必须是 1 条 ≤30 字的通用可复用行为原则，严禁出现具体人名或单句原话。"
)

_DISTILL_SYSTEM_PROMPT = (
    "你是朋友群拟真度教训蒸馏助手。请把多条历史复盘避坑建议去重、合并、抽象，"
    f"提炼为最多 {_MAX_DISTILLED_LESSONS} 条互不矛盾、简短通用的行动要点（每条 ≤28 字），"
    "避免过度约束导致回复变僵硬。\n"
    '只输出 JSON object：{"lessons": ["要点1", "要点2"]}'
)


def get_group_room_role(roles_path: Path | None, room_id: str) -> dict[str, Any]:
    """读取指定群的本机私有角色配置；未配置时默认返回 ``mahjong_venue``。"""
    default: dict[str, Any] = {
        "role": "mahjong_venue",
        "room_name": "",
        "cooldown_seconds": None,
        "min_messages_between": None,
        "evolution_enabled": False,
    }
    rid = str(room_id or "").strip()
    if not rid or roles_path is None or not roles_path.is_file():
        return default
    try:
        raw = json.loads(roles_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default
    rooms = raw.get("rooms") if isinstance(raw, dict) else None
    entry = rooms.get(rid) if isinstance(rooms, dict) else None
    if not isinstance(entry, dict):
        return default
    role = str(entry.get("role") or "mahjong_venue").strip() or "mahjong_venue"
    return {
        "role": role,
        "room_name": str(entry.get("room_name") or "").strip(),
        "cooldown_seconds": entry.get("cooldown_seconds"),
        "min_messages_between": entry.get("min_messages_between"),
        "evolution_enabled": bool(entry.get("evolution_enabled", role == "friends_casual")),
    }


def load_owner_interest_hints(overlay_path: Path | None, *, max_items: int = 6) -> list[str]:
    """从本机私有风格库提取老板兴趣与性格维度，供朋友群判断是否值得主动加入话题。"""
    if overlay_path is None or not overlay_path.is_file():
        return []
    try:
        raw = json.loads(overlay_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    dims = raw.get("persona_dimensions") if isinstance(raw, dict) else None
    if not isinstance(dims, list):
        return []
    hints: list[str] = []
    for item in dims:
        if not isinstance(item, dict):
            continue
        trait = str(item.get("trait") or "").strip()
        guidance = str(item.get("guidance") or "").strip()
        if trait and guidance:
            hints.append(f"{trait}：{guidance}"[:90])
        elif guidance:
            hints.append(guidance[:90])
        if len(hints) >= max_items:
            break
    return hints


def load_distilled_evolution_lessons(state_path: Path | None) -> list[str]:
    """读取已蒸馏的朋友群反 AI 避坑要点（最多 6 条）；文件不存在时返回空列表。"""
    if state_path is None or not state_path.is_file():
        return []
    try:
        raw = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    lessons = raw.get("distilled_lessons") if isinstance(raw, dict) else None
    if not isinstance(lessons, list):
        return []
    return [str(item).strip()[:60] for item in lessons if str(item or "").strip()][:_MAX_DISTILLED_LESSONS]


def _append_lesson_record(lessons_jsonl_path: Path, record: dict[str, Any]) -> None:
    """以 JSONL 追加写入单条旁路复盘证据，便于后续回溯与人工抽检。"""
    lessons_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with lessons_jsonl_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _load_recent_actionable_lessons(lessons_jsonl_path: Path, *, limit: int = 30) -> list[str]:
    """读取最近有效的避坑建议，用于定期蒸馏压缩。"""
    if not lessons_jsonl_path.is_file():
        return []
    collected: list[str] = []
    try:
        for line in lessons_jsonl_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if not isinstance(item, dict):
                continue
            tip = str(item.get("avoid_next_time") or "").strip()
            if tip and (item.get("exposed_as_ai") is True or item.get("reaction_type") == "awkward_context"):
                collected.append(tip)
    except (OSError, ValueError):
        return []
    return collected[-limit:]


def _write_evolution_state(state_path: Path, payload: dict[str, Any]) -> None:
    """原子更新蒸馏后的自进化状态文件，避免并发写坏 JSON。"""
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = state_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, state_path)


def _maybe_distill_lessons(
    *,
    llm_client: Any,
    lessons_jsonl_path: Path,
    state_path: Path,
    trace_id: str,
) -> list[str]:
    """当有效复盘累计达到阈值时，去重蒸馏为最多 6 条通用要点写入状态文件。"""
    actionable = _load_recent_actionable_lessons(lessons_jsonl_path)
    if not actionable:
        return []
    existing_state: dict[str, Any] = {}
    if state_path.is_file():
        try:
            parsed = json.loads(state_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                existing_state = parsed
        except (OSError, ValueError):
            existing_state = {}
    last_count = int(existing_state.get("last_distilled_count") or 0)
    current_distilled = existing_state.get("distilled_lessons")
    if isinstance(current_distilled, list) and current_distilled and (len(actionable) - last_count) < _DISTILL_EVERY_N:
        return [str(x).strip() for x in current_distilled if str(x or "").strip()][:_MAX_DISTILLED_LESSONS]

    distilled: list[str] = []
    if llm_client is not None and len(actionable) > 1:
        try:
            resp = llm_client.complete(
                [
                    {"role": "system", "content": _DISTILL_SYSTEM_PROMPT},
                    {"role": "user", "content": json.dumps({"candidate_lessons": actionable}, ensure_ascii=False)},
                ],
                trace_id=f"{trace_id}:distill",
                timeout_seconds=20.0,
            )
            raw_text = resp if isinstance(resp, str) else str(getattr(resp, "content", "") or "")
            parsed_resp = _extract_json_object(raw_text)
            raw_list = parsed_resp.get("lessons") if isinstance(parsed_resp, dict) else None
            if isinstance(raw_list, list):
                distilled = [str(x).strip()[:60] for x in raw_list if str(x or "").strip()][:_MAX_DISTILLED_LESSONS]
        except Exception:
            distilled = []
    if not distilled:
        # 蒸馏模型不可用时按顺序去重保留最近要点。
        seen: set[str] = set()
        for tip in reversed(actionable):
            if tip not in seen:
                seen.add(tip)
                distilled.append(tip[:60])
            if len(distilled) >= _MAX_DISTILLED_LESSONS:
                break
        distilled.reverse()

    _write_evolution_state(
        state_path,
        {
            "version": 1,
            "updated_at": now().isoformat(),
            "last_distilled_count": len(actionable),
            "distilled_lessons": distilled,
        },
    )
    return distilled


class GroupFriendEvolutionTracker:
    """追踪朋友群内 Agent 发言后的群友反馈，并在疑似露馅或老板救场时触发旁路复盘。"""

    def __init__(self, *, observation_ttl_seconds: float = _OBSERVATION_TTL_SECONDS) -> None:
        self._ttl = max(30.0, float(observation_ttl_seconds))
        self._lock = threading.Lock()
        self._pending: dict[str, dict[str, Any]] = {}

    def record_agent_group_reply(
        self,
        *,
        room_id: str,
        room_name: str,
        reply_text: str,
        context_messages: list[dict[str, str]],
        now_monotonic: float | None = None,
    ) -> None:
        """记录 Agent 刚在朋友群发出的回复，开启对后续群友反应的观察窗口。"""
        rid = str(room_id or "").strip()
        text = str(reply_text or "").strip()
        if not rid or not text:
            return
        ts = time.monotonic() if now_monotonic is None else float(now_monotonic)
        with self._lock:
            self._pending[rid] = {
                "room_id": rid,
                "room_name": str(room_name or "").strip(),
                "agent_reply": text,
                "context_before": list(context_messages[-8:]),
                "sent_monotonic": ts,
                "sent_at": now().isoformat(),
                "followups": [],
                "reflected": False,
            }

    def collect_reflection_snapshot(
        self,
        *,
        room_id: str,
        sender: str,
        text: str,
        is_owner_intervention: bool = False,
        now_monotonic: float | None = None,
    ) -> dict[str, Any] | None:
        """收集群内后续反馈；当命中疑似露馅信号、老板救场或攒够 3 条评价时返回待复盘快照。"""
        rid = str(room_id or "").strip()
        msg = str(text or "").strip()
        if not rid or not msg:
            return None
        ts = time.monotonic() if now_monotonic is None else float(now_monotonic)
        with self._lock:
            entry = self._pending.get(rid)
            if entry is None or entry.get("reflected"):
                return None
            if (ts - float(entry["sent_monotonic"])) > self._ttl:
                self._pending.pop(rid, None)
                return None
            entry["followups"].append(
                {
                    "sender": "我(本人介入)" if is_owner_intervention else str(sender or "群友")[:32],
                    "text": msg[:200],
                    "is_owner_intervention": bool(is_owner_intervention),
                }
            )
            suspect_hit = bool(_SUSPECT_FEEDBACK_RE.search(msg))
            enough_samples = len(entry["followups"]) >= 3
            if not (is_owner_intervention or suspect_hit or enough_samples):
                return None
            entry["reflected"] = True
            return {
                "room_id": entry["room_id"],
                "room_name": entry["room_name"],
                "agent_reply": entry["agent_reply"],
                "context_before": list(entry["context_before"]),
                "followups": list(entry["followups"]),
                "sent_at": entry["sent_at"],
                "trigger": (
                    "owner_intervention"
                    if is_owner_intervention
                    else ("suspect_ai_feedback" if suspect_hit else "followup_batch")
                ),
            }


def run_sidecar_group_reflection(
    *,
    snapshot: dict[str, Any],
    llm_client: Any,
    lessons_jsonl_path: Path,
    state_path: Path,
    trace_recorder: Any = None,
    trace_id: str = "group-evolution",
) -> dict[str, Any] | None:
    """执行一次旁路复盘：分析是否被看出像 AI、落盘证据并按需蒸馏避坑要点。"""
    if llm_client is None or not isinstance(snapshot, dict):
        return None
    payload = {
        "room_name": snapshot.get("room_name", ""),
        "context_before": snapshot.get("context_before", []),
        "agent_reply": snapshot.get("agent_reply", ""),
        "followups_after_reply": snapshot.get("followups", []),
    }
    try:
        response = llm_client.complete(
            [
                {"role": "system", "content": _REFLECT_SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            trace_id=f"{trace_id}:reflect",
            timeout_seconds=20.0,
        )
        raw_content = response if isinstance(response, str) else str(getattr(response, "content", "") or "")
        parsed = _extract_json_object(raw_content)
    except Exception as exc:
        if trace_recorder is not None:
            trace_recorder.record(trace_id, "group_evolution_reflection_failed", {"error": str(exc)}, level="WARN")
        return None
    if not isinstance(parsed, dict):
        return None

    record = {
        "recorded_at": now().isoformat(),
        "room_id": snapshot.get("room_id", ""),
        "room_name": snapshot.get("room_name", ""),
        "trigger": snapshot.get("trigger", ""),
        "agent_reply": snapshot.get("agent_reply", ""),
        "followups": snapshot.get("followups", []),
        "exposed_as_ai": bool(parsed.get("exposed_as_ai")),
        "reaction_type": str(parsed.get("reaction_type") or "unknown").strip(),
        "why_exposed": str(parsed.get("why_exposed") or "").strip()[:200],
        "avoid_next_time": str(parsed.get("avoid_next_time") or "").strip()[:80],
    }
    with _LOCK:
        _append_lesson_record(lessons_jsonl_path, record)
        distilled: list[str] = []
        if record["exposed_as_ai"] or record["reaction_type"] == "awkward_context":
            distilled = _maybe_distill_lessons(
                llm_client=llm_client,
                lessons_jsonl_path=lessons_jsonl_path,
                state_path=state_path,
                trace_id=trace_id,
            )
    if trace_recorder is not None:
        trace_recorder.record(
            trace_id,
            "group_evolution_reflected",
            {
                "room_id": record["room_id"],
                "trigger": record["trigger"],
                "exposed_as_ai": record["exposed_as_ai"],
                "reaction_type": record["reaction_type"],
                "why_exposed": record["why_exposed"],
                "avoid_next_time": record["avoid_next_time"],
                "distilled_count": len(distilled),
            },
        )
    return record
