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
_OBSERVATION_TTL_SECONDS = 900.0
_MAX_DYNAMIC_INTERESTS = 6
_INTEREST_SUMMARIZE_EVERY_N = 8
_INTEREST_INITIAL_MIN_SAMPLES = 4
_SUSPECT_FEEDBACK_RE = re.compile(
    r"假人|伪人|人机|机器人|\bAI\b|串台|好假|太假|怪怪的|有点怪|答非所问|没看图|没读图|露馅|不像本人|开智|人工",
    re.IGNORECASE,
)

_REFLECT_SYSTEM_PROMPT = (
    "你是微信群聊拟真度旁路复盘助手。你会看到：Agent 刚才以群主/本人身份在朋友群里发的一句话、"
    "发送前的群聊上下文，以及发送后群友的真实反馈或本人（我）的介入点评。\n"
    "请先核对归因相关性，再客观判断这次发言是否被群友看出来是 AI、或者显得很假/答非所问/抢话串台。\n"
    "注意区分：\n"
    "- **先防归因错位**：若后续群友或本人（我）的发言明显是在回应另一条新消息或新话题，与 `agent_reply` 无关 → reaction_type=unrelated, exposed_as_ai=false, avoid_next_time 留空；\n"
    "- 若出现「我(本人介入/点评)」且明确针对 `agent_reply`，本人的评价与纠偏权重最高：本人指出哪里像 AI、哪里答非所问或解释露馅原因 → exposed_as_ai=true；\n"
    "- 真实露馅/显得怪（例如没看懂图、接错对象、语气端着、强行端水、莫名其妙扯无关话题）→ exposed_as_ai=true；\n"
    "- 群友只是日常互损拿“假人/人机”开玩笑，但回复本身其实很自然 → reaction_type=teasing_joke, exposed_as_ai=false；\n"
    "- 群友自然接梗或本人称赞回复自然精准 → reaction_type=natural_accepted, exposed_as_ai=false。\n\n"
    "只输出 JSON object：\n"
    '{"exposed_as_ai": false, "reaction_type": "natural_accepted", "why_exposed": "", "avoid_next_time": "", "member_alias_facts": []}\n'
    "要求：avoid_next_time 仅在 exposed_as_ai=true 或 reaction_type=awkward_context 时填写，"
    "必须是 1 条 ≤30 字的通用可复用行为原则，严禁出现具体人名或单句原话；"
    "若对话中明确指出了本群某位成员的外号/缩写指代（例如某外号对应某群友真实姓名/昵称、不是本人），可将其提炼为简短事实放入 member_alias_facts（每条 ≤30 字；不要记录“某位成员/某个群友的外号”等空洞废话），否则返回空数组。"
)

_INTEREST_SUMMARY_SYSTEM_PROMPT = (
    "你是个人兴趣话题提炼助手。你会看到真人在微信群里主动发言或回复群友的多条近期记录（含少量前文）。\n"
    f"请提炼出他真正感兴趣、愿意主动参与讨论的最多 {_MAX_DYNAMIC_INTERESTS} 个高频话题或关注领域"
    "（每条 ≤24 字，简洁具体，如「股票/量化交易与盘面异动」「AI Agent 与实用工具」「大厂八卦与职场吐槽」）。\n"
    "过滤掉纯寒暄、纯骂战口癖、无意义短词和具体私人隐私细节。\n"
    '只输出 JSON object：{"topics": ["话题1", "话题2"]}'
)

_DISTILL_SYSTEM_PROMPT = (
    "你是朋友群拟真度教训蒸馏助手。请把多条历史复盘避坑建议去重、合并、抽象，"
    f"提炼为最多 {_MAX_DISTILLED_LESSONS} 条互不矛盾、简短通用的行动要点（每条 ≤28 字），"
    "避免过度约束导致回复变僵硬。\n"
    '只输出 JSON object：{"lessons": ["要点1", "要点2"]}'
)

def _time_of_day_energy_hint(current_time: Any = None) -> str:
    """按本地时区的星期与时间段生成中性客观的时段参考，不替模型硬塞情绪剧本。"""
    local_now = now()
    dt = current_time if current_time is not None else local_now
    if hasattr(dt, "tzinfo") and dt.tzinfo is not None and local_now.tzinfo is not None:
        dt = dt.astimezone(local_now.tzinfo)
    hour = int(getattr(dt, "hour", 12))
    weekday = int(dt.weekday()) if hasattr(dt, "weekday") else 0
    is_weekend = weekday >= 5

    if 0 <= hour < 6:
        return "周末深夜/凌晨" if is_weekend else "工作日深夜/凌晨"
    if 6 <= hour < 9:
        return "周末早上" if is_weekend else "工作日早上"
    if 9 <= hour < 12:
        return "周末上午" if is_weekend else "工作日上午（上班时段）"
    if 12 <= hour < 14:
        return "周末中午" if is_weekend else "工作日午休/饭点"
    if 14 <= hour < 18:
        return "周末下午" if is_weekend else "工作日下午（上班时段）"
    if 18 <= hour < 22:
        return "周末傍晚/晚上" if is_weekend else "工作日下班后/晚上"
    return "周末夜里" if is_weekend else "工作日睡前夜里"


class GroupMoodStateTracker:
    """按群维护老铁闲聊的动态情绪余温（带 TTL 自动衰减），绝不作用于麻将馆营业群。"""

    def __init__(self, *, default_ttl_seconds: float = 1800.0) -> None:
        self._default_ttl = max(60.0, float(default_ttl_seconds))
        self._lock = threading.Lock()
        self._states: dict[str, dict[str, Any]] = {}

    def record_feeling(
        self,
        room_id: str,
        feeling: str,
        *,
        ttl_seconds: float | None = None,
        now_monotonic: float | None = None,
    ) -> bool:
        """记录本轮实际回复时产生的内心反应作为短期情绪余温。"""
        rid = str(room_id or "").strip()
        clean = str(feeling or "").strip()[:80]
        if not rid or not clean:
            return False
        ts = time.monotonic() if now_monotonic is None else float(now_monotonic)
        ttl = self._default_ttl if ttl_seconds is None else max(60.0, float(ttl_seconds))
        with self._lock:
            self._states[rid] = {"feeling": clean, "expires_at": ts + ttl}
        return True

    def get_mood_context(
        self,
        room_id: str,
        *,
        current_time: Any = None,
        now_monotonic: float | None = None,
    ) -> str:
        """返回融合当前作息底色与未过期情绪余温的简短状态描述。"""
        rid = str(room_id or "").strip()
        ts = time.monotonic() if now_monotonic is None else float(now_monotonic)
        carry_over = ""
        if rid:
            with self._lock:
                entry = self._states.get(rid)
                if entry is not None:
                    if ts <= float(entry["expires_at"]):
                        carry_over = str(entry.get("feeling") or "").strip()
                    else:
                        self._states.pop(rid, None)
        base = _time_of_day_energy_hint(current_time)
        if carry_over:
            return f"当下时段：{base}（仅作背景参考，不必硬提）；近期情绪余温：{carry_over}"
        return f"当下时段：{base}（仅作背景参考，不必硬提）"


def get_group_room_role(roles_path: Path | None, room_id: str) -> dict[str, Any]:
    """读取指定群的本机私有角色与群背景配置；未配置时默认返回 ``mahjong_venue``。"""
    default: dict[str, Any] = {
        "role": "mahjong_venue",
        "room_name": "",
        "room_background": "",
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
        "room_background": str(entry.get("room_background") or "").strip()[:240],
        "cooldown_seconds": entry.get("cooldown_seconds"),
        "min_messages_between": entry.get("min_messages_between"),
        "evolution_enabled": bool(entry.get("evolution_enabled", role == "friends_casual")),
    }


def load_owner_dynamic_interests(topics_path: Path | None) -> list[str]:
    """读取从老板群聊主动发言中自动提炼出的动态兴趣话题（最多 6 条）。"""
    if topics_path is None or not topics_path.is_file():
        return []
    try:
        raw = json.loads(topics_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    topics = raw.get("topics") if isinstance(raw, dict) else None
    if not isinstance(topics, list):
        return []
    return [str(item).strip()[:40] for item in topics if str(item or "").strip()][:_MAX_DYNAMIC_INTERESTS]


def load_owner_interest_hints(
    overlay_path: Path | None,
    *,
    dynamic_topics_path: Path | None = None,
    friends_style_path: Path | None = None,
    max_items: int = 24,
) -> list[str]:
    """合并本机静态风格/多维性格/调侃范例与群聊动态兴趣话题，供朋友群判断节奏与自由发挥。

    当存在独立的朋友群风格文件 ``friends_style_path`` 时，优先使用其中的老铁群真人配置：
    按「基础背景与习惯 (`style_notes`) -> CAPS 情境性格维度 (`persona_traits`) -> 精选范例 (`dialogue_examples`)」
    顺序装配，避免把麻将馆对客的“礼貌分寸”串进熟人吹水群，也避免单一互损风格被过度放大。
    """
    hints: list[str] = []
    loaded_friends_style = False
    if friends_style_path is not None and friends_style_path.is_file():
        try:
            friends_raw = json.loads(friends_style_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            friends_raw = {}
        if isinstance(friends_raw, dict):
            notes = friends_raw.get("style_notes")
            if isinstance(notes, list):
                for note in notes:
                    text = str(note or "").strip()
                    if text:
                        hints.append(text[:140])
                        loaded_friends_style = True
            traits = friends_raw.get("persona_traits")
            if isinstance(traits, list):
                formatted_traits: list[str] = []
                for item in traits:
                    if not isinstance(item, dict):
                        continue
                    trait = str(item.get("trait") or "").strip()
                    when = str(item.get("when") or "").strip()
                    suppress = str(item.get("suppress") or "").strip()
                    if not trait or (not when and not suppress):
                        continue
                    try:
                        weight_val = float(item.get("weight", 0.5))
                        weight_label = f"|基线{weight_val:.2f}"
                    except (TypeError, ValueError):
                        weight_label = ""
                    parts: list[str] = []
                    if when:
                        parts.append(f"激活={when}")
                    if suppress:
                        parts.append(f"抑制={suppress}")
                    formatted_traits.append(f"性格维度[{trait}{weight_label}]：{'；'.join(parts)}"[:160])
                if formatted_traits:
                    hints.append(
                        "性格激活原则：先判各维度抑制条件(suppress)，命中即关闭；再按当下语境与基线权重自然激活1~2个最合拍的维度，绝不把低基线维度当常态。"
                    )
                    hints.extend(formatted_traits)
                    loaded_friends_style = True
            examples = friends_raw.get("dialogue_examples")
            if isinstance(examples, list):
                for ex in examples:
                    if not isinstance(ex, dict):
                        continue
                    ctx = str(ex.get("context") or "").strip()
                    reply = str(ex.get("reply") or "").strip()
                    tag = str(ex.get("tag") or "").strip()
                    if ctx and reply:
                        prefix = f"真人范例({tag})：" if tag else "真人范例："
                        hints.append(f"{prefix}{ctx} -> {reply}"[:160])
                        loaded_friends_style = True
                    if len(hints) >= max_items - 1:
                        break

    if not loaded_friends_style and overlay_path is not None and overlay_path.is_file():
        try:
            raw = json.loads(overlay_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raw = {}
        dims = raw.get("persona_dimensions") if isinstance(raw, dict) else None
        if isinstance(dims, list):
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
    dynamic_topics = load_owner_dynamic_interests(dynamic_topics_path)
    if dynamic_topics:
        hints.append(f"近期主动关注的群聊话题：{'、'.join(dynamic_topics)}"[:140])
    return hints[:max_items]


def load_tag_scoped_owner_facts(
    facts_path: Path | None,
    contact_tags: list[str] | tuple[str, ...] | None,
    *,
    max_items: int = 8,
) -> list[str]:
    """按联系人 contact_tags 精确匹配并加载本机私有老板背景事实。

    未命中任何标签时返回空列表，确保麻将馆普通客源与未打标好友物理隔离、零泄密。
    """
    if facts_path is None or not facts_path.is_file() or not contact_tags:
        return []
    normalized_tags = [str(tag or "").strip() for tag in contact_tags if str(tag or "").strip()]
    if not normalized_tags:
        return []
    try:
        raw = json.loads(facts_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    tag_map = raw.get("tags") if isinstance(raw, dict) and isinstance(raw.get("tags"), dict) else raw
    if not isinstance(tag_map, dict):
        return []
    collected: list[str] = []
    seen: set[str] = set()
    for tag in normalized_tags:
        entries = tag_map.get(tag)
        if not isinstance(entries, list):
            continue
        for item in entries:
            text = str(item or "").strip()[:180]
            if not text or text in seen:
                continue
            seen.add(text)
            collected.append(text)
            if len(collected) >= max_items:
                return collected
    return collected


def record_owner_group_speech_and_maybe_summarize(
    *,
    room_id: str,
    room_name: str,
    text: str,
    context_before: list[dict[str, str]],
    samples_jsonl_path: Path,
    topics_path: Path,
    llm_client: Any,
    trace_recorder: Any = None,
    trace_id: str = "owner-interest-harvest",
) -> list[str]:
    """记录老板在群里的主动发言/回复，达到阈值后自动提炼兴趣话题写入本机私有文件。"""
    clean_text = str(text or "").strip()
    # 过滤极短口癖或纯标点，避免把无信息量的单字送进兴趣提炼。
    if len(clean_text) < 4:
        return []
    sample = {
        "recorded_at": now().isoformat(),
        "room_id": str(room_id or "").strip(),
        "room_name": str(room_name or "").strip(),
        "text": clean_text[:200],
        "context_before": [
            {"sender": str(item.get("sender") or "")[:24], "text": str(item.get("text") or "")[:120]}
            for item in (context_before or [])[-4:]
            if str(item.get("text") or "").strip()
        ],
    }
    with _LOCK:
        _append_lesson_record(samples_jsonl_path, sample)
        samples: list[dict[str, Any]] = []
        try:
            for line in samples_jsonl_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                if isinstance(item, dict) and str(item.get("text") or "").strip():
                    samples.append(item)
        except (OSError, ValueError):
            samples = []
        existing: dict[str, Any] = {}
        if topics_path.is_file():
            try:
                parsed_existing = json.loads(topics_path.read_text(encoding="utf-8"))
                if isinstance(parsed_existing, dict):
                    existing = parsed_existing
            except (OSError, ValueError):
                existing = {}
        last_count = int(existing.get("last_summarized_count") or 0)
        has_topics = bool(existing.get("topics"))
        need_summarize = (
            (not has_topics and len(samples) >= _INTEREST_INITIAL_MIN_SAMPLES)
            or (len(samples) - last_count >= _INTEREST_SUMMARIZE_EVERY_N)
        )
        if not need_summarize or llm_client is None:
            return []
        recent_samples = samples[-25:]
        try:
            resp = llm_client.complete(
                [
                    {"role": "system", "content": _INTEREST_SUMMARY_SYSTEM_PROMPT},
                    {"role": "user", "content": json.dumps({"owner_group_speeches": recent_samples}, ensure_ascii=False)},
                ],
                trace_id=f"{trace_id}:topics",
                timeout_seconds=20.0,
            )
            raw_content = resp if isinstance(resp, str) else str(getattr(resp, "content", "") or "")
            parsed_resp = _extract_json_object(raw_content)
        except Exception as exc:
            if trace_recorder is not None:
                trace_recorder.record(trace_id, "owner_interest_summary_failed", {"error": str(exc)}, level="WARN")
            return []
        raw_topics = parsed_resp.get("topics") if isinstance(parsed_resp, dict) else None
        if not isinstance(raw_topics, list):
            return []
        topics = [str(item).strip()[:40] for item in raw_topics if str(item or "").strip()][:_MAX_DYNAMIC_INTERESTS]
        if not topics:
            return []
        _write_evolution_state(
            topics_path,
            {
                "version": 1,
                "updated_at": now().isoformat(),
                "last_summarized_count": len(samples),
                "topics": topics,
            },
        )
    if trace_recorder is not None:
        trace_recorder.record(
            trace_id,
            "owner_interest_topics_updated",
            {"sample_count": len(samples), "topics": topics},
        )
    return topics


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


def load_room_member_aliases(state_path: Path | None, room_id: str) -> list[str]:
    """读取指定群沉淀的成员外号/称呼指代事实（按群严格隔离，最多 12 条）。"""
    rid = str(room_id or "").strip()
    if not rid or state_path is None or not state_path.is_file():
        return []
    try:
        raw = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    mapping = raw.get("room_member_aliases") if isinstance(raw, dict) else None
    entries = mapping.get(rid) if isinstance(mapping, dict) else None
    if not isinstance(entries, list):
        return []
    return [str(item).strip()[:60] for item in entries if str(item or "").strip()][:12]


_ALIAS_MAPPING_SEP_RE = re.compile(r"[=＝:：]|即|指")
_ALIAS_SUBJECT_RE = re.compile(r"^[\"'“”‘’「」《》\s]*([^\s=＝:：即指，,（(]{2,16})")


def _alias_subject_key(fact: str) -> str:
    """提取外号事实的主体称呼键，用于按实体去重（如避免同一外号重复写多条）。"""
    match = _ALIAS_SUBJECT_RE.match(str(fact or "").strip())
    if not match:
        return ""
    return match.group(1).strip().lower()


def _is_structured_alias_fact(fact: str) -> bool:
    """结构化格式校验：外号事实须具备明确的“称呼 -> 对象”映射分隔符且长度合规。"""
    text = str(fact or "").strip()
    return 4 <= len(text) <= 60 and bool(_ALIAS_MAPPING_SEP_RE.search(text))


def _merge_room_member_aliases(state_path: Path, room_id: str, new_facts: list[str]) -> list[str]:
    """将复盘识别出的本群人物外号指代去重合并写入状态文件，校验映射结构并按主体称呼去重。"""
    rid = str(room_id or "").strip()
    cleaned = [
        str(item).strip()[:60]
        for item in (new_facts or [])
        if _is_structured_alias_fact(str(item or ""))
    ]
    if not rid or not cleaned:
        return []
    existing_state: dict[str, Any] = {}
    if state_path.is_file():
        try:
            parsed = json.loads(state_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                existing_state = parsed
        except (OSError, ValueError):
            existing_state = {}
    mapping = existing_state.get("room_member_aliases")
    if not isinstance(mapping, dict):
        mapping = {}
    current = [
        str(item).strip()[:60]
        for item in (mapping.get(rid) or [])
        if _is_structured_alias_fact(str(item or ""))
    ]
    existing_subjects = {_alias_subject_key(item) for item in current if _alias_subject_key(item)}
    for fact in cleaned:
        if fact in current:
            continue
        subj = _alias_subject_key(fact)
        if subj and subj in existing_subjects:
            # 同一外号实体已有记录，避免无限堆叠重复描述。
            continue
        current.append(fact)
        if subj:
            existing_subjects.add(subj)
    mapping[rid] = current[-12:]
    existing_state.setdefault("version", 1)
    existing_state["updated_at"] = now().isoformat()
    existing_state["room_member_aliases"] = mapping
    _write_evolution_state(state_path, existing_state)
    return mapping[rid]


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

    existing_state["version"] = 1
    existing_state["updated_at"] = now().isoformat()
    existing_state["last_distilled_count"] = len(actionable)
    existing_state["distilled_lessons"] = distilled
    _write_evolution_state(state_path, existing_state)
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
                "peer_reflected": False,
                "owner_reflected": False,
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
        """收集群内后续反馈；群友疑似露馅/满 3 条与老板本人点评各自独立可触发一次复盘。"""
        rid = str(room_id or "").strip()
        msg = str(text or "").strip()
        if not rid or not msg:
            return None
        ts = time.monotonic() if now_monotonic is None else float(now_monotonic)
        with self._lock:
            entry = self._pending.get(rid)
            if entry is None:
                return None
            if (ts - float(entry["sent_monotonic"])) > self._ttl:
                self._pending.pop(rid, None)
                return None
            # 老板介入超过 4 分钟通常已是新话题，不再强行归因到旧 Agent 回复。
            if is_owner_intervention and (ts - float(entry["sent_monotonic"])) > 240.0:
                return None
            entry["followups"].append(
                {
                    "sender": "我(本人介入/点评)" if is_owner_intervention else str(sender or "群友")[:32],
                    "text": msg[:200],
                    "is_owner_intervention": bool(is_owner_intervention),
                }
            )
            if is_owner_intervention:
                if entry.get("owner_reflected"):
                    return None
                entry["owner_reflected"] = True
                trigger = "owner_critique"
            else:
                if entry.get("peer_reflected"):
                    return None
                suspect_hit = bool(_SUSPECT_FEEDBACK_RE.search(msg))
                peer_count = sum(1 for item in entry["followups"] if not item.get("is_owner_intervention"))
                enough_samples = peer_count >= 3
                if not (suspect_hit or enough_samples):
                    return None
                entry["peer_reflected"] = True
                trigger = "suspect_ai_feedback" if suspect_hit else "followup_batch"
            return {
                "room_id": entry["room_id"],
                "room_name": entry["room_name"],
                "agent_reply": entry["agent_reply"],
                "context_before": list(entry["context_before"]),
                "followups": list(entry["followups"]),
                "sent_at": entry["sent_at"],
                "trigger": trigger,
            }


def run_sidecar_group_reflection(
    *,
    snapshot: dict[str, Any],
    llm_client: Any,
    lessons_jsonl_path: Path,
    state_path: Path,
    room_background: str = "",
    trace_recorder: Any = None,
    trace_id: str = "group-evolution",
) -> dict[str, Any] | None:
    """执行一次旁路复盘：结合群背景与群黑话分析是否被看出像 AI、落盘证据并按需蒸馏避坑要点。"""
    if llm_client is None or not isinstance(snapshot, dict):
        return None
    room_id = str(snapshot.get("room_id") or "").strip()
    aliases = load_room_member_aliases(state_path, room_id) if room_id else []
    clean_bg = str(room_background or "").strip()[:240]
    payload = {
        "room_name": snapshot.get("room_name", ""),
        **({"room_background": clean_bg} if clean_bg else {}),
        **({"room_member_and_slang_hints": aliases} if aliases else {}),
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

    raw_aliases = parsed.get("member_alias_facts")
    member_alias_facts = (
        [str(item).strip()[:60] for item in raw_aliases if str(item or "").strip()][:4]
        if isinstance(raw_aliases, list)
        else []
    )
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
        "member_alias_facts": member_alias_facts,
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
        if member_alias_facts:
            _merge_room_member_aliases(state_path, str(record["room_id"]), member_alias_facts)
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
