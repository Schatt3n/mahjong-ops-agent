"""为主 Agent 和微信闲聊装配稳定的互动原则与本地风格样本库（静态底色 + 动态 Style RAG 召回）。

职责边界：
- 静态段（habits / tone_rules / 少量底色样例）附加到 ``system`` 提示词末尾，保持字节级稳定以复用 Prompt Cache；
- 完整样本库（支持数百条真实老板问答）按文件元信息缓存在内存，每轮按当前来话毫秒级召回最相关的 Top-K 样例
  注入动态上下文，不膨胀系统提示词、不破坏前缀缓存；
- 明确声明风格样本只影响表达口吻，绝不改变业务事实、权限、隐私或工具合同。
"""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ...retrieval import LocalSearchDocument, rank_documents_fts5

OWNER_STYLE_PROFILE_ENV_VAR = "MAHJONG_WECHAT_OWNER_STYLE_PROFILE_PATH"
_PROMPTS_DIR = Path(__file__).resolve().parents[2] / "prompts"
_INTERACTION_PATH = _PROMPTS_DIR / "owner_interaction.md"
DEFAULT_OWNER_STYLE_PROFILE_PATH = _PROMPTS_DIR / "default_owner_style_profile.json"

_MAX_HABITS = 12
_MAX_TONE_RULES = 8
_STATIC_EXAMPLES = 8
_MAX_LIBRARY_EXAMPLES = 1000
_MAX_ITEM_CHARS = 240
_DEFAULT_RETRIEVE_TOP_K = 4

# 高频虚词不参与相似度加权，避免“的/了/吗/我/你”把无关样本误拉到前排。
_STOPWORDS = frozenset({
    "的", "了", "吗", "呢", "啊", "吧", "哦", "呀", "嘛", "哈", "哦", "嗯",
    "我", "你", "他", "她", "它", "们", "这", "那", "在", "是", "有", "和",
    "就", "都", "也", "还", "很", "不", "没", "个", "一", "下", "上", "来",
    "去", "说", "看", "给", "把", "被", "让", "跟", "到", "要", "会", "能",
})
_ALNUM_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")


@dataclass(slots=True, frozen=True)
class _IndexedStyleExample:
    """单条已完成清洗和词项切分的风格样本，用于毫秒级本地检索。"""

    scenario: str
    customer_said: str
    good: str
    bad: str
    tags: tuple[str, ...]
    weighted_terms: dict[str, float]
    domain: str = ""
    source: str = "base"

    def to_reference_dict(self) -> dict[str, str]:
        """投影为注入当前轮上下文的紧凑字典，控制每轮附加 token 开销。"""
        item: dict[str, str] = {}
        if self.scenario:
            item["scenario"] = self.scenario
        if self.customer_said:
            item["customer_said"] = self.customer_said
        item["good"] = self.good
        if self.bad:
            item["bad"] = self.bad
        return item


@dataclass(slots=True)
class _StyleLibraryIndex:
    """按文件版本缓存的本地风格样本索引与 IDF 表。"""

    examples: tuple[_IndexedStyleExample, ...]
    idf: dict[str, float]


# 仅按路径与文件元信息缓存渲染与检索索引，避免同进程重复读盘并保证 Prompt Cache 字节稳定。
_RENDER_CACHE: dict[tuple[str, int, int], str] = {}
_INDEX_CACHE: dict[tuple[str, int, int], _StyleLibraryIndex] = {}


def resolve_owner_style_profile_path(
    env_value: str | None = None,
    *,
    fallback_to_default: bool = False,
) -> Path | None:
    """从显式参数或环境变量解析老板口吻档案路径；未配置时可按需回退到仓库通用底座。"""
    raw = os.getenv(OWNER_STYLE_PROFILE_ENV_VAR, "") if env_value is None else env_value
    cleaned = str(raw or "").strip()
    if cleaned:
        return Path(cleaned).expanduser()
    if fallback_to_default and DEFAULT_OWNER_STYLE_PROFILE_PATH.is_file():
        return DEFAULT_OWNER_STYLE_PROFILE_PATH
    return None


def _clean_text(value: Any, *, limit: int = _MAX_ITEM_CHARS) -> str:
    """规范化单条配置文本，剔除首尾空白并限制长度以防提示词膨胀。"""
    if not isinstance(value, str):
        return ""
    compact = " ".join(value.strip().split())
    if not compact:
        return ""
    return compact[:limit]


def _extract_terms(text: str) -> set[str]:
    """抽取用于中文短句匹配的 2-gram、3-gram、单实词及英文/数字词项。"""
    lowered = text.lower().strip()
    if not lowered:
        return set()
    terms: set[str] = set(_ALNUM_RE.findall(lowered))
    for run in _CJK_RUN_RE.findall(lowered):
        chars = [ch for ch in run if ch not in _STOPWORDS]
        for ch in chars:
            terms.add(ch)
        for n in (2, 3):
            if len(run) >= n:
                for i in range(len(run) - n + 1):
                    gram = run[i : i + n]
                    if any(ch not in _STOPWORDS for ch in gram):
                        terms.add(gram)
    return terms


def _build_index_from_dict(data: dict[str, Any]) -> _StyleLibraryIndex:
    """将档案中的全部风格样本构建为带字段权重和 IDF 的内存检索索引。"""
    raw_examples = data.get("examples")
    if not isinstance(raw_examples, list):
        return _StyleLibraryIndex(examples=(), idf={})

    indexed: list[_IndexedStyleExample] = []
    doc_freq: dict[str, int] = {}

    for entry in raw_examples[:_MAX_LIBRARY_EXAMPLES]:
        if not isinstance(entry, dict):
            continue
        good = _clean_text(entry.get("good"), limit=160)
        if not good:
            continue
        scenario = _clean_text(entry.get("scenario"), limit=80)
        customer_said = _clean_text(entry.get("customer_said"), limit=160)
        bad = _clean_text(entry.get("bad"), limit=160)
        raw_tags = entry.get("tags")
        tags = tuple(
            cleaned
            for item in (raw_tags if isinstance(raw_tags, list) else [])
            if (cleaned := _clean_text(item, limit=32))
        )[:8]

        # 按匹配价值赋权：对方原话 > 场景标签 > 场景描述 > 老板回复词面。
        weighted: dict[str, float] = {}
        for field_text, weight in (
            (customer_said, 3.0),
            (" ".join(tags), 2.5),
            (scenario, 2.0),
            (good, 0.8),
        ):
            for term in _extract_terms(field_text):
                if weight > weighted.get(term, 0.0):
                    weighted[term] = weight

        for term in weighted:
            doc_freq[term] = doc_freq.get(term, 0) + 1
        indexed.append(
            _IndexedStyleExample(
                scenario=scenario,
                customer_said=customer_said,
                good=good,
                bad=bad,
                tags=tags,
                weighted_terms=weighted,
                domain=(
                    raw_domain
                    if (raw_domain := _clean_text(entry.get("domain"), limit=20).lower()) in {"casual", "business"}
                    else ""
                ),
                source=(
                    raw_source
                    if (raw_source := _clean_text(entry.get("_source"), limit=20).lower()) in {"overlay", "base"}
                    else "base"
                ),
            )
        )

    total = max(1, len(indexed))
    idf = {term: math.log((total + 1.0) / (freq + 0.5)) + 1.0 for term, freq in doc_freq.items()}
    return _StyleLibraryIndex(examples=tuple(indexed), idf=idf)


def _merge_style_profiles(base: dict[str, Any] | None, overlay: dict[str, Any]) -> dict[str, Any]:
    """将本机个人风格档案叠加在仓库通用麻将馆话术底座之上（本机优先、同名/同句去重）。"""
    if not isinstance(base, dict) or overlay.get("merge_default_base") is False:
        return overlay

    def _merge_str_list(first: Any, second: Any) -> list[str]:
        out: list[str] = []
        seen: set[str] = set()
        for src in (first, second):
            if not isinstance(src, list):
                continue
            for item in src:
                cleaned = _clean_text(item)
                if cleaned and cleaned not in seen:
                    seen.add(cleaned)
                    out.append(cleaned)
        return out

    def _merge_examples(first: Any, second: Any) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        seen_good: set[str] = set()
        seen_scenario: set[str] = set()
        for is_overlay, src in ((True, first), (False, second)):
            if not isinstance(src, list):
                continue
            for entry in src:
                if not isinstance(entry, dict):
                    continue
                good = _clean_text(entry.get("good"), limit=160)
                scenario = _clean_text(entry.get("scenario"), limit=80)
                if not good or good in seen_good:
                    continue
                # 同一通用场景若本机个人档案已定义专属说法，优先用本机版本，避免底座同类句冲突。
                if not is_overlay and scenario and scenario in seen_scenario:
                    continue
                seen_good.add(good)
                if scenario:
                    seen_scenario.add(scenario)
                out.append({**entry, "_source": "overlay" if is_overlay else "base"})
        return out

    overlay_static = overlay.get("static_examples") if isinstance(overlay.get("static_examples"), list) else None
    base_static = base.get("static_examples") if isinstance(base.get("static_examples"), list) else None
    merged: dict[str, Any] = {
        **base,
        **overlay,
        "habits": _merge_str_list(overlay.get("habits"), base.get("habits")),
        "tone_rules": _merge_str_list(overlay.get("tone_rules"), base.get("tone_rules")),
        "examples": _merge_examples(overlay.get("examples"), base.get("examples")),
    }
    # 性格多维底色以本机 Overlay 为主（未配置时继承通用底座）。
    if isinstance(overlay.get("persona_dimensions"), list):
        merged["persona_dimensions"] = list(overlay["persona_dimensions"])
    elif isinstance(base.get("persona_dimensions"), list):
        merged["persona_dimensions"] = list(base["persona_dimensions"])
    if overlay_static is not None or base_static is not None:
        merged["static_examples"] = _merge_examples(
            overlay_static if overlay_static is not None else overlay.get("examples"),
            base_static,
        )
    return merged


def _load_profile_payload_and_key(path: Path | None) -> tuple[tuple[str, int, int, int, int] | None, dict[str, Any] | None]:
    """安全读取并融合仓库通用底座与本机口吻档案 JSON，异常或缺失时返回 ``(None, None)``。"""
    if path is None:
        return None, None
    try:
        resolved = path.expanduser()
        stat_result = resolved.stat()
    except OSError:
        return None, None
    if not resolved.is_file():
        return None, None

    is_default = resolved.resolve() == DEFAULT_OWNER_STYLE_PROFILE_PATH.resolve() if DEFAULT_OWNER_STYLE_PROFILE_PATH.is_file() else False
    base_mtime, base_size = 0, 0
    base_payload: dict[str, Any] | None = None
    if not is_default and DEFAULT_OWNER_STYLE_PROFILE_PATH.is_file():
        try:
            base_stat = DEFAULT_OWNER_STYLE_PROFILE_PATH.stat()
            base_mtime, base_size = base_stat.st_mtime_ns, base_stat.st_size
            loaded_base = json.loads(DEFAULT_OWNER_STYLE_PROFILE_PATH.read_text(encoding="utf-8"))
            if isinstance(loaded_base, dict):
                base_payload = loaded_base
        except (OSError, ValueError, TypeError):
            base_payload = None

    cache_key = (str(resolved), stat_result.st_mtime_ns, stat_result.st_size, base_mtime, base_size)
    try:
        payload = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return cache_key, None
    if not isinstance(payload, dict):
        return cache_key, None
    if not payload.get("habits") and not payload.get("tone_rules") and not payload.get("examples"):
        return cache_key, None
    return cache_key, _merge_style_profiles(base_payload, payload)


def _get_style_index(path: Path | None) -> _StyleLibraryIndex | None:
    """按文件元信息获取或构建内存风格索引，文件未变化时直接命中缓存。"""
    cache_key, payload = _load_profile_payload_and_key(path)
    if cache_key is None or payload is None:
        return None
    cached = _INDEX_CACHE.get(cache_key)
    if cached is not None:
        return cached
    index = _build_index_from_dict(payload)
    if len(_INDEX_CACHE) > 32:
        _INDEX_CACHE.clear()
    _INDEX_CACHE[cache_key] = index
    return index


_CASUAL_TAGS = frozenset({"闲聊", "日常", "吐槽", "互损", "调侃", "怀疑AI", "段子", "反损", "不扯打牌"})
_BUSINESS_TAGS = frozenset({"查局", "组局", "371", "满房", "包间", "改时间", "退局", "避嫌", "档位", "订房", "催局", "邀约", "等桌"})


def _is_pure_casual_example(example: _IndexedStyleExample) -> bool:
    """按显式结构化字段（``domain`` 或纯闲聊 ``tags``）判断样例是否属于闲聊池，不做词面猜词。"""
    if example.domain == "casual":
        return True
    if example.domain == "business":
        return False
    tag_set = set(example.tags)
    if tag_set & _BUSINESS_TAGS:
        return False
    return bool(tag_set & _CASUAL_TAGS)


def _is_pure_casual_entry_dict(entry: dict[str, Any]) -> bool:
    """按显式 ``domain`` 或纯闲聊 ``tags`` 判断原始档案样例字典是否进入闲聊静态底色。"""
    raw_domain = _clean_text(entry.get("domain"), limit=20).lower()
    if raw_domain == "casual":
        return True
    if raw_domain == "business":
        return False
    raw_tags = entry.get("tags")
    tag_set = {cleaned for item in (raw_tags if isinstance(raw_tags, list) else []) if (cleaned := _clean_text(item, limit=30))}
    if tag_set & _BUSINESS_TAGS:
        return False
    return bool(tag_set & _CASUAL_TAGS)


def _extract_persona_dimensions(data: dict[str, Any]) -> list[str]:
    """解析可选的多维性格底色（只表达性格维度与流露语境，不锁死固定话术）。"""
    raw = data.get("persona_dimensions")
    if not isinstance(raw, list):
        return []
    lines: list[str] = []
    for item in raw[:6]:
        if isinstance(item, str):
            cleaned = _clean_text(item, limit=180)
            if cleaned:
                lines.append(cleaned)
        elif isinstance(item, dict):
            trait = _clean_text(item.get("trait"), limit=32)
            guidance = _clean_text(item.get("guidance"), limit=160)
            if trait and guidance:
                lines.append(f"{trait}：{guidance}")
            elif guidance:
                lines.append(guidance)
    return lines


def _render_profile_dict(data: dict[str, Any], *, style_mode: str = "full") -> str:
    """把合法的口吻档案渲染为静态系统参考段；``casual`` 模式只渲染多维性格与纯闲聊样例。"""
    casual_only = style_mode == "casual"
    persona_dims = _extract_persona_dimensions(data)
    raw_habits = data.get("habits")
    habits = (
        []
        if casual_only
        else [
            cleaned
            for item in (raw_habits if isinstance(raw_habits, list) else [])
            if (cleaned := _clean_text(item))
        ][:_MAX_HABITS]
    )

    raw_tone_rules = data.get("tone_rules")
    tone_rules = (
        []
        if casual_only
        else [
            cleaned
            for item in (raw_tone_rules if isinstance(raw_tone_rules, list) else [])
            if (cleaned := _clean_text(item))
        ][:_MAX_TONE_RULES]
    )

    raw_static = data.get("static_examples")
    source_examples = (
        data.get("examples")
        if casual_only
        else (raw_static if isinstance(raw_static, list) else data.get("examples"))
    )
    examples: list[str] = []
    if isinstance(source_examples, list):
        for entry in source_examples:
            if len(examples) >= (_STATIC_EXAMPLES if not casual_only else 4):
                break
            if not isinstance(entry, dict):
                continue
            if casual_only and not _is_pure_casual_entry_dict(entry):
                continue
            scenario = _clean_text(entry.get("scenario"), limit=80)
            good = _clean_text(entry.get("good"), limit=160)
            bad = _clean_text(entry.get("bad"), limit=160)
            if not good:
                continue
            parts: list[str] = []
            if scenario:
                parts.append(f"场景「{scenario}」")
            parts.append(f"自然说法：{good}")
            if bad:
                parts.append(f"避免：{bad}")
            examples.append("；".join(parts))

    if not persona_dims and not habits and not tone_rules and not examples:
        return ""

    if casual_only:
        lines = [
            "\n\n【日常微信口吻与多维性格】",
            "根据对方熟络度、当下话题和情绪自然切换不同性格维度，像真实朋友一样自由接话，绝不生搬硬套固定句式，也不要强行扯回麻将或门店：",
        ]
    else:
        lines = [
            "\n\n【本店老板口吻档案】",
            "以下习惯与样例仅用于学习本门店平时微信聊天的底色、短句节奏与亲近感，务必因地制宜：结合当前顾客的熟络度、对方来话语气和当下话题灵活调整分寸，不要对所有人都生搬硬套同一种口吻；绝不能改变业务事实、权限边界、隐私限制或工具回执，也切勿把样例中的时间、人数、玩法、档位或昵称带入当前对话。",
        ]
    if persona_dims:
        lines.append("性格多维底色（按话题与熟络度自然流露，不套模板）：")
        for item in persona_dims:
            lines.append(f"- {item}")
    if habits:
        lines.append("常用表达习惯：")
        for item in habits:
            lines.append(f"- {item}")
    if tone_rules:
        lines.append("对象与话题风格切换：")
        for item in tone_rules:
            lines.append(f"- {item}")
    if examples:
        lines.append("口吻对照参考（仅学语气，不抄事实；当前轮更贴合语境的样例见 owner_style_references）：")
        for item in examples:
            lines.append(f"- {item}")
    return "\n".join(lines)


def render_owner_style_profile_section(path: Path | None, *, style_mode: str = "full") -> str:
    """读取并融合通用底座与本机口吻档案，渲染为附加到系统提示词末尾的静态参考段。

    当路径未设置、文件不存在、JSON 非法或缺少有效内容时返回空串，确保运行时安全降级。
    """
    cache_key, payload = _load_profile_payload_and_key(path)
    if cache_key is None or payload is None:
        return ""
    mode_key = (*cache_key, style_mode)
    cached = _RENDER_CACHE.get(mode_key)
    if cached is not None:
        return cached
    rendered = _render_profile_dict(payload, style_mode=style_mode)
    if len(_RENDER_CACHE) > 64:
        _RENDER_CACHE.clear()
    _RENDER_CACHE[mode_key] = rendered
    return rendered


def retrieve_owner_style_examples(
    path: Path | None,
    query: str,
    *,
    top_k: int = _DEFAULT_RETRIEVE_TOP_K,
    scene_hint: str = "",
    domain: str = "all",
) -> list[dict[str, str]]:
    """按当前顾客来话与场景提示，基于统一 FTS5 引擎毫秒级动态召回 Top-K 口吻参考。

    - ``domain="casual"`` 严格仅在纯日常闲聊池内召回（绝不混入麻将组局/邀约样本）；
    - 本机个人样本位于合并列表靠前位置，给予温和优先权重以更贴合老板真实口吻；
    - 当档案不存在或库为空时安全返回空列表。
    """
    if path is None or top_k <= 0:
        return []
    index = _get_style_index(path)
    if index is None or not index.examples:
        return []

    pool = (
        [item for item in index.examples if _is_pure_casual_example(item)]
        if domain == "casual"
        else list(index.examples)
    )
    if not pool:
        return []

    query_text = " ".join(part.strip() for part in (query, scene_hint) if part and part.strip())
    if not query_text:
        return [item.to_reference_dict() for item in pool[: min(2, top_k)]]

    docs: list[LocalSearchDocument] = []
    for idx, example in enumerate(pool):
        # 显式按样本来源加权：本机个人 Overlay 样本优先于仓库通用底座。
        personal_boost = 1.15 if example.source == "overlay" else 1.0
        docs.append(
            LocalSearchDocument(
                doc_id=f"style_{idx}",
                text=f"{example.customer_said} {example.scenario} {example.good}",
                tags=" ".join(example.tags),
                weight=personal_boost,
                payload=example,
            )
        )
    hits = rank_documents_fts5(query_text, docs, top_k=top_k, recency_half_life_days=0.0)
    if hits:
        return [hit.payload.to_reference_dict() for hit in hits if isinstance(hit.payload, _IndexedStyleExample)]
    return [item.to_reference_dict() for item in pool[: min(2, top_k)]]


def owner_system_prompt(prompt_path: Path, profile_path: Path | None, *, style_mode: str = "full") -> str:
    """只拼接静态文本以复用前缀缓存；``style_mode="casual"`` 过滤麻将业务噪音。"""
    task = prompt_path.read_text(encoding="utf-8")
    if style_mode == "casual":
        return task + render_owner_style_profile_section(profile_path, style_mode="casual")
    interaction = _INTERACTION_PATH.read_text(encoding="utf-8").strip()
    return f"{task}\n\n{interaction}" + render_owner_style_profile_section(profile_path, style_mode="full")


__all__ = [
    "DEFAULT_OWNER_STYLE_PROFILE_PATH",
    "OWNER_STYLE_PROFILE_ENV_VAR",
    "owner_system_prompt",
    "render_owner_style_profile_section",
    "resolve_owner_style_profile_path",
    "retrieve_owner_style_examples",
]
