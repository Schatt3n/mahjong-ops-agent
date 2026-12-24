"""全自动老板语料与微信点评/用户反应沉淀旁路（OwnerVoiceHarvester）。

核心设计：
- 零阻塞主回复：由独立守护线程在老板手机手打或私聊回合后后台异步运行；
- 自动捕捉 3 类信号：老板手打示范（``owner_demo``）、老板微信内直接点评/纠正 Agent（``owner_critique``）、
  用户明显负反馈（``user_negative_reaction``）；
- 末端确定性安全防线：正则硬拦截手机号、微信号、身份证、粗口、纯水话与超长文本，绝不污染语料库；
- 严格只写本机私有 Overlay（``runtime_data/owner-voice/``），原子替换写盘，保留全部人工样本并限制
  自动沉淀滚动容量，写完后 Style RAG 按 ``mtime`` 自动热生效，绝不改动 Git 仓库文件。
"""

from __future__ import annotations

import json
import logging
import os
import queue
import re
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from ..models import ConversationRole, now

LOGGER = logging.getLogger(__name__)
HARVESTER_PROMPT_PATH = Path(__file__).resolve().parent.parent / "prompts" / "owner_voice_harvester.md"
PERSONA_SYNTHESIS_PROMPT_PATH = Path(__file__).resolve().parent.parent / "prompts" / "owner_persona_synthesis.md"
_MAX_SAMPLES_PER_RUN = 4
_DEFAULT_MAX_OVERLAY_EXAMPLES = 300
_DEFAULT_SYNTHESIS_EVERY_N_SAMPLES = 12

# 确定性末端安全拦截：严禁隐私标识与粗口脏话进入自动沉淀样本库。
_SENSITIVE_OR_PROFANE_RE = re.compile(
    r"1[3-9]\d{9}|wxid_[a-zA-Z0-9_-]+|\b\d{15,18}[0-9Xx]?\b|"
    r"傻逼|操你|草泥马|他妈的|尼玛|废物|滚蛋|去死"
)
# 防自举投毒护栏：严禁反思模型编造的大厂客服腔或自招 AI 身份样本写入正式风格库。
_TOXIC_GOOD_STYLE_RE = re.compile(
    r"AI助手|小助手|人工客服|人工同事|转接人工|不好意思让您|为您服务|麻烦稍等一下|感谢您的理解",
    re.IGNORECASE,
)
_NORMALIZE_MATCH_RE = re.compile(r"[\s，。！？、,.!?;；:：\"'“”‘’\[\]（）()~\-—…]+")
_TRIVIAL_REPLIES = frozenset({"好", "嗯", "行", "哦", "嗯嗯", "好的", "ok", "OK", "收到", "哈", "哈哈"})
_VALID_SIGNALS = frozenset({"owner_demo", "owner_critique", "user_negative_reaction"})
_VALID_DOMAINS = frozenset({"casual", "business"})

_FILE_WRITE_LOCK = threading.Lock()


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


def _is_safe_text(text: str) -> bool:
    """末端确定性安全校验：拦截手机号、微信号、身份证号与粗口辱骂。"""
    return not bool(_SENSITIVE_OR_PROFANE_RE.search(str(text or "")))


def _is_clean_good_style(text: str) -> bool:
    """防自举投毒校验：拦截客服套话与自招 AI 身份表述进入风格库正样本。"""
    return not bool(_TOXIC_GOOD_STYLE_RE.search(str(text or "")))


def _normalize_for_match(text: str) -> str:
    """去除标点与空白并转小写，用于校验提炼样本是否真正源自老板原话。"""
    return _NORMALIZE_MATCH_RE.sub("", str(text or "")).lower()


def _is_grounded_in_owner_utterances(good_text: str, owner_utterances: list[str] | tuple[str, ...]) -> bool:
    """校验 ``good`` 是否真正来自对话流中的老板本人发言，防止反思模型凭空捏造正样本。"""
    norm_good = _normalize_for_match(good_text)
    if not norm_good:
        return False
    for raw in owner_utterances:
        norm_owner = _normalize_for_match(raw)
        if not norm_owner:
            continue
        if norm_good == norm_owner:
            return True
        # 允许模型仅做脱敏/截取子句，但核心文本须与老板原话高度重叠。
        if len(norm_good) >= 3 and (norm_good in norm_owner or norm_owner in norm_good):
            shorter = min(len(norm_good), len(norm_owner))
            longer = max(len(norm_good), len(norm_owner))
            if shorter / longer >= 0.45:
                return True
        common = sum(1 for ch in set(norm_good) if ch in norm_owner)
        if common / max(1, len(set(norm_good))) >= 0.72 and min(len(norm_good), len(norm_owner)) >= 4:
            return True
    return False


def parse_harvested_feedback(
    raw_text: str,
    *,
    owner_utterances: list[str] | tuple[str, ...] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """校验并清洗模型提炼出的风格样本与复盘教训，返回 ``(samples, lessons)``。

    当提供 ``owner_utterances``（本次对话流中真实老板手打原话列表）时，强校验 ``good`` 必须接地于
    老板真实发言；模型凭空脑补的 ``good`` 会自动降级为仅记录 ``lessons``，彻底阻断自举投毒。
    """
    payload = _extract_json_object(raw_text)
    if not isinstance(payload, dict):
        return [], []

    samples: list[dict[str, Any]] = []
    demoted_lessons: list[dict[str, Any]] = []
    raw_samples = payload.get("samples")
    if isinstance(raw_samples, list):
        for item in raw_samples:
            if not isinstance(item, dict):
                continue
            signal = str(item.get("signal") or "").strip().lower()
            if signal not in _VALID_SIGNALS:
                continue
            domain = str(item.get("domain") or "casual").strip().lower()
            if domain not in _VALID_DOMAINS:
                domain = "casual"
            good = str(item.get("good") or "").strip()
            customer_said = str(item.get("customer_said") or "").strip()
            scenario = str(item.get("scenario") or "").strip()
            bad = str(item.get("bad") or "").strip()
            note = str(item.get("note") or "").strip()
            if len(good) < 2 or len(good) > 160 or good in _TRIVIAL_REPLIES:
                continue
            if not customer_said or len(customer_said) > 160:
                continue
            if not all(_is_safe_text(part) for part in (scenario, customer_said, good, bad, note)):
                continue
            # 拦截客服腔/自招 AI 毒样本，或未经老板真实发言背书的模型脑补正样本。
            grounded = True if owner_utterances is None else _is_grounded_in_owner_utterances(good, owner_utterances)
            if not _is_clean_good_style(good) or not grounded:
                if bad and _is_safe_text(bad):
                    summary_text = note or scenario
                    if summary_text:
                        demoted_lessons.append(
                            {
                                "signal": signal,
                                "summary": summary_text[:200],
                                "bad_reply": bad[:160],
                            }
                        )
                continue
            raw_tags = item.get("tags")
            tags = [str(t).strip()[:24] for t in (raw_tags if isinstance(raw_tags, list) else []) if str(t).strip()][:6]
            if domain == "casual" and "闲聊" not in tags:
                tags.insert(0, "闲聊")
            samples.append(
                {
                    "signal": signal,
                    "domain": domain,
                    "scenario": scenario[:80] or ("微信日常互动" if domain == "casual" else "门店组局互动"),
                    "customer_said": customer_said[:140],
                    "good": good,
                    **({"bad": bad[:160]} if bad else {}),
                    "tags": tags,
                    **({"note": note[:160]} if note else {}),
                }
            )
            if len(samples) >= _MAX_SAMPLES_PER_RUN:
                break

    lessons: list[dict[str, Any]] = []
    seen_lesson_keys: set[tuple[str, str]] = set()
    raw_lessons = payload.get("lessons")
    combined_raw_lessons = [
        *(raw_lessons if isinstance(raw_lessons, list) else []),
        *demoted_lessons,
    ]
    for item in combined_raw_lessons:
        if len(lessons) >= 5:
            break
        if not isinstance(item, dict):
            continue
        signal = str(item.get("signal") or "").strip().lower()
        summary = str(item.get("summary") or "").strip()
        bad_reply = str(item.get("bad_reply") or "").strip()
        if not summary or len(summary) > 200 or not _is_safe_text(summary) or not _is_safe_text(bad_reply):
            continue
        lkey = (_normalize_for_match(bad_reply), _normalize_for_match(summary))
        if lkey in seen_lesson_keys:
            continue
        seen_lesson_keys.add(lkey)
        lessons.append(
            {
                "signal": signal if signal in _VALID_SIGNALS else "owner_critique",
                "summary": summary,
                "bad_reply": bad_reply[:160],
            }
        )
    return samples, lessons


def _is_writable_local_overlay(path: Path | None) -> bool:
    """安全守门：只允许自动写入非仓库默认底座的本机私有 Overlay 文件。"""
    if path is None:
        return False
    try:
        resolved = path.expanduser().resolve()
    except OSError:
        return False
    # 严禁自动改写仓库 src/ 下的开源通用底座文件。
    if "src" in resolved.parts and resolved.name == "default_owner_style_profile.json":
        return False
    return True


def persist_harvested_feedback(
    overlay_path: Path | None,
    *,
    samples: list[dict[str, Any]],
    lessons: list[dict[str, Any]],
    conversation_id: str = "",
    max_examples: int = _DEFAULT_MAX_OVERLAY_EXAMPLES,
    current_time: datetime | None = None,
) -> dict[str, int]:
    """原子写入新增风格样本到本机 Overlay，并追加复盘日志到同目录 JSONL。"""
    if not _is_writable_local_overlay(overlay_path):
        return {"samples_added": 0, "lessons_logged": 0}
    assert overlay_path is not None
    ts = (current_time or now()).isoformat()
    samples_added = 0
    lessons_logged = 0

    with _FILE_WRITE_LOCK:
        overlay_path.parent.mkdir(parents=True, exist_ok=True)
        # 1. 原子更新本机 Overlay 样本库（永远保留人工样本，仅滚动淘汰最旧的 auto_harvested 样本）。
        if samples:
            if overlay_path.is_file():
                try:
                    data = json.loads(overlay_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    data = {}
            else:
                data = {}
            if not isinstance(data, dict):
                data = {}
            examples = data.get("examples") if isinstance(data.get("examples"), list) else []
            seen_keys = {
                (str(item.get("customer_said") or "").strip(), str(item.get("good") or "").strip())
                for item in examples
                if isinstance(item, dict)
            }
            seen_bad_keys = {
                _normalize_for_match(str(item.get("bad") or ""))
                for item in examples
                if isinstance(item, dict) and item.get("auto_harvested") and str(item.get("bad") or "").strip()
            }
            for sample in samples:
                key = (sample["customer_said"], sample["good"])
                bad_norm = _normalize_for_match(str(sample.get("bad") or ""))
                if key in seen_keys or (bad_norm and bad_norm in seen_bad_keys):
                    continue
                seen_keys.add(key)
                if bad_norm:
                    seen_bad_keys.add(bad_norm)
                entry = {
                    "domain": sample["domain"],
                    "scenario": sample["scenario"],
                    "customer_said": sample["customer_said"],
                    "good": sample["good"],
                    **({"bad": sample["bad"]} if sample.get("bad") else {}),
                    "tags": sample["tags"],
                    "auto_harvested": True,
                    "source_signal": sample["signal"],
                    "harvested_at": ts,
                }
                examples.append(entry)
                samples_added += 1

            if samples_added > 0:
                if len(examples) > max_examples:
                    manual_items = [item for item in examples if isinstance(item, dict) and not item.get("auto_harvested")]
                    auto_items = [item for item in examples if isinstance(item, dict) and item.get("auto_harvested")]
                    keep_auto = max(0, max_examples - len(manual_items))
                    examples = manual_items + auto_items[-keep_auto:] if keep_auto > 0 else manual_items
                data["version"] = data.get("version", 3)
                data["examples"] = examples
                tmp_path = overlay_path.with_suffix(".json.tmp")
                tmp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                os.replace(tmp_path, overlay_path)

        # 2. 追加自动复盘日志，便于老板随时回看系统自动学到了什么。
        if samples_added > 0 or lessons:
            journal_path = overlay_path.parent / "auto-feedback-journal.jsonl"
            record = {
                "timestamp": ts,
                "conversation_id": conversation_id,
                "samples_added": samples_added,
                "samples": samples[:samples_added] if samples_added else [],
                "lessons": lessons,
            }
            with open(journal_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            lessons_logged = len(lessons)

    return {"samples_added": samples_added, "lessons_logged": lessons_logged}


def maybe_synthesize_owner_persona(
    *,
    llm_client: Any,
    overlay_path: Path | None,
    min_new_samples: int = _DEFAULT_SYNTHESIS_EVERY_N_SAMPLES,
    force: bool = False,
    current_time: datetime | None = None,
) -> dict[str, Any]:
    """每累积足够多的自动沉淀样本，后台综合分析并温和演进本机 ``persona_dimensions``。"""
    if llm_client is None or not _is_writable_local_overlay(overlay_path):
        return {"updated": False, "reason": "not_writable"}
    assert overlay_path is not None
    if not overlay_path.is_file():
        return {"updated": False, "reason": "missing_overlay"}
    try:
        data = json.loads(overlay_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"updated": False, "reason": "invalid_json"}
    if not isinstance(data, dict):
        return {"updated": False, "reason": "invalid_root"}

    examples = [item for item in (data.get("examples") or []) if isinstance(item, dict)]
    auto_samples = [item for item in examples if item.get("auto_harvested")]
    last_count = int(data.get("persona_last_synthesized_auto_count") or 0)
    if not force and (len(auto_samples) - last_count) < max(1, int(min_new_samples)):
        return {"updated": False, "reason": "threshold_not_met"}

    sample_slice = (auto_samples[-25:] if auto_samples else examples[-25:])
    if not sample_slice:
        return {"updated": False, "reason": "no_samples"}

    prompt_text = PERSONA_SYNTHESIS_PROMPT_PATH.read_text(encoding="utf-8")
    payload = {
        "current_persona_dimensions": data.get("persona_dimensions") or [],
        "recent_samples": [
            {
                "domain": item.get("domain", ""),
                "scenario": item.get("scenario", ""),
                "customer_said": item.get("customer_said", ""),
                "good": item.get("good", ""),
            }
            for item in sample_slice
        ],
    }
    response = llm_client.complete(
        [
            {"role": "system", "content": prompt_text},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        trace_id="persona-synthesis",
        timeout_seconds=25.0,
    )
    raw_content = response if isinstance(response, str) else str(getattr(response, "content", "") or "")
    parsed = _extract_json_object(raw_content)
    if not isinstance(parsed, dict) or parsed.get("should_update") is not True:
        return {"updated": False, "reason": "model_kept_current"}

    raw_dims = parsed.get("persona_dimensions")
    if not isinstance(raw_dims, list):
        return {"updated": False, "reason": "invalid_dimensions"}
    cleaned_dims: list[dict[str, str]] = []
    for item in raw_dims[:6]:
        if not isinstance(item, dict):
            continue
        trait = str(item.get("trait") or "").strip()[:32]
        guidance = str(item.get("guidance") or "").strip()[:160]
        if trait and guidance and _is_safe_text(trait) and _is_safe_text(guidance):
            cleaned_dims.append({"trait": trait, "guidance": guidance})
    if not cleaned_dims:
        return {"updated": False, "reason": "no_valid_dimensions"}

    ts = (current_time or now()).isoformat()
    summary = str(parsed.get("summary") or "").strip()[:200]
    with _FILE_WRITE_LOCK:
        # 写入前重新读取，避免覆盖并发新沉淀的样本；且绝不静默删除老板原有手工维护的性格维度。
        latest = json.loads(overlay_path.read_text(encoding="utf-8"))
        existing_dims = [item for item in (latest.get("persona_dimensions") or []) if isinstance(item, dict)]
        new_traits = {str(item.get("trait") or "").strip() for item in cleaned_dims}
        preserved_manual = [
            item
            for item in existing_dims
            if not item.get("auto_synthesized") and str(item.get("trait") or "").strip() not in new_traits
        ]
        # 永远保留全部老板手工维护的维度，仅对新增自动综合维度做容量封顶。
        auto_budget = max(0, 8 - len(preserved_manual))
        auto_dims = [{**item, "auto_synthesized": True} for item in cleaned_dims[:auto_budget]]
        latest["persona_dimensions"] = preserved_manual + auto_dims
        latest["persona_last_synthesized_auto_count"] = len(auto_samples)
        latest["persona_updated_at"] = ts
        tmp_path = overlay_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(latest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_path, overlay_path)

        journal_path = overlay_path.parent / "owner-persona-synthesis.jsonl"
        with open(journal_path, "a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {
                        "timestamp": ts,
                        "summary": summary,
                        "auto_sample_count": len(auto_samples),
                        "persona_dimensions": cleaned_dims,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    return {"updated": True, "summary": summary, "dimensions_count": len(cleaned_dims)}


def _turn_role_for_harvester(turn: Any) -> str | None:
    """映射私聊历史轮次为旁路整理可见的明确角色。"""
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


def harvest_owner_voice_and_feedback(
    *,
    store: Any,
    llm_client: Any,
    overlay_path: Path | None,
    conversation_id: str,
    recent_turn_limit: int = 10,
    current_time: datetime | None = None,
) -> dict[str, int]:
    """同步执行一次单会话的老板语料与反馈自动沉淀，返回写入统计。"""
    if store is None or llm_client is None or not _is_writable_local_overlay(overlay_path):
        return {"samples_added": 0, "lessons_logged": 0}
    if str(conversation_id or "").startswith(("group:", "wechaty:room:")):
        return {"samples_added": 0, "lessons_logged": 0}

    raw_turns = store.recent_turns(conversation_id, limit=recent_turn_limit)
    dialogue: list[dict[str, str]] = []
    for turn in raw_turns:
        mapped_role = _turn_role_for_harvester(turn)
        text = str(getattr(turn, "content", "") or "").strip()
        if not mapped_role or not text:
            continue
        dialogue.append({"role": mapped_role, "text": text[:240]})
    if len(dialogue) < 2:
        return {"samples_added": 0, "lessons_logged": 0}

    prompt_text = HARVESTER_PROMPT_PATH.read_text(encoding="utf-8")
    response = llm_client.complete(
        [
            {"role": "system", "content": prompt_text},
            {"role": "user", "content": json.dumps({"recent_turns": dialogue}, ensure_ascii=False)},
        ],
        trace_id=f"voice-harvest:{conversation_id}",
        timeout_seconds=25.0,
    )
    raw_content = response if isinstance(response, str) else str(getattr(response, "content", "") or "")
    owner_utterances = [item["text"] for item in dialogue if item.get("role") == "owner_confirmed"]
    samples, lessons = parse_harvested_feedback(raw_content, owner_utterances=owner_utterances)
    if not samples and not lessons:
        return {"samples_added": 0, "lessons_logged": 0}
    stats = persist_harvested_feedback(
        overlay_path,
        samples=samples,
        lessons=lessons,
        conversation_id=conversation_id,
        current_time=current_time,
    )
    if stats["samples_added"] > 0:
        try:
            maybe_synthesize_owner_persona(
                llm_client=llm_client,
                overlay_path=overlay_path,
                current_time=current_time,
            )
        except Exception as exc:  # noqa: BLE001 - 画像综合分析异常不影响已落盘样本
            LOGGER.warning("owner persona synthesis skipped: %s", exc)
    return stats


class AsyncOwnerVoiceHarvester:
    """后台守护线程异步语料与反馈沉淀器：老板手打立即触发，用户反应防抖触发。"""

    def __init__(self, *, min_interval_seconds: float = 60.0, min_turns_between_runs: int = 4) -> None:
        self._min_interval_seconds = max(0.0, float(min_interval_seconds))
        self._min_turns_between_runs = max(1, int(min_turns_between_runs))
        self._lock = threading.Lock()
        self._pending_counts: dict[str, int] = {}
        self._last_run_at: dict[str, float] = {}
        self._in_flight: set[str] = set()
        self._queue: queue.Queue[tuple[Any, Any, Path | None, str]] = queue.Queue(maxsize=64)
        self._worker: threading.Thread | None = None

    def _ensure_worker(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        self._worker = threading.Thread(target=self._run_loop, name="owner-voice-harvester", daemon=True)
        self._worker.start()

    def _run_loop(self) -> None:
        while True:
            store, llm_client, overlay_path, conversation_id = self._queue.get()
            try:
                stats = harvest_owner_voice_and_feedback(
                    store=store,
                    llm_client=llm_client,
                    overlay_path=overlay_path,
                    conversation_id=conversation_id,
                )
                if stats["samples_added"] or stats["lessons_logged"]:
                    LOGGER.info(
                        "owner voice harvested conv=%s samples=%d lessons=%d",
                        conversation_id,
                        stats["samples_added"],
                        stats["lessons_logged"],
                    )
            except Exception as exc:  # noqa: BLE001 - 后台旁路沉淀绝不影响主收发稳定性
                LOGGER.warning("async owner voice harvest failed conv=%s: %s", conversation_id, exc)
            finally:
                with self._lock:
                    self._in_flight.discard(conversation_id)
                    self._last_run_at[conversation_id] = time.monotonic()
                self._queue.task_done()

    def schedule(
        self,
        *,
        store: Any,
        llm_client: Any,
        overlay_path: Path | None,
        conversation_id: str,
        force: bool = False,
    ) -> bool:
        """按防抖策略决定是否投递后台沉淀任务；返回 True 表示已入队。"""
        cid = str(conversation_id or "").strip()
        if not cid or cid.startswith(("group:", "wechaty:room:")) or not _is_writable_local_overlay(overlay_path):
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
            self._queue.put_nowait((store, llm_client, overlay_path, cid))
            return True
        except queue.Full:
            with self._lock:
                self._in_flight.discard(cid)
            return False
