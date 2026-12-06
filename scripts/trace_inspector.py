"""面向人工排查的 Trace 可视化解析与多 AI 独立分析后端。

职责边界：
- 只读扫描 `runtime_data/` 中的评测报告（`report.json`）及原始 trace（`.trace.json` /
  `trace.jsonl` / `agent_trace.log`），把几十上百条底层追踪事件整理为按轮次（Step）
  排列的四栏视图：给模型看了什么、模型做了什么决策、模型为什么这么做、审查依据是什么。
- 自动高亮工具/Schema/合同契约异常与审查打回，帮助维护者快速区分问题归属。
- 辅助分析模型完全由开发者自行配置：优先读取 `MAHJONG_TRACE_ANALYZER_*` 独立配置（任意 OpenAI 兼容模型），
  未单独配置时自动回退复用 `.env` 的 `MAHJONG_LLM_*`；同时支持 Antigravity（`agy`）、Codex（`codex`）、
  自定义只读 CLI（`MAHJONG_TRACE_ANALYZER_CLI_CMD`）或手动导入多视角并排对比；不修改任何业务运行态或原始评测证据。
"""

from __future__ import annotations

import dataclasses
import hashlib
import html
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mahjong_agent_runtime.env import load_dotenv_defaults  # noqa: E402
from mahjong_agent_runtime.llm import (  # noqa: E402
    AgentLLMConfig,
    OpenAICompatibleAgentClient,
    default_base_url,
)
from mahjong_agent_runtime.tracing import TraceEvent  # noqa: E402


DEFAULT_RUNTIME_ROOT = ROOT / "runtime_data"
DEFAULT_ANALYSIS_DIR = DEFAULT_RUNTIME_ROOT / "trace_inspector_analyses"
STATIC_HTML_PATH = ROOT / "scripts" / "static" / "trace_inspector.html"
DEFAULT_ENV_FILE = ROOT / ".env"
SUPPORTED_ANALYSIS_PROVIDERS = ("configured_llm", "antigravity", "codex", "external")
LEGACY_PROVIDER_ALIASES = {"deepseek": "configured_llm"}

# 明确归属工具/Schema/动作合同契约异常的事件名，用于向人工高亮“可能需要检查工具或合同”
CONTRACT_AND_TOOL_ERROR_STEPS = {
    "action_contract_error",
    "action_contract_repaired",
    "contract_error_feedback",
    "tool_argument_consistency_error",
    "tool_argument_consistency_feedback",
    "tool_explicit_fact_consistency_error",
    "tool_dependency_blocked",
    "tool_dependency_invalid",
    "objective_continuation_rejected",
    "parallel_tool_worker_failed",
    "llm_error",
    "agent_loop_detected",
    "agent_loop_aborted",
}

REVIEW_STEPS = {
    "customer_visible_content_review_prompt",
    "customer_visible_content_review_response",
    "customer_visible_content_review_result",
    "customer_visible_content_review_error",
    "customer_visible_content_review_failed",
    "customer_visible_content_review_contract_error",
    "customer_visible_text_generation_prompt",
    "customer_visible_text_generation_result",
    "customer_visible_text_generation_error",
    "customer_visible_text_generation_contract_error",
    "reply_money_fact_check",
}

# 扫描 runtime_data 时跳过明显不含评估报告的大目录，保证页面响应速度
SKIP_SCAN_DIRS = {
    ".git",
    "__pycache__",
    "node_modules",
    "android_rpa_toolchain",
    "android_wechat_vm",
    "agent-wechat",
    "agent-wechat-mahjong-listener",
    "desktop_launcher",
    "trace_inspector_analyses",
    "whitelist-history",
    "mem0-state",
}

_ANALYSIS_LOCK = threading.Lock()


def _now_iso() -> str:
    """返回当前 UTC ISO 时间戳。"""
    return datetime.now(timezone.utc).isoformat()


def _safe_json_load(path: Path) -> Any:
    """容错读取 JSON 文件，损坏或不存在时返回 None。"""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None


def _truncate_text(value: Any, limit: int = 320) -> str:
    """将任意值格式化为单行可控长度预览，避免前端卡片被长 JSON 撑爆。"""
    if value is None:
        return ""
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    text = text.strip()
    if len(text) <= limit:
        return text
    return text[:limit] + f"...（共 {len(text)} 字）"


def _case_uid(report_rel: str, scenario_id: str, trace_rel: str, iteration: Any = None) -> str:
    """为每个可排查案例生成稳定的短哈希 ID，用于前后端寻址与分析缓存。"""
    raw = f"{report_rel}|{scenario_id}|{trace_rel}|{iteration}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def _resolve_trace_path(raw_path: str | None, report_path: Path) -> Path | None:
    """解析报告中记录的 trace 路径；兼容绝对路径、相对仓库路径和相对报告目录路径。"""
    if not raw_path:
        return None
    candidate = Path(raw_path)
    if candidate.is_file():
        return candidate
    for base in (report_path.parent, ROOT):
        joined = (base / raw_path).resolve()
        if joined.is_file():
            return joined
    # 兜底：同目录或 traces 子目录下按文件名查找
    name = candidate.name
    if name:
        for fallback in (report_path.parent / name, report_path.parent / "traces" / name):
            if fallback.is_file():
                return fallback
    return None


def _iter_report_files(runtime_root: Path, max_depth: int = 5) -> list[Path]:
    """受深度和忽略目录约束地遍历 `report.json`，并按修改时间倒序排列。"""
    if not runtime_root.exists():
        return []
    found: list[Path] = []
    root_parts = len(runtime_root.parts)
    for current, dirs, files in os.walk(runtime_root):
        cur_path = Path(current)
        depth = len(cur_path.parts) - root_parts
        dirs[:] = [
            d for d in dirs
            if d not in SKIP_SCAN_DIRS and not d.startswith(".") and depth < max_depth
        ]
        if "report.json" in files:
            found.append(cur_path / "report.json")
    found.sort(key=lambda p: p.stat().st_mtime if p.exists() else 0.0, reverse=True)
    return found


def _extract_failed_checks(item: dict[str, Any]) -> list[dict[str, Any]]:
    """从不同格式的评测条目中统一抽取失败断言，保留人类可读的失败原因。"""
    failed: list[dict[str, Any]] = []
    checks = item.get("checks")
    if isinstance(checks, list):
        for chk in checks:
            if not isinstance(chk, dict) or chk.get("passed", True) is True:
                continue
            name = str(chk.get("name") or "unnamed_check")
            reason = _summarize_check_failure(chk)
            failed.append({
                "name": name,
                "reason": reason,
                "expected": chk.get("expected"),
                "actual": chk.get("actual"),
                "violations": chk.get("violations"),
            })
    elif isinstance(checks, dict):
        for name, val in checks.items():
            if val is False:
                failed.append({"name": str(name), "reason": f"{name} 未通过（False）", "expected": True, "actual": False})
    for key in ("failure_reasons", "errors", "violations"):
        raw = item.get(key)
        if isinstance(raw, list):
            for entry in raw:
                if entry:
                    failed.append({"name": key, "reason": _truncate_text(entry, 300), "actual": entry})
    if item.get("error"):
        failed.append({"name": "error", "reason": _truncate_text(item["error"], 300), "actual": item["error"]})
    return failed


def _summarize_check_failure(chk: dict[str, Any]) -> str:
    """将冗长的断言 actual 字段（尤其是语义判定或恢复指标）提炼为一句可读结论。"""
    name = str(chk.get("name") or "")
    actual = chk.get("actual")
    expected = chk.get("expected")
    if isinstance(actual, dict):
        # 语义判定对象提取 verdict/reason
        if any(k in actual for k in ("reason", "reasoning", "summary", "verdict")):
            parts = []
            for k in ("verdict", "passed", "summary", "reason", "reasoning"):
                if actual.get(k) not in (None, ""):
                    parts.append(f"{k}={actual[k]}")
            if parts:
                return _truncate_text("；".join(parts), 360)
        if "attempts" in actual and isinstance(actual["attempts"], list) and actual["attempts"]:
            last = actual["attempts"][-1]
            if isinstance(last, dict):
                parsed = last.get("parsed") if isinstance(last.get("parsed"), dict) else {}
                for source in (parsed, last):
                    for k in ("reason", "reasoning", "summary", "verdict", "error"):
                        if source.get(k):
                            return _truncate_text(f"{k}: {source[k]}", 360)
        if "quality_status" in actual:
            return (
                f"quality_status={actual.get('quality_status')}, "
                f"contract_errors={actual.get('action_contract_error_count', 0)}, "
                f"tool_param_errors={actual.get('tool_parameter_error_count', 0)}"
            )
    if expected is not None:
        return f"期望 {_truncate_text(expected, 120)}，实际 {_truncate_text(actual, 180)}"
    return f"{name}: {_truncate_text(actual, 260)}"


def _summarize_semantic_assessment(raw: Any) -> dict[str, Any] | None:
    """提取语义判定（semantic_assessment / semantic）的核心结论与理由。"""
    if not isinstance(raw, dict):
        return None
    summary: dict[str, Any] = {}
    for k in ("passed", "verdict", "score", "reason", "reasoning", "summary", "error", "status"):
        if k in raw and raw[k] is not None:
            summary[k] = raw[k]
    attempts = raw.get("attempts")
    if isinstance(attempts, list) and attempts:
        last = attempts[-1]
        if isinstance(last, dict):
            parsed = last.get("parsed") if isinstance(last.get("parsed"), dict) else {}
            for k in ("passed", "verdict", "reason", "reasoning", "summary", "missing_points", "violations"):
                if k in parsed and parsed[k] is not None and k not in summary:
                    summary[k] = parsed[k]
            if "content" in last and not summary:
                summary["raw_content"] = _truncate_text(last["content"], 600)
            summary["attempt_count"] = len(attempts)
    return summary or None


def scan_cases(
    *,
    runtime_root: Path | None = None,
    analysis_dir: Path | None = None,
    only_failed: bool = False,
    limit: int = 120,
) -> list[dict[str, Any]]:
    """扫描 `runtime_data` 下的评测报告并建立统一案例索引（默认失败案例置顶）。"""
    base = (runtime_root or DEFAULT_RUNTIME_ROOT).resolve()
    ana_dir = (analysis_dir or DEFAULT_ANALYSIS_DIR).resolve()
    cases: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for report_path in _iter_report_files(base):
        data = _safe_json_load(report_path)
        if not isinstance(data, dict):
            continue
        try:
            report_rel = str(report_path.relative_to(ROOT))
        except ValueError:
            report_rel = str(report_path)
        mtime = report_path.stat().st_mtime
        group_name = str(report_path.parent.relative_to(base)) if report_path.parent != base else "."

        # 格式 A：标准 live/comparison eval 报告（包含 reports 列表）
        if isinstance(data.get("reports"), list):
            for item in data["reports"]:
                if not isinstance(item, dict):
                    continue
                status = str(item.get("status") or ("passed" if item.get("passed", True) else "failed"))
                is_failed = status != "passed"
                if only_failed and not is_failed:
                    continue
                trace_path = _resolve_trace_path(item.get("raw_trace_path") or item.get("trace_path"), report_path)
                trace_rel = _rel_to_root(trace_path) if trace_path else ""
                scenario_id = str(item.get("scenario_id") or item.get("case_id") or "unknown")
                uid = _case_uid(report_rel, scenario_id, trace_rel, item.get("iteration"))
                if uid in seen_ids:
                    continue
                seen_ids.add(uid)
                failed_checks = _extract_failed_checks(item)
                input_obj = item.get("input") if isinstance(item.get("input"), dict) else {}
                cases.append({
                    "id": uid,
                    "scenario_id": scenario_id,
                    "status": status,
                    "is_failed": is_failed,
                    "group": group_name,
                    "report_path": report_rel,
                    "trace_path": trace_rel,
                    "has_trace": bool(trace_path and trace_path.is_file()),
                    "trace_id": str(item.get("trace_id") or ""),
                    "user_input": str(input_obj.get("text") or item.get("input") or ""),
                    "sender_name": str(input_obj.get("sender_name") or ""),
                    "final_reply": str(item.get("final_reply") or ""),
                    "tool_names": list(item.get("tool_names") or []),
                    "failed_checks": failed_checks,
                    "failed_check_names": [c["name"] for c in failed_checks],
                    "semantic_summary": _summarize_semantic_assessment(item.get("semantic_assessment")),
                    "mtime": mtime,
                    "updated_at": datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M"),
                    "analyses_present": list_saved_analysis_providers(uid, analysis_dir=ana_dir),
                })

        # 格式 B：单场景/多轮 probe 报告（包含 turns 列表，如 owner_duration_fallback）
        elif isinstance(data.get("turns"), list):
            status = str(data.get("status") or "unknown")
            is_failed = status != "passed"
            if only_failed and not is_failed:
                continue
            for idx, turn in enumerate(data["turns"]):
                if not isinstance(turn, dict):
                    continue
                result = turn.get("result") if isinstance(turn.get("result"), dict) else {}
                trace_path = _resolve_trace_path(
                    turn.get("trace_path") or result.get("trace_path"), report_path
                )
                # 兜底：在同目录找 .trace.json / trace.jsonl
                if trace_path is None:
                    for guess in sorted(report_path.parent.glob("*.trace.json")) + sorted(report_path.parent.glob("*trace*.jsonl")):
                        trace_path = guess
                        break
                trace_rel = _rel_to_root(trace_path) if trace_path else ""
                scenario_id = f"{report_path.parent.name}#turn{idx + 1}"
                uid = _case_uid(report_rel, scenario_id, trace_rel, idx)
                if uid in seen_ids:
                    continue
                seen_ids.add(uid)
                failed_checks = _extract_failed_checks(turn)
                src_turn = turn.get("source_turn") if isinstance(turn.get("source_turn"), dict) else {}
                cases.append({
                    "id": uid,
                    "scenario_id": scenario_id,
                    "status": status,
                    "is_failed": is_failed,
                    "group": group_name,
                    "report_path": report_rel,
                    "trace_path": trace_rel,
                    "has_trace": bool(trace_path and trace_path.is_file()),
                    "trace_id": str(result.get("trace_id") or ""),
                    "user_input": str(src_turn.get("text") or src_turn.get("content") or ""),
                    "sender_name": str(src_turn.get("sender_name") or src_turn.get("role") or ""),
                    "final_reply": str(result.get("final_reply") or ""),
                    "tool_names": [
                        str(t.get("name")) for t in (result.get("tool_results") or []) if isinstance(t, dict) and t.get("name")
                    ],
                    "failed_checks": failed_checks,
                    "failed_check_names": [c["name"] for c in failed_checks],
                    "semantic_summary": _summarize_semantic_assessment(turn.get("semantic")),
                    "mtime": mtime,
                    "updated_at": datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M"),
                    "analyses_present": list_saved_analysis_providers(uid, analysis_dir=ana_dir),
                })

        # 格式 C：微信回复观察报告（包含 cases 列表，如 wechat_private_reply_*）
        elif isinstance(data.get("cases"), list):
            for item in data["cases"]:
                if not isinstance(item, dict):
                    continue
                failed_checks = _extract_failed_checks(item)
                raw_status = item.get("status")
                if raw_status is None:
                    status = "failed" if failed_checks else "passed"
                else:
                    status = str(raw_status)
                is_failed = (
                    bool(failed_checks)
                    or item.get("visible_review_passed") is False
                    or status in {"failed", "error", "needs_human"}
                )
                if only_failed and not is_failed:
                    continue
                trace_path = _resolve_trace_path(item.get("trace") or item.get("trace_path"), report_path)
                trace_rel = _rel_to_root(trace_path) if trace_path else ""
                scenario_id = str(item.get("case_id") or "case")
                uid = _case_uid(report_rel, scenario_id, trace_rel, None)
                if uid in seen_ids:
                    continue
                seen_ids.add(uid)
                cases.append({
                    "id": uid,
                    "scenario_id": scenario_id,
                    "status": status,
                    "is_failed": is_failed,
                    "group": group_name,
                    "report_path": report_rel,
                    "trace_path": trace_rel,
                    "has_trace": bool(trace_path and trace_path.is_file()),
                    "trace_id": "",
                    "user_input": str(item.get("question") or ""),
                    "sender_name": "客户",
                    "final_reply": str(item.get("reply") or ""),
                    "tool_names": list(item.get("reads") or []),
                    "failed_checks": failed_checks,
                    "failed_check_names": [c["name"] for c in failed_checks],
                    "semantic_summary": None,
                    "mtime": mtime,
                    "updated_at": datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M"),
                    "analyses_present": list_saved_analysis_providers(uid, analysis_dir=ana_dir),
                })

    # 优先按「失败且有 trace > 失败 > 最新修改时间」排序，让最值得排查的案例排在最前
    cases.sort(
        key=lambda c: (
            1 if (c["is_failed"] and c["has_trace"]) else 0,
            1 if c["is_failed"] else 0,
            1 if c["has_trace"] else 0,
            c["mtime"],
        ),
        reverse=True,
    )
    return cases[:limit]


def _rel_to_root(path: Path | None) -> str:
    """将绝对路径安全转为相对仓库根路径，便于界面展示与复用。"""
    if path is None:
        return ""
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path.resolve())


def load_trace_events(trace_path: Path, trace_id: str | None = None) -> tuple[str, list[dict[str, Any]]]:
    """统一读取 `.trace.json`、`trace.jsonl` 或 `agent_trace.log` 为标准事件字典列表。"""
    if not trace_path.is_file():
        return trace_id or "", []
    text = trace_path.read_text(encoding="utf-8", errors="replace")
    stripped = text.lstrip()
    # 1. JSON 对象或列表格式（*.trace.json）
    if stripped.startswith("{") or stripped.startswith("["):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict) and isinstance(parsed.get("events"), list):
                resolved_id = str(parsed.get("trace_id") or trace_id or "")
                return resolved_id, [e for e in parsed["events"] if isinstance(e, dict)]
            if isinstance(parsed, list):
                resolved_id = trace_id or (str(parsed[0].get("trace_id", "")) if parsed and isinstance(parsed[0], dict) else "")
                return resolved_id, [e for e in parsed if isinstance(e, dict)]
        except json.JSONDecodeError:
            pass

    # 2. JSONL 或 TraceEvent 日志行格式（trace.jsonl / agent_trace.log）
    events: list[dict[str, Any]] = []
    detected_id = trace_id or ""
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parsed_ev: dict[str, Any] | None = None
        if line.startswith("{"):
            try:
                obj = json.loads(line)
                if isinstance(obj, dict) and obj.get("step"):
                    parsed_ev = obj
            except json.JSONDecodeError:
                parsed_ev = None
        else:
            ev = TraceEvent.from_log_line(line)
            if ev is not None:
                parsed_ev = ev.to_dict()
        if parsed_ev is None:
            continue
        if trace_id and parsed_ev.get("trace_id") and parsed_ev.get("trace_id") != trace_id:
            continue
        if not detected_id and parsed_ev.get("trace_id"):
            detected_id = str(parsed_ev["trace_id"])
        events.append(parsed_ev)
    return detected_id, events


def build_human_readable_trace(
    events: list[dict[str, Any]],
    *,
    case_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """将原始追踪事件流结构化为「按轮次排列的四栏可读视图」。

    每轮次（Step）严格聚合四个板块，直击人工排错核心：
    1. `context_view`: 给模型看了什么（高信号摘要 + 可展开原文/消息）
    2. `decision_view`: 模型做了什么决策（动作、工具调用与返回值、回复草稿、契约告警）
    3. `reasoning_view`: 模型为什么这么做（推理摘要、目标状态、计划、修正原因、耗时）
    4. `review_view`: 审查的时候依据是什么（审了什么、看到了什么输入、通过/打回及违规依据）
    """
    steps: list[dict[str, Any]] = []
    preamble_events: list[dict[str, Any]] = []
    postamble_events: list[dict[str, Any]] = []
    current_step: dict[str, Any] | None = None
    final_output: dict[str, Any] = {}
    money_checks: list[dict[str, Any]] = []
    user_input_event: dict[str, Any] = {}
    all_contract_alerts: list[dict[str, Any]] = []
    total_review_rejections = 0

    def _new_step(index: int, started_at: str) -> dict[str, Any]:
        return {
            "step_number": index,
            "started_at": started_at,
            "context_view": {
                "summary_cards": [],
                "available_tool_names": [],
                "prompt_stats": {},
                "context_packed_stats": {},
                "progress_hints": [],
                "raw_context": None,
                "prompt_messages": None,
            },
            "decision_view": {
                "goal": "",
                "objective_status": "",
                "response_mode": "",
                "reply_to_user": "",
                "needs_human": False,
                "stop_reason": "",
                "tool_calls": [],
                "tool_results": [],
                "contract_alerts": [],
            },
            "reasoning_view": {
                "reasoning_summary": "",
                "objective_state": {},
                "objective_plan": None,
                "plan_revision_reason": "",
                "self_assessment": None,
                "llm_meta": {},
                "raw_llm_content": "",
            },
            "review_view": {
                "reviews": [],
                "text_generations": [],
                "money_checks": [],
                "has_rejection": False,
            },
            "raw_event_steps": [],
        }

    # 跟踪当前待配对的审查输入 prompt，挂接到紧随其后的审查结果卡片上
    pending_review_prompt: dict[str, Any] | None = None

    for ev in events:
        step_name = str(ev.get("step") or "")
        content = ev.get("content") if isinstance(ev.get("content"), dict) else {}
        occurred_at = str(ev.get("time") or "")
        level = str(ev.get("level") or "INFO")

        if step_name == "user_input":
            user_input_event = content.get("message") if isinstance(content.get("message"), dict) else content
            preamble_events.append({"step": step_name, "time": occurred_at, "level": level, "summary": _truncate_text(user_input_event.get("text") or content, 160)})
            continue

        # 以 context_built 作为新一轮主模型决策的清晰分界线
        if step_name == "context_built":
            current_step = _new_step(len(steps) + 1, occurred_at)
            steps.append(current_step)
            pending_review_prompt = None
            current_step["raw_event_steps"].append(step_name)
            _populate_context_view(current_step["context_view"], content)
            continue

        if current_step is None:
            if step_name == "context_packed":
                # 暂存供紧跟其后的 context_built 合并
                preamble_events.append({"step": step_name, "time": occurred_at, "level": level, "content": content})
            elif step_name == "task_context_prepared":
                preamble_events.append({
                    "step": step_name,
                    "time": occurred_at,
                    "level": level,
                    "summary": f"task_context={content.get('task_context', {}).get('task_context_id', '')}, reason={content.get('reason', '')}, active_games={content.get('related_active_game_ids', [])}",
                })
            continue

        current_step["raw_event_steps"].append(step_name)

        if step_name == "context_packed":
            current_step["context_view"]["context_packed_stats"] = {
                "included_turns": content.get("included_turn_count"),
                "omitted_turns": content.get("omitted_turn_count"),
                "estimated_recent_tokens": content.get("estimated_recent_conversation_tokens"),
                "checkpoint_present": content.get("conversation_checkpoint_present"),
                "explicit_task_facts": content.get("explicit_task_fact_count"),
                "latest_tool_results": content.get("latest_tool_result_count"),
            }
        elif step_name in {"llm_prompt", "llm_prompt_after_context_compaction"}:
            msgs = content.get("messages") if isinstance(content.get("messages"), list) else []
            current_step["context_view"]["prompt_messages"] = _project_prompt_messages(msgs)
            sys_chars = sum(len(str(m.get("content") or "")) for m in msgs if isinstance(m, dict) and m.get("role") == "system")
            user_chars = sum(len(str(m.get("content") or "")) for m in msgs if isinstance(m, dict) and m.get("role") != "system")
            current_step["context_view"]["prompt_stats"].update({
                "message_count": len(msgs),
                "system_chars": sys_chars,
                "user_chars": user_chars,
                "compacted": step_name == "llm_prompt_after_context_compaction",
            })
        elif step_name in {"context_budget_precheck", "budget_checked"}:
            if content.get("estimated_tokens") is not None:
                current_step["context_view"]["prompt_stats"]["estimated_tokens"] = content.get("estimated_tokens")
            if content.get("max_tokens_per_call") is not None:
                current_step["context_view"]["prompt_stats"]["max_tokens_per_call"] = content.get("max_tokens_per_call")
        elif step_name == "agent_progress_hint_injected":
            current_step["context_view"]["progress_hints"].append(content)
        elif step_name == "llm_response":
            diag = content.get("completion_diagnostics") if isinstance(content.get("completion_diagnostics"), dict) else {}
            usage = _extract_usage_from_diagnostics(diag)
            reasoning_len = _extract_reasoning_length(diag)
            current_step["reasoning_view"]["llm_meta"] = {
                "elapsed_ms": content.get("elapsed_ms"),
                "usage": usage,
                "reasoning_chars": reasoning_len,
                "step_index": content.get("step_index"),
            }
            current_step["reasoning_view"]["raw_llm_content"] = str(content.get("content") or "")
        elif step_name == "action_proposed":
            dec = current_step["decision_view"]
            rea = current_step["reasoning_view"]
            dec["goal"] = str(content.get("goal") or "")
            dec["objective_status"] = str(content.get("objective_status") or "")
            dec["response_mode"] = str(content.get("response_mode") or "")
            dec["reply_to_user"] = str(content.get("reply_to_user") or "")
            dec["needs_human"] = bool(content.get("needs_human", False))
            dec["stop_reason"] = str(content.get("stop_reason") or "")
            dec["tool_calls"] = [
                tc for tc in (content.get("tool_calls") or []) if isinstance(tc, dict)
            ]
            rea["reasoning_summary"] = str(content.get("reasoning_summary") or "")
            if isinstance(content.get("objective_state"), dict):
                rea["objective_state"] = content["objective_state"]
            if content.get("objective_plan") is not None:
                rea["objective_plan"] = content["objective_plan"]
            rea["plan_revision_reason"] = str(content.get("plan_revision_reason") or "")
            if content.get("self_assessment") is not None:
                rea["self_assessment"] = content["self_assessment"]
        elif step_name == "objective_plan_proposed":
            if content.get("objective_plan") is not None and not current_step["reasoning_view"]["objective_plan"]:
                current_step["reasoning_view"]["objective_plan"] = content["objective_plan"]
        elif step_name == "agent_self_assessment":
            current_step["reasoning_view"]["self_assessment"] = content
        elif step_name == "action_after_customer_visible_text_generation":
            # 话术生成改写了最终回复或邀约时更新展示，同时保留记录
            if content.get("reply_to_user"):
                current_step["decision_view"]["reply_to_user"] = str(content["reply_to_user"])
        elif step_name == "tool_result":
            name = str(content.get("name") or "")
            # 跳过内部包装的 review tool_result 重复展示，只保留真实业务工具与告警
            is_internal_review_tool = name in {"customer_visible_content_review", "customer_visible_text_generation"}
            if not is_internal_review_tool:
                tr_entry = {
                    "name": name,
                    "call_id": content.get("call_id"),
                    "called": content.get("called"),
                    "allowed": content.get("allowed"),
                    "error": content.get("error"),
                    "deduplicated": content.get("deduplicated"),
                    "state_transitions": content.get("state_transitions") or [],
                    "result": content.get("result"),
                    "result_preview": _summarize_tool_result(name, content.get("result"), content.get("error")),
                }
                current_step["decision_view"]["tool_results"].append(tr_entry)
                if content.get("allowed") is False or content.get("error"):
                    alert = {
                        "step_number": current_step["step_number"],
                        "type": "tool_rejected_or_error",
                        "tool_name": name,
                        "message": str(content.get("error") or f"工具 {name} 被拒绝执行 (allowed=false)"),
                        "detail": content,
                    }
                    current_step["decision_view"]["contract_alerts"].append(alert)
                    all_contract_alerts.append(alert)
        elif step_name in CONTRACT_AND_TOOL_ERROR_STEPS:
            alert = {
                "step_number": current_step["step_number"],
                "type": step_name,
                "tool_name": str(content.get("tool_name") or content.get("name") or ""),
                "message": _summarize_contract_alert(step_name, content),
                "detail": content,
            }
            current_step["decision_view"]["contract_alerts"].append(alert)
            all_contract_alerts.append(alert)
        elif step_name == "customer_visible_content_review_prompt":
            msgs = content.get("messages") if isinstance(content.get("messages"), list) else []
            pending_review_prompt = {
                "messages": _project_prompt_messages(msgs, include_system_preview=True),
                "review_runtime_config": content.get("review_runtime_config"),
            }
        elif step_name == "customer_visible_content_review_result":
            approved = bool(content.get("approved", False))
            if not approved:
                current_step["review_view"]["has_rejection"] = True
                total_review_rejections += 1
            review_card = {
                "kind": "content_review",
                "approved": approved,
                "raw_approved": content.get("raw_approved"),
                "needs_human": bool(content.get("needs_human", False)),
                "review_scope": str(content.get("review_scope") or ""),
                "reasoning_summary": str(content.get("reasoning_summary") or ""),
                "violations": list(content.get("violations") or []),
                "item_reviews": list(content.get("item_reviews") or []),
                "review_prompt": pending_review_prompt,
            }
            current_step["review_view"]["reviews"].append(review_card)
            pending_review_prompt = None
        elif step_name in {
            "customer_visible_content_review_error",
            "customer_visible_content_review_failed",
            "customer_visible_content_review_contract_error",
        }:
            current_step["review_view"]["has_rejection"] = True
            total_review_rejections += 1
            current_step["review_view"]["reviews"].append({
                "kind": step_name,
                "approved": False,
                "needs_human": True,
                "review_scope": "error",
                "reasoning_summary": _truncate_text(content, 300),
                "violations": [step_name],
                "item_reviews": [],
                "review_prompt": pending_review_prompt,
            })
            pending_review_prompt = None
        elif step_name == "customer_visible_text_generation_result":
            current_step["review_view"]["text_generations"].append(content)
        elif step_name == "reply_money_fact_check":
            mc = {
                "status": content.get("status"),
                "coverage": content.get("coverage"),
                "blocks": content.get("blocks") or [],
                "comparisons": content.get("comparisons") or [],
                "scope_assessment": content.get("scope_assessment"),
            }
            money_checks.append(mc)
            current_step["review_view"]["money_checks"].append(mc)
        elif step_name == "query_reply_state_assessment":
            current_step["review_view"]["reviews"].append({
                "kind": "query_reply_state_assessment",
                "approved": bool(content.get("passed", True)),
                "needs_human": False,
                "review_scope": "query_reply_state",
                "reasoning_summary": _truncate_text(content, 300),
                "violations": list(content.get("violations") or []),
                "item_reviews": [],
                "review_prompt": None,
            })
        elif step_name == "final_output":
            final_output = content
            postamble_events.append({"step": step_name, "time": occurred_at, "level": level, "content": content})

    # 把每个 step 内的 tool_calls 与 tool_results 做按序/按 call_id 关联，方便前端并排看“传了什么参数 -> 返回什么结果”
    for st in steps:
        _pair_tools(st["decision_view"])

    # 提取顶层总览指标
    meta = case_meta or {}
    return {
        "meta": meta,
        "overview": {
            "user_input": str(user_input_event.get("text") or meta.get("user_input") or ""),
            "sender_name": str(user_input_event.get("sender_name") or meta.get("sender_name") or ""),
            "sent_at": str(user_input_event.get("sent_at") or ""),
            "final_reply": str(final_output.get("reply") or meta.get("final_reply") or ""),
            "objective_status": str(final_output.get("objective_status") or ""),
            "step_count": len(steps),
            "raw_event_count": len(events),
            "review_rejection_count": total_review_rejections,
            "contract_alert_count": len(all_contract_alerts),
            "contract_alerts": all_contract_alerts,
            "money_checks": money_checks,
            "failed_checks": meta.get("failed_checks") or [],
            "semantic_summary": meta.get("semantic_summary"),
        },
        "preamble": preamble_events,
        "steps": steps,
        "postamble": postamble_events,
    }


def _populate_context_view(view: dict[str, Any], ctx: dict[str, Any]) -> None:
    """从庞大的 `context_built` 中提炼人眼最关心的事实卡片，同时保留完整原始快照。"""
    cards: list[dict[str, Any]] = []

    current_msg = ctx.get("current_message")
    if isinstance(current_msg, dict):
        cards.append({
            "key": "current_message",
            "title": "本轮客户消息",
            "highlight": True,
            "summary": f"{current_msg.get('sender_name', '客户')}: 「{current_msg.get('text', '')}」",
            "data": current_msg,
        })

    recent = ctx.get("recent_conversation")
    if isinstance(recent, list) and recent:
        lines = []
        for turn in recent[-6:]:
            if isinstance(turn, dict):
                role = turn.get("role") or turn.get("sender_name") or "?"
                txt = turn.get("text") or turn.get("content") or ""
                lines.append(f"[{role}] {_truncate_text(txt, 100)}")
        cards.append({
            "key": "recent_conversation",
            "title": f"近期对话（{len(recent)} 条）",
            "summary": " | ".join(lines[-3:]),
            "data": recent,
        })

    checkpoint = ctx.get("conversation_checkpoint")
    if checkpoint:
        cards.append({
            "key": "conversation_checkpoint",
            "title": "对话 Checkpoint",
            "summary": _truncate_text(checkpoint, 200),
            "data": checkpoint,
        })

    explicit_facts = ctx.get("explicit_task_facts")
    if explicit_facts:
        cards.append({
            "key": "explicit_task_facts",
            "title": "已提取明确条件",
            "summary": _truncate_text(explicit_facts, 220),
            "data": explicit_facts,
        })

    profile = ctx.get("sender_profile")
    if isinstance(profile, dict) and profile:
        brief_keys = [
            f"{k}={profile[k]}"
            for k in ("nickname", "preferred_game_types", "preferred_stakes", "smoking_preference", "notes")
            if profile.get(k) not in (None, "", [], {})
        ]
        cards.append({
            "key": "sender_profile",
            "title": "客户画像",
            "summary": "，".join(brief_keys) if brief_keys else _truncate_text(profile, 180),
            "data": profile,
        })

    memberships = ctx.get("sender_active_game_memberships")
    if memberships:
        cards.append({
            "key": "sender_active_game_memberships",
            "title": f"客户已参与的局（{len(memberships) if isinstance(memberships, list) else 1}）",
            "highlight": True,
            "summary": _truncate_text(memberships, 240),
            "data": memberships,
        })

    active_games = ctx.get("active_games") or ctx.get("active_game_visible_summaries")
    if active_games:
        count = len(active_games) if isinstance(active_games, list) else 1
        cards.append({
            "key": "active_games",
            "title": f"当前活跃局（{count}）",
            "summary": _truncate_text(active_games, 240),
            "data": active_games,
        })

    prev_tools = ctx.get("previous_tool_results")
    if isinstance(prev_tools, list) and prev_tools:
        names = [str(item.get("name") or "?") for item in prev_tools if isinstance(item, dict)]
        cards.append({
            "key": "previous_tool_results",
            "title": f"上一轮回灌的工具/审查结果（{len(prev_tools)}）",
            "highlight": True,
            "summary": " → ".join(names),
            "data": prev_tools,
        })

    for optional_key, label in (
        ("quoted_message_context", "引用消息上下文"),
        ("active_follow_ups", "待跟进事项"),
        ("active_participation_deadlines", "参与截止时间"),
        ("sender_relationships", "人际关系/避让"),
        ("task_memories", "任务记忆"),
        ("reply_constraints", "回复约束"),
        ("system_trigger", "系统触发器"),
    ):
        val = ctx.get(optional_key)
        if val not in (None, "", [], {}):
            cards.append({
                "key": optional_key,
                "title": label,
                "summary": _truncate_text(val, 200),
                "data": val,
            })

    available_tools = ctx.get("available_tools")
    tool_names: list[str] = []
    if isinstance(available_tools, list):
        for t in available_tools:
            if isinstance(t, dict) and t.get("name"):
                tool_names.append(str(t["name"]))
            elif isinstance(t, str):
                tool_names.append(t)

    view["summary_cards"] = cards
    view["available_tool_names"] = tool_names
    view["raw_context"] = ctx


def _project_prompt_messages(
    messages: list[Any],
    *,
    include_system_preview: bool = False,
) -> list[dict[str, Any]]:
    """整理发给模型的 messages：保留原文但标记系统提示词长度，防止界面默认展开 8 万字。"""
    projected: list[dict[str, Any]] = []
    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "unknown")
        content = str(msg.get("content") or "")
        entry: dict[str, Any] = {
            "index": idx,
            "role": role,
            "char_count": len(content),
            "preview": _truncate_text(content, 280),
            # 系统提示词往往高达 2~8 万字符；完整保留但前端默认折叠
            "content": content if (role != "system" or include_system_preview or len(content) <= 120000) else content[:120000],
            "is_large_system": role == "system" and len(content) > 4000,
        }
        projected.append(entry)
    return projected


def _extract_usage_from_diagnostics(diag: dict[str, Any]) -> dict[str, Any]:
    """从 completion_diagnostics 提取最后一次成功尝试的 token 用量。"""
    attempts = diag.get("attempts")
    if isinstance(attempts, list) and attempts:
        last = attempts[-1]
        if isinstance(last, dict) and isinstance(last.get("usage"), dict):
            return last["usage"]
    if isinstance(diag.get("usage"), dict):
        return diag["usage"]
    return {}


def _extract_reasoning_length(diag: dict[str, Any]) -> int | None:
    """提取模型内部思考字段（reasoning_content / reasoning）的字符长度。"""
    attempts = diag.get("attempts")
    if isinstance(attempts, list) and attempts:
        last = attempts[-1]
        if isinstance(last, dict) and isinstance(last.get("reasoning_fields"), dict):
            for field in ("reasoning_content", "reasoning"):
                rf = last["reasoning_fields"].get(field)
                if isinstance(rf, dict) and isinstance(rf.get("length"), int):
                    return rf["length"]
    return None


def _summarize_tool_result(name: str, result: Any, error: Any) -> str:
    """为工具返回值生成一眼可读的一句话摘要。"""
    if error:
        return f"报错：{error}"
    if isinstance(result, dict):
        if "games" in result and isinstance(result["games"], list):
            return f"查到 {len(result['games'])} 个局"
        if "game" in result and isinstance(result["game"], dict):
            g = result["game"]
            return f"局 {g.get('game_id', '')}，状态={g.get('status', '')}"
        if "candidates" in result and isinstance(result["candidates"], list):
            return f"匹配到 {len(result['candidates'])} 位候选人"
        if "drafts" in result and isinstance(result["drafts"], list):
            return f"生成 {len(result['drafts'])} 条邀约草稿"
        if "status" in result:
            return f"status={result['status']}"
    return _truncate_text(result, 180)


def _summarize_contract_alert(step_name: str, content: dict[str, Any]) -> str:
    """把合同/工具参数一致性错误整理成直观中文告警。"""
    for key in ("error", "reason", "message", "feedback", "detail"):
        if content.get(key):
            return f"[{step_name}] {_truncate_text(content[key], 260)}"
    return f"[{step_name}] {_truncate_text(content, 240)}"


def _pair_tools(decision_view: dict[str, Any]) -> None:
    """把模型提出的 tool_calls 与实际执行的 tool_results 配对，减少人工上下对照成本。"""
    calls = decision_view.get("tool_calls") or []
    results = decision_view.get("tool_results") or []
    by_call_id = {str(r.get("call_id")): r for r in results if r.get("call_id")}
    paired: list[dict[str, Any]] = []
    used_indices: set[int] = set()

    for idx, tc in enumerate(calls):
        cid = str(tc.get("call_id") or "")
        matched = by_call_id.get(cid) if cid else None
        if matched is not None:
            for r_i, r in enumerate(results):
                if r is matched:
                    used_indices.add(r_i)
                    break
        else:
            # 无 call_id 时按同名顺序配对
            for r_i, r in enumerate(results):
                if r_i not in used_indices and r.get("name") == tc.get("name"):
                    matched = r
                    used_indices.add(r_i)
                    break
        paired.append({
            "index": idx + 1,
            "name": tc.get("name") or "",
            "call_id": cid,
            "arguments": tc.get("arguments") if isinstance(tc.get("arguments"), dict) else tc.get("arguments"),
            "result": matched,
        })

    # 把未匹配到 call 的独立结果也补上，避免静默丢信息
    for r_i, r in enumerate(results):
        if r_i not in used_indices:
            paired.append({
                "index": len(paired) + 1,
                "name": r.get("name") or "",
                "call_id": r.get("call_id") or "",
                "arguments": None,
                "result": r,
            })
    decision_view["paired_tools"] = paired


# ---------------------------------------------------------------------------
# 多 AI 独立辅助分析：DS（系统内置） / Antigravity（agy CLI 或导入） / Codex（CLI 或导入）
# ---------------------------------------------------------------------------


def build_diagnostic_digest(parsed_trace: dict[str, Any]) -> str:
    """将结构化 trace 压缩为高信噪比、适合任意 AI（DS/Antigravity/Codex）独立诊断的文本包。

    设计意图：
    - 剥离 85KB 系统提示词原文与底层 checkpoint/lease 噪声，只保留每一轮「给模型看了什么关键事实」、
      「模型做了什么决策与工具调用」、「模型自述理由」、「工具报错/契约告警」及「审查依据与结论」。
    - 让不同 AI 基于完全一致的事实快照进行独立诊断，避免各看各的导致结论不可比。
    """
    meta = parsed_trace.get("meta") or {}
    ov = parsed_trace.get("overview") or {}
    lines: list[str] = [
        f"# 失败案例诊断上下文：{meta.get('scenario_id') or '未命名案例'}",
        f"- 状态：{meta.get('status', 'unknown')} | 报告：{meta.get('report_path', '')}",
        f"- 客户消息（{ov.get('sender_name', '客户')}）：{ov.get('user_input', '')}",
        f"- 最终回复：{ov.get('final_reply', '')}",
        f"- 轮次数：{ov.get('step_count', 0)} | 审查打回：{ov.get('review_rejection_count', 0)} 次 | 工具/契约告警：{ov.get('contract_alert_count', 0)} 条",
        "",
        "## 失败断言与评测结论",
    ]
    failed_checks = ov.get("failed_checks") or []
    if failed_checks:
        for chk in failed_checks:
            lines.append(f"- [{chk.get('name')}] {chk.get('reason')}")
    else:
        lines.append("- （无显式失败断言列表，请结合用户目标与最终回复判断）")
    if ov.get("semantic_summary"):
        lines.append(f"- 语义判定摘要：{json.dumps(ov['semantic_summary'], ensure_ascii=False)}")

    lines.append("")
    lines.append("## 逐轮执行回放（四栏浓缩）")
    for st in parsed_trace.get("steps") or []:
        lines.append(f"\n### 第 {st['step_number']} 轮（{st.get('started_at', '')}）")
        ctx = st.get("context_view") or {}
        lines.append("**1. 给模型看了什么（Context 关键事实）**")
        ps = ctx.get("prompt_stats") or {}
        if ps:
            lines.append(
                f"  - Prompt 规模：system={ps.get('system_chars', '?')} 字，user={ps.get('user_chars', '?')} 字，估算 token={ps.get('estimated_tokens', '?')}"
            )
        for card in ctx.get("summary_cards") or []:
            lines.append(f"  - {card['title']}：{card['summary']}")
            if card.get("key") in {"recent_conversation", "sender_active_game_memberships", "previous_tool_results", "explicit_task_facts"}:
                lines.append(f"    明细：{_truncate_text(card.get('data'), 600)}")

        dec = st.get("decision_view") or {}
        lines.append("**2. 模型做了什么决策（Decision & Tools）**")
        lines.append(f"  - goal={dec.get('goal')} | objective_status={dec.get('objective_status')} | response_mode={dec.get('response_mode')}")
        if dec.get("reply_to_user"):
            lines.append(f"  - reply_to_user：{dec['reply_to_user']}")
        for pt in dec.get("paired_tools") or []:
            res = pt.get("result") or {}
            lines.append(
                f"  - 工具 {pt['name']} 参数={_truncate_text(pt.get('arguments'), 320)} "
                f"=> allowed={res.get('allowed')} error={res.get('error')} 摘要={res.get('result_preview', '')}"
            )
        for al in dec.get("contract_alerts") or []:
            lines.append(f"  - [合同/工具告警] {al.get('message')}")

        rea = st.get("reasoning_view") or {}
        lines.append("**3. 模型为什么这么做（Reasoning）**")
        lines.append(f"  - reasoning_summary：{rea.get('reasoning_summary', '')}")
        if rea.get("plan_revision_reason"):
            lines.append(f"  - plan_revision_reason：{rea['plan_revision_reason']}")
        if rea.get("objective_state"):
            lines.append(f"  - objective_state：{_truncate_text(rea['objective_state'], 500)}")

        rev = st.get("review_view") or {}
        if rev.get("reviews") or rev.get("money_checks"):
            lines.append("**4. 审查依据与结论（Review）**")
            for r in rev.get("reviews") or []:
                lines.append(
                    f"  - scope={r.get('review_scope')} approved={r.get('approved')} "
                    f"violations={r.get('violations')} reasoning={r.get('reasoning_summary')}"
                )
                for ir in r.get("item_reviews") or []:
                    if isinstance(ir, dict):
                        lines.append(
                            f"    * item={ir.get('item_id')} approved={ir.get('approved')} "
                            f"violations={ir.get('violations')} suggested={_truncate_text(ir.get('suggested_safe_text'), 160)} "
                            f"reason={_truncate_text(ir.get('reasoning_summary'), 200)}"
                        )
            for mc in rev.get("money_checks") or []:
                lines.append(f"  - 金额核验：status={mc.get('status')} blocks={mc.get('blocks')}")

    return "\n".join(lines)


DIAGNOSTIC_SYSTEM_PROMPT = """你是一位精通垂类 Agent 架构（麻将馆私域运营 Agent）的资深架构师，正在帮项目负责人做 Trace 尸检分析。

重要原则（必须严格遵守）：
1. 禁止提出“在系统提示词里为这句具体话术追加 if-else 特例或堆砌样例”的劣质补丁——系统提示词已经太臃肿，会分散模型注意力。
2. 工具与 Schema 原则：除非证据明确指向工具定义模糊、参数语义冲突、或后端合同校验不合理，否则不要轻易建议修改工具或 Schema。
3. 严禁胡编：所有结论必须严格引用给定 Trace 中的具体轮次、字段、工具返回值或审查记录。

请直接输出结构清晰的简体中文 Markdown，包含以下 5 个小节（简洁犀利，避免空话）：
### 1. 一句话根因归类
明确归类到以下主因之一（可附次因）：`Context 信息缺失/误导`、`Tool/Schema 或合同契约问题`、`Prompt 原则冲突/注意力分散`、`独立内容审查误杀或漏检`、`评测断言本身过严/不合理`。

### 2. 关键转折点复盘（按轮次）
指出从第几轮开始偏离预期：模型当时看到了什么、为什么做了这个决定、哪里产生了认知偏差。

### 3. 审查环节评估
独立内容审查在这条 Trace 里是否起到了正向作用？有没有帮倒忙、给出冲突意见，或漏掉关键事实问题？

### 4. 工具 / Schema 是否需要调整
明确回答「需要」或「不需要」，并说明依据。

### 5. 最小化修复建议与反例验证
给出 1~2 条**结构性、偏减法或澄清原则**的修复方向，并给出 1 个必须同时验证的**相邻反例**（防止修好这个却把反面场景改坏）。"""


def build_external_prompt_bundle(parsed_trace: dict[str, Any]) -> str:
    """生成可直接复制给 Antigravity 或 Codex 对话窗口的完整独立分析提示词包。"""
    digest = build_diagnostic_digest(parsed_trace)
    return (
        "请你作为独立评审视角，不要直接修改代码，先基于以下真实 Trace 做结构化尸检分析。\n\n"
        f"{DIAGNOSTIC_SYSTEM_PROMPT}\n\n"
        "---\n\n"
        f"{digest}\n"
    )


def _analysis_file_path(case_id: str, analysis_dir: Path | None = None) -> Path:
    """返回某个案例对应的持久化多 AI 分析文件路径。"""
    safe_id = "".join(ch for ch in str(case_id) if ch.isalnum() or ch in ("_", "-"))[:64] or "unknown"
    base = (analysis_dir or DEFAULT_ANALYSIS_DIR).resolve()
    return base / f"{safe_id}.json"


def _normalize_provider(provider: str) -> str:
    """将分析来源名归一化到标准槽位，同时向后兼容早期 `deepseek` 缓存键。"""
    normalized = provider.strip().lower()
    normalized = LEGACY_PROVIDER_ALIASES.get(normalized, normalized)
    if normalized not in SUPPORTED_ANALYSIS_PROVIDERS:
        raise ValueError(f"不支持的分析来源：{provider}")
    return normalized


def load_saved_analyses(case_id: str, *, analysis_dir: Path | None = None) -> dict[str, Any]:
    """读取某个案例已保存的各路 AI 分析结果，并自动将旧键名归一化。"""
    path = _analysis_file_path(case_id, analysis_dir)
    data = _safe_json_load(path)
    if not isinstance(data, dict):
        return {}
    normalized: dict[str, Any] = {}
    for key, val in data.items():
        if not isinstance(val, dict) or not val.get("markdown"):
            continue
        std_key = LEGACY_PROVIDER_ALIASES.get(str(key).strip().lower(), str(key).strip().lower())
        if std_key in SUPPORTED_ANALYSIS_PROVIDERS:
            entry = dict(val)
            entry["provider"] = std_key
            normalized[std_key] = entry
    return normalized


def list_saved_analysis_providers(case_id: str, *, analysis_dir: Path | None = None) -> list[str]:
    """列出某案例已有缓存结果的分析来源名称，供左侧列表展示徽标。"""
    saved = load_saved_analyses(case_id, analysis_dir=analysis_dir)
    return [k for k in SUPPORTED_ANALYSIS_PROVIDERS if k in saved]


def save_analysis_entry(
    case_id: str,
    provider: str,
    *,
    markdown: str,
    model_label: str,
    mode: str,
    elapsed_ms: int | None = None,
    analysis_dir: Path | None = None,
) -> dict[str, Any]:
    """线程安全地持久化某一路 AI 的分析结论，便于刷新后留存与跨视角对比。"""
    normalized_provider = _normalize_provider(provider)
    path = _analysis_file_path(case_id, analysis_dir)
    entry = {
        "provider": normalized_provider,
        "model_label": model_label,
        "mode": mode,
        "markdown": markdown.strip(),
        "elapsed_ms": elapsed_ms,
        "updated_at": _now_iso(),
    }
    with _ANALYSIS_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        current = load_saved_analyses(case_id, analysis_dir=analysis_dir)
        current[normalized_provider] = entry
        path.write_text(json.dumps(current, ensure_ascii=False, indent=2), encoding="utf-8")
    return entry


def build_configured_analyzer_client(
    *,
    env_file: Path | None = None,
) -> tuple[OpenAICompatibleAgentClient | None, dict[str, Any]]:
    """按开发者环境配置构建通用 OpenAI 兼容分析客户端。

    优先级：
    1. 专属环境变量 `MAHJONG_TRACE_ANALYZER_API_KEY` + `MAHJONG_TRACE_ANALYZER_MODEL`
       （可选 `MAHJONG_TRACE_ANALYZER_PROVIDER` / `MAHJONG_TRACE_ANALYZER_BASE_URL`），
       便于开发者为排查分析独立指定任意模型（如 DeepSeek、OpenAI、Claude/Gemini 代理或本地 Ollama）。
    2. 未单独配置时，自动回退复用项目 `.env` 中的 `MAHJONG_LLM_*` 配置。
    """
    load_dotenv_defaults(env_file or DEFAULT_ENV_FILE)
    dedicated_key = os.getenv("MAHJONG_TRACE_ANALYZER_API_KEY", "").strip()
    dedicated_model = os.getenv("MAHJONG_TRACE_ANALYZER_MODEL", "").strip()
    if dedicated_key and dedicated_model:
        provider = os.getenv("MAHJONG_TRACE_ANALYZER_PROVIDER", "openai").strip() or "openai"
        base_url = os.getenv("MAHJONG_TRACE_ANALYZER_BASE_URL", "").strip() or default_base_url(provider)
        config = AgentLLMConfig(
            provider=provider,
            model=dedicated_model,
            api_key=dedicated_key,
            base_url=base_url,
            response_format="",
        )
        return OpenAICompatibleAgentClient(config=config), {
            "available": True,
            "source": "MAHJONG_TRACE_ANALYZER_*",
            "provider": provider,
            "model": dedicated_model,
            "base_url": base_url,
        }

    base_client = OpenAICompatibleAgentClient.from_env()
    if base_client is not None:
        # 主 Agent 默认开启 json_object 约束；诊断分析需要自然 Markdown，复制配置并关闭强制 JSON 模式
        diag_config = dataclasses.replace(base_client.config, response_format="")
        return OpenAICompatibleAgentClient(config=diag_config), {
            "available": True,
            "source": "MAHJONG_LLM_*",
            "provider": diag_config.provider,
            "model": diag_config.model,
            "base_url": diag_config.base_url,
        }

    return None, {
        "available": False,
        "source": "unconfigured",
        "provider": "",
        "model": "未配置",
        "base_url": "",
    }


def detect_analyzer_capabilities(*, env_file: Path | None = None) -> dict[str, Any]:
    """探测当前开发者环境可用的 AI 分析通道状态（绝不返回 API Key 等敏感信息）。"""
    _, api_info = build_configured_analyzer_client(env_file=env_file)
    agy_bin = os.getenv("ANTIGRAVITY_BIN") or shutil.which("agy")
    codex_bin = os.getenv("CODEX_BIN") or shutil.which("codex")
    custom_cli_cmd = os.getenv("MAHJONG_TRACE_ANALYZER_CLI_CMD", "").strip()
    return {
        "configured_llm": {
            **api_info,
            "mode": "api",
            "hint": (
                f"当前生效：{api_info['provider']}:{api_info['model']}（来源 {api_info['source']}）。"
                if api_info["available"]
                else "未检测到 API 模型配置。请在 .env 中配置 MAHJONG_TRACE_ANALYZER_MODEL / MAHJONG_TRACE_ANALYZER_API_KEY（或 MAHJONG_LLM_*）。"
            ),
        },
        "antigravity": {
            "available": bool(agy_bin),
            "cli_path": agy_bin or "",
            "mode": "cli_or_import",
            "hint": "检测到本地 agy CLI 可一键只读分析；未安装时可一键复制标准诊断包并粘贴保存结论。",
        },
        "codex": {
            "available": bool(codex_bin),
            "cli_path": codex_bin or "",
            "mode": "cli_or_import",
            "hint": "检测到本地 codex CLI 可一键只读分析；在 IDE 使用 Codex 时可复制诊断包并粘贴保存结论。",
        },
        "external": {
            "available": bool(custom_cli_cmd),
            "cli_cmd": custom_cli_cmd,
            "mode": "custom_cli_or_import",
            "hint": (
                f"已配置自定义 CLI 命令：{custom_cli_cmd}（通过 stdin 传入诊断包并读取 stdout）。"
                if custom_cli_cmd
                else "可用于接入 Claude / Gemini / 任意其他模型：可设置 MAHJONG_TRACE_ANALYZER_CLI_CMD 一键调用，或直接复制诊断包并粘贴结论对比。"
            ),
        },
    }


def run_configured_llm_analysis(
    case_id: str,
    parsed_trace: dict[str, Any],
    *,
    analysis_dir: Path | None = None,
    env_file: Path | None = None,
    timeout_seconds: float = 120.0,
) -> dict[str, Any]:
    """使用开发者配置的 OpenAI 兼容模型（MAHJONG_TRACE_ANALYZER_* 或 MAHJONG_LLM_*）执行尸检分析。"""
    client, info = build_configured_analyzer_client(env_file=env_file)
    if client is None:
        raise RuntimeError(
            "未检测到可用分析模型配置。请在 .env 中配置 MAHJONG_TRACE_ANALYZER_API_KEY + "
            "MAHJONG_TRACE_ANALYZER_MODEL（或配置主模型的 MAHJONG_LLM_API_KEY + MAHJONG_LLM_MODEL）。"
        )

    digest = build_diagnostic_digest(parsed_trace)
    messages = [
        {"role": "system", "content": DIAGNOSTIC_SYSTEM_PROMPT},
        {"role": "user", "content": digest},
    ]
    t0 = time.monotonic()
    reply_text = str(
        client.complete(
            messages,
            trace_id=f"trace_inspector_api_{case_id}",
            timeout_seconds=timeout_seconds,
        )
    )
    elapsed_ms = int((time.monotonic() - t0) * 1000)
    model_label = f"{info['provider']}:{info['model']}"
    return save_analysis_entry(
        case_id,
        "configured_llm",
        markdown=reply_text,
        model_label=model_label,
        mode=f"configured_api ({info['source']})",
        elapsed_ms=elapsed_ms,
        analysis_dir=analysis_dir,
    )


def run_deepseek_analysis(
    case_id: str,
    parsed_trace: dict[str, Any],
    *,
    analysis_dir: Path | None = None,
    env_file: Path | None = None,
    timeout_seconds: float = 120.0,
) -> dict[str, Any]:
    """向后兼容的别名入口，统一委托给 `run_configured_llm_analysis`。"""
    return run_configured_llm_analysis(
        case_id,
        parsed_trace,
        analysis_dir=analysis_dir,
        env_file=env_file,
        timeout_seconds=timeout_seconds,
    )


def run_cli_analysis(
    provider: str,
    case_id: str,
    parsed_trace: dict[str, Any],
    *,
    analysis_dir: Path | None = None,
    timeout_seconds: float = 180.0,
) -> dict[str, Any]:
    """通过本地 `agy`、`codex` 或开发者自定义 CLI（`MAHJONG_TRACE_ANALYZER_CLI_CMD`）以只读文本模式执行独立分析。

    安全限制：
    - 仅以非交互式单轮问答模式运行，不开启自动写文件权限。
    - 若对应 CLI 未安装或执行超时，抛出可读中文提示引导用户使用“复制诊断包/粘贴导入”。
    """
    normalized = _normalize_provider(provider)
    bundle = build_external_prompt_bundle(parsed_trace)
    t0 = time.monotonic()

    if normalized == "antigravity":
        binary = os.getenv("ANTIGRAVITY_BIN") or shutil.which("agy")
        if not binary:
            raise RuntimeError("本机未检测到 `agy` 命令；你可以点击「复制诊断包」发给 Antigravity，再粘贴保存对比。")
        cmd = [binary, "--disable-slash-commands", "--output-format", "text", "--print", bundle]
        completed = subprocess.run(
            cmd,
            cwd=ROOT,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
        output = (completed.stdout or "").strip()
        if completed.returncode != 0 or not output:
            err = (completed.stderr or "").strip() or f"退出码 {completed.returncode}"
            raise RuntimeError(f"Antigravity CLI 执行失败：{_truncate_text(err, 220)}")
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        return save_analysis_entry(
            case_id,
            "antigravity",
            markdown=output,
            model_label="Antigravity (agy CLI)",
            mode="local_cli",
            elapsed_ms=elapsed_ms,
            analysis_dir=analysis_dir,
        )

    if normalized == "codex":
        binary = os.getenv("CODEX_BIN") or shutil.which("codex")
        if not binary:
            raise RuntimeError("本机 PATH 中未检测到 `codex` CLI；你可以点击「复制诊断包」发给 Codex，再把分析结果粘贴保存。")
        cmd = [binary, "exec", "--sandbox", "read-only", bundle]
        completed = subprocess.run(
            cmd,
            cwd=ROOT,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
        output = (completed.stdout or "").strip()
        if completed.returncode != 0 or not output:
            err = (completed.stderr or "").strip() or f"退出码 {completed.returncode}"
            raise RuntimeError(f"Codex CLI 执行失败：{_truncate_text(err, 220)}")
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        return save_analysis_entry(
            case_id,
            "codex",
            markdown=output,
            model_label="Codex (codex CLI)",
            mode="local_cli",
            elapsed_ms=elapsed_ms,
            analysis_dir=analysis_dir,
        )

    if normalized == "external":
        import shlex

        raw_cmd = os.getenv("MAHJONG_TRACE_ANALYZER_CLI_CMD", "").strip()
        if not raw_cmd:
            raise RuntimeError(
                "未配置自定义分析命令 `MAHJONG_TRACE_ANALYZER_CLI_CMD`；你可以点击「复制诊断包」发给任意 AI，再把分析结果粘贴到下方保存。"
            )
        cmd = shlex.split(raw_cmd)
        completed = subprocess.run(
            cmd,
            cwd=ROOT,
            input=bundle,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
        output = (completed.stdout or "").strip()
        if completed.returncode != 0 or not output:
            err = (completed.stderr or "").strip() or f"退出码 {completed.returncode}"
            raise RuntimeError(f"自定义 CLI 分析执行失败：{_truncate_text(err, 220)}")
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        return save_analysis_entry(
            case_id,
            "external",
            markdown=output,
            model_label=f"自定义 CLI ({cmd[0]})",
            mode="custom_cli",
            elapsed_ms=elapsed_ms,
            analysis_dir=analysis_dir,
        )

    raise ValueError(f"不支持的 CLI 分析来源：{provider}")


def load_case_detail(
    case_id: str,
    *,
    runtime_root: Path | None = None,
    analysis_dir: Path | None = None,
) -> dict[str, Any] | None:
    """根据 case_id 加载完整的可读四栏 trace、诊断摘要与已保存的各路 AI 分析。"""
    all_cases = scan_cases(runtime_root=runtime_root, analysis_dir=analysis_dir, only_failed=False, limit=400)
    meta = next((c for c in all_cases if c["id"] == case_id), None)
    if meta is None:
        return None
    trace_rel = meta.get("trace_path") or ""
    trace_path = (ROOT / trace_rel) if trace_rel else None
    _, events = load_trace_events(trace_path, meta.get("trace_id") or None) if trace_path else ("", [])
    parsed = build_human_readable_trace(events, case_meta=meta)
    return {
        "case": meta,
        "trace": parsed,
        "analyses": load_saved_analyses(case_id, analysis_dir=analysis_dir),
        "external_prompt_bundle": build_external_prompt_bundle(parsed),
    }


def load_adhoc_trace_detail(
    raw_path: str,
    *,
    trace_id: str | None = None,
    analysis_dir: Path | None = None,
) -> dict[str, Any]:
    """直接按路径加载任意本地 trace 文件，供排查未写入 report.json 的单次手测。"""
    candidate = Path(raw_path).expanduser()
    if not candidate.is_absolute():
        candidate = (ROOT / candidate).resolve()
    else:
        candidate = candidate.resolve()
    # 安全边界：仅允许读取当前仓库目录下的 trace 文件，避免任意路径读取
    if ROOT not in candidate.parents and candidate != ROOT:
        raise PermissionError("仅允许加载当前仓库目录内的 trace 文件。")
    if not candidate.is_file():
        raise FileNotFoundError(f"未找到 trace 文件：{raw_path}")
    resolved_id, events = load_trace_events(candidate, trace_id)
    rel = _rel_to_root(candidate)
    uid = _case_uid("adhoc", candidate.stem, rel, resolved_id)
    meta = {
        "id": uid,
        "scenario_id": candidate.stem,
        "status": "adhoc",
        "is_failed": False,
        "group": str(candidate.parent.relative_to(ROOT)),
        "report_path": "",
        "trace_path": rel,
        "has_trace": True,
        "trace_id": resolved_id,
        "failed_checks": [],
        "failed_check_names": [],
    }
    parsed = build_human_readable_trace(events, case_meta=meta)
    return {
        "case": meta,
        "trace": parsed,
        "analyses": load_saved_analyses(uid, analysis_dir=analysis_dir),
        "external_prompt_bundle": build_external_prompt_bundle(parsed),
    }


def render_dashboard_html(
    embedded_bootstrap: dict[str, Any] | None = None,
    *,
    api_prefix: str = "/api",
    back_url: str = "",
) -> str:
    """读取前端工作台 HTML；支持配置挂载路径、返回链接以及离线快照数据注入。"""
    page = STATIC_HTML_PATH.read_text(encoding="utf-8")
    scripts: list[str] = []
    config_json = json.dumps(
        {"api_prefix": api_prefix.rstrip("/"), "back_url": back_url},
        ensure_ascii=False,
    ).replace("</", "<\\/")
    scripts.append(f"<script>window.__TRACE_INSPECTOR_CONFIG__ = {config_json};</script>")
    if embedded_bootstrap is not None:
        payload_json = json.dumps(embedded_bootstrap, ensure_ascii=False).replace("</", "<\\/")
        scripts.append(f"<script>window.__TRACE_INSPECTOR_BOOTSTRAP__ = {payload_json};</script>")
    return page.replace("<!-- __BOOTSTRAP_DATA__ -->", "\n  ".join(scripts))
