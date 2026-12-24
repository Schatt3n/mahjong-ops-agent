"""零依赖每日实盘可观测指标汇总模块（DailyMetrics）。

设计意图：
- 无需部署外部观测栈（如 Docker / Langfuse），直接流式扫描本机 ``agent_runtime_trace.log``（含轮转备份）
  与 ``runtime_data/owner-voice/`` 旁路日志，按天聚合核心运营与工程健康指标；
- 供 CLI 战报（``scripts/daily_metrics_report.py``）与控制台只读 API（``GET /api/metrics/daily``）共用，
  帮助老板直观对比每一天的入站量、外发率、审稿通过率、门控报错、LLM 延迟（P50/P95）与旁路沉淀效果。
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

_DATE_PREFIX_RE = re.compile(r"(\d{4}-\d{2}-\d{2})")


def _percentile(values: list[float], pct: float) -> float | None:
    """计算非空数值列表的线性分位数（毫秒保留 1 位小数），空列表返回 None。"""
    if not values:
        return None
    ordered = sorted(values)
    idx = (len(ordered) - 1) * max(0.0, min(1.0, pct / 100.0))
    lo = int(idx)
    hi = min(len(ordered) - 1, lo + 1)
    frac = idx - lo
    val = ordered[lo] * (1.0 - frac) + ordered[hi] * frac
    return round(val, 1)


def _new_day_bucket(day: str) -> dict[str, Any]:
    """初始化单日指标累加桶。"""
    return {
        "date": day,
        "raw_messages_received": 0,
        "ingress_started": 0,
        "owner_self_observed": 0,
        "group_reply_skipped": 0,
        "group_skip_reasons": Counter(),
        "input_gate_decisions": 0,
        "input_gate_errors": 0,
        "review_total": 0,
        "review_approved": 0,
        "review_rejected": 0,
        "review_needs_human": 0,
        "delivery_accepted": 0,
        "delivery_owner_replied": 0,
        "delivery_other": 0,
        "manual_sends": 0,
        "llm_attempts": 0,
        "llm_http_errors": 0,
        "llm_latencies_ms": [],
        "sidecar_samples_added": 0,
        "sidecar_lessons_logged": 0,
        "group_reflections": 0,
        "group_exposed_as_ai": 0,
    }


def _collect_trace_files(trace_path: Path, *, include_rotated: bool = True) -> list[Path]:
    """按从旧到新顺序收集主 trace 日志与轮转备份（如 ``.log.3``, ``.log.2``, ``.log.1``, ``.log``）。"""
    files: list[Path] = []
    if include_rotated:
        for idx in (5, 4, 3, 2, 1):
            candidate = Path(f"{trace_path}.{idx}")
            if candidate.is_file():
                files.append(candidate)
    if trace_path.is_file():
        files.append(trace_path)
    return files


def _ingest_trace_line(line: str, buckets: dict[str, dict[str, Any]]) -> None:
    """解析单行 trace 日志并累加至对应日期桶；非 JSON 或缺日期行安全跳过。"""
    brace_idx = line.find("{")
    if brace_idx < 0:
        return
    match = _DATE_PREFIX_RE.search(line[:brace_idx])
    if not match:
        return
    day = match.group(1)
    try:
        payload = json.loads(line[brace_idx:])
    except ValueError:
        return
    if not isinstance(payload, dict):
        return

    bucket = buckets.get(day)
    if bucket is None:
        bucket = _new_day_bucket(day)
        buckets[day] = bucket

    step = str(payload.get("step") or "").strip()
    if step == "agent-wechat_raw_message_received":
        bucket["raw_messages_received"] += 1
    elif step == "agent_wechat_ingress_processing_started":
        bucket["ingress_started"] += 1
    elif step == "agent_wechat_self_message_observed":
        bucket["owner_self_observed"] += 1
    elif step == "agent_wechat_group_reply_skipped":
        bucket["group_reply_skipped"] += 1
        reason = str(payload.get("reason") or "unknown").strip() or "unknown"
        bucket["group_skip_reasons"][reason] += 1
    elif step == "wechaty_input_gate_decision":
        bucket["input_gate_decisions"] += 1
    elif step == "wechaty_input_gate_error":
        bucket["input_gate_errors"] += 1
    elif step == "customer_visible_content_review_result":
        bucket["review_total"] += 1
        if payload.get("approved") is True:
            bucket["review_approved"] += 1
        else:
            bucket["review_rejected"] += 1
        if payload.get("needs_human") is True:
            bucket["review_needs_human"] += 1
    elif step == "agent_wechat_ingress_reply_completed":
        state = str(payload.get("delivery_state") or "").strip()
        if state in {"accepted", "already_delivered"}:
            bucket["delivery_accepted"] += 1
        elif state == "owner_already_replied":
            bucket["delivery_owner_replied"] += 1
        else:
            bucket["delivery_other"] += 1
    elif step == "delayed_reply_delivered":
        bucket["delivery_accepted"] += 1
    elif step == "manual_wechat_send_result" and payload.get("sent") is True:
        bucket["manual_sends"] += 1
    elif step == "llm_http_attempt_started":
        bucket["llm_attempts"] += 1

    # 采集所有带有 completion_diagnostics 的 LLM 延迟与 HTTP 状态。
    diag = payload.get("completion_diagnostics")
    if isinstance(diag, dict):
        attempts = diag.get("attempts")
        if isinstance(attempts, list):
            for att in attempts:
                if not isinstance(att, dict):
                    continue
                elapsed = att.get("http_elapsed_ms")
                if isinstance(elapsed, (int, float)) and elapsed >= 0:
                    bucket["llm_latencies_ms"].append(float(elapsed))
                status = att.get("http_status")
                if isinstance(status, int) and status >= 400:
                    bucket["llm_http_errors"] += 1


def _ingest_owner_voice_sidecar(owner_voice_dir: Path | None, buckets: dict[str, dict[str, Any]]) -> None:
    """补充聚合旁路自动反馈日志与群聊自进化反思记录。"""
    if owner_voice_dir is None or not owner_voice_dir.is_dir():
        return

    journal = owner_voice_dir / "auto-feedback-journal.jsonl"
    if journal.is_file():
        with journal.open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(rec, dict):
                    continue
                day = str(rec.get("timestamp") or "")[:10]
                if len(day) != 10:
                    continue
                bucket = buckets.setdefault(day, _new_day_bucket(day))
                bucket["sidecar_samples_added"] += int(rec.get("samples_added") or 0)
                lessons = rec.get("lessons")
                if isinstance(lessons, list):
                    bucket["sidecar_lessons_logged"] += len(lessons)

    group_lessons = owner_voice_dir / "group-evolution-lessons.jsonl"
    if group_lessons.is_file():
        with group_lessons.open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(rec, dict):
                    continue
                day = str(rec.get("recorded_at") or "")[:10]
                if len(day) != 10:
                    continue
                bucket = buckets.setdefault(day, _new_day_bucket(day))
                bucket["group_reflections"] += 1
                if rec.get("exposed_as_ai") is True:
                    bucket["group_exposed_as_ai"] += 1


def _finalize_day_bucket(raw: dict[str, Any]) -> dict[str, Any]:
    """将单日累加桶转换为可 JSON 序列化的指标字典。"""
    review_total = raw["review_total"]
    review_pass_rate = round(raw["review_approved"] / review_total * 100.0, 1) if review_total > 0 else None
    gate_total = raw["input_gate_decisions"] + raw["input_gate_errors"]
    gate_error_rate = round(raw["input_gate_errors"] / gate_total * 100.0, 1) if gate_total > 0 else None
    latencies = raw["llm_latencies_ms"]
    return {
        "date": raw["date"],
        "raw_messages_received": raw["raw_messages_received"],
        "ingress_started": raw["ingress_started"],
        "owner_self_observed": raw["owner_self_observed"],
        "group_reply_skipped": raw["group_reply_skipped"],
        "top_group_skip_reasons": raw["group_skip_reasons"].most_common(5),
        "input_gate_decisions": raw["input_gate_decisions"],
        "input_gate_errors": raw["input_gate_errors"],
        "input_gate_error_rate_pct": gate_error_rate,
        "review_total": review_total,
        "review_approved": raw["review_approved"],
        "review_rejected": raw["review_rejected"],
        "review_pass_rate_pct": review_pass_rate,
        "review_needs_human": raw["review_needs_human"],
        "delivery_accepted": raw["delivery_accepted"],
        "delivery_owner_replied": raw["delivery_owner_replied"],
        "delivery_other": raw["delivery_other"],
        "manual_sends": raw["manual_sends"],
        "llm_attempts": raw["llm_attempts"],
        "llm_http_errors": raw["llm_http_errors"],
        "llm_latency_samples": len(latencies),
        "llm_p50_ms": _percentile(latencies, 50.0),
        "llm_p95_ms": _percentile(latencies, 95.0),
        "sidecar_samples_added": raw["sidecar_samples_added"],
        "sidecar_lessons_logged": raw["sidecar_lessons_logged"],
        "group_reflections": raw["group_reflections"],
        "group_exposed_as_ai": raw["group_exposed_as_ai"],
    }


def compute_daily_metrics(
    trace_path: Path,
    *,
    owner_voice_dir: Path | None = None,
    days: int = 7,
    include_rotated: bool = True,
) -> dict[str, Any]:
    """流式汇总最近 ``days`` 天的实盘运行与旁路指标，返回结构化报表字典。"""
    days_cap = max(1, min(90, int(days)))
    buckets: dict[str, dict[str, Any]] = {}
    scanned_files = _collect_trace_files(trace_path, include_rotated=include_rotated)
    for path in scanned_files:
        with path.open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                _ingest_trace_line(line, buckets)
    _ingest_owner_voice_sidecar(owner_voice_dir, buckets)

    ordered_days = sorted(buckets.keys())[-days_cap:]
    daily_rows = [_finalize_day_bucket(buckets[d]) for d in ordered_days]
    skip_totals: Counter[str] = Counter()
    all_latencies: list[float] = []
    for d in ordered_days:
        skip_totals.update(buckets[d]["group_skip_reasons"])
        all_latencies.extend(buckets[d]["llm_latencies_ms"])

    totals = {
        "raw_messages_received": sum(r["raw_messages_received"] for r in daily_rows),
        "delivery_accepted": sum(r["delivery_accepted"] for r in daily_rows),
        "manual_sends": sum(r["manual_sends"] for r in daily_rows),
        "review_total": sum(r["review_total"] for r in daily_rows),
        "review_approved": sum(r["review_approved"] for r in daily_rows),
        "review_needs_human": sum(r["review_needs_human"] for r in daily_rows),
        "llm_attempts": sum(r["llm_attempts"] for r in daily_rows),
        "llm_http_errors": sum(r["llm_http_errors"] for r in daily_rows),
        "llm_p50_ms": _percentile(all_latencies, 50.0),
        "llm_p95_ms": _percentile(all_latencies, 95.0),
        "top_group_skip_reasons": skip_totals.most_common(8),
    }
    return {
        "ok": True,
        "days_requested": days_cap,
        "days_returned": len(daily_rows),
        "scanned_trace_files": [p.name for p in scanned_files],
        "daily": daily_rows,
        "totals": totals,
    }


def format_daily_metrics_markdown(report: dict[str, Any]) -> str:
    """将 ``compute_daily_metrics`` 的结果格式化为适合终端或文档展示的 Markdown 战报。"""
    rows = report.get("daily") or []
    if not rows:
        return "暂无可统计的实盘日志记录。"
    lines = [
        f"### 最近 {len(rows)} 天实盘运行指标汇总",
        "",
        "| 日期 | 入站消息 | 自动送达 | 手动发送 | 审稿通过率 | 转人工 | 门控报错 | LLM调用 | P50/P95(ms) | 群反思(露馅) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        pass_rate = f"{r['review_pass_rate_pct']}%" if r["review_pass_rate_pct"] is not None else "-"
        p50 = f"{int(r['llm_p50_ms'])}" if r["llm_p50_ms"] is not None else "-"
        p95 = f"{int(r['llm_p95_ms'])}" if r["llm_p95_ms"] is not None else "-"
        lines.append(
            f"| {r['date']} | {r['raw_messages_received']} | {r['delivery_accepted']} | {r['manual_sends']} "
            f"| {pass_rate} ({r['review_approved']}/{r['review_total']}) | {r['review_needs_human']} "
            f"| {r['input_gate_errors']} | {r['llm_attempts']} | {p50}/{p95} "
            f"| {r['group_reflections']} ({r['group_exposed_as_ai']}) |"
        )
    totals = report.get("totals") or {}
    top_skips = totals.get("top_group_skip_reasons") or []
    if top_skips:
        skip_str = "、".join(f"`{k}`×{v}" for k, v in top_skips[:6])
        lines.append("")
        lines.append(f"- **群聊静默跳过 Top 原因**：{skip_str}")
    return "\n".join(lines)
