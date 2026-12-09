"""验证离线单页 HTML 审阅报告器对正常、异常及中断运行目录的渲染与红线归类。"""

from __future__ import annotations

from datetime import date
import json

from scripts.render_venue_run_html import collect_run_summary, render_run_to_html_file
from scripts.run_venue_simulation import run_simulation


def test_render_html_from_mock_rolling_run_is_self_contained(tmp_path) -> None:
    """标准运行目录导出独立 HTML，包含总览、5 类红线、对话回放且无外部 CDN 依赖。"""
    run_dir = tmp_path / "rolling-ok"
    report = run_simulation(
        run_dir,
        mode="mock",
        seed=42,
        scenario_date=date(2026, 11, 25),
        background_events=0,
        scenario_name="rolling-roles",
        active_users=6,
        workers=2,
        dialogue_turns=50,
        judge_users=2,
        rolling_board=True,
        rolling_history=True,
        returning_customer_ratio=0.75,
        group_attention_limit=4,
    )
    assert report["status"] == "passed"

    html_path = render_run_to_html_file(run_dir)
    assert html_path.is_file()
    content = html_path.read_text(encoding="utf-8")
    assert "5 类红线标红面板" in content
    assert "SQLite 重开持久化牌局终态" in content
    assert "原始对话气泡回放" in content
    assert "http://cdn" not in content and "https://cdn" not in content
    assert "核心老客" in content

    summary = collect_run_summary(run_dir)
    assert summary["metrics"]["total_redlines"] == 0
    assert summary["metrics"]["total_messages"] > 0


def test_render_html_highlights_redlines_and_handles_missing_report(tmp_path) -> None:
    """失败断言与独立评审 fail 能按 5 类红线标红；缺少 report.json 时仍可降级导出。"""
    run_dir = tmp_path / "with-redlines"
    run_simulation(
        run_dir,
        mode="mock",
        seed=42,
        scenario_date=date(2026, 11, 25),
        background_events=0,
        scenario_name="rolling-roles",
        active_users=4,
        workers=2,
        dialogue_turns=4,
        judge_users=1,
    )
    report_path = run_dir / "report.json"
    doc = json.loads(report_path.read_text(encoding="utf-8"))
    doc["status"] = "failed"
    doc["checks"]["private_receipts_wake_only_their_recipient"] = False
    doc["checks"]["no_verified_public_seat_count_contradictions"] = False
    doc["semantic_samples"] = [{
        "case_id": "venue-sender-0001",
        "status": "valid",
        "verdict": "fail",
        "trace_id": "trace_redline_demo",
        "findings": [{"check_id": "fake_withdrawal", "summary": "对未报名客户声称已退席"}],
    }]
    report_path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")

    summary = collect_run_summary(run_dir)
    assert len(summary["redlines"]["cross_talk"]) == 1
    assert len(summary["redlines"]["ungrounded_claim"]) == 2
    assert summary["metrics"]["total_redlines"] == 3

    html_path = render_run_to_html_file(run_dir)
    content = html_path.read_text(encoding="utf-8")
    assert "trace_redline_demo" in content
    assert "对未报名客户声称已退席" in content

    # 删除 report.json 验证中途停止目录也能降级生成审阅报告
    report_path.unlink()
    degraded = render_run_to_html_file(run_dir, output_path=tmp_path / "degraded.html")
    assert degraded.is_file()
    assert "in_progress_or_stopped" in degraded.read_text(encoding="utf-8")
