"""验证营业仿真一键验收编排入口的档位配置与离线全链路自动导出 HTML 能力。"""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.run_venue_acceptance_suite import PROFILES, run_acceptance_profile


def test_acceptance_suite_profiles_match_stage3_scale_targets() -> None:
    """预设档位严格对齐工作日 50 人、周末 200 人、50 轮上限与 75% 熟客分层约定。"""
    assert PROFILES["workday-50"]["active_users"] == 50
    assert PROFILES["workday-50"]["dialogue_turns"] == 50
    assert PROFILES["workday-50"]["returning_customer_ratio"] == 0.75
    assert PROFILES["workday-50"]["group_attention_limit"] == 18

    assert PROFILES["weekend-200"]["active_users"] == 200
    assert PROFILES["weekend-200"]["scenario_date"].weekday() >= 5
    assert PROFILES["weekend-200"]["dialogue_turns"] == 50
    assert PROFILES["weekend-200"]["returning_customer_ratio"] == 0.75
    assert PROFILES["weekend-200"]["group_attention_limit"] == 24


def test_acceptance_suite_offline_profile_runs_and_exports_html(tmp_path) -> None:
    """离线预设档位可端到端跑通并自动生成独立 HTML 审阅报告。"""
    run_dir = tmp_path / "offline-suite"
    result = run_acceptance_profile("offline", run_dir=run_dir, workers_override=2)
    assert result["status"] == "passed", result
    assert result["failed_checks"] == []
    assert result["html_path"] is not None
    html_file = Path(result["html_path"])
    assert html_file.is_file()
    assert "5 类红线标红面板" in html_file.read_text(encoding="utf-8")


def test_acceptance_suite_rejects_unknown_profile(tmp_path) -> None:
    """非法档位名应直接抛出明确错误。"""
    with pytest.raises(ValueError, match="未知验收档位"):
        run_acceptance_profile("nonexistent-tier", run_dir=tmp_path / "bad")
