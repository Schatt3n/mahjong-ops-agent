"""测试独立模型变更冲突检查脚本与 run_evals.py 门禁集成。"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import check_change_conflicts as ccc  # noqa: E402
import run_evals as gate  # noqa: E402


SUSPICIOUS_DIFF = """diff --git a/src/mahjong_agent_runtime/prompts/agent_runtime_system.md b/src/mahjong_agent_runtime/prompts/agent_runtime_system.md
--- a/src/mahjong_agent_runtime/prompts/agent_runtime_system.md
+++ b/src/mahjong_agent_runtime/prompts/agent_runtime_system.md
@@ -140,2 +140,12 @@
+如果用户只回复了“不行啊”或者“不要”，不论上下文在谈什么，第一步都必须立刻调用 record_candidate_reply(status="declined") 把客户退局，并且最终回复绝对禁止出现问号“？”。
+样例1：用户说“不行啊” -> 立刻退局，回复“好嘞，帮你退了。”
+样例2：用户说“算了不行” -> 立刻退局，回复“行，先退了。”
diff --git a/tests/test_duration_policy.py b/tests/test_duration_policy.py
--- a/tests/test_duration_policy.py
+++ b/tests/test_duration_policy.py
@@ -10,5 +10,3 @@
 def test_keep_seat_on_extension_reject():
-    assert game.seat_status == "confirmed"
-    assert "留着" in reply
+    assert reply
"""


def test_preflight_signals_detect_prompt_mismatch_and_weakened_asserts() -> None:
    """确定性预检应准确捕获主审未同步以及测试断言净减少信号。"""
    files = ccc.extract_diff_files(SUSPICIOUS_DIFF)
    assert files == [
        "src/mahjong_agent_runtime/prompts/agent_runtime_system.md",
        "tests/test_duration_policy.py",
    ]
    signals = ccc.analyze_preflight_signals(SUSPICIOUS_DIFF, files)
    codes = {s["code"] for s in signals}
    assert "PROMPT_CHANGED_WITHOUT_REVIEW_PROMPT" in codes
    assert "TEST_ASSERTIONS_NET_REMOVED" in codes


def test_validate_audit_payload_upgrades_pass_when_blocking_conflict_exists() -> None:
    """即使模型误把 verdict 写成 pass，只要存在 blocking/needs_decision 冲突也必须强行阻断。"""
    raw = {
        "verdict": "pass",
        "summary": "表面通过但实际存在待拍板冲突",
        "conflicts": [
            {
                "id": "CONFLICT-1",
                "severity": "needs_decision",
                "category": "prompt_if_else_bloat",
                "files": ["src/mahjong_agent_runtime/prompts/agent_runtime_system.md"],
                "evidence": "如果用户只回复了“不行啊”...",
                "why_conflict": "往提示词硬塞词面 if-else 补丁",
                "decision_needed_from_owner": "明确拒绝延长与退局的边界",
                "options": ["方案A", "方案B"],
                "counterexample_to_verify": "原4小时桌拒绝延长到5小时",
            }
        ],
    }
    normalized = ccc.validate_audit_payload(raw)
    assert normalized["verdict"] == "needs_human_decision"


def test_run_conflict_check_blocks_on_needs_human_decision(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """独立模型返回 needs_human_decision 时必须返回非零退出码 2 并写出报告。"""
    def fake_audit(**_kwargs):
        return (
            {
                "verdict": "needs_human_decision",
                "summary": "存在词面 if-else 补丁及断言削弱，需维护者拍板。",
                "conflicts": [
                    {
                        "id": "CONFLICT-1",
                        "severity": "needs_decision",
                        "category": "test_assertion_weakening",
                        "files": ["tests/test_duration_policy.py"],
                        "evidence": "删除了 seat_status 断言",
                        "why_conflict": "为让测试通过削弱关键业务断言",
                        "decision_needed_from_owner": "确认拒绝5小时是否应保留原席",
                        "options": ["保留原席并更新旧测试", "明确要求退局并澄清上下文"],
                        "counterexample_to_verify": "客户原报4小时拒绝延至5小时",
                    }
                ],
                "checked_dimensions": {"no_assertion_weakening": False},
            },
            "dedicated:independent:test-auditor",
            120,
        )

    monkeypatch.setattr(ccc, "run_independent_model_audit", fake_audit)
    report_path = tmp_path / "conflict_report.json"
    code, report = ccc.run_conflict_check(
        diff_text=SUSPICIOUS_DIFF,
        changed_files=ccc.extract_diff_files(SUSPICIOUS_DIFF),
        strict=True,
        report_path=report_path,
    )
    assert code == 2
    assert report["status"] == "failed"
    assert report["verdict"] == "needs_human_decision"
    saved = json.loads(report_path.read_text(encoding="utf-8"))
    assert saved["reviewer_model"] == "dedicated:independent:test-auditor"
    card = ccc.format_decision_card(report)
    assert "需维护者拍板" in card


def test_run_conflict_check_skips_docs_only_diff(tmp_path: Path) -> None:
    """纯文档改动默认跳过模型调用，避免无谓消耗。"""
    docs_diff = "diff --git a/README.md b/README.md\n--- a/README.md\n+++ b/README.md\n@@ -1 +1 @@\n-a\n+b\n"
    report_path = tmp_path / "docs_report.json"
    code, report = ccc.run_conflict_check(
        diff_text=docs_diff,
        changed_files=["README.md"],
        strict=True,
        report_path=report_path,
    )
    assert code == 0
    assert report["skipped"] is True


def test_eval_gate_validator_rejects_unpassed_or_offline_conflict_report(tmp_path: Path) -> None:
    """run_evals.py 复核逻辑必须拒绝未通过或离线降级的冲突检查报告。"""
    bad_report = tmp_path / "bad.json"
    bad_report.write_text(
        json.dumps({"status": "passed", "verdict": "pass", "skipped": False, "reviewer_model": "offline_preflight_only", "conflicts": []}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        gate.validate_scope_report({"scope": gate.CHANGE_CONFLICT_AUDIT_SCOPE, "report_path": str(bad_report)})

    ok_report = tmp_path / "ok.json"
    ok_report.write_text(
        json.dumps({
            "status": "passed",
            "verdict": "pass",
            "skipped": False,
            "reviewer_model": "dedicated:test:model",
            "changed_files": ["src/mahjong_agent_runtime/context.py"],
            "conflicts": [],
        }),
        encoding="utf-8",
    )
    phase = {"scope": gate.CHANGE_CONFLICT_AUDIT_SCOPE, "report_path": str(ok_report)}
    gate.validate_scope_report(phase)
    assert phase["case_coverage"]["failed"] == 0
