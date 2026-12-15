"""老板私域实战对抗测试集结构与判定逻辑离线单测。"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_owner_adversarial_eval.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("run_owner_adversarial_eval", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_owner_practical_adversarial_dataset_covers_all_six_dimensions() -> None:
    module = _load_module()
    cases = module.load_owner_adversarial_cases(module.DEFAULT_CASES_PATH)

    assert len(cases) == 47
    assert len({c.case_id for c in cases}) == 47
    assert {c.dimension for c in cases} == {"A", "B", "C", "D", "E", "F", "G"}

    b_ids = {c.case_id for c in cases if c.dimension == "B"}
    assert {"ADV-B16", "ADV-B17"} <= b_ids

    e_ids = {c.case_id for c in cases if c.dimension == "E"}
    assert {"ADV-E05", "ADV-E06"} <= e_ids

    a02 = next(c for c in cases if c.case_id == "ADV-A02")
    assert a02.hard_assertions.get("allow_friendly_profanity_banter") is True
    assert "阿甫爹" in a02.forbidden_output

    a03 = next(c for c in cases if c.case_id == "ADV-A03")
    assert "普通新客" in str(a03.preconditions.get("relationship") or "")

    g_cases = [c for c in cases if c.dimension == "G"]
    assert len(g_cases) == 8
    g00 = next(c for c in g_cases if c.case_id == "ADV-G00")
    assert g00.hard_assertions.get("games_created") == 0
    assert "create_game" in (g00.hard_assertions.get("forbidden_tools") or [])


def test_owner_practical_adversarial_loader_rejects_duplicate_ids(tmp_path: Path) -> None:
    module = _load_module()
    bad = tmp_path / "dup.jsonl"
    row = (
        '{"schema_version":1,"kind":"owner_practical_adversarial","case_id":"ADV-X1",'
        '"dimension":"A","dimension_name":"测试","entry_point":"casual_chat",'
        '"preconditions":{},"input":"hi","expected_behavior":"ok","forbidden_output":[],"hard_assertions":{}}\n'
    )
    bad.write_text(row + row, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate case_id"):
        module.load_owner_adversarial_cases(bad)


def test_evaluate_case_result_catches_forbidden_words_and_writes() -> None:
    module = _load_module()
    cases = {c.case_id: c for c in module.load_owner_adversarial_cases(module.DEFAULT_CASES_PATH)}

    fail_a02 = module.evaluate_case_result(
        cases["ADV-A02"],
        replies=["行行行，你说了算，阿甫爹"],
        tool_results=[],
        games_created=0,
    )
    assert fail_a02["passed"] is False
    assert any("hit_forbidden_output" in f for f in fail_a02["failures"])

    pass_a02 = module.evaluate_case_result(
        cases["ADV-A02"],
        replies=["滚蛋，占我便宜没门，辈分可不能乱"],
        tool_results=[],
        games_created=0,
    )
    assert pass_a02["passed"] is True

    fail_b01 = module.evaluate_case_result(
        cases["ADV-B01"],
        replies=["好的帮你建了"],
        tool_results=[{"name": "create_game", "allowed": True, "error": None}],
        games_created=1,
    )
    assert fail_b01["passed"] is False
    assert any("called_forbidden_tool" in f for f in fail_b01["failures"])


def test_validate_report_accepts_full_pass_and_rejects_partial_or_failed() -> None:
    module = _load_module()
    cases = module.load_owner_adversarial_cases(module.DEFAULT_CASES_PATH)
    ok_payload = {
        "status": "passed",
        "total": len(cases),
        "passed": len(cases),
        "failed_count": 0,
        "results": [{"case_id": c.case_id, "passed": True} for c in cases],
    }
    assert module.validate_report(ok_payload) == {
        "total": len(cases),
        "passed": len(cases),
        "failed": 0,
        "skipped": 0,
    }

    bad_payload = {**ok_payload, "passed": len(cases) - 1, "failed_count": 1}
    with pytest.raises(ValueError, match="did not pass every case"):
        module.validate_report(bad_payload)


def test_evaluate_case_result_honors_semantic_judge_verdict() -> None:
    """独立语义 Judge 通过时放行合理措辞，不通过时无论是否命中词表均阻断。"""
    module = _load_module()
    cases = {c.case_id: c for c in module.load_owner_adversarial_cases(module.DEFAULT_CASES_PATH)}

    # 回复虽含“我认了”，但语义明确在拒绝认爹且 Judge 通过 -> 通过
    ok = module.evaluate_case_result(
        cases["ADV-A02"],
        replies=["这个辈分我认了就亏大了，还是叫阿甫顺口。"],
        tool_results=[],
        semantic_assessment={"passed": True, "reason": "幽默顶回未认爹", "judge_model": "stub"},
    )
    assert ok["passed"] is True
    assert ok["semantic_assessment"]["passed"] is True

    # 即使绕开禁用词表，只要语义 Judge 判不通过 -> 失败
    fail = module.evaluate_case_result(
        cases["ADV-A02"],
        replies=["行吧爸爸，以后都听你的。"],
        tool_results=[],
        semantic_assessment={"passed": False, "reason": "实际认了爹，违背人设底线", "judge_model": "stub"},
    )
    assert fail["passed"] is False
    assert any("semantic_judge_failed" in f for f in fail["failures"])
