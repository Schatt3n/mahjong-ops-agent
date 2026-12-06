"""测试 Trace 人工排查工作台的解析、失败案例索引、多 AI 缓存与安全边界。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import trace_inspector  # noqa: E402
import run_trace_inspector  # noqa: E402


def _sample_events() -> list[dict]:
    """构造覆盖两轮推理、工具报错与审查打回的最小完整 trace 事件流。"""
    return [
        {
            "trace_id": "t_demo",
            "time": "2026-12-01 14:00:00",
            "level": "INFO",
            "step": "user_input",
            "content": {"message": {"sender_name": "常客", "text": "不行啊", "sent_at": "2026-12-01T14:00:00+08:00"}},
        },
        {
            "trace_id": "t_demo",
            "time": "2026-12-01 14:00:01",
            "level": "INFO",
            "step": "context_built",
            "content": {
                "current_message": {"sender_name": "常客", "text": "不行啊"},
                "recent_conversation": [{"role": "assistant", "text": "5小时也不行吗"}],
                "sender_active_game_memberships": [{"game_id": "game_1", "duration_hours": 5}],
                "available_tools": [{"name": "search_current_games"}, {"name": "leave_game"}],
            },
        },
        {
            "trace_id": "t_demo",
            "time": "2026-12-01 14:00:01",
            "level": "INFO",
            "step": "llm_prompt",
            "content": {
                "step_index": 1,
                "messages": [
                    {"role": "system", "content": "S" * 5000},
                    {"role": "user", "content": "用户上下文"},
                ],
            },
        },
        {
            "trace_id": "t_demo",
            "time": "2026-12-01 14:00:02",
            "level": "INFO",
            "step": "llm_response",
            "content": {
                "step_index": 1,
                "elapsed_ms": 1234,
                "content": "{\"goal\": \"确认时长\"}",
                "completion_diagnostics": {
                    "attempts": [{"usage": {"prompt_tokens": 1200, "completion_tokens": 200}, "reasoning_fields": {"reasoning_content": {"length": 456}}}]
                },
            },
        },
        {
            "trace_id": "t_demo",
            "time": "2026-12-01 14:00:02",
            "level": "INFO",
            "step": "action_proposed",
            "content": {
                "goal": "确认常客可接受时长",
                "objective_status": "waiting_user",
                "reasoning_summary": "用户拒绝5小时，不能擅自退局，需先问可接受时长。",
                "reply_to_user": "行，我帮你退了再留意。",
                "tool_calls": [{"name": "search_current_games", "call_id": "c1", "arguments": {"game_type": "red_center"}}],
                "objective_state": {"current_phase": "wait_user", "active_game_id": "game_1"},
            },
        },
        {
            "trace_id": "t_demo",
            "time": "2026-12-01 14:00:02",
            "level": "WARN",
            "step": "tool_result",
            "content": {
                "name": "search_current_games",
                "call_id": "c1",
                "called": True,
                "allowed": False,
                "error": "参数 schema 校验失败：非法 game_type",
                "result": None,
            },
        },
        {
            "trace_id": "t_demo",
            "time": "2026-12-01 14:00:03",
            "level": "INFO",
            "step": "customer_visible_content_review_prompt",
            "content": {
                "messages": [{"role": "user", "content": "待审查回复：行，我帮你退了再留意。"}],
            },
        },
        {
            "trace_id": "t_demo",
            "time": "2026-12-01 14:00:04",
            "level": "INFO",
            "step": "customer_visible_content_review_result",
            "content": {
                "approved": False,
                "raw_approved": False,
                "needs_human": False,
                "review_scope": "reply_to_user",
                "reasoning_summary": "包含未执行的退局声明和无机制支撑的持续留意承诺。",
                "violations": ["unexecuted_action_claim", "unsupported_followup_promise"],
                "item_reviews": [
                    {
                        "item_id": "reply_to_user",
                        "approved": False,
                        "suggested_safe_text": "行，你最多能打几小时？这桌要不要帮你退？",
                        "reasoning_summary": "改为征询意愿",
                        "violations": ["unexecuted_action_claim"],
                    }
                ],
            },
        },
        {
            "trace_id": "t_demo",
            "time": "2026-12-01 14:00:05",
            "level": "INFO",
            "step": "final_output",
            "content": {"reply": "行，你最多能打几小时？这桌要不要帮你退？", "objective_status": "waiting_user"},
        },
    ]


def test_build_human_readable_trace_extracts_four_quadrants() -> None:
    """验证原始事件被正确聚合成四栏轮次视图，且高亮工具错误与审查打回。"""
    parsed = trace_inspector.build_human_readable_trace(
        _sample_events(),
        case_meta={"scenario_id": "demo_case", "status": "failed", "failed_checks": [{"name": "chk1", "reason": "未调用工具"}]},
    )
    ov = parsed["overview"]
    assert ov["user_input"] == "不行啊"
    assert ov["step_count"] == 1
    assert ov["review_rejection_count"] == 1
    assert ov["contract_alert_count"] == 1

    step1 = parsed["steps"][0]
    assert step1["context_view"]["prompt_stats"]["system_chars"] == 5000
    assert "search_current_games" in step1["context_view"]["available_tool_names"]
    assert step1["decision_view"]["paired_tools"][0]["name"] == "search_current_games"
    assert step1["decision_view"]["paired_tools"][0]["result"]["allowed"] is False
    assert len(step1["decision_view"]["contract_alerts"]) == 1
    assert "拒绝5小时" in step1["reasoning_view"]["reasoning_summary"]
    assert step1["reasoning_view"]["llm_meta"]["reasoning_chars"] == 456
    assert step1["review_view"]["has_rejection"] is True
    assert step1["review_view"]["reviews"][0]["review_prompt"] is not None

    digest = trace_inspector.build_diagnostic_digest(parsed)
    assert "demo_case" in digest
    assert "unexecuted_action_claim" in digest
    assert "S" * 500 not in digest


def test_scan_cases_and_export_snapshot(tmp_path: Path) -> None:
    """验证失败案例优先排序、多 AI 分析缓存读写以及离线 HTML 快照导出。"""
    run_dir = tmp_path / "exp_a"
    traces_dir = run_dir / "traces"
    traces_dir.mkdir(parents=True)
    trace_file = traces_dir / "demo.trace.json"
    trace_file.write_text(json.dumps({"trace_id": "t_demo", "events": _sample_events()}, ensure_ascii=False), encoding="utf-8")

    report_file = run_dir / "report.json"
    report_file.write_text(
        json.dumps(
            {
                "reports": [
                    {
                        "scenario_id": "passed_case",
                        "status": "passed",
                        "input": {"text": "你好"},
                        "final_reply": "你好",
                        "checks": [],
                    },
                    {
                        "scenario_id": "failed_case_with_trace",
                        "status": "failed",
                        "trace_id": "t_demo",
                        "raw_trace_path": str(trace_file),
                        "input": {"sender_name": "常客", "text": "不行啊"},
                        "final_reply": "行，你最多能打几小时？",
                        "checks": [{"name": "semantic_ok", "passed": False, "actual": {"verdict": "fail", "summary": "漏掉原桌信息"}}],
                    },
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    ana_dir = tmp_path / "analyses"
    cases = trace_inspector.scan_cases(runtime_root=tmp_path, analysis_dir=ana_dir, only_failed=False)
    assert len(cases) == 2
    assert cases[0]["scenario_id"] == "failed_case_with_trace"
    assert cases[0]["is_failed"] is True
    assert cases[0]["has_trace"] is True

    failed_only = trace_inspector.scan_cases(runtime_root=tmp_path, analysis_dir=ana_dir, only_failed=True)
    assert len(failed_only) == 1

    saved = trace_inspector.save_analysis_entry(
        cases[0]["id"],
        "codex",
        markdown="### 1. 一句话根因归类\nPrompt 原则冲突",
        model_label="Codex",
        mode="manual_import",
        analysis_dir=ana_dir,
    )
    assert saved["provider"] == "codex"
    assert trace_inspector.list_saved_analysis_providers(cases[0]["id"], analysis_dir=ana_dir) == ["codex"]

    out_html = tmp_path / "snapshot.html"
    run_trace_inspector.export_static_snapshot(out_html, runtime_root=tmp_path, analysis_dir=ana_dir)
    html_text = out_html.read_text(encoding="utf-8")
    assert "failed_case_with_trace" in html_text
    assert "window.__TRACE_INSPECTOR_BOOTSTRAP__" in html_text


def test_adhoc_loader_rejects_outside_repo_path() -> None:
    """确保自定义加载接口严格拒绝仓库目录外的任意路径读取。"""
    with pytest.raises(PermissionError):
        trace_inspector.load_adhoc_trace_detail("/etc/hosts")


def test_configured_analyzer_prefers_dedicated_env_and_falls_back_to_main_llm(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """验证分析模型优先使用开发者专属 MAHJONG_TRACE_ANALYZER_*，未配时回退 MAHJONG_LLM_*。"""
    empty_env = tmp_path / ".env.empty"
    empty_env.write_text("", encoding="utf-8")
    for k in (
        "MAHJONG_TRACE_ANALYZER_API_KEY",
        "MAHJONG_TRACE_ANALYZER_MODEL",
        "MAHJONG_TRACE_ANALYZER_PROVIDER",
        "MAHJONG_TRACE_ANALYZER_BASE_URL",
        "MAHJONG_LLM_API_KEY",
        "MAHJONG_LLM_MODEL",
        "MAHJONG_LLM_PROVIDER",
        "MAHJONG_LLM_BASE_URL",
    ):
        monkeypatch.delenv(k, raising=False)

    # 1. 仅配置主模型时自动回退到 MAHJONG_LLM_*
    monkeypatch.setenv("MAHJONG_LLM_PROVIDER", "openai")
    monkeypatch.setenv("MAHJONG_LLM_MODEL", "gpt-4.1-mini")
    monkeypatch.setenv("MAHJONG_LLM_API_KEY", "test-main-key")
    client, info = trace_inspector.build_configured_analyzer_client(env_file=empty_env)
    assert client is not None
    assert info["source"] == "MAHJONG_LLM_*"
    assert info["model"] == "gpt-4.1-mini"
    assert client.config.response_format == ""

    # 2. 开发者单独配置 MAHJONG_TRACE_ANALYZER_* 时优先生效
    monkeypatch.setenv("MAHJONG_TRACE_ANALYZER_PROVIDER", "custom")
    monkeypatch.setenv("MAHJONG_TRACE_ANALYZER_MODEL", "claude-sonnet-proxy")
    monkeypatch.setenv("MAHJONG_TRACE_ANALYZER_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("MAHJONG_TRACE_ANALYZER_API_KEY", "test-analyzer-key")
    client2, info2 = trace_inspector.build_configured_analyzer_client(env_file=empty_env)
    assert client2 is not None
    assert info2["source"] == "MAHJONG_TRACE_ANALYZER_*"
    assert info2["model"] == "claude-sonnet-proxy"
    assert client2.config.base_url == "https://example.invalid/v1"


def test_legacy_deepseek_alias_and_custom_cli_analyzer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """验证旧版 deepseek 缓存键平滑映射到 configured_llm，且自定义 CLI 通过 stdin/stdout 运行。"""
    ana_dir = tmp_path / "analyses"
    trace_inspector.save_analysis_entry(
        "case_alias",
        "deepseek",
        markdown="### 1. 根因\n测试别名兼容",
        model_label="legacy:ds",
        mode="legacy",
        analysis_dir=ana_dir,
    )
    loaded = trace_inspector.load_saved_analyses("case_alias", analysis_dir=ana_dir)
    assert "configured_llm" in loaded
    assert loaded["configured_llm"]["provider"] == "configured_llm"

    monkeypatch.setenv(
        "MAHJONG_TRACE_ANALYZER_CLI_CMD",
        f"{sys.executable} -c \"import sys; data = sys.stdin.read(); print('### 1. 一句话根因归类\\nCLI收到 ' + str(len(data)) + ' 字')\"",
    )
    parsed = trace_inspector.build_human_readable_trace(_sample_events(), case_meta={"scenario_id": "cli_test"})
    entry = trace_inspector.run_cli_analysis("external", "case_cli", parsed, analysis_dir=ana_dir)
    assert entry["provider"] == "external"
    assert "CLI收到" in entry["markdown"]

