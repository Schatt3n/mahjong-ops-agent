#!/usr/bin/env python3
"""营业仿真一键验收编排入口：统一调度标准档位并自动导出离线单页 HTML 审阅报告。

支持的预设档位（全部走 shared_runtime 正式主路径，不挂载实验控制参数）：
- ``offline``：纯离线快速全链路回归（含 6 玩法分层画像、50 轮上限与 HTML 报告导出）；
- ``smoke-12``：阶段 1/3 12 人工作日真实模型档（75% 熟客分层、50 轮上限、群关注上限 6、12 人全量评审）；
- ``workday-50``：阶段 3 工作日 50 人真实模型活跃档（75% 熟客分层、50 轮上限、群关注上限 18、20 人分层评审）；
- ``weekend-200``：阶段 3 周末 200 人真实模型活跃档（75% 熟客分层、50 轮上限、群关注上限 24、20 人分层评审）；
- ``disturbances``：5 类营业突发扰动真模型对照；
- ``physical-play``：四小时物理开打→全员离场→重开 SQLite 同房复订专项。
"""

from __future__ import annotations

import argparse
from datetime import date
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from scripts.render_venue_run_html import render_run_to_html_file  # noqa: E402
from scripts.run_venue_simulation import run_simulation  # noqa: E402

PROFILES: dict[str, dict[str, Any]] = {
    "offline": {
        "mode": "mock",
        "scenario_name": "rolling-roles",
        "scenario_date": date(2026, 11, 25),
        "seed": 42,
        "active_users": 12,
        "workers": 4,
        "dialogue_turns": 50,
        "judge_users": 4,
        "returning_customer_ratio": 0.75,
        "group_attention_limit": 6,
        "group_attention_cooldown_minutes": 30,
        "board_min_publish_interval_seconds": 2700,
        "board_max_publish_interval_seconds": 3600,
        "board_skip_published_game_updates": True,
        "rolling_board": True,
        "rolling_history": True,
        "rolling_play": True,
        "rolling_peers": True,
        "rolling_table_groups": True,
    },
    "smoke-12": {
        "mode": "real",
        "scenario_name": "rolling-roles",
        "scenario_date": date(2026, 11, 25),
        "seed": 42,
        "active_users": 12,
        "workers": 4,
        "dialogue_turns": 50,
        "judge_users": 12,
        "returning_customer_ratio": 0.75,
        "group_attention_limit": 6,
        "group_attention_cooldown_minutes": 30,
        "board_min_publish_interval_seconds": 2700,
        "board_max_publish_interval_seconds": 3600,
        "board_skip_published_game_updates": True,
        "rolling_board": True,
        "rolling_history": True,
        "rolling_play": True,
        "rolling_peers": True,
        "rolling_table_groups": True,
    },
    "workday-50": {
        "mode": "real",
        "scenario_name": "rolling-roles",
        "scenario_date": date(2026, 11, 25),
        "seed": 42,
        "active_users": 50,
        "workers": 6,
        "dialogue_turns": 50,
        "judge_users": 20,
        "returning_customer_ratio": 0.75,
        "group_attention_limit": 18,
        "group_attention_cooldown_minutes": 30,
        "board_min_publish_interval_seconds": 2700,
        "board_max_publish_interval_seconds": 3600,
        "board_skip_published_game_updates": True,
        "rolling_board": True,
        "rolling_history": True,
        "rolling_play": True,
        "rolling_peers": True,
        "rolling_table_groups": True,
    },
    "weekend-200": {
        "mode": "real",
        "scenario_name": "rolling-roles",
        "scenario_date": date(2026, 11, 22),
        "seed": 73,
        "active_users": 200,
        "workers": 8,
        "dialogue_turns": 50,
        "judge_users": 20,
        "returning_customer_ratio": 0.75,
        "group_attention_limit": 24,
        "group_attention_cooldown_minutes": 30,
        "board_min_publish_interval_seconds": 2700,
        "board_max_publish_interval_seconds": 3600,
        "board_skip_published_game_updates": True,
        "rolling_board": True,
        "rolling_history": True,
        "rolling_play": True,
        "rolling_peers": True,
        "rolling_table_groups": True,
    },
    "disturbances": {
        "mode": "real",
        "scenario_name": "disturbances",
        "scenario_date": date(2026, 11, 25),
        "seed": 42,
    },
}


def run_acceptance_profile(
    profile_name: str,
    *,
    run_dir: Path,
    env_file: Path | None = None,
    workers_override: int | None = None,
    render_html: bool = True,
) -> dict[str, Any]:
    """按预设档位执行营业仿真，并在结束后自动导出独立可离线打开的 HTML 审阅报告。"""
    if profile_name == "physical-play":
        cmd = [
            sys.executable,
            str(ROOT / "scripts" / "run_venue_table_opening.py"),
            "--rolling-physical-play",
            "--runs-dir",
            str(run_dir),
        ]
        completed = subprocess.run(cmd, capture_output=True, text=True, check=False)
        payload = json.loads(completed.stdout.strip().splitlines()[-1]) if completed.stdout.strip() else {}
        return {
            "profile": profile_name,
            "status": payload.get("status", "failed"),
            "returncode": completed.returncode,
            "result": payload,
            "stderr": completed.stderr.strip() or None,
        }

    if profile_name not in PROFILES:
        raise ValueError(f"未知验收档位：{profile_name}，可选：{', '.join((*PROFILES, 'physical-play'))}")

    spec = dict(PROFILES[profile_name])
    mode = spec.pop("mode")
    scenario_name = spec.pop("scenario_name")
    scenario_date = spec.pop("scenario_date")
    seed = spec.pop("seed")
    if workers_override is not None and scenario_name == "rolling-roles":
        spec["workers"] = workers_override

    kwargs: dict[str, Any] = {
        "mode": mode,
        "seed": seed,
        "scenario_date": scenario_date,
        "background_events": 0,
        "scenario_name": scenario_name,
        **spec,
    }
    if mode == "real":
        kwargs["model_source"] = "project"
        kwargs["customer_model_source"] = "opencode-go"
        if env_file is not None:
            kwargs["env_file"] = env_file

    report = run_simulation(run_dir, **kwargs)
    html_path = render_run_to_html_file(run_dir) if render_html and run_dir.is_dir() else None
    return {
        "profile": profile_name,
        "status": report.get("status", "failed"),
        "run_dir": str(run_dir.resolve()),
        "report_path": str((run_dir / "report.json").resolve()),
        "html_path": str(html_path) if html_path is not None else None,
        "failed_checks": [k for k, v in (report.get("checks") or {}).items() if v is False],
        "error": report.get("error"),
    }


def main(argv: list[str] | None = None) -> int:
    """命令行入口：按预设档位执行并输出含 HTML 报告路径的结构化 JSON 汇总。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=(*PROFILES, "physical-play"), default="offline", help="选择预设验收档位")
    parser.add_argument("--run-dir", type=Path, required=True, help="本次运行的隔离输出目录")
    parser.add_argument("--env-file", type=Path, default=None, help="真实模型模式所需的项目 .env 路径")
    parser.add_argument("--workers", type=int, default=None, help="可选覆盖并发 worker 数量")
    parser.add_argument("--no-html", action="store_true", help="跳过自动导出单页 HTML 审阅报告")
    args = parser.parse_args(argv)
    summary = run_acceptance_profile(
        args.profile,
        run_dir=args.run_dir,
        env_file=args.env_file,
        workers_override=args.workers,
        render_html=not args.no_html,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
