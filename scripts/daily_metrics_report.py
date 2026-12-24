#!/usr/bin/env python3
"""命令行一键输出最近 N 天实盘运行与旁路健康指标战报（零外部依赖）。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mahjong_agent_runtime.app.daily_metrics import (  # noqa: E402
    compute_daily_metrics,
    format_daily_metrics_markdown,
)


def main() -> int:
    """解析命令行参数并输出 Markdown 或 JSON 格式的每日指标战报。"""
    parser = argparse.ArgumentParser(description="汇总最近 N 天的麻将馆 Agent 实盘可观测指标")
    parser.add_argument("--days", type=int, default=7, help="展示最近天数（默认 7，最大 90）")
    parser.add_argument("--trace-log", type=Path, default=ROOT / "logs" / "agent_runtime_trace.log", help="Trace 日志路径")
    parser.add_argument("--owner-voice-dir", type=Path, default=ROOT / "runtime_data" / "owner-voice", help="旁路数据目录")
    parser.add_argument("--json", action="store_true", help="输出原始 JSON 结构")
    args = parser.parse_args()

    report = compute_daily_metrics(
        args.trace_log,
        owner_voice_dir=args.owner_voice_dir,
        days=args.days,
    )
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(format_daily_metrics_markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
