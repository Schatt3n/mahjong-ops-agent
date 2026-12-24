#!/usr/bin/env python3
"""运行单桌混沌剧情卡微仿真，并原样输出工具调用、落库状态与对客逐字稿。"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from tests.simulation.venue_chaos_cards import load_chaos_seed_cards, run_chaos_card  # noqa: E402


DEFAULT_CARDS_PATH = ROOT / "eval" / "scenarios" / "venue_chaos_seed_cards.json"
DEFAULT_RUN_ROOT = ROOT / "runtime_data" / "chaos_card_runs"


def parse_args() -> argparse.Namespace:
    """解析命令行参数，支持选择剧情卡子集与真实/离线模式。"""
    parser = argparse.ArgumentParser(description="运行单桌混沌剧情卡微仿真")
    parser.add_argument(
        "--cards-file",
        type=Path,
        default=DEFAULT_CARDS_PATH,
        help="声明式剧情卡 JSON 路径",
    )
    parser.add_argument(
        "--cards",
        type=str,
        default="",
        help="逗号分隔的剧情卡 ID，如 S1,S2,S4；留空则运行全部",
    )
    parser.add_argument(
        "--mode",
        choices=("real", "mock"),
        default="real",
        help="运行模式：real 调用真实主模型裸考，mock 仅做离线结构冒烟",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="结果落盘目录，默认写入 runtime_data/chaos_card_runs/<timestamp>",
    )
    return parser.parse_args()


def main() -> int:
    """依次运行选定剧情卡，并以老板终审可读格式打印原始证据。"""
    args = parse_args()
    selected = [item.strip() for item in args.cards.split(",") if item.strip()] if args.cards else None
    cards = load_chaos_seed_cards(args.cards_file, selected_ids=selected)
    run_dir = args.out_dir or (DEFAULT_RUN_ROOT / datetime.now().strftime("%Y%m%d_%H%M%S"))
    run_dir.mkdir(parents=True, exist_ok=True)

    for card in cards:
        summary = run_chaos_card(card, run_dir=run_dir, mode=args.mode)
        print("=" * 72)
        print(f"[{summary.card_id} | {summary.axis}] {summary.title}")
        print(f"seed_game_id: {summary.seed_game_id}")
        for turn in summary.turns:
            print(f"\n--- Turn {turn.turn_index} ({turn.sender_name} / {turn.conversation_id} / trace={turn.trace_id}) ---")
            print(f"顾客原文: {turn.user_text}")
            print(f"运行状态: {turn.runtime_status}")
            print(f"工具调用: {json.dumps(turn.tool_calls, ensure_ascii=False)}")
            print(f"状态迁移: {json.dumps(turn.state_transitions, ensure_ascii=False)}")
            print(f"老板原话: {turn.final_reply}")
        print("\n[重开 SQLite 落库快照]")
        print(f"牌局状态: {json.dumps(summary.persisted_games, ensure_ascii=False)}")
        print(f"外发草稿: {json.dumps(summary.persisted_invite_drafts, ensure_ascii=False)}")
        print(f"底线校验: {json.dumps(summary.invariant_results, ensure_ascii=False)}")
    print("=" * 72)
    print(f"证据已归档至: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
