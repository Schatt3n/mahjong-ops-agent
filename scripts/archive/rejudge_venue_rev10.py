#!/usr/bin/env python3
"""用校正后的因果证据复核第十轮未通过的独立判决，保留原运行和原门槛。"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from mahjong_agent_runtime.llm import llm_conversation_scope  # noqa: E402
from scripts.replay_venue_judge import _canonical_json, _configured_retry_judge, _persist_retry_progress  # noqa: E402
from scripts.replay_venue_rev10 import Rev10Archive, _ARCHIVE  # noqa: E402
from tests.simulation.venue_judging import (  # noqa: E402
    DIALOGUE_PROJECTION_VERSION, ROLLING_REVIEW_INSTRUCTIONS, judge_prepared_dialogue, prepare_dialogue_review,
)


def _prepare_reviews(archive: Rev10Archive) -> tuple[list[dict], dict]:
    """以原来的投影逐条验真，再用新投影构造同一批聊天的独立判据。"""
    samples = archive.report["semantic_samples"]
    candidates = {}
    original = []
    turns_by_role = defaultdict(list)
    for event in archive.events.values():
        turns_by_role[event["actor_id"]].append(event)
    expired_by_board = defaultdict(dict)
    for sample in samples:
        for row in sample["evidence"]:
            for item in row.get("prior_board_expirations", ()):
                items = expired_by_board[row["board_receipt"]]
                existing = items.setdefault(item["item_no"], item)
                if existing != item:
                    raise ValueError("同一已归档看板条目存在冲突的到期证据")
    expirations = {receipt: [items[key] for key in sorted(items)] for receipt, items in expired_by_board.items()}
    for sample in samples:
        case_id = sample["case_id"]
        role = case_id.removeprefix("dialogue:")
        turns = [archive.event(event["event_id"]) for event in turns_by_role[role]]
        common = {"customer_id": role, "turns": turns, "records": archive.chat.values(), "role_only": True,
                  "delivered_history": True, "board_expirations": expirations}
        version = sample["projection"]["version"]
        before = prepare_dialogue_review(**common, projection_version=version)
        if (_canonical_json(before.archive) != _canonical_json(sample["evidence"])
                or _canonical_json(before.aliases) != _canonical_json(sample["evidence_aliases"])):
            raise ValueError(f"原判决及事件账本无法一致重建：{case_id}")
        original.append({field: sample.get(field) for field in
                         ("case_id", "status", "verdict", "findings", "response_source", "projection")})
        if sample["status"] != "valid" or sample["verdict"] != "pass":
            if case_id in candidates:
                raise ValueError(f"原报告有重复评审：{case_id}")
            candidates[case_id] = prepare_dialogue_review(**common)
    return original, candidates


def reassess(archive: Rev10Archive, output: Path, *, verify_only: bool, timeout: float = 45) -> dict:
    """保存每份前后判决及来源，模型请求异常也保留当次结果。"""
    output = output.resolve()
    if not verify_only and output.is_relative_to(archive.root):
        raise ValueError("独立复核报告须保存在原归档之外")
    if not verify_only and output.exists():
        raise FileExistsError(f"独立复核报告已存在：{output}")
    originals, candidates = _prepare_reviews(archive)
    report = {
        "status": "verified_only" if verify_only else "reassessing",
        "scope": "retrospective_judgments_only",
        "run": archive.root.name,
        "original_status": archive.report["status"],
        "original_program_checks": archive.report["checks"],
        "original_failed_events": archive.report["failed_events"],
        "source_sha256": archive.hashes,
        "projection_version": DIALOGUE_PROJECTION_VERSION,
        "original_judge_model": archive.report["model_execution"]["judge"],
        "retrospective_timeout_seconds": timeout,
        "candidate_samples": list(candidates),
        "reviews": [{"original": sample, "retrospective": None} for sample in originals],
    }
    if verify_only:
        return report
    judge = _configured_retry_judge(archive.report, timeout=timeout)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    for pair in report["reviews"]:
        case_id = pair["original"]["case_id"]
        if case_id not in candidates:
            continue
        with llm_conversation_scope(f"venue-rev10-retrospective:{case_id}"):
            pair["retrospective"] = judge_prepared_dialogue(judge, candidates[case_id],
                trace_id=f"rev10-retrospective:{case_id}", additional_instructions=ROLLING_REVIEW_INSTRUCTIONS,
                rolling_check_ids=True, retry_invalid=True)
        _persist_retry_progress(output, report)
    report["status"] = "retrospective_complete"
    report["retrospective_verdicts"] = dict(Counter(pair["retrospective"]["verdict"] for pair in report["reviews"]
                                                   if pair["retrospective"] is not None))
    _persist_retry_progress(output, report)
    return report


def main() -> int:
    """只核对证据时不初始化模型，正式复核分开留档。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=_ARCHIVE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--timeout", type=float, default=45)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.timeout <= 180:
        parser.error("--timeout 必须在 1 到 180 秒之间")
    archive = Rev10Archive.load(args.archive)
    output = args.output or archive.root.with_name(f"{archive.root.name}.judge-retrospective-v14.json")
    report = reassess(archive, output, verify_only=args.verify_only, timeout=args.timeout)
    overview = {key: report[key] for key in ("status", "run", "original_status", "projection_version", "candidate_samples")}
    if not args.verify_only:
        overview.update(output=str(output), retrospective_verdicts=report["retrospective_verdicts"])
    print(json.dumps(overview, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
