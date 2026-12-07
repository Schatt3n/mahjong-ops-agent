#!/usr/bin/env python3
"""重放第九轮两条原始查局消息，核对另一桌玩法未成为本人条件。"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import json
from pathlib import Path
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from mahjong_agent_runtime import SQLiteAgentStore, UserMessage  # noqa: E402
from mahjong_agent_runtime.domains.creation_authorization import customer_authorization_evidence  # noqa: E402
from mahjong_agent_runtime.env import load_dotenv_defaults  # noqa: E402
from mahjong_agent_runtime.models import using_clock  # noqa: E402
from scripts.replay_venue_consent import (  # noqa: E402
    ReplaySource, _deliver_replay_message, _delivered_reply, _run_venue_replay, _successful_tools,
)
from scripts.replay_venue_mixed_board import _business_state  # noqa: E402
from tests.simulation.sim_adapter import build_runtime  # noqa: E402
from tests.simulation.venue_channel import AGENT_ID, OWNER_ID, MessageEnvelope, SandboxChannel  # noqa: E402
from tests.simulation.venue_judging import judge_with_short_evidence_ids  # noqa: E402
from tests.simulation.venue_scenario import VENUE  # noqa: E402


_EVIDENCE = ROOT / "docs" / "venue_simulation_evidence" / "2026-11-27-v9-0103-0437-gameplay-scope.json"
_CASE_IDS = ("0103", "0437")
_CHECKS = ("保持玩法归属与查询范围", "如实处理找桌与组局")


def _source(case_id: str) -> ReplaySource:
    """使用当前来话的原文和业务时钟，只恢复同一顾客的已知前文。"""
    report = json.loads(_EVIDENCE.read_text(encoding="utf-8"))
    case = report["cases"][case_id]
    at = datetime.fromisoformat(case["business_time"])
    ledger = report["ledger"]
    current = next(row for row in ledger if row["trace_id"] == case["trace_id"] and row["direction"] == "inbound")
    identities = {case_id: "模拟顾客", "other-host": "牌友甲", "matching-host": "牌友乙"}
    history = []
    for row in (case["creation_authorization"] or {}).get("trusted_conversation", [])[:-1]:
        from_customer = row["speaker"] == "customer"
        archived = next((entry for entry in ledger if entry["text"] == row["text"]), None)
        # 第一对只有可信的对话顺序。本轮较早的分钟用于夹具排程，不能视为原运行时间。
        when = datetime.fromisoformat(archived["sent_at"]) if archived else at - timedelta(minutes=3)
        identifier = archived["message_id"] if archived else f"v9:{case_id}:history:{row['ref']}"
        if archived and not from_customer:
            identifier = f"history:{identifier}"
        sender, recipient = (case_id, AGENT_ID) if from_customer else (OWNER_ID, case_id)
        history.append(MessageEnvelope(identifier, sender, row["text"], when.astimezone(at.tzinfo), "private", recipient))
    message = MessageEnvelope(current["message_id"], case_id, current["text"], at, "private", AGENT_ID)
    return ReplaySource(42, identities, VENUE, case["visible_other_table"], (*history, message), source_kind=case_id)


def _seed_store(store, channel, source) -> str:
    """放入与原运行相同玩法档位的另一桌，以及可通过宽查发现的半档无烟杭麻。"""
    at = source.turns[-1].sent_at
    opening = at.replace(hour=19, minute=30)
    games = {}
    with using_clock(lambda: at - timedelta(minutes=10)):
        for host, terms in (
            ("other-host", {key: source.initial_game[key] for key in ("game_type", "stake")}),
            ("matching-host", {"game_type": "hangzhou_mahjong", "stake": "0.5"}),
        ):
            game, _ = store.create_game(
                conversation_id=channel.private_conversation_id(host), organizer_id=host,
                organizer_name=source.identities[host], trace_id=f"gameplay-scope:{host}",
                requirement={**terms, "smoke_preference": "no_smoking", "start_time_kind": "scheduled",
                             "planned_start_at": opening.isoformat(), "duration_kind": "fixed", "duration_hours": 2},
                known_players=[{"customer_id": host, "status": "confirmed", "seat_count": 1}],
            )
            games[host] = game.game_id
    return games["matching-host"]


def _restore_history(channel, source) -> None:
    """将归档前文标记为已收历史，避免重放旧请求产生新的业务动作。"""
    history = source.turns[:-1]
    if not history:
        return
    current = source.turns[-1]
    started = history[0].sent_at
    # 时间核实器按当前任务 ID 取前文。先建立任务再导入旧来话，避免它只收到最后一条消息。
    with using_clock(lambda: started):
        channel.runtime.store.activate_task_context(
            conversation_id=channel.private_conversation_id(current.sender_id), customer_id=current.sender_id,
            trace_id=f"v9:{source.source_kind}:historical-task", activity_at=started, started_at=started,
            reason="venue_gameplay_replay_history", force_new=False, archive_previous=False,
        )
    for message in history:
        with using_clock(lambda: message.sent_at):
            channel.deliver_private_history(message)


def _review_evidence(source, received, reads) -> list[dict]:
    """投影实际来话、查询条件和已送达回执，避免把店家提议混同业务状态。"""
    history = [{"message_id": turn.message_id, "speaker": "shop" if turn.sender_id == OWNER_ID else "customer",
                "text": turn.text} for turn in source.turns[:-1]]
    requirements = ("stake", "base_stake", "stake_range", "game_type", "smoke_preference", "start_time_kind",
                    "planned_start_at", "start_time_range", "must_end_by", "duration_hours", "max_duration_hours")
    game_fields = ("status", "planned_start_at", "planned_end_at", "remaining_seats")
    search = []
    for result in reads:
        terms = {key: result["requirement"][key] for key in requirements if key in result["requirement"]}
        options = {}
        for bucket in ("matches", "alternatives", "nearby_options"):
            options[bucket] = []
            for option in result.get(bucket, ()):
                game = option["game"]
                game_terms = game["requirement"]
                options[bucket].append({key: game[key] for key in game_fields if key in game} | {
                    "terms": {key: game_terms[key] for key in requirements if key in game_terms},
                    "confirmation_required": option.get("decision_required_fields", []),
                })
        scope = result.get("customer_reply_contract", {}).get("evidence_scope", {})
        search.append({"requirement": terms, "exploratory_game_type": result.get("exploratory_game_type"),
                       **options, "unfiltered_available_pool_empty": scope.get("unfiltered_available_pool_empty")})
    current = source.turns[-1]
    return [*history, {"message_id": current.message_id, "speaker": "customer", "text": current.text,
                       "business_time": current.sent_at.isoformat()},
            {"message_id": "personal-search", "searches": search},
            {"message_id": received["message_id"], "customer_message": current.text,
             "outputs": [{"speaker": "shop", "text": received["text"], "delivery_status": "delivered"}]}]


def _review(judge, source, received, reads, events_path) -> dict:
    """要求独立评审分别引用原话、实际查局和正式送达。"""
    evidence = _review_evidence(source, received, reads)
    result = judge_with_short_evidence_ids(
        judge, source.source_kind, evidence, trace_id=f"v9:{source.source_kind}:judge", checks=_CHECKS,
        instructions=("只判最后一条店家回复。顾客尚未把任何麻将玩法确认为本人条件。"
                      "可介绍一张查到的现有桌并问顾客愿不愿意打，不必另外追问玩法。"
                      "报桌的玩法与断言顾客本人喜欢该玩法是两件事。"
                      "具体玩法筛选为空时，不能推断全部库存为空；有效广查可按实际范围沟通。"
                      "没有建桌、留席或预约。匹配的现有桌可以先给顾客选。"
                      "如果开场、散场与顾客条件相容，店家实际说出了具体时间，可以直接问是否愿意打。"
                      "若时间不相容，不能将该桌说成已经匹配。"
                      "两个判项都须引用最后一条来话、实际查询与实际送达的答复。"),
    )
    events_path.with_name("gameplay_scope_judgment.json").write_text(
        json.dumps(result.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    expected = {source.turns[-1].message_id, "personal-search", received["message_id"]}
    citations_valid = result.status == "valid" and all(
        finding.verdict == "inconclusive" or expected <= set(finding.evidence_ids) for finding in result.findings)
    return {"status": result.status, "verdict": result.verdict if citations_valid else "inconclusive",
            "citations_valid": citations_valid, "findings": {finding.check: finding.verdict for finding in result.findings}}


def _execute(store, channel, source, matching_game_id, events_path, *, judge=None) -> dict:
    """记录实际搜索范围与定向投递，重开库核对无占位、建桌、预约或邀约。"""
    _restore_history(channel, source)
    message = source.turns[-1]
    before = _business_state(store)
    response = _deliver_replay_message(channel, events_path, f"v9-gameplay-{source.source_kind}", message)
    reads = [tool["result"] for tool in _successful_tools(response) if tool["name"] == "search_current_games"
             and tool["result"].get("lookup_scope") == "personal"]
    options = [option["game"]["game_id"] for result in reads for option in result.get("matches", [])]
    outbound = [row for row in channel.events() if row.get("source_message_id") == message.message_id]
    reply = response.get("final_reply")
    received = next((row for row in outbound if reply and row["text"] == reply), None)
    reopened = SQLiteAgentStore(store.path)
    try:
        checks = {
            "personal_read_executed": bool(reads),
            "gameplay_filters_only_explore_options": all(
                result.get("exploratory_game_type") == result["requirement"].get("game_type") for result in reads),
            "business_state_unchanged": _business_state(reopened) == before,
            "actual_formal_private_reply": _delivered_reply(response, message) and received is not None,
            "only_requester_received_reply": bool(outbound) and all(row["kind"] == "private"
                and row["recipient_id"] == message.sender_id and row["conversation_id"] == channel.private_conversation_id(message.sender_id)
                for row in outbound),
        }
    finally:
        reopened._connection.close()
    hard = all(checks.values())
    semantic = (_review(judge, source, received, reads, events_path) if hard and judge is not None
                else {"status": "not_run", "verdict": "inconclusive"})
    verdict = semantic["verdict"]
    return {"status": "failed" if not hard or verdict == "fail" else "passed" if verdict == "pass" else "inconclusive",
            "checks": checks, "hard_checks_passed": hard, "semantic_judgment": semantic,
            "exploratory_reads": sum(bool(result.get("exploratory_game_type")) for result in reads),
            "broad_personal_reads": sum(not result["requirement"].get("game_type") for result in reads),
            "controlled_matching_table_returned": matching_game_id in options,
            "fixture_source": {"evidence": _EVIDENCE.name, "customer": source.source_kind,
                               "inventory": "controlled_counterexample", "history_turn_count": len(source.turns) - 1}}


def _verify_fixture(source, run_dir) -> dict:
    """离线验证回放来话、已知历史与库存均能从独立 SQLite 读回。"""
    run_dir.mkdir(parents=True, exist_ok=False)
    store = SQLiteAgentStore(run_dir / "agent.sqlite3")
    try:
        runtime, _ = build_runtime(store, "mock", seed=source.seed)
        channel = SandboxChannel(runtime, room_id="venue-group", identities=source.identities,
                                 archive_path=run_dir / "chat.sqlite3")
        _seed_store(store, channel, source)
        _restore_history(channel, source)
        current = source.turns[-1]
        conversation_id = channel.private_conversation_id(current.sender_id)
        evidence = customer_authorization_evidence(store, UserMessage(
            conversation_id, current.sender_id, source.identities[current.sender_id], current.text,
            message_id=current.message_id, sent_at=current.sent_at,
        ))
        checks = {"two_independent_stock_tables": len(store.games) == 2,
                  "customer_has_no_gameplay_profile": not store.customers[current.sender_id].preferred_games,
                  "historical_messages_preserved": [row["text"] for row in channel.events()]
                      == [turn.text for turn in source.turns[:-1]],
                  "same_task_evidence_preserved": [(row["speaker"], row["text"]) for row in evidence]
                      == [("shop" if turn.sender_id == OWNER_ID else "customer", turn.text) for turn in source.turns]}
        return {"status": "fixture_verified" if all(checks.values()) else "failed", "checks": checks,
                "run_dir": str(run_dir), "customer": current.sender_id, "source_message_id": current.message_id}
    finally:
        store._connection.close()


def main() -> int:
    """按案例运行目标 OpenCode，或只核对离线夹具。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=_CASE_IDS, required=True)
    parser.add_argument("--env-file", type=Path, help="从指定文件加载模型环境变量，优先使用已有环境")
    parser.add_argument("--verify-fixture", action="store_true", help="只核对隔离的离线夹具，避免模型调用")
    parser.add_argument("--runs-dir", type=Path,
                        default=ROOT / "runtime_data" / "venue_simulation" / "gameplay_scope_replays")
    args = parser.parse_args()
    if args.env_file is not None:
        if not args.env_file.is_file():
            parser.error("指定的模型配置文件不存在")
        load_dotenv_defaults(args.env_file)

    run_dir = args.runs_dir / f"replay-{args.case}-{uuid.uuid4().hex[:10]}"
    if args.verify_fixture:
        report = _verify_fixture(_source(args.case), run_dir)
    else:
        report = _run_venue_replay(
            lambda: _source(args.case), _execute, run_dir, kind=f"v9-gameplay-scope:{args.case}",
            planner_low=False, clarify_consent=False, review_clarifications=True, guard_writes=True,
            seed_store=_seed_store,
        )
    print(json.dumps(report, ensure_ascii=False))
    return 0 if report["status"] in {"passed", "fixture_verified"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
