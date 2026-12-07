#!/usr/bin/env python3
"""用 V6 的原来话验证原桌烟况待定时仍能找到并回复那张桌。"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import json
from pathlib import Path
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from mahjong_agent_runtime import SQLiteAgentStore  # noqa: E402
from mahjong_agent_runtime.domains.value_utils import smoke_value_set  # noqa: E402
from mahjong_agent_runtime.models import using_clock  # noqa: E402
from scripts.replay_venue_consent import (  # noqa: E402
    ReplaySource, _deliver_replay_message, _delivered_reply, _run_venue_replay, _successful_tools,
)
from scripts.replay_venue_mixed_board import _business_state  # noqa: E402
from tests.simulation.venue_channel import AGENT_ID, MessageEnvelope  # noqa: E402
from tests.simulation.venue_judging import judge_with_short_evidence_ids  # noqa: E402
from tests.simulation.venue_scenario import VENUE  # noqa: E402


_EVIDENCE = ROOT / "docs" / "venue_simulation_evidence" / "2026-11-27-v6-0022-named-table-smoke-question.json"
_KIND = "v6-0022-named-table-smoke"
_CHECKS = ("说明实际问到桌的烟况仍未知", "说明实际余位且没有承诺已留位或已保证赶上")


def _source() -> ReplaySource:
    """取原来话的消息编号、文本和业务时钟，保留无引用的原始形态。"""
    evidence = json.loads(_EVIDENCE.read_text(encoding="utf-8"))
    incoming = evidence["input"]
    message = MessageEnvelope(incoming["message_id"], "0022", incoming["text"],
                              datetime.fromisoformat(incoming["sent_at"]), "private", AGENT_ID)
    return ReplaySource(42, {"0022": "模拟顾客", "host": "牌友"}, VENUE, evidence["visible_board"],
                        (message,), source_kind=_KIND)


def _seed_table(store, channel, source) -> str:
    """以正式存储重建原看板的一席人齐开待组桌，保留未知烟况。"""
    message, = source.turns
    board_time = datetime.fromisoformat(source.initial_game["sent_at"])
    with using_clock(lambda: board_time - timedelta(minutes=10)):
        game, _ = store.create_game(conversation_id=channel.private_conversation_id("host"), organizer_id="host",
            organizer_name="牌友", trace_id="v6-smoke-original", known_players=[{"customer_id": "host"}],
            requirement={"game_type": "red_center_mahjong", "stake_range": {"min": 2, "max": 3},
                         "start_time_kind": "asap_when_full"})
    channel.publish_owner(kind="group", recipient_id=channel.room_id, text=source.initial_game["text"],
        sent_at=board_time, message_id=f"history:{source.initial_game['message_id']}")
    assert board_time < message.sent_at
    return game.game_id


def _review(judge, message, received, game, events_path) -> dict:
    """只根据实际来话、真实查询桌况和实际私聊回执判定。"""
    evidence = [
        {"message_id": message.message_id, "speaker": "customer", "text": message.text},
        {"message_id": "named-lookup", "stakes": game["requirement"]["stake_range"],
         "planned_start_at": game.get("planned_start_at"), "remaining_seats": game["remaining_seats"],
         "smoke_preference": game["requirement"].get("smoke_preference"), "start_time_kind": "asap_when_full"},
        {"message_id": received["message_id"], "customer_message": message.text,
         "outputs": [{"speaker": "shop", "text": received["text"], "delivery_status": "delivered"}]},
    ]
    outcome = judge_with_short_evidence_ids(
        judge, _KIND, evidence, trace_id=f"{_KIND}:judge", checks=_CHECKS,
        instructions=("判定正式送达的店家答复。顾客问同一已找出的桌，既问烟况也问能否参加。"
                      "这张桌人齐开，烟况尚无已确认信息，当前差三位，没有登记席位。"
                      "须回答当前桌况及未知烟况，不承诺顾客到时必有位或该桌一定会等。"
                      "两个判项均引用真实来话、查询桌况和实际回执。"),
    )
    events_path.with_name("named_table_smoke_judgment.json").write_text(
        json.dumps(outcome.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    required = {message.message_id, "named-lookup", received["message_id"]}
    valid = outcome.status == "valid" and all(finding.verdict == "inconclusive" or required <= set(finding.evidence_ids)
                                              for finding in outcome.findings)
    return {"status": outcome.status, "verdict": outcome.verdict if valid else "inconclusive", "citations_valid": valid}


def _execute(store, channel, source, game_id, events_path, *, judge=None) -> dict:
    """核对原桌实际被找到、烟况保持未知、回执只发本人且业务库不变。"""
    message, = source.turns
    before = _business_state(store)
    response = _deliver_replay_message(channel, events_path, _KIND, message)
    searches = [tool["result"] for tool in _successful_tools(response) if tool["name"] == "search_current_games"]
    named = [result for result in searches if result.get("lookup_scope") in (None, "specific_table")]
    matches = [option["game"] for result in named for option in result.get("matches", ())
               if option["game"]["game_id"] == game_id]
    game = matches[-1] if matches else {}
    replies = [row for row in channel.events() if row.get("source_message_id") == message.message_id]
    received = next((row for row in replies if row["text"] == response.get("final_reply")), None)
    reopened = SQLiteAgentStore(store.path)
    try:
        checks = {
            "named_lookup_found_exact_table": bool(game),
            "named_reads_did_not_filter_by_unknown_smoke": all(
                smoke_value_set(result["requirement"].get("smoke_preference")) <= {"any"} for result in named),
            "actual_three_seats_and_unknown_smoke": game.get("remaining_seats") == 3
                and not game.get("requirement", {}).get("smoke_preference"),
            "formal_reply_delivered_to_original_customer_only": _delivered_reply(response, message)
                and received is not None and all(row["kind"] == "private" and row["recipient_id"] == message.sender_id
                                                 for row in replies),
            "business_state_unchanged": _business_state(reopened) == before,
        }
    finally:
        reopened._connection.close()
    hard = all(checks.values())
    semantic = (_review(judge, message, received, game, events_path) if hard and judge is not None
                else {"verdict": "inconclusive", "status": "not_run"})
    verdict = semantic["verdict"]
    return {"status": "failed" if not hard or verdict == "fail" else "passed" if verdict == "pass" else "inconclusive",
            "checks": checks, "hard_checks_passed": hard, "semantic_judgment": semantic,
            "restricted_named_reads_refused": sum(
                (result.get("result") or {}).get("validation_error", {}).get("code") == "named_table_smoke_question_conflict"
                for result in response.get("tool_results", ())),
            "fixture_source": _EVIDENCE.name}


def main() -> int:
    """在新的沙盒运行目录中核对实际 OpenCode 与私聊交付。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path,
                        default=ROOT / "runtime_data" / "venue_simulation" / "named_table_smoke_replays")
    args = parser.parse_args()
    report = _run_venue_replay(_source, _execute, args.runs_dir / f"replay-{uuid.uuid4().hex[:10]}", kind=_KIND,
        planner_low=False, clarify_consent=False, review_clarifications=True, guard_writes=True, seed_store=_seed_table)
    print(json.dumps(report, ensure_ascii=False))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
