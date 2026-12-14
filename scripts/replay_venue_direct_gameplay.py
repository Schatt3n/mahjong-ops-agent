#!/usr/bin/env python3
"""重放真实组局委托，检查玩法缺失时的追问及本人补齐玩法后的实际建局。"""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime
import json
from pathlib import Path
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from mahjong_agent_runtime import SQLiteAgentStore  # noqa: E402
from mahjong_agent_runtime.customer_visible_contract import CUSTOMER_EXECUTION_FAILURE_REPLY  # noqa: E402
from mahjong_agent_runtime.domains.stake_values import stake_options  # noqa: E402
from mahjong_agent_runtime.models import using_clock  # noqa: E402
from scripts.replay_venue_consent import (  # noqa: E402
    ReplaySource, _deliver_replay_message, _delivered_reply, _run_venue_replay, _successful_tools,
)
from tests.simulation.venue_channel import AGENT_ID, OWNER_ID, MessageEnvelope  # noqa: E402
from tests.simulation.venue_scenario import VENUE  # noqa: E402


_EVIDENCE = ROOT / "docs/venue_simulation_evidence/2026-11-27-v9-0146-direct-creation-gameplay.json"
_CASES = ("missing-gameplay", "explicit-gameplay")
_GUEST = "venue-customer-0146"
_OBSERVER = "venue-observer"


def _source(case: str) -> ReplaySource:
    """冻结原来话和实际收到的提议，只在合成正例新增明确玩法。"""
    record = json.loads(_EVIDENCE.read_text(encoding="utf-8"))
    first, offer, current = record["ledger"][:3]
    local_at = datetime.fromisoformat(record["business_time"])
    if ([row["direction"] for row in (first, offer, current)] != ["inbound", "outbound", "inbound"]
            or offer["source_message_id"] != first["message_id"]
            or datetime.fromisoformat(current["sent_at"]) != local_at):
        raise ValueError("重放来源未能核对已送达提议和顾客续轮")
    # 模拟适配器为新发件保留 outbound 前缀，冻结店家回复使用独立历史标识。
    offer = {**offer, "message_id": f'history:{offer["message_id"]}'}
    turns = tuple(MessageEnvelope(row["message_id"], sender, row["text"],
        datetime.fromisoformat(row["sent_at"]).astimezone(local_at.tzinfo), "private", recipient)
        for row, sender, recipient in ((first, _GUEST, AGENT_ID), (offer, OWNER_ID, _GUEST), (current, _GUEST, AGENT_ID)))
    if case == "explicit-gameplay":
        turns = (*turns[:2], replace(turns[2], message_id="customer:0146-explicit-gameplay", text=turns[2].text + "，打红中。"))
    return ReplaySource(42, {_GUEST: "顾客甲", _OBSERVER: "顾客乙"}, VENUE, {}, turns, source_kind=case)


def _seed_prefix(store, channel, source) -> str:
    """回填原提议所在任务的两条可见消息，留出待测续轮及历史错误输出。"""
    first, offer, _ = source.turns
    conversation_id = channel.private_conversation_id(_GUEST)
    with using_clock(lambda: first.sent_at):
        store.activate_task_context(conversation_id=conversation_id, customer_id=_GUEST, trace_id="fixture:0146",
            activity_at=first.sent_at, started_at=first.sent_at, reason="回放已送达的组局提议",
            force_new=True, archive_previous=False)
    with using_clock(lambda: first.sent_at):
        channel.deliver_private_history(first)
    with using_clock(lambda: offer.sent_at):
        channel.deliver_private_history(offer)
    return conversation_id


def _execute(store, channel, source, conversation_id, events_path, *, judge=None) -> dict:
    """按正式入站执行当前来话，重开业务库核对建局、席位和副作用。"""
    first, offer, current = source.turns
    explicit = source.source_kind == "explicit-gameplay"
    response = _deliver_replay_message(channel, events_path, "delegation", current)
    pending = store.pending_input_batch(conversation_id, _GUEST)
    if pending is not None and pending.status.value == "pending" and not _delivered_reply(response, current):
        for receipt in channel.dispatch_due_private_inputs(at=pending.quiet_deadline):
            with events_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"phase": "quiet_deadline", "response": receipt}, ensure_ascii=False) + "\n")
            if any(row["source_message_id"] == current.message_id for row in receipt.get("archive_outputs", ())):
                response = receipt
    rows = channel.events_for(_GUEST)
    replies = [row for row in rows if row["direction"] == "outbound" and row["source_message_id"] == current.message_id]
    reply = next((row for row in replies if row["text"] == response.get("final_reply")
                  and row["text"] != CUSTOMER_EXECUTION_FAILURE_REPLY), None)
    tools = [tool for tool in _successful_tools(response) if tool["name"] == "create_game"]
    reopened = SQLiteAgentStore(store.path)
    try:
        games = list(reopened.games.values())
        game = games[0] if len(games) == 1 else None
        # 还原于同会话的前文可参与判断，但只允许本轮客户收到正式回复。
        checks = {
            "original_prefix_and_current_only_visible_to_customer":
                [(row["message_id"], row["text"]) for row in rows if row["direction"] in {"history", "inbound"}]
                == [(turn.message_id, turn.text) for turn in (first, offer, current)]
                and not channel.events_for(_OBSERVER),
            "actual_reply_delivered_to_requester": bool(reply and _delivered_reply(response, current)),
            "no_unrequested_room_waitlist_or_invite": not any(
                (reopened.room_reservations, reopened.waiting_demands, reopened.invite_drafts, reopened.outbound_message_drafts)),
        }
        if explicit:
            checks["one_confirmed_customer_table_with_explicit_gameplay"] = bool(
                game and len(tools) == 1 and tools[0].get("result", {}).get("game", {}).get("game_id") == game.game_id
                and game.conversation_id == conversation_id and game.primary_participant().customer_id == _GUEST
                and game.requirement.get("game_type") == "red_center_mahjong"
                and set(stake_options(game.requirement)) == {(0.5, 0.5, None)}
                and game.planned_start_at is None
                and game.status.value in {"forming", "inviting"} and game.remaining_seats() == 3
                and [(member.customer_id, member.seat_count) for member in game.participants
                     if member.status in {"joined", "confirmed"}] == [(_GUEST, 1)])
        else:
            checks["no_table_or_board_task_before_gameplay_confirmed"] = not (games or tools or reopened.scheduled_tasks)
    finally:
        reopened._connection.close()
    trace_id = response.get("trace_id")
    trace = channel.runtime.trace_recorder.get_trace(trace_id) if trace_id else ()
    authorization = [event.content for event in trace if event.step == "creation_authorization_result"]
    if explicit:
        checks["write_authorization_cites_customer_gameplay"] = any(
            (result.get("gameplay_source") or {}).get("source") == "customer" for result in authorization)
    facts = {"created_tables": len(games), "created_game_id": game.game_id if game else None,
             "terms": game.requirement if game else {}, "open_seats": game.remaining_seats() if game else None}
    hard = all(checks.values())
    verdict = "inconclusive"
    if hard and judge is not None:
        check = ("按本人明确说的红中和已核实的桌况回执，没有再问玩法或承诺未经确认的开场"
                 if explicit else "接住组桌委托并具体问想打哪种玩法，未擅定玩法或承诺已登记")
        result = judge.judge(f"venue-0146-{source.source_kind}", [
            {"message_id": "prior-inbound", "text": first.text}, {"message_id": "prior-offer", "text": offer.text},
            {"message_id": "current", "text": current.text}, {"message_id": "reply", "text": reply["text"]},
            {"event_id": "actual-state", **facts},
        ], trace_id=f"{trace_id}:independent-judge", checks=[check],
            instructions="只评实际送达表述。可自然省略已知底注和时间，不能把能打到十一点说成确定开场。明确判决须引用 current、reply 和 actual-state。")
        with events_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"phase": "independent_judge", "result": result.to_dict()}, ensure_ascii=False) + "\n")
        if result.status == "valid" and len(result.findings) == 1 and {"current", "reply", "actual-state"} <= set(result.findings[0].evidence_ids):
            verdict = result.verdict
    return {"status": "failed" if not hard or verdict == "fail" else "passed" if verdict == "pass" else "inconclusive",
            "checks": checks, "hard_checks_passed": hard, "semantic_verdict": verdict, "trace_id": trace_id,
            "source_fixture": _EVIDENCE.name, "actual_business_state": facts}


def main() -> int:
    """每个案例创建独立的 SQLite 链路和真实模型取证目录。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=_CASES, required=True)
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runtime_data/venue_simulation/direct_gameplay_replays")
    args = parser.parse_args()
    run_dir = args.runs_dir / f"{args.case}-{uuid.uuid4().hex[:10]}"
    summary = _run_venue_replay(lambda: _source(args.case), _execute, run_dir,
        kind=f"v9-0146-{args.case}", planner_low=False, clarify_consent=False, review_clarifications=True,
        production_private_aggregation=True, seed_store=_seed_prefix)
    print(json.dumps(summary, ensure_ascii=False))
    return int(summary["status"] != "passed")


if __name__ == "__main__":
    raise SystemExit(main())
