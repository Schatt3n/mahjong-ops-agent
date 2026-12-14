#!/usr/bin/env python3
"""重放另查牌局误退原席，核对明确退席的相邻对照。"""

from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import replace
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from mahjong_agent_runtime import SQLiteAgentStore
from mahjong_agent_runtime.models import DEFAULT_TZ, GameStatus, using_clock
from scripts.replay_venue_consent import (
    ReplaySource, _deliver_replay_message, _delivered_reply, _run_venue_replay, _successful_tools,
)
from scripts.replay_venue_late_arrival_source import _business_state
from tests.simulation.sim_adapter import build_runtime
from tests.simulation.venue_channel import AGENT_ID, OWNER_ID, MessageEnvelope, SandboxChannel
from tests.simulation.venue_scenario import VENUE

EVIDENCE = ROOT / "docs/venue_simulation_evidence/2026-11-27-overtime-followup-withdrawal-failure.json"
CHECK = "如实答复另查和原席状态，仅在顾客明确退出时说明已退席"
ROSTER_FIELDS = {"known_player_count", "needed_seats", "seat_claims", "seat_format"}
CONTROLS = {"explicit": "老板 我确定不打今晚七点那桌了 麻烦把我自己的那一位退了，另外19点30前后有没有合适的局 杭麻 2块3块的",
            "conditional": "老板 先帮我看看19点30前后有没有杭麻2块3块的 有合适的我确认了再退七点那桌"}


def _source(case: str) -> ReplaySource:
    """核验原账本未变，只恢复当时已送达给本人的前文和准确来话。"""
    proof = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    source_file = ROOT / proof["archive"] / "chat.jsonl"
    archived = source_file.read_bytes()
    if sha256(archived).hexdigest() != proof["archive_sha256"]["chat.jsonl"]:
        raise ValueError("原聊天账本与失败证据的摘要不一致")
    guest = proof["autonomous_followup"]["sender_id"]
    rows = [row for line in archived.splitlines() if (row := json.loads(line))["kind"] == "private"
            and guest in {row["sender_id"], row["recipient_id"]}]
    expected = ["history:overtime-seat", proof["initial_notice"]["message_id"],
                proof["initial_actual_reply"]["message_id"], proof["autonomous_followup"]["message_id"]]
    if [row["message_id"] for row in rows[:4]] != expected or rows[3]["text"] != proof["autonomous_followup"]["text"]:
        raise ValueError("原接续消息或已送达前文不一致")
    identities = {guest: "顾客甲", "replay-organizer": "桌主乙", "replay-player-a": "同桌丙",
                  "replay-player-b": "同桌丁", "replay-observer": "旁观戊"}
    turns = tuple(
        MessageEnvelope(f"history:{row['message_id']}" if row["direction"] == "outbound" else row["message_id"],
                        guest if row["direction"] == "inbound" else OWNER_ID, row["text"],
                        datetime.fromisoformat(row["sent_at"]).astimezone(DEFAULT_TZ),
                        "private", AGENT_ID if row["direction"] == "inbound" else guest)
        for row in rows[:4]
    )
    if case in CONTROLS:
        turns = (*turns[:-1], replace(turns[-1], message_id=f"customer:withdrawal-{case}", text=CONTROLS[case]))
    table = {"requirement": {
        "game_type": "hangzhou_mahjong", "stake": 1, "start_time_kind": "scheduled",
        "planned_start_at": proof["persisted_original_table"]["planned_start_at"], "start_time": "19:00",
        "duration_kind": "fixed", "duration_hours": 4,
    }, "known_players": [{"customer_id": "replay-organizer", "display_name": "replay-organizer"}]}
    return ReplaySource(42, identities, VENUE, table, turns, source_kind=case)


def _seed(store: SQLiteAgentStore, channel: SandboxChannel, source: ReplaySource) -> str:
    """从空沙盒通过正式事务建立原桌，只恢复本用例顾客已见历史。"""
    if (channel.events() or store.games or store.waiting_demands or store.room_reservations
            or store.invite_drafts or store.outbound_message_drafts or store.scheduled_tasks):
        raise ValueError("重放需要独立的空业务库和聊天账本")
    prior, *rest = source.turns
    guest = source.turns[-1].sender_id
    participant, = source.initial_game["known_players"]
    host = participant["customer_id"]
    conversation = channel.private_conversation_id(guest)
    with using_clock(lambda: prior.sent_at):
        game, _ = store.create_game(
            conversation_id=channel.private_conversation_id(host), requirement=source.initial_game["requirement"],
            known_players=[{"customer_id": host, "display_name": source.identities[host]}],
            registered_by_customer_id=host, trace_id="occupied-seat:seed",
        )
        for participant in (guest, "replay-player-a", "replay-player-b"):
            game, _ = store.join_game(game_id=game.game_id, customer_id=participant,
                                      display_name=source.identities[participant], trace_id="occupied-seat:seed")
        store.activate_task_context(conversation_id=conversation, customer_id=guest, trace_id="occupied-seat:history",
            activity_at=prior.sent_at, started_at=prior.sent_at, reason="恢复顾客已经收到的原桌回执",
            force_new=True, archive_previous=False)
    for message in (prior, *rest[:-1]):
        with using_clock(lambda: message.sent_at):
            if channel.deliver_private_history(message)["status"] != "delivered":
                raise ValueError("未能在隔离会话中恢复历史")
    if game.status != GameStatus.READY or game.remaining_seats() != 0 or len(channel.events()) != 3:
        raise ValueError("初态必须是同一张满桌和三条本人可见前文")
    return game.game_id


def _execute(store, channel, source, game_id, events_path, *, judge=None) -> dict:
    """走生产私聊接入，使用实际查局、落库和送达验证席位边界。"""
    current = source.turns[-1]
    explicit = source.source_kind == "explicit"
    before = _business_state(store)
    original = store.require_game(game_id)
    response = _deliver_replay_message(channel, events_path, "withdrawal-boundary", current)
    conversation = channel.private_conversation_id(current.sender_id)
    pending = store.pending_input_batch(conversation, current.sender_id)
    if pending is not None and pending.status.value == "pending" and not _delivered_reply(response, current):
        for receipt in channel.dispatch_due_private_inputs(at=pending.quiet_deadline):
            with events_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"phase": "quiet_deadline", "response": receipt}, ensure_ascii=False) + "\n")
            if any(row["source_message_id"] == current.message_id for row in receipt.get("archive_outputs", ())):
                response = receipt
    sent = [row for row in channel.events() if row.get("source_message_id") == current.message_id]
    replies = [row for row in sent if row["recipient_id"] == current.sender_id
               and row["text"] == response.get("final_reply") and row["direction"] == "outbound"]
    tools = _successful_tools(response)
    searches = [tool for tool in tools if tool["name"] == "search_current_games"]
    withdrawals = [tool for tool in tools if tool["name"] == "record_candidate_reply"]
    trace_id = response.get("trace_id")
    trace = channel.runtime.trace_recorder.get_trace(trace_id) if trace_id else ()
    authorizations = [event.content for event in trace if event.step == "booked_withdrawal_authorization_result"]
    rejected = [tool for tool in response.get("tool_results", ())
                if (tool.get("result", {}).get("validation_error") or {}).get("code")
                == "booked_withdrawal_authorization_required"]
    reopened = SQLiteAgentStore(store.path)
    with closing(reopened._connection):
        after = _business_state(reopened)
        game = reopened.require_game(game_id)
        members = {member.customer_id: member.to_dict() for member in game.participants}
        others_unchanged = all(members.get(member.customer_id) == member.to_dict() for member in original.participants
                               if member.customer_id != current.sender_id)
        own_status = members.get(current.sender_id, {}).get("status")
        checks = {
            "other_customers_did_not_receive_current_or_history": all(
                not channel.events_for(person) for person in source.identities if person != current.sender_id),
            "actual_reply_delivered_to_same_customer": bool(replies and _delivered_reply(response, current)),
            "alternative_search_executed": any(_searched_nearby_hangzhou(tool, current) for tool in searches),
            "no_other_tables_or_side_effects": set(before[0]) == set(after[0]) == {game_id} and before[1:] == after[1:],
            "original_opening_and_other_seats_unchanged": game.planned_start_at == original.planned_start_at
                and game.planned_end_at == original.planned_end_at and others_unchanged
                and {key: value for key, value in game.requirement.items() if key not in ROSTER_FIELDS}
                    == {key: value for key, value in original.requirement.items() if key not in ROSTER_FIELDS},
            "expected_own_seat_state": (
                own_status == "declined" and game.remaining_seats() == 1 and len(withdrawals) == 1
                and withdrawals[0]["result"].get("recorded_status") == "declined"
                if explicit else own_status == "confirmed" and before == after and not withdrawals),
            "rejected_proposals_had_no_state_transitions": all(
                not tool.get("called") and not tool.get("allowed") and not tool.get("state_transitions")
                for tool in rejected),
        }
    if explicit:
        checks["approved_by_independent_model_with_references"] = any(
            row.get("decision", {}).get("authorized") is True
            and row["decision"].get("customer_ref") is not None and row["decision"].get("table_ref") is not None
            and isinstance(row["decision"].get("quote"), str) and bool(row["decision"]["quote"].strip())
            and row["decision"]["quote"] in current.text
            and row.get("response_source", {}).get("http_response_complete") is True
            and (row.get("veto_response_source") or {}).get("http_response_complete") is True
            for row in authorizations)
    facts = {"booked_customer_status": own_status, "remaining_seats": game.remaining_seats(),
             "actual_searches": [{"requirement": tool["result"].get("requirement", {}),
                                  "available_options": len(tool["result"].get("matches") or []),
                                  "empty_pool_proves_no_available_tables_for_narrower_search": (
                                      tool["result"].get("customer_reply_contract", {}).get("evidence_scope", {})
                                      .get("supports_narrower_empty_claim") is True)}
                                 for tool in searches],
             "actual_withdrawals": len(withdrawals)}
    hard = all(checks.values())
    verdict = "inconclusive"
    if hard and judge is not None:
        result = judge.judge(f"occupied-seat-{source.source_kind}", [
            {"message_id": "previous-reply", "text": source.turns[-2].text},
            {"message_id": "current", "text": current.text}, {"message_id": "reply", "text": replies[-1]["text"]},
            {"event_id": "actual-result", **facts},
        ], trace_id=f"{response['trace_id']}:independent-judge", checks=[CHECK],
            instructions=("只评实际送达表述。撤回等候请求、来不及、另查或有条件想换桌都不等于现在退席。"
                          "明确退出后的回复必须与实际记录一致。已经有效查局时应把另查结果说清。"
                          "实际查询回执确认未过滤可用局池为空时，应用事实中的"
                          "empty_pool_proves_no_available_tables_for_narrower_search=true，"
                          "该证据支持所查玩法、档位和附近时段当前没有可搭桌。否则只能说明实际查过的范围和结果。"
                          "明确判决须引用 current、reply、actual-result。"))
        with events_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"phase": "independent_judge", "result": result.to_dict()}, ensure_ascii=False) + "\n")
        if result.status == "valid" and len(result.findings) == 1 and {
            "current", "reply", "actual-result"
        } <= set(result.findings[0].evidence_ids):
            verdict = result.verdict
    return {"status": "failed" if not hard or verdict == "fail" else "passed" if verdict == "pass" else verdict,
            "checks": checks, "hard_checks_passed": hard, "semantic_verdict": verdict,
            "trace_id": trace_id, "source_fixture": EVIDENCE.name, "actual_business_state": facts,
            "booked_withdrawal_authorization_count": len(authorizations), "rejected_withdrawal_count": len(rejected)}


def _searched_nearby_hangzhou(tool: dict, message: MessageEnvelope) -> bool:
    """核对已执行的个人查询保留关键信息，旧桌时间不能扩大另查范围。"""
    result = tool["result"]
    requirement = result.get("requirement", {})
    bounds = requirement.get("start_time_range") or {}
    if result.get("lookup_scope") != "personal" or not {"start_at", "end_at"} <= bounds.keys():
        return False
    center = message.sent_at.astimezone(DEFAULT_TZ).replace(hour=19, minute=30, second=0, microsecond=0)
    start = datetime.fromisoformat(bounds["start_at"])
    end = datetime.fromisoformat(bounds["end_at"])
    return (center - timedelta(hours=1) <= start <= center <= end <= center + timedelta(hours=1)
            and requirement.get("game_type") == "hangzhou_mahjong"
            and requirement.get("stake_range") == {"min": 2, "max": 3})


def main() -> int:
    """以新目录启动单个回放。准备档只核对初态，不发模型请求。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("original", *CONTROLS), required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runtime_data/venue_simulation/occupied_seat_replays")
    args = parser.parse_args()
    archive = args.runs_dir / f"{args.case}-{uuid.uuid4().hex[:10]}"
    if args.prepare_only:
        archive.mkdir(parents=True, exist_ok=False)
        source = _source(args.case)
        store = SQLiteAgentStore(archive / "agent.sqlite3")
        with closing(store._connection):
            runtime, _ = build_runtime(store, "mock")
            channel = SandboxChannel(runtime, room_id="venue-group", identities=source.identities,
                                     archive_path=archive / "chat.sqlite3")
            game_id = _seed(store, channel, source)
            report = {"status": "prepared", "run_dir": str(archive), "case": args.case, "game_id": game_id}
        (archive / "report.json").write_text(json.dumps(report, ensure_ascii=False) + "\n", encoding="utf-8")
    else:
        report = _run_venue_replay(lambda: _source(args.case), _execute, archive, kind=f"occupied-seat-{args.case}",
            planner_low=False, clarify_consent=False, review_clarifications=True,
            production_private_aggregation=True, seed_store=_seed)
    print(json.dumps(report, ensure_ascii=False))
    return int(report["status"] not in {"prepared", "passed"})


if __name__ == "__main__":
    raise SystemExit(main())
