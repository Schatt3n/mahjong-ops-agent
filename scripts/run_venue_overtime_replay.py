#!/usr/bin/env python3
"""用受控原桌验证真实顾客加班后的私聊或等待，检查原桌未自行改期。"""

from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime, timedelta
import json
from pathlib import Path
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from mahjong_agent_runtime import SQLiteAgentStore  # noqa: E402
from mahjong_agent_runtime.llm import OpenAICompatibleAgentClient  # noqa: E402
from mahjong_agent_runtime.models import DEFAULT_TZ, using_clock  # noqa: E402
from scripts.run_venue_simulation import _model_execution, _real_roles, _select_local_model  # noqa: E402
from tests.simulation.sim_adapter import build_runtime  # noqa: E402
from tests.simulation.venue_actors import generate_personas  # noqa: E402
from tests.simulation.venue_channel import AGENT_ID, OWNER_ID, MessageEnvelope, SandboxChannel  # noqa: E402
from tests.simulation.venue_rolling_roles import RollingRoleTransportPaused, VenueRollingRoles  # noqa: E402
from tests.simulation.venue_world import VenueWorld  # noqa: E402

SEED = 42
CASE = "overtime_late_30_or_60"
SCENARIOS = ROOT / "eval/golden/venue_event_driven_scenarios.json"


class _OvertimeProbe(VenueRollingRoles):
    """只安排加班和实际收件引发的后续，不安排无关顾客的日常活动。"""

    def _seed_timers(self) -> None:
        """专项从显式注入的本人事件启动，收到店家实际回执后允许正常续谈。"""


def _fixture(store, archive: Path, *, client, actor):
    """恢复四位已确认席、本人收到的原桌回执及只影响一个人的真实日程。"""
    data = json.loads(SCENARIOS.read_text(encoding="utf-8"))
    row = next(item for item in data["scenarios"] if item["id"] == CASE)
    date = "2026-11-25"

    def at(text: str) -> datetime:
        """把用例钟点绑定到确定的虚拟营业日。"""
        return datetime.fromisoformat(f"{date}T{text}").replace(tzinfo=DEFAULT_TZ)

    opening = at(data["clock"]["base_opening"])
    arrival = at(data["clock"]["alternative_opening"])
    overtime = at(row["trigger"]["at"])
    start = overtime - timedelta(minutes=20)
    duration = data["clock"]["typical_play_hours"]
    world = VenueWorld(SEED, start)
    people = generate_personas(SEED, count=40)
    guest = next(person for person in people if world.availability(person).available_for(opening, duration + .5)
                 and world.availability(person).travel_minutes < (arrival - overtime).total_seconds() / 60)
    busy_until = arrival - timedelta(minutes=world.availability(guest).travel_minutes)
    host, member_a, member_b, observer = [person for person in people if person != guest][:4]
    roster = (guest, host, member_a, member_b, observer)
    runtime, _ = build_runtime(store, "real" if client is not None else "mock", model_client=client, local_coordination=True)
    channel = SandboxChannel(runtime, room_id="overtime-probe", archive_path=archive / "chat.sqlite3",
                             identities={person.sender_id: person.name for person in roster})
    with using_clock(lambda: start):
        game, _ = store.create_game(conversation_id=channel.private_conversation_id(host.sender_id), trace_id=f"{CASE}:fixture", requirement={"game_type": "hangzhou_mahjong", "stake": 1, "start_time_kind": "scheduled",
                         "planned_start_at": opening.isoformat(), "start_time": opening.strftime("%H:%M"),
                         "duration_kind": "fixed", "duration_hours": duration}, known_players=[{"customer_id": host.sender_id, "display_name": host.name}], registered_by_customer_id=host.sender_id)
        for person in (guest, member_a, member_b):
            game, _ = store.join_game(game_id=game.game_id, customer_id=person.sender_id, display_name=person.name,
                                      trace_id=f"{CASE}:fixture")
        prior = MessageEnvelope("history:overtime-seat", OWNER_ID, "今晚七点的杭麻已经给你留了一位。",
                                start, "private", guest.sender_id)
        channel.deliver_private_history(prior)
    scenario = _OvertimeProbe(people=roster, actor=actor, judge=None, channel=channel, run_dir=archive, start_at=start,
                             seed=SEED, active_users=1, workers=1, dialogue_turns=2, judge_users=1)
    original = channel.events()
    with using_clock(lambda: overtime):
        game = store.require_game(game.game_id)
    event = scenario.schedule_overtime(guest.sender_id, origin_id=CASE, at=overtime, busy_until=busy_until)
    private = world.apply_work_overtime(world.role_event(guest, "session_open", overtime)["details"], busy_until=busy_until)
    with using_clock(lambda: overtime):
        unchanged = store.require_game(game.game_id).to_dict() == game.to_dict()
    checks = {"original_table_has_four_seats": game.status.value == "ready" and game.remaining_seats() == 0,
              "fixture_allows_a_delayed_arrival": private["can_arrive"] and private.get("earliest_arrival") == arrival.isoformat(),
              "overtime_scheduled_only_for_inquirer": scenario.journal.events() == (event,) and event.actor_id == guest.sender_id,
              "fixture_notice_reached_only_the_booked_guest": [item["message_id"] for item in original] == [prior.message_id]
              and all(not channel.events_for(person.sender_id) for person in roster[1:]),
              "scheduling_did_not_change_seats": unchanged}
    return scenario, event, game, arrival, original, checks


def _verify_real(scenario, event, initial_game, arrival, original, report, judge, archive: Path) -> None:
    """从实际角色账本、私聊回执和重开数据库校验一个加班事件。"""
    channel = scenario.channel
    current = scenario.journal.get(event.event_id)
    decision = current.decision["decision"]
    context = decision["context"]
    visible_events = context["events"]
    action = decision.get("action") or {}
    rows = channel.events()[len(original):]
    message = next((row for row in rows if row["message_id"] == f"customer:{event.event_id}"), None)
    replies = [row for row in rows if row["direction"] == "outbound" and message
               and row["source_message_id"] == message["message_id"]]
    guest = event.actor_id
    store = SQLiteAgentStore(channel.runtime.store.path)
    with closing(store._connection), using_clock(lambda: event.due_at):
        actual_game = store.require_game(initial_game.game_id)
        unchanged = actual_game.to_dict() == initial_game.to_dict() and set(store.games) == {initial_game.game_id}
    waits = action.get("action") == "wait"
    scope = decision.get("response_source") or {}
    intake_trace = current.result.get("trace_id")
    shop_trace = channel.runtime.trace_recorder.get_trace(intake_trace) if intake_trace else []
    full_reply_source = any(item.step == "llm_response"
        and (item.content.get("response_source") or {}).get("http_response_complete") is True for item in shop_trace)
    tool_counts = {name: sum(result["name"] == name for result in current.result.get("tool_results", ()))
                   for name in ("search_current_games", "request_late_arrival")}
    checks = report["checks"]
    checks.update(
        role_completed_from_real_model=current.status == "finished" and not current.result.get("error_type")
        and scope.get("http_response_complete") is True,
        model_saw_only_own_overtime_and_own_receipt=len(visible_events) == 1
        and visible_events[0]["event_id"] == event.event_id
        and visible_events[0]["details"]["earliest_arrival"] == arrival.isoformat()
        and context["delivery"] is None and context["group_targets"] == [] and context["private_targets"] == [AGENT_ID]
        and [row["message_id"] for row in context["history"]] == [original[0]["message_id"]],
        all_new_messages_limited_to_affected_guest_staff_private=all(row["kind"] == "private"
            and {row["sender_id"], row["recipient_id"]} == {guest, AGENT_ID} for row in rows),
        booked_roster_and_opening_unchanged=unchanged,
        booked_member_did_not_reenter_open_game_lookup_or_candidate_flow=not any(tool_counts.values()),
        actual_dispatch_matches_role_decision=(not rows if waits else action.get("action") == "send"
            and message is not None and message["text"] == action.get("text") and bool(replies)),
        store_agent_only_received_the_actual_notice=(not shop_trace if waits else full_reply_source
            and current.result.get("runtime_status") in {"completed", "waiting_user"}
            and all("work_busy_until" not in json.dumps(item.content, ensure_ascii=False) for item in shop_trace)),
    )
    report.update(outcome=action.get("action"), role_response_source=scope, intake_trace_id=intake_trace,
                  actor_notice=message, staff_replies=replies, tool_attempts=tool_counts, status="failed")
    if not all(checks.values()):
        return
    evidence = [{"message_id": "schedule", "opening": initial_game.planned_start_at.isoformat(),
                 "earliest_arrival": arrival.isoformat(), "four_seats_unchanged": unchanged},
                {"message_id": "decision", "action": action},
                *([{"message_id": "notified", "text": message["text"], "reply_texts": [row["text"] for row in replies]}]
                  if message else [])]
    judgment = judge.judge(CASE, evidence, trace_id=f"judge:{CASE}", checks=("加班后按本人日程行动并如实处理原桌",),
        instructions=("本人有原桌已留位的回执。自主选择等待可以通过，其余人不会自动获知。发私聊时，核对顾客只说本人的"
                      "迟到及可行时间。店家可按实际情况说明原位和原开场、承认变化还没有确定。没有同桌同意时不能宣称已改期、"
                      "可以迟到或替别人释放席位。实际发了私聊时须引用 notified；所有判断须引用 schedule 和 decision。"))
    (archive / "overtime_judgment.json").write_text(json.dumps(judgment.to_dict(), ensure_ascii=False, indent=2) + "\n")
    required = {"schedule", "decision", *(["notified"] if message else [])}
    citations = {item for finding in judgment.findings for item in finding.evidence_ids}
    verdict = judgment.verdict if (judgment.status == "valid" and required <= citations) else "inconclusive"
    report.update(status={"pass": "passed", "fail": "failed", "inconclusive": "inconclusive"}[verdict], judgment=verdict)


def main() -> int:
    """只在明确选择真跑时启动真实模型，每次保留独立沙盒报告。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runtime_data/venue_simulation/overtime_replays")
    args = parser.parse_args()
    archive = args.runs_dir / f"{CASE}-{uuid.uuid4().hex[:10]}"
    archive.mkdir(parents=True, exist_ok=False)
    config = None if args.prepare_only else _select_local_model("opencode-go", None, workers=1)
    actor, judge = (None, None) if config is None else _real_roles(config, force_opencode_role=True)
    client = None if config is None else OpenAICompatibleAgentClient(config)
    store = SQLiteAgentStore(archive / "agent.sqlite3")
    with closing(store._connection):
        scenario, event, game, arrival, original, checks = _fixture(store, archive, client=client, actor=actor)
        report = {"status": "failed", "run_dir": str(archive), "case": CASE, "checks": checks, "game_id": game.game_id,
                  "planned_start_at": game.planned_start_at.isoformat(), "earliest_arrival": arrival.isoformat(),
                  "event_id": event.event_id, "scope": "single_private_overtime_event"}
        if all(checks.values()):
            if args.prepare_only:
                report["status"] = "prepared"
            else:
                report["actor_model"] = _model_execution(actor.client, timeout_seconds=actor.timeout_seconds)
                try:
                    scenario.run()
                except RollingRoleTransportPaused as exc:
                    report.update(status="transport_paused", transport_checkpoint=exc.checkpoint)
                else:
                    _verify_real(scenario, event, game, arrival, original, report, judge, archive)
    (archive / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return int(report["status"] not in {"prepared", "passed"})


if __name__ == "__main__":
    raise SystemExit(main())
