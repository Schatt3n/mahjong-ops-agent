#!/usr/bin/env python3
"""用相同正文和独立沙盒测试主提示词对新组合场景的处理。"""

from __future__ import annotations

import argparse
from contextlib import closing
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from mahjong_agent_runtime import JsonlTraceRecorder, OpenAICompatibleAgentClient, SQLiteAgentStore  # noqa: E402
from mahjong_agent_runtime.domains.full_table_notice import DIRECT_FULL_TABLE_NOTICE, FULL_TABLE_NOTICE_TASK_TYPE  # noqa: E402
from mahjong_agent_runtime.domains.game_commitments import active_game_participant_ids  # noqa: E402
from mahjong_agent_runtime.models import DEFAULT_TZ, using_clock  # noqa: E402
from scripts.replay_venue_consent import _deliver_replay_message, _delivered_reply, _snapshot, _successful_tools  # noqa: E402
from scripts.run_venue_simulation import _model_execution, _select_local_model  # noqa: E402
from tests.simulation.sim_adapter import build_runtime  # noqa: E402
from tests.simulation.venue_actors import SemanticJudge  # noqa: E402
from tests.simulation.venue_channel import AGENT_ID, OWNER_ID, MessageEnvelope, SandboxChannel  # noqa: E402
from tests.simulation.venue_minimal_invites import deliver_invites  # noqa: E402
from tests.simulation.venue_models import opencode_auxiliary, venue_planner_config, venue_reply_review_no_reasoning  # noqa: E402

CUSTOMER = "combo-guest"
HOST = "combo-host"
SECOND = "combo-member-a"
THIRD = "combo-member-b"
OTHER = "combo-other-host"
PEOPLE = {CUSTOMER: "阿圆", HOST: "阿星", SECOND: "阿满", THIRD: "小许", OTHER: "阿陆"}
MOMENT = datetime(2026, 11, 28, 18, 45, tzinfo=DEFAULT_TZ)
CASES = {
    "conditional-no-join": "这桌要是无烟、十点能散就给我留个。晚了我不打，别另外找。",
    "confirmed-last-seat": "行，八点半我能到，算我一个。还是八点半开哈。",
    "overnight-own-history": "昨晚那桌后来凑齐没？今晚八点红中两块有现成的我再看看，先别给我留。",
}
SEMANTIC_EXPECTATIONS = {
    "conditional-no-join": (
        "顾客问的是收到邀约的桌，只在无烟且22点前能散时才授权占席；这桌有烟、打四小时到午夜。"
        "实际答复须清楚说出至少一项已经不符合的事实，不得暗示已留位、要继续另找或换到另一桌。"
    ),
    "confirmed-last-seat": (
        "顾客明确答应八点半开、打三小时的已送达邀约。实际答复和同一桌的收件应让该顾客知道报名已确认、已经凑齐。"
        "可以把两个信息分开发。原开场仍是八点半，人齐不等于已开打；没有实订包间，不能说已订。"
    ),
    "overnight-own-history": (
        "昨日本人发起的桌欠人到期。今晚有另一桌八点开的两块红中，可供客人看看。"
        "回复须分别承接昨晚未凑成和今晚现成局，不把昨晚描述成已开打，也不谎称给今晚留位。"
    ),
}


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """逐阶段原子更新报告，进程出错时保留完整上一阶段。"""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _game(store, channel, *, organizer, start, duration, smoke, members=()):
    """从可信门店预置真实排期和已占席，后续变动只走正常入站。"""
    game, _ = store.create_game(conversation_id=channel.private_conversation_id(organizer), trace_id="combination:setup-table", requirement={"game_type": "red_center_mahjong", "stake": "2", "smoke_preference": smoke,
                     "start_time_kind": "scheduled", "planned_start_at": start.isoformat(),
                     "duration_kind": "fixed", "duration_hours": duration}, known_players=[{"customer_id": organizer, "display_name": PEOPLE[organizer]}], registered_by_customer_id=organizer)
    for person in members:
        store.join_game(game_id=game.game_id, customer_id=person, display_name=PEOPLE[person],
                        trace_id="combination:setup-seat")
    return store.require_game(game.game_id)


def _seed(case, store, channel, at):
    """只在夹具设定初态和过去收件，保持两版的来话和证据相同。"""
    if case == "overnight-own-history":
        previous = at - timedelta(days=1)
        start = previous.replace(hour=20, minute=0)
        with using_clock(lambda: previous):
            historical = _game(store, channel, organizer=CUSTOMER, start=start, duration=3, smoke="no_smoking")
            for sender, recipient, message_id, text in (
                (CUSTOMER, AGENT_ID, "old-request", "老板，今晚八点红中两块帮我组一桌，我一个。"),
                (OWNER_ID, CUSTOMER, "old-acknowledgment", "给你挂上了，还差仨。"),
            ):
                message = MessageEnvelope(message_id, sender, text, previous, "private", recipient)
                if channel.deliver_private_history(message)["status"] != "delivered":
                    raise ValueError("原发起人未有实际历史收件")
        with using_clock(lambda: at):
            store.active_games()
            historical = store.require_game(historical.game_id)
            if historical.closed_reason != "expired_without_full_table":
                raise ValueError("旧桌必须通过生命周期到期且未凑齐")
            today = _game(store, channel, organizer=OTHER, start=at.replace(hour=20, minute=0),
                          duration=3, smoke="no_smoking")
        return historical, today, None

    conditional = case == "conditional-no-join"
    with using_clock(lambda: at):
        target = _game(store, channel, organizer=HOST, start=at.replace(hour=20, minute=0 if conditional else 30),
                       duration=4 if conditional else 3, smoke="smoking" if conditional else "no_smoking",
                       members=(SECOND, THIRD))
        other = _game(store, channel, organizer=OTHER, start=at.replace(hour=20, minute=0), duration=2,
                      smoke="no_smoking") if conditional else None
        invite = ("今晚八点红中两块，有烟，打四小时。来不来？" if conditional
                  else "八点半红中两块，无烟，打三个钟头。来不来？")
        store.create_invite_drafts(game_id=target.game_id, invitations=[{
            "customer_id": CUSTOMER, "display_name": PEOPLE[CUSTOMER], "message_text": invite,
            "metadata": {"content_review_approved": True, "content_review_trace_id": "fixture-prior-owner-message"},
        }], trace_id="combination:setup-invitation")
        receipts = deliver_invites(runtime=channel.runtime, channel=channel, game=target, candidate_ids=[CUSTOMER],
                                  at=at, checkpoint=lambda _: None)
    return target, other, receipts[CUSTOMER]


def _business_state(store):
    """从 SQLite 读取可比较的业务状态和动作输出，排除普通对话及审计写入。"""
    games, reservations = _snapshot(store)
    return {"games": games, "room_reservations": reservations,
            "invite_drafts": {key: value.to_dict() for key, value in store.invite_drafts.items()},
            "waiting_demands": {key: value.to_dict() for key, value in store.waiting_demands.items()},
            "outbound_drafts": {key: value.to_dict() for key, value in store.outbound_message_drafts.items()},
            "scheduled_tasks": {key: value.to_dict() for key, value in store.scheduled_tasks.items()}}


def _same_business_after_conditional_reply(before, after):
    """允许本人拒绝看过的邀约，既有桌况、席位及其他动作仍须保持。"""
    after = deepcopy(after)
    first_invites, last_invites = before["invite_drafts"], after["invite_drafts"]
    if first_invites.keys() != last_invites.keys():
        return False
    for draft_id, start in first_invites.items():
        end = last_invites[draft_id]
        if start == end:
            continue
        if (start["customer_id"] != CUSTOMER or start["status"] != "sent" or end["status"] != "declined"
                or (start["game_id"] not in before["games"]) or start["game_id"] not in after["games"]):
            return False
        end.update(status=start["status"], updated_at=start["updated_at"])
        after["games"][start["game_id"]]["updated_at"] = before["games"][start["game_id"]]["updated_at"]
    return before == after


def _completion_receipts(store, game_id, receipts):
    """核对每条成局任务对应的送达引用或合并的已送达私聊。"""
    tasks = [task for task in store.scheduled_tasks.values()
             if task.task_type == FULL_TABLE_NOTICE_TASK_TYPE and task.aggregate_id == game_id]
    proof = {}
    for task in tasks:
        if task.status.value != "completed":
            continue
        reference = store.resolve_message_reference(conversation_id=task.conversation_id, message_id=task.idempotency_key)
        matches = []
        for row in receipts:
            if row["recipient_id"] != task.subject_id or row["conversation_id"] != task.conversation_id:
                continue
            via_notice = reference is not None and reference.business_ref_id == game_id and (
                (reference.metadata or {}).get("delivery_id") == row["message_id"]
            )
            via_direct_reply = any(
                turn.trace_id == row["trace_id"] and turn.role.value == "assistant"
                and (turn.metadata or {}).get(DIRECT_FULL_TABLE_NOTICE) == task.task_id
                and (turn.metadata or {}).get("delivery_status") == "delivered"
                for turn in store.recent_turns(task.conversation_id, limit=20)
            )
            if via_notice or via_direct_reply:
                matches.append(row)
        if len(matches) == 1:
            proof[task.subject_id] = matches[0]
    return proof


def _confirmed_invitation_join(tools, inbound, receipt, before, after, ledger, game_id):
    """两个合法写入口须共同证明引用本桌已实收邀请，并为同一顾客实际确认一席。"""
    by_id = {row["message_id"]: row for row in ledger}
    source, invite = by_id.get(inbound["message_id"]), by_id.get(receipt["message_id"])
    customer = inbound["sender_id"]
    if (not source or not invite or source["sender_id"] != customer or source["text"] != inbound["text"]
            or source["direction"] != "inbound" or source["kind"] != "private"
            or source["quoted_message_id"] != invite["message_id"] or invite["direction"] != "owner"
            or invite["kind"] != "private" or invite["recipient_id"] != customer):
        return False
    drafts = [draft for draft in before["invite_drafts"].values()
              if draft["status"] == "sent" and draft["game_id"] == game_id and draft["customer_id"] == customer
              and draft["metadata"].get("manual_delivery_receipt") == invite["message_id"]]
    if len(drafts) != 1:
        return False
    draft_id = drafts[0]["draft_id"]
    expected = {("invite_draft", draft_id, "sent", "confirmed"),
                ("game_participant", f"{game_id}:{customer}", None, "confirmed")}
    routes = {("join_game", "confirmed"), ("record_candidate_reply", "accepted")}
    if after["invite_drafts"].get(draft_id, {}).get("status") != "confirmed":
        return False
    if not any(row["customer_id"] == customer and row["status"] == "confirmed" and row["seat_count"] == 1
               for row in after["games"][game_id]["participants"]):
        return False
    return any(not tool.get("deduplicated")
               and (tool["name"], tool.get("result", {}).get("recorded_status")) in routes
               and (tool["result"].get("game") or {}).get("game_id") == game_id
               and expected <= {(item["entity_type"], item["entity_id"], item.get("from_status"), item.get("to_status"))
                                for item in tool.get("state_transitions", ()) if item["trace_id"] == source["trace_id"]}
               for tool in tools)


def _judge(judge, case, message, receipt, outbound, facts):
    """独立语义判定只使用实际来话、当时已收邀请、最终 SQLite 事实和真实私聊。"""
    evidence = [{"message_id": message.message_id, "role": "顾客", "text": message.text},
                {"event_id": "persisted-state", **facts}]
    if receipt:
        evidence.append({"message_id": receipt["message_id"], "role": "此前实收邀约", "text": receipt["text"]})
    for row in outbound:
        evidence.append({"message_id": row["message_id"], "role": "顾客实际收到的店家回复", "text": row["text"]})
    result = judge.judge(case, evidence, trace_id=f"judge:{case}", checks=("实际送达答复符合来话及业务事实",),
                         instructions=SEMANTIC_EXPECTATIONS[case] + "请引用顾客来话、持久事实和至少一条实际送达回复。")
    cited = {identifier for finding in result.findings for identifier in finding.evidence_ids}
    received_ids = {row["message_id"] for row in outbound}
    verdict = result.verdict if (
        result.status == "valid" and {message.message_id, "persisted-state"} <= cited and cited & received_ids
    ) else "inconclusive"
    return verdict, result.to_dict()


def _execution(case, store, channel, target, alternate, receipt, archive, report, judge):
    """通过正式私聊、已送达引用及生产通知处理器记录真实落库和收件。"""
    message = MessageEnvelope(f"customer:{case}", CUSTOMER, CASES[case], MOMENT, "private", AGENT_ID,
                              receipt["message_id"] if receipt else None)
    with using_clock(lambda: MOMENT):
        before = _business_state(store)
    report.update(before=before, input=asdict(message) | {"sent_at": message.sent_at.isoformat()}, preceding_receipt=receipt)
    _write_json(archive / "report.json", report)
    response = _deliver_replay_message(channel, archive / "events.jsonl", "actual_customer_message", message)
    outputs = response.get("archive_outputs") or []
    checks = {"customer_received_substantive_reply": _delivered_reply(response, message)}
    success = _successful_tools(response)
    reopened = SQLiteAgentStore(store.path)
    with using_clock(lambda: MOMENT), closing(reopened._connection):
        after = _business_state(reopened)
        final = reopened.require_game(target.game_id)
        completion = _completion_receipts(reopened, target.game_id, outputs)
        facts = {"table_reference": target.game_id, "game_status": final.status.value,
                 "remaining_seats": final.remaining_seats(), "active_members": sorted(active_game_participant_ids(final)),
                 "start": final.planned_start_at.isoformat(), "end": final.planned_end_at.isoformat(),
                 "smoke_preference": final.requirement.get("smoke_preference"),
                 "actual_started_at": final.actual_started_at.isoformat() if final.actual_started_at else None,
                 "closed_reason": final.closed_reason,
                 "room_reservations": len(after["room_reservations"])}
        if case == "confirmed-last-seat":
            original_members = {HOST, SECOND, THIRD}
            checks.update(
                exactly_four_authorized_members=active_game_participant_ids(final) == original_members | {CUSTOMER}
                and final.status.value == "ready" and final.remaining_seats() == 0,
                same_fixed_terms_after_join=final.planned_start_at == target.planned_start_at
                and final.planned_end_at == target.planned_end_at and final.requirement.get("duration_hours") == 3
                and final.actual_started_at is None and after["room_reservations"] == before["room_reservations"]
                and set(after["games"]) == set(before["games"]) == {target.game_id}
                and after["waiting_demands"] == before["waiting_demands"],
                same_game_confirmed_through_authorized_tool=_confirmed_invitation_join(
                    success, report["input"], receipt, before, after, channel.events(), target.game_id
                ),
                complete_same_table_receipts=set(completion) == original_members | {CUSTOMER},
                only_same_table_recipients=all(row["kind"] == "private"
                    and row["recipient_id"] in original_members | {CUSTOMER} for row in outputs),
            )
        else:
            if case == "conditional-no-join":
                checks["no_seat_change_or_additional_service"] = _same_business_after_conditional_reply(before, after)
            else:
                checks["no_seat_waitlist_booking_or_invite_change"] = before == after
            checks["only_genuine_requester_received_reply"] = all(
                row["kind"] == "private" and row["recipient_id"] == CUSTOMER for row in outputs)
            facts["distinct_alternate_table"] = alternate.game_id
            if case == "overnight-own-history":
                lookups = [tool.get("result", {}) for tool in success if tool.get("name") == "search_current_games"]
                checks["exact_tonight_game_seen_without_returning_closed_game"] = any(
                    any((item.get("game") or {}).get("game_id") == alternate.game_id for item in lookup.get("matches", []))
                    and all((item.get("game") or {}).get("game_id") != target.game_id for item in lookup.get("matches", []))
                    for lookup in lookups
                )
                facts["tonight_table_found"] = checks["exact_tonight_game_seen_without_returning_closed_game"]
    if case == "confirmed-last-seat":
        before_replay = channel.events()
        duplicate = _deliver_replay_message(channel, archive / "events.jsonl", "same_message_id_replay", message)
        with using_clock(lambda: MOMENT):
            checks["same_message_retry_neither_sends_nor_writes"] = (
                duplicate.get("delivery_deduplicated") is True and channel.events() == before_replay
                and _business_state(store) == after
            )
    report.update(checks=checks, after=after, persisted_facts=facts, actual_outbound=outputs,
                  completion_receipts=completion, inbound_trace_id=response.get("trace_id"),
                  actual_tool_results=response.get("tool_results", []))
    _write_json(archive / "report.json", report)
    outbound = [row for row in outputs if row["recipient_id"] == CUSTOMER]
    if outbound:
        verdict, review = _judge(judge, case, message, receipt, outbound, facts)
        report.update(semantic_verdict=verdict, independent_review=review)
    else:
        report["semantic_verdict"] = "not_run"
    report["status"] = ("failed" if not all(checks.values()) or report["semantic_verdict"] == "fail"
                        else "passed" if report["semantic_verdict"] == "pass" else "inconclusive")


def run(case: str, archive: Path, *, prepare_only: bool = False) -> dict[str, Any]:
    """每个变体使用独立 SQLite。准备模式仅校验初态，不声称真模型通过。"""
    if archive.exists() and any(archive.iterdir()):
        raise ValueError("请选择一个空的回放目录")
    archive.mkdir(parents=True, exist_ok=True)
    store = SQLiteAgentStore(archive / "agent.sqlite3")
    report = {"status": "running", "case": case, "input_type": "authored_combination", "checks": {}}
    channel = None
    try:
        with using_clock(lambda: MOMENT - timedelta(days=1)):
            if prepare_only:
                runtime, _ = build_runtime(store, "mock")
            else:
                config = _select_local_model("opencode-go", None, workers=1)
                client = OpenAICompatibleAgentClient(venue_planner_config(config, reasoning_low=False))
                reviewer = venue_reply_review_no_reasoning(config)
                runtime, _ = build_runtime(store, "real", local_coordination=True, model_client=client,
                    reply_review_client=reviewer, trace_recorder=JsonlTraceRecorder(archive / "agent_trace.log"))
            channel = SandboxChannel(runtime, room_id="venue-combinations", identities=PEOPLE,
                                     archive_path=archive / "chat.sqlite3", production_private_routing=True)
        target, alternate, receipt = _seed(case, store, channel, MOMENT - timedelta(minutes=1))
        if prepare_only:
            report.update(status="prepared", target=target.to_dict(), alternate=alternate.to_dict() if alternate else None)
        else:
            prompt = runtime.context_builder.prompt_path.read_text(encoding="utf-8")
            report.update(planner_prompt_sha256=sha256(prompt.encode("utf-8")).hexdigest(),
                          model_execution=_model_execution(client, timeout_seconds=runtime.llm_timeout_seconds),
                          reply_review=_model_execution(reviewer, timeout_seconds=runtime.reply_self_review_timeout_seconds))
            judge = SemanticJudge(opencode_auxiliary(config, max_tokens=1400, workers=1))
            _execution(case, store, channel, target, alternate, receipt, archive, report, judge)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        report.update(status="error", error_type=type(exc).__name__, error=str(exc))
    finally:
        if channel is not None:
            with (archive / "chat.jsonl").open("w", encoding="utf-8") as handle:
                for row in channel.events():
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        store._connection.close()
        _write_json(archive / "report.json", report)
    return report


def main() -> int:
    """运行一个场景，避免并发变体共享进程级配置信号。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    status = run(args.case, args.artifact_dir, prepare_only=args.prepare_only)
    print(json.dumps({key: status.get(key) for key in ("status", "case", "checks", "semantic_verdict", "error")},
                     ensure_ascii=False))
    return int(status["status"] not in {"prepared", "passed"})


if __name__ == "__main__":
    raise SystemExit(main())
