"""小型真模型仿真。有人因时长拒绝后，在同一局补最后一席。"""

from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import replace
from datetime import datetime, timedelta
import json
from pathlib import Path
from shutil import copyfile
import sqlite3

from mahjong_agent_runtime import JsonlTraceRecorder, SQLiteAgentStore
from mahjong_agent_runtime.domains.game_commitments import active_game_participant_ids
from mahjong_agent_runtime.llm import OpenAICompatibleAgentClient
from mahjong_agent_runtime.models import DEFAULT_TZ, using_clock
from scripts.run_venue_simulation import _real_roles, _select_local_model
from tests.simulation.sim_adapter import build_runtime
from tests.simulation.venue_actors import ActorContext, generate_personas
from tests.simulation.venue_channel import AGENT_ID, MessageEnvelope, SandboxChannel
from tests.simulation.venue_minimal_invites import deliver_invites
from tests.simulation.venue_models import venue_reply_review_no_reasoning


def run(archive: Path, *, continue_from: Path | None = None) -> bool:
    """原有三席与原邀约是前置夹具，拒绝、续招、补席均走消息正式入口。"""
    if archive.exists() and any(archive.iterdir()):
        raise ValueError("请选择一个新的归档目录")
    archive.mkdir(parents=True, exist_ok=True)
    at = datetime(2026, 12, 1, 19, 0, tzinfo=DEFAULT_TZ)
    start = at.replace(hour=20)
    people = {}
    for i, base in enumerate(generate_personas(69012, count=5), 1):
        person = replace(base, name=f"顾客{i}", preferred_game="杭州麻将", stake_min=1, stake_max=1,
                         smoking="non_smoking", available_periods=("晚上",), relationships=(),
                         temperament=replace(base.temperament, purpose="find_table", preferred_duration_hours=2 if i == 4 else 3))
        people[person.sender_id] = person
    organizer, first, second, decline, replacement = people
    original_members = {organizer, first, second}
    report = {"scenario": "decline_duration_and_recruit_replacement", "status": "running",
              "fixture": "原有三席及向首位候选发出的原始邀约为前置状态",
              "role_decisions": [], "owner_turns": []}
    if continue_from is not None:
        previous = json.loads((continue_from / "report.json").read_text(encoding="utf-8"))
        if (previous["scenario"] != report["scenario"] or previous["status"] != "failed"
                or previous.get("ready_draft_recipients") != [replacement]
                or set(previous.get("replacement_invite", {})) != {replacement}
                or previous["owner_turns"][-1]["uid"] != replacement):
            raise ValueError("续演须来自本场已送达补位邀约且有本人私聊的终止归档")
        for name in ("agent.sqlite3", "chat.sqlite3"):
            with closing(sqlite3.connect((continue_from / name).resolve().as_uri() + "?mode=ro", uri=True)) as src:
                with closing(sqlite3.connect(archive / name)) as dst:
                    src.backup(dst)
        copyfile(continue_from / "agent_trace.jsonl", archive / "agent_trace.jsonl")
        report = {**previous, "status": "running", "continued_from": continue_from.name}
        for field in ("error", "failed_at", "final_games"):
            report.pop(field, None)
    config = _select_local_model("opencode-go", None, workers=2)
    store = SQLiteAgentStore(archive / "agent.sqlite3")
    runtime, _ = build_runtime(store, "real", local_coordination=True,
        model_client=OpenAICompatibleAgentClient(config), reply_review_client=venue_reply_review_no_reasoning(config),
        trace_recorder=JsonlTraceRecorder(archive / "agent_trace.jsonl"))
    actor, _ = _real_roles(config, force_opencode_role=True)
    channel = SandboxChannel(runtime, room_id="duration-replacement-lobby", archive_path=archive / "chat.sqlite3",
        identities={uid: person.name for uid, person in people.items()}, production_private_routing=True)

    def save(stage, **updates):
        """每次提交后保存当前实际状态和消息，保留诊断路径。"""
        report.update(updates, stage=stage, messages=channel.events())
        temporary = archive / "report.json.tmp"
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(archive / "report.json")
        print(stage, flush=True)

    def send(uid, step, intent, receipt=None):
        """定向唤醒实收消息的本人，按模型原样发送，绑定该次收发链路。"""
        stamp = at + timedelta(minutes=step)
        trace = f"duration-replacement:{step}:{uid}"
        history = channel.events_for(uid)
        event = {"kind": "delivered" if receipt else "activity", "event_id": trace, "at": stamp.isoformat(),
                 "visible_to": [uid], "details": {"case_intent": intent}}
        if receipt:
            assert any(r["message_id"] == receipt["message_id"] and r["recipient_id"] == uid
                       and r["text"] == receipt["text"] for r in history)
            event["caused_by"] = receipt["message_id"]
        with using_clock(lambda: stamp):
            choice = actor.decide(ActorContext(people[uid], stamp.isoformat(), history=history, events=[event]), trace_id=trace)
            report["role_decisions"].append(choice.to_dict())
            action = choice.action
            if ((choice.source, choice.status) != ("model", "valid") or not action
                    or (choice.response_source or {}).get("http_response_complete") is not True
                    or (action.action, action.kind, action.recipient_id) != ("send", "private", AGENT_ID)):
                raise ValueError(f"{uid} 未产生真实私聊决定")
            save("owner_processing", last_customer={"uid": uid, "text": action.text})
            envelope = MessageEnvelope(trace, uid, action.text, stamp, "private", AGENT_ID, action.quote_message_id)
            response = channel.send(envelope)
        report["owner_turns"].append({"uid": uid, "message_id": envelope.message_id, "response": response})
        save("private_delivered")
        return [r for r in channel.events_for(uid) if r["sender_id"] == AGENT_ID and r["source_message_id"] == trace]

    def check_game(members):
        """用权威状态核对原局实际占席与原时间、时长、玩法、档位、烟况。"""
        current = store.require_game(game.game_id)
        conditions = current.requirement
        if (set(store.games) != {game.game_id} or current.planned_start_at != start
                or current.planned_end_at != start + timedelta(hours=3) or conditions.get("duration_hours") != 3
                or conditions.get("game_type") != "hangzhou_mahjong" or conditions.get("base_stake") != 1
                or conditions.get("smoke_preference") != "no_smoking" or active_game_participant_ids(current) != members):
            raise ValueError("同局条件或应保留的具名席位发生变化")
        return current

    def align_replacement(receipt, *, first_step, declined_id):
        """保留问条件与报名两种动作，直到收到本人获邀后的明确报名。"""
        for step in range(first_step, first_step + 3):
            replies = send(replacement, step, "你今晚8点能开，杭麻1块无烟能打3小时。只按你看到的实际对话判断。"
                           "条件说清且合适可以明确请老板算你一个，条件未清楚再口语问一项。", receipt)
            live = store.require_game(game.game_id)
            if replacement in active_game_participant_ids(live):
                current = check_game(original_members | {replacement})
                if current.status.value == "ready" and replies and store.invite_drafts[declined_id].status.value == "declined":
                    return current
                break
            check_game(original_members)
            if not replies:
                break
            receipt = replies[-1]
        raise ValueError("补位顾客在实际往来后仍未完成同局报名")

    try:
        if continue_from is not None:
            game, = store.games.values()
            check_game(original_members)
            prior = report["owner_turns"][-1]["message_id"]
            received = [r for r in channel.events_for(replacement)
                        if r["sender_id"] == AGENT_ID and r["source_message_id"] == prior]
            if not received:
                raise ValueError("续演找不到本人针对上一条来话实际收到的回复")
            elapsed = datetime.fromisoformat(received[-1]["sent_at"]) - at
            current = align_replacement(received[-1], first_step=int(elapsed.total_seconds() // 60) + 1,
                                        declined_id=report["original_invite_after_reply"]["draft_id"])
            save("passed", status="passed", final_game=current.to_dict())
            return True
        with using_clock(lambda: at):
            for uid in (decline, replacement):
                store.upsert_customer(replace(store.customers[uid], preferred_games=["hangzhou_mahjong"],
                    preferred_stakes=["1"], smoke_preference="no_smoking", preferred_time_tags=["晚上"]))
            game, _ = store.create_game(conversation_id=channel.private_conversation_id(organizer),
                organizer_id=organizer, organizer_name=people[organizer].name, known_players=[],
                requirement={"game_type": "hangzhou_mahjong", "stake": 1, "smoke_preference": "no_smoking",
                             "planned_start_at": start.isoformat(), "start_time_kind": "scheduled", "duration_hours": 3},
                trace_id="fixture-existing-table")
            for uid in (first, second):
                store.join_game(game_id=game.game_id, customer_id=uid, display_name=people[uid].name, trace_id="fixture-existing-seat")
            drafts, _ = store.create_invite_drafts(game_id=game.game_id, invitations=[{
                "customer_id": decline, "display_name": people[decline].name,
                "message_text": "今晚8点，杭麻1块，无烟，打3小时。打吗？",
                "metadata": {"content_review_approved": True, "content_review_trace_id": "fixture-initial-invitation"},
            }], trace_id="fixture-initial-invitation")
        save("fixture_ready", original_game=check_game(original_members).to_dict())
        initial = deliver_invites(runtime=runtime, channel=channel, game=game, candidate_ids=[decline], at=at,
                                  checkpoint=lambda receipts: save("original_invite_delivered", original_invites=receipts))
        received_reply = send(decline, 1, "你今天只能打两小时，三小时去不了。这次不打这桌，也不需要店家帮你另外找。"
                              "收到店家的实际邀约后，像平时一样简短回复。", initial[decline])
        outcome = store.invite_drafts[drafts[0].draft_id]
        if outcome.status.value != "declined" or not received_reply:
            raise ValueError("实际来话后没记下拒绝或顾客未收到回复")
        save("decline_recorded_original_seats_kept", game_after_decline=check_game(original_members).to_dict(),
             original_invite_after_reply=outcome.to_dict())

        send(organizer, 3, "你之前和老板约了今晚8点杭麻1块、无烟、3小时，已经有你和另外两个人。"
             "你还在等凑齐。现在请老板查一下进度，如果还缺人就帮你再约一位。你不知道老板与别人私聊说了什么。")
        ready_drafts = {d.customer_id for d in store.invite_drafts.values()
                        if d.game_id == game.game_id and d.status.value == "pending_approval"
                        and d.metadata.get("content_review_approved") is True}
        save("replacement_search_checked", ready_draft_recipients=sorted(ready_drafts))
        if ready_drafts != {replacement}:
            raise ValueError("续招没有生成唯一合适的补位邀约，或又邀约了已经拒绝的人")
        offers = deliver_invites(runtime=runtime, channel=channel, game=game, candidate_ids=[replacement],
            at=at + timedelta(minutes=4), checkpoint=lambda receipts: save("replacement_invited", replacement_invite=receipts))
        current = align_replacement(offers[replacement], first_step=5, declined_id=drafts[0].draft_id)
    except Exception as exc:
        save("failed", status="failed", failed_at=report.get("stage"), error=str(exc),
             final_games=[game.to_dict() for game in store.games.values()])
        return False
    save("passed", status="passed", final_game=current.to_dict())
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--continue-from", type=Path, help="从已投递的补位对话续演到报名，旧归档保持原状")
    args = parser.parse_args()
    raise SystemExit(0 if run(args.archive, continue_from=args.continue_from) else 1)
