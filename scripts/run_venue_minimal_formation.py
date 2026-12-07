"""从空白业务库验证一桌四人组局，验收到小群确认结束。"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timedelta
import json
from pathlib import Path

from mahjong_agent_runtime import JsonlTraceRecorder, SQLiteAgentStore
from mahjong_agent_runtime.domains.game_commitments import active_game_participant_ids
from mahjong_agent_runtime.domains.stake_values import stake_options
from mahjong_agent_runtime.llm import OpenAICompatibleAgentClient
from mahjong_agent_runtime.models import DEFAULT_TZ, using_clock
from scripts.run_venue_simulation import _real_roles, _select_local_model
from tests.simulation.sim_adapter import build_runtime
from tests.simulation.venue_actors import ActorContext, generate_personas
from tests.simulation.venue_channel import AGENT_ID, MessageEnvelope, SandboxChannel
from tests.simulation.venue_models import venue_reply_review_no_reasoning


def run(archive: Path) -> dict:
    """用正常渠道收发，逐阶段保存真实回执、角色决策及业务快照。"""
    if archive.exists() and any(archive.iterdir()):
        raise ValueError("请选择新的归档目录")
    archive.mkdir(parents=True, exist_ok=True)
    at = datetime(2026, 11, 28, 18, 30, tzinfo=DEFAULT_TZ)
    start = at.replace(hour=20, minute=0)
    terms = {"game_type": "杭麻", "stake": 1, "smoke": "无烟", "start_time": start.isoformat(),
             "duration_hours": 3}
    people = {}
    for index, base in enumerate(generate_personas(69012, count=4), 1):
        person = replace(base, name=f"顾客{index}", preferred_game="杭州麻将", stake_min=1, stake_max=1,
                         smoking="non_smoking", available_periods=("晚上",), relationships=(),
                         temperament=replace(base.temperament, purpose="find_table", preferred_duration_hours=3,
                             opening_disclosure="main_need_first" if index == 1 else "key_conditions_when_useful"))
        people[person.sender_id] = person
    organizer, *candidates = people
    report = {"status": "running", "stage": "initializing", "terms": terms,
              "organizer": organizer, "candidates": candidates, "role_decisions": [], "private_turns": []}

    def save(stage: str, **details):
        """以原子替换保存完整进度，运行中也能读取最近一条已完成证据。"""
        report.update(stage=stage, **details)
        temporary = archive / "report.json.tmp"
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(archive / "report.json")
        print(stage, flush=True)

    def tick():
        """用逻辑时钟向前推进，保持因果顺序且无需等待现实开场。"""
        nonlocal at
        at += timedelta(seconds=20)
        if at >= start:
            raise ValueError("私聊协商超出场景的开场时间")
        return at

    def decide(uid, stamp, *, receipt=None, intent, constraints=None):
        """用 UID 的本人可见历史和触发回执唤醒该顾客。"""
        history = channel.events_for(uid)
        if receipt is not None and not any(item["message_id"] == receipt["message_id"]
                                           and item["recipient_id"] == uid and item["text"] == receipt["text"]
                                           for item in history):
            raise ValueError("模拟顾客的唤醒缺少本人实收消息")
        trace = f"role:{uid}:{stamp.isoformat()}"
        details = {"case_intent": intent, **(constraints or {})}
        event = {"kind": "delivered" if receipt else "need", "event_id": trace, "at": stamp.isoformat(),
                 "visible_to": [uid], "details": details}
        if receipt:
            event["caused_by"] = receipt["message_id"]
        context = ActorContext(people[uid], stamp.isoformat(), history=history, events=[event])
        with using_clock(lambda: stamp):
            return actor.decide(context, trace_id=trace)

    def send(uid, stamp, decision):
        """保留模型原话，经私聊的正式入口执行并查验实际收件。"""
        report["role_decisions"].append(decision.to_dict())
        action = decision.action
        if ((decision.source, decision.status) != ("model", "valid") or not action
                or (decision.response_source or {}).get("http_response_complete") is not True
                or (action.action, action.kind, action.recipient_id) != ("send", "private", AGENT_ID)):
            save("customer_did_not_send", stalled_uid=uid)
            return None
        message = MessageEnvelope(f"message:{decision.trace_id}", uid, action.text, stamp, "private",
                                  AGENT_ID, action.quote_message_id)
        save("owner_processing", current_income={"uid": uid, "text": action.text, "message_id": message.message_id})
        with using_clock(lambda: stamp):
            response = channel.send(message)
        history = channel.events_for(uid)
        if not any(row["message_id"] == message.message_id and row["text"] == message.text for row in history):
            raise ValueError("顾客模型正文和实际入站不一致")
        replies = [row for row in history if row["sender_id"] == AGENT_ID and row["recipient_id"] == uid
                   and row["source_message_id"] == message.message_id]
        report["private_turns"].append({"uid": uid, "message_id": message.message_id, "response": response,
                                        "receipt_ids": [row["message_id"] for row in replies]})
        save("private_turn_received")
        return replies[-1] if replies else None

    def check_game(game, participants):
        """逐阶段用同一权威局验证精确的五项条件和占席。"""
        requirement = game.requirement
        if (set(store.games) != {game.game_id} or requirement.get("game_type") != "hangzhou_mahjong"
                or set(stake_options(requirement)) != {(1, 1, None)}
                or requirement.get("smoke_preference") != "no_smoking"
                or game.planned_start_at != start or requirement.get("duration_hours") != 3
                or game.planned_end_at != start + timedelta(hours=3)
                or active_game_participant_ids(game) != set(participants)
                or game.seat_summary()["remaining_seats"] != 4 - len(participants)):
            raise ValueError("实际局况的五项条件或席位与本阶段不一致")

    store = SQLiteAgentStore(archive / "agent.sqlite3")
    config = _select_local_model("opencode-go", None, workers=4)
    runtime, _ = build_runtime(store, "real", local_coordination=True,
        model_client=OpenAICompatibleAgentClient(config), reply_review_client=venue_reply_review_no_reasoning(config),
        trace_recorder=JsonlTraceRecorder(archive / "agent_trace.jsonl"))
    with using_clock(lambda: at):
        channel = SandboxChannel(runtime, room_id="venue-minimal-lobby", archive_path=archive / "chat.sqlite3",
            identities={uid: person.name for uid, person in people.items()}, production_private_routing=True)
        # 只提供店家平时合法掌握的候选偏好。每人的当天计划与回复由其模型自行掌握。
        for uid in candidates:
            profile = store.customers[uid]
            store.upsert_customer(replace(profile, preferred_games=["hangzhou_mahjong"], preferred_stakes=["1"],
                                         smoke_preference="no_smoking", preferred_time_tags=["晚上"]))
    actor, judge = _real_roles(config, force_opencode_role=True)
    try:
        assert not store.games and not store.invite_drafts and not channel.events()
        save("new_database")
        want_table = ("你今天想请老板单独帮你组一桌，你本人打一席，请老板再约三位。"
                      "你的条件是今晚8点开、杭麻、1块、无烟、打3小时。先自然说来意，之后按实际回话补充。"
                      "你会等条件谈定且人齐了再出门。")
        receipt = None
        for _ in range(5):
            stamp = tick()
            decision = decide(organizer, stamp, receipt=receipt, intent=want_table, constraints=terms)
            receipt = send(organizer, stamp, decision)
            if store.games or receipt is None:
                break
        if len(store.games) != 1:
            raise ValueError("发起人来话后没有实际登记一张局")
        game, = store.games.values()
        save("game_created", created_game=game.to_dict())
        check_game(game, [organizer])
        # 仿真中回复与来话可用同一时刻，按触发建局的入站编号截取真实顺序。
        organizer_history = channel.events_for(organizer)
        creating_input = report["private_turns"][-1]["message_id"]
        cutoff = next(index for index, row in enumerate(organizer_history) if row["message_id"] == creating_input)
        organizer_history = organizer_history[:cutoff + 1]
        if len({draft.customer_id for draft in store.invite_drafts.values() if draft.game_id == game.game_id}) < 3 and receipt:
            stamp = tick()
            decision = decide(organizer, stamp, receipt=receipt, intent=(
                "你正在等老板帮你凑这桌。根据老板实际回话，若还缺人，确认你想请他帮忙找齐另外三位。"
                "若尚有条件没讲清，可自然补充。别把人还没齐说成已经齐了。"), constraints=terms)
            send(organizer, stamp, decision)

        from tests.simulation.venue_minimal_invites import deliver_invites

        inbox = deliver_invites(runtime=runtime, channel=channel, game=store.require_game(game.game_id),
            candidate_ids=candidates, at=tick(), checkpoint=lambda rows: save("delivering_invites", invites=rows))
        save("three_invites_received", invites=inbox)
        seated = {organizer}
        available = ("你今天愿意打杭麻、1块、无烟，今晚8点能开，能打3小时。只按老板实际发到你私聊的内容判断。"
                     "有重要条件没讲清就顺口问一下，条件说清都合适才明确答应并请老板算上你。"
                     "没有确认凑齐之前，你会在家等消息。")
        with ThreadPoolExecutor(max_workers=3) as pool:
            for _ in range(3):
                pending = {uid: tick() for uid in inbox if uid not in seated and inbox[uid] is not None}
                choices = {uid: pool.submit(decide, uid, stamp, receipt=inbox[uid], intent=available)
                           for uid, stamp in pending.items()}
                for uid, stamp in pending.items():
                    inbox[uid] = send(uid, stamp, choices[uid].result())
                    members = active_game_participant_ids(store.require_game(game.game_id))
                    if members - (seated | {uid}) or not seated <= members:
                        raise ValueError("一位顾客的来话改变了其他顾客的席位")
                    seated = members
                    check_game(store.require_game(game.game_id), seated)
                if seated == people.keys() or not pending:
                    break
        game = store.require_game(game.game_id)
        save("private_alignment_checked", aligned_game=game.to_dict())
        if seated != people.keys() or game.status.value != "ready":
            raise ValueError("三位被邀请的顾客没有全部实际确认占席")

        from tests.simulation.venue_minimal_evidence import review_private_terms
        from tests.simulation.venue_minimal_group import confirm_group

        candidate_histories = {uid: channel.events_for(uid) for uid in candidates}
        evidence = review_private_terms(judge.client, terms=terms, organizer_history=organizer_history,
                                        candidate_histories=candidate_histories, trace_id="private-terms-evidence")
        save("private_terms_reviewed", private_evidence=evidence)
        if evidence.get("passed") is not True:
            raise ValueError("实际私聊不能证明五项条件已经明确并分别接受")
        group = confirm_group(store=store, channel=channel, game=game, people=people, actor=actor, reviewer=judge.client,
            at=tick(), checkpoint=lambda snapshot: save("confirming_in_group", table_group=snapshot))
        save("group_reviewed", table_group=group)
        if group.get("passed") is not True:
            raise ValueError("小群未收到四位顾客对同一方案的确认")
        check_game(store.require_game(game.game_id), people)
        if store.room_reservations or store.require_game(game.game_id).actual_started_at is not None:
            raise ValueError("验收在群里确认结束，不应执行分房或开打")
    except Exception as exc:
        save("failed", status="failed", failed_at=report["stage"], error=str(exc), messages=channel.events(),
             games=[item.to_dict() for item in store.games.values()])
    else:
        save("complete", status="passed", messages=channel.events(), final_game=store.require_game(game.game_id).to_dict())
    return report


def main() -> int:
    """仅接受一个本次新建的归档目录。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()
    return 0 if run(args.archive)["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
