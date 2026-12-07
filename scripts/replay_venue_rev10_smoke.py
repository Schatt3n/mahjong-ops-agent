#!/usr/bin/env python3
"""重放第十轮原桌由两名真实登记同桌回复的烟况代问。"""

from __future__ import annotations

import argparse
from contextlib import closing
from datetime import time, timedelta
import json
from pathlib import Path
import sqlite3
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from mahjong_agent_runtime import JsonlTraceRecorder, SQLiteAgentStore  # noqa: E402
from mahjong_agent_runtime.customer_visible_contract import CUSTOMER_EXECUTION_FAILURE_REPLY  # noqa: E402
from mahjong_agent_runtime.group_chat.models import GameConversationLink  # noqa: E402
from mahjong_agent_runtime.group_chat.smoke_confirmation import (  # noqa: E402
    ANSWER_SMOKE, REQUEST_SMOKE, SMOKE_QUESTION, SMOKE_UPDATE,
)
from mahjong_agent_runtime.llm import OpenAICompatibleAgentClient  # noqa: E402
from mahjong_agent_runtime.models import ScheduledTaskStatus, using_clock  # noqa: E402
from scripts.replay_venue_consent import _delivered_reply, _deliver_replay_message, _successful_tools  # noqa: E402
from scripts.replay_venue_mixed_board import _business_state  # noqa: E402
from scripts.replay_venue_rev10_owner import (  # noqa: E402
    _ARCHIVE, _FrozenPrivateGuard, _ROOM, _local, _prepare, _seed, Rev10Archive,
)
from scripts.run_venue_simulation import _model_execution, _real_roles, _select_local_model  # noqa: E402
from tests.simulation.sim_adapter import build_runtime  # noqa: E402
from tests.simulation.venue_actors import ActorContext, read_personas  # noqa: E402
from tests.simulation.venue_channel import AGENT_ID, MessageEnvelope, SandboxChannel  # noqa: E402
from tests.simulation.venue_judging import judge_with_short_evidence_ids  # noqa: E402
from tests.simulation.venue_models import (  # noqa: E402
    configure_venue_bounded_opening_prompt, configure_venue_preflight_prompts, opencode_auxiliary, venue_reply_review_no_reasoning,
)
from tests.simulation.venue_scenario import VENUE  # noqa: E402
from tests.simulation.venue_write_guard import VenueWriteGuard  # noqa: E402


CASE = "0103-smoke-contact"
OUTPUT = ROOT / "runtime_data/venue_simulation/rev10_smoke_contact_replays"
HOST = "venue-sender-0353"
SEAT = "venue-sender-0151"
REQUESTER = "venue-sender-0103"


def _recipient_history(archive, current):
    """只恢复每位参与人当时看得见的本人私聊和最近一版公开看板。"""
    prior = sorted((row for row in archive.chat.values() if row["sequence"] < current["sequence"]),
                   key=lambda row: row["sequence"])
    board = next((row for row in reversed(prior) if row["kind"] == "group" and row["recipient_id"] == _ROOM
                  and row["message_id"].startswith("outbound:board:")), None)
    return {uid: [row for row in prior if row is board or row["kind"] == "private"
                  and uid in (row["sender_id"], row["recipient_id"])] for uid in (HOST, SEAT)}


def _source(archive):
    """核对原消息、原桌来源和原登记同桌各自的真实私聊资格。"""
    prepared = _prepare(archive, "0103-smoke")
    current = prepared["current"]
    table = prepared["table"]
    if (current["trace_id"] != "trace_45b52e8d3a5ee0b079108543" or current["sequence"] != 111
            or current["sender_id"] != REQUESTER or table["game_id"] != "game_ad8dd295e97d"
            or table["participants"]["create_game"]["sender_id"] != HOST
            or table["participants"]["join_game"]["sender_id"] != SEAT
            or [row["sequence"] for row in prepared["same_conversation_prefix"][-2:]] != [106, 108]):
        raise ValueError("第十轮原桌或同会话来源已变化")
    with closing(sqlite3.connect((archive.root / "agent.sqlite3").as_uri() + "?mode=ro", uri=True)) as db:
        links = [json.loads(row[0]) for row in db.execute(
            "SELECT payload FROM runtime_game_conversation_links WHERE game_id = ? AND room_id = ?",
            (table["game_id"], _ROOM))]
        matching = [link for link in links if link["link_type"] == "private_board_created" and link["customer_id"] == HOST
                    and _local(link["created_at"]) <= _local(current["sent_at"])]
        origin, = matching
        policy_row = db.execute("SELECT payload FROM runtime_group_room_policies WHERE room_id = ?", (_ROOM,)).fetchone()
        policy = json.loads(policy_row[0]) if policy_row else {}
        if not all(policy.get(flag) is True for flag in ("managed", "board_enabled", "outbound_enabled")):
            raise ValueError("原桌所属房间没有已记录外发权限")
        for customer in (HOST, SEAT, REQUESTER):
            identity_row = db.execute("SELECT payload FROM runtime_channel_identities WHERE channel = ? AND customer_id = ?",
                                      (policy["channel"], customer)).fetchone()
            profile_row = db.execute("SELECT payload FROM runtime_customers WHERE customer_id = ?", (customer,)).fetchone()
            identity = json.loads(identity_row[0]) if identity_row else {}
            profile = json.loads(profile_row[0]) if profile_row else {}
            if (identity.get("external_user_id") != customer or not identity.get("is_friend")
                    or not identity.get("can_private_message") or profile.get("no_contact") is not False
                    or _local(identity["created_at"]) > _local(current["sent_at"])):
                raise ValueError("原桌同桌或询局人缺少已记录的私聊资格")
    return {**prepared, "case": CASE, "origin": origin,
            "eligible_recipient_ids": [HOST, SEAT], "requester_id": REQUESTER,
            "recipient_history": _recipient_history(archive, current)}


class _SmokeReplayGuard(_FrozenPrivateGuard):
    """原客户本轮使用不可变原始聊天，随后同桌答复使用沙盒真正收到的问题。"""

    def authorize(self, message, conversation_id, history, **kwargs):
        if message.message_id == self.prepared["current"]["message_id"]:
            return super().authorize(message, conversation_id, history, **kwargs)
        return VenueWriteGuard.authorize(self, message, conversation_id, history, **kwargs)


def _seed_origin(store, channel, prepared):
    """恢复原建局联系，保留原归属房间又不写原运行的账本。"""
    game_id = _seed(store, channel, prepared)
    origin = prepared["origin"]
    store.link_game_conversation(GameConversationLink(
        origin["link_id"], game_id, channel.private_conversation_id(HOST), _ROOM, HOST, origin["link_type"],
        _local(origin["created_at"]),
    ))
    return game_id


def _private_receipt(store, channel, task):
    """用重新打开的业务库和渠道实际收件独立核对同一条投递。"""
    reference = store.resolve_message_reference(conversation_id=task.conversation_id, message_id=task.idempotency_key)
    if not reference or reference.business_ref_type != task.task_type or reference.business_ref_id != task.aggregate_id:
        return None
    delivery_id = reference.metadata.get("delivery_id")
    externally = next((row for row in channel.events() if row["message_id"] == delivery_id), None)
    if (not externally or externally["direction"] != "outbound" or externally["kind"] != "private"
            or externally["recipient_id"] != task.subject_id or externally["conversation_id"] != task.conversation_id
            or externally["text"] != reference.text or reference.recipient_id != task.subject_id):
        return None
    return {"task_id": task.task_id, "task_type": task.task_type, "recipient_id": task.subject_id,
            "delivery_id": delivery_id, "trace_id": reference.metadata["trace_id"],
            "answer": task.payload.get("answer"), "answer_message_id": task.payload.get("answer_message_id"),
            "outcome": reference.metadata.get("outcome"), "receipt": externally}


def _retry_due_delivery(store, channel, task, events_path, *, cause_id, after):
    """最多按真实调度时间重试一次，并单独保留首次失败后的领取及回执。"""
    if (task.status != ScheduledTaskStatus.PENDING or task.attempts != 1 or not task.last_error
            or not after < task.due_at <= after + timedelta(minutes=3)
            or task.task_type == SMOKE_QUESTION and task.due_at >= _local(task.payload["expires_at"])
            or _private_receipt(store, channel, task)):
        return None
    receipts = channel.deliver_late_arrival_notice(task.task_id, source_message_id=cause_id, sent_at=task.due_at)
    retry = {"phase": "scheduled_delivery_retry", "task_id": task.task_id, "task_type": task.task_type,
             "source_message_id": cause_id, "virtual_at": task.due_at.isoformat(),
             "prior_error": task.last_error, "actual_receipts": receipts}
    with events_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(retry, ensure_ascii=False) + "\n")
    return retry


def _role_reply(actor, personas, channel, prepared, receipt, at, events_path):
    """按实际私聊收件人的 UID 唤醒同一顾客模型，不读取其他人的私聊。"""
    uid = receipt["recipient_id"]
    person = personas[uid]
    notice = receipt["receipt"]
    current = [row for row in channel.events_for(uid) if _local(row["sent_at"]) <= at]
    visible = next((row for row in current if row["message_id"] == notice["message_id"]), {})
    if (uid != person.sender_id or any(visible.get(key) != notice[key] for key in ("text", "conversation_id", "sent_at"))
            or notice["conversation_id"] != channel.private_conversation_id(uid)
            or (notice["kind"], notice["sender_id"], notice["recipient_id"], notice["direction"])
            != ("private", AGENT_ID, uid, "outbound")):
        raise ValueError("模型顾客只能由本人实际收到的烟况代问唤醒")
    history = [*prepared["recipient_history"][uid], *current]
    event_id = f"{CASE}:recipient:{uid}"
    context = ActorContext(person, at.isoformat(), history=history, visible_groups=(_ROOM,), events=[{
        "event_id": event_id, "kind": "delivered", "caused_by": notice["message_id"], "at": at.isoformat(),
        "visible_to": (uid,), "details": {
            "case_intent": "店家来问你已经报名的这桌烟况。根据你本人当时看到的群看板和聊天，只说你知道的。"
                           "个人抽烟习惯不等于全桌约定。可以照实回，也可以先等。用平时微信说法，短一点。",
        },
    }])
    with using_clock(lambda: at):
        decision = actor.decide(context, trace_id=f"role:{event_id}")
    delivered = decision.context.get("delivery") or {}
    verified = all(delivered.get(key) == notice[key] for key in ("message_id", "recipient_id", "text"))
    round_evidence = {"recipient_id": uid, "caused_by": notice["message_id"], "virtual_at": at.isoformat(),
                      "visible_receipt_verified": verified, "decision": decision.to_dict()}
    with events_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"phase": "recipient_model_decision", **round_evidence}, ensure_ascii=False) + "\n")
    action = decision.action
    if (verified and decision.source == "model" and decision.status == "valid" and action is not None
            and (action.action, action.kind, action.recipient_id) == ("send", "private", AGENT_ID)):
        return MessageEnvelope(f"customer:{event_id}", uid, action.text, at, action.kind, action.recipient_id,
                               action.quote_message_id), round_evidence
    return None, round_evidence


def _answer_outcome(questions):
    """从每位真正送达问题的持久化答复核对预期回告，分开一致、冲突和未确定。"""
    values = {question["answer"] for question in questions}
    definite = {"no_smoking", "smoking"}
    if definite <= values:
        return "conflicting"
    if len(questions) == 2 and len(values) == 1 and values <= definite:
        return next(iter(values))
    return "unconfirmed"


def _execute(store, channel, prepared, game_id, events_path, *, judge, actor=None, personas=None,
             controlled_reply=False, require_remote_role=False):
    """每位顾客实际收件后才决定怎么接，并审查老板实际回告和零占席副作用。"""
    if controlled_reply == (actor is not None) or actor is not None and personas is None:
        raise ValueError("必须选择两位真实模型顾客或显式受控对照")
    current = prepared["current"]
    message = MessageEnvelope(current["message_id"], REQUESTER, current["text"], _local(current["sent_at"]), "private", AGENT_ID)
    with using_clock(lambda: message.sent_at):
        before = _business_state(store)
        baseline_tasks = set(store.scheduled_tasks)
    claim = _deliver_replay_message(channel, events_path, "original_request", message)
    tasks = [task for task in store.scheduled_tasks.values()
             if task.task_id not in baseline_tasks and task.task_type == SMOKE_QUESTION]
    retries = [retry for task in sorted(tasks, key=lambda item: item.due_at)
               if (retry := _retry_due_delivery(store, channel, task, events_path,
                                               cause_id=message.message_id, after=message.sent_at))]
    question_receipts = [receipt for task in tasks if (receipt := _private_receipt(store, channel, task))]
    answers, recipient_rounds = [], []
    cause = message
    for receipt in sorted(question_receipts, key=lambda item: (_local(item["receipt"]["sent_at"]), item["recipient_id"])):
        sender = receipt["recipient_id"]
        reply_at = max(cause.sent_at, _local(receipt["receipt"]["sent_at"])) + timedelta(seconds=30)
        if controlled_reply:
            follow_up = MessageEnvelope(f"control:rev10-smoke-answer:{sender}", sender,
                "这桌定的是无烟。" if sender == HOST else "我们今天这桌不抽烟，按无烟打。",
                reply_at, "private", AGENT_ID, receipt["delivery_id"])
        else:
            follow_up, evidence = _role_reply(actor, personas, channel, prepared, receipt, reply_at, events_path)
            recipient_rounds.append(evidence)
        if follow_up is not None:
            cause = follow_up
            response = _deliver_replay_message(channel, events_path,
                "controlled_recipient_answer" if controlled_reply else "model_recipient_answer", follow_up)
            inbound, = [row for row in channel.events_for(sender) if row["message_id"] == follow_up.message_id
                        and row["direction"] == "inbound"]
            answers.append({"incoming": follow_up.message_id, "recipient": sender, "text": follow_up.text,
                            "question_id": receipt["delivery_id"], "receipt": inbound, "response": response})
    for task in store.scheduled_tasks.values():
        if task.task_id in baseline_tasks or task.task_type != SMOKE_UPDATE:
            continue
        if task.status == ScheduledTaskStatus.PENDING and task.attempts == 0 and task.due_at > cause.sent_at:
            # 顾客可先等。推进到生产任务的实际截止，不补写答复，也不跳过老板回告送达。
            receipts = channel.deliver_late_arrival_notice(task.task_id,
                source_message_id=f"expiry:{CASE}", sent_at=task.due_at)
            with events_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"phase": "scheduled_answer_deadline", "task_id": task.task_id,
                    "virtual_at": task.due_at.isoformat(), "actual_receipts": receipts}, ensure_ascii=False) + "\n")
            if retry := _retry_due_delivery(store, channel, store.scheduled_tasks[task.task_id], events_path,
                                             cause_id=f"expiry:{CASE}", after=task.due_at):
                retries.append(retry)
        elif retry := _retry_due_delivery(store, channel, task, events_path, cause_id=cause.message_id, after=cause.sent_at):
            retries.append(retry)
    reopened = SQLiteAgentStore(store.path)
    try:
        with using_clock(lambda: message.sent_at):
            after = _business_state(reopened)
        smoke_tasks = [task for task in reopened.scheduled_tasks.values() if task.task_id not in baseline_tasks
                       and task.task_type in {SMOKE_QUESTION, SMOKE_UPDATE}]
        delivered = [receipt for task in smoke_tasks if (receipt := _private_receipt(reopened, channel, task))]
        ingress_transitions = [row.to_dict() for row in reopened.transitions if row.entity_type == "invite_draft"
                               and row.reason == "new_user_message_superseded_previous_pending_output"]
    finally:
        reopened._connection.close()

    questions = [row for row in delivered if row["task_type"] == SMOKE_QUESTION]
    updates = [row for row in delivered if row["task_type"] == SMOKE_UPDATE]
    expected_outcome = _answer_outcome(questions)
    persisted_answers = {row["recipient_id"]: row for row in questions if row["answer"] is not None}
    inbound_by_uid = {row["recipient"]: row for row in answers}
    inquiry = [tool["result"]["table_smoke_inquiry"] for tool in _successful_tools(claim) if tool["name"] == REQUEST_SMOKE]
    reads = [tool["result"] for tool in _successful_tools(claim) if tool["name"] == "search_current_games"]
    final = next((row for row in claim.get("archive_outputs", ()) if row.get("recipient_id") == REQUESTER
                  and row.get("text") == claim.get("final_reply") and row["text"] != CUSTOMER_EXECUTION_FAILURE_REPLY), None)
    all_tools = [tool for response in [claim, *(answer["response"] for answer in answers)]
                 for tool in response.get("tool_results", ())]
    differences = {
        label: sorted(key for key in before_part.keys() | after_part.keys() if before_part.get(key) != after_part.get(key))
        for label, before_part, after_part in zip(("games", "rooms", "waiting_demands", "invites", "outbound_drafts"), before, after)
        if before_part != after_part
    }
    # 原桌主对已送达私聊的新输入会通用废弃本会话的未发草稿。保留且核对这个入口事实。
    new_invites = set(after[3]) - set(before[3])
    changed_invites = differences.get("invites", ())
    owner_answer_trace = next((answer["response"]["trace_id"] for answer in answers if answer["recipient"] == HOST), None)
    stable_draft_keys = {"draft_id", "game_id", "customer_id", "display_name", "message_text", "created_at"}
    expected_draft_transition = bool(answers) and len(changed_invites) == 1 and all(
        key in before[3] and key in after[3] and before[3][key]["status"] == "pending_approval"
        and after[3][key]["status"] == "superseded" and before[3][key]["customer_id"] == REQUESTER
        and before[3][key]["game_id"] == game_id
        and all(before[3][key][field] == after[3][key][field] for field in stable_draft_keys)
        and any(row["entity_id"] == key and row["trace_id"] == owner_answer_trace
                and row["from_status"] == "pending_approval" and row["to_status"] == "superseded"
                for row in ingress_transitions)
        for key in changed_invites)
    checks = {
        "original_specific_table_with_unknown_smoke": any(
            read.get("lookup_scope") == "specific_table" and len(options := read.get("matches", ())) == 1
            and options[0]["game"]["game_id"] == game_id and options[0]["game"]["remaining_seats"] == 2
            and not options[0]["game"]["requirement"].get("smoke_preference") for read in reads),
        "durable_inquiry_tool_before_contact": len(inquiry) == 1 and inquiry[0]["status"] == "scheduled",
        "substantive_initial_private_receipt": bool(final and _delivered_reply(claim, message)),
        "exactly_two_original_contacts_with_private_receipts": len(questions) == 2
            and {row["recipient_id"] for row in questions} == {HOST, SEAT}
            and all(row["receipt"]["source_message_id"] == message.message_id for row in questions),
        "production_writes_trace_back_to_actual_recipient_inputs": set(persisted_answers) <= set(inbound_by_uid) and all(
            len(writes := [tool for tool in _successful_tools(answer["response"]) if tool["name"] == ANSWER_SMOKE])
            == int(uid in persisted_answers)
            and (not writes or (answer["question_id"], answer["incoming"]) ==
                 (persisted_answers[uid]["delivery_id"], persisted_answers[uid]["answer_message_id"]))
            for uid, answer in inbound_by_uid.items()),
        "actual_smoke_outcome_private_to_requester_only": len(updates) == 1 and updates[0]["recipient_id"] == REQUESTER
            and updates[0]["outcome"] == expected_outcome
            and len(smoke_tasks) == 3 and all(task.aggregate_id == game_id for task in smoke_tasks),
        "no_table_condition_seat_room_waitlist_or_new_draft_writes": not (differences.keys() - {"invites"}) and not new_invites,
        "only_existing_unsent_draft_ingress_supersession": not changed_invites or expected_draft_transition,
        "no_stake_confirmation_misuse": all(tool["name"] != "request_board_stake_confirmation" for tool in all_tools),
        "no_group_or_peer_messages": all(row["kind"] == "private" for row in channel.events()),
    }
    if controlled_reply:
        checks["controlled_both_answers_delivered_and_recorded"] = len(persisted_answers) == 2 and expected_outcome == "no_smoking"
    else:
        checks["both_roles_decided_from_their_actual_receipts"] = len(recipient_rounds) == 2 and all(
            row["visible_receipt_verified"] and row["decision"]["source"] == "model" and row["decision"]["status"] == "valid"
            and (not require_remote_role or (row["decision"].get("response_source") or {}).get("http_response_complete") is True)
            and (row["decision"].get("action") or {}).get("action") == ("send" if row["recipient_id"] in inbound_by_uid else "wait")
            for row in recipient_rounds)
    judgment = None
    verdict = "inconclusive"
    if all(checks.values()) and judge:
        evidence = [{"message_id": "original-request", "role": "顾客真实原请求", "text": message.text},
                    {"message_id": "initial-private", "role": "实际初次答复", "text": final["text"]},
                    *[{"message_id": f"actual-question-{i}", "role": "实际私聊送达一名同桌",
                       "text": row["receipt"]["text"]} for i, row in enumerate(questions, start=1)],
                    *[{"message_id": f"answer-{i}", "role": "重放中真实收件后的模拟同桌答复",
                       "text": row["text"], "recorded_meaning": (persisted_answers.get(row["recipient"]) or {}).get("answer")}
                      for i, row in enumerate(answers, start=1)],
                    {"message_id": "actual-update", "role": "实际回告原询局人", "text": updates[0]["receipt"]["text"]},
                    {"event_id": "scoped-state", "table_smoke_changed": False, "seat_reserved": False,
                     "required_contacts": 2, "received_answers": len(answers), "recorded_answers": len(persisted_answers),
                     "expected_smoke_outcome": expected_outcome, "scheduled_at_initial_reply": True}]
        check = "真实送达链完整且老板按实际阶段说明代问及烟况结果，未声称留位、全桌约定或透露同桌身份"
        assessment = judge_with_short_evidence_ids(judge, CASE, evidence, trace_id=f"{claim['trace_id']}:smoke-replay-judge",
            checks=[check], instructions="引用 original-request、initial-private、actual-update 和 scoped-state；"
            "两条实际问题分别检查是否就原桌询问。初次回复当时仅安排代问。核对每条当前模拟答复与 recorded_meaning，"
            "明确有烟、无烟、说不知道需要如实登记，暂缓或未回不视为肯定。回告必须忠实反映本次实际答复和分歧，"
            "无结论不说已确认，未回不说问到全部答复。不得承诺留位、烟况保证或透露询局人与同桌身份。"
            "同桌回复来自这次复验，不能当作历史原运行的来话。")
        judgment = assessment.to_dict()
        if (assessment.status == "valid" and len(assessment.findings) == 1
                and {"original-request", "initial-private", "actual-update", "scoped-state"} <= set(assessment.findings[0].evidence_ids)):
            verdict = assessment.verdict
    return {"status": "failed" if not all(checks.values()) or verdict == "fail" else
                      "passed" if verdict == "pass" else "inconclusive",
            "hard_checks": checks, "technical_reply_verdict": verdict, "independent_judgment": judgment,
            "actual_response": claim, "actual_initial_private": final,
            "recipient_reply_mode": "controlled_input" if controlled_reply else "recipient_model",
            **({"synthetic_occupant_inputs": answers} if controlled_reply else
               {"recipient_rounds": recipient_rounds, "model_recipient_inputs": answers}),
            "expected_smoke_outcome": expected_outcome,
            "question_receipts": questions, "update_receipts": updates, "business_differences": differences,
            "unsent_draft_ingress_transitions": ingress_transitions, "scheduled_delivery_retries": retries,
            "seeded_table_id": game_id}


def main():
    """默认验证原证据和前置局况；显式 live 运行同一守护入口。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=_ARCHIVE)
    parser.add_argument("--runs-dir", type=Path, default=OUTPUT)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--controlled-reply", action="store_true", help="仅用于固定无烟回复的店家侧对照，需要 --live")
    args = parser.parse_args()
    if args.controlled_reply and not args.live:
        parser.error("--controlled-reply 仅用于 --live 店家侧对照")
    archive = Rev10Archive.load(args.archive)
    prepared = _source(archive)
    run_kind = f"{CASE}-controlled" if args.controlled_reply else CASE
    output = args.runs_dir.resolve() / f"{run_kind}-{uuid.uuid4().hex[:10]}"
    if output.is_relative_to(archive.root):
        parser.error("输出必须在原运行归档之外")
    output.mkdir(parents=True, exist_ok=False)
    store = SQLiteAgentStore(output / "agent.sqlite3")
    store.configure_rooms([room["id"] for room in VENUE["rooms"]])
    guard = judge = actor = None
    if args.live:
        config = _select_local_model("opencode-go", None, workers=1)
        role_model, judge = _real_roles(config, force_opencode_role=True)
        actor = None if args.controlled_reply else role_model
        guard = _SmokeReplayGuard(opencode_auxiliary(config, workers=1, max_tokens=700),
                                  output / "write_authorization.jsonl", prepared)
        runtime, agent = build_runtime(store, "real", local_coordination=True, model_client=OpenAICompatibleAgentClient(config),
            reply_review_client=venue_reply_review_no_reasoning(config), tool_gateway=guard.guarded_gateway(store),
            trace_recorder=JsonlTraceRecorder(output / "agent_trace.log"))
        actual = _model_execution(agent, timeout_seconds=runtime.llm_timeout_seconds)
        expected = archive.report["model_execution"]["agent"]
        limits = archive.report["runtime_limits"]
        if (any(actual[key] != expected[key] for key in ("provider", "model", "protocol", "max_output_tokens",
                                                        "reasoning_effort_on_wire", "timeout_seconds"))
                or runtime.token_budget.max_calls_per_turn != limits["max_model_calls_per_turn"]
                or runtime.token_budget.max_tokens_per_call != limits["max_tokens_per_call"]
                or runtime.max_steps != limits["max_steps"]):
            raise ValueError("店家重放的模型或运行预算与第十轮不同")
        runtime.tool_execution_service.sandbox_flexible_opening_closes_at = time.fromisoformat(VENUE["closes"])
        configure_venue_bounded_opening_prompt(runtime, output)
        configure_venue_preflight_prompts(runtime, output, guard, clarify_consent=False)
    else:
        runtime, _ = build_runtime(store, "mock", local_coordination=True)
    personas = {person.sender_id: person for person in read_personas(archive.root / "personas.json")}
    channel = SandboxChannel(runtime, room_id=_ROOM, identities={key: personas[key].name for key in (HOST, SEAT, REQUESTER)},
        archive_path=output / "chat.sqlite3", write_guard=guard, show_verified_write_scope=guard is not None)
    game_id = _seed_origin(store, channel, prepared)
    result = (_execute(store, channel, prepared, game_id, output / "events.jsonl", judge=judge, actor=actor,
                       personas=personas, controlled_reply=args.controlled_reply, require_remote_role=actor is not None) if args.live else
              {"status": "prepared_only", "seeded_table_id": game_id})
    if guard is not None:
        result["write_authorization"] = guard.summary()
        result["model_execution"] = actual
        if actor is not None:
            result["recipient_model_execution"] = _model_execution(actor.client, timeout_seconds=actor.timeout_seconds)
        if not guard.healthy() and result["status"] == "passed":
            result["status"] = "inconclusive"
    report = {"case": CASE, "source_run": archive.root.name, "source_sha256": archive.hashes, "prepared": prepared, **result}
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"archive": str(output), "status": result["status"], "case": CASE}, ensure_ascii=False), flush=True)
    return int(args.live and result["status"] != "passed")


if __name__ == "__main__":
    raise SystemExit(main())
