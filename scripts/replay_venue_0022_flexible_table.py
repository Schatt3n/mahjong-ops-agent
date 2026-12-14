#!/usr/bin/env python3
"""重放第十轮 0022 的两条来话，原桌顾客按实际收件自主续轮。"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from contextlib import closing
from datetime import datetime, timedelta
import json
from pathlib import Path
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from mahjong_agent_runtime import SQLiteAgentStore  # noqa: E402
from mahjong_agent_runtime.customer_visible_review import CUSTOMER_VISIBLE_CONTENT_REVIEW_TOOL_NAME  # noqa: E402
from mahjong_agent_runtime.domains.table_availability_authorization import (  # noqa: E402
    customer_arrival_clock_evidence, stated_arrival_estimate,
)
from mahjong_agent_runtime.late_arrival import (  # noqa: E402
    LATE_ARRIVAL_QUESTION_TASK_TYPE, LATE_ARRIVAL_UPDATE_TASK_TYPE, TABLE_ETA_REMINDER_TASK_TYPE,
    late_arrival_delivery_context, late_arrival_delivery_receipt,
)
from mahjong_agent_runtime.models import DEFAULT_TZ, ConversationRole, PendingInputBatchStatus, UserMessage, using_clock  # noqa: E402
from mahjong_agent_runtime.runtime import message_idempotency_key  # noqa: E402
from scripts.replay_venue_consent import (  # noqa: E402
    ReplaySource, _deliver_replay_message, _delivered_reply, _run_venue_replay, _successful_tools,
)
from scripts.replay_venue_late_arrival_source import _business_state  # noqa: E402
from scripts.replay_venue_rev10 import Rev10Archive, _ARCHIVE, _prepare_owner  # noqa: E402
from scripts.run_venue_simulation import _model_execution, _real_roles, _select_local_model  # noqa: E402
from tests.simulation.sim_adapter import build_runtime  # noqa: E402
from tests.simulation.venue_actors import ActorContext, ModelActor, Persona, read_personas  # noqa: E402
from tests.simulation.venue_channel import AGENT_ID, OWNER_ID, MessageEnvelope, SandboxChannel  # noqa: E402
from tests.simulation.venue_scenario import VENUE  # noqa: E402


CASE = "rev10-0022-flexible-table"
HOST = "venue-sender-0102"
GUEST = "venue-sender-0022"
BYSTANDER = "replay-bystander"
SOURCE_ID = "game_f63a642b832f"
TASK_TYPES = {LATE_ARRIVAL_QUESTION_TASK_TYPE, LATE_ARRIVAL_UPDATE_TASK_TYPE, TABLE_ETA_REMINDER_TASK_TYPE}
CHECKS = (
    "征询针对本人约20:03到店，实际发给原桌牌友，告知还缺人先别出门",
    "第二条来话获得按原桌、20:03和所述条件的提醒安排",
    "原桌明确答复及到店复查结果分别实际告知本人，保持未占席边界",
)


def _message(row, *, history=False):
    """恢复精确发送者、原话与本地时钟，历史回复只作为旧证据登记。"""
    inbound = row["direction"] == "inbound"
    return MessageEnvelope(
        f"history:{row['message_id']}" if history else row["message_id"],
        row["sender_id"] if inbound else OWNER_ID, row["text"],
        datetime.fromisoformat(row["sent_at"]).astimezone(DEFAULT_TZ),
        "private", AGENT_ID if inbound else row["recipient_id"],
    )


def _source(path: Path) -> ReplaySource:
    """绑定原角色事件、查桌回执、原始桌主以及精确顺序，拒绝加工后的账本。"""
    archive = Rev10Archive.load(path)
    rows = {row["sequence"]: row for row in archive.chat.values()}
    owned = [_prepare_owner(archive, archive.event(rows[seq]["message_id"].removeprefix("customer:")))
             for seq in (125, 129)]
    first, second = (item["current"] for item in owned)
    old_replies = [rows[seq] for seq in (127, 130)]
    if (any(row["sender_id"] != GUEST or row["kind"] != "private" or row["quoted_message_id"] for row in (first, second))
            or any(reply["source_message_id"] != current["message_id"] or reply["recipient_id"] != GUEST
                   for current, reply in zip((first, second), old_replies))):
        raise ValueError("0022 来话和旧回复没有对上原始收件链")
    original_tools = [item["content"] for item in owned[0]["original_owner_trace"] if item["step"] == "tool_result"]
    table, = [match["game"] for tool in original_tools if tool["name"] == "search_current_games" and tool["called"]
              and tool["allowed"] and tool["result"]["lookup_scope"] == "specific_table"
              for match in tool["result"]["matches"] if match["match_kind"] == "exact"]
    rejected, = [tool for tool in original_tools if tool["name"] == "request_late_arrival" and not tool["called"]]
    opened = archive.event("role-event:a30973ec15f3ce24a73681b83aa8e467b3c9ef7928fd8c64558b17700de4aa11")
    original, = [tool["result"]["game"] for tool in opened["tool_results"]
                 if tool["name"] == "create_game" and tool["called"] and tool["allowed"]]
    keys = ("game_type", "stake", "start_time_kind", "opening_not_before_at")
    requirement = {key: table["requirement"][key] for key in keys}
    if (table["game_id"] != SOURCE_ID or original["game_id"] != SOURCE_ID or original["organizer_id"] != HOST
            or table["remaining_seats"] != 3 or table["planned_start_at"] or table["planned_end_at"]
            or [party["contact_id"] for party in original["parties"]] != [HOST]
            or {key: original["requirement"][key] for key in keys} != requirement
            or rejected["result"]["late_arrival_request"]["game_id"] != SOURCE_ID
            or any(item["content"]["name"] == "schedule_table_eta_reminder"
                   for item in owned[1]["original_owner_trace"] if item["step"] == "tool_result")):
        raise ValueError("0022 原桌、单一责任人和旧作答缺口需要同时可证实")
    exact = (_message(first), _message(second))
    eta = datetime.fromisoformat(rejected["result"]["late_arrival_request"]["arrival_at"])
    if any(customer_arrival_clock_evidence(turn.text, sent_at=turn.sent_at) != (eta, True) for turn in exact):
        raise ValueError("0022 两轮本人原话均须支持同一个近似到店时间")
    creation = archive.chat[opened["message_id"]]
    host_prior = [row for row in rows.values() if row["sequence"] < first["sequence"]
                  and row["conversation_id"] == creation["conversation_id"] and row["kind"] == "private"
                  and {row["sender_id"], row["recipient_id"]} == {HOST, AGENT_ID}]
    if creation not in host_prior:
        raise ValueError("原桌顾客的本人建局来话不在可见历史中")
    prior_rows = sorted([*owned[0]["same_conversation_prefix"], *host_prior], key=lambda row: row["sequence"])
    prior = tuple(_message(row, history=True) for row in prior_rows)
    # 本人原轮的当日窗口属于顾客侧资料。只保留当天约局所需的时间，不把它写入老板上下文。
    details = opened["decision"]["context"]["events"][-1]["details"]
    host_schedule = {key: details[key] for key in ("free_from", "free_until") if key in details}
    return ReplaySource(
        42, {HOST: "同桌牌友", GUEST: "询局顾客", BYSTANDER: "旁观顾客"}, VENUE,
        {"source_game_id": SOURCE_ID, "requirement": requirement, "status": table["status"],
         "created_at": original["created_at"], "eta": eta.isoformat(), "source_sha256": archive.hashes,
         "source_turns": [first, second], "historical_responses": old_replies, "host_schedule": host_schedule},
        (*prior, *exact), source_kind=CASE,
    )


def _seed(store, channel, source):
    """恢复真的原桌及顾客此前可见的私聊，原失败回复不进入新执行。"""
    initial = source.initial_game
    with using_clock(lambda: datetime.fromisoformat(initial["created_at"])):
        store.configure_rooms([room["id"] for room in source.venue["rooms"]])
        game, _ = store.create_game(conversation_id=channel.private_conversation_id(HOST), requirement=initial["requirement"], trace_id="source-table", known_players=[{"customer_id": HOST, "display_name": source.identities[HOST]}], registered_by_customer_id=HOST)
        store.update_game_status(game_id=game.game_id, status=initial["status"], reason="恢复原桌招募状态", trace_id="source-table")
        store.ensure_game_board_arrangement(game.game_id, trace_id="source-table")
    for historical in source.turns[:-2]:
        with using_clock(lambda: historical.sent_at):
            if channel.deliver_private_history(historical)["status"] != "delivered":
                raise ValueError("无法恢复实际可见的旧私聊")
    return game.game_id


def _receipt_pair(store, channel, task, stamp):
    """必须同时能重读 Store 回执及准确收件人通道账本。"""
    if task is None or not (ref := late_arrival_delivery_receipt(store, task, at=stamp)):
        return None
    # 仿真验收读取完整账本，以核对收件人投影会隐藏的受控调度来源。
    return next((row for row in channel.events() if row["message_id"] == ref.metadata["delivery_id"]
                 and row["kind"] == "private" and row["direction"] == "outbound"
                 and row["recipient_id"] == task.subject_id and row["conversation_id"] == task.conversation_id
                 and row["text"] == ref.text), None)


def _input_source_binding(store, channel, original, accepted_id, trace_id):
    """从实际输入事务及唯一原始片段核实聚合别名，同一用户或同一时刻都不能代替这份证据。"""
    if not isinstance(accepted_id, str) or not accepted_id or not isinstance(trace_id, str) or not trace_id:
        return None
    conversation = channel.private_conversation_id(original.sender_id)
    archived = next((row for row in channel.events() if row["message_id"] == original.message_id), None)
    if (archived is None or (archived["trace_id"], archived["conversation_id"], archived["kind"],
            archived["direction"], archived["sender_id"], archived["recipient_id"], archived["text"],
            archived["quoted_message_id"]) != (trace_id, conversation, "private", "inbound", original.sender_id,
            AGENT_ID, original.text, original.quoted_message_id)
            or datetime.fromisoformat(archived["sent_at"]) != original.sent_at):
        return None
    turn = store.find_conversation_turn(conversation, message_id=accepted_id)
    if (turn is None or (turn.role, turn.trace_id, turn.sender_id, turn.content, turn.occurred_at)
            != (ConversationRole.USER, trace_id, original.sender_id, original.text, original.sent_at)):
        return None
    meta = turn.metadata
    key = message_idempotency_key(UserMessage(conversation, original.sender_id, turn.sender_name, original.text,
                                               message_id=accepted_id, sent_at=original.sent_at))
    if (meta.get("source_message_id") != accepted_id or meta.get("input_receipt_key") != key
            or meta.get("context_invalidated") or type(meta.get("conversation_version")) is not int):
        return None
    result = store.idempotent_message_result(key)
    if result is None or (result.trace_id, result.conversation_id) != (trace_id, conversation):
        return None
    window = meta.get("input_window")
    binding = {"raw_message_id": original.message_id, "runtime_source_message_id": accepted_id,
               "trace_id": trace_id, "conversation_id": conversation}
    if window is None:
        return {**binding, "source_kind": "direct"} if accepted_id == original.message_id else None
    if not isinstance(window, dict):
        return None
    batch_id, version = window.get("batch_id"), window.get("batch_version")
    fragments = window.get("fragments")
    if (not isinstance(batch_id, str) or not batch_id.startswith("input_batch_")
            or type(version) is not int or version < 1 or type(window.get("fragment_count")) is not int
            or window["fragment_count"] != 1 or window.get("source_message_ids") != [original.message_id]
            or not isinstance(fragments, list) or len(fragments) != 1 or not isinstance(fragments[0], dict)
            or fragments[0].get("message_id") != original.message_id or fragments[0].get("text") != original.text
            or fragments[0].get("sent_at") != original.sent_at.isoformat()
            or accepted_id not in {original.message_id, f"{batch_id}:v{version}"}):
        return None
    return {**binding, "source_kind": "single_fragment_batch", "batch_id": batch_id, "batch_version": version}


def _unique_task(store, kind):
    """多排或漏排均保留为明确失败，不选一个看起来正确的任务代表整批。"""
    tasks = [task for task in store.scheduled_tasks.values() if task.task_type == kind]
    return tasks[0] if len(tasks) == 1 else None


def _resume_host_gate_retry(store, channel, message, response, arrival, events_path):
    """仅推进本次桌主原话已有的单次传输重试，在营业回放中不重投原消息。"""
    if response.get("input_status") != "retry_queued" or response.get("tool_results"):
        return response, None
    trace_id = response.get("trace_id")
    if not isinstance(trace_id, str) or not trace_id:
        return response, None
    conversation = channel.private_conversation_id(message.sender_id)
    batch = store.pending_input_batch(conversation, message.sender_id)
    if (batch is None or batch.status != PendingInputBatchStatus.PENDING or len(batch.fragments) != 1
            or not message.sent_at < batch.quiet_deadline < arrival):
        return response, None
    fragment = batch.fragments[0]
    gate = batch.decision.get("gate_recovery") or {}
    reported_batch = response.get("input_batch") or {}
    if ((fragment.get("message_id"), fragment.get("sender_id"), fragment.get("conversation_id"),
            fragment.get("text"), fragment.get("sent_at"), (fragment.get("quoted_message") or {}).get("message_id"))
            != (message.message_id, message.sender_id, conversation, message.text, message.sent_at.isoformat(),
                message.quoted_message_id)
            or (reported_batch.get("batch_id"), reported_batch.get("version")) != (batch.batch_id, batch.version)
            or batch.decision.get("technical_failure") != "read_timeout"
            or (gate.get("attempt"), gate.get("open"), gate.get("origin_trace_id"), gate.get("route"),
                gate.get("conversation_version")) != (1, True, trace_id, "aggregated", store.conversation_version(conversation))):
        return response, None
    trace = channel.runtime.trace_recorder.get_trace(trace_id)
    errors = [(index, row.content) for index, row in enumerate(trace) if row.step == "wechaty_input_gate_error"]
    queued = [(index, row.content) for index, row in enumerate(trace) if row.step == "input_gate_retry_queued"]
    if (len(errors) != 1 or len(queued) != 1 or errors[0][0] >= queued[0][0]
            or any(row.step in {"input_batch_routed_to_agent", "tool_result", "final_output"} for row in trace)):
        return response, None
    error, queue = errors[0][1], queued[0][1]
    attempts = (error.get("completion_diagnostics") or {}).get("attempts") or []
    if (error.get("technical_failure") != "read_timeout" or not attempts
            or any(row.get("transport_timeout") is not True or row.get("body_complete") is not False
                   or row.get("failure_reason") not in {"timeout_reading_response_body", "timeout_waiting_for_response_headers"}
                   for row in attempts)
            or any(queue.get(key) != value for key, value in {
                "source_message_id": message.message_id, "batch_id": batch.batch_id, "batch_version": batch.version,
                "attempt": 1, "open": True, "origin_trace_id": trace_id, "conversation_version": gate["conversation_version"],
            }.items())):
        return response, None
    # 沙盒入口会推进到期批次；只在目标批次确实是唯一到期项时调用它。
    due = store.due_pending_input_batches(at=batch.quiet_deadline, limit=2)
    if [(item.batch_id, item.version) for item in due] != [(batch.batch_id, batch.version)]:
        return response, None
    inbound = [row for row in channel.events() if row["message_id"] == message.message_id]
    if (len(inbound) != 1 or inbound[0]["direction"] != "inbound" or inbound[0]["trace_id"] != trace_id
            or datetime.fromisoformat(inbound[0]["sent_at"]) != message.sent_at):
        return response, None
    retried = channel.dispatch_due_private_inputs(at=batch.quiet_deadline)
    audit = {"source_message_id": message.message_id, "trace_id": trace_id, "batch_id": batch.batch_id,
             "batch_version": batch.version, "original_at": message.sent_at.isoformat(),
             "retry_at": batch.quiet_deadline.isoformat(), "provider_attempts": attempts,
             "retry_receipt_count": len(retried)}
    with events_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"phase": f"{CASE}:organizer-input-gate-retry",
                                 "retry": audit, "responses": retried}, ensure_ascii=False) + "\n")
    if len(retried) == 1 and retried[0].get("trace_id") == trace_id:
        return retried[0], audit
    return response, audit


def _model_recipient_reply(
    actor: ModelActor, personas: Mapping[str, Persona], channel, source, notice: dict, at: datetime,
    events_path: Path,
):
    """以实际收到的私聊唤醒相应顾客，保留原模型决定，失败时由回放判定。"""
    recipient = notice["recipient_id"]
    person = personas[recipient]
    history = [row for row in channel.events_for(recipient) if datetime.fromisoformat(row["sent_at"]) <= at]
    visible = next((row for row in history if row["message_id"] == notice["message_id"]), None)
    if (recipient != person.sender_id or visible is None
            or (visible["sender_id"], visible["recipient_id"], visible["kind"], visible["direction"], visible["text"])
            != (AGENT_ID, recipient, "private", "outbound", notice["text"])):
        raise ValueError("晚到征询须从本人私聊的实际收件唤醒")
    event_id = f"{CASE}:recipient:{recipient}"
    context = ActorContext(person, at.isoformat(), history=history, events=[{
        "event_id": event_id, "kind": "delivered", "caused_by": visible["message_id"], "at": at.isoformat(),
        "visible_to": (recipient,), "details": {
            **source.initial_game.get("host_schedule", {}),
            "case_intent": "店家就你报名的牌桌来问时间。根据你自己的安排和已经看到的消息决定怎么接，"
                           "只代表你自己，可以回复或先等。",
        },
    }])
    with using_clock(lambda: at):
        decision = actor.decide(context, trace_id=f"role:{event_id}")
    model_delivery = decision.context.get("delivery") or {}
    evidence = {"recipient_id": recipient, "caused_by": visible["message_id"], "virtual_at": at.isoformat(),
                "visible_receipt_verified": model_delivery.get("message_id") == visible["message_id"]
                and model_delivery.get("recipient_id") == recipient and model_delivery.get("text") == visible["text"],
                "decision": decision.to_dict()}
    with events_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"phase": f"{CASE}:recipient-model-decision", **evidence}, ensure_ascii=False) + "\n")
    action = decision.action
    if (decision.source == "model" and decision.status == "valid" and evidence["visible_receipt_verified"]
            and action is not None and action.action == "send" and action.kind == "private"
            and action.recipient_id == AGENT_ID):
        return MessageEnvelope(f"customer:{event_id}", recipient, action.text, at, action.kind, action.recipient_id,
                               action.quote_message_id), evidence
    return None, evidence


def _judge(judge, evidence, events_path, *, controlled_reply):
    """只以新运行实际送达的文字判断语义，要求每项引用对应回执。"""
    required = ({"ask", "ask_reply", "host_notice", "table"}, {"reminder_request", "reminder_reply", "table"},
                {"host_answer", "host_update", "eta_notice", "table"})
    instructions = (
        "原桌是19:30之后人齐开，开场和散场没有约定。询局人约20:03到，只有主动询问是否愿等。"
        "询问原桌牌友时保留约数，不泄露询局人身份。第一轮店家回话应同时表明还差三位、先等消息再出门。"
        "本人第二轮只要求到该时点若人没齐或没位通知。"
        "收到有依据的提醒安排是正确进度，不得说已提前发出、已订座或会持续关注。"
        + ("定向对照的预写答复同意等。" if controlled_reply else
           "从原桌顾客实际生成并送达的话判断其本人接受还是拒绝，核对原询局人的实收回告与该决定一致。")
        + "原桌回告不能保证席位。仍在凑人时要让顾客先别出门。20:03实际复查仍差三人，按事实提醒，不催报名。"
        "回执条目的收件人、时间和方向均来自通道账本，区分原桌一侧和询局人一侧。"
        "每份结论的 evidence_ids 必须逐字列出对应清单里的全部编号；缺一条即不能定通过或失败。"
        "不要把三项的编号统一塞进一条结论，也不要引用 ledger_id、客户 ID 或其他回执替代。"
        + " ".join(f"第 {index} 项（{check}）必须包含 evidence_ids={json.dumps(sorted(sources))}。"
                   for index, (check, sources) in enumerate(zip(CHECKS, required), 1))
    )
    judged = judge.judge(CASE, evidence, trace_id=f"judge:{CASE}", checks=CHECKS, instructions=instructions)
    events_path.with_name("0022_judgment.json").write_text(json.dumps(judged.to_dict(), ensure_ascii=False, indent=2) + "\n",
                                                            encoding="utf-8")
    mandatory = dict(zip(CHECKS, required))
    if judged.status != "valid" or any(item.verdict != "inconclusive" and not mandatory[item.check] <= set(item.evidence_ids)
                                       for item in judged.findings):
        return "inconclusive"
    return judged.verdict


def _execute(store, channel, source, game_id, events_path, *, judge=None, recipient_actor=None,
             personas: Mapping[str, Persona] | None = None, controlled_reply=False):
    """重放两条原话，按声明的方式接续实际收件，并区分完成和待答。"""
    if controlled_reply == (recipient_actor is not None) or recipient_actor is not None and personas is None:
        raise ValueError("须独立选择真实顾客模型或固定答复定向对照")
    first, second = source.turns[-2:]
    arrival = datetime.fromisoformat(source.initial_game["eta"])
    before = _business_state(store)
    ask = _deliver_replay_message(channel, events_path, CASE, first)
    question = _unique_task(store, LATE_ARRIVAL_QUESTION_TASK_TYPE)
    host_notice = _receipt_pair(store, channel, question, first.sent_at)
    early_reminder_count = len([task for task in store.scheduled_tasks.values() if task.task_type == TABLE_ETA_REMINDER_TASK_TYPE])
    schedule = _deliver_replay_message(channel, events_path, CASE, second)
    reminder = _unique_task(store, TABLE_ETA_REMINDER_TASK_TYPE)
    no_early_notice = not _receipt_pair(store, channel, reminder, second.sent_at)
    host_answer = host_update = update = host_response = host_retry = recipient_round = None
    if host_notice:
        host_at = second.sent_at + timedelta(minutes=1)
        if controlled_reply:
            host_answer = MessageEnvelope("control:0022:organizer-answer", host_notice["recipient_id"],
                "那桌可以等到八点零三左右，先别留位，到时候还是看人齐没齐。",
                host_at, "private", AGENT_ID, quoted_message_id=host_notice["message_id"])
        else:
            host_answer, recipient_round = _model_recipient_reply(
                recipient_actor, personas, channel, source, host_notice, host_at, events_path)
    if host_answer:
        phase = "controlled-organizer-reply" if controlled_reply else "model-organizer-reply"
        host_response = _deliver_replay_message(channel, events_path, f"{CASE}:{phase}", host_answer)
        host_response, host_retry = _resume_host_gate_retry(store, channel, host_answer, host_response, arrival, events_path)
        update = _unique_task(store, LATE_ARRIVAL_UPDATE_TASK_TYPE)
        update_at = datetime.fromisoformat(host_retry["retry_at"]) if host_retry else host_answer.sent_at
        host_update = _receipt_pair(store, channel, update, update_at)
    observed = None
    if reminder:
        with using_clock(lambda: arrival):
            # 到点前用独立 Store 连接读任务和同一桌的新状态。
            reopened = SQLiteAgentStore(store.path)
            with closing(reopened._connection):
                saved = reopened.scheduled_tasks[reminder.task_id]
                observed = late_arrival_delivery_context(reopened, saved, at=arrival)
        channel.deliver_late_arrival_notice(reminder.task_id, source_message_id="control:0022:eta", sent_at=arrival)
        duplicate = channel.deliver_late_arrival_notice(reminder.task_id, source_message_id="control:0022:retry",
                                                         sent_at=arrival + timedelta(seconds=1))
    else:
        duplicate = []
    with using_clock(lambda: arrival):
        reopened = SQLiteAgentStore(store.path)
        with closing(reopened._connection):
            durable = {kind: _unique_task(reopened, kind) for kind in TASK_TYPES}
            after = _business_state(reopened)
            eta_notice = _receipt_pair(reopened, channel, durable[TABLE_ETA_REMINDER_TASK_TYPE], arrival)
            durable_host_notice = _receipt_pair(reopened, channel, durable[LATE_ARRIVAL_QUESTION_TASK_TYPE], arrival)
            durable_host_update = _receipt_pair(reopened, channel, durable[LATE_ARRIVAL_UPDATE_TASK_TYPE], arrival)
            original_inputs = {}
            for name, source_turn, response, task, source_key, trace_key in (
                ("wait_question", first, ask, question, "source_message_id", "source_trace_id"),
                ("eta_reminder", second, schedule, reminder, "source_message_id", "source_trace_id"),
                ("organizer_answer", host_answer, host_response, durable[LATE_ARRIVAL_QUESTION_TASK_TYPE],
                 "evidence_message_id", "evidence_trace_id"),
            ):
                if task and source_turn and response and task.payload.get(trace_key) == response.get("trace_id"):
                    original_inputs[name] = _input_source_binding(reopened, channel, source_turn,
                        task.payload.get(source_key), task.payload.get(trace_key))
    registry = channel.runtime.tool_gateway.tools
    tools = [tool for run in (ask, schedule) for tool in _successful_tools(run)]
    expected_tools = {"request_late_arrival", "schedule_table_eta_reminder", CUSTOMER_VISIBLE_CONTENT_REVIEW_TOOL_NAME}
    exacts = [{match["game"]["game_id"] for match in tool["result"]["matches"] if match["match_kind"] == "exact"}
              for tool in tools if tool["name"] == "search_current_games" and tool["result"]["lookup_scope"] == "specific_table"
              and not tool["result"].get("selection_truncated")]
    actual_replies = [next((row for row in run["archive_outputs"] if row["recipient_id"] == GUEST
                           and row["text"] == run["final_reply"]), None) for run in (ask, schedule)]
    recorded_question = durable[LATE_ARRIVAL_QUESTION_TASK_TYPE]
    outcome = recorded_question.payload.get("decision") if recorded_question else None
    answered = outcome in {"accepted", "declined"}
    outcome_delivered = bool(host_update and durable_host_update == host_update and update.aggregate_id == game_id
                             and update.payload.get("decision") == outcome and original_inputs.get("organizer_answer"))
    inbound = next((row for row in channel.events_for(host_answer.sender_id)
                    if row["message_id"] == host_answer.message_id and row["direction"] == "inbound"), None) if host_answer else None
    checks = {
        "both_exact_source_turns_delivered": _delivered_reply(ask, first) and _delivered_reply(schedule, second),
        "same_original_table_queried_each_turn": len(exacts) >= 2 and all(exact == {game_id} for exact in exacts),
        "one_approximate_wait_question_delivered_to_organizer": bool(host_notice and durable_host_notice == host_notice
            and question.aggregate_id == game_id and question.subject_id == HOST
            and original_inputs.get("wait_question")
            and stated_arrival_estimate(host_notice["text"], sent_at=first.sent_at, estimate=arrival)),
        "no_reminder_before_request_or_eta": early_reminder_count == 0 and no_early_notice,
        "one_reminder_bound_to_requester_table_eta_and_conditions": bool(reminder and reminder.aggregate_id == game_id
            and reminder.subject_id == GUEST and reminder.due_at == arrival
            and original_inputs.get("eta_reminder") and reminder.payload["condition"] == "not_ready_or_no_seat"),
        "eta_reread_and_actual_private_receipt": bool(observed and observed["reminder_status"] == "not_ready"
            and observed["reminder_remaining_seats"] == 3 and eta_notice and eta_notice["source_message_id"] == "control:0022:eta"
            and datetime.fromisoformat(eta_notice["sent_at"]) == arrival),
        "no_duplicate_or_other_recipient": not duplicate and not channel.events_for(BYSTANDER)
            and (host_answer is None or sum(row["message_id"] == host_answer.message_id
                 for row in channel.events()) == 1)
            and (host_retry is None or host_retry["retry_receipt_count"] == 1)
            and all(row["kind"] == "private" and row["recipient_id"] in {HOST, GUEST}
                    for row in channel.events() if row["direction"] == "outbound"),
        "no_seats_opening_rooms_or_other_business_writes": before == after and all(
            tool["name"] in expected_tools or registry[tool["name"]].execution_mode == "read_only" for tool in tools),
    }
    if controlled_reply:
        checks["controlled_organizer_answer_delivered_to_requester"] = outcome == "accepted" and outcome_delivered
    else:
        model_decision = (recipient_round or {}).get("decision") or {}
        model_action = (model_decision.get("action") or {}).get("action")
        checks["organizer_model_responded_to_own_delivery"] = bool(
            recipient_round and recipient_round["visible_receipt_verified"] and model_decision["source"] == "model"
            and model_decision["status"] == "valid" and (
                model_action in {"wait", "leave"} and inbound is None
                or model_action == "send" and inbound and inbound["text"] == model_decision["action"]["text"]
                and inbound["recipient_id"] == AGENT_ID and inbound["sender_id"] == recipient_round["recipient_id"]))
        checks["organizer_outcome_preserves_delivery_boundary"] = (
            outcome_delivered if answered else not any((update, durable[LATE_ARRIVAL_UPDATE_TASK_TYPE], host_update, durable_host_update))
        )
    verdict = "inconclusive"
    if all(checks.values()) and answered and judge:
        evidence = [{"message_id": key, "text": item.text, "ledger_id": item.message_id, "sender": item.sender_id,
                     "recipient": item.recipient_id, "direction": "inbound", "sent_at": item.sent_at.isoformat()}
                    for key, item in (("ask", first), ("reminder_request", second), ("host_answer", host_answer))]
        evidence += [{"message_id": key, "text": row["text"], "ledger_id": row["message_id"], "sender": row["sender_id"],
                      "recipient": row["recipient_id"], "direction": row["direction"], "sent_at": row["sent_at"]}
                     for key, row in (("ask_reply", actual_replies[0]), ("host_notice", host_notice), ("reminder_reply", actual_replies[1]),
                                      ("host_update", host_update), ("eta_notice", eta_notice))]
        saved = durable[TABLE_ETA_REMINDER_TASK_TYPE]
        facts = {"message_id": "table", "game_id": game_id, "remaining_seats_at_eta": observed["reminder_remaining_seats"],
                 "planned_start_at": None, "start_time_kind": "asap_when_full", "seat_reserved": False,
                 "reminder_due_at": saved.payload["arrival_at"], "reminder_condition": saved.payload["condition"],
                 "reminder_recipient": saved.subject_id}
        verdict = _judge(judge, [*evidence, facts], events_path, controlled_reply=controlled_reply)
    return {"status": "failed" if not all(checks.values()) or verdict == "fail" else
            ("passed" if verdict == "pass" else "inconclusive"), "checks": checks, "reply_verdict": verdict,
        "source_game_id": SOURCE_ID, "replay_game_id": game_id, "source_sha256": source.initial_game["source_sha256"],
        "source_turns": source.initial_game["source_turns"], "historical_responses": source.initial_game["historical_responses"],
        "owner_trace_ids": [ask.get("trace_id"), schedule.get("trace_id")],
        "input_source_bindings": original_inputs,
        "actual_replies": actual_replies,
        "actual_receipts": {"host_question": host_notice, "requester_decision_update": host_update,
                            "requester_eta_reminder": eta_notice},
        "recipient_reply_mode": "controlled_input" if controlled_reply else "recipient_model",
        "recipient_outcome": outcome if answered else "pending",
        "recipient_inbound": inbound,
        "recipient_round": recipient_round,
        "recipient_input_gate_retry": host_retry,
        "durable_tasks": {kind: task.to_dict() if task else None for kind, task in durable.items()},
        "eta_check_at": arrival.isoformat(),
        **({"controlled_host_inbound": inbound, "controlled_host_gate_retry": host_retry,
            "controlled_extension": {"organizer_reply_at": host_answer.sent_at.isoformat() if host_answer else None,
                                     "eta_check_at": arrival.isoformat()}}
           if controlled_reply else {}),
        "eta_recheck": {"remaining_seats": observed["reminder_remaining_seats"], "status": observed["reminder_status"]}
        if observed else None}


def main() -> int:
    """各次运行创建独立目录，预检和固定答复对照均显式指定。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=_ARCHIVE)
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runtime_data/venue_simulation/next_candidate_exact_replays")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prepare-only", action="store_true")
    modes.add_argument("--controlled-reply", action="store_true", help="固定桌主答复只用于店家侧定向对照")
    args = parser.parse_args()
    source = _source(args.archive)
    run_kind = f"{CASE}-controlled" if args.controlled_reply else CASE
    run_dir = args.runs_dir / f"{run_kind}-{uuid.uuid4().hex[:10]}"
    if args.prepare_only:
        run_dir.mkdir(parents=True, exist_ok=False)
        store = SQLiteAgentStore(run_dir / "agent.sqlite3")
        with closing(store._connection):
            runtime, _ = build_runtime(store, "mock", seed=source.seed)
            channel = SandboxChannel(runtime, room_id="venue-group", identities=source.identities, archive_path=run_dir / "chat.sqlite3")
            game_id = _seed(store, channel, source)
            game = store.require_game(game_id)
            checks = {"source_hashes_verified": bool(source.initial_game["source_sha256"]),
                      "original_flexible_table_open": game.remaining_seats() == 3 and game.planned_start_at is None,
                      "no_initial_late_or_eta_tasks": not any(task.task_type in TASK_TYPES for task in store.scheduled_tasks.values())}
        report = {"status": "prepared" if all(checks.values()) else "failed", "run_dir": str(run_dir),
                  "checks": checks, "source_sha256": source.initial_game["source_sha256"]}
        (run_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    else:
        def execute(store, channel, source, game_id, events_path, *, judge=None):
            if args.controlled_reply:
                return _execute(store, channel, source, game_id, events_path, judge=judge, controlled_reply=True)
            actor, _ = _real_roles(_select_local_model("opencode-go", None, workers=1), force_opencode_role=True)
            people = {person.sender_id: person for person in read_personas(args.archive / "personas.json")
                      if person.sender_id in source.identities}
            report = _execute(store, channel, source, game_id, events_path, judge=judge,
                              recipient_actor=actor, personas=people)
            return report | {"recipient_model_execution": _model_execution(actor.client, timeout_seconds=actor.timeout_seconds)}

        report = _run_venue_replay(lambda: source, execute, run_dir, kind=run_kind, planner_low=False, clarify_consent=False,
            review_clarifications=True, seed_store=_seed, guard_writes=True, production_private_aggregation=True)
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return int(report["status"] != ("prepared" if args.prepare_only else "passed"))


if __name__ == "__main__":
    raise SystemExit(main())
