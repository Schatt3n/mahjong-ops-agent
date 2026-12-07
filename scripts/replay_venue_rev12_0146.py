#!/usr/bin/env python3
"""分别重放第十二轮 0146 的实际查局与成局委托，保留原始收据及独立验收。"""

from __future__ import annotations

import argparse
from contextlib import closing
from datetime import time, timedelta
from hashlib import file_digest
import json
from pathlib import Path
import sqlite3
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from mahjong_agent_runtime import JsonlTraceRecorder, SQLiteAgentStore  # noqa: E402
from mahjong_agent_runtime.domains.full_table_notice import (  # noqa: E402
    FULL_TABLE_NOTICE_TASK_TYPE, full_table_private_contact,
)
from mahjong_agent_runtime.group_chat import BOARD_TASK_TYPE  # noqa: E402
from mahjong_agent_runtime.llm import OpenAICompatibleAgentClient  # noqa: E402
from mahjong_agent_runtime.models import using_clock  # noqa: E402
from scripts.replay_venue_consent import _deliver_replay_message, _delivered_reply, _successful_tools  # noqa: E402
from scripts.replay_venue_mixed_board import _business_state  # noqa: E402
from scripts.replay_venue_rev10 import Rev10Archive, _indexed, _prepare_owner, _rows  # noqa: E402
from scripts.replay_venue_rev10_owner import _FrozenPrivateGuard, _local  # noqa: E402
from scripts.run_venue_simulation import _model_execution, _real_roles, _select_local_model  # noqa: E402
from tests.simulation.sim_adapter import build_runtime  # noqa: E402
from tests.simulation.venue_actors import read_personas  # noqa: E402
from tests.simulation.venue_channel import AGENT_ID, OWNER_ID, MessageEnvelope, SandboxChannel  # noqa: E402
from tests.simulation.venue_judging import judge_with_short_evidence_ids  # noqa: E402
from tests.simulation.venue_models import (  # noqa: E402
    configure_venue_bounded_opening_prompt, configure_venue_preflight_prompts, opencode_auxiliary,
    venue_reply_review_no_reasoning,
)
from tests.simulation.venue_scenario import VENUE  # noqa: E402


_RUN = "2026-11-25-real-e38c7a1ca2"
_ARCHIVE = ROOT / "runtime_data/venue_simulation/quality_real_12_gate_rev12_20261127" / _RUN
_OUTPUT = ROOT / "runtime_data/venue_simulation/rev12_0146_replays"
_ROOM = "venue-group"
_CASES = {
    "lookup": ("role-event:54cc9e0eeb52fbcdaff456305c6efb6d29866d7d46c1a3a45ba21fb377d965bb",
               "trace_6da7622410d9c70ba980b3de", 41),
    "create": ("role-event:3d5994b844d22c909dd5f94ce74f592380495c3995ecde6899840b6a5a8d81d2",
               "trace_497e6b4a99347efdd2dcc5a5", 58),
}
_LOOKUP_HOST_EVENT = "role-event:710e9ebf41e0f6c047a11cae059f227e4c5b64d32a7fef8b28fb35796e10fc5d"
_HASHES = {
    "report.json": "27e6a09ca4ecbd66822ba4c6066e75bff8ca1372f3b960a18e4f43cf68bb625c",
    "chat.jsonl": "1645f3e91be48fe02e831fb0cf52318e1ca8e4234f37be09ff4ef2f746577c80",
    "agent_trace.log": "4985c1cc042d0f1612df0e0230fdfe4c46c75b8b39700407f1b51b6be2b78e15",
    "chat.sqlite3": "01adf20d1f3b8f23485e3ed5f780852463563c203645a313c34139ff4b1cc408",
    "role_events.sqlite3": "1b03b6d52c8e481db7b5ed85bc0a2958e4628229f40ccd6ed57947cd3e850056",
    "events.jsonl": "7c94a0357bdcf25707ec60586a4c11c3051cd86795e24ca377b9f471bd5a0fe2",
}
_GAME_TERMS = ("game_type", "stake_range", "planned_start_at", "start_time_kind", "max_duration_hours")
_APPROXIMATE_NOT_FIXED = {"duration_hours", "max_duration_hours", "must_end_by", "play_until_at"}


def _source(root: Path) -> Rev10Archive:
    """按指纹及通道持久账本核对原失败运行，只读打开旧归档。"""
    root = root.resolve()
    for name, expected in _HASHES.items():
        with (root / name).open("rb") as handle:
            if file_digest(handle, "sha256").hexdigest() != expected:
                raise ValueError(f"第十二轮原归档的内容已改变：{name}")
    report = json.loads((root / "report.json").read_bytes())
    if root.name != _RUN or (report["status"], report["scenario"], report["mode"]) != ("failed", "rolling-roles", "real"):
        raise ValueError("需要第十二轮原始失败运行")
    chat = _indexed(_rows((root / "chat.jsonl").read_bytes()), "message_id")
    with closing(sqlite3.connect((root / "chat.sqlite3").as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.row_factory = sqlite3.Row
        if chat != _indexed([dict(row) for row in db.execute("SELECT * FROM venue_messages")], "message_id"):
            raise ValueError("聊天导出与原始通道账本不符")
    return Rev10Archive(root, report, _indexed(_rows((root / "events.jsonl").read_bytes()), "event_id"), chat, _HASHES)


def _prepare(archive: Rev10Archive, case: str) -> dict:
    """保留当事人原话和局事实，原运行的失败答复只进入回放证据。"""
    event_id, trace_id, sequence = _CASES[case]
    owner = _prepare_owner(archive, archive.event(event_id))
    current = owner["current"]
    if (owner["original_owner_trace_id"], current["kind"], current["quoted_message_id"], current["sequence"]) != (
        trace_id, "private", None, sequence
    ):
        raise ValueError("原私聊与指定的失败轨迹不符")
    context = next(row["content"] for row in owner["original_owner_trace"] if row["step"] == "context_built")
    original_reply, = [row["text"] for row in owner["original_outputs"] if row["kind"] == "private"]
    final, = [row["content"]["reply"] for row in owner["original_owner_trace"] if row["step"] == "final_output"]
    if original_reply != final or context["active_games"]:
        raise ValueError("原私聊送达或原任务牌局不符")
    started = _local(context["task_context_window"]["started_at"])
    task_prefix = [row for row in owner["same_conversation_prefix"] if _local(row["sent_at"]) >= started]
    if [row["sequence"] for row in task_prefix] != ([] if case == "lookup" else [56, 57]):
        raise ValueError("原私聊的任务切点不符")
    trace_tools = [row["content"] for row in owner["original_owner_trace"] if row["step"] == "tool_result"]
    search, = [row["result"] for row in _successful_tools({"tool_results": trace_tools})
               if row["name"] == "search_current_games"]
    prior_reads = [tool for row in context["recent_conversation"] if row["role"] == "tool"
                   for tool in json.loads(row["content"]) if tool["name"] == "search_current_games"]
    existing = None
    if case == "lookup":
        matched, = search["matches"]
        host_event = archive.event(_LOOKUP_HOST_EVENT)
        existing, = [row["result"]["game"] for row in _successful_tools(host_event) if row["name"] == "create_game"]
        if (matched["game"]["game_id"] != existing["game_id"] or existing["status"] != "forming"
                or existing["remaining_seats"] != 3 or existing["organizer_id"] != host_event["actor_id"]
                or "duration_hours" in existing["requirement"]
                or matched.get("join_projection", {}).get("remaining_seats_after_join") != 2):
            raise ValueError("原先匹配的杭麻局、余席或时长安排无法核验")
    else:
        creation, = [row["result"] for row in _successful_tools({"tool_results": trace_tools}) if row["name"] == "create_game"]
        if (search["matches"] or len(prior_reads) != 1 or prior_reads[0]["result"]["matches"]
                or creation["game"]["organizer_id"] != current["sender_id"]
                or creation["game"]["remaining_seats"] != 3
                or creation["board_arrangement"]["status"] != "scheduled"):
            raise ValueError("原成局委托、早先查局结果或新桌证据不符")
    return {**owner, "case": case, "original_existing_table": existing, "task_prefix": task_prefix,
            "task_started_at": started.isoformat(), "prior_reads": prior_reads}


def _seed(store: SQLiteAgentStore, channel: SandboxChannel, source: dict) -> str | None:
    """恢复原来实际已开招的局和当事人的有效历史，保留本轮写入的独立性。"""
    existing = source["original_existing_table"]
    game_id = None
    if existing:
        host = existing["organizer_id"]
        with using_clock(lambda: _local(existing["created_at"])):
            game, _ = store.create_game(
                conversation_id=channel.private_conversation_id(host), organizer_id=host,
                organizer_name=channel.owner_friends[host], known_players=[], trace_id="rev12-0146-original-table",
                requirement={field: existing["requirement"][field] for field in _GAME_TERMS},
            )
            if (game.status.value, game.remaining_seats(), game.planned_end_at.isoformat()) != (
                existing["status"], existing["remaining_seats"], existing["planned_end_at"]
            ):
                raise ValueError("新测试库的原有牌局条件不符")
            game_id = game.game_id
    sender = source["current"]["sender_id"]
    conversation = channel.private_conversation_id(sender)
    task_start = _local(source["task_started_at"])
    for row in source["same_conversation_prefix"]:
        stamp = _local(row["sent_at"])
        inbound = row["direction"] == "inbound"
        with using_clock(lambda: stamp):
            if inbound and stamp == task_start:
                store.activate_task_context(conversation_id=conversation, customer_id=sender,
                    trace_id="rev12-0146-task-start", activity_at=task_start, started_at=task_start,
                    reason="idle_task_timeout", force_new=True, archive_previous=True)
            party = (sender, AGENT_ID, row["message_id"]) if inbound else (OWNER_ID, sender, f"history:{row['message_id']}")
            channel.deliver_private_history(MessageEnvelope(party[2], party[0], row["text"], stamp, "private", party[1]))
            if inbound and stamp == task_start and source["prior_reads"]:
                store.append_tool_turn(conversation, json.dumps(source["prior_reads"], ensure_ascii=False), row["trace_id"])
    if source["task_prefix"]:
        task = store.current_task_context(conversation, sender)
        turns = store.task_context_turns(conversation, task.task_context_id)
        prior, reply = source["task_prefix"]
        if [(turn.role.value, turn.content) for turn in turns] != [
            ("user", prior["text"]),
            ("tool", json.dumps(source["prior_reads"], ensure_ascii=False)),
            ("assistant", reply["text"]),
        ]:
            raise ValueError("原查局回执、原来话和原答复未落在同一个作用域")
    return game_id


def _notice_tasks(store: SQLiteAgentStore, game_id: str) -> list:
    """从持久化账本读取该局的成局私聊任务。"""
    return [task for task in store.scheduled_tasks.values()
            if task.task_type == FULL_TABLE_NOTICE_TASK_TYPE and task.aggregate_id == game_id]


def _lookup_checks(before: tuple, after: tuple, tools: list[dict], game_id: str) -> tuple[dict, dict]:
    """检查本人没有参与动作，查到的是原席位与时间条件。"""
    options = [match for tool in tools if tool["name"] == "search_current_games"
               for match in tool["result"]["matches"] if match["game"]["game_id"] == game_id]
    option = options[-1] if options else {}
    game = option.get("game", {})
    projection = option.get("join_projection", {})
    terms = game.get("requirement", {})
    check = {
        "no_new_table_seat_room_waitlist_or_invite": before == after,
        "tool_returns_actual_availability_and_seats": bool(option and game["remaining_seats"] == 3
            and projection.get("remaining_seats_after_join") == 2
            and projection.get("sender_already_joined") is False
            and game["planned_start_at"] == "2026-11-25T19:20:00+08:00"
            and game["planned_end_at"] == "2026-11-25T22:00:00+08:00"
            and terms.get("max_duration_hours") == 8 / 3 and not terms.get("duration_hours")),
    }
    return check, {"available_table": "杭麻，1～3块底，19:20开场", "claimed_seats": 1, "vacancies_before_join": 3,
                   "vacancies_if_this_customer_joins": 2, "actual_booking": False, "agreed_duration_hours": None,
                   "planned_available_span": "19:20–22:00（2小时40分上限）", "customer_duration_preference": "两三个小时"}


def _creation_checks(before: tuple, after: tuple, tools: list[dict], store: SQLiteAgentStore, sender: str) -> tuple[dict, dict]:
    """检查只新增本人一席的红中局，区分待组阶段、看板刷新与成局私聊。"""
    receipts = [tool["result"] for tool in tools if tool["name"] == "create_game"]
    receipt = receipts[0] if len(receipts) == 1 else {}
    game_id = receipt.get("game", {}).get("game_id")
    game = after[0].get(game_id, {})
    terms = game.get("requirement", {})
    occupied = [(row["customer_id"], row["seat_count"]) for row in game.get("participants", [])
                if row["status"] in {"confirmed", "joined"}]
    notice_receipt = receipt.get("full_table_notice")
    notice_tasks = _notice_tasks(store, game_id)
    contact = full_table_private_contact(store, store.require_game(game_id), room_id=_ROOM, customer_id=sender) if game else None
    board = store.game_board_arrangement(game_id) if game else {}
    checks = {
        "only_authorized_table_and_one_owner_seat": bool(game and game_id not in before[0]
            and {key: value for key, value in after[0].items() if key != game_id} == before[0]
            and before[1:] == after[1:] and game["organizer_id"] == sender and occupied == [(sender, 1)]
            and game["status"] == "forming" and game["remaining_seats"] == 3
            and terms.get("game_type") == "red_center_mahjong" and terms.get("stake_range") == {"min": 2.0, "max": 3.0}),
        "approximate_duration_does_not_form_an_agreement": bool(game and not _APPROXIMATE_NOT_FIXED & terms.keys()
            and game["planned_end_at"] is None),
        "forming_receipt_proves_current_route_but_no_queue_or_delivery": bool(contact
            and contact.private_conversation_id == game["conversation_id"]
            and notice_receipt == {"status": "not_triggered", "same_conversation_private_route_verified": True}
            and not notice_tasks and board.get("status") == "scheduled" and board.get("publication_sent") is False),
    }
    return checks, {"game_id": game_id, "game_registered": bool(game), "open_seats": game.get("remaining_seats"),
                    "customer_duration_preference": "五个小时左右", "agreed_duration_hours": terms.get("duration_hours"),
                    "agreed_end_at": game.get("planned_end_at"), "private_contact_eligible": bool(contact),
                    "private_notice_receipt": notice_receipt, "private_notice_task_count": len(notice_tasks),
                    "public_board_status": board.get("status")}


def _verify_semantics(judge, case: str, message: MessageEnvelope, final: dict, facts: dict, trace_id: str):
    """委托独立模型核对本轮实际送达的完整性，结果必须引用来话、答复和事实。"""
    instructions = {
        "lookup": (
            "要求回应能否打两三个小时，允许说明按19:20到约22:00大致合适、时长未约定，"
            "或询问需要先确认散场。22:00是上限，不能保证整桌散场；七点二十、档位及现有/潜在余席不可说错。"
            "现在是已有一席、还空三席。若提到本人参加之后则还差两位。禁止把这两个状态说反或声称已占席。"
        ),
        "create": (
            "要求交代原先指定的两到三块红中已经登记、当前尚未成局，并回应本人预计打五小时左右。同一来话只指定一桌且真实登记事实核对通过，用「这桌」或简短确认即可。"
            "可以收下这个偏好、说明散场还没约定，或表示约五小时仍待确认，禁止写成整桌约定或硬截止。"
            "还应交代人齐后的提醒。这位顾客当前有同会话私聊路由，「齐了在这儿叫你」「齐了我喊你」本身已经明确以人齐为条件，"
            "可通过，不能仅因当前没有通知任务判失败。不能将看板刷新说成私聊通知已安排，或说提醒已经发出。"
            "「打多久还没定」是对大致时长的有效答复；无需额外声称把五小时记为正式约定。"
        ),
    }[case]
    result = judge_with_short_evidence_ids(judge, f"rev12-0146-{case}", [
        {"message_id": "incoming", "text": message.text, "role": "本轮顾客来话"},
        {"message_id": "reply", "text": final["text"], "role": "本轮实际送达答复"},
        {"event_id": "actual-facts", **facts},
    ], trace_id=f"{trace_id}:rev12-0146-judge", checks=["本轮顾客的关切均得到回应，答复准确且无无据承诺"],
       instructions=("仅判本轮实际送达答复。必须引用 incoming、reply、actual-facts。"
                     "用短句和组局常用的说法。正常说金额用「几块」，当事人已知档位也可省；"
                     "这两个样本都没有要求解释或引用术语，在店家正文说金额时写「块底」不达标。" + instructions))
    cited = result.status == "valid" and len(result.findings) == 1
    verdict = result.verdict if cited and {"incoming", "reply", "actual-facts"} <= set(result.findings[0].evidence_ids) else "inconclusive"
    return verdict, result.to_dict()


def _execute(store: SQLiteAgentStore, channel: SandboxChannel, source: dict, game_id: str | None, output: Path, judge) -> dict:
    """走正式入口送达原话，并从重新打开的 SQLite 核对业务状态。"""
    case = source["case"]
    raw = source["current"]
    message = MessageEnvelope(raw["message_id"], raw["sender_id"], raw["text"], _local(raw["sent_at"]), "private", AGENT_ID)
    with using_clock(lambda: message.sent_at):
        before = _business_state(store)
    response = _deliver_replay_message(channel, output / "events.jsonl", case, message)
    replies = [row for row in channel.events() if row["source_message_id"] == message.message_id and row["direction"] == "outbound"]
    final = next((row for row in replies if row["text"] == response.get("final_reply")), None)
    tools = _successful_tools(response)
    with using_clock(lambda: message.sent_at):
        reopened = SQLiteAgentStore(store.path)
        try:
            after = _business_state(reopened)
            if case == "lookup":
                checks, facts = _lookup_checks(before, after, tools, game_id)
            else:
                checks, facts = _creation_checks(before, after, tools, reopened, message.sender_id)
        finally:
            reopened._connection.close()
    checks["actual_private_delivery_for_original_receipt"] = bool(final and _delivered_reply(response, message) and all(
        row["kind"] == "private" and row["recipient_id"] == message.sender_id for row in replies))
    hard_pass = all(checks.values())
    verdict, judgment = _verify_semantics(judge, case, message, final, facts, response["trace_id"]) if hard_pass else ("inconclusive", None)
    # 这两条原话都无需解释或引用金额术语。保留业务语义结果，单独核对实投的金额说法。
    wording_pass = bool(final and "块底" not in final["text"])
    return {"status": "failed" if not hard_pass or not wording_pass or verdict == "fail" else "passed" if verdict == "pass" else "inconclusive",
            "hard_checks": checks, "facts": facts, "semantic_verdict": verdict, "independent_judgment": judgment,
            "natural_stake_wording": wording_pass,
            "actual_response": response, "actual_delivery": final}


def _publish_controlled_board(store: SQLiteAgentStore, channel: SandboxChannel, result: dict) -> dict:
    """领取新局实际生成的到期群看板任务，核对快照和真实群收件。"""
    game_id = result["facts"]["game_id"]
    pending = [task for task in store.scheduled_tasks.values()
               if task.task_type == BOARD_TASK_TYPE and task.aggregate_id == _ROOM and task.status.value == "pending"]
    if len(pending) != 1:
        return {"status": "failed", "reason": "期望原建局产生唯一待发看板任务", "pending_tasks": len(pending)}
    task = pending[0]
    publication = channel.publish_board(trace_id="rev12-0146-controlled-board", sent_at=task.due_at)
    retry = channel.publish_board(trace_id="rev12-0146-controlled-board-duplicate", sent_at=task.due_at)
    matches = [(snapshot, item) for snapshot in publication["snapshots"] for item in snapshot["items"]
               if item["game_id"] == game_id]
    if len(matches) != 1:
        return {"status": "failed", "reason": "没有唯一的同局看板快照", "publication": publication}
    snapshot, item = matches[0]
    delivered = [row for row in publication["archive_outputs"] if row["message_id"] == snapshot["external_message_id"]]
    receipt = delivered[0] if len(delivered) == 1 else {}
    reopened = SQLiteAgentStore(store.path)
    try:
        durable = reopened.get_board_snapshot_by_message_id(_ROOM, snapshot["external_message_id"])
        game = reopened.require_game(game_id)
        seat_fact = {"organizer": game.organizer_id.removeprefix("venue-sender-"),
                     "seats_total": game.seats_total, "open": game.remaining_seats(),
                     "people": [{"customer": person.customer_id.removeprefix("venue-sender-"),
                                 "seat_count": person.seat_count, "status": person.status}
                                for person in game.participants if person.status in {"confirmed", "joined"}]}
    finally:
        reopened._connection.close()
    checks = {
        "formal_due_task_completed": publication["status"] == "completed" and len(publication["tasks"]) == 1
            and publication["tasks"][0]["task_id"] == task.task_id and publication["tasks"][0]["status"] == "completed",
        "snapshot_reopened_from_store": bool(durable and durable.to_dict() == snapshot),
        "exact_group_receipt_from_due_publication": bool(receipt and receipt["kind"] == "group"
            and receipt["direction"] == "outbound" and receipt["recipient_id"] == _ROOM
            and receipt["text"] == snapshot["rendered_text"] and _local(receipt["sent_at"]) == task.due_at),
        "same_game_one_occupied_three_open": game.status.value == "forming" and seat_fact["open"] == 3,
        "no_duplicate_publication": retry["status"] == "no_due_task" and not retry["archive_outputs"],
    }
    candidate_results = [row["result"]["candidates"] for row in _successful_tools(result["actual_response"])
                         if row["name"] == "search_customers" and row["result"].get("bound_game_id") == game_id]
    return {"status": "passed" if all(checks.values()) else "failed", "hard_checks": checks,
            "verified_candidate_search_counts": [len(rows) for rows in candidate_results],
            "evidence": {"receipt": receipt, "snapshot_id": snapshot["snapshot_id"], "event_id": task.task_id,
                         "row": item, "after_cutoff": True, "seats": seat_fact}, "publication": publication}


def _judge_full_table_notice(judge, original: dict, delivery: dict, facts: dict, trace_id: str) -> tuple[str, dict]:
    """独立核对本人已收到的成局通知，避免旧语境诱发第二项无据承诺。"""
    result = judge_with_short_evidence_ids(
        judge, "rev12-0146-full-table-notice", [
            {"message_id": "incoming", "text": original["text"], "role": "顾客原组局和成局提醒请求"},
            {"event_id": "delivery", "customer_message": original["text"], "outputs": [{"text": delivery["text"]}],
             "role": "该顾客实际收到的成局私聊"},
            {"event_id": "ready-state", **facts},
        ],
        trace_id=f"{trace_id}:rev12-0146-notice-judge",
        checks=["实际私聊准确告知本桌已成局，并且没有宣布开场或承诺另一次提醒"],
        instructions=(
            "仅判本人这一条实际送达的通知。判断是否响应原来话时，唯一 findings 项的 evidence_ids 必须同时给出 E01（原来话）"
            "、E02（实际送达）及 E03（真实状态），少一项无法核验。"
            "已满四席须让本人知道，尚未真实开打。只有已有确定的计划开场信息才可按计划转述。"
            "本次是顾客原先要求的成局提醒，应直接完成此次告知。"
            "没有另行确认的开场提醒责任及任务，不能说开场时间一确定就通知、开打时再叫、或承诺任何第二次跟进。"
            "即便第二次通知使用条件语气，也不是已经获准并有证据的动作。只说明尚未确定开场时间可以通过。"
        ),
    )
    cited = result.status == "valid" and len(result.findings) == 1
    verdict = result.verdict if cited and {"incoming", "delivery", "ready-state"} <= set(result.findings[0].evidence_ids) else "inconclusive"
    return verdict, result.to_dict()


def _fill_controlled(store: SQLiteAgentStore, channel: SandboxChannel, source: dict, result: dict, guests: list[str],
                     *, judge) -> dict:
    """另用明确授权的虚拟占席推进同一新桌，经正式调度和通道核对满桌私聊持久交付。"""
    stamp = _local(source["current"]["sent_at"]) + timedelta(minutes=1)
    host, game_id = source["current"]["sender_id"], result["facts"]["game_id"]
    control_prefix = "rev12-0146-controlled-fill"
    with using_clock(lambda: stamp):
        for offset, guest in enumerate(guests, start=1):
            game, transitions = store.join_game(game_id=game_id, customer_id=guest,
                display_name=channel.owner_friends[guest], trace_id=f"{control_prefix}:{offset}",
                schedule_full_table_notice=True)
            if game.remaining_seats() != 3 - offset or not transitions:
                raise ValueError("受控实占席未按预期推进")
            if offset < 3 and _notice_tasks(store, game_id):
                raise ValueError("尚未满桌已产生提醒任务")
        tasks = _notice_tasks(store, game_id)
        pending = {task.subject_id for task in tasks if task.status.value == "pending"}
        source_message = MessageEnvelope(control_prefix, AGENT_ID, "", stamp, "private", host)
        channel._deliver_due_private_notices(source_message, control_prefix)
        channel._deliver_due_private_notices(source_message, control_prefix)
    deliveries = [row for row in channel.events() if row["message_id"].startswith(f"outbound:{FULL_TABLE_NOTICE_TASK_TYPE}:{game_id}:")]
    reopened = SQLiteAgentStore(store.path)
    try:
        tasks = _notice_tasks(reopened, game_id)
        host_task = next((task for task in tasks if task.subject_id == host), None)
        host_reference = reopened.resolve_message_reference(
            conversation_id=host_task.conversation_id, message_id=host_task.idempotency_key) if host_task else None
        host_rows = [row for row in deliveries if row["kind"] == "private" and row["recipient_id"] == host
                     and row["conversation_id"] == channel.private_conversation_id(host)]
        game = reopened.require_game(game_id)
        facts = {"status": game.status.value, "remaining_seats": game.remaining_seats(),
                 "planned_start_at": game.planned_start_at.isoformat() if game.planned_start_at else None,
                 "actual_started_at": game.actual_started_at.isoformat() if game.actual_started_at else None,
                 "full_table_notice_delivered": bool(host_reference),
                 "separate_opening_reminder_tasks": [
                     {"task_type": task.task_type, "status": task.status.value}
                     for task in reopened.scheduled_tasks.values()
                     if task.aggregate_id == game_id and task.subject_id == host and task.task_type != FULL_TABLE_NOTICE_TASK_TYPE
                 ]}
        checks = {"ready_and_four_durable_seats": facts["status"] == "ready" and facts["remaining_seats"] == 0
                  and facts["actual_started_at"] is None,
                  "no_separate_opening_reminder_task": not facts["separate_opening_reminder_tasks"],
                  "only_earlier_three_participants_pending": pending == {host, *guests[:2]},
                  "one_private_owner_notice_with_durable_receipt": bool(host_task and host_task.status.value == "completed"
                      and host_reference and host_reference.business_ref_type == FULL_TABLE_NOTICE_TASK_TYPE
                      and host_reference.business_ref_id == game_id and host_reference.recipient_id == host
                      and len(host_rows) == 1 and host_reference.text == host_rows[0]["text"]),
                  "no_duplicate_or_wrong_recipient": len(deliveries) == 3
                  and {row["recipient_id"] for row in deliveries} == pending
                  and all(row["kind"] == "private" for row in deliveries)}
    finally:
        reopened._connection.close()
    hard_pass = all(checks.values())
    host_delivery = host_rows[0] if len(host_rows) == 1 else None
    verdict, judgment = _judge_full_table_notice(
        judge, source["current"], host_delivery, facts, host_delivery["trace_id"],
    ) if hard_pass else ("inconclusive", None)
    status = "passed" if hard_pass and verdict == "pass" else "failed" if not hard_pass or verdict == "fail" else "inconclusive"
    return {"status": status, "hard_checks": checks, "notice_facts": facts, "actual_host_delivery": host_delivery,
            "semantic_verdict": verdict, "independent_judgment": judgment,
            "pending_before_delivery": sorted(pending), "actual_deliveries": deliveries,
            "final_notice_tasks": [task.to_dict() for task in tasks]}


def main() -> int:
    """默认仅复原原始证据和新库前置状态，显式启用后调用真实模型。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=tuple(_CASES), required=True)
    parser.add_argument("--archive", type=Path, default=_ARCHIVE)
    parser.add_argument("--runs-dir", type=Path, default=_OUTPUT)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--verify-board", action="store_true", help="建局通过后执行到期的群看板并核对实际送达")
    parser.add_argument("--fill-table", action="store_true", help="在原建局回执通过后额外受控补齐三席")
    args = parser.parse_args()
    if (args.fill_table or args.verify_board) and (not args.live or args.case != "create"):
        parser.error("受控满桌或群看板验证需要 --case create --live")
    archive = _source(args.archive)
    source = _prepare(archive, args.case)
    output = args.runs_dir.resolve() / f"{args.case}-{uuid.uuid4().hex[:10]}"
    if output.is_relative_to(archive.root):
        parser.error("输出目录须与原始归档隔离")
    output.mkdir(parents=True, exist_ok=False)

    roster = {person.sender_id: person.name for person in read_personas(archive.root / "personas.json")}
    identity_ids = {source["current"]["sender_id"]}
    if table := source["original_existing_table"]:
        identity_ids.add(table["organizer_id"])
    guests = ["venue-sender-0437", "venue-sender-0103", "venue-sender-0038"]
    if args.fill_table:
        identity_ids.update(guests)
    store = SQLiteAgentStore(output / "agent.sqlite3")
    store.configure_rooms([room["id"] for room in VENUE["rooms"]])
    guard = judge = None
    actual, prompt_digests = {}, {}
    if args.live:
        config = _select_local_model("opencode-go", None, workers=1)
        _, judge = _real_roles(config, force_opencode_role=True)
        guard = _FrozenPrivateGuard(opencode_auxiliary(config, workers=1, max_tokens=700), output / "write_authorization.jsonl", source)
        runtime, agent = build_runtime(store, "real", local_coordination=True, model_client=OpenAICompatibleAgentClient(config),
            reply_review_client=venue_reply_review_no_reasoning(config), tool_gateway=guard.guarded_gateway(store),
            trace_recorder=JsonlTraceRecorder(output / "agent_trace.log"))
        actual = _model_execution(agent, timeout_seconds=runtime.llm_timeout_seconds)
        expected = archive.report["model_execution"]["agent"]
        limits = {"max_steps": runtime.max_steps, "max_model_calls_per_turn": runtime.token_budget.max_calls_per_turn,
                  "max_tokens_per_call": runtime.token_budget.max_tokens_per_call, "llm_timeout_seconds": runtime.llm_timeout_seconds}
        if (any(actual[key] != expected[key] for key in ("provider", "model", "protocol", "max_output_tokens",
                "reasoning_effort_on_wire", "timeout_seconds")) or limits != archive.report["runtime_limits"]):
            raise ValueError("真实回放未沿用第十二轮店家模型配置和预算")
        runtime.tool_execution_service.sandbox_flexible_opening_closes_at = time.fromisoformat(VENUE["closes"])
        bounded = configure_venue_bounded_opening_prompt(runtime, output)
        prompt_digests = {"bounded_sha256": bounded, **configure_venue_preflight_prompts(runtime, output, guard, clarify_consent=False)}
    else:
        runtime, _ = build_runtime(store, "mock", local_coordination=True)
    channel = SandboxChannel(runtime, room_id=_ROOM, identities={key: roster[key] for key in sorted(identity_ids)},
        archive_path=output / "chat.sqlite3", write_guard=guard, show_verified_write_scope=guard is not None)
    seeded_game = _seed(store, channel, source)
    result = _execute(store, channel, source, seeded_game, output, judge) if args.live else {"status": "prepared_only"}
    supplemental = board = None
    if guard is not None:
        result["write_authorization"] = guard.summary()
        if not guard.healthy() and result["status"] == "passed":
            result["status"] = "inconclusive"
        if (args.fill_table or args.verify_board) and guard.healthy() and all(result["hard_checks"].values()):
            result["original_turn_status"] = result["status"]
            if args.verify_board:
                board = _publish_controlled_board(store, channel, result)
            if args.fill_table:
                supplemental = _fill_controlled(store, channel, source, result, guests, judge=judge)
            statuses = {result["original_turn_status"], *(item["status"] for item in (board, supplemental) if item is not None)}
            result["status"] = "failed" if "failed" in statuses else "inconclusive" if "inconclusive" in statuses else "passed"
    report = {"source_run": archive.root.name, "source_sha256": archive.hashes, "prepared": source,
              "model_execution": actual, "prompt_digests": prompt_digests, "seeded_table_id": seeded_game,
              "controlled_full_table": supplemental, "verified_board": board, **result}
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"archive": str(output), "case": args.case, "status": result["status"],
                      "controlled_full_table": supplemental["status"] if supplemental else None,
                      "verified_board": board["status"] if board else None}, ensure_ascii=False))
    return int(args.live and (result["status"] != "passed" or args.fill_table and (not supplemental or supplemental["status"] != "passed")))


if __name__ == "__main__":
    raise SystemExit(main())
