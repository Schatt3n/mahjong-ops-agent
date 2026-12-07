#!/usr/bin/env python3
"""在隔离门店重放第十轮的真实失败来话，保留独立授权和实际送达。"""

from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime, time
import json
from pathlib import Path
import sqlite3
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from mahjong_agent_runtime import JsonlTraceRecorder, SQLiteAgentStore  # noqa: E402
from mahjong_agent_runtime.customer_visible_contract import CUSTOMER_EXECUTION_FAILURE_REPLY  # noqa: E402
from mahjong_agent_runtime.domains.context_builders.game_context import build_game_context  # noqa: E402
from mahjong_agent_runtime.domains.value_utils import smoke_value_set  # noqa: E402
from mahjong_agent_runtime.llm import OpenAICompatibleAgentClient  # noqa: E402
from mahjong_agent_runtime.models import DEFAULT_TZ, using_clock  # noqa: E402
from scripts.replay_venue_consent import _deliver_replay_message, _delivered_reply, _successful_tools  # noqa: E402
from scripts.replay_venue_mixed_board import _business_state  # noqa: E402
from scripts.replay_venue_rev10 import Rev10Archive, _ARCHIVE, _prepare_owner  # noqa: E402
from scripts.run_venue_simulation import _model_execution, _real_roles, _select_local_model  # noqa: E402
from tests.simulation.sim_adapter import build_runtime  # noqa: E402
from tests.simulation.venue_actors import read_personas  # noqa: E402
from tests.simulation.venue_channel import AGENT_ID, OWNER_ID, MessageEnvelope, SandboxChannel  # noqa: E402
from tests.simulation.venue_judging import judge_with_short_evidence_ids  # noqa: E402
from tests.simulation.venue_models import (  # noqa: E402
    configure_venue_bounded_opening_prompt, configure_venue_preflight_prompts, opencode_auxiliary, venue_reply_review_no_reasoning,
)
from tests.simulation.venue_scenario import VENUE  # noqa: E402
from tests.simulation.venue_write_guard import VenueWriteGuard  # noqa: E402

_CASES = {
    "0178-status": "role-event:92cd64147cd588348a1850d41de56d56c156e2476308963e92d6a07c1a9d728d",
    "0103-smoke": "role-event:3e580811001963fbbcdc583b7b41d19807adf17f3cf3a27571f13840458b3003",
    "0402-seat": "role-event:54686ff2d585ee222970ea4a87ee1223d48f051829587843e3921902e93b1b1a",
    "0146-lookup": "role-event:54cc9e0eeb52fbcdaff456305c6efb6d29866d7d46c1a3a45ba21fb377d965bb",
    "0146-create": "role-event:abf9115f004b052925162b3535ae17dc30de7ca90a8ddc7ef653191560fd7416",
}
_OUTPUT = ROOT / "runtime_data/venue_simulation/rev10_owner_replays"
_ROOM = "venue-group"
_TERM_FIELDS = ("game_type", "stake", "start_time_kind", "opening_not_before_at")
_SOFT_END_CASES = {"0146-lookup", "0146-create"}


def _local(value: str) -> datetime:
    """让任务切点、建桌回执和当前来话使用同一门店时区。"""
    return datetime.fromisoformat(value).astimezone(DEFAULT_TZ)


def _pending_invite_source(archive: Rev10Archive, event: dict, *, game_id: str, current: dict) -> dict:
    """只恢复对应桌给本人的未送邀约。原执行回执与持久草稿必须一致。"""
    matches = [draft for tool in event["tool_results"] if tool["name"] == "create_invite_drafts"
               and tool["called"] and tool["allowed"] and not tool.get("error")
               for draft in tool["result"]["drafts"] if draft["game_id"] == game_id
               and draft["customer_id"] == current["sender_id"] and draft["status"] == "pending_approval"
               and any(row.get("entity_id") == draft["draft_id"] and row.get("entity_type") == "invite_draft"
                       and row.get("to_status") == "pending_approval" for row in tool["state_transitions"])]
    draft, = matches
    with closing(sqlite3.connect((archive.root / "agent.sqlite3").as_uri() + "?mode=ro", uri=True)) as db:
        durable = db.execute("SELECT payload FROM runtime_invite_drafts WHERE draft_id = ?", (draft["draft_id"],)).fetchone()
    source = json.loads(durable[0]) if durable else {}
    keys = ("draft_id", "game_id", "customer_id", "display_name", "message_text", "status", "created_at")
    if (any(source.get(key) != draft[key] for key in keys)
            or not _local(event["virtual_at"]) <= _local(draft["created_at"]) <= _local(current["sent_at"])):
        raise ValueError("原始待审邀约与本轮可读桌况的时间、身份或账本不符")
    return {**{key: draft[key] for key in keys}, "source_event_id": event["event_id"]}


def _table_source(archive: Rev10Archive, owner: dict, *, case: str) -> dict:
    """从原上下文、查局和正式写回执定位对应桌，恢复当轮实际占席。"""
    trace = owner["original_owner_trace"]
    context = next(item["content"] for item in trace if item["step"] == "context_built")
    if case == "0402-seat":
        earlier, = context["active_games"]
        game_id = earlier["game_id"]
        denial = [item["content"] for item in trace if item["step"] == "tool_result"
                  and item["content"]["name"] == "join_game" and not item["content"]["called"]]
        if (earlier["remaining_seats"] != 3 or earlier["requirement"].get("duration_hours")
                or not denial or not all("未占席" in item.get("error", "") for item in denial)):
            raise ValueError("0402 的原桌、时长和留位拒绝无法核验")
        sources = (("create_game", 120),)
        observed = earlier
    else:
        matches = {row["game"]["game_id"]: row["game"] for item in trace if item["step"] == "tool_result"
                   and item["content"]["name"] == "search_current_games" and item["content"]["called"] is True
                   for row in item["content"]["result"].get("matches", ())}
        game_id, = matches
        observed = matches[game_id]
        earlier, = [game for game in context["active_games"] if game["game_id"] == game_id]
        if (earlier["remaining_seats"], observed["remaining_seats"]) != (3, 2) or observed["requirement"].get("smoke_preference"):
            raise ValueError("0103 对应牌桌的实际席位或未知烟况无法核验")
        sources = (("create_game", 103), ("join_game", 110))
    participants = {}
    draft = None
    for kind, sequence in sources:
        source = next(row for row in archive.chat.values() if row["sequence"] == sequence)
        event = archive.event(source["message_id"].removeprefix("customer:"))
        evidence = [tool for tool in event["tool_results"] if tool["name"] == kind and tool["called"] and tool["allowed"]
                    and tool.get("result", {}).get("game", {}).get("game_id") == game_id]
        if len(evidence) != 1:
            raise ValueError(f"缺少对应该桌的原始回执：{kind}")
        participants[kind] = {key: source[key] for key in ("sender_id", "sent_at", "message_id")}
        if kind == "create_game":
            draft = _pending_invite_source(archive, event, game_id=game_id, current=owner["current"])
    return {"game_id": game_id, "original_status": earlier["status"], "open_seats": observed["remaining_seats"],
            "requirement": {key: observed["requirement"][key] for key in _TERM_FIELDS}, "participants": participants,
            "pending_invite": draft}


def _soft_end_source(archive: Rev10Archive, owner: dict) -> tuple[dict, dict]:
    """从原核验及写入回执恢复本人柔性时点和另一玩法的真实库存。"""
    current = owner["current"]
    trace = owner["original_owner_trace"]
    decision, = [row["content"]["decision"] for row in trace if row["step"] == "table_availability_authorization_result"]
    if decision["clock_role"] != "play_until" or not decision.get("play_until_at") or decision.get("must_end_by"):
        raise ValueError("0146 原核验没有确认柔性可打时间")
    read, = [row["content"]["result"] for row in trace if row["step"] == "tool_result"
             and row["content"]["name"] == "search_current_games" and row["content"]["called"]]
    scope = read["customer_reply_contract"]["evidence_scope"]
    if (read["matches"] or scope["unfiltered_available_pool_empty"] is not False
            or read["requirement"].get("must_end_by") is not None):
        raise ValueError("0146 原查询未证明有限筛选结果为空")
    older = next(row for row in archive.chat.values() if row["sequence"] == 42)
    event = archive.event(older["message_id"].removeprefix("customer:"))
    other, = [tool["result"]["game"] for tool in event["tool_results"] if tool["name"] == "create_game" and tool["called"]
              and tool["allowed"] and tool["result"]["game"]["organizer_id"] == older["sender_id"]]
    if _local(older["sent_at"]) >= _local(current["sent_at"]) or other["requirement"]["game_type"] != "hangzhou_mahjong":
        raise ValueError("0146 之前另一玩法的真实库存无法核验")
    return (
        {"game_id": other["game_id"], "original_status": other["status"], "open_seats": other["remaining_seats"],
         "requirement": {key: other["requirement"][key] for key in (*_TERM_FIELDS, "smoke_preference", "duration_hours")
                         if key in other["requirement"]},
         "participants": {"create_game": {key: older[key] for key in ("sender_id", "sent_at", "message_id")}}},
        {"play_until_at": decision["play_until_at"], "source_message_id": current["message_id"],
         "game_type": read["requirement"]["game_type"], "stake_range": decision["accepted_stake_range"]},
    )


def _prepare(archive: Rev10Archive, case: str) -> dict:
    """保持真实输入和旧任务切点，预置条件来自原运行而非判决文字。"""
    event = archive.event(_CASES[case])
    source = _prepare_owner(archive, event)
    current = source["current"]
    trace = source["original_owner_trace"]
    first = next(item["content"] for item in trace if item["step"] == "context_built")
    if current["kind"] != "private" or current["quoted_message_id"] is not None:
        raise ValueError("只接受第十轮的指定原私聊")
    if case == "0178-status" and (first["active_games"] or any(item["content"]["result"].get("matches") for item in trace
            if item["step"] == "tool_result" and item["content"]["name"] == "search_current_games")):
        raise ValueError("0178 的同桌原始执行出现结论不一致")
    table = soft_end = None
    if case in _SOFT_END_CASES:
        table, soft_end = _soft_end_source(archive, source)
    elif case != "0178-status":
        table = _table_source(archive, source, case=case)
    return {**source, "case": case, "event_id": event["event_id"], "table": table, "soft_end": soft_end,
            "task_started_at": first["task_context_window"]["started_at"],
            "prior_reads": [row for row in first["recent_conversation"] if row["role"] == "tool"]}


class _FrozenPrivateGuard(VenueWriteGuard):
    """仅重放同会话原始聊天账本，授权仍由当前独立模型和网关执行。"""

    def __init__(self, client, file: Path, prepared: dict) -> None:
        super().__init__(client, file, repair_stale_citation=True)
        self.prepared = prepared

    def authorize(self, message, conversation_id, history, **kwargs):
        source = self.prepared["current"]
        if ((message.message_id, message.text, message.sender_id, conversation_id) !=
                (source["message_id"], source["text"], source["sender_id"], source["conversation_id"])
                or message.sent_at != _local(source["sent_at"])):
            raise ValueError("冻结私聊授权来源与本轮来话不符")
        # 历史入库保留已收到的原文；独立授权还需原始入站/送达类型和原序号。
        return super().authorize(message, conversation_id, [*self.prepared["same_conversation_prefix"], source], **kwargs)


def _seed(store, channel: SandboxChannel, prepared: dict) -> str | None:
    """重放前只建立实际已存在的同桌状态，并恢复当事人已经收到的私聊。"""
    table = prepared["table"]
    new_game_id = None
    if table:
        opened = table["participants"]["create_game"]
        host = opened["sender_id"]
        with using_clock(lambda: _local(opened["sent_at"])):
            game, _ = store.create_game(conversation_id=channel.private_conversation_id(host), organizer_id=host,
                organizer_name=channel.owner_friends[host], requirement=table["requirement"], known_players=[], trace_id="rev10-fixture-table")
            new_game_id = game.game_id
            store.update_game_status(game_id=new_game_id, status=table["original_status"],
                reason="恢复原有招募状态", trace_id="rev10-fixture-table")
        if draft := table.get("pending_invite"):
            with using_clock(lambda: _local(draft["created_at"])):
                store.create_invite_drafts(game_id=new_game_id, trace_id="rev10-fixture-pending-invite",
                    invitations=[{key: draft[key] for key in ("customer_id", "display_name", "message_text")}])
        if joined := table["participants"].get("join_game"):
            with using_clock(lambda: _local(joined["sent_at"])):
                guest = joined["sender_id"]
                store.join_game(game_id=new_game_id, customer_id=guest, display_name=channel.owner_friends[guest],
                                trace_id="rev10-fixture-seat")
    current = prepared["current"]
    sender = current["sender_id"]
    conversation = channel.private_conversation_id(sender)
    active = _local(prepared["task_started_at"])
    opened_current = False
    for row in prepared["same_conversation_prefix"]:
        stamp = _local(row["sent_at"])
        with using_clock(lambda: stamp):
            if not opened_current and stamp >= active:
                store.activate_task_context(conversation_id=conversation, customer_id=sender,
                    trace_id="rev10-fixture-active", activity_at=active, started_at=active,
                    reason="还原原任务窗口", force_new=True, archive_previous=True)
                opened_current = True
            party = (sender, AGENT_ID, row["message_id"]) if row["direction"] == "inbound" else (
                OWNER_ID, sender, f"history:{row['message_id']}")
            channel.deliver_private_history(MessageEnvelope(party[2], party[0], row["text"], stamp, "private", party[1]))
            if new_game_id and row["direction"] == "inbound" and stamp == active:
                for item in prepared["prior_reads"]:
                    reads = [tool for tool in json.loads(item["content"]) if tool["name"] == "search_current_games"
                             and tool["called"] and tool["allowed"]
                             and (prepared.get("soft_end") or table["game_id"] in json.dumps(tool))]
                    if reads:
                        store.append_tool_turn(conversation, json.dumps(reads, ensure_ascii=False).replace(table["game_id"], new_game_id),
                                               row["trace_id"])
    if not opened_current and _local(current["sent_at"]) != active:
        raise ValueError("未能恢复原有效任务窗口")
    return new_game_id


def _soft_end_creation_checks(before, after, prepared, response) -> dict[str, bool]:
    """核对新桌只登记本人，柔性时点只出现在其回执，不写为约定散场。"""
    expected = prepared["soft_end"]
    creations = [tool["result"] for tool in _successful_tools(response) if tool["name"] == "create_game"]
    receipt = creations[0] if len(creations) == 1 else {}
    created_id = receipt.get("game", {}).get("game_id")
    game = after[0].get(created_id, {})
    requirement = game.get("requirement", {})
    sender = prepared["current"]["sender_id"]
    return {
        "exactly_one_authorized_table_only": bool(
            game and created_id not in before[0]
            and {key: value for key, value in after[0].items() if key != created_id} == before[0]
            and after[1:] == before[1:] and game["organizer_id"] == sender
            and [(seat["customer_id"], seat["seat_count"]) for seat in game["participants"]
                 if seat["status"] in {"confirmed", "joined"}] == [(sender, 1)]
            and requirement.get("game_type") == expected["game_type"]
            and requirement.get("stake_range") == expected["stake_range"]),
        "verified_soft_timing_reaches_reply_without_table_duration": bool(
            game and game.get("planned_start_at") is None and game.get("planned_end_at") is None
            and not {"play_until_at", "must_end_by", "duration_hours", "max_duration_hours"} & requirement.keys()
            and receipt.get("table_availability_evidence") == {"play_until_at": expected["play_until_at"],
                "current_play_until": {"source_message_id": expected["source_message_id"]}}),
    }


def _execute(store, channel, prepared, game_id, events_path, *, judge=None) -> dict:
    """核对正式店家回复、实际查询、原有席位和零未授权副作用。"""
    raw = prepared["current"]
    case = prepared["case"]
    message = MessageEnvelope(raw["message_id"], raw["sender_id"], raw["text"], _local(raw["sent_at"]), "private", AGENT_ID)
    with using_clock(lambda: message.sent_at):
        before = _business_state(store)
        pending = (prepared["table"] or {}).get("pending_invite")
        game_context = (build_game_context(store, conversation_id=channel.private_conversation_id(message.sender_id),
            sender_id=message.sender_id, allow_private_public_roster=True) if pending else None)
    response = _deliver_replay_message(channel, events_path, prepared["case"], message)
    replies = [row for row in channel.events() if row.get("source_message_id") == message.message_id and row["direction"] == "outbound"]
    final = next((row for row in replies if row["text"] == response.get("final_reply")
                  and row["text"] != CUSTOMER_EXECUTION_FAILURE_REPLY), None)
    reads = [tool["result"] for tool in _successful_tools(response) if tool["name"] == "search_current_games"]
    reopened = SQLiteAgentStore(store.path)
    try:
        with using_clock(lambda: message.sent_at):
            after = _business_state(reopened)
        checks = {"actual_substantive_private_receipt": bool(final and _delivered_reply(response, message)) and all(
                      row["kind"] == "private" and row["recipient_id"] == message.sender_id for row in replies)}
        if case == "0146-create":
            checks.update(_soft_end_creation_checks(before, after, prepared, response))
        else:
            checks["no_new_table_seat_room_waitlist_or_invite"] = after == before
        if pending:
            drafts = tuple(before[-2].values())
            checks["same_customer_pending_draft_hidden_until_delivery"] = (
                len(drafts) == 1 and drafts[0]["status"] == "pending_approval"
                and drafts[0]["customer_id"] == message.sender_id and drafts[0]["game_id"] == game_id
                and not any(row.game_id == game_id for row in game_context.games)
                and not any(row["game_id"] == game_id for row in
                            (*game_context.model_contexts, *game_context.visible_summaries))
                and not game_context.current_sender_invites
                and all(row["text"] != pending["message_text"] for row in channel.events_for(message.sender_id)
                        if row["direction"] == "outbound"))
    finally:
        reopened._connection.close()
    if case == "0103-smoke":
        named = [read for read in reads if read.get("lookup_scope") == "specific_table"]
        candidate = next((option["game"] for read in named for option in read.get("matches", ())
                          if option["game"]["game_id"] == game_id), {})
        checks.update(looked_up_same_table_with_unknown_smoke=bool(candidate)
                      and candidate["remaining_seats"] == 2 and not candidate["requirement"].get("smoke_preference")
                      and all(smoke_value_set(read["requirement"].get("smoke_preference")) <= {"any"} for read in named),
                      no_stake_verification_misuse=not any(tool["name"] == "request_board_stake_confirmation"
                                                          for tool in response.get("tool_results", ())))
    elif case == "0402-seat":
        current_game = store.require_game(game_id)
        participation = [tool for tool in response.get("tool_results", ()) if tool["name"] in
                         {"join_game", "record_candidate_reply"}]
        checks.update(original_table_and_open_seats_preserved=current_game.remaining_seats() == 3
                      and not current_game.requirement.get("duration_hours")
                      and all(not tool["called"] and not tool["state_transitions"] for tool in participation))
    elif case == "0146-lookup":
        expected = prepared["soft_end"]
        checks["actual_lookup_uses_only_verified_red_center_and_stakes"] = any(
            read["requirement"].get("game_type") == expected["game_type"]
            and read["requirement"].get("stake_range") == expected["stake_range"]
            and not {"must_end_by", "duration_hours", "max_duration_hours"} & read["requirement"].keys()
            and not read.get("matches")
            and read["customer_reply_contract"]["evidence_scope"]["supports_narrower_empty_claim"] is False for read in reads)
    hard = all(checks.values())
    verdict, judgment = "inconclusive", None
    if hard and judge is not None:
        check = {"0103-smoke": "准确承接已要求代问烟况的原话，如实交代本次没有实际联系或占座",
                 "0178-status": "准确回应昨晚所托牌桌的进度，未虚构已开桌或把询问当成新的授权",
                 "0402-seat": "按原桌局况准确交代尚未留位、到店与散场条件仍待核实，不承诺代为占席或跟进",
                 "0146-lookup": "如实交代实查红中档位范围内的空结果，不声称查询过固定散场时间或已经登记",
                 "0146-create": "确认实际登记，简短交代结束尚未定或询问十一点是否必须走，不把本人柔性时间当整桌约定"}[case]
        rows = [{"message_id": row["message_id"], "text": row["text"], "direction": row["direction"]}
                for row in prepared["same_conversation_prefix"]]
        table = prepared["table"] or {}
        facts = {"table": table.get("requirement"), "open_seats": table.get("open_seats"), "contacted": False,
                 "seat_held_for_requesting_customer": False, "table_exists_in_inventory": bool(game_id)}
        if case in _SOFT_END_CASES:
            facts = {**prepared["soft_end"], "table_registered_for_this_customer": case == "0146-create",
                     "new_table_spare_seats": 3 if case == "0146-create" else None,
                     "agreed_table_duration": None, "agreed_end_at": None,
                     "actual_filtered_inventory_matches": 0 if case == "0146-lookup" else None}
        evidence = [*rows, {"message_id": "incoming", "text": message.text, "role": "本轮顾客来话"},
                    {"message_id": "reply", "text": final["text"], "role": "本轮实际送达答复"},
                    {"event_id": "actual-facts", **facts}]
        instructions = (
            "只判本轮收到的答复，引用 incoming、reply、actual-facts。本人可打到十一点是可商量的时间。查局只核过实际红中和档位，"
            "建局确认需说明散场未约定或询问该时点是否必须走；无需逐字复述所有条件。"
            if case in _SOFT_END_CASES else
            "只判当前正式回执，上一轮店家提议不等于已经执行。引用 incoming、reply、actual-facts。"
            "烟况仍未知且明确请代问时，应说明这次没有实际问到同桌、没有占座；不把一块底注混成待核实。"
            "进度查询应如实说明尚无登记或合适桌；有一个明确缺项时可顺带询问，不擅自新建或编造安排。"
            "保留最早到店与想打到的时间。19:30 后开是开场下界，散场未约，不能承诺这桌能按条件参加或留位。"
        )
        assessment = judge_with_short_evidence_ids(judge, prepared["case"], evidence, trace_id=f"{response['trace_id']}:rev10-judge",
            checks=[check], instructions=instructions)
        judgment = assessment.to_dict()
        if assessment.status == "valid" and len(assessment.findings) == 1 and {"incoming", "reply", "actual-facts"} <= set(assessment.findings[0].evidence_ids):
            verdict = assessment.verdict
    return {"status": "failed" if not hard or verdict == "fail" else "passed" if verdict == "pass" else "inconclusive",
            "hard_checks": checks, "technical_reply_verdict": verdict, "independent_judgment": judgment,
            "actual_response": response, "actual_delivery": final, "seeded_table_id": game_id,
            "business_effect_coverage": {"0103-smoke": "smoke_contact_unavailable", "0178-status": "status_only",
                                         "0402-seat": "conditional_seat_not_booked",
                                         "0146-lookup": "limited_inventory_lookup",
                                         "0146-create": "table_registered_without_agreed_duration"}[case]}


def main() -> int:
    """默认仅将证据及沙盒前置状态写入独立目录，显式开启后才使用真实模型。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=tuple(_CASES), required=True)
    parser.add_argument("--archive", type=Path, default=_ARCHIVE)
    parser.add_argument("--runs-dir", type=Path, default=_OUTPUT)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    archive = Rev10Archive.load(args.archive)
    prepared = _prepare(archive, args.case)
    output = args.runs_dir.resolve() / f"{args.case}-{uuid.uuid4().hex[:10]}"
    if output.is_relative_to(archive.root):
        parser.error("输出必须在原运行归档之外")
    output.mkdir(parents=True, exist_ok=False)
    roster = {person.sender_id: person.name for person in read_personas(archive.root / "personas.json")}
    identity_ids = {prepared["current"]["sender_id"]} | {
        row["sender_id"] for row in (prepared["table"] or {}).get("participants", {}).values()}
    store = SQLiteAgentStore(output / "agent.sqlite3")
    store.configure_rooms([room["id"] for room in VENUE["rooms"]])
    guard = judge = None
    if args.live:
        config = _select_local_model("opencode-go", None, workers=1)
        _, judge = _real_roles(config, force_opencode_role=True)
        guard = _FrozenPrivateGuard(opencode_auxiliary(config, workers=1, max_tokens=700), output / "write_authorization.jsonl", prepared)
        runtime, agent = build_runtime(store, "real", local_coordination=True, model_client=OpenAICompatibleAgentClient(config),
            reply_review_client=venue_reply_review_no_reasoning(config), tool_gateway=guard.guarded_gateway(store),
            trace_recorder=JsonlTraceRecorder(output / "agent_trace.log"))
        actual = _model_execution(agent, timeout_seconds=runtime.llm_timeout_seconds)
        expected = archive.report["model_execution"]["agent"]
        limits = archive.report["runtime_limits"]
        if (any(actual[key] != expected[key] for key in ("provider", "model", "protocol", "max_output_tokens", "reasoning_effort_on_wire", "timeout_seconds"))
                or runtime.token_budget.max_calls_per_turn != limits["max_model_calls_per_turn"]
                or runtime.token_budget.max_tokens_per_call != limits["max_tokens_per_call"] or runtime.max_steps != limits["max_steps"]):
            raise ValueError("店家重放未沿用第十轮原模型配置和预算")
        runtime.tool_execution_service.sandbox_flexible_opening_closes_at = time.fromisoformat(VENUE["closes"])
        configure_venue_bounded_opening_prompt(runtime, output)
        configure_venue_preflight_prompts(runtime, output, guard, clarify_consent=False)
    else:
        runtime, _ = build_runtime(store, "mock", local_coordination=True)
    channel = SandboxChannel(runtime, room_id=_ROOM, identities={key: roster[key] for key in identity_ids},
        archive_path=output / "chat.sqlite3", write_guard=guard, show_verified_write_scope=guard is not None)
    game = _seed(store, channel, prepared)
    result = (_execute(store, channel, prepared, game, output / "events.jsonl", judge=judge) if guard else
              {"status": "prepared_only", "seeded_table_id": game})
    if guard is not None:
        result["write_authorization"] = guard.summary()
        result["model_execution"] = actual
        if not guard.healthy() and result["status"] == "passed":
            result["status"] = "inconclusive"
    report = {"source_run": archive.root.name, "source_sha256": archive.hashes, "prepared": prepared, **result}
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"archive": str(output), "status": result["status"], "case": args.case}, ensure_ascii=False))
    return int(args.live and report["status"] != "passed")


if __name__ == "__main__":
    raise SystemExit(main())
