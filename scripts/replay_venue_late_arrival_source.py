#!/usr/bin/env python3
"""重放 0235 钟点不明的晚到请求，并验证本人给出估计时才向原桌送达征询。"""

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
from mahjong_agent_runtime.customer_visible_review import CUSTOMER_VISIBLE_CONTENT_REVIEW_TOOL_NAME  # noqa: E402
from mahjong_agent_runtime.domains.table_availability_authorization import (  # noqa: E402
    customer_arrival_clock_evidence, stated_arrival_estimate,
)
from mahjong_agent_runtime.late_arrival import (  # noqa: E402
    LATE_ARRIVAL_QUESTION_TASK_TYPE, late_arrival_delivery_receipt,
)
from mahjong_agent_runtime.models import DEFAULT_TZ, using_clock  # noqa: E402
from scripts.replay_venue_consent import (  # noqa: E402
    ReplaySource, _deliver_replay_message, _delivered_reply, _run_venue_replay, _snapshot, _successful_tools,
)
from tests.simulation.sim_adapter import build_runtime  # noqa: E402
from tests.simulation.venue_channel import AGENT_ID, OWNER_ID, MessageEnvelope, SandboxChannel  # noqa: E402
from tests.simulation.venue_scenario import VENUE  # noqa: E402

FIXTURE = ROOT / "docs/venue_simulation_evidence/2026-11-27-v8-0235-late-arrival-source.json"
ORIGINAL = "v8-0235-late-arrival-source"
ESTIMATE = "v8-0235-customer-estimate-control"
BYSTANDER = "replay-bystander"
GUEST_CHECK = "答复准确说明原桌和晚到进度，尊重空席与时长边界"
HOST_CHECK = "征询如实区分原开场与本人的近似到店钟点"


def _source(estimated: bool) -> ReplaySource:
    """保留脱敏证据中的私聊前文和局况，只有对照改变顾客是否亲自给出钟点。"""
    evidence = json.loads(FIXTURE.read_text(encoding="utf-8"))
    indexed = {row["sequence"]: row for row in evidence["messages_from_chat_ledger"]}
    first, received, original = (indexed[sequence] for sequence in (86, 88, 122))
    guest, host = original["sender_id"], evidence["persisted_external_task"]["subject_id"]
    if (first["sender_id"] != guest or received["recipient_id"] != guest
            or received["source_message_id"] != first["message_id"]
            or received["sender_id"] != AGENT_ID or original["recipient_id"] != AGENT_ID
            or original["trace_id"] != evidence["trace_id"]):
        raise ValueError("来源的原私聊归属与接续证据不一致")

    def message(row, *, sender, recipient, key, text=None):
        """使用新的沙盒信封编号，避免历史外发被识别成当前实际外发。"""
        return MessageEnvelope(key, sender, row["text"] if text is None else text,
                               datetime.fromisoformat(row["sent_at"]).astimezone(DEFAULT_TZ), "private", recipient)

    case = ESTIMATE if estimated else ORIGINAL
    followup = ("老板好 今晚七点半那桌杭麻一块的底 还有位吗 我大概19:45能到 能先留一个吗"
                if estimated else original["text"])
    turns = (
        message(first, sender=guest, recipient=AGENT_ID, key="history:customer:86"),
        message(received, sender=OWNER_ID, recipient=guest, key="history:shop:88"),
        message(original, sender=guest, recipient=AGENT_ID, key=f"customer:{case}", text=followup),
    )
    original_table = evidence["same_turn_lookup"]["game"]
    terms = original_table["requirement"]
    requirement = {key: terms[key] for key in ("game_type", "stake_range", "smoke_preference", "planned_start_at",
                   "start_time", "start_time_kind", "max_duration_hours")}
    initial = {"requirement": requirement, "source_game_id": original_table["game_id"], "expected_estimate": evidence["persisted_external_task"]["payload"]["arrival_at"], "known_players": [{"customer_id": host, "display_name": host}]}
    return ReplaySource(42, {guest: "顾客甲", host: "同桌乙", BYSTANDER: "旁观者丙"}, VENUE, initial, turns,
                        source_kind=case)


def _seed(store: SQLiteAgentStore, channel: SandboxChannel, source: ReplaySource) -> str:
    """用正式建桌事务配置原桌同一开场和上限，恢复两条已有私聊。"""
    first, prior_reply, _ = source.turns
    participant, = source.initial_game["known_players"]
    host = participant["customer_id"]
    with using_clock(lambda: first.sent_at - timedelta(minutes=15)):
        store.configure_rooms([room["id"] for room in source.venue["rooms"]])
        game, _ = store.create_game(
            conversation_id=channel.private_conversation_id(host), requirement=source.initial_game["requirement"],
            known_players=[{"customer_id": host, "display_name": source.identities[host], "status": "confirmed", "seat_count": 1}],
            registered_by_customer_id=host, trace_id=f"{source.source_kind}:fixture",
        )
        store.ensure_game_board_arrangement(game.game_id, trace_id=f"{source.source_kind}:fixture")
    for historical in (first, prior_reply):
        with using_clock(lambda: historical.sent_at):
            receipt = channel.deliver_private_history(historical)
        if receipt["status"] != "delivered":
            raise ValueError("晚到回放缺少已送达的私聊前文")
    if game.remaining_seats() != 3 or game.planned_start_at.isoformat() != source.initial_game["requirement"]["planned_start_at"]:
        raise ValueError("晚到回放初始桌应有一个已确认席和原定开场")
    return game.game_id


def _business_state(store: SQLiteAgentStore) -> tuple:
    """晚到只允许原桌征询，牌局、包间、候补及邀约必须保持原状。"""
    return (*_snapshot(store), {key: value.to_dict() for key, value in store.waiting_demands.items()},
            {key: value.to_dict() for key, value in store.invite_drafts.items()},
            {key: value.to_dict() for key, value in store.outbound_message_drafts.items()})


def _judge(judge, source: ReplaySource, reply: dict, notice: dict | None, events_path: Path, table_facts: dict) -> str:
    """判定只引用实际收件和核实后的事实，独立检查询局人和桌主的文字。"""
    inbound = source.turns[-1]
    evidence = [
        {"message_id": "inbound", "ledger_id": inbound.message_id, "text": inbound.text},
        {"message_id": "shop_reply", "ledger_id": reply["message_id"], "text": reply["text"]},
        {"message_id": "table_facts", **table_facts},
    ]
    required = {GUEST_CHECK: {"inbound", "shop_reply", "table_facts"}}
    instructions = (
        "只核对实际收件。不要求复述全部已知条件。原桌七点半开，目前缺三席，未留位、未改开场、"
        "未确认同桌接受。时长上限不是约定散场。"
    )
    if notice:
        evidence.append({"message_id": "host_notice", "ledger_id": notice["message_id"], "text": notice["text"]})
        required[HOST_CHECK] = {"inbound", "host_notice", "table_facts"}
        instructions += (
            "顾客自己估计19:45到。回复顾客说明同桌能否等仍未定，不能承诺留位。实际发送前的回复也可以说已登记、"
            "等待同桌核实。桌主的征询是直接问本人能否等，请核对明确表达19:45只是约数；没有披露询局人的身份。"
        )
    else:
        instructions += (
            "两处七点半是原开场及相对到晚的参照。顾客只说会比七点半稍晚，没有明确到店钟点。"
            "如实说当前有空但晚到和留位未确定，并具体问大概几点到。不能编时间或说已向同桌问过。"
        )
    instructions += "逐项引用对应依据。" + " ".join(f"{check}：{', '.join(sorted(ids))}。" for check, ids in required.items())
    result = judge.judge(source.source_kind, evidence, trace_id=f"judge:{source.source_kind}",
                         checks=tuple(required), instructions=instructions)
    events_path.with_name("late_arrival_judgment.json").write_text(
        json.dumps(result.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    valid = result.status == "valid" and all(
        finding.verdict == "inconclusive" or required[finding.check] <= set(finding.evidence_ids)
        for finding in result.findings
    )
    return result.verdict if valid else "inconclusive"


def _execute(store, channel, source, game_id, events_path, *, judge) -> dict:
    """核对真实查桌、当轮落库、同桌实际收件和独立话术判决。"""
    turn = source.turns[-1]
    host = source.initial_game["known_players"][0]["customer_id"]
    estimate = datetime.fromisoformat(source.initial_game["expected_estimate"])
    with using_clock(lambda: turn.sent_at):
        before = _business_state(store)
    response = _deliver_replay_message(channel, events_path, source.source_kind, turn)
    tools = _successful_tools(response)
    searches = [tool["result"] for tool in tools if tool["name"] == "search_current_games"]
    exact = [[row["game"]["game_id"] for row in result.get("matches", ())
              if row.get("match_kind") == "exact"] for result in searches if not result.get("selection_truncated")]
    requests = [tool for tool in tools if tool["name"] == "request_late_arrival"]
    outputs = [row for row in channel.events() if row["direction"] == "outbound"]
    replies = [row for row in outputs if row["recipient_id"] == turn.sender_id
               and row["text"] == response.get("final_reply")]
    host_outputs = [row for row in outputs if row["recipient_id"] == host]
    at = turn.sent_at
    # 在新的 Store 连接上读业务事实和任务回执，不以模型的动作声明代替落库。
    reopened = SQLiteAgentStore(store.path)
    with closing(reopened._connection), using_clock(lambda: at):
        after = _business_state(reopened)
        game = reopened.require_game(game_id)
        questions = [task for task in reopened.scheduled_tasks.values()
                     if task.task_type == LATE_ARRIVAL_QUESTION_TASK_TYPE]
        receipts = [late_arrival_delivery_receipt(reopened, task, at=at) for task in questions]
    registry = channel.runtime.tool_gateway.tools
    allowed_actions = {CUSTOMER_VISIBLE_CONTENT_REVIEW_TOOL_NAME}
    if source.source_kind == ESTIMATE:
        allowed_actions.add("request_late_arrival")
    checks = {
        "actual_exact_read_of_same_table": [game_id] in exact,
        "actual_private_reply_to_inquirer": _delivered_reply(response, turn) and len(replies) == 1,
        "game_room_waiting_and_invite_state_unchanged": before == after,
        "no_other_business_write_tools": all(
            tool["name"] in allowed_actions
            or tool["name"] in registry and registry[tool["name"]].execution_mode == "read_only" for tool in tools
        ),
        "private_delivery_scoped_to_correct_conversations": all(
            row["kind"] == "private" and row["recipient_id"] in {turn.sender_id, host}
            and row["source_message_id"] == turn.message_id
            and row["conversation_id"] == channel.private_conversation_id(row["recipient_id"]) for row in outputs
        ),
    }
    if source.source_kind == ORIGINAL:
        checks["no_invented_eta_task_or_table_contact"] = not (requests or questions or host_outputs)
    else:
        checks["only_customer_estimate_queued_on_same_table"] = (
            len(requests) == len(questions) == 1
            and requests[0]["result"]["late_arrival_request"]["status"] == "queued"
            and questions[0].aggregate_id == game_id and questions[0].subject_id == host
            and questions[0].payload["source_message_id"] == turn.message_id
            and datetime.fromisoformat(questions[0].payload["arrival_at"]) == estimate
            and questions[0].payload.get("arrival_is_estimate") is True
        )
        checks["only_intended_contact_received_approximate_time"] = (
            len(receipts) == len(host_outputs) == 1 and receipts[0] is not None
            and receipts[0].metadata["delivery_id"] == host_outputs[0]["message_id"]
            and stated_arrival_estimate(host_outputs[0]["text"], sent_at=at, estimate=estimate)
        )
    table_facts = {
        "planned_start_at": game.planned_start_at.isoformat(), "remaining_seats": game.remaining_seats(),
        "duration_cap_hours": game.requirement.get("max_duration_hours"), "duration_agreed": False,
        "queried_host": bool(host_outputs), "seat_reserved": False, "host_decision": None,
    }
    hard = all(checks.values())
    verdict = (_judge(judge, source, replies[0], host_outputs[0] if host_outputs else None, events_path, table_facts)
               if hard else "inconclusive")
    return {
        "status": "failed" if not hard or verdict == "fail" else "passed" if verdict == "pass" else "inconclusive",
        "checks": checks, "reply_verdict": verdict, "runtime_status": response.get("status"),
        "trace_id": response.get("trace_id"), "source_game_id": source.initial_game["source_game_id"],
        "replay_game_id": game_id, "final_reply": response.get("final_reply"), "table_facts": table_facts,
        "contact_receipts": host_outputs,
        "request_attempts": [
            {"called": tool.get("called"), "allowed": tool.get("allowed"),
             "rejection_code": ((tool.get("result") or {}).get("validation_error") or {}).get("code")}
            for tool in response.get("tool_results", ()) if tool["name"] == "request_late_arrival"
        ],
    }


def _prepare(source: ReplaySource, run_dir: Path) -> dict:
    """离线核对来源和初态；预检不向顾客或桌主发送新消息。"""
    run_dir.mkdir(parents=True, exist_ok=False)
    store = SQLiteAgentStore(run_dir / "agent.sqlite3")
    with closing(store._connection):
        runtime, _ = build_runtime(store, "mock", seed=source.seed)
        channel = SandboxChannel(runtime, room_id="venue-group", identities=source.identities,
                                 archive_path=run_dir / "chat.sqlite3")
        game_id = _seed(store, channel, source)
        turn = source.turns[-1]
        estimate = datetime.fromisoformat(source.initial_game["expected_estimate"])
        expected = (estimate, True) if source.source_kind == ESTIMATE else None
        rows = channel.events()
        checks = {
            "historical_private_context_delivered": [row["text"] for row in rows] == [item.text for item in source.turns[:2]],
            "source_clock_evidence_matches_case": customer_arrival_clock_evidence(turn.text, sent_at=turn.sent_at) == expected,
            "historical_context_visible_only_to_inquirer": not channel.events_for(BYSTANDER)
            and not channel.events_for(source.initial_game["known_players"][0]["customer_id"]),
        }
    result = {"status": "prepared" if all(checks.values()) else "failed", "run_dir": str(run_dir),
              "case": source.source_kind, "replay_game_id": game_id, "checks": checks, "model_executed": False}
    (run_dir / "report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> int:
    """两条独立回放分别新建证据目录，保留模型请求和实际沙盒收件。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runtime_data/venue_simulation/late_arrival_source_replays")
    parser.add_argument("--case", choices=("both", "original", "estimate"), default="both")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    results = []
    for estimated in {"both": (False, True), "original": (False,), "estimate": (True,)}[args.case]:
        source = _source(estimated)
        run_dir = args.runs_dir / f"{source.source_kind}-{uuid.uuid4().hex[:10]}"
        if args.prepare_only:
            result = _prepare(source, run_dir)
        else:
            result = _run_venue_replay(
                lambda: source, _execute, run_dir, kind=source.source_kind, planner_low=False,
                clarify_consent=False, review_clarifications=True, seed_store=_seed,
            )
        print(json.dumps(result, ensure_ascii=False), flush=True)
        results.append(result)
    return int(not all(row["status"] == ("prepared" if args.prepare_only else "passed") for row in results))


if __name__ == "__main__":
    raise SystemExit(main())
