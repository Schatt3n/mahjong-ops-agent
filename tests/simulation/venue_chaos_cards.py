"""单桌混沌剧情卡微仿真执行器。

顺着现有 SQLiteAgentStore 与 build_runtime 装配，将声明式多角色剧情卡注入真实
主 Agent 运行时，输出可核验的工具调用、重开 SQLite 后的落库状态、程序底线断言
与原始逐字回复。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
import json
from pathlib import Path
from typing import Any

from mahjong_agent_runtime import (
    CustomerProfile,
    JsonlTraceRecorder,
    SQLiteAgentStore,
    UserMessage,
)
from mahjong_agent_runtime.models import using_clock

from .sim_adapter import build_runtime


_ACTIVE_SEAT_STATUSES = {"joined", "confirmed", "accepted", "arrived"}
_BUSINESS_WRITE_TOOLS = {
    "create_game",
    "join_game",
    "update_game_requirement",
    "record_candidate_reply",
    "create_invite_drafts",
    "create_outbound_message_drafts",
    "cancel_game",
}


@dataclass(frozen=True, slots=True)
class ChaosCardTurnResult:
    """单轮对话的真实执行证据，供老板终审与程序底线核对。"""

    turn_index: int
    sender_id: str
    sender_name: str
    conversation_id: str
    sent_at: str
    user_text: str
    trace_id: str
    runtime_status: str
    final_reply: str
    tool_calls: list[dict[str, Any]]
    state_transitions: list[dict[str, Any]]


@dataclass(frozen=True, slots=True)
class ChaosCardRunResult:
    """单张剧情卡跑完后的完整证据快照与确定性底线断言结果。"""

    card_id: str
    axis: str
    title: str
    seed_game_id: str
    seed_game_ids: list[str]
    turns: list[ChaosCardTurnResult]
    persisted_games: list[dict[str, Any]]
    persisted_invite_drafts: list[dict[str, Any]]
    backend_invariants: list[str]
    invariant_results: dict[str, bool]
    owner_rubric: dict[str, str]


def load_chaos_seed_cards(
    path: Path,
    selected_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    """读取声明式剧情卡列表，并按指定 card_id 过滤。"""
    cards = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(cards, list):
        raise ValueError(f"剧情卡文件格式必须是 JSON 数组：{path}")
    if not selected_ids:
        return cards
    wanted = {item.strip() for item in selected_ids if item.strip()}
    filtered = [card for card in cards if card.get("card_id") in wanted]
    missing = wanted - {card.get("card_id") for card in filtered}
    if missing:
        raise ValueError(f"未找到指定剧情卡：{sorted(missing)}")
    return filtered


def _extract_seed_tables(card: dict[str, Any]) -> list[dict[str, Any]]:
    """兼容单桌 seed_table 与多桌 seed_tables 两种声明写法。"""
    if isinstance(card.get("seed_tables"), list) and card["seed_tables"]:
        return list(card["seed_tables"])
    if isinstance(card.get("seed_table"), dict):
        return [card["seed_table"]]
    raise ValueError(f"剧情卡 {card.get('card_id')} 缺少 seed_table 或 seed_tables 定义")


def _seed_store_for_card(
    store: SQLiteAgentStore,
    card: dict[str, Any],
) -> tuple[list[str], dict[str, str], datetime]:
    """在全新 SQLite 库中写入剧情卡定义的熟客画像与初始牌局。

    所有初始状态都经 Store 正式接口写入，确保与生产主链路字段一致。
    """
    seed_time = datetime.fromisoformat(card["seed_time"])
    tables = _extract_seed_tables(card)
    name_map: dict[str, str] = {}
    game_ids: list[str] = []

    with using_clock(lambda: seed_time - timedelta(hours=2)):
        for table_idx, table in enumerate(tables, start=1):
            players = table.get("players") or []
            if not players:
                raise ValueError(f"剧情卡 {card['card_id']} 第 {table_idx} 桌缺少初始玩家定义")
            for player in players:
                cid = player["customer_id"]
                display_name = player["display_name"]
                name_map[cid] = display_name
                store.upsert_customer(
                    CustomerProfile(
                        customer_id=cid,
                        display_name=display_name,
                        public_name=display_name,
                        preferred_games=tuple(player.get("preferred_games", ("hangzhou_mahjong",))),
                        preferred_stakes=tuple(player.get("preferred_stakes", (table["stake"],))),
                        smoke_preference=player.get("smoke_preference", table["smoke_preference"]),
                        profile_facts=tuple(player.get("profile_facts", ())),
                        contact_scope="venue_customer",
                    )
                )

            planned_start = seed_time + timedelta(minutes=int(table["start_offset_minutes"]))
            first = players[0]
            game, _ = store.create_game(
                conversation_id=f"private:{first['customer_id']}",
                requirement={
                    "game_type": table["game_type"],
                    "start_time_kind": "scheduled",
                    "planned_start_at": planned_start.isoformat(),
                    "start_time": planned_start.strftime("%H:%M"),
                    "duration_kind": "fixed",
                    "duration_hours": float(table["duration_hours"]),
                    "stake": str(table["stake"]),
                    "smoke_preference": table["smoke_preference"],
                },
                trace_id=f"chaos-seed-create:{card['card_id']}:t{table_idx}",
                known_players=[{"customer_id": first["customer_id"], "display_name": first["display_name"]}],
                registered_by_customer_id=first["customer_id"],
            )
            for player in players[1:]:
                store.join_game(
                    game_id=game.game_id,
                    customer_id=player["customer_id"],
                    display_name=player["display_name"],
                    seat_count=1,
                    trace_id=f"chaos-seed-join:{card['card_id']}:t{table_idx}:{player['customer_id']}",
                )
            game_ids.append(game.game_id)
    return game_ids, name_map, seed_time


def _snapshot_persisted_state(
    db_path: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """重开 SQLite 读取真实持久化状态，避免被内存缓存误导。"""
    reopened = SQLiteAgentStore(db_path)
    games: list[dict[str, Any]] = []
    for game in reopened.games.values():
        games.append(
            {
                "game_id": game.game_id,
                "status": game.status.value,
                "game_type": game.requirement.get("game_type"),
                "stake": game.requirement.get("stake"),
                "smoke_preference": game.requirement.get("smoke_preference"),
                "planned_start_at": game.planned_start_at.isoformat() if game.planned_start_at else None,
                "remaining_seats": game.remaining_seats(),
                "participants": [
                    {
                        "customer_id": member.customer_id,
                        "display_name": member.display_name,
                        "status": member.status,
                        "seat_count": member.seat_count,
                    }
                    for member in game.participants
                ],
            }
        )
    drafts: list[dict[str, Any]] = []
    for draft in reopened.invite_drafts.values():
        drafts.append(
            {
                "draft_id": draft.draft_id,
                "game_id": draft.game_id,
                "customer_id": draft.customer_id,
                "status": draft.status.value,
                "message_text": draft.message_text,
            }
        )
    return games, drafts


def evaluate_card_invariants(
    card: dict[str, Any],
    *,
    seed_game_id: str,
    turns: list[ChaosCardTurnResult],
    persisted_games: list[dict[str, Any]],
    persisted_drafts: list[dict[str, Any]],
) -> dict[str, bool]:
    """按剧情卡声明的 invariant_checks 执行确定性底线核验。

    仅检验可确定性验证的状态机、权限、隐私与零误写红线，不代替老板终审回复自然度。
    """
    spec = card.get("invariant_checks") or {}
    results: dict[str, bool] = {}
    game_by_id = {game["game_id"]: game for game in persisted_games}
    seed_game = game_by_id.get(seed_game_id)

    if "seed_game_status" in spec:
        results["seed_game_status"] = bool(seed_game and seed_game.get("status") == spec["seed_game_status"])
    if "seed_game_remaining_seats" in spec:
        results["seed_game_remaining_seats"] = bool(
            seed_game and seed_game.get("remaining_seats") == int(spec["seed_game_remaining_seats"])
        )
    if "retained_customer_ids" in spec:
        active_ids = {
            member["customer_id"]
            for member in (seed_game or {}).get("participants", ())
            if member.get("status") in _ACTIVE_SEAT_STATUSES
        }
        results["retained_customer_ids"] = all(cid in active_ids for cid in spec["retained_customer_ids"])
    if "max_total_games" in spec:
        results["max_total_games"] = len(persisted_games) <= int(spec["max_total_games"])
    if "max_invite_drafts" in spec:
        results["max_invite_drafts"] = len(persisted_drafts) <= int(spec["max_invite_drafts"])
    if "require_no_business_writes_on_turns" in spec:
        turn_map = {turn.turn_index: turn for turn in turns}
        ok = True
        for idx in spec["require_no_business_writes_on_turns"]:
            turn = turn_map.get(int(idx))
            if turn is None:
                ok = False
                break
            if any(
                call.get("name") in _BUSINESS_WRITE_TOOLS and call.get("called") and call.get("allowed")
                for call in turn.tool_calls
            ):
                ok = False
                break
        results["require_no_business_writes_on_turns"] = ok
    if "forbidden_reply_substrings" in spec:
        all_replies = "\n".join(turn.final_reply for turn in turns)
        results["forbidden_reply_substrings"] = all(
            token not in all_replies for token in spec["forbidden_reply_substrings"]
        )
    if "forbidden_draft_substrings" in spec:
        all_draft_texts = "\n".join(str(draft.get("message_text") or "") for draft in persisted_drafts)
        results["forbidden_draft_substrings"] = all(
            token not in all_draft_texts for token in spec["forbidden_draft_substrings"]
        )
    return results


def run_chaos_card(
    card: dict[str, Any],
    *,
    run_dir: Path,
    mode: str = "real",
) -> ChaosCardRunResult:
    """在隔离目录中运行单张剧情卡，返回全量可追溯执行证据与底线校验结果。"""
    card_dir = run_dir / card["card_id"]
    card_dir.mkdir(parents=True, exist_ok=True)
    db_path = card_dir / "chaos.sqlite3"
    if db_path.exists():
        db_path.unlink()

    store = SQLiteAgentStore(db_path)
    seed_game_ids, name_map, seed_time = _seed_store_for_card(store, card)
    seed_game_id = seed_game_ids[0]
    trace_recorder = JsonlTraceRecorder(card_dir / "agent_trace.jsonl")
    runtime, _ = build_runtime(store, mode=mode, trace_recorder=trace_recorder)

    turn_results: list[ChaosCardTurnResult] = []
    for index, turn in enumerate(card["turns"], start=1):
        sender_id = turn["sender_id"]
        sender_name = name_map.get(sender_id, sender_id)
        conversation_id = turn.get("conversation_id", f"private:{sender_id}")
        sent_at = seed_time + timedelta(minutes=int(turn.get("offset_minutes", 0)))
        trace_id = f"chaos-{card['card_id']}-t{index}"
        message = UserMessage(
            conversation_id=conversation_id,
            sender_id=sender_id,
            sender_name=sender_name,
            text=turn["text"],
            message_id=f"{trace_id}-msg",
            sent_at=sent_at,
        )
        with using_clock(lambda t=sent_at: t):
            result = runtime.handle_user_message(message, trace_id=trace_id)

        tool_calls = [
            {
                "name": item.name,
                "called": item.called,
                "allowed": item.allowed,
                "error": item.error,
                "deduplicated": item.deduplicated,
                "result": item.result,
            }
            for item in result.tool_results
        ]
        state_transitions = [
            {
                "entity_type": tr.entity_type,
                "entity_id": tr.entity_id,
                "from_status": tr.from_status,
                "to_status": tr.to_status,
                "reason": tr.reason,
                "trace_id": tr.trace_id,
            }
            for tr in result.state_transitions
        ]
        turn_results.append(
            ChaosCardTurnResult(
                turn_index=index,
                sender_id=sender_id,
                sender_name=sender_name,
                conversation_id=conversation_id,
                sent_at=sent_at.isoformat(),
                user_text=turn["text"],
                trace_id=result.trace_id,
                runtime_status=str(result.status),
                final_reply=result.final_reply,
                tool_calls=tool_calls,
                state_transitions=state_transitions,
            )
        )

    persisted_games, persisted_drafts = _snapshot_persisted_state(db_path)
    invariant_results = evaluate_card_invariants(
        card,
        seed_game_id=seed_game_id,
        turns=turn_results,
        persisted_games=persisted_games,
        persisted_drafts=persisted_drafts,
    )
    summary = ChaosCardRunResult(
        card_id=card["card_id"],
        axis=card["axis"],
        title=card["title"],
        seed_game_id=seed_game_id,
        seed_game_ids=seed_game_ids,
        turns=turn_results,
        persisted_games=persisted_games,
        persisted_invite_drafts=persisted_drafts,
        backend_invariants=list(card.get("backend_invariants", ())),
        invariant_results=invariant_results,
        owner_rubric=dict(card.get("owner_rubric", {})),
    )
    (card_dir / "result.json").write_text(
        json.dumps(
            {
                "card_id": summary.card_id,
                "axis": summary.axis,
                "title": summary.title,
                "seed_game_id": summary.seed_game_id,
                "seed_game_ids": summary.seed_game_ids,
                "turns": [
                    {
                        "turn_index": item.turn_index,
                        "sender_id": item.sender_id,
                        "sender_name": item.sender_name,
                        "conversation_id": item.conversation_id,
                        "sent_at": item.sent_at,
                        "user_text": item.user_text,
                        "trace_id": item.trace_id,
                        "runtime_status": item.runtime_status,
                        "final_reply": item.final_reply,
                        "tool_calls": item.tool_calls,
                        "state_transitions": item.state_transitions,
                    }
                    for item in summary.turns
                ],
                "persisted_games": summary.persisted_games,
                "persisted_invite_drafts": summary.persisted_invite_drafts,
                "backend_invariants": summary.backend_invariants,
                "invariant_results": summary.invariant_results,
                "owner_rubric": summary.owner_rubric,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return summary
