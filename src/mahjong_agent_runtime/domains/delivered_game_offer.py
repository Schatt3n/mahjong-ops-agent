"""为真实送达的私聊讨论保存最小牌局引用，供任务空闲轮转后查局。"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from ..group_chat.topic_context import verified_group_board_reply_game_id, verified_group_reply_table
from ..models import DEFAULT_TZ, AgentAction, ConversationRole, ConversationTaskContext, Game, GameStatus, UserMessage, now
from ..stores import AgentStore
from .game_domain import OPENING_NOT_BEFORE, START_KIND_ASAP_WHEN_FULL
from .game_participants import join_projection
from .model_context import has_agreed_game_duration
from .stake_values import parse_number
from .value_utils import first_present_value, normalize_smoke_preference


DELIVERED_GAME_OFFER = "delivered_game_offer"
_RECENT_TURNS = 60
_OFFER_REQUIREMENT_FIELDS = (
    "game_type", "stake", "stake_range", "base_stake", "cap_score", "stake_label",
    "smoke_preference", "start_time_kind", "duration_kind", "duration_hours", "duration", "max_duration_hours",
    OPENING_NOT_BEFORE,
)


def _group_reply_tool_evidence(store: AgentStore, message: UserMessage, trace_id: str) -> list[dict[str, Any]]:
    """读取与本人本轮相同 trace 的原始回执；模型投影会省略精确匹配类型。"""
    turns = [turn for turn in store.recent_turns(message.conversation_id, _RECENT_TURNS)
             if turn.trace_id == trace_id and not turn.metadata.get("context_invalidated")]
    if not any(turn.role == ConversationRole.USER and turn.sender_id == message.sender_id
               and turn.metadata.get("source_message_id") == message.message_id for turn in turns):
        return []
    tools = []
    for turn in turns:
        if turn.role != ConversationRole.TOOL:
            continue
        try:
            rows = json.loads(turn.content)
        except (ValueError, TypeError):
            return []
        if isinstance(rows, list):
            tools.extend(rows)
    return tools


def seat_facts_for_reply(store: AgentStore, message: UserMessage, tool_results: list[dict[str, Any]], *,
                         trace_id: str) -> list[dict[str, Any]]:
    """从本轮末次查询或已验证的公开问答定位牌局，再从当前库核对人数。"""
    private = ordinary_private_message(message)
    if not private and (message.metadata or {}).get("source") != "group":
        return []
    quoted_game = None
    if not private:
        tool_results = _group_reply_tool_evidence(store, message, trace_id)
        quoted_game = verified_group_reply_table(store, message)
    query_index = latest_table_query_index(tool_results)
    if query_index is None:
        # 查询已经证明另一种范围、或本轮另建牌局时，不把引用的旧桌代入其回复。
        if private or any(entry.get("name") == "create_game" and entry.get("called") is True
                          and not entry.get("error") for entry in tool_results if isinstance(entry, dict)):
            return []
        if quoted_game is None:
            board_game_id = verified_group_board_reply_game_id(store, message)
            if board_game_id is None:
                return []
            try:
                quoted_game = store.require_game(board_game_id)
            except ValueError:
                return []
        fact = _current_reply_seat_fact(quoted_game)
        return [{**fact, "reply_table_reference_verified": True}] if fact else []
    query = tool_results[query_index]
    if (query.get("called") is not True or query.get("allowed") is not True or query.get("error")
            or not isinstance(query.get("result"), dict)):
        return []
    result = query["result"]
    if (result.get("selection_truncated")
            or isinstance(result.get("match_count"), int) and result["match_count"] > len(result.get("matches") or [])):
        return []
    options = []
    for key in ("matches", "alternatives", "nearby_options"):
        rows = result.get(key) or []
        if not isinstance(rows, list):
            return []
        options.extend(rows)
    if not private and (result.get("lookup_scope") != "specific_table" or len(options) != 1 or not result.get("matches")
                        or not isinstance(options[0], dict) or options[0].get("match_kind") != "exact"):
        return []
    # 查局后另建的桌可能有相同钟点，不能用既有候选核对新桌回复。
    if any(entry.get("name") == "create_game" and entry.get("called") is True and not entry.get("error")
           for entry in tool_results[query_index + 1:] if isinstance(entry, dict)):
        return []
    facts: dict[str, dict[str, Any]] = {}
    for option in options:
        observed = option.get("game") if isinstance(option, dict) else None
        game_id = observed.get("game_id") if isinstance(observed, dict) else None
        if not isinstance(game_id, str) or not game_id:
            return []
        if not private:
            if quoted_game is not None:
                if quoted_game.game_id != game_id:
                    return []
            elif verified_group_board_reply_game_id(store, message, exact_game_id=game_id) != game_id:
                return []
        try:
            game = store.require_game(game_id)
        except ValueError:
            return []
        fact = _current_reply_seat_fact(game)
        if not fact or _time_anchor(observed.get("planned_start_at")) != fact["planned_start_at"]:
            return []
        facts[game_id] = fact
        if private:
            # 只有私聊使用与本人绑定的加入后投影。群里仅复查所有人可读的当前人数。
            observed_join = option.get("join_projection")
            current_join = join_projection(game, sender_id=message.sender_id)
            if (isinstance(observed_join, dict) and observed_join == current_join
                    and current_join["requested_seats"] == 1 and not current_join["would_overfill_game"]):
                facts[game_id]["remaining_seats_after_join"] = current_join["remaining_seats_after_join"]
        else:
            facts[game_id]["reply_table_reference_verified"] = True
    return list(facts.values())


def _current_reply_seat_fact(game: Game) -> dict[str, Any] | None:
    """只提供仍可谈席位的牌局和匿名人数，不把已开打的局当成招募中。"""
    if game.status not in {GameStatus.FORMING, GameStatus.INVITING, GameStatus.READY} or game.actual_started_at:
        return None
    start = game.planned_start_at.astimezone(DEFAULT_TZ).isoformat() if game.planned_start_at else None
    return {"game_id": game.game_id, "status": game.status.value, "planned_start_at": start,
            "actual_started_at": None, "game_type": game.requirement.get("game_type") or game.requirement.get("requested_game"),
            "remaining_seats": game.remaining_seats(), "seats_total": game.seats_total}


def latest_table_query_index(tool_results: list[dict[str, Any]]) -> int | None:
    """保留正确范围的查询，排除被独立核验驳回而根本没执行的其他范围。"""
    for index in range(len(tool_results) - 1, -1, -1):
        entry = tool_results[index]
        if not isinstance(entry, dict) or entry.get("name") != "search_current_games":
            continue
        result = entry.get("result") or {}
        evidence = result.get("table_availability_evidence") or {}
        proposed, verified = result.get("lookup_scope"), evidence.get("lookup_scope")
        if (entry.get("called") is False and entry.get("allowed") is False
                and (result.get("validation_error") or {}).get("code") == "verified_table_availability_conflict"
                and {proposed, verified} == {"personal", "specific_table"}
                and not evidence.get("also_requests_personal_options")):
            continue
        return index
    return None


def game_offer_for_review(
    store: AgentStore, message: UserMessage, action: AgentAction, tool_results: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """用本轮最新成功查询与当前局况生成待审候选，不把规划器选择当成已送达推荐。"""
    if (not ordinary_private_message(message) or action.needs_human
            or action.objective_status not in {"waiting_user", "completed"}):
        return None
    query_index = latest_table_query_index(tool_results)
    latest_query = tool_results[query_index] if query_index is not None else None
    if (not latest_query or latest_query.get("called") is not True or latest_query.get("allowed") is not True
            or latest_query.get("error")):
        return None
    result = latest_query.get("result")
    if not isinstance(result, dict):
        return None
    matches = result.get("matches") or []
    self_avoided = result.get("self_avoided_game_notices") or []
    nearby = result.get("nearby_options") or []
    if result.get("alternatives"):
        return None
    if matches and nearby:
        return None
    reference_only = False
    if isinstance(matches, list) and len(matches) == 1:
        match = matches[0]
        if not isinstance(match, dict) or match.get("requires_timing_confirmation") is True:
            return None
        observed = match.get("game")
        if not isinstance(observed, dict):
            return None
        game_id = observed.get("game_id")
    elif not matches and isinstance(self_avoided, list) and len(self_avoided) == 1 and isinstance(self_avoided[0], dict):
        # 唯一命中的本人主动避嫌提醒桌也属于已送达的同桌提议，方便顾客口语同意时核验授权。
        game_id = self_avoided[0].get("game_id")
        observed = None
    elif not matches and not self_avoided and isinstance(nearby, list) and len(nearby) == 1 and isinstance(nearby[0], dict):
        # 唯一命中的临近时间备选桌只登记为只读引用（game_reference_only），
        # 不授予直接报名权限，但允许后续续聊与晚到协商沿同一 game_id 定位原桌。
        observed = nearby[0].get("game")
        if not isinstance(observed, dict):
            return None
        game_id = observed.get("game_id")
        reference_only = True
    else:
        return None
    # 只有查询和独立审查看到的具体一桌能建立引用；主模型未填可选槽位不构成证据缺失。
    proposed_id = action.objective_state.get("active_game_id")
    if not isinstance(game_id, str) or not game_id or (proposed_id is not None and proposed_id != game_id):
        return None
    game = _available_game(store, game_id, message)
    if game is None:
        return None
    game_terms = _offer_terms(game.to_dict())
    if observed is not None and _offer_terms(observed) != game_terms:
        return None
    return {"game_id": game_id, "terms": game_terms, **({"game_reference_only": True} if reference_only else {})}


def carried_game_reference_for_review(
    store: AgentStore,
    message: UserMessage,
    action: AgentAction,
    prior_offer: Any,
    tool_results: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """本轮未重查且未另建/改桌时，将上一轮有效单桌引用以只读身份送审续传。

    仅在等待客户续答（waiting_user）且原桌条件未变时续传 ``game_reference_only=True``；
    是否真正绑定到本轮送达回复仍由独立审查的 ``reviewed_game_reference_id`` 决定，
    若本轮已转聊其他话题则审查不会确认引用，从而自然失效。
    """
    if (not ordinary_private_message(message) or action.needs_human
            or action.objective_status != "waiting_user" or not isinstance(prior_offer, dict)):
        return None
    if any(
        isinstance(entry, dict)
        and entry.get("name") in {"search_current_games", "create_game", "join_game", "record_candidate_reply"}
        for entry in tool_results
    ):
        return None
    game_id = prior_offer.get("game_id")
    terms = prior_offer.get("terms")
    proposed_id = action.objective_state.get("active_game_id")
    if (not isinstance(game_id, str) or not game_id or not isinstance(terms, dict)
            or (proposed_id is not None and proposed_id != game_id)):
        return None
    game = _available_game(store, game_id, message)
    if game is None or _offer_terms(game.to_dict()) != terms:
        return None
    return {"game_id": game_id, "terms": terms, "game_reference_only": True}


def table_duration_facts_for_reply(
    store: AgentStore, table_facts: list[dict[str, Any]], own_seat: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """只复读唯一候选或本人原席的整桌约定，个人偏好和招募到期都不算时长。"""
    if len(table_facts) == 1:
        reference = table_facts[0]
    elif not table_facts and own_seat and own_seat.get("participation_already_recorded") is True:
        reference = own_seat
    else:
        return None
    try:
        game = store.require_game(reference["game_id"])
    except ValueError:
        return None
    if game.status not in {GameStatus.FORMING, GameStatus.INVITING, GameStatus.READY} or game.actual_started_at:
        return None
    agreed = has_agreed_game_duration(game.requirement)
    duration = parse_number(first_present_value(game.requirement, "duration_hours", "duration")) if agreed else None
    return {"game_id": game.game_id,
            "planned_start_at": game.planned_start_at.isoformat() if game.planned_start_at else None, "agreed_duration_hours": duration,
            "agreed_end_at": game.planned_end_at.isoformat() if agreed and game.planned_end_at else None}


def own_seat_fact_for_private_reply(
    store: AgentStore, message: UserMessage, visible_games: list[dict[str, Any]],
    tool_results: list[dict[str, Any]], current_seat_facts: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """只核对有唯一证据的同桌。已占席时附当前余位与开场，以区分登记和可开打。"""
    metadata = message.metadata or {}
    if (not ordinary_private_message(message) or metadata.get("source") == "group_private_continuation"
            or metadata.get("group_topic_source") or metadata.get("input_source") == "system_trigger"):
        return None
    successful = [entry for entry in tool_results if entry.get("called") is True and entry.get("allowed") is True
                  and not entry.get("error") and isinstance(entry.get("result"), dict)]
    writes = [entry["result"]["game"] for entry in successful if isinstance(entry["result"].get("game"), dict)
              and (entry.get("name") in {"create_game", "join_game"}
                   or (entry.get("name") == "record_candidate_reply"
                       and entry["result"].get("recorded_status") in {"joined", "confirmed", "accepted", "arrived"}))]
    if (not current_seat_facts and not writes
            and any(entry.get("name") == "search_current_games" for entry in tool_results)):
        return None  # 失败、空、截断或已变化的搜索不足以限定本次回复指向哪桌。
    games = {row["game_id"] for row in (*visible_games, *current_seat_facts, *writes)
             if isinstance(row, dict) and isinstance(row.get("game_id"), str) and row["game_id"]}
    if len(games) != 1:
        return None
    try:
        game = store.require_game(next(iter(games)))
    except ValueError:
        return None
    if game.status not in {GameStatus.FORMING, GameStatus.INVITING, GameStatus.READY} or game.actual_started_at:
        return None
    if any(participant.customer_id == message.sender_id and participant.status in {"accepted", "arrived"}
           for participant in game.participants):
        return None  # 历史状态已记录参与，交给原有审查处理。
    game_type = first_present_value(game.requirement, "game_type", "requested_game")
    stored_smoke = game.requirement.get("smoke_preference")
    smoke = normalize_smoke_preference(stored_smoke) if stored_smoke else None
    stake_label = game.requirement.get("stake_label")
    lookup_terms = {}
    if isinstance(game_type, str) and game_type:
        lookup_terms["game_type"] = game_type
        if smoke in {"no_smoking", "smoking", "any"}:
            lookup_terms["smoke_preference"] = smoke
        if isinstance(stake_label, str):
            lookup_terms["stake_label"] = stake_label
    has_seat = any(message.sender_id in {claim["contact_id"], *claim["known_member_ids"]}
                   for claim in game.seat_claims())
    return {
        "game_id": game.game_id,
        "planned_start_at": game.planned_start_at.isoformat() if game.planned_start_at else None,
        **lookup_terms,
        "participation_already_recorded": has_seat,
        **({"status": game.status.value, "remaining_seats": game.remaining_seats(),
            "actual_started_at": None} if has_seat else {}),
    }


def table_opening_fact_for_private_reply(
    store: AgentStore, seat_facts: list[dict[str, Any]], own_seat: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """从本轮唯一查桌或已经确认的本人原席复读开场方式，避免把别桌当成本桌。"""
    if len(seat_facts) == 1:
        reference = seat_facts[0]
    elif not seat_facts and own_seat and own_seat.get("participation_already_recorded") is True:
        reference = own_seat
    else:
        return None
    try:
        game = store.require_game(reference["game_id"])
    except ValueError:
        return None
    fact = _current_reply_seat_fact(game)
    if fact is None:
        return None
    return {"planned_start_at": fact["planned_start_at"], "start_time_kind": game.requirement.get("start_time_kind")}


def delivered_offer_matches_game(offer: Any, *, game: Game, recipient_id: str) -> bool:
    """正式推荐才可作为本人接受提议的证据；调用方仍须核实送达与报名权限。"""
    return (isinstance(offer, dict) and "game_reference_only" not in offer
            and delivered_reference_matches_game(offer, game=game, recipient_id=recipient_id))


def delivered_reference_matches_game(reference: dict[str, Any], *, game: Game, recipient_id: str) -> bool:
    """定位也须对齐收件人、牌局和条款，防止旧条件或另一位顾客的引用被沿用。"""
    return (reference.get("recipient_id") == recipient_id and reference.get("game_id") == game.game_id
            and reference.get("terms") == _offer_terms(game.to_dict()))


def recent_delivered_game_offer(
    store: AgentStore, message: UserMessage, *, task_context: ConversationTaskContext | None, current_version: int,
) -> dict[str, Any] | None:
    """投影本任务或闲置前任务上一轮已送达、仍有效的一桌，不恢复原话或写权限。"""
    if not ordinary_private_message(message) or message.quoted_message is not None or task_context is None:
        return None
    allowed_tasks = {task_context.task_context_id}
    if task_context.reset_reason == "idle_task_timeout" and task_context.previous_task_context_id:
        allowed_tasks.add(task_context.previous_task_context_id)
    preceding_reply = next((turn for turn in reversed(store.recent_turns(message.conversation_id, _RECENT_TURNS))
                            if turn.role == ConversationRole.ASSISTANT
                            and turn.metadata.get("delivery_status") == "delivered"), None)
    if preceding_reply is None:
        return None
    metadata = preceding_reply.metadata
    offer = metadata.get(DELIVERED_GAME_OFFER)
    if (metadata.get("context_invalidated") or metadata.get("task_context_id") not in allowed_tasks
            or metadata.get("conversation_version") != current_version - 1 or not isinstance(offer, dict)
            or offer.get("recipient_id") != message.sender_id):
        return None
    game_id = offer.get("game_id")
    if not isinstance(game_id, str) or not game_id:
        return None
    game = _available_game(store, game_id, message)
    if game is None:
        return None
    if not delivered_reference_matches_game(offer, game=game, recipient_id=message.sender_id):
        return None
    reference_only = offer.get("game_reference_only") is True
    return {
        "game_id": game_id,
        "terms": offer["terms"],
        **({"game_reference_only": True} if reference_only else {}),
        "usage": (
            ("这是店家上一轮与本人谈过的唯一一桌。此前没有确认可直接报名，也不能证明桌上同意等候。"
             if reference_only else "这是店家上一轮实际送达给本人的单一牌局推荐。")
            + "本轮明显接续这桌时，围绕同一个 game_id 办理。须重查时用原开场方式、玩法及档位查原桌。"
            "顾客到店和能打到几点是个人条件，不代替整桌开场或散场。"
            "同一桌仍可参加，顾客本轮明确授权且相关条件已核实，才按正常流程确认。"
            "计划开场已过需核对实际局况；若顾客提到的到店时间也已过去且未说明已经到店，澄清现在何时能到，"
            "不能假定已经到店或桌上已同意等候。当前来话明显在聊其他事或改找别桌时不主动提这桌。"
        ),
    }


def ordinary_private_message(message: UserMessage) -> bool:
    """隔离群聊投影、群转私和系统主动通知；这些流程有自己的业务引用。"""
    metadata = message.metadata or {}
    return bool(message.sender_id and not (
        metadata.get("source") == "group" or metadata.get("is_room") or metadata.get("room_id")
        or "reply_constraints" in metadata or metadata.get("internal_event") or metadata.get("system_trigger")
        or metadata.get("_trusted_source_task_context_id")
    ))


def _available_game(store: AgentStore, game_id: str, message: UserMessage) -> Game | None:
    """复查当前报名窗口；计划开场已过但实际尚未开打的局仍可作为查找线索。"""
    try:
        game = store.require_game(game_id)
    except ValueError:
        return None
    at = max(message.sent_at, now())
    if (game.status not in {GameStatus.FORMING, GameStatus.INVITING, GameStatus.READY} or game.actual_started_at
            or not game.remaining_seats() or game.requirement.get("recruitment_mode") == "board_only"
            or (game.planned_start_at is None and game.requirement.get("start_time_kind") != START_KIND_ASAP_WHEN_FULL)
            or not any((game.planned_end_at, game.expires_at))
            or any(limit and limit <= at for limit in (game.planned_end_at, game.expires_at))):
        return None
    return game


def _offer_terms(game: dict[str, Any]) -> dict[str, Any]:
    """对齐查询投影与库内局况，只比较开场、确定的时长及允许披露的条件。"""
    requirement = game.get("requirement") or {}
    terms = {key: requirement[key] for key in _OFFER_REQUIREMENT_FIELDS if requirement.get(key) is not None}
    terms["planned_start_at"] = _time_anchor(game.get("planned_start_at"))
    if "duration_hours" in terms or "duration" in terms:
        terms["planned_end_at"] = _time_anchor(game.get("planned_end_at"))
    return terms


def _time_anchor(value: str | None) -> str | None:
    """比较实际时间点，避免相同时间因采用不同的区时表示而被判改期。"""
    return datetime.fromisoformat(value).astimezone(DEFAULT_TZ).isoformat() if value else None
