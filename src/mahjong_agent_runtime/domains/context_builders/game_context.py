"""筛选与当前客户相关的牌局，并生成内部与客户可见两种投影。"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

from ...models import CustomerProfile, Game, GameStatus, InviteStatus, now
from ...stores import AgentStore
from ..game_commitments import active_game_participant_ids
from ..model_context import (
    game_for_model_context, game_requirement_for_conversation, has_agreed_game_duration, public_game_lookup_projection,
)


@dataclass(slots=True)
class GameContextBundle:
    """与单个发送者相关的牌局事实，与全局存储状态分离。"""

    games: list[Game]
    model_contexts: list[dict[str, Any]]
    visible_summaries: list[dict[str, Any]]
    sender_memberships: list[dict[str, Any]]
    active_parties: list[dict[str, Any]]
    current_sender_invites: list[dict[str, Any]]


def build_game_context(
    store: AgentStore,
    *,
    conversation_id: str,
    sender_id: str,
    allow_private_public_roster: bool = False,
    allow_private_room_assignment: bool = False,
) -> GameContextBundle:
    """读取客户相关局，而不是把全局局池整体交给模型。

    相关性来源包括当前会话、本人组织/参与、本人邀约和本人候补通知。
    ``model_contexts`` 供内部决策，``visible_summaries`` 遵守客户可见边界。
    公开名单须另有私聊授权，且仅同会话、本人组织或有效占座才可披露；
    邀约或候补通知只用于内部相关性，不随公开昵称登记扩大名单权限。
    """

    all_active_games = store.active_games()
    related_game_ids = {
        game.game_id
        for game in all_active_games
        if game.conversation_id == conversation_id
        or game.organizer_id == sender_id
        or any(participant.customer_id == sender_id for participant in game.participants)
    }
    own_invites = [draft for draft in store.invite_drafts.values() if draft.customer_id == sender_id]
    # 未发出的邀请只供草稿流程使用，不能把另一张桌当成本人已收到的局况证据。
    related_game_ids.update(draft.game_id for draft in own_invites if draft.status == InviteStatus.SENT)
    related_game_ids.update(
        str(draft.metadata.get("game_id") or "")
        for draft in store.outbound_message_drafts.values()
        if draft.recipient_id == sender_id
        and draft.purpose == "waiting_match_notification"
        and draft.metadata.get("game_id")
    )
    from ...group_chat.waiting_match_delivery import delivered_waiting_game_ids

    related_game_ids.update(delivered_waiting_game_ids(store, conversation_id=conversation_id, sender_id=sender_id))
    games = [game for game in all_active_games if game.game_id in related_game_ids]
    # 牌局相关性允许理解邀约和本人的席位，不等于能查看另一段会话中的名单或自由摘要。
    owned_game_ids = {game.game_id for game in games
                      if game.conversation_id == conversation_id and game.organizer_id == sender_id}
    model_contexts = [
        compact_game(game_for_model_context(game, store.customers)) if game.game_id in owned_game_ids
        else public_game_lookup_projection(game.to_dict())
        for game in games
    ]
    active_game_ids = {game.game_id for game in games}
    # 只给本人私聊投影仍待处理且真实送达的邀请。送达正文帮助理解无引用的「这局」等回话，
    # 但不会证明客户已入座、自动选择多份邀请中的一桌，或授予名单披露权限。
    current_sender_invites = [
        {"game_id": draft.game_id, "text": draft.message_text[:400]}
        for draft in sorted(own_invites, key=lambda item: (item.updated_at, item.draft_id), reverse=True)
        if draft.status == InviteStatus.SENT and draft.game_id in active_game_ids
    ][:4] if allow_private_public_roster else []
    # 名单披露与内部决策相关性分开：未发草稿、旧拒绝及其他客户关系均不授予名单权限。
    roster_game_ids = {
        game.game_id for game in games
        if game.conversation_id == conversation_id
        or game.organizer_id == sender_id
        or any(claim["contact_id"] == sender_id for claim in game.seat_claims())
    }
    public_rooms = _private_room_assignments(store, games, sender_id) if allow_private_room_assignment else {}
    visible_summaries = [
        active_game_visible_summary(
            game,
            registered_public_names=(
                _registered_public_participant_names(game, store.customers)
                if allow_private_public_roster and game.game_id in roster_game_ids else None
            ),
            assigned_room=public_rooms.get(game.game_id),
            include_summary=game.conversation_id == conversation_id,
        ) for game in games
    ]
    sender_memberships = sender_active_game_memberships(games, sender_id)
    active_parties = [
        {
            "game_id": game_context["game_id"],
            "seat_summary": dict(game_context.get("seat_summary") or {}),
        }
        for game_context in model_contexts
    ]
    return GameContextBundle(
        games=games,
        model_contexts=model_contexts,
        visible_summaries=visible_summaries,
        sender_memberships=sender_memberships,
        active_parties=active_parties,
        current_sender_invites=current_sender_invites,
    )


def recent_own_closed_games(
    store: AgentStore, *, conversation_id: str, sender_id: str, at: datetime,
) -> list[dict[str, Any]]:
    """提供本人在同一私聊委托过的近期终态局，无权扩大有效库存或恢复旧授权。"""
    games = sorted(
        (game for game in store.games.values()
         if game.conversation_id == conversation_id and game.organizer_id == sender_id
         and game.status in {GameStatus.CANCELLED, GameStatus.FINISHED} and game.updated_at <= at),
        key=lambda game: (game.updated_at, game.game_id),
        reverse=True,
    )[:4]
    result = []
    for game in games:
        public = public_game_lookup_projection(game.to_dict())
        # 只保留可辨认原桌的公开条件。人数、名字、备注、招募窗口不能被当成当前事实。
        terms = {key: value for key, value in public["requirement"].items()
                 if key not in {"known_player_count", "needed_seats", "seat_format", "recruitment_status"}}
        result.append({
            "game_id": game.game_id,
            "status": game.status.value,
            "created_at": game.created_at.isoformat(),
            "closed_at": game.updated_at.isoformat(),
            "public_requirement": terms,
            **({"planned_start_at": public["planned_start_at"]} if public.get("planned_start_at") else {}),
            **({"actual_started_at": public["actual_started_at"]} if public.get("actual_started_at") else {}),
            # 任意自定义关停原因可含内部备注，仅给业务上明确允许对本人解释的生命周期结论。
            **({"closed_reason": game.closed_reason} if game.closed_reason == "expired_without_full_table" else {}),
        })
    return result


def _private_room_assignments(store: AgentStore, games: list[Game], sender_id: str) -> dict[str, dict[str, Any]]:
    """只把同局已占座顾客实际可获知的房名和有效时间带进私聊，不投影内部房号。"""
    eligible = {game.game_id: game for game in games if game.status == GameStatus.READY
                and not game.actual_ended_at and sender_id in active_game_participant_ids(game)}
    if not eligible:
        return {}
    stamp = now()
    grouped = {}
    configured_rooms = set(store.room_ids)
    for assignment in store.room_reservations.values():
        game = eligible.get(assignment.game_id)
        if (game is None or not assignment.public_room_label or assignment.room_id not in configured_rooms
                or assignment.conversation_id != game.conversation_id):
            continue
        if game.is_playing:
            if assignment.status != "occupied" or assignment.reservation_id != game.play_reservation_id:
                continue
        elif (assignment.status != "confirmed" or assignment.end_at <= stamp
                or assignment.end_at != game.planned_end_at):
            continue
        grouped.setdefault(game.game_id, []).append(assignment)
    return {game_id: {"public_label": records[0].public_room_label,
                      "available_from": records[0].start_at.isoformat(),
                      "access_window_started": records[0].start_at <= stamp}
            for game_id, records in grouped.items() if len(records) == 1}


def sender_active_game_memberships(games: list[Game], sender_id: str) -> list[dict[str, Any]]:
    memberships: list[dict[str, Any]] = []
    for game in games:
        for participant in game.participants:
            if participant.customer_id != sender_id:
                continue
            memberships.append(
                {
                    "game_id": game.game_id,
                    "participant_status": participant.status,
                    "seat_count": participant.seat_count,
                    "participation_already_recorded": participant.status
                    in {"joined", "confirmed", "accepted", "arrived"},
                    "write_instruction": (
                        "Do not call record_candidate_reply with the same participation meaning unless the current "
                        "message explicitly changes status or seat_count."
                    ),
                }
            )
    return memberships


def compact_game(game: Any) -> dict[str, Any]:
    """供相关局、读结果和写结果共用的事实投影不以房态默认结束时刻证明约定。"""
    if not isinstance(game, dict):
        return {}
    requirement = game_requirement_for_conversation(compact_requirement(game.get("requirement")))
    return {
        "game_id": game.get("game_id"),
        "option_root_game_id": game.get("option_root_game_id"),
        "conversation_id": game.get("conversation_id"),
        "organizer_id": game.get("organizer_id"),
        "organizer_name": game.get("organizer_name"),
        "status": game.get("status"),
        "requirement": requirement,
        "seat_summary": game.get("seat_summary"),
        "remaining_seats": game.get("remaining_seats"),
        "planned_start_at": game.get("planned_start_at"),
        **({"planned_end_at": game.get("planned_end_at")} if has_agreed_game_duration(requirement) else {}),
        "participants": [
            {
                "customer_id": item.get("customer_id"),
                "display_name": item.get("display_name"),
                "status": item.get("status"),
                "seat_count": item.get("seat_count"),
                "source": item.get("source"),
                "registered_by_customer_id": item.get("registered_by_customer_id"),
            }
            for item in list(game.get("participants") or [])[:8]
            if isinstance(item, dict)
        ],
        "parties": [compact_party(item) for item in list(game.get("parties") or [])[:8]],
    }


def compact_party(party: Any) -> dict[str, Any]:
    """压缩party，保留决策所需字段并限制载荷大小。"""
    if not isinstance(party, dict):
        return {}
    return {
        "party_id": party.get("party_id"),
        "contact_id": party.get("contact_id"),
        "contact_name": party.get("contact_name"),
        "seat_count": party.get("seat_count"),
        "anonymous_seat_count": party.get("anonymous_seat_count"),
        "status": party.get("status"),
        "source": party.get("source"),
    }


def compact_requirement(requirement: Any) -> dict[str, Any]:
    """压缩组局条件，保留决策所需字段并限制载荷大小。

"""

    if not isinstance(requirement, dict):
        return {}
    structural_duplicates = {
        "requesting_party",
        "seat_claims",
        "parties",
        "participants",
        "known_players",
    }
    return {
        key: compact_context_value(value)
        for key, value in requirement.items()
        if key not in structural_duplicates
    }


def compact_context_value(value: Any, *, max_list_items: int = 12, max_string_chars: int = 1000) -> Any:
    """压缩上下文value，保留决策所需字段并限制载荷大小。

"""

    if isinstance(value, dict):
        return {
            str(key): compact_context_value(
                item,
                max_list_items=max_list_items,
                max_string_chars=max_string_chars,
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [
            compact_context_value(
                item,
                max_list_items=max_list_items,
                max_string_chars=max_string_chars,
            )
            for item in value[:max_list_items]
        ]
    if isinstance(value, str) and len(value) > max_string_chars:
        return value[:max_string_chars] + "...[truncated]"
    return value


def _registered_public_participant_names(game: Game, customers: dict[str, CustomerProfile]) -> list[str]:
    """仅从真实占座者的显式公开昵称登记提取值，不输出身份键、状态或备注。

    调用方须先确定当前收件人与牌局及私聊通道的可见关系；这里不扫描无关客户、
    不包含候选人或已拒绝者，也不使用 visible_name 的显示名/内部编号回退。
    """
    names: list[str] = []
    for claim in game.seat_claims():
        profile = customers.get(str(claim["contact_id"]))
        raw_name = profile.public_name if profile is not None else None
        public_name = raw_name.strip() if isinstance(raw_name, str) else ""
        if public_name and public_name not in names:
            names.append(public_name)
    return names


def active_game_visible_summary(
    game: Game, *, registered_public_names: list[str] | None = None,
    assigned_room: dict[str, Any] | None = None,
    include_summary: bool = True,
) -> dict[str, Any]:
    """构建允许对当前客户披露的局事实；名单只接受已完成作用域校验的登记投影。

    默认不带名单，防止其他直接调用者或群聊路径凭 Game 对象获得披露授权。
    可见摘要提供事实与条件性回复合同，不把全部可披露字段变成本轮必答内容。
    """

    requirement = dict(game.requirement or {}) if include_summary else public_game_lookup_projection(game.to_dict())["requirement"]
    public_requirement_keys = (
        "user_visible_summary",
        "game_type",
        "stake",
        "stake_range",
        "base_stake",
        "cap_score",
        "stake_label",
        "smoke_preference",
        "start_time_kind",
        "start_time",
        "duration_kind",
        "duration_hours",
        "max_duration_hours",
        "known_player_count",
        "needed_seats",
    )
    visible_summary = str(requirement.get("user_visible_summary") or "")
    summary = {
        "game_id": game.game_id,
        "status": game.status.value,
        "user_visible_summary": visible_summary,
        "status_query_reply_contract": {
            "when_to_use": "用户问当前局况、现在几个人、还差几人、有没有进展时使用。",
            "applicability": (
                "先按用户真实问题和已授权目标确定本次响应范围；本轮回答该局局况、人数、缺口或进展，"
                "或介绍供客户决策的真实选项时，须保留摘要的全部决策锚点，不要求用户逐字说完整局况。"
                "仅名单及不表示局况进展的窄属性可省未问的邻接背景；人数、缺口和进展不属于这种豁免。"
                "可披露不等于必须披露；单问名单不擅自附带局况或参加确认，但识别所问对象确实必要的信息"
                "仍保留。主模型的 goal/reply_scope 及审查建议都不能自行扩大用户请求。"
            ),
            "preferred_reply_source": "user_visible_summary",
            "preferred_reply_text": visible_summary,
            "seat_count_source": "seat_summary",
            "preservation_mode": "all_decision_anchors",
            "required_semantic_source": "preferred_reply_text",
            "invalid_rewrite": "本次在回答局况、人数、缺口或进展，或提供决策选项时，只保留人数或缺口，丢失 preferred_reply_text 中的时间、公开昵称、局名或缺口短码。",
            "rule": (
                "当前人数和缺口以同一局的 seat_summary.claimed_seats 和 remaining_seats 为准。"
                "preferred_reply_text 中冲突的旧人数、缺口或短码不属于应保留的锚点。"
                "仅在 applicability 成立且 user_visible_summary 非空时，对仍有效的内容优先原样使用或轻微口语化。"
                "不要只根据 seat_summary 重新概括而丢掉本次决策所需的有效时间、公开昵称、局名或当前缺口短码。"
            ),
        },
        "seat_summary": game.seat_summary(),
        "public_requirement": {
            key: requirement.get(key)
            for key in public_requirement_keys
            if requirement.get(key) is not None
        },
    }
    if registered_public_names is not None:
        # 名单是可按需使用的公开值，不附带谁组织、谁确认、是否被邀约等内部解释。
        summary["public_participant_names"] = list(registered_public_names)
    if assigned_room is not None:
        summary["assigned_room"] = assigned_room
    return summary


__all__ = [
    "GameContextBundle",
    "active_game_visible_summary",
    "build_game_context",
    "compact_context_value",
    "compact_game",
    "compact_party",
    "compact_requirement",
    "sender_active_game_memberships",
]
