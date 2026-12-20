"""实现工具域中的searchtools能力，供可信工具网关调用。

"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Callable

from ...models import CustomerProfile, ToolCall, ToolResult, now
from ...stores import AgentStore
from ..customer_domain import (
    HOST_CONFIRMATION_REQUIRED, classify_current_game_match, score_requirement, scored_game_requirement_fields,
)
from ..contact_isolation import (
    MAHJONG_POOL_SCOPE,
    check_named_lookup_rate_limit,
    check_session_condition_conflict,
    directory_contact_matches_pool,
    is_avoided_or_unavailable,
    is_customer_in_mahjong_pool,
    named_access_relation_evidence,
)
from ..game_domain import (
    current_game_query_opening_filter, duration_hours_from_requirement,
    normalize_current_game_query, normalize_requirement, parse_datetime_value,
)
from ..game_participants import join_projection, requested_seat_count_from_search_requirement
from ..invitation_policy import declined_current_invite_customer_ids
from ..model_context import public_game_lookup_projection
from ..relationship_domain import self_avoided_public_names_in_game, task_memory_anchor_ids
from ..room_assignment import effective_room_availability_for_window
from .continuation import bind_candidate_search_requirement, customer_search_continuation
from .shared import current_game_search_reply_contract


_NEARBY_START_WINDOW = timedelta(minutes=10)
# 单个目标钟点（start == end，如“约 6:30”）周边一小时内（±60 分钟）的同条件现成桌
# （如 5:30 或 7:00 三缺一）对顾客和老板常有双向协调价值（如提早半小时/让现成桌稍等），
# 作为需确认时间的只读备选返回，不改变精确匹配集合。
_POINT_NEARBY_START_WINDOW = timedelta(minutes=60)

ContactDirectoryLookup = Callable[[str, int], list[dict[str, Any]]]


def _sync_directory_contacts(store: AgentStore, records: list[dict[str, Any]]) -> list[str]:
    """将已授权入池的外部好友记录幂等同步到 Store，不覆盖已有客户画像字段。

    仅同步满足牌友池标签或已在牌友池内的联系人，杜绝未打标的老板私人好友经查询落库；
    备注仅保存在后端 ``private_remark``，绝不透传给模型可见上下文。
    """
    from ...group_chat.models import ChannelIdentity

    synced_ids: list[str] = []
    for raw in records:
        if not isinstance(raw, dict):
            continue
        if not directory_contact_matches_pool(raw, store):
            continue
        external_id = str(raw.get("external_user_id") or raw.get("id") or "").strip()
        if not external_id:
            continue
        channel = str(raw.get("channel") or "agent-wechat").strip() or "agent-wechat"
        public_name = str(raw.get("public_name") or raw.get("nickname") or "").strip() or external_id
        private_remark = str(raw.get("private_remark") or raw.get("remark") or "").strip()
        is_friend = bool(raw.get("is_friend", True))
        can_private_message = bool(raw.get("can_private_message", is_friend))
        private_conversation_id = str(
            raw.get("private_conversation_id") or f"wechaty:contact:{external_id}"
        ).strip()
        incoming_tags = [str(tag).strip() for tag in (raw.get("contact_tags") or []) if str(tag).strip()]

        existing = store.customers.get(external_id)
        if existing is None:
            profile = CustomerProfile(
                customer_id=external_id,
                display_name=public_name,
                public_name=public_name,
                private_remark=private_remark,
                contact_scope=MAHJONG_POOL_SCOPE,
                contact_tags=incoming_tags or ["mahjong_player"],
            )
        else:
            merged_tags = list(dict.fromkeys([*(existing.contact_tags or []), *incoming_tags]))
            profile = CustomerProfile(
                customer_id=existing.customer_id,
                display_name=existing.display_name or public_name,
                public_name=existing.public_name or public_name,
                private_remark=existing.private_remark or private_remark,
                gender=existing.gender,
                preferred_games=list(existing.preferred_games),
                preferred_stakes=list(existing.preferred_stakes),
                preferred_time_tags=list(existing.preferred_time_tags),
                profile_facts=list(existing.profile_facts),
                smoke_preference=existing.smoke_preference,
                usual_party_size=existing.usual_party_size,
                is_test_profile=existing.is_test_profile,
                response_score=existing.response_score,
                fatigue_score=existing.fatigue_score,
                no_contact=existing.no_contact,
                notes=existing.notes,
                contact_scope=existing.contact_scope,
                contact_tags=merged_tags,
                recent_session_constraints=list(existing.recent_session_constraints),
            )
        store.upsert_customer(profile)

        existing_identity = store.get_channel_identity(channel, external_id)
        store.upsert_channel_identity(
            ChannelIdentity(
                channel=channel,
                external_user_id=external_id,
                customer_id=external_id,
                public_name=public_name,
                private_conversation_id=private_conversation_id,
                can_private_message=can_private_message or bool(existing_identity and existing_identity.can_private_message),
                is_friend=is_friend or bool(existing_identity and existing_identity.is_friend),
                created_at=existing_identity.created_at if existing_identity is not None else now(),
                updated_at=now(),
            )
        )
        synced_ids.append(external_id)
    return synced_ids


def _search_customers_by_name(
    store: AgentStore,
    name_query: str,
    *,
    requester_id: str,
    exclude_customer_ids: set[str],
    anchor_ids: set[str],
    requirement: dict[str, Any] | None,
    limit: int,
) -> dict[str, Any]:
    """按牌友池隔离、关系/场景作用域与条件冲突漏斗检索指定称呼的牌友。

    漏斗顺序：
    1. 牌友池标签过滤（排除老板私人联系人）；
    2. 名称/备注匹配；
    3. 避嫌与免打扰拦截（单独标记，避免误导发起人拉群或暴露避嫌事实）；
    4. 合理业务关联作用域过滤（同桌历史 / 同群近期公开约牌），自然实现同名消歧；
    5. 跨会话近期条件冲突预检（避免重复打扰已明确拒绝该条件的牌友）。
    """
    needle = name_query.strip().lower()
    if not needle:
        return {
            "lookup_status": "not_found_or_unscoped",
            "candidates": [],
            "incompatible_candidates": [],
            "ambiguous": False,
        }
    scoped_candidates: list[dict[str, Any]] = []
    incompatible_candidates: list[dict[str, Any]] = []
    unscoped_pool_hits = 0
    unavailable_hits = 0
    current_time = now()

    for customer in store.customers.values():
        if customer.customer_id in exclude_customer_ids:
            continue
        if not is_customer_in_mahjong_pool(customer):
            continue
        visible = customer.visible_name().strip().lower()
        remark = customer.private_remark.strip().lower()
        cid_lower = customer.customer_id.strip().lower()
        score = 0
        if needle in {visible, remark, cid_lower}:
            score = 100
        elif needle in visible or (remark and needle in remark) or needle in cid_lower:
            score = 70
        if score <= 0:
            continue

        if is_avoided_or_unavailable(store, requester_id=requester_id, candidate=customer, anchor_ids=anchor_ids):
            unavailable_hits += 1
            continue

        relation_evidence = named_access_relation_evidence(
            store,
            requester_id=requester_id,
            candidate=customer,
            at=current_time,
        )
        if not relation_evidence:
            unscoped_pool_hits += 1
            continue

        conflict = check_session_condition_conflict(customer, requirement, at=current_time)
        if conflict is not None:
            incompatible_candidates.append({
                "customer": customer.to_model_context(),
                "conflict_reasons": conflict["conflict_reasons"],
                "known_condition_summary": conflict["known_condition_summary"],
                "relation_evidence": relation_evidence,
            })
            continue

        identity = store.get_channel_identity_for_customer(customer.customer_id, "agent-wechat")
        if identity is None:
            identity = store.get_channel_identity_for_customer(customer.customer_id, "wechaty")
        can_private_message = bool(identity and identity.can_private_message)
        if can_private_message:
            score += 5
        if "shared_group_recent_play_intent" in relation_evidence:
            score += 10
        if "played_together" in relation_evidence:
            score += 8
        trusted_proxy_eligible = "played_together" in relation_evidence
        scoped_candidates.append({
            "customer": customer.to_model_context(),
            "score": score,
            "reasons": ["matched_name_query", *relation_evidence],
            "relation_evidence": relation_evidence,
            "can_private_message": can_private_message,
            "trusted_proxy_booking_eligible": trusted_proxy_eligible,
        })

    scoped_candidates.sort(key=lambda item: (-item["score"], item["customer"]["customer_id"]))
    capped = scoped_candidates[: max(1, int(limit))]
    if capped:
        ambiguous = len(capped) > 1
        single_trusted_proxy = (not ambiguous) and bool(capped[0].get("trusted_proxy_booking_eligible"))
        matched_instruction = (
            "同作用域下命中多位同名牌友，不要擅自选人或外发，请简短确认要问哪一位。"
            if ambiguous
            else (
                "已核验当前发起人与该牌友同桌打过牌且无避嫌（trusted_proxy_booking_eligible=true）。"
                "若发起人是替对方代约且打牌条件明确，可先调 create_game 建待组局（若发起人自己不打，将 known_players 填为该被代约牌友本人占 1 席并省略 requesting_party，按一缺三找另外 3 人，不要填发起人），"
                "建局后再调 create_invite_drafts 给该牌友本人发一条简短自然的确认消息（自然提一句是谁托你问的及时间玩法档位时长，不用冒号清单或『留位/登记』，也可用 search_customers(game_id=...) 同步找其他牌友）；"
                "给发起人承接代约时，简短说接下来要做的事，略过对方已明确且未变化的条件；"
                "若对方画像存在多种偏好（如多种常打玩法）且本轮未说清，此时暂不建局，只回一句极简短话向发起人问清缺项（如「ok，杭麻还是红中呢？」）。"
                if single_trusted_proxy
                else ""
            )
        )
        return {
            "lookup_status": "ambiguous" if ambiguous else "matched",
            "candidates": capped,
            "incompatible_candidates": incompatible_candidates,
            "ambiguous": ambiguous,
            **({"instruction": matched_instruction} if matched_instruction else {}),
        }
    if incompatible_candidates:
        summaries = "；".join(
            dict.fromkeys(
                str(item.get("known_condition_summary") or "").strip()
                for item in incompatible_candidates
                if str(item.get("known_condition_summary") or "").strip()
            )
        )
        return {
            "lookup_status": "condition_incompatible",
            "candidates": [],
            "incompatible_candidates": incompatible_candidates,
            "ambiguous": False,
            "instruction": (
                f"已授权直接把客观打牌条件「{summaries}」简短告诉当前顾客（客观打牌条件不受跨会话隐私禁令限制，"
                "直接点出具体冲突条件如“他说他不打有烟的”，不要只含糊说“条件对不上”）。"
                "不要再发消息打扰该牌友，也不要提其他顾客或私聊原文。"
            ),
        }
    if unavailable_hits > 0:
        return {
            "lookup_status": "unavailable_for_invite",
            "candidates": [],
            "incompatible_candidates": [],
            "ambiguous": False,
            "instruction": (
                "该联系人当前不可邀约（免打扰或避嫌）。"
                "允许不实际联系直接用真人老板口吻简短圆场（如“联系不上”“他不打”）；"
                "严禁透露避嫌或免打扰原因，也严禁叫对方自己拉群或推名片。"
            ),
        }
    if unscoped_pool_hits > 0:
        return {
            "lookup_status": "approval_required",
            "candidates": [],
            "incompatible_candidates": [],
            "ambiguous": False,
            "instruction": (
                "当前无法确认发起人与所提对象的关系，不可自动建局或私聊，也不要暴露对方是否在好友列表里。"
                "直接像真人老板一样简短反问对方说的是谁（如「某某是谁？」），看对方怎么说，不要复读打牌条件。"
            ),
        }
    return {
        "lookup_status": "not_found_or_unscoped",
        "candidates": [],
        "incompatible_candidates": [],
        "ambiguous": False,
        "instruction": (
            "未查到可关联的牌友，不可暴露好友列表情况。"
            "直接像真人老板一样简短反问对方说的是谁（如「某某是谁？」），不要复读打牌条件。"
        ),
    }


def canonical_search_current_games_arguments(arguments: dict[str, Any]) -> dict[str, Any]:
    """查局通配值与省略玩法生成相同查询身份，不改写模型原始参数。"""

    requirement = normalize_current_game_query(dict(arguments.get("requirement") or {}))
    return {
        "requirement": requirement,
        "limit": int(arguments.get("limit") or 8),
        **({"include_nearby": False} if "start_time_range" in requirement and arguments.get("include_nearby") is False else {}),
        **({"lookup_scope": arguments["lookup_scope"]} if "lookup_scope" in arguments else {}),
    }


def canonical_search_customers_arguments(arguments: dict[str, Any]) -> dict[str, Any]:
    """生成规范的searchcustomersarguments表示，供比较和持久化使用。"""

    return {
        "game_id": str(arguments.get("game_id") or ""),
        "name_query": str(arguments.get("name_query") or "").strip(),
        "requirement": normalize_requirement(dict(arguments.get("requirement") or {})),
        "exclude_customer_ids": sorted(
            {str(item) for item in arguments.get("exclude_customer_ids") or []}
        ),
        "limit": int(arguments.get("limit") or 8),
    }

def search_current_games(store: AgentStore, call: ToolCall, trace_id: str, conversation_id: str, sender_id: str, sender_name: str) -> ToolResult:
    """查询实际条件；仅用同请求者作用域的未过滤空池证明子范围也无可用局。"""
    requirement = normalize_current_game_query(dict(call.arguments.get("requirement") or {}))
    lookup_scope = call.arguments.get("lookup_scope")
    limit = int(call.arguments.get("limit") or 8)
    ranked_games = store.search_current_games(
        requirement,
        limit=limit + 1,
        sender_id=sender_id,
        conversation_id=conversation_id,
    )
    selection_truncated = len(ranked_games) > limit
    ranked_games = [_public_current_game_option(item) for item in ranked_games[:limit]]
    # 同时覆盖区间（start_time_range）与单点开场（planned_start_at），避免单点查局漏掉邻近现成桌。
    window = current_game_query_opening_filter(requirement)
    nearby = (_nearby_opening_options(store, requirement, window, sender_id=sender_id, conversation_id=conversation_id)
              if window is not None and call.arguments.get("include_nearby") is not False else None)
    matches = [item for item in ranked_games if item.get("match_kind") == "exact"]
    alternatives = [
        item for item in ranked_games
        if item.get("match_kind") in {"profile_supported_alternative", "duration_confirmation_required", HOST_CONFIRMATION_REQUIRED}
    ]
    # 当明确时长条件（如 4 小时）未命中其他可加入的精确桌（仅本人已占席的 173 桌除外），
    # 但同开场/其余条件兼容的桌仅时长不同（如 5 小时）时，作为只读差异备选附入 nearby_options。
    has_other_exact_match = any(
        not (item.get("join_projection") or {}).get("sender_already_joined")
        for item in matches
    )
    if (
        not has_other_exact_match
        and call.arguments.get("include_nearby") is not False
        and any(key in requirement for key in ("duration_hours", "max_duration_hours"))
    ):
        duration_nearby = _duration_difference_options(
            store,
            requirement,
            exclude_game_ids={
                item["game"]["game_id"]
                for bucket in (ranked_games, nearby or [])
                for item in bucket
                if isinstance(item, dict) and isinstance(item.get("game"), dict) and item["game"].get("game_id")
            },
            sender_id=sender_id,
            conversation_id=conversation_id,
        )
        if duration_nearby:
            nearby = [*(nearby or []), *duration_nearby]
    # 排序器会按总分排除候选，新增条件可能提高分数，故过滤查询为空不证明子范围为空。
    # 只额外读取同一请求者/会话的未过滤可用局池是否存在，不把局池内容带入工具结果。
    unfiltered_available_pool_empty = False
    if not ranked_games:
        unfiltered_available_pool_empty = not requirement or not store.search_current_games(
            {}, limit=1, sender_id=sender_id, conversation_id=conversation_id,
        )
    reference_evidence = (_named_table_seat_conflicts(requirement.get("needed_seats"), ranked_games)
                          if lookup_scope == "specific_table" else None)
    room_inventory_hint = _search_room_inventory_hint(store, requirement, window)
    self_avoided_notices = _search_self_avoided_game_notices(
        store,
        requirement,
        window=window,
        sender_id=sender_id,
        conversation_id=conversation_id,
    )
    return ToolResult(
        name=call.name,
        called=True,
        allowed=True,
        result={
            "requirement": requirement,
            **({"lookup_scope": lookup_scope} if "lookup_scope" in call.arguments else {}),
            "matches": matches,
            "alternatives": alternatives,
            **({"table_reference_evidence": reference_evidence} if reference_evidence else {}),
            **({"selection_truncated": True} if selection_truncated else {}),
            **({"nearby_options": [_public_current_game_option(item) for item in nearby]} if nearby is not None else {}),
            **({"room_inventory_hint": room_inventory_hint} if room_inventory_hint is not None else {}),
            **({"self_avoided_game_notices": self_avoided_notices} if self_avoided_notices else {}),
            "customer_reply_contract": current_game_search_reply_contract(
                requirement, matches, alternatives,
                unfiltered_available_pool_empty=unfiltered_available_pool_empty,
                self_avoided_notices=self_avoided_notices,
            ),
        },
    )


def _search_self_avoided_game_notices(
    store: AgentStore,
    requirement: dict[str, Any],
    *,
    window: tuple[datetime, datetime] | None,
    sender_id: str,
    conversation_id: str,
) -> list[dict[str, Any]]:
    """筛出符合本轮查局条件、但桌内有“当前顾客本人主动避嫌对象”的局，仅透出公开昵称。

    安全边界：
    - 仅当避嫌明确由 ``sender_id`` 本人发起（长期单向关系或本会话任务记忆）时才生成提醒；
    - 对方私下避嫌本人、来源不明的历史避嫌或无关第三人绝不进入返回结果。
    """
    if not sender_id:
        return []
    task_excluded = set(store.task_memory_excluded_customer_ids(conversation_id, [sender_id]))
    has_scored_filters = bool(scored_game_requirement_fields(requirement))
    requested_seats = requested_seat_count_from_search_requirement(requirement, default=1)
    customer = store.customers.get(sender_id)
    notices: list[dict[str, Any]] = []
    for game in store.active_games():
        if window and (
            game.planned_start_at is None or not window[0] <= game.planned_start_at <= window[1]
        ):
            continue
        if game.remaining_seats() <= 0:
            continue
        projection = join_projection(game, sender_id=sender_id, requested_seats=requested_seats)
        if projection["would_overfill_game"]:
            continue
        avoided_names = self_avoided_public_names_in_game(
            sender_id=sender_id,
            game=game,
            customers=store.customers,
            relationship_lookup=store.relationship_between,
            self_task_memory_avoid_ids=task_excluded,
        )
        if not avoided_names:
            continue
        score, _ = score_requirement(requirement, game.requirement)
        match_kind, _ = classify_current_game_match(requirement, game.requirement, customer)
        if match_kind == "incompatible":
            continue
        if has_scored_filters and score <= 0 and match_kind != HOST_CONFIRMATION_REQUIRED:
            continue
        notices.append(
            {
                "game_id": game.game_id,
                "time_slot": game.requirement.get("time_slot"),
                "planned_start_at": game.planned_start_at.isoformat() if game.planned_start_at else None,
                "game_type": game.requirement.get("game_type"),
                "stake": game.requirement.get("stake"),
                "smoke_preference": game.requirement.get("smoke_preference"),
                "remaining_seats": game.remaining_seats(),
                "seats_total": game.seats_total,
                "self_avoided_participants": avoided_names,
                "disclosure_policy": "only_mention_self_avoided_public_name_never_disclose_other_party_avoidance",
            }
        )
        if len(notices) >= 5:
            break
    return notices


def _search_room_inventory_hint(
    store: AgentStore,
    requirement: dict[str, Any],
    window: tuple[datetime, datetime] | None,
) -> dict[str, Any] | None:
    """在带明确时间窗查局且余房紧张或满房时附只读提示，不泄露内部房号也不替客户订房。"""
    room_ids = getattr(store, "room_ids", None)
    if window is None or not room_ids:
        return None
    start = window[0]
    duration = timedelta(hours=duration_hours_from_requirement(requirement))
    end = start + duration
    smoke_pref = str(requirement.get("smoke_preference") or "").strip().lower() or None
    availability = effective_room_availability_for_window(
        room_ids=room_ids,
        reservations=getattr(store, "room_reservations", {}).values(),
        games=getattr(store, "games", {}).values(),
        start=start,
        end=end,
        at=now(),
        room_specs=getattr(store, "room_specs", None),
        smoke_preference=smoke_pref,
        include_unreserved_ready_games=True,
    )
    if not availability.get("configured"):
        return None
    available_count = int(availability.get("available_count") or 0)
    if available_count > 2:
        return None
    next_at = availability.get("next_available_room_at")
    return {
        "window_start_at": start.isoformat(),
        "window_end_at": end.isoformat(),
        "room_count": availability["room_count"],
        "available_count": available_count,
        "next_available_room_at": next_at.isoformat() if next_at is not None else None,
        "may_accept_new_game": available_count > 0,
        "existing_reserved_games_can_still_accept_players": True,
    }


def _named_table_seat_conflicts(requested: Any, options: list[dict[str, Any]]) -> dict[str, Any] | None:
    """标明查桌用的缺位线索与实际余位冲突，保留候选供顾客确认。"""
    if type(requested) is not int or requested < 1:
        return None
    conflicts = []
    for option in options:
        game = option["game"]
        remaining = (game.get("seat_summary") or {}).get("remaining_seats")
        if type(remaining) is int and remaining != requested:
            conflicts.append({"game_id": game["game_id"], "remaining_seats": remaining})
    return {"requested_remaining_seats": requested, "conflicting_candidates": conflicts} if conflicts else None


def _public_current_game_option(option: dict[str, Any]) -> dict[str, Any]:
    """对全部候选形态统一隔离身份，保留后端复核同桌版本所需的时间。"""
    return {**option, "game": public_game_lookup_projection(option["game"], retain_operational_fields=True)}


def _nearby_opening_options(
    store: AgentStore, requirement: dict[str, Any], window: tuple[datetime, datetime], *,
    sender_id: str, conversation_id: str,
) -> list[dict[str, Any]]:
    """从同一只读权限范围查询临近边界的备选，保持真实期待范围内的匹配原样。"""
    start, end = window
    radius = _POINT_NEARBY_START_WINDOW if start == end else _NEARBY_START_WINDOW
    tick = timedelta(microseconds=1)
    upcoming = now()
    options: list[dict[str, Any]] = []
    # 构造邻近区间查询前去掉固定单点时间字段，避免与 start_time_range 互斥报错。
    base_requirement = {
        key: value for key, value in requirement.items()
        if key not in {"start_time", "planned_start_at", "start_at", "start_datetime", "start_time_at"}
    }
    for side, lower, upper, boundary in (
        ("before", start - radius, start - tick, start),
        ("after", end + tick, end + radius, end),
    ):
        lower = max(lower, upcoming)
        if lower > upper:
            continue
        query = base_requirement | {"start_time_range": {"start_at": lower.isoformat(), "end_at": upper.isoformat()}}
        # 普通查局按适配分数排序，截断后再比较分钟数会漏掉更近的桌。
        matches = store.search_current_games(query, limit=None, sender_id=sender_id, conversation_id=conversation_id)
        ranked: list[tuple[timedelta, dict[str, Any]]] = []
        for candidate in matches:
            if candidate.get("match_kind") != "exact":
                continue
            game = candidate["game"]
            opening = parse_datetime_value(game.get("planned_start_at") or (game.get("requirement") or {}).get("planned_start_at"))
            if opening is not None:
                ranked.append((abs(opening - boundary), candidate))
        if ranked:
            gap, candidate = min(ranked, key=lambda item: item[0])
            options.append({
                **candidate, "match_kind": "nearby_start_option", "relative_to_window": side,
                "offset_minutes": round(gap.total_seconds() / 60, 2),
                # 座位和时长可以真实可查，区间之外能否参加仍由客户和同桌决定。
                "requires_timing_confirmation": True,
            })
    return options


def _duration_difference_options(
    store: AgentStore,
    requirement: dict[str, Any],
    *,
    exclude_game_ids: set[str],
    sender_id: str,
    conversation_id: str,
) -> list[dict[str, Any]]:
    """保留开场/玩法/档位/烟况等条件，仅放宽时长以查找可顺带推销的差异桌。"""
    requested_duration = requirement.get("duration_hours") or requirement.get("max_duration_hours")
    relaxed_requirement = {
        key: value
        for key, value in requirement.items()
        if key not in {"duration_hours", "max_duration_hours", "min_duration_hours"}
    }
    candidates = store.search_current_games(
        relaxed_requirement, limit=5, sender_id=sender_id, conversation_id=conversation_id,
    )
    options: list[dict[str, Any]] = []
    for candidate in candidates:
        if candidate.get("match_kind") != "exact":
            continue
        game = candidate.get("game") or {}
        game_id = game.get("game_id")
        table_duration = (game.get("requirement") or {}).get("duration_hours")
        if not game_id or game_id in exclude_game_ids or table_duration is None:
            continue
        if requested_duration is not None and table_duration == requested_duration:
            continue
        options.append({
            **candidate,
            "match_kind": "duration_difference_option",
            "requires_duration_confirmation": True,
            "requested_duration_hours": requested_duration,
            "table_duration_hours": table_duration,
        })
        if len(options) >= 2:
            break
    return options


def check_room_availability(store: AgentStore, call: ToolCall, trace_id: str, conversation_id: str, sender_id: str, sender_name: str) -> ToolResult:
    """只读查询明确起止或明确时长，只有客户没有给时间约束才用四小时默认窗口。

    相对时长从明确的起点或可信当前时钟计算。默认窗口是运营查询政策，不代表客户预约；
    Store 继续负责日期与预约重叠判断，查询不会创建预约或组局。
    """
    arguments = call.arguments
    has_start, has_end = "start_at" in arguments, "end_at" in arguments
    duration = arguments.get("duration_minutes")
    window_policy: dict[str, Any] = {"query_window_source": "explicit_interval"}
    if duration is not None:
        if has_end:
            raise ValueError("duration_minutes cannot be combined with end_at")
        start_at = parse_datetime_value(arguments["start_at"]) if has_start else now()
        if start_at is None:
            raise ValueError("start_at must be a valid datetime when supplied with duration_minutes")
        try:
            end_at = start_at + timedelta(minutes=duration)
        except OverflowError as exc:
            raise ValueError("duration_minutes exceeds the supported datetime range") from exc
        window_policy = {"query_window_source": "explicit_duration", "query_window_duration_minutes": duration}
    elif has_start and has_end:
        start_at, end_at = arguments["start_at"], arguments["end_at"]
    elif has_start or has_end:
        raise ValueError("supply both start_at and end_at, or duration_minutes with an optional start_at")
    else:
        start_at = now()
        end_at = start_at + timedelta(hours=4)
        window_policy = {"query_window_source": "backend_now_plus_4h", "query_window_default_hours": 4}
    availability = store.search_room_availability(
        start_at=start_at,
        end_at=end_at,
    )
    sanitized_clearance = [
        {k: v for k, v in item.items() if k != "room_id"}
        for item in availability.get("smoke_clearance_notices") or []
        if isinstance(item, dict)
    ]
    projected_availability = {
        key: value for key, value in availability.items() if key != "smoke_clearance_notices"
    }
    if sanitized_clearance:
        projected_availability["smoke_clearance_notices"] = sanitized_clearance
    return ToolResult(
        name=call.name,
        called=True,
        allowed=True,
        result={
            **projected_availability,
            "instruction": (
                "Only state that a room is available when configured=true and available_count>0. "
                "This read does not reserve or promise a room. When configured=false, availability is unknown: "
                "a forming game may still be created with room confirmation pending, but room availability must not be promised. "
                "The returned start_at/end_at are the actual query window. A backend default is not a customer-confirmed schedule."
            ),
            "next_step_policy": {
                # 原有上下文允许列表保留 next_step_policy，默认来源随真实结果回灌而不冒充用户事实。
                **window_policy,
                "query_completed": True,
                "repeat_same_query": False,
                "may_create_forming_game_with_room_pending": not availability["configured"],
                "may_state_room_available": bool(
                    availability["configured"] and availability["available_count"] > 0
                ),
                "must_report_unavailable": bool(
                    availability["configured"] and availability["available_count"] <= 0
                ),
                "instruction": (
                    "Do not repeat check_room_availability with the same interval. Mark the room-check plan step done. "
                    "If inventory is unconfigured, continue the requested business flow with room confirmation "
                    "pending and do not claim that a room exists. If configured and available_count is zero, do not "
                    "create or promise a fixed-time game for this interval; offer another time."
                ),
            },
        },
    )

def search_customers(
    store: AgentStore,
    call: ToolCall,
    trace_id: str,
    conversation_id: str,
    sender_id: str,
    sender_name: str,
    *,
    contact_directory_lookup: ContactDirectoryLookup | None = None,
) -> ToolResult:
    """查询候选客户或按姓名/称呼定位老板微信好友；只返回满足当前作用域和隐私投影的结果。"""
    name_query = str(call.arguments.get("name_query") or "").strip()
    limit = int(call.arguments.get("limit") or 8)
    if name_query:
        if not check_named_lookup_rate_limit(conversation_id, sender_id):
            return ToolResult(
                name=call.name,
                called=False,
                allowed=False,
                error="named_lookup_rate_limited",
                result={
                    "lookup_mode": "name_query",
                    "lookup_status": "rate_limited",
                    "candidates": [],
                    "instruction": "短时间内点名查人次数过多，暂不再继续检索好友。",
                },
            )
        bound_game = None
        requested_game_id = str(call.arguments.get("game_id") or "").strip()
        exclude_set = {str(item) for item in call.arguments.get("exclude_customer_ids") or []}
        effective_requirement: dict[str, Any] | None = (
            dict(call.arguments.get("requirement") or {}) if call.arguments.get("requirement") else None
        )
        anchor_ids: set[str] = {sender_id} if sender_id else set()
        if requested_game_id:
            requirement, bound_game, binding_error = bind_candidate_search_requirement(
                store,
                conversation_id=conversation_id,
                sender_id=sender_id,
                requirement=dict(call.arguments.get("requirement") or {}),
                game_id=requested_game_id,
            )
            if binding_error:
                return ToolResult(
                    name=call.name,
                    called=False,
                    allowed=False,
                    error=binding_error,
                    result={
                        "lookup_mode": "name_query",
                        "name_query": name_query,
                        "requested_game_id": requested_game_id,
                        "instruction": "Retry search_customers with the authoritative game_id returned by create_game.",
                    },
                )
            effective_requirement = requirement
            anchor_ids.update(task_memory_anchor_ids(requirement, sender_id=sender_id))
            exclude_set.update(task_memory_anchor_ids(requirement, sender_id=sender_id))
            if bound_game is not None:
                exclude_set.update(
                    declined_current_invite_customer_ids(
                        store, bound_game, store.invite_drafts_for_game(bound_game.game_id),
                    )
                )
        directory_error: str | None = None
        if contact_directory_lookup is not None:
            try:
                directory_records = contact_directory_lookup(name_query, limit)
                if directory_records:
                    _sync_directory_contacts(store, directory_records)
            except Exception as exc:
                directory_error = f"{type(exc).__name__}: {exc}"
        if sender_id:
            exclude_set.add(sender_id)
        lookup_outcome = _search_customers_by_name(
            store,
            name_query,
            requester_id=sender_id,
            exclude_customer_ids=exclude_set,
            anchor_ids=anchor_ids,
            requirement=effective_requirement,
            limit=limit,
        )
        result: dict[str, Any] = {
            "lookup_mode": "name_query",
            "name_query": name_query,
            "bound_game_id": bound_game.game_id if bound_game is not None else None,
            "exclude_customer_ids": sorted(exclude_set),
            "lookup_status": lookup_outcome["lookup_status"],
            "candidates": lookup_outcome["candidates"],
            "incompatible_candidates": lookup_outcome["incompatible_candidates"],
            "ambiguous": lookup_outcome["ambiguous"],
        }
        if lookup_outcome.get("instruction"):
            result["instruction"] = lookup_outcome["instruction"]
        if directory_error:
            result["directory_lookup_fallback"] = True
        return ToolResult(
            name=call.name,
            called=True,
            allowed=True,
            result=result,
        )

    requirement, bound_game, binding_error = bind_candidate_search_requirement(
        store,
        conversation_id=conversation_id,
        sender_id=sender_id,
        requirement=dict(call.arguments.get("requirement") or {}),
        game_id=call.arguments.get("game_id"),
    )
    if binding_error:
        return ToolResult(
            name=call.name,
            called=False,
            allowed=False,
            error=binding_error,
            result={
                "requirement": requirement,
                "requested_game_id": call.arguments.get("game_id"),
                "instruction": "Retry search_customers with the authoritative game_id returned by create_game.",
            },
        )
    exclude_customer_ids = sorted(
        set(str(item) for item in call.arguments.get("exclude_customer_ids") or [])
        | set(task_memory_anchor_ids(requirement, sender_id=sender_id))
    )
    declined_customer_ids = declined_current_invite_customer_ids(
        store, bound_game, store.invite_drafts_for_game(bound_game.game_id),
    ) if bound_game is not None else set()
    # Store 将 exclude_customer_ids 作为同桌关系依据。纯代约人和已退席者只需排除本人，
    # 用与续招拒绝名单相同的纯排除入口，避免把他们的避嫌关系算到当前桌上。
    unseated_requester = bound_game is not None and not bound_game.has_active_participant(sender_id)
    excluded_peers = [cid for cid in exclude_customer_ids if not unseated_requester or cid != sender_id]
    candidates = store.search_customers(
        requirement,
        exclude_customer_ids=excluded_peers,
        ineligible_customer_ids=declined_customer_ids | ({sender_id} if unseated_requester else set()),
        limit=int(call.arguments.get("limit") or 8),
        sender_id=None if unseated_requester else sender_id,
        conversation_id=conversation_id,
    )
    continuation = customer_search_continuation(
        store,
        conversation_id=conversation_id,
        sender_id=sender_id,
        requirement=requirement,
        candidates=candidates,
        game=bound_game,
    )
    result = {
        "requirement": requirement,
        "bound_game_id": bound_game.game_id if bound_game is not None else None,
        "requirement_source": "active_game_aggregate" if bound_game is not None else "model_proposal",
        "exclude_customer_ids": exclude_customer_ids,
        "candidates": candidates,
    }
    if continuation is not None:
        result["continuation"] = continuation
    return ToolResult(
        name=call.name,
        called=True,
        allowed=True,
        result=result,
    )
