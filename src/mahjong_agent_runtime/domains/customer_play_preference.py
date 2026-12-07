"""用已散场且实际到店的牌局推导客户自己的参考偏好。"""

from __future__ import annotations

from collections.abc import Iterable
from math import isfinite
from typing import TypedDict

from ..models import CustomerProfile, Game, GameStatus
from .stake_values import format_number, parse_stake_value
from .value_utils import first_present_value, normalize_smoke_preference


MIN_COMPLETED_GAMES = 3
_UNSET = object()


class AttendancePreference(TypedDict):
    """只暴露一致的对局条件与样本量，供新任务补全缺失条件。"""

    game_type: str
    stake: str
    smoke_preference: str
    completed_games: int


class CustomerPartyHistory(TypedDict):
    """基于真实完赛记录与已建档客户画像推导的同行人数习惯。

    用于区分“历次一直一个人来打或已在客户画像确认常单人的老熟客”与“从未到店且未建档的新客/变动客”，
    供主 Agent 与独立建局核验器共同判断是否可省去人数追问。
    """

    has_completed_play_history: bool
    completed_games: int
    always_solo: bool
    confirmed_usual_party_size: int | None
    solo_default_authorized: bool


def completed_play_attendees(game: Game) -> tuple[str, ...]:
    """只认真实开打并散场的到店名单，报名、手工结案和未到场不构成偏好证据。"""
    if (game.status != GameStatus.FINISHED or game.closed_reason != "game_play_completed"
            or game.actual_started_at is None or game.actual_ended_at is None
            or game.actual_ended_at <= game.actual_started_at):
        return ()
    return tuple(game.actual_attendee_ids)


def completed_game_preference(games: Iterable[Game], customer_id: str) -> AttendancePreference | None:
    """只从可信开局和散场留下的同一客户记录推导一致组合。"""
    seen: set[str] = set()
    common = None
    for game in games:
        if game.game_id in seen or customer_id not in completed_play_attendees(game):
            continue
        observed = _known_conditions(game.requirement)
        if observed is None or (common is not None and observed != common):
            return None
        common = observed
        seen.add(game.game_id)
    if common is None or len(seen) < MIN_COMPLETED_GAMES:
        return None
    game_type, stake, smoke = common
    return AttendancePreference(game_type=game_type, stake=stake, smoke_preference=smoke, completed_games=len(seen))


def _known_conditions(requirement: dict) -> tuple[str, str, str] | None:
    """要求牌局记录已确定玩法、固定基础档和烟况，避免猜测区间或额外玩法。"""
    game_type = first_present_value(requirement, "game_type", "requested_game")
    stake = _single_stake(first_present_value(requirement, "stake", "base_stake", "base_score"))
    smoke = normalize_smoke_preference(requirement.get("smoke_preference"))
    if (not isinstance(game_type, str) or game_type.strip() in {"", "any", "unknown"}
            or stake is None or first_present_value(
                requirement, "stake_range", "cap_score", "cap_stake", "cap", "cap_limit", "game_variant", "variant", "ruleset",
            ) is not None
            or smoke not in {"no_smoking", "smoking"}):
        return None
    return game_type.strip(), stake, smoke


def _single_stake(value: object) -> str | None:
    """只接纳可确定的有限正数底注，旧画像里的其他表示不转成默认值。"""
    try:
        stake = parse_stake_value(value)
    except ValueError:
        return None
    if stake is None or not isfinite(stake[0]) or stake[0] <= 0 or stake[1] is not None:
        return None
    return format_number(stake[0])


def attendance_preference_agrees(profile: CustomerProfile, preference: AttendancePreference) -> bool:
    """已有正式画像表达的条件优先，历史组合与之冲突时整体不作默认值。"""
    if profile.preferred_games and set(profile.preferred_games) != {preference["game_type"]}:
        return False
    if profile.preferred_stakes and {_single_stake(value) for value in profile.preferred_stakes} != {preference["stake"]}:
        return False
    return (not profile.smoke_preference
            or normalize_smoke_preference(profile.smoke_preference) == preference["smoke_preference"])


def _customer_seat_count_in_game(game: Game, customer_id: str) -> int:
    """读取同一客户在单场真实完赛局中的实际报名席位数，默认记为 1 席。"""
    for party in game.parties or ():
        if party.contact_id == customer_id or customer_id in (party.known_member_ids or ()):
            return max(1, int(party.seat_count or 1))
    for participant in game.participants or ():
        if participant.customer_id == customer_id:
            return max(1, int(participant.seat_count or 1))
    return 1


def customer_party_history(
    store: object,
    customer_id: str,
    *,
    completed_preference: AttendancePreference | None | object = _UNSET,
) -> CustomerPartyHistory:
    """推导客户是否具备一贯单人到店习惯，严格区分老熟客与从未到店的新客。

    判定顺序：
    1. 优先扫描真实开打并散场（FINISHED）的历史牌局：只要有 >=1 场真实到店记录，
       且历次报名席位均为 1，则 ``solo_default_authorized=True``；若曾带人同行则
       ``solo_default_authorized=False``。
    2. 若未扫到 FINISHED 局，检查客户画像表 ``runtime_customers`` 是否已建档结构化常来人数
       ``usual_party_size``：确认 ``usual_party_size == 1`` 时允许按单人办理，大于 1 时禁止默认 1 人。
    3. 再回退至调用方已查询或 ``store.completed_game_preference(customer_id)`` 的稳定历史到店记录。
    4. 从未到店且未建档的新客，一律返回 ``solo_default_authorized=False``，
       要求建局前先询问本次几个人。
    """
    customers = getattr(store, "customers", None)
    profile = customers.get(customer_id) if isinstance(customers, dict) else None
    raw_usual_size = getattr(profile, "usual_party_size", None) if profile is not None else None
    confirmed_usual_size = int(raw_usual_size) if isinstance(raw_usual_size, int) and raw_usual_size >= 1 else None

    games = getattr(store, "games", None)
    observed_seat_counts: list[int] = []
    if isinstance(games, dict):
        for game in games.values():
            if customer_id in completed_play_attendees(game):
                observed_seat_counts.append(_customer_seat_count_in_game(game, customer_id))
    if observed_seat_counts:
        always_solo = all(count == 1 for count in observed_seat_counts)
        return CustomerPartyHistory(
            has_completed_play_history=True,
            completed_games=len(observed_seat_counts),
            always_solo=always_solo,
            confirmed_usual_party_size=confirmed_usual_size,
            solo_default_authorized=always_solo,
        )
    if confirmed_usual_size is not None:
        is_solo_profile = confirmed_usual_size == 1
        return CustomerPartyHistory(
            has_completed_play_history=False,
            completed_games=0,
            always_solo=is_solo_profile,
            confirmed_usual_party_size=confirmed_usual_size,
            solo_default_authorized=is_solo_profile,
        )
    if completed_preference is _UNSET:
        pref_getter = getattr(store, "completed_game_preference", None)
        usual = pref_getter(customer_id) if callable(pref_getter) else None
    else:
        usual = completed_preference
    if isinstance(usual, dict) and int(usual.get("completed_games") or 0) >= 1:
        return CustomerPartyHistory(
            has_completed_play_history=True,
            completed_games=int(usual["completed_games"]),
            always_solo=True,
            confirmed_usual_party_size=None,
            solo_default_authorized=True,
        )
    return CustomerPartyHistory(
        has_completed_play_history=False,
        completed_games=0,
        always_solo=False,
        confirmed_usual_party_size=None,
        solo_default_authorized=False,
    )
