"""封装牌局domain相关的领域规则和不变量。

"""

from __future__ import annotations

from typing import Any
from datetime import datetime, time
from functools import lru_cache
from math import isfinite
import re
import unicodedata
from datetime import timedelta
from ..knowledge import default_terminology_repository
from ..models import (
    DEFAULT_TZ,
    Game,
    GameStatus,
    RecruitmentStatus,
    StateTransition,
    now,
)
from .stake_values import (
    format_number,
    parse_number,
    parse_stake_value,
    parse_stake_range,
)
from .value_utils import (
    first_present_value,
    is_blank_value,
)

DEFAULT_ASAP_GAME_TTL_HOURS = 4

# 2026-12-18 老板口径：未特别说明 4 小时时，麻将馆默认按 5 小时开房（拉群后可再协商）。
DEFAULT_UNKNOWN_DURATION_HOURS = 5

DEFAULT_OVERNIGHT_DURATION_HOURS = 8

START_KIND_SCHEDULED = "scheduled"

START_KIND_ASAP_WHEN_FULL = "asap_" "when_full"

OPENING_NOT_BEFORE = "opening_not_before_at"

DURATION_KIND_OVERNIGHT = "overnight"

DEFAULT_RECRUITMENT_LEAD_HOURS = 2

GAME_RECRUITMENT_TASK_TYPE = "activate_game_recruitment"

ALLOWED_GAME_TRANSITIONS = {
    GameStatus.FORMING.value: {
        GameStatus.INVITING.value,
        GameStatus.READY.value,
        GameStatus.CANCELLED.value,
    },
    GameStatus.INVITING.value: {
        GameStatus.READY.value,
        GameStatus.CANCELLED.value,
        GameStatus.FINISHED.value,
    },
    GameStatus.READY.value: {GameStatus.FINISHED.value, GameStatus.CANCELLED.value},
    GameStatus.CANCELLED.value: set(),
    GameStatus.FINISHED.value: set(),
}

PROTECTED_REQUIREMENT_PATCH_FIELDS = {
    "current_player_count",
    "current_player_ids",
    "existing_player_ids",
    "known_player_count",
    "known_player_ids",
    "needed_seats",
    "organizer_id",
    "participant_ids",
    "party_size",
    "player_count",
    "remaining_seats",
    "requester_id",
    "requesting_party",
    "parties",
    "seat_claims",
    "seats_total",
    "planned_end_at",
    "lifecycle_expires_at",
    "lifecycle_ttl_hours",
    "latest_start_at",
    OPENING_NOT_BEFORE,
    "recruitment_opens_at",
    "recruitment_status",
    "recruitment_lead_hours",
}


def _game_type_key(value: str) -> str:
    """对结构化的玩法名称做全串比较，避免把复合条件误当别名。"""
    return unicodedata.normalize("NFKC", value).strip().casefold()


@lru_cache(maxsize=1)
def _game_type_aliases() -> dict[str, str]:
    """索引目录已登记的主玩法；歧义别名和子规则不能替代主玩法。"""
    aliases: dict[str, set[str]] = {}
    for term in default_terminology_repository().terms:
        code = term.canonical.get("requested_game")
        if term.category != "game_type" or not isinstance(code, str) or not code:
            continue
        for label in (*term.aliases, code):
            aliases.setdefault(_game_type_key(label), set()).add(code)
    return {label: next(iter(codes)) for label, codes in aliases.items() if len(codes) == 1}


def canonical_game_type(value: Any) -> Any:
    """将已登记的主玩法别名换成稳定标识，保留未知值及独立的子玩法。"""
    return _game_type_aliases().get(_game_type_key(value), value) if isinstance(value, str) else value


def normalize_requirement(requirement: dict[str, Any] | None) -> dict[str, Any]:
    """规范化结构化的玩法和档位，区间独立保存，避免推断自然语言或选定底注。"""

    normalized = dict(requirement or {})
    for key in ("game_type", "requested_game"):
        if key in normalized:
            normalized[key] = canonical_game_type(normalized[key])
    stake_value = first_present_value(
        normalized,
        "stake",
        "base_stake",
        "base_score",
        "preferred_stake",
        "level",
    )
    cap_value = first_present_value(normalized, "cap_score", "cap_stake", "cap", "cap_limit")
    bounds = parse_stake_range(normalized["stake_range"]) if "stake_range" in normalized else parse_stake_range(stake_value)
    if "stake_range" in normalized and bounds is None:
        raise ValueError("stake_range must be an object with min and max")
    if bounds is not None:
        if not is_blank_value(stake_value) and parse_stake_range(stake_value) != bounds:
            raise ValueError("stake_range cannot be combined with a different fixed stake")
        normalized["stake_range"] = {"min": bounds[0], "max": bounds[1]}
        # 区间是尚未收窄的有效条件，绝不以最小值冒充已经选定的底注。
        for key in ("stake", "base_stake", "base_score", "preferred_stake", "level"):
            normalized.pop(key, None)
        normalized["stake_label"] = f"{format_number(bounds[0])}～{format_number(bounds[1])}元"
    parsed = parse_stake_value(stake_value) if bounds is None else None
    cap_number = parse_number(cap_value)
    if parsed is not None or cap_number is not None:
        base_number = parsed[0] if parsed else parse_number(stake_value)
        parsed_cap = parsed[1] if parsed else None
        final_cap = parsed_cap if parsed_cap is not None else cap_number
        if base_number is not None:
            normalized["base_stake"] = base_number
            normalized["stake"] = format_number(base_number)
        if final_cap is not None:
            normalized["cap_score"] = final_cap
            if bounds is not None:
                normalized["stake_label"] += f"，{format_number(final_cap)}封顶"
        if base_number is not None and final_cap is not None:
            normalized.setdefault("stake_label", f"{format_number(base_number)}-{format_number(final_cap)}")
            normalized.setdefault("level", f"{format_number(base_number)}-{format_number(final_cap)}")
        elif base_number is not None:
            normalized.setdefault("stake_label", format_number(base_number))

    known_player_count = _whole_number(normalized.get("known_player_count"))
    needed_seats = _whole_number(normalized.get("needed_seats"))
    if (
        known_player_count is not None
        and needed_seats is not None
        and 1 <= known_player_count <= 3
        and 1 <= needed_seats <= 3
        and known_player_count + needed_seats == 4
    ):
        normalized["known_player_count"] = known_player_count
        normalized["needed_seats"] = needed_seats
        normalized["seat_format"] = f"{known_player_count}7{needed_seats}"
    return normalized


def normalize_current_game_query(requirement: dict[str, Any] | None) -> dict[str, Any]:
    """规范化查局协议，精确的 game_type=any 表示不按玩法过滤。

    any 是该只读查询的保留通配值，不解析客户原话或扩展同义词。其余条件与
    开放玩法标识保持原语义；写入牌局仍走 normalize_requirement，不受此约定影响。
    """
    query = dict(requirement or {})
    if query.get("game_type") == "any":
        query.pop("game_type")
    return normalize_requirement(query)


def current_game_query_end_deadline(requirement: dict[str, Any]) -> datetime | None:
    """读取个人查局要求的最晚结束瞬时，不把开场区间或默认时长当结束依据。"""
    if "must_end_by" not in requirement:
        return None
    try:
        deadline = datetime.fromisoformat(requirement["must_end_by"])
    except (TypeError, ValueError) as exc:
        raise ValueError("must_end_by must be a datetime with an offset") from exc
    if deadline.utcoffset() is None:
        raise ValueError("must_end_by requires a timezone offset")
    return deadline


def current_game_query_start_range(requirement: dict[str, Any]) -> tuple[datetime, datetime] | None:
    """读取查局和候补共用的带时区开局闭区间，避免静默收窄到单一钟点。"""
    if "start_time_range" not in requirement:
        return None
    window = requirement["start_time_range"]
    point_keys = ("start_time", "planned_start_at", "start_at", "start_datetime", "start_time_at")
    if any(not is_blank_value(requirement.get(key)) for key in point_keys):
        raise ValueError("start_time_range cannot be combined with a fixed start time")
    if not isinstance(window, dict) or set(window) != {"start_at", "end_at"}:
        raise ValueError("start_time_range requires start_at and end_at")
    try:
        start, end = (datetime.fromisoformat(window[key]) for key in ("start_at", "end_at"))
    except (TypeError, ValueError) as exc:
        raise ValueError("start_time_range bounds must be datetimes with offsets") from exc
    if start.utcoffset() is None or end.utcoffset() is None or start > end:
        raise ValueError("start_time_range requires ordered bounds with offsets")
    return start, end


def current_game_query_opening_filter(requirement: dict[str, Any]) -> tuple[datetime, datetime] | None:
    """固定开场按带日期和时区的同一瞬时过滤，日内钟点不推断日期。"""
    window = current_game_query_start_range(requirement)
    if window is not None:
        return window
    value = requirement.get("planned_start_at")
    if is_blank_value(value):
        return None
    try:
        opening = datetime.fromisoformat(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("planned_start_at must be a datetime with an offset") from exc
    if opening.utcoffset() is None:
        raise ValueError("planned_start_at requires a timezone offset")
    return opening, opening


def merge_requirement_patch(requirement: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    """合并档位和同桌条件；软偏好不能暗中覆盖明确的硬限制。"""
    base = dict(requirement)
    if any(key in patch for key in ("stake_range", "stake", "base_stake", "base_score", "preferred_stake", "level")):
        if "stake_range" in base or "stake_range" in patch:
            base.pop("user_visible_summary", None)
        for key in ("stake_range", "stake", "base_stake", "base_score", "preferred_stake", "level", "stake_label"):
            base.pop(key, None)
    if "required_gender" in patch and "preferred_gender" not in patch:
        if base.get("preferred_gender") != patch["required_gender"]:
            base.pop("preferred_gender", None)
    if {"preferred_gender", "required_gender"} & patch.keys():
        preferred = patch.get("preferred_gender", base.get("preferred_gender"))
        required = patch.get("required_gender", base.get("required_gender"))
        if preferred and required and preferred != required:
            raise ValueError("seat gender preference conflicts with the explicit requirement")
    return normalize_requirement({**base, **patch})


def _whole_number(value: Any) -> int | None:
    """解析非负整数域计数，但不接受布尔值。"""

    if isinstance(value, bool):
        return None
    parsed = parse_number(value)
    if parsed is None or parsed < 0 or not float(parsed).is_integer():
        return None
    return int(parsed)

def apply_game_lifecycle(game: Game) -> None:
    """应用牌局生命周期规则，并保持领域状态合法。"""
    lifecycle = derive_game_lifecycle(game.requirement, created_at=game.created_at)
    game.planned_start_at = lifecycle["planned_start_at"]
    game.planned_end_at = lifecycle["planned_end_at"]
    game.expires_at = lifecycle["expires_at"]
    game.requirement = {
        **dict(game.requirement),
        **lifecycle["requirement_patch"],
    }
    apply_game_recruitment_policy(game)

def game_recruitment_task_id(game_id: str) -> str:
    """使用确定性任务ID，从而调度更新不会创建重复项。"""

    return f"scheduled_recruitment_{game_id}"

def recruitment_open_time(game: Game) -> datetime | None:
    if game.planned_start_at is None:
        return None
    return normalize_datetime(game.planned_start_at) - timedelta(hours=DEFAULT_RECRUITMENT_LEAD_HOURS)

def apply_game_recruitment_policy(game: Game, *, at: datetime | None = None) -> None:
    """应用牌局recruitment策略规则，并保持领域状态合法。

    """

    stamp = normalize_datetime(at or now())
    opens_at = recruitment_open_time(game)
    game.recruitment_opens_at = opens_at
    if game.status == GameStatus.CANCELLED:
        status = RecruitmentStatus.CANCELLED
    elif game.status == GameStatus.FINISHED or game.status == GameStatus.READY:
        status = RecruitmentStatus.COMPLETED
    elif opens_at is not None and stamp < opens_at:
        status = RecruitmentStatus.SCHEDULED
    elif game.status == GameStatus.INVITING:
        status = RecruitmentStatus.ACTIVE
    else:
        status = RecruitmentStatus.OPEN
    game.recruitment_status = status
    patch = {
        "recruitment_status": status.value,
        "recruitment_lead_hours": DEFAULT_RECRUITMENT_LEAD_HOURS,
    }
    if opens_at is not None:
        patch["recruitment_opens_at"] = opens_at.isoformat()
    else:
        game.requirement.pop("recruitment_opens_at", None)
    game.requirement = {**dict(game.requirement), **patch}

def game_schedule_sort_key(game: Game) -> tuple[datetime, datetime, str]:
    """将固定时间牌局按时间顺序排前，然后是灵活牌局。"""

    distant_future = datetime.max.replace(tzinfo=DEFAULT_TZ)
    return (
        normalize_datetime(game.planned_start_at) if game.planned_start_at else distant_future,
        normalize_datetime(game.created_at),
        game.game_id,
    )

def expire_game_if_stale(game: Game, *, at: datetime, trace_id: str) -> StateTransition | None:
    """将过期的牌局ifstale标记为终态并保留审计记录。"""
    # 实际开打后，由可信结束事件办结，不能把计划到期当成散场证据。
    if game.is_playing:
        return None
    if game.status.value not in {GameStatus.FORMING.value, GameStatus.INVITING.value, GameStatus.READY.value}:
        return None
    if game.expires_at is None:
        apply_game_lifecycle(game)
    if game.expires_at is None or at < game.expires_at:
        return None
    old = game.status.value
    if game.status == GameStatus.READY or game.remaining_seats() <= 0:
        game.status = GameStatus.FINISHED
        game.closed_reason = "game_time_elapsed"
    else:
        game.status = GameStatus.CANCELLED
        game.closed_reason = "expired_without_full_table"
    apply_game_recruitment_policy(game, at=at)
    game.updated_at = at
    return StateTransition("game", game.game_id, old, game.status.value, game.closed_reason, trace_id)

def planned_game_start_at(requirement: dict[str, Any], *, created_at: datetime) -> datetime | None:
    """读取实际会写入局的固定开场。只有已排期的纯钟点才采用建局当天。"""
    planned_start_at = first_datetime_value(
        requirement,
        "planned_start_at",
        "start_at",
        "start_datetime",
        "start_time_at",
        "start_time",
    )
    if planned_start_at is None and str(requirement.get("start_time_kind") or "").strip() == START_KIND_SCHEDULED:
        return parse_start_time_on_created_date(requirement.get("start_time"), created_at=created_at)
    return planned_start_at


def flexible_opening_not_before(requirement: dict[str, Any]) -> datetime | None:
    """读取已落库的时间边界。它可限制开场，但不会选定开场。"""
    value = requirement.get(OPENING_NOT_BEFORE)
    if value is None:
        return None
    if not isinstance(value, str) or (stamp := datetime.fromisoformat(value)).utcoffset() is None:
        raise ValueError("opening_not_before_at requires a datetime with offset")
    return stamp.astimezone(DEFAULT_TZ)


def derive_game_lifecycle(requirement: dict[str, Any], *, created_at: datetime) -> dict[str, Any]:
    """根据权威事实推导牌局生命周期，不引入未经证实的信息。"""
    requirement = dict(requirement or {})
    created_at = normalize_datetime(created_at)
    start_kind = str(requirement.get("start_time_kind") or "").strip()
    planned_start_at = planned_game_start_at(requirement, created_at=created_at)
    duration_hours = duration_hours_from_requirement(requirement)
    planned_end_at: datetime | None = None
    if planned_start_at is not None:
        planned_end_at = planned_start_at + timedelta(hours=duration_hours)

    if start_kind == START_KIND_ASAP_WHEN_FULL:
        expires_at = created_at + timedelta(hours=DEFAULT_ASAP_GAME_TTL_HOURS)
    elif planned_end_at is not None:
        expires_at = planned_end_at
    elif planned_start_at is not None:
        expires_at = planned_start_at + timedelta(hours=DEFAULT_UNKNOWN_DURATION_HOURS)
    else:
        expires_at = created_at + timedelta(hours=DEFAULT_ASAP_GAME_TTL_HOURS)

    floor = flexible_opening_not_before(requirement)
    if floor is not None:
        if planned_start_at is not None and planned_start_at < floor:
            raise ValueError("planned opening is before its verified earliest start")
        if planned_start_at is None:
            local_midnight = datetime.combine(floor.date() + timedelta(days=1), time.min, tzinfo=DEFAULT_TZ)
            expires_at = min(expires_at, local_midnight)
            if start_kind != START_KIND_ASAP_WHEN_FULL or floor >= expires_at:
                raise ValueError("flexible opening bound requires an enforceable game lifetime")

    patch: dict[str, Any] = {
        "lifecycle_expires_at": expires_at.isoformat(),
        "lifecycle_ttl_hours": round((expires_at - created_at).total_seconds() / 3600, 3),
    }
    if planned_start_at is not None:
        patch["planned_start_at"] = planned_start_at.isoformat()
    if planned_end_at is not None:
        patch["planned_end_at"] = planned_end_at.isoformat()
    if start_kind == START_KIND_ASAP_WHEN_FULL:
        patch["latest_start_at"] = expires_at.isoformat()
    return {
        "planned_start_at": planned_start_at,
        "planned_end_at": planned_end_at,
        "expires_at": expires_at,
        "requirement_patch": patch,
    }

def duration_hours_from_requirement(requirement: dict[str, Any]) -> float:
    """计算内部排期和用房时长；缺具体约定时，默认值不得超过有效上限。"""
    raw = first_present_value(requirement, "duration_hours", "duration")
    parsed = parse_number(raw)
    if parsed is not None and parsed > 0:
        return min(24.0, parsed)
    duration_kind = str(requirement.get("duration_kind") or "").strip()
    default_hours = (DEFAULT_OVERNIGHT_DURATION_HOURS if duration_kind == DURATION_KIND_OVERNIGHT
                     else DEFAULT_UNKNOWN_DURATION_HOURS)
    maximum = parse_number(requirement.get("max_duration_hours"))
    if maximum is not None and isfinite(maximum) and maximum > 0:
        # 这里只限制内部预估，不能把上限写成对外的实际约定。
        return min(default_hours, maximum)
    return default_hours

def first_datetime_value(payload: dict[str, Any], *keys: str) -> datetime | None:
    for key in keys:
        value = payload.get(key)
        if is_blank_value(value):
            continue
        parsed = parse_datetime_value(value)
        if parsed is not None:
            return parsed
    return None

def parse_datetime_value(value: Any) -> datetime | None:
    """解析datetimevalue，并把非结构化输入转换为稳定合同。"""
    if is_blank_value(value):
        return None
    if isinstance(value, datetime):
        return normalize_datetime(value)
    try:
        return normalize_datetime(datetime.fromisoformat(str(value)))
    except ValueError:
        return None

def normalize_datetime(value: datetime) -> datetime:
    """规范化datetime，消除等价输入之间的表示差异。"""
    if value.tzinfo is None:
        return value.replace(tzinfo=DEFAULT_TZ)
    return value

def parse_start_time_on_created_date(value: Any, *, created_at: datetime) -> datetime | None:
    """解析starttimeoncreateddate，并把非结构化输入转换为稳定合同。"""
    if is_blank_value(value):
        return None
    text = str(value).strip()
    match = re.fullmatch(r"(?P<hour>\d{1,2})(?::|：)?(?P<minute>\d{2})?", text)
    if match is None:
        match = re.fullmatch(r"(?P<hour>\d{1,2})\s*(?:点|时)(?P<minute>\d{1,2})?", text)
    if match is None:
        return None
    hour = int(match.group("hour"))
    minute = int(match.group("minute") or 0)
    if hour > 23 or minute > 59:
        return None
    return created_at.replace(hour=hour, minute=minute, second=0, microsecond=0)
