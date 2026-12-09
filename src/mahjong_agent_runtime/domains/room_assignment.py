"""核对店家分房、满员原子锁房、防超售容量约束与物理房态提示。"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from datetime import datetime, timedelta
from typing import Any
from unicodedata import category

from ..models import DEFAULT_TZ, Game, GameStatus, RoomReservation, StateTransition, new_id
from .game_domain import START_KIND_ASAP_WHEN_FULL, duration_hours_from_requirement
from .model_context import has_agreed_game_duration


_BLOCKING_ROOM_STATUSES = frozenset({"held", "confirmed", "occupied"})
DEFAULT_SMOKE_CLEARANCE_BUFFER_MINUTES = 15


class RoomCapacityExceededError(ValueError):
    """目标时段没有满足烟况要求的物理空房，后端拒绝超售并附带最早空房点。"""

    def __init__(
        self,
        message: str,
        *,
        reason: str,
        window_start_at: datetime,
        window_end_at: datetime,
        next_available_room_at: datetime | None = None,
        smoke_preference: str | None = None,
    ) -> None:
        super().__init__(message)
        self.reason = reason
        self.window_start_at = window_start_at
        self.window_end_at = window_end_at
        self.next_available_room_at = next_available_room_at
        self.smoke_preference = smoke_preference


def normalize_room_spec(raw: Mapping[str, Any] | None) -> dict[str, Any]:
    """规范化单个物理包间的烟况属性与翻台散味缓冲，保持无配置时的零副作用默认。"""
    if not isinstance(raw, Mapping):
        return {}
    spec: dict[str, Any] = {}
    if isinstance(raw.get("smoking"), bool):
        spec["smoking"] = raw["smoking"]
    turnover = raw.get("turnover_buffer_minutes")
    if isinstance(turnover, (int, float)) and turnover > 0:
        spec["turnover_buffer_minutes"] = int(turnover)
    clearance = raw.get("smoke_clearance_buffer_minutes")
    if isinstance(clearance, (int, float)) and clearance >= 0:
        spec["smoke_clearance_buffer_minutes"] = int(clearance)
    return spec


def room_compatible_with_smoke(room_spec: Mapping[str, Any] | None, smoke_preference: str | None) -> bool:
    """判断物理包间是否兼容牌局烟况；未标注烟况的通用包间默认全部兼容。"""
    smoking_allowed = room_spec.get("smoking") if isinstance(room_spec, Mapping) else None
    pref = str(smoke_preference or "").strip().lower()
    if pref == "no_smoking":
        return smoking_allowed is not True
    if pref == "smoking":
        return smoking_allowed is not False
    return True


def select_compatible_room(
    available_room_ids: Sequence[str],
    *,
    room_specs: Mapping[str, Mapping[str, Any]] | None = None,
    smoke_preference: str | None = None,
) -> str | None:
    """按烟况匹配优先级挑选可用物理包间，尽量把无烟房留给无烟局。"""
    specs = room_specs or {}
    pref = str(smoke_preference or "").strip().lower()
    compatible = [
        room_id for room_id in available_room_ids if room_compatible_with_smoke(specs.get(room_id), pref)
    ]
    if not compatible:
        return None

    def _priority(room_id: str) -> int:
        smoking_allowed = specs.get(room_id, {}).get("smoking") if isinstance(specs.get(room_id), Mapping) else None
        if pref == "no_smoking":
            return 0 if smoking_allowed is False else 1
        if pref == "smoking":
            return 0 if smoking_allowed is True else 1
        # 烟都可或未定：优先分配通用房或有烟房，避免挤占无烟房资源。
        if smoking_allowed is None:
            return 0
        return 1 if smoking_allowed is True else 2

    return min(compatible, key=_priority)


def _effective_reservation_end(
    reservation: RoomReservation,
    *,
    room_specs: Mapping[str, Mapping[str, Any]] | None = None,
) -> datetime:
    """计算含可选翻台缓冲后的预约释放时间；默认缓冲为 0 不改变半开边界。"""
    spec = (room_specs or {}).get(reservation.room_id)
    minutes = int(spec.get("turnover_buffer_minutes") or 0) if isinstance(spec, Mapping) else 0
    return reservation.end_at + timedelta(minutes=minutes) if minutes > 0 else reservation.end_at


def room_reservation_blocks_window(
    reservation: RoomReservation,
    *,
    start: datetime,
    end: datetime,
    at: datetime,
    room_specs: Mapping[str, Mapping[str, Any]] | None = None,
) -> bool:
    """使用半开时间窗；占用超过预计散场仍未释放时继续视为占房。"""
    effective_end = _effective_reservation_end(reservation, room_specs=room_specs)
    return (
        reservation.status in _BLOCKING_ROOM_STATUSES
        and reservation.start_at < end
        and (effective_end > start or (reservation.status == "occupied" and reservation.end_at <= at))
    )


def earliest_available_room_at(
    *,
    room_ids: Sequence[str],
    reservations: Iterable[RoomReservation],
    start: datetime,
    end: datetime,
    at: datetime,
    room_specs: Mapping[str, Mapping[str, Any]] | None = None,
    smoke_preference: str | None = None,
) -> datetime | None:
    """当目标窗口无兼容空房时，沿各兼容房预约时间线推算最早可用开场时刻。"""
    specs = room_specs or {}
    candidate_rooms = [room_id for room_id in room_ids if room_compatible_with_smoke(specs.get(room_id), smoke_preference)]
    if not candidate_rooms:
        return None
    duration = end - start
    if duration <= timedelta(0):
        return None
    active = [item for item in reservations if item.status in _BLOCKING_ROOM_STATUSES]
    # 若当前窗口已有至少一间兼容空房，无需等待。
    occupied_now = {
        item.room_id
        for item in active
        if room_reservation_blocks_window(item, start=start, end=end, at=at, room_specs=specs)
    }
    if any(room_id not in occupied_now for room_id in candidate_rooms):
        return None

    earliest: datetime | None = None
    for room_id in candidate_rooms:
        room_items = [item for item in active if item.room_id == room_id]
        # 仍在超点在打且未释放的包间无法预知散场时间，不据此承诺空房时刻。
        if any(item.status == "occupied" and item.end_at <= at for item in room_items):
            continue
        room_items.sort(key=lambda item: (item.start_at, _effective_reservation_end(item, room_specs=specs)))
        cursor = start
        for item in room_items:
            effective_end = _effective_reservation_end(item, room_specs=specs)
            if effective_end <= cursor:
                continue
            if item.start_at >= cursor + duration:
                break
            cursor = max(cursor, effective_end)
        if earliest is None or cursor < earliest:
            earliest = cursor
    return earliest


def smoke_clearance_notices_for_window(
    *,
    available_room_ids: Sequence[str],
    reservations: Iterable[RoomReservation],
    start: datetime,
    room_specs: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """识别刚结束有烟局且仍在散味通风窗口内的可用包间，提醒店家提前说明或稍候。"""
    specs = room_specs or {}
    available_set = set(available_room_ids)
    if not available_set:
        return []
    notices: list[dict[str, Any]] = []
    seen_rooms: set[str] = set()
    for reservation in reservations:
        if reservation.room_id not in available_set or reservation.room_id in seen_rooms:
            continue
        if reservation.smoked_during_session is not True:
            continue
        if reservation.status not in {"released", "held", "confirmed", "occupied"}:
            continue
        spec = specs.get(reservation.room_id)
        buffer_minutes = (
            int(spec["smoke_clearance_buffer_minutes"])
            if isinstance(spec, Mapping) and "smoke_clearance_buffer_minutes" in spec
            else DEFAULT_SMOKE_CLEARANCE_BUFFER_MINUTES
        )
        if buffer_minutes <= 0:
            continue
        ended_at = reservation.updated_at if reservation.status == "released" else reservation.end_at
        clearance_ready_at = ended_at + timedelta(minutes=buffer_minutes)
        if ended_at <= start < clearance_ready_at:
            seen_rooms.add(reservation.room_id)
            notices.append(
                {
                    "room_id": reservation.room_id,
                    "last_session_smoked": True,
                    "needs_smoke_clearance_notice": True,
                    "clearance_ready_at": clearance_ready_at.isoformat(),
                    "buffer_minutes": buffer_minutes,
                }
            )
    return notices


def game_room_window(game: Game, *, at: datetime) -> tuple[datetime, datetime]:
    """推导牌局的物理占房窗口，与排期承诺及默认 4 小时落房规则保持一致。"""
    stamp = at.astimezone(DEFAULT_TZ) if at.utcoffset() is not None else at.replace(tzinfo=DEFAULT_TZ)
    duration = timedelta(hours=duration_hours_from_requirement(game.requirement))
    if game.planned_start_at is not None:
        start = game.planned_start_at.astimezone(DEFAULT_TZ)
        end = game.planned_end_at.astimezone(DEFAULT_TZ) if game.planned_end_at is not None else start + duration
        if end > start:
            return start, end
    return stamp, stamp + duration


def effective_room_availability_for_window(
    *,
    room_ids: Sequence[str],
    reservations: Iterable[RoomReservation],
    games: Iterable[Game],
    start: datetime,
    end: datetime,
    at: datetime,
    room_specs: Mapping[str, Mapping[str, Any]] | None = None,
    smoke_preference: str | None = None,
    exclude_game_id: str | None = None,
    include_unreserved_ready_games: bool = True,
) -> dict[str, Any]:
    """核算目标窗口的实际可用物理房数：同时扣除显式占房与已成桌待开打的 READY 局名额。

    不向 ``room_reservations`` 写入人造暂锁，从而保持显式预约、店家分房与开打状态机语义纯净。
    """
    specs = room_specs or {}
    stamp = at.astimezone(DEFAULT_TZ) if at.utcoffset() is not None else at.replace(tzinfo=DEFAULT_TZ)
    active_reservations = [item for item in reservations if item.status in _BLOCKING_ROOM_STATUSES]
    has_own_reservation = bool(
        exclude_game_id and any(item.game_id == exclude_game_id for item in active_reservations)
    )
    occupied_room_ids = {
        item.room_id
        for item in active_reservations
        if (exclude_game_id is None or item.game_id != exclude_game_id)
        and room_reservation_blocks_window(item, start=start, end=end, at=stamp, room_specs=specs)
    }
    remaining_rooms = [room_id for room_id in room_ids if room_id not in occupied_room_ids]
    reserved_game_ids = {item.game_id for item in active_reservations if item.game_id}
    synthetic_reservations: list[RoomReservation] = list(active_reservations)
    unreserved_ready_count = 0

    if include_unreserved_ready_games and remaining_rooms:
        # 尚未绑定显式预约的已满 READY 局按烟况严格度排序模拟占位，避免无烟房被宽松局误挤。
        ready_peers: list[tuple[int, str, Game, datetime, datetime]] = []
        for other in games:
            if (
                other.game_id == exclude_game_id
                or other.game_id in reserved_game_ids
                or other.status != GameStatus.READY
                or other.remaining_seats() != 0
                or other.actual_ended_at is not None
            ):
                continue
            other_start, other_end = game_room_window(other, at=stamp)
            if other_start < end and other_end > start:
                pref = str(other.requirement.get("smoke_preference") or "").strip().lower()
                strictness = 0 if pref == "no_smoking" else (1 if pref == "smoking" else 2)
                ready_peers.append((strictness, other.game_id, other, other_start, other_end))
        ready_peers.sort(key=lambda item: (item[0], item[3], item[1]))
        for _, _, peer, peer_start, peer_end in ready_peers:
            pref = str(peer.requirement.get("smoke_preference") or "").strip().lower() or None
            chosen = select_compatible_room(remaining_rooms, room_specs=specs, smoke_preference=pref)
            if chosen is None and remaining_rooms:
                chosen = remaining_rooms[0]
            if chosen is not None:
                remaining_rooms.remove(chosen)
                unreserved_ready_count += 1
                synthetic_reservations.append(
                    RoomReservation(
                        reservation_id=f"virtual_ready:{peer.game_id}",
                        room_id=chosen,
                        conversation_id=peer.conversation_id,
                        game_id=peer.game_id,
                        start_at=peer_start,
                        end_at=peer_end,
                        status="held",
                    )
                )

    compatible_rooms = [
        room_id for room_id in remaining_rooms if room_compatible_with_smoke(specs.get(room_id), smoke_preference)
    ]
    next_available = (
        earliest_available_room_at(
            room_ids=room_ids,
            reservations=synthetic_reservations,
            start=start,
            end=end,
            at=stamp,
            room_specs=specs,
            smoke_preference=smoke_preference,
        )
        if room_ids and not compatible_rooms
        else None
    )
    return {
        "configured": bool(room_ids),
        "room_count": len(room_ids),
        "available_room_ids": compatible_rooms,
        "available_count": len(compatible_rooms),
        "unreserved_ready_count": unreserved_ready_count,
        "has_own_reservation": has_own_reservation,
        "next_available_room_at": next_available,
    }


def validate_room_capacity_for_new_game(
    game: Game,
    *,
    at: datetime,
    room_ids: Sequence[str],
    reservations: Iterable[RoomReservation],
    room_specs: Mapping[str, Mapping[str, Any]] | None = None,
) -> None:
    """建局前置校验：显式物理占房已满时拒绝新建必超售定时局，并返回最早空房时刻。"""
    if not room_ids:
        return
    is_scheduled = (
        game.planned_start_at is not None
        and str(game.requirement.get("start_time_kind") or "").strip().lower() != START_KIND_ASAP_WHEN_FULL
    )
    if not is_scheduled and game.remaining_seats() > 0:
        return
    start, end = game_room_window(game, at=at)
    smoke_pref = str(game.requirement.get("smoke_preference") or "").strip().lower() or None
    snapshot = effective_room_availability_for_window(
        room_ids=room_ids,
        reservations=reservations,
        games=(),
        start=start,
        end=end,
        at=at,
        room_specs=room_specs,
        smoke_preference=smoke_pref,
        exclude_game_id=game.game_id,
        include_unreserved_ready_games=False,
    )
    if snapshot["available_count"] > 0 or snapshot["has_own_reservation"]:
        return
    next_at = snapshot["next_available_room_at"]
    suffix = f"; next_available_room_at={next_at.isoformat()}" if next_at is not None else ""
    raise RoomCapacityExceededError(
        f"no compatible room available for game window {start.isoformat()}..{end.isoformat()}{suffix}",
        reason="no_compatible_room_for_new_game",
        window_start_at=start,
        window_end_at=end,
        next_available_room_at=next_at,
        smoke_preference=smoke_pref,
    )


def validate_room_capacity_for_full_game(
    game: Game,
    *,
    at: datetime,
    room_ids: Sequence[str],
    reservations: Iterable[RoomReservation],
    games: Iterable[Game],
    room_specs: Mapping[str, Mapping[str, Any]] | None = None,
) -> None:
    """凑齐 4 席转 READY 前的防超售硬闸门：显式预约与重叠 READY 局合计不得超过兼容物理房数。

    已持有本局显式占房（如已分房/先订房后掉人成 371 补位）自动豁免放行。
    """
    if not room_ids:
        return
    stamp = at.astimezone(DEFAULT_TZ) if at.utcoffset() is not None else at.replace(tzinfo=DEFAULT_TZ)
    start, end = game_room_window(game, at=stamp)
    smoke_pref = str(game.requirement.get("smoke_preference") or "").strip().lower() or None
    snapshot = effective_room_availability_for_window(
        room_ids=room_ids,
        reservations=reservations,
        games=games,
        start=start,
        end=end,
        at=stamp,
        room_specs=room_specs,
        smoke_preference=smoke_pref,
        exclude_game_id=game.game_id,
        include_unreserved_ready_games=True,
    )
    if snapshot["has_own_reservation"] or snapshot["available_count"] > 0:
        return
    next_at = snapshot["next_available_room_at"]
    suffix = f"; next_available_room_at={next_at.isoformat()}" if next_at is not None else ""
    raise RoomCapacityExceededError(
        f"no compatible room available to fill game {game.game_id} for {start.isoformat()}..{end.isoformat()}{suffix}",
        reason="no_compatible_room_for_ready_game",
        window_start_at=start,
        window_end_at=end,
        next_available_room_at=next_at,
        smoke_preference=smoke_pref,
    )


def prepare_game_room_assignment(
    game: Game, *, room_id: str, public_room_label: str, at: datetime, trace_id: str,
    room_ids: Sequence[str], reservations: Iterable[RoomReservation],
) -> tuple[RoomReservation, list[StateTransition]]:
    """在 Store 锁内为同局预留真实空房，生成可审计的新预约或返回幂等结果。"""
    if not isinstance(at, datetime) or at.utcoffset() is None:
        raise ValueError("room assignment time requires a timezone")
    stamp = at.astimezone(DEFAULT_TZ)
    if (game.status != GameStatus.READY or game.seats_total != 4
            or game.seat_summary()["claimed_seats"] != 4 or game.actual_started_at is not None
            or game.actual_ended_at is not None or game.expires_at is not None and game.expires_at <= stamp):
        raise ValueError("only a full ready game that has not started can be assigned a room")
    end = game.planned_end_at
    if (game.planned_start_at is None or end is None or not has_agreed_game_duration(game.requirement)
            or end <= max(stamp, game.planned_start_at)):
        raise ValueError("room assignment requires an agreed remaining game window")
    start = max(stamp, game.planned_start_at)
    if room_id not in room_ids:
        raise ValueError("room is not configured")
    label = public_room_label.strip() if isinstance(public_room_label, str) else ""
    if not 0 < len(label) <= 80 or any(category(char)[0] == "C" or category(char) in {"Zl", "Zp"} for char in label):
        raise ValueError("a valid public room label is required")

    live = [item for item in reservations
            if item.status in _BLOCKING_ROOM_STATUSES and (item.end_at > stamp or item.status == "occupied")]
    own = [item for item in live if item.game_id == game.game_id]
    if (len(own) > 1 or any(item.room_id != room_id or item.conversation_id != game.conversation_id
                           or item.status == "occupied" for item in own)):
        raise ValueError("game already has a conflicting room reservation")
    previous = own[0] if own else None
    if previous is not None and previous.public_room_label is not None:
        # 服务端时钟随重试前进；已经审批过的同一房名和窗口无需再次写入或缩短。
        if (previous.status == "confirmed" and previous.public_room_label == label
                and game.planned_start_at <= previous.start_at <= start and previous.end_at == end):
            return previous, []
        raise ValueError("game already has a different room assignment")
    if previous is not None and (previous.start_at, previous.end_at) != (start, end):
        raise ValueError("game already has a different room reservation window")
    if any(item is not previous and item.room_id == room_id
           and room_reservation_blocks_window(item, start=start, end=end, at=stamp) for item in live):
        raise ValueError("room is unavailable for the game window")

    if previous is None:
        assigned = RoomReservation(
            reservation_id=new_id("room_reservation"), room_id=room_id, conversation_id=game.conversation_id,
            game_id=game.game_id, start_at=start, end_at=end, status="confirmed", source_trace_id=trace_id,
            created_at=stamp, updated_at=stamp, public_room_label=label,
        )
    else:
        assigned = replace(previous, status="confirmed", public_room_label=label, updated_at=stamp,
                           source_trace_id=trace_id)
    transition = StateTransition(
        "room_reservation", assigned.reservation_id, previous.status if previous else None,
        "confirmed", "owner_assigned_game_room", trace_id, occurred_at=stamp,
    )
    return assigned, [transition]
