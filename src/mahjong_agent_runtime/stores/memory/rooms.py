"""实现内存存储层的rooms数据访问能力，主要用于本地运行和测试。

"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import Any
from ...models import (
    RoomReservation,
    StateTransition,
    new_id,
    now,
)
from ...domains import parse_datetime_value
from ...domains.room_assignment import (
    earliest_available_room_at,
    normalize_room_spec,
    prepare_game_room_assignment,
    room_compatible_with_smoke,
    room_reservation_blocks_window,
    smoke_clearance_notices_for_window,
)

class InMemoryRoomsStoreMixin:
    """从兼容性存储中提取的后端特定操作。"""

    __slots__ = ()

    def configure_rooms(
        self,
        room_ids: list[str],
        *,
        room_specs: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        """配置物理包间列表及其可选烟况和翻台缓冲属性。"""
        with self._lock:
            normalized = list(dict.fromkeys(str(item).strip() for item in room_ids if str(item).strip()))
            self.room_ids = normalized
            normalized_specs: dict[str, dict[str, Any]] = {}
            if room_specs:
                for room_id in normalized:
                    spec = normalize_room_spec(room_specs.get(room_id))
                    if spec:
                        normalized_specs[room_id] = spec
            self.room_specs = normalized_specs

    def search_room_availability(
        self,
        *,
        start_at: Any,
        end_at: Any,
        smoke_preference: str | None = None,
    ) -> dict[str, Any]:
        """查询房间可用性，附带满房时的最早空房点与有烟翻台散味提示。"""
        start = parse_datetime_value(start_at)
        end = parse_datetime_value(end_at)
        if start is None or end is None or end <= start:
            raise ValueError("start_at and end_at must be valid datetimes with end_at after start_at")
        with self._lock:
            stamp = now()
            specs = self.room_specs
            all_reservations = tuple(self.room_reservations.values())
            occupied = {
                item.room_id
                for item in all_reservations
                if room_reservation_blocks_window(item, start=start, end=end, at=stamp, room_specs=specs)
            }
            available = [
                room_id
                for room_id in self.room_ids
                if room_id not in occupied and room_compatible_with_smoke(specs.get(room_id), smoke_preference)
            ]
            next_available = (
                earliest_available_room_at(
                    room_ids=self.room_ids,
                    reservations=all_reservations,
                    start=start,
                    end=end,
                    at=stamp,
                    room_specs=specs,
                    smoke_preference=smoke_preference,
                )
                if self.room_ids and not available
                else None
            )
            clearance_notices = smoke_clearance_notices_for_window(
                available_room_ids=available,
                reservations=all_reservations,
                start=start,
                room_specs=specs,
            )
            return {
                "configured": bool(self.room_ids),
                "start_at": start.isoformat(),
                "end_at": end.isoformat(),
                "room_count": len(self.room_ids),
                "available_room_ids": available,
                "occupied_room_ids": sorted(occupied),
                "available_count": len(available),
                "next_available_room_at": next_available.isoformat() if next_available is not None else None,
                **({"smoke_clearance_notices": clearance_notices} if clearance_notices else {}),
            }

    def reserve_room(
        self,
        *,
        conversation_id: str,
        game_id: str | None,
        start_at: Any,
        end_at: Any,
        room_id: str | None,
        trace_id: str,
    ) -> tuple[RoomReservation, StateTransition]:
        start = parse_datetime_value(start_at)
        end = parse_datetime_value(end_at)
        if start is None or end is None or end <= start:
            raise ValueError("start_at and end_at must be valid datetimes with end_at after start_at")
        with self._lock:
            availability = self.search_room_availability(start_at=start, end_at=end)
            if not availability["configured"]:
                raise ValueError("room inventory is not configured")
            chosen = str(room_id or "").strip()
            available = list(availability["available_room_ids"])
            if chosen and chosen not in available:
                raise ValueError(f"room is unavailable: {chosen}")
            if not chosen:
                if not available:
                    raise ValueError("no room is available for the requested interval")
                chosen = available[0]
            reservation = RoomReservation(
                reservation_id=new_id("room_reservation"),
                room_id=chosen,
                conversation_id=conversation_id,
                game_id=game_id,
                start_at=start,
                end_at=end,
                source_trace_id=trace_id,
            )
            transition = StateTransition(
                "room_reservation",
                reservation.reservation_id,
                None,
                reservation.status,
                "reserve_room",
                trace_id,
            )
            self.room_reservations[reservation.reservation_id] = reservation
            self.transitions.append(transition)
            return reservation, transition

    def assign_game_room(
        self, game_id: str, *, room_id: str, public_room_label: str, at: datetime, trace_id: str,
    ) -> tuple[RoomReservation, list[StateTransition]]:
        """在同一个锁内验证原局及包间库存，只持久化真实分配和审计。"""
        with self._lock:
            reservation, transitions = prepare_game_room_assignment(
                self.require_game(game_id), room_id=room_id, public_room_label=public_room_label, at=at,
                trace_id=trace_id, room_ids=self.room_ids, reservations=self.room_reservations.values(),
            )
            if transitions:
                self.room_reservations[reservation.reservation_id] = reservation
                self.transitions.extend(transitions)
            return reservation, transitions

    def _release_room_reservations_for_game_locked(
        self,
        game_id: str,
        *,
        trace_id: str,
        reason: str,
        at: datetime | None = None,
    ) -> list[StateTransition]:
        """在调用方锁内释放该局占房并返回对应审计记录。"""
        transitions: list[StateTransition] = []
        stamp = at or now()
        for reservation in self.room_reservations.values():
            if reservation.game_id != game_id or reservation.status not in {"held", "confirmed", "occupied"}:
                continue
            old = reservation.status
            reservation.status = "released"
            reservation.updated_at = stamp
            transitions.append(
                StateTransition(
                    "room_reservation",
                    reservation.reservation_id,
                    old,
                    reservation.status,
                    reason,
                    trace_id,
                    occurred_at=stamp,
                )
            )
        return transitions
