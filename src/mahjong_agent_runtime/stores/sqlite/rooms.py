"""实现 SQLite 存储层的rooms数据访问与事务操作。

"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any
from datetime import datetime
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
from .serialization import (
    _dumps,
    _loads,
    _now_iso,
    _room_reservation_from_payload,
)

class SQLiteRoomsStoreMixin:
    """从兼容性存储中提取的后端特定操作。"""

    __slots__ = ()

    def configure_rooms(
        self,
        room_ids: list[str],
        *,
        room_specs: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        """持久化门店包间列表及其可选烟况和翻台缓冲属性。"""
        normalized = list(dict.fromkeys(str(item).strip() for item in room_ids if str(item).strip()))
        stamp = _now_iso()
        with self._lock, self._connection:
            self._connection.execute("DELETE FROM runtime_rooms")
            self._connection.execute("DELETE FROM runtime_room_specs")
            self._connection.executemany(
                "INSERT INTO runtime_rooms(room_id, updated_at) VALUES (?, ?)",
                [(room_id, stamp) for room_id in normalized],
            )
            if room_specs:
                spec_rows = []
                for room_id in normalized:
                    spec = normalize_room_spec(room_specs.get(room_id))
                    if spec:
                        spec_rows.append((room_id, _dumps(spec), stamp))
                if spec_rows:
                    self._connection.executemany(
                        "INSERT INTO runtime_room_specs(room_id, payload, updated_at) VALUES (?, ?, ?)",
                        spec_rows,
                    )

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
            room_ids = self.room_ids
            specs = self.room_specs
            all_reservations = tuple(self.room_reservations.values())
            occupied = {
                item.room_id
                for item in all_reservations
                if room_reservation_blocks_window(item, start=start, end=end, at=stamp, room_specs=specs)
            }
            available = [
                room_id
                for room_id in room_ids
                if room_id not in occupied and room_compatible_with_smoke(specs.get(room_id), smoke_preference)
            ]
            next_available = (
                earliest_available_room_at(
                    room_ids=room_ids,
                    reservations=all_reservations,
                    start=start,
                    end=end,
                    at=stamp,
                    room_specs=specs,
                    smoke_preference=smoke_preference,
                )
                if room_ids and not available
                else None
            )
            clearance_notices = smoke_clearance_notices_for_window(
                available_room_ids=available,
                reservations=all_reservations,
                start=start,
                room_specs=specs,
            )
            return {
                "configured": bool(room_ids),
                "start_at": start.isoformat(),
                "end_at": end.isoformat(),
                "room_count": len(room_ids),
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
        with self._write_transaction():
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
            self._save_room_reservation(reservation)
            transition = StateTransition(
                "room_reservation",
                reservation.reservation_id,
                None,
                reservation.status,
                "reserve_room",
                trace_id,
            )
            self._append_transition(transition)
            return reservation, transition

    def assign_game_room(
        self, game_id: str, *, room_id: str, public_room_label: str, at: datetime, trace_id: str,
    ) -> tuple[RoomReservation, list[StateTransition]]:
        """同一写事务核对实时房态和本局条件，防止两个店员重复分房或占用同一间。"""
        with self._write_transaction():
            reservation, transitions = prepare_game_room_assignment(
                self.require_game(game_id), room_id=room_id, public_room_label=public_room_label, at=at,
                trace_id=trace_id, room_ids=self.room_ids, reservations=self.room_reservations.values(),
            )
            if transitions:
                self._save_room_reservation(reservation)
                self._append_transition(transitions[0])
            return reservation, transitions

    def _save_room_reservation(self, reservation: RoomReservation) -> None:
        """在调用方写事务中同步房态索引与预约事实，保留原预约标识。"""
        self._connection.execute(
            """
            INSERT INTO runtime_room_reservations(
                reservation_id, room_id, conversation_id, game_id, start_at, end_at, status, payload, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(reservation_id) DO UPDATE SET
                room_id=excluded.room_id,
                start_at=excluded.start_at, end_at=excluded.end_at, status=excluded.status,
                payload=excluded.payload, updated_at=excluded.updated_at
            """,
            (
                reservation.reservation_id, reservation.room_id, reservation.conversation_id,
                reservation.game_id or "", reservation.start_at.isoformat(), reservation.end_at.isoformat(),
                reservation.status, _dumps(reservation.to_dict()), reservation.updated_at.isoformat(),
            ),
        )

    def _release_room_reservations_for_game(
        self,
        game_id: str,
        *,
        trace_id: str,
        reason: str,
        at: datetime | None = None,
    ) -> list[StateTransition]:
        """在调用方事务内释放局所占用的房间，实际散场沿用其可信事件时间。"""
        rows = self._connection.execute(
            """
            SELECT payload
            FROM runtime_room_reservations
            WHERE game_id = ? AND status IN ('held', 'confirmed', 'occupied')
            """,
            (game_id,),
        ).fetchall()
        transitions: list[StateTransition] = []
        stamp = at or now()
        for row in rows:
            reservation = _room_reservation_from_payload(_loads(row["payload"]))
            old = reservation.status
            reservation.status = "released"
            reservation.updated_at = stamp
            self._save_room_reservation(reservation)
            transition = StateTransition(
                "room_reservation",
                reservation.reservation_id,
                old,
                reservation.status,
                reason,
                trace_id,
                occurred_at=stamp,
            )
            transitions.append(transition)
            self._append_transition(transition)
        return transitions
