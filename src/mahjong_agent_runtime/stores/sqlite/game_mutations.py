"""实现 SQLite 存储层的牌局mutations数据访问与事务操作。

"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime
from typing import Any
from ...models import (
    Game,
    GameStatus,
    StateTransition,
    new_id,
    now,
)
from ...domains.recruitment_options import creation_option_root
from ...domains.game_domain import merge_requirement_patch
from ...domains.game_play import prepare_game_play_finish, prepare_game_play_start
from ...domains.room_assignment import validate_room_capacity_for_full_game, validate_room_capacity_for_new_game
from ...domains.stake_values import stake_options
from ...domains import (
    ALLOWED_GAME_TRANSITIONS,
    PROTECTED_REQUIREMENT_PATCH_FIELDS,
    active_game_participant_ids,
    apply_game_lifecycle,
    apply_game_recruitment_policy,
    expire_game_if_stale,
    normalize_game_participants,
    normalize_game_parties,
    normalize_requirement,
    normalize_requirement_with_party,
    ready_commitment_conflicts,
    refresh_requirement_seat_snapshot,
    requirement_overlaps_game,
    seat_count_from_payload,
)
from .serialization import _loads

class SQLiteGameMutationsStoreMixin:
    """从兼容存储中提取的后端特定操作。"""

    __slots__ = ()

    def create_game(
        self,
        *,
        conversation_id: str,
        requirement: dict[str, Any],
        known_players: list[dict[str, Any]],
        trace_id: str,
        registered_by_customer_id: str | None = None,
        alternative_to_game_id: str | None = None,
    ) -> tuple[Game, StateTransition]:
        """原子保存局及看板责任；组织者始终为门店，仅依据 known_players 写入参与者席位。"""
        with self._write_transaction():
            from ...models import new_id

            normalized_requirement = normalize_requirement(requirement)
            default_requester_seat_count = seat_count_from_payload(normalized_requirement, default=1)
            participants = normalize_game_participants(
                known_players=known_players,
                default_requester_seat_count=default_requester_seat_count,
                primary_customer_id=registered_by_customer_id,
            )
            registrar = str(registered_by_customer_id or "").strip() or None
            if registrar:
                for participant in participants:
                    participant.registered_by_customer_id = registrar
            option_root = creation_option_root(
                self,
                conversation_id=conversation_id,
                requirement=normalized_requirement,
                alternative_to_game_id=alternative_to_game_id,
                participants=participants, actor_customer_id=registrar,
            )
            parties = normalize_game_parties(participants)
            claimed_seats = sum(
                max(1, int(item.seat_count))
                for item in participants
                if item.status in {"joined", "confirmed"}
            )
            if claimed_seats > 4:
                raise ValueError(f"initial participants exceed table capacity: {claimed_seats}>4")

            # 在建局事务中固定原委托任务，后续退席、接管席位及切换目标都不改变它。
            creation_task = self.current_task_context(conversation_id, registrar) if registrar else None
            game = Game(
                game_id=new_id("game"),
                conversation_id=conversation_id,
                creation_task_context_id=creation_task.task_context_id if creation_task else None,
                option_root_game_id=option_root,
                requirement=normalize_requirement_with_party(normalized_requirement, parties),
                participants=participants,
                parties=parties,
            )
            apply_game_lifecycle(game)
            conflicts = ready_commitment_conflicts(
                game,
                active_game_participant_ids(game),
                list(self.games.values()),
            )
            if conflicts:
                raise ValueError(
                    "participants already committed to overlapping ready games: "
                    + ",".join(item.game_id for item in conflicts)
                )
            stamp = now()
            validate_room_capacity_for_new_game(
                game,
                at=stamp,
                room_ids=self.room_ids,
                reservations=self.room_reservations.values(),
                room_specs=self.room_specs,
            )
            if game.remaining_seats() == 0:
                validate_room_capacity_for_full_game(
                    game,
                    at=stamp,
                    room_ids=self.room_ids,
                    reservations=self.room_reservations.values(),
                    games=self.games.values(),
                    room_specs=self.room_specs,
                )
            transition = StateTransition("game", game.game_id, None, game.status.value, "create_game", trace_id)
            self._save_game(game)
            self._append_transition(transition)
            _, recruitment_transition = self._sync_game_recruitment_task_in_transaction(game, trace_id=trace_id)
            self._save_game(game)
            if recruitment_transition is not None:
                self._append_transition(recruitment_transition)
            # 看板归属与发布责任和牌局同事务提交；Hook失败或进程崩溃都不会留下孤立的新局。
            self._ensure_game_board_arrangement_in_transaction(game.game_id, trace_id=trace_id)
            return game, transition

    def _expire_stale_games(self, *, trace_id: str) -> list[StateTransition]:
        with self._write_transaction():
            stamp = now()
            transitions: list[StateTransition] = []
            for game in self.games.values():
                transition = expire_game_if_stale(game, at=stamp, trace_id=trace_id)
                if transition is None:
                    continue
                transitions.append(transition)
                self._save_game(game)
                self._append_transition(transition)
                _, recruitment_transition = self._sync_game_recruitment_task_in_transaction(
                    game,
                    trace_id=trace_id,
                )
                self._save_game(game)
                if recruitment_transition is not None:
                    transitions.append(recruitment_transition)
                    self._append_transition(recruitment_transition)
                released = self._release_room_reservations_for_game(
                    game.game_id,
                    trace_id=trace_id,
                    reason="game_lifecycle_closed",
                )
                transitions.extend(released)
            return transitions

    def update_game_requirement(
        self,
        *,
        game_id: str,
        requirement_patch: dict[str, Any],
        reason: str,
        trace_id: str,
    ) -> tuple[Game, StateTransition]:
        """更新牌局条件；首次确认自招档位与持久化回告唤醒在同一事务内提交。"""

        with self._write_transaction():
            return self._update_game_requirement_in_transaction(
                game_id=game_id, requirement_patch=requirement_patch, reason=reason, trace_id=trace_id,
            )

    def _update_game_requirement_in_transaction(
        self, *, game_id: str, requirement_patch: dict[str, Any], reason: str, trace_id: str,
    ) -> tuple[Game, StateTransition]:
        """允许已持写事务的协商路径与一般更新共用条件和招募的不变量。"""
        game = self.require_game(game_id)
        previously_known_stake = bool(stake_options(game.requirement))
        if game.status not in {GameStatus.FORMING, GameStatus.INVITING}:
            raise ValueError(f"game requirement is immutable in status={game.status.value}: {game_id}")
        protected = sorted(PROTECTED_REQUIREMENT_PATCH_FIELDS.intersection(requirement_patch))
        if protected:
            raise ValueError(f"requirement patch contains protected fields: {','.join(protected)}")
        lifecycle_fields = {
            "planned_end_at",
            "lifecycle_expires_at",
            "lifecycle_ttl_hours",
            "latest_start_at",
            "recruitment_opens_at",
            "recruitment_status",
            "recruitment_lead_hours",
        }
        # 只补偏好或档位时保留已确认的带日期开场时间，避免重算成建局当天。
        if {"planned_start_at", "start_at", "start_time", "start_time_kind"} & requirement_patch.keys():
            lifecycle_fields.add("planned_start_at")
        base_requirement = {
            key: value for key, value in game.requirement.items() if key not in lifecycle_fields
        }
        merged = merge_requirement_patch(base_requirement, dict(requirement_patch))
        prospective = replace(
            game,
            requirement=refresh_requirement_seat_snapshot(merged, game.parties, game.remaining_seats()),
        )
        apply_game_lifecycle(prospective)
        conflicts = ready_commitment_conflicts(
            prospective,
            active_game_participant_ids(prospective),
            list(self.games.values()),
        )
        if conflicts:
            raise ValueError(
                "updated requirement conflicts with committed ready games: "
                + ",".join(item.game_id for item in conflicts)
            )
        game.requirement = prospective.requirement
        game.planned_start_at = prospective.planned_start_at
        game.planned_end_at = prospective.planned_end_at
        game.expires_at = prospective.expires_at
        game.recruitment_opens_at = prospective.recruitment_opens_at
        game.recruitment_status = prospective.recruitment_status
        game.updated_at = now()
        transition = StateTransition(
            "game_requirement",
            game.game_id,
            "configured",
            "configured",
            reason or "update_game_requirement",
            trace_id,
        )
        self._save_game(game)
        self._append_transition(transition)
        _, recruitment_transition = self._sync_game_recruitment_task_in_transaction(game, trace_id=trace_id)
        self._save_game(game)
        if recruitment_transition is not None:
            self._append_transition(recruitment_transition)
        if (game.requirement.get("recruitment_mode") == "board_only"
                and not previously_known_stake and stake_options(game.requirement)):
            self._activate_board_stake_updates_in_transaction(game, trace_id=trace_id, at=game.updated_at)
        return game, transition

    def join_game(
        self,
        *,
        game_id: str,
        customer_id: str,
        display_name: str,
        seat_count: int = 1,
        trace_id: str,
        schedule_full_table_notice: bool = False,
        full_table_notice_for_joiner: bool = True,
        expected_participation_terms: dict[str, Any] | None = None,
    ) -> tuple[Game, list[StateTransition]]:
        """通过参与者状态机加入牌局，授权依据随同席位事务核对。"""

        return self.record_candidate_reply(
            game_id=game_id,
            customer_id=customer_id,
            display_name=display_name,
            status="confirmed",
            seat_count=seat_count,
            trace_id=trace_id,
            schedule_full_table_notice=schedule_full_table_notice,
            full_table_notice_for_joiner=full_table_notice_for_joiner,
            expected_participation_terms=expected_participation_terms,
        )

    def update_game_status(
        self,
        *,
        game_id: str,
        status: str,
        reason: str,
        trace_id: str,
        actor_customer_id: str | None = None,
    ) -> tuple[Game, StateTransition]:
        """更新牌局状态，同时维护相关状态不变量；桌上仍有其他在席牌友时禁止整桌取消。"""
        with self._write_transaction():
            game = self.require_game(game_id)
            if game.actual_started_at is not None:
                raise ValueError("actual game play is managed by trusted shop events")
            target = GameStatus(status)
            actor = str(actor_customer_id or "").strip()
            if target == GameStatus.CANCELLED and actor:
                other_active = [
                    item for item in game.active_participants()
                    if item.customer_id != actor
                ]
                if other_active:
                    raise ValueError(
                        "cannot cancel whole game while other confirmed participants remain; "
                        "withdraw the leaving participant instead"
                    )
            old = game.status.value
            allowed = ALLOWED_GAME_TRANSITIONS.get(old, set())
            if target.value != old and target.value not in allowed:
                raise ValueError(f"illegal game status transition: {old}->{target.value}")
            game.status = target
            if target in {GameStatus.CANCELLED, GameStatus.FINISHED}:
                game.closed_reason = reason or target.value
            apply_game_recruitment_policy(game)
            game.updated_at = now()
            transition = StateTransition("game", game.game_id, old, target.value, reason or "update_game_status", trace_id)
            self._save_game(game)
            self._append_transition(transition)
            if target in {GameStatus.CANCELLED, GameStatus.FINISHED}:
                self._release_room_reservations_for_game(
                    game.game_id,
                    trace_id=trace_id,
                    reason="game_status_closed",
                )
                _, recruitment_transition = self._sync_game_recruitment_task_in_transaction(
                    game,
                    trace_id=trace_id,
                )
                self._save_game(game)
                if recruitment_transition is not None:
                    self._append_transition(recruitment_transition)
            return game, transition

    def start_game_play(
        self, game_id: str, *, attendee_ids: Sequence[str], room_id: str, at: datetime, trace_id: str
    ) -> tuple[Game, list[StateTransition]]:
        """在一次写事务内提交同一局的到场、开局和实际占房。"""
        with self._write_transaction():
            game = self.require_game(game_id)
            prepared = prepare_game_play_start(
                game, attendee_ids=attendee_ids, room_id=room_id, at=at, trace_id=trace_id,
                games=self.games.values(), room_ids=self.room_ids, reservations=self.room_reservations.values(),
            )
            if prepared is None:
                return game, []
            updated, reservation, transitions = prepared
            self._save_room_reservation(reservation)
            self._save_game(updated)
            for transition in transitions:
                self._append_transition(transition)
            return updated, transitions

    def finish_game_play(self, game_id: str, *, at: datetime, trace_id: str) -> tuple[Game, list[StateTransition]]:
        """在一次写事务内归档散场与房间释放，重放不会产生第二次释放。"""
        with self._write_transaction():
            game = self.require_game(game_id)
            prepared = prepare_game_play_finish(game, at=at, trace_id=trace_id)
            if prepared is None:
                return game, []
            updated, transitions = prepared
            self._save_game(updated)
            for transition in transitions:
                self._append_transition(transition)
            transitions.extend(self._release_room_reservations_for_game(
                game_id, trace_id=trace_id, reason="game_play_completed", at=updated.actual_ended_at,
            ))
            return updated, transitions

    def require_game(self, game_id: str) -> Game:
        """读取并确认牌局存在；缺失时立即以领域异常终止。"""
        with self._lock:
            row = self._connection.execute("SELECT payload FROM runtime_games WHERE game_id = ?", (game_id,)).fetchone()
            if row is None:
                raise ValueError(f"game not found: {game_id}")
            return self._hydrate_game(_loads(row["payload"]))

    def game_participation_revision(self, game_id: str, customer_id: str) -> int:
        """在两个精确对象上各读取最新审计序号，不加载全量审计。"""
        targets = (("game", game_id), ("game_participant", f"{game_id}:{customer_id}"))
        revision = 0
        with self._lock:
            for target in targets:
                row = self._connection.execute(
                    "SELECT id FROM runtime_state_transitions WHERE entity_type = ? AND entity_id = ? ORDER BY id DESC LIMIT 1",
                    target,
                ).fetchone()
                if row is not None:
                    revision = max(revision, int(row["id"]))
        return revision
