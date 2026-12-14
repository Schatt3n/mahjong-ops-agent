"""实现内存存储层的games数据访问能力，主要用于本地运行和测试。

"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Any
from copy import deepcopy
from dataclasses import replace
from ...models import (
    Game,
    GameStatus,
    StateTransition,
    new_id,
    now,
)
from ...domains.recruitment_options import creation_option_root
from ...domains.game_domain import current_game_query_opening_filter, merge_requirement_patch, normalize_current_game_query
from ...domains.game_play import prepare_game_play_finish, prepare_game_play_start
from ...domains.room_assignment import validate_room_capacity_for_full_game, validate_room_capacity_for_new_game
from ...domains.stake_values import stake_options
from ...domains.relationship_domain import game_has_any_avoid_conflict
from ...domains import (
    ALLOWED_GAME_TRANSITIONS,
    PROTECTED_REQUIREMENT_PATCH_FIELDS,
    active_game_participant_ids,
    apply_game_lifecycle,
    apply_game_recruitment_policy,
    classify_current_game_match,
    expire_game_if_stale,
    game_contains_customer,
    game_for_model_context,
    join_projection,
    normalize_game_participants,
    normalize_game_parties,
    normalize_requirement,
    normalize_requirement_with_party,
    ready_commitment_conflicts,
    refresh_requirement_seat_snapshot,
    requested_seat_count_from_search_requirement,
    requirement_overlaps_game,
    score_requirement,
    seat_count_from_payload,
    task_memory_anchor_ids,
)
from ...domains.customer_domain import HOST_CONFIRMATION_REQUIRED, board_only_search_game_projection, scored_game_requirement_fields

class InMemoryGamesStoreMixin:
    """从兼容性存储中提取的后端特定操作。"""

    __slots__ = ()

    def search_current_games(
        self,
        requirement: dict[str, Any],
        limit: int | None = 8,
        *,
        sender_id: str | None = None,
        conversation_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """先按请求方座位与当前作用域排除不可入局对象，再评分并截取结果。"""
        with self._lock:
            requirement = normalize_current_game_query(requirement)
            start_range = current_game_query_opening_filter(requirement)
            has_scored_filters = bool(scored_game_requirement_fields(requirement))
            scored: list[dict[str, Any]] = []
            requested_seats = requested_seat_count_from_search_requirement(requirement, default=1)
            anchor_ids = task_memory_anchor_ids(requirement, sender_id=sender_id)
            task_excluded = set(self.task_memory_excluded_customer_ids(conversation_id, anchor_ids))
            customer = self.customers.get(sender_id or "")
            for game in self.active_games():
                if start_range and (
                    game.planned_start_at is None or not start_range[0] <= game.planned_start_at <= start_range[1]
                ):
                    continue
                if game.remaining_seats() <= 0:
                    continue
                # 容量是可执行匹配的硬边界；评分与limit之前过滤，避免不可入座的局挤掉可用结果。
                projection = join_projection(game, sender_id=sender_id, requested_seats=requested_seats)
                if projection["would_overfill_game"]:
                    continue
                if task_excluded and any(game_contains_customer(game, customer_id) for customer_id in task_excluded):
                    continue
                if sender_id and game_has_any_avoid_conflict(
                    sender_id=sender_id,
                    game=game,
                    relationship_lookup=self.relationship_between,
                ):
                    continue
                score, reasons = score_requirement(requirement, game.requirement)
                match_kind, decision_required_fields = classify_current_game_match(
                    requirement,
                    game.requirement,
                    customer,
                )
                if match_kind == "incompatible":
                    continue
                board_option = match_kind == HOST_CONFIRMATION_REQUIRED
                # 待桌主确认的候选已排除已知冲突，不能仅因缺报价造成负分而丢掉。
                if has_scored_filters and score <= 0 and not board_option:
                    continue
                scored.append(
                    {
                        "game": board_only_search_game_projection(game) if board_option else game_for_model_context(game, self.customers),
                        "score": score,
                        "reasons": [HOST_CONFIRMATION_REQUIRED] if board_option else reasons or ["active_open_game"],
                        "match_kind": match_kind,
                        "decision_required_fields": decision_required_fields,
                        "join_projection": projection,
                    }
                )
            scored.sort(key=lambda item: (item["match_kind"] != HOST_CONFIRMATION_REQUIRED, item["score"]), reverse=True)
            return scored[: int(limit) if limit is not None else None]

    def active_game_for_customer(self, customer_id: str) -> Game | None:
        with self._lock:
            self._expire_stale_games_locked(trace_id="system_lifecycle")
            for game in self.games.values():
                if game.status.value not in {GameStatus.FORMING.value, GameStatus.INVITING.value, GameStatus.READY.value}:
                    continue
                if customer_id in active_game_participant_ids(game):
                    return game
        return None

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
        with self._lock:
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
            transition = StateTransition(
                entity_type="game",
                entity_id=game.game_id,
                from_status=None,
                to_status=game.status.value,
                reason="create_game",
                trace_id=trace_id,
            )
            # 内存实现也遵守全有或全无：发布责任失败不能留下一局无后续安排的状态。
            old_tasks = deepcopy(self.scheduled_tasks)
            old_links = dict(self.game_conversation_link_records)
            transition_count = len(self.transitions)
            try:
                self.games[game.game_id] = game
                self.transitions.append(transition)
                self._sync_game_recruitment_task_locked(game, trace_id=trace_id)
                self._ensure_game_board_arrangement_locked(game.game_id, trace_id=trace_id)
            except Exception:
                self.games.pop(game.game_id, None)
                self.scheduled_tasks.clear()
                self.scheduled_tasks.update(old_tasks)
                self.game_conversation_link_records.clear()
                self.game_conversation_link_records.update(old_links)
                del self.transitions[transition_count:]
                raise
            return game, transition

    def _expire_stale_games_locked(self, *, trace_id: str) -> list[StateTransition]:
        stamp = now()
        transitions: list[StateTransition] = []
        for game in self.games.values():
            transition = expire_game_if_stale(game, at=stamp, trace_id=trace_id)
            if transition is not None:
                transitions.append(transition)
                _, recruitment_transition = self._sync_game_recruitment_task_locked(game, trace_id=trace_id)
                if recruitment_transition is not None:
                    transitions.append(recruitment_transition)
                transitions.extend(
                    self._release_room_reservations_for_game_locked(
                        game.game_id,
                        trace_id=trace_id,
                        reason="game_lifecycle_closed",
                    )
                )
        if transitions:
            known_transition_ids = {id(item) for item in self.transitions}
            self.transitions.extend(item for item in transitions if id(item) not in known_transition_ids)
        return transitions

    def update_game_requirement(
        self,
        *,
        game_id: str,
        requirement_patch: dict[str, Any],
        reason: str,
        trace_id: str,
    ) -> tuple[Game, StateTransition]:
        """更新牌局条件；首次确认自招档位时在同一锁内唤醒各询局者的回告责任。"""

        with self._lock:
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
            # 部分条件的补充保留原已知日期；明确重设开场时间时才重新推导。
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
            # 先用拟议局况核验招募归属，拒绝时不发布新时间。成功后仍按改期、排期顺序记账。
            transition_index = len(self.transitions)
            self._sync_game_recruitment_task_locked(prospective, trace_id=trace_id)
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
            self.transitions.insert(transition_index, transition)
            if (game.requirement.get("recruitment_mode") == "board_only"
                    and not previously_known_stake and stake_options(game.requirement)):
                self._activate_board_stake_updates_locked(game, trace_id=trace_id, at=game.updated_at)
            return game, transition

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
        with self._lock:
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
            self.transitions.append(transition)
            if target in {GameStatus.CANCELLED, GameStatus.FINISHED}:
                self.transitions.extend(
                    self._release_room_reservations_for_game_locked(
                        game.game_id,
                        trace_id=trace_id,
                        reason="game_status_closed",
                    )
                )
                self._sync_game_recruitment_task_locked(game, trace_id=trace_id)
            return game, transition

    def start_game_play(
        self, game_id: str, *, attendee_ids: Sequence[str], room_id: str, at: datetime, trace_id: str
    ) -> tuple[Game, list[StateTransition]]:
        """在同一锁内验证到场名单、锁定包间，并写入实际开局记录。"""
        with self._lock:
            game = self.require_game(game_id)
            prepared = prepare_game_play_start(
                game, attendee_ids=attendee_ids, room_id=room_id, at=at, trace_id=trace_id,
                games=self.games.values(), room_ids=self.room_ids, reservations=self.room_reservations.values(),
            )
            if prepared is None:
                return game, []
            updated, reservation, transitions = prepared
            self.room_reservations[reservation.reservation_id] = reservation
            self.games[game_id] = updated
            self.transitions.extend(transitions)
            return updated, transitions

    def finish_game_play(self, game_id: str, *, at: datetime, trace_id: str) -> tuple[Game, list[StateTransition]]:
        """在同一锁内验证散场时刻、保存结束记录并释放该局占房。"""
        with self._lock:
            game = self.require_game(game_id)
            prepared = prepare_game_play_finish(game, at=at, trace_id=trace_id)
            if prepared is None:
                return game, []
            updated, transitions = prepared
            transitions.extend(self._release_room_reservations_for_game_locked(
                game_id, trace_id=trace_id, reason="game_play_completed", at=updated.actual_ended_at,
            ))
            self.games[game_id] = updated
            self.transitions.extend(transitions)
            return updated, transitions

    def require_game(self, game_id: str) -> Game:
        """读取并确认牌局存在；缺失时立即以领域异常终止。"""
        game = self.games.get(game_id)
        if game is None:
            raise ValueError(f"game not found: {game_id}")
        return game

    def game_participation_revision(self, game_id: str, customer_id: str) -> int:
        """从审计尾部读取原桌或该席位最新顺序，找到后停止。"""
        targets = {("game", game_id), ("game_participant", f"{game_id}:{customer_id}")}
        with self._lock:
            for revision in range(len(self.transitions), 0, -1):
                transition = self.transitions[revision - 1]
                if (transition.entity_type, transition.entity_id) in targets:
                    return revision
        return 0
