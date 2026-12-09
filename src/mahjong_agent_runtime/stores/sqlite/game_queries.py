"""实现 SQLite 存储层的牌局queries数据访问与事务操作。

"""

from __future__ import annotations

from typing import Any
from ...models import (
    Game,
    GameStatus,
)
from ...domains.relationship_domain import game_has_any_avoid_conflict
from ...domains import (
    active_game_participant_ids,
    classify_current_game_match,
    game_contains_customer,
    game_for_model_context,
    join_projection,
    requested_seat_count_from_search_requirement,
    score_requirement,
    task_memory_anchor_ids,
)
from ...domains.customer_domain import HOST_CONFIRMATION_REQUIRED, board_only_search_game_projection, scored_game_requirement_fields
from ...domains.game_domain import current_game_query_opening_filter, normalize_current_game_query

class SQLiteGameQueriesStoreMixin:
    """从兼容存储中提取的后端特定操作。"""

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
        self._expire_stale_games(trace_id="system_lifecycle")
        for game in self.games.values():
            if game.status.value not in {GameStatus.FORMING.value, GameStatus.INVITING.value, GameStatus.READY.value}:
                continue
            if customer_id in active_game_participant_ids(game):
                return game
        return None
