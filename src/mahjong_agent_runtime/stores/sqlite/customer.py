"""实现 SQLite 存储层的客户数据访问与事务操作。

"""

from __future__ import annotations

from typing import Any
from ...models import (
    CustomerProfile,
    CustomerRelationship,
    Game,
    GameStatus,
)
from ...domains import (
    customer_option_load,
    normalize_requirement,
    relationship_context_for_sender,
    relationship_pair_key,
    score_customer,
    score_customer_relationships,
    task_memory_anchor_ids,
)
from ...domains.customer_play_preference import AttendancePreference, completed_game_preference
from ...domains.contact_isolation import check_session_condition_conflict, is_customer_in_mahjong_pool
from .serialization import (
    _dumps,
    _game_from_payload,
    _loads,
    _now_iso,
    _relationship_from_payload,
)

class SQLiteCustomerStoreMixin:
    """从兼容存储中提取的后端特定操作。"""

    __slots__ = ()

    def upsert_customer(self, profile: CustomerProfile) -> None:
        """新增或更新客户，使重复写入收敛到同一条记录。"""
        with self._lock, self._connection:
            self._connection.execute(
                """
                INSERT INTO runtime_customers(customer_id, payload, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(customer_id) DO UPDATE SET
                    payload=excluded.payload,
                    updated_at=excluded.updated_at
                """,
                (profile.customer_id, _dumps(profile.to_dict()), _now_iso()),
            )

    def completed_game_preference(self, customer_id: str) -> AttendancePreference | None:
        """先由占位索引或多人席已知成员缩小牌局，最后仍以实际到店名单为准。"""
        with self._lock:
            rows = self._connection.execute(
                """
                WITH candidate_games AS (
                    SELECT game_id FROM runtime_game_participants WHERE customer_id = ?
                    UNION
                    SELECT party.game_id FROM runtime_game_participants AS party
                    WHERE party.known_member_ids <> json_array(party.customer_id) AND EXISTS (
                        SELECT 1 FROM json_each(party.known_member_ids) AS member
                        WHERE member.type = 'text' AND member.value = ?
                    )
                )
                SELECT game.payload
                FROM candidate_games AS candidate
                JOIN runtime_games AS game ON game.game_id = candidate.game_id
                WHERE game.status = ? AND EXISTS (
                    SELECT 1 FROM json_each(game.payload, '$.actual_attendee_ids') AS attendee
                    WHERE attendee.type = 'text' AND attendee.value = ?
                )
                """,
                (customer_id, customer_id, GameStatus.FINISHED.value, customer_id),
            )
            return completed_game_preference((_game_from_payload(_loads(row["payload"])) for row in rows), customer_id)

    def upsert_customer_relationship(self, relationship: CustomerRelationship) -> None:
        """新增或更新客户关系，使重复写入收敛到同一条记录。"""
        pair_key = relationship_pair_key(relationship.customer_a_id, relationship.customer_b_id)
        with self._lock, self._connection:
            self._connection.execute(
                """
                INSERT INTO runtime_customer_relationships(pair_key, customer_a_id, customer_b_id, payload, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(pair_key) DO UPDATE SET
                    customer_a_id=excluded.customer_a_id,
                    customer_b_id=excluded.customer_b_id,
                    payload=excluded.payload,
                    updated_at=excluded.updated_at
                """,
                (
                    pair_key,
                    relationship.customer_a_id,
                    relationship.customer_b_id,
                    _dumps(relationship.to_dict()),
                    relationship.updated_at.isoformat(),
                ),
            )

    def relationship_between(self, customer_id: str, other_customer_id: str) -> CustomerRelationship | None:
        with self._lock:
            row = self._connection.execute(
                "SELECT payload FROM runtime_customer_relationships WHERE pair_key = ?",
                (relationship_pair_key(customer_id, other_customer_id),),
            ).fetchone()
            if row is None:
                return None
            return _relationship_from_payload(_loads(row["payload"]))

    def relationship_context_for_sender(self, sender_id: str, games: list[Game]) -> list[dict[str, Any]]:
        return relationship_context_for_sender(
            sender_id=sender_id,
            games=games,
            customers=self.customers,
            relationship_lookup=self.relationship_between,
        )

    def search_customers(
        self,
        requirement: dict[str, Any],
        *,
        exclude_customer_ids: list[str] | None = None,
        ineligible_customer_ids: set[str] | None = None,
        limit: int = 8,
        sender_id: str | None = None,
        conversation_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """查询customers；只返回满足当前作用域和约束的结果。"""
        requirement = normalize_requirement(requirement)
        excluded = set(exclude_customer_ids or [])
        anchor_ids = task_memory_anchor_ids(requirement, sender_id=sender_id, excluded_customer_ids=excluded)
        # 已在局内的参与方是关系锚点，不能再成为本局候选人；
        # 无论模型是否重复传入排除列表都必须成立。
        excluded.update(anchor_ids)
        excluded.update(self.task_memory_excluded_customer_ids(conversation_id, anchor_ids))
        # 续招时已经拒绝的候选不在桌上，只排除本人，不影响其他人的关系匹配。
        excluded.update(ineligible_customer_ids or ())
        self._expire_stale_games(trace_id="system_lifecycle")
        active_games = [
            game
            for game in self.games.values()
            if game.status in {GameStatus.FORMING, GameStatus.INVITING, GameStatus.READY}
        ]
        scored: list[dict[str, Any]] = []
        for customer in self.customers.values():
            if customer.no_contact or customer.customer_id in excluded:
                continue
            if not is_customer_in_mahjong_pool(customer):
                continue
            if check_session_condition_conflict(customer, requirement) is not None:
                continue
            committed, provisional_count = customer_option_load(
                customer.customer_id,
                requirement,
                active_games,
            )
            if committed:
                continue
            score, reasons = score_customer(requirement, customer)
            if provisional_count:
                score -= min(15, provisional_count * 3)
                reasons.append(f"provisional_in_{provisional_count}_overlapping_options")
            relationship_score, relationship_reasons, blocked = score_customer_relationships(
                customer.customer_id,
                anchor_ids,
                self.relationship_between,
            )
            if blocked:
                continue
            score += relationship_score
            reasons.extend(relationship_reasons)
            if score <= 0:
                continue
            scored.append({"customer": customer.to_model_context(), "score": score, "reasons": reasons})
        scored.sort(key=lambda item: item["score"], reverse=True)
        return scored[: int(limit)]
