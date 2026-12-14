"""实现 SQLite 存储层的群聊聊天数据访问与事务操作。

"""

from __future__ import annotations

from datetime import datetime, timedelta

from ...domains import game_schedule_sort_key
from ...models import (
    GameStatus,
    ScheduledAgentTask,
    ScheduledTaskStatus,
    StateTransition,
    ToolResult,
    new_id,
    now,
)
from .serialization import _dumps, _loads, _scheduled_agent_task_from_payload
from ..board_arrangement import board_arrangement_projection, board_room_candidates


class SQLiteGroupChatStoreMixin:
    """使用 SQLite 持久化群会话、看板快照、身份映射与席位认领数据。"""

    __slots__ = ()

    def upsert_channel_identity(self, identity):
        """新增或更新通道身份映射，使重复写入收敛到同一条记录。"""
        identity.updated_at = now()
        with self._write_transaction():
            row = self._connection.execute(
                "SELECT payload FROM runtime_channel_identities WHERE channel = ? AND external_user_id = ?",
                (identity.channel, identity.external_user_id),
            ).fetchone()
            if row is not None:
                identity.created_at = self._channel_identity_from_payload(_loads(row["payload"])).created_at
            self._connection.execute(
                """
                INSERT INTO runtime_channel_identities(
                    channel, external_user_id, customer_id, can_private_message, payload, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(channel, external_user_id) DO UPDATE SET
                    customer_id=excluded.customer_id,
                    can_private_message=excluded.can_private_message,
                    payload=excluded.payload,
                    updated_at=excluded.updated_at
                """,
                (
                    identity.channel,
                    identity.external_user_id,
                    identity.customer_id,
                    int(identity.can_private_message),
                    _dumps(identity.to_dict()),
                    identity.updated_at.isoformat(),
                ),
            )
            return identity

    def get_channel_identity(self, channel: str, external_user_id: str):
        """读取通道身份映射；返回值只反映当前存储或运行快照。"""
        with self._lock:
            row = self._connection.execute(
                "SELECT payload FROM runtime_channel_identities WHERE channel = ? AND external_user_id = ?",
                (channel, external_user_id),
            ).fetchone()
            return self._channel_identity_from_payload(_loads(row["payload"])) if row else None

    def get_channel_identity_for_customer(self, customer_id: str, channel: str = "wechaty"):
        """读取通道身份映射for客户；返回值只反映当前存储或运行快照。"""
        with self._lock:
            row = self._connection.execute(
                """
                SELECT payload FROM runtime_channel_identities
                WHERE customer_id = ? AND channel = ?
                ORDER BY can_private_message DESC, updated_at DESC
                LIMIT 1
                """,
                (customer_id, channel),
            ).fetchone()
            return self._channel_identity_from_payload(_loads(row["payload"])) if row else None

    def upsert_group_room_policy(self, policy):
        """新增或更新群聊房间策略，使重复写入收敛到同一条记录。"""
        policy.updated_at = now()
        with self._write_transaction():
            self._connection.execute(
                """
                INSERT INTO runtime_group_room_policies(room_id, channel, managed, allow_member_dm_reference, payload, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(room_id) DO UPDATE SET
                    channel=excluded.channel,
                    managed=excluded.managed,
                    allow_member_dm_reference=excluded.allow_member_dm_reference,
                    payload=excluded.payload,
                    updated_at=excluded.updated_at
                """,
                (
                    policy.room_id,
                    policy.channel,
                    int(policy.managed),
                    int(policy.allow_member_dm_reference is True),
                    _dumps(policy.to_dict()),
                    policy.updated_at.isoformat(),
                ),
            )
            return policy

    def get_group_room_policy(self, room_id: str):
        """读取群聊房间策略；返回值只反映当前存储或运行快照。"""
        with self._lock:
            row = self._connection.execute(
                "SELECT payload FROM runtime_group_room_policies WHERE room_id = ?",
                (room_id,),
            ).fetchone()
            return self._group_room_policy_from_payload(_loads(row["payload"])) if row else None

    def list_group_room_policies(self):
        """在读锁内取得全部群策略的独立快照，应用层无需访问SQL或内部属性。"""
        with self._lock:
            return self._board_room_policies()

    def upsert_group_board_state(self, board_state):
        """新增或更新群聊看板状态，使重复写入收敛到同一条记录。

"""

        with self._write_transaction():
            self._connection.execute(
                """
                INSERT INTO runtime_group_board_states(room_id, source_message_id, payload, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(room_id) DO UPDATE SET
                    source_message_id=excluded.source_message_id,
                    payload=excluded.payload,
                    updated_at=excluded.updated_at
                """,
                (
                    board_state.room_id,
                    board_state.source_message_id,
                    _dumps(board_state.to_dict()),
                    board_state.last_published_at.isoformat(),
                ),
            )
            return board_state

    def get_group_board_state(self, room_id: str):
        """读取群聊看板状态；返回值只反映当前存储或运行快照。"""
        with self._lock:
            row = self._connection.execute(
                "SELECT payload FROM runtime_group_board_states WHERE room_id = ?",
                (room_id,),
            ).fetchone()
            return self._group_board_state_from_payload(_loads(row["payload"])) if row else None

    def link_game_conversation(self, link):
        """原子登记一个来源关联；供独立入口调用，不嵌套建局事务。"""
        with self._write_transaction():
            return self._link_game_conversation_in_transaction(link)

    def _link_game_conversation_in_transaction(self, link):
        """由已经持有写事务的建局和补偿路径复用，避免关联先于任务单独提交。"""
        row = self._connection.execute(
            """
            SELECT payload FROM runtime_game_conversation_links
            WHERE game_id = ? AND conversation_id = ? AND room_id = ? AND customer_id = ? AND link_type = ?
            """,
            (link.game_id, link.conversation_id, link.room_id, link.customer_id or "", link.link_type),
        ).fetchone()
        if row is not None:
            return self._game_conversation_link_from_payload(_loads(row["payload"]))
        self._connection.execute(
            """
            INSERT INTO runtime_game_conversation_links(
                link_id, game_id, conversation_id, room_id, customer_id, link_type, payload, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                link.link_id, link.game_id, link.conversation_id, link.room_id,
                link.customer_id or "", link.link_type, _dumps(link.to_dict()), link.created_at.isoformat(),
            ),
        )
        return link

    def game_conversation_links(self, game_id: str | None = None, room_id: str | None = None):
        clauses: list[str] = []
        values: list[str] = []
        if game_id:
            clauses.append("game_id = ?")
            values.append(game_id)
        if room_id:
            clauses.append("room_id = ?")
            values.append(room_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            rows = self._connection.execute(
                f"SELECT payload FROM runtime_game_conversation_links {where} ORDER BY created_at, link_id",
                tuple(values),
            ).fetchall()
            return [self._game_conversation_link_from_payload(_loads(row["payload"])) for row in rows]

    def bind_table_group(self, *, game_id, room_id, trace_id, at=None):
        """事务内重读双向占用，保留本次明确绑定和后续退群事件的时间下限。"""
        from ...group_chat.table_departure import table_group_binding

        with self._write_transaction():
            binding, created = table_group_binding(self, game_id=game_id, room_id=room_id, at=at or now())
            if created:
                binding = self._link_game_conversation_in_transaction(binding)
                self._append_transition(StateTransition("game_conversation_link", binding.link_id, None,
                                                        "bound", "owner_bound_table_group", trace_id))
            return binding

    def apply_table_group_departure(self, *, channel, room_id, external_user_id, event_id, occurred_at,
                                    expected_game_id, source, trace_id, at):
        """同事务处理来源和席位版本、刷新看板、留下后续任务与去重回执。"""
        from ...group_chat.table_departure import departure_event_key, departure_target
        from ...group_chat.table_departure_delivery import plan_table_departure_follow_up

        key = departure_event_key(channel, room_id, external_user_id, event_id, source)
        with self._write_transaction():
            cached = self.idempotent_result(key)
            if cached is not None:
                return {**cached.result, "deduplicated": True, "state_transitions": []}
            outcome, game, participant = departure_target(self, channel=channel, room_id=room_id,
                external_user_id=external_user_id, occurred_at=occurred_at, at=at, expected_game_id=expected_game_id)
            result = {"outcome": outcome, "follow_up": "none", "deduplicated": False, "state_transitions": []}
            if participant is not None:
                recent = self._connection.execute(
                    "SELECT occurred_at FROM runtime_state_transitions WHERE entity_type = 'game_participant' "
                    "AND entity_id = ? ORDER BY id DESC LIMIT 1", (f"{game.game_id}:{participant.customer_id}",),
                ).fetchone()
                last_claim = max(participant.joined_at, datetime.fromisoformat(recent["occurred_at"])) if recent else participant.joined_at
                if occurred_at < last_claim:
                    result["outcome"] = "stale_event"
                else:
                    game, transitions = self._record_candidate_reply_in_transaction(game_id=game.game_id,
                        customer_id=participant.customer_id, display_name=participant.display_name,
                        status="declined", seat_count=1, trace_id=trace_id, verified_group_departure=True)
                    transitions.extend(self._clear_participation_deadlines_in_transaction(
                        game.game_id, participant.customer_id, trace_id, at, "seat_released_after_group_departure"))
                    _, recruitment = self._sync_game_recruitment_task_in_transaction(game, trace_id=trace_id)
                    if recruitment:
                        self._append_transition(recruitment)
                        transitions.append(recruitment)
                    self._save_game(game)
                    self._ensure_game_board_arrangement_in_transaction(game.game_id, trace_id=trace_id, at=at, urgent=True)
                    task = plan_table_departure_follow_up(self, room_id=room_id, game_id=game.game_id,
                        customer_id=participant.customer_id, external_user_id=external_user_id,
                        channel=channel, event_id=event_id, at=at, trace_id=trace_id)
                    if task is not None:
                        self._save_scheduled_agent_task(task)
                        queued = StateTransition("scheduled_agent_task", task.task_id, None, task.status.value,
                                                 "follow_up_after_table_group_departure", trace_id)
                        self._append_transition(queued)
                        transitions.append(queued)
                    result.update(outcome="seat_released", game_id=game.game_id, customer_id=participant.customer_id,
                        follow_up="scheduled" if task is not None and task.status == ScheduledTaskStatus.PENDING else "owner_needed",
                        state_transitions=[transition.to_dict() for transition in transitions])
            self._remember_result_in_transaction(key, ToolResult("table_group_departure", True, True, result=result))
            return result

    def get_board_eligible_games(self, room_id: str):
        """读取看板eligiblegames；返回值只反映当前存储或运行快照。"""
        game_ids = {item.game_id for item in self.game_conversation_links(room_id=room_id)}
        games = [
            game
            for game_id, game in self.games.items()
            if game_id in game_ids
            and game.status in {GameStatus.FORMING, GameStatus.INVITING}
            and 0 < game.remaining_seats() < game.seats_total
        ]
        return sorted(games, key=game_schedule_sort_key)

    def ensure_game_board_arrangement(self, game_id, *, trace_id, at=None, urgent=False, refresh=True):
        """用同一写事务补齐群归属和持久刷新责任，异常时一起回滚。"""
        with self._write_transaction():
            return self._ensure_game_board_arrangement_in_transaction(
                game_id, trace_id=trace_id, at=at, urgent=urgent, refresh=refresh,
            )

    def _ensure_game_board_arrangement_in_transaction(self, game_id, *, trace_id, at=None, urgent=False, refresh=True):
        """由建局原事务或显式补偿调用；范围依据后端群策略，不读取模型指定群。"""
        from ...group_chat.models import GameConversationLink
        from ...group_chat.table_departure import current_table_group_links

        stamp = at or now()
        game = self.require_game(game_id)
        links = self.game_conversation_links(game_id=game_id)
        primary = game.primary_participant()
        primary_customer_id = primary.customer_id if primary else ""
        switch = self.get_recent_active_channel_switch(primary_customer_id, at=stamp) if primary_customer_id else None
        dedicated_elsewhere = {link.room_id for link in current_table_group_links(self, stamp) if link.game_id != game_id}
        policies = board_room_candidates(game, (p for p in self._board_room_policies()
                                                if p.room_id not in dedicated_elsewhere), links, switch)
        for policy in policies:
            newly_linked = not any(item.room_id == policy.room_id for item in links)
            if newly_linked:
                native = game.conversation_id.startswith(("group:", "wechaty:room:"))
                link_type = "origin" if native else (
                    "private_switch_created" if switch is not None and switch.room_id == policy.room_id
                    and switch.private_conversation_id == game.conversation_id else "private_board_created"
                )
                self._link_game_conversation_in_transaction(GameConversationLink(
                    link_id=new_id("game_conversation_link"), game_id=game_id,
                    conversation_id=game.conversation_id, room_id=policy.room_id,
                    customer_id=primary_customer_id, link_type=link_type,
                ))
            snapshot = self.get_latest_board_snapshot(policy.room_id)
            already_published = snapshot is not None and any(item.game_id == game_id for item in snapshot.items)
            active = any(item.task_type == "publish_group_board" and item.aggregate_id == policy.room_id
                         and item.status in {ScheduledTaskStatus.PENDING, ScheduledTaskStatus.PROCESSING}
                         for item in self.scheduled_tasks.values())
            # 新关联与后继刷新须同事务提交；已有processing可能正在发送关联之前的旧板。
            # 只读补缺也要把此新增归属视为dirty，现有pending仍由统一调度合并。
            if refresh or newly_linked or not already_published and not active:
                from ...group_chat.models import resolve_board_publish_due_at

                due_at = resolve_board_publish_due_at(
                    policy,
                    snapshot,
                    at=stamp,
                    urgent=urgent,
                    already_published=already_published and not newly_linked,
                )
                if due_at is not None:
                    self._ensure_group_board_publish_task_in_transaction(
                        room_id=policy.room_id,
                        due_at=due_at,
                        trace_id=trace_id,
                        urgent=urgent and policy.board_min_publish_interval_seconds <= 0,
                    )
        return self.game_board_arrangement(game_id)

    def _board_room_policies(self):
        """读取本店已持久化群策略，供事务内选群与最小状态投影使用。"""
        rows = self._connection.execute("SELECT payload FROM runtime_group_room_policies ORDER BY room_id").fetchall()
        return [self._group_room_policy_from_payload(_loads(row["payload"])) for row in rows]

    def game_board_arrangement(self, game_id):
        """读取安排与真实快照的安全标量，不暴露群标识或成员。"""
        from ...group_chat.table_departure import TABLE_GROUP_LINK

        with self._lock:
            self.require_game(game_id)
            links = [link for link in self.game_conversation_links(game_id=game_id) if link.link_type != TABLE_GROUP_LINK]
            return board_arrangement_projection(
                game_id, self._board_room_policies(), links, self.scheduled_tasks.values(),
                [self.get_latest_board_snapshot(room_id) for room_id in {item.room_id for item in links}],
            )

    def save_board_snapshot(self, snapshot):
        """保存看板快照，确保后续读取能够得到一致快照。"""
        with self._write_transaction():
            self._connection.execute(
                """
                INSERT INTO runtime_group_board_snapshots(
                    snapshot_id, room_id, conversation_id, external_message_id,
                    rendered_text, payload, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    snapshot.snapshot_id,
                    snapshot.room_id,
                    snapshot.conversation_id,
                    snapshot.external_message_id,
                    snapshot.rendered_text,
                    _dumps(snapshot.to_dict()),
                    snapshot.created_at.isoformat(),
                ),
            )
            self._connection.executemany(
                """
                INSERT INTO runtime_group_board_items(snapshot_id, item_no, game_id, rendered_text)
                VALUES (?, ?, ?, ?)
                """,
                [
                    (snapshot.snapshot_id, item.item_no, item.game_id, item.rendered_text)
                    for item in snapshot.items
                ],
            )
            return snapshot

    def get_board_snapshot(self, snapshot_id: str):
        """读取看板快照；返回值只反映当前存储或运行快照。"""
        with self._lock:
            row = self._connection.execute(
                "SELECT payload FROM runtime_group_board_snapshots WHERE snapshot_id = ?",
                (snapshot_id,),
            ).fetchone()
            return self._board_snapshot_from_payload(_loads(row["payload"])) if row else None

    def get_latest_board_snapshot(self, room_id: str):
        """读取latest看板快照；返回值只反映当前存储或运行快照。"""
        with self._lock:
            row = self._connection.execute(
                """
                SELECT payload FROM runtime_group_board_snapshots
                WHERE room_id = ? ORDER BY rowid DESC LIMIT 1
                """,
                (room_id,),
            ).fetchone()
            return self._board_snapshot_from_payload(_loads(row["payload"])) if row else None

    def get_board_snapshot_by_message_id(self, room_id: str, external_message_id: str):
        """读取看板快照by消息id；返回值只反映当前存储或运行快照。"""
        with self._lock:
            row = self._connection.execute(
                """
                SELECT payload FROM runtime_group_board_snapshots
                WHERE room_id = ? AND external_message_id = ? LIMIT 1
                """,
                (room_id, external_message_id),
            ).fetchone()
            return self._board_snapshot_from_payload(_loads(row["payload"])) if row else None

    def get_game_claim_by_source(self, source_conversation_id: str, source_message_id: str):
        """读取牌局claimbysource；返回值只反映当前存储或运行快照。"""
        with self._lock:
            row = self._connection.execute(
                """
                SELECT payload FROM runtime_group_game_claims
                WHERE source_conversation_id = ? AND source_message_id = ?
                """,
                (source_conversation_id, source_message_id),
            ).fetchone()
            return self._game_claim_from_payload(_loads(row["payload"])) if row else None

    def atomic_claim_seat(
        self,
        *,
        room_id: str,
        game_id: str,
        customer_id: str,
        display_name: str,
        source_conversation_id: str,
        source_message_id: str,
        trace_id: str,
    ):
        from ...group_chat.models import GameClaim

        with self._write_transaction():
            row = self._connection.execute(
                """
                SELECT payload FROM runtime_group_game_claims
                WHERE source_conversation_id = ? AND source_message_id = ?
                """,
                (source_conversation_id, source_message_id),
            ).fetchone()
            if row is not None:
                claim = self._game_claim_from_payload(_loads(row["payload"]))
                return claim, self.require_game(claim.game_id), [], True
            game, transitions = self._record_candidate_reply_in_transaction(
                game_id=game_id,
                customer_id=customer_id,
                display_name=display_name,
                status="confirmed",
                seat_count=1,
                trace_id=trace_id,
            )
            claim = GameClaim(
                claim_id=new_id("claim"),
                room_id=room_id,
                game_id=game_id,
                customer_id=customer_id,
                source_conversation_id=source_conversation_id,
                source_message_id=source_message_id,
            )
            self._connection.execute(
                """
                INSERT INTO runtime_group_game_claims(
                    claim_id, room_id, game_id, customer_id, source_conversation_id,
                    source_message_id, status, payload, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    claim.claim_id,
                    room_id,
                    game_id,
                    customer_id,
                    source_conversation_id,
                    source_message_id,
                    claim.status,
                    _dumps(claim.to_dict()),
                    claim.created_at.isoformat(),
                ),
            )
            return claim, game, transitions, False

    def record_channel_switch(self, switch):
        """记录通道通道切换，形成后续决策和审计所需的持久证据。"""
        with self._write_transaction():
            self._connection.execute(
                """
                INSERT INTO runtime_channel_switches(
                    switch_id, room_id, customer_id, private_conversation_id,
                    status, expires_at, payload, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    switch.switch_id,
                    switch.room_id,
                    switch.customer_id,
                    switch.private_conversation_id,
                    switch.status,
                    switch.expires_at.isoformat(),
                    _dumps(switch.to_dict()),
                    switch.created_at.isoformat(),
                ),
            )
            return switch

    def get_recent_active_channel_switch(
        self,
        customer_id: str,
        *,
        room_id: str | None = None,
        at: datetime | None = None,
    ):
        """读取recentactive通道通道切换；返回值只反映当前存储或运行快照。"""
        stamp = at or now()
        clauses = ["customer_id = ?", "status = 'active'", "expires_at >= ?"]
        values: list[str] = [customer_id, stamp.isoformat()]
        if room_id:
            clauses.append("room_id = ?")
            values.append(room_id)
        with self._lock:
            row = self._connection.execute(
                f"""
                SELECT payload FROM runtime_channel_switches
                WHERE {' AND '.join(clauses)}
                ORDER BY created_at DESC LIMIT 1
                """,
                tuple(values),
            ).fetchone()
            return self._channel_switch_from_payload(_loads(row["payload"])) if row else None

    def ensure_group_board_publish_task(self, *, room_id, due_at, trace_id, urgent=False):
        """合并同群待发任务；处理中的快照只允许一个持久后继，不覆盖旧代身份。"""
        with self._write_transaction():
            return self._ensure_group_board_publish_task_in_transaction(
                room_id=room_id, due_at=due_at, trace_id=trace_id, urgent=urgent,
            )

    def reschedule_pending_board_tasks_after_publish(
        self,
        *,
        room_id: str,
        min_due_at: datetime,
        trace_id: str,
        ignore_due_at_or_before: datetime | None = None,
    ) -> int:
        """新看板快照落库后在写事务内推后该房早于新节流窗口的旧待发任务，不动正在同期消费的合并任务。"""
        updated = 0
        with self._write_transaction():
            stamp = now()
            for task in self.scheduled_tasks.values():
                if (
                    task.task_type == "publish_group_board"
                    and task.aggregate_type == "group_room"
                    and task.aggregate_id == room_id
                    and task.status == ScheduledTaskStatus.PENDING
                    and task.due_at < min_due_at
                    and (ignore_due_at_or_before is None or task.due_at > ignore_due_at_or_before)
                ):
                    task.due_at = min_due_at
                    task.updated_at = stamp
                    self._save_scheduled_agent_task(task)
                    updated += 1
        return updated

    def _ensure_group_board_publish_task_in_transaction(self, *, room_id, due_at, trace_id, urgent=False):
        """复用建局事务；新发布代次拥有独立任务和稳定publication_id供传输重试去重。"""
        base_task_id = f"group_board_publish:{room_id}"
        room_tasks = [item for item in self.scheduled_tasks.values()
                      if item.task_type == "publish_group_board" and item.aggregate_type == "group_room"
                      and item.aggregate_id == room_id]
        pending = next((item for item in sorted(room_tasks, key=lambda task: (task.created_at, task.task_id))
                        if item.status == ScheduledTaskStatus.PENDING), None)
        if pending is not None:
            if due_at < pending.due_at:
                pending.due_at = due_at
                pending.updated_at = now()
                self._save_scheduled_agent_task(pending)
            return pending, None
        # 已完成、失败和处理中的旧代不复活，旧worker无法结束或延期新的发布责任。
        task_id = new_id(base_task_id) if room_tasks else base_task_id
        task = ScheduledAgentTask(
            task_id=task_id, task_type="publish_group_board", aggregate_type="group_room",
            aggregate_id=room_id, conversation_id=f"wechaty:room:{room_id}", subject_id="system",
            subject_name="system", due_at=due_at, idempotency_key=task_id,
            payload={"event_type": "publish_group_board", "room_id": room_id,
                     "publication_id": new_id("board_publication")},
        )
        self._save_scheduled_agent_task(task)
        transition = StateTransition("scheduled_agent_task", task.task_id, None,
                                     task.status.value, "group_board_publish_scheduled", trace_id)
        self._append_transition(transition)
        return task, transition

    @staticmethod
    def _channel_identity_from_payload(payload):
        from ...group_chat.models import ChannelIdentity
        from .serialization import datetime_from_payload

        return ChannelIdentity(
            channel=str(payload.get("channel") or "wechaty"),
            external_user_id=str(payload.get("external_user_id") or ""),
            customer_id=str(payload.get("customer_id") or ""),
            public_name=str(payload.get("public_name") or ""),
            private_conversation_id=str(payload.get("private_conversation_id") or ""),
            can_private_message=bool(payload.get("can_private_message")),
            is_friend=bool(payload.get("is_friend")),
            created_at=datetime_from_payload(payload.get("created_at")),
            updated_at=datetime_from_payload(payload.get("updated_at")),
        )

    @staticmethod
    def _group_room_policy_from_payload(payload):
        """从已保存的房间策略还原授权及可选的自招默认玩法。"""
        from ...group_chat.models import GroupRoomPolicy
        from .serialization import datetime_from_payload

        return GroupRoomPolicy(
            room_id=str(payload.get("room_id") or ""),
            channel=str(payload.get("channel") or "wechaty"),
            managed=bool(payload.get("managed", True)),
            allow_member_dm_reference=payload["allow_member_dm_reference"] is True,
            board_enabled=bool(payload.get("board_enabled", True)),
            outbound_enabled=bool(payload.get("outbound_enabled", True)),
            merge_window_seconds=int(payload.get("merge_window_seconds") or 30),
            updated_at=datetime_from_payload(payload.get("updated_at")),
            self_recruitment_default_game_type=payload.get("self_recruitment_default_game_type"),
            board_min_publish_interval_seconds=int(payload.get("board_min_publish_interval_seconds") or 0),
            board_max_publish_interval_seconds=int(payload.get("board_max_publish_interval_seconds") or 0),
            board_skip_published_game_updates=bool(payload.get("board_skip_published_game_updates", False)),
        )

    @staticmethod
    def _game_conversation_link_from_payload(payload):
        from ...group_chat.models import GameConversationLink
        from .serialization import datetime_from_payload

        return GameConversationLink(
            link_id=str(payload.get("link_id") or ""),
            game_id=str(payload.get("game_id") or ""),
            conversation_id=str(payload.get("conversation_id") or ""),
            room_id=str(payload.get("room_id") or ""),
            customer_id=str(payload.get("customer_id") or "") or None,
            link_type=str(payload.get("link_type") or "origin"),
            created_at=datetime_from_payload(payload.get("created_at")),
        )

    @staticmethod
    def _board_snapshot_from_payload(payload):
        from ...group_chat.models import BoardSnapshot, BoardSnapshotItem
        from .serialization import datetime_from_payload

        return BoardSnapshot(
            snapshot_id=str(payload.get("snapshot_id") or ""),
            room_id=str(payload.get("room_id") or ""),
            conversation_id=str(payload.get("conversation_id") or ""),
            external_message_id=str(payload.get("external_message_id") or ""),
            rendered_text=str(payload.get("rendered_text") or ""),
            items=[
                BoardSnapshotItem(
                    item_no=int(item.get("item_no") or 0),
                    game_id=str(item.get("game_id") or ""),
                    rendered_text=str(item.get("rendered_text") or ""),
                )
                for item in payload.get("items") or []
                if isinstance(item, dict)
            ],
            created_at=datetime_from_payload(payload.get("created_at")),
        )

    @staticmethod
    def _group_board_state_from_payload(payload):
        from ...group_chat.models import BoardItem, BoardState
        from .serialization import datetime_from_payload

        return BoardState(
            room_id=str(payload.get("room_id") or ""),
            items=[
                BoardItem(
                    id=str(item.get("id") or ""),
                    display_no=int(item.get("display_no") or 0),
                    game_type=str(item.get("game_type") or ""),
                    participant_code=str(item["participant_code"]),
                    time=str(item.get("time") or "") or None,
                    smoking=str(item.get("smoking") or "") or None,
                    stakes=str(item.get("stakes") or ""),
                    special_rules=str(item.get("special_rules") or "") or None,
                    ruleset=str(item.get("ruleset") or "") or None,
                    end_time=str(item.get("end_time") or "") or None,
                    duration_hours=(
                        float(item["duration_hours"])
                        if item.get("duration_hours") is not None
                        else None
                    ),
                    rule_code=str(item.get("rule_code") or "") or None,
                    temporary_constraints=[str(value) for value in item.get("temporary_constraints") or []],
                    source_message_id=str(item.get("source_message_id") or "") or None,
                    status=str(item.get("status") or "waiting"),
                    slots_total=int(item.get("slots_total") or 4),
                    slots_filled=int(item.get("slots_filled") or 0),
                    participants=[str(value) for value in item.get("participants") or []],
                )
                for item in payload.get("items") or []
                if isinstance(item, dict)
            ],
            source_message_id=str(payload.get("source_message_id") or ""),
            last_published_at=datetime_from_payload(payload.get("last_published_at")),
        )

    @staticmethod
    def _game_claim_from_payload(payload):
        from ...group_chat.models import GameClaim
        from .serialization import datetime_from_payload

        return GameClaim(
            claim_id=str(payload.get("claim_id") or ""),
            room_id=str(payload.get("room_id") or ""),
            game_id=str(payload.get("game_id") or ""),
            customer_id=str(payload.get("customer_id") or ""),
            source_conversation_id=str(payload.get("source_conversation_id") or ""),
            source_message_id=str(payload.get("source_message_id") or ""),
            status=str(payload.get("status") or "claimed"),
            created_at=datetime_from_payload(payload.get("created_at")),
        )

    @staticmethod
    def _channel_switch_from_payload(payload):
        from ...group_chat.models import ChannelSwitch
        from .serialization import datetime_from_payload

        return ChannelSwitch(
            switch_id=str(payload.get("switch_id") or ""),
            room_id=str(payload.get("room_id") or ""),
            customer_id=str(payload.get("customer_id") or ""),
            source_conversation_id=str(payload.get("source_conversation_id") or ""),
            source_message_id=str(payload.get("source_message_id") or ""),
            private_conversation_id=str(payload.get("private_conversation_id") or ""),
            trigger_summary=str(payload.get("trigger_summary") or ""),
            status=str(payload.get("status") or "active"),
            created_at=datetime_from_payload(payload.get("created_at")),
            expires_at=datetime_from_payload(payload.get("expires_at")),
        )


__all__ = ["SQLiteGroupChatStoreMixin"]
