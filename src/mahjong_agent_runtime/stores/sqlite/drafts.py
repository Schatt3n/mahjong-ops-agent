"""实现 SQLite 存储层的drafts数据访问与事务操作。

"""

from __future__ import annotations

from typing import Any
from ...domains.invitation_policy import (
    claim_manual_invite, declined_current_invite_customer_ids, finalize_manual_invite, has_manual_invite_claim,
    invite_creation_metadata, invite_duration_terms,
    validate_claimed_seat_reply,
)
from ...domains.recruitment_options import validate_reported_withdrawal
from ...models import (
    Game,
    GameParticipant,
    GameStatus,
    InviteDraft,
    InviteStatus,
    MessageReference,
    OPEN_INVITE_STATUSES,
    OutboundMessageDraft,
    RecruitmentStatus,
    StateTransition,
    new_id,
    now,
)
from ...domains import (
    CONFIRMED_CANDIDATE_STATUSES,
    UNCONFIRMED_CANDIDATE_STATUSES,
    apply_game_recruitment_policy,
    invite_status_from_candidate_status,
    normalize_game_parties,
    ready_commitment_conflicts,
    refresh_requirement_seat_snapshot,
    resolve_full_game_commitments,
)
from ...domains.game_participants import (
    TABLE_GROUP_DEPARTURE_SOURCE, confirmed_candidate_seat_members, participation_table_terms, validate_booked_withdrawal,
    validate_current_participation_terms, validate_game_accepts_confirmation,
    validate_group_departure_reply, validate_late_participation,
)
from ...domains.full_table_notice import full_table_notice_tasks
from ...domains.room_assignment import validate_room_capacity_for_full_game

class SQLiteDraftsStoreMixin:
    """从兼容存储中提取的后端特定操作。"""

    __slots__ = ()

    def create_invite_drafts(
        self,
        *,
        game_id: str,
        invitations: list[dict[str, Any]],
        trace_id: str,
    ) -> tuple[list[InviteDraft], list[StateTransition]]:
        """创建邀约drafts，并返回持久化后的权威结果。"""
        self._expire_stale_games(trace_id=trace_id)
        # 在同一写事务内检查开放邀约、已拒绝的同条件邀约和原桌退群，再插入草稿。
        # 否则候选查询和草稿写入之间可能刚落库一条拒绝。
        with self._write_transaction():
            from ...models import new_id, now

            game = self.require_game(game_id)
            if game.status not in {GameStatus.FORMING, GameStatus.INVITING}:
                raise ValueError(f"game does not accept invitations in status={game.status.value}: {game_id}")
            apply_game_recruitment_policy(game)
            if game.recruitment_status == RecruitmentStatus.SCHEDULED:
                opens_at = game.recruitment_opens_at.isoformat() if game.recruitment_opens_at else "unknown"
                raise ValueError(
                    "private candidate outreach is not open yet: "
                    f"recruitment_opens_at={opens_at}; keep the future game listed and wait for the scheduled task"
                )
            requested_customer_ids = [
                str(item.get("customer_id") or "").strip()
                for item in invitations
                if isinstance(item, dict)
            ]
            if any(not customer_id for customer_id in requested_customer_ids):
                raise ValueError("every invitation requires customer_id")
            if len(requested_customer_ids) != len(set(requested_customer_ids)):
                raise ValueError("duplicate customer_id in invitation request")
            game_drafts = self.invite_drafts_for_game(game_id)
            open_customer_ids = {draft.customer_id for draft in game_drafts if draft.status in OPEN_INVITE_STATUSES}
            duplicated = sorted(open_customer_ids.intersection(requested_customer_ids))
            if duplicated:
                raise ValueError(f"customer already has an open invitation for this game: {','.join(duplicated)}")
            if declined_current_invite_customer_ids(self, game, game_drafts).intersection(requested_customer_ids):
                raise ValueError(
                    "candidate already declined this game's current invitation terms or opted out of this table; "
                    "search remaining candidates"
                )
            transitions: list[StateTransition] = []
            if game.status == GameStatus.FORMING:
                old = game.status.value
                game.status = GameStatus.INVITING
                game.updated_at = now()
                transitions.append(StateTransition("game", game.game_id, old, game.status.value, "create_invite_drafts", trace_id))
            if game.recruitment_status != RecruitmentStatus.ACTIVE:
                old_recruitment = game.recruitment_status.value
                game.recruitment_status = RecruitmentStatus.ACTIVE
                game.updated_at = now()
                transitions.append(
                    StateTransition(
                        "game_recruitment",
                        game.game_id,
                        old_recruitment,
                        game.recruitment_status.value,
                        "create_invite_drafts",
                        trace_id,
                    )
                )
            self._save_game(game)
            drafts: list[InviteDraft] = []
            for raw in invitations:
                if not isinstance(raw, dict):
                    continue
                draft = InviteDraft(
                    draft_id=new_id("draft"),
                    game_id=game_id,
                    customer_id=str(raw.get("customer_id") or ""),
                    display_name=str(raw.get("display_name") or raw.get("customer_id") or ""),
                    message_text=str(raw.get("message_text") or ""),
                    metadata=invite_creation_metadata(raw.get("metadata")),
                )
                drafts.append(draft)
                self._save_message_reference(
                    MessageReference(
                        message_id=draft.draft_id,
                        conversation_id=game.conversation_id,
                        business_ref_type="invite_draft",
                        business_ref_id=draft.draft_id,
                        text=draft.message_text,
                        channel=str(draft.metadata.get("channel") or "internal"),
                        recipient_id=draft.customer_id,
                        recipient_name=draft.display_name,
                        # 精确引用已送达邀约时还要查这份原桌况，改期后不能沿用原同意。
                        metadata={"source": "create_invite_drafts", "game_id": game_id,
                                  "original_participation_terms": participation_table_terms(game),
                                  "original_invite_duration_terms": invite_duration_terms(game)},
                    )
                )
                transitions.append(StateTransition("invite_draft", draft.draft_id, None, draft.status.value, "create_invite_drafts", trace_id))
                self._save_invite(draft)
            for transition in transitions:
                self._append_transition(transition)
            return drafts, transitions

    def create_outbound_message_drafts(
        self,
        *,
        conversation_id: str,
        drafts: list[dict[str, Any]],
        trace_id: str,
    ) -> tuple[list[OutboundMessageDraft], list[StateTransition]]:
        """创建外发消息drafts，并返回持久化后的权威结果。"""
        with self._lock, self._connection:
            from ...models import new_id

            created: list[OutboundMessageDraft] = []
            transitions: list[StateTransition] = []
            for raw in drafts:
                if not isinstance(raw, dict):
                    continue
                draft = OutboundMessageDraft(
                    draft_id=new_id("outbound"),
                    conversation_id=conversation_id,
                    recipient_id=str(raw.get("recipient_id") or ""),
                    recipient_name=str(raw.get("recipient_name") or raw.get("recipient_id") or ""),
                    channel=str(raw.get("channel") or ""),
                    message_text=str(raw.get("message_text") or ""),
                    purpose=str(raw.get("purpose") or ""),
                    metadata=dict(raw.get("metadata") or {}) if isinstance(raw.get("metadata"), dict) else {},
                )
                created.append(draft)
                self._save_message_reference(
                    MessageReference(
                        message_id=draft.draft_id,
                        conversation_id=draft.conversation_id,
                        business_ref_type="outbound_message_draft",
                        business_ref_id=draft.draft_id,
                        text=draft.message_text,
                        channel=draft.channel,
                        recipient_id=draft.recipient_id,
                        recipient_name=draft.recipient_name,
                        metadata={"source": "create_outbound_message_drafts", "purpose": draft.purpose},
                    )
                )
                transitions.append(
                    StateTransition(
                        "outbound_message_draft",
                        draft.draft_id,
                        None,
                        draft.status.value,
                        "create_outbound_message_drafts",
                        trace_id,
                    )
                )
                self._save_outbound_message_draft(draft)
            for transition in transitions:
                self._append_transition(transition)
            return created, transitions

    def claim_manual_invite_delivery(self, draft_id: str, *, trace_id: str) -> tuple[InviteDraft, StateTransition]:
        """在写锁内重读组局、席位和草稿，只给一个并发操作者发放发送权。"""
        with self._write_transaction():
            draft = self.invite_drafts.get(draft_id)
            if draft is None:
                raise ValueError(f"invite draft not found: {draft_id}")
            game = self.games.get(draft.game_id)
            source = self.resolve_message_reference(conversation_id=game.conversation_id, message_id=draft_id) if game else None
            updated, transition = claim_manual_invite(draft, game, source, trace_id=trace_id, at=now())
            self._save_invite(updated)
            self._append_transition(transition)
            return updated, transition

    def finalize_manual_invite_delivery(
        self, draft_id: str, *, trace_id: str, platform_message_id: str | None,
    ) -> tuple[InviteDraft, StateTransition]:
        """只接受当前认领人的回执，由 Store 保留实际交付与并发业务状态。"""
        with self._write_transaction():
            draft = self.invite_drafts.get(draft_id)
            if draft is None:
                raise ValueError(f"invite draft not found: {draft_id}")
            updated, transition = finalize_manual_invite(draft, trace_id=trace_id, at=now(),
                                                        platform_message_id=platform_message_id)
            self._save_invite(updated)
            self._append_transition(transition)
            return updated, transition

    def update_invite_delivery_status(
        self,
        *,
        draft_id: str,
        status: InviteStatus | str,
        trace_id: str,
        reason: str,
    ) -> tuple[InviteDraft, StateTransition]:
        """更新邀约delivery状态，同时维护相关状态不变量。

"""

        with self._write_transaction():
            draft = self.invite_drafts.get(draft_id)
            if draft is None:
                raise ValueError(f"invite draft not found: {draft_id}")
            if has_manual_invite_claim(draft):
                raise ValueError("invite_delivery_requires_reconciliation")
            target = status if isinstance(status, InviteStatus) else InviteStatus(str(status))
            allowed = {
                InviteStatus.PENDING_APPROVAL: {InviteStatus.SENT, InviteStatus.SUPERSEDED},
                InviteStatus.SENT: {InviteStatus.SENT},
            }
            if target not in allowed.get(draft.status, set()):
                raise ValueError(f"invalid invite delivery transition: {draft.status.value}->{target.value}")
            old = draft.status.value
            draft.status = target
            draft.updated_at = now()
            transition = StateTransition("invite_draft", draft_id, old, target.value, reason, trace_id)
            self._save_invite(draft)
            self._append_transition(transition)
            return draft, transition

    def record_candidate_reply(
        self,
        *,
        game_id: str,
        customer_id: str,
        display_name: str,
        status: str,
        seat_count: int = 1,
        trace_id: str,
        reported_by: tuple[str, str] | None = None,
        protect_claimed_seat: bool = False,
        schedule_full_table_notice: bool = False,
        full_table_notice_for_joiner: bool = True,
        expected_participation_terms: dict[str, Any] | None = None,
        booked_withdrawal_authorization: dict[str, Any] | None = None,
        verified_group_departure: bool = False,
    ) -> tuple[Game, list[StateTransition]]:
        """原子记录回复，按调用者选定的策略重核占席与退席授权。"""
        with self._write_transaction():
            return self._record_candidate_reply_in_transaction(
                game_id=game_id,
                customer_id=customer_id,
                display_name=display_name,
                status=status,
                seat_count=seat_count,
                trace_id=trace_id,
                reported_by=reported_by,
                protect_claimed_seat=protect_claimed_seat,
                schedule_full_table_notice=schedule_full_table_notice,
                full_table_notice_for_joiner=full_table_notice_for_joiner,
                expected_participation_terms=expected_participation_terms,
                booked_withdrawal_authorization=booked_withdrawal_authorization,
                verified_group_departure=verified_group_departure,
            )

    def _record_candidate_reply_in_transaction(
        self,
        *,
        game_id: str,
        customer_id: str,
        display_name: str,
        status: str,
        seat_count: int,
        trace_id: str,
        reported_by: tuple[str, str] | None = None,
        protect_claimed_seat: bool = False,
        schedule_full_table_notice: bool = False,
        full_table_notice_for_joiner: bool = True,
        expected_participation_terms: dict[str, Any] | None = None,
        booked_withdrawal_authorization: dict[str, Any] | None = None,
        verified_group_departure: bool = False,
    ) -> tuple[Game, list[StateTransition]]:
        """在写事务内核对当前桌况和席位，避免并发改期时误占或误退。"""

        game = self.require_game(game_id)
        if game.actual_started_at is not None:
            raise ValueError("actual game attendance is managed by trusted shop events")
        if reported_by is not None:
            validate_reported_withdrawal(game, customer_id=customer_id, reported_by=reported_by, status=status)

        transitions: list[StateTransition] = []
        normalized_status = status.strip()
        normalized_seat_count = max(1, min(4, int(seat_count or 1)))
        existing_participant = next((item for item in game.participants if item.customer_id == customer_id), None)
        if verified_group_departure:
            validate_group_departure_reply(existing_participant, normalized_status, normalized_seat_count,
                                           reported_by=reported_by)
        if protect_claimed_seat:
            validate_claimed_seat_reply(existing_participant, normalized_status)
        validate_booked_withdrawal(self, game, existing_participant, normalized_status, booked_withdrawal_authorization)
        if normalized_status in CONFIRMED_CANDIDATE_STATUSES:
            validate_game_accepts_confirmation(game)
            validate_late_participation(self, game, customer_id=customer_id, seat_count=normalized_seat_count)
            validate_current_participation_terms(game, expected_participation_terms)
            conflicts = ready_commitment_conflicts(game, {customer_id}, list(self.games.values()))
            if conflicts:
                raise ValueError(
                    "customer already committed to overlapping ready game: "
                    + ",".join(item.game_id for item in conflicts)
                )
            claimed_by_others = sum(
                max(1, int(item.seat_count))
                for item in game.participants
                if item.customer_id != customer_id and item.status in {"joined", "confirmed"}
            )
            available_seats = max(0, game.seats_total - claimed_by_others)
            if normalized_seat_count > available_seats:
                raise ValueError(
                    f"seat capacity exceeded for game {game_id}: requested={normalized_seat_count}, "
                    f"available={available_seats}"
                )
            known_members, anonymous_seats = confirmed_candidate_seat_members(
                customer_id=customer_id, seat_count=normalized_seat_count, existing_participant=existing_participant,
            )
            will_fill_table = (
                claimed_by_others + normalized_seat_count == game.seats_total
                and game.status in {GameStatus.FORMING, GameStatus.INVITING}
            )
        else:
            will_fill_table = False
        # 满员前在写事务内核算物理包间容量（含显式占房与重叠 READY 局）；满房直接中止并回滚事务。
        if will_fill_table:
            validate_room_capacity_for_full_game(
                game,
                at=now(),
                room_ids=self.room_ids,
                reservations=self.room_reservations.values(),
                games=self.games.values(),
                room_specs=self.room_specs,
            )
        for draft in self.invite_drafts.values():
            if draft.game_id == game_id and draft.customer_id == customer_id:
                old = draft.status.value
                draft.status = invite_status_from_candidate_status(normalized_status)
                draft.updated_at = now()
                transitions.append(
                    StateTransition(
                        "invite_draft",
                        draft.draft_id,
                        old,
                        draft.status.value,
                        "record_candidate_reply",
                        trace_id,
                    )
                )
                self._save_invite(draft)
        if normalized_status in CONFIRMED_CANDIDATE_STATUSES:
            if existing_participant is None:
                game.participants.append(
                    GameParticipant(
                        customer_id=customer_id,
                        display_name=display_name or customer_id,
                        status="confirmed",
                        source="candidate_reply",
                        registered_by_customer_id=customer_id,
                        seat_count=normalized_seat_count,
                        known_member_ids=known_members,
                        anonymous_seat_count=anonymous_seats,
                    )
                )
                transitions.append(
                    StateTransition(
                        "game_participant",
                        f"{game.game_id}:{customer_id}",
                        None,
                        "confirmed",
                        "record_candidate_reply",
                        trace_id,
                    )
                )
            else:
                old_status = existing_participant.status
                old_seat_count = max(1, int(existing_participant.seat_count))
                existing_participant.status = "confirmed"
                if existing_participant.source == TABLE_GROUP_DEPARTURE_SOURCE:
                    existing_participant.source = "candidate_reply"
                existing_participant.seat_count = normalized_seat_count
                existing_participant.known_member_ids = known_members
                existing_participant.anonymous_seat_count = anonymous_seats
                if old_status != existing_participant.status or old_seat_count != normalized_seat_count:
                    transitions.append(
                        StateTransition(
                            "game_participant",
                            f"{game.game_id}:{customer_id}",
                            f"{old_status}:seats={old_seat_count}",
                            f"{existing_participant.status}:seats={normalized_seat_count}",
                            "record_candidate_reply",
                            trace_id,
                        )
                    )
        elif normalized_status in UNCONFIRMED_CANDIDATE_STATUSES and existing_participant is not None:
            old_status = existing_participant.status
            old_seat_count = max(1, int(existing_participant.seat_count))
            existing_participant.status = normalized_status
            existing_participant.seat_count = normalized_seat_count
            if verified_group_departure:
                existing_participant.source = TABLE_GROUP_DEPARTURE_SOURCE
            if old_status != existing_participant.status or old_seat_count != normalized_seat_count:
                transitions.append(
                    StateTransition(
                        "game_participant",
                        f"{game.game_id}:{customer_id}",
                        f"{old_status}:seats={old_seat_count}",
                        f"{existing_participant.status}:seats={normalized_seat_count}",
                        TABLE_GROUP_DEPARTURE_SOURCE if verified_group_departure else "record_candidate_reply",
                        trace_id,
                    )
                )
        # 独立答复使成员接管本人席位，转述退出则保留原报名联系人及独立审计原因。
        if reported_by is None and existing_participant is not None:
            existing_participant.registered_by_customer_id = customer_id
        if reported_by is not None:
            for transition in transitions:
                transition.reason = "organizer_reported_withdrawal:" + reported_by[0]
        game.parties = normalize_game_parties(game.participants)
        game.requirement = refresh_requirement_seat_snapshot(game.requirement, game.parties, game.remaining_seats())
        if game.remaining_seats() == 0 and game.status in {GameStatus.FORMING, GameStatus.INVITING}:
            resolution = resolve_full_game_commitments(
                game,
                games=list(self.games.values()),
                invite_drafts=list(self.invite_drafts.values()),
                trace_id=trace_id,
            )
            transitions.extend(resolution.transitions)
            for changed_game in resolution.changed_games:
                self._save_game(changed_game)
            for changed_invite in resolution.changed_invites:
                self._save_invite(changed_invite)
            if schedule_full_table_notice:
                for task in full_table_notice_tasks(
                    self, game, filled_by=customer_id, at=now(), trace_id=trace_id,
                    notify_filled_by=full_table_notice_for_joiner,
                ):
                    # 同一满桌照同一收件人只排一次，与第四席一起提交。
                    if self._connection.execute(
                        "SELECT 1 FROM runtime_scheduled_agent_tasks WHERE task_id = ?", (task.task_id,),
                    ).fetchone() is None:
                        self._save_scheduled_agent_task(task)
                        transitions.append(StateTransition("scheduled_agent_task", task.task_id, None, "pending",
                                                           "full_table_notice_registered", trace_id))
        elif game.remaining_seats() >= game.seats_total and game.status in {
            GameStatus.FORMING, GameStatus.INVITING, GameStatus.READY,
        }:
            # 所有占座成员全部退出（074 空桌）：自动释放可能持有的占房并关闭空壳局，防止幽灵桌滞留看板。
            old = game.status.value
            game.status = GameStatus.CANCELLED
            game.closed_reason = "all_seats_withdrawn"
            apply_game_recruitment_policy(game)
            transitions.append(
                StateTransition("game", game.game_id, old, game.status.value, "all_seats_withdrawn", trace_id)
            )
            self._release_room_reservations_for_game(
                game.game_id, trace_id=trace_id, reason="all_seats_withdrawn",
            )
            _, recruitment_transition = self._sync_game_recruitment_task_in_transaction(game, trace_id=trace_id)
            if recruitment_transition is not None:
                transitions.append(recruitment_transition)
        elif game.remaining_seats() > 0 and game.status == GameStatus.READY:
            # 已锁房满员局退席成 371 补位局时保留原锁房，避免刚掉人包间被抢走或补位被满房拦截。
            old = game.status.value
            game.status = (
                GameStatus.INVITING
                if any(draft.game_id == game.game_id for draft in self.invite_drafts.values())
                else GameStatus.FORMING
            )
            transitions.append(
                StateTransition("game", game.game_id, old, game.status.value, "seats_reopened", trace_id)
            )
        game.updated_at = now()
        self._save_game(game)
        for transition in transitions:
            self._append_transition(transition)
        return game, transitions
