"""定义牌局存储相关的存储接口，隔离领域层与具体持久化实现。

"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Any, Protocol

from ..models import (
    Game,
    InviteDraft,
    OutboundMessageDraft,
    RoomReservation,
    StateTransition,
)


class GameStore(Protocol):
    """定义牌局存储需要遵守的抽象接口契约。

"""

    @property
    def games(self) -> dict[str, Game]:
        ...

    @property
    def invite_drafts(self) -> dict[str, InviteDraft]:
        ...

    def invite_drafts_for_game(self, game_id: str) -> list[InviteDraft]:
        """读取单桌的邀约记录和当前状态，包含已关闭的邀约。"""
        ...

    @property
    def outbound_message_drafts(self) -> dict[str, OutboundMessageDraft]:
        ...

    @property
    def room_ids(self) -> list[str]:
        ...

    @property
    def room_specs(self) -> dict[str, dict[str, Any]]:
        """读取已配置的物理包间属性（如无烟/有烟、翻台缓冲）。"""
        ...

    @property
    def room_reservations(self) -> dict[str, RoomReservation]:
        ...

    @property
    def transitions(self) -> list[StateTransition]:
        ...

    def configure_rooms(
        self,
        room_ids: list[str],
        *,
        room_specs: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        ...

    def search_room_availability(
        self,
        *,
        start_at: Any,
        end_at: Any,
        smoke_preference: str | None = None,
    ) -> dict[str, Any]:
        """查询房间可用性；只返回满足当前作用域和约束的结果。"""
        ...

    def reserve_room(
        self,
        *,
        conversation_id: str,
        game_id: str | None,
        start_at: Any,
        end_at: Any,
        trace_id: str,
        preferred_room_id: str | None = None,
    ) -> tuple[RoomReservation, StateTransition]:
        ...

    def assign_game_room(
        self, game_id: str, *, room_id: str, public_room_label: str, at: datetime, trace_id: str,
    ) -> tuple[RoomReservation, list[StateTransition]]:
        """由店家原子分配实有空房给已满的定时局，原样重投不生成第二次写入。"""
        ...

    def active_games(self, conversation_id: str | None = None) -> list[Game]:
        ...

    def search_current_games(
        self,
        requirement: dict[str, Any],
        *,
        sender_id: str | None = None,
        limit: int | None = 8,
    ) -> list[dict[str, Any]]:
        """查询符合范围和约束的候选；内部窄区间选最近桌时可读取全部候选。"""
        ...

    def active_game_for_customer(self, customer_id: str) -> Game | None:
        ...

    def game_participation_revision(self, game_id: str, customer_id: str) -> int:
        """读取同桌或本人席位最后一次持久变更的序号，区分同一时刻的重复入席。"""
        ...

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
        """创建牌局，并返回持久化后的权威结果。"""
        ...

    def update_game_requirement(
        self,
        *,
        game_id: str,
        requirement_patch: dict[str, Any],
        trace_id: str,
    ) -> tuple[Game, list[StateTransition]]:
        """更新牌局组局条件，同时维护相关状态不变量。"""
        ...

    def create_invite_drafts(
        self,
        *,
        game_id: str,
        invitations: list[dict[str, Any]],
        trace_id: str,
    ) -> tuple[list[InviteDraft], list[StateTransition]]:
        """创建邀约drafts，并返回持久化后的权威结果。"""
        ...

    def create_outbound_message_drafts(
        self,
        *,
        conversation_id: str,
        messages: list[dict[str, Any]],
        trace_id: str,
    ) -> tuple[list[OutboundMessageDraft], list[StateTransition]]:
        """创建外发消息drafts，并返回持久化后的权威结果。"""
        ...

    def update_invite_delivery_status(
        self,
        *,
        draft_id: str,
        status: str,
        trace_id: str,
    ) -> tuple[InviteDraft, StateTransition]:
        """更新邀约delivery状态，同时维护相关状态不变量。"""
        ...

    def claim_manual_invite_delivery(self, draft_id: str, *, trace_id: str) -> tuple[InviteDraft, StateTransition]:
        """在写事务中核对当前牌局和待审批草稿并认领本次定向发送。"""
        ...

    def finalize_manual_invite_delivery(
        self, draft_id: str, *, trace_id: str, platform_message_id: str | None,
    ) -> tuple[InviteDraft, StateTransition]:
        """凭同次认领和平台回执记已送达；仅在证明未发时允许传空回执。"""
        ...

    def record_candidate_reply(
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
        """记录回复，写事务内核对相应的占席与退席授权。"""
        ...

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
        """确认席位；如有独立授权依据，在席位事务内同步核对。"""
        ...

    def update_game_status(
        self,
        *,
        game_id: str,
        status: str,
        reason: str,
        trace_id: str,
        actor_customer_id: str | None = None,
    ) -> tuple[Game, StateTransition]:
        """更新牌局状态，同时维护相关状态不变量。"""
        ...

    def start_game_play(
        self, game_id: str, *, attendee_ids: Sequence[str], room_id: str, at: datetime, trace_id: str
    ) -> tuple[Game, list[StateTransition]]:
        """应用可信门店开局事件，原子保存实名到场、实际时间与房间占用。"""
        ...

    def finish_game_play(self, game_id: str, *, at: datetime, trace_id: str) -> tuple[Game, list[StateTransition]]:
        """应用可信门店散场事件，原子办结并释放对应房间。"""
        ...

    def require_game(self, game_id: str) -> Game:
        """读取并确认牌局存在；缺失时立即以领域异常终止。"""
        ...

