"""处理已核实的专属牌桌群退群事件；共享看板关联不授予退席权限。"""

from __future__ import annotations

from datetime import datetime
from hashlib import sha256
import json
from typing import TYPE_CHECKING, Any

from ..models import Game, GameParticipant, GameStatus, new_id, now
from .models import GameConversationLink

if TYPE_CHECKING:
    from ..stores import AgentStore


TABLE_GROUP_LINK = "table_group"
_PRE_GAME_STATES = {GameStatus.FORMING, GameStatus.INVITING, GameStatus.READY}


def _table_in_use(game: Game, at: datetime) -> bool:
    """实际在打的桌仍占用专属群，不能把群和其事件改配给下一桌。"""
    if game.actual_ended_at is not None:
        return False
    if game.is_playing:
        return True
    return game.status in _PRE_GAME_STATES and (game.expires_at is None or game.expires_at > at)


def current_table_group_links(store: AgentStore, at: datetime, *, room_id: str | None = None,
                              game_id: str | None = None) -> list[GameConversationLink]:
    """只认仍在使用的明确绑定，普通托管群、来源群和共享看板可另有关联。"""
    links = [link for link in store.game_conversation_links(game_id=game_id, room_id=room_id)
             if link.link_type == TABLE_GROUP_LINK]
    return [link for link in links if _table_in_use(store.require_game(link.game_id), at)]


def _room_has_other_live_table(store: AgentStore, room_id: str, game_id: str, at: datetime) -> bool:
    """核对房间没有别的活跃局；中途被用作共享群时暂停自动退席。"""
    return any(link.game_id != game_id and _table_in_use(store.require_game(link.game_id), at)
               for link in store.game_conversation_links(room_id=room_id))


def table_group_binding(store: AgentStore, *, game_id: str, room_id: str,
                        at: datetime) -> tuple[GameConversationLink, bool]:
    """在写边界内验证专属群与当前牌桌一一对应，方便事件或老板操作定位原桌。"""
    game = store.require_game(game_id)
    policy = store.get_group_room_policy(room_id)
    if policy is None or not policy.managed or not _table_in_use(game, at) or game.actual_started_at is not None:
        raise ValueError("table group requires a managed room and a live game before play")
    for link in current_table_group_links(store, at):
        if link.room_id == room_id and link.game_id == game_id:
            return link, False
        if link.room_id == room_id or link.game_id == game_id:
            raise ValueError("the room or game already has another active table group binding")
    if _room_has_other_live_table(store, room_id, game_id, at):
        raise ValueError("a shared room with other active games cannot become a table group")
    return GameConversationLink(new_id("game_conversation_link"), game_id, game.conversation_id,
                                room_id, None, TABLE_GROUP_LINK, at), True


def departure_event_key(channel: str, room_id: str, external_user_id: str, event_id: str, source: str) -> str:
    """把渠道、房间、离开的人和事件来源纳入同一持久幂等键。"""
    scope = json.dumps([channel, room_id, external_user_id, event_id, source], ensure_ascii=False)
    return "table-group-departure:" + sha256(scope.encode()).hexdigest()


def departure_target(store: AgentStore, *, channel: str, room_id: str, external_user_id: str,
                     occurred_at: datetime, at: datetime, expected_game_id: str | None
                     ) -> tuple[str, Game | None, GameParticipant | None]:
    """在写边界重读授权、绑定时间和本人的席位；一个事件只允许释放本人一席。"""
    policy = store.get_group_room_policy(room_id)
    if policy is None or not policy.managed or policy.channel != channel:
        return "room_not_managed", None, None
    links = current_table_group_links(store, at, room_id=room_id)
    if len(links) != 1 or (expected_game_id is not None and links[0].game_id != expected_game_id):
        return "binding_mismatch", None, None
    link = links[0]
    if _room_has_other_live_table(store, room_id, link.game_id, at):
        return "binding_mismatch", None, None
    if occurred_at < link.created_at or occurred_at > at:
        return "stale_event", None, None
    game = store.require_game(link.game_id)
    if game.actual_started_at is not None or game.status not in _PRE_GAME_STATES:
        return "game_started", None, None
    identity = store.get_channel_identity(channel, external_user_id)
    if identity is None:
        return "unknown_member", None, None
    active = [item for item in game.participants if item.status in {"joined", "confirmed"}
              and (item.customer_id == identity.customer_id or identity.customer_id in item.known_member_ids)]
    if not active:
        return "no_seat", game, None
    if (len(active) != 1 or active[0].customer_id != identity.customer_id or active[0].seat_count != 1
            or set(active[0].known_member_ids) - {identity.customer_id} or active[0].anonymous_seat_count):
        return "requires_seat_review", game, None
    return "eligible", game, active[0]


def handle_table_group_departure(store: AgentStore, *, channel: str, room_id: str, external_user_id: str,
                                 event_id: str, occurred_at: datetime, trace_id: str, trace_recorder: Any,
                                 expected_game_id: str | None = None, source: str = "channel_event") -> dict[str, Any]:
    """从受信渠道或老板确认进入事务，记录真实退位和后续责任，不把事件伪装成来话。"""
    if (source not in {"channel_event", "owner_confirmed"} or (source == "owner_confirmed" and not expected_game_id)
            or not all(isinstance(value, str) and 0 < len(value) <= 256 and value.strip() == value
                       for value in (channel, room_id, external_user_id, event_id))
            or not isinstance(occurred_at, datetime) or occurred_at.utcoffset() is None):
        raise ValueError("invalid trusted table group departure")
    result = store.apply_table_group_departure(
        channel=channel, room_id=room_id, external_user_id=external_user_id, event_id=event_id,
        occurred_at=occurred_at, expected_game_id=expected_game_id, source=source, trace_id=trace_id, at=now(),
    )
    trace_recorder.record(trace_id, "table_group_departure", {**result, "source": source, "room_id": room_id,
                                                            "event_id": event_id, "occurred_at": occurred_at.isoformat()})
    return result
