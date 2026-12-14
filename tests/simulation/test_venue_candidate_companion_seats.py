"""核对候选人确认同行席位后，两个 Store 和桌群看到同一份具名、匿名席位。"""

from datetime import datetime, timedelta
import json

import pytest

from mahjong_agent_runtime import InMemoryAgentStore, SQLiteAgentStore, ToolCall, ToolGateway, UserMessage
from mahjong_agent_runtime.models import DEFAULT_TZ, GameStatus, using_clock

from .venue_channel import AGENT_ID
from .venue_table_group import VenueTableGroup


_AT = datetime(2026, 11, 26, 9, 41, 30, tzinfo=DEFAULT_TZ)
_HOST = "host"
_OTHER = "other"
_CONTACT = "contact"
_COMPANION = "companion"


@pytest.fixture(params=("memory", "sqlite"))
def store(request, tmp_path):
    """用内存和真实 SQLite 写入同一组候选回执。"""
    return InMemoryAgentStore() if request.param == "memory" else SQLiteAgentStore(tmp_path / "agent.sqlite3")


def _create(store, *, known_players=()):
    """从一位发起人的真实牌局开始，已绑定的同行由可信夹具初始化。"""
    game, _ = store.create_game(conversation_id="host-conversation", requirement={"game_type": "hangzhou_mahjong", "stake": "1", "start_time_kind": "asap_when_full"}, trace_id="create", known_players=[{"customer_id": _HOST, "display_name": "发起人"}, *(list(known_players))], registered_by_customer_id=_HOST)
    return game


def _confirm(gateway, game_id, *, seat_count, trace_id):
    """沿普通工具入口确认来话人自己的席位数量，不提供未核实的同行身份。"""
    return gateway.execute(
        ToolCall("record_candidate_reply", {
            "game_id": game_id, "customer_id": _CONTACT, "display_name": "报名人",
            "status": "confirmed", "seat_count": seat_count,
        }, call_id=trace_id),
        trace_id=trace_id, conversation_id="contact-conversation", sender_id=_CONTACT,
        sender_name="报名人", step_index=1, source_message_id=f"message-{trace_id}",
    )


def test_candidate_confirming_two_by_count_preserves_a_real_anonymous_seat(store, tmp_path):
    """复现两位已有牌友，第三位替一位未具名同行报名后，小群只开放给当前具名牌友。"""
    with using_clock(lambda: _AT):
        game = _create(store)
        store.join_game(game_id=game.game_id, customer_id=_OTHER, display_name="牌友", trace_id="first-join")
        gateway = ToolGateway(store)
        conversation = "contact-conversation"
        store.append_user_turn(UserMessage(
            conversation, _CONTACT, "报名人", "那桌一块的杭麻给我俩留，带一个朋友。",
            message_id="confirmed-party-source",
        ), "find-visible-game")
        found = gateway.execute(
            ToolCall("search_current_games", {"lookup_scope": "personal", "requirement": {
                "game_type": "hangzhou_mahjong", "stake": "1", "requesting_party": {"seat_count": 2},
            }}),
            trace_id="find-visible-game", conversation_id=conversation, sender_id=_CONTACT,
            sender_name="报名人", step_index=1, source_message_id="confirmed-party-source",
        )
        assert found.called and found.allowed and [row["game"]["game_id"] for row in found.result["matches"]] == [game.game_id]
        store.append_tool_turn(conversation, json.dumps([found.to_dict()], ensure_ascii=False), "find-visible-game")
        receipt = _confirm(gateway, game.game_id, seat_count=2, trace_id="candidate-with-companion")
    assert receipt.called and receipt.allowed
    assert receipt.result["game"]["seat_summary"]["claimed_seats"] == 4
    if isinstance(store, SQLiteAgentStore):
        store = SQLiteAgentStore(store.path)
    saved = store.require_game(game.game_id)
    assert saved.status == GameStatus.READY and saved.remaining_seats() == 0
    assert saved.actual_started_at is None
    participant = next(member for member in saved.participants if member.customer_id == _CONTACT)
    assert (participant.seat_count, participant.known_member_ids, participant.anonymous_seat_count) == (2, [_CONTACT], 1)
    claim = next(item for item in saved.seat_claims() if item["contact_id"] == _CONTACT)
    projection = next(item for item in saved.requirement["seat_claims"] if item["contact_id"] == _CONTACT)
    assert claim == projection

    opened = _AT + timedelta(seconds=1)
    table = VenueTableGroup(
        store, tmp_path / "table-chat.sqlite3", game.game_id,
        actor_ids={_HOST, _OTHER, _CONTACT, _COMPANION}, opened_at=opened,
    )
    assert table.member_ids() == {AGENT_ID, _HOST, _OTHER, _CONTACT}
    invited_at = opened + timedelta(seconds=1)
    invitation = table.invite_companion(
        "companion-invitation", inviter_id=_CONTACT, recipient_id=_COMPANION, at=invited_at,
    )
    assert invitation.accepted is None and _COMPANION not in table.member_ids()
    accepted = table.respond_companion(
        invitation.invitation_id, actor_id=_COMPANION, at=invited_at + timedelta(seconds=1), accept=True,
    )
    assert accepted.accepted and _COMPANION in table.member_ids()


def test_confirmed_seat_resize_only_adjusts_unbound_companions(store):
    """调整同行人数不能移除已具名成员，拒绝后继续使用原席位和报名人。"""
    with using_clock(lambda: _AT):
        game = _create(store, known_players=({
            "customer_id": _CONTACT, "seat_count": 2, "known_member_ids": [_CONTACT, _COMPANION],
        },))
        gateway = ToolGateway(store)
        assert _confirm(gateway, game.game_id, seat_count=3, trace_id="add-anonymous").allowed
        expanded = store.require_game(game.game_id)
        record = next(member for member in expanded.participants if member.customer_id == _CONTACT)
        assert record.known_member_ids == [_CONTACT, _COMPANION] and record.anonymous_seat_count == 1

        assert _confirm(gateway, game.game_id, seat_count=2, trace_id="remove-anonymous").allowed
        previous = store.require_game(game.game_id).to_dict()
        denied = _confirm(gateway, game.game_id, seat_count=1, trace_id="try-remove-named")
        assert not denied.allowed and "具名" in denied.error
        assert store.require_game(game.game_id).to_dict() == previous
        record = next(member for member in previous["participants"] if member["customer_id"] == _CONTACT)
        assert record["known_member_ids"] == [_CONTACT, _COMPANION] and record["anonymous_seat_count"] == 0
