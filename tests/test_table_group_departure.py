"""核对专属群退群的真实业务结果与 Memory、SQLite 写入边界。"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

import pytest

from mahjong_agent_runtime import InMemoryAgentStore, InMemoryTraceRecorder, SQLiteAgentStore
from mahjong_agent_runtime.group_chat import ChannelIdentity, GameConversationLink, GroupRoomPolicy
from mahjong_agent_runtime.group_chat.table_departure import handle_table_group_departure
from mahjong_agent_runtime.group_chat.table_departure_delivery import TABLE_DEPARTURE_FOLLOW_UP
from mahjong_agent_runtime.models import GameStatus, ScheduledTaskStatus, using_clock


AT = datetime.fromisoformat("2026-12-02T17:00:00+08:00")


@pytest.fixture(params=("memory", "sqlite"))
def store(request, tmp_path):
    if request.param == "memory":
        yield InMemoryAgentStore()
    else:
        db = SQLiteAgentStore(tmp_path / "table-departure.sqlite3")
        try:
            yield db
        finally:
            db._connection.close()


def table(store, *, prefix="original", seats=1, starts_in_hours=2):
    game, _ = store.create_game(conversation_id=f"{prefix}-private", requirement={"game_type": "hangzhou_mahjong", "stake": 1,
            "start_time_kind": "scheduled", "planned_start_at": (AT + timedelta(hours=starts_in_hours)).isoformat(),
            "duration_hours": 5}, trace_id=f"{prefix}-create", known_players=[{"customer_id": f"{prefix}-host", "display_name": "桌主"}], registered_by_customer_id=f"{prefix}-host")
    return store.join_game(game_id=game.game_id, customer_id="guest", display_name="顾客", seat_count=seats,
                           trace_id=f"{prefix}-claim")[0]


def room(store, *, outbound=True, managed=True, friend=True):
    store.upsert_group_room_policy(GroupRoomPolicy("table-room", managed=managed, outbound_enabled=outbound))
    store.upsert_channel_identity(ChannelIdentity(
        "wechaty", "guest-external", "guest", "顾客", "wechaty:contact:guest-external", friend, friend,
    ))


def leave(store, *, trace=None, event_id="verified-1", event_at=AT, **overrides):
    event = {"channel": "wechaty", "room_id": "table-room", "external_user_id": "guest-external",
             "event_id": event_id, "occurred_at": event_at, "trace_id": "departure-test",
             "trace_recorder": trace or InMemoryTraceRecorder()}
    return handle_table_group_departure(store, **(event | overrides))


def test_confirmed_departure_releases_only_own_seat_and_tracks_private_delivery(store):
    with using_clock(lambda: AT):
        game = table(store)
        for name in ("other-a", "other-b"):
            store.join_game(game_id=game.game_id, customer_id=name, display_name=name, trace_id="fill")
        room(store)
        link = store.bind_table_group(game_id=game.game_id, room_id="table-room", trace_id="bind")
        assert store.bind_table_group(game_id=game.game_id, room_id="table-room", trace_id="repeat-bind") == link
        board_elsewhere = table(store, prefix="unrelated", starts_in_hours=8)
        store.ensure_game_board_arrangement(board_elsewhere.game_id, trace_id="other-board")
        assert not store.game_conversation_links(room_id="table-room", game_id=board_elsewhere.game_id)
        old = store.require_game(game.game_id).to_dict()
        trace = InMemoryTraceRecorder()

        first = leave(store, trace=trace)
        again = leave(store, trace=trace)

        new = store.require_game(game.game_id)
        assert first["outcome"] == again["outcome"] == "seat_released"
        assert first["follow_up"] == "scheduled" and first["state_transitions"]
        assert again["deduplicated"] and not again["state_transitions"]
        assert new.remaining_seats() == 1 and new.status != GameStatus.READY
        assert new.requirement["duration_hours"] == 5 and new.planned_end_at.isoformat() == old["planned_end_at"]
        assert [p.to_dict() for p in new.participants if p.customer_id != "guest"] == [
            p for p in old["participants"] if p["customer_id"] != "guest"]
        assert next(p for p in new.participants if p.customer_id == "guest").status == "declined"
        assert store.require_game(board_elsewhere.game_id).remaining_seats() == 2
        task, = [task for task in store.scheduled_tasks.values() if task.task_type == TABLE_DEPARTURE_FOLLOW_UP]
        assert task.status == ScheduledTaskStatus.PENDING
        assert task.subject_id == "guest" and task.conversation_id == "wechaty:contact:guest-external"
        assert len([item for item in store.transitions if item.reason == "owner_bound_table_group"]) == 1
        assert [event.content["deduplicated"] for event in trace.get_trace("departure-test")] == [False, True]


@pytest.mark.parametrize(("case", "expected"), [
    ("shared", "binding_mismatch"), ("unmanaged", "room_not_managed"), ("wrong-channel", "room_not_managed"),
    ("unknown-member", "unknown_member"), ("before-binding", "stale_event"),
    ("another-table", "binding_mismatch"), ("later-shared", "binding_mismatch"),
    ("party-contact", "requires_seat_review"),
])
def test_unproven_table_context_preserves_seats(store, case, expected):
    with using_clock(lambda: AT):
        game = table(store, seats=2 if case == "party-contact" else 1)
        room(store)
        if case == "shared":
            store.link_game_conversation(GameConversationLink("shared-link", game.game_id, game.conversation_id,
                                               "table-room", None, "origin", AT))
        else:
            store.bind_table_group(game_id=game.game_id, room_id="table-room", trace_id="bind")
        if case == "later-shared":
            other = table(store, prefix="other", starts_in_hours=8)
            store.link_game_conversation(GameConversationLink("another-origin", other.game_id, other.conversation_id,
                                               "table-room", None, "origin", AT))
        if case == "unmanaged":
            room(store, managed=False)
        before = store.require_game(game.game_id).to_dict()
        options = {"wrong-channel": {"channel": "agent-wechat"}, "unknown-member": {"external_user_id": "same-name"},
                   "before-binding": {"event_at": AT - timedelta(seconds=1)},
                   "another-table": {"expected_game_id": "other-table", "source": "owner_confirmed"}}.get(case, {})

        result = leave(store, **options)

        assert result["outcome"] == expected and not result["state_transitions"]
        assert store.require_game(game.game_id).to_dict() == before
        assert not any(task.task_type == TABLE_DEPARTURE_FOLLOW_UP for task in store.scheduled_tasks.values())


def test_delayed_departure_cannot_release_rebooked_seat(store):
    with using_clock(lambda: AT):
        game = table(store)
        room(store)
        store.bind_table_group(game_id=game.game_id, room_id="table-room", trace_id="bind")
    with using_clock(lambda: AT + timedelta(minutes=3)):
        store.record_candidate_reply(game_id=game.game_id, customer_id="guest", display_name="顾客",
                                     status="declined", trace_id="unbook")
        store.join_game(game_id=game.game_id, customer_id="guest", display_name="顾客", trace_id="rebook")

    with using_clock(lambda: AT + timedelta(minutes=5)):
        assert leave(store, event_at=AT + timedelta(minutes=1))["outcome"] == "stale_event"
    assert next(p for p in store.require_game(game.game_id).participants if p.customer_id == "guest").status == "confirmed"


def test_concurrent_callbacks_release_once_and_unavailable_private_channel_creates_owner_task(store):
    with using_clock(lambda: AT):
        game = table(store)
        room(store, outbound=False, friend=False)
        store.bind_table_group(game_id=game.game_id, room_id="table-room", trace_id="bind")

    def concurrent_leave(_: int) -> dict:
        with using_clock(lambda: AT):
            return leave(store)

    with ThreadPoolExecutor(max_workers=2) as pool:
        replies = list(pool.map(concurrent_leave, range(2)))

    assert sum(reply["deduplicated"] is False for reply in replies) == 1
    assert all(reply["outcome"] == "seat_released" and reply["follow_up"] == "owner_needed" for reply in replies)
    task, = [task for task in store.scheduled_tasks.values() if task.task_type == TABLE_DEPARTURE_FOLLOW_UP]
    assert task.status == ScheduledTaskStatus.NEEDS_OWNER


def test_failed_private_task_preparation_rolls_back_before_retry(store, monkeypatch):
    from mahjong_agent_runtime.group_chat import table_departure_delivery

    with using_clock(lambda: AT):
        game = table(store)
        room(store)
        store.bind_table_group(game_id=game.game_id, room_id="table-room", trace_id="bind")
        before_game = store.require_game(game.game_id).to_dict()
        before_tasks = {key: task.to_dict() for key, task in store.scheduled_tasks.items()}
        before_transitions = [item.to_dict() for item in store.transitions]

        def fail(*args, **kwargs):
            raise RuntimeError("temporary task planning error")

        with monkeypatch.context() as patch:
            patch.setattr(table_departure_delivery, "plan_table_departure_follow_up", fail)
            with pytest.raises(RuntimeError, match="temporary task planning error"):
                leave(store)

        assert store.require_game(game.game_id).to_dict() == before_game
        assert {key: task.to_dict() for key, task in store.scheduled_tasks.items()} == before_tasks
        assert [item.to_dict() for item in store.transitions] == before_transitions
        assert leave(store)["outcome"] == "seat_released"
