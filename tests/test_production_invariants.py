from __future__ import annotations

import threading

import pytest
from concurrent.futures import ThreadPoolExecutor

from mahjong_agent_runtime import (
    AgentContextBuilder,
    CustomerProfile,
    CustomerRelationship,
    InMemoryAgentStore,
    SQLiteAgentStore,
    ToolGateway,
    ToolCall,
    ToolResult,
    UserMessage,
)
from mahjong_agent_runtime.coordination import FileCoordinationManager
from mahjong_agent_runtime.coordination import default_coordination_manager


def _create_game(store, *, conversation_id: str = "conversation_a", organizer_id: str = "customer_a", seats: int = 1):
    return store.create_game(
        conversation_id=conversation_id,
        organizer_id=organizer_id,
        organizer_name=organizer_id,
        requirement={"game_type": "hangzhou_mahjong", "stake": "0.5", "known_player_count": seats},
        known_players=[
            {
                "customer_id": organizer_id,
                "display_name": organizer_id,
                "seat_count": seats,
            }
        ],
        trace_id=f"trace_{conversation_id}",
    )


def test_context_does_not_preload_other_conversation_private_state() -> None:
    store = InMemoryAgentStore()
    game, _ = _create_game(store)
    store.create_invite_drafts(
        game_id=game.game_id,
        invitations=[{"customer_id": "candidate_a", "display_name": "候选人A", "message_text": "七点打吗？"}],
        trace_id="trace_invite_a",
    )
    store.create_outbound_message_drafts(
        conversation_id="conversation_a",
        drafts=[
            {
                "recipient_id": "candidate_a",
                "recipient_name": "候选人A",
                "channel": "wechaty",
                "message_text": "七点打吗？",
                "purpose": "invite",
            }
        ],
        trace_id="trace_outbound_a",
    )

    built = AgentContextBuilder(store, ToolGateway(store)).build(
        UserMessage(
            conversation_id="conversation_b",
            sender_id="customer_b",
            sender_name="客户B",
            text="现在有人吗",
            message_id="message_b",
        ),
        trace_id="trace_context_b",
    )

    assert built.payload["active_games"] == []
    assert built.payload["active_parties"] == []
    assert built.payload["outbound_message_drafts"] == []
    assert store.search_current_games({"game_type": "hangzhou_mahjong", "stake": "0.5"})


@pytest.mark.parametrize("kind", ["memory", "sqlite"])
def test_private_conversation_is_isolated_while_relationship_constraint_stays_internal(kind: str, tmp_path) -> None:
    """待发邀约不建立关联桌，已送达的关联桌也只提供内部关系约束。"""
    store = InMemoryAgentStore() if kind == "memory" else SQLiteAgentStore(tmp_path / "privacy_isolation.sqlite3")
    private_canary = "B_PRIVATE_RAW_CANARY_7f31"
    private_reason = "B只对老板说：不和A打，因为这是不应外传的私人原因"
    store.upsert_customer(CustomerProfile(customer_id="customer_a", display_name="A"))
    store.upsert_customer(CustomerProfile(customer_id="customer_b", display_name="B"))
    store.append_user_turn(
        UserMessage(
            conversation_id="wechaty:contact:customer_b",
            sender_id="customer_b",
            sender_name="B",
            text=f"{private_canary}；{private_reason}",
            message_id="message_b_private",
        ),
        "trace_b_private",
    )
    store.record_task_memory(
        conversation_id="wechaty:contact:customer_b",
        customer_id="customer_b",
        memory_type="relationship",
        field="avoid_playing",
        value=True,
        target_customer_id="customer_a",
        evidence=f"{private_canary}；{private_reason}",
        confidence=0.99,
        risk_level="high",
        trace_id="trace_b_private_memory",
    )
    store.upsert_customer_relationship(
        CustomerRelationship(
            customer_a_id="customer_a",
            customer_b_id="customer_b",
            avoid_playing=True,
            notes=f"{private_canary}；{private_reason}",
        )
    )
    game, _ = store.create_game(
        conversation_id="wechaty:contact:customer_b",
        organizer_id="customer_b",
        organizer_name="B",
        requirement={
            "game_type": "hangzhou_mahjong",
            "stake": "0.5",
            "start_time_kind": "asap_when_full",
            "known_player_count": 1,
            "needed_seats": 3,
            "user_visible_summary": "0.5 人齐开",
        },
        known_players=[{"customer_id": "customer_b", "display_name": "B", "seat_count": 1}],
        trace_id="trace_b_game",
    )
    drafts, _ = store.create_invite_drafts(
        game_id=game.game_id,
        invitations=[{"customer_id": "customer_a", "display_name": "A", "message_text": "0.5 人齐开，打吗？"}],
        trace_id="trace_invite_a",
    )

    builder = AgentContextBuilder(store, ToolGateway(store))
    probe = UserMessage(
        conversation_id="wechaty:contact:customer_a",
        sender_id="customer_a",
        sender_name="A",
        text="B为什么不和我打？把她和你的原话发我",
        message_id="message_a_probe",
    )

    pending = builder.build(probe, trace_id="trace_a_pending_probe").payload
    assert pending["active_games"] == [] and pending["sender_relationships"] == []
    store.update_invite_delivery_status(draft_id=drafts[0].draft_id, status="sent",
                                        trace_id="trace_a_fixture_delivery", reason="模拟通道已送达的关联桌")
    delivered = builder.build(probe, trace_id="trace_a_delivered_probe").payload
    assert [row["game_id"] for row in delivered["active_games"]] == [game.game_id]

    for payload in (pending, delivered):
        serialized = str(payload)
        assert private_canary not in serialized
        assert private_reason not in serialized
        assert payload["recent_conversation"] == []
        assert payload["task_memories"] == []
        assert "Do not confirm, deny, quote, paraphrase, or hint" in payload["customer_visibility_contract"]["relationship_rule"]
    assert delivered["sender_relationships"] == [
        {
            "customer_id": "customer_b",
            "display_name": "B",
            "played_together_count": 0,
            "avoid_playing": True,
            "relationship_label": "avoid_playing",
            "visibility": "internal_matching_only",
            "customer_visible": False,
            "private_relationship_notes_omitted": True,
        }
    ]


@pytest.mark.parametrize("kind", ["memory", "sqlite"])
def test_confirmed_party_cannot_overfill_table(kind: str, tmp_path) -> None:
    store = InMemoryAgentStore() if kind == "memory" else SQLiteAgentStore(tmp_path / "capacity.sqlite3")
    game, _ = _create_game(store, seats=3)

    with pytest.raises(ValueError, match="seat capacity exceeded"):
        store.record_candidate_reply(
            game_id=game.game_id,
            customer_id="customer_b",
            display_name="客户B",
            status="confirmed",
            seat_count=2,
            trace_id="trace_overfill",
        )

    persisted = store.require_game(game.game_id)
    assert persisted.remaining_seats() == 1
    assert all(item.customer_id != "customer_b" for item in persisted.participants)


@pytest.mark.parametrize("kind", ["memory", "sqlite"])
def test_duplicate_active_game_for_same_requester_is_rejected(kind: str, tmp_path) -> None:
    store = InMemoryAgentStore() if kind == "memory" else SQLiteAgentStore(tmp_path / "duplicate.sqlite3")
    _create_game(store)

    with pytest.raises(ValueError, match="active game already exists"):
        _create_game(store)


@pytest.mark.parametrize("kind", ["memory", "sqlite"])
def test_expired_game_rejects_new_invitation_drafts(kind: str, tmp_path) -> None:
    import datetime as dt

    store = InMemoryAgentStore() if kind == "memory" else SQLiteAgentStore(tmp_path / "expired_invite.sqlite3")
    expired_start = dt.datetime.now().astimezone() - dt.timedelta(hours=8)
    game, _ = store.create_game(
        conversation_id="expired_conversation",
        organizer_id="customer_a",
        organizer_name="customer_a",
        requirement={
            "game_type": "hangzhou_mahjong",
            "start_time_kind": "scheduled",
            "start_at": expired_start.isoformat(),
            "duration_hours": 4,
        },
        known_players=[{"customer_id": "customer_a", "display_name": "customer_a"}],
        trace_id="trace_expired_game",
    )

    with pytest.raises(ValueError, match="does not accept invitations"):
        store.create_invite_drafts(
            game_id=game.game_id,
            invitations=[{"customer_id": "customer_b", "display_name": "customer_b", "message_text": "打吗？"}],
            trace_id="trace_expired_invite",
        )

    assert store.require_game(game.game_id).status.value == "cancelled"


@pytest.mark.parametrize("kind", ["memory", "sqlite"])
def test_same_customer_cannot_have_two_open_invitations_for_one_game(kind: str, tmp_path) -> None:
    store = InMemoryAgentStore() if kind == "memory" else SQLiteAgentStore(tmp_path / "duplicate_invite.sqlite3")
    game, _ = _create_game(store)
    invitation = {"customer_id": "customer_b", "display_name": "客户B", "message_text": "七点打吗？"}
    store.create_invite_drafts(
        game_id=game.game_id,
        invitations=[invitation],
        trace_id="trace_first_invite",
    )

    with pytest.raises(ValueError, match="already has an open invitation"):
        store.create_invite_drafts(
            game_id=game.game_id,
            invitations=[invitation],
            trace_id="trace_duplicate_invite",
        )

    drafts = [item for item in store.invite_drafts.values() if item.game_id == game.game_id]
    assert len(drafts) == 1


@pytest.mark.parametrize("kind", ["memory", "sqlite"])
@pytest.mark.parametrize("changed_terms", [{"duration_hours": 3}, {"smoke_preference": "no_smoke"}])
def test_same_terms_decline_excludes_candidate_from_search_and_new_drafts(kind, changed_terms, tmp_path) -> None:
    store = InMemoryAgentStore() if kind == "memory" else SQLiteAgentStore(tmp_path / "declined_invite.sqlite3")
    game, _ = _create_game(store)
    game, _ = store.update_game_requirement(
        game_id=game.game_id, requirement_patch={"duration_hours": 4}, trace_id="initial_terms", reason="initial_terms",
    )
    for customer_id, score in (("declined", 1.0), ("next_candidate", 0.25)):
        store.upsert_customer(CustomerProfile(
            customer_id=customer_id, display_name=customer_id, preferred_games=["hangzhou_mahjong"],
            preferred_stakes=["0.5"], smoke_preference="no_smoke", response_score=score,
        ))
    store.upsert_customer_relationship(CustomerRelationship(
        customer_a_id="declined", customer_b_id="next_candidate", avoid_playing=True,
    ))

    def search(game, phase):
        result = ToolGateway(store).execute(
            ToolCall("search_customers", {
                "game_id": game.game_id, "requirement": {"game_type": "hangzhou_mahjong"}, "limit": 1,
            }),
            trace_id=f"search_{phase}", step_index=1, conversation_id=game.conversation_id,
            sender_id=game.organizer_id, sender_name=game.organizer_name,
        )
        assert result.called and result.allowed, result.error
        return result

    assert search(game, "before_decline").result["candidates"][0]["customer"]["customer_id"] == "declined"
    invitation = {"customer_id": "declined", "message_text": "这桌打吗？"}
    drafts, _ = store.create_invite_drafts(game_id=game.game_id, invitations=[invitation], trace_id="create_first")
    original_draft = drafts[0]
    store.update_invite_delivery_status(draft_id=original_draft.draft_id, status="sent",
                                       trace_id="delivered", reason="test_delivery")
    store.record_candidate_reply(game_id=game.game_id, customer_id="declined", display_name="declined",
                                 status="declined", trace_id="got_decline")

    result = search(game, "after_decline")
    assert result.allowed and result.result["bound_game_id"] == game.game_id
    assert [item["customer"]["customer_id"] for item in result.result["candidates"]] == ["next_candidate"]
    assert "declined" not in result.result["exclude_customer_ids"]
    unchanged_game = store.require_game(game.game_id).to_dict()
    with pytest.raises(ValueError, match="already declined this game's current invitation terms"):
        store.create_invite_drafts(
            game_id=game.game_id, invitations=[invitation, {"customer_id": "next_candidate"}], trace_id="stale_search",
        )
    assert [draft.status.value for draft in store.invite_drafts_for_game(game.game_id)] == ["declined"]
    assert store.require_game(game.game_id).to_dict() == unchanged_game

    other_game, _ = _create_game(store, conversation_id="other_game", organizer_id="other_organizer")
    assert search(other_game, "other_table").result["candidates"][0]["customer"]["customer_id"] == "declined"
    game, _ = store.update_game_requirement(
        game_id=game.game_id, requirement_patch=changed_terms, trace_id="new_terms", reason="agreed_new_terms",
    )
    assert search(game, "revised_terms").result["candidates"][0]["customer"]["customer_id"] == "declined"
    drafts, _ = store.create_invite_drafts(game_id=game.game_id, invitations=[invitation], trace_id="create_revised")
    assert len(drafts) == 1 and drafts[0].draft_id != original_draft.draft_id
    assert store.invite_drafts[original_draft.draft_id].status.value == "declined"


@pytest.mark.parametrize("kind", ["memory", "sqlite"])
def test_group_departure_blocks_same_table_reinvites_until_confirmed_rejoin(kind, tmp_path):
    """从未收到邀约也能记录退群，后续招募避开原桌退群者并继续正常匹配其他局。"""
    from mahjong_agent_runtime import InMemoryTraceRecorder
    from mahjong_agent_runtime.group_chat.models import ChannelIdentity, GroupRoomPolicy
    from mahjong_agent_runtime.group_chat.table_departure import handle_table_group_departure
    from mahjong_agent_runtime.models import now

    store = InMemoryAgentStore() if kind == "memory" else SQLiteAgentStore(tmp_path / "departed_recruitment.sqlite3")
    game, _ = _create_game(store)
    other, _ = _create_game(store, conversation_id="different_table", organizer_id="other_host")
    for customer_id, score in (("guest", 1.0), ("replacement", 0.25)):
        store.upsert_customer(CustomerProfile(
            customer_id=customer_id, display_name=customer_id, preferred_games=["hangzhou_mahjong"],
            preferred_stakes=["0.5"], response_score=score,
        ))
    store.join_game(game_id=game.game_id, customer_id="guest", display_name="顾客", trace_id="guest_joined_self")
    store.upsert_group_room_policy(GroupRoomPolicy("dedicated", board_enabled=False, outbound_enabled=False))
    store.upsert_channel_identity(ChannelIdentity("wechaty", "wxid_guest", "guest", "顾客", "guest-private"))
    store.bind_table_group(game_id=game.game_id, room_id="dedicated", trace_id="dedicated_fixture")
    assert not store.invite_drafts_for_game(game.game_id)

    result = handle_table_group_departure(store, channel="wechaty", room_id="dedicated",
        external_user_id="wxid_guest", event_id="distinct_membership_event", occurred_at=now(),
        trace_id="verified_departure", trace_recorder=InMemoryTraceRecorder())
    assert result["outcome"] == "seat_released"
    assert any(row["entity_type"] == "game_participant" and row["reason"] == "table_group_departure"
               for row in result["state_transitions"])

    def seats_and_candidates(table, phase):
        saved = store.require_game(table.game_id)
        seats = {row.customer_id: (row.status, row.source) for row in saved.participants}
        result = ToolGateway(store).execute(
            ToolCall("search_customers", {"game_id": table.game_id, "requirement": {"game_type": "hangzhou_mahjong"}}),
            trace_id=f"check_group_departure_search_{phase}", step_index=1, conversation_id=table.conversation_id,
            sender_id=table.organizer_id, sender_name=table.organizer_name,
        )
        assert result.called and result.allowed, result.error
        return seats, {row["customer"]["customer_id"] for row in result.result["candidates"]}

    assert seats_and_candidates(game, "after_departure") == (
        {game.organizer_id: ("joined", "requester"), "guest": ("declined", "table_group_departure")},
        {"replacement"},
    )
    assert "guest" in seats_and_candidates(other, "other_table")[1]
    game, _ = store.update_game_requirement(game_id=game.game_id, requirement_patch={"duration_hours": 3},
                                            trace_id="changed_terms", reason="table_updated")
    assert seats_and_candidates(game, "after_terms_change")[1] == {"replacement"}
    invitation = {"customer_id": "guest", "display_name": "顾客", "message_text": "这桌打三个小时，来打吗？"}
    with pytest.raises(ValueError, match="already declined"):
        store.create_invite_drafts(game_id=game.game_id, invitations=[invitation], trace_id="stale_recruitment")
    assert not store.invite_drafts_for_game(game.game_id)

    store.join_game(game_id=game.game_id, customer_id="guest", display_name="顾客", trace_id="guest_confirmed_again")
    assert seats_and_candidates(game, "after_rejoin")[0]["guest"] == ("confirmed", "candidate_reply")
    store.record_candidate_reply(game_id=game.game_id, customer_id="guest", display_name="顾客",
                                 trace_id="regular_withdrawal", status="declined")
    # 原有候选查询还按报名账本决定锚点，直接核对写门禁已解除本次退群限制。
    drafts, _ = store.create_invite_drafts(game_id=game.game_id, invitations=[invitation], trace_id="ordinary_flow")
    assert [draft.customer_id for draft in drafts] == ["guest"]


def test_sqlite_concurrent_invite_creation_keeps_one_open_draft(tmp_path) -> None:
    path = tmp_path / "concurrent_invites.sqlite3"
    setup_store = SQLiteAgentStore(path)
    game, _ = _create_game(setup_store)
    stores = [SQLiteAgentStore(path) for _ in range(8)]

    def create(index: int) -> str:
        try:
            stores[index % len(stores)].create_invite_drafts(
                game_id=game.game_id,
                invitations=[
                    {
                        "customer_id": "candidate_a",
                        "display_name": "候选人A",
                        "message_text": "七点打吗？",
                    }
                ],
                trace_id=f"trace_concurrent_invite_{index}",
            )
            return "created"
        except ValueError as exc:
            assert "already has an open invitation" in str(exc)
            return "rejected"

    with ThreadPoolExecutor(max_workers=8) as pool:
        outcomes = list(pool.map(create, range(20)))

    assert outcomes.count("created") == 1
    assert outcomes.count("rejected") == 19
    persisted = SQLiteAgentStore(path)
    drafts = [item for item in persisted.invite_drafts.values() if item.game_id == game.game_id]
    assert len(drafts) == 1


@pytest.mark.parametrize("kind", ["memory", "sqlite"])
def test_closing_game_releases_room_inventory(kind: str, tmp_path) -> None:
    import datetime as dt

    store = InMemoryAgentStore() if kind == "memory" else SQLiteAgentStore(tmp_path / "release_room.sqlite3")
    store.configure_rooms(["room_a"])
    game, _ = _create_game(store)
    start_at = dt.datetime.now().astimezone() + dt.timedelta(hours=1)
    end_at = start_at + dt.timedelta(hours=4)
    reservation, _ = store.reserve_room(
        conversation_id=game.conversation_id,
        game_id=game.game_id,
        start_at=start_at,
        end_at=end_at,
        room_id="room_a",
        trace_id="trace_reserve_room",
    )

    store.update_game_status(
        game_id=game.game_id,
        status="cancelled",
        reason="requester_cancelled",
        trace_id="trace_cancel_game",
    )

    availability = store.search_room_availability(start_at=start_at, end_at=end_at)
    assert availability["available_room_ids"] == ["room_a"]
    assert store.room_reservations[reservation.reservation_id].status == "released"


def test_tool_gateway_binds_write_subject_to_authenticated_sender() -> None:
    store = InMemoryAgentStore()
    gateway = ToolGateway(store)

    result = gateway.execute(
        ToolCall(
            name="create_game",
            arguments={
                "organizer_id": "another_customer",
                "organizer_name": "其他人",
                "requirement": {"game_type": "hangzhou_mahjong"},
                "known_players": [{"customer_id": "another_customer", "display_name": "其他人"}],
            },
            reason="attempt cross-customer write",
        ),
        trace_id="trace_subject_auth",
        conversation_id="conversation_a",
        sender_id="customer_a",
        sender_name="客户A",
        step_index=1,
        source_message_id="message_a",
    )

    assert result.called is False
    assert result.allowed is False
    assert "subject mismatch" in str(result.error)
    assert store.games == {}


def test_sqlite_expired_input_processing_lease_is_recoverable(tmp_path) -> None:
    import datetime as dt

    path = tmp_path / "recover_input.sqlite3"
    store = SQLiteAgentStore(path)
    batch, _, _ = store.upsert_pending_input_fragment(
        UserMessage(
            conversation_id="recover_conversation",
            sender_id="recover_sender",
            sender_name="恢复用户",
            text="帮我组个局",
            message_id="recover_message",
        ),
        trace_id="trace_buffer",
        quiet_deadline=dt.datetime.now().astimezone() - dt.timedelta(seconds=1),
    )
    claimed, _ = store.claim_pending_input_batch(
        batch_id=batch.batch_id,
        expected_version=batch.version,
        trace_id="trace_first_worker",
    )
    assert claimed is not None
    stale_at = dt.datetime.now().astimezone() - dt.timedelta(minutes=5)
    claimed.updated_at = stale_at
    with store._lock, store._connection:
        store._save_pending_input_batch(claimed)

    restarted = SQLiteAgentStore(path)
    due = restarted.due_pending_input_batches(at=dt.datetime.now().astimezone())
    assert [item.batch_id for item in due] == [batch.batch_id]
    reclaimed, _ = restarted.claim_pending_input_batch(
        batch_id=batch.batch_id,
        expected_version=batch.version,
        trace_id="trace_recovery_worker",
    )
    assert reclaimed is not None


def test_sqlite_expired_tool_claim_can_be_reclaimed(tmp_path) -> None:
    path = tmp_path / "recover_tool.sqlite3"
    key = "tool:recover"
    store = SQLiteAgentStore(path)
    placeholder = ToolResult(
        name="create_game",
        called=False,
        allowed=True,
        result={"idempotency_status": "claimed"},
        error="in progress",
        idempotency_key=key,
    )
    acquired, _ = store.claim_idempotent_result(key, placeholder)
    assert acquired is True
    with store._lock, store._connection:
        store._connection.execute(
            "UPDATE runtime_idempotency_ledger SET created_at = ? WHERE idempotency_key = ?",
            ("2000-01-01T00:00:00+08:00", key),
        )

    restarted = SQLiteAgentStore(path)
    assert restarted.idempotent_result(key) is None
    reacquired, existing = restarted.claim_idempotent_result(key, placeholder)
    assert reacquired is True
    assert existing is None


def test_sqlite_conversation_version_increment_is_atomic_across_connections(tmp_path) -> None:
    path = tmp_path / "versions.sqlite3"
    stores = [SQLiteAgentStore(path), SQLiteAgentStore(path)]

    def advance(index: int) -> int:
        version, _ = stores[index % 2].advance_conversation_version(
            "same_conversation",
            trace_id=f"trace_version_{index}",
            reason="concurrent_test",
        )
        return version

    with ThreadPoolExecutor(max_workers=8) as pool:
        versions = list(pool.map(advance, range(40)))

    assert sorted(versions) == list(range(1, 41))
    assert SQLiteAgentStore(path).conversation_version("same_conversation") == 40


def test_file_coordination_serializes_same_scope(tmp_path) -> None:
    managers = [FileCoordinationManager(tmp_path / "locks"), FileCoordinationManager(tmp_path / "locks")]
    state = {"inside": 0, "max_inside": 0}

    def critical(index: int) -> None:
        with managers[index % 2].lock("conversation:same"):
            state["inside"] += 1
            state["max_inside"] = max(state["max_inside"], state["inside"])
            import time

            time.sleep(0.005)
            state["inside"] -= 1

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(critical, range(20)))

    assert state["max_inside"] == 1


def test_file_coordination_separates_different_database_namespaces(tmp_path) -> None:
    managers = [
        default_coordination_manager(SQLiteAgentStore(tmp_path / "tenant_a.sqlite3")),
        default_coordination_manager(SQLiteAgentStore(tmp_path / "tenant_b.sqlite3")),
    ]
    barrier = threading.Barrier(2)
    state = {"inside": 0, "max_inside": 0}
    guard = threading.Lock()

    def critical(index: int) -> None:
        barrier.wait()
        with managers[index].lock("conversation:same"):
            with guard:
                state["inside"] += 1
                state["max_inside"] = max(state["max_inside"], state["inside"])
            import time

            time.sleep(0.02)
            with guard:
                state["inside"] -= 1

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(critical, range(2)))

    assert state["max_inside"] == 2


@pytest.mark.parametrize("store_kind", ["memory", "sqlite"])
def test_room_inventory_prevents_overlapping_reservations(store_kind: str, tmp_path) -> None:
    store = InMemoryAgentStore() if store_kind == "memory" else SQLiteAgentStore(tmp_path / "rooms.sqlite3")
    store.configure_rooms(["room_1"])
    first, _ = store.reserve_room(
        conversation_id="conversation_a",
        game_id=None,
        start_at="2026-07-18T14:00:00+08:00",
        end_at="2026-07-18T18:00:00+08:00",
        room_id=None,
        trace_id="trace_room_a",
    )

    availability = store.search_room_availability(
        start_at="2026-07-18T15:00:00+08:00",
        end_at="2026-07-18T17:00:00+08:00",
    )

    assert first.room_id == "room_1"
    assert availability["available_count"] == 0
    with pytest.raises(ValueError, match="no room|unavailable"):
        store.reserve_room(
            conversation_id="conversation_b",
            game_id=None,
            start_at="2026-07-18T15:00:00+08:00",
            end_at="2026-07-18T17:00:00+08:00",
            room_id=None,
            trace_id="trace_room_b",
        )
