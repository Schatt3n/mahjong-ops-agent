"""核对普通私聊已占席位的独立授权、落库和并发边界。"""

from datetime import datetime, timedelta
import json

import pytest

from mahjong_agent_runtime import AgentRuntime, InMemoryAgentStore, SQLiteAgentStore, StaticAgentClient, UserMessage
from mahjong_agent_runtime.domains.game_participants import booked_withdrawal_state
from mahjong_agent_runtime.domains.participation_authorization import ordinary_private_withdrawal
from mahjong_agent_runtime.group_chat.models import ChannelIdentity
from mahjong_agent_runtime.models import InviteStatus, ToolCall, using_clock
from tests.test_agent_runtime import action_json


AT = datetime.fromisoformat("2026-11-25T18:21:30+08:00")
MIXED = "老板 那先别让同桌等我了 我七点赶不上 另外19点30前后有没有合适的局 杭麻 2块3块的"
EXPLICIT = "七点那桌我不去了，撤我那一个位置。"


@pytest.fixture(params=("memory", "sqlite"))
def store(request, tmp_path):
    if request.param == "memory":
        yield InMemoryAgentStore()
    else:
        db = SQLiteAgentStore(tmp_path / "seat.sqlite3")
        try:
            yield db
        finally:
            db._connection.close()


def _table(store, hour: int, *, booked=True, duration_hours=4):
    """已有独立桌主。是否已占席由正式报名事务区别。"""
    organizer = f"host-{hour}"
    game, _ = store.create_game(conversation_id=f"host-private-{hour}", requirement={"game_type": "hangzhou_mahjong", "stake": 1, "start_time_kind": "scheduled",
                     "planned_start_at": AT.replace(hour=hour, minute=0, second=0).isoformat(),
                     "duration_hours": duration_hours}, trace_id="fixture", known_players=[{"customer_id": organizer, "display_name": "桌主"}], registered_by_customer_id=organizer)
    if booked:
        store.join_game(game_id=game.game_id, customer_id="guest", display_name="顾客", trace_id="booked")
    return store.require_game(game.game_id)


def _run(store, game, review, *, text=EXPLICIT, search=False, metadata=None):
    """用正式 Runtime 让固定规划器提出退席，独立客户端只按测试契约返回。"""
    actions = [action_json(objective_status="needs_tool", tool_calls=[{
        "name": "record_candidate_reply", "reason": "处理本人原桌",
        "arguments": {"game_id": game.game_id, "customer_id": "guest", "display_name": "顾客", "status": "declined"},
    }])]
    if search:
        actions.append(action_json(objective_status="needs_tool", tool_calls=[{
            "name": "search_current_games", "reason": "另查实际牌桌",
            "arguments": {"lookup_scope": "personal", "requirement": {"game_type": "hangzhou_mahjong",
                          "stake_range": {"min": 2, "max": 3}}},
        }]))
    actions.append(action_json(objective_status="completed", reply_to_user="收到。"))
    runtime = AgentRuntime(llm_client=StaticAgentClient(actions), store=store, participation_authorization_client=review)
    message = UserMessage("guest-private", "guest", "顾客", text, message_id="current-source", sent_at=AT,
                          metadata=metadata or {})
    result = runtime.handle_user_message(message, trace_id="withdrawal-run")
    trace = runtime.trace_recorder.get_trace("withdrawal-run")
    result_tool = next(tool for tool in result.tool_results if tool.name == "record_candidate_reply")
    return result, result_tool, trace


class _Review:
    """模拟独立判定的许可、拒绝、来源错误或暂不可用。"""

    def __init__(self, mode):
        self.mode = mode
        self.requests = []

    def complete(self, messages, *, trace_id, timeout_seconds):
        evidence = json.loads(messages[-1]["content"])
        self.requests.append(evidence)
        assert trace_id.startswith("withdrawal-run:booked-withdrawal:") and timeout_seconds <= 20
        assert "host-" not in messages[-1]["content"]
        if trace_id.endswith(":veto"):
            assert evidence["proposed_quote"] in evidence["conversation"][-1]["text"]
            if self.mode in {"veto_disagreement", "veto_retain"}:
                return '{"verdict":"retain","quote":null}'
            if self.mode == "veto_unavailable":
                raise TimeoutError("test veto timeout")
            return json.dumps({"verdict": "release", "quote": evidence["proposed_quote"]})
        if self.mode == "transport":
            raise TimeoutError("test reviewer timeout")
        if self.mode == "deny":
            return '{"scope":"unconfirmed","customer_ref":null,"table_ref":null,"quote":null}'
        source = next(row["ref"] for row in evidence["conversation"] if row.get("current"))
        target = evidence["target_table_ref"]
        if self.mode == "old_source":
            source -= 1
        if self.mode == "different_table":
            target = next(table["ref"] for table in evidence["booked_tables"] if table["ref"] != target)
        current_text = evidence["conversation"][-1]["text"]
        quote = (EXPLICIT if self.mode == "invalid_quote" else
                 "先别让同桌等我了" if self.mode == "veto_disagreement" else current_text)
        return json.dumps({"scope": "withdraw", "customer_ref": source, "table_ref": target, "quote": quote})


@pytest.mark.parametrize("mode", ("approve", "deny", "transport", "old_source", "different_table",
                                  "invalid_quote", "veto_disagreement", "veto_unavailable"))
def test_booked_withdrawal_binds_current_source_and_exact_table_even_when_also_searching(store, mode):
    """明确退旧桌以外的场景保留原席，同时允许另查独立条件。"""
    with using_clock(lambda: AT):
        game, other = _table(store, 19), _table(store, 21)
        store.append_assistant_turn("guest-private", "你原来的席位还在，能不能等得另问。", "earlier",
                                   metadata={"delivery_status": "delivered"})
        before = {key: row.to_dict() for key, row in store.games.items()}
        review = _Review(mode)
        text = EXPLICIT if mode == "approve" else MIXED
        result, withdrawal, events = _run(store, game, review, text=text, search=mode != "approve")
        assert len(review.requests) == (2 if mode in {"approve", "veto_disagreement", "veto_unavailable"} else 1)
        request = review.requests[0]
        assert request["conversation"][-1]["text"] == text
        assert len(request["booked_tables"]) == 2
        target = next(row for row in request["booked_tables"] if row["ref"] == request["target_table_ref"])
        assert target["planned_start_at"].startswith("2026-11-25T19:00") and target["seats_to_release"] == 1
        gateway_received = any(event.step == "tool_gateway_received" and event.content["tool_name"] == "record_candidate_reply"
                               for event in events)
        if mode == "approve":
            assert withdrawal.called and withdrawal.allowed and gateway_received
            assert store.require_game(other.game_id).to_dict() == before[other.game_id]
            assert next(item.status for item in store.require_game(game.game_id).participants if item.customer_id == "guest") == "declined"
            return
        assert not withdrawal.called and not withdrawal.allowed and not gateway_received and not withdrawal.state_transitions
        assert withdrawal.result["validation_error"]["code"] == "booked_withdrawal_authorization_required"
        if mode == "veto_disagreement":
            assert any(event.step == "booked_withdrawal_veto_result"
                       and event.content["authorized"] is False for event in events)
        assert {key: row.to_dict() for key, row in store.games.items()} == before
        assert any(tool.name == "search_current_games" and tool.called and tool.allowed for tool in result.tool_results)


@pytest.mark.parametrize(("text", "review_mode", "release"), [
    ("5小时不行啊，这桌我不打了，麻烦把我那个位置撤了。", "approve", True),
    ("不行啊", "veto_retain", False),
], ids=["explicit-withdrawal", "ambiguous-reply"])
def test_fixed_five_hour_table_releases_only_the_customers_own_seat(store, text, review_mode, release):
    """同一张五小时满桌只因明确退席释放本人一席，裸答仍经独立复核保护。"""
    with using_clock(lambda: AT):
        game = _table(store, 19, duration_hours=5)
        for member in ("other-a", "other-b"):
            store.join_game(game_id=game.game_id, customer_id=member, display_name=member, trace_id="fixture")
        store.ensure_game_recruitment_task(game.game_id, trace_id="full-table-fixture")
        store.activate_task_context(conversation_id="guest-private", customer_id="guest", trace_id="original-table",
            activity_at=AT, started_at=AT, reason="恢复原桌私聊", force_new=True, archive_previous=False)
        store.append_assistant_turn("guest-private", "5小时也不行吗", "prior-duration-question",
                                   metadata={"delivery_status": "delivered"})
        before = store.require_game(game.game_id).to_dict()
        assert before["remaining_seats"] == 0 and before["requirement"]["duration_hours"] == 5

        review = _Review(review_mode)
        _, reply, events = _run(store, game, review, text=text)
        checks = [event.content["decision"] for event in events if event.step == "booked_withdrawal_authorization_result"]
        assert len(review.requests) == 2 and review.requests[-1]["proposed_quote"] == text
        prior, = [turn for turn in review.requests[0]["conversation"] if turn["speaker"] == "shop"]
        assert prior["text"] == "5小时也不行吗" and prior["verified_same_table_offer"] is False
        assert [decision["authorized"] for decision in checks] == [release]
        assert reply.called is release and reply.allowed is release

        after = store.require_game(game.game_id).to_dict()
        assert set(store.games) == {game.game_id}
        if not release:
            assert reply.result["validation_error"]["code"] == "booked_withdrawal_authorization_required"
            assert not reply.state_transitions and after == before
            return

        assert reply.result["recorded_status"] == "declined"
        assert after["remaining_seats"] == 1
        assert after["requirement"]["duration_hours"] == before["requirement"]["duration_hours"]
        assert after["planned_start_at"] == before["planned_start_at"] and after["planned_end_at"] == before["planned_end_at"]
        remaining_members = {item["customer_id"]: item for item in after["participants"]}
        assert set(remaining_members) == {item["customer_id"] for item in before["participants"]}
        assert remaining_members["guest"]["status"] == "declined"
        assert all(remaining_members[member["customer_id"]] == member for member in before["participants"]
                   if member["customer_id"] != "guest")


@pytest.mark.parametrize("source", ("private", "group", "group_private_continuation"))
def test_booked_withdrawal_without_verifier_cannot_use_unverified_channel_metadata(store, source):
    """没有持久群来源时，消息路由标签不会让已占席位逃过授权。"""
    with using_clock(lambda: AT):
        game = _table(store, 19)
        before = game.to_dict()
        _, reply, trace = _run(store, game, None, text=MIXED, metadata={"source": source, "is_room": source == "group"})
        assert not reply.called and not reply.allowed
        assert reply.result["validation_error"]["code"] == "booked_withdrawal_authorization_required"
        assert any(event.step == "booked_withdrawal_authorization_unavailable"
                   and event.content["reason"] == "no_client_configured" for event in trace)
        assert store.require_game(game.game_id).to_dict() == before


def test_persisted_group_source_keeps_its_existing_withdrawal_policy(store):
    """豁免只接受实际群消息和同一接收身份，消息原文或范围变化不沿用。"""
    store.upsert_channel_identity(ChannelIdentity(channel="test", external_user_id="external-guest", customer_id="guest",
        public_name="顾客", private_conversation_id="guest-private", can_private_message=True))
    store.record_group_topic_message(channel="test", room_id="room", customer_id="guest", message_id="group-event",
        text=EXPLICIT, sent_at=AT, intent="delegate", public_summary={}, classification={"intent": "delegate"}, idle_seconds=60)
    metadata = {"source": "group_private_continuation", "group_topic_source": {
        "channel": "test", "room_id": "room", "external_user_id": "external-guest"}}
    call = ToolCall("record_candidate_reply", {"game_id": "in-scope", "customer_id": "guest", "status": "declined"})
    trusted = UserMessage("guest-private", "guest", "顾客", EXPLICIT, message_id="group-event", sent_at=AT, metadata=metadata)
    assert not ordinary_private_withdrawal(store, call, trusted)
    trusted.text = MIXED
    assert ordinary_private_withdrawal(store, call, trusted)


def test_booked_withdrawal_first_verdict_cannot_extend_the_shared_review_window(store, monkeypatch):
    """第一份肯定结论用尽时限后，不单独重置第二次请求的时间。"""
    ticks = iter((1.0, 1.0, 21.0))
    monkeypatch.setattr("mahjong_agent_runtime.domains.participation_authorization.monotonic", lambda: next(ticks))
    with using_clock(lambda: AT):
        game = _table(store, 19)
        before = game.to_dict()
        reviewer = _Review("approve")
        _, reply, trace = _run(store, game, reviewer)
        assert not reply.called and not reply.allowed and len(reviewer.requests) == 1
        assert any(event.step == "booked_withdrawal_veto_unavailable"
                   and event.content["reason"] == "shared_timeout_exhausted" for event in trace)
        assert store.require_game(game.game_id).to_dict() == before


@pytest.mark.parametrize("change", ("time", "seat_count", "version", "withdrawal_source_recalled", "newly_booked",
                                    "same_clock_rebook", None))
def test_booked_withdrawal_revalidates_claim_under_the_store_write_lock(store, monkeypatch, change):
    """核验后改期、换来源或新占席不允许撤旧座，普通未报名的拒邀延续原处理。"""
    with using_clock(lambda: AT):
        game = _table(store, 19, booked=change not in {"newly_booked", None})
        invite, = store.create_invite_drafts(game_id=game.game_id, invitations=[{
            "customer_id": "guest", "display_name": "顾客", "message_text": "今晚七点杭麻能来吗？",
        }], trace_id="invite")[0]
        store.update_invite_delivery_status(draft_id=invite.draft_id, status=InviteStatus.SENT,
                                            reason="送达本人", trace_id="invite-delivered")
        original_claim = type(store).claim_idempotent_result
        mutated = False

        def mutate_after_gateway(current_store, key, pending, **kwargs):
            """网关认可来源后、真正业务写入前模拟另一已授权事务。"""
            nonlocal mutated
            if current_store is store and pending.name == "record_candidate_reply" and not mutated:
                mutated = True
                if change == "time":
                    store.update_game_requirement(game_id=game.game_id,
                        requirement_patch={"planned_start_at": (game.planned_start_at + timedelta(minutes=30)).isoformat()},
                        reason="并发改期", trace_id="changed")
                elif change == "seat_count":
                    store.record_candidate_reply(game_id=game.game_id, customer_id="guest", display_name="顾客",
                                                 status="confirmed", seat_count=2, trace_id="increased-seats")
                elif change == "version":
                    store.advance_conversation_version("guest-private", trace_id="changed-version", reason="新来话")
                elif change == "withdrawal_source_recalled":
                    store.invalidate_message_context("guest-private", "guest", "current-source", trace_id="recalled")
                elif change == "newly_booked":
                    store.join_game(game_id=game.game_id, customer_id="guest", display_name="顾客", trace_id="newly-booked")
                elif change == "same_clock_rebook":
                    original = store.require_game(game.game_id)
                    seat = next(item for item in original.participants if item.customer_id == "guest")
                    original_state = booked_withdrawal_state(original, seat)
                    revision = store.game_participation_revision(game.game_id, "guest")
                    store.record_candidate_reply(game_id=game.game_id, customer_id="guest", display_name="顾客",
                                                 status="declined", trace_id="release-old")
                    store.join_game(game_id=game.game_id, customer_id="guest", display_name="顾客", trace_id="rebook-now")
                    reopened = store.require_game(game.game_id)
                    new_seat = next(item for item in reopened.participants if item.customer_id == "guest")
                    assert booked_withdrawal_state(reopened, new_seat) == original_state
                    assert store.game_participation_revision(game.game_id, "guest") > revision
            return original_claim(current_store, key, pending, **kwargs)

        monkeypatch.setattr(type(store), "claim_idempotent_result", mutate_after_gateway)
        review = _Review("approve")
        _, withdrawal, _ = _run(store, game, review)
        assert mutated
        assert len(review.requests) == (0 if change in {"newly_booked", None} else 2)
        if change is None:
            assert withdrawal.called and withdrawal.allowed
            assert store.invite_drafts[invite.draft_id].status == InviteStatus.DECLINED
        else:
            assert not withdrawal.called and not withdrawal.allowed and not withdrawal.state_transitions
            assert withdrawal.result["validation_error"]["code"] == "booked_withdrawal_scope_changed"
            expected_invite = (InviteStatus.CONFIRMED if change in {"newly_booked", "seat_count", "same_clock_rebook"}
                               else InviteStatus.SENT)
            assert store.invite_drafts[invite.draft_id].status == expected_invite
            guest = next(item for item in store.require_game(game.game_id).participants if item.customer_id == "guest")
            assert guest.status in {"joined", "confirmed"}
            assert guest.seat_count == (2 if change == "seat_count" else 1)


def test_booked_withdrawal_revision_ignores_unrelated_games(store):
    """另一桌写入不使本桌授权失效，SQLite 读取使用当前 schema 的目标索引。"""
    with using_clock(lambda: AT):
        game = _table(store, 19)
        revision = store.game_participation_revision(game.game_id, "guest")
        _table(store, 21)
        assert revision > 0 and store.game_participation_revision(game.game_id, "guest") == revision
        if isinstance(store, SQLiteAgentStore):
            plan = store._connection.execute(
                "EXPLAIN QUERY PLAN SELECT id FROM runtime_state_transitions "
                "WHERE entity_type = ? AND entity_id = ? ORDER BY id DESC LIMIT 1",
                ("game", game.game_id),
            ).fetchall()
            assert any("idx_runtime_state_transitions_entity_latest" in row["detail"] for row in plan)
