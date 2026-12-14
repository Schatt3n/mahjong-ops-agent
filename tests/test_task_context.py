from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

import pytest

from mahjong_agent_runtime.customer_visible_review import build_reply_self_review_payload
from mahjong_agent_runtime.domains.context_builders import AgentContextBuilder
from mahjong_agent_runtime.models import (
    AgentAction,
    ConversationRole,
    ConversationTurn,
    CustomerProfile,
    CustomerRelationship,
    QuotedMessageRef,
    UserMessage,
    now,
    using_clock,
)
from mahjong_agent_runtime.stores.memory import InMemoryAgentStore
from mahjong_agent_runtime.stores.sqlite import SQLiteAgentStore
from mahjong_agent_runtime.task_context import TaskContextManager
from mahjong_agent_runtime.domains.tools import ToolGateway


def seed_finished_morning_task(store, *, conversation_id: str, customer_id: str):
    morning = now() - timedelta(hours=8)
    manager = TaskContextManager(store)
    first = manager.prepare(
        UserMessage(
            conversation_id=conversation_id,
            sender_id=customer_id,
            sender_name="A",
            text="上午十点0.5无烟，帮我组一个",
            sent_at=morning,
        ),
        trace_id="trace_morning_context",
    )
    store.append_user_turn(
        UserMessage(
            conversation_id=conversation_id,
            sender_id=customer_id,
            sender_name="A",
            text="上午十点0.5无烟，帮我组一个",
            sent_at=morning,
        ),
        "trace_morning_user",
    )
    store.append_assistant_turn(conversation_id, "好，我帮你问问。", "trace_morning_reply")
    store.upsert_conversation_checkpoint(
        conversation_id=conversation_id,
        summary="上午十点0.5无烟局正在组。",
        facts={"start_time": "10:00", "stake": "0.5", "smoke_preference": "no_smoke"},
        open_questions=[],
        trace_id="trace_morning_checkpoint",
    )
    memory, _ = store.record_task_memory(
        conversation_id=conversation_id,
        customer_id=customer_id,
        memory_type="requirement",
        field="smoke_preference",
        value="no_smoke",
        evidence="这次无烟",
        confidence=0.99,
        trace_id="trace_morning_memory",
    )
    game, _ = store.create_game(conversation_id=conversation_id, requirement={"game_type": "hangzhou_mahjong", "stake": "0.5", "start_time": "10:00"}, trace_id="trace_morning_game", known_players=[{"customer_id": customer_id, "display_name": "A"}], registered_by_customer_id=customer_id)
    store.update_game_status(
        game_id=game.game_id,
        status="inviting",
        reason="started_inviting",
        trace_id="trace_morning_inviting",
    )
    store.update_game_status(
        game_id=game.game_id,
        status="finished",
        reason="morning_game_completed",
        trace_id="trace_morning_finished",
    )
    return first.context, memory, game


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_finished_morning_task_is_excluded_from_afternoon_context(tmp_path: Path, backend: str) -> None:
    store = (
        InMemoryAgentStore()
        if backend == "memory"
        else SQLiteAgentStore(tmp_path / "task_context.sqlite3")
    )
    conversation_id = "wechat:A"
    customer_id = "A"
    store.upsert_customer(
        CustomerProfile(
            customer_id=customer_id,
            display_name="A",
            preferred_games=["hangzhou_mahjong"],
            preferred_stakes=["0.5"],
        )
    )
    store.upsert_customer_relationship(
        CustomerRelationship(
            customer_a_id=customer_id,
            customer_b_id="long_term_avoid",
            avoid_playing=True,
            notes="已审核的长期关系约束",
        )
    )
    morning_context, morning_memory, old_game = seed_finished_morning_task(
        store,
        conversation_id=conversation_id,
        customer_id=customer_id,
    )

    afternoon_message = UserMessage(
        conversation_id=conversation_id,
        sender_id=customer_id,
        sender_name="A",
        text="下午再帮我组一场",
        sent_at=now() + timedelta(hours=1),
    )
    prepared = TaskContextManager(store).prepare(afternoon_message, trace_id="trace_afternoon_context")
    store.append_user_turn(afternoon_message, "trace_afternoon_user")
    built = AgentContextBuilder(store, ToolGateway(store)).build(
        afternoon_message,
        trace_id="trace_afternoon_user",
    )

    assert prepared.reset_applied is True
    assert prepared.reason == "previous_related_game_terminal"
    assert prepared.context.task_context_id != morning_context.task_context_id
    assert store.task_contexts[morning_context.task_context_id].status == "closed"
    assert store.task_memories[morning_memory.memory_id].status == "archived"
    assert [item["content"] for item in built.payload["recent_conversation"]] == ["下午再帮我组一场"]
    assert built.payload["conversation_checkpoint"] is None
    assert built.payload["task_memories"] == []
    assert built.payload["recent_own_closed_games"][0]["game_id"] == old_game.game_id
    assert "旧结果不沿用" in built.payload["historical_game_status_contract"]
    assert built.payload["active_game_visible_summaries"] == []
    assert built.payload["sender_active_game_memberships"] == []
    assert built.payload["active_games"] == []
    assert built.payload["task_context_window"]["task_context_id"] == prepared.context.task_context_id
    assert built.payload["sender_profile"]["preferred_stakes"] == ["0.5"]
    assert store.relationship_between(customer_id, "long_term_avoid").avoid_playing is True
    assert built.audit["omitted_before_task_context"] >= 2
    assert built.audit["checkpoint_excluded_by_task_context"] is True


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_expiration_at_new_task_boundary_does_not_reset_followup(tmp_path: Path, backend: str) -> None:
    """首条来话触发旧局到期只旋转一次任务，续句仍能看到首条来话。"""
    store = InMemoryAgentStore() if backend == "memory" else SQLiteAgentStore(tmp_path / "expiration.sqlite3")
    manager = TaskContextManager(store)
    time = now().replace(hour=19, minute=7, second=0, microsecond=0)
    def inbound(message_id, text, sent_at):
        return UserMessage(conversation_id="private:a", sender_id="a", sender_name="顾客",
                           message_id=message_id, text=text, sent_at=sent_at)

    earlier = inbound("yesterday", "昨晚那桌给我组一下", time)
    with using_clock(lambda: earlier.sent_at):
        day_one = manager.prepare(earlier, trace_id="day-one")
        store.append_user_turn(earlier, "day-one")
        game, _ = store.create_game(conversation_id=earlier.conversation_id, requirement={"start_time_kind": "asap_when_full"}, trace_id="day-one-game", known_players=[{"customer_id": earlier.sender_id, "display_name": earlier.sender_name}], registered_by_customer_id=earlier.sender_id)

    opening = inbound("opening", "上午下午都行", time + timedelta(hours=14))
    with using_clock(lambda: opening.sent_at):
        day_two = manager.prepare(opening, trace_id="day-two")
        store.append_user_turn(opening, "day-two")
        assert store.require_game(game.game_id).updated_at == day_two.context.started_at == opening.sent_at
    assert day_two.reason == "previous_related_game_terminal"
    assert day_two.context.task_context_id != day_one.context.task_context_id

    followup = inbound("followup", "我九点半前能到", opening.sent_at + timedelta(minutes=2))
    with using_clock(lambda: followup.sent_at):
        continued = manager.prepare(followup, trace_id="followup")
        store.append_user_turn(followup, "followup")
        built = AgentContextBuilder(store, ToolGateway(store)).build(followup, trace_id="followup")
    assert not continued.reset_applied
    assert continued.context.task_context_id == day_two.context.task_context_id
    assert [turn["content"] for turn in built.payload["recent_conversation"]] == [opening.text, followup.text]


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_historical_game_status_supports_original_private_progress_without_active_inventory(tmp_path: Path, backend: str) -> None:
    store = InMemoryAgentStore() if backend == "memory" else SQLiteAgentStore(tmp_path / "historical-progress.sqlite3")
    manager = TaskContextManager(store)
    earlier = now().replace(hour=19, minute=0, second=0, microsecond=0)
    conversation_id = "private:organizer"
    with using_clock(lambda: earlier):
        source = UserMessage(conversation_id, "organizer", "顾客", "晚上帮我组一桌", message_id="start", sent_at=earlier)
        manager.prepare(source, trace_id="create")
        store.append_user_turn(source, "create")
        game, _ = store.create_game(conversation_id=conversation_id, requirement={"game_type": "sichuan_mahjong", "stake": "1", "smoke_preference": "no_smoking",
                         "start_time_kind": "asap_when_full", "internal_note": "私下备注"}, trace_id="create", known_players=[{"customer_id": "organizer", "display_name": "不公开的备注"}, *([{"customer_id": "other", "display_name": "不应披露的人名"}])], registered_by_customer_id="organizer")
    next_day = earlier + timedelta(hours=16)
    messages = [
        UserMessage(conversation_id, "organizer", "顾客", "昨天那桌凑起来了吗", message_id="first", sent_at=next_day),
        UserMessage(conversation_id, "organizer", "顾客", "就是我自己找你组的", message_id="followup",
                    sent_at=next_day + timedelta(minutes=2)),
    ]
    for message in messages:
        with using_clock(lambda: message.sent_at):
            manager.prepare(message, trace_id=message.message_id)
            store.append_user_turn(message, message.message_id)
            built = AgentContextBuilder(store, ToolGateway(store)).build(message, trace_id=message.message_id)
            assert store.search_current_games({"game_type": "sichuan_mahjong"}) == []
        closed, = built.payload["recent_own_closed_games"]
        assert (closed["game_id"], closed["status"], closed["closed_reason"]) == (
            game.game_id, "cancelled", "expired_without_full_table",
        )
        assert closed["public_requirement"]["game_type"] == "sichuan_mahjong"
        assert closed["public_requirement"]["smoke_preference"] == "no_smoking"
        assert not {"needed_seats", "seat_format", "known_player_count", "internal_note"} & closed["public_requirement"].keys()
        assert "不应披露的人名" not in json.dumps(closed, ensure_ascii=False)
        assert built.payload["active_games"] == []
        review = build_reply_self_review_payload(
            message=message, action=AgentAction(goal="回答昨日牌局", objective_status="completed",
                                                reasoning_summary="", reply_to_user="昨天那桌没凑齐，已经结束了。"),
            review_items=[{"recipient_id": "organizer", "text": "昨天那桌没凑齐，已经结束了。"}],
            context_payload=built.payload, review_scope="reply_to_user",
        )
        assert review["recent_own_closed_games"] == [closed]


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_historical_game_status_is_private_and_bound_to_same_organizer_and_conversation(tmp_path: Path, backend: str) -> None:
    store = InMemoryAgentStore() if backend == "memory" else SQLiteAgentStore(tmp_path / "historical-scope.sqlite3")
    earlier = now() - timedelta(hours=13)
    with using_clock(lambda: earlier):
        game, _ = store.create_game(conversation_id="private:first", requirement={"game_type": "sichuan_mahjong", "start_time_kind": "asap_when_full"}, trace_id="create", known_players=[{"customer_id": "first", "display_name": "顾客"}, *([{"customer_id": "second", "display_name": "同桌"}])], registered_by_customer_id="first")
    at = earlier + timedelta(hours=14)
    builder = AgentContextBuilder(store, ToolGateway(store))
    scenarios = [
        ("private:first", "second", {}),
        ("private:other", "first", {}),
        ("private:first", "first", {"source": "group"}),
        ("private:first", "first", {"source": "group", "room_id": "room"}),
        ("private:first", "first", {"internal_event": True}),
    ]
    for conversation_id, sender, metadata in scenarios:
        message = UserMessage(conversation_id, sender, "顾客", "昨天那桌呢", sent_at=at, metadata=metadata)
        with using_clock(lambda: at):
            built = builder.build(message, trace_id="check-scope")
        assert "recent_own_closed_games" not in built.payload
        assert "historical_game_status_contract" not in built.payload
    assert store.require_game(game.game_id).closed_reason == "expired_without_full_table"
    private = UserMessage("private:first", "first", "顾客", "昨天那桌呢", sent_at=at)
    with using_clock(lambda: at):
        built = builder.build(private, trace_id="check-review-scope")
    review = build_reply_self_review_payload(
        message=private, action=AgentAction(goal="回答当前来话", objective_status="completed",
                                            reasoning_summary="", reply_to_user="你好"),
        review_items=[{"recipient_id": "second", "text": "你好"}],
        context_payload=built.payload, review_scope="reply_to_user",
    )
    assert "recent_own_closed_games" not in review


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("proxy", [True, False], ids=["proxy", "requester_withdrew"])
def test_original_private_history_stays_with_request_after_seat_changes(tmp_path, backend, proxy):
    """本人接管或原客退席后，席位登记变化不能把原私聊的历史查看权交给同桌。"""
    path = tmp_path / "closed-request.sqlite3"
    store = InMemoryAgentStore() if backend == "memory" else SQLiteAgentStore(path)
    request = UserMessage("dm:a", "a", "阿甲", "替阿乙约一桌" if proxy else "我跟阿乙约一桌")
    original = TaskContextManager(store).prepare(request, trace_id="request").context
    store.append_user_turn(request, "request")
    players = [{"customer_id": "b", "display_name": "阿乙"}]
    if not proxy:
        players.insert(0, {"customer_id": "a", "display_name": "阿甲"})
    game, _ = store.create_game(
        conversation_id=request.conversation_id, registered_by_customer_id=request.sender_id,
        requirement={"game_type": "sichuan_mahjong", "start_time_kind": "asap_when_full"},
        known_players=players, trace_id="request",
    )
    store.record_candidate_reply(game_id=game.game_id, customer_id="b", display_name="阿乙",
        status="confirmed", seat_count=1, trace_id="takeover")
    if not proxy:
        store.record_candidate_reply(game_id=game.game_id, customer_id="a", display_name="阿甲",
            status="declined", seat_count=1, trace_id="withdraw")
    store.update_game_status(game_id=game.game_id, status="cancelled", reason="营业结束", trace_id="close")
    if backend == "sqlite":
        store._connection.close()
        store = SQLiteAgentStore(path)

    saved = store.require_game(game.game_id)
    assert saved.creation_task_context_id == original.task_context_id
    assert "creation_task_context_id" not in saved.to_dict()
    builder = AgentContextBuilder(store, ToolGateway(store))
    for channel, sender in [("dm:a", "b"), ("dm:b", "b"), ("dm:b", "a")]:
        other = UserMessage(channel, sender, "顾客", "前面那桌怎么样了")
        assert "recent_own_closed_games" not in builder.build(other, trace_id="other").payload
    follow_up = UserMessage("dm:a", "a", "阿甲", "前面那桌怎么样了")
    TaskContextManager(store).prepare(follow_up, trace_id="follow-up")
    closed, = builder.build(follow_up, trace_id="follow-up").payload["recent_own_closed_games"]
    assert closed["game_id"] == game.game_id and closed["status"] == "cancelled"
    assert "阿乙" not in str(closed)


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("with_task", [True, False])
def test_same_conversation_seat_does_not_grant_private_request_projection(tmp_path, backend, with_task):
    """同桌即使使用原会话标识也只读公开桌况，不能获取原委托人的内部名单及第三人草稿。"""
    from mahjong_agent_runtime import ContextSummaryManager, StaticAgentClient
    from mahjong_agent_runtime.domains.context_builders import build_game_context

    store = InMemoryAgentStore() if backend == "memory" else SQLiteAgentStore(tmp_path / "private-projection.sqlite3")
    request = UserMessage("dm:a", "a", "阿甲", "我和阿乙约一桌")
    if with_task:
        TaskContextManager(store).prepare(request, trace_id="create")
    store.append_user_turn(request, "create")
    game, _ = store.create_game(
        conversation_id="dm:a", registered_by_customer_id="a", trace_id="create",
        requirement={"game_type": "sichuan_mahjong", "start_time_kind": "asap_when_full"},
        known_players=[{"customer_id": "a", "display_name": "阿甲"}, {"customer_id": "b", "display_name": "阿乙"}],
    )
    store.create_invite_drafts(game_id=game.game_id, trace_id="invite", invitations=[
        {"customer_id": "c", "display_name": "阿丙", "message_text": "来打吗？"},
    ])
    summaries = ContextSummaryManager(store=store, llm_client=StaticAgentClient([]))
    own = summaries._build_summary_payload("dm:a")
    assert own["active_games"][0]["participants"] and own["invite_drafts"][0]["customer_id"] == "c"
    other, _ = store.activate_task_context(
        conversation_id="dm:a", customer_id="b", trace_id="other", activity_at=now(), started_at=now(),
        reason="new_goal", force_new=True, archive_previous=False,
    )
    other_context = build_game_context(store, conversation_id="dm:a", sender_id="b")
    summary = summaries._build_summary_payload("dm:a", task_context_id=other.task_context_id)
    for item in (other_context.model_contexts[0], summary["active_games"][0]):
        assert item["game_id"] == game.game_id and item["seat_summary"]["remaining_seats"] == 2
        assert "participants" not in item and "parties" not in item
    assert summary["invite_drafts"] == []
    if not with_task:
        store.update_game_status(game_id=game.game_id, status="cancelled", reason="营业结束", trace_id="close")
        followup = UserMessage("dm:a", "a", "阿甲", "前面那桌怎么样了")
        TaskContextManager(store).prepare(followup, trace_id="later")
        built = AgentContextBuilder(store, ToolGateway(store)).build(followup, trace_id="later")
        assert "recent_own_closed_games" not in built.payload


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_agent_wechat_owner_dialogue_supplies_context_after_task_reset(tmp_path: Path, backend: str) -> None:
    store = (
        InMemoryAgentStore()
        if backend == "memory"
        else SQLiteAgentStore(tmp_path / "owner_dialogue.sqlite3")
    )
    manager = TaskContextManager(store, idle_reset_seconds=60)
    builder = AgentContextBuilder(store, ToolGateway(store))
    conversation_id = "wechaty:contact:customer"
    message_time = now()
    earlier = UserMessage(
        conversation_id=conversation_id,
        sender_id="customer",
        sender_name="客户",
        message_id="earlier-customer",
        text="我今天最晚能几点到？",
        sent_at=message_time - timedelta(minutes=3),
        metadata={"channel": "agent-wechat", "is_room": False},
    )
    old_task = manager.prepare(earlier, trace_id="earlier").context
    store.append_user_turn(earlier, "earlier")
    owner_reply = ConversationTurn(
        role=ConversationRole.ASSISTANT,
        content="八点前到都可以。",
        sender_name="老板",
        trace_id="owner",
        occurred_at=message_time - timedelta(seconds=30),
        metadata={
            "channel": "agent-wechat", "reply_author": "owner", "delivery_status": "delivered",
            "source_message_id": "phone-reply", "owner_reply_recorded_at": message_time.isoformat(),
        },
    )
    store.record_owner_reply(conversation_id, customer_id=earlier.sender_id, turn=owner_reply)
    store.append_assistant_turn(conversation_id, "未发送的旧回复", "draft")
    followup = UserMessage(
        conversation_id=conversation_id,
        sender_id=earlier.sender_id,
        sender_name=earlier.sender_name,
        message_id="next-customer",
        text="那我晚些到可以吗？",
        sent_at=message_time,
        metadata=earlier.metadata,
    )
    new_task = manager.prepare(followup, trace_id="next").context
    store.append_user_turn(followup, "next")
    assert new_task.task_context_id != old_task.task_context_id

    payload = json.loads(builder.build(followup, trace_id="next").messages[-1]["content"])
    assert [item["content"] for item in payload["recent_conversation"]] == [followup.text]
    assert payload["owner_conversation_context"]["turns"] == [
        {"speaker": "customer", "text": earlier.text, "sent_at": earlier.sent_at.isoformat()},
        {"speaker": "owner", "text": owner_reply.content, "sent_at": owner_reply.occurred_at.isoformat()},
    ]
    assert payload["conversation_checkpoint"] is None
    assert payload["explicit_task_facts"]["candidates"] == {}

    action = AgentAction(
        goal="接续老板与客户的私聊",
        objective_status="completed",
        reasoning_summary="参考双方前文",
        reply_to_user="刚才聊的是八点前到。",
    )
    for recipient, channel, expected in [
        (followup.sender_id, "direct", True),
        ("other_customer", "direct", False),
        (followup.sender_id, "group", False),
    ]:
        review = build_reply_self_review_payload(
            message=followup,
            action=action,
            review_items=[{
                "item_id": "reply_to_user", "recipient_id": recipient, "channel": channel,
                "text": action.reply_to_user,
            }],
            context_payload=payload,
            review_scope="reply_to_user",
        )
        assert ("owner_conversation_context" in review) is expected
        if expected:
            assert review["owner_conversation_context"] == payload["owner_conversation_context"]

    for other_id, other_sender, is_room in [
        ("wechaty:contact:other_customer", "other_customer", False),
        (conversation_id, followup.sender_id, True),
        ("wechaty:room:restaurant@chatroom", "customer", True),
    ]:
        other = UserMessage(
            conversation_id=other_id,
            sender_id=other_sender,
            sender_name="客户",
            text=followup.text,
            sent_at=message_time,
            metadata={"channel": "agent-wechat", "is_room": is_room},
        )
        assert not builder.build(other, trace_id="other").payload.get("owner_conversation_context")


def test_active_game_keeps_context_even_after_long_idle_gap() -> None:
    store = InMemoryAgentStore()
    manager = TaskContextManager(store, idle_reset_seconds=60)
    morning = now() - timedelta(hours=3)
    morning_message = UserMessage(
        conversation_id="active_game_chat",
        sender_id="A",
        sender_name="A",
        text="晚上七点帮我组一个",
        sent_at=morning,
    )
    first = manager.prepare(morning_message, trace_id="trace_active_morning")
    store.append_user_turn(morning_message, "trace_active_morning")
    store.create_game(conversation_id="active_game_chat", requirement={"game_type": "hangzhou_mahjong", "stake": "0.5", "start_time": "19:00"}, trace_id="trace_active_game", known_players=[{"customer_id": "A", "display_name": "A"}], registered_by_customer_id="A")

    later_message = UserMessage(
        conversation_id="active_game_chat",
        sender_id="A",
        sender_name="A",
        text="现在几个人了",
        sent_at=now(),
    )
    later = manager.prepare(later_message, trace_id="trace_active_later")

    assert later.reset_applied is False
    assert later.context.task_context_id == first.context.task_context_id
    assert later.reason == "continue_current_task"


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_future_appointment_recovers_task_history_after_global_window_is_crowded(
    tmp_path: Path,
    backend: str,
) -> None:
    store = (
        InMemoryAgentStore()
        if backend == "memory"
        else SQLiteAgentStore(tmp_path / "future_task_history.sqlite3")
    )
    manager = TaskContextManager(store, idle_reset_seconds=60)
    created_at = now() - timedelta(hours=6)
    appointment = UserMessage(
        conversation_id="future_task_history",
        sender_id="A",
        sender_name="A",
        text="明天晚上七点0.5无烟，帮我约一桌",
        message_id="msg_future_appointment",
        sent_at=created_at,
    )
    prepared = manager.prepare(appointment, trace_id="trace_future_appointment")
    store.append_user_turn(appointment, "trace_future_appointment")
    start_at = now() + timedelta(days=1)
    game, _ = store.create_game(conversation_id=appointment.conversation_id, requirement={
            "game_type": "hangzhou_mahjong",
            "stake": "0.5",
            "smoke_preference": "no_smoking",
            "start_time_kind": "scheduled",
            "planned_start_at": start_at.isoformat(),
            "duration_hours": 4,
        }, trace_id="trace_future_game", known_players=[{"customer_id": "A", "display_name": "A"}], registered_by_customer_id="A")

    # 活跃群聊很容易把原始预约挤出会话最近 60 轮；
    # 这些无关消息不能抹除任务证据。
    for index in range(75):
        store.append_turn(
            appointment.conversation_id,
            ConversationTurn(
                role=ConversationRole.USER,
                content=f"其他用户消息 {index}",
                trace_id=f"trace_noise_{index}",
                sender_id=f"noise_{index}",
                metadata={"task_context_id": f"noise_task_{index}"},
                occurred_at=created_at + timedelta(minutes=index + 1),
            ),
        )

    follow_up = UserMessage(
        conversation_id=appointment.conversation_id,
        sender_id="A",
        sender_name="A",
        text="明天那个局现在什么情况",
        message_id="msg_future_follow_up",
        sent_at=now(),
    )
    later = manager.prepare(follow_up, trace_id="trace_future_follow_up")
    store.append_user_turn(follow_up, "trace_future_follow_up")
    built = AgentContextBuilder(store, ToolGateway(store)).build(
        follow_up,
        trace_id="trace_future_follow_up",
    )

    assert later.context.task_context_id == prepared.context.task_context_id
    assert [item["content"] for item in built.payload["recent_conversation"]] == [
        "明天晚上七点0.5无烟，帮我约一桌",
        "明天那个局现在什么情况",
    ]
    scheduled = store.scheduled_task_for_game(game.game_id)
    assert scheduled is not None
    assert scheduled.payload["task_context_id"] == prepared.context.task_context_id


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_quoted_old_message_recovers_only_its_task_checkpoint_or_raw_context(
    tmp_path: Path,
    backend: str,
) -> None:
    store = (
        InMemoryAgentStore()
        if backend == "memory"
        else SQLiteAgentStore(tmp_path / "quoted_task_history.sqlite3")
    )
    manager = TaskContextManager(store, idle_reset_seconds=60)
    old_time = now() - timedelta(hours=8)
    old_message = UserMessage(
        conversation_id="quoted_task_history",
        sender_id="A",
        sender_name="A",
        text="上午十点0.5无烟，帮我组一个",
        message_id="msg_old_task_source",
        sent_at=old_time,
    )
    old_task = manager.prepare(old_message, trace_id="trace_old_task")
    store.append_user_turn(old_message, "trace_old_task")
    store.upsert_conversation_checkpoint(
        conversation_id=old_message.conversation_id,
        summary="上午任务：十点0.5无烟。",
        facts={"start_time": "10:00", "stake": "0.5", "smoke_preference": "no_smoking"},
        open_questions=[],
        trace_id="trace_old_checkpoint",
    )

    new_message = UserMessage(
        conversation_id=old_message.conversation_id,
        sender_id="A",
        sender_name="A",
        text="下午帮我约一块的",
        message_id="msg_new_task",
        sent_at=now() - timedelta(hours=1),
    )
    new_task = manager.prepare(new_message, trace_id="trace_new_task")
    store.append_user_turn(new_message, "trace_new_task")
    assert new_task.context.task_context_id != old_task.context.task_context_id

    quoted_follow_up = UserMessage(
        conversation_id=old_message.conversation_id,
        sender_id="A",
        sender_name="A",
        text="还是按这条来",
        message_id="msg_quote_old_task",
        quoted_message=QuotedMessageRef(message_id=old_message.message_id, text=""),
        sent_at=now(),
    )
    manager.prepare(quoted_follow_up, trace_id="trace_quote_old_task")
    store.append_user_turn(quoted_follow_up, "trace_quote_old_task")
    built = AgentContextBuilder(store, ToolGateway(store)).build(
        quoted_follow_up,
        trace_id="trace_quote_old_task",
    )

    assert "上午十点0.5无烟，帮我组一个" not in [
        item["content"] for item in built.payload["recent_conversation"]
    ]
    recovered = built.payload["recovered_task_contexts"]
    assert len(recovered) == 1
    assert recovered[0]["task_context_id"] == old_task.context.task_context_id
    assert recovered[0]["sources"] == ["quoted_message"]
    assert recovered[0]["source_turn"]["content"] == old_message.text
    assert recovered[0]["evidence_mode"] in {"checkpoint", "raw_task_turns"}
    assert recovered[0]["checkpoint"] is not None or recovered[0]["recent_task_turns"]


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_cross_conversation_quote_cannot_restore_private_task_history(tmp_path: Path, backend: str) -> None:
    store = (
        InMemoryAgentStore()
        if backend == "memory"
        else SQLiteAgentStore(tmp_path / "cross_conversation_quote.sqlite3")
    )
    manager = TaskContextManager(store)
    private_message = UserMessage(
        conversation_id="private:A",
        sender_id="A",
        sender_name="A",
        text="我不和C打",
        message_id="msg_private_constraint",
    )
    manager.prepare(private_message, trace_id="trace_private_constraint")
    store.append_user_turn(private_message, "trace_private_constraint")

    group_message = UserMessage(
        conversation_id="group:public",
        sender_id="B",
        sender_name="B",
        text="按这条来",
        quoted_message=QuotedMessageRef(
            message_id=private_message.message_id,
            conversation_id=private_message.conversation_id,
            text="",
        ),
    )
    manager.prepare(group_message, trace_id="trace_cross_conversation_quote")
    store.append_user_turn(group_message, "trace_cross_conversation_quote")
    built = AgentContextBuilder(store, ToolGateway(store)).build(
        group_message,
        trace_id="trace_cross_conversation_quote",
    )

    assert built.payload["recovered_task_contexts"] == []


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_scheduled_future_task_recovers_original_context_after_another_task_becomes_current(
    tmp_path: Path,
    backend: str,
) -> None:
    store = (
        InMemoryAgentStore()
        if backend == "memory"
        else SQLiteAgentStore(tmp_path / "scheduled_task_recovery.sqlite3")
    )
    manager = TaskContextManager(store)
    appointment = UserMessage(
        conversation_id="scheduled_task_recovery",
        sender_id="A",
        sender_name="A",
        text="明天晚上七点0.5无烟，帮我约一桌",
        message_id="msg_scheduled_source",
    )
    original = manager.prepare(appointment, trace_id="trace_scheduled_source")
    store.append_user_turn(appointment, "trace_scheduled_source")
    game, _ = store.create_game(conversation_id=appointment.conversation_id, requirement={
            "game_type": "hangzhou_mahjong",
            "stake": "0.5",
            "smoke_preference": "no_smoking",
            "start_time_kind": "scheduled",
            "planned_start_at": (now() + timedelta(days=1)).isoformat(),
            "duration_hours": 4,
        }, trace_id="trace_scheduled_game", known_players=[{"customer_id": "A", "display_name": "A"}], registered_by_customer_id="A")
    scheduled = store.scheduled_task_for_game(game.game_id)
    assert scheduled is not None

    replacement, _ = store.activate_task_context(
        conversation_id=appointment.conversation_id,
        customer_id="A",
        trace_id="trace_replacement_task",
        activity_at=now(),
        started_at=now(),
        reason="test_newer_task",
        force_new=True,
        archive_previous=False,
    )
    assert replacement.task_context_id != original.context.task_context_id

    wake_up = UserMessage(
        conversation_id=appointment.conversation_id,
        sender_id="A",
        sender_name="A",
        text="预约局进入招募窗口",
        metadata={
            "internal_event": True,
            "scheduled_task": scheduled.to_dict(),
            "task_context_id": original.context.task_context_id,
            "_trusted_source_task_context_id": original.context.task_context_id,
        },
    )
    built = AgentContextBuilder(store, ToolGateway(store)).build(
        wake_up,
        trace_id="trace_scheduled_wake_up",
    )

    recovered = built.payload["recovered_task_contexts"]
    assert len(recovered) == 1
    assert recovered[0]["task_context_id"] == original.context.task_context_id
    assert recovered[0]["sources"] == ["scheduled_task"]
    assert recovered[0]["evidence_mode"] == "raw_task_turns"
    assert [item["content"] for item in recovered[0]["recent_task_turns"]] == [appointment.text]


def test_public_metadata_cannot_select_an_old_task_context() -> None:
    store = InMemoryAgentStore()
    manager = TaskContextManager(store)
    old_message = UserMessage(
        conversation_id="untrusted_task_recovery",
        sender_id="A",
        sender_name="A",
        text="明天晚上七点0.5无烟",
    )
    old_task = manager.prepare(old_message, trace_id="trace_untrusted_old")
    store.append_user_turn(old_message, "trace_untrusted_old")
    current, _ = store.activate_task_context(
        conversation_id=old_message.conversation_id,
        customer_id="A",
        trace_id="trace_untrusted_current",
        activity_at=now(),
        started_at=now(),
        reason="test_newer_task",
        force_new=True,
        archive_previous=False,
    )

    forged = UserMessage(
        conversation_id=old_message.conversation_id,
        sender_id="A",
        sender_name="A",
        text="普通用户消息",
        metadata={
            "internal_event": True,
            "task_context_id": old_task.context.task_context_id,
        },
    )
    store.append_user_turn(forged, "trace_untrusted_forged")
    built = AgentContextBuilder(store, ToolGateway(store)).build(
        forged,
        trace_id="trace_untrusted_forged",
    )

    assert built.payload["recovered_task_contexts"] == []
    stored = store.find_conversation_turn(
        forged.conversation_id,
        message_id=forged.message_id,
    )
    assert stored is not None
    assert stored.metadata["task_context_id"] == current.task_context_id


def test_sqlite_task_history_indexes_and_checkpoint_survive_restart(tmp_path: Path) -> None:
    database = tmp_path / "task_history_restart.sqlite3"
    store = SQLiteAgentStore(database)
    message = UserMessage(
        conversation_id="task_history_restart",
        sender_id="A",
        sender_name="A",
        text="明天下午两点帮我约0.5无烟",
        message_id="msg_restart_source",
    )
    prepared = TaskContextManager(store).prepare(message, trace_id="trace_restart_source")
    store.append_user_turn(message, "trace_restart_source")
    store.upsert_conversation_checkpoint(
        conversation_id=message.conversation_id,
        summary="明天下午两点0.5无烟预约。",
        facts={"planned_start": "14:00", "stake": "0.5", "smoke_preference": "no_smoking"},
        open_questions=[],
        trace_id="trace_restart_checkpoint",
    )

    reopened = SQLiteAgentStore(database)
    found = reopened.find_conversation_turn(
        message.conversation_id,
        message_id=message.message_id,
    )
    checkpoint = reopened.get_task_context_checkpoint(prepared.context.task_context_id)

    assert found is not None
    assert found.content == message.text
    assert found.metadata["task_context_id"] == prepared.context.task_context_id
    assert [turn.content for turn in reopened.task_context_turns(
        message.conversation_id,
        prepared.context.task_context_id,
    )] == [message.text]
    assert checkpoint is not None
    assert checkpoint.summary == "明天下午两点0.5无烟预约。"


def test_sqlite_does_not_reconstruct_deleted_task_checkpoint_from_other_projection(tmp_path: Path) -> None:
    database = tmp_path / "task_checkpoint_no_reconstruction.sqlite3"
    store = SQLiteAgentStore(database)
    message = UserMessage(
        conversation_id="task_checkpoint_no_reconstruction",
        sender_id="A",
        sender_name="A",
        text="明天晚上七点帮我约一桌",
        message_id="msg_no_reconstruction_source",
    )
    prepared = TaskContextManager(store).prepare(message, trace_id="trace_no_reconstruction_source")
    store.append_user_turn(message, "trace_no_reconstruction_source")
    store.upsert_conversation_checkpoint(
        conversation_id=message.conversation_id,
        summary="明天晚上七点的预约。",
        facts={"planned_start": "tomorrow 19:00"},
        open_questions=[],
        trace_id="trace_no_reconstruction_checkpoint",
    )
    # 会话 checkpoint 与任务 checkpoint 是两种独立投影；
    # 重新打开任务时，不得悄悄重建被明确删除的任务 checkpoint。
    store._connection.execute(
        "DELETE FROM runtime_task_context_checkpoints WHERE task_context_id = ?",
        (prepared.context.task_context_id,),
    )
    store._connection.commit()
    assert store.get_task_context_checkpoint(prepared.context.task_context_id) is None
    store._connection.close()

    reopened = SQLiteAgentStore(database)
    checkpoint = reopened.get_task_context_checkpoint(prepared.context.task_context_id)

    assert checkpoint is None


def test_idle_conversation_without_active_game_starts_new_task_context() -> None:
    store = InMemoryAgentStore()
    manager = TaskContextManager(store, idle_reset_seconds=60)
    first_message = UserMessage(
        conversation_id="idle_chat",
        sender_id="A",
        sender_name="A",
        text="我先看看",
        sent_at=now() - timedelta(minutes=10),
    )
    first = manager.prepare(first_message, trace_id="trace_idle_first")
    store.append_user_turn(first_message, "trace_idle_first")

    later = manager.prepare(
        UserMessage(
            conversation_id="idle_chat",
            sender_id="A",
            sender_name="A",
            text="下午帮我组一个",
            sent_at=now(),
        ),
        trace_id="trace_idle_later",
    )

    assert later.reset_applied is True
    assert later.reason == "idle_task_timeout"
    assert later.context.task_context_id != first.context.task_context_id


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_temporary_candidate_exclusion_does_not_leak_into_next_task(tmp_path: Path, backend: str) -> None:
    store = (
        InMemoryAgentStore()
        if backend == "memory"
        else SQLiteAgentStore(tmp_path / "task_candidate_isolation.sqlite3")
    )
    conversation_id = "wechat:A:candidate"
    manager = TaskContextManager(store)
    morning_message = UserMessage(
        conversation_id=conversation_id,
        sender_id="A",
        sender_name="A",
        text="这一局不和B打",
        sent_at=now() - timedelta(hours=6),
    )
    manager.prepare(morning_message, trace_id="trace_candidate_morning")
    store.append_user_turn(morning_message, "trace_candidate_morning")
    memory, _ = store.record_task_memory(
        conversation_id=conversation_id,
        customer_id="A",
        memory_type="relationship",
        field="avoid_playing",
        value=True,
        target_customer_id="B",
        evidence="这一局不和B打",
        confidence=0.99,
        trace_id="trace_candidate_memory",
    )
    assert store.task_memory_excluded_customer_ids(conversation_id, ["A"]) == ["B"]

    game, _ = store.create_game(conversation_id=conversation_id, requirement={"game_type": "hangzhou_mahjong", "stake": "0.5", "start_mode": "asap_when_full"}, trace_id="trace_candidate_game", known_players=[{"customer_id": "A", "display_name": "A"}], registered_by_customer_id="A")
    store.update_game_status(
        game_id=game.game_id,
        status="cancelled",
        reason="morning_request_closed",
        trace_id="trace_candidate_cancelled",
    )

    afternoon = UserMessage(
        conversation_id=conversation_id,
        sender_id="A",
        sender_name="A",
        text="下午再组一局",
        sent_at=now(),
    )
    prepared = manager.prepare(afternoon, trace_id="trace_candidate_afternoon")

    assert prepared.reset_applied is True
    assert store.task_memories[memory.memory_id].status == "archived"
    assert store.task_memory_excluded_customer_ids(conversation_id, ["A"]) == []
