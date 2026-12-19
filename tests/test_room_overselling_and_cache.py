"""防超售容量核算、物理烟况散味、074空桌清理、看板余房提示与OpenCode缓存粘性双实现测试。"""

from __future__ import annotations

from datetime import datetime, timedelta
import io
import json

import pytest

from mahjong_agent_runtime import (
    AgentLLMConfig,
    InMemoryAgentStore,
    OpenAICompatibleAgentClient,
    SQLiteAgentStore,
    ToolCall,
    ToolGateway,
)
from mahjong_agent_runtime.group_chat import BoardEngine, GroupRoomPolicy
from mahjong_agent_runtime.group_chat.board_trigger import schedule_board_start_boundary
from mahjong_agent_runtime.llm import OPENCODE_GO_BASE_URL, _opencode_session_key, llm_conversation_scope
from mahjong_agent_runtime.models import DEFAULT_TZ, GameStatus, InviteStatus, ScheduledTaskStatus, using_clock


START = datetime(2026, 11, 26, 15, 0, tzinfo=DEFAULT_TZ)


@pytest.fixture(params=["memory", "sqlite"])
def store(request, tmp_path):
    """在内存与 SQLite 双实现下对称验证每条不变量。"""
    instance = InMemoryAgentStore() if request.param == "memory" else SQLiteAgentStore(tmp_path / "oversell.sqlite3")
    yield instance
    if isinstance(instance, SQLiteAgentStore):
        instance._connection.close()


class _CaptureMessenger:
    """记录群看板外发内容与回执，不依赖真实通道。"""

    def __init__(self) -> None:
        self.messages: list[str] = []

    def send_group_message(self, room_id: str, text: str, *, metadata=None) -> str:
        self.messages.append(text)
        return f"board-msg-{len(self.messages)}"


def _create_forming(store, *, organizer_id: str, start_at: datetime, smoke: str = "any", duration_hours: int = 4):
    game, _ = store.create_game(conversation_id=f"dm:{organizer_id}", requirement={
            "game_type": "hangzhou_mahjong",
            "stake": "1",
            "smoke_preference": smoke,
            "start_time_kind": "scheduled",
            "planned_start_at": start_at.isoformat(),
            "duration_hours": duration_hours,
        }, trace_id=f"create:{organizer_id}", known_players=[{"customer_id": organizer_id, "display_name": organizer_id}], registered_by_customer_id=organizer_id)
    return game


def test_opencode_session_prefix_stickiness_and_scope_compatibility(monkeypatch):
    """OpenCode Go 在无 scope 或大 system 前缀时应复用稳定路由键，同时兼容短前缀会话粘性。"""
    monkeypatch.delenv("MAHJONG_OPENCODE_SESSION_STRATEGY", raising=False)
    config = AgentLLMConfig(
        api_key="unit-opencode-key",
        provider="opencode_go",
        model="deepseek-v4.1-flash",
        base_url=OPENCODE_GO_BASE_URL,
    )
    seen_sessions: list[str] = []

    def fake_open(request, *, timeout):
        seen_sessions.append(request.get_header("X-opencode-session"))
        response = io.BytesIO(json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode("utf-8"))
        response.status = 200
        return response

    client = OpenAICompatibleAgentClient(config, urlopen=fake_open)
    large_system = "规则合同" * 1500  # > 4096 chars
    # 1. 无 scope + 相同 system 前缀：不同 trace_id 命中同一路由槽位
    client.complete([{"role": "system", "content": "短系统提示"}, {"role": "user", "content": "你好1"}], trace_id="t1", timeout_seconds=5)
    client.complete([{"role": "system", "content": "短系统提示"}, {"role": "user", "content": "你好2"}], trace_id="t2", timeout_seconds=5)
    # 2. 显式不同会话 scope + 大 system 前缀：跨客户共享同一热缓存槽位
    with llm_conversation_scope("wechaty:contact:cust-a"):
        client.complete([{"role": "system", "content": large_system}, {"role": "user", "content": "约牌"}], trace_id="t3", timeout_seconds=5)
    with llm_conversation_scope("wechaty:contact:cust-b"):
        client.complete([{"role": "system", "content": large_system}, {"role": "user", "content": "查局"}], trace_id="t4", timeout_seconds=5)
    # 3. 显式不同会话 scope + 短前缀/无 system：保持各自会话隔离（兼容视觉+门控联动）
    with llm_conversation_scope("wechaty:contact:cust-a"):
        client.complete([{"role": "user", "content": "看图"}], trace_id="t5", timeout_seconds=5)
    with llm_conversation_scope("wechaty:contact:cust-b"):
        client.complete([{"role": "user", "content": "看图"}], trace_id="t6", timeout_seconds=5)

    assert seen_sessions[0] == seen_sessions[1]
    assert seen_sessions[2] == seen_sessions[3]
    assert seen_sessions[2] != seen_sessions[0]
    assert seen_sessions[4] != seen_sessions[5]

    # 显式切回 conversation 策略时，大前缀在跨会话下也不再合并
    monkeypatch.setenv("MAHJONG_OPENCODE_SESSION_STRATEGY", "conversation")
    with llm_conversation_scope("wechaty:contact:cust-a"):
        client.complete([{"role": "system", "content": large_system}, {"role": "user", "content": "约牌"}], trace_id="t7", timeout_seconds=5)
    with llm_conversation_scope("wechaty:contact:cust-b"):
        client.complete([{"role": "system", "content": large_system}, {"role": "user", "content": "查局"}], trace_id="t8", timeout_seconds=5)
    assert seen_sessions[6] != seen_sessions[7]


def _opencode_route(*systems, scope="dm:a", model="model-a"):
    """按实际请求顺序构造连续系统消息和本轮输入，只计算路由键。"""
    messages = [{"role": "system", "content": content} for content in systems]
    messages.append({"role": "user", "content": "还有位置吗？"})
    return _opencode_session_key(messages, model=model, scope=scope, trace_id="turn")


@pytest.mark.parametrize("hint", ["继续处理上一步反馈", "群回复限 17 字", "重新输出完整动作"])
def test_opencode_dynamic_system_hints_preserve_first_prefix(monkeypatch, hint):
    """进度、群聊约束和重试提示随步骤变化，只有首条合同和模型决定大前缀路由。"""
    monkeypatch.delenv("MAHJONG_OPENCODE_SESSION_STRATEGY", raising=False)
    first = "甲" * 4096
    route = _opencode_route(first)
    assert _opencode_route(first, hint, scope="dm:b") == route
    assert _opencode_route(first[:-1] + "乙") != route
    assert _opencode_route(first, model="model-b") != route


def test_opencode_threshold_and_explicit_strategies(monkeypatch):
    """追加提示不能把短前缀抬过共享门槛，显式策略仍能分别强制前缀或会话路由。"""
    short = "甲" * 4095
    monkeypatch.setenv("MAHJONG_OPENCODE_SESSION_STRATEGY", "auto")
    assert _opencode_route(short, "重试") == _opencode_route()
    assert _opencode_route(short, "重试", scope=None) == _opencode_route(short, scope=None)
    monkeypatch.setenv("MAHJONG_OPENCODE_SESSION_STRATEGY", "prefix")
    assert _opencode_route(short, "重试", scope="dm:b") == _opencode_route(short)
    monkeypatch.setenv("MAHJONG_OPENCODE_SESSION_STRATEGY", "conversation")
    assert _opencode_route(short, "重试", scope=None) == "run:turn"


def test_opencode_missing_and_structured_first_system(monkeypatch):
    """首条缺失或空白时回退，结构化内容保持原有的 JSON 键序规范化。"""
    monkeypatch.setenv("MAHJONG_OPENCODE_SESSION_STRATEGY", "prefix")
    assert _opencode_session_key([], model="model-a", scope=None, trace_id="turn") == "run:turn"
    assert _opencode_route() == _opencode_route("  ", "重试") == _opencode_route(None, "重试") == "conversation:dm:a"
    assert _opencode_route({"b": "甲", "a": 1}) == _opencode_route('{"a":1,"b":"甲"}')


def test_overselling_blocked_when_ready_games_fill_all_rooms(store):
    """3 间房（1 间维修+2 桌已满）时，第 3 桌凑第 4 席必须被后端拦截且不脏写。"""
    t0 = datetime(2026, 11, 26, 18, 0, tzinfo=DEFAULT_TZ)
    start = datetime(2026, 11, 26, 19, 30, tzinfo=DEFAULT_TZ)
    with using_clock(lambda: t0):
        store.configure_rooms(
            ["东一包间", "东二包间", "西侧包间"],
            room_specs={
                "东一包间": {"smoking": False},
                "东二包间": {"smoking": False},
                "西侧包间": {"smoking": True},
            },
        )
        # 东一 18:30~20:00 检修占用，仅剩东二（无烟）和西侧（有烟）
        store.reserve_room(
            conversation_id="shop",
            game_id=None,
            room_id="东一包间",
            start_at=datetime(2026, 11, 26, 18, 30, tzinfo=DEFAULT_TZ),
            end_at=datetime(2026, 11, 26, 20, 0, tzinfo=DEFAULT_TZ),
            trace_id="maintenance",
        )
        g1 = _create_forming(store, organizer_id="a1", start_at=start, smoke="no_smoking")
        g2 = _create_forming(store, organizer_id="b1", start_at=start, smoke="any")
        g3 = _create_forming(store, organizer_id="c1", start_at=start, smoke="any")
        for idx, gid in enumerate((g1.game_id, g2.game_id)):
            for seat in ("2", "3", "4"):
                store.join_game(game_id=gid, customer_id=f"p{idx}_{seat}", display_name=f"P{idx}_{seat}", trace_id=f"j{idx}_{seat}")
        assert store.require_game(g1.game_id).status == GameStatus.READY
        assert store.require_game(g2.game_id).status == GameStatus.READY

        # 第 3 桌先到 3 人（371）仍允许，但第 4 席试图成桌时触发防超售硬闸门
        store.join_game(game_id=g3.game_id, customer_id="c2", display_name="C2", trace_id="jc2")
        store.join_game(game_id=g3.game_id, customer_id="c3", display_name="C3", trace_id="jc3")
        drafts, _ = store.create_invite_drafts(
            game_id=g3.game_id,
            invitations=[{"customer_id": "c4", "display_name": "C4", "message_text": "19:30 三缺一，来吗？"}],
            trace_id="inv-c4",
        )
        store.update_invite_delivery_status(
            draft_id=drafts[0].draft_id, status=InviteStatus.SENT, trace_id="sent-c4", reason="test",
        )
        gateway = ToolGateway(store)
        blocked = gateway.execute(
            ToolCall("join_game", {"game_id": g3.game_id, "customer_id": "c4", "display_name": "C4"}),
            trace_id="jc4",
            conversation_id="dm:c4",
            sender_id="c4",
            sender_name="C4",
            step_index=1,
            source_message_id="msg-c4",
        )
        assert not blocked.called and not blocked.allowed
        assert blocked.result["validation_error"]["code"] == "room_capacity_exceeded"
        assert blocked.result["next_available_room_at"] == datetime(2026, 11, 26, 20, 0, tzinfo=DEFAULT_TZ).isoformat()
        # 牌局状态保持 371，未被脏写
        saved_g3 = store.require_game(g3.game_id)
        assert saved_g3.status == GameStatus.INVITING and saved_g3.remaining_seats() == 1


def test_full_rooms_reject_new_3pm_game_with_4pm_next_available_and_allow_371_fill(store):
    """2 点查 3 点全满（4 点空房）时拒绝新建 3 点局并给 16:00；已锁房 371 补位豁免放行。"""
    two_pm = datetime(2026, 11, 26, 14, 0, tzinfo=DEFAULT_TZ)
    three_pm = datetime(2026, 11, 26, 15, 0, tzinfo=DEFAULT_TZ)
    four_pm = datetime(2026, 11, 26, 16, 0, tzinfo=DEFAULT_TZ)
    with using_clock(lambda: two_pm):
        store.configure_rooms(["r1", "r2"])
        # r1 占到 16:00；r2 绑定给一桌 371 补位局（15:00~19:00）
        store.reserve_room(
            conversation_id="walkin", game_id=None, room_id="r1",
            start_at=two_pm, end_at=four_pm, trace_id="res-r1",
        )
        reserved_371 = _create_forming(store, organizer_id="host371", start_at=three_pm, smoke="any")
        store.join_game(game_id=reserved_371.game_id, customer_id="m2", display_name="M2", trace_id="m2")
        store.join_game(game_id=reserved_371.game_id, customer_id="m3", display_name="M3", trace_id="m3")
        store.reserve_room(
            conversation_id=reserved_371.conversation_id, game_id=reserved_371.game_id, room_id="r2",
            start_at=three_pm, end_at=three_pm + timedelta(hours=4), trace_id="res-r2",
        )

        gateway = ToolGateway(store)
        # 1. 查局返回已有 371，同时附带满房提示与最早空房点 16:00
        search = gateway.execute(
            ToolCall("search_current_games", {"requirement": {"game_type": "hangzhou_mahjong", "planned_start_at": three_pm.isoformat()}}),
            trace_id="search-3pm", conversation_id="dm:newguest", sender_id="newguest", sender_name="新客",
            step_index=1, source_message_id="msg-s1",
        )
        assert search.called and search.allowed
        hint = search.result["room_inventory_hint"]
        assert hint["available_count"] == 0
        assert hint["next_available_room_at"] == four_pm.isoformat()
        assert hint["may_accept_new_game"] is False
        assert hint["existing_reserved_games_can_still_accept_players"] is True

        # 2. 新建 15:00 必超售局被拒绝并返回最早空房时刻 16:00
        rejected = gateway.execute(
            ToolCall("create_game", {"requirement": {"game_type": "hangzhou_mahjong", "planned_start_at": three_pm.isoformat(), "duration_hours": 4}, "known_players": [{"customer_id": "newguest", "display_name": "新客"}]}),
            trace_id="create-3pm", conversation_id="dm:newguest", sender_id="newguest", sender_name="新客",
            step_index=2, source_message_id="msg-c1",
        )
        assert not rejected.called and not rejected.allowed
        assert rejected.result["validation_error"]["code"] == "room_capacity_exceeded"
        assert rejected.result["next_available_room_at"] == four_pm.isoformat()

        # 3. 改约 16:00 成功建局
        accepted_4pm = gateway.execute(
            ToolCall("create_game", {"requirement": {"game_type": "hangzhou_mahjong", "planned_start_at": four_pm.isoformat(), "duration_hours": 4}, "known_players": [{"customer_id": "newguest", "display_name": "新客"}]}),
            trace_id="create-4pm", conversation_id="dm:newguest", sender_id="newguest", sender_name="新客",
            step_index=3, source_message_id="msg-c2",
        )
        assert accepted_4pm.called and accepted_4pm.allowed

        # 4. 已锁房的 15:00 371 补位局豁免满房拦截，第 4 人成功入局成桌
        m4_drafts, _ = store.create_invite_drafts(
            game_id=reserved_371.game_id,
            invitations=[{"customer_id": "m4", "display_name": "M4", "message_text": "15:00 三缺一补位，来吗？"}],
            trace_id="inv-m4",
        )
        store.update_invite_delivery_status(
            draft_id=m4_drafts[0].draft_id, status=InviteStatus.SENT, trace_id="sent-m4", reason="test",
        )
        filled = gateway.execute(
            ToolCall("join_game", {"game_id": reserved_371.game_id, "customer_id": "m4", "display_name": "M4"}),
            trace_id="fill-371", conversation_id="dm:m4", sender_id="m4", sender_name="M4",
            step_index=1, source_message_id="msg-m4",
        )
        assert filled.called and filled.allowed
        assert store.require_game(reserved_371.game_id).status == GameStatus.READY


def test_smoke_room_isolation_and_post_smoking_clearance_notice(store):
    """无烟局不能挤占纯有烟房；抽烟局刚散场 15 分钟内查房应附散味缓冲提示且不泄房号。"""
    t0 = datetime(2026, 11, 26, 13, 0, tzinfo=DEFAULT_TZ)
    play_start = datetime(2026, 11, 26, 14, 0, tzinfo=DEFAULT_TZ)
    play_end = datetime(2026, 11, 26, 18, 0, tzinfo=DEFAULT_TZ)
    with using_clock(lambda: t0):
        store.configure_rooms(
            ["PRIVATE_SMOKE_ROOM"],
            room_specs={"PRIVATE_SMOKE_ROOM": {"smoking": True, "smoke_clearance_buffer_minutes": 15}},
        )
        # 仅有烟房时，无烟局建局即被拦截
        gateway = ToolGateway(store)
        no_smoke_blocked = gateway.execute(
            ToolCall("create_game", {"requirement": {
                    "game_type": "hangzhou_mahjong", "smoke_preference": "no_smoking",
                    "planned_start_at": play_start.isoformat(), "duration_hours": 4,
                }, "known_players": [{"customer_id": "ns1", "display_name": "无烟客"}]}),
            trace_id="ns-blocked", conversation_id="dm:ns1", sender_id="ns1", sender_name="无烟客",
            step_index=1, source_message_id="msg-ns",
        )
        assert not no_smoke_blocked.called
        assert no_smoke_blocked.result["validation_error"]["code"] == "room_capacity_exceeded"

        # 抽烟局正常组满、14:00 开打并在 18:00 散场释放
        smoke_game = _create_forming(store, organizer_id="s1", start_at=play_start, smoke="smoking")
        for member in ("s2", "s3", "s4"):
            store.join_game(game_id=smoke_game.game_id, customer_id=member, display_name=member, trace_id=f"j-{member}")
        store.start_game_play(
            smoke_game.game_id, attendee_ids=("s1", "s2", "s3", "s4"),
            room_id="PRIVATE_SMOKE_ROOM", at=play_start, trace_id="start-smoke",
        )
        store.finish_game_play(smoke_game.game_id, at=play_end, trace_id="finish-smoke")

    # 18:05 查房（散场仅 5 分钟 < 15 分钟）：返回散味提示且脱敏内部房号
    with using_clock(lambda: play_end + timedelta(minutes=5)):
        check_soon = ToolGateway(store).execute(
            ToolCall("check_room_availability", {
                "start_at": (play_end + timedelta(minutes=5)).isoformat(),
                "end_at": (play_end + timedelta(hours=4, minutes=5)).isoformat(),
            }),
            trace_id="check-soon", conversation_id="dm:next", sender_id="next", sender_name="下桌客",
            step_index=1, source_message_id="msg-check-soon",
        )
        notices = check_soon.result.get("smoke_clearance_notices") or []
        assert len(notices) == 1
        assert notices[0]["needs_smoke_clearance_notice"] is True
        assert notices[0]["last_session_smoked"] is True
        assert "room_id" not in notices[0]
        assert "PRIVATE_SMOKE_ROOM" not in json.dumps(notices, ensure_ascii=False)

    # 18:20 查房（已过 15 分钟散味窗口）：不再提示
    with using_clock(lambda: play_end + timedelta(minutes=20)):
        check_later = ToolGateway(store).execute(
            ToolCall("check_room_availability", {
                "start_at": (play_end + timedelta(minutes=20)).isoformat(),
                "end_at": (play_end + timedelta(hours=4, minutes=20)).isoformat(),
            }),
            trace_id="check-later", conversation_id="dm:next", sender_id="next", sender_name="下桌客",
            step_index=2, source_message_id="msg-check-later",
        )
        assert "smoke_clearance_notices" not in check_later.result


def test_zero_seat_empty_game_auto_cancelled_and_excluded_from_board(store):
    """全员退出后自动取消并释放锁房，且 0 人空桌绝不上大群看板（杜绝 074）。"""
    t0 = datetime(2026, 11, 26, 14, 0, tzinfo=DEFAULT_TZ)
    with using_clock(lambda: t0):
        store.configure_rooms(["r1", "r2"])
        store.upsert_group_room_policy(GroupRoomPolicy(room_id="hall", outbound_enabled=True))
        solo = _create_forming(store, organizer_id="solo1", start_at=START, smoke="any")
        store.reserve_room(
            conversation_id=solo.conversation_id, game_id=solo.game_id, room_id="r1",
            start_at=START, end_at=START + timedelta(hours=4), trace_id="solo-room",
        )
        assert any(g.game_id == solo.game_id for g in store.get_board_eligible_games("hall"))
        updated, _ = store.record_candidate_reply(
            game_id=solo.game_id, customer_id="solo1", display_name="solo1",
            status="declined", seat_count=1, trace_id="solo-withdraw",
        )
        assert updated.status == GameStatus.CANCELLED
        assert updated.closed_reason == "all_seats_withdrawn"
        assert all(res.status == "released" for res in store.room_reservations.values())
        assert store.get_board_eligible_games("hall") == []


def test_board_scarcity_notice_and_post_publish_overdue_task_reset(store):
    """待组局数超过剩余包间数时看板附克制提示；新看板发出后重置旧的过点兜底任务。"""
    t0 = datetime(2026, 11, 26, 19, 0, tzinfo=DEFAULT_TZ)
    t_second = datetime(2026, 11, 26, 19, 55, tzinfo=DEFAULT_TZ)
    messenger = _CaptureMessenger()
    with using_clock(lambda: t0):
        store.configure_rooms(["r1", "r2"])
        store.upsert_group_room_policy(GroupRoomPolicy(
            room_id="hall",
            outbound_enabled=True,
            merge_window_seconds=30,
            board_min_publish_interval_seconds=2700,
            board_max_publish_interval_seconds=3600,
            board_skip_published_game_updates=True,
        ))
        # 3 个待组局争 2 个包间
        _create_forming(store, organizer_id="u1", start_at=t0 + timedelta(minutes=15))
        _create_forming(store, organizer_id="u2", start_at=t0 + timedelta(minutes=20))
        _create_forming(store, organizer_id="u3", start_at=t0 + timedelta(minutes=25))
        engine_t0 = BoardEngine(store=store, messenger=messenger, clock=lambda: t0)
        first_snap = engine_t0.publish("hall", trace_id="pub-1", publication_id="pub-1")
        assert first_snap is not None
        assert "（当前剩余2个包间，先凑齐先留房）" in first_snap.rendered_text
        # 清掉 19:00 合并任务，再按 19:00 快照排一条 20:00 过点兜底任务
        for task in list(store.scheduled_tasks.values()):
            if task.task_type == "publish_group_board" and task.status == ScheduledTaskStatus.PENDING:
                claimed = store.claim_scheduled_task(task.task_id, at=t0 + timedelta(seconds=60), lease_seconds=60)
                if claimed is not None:
                    store.complete_scheduled_task(
                        claimed.task_id, trace_id="done-1",
                        expected_attempts=claimed.attempts, expected_lease_until=claimed.lease_until,
                    )
        schedule_board_start_boundary(store, "hall", at=t0, trace_id="boundary-1")
        before_pending = [
            task for task in store.scheduled_tasks.values()
            if task.task_type == "publish_group_board" and task.status == ScheduledTaskStatus.PENDING
        ]
        assert len(before_pending) == 1 and before_pending[0].due_at == t0 + timedelta(seconds=3600)

    # 19:55 提前发出新版看板后，旧的 20:00 兜底任务必须自动推后到 >= 19:55 + 45min，不再 5 分钟后刷屏
    with using_clock(lambda: t_second):
        engine_t2 = BoardEngine(store=store, messenger=messenger, clock=lambda: t_second)
        second_snap = engine_t2.publish("hall", trace_id="pub-2", publication_id="pub-2")
        assert second_snap is not None
        after_pending = [
            task for task in store.scheduled_tasks.values()
            if task.task_type == "publish_group_board" and task.status == ScheduledTaskStatus.PENDING
        ]
        assert len(after_pending) == 1
        assert after_pending[0].due_at >= t_second + timedelta(seconds=2700)


def test_reply_review_system_messages_byte_identical_across_dynamic_flags():
    """不同轮次动态开关（如归属合同、新局、满桌提示）变化时，审查 system 前缀仍须 100% 逐字节一致且无损还原。"""
    from mahjong_agent_runtime.customer_visible_review import (
        build_reply_self_review_payload,
        expand_review_transport_references,
        reply_review_system_messages,
        reply_review_user_message,
    )
    from mahjong_agent_runtime.models import AgentAction, UserMessage

    prompt = "【固定独立审查提示词】"
    msg_a = UserMessage(conversation_id="dm:a", sender_id="cust-a", sender_name="老张", text="我自己问过老李了，今晚有没有局？")
    action_a = AgentAction(goal="查询局况", objective_status="completed", reasoning_summary="回答局况", reply_to_user="目前没有现成桌。")
    payload_a = build_reply_self_review_payload(
        message=msg_a,
        action=action_a,
        review_items=[{"item_id": "reply_to_user", "recipient_id": "cust-a", "text": "目前没有现成桌。", "source_text": "目前没有现成桌。"}],
        context_payload={"active_games": [], "recent_conversation": [{"role": "user", "content": msg_a.text}]},
        review_scope="reply_to_user",
    )

    msg_b = UserMessage(conversation_id="dm:b", sender_id="cust-b", sender_name="小王", text="帮我组个晚上七点半红中")
    action_b = AgentAction(goal="登记新局", objective_status="waiting_user", reasoning_summary="已建局待问烟况", reply_to_user="已记下，这桌要无烟还是都可以？")
    payload_b = build_reply_self_review_payload(
        message=msg_b,
        action=action_b,
        review_items=[{
            "item_id": "reply_to_user",
            "recipient_id": "cust-b",
            "text": "已记下，这桌要无烟还是都可以？",
            "source_text": "已记下，这桌要无烟还是都可以？",
            "opening_clarification": True,
            "full_table_notice_game_id": "game-demo",
        }],
        context_payload={
            "active_games": [],
            "recent_conversation": [{"role": "user", "content": msg_b.text}],
            "turn_tool_evidence": [{
                "name": "create_game",
                "called": True,
                "allowed": True,
                "result": {
                    "game": {
                        "game_id": "game-demo",
                        "status": "forming",
                        "requirement": {"game_type": "red_center_mahjong"},
                        "seat_summary": {"seats_total": 4, "claimed_seats": 1, "remaining_seats": 3},
                    }
                },
            }],
        },
        review_scope="reply_to_user",
    )

    sys_a = reply_review_system_messages(prompt, payload_a)
    sys_b = reply_review_system_messages(prompt, payload_b)
    assert sys_a == sys_b
    assert len(sys_a) == 2

    user_a = json.loads(reply_review_user_message(payload_a)["content"])
    user_b = json.loads(reply_review_user_message(payload_b)["content"])
    expanded_a = expand_review_transport_references(user_a, system_message=sys_a)
    expanded_b = expand_review_transport_references(user_b, system_message=sys_b)
    assert set(expanded_a["semantic_fidelity_contract"]["rules"]) == set(payload_a["semantic_fidelity_contract"]["rules"])
    assert set(expanded_b["semantic_fidelity_contract"]["rules"]) == set(payload_b["semantic_fidelity_contract"]["rules"])
    assert expanded_b["review_contract"]["field_types"] == payload_b["review_contract"]["field_types"]
    assert set(expanded_b["review_contract"]["invariants"]) == set(payload_b["review_contract"]["invariants"])


def test_seated_member_condition_negotiation_fails_fast_without_lookup_loop(store):
    """已满 READY 局在桌成员误调同桌改期工具时须直接拒止，不再诱导死循环查局；陌生人仍须先查局防探测。"""
    from mahjong_agent_runtime.models import UserMessage

    t0 = datetime(2026, 11, 26, 18, 0, tzinfo=DEFAULT_TZ)
    start = datetime(2026, 11, 26, 18, 30, tzinfo=DEFAULT_TZ)
    with using_clock(lambda: t0):
        store.configure_rooms(["r1", "r2"])
        game = _create_forming(store, organizer_id="p1", start_at=start, smoke="any")
        for member in ("p2", "p3", "p4"):
            store.join_game(game_id=game.game_id, customer_id=member, display_name=member, trace_id=f"join-{member}")
        assert store.require_game(game.game_id).status == GameStatus.READY

        # 在桌成员 p4 来话要求改到 19:00
        store.append_user_turn(
            UserMessage(
                conversation_id="dm:p4", sender_id="p4", sender_name="P4",
                text="19:00可以，我到了就上桌", message_id="m-p4", sent_at=t0,
                metadata={
                    "input_receipt_key": "rcpt-p4",
                    "conversation_version": store.conversation_version("dm:p4"),
                },
            ),
            trace_id="trace-p4",
        )
        gateway = ToolGateway(store)
        seated_res = gateway.execute(
            ToolCall("request_table_condition_negotiation", {
                "game_id": game.game_id,
                "proposed_conditions": {"start_time": datetime(2026, 11, 26, 19, 0, tzinfo=DEFAULT_TZ).isoformat()},
            }),
            trace_id="trace-p4",
            conversation_id="dm:p4",
            sender_id="p4",
            sender_name="P4",
            step_index=1,
            source_message_id="m-p4",
        )
        assert not seated_res.called and not seated_res.allowed
        assert not seated_res.result.get("retryable_no_effect")
        assert (seated_res.result.get("next_step_policy") or {}).get("required_tool") != "search_current_games"
        assert "search_current_games" in (seated_res.error or "")

        # 相邻反例：未入席的陌生人传同一 game_id 仍先走查局拦截，不泄露该局存在性或成员状态
        store.append_user_turn(
            UserMessage(
                conversation_id="dm:outsider", sender_id="outsider", sender_name="路人",
                text="帮我把那桌改成19:00", message_id="m-out", sent_at=t0,
                metadata={
                    "input_receipt_key": "rcpt-out",
                    "conversation_version": store.conversation_version("dm:outsider"),
                },
            ),
            trace_id="trace-out",
        )
        outsider_res = gateway.execute(
            ToolCall("request_table_condition_negotiation", {
                "game_id": game.game_id,
                "proposed_conditions": {"start_time": datetime(2026, 11, 26, 19, 0, tzinfo=DEFAULT_TZ).isoformat()},
            }),
            trace_id="trace-out",
            conversation_id="dm:outsider",
            sender_id="outsider",
            sender_name="路人",
            step_index=1,
            source_message_id="m-out",
        )
        assert not outsider_res.called and not outsider_res.allowed
        assert outsider_res.result.get("retryable_no_effect") is True
        assert (outsider_res.result.get("next_step_policy") or {}).get("required_tool") == "search_current_games"

