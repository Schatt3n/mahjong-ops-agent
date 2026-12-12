"""验证阶段 1 营业摸底暴露的 4 项最小修复与相邻反例。"""

from __future__ import annotations

from datetime import date
import json
from types import SimpleNamespace

import pytest

from mahjong_agent_runtime import AgentRuntime, InMemoryAgentStore, SQLiteAgentStore, StaticAgentClient, UserMessage
from mahjong_agent_runtime.domains.customer_domain import classify_current_game_match
from mahjong_agent_runtime.domains.invitation_policy import (
    invite_decline_claims_seat_release,
    invite_decline_without_seat_release,
)
from mahjong_agent_runtime.domains.tools.mutation_tools import record_candidate_reply
from mahjong_agent_runtime.group_chat import BoardEngine
from mahjong_agent_runtime.matching import waiting_demand_mismatch_reason
from mahjong_agent_runtime.models import Game, ToolCall, WaitingDemand, now

from scripts.agent_runtime_app import wechat_message_model_timeout
from scripts.run_venue_simulation import run_simulation


def test_input_gate_timeout_gives_opencode_go_text_45_seconds(monkeypatch) -> None:
    """OpenCode Go 思考模式文本入口分流默认放宽至 45 秒，避免过早误发「稍等一下」。"""
    monkeypatch.delenv("MAHJONG_WECHATY_INPUT_GATE_TIMEOUT_SECONDS", raising=False)
    opencode_client = SimpleNamespace(config=SimpleNamespace(provider="opencode_go"))
    other_client = SimpleNamespace(config=SimpleNamespace(provider="deepseek"))
    text_msg = UserMessage(conversation_id="dm-1", sender_id="u1", sender_name="老张", text="晚上有局吗")
    visual_msg = UserMessage(
        conversation_id="dm-1",
        sender_id="u1",
        sender_name="老张",
        text="[图片]",
        metadata={"channel": "agent-wechat", "visual_observations": [{"summary": "截图"}]},
    )

    assert wechat_message_model_timeout(opencode_client, text_msg, "MAHJONG_WECHATY_INPUT_GATE_TIMEOUT_SECONDS") == 45.0
    assert wechat_message_model_timeout(opencode_client, visual_msg, "MAHJONG_WECHATY_INPUT_GATE_TIMEOUT_SECONDS") == 50.0
    assert wechat_message_model_timeout(other_client, text_msg, "MAHJONG_WECHATY_INPUT_GATE_TIMEOUT_SECONDS") == 12.0


def test_casual_chat_timeout_aligns_with_agent_timeout_while_input_gate_stays_fast(monkeypatch) -> None:
    """闲聊生成默认对齐主 Agent 超时预算，相邻的入口分流仍保持 12 秒快速门控。"""
    monkeypatch.delenv("MAHJONG_WECHATY_CASUAL_CHAT_TIMEOUT_SECONDS", raising=False)
    monkeypatch.delenv("MAHJONG_WECHATY_INPUT_GATE_TIMEOUT_SECONDS", raising=False)
    monkeypatch.delenv("MAHJONG_AGENT_LLM_TIMEOUT_SECONDS", raising=False)
    deepseek_client = SimpleNamespace(config=SimpleNamespace(provider="deepseek"))
    opencode_client = SimpleNamespace(config=SimpleNamespace(provider="opencode_go"))
    text_msg = UserMessage(conversation_id="dm-1", sender_id="u1", sender_name="彭浩洲", text="再详细解释一下")
    visual_msg = UserMessage(
        conversation_id="dm-1",
        sender_id="u1",
        sender_name="彭浩洲",
        text="[图片]",
        metadata={"channel": "agent-wechat", "visual_observations": [{"summary": "公式截图"}]},
    )

    assert wechat_message_model_timeout(deepseek_client, text_msg, "MAHJONG_WECHATY_CASUAL_CHAT_TIMEOUT_SECONDS") == 45.0
    assert wechat_message_model_timeout(opencode_client, visual_msg, "MAHJONG_WECHATY_CASUAL_CHAT_TIMEOUT_SECONDS") == 50.0
    assert wechat_message_model_timeout(deepseek_client, text_msg, "MAHJONG_WECHATY_INPUT_GATE_TIMEOUT_SECONDS") == 12.0

    monkeypatch.setenv("MAHJONG_AGENT_LLM_TIMEOUT_SECONDS", "90")
    assert wechat_message_model_timeout(deepseek_client, text_msg, "MAHJONG_WECHATY_CASUAL_CHAT_TIMEOUT_SECONDS") == 90.0
    assert wechat_message_model_timeout(opencode_client, visual_msg, "MAHJONG_WECHATY_CASUAL_CHAT_TIMEOUT_SECONDS") == 90.0
    assert wechat_message_model_timeout(deepseek_client, text_msg, "MAHJONG_WECHATY_INPUT_GATE_TIMEOUT_SECONDS") == 12.0

    monkeypatch.setenv("MAHJONG_WECHATY_CASUAL_CHAT_TIMEOUT_SECONDS", "30")
    assert wechat_message_model_timeout(deepseek_client, text_msg, "MAHJONG_WECHATY_CASUAL_CHAT_TIMEOUT_SECONDS") == 30.0


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_declined_without_existing_seat_marks_no_seat_release_and_blocks_fake_withdrawal(tmp_path, backend: str) -> None:
    """从未报名也未受邀的顾客主动说不跟，不得声称“给你退掉了”；真正退席的相邻反例不受误伤。"""
    store = InMemoryAgentStore() if backend == "memory" else SQLiteAgentStore(tmp_path / "decline.sqlite3")
    try:
        game, _ = store.create_game(
            conversation_id="dm-org",
            organizer_id="org-1",
            organizer_name="发起人",
            requirement={"game_type": "hangzhou_mahjong", "stake": "2", "smoke_preference": "no_smoking"},
            known_players=[{"customer_id": "org-1", "display_name": "发起人", "seat_count": 1}],
            trace_id="t-create",
        )
        # 场景 1：从未报名也未受邀的旁观客户主动表示不跟
        call = ToolCall(
            name="record_candidate_reply",
            arguments={
                "game_id": game.game_id,
                "customer_id": "bystander-1",
                "display_name": "周昕悦",
                "status": "declined",
            },
        )
        res = record_candidate_reply(store, call, "t-decline", "dm-bystander", "bystander-1", "周昕悦")
        assert res.allowed is True
        assert res.result["next_step_policy"]["declined_invitation_without_seat_release"] is True
        assert invite_decline_without_seat_release([res.to_dict()]) is True
        assert invite_decline_claims_seat_release("好嘞，19:50那桌杭麻给你退掉了，今晚安心上班。") is True
        assert invite_decline_claims_seat_release("好的，这桌帮你取消留位了。") is True
        assert invite_decline_claims_seat_release("好的知道了，今晚安心上班，下次有合适的再喊你。") is False
        assert invite_decline_claims_seat_release("你本来也没占这桌位子，不用退掉。") is False
        assert invite_decline_claims_seat_release("昨天退掉一桌的事不算这次，今天先帮你记着。") is False
        assert invite_decline_claims_seat_release("你之前说的那个退掉这桌不算数，现在还没留位。") is False
        assert invite_decline_claims_seat_release("这桌川麻不好玩，换红中吧。") is False
        assert invite_decline_claims_seat_release("今晚这桌红中先别退，再看看人。") is False

        # 相邻反例：已真实报名入座的客户明确退席，应真正释放座位且不触发“未释放座位”标记
        store.join_game(game_id=game.game_id, customer_id="player-2", display_name="老王", trace_id="t-join")
        withdraw_call = ToolCall(
            name="record_candidate_reply",
            arguments={
                "game_id": game.game_id,
                "customer_id": "player-2",
                "display_name": "老王",
                "status": "declined",
            },
        )
        withdraw_res = record_candidate_reply(
            store,
            withdraw_call,
            "t-withdraw",
            "dm-player2",
            "player-2",
            "老王",
        )
        assert withdraw_res.allowed is True
        assert withdraw_res.result["next_step_policy"].get("declined_invitation_without_seat_release") is not True
        assert invite_decline_without_seat_release([withdraw_res.to_dict()]) is False
    finally:
        if isinstance(store, SQLiteAgentStore):
            store._connection.close()


@pytest.mark.parametrize(
    ("hours", "expected"),
    [
        (3.0, "3小时"),
        (3.5, "3.5小时"),
        (3 + 20 / 60, "3小时20分"),
        (2 + 40 / 60, "2小时40分"),
        (0.5, "0.5小时"),
        (0.25, "15分钟"),
    ],
)
def test_board_display_duration_formats_fractional_hours_cleanly(hours: float, expected: str) -> None:
    """群看板时长不再输出 3.33333小时 这类浮点尾数。"""
    assert BoardEngine._display_duration(hours) == expected


def test_rolling_simulation_respects_group_attention_limit(tmp_path) -> None:
    """大群在线看群上限与冷却间隔只收敛高频大群广播，不破坏离线滚动回归与续跑计划。"""
    report = run_simulation(
        tmp_path / "limited-group",
        mode="mock",
        seed=42,
        scenario_date=date(2026, 11, 25),
        background_events=0,
        scenario_name="rolling-roles",
        active_users=10,
        workers=2,
        dialogue_turns=50,
        judge_users=2,
        rolling_board=True,
        rolling_history=True,
        returning_customer_ratio=0.75,
        group_attention_limit=3,
        group_attention_cooldown_minutes=30,
    )
    assert report["status"] == "passed", report
    assert report["checks"]["seeded_profile_tiers_verified"] is True
    assert report["checks"]["group_attention_wakes_only_other_room_members"] is True


def test_smoking_query_matches_any_smoke_table_while_no_smoking_stays_strict() -> None:
    """接受有烟（smoking）应兼容烟都可（any）桌；要求无烟（no_smoking）遇烟都可桌仍严格阻断。"""
    any_table = {"game_type": "hangzhou_mahjong", "stake": "1", "smoke_preference": "any"}
    no_smoke_table = {"game_type": "hangzhou_mahjong", "stake": "1", "smoke_preference": "no_smoking"}

    # 可抽烟查询遇烟都可桌 -> exact 匹配
    kind_smoke_any, fields_smoke_any = classify_current_game_match(
        {"game_type": "hangzhou_mahjong", "stake": "1", "smoke_preference": "smoking"},
        any_table,
    )
    assert kind_smoke_any == "exact" and "smoke_preference" not in fields_smoke_any

    # 相邻反例 1：要求无烟遇烟都可桌 -> 严格排除，不得混入 exact
    kind_nosmoke_any, fields_nosmoke_any = classify_current_game_match(
        {"game_type": "hangzhou_mahjong", "stake": "1", "smoke_preference": "no_smoking"},
        any_table,
    )
    assert kind_nosmoke_any != "exact" and "smoke_preference" in fields_nosmoke_any

    # 相邻反例 2：要求有烟遇纯无烟桌 -> 不匹配
    kind_smoke_nosmoke, fields_smoke_nosmoke = classify_current_game_match(
        {"game_type": "hangzhou_mahjong", "stake": "1", "smoke_preference": "smoking"},
        no_smoke_table,
    )
    assert kind_smoke_nosmoke != "exact" and "smoke_preference" in fields_smoke_nosmoke

    # 候补匹配同样满足：smoking 兼容 any，no_smoking 严格拒绝 any
    stamp = now()
    game_any = Game(
        game_id="g-any", conversation_id="c1", organizer_id="o1", organizer_name="发起人",
        requirement=any_table, seats_total=4,
    )
    demand_smoking = WaitingDemand(
        demand_id="d1", conversation_id="c2", sender_id="u2", sender_name="老周",
        demand={"game_type": "hangzhou_mahjong", "stake": "1", "smoke_preference": "smoking"},
        expires_at=stamp,
    )
    demand_no_smoking = WaitingDemand(
        demand_id="d2", conversation_id="c3", sender_id="u3", sender_name="小李",
        demand={"game_type": "hangzhou_mahjong", "stake": "1", "smoke_preference": "no_smoking"},
        expires_at=stamp,
    )
    assert waiting_demand_mismatch_reason(demand_smoking, game_any) == ""
    assert waiting_demand_mismatch_reason(demand_no_smoking, game_any) == "smoke_mismatch"


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_board_45min_interval_and_skip_published_game_updates(tmp_path, backend: str) -> None:
    """已在看板中的局状态/人数更新不再触发重发；新局距上次发布不足 45 分钟顺延至满 45 分钟。"""
    from datetime import datetime, timedelta
    from mahjong_agent_runtime.group_chat import BoardEngine, GroupRoomPolicy
    from mahjong_agent_runtime.models import DEFAULT_TZ, ScheduledTaskStatus, using_clock

    class _FakeMessenger:
        def __init__(self) -> None:
            self.messages: list[str] = []

        def send_group_message(self, room_id, text, *, metadata=None):
            self.messages.append(text)
            return f"board-msg-{len(self.messages)}"

    store = InMemoryAgentStore() if backend == "memory" else SQLiteAgentStore(tmp_path / "board-throttle.sqlite3")
    try:
        t0 = datetime(2026, 11, 25, 19, 0, tzinfo=DEFAULT_TZ)
        with using_clock(lambda: t0):
            store.upsert_group_room_policy(GroupRoomPolicy(
                room_id="room-1",
                outbound_enabled=True,
                merge_window_seconds=30,
                board_min_publish_interval_seconds=2700,
                board_skip_published_game_updates=True,
            ))
            g1, _ = store.create_game(
                conversation_id="dm-1", organizer_id="u1", organizer_name="老张",
                requirement={"game_type": "hangzhou_mahjong", "stake": "1", "smoke_preference": "no_smoking"},
                known_players=[{"customer_id": "u1", "display_name": "老张", "seat_count": 1}],
                trace_id="t-g1",
            )
            store.ensure_game_board_arrangement(g1.game_id, trace_id="t-arr-1", at=t0, refresh=True)
            messenger = _FakeMessenger()
            engine = BoardEngine(store=store, messenger=messenger, clock=lambda: t0)
            snap = engine.publish("room-1", trace_id="t-pub-1", publication_id="pub-1")
            assert snap is not None and len(messenger.messages) == 1
            for task in list(store.scheduled_tasks.values()):
                if task.task_type == "publish_group_board":
                    claimed = store.claim_scheduled_task(task.task_id, at=t0 + timedelta(seconds=60), lease_seconds=60)
                    assert claimed is not None
                    store.complete_scheduled_task(
                        claimed.task_id,
                        trace_id="t-done-1",
                        expected_attempts=claimed.attempts,
                        expected_lease_until=claimed.lease_until,
                    )

        # 5 分钟后：已在看板中的 g1 有人报名（人数更新），不应再触发重发任务
        t1 = t0 + timedelta(minutes=5)
        with using_clock(lambda: t1):
            store.join_game(game_id=g1.game_id, customer_id="u2", display_name="老李", trace_id="t-join-g1")
            store.ensure_game_board_arrangement(g1.game_id, trace_id="t-arr-g1-upd", at=t1, urgent=True, refresh=True)
        pending_after_upd = [
            task for task in store.scheduled_tasks.values()
            if task.task_type == "publish_group_board" and task.status == ScheduledTaskStatus.PENDING
        ]
        assert pending_after_upd == []

        # 10 分钟后：来了未上榜的新局 g2，应合并顺延到 t0 + 45 分钟（19:45）而非立刻 19:10:30 刷屏
        t2 = t0 + timedelta(minutes=10)
        with using_clock(lambda: t2):
            g2, _ = store.create_game(
                conversation_id="dm-2", organizer_id="u3", organizer_name="老王",
                requirement={"game_type": "sichuan_mahjong", "stake": "2", "smoke_preference": "any"},
                known_players=[{"customer_id": "u3", "display_name": "老王", "seat_count": 1}],
                trace_id="t-g2",
            )
            store.ensure_game_board_arrangement(g2.game_id, trace_id="t-arr-g2", at=t2, urgent=False, refresh=True)
        pending_after_new = [
            task for task in store.scheduled_tasks.values()
            if task.task_type == "publish_group_board" and task.status == ScheduledTaskStatus.PENDING
        ]
        assert len(pending_after_new) == 1
        assert pending_after_new[0].due_at == t0 + timedelta(seconds=2700)
    finally:
        if isinstance(store, SQLiteAgentStore):
            store._connection.close()


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_board_45_to_60_min_deterministic_jitter_memory_and_sqlite(tmp_path, backend: str) -> None:
    """配置 45~60 分钟上下界时，下一次看板时刻在区间内按快照确定性抖动，且 Memory/SQLite 行为一致。"""
    from datetime import datetime, timedelta
    from mahjong_agent_runtime.group_chat.models import (
        BoardSnapshot,
        GroupRoomPolicy,
        resolve_board_publish_due_at,
    )
    from mahjong_agent_runtime.models import DEFAULT_TZ

    store = InMemoryAgentStore() if backend == "memory" else SQLiteAgentStore(tmp_path / "board-jitter.sqlite3")
    try:
        policy = GroupRoomPolicy(
            room_id="room-jitter",
            outbound_enabled=True,
            merge_window_seconds=30,
            board_min_publish_interval_seconds=2700,
            board_max_publish_interval_seconds=3600,
            board_skip_published_game_updates=True,
        )
        store.upsert_group_room_policy(policy)
        loaded = store.get_group_room_policy("room-jitter")
        assert loaded is not None
        assert loaded.board_min_publish_interval_seconds == 2700
        assert loaded.board_max_publish_interval_seconds == 3600

        t0 = datetime(2026, 11, 25, 19, 0, tzinfo=DEFAULT_TZ)
        t_change = t0 + timedelta(minutes=5)
        deltas = set()
        for idx in range(6):
            snap = BoardSnapshot(
                snapshot_id=f"snap-jitter-{idx}",
                room_id="room-jitter",
                conversation_id="im:group:room-jitter",
                external_message_id=f"ext-jitter-{idx}",
                rendered_text="当前缺人局",
                items=[],
                created_at=t0,
            )
            due_1 = resolve_board_publish_due_at(loaded, snap, at=t_change, urgent=True, already_published=False)
            due_2 = resolve_board_publish_due_at(loaded, snap, at=t_change, urgent=True, already_published=False)
            assert due_1 is not None and due_1 == due_2
            delta = int((due_1 - t0).total_seconds())
            assert 2700 <= delta <= 3600
            deltas.add(delta)
        assert len(deltas) >= 3
    finally:
        if isinstance(store, SQLiteAgentStore):
            store._connection.close()


def test_reply_review_system_prefix_cache_and_reference_expansion() -> None:
    """独立回复审查把静态合同拆入 system 前缀，跨会话共享稳定前缀且可无损还原引用。"""
    from mahjong_agent_runtime.customer_visible_review import (
        expand_review_transport_references,
        read_reply_review_system_contract,
    )
    from mahjong_agent_runtime.models import AgentAction, ToolResult, UserMessage

    captured: list[list[dict[str, str]]] = []

    class _CapturingReviewClient:
        def complete(self, messages, *, trace_id, timeout_seconds):
            captured.append(messages)
            return json.dumps({
                "approved": True,
                "needs_human": False,
                "reasoning_summary": "安全。",
                "violations": [],
                "item_reviews": [{
                    "item_id": "reply_to_user",
                    "approved": True,
                    "follow_up_commitments": [],
                    "suggested_safe_text": "好的，马上看。",
                    "violations": [],
                }],
            }, ensure_ascii=False)

    runtime = AgentRuntime(
        llm_client=StaticAgentClient([]),
        reply_self_review_enabled=True,
        reply_self_review_client=_CapturingReviewClient(),
    )
    for sender in ("u1", "u2"):
        msg = UserMessage(conversation_id=f"dm:{sender}", sender_id=sender, sender_name=sender, text="今晚有局吗")
        action = AgentAction(goal="答复", objective_status="completed", reasoning_summary="答复", reply_to_user="好的，马上看。")
        result = runtime.action_processor.review_customer_visible_content(
            message=msg,
            trace_id=f"trace-{sender}",
            action=action,
            review_items=[{"item_id": "reply_to_user", "recipient_id": sender, "text": "好的，马上看。"}],
            context_payload={"turn_tool_evidence": [], "previous_tool_results": []},
            review_scope="reply_to_user",
            turn_budget=runtime.review_token_budget,
        )
        assert result is not None and result.allowed is True

    assert len(captured) == 2
    assert len(captured[0]) == 3
    sys_0, user_0 = captured[0][:-1], json.loads(captured[0][-1]["content"])
    sys_1 = captured[1][:-1]
    assert sys_0 == sys_1
    contract = read_reply_review_system_contract(sys_0)
    assert "game_query_strategy_contract" in contract and "review_contract" in contract
    assert "semantic_fidelity_rules" in contract
    assert "game_query_strategy_contract" not in user_0 and "review_contract" not in user_0
    expanded = expand_review_transport_references(user_0, system_message=sys_0)
    assert "game_query_strategy_contract" in expanded and "review_contract" in expanded
    assert set(contract["semantic_fidelity_rules"]).issubset(expanded["semantic_fidelity_contract"]["rules"])


def test_on_demand_thinking_escalation_on_retry_and_review_rejection(monkeypatch) -> None:
    """常规轮主 Agent 与审查均关闭思考；审查打回重规划或审查合同错误时自动升级低强度思考。"""
    from mahjong_agent_runtime.llm import AgentLLMConfig, OpenAICompatibleAgentClient
    from mahjong_agent_runtime.models import AgentAction, ToolResult, UserMessage
    from tests.test_llm_resilience import FakeClock, IncrementalResponse, encoded_response

    monkeypatch.delenv("MAHJONG_LLM_ESCALATE_THINKING_ON_RETRY", raising=False)
    clock = FakeClock()
    main_requests: list[dict] = []
    main_client = OpenAICompatibleAgentClient(
        config=AgentLLMConfig(
            api_key="unit-key", model="deepseek-v4.1-flash", provider="deepseek",
            base_url="https://example.invalid", thinking_mode="disabled",
        ),
        monotonic_fn=clock,
    )
    action_text = json.dumps({
        "goal": "答复顾客",
        "objective_status": "completed",
        "reasoning_summary": "完成",
        "objective_state": {"known_facts": {}},
        "objective_plan": [{"step_id": "s1", "title": "答复", "status": "done"}],
        "plan_revision_reason": "首轮",
        "reply_to_user": "好的。",
        "tool_calls": [],
        "needs_human": False,
        "stop_reason": {"can_stop": True, "why": "已答复", "pending_work": [], "depends_on_tool_results": False},
    }, ensure_ascii=False)

    def main_urlopen(request, *, timeout):
        main_requests.append(json.loads(request.data))
        return IncrementalResponse(clock, [(0.1, encoded_response(action_text))])

    main_client.urlopen = main_urlopen
    runtime = AgentRuntime(llm_client=main_client, store=InMemoryAgentStore())
    msg = UserMessage(conversation_id="dm:u1", sender_id="u1", sender_name="老张", text="今晚有局吗")

    # 常规首步：保持 thinking=disabled
    runtime.action_processor.call_agent_action(
        msg, trace_id="t-normal", built_messages=[{"role": "user", "content": "hi"}],
        step_index=1, budget=runtime.token_budget, run_id="r1", run_version=1,
    )
    assert main_requests[-1]["thinking"] == {"type": "disabled"}

    # 上一步被回复审查打回（即使 ToolResult.allowed=True，只要 result.approved=False 也须升级思考）
    rejected = ToolResult(name="customer_visible_content_review", called=True, allowed=True, result={"approved": False})
    runtime.action_processor.call_agent_action(
        msg, trace_id="t-retry", built_messages=[{"role": "user", "content": "hi"}],
        step_index=2, budget=runtime.token_budget, run_id="r1", run_version=1,
        previous_step_tool_results=[rejected],
    )
    assert main_requests[-1]["thinking"] == {"type": "enabled"}
    assert main_requests[-1]["reasoning_effort"] == "low"

    # 独立回复审查首次返回坏 JSON，自动原地升级思考重试并成功通过
    review_requests: list[dict] = []
    review_replies = iter([
        "not-json",
        json.dumps({
            "approved": True, "needs_human": False, "reasoning_summary": "重试通过", "violations": [],
            "item_reviews": [{"item_id": "reply_to_user", "approved": True, "follow_up_commitments": [],
                              "suggested_safe_text": "好的。", "violations": []}],
        }, ensure_ascii=False),
    ])
    review_client = OpenAICompatibleAgentClient(
        config=AgentLLMConfig(
            api_key="unit-key", model="deepseek-v4.1-flash", provider="deepseek",
            base_url="https://example.invalid", thinking_mode="disabled",
        ),
        monotonic_fn=clock,
    )
    review_client.urlopen = lambda req, *, timeout: (
        review_requests.append(json.loads(req.data))
        or IncrementalResponse(clock, [(0.1, encoded_response(next(review_replies)))])
    )
    runtime_rev = AgentRuntime(
        llm_client=StaticAgentClient([]),
        reply_self_review_enabled=True,
        reply_self_review_client=review_client,
    )
    rev_res = runtime_rev.action_processor.review_customer_visible_content(
        message=msg, trace_id="t-rev-escalate",
        action=AgentAction(goal="答复", objective_status="completed", reasoning_summary="答复", reply_to_user="好的。"),
        review_items=[{"item_id": "reply_to_user", "recipient_id": "u1", "text": "好的。"}],
        context_payload={}, review_scope="reply_to_user", turn_budget=runtime_rev.review_token_budget,
    )
    assert rev_res is not None and rev_res.allowed is True
    assert len(review_requests) == 2
    assert review_requests[0]["thinking"] == {"type": "disabled"}
    assert review_requests[1]["thinking"] == {"type": "enabled"}
    assert review_requests[1]["reasoning_effort"] == "low"


def test_3a_private_direct_skips_input_gate_and_allows_silent_wait(monkeypatch) -> None:
    """3A 默认模式：完整私聊跳过入口分流直进主 Agent，且主 Agent 支持 response_mode=silent 静默等待。"""
    from mahjong_agent_runtime.models import UserMessage
    from scripts import agent_runtime_app as app

    monkeypatch.delenv("MAHJONG_WECHATY_PRIVATE_INPUT_GATE_MODE", raising=False)
    monkeypatch.setattr(app, "run_wechaty_input_gate", lambda *args, **kwargs: pytest.fail("完整私聊不应再调用入口分流"))
    silent_action = json.dumps({
        "goal": "等待顾客说完",
        "objective_status": "waiting_user",
        "reasoning_summary": "顾客仅发了称呼“老板”，先静默等待对方继续发。",
        "objective_state": {"known_facts": {}},
        "objective_plan": [{"step_id": "s1", "title": "静默等待更多输入", "status": "done"}],
        "plan_revision_reason": "对方话未说完",
        "reply_to_user": "",
        "response_mode": "silent",
        "silence_reason": "顾客仅发称呼，静默等待继续输入",
        "tool_calls": [],
        "needs_human": False,
        "stop_reason": {"can_stop": True, "why": "等待顾客继续补充", "pending_work": [], "depends_on_tool_results": False},
    }, ensure_ascii=False)
    runtime = AgentRuntime(llm_client=StaticAgentClient([silent_action]), store=InMemoryAgentStore())
    msg = UserMessage(
        conversation_id="wechaty:contact:guest-3a",
        sender_id="guest-3a",
        sender_name="阿强",
        text="老板",
        message_id="msg-3a-1",
        metadata={"is_room": False},
    )
    routed = app.route_normalized_wechat_message(runtime, msg, trace_id="trace-3a", channel="wechaty", audit={})
    assert routed["routed_to_agent"] is True
    assert routed["audit"]["input_gate"]["decision_source"] == "private_direct_to_agent"
    assert routed["agent_result"]["final_reply"] == ""
    assert routed["agent_result"]["status"] == "waiting_user"


def test_3a_unelapsed_private_fragment_still_calls_input_gate_and_waits(monkeypatch) -> None:
    """相邻反例：3A 模式下私聊碎片聚合静默窗口未到期时，仍须走入口分流并允许 wait_for_more_input。"""
    from datetime import timedelta
    from mahjong_agent_runtime.models import UserMessage, now
    from scripts import agent_runtime_app as app

    monkeypatch.delenv("MAHJONG_WECHATY_PRIVATE_INPUT_GATE_MODE", raising=False)
    gate_calls: list[bool] = []

    def fake_gate(message, *, trace_id, runtime, input_batch=None, quiet_period_elapsed=False):
        gate_calls.append(quiet_period_elapsed)
        return {
            "enabled": True,
            "action": "wait_for_more_input",
            "should_route": False,
            "should_wait": True,
            "category": "operational",
            "confidence": 0.9,
            "reasoning_summary": "仅发了半句，等待下一条碎片。",
            "evidence": [message.text],
            "input_completeness": "incomplete",
            "expects_more_fragments": True,
            "missing_information": ["时间"],
            "errors": [],
        }

    monkeypatch.setattr(app, "run_wechaty_input_gate", fake_gate)
    store = InMemoryAgentStore()
    runtime = AgentRuntime(llm_client=StaticAgentClient([]), store=store)
    stamp = now()
    msg = UserMessage(
        conversation_id="wechaty:contact:frag-3a",
        sender_id="frag-3a",
        sender_name="阿强",
        text="我想订今晚的桌",
        message_id="msg-frag-1",
        sent_at=stamp,
        metadata={"is_room": False},
    )
    res = app.route_user_message_with_aggregation(
        runtime,
        msg,
        trace_id="trace-frag-1",
        channel="wechaty",
        audit={},
    )
    assert gate_calls == [False]
    assert res["routed_to_agent"] is False
    assert res["waiting_for_more_input"] is True
    assert runtime.llm_client.calls == []


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_board_past_start_game_gets_60min_fallback_cleanup_schedule(tmp_path, backend: str) -> None:
    """开启节流后，已在看板中的过点旧局不会立刻刷屏，但满 60 分钟后会安排一次兜底清理刷新。"""
    from datetime import datetime, timedelta
    from mahjong_agent_runtime.group_chat import BoardEngine, GroupRoomPolicy
    from mahjong_agent_runtime.group_chat.board_trigger import schedule_board_start_boundary
    from mahjong_agent_runtime.models import DEFAULT_TZ, ScheduledTaskStatus, using_clock

    class _FakeMessenger:
        def __init__(self) -> None:
            self.messages: list[str] = []

        def send_group_message(self, room_id, text, *, metadata=None):
            self.messages.append(text)
            return f"board-sweep-{len(self.messages)}"

    store = InMemoryAgentStore() if backend == "memory" else SQLiteAgentStore(tmp_path / "board-sweep.sqlite3")
    try:
        t0 = datetime(2026, 11, 25, 19, 0, tzinfo=DEFAULT_TZ)
        with using_clock(lambda: t0):
            store.upsert_group_room_policy(GroupRoomPolicy(
                room_id="room-sweep",
                outbound_enabled=True,
                merge_window_seconds=30,
                board_min_publish_interval_seconds=2700,
                board_max_publish_interval_seconds=3600,
                board_skip_published_game_updates=True,
            ))
            g1, _ = store.create_game(
                conversation_id="dm-sweep", organizer_id="u1", organizer_name="老张",
                requirement={
                    "game_type": "hangzhou_mahjong", "stake": "1", "smoke_preference": "no_smoking",
                    "start_time_kind": "scheduled", "planned_start_at": (t0 + timedelta(minutes=15)).isoformat(),
                },
                known_players=[{"customer_id": "u1", "display_name": "老张", "seat_count": 1}],
                trace_id="t-sweep-g1",
            )
            store.ensure_game_board_arrangement(g1.game_id, trace_id="t-sweep-arr", at=t0, refresh=True)
            engine = BoardEngine(store=store, messenger=_FakeMessenger(), clock=lambda: t0)
            snap = engine.publish("room-sweep", trace_id="t-sweep-pub", publication_id="pub-sweep-1")
            assert snap is not None
            for task in list(store.scheduled_tasks.values()):
                if task.task_type == "publish_group_board":
                    claimed = store.claim_scheduled_task(task.task_id, at=t0 + timedelta(seconds=60), lease_seconds=60)
                    if claimed is not None:
                        store.complete_scheduled_task(
                            claimed.task_id, trace_id="t-sweep-done",
                            expected_attempts=claimed.attempts, expected_lease_until=claimed.lease_until,
                        )
            schedule_board_start_boundary(store, "room-sweep", at=t0, trace_id="t-sweep-boundary")
        pending = [
            task for task in store.scheduled_tasks.values()
            if task.task_type == "publish_group_board" and task.status == ScheduledTaskStatus.PENDING
        ]
        assert len(pending) == 1
        # 原定 19:15 开场过点不立即刷屏，而是兜底顺延到距 19:00 快照满 60 分钟（20:00）清理一次
        assert pending[0].due_at == t0 + timedelta(seconds=3600)
    finally:
        if isinstance(store, SQLiteAgentStore):
            store._connection.close()
