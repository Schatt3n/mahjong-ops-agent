"""验证客户数据域隔离、作用域优先同名消歧、避嫌拦截、ABC 跨会话条件复用与频控（Memory + SQLite 双实现）。"""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

import pytest

from mahjong_agent_runtime.domains.contact_isolation import reset_named_lookup_rate_limits
from mahjong_agent_runtime.domains.tools.gateway import ToolGateway
from mahjong_agent_runtime.group_chat.models import ChannelIdentity
from mahjong_agent_runtime.models import CustomerProfile, CustomerRelationship, ToolCall, now
from mahjong_agent_runtime.stores.memory import InMemoryAgentStore
from mahjong_agent_runtime.stores.sqlite import SQLiteAgentStore


@pytest.fixture(autouse=True)
def _reset_rate_limits() -> None:
    """每个测试用例前重置内存频控窗口，避免测试之间相互干扰。"""
    reset_named_lookup_rate_limits()


def _make_store(kind: str, tmp_path: Path):
    """按参数创建隔离的 Memory 或 SQLite Store 实例。"""
    if kind == "memory":
        return InMemoryAgentStore()
    return SQLiteAgentStore(tmp_path / "contact_directory.sqlite3")


@pytest.mark.parametrize("store_kind", ["memory", "sqlite"])
def test_search_customers_by_name_syncs_tagged_pool_and_blocks_private_contacts(
    store_kind: str, tmp_path: Path
) -> None:
    """已入池且存在同桌关系的牌友可被检索并隐藏老板备注，未打标的私人好友严禁入库或暴露。"""
    store = _make_store(store_kind, tmp_path)
    store.upsert_customer(
        CustomerProfile(
            customer_id="player_b",
            display_name="小周",
            preferred_games=["杭州麻将"],
            preferred_stakes=["1块"],
            contact_scope="mahjong_pool",
            contact_tags=["mahjong_player"],
        )
    )
    store.upsert_customer_relationship(
        CustomerRelationship(
            customer_a_id="player_a",
            customer_b_id="player_b",
            played_together_count=2,
        )
    )

    def fake_directory(query: str, limit: int) -> list[dict]:
        assert query == "阿周"
        assert limit >= 1
        return [
            {
                "channel": "agent-wechat",
                "external_user_id": "player_b",
                "public_name": "小周",
                "private_remark": "麻友-阿周-城西",
                "contact_tags": ["mahjong_player"],
                "pool_authorized": True,
                "is_friend": True,
                "can_private_message": True,
                "private_conversation_id": "wechaty:contact:player_b",
            },
            {
                "channel": "agent-wechat",
                "external_user_id": "private_cousin",
                "public_name": "阿周表哥",
                "private_remark": "表哥-阿周",
                "is_friend": True,
                "can_private_message": True,
            },
        ]

    gateway = ToolGateway(store=store, contact_directory_lookup=fake_directory)
    res = gateway.execute(
        ToolCall(name="search_customers", arguments={"name_query": "阿周"}),
        trace_id="trace-dir-1",
        conversation_id="wechaty:contact:player_a",
        sender_id="player_a",
        sender_name="阿甫",
        step_index=1,
    )

    assert res.called is True and res.allowed is True and res.error is None
    assert res.result["lookup_mode"] == "name_query"
    assert res.result["lookup_status"] == "matched"
    candidates = res.result["candidates"]
    assert len(candidates) == 1
    hit = candidates[0]
    assert hit["customer"]["customer_id"] == "player_b"
    assert hit["customer"]["public_name"] == "小周"
    assert hit["can_private_message"] is True
    assert "played_together" in hit["relation_evidence"]
    assert hit["trusted_proxy_booking_eligible"] is True
    assert "private_remark" in hit["customer"]["private_fields_omitted"]

    # 私人好友绝不能被外部目录查询触发落库，老板私有备注也绝不能泄露给模型。
    assert "private_cousin" not in store.customers
    serialized = json.dumps(res.result, ensure_ascii=False)
    assert "麻友-阿周-城西" not in serialized
    assert "阿周表哥" not in serialized

    # 已有 public_name 与 private_remark 时，外部目录不会覆盖系统里已保存的值。
    override_gateway = ToolGateway(
        store=store,
        contact_directory_lookup=lambda q, lim: [{
            "channel": "agent-wechat",
            "external_user_id": "player_b",
            "public_name": "新昵称不应覆盖",
            "private_remark": "新备注不应覆盖",
            "pool_authorized": True,
            "is_friend": True,
            "can_private_message": True,
        }],
    )
    override_gateway.execute(
        ToolCall(name="search_customers", arguments={"name_query": "阿周"}),
        trace_id="trace-dir-preserve",
        conversation_id="wechaty:contact:player_a",
        sender_id="player_a",
        sender_name="阿甫",
        step_index=2,
    )
    assert store.customers["player_b"].public_name == "小周"
    assert store.customers["player_b"].private_remark == "麻友-阿周-城西"


@pytest.mark.parametrize("store_kind", ["memory", "sqlite"])
def test_search_customers_by_name_disambiguates_same_name_by_relationship_scope(
    store_kind: str, tmp_path: Path
) -> None:
    """牌友池存在两个同名老王时，按与发起人打过牌的作用域自动过滤，唯一命中老王1。"""
    store = _make_store(store_kind, tmp_path)
    store.upsert_customer(
        CustomerProfile(
            customer_id="laowang_1",
            display_name="老王",
            public_name="老王",
            contact_scope="mahjong_pool",
            contact_tags=["mahjong_player"],
        )
    )
    store.upsert_customer(
        CustomerProfile(
            customer_id="laowang_2",
            display_name="老王",
            public_name="老王",
            contact_scope="mahjong_pool",
            contact_tags=["mahjong_player"],
        )
    )
    store.upsert_customer(
        CustomerProfile(
            customer_id="laowang_private",
            display_name="老王",
            public_name="老王",
            contact_scope="private_only",
        )
    )
    store.upsert_customer_relationship(
        CustomerRelationship(
            customer_a_id="player_a",
            customer_b_id="laowang_1",
            played_together_count=3,
        )
    )

    gateway = ToolGateway(store=store)
    res = gateway.execute(
        ToolCall(name="search_customers", arguments={"name_query": "老王"}),
        trace_id="trace-disambiguate",
        conversation_id="wechaty:contact:player_a",
        sender_id="player_a",
        sender_name="阿甲",
        step_index=1,
    )

    assert res.called is True and res.allowed is True
    assert res.result["lookup_status"] == "matched"
    assert res.result["ambiguous"] is False
    ids = [item["customer"]["customer_id"] for item in res.result["candidates"]]
    assert ids == ["laowang_1"]


@pytest.mark.parametrize("store_kind", ["memory", "sqlite"])
def test_avoid_playing_and_no_contact_return_unavailable_and_block_invite_draft(
    store_kind: str, tmp_path: Path
) -> None:
    """避嫌或免打扰牌友在点名检索中返回 unavailable_for_invite 且禁止创建邀约草稿。"""
    store = _make_store(store_kind, tmp_path)
    store.upsert_customer(
        CustomerProfile(
            customer_id="player_a",
            display_name="阿甲",
            public_name="阿甲",
            contact_scope="mahjong_pool",
            contact_tags=["mahjong_player"],
        )
    )
    store.upsert_customer(
        CustomerProfile(
            customer_id="player_b",
            display_name="阿乙",
            public_name="阿乙",
            contact_scope="mahjong_pool",
            contact_tags=["mahjong_player"],
        )
    )
    store.upsert_customer_relationship(
        CustomerRelationship(
            customer_a_id="player_a",
            customer_b_id="player_b",
            played_together_count=2,
            avoid_playing=True,
            avoid_initiated_by_customer_ids=["player_b"],
        )
    )

    gateway = ToolGateway(store=store)
    search_res = gateway.execute(
        ToolCall(name="search_customers", arguments={"name_query": "阿乙"}),
        trace_id="trace-avoid-search",
        conversation_id="wechaty:contact:player_a",
        sender_id="player_a",
        sender_name="阿甲",
        step_index=1,
    )
    assert search_res.result["lookup_status"] == "unavailable_for_invite"
    assert search_res.result["candidates"] == []

    game, _ = store.create_game(conversation_id="wechaty:contact:player_a", requirement={"game_type": "杭州麻将", "stake": "1", "smoke_preference": "烟"}, trace_id="trace-avoid-game", known_players=[{"customer_id": "player_a", "display_name": "阿甲", "seat_count": 1}], registered_by_customer_id="player_a")
    invite_res = gateway.execute(
        ToolCall(
            name="create_invite_drafts",
            arguments={
                "game_id": game.game_id,
                "invitations": [{"customer_id": "player_b", "display_name": "阿乙", "message_text": "1块有烟来不来？"}],
            },
        ),
        trace_id="trace-avoid-invite",
        conversation_id="wechaty:contact:player_a",
        sender_id="player_a",
        sender_name="阿甲",
        step_index=2,
    )
    assert invite_res.allowed is False and invite_res.called is False
    assert invite_res.result["validation_error"]["code"] == "candidate_unavailable_for_invite"


@pytest.mark.parametrize("store_kind", ["memory", "sqlite"])
def test_abc_cross_session_declined_condition_blocks_repeat_outreach_but_allows_matching_game(
    store_kind: str, tmp_path: Path
) -> None:
    """ABC 场景：B 拒 A 的 1 块有烟局并说明不打有烟只打 5 毛后，C 同条件问 B 被拦截，D 组 5 毛无烟局则放行。"""
    store = _make_store(store_kind, tmp_path)
    room_id = "44365102698@chatroom"
    for cid, name in [("player_a", "阿甲"), ("player_b", "阿乙"), ("player_c", "阿丙"), ("player_d", "阿丁")]:
        store.upsert_customer(
            CustomerProfile(
                customer_id=cid,
                display_name=name,
                public_name=name,
                contact_scope="mahjong_pool",
                contact_tags=["mahjong_player"],
            )
        )
        store.upsert_channel_identity(
            ChannelIdentity(
                channel="agent-wechat",
                external_user_id=cid,
                customer_id=cid,
                public_name=name,
                private_conversation_id=f"wechaty:contact:{cid}",
                can_private_message=True,
                is_friend=True,
            )
        )
        if cid != "player_b":
            # A/C/D 均为同一托管群的活跃成员。
            store.upsert_channel_observation(
                {
                    "channel": "agent-wechat",
                    "source_message_id": f"group_member_{cid}",
                    "trace_id": f"trace-group-{cid}",
                    "conversation_id": f"wechaty:room:{room_id}",
                    "room_id": room_id,
                    "room_topic": "杭州麻友群",
                    "sender_id": cid,
                    "sender_name": name,
                    "message_text": "在的",
                    "message_type": 7,
                    "is_room": True,
                    "self_message": False,
                    "route_status": "analyzed",
                    "route_mode": "managed_group",
                    "route_reason": "member_discussion",
                    "semantic_action": "ignore",
                    "semantic_category": "member_discussion",
                    "semantic_confidence": 0.9,
                    "business_message_detected": False,
                    "payload": {},
                    "received_at": now().isoformat(),
                }
            )

    # B 在公共群发了“有人打麻将吗？”（记录到渠道观察表，作为同群近期公开约牌证据）。
    store.upsert_channel_observation(
        {
            "channel": "agent-wechat",
            "source_message_id": "group_msg_b_1",
            "trace_id": "trace-group-b",
            "conversation_id": f"wechaty:room:{room_id}",
            "room_id": room_id,
            "room_topic": "杭州麻友群",
            "sender_id": "player_b",
            "sender_name": "阿乙",
            "message_text": "有人打麻将吗？",
            "message_type": 7,
            "is_room": True,
            "self_message": False,
            "route_status": "processed",
            "route_mode": "managed_group",
            "route_reason": "query",
            "semantic_action": "query",
            "semantic_category": "operational",
            "semantic_confidence": 0.95,
            "business_message_detected": True,
            "payload": {},
            "received_at": now().isoformat(),
        }
    )

    gateway = ToolGateway(store=store)
    game_a, _ = store.create_game(conversation_id="wechaty:contact:player_a", requirement={
            "game_type": "杭州麻将",
            "stake": "1",
            "smoke_preference": "烟",
            "start_time_kind": "when_full",
            "duration_hours": 5,
        }, trace_id="trace-game-a", known_players=[{"customer_id": "player_a", "display_name": "阿甲", "seat_count": 3}], registered_by_customer_id="player_a")

    # A 查 B：命中同群近期公开约牌作用域，允许邀约。
    res_a = gateway.execute(
        ToolCall(name="search_customers", arguments={"name_query": "阿乙", "game_id": game_a.game_id}),
        trace_id="trace-a-search-b",
        conversation_id="wechaty:contact:player_a",
        sender_id="player_a",
        sender_name="阿甲",
        step_index=1,
    )
    assert res_a.result["lookup_status"] == "matched"
    assert [c["customer"]["customer_id"] for c in res_a.result["candidates"]] == ["player_b"]
    assert "shared_group_recent_play_intent" in res_a.result["candidates"][0]["relation_evidence"]

    # 老板向 B 发邀约，B 回复：我不打有烟的，只打 5 毛的。
    invite_a = gateway.execute(
        ToolCall(
            name="create_invite_drafts",
            arguments={
                "game_id": game_a.game_id,
                "invitations": [{"customer_id": "player_b", "display_name": "阿乙", "message_text": "1块有烟371，人齐开，打5小时来吗？"}],
            },
        ),
        trace_id="trace-a-invite-b",
        conversation_id="wechaty:contact:player_a",
        sender_id="player_a",
        sender_name="阿甲",
        step_index=2,
    )
    assert invite_a.allowed is True and invite_a.called is True

    reply_b = gateway.execute(
        ToolCall(
            name="record_candidate_reply",
            arguments={
                "game_id": game_a.game_id,
                "customer_id": "player_b",
                "display_name": "阿乙",
                "status": "declined",
                "declined_conditions": {
                    "smoke_preference": "无烟",
                    "rejected_smoke": "烟",
                    "preferred_stakes": ["0.5"],
                    "public_condition_summary": "不打有烟的，只打5毛的",
                },
            },
        ),
        trace_id="trace-b-decline",
        conversation_id="wechaty:contact:player_b",
        sender_id="player_b",
        sender_name="阿乙",
        step_index=1,
    )
    assert reply_b.allowed is True and reply_b.called is True
    assert reply_b.result["recorded_session_constraint"]["smoke_preference"] == "无烟"

    # C 也组 1 块有烟 371 让老板问 B：检索直接拦截并返回客观条件摘要，强行建邀约草稿也会被拒。
    game_c, _ = store.create_game(conversation_id="wechaty:contact:player_c", requirement={
            "game_type": "杭州麻将",
            "stake": "1",
            "smoke_preference": "烟",
            "start_time_kind": "when_full",
            "duration_hours": 5,
        }, trace_id="trace-game-c", known_players=[{"customer_id": "player_c", "display_name": "阿丙", "seat_count": 3}], registered_by_customer_id="player_c")
    res_c = gateway.execute(
        ToolCall(name="search_customers", arguments={"name_query": "阿乙", "game_id": game_c.game_id}),
        trace_id="trace-c-search-b",
        conversation_id="wechaty:contact:player_c",
        sender_id="player_c",
        sender_name="阿丙",
        step_index=1,
    )
    assert res_c.result["lookup_status"] == "condition_incompatible"
    assert res_c.result["candidates"] == []
    incompat = res_c.result["incompatible_candidates"]
    assert len(incompat) == 1
    assert "smoke_preference_mismatch" in incompat[0]["conflict_reasons"]
    assert "不打有烟的" in incompat[0]["known_condition_summary"]

    invite_c = gateway.execute(
        ToolCall(
            name="create_invite_drafts",
            arguments={
                "game_id": game_c.game_id,
                "invitations": [{"customer_id": "player_b", "display_name": "阿乙", "message_text": "1块有烟371，5小时来不？"}],
            },
        ),
        trace_id="trace-c-invite-b",
        conversation_id="wechaty:contact:player_c",
        sender_id="player_c",
        sender_name="阿丙",
        step_index=2,
    )
    assert invite_c.allowed is False and invite_c.called is False
    assert invite_c.result["validation_error"]["code"] == "candidate_session_condition_conflict"

    # 相邻反例：D 组 5 毛无烟局找 B，与 B 刚表达的条件匹配，应放行并可创建邀约草稿。
    game_d, _ = store.create_game(conversation_id="wechaty:contact:player_d", requirement={
            "game_type": "杭州麻将",
            "stake": "0.5",
            "smoke_preference": "无烟",
            "start_time_kind": "when_full",
            "duration_hours": 5,
        }, trace_id="trace-game-d", known_players=[{"customer_id": "player_d", "display_name": "阿丁", "seat_count": 3}], registered_by_customer_id="player_d")
    res_d = gateway.execute(
        ToolCall(name="search_customers", arguments={"name_query": "阿乙", "game_id": game_d.game_id}),
        trace_id="trace-d-search-b",
        conversation_id="wechaty:contact:player_d",
        sender_id="player_d",
        sender_name="阿丁",
        step_index=1,
    )
    assert res_d.result["lookup_status"] == "matched"
    assert [c["customer"]["customer_id"] for c in res_d.result["candidates"]] == ["player_b"]


def test_named_lookup_rate_limit_blocks_enumeration_burst(monkeypatch: pytest.MonkeyPatch) -> None:
    """单会话短时间内高频点名查人应触发频控阻断，防止提示词注入遍历通讯录。"""
    monkeypatch.setenv("MAHJONG_NAMED_LOOKUP_MAX_PER_WINDOW", "2")
    store = InMemoryAgentStore()
    gateway = ToolGateway(store=store)
    for idx in range(2):
        res = gateway.execute(
            ToolCall(name="search_customers", arguments={"name_query": f"测试{idx}"}),
            trace_id=f"trace-rl-{idx}",
            conversation_id="wechaty:contact:probe_sender",
            sender_id="probe_sender",
            sender_name="探测者",
            step_index=idx + 1,
        )
        assert res.allowed is True

    blocked = gateway.execute(
        ToolCall(name="search_customers", arguments={"name_query": "测试3"}),
        trace_id="trace-rl-3",
        conversation_id="wechaty:contact:probe_sender",
        sender_id="probe_sender",
        sender_name="探测者",
        step_index=3,
    )
    assert blocked.allowed is False and blocked.called is False
    assert blocked.error == "named_lookup_rate_limited"


def test_lookup_wechat_contact_directory_filters_untagged_and_groups(monkeypatch: pytest.MonkeyPatch) -> None:
    """应用层微信目录适配器只返回带牌友标记的个人好友，拦截群聊与未打标的老板私人好友。"""
    import scripts.agent_runtime_app as app

    monkeypatch.setenv("MAHJONG_WECHATY_OUTBOUND_BASE_URL", "http://127.0.0.1:8793")
    monkeypatch.delenv("MAHJONG_WECHAT_DIRECTORY_UNFILTERED", raising=False)
    monkeypatch.setattr(
        app,
        "wechat_console_bridge",
        lambda path, **kwargs: (
            {
                "ok": True,
                "candidates": [
                    {
                        "id": "44365102698@chatroom",
                        "kind": "group",
                        "displayName": "麻友群",
                        "nickname": "麻友群",
                    },
                    {
                        "id": "wxid_private_friend",
                        "kind": "direct",
                        "displayName": "大学同学-阿任",
                        "remark": "大学同学-阿任",
                        "nickname": "阿任私号",
                    },
                    {
                        "id": "wxid_tagged_player",
                        "kind": "direct",
                        "displayName": "麻友-阿任",
                        "remark": "麻友-阿任",
                        "nickname": "Uzenxu",
                    },
                ],
            },
            200,
        ),
    )

    rows = app.lookup_wechat_contact_directory("阿任", limit=8)
    assert len(rows) == 1
    assert rows[0]["external_user_id"] == "wxid_tagged_player"
    assert rows[0]["public_name"] == "Uzenxu"
    assert rows[0]["private_remark"] == "麻友-阿任"
    assert rows[0]["pool_authorized"] is True


@pytest.mark.parametrize("store_kind", ["memory", "sqlite"])
def test_issue17_requester_can_leave_without_cancelling_other_seats(store_kind: str, tmp_path: Path) -> None:
    """甲个人退席，乙丙保持原桌；甲取消整桌的尝试被拦截。"""
    store = _make_store(store_kind, tmp_path)
    gateway = ToolGateway(store=store)
    req = {
        "game_type": "杭州麻将",
        "stake": "1",
        "smoke_preference": "无烟",
        "duration_hours": 4,
        "start_time": "20:00",
    }

    game_abc, _ = store.create_game(
        conversation_id="wechaty:contact:player_a",
        requirement=req,
        known_players=[
            {"customer_id": "player_a", "display_name": "阿甲"},
            {"customer_id": "player_b", "display_name": "阿乙"},
            {"customer_id": "player_c", "display_name": "阿丙"},
        ],
        registered_by_customer_id="player_a",
        trace_id="trace-abc-create",
    )
    cancel_blocked = gateway.execute(
        ToolCall(name="update_game_status", arguments={"game_id": game_abc.game_id, "status": "cancelled", "reason": "我不打了"}),
        trace_id="trace-abc-cancel",
        conversation_id="wechaty:contact:player_a",
        sender_id="player_a",
        sender_name="阿甲",
        step_index=1,
    )
    assert cancel_blocked.allowed is False
    assert "other confirmed participants remain" in str(cancel_blocked.error)

    leave_ok = gateway.execute(
        ToolCall(
            name="record_candidate_reply",
            arguments={"game_id": game_abc.game_id, "customer_id": "player_a", "display_name": "阿甲", "status": "declined"},
        ),
        trace_id="trace-abc-leave",
        conversation_id="wechaty:contact:player_a",
        sender_id="player_a",
        sender_name="阿甲",
        step_index=2,
    )
    assert leave_ok.called is True and leave_ok.allowed is True
    updated_abc = store.require_game(game_abc.game_id)
    assert updated_abc.status.value == "forming"
    assert updated_abc.remaining_seats() == 2
    assert updated_abc.active_participant_ids() == {"player_b", "player_c"}


@pytest.mark.parametrize("store_kind", ["memory", "sqlite"])
def test_issue17_proxy_cannot_duplicate_seat_on_overlapping_game(store_kind: str, tmp_path: Path) -> None:
    """与阿乙的熟客关系不能覆盖他已在原桌的席位。"""
    store = _make_store(store_kind, tmp_path)
    store.upsert_customer(CustomerProfile("player_b", "阿乙"))
    store.upsert_customer_relationship(
        CustomerRelationship(customer_a_id="player_a", customer_b_id="player_b", played_together_count=3)
    )
    gateway = ToolGateway(store=store)
    conversation_id = "wechaty:contact:player_a"
    start = now() + timedelta(hours=1)
    requirement = {
        "game_type": "杭州麻将",
        "stake": "1",
        "smoke_preference": "无烟",
        "duration_hours": 4,
        "planned_start_at": start.isoformat(),
    }
    old_game, _ = store.create_game(
        conversation_id=conversation_id, requirement=requirement, registered_by_customer_id="player_a",
        known_players=[
            {"customer_id": "player_a", "display_name": "阿甲"},
            {"customer_id": "player_b", "display_name": "阿乙"},
            {"customer_id": "player_c", "display_name": "阿丙"},
        ],
        trace_id="original-game",
    )
    left = gateway.execute(
        ToolCall("record_candidate_reply", {
            "game_id": old_game.game_id, "customer_id": "player_a", "display_name": "阿甲", "status": "declined",
        }),
        trace_id="requester-leave", conversation_id=conversation_id,
        sender_id="player_a", sender_name="阿甲", step_index=1,
    )
    assert left.allowed and left.called
    old_game = store.require_game(old_game.game_id)
    assert old_game.active_participant_ids() == {"player_b", "player_c"}
    before = old_game.to_dict()
    tasks_before = {task_id: task.to_dict() for task_id, task in store.scheduled_tasks.items()}

    denied = gateway.execute(
        ToolCall("create_game", {
            "requirement": {**requirement, "planned_start_at": (start + timedelta(minutes=90)).isoformat()},
            "known_players": [{"customer_id": "player_b", "display_name": "阿乙"}],
        }),
        trace_id="overlapping-proxy", conversation_id=conversation_id,
        sender_id="player_a", sender_name="阿甲", step_index=1,
    )
    assert not denied.allowed and not denied.called
    assert denied.result["validation_error"]["code"] == "overlapping_companion_seat"
    assert not denied.state_transitions and set(store.games) == {old_game.game_id}
    assert store.require_game(old_game.game_id).to_dict() == before
    assert not store.invite_drafts and not store.outbound_message_drafts
    assert {task_id: task.to_dict() for task_id, task in store.scheduled_tasks.items()} == tasks_before


@pytest.mark.parametrize("store_kind", ["memory", "sqlite"])
def test_issue17_trusted_proxy_seats_beneficiary_as_173(store_kind: str, tmp_path: Path) -> None:
    """核验纯代约入席、看板和招募；禁止空桌和替未核验牌友占座。"""
    from mahjong_agent_runtime.group_chat.board_engine import BoardEngine

    store = _make_store(store_kind, tmp_path)
    for cid, name in [
        ("player_a", "阿甲"),
        ("player_b", "阿乙"),
        ("player_x", "阿陌"),
        ("player_w", "老王"),
    ]:
        store.upsert_customer(
            CustomerProfile(
                customer_id=cid,
                display_name=name,
                public_name=name,
                contact_scope="mahjong_pool",
                contact_tags=["mahjong_player"],
            )
        )
    # 阿甲与阿乙同桌打过 3 次（可代约）；阿甲与阿陌无同桌记录（不可代约）；阿甲与老王避嫌，阿乙与老王不避嫌。
    store.upsert_customer_relationship(
        CustomerRelationship(customer_a_id="player_a", customer_b_id="player_b", played_together_count=3)
    )
    store.upsert_customer_relationship(
        CustomerRelationship(customer_a_id="player_a", customer_b_id="player_w", avoid_playing=True)
    )
    gateway = ToolGateway(store=store)
    req = {
        "game_type": "杭州麻将",
        "stake": "1",
        "smoke_preference": "无烟",
        "duration_hours": 4,
    }

    # 使用同一条件验证空桌和未经授权代占都在写入前被拦截。
    zero_blocked = gateway.execute(
        ToolCall(name="create_game", arguments={"requirement": {**req, "start_time": "21:00"}, "known_players": []}),
        trace_id="trace-zero-blocked",
        conversation_id="wechaty:contact:player_a",
        sender_id="player_a",
        sender_name="阿甲",
        step_index=3,
    )
    assert zero_blocked.allowed is False and "0-seat empty table is forbidden" in str(zero_blocked.error)

    stranger_blocked = gateway.execute(
        ToolCall(
            name="create_game",
            arguments={
                "requirement": {**req, "start_time": "21:00"},
                "known_players": [{"customer_id": "player_x", "display_name": "阿陌"}],
            },
        ),
        trace_id="trace-stranger-blocked",
        conversation_id="wechaty:contact:player_a",
        sender_id="player_a",
        sender_name="阿甲",
        step_index=4,
    )
    assert stranger_blocked.allowed is False and "tool subject mismatch" in str(stranger_blocked.error)

    assert not store.games

    # 阿乙此时没有其他席位，纯代约只为阿乙占一席。
    proxy_create = gateway.execute(
        ToolCall(
            name="create_game",
            arguments={
                "requirement": {**req, "start_time": "21:30"},
                "known_players": [{"customer_id": "player_b", "display_name": "阿乙"}],
            },
        ),
        trace_id="trace-proxy-173",
        conversation_id="wechaty:contact:player_a",
        sender_id="player_a",
        sender_name="阿甲",
        step_index=5,
    )
    assert proxy_create.called is True and proxy_create.allowed is True
    proxy_game_id = proxy_create.result["game"]["game_id"]
    proxy_game = store.require_game(proxy_game_id)
    assert [(p.customer_id, p.status, p.source, p.registered_by_customer_id) for p in proxy_game.participants] == [
        ("player_b", "joined", "trusted_proxy", "player_a")
    ]
    assert proxy_game.remaining_seats() == 3
    rendered = BoardEngine._render_game(
        1,
        proxy_game,
        registration={"planned_start_passed": False, "registration_expired": False, "self_recruitment": False},
    )
    assert "173" in rendered and "074" not in rendered

    invite_wang = gateway.execute(
        ToolCall(
            name="create_invite_drafts",
            arguments={
                "game_id": proxy_game_id,
                "invitations": [
                    {
                        "customer_id": "player_w",
                        "display_name": "老王",
                        "message_text": "老王，今晚9点半1块无烟杭州麻将打4小时，打吗？",
                    }
                ],
            },
        ),
        trace_id="trace-proxy-invite-w",
        conversation_id="wechaty:contact:player_a",
        sender_id="player_a",
        sender_name="阿甲",
        step_index=6,
    )
    assert invite_wang.called is True and invite_wang.allowed is True


def test_issue17_duration_rejection_does_not_deadlock_consistency_check() -> None:
    """Issue #17：前序被要求去掉 duration_hours 重试后，不应再与前序 search_current_games 的 duration_hours 冲突死锁。"""
    from mahjong_agent_runtime.models import ToolResult
    from mahjong_agent_runtime.tool_consistency import validate_tool_call_consistency

    previous = [
        ToolResult(
            name="search_current_games",
            called=True,
            allowed=True,
            result={"requirement": {"game_type": "hangzhou_mahjong", "stake": "1", "smoke_preference": "no_smoking", "duration_hours": 4}},
        ),
        ToolResult(
            name="create_game",
            called=False,
            allowed=False,
            error="本次未建局。没有核实到本人约定的固定时长或明确上限。去掉 duration_hours、duration、max_duration_hours 和 duration_kind=fixed，保留已核实的其他建局条件后重试。",
            result={},
        ),
    ]
    retry_call = ToolCall(
        name="create_game",
        arguments={
            "requirement": {"game_type": "hangzhou_mahjong", "stake": "1", "smoke_preference": "no_smoking"},
            "known_players": [],
        },
    )
    assert validate_tool_call_consistency(retry_call, previous) is None


@pytest.mark.parametrize("store_kind", ["memory", "sqlite"])
@pytest.mark.parametrize("player_patch,terms_patch", [
    ({"seat_count": 2}, {}),
    ({"known_member_ids": ["b", "unverified"]}, {}),
    ({"anonymous_seat_count": 1}, {}),
    ({}, {"known_player_count": 2}),
])
def test_proxy_only_authorizes_one_identified_seat(store_kind, tmp_path, player_patch, terms_patch):
    """核验通过的单人代约也不能夹带额外名额、其他牌友或匿名同行。"""
    store = _make_store(store_kind, tmp_path)
    store.upsert_customer(CustomerProfile("b", "阿乙"))
    store.upsert_customer_relationship(CustomerRelationship("a", "b", played_together_count=1))
    result = ToolGateway(store).execute(
        ToolCall("create_game", {
            "requirement": {"game_type": "hangzhou_mahjong", "stake": "1", **terms_patch},
            "known_players": [{"customer_id": "b", "display_name": "阿乙", **player_patch}],
        }),
        trace_id="proxy-extra", conversation_id="a-chat", sender_id="a", sender_name="阿甲", step_index=1,
    )
    assert not result.called and not result.allowed and "tool subject mismatch" in str(result.error)
    assert not store.games and not store.invite_drafts and not store.scheduled_tasks


@pytest.mark.parametrize("store_kind", ["memory", "sqlite"])
def test_same_proxy_repeated_request_cannot_duplicate_beneficiary_game(store_kind, tmp_path):
    """同一会话用不同消息重复替同一人建桌，也只能落一张有效桌。"""
    store = _make_store(store_kind, tmp_path)
    store.upsert_customer(CustomerProfile("b", "阿乙"))
    store.upsert_customer_relationship(CustomerRelationship("a", "b", played_together_count=1))
    gateway = ToolGateway(store)
    call = ToolCall("create_game", {
        "requirement": {"game_type": "hangzhou_mahjong", "stake": "1", "start_time_kind": "asap_when_full"},
        "known_players": [{"customer_id": "b", "display_name": "阿乙", "status": "confirmed", "source": "self"}],
    })
    first, repeated = [
        gateway.execute(call, trace_id=source, source_message_id=source, conversation_id="a-chat",
                        sender_id="a", sender_name="阿甲", step_index=1)
        for source in ("first-proxy", "repeated-proxy")
    ]
    assert first.allowed and first.called
    assert not repeated.allowed and "active game already exists" in str(repeated.error)
    assert list(store.games) == [first.result["game"]["game_id"]]
    seat, = store.require_game(first.result["game"]["game_id"]).participants
    assert (seat.customer_id, seat.status, seat.source, seat.seat_count) == ("b", "joined", "trusted_proxy", 1)


@pytest.mark.parametrize("store_kind", ["memory", "sqlite"])
def test_proxy_recruitment_matches_only_seated_players_and_excludes_requester(store_kind, tmp_path):
    """甲代乙建局，按乙的同桌限制找人，甲本人及与乙避嫌的人都排除。"""
    store = _make_store(store_kind, tmp_path)
    for cid in ("a", "b", "c", "d"):
        store.upsert_customer(CustomerProfile(cid, cid, preferred_games=["hangzhou_mahjong"], preferred_stakes=["1"]))
    store.upsert_customer_relationship(CustomerRelationship("a", "b", played_together_count=1))
    store.upsert_customer_relationship(CustomerRelationship("a", "c", avoid_playing=True))
    store.upsert_customer_relationship(CustomerRelationship("b", "d", avoid_playing=True))
    game, _ = store.create_game(
        conversation_id="a-chat", requirement={"game_type": "hangzhou_mahjong", "stake": "1"},
        known_players=[{"customer_id": "b", "display_name": "阿乙"}],
        registered_by_customer_id="a", trace_id="proxy-creation",
    )
    result = ToolGateway(store).execute(
        ToolCall("search_customers", {"game_id": game.game_id, "exclude_customer_ids": ["a"]}),
        trace_id="proxy-recruit", conversation_id="a-chat", sender_id="a", sender_name="阿甲", step_index=1,
    )
    assert result.allowed and result.called
    assert [row["customer"]["customer_id"] for row in result.result["candidates"]] == ["c"]
