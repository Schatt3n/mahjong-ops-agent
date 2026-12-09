"""单向避嫌提前提醒与隐私隔离的完整上下文双实现测试集。

每条用例均构建完整的对话前文、客户档案、关系来源与在场牌局状态，覆盖：
1. 本人主动发起的长期避嫌：查局时过滤出正常 matches，但在 self_avoided_game_notices
   中仅透出本人避嫌对象的公开昵称，绝不泄露无关第三人或私有备注；
2. 本人当轮通过任务记忆（record_user_memory）记下的避嫌：同样受控透出；
3. 反例：对方单向私下避嫌本人时，静默过滤且绝不生成任何避嫌提醒；
4. 反例：来源未区分的历史无向避嫌记录，按隐私优先保守不披露；
5. 双向避嫌：仅基于本人已知避嫌透出公开昵称，并携带禁止透露对方态度的策略声明；
6. 条件不匹配的局不会无关触发避嫌提醒；
7. SQLite 持久化往返与上下文投影完整性校验。
"""

from __future__ import annotations

from datetime import datetime, timedelta
import json

import pytest

from mahjong_agent_runtime import (
    AgentContextBuilder,
    CustomerProfile,
    CustomerRelationship,
    InMemoryAgentStore,
    SQLiteAgentStore,
    ToolCall,
    ToolGateway,
    UserMessage,
)
from mahjong_agent_runtime.models import ConversationRole, ConversationTurn, DEFAULT_TZ, using_clock

NOW = datetime(2026, 12, 9, 15, 0, tzinfo=DEFAULT_TZ)
TONIGHT_1830 = datetime(2026, 12, 9, 18, 30, tzinfo=DEFAULT_TZ)


@pytest.fixture(params=["memory", "sqlite"])
def store(request, tmp_path):
    """在内存与 SQLite 双实现上对称验证单向避嫌与隐私隔离。"""
    instance = (
        InMemoryAgentStore()
        if request.param == "memory"
        else SQLiteAgentStore(tmp_path / "directional_avoid.sqlite3")
    )
    yield instance
    if isinstance(instance, SQLiteAgentStore):
        instance._connection.close()


def _seed_venue_context(store) -> str:
    """构建完整门店背景：三位客户档案（含私密备注）以及一桌 18:30 杭麻 272 局。"""
    store.configure_rooms(["room_1", "room_2"])
    store.upsert_customer(
        CustomerProfile(
            customer_id="cust_aming",
            display_name="阿明",
            public_name="阿明",
            private_remark="常客阿明_手机尾号1234",
            preferred_games=["杭州麻将"],
            preferred_stakes=["1"],
            smoke_preference="no_smoke",
        )
    )
    store.upsert_customer(
        CustomerProfile(
            customer_id="cust_xingyue",
            display_name="星月",
            public_name="星月",
            private_remark="星月_私密备注_绝不可外泄",
            preferred_games=["杭州麻将"],
            preferred_stakes=["1"],
            smoke_preference="no_smoke",
        )
    )
    store.upsert_customer(
        CustomerProfile(
            customer_id="cust_zhao",
            display_name="小赵",
            public_name="小赵",
            private_remark="小赵_无关第三人私密备注",
            preferred_games=["杭州麻将"],
            preferred_stakes=["1"],
            smoke_preference="no_smoke",
        )
    )
    game, _ = store.create_game(
        conversation_id="conv_xingyue",
        organizer_id="cust_xingyue",
        organizer_name="星月",
        requirement={
            "game_type": "杭州麻将",
            "stake": "1",
            "smoke_preference": "no_smoke",
            "time_slot": "今晚18:30",
            "planned_start_at": TONIGHT_1830.isoformat(),
        },
        known_players=[
            {"customer_id": "cust_xingyue", "display_name": "星月", "status": "confirmed"},
            {"customer_id": "cust_zhao", "display_name": "小赵", "status": "confirmed"},
        ],
        trace_id="seed_game_xingyue",
    )
    return game.game_id


def _append_prior_self_avoid_turns(store, conversation_id: str) -> None:
    """补充前文完整对话：阿明此前明确向老板表示不想和星月一起打。"""
    store.append_turn(
        conversation_id,
        ConversationTurn(
            role=ConversationRole.USER,
            trace_id="prior_avoid_1",
            sender_id="cust_aming",
            sender_name="阿明",
            content="老板，以后帮我组局尽量避开星月哈，上次打得不太顺不太想和她一桌",
            occurred_at=NOW - timedelta(days=2),
        ),
    )
    store.append_turn(
        conversation_id,
        ConversationTurn(
            role=ConversationRole.ASSISTANT,
            trace_id="prior_avoid_1",
            sender_id="owner",
            content="好的，我记着",
            occurred_at=NOW - timedelta(days=2) + timedelta(minutes=1),
        ),
    )


def test_self_initiated_long_term_avoid_surfaces_public_name_only_and_protects_third_party(store) -> None:
    """正例：本人明确发起的长期避嫌在查局时受控透出公开昵称，同时保护无关第三人与私密备注。"""
    with using_clock(lambda: NOW):
        game_id = _seed_venue_context(store)
        _append_prior_self_avoid_turns(store, "conv_aming")
        store.upsert_customer_relationship(
            CustomerRelationship(
                customer_a_id="cust_aming",
                customer_b_id="cust_xingyue",
                avoid_playing=True,
                avoid_initiated_by_customer_ids=["cust_aming"],
                notes="阿明私下提过不和星月打_内部备注",
            )
        )

        gateway = ToolGateway(store)
        result = gateway.execute(
            ToolCall(
                name="search_current_games",
                arguments={
                    "requirement": {
                        "game_type": "杭州麻将",
                        "stake": "1",
                        "smoke_preference": "no_smoke",
                        "planned_start_at": TONIGHT_1830.isoformat(),
                    }
                },
            ),
            trace_id="trace_self_avoid_query",
            conversation_id="conv_aming",
            sender_id="cust_aming",
            sender_name="阿明",
            step_index=0,
        )

        assert result.allowed is True
        # 避嫌桌绝不混入普通可推荐 matches，避免误导直接入座。
        assert result.result["matches"] == []
        assert result.result["alternatives"] == []

        notices = result.result.get("self_avoided_game_notices")
        assert isinstance(notices, list) and len(notices) == 1
        notice = notices[0]
        assert notice["game_id"] == game_id
        assert notice["remaining_seats"] == 2
        assert notice["self_avoided_participants"] == ["星月"]
        assert notice["disclosure_policy"] == "only_mention_self_avoided_public_name_never_disclose_other_party_avoidance"

        # 确认无关第三人（小赵）、客户 ID 与私密备注均未泄露进工具回执。
        serialized = json.dumps(result.result, ensure_ascii=False)
        assert "小赵" not in serialized
        assert "cust_xingyue" not in serialized
        assert "私密备注" not in serialized
        assert "内部备注" not in serialized

        # 确认上下文构建器完整保留 self_avoided_game_notices 与双重合规条款。
        builder = AgentContextBuilder(store, gateway)
        ctx = builder.build(
            UserMessage(
                conversation_id="conv_aming",
                sender_id="cust_aming",
                sender_name="阿明",
                text="老板，今晚六点半那桌杭麻还有位吗？",
                message_id="msg_aming_1",
                sent_at=NOW,
            ),
            trace_id="trace_self_avoid_ctx",
            previous_tool_results=[result],
        )
        assert "self_initiated_avoid_notice_exception" in ctx.payload["customer_visibility_contract"]
        assert "Do not confirm, deny, quote, paraphrase, or hint" in ctx.payload["customer_visibility_contract"]["relationship_rule"]
        projected_evidence = ctx.payload["turn_tool_evidence"][0]["result"]
        assert projected_evidence["self_avoided_game_notices"][0]["self_avoided_participants"] == ["星月"]


def test_self_initiated_task_memory_avoid_surfaces_notice(store) -> None:
    """正例：本人在当前会话通过任务记忆记录不想和某人同桌，查局时同样受控提醒。"""
    with using_clock(lambda: NOW):
        game_id = _seed_venue_context(store)
        _append_prior_self_avoid_turns(store, "conv_aming")
        gateway = ToolGateway(store)
        # 先把本人避嫌记录写入当前会话任务记忆。
        store.record_task_memory(
            conversation_id="conv_aming",
            customer_id="cust_aming",
            memory_type="relationship",
            field="avoid_playing",
            value=True,
            target_customer_id="cust_xingyue",
            evidence="阿明刚明确说不想和星月一起打",
            confidence=0.95,
            risk_level="medium",
            trace_id="trace_mem_avoid",
        )

        search_result = gateway.execute(
            ToolCall(
                name="search_current_games",
                arguments={"requirement": {"game_type": "杭州麻将", "stake": "1"}},
            ),
            trace_id="trace_mem_avoid_search",
            conversation_id="conv_aming",
            sender_id="cust_aming",
            sender_name="阿明",
            step_index=0,
        )
        assert search_result.result["matches"] == []
        notices = search_result.result.get("self_avoided_game_notices") or []
        assert len(notices) == 1
        assert notices[0]["game_id"] == game_id
        assert notices[0]["self_avoided_participants"] == ["星月"]


def test_other_party_initiated_avoid_remains_strictly_confidential(store) -> None:
    """关键反例：星月私下表示不想和阿明打（阿明不知情），对阿明查局必须静默过滤且绝不透出提醒。"""
    with using_clock(lambda: NOW):
        _seed_venue_context(store)
        # 前文是星月在自己私聊里对老板说不想和阿明打，阿明的私聊完全没有这段上下文。
        store.append_turn(
            "conv_xingyue",
            ConversationTurn(
                role=ConversationRole.USER,
                trace_id="xingyue_private_avoid",
                sender_id="cust_xingyue",
                sender_name="星月",
                content="老板别把我和阿明排一桌，我不太想跟他打",
                occurred_at=NOW - timedelta(hours=4),
            ),
        )
        store.upsert_customer_relationship(
            CustomerRelationship(
                customer_a_id="cust_aming",
                customer_b_id="cust_xingyue",
                avoid_playing=True,
                avoid_initiated_by_customer_ids=["cust_xingyue"],
                notes="星月单向提出不想和阿明打",
            )
        )

        gateway = ToolGateway(store)
        result = gateway.execute(
            ToolCall(
                name="search_current_games",
                arguments={
                    "requirement": {
                        "game_type": "杭州麻将",
                        "stake": "1",
                        "smoke_preference": "no_smoke",
                    }
                },
            ),
            trace_id="trace_other_avoid_query",
            conversation_id="conv_aming",
            sender_id="cust_aming",
            sender_name="阿明",
            step_index=0,
        )

        assert result.result["matches"] == []
        assert result.result["alternatives"] == []
        assert "self_avoided_game_notices" not in result.result
        serialized = json.dumps(result.result, ensure_ascii=False)
        assert "星月" not in serialized


def test_undirected_legacy_avoid_record_does_not_leak(store) -> None:
    """关键反例：历史无向避嫌记录（avoid_initiated_by_customer_ids 为空）保守不披露。"""
    with using_clock(lambda: NOW):
        _seed_venue_context(store)
        store.upsert_customer_relationship(
            CustomerRelationship(
                customer_a_id="cust_aming",
                customer_b_id="cust_xingyue",
                avoid_playing=True,
                avoid_initiated_by_customer_ids=[],
                notes="历史迁移无向记录",
            )
        )

        gateway = ToolGateway(store)
        result = gateway.execute(
            ToolCall(
                name="search_current_games",
                arguments={"requirement": {"game_type": "杭州麻将", "stake": "1"}},
            ),
            trace_id="trace_legacy_avoid_query",
            conversation_id="conv_aming",
            sender_id="cust_aming",
            sender_name="阿明",
            step_index=0,
        )
        assert result.result["matches"] == []
        assert "self_avoided_game_notices" not in result.result


def test_mutual_avoid_discloses_only_self_side_public_name_with_policy_guard(store) -> None:
    """边界用例：双方互相避嫌时，仅允许基于本人避嫌中性提醒对方公开昵称，禁止泄露对方态度。"""
    with using_clock(lambda: NOW):
        _seed_venue_context(store)
        _append_prior_self_avoid_turns(store, "conv_aming")
        store.upsert_customer_relationship(
            CustomerRelationship(
                customer_a_id="cust_aming",
                customer_b_id="cust_xingyue",
                avoid_playing=True,
                avoid_initiated_by_customer_ids=["cust_aming", "cust_xingyue"],
            )
        )

        gateway = ToolGateway(store)
        result = gateway.execute(
            ToolCall(
                name="search_current_games",
                arguments={"requirement": {"game_type": "杭州麻将", "stake": "1"}},
            ),
            trace_id="trace_mutual_avoid_query",
            conversation_id="conv_aming",
            sender_id="cust_aming",
            sender_name="阿明",
            step_index=0,
        )
        assert result.result["matches"] == []
        notices = result.result.get("self_avoided_game_notices") or []
        assert len(notices) == 1
        assert notices[0]["self_avoided_participants"] == ["星月"]
        assert notices[0]["disclosure_policy"] == "only_mention_self_avoided_public_name_never_disclose_other_party_avoidance"
        assert "小赵" not in json.dumps(notices, ensure_ascii=False)


def test_incompatible_game_does_not_emit_unrelated_self_avoid_notice(store) -> None:
    """反例：顾客查川麻 2 块，避嫌对象在杭麻 1 块桌，条件不匹配时不应无关提起。"""
    with using_clock(lambda: NOW):
        _seed_venue_context(store)
        store.upsert_customer_relationship(
            CustomerRelationship(
                customer_a_id="cust_aming",
                customer_b_id="cust_xingyue",
                avoid_playing=True,
                avoid_initiated_by_customer_ids=["cust_aming"],
            )
        )

        gateway = ToolGateway(store)
        result = gateway.execute(
            ToolCall(
                name="search_current_games",
                arguments={"requirement": {"game_type": "四川麻将", "stake": "2"}},
            ),
            trace_id="trace_unrelated_avoid_query",
            conversation_id="conv_aming",
            sender_id="cust_aming",
            sender_name="阿明",
            step_index=0,
        )
        assert result.result["matches"] == []
        assert "self_avoided_game_notices" not in result.result


def test_sqlite_persists_avoid_initiators_across_reopen(tmp_path) -> None:
    """SQLite 重开连接后，单向避嫌发起人列表应完整保留且不破坏旧版无向记录兼容。"""
    db_path = tmp_path / "reopen_avoid.sqlite3"
    store1 = SQLiteAgentStore(db_path)
    store1.upsert_customer_relationship(
        CustomerRelationship(
            customer_a_id="cust_aming",
            customer_b_id="cust_xingyue",
            avoid_playing=True,
            avoid_initiated_by_customer_ids=["cust_aming"],
        )
    )
    store1.upsert_customer_relationship(
        CustomerRelationship(
            customer_a_id="cust_aming",
            customer_b_id="cust_old",
            avoid_playing=True,
        )
    )
    store1._connection.close()

    store2 = SQLiteAgentStore(db_path)
    try:
        rel_dir = store2.relationship_between("cust_aming", "cust_xingyue")
        rel_old = store2.relationship_between("cust_aming", "cust_old")
        assert rel_dir is not None and rel_dir.avoid_initiated_by_customer_ids == ["cust_aming"]
        assert rel_old is not None and rel_old.avoid_initiated_by_customer_ids == []
    finally:
        store2._connection.close()
