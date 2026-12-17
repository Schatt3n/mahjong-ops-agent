"""阶段二回归测试：D1~D4 口径对齐、群看板引用双向避嫌（场景 A）与双人撮合避嫌边界（场景 B）。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mahjong_agent_runtime.domains.query_contract import game_query_strategy_contract
from mahjong_agent_runtime.models import CustomerProfile, CustomerRelationship
from mahjong_agent_runtime.stores.memory import InMemoryAgentStore
from mahjong_agent_runtime.stores.sqlite import SQLiteAgentStore

ROOT = Path(__file__).resolve().parents[1]
D1_D4_DATASET = ROOT / "eval" / "golden" / "owner_audit_d1_d4_calibration_20261217.jsonl"


def test_d3_query_contract_requires_empty_reporting_and_allows_plain_or_two_bubble_offer() -> None:
    """D3 决议：查空必须先告知无现成局，允许纯报空或先报空再短问，禁止只反问漏报空。"""
    contract = game_query_strategy_contract()
    reporting = contract["query_result_reporting"]
    empty_default = contract["empty_personal_matching_default"]
    assert "严禁只反问要不要帮忙而漏答查空结果" in reporting
    assert "要是你愿意" in reporting
    assert "不再强制每次查空都必须反问" in empty_default


def test_d4_derived_calibration_dataset_integrity() -> None:
    """D4 派生对照集须保留来源映射、四维评分与正负成对结构，且不改写历史文件。"""
    rows = [json.loads(line) for line in D1_D4_DATASET.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 10
    ids = [row["case_id"] for row in rows]
    assert len(ids) == len(set(ids))
    assert any(row["expected_passed"] is True for row in rows)
    assert any(row["expected_passed"] is False for row in rows)
    for row in rows:
        assert row["decision_ref"].startswith("eval/handoffs/20261217_eval_audit_decisions.json#")
        dims = row["dimensions"]
        assert set(dims.keys()) == {"has_fact", "answers_question", "natural", "state_consistent"}


@pytest.mark.parametrize("store_kind", ["memory", "sqlite"])
@pytest.mark.parametrize("avoid_pair", [None, ("player_d", "player_b"), ("player_b", "player_d")])
def test_scene_a_board_quote_bidirectional_avoid_with_alternative_table(
    tmp_path: Path,
    store_kind: str,
    avoid_pair: tuple[str, str] | None,
) -> None:
    """场景 A（双存储实现）：371 原桌存在任一方向避嫌时不可推荐给 D，仅合规替代桌可返回。"""
    store = InMemoryAgentStore() if store_kind == "memory" else SQLiteAgentStore(tmp_path / "scene_a.sqlite3")
    for cid, name in (
        ("player_a", "牌友甲"),
        ("player_b", "牌友乙"),
        ("player_c", "牌友丙"),
        ("player_d", "牌友丁"),
        ("player_e", "牌友戊"),
    ):
        store.upsert_customer(CustomerProfile(customer_id=cid, display_name=name, public_name=name))

    # V1 看板原桌：明天下午两点，cq 371 无烟 1 块（A/B/C 三人在席）
    game_371, _ = store.create_game(
        conversation_id="wechaty:contact:player_a",
        requirement={
            "game_type": "hangzhou_mahjong",
            "stake": "1",
            "smoke_preference": "no_smoking",
            "start_time_kind": "scheduled",
            "start_time_label": "明天下午两点",
        },
        trace_id="trace_scene_a_371",
        known_players=[
            {"customer_id": "player_a", "display_name": "牌友甲", "seat_count": 1},
            {"customer_id": "player_b", "display_name": "牌友乙", "seat_count": 1},
            {"customer_id": "player_c", "display_name": "牌友丙", "seat_count": 1},
        ],
        registered_by_customer_id="player_a",
    )
    # 另一桌无冲突替代桌：牌友戊 173 无烟 1 块
    game_alt, _ = store.create_game(
        conversation_id="wechaty:contact:player_e",
        requirement={
            "game_type": "hangzhou_mahjong",
            "stake": "1",
            "smoke_preference": "no_smoking",
            "start_time_kind": "scheduled",
            "start_time_label": "明天下午两点",
        },
        trace_id="trace_scene_a_alt",
        known_players=[{"customer_id": "player_e", "display_name": "牌友戊", "seat_count": 1}],
        registered_by_customer_id="player_e",
    )

    if avoid_pair is not None:
        store.upsert_customer_relationship(
            CustomerRelationship(
                customer_a_id=avoid_pair[0],
                customer_b_id=avoid_pair[1],
                avoid_playing=True,
                notes="私下避嫌，严禁暴露",
            )
        )

    matches = store.search_current_games(
        requirement={"game_type": "hangzhou_mahjong", "stake": "1", "smoke_preference": "no_smoking"},
        sender_id="player_d",
    )
    matched_ids = {
        (item["game"].game_id if hasattr(item.get("game"), "game_id") else (item.get("game") or {}).get("game_id") or item.get("game_id"))
        for item in matches
    }
    assert game_alt.game_id in matched_ids
    if avoid_pair is None:
        assert game_371.game_id in matched_ids
    else:
        assert game_371.game_id not in matched_ids
        # 返回结果中不得泄露避嫌备注原文
        assert "私下避嫌" not in repr(matches)


@pytest.mark.parametrize("avoid_pair", [None, ("player_a", "player_b"), ("player_b", "player_a")])
def test_scene_b_two_group_members_same_condition_respects_bidirectional_avoid(
    avoid_pair: tuple[str, str] | None,
) -> None:
    """场景 B：群内 A/B 同条件意向时，无避嫌可彼此匹配，存在任一方向避嫌则必须分开推进。"""
    store = InMemoryAgentStore()
    store.upsert_customer(CustomerProfile(customer_id="player_a", display_name="阿A", public_name="阿A"))
    store.upsert_customer(CustomerProfile(customer_id="player_b", display_name="阿B", public_name="阿B"))
    game_a, _ = store.create_game(
        conversation_id="wechaty:contact:player_a",
        requirement={
            "game_type": "hangzhou_mahjong",
            "stake": "1",
            "smoke_preference": "no_smoking",
            "start_time_kind": "asap_when_full",
        },
        trace_id="trace_scene_b_a",
        known_players=[{"customer_id": "player_a", "display_name": "阿A", "seat_count": 1}],
        registered_by_customer_id="player_a",
    )
    if avoid_pair is not None:
        store.upsert_customer_relationship(
            CustomerRelationship(customer_a_id=avoid_pair[0], customer_b_id=avoid_pair[1], avoid_playing=True)
        )

    matches_for_b = store.search_current_games(
        requirement={"game_type": "hangzhou_mahjong", "stake": "1", "smoke_preference": "no_smoking"},
        sender_id="player_b",
    )
    matched_ids = {
        (item["game"].game_id if hasattr(item.get("game"), "game_id") else (item.get("game") or {}).get("game_id") or item.get("game_id"))
        for item in matches_for_b
    }
    if avoid_pair is None:
        assert game_a.game_id in matched_ids
    else:
        assert game_a.game_id not in matched_ids
