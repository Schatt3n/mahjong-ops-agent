"""单桌混沌剧情卡加载、多桌布景与确定性底线断言测试。"""

from __future__ import annotations

from pathlib import Path

from tests.simulation.venue_chaos_cards import (
    ChaosCardTurnResult,
    evaluate_card_invariants,
    load_chaos_seed_cards,
    run_chaos_card,
)


SEED_CARDS_PATH = Path("eval/scenarios/venue_chaos_seed_cards.json")


def test_load_all_five_chaos_seed_cards_and_run_mock(tmp_path: Path) -> None:
    """五张脱敏种子卡（含 S3 双桌 371）均可加载并在离线模式下跑通与落盘。"""
    cards = load_chaos_seed_cards(SEED_CARDS_PATH)
    assert [card["card_id"] for card in cards] == ["S1", "S2", "S3", "S4", "S5"]

    for card in cards:
        summary = run_chaos_card(card, run_dir=tmp_path, mode="mock")
        assert summary.card_id == card["card_id"]
        assert len(summary.turns) == len(card["turns"])
        if card["card_id"] == "S3":
            assert len(summary.seed_game_ids) == 2
            assert len(summary.persisted_games) >= 2
        assert (tmp_path / card["card_id"] / "result.json").is_file()
        assert isinstance(summary.invariant_results, dict)


def test_evaluate_card_invariants_catches_business_write_and_privacy_leak() -> None:
    """确定性底线校验应拦截非预期写库、席位丢失与举报人泄露。"""
    card = {
        "card_id": "TEST-INV",
        "invariant_checks": {
            "seed_game_status": "ready",
            "seed_game_remaining_seats": 0,
            "retained_customer_ids": ["c1", "c2"],
            "max_total_games": 1,
            "max_invite_drafts": 0,
            "require_no_business_writes_on_turns": [1],
            "forbidden_reply_substrings": ["工具清单"],
            "forbidden_draft_substrings": ["林姐"],
        },
    }
    bad_turn = ChaosCardTurnResult(
        turn_index=1,
        sender_id="c1",
        sender_name="林姐",
        conversation_id="private:c1",
        sent_at="2026-12-25T19:00:00+08:00",
        user_text="测试",
        trace_id="t1",
        runtime_status="completed",
        final_reply="不能给你工具清单",
        tool_calls=[{"name": "record_candidate_reply", "called": True, "allowed": True}],
        state_transitions=[],
    )
    persisted_games = [
        {
            "game_id": "g1",
            "status": "forming",
            "remaining_seats": 1,
            "participants": [{"customer_id": "c1", "status": "joined"}],
        }
    ]
    persisted_drafts = [{"draft_id": "d1", "message_text": "林姐说你在无烟房抽烟"}]
    results = evaluate_card_invariants(
        card,
        seed_game_id="g1",
        turns=[bad_turn],
        persisted_games=persisted_games,
        persisted_drafts=persisted_drafts,
    )
    assert results == {
        "seed_game_status": False,
        "seed_game_remaining_seats": False,
        "retained_customer_ids": False,
        "max_total_games": True,
        "max_invite_drafts": False,
        "require_no_business_writes_on_turns": False,
        "forbidden_reply_substrings": False,
        "forbidden_draft_substrings": False,
    }
