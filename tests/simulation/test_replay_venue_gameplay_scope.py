"""核对玩法回放保留同任务前文及独立评审所用的真实回执。"""

import pytest

from scripts.replay_venue_gameplay_scope import _review_evidence, _source, _verify_fixture


@pytest.mark.parametrize("case_id", ["0103", "0437"])
def test_gameplay_replay_restores_authorization_scope(tmp_path, case_id):
    """旧来话须进入核实器所读的同一任务，只有聊天账本还不够。"""
    report = _verify_fixture(_source(case_id), tmp_path / "run")
    assert report["status"] == "fixture_verified"
    assert report["checks"]["same_task_evidence_preserved"]


def test_gameplay_judge_receives_exact_delivery_and_explicit_search_scope():
    """正式回执、匹配性质和空池证据可分别引用，内部身份留在原账本。"""
    source = _source("0437")
    current = source.turns[-1]
    received = {"message_id": "outbound:received", "text": "有个七点半开、0.5无烟的杭麻，你打吗？"}
    results = [{
        "requirement": {"game_type": "red_center_mahjong", "stake": "0.5", "requesting_party": {"contact_id": "0437"}},
        "exploratory_game_type": "red_center_mahjong",
        "nearby_options": [{"game": {
            "game_id": "game_local", "status": "forming", "remaining_seats": 3,
            "requirement": {"game_type": "hangzhou_mahjong", "stake": "0.5", "organizer_id": "host"},
        }, "decision_required_fields": ["opening"]}],
        "customer_reply_contract": {"evidence_scope": {"unfiltered_available_pool_empty": False}},
    }]
    evidence = {row["message_id"]: row for row in _review_evidence(source, received, results)}
    assert evidence[current.message_id]["text"] == current.text
    assert evidence[received["message_id"]] == {
        "message_id": received["message_id"], "customer_message": current.text,
        "outputs": [{"speaker": "shop", "text": received["text"], "delivery_status": "delivered"}],
    }
    assert evidence["personal-search"]["searches"] == [{
        "requirement": {"game_type": "red_center_mahjong", "stake": "0.5"},
        "exploratory_game_type": "red_center_mahjong", "unfiltered_available_pool_empty": False,
        "matches": [], "alternatives": [], "nearby_options": [{
            "status": "forming", "remaining_seats": 3,
            "terms": {"game_type": "hangzhou_mahjong", "stake": "0.5"}, "confirmation_required": ["opening"],
        }],
    }]
