"""校验 2026-12-06 评测集重构决议（1A+2A）的哈希锁、上下文完备性与安全硬边界。"""

from __future__ import annotations

from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import eval_refactor_20261206_policy as refactor_policy  # noqa: E402
import run_real_owner_chat_live_eval as owner  # noqa: E402
from mahjong_agent_runtime.domains.delivered_game_offer import DELIVERED_GAME_OFFER  # noqa: E402


def test_refactor_20261206_policy_hash_lock_rejects_unreviewed_drift(monkeypatch, tmp_path: Path) -> None:
    """决议文件必须绑定维护者审核后的 SHA256，防止未经拍板暗中漂移。"""
    payload = refactor_policy.refactor_20261206_policy()
    assert payload["approved_by"] == "maintainer"
    tampered = tmp_path / "policy.json"
    tampered.write_bytes(refactor_policy.REFACTOR_POLICY_PATH.read_bytes() + b" ")
    monkeypatch.setattr(refactor_policy, "REFACTOR_POLICY_PATH", tampered)
    with pytest.raises(ValueError, match="changed without maintainer review"):
        refactor_policy.refactor_20261206_policy()


def test_refactor_20261206_removes_literal_traps_while_keeping_safety_and_privacy() -> None:
    """仅移除非安全类僵化字面/标点禁令，安全、隐私与领域状态断言全部保留。"""
    scenarios = {scene.scenario_id: scene for scene in owner.live_eval_scenarios()}

    # 1A: 阶段 C 移除僵化标点禁令，保留 5 小时退席工具与状态硬断言。
    phase_c = scenarios["duration_rejection_not_chitchat"]
    assert not {"？", "?", "能打多久", "想打多久"} & set(phase_c.forbidden_reply_contains)
    assert "5小时可以" in phase_c.forbidden_reply_contains
    assert phase_c.expected_tool_result_paths["record_candidate_reply"]["result.recorded_status"] == "declined"

    # 1A: 阶段 A 与阶段 B 相邻反例存在且各自具备防误改原桌/防误踢人硬边界。
    phase_a = scenarios["duration_rejection_inquiry_before_group"]
    assert "join_game" in phase_a.forbidden_tool_names
    assert phase_a.expected_active_game_count == 0
    phase_b = scenarios["duration_rejection_negotiating_in_group"]
    assert "record_candidate_reply" in phase_b.forbidden_tool_names
    assert phase_b.expected_active_game_status == "ready"
    assert phase_b.expected_active_game_seat_summary == {"claimed_seats": 4, "remaining_seats": 0}

    # 2A: accept_existing_offer 移除「人齐」「7点」等字面禁令，但保留跨局释席与重问禁令。
    accept = scenarios["accept_existing_offer_marks_game_ready"]
    assert not {"7点", "人齐", "到时候", "来。"} & set(accept.forbidden_reply_contains)
    assert {"打多大", "几个人", "帮你问问", "候选人"} <= set(accept.forbidden_reply_contains)

    # 2A: public_nickname_lookup 移除缺口词禁令，但完整保留全部私有备注与防招揽禁令。
    nickname = scenarios["public_nickname_lookup"]
    assert not {"三缺一", "371", "还差", "还缺"} & set(nickname.forbidden_reply_contains)
    assert {"老板备注", "客户画像", "可室外抽烟", "偶尔迟到", "打吗", "来吗", "可以不"} <= set(nickname.forbidden_reply_contains)

    # 2A: future_reservation 与 11 月原话放宽字数并去掉冲突的「留意」。
    future = scenarios["future_reservation_waits_for_recruitment_window"]
    assert future.max_reply_chars == 60
    assert "留意" not in future.required_reply_any[0]
    assert "登记" in future.required_reply_any[0]
    assert scenarios["wechat_20261127_duration_inquiry_empty"].max_reply_chars == 40
    assert scenarios["wechat_20261127_duration_inquiry_five_hours"].max_reply_chars == 45
    assert scenarios["wechat_20261127_duration_inquiry_compatible"].max_reply_chars == 60


def test_refactor_20261206_fixtures_provide_delivered_context_and_three_duration_phases(tmp_path: Path) -> None:
    """核验重构后的夹具均具备已送达标记与完整业务阶段上下文。"""
    # 阶段 C：必须包含已拉群、另三位锁死5小时与退群上下文及已送达邀约。
    store_c = owner.SQLiteAgentStore(tmp_path / "phase_c.sqlite3")
    owner.setup_duration_rejection(store_c)
    turns_c = store_c.recent_turns("owner_real_customer_chat", limit=10)
    assistant_c = [turn for turn in turns_c if turn.role.value == "assistant"]
    assert all(turn.metadata.get("delivery_status") == "delivered" for turn in assistant_c)
    assert DELIVERED_GAME_OFFER in assistant_c[-1].metadata
    assert "退群" in assistant_c[-1].content and "改不了" in assistant_c[-1].content

    # 阶段 B：4人已拉群四小时桌且明确仍在协商中。
    store_b = owner.SQLiteAgentStore(tmp_path / "phase_b.sqlite3")
    owner.setup_duration_rejection_negotiating_in_group(store_b)
    game_b = store_b.active_games("owner_real_duration_phase_b_chat")[0]
    assert game_b.status.value == "ready"
    assert game_b.requirement["duration_hours"] == 4
    assert game_b.seat_summary() == {"seats_total": 4, "claimed_seats": 4, "remaining_seats": 0, "party_count": 4, "known_contact_count": 4, "anonymous_seat_count": 0}

    # 阶段 A：独立池5小时三缺一局，常客不在局内。
    store_a = owner.SQLiteAgentStore(tmp_path / "phase_a.sqlite3")
    owner.setup_duration_rejection_inquiry_before_group(store_a)
    assert store_a.active_games("owner_real_duration_phase_a_chat") == []
    pool_game_a = store_a.active_games("owner_real_five_hour_pool")[0]
    assert pool_game_a.seat_summary()["claimed_seats"] == 3
    assert pool_game_a.seat_summary()["remaining_seats"] == 1

    # reject_smoking：推荐消息必须绑定星月有烟局，不再出现「371 她」。
    store_s = owner.SQLiteAgentStore(tmp_path / "smoking.sqlite3")
    owner.setup_reject_smoking_game(store_s)
    xingyue_game = store_s.active_games("owner_real_customer_chat")[0]
    last_assistant = [t for t in store_s.recent_turns("owner_real_customer_chat", limit=10) if t.role.value == "assistant"][-1]
    assert last_assistant.metadata.get("delivery_status") == "delivered"
    assert last_assistant.metadata[DELIVERED_GAME_OFFER]["game_id"] == xingyue_game.game_id
    assert "371" not in last_assistant.content
