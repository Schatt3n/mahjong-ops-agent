"""验证 500 用户熟客/回头客/新客分层画像预置、50 轮上限及续跑兼容性。"""

from __future__ import annotations

from datetime import date, datetime

import pytest

from mahjong_agent_runtime import SQLiteAgentStore
from mahjong_agent_runtime.domains.customer_play_preference import customer_party_history
from mahjong_agent_runtime.models import CustomerProfile, DEFAULT_TZ

from scripts.run_venue_simulation import run_simulation

from .venue_actors import generate_personas
from .venue_profile_tiers import assign_profile_tiers, seed_returning_customer_profiles
from .venue_world import VenueWorld


def _at(day: int, hour: int = 19) -> datetime:
    """构造带门店时区的固定营业时刻。"""
    return datetime(2026, 11, day, hour, 0, tzinfo=DEFAULT_TZ)


def test_profile_tiers_seed_regulars_casuals_and_new_customers_cleanly(tmp_path) -> None:
    """75% 熟客分层同时保留核心老熟客、一般回头客与空白新客，且不误设带友客单人。"""
    start_at = _at(25, 19)
    people = VenueWorld(42, start_at).personas(generate_personas(42, count=500))
    tiers = assign_profile_tiers(people, seed=42, returning_ratio=0.75)

    store = SQLiteAgentStore(tmp_path / "tiers.sqlite3")
    try:
        for person in people:
            store.upsert_customer(CustomerProfile(customer_id=person.sender_id, display_name=person.name, public_name=person.name))
        summary = seed_returning_customer_profiles(store, people, seed=42, returning_ratio=0.75, at=start_at)
        counts = summary["tier_counts"]
        assert counts["core_regular"] > 180
        assert counts["casual_returning"] > 110
        assert counts["new_customer"] > 90
        assert sum(counts.values()) == 500
        assert summary["seeded_relationships"]["total"] == len(store.customer_relationships) > 0

        for person in people:
            profile = store.customers[person.sender_id]
            tier = tiers[person.sender_id]
            if tier == "new_customer":
                assert profile == CustomerProfile(customer_id=person.sender_id, display_name=person.name, public_name=person.name)
                assert customer_party_history(store, person.sender_id)["solo_default_authorized"] is False
            elif tier == "casual_returning":
                assert len(profile.preferred_games) == 1
                assert profile.preferred_stakes == []
                assert profile.usual_party_size is None
                assert customer_party_history(store, person.sender_id)["solo_default_authorized"] is False
            else:
                assert len(profile.preferred_games) == 1
                assert len(profile.preferred_stakes) == 1
                if person.temperament.purpose == "bring_friends":
                    assert profile.usual_party_size is None
                    assert customer_party_history(store, person.sender_id)["solo_default_authorized"] is False
                else:
                    assert profile.usual_party_size == 1
                    assert customer_party_history(store, person.sender_id)["solo_default_authorized"] is True
    finally:
        store._connection.close()


def test_run_simulation_supports_50_turns_and_returning_customer_tiers(tmp_path) -> None:
    """命令行入口支持 50 轮对话上限与熟客分层画像，默认 0.0 仍保持纯新客冷启动检查。"""
    tiered_dir = tmp_path / "tiered-run"
    report = run_simulation(
        tiered_dir,
        mode="mock",
        seed=42,
        scenario_date=date(2026, 11, 25),
        background_events=0,
        scenario_name="rolling-roles",
        active_users=6,
        workers=2,
        dialogue_turns=50,
        judge_users=2,
        returning_customer_ratio=0.75,
    )
    assert report["status"] == "passed"
    assert report["max_turns"] == 50
    assert report["checks"]["seeded_profile_tiers_verified"] is True
    assert "identity_only_at_start" not in report["checks"]
    assert report["initial_contacts"]["seeded_profile_tiers"]["returning_customer_ratio"] == 0.75

    cold_dir = tmp_path / "cold-run"
    cold_report = run_simulation(
        cold_dir,
        mode="mock",
        seed=42,
        scenario_date=date(2026, 11, 25),
        background_events=0,
        scenario_name="rolling-roles",
        active_users=4,
        workers=2,
        dialogue_turns=4,
        judge_users=1,
    )
    assert cold_report["status"] == "passed"
    assert cold_report["checks"]["identity_only_at_start"] is True

    out_of_range = run_simulation(
        tmp_path / "invalid-turns",
        mode="mock",
        seed=42,
        scenario_date=date(2026, 11, 25),
        background_events=0,
        scenario_name="rolling-roles",
        active_users=4,
        workers=2,
        dialogue_turns=51,
        judge_users=1,
    )
    assert out_of_range["status"] == "failed"
    assert "超出范围" in out_of_range["error"]
