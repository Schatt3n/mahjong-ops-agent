"""为 500 位模拟顾客按真实棋牌室结构分层预置合法存量客户画像与已知关系。

分层职责与防作弊边界：
- 核心老熟客（core_regular）：在正式业务 Store 写入完整 CustomerProfile（常打玩法、底注区间、
  烟况偏好、常来时段、仅对非带友倾向设 usual_party_size=1）以及部分已披露的熟人/避桌关系。
- 一般回头客（casual_returning）：仅写入部分画像（常打玩法、已知非灵活烟况、常来时段），
  不预置 usual_party_size 与底注，保留需要老板核实的真实经营场景。
- 纯新客（new_customer）：维持纯昵称空白画像与零关系，持续检验从 0 开始的冷启动流程。
- 严禁向老板侧泄露任何当日私有日程、出行状态或未披露的关系；所有信息均落入正式表结构。
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from datetime import datetime
from hashlib import sha256
from typing import Any, Literal

from mahjong_agent_runtime.domains.game_domain import canonical_game_type
from mahjong_agent_runtime.domains.stake_values import format_number
from mahjong_agent_runtime.models import CustomerProfile, CustomerRelationship

from .venue_actors import Persona

ProfileTier = Literal["core_regular", "casual_returning", "new_customer"]

_SMOKE_TO_PROFILE = {
    "non_smoking": "no_smoking",
    "smoking_ok": "any",
    "flexible": "any",
}
_SMOKE_FACT_LABEL = {
    "non_smoking": "只打无烟",
    "smoking_ok": "接受有烟，无烟有烟都行",
    "flexible": "烟况随意",
}


def _stable_unit(seed: int, key: str) -> float:
    """用确定性哈希生成 [0, 1) 浮点值，保证跨人数切片分层结果稳定可复现。"""
    digest = sha256(f"venue-profile-tier:{seed}:{key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def assign_profile_tiers(
    people: Sequence[Persona],
    *,
    seed: int,
    returning_ratio: float,
    core_share: float = 0.6,
) -> dict[str, ProfileTier]:
    """按给定熟客占比把模拟顾客确定性分为核心老熟客、一般回头客与纯新客三层。"""
    if not 0.0 <= returning_ratio <= 1.0:
        raise ValueError("returning_ratio 必须在 0.0 到 1.0 之间")
    if not 0.0 <= core_share <= 1.0:
        raise ValueError("core_share 必须在 0.0 到 1.0 之间")
    core_cutoff = returning_ratio * core_share
    tiers: dict[str, ProfileTier] = {}
    for person in people:
        if returning_ratio == 0.0:
            tiers[person.sender_id] = "new_customer"
            continue
        score = _stable_unit(seed, person.sender_id)
        if score < core_cutoff:
            tiers[person.sender_id] = "core_regular"
        elif score < returning_ratio:
            tiers[person.sender_id] = "casual_returning"
        else:
            tiers[person.sender_id] = "new_customer"
    return tiers


def _format_stake_preference(stake_min: float, stake_max: float) -> str:
    """把顾客可接受底注转为规范画像字符串，单档与区间保持真实表达。"""
    low = format_number(stake_min)
    high = format_number(stake_max)
    return low if low == high else f"{low}-{high}"


def _build_seeded_profile(person: Persona, tier: ProfileTier) -> CustomerProfile:
    """按分层口径构造只含合法门店档案字段的 CustomerProfile，不泄露私有日程。"""
    base = CustomerProfile(
        customer_id=person.sender_id,
        display_name=person.name,
        public_name=person.name,
    )
    if tier == "new_customer":
        return base

    canonical_game = str(canonical_game_type(person.preferred_game))
    smoke_pref = _SMOKE_TO_PROFILE.get(person.smoking, "any")
    time_tags = list(person.available_periods)

    if tier == "casual_returning":
        # 一般回头客只沉淀基础玩法、明确无烟偏好和常来时段，底注与常来人数留待实际对话确认。
        known_smoke = "no_smoking" if person.smoking == "non_smoking" else None
        facts = [f"来打过{person.preferred_game}"]
        if known_smoke is not None:
            facts.append(f"偏好{_SMOKE_FACT_LABEL[person.smoking]}")
        return CustomerProfile(
            customer_id=person.sender_id,
            display_name=person.name,
            public_name=person.name,
            preferred_games=[canonical_game],
            preferred_time_tags=time_tags,
            smoke_preference=known_smoke,
            profile_facts=facts,
            response_score=0.6,
        )

    # 核心老熟客沉淀完整偏好；仅对非“带朋友”倾向建档 usual_party_size=1，避免误把带友客当单人。
    stake_label = _format_stake_preference(person.stake_min, person.stake_max)
    usual_party_size = None if person.temperament.purpose == "bring_friends" else 1
    facts = [
        f"老熟客，常打{person.preferred_game}，档位{stake_label}块，{_SMOKE_FACT_LABEL.get(person.smoking, '烟况随意')}",
    ]
    return CustomerProfile(
        customer_id=person.sender_id,
        display_name=person.name,
        public_name=person.name,
        preferred_games=[canonical_game],
        preferred_stakes=[stake_label],
        preferred_time_tags=time_tags,
        profile_facts=facts,
        smoke_preference=smoke_pref,
        usual_party_size=usual_party_size,
        response_score=0.8,
    )


def seed_returning_customer_profiles(
    store: Any,
    people: Sequence[Persona],
    *,
    seed: int,
    returning_ratio: float,
    at: datetime,
    core_share: float = 0.6,
) -> dict[str, Any]:
    """按分层方案向业务 Store 写入合法熟客画像与部分已知关系，返回可审计摘要。"""
    tiers = assign_profile_tiers(people, seed=seed, returning_ratio=returning_ratio, core_share=core_share)
    tier_counts = Counter(tiers.values())
    solo_authorized_count = 0
    for person in people:
        tier = tiers[person.sender_id]
        if tier == "new_customer":
            continue
        profile = _build_seeded_profile(person, tier)
        if profile.usual_party_size == 1:
            solo_authorized_count += 1
        store.upsert_customer(profile)

    # 仅为核心老熟客与非新客之间的既有关系按确定性 50% 比例写入已知关系，模拟部分已掌握人际网络。
    seeded_pairs: set[tuple[str, str]] = set()
    seeded_avoid = 0
    seeded_regular_partner = 0
    for person in people:
        if tiers[person.sender_id] != "core_regular":
            continue
        for edge in person.relationships:
            if edge.kind not in {"regular_partner", "avoid_same_table"}:
                continue
            target_tier = tiers.get(edge.target_sender_id)
            if target_tier is None or target_tier == "new_customer":
                continue
            pair = tuple(sorted((person.sender_id, edge.target_sender_id)))
            if pair in seeded_pairs:
                continue
            if _stable_unit(seed, f"rel:{pair[0]}:{pair[1]}:{edge.kind}") >= 0.5:
                continue
            seeded_pairs.add(pair)
            if edge.kind == "avoid_same_table":
                store.upsert_customer_relationship(
                    CustomerRelationship(
                        customer_a_id=pair[0],
                        customer_b_id=pair[1],
                        played_together_count=1,
                        avoid_playing=True,
                        notes="历史同桌记录：双方尽量不安排同桌",
                        updated_at=at,
                    )
                )
                seeded_avoid += 1
            else:
                store.upsert_customer_relationship(
                    CustomerRelationship(
                        customer_a_id=pair[0],
                        customer_b_id=pair[1],
                        played_together_count=3,
                        avoid_playing=False,
                        notes="历史同桌记录：常搭子",
                        updated_at=at,
                    )
                )
                seeded_regular_partner += 1

    return {
        "returning_customer_ratio": returning_ratio,
        "core_share": core_share,
        "tier_counts": {
            "core_regular": tier_counts.get("core_regular", 0),
            "casual_returning": tier_counts.get("casual_returning", 0),
            "new_customer": tier_counts.get("new_customer", 0),
        },
        "solo_usual_party_size_profiles": solo_authorized_count,
        "seeded_relationships": {
            "total": len(seeded_pairs),
            "regular_partner": seeded_regular_partner,
            "avoid_playing": seeded_avoid,
        },
    }


def verify_seeded_profile_tiers(contacts: dict[str, Any], seeded_summary: dict[str, Any], total_people: int) -> bool:
    """核对初始业务库中的空白新客数、建档数与关系数严格匹配分层预置计划。"""
    tiers = seeded_summary.get("tier_counts") or {}
    expected_new = int(tiers.get("new_customer", 0))
    expected_total = sum(int(tiers.get(name, 0)) for name in ("core_regular", "casual_returning", "new_customer"))
    expected_rels = int((seeded_summary.get("seeded_relationships") or {}).get("total", 0))
    return (
        expected_total == total_people
        and contacts.get("stored_customers") == total_people
        and contacts.get("nickname_only_profiles") == expected_new
        and contacts.get("initial_customer_relationships") == expected_rels
    )
