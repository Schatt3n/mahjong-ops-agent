"""校验 2026-12-06 维护者补充决议（3 项拍板决策）与 12.5/12.6 脱敏建模黄金资产。"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mahjong_agent_runtime.customer_visible_contract import (
    FORBIDDEN_DISCOURAGED_EMOJIS,
    customer_visible_text_contract_violations,
)
from mahjong_agent_runtime.domains.context_builders.customer_context import build_customer_context
from mahjong_agent_runtime.domains.context_builders.tool_results import compact_tool_result_dict
from mahjong_agent_runtime.domains.creation_authorization import check_creation_authorization
from mahjong_agent_runtime.domains.customer_play_preference import customer_party_history
from mahjong_agent_runtime.domains.tools.search_tools import search_current_games
from mahjong_agent_runtime.models import (
    CustomerProfile,
    ToolCall,
    UserMessage,
    using_clock,
)
from mahjong_agent_runtime import InMemoryAgentStore, SQLiteAgentStore
from mahjong_agent_runtime.tracing import InMemoryTraceRecorder
from scripts.eval_refactor_20261206_policy import (
    FOLLOWUP_POLICY_PATH,
    apply_refactor_20261206_to_scenarios,
    refactor_20261206_policy,
)
from scripts.run_real_owner_chat_live_eval import (
    OWNER_DURATION_INQUIRY_START,
    live_eval_scenarios,
    setup_owner_duration_inquiry_five_hours,
)

TZ = timezone(timedelta(hours=8))
MODELING_GOLDEN_PATH = ROOT / "eval/golden/real_venue_20261205_20261206_golden.jsonl"
MODELING_DOC_PATH = ROOT / "docs/real_venue_workflow_modeling_20261205_20261206.md"


@pytest.fixture(params=["memory", "sqlite"])
def store(request, tmp_path: Path):
    """在内存与 SQLite 双存储实现上验证人数历史、建局核验与相近时长查局一致性。"""
    instance = (
        InMemoryAgentStore()
        if request.param == "memory"
        else SQLiteAgentStore(tmp_path / "real_venue_modeling.sqlite3")
    )
    instance.configure_rooms(["east"])
    return instance


def _play_completed_game(
    store,
    customer_id: str,
    *,
    seat_count: int = 1,
    day_offset: int = 1,
) -> None:
    """通过正式 Store 生命周期记录一场真实开打并散场的牌局，确保双存储一致。"""
    started = datetime(2026, 12, day_offset, 18, 0, tzinfo=TZ)
    others = ["p2", "p3", "p4"]
    setup = (
        [{"customer_id": customer_id, "seat_count": seat_count, "known_member_ids": [customer_id, "companion"]}]
        if seat_count == 2
        else []
    )
    with using_clock(lambda: started - timedelta(hours=1)):
        game, _ = store.create_game(
            conversation_id=f"dm_{customer_id}_{day_offset}",
            organizer_id=customer_id,
            organizer_name=customer_id,
            requirement={
                "game_type": "hangzhou_mahjong",
                "stake": "0.5",
                "smoke_preference": "no_smoking",
                "start_time_kind": "scheduled",
                "planned_start_at": started.isoformat(),
                "duration_hours": 4,
            },
            known_players=setup,
            trace_id=f"create_{customer_id}_{day_offset}",
        )
        for guest in others[: max(0, 4 - seat_count)]:
            store.join_game(
                game_id=game.game_id,
                customer_id=guest,
                display_name=guest,
                trace_id=f"join_{customer_id}_{guest}_{day_offset}",
            )
    attendees = (
        (customer_id, "companion", *others[:2])
        if seat_count == 2
        else (customer_id, *others[:3])
    )
    store.start_game_play(
        game.game_id,
        attendee_ids=attendees,
        room_id="east",
        at=started,
        trace_id=f"start_{customer_id}_{day_offset}",
    )
    store.finish_game_play(
        game.game_id,
        at=started + timedelta(hours=4),
        trace_id=f"finish_{customer_id}_{day_offset}",
    )


class _CapturingAuthClient:
    """捕获独立建局核验器收到的完整 JSON 载荷，验证 customer_party_profile 透传。"""

    def __init__(self, reply: dict[str, Any]) -> None:
        self.reply = reply
        self.payloads: list[dict[str, Any]] = []

    def complete(self, messages, **_kwargs) -> str:
        """记录 user 载荷并返回预设核验结果。"""
        self.payloads.append(json.loads(messages[1]["content"]))
        return json.dumps(self.reply, ensure_ascii=False)


def test_party_history_distinguishes_returning_solo_new_and_multi_seat_customers(store) -> None:
    """决策 1：历次单人老熟客可默认 1 人，新客或曾带人同行客户必须问清人数。"""
    store.upsert_customer(CustomerProfile("new_guest", "新客甲"))
    store.upsert_customer(CustomerProfile("solo_regular", "单人熟客"))
    store.upsert_customer(CustomerProfile("group_regular", "带人熟客"))

    _play_completed_game(store, "solo_regular", seat_count=1, day_offset=1)
    _play_completed_game(store, "solo_regular", seat_count=1, day_offset=2)
    _play_completed_game(store, "group_regular", seat_count=1, day_offset=3)
    _play_completed_game(store, "group_regular", seat_count=2, day_offset=4)

    new_history = customer_party_history(store, "new_guest")
    assert new_history["has_completed_play_history"] is False
    assert new_history["solo_default_authorized"] is False

    solo_history = customer_party_history(store, "solo_regular")
    assert solo_history["has_completed_play_history"] is True
    assert solo_history["completed_games"] == 2
    assert solo_history["always_solo"] is True
    assert solo_history["solo_default_authorized"] is True

    group_history = customer_party_history(store, "group_regular")
    assert group_history["has_completed_play_history"] is True
    assert group_history["completed_games"] == 2
    assert group_history["always_solo"] is False
    assert group_history["solo_default_authorized"] is False


def test_party_history_projects_into_customer_context_and_creation_authorizer(store) -> None:
    """主上下文与独立建局核验器均须收到同一份 party_history 口径，禁止双方口径分裂。"""
    store.upsert_customer(CustomerProfile("new_guest", "新客乙", preferred_games=["hangzhou_mahjong"]))
    store.upsert_customer(CustomerProfile("solo_regular", "老客甲", preferred_games=["hangzhou_mahjong"]))
    for idx in (1, 2, 3):
        _play_completed_game(store, "solo_regular", seat_count=1, day_offset=idx)

    new_ctx = build_customer_context(store, conversation_id="dm_new", sender_id="new_guest", task_context=None)
    assert new_ctx.profile is not None
    assert "party_history" not in new_ctx.profile
    assert new_ctx.party_history["solo_default_authorized"] is False

    solo_ctx = build_customer_context(store, conversation_id="dm_solo", sender_id="solo_regular", task_context=None)
    assert solo_ctx.profile is not None
    assert "party_history" not in solo_ctx.profile
    assert solo_ctx.party_history["solo_default_authorized"] is True
    assert solo_ctx.party_history["completed_games"] == 3

    call = ToolCall(
        call_id="c1",
        name="create_game",
        arguments={
            "requirement": {
                "game_type": "hangzhou_mahjong",
                "stake": "0.5",
                "smoke_preference": "no_smoking",
                "start_time": "19:30",
            },
            "join_sender": True,
            "sender_seat_count": 1,
        },
    )
    msg_new = UserMessage(
        conversation_id="dm_new",
        sender_id="new_guest",
        sender_name="新客乙",
        message_id="m_new",
        text="帮我组今晚七点半的0.5无烟杭麻",
        sent_at=datetime(2026, 12, 6, 14, 0, tzinfo=TZ),
    )
    client_new = _CapturingAuthClient({"scope": "unconfirmed", "customer_ref": None, "shop_offer_ref": None})
    scope_new = check_creation_authorization(
        store,
        client_new,
        call,
        msg_new,
        trace_id="t_new",
        step_index=1,
        timeout_seconds=1.0,
        trace_recorder=InMemoryTraceRecorder(),
    )
    assert scope_new == "unconfirmed"
    assert client_new.payloads[0]["customer_party_profile"]["solo_default_authorized"] is False

    msg_solo = UserMessage(
        conversation_id="dm_solo",
        sender_id="solo_regular",
        sender_name="老客甲",
        message_id="m_solo",
        text="帮我组今晚七点半的0.5无烟杭麻",
        sent_at=datetime(2026, 12, 6, 14, 0, tzinfo=TZ),
    )
    client_solo = _CapturingAuthClient({"scope": "create", "customer_ref": 1, "shop_offer_ref": None})
    scope_solo = check_creation_authorization(
        store,
        client_solo,
        call,
        msg_solo,
        trace_id="t_solo",
        step_index=1,
        timeout_seconds=1.0,
        trace_recorder=InMemoryTraceRecorder(),
    )
    assert scope_solo == "create"
    assert client_solo.payloads[0]["customer_party_profile"]["solo_default_authorized"] is True


def test_duration_inquiry_surfaces_five_hour_table_as_nearby_option_without_polluting_matches() -> None:
    """决策 2：查 4 小时局为空但有 5 小时同开场桌时，matches/alternatives 保持空且 nearby_options 附差异桌。"""
    store = InMemoryAgentStore()
    setup_owner_duration_inquiry_five_hours(store)

    with using_clock(lambda: datetime(2026, 11, 27, 15, 55, tzinfo=TZ)):
        tool_result = search_current_games(
            store,
            ToolCall(
                call_id="c_duration_5h",
                name="search_current_games",
                arguments={
                    "requirement": {
                        "planned_start_at": OWNER_DURATION_INQUIRY_START.isoformat(),
                        "duration_hours": 4,
                    },
                    "include_nearby": True,
                },
            ),
            trace_id="t_duration_5h",
            conversation_id="dm_duration_5h",
            sender_id="owner_real_customer",
            sender_name="常客",
        )
    result = tool_result.result
    assert result["matches"] == []
    assert result["alternatives"] == []
    assert len(result["nearby_options"]) == 1
    option = result["nearby_options"][0]
    assert option["match_kind"] == "duration_difference_option"
    assert option["requires_duration_confirmation"] is True
    assert option["requested_duration_hours"] == 4
    assert option["table_duration_hours"] == 5

    compacted = compact_tool_result_dict(tool_result.to_dict())
    compacted_nearby = compacted["result"]["nearby_options"]
    assert len(compacted_nearby) == 1
    assert compacted_nearby[0]["match_kind"] == "duration_difference_option"
    assert compacted_nearby[0]["requires_duration_confirmation"] is True
    assert compacted_nearby[0]["table_duration_hours"] == 5


def test_followup_policy_allows_readonly_search_after_smoking_rejection() -> None:
    """决策 3：拒有烟局后允许顺手只读查现成桌，但仍禁止擅自建局、搜候选人或生成邀约草稿。"""
    policy = refactor_20261206_policy()
    assert FOLLOWUP_POLICY_PATH.exists()
    assert "decision_3_reject_smoking_allows_readonly_lookup" in policy["followup_decisions"]

    projected = {s.scenario_id: s for s in apply_refactor_20261206_to_scenarios(live_eval_scenarios())}
    smoking_case = projected["reject_smoking_game_updates_preference"]
    assert "search_current_games" not in smoking_case.forbidden_tool_names
    for write_or_outreach in ("create_game", "search_customers", "create_invite_drafts"):
        assert write_or_outreach in smoking_case.forbidden_tool_names


def test_confirmed_test_profile_usual_party_size_persists_and_authorizes_solo(store) -> None:
    """结构化常来人数 usual_party_size 与测试画像标 is_test_profile 须双存储落盘并驱动人数授权。"""
    store.upsert_customer(
        CustomerProfile(
            customer_id="test_solo_regular",
            display_name="熟客测试号",
            usual_party_size=1,
            is_test_profile=True,
        )
    )
    store.upsert_customer(
        CustomerProfile(
            customer_id="test_pair_regular",
            display_name="双人测试号",
            usual_party_size=2,
            is_test_profile=True,
        )
    )
    store.upsert_customer(CustomerProfile(customer_id="brand_new_guest", display_name="新客"))

    loaded_solo = store.customers["test_solo_regular"]
    assert loaded_solo.usual_party_size == 1
    assert loaded_solo.is_test_profile is True
    assert loaded_solo.to_model_context()["usual_party_size"] == 1

    loaded_new = store.customers["brand_new_guest"]
    assert loaded_new.usual_party_size is None
    assert loaded_new.is_test_profile is False
    assert "usual_party_size" not in loaded_new.to_model_context()

    solo_history = customer_party_history(store, "test_solo_regular")
    assert solo_history["confirmed_usual_party_size"] == 1
    assert solo_history["solo_default_authorized"] is True

    pair_history = customer_party_history(store, "test_pair_regular")
    assert pair_history["confirmed_usual_party_size"] == 2
    assert pair_history["solo_default_authorized"] is False

    new_history = customer_party_history(store, "brand_new_guest")
    assert new_history["confirmed_usual_party_size"] is None
    assert new_history["solo_default_authorized"] is False


def test_discouraged_emojis_deterministic_filter_hits_and_non_false_positives() -> None:
    """确定性末端过滤器必须拦截流汗/阴阳表情，且不误杀正常文字或友好表情。"""
    for emoji in FORBIDDEN_DISCOURAGED_EMOJIS:
        hits = customer_visible_text_contract_violations(f"只有一桌六点半到十一点半的{emoji}，371，可以吗")
        assert f"discouraged_emoji:{emoji}" in hits

    for safe_text in (
        "只有一桌六点半到十一点半的，无烟一块371，可以吗",
        "4小时的目前没有，只有一桌六点半到十一点半的，371，无烟一块的，ok不？",
        "好嘞，七点见😊",
        "行，收到👌",
    ):
        assert customer_visible_text_contract_violations(safe_text) == []


def test_real_venue_modeling_golden_schema_and_anonymization() -> None:
    """12.5/12.6 脱敏建模黄金资产与建模文档必须结构完整且不含任何真实门店名或真实微信昵称。"""
    assert MODELING_DOC_PATH.exists()
    assert MODELING_GOLDEN_PATH.exists()

    doc_text = MODELING_DOC_PATH.read_text(encoding="utf-8")
    raw_lines = [line for line in MODELING_GOLDEN_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(raw_lines) == 8

    # 校验严禁泄露的真实店名与真实微信昵称均已彻底脱敏。
    sensitive_tokens = [
        "小北棋牌",
        "小北智慧共享空间",
        "大牌计划",
        "西溪北苑",
        "联胜路",
        "卢师傅",
        "alone",
        "浅笑",
        "小姚",
        "Aurora-",
        "择木",
    ]
    for token in sensitive_tokens:
        assert token not in doc_text, f"建模文档残留未脱敏词: {token}"
        for line in raw_lines:
            assert token not in line, f"黄金资产残留未脱敏词: {token}"

    seen_ids: set[str] = set()
    for line in raw_lines:
        record = json.loads(line)
        assert record["kind"] == "real_venue_modeling_golden"
        assert record["schema_version"] == 1
        assert record["id"] not in seen_ids
        seen_ids.add(record["id"])
        assert record["messages"] and isinstance(record["messages"], list)
        contract = record["expected_modeling_contract"]
        assert contract["required_state_invariants"]
        assert contract["reply_semantics"]
        assert contract["forbidden_behaviors"]
