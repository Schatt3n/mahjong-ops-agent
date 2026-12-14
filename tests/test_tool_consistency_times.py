"""时间一致性保留来源日期与时区，钟点不能凭壁钟或词法候选冒充绝对瞬时。"""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime

import pytest

from mahjong_agent_runtime import (
    AgentAction, InMemoryAgentStore, InMemoryTraceRecorder, SQLiteAgentStore,
    ToolCall, ToolGateway, ToolResult, UserMessage,
)
from mahjong_agent_runtime.services import ToolExecutionService
from mahjong_agent_runtime.models import using_clock
from mahjong_agent_runtime.tool_consistency import (
    executed_requirement_contract, latest_read_requirement, validate_explicit_task_fact_consistency,
    validate_table_availability,
    validate_tool_call_consistency,
)


ANCHOR = "2026-10-30T18:30:00+08:00"
UTC_EQUIVALENT = "2026-10-30T10:30:00Z"


def test_latest_arrival_does_not_override_separately_verified_opening_and_departure():
    """最迟到店可以早于真正指定的开场，已核实的最晚离店仍单独过滤。"""
    window = {"start_at": "2026-11-26T20:30:00+08:00", "end_at": "2026-11-26T22:00:00+08:00"}
    cutoff = "2026-11-26T23:00:00+08:00"
    evidence = {"lookup_scope": "personal", "clock_role": "arrival_by", "arrival_by_at": "2026-11-26T20:00:00+08:00",
                "opening_window": window, "must_end_by": cutoff, "play_until_at": cutoff}
    query = ToolCall("search_current_games", {"lookup_scope": "personal",
                    "requirement": {"start_time_range": window, "must_end_by": cutoff}})
    assert validate_table_availability(query, evidence) is None
    query.arguments["requirement"].pop("must_end_by")
    assert cutoff in validate_table_availability(query, evidence)


@pytest.mark.parametrize("point", [
    {"planned_start_at": "2026-11-26T19:30:00+08:00"},
    {"start_time": "19:30"},
    {"start_at": "2026-11-26T19:30:00+08:00"},
    {"start_time_range": {"start_at": "2026-11-26T19:30:00+08:00", "end_at": "2026-11-26T19:30:00+08:00"}},
])
def test_unresolved_arrival_estimate_cannot_define_personal_fixed_lookup(point):
    """只有到店角色而缺开场时间证据时，固定时刻及其别名不缩窄个人查桌。"""
    evidence = {"lookup_scope": "personal", "clock_role": "arrival_estimate",
                "opening_window": None, "has_fixed_opening_authority": False}
    scoped = ToolCall("search_current_games", {"lookup_scope": "personal", "requirement": point})
    assert "移除单点开场" in validate_table_availability(scoped, evidence)
    named = ToolCall("search_current_games", {"lookup_scope": "specific_table",
        "requirement": {"planned_start_at": "2026-11-26T19:30:00+08:00"}})
    assert validate_table_availability(named, {"lookup_scope": "specific_table", "clock_role": "opening"}) is None


def test_verified_fixed_opening_and_a_broad_personal_search_remain_available():
    """分别允许独立点时来源和无点时的广泛检索，绕开到店估计并不需要伪造开场。"""
    start = "2026-11-26T19:30:00+08:00"
    actual = {"lookup_scope": "personal", "clock_role": "opening", "has_fixed_opening_authority": True,
              "opening_window": {"start_at": start, "end_at": start}}
    assert validate_table_availability(
        ToolCall("search_current_games", {"lookup_scope": "personal", "requirement": {"planned_start_at": start}}),
        actual,
    ) is None
    uncertain = {"lookup_scope": "personal", "clock_role": "arrival_estimate", "has_fixed_opening_authority": False}
    assert validate_table_availability(ToolCall("search_current_games", {"lookup_scope": "personal",
        "requirement": {"game_type": "red_center_mahjong", "stake": 1}}), uncertain) is None


@pytest.mark.parametrize(("verified_end", "retry_end"), [
    (None, "2026-11-26T23:59:59.999999+08:00"),
    ("2026-11-27T06:00:00+08:00", "2026-11-27T06:00:00+08:00"),
])
def test_rejected_availability_lookup_gives_a_complete_retry_window(verified_end, retry_end):
    """在同一回执给出能执行的两端和排除早场的参数，已核实的跨日尾界不缩回当日。"""
    floor = "2026-11-26T18:30:00+08:00"
    evidence = {"lookup_scope": "personal", "clock_role": "arrival_not_before", "arrival_lookup_floor_at": floor}
    if verified_end:
        evidence["opening_window"] = {"start_at": floor, "end_at": verified_end}
    wrong = ToolCall("search_current_games", {"lookup_scope": "personal", "requirement": {
        "stake": 1, "start_time_range": {"start_at": floor, "end_at": "2026-11-27T09:00:00+08:00"},
    }})
    error = validate_table_availability(wrong, evidence)
    assert error and "这次还没有查到库存结果" in error
    assert f"start_at={floor}，end_at={retry_end}，include_nearby=false" in error
    corrected = ToolCall("search_current_games", {"lookup_scope": "personal", "include_nearby": False, "requirement": {
        "stake": 1, "start_time_range": {"start_at": floor, "end_at": retry_end},
    }})
    assert validate_table_availability(corrected, evidence) is None


def test_new_table_preserves_duration_cap_from_executed_lookup():
    """最多打三小时要沿用为新局上限，不能漏掉或换成三小时固定约定。"""
    lookup = ToolResult("search_current_games", True, True, result={"requirement": {"max_duration_hours": 3}})
    fixed = ToolCall("create_game", {"requirement": {"duration_hours": 3}})
    capped = ToolCall("create_game", {"requirement": {"max_duration_hours": 3}})
    assert "max_duration_hours" in validate_tool_call_consistency(fixed, [lookup])
    assert validate_tool_call_consistency(capped, [lookup]) is None
    assert executed_requirement_contract([lookup])["preserve_requirement"] == {"max_duration_hours": 3}


def _rejected_duration(terms, evidence):
    """沿用实际时长核验生成的回执，避免在测试里另写一套拒绝指令。"""
    call = ToolCall("create_game", {"requirement": terms})
    error = validate_table_availability(call, evidence, require_duration_evidence=True)
    assert error
    return ToolResult("create_game", False, False, error=error, result={
        "validation_error": {"code": "verified_table_availability_conflict", "message": error},
        "table_availability_evidence": evidence,
    })


@pytest.mark.parametrize("kind", ["fixed", "flexible", "overnight"])
@pytest.mark.parametrize("evidence", [None, {"lookup_scope": "personal"}, {"lookup_scope": "personal", "max_duration_hours": 3}])
def test_duration_retry_only_releases_rejected_fields(kind, evidence):
    """允许去掉未约定的时长，已核实的上限、非固定类别及其他查局条件仍生效。"""
    terms = {"stake": "1", "duration_kind": kind, "duration_hours": 2, "duration": 2}
    expected = {"stake": "1"}
    if kind != "fixed":
        expected["duration_kind"] = kind
    if evidence is None or evidence.get("max_duration_hours"):
        terms["max_duration_hours"] = 3
    if evidence and evidence.get("max_duration_hours"):
        expected["max_duration_hours"] = 3
    read = ToolResult("search_current_games", True, True, result={"requirement": terms})
    blocked = _rejected_duration(terms, evidence)
    feedback = ToolResult("create_game", False, False, error="mismatch", result={
        "reference_tool_name": "search_current_games", "reference_requirement": terms,
    })
    for previous in ([read, blocked], [read, feedback, blocked]):
        original = deepcopy(previous)
        assert latest_read_requirement(previous, tool_name="search_current_games") == expected
        assert executed_requirement_contract(previous)["preserve_requirement"] == expected
        assert validate_tool_call_consistency(ToolCall("create_game", {"requirement": expected}), previous) is None
        for key in expected:
            missing = {k: v for k, v in expected.items() if k != key}
            assert key in validate_tool_call_consistency(ToolCall("create_game", {"requirement": missing}), previous)
        assert previous == original


def test_duration_retry_expires_on_new_personal_read_and_leaves_other_tools_untouched():
    """同一轮的重查失败、原桌查询都保留修正，新成功查局重新绑定时长。"""
    terms = {"stake": "1", "duration_hours": 4}
    read = ToolResult("search_current_games", True, True, result={"requirement": terms})
    contacts = ToolResult("search_customers", True, True, result={"requirement": terms})
    blocked = _rejected_duration(terms, None)
    retry = ToolCall("create_game", {"requirement": {"stake": "1"}})
    previous = [read, contacts, blocked, ToolResult("search_current_games", False, False, error="denied"),
                ToolResult("search_current_games", True, True, result={"requirement": terms, "lookup_scope": "specific_table"})]
    assert latest_read_requirement(previous, tool_name="search_customers") == terms
    assert validate_tool_call_consistency(retry, previous) is None
    rechecked = ToolResult("search_current_games", True, True, call_id="new",
                           result={"requirement": {"stake": "1", "duration_hours": 2}})
    previous.append(rechecked)
    assert "duration_hours" in validate_tool_call_consistency(retry, previous)
    assert executed_requirement_contract(previous)["preserve_requirement"] == rechecked.result["requirement"]
    assert executed_requirement_contract(previous)["source_call_id"] == "new"
    for unrelated in (ToolResult("create_game", False, False, error="其他工具引用：" + blocked.error),
                      ToolResult("create_game", True, False, error=blocked.error),
                      ToolResult("search_customers", False, False, error=blocked.error)):
        assert "duration_hours" in validate_tool_call_consistency(retry, [read, unrelated])


def test_flexible_game_cannot_start_before_future_lookup_window():
    """即使局有效期足够覆盖未来窗口，无开场下界的人齐开也可能在顾客到达前启动。"""
    window = {"start_at": "2026-11-26T09:30:00+08:00", "end_at": "2026-11-26T18:00:00+08:00"}
    lookup = ToolResult("search_current_games", True, True, result={"requirement": {"start_time_range": window}})
    call = ToolCall("create_game", {"requirement": {"start_time_kind": "asap_when_full"}})
    with using_clock(lambda: datetime.fromisoformat("2026-11-26T09:07:00+08:00")):
        error = validate_tool_call_consistency(call, [lookup])
        assert "no enforceable earliest start" in error and window["start_at"] in error
        assert "提一个可行开场请本人确认" in error
    with using_clock(lambda: datetime.fromisoformat(window["start_at"])):
        assert validate_tool_call_consistency(call, [lookup]) is None


def test_flexible_creation_feedback_distinguishes_search_window_and_duration_cap():
    """人齐开超出实查窗口时保留拒绝，并让主模型凭来源重查或请本人确认开场。"""
    floor = "2026-11-26T19:15:00+08:00"
    narrow_end = "2026-11-26T22:00:00+08:00"
    expiry = "2026-11-26T22:12:00+08:00"

    def search(end):
        return ToolResult("search_current_games", True, True, result={"requirement": {
            "start_time_range": {"start_at": floor, "end_at": end}, "max_duration_hours": 2,
        }})

    # 直接传守卫已经收到的后端核实下界，避免把它当成模型可提交的字段。
    call = ToolCall("create_game", {"requirement": {"start_time_kind": "asap_when_full",
        "opening_not_before_at": floor, "max_duration_hours": 2}})
    with using_clock(lambda: datetime.fromisoformat("2026-11-26T18:12:00+08:00")):
        error = validate_tool_call_consistency(call, [search(narrow_end)])
        assert all(fragment in error for fragment in (
            floor, narrow_end, expiry, "保留本人时长上限", "提一个可行开场请本人确认",
        ))
        assert validate_tool_call_consistency(call, [search(expiry)]) is None


def test_verified_arrival_window_and_stake_do_not_authorize_fixed_opening():
    """核实同一顾客的时段后校验工具参数，授权找桌与承诺固定时间分开。"""
    start = "2026-11-26T09:30:00+08:00"
    window = {"start_at": start, "end_at": "2026-11-26T18:00:00+08:00"}
    stakes = {"min": 2, "max": 3}
    evidence = {"lookup_scope": "personal", "opening_window": window, "accepted_stake_range": stakes,
                "known_cap_score": None, "has_fixed_opening_authority": False}
    def lookup(requirement):
        return validate_table_availability(ToolCall("search_current_games", {"requirement": requirement}), evidence)

    assert "封顶" in lookup({"stake": 2, "cap_score": 3, "start_time_range": window})
    assert "封顶" in lookup({"stake_range": stakes, "cap_score": 3, "start_time_range": window})
    assert "时段" in lookup({"stake_range": stakes, "planned_start_at": start, "start_time_range": window})
    assert "时段" in lookup({"stake_range": stakes, "planned_start_at": start})
    assert lookup({"stake_range": stakes, "start_time_range": window}) is None
    confirmed = evidence | {"has_fixed_opening_authority": True, "opening_window": {"start_at": start, "end_at": start}}
    assert validate_table_availability(ToolCall("search_current_games", {"requirement": {
        "stake_range": stakes, "planned_start_at": start, "start_time_kind": "scheduled",
    }}), confirmed) is None
    create = ToolCall("create_game", {"requirement": {"stake_range": stakes, "planned_start_at": start,
                                                     "start_time_kind": "scheduled"}})
    with using_clock(lambda: datetime.fromisoformat("2026-11-26T09:07:00+08:00")):
        assert "还没选定" in validate_table_availability(create, evidence)
        assert validate_table_availability(create, evidence | {"has_fixed_opening_authority": True}) is None
        assert validate_table_availability(create, evidence | {"lookup_scope": "specific_table"}) is None



@pytest.mark.parametrize("nearby", [
    {"center_at": ANCHOR, "period_start_at": "2026-10-30T00:00:00+08:00",
     "period_end_at": "2026-10-30T23:59:59.999999+08:00"},
    None,
])
def test_approximate_opening_rejection_calls_for_one_opening_confirmation(nearby):
    """近似开场只支持读取；写入拒绝指向本轮可以实际推进的开场追问。"""
    evidence = {"lookup_scope": "personal", "has_fixed_opening_authority": False,
                "nearby_opening_search": nearby, "accepted_stake_range": {"min": 2, "max": 3}}
    create = ToolCall("create_game", {"requirement": {
        "game_type": "red_center_mahjong", "smoke_preference": "no_smoking",
        "stake_range": evidence["accepted_stake_range"], "planned_start_at": ANCHOR, "start_time_kind": "scheduled",
    }})
    error = validate_table_availability(create, evidence)
    assert error is not None
    assert "本次未建局" in error
    assert "保留原组局委托和其他已核实条件" in error
    assert "只请本人确认具体开场" in error and "waiting_user" in error
    assert "已完成的查询" in error and "不要重新征询组局或重试建局" in error


def test_tool_service_enforces_verified_terms_before_store_read_and_write(monkeypatch):
    """工具正常入口把独立核实的档位用于第一次实际查局，错误提案及未选开场的写均无业务动作。"""
    import mahjong_agent_runtime.services.tool_service as tool_service

    at = datetime.fromisoformat("2026-11-26T09:07:00+08:00")
    window = {"start_at": "2026-11-26T09:30:00+08:00", "end_at": "2026-11-26T18:00:00+08:00"}
    stakes = {"min": 2, "max": 3}
    evidence = {"lookup_scope": "personal", "opening_window": window, "accepted_stake_range": stakes,
                "known_cap_score": None, "has_fixed_opening_authority": False}
    seen = []
    def independent_check(_store, _client, message, **_):
        seen.append(message.message_id)
        return evidence

    monkeypatch.setattr(tool_service, "check_table_availability", independent_check)
    with using_clock(lambda: at):
        store = InMemoryAgentStore()
        message = UserMessage("arrival-chat", "guest", "顾客", "帮我凑一桌，我九点半前能到，2块3块都行",
                              message_id="arrival-source", sent_at=at)
        store.append_user_turn(message, "arrival-turn")
        service = ToolExecutionService(store=store, tool_gateway=ToolGateway(store),
            trace_recorder=InMemoryTraceRecorder(), table_availability_client=object())

        def submit(call, step):
            action = AgentAction(goal="找能赶上的桌", objective_status="needs_tool", reasoning_summary="先核实", tool_calls=[call])
            return service.execute_tool_calls(action, message=message, trace_id="arrival-turn",
                previous_step_tool_results=[], step_index=step, run_id="arrival-run",
                run_version=store.conversation_version(message.conversation_id)).tool_results[0]

        wrong = submit(ToolCall("search_current_games", {"requirement": {"stake": 2, "cap_score": 3}}), 1)
        assert not wrong.called and not wrong.allowed and wrong.result["table_availability_evidence"] == evidence
        corrected = submit(ToolCall("search_current_games", {"requirement": {"stake_range": stakes, "start_time_range": window}}), 2)
        assert corrected.called and corrected.allowed and corrected.result["requirement"]["start_time_range"] == window
        unsafe = submit(ToolCall("create_game", {"requirement": {
            "stake_range": stakes, "planned_start_at": window["start_at"], "start_time_kind": "scheduled",
        }, "known_players": [{"customer_id": "guest", "display_name": "顾客"}]}), 3)
        assert not unsafe.called and unsafe.result["validation_error"]["code"] == "verified_table_availability_conflict"
        assert seen == [message.message_id] * 3
        assert not store.games


def explicit_error(reference, proposed):
    call = ToolCall(name="search_current_games", arguments={"requirement": proposed})
    original = deepcopy(call.arguments)
    error, _ = validate_explicit_task_fact_consistency(call, {"explicit_task_facts": {"facts": reference}})
    assert call.arguments == original
    return error


@pytest.mark.parametrize("reference,proposed", [
    ({"start_time": "18:30", "planned_start_at": ANCHOR}, {"start_time": ANCHOR}),
    ({"start_time": "18:30", "planned_start_at": ANCHOR}, {"start_time": UTC_EQUIVALENT}),
    ({"start_time": ANCHOR, "planned_start_at": ANCHOR}, {"start_time": "18:30", "planned_start_at": UTC_EQUIVALENT}),
    ({"start_time": ANCHOR}, {"start_time": UTC_EQUIVALENT}),
    ({"planned_start_at": ANCHOR}, {"planned_start_at": UTC_EQUIVALENT}),
    ({"start_time": "2026-10-30T00:30:00+08:00"}, {"start_time": "2026-10-29T16:30:00Z"}),
    ({"start_time": "00:30", "planned_start_at": "2026-10-30T00:30:00+08:00"}, {"start_time": "2026-10-29T16:30:00Z"}),
    ({"start_time": "18.30"}, {"start_time": "18:30"}),
    # 查局用带日期时区的 start_time_range 覆盖已确认时刻时，即使附带 start_time 也不应误报缺 planned_start_at。
    ({"start_time": "18:30", "planned_start_at": ANCHOR},
     {"start_time": "18:30", "start_time_range": {"start_at": ANCHOR, "end_at": ANCHOR}}),
])
def test_time_guard_accepts_only_proven_representation_equivalence(reference, proposed):
    assert explicit_error(reference, proposed) is None


@pytest.mark.parametrize("reference,proposed", [
    ({"start_time": "18:30"}, {"start_time": ANCHOR}),
    ({"start_time": "18:30", "planned_start_at": "2026-10-30T18:30:00"}, {"start_time": ANCHOR}),
    ({"start_time": "18:30", "planned_start_at": ANCHOR}, {"start_time": "2026-10-31T18:30:00+08:00"}),
    ({"start_time": "18:30", "planned_start_at": ANCHOR}, {"start_time": "2026-10-30T18:30:00+09:00"}),
    ({"start_time": "18:30", "planned_start_at": ANCHOR}, {"start_time": "2026-10-30T10:31:00Z"}),
    ({"start_time": "18:30", "planned_start_at": ANCHOR}, {"start_time": "18:30"}),
    ({"start_time": ANCHOR}, {"start_time": "18:30"}),
    ({"start_time": ANCHOR, "planned_start_at": ANCHOR}, {"start_time": "18:30"}),
    ({"start_time": "18:30", "planned_start_at": ANCHOR}, {"start_time": ANCHOR, "planned_start_at": "2026-10-31T18:30:00+08:00"}),
    ({"start_time": "18:30", "planned_start_at": ANCHOR}, {"start_time": ANCHOR, "planned_start_at": "2026-10-30T18:30:00"}),
    ({"start_time": "18:30", "planned_start_at": "2026-10-30T17:30:00+08:00"}, {"start_time": "2026-10-30T17:30:00+08:00"}),
    ({"start_time": ANCHOR}, {"start_time": "2026-10-31T18:30:00+08:00"}),
    ({"planned_start_at": ANCHOR}, {"planned_start_at": "2026-10-30T18:30:00+09:00"}),
    ({"planned_start_at": ANCHOR}, {"planned_start_at": "2026-10-30T18:30:00"}),
    # start_time_range 未覆盖已确认时刻时仍必须拒绝。
    ({"start_time": "18:30", "planned_start_at": ANCHOR},
     {"start_time": "18:30", "start_time_range": {"start_at": "2026-10-31T18:30:00+08:00", "end_at": "2026-10-31T18:30:00+08:00"}}),
])
def test_time_guard_rejects_missing_anchor_day_offset_and_internal_conflicts(reference, proposed):
    assert explicit_error(reference, proposed)


@pytest.mark.parametrize("proposed,allowed", [
    ({"start_time": "18:30", "planned_start_at": UTC_EQUIVALENT}, True),
    ({"start_time": UTC_EQUIVALENT}, True),
    ({"start_time": "18:30"}, False),
    ({"start_time": "18:30", "planned_start_at": "2026-10-31T18:30:00+08:00"}, False),
    ({"start_time": "18:30", "planned_start_at": "2026-10-30T18:30:00+09:00"}, False),
    ({"start_time": "18:30", "planned_start_at": "2026-10-30T18:30:00"}, False),
])
def test_read_to_create_retains_absolute_date_and_compares_utc_instant(proposed, allowed):
    read = ToolResult(name="search_current_games", called=True, allowed=True,
                      result={"requirement": {"start_time": "18:30", "planned_start_at": ANCHOR}})
    call = ToolCall(name="create_game", arguments={"requirement": proposed})
    before = deepcopy(call.arguments)
    assert (validate_tool_call_consistency(call, [read]) is None) is allowed
    assert call.arguments == before


def test_failed_read_cannot_establish_an_absolute_time_anchor():
    failed_read = ToolResult(name="search_current_games", called=True, allowed=True, error="query failed",
                            result={"requirement": {"start_time": "18:30", "planned_start_at": ANCHOR}})
    call = ToolCall(name="create_game", arguments={"requirement": {"start_time": "19:30"}})
    assert validate_tool_call_consistency(call, [failed_read]) is None


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_new_scheduled_game_cannot_begin_before_the_business_clock(backend, tmp_path):
    """委托已核实也不能新建已过开场的局，正确时点仍可建并在重试时复用结果。"""
    at = datetime.fromisoformat("2026-11-25T19:35:00+08:00")
    store = InMemoryAgentStore() if backend == "memory" else SQLiteAgentStore(tmp_path / "passed-opening.sqlite3")
    gateway = ToolGateway(store)

    def submit(time_terms, sender="guest"):
        return gateway.execute(ToolCall("create_game", {"requirement": {"game_type": "hangzhou_mahjong", "stake": "0.5",
                "max_duration_hours": 3, "start_time_kind": "scheduled", **time_terms}, "known_players": [{"customer_id": sender, "display_name": "顾客"}]}),
            trace_id="opening-guard", step_index=1, conversation_id=f"dm-{sender}", sender_id=sender,
            sender_name="顾客", source_message_id=f"source-{sender}",
            message_reference_contract={"game_creation_authorization": "create"})

    try:
        with using_clock(lambda: at):
            for terms in ({"planned_start_at": "2026-11-25T19:30:00+08:00"}, {"start_time": "19:30"},
                          {"start_time": "2026-11-25T11:30:00Z"}):
                blocked = submit(terms)
                assert not blocked.called and not blocked.allowed and not blocked.state_transitions
                assert blocked.result["validation_error"]["code"] == "create_game_planned_start_passed"
                assert store.idempotent_result(blocked.idempotency_key) is None
            assert not store.games and not store.scheduled_tasks and not store.room_reservations
            on_time = submit({"planned_start_at": at.isoformat()}, sender="already-there")
            future_terms = {"planned_start_at": "2026-11-25T20:15:00+08:00"}
            future = submit(future_terms)
        assert on_time.called and on_time.allowed and on_time.result["game"]["planned_start_at"] == at.isoformat()
        assert future.called and future.allowed and future.result["game"]["planned_start_at"] == future_terms["planned_start_at"]
        with using_clock(lambda: datetime.fromisoformat("2026-11-25T20:16:00+08:00")):
            replay = submit(future_terms)
        assert replay.called and replay.allowed and replay.deduplicated and replay.result["game"] == future.result["game"]
        assert len(store.games) == 2
    finally:
        if backend == "sqlite":
            store._connection.close()


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_flexible_creation_must_not_expire_before_the_successfully_searched_times(backend, tmp_path):
    """同一轮改做人齐开也不能在前序查局的可用时段前到期；当天固定可及时建局。"""
    store = InMemoryAgentStore() if backend == "memory" else SQLiteAgentStore(tmp_path / "query-window.sqlite3")
    stamp = datetime.fromisoformat("2026-11-26T11:07:00+08:00")
    evening = {"start_at": "2026-11-26T19:15:00+08:00", "end_at": "2026-11-26T23:59:00+08:00"}
    try:
        gateway = ToolGateway(store)
        message = UserMessage("time-window", "customer", "顾客", "帮我凑一桌吧 我七点一刻左右能到",
                              message_id="source-window", sent_at=stamp)
        service = ToolExecutionService(store=store, tool_gateway=gateway, trace_recorder=InMemoryTraceRecorder())
        with using_clock(lambda: stamp):
            lookup = gateway.execute(ToolCall("search_current_games", {"requirement": {"start_time_range": evening}}),
                trace_id="window", step_index=1, conversation_id=message.conversation_id,
                sender_id=message.sender_id, sender_name=message.sender_name)
            assert lookup.called and lookup.allowed and executed_requirement_contract([lookup])["searched_opening_window"] == evening
            create = ToolCall("create_game", {"requirement": {"start_time_kind": "asap_when_full"}, "known_players": [{"customer_id": message.sender_id, "display_name": message.sender_name}]})
            result, = service.execute_tool_calls(AgentAction("组桌", "needs_tool", "查局后执行", tool_calls=[create]),
                message=message, trace_id="window", previous_step_tool_results=[lookup], step_index=2,
                run_id="window-run", run_version=store.conversation_version(message.conversation_id), context_payload={}).tool_results
            assert not result.called and not result.allowed and not result.state_transitions
            assert result.result["validation_error"]["code"] == "tool_requirement_consistency_rejected"
            assert "2026-11-26T15:07:00+08:00" in result.error and evening["start_at"] in result.error
            assert not store.games and not store.invite_drafts
            corrected = ToolCall("create_game", {**create.arguments, "requirement": {
                "start_time_kind": "scheduled", "planned_start_at": "2026-11-26T19:30:00+08:00"}})
            assert validate_tool_call_consistency(corrected, [lookup]) is None
            narrowed = {"start_at": "2026-11-26T11:07:00+08:00", "end_at": "2026-11-26T14:00:00+08:00"}
            valid_lookup = ToolResult("search_current_games", True, True, result={"requirement": {"start_time_range": narrowed}})
            assert validate_tool_call_consistency(create, [lookup, valid_lookup]) is None
    finally:
        if backend == "sqlite":
            store._connection.close()


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("anchor_source", ["current", "condition", "missing", "other_sender", "candidate_only"])
def test_service_only_uses_source_bound_current_anchor(backend, anchor_source, tmp_path):
    store = InMemoryAgentStore() if backend == "memory" else SQLiteAgentStore(tmp_path / "time-anchor.sqlite3")
    try:
        trace = InMemoryTraceRecorder()
        message = UserMessage(conversation_id="time-source", sender_id="customer", sender_name="客户",
                              text="2026年10月30日18:30，东八区", message_id="time-source-message")
        store.append_user_turn(message, "time-source")
        store.append_user_turn(UserMessage(conversation_id=message.conversation_id, sender_id="other", sender_name="其他客户",
                                         text="2026年10月30日18:30，东八区", message_id="other-message"), "other-trace")
        assertions = [{"field": "start_time", "value": "18:30", "role": "current", "source_message_id": message.message_id}]
        if anchor_source != "candidate_only":
            assertions.append({"field": "planned_start_at", "value": ANCHOR,
                "role": "condition" if anchor_source == "condition" else "current",
                "source_message_id": "absent" if anchor_source == "missing" else "other-message" if anchor_source == "other_sender" else message.message_id})
        call = ToolCall(name="search_current_games", arguments={"requirement": {"start_time": UTC_EQUIVALENT}})
        service = ToolExecutionService(store=store, tool_gateway=ToolGateway(store=store), trace_recorder=trace)
        processed = service.execute_tool_calls(
            AgentAction(goal="按客户时间查局", objective_status="needs_tool", reasoning_summary="测试来源锚", tool_calls=[call],
                        objective_state={"fact_assertions": assertions}),
            message=message, trace_id="time-source-test", previous_step_tool_results=[], step_index=1,
            run_id="time-source-run", run_version=store.conversation_version(message.conversation_id),
            context_payload={"explicit_task_facts": {"candidates": {"planned_start_at": ANCHOR}}},
        )
        result = processed.tool_results[0]
        assert result.called is (anchor_source == "current")
        assert result.allowed is (anchor_source == "current")
        assert (result.error is None) is (anchor_source == "current")
        assert store.games == {} and not store.invite_drafts
    finally:
        if backend == "sqlite":
            store._connection.close()
