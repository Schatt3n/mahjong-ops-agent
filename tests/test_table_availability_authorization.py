"""验证独立开场核对只能引用同一任务本人来话，且不会重复消耗或放大权限。"""

from copy import deepcopy
from dataclasses import replace
from datetime import datetime, time, timedelta
import json
from pathlib import Path

import pytest

from mahjong_agent_runtime import (
    AgentAction, CustomerProfile, InMemoryAgentStore, InMemoryTraceRecorder, QuotedMessageRef, SQLiteAgentStore, ToolCall, ToolGateway,
    UserMessage,
)
from mahjong_agent_runtime.customer_visible_review import build_reply_self_review_payload
from mahjong_agent_runtime.domains.context_builders.tool_results import compact_tool_payload, compact_tool_result_dict
from mahjong_agent_runtime.domains.delivered_game_offer import (
    DELIVERED_GAME_OFFER, _offer_terms, game_offer_for_review, seat_facts_for_reply, table_duration_facts_for_reply,
)
from mahjong_agent_runtime.domains.table_availability_authorization import (
    check_table_availability, qualified_table_clock, requires_table_clock_review,
)
from mahjong_agent_runtime.group_chat.parsing import parse_explicit_need
from mahjong_agent_runtime.models import using_clock
from mahjong_agent_runtime.runtime import message_idempotency_key
from mahjong_agent_runtime.services import ToolExecutionService
from mahjong_agent_runtime.tool_consistency import (
    apply_approximate_opening_search_evidence, executed_requirement_contract, superseded_read_duration_evidence,
    validate_table_availability,
)


SENT = datetime.fromisoformat("2026-11-26T09:07:00+08:00")
ORIGINAL = "行 帮我凑一桌 红中2块3块的 我九点半前能到 能打到晚上"
SAME_DAY_WINDOW = {"start_at": "2026-11-26T09:07:00+08:00", "end_at": "2026-11-26T18:00:00+08:00"}
ARRIVAL_BY = "2026-11-26T09:30:00+08:00"
MULTI_SENT = SENT.replace(hour=19, minute=37)
MULTI_ORIGINAL = "老板，帮我组一桌吧。1 到 3 档，我 8 点 10 分左右到，打到 10 点。"


class ReviewClient:
    """只模拟独立模型的结构化结果，捕获原样发出的证据和调用次数。"""

    def __init__(self, answers):
        self.answers = iter(answers)
        self.calls = []

    def complete(self, messages, **options):
        self.calls.append((messages, options))
        answer = next(self.answers)
        if isinstance(answer, Exception):
            raise answer
        return answer if isinstance(answer, str) else json.dumps(answer, ensure_ascii=False)


def _incoming(text=ORIGINAL, *, sent=SENT, message_id="current", sender_id="guest"):
    """创建给同一顾客的输入，时间和版本后续盖章由 Store 完成。"""
    return UserMessage("dm", sender_id, "顾客", text, message_id=message_id, sent_at=sent)


def _activate(store, *, started=SENT, reset=False):
    """打开本人任务，使历史过滤基于真实任务身份。"""
    return store.activate_task_context(conversation_id="dm", customer_id="guest", trace_id="task",
                                       activity_at=started, started_at=started, reason="test",
                                       force_new=reset, archive_previous=reset)


def _persist(store, message):
    """使用真实接收事务记录本轮消息标识与版本。"""
    store.accept_user_input(message, trace_id=message.message_id, message_key=message_idempotency_key(message))


def _decision(current=1, **patch):
    """模拟正常拒绝固定开场的客户意思，个别测试修改待验证字段。"""
    return {
        "clock_role": "arrival_by", "lookup_scope": "personal", "opening_window": SAME_DAY_WINDOW,
        "accepted_stake_range": {"min": 2, "max": 3}, "known_cap_score": None,
        "has_fixed_opening_authority": False, "current_ref": current, "supporting_customer_refs": [current],
        **patch,
    }


def _check(store, client, message, trace=None, *, step=1):
    """贴近执行入口调用，不给独立模型传待审工具参数。"""
    return check_table_availability(store, client, message, trace_id=message.message_id, step_index=step,
                                    timeout_seconds=12.0, trace_recorder=trace or InMemoryTraceRecorder())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize(("tool_name", "agreed_duration"), [("join_game", None), ("record_candidate_reply", 3)])
def test_stake_overlap_can_locate_the_table_but_cannot_authorize_a_seat(tmp_path, backend, tool_name, agreed_duration):
    """同一输入已核实的档位不能被只读交集或报名审核覆盖，宽档获本人接受后才占席。"""
    store = InMemoryAgentStore() if backend == "memory" else SQLiteAgentStore(tmp_path / "stake-admission.sqlite3")
    trace = InMemoryTraceRecorder()
    first = _incoming("今晚那桌无烟杭麻0.5到1块的现在能加吗？我七点半才到。",
                      sent=MULTI_SENT, message_id="narrow")
    second = _incoming("那我加吧，0.5到1.5也行，晚上八点能到。",
                       sent=MULTI_SENT + timedelta(minutes=2), message_id="accepted")
    availability = ReviewClient([
        _decision(1, clock_role="arrival_not_before", lookup_scope="specific_table", opening_window=None,
                  accepted_stake_range={"min": 0.5, "max": 1}),
        _decision(2, clock_role="arrival_estimate", lookup_scope="specific_table", opening_window=None,
                  accepted_stake_range={"min": 0.5, "max": 1.5}),
    ])
    participation = ReviewClient([{"scope": "direct_now", "customer_ref": 2, "shop_offer_ref": None}])
    service = ToolExecutionService(store, ToolGateway(store), trace, table_availability_client=availability,
                                   participation_authorization_client=participation)
    with using_clock(lambda: MULTI_SENT):
        terms = {"game_type": "hangzhou_mahjong", "stake_range": {"min": 0.5, "max": 1.5},
                 "start_time_kind": "asap_when_full", "smoke_preference": "no_smoking"}
        if agreed_duration:
            terms["duration_hours"] = agreed_duration
        game, _ = store.create_game(conversation_id="dm", requirement=terms, trace_id="seed", known_players=[{"customer_id": "host", "display_name": "牌友"}], registered_by_customer_id="host")
        _activate(store, started=MULTI_SENT)
        arguments = {"game_id": game.game_id, "customer_id": "guest", "display_name": "顾客"}
        if tool_name == "record_candidate_reply":
            arguments["status"] = "accepted"
        action = AgentAction("处理同桌报名", "needs_tool", "核对本人档位及报名授权",
                             tool_calls=[ToolCall(tool_name, arguments)])
        for current, expected in ((first, False), (second, True)):
            _persist(store, current)
            decision = _check(store, availability, current, trace)
            assert decision["accepted_stake_range"]["max"] == (1.5 if expected else 1)
            receipt, = service.execute_tool_calls(action, message=current, trace_id=current.message_id,
                previous_step_tool_results=[], step_index=2, run_id=current.message_id,
                run_version=store.conversation_version("dm")).tool_results
            assert (receipt.called, receipt.allowed) == (expected, expected), receipt.error
            if not expected:
                assert receipt.result["validation_error"]["code"] == "participation_stake_mismatch"
                assert not receipt.state_transitions and store.require_game(game.game_id).remaining_seats() == 3
            else:
                assert store.require_game(game.game_id).remaining_seats() == 2
        assert len(availability.calls) == 2
        assert len(participation.calls) == (0 if agreed_duration else 1)
    if isinstance(store, SQLiteAgentStore):
        store._connection.close()


@pytest.mark.parametrize("source", ["0103", "0437", "explicit", "profile", "option"])
def test_v9_personal_gameplay_filter_requires_same_customer_evidence(tmp_path, source):
    """私聊未知玩法的试查保留实际参数与候选，另查和建局分别依本人来源。"""
    evidence = Path(__file__).resolve().parents[1] / "docs/venue_simulation_evidence"
    report = json.loads((evidence / "2026-11-27-v9-0103-0437-gameplay-scope.json").read_text(encoding="utf-8"))
    role = "0437" if source == "0437" else "0103"
    case = report["cases"][role]
    actual = next(row for row in report["ledger"] if row["trace_id"] == case["trace_id"] and row["direction"] == "inbound")
    body = actual["text"] + ("，我想打红中。" if source == "explicit" else "")
    at = datetime.fromisoformat(case["business_time"])
    message = _incoming(body, sent=at, message_id=actual["message_id"])
    availability = ReviewClient([case["verified_availability"]["raw"]])
    creation = ReviewClient([case["creation_authorization"]["decision"]] if source == "0437" else [])
    store = SQLiteAgentStore(tmp_path / "personal-gameplay.sqlite3")
    trace = InMemoryTraceRecorder()
    service = ToolExecutionService(store, ToolGateway(store), trace, table_availability_client=availability,
                                   creation_authorization_client=creation)
    lookup = case["actual_successful_reads"][0]["requirement"]
    expected_game = lookup["game_type"]
    other_conditions = {key: value for key, value in lookup.items() if key != "game_type"}

    def submit(name, arguments, step, prior=()):
        action = AgentAction("服务本次找桌", "needs_tool", "按顾客条件查局", tool_calls=[
            ToolCall(name, arguments, call_id=f"step-{step}"),
        ])
        return service.execute_tool_calls(action, message=message, trace_id=message.message_id,
            previous_step_tool_results=list(prior), step_index=step, run_id="gameplay-check",
            run_version=store.conversation_version(message.conversation_id)).tool_results[0]

    with using_clock(lambda: at):
        store.upsert_customer(CustomerProfile(customer_id="guest", display_name="顾客",
            preferred_games=[expected_game] if source == "profile" else []))
        _activate(store, started=at - timedelta(minutes=5))
        if source == "0437":
            previous = case["creation_authorization"]["trusted_conversation"][:-1]
            for row in previous:
                if row["speaker"] == "customer":
                    _persist(store, _incoming(row["text"], sent=at - timedelta(minutes=2), message_id=f"old-{row['ref']}"))
                else:
                    store.append_assistant_turn("dm", row["text"], f"shop-{row['ref']}",
                                                metadata={"delivery_status": "delivered"})
        _persist(store, message)
        types = ["hangzhou_mahjong", expected_game] if source == "option" else ["hangzhou_mahjong"]
        games = {}
        for game_type in types:
            game, _ = store.create_game(conversation_id=f"pool-{game_type}", trace_id=f"seed-{game_type}", requirement={"game_type": game_type, "stake": "0.5", "smoke_preference": "no_smoking",
                             "planned_start_at": "2026-11-25T19:30:00+08:00"}, known_players=[{"customer_id": f"host-{game_type}", "display_name": "牌友"}], registered_by_customer_id=f"host-{game_type}")
            games[game_type] = game.game_id
        store.create_game(conversation_id="unrelated", trace_id="other-stake", requirement={"game_type": expected_game, "stake": "1"}, known_players=[{"customer_id": "unrelated", "display_name": "另一位牌友"}], registered_by_customer_id="unrelated")
        sampled = submit("search_current_games", {"lookup_scope": "personal", "requirement": lookup}, 1)
        assert sampled.called and sampled.allowed, sampled.error
        assert sampled.result["requirement"]["game_type"] == expected_game
        assert [option["game"]["game_id"] for option in sampled.result["matches"]] == ([games[expected_game]] if source == "option" else [])
        known = source in {"explicit", "profile"}
        assert sampled.result.get("exploratory_game_type") == (None if known else expected_game)
        preserved = executed_requirement_contract([sampled])["preserve_requirement"]
        assert preserved["stake"] == "0.5" and ("game_type" in preserved) is known
        action = AgentAction("答复找桌", "waiting_user", "核对具体范围", reply_to_user="你想打哪种麻将？")
        contract = build_reply_self_review_payload(message=message, action=action, review_scope="reply_to_user",
            context_payload={"turn_tool_evidence": [compact_tool_result_dict(sampled.to_dict())]}, review_items=[
                {"item_id": "reply_to_user", "recipient_id": message.sender_id, "text": action.reply_to_user},
            ])["semantic_fidelity_contract"]
        reviewed = contract["game_availability_evidence"]["searches_by_scope"]["personal"]
        assert reviewed.get("exploratory_game_type") == (None if known else expected_game)
        assert "certified_empty_pool" not in reviewed
        assert any("备选说成既有需求" in rule for rule in contract["rules"]) is not known
        if source in {"0103", "0437"}:
            opening = ({"start_time_kind": "asap_when_full"} if source == "0437" else {
                "start_time_kind": "scheduled", "planned_start_at": "2026-11-25T19:30:00+08:00"})
            rejected = submit("create_game", {"requirement": {
                "game_type": expected_game, "stake": "0.5", "smoke_preference": "no_smoking", **opening,
            }, "known_players": [{"customer_id": "guest", "display_name": "顾客"}]}, 2, [sampled])
            assert not rejected.called and not rejected.allowed
            assert rejected.result["validation_error"]["code"] == (
                "create_game_gameplay_required" if source == "0437" else "verified_table_availability_conflict")
            if source == "0437":
                creator_input = json.loads(creation.calls[0][0][1]["content"])
                assert creator_input["latest_existing_game_lookup"]["exploratory_game_type"] == expected_game
        broad = submit("search_current_games", {"lookup_scope": "personal", "requirement": other_conditions}, 3, [sampled])
        assert broad.called and broad.allowed and "exploratory_game_type" not in broad.result
        assert {option["game"]["game_id"] for option in broad.result["matches"]} == set(games.values())
        assert len(store.games) == len(games) + 1 and not store.invite_drafts and not store.room_reservations
    store._connection.close()


@pytest.mark.parametrize("case", ["authorized", "preceding_read", "disabled", "only_inquiry", "forged_bound",
                                  "hard_departure", "expires_before_arrival", "known_duration_past_close",
                                  "ordinary_play_until", "misbound_play_until", "unresolved_second_clock"])
def test_verified_arrival_can_bound_sandbox_formation_without_a_fixed_start(tmp_path, case):
    """核实单独到店或另带普通结束偏好的开场下界，保留独立授权和硬限制。"""
    at = datetime.fromisoformat("2026-11-25T19:02:00+08:00")
    floor = at.replace(hour=19, minute=30)
    if case == "expires_before_arrival":
        at = at.replace(hour=15)
    text = "老板 那帮我组一桌杭州麻将 一块底的 我七点半左右能到 组好了跟我说啊"
    if case == "only_inquiry":
        text = "老板 杭州麻将 一块底的 我七点半左右能到 有现成桌吗"
    elif case == "hard_departure":
        text += "，但最晚十点必须走。"
    elif case == "known_duration_past_close":
        text = "老板 那帮我组一桌杭州麻将 一块底的 我八点左右能到 打四小时。"
    multi_clock = case in {"ordinary_play_until", "misbound_play_until", "unresolved_second_clock"}
    stakes = {"stake_range": {"min": 1, "max": 3}} if multi_clock else {"stake": 1}
    if multi_clock:
        floor = at.replace(hour=19, minute=15)
        text = "要的 那你帮我凑一桌吧 一块到三块的杭麻 我七点一刻能到 打到十点"
    message = _incoming(text, sent=at)
    verified = _decision(clock_role="arrival_estimate", opening_window=None,
                         accepted_stake_range=stakes.get("stake_range", {"min": 1, "max": 1}))
    if case == "hard_departure":
        verified.update(clock_role="other", clock_roles=[
            {"clock_ref": 1, "role": "arrival_estimate"}, {"clock_ref": 2, "role": "departure_deadline"},
        ])
    elif case == "known_duration_past_close":
        verified["agreed_duration_hours"] = 4
    elif multi_clock:
        arrival, other = ("play_until", "arrival_estimate") if case == "misbound_play_until" else (
            "arrival_estimate", "other" if case == "unresolved_second_clock" else "play_until",
        )
        verified.update(clock_role="other", clock_roles=[
            {"clock_ref": 1, "role": arrival}, {"clock_ref": 2, "role": other},
        ])
    availability = ReviewClient([verified])
    approval = {"scope": "inquire", "customer_ref": None, "shop_offer_ref": None} if case == "only_inquiry" else {
        "scope": "create", "customer_ref": 1, "shop_offer_ref": None,
    }
    creation = ReviewClient([approval])
    store = SQLiteAgentStore(tmp_path / "agent.sqlite3")
    trace = InMemoryTraceRecorder()
    service = ToolExecutionService(store, ToolGateway(store), trace,
        table_availability_client=availability, creation_authorization_client=creation,
        sandbox_flexible_opening_closes_at=None if case == "disabled" else time(23, 50))
    terms = {"game_type": "hangzhou_mahjong", **stakes, "start_time_kind": "asap_when_full"}
    if case == "forged_bound":
        terms["opening_not_before_at"] = floor.isoformat()
    if case == "known_duration_past_close":
        terms["duration_hours"] = 4
    action = AgentAction("承接新桌", "needs_tool", "原话核对后登记", tool_calls=[
        ToolCall("create_game", {"requirement": terms, "known_players": [{"customer_id": "guest", "display_name": "顾客"}]}),
    ])
    prior_results = []
    with using_clock(lambda: at):
        _activate(store, started=at)
        _persist(store, message)
        if case in {"preceding_read", "ordinary_play_until"}:
            query_end = "23:59:59" if case == "ordinary_play_until" else "23:59:59.999999"
            read = AgentAction("查现成桌", "needs_tool", "按到店时段查找", tool_calls=[
                ToolCall("search_current_games", {"lookup_scope": "personal", "requirement": {
                    "game_type": "hangzhou_mahjong", **stakes, "start_time_range": {
                        "start_at": floor.isoformat(), "end_at": f"2026-11-25T{query_end}+08:00",
                    },
                }}),
            ])
            prior_results = service.execute_tool_calls(read, message=message, trace_id=message.message_id,
                previous_step_tool_results=[], step_index=1, run_id="v7-0038",
                run_version=store.conversation_version(message.conversation_id)).tool_results
            assert len(prior_results) == 1 and prior_results[0].called and prior_results[0].result["matches"] == []
        result, = service.execute_tool_calls(action, message=message, trace_id=message.message_id,
            previous_step_tool_results=prior_results, step_index=2, run_id="v7-0038",
            run_version=store.conversation_version(message.conversation_id)).tool_results
    if case in {"authorized", "preceding_read", "ordinary_play_until"}:
        assert result.called and result.allowed, result.to_dict()
        game, = SQLiteAgentStore(store.path).games.values()
        assert game.requirement["opening_not_before_at"] == floor.isoformat()
        assert game.planned_start_at is None and game.actual_started_at is None
        assert game.expires_at == at + timedelta(hours=4)
        payload = json.loads(creation.calls[0][0][-1]["content"])
        assert payload["proposed_game_lifecycle"]["opening_not_before_at"] == floor.isoformat()
        assert payload["proposed_game_lifecycle"]["planned_start_at"] is None
        assert "opening_not_before_at" not in terms
        if case == "ordinary_play_until":
            assert not store.room_reservations
            assert not {"duration_hours", "must_end_by", "planned_end_at"} & game.requirement.keys()
    else:
        assert not result.called and not result.allowed and not store.games
        assertion = {"disabled": "没有能落实的最早开场", "only_inquiry": "授权", "forged_bound": "verified backend condition",
                     "hard_departure": "最早开场", "expires_before_arrival": "最早开场",
                     "known_duration_past_close": "最早开场", "misbound_play_until": "最早开场",
                     "unresolved_second_clock": "最早开场"}
        assert assertion[case] in result.error


@pytest.mark.parametrize(("input_kind", "fits"), [("daypart", True), ("daypart", False),
                                                 ("arrival_with_cap", True), ("arrival_with_cap", False)])
def test_bounded_flexible_opening_honors_current_time_window_and_duration_limit(tmp_path, input_kind, fits):
    """由独立证据取得下界，保留可开区间和个人时长上限，不造一个固定开场。"""
    daypart = input_kind == "daypart"
    start_hour = (9 if fits else 16) if daypart else 17
    at = SENT.replace(hour=start_hour, minute=7)
    floor = at.replace(hour=12 if daypart else 19, minute=0 if daypart else 20)
    text = (("帮我凑一桌，一块的杭麻，下午都行。" if fits
             else "我下午四点半才能到，想打这天下午的。帮我凑一桌一块的杭麻。") if daypart
            else "那帮我凑一桌吧 川麻一块 我七点二十能到 打三个小时以内")
    terms = {"game_type": "hangzhou_mahjong" if daypart else "sichuan_mahjong",
             "stake": 1, "start_time_kind": "asap_when_full"}
    if not daypart and fits:
        terms["max_duration_hours"] = 3
    window = {"start_at": at.replace(hour=12, minute=0).isoformat(),
              "end_at": at.replace(hour=18, minute=0).isoformat()}
    availability = ReviewClient([_decision(
        clock_role=("other" if fits else "arrival_not_before") if daypart else "arrival_estimate",
        opening_window=window if daypart else None,
        opening_dayparts={"date": at.date().isoformat(), "parts": ["afternoon"], "source_ref": 1} if daypart else None,
        accepted_stake_range={"min": 1, "max": 1}, max_duration_hours=None if daypart else 3,
    )])
    creation = ReviewClient([{"scope": "create", "customer_ref": 1, "shop_offer_ref": None}])
    store = SQLiteAgentStore(tmp_path / "opening-window.sqlite3")
    service = ToolExecutionService(store, ToolGateway(store), InMemoryTraceRecorder(),
        table_availability_client=availability, creation_authorization_client=creation,
        sandbox_flexible_opening_closes_at=time(23, 50))
    message = _incoming(text, sent=at)
    with using_clock(lambda: at):
        _activate(store, started=at)
        _persist(store, message)
        read = []
        if daypart and fits:
            query = AgentAction("找现成桌", "needs_tool", "按顾客允许的开场查桌", tool_calls=[
                ToolCall("search_current_games", {"lookup_scope": "personal", "requirement": {
                    "game_type": terms["game_type"], "stake": 1, "start_time_range": window,
                }}),
            ])
            read = service.execute_tool_calls(query, message=message, trace_id=message.message_id,
                previous_step_tool_results=[], step_index=1, run_id="window",
                run_version=store.conversation_version("dm")).tool_results
            assert len(read) == 1 and read[0].called and not read[0].result["matches"]
        action = AgentAction("组桌", "needs_tool", "保留核实的开场范围和时长上限", tool_calls=[
            ToolCall("create_game", {"requirement": terms, "known_players": [{"customer_id": "guest", "display_name": "顾客"}]}),
        ])
        receipt, = service.execute_tool_calls(action, message=message, trace_id=message.message_id,
            previous_step_tool_results=read, step_index=2, run_id="window",
            run_version=store.conversation_version("dm")).tool_results
        assert (receipt.called, receipt.allowed) == (fits, fits), receipt.error
        if fits:
            game, = store.games.values()
            assert game.requirement["opening_not_before_at"] == floor.isoformat()
            assert game.planned_start_at is None and game.planned_end_at is None
            assert game.requirement.get("max_duration_hours") == (None if daypart else 3)
        else:
            assert not receipt.state_transitions and not store.games
    store._connection.close()


@pytest.mark.parametrize("same_source", [True, False])
@pytest.mark.parametrize("search_fields", [
    ("duration_hours",), ("max_duration_hours",), ("duration_hours", "max_duration_hours"),
])
def test_personal_duration_search_does_not_choose_duration_of_new_table(same_source, search_fields):
    """个人排查的四小时时长不能阻断经本人授权的新待组桌，也不能变成整桌承诺。"""
    store = InMemoryAgentStore()
    trace = InMemoryTraceRecorder()
    message = _incoming("我想打四个小时，一块的杭麻。没合适的帮我凑一桌吧。")
    availability = ReviewClient([_decision(
        clock_role="other", opening_window=None, agreed_duration_hours=None,
        accepted_stake_range=None, personal_duration_quote="我想打四个小时" if same_source else "我只打三个小时",
    )])
    creation = ReviewClient([{"scope": "create", "customer_ref": 1, "shop_offer_ref": None}])
    service = ToolExecutionService(store, ToolGateway(store), trace,
        table_availability_client=availability, creation_authorization_client=creation)
    terms = {"game_type": "hangzhou_mahjong", "stake": 1}
    with using_clock(lambda: message.sent_at):
        _activate(store)
        _persist(store, message)
        def invoke(call, preceding):
            """继承同轮真实工具回执，不用模拟结果替代写前核验。"""
            action = AgentAction("处理本人委托", "needs_tool", "核对个人时长与整桌约定", tool_calls=[call])
            return service.execute_tool_calls(action, message=message, trace_id=message.message_id,
                previous_step_tool_results=preceding, step_index=len(preceding) + 1, run_id="duration",
                run_version=store.conversation_version("dm")).tool_results[0]

        filters = dict.fromkeys(search_fields, 4)
        read = invoke(ToolCall("search_current_games", {"lookup_scope": "personal",
            "requirement": terms | filters}), [])
        assert read.called and read.result["matches"] == []
        assert {key: read.result["requirement"][key] for key in search_fields} == filters
        proposed = ToolCall("create_game", {"requirement": terms | {"start_time_kind": "asap_when_full"}, "known_players": [{"customer_id": "guest", "display_name": "顾客"}]})
        if same_source:
            evidence = {"lookup_scope": "personal", "personal_duration_quote": "我想打四个小时"}
            for blocked in (
                {**evidence, "max_duration_hours": 4}, {**evidence, "agreed_duration_hours": 4},
                {**evidence, "lookup_scope": "specific_table"}, {**evidence, "lookup_scope": "other"}, {},
            ):
                assert superseded_read_duration_evidence(proposed, [read], blocked) is None
            for unsuitable_read in (
                replace(read, result={**read.result, "matches": [{"game_id": "another-table"}]}),
                replace(read, result={**read.result, "nearby_options": [{"game_id": "another-table"}]}),
                replace(read, result={**read.result, "selection_truncated": True}),
                replace(read, result={**read.result, "lookup_scope": "specific_table"}),
                replace(read, result={**read.result, "lookup_scope": "global"}),
                replace(read, deduplicated=True),
            ):
                assert superseded_read_duration_evidence(proposed, [unsuitable_read], evidence) is None
            if "max_duration_hours" in search_fields:
                wrong_cap = replace(proposed, arguments={**proposed.arguments,
                    "requirement": proposed.arguments["requirement"] | {"max_duration_hours": 4}})
                rejected = invoke(wrong_cap, [read])
                assert not rejected.called and not rejected.allowed and "去掉 max_duration_hours" in rejected.error
                assert not store.games and not creation.calls
        write = invoke(proposed, [read])
        assert (write.called, write.allowed) == (same_source, same_source), write.error
        if same_source:
            game, = store.games.values()
            assert not {"duration_hours", "max_duration_hours"} & game.requirement.keys()
            assert write.result["table_availability_evidence"]["personal_play_duration_only"] is True
            event, = [item.content for item in trace.get_trace(message.message_id) if item.step == "tool_read_duration_superseded"]
            assert event["superseded_fields"] == filters and event["source_evidence_index"] == 0
        else:
            assert all(field in write.error for field in search_fields) and not store.games


@pytest.mark.parametrize("text,qualifier", [
    (ORIGINAL, "前"),
    ("晚上九点半以后才有空", "以后"),
    ("开场八点左右行吗", "左右"),
    ("九点半到", None),
    ("有现成局吗", None),
])
def test_single_clock_observes_qualifiers_without_inferring_role(text, qualifier):
    """资格探测仅识别钟点结构，不判断钟点的业务作用。"""
    clock = qualified_table_clock(_incoming(text))
    assert (clock["qualifier"] if clock else None) == qualifier
    assert clock is None or clock["clock_count"] == 1
    if text == "九点半到":
        assert clock["clock_text"] == "九点半"


def test_multi_clock_eligibility_preserves_order_exact_minutes_and_each_qualifier():
    """词面证据保留每个钟点，带空格分钟和未限定的离店时刻各自有可核对编号。"""
    observation = qualified_table_clock(_incoming(MULTI_ORIGINAL, sent=MULTI_SENT))
    assert observation["clock_count"] == 2
    assert [(item["clock_ref"], item["clock_text"], item["local_candidate_at"], item["qualifier"])
            for item in observation["candidates"]] == [
        (1, "8 点 10 分", "2026-11-26T20:10:00+08:00", "左右"),
        (2, "10 点", "2026-11-26T22:00:00+08:00", None),
    ]
    mixed = qualified_table_clock(_incoming("九点半前能到，11:00开打吗"))
    assert [(item["clock_ref"], item["qualifier"]) for item in mixed["candidates"]] == [(1, "前"), (2, None)]


@pytest.mark.parametrize("text,clock,minute,qualifier", [
    ("我七点四十一能到", "七点四十一", 41, None),
    ("七点四十一分以后我才到", "七点四十一分", 41, "以后"),
    ("七点 四十分 左右能来", "七点 四十分", 40, "左右"),
    ("七点零五能到", "七点零五", 5, None),
    ("七点〇五分能到", "七点〇五分", 5, None),
    ("七点五分前能来", "七点五分", 5, "前"),
    ("七点十能到", "七点十", 10, None),
    ("七点五十九能到", "七点五十九", 59, None),
    ("七点三元的还有位吗", "七点", 0, None),
    ("七点三十块封顶的那桌", "七点", 0, None),
    ("七点三十分钟之后回我", "七点", 0, None),
    ("七点\n四十一块的都行", "七点", 0, None),
])
def test_clock_observation_reads_han_minutes_without_absorbing_adjacent_amounts(text, clock, minute, qualifier):
    """完整的汉字分钟与紧邻的金额、时长和另一条气泡分别识别。"""
    at = SENT.replace(hour=18, minute=30)
    observed = qualified_table_clock(_incoming(text, sent=at))
    assert observed["clock_count"] == 1
    assert observed["clock_text"] == clock and observed["qualifier"] == qualifier
    assert observed["local_candidate_at"] == f"2026-11-26T19:{minute:02d}:00+08:00"


@pytest.mark.parametrize("text", [
    "七点十几分能到", "七点四十几能到", "七点四十多分左右能来", "七点六十一分到", "七点三四分能到",
])
def test_unknown_han_minute_does_not_become_a_precise_clock(text):
    """未确定或非法的分钟保留在原话，不能截成整点或某个精确分钟。"""
    assert qualified_table_clock(_incoming(text, sent=SENT.replace(hour=18))) is None


@pytest.mark.parametrize("text,role,scope,hard", [
    ("这会儿有合适的吗 打到十一点", "departure_deadline", "personal", True),
    ("现在有桌吗，想打到十一点", "play_until", "personal", False),
    ("十一点左右要走，有合适的吗", "departure_deadline", "personal", False),
    ("十一点那桌还有位吗", "opening", "specific_table", False),
])
def test_departure_filter_requires_exact_hard_personal_constraint(text, role, scope, hard):
    """同一钟点可以是硬离店、柔性希望或原桌开场，仅有证据的硬离店成为个人查询合同。"""
    store = InMemoryAgentStore()
    sent_at = datetime.fromisoformat("2026-11-25T19:00:00+08:00")
    _activate(store, started=sent_at)
    message = _incoming(text, sent=sent_at)
    _persist(store, message)
    raw = _decision(lookup_scope=scope, opening_window=None, accepted_stake_range=None, clock_role=role)
    checked = _check(store, ReviewClient([raw]), message)
    deadline = "2026-11-25T23:00:00+08:00"
    assert checked.get("must_end_by") == (deadline if hard else None)
    missing = ToolCall("search_current_games", {"requirement": {}})
    filtered = ToolCall("search_current_games", {"requirement": {"must_end_by": deadline}})
    assert bool(validate_table_availability(missing, checked)) is hard
    assert bool(validate_table_availability(filtered, checked)) is not hard


@pytest.mark.parametrize("store_kind", ["memory", "sqlite"])
def test_named_unscheduled_table_still_found_after_rejecting_personal_arrival_filter(store_kind, tmp_path):
    """最早到店不可抹掉原桌；真实查局、回复反馈与持久座位分别验证。"""
    at = datetime.fromisoformat("2026-11-26T18:39:30+08:00")
    arrival = "2026-11-26T18:48:00+08:00"
    store = InMemoryAgentStore() if store_kind == "memory" else SQLiteAgentStore(tmp_path / "named-table.sqlite3")
    message = _incoming("老板好 那个川麻2-3底无烟的还有位吗 我这边最快18:48到", sent=at)
    review = ReviewClient([_decision(lookup_scope="specific_table", clock_role="arrival_not_before",
                                      opening_window=None, accepted_stake_range=None,
                                      specific_table_smoke={"value": "无烟", "customer_ref": 1, "quote": "那个川麻2-3底无烟的"})])
    trace = InMemoryTraceRecorder()
    service = ToolExecutionService(store=store, tool_gateway=ToolGateway(store), trace_recorder=trace,
                                   table_availability_client=review)
    terms = {"game_type": "sichuan_mahjong", "smoke_preference": "no_smoking", "stake_range": {"min": 2, "max": 3}}
    with using_clock(lambda: at):
        _activate(store, started=at)
        _persist(store, message)
        original, _ = store.create_game(conversation_id="other-owner-dm", requirement=terms | {"start_time_kind": "asap_when_full"}, trace_id="named-board-table", known_players=[{"display_name": "桌主", "customer_id": "table-host"}], registered_by_customer_id="table-host")
        assert original.planned_start_at is None and original.remaining_seats() == 3
        original_state = original.to_dict()

        def submit(requirement, step):
            call = ToolCall("search_current_games", {"requirement": requirement})
            action = AgentAction(goal="查看指定桌的余位", objective_status="needs_tool", reasoning_summary="查原桌", tool_calls=[call])
            return service.execute_tool_calls(action, message=message, trace_id=message.message_id,
                previous_step_tool_results=[], step_index=step, run_id="named-table-run",
                run_version=store.conversation_version(message.conversation_id)).tool_results[0]

        rejected = submit(terms | {"start_time_range": {"start_at": arrival, "end_at": "2026-11-26T23:59:00+08:00"}}, 1)
        assert not rejected.called and not rejected.allowed and "原桌" in rejected.result["instruction"]
        evidence = rejected.result["table_availability_evidence"]
        assert evidence["personal_clocks_not_opening"] == [arrival]
        for fixed in ({"start_time": "18:48"}, {"planned_start_at": "2026-11-26T10:48:00Z"}):
            assert validate_table_availability(ToolCall("search_current_games", {"requirement": terms | fixed}), evidence)
        outcome = submit(terms, 2)
        assert outcome.called and outcome.allowed and outcome.error is None
        assert [(item["game"]["game_id"], item["game"]["planned_start_at"]) for item in outcome.result["matches"]] == [(original.game_id, None)]
        assert len(review.calls) == 1
        assert set(store.games) == {original.game_id}
        assert store.require_game(original.game_id).to_dict() == original_state
        assert store.room_reservations == {}


@pytest.mark.parametrize("text,also_personal,opens", [
    ("18:30开那桌还缺人吗？我最快18:48到", False, "18:30"),
    ("18:48开那桌还缺人吗？我最快18:48到", False, "18:48"),
    ("18:30开那桌还缺人吗？我最快18:48到，别的也帮我看看", True, "18:30"),
])
def test_named_table_keeps_its_own_opening_and_separate_alternative_search(text, also_personal, opens):
    """用每个钟点的实际角色校验，保留原桌开场及另查适合顾客的选项。"""
    at = datetime.fromisoformat("2026-11-26T18:15:00+08:00")
    store = InMemoryAgentStore()
    message = _incoming(text, sent=at)
    _activate(store, started=at)
    _persist(store, message)
    raw = _decision(lookup_scope="specific_table", clock_role="other", opening_window=None, accepted_stake_range=None,
                    also_requests_personal_options=also_personal, clock_roles=[
                        {"clock_ref": 1, "role": "opening"}, {"clock_ref": 2, "role": "arrival_not_before"},
                    ])
    evidence = _check(store, ReviewClient([raw]), message)
    assert evidence is not None
    scope = {"lookup_scope": "specific_table"} if also_personal else {}
    point = ToolCall("search_current_games", {"requirement": {"start_time": opens}, **scope})
    assert validate_table_availability(point, evidence) is None
    arrived = ToolCall("search_current_games", {"requirement": {"start_time": "18:48"}, **scope})
    assert bool(validate_table_availability(arrived, evidence)) is (opens != "18:48")
    if also_personal:
        no_purpose = ToolCall("search_current_games", {"requirement": {"start_time": opens}})
        assert "lookup_scope" in validate_table_availability(no_purpose, evidence)
        window = {"start_at": "2026-11-26T18:48:00+08:00", "end_at": "2026-11-26T23:59:00+08:00"}
        personal = ToolCall("search_current_games", {"requirement": {"start_time_range": window},
                                                      "lookup_scope": "personal", "include_nearby": False})
        assert validate_table_availability(personal, evidence) is None


@pytest.mark.parametrize("store_kind", ["memory", "sqlite"])
def test_mixed_named_and_personal_reads_keep_separate_verified_conditions_and_results(store_kind, tmp_path):
    """同轮两次读取共享原话核实，独立查、独立回灌，个人空范围不能覆盖存在的原桌。"""
    from mahjong_agent_runtime.customer_visible_review import _review_game_availability_evidence
    from mahjong_agent_runtime.tool_consistency import executed_requirement_contract

    at = datetime.fromisoformat("2026-11-26T17:09:31+08:00")
    arrival, departure = "2026-11-26T19:00:00+08:00", "2026-11-26T21:30:00+08:00"
    message = _incoming("现在凑人的那桌是川麻？也想看看红中1块的，我最早七点到，九点半必须走。", sent=at)
    store = InMemoryAgentStore() if store_kind == "memory" else SQLiteAgentStore(tmp_path / "mixed-lookup.sqlite3")
    trace = InMemoryTraceRecorder()
    review = ReviewClient([_decision(lookup_scope="specific_table", clock_role="other", opening_window=None,
        accepted_stake_range=None, also_requests_personal_options=True, clock_roles=[
            {"clock_ref": 1, "role": "arrival_not_before"}, {"clock_ref": 2, "role": "departure_deadline"},
        ])])
    service = ToolExecutionService(store=store, tool_gateway=ToolGateway(store), trace_recorder=trace,
                                   table_availability_client=review)
    with using_clock(lambda: at):
        _activate(store, started=at)
        _persist(store, message)
        original, _ = store.create_game(conversation_id="board-dm", requirement={"game_type": "sichuan_mahjong", "stake": "1", "start_time_kind": "asap_when_full"}, trace_id="board-dm", known_players=[{"display_name": "桌主", "customer_id": "host"}], registered_by_customer_id="host")
        before = original.to_dict()
        window = {"start_at": arrival, "end_at": "2026-11-26T23:59:00+08:00"}

        def execute(calls, step):
            action = AgentAction(goal="原桌与另查", objective_status="needs_tool", reasoning_summary="分开查",
                                 tool_calls=calls)
            return service.execute_tool_calls(action, message=message, trace_id=message.message_id,
                previous_step_tool_results=[], step_index=step, run_id="mixed-table-run",
                run_version=store.conversation_version(message.conversation_id)).tool_results

        drift, missing = execute([
            ToolCall("search_current_games", {"requirement": {"start_time_range": {**window, "start_at": at.isoformat()}},
                                              "lookup_scope": "specific_table"}, call_id="original-bad", depends_on=[]),
            ToolCall("search_current_games", {"requirement": {}}, call_id="no-purpose", depends_on=[]),
        ], 1)
        assert not drift.called and "原桌查找不按开场区间" in drift.error
        assert not missing.called and "lookup_scope" in missing.error
        personal, named = execute([
            ToolCall("search_current_games", {"requirement": {"game_type": "red_center_mahjong", "stake": "1",
                "start_time_range": window, "must_end_by": departure}, "lookup_scope": "personal", "include_nearby": False},
                call_id="red-center", depends_on=[]),
            ToolCall("search_current_games", {"requirement": {}, "lookup_scope": "specific_table"}, call_id="board", depends_on=[]),
        ], 2)
        assert personal.called and personal.allowed and personal.result["matches"] == []
        assert personal.result["requirement"]["must_end_by"] == departure
        assert named.called and named.allowed and [row["game"]["game_id"] for row in named.result["matches"]] == [original.game_id]
        assert named.result["requirement"] == {}
        assert len(review.calls) == 1
        outcome = _review_game_availability_evidence([personal.to_dict(), named.to_dict()], [])
        assert outcome["searches_by_scope"] == {
            "personal": {"status": "completed", "matched_count": 0, "call_id": "red-center",
                         "submitted_filters_without_results": {"game_type": "red_center_mahjong", "stake": "1",
                                                               "start_time_range": window, "must_end_by": departure}},
            "specific_table": {"status": "completed", "matched_count": 1, "call_id": "board"},
        }
        continuity = executed_requirement_contract([personal, named])
        assert continuity["source_call_id"] == "red-center"
        assert continuity["preserve_requirement"]["game_type"] == "red_center_mahjong"
        assert set(store.games) == {original.game_id} and store.require_game(original.game_id).to_dict() == before


@pytest.mark.parametrize("store_kind", ["memory", "sqlite"])
@pytest.mark.parametrize("base_missed_other_target", [False, True], ids=["initial-review", "scope-recheck"])
@pytest.mark.parametrize("qualifier,start,end,expected_match", [
    ("以后", "2026-11-26T19:00:00", "2026-11-27T06:00:00", "late"),
    ("以前", "2026-11-26T18:35:00", "2026-11-26T19:00:00", "early"),
])
def test_mixed_lookup_keeps_qualified_opening_bound_when_verifier_returns_only_daypart(
    store_kind, base_missed_other_target, qualifier, start, end, expected_match, tmp_path,
):
    """原桌能独立查到，另查必须保留明确的开场边界，无窗口的模型判定也不能放宽。"""
    at = SENT.replace(hour=18, minute=35)
    store = InMemoryAgentStore() if store_kind == "memory" else SQLiteAgentStore(tmp_path / "mixed-daypart.sqlite3")
    message = _incoming(f"现在凑人的那桌是川麻？另外晚上七点{qualifier}开的1元红中有没有？", sent=at)
    dayparts = {"date": "2026-11-26", "parts": ["evening"], "source_ref": 1}
    decision = _decision(lookup_scope="specific_table", also_requests_personal_options=True,
                         clock_role="opening", opening_window=None, opening_dayparts=dayparts,
                         accepted_stake_range={"min": 1, "max": 1})
    independent = ([{key: value for key, value in (decision | {"opening_dayparts": None}).items()
                     if key != "also_requests_personal_options"}, decision] if base_missed_other_target else [decision])
    client, trace = ReviewClient(independent), InMemoryTraceRecorder()
    service = ToolExecutionService(store=store, tool_gateway=ToolGateway(store), trace_recorder=trace,
                                   table_availability_client=client)
    verified_window = {"start_at": f"{start}+08:00", "end_at": f"{end}+08:00"}
    widened_window = {"start_at": at.isoformat(), "end_at": "2026-11-26T23:59:59.999999+08:00"}
    with using_clock(lambda: at):
        _activate(store, started=at)
        _persist(store, message)
        games = {}
        for host, game_type, opening in (("board", "sichuan_mahjong", {"start_time_kind": "asap_when_full"}),
                                         ("early", "red_center_mahjong", {"planned_start_at": "2026-11-26T18:50:00+08:00"}),
                                         ("late", "red_center_mahjong", {"planned_start_at": "2026-11-27T02:00:00+08:00"}),
                                         ("next_morning", "red_center_mahjong", {"planned_start_at": "2026-11-27T06:01:00+08:00"})):
            games[host], _ = store.create_game(conversation_id=host, requirement={"game_type": game_type, "stake": "1", **opening}, trace_id=host, known_players=[{"display_name": "桌主", "customer_id": host}], registered_by_customer_id=host)
        initial_states = {game.game_id: game.to_dict() for game in games.values()}

        def query(scope, terms, step):
            action = AgentAction(goal="分别核对原桌和另查", objective_status="needs_tool", reasoning_summary="分开查询",
                tool_calls=[ToolCall("search_current_games", {"requirement": terms, "lookup_scope": scope,
                                                             "include_nearby": False})])
            return service.execute_tool_calls(action, message=message, trace_id=message.message_id,
                previous_step_tool_results=[], step_index=step, run_id="mixed-daypart-run",
                run_version=store.conversation_version(message.conversation_id)).tool_results[0]

        personal = {"game_type": "red_center_mahjong", "stake": "1"}
        rejected = query("personal", {**personal, "start_time_range": widened_window}, 1)
        assert not rejected.called and not rejected.allowed
        assert rejected.result["validation_error"]["code"] == "verified_table_availability_conflict"
        assert rejected.result["table_availability_evidence"]["opening_window"] == verified_window
        assert all(boundary in rejected.error for boundary in verified_window.values())
        named = query("specific_table", {"game_type": "sichuan_mahjong"}, 2)
        filtered = query("personal", {**personal, "start_time_range": verified_window}, 3)
        wrong_stake = query("personal", {**personal, "stake": "2", "start_time_range": verified_window}, 4)
        for actual, expected in ((named, "board"), (filtered, expected_match)):
            assert actual.called and actual.allowed and actual.error is None
            assert [row["game"]["game_id"] for row in actual.result["matches"]] == [games[expected].game_id]
        assert "start_time_range" not in named.result["requirement"]
        assert filtered.result["requirement"]["start_time_range"] == verified_window
        assert not wrong_stake.called and "档位区间" in wrong_stake.error
        assert len(client.calls) == (2 if base_missed_other_target else 1)
        if base_missed_other_target:
            primary, recheck = client.calls
            assert primary[0][1] == recheck[0][1]
            assert "两项并列的查局目的" in recheck[0][0]["content"]
            assert 0 < recheck[1]["timeout_seconds"] <= primary[1]["timeout_seconds"]
            assert any(event.content.get("review_purpose") == "independent_personal_read"
                       and event.step == "table_availability_authorization_reused"
                       for event in trace.get_trace(message.message_id))
        assert {game_id: store.require_game(game_id).to_dict() for game_id in store.games} == initial_states
        assert not store.room_reservations


@pytest.mark.parametrize("recheck", ["original_only", "personal_only", "no_verified_opening", "invalid", "timeout"])
def test_personal_read_recheck_keeps_scope_and_timing_guards_and_is_not_repeated(recheck):
    """不支持两项、缺少开场证据或核验失败时，个人查询不能绕行。"""
    at = SENT.replace(hour=18, minute=35)
    store = InMemoryAgentStore()
    message = _incoming("刚才那桌是川麻吗？我大约八点到，想看下赶不赶得上。", sent=at)
    original = _decision(lookup_scope="specific_table", clock_role="arrival_estimate", opening_window=None,
                         accepted_stake_range=None)
    recheck_result = {
        "original_only": original,
        "personal_only": original | {"lookup_scope": "personal"},
        "no_verified_opening": original | {"also_requests_personal_options": True, "clock_role": "other"},
        "invalid": original | {"also_requests_personal_options": True, "supporting_customer_refs": [99]},
        "timeout": TimeoutError("recheck timed out"),
    }[recheck]
    client, trace = ReviewClient([original, recheck_result]), InMemoryTraceRecorder()
    service = ToolExecutionService(store=store, tool_gateway=ToolGateway(store), trace_recorder=trace,
                                   table_availability_client=client)
    _activate(store, started=at)
    _persist(store, message)
    window = {"start_at": "2026-11-26T20:00:00+08:00", "end_at": "2026-11-27T06:00:00+08:00"}
    turns = [ToolCall("search_current_games", {"lookup_scope": "personal", "requirement": {"start_time_range": window}},
                      call_id="personal", depends_on=[]),
             ToolCall("search_current_games", {"lookup_scope": "specific_table", "requirement": {"game_type": "sichuan_mahjong"}},
                      call_id="named", depends_on=[])]
    for step in (1, 2):
        action = AgentAction(goal="查局", objective_status="needs_tool", reasoning_summary="核对范围", tool_calls=turns)
        personal, named = service.execute_tool_calls(action, message=message, trace_id=message.message_id,
            previous_step_tool_results=[], step_index=step, run_id="personal-recheck-denied",
            run_version=store.conversation_version(message.conversation_id)).tool_results
        assert not personal.called and not personal.allowed
        assert ("开场时间没有核实依据" if recheck == "no_verified_opening" else "查局用途") in personal.error
        assert named.called and named.allowed
    assert len(client.calls) == 2
    assert not store.games and not store.invite_drafts and not store.room_reservations


def test_v5_0103_unverified_personal_opening_rejection_explains_how_to_query_without_it(tmp_path):
    """已查的原桌与未查的个人库存分开，只接受模型显式修正后的查询。"""
    at = datetime.fromisoformat("2026-11-25T19:02:00+08:00")
    prior_at = at - timedelta(minutes=2)
    named_at = "2026-11-25T19:30:00+08:00"
    prior = _incoming("老板，七点半371那桌没搭上，现在有没有晚一点的无烟桌，底注0.5或1都行，我打三四个小时，能搭一桌吗",
                      sent=prior_at, message_id="prior")
    message = _incoming("老板晚上好，那我再问一下七点半那桌有没有搭上；没位的话你帮我组一桌也行，0.5或1底都行，无烟，打三四个小时，你看能组得起来吗？",
                        sent=at)
    verified = _decision(current=3, lookup_scope="specific_table", clock_role="opening", opening_window=None,
                         accepted_stake_range={"min": 0.5, "max": 1})
    independent = verified | {"also_requests_personal_options": True, "clock_role": "other", "supporting_customer_refs": [1, 3]}
    reviewer, trace = ReviewClient([verified, independent]), InMemoryTraceRecorder()
    store = SQLiteAgentStore(tmp_path / "v5-0103-personal.sqlite3")
    service = ToolExecutionService(store, ToolGateway(store), trace, table_availability_client=reviewer)
    terms = {"smoke_preference": "no_smoking", "stake_range": {"min": 0.5, "max": 1}}

    def query(scope, requirement, *, step):
        action = AgentAction("分别查原桌和个人选项", "needs_tool", "区分查询对象", tool_calls=[
            ToolCall("search_current_games", {"lookup_scope": scope, "include_nearby": False, "requirement": requirement},
                     call_id=f"lookup-{step}", depends_on=[]),
        ])
        return service.execute_tool_calls(action, message=message, trace_id=message.message_id,
            previous_step_tool_results=[], step_index=step, run_id="v5-0103-personal",
            run_version=store.conversation_version(message.conversation_id)).tool_results[0]

    def executed_scopes():
        return [event.content["call"]["arguments"]["lookup_scope"]
                for event in trace.get_trace(message.message_id) if event.step == "tool_called"]

    with using_clock(lambda: prior_at):
        other, _ = store.create_game(conversation_id="other-host", requirement={**terms, "game_type": "red_center_mahjong", "planned_start_at": "2026-11-25T20:15:00+08:00",
                         "start_time_kind": "scheduled"}, trace_id="seed-alternative", known_players=[{"customer_id": "other-host", "display_name": "其他牌友"}], registered_by_customer_id="other-host")
        _activate(store, started=prior_at)
        _persist(store, prior)
        store.append_assistant_turn("dm", "今晚这会儿无烟、0.5到1底的现成桌暂时没查到能搭的诶，要不我帮你组一桌？", "shop",
                                    metadata={"delivery_status": "delivered"})

    with using_clock(lambda: at):
        _persist(store, message)
        named = query("specific_table", {"game_type": "hangzhou_mahjong", "planned_start_at": named_at, "start_time": "19:30",
                                        "start_time_kind": "scheduled"}, step=1)
        assert named.called and named.allowed and named.result["matches"] == []
        personal_window = {"start_at": "2026-11-25T19:00:00+08:00", "end_at": "2026-11-26T06:00:00+08:00"}
        rejected = query("personal", {**terms, "start_time_range": personal_window}, step=2)
        assert not rejected.called and not rejected.allowed and "matches" not in rejected.result
        assert rejected.result["validation_error"]["code"] == "verified_table_availability_conflict"
        proof = rejected.result["table_availability_evidence"]
        assert proof["opening_window"] is None and "arrival_lookup_floor_at" not in proof
        assert all(field in rejected.error for field in ("lookup_scope=personal", "start_time_range", "planned_start_at", "start_time"))
        assert "保留其他已核实条件" in rejected.error
        assert "原桌回执只能回答原桌" in rejected.result["instruction"]
        assert "另查没有实际回执前不要说没有合适的桌" in rejected.result["instruction"]
        feedback = compact_tool_payload(rejected.result)
        assert feedback["validation_error"]["message"] == rejected.error
        assert feedback["instruction"] == rejected.result["instruction"]
        assert executed_scopes() == ["specific_table"]

        corrected = query("personal", terms, step=3)
        assert corrected.called and corrected.allowed and corrected.error is None
        requirement = corrected.result["requirement"]
        assert {field: requirement[field] for field in terms} == terms
        assert not {"start_time_range", "planned_start_at", "start_time"}.intersection(requirement)
        assert [match["game"]["game_id"] for match in corrected.result["matches"]] == [other.game_id]

    assert len(reviewer.calls) == 2 and executed_scopes() == ["specific_table", "personal"]
    assert set(store.games) == {other.game_id} and not store.invite_drafts and not store.room_reservations
    store._connection.close()


@pytest.mark.parametrize("case,writes", [
    ("historical", False), ("prior_inquiry", False), ("same_time_arrival", False), ("same_time_question", False),
    ("current_confirmation", True), ("prior_appointment", True),
])
def test_v5_0437_historical_status_requires_an_independent_opening_confirmation(tmp_path, case, writes):
    """旧桌进展可查，只有另一条明确选时的来话能支持按同一钟点建局。"""
    at = datetime.fromisoformat("2026-11-26T11:57:30+08:00")
    prior_at = at.replace(hour=11, minute=7, second=0)
    initial_at = prior_at - timedelta(minutes=2)
    point = "2026-11-26T20:00:00+08:00"
    historical_point = "2026-11-25T20:00:00+08:00"
    original = "老板 我昨晚说的20点那桌杭州麻将还组吗 我带两个朋友 底注1到3都行"
    prior_text = "老板晚上好 那帮我组一桌吧 杭州麻将 底注1到3都行 我带两个朋友 20点能开吗"
    if case == "prior_appointment":
        prior_text = "就按今晚20点开吧 杭州麻将1到3底 我带两个朋友 麻烦组局"
    if case == "current_confirmation":
        original += "。要是还没建，就按今晚20点开吧。"
    if case == "same_time_arrival":
        original += "。今晚20点我能到店。"
    if case == "same_time_question":
        original += "。今晚20点开？"
    prior = _incoming(prior_text, sent=prior_at, message_id="prior")
    message = _incoming(original, sent=at)
    terms = {"game_type": "hangzhou_mahjong", "stake_range": {"min": 1, "max": 3}}
    roles = [{"clock_ref": 1, "role": "opening"}]
    if case in {"current_confirmation", "same_time_arrival", "same_time_question"}:
        roles.append({"clock_ref": 2, "role": "arrival_estimate" if case == "same_time_arrival" else "opening"})
    verify = _decision(5, lookup_scope="personal", clock_role="other", clock_roles=roles,
        opening_customer_ref=3 if case.startswith("prior_") else 5,
        opening_window={"start_at": point, "end_at": point}, accepted_stake_range=terms["stake_range"],
        has_fixed_opening_authority=True, supporting_customer_refs=[1, 3, 5])
    availability, trace = ReviewClient([verify]), InMemoryTraceRecorder()
    creation = ReviewClient([{"scope": "create", "customer_ref": 3, "shop_offer_ref": 2}] if writes else [])
    store = SQLiteAgentStore(tmp_path / "historical-opening.sqlite3")
    service = ToolExecutionService(store, ToolGateway(store), trace, table_availability_client=availability,
                                   creation_authorization_client=creation)

    def submit(call, step):
        action = AgentAction("确认旧桌进度与开场", "needs_tool", "按本人来话核对", tool_calls=[call])
        return service.execute_tool_calls(action, message=message, trace_id=message.message_id,
            previous_step_tool_results=[], step_index=step, run_id="v5-0437-historical",
            run_version=store.conversation_version(message.conversation_id)).tool_results[0]

    with using_clock(lambda: at - timedelta(days=1)):
        historical, _ = store.create_game(conversation_id="old-table", requirement={**terms, "planned_start_at": historical_point, "start_time_kind": "scheduled"}, trace_id="seed-old-table", known_players=[{"customer_id": "guest", "display_name": "顾客"}], registered_by_customer_id="guest")

    with using_clock(lambda: initial_at):
        _activate(store, started=initial_at)
        _persist(store, _incoming("老板中午好 今晚杭州麻将还有位吗 底注1到3都行", sent=initial_at, message_id="initial"))
        store.append_assistant_turn("dm", "今晚这会儿还没有能搭的杭麻1到3底的现成桌诶，要不我帮你组一桌？", "shop",
                                    metadata={"delivery_status": "delivered"})

    with using_clock(lambda: prior_at):
        _persist(store, prior)
        store.append_assistant_turn("dm", "稍等一下", "shop", metadata={"delivery_status": "delivered"})

    with using_clock(lambda: at):
        _persist(store, message)
        if not writes:
            read = submit(ToolCall("search_current_games", {"lookup_scope": "personal", "requirement": (
                terms | ({"start_time_range": {"start_at": point, "end_at": at.replace(hour=23, minute=59, second=59).isoformat()}}
                         if case == "same_time_arrival" else {})
            )}), 1)
            assert read.called and read.allowed and read.result["matches"] == []

        scheduled = {**terms, "planned_start_at": point, "start_time_kind": "scheduled"}
        create = ToolCall("create_game", {"requirement": scheduled, "known_players": [{"customer_id": "guest", "display_name": "顾客"}]})
        result = submit(create, 2)
        if not writes:
            assert not result.called and not result.allowed and "顾客在问以前提过的桌" in result.error
            proof = result.result["table_availability_evidence"]
            assert proof["has_fixed_opening_authority"] is False and proof["opening_customer_ref"] is None
            assert proof["opening_window"] is None and proof["accepted_stake_range"] == terms["stake_range"]
            asap = replace(create, arguments=create.arguments | {"requirement": terms | {"start_time_kind": "asap_when_full"}})
            assert not submit(asap, 3).called
            assert not creation.calls and set(store.games) == {historical.game_id}
        else:
            assert result.called and result.allowed and result.result["game"]["planned_start_at"] == point
            assert len(store.games) == 2 and len(creation.calls) == 1

    assert len(availability.calls) == 1 and not store.room_reservations and not store.invite_drafts
    called = [event.content["call"]["name"] for event in trace.get_trace(message.message_id) if event.step == "tool_called"]
    assert called == (["create_game"] if writes else ["search_current_games"])
    store._connection.close()


@pytest.mark.parametrize("case,text,admitted", [
    ("archived", "老板 371那桌七点半的 我那会儿能到 一块的杭麻有吗 还有位吗", True),
    ("preposed", "老板 七点半开那桌杭麻还有位吗，我那会儿能到", True),
    ("arrival", "371那桌还有位吗 我七点半能到", False),
    ("multiple", "371那桌七点半的还有位吗，173那桌八点的也能搭吗", False),
    ("other_room_quote", "这桌还有位吗 我七点半能到", False),
])
def test_v6_0038_same_clock_can_locate_the_original_table_only_with_attached_words(tmp_path, case, text, admitted):
    """词面确实修饰原桌时允许只读定位，纯到店、两桌歧义和异群引用均不得代替。"""
    at = datetime.fromisoformat("2026-11-25T19:00:00+08:00")
    opening = "2026-11-25T19:30:00+08:00"
    store = SQLiteAgentStore(tmp_path / "v6-named-clock.sqlite3")
    trace = InMemoryTraceRecorder()
    decision = _decision(lookup_scope="specific_table", clock_role="arrival_estimate", opening_window=None,
                         accepted_stake_range=None, clock_roles=None)
    if case == "multiple":
        decision["clock_role"] = "other"
        decision["clock_roles"] = [{"clock_ref": ref, "role": "arrival_estimate"} for ref in (1, 2)]
    verifier = ReviewClient([decision, decision])
    creation = ReviewClient([{"scope": "inquire", "customer_ref": None, "shop_offer_ref": None}])
    service = ToolExecutionService(store, ToolGateway(store), trace, table_availability_client=verifier,
                                   creation_authorization_client=creation)
    terms = {"game_type": "hangzhou_mahjong", "stake": 1}
    message = _incoming(text, sent=at)

    def submit(call, step):
        action = AgentAction("核对顾客提到的原桌", "needs_tool", "区分桌的开场和顾客到店", tool_calls=[call])
        return service.execute_tool_calls(action, message=message, trace_id=message.message_id,
            previous_step_tool_results=[], step_index=step, run_id="v6-named-clock",
            run_version=store.conversation_version(message.conversation_id)).tool_results[0]

    with using_clock(lambda: at - timedelta(minutes=10)):
        target, _ = store.create_game(conversation_id="separate-host", requirement={**terms, "planned_start_at": opening, "start_time_kind": "scheduled"}, trace_id="seed-original", known_players=[{"customer_id": "other-host", "display_name": "牌友"}, *([{"customer_id": "player-2"}, {"customer_id": "player-3"}])], registered_by_customer_id="other-host")
        if case == "other_room_quote":
            group = UserMessage("unrelated-room", "other-speaker", "另一个群成员", "川麻371那桌七点半的，有一位。",
                                message_id="other-group-original", sent_at=at - timedelta(minutes=10),
                                metadata={"source": "group"})
            _persist(store, group)
            message = replace(message, quoted_message=QuotedMessageRef(group.message_id, sender_id=group.sender_id,
                text=group.text, conversation_id=group.conversation_id))

    with using_clock(lambda: at):
        _activate(store, started=at)
        _persist(store, message)
        exact = submit(ToolCall("search_current_games", {"lookup_scope": "specific_table", "requirement": {
            **terms, "start_time": "19:30", "start_time_kind": "scheduled", "needed_seats": 1}}, call_id="named"), 1)
        assert exact.allowed is admitted and exact.called is admitted
        if admitted:
            assert exact.result["requirement"]["start_time"] == "19:30"
            matched, = exact.result["matches"]
            assert matched["game"]["game_id"] == target.game_id and matched["game"]["planned_start_at"] == opening
        else:
            assert "不能把本人到店" in exact.error and "matches" not in exact.result
            assert opening in exact.result["table_availability_evidence"]["personal_clocks_not_opening"]

        personal = submit(ToolCall("search_current_games", {"lookup_scope": "personal", "requirement": terms},
                                   call_id="another-query"), 2)
        assert not personal.called and "查局用途与核实的原话不一致" in personal.error
        proof = personal.result["table_availability_evidence"]
        assert proof["has_fixed_opening_authority"] is False and proof["opening_window"] is None
        assert "also_requests_personal_options" not in proof
        if admitted:
            assert proof["clock_role"] == "arrival_estimate" and proof["personal_clocks_not_opening"] == []

        proposed = submit(ToolCall("create_game", {"requirement": terms | {"planned_start_at": opening, "start_time_kind": "scheduled"}, "known_players": [{"customer_id": "guest", "display_name": "顾客"}]}, call_id="write"), 3)
        assert not proposed.allowed and not proposed.called

    assert len(verifier.calls) == 2 and set(store.games) == {target.game_id}
    assert not store.room_reservations and not store.invite_drafts
    read_calls = [event.content["call"]["call_id"] for event in trace.get_trace(message.message_id)
                  if event.step == "tool_called" and event.content["call"]["name"] == "search_current_games"]
    assert read_calls == (["named"] if admitted else [])
    store._connection.close()


@pytest.mark.parametrize("recheck", ["both", "personal_only", "invalid", "timeout"])
def test_rolling_0022_missing_named_table_scope_requires_confirmed_paired_read(tmp_path, recheck):
    """原桌散场问句与本人另查分别核实；复核不替单独越界调用或写入授权。"""
    at = datetime.fromisoformat("2026-11-26T19:35:00+08:00")
    original_opening = "2026-11-26T19:30:00+08:00"
    arrival = "2026-11-26T20:05:00+08:00"
    window = {"start_at": arrival, "end_at": "2026-11-26T23:59:59.999999+08:00"}
    message = _incoming("老板 看板上19:30那桌川麻快散了吧 有没有0.5或1元档的杭麻桌 我到店得20:05左右", sent=at)
    primary = _multi_decision("other", "arrival_estimate") | {"accepted_stake_range": {"min": 0.5, "max": 1}}
    # 故意改变别桌档位，证明原桌的复核不会扩散到本人的查询或既有写入边界。
    both = _multi_decision("opening", "arrival_estimate", lookup_scope="specific_table",
        also_requests_personal_options=True) | {"accepted_stake_range": {"min": 2, "max": 3}}
    second = {"both": both, "personal_only": primary, "invalid": both | {"supporting_customer_refs": [42]},
              "timeout": TimeoutError("scope recheck unavailable")}[recheck]
    reviewer, trace = ReviewClient([primary, second]), InMemoryTraceRecorder()
    store = SQLiteAgentStore(tmp_path / "mixed-0022.sqlite3")
    service = ToolExecutionService(store, ToolGateway(store), trace, table_availability_client=reviewer)

    def submit(*calls, step):
        action = AgentAction("分别核对川麻原桌和本人另一桌", "needs_tool", "分开查询用途", tool_calls=list(calls))
        return service.execute_tool_calls(action, message=message, trace_id=message.message_id,
            previous_step_tool_results=[], step_index=step, run_id="rolling-0022-named-recheck",
            run_version=store.conversation_version(message.conversation_id)).tool_results

    with using_clock(lambda: at - timedelta(minutes=15)):
        original, _ = store.create_game(conversation_id="original-owner", requirement={"game_type": "sichuan_mahjong", "stake": 1,
            "planned_start_at": original_opening, "start_time_kind": "scheduled"}, trace_id="seed-original", known_players=[{"customer_id": "original-owner", "display_name": "牌友"}], registered_by_customer_id="original-owner")
        other, _ = store.create_game(conversation_id="hangzhou-owner", requirement={"game_type": "hangzhou_mahjong", "stake": 1,
            "planned_start_at": "2026-11-26T20:30:00+08:00", "start_time_kind": "scheduled"}, trace_id="seed-other", known_players=[{"customer_id": "hangzhou-owner", "display_name": "另一牌友"}], registered_by_customer_id="hangzhou-owner")

    with using_clock(lambda: at):
        _activate(store, started=at)
        _persist(store, message)
        specific = ToolCall("search_current_games", {"lookup_scope": "specific_table",
            "requirement": {"game_type": "sichuan_mahjong", "start_time": "19:30", "start_time_kind": "scheduled"}},
            call_id="lookup_original_table", depends_on=[])
        personal = ToolCall("search_current_games", {"lookup_scope": "personal", "include_nearby": False,
            "requirement": {"game_type": "hangzhou_mahjong", "stake_range": {"min": 0.5, "max": 1}, "start_time_range": window}},
            call_id="lookup_hangzhou_personal", depends_on=[])
        isolated, = submit(specific, step=1)
        assert not isolated.called and "查局用途与核实的原话不一致" in isolated.error and len(reviewer.calls) == 1

        overnight = replace(personal, arguments=personal.arguments | {"requirement": personal.arguments["requirement"] | {
            "start_time_range": {"start_at": arrival, "end_at": "2026-11-27T06:00:00+08:00"},
        }})
        original_pair, wrong_scope = submit(specific, overnight, step=2)
        assert not wrong_scope.called and window["end_at"] in wrong_scope.error
        corrected, = submit(personal, step=3)
        named, own = submit(specific, personal, step=4)
        for actual in (corrected, own):
            assert actual.called and actual.allowed
            assert [row["game"]["game_id"] for row in actual.result["matches"]] == [other.game_id]
            assert actual.result["requirement"]["start_time_range"] == window
        for actual in (original_pair, named):
            if recheck == "both":
                assert actual.called and actual.allowed
                match, = actual.result["matches"]
                assert match["game"]["game_id"] == original.game_id and match["game"]["status"] == "forming"
                assert "stake_range" not in actual.result["requirement"] and "start_time_range" not in actual.result["requirement"]
            else:
                assert not actual.called and "查局用途与核实的原话不一致" in actual.error

        if recheck == "both":
            write = ToolCall("create_game", {"requirement": {"game_type": "hangzhou_mahjong", "stake_range": {"min": 0.5, "max": 1}, "planned_start_at": arrival,
                                "start_time_kind": "scheduled"}, "known_players": [{"customer_id": "guest", "display_name": "顾客"}]}, call_id="write", depends_on=["lookup_original_table"])
            _, _, denied = submit(specific, personal, write, step=5)
            assert not denied.called and "还没选定" in denied.error
            assert denied.result["table_availability_evidence"]["lookup_scope"] == "personal"
            assert "also_requests_personal_options" not in denied.result["table_availability_evidence"]
    first_call, recheck_call = reviewer.calls
    assert first_call[0][1] == recheck_call[0][1]
    assert "快散了吧" in recheck_call[0][0]["content"]
    assert 0 < recheck_call[1]["timeout_seconds"] <= first_call[1]["timeout_seconds"]
    events = trace.get_trace(message.message_id)
    assert any(event.content.get("review_purpose") == "independent_specific_table_read"
               and event.step == "table_availability_authorization_reused" for event in events)
    assert set(store.games) == {original.game_id, other.game_id} and not store.invite_drafts and not store.room_reservations
    store._connection.close()


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("case", ["accepts_table", "asks_for_other_table", "undelivered", "other_customer"])
def test_delivered_original_table_can_be_rechecked_without_a_personal_query(tmp_path, backend, case):
    """接受本人实收原桌的来话可单独复核，缺送达或明确换目标时仍受原用途约束。"""
    store = InMemoryAgentStore() if backend == "memory" else SQLiteAgentStore(tmp_path / "delivered-reference.sqlite3")
    at = SENT.replace(hour=19)
    opening = _incoming("还有那桌无烟杭麻能搭吗？", sent=at, message_id="first")
    terms = {"game_type": "hangzhou_mahjong", "stake_range": {"min": 0.5, "max": 1.5},
             "smoke_preference": "no_smoking", "start_time_kind": "asap_when_full"}
    with using_clock(lambda: at):
        task, _ = _activate(store, started=at)
        _persist(store, opening)
        game, _ = store.create_game(conversation_id="other-private", requirement=terms, trace_id="seed-table", known_players=[{"customer_id": "host", "display_name": "牌友"}], registered_by_customer_id="host")
        store.append_assistant_turn("dm", "无烟杭麻，人齐开，0.5 到 1.5 元，开场和打多久都没定。",
            trace_id="first-reply", metadata={"task_context_id": task.task_context_id,
                "conversation_version": store.conversation_version("dm"), "delivery_status": "pending_operator_send",
                DELIVERED_GAME_OFFER: {"game_id": game.game_id, "terms": _offer_terms(game.to_dict()),
                    "recipient_id": "other" if case == "other_customer" else "guest", "game_reference_only": True}})
        if case != "undelivered":
            assert store.claim_assistant_reply_delivery("dm", trace_id="first-reply")
            assert store.mark_assistant_reply_delivered("dm", trace_id="first-reply")
    next_at = at + timedelta(minutes=2)
    text = ("再帮我看看有没有另一桌，我七点半到，打到十点左右。" if case == "asks_for_other_table"
            else "那我加吧，0.5到1.5也行，我七点半到，打到十点左右。")
    message = _incoming(text, sent=next_at)
    current_ref = 2 if case == "undelivered" else 3
    primary = _multi_decision("arrival_not_before", "play_until", current_ref=current_ref, supporting_customer_refs=[current_ref])
    specific = {**primary, "lookup_scope": "specific_table"}
    has_receipt = case in {"accepts_table", "asks_for_other_table"}
    decisions = [primary]
    if has_receipt:
        decisions.append(specific if case == "accepts_table" else primary)
    review = ReviewClient(decisions)
    trace = InMemoryTraceRecorder()
    service = ToolExecutionService(store, ToolGateway(store), trace, table_availability_client=review)
    original = ToolCall("search_current_games", {"lookup_scope": "specific_table", "requirement": terms},
                        call_id="read-original")
    with using_clock(lambda: next_at):
        _persist(store, message)
        action = AgentAction("核对原桌", "needs_tool", "仅查看该桌余位", tool_calls=[original])
        read, = service.execute_tool_calls(action, message=message, trace_id=message.message_id,
            previous_step_tool_results=[], step_index=1, run_id="delivered-read-recheck",
            run_version=store.conversation_version("dm")).tool_results
    assert len(review.calls) == (2 if has_receipt else 1)
    first_input = json.loads(review.calls[0][0][1]["content"])
    if has_receipt:
        assert first_input["delivered_table_reference"] == {"game_id": game.game_id, "terms": _offer_terms(game.to_dict())}
        assert review.calls[0][0][1] == review.calls[1][0][1]
        assert "只用于只读复核" in review.calls[1][0][0]["content"]
    else:
        assert "delivered_table_reference" not in first_input
    if case == "accepts_table":
        assert read.called and read.allowed
        assert [row["game"]["game_id"] for row in read.result["matches"]] == [game.game_id]
        assert read.result["lookup_scope"] == "specific_table" and "start_time_range" not in read.result["requirement"]
    else:
        assert not read.called and "lookup_scope=personal" in read.error
    assert store.require_game(game.game_id).remaining_seats() == 3
    assert not store.room_reservations and not store.invite_drafts
    if isinstance(store, SQLiteAgentStore):
        store._connection.close()


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("case", [
    "optional_null", "undelivered", "other_recipient", "string_flag", "invalid_mixed_flag", "named_only", "history_only",
])
def test_delivered_offer_personal_recheck_keeps_rejected_table_terms_out(tmp_path, backend, case):
    """收到单桌推荐后的另找来话可独立复核，只读且不能借用被拒原桌的时段或时长。"""
    store = InMemoryAgentStore() if backend == "memory" else SQLiteAgentStore(tmp_path / "personal-after-offer.sqlite3")
    at = SENT.replace(hour=11, minute=5)
    next_at = at + timedelta(minutes=2)
    start = at.replace(hour=14, minute=0).isoformat()
    terms = {"game_type": "hangzhou_mahjong", "stake": "1", "planned_start_at": start, "start_time_kind": "scheduled"}
    first = _incoming("老板好 今天下午两点那桌杭麻一块的还有位吗", sent=at, message_id="check-named")
    message = _incoming("老板好 这桌最多两小时我打不了那么久 我一般打三小时 我晚点再来 还有别的局跟我说声",
                        sent=next_at)
    with using_clock(lambda: at):
        task, _ = _activate(store, started=at)
        _persist(store, first)
        original, _ = store.create_game(conversation_id="original-private", requirement=terms | {"max_duration_hours": 2}, trace_id="seed-original", known_players=[{"customer_id": "host", "display_name": "牌友"}], registered_by_customer_id="host")
        other, _ = store.create_game(conversation_id="other-private", trace_id="seed-other", requirement=terms | {"planned_start_at": at.replace(hour=16, minute=0).isoformat()}, known_players=[{"customer_id": "another-host", "display_name": "其他牌友"}], registered_by_customer_id="another-host")
        store.append_assistant_turn("dm", "有位的，两点那桌杭麻一块的，现在还差三位，最多打两小时，你要来吗？",
            trace_id="delivered-offer", metadata={"task_context_id": task.task_context_id,
                "conversation_version": store.conversation_version("dm"), "delivery_status": "pending_operator_send",
                DELIVERED_GAME_OFFER: {"game_id": original.game_id, "terms": _offer_terms(original.to_dict()),
                    "recipient_id": "another-customer" if case == "other_recipient" else "guest", "game_reference_only": True}})
        if case != "undelivered":
            assert store.claim_assistant_reply_delivery("dm", trace_id="delivered-offer")
            assert store.mark_assistant_reply_delivered("dm", trace_id="delivered-offer")
    current_ref = 2 if case == "undelivered" else 3
    original_target = _decision(current_ref, lookup_scope="specific_table", clock_role="other", opening_window=None,
                                accepted_stake_range=None, agreed_duration_hours=None, max_duration_hours=None)
    personal_only = original_target | {
        "lookup_scope": "specific_table" if case == "named_only" else "personal",
        "also_requests_personal_options": {"string_flag": "true", "invalid_mixed_flag": True}.get(case),
        "personal_duration_quote": message.text,
    }
    if case == "history_only":
        personal_only["supporting_customer_refs"] = [1]
    review = ReviewClient([original_target, personal_only])
    creation = ReviewClient([])
    trace = InMemoryTraceRecorder()
    service = ToolExecutionService(store, ToolGateway(store), trace, table_availability_client=review,
                                   creation_authorization_client=creation)
    requirement = {"game_type": "hangzhou_mahjong"}
    with using_clock(lambda: next_at):
        _persist(store, message)
        if case == "optional_null":
            wrong_start = _execute_scope_search(service, message, requirement | {"start_time_range": {
                "start_at": start, "end_at": start}}, step=1)
            assert not wrong_start.called and "拟查的开场时间没有核实依据" in wrong_start.error
            wrong_duration = _execute_scope_search(service, message, requirement | {"max_duration_hours": 2}, step=2)
            assert not wrong_duration.called and "不支持拟查的固定时长或最多可打时长" in wrong_duration.error
            action = AgentAction("另查牌局", "needs_tool", "不用原桌的开场和时长", tool_calls=[
                ToolCall("search_current_games", {"lookup_scope": "personal", "requirement": requirement}, call_id="personal"),
                ToolCall("search_current_games", {"lookup_scope": "specific_table", "requirement": terms}, call_id="specific"),
                ToolCall("create_game", {"requirement": terms | {"max_duration_hours": 2}, "known_players": [{"customer_id": "guest", "display_name": "顾客"}]}, call_id="write", depends_on=["personal"]),
            ])
            read, specific, write = service.execute_tool_calls(action, message=message, trace_id=message.message_id,
                previous_step_tool_results=[], step_index=3, run_id="duration-and-arrival-run",
                run_version=store.conversation_version("dm")).tool_results
            assert read.called and read.result["lookup_scope"] == "personal"
            assert other.game_id in {row["game"]["game_id"] for row in read.result["matches"]}
            assert not set(read.result["requirement"]) & {"planned_start_at", "start_time_range", "max_duration_hours"}
            assert specific.called and specific.result["lookup_scope"] == "specific_table"
            assert [row["game"]["game_id"] for row in specific.result["matches"]] == [original.game_id]
            assert not write.called and write.result["table_availability_evidence"]["lookup_scope"] == "specific_table"
        else:
            read = _execute_scope_search(service, message, requirement, step=1)
            assert not read.called and "查局用途与核实的原话不一致" in read.error
    assert len(review.calls) == 2 and not creation.calls
    assert review.calls[0][0][1] == review.calls[1][0][1]
    assert store.require_game(original.game_id).remaining_seats() == 3
    assert set(store.games) == {original.game_id, other.game_id} and not store.invite_drafts and not store.room_reservations
    if isinstance(store, SQLiteAgentStore):
        store._connection.close()


def test_personal_read_recheck_is_not_available_to_a_write_in_the_same_plan():
    """原桌核验继续约束同计划的写工具，另一条查询的复核不能改变它。"""
    at = SENT.replace(hour=18, minute=35)
    store = InMemoryAgentStore()
    message = _incoming("八点开那桌是川麻吗？另外九点开的一块红中有吗？", sent=at)
    original = _decision(lookup_scope="specific_table", clock_role="other", opening_window=None,
                         accepted_stake_range=None,
                         clock_roles=[{"clock_ref": 1, "role": "opening"}, {"clock_ref": 2, "role": "opening"}])
    opening = "2026-11-26T21:00:00+08:00"
    range_at_opening = {"start_at": opening, "end_at": opening}
    confirmed = original | {"also_requests_personal_options": True, "opening_window": range_at_opening}
    client, trace = ReviewClient([original, confirmed]), InMemoryTraceRecorder()
    creation = ReviewClient([])
    service = ToolExecutionService(store=store, tool_gateway=ToolGateway(store), trace_recorder=trace,
                                   table_availability_client=client, creation_authorization_client=creation)
    _activate(store, started=at)
    _persist(store, message)
    with using_clock(lambda: at):
        action = AgentAction(goal="查局", objective_status="needs_tool", reasoning_summary="核对范围", tool_calls=[
            ToolCall("search_current_games", {"lookup_scope": "personal", "requirement": {"start_time_range": range_at_opening}},
                     call_id="personal", depends_on=[]),
            ToolCall("create_game", {"requirement": {"stake": "1", "start_time_kind": "scheduled", "planned_start_at": opening}, "known_players": [{"customer_id": "guest", "display_name": "顾客"}]},
                     call_id="write", depends_on=["personal"]),
        ])
        personal, write = service.execute_tool_calls(action, message=message, trace_id=message.message_id,
            previous_step_tool_results=[], step_index=1, run_id="personal-recheck-write-isolation",
            run_version=store.conversation_version(message.conversation_id)).tool_results
    assert personal.called and personal.allowed
    assert not write.called and not write.allowed and "未核实为本人组织新局" in write.error
    assert not write.result["table_availability_evidence"].get("also_requests_personal_options")
    assert len(client.calls) == 2 and not creation.calls
    assert not store.games and not store.invite_drafts and not store.room_reservations


def test_personal_read_recheck_is_invalidated_by_new_input_before_execution():
    """核验期间到达更新来话，旧版本的另查不进入网关。"""
    store = InMemoryAgentStore()
    _activate(store)
    message = _incoming("午后那桌是川麻吗？两点以后有红中吗？")
    _persist(store, message)
    original = _decision(lookup_scope="specific_table", clock_role="opening", opening_window=None, accepted_stake_range=None)

    class NewInputDuringRecheck(ReviewClient):
        """第二次核验等待期间提交更新的通道来话。"""

        def complete(self, messages, **options):
            if self.calls:
                _persist(store, _incoming("我先不看了。", sent=SENT + timedelta(seconds=1), message_id="new"))
            return super().complete(messages, **options)

    client = NewInputDuringRecheck([original, original | {"also_requests_personal_options": True}])
    trace = InMemoryTraceRecorder()
    service = ToolExecutionService(store=store, tool_gateway=ToolGateway(store), trace_recorder=trace,
                                   table_availability_client=client)
    action = AgentAction(goal="查其他局", objective_status="needs_tool", reasoning_summary="核对范围", tool_calls=[
        ToolCall("search_current_games", {"lookup_scope": "personal", "requirement": {}}),
    ])
    execution = service.execute_tool_calls(action, message=message, trace_id=message.message_id,
        previous_step_tool_results=[], step_index=1, run_id="personal-recheck-stale",
        run_version=store.conversation_version(message.conversation_id))
    assert len(client.calls) == 2 and execution.stop_loop
    assert all(not result.called for result in execution.tool_results)
    events = trace.get_trace(message.message_id)
    assert all(event.step != "tool_called" for event in events)
    assert any(event.step == "table_availability_authorization_superseded"
               and event.content.get("review_purpose") == "independent_personal_read" for event in events)


@pytest.mark.parametrize("store_kind", ["memory", "sqlite"])
@pytest.mark.parametrize("verified_cap", [None, 16])
def test_verified_single_stake_allows_exact_search_without_widening_or_changing_cap(store_kind, verified_cap, tmp_path):
    """固定底注和同点区间都能正式查局，区间扩大和封顶偏离仍在执行前被拒。"""
    at = SENT.replace(hour=18)
    store = InMemoryAgentStore() if store_kind == "memory" else SQLiteAgentStore(tmp_path / "single-stake.sqlite3")
    cap_text = "，封顶16" if verified_cap is not None else ""
    message = _incoming(f"晚上七点半开，有杭麻1块底的现成桌吗{cap_text}？", sent=at)
    opening = "2026-11-26T19:30:00+08:00"
    single_stake = {"min": 1, "max": 1}
    verified = _decision(clock_role="opening", opening_window={"start_at": opening, "end_at": opening},
                         has_fixed_opening_authority=True, accepted_stake_range=single_stake,
                         known_cap_score=verified_cap)
    client, trace = ReviewClient([verified]), InMemoryTraceRecorder()
    service = ToolExecutionService(store=store, tool_gateway=ToolGateway(store), trace_recorder=trace,
                                   table_availability_client=client)
    cap_terms = {"cap_score": verified_cap} if verified_cap is not None else {}
    table_terms = {"game_type": "hangzhou_mahjong", "planned_start_at": opening}
    with using_clock(lambda: at):
        _activate(store, started=at)
        _persist(store, message)
        game, _ = store.create_game(conversation_id="one-stake-host", trace_id="one-stake-host", requirement=table_terms | {"stake": "1"} | cap_terms, known_players=[{"display_name": "桌主", "customer_id": "host"}], registered_by_customer_id="host")
        initial_game = game.to_dict()

        def search(terms, step):
            action = AgentAction(goal="查同一底注的现成桌", objective_status="needs_tool", reasoning_summary="核实牌桌",
                                 tool_calls=[ToolCall("search_current_games", {"requirement": table_terms | terms})])
            return service.execute_tool_calls(action, message=message, trace_id=message.message_id,
                previous_step_tool_results=[], step_index=step, run_id="single-stake-run",
                run_version=store.conversation_version(message.conversation_id)).tool_results[0]

        broader = search({"stake_range": {"min": 1, "max": 2}} | cap_terms, 1)
        changed_cap = search({"stake": "1", "cap_score": 24}, 2)
        for rejected in (broader, changed_cap):
            assert not rejected.called and not rejected.allowed
            assert rejected.result["validation_error"]["code"] == "verified_table_availability_conflict"
            evidence = rejected.result["table_availability_evidence"]
            assert evidence["accepted_stake_range"] == single_stake and evidence["known_cap_score"] == verified_cap
        for step, terms in ((3, {"stake": "1"}), (4, {"stake_range": single_stake})):
            result = search(terms | cap_terms, step)
            assert result.called and result.allowed and result.error is None
            assert [row["game"]["game_id"] for row in result.result["matches"]] == [game.game_id]
        assert len(client.calls) == 1
        assert set(store.games) == {game.game_id} and store.require_game(game.game_id).to_dict() == initial_game
        assert not store.room_reservations


def test_verified_personal_departure_is_required_on_executed_read_instead_of_invented_hours():
    """通过正常工具服务核实当前无后缀钟点，保留绝对结束界限并拒绝用统一小时上限替代。"""
    at = datetime.fromisoformat("2026-11-25T19:00:00+08:00")
    store = InMemoryAgentStore()
    message = _incoming("这会儿有合适的吗 打到十一点", sent=at)
    bridge = ReviewClient([_decision(clock_role="departure_deadline", opening_window=None, accepted_stake_range=None)])
    trace = InMemoryTraceRecorder()
    service = ToolExecutionService(store=store, tool_gateway=ToolGateway(store), trace_recorder=trace,
                                   table_availability_client=bridge)
    deadline = "2026-11-25T23:00:00+08:00"
    with using_clock(lambda: at):
        _activate(store, started=at)
        _persist(store, message)
        for label, start, length in (("too-long", "19:30", 4), ("fits", "19:45", 2)):
            store.create_game(conversation_id=label, requirement={"planned_start_at": f"2026-11-25T{start}:00+08:00", "duration_hours": length}, trace_id=label, known_players=[{"customer_id": label, "display_name": "桌主"}], registered_by_customer_id=label)

        def submit(terms, step):
            call = ToolCall("search_current_games", {"requirement": terms})
            action = AgentAction(goal="查十一点前能结束的桌", objective_status="needs_tool", reasoning_summary="先查",
                                 tool_calls=[call])
            return service.execute_tool_calls(action, message=message, trace_id=message.message_id,
                previous_step_tool_results=[], step_index=step, run_id="deadline-run",
                run_version=store.conversation_version(message.conversation_id)).tool_results[0]

        bad = submit({"max_duration_hours": 4}, 1)
        assert not bad.called and f"must_end_by={deadline}" in bad.error
        invented_cap = submit({"must_end_by": deadline, "max_duration_hours": 4}, 2)
        assert not invented_cap.called and "小时上限" in invented_cap.error
        bad_date = submit({"must_end_by": "2026-11-25T23:30:00+08:00"}, 3)
        assert not bad_date.called and f"must_end_by={deadline}" in bad_date.error
        good = submit({"must_end_by": deadline}, 4)
    assert good.called and good.allowed and good.result["requirement"]["must_end_by"] == deadline
    only_match, = good.result["matches"]
    assert only_match["game"]["planned_start_at"] == "2026-11-25T19:45:00+08:00"
    assert not good.result["alternatives"] and len(bridge.calls) == 1
    assert len([event for event in trace.get_trace(message.message_id) if event.step == "tool_called"]) == 1


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize(("text", "scope", "review_hours", "accept"), [
    ("那你帮我组一桌吧 红中 块底二到三 我打五个小时左右 组好了叫我", "personal", 5, False),
    ("帮我组一桌红中，定好就打五个小时", "personal", 5, True),
    ("帮我组一桌红中，定好就打300分钟", "personal", 5, True),
    ("帮我组一桌红中，大概能打五个半小时", "personal", 5.5, False),
    ("帮我组一桌红中，我最多打五小时", "personal", 5, False),
    ("帮我组一桌红中，凑好了叫我", "personal", 5, False),
    ("帮我组一桌红中，定好就打五个小时", "specific_table", 5, False),
])
def test_clockless_creation_requires_verified_exact_play_duration(backend, text, scope, review_hours, accept, tmp_path):
    """原话未给钟点时也核验时长，核验不通过的局可以去掉时长后正常登记。"""
    store = SQLiteAgentStore(tmp_path / "clockless-duration.sqlite3") if backend == "sqlite" else InMemoryAgentStore()
    message = _incoming(text)
    review = ReviewClient([_decision(clock_role="other", lookup_scope=scope, opening_window=SAME_DAY_WINDOW,
                                    accepted_stake_range={"min": 1, "max": 3}, agreed_duration_hours=review_hours)])
    service = ToolExecutionService(store, ToolGateway(store), InMemoryTraceRecorder(), table_availability_client=review)
    with using_clock(lambda: SENT):
        _activate(store)
        _persist(store, message)

        def create(extra, step):
            requirement = {"game_type": "red_center_mahjong", "stake": 2, "start_time_kind": "asap_when_full", **extra}
            action = AgentAction("帮顾客组桌", "needs_tool", "核对口头时长", tool_calls=[
                ToolCall("create_game", {"requirement": requirement, "known_players": [{"customer_id": "guest", "display_name": "顾客"}]}),
            ])
            return service.execute_tool_calls(action, message=message, trace_id=message.message_id, step_index=step,
                previous_step_tool_results=[], run_id="clockless-duration",
                run_version=store.conversation_version(message.conversation_id)).tool_results[0]

        original = create({"duration_hours": review_hours}, 1)
        assert original.called is accept and original.allowed is accept
        if not accept:
            assert not store.games and not store.room_reservations
            assert original.result["validation_error"]["code"] == "verified_table_availability_conflict"
            if "左右" in text or "大概" in text:
                feedback = compact_tool_result_dict(original.to_dict())["result"]
                assert feedback["reference_tool_name"] == "create_game"
                assert feedback["reference_requirement"] == {
                    "game_type": "red_center_mahjong", "stake": 2, "start_time_kind": "asap_when_full",
                }
                assert "重新提交 create_game" in feedback["instruction"]
                assert "只问开场时间" not in feedback["instruction"]
            recorded = create({}, 2)
            assert recorded.called
            if "左右" in text or "大概" in text:
                reply_facts = recorded.result["table_availability_evidence"]
                assert reply_facts["approximate_play_duration_only"] is True
                assert reply_facts["agreed_duration_hours"] is None
                assert reply_facts["source_message_id"] == message.message_id
        game, = store.games.values()
        assert game.requirement.get("duration_hours") == (review_hours if accept else None)
        assert game.remaining_seats() == 3
    assert len(review.calls) == 1
    assert json.loads(review.calls[0][0][1]["content"])["current_clock_observation"] == {"clock_count": 0, "duration_review": True}
    if backend == "sqlite":
        store._connection.close()


def _multi_decision(*roles, **patch):
    """约束独立模型按词面编号写语义判断，模型没有劳作提案的参数。"""
    return _decision(clock_role="other", opening_window=None, accepted_stake_range=None, **{
        "clock_roles": [{"clock_ref": ref, "role": role} for ref, role in enumerate(roles, start=1)], **patch,
    })


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_archived_two_clocks_block_fixed_create_and_invented_duration_before_any_write(backend, tmp_path):
    """原来话通过实际共享工具服务，保留到店和离店，拒绝把 20:10 写成约定开场。"""
    store = SQLiteAgentStore(tmp_path / "multi-clock.sqlite3") if backend == "sqlite" else InMemoryAgentStore()
    message = _incoming(MULTI_ORIGINAL, sent=MULTI_SENT)
    decision = _multi_decision("arrival_estimate", "play_until", opening_customer_ref=None)
    review, trace = ReviewClient([decision]), InMemoryTraceRecorder()
    authorization = ReviewClient([{"scope": "create", "customer_ref": 1, "shop_offer_ref": None}])
    service = ToolExecutionService(store=store, tool_gateway=ToolGateway(store), trace_recorder=trace,
                                   table_availability_client=review, creation_authorization_client=authorization)
    opening, leaving = "2026-11-26T20:10:00+08:00", "2026-11-26T22:00:00+08:00"
    with using_clock(lambda: MULTI_SENT):
        _activate(store, started=MULTI_SENT)
        _persist(store, message)

        def submit(tool, step):
            action = AgentAction(goal="帮本人找一桌", objective_status="needs_tool", reasoning_summary="核对条件",
                                 tool_calls=[tool])
            return service.execute_tool_calls(action, message=message, trace_id=message.message_id,
                previous_step_tool_results=[], step_index=step, run_id="multi-clock-run",
                run_version=store.conversation_version(message.conversation_id)).tool_results[0]

        # 补全合法档位表示，使新建提案能走到本例专门核验的时间守卫。
        wrong = submit(ToolCall("create_game", {"requirement": {"stake": "0.5", "start_time_kind": "scheduled", "planned_start_at": opening, "duration_hours": 1.83}, "known_players": [{"customer_id": "guest", "display_name": "顾客"}]}), 1)
        assert not wrong.called and not wrong.allowed and "还没选定" in wrong.error
        proof = wrong.result["table_availability_evidence"]
        assert proof["arrival_lookup_floor_at"] == opening and proof["play_until_at"] == leaving
        assert proof["opening_window"] is None and proof["has_fixed_opening_authority"] is False
        query = {"start_time_range": {"start_at": opening, "end_at": "2026-11-26T21:59:00+08:00"}}
        rejected_read = submit(ToolCall("search_current_games", {"requirement": query | {"duration_hours": 1.83}}), 2)
        assert not rejected_read.called and "固定时长" in rejected_read.error
        allowed_read = submit(ToolCall("search_current_games", {"requirement": query}), 3)
        assert allowed_read.called and allowed_read.allowed and not allowed_read.result["matches"]

    assert not store.games and not store.invite_drafts and not store.room_reservations
    assert not authorization.calls and len(review.calls) == 1
    assert [event.content["call"]["name"] for event in trace.get_trace("current") if event.step == "tool_called"] == [
        "search_current_games",
    ]
    if backend == "sqlite":
        store._connection.close()


def test_rolling_0102_single_numbered_arrival_estimate_keeps_later_tables_visible(tmp_path):
    """单钟点按编号核实到店，不把估计锁成开局；真实库仍可提供晚桌与待确认近邻。"""
    at = datetime.fromisoformat("2026-11-26T19:05:00+08:00")
    arrival = "2026-11-26T19:30:00+08:00"
    window = {"start_at": arrival, "end_at": "2026-11-26T23:59:59.999999+08:00"}
    message = _incoming("老板，刚才说的组一桌红中一块底，到七点半还行吗，我这边能到", sent=at)
    store = SQLiteAgentStore(tmp_path / "rolling-0102-read.sqlite3")
    trace = InMemoryTraceRecorder()
    decision = _decision(clock_role="other", opening_window=None, opening_dayparts=None, accepted_stake_range=None,
                         agreed_duration_hours=None, max_duration_hours=None, opening_customer_ref=None,
                         clock_roles=[{"clock_ref": 1, "role": "arrival_estimate"}])
    review = ReviewClient([decision])
    service = ToolExecutionService(store, ToolGateway(store), trace, table_availability_client=review)
    terms = {"game_type": "red_center_mahjong", "stake": 1}

    def submit(tool, step):
        action = AgentAction("按本人可到的时间查红中", "needs_tool", "核对开场角色", tool_calls=[tool])
        result, = service.execute_tool_calls(action, message=message, trace_id=message.message_id,
            previous_step_tool_results=[], step_index=step, run_id="rolling-0102-read",
            run_version=store.conversation_version(message.conversation_id)).tool_results
        return result

    with using_clock(lambda: at):
        _activate(store, started=at)
        _persist(store, message)
        games = []
        for host, start in (("nearby", "2026-11-26T19:25:00+08:00"), ("later", "2026-11-26T20:00:00+08:00")):
            game, _ = store.create_game(conversation_id=host, requirement=terms | {"start_time_kind": "scheduled", "planned_start_at": start}, trace_id="seed", known_players=[{"customer_id": host, "display_name": "牌友"}], registered_by_customer_id=host)
            games.append(game)
        early, later = games
        point = terms | {"planned_start_at": arrival, "start_time": "19:30", "start_time_kind": "scheduled"}
        rejected = submit(ToolCall("search_current_games", {"lookup_scope": "personal", "requirement": point}), 1)
        assert not rejected.called and "不要另填固定开场" in rejected.error and arrival in rejected.error
        evidence = rejected.result["table_availability_evidence"]
        assert evidence["clock_role"] == "arrival_estimate" and evidence["arrival_lookup_floor_at"] == arrival
        assert evidence["opening_window"] is None and evidence["has_fixed_opening_authority"] is False

        corrected = submit(ToolCall("search_current_games", {"lookup_scope": "personal",
            "requirement": terms | {"start_time_range": window}}), 2)
        assert corrected.called and corrected.allowed and not corrected.error
        assert [row["game"]["game_id"] for row in corrected.result["matches"]] == [later.game_id]
        nearby, = corrected.result["nearby_options"]
        assert nearby["game"]["game_id"] == early.game_id and nearby["requires_timing_confirmation"] is True

        rejected_create = submit(ToolCall("create_game", {"requirement": point, "known_players": [{"customer_id": "guest", "display_name": "顾客"}]}), 3)
        assert not rejected_create.called and "还没选定" in rejected_create.error

    assert len(review.calls) == 1 and set(store.games) == {early.game_id, later.game_id}
    assert not store.room_reservations and not store.invite_drafts
    assert [event.content["call"]["name"] for event in trace.get_trace("current") if event.step == "tool_called"] == [
        "search_current_games",
    ]
    store._connection.close()


@pytest.mark.parametrize("clock_ref", [True, 2])
def test_single_arrival_role_does_not_accept_a_nonmatching_observation_reference(clock_ref):
    """中性的单钟点标记不能被未绑定的编号提升为本人具体到店过滤。"""
    stamp = SENT.replace(hour=19, minute=5)
    message = _incoming("我七点半左右到，有桌吗？", sent=stamp)
    store = InMemoryAgentStore()
    _activate(store, started=stamp)
    _persist(store, message)
    checked = _check(store, ReviewClient([_decision(clock_role="other", opening_window=None,
        clock_roles=[{"clock_ref": clock_ref, "role": "arrival_estimate"}])]), message)
    assert checked["clock_role"] == "other" and "arrival_lookup_floor_at" not in checked


def test_rolling_0038_numbered_opening_keeps_evening_search_after_eight(tmp_path):
    """同一来话的一点底是档位，编号核实的八点以后约束跨午夜的真实查桌。"""
    at = datetime.fromisoformat("2026-11-25T19:00:00+08:00")
    message = _incoming("老板 有杭州麻将的桌吗 一点底 八点以后有的话我可以打", sent=at)
    store = SQLiteAgentStore(tmp_path / "numbered-opening.sqlite3")
    stakes = {"min": 1, "max": 1}
    decision = _decision(clock_role="other", opening_window=None, accepted_stake_range=stakes,
        clock_roles=[{"clock_ref": 1, "role": "opening"}],
        opening_dayparts={"date": "2026-11-25", "parts": ["evening"], "source_ref": 1})
    review = ReviewClient([decision])
    creation = ReviewClient([])
    service = ToolExecutionService(store, ToolGateway(store), InMemoryTraceRecorder(),
                                   table_availability_client=review, creation_authorization_client=creation)
    terms = {"game_type": "hangzhou_mahjong", "stake": 1}
    window = {"start_at": "2026-11-25T20:00:00+08:00", "end_at": "2026-11-26T06:00:00+08:00"}
    with using_clock(lambda: at):
        _activate(store, started=at)
        _persist(store, message)
        for start in ("19:45", "20:15"):
            store.create_game(conversation_id=start, requirement=terms | {"start_time_kind": "scheduled", "planned_start_at": f"2026-11-25T{start}:00+08:00"}, trace_id=start, known_players=[{"customer_id": start, "display_name": "牌友"}], registered_by_customer_id=start)
        too_early = {**window, "start_at": at.isoformat()}
        rejected = _execute_scope_search(service, message, terms | {"start_time_range": too_early}, step=1)
        assert not rejected.called and window["start_at"] in rejected.error
        evidence = rejected.result["table_availability_evidence"]
        assert evidence["clock_role"] == "opening" and evidence["opening_window"] == window
        assert evidence["has_fixed_opening_authority"] is False
        found = _execute_scope_search(service, message, terms | {"start_time_range": window}, step=2)
        assert found.called and found.allowed and found.result["requirement"]["start_time_range"] == window
        assert [row["game"]["planned_start_at"] for row in found.result["matches"]] == ["2026-11-25T20:15:00+08:00"]
        assert not found.result.get("nearby_options")
        fixed = ToolCall("create_game", {"requirement": terms | {"planned_start_at": window["start_at"], "start_time_kind": "scheduled"}, "known_players": [{"customer_id": "guest", "display_name": "顾客"}]})
        action = AgentAction("核实开场", "needs_tool", "检查无固定权限", tool_calls=[fixed])
        created, = service.execute_tool_calls(action, message=message, trace_id=message.message_id,
            previous_step_tool_results=[], step_index=3, run_id="numbered-opening",
            run_version=store.conversation_version(message.conversation_id)).tool_results
        assert not created.called and "还没选定" in created.error
    assert len(review.calls) == 1 and len(store.games) == 2 and not creation.calls and not store.room_reservations
    store._connection.close()


@pytest.mark.parametrize(("text", "role", "ref", "expected_role", "expected_end"), [
    ("晚上十点之前有杭麻吗", "other", 1, "opening", "2026-11-26T22:00:00+08:00"),
    ("晚上十点之前有杭麻吗", "other", 2, "other", "2026-11-27T06:00:00+08:00"),
    ("晚上十点之前有杭麻吗", "other", True, "other", "2026-11-27T06:00:00+08:00"),
    ("晚上十点之前有杭麻吗", "wait_until", 1, "wait_until", "2026-11-27T06:00:00+08:00"),
    ("晚上十点前后有杭麻吗", "other", 1, "other", "2026-11-27T06:00:00+08:00"),
    ("晚上十点有杭麻吗", "other", 1, "other", "2026-11-27T06:00:00+08:00"),
])
def test_numbered_opening_requires_a_valid_reference_and_single_sided_qualifier(
    text, role, ref, expected_role, expected_end,
):
    """编号不替换已有非中性角色，也不能把近似或裸钟点当作单侧范围边界。"""
    at = SENT.replace(hour=19)
    message = _incoming(text, sent=at)
    store = InMemoryAgentStore()
    _activate(store, started=at)
    _persist(store, message)
    review = ReviewClient([_decision(clock_role=role, opening_window=None,
        clock_roles=[{"clock_ref": ref, "role": "opening"}],
        opening_dayparts={"date": "2026-11-26", "parts": ["evening"], "source_ref": 1})])
    checked = _check(store, review, message)
    assert checked["clock_role"] == expected_role and checked["opening_window"]["end_at"] == expected_end
    assert checked["has_fixed_opening_authority"] is False


def test_numbered_opening_does_not_invent_a_window_without_independent_scope():
    """只有单侧词和编号时不替顾客补出宽度或选定开场。"""
    at = SENT.replace(hour=19)
    message = _incoming("晚点有杭麻吗，八点以后", sent=at)
    store = InMemoryAgentStore()
    _activate(store, started=at)
    _persist(store, message)
    decision = _decision(clock_role="other", opening_window=None, opening_dayparts=None,
        clock_roles=[{"clock_ref": 1, "role": "opening"}])
    checked = _check(store, ReviewClient([decision]), message)
    assert checked["clock_role"] == "other" and checked["opening_window"] is None
    assert checked["has_fixed_opening_authority"] is False


def test_explicit_opening_and_departure_can_still_define_a_fixed_game():
    """明确选定的开场与离店边界可以组成合法安排，绝不把离店端写成开场。"""
    at = SENT.replace(hour=17)
    store = InMemoryAgentStore()
    _activate(store, started=at)
    message = _incoming("帮我组一桌，19:00开，21:00我得离开。", sent=at)
    _persist(store, message)
    start = "2026-11-26T19:00:00+08:00"
    end = "2026-11-26T21:00:00+08:00"
    decision = _multi_decision("opening", "departure_deadline") | {
        "opening_window": {"start_at": start, "end_at": start},
        "opening_customer_ref": 1, "has_fixed_opening_authority": True,
    }
    checked = _check(store, ReviewClient([decision]), message)
    assert checked["play_until_at"] == checked["must_end_by"] == end and "arrival_lookup_floor_at" not in checked
    requirement = {"planned_start_at": start, "start_time_kind": "scheduled"}
    with using_clock(lambda: at):
        assert "max_duration_hours=2.0" in validate_table_availability(
            ToolCall("create_game", {"requirement": requirement}), checked,
        )
        assert "max_duration_hours=2.0" in validate_table_availability(
            ToolCall("create_game", {"requirement": requirement | {"duration_hours": 2}}), checked,
        )
        assert validate_table_availability(
            ToolCall("create_game", {"requirement": requirement | {"max_duration_hours": 2}}), checked,
        ) is None
        assert "must_end_by" in validate_table_availability(ToolCall("search_current_games", {"requirement": requirement}), checked)
        assert validate_table_availability(ToolCall("search_current_games", {
            "requirement": requirement | {"must_end_by": end},
        }), checked) is None
        assert "时段" in validate_table_availability(ToolCall("create_game", {
            "requirement": requirement | {"planned_start_at": end},
        }), checked)
        confirmed_duration = checked | {"agreed_duration_hours": 1}
        assert validate_table_availability(
            ToolCall("create_game", {"requirement": requirement | {"duration_hours": 1}}), confirmed_duration,
        ) is None
        assert "已约定的 duration_hours=1" in validate_table_availability(
            ToolCall("create_game", {"requirement": requirement | {"max_duration_hours": 2}}), confirmed_duration,
        )


@pytest.mark.parametrize("hard_end", [True, False])
def test_v4_0038_asap_recruitment_expiry_does_not_bind_the_end_of_play(tmp_path, hard_end):
    """保留本人截止的只读查询。人齐开没有对应散场机制时不能写已托付的新局。"""
    at = datetime.fromisoformat("2026-11-26T09:37:00+08:00")
    cutoff = "2026-11-26T16:00:00+08:00"
    store = SQLiteAgentStore(tmp_path / "rolling-0038.sqlite3")
    prior = _incoming("老板 上午有杭州麻将一点底的桌吗 现在就能到 还有位吗", sent=at - timedelta(minutes=2),
                      message_id="first-lookup")
    text = "老板 那就帮我组一桌杭州麻将一点底 我现在能到"
    message = _incoming(text + (" 下午四点前都有空" if hard_end else " 人齐开"), sent=at)
    reviewer = ReviewClient([_decision(3, clock_role="departure_deadline", opening_window=None,
        accepted_stake_range={"min": 1, "max": 1}, supporting_customer_refs=[1, 3])])
    creation = ReviewClient([{"scope": "create", "customer_ref": 3, "shop_offer_ref": None}])
    trace = InMemoryTraceRecorder()
    service = ToolExecutionService(store, ToolGateway(store), trace, table_availability_client=reviewer,
                                   creation_authorization_client=creation)
    terms = {"game_type": "hangzhou_mahjong", "stake": 1}

    def run_tool(name, arguments, step):
        action = AgentAction(goal="按本人委托处理杭麻组局", objective_status="needs_tool", reasoning_summary="核实时间",
                             tool_calls=[ToolCall(name, arguments)])
        return service.execute_tool_calls(action, message=message, trace_id=message.message_id,
            previous_step_tool_results=[], step_index=step, run_id="rolling-0038",
            run_version=store.conversation_version("dm")).tool_results[0]

    def create(step, requirement):
        return run_tool("create_game", {"requirement": terms | requirement, "known_players": [{"customer_id": "guest", "display_name": "顾客"}]}, step)

    with using_clock(lambda: prior.sent_at):
        _activate(store, started=prior.sent_at)
        _persist(store, prior)
        store.append_assistant_turn("dm", "上午现在没有能搭的杭麻一块底桌诶，要不我帮你组一桌？", "offer",
                                   metadata={"delivery_status": "delivered"})
    with using_clock(lambda: at):
        _persist(store, message)
        original = create(1, {"start_time_kind": "asap_when_full"})
        if not hard_end:
            assert original.called and original.allowed
            game, = store.games.values()
            assert game.expires_at.isoformat() == "2026-11-26T13:37:00+08:00" and game.planned_end_at is None
            assert not reviewer.calls and len(creation.calls) == 1
        else:
            assert not original.called and not original.allowed
            assert "人齐开无法落实" in original.error and cutoff in original.error
            assert original.result["table_availability_evidence"]["must_end_by"] == cutoff
            capped = create(2, {"start_time_kind": "asap_when_full", "max_duration_hours": 2})
            assert not capped.called and not capped.allowed and "人齐开无法落实" in capped.error
            guessed = create(3, {"start_time_kind": "scheduled", "planned_start_at": "2026-11-26T12:00:00+08:00"})
            assert not guessed.called and not guessed.allowed and "还没选定" in guessed.error
            assert not store.games and not store.invite_drafts and not creation.calls
            assert not any(event.step == "tool_called" for event in trace.get_trace(message.message_id))

            games = {}
            for minute in (0, 15):
                host = f"existing-{minute}"
                game, _ = store.create_game(conversation_id=host, trace_id=host, requirement=terms | {"planned_start_at": f"2026-11-26T12:{minute:02d}:00+08:00", "duration_hours": 4}, known_players=[{"display_name": host, "customer_id": host}], registered_by_customer_id=host)
                games[minute] = game.game_id
            query = run_tool("search_current_games", {"lookup_scope": "personal", "requirement": terms | {"must_end_by": cutoff}}, 4)
            assert query.called and query.allowed and query.result["requirement"]["must_end_by"] == cutoff
            assert [item["game"]["game_id"] for item in query.result["matches"]] == [games[0]]
            assert set(store.games) == set(games.values()) and len(reviewer.calls) == 1
        assert not store.room_reservations
    store._connection.close()


def test_v5_0146_repeated_arrival_time_prompts_only_the_opening_decision(tmp_path):
    """同任务的到店钟点不能偷换成开场。解开该歧义后才可实际建局。"""
    at = datetime.fromisoformat("2026-11-25T19:02:00+08:00")
    start = "2026-11-25T19:30:00+08:00"
    soft_end = "2026-11-25T23:00:00+08:00"
    prior = _incoming("七点半我能到 红中2块3块都行 这桌有位置吗", sent=at - timedelta(minutes=2), message_id="prior")
    message = _incoming("那帮我组一桌吧 红中2块3块都行 七点半可以 我打到十一点左右", sent=at, message_id="ambiguous")
    agreed = _incoming("就定晚上七点半开吧，我想打到十一点左右。", sent=at + timedelta(minutes=2), message_id="confirmed")
    stakes = {"min": 2, "max": 3}
    initial = _multi_decision("arrival_estimate", "play_until") | {
        "current_ref": 3, "supporting_customer_refs": [1, 3], "accepted_stake_range": stakes,
    }
    confirmed = _multi_decision("opening", "play_until") | {
        "current_ref": 5, "supporting_customer_refs": [3, 5], "accepted_stake_range": stakes,
        "has_fixed_opening_authority": True, "opening_customer_ref": 5,
        "opening_window": {"start_at": start, "end_at": start},
    }
    review = ReviewClient([initial, confirmed])
    creation = ReviewClient([{"scope": "create", "customer_ref": 3, "shop_offer_ref": None}])
    store = SQLiteAgentStore(tmp_path / "rolling-v5-0146.sqlite3")
    trace = InMemoryTraceRecorder()
    service = ToolExecutionService(store, ToolGateway(store), trace, table_availability_client=review,
                                   creation_authorization_client=creation)
    terms = {"game_type": "red_center_mahjong", "stake_range": stakes}

    def run_tool(source, call, step):
        with using_clock(lambda: source.sent_at):
            action = AgentAction(goal="处理已收到的组局委托", objective_status="needs_tool", reasoning_summary="核实开场",
                                 tool_calls=[call])
            return service.execute_tool_calls(action, message=source, trace_id=source.message_id,
                previous_step_tool_results=[], step_index=step, run_id=source.message_id,
                run_version=store.conversation_version("dm")).tool_results[0]

    with using_clock(lambda: prior.sent_at):
        _activate(store, started=prior.sent_at)
        _persist(store, prior)
        store.append_assistant_turn("dm", "七点半这个点，红中2块3块的现成桌现在没有能搭的诶，要不我帮你组一桌？", "offer",
                                   metadata={"delivery_status": "delivered"})
    with using_clock(lambda: at):
        _persist(store, message)
        other, _ = store.create_game(conversation_id="unrelated", trace_id="unrelated", requirement={
                "game_type": "hangzhou_mahjong", "stake": 2, "planned_start_at": start,
            }, known_players=[{"display_name": "桌主", "customer_id": "host"}], registered_by_customer_id="host")

    fixed = {"start_time_kind": "scheduled", "planned_start_at": start}
    read = run_tool(message, ToolCall("search_current_games", {"lookup_scope": "personal", "requirement": terms | {
        "start_time_range": {"start_at": start, "end_at": "2026-11-25T23:59:59+08:00"},
    }}), 1)
    assert read.called and read.allowed and not read.result["matches"]
    assert read.result["customer_reply_contract"]["evidence_scope"]["unfiltered_available_pool_empty"] is False

    write = ToolCall("create_game", {"requirement": terms | fixed, "known_players": [{"customer_id": "guest", "display_name": "顾客"}]})
    refused = run_tool(message, write, 2)
    assert not refused.called and not refused.allowed and not creation.calls
    assert all(clause in refused.error for clause in (
        "本次未建局", "顾客已经明确委托组局时", f"{start} 只核实为本人可到店", "只问这个时间是否也是本桌开场",
        "仅询局时按已核实的查局结果回复",
        "waiting_user", "不要重新征询组局委托", f"{soft_end} 的柔性偏好", "不当成硬截止或固定时长",
    ))
    evidence = refused.result["table_availability_evidence"]
    assert not evidence["has_fixed_opening_authority"] and evidence["play_until_at"] == soft_end
    with using_clock(lambda: at):
        other_clock = ToolCall("create_game", {"requirement": terms | fixed | {"planned_start_at": "2026-11-25T20:00:00+08:00"}})
        feedback = validate_table_availability(other_clock, evidence)
        assert "还没选定" in feedback and "只核实为本人可到店" not in feedback
        assert "单独请顾客确认具体开场" in feedback and "实际查到的现成桌或房态" in feedback
        assert "不能报成已登记席位、已有缺口或保证开打" in feedback
    assert set(store.games) == {other.game_id}

    with using_clock(lambda: agreed.sent_at):
        store.append_assistant_turn("dm", "现在没有合适现成桌。七点半你能到，那这桌定七点半开可以吗？", "ask-opening",
                                   metadata={"delivery_status": "delivered"})
        _persist(store, agreed)
    created = run_tool(agreed, write, 1)
    assert created.called and created.allowed and created.result["game"]["planned_start_at"] == start
    assert all(key not in created.result["game"]["requirement"] for key in ("must_end_by", "duration_hours", "max_duration_hours"))
    assert len(review.calls) == 2 and len(creation.calls) == 1
    store._connection.close()


@pytest.mark.parametrize("duration_text,wire_cap,wire_agreement,hard_cap", [
    ("打两三个钟头", None, None, False),
    ("打两三个钟头", 3, 3, False),
    ("打2到3个钟头", 3, 3, False),
    ("最多打两三个钟头", 3, None, True),
    ("最多打2到3个钟头", 3, 3, True),
])
def test_v6_0038_preserves_arrival_by_and_afternoon_without_inventing_duration(
    tmp_path, duration_text, wire_cap, wire_agreement, hard_cap,
):
    """到店上界和下午范围同时保留。实际查局不能把口语时长区间变成固定值或上限。"""
    at = datetime.fromisoformat("2026-11-26T09:37:00+08:00")
    arrival = "2026-11-26T13:00:00+08:00"
    afternoon = {"start_at": "2026-11-26T12:00:00+08:00", "end_at": "2026-11-26T18:00:00+08:00"}
    prior = _incoming("老板 下午一块的杭麻还有位吗 我一点前能到", sent=at - timedelta(minutes=2), message_id="lookup")
    message = _incoming(f"老板 那就帮我组一桌吧 下午一点前能到 一块的杭麻 {duration_text}", sent=at)
    review = ReviewClient([_decision(3, clock_role="arrival_by", opening_window=None, supporting_customer_refs=[1, 3],
        accepted_stake_range={"min": 1, "max": 1}, opening_dayparts={"date": "2026-11-26", "parts": ["afternoon"], "source_ref": 3},
        max_duration_hours=wire_cap, agreed_duration_hours=wire_agreement)])
    creation = ReviewClient([])
    store = SQLiteAgentStore(tmp_path / "v6-0038-afternoon.sqlite3")
    trace = InMemoryTraceRecorder()
    service = ToolExecutionService(store, ToolGateway(store), trace, table_availability_client=review,
                                   creation_authorization_client=creation)
    terms = {"game_type": "hangzhou_mahjong", "stake": 1}
    cap = {"max_duration_hours": 3}

    def submit(call, step):
        action = AgentAction(goal="按下午可行时段承接组局", objective_status="needs_tool", reasoning_summary="核实本人条件",
                             tool_calls=[call])
        return service.execute_tool_calls(action, message=message, trace_id=message.message_id,
            previous_step_tool_results=[], step_index=step, run_id="v6-0038-afternoon",
            run_version=store.conversation_version("dm")).tool_results[0]

    def lookup(step, extra):
        return submit(ToolCall("search_current_games", {"lookup_scope": "personal", "include_nearby": False,
            "requirement": terms | {"start_time_range": afternoon} | extra}), step)

    with using_clock(lambda: prior.sent_at):
        _activate(store, started=prior.sent_at)
        _persist(store, prior)
        store.append_assistant_turn("dm", "下午一块的杭麻现在没有能搭的桌诶，要不我帮你组一桌？", "offer",
                                   metadata={"delivery_status": "delivered"})
    with using_clock(lambda: at):
        _persist(store, message)
        games = []
        for start, hours in (("12:30", 2), ("15:00", 4)):
            game, _ = store.create_game(conversation_id=start, trace_id=start, requirement=terms | {"planned_start_at": f"2026-11-26T{start}:00+08:00", "duration_hours": hours}, known_players=[{"display_name": "桌主", "customer_id": start}], registered_by_customer_id=start)
            games.append(game.game_id)

        filters = cap if hard_cap else {}
        if not hard_cap:
            unsupported = lookup(1, cap)
            assert not unsupported.called and "大致打牌时长" in unsupported.error
            exact = lookup(2, {"duration_hours": 3})
            assert not exact.called and "大致打牌时长" in exact.error
        else:
            assert "保留顾客明确的最多可打时长" in lookup(1, {}).error
        actual = lookup(3, filters)
        assert actual.called and actual.allowed and actual.result["requirement"]["start_time_range"] == afternoon
        assert {row["game"]["game_id"] for row in actual.result["matches"]} == set(games[:1] if hard_cap else games)
        wrong_point = lookup(4, filters | {"start_time_range": {"start_at": arrival, "end_at": arrival}})
        assert not wrong_point.called and "按核实的时段" in wrong_point.error

        for step, opening in enumerate(({"start_time_kind": "asap_when_full"}, {"planned_start_at": arrival}), 5):
            denied = submit(ToolCall("create_game", {"requirement": terms | filters | opening, "known_players": [{"customer_id": "guest", "display_name": "顾客"}]}), step)
            assert not denied.called and not denied.allowed
            evidence = denied.result["table_availability_evidence"]
            assert evidence["arrival_by_at"] == arrival and evidence["opening_window"] == afternoon
            assert evidence["agreed_duration_hours"] is None and not evidence["has_fixed_opening_authority"]
            assert evidence["max_duration_hours"] == (3.0 if hard_cap else None)
            assert not evidence.get("arrival_lookup_floor_at") and not evidence.get("must_end_by")
            assert ("最早开场" if step == 5 else "只核实为本人最迟可到店") in denied.error
        assert set(store.games) == set(games) and not store.room_reservations and not creation.calls and len(review.calls) == 1
    store._connection.close()


def test_rolling_0146_verified_clocks_replace_only_unsupported_earlier_read_duration(tmp_path):
    """回放两次独立核验和真实查写，修订旧查局时长并保留玩法、离店和建局授权守卫。"""
    at = datetime.fromisoformat("2026-11-25T19:05:00+08:00")
    open_at, depart_at = "2026-11-25T20:00:00+08:00", "2026-11-25T23:00:00+08:00"
    store = SQLiteAgentStore(tmp_path / "rolling-0146.sqlite3")
    _activate(store, started=at - timedelta(minutes=5))
    history = [
        ("晚上有合适的红中桌吗 我最多能打到十一点", "今晚到十一点前现在没有能搭的红中桌诶，要不我帮你组一桌？"),
        ("行 红中两块底 帮我组一桌 我最多打到十一点",
         "红中两块底这桌我给你组，不过你23点要走，人齐开没法保证那个点前能散。你看定个几点开场？比如20点或20点半，我好按这个时间凑人。"),
    ]
    for index, (customer_text, shop_text) in enumerate(history):
        prior_at = at - timedelta(minutes=4 - index * 2)
        prior = _incoming(customer_text, sent=prior_at, message_id=f"prior-{index}")
        with using_clock(lambda: prior_at):
            _persist(store, prior)
            store.append_assistant_turn("dm", shop_text, "shop", metadata={"delivery_status": "delivered"})
    message = _incoming("八点开行 两小时五十分钟到十一点 能凑到人吗", sent=at)
    decision = _multi_decision("opening", "departure_deadline") | {
        "accepted_stake_range": {"min": 2, "max": 2}, "opening_window": {"start_at": open_at, "end_at": open_at},
        "has_fixed_opening_authority": True, "opening_customer_ref": 5, "current_ref": 5,
        "supporting_customer_refs": [1, 3, 5],
    }
    review = ReviewClient([TimeoutError("first independent check unavailable"), decision])
    authorization = ReviewClient([{"scope": "create", "customer_ref": 3, "shop_offer_ref": None}])
    trace = InMemoryTraceRecorder()
    service = ToolExecutionService(store, ToolGateway(store), trace, table_availability_client=review,
                                   creation_authorization_client=authorization)
    terms = {"game_type": "red_center_mahjong", "stake": 2, "start_time_kind": "scheduled",
             "start_time": "20:00", "planned_start_at": open_at}
    results = []
    with using_clock(lambda: at):
        _persist(store, message)

        def submit(call):
            action = AgentAction(goal="按已核实的开场组一桌", objective_status="needs_tool", reasoning_summary="核对条款",
                                 tool_calls=[call])
            result, = service.execute_tool_calls(action, message=message, trace_id=message.message_id,
                previous_step_tool_results=results, step_index=len(results) + 1, run_id="rolling-0146",
                run_version=store.conversation_version(message.conversation_id)).tool_results
            results.append(result)
            return result

        def create(patch, call_id):
            return submit(ToolCall("create_game", {"requirement": terms | patch, "known_players": [{"customer_id": "guest", "display_name": "顾客"}]}, call_id=call_id))

        stale_read = submit(ToolCall("search_current_games", {"lookup_scope": "personal",
            "requirement": terms | {"duration_hours": 2.8333}}, call_id="c1"))
        assert stale_read.called and stale_read.allowed and stale_read.result["matches"] == []

        wrong_exact_duration = create({"duration_hours": 2.8333}, "bad-duration")
        assert wrong_exact_duration.result["validation_error"]["code"] == "verified_table_availability_conflict"
        assert "max_duration_hours=3.0" in wrong_exact_duration.error
        rejected_archived_proposal = create({"max_duration_hours": 3, "must_end_by": depart_at}, "bad-read-field")
        assert not rejected_archived_proposal.called
        changed_game = create({"max_duration_hours": 3, "game_type": "hangzhou_mahjong"}, "bad-game")
        assert changed_game.result["validation_error"]["code"] == "tool_requirement_consistency_rejected"
        assert "game_type" in changed_game.error and "duration_hours" not in changed_game.error
        assert not store.games and not authorization.calls

        corrected = create({"max_duration_hours": 3}, "corrected")
        assert corrected.called and corrected.allowed and not corrected.error
        game, = store.games.values()
        assert game.planned_start_at.isoformat() == open_at and game.planned_end_at.isoformat() == depart_at
        assert game.requirement["max_duration_hours"] == 3 and "duration_hours" not in game.requirement

    assert len(review.calls) == 2 and len(authorization.calls) == 1
    assert stale_read.result["requirement"]["duration_hours"] == 2.8333
    event, = [item.content for item in trace.get_trace(message.message_id) if item.step == "tool_read_duration_superseded"]
    assert event == {
        "field": "duration_hours", "previous_duration_hours": 2.8333,
        "source_tool": "search_current_games", "source_call_id": "c1", "source_evidence_index": 0,
        "opening_customer_ref": 5, "supporting_customer_refs": [1, 3, 5], "planned_start_at": open_at,
        "must_end_by": depart_at, "max_duration_hours": 3, "source_message_id": message.message_id,
        "run_version": store.conversation_version(message.conversation_id), "step_index": 5, "create_call_id": "corrected",
    }
    store._connection.close()


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_explicit_archived_control_retries_with_verified_cap_and_persists_same_start(backend, tmp_path):
    """已核实开场的建局遇到默认时长过长，回灌可执行上限后按同一开场实际落库。"""
    store = SQLiteAgentStore(tmp_path / "explicit-clock.sqlite3") if backend == "sqlite" else InMemoryAgentStore()
    message = _incoming("老板，帮我组一桌杭麻吧。1 到 3 档，这桌就晚上八点半开，我十点要走。", sent=MULTI_SENT)
    open_at, depart_at = "2026-11-26T20:30:00+08:00", "2026-11-26T22:00:00+08:00"
    stakes = {"min": 1, "max": 3}
    decision = _multi_decision("opening", "departure_deadline") | {
        "accepted_stake_range": stakes, "opening_window": {"start_at": open_at, "end_at": open_at},
        "has_fixed_opening_authority": True, "opening_customer_ref": 1,
    }
    review, trace = ReviewClient([decision]), InMemoryTraceRecorder()
    authorization = ReviewClient([{"scope": "create", "customer_ref": 1, "shop_offer_ref": None}])
    service = ToolExecutionService(store=store, tool_gateway=ToolGateway(store), trace_recorder=trace,
                                   table_availability_client=review, creation_authorization_client=authorization)
    requirement = {"game_type": "hangzhou_mahjong", "planned_start_at": open_at, "start_time_kind": "scheduled",
                   "stake_range": stakes}
    with using_clock(lambda: MULTI_SENT):
        _activate(store, started=MULTI_SENT)
        _persist(store, message)

        def submit(terms, step):
            call = ToolCall("create_game", {"requirement": terms, "known_players": [{"customer_id": "guest", "display_name": "顾客"}]})
            action = AgentAction(goal="照已核实的开场组一桌", objective_status="needs_tool", reasoning_summary="组桌",
                                 tool_calls=[call])
            return service.execute_tool_calls(action, message=message, trace_id=message.message_id,
                previous_step_tool_results=[], step_index=step, run_id="explicit-clock-run",
                run_version=store.conversation_version(message.conversation_id)).tool_results[0]

        default_overrun = submit(requirement, 1)
        assert not default_overrun.called and not store.games and not authorization.calls
        assert all(value in default_overrun.error for value in (open_at, "max_duration_hours=1.5", "重试建局", "无需再问"))
        corrected = submit(requirement | {"max_duration_hours": 1.5}, 2)
        assert corrected.called and corrected.allowed and not corrected.error
        game, = store.games.values()
        assert game.planned_start_at.isoformat() == open_at and game.planned_end_at.isoformat() == depart_at
        assert game.requirement["max_duration_hours"] == 1.5 and "duration_hours" not in game.requirement
    assert len(authorization.calls) == len(review.calls) == 1
    if backend == "sqlite":
        store._connection.close()


@pytest.mark.parametrize("patch", [
    {"clock_roles": None},
    {"clock_roles": [{"clock_ref": 1, "role": "arrival_estimate"}, {"clock_ref": 1, "role": "play_until"}]},
    {"clock_roles": [{"clock_ref": 1, "role": "arrival_estimate"}, {"clock_ref": 3, "role": "play_until"}]},
    {"has_fixed_opening_authority": True, "opening_customer_ref": 1,
     "opening_window": {"start_at": "2026-11-26T20:10:00+08:00", "end_at": "2026-11-26T20:10:00+08:00"}},
])
def test_multi_clock_authority_cannot_omit_duplicate_or_relabel_the_opening_source(patch):
    """每个词面候选需独立回传，固定开场不能引用只有到店和离店角色的当前材料。"""
    store = InMemoryAgentStore()
    _activate(store, started=MULTI_SENT)
    message = _incoming(MULTI_ORIGINAL, sent=MULTI_SENT)
    _persist(store, message)
    decision = _multi_decision("arrival_estimate", "play_until") | patch
    assert _check(store, ReviewClient([decision]), message) is None


@pytest.mark.parametrize("complete", [True, False])
def test_fixed_opening_rechecks_an_unsupported_customer_citation_before_allowing_a_read(monkeypatch, complete):
    """真响应的坏引用用原证据及剩余预算复判一次，来源不全则仍然无授权。"""
    from mahjong_agent_runtime.domains import table_availability_authorization as module

    store = InMemoryAgentStore()
    _activate(store, started=MULTI_SENT - timedelta(minutes=5))
    store.append_user_turn(_incoming("我七点半有空", sent=MULTI_SENT - timedelta(minutes=4), message_id="prior"), "prior")
    message = _incoming("八点开行 两小时五十分钟到十一点 能凑到人吗", sent=MULTI_SENT)
    _persist(store, message)
    point = "2026-11-26T20:00:00+08:00"
    corrected = _multi_decision("opening", "departure_deadline", current_ref=2, supporting_customer_refs=[1, 2],
        opening_customer_ref=2, has_fixed_opening_authority=True) | {"opening_window": {"start_at": point, "end_at": point}}
    old = corrected | {"opening_customer_ref": 1, "max_duration_hours": 2.83}
    review = ReviewClient([old, corrected])
    trace = InMemoryTraceRecorder()
    times = iter((10.0, 13.0))
    monkeypatch.setattr(module, "monotonic", lambda: next(times))
    monkeypatch.setattr(module, "model_response_source", lambda *args, **kwargs: {"http_response_complete": complete})
    result = _check(store, review, message, trace)

    events = trace.get_trace(message.message_id)
    assert events[1].step == "table_availability_authorization_invalid"
    assert "not supported by its clock references" in events[1].content["error"]
    assert len(review.calls) == (2 if complete else 1)
    if complete:
        assert result["opening_customer_ref"] == 2 and result["must_end_by"] == "2026-11-26T23:00:00+08:00"
        assert result.get("max_duration_hours") is None
        assert review.calls[1][0][:2] == review.calls[0][0]
        assert review.calls[1][1]["timeout_seconds"] == 9.0
        assert events[-1].content["attempt"] == 2
        assert _check(store, review, message, trace, step=2) == result
    else:
        assert result is None and len(events) == 2


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_same_goal_history_and_durable_source_version_cache(backend, tmp_path):
    """原 morning 来话的本人时段仍可引用，过期任务、未交付回复和其他顾客不会串入。"""
    path = tmp_path / "table-availability.sqlite3"
    store = SQLiteAgentStore(path) if backend == "sqlite" else InMemoryAgentStore()
    _activate(store, started=SENT - timedelta(hours=8))
    store.append_user_turn(_incoming("我想打旧任务今晚九点的", sent=SENT - timedelta(hours=8), message_id="old"), "old")
    _activate(store, started=SENT - timedelta(minutes=2), reset=True)
    store.append_user_turn(_incoming("老板今天有合适的桌吗 红中2块3块的 我时长能调 上午下午都行",
                                     sent=SENT - timedelta(minutes=2), message_id="prior"), "prior")
    store.append_user_turn(_incoming("另一客户晚上开", sent=SENT - timedelta(minutes=2),
                                     message_id="other", sender_id="other"), "other")
    with using_clock(lambda: SENT - timedelta(minutes=1)):
        store.append_assistant_turn("dm", "要不要我帮你问问有没有人", "shop", metadata={"delivery_status": "delivered"})
        store.append_assistant_turn("dm", "还没发出的假提议", "unsent", metadata={"delivery_status": "pending"})
    message = _incoming()
    _persist(store, message)
    decision = _decision(3, supporting_customer_refs=[1, 3])
    client = ReviewClient([decision])
    trace = InMemoryTraceRecorder()
    checked = _check(store, client, message, trace)
    expected = decision | {"arrival_by_at": ARRIVAL_BY}
    assert checked == expected and checked["has_fixed_opening_authority"] is False
    checked["accepted_stake_range"]["min"] = 100
    if backend == "sqlite":
        store._connection.close()
        store = SQLiteAgentStore(path)
    assert _check(store, client, message, trace, step=2) == expected
    assert len(client.calls) == 1
    prompt, options = client.calls[0]
    payload = json.loads(prompt[1]["content"])
    assert set(payload) == {"conversation", "customer_message_local_at", "current_clock_observation"}
    assert [row["speaker"] for row in payload["conversation"]] == ["customer", "shop", "customer"]
    assert "上午下午都行" in payload["conversation"][0]["text"]
    assert payload["conversation"][2]["text"] == ORIGINAL
    assert payload["current_clock_observation"]["local_candidate_at"].endswith("09:30:00+08:00")
    assert options["trace_id"] == "current:table-availability:1" and options["timeout_seconds"] == 12.0
    assert [event.step for event in trace.get_trace("current")] == [
        "table_availability_authorization_prompt", "table_availability_authorization_result",
        "table_availability_authorization_reused",
    ]
    assert not store.games
    if backend == "sqlite":
        store._connection.close()


@pytest.mark.parametrize("text,role,start_time", [
    (ORIGINAL, "arrival_by", "09:07"),
    ("我上午九点半以后才到，能帮我凑一桌不", "arrival_not_before", "09:30"),
    ("我上午九点半左右能到，能帮我凑一桌不", "arrival_estimate", "09:30"),
    ("我今天18点半以后才到", "arrival_not_before", None),
    ("我打到晚上九点半左右就得走", "play_until", "09:07"),
])
def test_verified_opening_dayparts_fill_missing_exact_window(text, role, start_time):
    """上午和下午开都行时能查完整开场范围，到店上界和打到几点不切掉原时间。"""
    store = InMemoryAgentStore()
    prior_at = SENT - timedelta(minutes=2)
    _activate(store, started=prior_at)
    _persist(store, _incoming("老板今天有合适的桌吗 红中2块3块的 我时长能调 上午下午都行",
                              sent=prior_at, message_id="prior"))
    message = _incoming(text)
    _persist(store, message)
    dayparts = {"date": "2026-11-26", "parts": ["morning", "afternoon"], "source_ref": 1}
    decision = _decision(2, clock_role=role, opening_window=None, opening_dayparts=dayparts,
                         supporting_customer_refs=[1, 2])
    trace = InMemoryTraceRecorder()
    checked = _check(store, ReviewClient([decision]), message, trace)
    expected = ({**SAME_DAY_WINDOW, "start_at": f"2026-11-26T{start_time}:00+08:00"} if start_time else None)
    expected_floor = {"arrival_not_before": "18:30" if start_time is None else "09:30",
                      "arrival_estimate": "09:30"}.get(role)
    known_times = {"arrival_lookup_floor_at": f"2026-11-26T{expected_floor}:00+08:00"} if expected_floor else {}
    if role == "arrival_by":
        known_times["arrival_by_at"] = ARRIVAL_BY
    if role == "play_until":
        known_times["play_until_at"] = "2026-11-26T21:30:00+08:00"
    assert checked == {**decision, "opening_window": expected, **known_times}
    assert trace.get_trace("current")[-1].content["decision"]["opening_window"] == expected


@pytest.mark.parametrize("scope,parts,exact,end_hour,expected_hour", [
    ("personal", ["afternoon", "morning"], "12:15", "16:00", "16:00"),
    ("personal", ["afternoon", "morning"], "12:15", "21:30", "18:00"),
    ("personal", ["morning", "evening"], "20:00", "21:30", "21:30"),
    ("personal", ["morning", "evening"], "09:00", "21:30", None),
    ("personal", ["morning", "evening"], None, None, None),
    ("specific_table", ["morning", "afternoon"], None, None, None),
    ("other", ["morning", "afternoon"], None, None, None),
])
def test_exact_opening_window_preserved_only_inside_applicable_dayparts(scope, parts, exact, end_hour, expected_hour):
    """已有精确开场条件优先，分开的时段、具体桌和其他目标不自动补成完整窗口。"""
    store = InMemoryAgentStore()
    prior_at = SENT - timedelta(minutes=2)
    _activate(store, started=prior_at)
    prior_text = "上午晚上开都行" if "evening" in parts else "上午下午开都行"
    _persist(store, _incoming(prior_text, sent=prior_at, message_id="prior"))
    message = _incoming("晚上九点半前能打完就行")
    _persist(store, message)
    opening_window = {"start_at": f"2026-11-26T{exact}:00+08:00",
                      "end_at": f"2026-11-26T{end_hour}:00+08:00"} if exact else None
    dayparts = {"date": "2026-11-26", "parts": parts, "source_ref": 1}
    decision = _decision(2, lookup_scope=scope, clock_role="play_until", opening_window=opening_window,
                         opening_dayparts=dayparts, supporting_customer_refs=[1, 2])
    checked = _check(store, ReviewClient([decision]), message)
    expected = {**opening_window, "end_at": f"2026-11-26T{expected_hour}:00+08:00"} if expected_hour else None
    assert checked == {**decision, "opening_window": expected,
                       "opening_dayparts": dayparts if scope == "personal" else None,
                       **({"play_until_at": "2026-11-26T21:30:00+08:00"} if scope == "personal" else {}),
                       **({"personal_clocks_not_opening": ["2026-11-26T21:30:00+08:00"]} if scope == "specific_table" else {})}


@pytest.mark.parametrize("patch", [
    {"date": "2026-11-27"},
    {"date": "20261126"},
    {"source_ref": 2},
    {"source_ref": 3},
    {"parts": ["morning", "morning"]},
    {"parts": ["daylight"]},
])
def test_opening_dayparts_require_verified_citation_and_local_date(patch):
    """时段的专门引用必须是本判断所引用的本人来话，禁止引用店家、跨日猜测或随意扩展枚举。"""
    store = InMemoryAgentStore()
    prior_at = SENT - timedelta(minutes=2)
    _activate(store, started=prior_at)
    _persist(store, _incoming("今天上午下午有合适的桌吗", sent=prior_at, message_id="prior"))
    with using_clock(lambda: SENT - timedelta(minutes=1)):
        store.append_assistant_turn("dm", "下午也有", "shop", metadata={"delivery_status": "delivered"})
    message = _incoming()
    _persist(store, message)
    dayparts = {"date": "2026-11-26", "parts": ["morning", "afternoon"], "source_ref": 1, **patch}
    invalid = _decision(3, opening_window=None, opening_dayparts=dayparts, supporting_customer_refs=[1])
    without_dayparts = _decision(3, opening_window=None, opening_dayparts=None, supporting_customer_refs=[1, 3])
    client = ReviewClient([invalid, without_dayparts])
    assert _check(store, client, message) is None
    assert _check(store, client, message) == {**without_dayparts, "arrival_by_at": "2026-11-26T09:30:00+08:00"}


def test_explicit_future_opening_daypart_uses_actual_date_and_overnight_boundary():
    """有本人明确指定的开场日期才采用未来时段，延续到该日所属晚间的次日清晨。"""
    store = InMemoryAgentStore()
    prior_at = SENT - timedelta(minutes=2)
    _activate(store, started=prior_at)
    _persist(store, _incoming("下周三下午或者晚上开都行", sent=prior_at, message_id="prior"))
    message = _incoming("晚上九点半前我能到")
    _persist(store, message)
    dayparts = {"date": "2026-12-02", "parts": ["afternoon", "evening"], "source_ref": 1}
    decision = _decision(2, opening_window=None, opening_dayparts=dayparts, supporting_customer_refs=[1, 2])
    expected = {"start_at": "2026-12-02T12:00:00+08:00", "end_at": "2026-12-03T06:00:00+08:00"}
    assert _check(store, ReviewClient([decision]), message) == {**decision, "opening_window": expected}


def test_source_bound_evening_arrival_estimate_and_maximum_are_distinct_from_opening():
    """本人凑桌续句核实到店估计和最长时长，但不产生已选定的新局开场。"""
    at = SENT.replace(hour=11)
    store = InMemoryAgentStore()
    prior_at = at - timedelta(minutes=2)
    _activate(store, started=prior_at)
    _persist(store, _incoming("老板好 现在还有位吗 杭州麻将1到3块底 我七点一刻左右能到",
                              sent=prior_at, message_id="prior"))
    message = _incoming("老板好 帮我凑一桌吧 杭州麻将1到3块底 我七点一刻左右能到 最多打三小时", sent=at)
    _persist(store, message)
    decision = _decision(2, clock_role="arrival_estimate", opening_window=None, opening_dayparts=None,
                         accepted_stake_range={"min": 1, "max": 3}, max_duration_hours=3,
                         supporting_customer_refs=[1, 2])
    assert _check(store, ReviewClient([decision]), message) == {
        **decision, "arrival_lookup_floor_at": "2026-11-26T19:15:00+08:00",
    }


def _execute_scope_search(service, message, requirement, *, step, nearby=False):
    """把同一原来话及修正参数送进真实查局工具入口。"""
    action = AgentAction(goal="查现成桌", objective_status="needs_tool", reasoning_summary="按来话查现成桌",
        tool_calls=[ToolCall("search_current_games", {"lookup_scope": "personal", "include_nearby": nearby,
                                                     "requirement": requirement})])
    return service.execute_tool_calls(action, message=message, trace_id=message.message_id, step_index=step,
        previous_step_tool_results=[], run_id="duration-and-arrival-run",
        run_version=service.store.conversation_version(message.conversation_id)).tool_results[0]


@pytest.mark.parametrize(("duration_phrase", "hard_cap"), [
    ("打四个小时左右", False),
    ("大概能打四个小时", False),
    ("最多打四个小时左右", False),
    ("最多打四个小时", True),
    ("想打四个小时左右，实际不超过4h", True),
])
def test_rolling_personal_duration_preference_cannot_become_an_invented_booking_cap(duration_phrase, hard_cap, tmp_path):
    """保留原询问的烟况、价位与到店下界，只有明确上限才能排除稍长的桌。"""
    at = datetime.fromisoformat("2026-11-25T19:00:00+08:00")
    text = f"你好，请问现在还有局能搭一桌吗？我想打无烟的，2 到 3 块底，{duration_phrase}；能打的时间是 19 点 09 分以后。"
    message = _incoming(text, sent=at)
    store = SQLiteAgentStore(tmp_path / "duration-authority.sqlite3")
    stakes = {"min": 2, "max": 3}
    review = ReviewClient([_decision(clock_role="arrival_not_before", opening_window=None, accepted_stake_range=stakes,
                                    max_duration_hours=4, agreed_duration_hours=None)])
    service = ToolExecutionService(store, ToolGateway(store), InMemoryTraceRecorder(), table_availability_client=review)
    games = {}
    with using_clock(lambda: at):
        _activate(store, started=at)
        _persist(store, message)
        for hours in (4, 4.25):
            host = f"host-{hours}"
            game, _ = store.create_game(conversation_id=host, trace_id=host, requirement={"stake": 2, "smoke_preference": "no_smoking",
                    "planned_start_at": "2026-11-25T19:30:00+08:00", "duration_hours": hours}, known_players=[{"display_name": "桌主", "customer_id": host}], registered_by_customer_id=host)
            games[hours] = game.game_id
        requirement = {"stake_range": stakes, "smoke_preference": "no_smoking", "start_time_range": {
            "start_at": "2026-11-25T19:09:00+08:00", "end_at": "2026-11-25T23:59:59+08:00",
        }}
        uncapped = _execute_scope_search(service, message, requirement, step=1)
        capped = _execute_scope_search(service, message, {**requirement, "max_duration_hours": 4}, step=2)
    if hard_cap:
        assert not uncapped.called and "明确的最多可打时长" in uncapped.error
        actual = capped
        assert {row["game"]["game_id"] for row in actual.result["matches"]} == {games[4]}
    else:
        assert not capped.called and "只是偏好" in capped.error
        assert capped.result["table_availability_evidence"]["max_duration_hours"] is None
        actual = uncapped
        assert {row["game"]["game_id"] for row in actual.result["matches"]} == set(games.values())
    assert actual.allowed and actual.called and actual.error is None
    assert len(review.calls) == 1 and len(store.games) == 2 and not store.room_reservations
    store._connection.close()


def test_rolling_latest_arrival_does_not_exclude_the_live_earlier_table(tmp_path):
    """同一本人先问一底杭麻，再说八点前到时，留在已选价位且不虚构八点后开场。"""
    at = datetime.fromisoformat("2026-11-25T19:00:00+08:00")
    message = _incoming("老板 我八点前到 一底杭州麻将有位吗 有烟没烟都行", sent=at)
    store = SQLiteAgentStore(tmp_path / "arrival-by-authority.sqlite3")
    review = ReviewClient([_decision(3, clock_role="arrival_by", opening_window=None, opening_dayparts=None,
                                    accepted_stake_range={"min": 1, "max": 1}, supporting_customer_refs=[1, 3])])
    service = ToolExecutionService(store, ToolGateway(store), InMemoryTraceRecorder(), table_availability_client=review)
    before = at - timedelta(minutes=2)
    _activate(store, started=before)
    _persist(store, _incoming("老板 杭州麻将还有位吗 一底的", sent=before, message_id="prior"))
    with using_clock(lambda: before + timedelta(minutes=1)):
        store.append_assistant_turn("dm", "一元底的杭州麻将现在没有现成能搭的诶，要不我帮你组一桌？", "shop",
                                    metadata={"delivery_status": "delivered"})
    with using_clock(lambda: at):
        _persist(store, message)
        games = {}
        for starts in ("19:45", "20:15"):
            game, _ = store.create_game(conversation_id=starts, trace_id=starts, requirement={"game_type": "hangzhou_mahjong", "stake": 1,
                    "planned_start_at": f"2026-11-25T{starts}:00+08:00"}, known_players=[{"display_name": "桌主", "customer_id": starts}], registered_by_customer_id=starts)
            games[starts] = game.game_id
        requirement = {"game_type": "hangzhou_mahjong", "stake": 1, "smoke_preference": "any",
                       "requesting_party": {"seat_count": 1}}
        miss = _execute_scope_search(service, message, {**requirement, "start_time_range": {
            "start_at": "2026-11-25T20:00:00+08:00", "end_at": "2026-11-26T06:00:00+08:00",
        }}, step=1, nearby=True)
        assert not miss.called and not miss.allowed and "移除本次未核实的开场过滤" in miss.error
        assert miss.result["table_availability_evidence"]["arrival_by_at"] == "2026-11-25T20:00:00+08:00"
        stored = _execute_scope_search(service, message, requirement, step=2)
    assert stored.called and stored.allowed and not stored.error
    assert {row["game"]["game_id"] for row in stored.result["matches"]} == set(games.values())
    assert len(review.calls) == 1 and len(store.games) == 2 and not store.room_reservations
    store._connection.close()


def test_evening_arrival_without_clock_recovers_v8_hard_departure_and_actual_lookup(tmp_path):
    """复现同日两次本人来话及原始独立判断，保留五小时和硬离店两个不同条件。"""
    at = datetime.fromisoformat("2026-11-26T09:07:00+08:00")
    prior_at = at - timedelta(minutes=2)
    deadline = "2026-11-26T21:30:00+08:00"
    message = _incoming("那帮我组一桌吧 红中2块3块的底 我傍晚过来 最多打到九点半", sent=at)
    prior = _incoming("老板 今天下午到晚上有合适的桌吗 红中麻将 2块3块的底 我最多打五个钟", sent=prior_at,
                      message_id="earlier")
    verifier = _decision(3, clock_role="departure_deadline", clock_roles=None, opening_window=None,
                         opening_dayparts=None, accepted_stake_range={"min": 2, "max": 3},
                         max_duration_hours=5, agreed_duration_hours=None, opening_customer_ref=None,
                         supporting_customer_refs=[1, 3], prior_play_until=None)
    review = ReviewClient([verifier])
    store = SQLiteAgentStore(tmp_path / "v8-evening-departure.sqlite3")
    service = ToolExecutionService(store, ToolGateway(store), InMemoryTraceRecorder(), table_availability_client=review)
    with using_clock(lambda: prior_at):
        _activate(store, started=prior_at)
        _persist(store, prior)
        store.append_assistant_turn("dm", "下午到晚上这会儿，红中2、3块底的现成桌暂时没有能搭的诶。要不我帮你组一桌？",
                                    "shop", metadata={"delivery_status": "delivered"})
    with using_clock(lambda: at):
        _persist(store, message)
        games = []
        for label, duration in (("fits", 2.5), ("too_late", 3)):
            game, _ = store.create_game(conversation_id=label, trace_id=label, requirement={"game_type": "red_center_mahjong", "stake": 2,
                    "planned_start_at": "2026-11-26T19:00:00+08:00", "duration_hours": duration}, known_players=[{"customer_id": label, "display_name": "桌主"}], registered_by_customer_id=label)
            games.append(game.game_id)
        terms = {"game_type": "red_center_mahjong", "stake_range": {"min": 2, "max": 3},
                 "max_duration_hours": 5, "requesting_party": {"seat_count": 1}}
        wrong = _execute_scope_search(service, message, terms | {"must_end_by": deadline.replace("21:30", "09:30")}, step=1)
        evidence = wrong.result["table_availability_evidence"]
        assert not wrong.called and "must_end_by=" + deadline in wrong.error
        assert evidence["must_end_by"] == evidence["play_until_at"] == deadline
        assert evidence["opening_window"] is None and not evidence["has_fixed_opening_authority"]
        assert "arrival_lookup_floor_at" not in evidence
        overrode_hours = _execute_scope_search(service, message, terms | {"must_end_by": deadline, "max_duration_hours": 3.5},
                                              step=2)
        assert not overrode_hours.called and "max_duration_hours" in overrode_hours.error
        actual = _execute_scope_search(service, message, terms | {"must_end_by": deadline}, step=3)
        create = AgentAction("尝试人齐开", "needs_tool", "待组桌", tool_calls=[
            ToolCall("create_game", {"requirement": {**terms, "start_time_kind": "asap_when_full"}, "known_players": [{"customer_id": "guest", "display_name": "顾客"}]}),
        ])
        rejected, = service.execute_tool_calls(create, message=message, trace_id=message.message_id,
            previous_step_tool_results=[], step_index=4, run_id="v8-hard-departure",
            run_version=store.conversation_version(message.conversation_id)).tool_results
        assert not rejected.called and "2026-11-26T21:30:00+08:00" in rejected.error
        assert set(store.games) == set(games)
    assert actual.called and actual.allowed and not actual.error
    assert actual.result["requirement"]["must_end_by"] == deadline and actual.result["requirement"]["max_duration_hours"] == 5
    assert [item["game"]["game_id"] for item in actual.result["matches"]] == games[:1]
    assert len(review.calls) == 1
    assert json.loads(review.calls[0][0][-1]["content"])["current_clock_observation"]["local_candidate_at"].endswith("09:30:00+08:00")


@pytest.mark.parametrize(("text", "expected"), [
    ("那就帮我组吧 今天傍晚到店，不过我最晚能玩到九点半", "26T21:30"),
    ("今晚我们再到店，最晚只能玩到九点半", "26T21:30"),
    ("那帮我组一桌吧 我傍晚过来 最多打到九点半 上午", "26T09:30"),
    ("那帮我组一桌吧 我傍晚过来 最多打到早上九点半", "26T09:30"),
    ("那帮我组一桌吧 我傍晚过来 最多打到09:30", "26T09:30"),
    ("那帮我组一桌吧 我傍晚过来 最多打到明天九点半", "27T09:30"),
    ("那帮我组一桌吧 我傍晚过来 最多打到明天凌晨一点", "27T01:00"),
    ("那帮我组一桌吧 我傍晚过来 最多打到次日九点半", "26T09:30"),
    ("那帮我组一桌吧 我傍晚过来 最多打到一点", "26T13:00"),
    ("老板晚上好 那帮我组一桌吧 最多打到九点半", "26T09:30"),
    ("那帮我组一桌吧 我不是傍晚过来 最多打到九点半", "26T09:30"),
    ("如果 我傍晚过来 最多打到九点半", "26T09:30"),
    ("那帮我组一桌吧 我傍晚过来 最多打到九点半左右", None),
])
def test_evening_arrival_disambiguation_preserves_explicit_and_ambiguous_clocks(text, expected):
    """日期、半天、近似词或否定仍由原证据约束，同条确认来店才补足普通离店钟点。"""
    stamp = datetime.fromisoformat("2026-11-26T09:07:00+08:00")
    store = InMemoryAgentStore()
    message = _incoming(text, sent=stamp)
    verifier = _decision(clock_role="departure_deadline", clock_roles=None, opening_window=None, accepted_stake_range=None)
    with using_clock(lambda: stamp):
        _activate(store, started=stamp)
        _persist(store, message)
        checked = _check(store, ReviewClient([verifier]), message)
    assert checked is not None and checked["opening_window"] is None and not checked["has_fixed_opening_authority"]
    actual = checked.get("must_end_by")
    assert actual is None if expected is None else expected in actual


@pytest.mark.parametrize(("prior_text", "prior_days"), [
    ("我今天上午九点半就得走", 0),
    ("明天有合适的红中吗 我最多打五个钟", 0),
    ("今天有合适的红中吗 我最多打五个钟", 1),
])
def test_evening_arrival_does_not_override_conflicting_cited_time_context(prior_text, prior_days):
    """引用了另一钟点或日期时沿用原核验结果，等待顾客澄清。"""
    stamp = datetime.fromisoformat("2026-11-26T09:07:00+08:00")
    earlier_at = stamp - timedelta(days=prior_days, minutes=2)
    store = InMemoryAgentStore()
    earlier = _incoming(prior_text, sent=earlier_at, message_id="earlier")
    message = _incoming("那就帮我组吧 我傍晚过来 最多打到九点半", sent=stamp)
    verifier = _decision(2, clock_role="departure_deadline", clock_roles=None, opening_window=None,
                         accepted_stake_range=None, supporting_customer_refs=[1, 2])
    with using_clock(lambda: earlier_at):
        _activate(store, started=earlier_at)
        _persist(store, earlier)
    with using_clock(lambda: stamp):
        _persist(store, message)
        checked = _check(store, ReviewClient([verifier]), message)
    assert checked["must_end_by"] == "2026-11-26T09:30:00+08:00"


@pytest.mark.parametrize(("daypart", "deadline", "prior", "expected"), [
    ("今天傍晚", "九点半", None, "21:30"),
    ("今天傍晚", "晚上九点半", None, "21:30"),
    ("今天傍晚", "早上九点半", None, "09:30"),
    ("今天傍晚", "九点半 上午", None, "09:30"),
    ("今天傍晚", "九点半 AM", None, "09:30"),
    ("今天傍晚", "09:30", None, "09:30"),
    ("今天傍晚", "09点30分", None, "09:30"),
    ("今天傍晚", "一点", None, "13:00"),
    ("今天傍晚", "九点半", "我早上九点半必须走", "09:30"),
    ("晚上好，今天", "九点半", None, "09:30"),
])
def test_rolling_evening_scope_preserves_unique_hard_departure_and_real_conflicts(daypart, deadline, prior, expected, tmp_path):
    """同句已有傍晚查局依据才消歧口语钟点，早晨、数字时点和已引用截止保持原意。"""
    at = datetime.fromisoformat("2026-11-26T09:05:00+08:00")
    text = f"{daypart}有合适的红中桌吗 我最多打到{deadline}"
    message = _incoming(text, sent=at)
    store = SQLiteAgentStore(tmp_path / "evening-departure-authority.sqlite3")
    current_ref = 2 if prior else 1
    review = ReviewClient([_decision(current_ref, clock_role="departure_deadline", opening_window=None,
        opening_dayparts={"date": "2026-11-26", "parts": ["evening"], "source_ref": current_ref},
        accepted_stake_range=None)])
    service = ToolExecutionService(store, ToolGateway(store), InMemoryTraceRecorder(), table_availability_client=review)
    before = at - timedelta(minutes=2)
    _activate(store, started=before)
    if prior:
        _persist(store, _incoming(prior, sent=before, message_id="prior"))
    with using_clock(lambda: at):
        _persist(store, message)
        games = {}
        for starts, duration in (("18:30", 3), ("20:00", 2)):
            game, _ = store.create_game(conversation_id=starts, trace_id=starts, requirement={"game_type": "red_center_mahjong", "stake": 1,
                    "planned_start_at": f"2026-11-26T{starts}:00+08:00", "duration_hours": duration}, known_players=[{"display_name": "桌主", "customer_id": starts}], registered_by_customer_id=starts)
            games[starts] = game.game_id
        opening = {"start_at": "2026-11-26T18:00:00+08:00", "end_at": "2026-11-27T06:00:00+08:00"}
        requirement = {"game_type": "red_center_mahjong", "start_time_range": opening}
        unchecked = _execute_scope_search(service, message, requirement, step=1)
        assert not unchecked.allowed and not unchecked.called
        status = unchecked.result["table_availability_evidence"]
        floor = f"2026-11-26T{expected}:00+08:00"
        assert status["must_end_by"] == status["play_until_at"] == floor and status["opening_window"] == opening
        with_deadline = _execute_scope_search(service, message, {**requirement, "must_end_by": floor}, step=2)
    if expected == "21:30":
        assert "must_end_by=2026-11-26T21:30:00+08:00" in unchecked.error
        assert with_deadline.called and with_deadline.allowed
        assert [row["game"]["game_id"] for row in with_deadline.result["matches"]] == [games["18:30"]]
    else:
        assert "澄清" in unchecked.error and "澄清" in with_deadline.error and not with_deadline.called
    assert len(review.calls) == 1 and len(store.games) == 2 and not store.room_reservations
    store._connection.close()


@pytest.mark.parametrize(("deadline_clause", "expected", "should_execute"), [
    ("我今晚最多打到十一点", "23:00", True),
    ("今晚上我最晚打到十一点", "23:00", True),
    ("我今晚最多打到11:00", "11:00", False),
    ("我今晚最多打到十一点 上午", "11:00", False),
    ("我最多打到上午十一点", "11:00", False),
])
def test_current_deadline_daypart_is_independent_of_the_exact_opening_and_prior_sources(
    deadline_clause, expected, should_execute, tmp_path,
):
    """早上核对今晚的硬离店，不把同桌开场的上界或以前来话限制成离店钟点。"""
    at = datetime.fromisoformat("2026-11-26T09:11:30+08:00")
    message = _incoming(f"六点半以后都行 你看凑个七点开能搭到几点 {deadline_clause}", sent=at)
    store = SQLiteAgentStore(tmp_path / "point-opening-with-evening-deadline.sqlite3")
    review = ReviewClient([_decision(5, clock_role="other", clock_roles=[
        {"clock_ref": 1, "role": "arrival_not_before"}, {"clock_ref": 2, "role": "opening"},
        {"clock_ref": 3, "role": "departure_deadline"},
    ], opening_window={"start_at": "2026-11-26T19:00:00+08:00", "end_at": "2026-11-26T19:00:00+08:00"},
        supporting_customer_refs=[3, 5], opening_customer_ref=None, has_fixed_opening_authority=False,
        opening_dayparts={"date": "2026-11-26", "parts": ["evening"], "source_ref": 5},
        accepted_stake_range={"min": 1, "max": 1}, max_duration_hours=None, agreed_duration_hours=None)])
    service = ToolExecutionService(store, ToolGateway(store), InMemoryTraceRecorder(), table_availability_client=review)
    with using_clock(lambda: at - timedelta(minutes=2)):
        _activate(store, started=at - timedelta(minutes=2))
        _persist(store, _incoming("红中两三块这桌有点大，有杭麻一块的吗", sent=at - timedelta(minutes=2),
                                 message_id="prior-inventory"))
        store.append_assistant_turn("dm", "没有合适的，要不帮你凑？", "prior-inventory",
                                    metadata={"delivery_status": "delivered"})
    with using_clock(lambda: at - timedelta(minutes=1)):
        _persist(store, _incoming("行，帮我凑一桌杭麻一块的，我六点半以后能到",
                                 sent=at - timedelta(minutes=1), message_id="prior-delegation"))
        store.append_assistant_turn("dm", "你想定几点开？", "prior-delegation", metadata={"delivery_status": "delivered"})
    with using_clock(lambda: at):
        _persist(store, message)
        before = []
        for actor, duration in (("short", 3), ("long", 5)):
            game, _ = store.create_game(conversation_id=actor, requirement={"game_type": "hangzhou_mahjong", "stake": "1", "smoke_preference": "no_smoking",
                             "planned_start_at": "2026-11-26T19:00:00+08:00", "duration_hours": duration}, trace_id=actor, known_players=[{"customer_id": actor, "display_name": "顾客"}], registered_by_customer_id=actor)
            before.append(game)
        window = {"start_at": "2026-11-26T19:00:00+08:00", "end_at": "2026-11-26T19:00:00+08:00"}
        params = {"game_type": "hangzhou_mahjong", "stake": 1, "smoke_preference": "no_smoking", "start_time_range": window}
        missing_deadline = _execute_scope_search(service, message, params, step=1)
        cutoff = f"2026-11-26T{expected}:00+08:00"
        checked = missing_deadline.result["table_availability_evidence"]
        assert checked["arrival_lookup_floor_at"] == "2026-11-26T18:30:00+08:00"
        assert checked["must_end_by"] == checked["play_until_at"] == cutoff
        assert checked["opening_window"] == window and checked["has_fixed_opening_authority"] is False
        assert checked["agreed_duration_hours"] is None and checked["max_duration_hours"] is None
        result = _execute_scope_search(service, message, {**params, "must_end_by": cutoff}, step=2)
        assert (result.called, result.allowed) == (should_execute, should_execute)
        if should_execute:
            assert [match["game"]["game_id"] for match in result.result["matches"]] == [before[0].game_id]
        else:
            assert "最早开场不早于离店时间" in result.error
        assert len(review.calls) == 1
        assert [store.require_game(game.game_id).to_dict() for game in before] == [game.to_dict() for game in before]
    store._connection.close()


@pytest.mark.parametrize(("ending", "model_collapses_window", "selected_start", "authorized", "explicit_point"), [
    ("七点半到九点能开就好", False, "19:30", False, False),
    ("七点半到九点能开就好", True, "19:30", False, False),
    ("七点半至九点这段时间都能打", False, "19:30", False, False),
    ("七点半到九点能开就好，老板不要帮我定具体开场", False, "19:30", False, False),
    ("七点半到九点都行，你帮我选个开场", False, "20:00", True, False),
    ("七点半到九点都行，还是七点半开吧", True, "19:30", True, True),
])
def test_opening_interval_preserves_read_and_requires_separate_authority_for_fixed_create(
    ending, model_collapses_window, selected_start, authorized, explicit_point, tmp_path,
):
    """引用区间端点不能写死开场，本人明确选时或委托选时仍可实际建局。"""
    sent = datetime.fromisoformat("2026-11-25T19:02:00+08:00")
    message = _incoming(f"对 帮我组一桌 四川麻将 无烟的 0.5到1块底都行 {ending}", sent=sent)
    store = SQLiteAgentStore(tmp_path / "fixed-opening-range.sqlite3")
    bounds = {"start_at": "2026-11-25T19:30:00+08:00", "end_at": "2026-11-25T21:00:00+08:00"}
    point = f"2026-11-25T{selected_start}:00+08:00"
    fixed_window = {"start_at": point, "end_at": point}
    model_window = fixed_window if model_collapses_window else bounds
    stakes = {"min": 0.5, "max": 1}
    clock_roles = ["opening", "opening"] + (["opening"] if explicit_point else [])
    verification = _multi_decision(*clock_roles, opening_customer_ref=1, has_fixed_opening_authority=True)
    review = ReviewClient([verification | {"opening_window": model_window, "accepted_stake_range": stakes}])
    creation = ReviewClient([{"scope": "create", "customer_ref": 1, "shop_offer_ref": None}])
    trace = InMemoryTraceRecorder()
    service = ToolExecutionService(store, ToolGateway(store), trace, table_availability_client=review,
                                   creation_authorization_client=creation)
    terms = {"game_type": "sichuan_mahjong", "smoke_preference": "no_smoking", "stake_range": stakes}

    with using_clock(lambda: sent):
        _activate(store, started=sent)
        _persist(store, message)
        reading_window = fixed_window if explicit_point else bounds
        lookup = _execute_scope_search(service, message, terms | {"start_time_range": reading_window}, step=1)
        assert lookup.called and lookup.allowed and lookup.result["requirement"]["start_time_range"] == reading_window
        call = ToolCall("create_game", {"requirement": terms | {"planned_start_at": point, "start_time_kind": "scheduled"}, "known_players": [{"customer_id": "guest", "display_name": "顾客"}]})
        created = service.execute_tool_calls(
            AgentAction(goal="组织同一桌", objective_status="needs_tool", reasoning_summary="核对开场并组局", tool_calls=[call]),
            message=message, trace_id=message.message_id, previous_step_tool_results=[lookup], step_index=2,
            run_id="verify-range-fixed-opening", run_version=store.conversation_version("dm"),
        ).tool_results[0]

    if authorized:
        assert created.called and created.allowed and len(creation.calls) == 1
        game, = store.games.values()
        assert game.planned_start_at.isoformat() == point
    else:
        assert not created.called and not created.allowed and not creation.calls and not store.games
        evidence = created.result["table_availability_evidence"]
        assert evidence["has_fixed_opening_authority"] is False and evidence["opening_customer_ref"] is None
        assert evidence["opening_window"] == bounds and "还没选定" in created.error
    assert len(review.calls) == 1
    store._connection.close()


@pytest.mark.parametrize(("text", "hour", "needs_review"), [
    ("帮我组一桌杭麻，今晚都行", 11, True),
    ("帮我组个下午都能开的川麻", 11, True),
    ("老板 那就人齐了开吧 午后都行 一点底杭麻", 9, True),
    ("明晚有桌吗", 22, True),
    ("老板晚上好，杭麻打无烟的", 11, False),
    ("今晚可不可以通知我一下", 11, False),
    ("午后可以 通知我一下", 9, False),
    ("午后都行动了", 9, False),
    ("晚上好，今天都行", 11, False),
    ("昨天晚上都行", 11, False),
    ("次日晚上都行", 11, False),
    ("今晚都行", 23, False),
    ("川麻人齐开就好", 11, False),
])
def test_named_opening_review_only_activates_for_explicit_future_scope_without_a_clock(text, hour, needs_review):
    """只有明确未来开场时段才补走时间核对，普通问候和当前人齐开的默认路径照常。"""
    message = _incoming(text, sent=SENT.replace(hour=hour))
    assert qualified_table_clock(message) is None
    assert requires_table_clock_review(message) is needs_review


@pytest.mark.parametrize(("wording", "selected_time", "delegated", "model_invents_point"), [
    ("今晚都行", None, False, False),
    ("今晚都行", None, False, True),
    ("今晚都行，你帮我选个开场", "20:00", True, False),
    ("今晚八点开吧", "20:00", False, False),
])
def test_rolling_0437_keeps_future_named_opening_and_uses_real_write_permission(
    wording, selected_time, delegated, model_invents_point, tmp_path,
):
    """白天来话说今晚，允许查当晚的桌，不能安排在晚上前已过期的人齐开。"""
    sent = datetime.fromisoformat("2026-11-26T11:07:00+08:00")
    message = _incoming(f"老板好 那就帮我组一桌吧 杭麻 底注1到3 无烟 {wording}", sent=sent)
    store = SQLiteAgentStore(tmp_path / "named-evening.sqlite3")
    evening = {"start_at": "2026-11-26T18:00:00+08:00", "end_at": "2026-11-27T06:00:00+08:00"}
    point = "2026-11-26T20:00:00+08:00"
    point_window = {"start_at": point, "end_at": point}
    explicit = selected_time is not None and not delegated
    stakes = {"min": 1, "max": 3}
    decision = _decision(clock_role="opening" if explicit else "other",
        opening_window=point_window if explicit or model_invents_point else None,
        opening_dayparts=None, accepted_stake_range=stakes,
        has_fixed_opening_authority=selected_time is not None or model_invents_point,
        opening_customer_ref=1 if selected_time is not None or model_invents_point else None,
    )
    review = ReviewClient([decision])
    creation = ReviewClient([{"scope": "create", "customer_ref": 1, "shop_offer_ref": None}])
    trace = InMemoryTraceRecorder()
    service = ToolExecutionService(store, ToolGateway(store), trace, table_availability_client=review,
                                   creation_authorization_client=creation)
    terms = {"game_type": "hangzhou_mahjong", "smoke_preference": "no_smoking", "stake_range": stakes}
    with using_clock(lambda: sent):
        _activate(store, started=sent)
        _persist(store, message)

        def create(step, schedule):
            call = ToolCall("create_game", {"requirement": {**terms, **schedule}, "known_players": [{"customer_id": "guest", "display_name": "顾客"}]})
            return service.execute_tool_calls(
                AgentAction(goal="组桌", objective_status="needs_tool", reasoning_summary="核对开场", tool_calls=[call]),
                message=message, trace_id=message.message_id, previous_step_tool_results=[], step_index=step,
                run_id="named-opening-private", run_version=store.conversation_version("dm"),
            ).tool_results[0]

        if not explicit:
            premature = create(1, {"start_time_kind": "asap_when_full"})
            assert not premature.called and not premature.allowed and not creation.calls and not store.games
            timing = premature.result["table_availability_evidence"]
            assert timing["opening_window"] == evening
            assert timing["has_fixed_opening_authority"] is delegated
            assert "最早开场" in premature.error
        read_window = point_window if explicit else evening
        lookup = _execute_scope_search(service, message, terms | {"start_time_range": read_window}, step=2)
        assert lookup.called and lookup.allowed and lookup.result["requirement"]["start_time_range"] == read_window
        fixed = create(3, {"start_time_kind": "scheduled", "planned_start_at": point})

    if selected_time is not None:
        assert fixed.called and fixed.allowed and len(creation.calls) == 1
        game, = store.games.values()
        assert game.planned_start_at.isoformat() == point
        assert game.expires_at > sent.replace(hour=18)
    else:
        assert not fixed.called and not fixed.allowed and not creation.calls and not store.games
    assert len(review.calls) == 1 and not store.room_reservations
    observed = json.loads(review.calls[0][0][1]["content"])["current_clock_observation"]
    assert observed["clock_count"] == (1 if explicit else 0)
    if not explicit:
        assert observed["named_future_opening"] == {"date": "2026-11-26", "parts": ["evening"]}
    store._connection.close()


@pytest.mark.parametrize("review_outcome", ["ordinary_asap", "unavailable", "wrong_scope"])
def test_named_future_opening_unverified_cannot_use_quiet_asap_default(review_outcome):
    """无时间偏好的人齐开照常，明确未来时段缺失语义核对时不写成现在。"""
    sent = datetime.fromisoformat("2026-11-26T11:07:00+08:00")
    store = InMemoryAgentStore()
    ordinary = review_outcome == "ordinary_asap"
    text = ("老板晚上好，帮我组一桌杭麻，1到3块无烟，人齐开"
            if ordinary else "老板好，帮我组一桌杭麻，1到3块无烟，今晚都行")
    message = _incoming(text, sent=sent)
    response = TimeoutError("review unavailable") if review_outcome == "unavailable" else _decision(
        clock_role="other", lookup_scope="other", opening_window=None,
    )
    review = ReviewClient([] if ordinary else [response])
    service = ToolExecutionService(store, ToolGateway(store), InMemoryTraceRecorder(), table_availability_client=review)
    call = ToolCall("create_game", {"requirement": {"game_type": "hangzhou_mahjong", "stake_range": {"min": 1, "max": 3},
                        "smoke_preference": "no_smoking", "start_time_kind": "asap_when_full"}, "known_players": [{"customer_id": "guest", "display_name": "顾客"}]})
    with using_clock(lambda: sent):
        _activate(store, started=sent)
        _persist(store, message)
        result = service.execute_tool_calls(
            AgentAction(goal="组桌", objective_status="needs_tool", reasoning_summary="按原话核对", tool_calls=[call]),
            message=message, trace_id=message.message_id, previous_step_tool_results=[], step_index=1,
            run_id="named-opening-without-verification", run_version=store.conversation_version("dm"),
        ).tool_results[0]

    if ordinary:
        assert result.called and result.allowed and not review.calls
        game, = store.games.values()
        assert game.expires_at.isoformat() == "2026-11-26T15:07:00+08:00"
    else:
        assert not result.called and not result.allowed and not store.games and len(review.calls) == 1


def test_named_future_opening_keeps_late_same_origin_date_anchor():
    """晚上过了才给的「明晚」仍用明确次日晚间，不套当天已过的开场。"""
    sent = SENT.replace(hour=23)
    message = _incoming("明晚都行", sent=sent)
    store = InMemoryAgentStore()
    _activate(store, started=sent)
    _persist(store, message)
    review = ReviewClient([_decision(clock_role="other", opening_window=None, opening_dayparts=None)])
    checked = _check(store, review, message)

    assert checked["opening_window"] == {"start_at": "2026-11-27T18:00:00+08:00",
                                         "end_at": "2026-11-28T06:00:00+08:00"}
    assert checked["has_fixed_opening_authority"] is False


@pytest.mark.parametrize(("text", "observed"), [
    ("今天杭州麻将一点底的还有位吗", []),
    ("今天有1点档的杭麻吗", []),
    ("今天有一点元底的杭麻吗", []),
    ("红中一点底，下午一点开", ["一点"]),
    ("红中一点底，下午一点到", ["一点"]),
    ("红中一点底，下午两点半到，四点开", ["两点半", "四点"]),
    ("下午一点底注一块", ["一点"]),
    ("川麻一点的小局", ["一点"]),
    ("老板，帮我约一桌今晚9点1块无烟杭麻4小时，就我一个人", ["9点"]),
    ("今晚9点10块无烟杭麻", ["9点"]),
    ("今晚9点5分1块无烟杭麻", ["9点5分"]),
])
def test_stake_units_preserve_only_actual_or_still_ambiguous_clock_candidates(text, observed):
    """带底注单位的点数不占用参考编号，普通钟点与含糊表达仍给模型核对。"""
    parsed = qualified_table_clock(_incoming(text))
    actual = parsed.get("candidates", [parsed]) if parsed else []
    assert [item["clock_text"] for item in actual] == observed
    if len(actual) > 1:
        assert [item["clock_ref"] for item in actual] == list(range(1, len(actual) + 1))
    group_projection = parse_explicit_need(text, anchor=SENT)
    if observed:
        assert group_projection["clock_observation"]["clock_text"] == observed[0]
        assert group_projection["clock_observation"]["clock_count"] == len(observed)
    else:
        assert "clock_observation" not in group_projection
        assert "planned_start_at" not in group_projection


def test_rolling_0038_stake_only_message_does_not_lock_broad_search_to_one_oclock(tmp_path):
    """同一来话可查下午的不同开场，不把一点底写成13:00的查询条件。"""
    sent = datetime.fromisoformat("2026-11-26T09:37:00+08:00")
    message = _incoming("老板 那今天杭州麻将一点底的还有位吗 组一桌也行", sent=sent)
    store = SQLiteAgentStore(tmp_path / "one-point-stake-lookup.sqlite3")
    review = ReviewClient([])
    trace = InMemoryTraceRecorder()
    service = ToolExecutionService(store, ToolGateway(store), trace, table_availability_client=review)
    span = {"start_at": "2026-11-26T12:00:00+08:00", "end_at": "2026-11-26T18:00:00+08:00"}
    with using_clock(lambda: sent):
        _activate(store, started=sent)
        _persist(store, message)
        games = []
        for opening in ("14:00", "16:00"):
            game, _ = store.create_game(conversation_id=opening, trace_id=opening, requirement={"game_type": "hangzhou_mahjong", "stake": 1,
                             "planned_start_at": f"2026-11-26T{opening}:00+08:00"}, known_players=[{"display_name": "桌主", "customer_id": opening}], registered_by_customer_id=opening)
            games.append(game.game_id)
        lookup = _execute_scope_search(
            service, message, {"game_type": "hangzhou_mahjong", "stake": 1, "start_time_range": span}, step=1,
        )
    assert lookup.called and lookup.allowed and lookup.result["requirement"]["start_time_range"] == span
    assert {row["game"]["game_id"] for row in lookup.result["matches"]} == set(games)
    assert not review.calls and not store.room_reservations and len(store.games) == 2
    store._connection.close()


@pytest.mark.parametrize("write_authorized", [True, False])
def test_same_game_opening_confirmation_carries_prior_flexible_departure_into_reply_evidence(tmp_path, write_authorized):
    """跨轮保留顾客柔性离场目标，仍经真实建局守卫，不写硬限时或默认安排。"""
    sent = SENT.replace(hour=19)
    earlier = sent - timedelta(minutes=2)
    prior = _incoming("老板好 组一桌还行吗 能打到十点半 红中2到3块 无烟 我七点半左右能到",
                      sent=earlier, message_id="prior-end")
    current = _incoming("老板好 那就按七点半开吧 红中2到3块 无烟 帮我组一桌", sent=sent)
    store = SQLiteAgentStore(tmp_path / "prior-play-until.sqlite3")
    _activate(store, started=earlier)
    with using_clock(lambda: earlier):
        _persist(store, prior)
        store.append_assistant_turn("dm", "你这桌打算几点开？我按这个时间帮你组一桌。",
                                    "shop", metadata={"delivery_status": "delivered"})
    with using_clock(lambda: sent):
        _persist(store, current)
        opening = "2026-11-26T19:30:00+08:00"
        desired_end = "2026-11-26T22:30:00+08:00"
        reference = {"customer_ref": 1, "clock_ref": 1}
        decision = _decision(3, clock_role="opening", opening_customer_ref=3,
                             opening_window={"start_at": opening, "end_at": opening},
                             supporting_customer_refs=[1, 3], has_fixed_opening_authority=True,
                             prior_play_until=reference)
        review = ReviewClient([decision])
        creation = ReviewClient([{"scope": "create" if write_authorized else "inquire",
                                  "customer_ref": 3, "shop_offer_ref": None}])
        trace = InMemoryTraceRecorder()
        service = ToolExecutionService(store, ToolGateway(store), trace, table_availability_client=review,
                                       creation_authorization_client=creation)
        requirement = {"game_type": "red_center_mahjong", "stake_range": {"min": 2, "max": 3},
                       "smoke_preference": "no_smoking", "planned_start_at": opening, "start_time_kind": "scheduled"}

        def execute(step, **updates):
            call = ToolCall("create_game", {"requirement": {**requirement, **updates}, "known_players": [{"customer_id": "guest", "display_name": "顾客"}]})
            action = AgentAction(goal="按确认开场组织同一桌", objective_status="needs_tool", reasoning_summary="已选开场",
                                 tool_calls=[call])
            return service.execute_tool_calls(action, message=current, trace_id=current.message_id, step_index=step,
                previous_step_tool_results=[], run_id="carry-prior-duration",
                run_version=store.conversation_version("dm")).tool_results[0]

        for index, field, value in ((1, "max_duration_hours", 3), (2, "duration_hours", 3)):
            invalid = execute(index, **{field: value})
            assert not invalid.called and not invalid.allowed
            assert invalid.result["table_availability_evidence"]["play_until_at"] == desired_end
        assert not store.games and not creation.calls
        created = execute(3)

    assert len(creation.calls) == 1
    if not write_authorized:
        assert not created.allowed and not store.games
        assert "table_availability_evidence" not in created.result
        store._connection.close()
        return
    assert created.called and created.allowed and len(store.games) == 1
    game = next(iter(store.games.values()))
    assert game.planned_start_at.isoformat() == opening
    assert all(key not in game.requirement for key in ("must_end_by", "max_duration_hours", "duration_hours"))
    proof = {"play_until_at": desired_end, "prior_play_until": {**reference, "source_message_id": "prior-end"}}
    compact = compact_tool_payload(created.result)
    assert compact["table_availability_evidence"] == proof
    action = AgentAction(goal="告诉顾客这桌正在组", objective_status="waiting_user", reasoning_summary="询问离场条件",
                         reply_to_user="七点半这桌给你记上了。十点半是得走吗？")
    presented = build_reply_self_review_payload(
        message=current, action=action, review_items=[{"recipient_id": "guest", "text": action.reply_to_user}],
        context_payload={"turn_tool_evidence": [{**created.to_dict(), "result": compact}]}, review_scope="reply_to_user",
    )
    assert presented["turn_tool_evidence"][0]["result"]["table_availability_evidence"] == proof
    assert len(review.calls) == 1
    history = json.loads(review.calls[0][0][1]["content"])["conversation"]
    assert history[0]["clock_candidates"][0]["local_candidate_at"] == desired_end
    store._connection.close()


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("case", ["same_opening", "different_opening", "different_task", "hard_end", "no_write_scope"])
def test_clockless_creation_continuation_only_reuses_matching_personal_end(tmp_path, backend, case):
    """在补玩法时回带经过独立核实的个人钟点，桌状态、桌时长和其他会话不继承。"""
    store = InMemoryAgentStore() if backend == "memory" else SQLiteAgentStore(tmp_path / "prior-end-continuation.db")
    sent = SENT.replace(hour=19)
    desired_end = "2026-11-26T22:30:00+08:00"
    accepted_opening = "2026-11-26T20:00:00+08:00"
    proposed_opening = "2026-11-26T20:30:00+08:00" if case == "different_opening" else accepted_opening
    current = _incoming("红中，帮我登记吧。", sent=sent)
    prior = "我最晚只能打到十点半" if case == "hard_end" else "我能打到十点半"
    _activate(store, started=sent - timedelta(minutes=3))
    with using_clock(lambda: sent - timedelta(minutes=3)):
        _persist(store, _incoming(f"帮我凑一桌，两到三块。{prior}。", sent=sent - timedelta(minutes=3),
                                  message_id="prior-end"))
        store.append_assistant_turn("dm", "你打算几点开？", "first-shop", metadata={"delivery_status": "delivered"})
    with using_clock(lambda: sent - timedelta(minutes=2)):
        _persist(store, _incoming("八点开场行吗 烟况不限", sent=sent - timedelta(minutes=2),
                                  message_id="prior-opening"))
        store.append_assistant_turn("dm", "八点开，烟不限。你打什么麻将？", "second-shop",
                                    metadata={"delivery_status": "delivered"})
    trace = InMemoryTraceRecorder()
    availability = ReviewClient([{"kind": "personal_play_until", "current_ref": 5,
        "opening": {"customer_ref": 3, "clock_ref": 1}, "end": {"customer_ref": 1, "clock_ref": 1}}])
    creation = ReviewClient([{"scope": "inquire" if case == "no_write_scope" else "create",
                              "customer_ref": 1 if case == "different_task" else 5, "shop_offer_ref": None}])
    service = ToolExecutionService(store, ToolGateway(store), trace, table_availability_client=availability,
                                   creation_authorization_client=creation)
    try:
        with using_clock(lambda: sent):
            if case == "different_task":
                _activate(store, started=sent, reset=True)
            _persist(store, current)
            call = ToolCall("create_game", {"requirement": {"game_type": "red_center_mahjong", "stake_range": {"min": 2, "max": 3},
                                "smoke_preference": "any", "planned_start_at": proposed_opening,
                                "start_time_kind": "scheduled"}, "known_players": [{"customer_id": "guest", "display_name": "顾客"}]})
            action = AgentAction(goal="登记顾客明确委托的待组桌", objective_status="needs_tool",
                                 reasoning_summary="玩法已明确", tool_calls=[call])
            result, = service.execute_tool_calls(action, message=current, trace_id="prior-end-continuation",
                step_index=1, previous_step_tool_results=[], run_id="prior-end-continuation",
                run_version=store.conversation_version("dm")).tool_results
        assert len(availability.calls) == int(case not in {"different_task", "no_write_scope"})
        if availability.calls:
            system = availability.calls[0][0][0]["content"]
            assert "table_schedule|personal_play_until|none" in system
            assert "supporting_customer_refs" not in system and "arrival_not_before" not in system
        assert result.called is (case != "no_write_scope")
        assert result.allowed is (case != "no_write_scope")
        if case == "no_write_scope":
            assert not store.games
        else:
            game, = store.games.values()
            assert game.planned_start_at.isoformat() == proposed_opening
            assert not {"play_until_at", "must_end_by", "duration_hours", "max_duration_hours"} & game.requirement.keys()
        compact = compact_tool_payload(result.result)
        if case != "same_opening":
            assert "table_availability_evidence" not in compact
        else:
            assert compact["table_availability_evidence"] == {
                "play_until_at": desired_end,
                "prior_play_until": {"customer_ref": 1, "clock_ref": 1, "source_message_id": "prior-end"},
            }
            own_seat = {"game_id": game.game_id, "participation_already_recorded": True}
            facts = table_duration_facts_for_reply(store, [], own_seat)
            assert facts["agreed_end_at"] is None
            presented = build_reply_self_review_payload(
                message=current, action=AgentAction(goal="核对建局回执", objective_status="completed",
                    reasoning_summary="已登记，尚未约定散场", reply_to_user="八点红中，散场时间还没定。"),
                review_items=[{"recipient_id": "guest", "text": "八点红中，散场时间还没定。",
                               "table_duration_fit_evidence": facts}],
                context_payload={"turn_tool_evidence": [{**result.to_dict(), "result": compact}]},
                review_scope="reply_to_user",
            )
            assert any("play_until_at 是这个客人说的可打时间" in rule
                       for rule in presented["semantic_fidelity_contract"]["rules"])
    finally:
        if backend == "sqlite":
            store._connection.close()


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize(("proposed_duration", "read_cap"), [(None, None), (2, None), (3, None), (3, 2), (3, 3), (3, 4)])
def test_clockless_creation_retains_selected_table_end(tmp_path, backend, proposed_duration, read_cap):
    """补齐玩法后，已确定的待组桌排期写成确定时长，丢失或修改排期均在工具前阻断。"""
    store = InMemoryAgentStore() if backend == "memory" else SQLiteAgentStore(tmp_path / "table-end.db")
    sent = SENT.replace(hour=19)
    opening = "2026-11-26T20:00:00+08:00"
    end = "2026-11-26T23:00:00+08:00"
    current = _incoming("红中麻将 有吗", sent=sent)
    availability = ReviewClient([{"kind": "table_schedule", "current_ref": 3,
        "opening": {"customer_ref": 1, "clock_ref": 1}, "end": {"customer_ref": 1, "clock_ref": 2}}])
    authorization = ReviewClient([{"scope": "create", "customer_ref": 1, "shop_offer_ref": None}])
    trace = InMemoryTraceRecorder()
    service = ToolExecutionService(store, ToolGateway(store), trace,
                                   table_availability_client=availability, creation_authorization_client=authorization)
    try:
        with using_clock(lambda: sent):
            _activate(store, started=sent - timedelta(minutes=2))
            _persist(store, _incoming("帮我凑一桌，八点开，两到三块，烟不限，打到十一点。", sent=sent - timedelta(minutes=2),
                                      message_id="fixed-table-terms"))
            store.append_assistant_turn("dm", "想打哪种麻将？", "shop", metadata={"delivery_status": "delivered"})
            _persist(store, current)
            terms = {"game_type": "red_center_mahjong", "stake_range": {"min": 2, "max": 3},
                     "smoke_preference": "any", "planned_start_at": opening, "start_time_kind": "scheduled"}
            reads = []
            if read_cap is not None:
                # 前面的实际库存检索使用个人最长时长筛项，建局仍须同时符合实查界限与确认排期。
                search = ToolCall("search_current_games", {"lookup_scope": "personal",
                                  "requirement": {**terms, "max_duration_hours": read_cap}})
                read, = service.execute_tool_calls(
                    AgentAction("查现成桌", "needs_tool", "", tool_calls=[search]), message=current,
                    trace_id="table-end", step_index=1, previous_step_tool_results=[], run_id="table-end",
                    run_version=store.conversation_version("dm"),
                ).tool_results
                assert read.called and read.allowed and read.result["requirement"]["max_duration_hours"] == read_cap
                reads.append(read)
            if proposed_duration is not None:
                terms["duration_hours"] = proposed_duration
            call = ToolCall("create_game", {"requirement": terms, "known_players": [{"customer_id": "guest", "display_name": "顾客"}]})
            action = AgentAction("登记待组桌", "needs_tool", "", tool_calls=[call])
            result, = service.execute_tool_calls(action, message=current, trace_id="table-end",
                step_index=len(reads) + 1, previous_step_tool_results=reads, run_id="table-end",
                run_version=store.conversation_version("dm")).tool_results
        assert len(availability.calls) == 1
        if proposed_duration == 3 and read_cap in (None, 3):
            assert result.called and result.allowed
            game, = store.games.values()
            assert game.planned_start_at.isoformat() == opening and game.planned_end_at.isoformat() == end
            assert game.requirement["duration_hours"] == 3
            assert not {"must_end_by", "max_duration_hours", "play_until_at"} & game.requirement.keys()
            if read_cap == 3:
                event, = [row.content for row in trace.get_trace("table-end") if row.step == "tool_read_duration_superseded"]
                assert event["reason"] == "verified_table_schedule_preserves_read_cap"
                assert event["superseded_fields"] == {"max_duration_hours": 3}
        elif read_cap is not None:
            assert not result.called and not result.allowed
            assert f"max_duration_hours: expected {read_cap}" in result.error
            assert not store.games
        else:
            assert not result.called and not result.allowed
            assert "duration_hours=3.0" in result.error
            assert result.result["table_availability_evidence"]["agreed_table_end_at"] == end
            assert not store.games
    finally:
        if backend == "sqlite":
            store._connection.close()


@pytest.mark.parametrize(("ending", "confirmed"), [
    ("打到晚上十一点", True),
    ("我能打到晚上十一点", False),
    ("我最多打到晚上十一点", False),
    ("打到晚上十一点左右", False),
])
def test_selected_table_end_must_cite_an_exact_nonpersonal_clock(ending, confirmed):
    """同一条来话可核对起止两个钟点，个人、上限和约数不组成整桌排期。"""
    store = InMemoryAgentStore()
    at = SENT.replace(hour=19)
    opening = "2026-11-26T20:00:00+08:00"
    message = _incoming(f"帮我凑一桌，晚上八点开，{ending}。", sent=at)
    _activate(store, started=at)
    _persist(store, message)
    review = _decision(clock_role="other", opening_window={"start_at": opening, "end_at": opening},
                       clock_roles=[{"clock_ref": 1, "role": "opening"}, {"clock_ref": 2, "role": "other"}],
                       has_fixed_opening_authority=True, opening_customer_ref=1,
                       agreed_table_end={"customer_ref": 1, "clock_ref": 2})
    facts = _check(store, ReviewClient([review]), message)
    assert facts.get("agreed_duration_hours") == (3.0 if confirmed else None)
    assert facts.get("agreed_table_end_at") == ("2026-11-26T23:00:00+08:00" if confirmed else None)
    assert "must_end_by" not in facts


@pytest.mark.parametrize("initial_role", ["play_until", "other-with-old-reference", "other-with-null-reference"])
def test_rev10_0146_current_flexible_end_is_visible_to_owner_reply_without_promising_a_table_end(
    tmp_path, monkeypatch, initial_role,
):
    """原始查局和授权分开执行，本人柔性散场只进入成功建局回执及本人审查。"""
    from mahjong_agent_runtime.domains import table_availability_authorization as module

    lookup_at = datetime.fromisoformat("2026-11-25T19:05:00+08:00")
    create_at = datetime.fromisoformat("2026-11-25T19:07:00+08:00")
    cutoff = "2026-11-25T23:00:00+08:00"
    lookup = _incoming("这会儿有红中的局吗 我打到十一点 2块3块的都行 有合适的吗",
        sent=lookup_at, message_id="customer:role-event:54cc9e0eeb52fbcdaff456305c6efb6d29866d7d46c1a3a45ba21fb377d965bb")
    create = _incoming("那就帮我组一桌吧 红中2块3块都行 我打到十一点",
        sent=create_at, message_id="customer:role-event:abf9115f004b052925162b3535ae17dc30de7ca90a8ddc7ef653191560fd7416")
    creation_review = _decision(3, clock_role="play_until", opening_window=None, supporting_customer_refs=[1, 3])
    answers = [_decision(clock_role="play_until", opening_window=None)]
    initially_other = initial_role != "play_until"
    if initially_other:
        monkeypatch.setattr(module, "model_response_source", lambda *args, **kwargs: {"http_response_complete": True})
        # 两份复发回执都把本轮钟点写成 other，分别引用旧来话和明确留空。
        prior = {"customer_ref": 1, "clock_ref": 1} if initial_role == "other-with-old-reference" else None
        answers.extend([creation_review | {"clock_role": "other", "clock_roles": None, "opening_dayparts": None,
            "max_duration_hours": None, "agreed_duration_hours": None, "opening_customer_ref": None,
            "prior_play_until": prior}, {"clock_role": "play_until"}])
    else:
        answers.append(creation_review)
    reviewer = ReviewClient(answers)
    authorization = ReviewClient([{"scope": "create", "customer_ref": 3, "shop_offer_ref": None}])
    store = SQLiteAgentStore(tmp_path / "rev10-0146-flexible-end.sqlite3")
    trace = InMemoryTraceRecorder()
    service = ToolExecutionService(store, ToolGateway(store), trace, table_availability_client=reviewer,
                                   creation_authorization_client=authorization)
    terms = {"game_type": "red_center_mahjong", "stake_range": {"min": 2, "max": 3}}

    def submit(message, name, arguments, step):
        action = AgentAction("按本轮原话处理红中牌桌", "needs_tool", "核实查局和结束时点",
                             tool_calls=[ToolCall(name, arguments)])
        return service.execute_tool_calls(action, message=message, trace_id=message.message_id, step_index=step,
            previous_step_tool_results=[], run_id="rev10-0146", run_version=store.conversation_version("dm")).tool_results[0]

    with using_clock(lambda: lookup_at):
        _activate(store, started=lookup_at)
        _persist(store, lookup)
        other, _ = store.create_game(conversation_id="other", trace_id="other-type", requirement={"game_type": "hangzhou_mahjong", "stake": 1}, known_players=[{"customer_id": "another-host", "display_name": "牌友"}], registered_by_customer_id="another-host")
        rejected = submit(lookup, "search_current_games", {"lookup_scope": "personal",
            "requirement": terms | {"must_end_by": cutoff}}, 1)
        assert not rejected.called and not rejected.allowed
        assert rejected.result["table_availability_evidence"]["play_until_at"] == cutoff
        read = submit(lookup, "search_current_games", {"lookup_scope": "personal", "include_nearby": False,
                                                       "requirement": terms}, 2)
        assert read.called and read.allowed and read.result["matches"] == []
        assert not read.result["customer_reply_contract"]["evidence_scope"]["supports_narrower_empty_claim"]
        assert "must_end_by" not in read.result["requirement"] and "play_until_at" not in read.result["requirement"]
        store.append_assistant_turn("dm", "这会儿没查到合适的红中现成局诶，2到3块打到十一点的。要不我帮你组一桌？",
                                    "trace_6da7622410d9c70ba980b3de", metadata={"delivery_status": "delivered"})

    with using_clock(lambda: create_at):
        _persist(store, create)
        args = {"known_players": [{"customer_id": "guest", "display_name": "顾客"}]}
        creating = terms | {"start_time_kind": "asap_when_full"}
        for index, unsupported in enumerate(({"must_end_by": cutoff}, {"max_duration_hours": 3}, {"duration_hours": 3}), 1):
            denied = submit(create, "create_game", args | {"requirement": creating | unsupported}, index)
            assert not denied.called and not denied.allowed and denied.error
            if index > 1:
                assert denied.result["validation_error"]["code"] == "verified_table_availability_conflict"
                assert denied.result["table_availability_evidence"]["play_until_at"] == cutoff
        assert set(store.games) == {other.game_id} and not authorization.calls
        result = submit(create, "create_game", args | {"requirement": creating}, 4)
        assert result.called and result.allowed, result.error
        game = store.require_game(result.result["game"]["game_id"])
        assert len(authorization.calls) == 1 and len(reviewer.calls) == (3 if initially_other else 2)
        if initially_other:
            before, after = reviewer.calls[-2:]
            assert json.loads(after[0][1]["content"]) == {
                "current_customer_statement": create.text,
                "current_clock_observation": json.loads(before[0][1]["content"])["current_clock_observation"],
            }
            assert after[1]["trace_id"] == before[1]["trace_id"] + ":repair"
            assert 0 < after[1]["timeout_seconds"] <= before[1]["timeout_seconds"]
            verified, = (event.content for event in trace.get_trace(create.message_id)
                         if event.step == "table_availability_authorization_result")
            assert verified["response_source"]["http_response_complete"] is True
            assert verified["attempt"] == 1 and json.loads(verified["raw"])["prior_play_until"] == prior
            repaired = verified["current_clock_review"]
            assert repaired["attempt"] == 2 and repaired["clock_role"] == "play_until"
            assert repaired["response_source"]["http_response_complete"] is True
        assert game.remaining_seats() == 3 and game.planned_start_at is None and game.planned_end_at is None
        assert not {"play_until_at", "must_end_by", "max_duration_hours", "duration_hours"} & game.requirement.keys()
        compact = compact_tool_payload(result.result)
        expected = {"play_until_at": cutoff, "current_play_until": {"source_message_id": create.message_id}}
        assert compact["table_availability_evidence"] == expected
        reply = AgentAction("确认已经登记", "completed", "散场时间还没定",
                            reply_to_user="这桌给你记上了，还差三个人，散场时间还没定。")
        from mahjong_agent_runtime.domains.delivered_game_offer import (
            own_seat_fact_for_private_reply, table_duration_facts_for_reply,
        )

        tool_evidence = [{**result.to_dict(), "result": compact}]
        own_seat = own_seat_fact_for_private_reply(store, create, [], tool_evidence, [])
        table_duration = table_duration_facts_for_reply(store, [], own_seat)
        assert table_duration == {"game_id": game.game_id, "planned_start_at": None,
                                  "agreed_duration_hours": None, "agreed_end_at": None}
        presented = build_reply_self_review_payload(
            message=create, action=reply, review_items=[{
                "recipient_id": "guest", "text": reply.reply_to_user, "table_duration_fit_evidence": table_duration,
            }],
            context_payload={"turn_tool_evidence": tool_evidence}, review_scope="reply_to_user",
        )
        assert presented["turn_tool_evidence"][0]["result"]["table_availability_evidence"] == expected
        assert any("把这个钟点说成全桌安排属于 unsupported_conclusion" in rule
                   for rule in presented["semantic_fidelity_contract"]["rules"])
    store._connection.close()


@pytest.mark.parametrize(("first_complete", "second_complete", "correction"), [
    (True, True, {"clock_role": "other"}),
    (True, True, {"clock_role": "departure_deadline"}),
    (True, True, {"clock_role": "play_until", "max_duration_hours": 3}),
    (True, False, {"clock_role": "play_until"}),
    (False, True, {"clock_role": "play_until"}),
    (True, True, TimeoutError("no response")),
])
def test_single_clock_repair_cannot_create_hard_or_unproven_terms(
    monkeypatch, first_complete, second_complete, correction,
):
    """旧引用不能替当前不相关的钟点作证，复判无权改硬时限、时长或其他条件。"""
    from mahjong_agent_runtime.domains import table_availability_authorization as module

    sent = SENT.replace(hour=19)
    earlier = sent - timedelta(minutes=2)
    store = InMemoryAgentStore()
    _activate(store, started=earlier)
    _persist(store, _incoming("我可以打到十点半", sent=earlier, message_id="prior-end"))
    message = _incoming("帮我找桌红中，十一点再告诉我结果", sent=sent)
    _persist(store, message)
    previous = _decision(2, clock_role="other", opening_window=None, supporting_customer_refs=[1, 2],
                         prior_play_until={"customer_ref": 1, "clock_ref": 1})
    client = ReviewClient([previous, correction])
    trace = InMemoryTraceRecorder()
    completeness = iter((first_complete, second_complete))
    monkeypatch.setattr(module, "model_response_source",
                        lambda *args, **kwargs: {"http_response_complete": next(completeness)})
    times = iter((10.0, 13.0, 14.0))
    monkeypatch.setattr(module, "monotonic", lambda: next(times))
    result = _check(store, client, message, trace)

    assert len(client.calls) == (2 if first_complete else 1)
    verified, = (event.content for event in trace.events if event.step == "table_availability_authorization_result")
    assert verified["attempt"] == 1
    if first_complete:
        assert client.calls[1][1]["timeout_seconds"] == 9.0
        assert any(event.step == "table_availability_authorization_repair_prompt" for event in trace.events)
        assert verified["current_clock_review"]["attempt"] == 2
    assert result == {key: value for key, value in previous.items() if key != "prior_play_until"}
    assert _check(store, client, message, trace, step=2) == result


@pytest.mark.parametrize(("text", "read_scope", "decision_scope", "budget_spent", "incomplete_minutes"), [
    ("无烟的川麻桌还有空位吗", None, "personal", False, False),
    ("红中十一点那桌还有空位吗", None, "specific_table", False, False),
    ("红中十一点那桌还有空位吗", "specific_table", "personal", False, False),
    ("老板这会儿帮我组红中，我七点前已经在你店里了", None, "personal", False, False),
    ("老板帮我找桌红中，我能打到十一点", None, "personal", True, False),
    ("老板帮我找桌红中，我能打到十一点零七八分", None, "personal", False, True),
])
def test_single_clock_repair_excludes_unqualified_observations_and_specific_table_reads(
    monkeypatch, text, read_scope, decision_scope, budget_spent, incomplete_minutes,
):
    """没有可用的本人钟点、独立原桌复核或超过本轮预算都不追加模型调用。"""
    from mahjong_agent_runtime.domains import table_availability_authorization as module

    sent = SENT.replace(hour=21)
    store = InMemoryAgentStore()
    _activate(store, started=sent)
    message = _incoming(text, sent=sent)
    _persist(store, message)
    provisional = _decision(clock_role="other", lookup_scope=decision_scope, opening_window=None, prior_play_until=None)
    client = ReviewClient([provisional])
    trace = InMemoryTraceRecorder()
    monkeypatch.setattr(module, "model_response_source", lambda *args, **kwargs: {"http_response_complete": True})
    times = iter((10.0, 22.0 if budget_spent else 12.0))
    monkeypatch.setattr(module, "monotonic", lambda: next(times))
    checked = check_table_availability(store, client, message, trace_id=message.message_id, step_index=1,
                                       timeout_seconds=12.0, trace_recorder=trace,
                                       recheck_lookup_scope=read_scope, review_named_smoke=True)
    if incomplete_minutes:
        assert checked is None and client.calls == []
    else:
        assert checked["clock_role"] == "other" and len(client.calls) == 1
    assert all(event.step != "table_availability_authorization_repair_prompt" for event in trace.events)


@pytest.mark.parametrize("hard_end", [True, False])
def test_current_flexible_end_projection_preserves_verified_agreed_duration(tmp_path, hard_end):
    """固定开场及约定时长按原值入库，硬离店成立时不投影为本人柔性时点。"""
    at = datetime.fromisoformat("2026-11-25T19:07:00+08:00")
    opening = "2026-11-25T19:30:00+08:00"
    end_text = "最晚晚上十一点得走" if hard_end else "我能打到晚上十一点"
    message = _incoming(f"帮我组一桌红中，2块3块都行，今晚七点半开，就打两个小时。{end_text}。", sent=at)
    decision = _decision(clock_role="other", has_fixed_opening_authority=True, opening_customer_ref=1,
        opening_window={"start_at": opening, "end_at": opening}, agreed_duration_hours=2,
        clock_roles=[{"clock_ref": 1, "role": "opening"},
                     {"clock_ref": 2, "role": "departure_deadline" if hard_end else "play_until"}])
    store = SQLiteAgentStore(tmp_path / "fixed-duration.sqlite3")
    reviewer = ReviewClient([decision])
    creation = ReviewClient([{"scope": "create", "customer_ref": 1, "shop_offer_ref": None}])
    service = ToolExecutionService(store, ToolGateway(store), InMemoryTraceRecorder(), table_availability_client=reviewer,
                                   creation_authorization_client=creation)
    requirement = {"game_type": "red_center_mahjong", "stake_range": {"min": 2, "max": 3},
                   "start_time_kind": "scheduled", "planned_start_at": opening, "duration_hours": 2}
    action = AgentAction("按顾客约定登记", "needs_tool", "保留约定时长", tool_calls=[ToolCall("create_game", {"requirement": requirement, "known_players": [{"customer_id": "guest", "display_name": "顾客"}]})])
    with using_clock(lambda: at):
        _activate(store, started=at)
        _persist(store, message)
        result = service.execute_tool_calls(action, message=message, trace_id=message.message_id, step_index=1,
            previous_step_tool_results=[], run_id="duration-kind", run_version=store.conversation_version("dm")).tool_results[0]
        assert result.called and result.allowed, result.error
        game = store.require_game(result.result["game"]["game_id"])
        assert game.requirement["duration_hours"] == 2
        assert game.planned_end_at.isoformat() == "2026-11-25T21:30:00+08:00"
        assert ("table_availability_evidence" not in result.result) == hard_end
    store._connection.close()


@pytest.mark.parametrize(("text", "source_change", "citation", "current_hard", "agreed_duration"), [
    ("那就按七点半开吧，最晚十点走", None, {"customer_ref": 1, "clock_ref": 1}, True, None),
    ("那就按七点半开吧，就打两个钟头", None, {"customer_ref": 1, "clock_ref": 1}, False, 2),
    ("今晚就算了，之前时间不用管", None, None, False, None),
    ("另一桌改成今晚七点半开", "new_task", {"customer_ref": 1, "clock_ref": 1}, False, None),
    ("那就按七点半开吧", "prior_day", {"customer_ref": 1, "clock_ref": 1}, False, None),
    ("那就按七点半开吧", None, {"customer_ref": 2, "clock_ref": 1}, False, None),
    ("那就按七点半开吧", None, {"customer_ref": 1, "clock_ref": 3}, False, None),
])
def test_prior_flexible_departure_yields_to_current_scope_or_replacement(text, source_change, citation,
                                                                 current_hard, agreed_duration):
    """日期和原话引用收窄继承，明确新条件及撤回继续按本轮原话核对。"""
    sent = SENT.replace(hour=19)
    earlier = sent - (timedelta(days=1, minutes=2) if source_change == "prior_day" else timedelta(minutes=2))
    store = InMemoryAgentStore()
    _activate(store, started=earlier)
    _persist(store, _incoming("能打到十点半 红中无烟", sent=earlier, message_id="prior-end"))
    if source_change == "new_task":
        _activate(store, started=sent, reset=True)
    message = _incoming(text, sent=sent)
    _persist(store, message)
    if citation is None:
        assert _check(store, ReviewClient([]), message) is None
        return
    current_ref = 1 if source_change == "new_task" else 2
    opening = "2026-11-26T19:30:00+08:00"
    specific = _decision(current_ref, clock_role="opening",
        opening_window={"start_at": opening, "end_at": opening}, has_fixed_opening_authority=True,
        opening_customer_ref=current_ref, supporting_customer_refs=list(range(1, current_ref + 1)),
        prior_play_until=citation, agreed_duration_hours=agreed_duration)
    if current_hard:
        specific["clock_role"] = "other"
        specific["clock_roles"] = [{"clock_ref": 1, "role": "opening"}, {"clock_ref": 2, "role": "departure_deadline"}]
    checked = _check(store, ReviewClient([specific]), message)
    assert checked is not None and "prior_play_until" not in checked
    if current_hard:
        assert checked["must_end_by"] == checked["play_until_at"] == "2026-11-26T22:00:00+08:00"
    else:
        assert "must_end_by" not in checked and "play_until_at" not in checked
    assert checked["agreed_duration_hours"] == agreed_duration


@pytest.mark.parametrize(("prior_text", "clock_ref", "expected"), [
    ("我八点到店", 1, None),
    ("我八点到店，能打到十点半", 1, None),
    ("我八点到店，能打到十点半", 2, "22:30"),
    ("最晚能打到十点半", 1, None),
    ("必须打到十点半", 1, None),
    ("只能打到十点半", 1, None),
    ("能打到十点半就得走", 1, None),
    ("我不能打到十点半", 1, None),
    ("最晚八点能到店，想玩到晚上十点半", 2, "22:30"),
    ("最晚八点能到店 想玩到晚上十点半", 2, "22:30"),
    ("我可以打到大概十点半左右", 1, "22:30"),
])
def test_prior_flexible_clock_must_belong_to_its_own_play_until_clause(prior_text, clock_ref, expected):
    """模型误引其它时间或硬边界时丢弃柔性引用，别句的限定词不能互相污染。"""
    sent = SENT.replace(hour=19)
    earlier = sent - timedelta(minutes=2)
    store = InMemoryAgentStore()
    _activate(store, started=earlier)
    _persist(store, _incoming(prior_text, sent=earlier, message_id="previous-source"))
    message = _incoming("那就按七点半开吧", sent=sent)
    _persist(store, message)
    opening = "2026-11-26T19:30:00+08:00"
    decision = _decision(2, clock_role="opening", opening_customer_ref=2,
        opening_window={"start_at": opening, "end_at": opening}, has_fixed_opening_authority=True,
        supporting_customer_refs=[1, 2], prior_play_until={"customer_ref": 1, "clock_ref": clock_ref})
    checked = _check(store, ReviewClient([decision]), message)

    assert checked["has_fixed_opening_authority"] is True and "must_end_by" not in checked
    if expected is None:
        assert "prior_play_until" not in checked and "play_until_at" not in checked
    else:
        assert checked["play_until_at"] == f"2026-11-26T{expected}:00+08:00"
        assert checked["prior_play_until"]["source_message_id"] == "previous-source"


def test_evening_arrival_can_disambiguate_same_date_departure_without_selecting_opening(tmp_path):
    """同句已核实晚间到店，查局保留离店限时和原档位，不授予约开场。"""
    at = datetime.fromisoformat("2026-11-26T09:09:30+08:00")
    message = _incoming("老板上午好，今天傍晚六点半以后我能到店，最多打到十点，"
                        "你帮我看看有没有无烟的川麻桌能搭一桌吗，底注2、3都行", sent=at)
    store = SQLiteAgentStore(tmp_path / "arrival-with-departure.sqlite3")
    stakes = {"min": 2, "max": 3}
    verification = _multi_decision("arrival_not_before", "departure_deadline", opening_dayparts=None,
                                   max_duration_hours=None, agreed_duration_hours=None)
    review = ReviewClient([verification | {"accepted_stake_range": stakes}])
    service = ToolExecutionService(store, ToolGateway(store), InMemoryTraceRecorder(), table_availability_client=review)
    _activate(store, started=at)
    with using_clock(lambda: at):
        _persist(store, message)
        games = {}
        for start, duration in (("18:00", 3), ("19:00", 3), ("20:00", 3)):
            game, _ = store.create_game(conversation_id=start, trace_id=start, requirement={"game_type": "sichuan_mahjong", "stake": 2, "smoke_preference": "no_smoking",
                             "planned_start_at": f"2026-11-26T{start}:00+08:00", "duration_hours": duration}, known_players=[{"display_name": "桌主", "customer_id": start}], registered_by_customer_id=start)
            games[start] = game.game_id
        floor, deadline = "2026-11-26T18:30:00+08:00", "2026-11-26T22:00:00+08:00"
        requirement = {"game_type": "sichuan_mahjong", "stake_range": stakes, "smoke_preference": "no_smoking",
                       "start_time_range": {"start_at": floor, "end_at": deadline}}
        rejected = _execute_scope_search(service, message, requirement, step=1)
        assert not rejected.called and not rejected.allowed
        assert f"must_end_by={deadline}" in rejected.error
        evidence = rejected.result["table_availability_evidence"]
        assert evidence["arrival_lookup_floor_at"] == floor
        assert evidence["must_end_by"] == evidence["play_until_at"] == deadline
        assert evidence["opening_window"] is None and evidence["has_fixed_opening_authority"] is False
        assert evidence["agreed_duration_hours"] is None and evidence["max_duration_hours"] is None
        lookup = _execute_scope_search(service, message, {**requirement, "must_end_by": deadline}, step=2)
    assert lookup.called and lookup.allowed and not lookup.error
    assert [row["game"]["game_id"] for row in lookup.result["matches"]] == [games["19:00"]]
    assert len(review.calls) == 1 and len(store.games) == 3 and not store.room_reservations
    store._connection.close()


@pytest.mark.parametrize(("text", "arrival_role", "deadline_role", "cutoff"), [
    ("今天傍晚六点半以后我能到，最多打到上午十点", "arrival_not_before", "departure_deadline", "26T10:00"),
    ("今天傍晚六点半以后我能到，最多打到十点 上午", "arrival_not_before", "departure_deadline", "26T10:00"),
    ("今天傍晚六点半以后我能到，最多打到十点 AM", "arrival_not_before", "departure_deadline", "26T10:00"),
    ("今天傍晚六点半以后我能到，最多打到09点30分", "arrival_not_before", "departure_deadline", "26T09:30"),
    ("傍晚六点半以后我能到，最多打到十点", "arrival_not_before", "departure_deadline", "26T10:00"),
    ("傍晚六点半以后我能到，最多打到十点，你今天开门吗", "arrival_not_before", "departure_deadline", "26T10:00"),
    ("2026-11-26傍晚六点半以后我能到，最多打到十点", "arrival_not_before", "departure_deadline", "26T22:00"),
    ("今天傍晚六点半以后我能到，最多打到次日十点", "arrival_not_before", "departure_deadline", "26T10:00"),
    ("今天傍晚六点半以后我能到，最多打到明天十点", "arrival_not_before", "departure_deadline", "27T10:00"),
    ("今天傍晚六点半以后我能到，想打到十点左右", "arrival_not_before", "play_until", None),
    ("今天傍晚六点半之前我能到，最多打到十点", "arrival_by", "departure_deadline", "26T10:00"),
    ("老板晚上好，今天我六点半以后能到，最多打到十点", "arrival_not_before", "departure_deadline", "26T10:00"),
    ("今天傍晚六点半以后我能到，最多打到一点", "arrival_not_before", "departure_deadline", "26T13:00"),
    ("我今晚七点左右到，必须在十点半前走，找个川麻桌", "arrival_estimate", "departure_deadline", "26T22:30"),
])
def test_arrival_scoped_departure_preserves_qualified_clocks_and_real_ambiguity(text, arrival_role, deadline_role, cutoff):
    """保留具体早晨、跨日日期、柔性时长和缺少限定的钟点作为独立边界。"""
    at = datetime.fromisoformat("2026-11-26T09:09:30+08:00")
    message = _incoming(text, sent=at)
    store = InMemoryAgentStore()
    _activate(store, started=at)
    _persist(store, message)
    decision = _check(store, ReviewClient([_multi_decision(arrival_role, deadline_role, opening_dayparts=None)]), message)

    expected = f"2026-11-{cutoff}:00+08:00" if cutoff is not None else None
    assert decision.get("must_end_by") == expected
    assert decision["opening_window"] is None and decision["has_fixed_opening_authority"] is False


@pytest.mark.parametrize(("local_hour", "text", "floor", "cutoff"), [
    (9, "老板 那桌杭麻0.5到1的 我七点能到 最多打到十点半 能搭一桌吗", "26T19:00", "26T22:30"),
    (6, "老板 那桌杭麻0.5到1的 我七点能到 最多打到十点半 能搭一桌吗", "26T07:00", "26T10:30"),
    (9, "我七点能到 最多打到上午十点半", "26T19:00", "26T10:30"),
    (9, "我七点能到 最多打到10:30", "26T19:00", "26T10:30"),
    (9, "我七点能到 最多打到明天十点半", None, "27T10:30"),
])
def test_bare_clock_pair_uses_only_same_day_compatible_departure(local_hour, text, floor, cutoff):
    """原话晚间消歧以本轮同日时序为界，不把真正的上午或次日离店改为晚上。"""
    at = datetime.fromisoformat(f"2026-11-26T{local_hour:02}:39:30+08:00")
    earlier = datetime.fromisoformat("2026-11-25T19:00:00+08:00")
    store = InMemoryAgentStore()
    _activate(store, started=earlier)
    _persist(store, _incoming("昨晚另外一桌八点能到，最晚打到十点", sent=earlier, message_id="prior-date"))
    message = _incoming(text, sent=at)
    _persist(store, message)
    client = ReviewClient([_multi_decision("arrival_not_before", "departure_deadline", opening_dayparts=None) | {
        "current_ref": 2, "supporting_customer_refs": [2],
    }])

    decision = _check(store, client, message)

    assert decision.get("arrival_lookup_floor_at") == (f"2026-11-{floor}:00+08:00" if floor else None)
    assert decision["must_end_by"] == f"2026-11-{cutoff}:00+08:00"
    assert decision["opening_window"] is None and decision["has_fixed_opening_authority"] is False


@pytest.mark.parametrize(("text", "role", "floor", "game_type", "stakes", "explicit_evening"), [
    ("老板好，晚上六点半后有空，想打四川麻将，2到3元底，无烟的，能搭一桌吗？",
     "arrival_not_before", "18:30", "sichuan_mahjong", {"min": 2, "max": 3}, True),
    ("老板好 看板上红中那桌烟况待定 我今晚七点半能到 想打杭麻 有没有0.5档或1档的杭麻桌",
     "arrival_estimate", "19:30", "hangzhou_mahjong", {"min": 0.5, "max": 1}, True),
    ("老板晚上好，杭麻0.5档或1档有吗，我七点半能到",
     "arrival_estimate", "19:30", "hangzhou_mahjong", {"min": 0.5, "max": 1}, False),
])
def test_personal_evening_request_can_read_matching_stock_after_midnight(text, role, floor, game_type, stakes,
                                                                  explicit_evening, tmp_path):
    """复现两条滚动原话和问候对照，只有独立核实为晚间查局才能查次日清晨。"""
    at = SENT.replace(minute=9, second=30)
    store = SQLiteAgentStore(tmp_path / "overnight-personal.sqlite3")
    message = _incoming(text, sent=at)
    dayparts = {"date": at.date().isoformat(), "parts": ["evening"], "source_ref": 1} if explicit_evening else None
    review = ReviewClient([_decision(clock_role=role, opening_window=None, opening_dayparts=dayparts,
                                    accepted_stake_range=stakes)])
    service = ToolExecutionService(store=store, tool_gateway=ToolGateway(store), trace_recorder=InMemoryTraceRecorder(),
                                   table_availability_client=review)
    with using_clock(lambda: at):
        _activate(store, started=at)
        _persist(store, message)
        games = {}
        for host, starts in (("night", "2026-11-26T20:00:00+08:00"), ("after-midnight", "2026-11-27T00:30:00+08:00")):
            game, _ = store.create_game(conversation_id=host, trace_id=host, requirement={
                    "game_type": game_type, "stake": stakes["max"], "planned_start_at": starts,
                }, known_players=[{"display_name": "桌主", "customer_id": host}], registered_by_customer_id=host)
            games[host] = game.game_id

        def query(end, step):
            tool = ToolCall("search_current_games", {"lookup_scope": "personal", "include_nearby": False, "requirement": {
                "game_type": game_type, "stake_range": stakes, "start_time_range": {
                    "start_at": f"2026-11-26T{floor}:00+08:00", "end_at": end,
                },
            }})
            action = AgentAction(goal="找合适的现成桌", objective_status="needs_tool", reasoning_summary="查现成桌",
                                 tool_calls=[tool])
            return service.execute_tool_calls(action, message=message, trace_id=message.message_id, step_index=step,
                previous_step_tool_results=[], run_id="personal-evening", run_version=store.conversation_version("dm")).tool_results[0]

        overnight = query("2026-11-27T06:00:00+08:00", 1)
        if explicit_evening:
            assert overnight.called and overnight.allowed
            assert {option["game"]["game_id"] for option in overnight.result["matches"]} == set(games.values())
        else:
            assert not overnight.called and not overnight.allowed and "2026-11-26T23:59:59.999999+08:00" in overnight.error
            same_day = query("2026-11-26T23:59:59+08:00", 2)
            assert same_day.called and same_day.allowed
            assert {option["game"]["game_id"] for option in same_day.result["matches"]} == {games["night"]}

    assert len(review.calls) == 1 and len(store.games) == 2 and not store.room_reservations
    store._connection.close()


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_han_minutes_keep_the_exact_arrival_lookup_boundary(backend, tmp_path):
    """实际工具保留本人来话的分钟，过滤更早的桌并拒绝可能提前开场的建局。"""
    at = SENT.replace(hour=19, minute=30)
    store = SQLiteAgentStore(tmp_path / "han-minutes.sqlite3") if backend == "sqlite" else InMemoryAgentStore()
    message = _incoming("老板现在有一块底的无烟桌吗？我七点四十一能到，没现成的就帮我凑一桌", sent=at)
    review = ReviewClient([_decision(clock_role="arrival_estimate", opening_window=None,
                                     accepted_stake_range={"min": 1, "max": 1})])
    authorization = ReviewClient([{"scope": "create", "customer_ref": 1, "shop_offer_ref": None}])
    service = ToolExecutionService(store=store, tool_gateway=ToolGateway(store), trace_recorder=InMemoryTraceRecorder(),
                                   table_availability_client=review, creation_authorization_client=authorization)
    games = {}
    with using_clock(lambda: at):
        _activate(store, started=at)
        _persist(store, message)
        for opening in ("19:40", "19:45"):
            host = f"host-{opening}"
            games[opening], _ = store.create_game(conversation_id=host, trace_id=host, requirement={
                    "smoke_preference": "no_smoking", "stake": "1", "planned_start_at": f"2026-11-26T{opening}:00+08:00",
                }, known_players=[{"display_name": "桌主", "customer_id": host}], registered_by_customer_id=host)

        def submit(tool, step):
            action = AgentAction(goal="帮顾客找一桌能赶上的无烟桌", objective_status="needs_tool", reasoning_summary="核对条件",
                                 tool_calls=[tool])
            return service.execute_tool_calls(action, message=message, trace_id=message.message_id,
                previous_step_tool_results=[], step_index=step, run_id="han-minutes",
                run_version=store.conversation_version(message.conversation_id)).tool_results[0]

        def query(start):
            return ToolCall("search_current_games", {"requirement": {"smoke_preference": "no_smoking", "stake": "1", "start_time_range": {
                "start_at": f"2026-11-26T{start}:00+08:00", "end_at": "2026-11-26T23:59:00+08:00",
            }}, "lookup_scope": "personal", "include_nearby": False})

        wrong = submit(query("19:00"), 1)
        assert not wrong.allowed and not wrong.called and "19:41:00+08:00" in wrong.error
        result = submit(query("19:41"), 2)
        too_early = submit(ToolCall("create_game", {"requirement": {"start_time_kind": "asap_when_full", "smoke_preference": "no_smoking", "stake": "1",
                            "extra_constraints": ["19:41 到"]}, "known_players": [{"customer_id": "guest", "display_name": "顾客"}]}), 3)
        assert not too_early.called and not too_early.allowed and "人齐开" in too_early.error
        assert too_early.result["table_availability_evidence"]["arrival_lookup_floor_at"] == "2026-11-26T19:41:00+08:00"

    assert result.allowed and result.called and result.error is None
    assert {row["game"]["game_id"] for row in result.result["matches"]} == {games["19:45"].game_id}
    assert set(store.games) == {game.game_id for game in games.values()} and not store.room_reservations
    assert not authorization.calls and len(review.calls) == 1
    if backend == "sqlite":
        store._connection.close()


@pytest.mark.parametrize("qualifier", ["前后", "左右", ""])
def test_personal_approximate_opening_reads_actual_band_without_selecting_a_start(tmp_path, qualifier):
    """V4 原话能查九点前后的真实桌，保留三小时硬上限和真正固定钟点的对照。"""
    at = datetime.fromisoformat("2026-11-25T19:00:00+08:00")
    center = "2026-11-25T21:00:00+08:00"
    actual_range = {"start_at": "2026-11-25T20:30:00+08:00", "end_at": "2026-11-25T21:30:00+08:00"}
    store = SQLiteAgentStore(tmp_path / "opening-approximation.sqlite3")
    message = _incoming(f"老板好 想问今晚9点{qualifier}有没有无烟的杭州麻将 底注2到3 我最多打三个钟 能搭一桌吗", sent=at)
    client = ReviewClient([_decision(clock_role="opening", clock_roles=None, max_duration_hours=3,
        agreed_duration_hours=None, opening_window={"start_at": center, "end_at": center},
        opening_dayparts=None, opening_customer_ref=None)])
    trace = InMemoryTraceRecorder()
    service = ToolExecutionService(store=store, tool_gateway=ToolGateway(store), trace_recorder=trace,
                                   table_availability_client=client)
    condition = {"game_type": "hangzhou_mahjong", "smoke_preference": "no_smoking"}

    def submit(name, arguments, step):
        action = AgentAction(goal="给顾客查今晚现成桌", objective_status="needs_tool", reasoning_summary="核实可打时段",
                             tool_calls=[ToolCall(name, arguments)])
        return service.execute_tool_calls(action, message=message, trace_id=message.message_id,
            previous_step_tool_results=[], step_index=step, run_id="around-opening",
            run_version=store.conversation_version(message.conversation_id)).tool_results[0]

    def read(window, step, *, cap=3, nearby=False):
        requirement = {**condition, "stake_range": {"min": 2, "max": 3}, "start_time_range": window}
        if cap is not None:
            requirement["max_duration_hours"] = cap
        return submit("search_current_games", {"lookup_scope": "personal", "requirement": requirement,
                                              "include_nearby": nearby}, step)

    with using_clock(lambda: at):
        _activate(store, started=at)
        _persist(store, message)
        games = {}
        for opening, hours in (("20:15", 2), ("20:35", 3), ("20:55", 2), ("21:00", 3), ("21:08", 3),
                               ("21:10", 4), ("21:25", 2), ("22:00", 2)):
            host = f"around-{opening}"
            game, _ = store.create_game(conversation_id=host, requirement={**condition, "stake": "2", "duration_hours": hours,
                    "planned_start_at": f"2026-11-25T{opening}:00+08:00"}, trace_id=host, known_players=[{"display_name": host, "customer_id": host}], registered_by_customer_id=host)
            games[opening] = game.game_id

        assert "最多可打时长" in read(actual_range, 1, cap=None).error
        result = read(actual_range, 2)
        assert result.called is bool(qualifier)
        if qualifier:
            assert result.result["requirement"]["start_time_range"] == actual_range
            expected = {games[at] for at in ("20:35", "20:55", "21:00", "21:08", "21:25")}
            matches = result.result["matches"]
            assert {row["game"]["game_id"] for row in matches} == expected
            flagged = expected - {games["21:00"]}
            semantics = result.result["customer_reply_contract"]["search_result_semantics"]
            assert semantics["actionable_match_count"] == 1
            assert semantics["timing_confirmation_required_count"] == len(flagged)
            assert semantics["returned_game_count"] == len(expected)
            compact = compact_tool_payload(result.result)
            assert {row["game"]["game_id"] for row in compact["matches"] if row.get("requires_timing_confirmation")} == flagged
            review_action = AgentAction(goal="介绍实际开场", objective_status="waiting_user", reasoning_summary="等顾客确认")
            presented = build_reply_self_review_payload(message=message, action=review_action, review_items=[],
                context_payload={"turn_tool_evidence": [result.to_dict()]}, review_scope="reply_to_user")
            timing = presented["semantic_fidelity_contract"]["game_availability_evidence"]["latest_search"]
            assert {row["game_id"] for row in timing["options_requiring_timing_confirmation"]} == flagged
            point = read({"start_at": center, "end_at": center}, 3, nearby=True)
            assert {row["game"]["game_id"] for row in point.result["nearby_options"]} == {games["20:55"], games["21:08"]}
            assert "包含该中心" in read({"start_at": center, "end_at": center}, 4).error
            assert "包含该中心" in read({"start_at": "2026-11-25T20:00:00+08:00",
                                         "end_at": "2026-11-25T20:45:00+08:00"}, 5).error
            assert "范围保持" in read({"start_at": "2026-11-25T20:30:00+08:00",
                                      "end_at": "2026-11-26T07:00:00+08:00"}, 6).error
            for step, opening in enumerate(({"planned_start_at": center}, {"start_time_kind": "asap_when_full"}), 7):
                create = submit("create_game", {"requirement": {**condition, "stake_range": {"min": 2, "max": 3}, "max_duration_hours": 3,
                                    **opening}, "known_players": [{"customer_id": "guest", "display_name": "顾客"}]}, step)
                assert not create.allowed and not create.called and "近似开场" in create.error
                assert create.result["table_availability_evidence"]["opening_window"] is None
        else:
            assert "按核实的时段" in result.error
            exact = read({"start_at": center, "end_at": center}, 3)
            assert [row["game"]["game_id"] for row in exact.result["matches"]] == [games["21:00"]]
            assert not exact.result["matches"][0].get("requires_timing_confirmation")

    assert set(store.games) == set(games.values()) and not store.room_reservations and len(client.calls) == 1
    store._connection.close()


@pytest.mark.parametrize("hours,option_kind", [(2, "matches"), (None, "alternatives")])
def test_only_off_center_inventory_is_a_timing_decision_in_review_and_offer(hours, option_kind):
    """真正查到的单桌仍可介绍，时长待核实的备选也保留时间待确认标记。"""
    at = datetime.fromisoformat("2026-11-25T19:00:00+08:00")
    store = InMemoryAgentStore()
    message = _incoming("九点前后最多打三个钟，有局吗？", sent=at)
    action = AgentAction(goal="介绍可选牌局", objective_status="waiting_user", reasoning_summary="问顾客是否赶得上")
    opening = "2026-11-25T21:25:00+08:00"
    requirements = {"stake": "2", "game_type": "hangzhou_mahjong"}
    timing = {"nearby_opening_search": {"center_at": "2026-11-25T21:00:00+08:00",
        "period_start_at": "2026-11-25T18:00:00+08:00", "period_end_at": "2026-11-26T05:59:59.999999+08:00"}}
    with using_clock(lambda: at):
        game, _ = store.create_game(conversation_id="host", trace_id="table", requirement={**requirements,
                "planned_start_at": opening, **({"duration_hours": hours} if hours is not None else {})}, known_players=[{"display_name": "桌主", "customer_id": "host"}], registered_by_customer_id="host")
        call = ToolCall("search_current_games", {"lookup_scope": "personal", "include_nearby": False,
            "requirement": {**requirements, "max_duration_hours": 3, "start_time_range": {
                "start_at": "2026-11-25T20:30:00+08:00", "end_at": "2026-11-25T21:30:00+08:00",
            }}})
        raw = ToolGateway(store).execute(call, trace_id="read", conversation_id="dm", sender_id="guest",
                                         sender_name="顾客", step_index=1, source_message_id=message.message_id)
        ordinary = raw.result["customer_reply_contract"]["search_result_semantics"]
        assert "timing_confirmation_required_count" not in ordinary
        if hours:
            assert ordinary["status"] == "actionable_matches" and ordinary["actionable_match_count"] == 1
            assert game_offer_for_review(store, message, action, [raw.to_dict()])["game_id"] == game.game_id

        verified = apply_approximate_opening_search_evidence(raw, timing)
        decision = verified.result["customer_reply_contract"]["search_result_semantics"]
        assert decision["status"] == "decision_required_alternatives" and decision["actionable_match_count"] == 0
        assert decision["timing_confirmation_required_count"] == decision["returned_game_count"] == 1
        compact = compact_tool_payload(verified.result)
        candidate, = compact[option_kind]
        assert candidate["game"]["game_id"] == game.game_id and candidate["requires_timing_confirmation"] is True
        if hours is None:
            assert candidate["match_kind"] == "duration_confirmation_required"
        assert game_offer_for_review(store, message, action, [{**verified.to_dict(), "result": compact}]) is None
        context = {"turn_tool_evidence": [{**verified.to_dict(), "result": compact}]}
        items = build_reply_self_review_payload(message=message, action=action, review_items=[], context_payload=context,
                                               review_scope="reply_to_user")
        latest = items["semantic_fidelity_contract"]["game_availability_evidence"]["latest_search"]
        assert latest["options_requiring_timing_confirmation"] == [{"game_id": game.game_id, "planned_start_at": opening}]
        assert "submitted_filters_without_results" not in latest


@pytest.mark.parametrize("case", ["unspecified", "cap", "agreed"])
def test_v5_room_window_does_not_become_a_customer_agreed_duration(tmp_path, case):
    """同一房态可支持内部排期，向另一顾客介绍时长须经独立约定核实。"""
    at = datetime.fromisoformat("2026-11-26T11:57:30+08:00")
    opening, default_end = "2026-11-26T20:00:00+08:00", "2026-11-27T00:00:00+08:00"
    text = "老板 就按今晚20点开吧 杭州麻将 底注1到3都行 帮我组一桌"
    cap = 3 if case == "cap" else None
    agreed = 4 if case == "agreed" else None
    if cap:
        text += "。我最多只能打三个小时。"
    if agreed:
        text += "。就打四个小时。"
    host = _incoming(text, sent=at, message_id="host-confirmation")
    guest = UserMessage("guest-dm", "buyer", "另一位顾客", "老板好 八点那桌有杭麻吗 1元底",
                        message_id="other-customer", sent_at=at)
    verify = _decision(lookup_scope="personal", clock_role="opening", opening_customer_ref=1,
                       opening_window={"start_at": opening, "end_at": opening}, has_fixed_opening_authority=True,
                       accepted_stake_range={"min": 1, "max": 3}, max_duration_hours=cap, agreed_duration_hours=agreed)
    verifier, creation = ReviewClient([verify]), ReviewClient([{"scope": "create", "customer_ref": 1, "shop_offer_ref": None}])
    store = SQLiteAgentStore(tmp_path / "v5-0437-duration.sqlite3")
    gateway, trace = ToolGateway(store), InMemoryTraceRecorder()
    service = ToolExecutionService(store, gateway, trace, table_availability_client=verifier,
                                   creation_authorization_client=creation)
    terms = {"game_type": "hangzhou_mahjong", "stake_range": {"min": 1, "max": 3},
             "planned_start_at": opening, "start_time_kind": "scheduled"}
    if cap:
        terms["max_duration_hours"] = cap

    def submit(call, step, previous=()):
        action = AgentAction("按已确认的开场组局", "needs_tool", "核对房态和顾客约定", tool_calls=[call])
        return service.execute_tool_calls(action, message=host, trace_id=host.message_id,
            previous_step_tool_results=list(previous), step_index=step, run_id="v5-0437-opaque-duration",
            run_version=store.conversation_version(host.conversation_id)).tool_results[0]

    def create(extra, step, previous):
        return submit(ToolCall("create_game", {"requirement": terms | extra, "known_players": [{"customer_id": host.sender_id, "display_name": host.sender_name}]}, call_id=f"write-{step}"), step, previous)

    with using_clock(lambda: at):
        store.configure_rooms(["room-a", "room-b", "room-c"])
        _activate(store, started=at)
        _persist(store, host)
        room = submit(ToolCall("check_room_availability", {"start_at": opening, "end_at": default_end}), 1)
        assert room.called and room.allowed and room.result["available_count"] == 3
        assert room.result["end_at"] == default_end

        wrong = 5 if agreed else cap or 4
        for step, extra in enumerate(({"duration_hours": wrong}, {"duration": wrong},
                                      {"duration_hours": agreed, "duration": wrong}, {"duration_kind": "fixed"}), 2):
            rejected = create(extra, step, [room])
            assert not rejected.called and not rejected.allowed and "本次未建局" in rejected.error
            assert ("约定的 duration_hours=4" if agreed else "顾客还没约定固定时长") in rejected.error
        assert not store.games and not creation.calls

        built = create({"duration_kind": "fixed", "duration": 4} if agreed else {}, 6, [room])
        assert built.called and built.allowed and len(creation.calls) == 1
        game = store.require_game(built.result["game"]["game_id"])
        planned_end = "2026-11-26T23:00:00+08:00" if cap else (default_end if agreed else "2026-11-27T01:00:00+08:00")
        assert game.planned_end_at.isoformat() == planned_end
        if not agreed:
            assert "duration" not in game.requirement and "duration_hours" not in game.requirement
        checked = gateway.execute(ToolCall("search_current_games", {"lookup_scope": "personal", "requirement": {
            "game_type": "hangzhou_mahjong", "stake": 1}}), trace_id="guest-search", conversation_id=guest.conversation_id,
            sender_id=guest.sender_id, sender_name=guest.sender_name, step_index=1, source_message_id=guest.message_id)
        assert checked.called and checked.allowed
        public, = compact_tool_payload(checked.result)["matches"]
        assert public["game"]["game_id"] == game.game_id
        assert public["game"].get("planned_end_at") == (planned_end if agreed else None)
        proof = table_duration_facts_for_reply(
            store, seat_facts_for_reply(store, guest, [checked.to_dict()], trace_id="guest-search"),
        )
        assert proof["agreed_duration_hours"] == agreed
        assert proof["agreed_end_at"] == (planned_end if agreed else None)

    assert len(verifier.calls) == 1 and not store.room_reservations
    store._connection.close()


@pytest.mark.parametrize("case,start", [
    ("archived", "19:30"), ("arrival_only", "18:00"), ("two_opening_bounds", "18:00"),
])
def test_v6_0178_directional_opening_preserves_a_separate_arrival_by_without_creating(tmp_path, case, start):
    """真实「以后」限定查询下界，晚到上界与多钟点歧义不被写成固定开场。"""
    at = datetime.fromisoformat("2026-11-26T11:55:00+08:00")
    evening = {"date": "2026-11-26", "parts": ["evening"], "source_ref": 5}
    broad_end, arrive_by = "2026-11-27T06:00:00+08:00", "2026-11-26T20:00:00+08:00"
    archive = "老板 八点前能到 路上有点堵 我和朋友两个人 打四川麻将 七点半以后0.5无烟 按这个组就行"
    texts = {
        "archived": (archive, "arrival_by", "opening"),
        "arrival_only": ("老板 八点前能到 路上有点堵 我和朋友两个人 打四川麻将 晚上0.5无烟 按这个组就行", "arrival_by"),
        "two_opening_bounds": (archive + " 或者九点以后也行", "arrival_by", "opening", "opening"),
    }
    current, *roles = texts[case]
    verification = _decision(5, lookup_scope="personal", clock_role=roles[0] if len(roles) == 1 else "other",
        clock_roles=[{"clock_ref": index, "role": role} for index, role in enumerate(roles, 1)] if len(roles) > 1 else None,
        opening_window=None, opening_dayparts=evening, accepted_stake_range={"min": 0.5, "max": 0.5},
        opening_customer_ref=None, supporting_customer_refs=[1, 3, 5])
    reviewer, trace = ReviewClient([verification]), InMemoryTraceRecorder()
    store = SQLiteAgentStore(tmp_path / "v6-0178-two-clocks.sqlite3")
    service = ToolExecutionService(store, ToolGateway(store), trace, table_availability_client=reviewer)
    message = _incoming(current, sent=at)
    terms = {"game_type": "sichuan_mahjong", "smoke_preference": "no_smoking", "stake": 0.5}
    party = {"contact_id": message.sender_id, "contact_name": message.sender_name, "seat_count": 2}

    def submit(call, step):
        action = AgentAction("按本人约束查现成局", "needs_tool", "保留两人及开场条件", tool_calls=[call])
        return service.execute_tool_calls(action, message=message, trace_id=message.message_id,
            previous_step_tool_results=[], step_index=step, run_id="v6-0178-bound",
            run_version=store.conversation_version(message.conversation_id)).tool_results[0]

    def search(bottom, step):
        return submit(ToolCall("search_current_games", {"lookup_scope": "personal", "include_nearby": False,
            "requirement": terms | {"requesting_party": party, "start_time_range": {
                "start_at": f"2026-11-26T{bottom}:00+08:00", "end_at": broad_end}},
        }, call_id=f"search-{step}"), step)

    with using_clock(lambda: at):
        _activate(store, started=at)
        history_time = "晚上" if case == "arrival_only" else "晚上七点半以后"
        _persist(store, _incoming(f"老板 {history_time}还有0.5无烟的桌吗", sent=at, message_id="prior-search"))
        store.append_assistant_turn("dm", "现在没有能搭的0.5无烟桌诶，要不我帮你组一桌？", "shop",
                                    metadata={"delivery_status": "delivered"})
        _persist(store, _incoming(f"行 帮我组一桌吧 {history_time} 0.5无烟 我带朋友一起 先留位",
                                  sent=at, message_id="prior-delegation"))
        store.append_assistant_turn("dm", "你和朋友一共几个人？打杭麻还是红中？我好按这个给你组一桌。", "shop",
                                    metadata={"delivery_status": "delivered"})
        _persist(store, message)

        games = {}
        for opening, known in (("2026-11-26T18:50:00+08:00", []), ("2026-11-26T19:45:00+08:00", []),
                ("2026-11-26T20:00:00+08:00", [{"customer_id": "one"}, {"customer_id": "two"}]),
                ("2026-11-27T00:15:00+08:00", [])):
            game, _ = store.create_game(conversation_id=opening, requirement=terms | {"planned_start_at": opening, "start_time_kind": "scheduled"}, trace_id="seed-" + opening, known_players=[{"customer_id": opening, "display_name": "牌友"}, *(known)], registered_by_customer_id=opening)
            games[opening] = game.game_id

        rejected = search("20:00", 1)
        assert not rejected.called and f"T{start}:00+08:00" in rejected.error
        proof = rejected.result["table_availability_evidence"]
        assert proof["arrival_by_at"] == arrive_by and proof["has_fixed_opening_authority"] is False
        assert proof["opening_window"] == {"start_at": f"2026-11-26T{start}:00+08:00", "end_at": broad_end}
        result = search(start, 2)
        assert result.called and result.allowed and result.result["requirement"]["requesting_party"]["seat_count"] == 2
        expected_openings = {"2026-11-26T19:45:00+08:00", "2026-11-27T00:15:00+08:00"}
        if case != "archived":
            expected_openings.add("2026-11-26T18:50:00+08:00")
        assert {row["game"]["game_id"] for row in result.result["matches"]} == {games[key] for key in expected_openings}

        for step, timing in enumerate((
            {"start_time_kind": "scheduled", "planned_start_at": "2026-11-26T19:30:00+08:00"},
            {"start_time_kind": "asap_when_full"},
        ), 3):
            write = submit(ToolCall("create_game", {"requesting_party": party, "requirement": terms | timing, "known_players": [{"customer_id": "guest", "display_name": "顾客"}]}, call_id=f"write-{step}"), step)
            assert not write.called and not write.allowed
            assert "table_availability_evidence" in write.result, write.error
            assert write.result["table_availability_evidence"]["has_fixed_opening_authority"] is False
        assert set(store.games) == set(games.values()) and not store.room_reservations
    assert len(reviewer.calls) == 1
    store._connection.close()


@pytest.mark.parametrize("evening_evidence", ["uncited", "cited_tonight", "greeting_only"])
def test_v5_0405_keeps_approximate_opening_center_and_hard_arrival_floor(tmp_path, evening_evidence):
    """实际 V5 两个钟点分开核验，只有确有同目标晚间原话并被引用时才允许跨日。"""
    at = datetime.fromisoformat("2026-11-25T19:00:00+08:00")
    arrival = "2026-11-25T19:41:00+08:00"
    center = "2026-11-25T19:50:00+08:00"
    night = "2026-11-26T06:00:00+08:00"
    store = SQLiteAgentStore(tmp_path / "rolling-0405-two-clocks.sqlite3")
    prior = _incoming("老板晚上好 想问下今晚还有局能搭一桌吗 无烟的 档位2到3 我大概八点前能到",
                      sent=at, message_id="0405-lookup")
    if evening_evidence == "greeting_only":
        prior = replace(prior, text=prior.text.replace("今晚", ""))
    message = _incoming("老板我这边现在最早也要七点四十一才能到 要是组局时间能往七点五十左右挪一下的话 "
                        "无烟2到3档我就能打 大概能打三个小时 你看能行吗", sent=at)
    cited = evening_evidence != "uncited"
    raw = _decision(3, clock_role="other", clock_roles=[{"clock_ref": 1, "role": "arrival_not_before"},
                                                       {"clock_ref": 2, "role": "opening"}],
                    opening_window=None, agreed_duration_hours=None, max_duration_hours=3,
                    opening_customer_ref=None, supporting_customer_refs=[1, 3] if cited else [3],
                    opening_dayparts={"date": "2026-11-25", "parts": ["evening"], "source_ref": 1} if cited else None)
    review = ReviewClient([raw])
    trace = InMemoryTraceRecorder()
    service = ToolExecutionService(store, ToolGateway(store), trace, table_availability_client=review)
    terms = {"game_type": "hangzhou_mahjong", "stake_range": {"min": 2, "max": 3}, "smoke_preference": "no_smoking"}

    def run_tool(name, arguments, step):
        action = AgentAction(goal="查实际能赶上的桌", objective_status="needs_tool", reasoning_summary="核实开场和到店",
                             tool_calls=[ToolCall(name, arguments)])
        return service.execute_tool_calls(action, message=message, trace_id=message.message_id,
            previous_step_tool_results=[], step_index=step, run_id="rolling-0405-two-clocks",
            run_version=store.conversation_version("dm")).tool_results[0]

    def read(step, start, end, *, nearby=False, extra=None):
        return run_tool("search_current_games", {"lookup_scope": "personal", "include_nearby": nearby,
            "requirement": terms | {"start_time_range": {"start_at": start, "end_at": end}} | (extra or {})}, step)

    with using_clock(lambda: at):
        _activate(store, started=at)
        _persist(store, prior)
        store.append_assistant_turn("dm", "今晚这会儿没有能搭的无烟2-3档桌诶，要不我帮你组一桌？", "offer",
                                   metadata={"delivery_status": "delivered"})
        _persist(store, message)
        too_early = "2026-11-25T19:40:00+08:00"
        later = "2026-11-25T19:57:00+08:00"
        overnight = "2026-11-26T00:10:00+08:00"
        games = {}
        for index, opening in enumerate((too_early, center, later, overnight)):
            host = f"0405-table-{index}"
            game, _ = store.create_game(conversation_id=host, trace_id=host, requirement=terms | {"planned_start_at": opening, "duration_hours": 3}, known_players=[{"display_name": host, "customer_id": host}], registered_by_customer_id=host)
            games[opening] = game.game_id

        end = "2026-11-25T20:05:00+08:00"
        approximation = read(1, arrival, end, extra={"duration_hours": 3})
        assert not approximation.called and "大致打牌时长" in approximation.error
        evidence = approximation.result["table_availability_evidence"]
        assert evidence["nearby_opening_search"]["center_at"] == center
        assert evidence["arrival_lookup_floor_at"] == arrival and evidence["opening_window"] is None
        assert evidence["agreed_duration_hours"] is None and evidence["max_duration_hours"] is None
        assert not evidence["has_fixed_opening_authority"]
        before = read(2, too_early, end)
        assert not before.called and arrival in before.error
        result = read(3, arrival, end)
        assert result.called and result.allowed
        assert result.result["requirement"]["start_time_range"] == {"start_at": arrival, "end_at": end}
        assert {row["game"]["game_id"] for row in result.result["matches"]} == {games[center], games[later]}
        neighbor, = read(4, center, center, nearby=True).result["nearby_options"]
        assert neighbor["game"]["game_id"] == games[later] and neighbor["requires_timing_confirmation"]

        next_morning = read(5, arrival, night)
        if evening_evidence == "cited_tonight":
            assert next_morning.called and next_morning.allowed
            assert {row["game"]["game_id"] for row in next_morning.result["matches"]} == {
                games[center], games[later], games[overnight],
            }
            proof, = [event.content["input"] for event in trace.get_trace(message.message_id)
                      if event.step == "table_availability_authorization_prompt"]
            cited_source, = [row for row in proof["conversation"] if row["ref"] == evidence["opening_dayparts"]["source_ref"]]
            assert cited_source["speaker"] == "customer" and cited_source["text"] == prior.text
        else:
            assert not next_morning.called and "23:59:59.999999" in next_morning.error
        for step, opening in enumerate(({"planned_start_at": center}, {"start_time_kind": "asap_when_full"}), 6):
            create = run_tool("create_game", {"requirement": terms | opening, "known_players": [{"customer_id": "guest", "display_name": "顾客"}]}, step)
            assert not create.called and not create.allowed and "近似开场" in create.error
        assert set(store.games) == set(games.values()) and not store.room_reservations and len(review.calls) == 1
    store._connection.close()


def test_approximate_han_minutes_allow_a_read_without_authorizing_creation():
    """近似到店允许查桌。分钟没有核实依据时，不能借无精确词面跳过建桌核对。"""
    at = SENT.replace(hour=18, minute=55)
    store = InMemoryAgentStore()
    message = _incoming("一块底的还有位吗？我七点十几分能到，没现成的帮我凑一桌", sent=at)
    review = ReviewClient([])
    authorization = ReviewClient([{"scope": "create", "customer_ref": 1, "shop_offer_ref": None}])
    service = ToolExecutionService(store=store, tool_gateway=ToolGateway(store), trace_recorder=InMemoryTraceRecorder(),
                                   table_availability_client=review, creation_authorization_client=authorization)

    def submit(tool, step):
        action = AgentAction(goal="核对能赶上的桌", objective_status="needs_tool", reasoning_summary="核对时间",
                             tool_calls=[tool])
        return service.execute_tool_calls(action, message=message, trace_id=message.message_id,
            previous_step_tool_results=[], step_index=step, run_id="approximate-minutes",
            run_version=store.conversation_version(message.conversation_id)).tool_results[0]

    with using_clock(lambda: at):
        _activate(store, started=at)
        _persist(store, message)
        search = submit(ToolCall("search_current_games", {"requirement": {"stake": "1"}, "lookup_scope": "personal"}), 1)
        create = submit(ToolCall("create_game", {"requirement": {"start_time_kind": "asap_when_full", "stake": "1"}, "known_players": [{"customer_id": "guest", "display_name": "顾客"}]}), 2)

    assert search.allowed and search.called
    assert not create.allowed and not create.called and "钟点用途尚未核实" in create.error
    assert create.result["table_availability_evidence"] is None
    assert not review.calls and not authorization.calls and not store.games


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_evening_search_separates_earlier_nearby_and_excludes_explicit_duration_conflict(backend, tmp_path):
    """真实查局前先核对到店用途与时长，近时备选不混入可直接匹配的牌局。"""
    at = SENT.replace(hour=11)
    store = SQLiteAgentStore(tmp_path / "evening.sqlite3") if backend == "sqlite" else InMemoryAgentStore()
    message = _incoming("老板好 帮我凑一桌吧 杭州麻将1到3块底 我七点一刻左右能到 最多打三小时", sent=at)
    stakes = {"min": 1, "max": 3}
    decision = _decision(clock_role="arrival_estimate", opening_window=None, accepted_stake_range=stakes,
                         max_duration_hours=3)
    client, trace = ReviewClient([decision]), InMemoryTraceRecorder()
    service = ToolExecutionService(store=store, tool_gateway=ToolGateway(store), trace_recorder=trace,
                                   table_availability_client=client)
    games = {}
    with using_clock(lambda: at):
        _activate(store, started=at)
        _persist(store, message)
        for opening, hours in (("18:00", 2), ("19:08", 2.5), ("19:30", 3), ("19:45", 4), ("20:20", 2)):
            host = f"host-{opening}"
            game, _ = store.create_game(conversation_id=host, requirement={"game_type": "hangzhou_mahjong", "stake_range": stakes,
                             "planned_start_at": f"2026-11-26T{opening}:00+08:00", "duration_hours": hours}, trace_id=host, known_players=[{"customer_id": host, "display_name": "桌主"}], registered_by_customer_id=host)
            games[opening] = game.game_id

        def query(step, start, **extra):
            tool = ToolCall("search_current_games", {"requirement": {
                "game_type": "hangzhou_mahjong", "stake_range": stakes,
                "start_time_range": {"start_at": f"2026-11-26T{start}:00+08:00",
                                     "end_at": "2026-11-26T23:59:00+08:00"},
                **extra,
            }})
            action = AgentAction(goal="帮顾客凑局", objective_status="needs_tool", reasoning_summary="先查现成桌",
                                 tool_calls=[tool])
            return service.execute_tool_calls(action, message=message, trace_id=message.message_id,
                previous_step_tool_results=[], step_index=step, run_id="evening-run",
                run_version=store.conversation_version(message.conversation_id)).tool_results[0]

        assert "最多可打时长" in query(1, "19:00").error
        assert "19:15:00+08:00" in query(2, "19:00", max_duration_hours=3).error
        result = query(3, "19:15", max_duration_hours=3)

    assert result.called and result.allowed
    assert {row["game"]["game_id"] for row in result.result["matches"]} == {games["19:30"], games["20:20"]}
    nearby, = result.result["nearby_options"]
    assert nearby["game"]["game_id"] == games["19:08"]
    assert nearby["relative_to_window"] == "before" and nearby["requires_timing_confirmation"] is True
    assert not result.result["alternatives"]
    assert len([event for event in trace.get_trace(message.message_id) if event.step == "tool_called"]) == 1
    assert len(client.calls) == 1
    if backend == "sqlite":
        store._connection.close()


@pytest.mark.parametrize("bad", [
    {"current_ref": 2},
    {"current_ref": True},
    {"supporting_customer_refs": [2]},
    {"supporting_customer_refs": []},
    {"supporting_customer_refs": [1, 1]},
    {"clock_role": "start_time"},
    {"lookup_scope": "any"},
    {"known_cap_score": True},
    {"known_cap_score": float("inf")},
    {"known_cap_score": -1},
    {"max_duration_hours": True},
    {"max_duration_hours": float("inf")},
    {"max_duration_hours": -1},
    {"accepted_stake_range": {"min": 3, "max": 2}},
    {"accepted_stake_range": {"min": "2", "max": 3}},
    {"opening_window": {"start_at": "2026-11-26T09:00:00", "end_at": "2026-11-26T18:00:00+08:00"}},
    {"opening_window": {"start_at": "2026-11-26T18:00:01+08:00", "end_at": "2026-11-26T18:00:00+08:00"}},
    {"opening_window": {"start_at": "2026-02-03T10:00:00+08:00", "end_at": "2026-02-03T17:00:00+08:00"}},
    {"opening_window": None, "has_fixed_opening_authority": True},
    {"lookup_scope": "specific_table", "has_fixed_opening_authority": True},
])
def test_invalid_contract_is_not_authority_or_cached(bad):
    """非法引用、未授权窗口、错类型和无穷数不能成为查局或写入证明。"""
    store = InMemoryAgentStore()
    _activate(store)
    message = _incoming("帮我找红中2-3块的，我九点半前能到")
    _persist(store, message)
    client = ReviewClient([_decision(**bad), _decision()])
    trace = InMemoryTraceRecorder()
    assert _check(store, client, message, trace) is None
    assert _check(store, client, message, trace) == _decision() | {"arrival_by_at": ARRIVAL_BY}
    assert len(client.calls) == 2
    assert any(event.step == "table_availability_authorization_invalid" for event in trace.get_trace(message.message_id))


def test_supporting_refs_cannot_cite_delivered_shop_or_recalled_user_rows():
    """已送达店家话只帮助理解目标，不能替本人提供开场权限或条件。"""
    store = InMemoryAgentStore()
    _activate(store, started=SENT - timedelta(minutes=2))
    recalled = replace(_incoming("晚上随便开", sent=SENT - timedelta(minutes=2), message_id="recalled"),
                       metadata={"context_invalidated": True})
    store.append_user_turn(recalled, "recalled")
    with using_clock(lambda: SENT - timedelta(minutes=1)):
        store.append_assistant_turn("dm", "晚上7点可以开", "shop", metadata={"delivery_status": "delivered"})
    message = _incoming()
    _persist(store, message)
    client = ReviewClient([_decision(2, supporting_customer_refs=[1]), _decision(2)])
    assert _check(store, client, message) is None
    assert _check(store, client, message) == _decision(2) | {"arrival_by_at": ARRIVAL_BY}
    rows = json.loads(client.calls[0][0][1]["content"])["conversation"]
    assert [row["speaker"] for row in rows] == ["shop", "customer"]


@pytest.mark.parametrize("explicit_date", ["2026-12-02", "12月2日", "下周三"])
def test_explicit_future_dates_and_independent_cap_are_preserved(explicit_date):
    """明确的远期计划可合法落在当前日之外，明确封顶和档位区间各自保留。"""
    store = InMemoryAgentStore()
    _activate(store, started=SENT - timedelta(minutes=1))
    store.append_user_turn(_incoming(f"{explicit_date}下午两点到五点，你帮我选个开场，底2到3块，封顶16",
                                     sent=SENT - timedelta(minutes=1), message_id="prior"), "prior")
    message = _incoming(f"{explicit_date}两点前我能到")
    _persist(store, message)
    utc_window = {"start_at": "2026-12-02T06:00:00Z", "end_at": "2026-12-02T09:00:00Z"}
    local_window = {"start_at": "2026-12-02T14:00:00+08:00", "end_at": "2026-12-02T17:00:00+08:00"}
    decision = _decision(2, has_fixed_opening_authority=True, opening_window=utc_window,
                         known_cap_score=16, supporting_customer_refs=[1, 2])
    assert _check(store, ReviewClient([decision]), message) == {**decision, "opening_window": local_window}


def test_failed_transport_or_duplicate_fields_never_grant_or_cache_authority():
    """失败不冒充已核验；同一条真实来话以后可以安全重试独立判断。"""
    store = InMemoryAgentStore()
    _activate(store)
    message = _incoming()
    _persist(store, message)
    duplicate = json.dumps(_decision())[:-1] + ', "clock_role": "opening"}'
    client = ReviewClient([TimeoutError("transport timeout"), duplicate, _decision()])
    trace = InMemoryTraceRecorder()
    assert _check(store, client, message, trace) is None
    assert _check(store, client, message, trace) is None
    assert _check(store, client, message, trace) == _decision() | {"arrival_by_at": ARRIVAL_BY}
    assert [event.step for event in trace.get_trace("current")] == [
        "table_availability_authorization_prompt", "table_availability_authorization_unavailable",
        "table_availability_authorization_prompt", "table_availability_authorization_invalid",
        "table_availability_authorization_prompt", "table_availability_authorization_result",
    ]


def test_v7_0103_certified_empty_pool_is_not_evidence_of_an_unexecuted_deadline_filter(tmp_path):
    """回放独立核验失败后的真实空池查询，审查分别收到空局凭据和实际过滤字段。"""
    at = datetime.fromisoformat("2026-11-25T19:02:00+08:00")
    deadline = "2026-11-25T23:00:00+08:00"
    text = "老板好，不是仨缺一，是我自己想搭一桌，无烟、底注2或3，能搭一桌吗，七点半这桌我最多打到晚上十一点"
    message = _incoming(text, sent=at)
    store = SQLiteAgentStore(tmp_path / "v7-0103-search.sqlite3")
    trace = InMemoryTraceRecorder()
    client = ReviewClient([
        TimeoutError("no complete transport response"), TimeoutError("incomplete response"),
        _decision(3, clock_role="other",
                  clock_roles=[{"clock_ref": 1, "role": "other"}, {"clock_ref": 2, "role": "departure_deadline"}],
                  opening_window=None, lookup_scope="personal"),
    ])
    service = ToolExecutionService(store, ToolGateway(store), trace, table_availability_client=client)
    terms = {"start_time_kind": "scheduled", "start_time": "19:30",
             "planned_start_at": "2026-11-25T19:30:00+08:00", "smoke_preference": "no_smoking",
             "stake_range": {"min": 2, "max": 3}, "requesting_party": {"seat_count": 1}}

    def query(call_id, requirements, step):
        proposed = AgentAction(goal="核对本人可搭的现成桌", objective_status="needs_tool", reasoning_summary="",
            tool_calls=[ToolCall("search_current_games", {"lookup_scope": "personal", "requirement": requirements},
                                 call_id=call_id)])
        result, = service.execute_tool_calls(proposed, message=message, trace_id=message.message_id,
            previous_step_tool_results=[], step_index=step, run_id="original",
            run_version=store.conversation_version(message.conversation_id)).tool_results
        return compact_tool_result_dict(result.to_dict())

    def review(draft, tools):
        action = AgentAction(goal="答复可搭的现成桌和缺失玩法", objective_status="waiting_user", reasoning_summary="",
                             reply_to_user=draft)
        return build_reply_self_review_payload(message=message, action=action, review_scope="reply_to_user",
            context_payload={"turn_tool_evidence": tools}, review_items=[
                {"item_id": "reply_to_user", "recipient_id": message.sender_id, "text": draft},
            ])["semantic_fidelity_contract"]

    with using_clock(lambda: at):
        prior_at = at - timedelta(minutes=2)
        _activate(store, started=prior_at)
        _persist(store, _incoming("老板好，371七点半那桌是无烟吗，能搭一桌吗", sent=prior_at, message_id="prior"))
        store.append_assistant_turn("dm",
            "七点半 371 的桌现在看板上没有诶。你是说你们仨七点半到、缺一位想凑个无烟的？要是这样我帮你问问有没有人。",
            "prior", metadata={"delivery_status": "delivered"})
        _persist(store, message)
        denied = query("search", {**terms, "must_end_by": deadline}, 1)
        partial = query("search2", {**terms, "max_duration_hours": 3.5}, 2)
        verified = query("search3", {**terms, "must_end_by": deadline}, 3)

    assert denied["called"] is False and denied["allowed"] is False and "must_end_by" in denied["error"]
    assert partial["called"] is True and partial["allowed"] is True and partial["result"]["matches"] == []
    assert verified["called"] is True and verified["allowed"] is True and verified["result"]["matches"] == []
    clock_steps = [event.step for event in trace.get_trace(message.message_id)
                   if event.step.startswith("table_availability_authorization_") and not event.step.endswith("_prompt")]
    assert clock_steps == ["table_availability_authorization_unavailable", "table_availability_authorization_unavailable",
                           "table_availability_authorization_result"]
    assert not store.games and not store.scheduled_tasks

    actually_delivered = "七点半按无烟、底注2或3、最多打到十一点查了，现在没有能搭的现成桌。你想打哪种麻将？"
    accurate = "七点半现在没有能搭的现成桌。你最多打到十一点，想打哪种麻将？"
    limited = review(actually_delivered, [denied, partial])
    assert limited == review(accurate, [denied, partial])
    latest = limited["game_availability_evidence"]["searches_by_scope"]["personal"]
    assert latest == {"status": "completed", "matched_count": 0, "call_id": "search2", "certified_empty_pool": {
        "scope": "same_requester_and_conversation",
        "executed_filters": {"max_duration_hours": 3.5, "smoke_preference": "no_smoking",
                             "stake_range": {"min": 2.0, "max": 3.0}, "start_time_kind": "scheduled",
                             "planned_start_at": terms["planned_start_at"]},
    }}
    assert any("executed_filters" in rule and "未执行、被拒或未提交" in rule and "unsupported_conclusion" in rule
               for rule in limited["rules"])
    successful = review(actually_delivered, [denied, partial, verified])
    executed = successful["game_availability_evidence"]["latest_search"]["certified_empty_pool"]["executed_filters"]
    assert executed["must_end_by"] == deadline and "max_duration_hours" not in executed

    for field, invalid in (("unfiltered_available_pool_empty", False), ("available_pool_scope", "other_conversation")):
        wrong_scope = deepcopy(partial)
        wrong_scope["result"]["customer_reply_contract"]["evidence_scope"][field] = invalid
        assert "certified_empty_pool" not in review(accurate, [denied, wrong_scope])[
            "game_availability_evidence"]["latest_search"]
    truncated = deepcopy(partial)
    truncated["result"]["selection_truncated"] = True
    assert "certified_empty_pool" not in review(accurate, [denied, truncated])[
        "game_availability_evidence"]["latest_search"]

    duration_only_terms = {key: value for key, value in terms.items() if key not in {"planned_start_at", "start_time"}}
    with using_clock(lambda: at):
        late_table, _ = store.create_game(conversation_id="other", requirement={"planned_start_at": "2026-11-25T21:00:00+08:00", "start_time_kind": "scheduled",
                         "smoke_preference": "no_smoking", "stake": 2, "duration_hours": 3}, trace_id="late-table", known_players=[{"customer_id": "host", "display_name": "牌友"}], registered_by_customer_id="host")
        fallback_read = ToolGateway(store).execute(ToolCall("search_current_games", {
            "lookup_scope": "personal", "requirement": {**duration_only_terms, "max_duration_hours": 3.5},
        }), trace_id="late-table", conversation_id=message.conversation_id, sender_id=message.sender_id,
            sender_name=message.sender_name, step_index=1)
        exact_read = ToolGateway(store).execute(ToolCall("search_current_games", {
            "lookup_scope": "personal", "requirement": {**duration_only_terms, "must_end_by": deadline},
        }), trace_id="late-table", conversation_id=message.conversation_id, sender_id=message.sender_id,
            sender_name=message.sender_name, step_index=2)
        deadline_read = compact_tool_result_dict(exact_read.to_dict())
    assert fallback_read.result["matches"][0]["game"]["game_id"] == late_table.game_id
    assert deadline_read["result"]["matches"] == []
    assert "certified_empty_pool" not in review(accurate, [deadline_read])["game_availability_evidence"]["latest_search"]
    store._connection.close()


@pytest.mark.parametrize("include_eligible", [False, True])
def test_rev12_0038_lookup_repair_carries_two_verified_times_and_blocks_unfixed_creation(tmp_path, include_eligible):
    """回放原始来话和交替丢参的提议。只有合并条件的实查能返回候选，不登记开场未定的新桌。"""
    at = datetime.fromisoformat("2026-11-25T19:02:00+08:00")
    earliest = "2026-11-25T19:35:00+08:00"
    cutoff = "2026-11-25T23:00:00+08:00"
    reference = {"start_time_range": {"start_at": earliest, "end_at": cutoff}, "must_end_by": cutoff}
    message = _incoming("老板 那就帮我组一桌吧 0.5的杭州麻将 我19:35能到 最晚打到23点 有烟无烟都行",
        sent=at, message_id="customer:role-event:6a06b68bbde9d8a10af6e6e787e0c8acabe560e1b3e231bbfab3624c4c63325e")
    review = ReviewClient([_decision(5, clock_role="other",
        clock_roles=[{"clock_ref": 1, "role": "arrival_not_before"}, {"clock_ref": 2, "role": "departure_deadline"}],
        opening_window=None, accepted_stake_range={"min": 0.5, "max": 0.5})])
    creation = ReviewClient([])
    store = SQLiteAgentStore(tmp_path / "rev12-0038.sqlite3")
    trace = InMemoryTraceRecorder()
    service = ToolExecutionService(store, ToolGateway(store), trace, table_availability_client=review,
                                   creation_authorization_client=creation,
                                   sandbox_flexible_opening_closes_at=time(23, 0))
    terms = {"game_type": "hangzhou_mahjong", "stake": "0.5", "smoke_preference": "any"}
    prefix = [
        ("老板 七点半那桌0.5的还有位吗 我到得七点半 杭州麻将",
         "七点半0.5的杭州麻将桌现在没查到有位诶。而且是凑齐才开，不保证到七点半还留着位置。"),
        ("老板 七点半0.5的杭州麻将还有位吗 我19:30能到",
         "暂时没核实到七点半那桌0.5杭州麻将的当前余位，这会儿也没查到能搭的0.5杭麻现成桌。你19:30能到是到店时间，人齐才开，不保证到时候还留着位。要不我帮你组一桌？"),
    ]
    with using_clock(lambda: at):
        _activate(store, started=at - timedelta(minutes=2))
        for index, (prior, reply) in enumerate(prefix):
            previous = at - timedelta(minutes=2 - index)
            with using_clock(lambda: previous):
                _persist(store, _incoming(prior, sent=previous, message_id=f"prior-{index}"))
                store.append_assistant_turn("dm", reply, f"shop-{index}", metadata={"delivery_status": "delivered"})
        _persist(store, message)
        available = {}
        candidates = [("before_floor", "19:30", 3), ("after_cutoff", "21:00", 3)]
        if include_eligible:
            candidates.append(("eligible", "20:00", 3))
        for team, slot, length in candidates:
            game, _ = store.create_game(conversation_id=team, trace_id=team, requirement={**terms, "start_time_kind": "scheduled",
                "planned_start_at": f"2026-11-25T{slot}:00+08:00", "duration_hours": length}, known_players=[{"customer_id": team, "display_name": "桌主"}], registered_by_customer_id=team)
            available[team] = game.game_id
        missing_end = _execute_scope_search(service, message, terms | {
            "start_time_range": reference["start_time_range"]}, step=1, nearby=True)
        missing_opening = _execute_scope_search(service, message, terms | {"must_end_by": cutoff}, step=2, nearby=True)
        shorter = reference["start_time_range"] | {"end_at": "2026-11-25T22:30:00+08:00"}
        narrower = _execute_scope_search(service, message, terms | {"start_time_range": shorter}, step=3)
        assert narrower.result["reference_requirement"] == reference | {"start_time_range": shorter}
        for denied in (missing_end, missing_opening):
            assert not denied.called and not denied.allowed and not denied.state_transitions
            proof = compact_tool_payload(denied.result)
            assert proof["reference_requirement"] == reference and "include_nearby=false" in proof["instruction"]
            assert proof["table_availability_evidence"]["arrival_lookup_floor_at"] == earliest
        permitted = _execute_scope_search(service, message, terms | reference, step=4, nearby=False)
        assert permitted.called and permitted.allowed, permitted.error
        assert [row["game"]["game_id"] for row in permitted.result["matches"]] == (
            [available["eligible"]] if include_eligible else [])
        proposed = AgentAction("按当前委托组桌", "needs_tool", "尝试人齐开", tool_calls=[
            ToolCall("create_game", {"requirement": {**terms, "start_time_kind": "asap_when_full"}, "known_players": [{"customer_id": "guest", "display_name": "顾客"}]}),
        ])
        blocked, = service.execute_tool_calls(proposed, message=message, trace_id=message.message_id,
            previous_step_tool_results=[permitted], step_index=5, run_id="rev12-0038",
            run_version=store.conversation_version("dm")).tool_results
        assert not blocked.called and not blocked.allowed and "no enforceable earliest start" in blocked.error
        assert all(word in blocked.result["instruction"] for word in (earliest, cutoff, "只问顾客能接受的具体开场", "waiting_user"))
        assert set(store.games) == set(available.values()) and not store.room_reservations and not store.invite_drafts
        assert not creation.calls and len(review.calls) == 1
    store._connection.close()


def test_rev12_0102_lookup_repair_keeps_all_verified_bounds_and_estimate_alternatives(tmp_path):
    """复现独立核验的到店估计、硬离店、两小时上限，保留需确认的真实邻近局。"""
    at = datetime.fromisoformat("2026-11-26T19:07:00+08:00")
    prior_at = at - timedelta(minutes=2)
    now_arrival = "2026-11-26T19:30:00+08:00"
    cutoff = "2026-11-26T21:30:00+08:00"
    message = _incoming("老板，那就麻烦帮我组一桌吧，红中1块档，我19:30能到，打到21点半。", sent=at,
        message_id="customer:role-event:a30973ec15f3ce24a73681b83aa8e467b3c9ef7928fd8c64558b17700de4aa11")
    review = ReviewClient([_decision(3, clock_role="other", opening_window=None, max_duration_hours=2,
        clock_roles=[{"clock_ref": 1, "role": "arrival_estimate"}, {"clock_ref": 2, "role": "departure_deadline"}],
        accepted_stake_range={"min": 1, "max": 1}, supporting_customer_refs=[1, 3])])
    store = SQLiteAgentStore(tmp_path / "rev12-0102.sqlite3")
    trace = InMemoryTraceRecorder()
    service = ToolExecutionService(store, ToolGateway(store), trace, table_availability_client=review)
    terms = {"game_type": "red_center_mahjong", "stake": 1}
    reference = {"start_time_range": {"start_at": now_arrival, "end_at": cutoff},
                 "must_end_by": cutoff, "max_duration_hours": 2}
    with using_clock(lambda: prior_at):
        _activate(store, started=prior_at)
        _persist(store, _incoming("老板，红中1块档今晚还有合适的吗，我19:20能到，能打两个钟头",
                                 sent=prior_at, message_id="prior-0102"))
        store.append_assistant_turn("dm", "红中1块档今晚这会儿暂时没有能搭的桌诶，要不我帮你组一桌？",
                                    "prior-offer-0102", metadata={"delivery_status": "delivered"})
    with using_clock(lambda: at):
        _persist(store, message)
        near, _ = store.create_game(conversation_id="adjacent", trace_id="adjacent", requirement=terms | {"start_time_kind": "scheduled",
                "planned_start_at": "2026-11-26T19:25:00+08:00", "duration_hours": 2}, known_players=[{"customer_id": "host", "display_name": "桌主"}], registered_by_customer_id="host")
        fixed = {"planned_start_at": now_arrival, "start_time": "19:30", "start_time_kind": "scheduled"}
        without_deadline = _execute_scope_search(service, message, terms | fixed | {"max_duration_hours": 2}, step=1, nearby=True)
        without_cap = _execute_scope_search(service, message, terms | fixed | {"must_end_by": cutoff}, step=2)
        point_only = _execute_scope_search(service, message, terms | fixed | {
            "must_end_by": cutoff, "max_duration_hours": 2}, step=3)
        for denied in (without_deadline, without_cap, point_only):
            assert not denied.called and not denied.allowed and not denied.state_transitions
            evidence = compact_tool_payload(denied.result)
            assert evidence["reference_requirement"] == reference
            assert "到店只是估计" in evidence["instruction"] and "include_nearby=false" not in evidence["instruction"]
            assert not evidence["table_availability_evidence"]["has_fixed_opening_authority"]
        with_nearby = _execute_scope_search(service, message, terms | reference, step=4, nearby=True)
        without_nearby = _execute_scope_search(service, message, terms | reference, step=5, nearby=False)
        assert with_nearby.called and with_nearby.allowed and not with_nearby.result["matches"]
        assert without_nearby.called and without_nearby.allowed and not without_nearby.result.get("nearby_options")
        alternative, = with_nearby.result["nearby_options"]
        assert alternative["game"]["game_id"] == near.game_id and alternative["requires_timing_confirmation"]
        create = AgentAction("处理未选开场的新桌", "needs_tool", "以到店估计试开", tool_calls=[
            ToolCall("create_game", {"requirement": terms | fixed | {"max_duration_hours": 2}, "known_players": [{"customer_id": "guest", "display_name": "顾客"}]}),
        ])
        refused, = service.execute_tool_calls(create, message=message, trace_id=message.message_id,
            previous_step_tool_results=[with_nearby], step_index=6, run_id="rev12-0102",
            run_version=store.conversation_version("dm")).tool_results
        assert not refused.called and not refused.allowed and "还没选定固定开场" in refused.error
        assert set(store.games) == {near.game_id} and not store.room_reservations and not store.invite_drafts
    assert len(review.calls) == 1
    store._connection.close()


def test_v8_0402_arrival_and_deadline_feedback_requests_real_opening_without_repeating_queries(tmp_path):
    """冻结来话的到店、散场和时长都保留；只查真实库存，另有明确开场才写入。"""
    path = Path(__file__).resolve().parents[1] / "docs/venue_simulation_evidence/2026-11-27-v8-0402-conditional-opening-deadline.json"
    archived = json.loads(path.read_text(encoding="utf-8"))
    lead = archived["ledger"][-2]
    at = datetime.fromisoformat(lead["sent_at"]).astimezone(SENT.tzinfo)
    message = _incoming(lead["text"], sent=at, message_id=lead["message_id"])
    floor = "2026-11-25T20:10:00+08:00"
    deadline = "2026-11-25T23:00:00+08:00"
    fixed = "2026-11-25T20:30:00+08:00"
    store, trace = SQLiteAgentStore(tmp_path / "conditional-window.sqlite3"), InMemoryTraceRecorder()
    client = ReviewClient([archived["timing_verification"]["raw_json"],
        _decision(6, clock_role="other", clock_roles=[{"clock_ref": 1, "role": "opening"},
            {"clock_ref": 2, "role": "departure_deadline"}], opening_window={"start_at": fixed, "end_at": fixed},
            accepted_stake_range={"min": 1, "max": 3}, max_duration_hours=3, has_fixed_opening_authority=True,
            opening_customer_ref=6, supporting_customer_refs=[3, 5, 6])])
    service = ToolExecutionService(store, ToolGateway(store), trace, table_availability_client=client,
                                   sandbox_flexible_opening_closes_at=datetime.fromisoformat(deadline).time())
    terms = {"game_type": "hangzhou_mahjong", "stake_range": {"min": 1, "max": 3}}

    def submit(name, arguments, step, *, command=message, assertions=()):
        action = AgentAction(goal="按本人确认的时间找桌", objective_status="needs_tool", reasoning_summary="",
            objective_state={"fact_assertions": list(assertions)},
            tool_calls=[ToolCall(name, arguments, call_id=f"step-{step}")])
        result, = service.execute_tool_calls(action, message=command, trace_id=command.message_id,
            previous_step_tool_results=[], step_index=step, run_id="conditional-0402",
            run_version=store.conversation_version(command.conversation_id)).tool_results
        return result

    def create(requirement, step, **kwargs):
        return submit("create_game", {"requirement": {**terms, **requirement}, "known_players": [{"customer_id": "guest", "display_name": "顾客"}]}, step, **kwargs)

    with using_clock(lambda: at):
        store.configure_rooms(["东包间", "西包间", "中包间"])
        earlier, _ = store.create_game(conversation_id="other-table", requirement={**terms, "planned_start_at": "2026-11-25T19:45:00+08:00",
                         "start_time_kind": "scheduled", "duration_hours": 3}, trace_id="earlier-unrelated", known_players=[{"customer_id": "host", "display_name": "牌友"}], registered_by_customer_id="host")
        _activate(store, started=datetime.fromisoformat(archived["ledger"][0]["sent_at"]))
        for row in archived["ledger"][:4]:
            source_at = datetime.fromisoformat(row["sent_at"])
            with using_clock(lambda: source_at):
                if row["direction"] == "inbound":
                    _persist(store, _incoming(row["text"], sent=source_at, message_id=row["message_id"]))
                else:
                    store.append_assistant_turn("dm", row["text"], row["trace_id"],
                                                metadata={"delivery_status": "delivered"})
        _persist(store, message)
        flexible = {"start_time_kind": "asap_when_full"}
        bad_stake = archived["tool_timeline"][0]["unbound_stake_shape"]
        rejected_stake = create({**flexible, "must_end_by": deadline}, 1, assertions=bad_stake)
        absent_cap = create(flexible, 2)
        capped = create({**flexible, "max_duration_hours": 3}, 3)
        unconfirmed_fixed = create({"start_time_kind": "scheduled", "planned_start_at": floor,
                                    "max_duration_hours": 3}, 4)
        verified = absent_cap.result["table_availability_evidence"]
        assert verified["arrival_lookup_floor_at"] == floor and verified["must_end_by"] == deadline
        assert verified["max_duration_hours"] == 3 and verified["has_fixed_opening_authority"] is False
        query = submit("search_current_games", {"lookup_scope": "personal", "include_nearby": False,
            "requirement": {**terms, "max_duration_hours": 3, "must_end_by": deadline,
                            "start_time_range": verified["opening_window"]}}, 5)
        room = submit("check_room_availability", {"start_at": floor, "end_at": deadline}, 6)
        later_unconfirmed = create({"start_time_kind": "scheduled", "planned_start_at": floor,
                                    "max_duration_hours": 3}, 7)
        assert "stake_range must be an object with min and max" in rejected_stake.error
        for refused in (absent_cap, capped, unconfirmed_fixed, later_unconfirmed):
            assert not refused.called and not refused.allowed and refused.error == absent_cap.error
            assert all(fragment in refused.error for fragment in (floor, deadline, "查房也不能确定开场",
                        "不再查询同一范围", "只问顾客能接受的具体开场", "waiting_user"))
        assert query.called and query.allowed and query.result["matches"] == []
        assert not query.result["customer_reply_contract"]["evidence_scope"]["supports_narrower_empty_claim"]
        assert room.called and room.result["available_count"] == 3 and set(store.games) == {earlier.game_id}
        assert not store.room_reservations and not store.invite_drafts
        assert len(client.calls) == 1

        now_confirmed = _incoming("那就定八点半开吧，十一点得走。麻烦帮我组一桌。", sent=at + timedelta(minutes=1),
                                  message_id="chose-a-specific-opening")
        _persist(store, now_confirmed)
        allowed = create({"start_time_kind": "scheduled", "planned_start_at": fixed,
                          "max_duration_hours": 2.5}, 1, command=now_confirmed)
        assert allowed.called and allowed.allowed, allowed.error
        actual = store.require_game(allowed.result["game"]["game_id"])
        assert actual.planned_start_at.isoformat() == fixed
        assert actual.requirement["max_duration_hours"] == 2.5 and "duration_hours" not in actual.requirement
    store._connection.close()


def test_current_prompt_cannot_be_cited_after_new_receipt_or_be_fabricated():
    """模型返回前新消息抢先落盘时，旧语义结果不授权也不进入缓存。"""
    store = InMemoryAgentStore()
    _activate(store)
    message = _incoming()
    client = ReviewClient([_decision()])
    assert _check(store, client, message) is None and not client.calls
    _persist(store, message)
    assert _check(store, client, replace(message, text="我晚上十点前到")) is None and not client.calls

    class UpdateDuringReview(ReviewClient):
        """模拟后台模型等待期间，同一顾客补发真实消息。"""

        def complete(self, messages, **options):
            _persist(store, _incoming("我再看看", sent=SENT + timedelta(seconds=1), message_id="new"))
            return super().complete(messages, **options)

    client = UpdateDuringReview([_decision()])
    trace = InMemoryTraceRecorder()
    assert _check(store, client, message, trace) is None and len(client.calls) == 1
    assert not store.idempotency_ledger
    assert _check(store, client, message, trace) is None and len(client.calls) == 1
    assert trace.get_trace("current")[-1].step == "table_availability_authorization_superseded"


@pytest.mark.parametrize(("deadline_clause", "timeout_at", "can_search"), [
    ("十点", "22:00", True),
    ("十点半", "22:30", True),
    ("上午十点", "10:00", False),
    ("10:30", "10:30", False),
    ("十点 上午", "10:00", False),
    ("七点半", "19:30", False),
])
def test_confirmed_evening_opening_disambiguates_literal_current_deadline(deadline_clause, timeout_at, can_search):
    """核对真实工具入参和反例，截止时间不成为已约定的时长。"""
    at = datetime.fromisoformat("2026-11-26T09:11:30+08:00")
    start = "2026-11-26T19:30:00+08:00"
    window = {"start_at": start, "end_at": start}
    current = _incoming(f"那就帮我凑一桌吧，一块的杭麻，七点半开，我最多打到{deadline_clause}。", sent=at)
    store, traces = InMemoryAgentStore(), InMemoryTraceRecorder()
    verifier = ReviewClient([_decision(1, clock_role="other", clock_roles=[
        {"clock_ref": 1, "role": "opening"}, {"clock_ref": 2, "role": "departure_deadline"},
    ], opening_window=window, opening_customer_ref=1, has_fixed_opening_authority=True,
        max_duration_hours=None, agreed_duration_hours=None, accepted_stake_range={"min": 1, "max": 1})])
    service = ToolExecutionService(store, ToolGateway(store), traces, table_availability_client=verifier)
    expected_deadline = f"2026-11-26T{timeout_at}:00+08:00"
    with using_clock(lambda: at):
        _activate(store, started=at)
        _persist(store, current)
        query = {"game_type": "hangzhou_mahjong", "stake": "1", "start_time_range": window}
        missing_deadline = _execute_scope_search(service, current, query, step=1)
        assert not missing_deadline.called
        confirmed = missing_deadline.result["table_availability_evidence"]
        assert confirmed["must_end_by"] == expected_deadline
        assert confirmed["has_fixed_opening_authority"] is True
        assert confirmed["agreed_duration_hours"] is None and confirmed["max_duration_hours"] is None
        result = _execute_scope_search(service, current, query | {"must_end_by": expected_deadline}, step=2)
    assert result.called is can_search
    assert not store.games


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize(("prior_text", "shop_text", "current_text", "lookup_scope", "opening_approved"), [
    ("替我找人凑一桌吧。", "想定几点开？",
     "杭麻一块的，无烟。晚上八点开合适吗？我七点半能到。", "personal", True),
    ("先看看有没有现成桌。", "你想看几点的？",
     "晚上八点有杭麻吗？我七点半能到。", "personal", False),
    ("这张桌我还没想好加不加。", "你想问这桌几点开吗？",
     "原来那桌能改到八点开吗？我七点半能到。", "specific_table", False),
    ("我替朋友问问。", "他想提几点？",
     "他们八点开合适吗？我七点半能到。", "other", False),
])
def test_fixed_opening_choice_depends_on_same_task_delegation_and_reply(
    tmp_path, backend, prior_text, shop_text, current_text, lookup_scope, opening_approved,
):
    """同一个钟点的建议依赖同任务语境；只有独立核验的本人选择才能进入建局校验。"""
    store = InMemoryAgentStore() if backend == "memory" else SQLiteAgentStore(tmp_path / "opening-answer.sqlite")
    at = datetime.fromisoformat("2026-11-26T19:09:00+08:00")
    opening = "2026-11-26T20:00:00+08:00"
    prior = _incoming(prior_text, sent=at - timedelta(minutes=2), message_id="prior-request")
    current = _incoming(current_text, sent=at)
    window = {"start_at": opening, "end_at": opening} if lookup_scope == "personal" else None
    availability = ReviewClient([_multi_decision("opening", "arrival_estimate", current_ref=3,
        lookup_scope=lookup_scope, supporting_customer_refs=[1, 3],
        opening_customer_ref=3 if opening_approved else None, has_fixed_opening_authority=opening_approved)
        | {"opening_window": window}])
    creation = ReviewClient([{"scope": "create", "customer_ref": 1, "shop_offer_ref": None}])
    trace = InMemoryTraceRecorder()
    service = ToolExecutionService(store, ToolGateway(store), trace, table_availability_client=availability,
                                   creation_authorization_client=creation)
    with using_clock(lambda: prior.sent_at):
        _activate(store, started=prior.sent_at)
        _persist(store, prior)
        store.append_assistant_turn("dm", shop_text, "shop-asks-opening", metadata={"delivery_status": "delivered"})
    with using_clock(lambda: at):
        _persist(store, current)
        call = ToolCall("create_game", {"requirement": {"game_type": "hangzhou_mahjong", "stake": 1, "planned_start_at": opening,
                            "start_time_kind": "scheduled", "smoke_preference": "no_smoking"}, "known_players": [{"customer_id": "guest", "display_name": "顾客"}]})
        result, = service.execute_tool_calls(AgentAction("创建待组桌", "needs_tool", "独立核对本人选时", tool_calls=[call]),
            message=current, trace_id=current.message_id, previous_step_tool_results=[], step_index=1, run_id="opening-answer",
            run_version=store.conversation_version("dm")).tool_results
        system, inputs = availability.calls[0][0]
        assert "店家刚请本人选开场" in system["content"] and "本人还要再决定时" in system["content"]
        evidence = json.loads(inputs["content"])["conversation"]
        assert [(item["speaker"], item["text"]) for item in evidence] == [
            ("customer", prior_text), ("shop", shop_text), ("customer", current_text),
        ]
        assert result.called == result.allowed == opening_approved, result.to_dict()
        assert bool(store.games) == bool(creation.calls) == opening_approved
        if opening_approved:
            game, = store.games.values()
            assert game.planned_start_at.isoformat() == opening and game.remaining_seats() == 3
        else:
            assert not result.state_transitions
    if isinstance(store, SQLiteAgentStore):
        store._connection.close()


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("citation_style", ["source_and_quote", "unique_earlier_quote"])
def test_same_task_prior_personal_duration_reaches_new_table_reply_without_changing_terms(tmp_path, backend, citation_style):
    """多轮确认的建局结果须解释本人此前的时长，约数仍只用于同本人沟通。"""
    now_at = SENT + timedelta(minutes=2)
    opening = "2026-11-26T19:00:00+08:00"
    preference = "我想打两三个小时"
    prior = _incoming("那帮我凑一桌红中吧，" + preference, sent=SENT, message_id="personal-duration")
    current = _incoming("按七点开场凑吧，烟都可。", sent=now_at)
    store = InMemoryAgentStore() if backend == "memory" else SQLiteAgentStore(tmp_path / "prior-duration.sqlite3")
    with using_clock(lambda: SENT):
        _activate(store)
        _persist(store, prior)
        store.append_assistant_turn("dm", "这桌几点开？烟都可以吗？", "ask-terms",
                                    metadata={"delivery_status": "delivered"})
    citation = {"customer_ref": 1, "quote": preference}
    timing_fact = ({"prior_personal_duration": citation} if citation_style == "source_and_quote"
                   else {"personal_duration_quote": preference})
    checked = _decision(3, clock_role="opening", opening_customer_ref=3,
                        opening_window={"start_at": opening, "end_at": opening},
                        supporting_customer_refs=[1, 3], has_fixed_opening_authority=True,
                        **timing_fact)
    review = ReviewClient([checked])
    creation = ReviewClient([{"scope": "create", "customer_ref": 1, "shop_offer_ref": None}])
    service = ToolExecutionService(store, ToolGateway(store), InMemoryTraceRecorder(),
                                   table_availability_client=review, creation_authorization_client=creation)
    requirement = {"game_type": "red_center_mahjong", "stake_range": {"min": 2, "max": 3},
                   "planned_start_at": opening, "start_time_kind": "scheduled", "smoke_preference": "any"}
    call = ToolCall("create_game", {"requirement": requirement, "known_players": [{"customer_id": "guest", "display_name": "顾客"}]})
    action = AgentAction(goal="按开场确认登记同桌", objective_status="needs_tool", reasoning_summary="", tool_calls=[call])
    with using_clock(lambda: now_at):
        _persist(store, current)
        result = service.execute_tool_calls(action, message=current, trace_id="register", step_index=1,
            previous_step_tool_results=[], run_id="duration-create", run_version=store.conversation_version("dm"))
    created = result.tool_results[0]
    assert created.called and created.allowed and not created.error
    game, = store.games.values()
    assert game.planned_start_at.isoformat() == opening
    assert all(key not in game.requirement for key in ("duration_hours", "max_duration_hours", "must_end_by"))
    proof = compact_tool_payload(created.result)["table_availability_evidence"]
    assert proof["prior_personal_duration"] == {**citation, "source_message_id": prior.message_id}
    assert proof["personal_play_duration_only"] is True and proof["agreed_duration_hours"] is None
    assert "source_message_id" not in proof and "还没约定" in proof["reply_instruction"]
    reply = AgentAction(goal="告知登记", objective_status="completed", reasoning_summary="", reply_to_user="给你记上了。")
    projected = build_reply_self_review_payload(
        message=current, action=reply, review_items=[{"recipient_id": "guest", "text": reply.reply_to_user}],
        review_scope="reply_to_user", context_payload={"turn_tool_evidence": [created.to_dict()]},
    )
    assert projected["turn_tool_evidence"][0]["result"]["table_availability_evidence"] == proof
    assert any("这桌打多久还没约定" in rule and "semantic_fact_loss" in rule
               for rule in projected["semantic_fidelity_contract"]["rules"])
    assert len(review.calls) == len(creation.calls) == 1


@pytest.mark.parametrize("fault", ["unsupported_ref", "invented_quote", "prior_calendar_day",
                                   "current_duration_replaced", "prior_hard_limit", "different_task"])
def test_prior_personal_duration_cannot_override_current_or_unrelated_terms(fault):
    """无精确来源、另日另任务、新时长或硬约束，均不允许用旧的个人时长触发回复义务。"""
    now_at = SENT + timedelta(minutes=2)
    previous_at = SENT - timedelta(days=1) if fault == "prior_calendar_day" else SENT
    text = "我想打两三个小时" if fault != "prior_hard_limit" else "我最多打两个小时"
    next_text = "七点开，烟都可。"
    if fault == "current_duration_replaced":
        next_text = "七点开，烟都可，打四个小时吧。"
    before = _incoming("帮我组一桌，" + text, sent=previous_at, message_id="before-duration")
    current = _incoming(next_text, sent=now_at)
    store = InMemoryAgentStore()
    with using_clock(lambda: previous_at):
        _activate(store, started=previous_at)
        _persist(store, before)
    with using_clock(lambda: now_at):
        if fault == "different_task":
            _activate(store, started=now_at, reset=True)
        _persist(store, current)
        ref = 1 if fault == "different_task" else 2
        quote = "我想打五个小时" if fault == "invented_quote" else text
        support = [ref] if fault in ("unsupported_ref", "different_task") else [1, ref]
        opening = "2026-11-26T19:00:00+08:00"
        checked = _check(store, ReviewClient([_decision(ref, clock_role="opening", opening_customer_ref=ref,
            has_fixed_opening_authority=True, opening_window={"start_at": opening, "end_at": opening},
            prior_personal_duration={"customer_ref": 1, "quote": quote}, supporting_customer_refs=support)]), current)
    assert checked is not None and "prior_personal_duration" not in checked


@pytest.mark.parametrize("role", ["opening", "play_until", "other"])
def test_confirmed_table_end_handles_single_clock_without_clock_ref(role):
    """单钟点观测不含 clock_ref 时不得抛 KeyError；且非 other 角色的同一钟点仍不能被复用为结束时刻。"""
    at = SENT.replace(hour=15)
    opening = "2026-11-26T16:30:00+08:00"
    message = _incoming("ok，4点半整开，打4小时，帮我找人吧", sent=at)
    store = InMemoryAgentStore()
    _activate(store, started=at)
    _persist(store, message)
    review = _decision(
        clock_role=role,
        opening_window={"start_at": opening, "end_at": opening},
        has_fixed_opening_authority=True,
        opening_customer_ref=1,
        agreed_table_end={"customer_ref": 1, "clock_ref": 1},
    )
    facts = _check(store, ReviewClient([review]), message)
    assert facts is not None
    assert "agreed_table_end_at" not in facts
