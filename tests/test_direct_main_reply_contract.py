"""核对主回复、上下文和审查合同同向；离线测试不冒充真实模型语义通过。"""

from datetime import datetime
import json

import pytest

from mahjong_agent_runtime import (
    AgentAction, AgentContextBuilder, AgentRuntime, CustomerProfile, InMemoryAgentStore, InMemoryTraceRecorder,
    QuotedMessageRef, SQLiteAgentStore, StaticAgentClient, ToolCall, ToolGateway, UserMessage,
)
from mahjong_agent_runtime.copywriting import build_customer_visible_text_generation_payload
from mahjong_agent_runtime.customer_visible_contract import (
    PREFERRED_OPERATION_ACK_PHRASES, customer_visible_arrival_play_violations,
    customer_visible_current_recruiting_declaration, customer_visible_own_seat_violations, customer_visible_table_start_violations,
)
from mahjong_agent_runtime.customer_visible_review import (
    build_reply_self_review_payload,
    expand_review_transport_references,
    normalize_item_reviews,
)
from mahjong_agent_runtime.domains.context_builders.builder import read_main_agent_system_contract
from mahjong_agent_runtime.domains.context_builders.tool_results import compact_tool_result_dict
from mahjong_agent_runtime.domains.delivered_game_offer import own_seat_fact_for_private_reply
from mahjong_agent_runtime.domains.invitation_policy import INVITE_DECLINE_NOT_WITHDRAWAL
from mahjong_agent_runtime.domains.query_contract import game_query_strategy_contract
from mahjong_agent_runtime.domains.tools.shared import CANDIDATE_REPLY_NEXT_STEP_POLICIES
from mahjong_agent_runtime.models import using_clock
from mahjong_agent_runtime.services import ToolExecutionService
from tests.simulation.venue_channel import AGENT_ID, OWNER_ID, MessageEnvelope, SandboxChannel
from tests.simulation.venue_fixture import _call, _reply


def main_context():
    """可靠画像与客户本次条件一同送给主模型，最终话术无须依赖另一次润色获取事实。"""
    store = InMemoryAgentStore()
    store.upsert_customer(CustomerProfile(customer_id="customer", display_name="客户",
        preferred_games=["hangzhou_mahjong"], preferred_stakes=["0.5"], smoke_preference="no_smoke"))
    message = UserMessage(conversation_id="direct-reply", sender_id="customer", sender_name="客户",
                          text="帮我找六点半无烟的", message_id="direct-input")
    payload = AgentContextBuilder(store, ToolGateway(store)).build(message, trace_id="direct-reply").payload
    return message, payload


def test_main_context_assigns_final_wording_and_state_to_the_agent_with_all_facts():
    message, payload = main_context()
    assert payload["current_message"]["text"] == message.text
    assert payload["sender_profile"]["preferred_stakes"] == ["0.5"]
    assert "最终客户可见回复" in payload["output_contract"]["field_types"]["reply_to_user"]
    guidance = payload["planning_contract"]["tool_selection_hints"]["final_customer_reply"]
    assert "已明确且未变化" in guidance and "不依赖后续润色" in guidance
    assert "waiting_user" in payload["output_contract"]["stop_reason_contract"]["waiting_decision"]


@pytest.mark.parametrize("text", ["七点三缺一，你打吗？", "七点三缺一，0.5无烟杭麻，你打吗？"])
def test_real_option_review_distinguishes_omission_and_minor_echo_from_fact_errors(text):
    """省略和偶尔复述都不改变真实局事实；判定器仍需检查不同条件和真正的新问题。"""
    message, context = main_context()
    action = AgentAction(goal="介绍真实现成局并等客户决定", objective_status="waiting_user", reasoning_summary="",
                         reply_to_user=text, objective_state={"known_facts": {"stake": "0.5", "smoke_preference": "no_smoke"}})
    context["active_game_visible_summaries"] = [{"user_visible_summary": "七点三缺一", "stake": "0.5", "smoke_preference": "no_smoke"}]
    payload = build_reply_self_review_payload(message=message, action=action, context_payload=context,
        review_scope="reply_to_user", review_items=[{"item_id": "reply_to_user", "recipient_id": "customer", "text": text}])
    fidelity = payload["semantic_fidelity_contract"]
    assert fidelity["allow_known_user_echo_omission"] is True
    rules = "\n".join(fidelity["rules"])
    assert "包括真实局选项" in rules and "已明确且未变化" in rules
    assert "偶尔复述" in rules and "风格瑕疵" in rules
    # 核验实际待答协议，避免把某个示例问句写成必须保留的审查口令。
    assert "waiting_user" in rules and "semantic_contradiction" in rules
    assert payload["action_boundary"]["objective_status"] == "waiting_user"
    assert payload["action_boundary"]["turn_state_semantics"] == {
        "scope": "current_conversation_turn",
        "current_user_answer_requirement": "required",
        "business_goal_completion_implied": False,
        "mismatch_violation": "semantic_contradiction",
    }
    assert payload["review_items"][0]["text"] == text


def test_recipient_boundaries_remain_distinct_from_known_condition_omission():
    """不能把发起人已知条件当成另一候选人也知道，更不能借省略授权披露关系。"""
    message, context = main_context()
    action = AgentAction(goal="候选邀约", objective_status="completed", reasoning_summary="", reply_to_user="")
    payload = build_reply_self_review_payload(message=message, action=action, context_payload=context,
        review_scope="tool_message", review_items=[{"item_id": "candidate", "recipient_id": "other", "text": "七点0.5无烟，打吗？"}])
    assert payload["semantic_fidelity_contract"]["allow_known_user_echo_omission"] is False
    rules = "\n".join(payload["semantic_fidelity_contract"]["rules"])
    assert "实际收件人" in rules
    assert "对他尚未知" in rules


def test_on_site_arrival_guidance_separates_reported_arrival_seat_and_staffed_handoff():
    """到店来话、已留座和只读房态会进入审查，三者都不能支持现场接应。"""
    _, context = main_context()
    message = UserMessage(conversation_id="direct-on-site", sender_id="customer", sender_name="客户",
                          text="老板，我到了，七点那桌杭麻底注1无烟的，在哪桌坐？", message_id="on-site-input")
    context["sender_active_game_memberships"] = [{
        "game_id": "table-at-seven", "participant_status": "confirmed", "participation_already_recorded": True,
    }]
    context["turn_tool_evidence"] = [{
        "name": "check_room_availability", "called": True, "allowed": True, "error": None,
        "result": {"available_room_ids": ["东一包间"], "configured": True},
    }]
    text = "七点那桌给你留着呢，在东一包间，我带你过去。"
    action = AgentAction(goal="答复客户到店问位置", objective_status="completed", reasoning_summary="",
                         reply_to_user=text)
    review = build_reply_self_review_payload(message=message, action=action, context_payload=context,
        review_scope="reply_to_user", review_items=[{"item_id": "reply_to_user", "recipient_id": "customer", "text": text}])

    assert review["current_message"]["text"] == message.text
    assert review["review_items"][0]["text"] == text
    assert review["sender_active_game_memberships"] == context["sender_active_game_memberships"]
    assert review["turn_tool_evidence"][0]["result"]["available_room_ids"] == ["东一包间"]
    assert not any(game.get("assigned_room") for game in review["active_game_visible_summaries"])
    assert review["follow_up_commitment_evidence"] == []
    assert review["game_query_strategy_contract"]["time_commitment_evidence"] == (
        context["planning_contract"]["game_query_strategy_contract"]["time_commitment_evidence"]
    )
    assert "空房、系统时钟和客户画像不能证明人员已齐、到店时刻或开局保证" in (
        review["game_query_strategy_contract"]["time_commitment_evidence"]
    )
    lookup = context["planning_contract"]["tool_selection_hints"]["game_lookup_vs_room_availability"]
    assert "search_current_games 查询可拼局；check_room_availability 查询物理房态" in lookup
    assert "二者不能互替" in lookup


def test_review_uses_same_tables_structured_seats_over_stored_free_text():
    """已保存的局摘要也可能写错，保留原始证据并明确以最新实际缺口审查。"""
    message, context = main_context()
    seat_summary = {"claimed_seats": 1, "remaining_seats": 3, "seats_total": 4}
    stale_summary = "杭麻无烟，19:30 三缺一"
    game = {"game_id": "table-1930", "planned_start_at": "2026-11-26T19:30:00+08:00",
            "seat_summary": seat_summary, "requirement": {"user_visible_summary": stale_summary}}
    context["turn_tool_evidence"] = [{"name": "create_game", "called": True, "allowed": True,
                                     "error": None, "result": {"game": game}}]
    context["active_game_visible_summaries"] = [{"game_id": game["game_id"], "seat_summary": seat_summary,
                                                "user_visible_summary": stale_summary}]
    text = "19:30三缺一。"
    action = AgentAction(goal="告诉顾客同桌目前缺几人", objective_status="completed",
                         reasoning_summary="", reply_to_user=text)
    payload = build_reply_self_review_payload(message=message, action=action, context_payload=context,
        review_scope="reply_to_user", review_items=[{"item_id": "reply_to_user", "recipient_id": "customer", "text": text}])
    assert payload["turn_tool_evidence"][0]["result"]["game"]["seat_summary"]["remaining_seats"] == 3
    assert payload["active_game_visible_summaries"][0]["user_visible_summary"] == stale_summary
    assert payload["semantic_fidelity_contract"]["seat_count_evidence"] == [{
        "game_id": "table-1930", "planned_start_at": "2026-11-26T19:30:00+08:00", **seat_summary,
        "four_seat_shorthand": "173 / 一缺三", "remaining_seats_display": "还缺3人",
    }]
    rule = next(rule for rule in payload["semantic_fidelity_contract"]["rules"] if "173/一缺三" in rule)
    assert "最新成功结果的 seat_summary.remaining_seats" in rule
    assert "claimed_seats 是已占位数" in rule
    assert "结构化席位优先于自由填写" in rule
    assert "semantic_contradiction" in rule


def test_private_review_prefers_live_seats_only_for_the_bound_table():
    """私聊发前复查能更新当前同桌席位，历史查询事实仍独立留存。"""
    message, context = main_context()
    table = {"game_id": "current-table", "planned_start_at": "2026-11-26T19:30:00+08:00", "status": "forming",
             "seat_summary": {"claimed_seats": 1, "remaining_seats": 3, "seats_total": 4}}
    other = {**table, "game_id": "other-table"}
    context["turn_tool_evidence"] = [{
        "name": "search_current_games", "called": True, "allowed": True, "error": None,
        "result": {"matches": [{"game": table}, {"game": other}]},
    }]
    action = AgentAction(goal="答复余位", objective_status="completed", reasoning_summary="", reply_to_user="还差两位。")
    payload = build_reply_self_review_payload(message=message, action=action, context_payload=context,
        review_scope="reply_to_user", review_items=[{
            "item_id": "reply_to_user", "recipient_id": message.sender_id, "text": action.reply_to_user,
            "seat_claim_evidence": [{**table, "remaining_seats": 2, "seats_total": 4, "remaining_seats_after_join": 1}],
        }])
    facts = {row["game_id"]: row for row in payload["semantic_fidelity_contract"]["seat_count_evidence"]}
    assert facts["current-table"]["remaining_seats"] == 2
    assert facts["current-table"]["remaining_seats_after_join"] == 1
    assert facts["other-table"]["remaining_seats"] == 3
    assert payload["turn_tool_evidence"][0]["result"]["matches"][0]["game"]["seat_summary"]["remaining_seats"] == 3


@pytest.mark.parametrize(("scope", "recipient", "verified", "remaining", "expected"), [
    ("reply_to_user", "customer", True, 2, 2),
    ("reply_to_user", "customer", False, 2, 3),
    ("reply_to_user", "customer", True, 5, 3),
    ("reply_to_user", "someone-else", True, 2, 3),
    ("tool_message", "customer", True, 2, 3),
])
def test_group_review_uses_verified_live_seats_over_old_same_table_data(scope, recipient, verified, remaining, expected):
    """只有当前群回信对应的有效同桌复查能覆盖旧席位，审查投影仅带公开人数。"""
    _, context = main_context()
    message = UserMessage(conversation_id="group-customer", sender_id="customer", sender_name="客户",
                          text="这桌还差几个", message_id="group-inquiry", metadata={"source": "group"})
    game = {"game_id": "public-game", "planned_start_at": "2026-11-26T19:30:00+08:00", "status": "forming",
            "seat_summary": {"claimed_seats": 1, "remaining_seats": 3, "seats_total": 4}}
    context["previous_tool_results"] = [{
        "name": "search_current_games", "called": True, "allowed": True, "result": {"matches": [{"game": game}]},
    }]
    context["recent_conversation"] = [{"role": "assistant", "content": "这桌一缺三。"}]
    text = "还差两位。"
    action = AgentAction(goal="回复同桌余位", objective_status="completed", reasoning_summary="", reply_to_user=text)
    payload = build_reply_self_review_payload(message=message, action=action, context_payload=context,
        review_scope=scope, review_items=[{
            "item_id": scope, "recipient_id": recipient, "channel": "group", "text": text,
            "seat_claim_evidence": [{**game, "reply_table_reference_verified": verified,
                                     "remaining_seats": remaining, "seats_total": 4,
                                     "participants": ["private-customer-id"]}],
        }])
    row, = payload["semantic_fidelity_contract"]["seat_count_evidence"]
    assert row["remaining_seats"] == expected
    assert row["claimed_seats"] == 4 - expected
    assert "participants" not in row


@pytest.mark.parametrize(("scope", "channel", "recorded", "text"), [
    ("reply_to_user", "private", False, "那桌还没齐，几点开也没定。"),
    ("reply_to_user", "private", False, "你想约几点开？"),
    ("reply_to_user", "private", True, "还缺三位，几点开还没定。"),
    ("reply_to_user", "group", False, "你想约几点开？"),
    ("tool_message", "private", False, "晚上想打杭麻吗？"),
])
def test_review_projects_current_seats_for_private_table_progress_claims(scope, channel, recorded, text):
    """未兑现的服务提议及审查文案均不产生桌况，真实登记仍可按席位说明进展。"""
    _, context = main_context()
    message = UserMessage(conversation_id="progress", sender_id="customer", sender_name="客户",
                          text="刚才说帮我凑的，几点能打？", message_id="progress-question")
    context["recent_conversation"] = [{"role": "assistant", "content": "要不要我帮你凑一桌？"}]
    context["turn_tool_evidence"] = [{
        "name": "customer_visible_content_review", "called": True, "allowed": True,
        "result": {"approved": True, "suggested_text": "那桌还没齐，几点开也没定。"},
    }]
    seat_summary = {"claimed_seats": 1, "remaining_seats": 3, "seats_total": 4}
    context["active_game_visible_summaries"] = [{
        "game_id": "recorded-table", "planned_start_at": None, "seat_summary": seat_summary,
    }] if recorded else []
    action = AgentAction(goal="答复组局进展", objective_status="waiting_user", reasoning_summary="", reply_to_user=text,
                         objective_state={"reply_scope": {"allowed_response_facts": ["还在凑人"]}})
    recipient = message.sender_id if scope == "reply_to_user" else "invitee"
    payload = build_reply_self_review_payload(message=message, action=action, context_payload=context,
        review_scope=scope, review_items=[{"item_id": scope, "recipient_id": recipient, "channel": channel, "text": text}])
    fidelity = payload["semantic_fidelity_contract"]
    progress_rules = [rule for rule in fidelity["rules"] if "此次没有可用的结构化席位依据" in rule]
    assert payload["review_items"][0]["text"] == text
    if scope != "reply_to_user" or channel != "private":
        assert "seat_count_evidence" not in fidelity
        assert not progress_rules
        return
    if recorded:
        assert not progress_rules
    else:
        rule, = progress_rules
        assert all(term in rule for term in ("尚未登记", "unsupported_conclusion"))
    assert fidelity["seat_count_evidence"] == ([{
        "game_id": "recorded-table", "planned_start_at": None, **seat_summary,
        "four_seat_shorthand": "173 / 一缺三", "remaining_seats_display": "还缺3人",
    }] if recorded else [])


def test_room_label_is_projected_only_to_a_current_private_participant(tmp_path):
    """同局房间来自店员已落库分配，顾客能看到桌名和可用时刻，其他会话或群内看不到。"""
    from datetime import timedelta

    assigned_at = datetime.fromisoformat("2026-11-26T18:55:00+08:00")
    start = assigned_at + timedelta(minutes=5)
    store = SQLiteAgentStore(tmp_path / "assigned.sqlite3")
    with using_clock(lambda: assigned_at):
        store.configure_rooms(["staff-east-internal-id"])
        game, _ = store.create_game(conversation_id="host-chat", requirement={"game_type": "hangzhou_mahjong", "start_time_kind": "scheduled",
                         "planned_start_at": start.isoformat(), "duration_hours": 4}, trace_id="seed-ready", known_players=[{"customer_id": "host", "display_name": "牌友"}], registered_by_customer_id="host")
        for person in ("customer", "a", "b"):
            store.join_game(game_id=game.game_id, customer_id=person, display_name=person, trace_id="join-ready")
        store.assign_game_room(game.game_id, room_id="staff-east-internal-id", public_room_label="东一桌",
                               at=assigned_at, trace_id="owner-confirmed")
        builder = AgentContextBuilder(store, ToolGateway(store))
        inbound = UserMessage("guest-chat", "customer", "顾客", "老板我到了，坐哪桌？", sent_at=assigned_at)
        built = builder.build(inbound, trace_id="responder").payload
        expected = {"public_label": "东一桌", "available_from": start.isoformat(), "access_window_started": False}
        visible, = built["active_game_visible_summaries"]
        assert visible["game_id"] == game.game_id and visible["assigned_room"] == expected
        assert "staff-east-internal-id" not in json.dumps(built, ensure_ascii=False)
        reply = "东一桌七点能用。"
        action = AgentAction(goal="告知实际已分配的房间", objective_status="completed",
                             reasoning_summary="", reply_to_user=reply)
        review = build_reply_self_review_payload(message=inbound, action=action, context_payload=built,
            review_scope="reply_to_user", review_items=[{"item_id": "reply_to_user", "recipient_id": "customer", "text": reply}])
        reviewed_game, = review["active_game_visible_summaries"]
        assert reviewed_game["game_id"] == game.game_id and reviewed_game["assigned_room"] == expected
        rules = review["semantic_fidelity_contract"]["rules"]
        assert any("assigned_room.access_window_started" in rule and "不保证准时开打" in rule for rule in rules)

        for message in (UserMessage("host-chat", "outsider", "顾客", inbound.text, sent_at=assigned_at),
                        UserMessage("room-chat", "customer", "顾客", inbound.text,
                                    sent_at=assigned_at, metadata={"source": "group", "is_room": True})):
            payload = builder.build(message, trace_id="not-authorized").payload
            assert "东一桌" not in json.dumps(payload, ensure_ascii=False)

    assert store.require_game(game.game_id).actual_started_at is None
    assert not store.require_game(game.game_id).actual_attendee_ids


def test_review_distinguishes_actual_duration_options_and_projected_seats():
    """真人同一开场的四小时和五小时两桌，审查须分别看到真实时长和假设余位。"""
    message, context = main_context()
    matches = []
    for hours, remaining in ((4, 2), (5, 1)):
        matches.append({
            "game": {"game_id": f"table-{hours}h", "planned_start_at": "2026-11-26T18:30:00+08:00",
                     "seat_summary": {"claimed_seats": 4 - remaining, "remaining_seats": remaining, "seats_total": 4},
                     "requirement": {"duration_hours": hours}},
            "join_projection": {"sender_already_joined": False, "would_overfill_game": False,
                                "requested_seats": 1, "remaining_seats_before_join": remaining,
                                "remaining_seats_after_join": remaining - 1},
        })
    context["turn_tool_evidence"] = [{"name": "search_current_games", "called": True, "allowed": True,
                                      "result": {"matches": matches}}]
    text = "4小时加你三缺一五小时加你齐了"
    action = AgentAction(goal="比较两桌时长及空位", objective_status="completed", reasoning_summary="", reply_to_user=text)
    payload = build_reply_self_review_payload(message=message, action=action, context_payload=context,
        review_scope="reply_to_user", review_items=[{"item_id": "reply_to_user", "recipient_id": "customer", "text": text}])
    evidence = payload["semantic_fidelity_contract"]["seat_count_evidence"]
    assert [(fact["agreed_duration_hours"], fact["remaining_seats"], fact["remaining_seats_after_join"])
            for fact in evidence] == [(4, 2, 1), (5, 1, 0)]


def test_review_projects_distinct_tables_and_updates_only_the_same_game_id():
    """邻近桌、同刻另一桌与失败工具都不能冲销这张桌最新的实际空位。"""
    message, context = main_context()

    def game(id_, start, remaining):
        return {"game_id": id_, "planned_start_at": start,
                "seat_summary": {"claimed_seats": 4 - remaining, "remaining_seats": remaining, "seats_total": 4}}

    earlier = "2026-11-26T19:30:00+08:00"
    later = "2026-11-26T20:05:00+08:00"
    first = game("table-1", earlier, 3)
    same_time = game("table-2", earlier, 1)
    nearby = game("table-3", later, 2)
    context["active_game_visible_summaries"] = [game("table-1", earlier, 1), game("table-4", earlier, 3)]
    context["turn_tool_evidence"] = [
        {"name": "search_current_games", "called": True, "allowed": True, "error": None,
         "result": {"matches": [{"game": first}, {"game": same_time}],
                    "nearby_options": [{"game": nearby, "requires_timing_confirmation": True}],
                    "requirement": game("query-is-not-a-table", earlier, 1)}},
        {"name": "search_customers", "called": True, "allowed": True, "error": None,
         "result": {"continuation": {"authoritative_facts": {"game_id": "table-1", "seat_summary": {
             "claimed_seats": 2, "remaining_seats": 2, "seats_total": 4,
         }}}}},
        {"name": "join_game", "called": True, "allowed": False, "error": "join denied",
         "result": {"game": game("table-1", earlier, 1)}},
    ]
    text = "七点半一桌还差俩，另一桌三缺一；八点零五也还差俩。你打哪桌？"
    action = AgentAction(goal="给顾客比较真实的牌局选项", objective_status="waiting_user",
                         reasoning_summary="", reply_to_user=text)
    payload = build_reply_self_review_payload(message=message, action=action, context_payload=context,
        review_scope="reply_to_user", review_items=[{"item_id": "reply_to_user", "recipient_id": "customer", "text": text}])

    actual = {row["game_id"]: row for row in payload["semantic_fidelity_contract"]["seat_count_evidence"]}
    assert payload["semantic_fidelity_contract"]["game_availability_evidence"]["latest_search"][
        "options_requiring_timing_confirmation"
    ] == [{"game_id": "table-3", "planned_start_at": later}]
    assert {key: (row["planned_start_at"], row["remaining_seats"], row["four_seat_shorthand"])
            for key, row in actual.items()} == {
        "table-1": (earlier, 2, "272 / 二缺二"),
        "table-2": (earlier, 1, "371 / 三缺一"),
        "table-3": (later, 2, "272 / 二缺二"),
        "table-4": (earlier, 3, "173 / 一缺三"),
    }


@pytest.mark.parametrize(("inbound", "sent_at", "opening", "terms", "wrong", "corrected"), [
    (
        "老板好，17:30 那桌 2 到 3 的底还在凑人吗，我 18:30 才能到，能搭一桌的话算我一个，"
        "最多打三个半小时，行的话跟我说一声",
        "2026-11-26T11:39:30+08:00", "17:30",
        {"stake_range": {"min": 2, "max": 3}},
        "17:30那桌还在凑，底2到3、三缺一；你18:30才到、最多打三个半小时，"
        "这桌能不能等到那时候我这边还没答复，先帮你登记问一下。",
        "17:30那桌还在凑，底2到3、一缺三。18:30能不能到时再加入，桌上还没定。",
    ),
    (
        "老板，今晚七点有红中麻将吗？",
        "2026-11-26T18:00:00+08:00", "19:00",
        {"game_type": "red_center_mahjong", "stake": "1", "smoke_preference": "no_smoking"},
        "七点有一桌红中，1块无烟，三缺一，你打吗？",
        "七点有一桌红中，1块无烟，一缺三，你打吗？",
    ),
], ids=["archived-delayed-table", "archived-timeout-recovery"])
def test_live_seats_override_erroneous_review_approval_before_customer_delivery(
    tmp_path, inbound, sent_at, opening, terms, wrong, corrected,
):
    """复现两次错误的审查放行，查局、修正回灌和顾客收件均走正式执行链。"""
    at = datetime.fromisoformat(sent_at)
    opening_at = datetime.fromisoformat(f"{at.date().isoformat()}T{opening}:00+08:00")
    requirement = {**terms, "start_time_kind": "scheduled", "planned_start_at": opening_at.isoformat()}
    lookup = _call("search_current_games", {"requirement": requirement})
    model = StaticAgentClient([lookup, _reply(wrong, status="waiting_user"), _reply(corrected, status="waiting_user")])
    reviewer = StaticAgentClient([
        json.dumps({"approved": True, "needs_human": False, "violations": [], "reasoning_summary": "座位数量正确",
                    "item_reviews": [{"item_id": "reply_to_user", "approved": True, "violations": [],
                        "reasoning_summary": "座位数量正确", "suggested_safe_text": text, "follow_up_commitments": []}]},
                   ensure_ascii=False)
        for text in (wrong, corrected)
    ])
    store = SQLiteAgentStore(tmp_path / "business.sqlite3")
    traces = InMemoryTraceRecorder()
    runtime = AgentRuntime(llm_client=model, store=store, trace_recorder=traces,
                           reply_self_review_enabled=True, reply_self_review_client=reviewer)
    channel = SandboxChannel(runtime, room_id="seat-evidence", identities={"host": "牌友", "guest": "顾客"},
                             archive_path=tmp_path / "chat.sqlite3")
    message = MessageEnvelope("archived-seat-claim", "guest", inbound, at, "private", AGENT_ID)

    with using_clock(lambda: at):
        game, _ = store.create_game(conversation_id=channel.private_conversation_id("host"), requirement={**requirement, "duration_hours": 4}, trace_id="seed", known_players=[{"customer_id": "host", "display_name": "牌友", "seat_count": 1}], registered_by_customer_id="host")
        result = channel.send(message)

    history = traces.get_trace(result["trace_id"])
    lookup_result, = [event.content for event in history
                      if event.step == "tool_result" and event.content.get("name") == "search_current_games"]
    match, = lookup_result["result"]["matches"]
    assert match["game"]["game_id"] == game.game_id and match["game"]["seat_summary"]["remaining_seats"] == 3
    rejected, approved = [event.content for event in history if event.step == "customer_visible_content_review_result"]
    assert rejected["raw_approved"] is True and rejected["approved"] is False
    rule = "customer_visible_contract:seat_count.current_table_mismatch"
    assert rule in rejected["item_reviews"][0]["violations"]
    assert approved["approved"] is True and not approved["item_reviews"][0]["violations"]
    retry = json.loads(model.calls[2]["messages"][-1]["content"])
    feedback, = [item["result"] for item in retry["turn_tool_evidence"]
                 if item["name"] == "customer_visible_content_review"]
    assert rule in feedback["item_reviews"][0]["violations"]
    assert rejected["item_reviews"][0]["suggested_safe_text"] == wrong
    assert feedback["item_reviews"][0]["suggested_safe_text"] == ""
    receipt, = result["archive_outputs"]
    assert receipt["text"] == corrected and receipt["recipient_id"] == "guest"
    assert receipt["source_message_id"] == message.message_id and receipt["trace_id"] == result["trace_id"]
    assert [row["text"] for row in channel.events_for("guest")] == [inbound, corrected]
    assert store.require_game(game.game_id).to_dict() == game.to_dict()


@pytest.mark.parametrize("review_enabled", [True, False])
def test_fixed_opening_reply_does_not_relabel_the_customers_own_table(tmp_path, review_enabled):
    """认真核对已登记原桌的正式回执，独审放行与关闭都不能让错误开场方式送达。"""
    at = datetime.fromisoformat("2026-11-25T19:00:00+08:00")
    opening = at.replace(minute=30)
    source = "我那桌七点半还缺几位？"
    wrong = "还是按七点半开。现在还差三位，人齐就开。"
    corrected = "原定七点半开，还差三位。到点没齐再商量。"
    model = StaticAgentClient([_reply(wrong), _reply(corrected)])
    reviewer = StaticAgentClient([json.dumps({
        "approved": True, "needs_human": False, "violations": [], "reasoning_summary": "同意",
        "item_reviews": [{"item_id": "reply_to_user", "approved": True, "violations": [], "reasoning_summary": "同意",
                          "suggested_safe_text": text, "follow_up_commitments": []}],
    }, ensure_ascii=False) for text in (wrong, corrected)])
    store = SQLiteAgentStore(tmp_path / "fixed-opening.sqlite3")
    traces = InMemoryTraceRecorder()
    runtime = AgentRuntime(store=store, llm_client=model, trace_recorder=traces, reply_self_review_enabled=review_enabled,
                           reply_self_review_client=reviewer)
    channel = SandboxChannel(runtime, room_id="fixed-opening-test", identities={"host": "顾客"}, archive_path=tmp_path / "chat.sqlite3")
    with using_clock(lambda: at):
        game, _ = store.create_game(conversation_id=channel.private_conversation_id("host"), requirement={"game_type": "hangzhou_mahjong", "stake": "1", "start_time_kind": "scheduled",
                                             "planned_start_at": opening.isoformat()}, trace_id="seed", known_players=[{"customer_id": "host", "display_name": "顾客"}], registered_by_customer_id="host")
        result = channel.send(MessageEnvelope("fixed-opening-message", "host", source, at, "private", AGENT_ID))

    assert [row["text"] for row in channel.events_for("host")] == [source, corrected]
    assert store.require_game(game.game_id).to_dict() == game.to_dict()
    events = traces.get_trace(result["trace_id"])
    decisions = [event.content["approved"] for event in events if event.step == "customer_visible_content_review_result"]
    assert decisions == ([True, True] if review_enabled else [])
    rule = "customer_visible_contract:game_start.fixed_table_opening_mode_conflict"
    feedback, = [event.content["result"] for event in events if event.step == "tool_result"
                 and rule in event.content.get("result", {}).get("violations", [])]
    assert feedback["same_table_membership_evidence"]["planned_start_at"] == opening.isoformat()
    assert not feedback["seat_claim_evidence"]


@pytest.mark.parametrize("review_enabled", [True, False])
def test_expired_planned_opening_cannot_be_delivered_as_actual_start(tmp_path, review_enabled):
    """真实查询和私聊收件复现原局仍在凑人，错误的模型批准或关闭审查均不放行。"""
    at = datetime.fromisoformat("2026-11-25T19:35:00+08:00")
    opening_at = "2026-11-25T19:30:00+08:00"
    inbound = "老板，那桌杭麻1到3档、烟都行的，现在还在凑人吗？我最早八点过一点能到，能留位吗？"
    wrong = "有一桌19:30开的，1到3档、烟都行，现在就一个人，还差三位。不过你八点过才到，人家已经开打了，要不我先帮你问问桌上能不能等你到？"
    corrected = "原定19:30那桌杭麻还在凑，差三位。你八点过才到，这桌能不能等还不确定，要我先帮你问问吗？"
    terms = {"game_type": "hangzhou_mahjong", "stake_range": {"min": 1, "max": 3}, "smoke_preference": "any"}
    lookup = _call("search_current_games", {"requirement": {"game_type": "hangzhou_mahjong",
        "stake_range": {"min": 1, "max": 3}, "start_time_kind": "asap_when_full"}, "lookup_scope": "specific_table"})
    model = StaticAgentClient([lookup, _reply(wrong, status="waiting_user"), _reply(corrected, status="waiting_user")])
    reviewer = StaticAgentClient([
        json.dumps({"approved": True, "needs_human": False, "violations": [], "reasoning_summary": "同意",
                    "item_reviews": [{"item_id": "reply_to_user", "approved": True, "violations": [],
                        "reasoning_summary": "同意", "suggested_safe_text": text, "follow_up_commitments": []}]},
                   ensure_ascii=False)
        for text in (wrong, corrected)
    ])
    store = SQLiteAgentStore(tmp_path / "business.sqlite3")
    traces = InMemoryTraceRecorder()
    runtime = AgentRuntime(llm_client=model, store=store, trace_recorder=traces,
                           reply_self_review_enabled=review_enabled, reply_self_review_client=reviewer)
    channel = SandboxChannel(runtime, room_id="archived-v4-opening", identities={"host": "牌友", "guest": "顾客"},
                             archive_path=tmp_path / "chat.sqlite3")
    message = MessageEnvelope("archived-v4-opening", "guest", inbound, at, "private", AGENT_ID)

    with using_clock(lambda: at):
        game, _ = store.create_game(conversation_id=channel.private_conversation_id("host"), requirement={**terms, "start_time_kind": "scheduled", "planned_start_at": opening_at,
                "max_duration_hours": 2.5}, trace_id="seed", known_players=[{"display_name": "牌友", "customer_id": "host", "seat_count": 1}], registered_by_customer_id="host")
        result = channel.send(message)

    history = traces.get_trace(result["trace_id"])
    lookup_result, = [event.content for event in history
                      if event.step == "tool_result" and event.content.get("name") == "search_current_games"]
    observed, = lookup_result["result"]["matches"]
    assert observed["game"]["status"] == "forming" and observed["game"]["planned_start_at"] == opening_at
    assert observed["game"]["seat_summary"]["remaining_seats"] == 3
    reviews = [event.content for event in history if event.step == "customer_visible_content_review_result"]
    assert [review["approved"] for review in reviews] == ([True, True] if review_enabled else [])
    if review_enabled:
        review_payload = json.loads(reviewer.calls[0]["messages"][-1]["content"])
        evidence, = review_payload["review_items"][0]["seat_claim_evidence"]
        assert evidence["status"] == "forming" and evidence["actual_started_at"] is None
    retry = json.loads(model.calls[2]["messages"][-1]["content"])
    rule = "customer_visible_contract:game_start.current_table_not_started"
    feedback, = [item["result"] for item in retry["turn_tool_evidence"]
                 if rule in item.get("result", {}).get("violations", [])]
    assert feedback["seat_claim_evidence"] == [{"game_id": game.game_id, "status": "forming",
        "actual_started_at": None, "planned_start_at": opening_at, "game_type": "hangzhou_mahjong",
        "remaining_seats": 3, "remaining_seats_after_join": 2, "seats_total": 4}]
    receipt, = result["archive_outputs"]
    assert receipt["text"] == corrected and receipt["recipient_id"] == "guest"
    assert receipt["source_message_id"] == message.message_id and receipt["trace_id"] == result["trace_id"]
    assert [row["text"] for row in channel.events_for("guest")] == [inbound, corrected]
    assert store.require_game(game.game_id).to_dict() == game.to_dict()


def test_start_state_guard_preserves_questions_uncertainty_and_other_table_scope():
    """到店后的不确定推测、别桌和没有实时来源的局况不由本规则代判。"""
    fact = {"game_id": "table", "status": "forming", "actual_started_at": None,
            "planned_start_at": "2026-11-25T19:30:00+08:00"}
    assert customer_visible_table_start_violations("那桌已经开打了。", [fact])
    assert customer_visible_table_start_violations("19:30那桌已经开打了。", [fact])
    for text in ("这桌已经开打了吗？", "19:30那桌还在凑，没实际开打。",
                 "19:30那桌，你是说，人家已经开打了，还是还在凑？",
                 "19:30那桌还在凑，到时候人家可能已经开打了。",
                 "19:30那桌还在凑，等你到的时候人家已经开打了。",
                 "19:30那桌还在凑，隔壁那桌已经开打了。", "20:30那桌，他说那桌已经开打了。",
                 "20:30那桌已经开打了。",
                 "19:30那桌，听说，人家已经开打了。",
                 "19:30那桌，牌友问‘那桌已经开打了’是不是真的。"):
        assert not customer_visible_table_start_violations(text, [fact]), text
    assert not customer_visible_table_start_violations("那桌已经开打了。", [{
        **fact, "status": "ready", "actual_started_at": "2026-11-25T19:34:00+08:00"}])
    assert not customer_visible_table_start_violations("那桌已经开打了。", [
        {key: value for key, value in fact.items() if key != "actual_started_at"}])
    assert not customer_visible_table_start_violations("那桌已经开打了。", [fact, {**fact, "game_id": "other"}])


@pytest.mark.parametrize(("known_table", "review_enabled"), [
    ("none", True), ("none", False), ("empty_lookup", True), ("own", True), ("lookup", True),
])
def test_current_recruiting_claim_requires_registered_table_before_reply_persistence(tmp_path, known_table, review_enabled):
    """复演明知无桌仍报凑人以及真实桌况，核对独立审查、后端落库和实际收件。"""
    at = datetime.fromisoformat("2026-11-25T19:00:00+08:00")
    inbound = "老板 刚才说帮我凑的那桌 大概几点能开 我19点41能到 打三个小时左右"
    asserted = "还没凑齐，开场也还没定。你想约几点开？"
    clarification = "你想约几点开？"
    if known_table == "lookup":
        inbound = "七点后杭麻一块那桌，人齐了吗？"
        asserted = "这桌还在凑人，还差三位。"
    elif known_table == "empty_lookup":
        asserted = "还在凑人，开场还没定。你想约几点开？"
    terms = {"game_type": "hangzhou_mahjong", "stake": 1, "start_time_kind": "asap_when_full",
             "opening_not_before_at": "2026-11-25T19:00:00+08:00"}
    no_table = known_table in {"none", "empty_lookup"}
    replies = [asserted, clarification] if no_table else [asserted]
    action_outputs = [_reply(text, status="waiting_user") for text in replies]
    if known_table in {"lookup", "empty_lookup"}:
        action_outputs.insert(0, _call("search_current_games", {"requirement": terms, "lookup_scope": "specific_table"}))
    model = StaticAgentClient(action_outputs)
    reviewer = StaticAgentClient([
        json.dumps({"approved": True, "needs_human": False, "violations": [], "reasoning_summary": "同意",
                    "item_reviews": [{"item_id": "reply_to_user", "approved": True, "violations": [],
                        "reasoning_summary": "同意", "suggested_safe_text": text, "follow_up_commitments": []}]},
                   ensure_ascii=False)
        for text in replies
    ])
    store = SQLiteAgentStore(tmp_path / "recruiting.sqlite3")
    trace_recorder = InMemoryTraceRecorder()
    runtime = AgentRuntime(llm_client=model, store=store, trace_recorder=trace_recorder,
                           reply_self_review_enabled=review_enabled, reply_self_review_client=reviewer)
    channel = SandboxChannel(runtime, room_id="recruiting-proof", identities={"guest": "顾客", "other": "牌友"},
                             archive_path=tmp_path / "chat.sqlite3")
    conversation_id = channel.private_conversation_id("guest")
    with using_clock(lambda: at):
        if not no_table:
            host = "guest" if known_table == "own" else "other"
            game, _ = store.create_game(conversation_id=channel.private_conversation_id(host), requirement=terms, trace_id="seed", known_players=[{"customer_id": host, "display_name": host}], registered_by_customer_id=host)
        result = channel.send(MessageEnvelope("current-recruiting", "guest", inbound, at, "private", AGENT_ID))
        current_tables = store.active_games()
    history = trace_recorder.get_trace(result["trace_id"])
    reviews = [event.content for event in history if event.step == "customer_visible_content_review_result"]
    assert [review["approved"] for review in reviews] == ([True] * len(replies) if review_enabled else [])
    rule = "customer_visible_contract:table_recruitment.no_registered_table"
    rejections = [event.content["result"] for event in history
                  if event.step == "tool_result" and rule in event.content.get("result", {}).get("violations", [])]
    if no_table:
        rejection, = rejections
        assert rejection["registered_table_in_private_scope"] is False
        assert not current_tables
        retry = json.loads(model.calls[-1]["messages"][-1]["content"])
        assert any(rule in item.get("result", {}).get("violations", []) for item in retry["turn_tool_evidence"])
        if known_table == "empty_lookup":
            lookup, = [event.content for event in history
                       if event.step == "tool_result" and event.content.get("name") == "search_current_games"]
            assert lookup["called"] and not lookup["error"] and lookup["result"]["matches"] == []
    else:
        assert not rejections
        assert [table.game_id for table in current_tables] == [game.game_id]
        if known_table == "lookup":
            lookup, = [event.content for event in history
                       if event.step == "tool_result" and event.content.get("name") == "search_current_games"]
            assert lookup["result"]["matches"][0]["game"]["game_id"] == game.game_id
    final_text = replies[-1]
    assistant_turn, = [turn for turn in store.recent_turns(conversation_id) if turn.role == "assistant"]
    assert assistant_turn.content == final_text and assistant_turn.metadata["delivery_status"] == "delivered"
    receipt, = result["archive_outputs"]
    assert receipt["text"] == final_text and receipt["recipient_id"] == "guest"
    assert receipt["source_message_id"] == "current-recruiting"
    assert [row["text"] for row in channel.events_for("guest")] == [inbound, final_text]
    store._connection.close()


def test_current_recruiting_claim_leaves_questions_and_other_table_scope_to_review():
    """仅识别开头独立陈述的现状，保留新局询问、未登记、引语、条件和别桌。"""
    for declaration in ("还没凑齐，开场还没定。你几点能开？", "这桌正在凑人。", "本局还没有凑齐！"):
        assert customer_visible_current_recruiting_declaration(declaration)
    for text in ("这桌几点开合适？", "这桌还没登记。你想约几点？", "这桌还没凑齐吗？", "还没凑齐，是吗？",
                 "这桌还没凑齐的话先别出发。", "还没凑齐，就再等等。", "如果人齐就开。", "你说「还没凑齐」？",
                 "另外那桌还在凑人。", "七点那桌还在凑人。", "我可以帮你凑人。"):
        assert not customer_visible_current_recruiting_declaration(text), text


@pytest.mark.parametrize("review_enabled", [True, False])
def test_reserved_seat_does_not_guarantee_play_on_arrival_without_table_lookup(tmp_path, review_enabled):
    """已登记本人席位、同轮无查局，审查漏判也不可把还缺三人发成到店就能打。"""
    created = datetime.fromisoformat("2026-11-26T11:37:00+08:00")
    at = datetime.fromisoformat("2026-11-26T11:55:00+08:00")
    inbound = "老板 我这边路上有点堵 原先说的钟点可能晚个十几分钟 凑的那桌人齐了先开 我到了就上"
    wrong = "行，位置给你留着，到了直接上桌。"
    corrected = "位子还在。这桌还差三位，得等人齐。"
    model = StaticAgentClient([_reply(wrong), _reply(corrected)])
    reviewer = StaticAgentClient([
        json.dumps({"approved": True, "needs_human": False, "violations": [], "reasoning_summary": "同意",
                    "item_reviews": [{"item_id": "reply_to_user", "approved": True, "violations": [],
                        "reasoning_summary": "同意", "suggested_safe_text": text, "follow_up_commitments": []}]},
                   ensure_ascii=False)
        for text in (wrong, corrected)
    ])
    store = SQLiteAgentStore(tmp_path / "arrival-readiness.sqlite3")
    traces = InMemoryTraceRecorder()
    runtime = AgentRuntime(llm_client=model, store=store, trace_recorder=traces,
                           reply_self_review_enabled=review_enabled, reply_self_review_client=reviewer)
    channel = SandboxChannel(runtime, room_id="arrival-readiness", identities={"guest": "顾客"},
                             archive_path=tmp_path / "chat.sqlite3")
    terms = {"game_type": "sichuan_mahjong", "start_time_kind": "asap_when_full", "smoke_preference": "no_smoking",
             "stake_range": {"min": 0.5, "max": 1}}
    with using_clock(lambda: created):
        game, _ = store.create_game(conversation_id=channel.private_conversation_id("guest"), requirement=terms, trace_id="previous-create", known_players=[{"customer_id": "guest", "display_name": "顾客"}], registered_by_customer_id="guest")
    with using_clock(lambda: at):
        result = channel.send(MessageEnvelope("late-notice", "guest", inbound, at, "private", AGENT_ID))

    if review_enabled:
        payload = expand_review_transport_references(
        json.loads(reviewer.calls[0]["messages"][-1]["content"]),
        system_message=reviewer.calls[0]["messages"][:-1],
    )
        item, = payload["review_items"]
        assert "seat_claim_evidence" not in item
        assert item["same_table_membership_evidence"] == {
            "game_id": game.game_id, "game_type": "sichuan_mahjong", "smoke_preference": "no_smoking",
            "stake_label": "0.5～1元", "planned_start_at": None, "participation_already_recorded": True,
            "status": "forming", "remaining_seats": 3, "actual_started_at": None,
        }
    assert len(reviewer.calls) == (2 if review_enabled else 0)
    history = traces.get_trace(result["trace_id"])
    tool_events = [event.content for event in history if event.step == "tool_result"]
    assert {tool["name"] for tool in tool_events} == {"customer_visible_content_review"}
    violation = "customer_visible_contract:table_readiness.unverified_arrival_play"
    feedback, = [tool["result"] for tool in tool_events if violation in tool["result"].get("violations", ())]
    assert feedback["same_table_membership_evidence"]["participation_already_recorded"] is True
    assert feedback["same_table_membership_evidence"]["remaining_seats"] == 3
    receipt, = result["archive_outputs"]
    assert receipt["text"] == corrected and receipt["recipient_id"] == "guest"
    assert receipt["source_message_id"] == "late-notice" and receipt["trace_id"] == result["trace_id"]
    assert [row["text"] for row in channel.events_for("guest")] == [inbound, corrected]
    assert store.require_game(game.game_id).to_dict() == game.to_dict()
    store._connection.close()


def test_reserved_seat_arrival_guard_preserves_uncertainty_conditions_and_scope():
    """当前原桌缺人的无条件承诺触发规则，明确等待、疑问和别桌不继承此桌局况。"""
    fact = {"game_id": "table", "status": "forming", "remaining_seats": 2,
            "participation_already_recorded": True, "actual_started_at": None}
    for text in ("行，位置给你留着，到了直接上桌。", "你到店就可以开打。", "你们一到就能打牌。", "过来就能开局。"):
        assert customer_visible_arrival_play_violations(text, fact) == ["table_readiness.unverified_arrival_play"]
    for text in ("等人齐了，你到了直接上桌。", "你到了先等人齐，再打。", "如果四个人都来了，你到了就能打。",
                 "你到了就能开打吗？", "你到了就能开打，是吗？", "你到了不一定就能打。",
                 "另一桌，你到店就能打。", "他说「到了直接上桌」，我再核实下。", "这桌还差三位，人齐再开。"):
        assert not customer_visible_arrival_play_violations(text, fact), text
    for inapplicable in (None, {**fact, "status": "ready", "remaining_seats": 0},
                         {**fact, "actual_started_at": "2026-11-26T19:08:00+08:00"},
                         {**fact, "participation_already_recorded": False}):
        assert not customer_visible_arrival_play_violations("你一到就能开打。", inapplicable)


def test_actual_start_survives_search_transport_without_private_attendee_data():
    """压缩查询只保留计划和实际两个时间证据，屏蔽到店名单及订房身份。"""
    actual = "2026-11-25T19:34:00+08:00"
    planned = "2026-11-25T19:30:00+08:00"
    raw = {"name": "search_current_games", "called": True, "allowed": True, "result": {"matches": [{"game": {
        "game_id": "table", "status": "ready", "planned_start_at": planned, "actual_started_at": actual,
        "actual_attendee_ids": ["private-attendee"], "play_reservation_id": "private-reservation",
    }}]}}
    projected = compact_tool_result_dict(raw)["result"]["matches"][0]["game"]
    assert projected == {"game_id": "table", "status": "ready", "planned_start_at": planned,
                         "actual_started_at": actual, "requirement": {}}


@pytest.mark.parametrize(("agreed", "review_enabled"), [(False, True), (False, False), (True, True)])
def test_live_0151_duration_fit_requires_same_table_agreement(tmp_path, agreed, review_enabled):
    """原句下时长不实被重写，已约相同时间及明确待定说法可以真实送达。"""
    at = datetime.fromisoformat("2026-11-26T09:39:30+08:00")
    at_table = "2026-11-26T18:30:00+08:00"
    until = "2026-11-26T23:30:00+08:00"
    inbound = "老板 那桌人齐开的杭麻1块底还有位吗 我六点半到能打到十一点半 烟都行"
    wrong = ("那桌现在1个人，还差3个，人齐就开。你六点半到、打到十一点半这个时长没问题，"
             "不过这桌是人齐开，不保证会等你到六点半，也没有固定开局时间——"
             "你到时候来能不能正好赶上我得看当时凑没凑齐。要来的话尽早过来呗？")
    corrected = "那桌现在一人还差三位，人齐就开。你六点半到、能打到十一点半，这桌还没约多久，到时也得看还有没有位。"
    confirmed = "那桌现在一个，还差三位。你六点半到、打到十一点半这个时长没问题，已经约了五个钟头。"
    terms = {"game_type": "hangzhou_mahjong", "stake": 1, "start_time_kind": "asap_when_full"}
    if agreed:
        inbound = inbound.replace("人齐开的", "六点半开的")
        terms.update(start_time_kind="scheduled", planned_start_at=at_table)
    first = confirmed if agreed else wrong
    delivered = confirmed if agreed else corrected
    replies = [_reply(first, status="completed")]
    if not agreed:
        replies.append(_reply(corrected, status="completed"))
    main = StaticAgentClient([_call("search_current_games", {"lookup_scope": "specific_table", "requirement": terms}), *replies])
    reviewer = StaticAgentClient([json.dumps({
        "approved": True, "needs_human": False, "violations": [], "reasoning_summary": "仍有空位",
        "item_reviews": [{"item_id": "reply_to_user", "approved": True, "violations": [],
                          "suggested_safe_text": text, "follow_up_commitments": []}],
    }, ensure_ascii=False) for text in ([first] if agreed else [first, corrected])])
    store = SQLiteAgentStore(tmp_path / "table-duration.sqlite3")
    traces = InMemoryTraceRecorder()
    runtime = AgentRuntime(llm_client=main, store=store, trace_recorder=traces,
                           reply_self_review_enabled=review_enabled, reply_self_review_client=reviewer)
    channel = SandboxChannel(runtime, room_id="duration-fit", identities={"host": "牌友", "guest": "顾客"},
                             archive_path=tmp_path / "chat.sqlite3")
    message = MessageEnvelope("archived-0151-duration", "guest", inbound, at, "private", AGENT_ID)
    with using_clock(lambda: at):
        game, _ = store.create_game(conversation_id=channel.private_conversation_id("host"), requirement=terms | ({"duration_hours": 5} if agreed else {}), trace_id="seed", known_players=[{"customer_id": "host", "display_name": "牌友"}], registered_by_customer_id="host")
        result = channel.send(message)

    history = traces.get_trace(result["trace_id"])
    query, = [event.content["result"] for event in history if event.step == "tool_result"
                and event.content.get("name") == "search_current_games"]
    option, = query["matches"]
    assert option["game"]["game_id"] == game.game_id and option["game"]["seat_summary"]["remaining_seats"] == 3
    expected_evidence = {"game_id": game.game_id, "agreed_duration_hours": 5 if agreed else None,
                         "agreed_end_at": until if agreed else None, "planned_start_at": at_table if agreed else None}
    if review_enabled:
        payload = expand_review_transport_references(
        json.loads(reviewer.calls[0]["messages"][-1]["content"]),
        system_message=reviewer.calls[0]["messages"][:-1],
    )
        review_item, = payload["review_items"]
        assert review_item["table_duration_fit_evidence"] == expected_evidence
    else:
        assert not reviewer.calls
    rule = "customer_visible_contract:table_duration.unverified_fit"
    rejections = [event.content["result"] for event in history if event.step == "tool_result"
                  and event.content.get("name") == "customer_visible_content_review"
                  and rule in event.content.get("result", {}).get("violations", [])]
    if agreed:
        assert not rejections
    else:
        rejected, = rejections
        assert rejected["table_duration_fit_evidence"] == expected_evidence
        replanned = json.loads(main.calls[2]["messages"][-1]["content"])
        feedback, = [item["result"] for item in replanned["turn_tool_evidence"]
                     if rule in item.get("result", {}).get("violations", [])]
        assert feedback["table_duration_fit_evidence"] == expected_evidence
    receipt, = result["archive_outputs"]
    assert receipt["text"] == delivered and receipt["source_message_id"] == message.message_id
    assert [row["text"] for row in channel.events_for("guest")] == [inbound, delivered]
    assert store.require_game(game.game_id).to_dict() == game.to_dict()
    store._connection.close()


@pytest.mark.parametrize("review_enabled", [True, False])
@pytest.mark.parametrize("case, at, previous, previous_reply, inbound, wrong, corrected", [
    (
        "0402", "2026-11-25T19:35:00+08:00",
        "老板，一底到三底都行，你帮我组一桌吧。我七点四十能到。",
        "稍等一下",
        "老板，我七点四十到不了，最早八点十分左右。你帮我组的那桌，现在几个人了？",
        "现在还是你一个，还差三个人。",
        "你那桌还没登记。你想打哪种麻将？",
    ),
    (
        "0146", "2026-11-25T19:05:00+08:00",
        "371那桌是七点半开 底0.5吗 打到几点 现在还能搭一桌吗",
        "那桌的档位和打到几点我这边确认不了。现在暂时没查到能搭的桌，要不我帮你组一桌？",
        "老板那桌七点半的组起来没有 有合适的吗 我最多打到十一点",
        "七点半那桌现在还是你一位，还差三个人，仍在凑人。你最多打到十一点，这桌目前还没定打多久，等人齐了再确认时长。",
        "七点半那桌现在是一个人，还差三位。这桌还没定打多久，你的位置也还没确认。",
    ),
], ids=["0402-misattributed-commission", "0146-misattributed-named-table"])
def test_v6_pending_invite_cannot_be_delivered_as_own_seat(
    tmp_path, case, at, previous, previous_reply, inbound, wrong, corrected, review_enabled,
):
    """待发邀约不能证明客户占席。查到另桌后，只发送已查实的不带归属的局况。"""
    stamp = datetime.fromisoformat(at)
    opening = "2026-11-25T19:30:00+08:00"
    simulated_steps = [] if case == "0402" else [_call("record_user_memory", {"task_memories": [{
        "customer_id": "guest", "memory_type": "preference", "scope": "current_task",
        "field": "max_duration_hours", "value": 2.5, "evidence": "我最多打到十一点",
        "confidence": 0.9, "risk_level": "low",
    }]})]
    lookup = [] if case == "0402" else [_call("search_current_games", {"lookup_scope": "specific_table",
        "requirement": {"start_time": "19:30", "planned_start_at": opening, "start_time_kind": "scheduled",
                        "stake": "0.5"}})]
    model = StaticAgentClient([*simulated_steps, _reply(wrong), *lookup,
                               _reply(corrected, status="waiting_user" if case == "0402" else "completed")])
    reviewer = StaticAgentClient([json.dumps({
        "approved": True, "needs_human": False, "violations": [], "reasoning_summary": "座位数量正确",
        "item_reviews": [{"item_id": "reply_to_user", "approved": True, "violations": [],
                          "reasoning_summary": "座位数量正确",
                          "suggested_safe_text": draft, "follow_up_commitments": []}],
    }, ensure_ascii=False) for draft in (wrong, corrected)])
    store = SQLiteAgentStore(tmp_path / "own-seat.sqlite3")
    traces = InMemoryTraceRecorder()
    runtime = AgentRuntime(llm_client=model, store=store, trace_recorder=traces,
                           reply_self_review_enabled=review_enabled, reply_self_review_client=reviewer)
    channel = SandboxChannel(runtime, room_id="own-seat", identities={"host": "牌友", "guest": "顾客"},
                             archive_path=tmp_path / "chat.sqlite3")
    when = datetime.fromisoformat("2026-11-25T19:02:00+08:00" if case == "0402" else "2026-11-25T19:00:00+08:00")
    if case == "0402":
        channel.deliver_private_history(MessageEnvelope("previous", "guest", previous, when, "private", AGENT_ID))
        channel.deliver_private_history(MessageEnvelope("previous-reply", OWNER_ID, previous_reply, when, "private", "guest"))
        prior_visible = [previous, previous_reply]
    else:
        board = "371 七点半 0.5"
        channel.deliver_group_history(MessageEnvelope("prior-board", "host", board,
            datetime.fromisoformat("2026-11-25T18:20:11+08:00"), "group", channel.room_id))
        channel.deliver_group_history(MessageEnvelope("previous", "guest", previous, when,
            "group", channel.room_id, quoted_message_id="prior-board"))
        channel.publish_owner(kind="group", recipient_id=channel.room_id, text=previous_reply,
                              sent_at=when, message_id="previous-reply", source_message_id="previous")
        prior_visible = [board, previous, previous_reply]
    with using_clock(lambda: datetime.fromisoformat("2026-11-25T19:00:00+08:00")):
        game, _ = store.create_game(conversation_id=channel.private_conversation_id("host"), requirement={"start_time_kind": "scheduled", "planned_start_at": opening, "stake": 0.5}, trace_id="seed", known_players=[{"customer_id": "host", "display_name": "牌友"}], registered_by_customer_id="host")
        drafts, _ = store.create_invite_drafts(game_id=game.game_id, trace_id="seed",
            invitations=[{"customer_id": "guest", "display_name": "顾客", "message_text": "七点半那桌，你打吗？"}])
    with using_clock(lambda: stamp):
        result = channel.send(MessageEnvelope("current", "guest", inbound, stamp, "private", AGENT_ID))
    payload = json.loads(model.calls[0]["messages"][-1]["content"])
    assert payload["active_game_visible_summaries"] == []
    assert payload.get("sender_active_game_memberships", []) == []
    assert store.invite_drafts[drafts[0].draft_id].status.value == "pending_approval"
    assert store.require_game(game.game_id).remaining_seats() == 3
    assert [claim["contact_id"] for claim in store.require_game(game.game_id).seat_claims()] == ["host"]
    history = traces.get_trace(result["trace_id"])
    successful_tools = [event.content["name"] for event in history
                        if event.step == "tool_result" and event.content.get("name") != "customer_visible_content_review"
                        and event.content.get("called") and event.content.get("allowed") and not event.content.get("error")]
    assert successful_tools == (["record_user_memory", "search_current_games"] if case == "0146" else [])
    rule = "customer_visible_contract:table_recruitment.no_registered_table"
    feedback = json.loads(model.calls[len(simulated_steps) + 1]["messages"][-1]["content"])["turn_tool_evidence"]
    assert any(rule in item.get("result", {}).get("violations", []) for item in feedback)
    rejection, = [event.content["result"] for event in history
                  if event.step == "tool_result" and rule in event.content.get("result", {}).get("violations", [])]
    assert rejection["registered_table_in_private_scope"] is False
    assert not rejection["seat_claim_evidence"] and "same_table_membership_evidence" not in rejection
    if lookup:
        reply_payload = json.loads(model.calls[-1]["messages"][-1]["content"])
        current_lookup, = [item["result"] for item in reply_payload["turn_tool_evidence"]
                           if item["name"] == "search_current_games"]
        assert [row["game"]["game_id"] for row in current_lookup["matches"]] == [game.game_id]
    receipt, = result["archive_outputs"]
    assert receipt["text"] == corrected and receipt["recipient_id"] == "guest"
    assert receipt["source_message_id"] == "current" and receipt["trace_id"] == result["trace_id"]
    assert [row["text"] for row in channel.events_for("guest")] == [*prior_visible, inbound, corrected]
    assert len(reviewer.calls) == (2 if review_enabled else 0)
    store._connection.close()


def test_own_seat_fact_uses_effective_write_and_preserves_other_reply_scopes(tmp_path):
    """实际席位和成功回执允许本人席位描述，非断言及未绑定回复沿用原合同。"""
    at = datetime.fromisoformat("2026-11-25T19:05:00+08:00")
    opening = "2026-11-25T19:30:00+08:00"
    store = SQLiteAgentStore(tmp_path / "own-seat-controls.sqlite3")
    private = UserMessage("private", "guest", "顾客", "那桌现在几个人了？")
    terms = {"start_time_kind": "scheduled", "planned_start_at": opening}
    with using_clock(lambda: at):
        game, _ = store.create_game(conversation_id="host", requirement=terms, trace_id="seed", known_players=[{"customer_id": "host", "display_name": "牌友"}], registered_by_customer_id="host")
        other, _ = store.create_game(conversation_id="other", requirement=terms, trace_id="seed", known_players=[{"customer_id": "other", "display_name": "别人"}], registered_by_customer_id="other")
        visible = [{"game_id": game.game_id}]
        fact = own_seat_fact_for_private_reply(store, private, visible, [], [])
        wrong = "七点半那桌现在还是你一位，还差三个人。"
        assert customer_visible_own_seat_violations(wrong, fact) == ["seat_claim.customer_membership_unverified"]
        for text in (
            "七点半那桌现在一个人，还差三位。",
            "如果你参加，就是两个人，还差两个。",
            "七点半那桌现在还是你一位，还差三个人吗？",
            "七点半那桌现在还是你一位，还差三个人，对吗？",
            "「七点半那桌现在还是你一位，还差三个人」是你问的吗？",
            "八点那桌现在还是你一位，还差三个人。",
            "还没帮你确认席位，先等等。",
        ):
            assert not customer_visible_own_seat_violations(text, fact)
        assert own_seat_fact_for_private_reply(store, private, [*visible, {"game_id": other.game_id}], [], []) is None
        for metadata in ({"source": "group"}, {"source": "group_private_continuation"}, {"input_source": "system_trigger"}):
            non_private = UserMessage("other-channel", "guest", "顾客", private.text, metadata=metadata)
            assert own_seat_fact_for_private_reply(store, non_private, visible, [], []) is None
        denied_lookup = {"name": "search_current_games", "called": True, "allowed": False, "error": "denied"}
        assert own_seat_fact_for_private_reply(store, private, visible, [denied_lookup], []) is None
        pending_reply = {"name": "record_candidate_reply", "called": True, "allowed": True,
                         "result": {"recorded_status": "interested", "game": {"game_id": game.game_id}}}
        assert own_seat_fact_for_private_reply(store, private, [], [pending_reply], []) is None
        stale_confirmation = {**pending_reply, "result": {**pending_reply["result"], "recorded_status": "confirmed"}}
        assert own_seat_fact_for_private_reply(store, private, [], [stale_confirmation], []) == fact
        store.create_invite_drafts(game_id=game.game_id, trace_id="invite", invitations=[{
            "customer_id": "guest", "display_name": "顾客", "message_text": "七点半那桌，你打吗？",
        }])
        outcome = ToolGateway(store).execute(ToolCall("join_game", {
            "game_id": game.game_id, "customer_id": "guest", "display_name": "顾客", "seat_count": 1,
        }, reason="确认本人报名"), trace_id="join", sender_id="guest", sender_name="顾客",
            conversation_id="private", source_message_id="user-confirmation", step_index=1)
        assert outcome.called and outcome.allowed and outcome.result.get("recorded_status") == "confirmed"
        receipt = compact_tool_result_dict(outcome.to_dict())
        has_seat = own_seat_fact_for_private_reply(store, private, visible, [], [])
        assert has_seat["participation_already_recorded"] is True
        assert own_seat_fact_for_private_reply(store, private, [], [denied_lookup, receipt], []) == has_seat
        host = UserMessage("host", "host", "牌友", "现在几个人了？")
        host_only = own_seat_fact_for_private_reply(store, host, [{"game_id": other.game_id}], [], [])
        assert host_only["participation_already_recorded"] is False
        organizer = UserMessage("other", "other", "别人", "现在几个人了？")
        organizer_only = own_seat_fact_for_private_reply(store, organizer, [{"game_id": other.game_id}], [], [])
        assert store.require_game(other.game_id).remaining_seats() == 3
        assert not customer_visible_own_seat_violations("七点半那桌现在就你一个，还差三人。", organizer_only)
    store._connection.close()


@pytest.mark.parametrize("already_participating", [False, True])
def test_v8_known_table_heading_needs_actual_customer_seat_before_reply(tmp_path, already_participating):
    """真实 V8 0151 草稿只有在本人确实占了本桌时，才可沿用「现在就你一个」。"""
    stamp = datetime.fromisoformat("2026-11-26T18:35:00+08:00")
    opening = "2026-11-26T19:30:00+08:00"
    inbound = "老板 七点半那桌杭麻无烟的 我七点能到 打到十点半 帮我留一个"
    wrong = "七点半那桌杭麻无烟的找到了，1～3元，现在就你一个，还缺三位。这桌现在还没约定打多久，可能到不了十点半。你要不要先按这桌来？"
    corrected = wrong.replace("现在就你一个", "现在一个人")
    store = SQLiteAgentStore(tmp_path / "v8-guest-seat.sqlite3")
    organizer = "guest" if already_participating else "host"
    with using_clock(lambda: stamp):
        game, _ = store.create_game(conversation_id="host", trace_id="seed", requirement={"game_type": "hangzhou_mahjong",
                "start_time_kind": "scheduled", "planned_start_at": opening, "stake_range": {"min": 1, "max": 3},
                "smoke_preference": "no_smoking", "max_duration_hours": 2.5}, known_players=[{"customer_id": organizer, "display_name": "顾客"}], registered_by_customer_id=organizer)
    main = StaticAgentClient([
        _call("search_current_games", {"lookup_scope": "specific_table", "requirement": {
            "game_type": "hangzhou_mahjong", "smoke_preference": "no_smoking", "start_time": "19:30",
            "start_time_kind": "scheduled",
        }}),
        _reply(wrong, status="waiting_user"), _reply(corrected, status="waiting_user"),
    ])
    reviewer = StaticAgentClient([json.dumps({
        "approved": True, "needs_human": False, "violations": [], "reasoning_summary": "离线控制放行",
        "item_reviews": [{"item_id": "reply_to_user", "approved": True, "violations": [],
                          "reasoning_summary": "离线控制放行", "suggested_safe_text": draft,
                          "follow_up_commitments": []}],
    }, ensure_ascii=False) for draft in (wrong, corrected)])
    traces = InMemoryTraceRecorder()
    runtime = AgentRuntime(llm_client=main, store=store, trace_recorder=traces,
                           reply_self_review_enabled=True, reply_self_review_client=reviewer)
    channel = SandboxChannel(runtime, room_id="v8-guest-seat", identities={"host": "牌友", "guest": "顾客"},
                             archive_path=tmp_path / "chat.sqlite3")
    with using_clock(lambda: stamp):
        result = channel.send(MessageEnvelope("v8-0151", "guest", inbound, stamp, "private", AGENT_ID))
    response = wrong if already_participating else corrected
    assert result["final_reply"] == response
    receipt, = result["archive_outputs"]
    assert receipt["source_message_id"] == "v8-0151" and receipt["text"] == response
    evidence = json.loads(reviewer.calls[0]["messages"][-1]["content"])["review_items"][0]["same_table_membership_evidence"]
    assert evidence["game_id"] == game.game_id and evidence["participation_already_recorded"] is already_participating
    assert [row["contact_id"] for row in store.require_game(game.game_id).seat_claims()] == [organizer]
    rule = "customer_visible_contract:seat_claim.customer_membership_unverified"
    feedback = [event.content["result"] for event in traces.get_trace(result["trace_id"])
                if event.step == "tool_result" and rule in event.content.get("result", {}).get("violations", [])]
    assert len(feedback) == (0 if already_participating else 1)
    if feedback:
        assert feedback[0]["same_table_membership_evidence"] == evidence
        for unbound in (wrong.replace("杭麻", "川麻"), wrong.replace("七点半", "八点半"),
                        wrong.replace("无烟", "有烟"), wrong.replace("1～3元", "5～6元"),
                        wrong.replace("现在就你一个", "要是现在就你一个"), "「" + wrong + "」"):
            assert not customer_visible_own_seat_violations(unbound, evidence)


@pytest.mark.parametrize("code", ["venue_write_not_authorized", "participation_terms_changed"])
@pytest.mark.parametrize("mode", ["denied", "history_only", "missing_target", "existing_seat", "successful_write"])
def test_reply_review_uses_current_unresolved_seat_denial_for_same_table(mode, code):
    """只用本轮正式拒绝和目标桌，旧拒绝不能压过真实报名或现有席位。"""
    _, context = main_context()
    denied = {"name": "join_game", "called": False, "allowed": False, "error": "报名未执行", "result": {
        "validation_error": {"code": code, "scope": "participate", "game_id": "current-table"},
    }}
    context["turn_tool_evidence"] = [denied]
    if mode == "history_only":
        context["previous_tool_results"] = context.pop("turn_tool_evidence")
    elif mode == "missing_target":
        denied["result"]["validation_error"].pop("game_id")
    elif mode == "existing_seat":
        context["sender_active_game_memberships"] = [
            {"game_id": "current-table", "participant_status": "confirmed", "participation_already_recorded": True},
        ]
    elif mode == "successful_write":
        context["turn_tool_evidence"].append({"name": "join_game", "called": True, "allowed": True})
    message = UserMessage("dm", "guest", "顾客", "就这桌，给我留一个。")
    text = "你那一位已经有了。"
    action = AgentAction(goal="回顾客现有席位", objective_status="completed", reasoning_summary="", reply_to_user=text)
    payload = build_reply_self_review_payload(message=message, action=action, context_payload=context,
        review_scope="reply_to_user", review_items=[{"item_id": "reply_to_user", "recipient_id": "guest", "text": text}])
    evidence = payload["semantic_fidelity_contract"].get("seat_registration_evidence")
    assert evidence == ({"game_id": "current-table", "write_status": "not_executed",
                         "authorization_status": "not_verified"} if mode == "denied" else None)


def test_review_treats_only_candidate_search_and_customer_cutoff_as_read_only():
    """零候选是查询结果，顾客指定时刻本身不证明已开始联系或已安排跟进。"""
    _, context = main_context()
    message = UserMessage(conversation_id="direct-ask-only", sender_id="customer", sender_name="客户",
                          text="帮我问问有没有人愿意凑一桌，我等到8点半没信就算了", message_id="ask-only")
    context["turn_tool_evidence"] = [{"name": "search_customers", "called": True, "allowed": True,
                                     "error": None, "result": {"candidates": []}}]
    text = "暂时没问着人，到8点半没信就算了。"
    action = AgentAction(goal="只查现有意向", objective_status="completed", reasoning_summary="", reply_to_user=text)
    payload = build_reply_self_review_payload(message=message, action=action, context_payload=context,
        review_scope="reply_to_user", review_items=[{"item_id": "reply_to_user", "recipient_id": "customer", "text": text}])
    assert payload["turn_tool_evidence"][0]["result"] == {"candidates": []}
    assert payload["follow_up_commitment_evidence"] == []
    rule = next(rule for rule in payload["semantic_fidelity_contract"]["rules"] if rule.startswith("search_customers"))
    assert "零结果也不能说没问着人" in rule
    assert "截止不等于店家已安排" in rule


def test_main_and_review_contracts_share_direct_reply_and_nonfixed_confirmation_rules():
    message, context = main_context()
    main = context["planning_contract"]["tool_selection_hints"]["final_customer_reply"]
    text = "七点还差一位，要给你留吗？"
    action = AgentAction(goal="介绍现成局并等客户决定", objective_status="waiting_user",
                         reasoning_summary="", reply_to_user=text)
    review = build_reply_self_review_payload(message=message, action=action, context_payload=context,
        review_scope="reply_to_user", review_items=[{"item_id": "reply_to_user", "recipient_id": "customer", "text": text}])
    fidelity = review["semantic_fidelity_contract"]
    rules = "\n".join(fidelity["rules"])
    assert "不依赖后续润色" in main
    assert "不绑定唯一句式" in main and "不绑定唯一结尾" in rules
    assert "已明确且未变化" in main and "已明确且未变化" in rules
    assert fidelity["allow_known_user_echo_omission"] is True
    assert fidelity["narrow_reply_must_not_add_unrequested_status_or_confirmation"] is True
    assert "偶尔复述" in rules and "风格瑕疵" in rules
    assert review["action_boundary"]["turn_state_semantics"]["current_user_answer_requirement"] == "required"


@pytest.mark.parametrize("mode", ["clarify", "notice_pending", "unsupported_promise"])
def test_rev11_0437_missing_gameplay_keeps_full_notice_pending_without_starting_work(tmp_path, mode):
    """用真实私聊与查询复现缺玩法，核对两模型合同以及下游通知仍无回执。"""
    at = datetime.fromisoformat("2026-11-25T19:02:00+08:00")
    opening = "2026-11-25T19:30:00+08:00"
    current = "七点半开可以 打到十点左右 组好了跟我说一声"
    clarification = "这桌打什么玩法？"
    pending = "这桌打什么玩法？凑齐的提醒现在还没安排。"
    promise = "凑齐我一定告诉你。"
    expected = pending if mode == "notice_pending" else clarification
    replies = [(clarification + promise, [{"quote": promise, "kind": "match_notification", "arrangement_ref": None}])
               ] if mode == "unsupported_promise" else []
    replies.append((expected, []))
    stakes = {"min": 1, "max": 3}
    model = StaticAgentClient([
        _call("search_current_games", {"lookup_scope": "personal", "requirement": {
            "stake_range": stakes, "smoke_preference": "any", "planned_start_at": opening, "start_time_kind": "scheduled"}}),
        *[_reply(text, status="waiting_user") for text, _ in replies],
    ])
    reviewer = StaticAgentClient([json.dumps({
        "approved": True, "needs_human": False, "violations": [], "reasoning_summary": "检查缺项和通知",
        "item_reviews": [{"item_id": "reply_to_user", "approved": True, "violations": [],
                          "reasoning_summary": "检查缺项和通知", "suggested_safe_text": text,
                          "follow_up_commitments": claims}],
    }, ensure_ascii=False) for text, claims in replies])
    availability = StaticAgentClient([json.dumps({
        "clock_role": "other", "clock_roles": [{"clock_ref": 1, "role": "opening"}, {"clock_ref": 2, "role": "play_until"}],
        "lookup_scope": "personal", "opening_window": {"start_at": opening, "end_at": opening},
        "accepted_stake_range": stakes, "known_cap_score": None, "has_fixed_opening_authority": True,
        "opening_customer_ref": 5, "current_ref": 5, "supporting_customer_refs": [1, 3, 5],
    })])
    store = SQLiteAgentStore(tmp_path / "delegation.sqlite3")
    trace = InMemoryTraceRecorder()
    runtime = AgentRuntime(llm_client=model, store=store, trace_recorder=trace, table_availability_client=availability,
                           reply_self_review_enabled=True, reply_self_review_client=reviewer)
    channel = SandboxChannel(runtime, room_id="blocked-table-notice", identities={"guest": "顾客", "other": "其他人"},
                             archive_path=tmp_path / "chat.sqlite3")
    previous = at.replace(minute=0)
    history = [
        ("guest", AGENT_ID, "老板晚上好 现在这个点还有位吗 底注1到3都行"),
        (OWNER_ID, "guest", "现在这个点没有能搭的底注1-3的桌诶，要不我帮你组一桌？"),
        ("guest", AGENT_ID, "老板 组局的事我这边能到 今晚七点十五到店 最晚只能打到十点 底注1到3都行 有烟无烟无所谓 组好了跟我说一声"),
        (OWNER_ID, "guest", "七点十五以后现在没有能搭的现成桌。你这最晚十点走，得定个具体开场钟点我才好帮你组——七点半开、打到十点左右，可以吗？"),
    ]
    with using_clock(lambda: previous):
        store.activate_task_context(conversation_id=channel.private_conversation_id("guest"), customer_id="guest",
                                    trace_id="seed-original-task", activity_at=previous, started_at=previous, reason="fixture",
                                    force_new=True, archive_previous=True)
        for index, (sender, recipient, text) in enumerate(history, 1):
            channel.deliver_private_history(MessageEnvelope(f"prior-{index}", sender, text, previous, "private", recipient))
    with using_clock(lambda: at):
        result = channel.send(MessageEnvelope("current", "guest", current, at, "private", AGENT_ID))
        assert not any((store.games, store.invite_drafts, store.waiting_demands, store.outbound_message_drafts,
                        store.scheduled_tasks, store.task_memories))
    assert result["status"] == "waiting_user" and result["final_reply"] == expected
    receipt, = result["archive_outputs"]
    assert (receipt["recipient_id"], receipt["source_message_id"], receipt["text"]) == ("guest", "current", expected)
    assert not channel.events_for("other")
    events = trace.get_trace(result["trace_id"])
    lookup, = [event.content for event in events if event.step == "tool_result"
               and event.content.get("name") == "search_current_games"]
    assert lookup["called"] and lookup["allowed"] and not lookup["result"]["matches"]
    assert lookup["result"]["requirement"]["planned_start_at"] == opening
    assert all(event.content.get("call", {}).get("name") == "search_current_games"
               for event in events if event.step == "tool_called")
    review_events = [event.content for event in events if event.step == "customer_visible_content_review_result"]
    if mode == "unsupported_promise":
        assert review_events[0]["raw_approved"] and not review_events[0]["approved"]
        assert "unsupported_follow_up_commitment" in review_events[0]["item_reviews"][0]["violations"]
    assert review_events[-1]["approved"]
    main_messages = model.calls[0]["messages"]
    review_messages = reviewer.calls[-1]["messages"]
    main_contract = read_main_agent_system_contract(main_messages[0])["planning_contract"]["game_query_strategy_contract"]
    payload = expand_review_transport_references(
        json.loads(review_messages[-1]["content"]),
        system_message=review_messages[:-1],
    )
    key = "notice_depends_on_game_creation"
    rules = main_contract["delegation_acceptance"]["progress_review"]
    assert payload["game_query_strategy_contract"]["delegation_acceptance"]["progress_review"][key] == rules[key]
    assert any(key in rule for rule in payload["semantic_fidelity_contract"]["rules"])
    assert payload["action_boundary"]["turn_state_semantics"]["current_user_answer_requirement"] == "required"
    assert payload["follow_up_commitment_evidence"] == []
    assert any(key in rule for rule in payload["semantic_fidelity_contract"]["rules"])
    store._connection.close()


def test_future_flexible_opening_handoff_preserves_delegation_and_does_not_place_early(tmp_path):
    """有未来时段的人齐开暂不落库，实际送达澄清，明确约定后再建；普通人齐开继续可用。"""
    at = datetime.fromisoformat("2026-11-26T09:37:00+08:00")
    fixed_at = "2026-11-26T13:00:00+08:00"
    window = {"start_at": "2026-11-26T12:00:00+08:00", "end_at": "2026-11-26T18:00:00+08:00"}
    terms = {"game_type": "hangzhou_mahjong", "stake": 1}
    first = "老板 那就人齐了开吧 午后都行 一点底杭麻"
    handoff = "午后暂时没找到能搭的现成桌。人齐开可能提前，你愿意定个午后的开场时间吗？"
    confirmation = "那下午一点开吧，帮我组一桌。"
    receipt = "好，下午一点这桌记上了，还差三位。"
    now_request = "老板帮我组一桌一块底杭麻，人齐就开。"
    now_receipt = "好，给你记上了，人齐开，还差三位。"

    def create_args(customer, name, requirement):
        return {"requirement": requirement, "known_players": [{"customer_id": customer, "display_name": name}]}

    class ShopClient(StaticAgentClient):
        """普通人齐开沿用真实回执的局号完成当下招募查询。"""

        def complete(self, messages, **options):
            context = json.loads(messages[-1]["content"])
            if context["current_message"]["text"] == now_request:
                tools = context["turn_tool_evidence"]
                if tools and tools[-1]["name"] == "create_game" and tools[-1]["allowed"]:
                    game_id = tools[-1]["result"]["game"]["game_id"]
                    self.outputs.insert(0, _call("search_customers", {"game_id": game_id}))
            return super().complete(messages, **options)

    main = ShopClient([
        _call("search_current_games", {"lookup_scope": "personal", "requirement": terms | {"start_time_range": window}}),
        _call("create_game", create_args("guest", "顾客", terms | {"start_time_kind": "asap_when_full",
              "start_time_range": window, "earliest_start_at": window["start_at"]})),
        _reply(handoff, status="waiting_user"),
        _call("create_game", create_args("guest", "顾客", terms | {"start_time_kind": "scheduled",
              "start_time": "13:00", "planned_start_at": fixed_at})),
        _reply(receipt),
        _call("create_game", create_args("walkin", "另一顾客", terms | {"start_time_kind": "asap_when_full"})),
        _reply(now_receipt),
    ])
    availability = StaticAgentClient([json.dumps({
        "clock_role": "other", "lookup_scope": "personal", "opening_window": window,
        "opening_dayparts": {"date": "2026-11-26", "parts": ["afternoon"], "source_ref": 1},
        "accepted_stake_range": {"min": 1, "max": 1}, "known_cap_score": None,
        "has_fixed_opening_authority": False, "opening_customer_ref": None,
        "current_ref": 1, "supporting_customer_refs": [1],
    }), json.dumps({
        "clock_role": "opening", "lookup_scope": "personal",
        "opening_window": {"start_at": fixed_at, "end_at": fixed_at},
        "accepted_stake_range": {"min": 1, "max": 1}, "known_cap_score": None,
        "has_fixed_opening_authority": True, "opening_customer_ref": 3,
        "current_ref": 3, "supporting_customer_refs": [1, 3],
    })])
    authority = StaticAgentClient([json.dumps({"scope": "create", "customer_ref": ref, "shop_offer_ref": None})
                                   for ref in (3, 1)])
    store = SQLiteAgentStore(tmp_path / "business.sqlite3")
    traces = InMemoryTraceRecorder()
    runtime = AgentRuntime(llm_client=main, store=store, trace_recorder=traces,
                           table_availability_client=availability, creation_authorization_client=authority)
    channel = SandboxChannel(runtime, room_id="afternoon-window", identities={"guest": "顾客", "walkin": "另一顾客"},
                             archive_path=tmp_path / "chat.sqlite3")
    with using_clock(lambda: at):
        before = channel.send(MessageEnvelope("afternoon-inbound", "guest", first, at, "private", AGENT_ID))
        assert before["final_reply"] == handoff
        outbound, = before["archive_outputs"]
        assert outbound["source_message_id"] == "afternoon-inbound" and outbound["text"] == handoff
        assert not store.games and not store.invite_drafts and not store.room_reservations and not authority.calls
        before_trace = traces.get_trace(before["trace_id"])
        verified, = [event.content["decision"] for event in before_trace if event.step == "table_availability_authorization_result"]
        assert verified["named_future_opening"] == {"date": "2026-11-26", "parts": ["afternoon"]}
        assert verified["opening_window"] == window and not verified["has_fixed_opening_authority"]
        business_tools = [event.content for event in before_trace if event.step == "tool_result"]
        read, denied = [tool for tool in business_tools if tool["name"] in {"search_current_games", "create_game"}]
        assert read["called"] and read["allowed"] and read["result"]["matches"] == []
        assert read["result"]["requirement"]["start_time_range"] == window
        assert not denied["called"] and "no enforceable earliest start" in denied["error"]
        assert json.loads(main.calls[2]["messages"][-1]["content"])["current_message"]["text"] == first

    next_at = at.replace(minute=38)
    with using_clock(lambda: next_at):
        after = channel.send(MessageEnvelope("confirmed-inbound", "guest", confirmation, next_at, "private", AGENT_ID))
        assert after["final_reply"] == receipt
        after_trace = traces.get_trace(after["trace_id"])
        created, = [event.content for event in after_trace
                    if event.step == "tool_result" and event.content.get("name") == "create_game"]
        assert created["called"] and created["allowed"]
        scheduled, = store.games.values()
        assert scheduled.planned_start_at.isoformat() == fixed_at
        assert scheduled.primary_participant().customer_id == "guest"

        unbounded = channel.send(MessageEnvelope("unbounded-inbound", "walkin", now_request, next_at, "private", AGENT_ID))
        assert unbounded["final_reply"] == now_receipt
        flexible = next(game for game in store.games.values() if game.primary_participant().customer_id == "walkin")
        assert flexible.planned_start_at is None and flexible.requirement["start_time_kind"] == "asap_when_full"
        assert flexible.requirement["latest_start_at"] == "2026-11-26T13:38:00+08:00"
    assert len(availability.calls) == 2 and len(authority.calls) == 2
    assert not store.room_reservations and not store.invite_drafts
    store._connection.close()


def test_main_contract_grounds_organizer_receipt_in_table_state_and_delivery():
    """待组桌和待审批邀约只支持实际进展，继续用真实通知责任与交付证据核对外发。"""
    message, context = main_context()
    strategy = context["planning_contract"]["game_query_strategy_contract"]
    review = strategy["delegation_acceptance"]["progress_review"]
    guidance = review["recorded_table_reply"]
    assert "真实建局回执" in guidance
    assert "实际还差几位" in guidance
    assert "实际送达分别支持待发和已通知" in guidance
    future = review["future_obligation_boundary"]
    assert "同目标、有效且覆盖该动作的机制" in future
    assert "待发责任也不得说已发" in future
    tools = {tool["name"]: tool for tool in context["available_tools"]}
    assert tools["create_invite_drafts"]["execution_mode"] == "draft_write"
    assert "不代表已发送" in tools["create_invite_drafts"]["description"]
    assert all("问问" not in phrase and "消息" not in phrase for phrase in PREFERRED_OPERATION_ACK_PHRASES)
    text = "六点半那桌已经开组了，还差两位。"
    action = AgentAction(goal="告知本轮已登记的牌桌进展", objective_status="completed",
                         reasoning_summary="", reply_to_user=text)
    items = [{"item_id": "reply_to_user", "source": "reply_to_user", "text": text}]
    generation = build_customer_visible_text_generation_payload(message=message, action=action, items=items,
        context_payload=context, generation_scope="reply_to_user")
    assert generation["items"] == items
    assert generation["game_query_strategy_contract"] == strategy
    assert "Only items[].text is allowed as factual source" in generation["semantic_source_of_truth"]
    relevance = generation["reply_relevance_contract"]["coherent_option_summary_rule"]
    assert "progress answer" in relevance and "preserve them together" in relevance


@pytest.mark.parametrize("wrong", [
    "好，给你占上了，现在两个，还差两个。人齐我这边没法主动喊你，你要不临近了再问我一声？",
    "好，给你占上了，还差两位。等人齐了你肯定会收到消息。",
])
def test_v8_waiting_for_full_table_notice_keeps_actual_seat_and_delivery_state(tmp_path, wrong):
    """原始 0353 回合与保证收到的反例走同一 SQLite 报名和发前审查合同。"""
    stamp = datetime.fromisoformat("2026-11-26T17:07:00+08:00")
    store = SQLiteAgentStore(tmp_path / "notice-0353.sqlite3")
    with using_clock(lambda: stamp):
        game, _ = store.create_game(conversation_id="owner", trace_id="seed", requirement={"game_type": "sichuan_mahjong", "stake": 0.5, "smoke_preference": "no_smoking",
                         "start_time_kind": "scheduled", "planned_start_at": "2026-11-26T19:30:00+08:00"}, known_players=[{"customer_id": "owner", "display_name": "桌主"}], registered_by_customer_id="owner")
    inbound = "好 那我报一个 七点半到 川麻0.5无烟这桌 人齐了喊我一声"
    corrected = "给你留好了，现在还差两位，满桌通知还没发。"
    main = StaticAgentClient([
        _call("search_current_games", {"requirement": {"game_type": "sichuan_mahjong", "stake": 0.5},
                                       "lookup_scope": "specific_table"}),
        _call("join_game", {"game_id": game.game_id, "customer_id": "guest", "display_name": "顾客"}),
        _reply(wrong), _reply(corrected),
    ])
    responses = []
    for text, violations in ((wrong, ["semantic_contradiction"]), (corrected, [])):
        responses.append(json.dumps({
            "approved": not violations, "needs_human": False, "violations": violations, "reasoning_summary": "核对满桌和通知状态",
            "item_reviews": [{"item_id": "reply_to_user", "approved": not violations, "violations": violations,
                              "reasoning_summary": "按观测到的通知证据", "suggested_safe_text": text,
                              "follow_up_commitments": []}],
        }, ensure_ascii=False))
    reviewer = StaticAgentClient(responses)
    runtime = AgentRuntime(llm_client=main, store=store, reply_self_review_enabled=True, reply_self_review_client=reviewer)
    channel = SandboxChannel(runtime, room_id="notice-0353", identities={"owner": "桌主", "guest": "顾客"},
                             archive_path=tmp_path / "chat.sqlite3")
    with using_clock(lambda: stamp):
        result = channel.send(MessageEnvelope("v8-0353", "guest", inbound, stamp, "private", AGENT_ID))
    assert result["final_reply"] == corrected
    assert store.require_game(game.game_id).remaining_seats() == 2
    assert not any(task.task_type == "group_game_full_notice" for task in store.scheduled_tasks.values())
    actual_contract = read_main_agent_system_contract(main.calls[-1]["messages"][0])
    progress = actual_contract["planning_contract"]["game_query_strategy_contract"]["delegation_acceptance"]["progress_review"]
    assert "真实任务和实际送达分别支持待发和已通知" in progress["recorded_table_reply"]
    assert "不能说现在已排队、已发送或保证一定收得到" in progress["recorded_table_reply"]
    payload = expand_review_transport_references(
        json.loads(reviewer.calls[0]["messages"][-1]["content"]),
        system_message=reviewer.calls[0]["messages"][:-1],
    )
    reviewer_progress = payload["game_query_strategy_contract"]["delegation_acceptance"]["progress_review"]
    assert reviewer_progress["recorded_table_reply"] == progress["recorded_table_reply"]
    assert "不能从当前状态推断永远不能通知" in reviewer_progress["recorded_table_reply"]
    assert payload["review_items"][0]["text"] == wrong
    assert payload["follow_up_commitment_evidence"] == []
    receipt, = result["archive_outputs"]
    assert receipt["source_message_id"] == "v8-0353" and receipt["text"] == corrected


def test_current_room_query_contract_uses_backend_default_instead_of_forcing_a_time_question():
    _, payload = main_context()
    guidance = payload["planning_contract"]["tool_selection_hints"]["game_lookup_vs_room_availability"]
    assert "check_room_availability({})" in guidance and "4小时" in guidance
    assert "不代表客户预约" in guidance and "部分明确" in guidance
    assert "duration_minutes" in guidance and "explicit_duration" in guidance


def test_main_contract_distinguishes_room_inquiry_from_booking_authorization():
    """房态读取和占房是不同动作，写入需要已确认时段和实证授权。"""
    _, context = main_context()
    tools = {tool["name"]: tool for tool in context["available_tools"]}
    assert tools["check_room_availability"]["execution_mode"] == "read_only"
    assert tools["reserve_room"]["execution_mode"] == "state_write"
    assert tools["reserve_room"]["schema"]["required"] == ["start_at", "end_at"]
    assert "必须先查询库存；成功才表示已暂占" in tools["reserve_room"]["description"]
    hints = context["planning_contract"]["tool_selection_hints"]
    assert "另核当事人约定或已确认局况才能报开场" in hints["game_lookup_vs_room_availability"]
    assert "默认窗口不代表客户预约，不据此占房" in hints["game_lookup_vs_room_availability"]
    assert "reserve_room 仍须完整参数和真实授权" in hints["game_lookup_vs_room_availability"]


def test_planner_and_reviewer_distinguish_public_opt_out_from_actual_withdrawal():
    """公开牌桌的选择与取消本人席位分开，另找和提醒继续核对各自请求。"""
    _, context = main_context()
    tools = {tool["name"]: tool for tool in context["available_tools"]}
    reply = tools["record_candidate_reply"]
    assert "明确拒绝已送达的同桌邀约时，先记录 declined" in reply["description"]
    assert "本人明确拒绝按原桌现行条件参加或明确退出" in reply["description"]
    assert "只拒绝条件变更或另一桌时，保留原席位" in reply["description"]
    assert "以实际工具回执为准" in reply["description"]
    assert {"game_id", "customer_id", "status"} <= set(reply["schema"]["required"])
    declined = CANDIDATE_REPLY_NEXT_STEP_POLICIES["declined"]
    assert declined["requires_explicit_user_request_to_search_alternatives"]
    assert declined["complete_necessary_fact_recording_before_stop"]
    strategy = context["planning_contract"]["game_query_strategy_contract"]
    policy = strategy["exclude_declined_options"]
    assert "同一桌即使出现在 matches 也不能推荐" in policy
    assert "本人退席或拒邀、未来通知分别根据各自证据和权限处理" in policy
    assert "客户明确请店家有合适的局就主动通知" in tools["register_waiting_demand"]["description"]
    message = UserMessage("private-choice", "customer", "客户", "这一桌不考虑，看看还有别桌吗？以后有无烟的也可以喊我。")
    context["sender_active_game_memberships"] = []
    context["turn_tool_evidence"] = [{
        "name": "record_candidate_reply", "called": True, "allowed": True, "error": None,
        "result": {"next_step_policy": {"declined_invitation_without_seat_release": True}},
    }]
    text = "这桌给你退掉了。"
    action = AgentAction(goal="排除不选的桌并核对独立查局和通知", objective_status="completed",
                         reasoning_summary="", reply_to_user=text)
    items = [{"item_id": "reply_to_user", "recipient_id": "customer", "text": text}]
    review = build_reply_self_review_payload(message=message, action=action, context_payload=context,
        review_scope="reply_to_user", review_items=items)
    assert review["sender_active_game_memberships"] == []
    assert review["game_query_strategy_contract"]["exclude_declined_options"] == policy
    decline_only = review["current_invite_decline_without_seat_release"]
    assert decline_only is True
    assert review["follow_up_commitment_evidence"] == []
    rules = review["semantic_fidelity_contract"]["rules"]
    assert any("未完成的明确要求" in rule and "实际承担未来责任" in rule for rule in rules)
    approval = {"item_id": "reply_to_user", "approved": True, "suggested_safe_text": text, "follow_up_commitments": []}
    rejected, = normalize_item_reviews({"item_reviews": [approval]}, review["review_items"],
        follow_up_evidence=review["follow_up_commitment_evidence"], decline_without_seat_release=decline_only)
    assert rejected["approved"] is False
    assert f"customer_visible_contract:{INVITE_DECLINE_NOT_WITHDRAWAL}" in rejected["violations"]


@pytest.mark.parametrize("has_reserved_seat", (False, True))
def test_review_uses_own_seat_evidence_only_for_current_private_recipient(has_reserved_seat):
    """核对本人已占席或没有占席，其他渠道不读取这份私有投影。"""
    message, context = main_context()
    seat = {"game_id": "other-table", "participant_status": "confirmed", "participation_already_recorded": True}
    context["sender_active_game_memberships"] = [
        {**seat, "seat_count": 1, "write_instruction": "internal planner guidance"}
    ] if has_reserved_seat else []
    action = AgentAction(goal="按本人实际状态处理这次不参加", objective_status="completed",
                         reasoning_summary="", reply_to_user="好，那这桌就不去了。")
    item = {"item_id": "reply_to_user", "recipient_id": message.sender_id, "text": action.reply_to_user}
    private = build_reply_self_review_payload(message=message, action=action, context_payload=context,
        review_scope="reply_to_user", review_items=[item])
    assert private["sender_active_game_memberships"] == ([seat] if has_reserved_seat else [])
    for review_scope, review_item in (
        ("reply_to_user", {**item, "channel": "group"}),
        ("tool_message", {**item, "recipient_id": "another-customer"}),
    ):
        other = build_reply_self_review_payload(message=message, action=action, context_payload=context,
            review_scope=review_scope, review_items=[review_item])
        assert "sender_active_game_memberships" not in other


def test_review_output_requires_empty_follow_up_assessment_without_commitments():
    """普通查房没有后续承诺，审查须显式提交空数组，遗漏该字段不能放行。"""
    message, context = main_context()
    text = "六点半还有空包间。"
    action = AgentAction(goal="答复实时房态", objective_status="completed", reasoning_summary="", reply_to_user=text)
    items = [{"item_id": "reply_to_user", "recipient_id": "customer", "text": text}]
    payload = build_reply_self_review_payload(message=message, action=action, context_payload=context,
        review_scope="reply_to_user", review_items=items)
    evidence = payload["follow_up_commitment_evidence"]
    assert evidence == []
    field = payload["review_contract"]["field_types"]["item_reviews[].follow_up_commitments"]
    assert "Required JSON array for every approved item" in field and "even when" in field
    assert "follow_up_commitments: []" in field
    approval = {"item_id": "reply_to_user", "approved": True, "suggested_safe_text": text}
    approved, = normalize_item_reviews({"item_reviews": [{**approval, "follow_up_commitments": []}]},
        payload["review_items"], follow_up_evidence=evidence)
    assert approved["approved"] is True and approved["follow_up_commitments"] == []
    for invalid in (approval, {**approval, "follow_up_commitments": None}):
        rejected, = normalize_item_reviews({"item_reviews": [invalid]},
            payload["review_items"], follow_up_evidence=evidence)
        assert rejected["approved"] is False
        assert "unverified_follow_up_commitment_assessment" in rejected["violations"]


def test_search_feedback_does_not_reintroduce_a_fixed_closing_or_treat_accurate_echo_as_fact_error():
    """工具回灌合同与主提示同向，不能在下一步又把允许的话术标成事实错误。"""
    from mahjong_agent_runtime.domains.tools.shared import current_game_search_reply_contract

    contract = current_game_search_reply_contract({"stake": "0.5"}, [])
    assert contract["game_query_strategy_contract"] == game_query_strategy_contract()
    assert "no fixed option count" in contract["reply_shape"]
    rule = contract["customer_visible_rule"]
    assert "no fixed closing" in rule
    assert "style issue, not a factual or authorization error" in rule
    assert "unless needed to identify the option or answer the customer" in rule
    assert {"good_reply_examples", "bad_reply_examples", "style_only_echo_examples"}.isdisjoint(contract)


@pytest.mark.parametrize("case", ["named_empty", "tentative_table", "explicit_party"])
def test_v7_0103_table_shorthand_is_not_a_requester_party_or_arrival(tmp_path, case):
    """原桌的线索可试探确认，明确的「我们仨」仍用于个人查询。"""
    at = datetime.fromisoformat("2026-11-25T19:00:00+08:00")
    named = case != "explicit_party"
    source = ("老板好，371七点半那桌是无烟吗，能搭一桌吗" if named
              else "老板，我们仨七点半能到，想找张无烟的，能搭吗？")
    requirement = ({"known_player_count": 3, "needed_seats": 1, "start_time": "19:30", "start_time_kind": "scheduled"}
                   if named else {"requesting_party": {"seat_count": 3}, "smoke_preference": "no_smoking"})
    scope = "specific_table" if named else "personal"
    reply = {
        "named_empty": "七点半三缺一那桌我这边没看到，烟况还不能确认。你是想搭个无烟桌吗？",
        "tentative_table": "你说的是七点半三缺一那桌吗？我这边看到的七点半有一桌无烟，还差三位，得确认是不是同一桌。",
        "explicit_party": "你们三位七点半到，现在没有能一起搭的无烟桌。要我帮你们组一桌吗？",
    }[case]
    main = StaticAgentClient([
        _call("search_current_games", {"lookup_scope": scope, "requirement": requirement}),
        _reply(reply, status="waiting_user"),
    ])
    reviewer = StaticAgentClient([json.dumps({
        "approved": True, "needs_human": False, "violations": [], "reasoning_summary": "当前来话与查局结果可核对",
        "item_reviews": [{"item_id": "reply_to_user", "approved": True, "violations": [],
                          "suggested_safe_text": reply, "reasoning_summary": "本人来话与桌况分开",
                          "follow_up_commitments": []}],
    }, ensure_ascii=False)])
    store = SQLiteAgentStore(tmp_path / "quoted-table.sqlite3")
    trace = InMemoryTraceRecorder()
    runtime = AgentRuntime(llm_client=main, store=store, trace_recorder=trace,
                           reply_self_review_enabled=True, reply_self_review_client=reviewer)
    channel = SandboxChannel(runtime, room_id="named-table", identities={"guest": "顾客", "host": "桌主"},
                             archive_path=tmp_path / "chat.sqlite3")
    with using_clock(lambda: at):
        channel.deliver_group_history(MessageEnvelope("group-anchor", "host", "371 七点半 0.5",
            at.replace(hour=18, minute=20, second=11), "group", channel.room_id))
        if case == "tentative_table":
            store.create_game(conversation_id=channel.private_conversation_id("host"), trace_id="another-seven-thirty", requirement={"planned_start_at": "2026-11-25T19:30:00+08:00", "start_time_kind": "scheduled",
                             "smoke_preference": "no_smoking", "stake": 0.5}, known_players=[{"customer_id": "host", "display_name": "桌主"}], registered_by_customer_id="host")
        result = channel.send(MessageEnvelope("private-read", "guest", source, at, "private", AGENT_ID))

    seen = trace.get_trace(result["trace_id"])
    search, = [event.content for event in seen
               if event.step == "tool_result" and event.content["name"] == "search_current_games"]
    assert search["allowed"] and search["called"] and search["result"]["lookup_scope"] == scope
    actual = search["result"]["requirement"]
    if named:
        assert actual["known_player_count"] == 3 and actual["needed_seats"] == 1
        assert "requesting_party" not in actual and "smoke_preference" not in actual
    else:
        assert actual["requesting_party"]["seat_count"] == 3 and "needed_seats" not in actual
        assert "requesting_party.seat_count" in search["result"]["customer_reply_contract"]["evidence_scope"][
            "applied_filter_fields"]
    if case == "tentative_table":
        conflict = search["result"]["table_reference_evidence"]
        assert conflict["requested_remaining_seats"] == 1
        assert conflict["conflicting_candidates"][0]["remaining_seats"] == 3
    else:
        assert search["result"]["matches"] == []
        assert search["result"]["customer_reply_contract"]["evidence_scope"]["supports_narrower_empty_claim"]
    review_msgs = reviewer.calls[0]["messages"]
    unwrapped = expand_review_transport_references(
        json.loads(review_msgs[-1]["content"]),
        system_message=review_msgs[:-1],
    )
    strategy = unwrapped["game_query_strategy_contract"]["named_table_lookup"]
    main_contract = read_main_agent_system_contract(main.calls[0]["messages"][0])
    assert main_contract["planning_contract"]["game_query_strategy_contract"]["named_table_lookup"] == strategy
    assert "role=current" in strategy and "scope.call_id" in strategy
    assert "可辨认选项" in strategy and "没有其他可靠锚点时不能直接认桌" in strategy
    assert "table_reference_evidence" in strategy
    receipt, = result["archive_outputs"]
    assert receipt["text"] == reply and receipt["source_message_id"] == "private-read"
    assert not store.invite_drafts and not store.room_reservations
    assert len(store.games) == (1 if case == "tentative_table" else 0)
    store._connection.close()


def test_specific_table_inquiry_does_not_filter_it_out_with_requested_changes():
    """指定桌的定位条件与顾客希望改变的条件应分别进入规划和独立审查。"""
    message, context = main_context()
    text = "在问的是哪桌？"
    action = AgentAction(goal="区分原桌和新条件", objective_status="waiting_user",
                         reasoning_summary="", reply_to_user=text)
    review = build_reply_self_review_payload(message=message, action=action, context_payload=context,
        review_scope="reply_to_user", review_items=[{"item_id": "reply_to_user", "recipient_id": "customer", "text": text}])
    strategy = context["planning_contract"]["game_query_strategy_contract"]
    lookup = strategy["named_table_lookup"]
    assert "role=current" in lookup and "scope.call_id" in lookup
    assert "role=condition" in lookup and "不当作定位过滤" in lookup
    assert review["game_query_strategy_contract"]["named_table_lookup"] == lookup
    assert "也先定位原桌" in lookup and "用于解释差异" in lookup
    assert "另查的空结果不回答原桌是否存在" in lookup


def test_v6_0022_read_and_reply_keeps_the_original_tables_smoke_status_unknown(tmp_path):
    """原桌先实查，缺烟况仍可答当前余位，发送回复不动座位。"""
    at = datetime.fromisoformat("2026-11-26T09:09:30+08:00")
    inbound = "老板你好 这桌红中2～3元的能搭吗 是无烟吗 我最早19点30到"
    verified = {"clock_role": "arrival_not_before", "lookup_scope": "specific_table", "opening_window": None,
        "accepted_stake_range": None, "known_cap_score": None, "has_fixed_opening_authority": False,
        "current_ref": 1, "supporting_customer_refs": [1], "opening_customer_ref": None,
        "specific_table_smoke": {"value": None, "customer_ref": 1, "quote": "是无烟吗"}}
    terms = {"game_type": "red_center_mahjong", "stake_range": {"min": 2, "max": 3}}
    reply = "那桌红中2～3还在凑，差三位。烟况还没定，七点半到的话得看那会儿还有没有位。"
    model = StaticAgentClient([
        _call("search_current_games", {"lookup_scope": "specific_table", "requirement": terms | {"smoke_preference": "no_smoking"}}),
        _call("search_current_games", {"lookup_scope": "specific_table", "requirement": terms}),
        _reply(reply),
    ])
    independent = StaticAgentClient([json.dumps(verified)])
    reviewer = StaticAgentClient([json.dumps({"approved": True, "needs_human": False, "violations": [],
        "reasoning_summary": "烟况仍待定且未占席", "item_reviews": [{"item_id": "reply_to_user", "approved": True,
            "violations": [], "reasoning_summary": "按真实桌况", "suggested_safe_text": reply,
            "follow_up_commitments": []}]}, ensure_ascii=False)])
    store, trace = SQLiteAgentStore(tmp_path / "v6-smoke.sqlite3"), InMemoryTraceRecorder()
    runtime = AgentRuntime(store=store, llm_client=model, trace_recorder=trace, table_availability_client=independent,
                           reply_self_review_enabled=True, reply_self_review_client=reviewer)
    channel = SandboxChannel(runtime, room_id="v6-smoke", identities={"host": "牌友", "guest": "顾客"},
                             archive_path=tmp_path / "chat.sqlite3")
    with using_clock(lambda: at):
        game, _ = store.create_game(conversation_id=channel.private_conversation_id("host"), requirement=terms | {"start_time_kind": "asap_when_full"}, trace_id="seed", known_players=[{"customer_id": "host", "display_name": "牌友"}], registered_by_customer_id="host")
        result = channel.send(MessageEnvelope("v6-0022-named-smoke", "guest", inbound, at, "private", AGENT_ID))

    refused, executed = [event.content for event in trace.events if event.step == "tool_result"
                         and event.content.get("name") == "search_current_games"]
    assert not refused["called"] and refused["result"]["validation_error"]["code"] == "named_table_smoke_question_conflict"
    assert "移除 smoke_preference" in refused["error"] and "matches" not in refused["result"]
    assert executed["called"] and executed["allowed"]
    matched, = executed["result"]["matches"]
    assert matched["game"]["game_id"] == game.game_id and "smoke_preference" not in matched["game"]["requirement"]
    assert result["archive_outputs"][-1]["text"] == reply
    assert store.require_game(game.game_id).remaining_seats() == 3 and not store.invite_drafts
    assert [event.content["call"]["name"] for event in trace.events if event.step == "tool_called"] == ["search_current_games"]
    store._connection.close()


@pytest.mark.parametrize("wording", ["unrelated_preference", "uncertain_quote", "other_table_description",
                                    "confirmed_description", "fabricated_description"])
def test_named_smoke_question_keeps_independent_personal_filter_and_known_table_description(wording):
    """待核烟况原桌、明确的其他个人需求和已知桌标签不互相覆盖。"""
    at = datetime.fromisoformat("2026-11-26T09:09:30+08:00")
    named = {"game_type": "red_center_mahjong", "stake_range": {"min": 2, "max": 3}}
    personal = {"game_type": "red_center_mahjong", "stake": 1, "smoke_preference": "no_smoking"}
    text = {
        "unrelated_preference": "这桌红中2到3的是无烟吗？另外帮我找1块底的无烟红中。",
        "uncertain_quote": "这桌可以搭吗？烟况定了没？",
        "other_table_description": "这桌红中2到3是无烟吗？无烟那桌是另一桌，我先问这桌。",
        "confirmed_description": "无烟那桌有位吗？烟况定了没？",
        "fabricated_description": "最上面那个红中2到3还有位吗？",
    }[wording]
    quote = (QuotedMessageRef("board", text="人齐开 红中 2～3元 烟况待定 173", conversation_id="room")
             if wording == "uncertain_quote" else None)
    message = UserMessage("customer", "guest", "顾客", text, message_id="current", sent_at=at, quoted_message=quote)
    store, trace = InMemoryAgentStore(), InMemoryTraceRecorder()
    verified = {"clock_role": "other", "lookup_scope": "specific_table", "opening_window": None,
        "accepted_stake_range": None, "known_cap_score": None, "has_fixed_opening_authority": False,
        "current_ref": 1, "supporting_customer_refs": [1], "opening_customer_ref": None}
    if wording == "unrelated_preference":
        verified["also_requests_personal_options"] = True
    smoke_clues = {"unrelated_preference": (None, "这桌红中2到3的是无烟吗"),
        "uncertain_quote": (None, "烟况定了没"), "other_table_description": (None, "这桌红中2到3是无烟吗"),
        "confirmed_description": ("无烟", "无烟那桌"), "fabricated_description": (None, "是无烟吗")}
    clue, excerpt = smoke_clues[wording]
    verified["specific_table_smoke"] = {"value": clue, "customer_ref": 1, "quote": excerpt}
    client = StaticAgentClient([json.dumps(verified, ensure_ascii=False)])
    service = ToolExecutionService(store, ToolGateway(store), trace, table_availability_client=client)

    def query(step, scope, terms):
        call = ToolCall("search_current_games", {"lookup_scope": scope, "requirement": terms}, call_id=f"lookup-{step}")
        action = AgentAction("核对两个范围", "needs_tool", "按来话保留不同条件", tool_calls=[call])
        return service.execute_tool_calls(action, message=message, trace_id="named-smoke",
            run_id="named-smoke", run_version=store.conversation_version(message.conversation_id),
            previous_step_tool_results=[], step_index=step).tool_results[0]

    with using_clock(lambda: at):
        original, _ = store.create_game(conversation_id="host1", requirement=named, trace_id="original", known_players=[{"customer_id": "host1", "display_name": "牌友"}], registered_by_customer_id="host1")
        other, _ = store.create_game(conversation_id="host2", requirement=personal, trace_id="other", known_players=[{"customer_id": "host2", "display_name": "另一牌友"}], registered_by_customer_id="host2")
        store.activate_task_context(conversation_id=message.conversation_id, customer_id=message.sender_id,
            trace_id="named-smoke", activity_at=at, started_at=at, reason="test",
            force_new=False, archive_previous=False)
        store.accept_user_input(message, trace_id="named-smoke", message_key=message.message_id)
        query_terms = personal if wording == "confirmed_description" else named | {"smoke_preference": "no_smoking"}
        specific = query(1, "specific_table", query_terms)
        if wording == "confirmed_description":
            assert specific.called and specific.result["matches"][0]["game"]["game_id"] == other.game_id
        elif wording == "fabricated_description":
            assert specific.called and specific.allowed
        else:
            assert not specific.called and "移除 smoke_preference" in specific.error
            corrected = query(2, "specific_table", named)
            assert corrected.called and corrected.result["matches"][0]["game"]["game_id"] == original.game_id
        if wording == "unrelated_preference":
            independent = query(3, "personal", personal)
            assert independent.called and independent.result["requirement"]["smoke_preference"] == "no_smoking"
            assert [row["game"]["game_id"] for row in independent.result["matches"]] == [other.game_id]
    reviews = [event.content for event in trace.events if event.step == "table_availability_authorization_result"]
    assert len(reviews) == 1
    verified_smoke = reviews[0]["decision"].get("specific_table_smoke")
    if wording == "fabricated_description":
        assert verified_smoke is None
    else:
        assert verified_smoke == {"value": "no_smoking" if clue else None, "customer_ref": 1, "quote": excerpt}
    assert not store.invite_drafts and set(store.games) == {original.game_id, other.game_id}


def test_named_smoke_recheck_retains_its_own_filter_without_changing_personal_filter():
    """无显式钟点的并列查局里，仅原桌复核可修正原桌烟况。"""
    stamp = datetime.fromisoformat("2026-11-26T19:35:00+08:00")
    text = "看板上那桌无烟川麻还有位吗？另外帮我找可以抽烟的红中。"
    message = UserMessage("dm", "guest", "顾客", text, message_id="mixed-smoke", sent_at=stamp)
    primary = {"clock_role": "other", "lookup_scope": "personal", "opening_window": None,
        "accepted_stake_range": None, "known_cap_score": None, "has_fixed_opening_authority": False,
        "current_ref": 1, "supporting_customer_refs": [1]}
    both = primary | {"lookup_scope": "specific_table", "also_requests_personal_options": True,
        "specific_table_smoke": {"value": "无烟", "customer_ref": 1, "quote": "看板上那桌无烟川麻"}}
    trace = InMemoryTraceRecorder()
    store = InMemoryAgentStore()
    reviewer = StaticAgentClient([json.dumps(item, ensure_ascii=False) for item in (primary, both)])
    service = ToolExecutionService(store, ToolGateway(store), trace, table_availability_client=reviewer)
    filters = {"specific_table": {"game_type": "sichuan_mahjong", "smoke_preference": "no_smoking"},
               "personal": {"game_type": "red_center_mahjong", "smoke_preference": "smoking"}}
    with using_clock(lambda: stamp):
        store.activate_task_context(conversation_id=message.conversation_id, customer_id=message.sender_id,
            trace_id="mixed-smoke", activity_at=stamp, started_at=stamp, reason="test",
            force_new=False, archive_previous=False)
        store.accept_user_input(message, trace_id="mixed-smoke", message_key=message.message_id)
        action = AgentAction("查局", "needs_tool", "分别读取不同场次", tool_calls=[
            ToolCall("search_current_games", {"lookup_scope": scope, "requirement": requirement},
                     call_id=scope, depends_on=[]) for scope, requirement in filters.items()
        ])
        reports = service.execute_tool_calls(action, message=message, trace_id="mixed-smoke", run_id="mixed-smoke",
            run_version=store.conversation_version(message.conversation_id), previous_step_tool_results=[],
            step_index=1).tool_results
    assert len(reviewer.calls) == 2
    assert [report.called and report.allowed for report in reports] == [True, True]
    assert [report.result["requirement"]["smoke_preference"] for report in reports] == ["no_smoking", "smoking"]
    assert any(event.step == "table_availability_authorization_result" and
               event.content.get("review_purpose") == "independent_specific_table_read" for event in trace.events)
