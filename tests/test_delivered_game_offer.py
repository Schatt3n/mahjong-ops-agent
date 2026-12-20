"""验证迟回报名只依赖本人真实收到、独立核验且仍有效的一桌。"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest

from mahjong_agent_runtime import AgentAction, AgentRuntime, InMemoryAgentStore, SQLiteAgentStore, StaticAgentClient, UserMessage
from mahjong_agent_runtime.domains.context_builders.builder import read_main_agent_system_contract
from mahjong_agent_runtime.domains.delivered_game_offer import (
    DELIVERED_GAME_OFFER, carried_game_reference_for_review, delivered_offer_matches_game,
    delivered_reference_matches_game, game_offer_for_review, seat_facts_for_reply,
)
from mahjong_agent_runtime.group_chat.models import ChannelIdentity, GroupRoomPolicy
from mahjong_agent_runtime.late_arrival import LATE_ARRIVAL_QUESTION_TASK_TYPE, _ARRIVAL_QUESTION, plan_late_arrival_request
from mahjong_agent_runtime.models import CustomerProfile, using_clock

from tests.test_agent_runtime import action_json


FIRST_REPLY = "有的，17:30开，2-3元，这桌打到21:30。你18:30到、打到21:30没问题吧？行的话给你算上。"
LATE_ARRIVAL_REPLY = "17:30那桌还缺人，打到21:30。你18:30才到的话，得先问那桌能不能等。"
ON_TIME_OFFER = "19:30那桌还缺人，2到3底，晚上能来吗？"


def _at(clock):
    return datetime.fromisoformat(f"2026-11-26T{clock}:00+08:00")


def _message(text, event, clock, *, sender_id="guest", conversation_id="guest-private", metadata=None):
    return UserMessage(conversation_id=conversation_id, sender_id=sender_id, sender_name="客户", text=text,
                       message_id=event, sent_at=_at(clock), metadata=metadata or {})


def _runtime(store, main_outputs, reviews):
    reviewer = StaticAgentClient(reviews)
    model = StaticAgentClient(main_outputs)
    return AgentRuntime(llm_client=model, store=store, reply_self_review_enabled=True,
                        reply_self_review_client=reviewer), model, reviewer


def _review(text, *, game_id=None, reference_id=None):
    item = {"item_id": "reply_to_user", "approved": True, "suggested_safe_text": text,
            "follow_up_commitments": [], "reasoning_summary": "当前顾客可见", "violations": []}
    if game_id:
        item["reviewed_game_offer_id"] = game_id
    if reference_id:
        item["reviewed_game_reference_id"] = reference_id
    return json.dumps({"approved": True, "needs_human": False, "reasoning_summary": "核对可见内容",
                       "violations": [], "item_reviews": [item]}, ensure_ascii=False)


def _lookup(start="17:30"):
    return action_json(objective_status="needs_tool", tool_calls=[{
        "name": "search_current_games", "arguments": {"requirement": {
            "game_type": "hangzhou_mahjong", "stake_range": {"min": 2, "max": 3}, "start_time": start,
            "start_time_kind": "scheduled", "planned_start_at": _at(start).isoformat(),
        }}, "reason": "核对所指桌的当前局况",
    }])


def _join_tool(game_id):
    return action_json(objective_status="needs_tool", tool_calls=[{
        "name": "join_game", "arguments": {"game_id": game_id, "customer_id": "guest", "display_name": "客户"},
        "reason": "客户明确同意并已查到同一桌，登记本人一席",
    }])


@pytest.mark.parametrize(("next_scope", "executed", "mixed", "keeps_reference"), [
    ("personal", False, False, True), ("specific_table", False, False, False),
    ("personal", True, False, False), ("personal", False, True, False),
])
def test_denied_wrong_scope_cannot_erase_the_actual_table_lookup(next_scope, executed, mixed, keeps_reference):
    """本轮真正查过的原桌仍可审查；未完成的正当查询和确实执行的改查不能借用旧结果。"""
    store = InMemoryAgentStore()
    message = _message("那桌档位是多少？", "quote", "19:05")
    with using_clock(lambda: message.sent_at):
        game, _ = store.create_game(conversation_id="host", requirement={"game_type": "hangzhou_mahjong", "start_time_kind": "asap_when_full", "stake": 1}, trace_id="seed", known_players=[{"customer_id": "host", "display_name": "牌友"}], registered_by_customer_id="host")
        lookup = {"name": "search_current_games", "called": True, "allowed": True,
                  "result": {"lookup_scope": "specific_table", "matches": [{"game": game.to_dict()}]}}
        following = {"name": "search_current_games", "called": executed, "allowed": executed,
                     "result": {"lookup_scope": next_scope, "matches": []}}
        if not executed:
            following["error"] = "核对查局范围"
            following["result"].update(validation_error={"code": "verified_table_availability_conflict"},
                table_availability_evidence={"lookup_scope": "specific_table", "also_requests_personal_options": mixed})
        action = AgentAction("回答原桌档位", "waiting_user", "核对原桌条件", reply_to_user="一块的。")
        assert bool(game_offer_for_review(store, message, action, [lookup, following])) is keeps_reference
        assert bool(seat_facts_for_reply(store, message, [lookup, following], trace_id="quote")) is keeps_reference


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("has_bounds", [False, True])
def test_conditional_signup_needs_an_actual_opening_question_before_reply_delivery(tmp_path, backend, has_bounds):
    """已定位原桌但开场仍待问时，无实质时间问题的错误放行不能送达。"""
    store = InMemoryAgentStore() if backend == "memory" else SQLiteAgentStore(tmp_path / "conditional-opening.sqlite3")
    incoming = ("我八点前能到，八点半之前能开的话我就打，九点半得走。" if has_bounds else
                "这桌大概什么时候能开？我能打到九点半，时间合适就给我留位。")
    bad = "这桌还缺三位，打多久也没约，你要留吗？"
    good_question = "八点开你行吗？" if has_bounds else "最晚几点开你还能打？"
    good = "人齐开，现在还差三位。" + good_question
    terms = {"game_type": "hangzhou_mahjong", "stake": 1, "start_time_kind": "asap_when_full"}
    read = action_json(objective_status="needs_tool", tool_calls=[{
        "name": "search_current_games", "arguments": {"lookup_scope": "specific_table", "requirement": terms},
        "reason": "核对顾客所指原桌",
    }])
    availability = StaticAgentClient([json.dumps({
        "clock_role": "other" if has_bounds else "play_until", "lookup_scope": "specific_table", "opening_window": None,
        "accepted_stake_range": None, "known_cap_score": None, "has_fixed_opening_authority": False,
        "current_ref": 1, "supporting_customer_refs": [1], "conditional_opening_quote": incoming,
        **({"clock_roles": [{"clock_ref": 1, "role": "arrival_by"}, {"clock_ref": 2, "role": "opening"},
                            {"clock_ref": 3, "role": "departure_deadline"}], "opening_bounds_supplied": True}
           if has_bounds else {}),
    })])
    fabricated = json.loads(_review(bad))
    fabricated["item_reviews"][0]["opening_progress_quote"] = good_question
    approved = json.loads(_review(good))
    approved["item_reviews"][0]["opening_progress_quote"] = good_question
    reviewer = StaticAgentClient([json.dumps(fabricated), json.dumps(approved)])
    planner = StaticAgentClient([read, action_json(objective_status="waiting_user", reply_to_user=bad),
                                action_json(objective_status="waiting_user", reply_to_user=good)])
    runtime = AgentRuntime(llm_client=planner, store=store, table_availability_client=availability,
                           reply_self_review_enabled=True, reply_self_review_client=reviewer)
    with using_clock(lambda: _at("19:05")):
        game, _ = store.create_game(conversation_id="host", requirement=terms, trace_id="seed", known_players=[{"customer_id": "host", "display_name": "牌友"}], registered_by_customer_id="host")
        result = runtime.handle_user_message(_message(incoming, "clock-dependent", "19:05"), trace_id="answer")
        assert result.final_reply == good
        assert store.mark_assistant_reply_delivered("guest-private", trace_id="answer")
        assert store.require_game(game.game_id).remaining_seats() == 3
    checked = [item for item in result.tool_results if item.name == "customer_visible_content_review"]
    assert [item.result["approved"] for item in checked] == [False, True]
    assert "semantic_fact_loss" in checked[0].result["item_reviews"][0]["violations"]
    payload = json.loads(reviewer.calls[0]["messages"][-1]["content"])
    assert payload["review_items"][0]["opening_clarification"] is True
    assert bool(payload["review_items"][0].get("opening_bounds_supplied")) is has_bounds
    if isinstance(store, SQLiteAgentStore):
        store._connection.close()


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("delivery", ["reference", "offer", "pending", "changed"])
def test_joinable_flexible_table_reference_survives_the_immediate_next_turn(tmp_path, backend, delivery):
    """人齐开也能成为已送达的同桌定位证据，未送达或条件过时的引用不生效。"""
    store = InMemoryAgentStore() if backend == "memory" else SQLiteAgentStore(tmp_path / "flexible.sqlite3")
    terms = {"game_type": "hangzhou_mahjong", "stake_range": {"min": 0.5, "max": 1.5},
             "smoke_preference": "no_smoking", "start_time_kind": "asap_when_full"}
    reply = "无烟杭麻，人齐开，还缺三位。"
    with using_clock(lambda: _at("19:05")):
        game, _ = store.create_game(conversation_id="host-private", requirement=terms, trace_id="seed", known_players=[{"customer_id": "host", "display_name": "桌内私有称呼"}], registered_by_customer_id="host")
        assert game.planned_start_at is None
        runtime, _, reviewer = _runtime(store, [
            action_json(objective_status="needs_tool", tool_calls=[{
                "name": "search_current_games", "arguments": {"lookup_scope": "specific_table", "requirement": terms},
                "reason": "核对同一张待组桌",
            }]),
            action_json(objective_status="waiting_user", reply_to_user=reply),
        ], [_review(reply, **({"reference_id": game.game_id} if delivery == "reference" else {"game_id": game.game_id}))])
        result = runtime.handle_user_message(_message("无烟杭麻那桌现在缺人吗？", "inquiry", "19:05"), trace_id="offer")
        assert result.final_reply == reply
        item = json.loads(reviewer.calls[0]["messages"][-1]["content"])["review_items"][0]
        assert item["game_offer_candidate"]["game_id"] == game.game_id
        assert item["game_offer_candidate"]["terms"]["planned_start_at"] is None
        if delivery != "pending":
            assert store.claim_assistant_reply_delivery("guest-private", trace_id="offer")
            assert store.mark_assistant_reply_delivered("guest-private", trace_id="offer")
        if delivery == "changed":
            store.update_game_requirement(game_id=game.game_id, requirement_patch={"smoke_preference": "any"},
                                          reason="改变原桌条件", trace_id="alter")
        first_task = store.current_task_context("guest-private", "guest")

    with using_clock(lambda: _at("19:07")):
        next_reply = "你最早几点能到？"
        runtime, model, _ = _runtime(store, [action_json(objective_status="waiting_user", reply_to_user=next_reply)],
                                     [_review(next_reply)])
        runtime.handle_user_message(_message("这桌算我一个", "confirm", "19:07"), trace_id="confirm")
    assert store.current_task_context("guest-private", "guest").task_context_id == first_task.task_context_id
    payload = json.loads(model.calls[0]["messages"][1]["content"])
    assert payload["active_games"] == []
    reference = payload.get(DELIVERED_GAME_OFFER)
    if delivery in {"reference", "offer"}:
        assert reference["game_id"] == game.game_id
        assert reference["terms"]["start_time_kind"] == "asap_when_full"
        assert bool(reference.get("game_reference_only")) == (delivery == "reference")
        assert "桌内私有称呼" not in json.dumps(reference, ensure_ascii=False)
    else:
        assert reference is None
    assert store.require_game(game.game_id).remaining_seats() == 3
    if isinstance(store, SQLiteAgentStore):
        store._connection.close()


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize(("prior_delivery", "confirmed"), [
    ("delivered", True), ("delivered", False), ("pending", True), ("none", True),
])
def test_terminal_reply_preserves_an_independently_confirmed_original_table_signup(tmp_path, backend, prior_delivery,
                                                                                   confirmed):
    """只有已送达原桌的明确报名触发补办；初次咨询或未送达时不以终态纠偏推动占席。"""
    store = InMemoryAgentStore() if backend == "memory" else SQLiteAgentStore(tmp_path / "pending-signup.sqlite3")
    terms = {"game_type": "hangzhou_mahjong", "stake": 1, "smoke_preference": "no_smoking",
             "start_time_kind": "asap_when_full"}
    incoming = ("这桌先算我一个，晚上七点半到，打到十点左右。" if confirmed
                else "这桌几点开？合适的话算我一个。")
    should_replan = prior_delivery == "delivered" and confirmed
    redundant = "还在凑，你要我给你留一位吗？" if confirmed else "开场还没定，你几点到合适？"
    accepted = "给你记上了，还差两位。"
    with using_clock(lambda: _at("19:05")):
        game, _ = store.create_game(conversation_id="host", requirement=terms, trace_id="seed", known_players=[{"customer_id": "host", "display_name": "牌友"}], registered_by_customer_id="host")
        read = action_json(objective_status="needs_tool", tool_calls=[{
            "name": "search_current_games", "arguments": {"lookup_scope": "specific_table", "requirement": terms},
            "reason": "核对顾客所指原桌",
        }])
        if prior_delivery != "none":
            intro = "无烟杭麻一块的，人齐开，还缺三位。"
            initial, _, _ = _runtime(store, [read, action_json(objective_status="waiting_user", reply_to_user=intro)],
                                     [_review(intro, reference_id=game.game_id)])
            initial.handle_user_message(_message("无烟杭麻一块那桌还缺人吗？", "ask", "19:05"), trace_id="prior")
            if prior_delivery == "delivered":
                assert store.claim_assistant_reply_delivery("guest-private", trace_id="prior")
                assert store.mark_assistant_reply_delivered("guest-private", trace_id="prior")
        message = _message(incoming, "enrollment", "19:07")
        early_reply = action_json(objective_status="waiting_user", reply_to_user=redundant, objective_state={
            "active_game_id": game.game_id, "request_scope": {"kind": "specific_game_choice",
                "source_message_ids": [message.message_id], "explicit_limits": []},
        })
        responses = [read, early_reply]
        if should_replan:
            responses.extend([_join_tool(game.game_id), action_json(objective_status="completed", reply_to_user=accepted)])
        model = StaticAgentClient(responses)
        verifier = StaticAgentClient([json.dumps({
            "scope": "direct_now" if confirmed else "unconfirmed", "customer_ref": 3 if confirmed else None,
            "shop_offer_ref": None,
        })])
        reviewer = StaticAgentClient([_review(accepted if should_replan else redundant)])
        runtime = AgentRuntime(llm_client=model, store=store, participation_authorization_client=verifier,
                               reply_self_review_enabled=True, reply_self_review_client=reviewer)
        with using_clock(lambda: _at("19:07")):
            result = runtime.handle_user_message(message, trace_id="enrollment")

    names = [tool.name for tool in result.tool_results]
    assert ("pending_same_table_signup" in names) is should_replan
    assert ("join_game" in names) is should_replan
    assert result.final_reply == (accepted if should_replan else redundant)
    assert len(verifier.calls) == (1 if prior_delivery == "delivered" else 0)
    assert store.require_game(game.game_id).remaining_seats() == (2 if should_replan else 3)
    assert len(store.games) == 1
    if isinstance(store, SQLiteAgentStore):
        store._connection.close()


def _offer(store, *, review_id="actual", deliver=True, metadata=None, add_second_match=False, include_proposal_id=True,
           discuss_only=False, start="17:30"):
    with using_clock(lambda: _at("11:39")):
        requirement = {"game_type": "hangzhou_mahjong", "stake_range": {"min": 2, "max": 3},
                       "duration_hours": 4, "planned_start_at": _at(start).isoformat()}
        game, _ = store.create_game(conversation_id="table-host-private", requirement=requirement, trace_id="seed-table", known_players=[{"customer_id": "host", "display_name": "不能披露的店员备注"}], registered_by_customer_id="host")
        if add_second_match:
            store.create_game(conversation_id="other-table-private", requirement=requirement, trace_id="seed-other-table", known_players=[{"customer_id": "other-host", "display_name": "其他客户"}], registered_by_customer_id="other-host")
        first_reply = {"17:30": FIRST_REPLY, "19:30": ON_TIME_OFFER}[start]
        if discuss_only:
            first_reply = LATE_ARRIVAL_REPLY
        status = "completed" if discuss_only else "waiting_user"
        reviewed_game_id = game.game_id if review_id == "actual" else review_id
        runtime, _, reviewer = _runtime(store, [
            _lookup(start),
            action_json(objective_status=status, reply_to_user=first_reply,
                        objective_state={"current_phase": "completed" if discuss_only else "wait_user",
                                         "active_game_id": game.game_id if include_proposal_id else None}),
        ], [_review(first_reply, **({"reference_id": reviewed_game_id} if discuss_only else {"game_id": reviewed_game_id}))])
        request = _message(f"{start}那桌2到3底的还凑人吗？我18:30能到。", "initial", "11:39", metadata=metadata)
        result = runtime.handle_user_message(request, trace_id="offer")
        assert result.final_reply == first_reply
        assert result.status == status
        assert game.remaining_seats() == 3
        if deliver:
            assert store.claim_assistant_reply_delivery(request.conversation_id, trace_id="offer")
            assert store.mark_assistant_reply_delivered(request.conversation_id, trace_id="offer")
        reviewer_input = json.loads(reviewer.calls[0]["messages"][-1]["content"])
    return game.game_id, reviewer_input["review_items"][0]


@pytest.mark.parametrize("backend", ["memory", "reopened_sqlite"])
def test_late_acceptance_reuses_delivered_table_after_task_rotation(tmp_path, backend):
    """相隔近七小时，重新查实同一桌再经正式网关入席，旧对话不进入新任务。"""
    path = tmp_path / "accept.sqlite3"
    store = InMemoryAgentStore() if backend == "memory" else SQLiteAgentStore(path)
    game_id, review_item = _offer(store, include_proposal_id=backend == "memory", start="19:30")
    assert review_item["game_offer_candidate"]["game_id"] == game_id
    if backend == "reopened_sqlite":
        store._connection.close()
        store = SQLiteAgentStore(path)
    initial_tasks = set(store.scheduled_tasks)
    stamp = _at("18:35")
    with using_clock(lambda: stamp):
        runtime, model, reviewer = _runtime(store, [
            _lookup("19:30"), _join_tool(game_id), action_json(objective_status="completed", reply_to_user="好，给你记上了。"),
        ], [_review("好，给你记上了。")])
        reply = _message("晚上能来，这桌算我一个吧", "accepted", "18:35")
        result = runtime.handle_user_message(reply, trace_id="late-acceptance")
    prompt = json.loads(model.calls[0]["messages"][1]["content"])
    offer = prompt[DELIVERED_GAME_OFFER]
    assert offer["game_id"] == game_id
    assert offer["terms"]["planned_start_at"] == _at("19:30").isoformat()
    assert offer["terms"]["planned_end_at"] == _at("23:30").isoformat()
    assert ON_TIME_OFFER not in json.dumps(prompt, ensure_ascii=False)
    assert "不能披露的店员备注" not in json.dumps(prompt, ensure_ascii=False)
    assert prompt["recovered_task_contexts"] == []
    assert store.current_task_context(reply.conversation_id, reply.sender_id).reset_reason == "idle_task_timeout"
    assert [item.name for item in result.tool_results] == ["search_current_games", "join_game", "customer_visible_content_review"]
    assert result.final_reply == "好，给你记上了。"
    assert any(item.customer_id == reply.sender_id and item.status == "confirmed"
               for item in store.require_game(game_id).participants)
    assert len(store.games) == 1 and set(store.scheduled_tasks) == initial_tasks
    assert not store.invite_drafts and not store.outbound_message_drafts
    assert json.loads(reviewer.calls[0]["messages"][-1]["content"])[DELIVERED_GAME_OFFER]["game_id"] == game_id
    if isinstance(store, SQLiteAgentStore):
        store._connection.close()


@pytest.mark.parametrize("backend", ["memory", "reopened_sqlite"])
def test_delayed_reply_rechecks_the_discussed_table_without_treating_it_as_an_offer(tmp_path, backend):
    """此前只确认是哪桌时，轮转后仍能重查；核对当前到店时间前不写席位。"""
    path = tmp_path / "discussed.sqlite3"
    store = InMemoryAgentStore() if backend == "memory" else SQLiteAgentStore(path)
    game_id, review_item = _offer(store, discuss_only=True, include_proposal_id=False)
    assert review_item["game_offer_candidate"]["game_id"] == game_id
    if backend == "reopened_sqlite":
        store._connection.close()
        store = SQLiteAgentStore(path)
    delivered = next(turn for turn in store.recent_turns("guest-private", 5)
                     if turn.metadata.get("delivery_status") == "delivered")
    reference = delivered.metadata[DELIVERED_GAME_OFFER]
    assert reference["game_reference_only"] is True
    assert not delivered_offer_matches_game(reference, game=store.require_game(game_id), recipient_id="guest")

    final_reply = "你现在到店了吗？这桌还在凑人。"
    with using_clock(lambda: _at("18:35")):
        runtime, model, _ = _runtime(store, [
            _lookup(), action_json(objective_status="waiting_user", reply_to_user=final_reply),
        ], [_review(final_reply)])
        message = _message("18:30到、打到21:30没问题，这桌算我一个吧", "late", "18:35")
        result = runtime.handle_user_message(message, trace_id="late-discussion")

    model_input = json.loads(model.calls[0]["messages"][1]["content"])
    context_reference = model_input[DELIVERED_GAME_OFFER]
    assert context_reference["game_reference_only"] is True
    assert context_reference["game_id"] == game_id
    assert LATE_ARRIVAL_REPLY not in json.dumps(model_input, ensure_ascii=False)
    assert store.current_task_context(message.conversation_id, message.sender_id).reset_reason == "idle_task_timeout"
    search, review = result.tool_results
    assert search.name == "search_current_games" and search.called and search.allowed
    assert [match["game"]["game_id"] for match in search.result["matches"]] == [game_id]
    assert review.name == "customer_visible_content_review"
    assert result.final_reply == final_reply
    assert store.require_game(game_id).remaining_seats() == 3
    if isinstance(store, SQLiteAgentStore):
        store._connection.close()


@pytest.mark.parametrize("reviewed_reference", [True, False])
def test_v8_0402_delivered_range_reference_recovers_original_table_after_idle(tmp_path, reviewed_reference):
    """复放原始短档位来话和任务轮转，结构化引用只用于回查已有桌。"""
    evidence = Path(__file__).resolve().parents[1] / "docs/venue_simulation_evidence"
    case = json.loads((evidence / "2026-11-27-v8-0402-ambiguous-stake-reference.json").read_text(encoding="utf-8"))
    first, offer, current = case["related_conversation"][:3]
    first_at, current_at = _at("11:09").replace(second=30), _at("19:35")
    terms = case["earlier_review"]["candidate"]["terms"]
    query_arguments = case["earlier_lookup"]["submitted"]
    store = SQLiteAgentStore(tmp_path / "ambiguous-stake.sqlite3")

    def search(arguments):
        return action_json(objective_status="needs_tool", tool_calls=[{
            "name": "search_current_games", "arguments": arguments, "reason": "查所指桌的实际状态",
        }])

    with using_clock(lambda: first_at):
        original, _ = store.create_game(conversation_id="original-host", requirement={**terms, "start_time": "19:30"}, trace_id="original-seed", known_players=[{"customer_id": "host", "display_name": "桌主"}], registered_by_customer_id="host")
        store.create_game(conversation_id="next-host", requirement={**terms, "stake_range": {"min": 2, "max": 3}, "planned_start_at": "2026-11-27T19:30:00+08:00"}, trace_id="next-day-seed", known_players=[{"customer_id": "next", "display_name": "次日桌主"}], registered_by_customer_id="next")
        raw_review = json.loads(_review(offer["text"], reference_id=original.game_id if reviewed_reference else None))
        if reviewed_reference:
            raw_review["item_reviews"][0]["reviewed_game_offer_id"] = None
        runtime, _, reviewer = _runtime(store, [search(query_arguments),
            action_json(objective_status="waiting_user", reply_to_user=offer["text"])], [json.dumps(raw_review)])
        initial = UserMessage("guest-private", "guest", "客户", first["text"], first["message_id"], first_at)
        opening_lookup = runtime.handle_user_message(initial, trace_id="first")
        assert opening_lookup.final_reply == offer["text"]
        assert store.claim_assistant_reply_delivery("guest-private", trace_id="first")
        assert store.mark_assistant_reply_delivered("guest-private", trace_id="first")
    prior_delivered = next(turn for turn in store.recent_turns("guest-private", 10)
                           if turn.metadata.get("delivery_status") == "delivered")
    from mahjong_agent_runtime.customer_visible_review import read_reply_review_system_contract

    prior_review = json.loads(reviewer.calls[0]["messages"][-1]["content"])
    assert prior_review["review_items"][0]["game_offer_candidate"]["terms"]["stake_range"] == {"min": 1, "max": 3}
    static_fields = read_reply_review_system_contract(reviewer.calls[0]["messages"])["review_contract"]["field_types"]
    fields = {**static_fields, **(prior_review.get("review_contract_extensions") or {}).get("field_types", {})}
    assert "必须明确返回" in fields["item_reviews[].reviewed_game_offer_id"]
    assert "两字段都填 null" in fields["item_reviews[].reviewed_game_reference_id"]
    if reviewed_reference:
        assert prior_delivered.metadata[DELIVERED_GAME_OFFER]["game_reference_only"] is True
        next_query = query_arguments
        answer = "七点半那桌还在凑人，差三位。你八点一刻到、最晚十点走，能不能搭还得跟桌上确认。"
    else:
        assert DELIVERED_GAME_OFFER not in prior_delivered.metadata
        next_query = case["actual_failed_lookup_turn"][0]["submitted"]
        answer = "你说的是一到三块底的杭麻吗？"
    before = {key: game.to_dict() for key, game in store.games.items()}
    tasks = set(store.scheduled_tasks)
    with using_clock(lambda: current_at):
        runtime, model, _ = _runtime(store, [search(next_query),
            action_json(objective_status="completed" if reviewed_reference else "waiting_user", reply_to_user=answer)],
            [_review(answer)])
        result = runtime.handle_user_message(_message(current["text"], current["message_id"], "19:35"), trace_id="current")
    messages = model.calls[0]["messages"]
    context = json.loads(messages[1]["content"])
    assert store.current_task_context("guest-private", "guest").reset_reason == "idle_task_timeout"
    assert context["recovered_task_contexts"] == [] and first["text"] not in json.dumps(context, ensure_ascii=False)
    strategy = read_main_agent_system_contract(messages[0])["planning_contract"]["game_query_strategy_contract"]
    assert "不能把未核实的封顶当作查找条件" in strategy["named_table_lookup"]
    if reviewed_reference:
        reference = context[DELIVERED_GAME_OFFER]
        assert reference["game_id"] == original.game_id and reference["game_reference_only"] is True
        assert reference["terms"]["stake_range"] == {"min": 1, "max": 3}
        assert "cap_score" not in reference["terms"]
        assert not delivered_offer_matches_game(reference | {"recipient_id": "guest"}, game=original, recipient_id="guest")
    else:
        assert DELIVERED_GAME_OFFER not in context
    query, review = result.tool_results
    assert query.called and query.allowed and review.allowed
    assert [row["game"]["game_id"] for row in query.result["matches"]] == ([original.game_id] if reviewed_reference else [])
    assert result.final_reply == answer
    assert {key: game.to_dict() for key, game in store.games.items()} == before
    assert set(store.scheduled_tasks) == tasks and not store.invite_drafts and not store.outbound_message_drafts
    store._connection.close()


@pytest.mark.parametrize("condition", [
    "not_delivered", "not_verified", "unverified_id", "two_matches", "group_handoff",
    "other_conversation", "other_guest", "terms_changed", "expired", "filled",
])
def test_late_offer_is_absent_on_invalid_delivery_scope_and_live_state(condition):
    """丢弃未送达、不唯一、不属于本人或已变更的推荐，不把旧文本带进新任务。"""
    store = InMemoryAgentStore()
    review_id = {"not_verified": None, "unverified_id": "unrelated-table"}.get(condition, "actual")
    group_metadata = {"source": "group", "room_id": "another-room"} if condition == "group_handoff" else None
    game_id, item = _offer(store, review_id=review_id, deliver=condition != "not_delivered",
                           metadata=group_metadata, add_second_match=condition == "two_matches")
    if condition in {"group_handoff", "two_matches"}:
        assert "game_offer_candidate" not in item
    clock = "22:00" if condition == "expired" else "18:35"
    with using_clock(lambda: _at(clock)):
        if condition == "terms_changed":
            store.update_game_requirement(game_id=game_id, requirement_patch={"duration_hours": 3},
                                          reason="时长调整", trace_id="edit-table")
        if condition == "filled":
            with using_clock(lambda: _at("16:35")):
                store.join_game(game_id=game_id, customer_id="party", display_name="三位", seat_count=3, trace_id="fill")
        runtime, model, _ = _runtime(store, [action_json(objective_status="waiting_user", reply_to_user="你说哪桌？")],
                                    [_review("你说哪桌？")])
        reply = _message("这桌算我一个吧", "late", clock,
                         sender_id="stranger" if condition == "other_guest" else "guest",
                         conversation_id="other-private" if condition == "other_conversation" else "guest-private")
        result = runtime.handle_user_message(reply, trace_id="late")
        prompt = json.loads(model.calls[0]["messages"][1]["content"])
    assert DELIVERED_GAME_OFFER not in prompt
    assert all(item.name != "join_game" for item in result.tool_results)
    assert all(item.customer_id not in {"guest", "stranger"} for item in store.require_game(game_id).participants)


def test_delivered_offer_does_not_substitute_for_fresh_participation_access():
    """直接用历史推荐写席位仍由网关拒绝，换新任务后须先成功查询。"""
    store = InMemoryAgentStore()
    game_id, _ = _offer(store)
    with using_clock(lambda: _at("18:35")):
        runtime, model, _ = _runtime(store, [
            _join_tool(game_id), action_json(objective_status="waiting_user", reply_to_user="我先核实一下这桌。"),
        ], [_review("我先核实一下这桌。")])
        result = runtime.handle_user_message(_message("这桌算我一个吧", "late", "18:35"), trace_id="late")
    assert json.loads(model.calls[0]["messages"][1]["content"])[DELIVERED_GAME_OFFER]["game_id"] == game_id
    join = next(item for item in result.tool_results if item.name == "join_game")
    assert not join.called and not join.allowed and "participation access required" in join.error
    assert store.require_game(game_id).remaining_seats() == 3


def test_single_nearby_option_yields_reference_only_and_carries_across_turns():
    """唯一临近时间备选桌仅生成只读引用（不可直接报名），且可在续问最早到店时沿用。"""
    store = InMemoryAgentStore()
    with using_clock(lambda: _at("17:10")):
        store.upsert_group_room_policy(GroupRoomPolicy(room_id="nearby-lobby", channel="wechaty"))
        for cid, cname in (("guest", "客户"), ("host", "牌友")):
            store.upsert_customer(CustomerProfile(customer_id=cid, display_name=cname, public_name=cname))
            store.upsert_channel_identity(ChannelIdentity(
                channel="wechaty", external_user_id=cid, customer_id=cid, public_name=cname,
                private_conversation_id="guest-private" if cid == "guest" else "host-chat",
                can_private_message=True,
            ))
        game, _ = store.create_game(
            conversation_id="host-chat",
            requirement={"game_type": "hangzhou_mahjong", "stake": "0.5", "smoke_preference": "smoking",
                         "start_time_kind": "scheduled", "duration_hours": 5, "planned_start_at": _at("17:30").isoformat()},
            trace_id="seed-nearby-ref",
            known_players=[{"customer_id": "host", "display_name": "牌友", "seat_count": 3}],
            registered_by_customer_id="host",
        )
        msg = _message("6.30，0.5有烟", "m1", "17:10")
        action = AgentAction("报临近桌", "waiting_user", "已查到临近桌", reply_to_user="有个5点半的371，能早点到不？")
        tool_results = [{
            "name": "search_current_games", "called": True, "allowed": True, "error": None,
            "result": {"matches": [], "alternatives": [], "nearby_options": [{"game": game.to_dict()}]},
        }]
        offer = game_offer_for_review(store, msg, action, tool_results)
        assert offer is not None and offer["game_id"] == game.game_id and offer.get("game_reference_only") is True
        receipt = {**offer, "recipient_id": "guest"}
        assert not delivered_offer_matches_game(receipt, game=game, recipient_id="guest")
        assert delivered_reference_matches_game(receipt, game=game, recipient_id="guest")
        # 续问“那你最早几点能到？”未重查时，应以只读引用续传；若本轮已另查或已建局则不再续传。
        follow_action = AgentAction("问最早到店", "waiting_user", "追问底线", reply_to_user="那你最早几点能到？")
        carried = carried_game_reference_for_review(store, _message("不太能", "m2", "17:12"), follow_action, receipt, [])
        assert carried == offer
        assert carried_game_reference_for_review(
            store, _message("不太能", "m2", "17:12"), follow_action, receipt,
            [{"name": "search_current_games", "called": True, "allowed": True}],
        ) is None
        assert _ARRIVAL_QUESTION.search("那你最早几点能到？")
        assert _ARRIVAL_QUESTION.search("那最早几点能到？")
        # 补齐微信私聊路由后，顾客在“那你最早几点能到？”下短答“六点”即可真正落库晚到征询任务。
        store.append_assistant_turn("guest-private", "那你最早几点能到？", "t3", metadata={
            "delivery_status": "delivered", DELIVERED_GAME_OFFER: receipt,
        })
        store.append_user_turn(_message("六点", "m4", "17:15"), "t4")
        store.append_tool_turn("guest-private", json.dumps([{
            "name": "search_current_games", "called": True, "allowed": True, "error": None,
            "result": {"lookup_scope": "specific_table", "matches": [{"match_kind": "exact", "game": game.to_dict()}]},
        }], ensure_ascii=False), "t4")
        tasks, _ = plan_late_arrival_request(
            store, game_id=game.game_id, arrival_at=_at("18:00"),
            sender_id="guest", conversation_id="guest-private", trace_id="t4", at=_at("17:15"),
        )
        assert len(tasks) == 1 and tasks[0].task_type == LATE_ARRIVAL_QUESTION_TASK_TYPE
        assert tasks[0].subject_id == "host" and tasks[0].payload["arrival_at"] == _at("18:00").isoformat()
