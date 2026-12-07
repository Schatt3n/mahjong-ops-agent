"""验证个案冻结回放使用当时本人可读的原消息和时间。"""

from copy import deepcopy

import pytest

from scripts.replay_venue_rev10 import prepare_actor_context
from .venue_actors import ActorContext, generate_personas


_NOW = "2026-11-25T19:02:00+08:00"
_EARLIEST = "2026-11-25T19:21:00+08:00"
_RECEIPT = {"message_id": "shop-receipt", "kind": "private", "sender_id": "simulation-agent",
            "text": "几点能到？", "sent_at": "2026-11-25T19:00:00+08:00"}


def _fixture():
    """回放保留原可见的私聊，提取前的时间字段放回其原来位置。"""
    persona = generate_personas(42, count=1)[0]
    receipt = {**_RECEIPT, "recipient_id": persona.sender_id}
    raw_event = {"event_id": "private-receipt-wake", "kind": "delivered", "at": _NOW,
                 "caused_by": receipt["message_id"], "details": {"can_arrive": True}}
    projected = ActorContext(persona, _NOW, history=(receipt,), events=(raw_event,)).to_dict()
    projected["travel_update"] = {"new_travel_event": False, "earliest_possible_if_leaving_now": _EARLIEST}
    event = {"event_id": raw_event["event_id"], "actor_id": persona.sender_id,
             "virtual_at": _NOW, "decision": {"context": projected}}
    return persona, receipt, event


def test_prepare_actor_observes_same_verified_receipt_and_clock():
    persona, receipt, event = _fixture()
    frozen = deepcopy(event)
    context = prepare_actor_context(event, {receipt["message_id"]: receipt}, persona)
    assert context.to_dict()["delivery"]["message_id"] == receipt["message_id"]
    assert context.to_dict()["delivery"]["text"] == receipt["text"]
    assert context.to_dict()["events"][0]["details"]["earliest_arrival"] == _EARLIEST
    assert event == frozen


@pytest.mark.parametrize("fault", ["mutated_text", "future_receipt", "another_customer"])
def test_prepare_actor_does_not_admit_unverified_or_foreign_receipt(fault):
    persona, receipt, event = _fixture()
    if fault == "mutated_text":
        receipt["text"] = "这个收到的不是真正来话"
    elif fault == "future_receipt":
        late = "2026-11-25T19:03:00+08:00"
        receipt["sent_at"] = late
        event["decision"]["context"]["history"][0]["sent_at"] = late
    else:
        receipt["recipient_id"] = "another-actor"
        event["decision"]["context"]["history"][0]["recipient_id"] = "another-actor"
    with pytest.raises(ValueError, match="原角色看到的消息|他人的私聊"):
        prepare_actor_context(event, {receipt["message_id"]: receipt}, persona)


@pytest.mark.parametrize("case", ["0178-status", "0103-smoke"])
def test_owner_replay_seeds_only_original_task_and_checks_actual_gateway_receipt(tmp_path, case):
    """两类输入经过正式私聊和工具，烟况未知的同桌查询仍留下真实回执。"""
    import json

    from mahjong_agent_runtime import SQLiteAgentStore, StaticAgentClient
    from scripts.replay_venue_rev10_owner import _execute, _seed
    from tests.test_real_owner_chat_golden import action_json
    from .sim_adapter import build_runtime
    from .venue_channel import SandboxChannel

    guest = "guest"
    basis = "2026-11-26T18:35:00+08:00"
    target = "2026-11-26T18:37:00+08:00"
    current = {"sender_id": guest, "message_id": "current-guest", "text": "麻烦问下这桌是无烟的吗？",
               "sent_at": target}
    history = [
        {"direction": "inbound", "message_id": "prior-guest", "text": "七点后川麻一块的那桌，烟况怎么样？",
         "sent_at": basis},
        {"direction": "outbound", "message_id": "outbound:prior-shop", "text": "烟况暂未登记。",
         "sent_at": basis},
    ]
    table = None
    replies = []
    if case == "0103-smoke":
        table = {"game_id": "original-table", "original_status": "inviting", "participants": {
            "create_game": {"sender_id": "host", "sent_at": "2026-11-26T17:07:00+08:00"},
            "join_game": {"sender_id": "joiner", "sent_at": target}},
            "requirement": {"game_type": "sichuan_mahjong", "stake": "1", "start_time_kind": "asap_when_full",
                            "opening_not_before_at": "2026-11-26T19:00:00+08:00"},
            "pending_invite": {"created_at": "2026-11-26T17:07:00+08:00", "customer_id": guest,
                               "display_name": "顾客", "message_text": "七点后人齐开，打不打？"}}
        replies.append(action_json(objective_status="needs_tool", tool_calls=[{
            "name": "search_current_games", "arguments": {
                "requirement": {"game_type": "sichuan_mahjong", "stake": "1"}, "lookup_scope": "specific_table"},
            "reason": "核对原桌"}]))
        text = "这桌烟况还没登记，我现在没法代问，也没给你留位。"
    else:
        current["text"] = "老板，我昨晚托你组的桌弄上了吗？"
        text = "那桌暂时还没登记，你想打什么玩法？"
    replies.append(action_json(objective_status="completed", reply_to_user=text))
    prepared = {"current": current, "task_started_at": basis, "same_conversation_prefix": history, "table": table,
                "prior_reads": [], "case": case}
    store = SQLiteAgentStore(tmp_path / "agent.sqlite3")
    runtime, _ = build_runtime(store, "mock", offline_client=StaticAgentClient(replies), local_coordination=True)
    channel = SandboxChannel(runtime, room_id="venue-group", archive_path=tmp_path / "chat.sqlite3",
                             identities={guest: "顾客", "host": "发局人", "joiner": "报名人"})
    game_id = _seed(store, channel, prepared)
    result = _execute(store, channel, prepared, game_id, tmp_path / "replay.jsonl")
    assert all(result["hard_checks"].values()), result["actual_response"]
    assert result["status"] == "inconclusive" and result["actual_delivery"]["text"] == text
    assert len([row for row in channel.events_for(guest) if row["direction"] == "outbound"]) == 1
    if game_id:
        assert store.require_game(game_id).remaining_seats() == 2
        assert result["hard_checks"]["same_customer_pending_draft_hidden_until_delivery"]
    else:
        assert not store.games
    assert json.loads((tmp_path / "replay.jsonl").read_text())["input"]["message_id"] == current["message_id"]


@pytest.mark.parametrize("case", ["0146-lookup", "0146-create"])
def test_owner_replay_0146_uses_scoped_lookup_or_actual_unbounded_table_receipt(tmp_path, case):
    """离线桩经过正式回执和持久状态；只有创建分支记录本人柔性时点。"""
    import json

    from mahjong_agent_runtime import SQLiteAgentStore, StaticAgentClient
    from scripts.replay_venue_rev10_owner import _execute, _seed
    from tests.test_real_owner_chat_golden import action_json
    from .sim_adapter import build_runtime
    from .test_replay_venue_direct_gameplay import _Planner
    from .venue_channel import SandboxChannel

    guest, host = "guest", "existing-host"
    first = "2026-11-25T19:05:00+08:00"
    create = case == "0146-create"
    at = "2026-11-25T19:07:00+08:00" if create else first
    terms = {"game_type": "red_center_mahjong", "stake_range": {"min": 2, "max": 3}}
    lookup = "这会儿有红中的局吗 我打到十一点 2块3块的都行 有合适的吗"
    current = {"sender_id": guest, "message_id": "current-guest", "sent_at": at,
               "text": "那就帮我组一桌吧 红中2块3块都行 我打到十一点" if create else lookup}
    prior = [
        {"message_id": "lookup-guest", "direction": "inbound", "text": lookup, "sent_at": first},
        {"message_id": "outbound:lookup", "direction": "outbound", "text": "要不我帮你组一桌？", "sent_at": first},
    ] if create else []
    table = {"game_id": "original-table", "original_status": "forming", "participants": {
        "create_game": {"sender_id": host, "sent_at": "2026-11-25T19:02:00+08:00"}},
        "requirement": {"game_type": "hangzhou_mahjong", "stake": "0.5", "start_time_kind": "asap_when_full"}}
    prepared = {"case": case, "current": current, "task_started_at": first, "same_conversation_prefix": prior,
                "table": table, "prior_reads": [],
                "soft_end": terms | {"play_until_at": "2026-11-25T23:00:00+08:00", "source_message_id": current["message_id"]}}
    tool_name, args, reply = (
        ("create_game", {"organizer_id": guest, "organizer_name": "顾客", "known_players": [
            {"customer_id": guest, "display_name": "顾客"}],
            "requirement": terms | {"start_time_kind": "asap_when_full"}},
         "给你记上了，还差三个人。几点散场还没定。") if create else
        ("search_current_games", {"lookup_scope": "personal", "requirement": terms},
         "这会儿红中两三块的没查到。"))
    store = SQLiteAgentStore(tmp_path / "agent.sqlite3")
    actions = [action_json(objective_status="needs_tool", tool_calls=[
        {"name": tool_name, "arguments": args, "reason": "核对当前桌况"},
    ])]
    if create:
        actions.append(action_json(objective_status="needs_tool", tool_calls=[
            {"name": "search_customers", "arguments": {"exclude_customer_ids": [guest]}, "reason": "按已登记桌查可约牌友"},
        ]))
    actions.append(action_json(objective_status="completed", reply_to_user=reply))
    runtime, _ = build_runtime(store, "mock", local_coordination=True, offline_client=_Planner(actions))
    reference = 3 if create else 1
    runtime.tool_execution_service.table_availability_client = StaticAgentClient([json.dumps({
        "clock_role": "play_until", "lookup_scope": "personal", "opening_window": None,
        "accepted_stake_range": terms["stake_range"], "known_cap_score": None, "has_fixed_opening_authority": False,
        "current_ref": reference, "supporting_customer_refs": [reference],
    })])
    runtime.tool_execution_service.creation_authorization_client = StaticAgentClient([json.dumps({
        "scope": "create", "customer_ref": reference, "shop_offer_ref": None,
    })])
    runtime.tool_execution_service.table_availability_timeout_seconds = 5.0
    runtime.tool_execution_service.creation_authorization_timeout_seconds = 5.0
    channel = SandboxChannel(runtime, room_id="venue-group", archive_path=tmp_path / "chat.sqlite3",
                             identities={guest: "顾客", host: "发局人"})
    game_id = _seed(store, channel, prepared)
    result = _execute(store, channel, prepared, game_id, tmp_path / "replay.jsonl")
    assert all(result["hard_checks"].values()), (result["hard_checks"], result["actual_response"]["tool_results"])
    assert result["status"] == "inconclusive" and result["actual_delivery"]["text"] == reply
    assert not channel.events_for(host)
