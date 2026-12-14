"""验证玩法来源回放使用已送达前文、正式私聊入口、真实工具及独立业务库。"""

import json

import pytest

from mahjong_agent_runtime import AgentRuntime, InMemoryTraceRecorder, SQLiteAgentStore, StaticAgentClient
from scripts import agent_runtime_app as app
from scripts.replay_venue_direct_gameplay import _execute, _GUEST, _seed_prefix, _source
from .venue_channel import SandboxChannel
from .venue_fixture import _call, _reply


class _Planner(StaticAgentClient):
    """从前一步工具回执取得真实牌局编号，按正式候选查询继续。"""

    def complete(self, messages, **kwargs):
        action = json.loads(super().complete(messages, **kwargs))
        calls = action["tool_calls"]
        if calls and calls[0]["name"] == "search_customers":
            evidence = json.loads(messages[-1]["content"])["turn_tool_evidence"]
            game, = [row["result"]["game"] for row in evidence if row["name"] == "create_game" and row["called"]]
            calls[0]["arguments"]["game_id"] = game["game_id"]
        return json.dumps(action, ensure_ascii=False)


@pytest.mark.parametrize("case", ["missing-gameplay", "explicit-gameplay"])
def test_direct_gameplay_replay_uses_archived_prefix_and_production_tool_boundary(tmp_path, monkeypatch, case):
    """同一提议的正负对照都尝试原建局，由生产授权检查来决定是否实写。"""
    monkeypatch.setenv("MAHJONG_WECHATY_INPUT_GATE_ENABLED", "false")
    monkeypatch.setattr(app, "build_wechaty_input_gate_client", lambda: None)
    source = _source(case)
    explicit = case == "explicit-gameplay"
    proposal = _call("create_game", {"requirement": {"game_type": "red_center_mahjong", "stake": 0.5, "start_time_kind": "asap_when_full"}, "known_players": [{"customer_id": _GUEST, "display_name": source.identities[_GUEST]}]})
    actions = [proposal]
    if explicit:
        actions.extend((_call("search_customers", {"exclude_customer_ids": [_GUEST]}),
                        _reply("0.5底的红中给你记一位，还差三位。")))
    else:
        actions.append(_reply("行，你想打哪种麻将？", status="waiting_user"))
    store = SQLiteAgentStore(tmp_path / "agent.sqlite3")
    trace = InMemoryTraceRecorder()
    authorization = StaticAgentClient([json.dumps({"scope": "create", "customer_ref": 3, "shop_offer_ref": 2})])
    runtime = AgentRuntime(llm_client=_Planner(actions), store=store, trace_recorder=trace,
                           creation_authorization_client=authorization, reply_self_review_enabled=False)
    channel = SandboxChannel(runtime, room_id="venue-group", identities=source.identities,
                             archive_path=tmp_path / "chat.sqlite3", production_private_routing=True,
                             production_private_aggregation=True)
    conversation = _seed_prefix(store, channel, source)
    result = _execute(store, channel, source, conversation, tmp_path / "events.jsonl")
    assert result["status"] == "inconclusive" and result["hard_checks_passed"], result
    outcome, = [event.content for event in trace.get_trace(result["trace_id"])
                if event.step == "creation_authorization_result"]
    assert outcome["decision"] == {"scope": "create", "customer_ref": 3, "shop_offer_ref": 2}
    assert (outcome.get("gameplay_source") or {}).get("source") == ("customer" if explicit else None)
    assert result["actual_business_state"]["created_tables"] == int(explicit)
