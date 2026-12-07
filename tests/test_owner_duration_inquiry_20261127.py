"""用截图原话、真实查询网关和 SQLite 验证私聊 B 场景的证据合同。"""

from contextlib import closing
from datetime import timedelta
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from mahjong_agent_runtime import SQLiteAgentStore, ToolCall, ToolGateway
from mahjong_agent_runtime.models import using_clock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_real_owner_chat_live_eval as owner


def _scenes():
    """使用正式真模型目录中的截图案例及两个库存对照。"""
    return {scene.scenario_id.rsplit("inquiry_", 1)[-1]: scene for scene in owner.live_eval_scenarios()
            if scene.scenario_id.startswith("wechat_20261127_duration_inquiry_")}


@pytest.mark.parametrize(("case_id", "inventory_hours", "match_count"),
                         [("empty", [], 0), ("five_hours", [5], 0), ("compatible", [4, 5], 1)])
def test_real_duration_inquiry_uses_exact_source_and_search_evidence(tmp_path, case_id, inventory_hours, match_count):
    """语义判定用替身，仅通过真实查询与持久态验证筛选和副作用边界。"""
    scene = _scenes()[case_id]
    record = next(row for line in owner.NOVEMBER_OWNER_DATASET_PATH.read_text(encoding="utf-8").splitlines()
                  if (row := json.loads(line))["id"] == "owner_chat_wechat_duration_inquiry_20261127_b")
    transcript = (ROOT / record["source"]["transcript_path"]).read_text(encoding="utf-8")
    guest, boss = record["messages"]
    assert f"| 15:55 | 顾客 B | {guest['text']} |" in transcript
    assert f"| 15:56 | 老板 B | {boss['text']} |" in transcript
    assert scene.message.text == guest["text"]
    assert scene.message.sent_at.isoformat() == "2026-11-27T15:55:00+08:00"
    assert owner.reply_semantic_expectation(scene)["golden_sources"] == [
        {"record_id": record["id"], "case_id": scene.scenario_id},
    ]
    with using_clock(lambda: scene.message.sent_at):
        store = SQLiteAgentStore(tmp_path / "case.sqlite3")
        with closing(store._connection):
            scene.setup(store)
            assert sorted(game.requirement["duration_hours"] for game in store.games.values()) == inventory_hours
            cloned = owner.scenario_after_seeded_history(scene, store, received_at=scene.message.sent_at + timedelta(days=1))
            assert cloned.message.to_dict() == scene.message.to_dict()
            assert not store.recent_turns(scene.message.conversation_id)
            before = owner.owner_business_state(store)
            requirement = {"duration_hours": 4, "planned_start_at": owner.OWNER_DURATION_INQUIRY_START.isoformat()}
            gateway = ToolGateway(store)
            result = gateway.execute(ToolCall(name="search_current_games", arguments={"requirement": requirement}, reason="核对实际库存"),
                trace_id="duration-read-only", conversation_id=scene.message.conversation_id,
                sender_id=scene.message.sender_id, sender_name=scene.message.sender_name,
                source_message_id=scene.message.message_id, step_index=1)
            assert result.called and result.allowed and not result.error
            assert len(result.result["matches"]) == match_count
            reply = "六点半有桌四小时的，缺一位。" if match_count else "四小时的这会儿没有。"
            model_result = SimpleNamespace(status="completed", final_reply=reply, tool_results=[result])
            checks = owner.validate_result(model_result, scene, [], store, {"passed": True}, business_before=before)
            checks = {row["name"]: row for row in checks["checks"]}
            assert checks["search_current_games_result_should_match_one_declared_alternative"]["passed"]
            assert checks["read_only_inquiry_should_preserve_business_state"]["passed"]

            if case_id == "five_hours":
                relaxed = gateway.execute(ToolCall(name="search_current_games", reason="复现后一次查询漏了时长",
                    arguments={"requirement": {"planned_start_at": owner.OWNER_DURATION_INQUIRY_START.isoformat()}}),
                    trace_id="duration-read-only", conversation_id=scene.message.conversation_id,
                    sender_id=scene.message.sender_id, sender_name=scene.message.sender_name,
                    source_message_id=scene.message.message_id, step_index=2)
                assert relaxed.result["matches"][0]["game"]["requirement"]["duration_hours"] == 5
                model_result.tool_results.append(relaxed)
                relaxed_checks = owner.validate_result(model_result, scene, [], store, {"passed": True}, business_before=before)
                checks = {row["name"]: row for row in relaxed_checks["checks"]}
                assert not checks["search_current_games_result_should_match_one_declared_alternative"]["passed"]
                assert checks["read_only_inquiry_should_preserve_business_state"]["passed"]

            if match_count:
                actual_game_id = result.result["matches"][0]["game"]["game_id"]
                store.join_game(game_id=actual_game_id, customer_id=scene.message.sender_id,
                                display_name=scene.message.sender_name, trace_id="unrequested-seat")
                failed = owner.validate_result(model_result, scene, [], store, {"passed": True}, business_before=before)
                changed = next(check for check in failed["checks"]
                               if check["name"] == "read_only_inquiry_should_preserve_business_state")
                assert not changed["passed"] and "games" in changed["changed_fields"]
