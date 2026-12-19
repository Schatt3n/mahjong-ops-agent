"""分别核验公开盘点的分行展示和私聊经审查的结构化短气泡。"""
from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path
import sys

import pytest

from mahjong_agent_runtime import AgentRuntime, InMemoryTraceRecorder, StaticAgentClient
from tests.test_real_owner_chat_golden import action_json

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_real_owner_chat_live_eval as owner


LIST_REPLY = "现在在组的有两桌：\n1. 杭麻1块，三缺一\n2. 国标2块，两缺二"
SEMANTIC_STUB = {"passed": True, "error": None}


@contextmanager
def runtime_reply(tmp_path, scenario_id, reply, *, requirement=None, bubbles=None):
    """仅替换模型输出；查询、持久化和追踪经过正常运行时。"""
    scenario = next(scene for scene in owner.live_eval_scenarios() if scene.scenario_id == scenario_id)
    outputs = []
    if requirement is not None:
        outputs.append(action_json(objective_status="needs_tool", tool_calls=[{
            "name": "search_current_games", "arguments": {"requirement": requirement}, "reason": "查看公开桌况",
        }]))
    outputs.append(action_json(objective_status="completed", reply_to_user=reply))
    if bubbles is not None:
        outputs[-1] = json.dumps({**json.loads(outputs[-1]), "reply_bubbles": bubbles}, ensure_ascii=False)
        outputs.append(json.dumps({
            "approved": True, "needs_human": False, "reasoning_summary": "按原文放行", "violations": [],
            "item_reviews": [{"item_id": "reply_to_user", "approved": True, "violations": [],
                              "suggested_safe_text": reply, "follow_up_commitments": []}],
        }, ensure_ascii=False))
    store = owner.SQLiteAgentStore(tmp_path / "real-inventory-format.sqlite3")
    try:
        scenario.setup(store)
        trace = InMemoryTraceRecorder()
        runtime = AgentRuntime(llm_client=StaticAgentClient(outputs), store=store, trace_recorder=trace,
                               reply_self_review_enabled=bubbles is not None)
        result = runtime.handle_user_message(scenario.message, trace_id="inventory-reply-format")
        assert result.final_reply == reply and result.status == "completed"
        yield scenario, result, trace.get_trace(result.trace_id), store
    finally:
        store._connection.close()


def single_message_check(result, scenario, events, store):
    """只读取原有格式检查的结果，其他业务失败仍由回放器独立记录。"""
    validation = owner.validate_result(result, scenario, events, store, SEMANTIC_STUB)
    check = next(item for item in validation["checks"] if item["name"] == "final_reply_should_be_single_message")
    return validation, check


@pytest.mark.parametrize("fault", [
    None, "room", "missing_bubbles", "reordered", "wrong_action", "wrong_recipient", "other_review",
    "rejected", "changed_item", "no_receipt", "repeated_output", "extra_turn", "embedded_newline", "too_long",
])
def test_private_bubbles_require_exact_approved_delivery_evidence(tmp_path, fault):
    """同一私聊的气泡必须与送审、审查、最终回复及唯一备发记录逐字一致。"""
    parts = ["哈哈", "能省点事"]
    if fault == "embedded_newline":
        parts[1] = "能省点事\n再说吧"
    elif fault == "too_long":
        parts[1] = "哈" * 13
    reply = "\n".join(parts)
    with runtime_reply(tmp_path, "casual_chat_should_not_pollute_business_state", reply, bubbles=parts) as replay:
        scenario, result, events, store = replay
        by_step = {event.step: event for event in events}
        assert result.reply_bubbles == parts
        if fault == "room":
            scenario.message.metadata["is_room"] = True
        elif fault == "missing_bubbles":
            result.reply_bubbles = []
        elif fault == "reordered":
            result.reply_bubbles = parts[::-1]
        elif fault == "wrong_action":
            by_step["action_proposed"].content["reply_bubbles"] = ["另一个", "动作"]
        elif fault == "wrong_recipient":
            prompt = by_step["customer_visible_content_review_prompt"].content["messages"][-1]
            payload = json.loads(prompt["content"])
            payload["review_items"][0]["recipient_id"] = "other"
            prompt["content"] = json.dumps(payload)
        elif fault == "other_review":
            by_step["customer_visible_content_review_response"].trace_id = "another"
        elif fault == "rejected":
            by_step["customer_visible_content_review_result"].content["approved"] = False
        elif fault == "changed_item":
            by_step["customer_visible_content_review_result"].content["item_reviews"][0]["suggested_safe_text"] = "哈哈"
        elif fault == "no_receipt":
            events.remove(by_step["tool_result"])
        elif fault == "repeated_output":
            events.append(deepcopy(by_step["final_output"]))
        elif fault == "extra_turn":
            store.append_assistant_turn(result.conversation_id, reply, result.trace_id)
        _, check = single_message_check(result, scenario, events, store)
        assert check["passed"] is (fault is None)


def test_multi_table_inventory_preserves_one_verified_multiline_prepared_reply(tmp_path):
    with runtime_reply(tmp_path, "inventory_all_games_ignores_personal_profile", LIST_REPLY, requirement={}) as replay:
        scenario, result, events, store = replay
        validation, check = single_message_check(result, scenario, events, store)
        assert check["passed"] is True and validation["passed"], [
            item["name"] for item in validation["checks"] if not item["passed"]]
        queried, = result.tool_results
        assert queried.result["customer_reply_contract"]["matched_result_summaries"] == []
        assert validation["recovery_metrics"]["action_contract_error_count"] == 0
        assistants = [turn for turn in store.recent_turns(scenario.message.conversation_id)
                      if turn.role.value == "assistant" and turn.trace_id == result.trace_id]
        assert len(assistants) == 1 and assistants[0].content == LIST_REPLY
        assert assistants[0].metadata["delivery_status"] == "pending_operator_send"
        assert not store.outbound_message_drafts


@pytest.mark.parametrize("fault", ["duplicate_final", "missing_final", "wrong_final", "foreign_final",
                                   "duplicate_turn", "missing_turn", "wrong_turn", "foreign_turn",
                                   "missing_query_completion", "repeated_table", "incorrect_inventory_count"])
def test_inventory_multiline_reply_requires_both_unique_exact_output_sources(tmp_path, fault):
    with runtime_reply(tmp_path, "inventory_all_games_ignores_personal_profile", LIST_REPLY, requirement={}) as replay:
        scenario, result, events, store = replay
        final = next(event for event in events if event.step == "final_output")
        conversation = scenario.message.conversation_id
        if fault == "duplicate_final":
            events.append(deepcopy(final))
        elif fault == "missing_final":
            events.remove(final)
        elif fault == "wrong_final":
            final.content["reply"] = "不同的正文"
        elif fault == "foreign_final":
            final.trace_id = "other-turn"
        elif fault == "duplicate_turn":
            store.append_assistant_turn(conversation, LIST_REPLY, result.trace_id)
        elif fault == "missing_query_completion":
            events.remove(next(event for event in events if event.step == "tool_gateway_completed"))
        elif fault in {"repeated_table", "incorrect_inventory_count"}:
            query = next(tool for tool in result.tool_results if tool.name == "search_current_games")
            if fault == "repeated_table":
                query.result["matches"] = [query.result["matches"][0]] * 2
            else:
                query.result["customer_reply_contract"]["search_result_semantics"]["returned_game_count"] = 1
            next(event for event in events if event.step == "tool_result"
                 and event.content["name"] == "search_current_games").content = query.to_dict()
        else:
            # 先提交刻意破坏的账本状态，避免把夹具的删除事务带入校验器的生命周期事务。
            with store._connection:
                removed = store._connection.execute(
                    "DELETE FROM runtime_conversation_turns WHERE conversation_id=? AND trace_id=? AND role='assistant'",
                    (conversation, result.trace_id))
                assert removed.rowcount == 1
            if fault == "wrong_turn":
                store.append_assistant_turn(conversation, "不同的正文", result.trace_id)
            elif fault == "foreign_turn":
                store.append_assistant_turn(conversation, LIST_REPLY, "other-turn")
        validation, check = single_message_check(result, scenario, events, store)
        assert check["passed"] is False and validation["passed"] is False


@pytest.mark.parametrize("scenario_id,reply,requirement", [
    ("inventory_explicit_game_overrides_profile", "现在一桌：\n杭麻1块，三缺一", {"game_type": "hangzhou_mahjong"}),
    ("casual_chat_should_not_pollute_business_state", "嗯。\n确实。", None),
])
def test_single_table_and_ordinary_replies_keep_single_line_style(tmp_path, scenario_id, reply, requirement):
    with runtime_reply(tmp_path, scenario_id, reply, requirement=requirement) as replay:
        scenario, result, events, store = replay
        validation, check = single_message_check(result, scenario, events, store)
        assert check["passed"] is False and validation["passed"] is False
