"""验证组局流程知识经主模型实际请求传输，且只随客户来话提供。"""

import json
import re

import pytest

from mahjong_agent_runtime import (
    AgentAction,
    AgentRuntime,
    InMemoryAgentStore,
    InMemoryTraceRecorder,
    StaticAgentClient,
    SystemTriggerMessage,
    UserMessage,
)


@pytest.fixture
def runtime():
    """只用一次预设主模型动作检查传输，避免混入话术审查或外部请求。"""
    action = AgentAction(
        goal="接收当前消息",
        objective_status="completed",
        reasoning_summary="本轮无须执行业务操作。",
        response_mode="silent",
        silence_reason="无需新增回复",
        stop_reason={"can_stop": True, "why": "本轮已处理", "pending_work": [], "depends_on_tool_results": False},
    )
    return AgentRuntime(
        llm_client=StaticAgentClient([json.dumps(action.to_dict(), ensure_ascii=False)]),
        store=InMemoryAgentStore(),
        trace_recorder=InMemoryTraceRecorder(),
    )


@pytest.mark.parametrize("source", ["private", "group"])
def test_initial_customer_message_sends_static_workflow_and_traces_version(runtime, source):
    foreign = UserMessage("other-conversation", "other-customer", "隔壁顾客", "别把这句独有聊天带进来")
    runtime.store.append_user_turn(foreign, "foreign-input")
    metadata = {"source": source}
    if source == "group":
        metadata["reply_constraints"] = {"max_length": 30, "no_private_info": True}
    message = UserMessage(
        conversation_id=f"{source}-conversation",
        sender_id="current-customer",
        sender_name="当前顾客昵称",
        text="刚到家。",
        metadata=metadata,
    )

    result = runtime.handle_user_message(message, trace_id=f"{source}-workflow")

    assert result.status == "completed"
    assert len(runtime.llm_client.calls) == 1
    messages = runtime.llm_client.calls[0]["messages"]
    assert messages[-1]["role"] == "user"
    sent = json.loads(messages[-1]["content"])
    assert sent["current_message"]["text"] == message.text
    reference = sent["workflow_reference"]
    assert set(reference) == {"workflow_id", "version", "applies_when", "guidance", "examples"}
    assert reference["workflow_id"] == "game_matching"
    assert reference["version"] == "2"
    assert isinstance(reference["applies_when"], str) and reference["applies_when"].strip()
    assert isinstance(reference["guidance"], str) and reference["guidance"].strip()
    assert isinstance(reference["examples"], list) and reference["examples"]
    encoded = json.dumps(reference, ensure_ascii=False)
    for value in (message.sender_id, message.sender_name, message.text, foreign.sender_id, foreign.text):
        assert value not in encoded
    assert re.search(r"https?://|\]\(|(?:docs|eval|runtime_data)/", encoded) is None
    assert "available_tools" not in sent
    assert not result.tool_results

    events = {event.step: event.content for event in runtime.trace_recorder.get_trace(result.trace_id)}
    assert events["context_built"]["workflow_reference"] == reference
    assert events["llm_prompt"]["messages"] == messages
    assert events["context_packed"]["workflow_reference_id"] == reference["workflow_id"]
    assert events["context_packed"]["workflow_reference_version"] == reference["version"]


@pytest.mark.parametrize("entry", ["system_trigger", "system_event"])
def test_system_messages_do_not_send_or_audit_customer_workflow(runtime, entry):
    if entry == "system_trigger":
        trigger = SystemTriggerMessage(
            trigger_id="full-table-notice",
            trigger_type="group_game_full",
            conversation_id="customer-conversation",
            sender_id="customer",
            sender_name="顾客",
            payload={},
        )
        result = runtime.handle_system_trigger(trigger, trace_id=entry)
    else:
        event = UserMessage("customer-conversation", "customer", "顾客", "内部任务到期")
        result = runtime.handle_system_event(event, trace_id=entry)

    events = {event.step: event.content for event in runtime.trace_recorder.get_trace(result.trace_id)}
    assert f"{entry}_received" in events
    assert len(runtime.llm_client.calls) == 1
    messages = runtime.llm_client.calls[0]["messages"]
    assert "workflow_reference" not in json.loads(messages[-1]["content"])
    assert "workflow_reference" not in events["context_built"]
    assert events["context_packed"].get("workflow_reference_id") is None
    assert events["context_packed"].get("workflow_reference_version") is None
