"""审查传输投影只消除精确副本，完整事实可逆且原证据不变。"""

from copy import deepcopy
import json

import pytest

from mahjong_agent_runtime import AgentAction, InMemoryTraceRecorder, StaticAgentClient, UserMessage
from mahjong_agent_runtime.customer_visible_review import (
    build_reply_self_review_payload, expand_review_transport_references, project_review_transport_payload,
    read_reply_review_system_contract,
)
from mahjong_agent_runtime.domains.query_contract import game_query_strategy_contract
from mahjong_agent_runtime.visibility import CustomerVisibleProcessor


def source_payload():
    contract = game_query_strategy_contract()
    failed = {"name": "create_game", "called": False, "allowed": False, "call_id": "denied",
              "error": "rejected", "deduplicated": False,
              "result": {"instruction": "原限制仍有效", "known_facts": {"seat_count": 3}}}
    read = {"name": "search_current_games", "called": True, "allowed": True, "call_id": "read",
            "error": None, "deduplicated": False, "result": {"matches": [], "requirement": {"stake": "1"},
                "customer_reply_contract": {"evidence_scope": {"supports_narrower_empty_claim": True},
                    "game_query_strategy_contract": contract}}}
    return {"game_query_strategy_contract": contract, "previous_tool_results": [failed, read],
            "turn_tool_evidence": [failed, read], "recent_conversation_tail": [
                {"role": "tool", "content": json.dumps([read], ensure_ascii=False)},
                {"role": "user", "content": json.dumps([read], ensure_ascii=False)}]}


def test_review_transport_roundtrip_preserves_order_failure_history_and_source():
    source = source_payload()
    snapshot = deepcopy(source)
    projected = project_review_transport_payload(source)
    assert source == snapshot
    assert len(json.dumps(projected, ensure_ascii=False)) < len(json.dumps(source, ensure_ascii=False)) * .7
    assert [row["result_reference"]["index"] for row in projected["previous_tool_results"]] == [0, 1]
    assert projected["turn_tool_evidence"][0] == source["turn_tool_evidence"][0]
    assert projected["turn_tool_evidence"][1]["result"]["customer_reply_contract"]["game_query_strategy_contract"] == {
        "contract_reference": "game_query_strategy_contract"}
    assert projected["recent_conversation_tail"][1] == source["recent_conversation_tail"][1]
    assert expand_review_transport_references(projected) == source
    assert project_review_transport_payload(source) == projected


def test_review_prefix_precedes_recipient_policy_and_turn_evidence():
    """正式审查与预审共用的请求先给通用规则，按收件范围保留授权与条件合同。"""
    processor = CustomerVisibleProcessor(llm_client=StaticAgentClient([]), trace_recorder=InMemoryTraceRecorder(),
                                         timeout_seconds=5, review_enabled=True)
    prefixes = []
    for scope, recipient, audience in (("reply_to_user", "own", "private"), ("group_board", "room", "public_group")):
        direct = scope == "reply_to_user"
        text = f"待审文稿-{recipient}"
        visibility = {"audience": audience, "private_identities_allowed": False}
        context = {**source_payload(), "customer_visibility_contract": visibility}
        _, _, payload, messages = processor.prepare_content_review_request(
            message=UserMessage("dm", "own", "本人", "我想看下今晚的局"),
            action=AgentAction(goal="核对局况", objective_status="completed", reasoning_summary="", reply_to_user=text),
            review_items=[{"item_id": "reply", "recipient_id": recipient, "text": text,
                           "channel": "private" if direct else "group"}],
            context_payload=context, review_scope=scope,
        )
        assert [message["role"] for message in messages] == ["system", "system", "user"]
        assert messages[0]["content"] == processor.review_prompt_path.read_text(encoding="utf-8")
        system = messages[1]["content"]
        assert text not in system and "我想看下今晚的局" not in system
        contract = read_reply_review_system_contract(messages)
        assert list(contract) == ["review_contract", "game_query_strategy_contract", "semantic_fidelity_rules",
                                  "customer_service_review_contract", "customer_visibility_contract"]
        flag = "allow_known_condition_omission_without_game_option"
        service = contract["customer_service_review_contract"]
        assert list(service)[-1] == flag and service[flag] is direct
        assert contract["customer_visibility_contract"] == visibility
        prefixes.append(system.split(f'"{flag}": ', 1)[0])

        user = json.loads(messages[-1]["content"])
        assert list(user)[0] == "review_goal"
        assert ("external_action_attribution_contract" in user) is direct
        if direct:
            assert list(user)[:5] == ["review_goal", "review_scope", "semantic_fidelity_contract",
                                      "review_contract_extensions", "external_action_attribution_contract"]
            fidelity = list(user["semantic_fidelity_contract"])
            assert fidelity.index("response_scope_source") < fidelity.index("allow_known_user_echo_omission")
            assert fidelity.index("source_order") < fidelity.index("availability_claim_interpretation")
            assert fidelity.index("turn_specific_rules") < fidelity.index("seat_count_evidence")
            assert fidelity.index("response_scope_source") < fidelity.index("game_availability_evidence")
        assert list(user).index("semantic_fidelity_contract") < list(user).index("action_boundary")
        assert list(user).index("review_scope") < list(user).index("review_items")
        restored = expand_review_transport_references(user, system_message=messages[:-1])
        assert restored["review_contract"]["field_types"] == payload["review_contract"]["field_types"]
        assert restored["review_items"] == payload["review_items"]
        assert restored["previous_tool_results"] == context["previous_tool_results"]
        assert restored["turn_tool_evidence"] == context["turn_tool_evidence"]
    assert prefixes[0] == prefixes[1]


def test_review_prefix_is_byte_identical_before_conditional_contracts():
    """第一人称原话触发动作归属核验时，前面的固定审查规则与来源优先级仍逐字节一致。"""
    processor = CustomerVisibleProcessor(llm_client=StaticAgentClient([]), trace_recorder=InMemoryTraceRecorder(),
                                         timeout_seconds=5, review_enabled=True)
    prefixes = []
    for text in ("今晚有局吗", "我今晚有局吗"):
        _, _, _, messages = processor.prepare_content_review_request(
            message=UserMessage("dm", "own", "本人", text),
            action=AgentAction(goal="核对局况", objective_status="completed", reasoning_summary="", reply_to_user="暂时没有哦"),
            review_items=[{"item_id": "reply", "recipient_id": "own", "text": "暂时没有哦", "channel": "private"}],
            context_payload=source_payload(), review_scope="reply_to_user",
        )
        user = messages[-1]["content"]
        assert ("external_action_attribution_contract" in json.loads(user)) == text.startswith("我")
        # 第一人称开关同时改变按轮条款和输出扩展，二者都应出现在固定前缀之后。
        prefix, separator, conditional = user.partition('"turn_specific_rules":')
        assert separator and '"source_order":' in prefix and '"response_scope_source":' in prefix
        assert '"review_contract_extensions":' in conditional
        assert ("external_action_attribution_contract" in conditional.split('"seat_count_evidence":')[0]) == text.startswith("我")
        prefixes.append(tuple(block["content"].encode() for block in messages[:-1]) + (prefix.encode(),))
    assert prefixes[0] == prefixes[1]


def test_review_prefix_keeps_tool_drafts_isolated():
    """草稿只携带收件范围内的桌况和草稿专用合同，发起人资料不得进入任何消息。"""
    processor = CustomerVisibleProcessor(llm_client=StaticAgentClient([]), trace_recorder=InMemoryTraceRecorder(),
                                         timeout_seconds=5, review_enabled=True)
    item = {"item_id": "invite", "recipient_id": "other", "text": "今晚来吗？",
            "recipient_visible_table": {"game_type": "红中"}}
    _, _, payload, messages = processor.prepare_content_review_request(
        message=UserMessage("dm", "own", "本人", "发起人独有原话"),
        action=AgentAction(goal="待审邀约", objective_status="completed", reasoning_summary=""),
        review_items=[{**item, "private_note": "发起人独有备注"}],
        context_payload={"customer_visibility_contract": {"message_scope": "发起人独有授权"}}, review_scope="tool_calls",
    )
    assert all("发起人独有" not in message["content"] for message in messages)
    assert list(read_reply_review_system_contract(messages)) == ["review_contract", "semantic_fidelity_rules"]
    user = json.loads(messages[-1]["content"])
    assert list(user) == ["review_scope", "review_items"] and user["review_items"] == [item]
    # 审计展开统一补空的最近工具列表，实际发送的草稿不含该字段。
    assert expand_review_transport_references(user, system_message=messages[:-1]) == {**payload, "previous_tool_results": []}


@pytest.mark.parametrize(("delivery_status", "source", "applies"), [
    ("delivered", "private", True), ("pending_operator_send", "private", False), ("delivered", "group", False),
])
def test_departure_follow_up_review_rules_require_delivered_private_history(delivery_status, source, applies):
    text = "行，不勉强你。以后想打牌再招呼我。"
    payload = build_reply_self_review_payload(
        message=UserMessage("own", "customer", "本人", "我不想说了", metadata={"source": source}),
        action=AgentAction(goal="回应拒谈", objective_status="completed", reasoning_summary="", reply_to_user=text),
        review_items=[{"item_id": "reply", "recipient_id": "customer", "text": text}], review_scope="reply_to_user",
        context_payload={"recent_conversation": [{"role": "assistant", "content": "这桌怎么退群了？",
            "metadata": {"message_type": "table_departure_follow_up", "delivery_status": delivery_status}}]},
    )
    review_fidelity = json.dumps(payload["semantic_fidelity_contract"], ensure_ascii=False)
    assert ("以后想打牌再招呼" in review_fidelity) is applies


def test_review_builder_projects_after_privacy_filtering_without_mutating_context():
    source = source_payload()
    context = {"previous_tool_results": source["previous_tool_results"],
               "turn_tool_evidence": source["turn_tool_evidence"],
               "recent_conversation": source["recent_conversation_tail"]}
    snapshot = deepcopy(context)
    message = UserMessage(conversation_id="own", sender_id="customer", sender_name="本人", text="只看一下")
    action = AgentAction(goal="告知查询结果", objective_status="completed", reasoning_summary="如实告知", reply_to_user="暂时没查到。")
    payload = build_reply_self_review_payload(message=message, action=action, context_payload=context,
        review_scope="reply_to_user", review_items=[{"recipient_id": "customer", "text": action.reply_to_user}])
    assert context == snapshot
    assert payload["previous_tool_results"][0]["result_reference"]["index"] == 0
    expanded = expand_review_transport_references(payload)
    assert expanded["previous_tool_results"] == context["previous_tool_results"]
    assert expanded["turn_tool_evidence"] == context["turn_tool_evidence"]


@pytest.mark.parametrize("serialize_history", [False, True])
def test_revision_review_reads_the_current_draft_and_business_evidence_without_previous_wording_results(serialize_history):
    """删掉旧评审草稿不等于删掉用户实收的上文、真实招募进度或业务拒绝。"""
    previous_review = {"name": "customer_visible_content_review", "called": True, "allowed": True, "result": {
        "approved": False, "review_scope": "reply_to_user", "violations": ["unsupported_follow_up_commitment"],
        "items": [{"text": "这桌给你记上了，还差三位，正帮你凑。"}],
        "item_reviews": [{"suggested_safe_text": "我接着帮你找合适的人。"}],
    }}
    previous_generation = {"name": "customer_visible_text_generation", "called": True, "allowed": True,
        "result": {"item_rewrites": [{"final_text": "未发出的邀约文案"}]}}
    failed_lookup, actual_lookup = source_payload()["turn_tool_evidence"]
    drafts = {"name": "create_invite_drafts", "called": True, "allowed": True, "result": {
        "drafts": [{"status": "pending_approval", "game_id": "game"}],
    }}
    delivered = {"role": "assistant", "content": "刚才确认的是七点半。", "metadata": {"delivery_status": "delivered"}}

    def history(content):
        return {"role": "tool", "content": json.dumps(content, ensure_ascii=False) if serialize_history else content}

    context = {"previous_tool_results": [previous_review],
        "turn_tool_evidence": [failed_lookup, actual_lookup, previous_generation, drafts, previous_review],
        "recent_conversation": [delivered, history(previous_review), history([previous_generation, actual_lookup])]}
    untouched = deepcopy(context)
    message = UserMessage(conversation_id="own", sender_id="customer", sender_name="本人", text="七点半开可以，凑一桌吧")
    text = "七点半这桌给你记上了，还差三位。"
    action = AgentAction(goal="回告真实登记", objective_status="completed", reasoning_summary="如实告知", reply_to_user=text)
    payload = expand_review_transport_references(build_reply_self_review_payload(message=message, action=action,
        context_payload=context, review_scope="reply_to_user", review_items=[{"recipient_id": "customer", "text": text}]))
    assert context == untouched
    assert payload["review_items"][0]["text"] == text
    assert payload["previous_tool_results"] == []
    assert payload["turn_tool_evidence"] == [failed_lookup, actual_lookup, drafts]
    assert payload["recent_conversation_tail"] == [delivered, history([actual_lookup])]


def test_distinct_history_contracts_and_boolean_number_facts_are_not_collapsed():
    source = source_payload()
    source["previous_tool_results"] = deepcopy(source["previous_tool_results"])
    source["previous_tool_results"][0]["result"]["known_facts"]["seat_count"] = True
    source["turn_tool_evidence"][0]["result"]["known_facts"]["seat_count"] = 1
    old = json.loads(source["recent_conversation_tail"][0]["content"])
    old[0]["result"]["customer_reply_contract"]["game_query_strategy_contract"]["query_result_reporting"] = "旧版限定范围"
    source["recent_conversation_tail"][0]["content"] = json.dumps(old, ensure_ascii=False)
    projected = project_review_transport_payload(source)
    assert "result_reference" not in projected["previous_tool_results"][0]
    assert json.loads(projected["recent_conversation_tail"][0]["content"]) == old
    assert expand_review_transport_references(projected) == source


@pytest.mark.parametrize("shape", ["list", "object", "json_object"])
def test_structured_tool_history_is_losslessly_projected_without_touching_user_text(shape):
    source = source_payload()
    result = deepcopy(source["turn_tool_evidence"][1])
    source["recent_conversation_tail"][0]["content"] = (
        [result] if shape == "list" else result if shape == "object" else json.dumps(result, ensure_ascii=False))
    projected = project_review_transport_payload(source)
    assert expand_review_transport_references(projected) == source
    assert projected["recent_conversation_tail"][0] != source["recent_conversation_tail"][0]
    assert projected["recent_conversation_tail"][1] == source["recent_conversation_tail"][1]


@pytest.mark.parametrize("fault", ["index", "boolean_index", "source", "call_id", "shell", "contract", "missing_anchor", "cycle"])
def test_invalid_transport_references_cannot_be_used_as_full_gate_evidence(fault):
    projected = project_review_transport_payload(source_payload())
    reference = projected["previous_tool_results"][0]["result_reference"]
    if fault == "index":
        reference["index"] = 99
    elif fault == "boolean_index":
        reference["index"] = False
    elif fault == "source":
        reference["source"] = "another_conversation"
    elif fault == "call_id":
        reference["call_id"] = "unrelated"
    elif fault == "shell":
        projected["previous_tool_results"][0]["allowed"] = True
    elif fault == "contract":
        projected["turn_tool_evidence"][1]["result"]["customer_reply_contract"]["game_query_strategy_contract"] = {
            "contract_reference": "another_contract"}
    elif fault == "missing_anchor":
        del projected["game_query_strategy_contract"]
    else:
        projected["turn_tool_evidence"][0] = deepcopy(projected["previous_tool_results"][0])
    with pytest.raises(ValueError):
        expand_review_transport_references(projected)
