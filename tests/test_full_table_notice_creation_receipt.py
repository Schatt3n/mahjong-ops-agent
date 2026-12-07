"""验证建局回执里的提醒事实来自真正的授权路线，且没有提前生成通知责任。"""

from datetime import datetime

import pytest

from mahjong_agent_runtime import (
    AgentAction, CustomerProfile, InMemoryAgentStore, InMemoryTraceRecorder, SQLiteAgentStore,
    ToolCall, ToolGateway, UserMessage,
)
from mahjong_agent_runtime.customer_visible_contract import customer_visible_text_contract_violations
from mahjong_agent_runtime.customer_visible_review import build_reply_self_review_payload, item_reviews_approved
from mahjong_agent_runtime.domains.context_builders.tool_results import compact_tool_result_dict
from mahjong_agent_runtime.domains.full_table_notice import (
    FULL_TABLE_NOTICE_TASK_TYPE, full_table_notice_creation_receipt,
)
from mahjong_agent_runtime.group_chat.models import ChannelIdentity, GroupRoomPolicy
from mahjong_agent_runtime.models import using_clock
from mahjong_agent_runtime.services import ToolExecutionService


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize(("route", "verified"), [
    ("same_private_thread", True),
    ("no_contact", False),
    ("no_friend", False),
    ("no_private_permission", False),
    ("room_outbound_disabled", False),
    ("no_linked_room", False),
    ("first_eligible_room_has_other_thread", False),
])
def test_private_creation_receipt_verifies_the_existing_notice_route(backend, route, verified, tmp_path):
    """实际建局回执与成局任务使用同一个房间选择，未齐时只读，不提前安排私聊。"""
    store = InMemoryAgentStore() if backend == "memory" else SQLiteAgentStore(tmp_path / "receipts.sqlite3")
    at = datetime.fromisoformat("2026-11-25T09:07:00+08:00")
    conversation_id, organizer_id = "im:dm:room:applicant", "applicant"
    message = UserMessage(conversation_id, organizer_id, "发起人", "帮我组个一块底的红中，组好了跟我说下", sent_at=at)
    trace = InMemoryTraceRecorder()
    service = ToolExecutionService(store, ToolGateway(store), trace)
    action = AgentAction(goal="发起红中桌", objective_status="needs_tool", reasoning_summary="顾客已同意组局",
        tool_calls=[ToolCall("create_game", {
            "organizer_id": organizer_id,
            "organizer_name": "发起人",
            "requirement": {"game_type": "red_center_mahjong", "stake": "1", "start_time_kind": "asap_when_full"},
            "known_players": [{"customer_id": organizer_id, "display_name": "发起人"}],
        })])

    with using_clock(lambda: at):
        store.upsert_customer(CustomerProfile(customer_id=organizer_id, display_name="发起人",
                                              no_contact=route == "no_contact"))
        if route != "no_linked_room":
            store.upsert_group_room_policy(GroupRoomPolicy("z-room", channel="local",
                                                          outbound_enabled=route != "room_outbound_disabled"))
        store.upsert_channel_identity(ChannelIdentity("local", "local-sender", organizer_id, "发起人", conversation_id,
            can_private_message=route != "no_private_permission", is_friend=route != "no_friend"))
        if route == "first_eligible_room_has_other_thread":
            store.upsert_group_room_policy(GroupRoomPolicy("a-room", channel="external"))
            store.upsert_channel_identity(ChannelIdentity("external", "external-sender", organizer_id, "发起人",
                "im:dm:external:applicant", can_private_message=True, is_friend=True))
        store.append_user_turn(message, trace_id=message.message_id)
        result, = service.execute_tool_calls(action, message=message, trace_id=message.message_id,
            previous_step_tool_results=[], step_index=1, run_id="create-notice-receipt",
            run_version=store.conversation_version(conversation_id)).tool_results

        assert result.called and result.allowed and result.error is None, result.to_dict()
        notice = {"status": "not_triggered", "same_conversation_private_route_verified": verified}
        assert result.result["full_table_notice"] == notice
        assert compact_tool_result_dict(result.to_dict())["result"]["full_table_notice"] == notice
        assert not [task for task in store.scheduled_tasks.values() if task.task_type == FULL_TABLE_NOTICE_TASK_TYPE]
        game_id = result.result["game"]["game_id"]
        text = "还在凑，齐了可以在这儿叫你。打多久还没定。"
        review_items = [{"item_id": "reply_to_user", "recipient_id": organizer_id, "text": text}]
        payload = build_reply_self_review_payload(message=message,
            action=AgentAction("说明组局进度", "completed", "", reply_to_user=text),
            review_items=review_items, review_scope="reply_to_user", context_payload={"turn_tool_evidence": [result.to_dict()]})
        assert any("本轮已成功登记本人委托的桌" in rule
                   for rule in payload["semantic_fidelity_contract"]["rules"])
        evidence = payload["follow_up_commitment_evidence"]
        if verified:
            assert [(item["ref"], item["kind"], item["status"]) for item in evidence] == [
                (f"full_table_notice:{game_id}", "full_table_notice", "awaiting_full_table")]
        else:
            assert evidence == []
        assert item_reviews_approved([{"item_id": "reply_to_user", "approved": True, "suggested_safe_text": text,
            "follow_up_commitments": [{"quote": "齐了可以在这儿叫你", "kind": "full_table_notice",
                                       "arrangement_ref": f"full_table_notice:{game_id}"}]}], review_items,
            follow_up_evidence=evidence) is verified
        assert full_table_notice_creation_receipt(store, game_id, conversation_id=conversation_id,
                                                  organizer_id="other", at=at) is None
        assert full_table_notice_creation_receipt(store, game_id, conversation_id="other-thread",
                                                  organizer_id=organizer_id, at=at) is None

        if route in {"same_private_thread", "first_eligible_room_has_other_thread"}:
            for customer_id in ("second", "third", "fourth"):
                store.join_game(game_id=game_id, customer_id=customer_id, display_name=customer_id, trace_id="fill-table",
                                schedule_full_table_notice=True)
            task, = [task for task in store.scheduled_tasks.values() if task.task_type == FULL_TABLE_NOTICE_TASK_TYPE]
            assert task.subject_id == organizer_id
            assert (task.conversation_id == conversation_id) is verified
            assert full_table_notice_creation_receipt(store, game_id, conversation_id=conversation_id,
                                                      organizer_id=organizer_id, at=at) is None


def test_full_table_notice_receipt_fields_are_internal_identifiers():
    """只拦专用字段标识，正常的中文提醒状态能进入后续审查。"""
    for field in ("full_table_notice", "same_conversation_private_route_verified"):
        assert f"internal_identifier:{field}" in customer_visible_text_contract_violations(field)
    assert customer_visible_text_contract_violations("人还没齐，成局提醒还没发。") == []


def test_existing_table_progress_does_not_reapply_creation_reply_review():
    """历史通知请求仍可保留，但普通局况追问不再使用首次建局的必答项。"""
    message = UserMessage("im:dm:room:applicant", "applicant", "顾客", "这桌还有几位没齐？")
    reply = "还差三位。"
    payload = build_reply_self_review_payload(message=message,
        action=AgentAction("答这桌进展", "completed", "", reply_to_user=reply),
        review_items=[{"item_id": "reply_to_user", "recipient_id": "applicant", "text": reply}],
        review_scope="reply_to_user", context_payload={"recent_conversation": [
            {"role": "user", "content": "人齐了喊我。"},
        ]})
    assert payload["follow_up_commitment_evidence"] == []
    rules = payload["semantic_fidelity_contract"]["rules"]
    assert any("旧时长或通知无需每轮重新交代" in rule for rule in rules)
    assert not any("本轮已成功登记本人委托的桌" in rule for rule in rules)


@pytest.mark.parametrize("verified", [True, False])
def test_existing_table_notice_keeps_verified_condition_separate_from_new_work(verified):
    """原桌渠道重新核验只支持条件式答复，仍不产生本轮创建义务。"""
    message = UserMessage("im:dm:room:applicant", "applicant", "顾客", "这桌还有几位没齐？")
    text = "还差三位。"
    payload = build_reply_self_review_payload(message=message,
        action=AgentAction("答这桌进展", "completed", "", reply_to_user=text),
        review_items=[{"item_id": "reply_to_user", "recipient_id": "applicant", "text": text}],
        review_scope="reply_to_user", context_payload={"existing_own_full_table_notice": {
            "game_id": "same-table", "status": "not_triggered", "same_conversation_private_route_verified": verified,
        }})
    evidence = payload["follow_up_commitment_evidence"]
    assert [(item["ref"], item["status"]) for item in evidence] == (
        [("full_table_notice:same-table", "awaiting_full_table")] if verified else []
    )
    assert not any("本轮已成功登记本人委托的桌" in rule for rule in payload["semantic_fidelity_contract"]["rules"])
