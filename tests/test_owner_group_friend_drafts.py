"""通过本机 HTTP 验证 Agent 起草、老板确认和群聊身份的可信执行边界。"""

from __future__ import annotations

import json
from io import BytesIO
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from tests.test_agent_app import local_agent_http


GROUP = "approved-group@chatroom"
MESSAGE = "source-message-private"
MEMBER = "opaque-selected-member"
GREETING = "你好，想加一下你的微信。"
PREPARE = {"action": "prepare", "room_id": GROUP, "message_id": MESSAGE,
           "instruction": "给这条消息的发言人起草一份好友申请", "request_id": "draft-client-123"}
PREPARE_MEMBER = {"action": "prepare", "room_id": GROUP, "member_ref": MEMBER,
                  "instruction": "给选中的群成员起草一份好友申请", "request_id": "roster-client-123"}


@pytest.fixture
def draft_adapter(local_agent_http, monkeypatch):
    """保留适配器调用和单条回执，所有联系人、群和操作均为合成数据。"""
    state = SimpleNamespace(scope="account-friends-a", enabled=True, can_resolve=True,
                            calls=[], sent=[], uncertain=False, group_members=None)

    def request(path, *, payload, timeout_seconds):
        assert path == "/friend-requests"
        state.calls.append(payload)
        result = {"ok": True, "scope": state.scope}
        action = payload["action"]
        if action == "capabilities":
            capabilities = {"send": True, "accept": True}
            if state.group_members is not None:
                capabilities["group_members"] = state.group_members
            return {**result, "capabilities": capabilities, "send_enabled": state.enabled}
        assert payload["scope"] == state.scope
        if action in {"resolve_group_message", "resolve_group_member"}:
            assert payload["room_id"] == GROUP
            if action == "resolve_group_message":
                assert payload["message_id"] == MESSAGE
            elif payload["member_ref"] != MEMBER:
                raise HTTPError(path, 404, "invalid selected member", {},
                                BytesIO(b'{"error":"friend_group_source_unavailable"}'))
            return {**result, "item": {
                "display_name": "合成群友", "recipient_ref": "opaque-confirmed-recipient",
                "expires_at": "2099-01-01T00:00:00+00:00",
            } if state.can_resolve else None}
        if action == "send":
            assert payload["recipient_ref"] == "opaque-confirmed-recipient" and payload["confirmed"] is True
            state.sent.append(payload)
            return {**result, "operation": {"state": "unknown" if state.uncertain else "pending"}}
        assert action == "status" and payload["request_id"] == state.sent[0]["request_id"]
        return {**result, "operation": {"state": "succeeded"}}

    monkeypatch.setattr(local_agent_http.app, "request_local_json", request)
    return state


def draft_request(context, body=None, *, authenticated=True, same_origin=True):
    """使用与工作台一致的认证和请求来源访问草稿接口。"""
    headers = dict(context.headers) if authenticated else {"Content-Type": "application/json"}
    headers["Origin"] = context.base if same_origin else "http://other.invalid"
    req = Request(f"{context.base}/api/wechat/friend-drafts", headers=headers,
                  data=json.dumps(body).encode() if body is not None else None)
    try:
        response = urlopen(req, timeout=5)
    except HTTPError as error:
        response = error
    with response:
        return response.status, json.load(response)


def simulate_agent_draft(context):
    """准备一次只含老板指令的模型起草和一次沿用生产结构的原文批准结果。"""
    context.runtime.action_processor.reply_self_review_enabled = True
    context.client.outputs.extend([
        json.dumps({"action": "draft", "greeting": GREETING}),
        json.dumps({"approved": True, "needs_human": False, "reasoning_summary": "原样放行。", "violations": [],
                    "item_reviews": [{"item_id": "friend_request.greeting", "approved": True,
                                      "suggested_safe_text": GREETING, "reasoning_summary": "通过。", "violations": []}]}),
    ])


def test_owner_agent_prepares_private_draft_and_one_confirmation_sends_once(local_agent_http, draft_adapter):
    """群证据只用于固定对象，通用 Agent 入口不能看到这个店家工具。"""
    context = local_agent_http
    simulate_agent_draft(context)
    assert draft_request(context, PREPARE, authenticated=False)[0] == 401
    assert draft_request(context, PREPARE, same_origin=False)[0] == 403
    assert draft_adapter.calls == []
    status, prepared = draft_request(context, PREPARE)
    assert status == 200 and prepared["draft"]["state"] == "awaiting_confirmation"
    view = prepared["draft"]
    assert view["greeting"] == GREETING and view["display_name"] == "合成群友"
    assert "opaque-confirmed-recipient" not in json.dumps(prepared)
    assert draft_adapter.sent == []
    assert draft_request(context, PREPARE)[1] == prepared
    assert draft_request(context)[1]["items"] == [view]
    assert all(spec["name"] != "prepare_wechat_friend_draft"
               for spec in context.runtime.tool_gateway.tool_specs_for_prompt())
    model_projection = json.dumps(context.client.calls[0], ensure_ascii=False)
    assert PREPARE["instruction"] in model_projection and MESSAGE not in model_projection and GROUP not in model_projection
    assert "opaque-confirmed-recipient" not in model_projection and "合成群友" not in model_projection

    approve = {"action": "approve", "draft_id": view["draft_id"], "confirmed": True}
    assert draft_request(context, {**approve, "confirmed": False})[0] == 400
    assert draft_request(context, {**approve, "message": "换一条"})[0] == 400
    status, unapproved = draft_request(context, {"action": "status", "draft_id": view["draft_id"]})
    assert status == 200 and unapproved["draft"] == view
    assert all(call["action"] != "status" for call in draft_adapter.calls)
    draft_adapter.enabled = False
    assert draft_request(context, approve)[1]["error"] == "friend_send_disabled"
    assert draft_request(context)[1]["items"] == [view]
    draft_adapter.enabled = True
    assert draft_request(context, approve)[1]["draft"]["state"] == "pending"
    assert draft_request(context, approve)[1]["draft"]["state"] == "pending"
    assert [operation["message"] for operation in draft_adapter.sent] == [GREETING]
    assert draft_adapter.sent[0]["request_id"] == view["draft_id"]
    confirmed = draft_request(context, {"action": "status", "draft_id": view["draft_id"]})
    assert confirmed[1]["draft"]["state"] == "succeeded"
    names = [event.step for event in context.runtime.trace_recorder.get_trace(view["trace_id"])]
    assert "tool_gateway_completed" in names and "owner_friend_draft_approved" in names


def test_unverified_member_or_agent_clarification_creates_no_draft(local_agent_http, draft_adapter):
    """成员凭据缺失或模型建议澄清时，待办和外发都保持空。"""
    context = local_agent_http
    draft_adapter.can_resolve = False
    status, unresolved = draft_request(context, PREPARE)
    assert status == 409 and unresolved["error"] == "friend_group_source_unavailable"
    assert context.client.calls == []
    draft_adapter.can_resolve = True
    context.client.outputs.append(json.dumps({"action": "clarify", "greeting": ""}))
    status, clarification = draft_request(context, PREPARE)
    assert status == 422 and clarification["error"] == "friend_draft_needs_instruction"
    assert draft_request(context)[1]["items"] == [] and draft_adapter.sent == []


def test_owner_can_prepare_and_confirm_once_for_a_roster_member_without_a_message(local_agent_http, draft_adapter):
    """名单凭据在服务端绑定，草稿允许空消息编号且依旧要老板原样确认。"""
    context = local_agent_http
    draft_adapter.group_members = True
    simulate_agent_draft(context)
    status, prepared = draft_request(context, PREPARE_MEMBER)
    assert status == 200 and prepared["draft"]["state"] == "awaiting_confirmation"
    assert prepared["draft"]["greeting"] == GREETING
    assert draft_adapter.calls[-1] == {
        "action": "resolve_group_member", "scope": draft_adapter.scope, "room_id": GROUP, "member_ref": MEMBER,
    }
    assert not draft_adapter.sent
    draft_id = prepared["draft"]["draft_id"]
    saved = context.runtime.store.get_friend_request_draft(draft_id)
    assert (saved.room_id, saved.message_id, saved.recipient_ref) == (GROUP, "", "opaque-confirmed-recipient")
    projection = json.dumps(context.client.calls[0], ensure_ascii=False)
    assert PREPARE_MEMBER["instruction"] in projection
    assert all(value not in projection for value in (MEMBER, GROUP, saved.recipient_ref, saved.display_name))
    assert draft_request(context, PREPARE_MEMBER)[1] == prepared

    approval = {"action": "approve", "draft_id": draft_id, "confirmed": True}
    assert draft_request(context, approval)[1]["draft"]["state"] == "pending"
    assert draft_request(context, approval)[1]["draft"]["state"] == "pending"
    assert draft_adapter.sent == [{"action": "send", "scope": draft_adapter.scope, "request_id": draft_id,
                                   "recipient_ref": saved.recipient_ref, "message": GREETING, "confirmed": True}]


def test_roster_preparation_rejects_wrong_reference_missing_ticket_and_ambiguous_source(local_agent_http, draft_adapter):
    """旧通道能力、无效名单凭据及缺少微信申请凭据都在模型起草前终止。"""
    context = local_agent_http
    assert draft_request(context, PREPARE_MEMBER)[1]["error"] == "friend_unsupported"
    draft_adapter.group_members = True
    assert draft_request(context, {**PREPARE_MEMBER, "message_id": MESSAGE})[0] == 400
    no_source = {key: value for key, value in PREPARE_MEMBER.items() if key != "member_ref"}
    assert draft_request(context, no_source)[0] == 400
    status, denied = draft_request(context, {**PREPARE_MEMBER, "member_ref": "wrong-member-ref"})
    assert status == 404 and denied["error"] == "friend_group_source_unavailable"
    draft_adapter.can_resolve = False
    status, no_ticket = draft_request(context, PREPARE_MEMBER)
    assert status == 409 and no_ticket["error"] == "friend_group_source_unavailable"
    assert "微信暂未提供" in no_ticket["message"]
    assert not context.client.calls and not draft_adapter.sent
    assert draft_request(context)[1]["items"] == []


def test_unknown_group_friend_write_only_reads_original_and_isolates_accounts(local_agent_http, draft_adapter):
    """传输结果不明时，账号切换隐藏草稿，切回后可用原编号查证。"""
    context = local_agent_http
    simulate_agent_draft(context)
    draft_id = draft_request(context, PREPARE)[1]["draft"]["draft_id"]
    approve = {"action": "approve", "draft_id": draft_id, "confirmed": True}
    draft_adapter.uncertain = True
    status, receipt = draft_request(context, approve)
    assert status == 502 and receipt["draft"]["state"] == "unknown" and receipt["error"] == "friend_operation_unknown"
    assert draft_request(context, approve)[1]["draft"]["state"] == "unknown"
    original_scope = draft_adapter.scope
    draft_adapter.scope = "account-friends-b"
    assert draft_request(context)[1]["items"] == []
    assert draft_request(context, approve)[0] == 404
    assert draft_request(context, {"action": "status", "draft_id": draft_id})[0] == 404
    draft_adapter.scope = original_scope
    assert draft_request(context, {"action": "status", "draft_id": draft_id})[1]["draft"]["state"] == "succeeded"
    assert [call["action"] for call in draft_adapter.calls if call["action"] in ("send", "status")] == ["send", "status"]
