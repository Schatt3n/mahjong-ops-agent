"""以独立回环服务验证工作台能通过统一协议切换好友操作适配器。"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from tests.test_agent_app import local_agent_http


@pytest.fixture
def friend_bridge(monkeypatch):
    state = SimpleNamespace(scope="fixture-account-v1", send=True, calls=[], receipts={}, lost_response=False,
                            legacy=False, foreign_receipt=False, unknown_receipt=False, status_unavailable=False,
                            group_members=None)
    request_item = {"request_ref": "request-one", "display_name": "测试申请人", "message": "你好",
                    "actionable": True, "version": "current", "upstream_token": "private-fixture"}

    class StubFriendBridge(BaseHTTPRequestHandler):
        def reply(self, status, payload):
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state.calls.append(body)
            assert self.path == "/friend-requests"
            if self.headers.get("X-Mahjong-Agent-Token") != "local-channel-test-token":
                return self.reply(401, {"error": "unauthorized"})
            if state.legacy:
                return self.reply(404, {})
            action = body["action"]
            result = {"ok": True, "scope": state.scope, "upstream_account": "private-fixture"}
            if action == "capabilities":
                capabilities = {"send": state.send, "accept": True}
                if state.group_members is not None:
                    capabilities["group_members"] = state.group_members
                return self.reply(200, {**result, "capabilities": capabilities, "send_enabled": state.send})
            if body["scope"] != state.scope:
                return self.reply(409, {"error": "friend_scope_mismatch", "message": "private-fixture"})
            if action == "search":
                return self.reply(200, {**result, "item": {
                    "display_name": body["query"], "recipient_ref": "search-one", "upstream_token": "private-fixture",
                }})
            if action == "list_group_members":
                return self.reply(200, {**result, "items": [{
                    "display_name": "测试群友", "display_id": "成员 ABC", "member_ref": "opaque-member",
                    "upstream_id": "private-member-id",
                }], "next_cursor": "opaque-cursor" if "cursor" not in body else None})
            if action == "resolve_group_member":
                return self.reply(200, {**result, "item": {
                    "display_name": "测试群友", "recipient_ref": "opaque-recipient", "upstream_id": "private-member-id",
                    "expires_at": "2099-01-01T00:00:00+00:00",
                }})
            if action == "list":
                return self.reply(200, {**result, "items": [request_item], "next_cursor": None})
            if action == "get":
                return self.reply(200, {**result, "item": request_item})
            if action == "status":
                if state.status_unavailable:
                    return self.reply(503, {"message": "private-fixture"})
                received = state.receipts.get(body["request_id"])
                operation = {"state": "succeeded", "friend_confirmed": received == "accept"} if received else {
                    "state": "unknown",
                }
                return self.reply(200, {**result, "operation": operation})
            if action == "accept" and body["version"] != request_item["version"]:
                return self.reply(409, {"error": "friend_request_changed", "message": "private-fixture"})
            if action == "send" and not state.send:
                return self.reply(409, {"error": "friend_unsupported"})
            state.receipts.setdefault(body["request_id"], action)
            if state.lost_response:
                return self.reply(504, {"message": "private-fixture"})
            if state.unknown_receipt:
                return self.reply(200, {**result, "operation": {"state": "unknown"}})
            if state.foreign_receipt:
                result["scope"] = "wrong-account"
            self.reply(202, {**result, "operation": {"state": "pending", "upstream_token": "private-fixture"}})

    with ThreadingHTTPServer(("127.0.0.1", 0), StubFriendBridge) as server:
        monkeypatch.setenv("MAHJONG_WECHATY_OUTBOUND_BASE_URL", f"http://127.0.0.1:{server.server_port}")
        monkeypatch.delenv("MAHJONG_WECHATY_OUTBOUND_TOKEN", raising=False)
        monkeypatch.delenv("MAHJONG_WECHATY_CONTROL_TRANSPORT", raising=False)
        monkeypatch.setenv("MAHJONG_WECHATY_CONTROL_TOKEN_PATH", "/dev/null")
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield state
        finally:
            server.shutdown()
            thread.join(timeout=2)


def owner_request(context, body, *, origin=None, authenticated=True):
    headers = dict(context.headers) if authenticated else {"Content-Type": "application/json"}
    headers["Origin"] = context.base if origin is None else origin
    request = Request(f"{context.base}/api/wechat/friend-requests", headers=headers, data=json.dumps(body).encode())
    try:
        response = urlopen(request, timeout=5)
    except HTTPError as error:
        response = error
    with response:
        return response.code, json.load(response), response.headers.get("Cache-Control")


def test_friend_request_protocol_uses_same_owner_api_after_adapter_switch(local_agent_http, friend_bridge):
    context = local_agent_http
    status, handshake, cache = owner_request(context, {"action": "capabilities"})
    assert status == 200 and "no-store" in cache
    assert handshake == {"ok": True, "scope": friend_bridge.scope, "capabilities": {"send": True, "accept": True},
                         "send_enabled": True}
    scope = handshake["scope"]
    _, search, _ = owner_request(context, {"action": "search", "scope": scope, "query": "fixture-wechat-id"})
    assert search["item"] == {"display_name": "fixture-wechat-id", "recipient_ref": "search-one"}

    send = {"action": "send", "scope": scope, "recipient_ref": "search-one", "request_id": "jest-send-000",
            "confirmed": True}
    for _ in range(2):
        status, reply, _ = owner_request(context, send)
        assert status == 200 and reply["operation"] == {"state": "pending"}
    _, result, _ = owner_request(context, {"action": "status", "scope": scope, "request_id": send["request_id"]})
    assert result["operation"]["state"] == "succeeded" and result["trace_id"] == reply["trace_id"]
    assert friend_bridge.receipts == {send["request_id"]: "send"}

    friend_bridge.scope, friend_bridge.send = "other-connector-account", False
    status, old_scope, _ = owner_request(context, send)
    assert status == 409 and old_scope["error"] == "friend_scope_mismatch"
    assert "private-fixture" not in json.dumps(old_scope)
    _, other, _ = owner_request(context, {"action": "capabilities"})
    assert other["capabilities"] == {"send": False, "accept": True}
    scope = other["scope"]
    _, inbox, _ = owner_request(context, {"action": "list", "scope": scope})
    assert inbox["items"] == [{"request_ref": "request-one", "display_name": "测试申请人", "message": "你好", "actionable": True}]
    _, detail, _ = owner_request(context, {"action": "get", "scope": scope, "request_ref": "request-one"})
    assert detail["item"]["version"] == "current"
    accept = {"action": "accept", "scope": scope, "request_ref": "request-one", "version": "old",
              "request_id": "jest-accept-000", "confirmed": True}
    status, stale, _ = owner_request(context, accept)
    assert status == 409 and stale["error"] == "friend_request_changed"
    status, accepted, _ = owner_request(context, {**accept, "version": "current"})
    assert status == 200 and accepted["operation"] == {"state": "pending"}
    _, result, _ = owner_request(context, {"action": "status", "scope": scope, "request_id": accept["request_id"]})
    assert result["operation"] == {"state": "succeeded", "friend_confirmed": True}
    assert context.runtime.store.list_channel_observations() == []


def test_friend_requests_require_local_same_origin_authentication_and_exact_confirmation(local_agent_http, friend_bridge):
    context = local_agent_http
    capabilities = {"action": "capabilities"}
    assert owner_request(context, capabilities, authenticated=False)[0] == 401
    assert owner_request(context, capabilities, origin="http://unrelated.invalid")[0] == 403
    send = {"action": "send", "scope": friend_bridge.scope, "recipient_ref": "search-one",
            "request_id": "test-send-001"}
    assert owner_request(context, send)[1]["error"] == "friend_confirmation_required"
    assert owner_request(context, {**send, "confirmed": 1})[0] == 400
    assert owner_request(context, {**send, "confirmed": True, "account_id": "foreign"})[0] == 400
    assert owner_request(context, {"action": "search", "scope": friend_bridge.scope, "query": "x y"})[0] == 400
    assert friend_bridge.calls == []


def test_friend_roster_protocol_projects_opaque_member_refs_and_pages(local_agent_http, friend_bridge):
    """工作台可翻页选人，适配器身份和成员内部标识不会出现在回执中。"""
    context = local_agent_http
    friend_bridge.group_members = True
    _, capabilities, _ = owner_request(context, {"action": "capabilities"})
    assert capabilities["capabilities"]["group_members"] is True
    roster = {"action": "list_group_members", "scope": friend_bridge.scope, "room_id": "listed@chatroom"}
    status, page, cache = owner_request(context, roster)
    assert status == 200 and "no-store" in cache
    assert page == {"ok": True, "scope": friend_bridge.scope, "next_cursor": "opaque-cursor", "items": [{
        "display_name": "测试群友", "display_id": "成员 ABC", "member_ref": "opaque-member",
    }]}
    cursor_request = {**roster, "cursor": page["next_cursor"]}
    assert owner_request(context, cursor_request)[1]["next_cursor"] is None
    resolve = {**roster, "action": "resolve_group_member", "member_ref": page["items"][0]["member_ref"]}
    assert owner_request(context, resolve)[1]["item"] == {
        "display_name": "测试群友", "recipient_ref": "opaque-recipient", "expires_at": "2099-01-01T00:00:00+00:00",
    }
    assert owner_request(context, {**resolve, "scope": "other-account"})[0] == 409
    assert owner_request(context, {**resolve, "message_id": "conflicting-source"})[0] == 400
    assert owner_request(context, {**roster, "cursor": "not a reference"})[0] == 400
    assert friend_bridge.calls == [{"action": "capabilities"}, roster, cursor_request, resolve,
                                   {**resolve, "scope": "other-account"}]


@pytest.mark.parametrize("failure", ["lost_response", "foreign_receipt", "unknown_receipt"])
@pytest.mark.parametrize("action", ["send", "accept"])
def test_unknown_submission_returns_502_and_keeps_trace_for_status_only_recovery(
    local_agent_http, friend_bridge, failure, action,
):
    context = local_agent_http
    setattr(friend_bridge, failure, True)
    scope, request_id = friend_bridge.scope, "fixture-action-1"
    target = ({"request_ref": "request-one", "version": "current"} if action == "accept"
              else {"recipient_ref": "search-one"})
    status, unknown, _ = owner_request(context, {
        "action": action, "scope": scope, "request_id": request_id, "confirmed": True, **target,
    })
    assert status == 502 and unknown["ok"] is False
    assert unknown["error"] == "friend_operation_unknown" and unknown["operation"] == {"state": "unknown"}
    assert unknown["scope"] == scope and "private-fixture" not in json.dumps(unknown)
    status, readback, _ = owner_request(context, {"action": "status", "scope": scope, "request_id": request_id})
    assert status == 200 and readback["operation"] == {"state": "succeeded", "friend_confirmed": action == "accept"}
    assert readback["trace_id"] == unknown["trace_id"]
    trace = context.runtime.trace_recorder.get_trace(unknown["trace_id"])
    assert [call["action"] for call in friend_bridge.calls] == [action, "status"]
    assert all("request-one" not in json.dumps(event.to_dict()) and "search-one" not in json.dumps(event.to_dict())
               for event in trace)
    submission = next(event.content for event in trace if event.step == "manual_friend_request_result")
    assert submission["action"] == action and submission["http_status"] == 502 and submission["state"] == "unknown"


def test_successful_status_read_can_report_unknown_and_transport_failure_is_502(local_agent_http, friend_bridge):
    lookup = {"action": "status", "scope": friend_bridge.scope, "request_id": "not-confirmed-yet"}
    status, result, _ = owner_request(local_agent_http, lookup)
    assert status == 200 and result["ok"] is True and result["operation"] == {"state": "unknown"}

    friend_bridge.status_unavailable = True
    status, unavailable, _ = owner_request(local_agent_http, lookup)
    assert status == 502 and unavailable["ok"] is False and unavailable["error"] == "friend_adapter_unavailable"
    assert unavailable["trace_id"] == result["trace_id"] and "operation" not in unavailable
    assert friend_bridge.calls == [lookup, lookup] and friend_bridge.receipts == {}


def test_legacy_adapter_disables_friend_operations(local_agent_http, friend_bridge):
    friend_bridge.legacy = True
    status, result, _ = owner_request(local_agent_http, {"action": "capabilities"})
    assert status == 200
    assert result == {"ok": True, "capabilities": {"send": False, "accept": False}, "send_enabled": False}


def test_friend_greeting_must_pass_review_unchanged_before_sending(local_agent_http, friend_bridge):
    context = local_agent_http
    greeting = "你好，我是店里的小陈。"
    send = {"action": "send", "scope": friend_bridge.scope, "recipient_ref": "private-search-result",
            "request_id": "fixture-greeting-1", "confirmed": True, "message": greeting}
    status, unavailable, _ = owner_request(context, send)
    assert status == 422 and unavailable["error"] == "friend_text_review_required"
    status, blocked, _ = owner_request(context, {**send, "message": "Authorization: Bearer fake12345678901234567890"})
    assert status == 422 and blocked["error"] == "friend_text_blocked"
    assert friend_bridge.calls == []

    context.runtime.action_processor.reply_self_review_enabled = True
    for approved_text in ("你好，我是店里的小李。", greeting.replace("，", ","), greeting):
        context.client.outputs.append(json.dumps({
            "approved": True, "needs_human": False, "reasoning_summary": "招呼语审查。", "violations": [],
            "item_reviews": [{"item_id": "friend_request.greeting", "approved": True,
                              "suggested_safe_text": approved_text, "reasoning_summary": "通过。", "violations": []}],
        }))
    for _ in range(2):
        status, rejected, _ = owner_request(context, send)
        assert status == 422 and rejected["error"] == "friend_text_review_required"
    assert friend_bridge.calls == []
    status, result, _ = owner_request(context, send)
    assert status == 200 and result["operation"] == {"state": "pending"}
    assert friend_bridge.calls == [send]
    review_event = next(event for event in reversed(context.runtime.trace_recorder.get_trace(result["trace_id"]))
                        if event.step == "customer_visible_content_review_prompt")
    reviewed = review_event.content["messages"][-1]["content"]
    assert greeting in reviewed and "private-search-result" not in reviewed and friend_bridge.scope not in reviewed
