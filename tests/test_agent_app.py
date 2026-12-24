from __future__ import annotations

import importlib.util
import sys
import threading
from pathlib import Path

import pytest

from mahjong_agent_runtime import (
    AgentRuntime,
    CustomerProfile,
    InMemoryAgentStore,
    InMemoryTraceRecorder,
    SQLiteAgentStore,
    StaticAgentClient,
    ToolResult,
    ToolGateway,
    UserMessage,
)


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "agent_runtime_app.py"
MAIN_SCRIPT = ROOT / "scripts" / "run_agent_app.py"


def load_app_module():
    spec = importlib.util.spec_from_file_location("agent_runtime_app_test", SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def local_agent_http(tmp_path, monkeypatch):
    """用真实 HTTP 与 SQLite 隔离验证入口；所有模型输出由本地测试客户端提供。"""
    from http.server import ThreadingHTTPServer
    from types import SimpleNamespace

    app = load_app_module()
    store_path = tmp_path / "http_runtime.sqlite3"
    store = SQLiteAgentStore(store_path)
    trace = InMemoryTraceRecorder()
    client = StaticAgentClient([])
    runtime = AgentRuntime(
        llm_client=client,
        store=store,
        tool_gateway=ToolGateway(store=store, trace_recorder=trace),
        trace_recorder=trace,
    )
    monkeypatch.setattr(app, "_API_TOKEN", "local-channel-test-token")
    monkeypatch.setattr(app, "get_runtime", lambda: runtime)
    monkeypatch.setattr(app, "WECHATY_RAW_LOG_PATH", tmp_path / "wechaty_raw.jsonl")
    monkeypatch.setattr(app, "AGENT_WECHAT_RAW_LOG_PATH", tmp_path / "agent_wechat_raw.jsonl")
    monkeypatch.setattr(app, "TRACE_PATH", tmp_path / "trace.jsonl")
    monkeypatch.setenv("MAHJONG_AGENT_WECHAT_STATE_DIR", str(tmp_path))
    monkeypatch.delenv("MAHJONG_AGENT_WECHAT_OUTBOUND_ALLOWLIST_PATH", raising=False)
    monkeypatch.setenv("MAHJONG_API_INPUT_AGGREGATION_ENABLED", "false")
    server = ThreadingHTTPServer(("127.0.0.1", 0), app.AgentRuntimeHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield SimpleNamespace(
            app=app,
            runtime=runtime,
            client=client,
            store_path=store_path,
            server=server,
            base=f"http://127.0.0.1:{server.server_port}",
            headers={
                "Authorization": "Bearer local-channel-test-token",
                "Content-Type": "application/json",
            },
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_bridge_preflight_is_authenticated_and_checks_loaded_identity(local_agent_http, monkeypatch, tmp_path):
    """只读握手必须同时验证两份认证，不写业务状态或调用模型。"""
    import json
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen

    context = local_agent_http
    monkeypatch.setenv("MAHJONG_WECHATY_CONTROL_TOKEN", "bridge-fixture")
    monkeypatch.setenv("MAHJONG_AGENT_WECHAT_ACCOUNT", "primary")
    setup = tmp_path / "setup.json"
    setup.write_text(json.dumps({"account": "active", "revision": "revision-one"}), encoding="utf-8")
    monkeypatch.setenv("MAHJONG_AGENT_WECHAT_CONFIG_PATH", str(setup))
    route = context.base + "/api/channels/wechaty/preflight"
    for headers, code in (({}, 401), (context.headers, 403)):
        with pytest.raises(HTTPError) as rejected:
            urlopen(Request(route, headers=headers), timeout=5)
        assert rejected.value.code == code
    headers = {**context.headers, "X-Mahjong-Bridge-Token": "bridge-fixture"}
    with urlopen(Request(route, headers=headers), timeout=5) as response:
        value = json.load(response)
        assert "no-store" in response.headers["Cache-Control"]
    assert value == {"ok": True, "protocol": 1, "build": context.app.BRIDGE_RUNTIME_BUILD,
        "primary_account": "primary", "account": "active", "revision": "revision-one"}
    assert context.client.calls == [] and context.runtime.trace_recorder.events == []


def test_listener_failure_is_reported_to_console_without_customer_data(local_agent_http, monkeypatch):
    """监听状态沿用鉴权后的控制代理，故障不能因为健康接口成功而消失。"""
    import json
    from urllib.error import HTTPError, URLError
    from urllib.request import Request, urlopen

    context = local_agent_http
    route = context.base + "/api/wechat/listener-status"
    with pytest.raises(HTTPError) as rejected:
        urlopen(route, timeout=5)
    assert rejected.value.code == 401
    status = {"ok": True, "listener": {"ready": False, "last_error": "bridge_primary_account_mismatch"}}
    monkeypatch.setattr(context.app, "request_local_json", lambda path: status if path == "/listener-status" else None)
    with urlopen(Request(route, headers=context.headers), timeout=5) as response:
        assert json.load(response) == status
    def unavailable(_path):
        raise URLError("private diagnostic must not leak")
    monkeypatch.setattr(context.app, "request_local_json", unavailable)
    with pytest.raises(HTTPError) as failed:
        urlopen(Request(route, headers=context.headers), timeout=5)
    assert failed.value.code == 502
    payload = json.load(failed.value)
    assert payload["listener"]["last_error"] == "bridge_unavailable"
    assert "private" not in str(payload)


def test_agent_work_model_io_requires_authentication(local_agent_http):
    """模型正文沿用控制台鉴权，只返回当前记录并禁止缓存响应。"""
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen

    context = local_agent_http
    context.runtime.trace_recorder.record("io-http", "console_message_received", {
        "source_message_id": "console-io", "sender_name": "调试", "text": "测试输入"})
    context.runtime.trace_recorder.record("io-http", "llm_prompt", {
        "messages": [{"role": "system", "content": "只允许控制台读取的提示词"}]})
    url = context.base + "/api/agent-work?model_io=1"
    with pytest.raises(HTTPError) as error:
        urlopen(url, timeout=5)
    assert error.value.code == 401
    with urlopen(Request(url, headers=context.headers), timeout=5) as response:
        assert "no-store" in response.headers["Cache-Control"]
        payload = context.app.json.load(response)
    assert "只允许控制台读取的提示词" in str(payload["detail"])
    assert "只允许控制台读取的提示词" not in str(payload["records"])


@pytest.mark.parametrize("transport", ["bridge", "adapter"])
def test_merged_channel_control_auth_stays_local(local_agent_http, monkeypatch, tmp_path, transport) -> None:
    """两种控制面凭证分别可用，系统代理和重定向不能转发密钥。"""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.error import HTTPError

    app = local_agent_http.app
    captured = []

    class ControlHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            captured.append((self.path, dict(self.headers)))
            self.send_response(302 if self.path == "/redirect" else 200)
            self.send_header("Content-Type", "application/json")
            if self.path == "/redirect":
                self.send_header("Location", "/must-not-follow")
            self.end_headers()
            self.wfile.write(b'{"ok":true}')

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), ControlHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    monkeypatch.setenv("MAHJONG_WECHATY_OUTBOUND_BASE_URL", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("MAHJONG_WECHATY_CONTROL_TOKEN_PATH", str(tmp_path / "missing-token"))
    monkeypatch.setenv("MAHJONG_WECHATY_CONTROL_TOKEN", "bridge-fixture" if transport == "bridge" else "")
    monkeypatch.setenv("MAHJONG_WECHATY_OUTBOUND_TOKEN", "adapter-fixture" if transport == "adapter" else "")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("NO_PROXY", "")
    thread.start()
    try:
        assert app.request_local_json("/control") == {"ok": True}
        with pytest.raises(HTTPError) as error:
            app.request_local_json("/redirect")
        assert error.value.code == 302
        assert [path for path, _ in captured] == ["/control", "/redirect"]
        expected_header = "X-Mahjong-Bridge-Token" if transport == "bridge" else "X-Mahjong-Agent-Token"
        for _, headers in captured:
            normalized = {key.lower(): value for key, value in headers.items()}
            assert normalized[expected_header.lower()] == f"{transport}-fixture"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_native_adapter_channel_is_separate_from_legacy_setup(local_agent_http, monkeypatch, tmp_path) -> None:
    """独立适配器不套用旧桥接账号版本，仍按自身通道策略过滤自消息。"""
    from urllib.request import Request, urlopen

    context = local_agent_http
    setup_path = tmp_path / "legacy_setup.json"
    setup_path.write_text(context.app.json.dumps({
        "account": "legacy-account", "revision": "legacy-version", "contacts": [], "rooms": {},
    }), encoding="utf-8")
    monkeypatch.setenv("MAHJONG_AGENT_WECHAT_CONFIG_PATH", str(setup_path))
    monkeypatch.setenv("MAHJONG_AGENT_WECHAT_ROUTE_SCOPE", "incoming_only")
    monkeypatch.setenv("MAHJONG_WECHATY_AUTO_ROUTE_TO_AGENT", "true")
    payload = {
        "platform_name": "agent-wechat", "sender_id": "adapter-contact",
        "message_id": "adapter-merge-test", "text": "自消息", "message_type": 7, "self_message": True,
    }
    request = Request(f"{context.base}/api/channels/agent-wechat/raw", headers=context.headers,
                      data=context.app.json.dumps(payload).encode("utf-8"))
    with urlopen(request, timeout=5) as response:
        assert response.status == 200
        result = context.app.json.load(response)
    assert result["route_result"]["audit"]["reason"] == "self_message_in_incoming_only_scope"
    assert result["route_result"]["audit"]["channel"] == "agent-wechat"
    assert context.client.calls == []


def test_wechat_control_and_receipts_require_separate_secret(local_agent_http, monkeypatch) -> None:
    from http.cookiejar import CookieJar
    from urllib.error import HTTPError
    from urllib.request import HTTPCookieProcessor, Request, build_opener

    context = local_agent_http
    bridge_calls = []
    monkeypatch.setenv("MAHJONG_WECHATY_CONTROL_TOKEN", "separate-wechat-fixture")

    def bridge_fixture(path, *, payload=None):
        bridge_calls.append((path, payload))
        return {"ok": True}

    monkeypatch.setattr(context.app, "request_local_json", bridge_fixture)
    browser = build_opener(HTTPCookieProcessor(CookieJar()))
    with browser.open(context.base, timeout=5) as response:
        assert response.status == 200
    for route, body in (
        ("/api/channels/wechaty/control/send-channel", b'{"enabled":false}'),
        ("/api/channels/wechaty/delivery-observation", b'{"trace_id":"trace_fixture","delivery_id":"send_1","kind":"reply","outcome":"confirmed","message_id":"fixture-receipt"}'),
    ):
        with pytest.raises(HTTPError) as rejected:
            browser.open(Request(context.base + route, data=body,
                                 headers={"Content-Type": "application/json"}), timeout=5)
        assert rejected.value.code == 403
        assert not context.runtime.trace_recorder.events
        headers = {"Content-Type": "application/json", "X-Mahjong-Bridge-Token": "separate-wechat-fixture"}
        with browser.open(Request(context.base + route, data=body, headers=headers), timeout=5) as response:
            assert response.status == 200
    assert bridge_calls == [("/send-channel", {"enabled": False})]
    assert context.runtime.trace_recorder.events[0].content["message_id"] == "fixture-receipt"


def _open_fixture_handoff(runtime, message):
    """通过正常运行租约创建可被店家接手的持久任务。"""
    receipt = runtime.receive_user_message(message, trace_id="trace_help")
    run = runtime.run_state_manager.start(
        message, trace_id="trace_help", run_id="run_fixture_handoff", run_version=receipt["conversation_version"],
    )
    run.handoff_reason = "private provider error e.g. raw token"
    assert runtime.store.save_agent_run(run, expected_lease_owner=run.lease_owner)
    return run


def test_owner_handoff_list_redacts_diagnostics_and_claims_active_version(local_agent_http):
    """实际 HTTP 操作只向本机店家开放，并使正在运行的旧任务失效。"""
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen

    context = local_agent_http
    message = UserMessage(conversation_id="handoff-private", sender_id="player", sender_name="原顾客",
                          text="帮我留个位", message_id="handoff-input")
    run = _open_fixture_handoff(context.runtime, message)
    endpoint = context.base + "/api/agent-handoffs"
    with pytest.raises(HTTPError) as unauthorized:
        urlopen(endpoint, timeout=5)
    assert unauthorized.value.code == 401
    with urlopen(Request(endpoint, headers=context.headers), timeout=5) as response:
        payload = context.app.json.load(response)
        assert response.headers["Cache-Control"] == "no-store"
    item, = payload["items"]
    assert item["customer"] == "原顾客" and item["request"] == "帮我留个位" and item["retrying"]
    assert item["trace_id"] == "trace_help" and "raw token" not in str(item)
    assert "handoff-private" not in item.values()

    body = context.app.json.dumps({"run_id": run.run_id, "run_version": run.run_version}).encode()
    claim = endpoint + "/claim"
    with pytest.raises(HTTPError) as crossed:
        urlopen(Request(claim, data=body, headers={**context.headers, "Origin": "http://another.site"}), timeout=5)
    assert crossed.value.code == 403
    headers = {**context.headers, "Origin": context.base}
    with urlopen(Request(claim, data=body, headers=headers), timeout=5) as response:
        assert context.app.json.load(response) == {"ok": True}
    with urlopen(Request(endpoint, headers=context.headers), timeout=5) as response:
        assert context.app.json.load(response)["items"] == []
    assert context.runtime.action_processor.run_is_stale(message, run.run_version)
    with pytest.raises(HTTPError) as stale:
        urlopen(Request(claim, data=body, headers=headers), timeout=5)
    assert stale.value.code == 409


def test_owner_handoff_api_handles_input_gate_failure_without_agent_run(local_agent_http):
    """入口超时批次用同一运营接口接手，私有诊断不回传，旧自动派发失效。"""
    from datetime import timedelta
    from urllib.request import Request, urlopen

    context = local_agent_http
    runtime = context.runtime
    stamp = context.app.now()
    message = UserMessage(conversation_id="gate-private", sender_id="player", sender_name="原顾客",
                          text="帮我留个位", message_id="gate-input", sent_at=stamp)
    batch, _, _ = runtime.store.upsert_pending_input_fragment(
        message, trace_id="ingress-timeout", quiet_deadline=stamp + timedelta(minutes=1),
    )
    assert runtime.store.queue_pending_input_batch(
        batch_id=batch.batch_id, expected_version=batch.version, due_at=batch.quiet_deadline,
        decision={"errors": ["provider private error"], "gate_recovery": {
            "attempt": 1, "conversation_version": runtime.store.conversation_version(message.conversation_id),
            "origin_trace_id": "ingress-timeout", "route": "complete_message",
            "open": True, "wait_delivered": True,
        }},
    )
    endpoint = context.base + "/api/agent-handoffs"
    with urlopen(Request(endpoint, headers=context.headers), timeout=5) as response:
        item, = context.app.json.load(response)["items"]
        assert response.headers["Cache-Control"] == "no-store"
    assert item["customer"] == "原顾客" and item["request"] == "帮我留个位"
    assert item["trace_id"] == "ingress-timeout" and item["run_version"] == batch.version
    assert item["retrying"] and item["wait_delivered"] and "provider private error" not in str(item)

    body = context.app.json.dumps({"run_id": item["run_id"], "run_version": item["run_version"]}).encode()
    headers = {**context.headers, "Origin": context.base}
    with urlopen(Request(endpoint + "/claim", data=body, headers=headers), timeout=5) as response:
        assert context.app.json.load(response) == {"ok": True}
    with urlopen(Request(endpoint, headers=context.headers), timeout=5) as response:
        assert context.app.json.load(response)["items"] == []
    assert runtime.store.agent_run(item["run_id"]) is None
    assert runtime.store.claim_pending_input_batch(
        batch_id=batch.batch_id, expected_version=batch.version, trace_id="stale-retry",
    ) == (None, None)


@pytest.mark.parametrize(("variant", "expected_send", "expected_receipt"), [
    ("success", True, True),
    ("closed", False, False),
    ("stale", False, False),
    ("spoof_api", False, False),
    ("no_proof", False, False),
    ("mismatched_receipt", True, False),
])
def test_runtime_wait_only_sends_for_current_verified_private_target(
    local_agent_http, monkeypatch, variant, expected_send, expected_receipt,
):
    """至少要有原始私聊、具备新能力的 Puppet 和精确平台回执才记为已送达。"""
    from mahjong_agent_runtime.hooks import HookEvent

    context = local_agent_http
    monkeypatch.setenv("MAHJONG_WECHATY_ROUTE_SCOPE", "incoming_only")
    payload = {"sender_id": "player", "text": "还剩一个位吗", "message_id": "source-msg",
               "message_type": 7, "platform_name": "wechaty"}
    message, _ = context.app.build_wechaty_user_message(payload)
    assert message is not None
    if variant == "spoof_api":
        message, _ = context.app.build_api_user_message(message.to_dict())
        assert message.metadata.get("_trusted_puppet_wait_reply") is not True
    run = _open_fixture_handoff(context.runtime, message)
    if variant == "stale":
        context.runtime.receive_user_message(UserMessage(
            conversation_id=message.conversation_id, sender_id=message.sender_id, sender_name=message.sender_name,
            text="算了", message_id="later-input",
        ), trace_id="trace_later_input")
    sends = []

    def bridge(path, *, payload=None, timeout_seconds):
        if path == "/health":
            return {"send_channel_enabled": True, "auto_send_reply": variant != "closed",
                    "puppet_runtime_wait_proof": variant != "no_proof"}
        assert path == "/send"
        sends.append(payload)
        return {"ok": True, "contact_id": "other" if variant == "mismatched_receipt" else "player", "message_id": "receipt"}

    monkeypatch.setattr(context.app, "request_local_json", bridge)
    event = HookEvent("agent_runtime_attention", "trace_help", {
        "run_id": run.run_id, "run_version": run.run_version, "retrying": True,
    })
    context.app.deliver_runtime_wait(context.runtime, event)
    assert bool(sends) is expected_send
    assert context.runtime.store.agent_run(run.run_id).handoff_wait_delivered is expected_receipt
    if expected_send:
        outbound, = sends
        assert outbound == {
            "to": "player", "target_type": "contact", "exact_target": True, "text": "稍等一下",
            "source": "agent_runtime_wait", "source_trace_id": "trace_help:runtime-wait", "source_message_id": "source-msg",
        }
    if expected_receipt:
        context.app.deliver_runtime_wait(context.runtime, event)
        assert len(sends) == 1


def test_wechat_setup_routes_by_account_and_exact_mode(local_agent_http, monkeypatch, tmp_path):
    import json
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen

    context = local_agent_http
    config_path = tmp_path / "wechat-setup.json"
    monkeypatch.setenv("MAHJONG_AGENT_WECHAT_CONFIG_PATH", str(config_path))
    monkeypatch.setenv("MAHJONG_WECHATY_CONTROL_TOKEN", "bridge-only-token")
    monkeypatch.setenv("MAHJONG_WECHATY_MANAGED_ROOM_IDS", "observe@chatroom,shared@chatroom")
    monkeypatch.setenv("MAHJONG_WECHATY_MANAGED_ROOM_OUTBOUND_ENABLED", "true")
    monkeypatch.setenv("MAHJONG_AGENT_WECHAT_ACCOUNT", "old")
    setup = {"account": "new", "revision": "saved", "contacts": ["allowed"],
             "rooms": {"observe@chatroom": "observe", "managed@chatroom": "managed", "shared@chatroom": "managed"}}

    def bridge(path, *, payload, timeout_seconds):
        assert path == "/setup"
        config_path.write_text(json.dumps(setup), encoding="utf-8")
        return {"ok": True, "revision": setup["revision"]}

    context.app.synchronize_managed_room_policies(context.runtime.store)
    monkeypatch.setattr(context.app, "request_local_json", bridge)
    endpoint = context.base + "/api/wechat-setup"
    with pytest.raises(HTTPError) as rejected:
        urlopen(Request(endpoint, data=b"{}", headers={**context.headers, "Origin": "http://other.example"}))
    assert rejected.value.code == 403
    assert not config_path.exists()
    with urlopen(Request(endpoint, data=b"{}", headers={**context.headers, "Origin": context.base})) as response:
        assert response.headers["Cache-Control"] == "no-store"
    group = "managed@chatroom"
    scoped_group = context.app.bridge_room_key("new", group)
    assert context.runtime.store.get_group_room_policy(scoped_group).managed
    assert not context.runtime.store.get_group_room_policy(scoped_group).outbound_enabled
    assert context.runtime.store.get_group_room_policy("observe@chatroom").outbound_enabled
    assert context.runtime.store.get_group_room_policy(group) is None
    assert context.runtime.store.get_group_room_policy("shared@chatroom").outbound_enabled
    shared_scope = context.app.bridge_room_key("new", "shared@chatroom")
    assert context.runtime.store.get_group_room_policy(shared_scope).managed
    assert not context.runtime.store.get_group_room_policy(shared_scope).outbound_enabled

    event = {"platform_name": "agent-wechat", "agent_wechat_account": "new", "agent_wechat_revision": "saved",
             "sender_id": "allowed", "message_id": "fresh", "text": "新消息", "message_type": 7,
             "is_room": True, "room": {"id": "observe@chatroom", "topic": "同名群"}}
    _, observation = context.app.build_wechaty_user_message(event)
    assert observation["observe_only_room"] and not observation["managed_room"]
    _, managed = context.app.build_wechaty_user_message({**event, "room": {"id": "managed@chatroom"}})
    assert managed["managed_room"] and not managed["observe_only_room"]
    assert context.app.wechaty_managed_room_hits(event) == ["observe@chatroom"]
    assert context.app.wechaty_managed_room_hits({**event, "room": {"id": group}}) == []
    assert context.app.build_wechaty_user_message({**event, "agent_wechat_account": "old"})[0] is None
    assert context.app.build_wechaty_user_message({**event, "room": {"id": "different@chatroom", "topic": "同名群"}})[0] is None
    with pytest.raises(HTTPError) as denied:
        urlopen(Request(context.base + "/api/channels/wechaty/raw", data=json.dumps(event).encode(), headers=context.headers))
    assert denied.value.code == 403
    assert not context.app.WECHATY_RAW_LOG_PATH.exists()

    messenger = context.app.WechatyGroupMessenger(context.runtime)
    reply = {"message_type": "agent_reply", "source_message_id": "fresh",
             "agent_wechat_account": "new", "agent_wechat_revision": "saved"}
    calls = []

    def send_fixture(path, *, payload=None, timeout_seconds):
        calls.append((path, payload))
        return {"transport": "agent-wechat", "send_channel_enabled": True, "auto_send_reply": True} if path == "/health" else {
            "ok": True, "message_id": "wechat-reply",
        }

    monkeypatch.setattr(context.app, "request_local_json", send_fixture)
    setup["selections"] = [{"id": group, "mode": "managed", "auto_reply": False}]
    config_path.write_text(json.dumps(setup), encoding="utf-8")
    assert messenger.send_group_message(scoped_group, "暂无牌局。", metadata=reply).startswith("suppressed:")
    setup["selections"][0]["auto_reply"] = True
    setup["auto_reply_cursors"] = {group: "10"}
    config_path.write_text(json.dumps(setup), encoding="utf-8")
    assert messenger.send_group_message(scoped_group, "暂无牌局。", metadata={**reply, "agent_wechat_revision": "stale"}).startswith("suppressed:")
    assert messenger.send_group_message(scoped_group, "暂无牌局。", metadata={**reply, "agent_wechat_account": "old"}).startswith("suppressed:")
    assert messenger.send_group_message(scoped_group, "暂无牌局。", metadata=reply).startswith("suppressed:")
    old_reply = {**reply, "agent_wechat_event_cursor": "10"}
    assert messenger.send_group_message(scoped_group, "暂无牌局。", metadata=old_reply).startswith("suppressed:")
    assert calls == []
    assert messenger.send_group_message(scoped_group, "暂无牌局。",
                                        metadata={**reply, "agent_wechat_event_cursor": "11"}) == "wechat-reply"
    assert [path for path, _ in calls] == ["/health", "/send"]
    assert calls[-1][1]["agent_wechat_revision"] == "saved"
    assert calls[-1][1]["agent_wechat_account"] == "new"
    assert calls[-1][1]["to"] == group


def test_bridge_rejects_mismatched_primary_before_recording_quoted_message(local_agent_http, monkeypatch):
    """分进程配置一致时保留旧主账号会话键；错误配置不会落库或推进游标。"""
    import json
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen

    context = local_agent_http
    app = context.app
    monkeypatch.setenv("MAHJONG_WECHATY_CONTROL_TOKEN", "fixture-bridge-token")
    monkeypatch.setenv("MAHJONG_WECHATY_ROUTE_SCOPE", "incoming_only")
    monkeypatch.setenv("MAHJONG_WECHATY_AUTO_ROUTE_TO_AGENT", "true")
    observed = []

    def route(payload, *, trace_id):
        message, _ = app.build_wechaty_user_message(payload)
        observed.append(message)
        return {}

    monkeypatch.setattr(app, "channel_route_handler", lambda channel: route)
    payload = {"platform_name": "agent-wechat", "agent_wechat_primary_account": "primary",
               "agent_wechat_account": "primary", "agent_wechat_revision": "initial",
               "sender_id": "peer", "conversation_id": "wechaty:contact:peer",
               "message_type": 7, "message_id": "source", "text": "引用测试",
               "quoted_message": {"message_id": "quoted", "conversation_id": "wechaty:contact:peer"}}
    request = Request(context.base + "/api/channels/wechaty/raw", data=json.dumps(payload).encode(),
                      headers={**context.headers, "X-Mahjong-Bridge-Token": "fixture-bridge-token"})
    for configured in ("", "different"):
        monkeypatch.setenv("MAHJONG_AGENT_WECHAT_ACCOUNT", configured)
        with pytest.raises(HTTPError) as rejected:
            urlopen(request, timeout=3)
        with rejected.value as response:
            assert response.code == 409
            assert json.load(response)["error"] == "bridge_primary_account_mismatch"
    assert not observed and not context.app.WECHATY_RAW_LOG_PATH.exists()
    monkeypatch.setenv("MAHJONG_AGENT_WECHAT_ACCOUNT", "primary")
    with urlopen(request, timeout=3) as response:
        assert json.load(response)["ok"]
    message, = observed
    assert message.conversation_id == message.quoted_message.conversation_id == "wechaty:contact:peer"


def test_bridge_group_identity_and_manual_receipt_share_account_context(local_agent_http, monkeypatch, tmp_path):
    """同一联系人在两个账号中的群转私聊权限和已发送正文互相隔离。"""
    import json

    context = local_agent_http
    app, store = context.app, context.runtime.store
    setup_file = tmp_path / "wechat_setup.json"
    monkeypatch.setenv("MAHJONG_AGENT_WECHAT_ACCOUNT", "primary")
    monkeypatch.setenv("MAHJONG_AGENT_WECHAT_CONFIG_PATH", str(setup_file))
    setup = {"account": "secondary", "revision": "r2", "contacts": ["peer"],
             "rooms": {"group@chatroom": "managed"}, "selections": []}
    setup_file.write_text(json.dumps(setup), encoding="utf-8")
    binding = {"agent_wechat_account": "secondary", "agent_wechat_revision": "r2"}
    common = {"platform_name": "agent-wechat", "sender_id": "peer", "text": "测试消息",
              "message_type": 7, "message_id": "source", "talker": {"friend": True}, **binding}
    group = {**common, "is_room": True, "room": {"id": "group@chatroom"}}
    group_message, _ = app.build_wechaty_user_message(group)
    managed = app.build_managed_group_message(context.runtime, group, group_message)
    identity = store.get_channel_identity(managed.channel, "peer")
    assert identity.can_private_message
    assert store.get_channel_identity("wechaty", "peer") is None
    direct, _ = app.build_wechaty_user_message({**common, "conversation_id": "wechaty:contact:secondary:peer"})
    assert identity.private_conversation_id == direct.conversation_id
    assert identity.customer_id == direct.sender_id

    def bridge(path, *, payload, timeout_seconds):
        assert path == "/send"
        assert {key: payload[key] for key in binding} == binding
        assert payload["agent_wechat_primary_account"] == "primary"
        return {"ok": True, "contact_id": "peer", "message_id": "receipt", **binding}, 200

    monkeypatch.setattr(app, "wechat_console_bridge", bridge)
    result, status = app.send_wechat_console_message(context.runtime, {
        "recipient_id": "peer", "kind": "direct", "text": "手动发送", "request_id": "request001", **binding,
    })
    assert status == 200 and result["context_recorded"]
    assert store.find_conversation_turn(direct.conversation_id, message_id="receipt") is not None
    assert store.recent_turns("wechaty:contact:peer") == []
    monkeypatch.setattr(app, "wechat_console_bridge", lambda *args, **kwargs: ({
        "ok": True, "contact_id": "peer", "message_id": "unmatched",
        "agent_wechat_account": "primary", "agent_wechat_revision": "r2",
    }, 200))
    result, status = app.send_wechat_console_message(context.runtime, {
        "recipient_id": "peer", "kind": "direct", "text": "测试错绑回执", "request_id": "request002", **binding,
    })
    assert status == 502 and result["delivery_uncertain"] and not result["context_recorded"]
    assert store.find_conversation_turn(direct.conversation_id, message_id="unmatched") is None


@pytest.mark.parametrize("delivery", ["delayed", "recovered"])
@pytest.mark.parametrize("has_binding", [True, False])
def test_native_private_delivery_preserves_original_account_binding(local_agent_http, monkeypatch, delivery, has_binding):
    """持久输入恢复后只能携带原账号；缺失来源不能借用当前配置。"""
    from mahjong_agent_runtime.agent_state import AgentRunState, restore_user_message
    from mahjong_agent_runtime.models import AgentRuntimeResult, now

    context = local_agent_http
    monkeypatch.setenv("MAHJONG_WECHATY_ROUTE_SCOPE", "incoming_only")
    payload = {"platform_name": "agent-wechat", "sender_id": "allowed", "text": "帮我查一下牌局",
               "message_id": "bound-source", "message_type": 7}
    original = {"agent_wechat_account": "old-account", "agent_wechat_revision": "old-revision"}
    if has_binding:
        payload.update(original)
    message, _ = context.app.build_wechaty_user_message(payload)
    assert message is not None
    binding = original if has_binding else {key: "" for key in original}
    assert {key: message.metadata[key] for key in original} == binding
    calls = []

    def bridge(path, *, payload=None, timeout_seconds):
        if path == "/health":
            return {"send_channel_enabled": True, "auto_send_reply": True}
        assert path == "/send"
        calls.append(payload)
        return {"ok": True, "message_id": "fixture-receipt"}

    monkeypatch.setattr(context.app, "request_local_json", bridge)
    if delivery == "delayed":
        batch, _, _ = context.runtime.store.upsert_pending_input_fragment(
            message, trace_id="trace_bound", quiet_deadline=now(),
        )
        # 再从数据库读取，确保后台任务并非靠入站函数内的临时变量保持绑定。
        batch = SQLiteAgentStore(context.store_path).pending_input_batch(message.conversation_id, message.sender_id)
        assert batch is not None
        context.app.deliver_delayed_wechaty_reply(
            context.runtime, batch, {"agent_result": {"final_reply": "明晚还有空位。"}}, trace_id="trace_bound",
        )
    else:
        state = AgentRunState(run_id="run-bound", trace_id="trace_bound", conversation_id=message.conversation_id,
                              run_version=1, message=message.to_dict())
        restored = restore_user_message(state.to_dict()["message"])
        context.app.deliver_recovered_agent_result(
            context.runtime, restored,
            AgentRuntimeResult(trace_id="trace_bound", conversation_id=message.conversation_id, final_reply="明晚还有空位。"),
            state,
        )
    assert len(calls) == 1
    assert {key: calls[0][key] for key in original} == binding
    assert calls[0]["to"] == "allowed"


@pytest.mark.parametrize("friend, expected", [(False, False), ("false", False), (True, True)])
def test_native_group_identity_requires_actual_friend_evidence(local_agent_http, monkeypatch, friend, expected):
    """未知好友关系须撤销旧白名单推断权限，同时保留客户和群内业务身份。"""
    from mahjong_agent_runtime.group_chat.models import ChannelIdentity

    context = local_agent_http
    monkeypatch.setenv("MAHJONG_WECHATY_ROUTE_SCOPE", "incoming_only")
    previous = context.runtime.store.upsert_channel_identity(ChannelIdentity(
        channel="wechaty", external_user_id="allowed", customer_id="customer-original", public_name="群成员",
        private_conversation_id="wechaty:contact:allowed", is_friend=True, can_private_message=True,
    ))
    payload = {"platform_name": "agent-wechat", "sender_id": "allowed", "message_id": "member-source",
               "text": "明晚有局吗", "message_type": 7, "is_room": True,
               "room": {"id": "managed@chatroom"}, "talker": {"friend": friend}}
    message, _ = context.app.build_wechaty_user_message(payload)
    group_message = context.app.build_managed_group_message(context.runtime, payload, message)
    current = context.runtime.store.get_channel_identity("wechaty", "allowed")
    assert current.customer_id == previous.customer_id
    assert current.is_friend is expected
    assert current.can_private_message is expected
    assert group_message.metadata["can_private_message"] is expected


@pytest.mark.parametrize("channel", ["hermes", "astrbot"])
@pytest.mark.parametrize("method", ["GET", "POST"])
def test_retired_channel_http_endpoints_return_404_without_side_effects(
    local_agent_http, monkeypatch, tmp_path, channel, method,
) -> None:
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen

    context = local_agent_http
    raw_writes = []

    def record_unexpected_raw_message(**kwargs):
        raw_writes.append(kwargs)
        raise AssertionError("退役入口不得调用原始消息持久化")

    monkeypatch.setattr(context.app, "record_channel_raw_message", record_unexpected_raw_message)
    request = Request(
        f"{context.base}/api/channels/{channel}/raw",
        method=method,
        data=b'{"message_id":"retired_message","text":"hello"}' if method == "POST" else None,
        headers=context.headers,
    )
    with pytest.raises(HTTPError) as exc:
        urlopen(request, timeout=5)
    assert exc.value.code == 404
    # 退役路径沿用 HTTP 服务器的未知路由响应，不额外保留兼容端点。
    assert "Error code: 404" in exc.value.read().decode("utf-8")
    assert raw_writes == []
    assert context.client.calls == []
    assert context.runtime.trace_recorder.events == []
    assert context.runtime.store.list_channel_observations() == []
    assert list(tmp_path.glob("*.jsonl")) == []



@pytest.fixture
def local_wechat_bridge(local_agent_http, monkeypatch):
    """在真实回环端口模拟适配器，只提供合成收件人和发送回执。"""
    import json
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from types import SimpleNamespace

    not_found = (404, {"error": "not found"})
    state = SimpleNamespace(calls=[], receipts={}, reject="", uncertain=False,
                            image_rejection=None, receipt_override=None,
                            contact_refresh=not_found, contact_policy=not_found,
                            permission_roster=not_found, group_permission=not_found,
                            active_conversations=not_found, conversation=not_found)

    class StubWechatBridge(BaseHTTPRequestHandler):
        def reply(self, status, data):
            body = json.dumps(data, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            state.calls.append((self.command, self.path, self.headers.get("X-Mahjong-Agent-Token"), None))
            if self.path == "/health":
                self.reply(200, {"ok": True, "adapter": "agent-wechat", "send_channel_enabled": False})
                return
            if self.path.partition("?")[0] == "/contact-policy":
                self.reply(*state.contact_policy)
                return
            if self.path.partition("?")[0] == "/permission-roster":
                self.reply(*state.permission_roster)
                return
            if self.path == "/console-conversations":
                self.reply(*state.active_conversations)
                return
            if self.path.partition("?")[0] == "/console-conversation":
                self.reply(*state.conversation)
                return
            self.reply(200, {"ok": True, "candidates": [
                {"id": "wxid_fixture", "kind": "direct", "displayName": "合成备注", "backend_only": "debug"},
            ]})

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state.calls.append((self.command, self.path, self.headers.get("X-Mahjong-Agent-Token"), payload))
            if self.path in ("/contacts/refresh", "/contact-policy/refresh"):
                self.reply(*state.contact_refresh)
                return
            if self.path == "/contact-policy":
                self.reply(*state.contact_policy)
                return
            if self.path == "/group-permission":
                self.reply(*state.group_permission)
                return
            if self.path == "/send-image" and state.image_rejection:
                self.reply(*state.image_rejection)
                return
            if self.path not in {"/send", "/send-image"}:
                self.reply(200, {"ok": True, "enabled": payload["enabled"]})
                return
            if state.reject:
                self.reply(409, {"ok": False, "error": state.reject})
                return
            if state.uncertain:
                self.reply(200, {"ok": False, "state": "needs_review", "thread_id": payload["to"]})
                return
            if state.receipt_override is not None:
                self.reply(200, {"ok": True, "state": "accepted", "thread_id": payload["to"], **state.receipt_override})
                return
            anchor = payload["source_trace_id"]
            indexed = anchor in state.receipts
            receipt = state.receipts.setdefault(anchor, f"server-fixture-{len(state.receipts) + 1}")
            self.reply(200, {"ok": True, "state": "accepted", "thread_id": payload["to"],
                             "server_message_id": receipt, "local_message_id": "local-fixture" if indexed else ""})

    server = ThreadingHTTPServer(("127.0.0.1", 0), StubWechatBridge)
    monkeypatch.setenv("MAHJONG_WECHATY_OUTBOUND_BASE_URL", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("MAHJONG_WECHATY_OUTBOUND_TOKEN", "fixture-bridge-control-token")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_owner_console_lists_recent_or_scheduled_whitelisted_wechat_conversations(
    local_agent_http, local_wechat_bridge, monkeypatch,
):
    """两小时或未完成定时任务取并集，任务不能使未授权、错误账户或已完成会话入列。"""
    from datetime import timedelta
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen

    from mahjong_agent_runtime.models import ScheduledAgentTask, now

    context = local_agent_http
    store = context.runtime.store
    at = now()
    old = (at - timedelta(hours=2, minutes=1)).isoformat()
    recent = (at - timedelta(hours=1, minutes=59)).isoformat()
    future = (at + timedelta(minutes=1)).isoformat()
    local_wechat_bridge.active_conversations = (200, {
        "ok": True, "account_id": "fixture-account", "items": [
            {"id": "wxid_recent", "kind": "direct", "displayName": "近期私聊", "last_at": recent, "token": "hidden"},
            {"id": "wxid_inactive", "kind": "direct", "displayName": "已完成任务", "last_at": old},
            {"id": "wxid_other_account", "kind": "direct", "displayName": "账户不同", "last_at": old},
            {"id": "wxid_future", "kind": "direct", "displayName": "未来时间", "last_at": future},
            {"id": "123@chatroom", "kind": "group", "displayName": "待发看板", "last_at": None},
            {"id": "456@chatroom", "kind": "direct", "displayName": "错误会话类型", "last_at": recent},
        ],
    })
    for thread_id, account in (("wxid_recent", "fixture-account"), ("wxid_inactive", "fixture-account"),
                               ("wxid_other_account", "different-account"), ("wxid_unlisted", None)):
        task = ScheduledAgentTask(
            task_id=f"task-{thread_id}", task_type="conversation_follow_up", aggregate_type="conversation_goal",
            aggregate_id=f"goal-{thread_id}", conversation_id=f"wechaty:contact:{thread_id}",
            subject_id=thread_id, subject_name="合成用户", due_at=at, idempotency_key=f"job-{thread_id}",
            payload={"account_id": account, "goal": "不应该被投影的任务详情"},
        )
        store.save_follow_up_task(task, trace_id="owner-console")
    finished = store.claim_scheduled_task("task-wxid_inactive", at=at)
    store.complete_scheduled_task(finished.task_id, trace_id="owner-console",
                                  expected_attempts=finished.attempts, expected_lease_until=finished.lease_until)
    task, _ = store.ensure_group_board_publish_task(room_id="123@chatroom", due_at=at, trace_id="owner-console")
    claimed = store.claim_scheduled_task(task.task_id, at=at)
    assert claimed is not None

    endpoint = f"{context.base}/api/wechat/conversations"
    for headers, code in (({}, 401), ({**context.headers, "Host": "outside.invalid"}, 403)):
        with pytest.raises(HTTPError) as error:
            urlopen(Request(endpoint, headers=headers), timeout=5)
        assert error.value.code == code
    assert local_wechat_bridge.calls == []
    monkeypatch.delenv("MAHJONG_WECHATY_OUTBOUND_TOKEN")
    with urlopen(Request(endpoint, headers=context.headers), timeout=5) as response:
        assert response.headers["Cache-Control"] == "no-store"
        payload = context.app.json.load(response)
    assert payload == {"ok": True, "items": [
        {"id": "wxid_recent", "kind": "direct", "displayName": "近期私聊", "last_at": recent, "pending_tasks": 1},
        {"id": "123@chatroom", "kind": "group", "displayName": "待发看板", "last_at": None, "pending_tasks": 1},
    ]}
    assert local_wechat_bridge.calls == [("GET", "/console-conversations", "local-channel-test-token", None)]
    assert context.client.calls == []


def test_owner_console_chat_history_relays_exact_target_and_minimal_text(local_agent_http, local_wechat_bridge):
    """仅同源精确会话可读取聊天页，内部送达证明和错误的消息身份不交给浏览器。"""
    from urllib.error import HTTPError
    from urllib.parse import parse_qs, urlencode, urlsplit
    from urllib.request import Request, urlopen

    context = local_agent_http
    endpoint = f"{context.base}/api/wechat/conversation"
    valid = {"thread_id": "wxid_fixture", "kind": "direct", "cursor": "native+cursor=", "limit": "3"}
    for params in ({**valid, "thread_id": "123@chatroom"}, {**valid, "cursor": "\x00"}, {**valid, "limit": "61"}):
        with pytest.raises(HTTPError) as error:
            urlopen(Request(f"{endpoint}?{urlencode(params)}", headers=context.headers), timeout=5)
        assert error.value.code == 400
    assert local_wechat_bridge.calls == []
    stamp = "2026-11-19T15:00:00+08:00"
    incoming = {"id": "local-1", "at": stamp, "direction": "inbound", "author": "contact",
                "speaker": "群成员", "text": "合成文本"}
    outgoing = {"id": "local-2", "at": stamp, "direction": "outbound", "author": "agent",
                "speaker": None, "text": "已经确认发送的回复"}
    target = {"id": "wxid_group_member", "kind": "direct", "displayName": "精确好友"}
    local_wechat_bridge.conversation = (200, {
        "ok": True, "id": valid["thread_id"], "kind": "direct", "account_id": "hidden-account",
        "items": [{**incoming, "rawPayload": {"private": "hidden"}, "direct_recipient": target},
                  {**outgoing, "server_id": "hidden-native-id"}, {**incoming, "id": "bad", "author": "agent"}],
        "nextCursor": "next+page=",
    })
    request = Request(f"{endpoint}?{urlencode(valid)}", headers=context.headers)
    with urlopen(request, timeout=5) as response:
        assert response.headers["Cache-Control"] == "no-store"
        assert context.app.json.load(response) == {"ok": True, "id": valid["thread_id"], "kind": "direct",
                                                   "items": [incoming, outgoing], "nextCursor": "next+page="}
    method, path, token, body = local_wechat_bridge.calls.pop()
    assert (method, urlsplit(path).path, token, body) == ("GET", "/console-conversation", "fixture-bridge-control-token", None)
    assert parse_qs(urlsplit(path).query) == {key: [value] for key, value in valid.items()}
    local_wechat_bridge.conversation[1]["id"] = "different-peer"
    with pytest.raises(HTTPError) as error:
        urlopen(request, timeout=5)
    assert error.value.code == 502

    group = {**valid, "thread_id": "123@chatroom", "kind": "group", "limit": "4"}
    local_wechat_bridge.conversation = (200, {
        "ok": True, "id": group["thread_id"], "kind": "group", "nextCursor": None,
        "items": [
            {**incoming, "direct_recipient": {**target, "phone": "hidden"}},
            {**outgoing, "direct_recipient": target},
            {**incoming, "id": "local-3", "direct_recipient": {**target, "id": "another@chatroom"}},
        ],
    })
    request = Request(f"{endpoint}?{urlencode(group)}", headers=context.headers)
    with urlopen(request, timeout=5) as response:
        assert context.app.json.load(response)["items"] == [
            {**incoming, "direct_recipient": target}, outgoing, {**incoming, "id": "local-3"},
        ]
    assert context.client.calls == []


def test_wechat_console_uses_configured_authenticated_bridge_for_search_and_controls(
    local_agent_http, local_wechat_bridge,
) -> None:
    """页面同源鉴权，查询参数编码后到达配置端口，令牌与内部字段留在服务端。"""
    import json
    from urllib.error import HTTPError
    from urllib.parse import parse_qs, urlencode, urlsplit
    from urllib.request import Request, urlopen

    context = local_agent_http
    query = "李&张+#"
    route = f"/api/wechat/recipients?{urlencode({'query': query})}"
    with pytest.raises(HTTPError) as unauthorized:
        urlopen(f"{context.base}{route}", timeout=5)
    assert unauthorized.value.code == 401
    assert local_wechat_bridge.calls == []
    with urlopen(Request(f"{context.base}{route}", headers=context.headers), timeout=5) as response:
        body = json.load(response)
    assert body == {"ok": True, "candidates": [
        {"id": "wxid_fixture", "kind": "direct", "displayName": "合成备注",
         "remark": None, "nickname": None, "alias": None},
    ]}
    method, path, token, _ = local_wechat_bridge.calls.pop()
    assert (method, urlsplit(path).path, parse_qs(urlsplit(path).query)) == ("GET", "/resolve", {"query": [query]})
    assert token == "fixture-bridge-control-token"
    with urlopen(Request(f"{context.base}/api/wechat/health", headers=context.headers), timeout=5) as response:
        assert json.load(response)["send_channel_enabled"] is False
    for endpoint in ("send-channel", "auto-send"):
        req = Request(f"{context.base}/api/wechat/{endpoint}", headers=context.headers,
                      data=b'{"enabled": false, "path": "/send"}')
        with urlopen(req, timeout=5) as response:
            assert json.load(response) == {"ok": True, "enabled": False}
        assert local_wechat_bridge.calls[-1] == ("POST", f"/{endpoint}", token, {"enabled": False})


def test_wechat_console_refreshes_only_the_selected_private_contact(local_agent_http, local_wechat_bridge, monkeypatch):
    """刷新接口沿用控制面鉴权，核对读回身份并仅投影浏览器需要的资料。"""
    import json
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen

    context = local_agent_http
    route = f"{context.base}/api/wechat/recipients/refresh"
    payload = {"recipient_id": "wxid_fixture", "remark": "不得代写的备注", "path": "/send"}

    def refresh(body, headers=context.headers, *, endpoint=route):
        request = Request(endpoint, headers=headers, data=json.dumps(body).encode())
        try:
            response = urlopen(request, timeout=5)
        except HTTPError as error:
            response = error
        with response:
            return response.code, json.load(response)

    assert refresh(payload, headers={})[0] == 401
    for invalid in (None, "", "昵称 带空格", "123@chatroom", "12@im.chatroom", "..", "bad/id", "bad\x00id", "a" * 257):
        assert refresh({"recipient_id": invalid})[0] == 400
    assert local_wechat_bridge.calls == []

    assert refresh(payload)[0] == 501
    local_wechat_bridge.contact_refresh = (202, {"ok": False, "pending": True, "operation_id": "private-op"})
    status, pending = refresh(payload)
    assert status == 202 and pending["pending"] and "operation_id" not in pending

    recipient = {"id": "wxid_fixture", "kind": "direct", "displayName": "新备注", "remark": "新备注",
                 "nickname": "旧昵称", "alias": "account-alias"}
    result = {"ok": True, "projection": "partial", "recipient": {**recipient, "backend_only": "hidden"}}
    local_wechat_bridge.contact_refresh = (200, result)
    assert refresh(payload) == (200, {"ok": True, "projection": "partial", "recipient": recipient})
    result["recipient"]["id"] = "wxid_other"
    assert refresh(payload)[0] == 502
    assert local_wechat_bridge.calls == [
        ("POST", "/contacts/refresh", "fixture-bridge-control-token", {"recipient_id": "wxid_fixture"}),
    ] * 4
    monkeypatch.delenv("MAHJONG_WECHATY_OUTBOUND_TOKEN")
    local_wechat_bridge.contact_refresh = (404, {"error": "未找到可刷新的微信联系人。"})
    assert refresh(payload)[0] == 404
    assert local_wechat_bridge.calls[-1] == (
        "POST", "/contacts/refresh", "local-channel-test-token", {"recipient_id": "wxid_fixture"},
    )
    policy_refresh = f"{context.base}/api/wechat/contact-policy/refresh"
    calls_before = len(local_wechat_bridge.calls)
    assert refresh(payload, headers={}, endpoint=policy_refresh)[0] == 401
    assert refresh(payload, headers={**context.headers, "Host": "external.invalid"}, endpoint=policy_refresh)[0] == 403
    assert refresh(payload, headers={**context.headers, "Content-Type": "text/plain"}, endpoint=policy_refresh)[0] == 415
    assert len(local_wechat_bridge.calls) == calls_before
    local_wechat_bridge.contact_refresh = (200, {**result, "recipient": recipient})
    assert refresh(payload, endpoint=policy_refresh) == (200, {
        "ok": True, "projection": "partial", "recipient": recipient,
    })
    assert local_wechat_bridge.calls[-1] == (
        "POST", "/contact-policy/refresh", "local-channel-test-token", {"recipient_id": "wxid_fixture"},
    )
    assert context.runtime.store.recent_turns("wechaty:contact:wxid_fixture") == []
    assert context.client.calls == []


def test_wechat_contact_policy_relays_only_exact_contact_permissions(local_agent_http, local_wechat_bridge, monkeypatch):
    """联系人授权沿用同源鉴权，搜索和写入只去适配器的固定控制入口。"""
    import json
    from urllib.error import HTTPError
    from urllib.parse import parse_qs, urlencode, urlsplit
    from urllib.request import Request, urlopen

    context = local_agent_http
    route = f"{context.base}/api/wechat/contact-policy"
    query = "李&张+#"
    allow = {"recipient_id": "wxid_fixture", "mode": "allowlist"}
    candidate = {"id": "wxid_fixture", "kind": "direct", "displayName": "合成备注", "remark": "合成备注",
                 "nickname": "示例昵称", "alias": "fixture-alias", "mode": "unassigned"}
    entry = {"id": "wxid_other_fixture", "displayName": "仅观察联系人", "mode": "observe"}

    def request(body=None, *, headers=context.headers, search_query=None):
        url = route if search_query is None else f"{route}?{urlencode({'query': search_query})}"
        request = Request(url, headers=headers, data=None if body is None else json.dumps(body).encode())
        try:
            response = urlopen(request, timeout=5)
        except HTTPError as error:
            response = error
        with response:
            return response.code, json.load(response)

    assert request(headers={}, search_query=query)[0] == 401
    assert request(allow, headers={})[0] == 401
    off_host = {**context.headers, "Host": "outside.example.invalid"}
    assert request(headers=off_host, search_query=query)[0] == 403
    assert request(allow, headers=off_host)[0] == 403
    assert request(allow, headers={**context.headers, "Content-Type": "text/plain"})[0] == 415
    assert request(search_query="字" * 129)[0] == 400
    for invalid in ({}, {**allow, "recipient_id": "123@chatroom"}, {**allow, "recipient_id": "123@im.chatroom"},
                    {**allow, "recipient_id": "a/b"}, {**allow, "recipient_id": ".."},
                    {**allow, "recipient_id": "nickname whitespace"}, {**allow, "mode": "send"}):
        assert request(invalid)[0] == 400
    assert local_wechat_bridge.calls == []

    local_wechat_bridge.contact_policy = (200, {
        "ok": True, "managed": True, "account_id": "private-account", "path": "/private/path",
        "candidates": [{**candidate, "internal_native_profile": "hidden"},
                       {**candidate, "id": "123@chatroom", "kind": "group"}],
        "entries": [{**entry, "backend_only": "hidden"}, {**entry, "id": "123@chatroom"}],
    })
    status, body = request(search_query=query)
    assert status == 200
    assert body["ok"] and body["managed"]
    assert body["candidates"] == [candidate] and body["entries"] == [entry]
    assert "account_id" not in body and "path" not in body
    method, path, token, payload = local_wechat_bridge.calls.pop()
    assert (method, urlsplit(path).path, parse_qs(urlsplit(path).query)) == ("GET", "/contact-policy", {"query": [query]})
    assert token == "fixture-bridge-control-token" and payload is None

    monkeypatch.delenv("MAHJONG_WECHATY_OUTBOUND_TOKEN")
    for mode in ("allowlist", "observe", "managed_only"):
        selected = {**candidate, "mode": mode}
        flags = {"managed": True, "auto_reply": False} if mode == "managed_only" else {}
        if flags:
            selected["automation"] = flags
        selected_entry = {"id": selected["id"], "displayName": selected["displayName"], "mode": mode}
        local_wechat_bridge.contact_policy = (200, {
            "ok": True, "managed": True, "entries": [selected_entry],
            "recipient": {**selected, "native_auth": "hidden"},
        })
        status, body = request({**allow, "mode": mode, **flags,
                                "account_id": "ignored", "path": "/send", "enabled": True})
        assert status == 200 and body["ok"] and body["managed"]
        assert body["entries"] == [selected_entry] and body["recipient"] == selected
        assert local_wechat_bridge.calls.pop() == (
            "POST", "/contact-policy", "local-channel-test-token", {**allow, "mode": mode, **flags},
        )
    assert request({**allow, "mode": "managed_only", "managed": False})[0] == 400
    assert request({**allow, "mode": "managed_only", "auto_reply": True})[0] == 400
    assert local_wechat_bridge.calls == []
    assert context.client.calls == []
    assert context.runtime.store.list_channel_observations() == []


def test_wechat_permission_page_and_group_relay_keep_inventory_local(local_agent_http, local_wechat_bridge, monkeypatch):
    """独立页和分页目录受本机鉴权约束，群保存仅传精确身份并核对回执。"""
    import json
    from urllib.error import HTTPError
    from urllib.parse import parse_qs, urlencode, urlsplit
    from urllib.request import Request, urlopen

    context = local_agent_http
    room_id = "123@chatroom"
    account_id = "fixture-account"
    group = {"id": room_id, "kind": "group", "displayName": "合成微信群", "mode": "observe", "override": "observe"}
    monkeypatch.setenv("MAHJONG_WECHATY_MANAGED_ROOM_IDS", room_id)
    monkeypatch.setattr(context.app, "agent_wechat_group_reply_policy", lambda: {
        "account_id": account_id, "room_ids": [room_id],
    })

    def request(uri, *, headers=context.headers, body=None):
        try:
            response = urlopen(Request(context.base + uri, headers=headers,
                                       data=None if body is None else json.dumps(body).encode()), timeout=5)
        except HTTPError as error:
            response = error
        with response:
            return response.code, json.load(response)

    with urlopen(context.base + "/wechat-permissions", timeout=5) as response:
        assert "微信权限管理" in response.read().decode()
        assert response.headers["Set-Cookie"].startswith("mahjong_agent_token=")
    off_host = {**context.headers, "Host": "outside.example.invalid"}
    assert request("/wechat-permissions", headers=off_host)[0] == 403
    roster = "/api/wechat/permission-roster"
    save = "/api/wechat/group-permission"
    assert request(roster, headers={})[0] == 401
    assert request(roster, headers=off_host)[0] == 403
    assert request(roster + "?view=invalid")[0] == 400
    assert request(roster + "?limit=101")[0] == 400
    assert request(save, body={"recipient_id": "wxid_fixture", "mode": "allowlist"})[0] == 400
    assert request(save, body={"recipient_id": room_id, "mode": "auto"})[0] == 400
    assert local_wechat_bridge.calls == []

    local_wechat_bridge.permission_roster = (200, {
        "ok": True, "managed": True, "account_id": account_id, "nextCursor": "page+next=",
        "items": [{**group, "native_owner": "hidden"}, {**group, "id": "wxid_fixture", "kind": "direct"}],
    })
    params = {"view": "groups", "query": "合成&群", "cursor": "page+first=", "limit": "40"}
    status, body = request(f"{roster}?{urlencode(params)}")
    assert status == 200 and body["nextCursor"] == "page+next="
    assert len(body["items"]) == 1 and "account_id" not in body
    item = body["items"][0]
    assert item["id"] == room_id and item["mode"] == "observe" and "native_owner" not in item
    assert item["group_rules"] == {"managed": True, "auto_reply": True, "observe": False}
    assert item["automation"] == {"managed": False, "auto_reply": False}
    method, path, token, sent = local_wechat_bridge.calls.pop()
    assert (method, urlsplit(path).path, sent) == ("GET", "/permission-roster", None)
    assert parse_qs(urlsplit(path).query) == {key: [value] for key, value in params.items()}
    assert token == "fixture-bridge-control-token"

    monkeypatch.delenv("MAHJONG_WECHATY_OUTBOUND_TOKEN")
    local_wechat_bridge.group_permission = (200, {
        "ok": True, "account_id": account_id, "item": {**group, "mode": "unassigned", "override": None},
    })
    status, body = request(save, body={"recipient_id": room_id, "mode": "inherit", "enabled": True, "path": "/send"})
    assert status == 200 and body["item"]["override"] is None
    assert body["item"]["group_rules"] == {"managed": True, "auto_reply": True, "observe": False}
    assert body["item"]["automation"] == {"managed": True, "auto_reply": True}
    assert local_wechat_bridge.calls == [
        ("POST", "/group-permission", "local-channel-test-token", {"recipient_id": room_id, "mode": "inherit"}),
    ]
    local_wechat_bridge.calls.clear()
    settings = {"recipient_id": room_id, "mode": "inherit", "managed": False, "auto_reply": True}
    local_wechat_bridge.group_permission = (200, {
        "ok": True, "account_id": account_id, "item": {
            **group, "mode": "unassigned", "override": None, "automation": {"managed": False, "auto_reply": True},
        },
    })
    assert request(save, body={**settings, "auto_reply": "yes"})[0] == 400
    assert request(save, body={**settings, "mode": "observe"})[0] == 400
    status, body = request(save, body={**settings, "enabled_at": "ignored", "enabled": True})
    assert status == 200 and body["item"]["automation"] == {"managed": False, "auto_reply": True}
    assert local_wechat_bridge.calls == [("POST", "/group-permission", "local-channel-test-token", settings)]
    assert context.client.calls == []


def test_wechat_console_records_only_accepted_direct_messages_and_deduplicates_retries(
    local_agent_http, local_wechat_bridge,
) -> None:
    """命中发送总闸不会写上下文，成功的私聊用真实回执 ID 去重，群聊不写入私聊。"""
    import json
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen

    context = local_agent_http
    draft = {"recipient_id": "wxid_fixture", "kind": "direct", "text": "明天有空吗？", "request_id": "fixture-attempt"}
    def send(payload):
        request = Request(f"{context.base}/api/wechat/send", headers=context.headers,
                          data=json.dumps(payload, ensure_ascii=False).encode())
        with urlopen(request, timeout=5) as response:
            return json.load(response)

    conversation_id = "wechaty:contact:wxid_fixture"
    store = context.runtime.store
    for reason, code, label in (
        ("send channel is disabled", "wechat_send_channel_disabled", "发送总闸"),
        ("auto send switch is disabled", "wechat_auto_send_disabled", "自动外发"),
    ):
        local_wechat_bridge.reject = reason
        with pytest.raises(HTTPError) as rejection:
            send(draft)
        assert rejection.value.code == 409
        response = json.load(rejection.value)
        assert response["sent"] is False and response["error"] == code
        assert label in response["message"]
    assert store.recent_turns(conversation_id) == []

    local_wechat_bridge.reject = ""
    local_wechat_bridge.uncertain = True
    with pytest.raises(HTTPError) as pending:
        send(draft)
    assert pending.value.code == 502
    assert json.load(pending.value)["delivery_uncertain"] is True
    assert store.recent_turns(conversation_id) == []
    local_wechat_bridge.uncertain = False

    first = send(draft)
    assert first["ok"] and first["sent"] and first["context_recorded"]
    assert send(draft) == first
    bridge_payload = local_wechat_bridge.calls[-1][3]
    assert bridge_payload == {"to": draft["recipient_id"], "text": draft["text"], "target_type": "direct",
                              "exact_target": True, "source_trace_id": first["trace_id"]}
    group = send({**draft, "kind": "group", "recipient_id": "123@chatroom"})
    assert group["sent"] and not group["context_recorded"]
    assert not store.recent_turns("wechaty:room:123@chatroom")
    turns = store.recent_turns(conversation_id)
    assert len(turns) == 1
    assert turns[0].content == draft["text"]
    assert turns[0].metadata["reply_author"] == "owner"
    assert turns[0].metadata["source_message_id"] == "agent-wechat:server:server-fixture-1"
    synced = context.app.record_agent_wechat_self_message(context.runtime, {
        "message_origin": "owner", "self_message": True, "message_id": "local-fixture",
        "source_message_id": "local-fixture", "conversation_id": conversation_id, "text": draft["text"],
        "payload": {"direction": "outgoing", "threadId": draft["recipient_id"], "id": "local-fixture",
                    "server_id": "server-fixture-1"},
    }, trace_id="fixture_sync")
    assert synced["audit"]["deduplicated"] is True
    assert len(store.recent_turns(conversation_id)) == 1

    from mahjong_agent_runtime.domains.context_builders import AgentContextBuilder

    message = UserMessage(conversation_id=conversation_id, sender_id=draft["recipient_id"], sender_name="合成客户",
                          text="可以。", metadata={"channel": "agent-wechat"})
    builder = AgentContextBuilder(store, ToolGateway(store))
    built = builder.build(message, trace_id="fixture_followup").payload
    assert [turn["content"] for turn in built["recent_conversation"]] == [draft["text"]]
    other = UserMessage(conversation_id="wechaty:contact:other", sender_id="other", sender_name="其他客户",
                        text="在吗？", metadata={"channel": "agent-wechat"})
    other_payload = builder.build(other, trace_id="other").payload
    assert not other_payload["recent_conversation"]
    assert "owner_conversation_context" not in other_payload
    assert context.client.calls == []


@pytest.fixture
def owner_console_image_request(local_agent_http):
    """使用真实工作台入口提交一张合成截图，所有回执均来自隔离适配器。"""
    import json
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen

    context = local_agent_http
    image = {"content_type": "image/png", "content_base64": (
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jR3QAAAAASUVORK5CYII="
    )}
    draft = {"recipient_id": "wxid_fixture", "kind": "direct", "request_id": "image-attempt", "image": image}

    def send(payload, *, headers=context.headers):
        request = Request(f"{context.base}/api/wechat/send", headers=headers,
                          data=json.dumps(payload).encode())
        try:
            response = urlopen(request, timeout=5)
        except HTTPError as error:
            response = error
        with response:
            return response.code, json.load(response)

    return draft, send


def test_owner_console_favorite_sticker_uses_exact_manual_intent(monkeypatch):
    """收藏标识加入幂等身份，混合草稿和缺少平台回执的结果均不会被记作已送达。"""
    from types import SimpleNamespace
    from unittest.mock import Mock

    app = load_app_module()
    runtime = SimpleNamespace(store=InMemoryAgentStore(), trace_recorder=InMemoryTraceRecorder())
    draft = {"recipient_id": "wxid_sample", "kind": "direct", "request_id": "sticker-attempt",
             "sticker_id": "0123456789abcdef" * 2}
    bridge = Mock(return_value=({"ok": True, "state": "accepted", "thread_id": "wxid_sample",
                                 "server_message_id": "1234"}, 200))
    monkeypatch.setattr(app, "wechat_console_bridge", bridge)
    for extra in ({"sticker_id": "../file"}, {"sticker_id": None}, {"text": "另一条草稿"},
                  {"image": {}}, {"quote": {}}, {"kind": "group"}):
        assert app.send_wechat_console_message(runtime, draft | extra)[1] == 400
    bridge.assert_not_called()
    for _ in range(2):
        result, status = app.send_wechat_console_message(runtime, draft)
        assert status == 200 and result["sent"] and result["context_recorded"]
    first, retry = bridge.call_args_list
    assert first == retry and first.args == ("/send-sticker",)
    assert first.kwargs["payload"] == {"to": "wxid_sample", "target_type": "direct", "exact_target": True,
                                        "sticker_id": draft["sticker_id"], "source_trace_id": result["trace_id"]}
    turns = runtime.store.recent_turns("wechaty:contact:wxid_sample")
    assert len(turns) == 1 and turns[0].content == "[老板发送了一条非文字消息]"
    bridge.return_value = ({"ok": True, "state": "accepted", "thread_id": "wxid_sample"}, 200)
    changed, status = app.send_wechat_console_message(runtime, draft | {"sticker_id": "a" * 32})
    assert status == 502 and changed["delivery_uncertain"] and not changed["context_recorded"]
    assert changed["trace_id"] != result["trace_id"]


def test_owner_console_favorite_sticker_read_routes(monkeypatch):
    """读取走老板鉴权和本地固定路由，浏览器只能取得题注和大小、格式合格的图片。"""
    import io
    import json
    from email.message import Message
    from unittest.mock import Mock

    app = load_app_module()
    sticker = "a" * 32
    base = "/api/wechat/stickers"
    monkeypatch.setattr(app, "_API_TOKEN", "fixture-token")
    bridge = Mock(return_value=({"ok": True, "items": [
        {"id": sticker, "caption": "合成收藏", "original": {"path": "/private/image"}},
        {"id": "https://example.invalid/x"},
    ]}, 200))
    monkeypatch.setattr(app, "wechat_console_bridge", bridge)
    control = Mock()
    monkeypatch.setattr(app, "open_local_control_request", control)

    def get(path, *, token="fixture-token", host="localhost"):
        handler = object.__new__(app.AgentRuntimeHandler)
        handler.path = path
        handler.client_address = ("127.0.0.1", 12345)
        handler.headers = {"Authorization": f"Bearer {token}", "Host": host}
        handler.send_response = Mock()
        headers = {}
        handler.send_header = headers.__setitem__
        handler.end_headers = Mock()
        handler.wfile = io.BytesIO()
        handler.do_GET()
        return handler.send_response.call_args.args[0], headers, handler.wfile.getvalue()

    preview = f"{base}/preview?id={sticker}"
    assert get(base, token="invalid")[0] == 401
    assert get(preview, host="external.invalid")[0] == 403
    assert get(base + "?path=elsewhere")[0] == 400
    assert get(preview + "&id=" + sticker)[0] == 400
    assert get(base + "/preview?id=..%2fprivate")[0] == 400
    bridge.assert_not_called()
    control.assert_not_called()
    status, headers, body = get(base)
    assert status == 200 and headers["Cache-Control"] == "no-store"
    assert json.loads(body) == {"ok": True, "items": [{"id": sticker, "caption": "合成收藏"}]}
    bridge.assert_called_once_with("/stickers", timeout_seconds=12)
    png = b"\x89PNG\r\n\x1a\nfixture"
    monkeypatch.setattr(app, "WECHAT_STICKER_PREVIEW_MAX_BYTES", len(png))
    for mime, content, expected in (("image/png", png, 200), ("image/svg+xml", b"<svg/>", 415),
                                    ("image/png", b"wrong", 415), ("image/png", png + b"x", 413)):
        upstream = io.BytesIO(content)
        upstream.headers = Message()
        upstream.headers["Content-Type"] = mime
        control.return_value = upstream
        status, headers, body = get(preview)
        assert status == expected
        control.assert_called_with(f"/stickers/preview?id={sticker}", timeout_seconds=25)
        if expected == 200:
            assert body == png and headers["Content-Type"] == mime
            assert headers["X-Content-Type-Options"] == "nosniff" and "no-store" in headers["Cache-Control"]


def test_owner_console_forwarded_history_projects_only_display_fields(monkeypatch):
    """老板历史页单独投影限长的转发子项，丢弃微信内部账号、附件地址和原始记录。"""
    app = load_app_module()
    child = {"sender": "客人", "at": "2026-12-10 16:29", "text": "好" * 1001, "sender_id": "private"}
    history = {"title": "两位客人的聊天记录", "items": [child] * 33, "total": 33, "summary": "重复正文"}
    row = {"id": "forward1", "at": "2026-12-10T16:30:00+08:00", "direction": "inbound", "author": "contact",
           "text": "原始正文", "chat_history": history}
    page = {"ok": True, "id": "wxid_sample", "kind": "direct", "items": [row], "nextCursor": None}
    monkeypatch.setattr(app, "wechat_console_bridge", lambda *args, **kwargs: (page, 200))
    data, status = app.wechat_console_conversation("wxid_sample", "direct", "", "40")
    assert status == 200
    visible = data["items"][0]
    assert visible["text"] == history["title"]
    assert visible["chat_history"] == {"title": history["title"], "total": 33,
                                       "items": [{"sender": "客人", "at": child["at"], "text": "好" * 1000}] * 32}
    history.update(items=[], total=0, summary="客人说好。", truncated=True)
    data, status = app.wechat_console_conversation("wxid_sample", "direct", "", "40")
    assert status == 200 and data["items"][0]["chat_history"] == {
        "title": history["title"], "items": [], "total": 0, "summary": "客人说好。", "truncated": True,
    }


def test_wechat_console_rejects_invalid_images_and_retains_the_text_body_limit(
    local_agent_http, local_wechat_bridge, owner_console_image_request, monkeypatch,
) -> None:
    """格式、类型和大小校验在适配器调用前完成，图片余量不会放宽文字请求。"""
    import base64

    app = local_agent_http.app
    draft, send = owner_console_image_request
    image = draft["image"]
    oversized = b"\x89PNG\r\n\x1a\n" + bytes(app.WECHAT_MANUAL_IMAGE_MAX_BYTES - 7)
    invalid = {**draft, "image": {**image, "content_base64": "bad?base64"}}
    assert send(draft, headers={})[0] == 401
    assert send(draft, headers={**local_agent_http.headers, "Content-Type": "text/plain"})[0] == 415
    with monkeypatch.context() as legacy:
        legacy.setenv("MAHJONG_WECHATY_CONTROL_TRANSPORT", "bridge")
        legacy.setenv("MAHJONG_WECHATY_CONTROL_TOKEN", "separate-control-token")
        status, result = send(invalid)
        assert (status, result["error"]) == (403, "bridge_control_token_required")
    for payload, status, error in (
        ({**draft, "text": "同时提交文字"}, 400, "invalid_wechat_image"),
        ({**draft, "unused_body": " " * (app.MAX_REQUEST_BYTES + 1)}, 400, "invalid_wechat_image"),
        ({**draft, "recipient_id": "unexpected@chatroom"}, 400, "invalid_wechat_send"),
        (invalid, 400, "invalid_wechat_image"),
        ({**draft, "image": {**image, "content_type": "image/jpeg"}}, 415, "unsupported_wechat_image"),
        ({**draft, "image": {**image, "content_type": "image/svg+xml"}}, 415, "unsupported_wechat_image"),
        ({**draft, "image": {**image, "content_base64": base64.b64encode(oversized).decode("ascii")}},
         413, "wechat_image_too_large"),
    ):
        actual, result = send(payload)
        assert (actual, result["error"]) == (status, error)
    monkeypatch.setattr(app, "MAX_REQUEST_BYTES", 100)
    status, result = send({key: value for key, value in {**draft, "text": "文字" * 40}.items() if key != "image"})
    assert status == 413 and result["max_request_bytes"] == 100
    assert local_wechat_bridge.calls == []


def test_wechat_console_image_uses_exact_recipient_and_records_only_real_native_receipts(
    local_agent_http, local_wechat_bridge, owner_console_image_request, monkeypatch,
) -> None:
    """校验图片外发总闸、兼容性、结果不明、真实回执、重试去重和本地同步。"""
    context = local_agent_http
    bridge = local_wechat_bridge
    draft, send = owner_console_image_request
    conversation_id = "wechaty:contact:wxid_fixture"
    store = context.runtime.store

    for rejection in (
        (404, {"error": "not found"}),
        (501, {"error": "当前 AgentWeChat 不支持手动发送图片。", "code": "wechat_image_send_unsupported"}),
    ):
        bridge.image_rejection = rejection
        status, result = send(draft)
        assert status == 501 and result["error"] == "wechat_image_send_unsupported"
        assert "delivery_uncertain" not in result
    bridge.image_rejection = None
    bridge.reject = "send channel is disabled"
    status, result = send(draft)
    assert status == 409 and result["error"] == "wechat_send_channel_disabled"
    bridge.reject = ""
    bridge.uncertain = True
    status, result = send(draft)
    assert status == 502 and result["delivery_uncertain"]
    bridge.uncertain = False

    for wrong_receipt in ({}, {"thread_id": "another_peer", "server_message_id": "wrong-thread"}):
        bridge.receipt_override = wrong_receipt
        status, result = send(draft)
        assert status == 502 and result["delivery_uncertain"] and not result["context_recorded"]
    monkeypatch.setenv("MAHJONG_AGENT_WECHAT_ACCOUNT", "primary")
    bridge.receipt_override = {"agent_wechat_account": "wrong-account", "agent_wechat_revision": "r2",
                               "server_message_id": "wrong-account-message"}
    status, result = send({**draft, "agent_wechat_account": "secondary", "agent_wechat_revision": "r2"})
    assert status == 502 and result["delivery_uncertain"] and not result["context_recorded"]
    assert store.recent_turns("wechaty:contact:secondary:wxid_fixture") == []
    assert store.recent_turns("wechaty:contact:another_peer") == []
    assert store.recent_turns(conversation_id) == []
    bridge.receipt_override = None

    status, result = send(draft)
    assert status == 200 and result["sent"] and result["context_recorded"]
    assert send(draft) == (status, result)
    expected = {
        "to": draft["recipient_id"], "target_type": "direct", "exact_target": True,
        "image": draft["image"], "source_trace_id": result["trace_id"],
    }
    assert set(call[1] for call in bridge.calls) == {"/send-image"}
    assert bridge.calls[-2:] == [("POST", "/send-image", "fixture-bridge-control-token", expected)] * 2
    assert len(bridge.receipts) == 1
    turns = store.recent_turns(conversation_id)
    assert [turn.content for turn in turns] == ["[老板发送了一条非文字消息]"]
    assert turns[0].metadata["reply_author"] == "owner"
    assert turns[0].metadata["source_message_id"] == "agent-wechat:server:server-fixture-1"

    synced = context.app.record_agent_wechat_self_message(context.runtime, {
        "message_origin": "owner", "self_message": True, "message_id": "local-image", "source_message_id": "local-image",
        "conversation_id": conversation_id,
        "payload": {"direction": "outgoing", "threadId": draft["recipient_id"], "id": "local-image",
                    "server_id": "server-fixture-1", "native_type": "3"},
    }, trace_id="fixture_image_sync")
    assert synced["audit"]["deduplicated"]
    assert len(store.recent_turns(conversation_id)) == 1
    status, group = send({**draft, "kind": "group", "recipient_id": "123@chatroom"})
    assert status == 200 and group["trace_id"] != result["trace_id"] and not group["context_recorded"]
    assert store.recent_turns("wechaty:room:123@chatroom") == []
    assert draft["image"]["content_base64"] not in repr(context.runtime.trace_recorder.events)
    assert context.client.calls == []


def test_runtime_http_manifest_and_console_only_advertise_supported_channels(local_agent_http) -> None:
    from urllib.request import Request, urlopen

    context = local_agent_http
    with urlopen(Request(f"{context.base}/api/runtime", headers=context.headers), timeout=5) as response:
        manifest = context.app.json.load(response)
    with urlopen(f"{context.base}/", timeout=5) as response:
        owner = response.read().decode("utf-8")
        assert "mahjong_agent_token=" in response.headers["Set-Cookie"]
        assert "HttpOnly" in response.headers["Set-Cookie"]
    with urlopen(f"{context.base}/developer", timeout=5) as response:
        developer = response.read().decode("utf-8")
    for retired_channel in ("hermes", "astrbot"):
        assert retired_channel not in context.app.json.dumps(manifest).lower()
        assert retired_channel not in owner.lower()
        assert retired_channel not in developer.lower()
    assert manifest["endpoints"]["wechaty_raw"] == ["/api/channels/wechaty/raw"]
    assert manifest["endpoints"]["message"] == ["/api/message"]
    assert "/api/channels/wechaty/raw" in developer and "/api/channels/agent-wechat/raw" in developer
    assert "/api/message" in developer and "/api/message" not in owner
    assert context.client.calls == []


def test_console_state_projects_open_work_and_raw_state_stays_protected(local_agent_http) -> None:
    """真实 HTTP 投影只返回日常运营字段，原始快照继续保留诊断证据。"""
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen

    from mahjong_agent_runtime.models import PendingInputBatchStatus, now

    context = local_agent_http
    store = context.runtime.store
    game, _ = store.create_game(conversation_id="internal-console-test-conversation", requirement={"game_type": "hangzhou_mahjong", "base_stake": 0.5}, trace_id="test_console_state", known_players=[{"customer_id": "internal-console-test-organizer", "display_name": "测试牌局发起人"}], registered_by_customer_id="internal-console-test-organizer")
    store.upsert_customer(CustomerProfile(
        customer_id=game.primary_participant().customer_id, display_name=game.primary_participant().display_name, private_remark="仅原始快照可见的备注",
    ))
    drafts, _ = store.create_invite_drafts(
        game_id=game.game_id,
        invitations=[
            {"customer_id": "test-pending-invite", "display_name": "待审批的客户", "message_text": "打牌吗？",
             "metadata": {"content_review_approved": True, "content_review_trace_id": "internal-review-trace"}},
            {"customer_id": "test-sent-invite", "display_name": "已发邀约的客户", "message_text": "有空一起打牌吗？"},
        ],
        trace_id="test_console_state",
    )
    store.update_invite_delivery_status(
        draft_id=drafts[1].draft_id, status="sent", reason="test_seed", trace_id="test_console_state",
    )

    at = now()
    for status in ("pending", "processing", "completed"):
        batch, _, _ = store.upsert_pending_input_fragment(
            UserMessage(conversation_id=f"test-input-{status}", sender_id="test-fragment-sender",
                        sender_name="测试消息发送人", text="仅原始快照可见的聊天片段", message_id=f"test-fragment-{status}"),
            quiet_deadline=at, trace_id="test_console_state",
        )
        task, _ = store.ensure_group_board_publish_task(
            room_id=f"test-task-{status}", due_at=at, trace_id="test_console_state",
        )
        if status != "pending":
            store.claim_pending_input_batch(batch_id=batch.batch_id, expected_version=batch.version,
                                           trace_id="test_console_state")
            claimed = store.claim_scheduled_task(task.task_id, at=at)
            assert claimed is not None and claimed.lease_until is not None
        if status == "completed":
            store.finish_pending_input_batch(batch_id=batch.batch_id, expected_version=batch.version,
                                            status=PendingInputBatchStatus.COMPLETED, trace_id="test_console_state")
            store.complete_scheduled_task(task.task_id, trace_id="test_console_state",
                                          expected_attempts=claimed.attempts, expected_lease_until=claimed.lease_until)

    endpoint = f"{context.base}/api/state"
    console_endpoint = f"{endpoint}?view=console"
    for path in (endpoint, console_endpoint):
        with pytest.raises(HTTPError) as exc:
            urlopen(path, timeout=5)
        assert exc.value.code == 401

    with urlopen(Request(console_endpoint, headers=context.headers), timeout=5) as response:
        console = context.app.json.load(response)
    with urlopen(Request(endpoint, headers=context.headers), timeout=5) as response:
        raw = context.app.json.load(response)

    assert set(console) == {"summary", "active_game_schedule", "invite_drafts"}
    assert console["summary"] == {"active_games": 1, "pending_invites": 1,
                                  "pending_input_batches": 2, "pending_scheduled_tasks": 2}
    schedule, = console["active_game_schedule"]
    assert schedule["requirement"]["game_type"] == "hangzhou_mahjong"
    assert schedule["requirement"]["base_stake"] == 0.5
    assert schedule["seat_summary"]["remaining_seats"] == 3
    assert {"game_id", "conversation_id", "organizer_id", "participants", "parties", "seat_claims"}.isdisjoint(schedule)
    pending, = console["invite_drafts"]
    assert pending["draft_id"] == drafts[0].draft_id
    assert pending["message_text"] == "打牌吗？"
    assert pending["metadata"] == {"content_review_approved": True}

    assert raw["games"][0]["game_id"] == game.game_id
    assert len(raw["invite_drafts"]) == 2
    raw_text = context.app.json.dumps(raw, ensure_ascii=False)
    console_text = context.app.json.dumps(console, ensure_ascii=False)
    for diagnostic_field in ("仅原始快照可见的备注", "仅原始快照可见的聊天片段", "internal-review-trace"):
        assert diagnostic_field in raw_text
        assert diagnostic_field not in console_text


def test_console_state_debug_details_start_collapsed_and_empty(local_agent_http) -> None:
    """老板首页保留运营概况，完整快照只在开发者页按需呈现。"""
    import re
    from urllib.request import urlopen

    with urlopen(f"{local_agent_http.base}/", timeout=5) as response:
        owner = response.read().decode("utf-8")
    with urlopen(f"{local_agent_http.base}/developer", timeout=5) as response:
        html = response.read().decode("utf-8")
    assert "老板工作台" in owner and 'href="/developer"' in owner
    assert 'id="wechatTarget"' in owner and 'id="gameSchedule"' in owner and 'id="inviteDrafts"' in owner
    assert 'id="stateDebug"' not in owner and "/api/logs" not in owner and "/api/reset-state" not in owner
    assert 'id="wechatTarget"' not in html and 'id="inviteDrafts"' not in html
    assert "<!-- OWNER_SCRIPT -->" not in owner and "<!-- DEVELOPER_SCRIPT -->" not in html
    details = re.search(r'<details\b[^>]*\bid="stateDebug"[^>]*>', html)
    assert details and not re.search(r'\sopen(?:[\s=>]|$)', details.group())
    assert "<summary>原始 JSON（调试）</summary>" in html
    assert re.search(r'<pre\b[^>]*\bid="stateRaw"[^>]*>\s*</pre>', html)
    assert "/api/state?view=console" in owner and "/api/state?view=console" in html
    with urlopen(f"{local_agent_http.base}/console.css", timeout=5) as response:
        assert response.headers.get_content_type() == "text/css"
        assert b".console-panel" in response.read()


def test_owner_room_assignment_http_requires_same_origin_and_is_idempotent(local_agent_http):
    """店家通过正式 HTTP 待分桌入口选择真实空房，提交不代顾客签到或开打。"""
    from datetime import timedelta
    import json
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen
    from mahjong_agent_runtime.models import now

    context = local_agent_http
    store = context.runtime.store
    store.configure_rooms(["internal-east"])
    start = now() + timedelta(minutes=20)
    game, _ = store.create_game(conversation_id="ready-owner", requirement={"game_type": "hangzhou_mahjong", "start_time_kind": "scheduled",
                     "planned_start_at": start.isoformat(), "duration_hours": 4}, trace_id="seed-ready", known_players=[{"customer_id": "host", "display_name": "店家牌友"}], registered_by_customer_id="host")
    for key in ("guest", "a", "b"):
        store.join_game(game_id=game.game_id, customer_id=key, display_name=key, trace_id="join-ready")
    before = store.require_game(game.game_id).to_dict()

    def fetch_schedule():
        with urlopen(Request(context.base + "/api/state?view=console", headers=context.headers), timeout=5) as response:
            schedule, = json.load(response)["active_game_schedule"]
        return schedule["room_assignment"]

    assert fetch_schedule() == {"game_id": game.game_id, "public_room_label": None,
                                "available_room_ids": ["internal-east"]}
    payload = json.dumps({"game_id": game.game_id, "room_id": "internal-east",
                          "public_room_label": "东一桌"}).encode()
    endpoint = context.base + "/api/game-room/assign"
    for headers, code in (({}, 401), (context.headers, 403), ({**context.headers, "Origin": "http://outside"}, 403)):
        with pytest.raises(HTTPError) as denied:
            urlopen(Request(endpoint, data=payload, headers=headers), timeout=5)
        assert denied.value.code == code
    assert not store.room_reservations
    headers = {**context.headers, "Origin": context.base}
    for _ in range(2):
        with urlopen(Request(endpoint, data=payload, headers=headers), timeout=5) as response:
            reply = json.load(response)
            assert reply["ok"] and reply["public_room_label"] == "东一桌"
            assert reply["start_at"] == start.isoformat()
    assert fetch_schedule() == {"game_id": game.game_id, "public_room_label": "东一桌", "available_room_ids": []}
    assert store.require_game(game.game_id).to_dict() == before
    reservation, = store.room_reservations.values()
    assert reservation.status == "confirmed" and reservation.game_id == game.game_id
    assert context.client.calls == []


def test_owner_confirms_voluntary_group_departure_with_exact_table_and_customer(local_agent_http, monkeypatch):
    """本机老板选定专属群和本人后仅释放这桌一席，网络重试与多桌关联不会扩大范围。"""
    import json
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen
    from mahjong_agent_runtime.group_chat.models import ChannelIdentity, GroupRoomPolicy

    context = local_agent_http
    store = context.runtime.store
    managed, shared, observed = "table-group@chatroom", "shared-group@chatroom", "observe-group@chatroom"
    monkeypatch.setenv("MAHJONG_WECHATY_OBSERVE_ONLY_ROOMS_PATH", str(context.store_path.with_suffix(".not-configured")))
    monkeypatch.setenv("MAHJONG_WECHATY_OBSERVE_ONLY_ROOM_IDS", observed)
    monkeypatch.delenv("MAHJONG_WECHATY_OBSERVE_ONLY_ROOM_TOPICS", raising=False)
    for room_id, board_enabled in ((managed, False), (shared, True), (observed, False)):
        store.upsert_group_room_policy(GroupRoomPolicy(room_id, managed=True, board_enabled=board_enabled,
                                                     outbound_enabled=False))
    games = []
    for suffix in ("a", "b"):
        game, _ = store.create_game(conversation_id=f"table-group-owner-{suffix}", requirement={"game_type": "hangzhou_mahjong"}, trace_id="seed-table-group", known_players=[{"customer_id": f"host-{suffix}", "display_name": f"组局人{suffix}"}], registered_by_customer_id=f"host-{suffix}")
        store.join_game(game_id=game.game_id, customer_id="booked_guest", display_name="顾客",
                        trace_id="seed-table-group-seat")
        games.append(game)
    target, other = games
    store.upsert_channel_identity(ChannelIdentity("wechaty", "wxid_guest", "booked_guest", "顾客", "guest-private"))
    store.upsert_channel_identity(ChannelIdentity("agent-wechat", "wxid_guest", "host-a", "另一接入", "other-private"))
    headers = {**context.headers, "Origin": context.base}

    def request(path, payload=None, *, request_headers=headers):
        body = json.dumps(payload).encode() if payload is not None else None
        with urlopen(Request(context.base + path, data=body, headers=request_headers), timeout=5) as response:
            assert response.getheader("Cache-Control") == "no-store"
            return json.load(response)

    def post_error(path, payload, status, *, request_headers=headers):
        with pytest.raises(HTTPError) as error:
            request(path, payload, request_headers=request_headers)
        assert error.value.code == status

    bind, confirm = "/api/table-group/bind", "/api/table-group/confirm-departure"
    bind_request = {"game_id": target.game_id, "room_id": managed}
    schedule = request("/api/state?view=console")["active_game_schedule"]
    assert all(item["table_group"]["choices"] == [{"room_id": managed, "label": managed}] for item in schedule)
    post_error(bind, bind_request, 403, request_headers={**headers, "Origin": "http://outside"})
    post_error(bind, {**bind_request, "room_id": observed}, 409)
    post_error(bind, {**bind_request, "room_id": shared}, 409)
    for _ in range(2):
        assert request(bind, bind_request)["ok"]
    bound, = [item["table_group"] for item in request("/api/state?view=console")["active_game_schedule"]
              if "table_group" in item]
    assert bound == {"game_id": target.game_id, "room_id": managed, "label": managed,
                     "customers": [{"customer_id": "booked_guest", "label": "顾客"}]}
    departure = {**bind_request, "customer_id": "booked_guest", "request_id": "console-departure-fixed"}
    post_error(confirm, departure, 403, request_headers=context.headers)
    post_error(confirm, {**departure, "source": "channel_event"}, 400)
    post_error(confirm, {**departure, "game_id": other.game_id}, 409)
    post_error(confirm, {**departure, "customer_id": "host-a"}, 409)
    with monkeypatch.context() as settings:
        settings.setenv("MAHJONG_WECHATY_OBSERVE_ONLY_ROOM_TOPICS", "仅看")
        store.upsert_channel_observation({"channel": "wechaty", "source_message_id": "latest-room-topic",
            "room_id": managed, "room_topic": "今晚的三号桌（仅看）", "is_room": True})
        post_error(confirm, departure, 409)
    before_other = store.require_game(other.game_id).to_dict()
    reply = request(confirm, departure)
    assert reply["ok"] and reply["outcome"] == "seat_released" and reply["follow_up"] == "owner_needed"
    assert not reply["deduplicated"]
    after = store.require_game(target.game_id).to_dict()
    assert [(item["customer_id"], item["status"]) for item in after["participants"]] == [
        ("host-a", "joined"), ("booked_guest", "declined"),
    ]
    assert store.require_game(other.game_id).to_dict() == before_other
    repeated = request(confirm, departure)
    assert repeated["outcome"] == "seat_released" and repeated["deduplicated"]
    assert store.require_game(target.game_id).to_dict() == after
    assert context.client.calls == []


def test_wechaty_raw_http_requires_auth_and_preserves_received_evidence(local_agent_http, monkeypatch) -> None:
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen

    context = local_agent_http
    monkeypatch.setenv("MAHJONG_WECHATY_ROUTE_SCOPE", "incoming_only")
    payload = {
        "conversation_id": "wechaty:contact:http_test",
        "sender_id": "http_owner",
        "sender_name": "老板",
        "message_id": "wechaty_http_raw_001",
        "text": "原始消息证据",
        "self_message": True,
        "message_type": 7,
    }
    body = context.app.json.dumps(payload, ensure_ascii=False).encode()
    endpoint = f"{context.base}/api/channels/wechaty/raw"
    for method in ("GET", "POST"):
        for headers in ({}, {"Authorization": "Bearer invalid-test-token"}):
            with pytest.raises(HTTPError) as exc:
                urlopen(Request(endpoint, data=body if method == "POST" else None,
                                method=method, headers=headers), timeout=5)
            assert exc.value.code == 401
    assert not context.app.WECHATY_RAW_LOG_PATH.exists()
    assert context.runtime.store.list_channel_observations() == []

    with urlopen(Request(endpoint, data=body, headers=context.headers), timeout=5) as response:
        received = context.app.json.load(response)
    assert received["ok"] is True
    assert received["record"]["payload"] == payload
    assert received["route_result"]["routed_to_agent"] is False
    assert received["route_result"]["audit"]["reason"] == "self_message_in_incoming_only_scope"
    with urlopen(Request(endpoint, headers=context.headers), timeout=5) as response:
        history = context.app.json.load(response)
    assert history["records"] == [received["record"]]
    assert context.app.json.loads(context.app.WECHATY_RAW_LOG_PATH.read_text()) == received["record"]
    # 重新打开事实库，确认 HTTP 成功不是仅写在进程内存中的回执。
    persisted = SQLiteAgentStore(context.store_path).list_channel_observations(channel="wechaty")
    assert len(persisted) == 1
    assert persisted[0]["source_message_id"] == payload["message_id"]
    assert persisted[0]["payload"]["raw_payload"] == payload
    assert persisted[0]["route_mode"] == "filtered"
    assert context.client.calls == []


def test_wechaty_raw_http_retries_aggregation_gate_before_business_write(local_agent_http, monkeypatch):
    """通过微信原始入口和后台调度验证超时回执、再次分流、同局留位各只执行一次。"""
    from datetime import timedelta
    from types import SimpleNamespace
    from urllib.request import Request, urlopen

    from tests.test_agent_runtime import action_json

    context = local_agent_http
    app, runtime = context.app, context.runtime
    for name in ("AUTO_ROUTE_TO_AGENT", "INPUT_AGGREGATION_ENABLED", "INPUT_GATE_ENABLED"):
        monkeypatch.setenv(f"MAHJONG_WECHATY_{name}", "true")
    monkeypatch.setenv("MAHJONG_WECHATY_ROUTE_SCOPE", "incoming_only")
    monkeypatch.setenv("MAHJONG_WECHATY_INPUT_GATE_FAIL_OPEN", "false")
    game, _ = runtime.store.create_game(conversation_id="another-host", requirement={"game_type": "national_standard_mahjong", "stake": "1",
                     "start_time_kind": "asap_when_full", "duration_hours": 4}, trace_id="seed", known_players=[{"customer_id": "host", "display_name": "发局人", "seat_count": 3}], registered_by_customer_id="host")
    classifier_traces = []

    def classify(messages, *, trace_id, timeout_seconds):
        classifier_traces.append(trace_id)
        assert "国标" in messages[-1]["content"]
        if len(classifier_traces) == 1:
            raise TimeoutError("fixture read timeout")
        return app.json.dumps({
            "action": "process_business", "should_route": True, "category": "operational", "confidence": 1.0,
            "reasoning_summary": "顾客要加入已指明条件的牌局。", "evidence": [],
            "input_completeness": "complete", "expects_more_fragments": False, "missing_information": [],
        }, ensure_ascii=False)

    monkeypatch.setattr(app, "build_wechaty_input_gate_client", lambda: SimpleNamespace(complete=classify))
    context.client.outputs.extend([
        action_json(objective_status="needs_tool", tool_calls=[{
            "name": "search_current_games", "arguments": {"requirement": {
                "game_type": "national_standard_mahjong", "stake": "1",
            }}, "reason": "查清客户指的国标局。",
        }]),
        action_json(objective_status="needs_tool", tool_calls=[{
            "name": "join_game", "arguments": {"game_id": game.game_id, "customer_id": "player",
                "display_name": "顾客", "seat_count": 1}, "reason": "按顾客要求留这桌最后一个位。",
        }]),
        action_json(objective_status="completed", reply_to_user="给你留了一个位。"),
    ])
    sends = []

    def bridge(path, *, payload=None, timeout_seconds):
        if path == "/health":
            return {"send_channel_enabled": True, "auto_send_reply": True, "puppet_runtime_wait_proof": True}
        assert path == "/send" and payload["to"] == "player"
        sends.append(payload)
        return {"ok": True, "contact_id": "player", "thread_id": "player", "state": "accepted",
                "message_id": f"platform-{len(sends)}"}

    monkeypatch.setattr(app, "request_local_json", bridge)
    source = "raw-gate-timeout"
    conversation_id = "wechaty:contact:player"
    payload = {"platform_name": "wechaty", "sender_id": "player", "sender_name": "顾客", "message_id": source,
               "message_type": 7, "text": "国标一块底那桌给我留个位"}
    endpoint = context.base + "/api/channels/wechaty/raw"
    body = app.json.dumps(payload).encode()

    def post():
        with urlopen(Request(endpoint, data=body, headers=context.headers), timeout=5) as response:
            return app.json.load(response)

    received = post()
    trace_id = received["trace_id"]
    assert received["route_result"]["input_status"] == "retry_queued"
    assert classifier_traces == [trace_id] and context.client.calls == []
    assert runtime.store.require_game(game.game_id).remaining_seats() == 1
    assert not any(event.step == "agent_run_started" for event in runtime.trace_recorder.events)
    assert [(sent["source"], sent["text"]) for sent in sends] == [("agent_runtime_wait", "稍等一下")]
    assert sends[0]["source_message_id"] == source and sends[0]["exact_target"] is True

    reopened = SQLiteAgentStore(context.store_path)
    try:
        saved = reopened.pending_input_batch(conversation_id, "player")
        assert saved.decision["gate_recovery"]["wait_delivered"] is True
        assert reopened.pending_input_gate_handoffs()[0].batch_id == saved.batch_id
        scheduler = app.PendingInputScheduler(store=reopened, handler=app.handle_due_pending_input_batch,
                                               trace_recorder=runtime.trace_recorder)
        due = saved.quiet_deadline + timedelta(seconds=1)
        assert scheduler.run_due_once(at=due) == 1
        assert scheduler.run_due_once(at=due) == 0
        assert reopened.pending_input_gate_handoffs() == []
    finally:
        reopened._connection.close()

    assert len(classifier_traces) == 2 and len(context.client.calls) == 3
    assert runtime.store.require_game(game.game_id).remaining_seats() == 0
    joins = [event for event in runtime.trace_recorder.events
             if event.step == "tool_result" and event.content.get("name") == "join_game"]
    assert len(joins) == 1 and joins[0].content["called"]
    assert [(sent["source"], sent["text"]) for sent in sends] == [
        ("agent_runtime_wait", "稍等一下"), ("delayed_input_batch_reply", "给你留了一个位。"),
    ]
    assert sends[1]["runtime_wait_origin_source"] == source
    assert post()["route_result"]["input_status"] == "duplicate"
    assert len(classifier_traces) == len(sends) == 2


def test_main_message_http_still_requires_auth_and_runs_agent(local_agent_http) -> None:
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen

    context = local_agent_http
    payload = {
        "conversation_id": "http_main_message",
        "sender_id": "http_customer",
        "sender_name": "张哥",
        "message_id": "http_main_001",
        "text": "你好",
    }
    body = context.app.json.dumps(payload, ensure_ascii=False).encode()
    endpoint = f"{context.base}/api/message"
    for headers in ({}, {"Authorization": "Bearer invalid-test-token"}):
        with pytest.raises(HTTPError) as exc:
            urlopen(Request(endpoint, data=body, headers=headers), timeout=5)
        assert exc.value.code == 401
    assert context.client.calls == []
    assert context.runtime.store.recent_turns(payload["conversation_id"]) == []
    context.client.outputs.append(context.app.json.dumps({
        "goal": "回应问候",
        "objective_status": "completed",
        "reasoning_summary": "用户问候，不涉及业务副作用。",
        "reply_to_user": "你好。",
        "tool_calls": [],
        "needs_human": False,
        "stop_reason": {
            "can_stop": True,
            "why": "已回应问候。",
            "pending_work": [],
            "depends_on_tool_results": False,
        },
        "badcase": None,
    }, ensure_ascii=False))
    with urlopen(Request(endpoint, data=body, headers=context.headers), timeout=5) as response:
        result = context.app.json.load(response)
    assert result["conversation_id"] == payload["conversation_id"]
    assert result["final_reply"] == "你好。"
    assert result["status"] == "completed"
    assert len(context.client.calls) == 1
    turns = SQLiteAgentStore(context.store_path).recent_turns(payload["conversation_id"])
    assert [(turn.role, turn.content) for turn in turns] == [("user", "你好"), ("assistant", "你好。")]


def test_simulation_http_review_and_export_require_auth_and_preserve_evidence(tmp_path, monkeypatch) -> None:
    import json
    from http.server import ThreadingHTTPServer
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen
    app = load_app_module()
    import simulation_observability
    monkeypatch.setattr(app, "_API_TOKEN", "local-simulation-test-token")
    monkeypatch.setattr(simulation_observability, "DEFAULT_RUNTIME_DIR", tmp_path)
    run_id = "20261025T120000Z_http_review"
    run_dir = tmp_path / "runs" / run_id
    run_dir.mkdir(parents=True)
    report_path = run_dir / "report.json"
    original = json.dumps({"llm_mode": "real", "transcript": [{
        "sequence": 1, "conversation_id": "sim:group:g1", "thread_id": "script_1",
        "user": {"customer_id": "u1", "text": "我来"}, "agent": {"reply": "好"},
    }]}, ensure_ascii=False).encode()
    report_path.write_bytes(original)
    server = ThreadingHTTPServer(("127.0.0.1", 0), app.AgentRuntimeHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    headers = {"Authorization": "Bearer local-simulation-test-token", "Content-Type": "application/json"}
    try:
        with pytest.raises(HTTPError) as exc:
            urlopen(f"{base}/api/simulations/export?run_id={run_id}")
        assert exc.value.code == 401
        body = json.dumps({"run_id": run_id, "sequence": 1, "verdict": "uncertain", "note": "需核对局号"}).encode()
        request = Request(f"{base}/api/simulations/reviews", data=body, headers=headers)
        with urlopen(request) as response:
            assert json.load(response)["ok"] is True
        with urlopen(Request(f"{base}/api/simulations/export?run_id={run_id}&format=jsonl", headers=headers)) as response:
            assert 'attachment; filename=' in response.headers["Content-Disposition"]
            row = json.loads(response.read())
        assert row["agent"]["reply"] == "好"
        assert row["human_review"]["note"] == "需核对局号"
        assert row["simulation_run"]["llm_mode"] == "real"
        assert report_path.read_bytes() == original
        with pytest.raises(HTTPError) as exc:
            urlopen(Request(f"{base}/api/simulations/export?run_id=invalid", headers=headers))
        assert exc.value.code == 400
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_manual_badcase_is_recorded_through_tool_gateway(tmp_path) -> None:
    app = load_app_module()
    store = SQLiteAgentStore(tmp_path / "agent_runtime_manual_badcase.sqlite3")
    trace = InMemoryTraceRecorder()
    runtime = AgentRuntime(
        llm_client=StaticAgentClient(
            [
                app.json.dumps(
                    {
                        "goal": "测试回复",
                        "objective_status": "completed",
                        "reasoning_summary": "模型直接回复。",
                        "reply_to_user": "好的，我先帮你留意下。",
                        "tool_calls": [],
                        "needs_human": False,
                        "stop_reason": {
                            "can_stop": True,
                            "why": "测试场景模拟模型提前停止，后续由人工 badcase 入口归档。",
                            "pending_work": [],
                            "depends_on_tool_results": False,
                        },
                        "badcase": None,
                    },
                    ensure_ascii=False,
                )
            ]
        ),
        store=store,
        tool_gateway=ToolGateway(store=store, trace_recorder=trace),
        trace_recorder=trace,
    )
    result = runtime.handle_user_message(
        UserMessage(
            conversation_id="runtime_manual_badcase",
            sender_id="zhang",
            sender_name="张哥",
            text="组",
            message_id="msg_manual_badcase",
        ),
        trace_id="trace_manual_source",
    )

    response = app.record_manual_badcase(
        runtime,
        {
            "source_trace_id": result.trace_id,
            "audit_trace_id": "trace_manual_audit",
            "reason": "回复停在留意，没有继续规划",
            "expected": {"behavior": "应该继续规划或追问关键缺口"},
            "operator_id": "tester",
            "operator_name": "测试者",
        },
    )

    assert response["tool_result"]["called"] is True
    assert response["tool_result"]["allowed"] is True
    assert len(store.badcases) == 1
    badcase = store.badcases[0]
    assert badcase["reason"] == "回复停在留意，没有继续规划"
    assert badcase["input"]["message"]["text"] == "组"
    assert badcase["actual"]["reply"] == "好的，我先帮你留意下。"
    assert badcase["metadata"]["source_trace_id"] == "trace_manual_source"
    steps = [event.step for event in trace.get_trace("trace_manual_audit")]
    assert steps == [
        "manual_badcase_input",
        "tool_called",
        "tool_gateway_received",
        "tool_idempotency_checked",
        "tool_definition_checked",
        "tool_schema_checked",
        "tool_permission_checked",
        "tool_authorization_checked",
        "tool_idempotency_claimed",
        "tool_gateway_completed",
        "tool_result",
        "manual_badcase_recorded",
    ]


def test_app_defaults_to_main_trial_port(monkeypatch) -> None:
    monkeypatch.delenv("MAHJONG_AGENT_PORT", raising=False)

    app = load_app_module()

    assert app.PORT == 8790


def test_main_agent_app_entrypoint_exists_without_versioned_operator_name() -> None:
    text = MAIN_SCRIPT.read_text(encoding="utf-8")

    assert "from agent_runtime_app import MahjongAgentApplication" in text
    assert "MahjongAgentApplication.from_environment().run()" in text


def test_main_app_imports_stable_runtime_package() -> None:
    text = SCRIPT.read_text(encoding="utf-8")

    assert "from mahjong_agent_runtime import" in text
    assert "from mahjong_agent_v3 import" not in text
    assert "from mahjong_agent_v3.tracing" not in text


def test_app_uses_public_runtime_coordination_and_review_boundaries() -> None:
    app_pkg_dir = SCRIPT.parent.parent / "src" / "mahjong_agent_runtime" / "app"
    files = [SCRIPT, *sorted(app_pkg_dir.glob("*.py"))]
    text = "\n".join(path.read_text(encoding="utf-8") for path in files)

    assert "runtime.conversation_lock(" in text
    assert "runtime.action_processor.review_customer_visible_content(" in text
    assert "runtime._conversation_lock" not in text
    assert "runtime._conversation_locks" not in text
    assert "runtime._run_customer_visible_content_review" not in text


def test_application_settings_are_loaded_before_process_objects(monkeypatch, tmp_path) -> None:
    app = load_app_module()
    monkeypatch.setattr(app, "load_dotenv_defaults", lambda _path: None)
    monkeypatch.setenv("MAHJONG_AGENT_PORT", "9012")
    monkeypatch.setenv("MAHJONG_AGENT_DB_PATH", str(tmp_path / "configured.sqlite3"))

    settings = app.ApplicationSettings.from_environment()

    assert settings.host == "127.0.0.1"
    assert settings.port == 9012
    assert settings.database_path == tmp_path / "configured.sqlite3"


def test_invalid_numeric_application_settings_use_safe_defaults(monkeypatch) -> None:
    app = load_app_module()
    monkeypatch.setattr(app, "load_dotenv_defaults", lambda _path: None)
    monkeypatch.setenv("MAHJONG_AGENT_PORT", "not-a-number")
    monkeypatch.setenv("MAHJONG_AGENT_MAX_REQUEST_BYTES", "not-a-number")
    monkeypatch.setenv("MAHJONG_AGENT_MAX_CONCURRENT_REQUESTS", "not-a-number")
    monkeypatch.setenv("MAHJONG_AGENT_REQUESTS_PER_MINUTE", "not-a-number")

    settings = app.ApplicationSettings.from_environment()

    assert settings.port == 8790
    assert settings.max_request_bytes == 1024 * 1024
    assert settings.max_concurrent_requests == 8
    assert settings.requests_per_minute == 120


def test_main_reuses_an_explicitly_injected_runtime(monkeypatch) -> None:
    app = load_app_module()
    injected_runtime = object()
    calls: list[object] = []

    class Application:
        @classmethod
        def from_environment(cls, *, runtime=None):
            calls.append(runtime)
            return cls()

        def run(self) -> None:
            calls.append("run")

    monkeypatch.setattr(app, "MahjongAgentApplication", Application)
    app.RUNTIME = injected_runtime

    app.main()

    assert calls == [injected_runtime, "run"]


def test_mahjong_agent_application_owns_the_process_lifecycle() -> None:
    app = load_app_module()
    events: list[str] = []

    class Record:
        def to_dict(self) -> dict:
            return {"id": "maintenance"}

    class Store:
        def ensure_waiting_demand_expiration_task(self, **_kwargs):
            events.append("maintenance.initialize")
            return Record(), None

    class TraceRecorder:
        def record(self, *_args, **_kwargs) -> None:
            events.append("maintenance.trace")

    class Runtime:
        store = Store()
        trace_recorder = TraceRecorder()

    class Scheduler:
        def __init__(self, name: str) -> None:
            self.name = name

        def start(self) -> None:
            events.append(f"{self.name}.start")

        def stop(self) -> None:
            events.append(f"{self.name}.stop")

    class Server:
        def serve_forever(self) -> None:
            events.append("server.serve")

        def server_close(self) -> None:
            events.append("server.close")

    settings = app.ApplicationSettings(
        host="127.0.0.1",
        port=8790,
        database_path=Path("runtime.sqlite3"),
        trace_path=Path("trace.jsonl"),
        wechaty_raw_log_path=Path("wechaty.jsonl"),
        max_request_bytes=1024,
        max_concurrent_requests=2,
        requests_per_minute=10,
    )
    application = app.MahjongAgentApplication(
        settings=settings,
        runtime=Runtime(),
        input_scheduler=Scheduler("input"),
        scheduled_task_scheduler=Scheduler("scheduled"),
        server=Server(),
        agent_run_recovery_scheduler=Scheduler("recovery"),
    )

    assert app.RUNTIME is application.runtime
    assert app.INPUT_SCHEDULER is application.input_scheduler
    assert app.SCHEDULED_TASK_SCHEDULER is application.scheduled_task_scheduler
    assert app.AGENT_RUN_RECOVERY_SCHEDULER is application.agent_run_recovery_scheduler
    assert app.PORT == settings.port

    application.run()

    assert events == [
        "maintenance.initialize",
        "maintenance.trace",
        "input.start",
        "scheduled.start",
        "recovery.start",
        "server.serve",
        "input.stop",
        "scheduled.stop",
        "recovery.stop",
        "server.close",
    ]


def test_application_close_stops_serve_forever_from_another_thread() -> None:
    app = load_app_module()

    class Record:
        def to_dict(self) -> dict:
            return {}

    class Store:
        def ensure_waiting_demand_expiration_task(self, **_kwargs):
            return Record(), None

    class TraceRecorder:
        def record(self, *_args, **_kwargs) -> None:
            return None

    class Runtime:
        store = Store()
        trace_recorder = TraceRecorder()

    class Scheduler:
        def start(self) -> None:
            return None

        def stop(self) -> None:
            return None

    class BlockingServer:
        def __init__(self) -> None:
            self.started = threading.Event()
            self.shutdown_requested = threading.Event()
            self.closed = False

        def serve_forever(self) -> None:
            self.started.set()
            self.shutdown_requested.wait(timeout=2.0)

        def shutdown(self) -> None:
            self.shutdown_requested.set()

        def server_close(self) -> None:
            self.closed = True

    settings = app.ApplicationSettings(
        host="127.0.0.1",
        port=8790,
        database_path=Path("runtime.sqlite3"),
        trace_path=Path("trace.jsonl"),
        wechaty_raw_log_path=Path("wechaty.jsonl"),
        max_request_bytes=1024,
        max_concurrent_requests=2,
        requests_per_minute=10,
    )
    server = BlockingServer()
    application = app.MahjongAgentApplication(
        settings=settings,
        runtime=Runtime(),
        input_scheduler=Scheduler(),
        scheduled_task_scheduler=Scheduler(),
        server=server,
    )
    worker = threading.Thread(target=application.run)
    worker.start()
    assert server.started.wait(timeout=1.0)

    application.close()
    worker.join(timeout=1.0)

    assert not worker.is_alive()
    assert server.closed is True


def test_application_close_cannot_interleave_scheduler_startup() -> None:
    app = load_app_module()
    events: list[str] = []
    input_start_entered = threading.Event()
    release_input_start = threading.Event()
    server_stop_requested = threading.Event()
    close_returned = threading.Event()

    class Record:
        def to_dict(self) -> dict:
            return {}

    class Store:
        def ensure_waiting_demand_expiration_task(self, **_kwargs):
            events.append("maintenance")
            return Record(), None

    class TraceRecorder:
        def record(self, *_args, **_kwargs) -> None:
            return None

    class Runtime:
        store = Store()
        trace_recorder = TraceRecorder()

    class Scheduler:
        def __init__(self, name: str, *, block_start: bool = False) -> None:
            self.name = name
            self.block_start = block_start

        def start(self) -> None:
            events.append(f"{self.name}.start")
            if self.block_start:
                input_start_entered.set()
                assert release_input_start.wait(timeout=1.0)

        def stop(self) -> None:
            events.append(f"{self.name}.stop")

    class Server:
        def serve_forever(self) -> None:
            events.append("server.serve")
            server_stop_requested.wait(timeout=1.0)

        def shutdown(self) -> None:
            events.append("server.shutdown")
            server_stop_requested.set()

        def server_close(self) -> None:
            events.append("server.close")

    settings = app.ApplicationSettings(
        host="127.0.0.1",
        port=8790,
        database_path=Path("runtime.sqlite3"),
        trace_path=Path("trace.jsonl"),
        wechaty_raw_log_path=Path("wechaty.jsonl"),
        max_request_bytes=1024,
        max_concurrent_requests=2,
        requests_per_minute=10,
    )
    application = app.MahjongAgentApplication(
        settings=settings,
        runtime=Runtime(),
        input_scheduler=Scheduler("input", block_start=True),
        scheduled_task_scheduler=Scheduler("scheduled"),
        server=Server(),
    )
    runner = threading.Thread(target=application.run)
    closer = threading.Thread(target=lambda: (application.close(), close_returned.set()))
    runner.start()
    assert input_start_entered.wait(timeout=1.0)
    closer.start()
    assert not close_returned.wait(timeout=0.05)

    release_input_start.set()
    runner.join(timeout=1.0)
    closer.join(timeout=1.0)

    assert not runner.is_alive()
    assert not closer.is_alive()
    assert events.index("scheduled.start") < events.index("input.stop")
    assert events.index("scheduled.start") < events.index("scheduled.stop")
    assert events.count("server.close") == 1


def test_run_interrupt_before_serve_does_not_shutdown_an_unstarted_server(monkeypatch) -> None:
    app = load_app_module()

    class Record:
        def to_dict(self) -> dict:
            return {}

    class Store:
        def ensure_waiting_demand_expiration_task(self, **_kwargs):
            return Record(), None

    class TraceRecorder:
        def record(self, *_args, **_kwargs) -> None:
            return None

    class Runtime:
        store = Store()
        trace_recorder = TraceRecorder()

    class Scheduler:
        def start(self) -> None:
            return None

        def stop(self) -> None:
            return None

    class Server:
        serve_calls = 0
        shutdown_calls = 0
        close_calls = 0

        def serve_forever(self) -> None:
            self.serve_calls += 1

        def shutdown(self) -> None:
            self.shutdown_calls += 1

        def server_close(self) -> None:
            self.close_calls += 1

    settings = app.ApplicationSettings(
        host="127.0.0.1",
        port=8790,
        database_path=Path("runtime.sqlite3"),
        trace_path=Path("trace.jsonl"),
        wechaty_raw_log_path=Path("wechaty.jsonl"),
        max_request_bytes=1024,
        max_concurrent_requests=2,
        requests_per_minute=10,
    )
    server = Server()
    application = app.MahjongAgentApplication(
        settings=settings,
        runtime=Runtime(),
        input_scheduler=Scheduler(),
        scheduled_task_scheduler=Scheduler(),
        server=server,
    )
    real_print = print
    interrupted = False

    def interrupt_first_print(*args, **kwargs) -> None:
        nonlocal interrupted
        if not interrupted:
            interrupted = True
            raise KeyboardInterrupt
        real_print(*args, **kwargs)

    monkeypatch.setattr("builtins.print", interrupt_first_print)

    application.run()

    assert server.serve_calls == 0
    assert server.shutdown_calls == 0
    assert server.close_calls == 1


def test_rejected_second_run_does_not_close_the_active_run() -> None:
    app = load_app_module()

    class Record:
        def to_dict(self) -> dict:
            return {}

    class Store:
        def ensure_waiting_demand_expiration_task(self, **_kwargs):
            return Record(), None

    class TraceRecorder:
        def record(self, *_args, **_kwargs) -> None:
            return None

    class Runtime:
        store = Store()
        trace_recorder = TraceRecorder()

    class Scheduler:
        def start(self) -> None:
            return None

        def stop(self) -> None:
            return None

    class Server:
        def __init__(self) -> None:
            self.started = threading.Event()
            self.stop_requested = threading.Event()
            self.shutdown_calls = 0

        def serve_forever(self) -> None:
            self.started.set()
            self.stop_requested.wait(timeout=2.0)

        def shutdown(self) -> None:
            self.shutdown_calls += 1
            self.stop_requested.set()

        def server_close(self) -> None:
            return None

    settings = app.ApplicationSettings(
        host="127.0.0.1",
        port=8790,
        database_path=Path("runtime.sqlite3"),
        trace_path=Path("trace.jsonl"),
        wechaty_raw_log_path=Path("wechaty.jsonl"),
        max_request_bytes=1024,
        max_concurrent_requests=2,
        requests_per_minute=10,
    )
    server = Server()
    application = app.MahjongAgentApplication(
        settings=settings,
        runtime=Runtime(),
        input_scheduler=Scheduler(),
        scheduled_task_scheduler=Scheduler(),
        server=server,
    )
    first_run = threading.Thread(target=application.run)
    first_run.start()
    assert server.started.wait(timeout=1.0)

    with pytest.raises(RuntimeError, match="cannot run from running"):
        application.run()

    assert first_run.is_alive()
    assert server.shutdown_calls == 0

    application.close()
    first_run.join(timeout=1.0)
    assert not first_run.is_alive()
    assert server.shutdown_calls == 1


def test_external_close_and_pre_serve_interrupt_do_not_deadlock(monkeypatch) -> None:
    app = load_app_module()
    print_entered = threading.Event()
    release_print = threading.Event()

    class Record:
        def to_dict(self) -> dict:
            return {}

    class Store:
        def ensure_waiting_demand_expiration_task(self, **_kwargs):
            return Record(), None

    class TraceRecorder:
        def record(self, *_args, **_kwargs) -> None:
            return None

    class Runtime:
        store = Store()
        trace_recorder = TraceRecorder()

    class Scheduler:
        def start(self) -> None:
            return None

        def stop(self) -> None:
            return None

    class Server:
        serve_calls = 0
        shutdown_calls = 0

        def serve_forever(self) -> None:
            self.serve_calls += 1

        def shutdown(self) -> None:
            self.shutdown_calls += 1

        def server_close(self) -> None:
            return None

    settings = app.ApplicationSettings(
        host="127.0.0.1",
        port=8790,
        database_path=Path("runtime.sqlite3"),
        trace_path=Path("trace.jsonl"),
        wechaty_raw_log_path=Path("wechaty.jsonl"),
        max_request_bytes=1024,
        max_concurrent_requests=2,
        requests_per_minute=10,
    )
    server = Server()
    application = app.MahjongAgentApplication(
        settings=settings,
        runtime=Runtime(),
        input_scheduler=Scheduler(),
        scheduled_task_scheduler=Scheduler(),
        server=server,
    )
    real_print = print
    interrupted = False

    def blocking_interrupt(*args, **kwargs) -> None:
        nonlocal interrupted
        if not interrupted:
            interrupted = True
            print_entered.set()
            assert release_print.wait(timeout=1.0)
            raise KeyboardInterrupt
        real_print(*args, **kwargs)

    monkeypatch.setattr("builtins.print", blocking_interrupt)
    runner = threading.Thread(target=application.run)
    runner.start()
    assert print_entered.wait(timeout=1.0)

    closer = threading.Thread(target=application.close)
    closer.start()
    closer.join(timeout=1.0)
    release_print.set()
    runner.join(timeout=1.0)

    assert not runner.is_alive()
    assert not closer.is_alive()
    assert server.serve_calls == 0
    assert server.shutdown_calls == 0


def test_direct_start_failure_rolls_back_started_workers() -> None:
    app = load_app_module()
    events: list[str] = []

    class Record:
        def to_dict(self) -> dict:
            return {}

    class Store:
        def ensure_waiting_demand_expiration_task(self, **_kwargs):
            return Record(), None

    class TraceRecorder:
        def record(self, *_args, **_kwargs) -> None:
            return None

    class Runtime:
        store = Store()
        trace_recorder = TraceRecorder()

    class Scheduler:
        def __init__(self, name: str, *, fail: bool = False) -> None:
            self.name = name
            self.fail = fail

        def start(self) -> None:
            events.append(f"{self.name}.start")
            if self.fail:
                raise RuntimeError("scheduler failed")

        def stop(self) -> None:
            events.append(f"{self.name}.stop")

    class Server:
        def server_close(self) -> None:
            events.append("server.close")

    settings = app.ApplicationSettings(
        host="127.0.0.1",
        port=8790,
        database_path=Path("runtime.sqlite3"),
        trace_path=Path("trace.jsonl"),
        wechaty_raw_log_path=Path("wechaty.jsonl"),
        max_request_bytes=1024,
        max_concurrent_requests=2,
        requests_per_minute=10,
    )
    application = app.MahjongAgentApplication(
        settings=settings,
        runtime=Runtime(),
        input_scheduler=Scheduler("input"),
        scheduled_task_scheduler=Scheduler("scheduled", fail=True),
        server=Server(),
    )

    with pytest.raises(RuntimeError, match="scheduler failed"):
        application.start()

    assert events == [
        "input.start",
        "scheduled.start",
        "input.stop",
        "scheduled.stop",
        "server.close",
    ]


def test_rejected_second_start_does_not_close_the_started_application() -> None:
    app = load_app_module()
    events: list[str] = []

    class Record:
        def to_dict(self) -> dict:
            return {}

    class Store:
        def ensure_waiting_demand_expiration_task(self, **_kwargs):
            return Record(), None

    class TraceRecorder:
        def record(self, *_args, **_kwargs) -> None:
            return None

    class Runtime:
        store = Store()
        trace_recorder = TraceRecorder()

    class Scheduler:
        def __init__(self, name: str) -> None:
            self.name = name

        def start(self) -> None:
            events.append(f"{self.name}.start")

        def stop(self) -> None:
            events.append(f"{self.name}.stop")

    class Server:
        def server_close(self) -> None:
            events.append("server.close")

    settings = app.ApplicationSettings(
        host="127.0.0.1",
        port=8790,
        database_path=Path("runtime.sqlite3"),
        trace_path=Path("trace.jsonl"),
        wechaty_raw_log_path=Path("wechaty.jsonl"),
        max_request_bytes=1024,
        max_concurrent_requests=2,
        requests_per_minute=10,
    )
    application = app.MahjongAgentApplication(
        settings=settings,
        runtime=Runtime(),
        input_scheduler=Scheduler("input"),
        scheduled_task_scheduler=Scheduler("scheduled"),
        server=Server(),
    )
    application.start()

    with pytest.raises(RuntimeError, match="cannot start from started"):
        application.start()

    assert events == ["input.start", "scheduled.start"]

    application.close()
    assert events == [
        "input.start",
        "scheduled.start",
        "input.stop",
        "scheduled.stop",
        "server.close",
    ]


def test_operator_console_exposes_test_observability_page() -> None:
    app = load_app_module()

    page = app.test_observability_html()
    manifest_text = app.developer_html()

    assert "测试与回放" in page
    assert "重跑确定性并发测试" in page
    assert "调用真实 DeepSeek 回放" in page
    assert "record_candidate_reply" in page
    assert "/api/test-observability/run" in page
    assert 'href="/tests"' in manifest_text and 'href="/developer"' in page


def test_operator_console_exposes_simulation_observability_page() -> None:
    app = load_app_module()

    page = app.simulation_dashboard_html()
    manifest_text = app.developer_html()

    assert "模拟聊天室 · 对话审阅" in page
    assert "/api/simulations" in page
    assert "业务对话" in page
    assert "闲聊插入" in page
    assert "回到业务" in page
    assert "模拟消息从哪里来" in page
    assert "Agent 实际执行" in page
    assert "导出完整对话 MD" in page
    assert "模型识别尚未独立验收" in page
    assert 'href="/simulation"' in manifest_text and 'href="/developer"' in page


def test_observability_runner_rejects_non_allowlisted_commands() -> None:
    app = load_app_module()

    try:
        app.run_fixed_suite("rm -rf /")
    except ValueError as exc:
        assert "unsupported test suite" in str(exc)
    else:
        raise AssertionError("arbitrary commands must not reach the test runner")


def test_main_app_does_not_expose_legacy_trial_defaults() -> None:
    app = load_app_module()
    owner, developer = app.index_html(), app.developer_html()
    assert "boss_trial" not in owner and "boss_trial" not in developer
    assert "runtime_trial" not in owner and "runtime_trial" in developer


def test_api_message_builder_requires_explicit_sender_identity() -> None:
    app = load_app_module()

    message, missing_fields = app.build_api_user_message({"text": "现在有人吗"})

    assert message is None
    assert missing_fields == ["conversation_id", "sender_id", "sender_name"]


def test_api_message_builder_preserves_explicit_identity_and_quote() -> None:
    app = load_app_module()

    message, missing_fields = app.build_api_user_message(
        {
            "conversation_id": "runtime_trial",
            "sender_id": "wang02",
            "sender_name": "王哥",
            "text": "可以",
            "quoted_message": {
                "message_id": "wechat_msg_001",
                "text": "七点三缺一，打吗？",
                "business_ref_type": "outbound_message_draft",
                "business_ref_id": "draft_001",
            },
        }
    )

    assert missing_fields == []
    assert message is not None
    assert message.conversation_id == "runtime_trial"
    assert message.sender_id == "wang02"
    assert message.sender_name == "王哥"
    assert message.text == "可以"
    assert message.quoted_message is not None
    assert message.quoted_message.message_id == "wechat_msg_001"
    assert message.quoted_message.business_ref_type == "outbound_message_draft"
    assert message.quoted_message.business_ref_id == "draft_001"


def test_runtime_manifest_identifies_current_main_chain(tmp_path) -> None:
    app = load_app_module()
    store = SQLiteAgentStore(tmp_path / "agent_runtime_manifest.sqlite3")
    trace = InMemoryTraceRecorder()
    runtime = AgentRuntime(
        llm_client=StaticAgentClient([]),
        store=store,
        tool_gateway=ToolGateway(store=store, trace_recorder=trace),
        trace_recorder=trace,
    )

    manifest = app.runtime_manifest(runtime)

    assert manifest["runtime"] == "mahjong_agent_runtime"
    assert manifest["main_chain"] == "agent_runtime"
    assert manifest["implementation_package"] == "mahjong_agent_runtime"
    assert "compatibility_packages" not in manifest
    assert manifest["legacy_reference_only"] is True
    assert manifest["legacy_entrypoints"]["legacy_analyze_endpoint"] == "not_exposed"
    assert manifest["legacy_entrypoints"]["default_runtime_entrypoint"] == "scripts/run_agent_app.py"
    assert "/api/message" in manifest["endpoints"]["message"]
    assert "legacy_endpoint_aliases" not in manifest
    assert "search_current_games" in manifest["available_tools"]
    assert "update_context_checkpoint" in manifest["available_tools"]
    assert manifest["runtime_config"]["progress_monitor"] == {
        "repeated_observation_limit": 2,
        "consecutive_no_progress_limit": 2,
        "max_replan_attempts": 1,
        "max_cycle_period": 3,
    }
    assert "/api/reset-state" in manifest["endpoints"]["reset_state"]
    assert "/api/analyze" not in app.json.dumps(manifest, ensure_ascii=False)


def test_operator_reset_state_clears_runtime_state_but_preserves_assets(tmp_path) -> None:
    app = load_app_module()
    store = SQLiteAgentStore(tmp_path / "agent_runtime_reset.sqlite3")
    trace = InMemoryTraceRecorder()
    runtime = AgentRuntime(
        llm_client=StaticAgentClient(
            [
                app.json.dumps(
                    {
                        "goal": "测试回复",
                        "objective_status": "completed",
                        "reasoning_summary": "模型直接回复。",
                        "reply_to_user": "收到。",
                        "tool_calls": [],
                        "needs_human": False,
                        "stop_reason": {
                            "can_stop": True,
                            "why": "测试场景模拟模型回复。",
                            "pending_work": [],
                            "depends_on_tool_results": False,
                        },
                        "badcase": None,
                    },
                    ensure_ascii=False,
                )
            ]
        ),
        store=store,
        tool_gateway=ToolGateway(store=store, trace_recorder=trace),
        trace_recorder=trace,
    )
    store.upsert_customer(CustomerProfile(customer_id="zhang", display_name="张哥"))
    runtime.handle_user_message(
        UserMessage(
            conversation_id="reset_conversation",
            sender_id="zhang",
            sender_name="张哥",
            text="帮我组一个",
            message_id="msg_reset_001",
        ),
        trace_id="trace_before_reset",
    )
    game, _ = store.create_game(conversation_id="reset_conversation", requirement={"game_type": "hangzhou_mahjong"}, trace_id="trace_before_reset", known_players=[{"customer_id": "zhang", "display_name": "张哥"}], registered_by_customer_id="zhang")
    store.create_invite_drafts(
        game_id=game.game_id,
        invitations=[{"customer_id": "ran", "display_name": "冉姐", "message_text": "冉姐，打吗？"}],
        trace_id="trace_before_reset",
    )
    store.upsert_conversation_checkpoint(
        conversation_id="reset_conversation",
        summary="用户正在组局",
        facts={"stake": "1"},
        open_questions=[],
        trace_id="trace_before_reset",
    )
    store.remember_result("tool_key", ToolResult(name="search_current_games", called=True, allowed=True))
    store.record_badcase({"reason": "保留样本"}, trace_id="trace_before_reset", conversation_id="reset_conversation")

    response = app.reset_runtime_state(runtime, {"trace_id": "trace_reset_operator"})

    assert response["deleted"]["games"] == 1
    assert response["deleted"]["invite_drafts"] == 1
    assert response["deleted"]["conversation_turns"] > 0
    assert response["deleted"]["conversation_checkpoints"] == 1
    assert response["deleted"]["idempotency_ledger"] > 0
    assert response["deleted"]["message_results"] == 1
    assert response["deleted"]["customers"] == 0
    assert response["deleted"]["badcases"] == 0
    assert store.games == {}
    assert store.invite_drafts == {}
    assert store.conversation_checkpoints == {}
    assert store.idempotent_result("tool_key") is None
    assert len(store.customers) == 1
    assert len(store.badcases) == 1
    steps = [event.step for event in trace.get_trace("trace_reset_operator")]
    assert steps == ["operator_reset_state_requested", "operator_reset_state_completed"]


def test_developer_html_has_reset_state_button() -> None:
    app = load_app_module()
    html = app.developer_html()

    assert "清空状态和记忆" in html
    assert "/api/reset-state" in html
    assert "客户画像、badcase/eval 和日志" in html


def test_log_tail_exposes_trace_log_path(tmp_path, monkeypatch) -> None:
    app = load_app_module()
    trace_path = tmp_path / "agent_runtime_trace.log"
    trace_path.write_text("line1\nline2\nline3\n", encoding="utf-8")
    monkeypatch.setattr(app, "TRACE_PATH", trace_path)

    assert app.tail_trace_log(2) == ["line2", "line3"]


def _manual_invite_runtime(store):
    trace = InMemoryTraceRecorder()
    return AgentRuntime(
        llm_client=StaticAgentClient([]),
        store=store,
        tool_gateway=ToolGateway(store=store, trace_recorder=trace),
        trace_recorder=trace,
    )


def _seed_manual_invite(store, *, requirement=None, known_players=None, text="0.5无烟，打吗？"):
    game, _ = store.create_game(conversation_id="invite_delivery_conversation", requirement={"game_type": "hangzhou_mahjong", "start_time_kind": "asap_when_full", **(requirement or {})}, trace_id="trace_invite_delivery_setup", known_players=[{"customer_id": "customer_a", "display_name": "客户A"}, *(known_players if known_players is not None else [])], registered_by_customer_id="customer_a")
    drafts, _ = store.create_invite_drafts(
        game_id=game.game_id,
        invitations=[
            {
                "customer_id": "customer_b",
                "display_name": "客户B",
                "message_text": text,
                "metadata": {"content_review_approved": True, "content_review_trace_id": "trace_review"},
            }
        ],
        trace_id="trace_invite_delivery_setup",
    )
    return game, drafts[0]


def test_manual_invite_send_blocks_historical_draft_with_vacancy(tmp_path, monkeypatch) -> None:
    """即便旧草稿有模型审查凭证，审批出口也不对候选发送缺口。"""
    app = load_app_module()
    store = SQLiteAgentStore(tmp_path / "invite_delivery.sqlite3")
    _, draft = _seed_manual_invite(store, text="今晚8点杭麻，1块，无烟，3小时，三缺一，来吗？")

    def no_bridge(*args, **kwargs):
        pytest.fail("不应连接外发端")

    monkeypatch.setattr(app, "request_local_json", no_bridge)
    with pytest.raises(ValueError, match="seat_count.candidate_invite_disclosure"):
        app.handle_invite_draft_action(_manual_invite_runtime(store), {"draft_id": draft.draft_id, "action": "approve_send"})
    assert store.invite_drafts[draft.draft_id].status.value == "pending_approval"


def test_human_approved_invite_is_sent_once_and_persisted(tmp_path, monkeypatch) -> None:
    app = load_app_module()
    path = tmp_path / "invite_delivery.sqlite3"
    store = SQLiteAgentStore(path)
    runtime = _manual_invite_runtime(store)
    _, draft = _seed_manual_invite(store)
    calls: list[tuple[str, dict | None]] = []

    def fake_request(path: str, *, payload=None, timeout_seconds=3.0):
        calls.append((path, payload))
        if path == "/health":
            return {"send_channel_enabled": True}
        return {"ok": True, "contact_id": payload["to"], "text": payload["text"], "message_id": "proof-1"}

    monkeypatch.setattr(app, "request_local_json", fake_request)
    first = app.handle_invite_draft_action(
        runtime,
        {"draft_id": draft.draft_id, "action": "approve_send", "trace_id": "trace_human_approve"},
    )
    second = app.handle_invite_draft_action(
        _manual_invite_runtime(SQLiteAgentStore(path)),
        {"draft_id": draft.draft_id, "action": "approve_send", "trace_id": "trace_human_retry"},
    )

    assert first["sent"] is True
    assert second["deduplicated"] is True
    saved = store.invite_drafts[draft.draft_id]
    assert saved.status.value == "sent" and saved.metadata["manual_delivery_receipt"] == "proof-1"
    assert [path for path, _ in calls] == ["/health", "/send"]
    assert calls[1][1]["business_ref_id"] == draft.draft_id
    assert calls[1][1]["exact_target"] is True and calls[1][1]["to"] == draft.customer_id


@pytest.mark.parametrize("backend", ["sqlite", "memory"])
@pytest.mark.parametrize("phase, reason", [
    ("ready", "invite_game_not_recruiting"), ("playing", "invite_game_not_recruiting"),
    ("finished", "invite_game_not_recruiting"), ("cancelled", "invite_game_not_recruiting"),
    ("recipient_seated", "invite_not_pending_approval"), ("terms_changed", "invite_terms_or_source_changed"),
    ("duration_changed", "invite_terms_or_source_changed"), ("duration_cap_changed", "invite_terms_or_source_changed"),
])
def test_manual_invite_rechecks_game_scope_before_showing_or_sending(tmp_path, monkeypatch, backend, phase, reason):
    from datetime import datetime, timedelta

    from mahjong_agent_runtime.models import DEFAULT_TZ, using_clock

    app = load_app_module()
    store = SQLiteAgentStore(tmp_path / "stale_invites.sqlite3") if backend == "sqlite" else InMemoryAgentStore()
    runtime = _manual_invite_runtime(store)
    start = datetime(2031, 4, 10, 19, tzinfo=DEFAULT_TZ)
    at = start - timedelta(hours=1)
    monkeypatch.setattr(app, "request_local_json", lambda *_args, **_kwargs: pytest.fail("stale invite reached bridge"))
    with using_clock(lambda: at):
        game, draft = _seed_manual_invite(store, requirement={
            "start_time_kind": "scheduled", "planned_start_at": start.isoformat(), "duration_kind": "fixed",
            "duration_hours": 4, "max_duration_hours": 6, "base_stake": 1,
        }, text="七点杭麻1块，打4小时，打吗？")
        assert [item["draft_id"] for item in app.console_state_payload(runtime)["invite_drafts"]] == [draft.draft_id]
        if phase == "cancelled":
            store.update_game_status(game_id=game.game_id, status="cancelled", reason="owner_cancelled", trace_id="cancel")
        elif phase in {"terms_changed", "duration_changed", "duration_cap_changed"}:
            patch = {"terms_changed": {"base_stake": 2}, "duration_changed": {"duration_hours": 2},
                     "duration_cap_changed": {"max_duration_hours": 5}}[phase]
            store.update_game_requirement(game_id=game.game_id, requirement_patch=patch,
                                          reason="owner_updated_terms", trace_id="changed_terms")
        else:
            guests = [draft.customer_id] if phase == "recipient_seated" else ["customer_c", "customer_d", "customer_e"]
            for guest in guests:
                store.join_game(game_id=game.game_id, customer_id=guest, display_name=guest, trace_id="seat")
            if phase == "recipient_seated":
                assert store.require_game(game.game_id).remaining_seats() == 2
                assert store.invite_drafts[draft.draft_id].status.value == "confirmed"
            if phase in {"playing", "finished"}:
                store.configure_rooms(["east"])
                at = start
                game, _ = store.start_game_play(game.game_id, attendee_ids=[game.primary_participant().customer_id, *guests],
                                                room_id="east", at=at, trace_id="start")
            if phase == "finished":
                at = start + timedelta(hours=4)
                store.finish_game_play(game.game_id, at=at, trace_id="finish")

        original = store.invite_drafts[draft.draft_id].to_dict()
        assert app.console_state_payload(runtime)["invite_drafts"] == []
        with pytest.raises(ValueError, match=reason):
            app.handle_invite_draft_action(runtime, {"draft_id": draft.draft_id, "action": "approve_send"})
        assert store.invite_drafts[draft.draft_id].to_dict() == original


def test_manual_invite_claim_rechecks_after_preflight_and_blocks_parallel_approval(tmp_path, monkeypatch):
    app = load_app_module()
    path = tmp_path / "parallel_invites.sqlite3"
    store = SQLiteAgentStore(path)
    other = _manual_invite_runtime(SQLiteAgentStore(path))
    runtime = _manual_invite_runtime(store)
    game, draft = _seed_manual_invite(store)
    action = {"draft_id": draft.draft_id, "action": "approve_send"}

    def send_with_parallel_attempt(path, *, payload=None, timeout_seconds=3.0):
        if path == "/health":
            return {"send_channel_enabled": True}
        with pytest.raises(ValueError, match="invite_delivery_requires_reconciliation"):
            app.handle_invite_draft_action(other, action)
        with pytest.raises(ValueError, match="invite_delivery_requires_reconciliation"):
            app.handle_invite_draft_action(other, {**action, "action": "reject"})
        console = app.console_state_payload(other)
        assert console["invite_drafts"][0]["status"] == "delivery_reconciliation_required"
        assert console["summary"]["pending_invites"] == 0
        return {"ok": True, "contact_id": payload["to"], "text": payload["text"], "message_id": "atomic-proof"}

    monkeypatch.setattr(app, "request_local_json", send_with_parallel_attempt)
    assert app.handle_invite_draft_action(runtime, action)["sent"]
    store.update_game_status(game_id=game.game_id, status="cancelled", reason="new_test_game", trace_id="reset_case")
    game, draft = _seed_manual_invite(store)

    def cancel_during_preflight(path, *, payload=None, timeout_seconds=3.0):
        assert path == "/health"
        other.store.update_game_status(game_id=game.game_id, status="cancelled", reason="owner_cancelled", trace_id="cancel")
        return {"send_channel_enabled": True}

    monkeypatch.setattr(app, "request_local_json", cancel_during_preflight)
    with pytest.raises(ValueError, match="invite_game_not_recruiting"):
        app.handle_invite_draft_action(runtime, {**action, "draft_id": draft.draft_id})


@pytest.mark.parametrize("outcome", ["timeout", "ambiguous", "wrong_contact", "not_sent"])
def test_manual_invite_requires_a_matching_receipt_and_preserves_uncertainty(tmp_path, monkeypatch, outcome):
    app = load_app_module()
    path = tmp_path / "invite_receipt.sqlite3"
    store = SQLiteAgentStore(path)
    runtime = _manual_invite_runtime(store)
    game, draft = _seed_manual_invite(store)
    action = {"draft_id": draft.draft_id, "action": "approve_send"}
    calls = []

    def fake_bridge(path, *, payload=None, timeout_seconds=3.0):
        calls.append(path)
        if path == "/health":
            return {"send_channel_enabled": True, "adapter": "agent-wechat"}
        if outcome == "timeout":
            raise TimeoutError("test timeout")
        if outcome == "ambiguous":
            return {"ok": True, "thread_id": draft.customer_id, "state": "accepted"}
        if outcome == "wrong_contact":
            return {"ok": True, "thread_id": "not_the_candidate", "state": "accepted", "message_id": "other-proof"}
        return {"ok": False, "thread_id": draft.customer_id, "state": "cancelled"}

    monkeypatch.setattr(app, "request_local_json", fake_bridge)
    with pytest.raises(RuntimeError, match="未发送" if outcome == "not_sent" else "结果待核对"):
        app.handle_invite_draft_action(runtime, action)
    reopened = _manual_invite_runtime(SQLiteAgentStore(path))
    saved = reopened.store.invite_drafts[draft.draft_id]
    assert saved.status.value == "pending_approval" and "manual_delivery_receipt" not in saved.metadata
    if outcome == "not_sent":
        assert app.console_state_payload(reopened)["invite_drafts"][0]["draft_id"] == draft.draft_id
    else:
        reopened.store.update_game_status(game_id=game.game_id, status="cancelled", reason="owner_cancelled", trace_id="close")
        console = app.console_state_payload(reopened)
        assert console["summary"]["pending_invites"] == 0
        item, = console["invite_drafts"]
        assert item["draft_id"] == draft.draft_id and item["status"] == "delivery_reconciliation_required"
        assert item["message_text"] == draft.message_text
        assert "manual_delivery_claim" not in item["metadata"]
        with pytest.raises(ValueError, match="invite_delivery_requires_reconciliation"):
            app.handle_invite_draft_action(reopened, action)
    assert calls == ["/health", "/send"]


def test_manual_invite_does_not_offer_an_existing_member_another_seat(monkeypatch):
    app = load_app_module()
    store = InMemoryAgentStore()
    runtime = _manual_invite_runtime(store)
    game, draft = _seed_manual_invite(store, known_players=[{"customer_id": "customer_b", "display_name": "客户B"}])
    assert store.require_game(game.game_id).remaining_seats() == 2
    assert draft.status.value == "pending_approval"
    monkeypatch.setattr(app, "request_local_json", lambda *_args, **_kwargs: pytest.fail("seated candidate reached bridge"))
    assert app.console_state_payload(runtime)["invite_drafts"] == []
    with pytest.raises(ValueError, match="invite_recipient_already_seated"):
        app.handle_invite_draft_action(runtime, {"draft_id": draft.draft_id, "action": "approve_send"})


def test_native_manual_invite_never_reuses_another_drafts_send_receipt(monkeypatch):
    app = load_app_module()
    store = InMemoryAgentStore()
    runtime = _manual_invite_runtime(store)
    receipts = {}

    def fake_native(path, *, payload=None, timeout_seconds=3.0):
        if path == "/health":
            return {"send_channel_enabled": True, "adapter": "agent-wechat"}
        receipt = receipts.setdefault(payload["source_trace_id"], f"proof-for:{payload['draft_id']}")
        return {"ok": True, "state": "accepted", "thread_id": payload["to"], "message_id": receipt}

    monkeypatch.setattr(app, "request_local_json", fake_native)
    for _ in range(2):
        game, draft = _seed_manual_invite(store)
        result = app.handle_invite_draft_action(
            runtime, {"draft_id": draft.draft_id, "action": "approve_send", "trace_id": "same_operator_trace"},
        )
        assert result["sent"] is True and result["bridge_response"]["message_id"] == f"proof-for:{draft.draft_id}"
        store.update_game_status(game_id=game.game_id, status="cancelled", reason="next_game", trace_id="cancel")
    assert len(receipts) == 2


@pytest.mark.parametrize("start_kind, offset, can_send", [
    ("scheduled", -1, True), ("scheduled", 0, True), ("scheduled", 1, False), ("asap_when_full", 1, True),
])
def test_manual_invite_respects_exact_fixed_start_boundary(tmp_path, monkeypatch, start_kind, offset, can_send):
    from datetime import datetime, timedelta

    from mahjong_agent_runtime.models import DEFAULT_TZ, using_clock

    app = load_app_module()
    runtime = _manual_invite_runtime(SQLiteAgentStore(tmp_path / "manual_start.sqlite3"))
    start = datetime(2031, 4, 10, 19, tzinfo=DEFAULT_TZ)
    requirement = {"start_time_kind": start_kind, "duration_hours": 2}
    if start_kind == "scheduled":
        requirement["planned_start_at"] = start.isoformat()
    with using_clock(lambda: start - timedelta(minutes=45)):
        game, draft = _seed_manual_invite(runtime.store, requirement=requirement, text="杭麻，打2小时，打吗？")
    calls = []

    def fake_bridge(path, *, payload=None, timeout_seconds=3.0):
        calls.append(path)
        if path == "/health":
            return {"send_channel_enabled": True}
        return {"ok": True, "contact_id": payload["to"], "text": payload["text"], "message_id": "before-start-proof"}

    monkeypatch.setattr(app, "request_local_json", fake_bridge)
    action = {"draft_id": draft.draft_id, "action": "approve_send"}
    with using_clock(lambda: start + timedelta(microseconds=offset)):
        assert bool(app.console_state_payload(runtime)["invite_drafts"]) is can_send
        assert runtime.store.require_game(game.game_id).remaining_seats() == 3
        if can_send:
            assert app.handle_invite_draft_action(runtime, action)["sent"]
        else:
            with pytest.raises(ValueError, match="invite_planned_start_passed"):
                app.handle_invite_draft_action(runtime, action)
    assert calls == (["/health", "/send"] if can_send else [])


def test_agent_wechat_raw_endpoint_records_its_own_channel(local_agent_http, monkeypatch) -> None:
    from urllib.request import Request, urlopen

    context = local_agent_http
    monkeypatch.delenv("MAHJONG_AGENT_WECHAT_ROUTE_SCOPE", raising=False)
    monkeypatch.delenv("MAHJONG_WECHATY_ROUTE_SCOPE", raising=False)
    monkeypatch.delenv("MAHJONG_WECHATY_AUTO_ROUTE_TO_AGENT", raising=False)
    payload = {
        "conversation_id": "wechaty:contact:wxid_agent_wechat",
        "sender_id": "wxid_agent_wechat",
        "sender_name": "阿强",
        "message_id": "agent_wechat_raw_001",
        "text": "原始消息证据",
        "self_message": True,
        "message_type": 7,
    }
    body = context.app.json.dumps(payload, ensure_ascii=False).encode()
    endpoint = f"{context.base}/api/channels/agent-wechat/raw"
    with urlopen(Request(endpoint, data=body, headers=context.headers), timeout=5) as response:
        received = context.app.json.load(response)
    assert received["ok"] is True
    assert received["channel"] == "agent-wechat"
    assert received["route_result"]["audit"]["channel"] == "agent-wechat"
    assert received["route_result"]["audit"]["route_scope"] == "incoming_only"
    assert received["route_result"]["audit"]["reason"] == "self_message_in_incoming_only_scope"
    # 原始证据必须落在 agent-wechat 自己的日志里，不能混进 wechaty 证据文件。
    assert context.app.json.loads(
        context.app.AGENT_WECHAT_RAW_LOG_PATH.read_text()
    ) == received["record"]
    assert not context.app.WECHATY_RAW_LOG_PATH.exists()

    persisted = SQLiteAgentStore(context.store_path).list_channel_observations(
        channel="agent-wechat"
    )
    assert len(persisted) == 1
    # 会话命名空间与原生微信一致，观察记录保留真实通道。
    assert persisted[0]["conversation_id"].startswith("wechaty:contact:")
    assert persisted[0]["channel"] == "agent-wechat"
    assert persisted[0]["route_mode"] == "filtered"
    assert context.runtime.store.list_channel_observations(channel="wechaty") == []

    with urlopen(Request(f"{endpoint}?limit=10", headers=context.headers), timeout=5) as response:
        history = context.app.json.load(response)
    assert history["channel"] == "agent-wechat"
    assert history["records"] == [received["record"]]
    with urlopen(
        Request(f"{context.base}/api/channels/agent-wechat/observations", headers=context.headers),
        timeout=5,
    ) as response:
        observations = context.app.json.load(response)
    assert observations["channel"] == "agent-wechat"
    assert observations["count"] == 1
    assert context.client.calls == []


def test_agent_wechat_contact_policy_only_routes_authorized_private_messages(
    local_agent_http, tmp_path, monkeypatch,
) -> None:
    """只观察与未分配私聊须留存真实入站证据，且不能进入 Agent 上下文和出站。"""
    import json
    from urllib.request import Request, urlopen

    context = local_agent_http
    policy = tmp_path / "contact_permissions.local.json"
    policy.write_text(json.dumps({
        "account_id": "fixture-account",
        "managed_direct": True,
        "recipients": [
            {"thread_id": "wxid_allowed", "label": "已授权"},
            {"thread_id": "wxid_manual", "label": "仅手动", "managed": False, "auto_reply": False},
        ],
        "managed_only": [
            {"thread_id": "wxid_managed", "label": "仅托管", "aliases": ["wxid_managed_alias"]},
            {"thread_id": "wxid_observed", "label": "已撤回托管"},
            {"thread_id": "wxid_manual", "label": "只允许手动发送"},
        ],
        "observed": [{"thread_id": "wxid_observed", "label": "仅观察"}],
    }), encoding="utf-8")
    monkeypatch.setenv("MAHJONG_AGENT_WECHAT_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("MAHJONG_AGENT_WECHAT_ACCOUNT", "fixture-account")
    monkeypatch.delenv("MAHJONG_AGENT_WECHAT_OUTBOUND_ALLOWLIST_PATH", raising=False)
    monkeypatch.setenv("MAHJONG_AGENT_WECHAT_ROUTE_SCOPE", "incoming_only")
    monkeypatch.setenv("MAHJONG_AGENT_WECHAT_INPUT_AGGREGATION_ENABLED", "false")
    monkeypatch.setenv("MAHJONG_WECHATY_INPUT_GATE_ENABLED", "false")

    def post(thread_id, message_id, *, self_message=False, account_id="fixture-account", conversation_id=None):
        payload = {
            "conversation_id": conversation_id or f"wechaty:contact:{thread_id}",
            "message_id": message_id, "source_message_id": message_id, "sender_id": thread_id,
            "text": "合成消息", "self_message": self_message, "message_type": 7,
            "payload": {"id": message_id, "threadId": thread_id, "account_id": account_id,
                        "direction": "outgoing" if self_message else "incoming"},
        }
        if self_message:
            payload["message_origin"] = "owner"
        request = Request(f"{context.base}/api/channels/agent-wechat/raw", headers=context.headers,
                          data=json.dumps(payload).encode())
        with urlopen(request, timeout=5) as response:
            return json.load(response)["route_result"]

    for thread_id, message_id, self_message, account_id in (
        ("wxid_observed", "observed-incoming", False, "fixture-account"),
        ("wxid_manual", "manual-only", False, "fixture-account"),
        ("wxid_other", "default-observe", False, "fixture-account"),
        ("wxid_observed", "observed-owner", True, "fixture-account"),
        ("wxid_managed_alias", "managed-alias-is-not-an-id", False, "fixture-account"),
        ("wxid_managed", "managed-wrong-account", False, "unexpected-account"),
        ("wxid_allowed", "wrong-account", False, "unexpected-account"),
        ("wxid_allowed", "missing-account", False, ""),
    ):
        result = post(thread_id, message_id, self_message=self_message, account_id=account_id)
        assert result["observe_only"] is True and result["routed_to_agent"] is False
        assert result["agent_result"] is None and not result.get("scoped_group_reply")
        assert not context.runtime.store.recent_turns(f"wechaty:contact:{thread_id}")
    forged = post("wxid_allowed", "wrong-conversation", conversation_id="wechaty:contact:wxid_observed")
    assert forged["observe_only"] is True and not forged["routed_to_agent"]
    assert not context.runtime.store.recent_turns("wechaty:contact:wxid_observed")
    assert not context.client.calls
    observations = context.runtime.store.list_channel_observations(channel="agent-wechat")
    assert {item["source_message_id"] for item in observations} == {
        "observed-incoming", "manual-only", "default-observe", "observed-owner", "wrong-account", "missing-account",
        "wrong-conversation", "managed-alias-is-not-an-id", "managed-wrong-account",
    }
    assert all(item["route_mode"] == "observe_only" and item["text"] == "合成消息" for item in observations)
    assert context.app.AGENT_WECHAT_RAW_LOG_PATH.read_text(encoding="utf-8").count("\n") == len(observations)

    approved_reply = json.dumps({
        "goal": "回应测试消息", "objective_status": "completed", "reasoning_summary": "测试消息无业务副作用。",
        "reply_to_user": "你好。", "tool_calls": [], "needs_human": False,
        "stop_reason": {"can_stop": True, "why": "已回应。", "pending_work": [], "depends_on_tool_results": False},
        "badcase": None,
    })
    for thread_id in ("wxid_allowed", "wxid_managed"):
        context.client.outputs.append(approved_reply)
        result = post(thread_id, f"incoming-{thread_id}")
        assert result["routed_to_agent"] is True and result["audit"]["reason"] == "valid_text_message"
    assert len(context.client.calls) == 2


@pytest.mark.parametrize("policy_change", [
    {"managed_direct": False, "managed_only": []},
    {"managed_direct": True, "managed_only": None},
    {"managed_direct": True, "managed_only": [{"thread_id": "123@chatroom", "label": "示例群"}]},
    {"managed_direct": True, "managed_only": [{"thread_id": "../invalid", "label": "无效标识"}]},
    {"managed_direct": True, "managed_only": [{"thread_id": "wxid_managed", "label": "示例", "aliases": "昵称"}]},
])
def test_agent_wechat_managed_only_invalid_policy_is_observe_only(tmp_path, monkeypatch, policy_change):
    """仅托管需有效的账号名单，损坏配置不能向其他私聊放开入站权限。"""
    import json

    app = load_app_module()
    policy = tmp_path / "private-contact-policy.json"
    policy.write_text(json.dumps({
        "account_id": "fixture-account", "recipients": [{"thread_id": "wxid_allowed", "label": "示例联系人"}],
        **policy_change,
    }), encoding="utf-8")
    monkeypatch.setenv("MAHJONG_AGENT_WECHAT_OUTBOUND_ALLOWLIST_PATH", str(policy))
    assert app.agent_wechat_private_observe_only("wxid_allowed", "fixture-account")


def test_agent_wechat_contact_policy_revocation_ignores_already_queued_batch(
    local_agent_http, tmp_path, monkeypatch,
) -> None:
    """已在队列里的私聊撤回权限后，按当前权限落下忽略终态。"""
    import json

    from mahjong_agent_runtime.models import PendingInputBatchStatus, now

    context = local_agent_http
    app = context.app
    store = context.runtime.store
    policy = tmp_path / "private-contact-policy.json"
    contact = {"thread_id": "wxid_allowed", "label": "示例联系人"}
    policy_document = {"account_id": "fixture-account", "managed_direct": True,
                       "recipients": [contact], "observed": []}
    policy.write_text(json.dumps(policy_document), encoding="utf-8")
    monkeypatch.setenv("MAHJONG_AGENT_WECHAT_OUTBOUND_ALLOWLIST_PATH", str(policy))
    monkeypatch.setenv("MAHJONG_AGENT_WECHAT_ACCOUNT", "fixture-account")
    monkeypatch.setattr(app, "run_wechaty_input_gate", lambda *args, **kwargs: pytest.fail("仅观察不得调用分流"))
    monkeypatch.setattr(app, "request_local_json", lambda *args, **kwargs: pytest.fail("仅观察不得调用发送接口"))
    message = UserMessage(conversation_id="wechaty:contact:wxid_allowed", sender_id="wxid_allowed",
                          sender_name="示例联系人", text="合成消息", message_id="queued-private-message",
                          metadata={"channel": "agent-wechat", "native_reply_source": {"account_id": "fixture-account"}})
    due_at = now()
    batch, _, _ = store.upsert_pending_input_fragment(message, quiet_deadline=due_at, trace_id="initial-queue")
    queued = store.queue_pending_input_batch(
        batch_id=batch.batch_id, expected_version=batch.version, due_at=due_at,
        decision={"action": "process_business", "dispatch_mode": "background_after_immediate_ack"},
    )
    assert queued is not None and queued.source_channel == "agent-wechat"
    policy.write_text(json.dumps({**policy_document, "recipients": [], "observed": [contact]}), encoding="utf-8")

    app.handle_due_pending_input_batch(queued, "after-revocation")

    finished = store.pending_input_batch(message.conversation_id, message.sender_id)
    assert finished is not None and finished.status == PendingInputBatchStatus.IGNORED
    assert finished.decision["action"] == "ignore" and finished.decision["agent_result"] is None
    assert context.client.calls == []
    assert store.recent_turns(message.conversation_id) == []


def test_unauthorized_native_group_queue_is_ignored_before_business(local_agent_http, monkeypatch):
    """旧版本误放进通用队列的原生群批次保留证据，关闭业务派发和外发。"""
    from mahjong_agent_runtime.models import PendingInputBatchStatus, now

    context = local_agent_http
    app = context.app
    store = context.runtime.store
    monkeypatch.setattr(app, "run_wechaty_input_gate", lambda *args, **kwargs: pytest.fail("群批次不应调用分流"))
    monkeypatch.setattr(app, "request_local_json", lambda *args, **kwargs: pytest.fail("群批次不应调用发送接口"))
    for kind in ("room", "contact"):
        message = UserMessage(conversation_id=f"wechaty:{kind}:123@chatroom", sender_id="wxid_sample",
                              sender_name="示例联系人", text="合成消息", message_id=f"queued-group-{kind}",
                              metadata={"channel": "agent-wechat"})
        due_at = now()
        batch, _, _ = store.upsert_pending_input_fragment(message, quiet_deadline=due_at, trace_id="old-group")
        queued = store.queue_pending_input_batch(
            batch_id=batch.batch_id, expected_version=batch.version, due_at=due_at,
            decision={"action": "process_business", "dispatch_mode": "background_after_immediate_ack"},
        )
        assert queued is not None
        app.handle_due_pending_input_batch(queued, "retire-old-group")
        finished = store.pending_input_batch(message.conversation_id, message.sender_id)
        assert finished.status == PendingInputBatchStatus.IGNORED
        assert finished.decision["decision_source"] == "native_group_outside_group_route"
        assert not store.recent_turns(message.conversation_id)
    assert not context.client.calls


def test_agent_wechat_owner_reply_enters_only_its_private_context(local_agent_http, monkeypatch) -> None:
    from datetime import datetime, timedelta
    from urllib.request import Request, urlopen

    from mahjong_agent_runtime.domains.context_builders.conversation_context import (
        ContextPackingPolicy,
        build_conversation_context,
    )

    context = local_agent_http
    app = context.app
    monkeypatch.setenv("MAHJONG_AGENT_WECHAT_ROUTE_SCOPE", "all")
    conversation_id = "wechaty:contact:customer"
    store = context.runtime.store
    started_at = datetime.now(app.DEFAULT_TZ) - timedelta(minutes=2)
    task, _ = store.activate_task_context(
        conversation_id=conversation_id, customer_id="customer",
        trace_id="current_task", reason="new_request", activity_at=started_at, started_at=started_at,
        force_new=False, archive_previous=False,
    )
    # 回复在摘要之前已发出，摘要完成后才经原生微信同步到本机。
    checkpoint, _ = store.upsert_conversation_checkpoint(
        conversation_id=conversation_id, summary="前文摘要", facts={}, open_questions=[],
        trace_id="summary", task_context_id=task.task_context_id,
    )

    def post(source_id, *, origin="owner", thread_id="customer", conversation=conversation_id,
             text="我留了八点的桌。", self_message=True, direction="outgoing"):
        payload = {
            "message_id": source_id, "source_message_id": source_id, "conversation_id": conversation,
            "sender_id": "owner_account", "self_message": self_message, "message_origin": origin,
            "is_room": thread_id.endswith("@chatroom"), "message_type": 7, "text": text,
            "payload": {
                "id": source_id, "direction": direction, "threadId": thread_id,
                "createdAt": (task.started_at + timedelta(seconds=1)).isoformat(),
            },
        }
        request = Request(
            f"{context.base}/api/channels/agent-wechat/raw", headers=context.headers,
            data=app.json.dumps(payload).encode(),
        )
        with urlopen(request, timeout=5) as response:
            result = app.json.load(response)["route_result"]
        assert result["routed_to_agent"] is False and result["agent_result"] is None
        return result["audit"]

    assert post("owner-1")["reason"] == "owner_reply_recorded"
    assert post("owner-1", text="重复投递不能覆盖原文")["deduplicated"] is True
    assert post("bot-echo", origin="local_send")["reason"] == "self_message_ignored"
    assert post("missing-self", self_message=False)["reason"] == "self_message_ignored"
    assert post("invalid-direction", direction="incoming")["reason"] == "self_message_ignored"
    assert post("incorrect-thread", thread_id="elsewhere")["reason"] == "self_message_ignored"
    assert post("room-owner", thread_id="room@chatroom",
                conversation="wechaty:room:room@chatroom")["reason"] == "group_owner_reply_observed"
    assert context.client.calls == []

    reopened = SQLiteAgentStore(context.store_path)
    turns = reopened.recent_turns(conversation_id)
    assert len(turns) == 1
    assert turns[0].occurred_at == task.started_at + timedelta(seconds=1)
    assert turns[0].occurred_at < checkpoint.updated_at
    assert reopened.recent_turns("wechaty:room:room@chatroom") == []
    for chat, sender in ((conversation_id, "customer"), ("wechaty:contact:elsewhere", "elsewhere")):
        bundle = build_conversation_context(
            reopened, UserMessage(conversation_id=chat, sender_id=sender, sender_name=sender, text="好的"),
            trace_id="next", previous_tool_results=None, packing_policy=ContextPackingPolicy(),
        )
        if chat == conversation_id:
            assert [turn["role"] for turn in bundle.recent_conversation] == ["assistant"]
            assert bundle.recent_conversation[0]["content"] == "我留了八点的桌。"
            metadata = bundle.recent_conversation[0]["metadata"]
            assert datetime.fromisoformat(metadata["owner_reply_recorded_at"]) >= checkpoint.updated_at
            assert {key: value for key, value in metadata.items() if key != "owner_reply_recorded_at"} == {
                "channel": "agent-wechat", "source_message_id": "owner-1", "reply_author": "owner",
                "delivery_status": "delivered", "task_context_id": task.task_context_id,
            }
        else:
            assert bundle.recent_conversation == []


def test_agent_wechat_owner_reply_is_idempotent_in_memory() -> None:
    from types import SimpleNamespace

    from mahjong_agent_runtime import InMemoryAgentStore

    app = load_app_module()
    runtime = SimpleNamespace(store=InMemoryAgentStore())
    conversation = "wechaty:contact:customer"
    payload = {
        "message_id": "owner-media", "source_message_id": "owner-media",
        "conversation_id": conversation, "self_message": True, "message_origin": "owner",
        "payload": {"id": "owner-media", "direction": "outgoing", "threadId": "customer"},
    }
    for index in range(2):
        result = app.record_agent_wechat_self_message(runtime, payload, trace_id=f"trace-{index}")
        assert result["audit"]["deduplicated"] is bool(index)
    turns = runtime.store.recent_turns(conversation)
    assert len(turns) == 1
    assert turns[0].trace_id == "trace-0"
    assert turns[0].content == "[老板发送了一条非文字消息]"


def test_agent_wechat_durable_receipt_unblocks_other_conversations(local_agent_http, monkeypatch) -> None:
    """用真实 HTTP、SQLite 与 Agent 路由复现前一会话的模型请求迟迟未返回。"""
    from time import monotonic, sleep
    from urllib.request import Request, urlopen

    context = local_agent_http
    app = context.app
    monkeypatch.setenv("MAHJONG_AGENT_WECHAT_ROUTE_SCOPE", "incoming_only")
    monkeypatch.setenv("MAHJONG_WECHATY_AUTO_ROUTE_TO_AGENT", "true")
    monkeypatch.setenv("MAHJONG_AGENT_WECHAT_INPUT_AGGREGATION_ENABLED", "false")
    monkeypatch.setenv("MAHJONG_WECHATY_INPUT_GATE_ENABLED", "false")
    events = {key: threading.Event() for key in ("a-first", "a-next", "b", "c")}
    blockers = {key: threading.Event() for key in ("a-first", "b")}
    calls = []
    reply = app.json.dumps({
        "goal": "回应问候", "objective_status": "completed",
        "reasoning_summary": "客户问候，不涉及业务副作用。", "reply_to_user": "你好。",
        "tool_calls": [], "needs_human": False,
        "stop_reason": {"can_stop": True, "why": "已回应问候。", "pending_work": [],
                        "depends_on_tool_results": False},
        "badcase": None,
    })

    def complete(_client, _messages, *, trace_id, timeout_seconds):
        calls.append(trace_id)
        events[trace_id].set()
        if trace_id in blockers:
            assert blockers[trace_id].wait(timeout=10), "测试未释放被阻塞的模型请求"
        return reply

    monkeypatch.setattr(type(context.client), "complete", complete)
    worker = app.ChannelIngressWorker(
        store=context.runtime.store,
        coordination=context.runtime.coordination_manager,
        handler=lambda observation: app.process_queued_channel_raw(context.runtime, observation),
        max_workers=2,
    )
    context.server.channel_ingress_worker = worker
    worker.start()

    def post(message_id, conversation, *, text="你好", trace_id=None):
        request = Request(
            f"{context.base}/api/channels/agent-wechat/raw",
            headers={**context.headers, "Prefer": "respond-async"},
            data=app.json.dumps({
                "conversation_id": f"wechaty:contact:{conversation}",
                "sender_id": conversation, "message_id": message_id, "trace_id": trace_id or message_id,
                "text": text, "message_type": 7,
            }).encode(),
        )
        with urlopen(request, timeout=2) as response:
            assert response.status == 202
            return app.json.load(response)

    try:
        assert post("a-first", "a")["accepted"] is True
        assert events["a-first"].wait(timeout=2)
        assert post("a-next", "a")["accepted"] is True
        assert post("b", "b")["accepted"] is True
        assert events["b"].wait(timeout=2)
        assert post("c", "c")["accepted"] is True
        duplicate = post("a-next", "a", text="不能覆盖首次原文", trace_id="retry")
        assert duplicate["deduplicated"] is True
        assert duplicate["trace_id"] == "a-next"
        assert "route_result" not in duplicate
        # 另一个 SQLite 连接能读到确认后的原始消息和待处理状态。
        reopened = SQLiteAgentStore(context.store_path)
        saved = {row["source_message_id"]: row for row in reopened.list_channel_observations()}
        assert set(saved) == {"a-first", "a-next", "b", "c"}
        assert saved["a-next"]["route_mode"] == saved["c"]["route_mode"] == "ingress_queue"
        assert saved["a-next"]["text"] == "你好"
        assert not events["a-next"].is_set()
        assert not events["c"].is_set()

        blockers["b"].set()
        assert events["c"].wait(timeout=2)
        assert not events["a-next"].is_set()
        blockers["a-first"].set()
        assert events["a-next"].wait(timeout=2)
        deadline = monotonic() + 2
        while any(row["route_mode"] == "ingress_queue" for row in reopened.list_channel_observations()):
            assert monotonic() < deadline
            sleep(0.01)
        assert calls == ["a-first", "b", "c", "a-next"]
        assert {row["route_status"] for row in reopened.list_channel_observations()} == {"processed"}
        assert len(app.AGENT_WECHAT_RAW_LOG_PATH.read_text().splitlines()) == 4
    finally:
        for event in blockers.values():
            event.set()
        worker.stop()


def test_agent_wechat_pending_receipt_survives_store_reopen(local_agent_http, monkeypatch) -> None:
    """模拟确认之后、路由之前停止；重新打开数据库后仍能消费并保留失败证据。"""
    context = local_agent_http
    app = context.app
    payload = {
        "sender_id": "test-sender", "message_id": "durable-receipt-test",
        "text": "用于恢复验证的消息", "message_type": 7,
    }
    receipt = app.queue_agent_wechat_raw(context.runtime, payload)
    reopened = SQLiteAgentStore(context.store_path)
    pending = reopened.next_channel_ingress(set())
    assert pending["trace_id"] == receipt["trace_id"]
    assert pending["conversation_id"] == "wechaty:contact:test-sender"

    def failing_route(_payload, *, trace_id):
        assert trace_id == receipt["trace_id"]
        raise TimeoutError("测试路由超时")

    monkeypatch.setattr(app, "channel_route_handler", lambda _channel: failing_route)
    app.process_queued_channel_raw(context.runtime, pending)
    assert reopened.next_channel_ingress(set()) is None
    observation, = reopened.list_channel_observations(channel="agent-wechat")
    assert observation["route_status"] == "route_failed"
    assert observation["route_reason"] == "TimeoutError"
    assert app.queue_agent_wechat_raw(context.runtime, payload)["deduplicated"] is True
    assert reopened.next_channel_ingress(set()) is None


@pytest.mark.parametrize("send_case", [
    "send-once", "superseded-before-send", "account-changed", "owner-replied", "failed", "lost-response",
])
def test_native_private_casual_burst_answers_once_with_all_fragments(
    local_agent_http, tmp_path, monkeypatch, send_case,
):
    """补充片段同批生成，交付绑定原账号，已接收续句能阻止旧稿外发。"""
    import json
    from datetime import timedelta

    from mahjong_agent_runtime import PendingInputScheduler

    context = local_agent_http
    app, runtime = context.app, context.runtime
    store = runtime.store
    account, contact = "fixture-account", "wxid_fixture"
    conversation_id = f"wechaty:contact:{contact}"
    path = tmp_path / "permissions.json"
    path.write_text(json.dumps({
        "account_id": account, "managed_direct": True, "recipients": [{"thread_id": contact, "label": "测试联系人"}],
    }))
    monkeypatch.setenv("MAHJONG_AGENT_WECHAT_OUTBOUND_ALLOWLIST_PATH", str(path))
    monkeypatch.setenv("MAHJONG_AGENT_WECHAT_ACCOUNT", account)
    monkeypatch.setenv("MAHJONG_AGENT_WECHAT_ROUTE_SCOPE", "incoming_only")
    monkeypatch.setenv("MAHJONG_AGENT_WECHAT_INPUT_AGGREGATION_ENABLED", "true")
    monkeypatch.setenv("MAHJONG_AGENT_WECHAT_DEFERRED_REPLY_TIMEOUT_SECONDS", "90")
    calls, deliveries = [], []
    decision = {"action": "process_casual", "category": "casual_chat"}
    monkeypatch.setattr(app, "run_wechaty_input_gate", lambda *args, **kwargs: decision)
    response = "还好这次没碰上。"
    context.client.outputs.append(json.dumps({
        "should_reply": True, "reply_to_user": response,
        "reasoning_summary": "承接这一轮的实际情况。", "needs_human": False,
    }))
    runtime.action_processor.reply_self_review_enabled = True
    context.client.outputs.append(json.dumps({
        "approved": True, "needs_human": False, "reasoning_summary": "未反转前文事实。", "violations": [],
        "item_reviews": [{"item_id": "casual_chat.reply_to_user", "approved": True,
                          "suggested_safe_text": response, "reasoning_summary": "安全。", "violations": []}],
    }))

    def send(path, *, payload=None, timeout_seconds):
        if path == "/health":
            return {
                "send_channel_enabled": True, "auto_send_reply": True, "adapter": "agent-wechat",
                "account_id": "another-account" if send_case == "account-changed" else account,
            }
        assert path == "/send"
        assert payload["to"] == contact and payload["exact_target"] and payload["target_type"] == "contact"
        assert "agent_wechat_account" not in payload and "agent_wechat_revision" not in payload
        assert timeout_seconds == 90.0
        deliveries.append(payload)
        if send_case == "owner-replied":
            return {"ok": True, "suppressed": True, "reason": "owner_already_replied"}
        if send_case == "failed":
            return {"ok": False, "state": "failed", "thread_id": contact}
        if send_case == "lost-response":
            raise TimeoutError("响应未收到")
        return {"ok": True, "state": "accepted", "thread_id": contact}

    monkeypatch.setattr(app, "request_local_json", send)
    original_handler = app.handle_wechaty_casual_chat

    def reply(message, *, trace_id, runtime, gate_decision):
        calls.append(message)
        result = original_handler(message, trace_id=trace_id, runtime=runtime, gate_decision=gate_decision)
        if send_case == "superseded-before-send":
            queue_fragment(4, "问过了，明天有人来看")
        return result

    def queue_fragment(i, body):
        message_id = f"fragment-{i}"
        payload = {
            "channel": "agent-wechat", "conversation_id": conversation_id, "message_id": message_id,
            "source_message_id": message_id, "sender_id": contact, "is_room": False,
            "text": body, "self_message": False, "message_type": 7,
            "native_reply_source": {"account_id": account, "thread_id": contact, "cursor": str(i)},
            "payload": {"id": message_id, "threadId": contact, "account_id": account, "direction": "incoming"},
        }
        assert app.queue_agent_wechat_raw(runtime, payload, deferred_reply=True)["accepted"]

    monkeypatch.setattr(app, "handle_wechaty_casual_chat", reply)
    for i, body in enumerate(("新装的雨棚听说会漏水", "好在今天没下雨", "我明天才去检查"), start=1):
        queue_fragment(i, body)

    scheduler = PendingInputScheduler(store=store, handler=app.handle_due_pending_input_batch,
                                      trace_recorder=runtime.trace_recorder)
    for i in range(1, 4):
        queued = store.next_channel_ingress(set())
        app.process_queued_channel_raw(runtime, queued)
        batch = store.pending_input_batch(conversation_id, contact)
        assert batch is not None and len(batch.fragments) == i
        assert batch.decision["dispatch_mode"] == app.NATIVE_CASUAL_QUIET_MODE
        assert not calls and not deliveries
        if i < 3:
            assert scheduler.run_due_once(at=batch.quiet_deadline + timedelta(seconds=1)) == 0

    assert scheduler.run_due_once(at=batch.quiet_deadline - timedelta(milliseconds=1)) == 0
    assert scheduler.run_due_once(at=batch.quiet_deadline) == 1
    assert scheduler.run_due_once(at=batch.quiet_deadline) == 0
    assert [message.text for message in calls] == ["新装的雨棚听说会漏水\n好在今天没下雨\n我明天才去检查"]
    completed = store.pending_input_batch(conversation_id, contact)
    assert completed.decision["dispatch_mode"] == app.NATIVE_CASUAL_QUIET_MODE
    if send_case == "superseded-before-send":
        assert not deliveries
        assert store.next_channel_ingress(set())["source_message_id"] == "fragment-4"
    elif send_case == "send-once":
        assert [item["text"] for item in deliveries] == [response]
        assert deliveries[0]["native_reply_source"]["cursor"] == "3"
        assert store.recent_turns(conversation_id)[-1].metadata["delivery_status"] == "delivered"
    elif send_case == "account-changed":
        assert not deliveries
        assert store.recent_turns(conversation_id)[-1].metadata["delivery_status"] == "pending_operator_send"
    else:
        terminal = {"owner-replied": "withheld", "failed": "failed", "lost-response": "needs_review"}[send_case]
        reply = store.recent_turns(conversation_id)[-1]
        assert len(deliveries) == 1 and deliveries[0]["source_trace_id"] == reply.trace_id
        assert reply.metadata["delivery_status"] == terminal
        assert not store.claim_assistant_reply_delivery(conversation_id, trace_id=reply.trace_id)
        assert not app._recovered_delivery_should_retry({
            "sent": False, "delivery_state": terminal, "reason": "wechaty_outbound_request_failed",
        })


def test_agent_wechat_deferred_reply_recovers_and_preserves_conversation_order(local_agent_http, monkeypatch) -> None:
    """回复及重试时间落库；适配器短暂不可用时，其他会话继续处理。"""
    from time import time
    from types import SimpleNamespace
    from urllib.error import URLError
    from urllib.request import Request, urlopen

    from mahjong_agent_runtime.stores.sqlite import channel_observations

    context = local_agent_http
    app = context.app
    context.server.channel_ingress_worker = SimpleNamespace(wake=lambda: None)
    routes = []
    deliveries = []

    def route(payload, *, trace_id):
        routes.append(payload["message_id"])
        return {
            "routed_to_agent": True,
            "agent_result": {"final_reply": "收到。", "tool_results": ["只在 Runtime 保存"]},
        }

    def deliver(path, *, payload, timeout_seconds):
        assert path == "/deliver-ingress-reply"
        assert timeout_seconds > 60
        deliveries.append(payload)
        if len(deliveries) == 1:
            raise URLError("模拟适配器暂时无法连接")
        return {"ok": True, "delivery_state": "accepted", "message_id": "native-receipt"}

    monkeypatch.setattr(app, "channel_route_handler", lambda _channel: route)
    monkeypatch.setattr(app, "request_local_json", deliver)

    def post(source_id, sender, *, deferred=True, self_message=False):
        payload = {"message_id": source_id, "sender_id": sender, "self_message": self_message, "text": "你好"}
        headers = {**context.headers, "Prefer": "respond-async"}
        if deferred:
            headers["X-Mahjong-Agent-Wechat-Deferred-Reply"] = "1"
        request = Request(
            f"{context.base}/api/channels/agent-wechat/raw", headers=headers,
            data=app.json.dumps(payload).encode(),
        )
        with urlopen(request, timeout=2) as response:
            assert response.status == 202
            return app.json.load(response)

    assert post("first", "customer")["deferred_reply"] is True
    from scripts.agent_work_console import agent_work_snapshot
    queued = agent_work_snapshot(context.runtime, selected="agent-wechat:first")["detail"]
    assert queued["phase"] == "后台排队" and queued["kind"] == "微信私聊"
    assert post("later", "customer")["deferred_reply"] is True
    assert "deferred_reply" not in post("other", "elsewhere", deferred=False)
    assert post("self", "owner", self_message=True)["deferred_reply"] is True

    runtime = context.runtime
    app.process_queued_channel_raw(runtime, runtime.store.next_channel_ingress(set()))
    assert routes == ["first"]
    assert not deliveries

    reopened = SQLiteAgentStore(context.store_path)
    recovered_runtime = SimpleNamespace(store=reopened, trace_recorder=runtime.trace_recorder)
    ready = reopened.next_channel_ingress(set())
    assert ready["route_mode"] == "ingress_reply_pending"
    assert ready["source_message_id"] == "first"
    app.process_queued_channel_raw(recovered_runtime, ready)
    skipped = reopened.next_channel_ingress(set())
    assert skipped["source_message_id"] == "other"
    app.process_queued_channel_raw(recovered_runtime, skipped)
    owner = reopened.next_channel_ingress(set())
    assert owner["source_message_id"] == "self"
    app.process_queued_channel_raw(recovered_runtime, owner)
    assert reopened.next_channel_ingress(set()) is None
    assert reopened.channel_ingress_record("agent-wechat", "first") is None

    monkeypatch.setattr(channel_observations, "time", lambda: time() + 10)
    ready = reopened.next_channel_ingress(set())
    assert ready["route_mode"] == "ingress_reply_pending"
    app.process_queued_channel_raw(recovered_runtime, ready)
    assert reopened.next_channel_ingress(set())["source_message_id"] == "later"
    assert routes == ["first", "other", "self"]
    assert deliveries[0] == deliveries[1]
    assert deliveries[0]["result"]["route_result"] == {"agent_result": {"final_reply": "收到。"}}
    persisted = next(row for row in reopened.list_channel_observations() if row["source_message_id"] == "first")
    assert persisted["route_mode"] == "agent"
    assert persisted["payload"]["deferred_reply"] == {
        "delivery_state": "accepted", "attempts": 2, "message_id": "native-receipt", "text": "收到。",
    }
    persisted_view = agent_work_snapshot(SimpleNamespace(store=runtime.store, trace_recorder=InMemoryTraceRecorder()),
                                         selected="agent-wechat:first")["detail"]
    assert persisted_view["deliveries"]["reply"]["message_id"] == "native-receipt"
    assert persisted_view["phase"] == "微信通道已确认"
    assert persisted_view["reply"] == "收到。"
    duplicate = post("first", "customer")
    assert duplicate["deduplicated"] is True and duplicate["deferred_reply"] is True
    assert reopened.channel_ingress_record("agent-wechat", "first") is None


def test_agent_wechat_group_receipt_projects_submitted_text(local_agent_http, monkeypatch):
    """同一条消息产生两段正文时，回执只关联实际交付给适配器的正文。"""
    from scripts.agent_work_console import agent_work_snapshot

    app, runtime = local_agent_http.app, local_agent_http.runtime
    payload = {"message_id": "group-source", "is_room": True, "room": {"id": "123@chatroom"}}
    record = app.build_channel_raw_record("agent-wechat", payload, received_at="2026-01-01T00:00:00")
    trace_id = record["trace_id"]
    runtime.trace_recorder.record(trace_id, "final_output", {"reply": "托管内部结果"})
    scoped = {"room_id": "123@chatroom", "source_message_id": "group-source", "text": "你大概几点方便？"}
    observation = app.persist_channel_observation(
        runtime, channel="agent-wechat", payload=payload, record=record, deferred_reply=True,
        route_result={"managed_group": True, "group_result": {"reply": "托管内部结果"}, "scoped_group_reply": scoped},
    )

    def send(path, *, payload, timeout_seconds):
        assert path == "/deliver-ingress-reply"
        assert payload["result"]["route_result"] == {"scoped_group_reply": scoped}
        return {"ok": True, "delivery_state": "accepted", "message_id": "platform-group-receipt"}

    monkeypatch.setattr(app, "request_local_json", send)
    app.deliver_queued_channel_reply(runtime, observation)
    for recorder in (runtime.trace_recorder, InMemoryTraceRecorder()):
        view = type("WorkView", (), {"store": runtime.store, "trace_recorder": recorder})()
        detail = agent_work_snapshot(view, selected="agent-wechat:group-source")["detail"]
        receipt = detail["deliveries"]["reply"]
        assert detail["reply"] == receipt["text"] == scoped["text"]
        assert receipt["message_id"] == "platform-group-receipt"
        assert receipt["status"] == "confirmed"


@pytest.mark.parametrize("variant", [
    "accepted", "no_message_id", "needs_review", "already_delivered", "different_trace",
    "different_text", "different_recipient", "superseded",
])
def test_agent_wechat_pending_game_offer_requires_exact_native_receipt(local_agent_http, monkeypatch, variant):
    """原会话的已审推荐仅凭原生明确投递回执生效，未知结果和已废弃输出不补记。"""
    from mahjong_agent_runtime.domains.delivered_game_offer import DELIVERED_GAME_OFFER

    app, runtime = local_agent_http.app, local_agent_http.runtime
    payload = {"message_id": "private-offer-source", "sender_id": "guest"}
    record = app.build_channel_raw_record("agent-wechat", payload, received_at="2026-01-01T00:00:00")
    trace_id = record["trace_id"]
    conversation_id = app.wechat_conversation_id(payload, channel="agent-wechat")
    text = "七点有一桌，来吗？"
    initial_status = "superseded" if variant == "superseded" else "pending_operator_send"
    runtime.store.append_assistant_turn(conversation_id, text, trace_id, metadata={
        "delivery_status": initial_status,
        DELIVERED_GAME_OFFER: {"recipient_id": "different" if variant == "different_recipient" else "guest", "game_id": "table"},
    })
    observation = app.persist_channel_observation(
        runtime, channel="agent-wechat", payload=payload, record=record, deferred_reply=True,
        route_result={"routed_to_agent": True, "agent_result": {
            "conversation_id": conversation_id, "trace_id": "other-trace" if variant == "different_trace" else trace_id,
            "final_reply": "另一条回复。" if variant == "different_text" else text,
        }},
    )
    response = {"ok": True, "delivery_state": variant if variant in {"needs_review", "already_delivered"} else "accepted"}
    if variant != "no_message_id":
        response["message_id"] = "platform-receipt"
    monkeypatch.setattr(app, "request_local_json", lambda *args, **kwargs: response)
    app.deliver_queued_channel_reply(runtime, observation)

    reply = runtime.store.recent_turns(conversation_id)[-1]
    assert reply.metadata["delivery_status"] == ("delivered" if variant == "accepted" else initial_status)


@pytest.mark.parametrize("http_status", [400, 413])
def test_agent_wechat_permanent_reply_rejection_unblocks_same_conversation(
    local_agent_http, monkeypatch, http_status,
) -> None:
    """确定的请求拒绝保留路由结果，后续同一会话继续消费。"""
    from urllib.error import HTTPError

    app = local_agent_http.app
    runtime = local_agent_http.runtime
    routes = []
    deliveries = []

    def route(payload, *, trace_id):
        source = payload["message_id"]
        routes.append(source)
        return {"routed_to_agent": True, "agent_result": {"final_reply": f"收到 {source}。"}}

    def deliver(path, *, payload, timeout_seconds):
        assert path == "/deliver-ingress-reply"
        source = payload["payload"]["message_id"]
        deliveries.append(source)
        if source == "first":
            raise HTTPError("http://localhost/deliver-ingress-reply", http_status, "invalid input", {}, None)
        return {"ok": True, "delivery_state": "accepted"}

    monkeypatch.setattr(app, "channel_route_handler", lambda _channel: route)
    monkeypatch.setattr(app, "request_local_json", deliver)
    for source in ("first", "later"):
        app.queue_agent_wechat_raw(
            runtime, {"message_id": source, "sender_id": "customer", "text": source},
            deferred_reply=True,
        )

    store = runtime.store
    for expected_source, expected_mode in (
        ("first", "ingress_queue"),
        ("first", "ingress_reply_pending"),
        ("later", "ingress_queue"),
        ("later", "ingress_reply_pending"),
    ):
        pending = store.next_channel_ingress(set())
        assert pending is not None
        assert (pending["source_message_id"], pending["route_mode"]) == (expected_source, expected_mode)
        app.process_queued_channel_raw(runtime, pending)

    assert store.next_channel_ingress(set()) is None
    assert routes == deliveries == ["first", "later"]
    first = next(row for row in store.list_channel_observations() if row["source_message_id"] == "first")
    assert first["route_mode"] == "agent"
    assert first["payload"]["route_result"]["agent_result"]["final_reply"] == "收到 first。"
    assert first["payload"]["deferred_reply"] == {
        "delivery_state": "withheld",
        "attempts": 1,
        "reason": "adapter_rejected_callback",
        "http_status": http_status,
    }
    trace_event = next(
        event for event in runtime.trace_recorder.get_trace(first["trace_id"])
        if event.step == "agent_wechat_ingress_reply_completed"
    )
    assert trace_event.content == {
        "delivery_state": "withheld", "reason": "adapter_rejected_callback", "http_status": http_status,
    }


def test_agent_wechat_customer_message_routes_with_incoming_only_default(
    local_agent_http, monkeypatch
) -> None:
    from urllib.request import Request, urlopen

    context = local_agent_http
    monkeypatch.delenv("MAHJONG_AGENT_WECHAT_ROUTE_SCOPE", raising=False)
    monkeypatch.delenv("MAHJONG_WECHATY_ROUTE_SCOPE", raising=False)
    monkeypatch.delenv("MAHJONG_WECHATY_AUTO_ROUTE_TO_AGENT", raising=False)
    monkeypatch.setenv("MAHJONG_AGENT_WECHAT_INPUT_AGGREGATION_ENABLED", "false")
    monkeypatch.setenv("MAHJONG_WECHATY_INPUT_GATE_ENABLED", "false")
    context.client.outputs.append(context.app.json.dumps({
        "goal": "回应问候",
        "objective_status": "completed",
        "reasoning_summary": "客户问候，不涉及业务副作用。",
        "reply_to_user": "你好。",
        "tool_calls": [],
        "needs_human": False,
        "stop_reason": {
            "can_stop": True,
            "why": "已回应问候。",
            "pending_work": [],
            "depends_on_tool_results": False,
        },
        "badcase": None,
    }, ensure_ascii=False))
    payload = {
        "conversation_id": "wechaty:contact:wxid_agent_customer",
        "sender_id": "wxid_agent_customer",
        "sender_name": "阿强",
        "message_id": "agent_wechat_customer_001",
        "text": "你好",
        "self_message": False,
        "message_type": 7,
    }
    body = context.app.json.dumps(payload, ensure_ascii=False).encode()
    endpoint = f"{context.base}/api/channels/agent-wechat/raw"
    with urlopen(Request(endpoint, data=body, headers=context.headers), timeout=5) as response:
        received = context.app.json.load(response)
    assert received["route_result"]["audit"]["route_scope"] == "incoming_only"
    assert received["route_result"]["audit"]["routed_to_agent"] is True
    assert received["route_result"]["audit"]["reason"] == "valid_text_message"
    assert len(context.client.calls) == 1


def test_wechaty_customer_message_keeps_self_only_default(local_agent_http, monkeypatch) -> None:
    from urllib.request import Request, urlopen

    context = local_agent_http
    monkeypatch.delenv("MAHJONG_AGENT_WECHAT_ROUTE_SCOPE", raising=False)
    monkeypatch.delenv("MAHJONG_WECHATY_ROUTE_SCOPE", raising=False)
    monkeypatch.delenv("MAHJONG_WECHATY_AUTO_ROUTE_TO_AGENT", raising=False)
    payload = {
        "conversation_id": "wechaty:contact:wxid_wechaty_customer",
        "sender_id": "wxid_wechaty_customer",
        "sender_name": "张哥",
        "message_id": "wechaty_customer_001",
        "text": "你好",
        "self_message": False,
        "message_type": 7,
    }
    body = context.app.json.dumps(payload, ensure_ascii=False).encode()
    endpoint = f"{context.base}/api/channels/wechaty/raw"
    with urlopen(Request(endpoint, data=body, headers=context.headers), timeout=5) as response:
        received = context.app.json.load(response)
    assert received["route_result"]["audit"]["route_scope"] == "self_only"
    assert received["route_result"]["audit"]["routed_to_agent"] is False
    assert received["route_result"]["audit"]["reason"] == "non_self_message_in_self_only_scope"
    assert context.client.calls == []


def test_channel_manifest_advertises_generic_and_agent_wechat_entries(local_agent_http) -> None:
    from urllib.request import Request, urlopen

    context = local_agent_http
    with urlopen(Request(f"{context.base}/api/runtime", headers=context.headers), timeout=5) as response:
        manifest = context.app.json.load(response)
    assert manifest["endpoints"]["wechaty_raw"] == ["/api/channels/wechaty/raw"]
    assert manifest["endpoints"]["channel_raw"] == ["/api/channels/{channel}/raw"]
    assert manifest["endpoints"]["agent_wechat_raw"] == ["/api/channels/agent-wechat/raw"]


def test_unknown_channel_raw_endpoint_stays_404(local_agent_http) -> None:
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen

    context = local_agent_http
    for channel in ("acme", "wechaty-plus", "Agent-WeChat"):
        with pytest.raises(HTTPError) as exc:
            urlopen(
                Request(
                    f"{context.base}/api/channels/{channel}/raw",
                    data=b'{"message_id":"x","text":"hello"}',
                    headers=context.headers,
                ),
                timeout=5,
            )
        assert exc.value.code == 404
    assert context.runtime.store.list_channel_observations() == []


@pytest.mark.parametrize(("channel", "nickname", "expected"), [
    ("agent-wechat", "公开昵称", "公开昵称"),
    ("agent-wechat", None, "群成员"),
    ("agent-wechat", {"remark": "私有备注"}, "群成员"),
    ("wechaty", "其它公开名称", "旧适配器公开名称"),
])
def test_managed_group_public_sender_name_excludes_native_private_remark(local_agent_http, channel, nickname, expected):
    """群业务和共享身份只接受原生公开昵称，控制台显示名称不进入可外发上下文。"""
    context = local_agent_http
    payload = {
        "is_room": True,
        "room": {"id": "123@chatroom"},
        "sender_name": "私有备注",
        "talker": {
            "name": "私有备注" if channel == "agent-wechat" else "旧适配器公开名称",
            "payload": {"nickname": nickname, "remark": "私有备注", "roomDisplayName": "本群名片"},
        },
    }
    message = UserMessage(conversation_id="wechaty:room:123@chatroom", sender_id="wxid_sample",
                          sender_name="私有备注", text="合成消息", message_id="sample-message")

    public_message = context.app.build_managed_group_message(context.runtime, payload, message, channel=channel)
    identity = context.runtime.store.get_channel_identity(channel, message.sender_id)

    assert public_message.sender_name == identity.public_name == expected
    assert "私有备注" not in str(public_message.to_dict())
    assert "本群名片" not in str(identity.to_dict())


def test_agent_wechat_group_permission_observes_a_previously_managed_group(local_agent_http, tmp_path, monkeypatch):
    """观察群保留原始证据，明确托管或旧的定向回复授权都不能覆盖撤权。"""
    import json
    from urllib.request import Request, urlopen

    from mahjong_agent_runtime.group_chat.stake_confirmation import (
        BOARD_CANDIDATE_UPDATE_TASK_TYPE, BOARD_STAKE_CONFIRMATION_TASK_TYPE, BOARD_STAKE_UPDATE_TASK_TYPE,
    )
    from mahjong_agent_runtime.models import ScheduledAgentTask, now

    app = local_agent_http.app
    runtime = local_agent_http.runtime
    room_id = "123@chatroom"
    policy = tmp_path / "contact_permissions.local.json"
    policy.write_text(json.dumps({
        "account_id": "sample-group-account", "recipients": [], "observed": [],
        "group_permissions": [{"thread_id": room_id, "label": "示例群", "mode": "observe"}],
    }), encoding="utf-8")
    reply_policy = tmp_path / "group-replies.json"
    reply_policy.write_text(json.dumps({
        "account_id": "sample-group-account", "room_ids": [room_id], "enabled_at": "2025-01-01T00:00:00Z",
    }), encoding="utf-8")
    monkeypatch.delenv("MAHJONG_AGENT_WECHAT_OUTBOUND_ALLOWLIST_PATH", raising=False)
    monkeypatch.setenv("MAHJONG_AGENT_WECHAT_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("MAHJONG_AGENT_WECHAT_GROUP_REPLY_POLICY_PATH", str(reply_policy))
    monkeypatch.setenv("MAHJONG_WECHATY_MANAGED_ROOM_IDS", room_id)
    monkeypatch.setattr(app, "get_group_message_handler", lambda *args, **kw: pytest.fail("观察群不应执行业务"))
    monkeypatch.setattr(app, "agent_wechat_group_reply_topic", lambda *args, **kw: pytest.fail("观察群不应分类"))
    monkeypatch.setattr(app, "request_local_json", lambda *args, **kw: pytest.fail("观察群不应调用外发适配器"))

    assert not app.agent_wechat_private_observe_only("wxid_sample", "sample-group-account")
    assert app.agent_wechat_group_permission_rule("321@chatroom", "sample-group-account") == {}
    assert app.agent_wechat_group_permission_rule(room_id, "unexpected-account") is None

    payload = {
        "is_room": True, "room": {"id": room_id, "topic": "示例群"},
        "conversation_id": f"wechaty:room:{room_id}", "message_id": "observe-group-1",
        "source_message_id": "observe-group-1", "sender_id": "wxid_sample", "text": "合成消息",
        "message_type": 7,
        "payload": {"threadId": room_id, "account_id": "sample-group-account", "direction": "incoming",
                    "native_type": 1, "createdAt": "2026-01-02T12:00:00Z"},
    }
    request = Request(f"{local_agent_http.base}/api/channels/agent-wechat/raw", headers=local_agent_http.headers,
                      data=json.dumps(payload).encode())
    with urlopen(request, timeout=5) as response:
        result = json.load(response)["route_result"]
    assert result["observe_only"] is True and result["routed_to_agent"] is False and result["agent_result"] is None
    assert not result.get("scoped_group_reply")
    observation, = runtime.store.list_channel_observations(channel="agent-wechat")
    assert observation["route_mode"] == "observe_only" and observation["text"] == "合成消息"
    assert app.AGENT_WECHAT_RAW_LOG_PATH.exists() and not local_agent_http.client.calls
    assert runtime.store.get_group_room_policy(room_id) is None

    # 已经排队的原托管看板只暂停，群授权文件与数据库的托管配置不被控制台覆盖。
    runtime.store.upsert_group_room_policy(app.GroupRoomPolicy(room_id=room_id))
    task, _ = runtime.store.ensure_group_board_publish_task(room_id=room_id, due_at=now(), trace_id="pending-board")
    with pytest.raises(app.ScheduledTaskDeferred, match="group_board_policy_paused"):
        app.handle_due_scheduled_agent_task(task, "after-group-revocation")
    for task_type in (BOARD_STAKE_CONFIRMATION_TASK_TYPE, BOARD_STAKE_UPDATE_TASK_TYPE, BOARD_CANDIDATE_UPDATE_TASK_TYPE):
        notification = ScheduledAgentTask(
            task_id=task_type, task_type=task_type, aggregate_type="game", aggregate_id="sample-game",
            conversation_id="wechaty:contact:wxid_sample", subject_id="wxid_sample", subject_name="示例",
            due_at=now(), idempotency_key=task_type, payload={"room_id": room_id},
        )
        with pytest.raises(app.ScheduledTaskDeferred, match="group_board_policy_paused"):
            app.handle_due_scheduled_agent_task(notification, "after-group-revocation")
    assert runtime.store.get_group_room_policy(room_id).outbound_enabled
    messenger = app.WechatyGroupMessenger(runtime)
    assert messenger.send_private_message("wxid_sample", "合成消息", metadata={"origin_room_id": room_id}).startswith("suppressed:")
    with pytest.raises(app.ScheduledTaskDeferred, match="group_permission_observe_only"):
        messenger.send_group_message(room_id, "合成看板", metadata={"message_type": "game_board"})


@pytest.mark.parametrize(("reply", "receipt"), [
    ({"ok": True, "contact_id": "guest", "message_id": "confirmed-message"}, "confirmed-message"),
    ({"ok": True, "contact_id": "guest", "deduplicated": True}, "stable-notice"),
    ({"ok": True, "contact_id": "guest", "message_id": "provisional", "delivery_uncertain": True, "deduplicated": True}, None),
    ({"ok": True, "contact_id": "guest", "message_id": "queued-id", "send_state": "queued"}, None),
    ({"ok": True, "contact_id": "guest"}, None),
    ({"ok": True, "contact_id": "other-guest", "message_id": "confirmed-message"}, None),
])
@pytest.mark.parametrize("message_type", ["group_game_full_notice", "late_arrival_question", "late_arrival_update"])
def test_private_notice_requires_actual_bridge_receipt(local_agent_http, monkeypatch, reply, receipt, message_type):
    """精确业务私聊使用稳定发送键，排队和不确定结果从不冒充已交付。"""
    app, runtime = local_agent_http.app, local_agent_http.runtime
    room = "notices@chatroom"
    runtime.store.upsert_group_room_policy(app.GroupRoomPolicy(room_id=room))
    monkeypatch.setattr(app, "agent_wechat_group_managed_paused", lambda _room: False)
    calls = []

    def bridge(path, *, payload=None, timeout_seconds):
        calls.append((path, payload))
        if path == "/health":
            return {"send_channel_enabled": True, "auto_send_reply": True}
        return reply

    monkeypatch.setattr(app, "request_local_json", bridge)
    messenger = app.WechatyGroupMessenger(runtime)
    meta = {"origin_room_id": room, "draft_id": "stable-notice", "message_type": message_type}
    if receipt:
        assert messenger.send_private_message("guest", "人齐了，七点开。", metadata=meta) == receipt
    else:
        with pytest.raises(RuntimeError, match="bridge"):
            messenger.send_private_message("guest", "人齐了，七点开。", metadata=meta)
    assert calls[-1][1]["draft_id"] == calls[-1][1]["source_trace_id"] == "stable-notice"
    assert calls[-1][1]["exact_target"] is True


@pytest.mark.parametrize("health", [{"transport": "agent-wechat"}, {"adapter": "agent-wechat"}])
def test_full_table_notice_defers_native_proactive_delivery(local_agent_http, monkeypatch, health):
    """原生群来话回复许可不能用于主动满桌私信。"""
    app, runtime = local_agent_http.app, local_agent_http.runtime
    room = "native@chatroom"
    runtime.store.upsert_group_room_policy(app.GroupRoomPolicy(room_id=room))
    monkeypatch.setattr(app, "agent_wechat_group_managed_paused", lambda _room: False)

    def bridge(path, *, payload=None, timeout_seconds):
        assert path == "/health"
        return {"send_channel_enabled": True, "auto_send_reply": True, **health}

    monkeypatch.setattr(app, "request_local_json", bridge)
    messenger = app.WechatyGroupMessenger(runtime)
    with pytest.raises(app.ScheduledTaskDeferred, match="native_proactive_unsupported"):
        messenger.send_private_message("guest", "人齐了，七点开。", metadata={
            "origin_room_id": room, "draft_id": "stable-notice", "message_type": app.FULL_TABLE_NOTICE_TASK_TYPE,
        })


def test_full_table_notice_rechecks_recipient_after_bridge_health(local_agent_http, monkeypatch):
    """从生成到桥接健康检查间若收件人会话已变，绝不启动旧地址外发。"""
    app, runtime = local_agent_http.app, local_agent_http.runtime
    room = "notice@chatroom"
    runtime.store.upsert_group_room_policy(app.GroupRoomPolicy(room_id=room))
    monkeypatch.setattr(app, "agent_wechat_group_managed_paused", lambda _room: False)

    def bridge(path, *, payload=None, timeout_seconds):
        assert path == "/health"
        return {"send_channel_enabled": True, "auto_send_reply": True}

    monkeypatch.setattr(app, "request_local_json", bridge)
    changed = app.ChannelIdentity(channel="wechaty", external_user_id="guest", customer_id="guest", public_name="顾客",
                                  private_conversation_id="changed-conversation", can_private_message=True, is_friend=True)
    messenger = app.WechatyGroupMessenger(runtime, publication_guard=lambda: changed)
    with pytest.raises(app.ScheduledTaskDeferred, match="recipient_changed"):
        messenger.send_private_message("guest", "人齐了，七点开。", metadata={
            "origin_room_id": room, "draft_id": "stable-notice", "message_type": app.FULL_TABLE_NOTICE_TASK_TYPE,
            "conversation_id": "older-conversation",
        })


@pytest.mark.parametrize("explicit_management", [False, True])
def test_startup_revokes_queued_native_board_without_revoking_auto_reply(
    local_agent_http, tmp_path, monkeypatch, explicit_management,
):
    """旧托管撤销后不得发布排队看板，逐群托管和回复授权仍按各自来源计算。"""
    import json
    from mahjong_agent_runtime.models import now

    app, store = local_agent_http.app, local_agent_http.runtime.store
    room = "123@chatroom"
    rule = {"thread_id": room, "label": "测试群", "mode": "allowlist", "auto_reply": True,
            "auto_reply_at": "2025-01-01T00:00:00Z"}
    if explicit_management:
        rule.update(managed=True, managed_at="2025-01-01T00:00:00Z")
    permissions = tmp_path / "permissions.json"
    permissions.write_text(json.dumps({"account_id": "fixture", "group_permissions": [rule]}), encoding="utf-8")
    monkeypatch.setenv("MAHJONG_AGENT_WECHAT_OUTBOUND_ALLOWLIST_PATH", str(permissions))
    monkeypatch.setenv("MAHJONG_WECHATY_MANAGED_ROOMS_PATH", str(tmp_path / "absent"))
    monkeypatch.setenv("MAHJONG_WECHATY_MANAGED_ROOM_IDS", room)
    monkeypatch.setenv("MAHJONG_WECHATY_MANAGED_ROOM_BOARD_ENABLED", "true")
    monkeypatch.setenv("MAHJONG_WECHATY_MANAGED_ROOM_OUTBOUND_ENABLED", "true")
    store.upsert_group_room_policy(app.GroupRoomPolicy(room_id=room, channel="agent-wechat"))
    app.synchronize_managed_room_policies(store)
    assert store.get_group_room_policy(room).outbound_enabled
    task, _ = store.ensure_group_board_publish_task(room_id=room, due_at=now(), trace_id="pending-board")
    monkeypatch.setenv("MAHJONG_WECHATY_MANAGED_ROOM_IDS", "")
    monkeypatch.setenv("MAHJONG_WECHATY_MANAGED_ROOM_OUTBOUND_ENABLED", "false")
    app.synchronize_managed_room_policies(store)
    policy = store.get_group_room_policy(room)
    assert policy.channel == "agent-wechat" and policy.managed is explicit_management
    assert not policy.board_enabled and not policy.outbound_enabled
    assert app.agent_wechat_group_permission_rule(room, "fixture")["auto_reply"] is True
    monkeypatch.setattr(app, "get_group_message_handler", lambda *args, **kwargs: pytest.fail("撤权后不能发布"))
    with pytest.raises(app.ScheduledTaskDeferred, match="group_board_policy_paused"):
        app.handle_due_scheduled_agent_task(task, "after-revocation")


def test_unauthorized_native_group_cannot_enter_private_routing(local_agent_http, tmp_path, monkeypatch):
    """没有群授权文件时，原生群默认只留证据；精确旧观察名单仍可做只读分析。"""
    import json
    from urllib.request import Request, urlopen

    context = local_agent_http
    app = context.app
    room_id = "123@chatroom"
    for key in ("MAHJONG_WECHATY_MANAGED_ROOMS_PATH", "MAHJONG_WECHATY_OBSERVE_ONLY_ROOMS_PATH",
                "MAHJONG_AGENT_WECHAT_GROUP_REPLY_POLICY_PATH", "MAHJONG_AGENT_WECHAT_TOPIC_OBSERVE_PATH"):
        monkeypatch.setenv(key, str(tmp_path / "missing-legacy-file.json"))
    for key in ("MAHJONG_WECHATY_MANAGED_ROOM_IDS", "MAHJONG_WECHATY_MANAGED_ROOM_TOPICS",
                "MAHJONG_WECHATY_OBSERVE_ONLY_ROOM_IDS", "MAHJONG_WECHATY_OBSERVE_ONLY_ROOM_TOPICS"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("MAHJONG_AGENT_WECHAT_ROUTE_SCOPE", "incoming_only")
    monkeypatch.setenv("MAHJONG_WECHATY_AUTO_ROUTE_TO_AGENT", "true")
    monkeypatch.setenv("MAHJONG_AGENT_WECHAT_INPUT_AGGREGATION_ENABLED", "true")
    monkeypatch.setattr(app, "route_user_message_with_aggregation", lambda *a, **kw: pytest.fail("群聊不应进入私聊聚合"))
    classified = []

    def analyze(message, **kwargs):
        classified.append(message.message_id)
        return {"action": "process_business"}

    monkeypatch.setattr(app, "run_wechaty_input_gate", analyze)

    def post(message_id, *, is_room=True):
        kind = "room" if is_room else "contact"
        payload = {
            "is_room": is_room, "room": {"id": room_id} if is_room else None,
            "conversation_id": f"wechaty:{kind}:{room_id}", "message_id": message_id,
            "source_message_id": message_id, "sender_id": "wxid_sample", "text": "合成消息", "message_type": 7,
            "payload": {"threadId": room_id, "account_id": "sample-account", "direction": "incoming"},
        }
        request = Request(f"{context.base}/api/channels/agent-wechat/raw", headers=context.headers,
                          data=json.dumps(payload).encode())
        with urlopen(request, timeout=5) as response:
            return json.load(response)["route_result"]

    for result in (post("unconfigured-group"), post("mislabeled-group", is_room=False)):
        assert result["observe_only"] and not result["routed_to_agent"]
        assert result["agent_result"] is None and not result.get("observation")
    assert classified == []

    monkeypatch.setenv("MAHJONG_WECHATY_OBSERVE_ONLY_ROOM_IDS", room_id)
    named = post("named-observer")
    assert named["observe_only"] and named["agent_result"] is None
    assert named["observation"]["state_mutation_allowed"] is False
    assert named["observation"]["outbound_allowed"] is False
    assert classified == ["named-observer"] and not context.client.calls
    assert len(context.runtime.store.list_channel_observations(channel="agent-wechat")) == 3


def test_agent_wechat_group_auto_reply_has_independent_scope(tmp_path, monkeypatch):
    """单群授权只允许经审查的当期业务回复，未知群和旧消息保留为观察。"""
    import json
    from types import SimpleNamespace

    app = load_app_module()
    room_id = "123@chatroom"
    policy = tmp_path / "group-replies.json"
    policy.write_text(json.dumps({
        "account_id": "sample-account",
        "room_ids": [room_id],
        "enabled_at": "2026-01-02T11:00:00Z",
        "replay_message_id": "msg-1",
    }))
    private_policy = tmp_path / "private-contact-policy.json"
    private_policy.write_text(json.dumps({
        "account_id": "sample-account", "managed_direct": True, "recipients": [], "observed": [],
        "group_permissions": [{"thread_id": "321@chatroom", "label": "手动发送群", "mode": "allowlist"}],
    }), encoding="utf-8")
    monkeypatch.setenv("MAHJONG_AGENT_WECHAT_OUTBOUND_ALLOWLIST_PATH", str(private_policy))
    monkeypatch.setenv("MAHJONG_AGENT_WECHAT_ACCOUNT", "sample-account")
    monkeypatch.setenv("MAHJONG_AGENT_WECHAT_GROUP_REPLY_POLICY_PATH", str(policy))
    monkeypatch.setattr(app, "TRACE_PATH", tmp_path / "trace.jsonl")
    monkeypatch.setattr(app, "route_scope_for_channel", lambda _: "self_only")
    monkeypatch.setattr(app, "wechaty_agent_whitelist_hits", lambda _: [])
    monkeypatch.setattr(app, "wechaty_managed_room_hits", lambda _: [])
    monkeypatch.setattr(app, "wechaty_observe_only_room_hits", lambda _: [])
    monkeypatch.setattr(app, "get_runtime", lambda: SimpleNamespace(trace_recorder=InMemoryTraceRecorder()))
    monkeypatch.setattr(app, "run_wechaty_input_gate", lambda *args, **kwargs: pytest.fail("定向群无需重复分流"))
    intent = "query"
    reviewed = []

    def classify(*args, **kwargs):
        return {"intent": intent}

    def review(message, **kwargs):
        reviewed.append(message.message_id)
        return "你大概几点方便？"

    monkeypatch.setattr(app, "agent_wechat_group_reply_topic", classify)
    monkeypatch.setattr(app, "reviewed_agent_wechat_group_reply", review)

    def route(room=room_id, trace="scope", **raw_overrides):
        return app.route_channel_raw_to_agent({
            "is_room": True,
            "room": {"id": room},
            "message_id": "msg-1",
            "source_message_id": "msg-1",
            "sender_id": "sample-sender",
            "text": "老板明天有局吗？",
            "payload": {
                "threadId": room, "account_id": "sample-account", "direction": "incoming",
                "native_type": 1, "createdAt": "2026-01-02T12:00:00Z", **raw_overrides,
            },
        }, trace_id=trace, channel="agent-wechat")

    result = route()
    assert result["observe_only"] is True
    assert result["agent_result"] is None
    assert result["observation"]["state_mutation_allowed"] is False
    assert result["scoped_group_reply"] == {
        "room_id": room_id, "source_message_id": "msg-1", "text": "你大概几点方便？",
    }
    intent = "chitchat"
    assert route()["scoped_group_reply"] == {}
    for denied in (
        route(room="321@chatroom"),  # 只加入外发白名单，不附带定向回复授权。
        route(account_id="other"),
        route(threadId="321@chatroom"),
        route(direction="outgoing"),
        route(createdAt="2026-01-01T12:00:00Z"),
    ):
        assert denied["observe_only"] is True
        assert not denied.get("scoped_group_reply")
    assert reviewed == ["msg-1"]


def test_agent_wechat_group_management_and_auto_reply_take_effect_independently(local_agent_http, tmp_path, monkeypatch):
    """真实入站在分别授权的时间点进入对应路径，使用公开审查回复且不新授予看板外发。"""
    import json
    from types import SimpleNamespace
    from urllib.request import Request, urlopen

    context = local_agent_http
    app = context.app
    room_id = "123@chatroom"
    account = "sample-account"
    policy_path = tmp_path / "contact_permissions.local.json"
    scoped_policy_path = tmp_path / "legacy-group-replies.json"
    scoped_policy_path.write_text(json.dumps({
        "account_id": account, "room_ids": [room_id], "enabled_at": "2026-01-02T10:00:00Z",
    }), encoding="utf-8")
    monkeypatch.setenv("MAHJONG_AGENT_WECHAT_OUTBOUND_ALLOWLIST_PATH", str(policy_path))
    monkeypatch.setenv("MAHJONG_AGENT_WECHAT_GROUP_REPLY_POLICY_PATH", str(scoped_policy_path))
    monkeypatch.setenv("MAHJONG_WECHATY_MANAGED_ROOMS_PATH", str(tmp_path / "missing-managed.json"))
    monkeypatch.setenv("MAHJONG_WECHATY_MANAGED_ROOM_IDS", "321@chatroom")
    monkeypatch.setenv("MAHJONG_WECHATY_MANAGED_ROOM_TOPICS", "")
    monkeypatch.setenv("MAHJONG_WECHATY_MANAGED_ROOM_OUTBOUND_ENABLED", "true")
    monkeypatch.setattr(app, "route_scope_for_channel", lambda _: "self_only")
    monkeypatch.setattr(app, "request_local_json", lambda *args, **kwargs: pytest.fail("不能调用真实外发适配器"))
    handled = []
    classified = []
    reviewed = []

    def classify(*, message, **kwargs):
        classified.append(message.message_id)
        return {"intent": "query", "topic_action": "none", "public_summary": {}}

    topic_classifier = SimpleNamespace(classify=classify, max_candidates=5)
    monkeypatch.setattr(app, "SemanticTopicClassifier", lambda *args, **kwargs: topic_classifier)

    def set_group_permissions(managed, auto_reply):
        policy_path.write_text(json.dumps({
            "account_id": account, "recipients": [], "observed": [],
            "group_permissions": [{
                "thread_id": room_id, "label": "示例群", "mode": "inherit", "managed": managed, "auto_reply": auto_reply,
                "managed_at": "2026-01-02T11:00:00Z", "auto_reply_at": "2026-01-02T12:00:00Z",
            }],
        }), encoding="utf-8")

    def group_handler(_, *, suppress_group_reply=False):
        def handle(message, *, trace_id):
            handled.append((message.message_id, suppress_group_reply))
            app.TopicRoutingService(context.runtime.store, topic_classifier).classify(message, trace_id=trace_id)
            return SimpleNamespace(action="agent_loop", game_id=None, reply="托管内部结果", detail={})

        return SimpleNamespace(handle=handle)

    def review(message, **kwargs):
        reviewed.append(message.message_id)
        return "你大概几点方便？"

    monkeypatch.setattr(app, "get_group_message_handler", group_handler)
    monkeypatch.setattr(app, "reviewed_agent_wechat_group_reply", review)

    def post(message_id, created_at, *, conversation_room=room_id):
        payload = {
            "is_room": True, "room": {"id": room_id}, "conversation_id": f"wechaty:room:{conversation_room}",
            "message_id": message_id, "source_message_id": message_id, "sender_id": "wxid_sample",
            "text": "老板明天有局吗？", "message_type": 7,
            "payload": {"threadId": room_id, "account_id": account, "direction": "incoming",
                        "native_type": 1, "createdAt": created_at},
        }
        request = Request(f"{context.base}/api/channels/agent-wechat/raw", headers=context.headers,
                          data=json.dumps(payload).encode())
        with urlopen(request, timeout=5) as response:
            return json.load(response)["route_result"]

    set_group_permissions(True, True)
    early = post("before-both", "2026-01-02T10:59:00Z")
    assert early["observe_only"] is True and not early.get("scoped_group_reply")
    assert context.runtime.store.get_group_room_policy(room_id) is None
    assert handled == reviewed == []

    mid = post("manage-only", "2026-01-02T11:30:00Z")
    assert mid["managed_group"] is True and not mid.get("scoped_group_reply")
    assert handled == [("manage-only", True)] and not reviewed
    stored_policy = context.runtime.store.get_group_room_policy(room_id)
    assert stored_policy.managed and stored_policy.board_enabled and not stored_policy.outbound_enabled
    assert stored_policy.channel == "agent-wechat"

    both = post("both", "2026-01-02T12:30:00Z")
    assert both["managed_group"] and both["agent_result"] is None
    assert both["scoped_group_reply"] == {
        "room_id": room_id, "source_message_id": "both", "text": "你大概几点方便？",
    }
    forged = post("wrong-group-conversation", "2026-01-02T12:31:00Z", conversation_room="321@chatroom")
    assert forged["observe_only"] and not forged.get("scoped_group_reply")

    monkeypatch.setenv("MAHJONG_WECHATY_MANAGED_ROOM_IDS", room_id)
    set_group_permissions(False, True)
    reply = post("explicit-reply-only", "2026-01-02T12:31:00Z")
    assert not reply.get("managed_group") and reply["scoped_group_reply"]["source_message_id"] == "explicit-reply-only"
    set_group_permissions(True, False)
    manage = post("explicit-manage-only", "2026-01-02T12:32:00Z")
    assert manage["managed_group"] and not manage.get("scoped_group_reply")
    set_group_permissions(False, False)
    neither = post("explicit-neither", "2026-01-02T12:33:00Z")
    assert neither["observe_only"] and not neither.get("scoped_group_reply")
    assert handled == [("manage-only", True), ("both", True), ("explicit-manage-only", True)]
    assert classified == ["manage-only", "both", "explicit-reply-only", "explicit-manage-only"]
    assert reviewed == ["both", "explicit-reply-only"]
    assert context.app.AGENT_WECHAT_RAW_LOG_PATH.read_text(encoding="utf-8").count("\n") == 7


def test_trace_inspector_mounted_in_main_agent_app(local_agent_http):
    """主应用启动后应同时提供 /trace-inspector 排查工作台与受鉴权的排查 API。"""
    import json
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen

    context = local_agent_http
    # 1. 开发者后台应提供进入 Trace 排查工作台的导航入口
    with urlopen(context.base + "/developer", timeout=5) as resp:
        dev_html = resp.read().decode("utf-8")
    assert 'href="/trace-inspector"' in dev_html

    # 2. /trace-inspector 页面应正常渲染并注入主应用 API 前缀与返回链接
    with urlopen(context.base + "/trace-inspector", timeout=5) as resp:
        page_html = resp.read().decode("utf-8")
    assert resp.status == 200
    assert '"/api/trace-inspector"' in page_html
    assert '"/developer"' in page_html

    # 3. API 必须走主应用鉴权，未授权返回 401，授权后返回完整能力与案例列表
    with pytest.raises(HTTPError) as unauth:
        urlopen(context.base + "/api/trace-inspector/capabilities", timeout=5)
    assert unauth.value.code == 401

    with urlopen(Request(context.base + "/api/trace-inspector/capabilities", headers=context.headers), timeout=5) as resp:
        caps = json.loads(resp.read().decode("utf-8"))
    assert caps["ok"] is True
    assert {"configured_llm", "antigravity", "codex", "external"} <= set(caps["capabilities"].keys())

    with urlopen(Request(context.base + "/api/trace-inspector/cases?only_failed=true&limit=5", headers=context.headers), timeout=5) as resp:
        cases = json.loads(resp.read().decode("utf-8"))
    assert cases["ok"] is True
    assert isinstance(cases["cases"], list)

    with urlopen(Request(context.base + "/api/runtime", headers=context.headers), timeout=5) as resp:
        runtime_info = json.loads(resp.read().decode("utf-8"))
    assert "/trace-inspector" in runtime_info["endpoints"]["trace_inspector"]
