"""HTTP 路由与控制台接口处理器模块。

本模块从 ``scripts/agent_runtime_app.py`` 拆离而来，集中承载 ``BaseAgentRuntimeHandler`` 的
全部 GET/POST 路由分发、鉴权、媒体代理与 JSON/HTML 响应封装。
通过类属性 ``_app_module`` 延迟读取宿主应用模块的运行时回调与配置，确保 ``src/`` 不反向
依赖 ``scripts/``，并保持对所有既有测试 ``monkeypatch`` 与 ``object.__new__`` 的 100% 兼容。
"""

from __future__ import annotations

import hashlib
import hmac
import html
import json
import logging
import os
import re
import sqlite3
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlencode, urlparse

from ..models import UserMessage
from ..runtime import AgentRuntime
from .daily_metrics import compute_daily_metrics
from .wechat_console_api import (
    WECHATY_CONTROL_ACTIONS,
    WECHATY_CONTROL_PATH,
    WECHAT_AUTOMATION_FIELDS,
    WECHAT_CONTACT_POLICY_MODES,
    WECHAT_GROUP_POLICY_MODES,
    WECHAT_MANAGED_ONLY_AUTOMATION,
    WECHAT_SETUP_PATH,
    valid_wechat_history_cursor,
)


class BaseAgentRuntimeHandler(BaseHTTPRequestHandler):
    """HTTP 通道适配器：为控制台提供 API，并把业务请求交给可信入口。

    导航：``ThreadingHTTPServer`` 会为每个请求实例化本类并自动调用 ``do_GET`` 或
    ``do_POST``，业务代码不会手动 new Handler。POST 的统一安全外壳在 ``do_POST``，
    具体端点路由在 ``_dispatch_POST``。
    """

    _app_module: Any = None
    server_version = "MahjongAgentRuntime/0.1"

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self._html(self._app_module.index_html(), set_auth_cookie=True)
            return
        if parsed.path == "/developer":
            self._html(self._app_module.developer_html(), set_auth_cookie=True)
            return
        if parsed.path == "/console.css":
            body = (self._app_module.ROOT / "scripts/static/console.css").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/css; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if parsed.path == "/wechat-permissions":
            if not self._local_contact_policy():
                self._json({"ok": False, "message": "请在本机打开微信权限管理。"}, status=403)
                return
            self._html((self._app_module.ROOT / "scripts/static/wechat_permissions.html").read_text(encoding="utf-8"), set_auth_cookie=True)
            return
        if parsed.path == "/tests":
            self._html(self._app_module.test_observability_html(), set_auth_cookie=True)
            return
        if parsed.path == "/agent-work":
            self._html((self._app_module.SCRIPTS / "static" / "agent_work.html").read_text(encoding="utf-8"), set_auth_cookie=True)
            return
        if parsed.path == "/wechat-setup":
            if not self._local_wechat_setup_request():
                self.send_error(403)
                return
            self._html((self._app_module.SCRIPTS / "static" / "wechat_setup.html").read_text(encoding="utf-8"), set_auth_cookie=True)
            return
        if parsed.path == "/simulation":
            self._html(self._app_module.simulation_dashboard_html(), set_auth_cookie=True)
            return
        if parsed.path == "/traces":
            self.send_response(302)
            self.send_header("Location", "/trace-inspector")
            self.end_headers()
            return
        if parsed.path == "/trace-inspector":
            self._html(
                self._app_module.trace_inspector_dashboard_html(api_prefix="/api/trace-inspector", back_url="/developer"),
                set_auth_cookie=True,
            )
            return
        if parsed.path == "/api/health":
            self._json({"ok": True, "runtime": "mahjong_agent_runtime"})
            return
        if not self._authorized():
            self._json({"error": "unauthorized"}, status=401)
            return
        if parsed.path == "/api/metrics/daily":
            query = parse_qs(parsed.query)
            raw_days = (query.get("days") or ["7"])[0]
            try:
                days = max(1, min(90, int(raw_days)))
            except ValueError:
                days = 7
            report = compute_daily_metrics(
                self._app_module.TRACE_PATH,
                owner_voice_dir=self._app_module.ROOT / "runtime_data" / "owner-voice",
                days=days,
            )
            self._json(report, no_store=True)
            return
        if parsed.path == "/api/channels/wechaty/preflight":
            if not self._has_wechat_control_token():
                self._json({"error": "bridge_authentication_required"}, status=403, no_store=True)
                return
            setup = self._app_module.agent_wechat_setup() or {}
            primary = os.getenv("MAHJONG_AGENT_WECHAT_ACCOUNT", "").strip()
            self._json({"ok": bool(primary), "protocol": 1, "build": self._app_module.BRIDGE_RUNTIME_BUILD,
                "primary_account": primary, "account": setup.get("account", primary),
                "revision": setup.get("revision", "initial")}, no_store=True)
            return
        if parsed.path == "/api/wechat/listener-status":
            try:
                self._json(self._app_module.request_local_json("/listener-status"), no_store=True)
            except (HTTPError, URLError, OSError, ValueError):
                self._json({"ok": False, "listener": {"ready": False, "last_error": "bridge_unavailable"}},
                           status=502, no_store=True)
            return
        if parsed.path == "/api/wechat/health":
            data, status = self._app_module.wechat_console_bridge("/health")
            if status == 200:
                fields = ("ok", "adapter", "send_channel_enabled", "auto_send_reply", "known_contact_count",
                          "known_room_count", "outbound_recipient_policy_enabled", "direct_contact_policy_enabled",
                          "contact_policy_editable")
                data = {key: data[key] for key in fields if key in data}
                if "contact_policy_editable" in data:
                    data["contact_policy_editable"] = data["contact_policy_editable"] is True and self._local_contact_policy()
            self._json(data, status=status)
            return
        if parsed.path == self._app_module.OWNER_FRIEND_DRAFTS_PATH:
            if not self._local_contact_policy():
                self._json({"ok": False, "error": "owner_workspace_local_only"}, status=403, no_store=True)
                return
            data, status = self._app_module.list_owner_friend_drafts(self._app_module.get_runtime(), call_adapter=self._app_module.request_local_json)
            self._json(data, status=status, no_store=True)
            return
        if parsed.path == "/api/wechat/contact-policy":
            if not self._local_contact_policy():
                self._json({"ok": False, "message": "请在本机控制台管理联系人权限。"}, status=403)
                return
            query = (parse_qs(parsed.query).get("query") or [""])[0]
            data, status = self._app_module.wechat_console_contact_policy(query)
            self._json(data, status=status)
            return
        if parsed.path == "/api/wechat/permission-roster":
            if not self._local_contact_policy():
                self._json({"ok": False, "message": "请在本机打开微信权限管理。"}, status=403)
                return
            params = parse_qs(parsed.query)
            data, status = self._app_module.wechat_console_permission_roster(
                params.get("view", ["policy"])[0], params.get("query", [""])[0],
                params.get("cursor", [""])[0], params.get("limit", ["40"])[0],
            )
            self._json(data, status=status)
            return
        if parsed.path in {"/api/wechat/stickers", "/api/wechat/stickers/preview"}:
            if not self._local_contact_policy():
                self._json({"ok": False, "message": "请在本机工作台查看收藏表情。"}, status=403, no_store=True)
                return
            query = parse_qs(parsed.query, keep_blank_values=True)
            if parsed.path == "/api/wechat/stickers/preview":
                self._serve_wechat_sticker_preview(query)
            elif query:
                self._json({"ok": False, "message": "收藏列表请求参数无效。"}, status=400, no_store=True)
            else:
                data, status = self._app_module.wechat_console_stickers()
                self._json(data, status=status, no_store=True)
            return
        if parsed.path == "/api/wechat/media":
            if not self._local_contact_policy():
                self._json({"ok": False, "message": "请在运行机器上打开微信会话。"}, status=403, no_store=True)
                return
            self._serve_wechat_media(parse_qs(parsed.query, keep_blank_values=True))
            return
        if parsed.path in ("/api/wechat/conversations", "/api/wechat/conversation"):
            if not self._local_contact_policy():
                self._json({"ok": False, "message": "请在运行机器上打开微信会话。"}, status=403, no_store=True)
                return
            if parsed.path == "/api/wechat/conversations":
                data, status = self._app_module.wechat_console_active_conversations(self._app_module.get_runtime())
            else:
                params = parse_qs(parsed.query)
                data, status = self._app_module.wechat_console_conversation(
                    params.get("thread_id", [""])[0], params.get("kind", [""])[0],
                    params.get("cursor", [""])[0], params.get("limit", ["40"])[0],
                )
            self._json(data, status=status, no_store=True)
            return
        if parsed.path == "/api/wechat/recipients":
            query = (parse_qs(parsed.query).get("query") or [""])[0]
            data, status = self._app_module.wechat_console_recipients(query)
            self._json(data, status=status)
            return
        if parsed.path == "/api/runtime":
            runtime = self._app_module.get_runtime()
            self._json(self._app_module.runtime_manifest(runtime))
            return
        if parsed.path == "/api/agent-work":
            query = parse_qs(parsed.query)
            selected = (query.get("selected") or [""])[0]
            self._json(self._app_module.agent_work_snapshot(self._app_module.get_runtime(), selected=selected[:260],
                include_model_io=query.get("model_io") == ["1"]), no_store=True)
            return
        if parsed.path == "/api/agent-handoffs":
            if not self._local_contact_policy():
                self._json({"ok": False, "error": "owner_workspace_local_only"}, status=403, no_store=True)
                return
            self._json({"ok": True, "items": self._app_module.owner_agent_handoffs(self._app_module.get_runtime())}, no_store=True)
            return
        if parsed.path in {WECHAT_SETUP_PATH, f"{WECHAT_SETUP_PATH}/conversations"}:
            account = (parse_qs(parsed.query).get("account") or [""])[0]
            path = "/setup" if parsed.path == WECHAT_SETUP_PATH else "/setup/conversations?" + urlencode({"account": account})
            self._wechat_setup(path)
            return
        if parsed.path == f"{WECHATY_CONTROL_PATH}/health":
            self._wechaty_control("/health")
            return
        if parsed.path == "/api/state":
            runtime = self._app_module.get_runtime()
            if parse_qs(parsed.query).get("view") == ["console"]:
                self._json(self._app_module.console_state_payload(runtime, include_room_assignment=self._local_contact_policy()), no_store=True)
                return
            self._json(
                {
                    "games": [item.to_dict() for item in runtime.store.games.values()],
                    "active_game_schedule": [item.to_dict() for item in runtime.store.active_games()],
                    "invite_drafts": [item.to_dict() for item in runtime.store.invite_drafts.values()],
                    "outbound_message_drafts": [item.to_dict() for item in runtime.store.outbound_message_drafts.values()],
                    "conversation_checkpoints": [
                        item.to_dict() for item in runtime.store.conversation_checkpoints.values()
                    ],
                    "conversation_versions": dict(runtime.store.conversation_versions),
                    "pending_input_batches": [
                        item.to_dict() for item in runtime.store.pending_input_batches.values()
                    ],
                    "scheduled_agent_tasks": [
                        item.to_dict() for item in runtime.store.scheduled_tasks.values()
                    ],
                    "customers": [item.to_dict() for item in runtime.store.customers.values()],
                    "runtime_config": self._app_module.runtime_config(runtime),
                }
            )
            return
        if parsed.path == "/api/traces":
            runtime = self._app_module.get_runtime()
            trace_id = (parse_qs(parsed.query).get("trace_id") or [""])[0]
            self._json(self._app_module.trace_payload(runtime, trace_id))
            return
        if parsed.path == "/api/logs":
            limit = int((parse_qs(parsed.query).get("limit") or ["200"])[0] or "200")
            self._json({"runtime": "mahjong_agent_runtime", "trace_log_path": str(self._app_module.TRACE_PATH), "tail": self._app_module.tail_trace_log(limit)})
            return
        channel_endpoint = self._app_module.CHANNEL_ENDPOINT_PATTERN.match(parsed.path)
        if channel_endpoint is not None:
            try:
                channel = self._app_module.normalize_channel_name(channel_endpoint.group("channel"))
            except ValueError:
                # 退役或未知通道沿用未知路由，不保留模糊匹配入口。
                self.send_error(404)
                return
            query = parse_qs(parsed.query)
            if channel_endpoint.group("action") == "raw":
                limit = int((query.get("limit") or ["100"])[0] or "100")
                log_path = self._app_module.channel_raw_log_path(channel)
                self._json(
                    {
                        "runtime": "mahjong_agent_runtime",
                        "channel": channel,
                        "raw_log_path": str(log_path),
                        "records": self._app_module.tail_jsonl(log_path, limit),
                    }
                )
                return
            limit = int((query.get("limit") or ["100"])[0] or "100")
            runtime = self._app_module.get_runtime()
            records = runtime.store.list_channel_observations(
                channel=channel,
                room_id=str((query.get("room_id") or [""])[0] or "") or None,
                room_topic_keyword=str((query.get("room_topic") or [""])[0] or "") or None,
                semantic_action=str((query.get("semantic_action") or [""])[0] or "") or None,
                limit=limit,
            )
            self._json(
                {
                    "runtime": "mahjong_agent_runtime",
                    "channel": channel,
                    "database_path": str(self._app_module.DB_PATH),
                    "count": len(records),
                    "records": records,
                }
            )
            return
        if parsed.path == "/api/badcases":
            runtime = self._app_module.get_runtime()
            self._json({"records": list(runtime.store.badcases)})
            return
        if parsed.path == "/api/test-observability":
            self._json(self._app_module.observability_payload())
            return
        if parsed.path == "/api/trace-inspector/capabilities":
            self._json({"ok": True, "capabilities": self._app_module.trace_inspector_capabilities()})
            return
        if parsed.path == "/api/trace-inspector/cases":
            query = parse_qs(parsed.query)
            only_failed = (query.get("only_failed", ["false"])[0].lower() in {"1", "true", "yes"})
            try:
                limit = min(max(int(query.get("limit", ["150"])[0]), 1), 400)
            except ValueError:
                limit = 150
            self._json({"ok": True, "cases": self._app_module.trace_inspector_scan_cases(only_failed=only_failed, limit=limit)})
            return
        if parsed.path == "/api/trace-inspector/case":
            case_id = (parse_qs(parsed.query).get("id") or [""])[0].strip()
            if not case_id:
                self._json({"ok": False, "error": "缺少参数 id"}, status=400)
                return
            detail = self._app_module.trace_inspector_case_detail(case_id)
            if detail is None:
                self._json({"ok": False, "error": f"未找到案例：{case_id}"}, status=404)
                return
            self._json({"ok": True, **detail})
            return
        if parsed.path == "/api/trace-inspector/adhoc":
            query = parse_qs(parsed.query)
            raw_path = (query.get("path") or [""])[0].strip()
            trace_id = (query.get("trace_id") or [None])[0]
            if not raw_path:
                self._json({"ok": False, "error": "缺少 trace 文件路径 path"}, status=400)
                return
            try:
                detail = self._app_module.trace_inspector_adhoc_detail(raw_path, trace_id=trace_id)
            except (FileNotFoundError, PermissionError) as exc:
                self._json({"ok": False, "error": str(exc)}, status=400)
                return
            self._json({"ok": True, **detail})
            return
        if parsed.path == "/api/simulations":
            run_id = (parse_qs(parsed.query).get("run_id") or [""])[0]
            self._json(self._app_module.simulation_observability_payload(selected_run_id=run_id))
            return
        if parsed.path == "/api/simulations/export":
            query = parse_qs(parsed.query)
            try:
                data, content_type, filename = self._app_module.simulation_transcript_export(
                    (query.get("run_id") or [""])[0],
                    format=(query.get("format") or ["markdown"])[0],
                )
            except ValueError as exc:
                self._json({"error": str(exc)}, status=400)
                return
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        self.send_error(404)

    def do_POST(self) -> None:
        """统一执行鉴权、限流、大小限制和并发保护，再进入业务端点路由。"""
        if not self._authorized():
            self._json({"error": "unauthorized"}, status=401)
            return
        if parsed.path == "/api/metrics/daily":
            query = parse_qs(parsed.query)
            raw_days = (query.get("days") or ["7"])[0]
            try:
                days = max(1, min(90, int(raw_days)))
            except ValueError:
                days = 7
            report = compute_daily_metrics(
                self._app_module.TRACE_PATH,
                owner_voice_dir=self._app_module.ROOT / "runtime_data" / "owner-voice",
                days=days,
            )
            self._json(report, no_store=True)
            return
        client_key = self.client_address[0] if self.client_address else "unknown"
        if not self._app_module.REQUEST_RATE_LIMITER.allow(client_key):
            self._json({"error": "rate_limit_exceeded"}, status=429)
            return
        try:
            length = int(self.headers.get("Content-Length") or "0")
        except ValueError:
            self._json({"error": "invalid_content_length"}, status=400)
            return
        media_capable = (urlparse(self.path).path == "/api/wechat/send"
                         and self.headers.get_content_type() == "application/json")
        request_limit = max(self._app_module.MAX_REQUEST_BYTES, self._app_module.WECHAT_MANUAL_FILE_REQUEST_BYTES) if media_capable else self._app_module.MAX_REQUEST_BYTES
        if length < 0 or length > request_limit:
            self._json(
                {"error": "request_too_large", "max_request_bytes": request_limit},
                status=413,
            )
            return
        if not self._app_module.REQUEST_SEMAPHORE.acquire(blocking=False):
            self._json({"error": "server_busy"}, status=503)
            return
        try:
            self._dispatch_POST()
        except json.JSONDecodeError:
            self._json({"error": "invalid_json"}, status=400)
        finally:
            self._app_module.REQUEST_SEMAPHORE.release()

    def _dispatch_POST(self) -> None:
        """POST 业务路由表；只应由通过统一安全外壳的 :meth:`do_POST` 调用。"""
        parsed = urlparse(self.path)
        if parsed.path == self._app_module.OWNER_FRIEND_REQUESTS_PATH:
            if not self._local_wechat_setup_request(mutation=True):
                self._json({"ok": False, "error": "owner_workspace_local_only",
                            "message": "请在本机老板工作台操作好友申请。"}, status=403, no_store=True)
                return
            payload, status = self._app_module.owner_friend_request(self._app_module.get_runtime(), self._read_json(), call_adapter=self._app_module.request_local_json)
            self._json(payload, status=status, no_store=True)
            return
        if parsed.path == self._app_module.OWNER_FRIEND_DRAFTS_PATH:
            if not self._local_wechat_setup_request(mutation=True):
                self._json({"ok": False, "error": "owner_workspace_local_only",
                            "message": "请在本机老板工作台处理好友申请草稿。"}, status=403, no_store=True)
                return
            data, status = self._app_module.owner_friend_draft_action(self._app_module.get_runtime(), self._read_json(), call_adapter=self._app_module.request_local_json)
            self._json(data, status=status, no_store=True)
            return
        if parsed.path == "/api/agent-handoffs/claim":
            if not self._local_wechat_setup_request(mutation=True):
                self._json({"ok": False, "error": "owner_workspace_local_only"}, status=403, no_store=True)
                return
            payload, status = self._app_module.claim_owner_agent_handoff(self._app_module.get_runtime(), self._read_json())
            self._json(payload, status=status, no_store=True)
            return
        if parsed.path == "/api/game-room/assign":
            if not self._local_wechat_setup_request(mutation=True):
                self._json({"ok": False, "error": "owner_workspace_local_only"}, status=403, no_store=True)
                return
            payload, status = self._app_module.owner_assign_game_room(self._app_module.get_runtime(), self._read_json())
            self._json(payload, status=status, no_store=True)
            return
        if parsed.path in {"/api/table-group/bind", "/api/table-group/confirm-departure"}:
            if not self._local_wechat_setup_request(mutation=True):
                self._json({"ok": False, "error": "owner_workspace_local_only"}, status=403, no_store=True)
                return
            handler = self._app_module.owner_bind_table_group if parsed.path.endswith("/bind") else self._app_module.owner_confirm_table_group_departure
            payload, status = handler(self._app_module.get_runtime(), self._read_json())
            self._json(payload, status=status, no_store=True)
            return
        if parsed.path == WECHAT_SETUP_PATH:
            if not self._local_wechat_setup_request(mutation=True):
                self._json({"ok": False, "error": "请从本机微信接入页面保存"}, status=403)
                return
            payload = self._read_json()
            if not isinstance(payload, dict):
                self._json({"ok": False, "error": "接入配置格式有误"}, status=400)
                return
            self._wechat_setup("/setup", payload=payload)
            return
        if parsed.path in ("/api/wechat/contact-policy", "/api/wechat/group-permission"):
            if not self._local_contact_policy():
                self._json({"ok": False, "message": "请在本机控制台管理微信权限。"}, status=403)
                return
            if self.headers.get_content_type() != "application/json":
                self._json({"ok": False, "message": "权限请求需要 JSON。"}, status=415)
                return
            body = self._read_json()
            recipient = body.get("recipient_id") if isinstance(body, dict) else None
            mode = body.get("mode") if isinstance(body, dict) else None
            group = parsed.path == "/api/wechat/group-permission"
            valid_id = self._app_module.valid_wechat_group_id(recipient) if group else self._app_module.valid_wechat_contact_id(recipient)
            allowed_modes = WECHAT_GROUP_POLICY_MODES if group else WECHAT_CONTACT_POLICY_MODES
            if not valid_id or mode not in allowed_modes:
                self._json({"ok": False, "message": "请选择有效的会话和权限。"}, status=400)
                return
            flags = {key: body[key] for key in WECHAT_AUTOMATION_FIELDS if key in body}
            if (any(not isinstance(value, bool) for value in flags.values())
                    or (mode == "observe" and any(flags.values()))
                    or (mode == "managed_only" and any(value is not WECHAT_MANAGED_ONLY_AUTOMATION[key]
                                                     for key, value in flags.items()))
                    or (not group and flags.get("managed") is False and flags.get("auto_reply") is True)):
                self._json({"ok": False, "message": "请检查托管与自动回复设置。"}, status=400)
                return
            selection = {"recipient_id": recipient, "mode": mode, **flags}
            data, status = (self._app_module.wechat_console_set_group_permission(selection) if group
                            else self._app_module.wechat_console_contact_policy(selection=selection))
            self._json(data, status=status)
            return
        if parsed.path in ("/api/wechat/recipients/refresh", "/api/wechat/contact-policy/refresh"):
            from_permission_list = parsed.path == "/api/wechat/contact-policy/refresh"
            if from_permission_list and not self._local_contact_policy():
                self._json({"ok": False, "message": "请在本机微信权限管理页面刷新联系人资料。"}, status=403)
                return
            if from_permission_list and self.headers.get_content_type() != "application/json":
                self._json({"ok": False, "message": "资料刷新请求需要 JSON。"}, status=415)
                return
            data, status = self._app_module.refresh_wechat_console_recipient(self._read_json(), from_permission_list=from_permission_list)
            self._json(data, status=status)
            return
        if (parsed.path in {"/api/wechat/send", "/api/wechat/send-channel", "/api/wechat/auto-send"}
                and (os.getenv("MAHJONG_WECHATY_CONTROL_TRANSPORT") == "bridge"
                     or not os.getenv("MAHJONG_WECHATY_OUTBOUND_TOKEN", "").strip())
                and self._app_module.bridge_control_token() and not self._has_wechat_control_token()):
            self._json({"ok": False, "error": "bridge_control_token_required",
                        "message": "发送或切换开关需要微信桥接控制密钥。"}, status=403)
            return
        if parsed.path == "/api/wechat/send":
            payload = self._read_json()
            # 额外的请求体空间只供图片/文件使用；文字仍受原有配置约束。
            image_request = isinstance(payload, dict) and "image" in payload
            file_request = isinstance(payload, dict) and "file" in payload
            if image_request and self.headers.get_content_type() != "application/json":
                self._json({"error": "wechat_image_json_required", "message": "发送图片需要 JSON 请求。"}, status=415)
                return
            if file_request and self.headers.get_content_type() != "application/json":
                self._json({"error": "wechat_file_json_required", "message": "发送文件需要 JSON 请求。"}, status=415)
                return
            if isinstance(payload, dict) and "sticker_id" in payload and self.headers.get_content_type() != "application/json":
                self._json({"error": "wechat_sticker_json_required", "message": "发送表情需要 JSON 请求。"}, status=415)
                return
            request_limit = (
                self._app_module.WECHAT_MANUAL_FILE_REQUEST_BYTES if file_request
                else self._app_module.WECHAT_MANUAL_IMAGE_REQUEST_BYTES if image_request
                else self._app_module.MAX_REQUEST_BYTES
            )
            if int(self.headers.get("Content-Length") or "0") > request_limit:
                self._json({"error": "request_too_large", "max_request_bytes": request_limit}, status=413)
                return
            data, status = self._app_module.send_wechat_console_message(self._app_module.get_runtime(), payload)
            self._json(data, status=status, no_store=True)
            return
        if parsed.path in {"/api/wechat/send-channel", "/api/wechat/auto-send"}:
            payload = self._read_json()
            if not isinstance(payload, dict) or not isinstance(payload.get("enabled"), bool):
                self._json({"ok": False, "error": "enabled_required", "message": "缺少开关状态。"}, status=400)
                return
            data, status = self._app_module.wechat_console_bridge(parsed.path.removeprefix("/api/wechat"),
                                                 payload={"enabled": payload["enabled"]})
            self._json(data, status=status)
            return
        if parsed.path == "/api/input-batches/result":
            runtime = self._app_module.get_runtime()
            payload = self._read_json()
            batch_id = str(payload.get("batch_id") or "").strip()
            if not batch_id:
                self._json({"error": "batch_id_required"}, status=400)
                return
            try:
                result = self._app_module.input_batch_result_payload(runtime, batch_id)
            except KeyError:
                self._json({"error": "input_batch_not_found"}, status=404)
                return
            self._json_runtime_reply(runtime, result)
            return
        if parsed.path == "/api/message":
            runtime = self._app_module.get_runtime()
            payload = self._read_json()
            message, missing_fields = self._app_module.build_api_user_message(payload)
            if message is None:
                self._json(
                    {
                        "error": "missing_required_fields",
                        "missing_fields": missing_fields,
                        "message": "conversation_id、sender_id、sender_name 和 text 必须由调用方明确提供。",
                    },
                    status=400,
                )
                return
            if message.message_id is None:
                idempotency_key = self.headers.get("Idempotency-Key", "").strip()
                if not idempotency_key:
                    self._json(
                        {
                            "error": "message_id_required",
                            "message": "message_id 或 Idempotency-Key 请求头至少提供一个。",
                        },
                        status=400,
                    )
                    return
                message = UserMessage(
                    conversation_id=message.conversation_id,
                    sender_id=message.sender_id,
                    sender_name=message.sender_name,
                    text=message.text,
                    message_id=f"api_{hashlib.sha256(idempotency_key.encode('utf-8')).hexdigest()[:24]}",
                    quoted_message=message.quoted_message,
                    metadata=message.metadata,
                )
            trace_id = str(payload.get("trace_id") or f"trace_api_{os.urandom(6).hex()}")
            runtime.trace_recorder.record(trace_id, "console_message_received", {
                "source_message_id": message.message_id,
                "sender_name": message.sender_name, "text": message.text,
            })
            aggregate_fragments = bool(payload.get("aggregate_fragments")) or self._app_module.input_aggregation_enabled("api")
            if aggregate_fragments:
                route_result = self._app_module.route_user_message_with_aggregation(
                    runtime,
                    message,
                    trace_id=trace_id,
                    channel="api",
                    audit={
                        "channel": "api",
                        "conversation_id": message.conversation_id,
                        "sender_id": message.sender_id,
                    },
                )
                agent_result = route_result.get("agent_result")
                if isinstance(agent_result, dict):
                    self._json_runtime_reply(runtime,
                        {
                            **agent_result,
                            "input_status": route_result.get("input_status"),
                            "waiting_for_more_input": bool(route_result.get("waiting_for_more_input")),
                            "background_processing": bool(route_result.get("background_processing")),
                            "poll_batch_id": str(
                                (route_result.get("input_batch") or {}).get("batch_id") or ""
                            ),
                            "input_batch": route_result.get("input_batch"),
                        }
                    )
                else:
                    self._json(
                        {
                            "trace_id": trace_id,
                            "conversation_id": message.conversation_id,
                            "final_reply": "",
                            "actions": [],
                            "tool_results": [],
                            "state_transitions": [],
                            "input_status": route_result.get("input_status"),
                            "waiting_for_more_input": bool(route_result.get("waiting_for_more_input")),
                            "background_processing": bool(route_result.get("background_processing")),
                            "poll_batch_id": str(
                                (route_result.get("input_batch") or {}).get("batch_id") or ""
                            ),
                            "input_batch": route_result.get("input_batch"),
                        }
                    )
                return
            result = runtime.handle_user_message(message, trace_id=trace_id)
            self._json_runtime_reply(runtime, result.to_dict())
            return
        if parsed.path == "/api/message-references/link":
            runtime = self._app_module.get_runtime()
            payload = self._read_json()
            self._json(self._app_module.link_delivered_message_reference(runtime, payload))
            return
        channel_post = self._app_module.CHANNEL_RAW_ENDPOINT_PATTERN.match(parsed.path)
        if channel_post is not None:
            try:
                channel = self._app_module.normalize_channel_name(channel_post.group("channel"))
            except ValueError:
                self.send_error(404)
                return
            payload = self._read_json()
            if payload.get("event_type") == self._app_module.WECHATY_ROOM_DEPARTURE_EVENT and not self._has_wechat_control_token():
                # 普通 Runtime 凭证也发放给工作台，只有独立桥接令牌能提交可能释放席位的事件。
                self._json({"error": "bridge_authentication_required"}, status=403)
                return
            if channel == "wechaty" and payload.get("platform_name") == "agent-wechat":
                if not self._has_wechat_control_token():
                    self._json({"error": "bridge_authentication_required"}, status=403)
                    return
                primary = os.getenv("MAHJONG_AGENT_WECHAT_ACCOUNT", "").strip()
                if not primary or payload.get("agent_wechat_primary_account") != primary:
                    self._json({"error": "bridge_primary_account_mismatch",
                                "message": "Runtime 和微信桥接必须配置同一个 MAHJONG_AGENT_WECHAT_ACCOUNT"},
                               status=409)
                    return
                setup = self._app_module.agent_wechat_setup()
                if setup is not None and not self._app_module.agent_wechat_ingress_mode(payload, setup):
                    self._json({"error": "outside_active_wechat_setup"}, status=403)
                    return
                if setup is None and payload.get("agent_wechat_account") != primary:
                    self._json({"error": "outside_active_wechat_setup"}, status=403)
                    return
            if channel == "agent-wechat" and self.headers.get("Prefer", "").strip().lower() == "respond-async":
                ingress = getattr(self.server, "channel_ingress_worker", None)
                if ingress is None:
                    self._json({"ok": False, "error": "channel ingress worker unavailable"}, status=503)
                    return
                try:
                    accepted = self._app_module.queue_agent_wechat_raw(
                        self._app_module.get_runtime(), payload,
                        deferred_reply=self.headers.get("X-Mahjong-Agent-Wechat-Deferred-Reply") == "1",
                    )
                except (sqlite3.Error, OSError):
                    logging.getLogger(__name__).exception("Could not store WeChat ingress")
                    self._json({"ok": False, "error": "channel ingress storage unavailable"}, status=503)
                    return
                ingress.wake()
                self._json(accepted, status=202)
                return
            self._json(self._app_module.ingest_channel_raw_message(channel, payload))
            return
        if parsed.path in WECHATY_CONTROL_ACTIONS:
            if not self._has_wechat_control_token():
                self._json({"ok": False, "error": "需要微信控制密钥"}, status=403)
                return
            payload = self._read_json()
            if not isinstance(payload, dict):
                self._json({"ok": False, "error": "invalid_control_payload"}, status=400)
                return
            self._wechaty_control(WECHATY_CONTROL_ACTIONS[parsed.path], payload=payload)
            return
        if parsed.path == "/api/channels/wechaty/delivery-observation":
            if not self._has_wechat_control_token():
                self._json({"ok": False, "error": "bridge_authentication_required"}, status=403)
                return
            try:
                trace_id, data = self._app_module.delivery_observation(self._read_json())
            except ValueError:
                self._json({"error": "invalid_delivery_observation"}, status=400)
                return
            self._app_module.get_runtime().trace_recorder.record(trace_id, "wechaty_bridge_delivery", data)
            self._json({"ok": True})
            return
        if parsed.path == "/api/invite-drafts/action":
            runtime = self._app_module.get_runtime()
            payload = self._read_json()
            try:
                self._json(self._app_module.handle_invite_draft_action(runtime, payload))
            except ValueError as exc:
                self._json({"ok": False, "error": str(exc)}, status=400)
            except (RuntimeError, HTTPError, URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
                self._json(
                    {"ok": False, "error_type": type(exc).__name__, "error": str(exc)},
                    status=503,
                )
            return
        if parsed.path == "/api/badcases":
            runtime = self._app_module.get_runtime()
            payload = self._read_json()
            self._json(self._app_module.record_manual_badcase(runtime, payload))
            return
        if parsed.path == "/api/reset-state":
            runtime = self._app_module.get_runtime()
            payload = self._read_json()
            self._json(self._app_module.reset_runtime_state(runtime, payload))
            return
        if parsed.path == "/api/test-observability/run":
            payload = self._read_json()
            suite = str(payload.get("suite") or "").strip()
            try:
                result = self._app_module.run_fixed_suite(suite)
            except ValueError as exc:
                self._json({"ok": False, "error": str(exc)}, status=400)
                return
            status = 200 if result["ok"] else (409 if result.get("return_code") == 409 else 500)
            self._json(result, status=status)
            return
        if parsed.path == "/api/simulations/control":
            payload = self._read_json()
            action = str(payload.get("action") or "").strip().lower()
            try:
                if action == "clear_history":
                    result = self._app_module.update_simulation_control(action, confirm=payload.get("confirm") is True)
                else:
                    result = self._app_module.update_simulation_control(action)
            except ValueError as exc:
                self._json({"ok": False, "error": str(exc)}, status=400)
                return
            status = 200 if result.get("ok") else (409 if result.get("return_code") == 409 else 503)
            self._json(result, status=status)
            return
        if parsed.path == "/api/simulations/manual":
            from manual_simulation import handle_manual_simulation
            try:
                result = handle_manual_simulation(self._read_json(), background_stake_confirmations=True)
            except ValueError as exc:
                self._json({"ok": False, "error": str(exc)}, status=400)
                return
            except Exception as exc:
                self._json({"ok": False, "error": "手动测试暂时未完成，可重试或查看执行记录", "error_type": type(exc).__name__}, status=503)
                return
            self._json(result)
            return
        if parsed.path == "/api/simulations/reviews":
            payload = self._read_json()
            try:
                result = self._app_module.save_simulation_review(
                    str(payload.get("run_id") or ""), payload.get("sequence"),
                    str(payload.get("verdict") or ""), payload.get("note", ""),
                )
            except ValueError as exc:
                self._json({"ok": False, "error": str(exc)}, status=400)
                return
            self._json(result)
            return
        if parsed.path == "/api/trace-inspector/analyze":
            payload = self._read_json()
            provider = str(payload.get("provider") or "configured_llm").strip().lower()
            case_id = str(payload.get("case_id") or "").strip()
            adhoc_path = str(payload.get("adhoc_path") or "").strip()
            try:
                if adhoc_path:
                    detail = self._app_module.trace_inspector_adhoc_detail(adhoc_path)
                    case_id = detail["case"]["id"]
                else:
                    detail = self._app_module.trace_inspector_case_detail(case_id)
                if detail is None:
                    self._json({"ok": False, "error": f"未找到案例：{case_id}"}, status=404)
                    return
                if provider in {"configured_llm", "deepseek"}:
                    entry = self._app_module.trace_inspector_llm_analysis(case_id, detail["trace"])
                elif provider in {"antigravity", "codex", "external"}:
                    entry = self._app_module.trace_inspector_cli_analysis(provider, case_id, detail["trace"])
                else:
                    self._json({"ok": False, "error": f"不支持的分析来源：{provider}"}, status=400)
                    return
                self._json({"ok": True, "analysis": entry})
            except Exception as exc:  # noqa: BLE001
                self._json({"ok": False, "error": str(exc)}, status=500)
            return
        if parsed.path == "/api/trace-inspector/analyses/save":
            payload = self._read_json()
            case_id = str(payload.get("case_id") or "").strip()
            provider = str(payload.get("provider") or "").strip().lower()
            markdown = str(payload.get("markdown") or "").strip()
            model_label = str(payload.get("model_label") or provider).strip()
            if not case_id or not provider or not markdown:
                self._json({"ok": False, "error": "case_id、provider、markdown 均不能为空"}, status=400)
                return
            try:
                entry = self._app_module.trace_inspector_save_analysis(
                    case_id, provider, markdown=markdown, model_label=model_label, mode="manual_import"
                )
            except ValueError as exc:
                self._json({"ok": False, "error": str(exc)}, status=400)
                return
            self._json({"ok": True, "analysis": entry})
            return
        self.send_error(404)

    def log_message(self, fmt: str, *args) -> None:
        print(fmt % args)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length") or "0")
        if length <= 0:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def _wechaty_control(self, path: str, *, payload: dict | None = None) -> None:
        """鉴权后仅转发明确列出的控制命令，桥接的内部错误不会回显给页面。"""
        try:
            self._json(self._app_module.request_local_json(path, payload=payload))
        except (HTTPError, URLError, TimeoutError, OSError, json.JSONDecodeError):
            self._json({"ok": False, "error": "微信桥接不可用或拒绝了操作"}, status=502)

    def _local_wechat_setup_request(self, *, mutation: bool = False) -> bool:
        """接入目录和保存操作仅供本机，同源校验阻止第三方页面修改监听权限。"""
        host = self.headers.get("Host", "")
        if (self.client_address[0] not in {"127.0.0.1", "::1"}
                or not re.fullmatch(r"(?:127\.0\.0\.1|localhost|\[::1\])(?::[0-9]{1,5})?", host)):
            return False
        return not mutation or (
            self.headers.get("Origin") == f"http://{host}"
            and self.headers.get_content_type() == "application/json"
        )

    def _wechat_setup(self, path: str, *, payload: dict | None = None) -> None:
        """转发可恢复的配置错误，桥接配置不会写入独立通道的群授权。"""
        if not self._local_wechat_setup_request():
            self._json({"ok": False, "error": "微信接入仅在本机可用"}, status=403)
            return
        try:
            result = self._app_module.request_local_json(path, payload=payload, timeout_seconds=30)
        except HTTPError as exc:
            if exc.code in {400, 409}:
                self._json(json.loads(exc.read()), status=exc.code)
                return
            self._json({"ok": False, "error": "微信桥接不可用，请检查 AgentWechat 和账号权限"}, status=502)
            return
        except (URLError, TimeoutError, OSError, json.JSONDecodeError):
            self._json({"ok": False, "error": "微信桥接不可用，请稍后重试"}, status=502)
            return
        if payload is not None and result.get("ok") is True:
            setup = self._app_module.agent_wechat_setup()
            if setup is not None and setup.get("revision") == result.get("revision"):
                self._app_module.synchronize_bridge_room_policies(self._app_module.get_runtime().store, setup)
        elif path == "/setup" and result.get("revision") == "initial":
            managed = self._app_module.configured_wechaty_managed_rooms()["room_ids"]
            for selection in result["selections"]:
                if selection["mode"] is None:
                    selection["mode"] = "managed" if selection["id"] in managed else "observe"
        self._json(result, no_store=True)

    def _has_wechat_control_token(self) -> bool:
        """只有独立密钥可以控制发送或报告桥接回执。"""
        expected = self._app_module.bridge_control_token()
        supplied = self.headers.get("X-Mahjong-Bridge-Token", "")
        return bool(expected and supplied and hmac.compare_digest(expected.encode(), supplied.encode()))

    def _local_contact_policy(self) -> bool:
        """联系人授权限于回环控制台，Host 检查避免外部域名解析到本机后修改名单。"""
        host = self.headers.get("Host", "")
        return (self.client_address[0] in ("127.0.0.1", "::1")
                and re.fullmatch(r"(?:localhost|127\.0\.0\.1|\[::1\])(?::[0-9]{1,5})?", host, re.IGNORECASE) is not None)

    def _authorized(self) -> bool:
        expected = self._app_module.runtime_api_token()
        authorization = self.headers.get("Authorization", "")
        bearer = authorization[7:].strip() if authorization.lower().startswith("bearer ") else ""
        header_token = self.headers.get("X-Mahjong-Agent-Token", "").strip()
        cookie_token = ""
        for item in self.headers.get("Cookie", "").split(";"):
            key, separator, value = item.strip().partition("=")
            if separator and key == "mahjong_agent_token":
                cookie_token = value
                break
        return any(
            token and hmac.compare_digest(token, expected)
            for token in (bearer, header_token, cookie_token)
        )

    def _serve_wechat_sticker_preview(self, query: dict[str, list[str]]) -> None:
        """只代理固定本机路由的收藏缩略图，按字节和格式核验后才交给浏览器。"""
        if set(query) != {"id"} or len(query["id"]) != 1 or not self._app_module.WECHAT_STICKER_ID.fullmatch(query["id"][0]):
            self._json({"error": "invalid_sticker_id"}, status=400, no_store=True)
            return
        try:
            with self._app_module.open_local_control_request(f"/stickers/preview?id={query['id'][0]}", timeout_seconds=25) as response:
                mime = response.headers.get_content_type()
                signature = self._app_module.WECHAT_MANUAL_IMAGE_SIGNATURES.get(mime)
                if not signature:
                    raise self._app_module.WeChatMediaError(415)
                content = response.read(self._app_module.WECHAT_STICKER_PREVIEW_MAX_BYTES + 1)
                if len(content) > self._app_module.WECHAT_STICKER_PREVIEW_MAX_BYTES:
                    raise self._app_module.WeChatMediaError(413)
                if not content.startswith(signature):
                    raise self._app_module.WeChatMediaError(415)
        except HTTPError as error:
            with error:
                status = error.code if error.code in (403, 404, 409, 413, 415, 429) else 502
            self._json({"error": "sticker_preview_unavailable"}, status=status, no_store=True)
            return
        except (self._app_module.WeChatMediaError, HTTPException, OSError, ValueError) as error:
            self._json({"error": "sticker_preview_unavailable"},
                       status=error.status if isinstance(error, self._app_module.WeChatMediaError) else 502, no_store=True)
            return
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "private, no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(content)

    def _serve_wechat_media(self, query: dict[str, list[str]]) -> None:
        """校验本机媒体请求的参数，交由适配器核对精确账号、会话和访问权限。"""
        required = {"thread_id", "kind", "message_id", "variant"}
        if set(query) != required or any(len(values) != 1 for values in query.values()):
            self._json({"error": "invalid_media_request"}, status=400, no_store=True)
            return
        thread_id, kind, message_id, variant = (query[key][0] for key in ("thread_id", "kind", "message_id", "variant"))
        if (not self._app_module.valid_wechat_console_thread(thread_id, kind) or not 0 < len(message_id) <= 512
                or message_id != message_id.strip() or not valid_wechat_history_cursor(message_id)
                or variant not in ("preview", "original")):
            self._json({"error": "invalid_media_request"}, status=400, no_store=True)
            return
        account_id = os.getenv("MAHJONG_AGENT_WECHAT_ACCOUNT", "").strip()
        if not account_id:
            self._json({"error": "media_unavailable"}, status=503, no_store=True)
            return
        ref = self._app_module.WeChatImageRef(account_id=account_id, thread_id=thread_id, message_id=message_id)
        try:
            image = self._app_module.fetch_wechat_image(ref, variant, token=self._app_module.agent_wechat_media_token(), max_bytes=self._app_module.DISPLAY_MAX_BYTES)
        except self._app_module.WeChatMediaError as error:
            self._json({"error": "media_unavailable", "reason": error.reason}, status=error.status, no_store=True)
            return
        self.send_response(200)
        self.send_header("Content-Type", image.mime)
        self.send_header("Content-Length", str(len(image.content)))
        self.send_header("Cache-Control", "private, no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Mahjong-Media-Variant", image.variant)
        self.send_header("X-Mahjong-Media-Representation", image.representation)
        if image.mime in {"image/x-wxgf", "application/octet-stream"}:
            extension = "wxgf" if image.mime == "image/x-wxgf" else "bin"
            self.send_header("Content-Disposition", f'attachment; filename="wechat-original.{extension}"')
        self.end_headers()
        self.wfile.write(image.content)

    def _json_runtime_reply(self, runtime: AgentRuntime, payload: dict) -> None:
        """在本地 HTTP 交付前声明精确回复，成功写出后确认；旧输出不能重新外显。

        Store 的短事务定义交付开始边界，网络写入不持输入接收锁。开始交付后的新
        输入不追溯撤销它；写入失败保留 dispatching 审计，不能假称已交付。
        """
        outgoing = dict(payload)
        claimed = False
        conversation_id = str(outgoing.get("conversation_id") or "")
        trace_id = str(outgoing.get("trace_id") or "")
        if outgoing.get("final_reply"):
            claimed = runtime.store.claim_assistant_reply_delivery(conversation_id, trace_id=trace_id)
            if not claimed:
                outgoing.update(final_reply="", status="superseded", reply_suppressed=True)
                runtime.trace_recorder.record(trace_id, "api_reply_delivery_suppressed", {
                    "conversation_id": conversation_id, "reason": "reply_no_longer_deliverable",
                })
        self._json(outgoing)
        if claimed:
            runtime.store.mark_assistant_reply_delivered(conversation_id, trace_id=trace_id)
            runtime.trace_recorder.record(trace_id, "api_reply_delivered", {"conversation_id": conversation_id})

    def _json(self, payload: dict, *, status: int = 200, no_store: bool = False) -> None:
        """返回 JSON，包含聊天原文的响应禁止浏览器或中间缓存保存。"""
        body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        if no_store:
            self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _html(self, html: str, *, set_auth_cookie: bool = False) -> None:
        body = html.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        if set_auth_cookie:
            self.send_header(
                "Set-Cookie",
                f"mahjong_agent_token={self._app_module.runtime_api_token()}; HttpOnly; SameSite=Strict; Path=/",
            )
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
