"""微信控制面桥接、私聊 Typing 心跳与老板工作台会话/权限/发送 API 编排模块。

本模块从 ``scripts/agent_runtime_app.py`` 拆离而来，遵循依赖注入原则：
所有可能被单测 ``monkeypatch`` 的外部桥接、运行态与持久化回调均支持由调用方传入，
从而让工作台与控制面编排归位 ``src/`` 且对既有单测保持 100% 兼容。
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import sqlite3
import threading
import time
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from datetime import datetime, timedelta
from http.client import HTTPResponse
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlparse
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from ..customer_visible_contract import customer_visible_text_contract_violations
from ..domains.contact_isolation import wechat_directory_pool_remark_tags
from ..models import DEFAULT_TZ, ScheduledTaskStatus, UserMessage

WECHATY_CONTROL_PATH = "/api/channels/wechaty/control"
WECHAT_SETUP_PATH = "/api/wechat-setup"
WECHATY_CONTROL_ACTIONS = {
    f"{WECHATY_CONTROL_PATH}/{name}": f"/{name}"
    for name in ("send", "send-channel", "auto-send")
}
WECHAT_RECIPIENT_FIELDS = ("id", "kind", "displayName", "remark", "nickname", "alias")
BRIDGE_BINDING_FIELDS = ("agent_wechat_account", "agent_wechat_revision")
WECHAT_CONTACT_POLICY_MODES = ("allowlist", "observe", "managed_only")
WECHAT_GROUP_POLICY_MODES = ("allowlist", "observe", "inherit")
WECHAT_PERMISSION_VIEWS = ("policy", "contacts", "groups")
WECHAT_AUTOMATION_FIELDS = ("managed", "auto_reply")
WECHAT_MANAGED_ONLY_AUTOMATION = {"managed": True, "auto_reply": False}

WECHAT_MANUAL_IMAGE_MAX_BYTES = 5 * 1024 * 1024
WECHAT_MANUAL_IMAGE_MAX_BASE64 = 4 * ((WECHAT_MANUAL_IMAGE_MAX_BYTES + 2) // 3)
WECHAT_MANUAL_IMAGE_REQUEST_BYTES = WECHAT_MANUAL_IMAGE_MAX_BASE64 + 8192
WECHAT_MANUAL_IMAGE_SIGNATURES = {
    "image/png": b"\x89PNG\r\n\x1a\n",
    "image/jpeg": b"\xff\xd8\xff",
}
WECHAT_MANUAL_FILE_MAX_BYTES = 20 * 1024 * 1024
WECHAT_MANUAL_FILE_MAX_BASE64 = 4 * ((WECHAT_MANUAL_FILE_MAX_BYTES + 2) // 3)
WECHAT_MANUAL_FILE_REQUEST_BYTES = WECHAT_MANUAL_FILE_MAX_BASE64 + 16384


def _env_bool(name: str, default: bool) -> bool:
    """解析环境变量布尔值，空值或未配置时返回默认值。"""
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    """解析环境变量浮点数，非法值时回退默认值。"""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError:
        return default


class _BridgeNoRedirect(HTTPRedirectHandler):
    """禁止桥接响应将控制请求或正文重定向到其他服务。"""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        """交给 urllib 将重定向视为请求失败。"""
        return None


def bridge_control_token(*, repo_root: Path) -> str:
    """读取两端共享的控制密钥，普通网页会话不能代替它。"""
    configured = os.getenv("MAHJONG_WECHATY_CONTROL_TOKEN", "").strip()
    if configured:
        return configured
    path = Path(os.getenv("MAHJONG_WECHATY_CONTROL_TOKEN_PATH") or repo_root / "data" / "wechaty_bridge_control_token")
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def open_local_control_request(
    path: str,
    *,
    payload: dict | None = None,
    timeout_seconds: float,
    friend_requests_path: str,
    get_bridge_control_token: Callable[[], str],
    get_runtime_api_token: Callable[[], str],
) -> HTTPResponse:
    """通过本机直连向已配置的桥接或独立适配器证明 Runtime 身份。

    两种控制面使用各自的密钥头；凭证不进入浏览器、系统代理或重定向目标。
    """
    base_url = os.getenv("MAHJONG_WECHATY_OUTBOUND_BASE_URL", "http://127.0.0.1:8791").rstrip("/")
    parsed = urlparse(base_url)
    if (parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "::1", "localhost"}
            or parsed.username is not None or parsed.path or parsed.params or parsed.query or parsed.fragment):
        raise URLError("bridge endpoint must be a local HTTP origin")
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json; charset=utf-8"} if payload is not None else {}
    use_bridge = os.getenv("MAHJONG_WECHATY_CONTROL_TRANSPORT") == "bridge"
    outbound_token = "" if use_bridge else os.getenv("MAHJONG_WECHATY_OUTBOUND_TOKEN", "").strip()
    bridge_token = "" if outbound_token or path == "/health" else get_bridge_control_token()
    if not use_bridge and not outbound_token and path.partition("?")[0] in (
        "/deliver-ingress-reply", "/typing", "/contacts/refresh", "/contact-policy", "/contact-policy/refresh",
        "/permission-roster", "/group-permission", "/console-conversations", "/console-conversation",
        "/send-image", "/send-file", "/send-sticker", "/stickers", "/stickers/preview", friend_requests_path,
        "/moments", "/moments/detail", "/moments/like", "/moments/unlike", "/group-members",
    ):
        outbound_token = get_runtime_api_token()
    if outbound_token:
        headers["X-Mahjong-Agent-Token"] = outbound_token
    request = Request(
        f"{base_url}{path}",
        data=body,
        method="POST" if payload is not None else "GET",
        headers=headers,
    )
    if bridge_token:
        request.add_unredirected_header("X-Mahjong-Bridge-Token", bridge_token)
    opener = build_opener(ProxyHandler({}), _BridgeNoRedirect())
    return opener.open(request, timeout=max(0.1, timeout_seconds))


def request_local_json(
    path: str,
    *,
    payload: dict | None = None,
    timeout_seconds: float = 3.0,
    open_request: Callable[..., HTTPResponse],
) -> dict:
    """通过同一鉴权控制连接读 JSON 回执，表情预览字节由专用入口限量读取。"""
    with open_request(path, payload=payload, timeout_seconds=timeout_seconds) as response:
        parsed = json.loads(response.read().decode("utf-8"))
    return parsed if isinstance(parsed, dict) else {"value": parsed}


def resolve_agent_wechat_typing_thread(message: UserMessage, *, channel: str) -> str:
    """仅从 agent-wechat 1:1 个人私聊消息提取精确 thread_id，群聊与非私聊一律返回空串。"""
    if str(channel or "").strip().lower() not in {"agent-wechat", "agent_wechat"}:
        return ""
    metadata = message.metadata if isinstance(message.metadata, dict) else {}
    if metadata.get("is_room") is True:
        return ""
    conversation_id = str(message.conversation_id or "").strip()
    if conversation_id.startswith("wechaty:room:"):
        return ""
    native = metadata.get("native_reply_source")
    thread_id = ""
    if isinstance(native, dict):
        thread_id = str(native.get("thread_id") or "").strip()
    if not thread_id and conversation_id.startswith("wechaty:contact:"):
        thread_id = conversation_id.removeprefix("wechaty:contact:").strip()
    if not thread_id or thread_id.lower().endswith(("@chatroom", "@im.chatroom")):
        return ""
    return thread_id


class WechatTypingSession:
    """管理单轮私聊回复期间的有界“对方正在输入…”心跳，退出时自动清除。

    只在聚合完成、真正进入模型生成时启动；单次状态约 10s 过期，本类按固定间隔
    续期并设置硬上限（默认 18s），避免模型长时间阻塞导致对方顶栏永久卡在输入中。
    任何网络或上游故障都会静默吞掉，绝不阻塞正式回复。
    """

    def __init__(
        self,
        thread_id: str,
        *,
        sender: Callable[..., dict],
        initial_delay_seconds: float = 0.5,
        refresh_interval_seconds: float = 5.0,
        max_duration_seconds: float = 18.0,
        request_timeout_seconds: float = 1.5,
        async_stop: bool = True,
    ) -> None:
        self.thread_id = str(thread_id or "").strip()
        self._sender = sender
        self._initial_delay_seconds = max(0.0, float(initial_delay_seconds))
        self._refresh_interval_seconds = max(0.05, float(refresh_interval_seconds))
        self._max_duration_seconds = max(0.05, float(max_duration_seconds))
        self._request_timeout_seconds = max(0.1, float(request_timeout_seconds))
        self._async_stop = bool(async_stop)
        self._stop_event = threading.Event()
        self._state_lock = threading.Lock()
        self._activated = False
        self._worker: threading.Thread | None = None
        self._stop_thread: threading.Thread | None = None

    def _safe_send(self, *, active: bool) -> dict | None:
        """执行单次 best-effort 请求，吞掉全部异常以守住零阻塞边界。"""
        try:
            result = self._sender(
                self.thread_id,
                active=active,
                timeout_seconds=self._request_timeout_seconds,
            )
            return result if isinstance(result, dict) else {}
        except Exception:
            return None

    def _run_loop(self) -> None:
        """后台有界续期循环：起手短延迟防闪烁，遇适配器跳过或达硬上限即停。"""
        if self._initial_delay_seconds > 0 and self._stop_event.wait(self._initial_delay_seconds):
            return
        deadline = time.monotonic() + self._max_duration_seconds
        while not self._stop_event.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            response = self._safe_send(active=True)
            if response is not None:
                if response.get("skipped") is True:
                    break
                if response.get("ok") is True:
                    send_late_stop = False
                    with self._state_lock:
                        if self._stop_event.is_set():
                            send_late_stop = True
                        else:
                            self._activated = True
                    if send_late_stop:
                        self._safe_send(active=False)
                        break
            wait_for = min(self._refresh_interval_seconds, max(0.0, deadline - time.monotonic()))
            if wait_for <= 0 or self._stop_event.wait(wait_for):
                break

    def __enter__(self) -> "WechatTypingSession":
        if not self.thread_id:
            return self
        self._worker = threading.Thread(
            target=self._run_loop,
            name=f"wechat-typing-{self.thread_id[:16]}",
            daemon=True,
        )
        self._worker.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self._stop_event.set()
        with self._state_lock:
            should_stop = self._activated
        if should_stop and self.thread_id:
            if self._async_stop:
                self._stop_thread = threading.Thread(
                    target=self._safe_send,
                    kwargs={"active": False},
                    name=f"wechat-typing-stop-{self.thread_id[:16]}",
                    daemon=True,
                )
                self._stop_thread.start()
            else:
                self._safe_send(active=False)
        return False

    def wait_finished(self, timeout: float = 2.0) -> None:
        """供测试等待后台续期与停止线程收敛。"""
        if self._worker is not None:
            self._worker.join(timeout=timeout)
        if self._stop_thread is not None:
            self._stop_thread.join(timeout=timeout)


def wechat_typing_scope(
    message: UserMessage,
    *,
    channel: str,
    sender: Callable[..., dict],
    session_cls: type[WechatTypingSession] = WechatTypingSession,
) -> AbstractContextManager:
    """按运行环境与消息范围返回私聊 typing 上下文；不适用时返回空上下文。"""
    if not _env_bool("MAHJONG_WECHAT_TYPING_ENABLED", True):
        return nullcontext()
    if os.getenv("MAHJONG_WECHATY_CONTROL_TRANSPORT") == "bridge":
        return nullcontext()
    if not os.getenv("MAHJONG_WECHATY_OUTBOUND_BASE_URL", "").strip():
        return nullcontext()
    thread_id = resolve_agent_wechat_typing_thread(message, channel=channel)
    if not thread_id:
        return nullcontext()
    return session_cls(
        thread_id,
        sender=sender,
        initial_delay_seconds=_env_float("MAHJONG_WECHAT_TYPING_INITIAL_DELAY_SECONDS", 0.5),
        refresh_interval_seconds=_env_float("MAHJONG_WECHAT_TYPING_REFRESH_INTERVAL_SECONDS", 5.0),
        max_duration_seconds=_env_float("MAHJONG_WECHAT_TYPING_MAX_DURATION_SECONDS", 18.0),
        request_timeout_seconds=_env_float("MAHJONG_WECHAT_TYPING_REQUEST_TIMEOUT_SECONDS", 1.5),
    )


def wechat_console_bridge(
    path: str,
    *,
    payload: dict | None = None,
    timeout_seconds: float = 5.0,
    request_json: Callable[..., dict],
) -> tuple[dict, int]:
    """复用 Runtime 配置与令牌，只把预定操作和适配器状态交给控制台。"""
    sending = path in {"/send", "/send-image", "/send-file", "/send-sticker"}
    try:
        return request_json(path, payload=payload, timeout_seconds=timeout_seconds), 200
    except HTTPError as error:
        try:
            body = json.loads(error.read(32 * 1024))
        except (OSError, ValueError):
            body = {}
        finally:
            error.close()
        details = body if isinstance(body, dict) else {}
        reason = details.get("error")
        if path == "/send-sticker" and error.code == 404 and reason in (None, "not found"):
            return {"ok": False, "error": "wechat_sticker_send_unsupported",
                    "message": "当前微信适配器不支持发送收藏表情。"}, 501
        if path == "/send-image" and (
            (error.code == 404 and reason in (None, "not found"))
            or (error.code == 501 and details.get("code") == "wechat_image_send_unsupported")
        ):
            return {"ok": False, "error": "wechat_image_send_unsupported",
                    "message": "当前微信适配器不支持发送图片。"}, 501
        if path == "/send-file" and (
            (error.code == 404 and reason in (None, "not found"))
            or (error.code == 501 and details.get("code") == "wechat_file_send_unsupported")
        ):
            return {"ok": False, "error": "wechat_file_send_unsupported",
                    "message": "当前微信适配器不支持发送文件。"}, 501
        if sending and error.code == 409:
            if reason == "send channel is disabled":
                return {"ok": False, "error": "wechat_send_channel_disabled",
                        "message": "微信发送总闸已关闭。请先点击「开启微信发送总闸」，然后重新确认发送。"}, 409
            if reason == "auto send switch is disabled":
                return {"ok": False, "error": "wechat_auto_send_disabled",
                        "message": "自动外发已关闭。当前外发策略要求手动发送也通过此开关。"}, 409
        if error.code >= 500 and sending:
            return {"ok": False, "error": "wechat_delivery_uncertain", "delivery_uncertain": True,
                    "message": "微信发送结果未确认，请先核对聊天记录。"}, 502
        return {"ok": False, "error": "wechat_bridge_rejected",
                "message": reason if isinstance(reason, str) else f"微信适配器返回 HTTP {error.code}"}, error.code
    except (OSError, ValueError):
        if sending:
            return {"ok": False, "error": "wechat_delivery_uncertain", "delivery_uncertain": True,
                    "message": "微信发送结果未确认，请先核对聊天记录。"}, 502
        return {"ok": False, "error": "wechat_bridge_unavailable", "message": "无法连接微信适配器。"}, 502


def wechat_console_recipients(
    query: str,
    *,
    console_bridge: Callable[..., tuple[dict, int]],
) -> tuple[dict, int]:
    """通过同源鉴权入口模糊查找，并只向页面投影择人所需的展示字段。"""
    query = query.strip()
    if not query:
        return {"ok": True, "candidates": []}, 200
    if len(query) > 128:
        return {"ok": False, "error": "query_too_long", "message": "收件人搜索词最多 128 字。"}, 400
    data, status = console_bridge(f"/resolve?{urlencode({'query': query})}", timeout_seconds=10)
    if status != 200:
        return data, status
    candidates = data.get("candidates")
    if data.get("ok") is not True or not isinstance(candidates, list):
        return {"ok": False, "error": "invalid_wechat_candidates", "message": "微信适配器返回了无效的候选。"}, 502
    return {"ok": True, "candidates": [
        {**{key: candidate.get(key) for key in WECHAT_RECIPIENT_FIELDS},
         **{key: candidate[key] for key in BRIDGE_BINDING_FIELDS if isinstance(candidate.get(key), str)}}
        for candidate in candidates[:10]
        if isinstance(candidate, dict) and isinstance(candidate.get("id"), str) and candidate["id"]
        and candidate.get("kind") in ("direct", "group")
    ]}, 200


def lookup_wechat_contact_directory(
    query: str,
    limit: int = 8,
    *,
    console_bridge: Callable[..., tuple[dict, int]],
    valid_contact_id: Callable[[object], bool],
) -> list[dict]:
    """通过本地微信适配器按姓名/备注查找已打标的牌友好友，供 ToolGateway 安全同步与检索。"""
    needle = str(query or "").strip()
    if not needle or len(needle) > 128:
        return []
    if not os.environ.get("MAHJONG_WECHATY_OUTBOUND_BASE_URL", "").strip():
        return []
    allow_unfiltered = _env_bool("MAHJONG_WECHAT_DIRECTORY_UNFILTERED", False)
    pool_markers = wechat_directory_pool_remark_tags()
    data, status = console_bridge(f"/resolve?{urlencode({'query': needle})}", timeout_seconds=6)
    if status != 200 or data.get("ok") is not True or not isinstance(data.get("candidates"), list):
        return []
    results: list[dict] = []
    for candidate in data["candidates"][: max(1, int(limit))]:
        if not isinstance(candidate, dict) or candidate.get("kind") != "direct":
            continue
        contact_id = str(candidate.get("id") or "").strip()
        if not contact_id or not valid_contact_id(contact_id):
            continue
        nickname = str(candidate.get("nickname") or "").strip()
        remark = str(candidate.get("remark") or "").strip()
        raw_tags = [str(tag).strip() for tag in (candidate.get("tags") or []) if str(tag).strip()]
        has_pool_marker = (
            allow_unfiltered
            or bool(raw_tags)
            or (bool(remark) and any(marker in remark.lower() for marker in pool_markers))
        )
        if not has_pool_marker:
            continue
        public_name = nickname or contact_id
        results.append({
            "channel": "agent-wechat",
            "external_user_id": contact_id,
            "public_name": public_name,
            "private_remark": remark,
            "contact_tags": raw_tags or ["mahjong_player"],
            "pool_authorized": True,
            "is_friend": True,
            "can_private_message": True,
            "private_conversation_id": f"wechaty:contact:{contact_id}",
        })
    return results


def refresh_wechat_console_recipient(
    payload: dict,
    *,
    from_permission_list: bool = False,
    console_bridge: Callable[..., tuple[dict, int]],
    valid_contact_id: Callable[[object], bool],
) -> tuple[dict, int]:
    """按已选私聊的精确 ID 刷新适配器的本机联系人资料，只返回控制台需要的字段。"""
    recipient_id = payload.get("recipient_id") if isinstance(payload, dict) else None
    if not valid_contact_id(recipient_id):
        return {"ok": False, "error": "invalid_wechat_contact", "message": "请选择一位微信联系人。"}, 400
    path = "/contact-policy/refresh" if from_permission_list else "/contacts/refresh"
    data, status = console_bridge(path, payload={"recipient_id": recipient_id}, timeout_seconds=16)
    if status == 404 and data.get("message") in ("not found", "微信适配器返回 HTTP 404"):
        return {"ok": False, "error": "wechat_contact_refresh_unsupported",
                "message": "当前微信适配器不支持单独刷新联系人资料。"}, 501
    if status != 200:
        return data, status
    if data.get("ok") is False and data.get("pending") is True:
        return {"ok": False, "pending": True, "message": "微信仍在同步资料，稍后可以再次点击查看结果。"}, 202
    recipient = data.get("recipient")
    projection = data.get("projection")
    if (data.get("ok") is not True or not isinstance(recipient, dict)
            or recipient.get("id") != recipient_id or recipient.get("kind") != "direct"
            or projection not in ("complete", "partial")):
        return {"ok": False, "error": "invalid_wechat_contact_refresh",
                "message": "暂未确认联系人资料已刷新，请稍后再试。"}, 502
    return {"ok": True, "projection": projection, "recipient": {
        key: recipient[key] if isinstance(recipient.get(key), str) else None for key in WECHAT_RECIPIENT_FIELDS
    }}, 200


def wechat_permission_automation(row: dict) -> dict:
    """只取适配器返回的布尔权限，群未覆盖的字段由 Runtime 投影原配置。"""
    bits = row.get("automation")
    bits = bits if isinstance(bits, dict) else {}
    return {key: bits[key] if isinstance(bits.get(key), bool) else None for key in WECHAT_AUTOMATION_FIELDS}


def wechat_console_contact_policy(
    query: str = "",
    *,
    selection: dict | None = None,
    console_bridge: Callable[..., tuple[dict, int]],
    valid_contact_id: Callable[[object], bool],
) -> tuple[dict, int]:
    """鉴权代理只转发查询参数或精确 ID 与权限，页面不接触适配器内部配置。"""
    query = query.strip()
    if len(query) > 128 or any(0xD800 <= ord(char) <= 0xDFFF for char in query):
        return {"ok": False, "error": "invalid_wechat_contact_query", "message": "联系人搜索词最多 128 字。"}, 400
    path = "/contact-policy" if selection is not None or not query else f"/contact-policy?{urlencode({'query': query})}"
    data, status = console_bridge(path, payload=selection, timeout_seconds=10)
    if status == 404 and data.get("message") in ("not found", "微信适配器返回 HTTP 404"):
        return {"ok": False, "error": "wechat_contact_policy_unsupported",
                "message": "当前微信适配器不支持联系人权限管理。"}, 501
    if status != 200:
        return data, status

    def project_contact(row: object, *, candidate: bool) -> dict | None:
        """只向控制台返回有效私聊及展示字段，现有群名单不进入编辑器。"""
        modes = (*WECHAT_CONTACT_POLICY_MODES, "unassigned") if candidate else WECHAT_CONTACT_POLICY_MODES
        if (not isinstance(row, dict) or not valid_contact_id(row.get("id"))
                or row.get("mode") not in modes or (candidate and row.get("kind") != "direct")):
            return None
        fields = WECHAT_RECIPIENT_FIELDS if candidate else ("id", "displayName")
        item = {"mode": row["mode"], **{
            key: row[key] if isinstance(row.get(key), str) else None for key in fields
        }}
        if candidate:
            if isinstance(row.get("automation"), dict):
                item["automation"] = wechat_permission_automation(row)
            if item["mode"] == "managed_only" and item.get("automation") != WECHAT_MANAGED_ONLY_AUTOMATION:
                return None
        return item

    invalid = {"ok": False, "error": "invalid_wechat_contact_policy", "message": "暂时无法核对联系人权限。"}
    managed, entries = data.get("managed"), data.get("entries")
    if data.get("ok") is not True or not isinstance(managed, bool) or not isinstance(entries, list):
        return invalid, 502
    result = {"ok": True, "managed": managed, "entries": [
        entry for row in entries if (entry := project_contact(row, candidate=False)) is not None
    ]}
    if selection is not None:
        recipient = project_contact(data.get("recipient"), candidate=True)
        if (not managed or recipient is None or recipient["id"] != selection["recipient_id"]
                or recipient["mode"] != selection["mode"]
                or any(key in selection and recipient.get("automation", {}).get(key) is not selection[key]
                       for key in WECHAT_AUTOMATION_FIELDS)):
            return invalid, 502
        return {**result, "recipient": recipient}, 200
    candidates = data.get("candidates")
    if not isinstance(candidates, list):
        return invalid, 502
    return {**result, "candidates": [
        entry for row in candidates[:10] if (entry := project_contact(row, candidate=True)) is not None
    ]}, 200


def project_wechat_permission_row(
    row: object,
    *,
    valid_contact_id: Callable[[object], bool],
    valid_group_id: Callable[[object], bool],
) -> dict | None:
    """投影管理列表的展示字段；名单、原生目录和保存回执都以可编辑的精确 ID 核对。"""
    if not isinstance(row, dict):
        return None
    kind, target, mode = row.get("kind"), row.get("id"), row.get("mode")
    if not ((kind == "direct" and valid_contact_id(target)
             and mode in (*WECHAT_CONTACT_POLICY_MODES, "unassigned"))
            or (kind == "group" and valid_group_id(target)
                and mode in ("allowlist", "observe", "unassigned"))):
        return None
    override = row.get("override")
    if kind == "group" and override not in ("allowlist", "observe", None):
        return None
    item = {key: row[key] if isinstance(row.get(key), str) else None for key in WECHAT_RECIPIENT_FIELDS}
    item["mode"] = row["mode"]
    item["automation"] = wechat_permission_automation(row)
    if kind == "direct":
        if mode == "managed_only" and item["automation"] != WECHAT_MANAGED_ONLY_AUTOMATION:
            return None
        for key in WECHAT_AUTOMATION_FIELDS:
            if item["automation"][key] is None:
                item["automation"][key] = item["mode"] == "allowlist"
        if item["mode"] == "observe":
            item["automation"]["managed"] = False
        if not item["automation"]["managed"]:
            item["automation"]["auto_reply"] = False
    if kind == "group":
        item["override"] = override
    return item


def add_wechat_group_rule_status(
    items: list[dict],
    account_id: object,
    *,
    get_runtime: Callable[[], Any],
    configured_managed_rooms: Callable[[], dict],
    configured_observe_only_rooms: Callable[[], dict],
    group_reply_policy: Callable[[], dict],
    topic_observation_only: Callable[[dict], bool],
) -> None:
    """在群行展示独立的托管、定向回复和观察配置，目录读取不会改写这些权限。"""
    groups = [item for item in items if item["kind"] == "group"]
    if not groups:
        return
    managed = configured_managed_rooms()
    configured_observe = configured_observe_only_rooms()
    scoped_reply = group_reply_policy()
    active_rooms = {policy.room_id for policy in get_runtime().store.list_group_room_policies() if policy.managed}
    for item in groups:
        group_id = item["id"]
        topic = (item["displayName"] or "").casefold()
        managed_match = (group_id in active_rooms or group_id in managed["room_ids"]
                         or any(keyword.casefold() in topic for keyword in managed["topic_keywords"]))
        scoped_match = (bool(account_id) and account_id == scoped_reply.get("account_id")
                        and group_id in scoped_reply.get("room_ids", ()))
        raw = {"is_room": True, "room": {"id": group_id, "topic": item["displayName"] or ""}}
        existing_observe = (group_id in configured_observe["room_ids"]
                            or any(keyword.casefold() in topic for keyword in configured_observe["topic_keywords"])
                            or topic_observation_only(raw) or bool(scoped_reply))
        item["group_rules"] = {
            "managed": managed_match,
            "auto_reply": scoped_match,
            "observe": not managed_match and not scoped_match and existing_observe,
        }
        for key in WECHAT_AUTOMATION_FIELDS:
            if item["mode"] == "observe":
                item["automation"][key] = False
            elif item["automation"][key] is None:
                item["automation"][key] = item["group_rules"][key]


def wechat_console_permission_roster(
    view: str,
    query: str,
    cursor: str,
    limit: str,
    *,
    console_bridge: Callable[..., tuple[dict, int]],
    project_row: Callable[[object], dict | None],
    enrich_group_rules: Callable[[list[dict], object], None],
) -> tuple[dict, int]:
    """通过已配置的适配器读取一页权限、联系人或群聊目录，不向浏览器暴露账号字段。"""
    query = query.strip()
    if (view not in WECHAT_PERMISSION_VIEWS or not re.fullmatch(r"[0-9]{1,3}", limit)
            or not 1 <= int(limit) <= 100 or len(query.encode("utf-8")) > 256
            or len(cursor) > 8192 or re.search(r"[\x00-\x1f\x7f]", cursor)):
        return {"ok": False, "message": "请检查列表类型、搜索词或分页参数。"}, 400
    params = urlencode({"view": view, "query": query, "cursor": cursor, "limit": limit})
    data, status = console_bridge(f"/permission-roster?{params}", timeout_seconds=10)
    if status == 404 and data.get("message") in ("not found", "微信适配器返回 HTTP 404"):
        return {"ok": False, "message": "当前微信适配器不支持权限管理页面。"}, 501
    if status != 200:
        return data, status
    items, managed, next_cursor = data.get("items"), data.get("managed"), data.get("nextCursor")
    if (data.get("ok") is not True or not isinstance(items, list) or not isinstance(managed, bool)
            or (next_cursor is not None and (not isinstance(next_cursor, str) or len(next_cursor) > 8192))):
        return {"ok": False, "message": "暂时无法核对微信权限列表。"}, 502
    expected_kind = {"contacts": "direct", "groups": "group"}.get(view)
    rows = [item for row in items[:int(limit)] if (item := project_row(row)) is not None
            and (expected_kind is None or item["kind"] == expected_kind)]
    enrich_group_rules(rows, data.get("account_id"))
    return {"ok": True, "managed": managed, "items": rows, "nextCursor": next_cursor}, 200


def valid_wechat_console_thread(
    thread_id: object,
    kind: object,
    *,
    valid_contact_id: Callable[[object], bool],
    valid_group_id: Callable[[object], bool],
) -> bool:
    """读聊天与发消息用相同的精确会话身份，禁止将昵称解释为聊天记录地址。"""
    return ((kind == "direct" and valid_contact_id(thread_id))
            or (kind == "group" and valid_group_id(thread_id)))


def wechat_console_active_conversations(
    runtime: Any,
    *,
    at: datetime | None = None,
    console_bridge: Callable[..., tuple[dict, int]],
    valid_thread: Callable[[object, object], bool],
    native_namespace: Callable[[str], str],
    parse_permission_time: Callable[[object], datetime | None],
) -> tuple[dict, int]:
    """在本机白名单中合并最近两小时的实际消息和未完成的会话定时任务。"""
    data, status = console_bridge("/console-conversations", timeout_seconds=12)
    if status != 200:
        return data, status
    rows = data.get("items")
    if data.get("ok") is not True or not isinstance(rows, list):
        return {"ok": False, "message": "暂时无法核对微信会话。"}, 502

    clock = at if at is not None else datetime.now(DEFAULT_TZ)
    cutoff = clock - timedelta(hours=2)
    namespace = native_namespace("agent-wechat")
    account_id = data.get("account_id")
    task_counts: dict[str, int] = {}
    for task in runtime.store.scheduled_tasks.values():
        if task.status not in (ScheduledTaskStatus.PENDING, ScheduledTaskStatus.PROCESSING):
            continue
        if task.payload.get("account_id") not in (None, account_id):
            continue
        task_counts[task.conversation_id] = task_counts.get(task.conversation_id, 0) + 1

    active = {}
    for row in rows:
        if not isinstance(row, dict) or not valid_thread(row.get("id"), row.get("kind")):
            continue
        thread_id, kind = row["id"], row["kind"]
        last = parse_permission_time(row.get("last_at"))
        task_key = f"{namespace}:{'room' if kind == 'group' else 'contact'}:{thread_id}"
        count = task_counts.get(task_key, 0)
        recent = last is not None and cutoff <= last <= clock
        if not recent and not count:
            continue
        name = row.get("displayName")
        active[thread_id] = ((recent, last or cutoff), {
            "id": thread_id, "kind": kind, "displayName": name if isinstance(name, str) and name.strip() else thread_id,
            "last_at": last.isoformat() if last is not None else None, "pending_tasks": count,
        })
    ranked = sorted(active.values(), key=lambda value: value[0], reverse=True)
    result = {"ok": True, "items": [item for _, item in ranked]}
    if data.get("partial") is True:
        result["partial"] = True
    return result, 200


def valid_wechat_history_cursor(value: object) -> bool:
    """分页游标按原值传递，拒绝控制字符、孤立代理码位及超长输入。"""
    return (isinstance(value, str) and re.search(r"[\x00-\x1f\x7f\ud800-\udfff]", value) is None
            and len(value.encode("utf-8")) <= 8192)


def wechat_console_stickers(
    *,
    console_bridge: Callable[..., tuple[dict, int]],
    sticker_id_pattern: re.Pattern[str],
) -> tuple[dict, int]:
    """只向老板返回收藏标识和简短说明；原始文件位置留在适配器。"""
    data, status = console_bridge("/stickers", timeout_seconds=12)
    if status != 200:
        return {"ok": False, "message": "暂时无法读取微信收藏表情。"}, status
    rows = data.get("items")
    if data.get("ok") is not True or not isinstance(rows, list):
        return {"ok": False, "message": "微信适配器返回了无效的收藏列表。"}, 502
    items = []
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not sticker_id_pattern.fullmatch(row["id"]):
            continue
        caption = row.get("caption")
        items.append({"id": row["id"], "caption": caption[:160] if isinstance(caption, str) else None})
    return {"ok": True, "items": items}, 200


def project_wechat_chat_history(history: object) -> dict | None:
    """合并转发只在老板查看消息详情时限量投影，子项不携带账号、媒体地址或原始协议。"""
    if not isinstance(history, dict) or not isinstance(history.get("items"), list):
        return None
    title = history.get("title")
    items = []
    for row in history["items"][:32]:
        if not isinstance(row, dict) or not isinstance(row.get("text"), str):
            continue
        items.append({key: row[key][:limit] if isinstance(row.get(key), str) else ""
                      for key, limit in (("sender", 64), ("at", 64), ("text", 1000))})
    total = history.get("total")
    result = {"title": title[:160] if isinstance(title, str) and title else "聊天记录", "items": items,
              "total": total if type(total) is int and total >= len(items) else len(items)}
    if history.get("truncated") is True:
        result["truncated"] = True
    if not items and isinstance(summary := history.get("summary"), str) and summary.strip():
        result["summary"] = summary[:1000]
    return result


def wechat_console_conversation(
    thread_id: str,
    kind: str,
    cursor: str,
    limit: str,
    *,
    console_bridge: Callable[..., tuple[dict, int]],
    valid_thread: Callable[[object, object], bool],
    valid_contact_id: Callable[[object], bool],
    parse_permission_time: Callable[[object], datetime | None],
    get_runtime: Callable[[], Any],
    native_namespace: Callable[[str], str],
    observed_image_ref: Callable[[Any], Any],
) -> tuple[dict, int]:
    """仅投影已确认目标的一页微信消息，丢弃适配器的内部账户、回执与消息元数据。"""
    if (not valid_thread(thread_id, kind) or not valid_wechat_history_cursor(cursor)
            or not re.fullmatch(r"[0-9]{1,2}", limit)
            or not 1 <= int(limit) <= 60):
        return {"ok": False, "message": "请选择有效的微信会话。"}, 400
    params = urlencode({"thread_id": thread_id, "kind": kind, "cursor": cursor, "limit": limit})
    data, status = console_bridge(f"/console-conversation?{params}", timeout_seconds=12)
    if status != 200:
        return data, status
    rows, next_cursor = data.get("items"), data.get("nextCursor")
    if (data.get("ok") is not True or data.get("id") != thread_id or data.get("kind") != kind
            or not isinstance(rows, list)
            or (next_cursor is not None and (not next_cursor or not valid_wechat_history_cursor(next_cursor)))):
        return {"ok": False, "message": "暂时无法核对这页聊天记录。"}, 502
    items = []
    for row in rows[:int(limit)]:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]:
            continue
        direction, author = row.get("direction"), row.get("author")
        if not (direction == "inbound" and author == "contact"
                or direction == "outbound" and author in ("agent", "owner", "outbound")):
            continue
        stamp = parse_permission_time(row.get("at"))
        text, speaker = row.get("text"), row.get("speaker")
        if stamp is None or not isinstance(text, str) or not text:
            continue
        item = {"id": row["id"], "at": stamp.isoformat(), "direction": direction, "author": author,
                "speaker": speaker if isinstance(speaker, str) else None, "text": text}
        if (history := project_wechat_chat_history(row.get("chat_history"))) is not None:
            item.update(text=history["title"], chat_history=history)
        media = row.get("media")
        if isinstance(media, dict) and media.get("kind") in ("image", "sticker", "video"):
            item["media"] = {"kind": media["kind"]}
            if media["kind"] in ("image", "sticker"):
                observation = get_runtime().store.get_channel_observation("agent-wechat", row["id"])
                namespace = native_namespace("agent-wechat")
                conversation_id = f"{namespace}:{'room' if kind == 'group' else 'contact'}:{thread_id}"
                if observation and observation["conversation_id"] == conversation_id:
                    ref = observed_image_ref(observation["payload"].get("raw_payload"))
                    if ref and ref.account_id == data.get("account_id") and ref.kind == media["kind"]:
                        audit = observation["payload"].get("route_result", {}).get("audit", {})
                        vision = audit.get("media_vision")
                        if isinstance(vision, dict) and vision.get("status") == "recognized":
                            item["media"]["vision"] = {
                                key: value for key in ("description", "visible_text")
                                if isinstance(value := vision.get(key), str)
                            }
        quote = row.get("quote")
        if isinstance(quote, dict) and isinstance(quote.get("text"), str) and quote["text"].strip():
            sanitized_quote = {"text": quote["text"].strip()[:160]}
            if isinstance(quote.get("sender"), str) and quote["sender"].strip():
                sanitized_quote["sender"] = quote["sender"].strip()[:64]
            if isinstance(quote.get("server_id"), str) and re.fullmatch(r"[1-9][0-9]*", quote["server_id"]):
                sanitized_quote["server_id"] = quote["server_id"]
            item["quote"] = sanitized_quote
        quote_ref = row.get("quote_ref")
        if (isinstance(quote_ref, dict)
                and isinstance(quote_ref.get("message_id"), str) and valid_wechat_history_cursor(quote_ref["message_id"])
                and isinstance(quote_ref.get("server_id"), str) and re.fullmatch(r"[1-9][0-9]*", quote_ref["server_id"])):
            item["quote_ref"] = {"message_id": quote_ref["message_id"], "server_id": quote_ref["server_id"]}
        recipient = row.get("direct_recipient")
        if (kind == "group" and direction == "inbound" and isinstance(recipient, dict)
                and recipient.get("kind") == "direct" and valid_contact_id(recipient.get("id"))
                and isinstance(recipient.get("displayName"), str) and recipient["displayName"].strip()):
            item["direct_recipient"] = {key: recipient[key] for key in ("id", "kind", "displayName")}
        if kind == "group" and direction == "inbound" and row.get("friend_draft_available") is True:
            item["friend_draft_available"] = True
        items.append(item)
    return {"ok": True, "id": thread_id, "kind": kind, "items": items, "nextCursor": next_cursor}, 200


def wechat_console_set_group_permission(
    selection: dict,
    *,
    console_bridge: Callable[..., tuple[dict, int]],
    project_row: Callable[[object], dict | None],
    enrich_group_rules: Callable[[list[dict], object], None],
) -> tuple[dict, int]:
    """固定转发群 ID 和新模式，精确核对已保存的群和覆盖状态。"""
    data, status = console_bridge("/group-permission", payload=selection, timeout_seconds=10)
    if status == 404 and data.get("message") in ("not found", "微信适配器返回 HTTP 404"):
        return {"ok": False, "message": "当前微信适配器不支持群聊权限管理。"}, 501
    if status != 200:
        return data, status
    item = project_row(data.get("item"))
    expected = None if selection["mode"] == "inherit" else selection["mode"]
    if (data.get("ok") is not True or item is None or item["kind"] != "group"
            or item["id"] != selection["recipient_id"] or item["override"] != expected
            or (expected is not None and item["mode"] != expected)):
        return {"ok": False, "message": "暂时无法核对群聊权限，刷新列表后再确认。"}, 502
    enrich_group_rules([item], data.get("account_id"))
    if any(key in selection and item["automation"].get(key) is not selection[key] for key in WECHAT_AUTOMATION_FIELDS):
        return {"ok": False, "message": "暂时无法核对群聊的托管或自动回复设置。"}, 502
    return {"ok": True, "item": item}, 200


def send_wechat_console_message(
    runtime: Any,
    payload: object,
    *,
    console_bridge: Callable[..., tuple[dict, int]],
    valid_thread: Callable[[object, object], bool],
    sticker_id_pattern: re.Pattern[str],
    persist_owner_reply: Callable[..., bool],
) -> tuple[dict, int]:
    """将确认的文字、图片、文件或收藏表情发往所选会话，核实回执后记录老板发言。"""
    if not isinstance(payload, dict):
        return {"ok": False, "error": "invalid_wechat_send", "message": "请选择收件人并填写消息。"}, 400
    recipient = payload.get("recipient_id")
    kind = payload.get("kind")
    text = payload.get("text")
    request_id = payload.get("request_id")
    has_image = "image" in payload
    has_file = "file" in payload
    has_sticker = "sticker_id" in payload
    attachment = has_image or has_file or has_sticker
    if (not isinstance(recipient, str) or not 0 < len(recipient) <= 256
            or re.search(r"[\s\x00-\x1f\x7f]", recipient) or kind not in ("direct", "group")
            or (not attachment and (not isinstance(text, str) or not text.strip()))
            or not isinstance(request_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{8,128}", request_id)):
        return {"ok": False, "error": "invalid_wechat_send", "message": "请选择收件人并填写消息。"}, 400

    bridge_content: dict[str, Any] = {"text": text}
    content_intent: Any = text
    raw_quote = payload.get("quote")
    if attachment and not valid_thread(recipient, kind):
        return {"ok": False, "error": "invalid_wechat_send", "message": "请选择有效的微信收件人。"}, 400
    send_path = "/send"
    if has_image:
        send_path = "/send-image"
        if raw_quote is not None:
            return {"ok": False, "error": "invalid_wechat_quote", "message": "发送图片时暂不支持引用消息。"}, 400
        image = payload["image"]
        if (set(payload) - {"recipient_id", "kind", "request_id", "image", *BRIDGE_BINDING_FIELDS}
                or not isinstance(image, dict) or set(image) != {"content_type", "content_base64"}
                or not isinstance(image["content_type"], str) or not isinstance(image["content_base64"], str)):
            return {"ok": False, "error": "invalid_wechat_image", "message": "每次请单独发送一张图片。"}, 400
        content_type, encoded = image["content_type"], image["content_base64"]
        if len(encoded) > WECHAT_MANUAL_IMAGE_MAX_BASE64:
            return {"ok": False, "error": "wechat_image_too_large", "message": "图片最大支持 5 MiB。"}, 413
        try:
            content = base64.b64decode(encoded, validate=True)
        except ValueError:
            return {"ok": False, "error": "invalid_wechat_image", "message": "无法读取图片，请重新粘贴。"}, 400
        if len(content) > WECHAT_MANUAL_IMAGE_MAX_BYTES:
            return {"ok": False, "error": "wechat_image_too_large", "message": "图片最大支持 5 MiB。"}, 413
        if base64.b64encode(content).decode("ascii") != encoded:
            return {"ok": False, "error": "invalid_wechat_image", "message": "无法读取图片，请重新粘贴。"}, 400
        signature = WECHAT_MANUAL_IMAGE_SIGNATURES.get(content_type)
        if signature is None or not content.startswith(signature):
            return {"ok": False, "error": "unsupported_wechat_image", "message": "请粘贴 PNG 或 JPEG 图片。"}, 415
        bridge_content = {"image": image}
        content_intent = {"content_type": content_type, "sha256": hashlib.sha256(content).hexdigest()}
    elif has_file:
        send_path = "/send-file"
        if raw_quote is not None:
            return {"ok": False, "error": "invalid_wechat_quote", "message": "发送文件时暂不支持引用消息。"}, 400
        file_obj = payload["file"]
        if (set(payload) - {"recipient_id", "kind", "request_id", "file", *BRIDGE_BINDING_FIELDS}
                or not isinstance(file_obj, dict)
                or not set(file_obj).issubset({"filename", "content_type", "content_base64"})
                or not isinstance(file_obj.get("filename"), str)
                or not isinstance(file_obj.get("content_base64"), str)
                or ("content_type" in file_obj and not isinstance(file_obj["content_type"], str))):
            return {"ok": False, "error": "invalid_wechat_file", "message": "每次请单独发送一个文件。"}, 400
        filename = file_obj["filename"].strip()
        if (not filename or len(filename) > 255 or re.search(r"[\\/\x00-\x1f\x7f]", filename)
                or filename in {".", ".."}):
            return {"ok": False, "error": "invalid_wechat_file", "message": "文件名无效，请重新选择文件。"}, 400
        content_type = (file_obj.get("content_type") or "").strip() or "application/octet-stream"
        if len(content_type) > 128 or re.search(r"[\r\n\x00-\x1f\x7f]", content_type):
            return {"ok": False, "error": "invalid_wechat_file", "message": "文件类型无效。"}, 400
        encoded = file_obj["content_base64"]
        if len(encoded) > WECHAT_MANUAL_FILE_MAX_BASE64:
            return {"ok": False, "error": "wechat_file_too_large", "message": "文件最大支持 20 MiB。"}, 413
        try:
            content = base64.b64decode(encoded, validate=True)
        except ValueError:
            return {"ok": False, "error": "invalid_wechat_file", "message": "无法读取文件，请重新粘贴或选择。"}, 400
        if not content:
            return {"ok": False, "error": "invalid_wechat_file", "message": "不支持发送空文件。"}, 400
        if len(content) > WECHAT_MANUAL_FILE_MAX_BYTES:
            return {"ok": False, "error": "wechat_file_too_large", "message": "文件最大支持 20 MiB。"}, 413
        if base64.b64encode(content).decode("ascii") != encoded:
            return {"ok": False, "error": "invalid_wechat_file", "message": "无法读取文件，请重新粘贴或选择。"}, 400
        bridge_content = {"file": {"filename": filename, "content_type": content_type, "content_base64": encoded}}
        content_intent = {"filename": filename, "content_type": content_type, "sha256": hashlib.sha256(content).hexdigest()}
    elif has_sticker:
        send_path = "/send-sticker"
        sticker_id = payload["sticker_id"]
        if (set(payload) - {"recipient_id", "kind", "request_id", "sticker_id", *BRIDGE_BINDING_FIELDS}
                or not isinstance(sticker_id, str) or not sticker_id_pattern.fullmatch(sticker_id)):
            return {"ok": False, "error": "invalid_wechat_sticker", "message": "请单独选择一个收藏表情。"}, 400
        bridge_content = content_intent = {"sticker_id": sticker_id}
    elif customer_visible_text_contract_violations(text):
        return {"ok": False, "error": "blocked_wechat_text", "message": "消息包含不允许外发的内容。"}, 422
    elif raw_quote is not None:
        if (not isinstance(raw_quote, dict)
                or set(raw_quote) != {"message_id", "server_id"}
                or not isinstance(raw_quote.get("message_id"), str)
                or not 0 < len(raw_quote["message_id"]) <= 512
                or not valid_wechat_history_cursor(raw_quote["message_id"])
                or not isinstance(raw_quote.get("server_id"), str)
                or not re.fullmatch(r"[1-9][0-9]*", raw_quote["server_id"])):
            return {"ok": False, "error": "invalid_wechat_quote", "message": "被引用的消息标识无效，请重新选择。"}, 400
        bridge_content["quote"] = {
            "message_id": raw_quote["message_id"],
            "server_id": raw_quote["server_id"],
        }
        content_intent = {"text": text, "quote": bridge_content["quote"]}

    binding = {key: payload.get(key) for key in BRIDGE_BINDING_FIELDS if key in payload}
    if binding and (len(binding) != len(BRIDGE_BINDING_FIELDS)
                    or not all(isinstance(value, str) and 0 < len(value) <= 256 for value in binding.values())):
        return {"ok": False, "error": "invalid_wechat_binding", "message": "请重新选择当前微信账号的收件人。"}, 400
    primary = os.getenv("MAHJONG_AGENT_WECHAT_ACCOUNT", "").strip()
    if binding and not primary:
        return {"ok": False, "error": "bridge_primary_account_mismatch",
                "message": "Runtime 和微信桥接必须配置同一个 MAHJONG_AGENT_WECHAT_ACCOUNT"}, 409
    send_intent = json.dumps([request_id, kind, recipient, content_intent, *binding.values()], ensure_ascii=True).encode("ascii")
    trace_id = f"trace_manual_wechat_{hashlib.sha256(send_intent).hexdigest()[:32]}"
    runtime.trace_recorder.record(trace_id, "manual_wechat_send_requested", {"target_type": kind, "thread_id": recipient})
    result, status = console_bridge(send_path, payload={
        "to": recipient, "target_type": kind, "exact_target": True, "source_trace_id": trace_id, **bridge_content, **binding,
        **({"agent_wechat_primary_account": primary} if binding else {}),
    }, timeout_seconds=max(10, _env_float("MAHJONG_AGENT_WECHAT_SEND_WAIT_SECONDS", 60) + 5))
    raw_state = result.get("state")
    native = bool(raw_state)
    received_id = result.get("thread_id") if native else result.get("contact_id" if kind == "direct" else "room_id")
    receipt_account = result.get("agent_wechat_account")
    receipt_revision = result.get("agent_wechat_revision")
    bound_receipt = bool(binding) and (receipt_account, receipt_revision) == tuple(binding.values())
    receipt_matches = bound_receipt or (not binding and not receipt_account and not receipt_revision)
    source_id = result.get("local_message_id") if native else result.get("message_id")
    server_id = result.get("server_message_id") if native else None
    source_id = source_id if isinstance(source_id, str) else ""
    server_id = server_id if isinstance(server_id, str) else ""
    accepted = (status == 200 and result.get("ok") is True and not result.get("suppressed")
                and receipt_matches and received_id == recipient and (not native or raw_state == "accepted")
                and (not attachment or (native and bool(source_id or server_id))))
    context_recorded = False
    if accepted and kind == "direct" and (source_id or server_id):
        sent_at = datetime.now(DEFAULT_TZ)
        if isinstance(result.get("message_created_at"), str):
            try:
                sent_at = datetime.fromisoformat(result["message_created_at"])
            except ValueError:
                pass
            if sent_at.tzinfo is None:
                sent_at = sent_at.replace(tzinfo=DEFAULT_TZ)
        reply_text = "" if attachment else text
        sent_text = result.get("text") if not native else reply_text
        try:
            persist_owner_reply(
                runtime, channel="agent-wechat" if native else "wechaty", thread_id=recipient, source_id=source_id,
                text=sent_text if isinstance(sent_text, str) else reply_text, occurred_at=sent_at,
                trace_id=trace_id, server_id=server_id,
                bridge_account=receipt_account if bound_receipt else "",
            )
            context_recorded = True
        except (OSError, sqlite3.Error):
            runtime.trace_recorder.record(trace_id, "manual_wechat_context_write_failed", {}, level="WARN")
    uncertain = bool(result.get("delivery_uncertain")) or raw_state in ("needs_review", "queued", "submitting", "pending", "sending")
    uncertain = uncertain or (status == 200 and result.get("ok") is True and not result.get("suppressed") and not accepted)
    runtime.trace_recorder.record(trace_id, "manual_wechat_send_result", {
        "sent": accepted, "delivery_uncertain": uncertain, "context_recorded": context_recorded,
        "send_state": raw_state, "send_id": result.get("send_id"),
        "source_message_id": source_id, "server_message_id": server_id,
    })
    response = {"ok": accepted, "sent": accepted, "trace_id": trace_id, "context_recorded": context_recorded}
    if accepted:
        return response, 200
    if uncertain:
        return {**response, "error": "wechat_delivery_uncertain", "delivery_uncertain": True,
                "message": "微信发送结果未确认，请先核对聊天记录。"}, 502
    return {**response, "error": result.get("error") or "wechat_send_rejected",
            "message": result.get("message") or result.get("error") or "微信适配器未接受这条消息。"}, status if status != 200 else 409
