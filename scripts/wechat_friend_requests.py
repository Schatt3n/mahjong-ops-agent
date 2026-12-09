"""老板工作台的好友操作合同，负责授权后的参数校验、出站审查和回执投影。"""

from __future__ import annotations

import hashlib
import json
import re
from urllib.error import HTTPError

from mahjong_agent_runtime import AgentAction, AgentRuntime, TokenBudget, UserMessage
from mahjong_agent_runtime.customer_visible_contract import (
    credential_text_contract_violations, customer_visible_text_contract_violations,
)
from mahjong_agent_runtime.customer_visible_review import customer_visible_content_review_approved


FRIEND_REQUESTS_PATH = "/friend-requests"
OWNER_FRIEND_REQUESTS_PATH = f"/api/wechat{FRIEND_REQUESTS_PATH}"
_FIELDS = {
    "capabilities": (),
    "search": ("scope", "query"),
    "resolve_group_message": ("scope", "room_id", "message_id"),
    "list_group_members": ("scope", "room_id"),
    "resolve_group_member": ("scope", "room_id", "member_ref"),
    "list": ("scope",),
    "get": ("scope", "request_ref"),
    "send": ("scope", "recipient_ref", "request_id", "confirmed"),
    "accept": ("scope", "request_ref", "version", "request_id", "confirmed"),
    "status": ("scope", "request_id"),
}
_OPTIONAL = {"list": "cursor", "list_group_members": "cursor", "send": "message"}
_WRITES = {"send", "accept"}
_OPERATIONS = _WRITES | {"status"}
_STATES = {"pending", "succeeded", "failed", "unknown"}
_ID = re.compile(r"[A-Za-z0-9_-]{8,128}\Z")
_ERRORS = {
    "invalid_friend_request": "请检查好友申请参数后重试。",
    "friend_confirmation_required": "请先逐笔确认好友操作。",
    "friend_unsupported": "当前微信通道未提供这项好友操作。",
    "friend_scope_mismatch": "微信通道或账号已变更，请重新打开好友申请。",
    "friend_unauthorized": "好友操作需要有效的工作台控制凭证。",
    "friend_admin_required": "当前微信账号凭证没有好友管理权限。",
    "friend_recipient_expired": "查找结果已过期，请重新按微信号查找。",
    "friend_request_changed": "好友申请已有变化，请重新查看后确认。",
    "friend_send_disabled": "微信发送总闸已关闭。",
    "friend_idempotency_conflict": "此操作编号已用于另一项申请，请先核对原操作。",
    "friend_dry_run": "只读演练期间不能修改好友关系。",
    "friend_not_found": "当前微信账号下找不到这条记录。",
    "friend_already_contact": "这位群成员已经是微信好友。",
    "friend_group_source_unavailable": "当前账号无法核实选中的群成员。",
    "friend_text_blocked": "招呼语含有不允许外发的内容，请修改后重新确认。",
    "friend_text_review_required": "这条招呼语未获原样批准，请核对后重新确认。",
    "friend_operation_unknown": "提交结果待确认，请查询原操作。",
    "friend_adapter_unavailable": "微信适配器暂时无法处理好友操作。",
}


def _opaque(value: object, max_bytes: int = 8192) -> bool:
    """仅检查引用的传输边界，引用的签发、归属和有效期由适配器核验。"""
    return (isinstance(value, str) and 0 < len(value) <= max_bytes
            and all(character.isprintable() and not character.isspace() for character in value)
            and len(value.encode("utf-8")) <= max_bytes)


def _reply_error(code: str, status: int) -> tuple[dict, int]:
    """返回可展示的稳定错误，避免透传上游响应、账号和凭证。"""
    return {"ok": False, "error": code, "message": _ERRORS[code]}, status


def _validated_request(payload: object) -> tuple[dict | None, str]:
    """按动作限定字段，防止浏览器指定上游账号、地址或任意控制命令。"""
    if not isinstance(payload, dict) or not isinstance(payload.get("action"), str):
        return None, "invalid_friend_request"
    action = payload["action"]
    if action not in _FIELDS:
        return None, "invalid_friend_request"
    required = {"action", *_FIELDS[action]}
    if set(payload) - (required | {_OPTIONAL.get(action)}) or required - (payload.keys() | {"confirmed"}):
        return None, "invalid_friend_request"
    if action in _WRITES and payload.get("confirmed") is not True:
        return None, "friend_confirmation_required"
    opaque_fields = ("scope", "query", "recipient_ref", "cursor", "request_ref", "version",
                     "room_id", "message_id", "member_ref")
    if any(not _opaque(payload[key], {"scope": 512, "query": 512}.get(key, 8192))
           for key in opaque_fields if key in payload):
        return None, "invalid_friend_request"
    if len(payload.get("query", "")) > 128:
        return None, "invalid_friend_request"
    if action in _OPERATIONS and not (isinstance(payload["request_id"], str) and _ID.fullmatch(payload["request_id"])):
        return None, "invalid_friend_request"
    if action == "send":
        message = payload.get("message", "")
        if not isinstance(message, str) or len(message) > 256 or (message and not message.isprintable()):
            return None, "invalid_friend_request"
        return {**payload, "message": message}, ""
    return payload, ""


def _text_error(runtime: AgentRuntime, message: str, trace_id: str) -> str:
    """将老板确认的招呼语交给通用审查，原样批准后才能继续外发。"""
    if not message.strip():
        return ""
    # 凭证先拦截，避免敏感原文进入审查请求；原样批准后仍过统一末端过滤。
    if violations := credential_text_contract_violations(message):
        runtime.trace_recorder.record(trace_id, "manual_friend_greeting_blocked", {"rule_ids": violations}, level="WARN")
        return "friend_text_blocked"
    source = UserMessage(
        conversation_id=trace_id, sender_id="owner", sender_name="老板",
        text="老板已手动确认微信好友申请的招呼语。",
    )
    action = AgentAction(
        goal="审查老板填写的好友申请招呼语", objective_status="completed",
        reasoning_summary="只检查这条已确认的招呼语能否原样发送。", reply_to_user=message,
    )
    try:
        result = runtime.action_processor.review_customer_visible_content(
            message=source, trace_id=trace_id, action=action,
            review_items=[{"item_id": "friend_request.greeting", "source": "owner_friend_request", "text": message}],
            context_payload={}, review_scope="owner_friend_request",
            turn_budget=TokenBudget(max_tokens_per_call=runtime.token_budget.max_tokens_per_call, max_calls_per_turn=1),
        )
    except (OSError, ValueError) as error:
        runtime.trace_recorder.record(trace_id, "manual_friend_greeting_review_failed",
                                      {"error_type": type(error).__name__}, level="WARN")
        return "friend_text_review_required"
    # 统一审查合同由后端核对被批准的文本与已确认原文，改写需要老板重新确认。
    if result is None or not customer_visible_content_review_approved(result):
        return "friend_text_review_required"
    if violations := customer_visible_text_contract_violations(message):
        runtime.trace_recorder.record(trace_id, "manual_friend_greeting_blocked", {"rule_ids": violations}, level="WARN")
        return "friend_text_blocked"
    return ""


def _request_item(item: object, *, with_version: bool = False) -> dict:
    """好友验证历史仅输出供老板辨认本条申请所需的字段。"""
    if not isinstance(item, dict) or not _opaque(item.get("request_ref")):
        raise ValueError("invalid request reference")
    if not isinstance(item.get("display_name"), str) or not isinstance(item.get("actionable"), bool):
        raise ValueError("invalid request summary")
    visible = {key: item[key] for key in ("request_ref", "display_name", "actionable")}
    visible.update({key: item[key] for key in ("message", "display_id", "updated_at") if isinstance(item.get(key), str)})
    if with_version:
        version = item.get("version")
        if not _opaque(version):
            raise ValueError("invalid request version")
        visible["version"] = version
    return visible


def _group_member_item(item: object) -> dict:
    """只返回供老板辨认和选人的字段；非好友保留脱敏引用，已有好友可附带受控私聊目标。"""
    if not isinstance(item, dict) or not _opaque(item.get("member_ref")):
        raise ValueError("invalid group member reference")
    if not all(isinstance(item.get(key), str) for key in ("display_name", "display_id")):
        raise ValueError("invalid group member presentation")
    projected = {key: item[key] for key in ("member_ref", "display_name", "display_id")}
    if item.get("is_friend") is True:
        recipient = item.get("direct_recipient")
        if (isinstance(recipient, dict) and recipient.get("kind") == "direct"
                and isinstance(recipient.get("id"), str) and 0 < len(recipient["id"]) <= 256
                and isinstance(recipient.get("displayName"), str) and recipient["displayName"].strip()):
            projected["is_friend"] = True
            projected["direct_allowlisted"] = bool(item.get("direct_allowlisted"))
            projected["direct_recipient"] = {
                "id": recipient["id"],
                "kind": "direct",
                "displayName": recipient["displayName"].strip(),
            }
    return projected


def _project_response(response: dict, body: dict) -> dict:
    """只认可相同作用域的回执，并裁去供应商私有字段。"""
    action = body["action"]
    scope = response.get("scope")
    if response.get("ok") is not True or not _opaque(scope, 512) or ("scope" in body and scope != body["scope"]):
        raise ValueError("invalid adapter scope")
    result = {"ok": True, "scope": scope}
    if action == "capabilities":
        capabilities = response.get("capabilities")
        if not isinstance(capabilities, dict) or any(not isinstance(capabilities.get(key), bool) for key in _WRITES):
            raise ValueError("invalid adapter capabilities")
        public_capabilities = {key: capabilities[key] for key in _WRITES}
        if isinstance(capabilities.get("group_members"), bool):
            public_capabilities["group_members"] = capabilities["group_members"]
        return {**result, "capabilities": public_capabilities,
                "send_enabled": response.get("send_enabled") is True}
    if action in {"search", "resolve_group_message", "resolve_group_member"}:
        item = response["item"]
        if item is None:
            return {**result, "item": None}
        if not isinstance(item, dict) or not isinstance(item.get("display_name"), str):
            raise ValueError("invalid search result")
        ref = item["recipient_ref"]
        if ref is not None and not _opaque(ref):
            raise ValueError("invalid recipient reference")
        result["item"] = {"display_name": item["display_name"], "recipient_ref": ref}
        if isinstance(item.get("expires_at"), str):
            result["item"]["expires_at"] = item["expires_at"]
        return result
    if action in {"list", "list_group_members"}:
        cursor = response.get("next_cursor")
        if not isinstance(response.get("items"), list) or (cursor is not None and not _opaque(cursor)):
            raise ValueError("invalid friend operation page")
        project_item = _group_member_item if action == "list_group_members" else _request_item
        return {**result, "items": [project_item(item) for item in response["items"]], "next_cursor": cursor}
    if action == "get":
        item = _request_item(response.get("item"), with_version=True)
        if item["request_ref"] != body["request_ref"]:
            raise ValueError("request identity mismatch")
        return {**result, "item": item}
    operation = response.get("operation")
    state = operation.get("state") if isinstance(operation, dict) else None
    if not isinstance(state, str) or state not in _STATES:
        raise ValueError("invalid operation result")
    result["operation"] = {"state": state}
    if state == "succeeded" and isinstance(operation.get("friend_confirmed"), bool):
        result["operation"]["friend_confirmed"] = operation["friend_confirmed"]
    return result


def _unknown_submission(body: dict) -> tuple[dict, int]:
    """提交缺少可信回执时向调用方报告异常，保留原作用域供只读回查。"""
    error, status = _reply_error("friend_operation_unknown", 502)
    return {**error, "scope": body["scope"], "operation": {"state": "unknown"}}, status


def _unavailable_adapter(body: dict) -> tuple[dict, int]:
    """读接口报告连接异常，写接口同时标记上游可能已经执行。"""
    if body["action"] in _WRITES:
        return _unknown_submission(body)
    return _reply_error("friend_adapter_unavailable", 502)


def _send_to_adapter(body: dict, call_adapter) -> tuple[dict, int]:
    """用统一控制接口访问当前通道，旧适配器可通过缺少路由声明能力不可用。"""
    action = body["action"]
    try:
        response = call_adapter(FRIEND_REQUESTS_PATH, payload=body, timeout_seconds=12.0)
        result = _project_response(response, body)
    except HTTPError as error:
        with error:
            if action == "capabilities" and error.code == 404:
                return {"ok": True, "capabilities": {"send": False, "accept": False}, "send_enabled": False}, 200
            if error.code >= 500 or error.code == 408:
                return _unavailable_adapter(body)
            try:
                detail = json.loads(error.read(8192))
            except (OSError, ValueError):
                detail = {}
            code = (detail.get("code") or detail.get("error")) if isinstance(detail, dict) else None
            if isinstance(code, str) and code in _ERRORS:
                return _reply_error(code, error.code)
            return _reply_error("friend_adapter_unavailable", 502)
    except (KeyError, OSError, ValueError):
        return _unavailable_adapter(body)
    if action in _WRITES and result["operation"]["state"] == "unknown":
        return _unknown_submission(body)
    return result, 200


def owner_friend_request(runtime: AgentRuntime, payload: object, *, call_adapter) -> tuple[dict, int]:
    """执行已鉴权的老板动作，按同一请求编号追踪确认、提交和回读结果。"""
    body, error = _validated_request(payload)
    if body is None:
        return _reply_error(error, 400)
    action = body["action"]
    if action not in _OPERATIONS:
        return _send_to_adapter(body, call_adapter)

    key = hashlib.sha256(json.dumps([body["scope"], body["request_id"]]).encode()).hexdigest()[:32]
    trace_id = f"trace_manual_wechat_friend_{key}"
    runtime.trace_recorder.record(trace_id, "manual_friend_request_started", {"action": action})
    if action == "send" and (error := _text_error(runtime, body["message"], trace_id)):
        result, status = _reply_error(error, 422)
    else:
        result, status = _send_to_adapter(body, call_adapter)
    runtime.trace_recorder.record(trace_id, "manual_friend_request_result", {
        "action": action, "http_status": status, "error": result.get("error"), **result.get("operation", {}),
    })
    return {**result, "trace_id": trace_id}, status
