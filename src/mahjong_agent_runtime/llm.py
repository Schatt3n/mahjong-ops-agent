"""封装兼容 OpenAI 协议的模型调用、配置、用量记账与测试替身。"""

from __future__ import annotations

import codecs
import json
import hashlib
import hmac
import errno
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from http.client import HTTPConnection, HTTPResponse, HTTPSConnection, IncompleteRead
import math
import os
import random
import re
import socket
import ssl
import threading
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field, replace
from datetime import date
from socket import EAI_AGAIN, SocketIO, gaierror
from typing import Any, Callable, Iterator, Protocol

from .responses_api import (
    ResponsesStreamAssembler,
    ResponsesStreamError,
    parse_responses_output,
    responses_content_matches,
)
from .token_estimation import estimate_tokens


DEFAULT_FALLBACK_FIRST_TOKEN_TIMEOUT_SECONDS = 8.0
_STREAM_OPTIONS_UNSUPPORTED_PROVIDERS = frozenset({"zai", "glm", "bigmodel"})
_NON_RETRYABLE_STREAM_ERROR_CODES = frozenset({400, 401, 403, 404, 422})
_SSE_SNIFF_PREFIXES = (b"data:", b"event:", b"id:", b"retry:", b":", b"data\n", b"data\r")


RETRYABLE_HTTP_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}
_EVAL_RETRYABLE_HTTP_STATUS = {408, 429, 500, 502, 503, 504}
_NETWORK_ERRNOS = {errno.ENETDOWN, errno.ENETUNREACH, errno.EHOSTUNREACH, errno.ECONNRESET,
                   errno.ECONNABORTED, errno.ECONNREFUSED, errno.EPIPE}
_EVAL_FAILURE_REASONS = {
    "provider_slot_timeout": ("local_queue", False),
    "daily_token_budget": ("local_budget", False),
    "request_deadline_exhausted": ("local_budget", False),
    "external_call_budget_exhausted": ("local_budget", False),
    "timeout_after_response_parsed": ("local_budget", False),
    "retryable_http_status": ("provider_or_gateway", True),
    "other_http_status": ("provider_or_gateway", False),
    "temporary_dns_failure": ("network_error", True),
    "dns_lookup_failed": ("network_error", False),
    "connection_error": ("network_error", True),
    "tls_error": ("network_error", False),
    "timeout_waiting_for_response_headers": ("unattributed_timeout", True),
    "timeout_reading_response_body": ("unattributed_timeout", True),
    "incomplete_response_body": ("unattributed_transport_failure", True),
    "response_format_invalid": ("response_protocol_error", False),
    "unclassified_transport_error": ("unattributed_transport_failure", False),
}
DIAGNOSTIC_REQUEST_ID_HEADERS = ("x-request-id", "request-id", "x-amzn-requestid", "x-ms-request-id", "x-bd-request-id", "x-opencode-log-id")
OPENCODE_GO_BASE_URL = "https://opencode.ai/inference/go/openai/v1"
_OPENCODE_GO_LEGACY_BASE_URL = "https://opencode.ai/zen/go/v1"
# OpenCode Go 后端按 X-Opencode-Session 做节点粘性路由；共享大 system 前缀跨会话复用同一槽位可大幅提升 KV Cache 命中率。
_OPENCODE_LARGE_PREFIX_MIN_CHARS = 4096
_LLM_CONVERSATION_SCOPE: ContextVar[str | None] = ContextVar("llm_conversation_scope", default=None)


def _opencode_system_prefix_fingerprint(messages: list[dict[str, Any]]) -> tuple[int, str] | None:
    """提取开头连续 system 消息的稳定指纹，只做缓存粘性路由，不携带任何客户会话标识。"""
    parts: list[str] = []
    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "system":
            break
        content = message.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif content is not None:
            parts.append(json.dumps(content, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
    if not parts:
        return None
    joined = "\n\x1f\n".join(parts)
    if not joined.strip():
        return None
    return len(joined), hashlib.sha256(joined.encode("utf-8")).hexdigest()[:24]


def _opencode_session_key(
    messages: list[dict[str, Any]],
    *,
    model: str,
    scope: str | None,
    trace_id: str,
) -> str:
    """选择 OpenCode Go 粘性路由键：避免无 scope 时退化为随机 trace_id 打散前缀缓存。

    策略由 ``MAHJONG_OPENCODE_SESSION_STRATEGY`` 控制（默认 ``auto``）：
    - ``auto``：大静态 system 前缀（主 Agent/回复审查等 >=4096 字符）跨客户共享缓存槽位；
      显式 ``llm_conversation_scope`` 下的短前缀或无 system 请求（如视觉与文本门控联动）沿用会话键；
      无 scope 且带 system 前缀的请求按前缀指纹稳定路由，避免每步换槽导致 cached=0。
    - ``prefix``：优先按 system 前缀指纹共享；无 system 时再退回会话键或 trace_id。
    - ``conversation``：严格沿用旧会话键，无 scope 时退回 trace_id。
    """
    strategy = (os.getenv("MAHJONG_OPENCODE_SESSION_STRATEGY") or "auto").strip().lower()
    prefix = _opencode_system_prefix_fingerprint(messages)
    if strategy == "conversation":
        return f"conversation:{scope}" if scope else f"run:{trace_id}"
    if strategy == "prefix":
        if prefix is not None:
            return f"prefix:{model}:{prefix[1]}"
        return f"conversation:{scope}" if scope else f"run:{trace_id}"
    # 默认 auto：跨客户共享大静态系统前缀，同时保留显式会话下的短上下文/视觉联动粘性。
    if prefix is not None and (scope is None or prefix[0] >= _OPENCODE_LARGE_PREFIX_MIN_CHARS):
        return f"prefix:{model}:{prefix[1]}"
    return f"conversation:{scope}" if scope else f"run:{trace_id}"
# 评测补试可在隔离的调用上下文内约束所有模型客户端；生产调用保持默认空值。
external_call_deadline: ContextVar[float | None] = ContextVar("external_call_deadline", default=None)


@contextmanager
def llm_conversation_scope(conversation_id: str) -> Iterator[None]:
    """在调用上下文绑定会话身份，结束后还原，避免并发请求串用会话。"""
    token = _LLM_CONVERSATION_SCOPE.set(conversation_id)
    try:
        yield
    finally:
        _LLM_CONVERSATION_SCOPE.reset(token)
DIAGNOSTIC_USAGE_FIELDS = (
    "prompt_tokens", "completion_tokens", "total_tokens", "reasoning_tokens",
    "prompt_cache_hit_tokens", "prompt_cache_miss_tokens",
)


class LLMCompletionText(str):
    """保持字符串返回合同，同时把安全诊断绑定到本次结果，避免并发共享最后响应。"""

    def __new__(cls, content: str, diagnostics: dict[str, Any]) -> "LLMCompletionText":
        """复制已投影的诊断；JSON解析、判空与原有字符串行为保持一致。"""
        result = super().__new__(cls, content)
        result._completion_diagnostics = deepcopy(diagnostics)
        return result

    def __getnewargs__(self) -> tuple[str, dict[str, Any]]:
        """支持既有缓存与检查点的深复制，诊断不会使字符串结果无法持久化。"""
        return str(self), self._completion_diagnostics


class LLMResponseFormatError(RuntimeError):
    """响应缺少文本时保留原异常语义及诊断，不把协议错误伪装成模型动作。"""

    def __init__(self, message: str, diagnostics: dict[str, Any]) -> None:
        """异常只携带允许列表元数据，不保存供应商正文、请求头或推理内容。"""
        super().__init__(message)
        self._completion_diagnostics = deepcopy(diagnostics)


class ExternalCallBudgetExhausted(RuntimeError):
    """上层追加预算已耗尽，当前模型调用还没有发出 HTTP 请求。"""

    def __init__(self, diagnostics: dict[str, Any], *, started: float) -> None:
        """绑定本地截止时间和无 HTTP 尝试的证据，不触发备用路由。"""
        super().__init__("external LLM call time budget is exhausted")
        self._completion_diagnostics = {
            **deepcopy(diagnostics), "error_type": type(self).__name__,
            "failure_reason": "external_call_budget_exhausted", "timeout_budget_seconds": 0,
            "total_elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
        }


class _SSEUpstreamError(RuntimeError):
    """表示 HTTP 200 SSE 流建立后由上游在事件帧内推送的错误，不把半截输出当作响应。"""

    def __init__(self, message: str, *, status_code: int | None = None, retryable: bool = True) -> None:
        """保留可重试性与可选状态码，供失败归因与重试/切备用决策使用。"""
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable


def completion_diagnostics(value: Any) -> dict[str, Any]:
    """读取本次返回值或异常的独立诊断快照；普通字符串及无诊断异常返回空字典。"""
    diagnostics = getattr(value, "_completion_diagnostics", None)
    return deepcopy(diagnostics) if isinstance(diagnostics, dict) else {}


def is_completion_transport_timeout(error: Exception) -> bool:
    """用真实网络尝试或原生异常确认超时，不重试已收到完整响应的协议错误。"""
    diagnostics = completion_diagnostics(error)
    if diagnostics.get("route") == "fallback":
        diagnostics = diagnostics.get("fallback") or {}
    attempts = diagnostics.get("attempts") or []
    if attempts:
        latest = attempts[-1]
        return latest.get("transport_timeout") is True and latest.get("body_complete") is False
    return _native_transport_timeout(error)


def _native_transport_timeout(error: Exception) -> bool:
    """识别标准库超时，以及 urllib 保留原始错误的连接封装。"""
    return isinstance(error, TimeoutError) or (
        isinstance(error, urllib.error.URLError) and isinstance(error.reason, TimeoutError)
    )


def _eval_failure_reason(exc: Exception, phase: str) -> str:
    """根据 HTTP 边界及原异常类型判因，避免从耗时、异常文本或状态码推断具体提供方。"""
    if isinstance(exc, urllib.error.HTTPError):
        return "retryable_http_status" if exc.code in _EVAL_RETRYABLE_HTTP_STATUS else "other_http_status"
    if isinstance(exc, (_SSEUpstreamError, ResponsesStreamError)):
        return "retryable_http_status" if exc.retryable else "other_http_status"
    error = exc.reason if isinstance(exc, urllib.error.URLError) else exc
    if isinstance(error, TimeoutError):
        return {
            "before_request": "request_deadline_exhausted",
            "response_headers": "timeout_waiting_for_response_headers",
            "response_body": "timeout_reading_response_body",
            "response_parsed": "timeout_after_response_parsed",
        }[phase]
    if isinstance(error, IncompleteRead):
        return "incomplete_response_body"
    if isinstance(error, gaierror):
        return "temporary_dns_failure" if error.errno == EAI_AGAIN else "dns_lookup_failed"
    if isinstance(error, ssl.SSLError):
        return "tls_error"
    if isinstance(error, ConnectionError) or (isinstance(error, OSError) and error.errno in _NETWORK_ERRNOS):
        return "connection_error"
    if isinstance(error, (json.JSONDecodeError, LLMResponseFormatError)):
        return "response_format_invalid"
    return "unclassified_transport_error"


def eval_transport_failure(value: Any) -> dict[str, Any] | None:
    """返回单次失败模型调用的结构化归因，供离线评测决定补试资格。

    已成功的返回、旧日志、普通超时异常和含未知环节的备用路径不能作为补试依据。
    同次调用出现确定的非暂态错误时，即使其他尝试超时也不能按暂态故障补试。
    """
    diagnostics = value if isinstance(value, dict) else completion_diagnostics(value)
    stack = [diagnostics]
    reasons: list[str] = []
    seen: set[int] = set()
    while stack:
        current = stack.pop()
        if (not isinstance(current, dict) or id(current) in seen or len(seen) >= 17
                or type(current.get("schema_version")) is not int or current["schema_version"] != 1
                or not isinstance(current.get("error_type"), str) or not current["error_type"]):
            return None
        seen.add(id(current))
        if current.get("route") == "fallback":
            stack.extend((current.get("primary"), current.get("fallback")))
            continue
        attempts = current.get("attempts")
        if current.get("route") != "primary" or not isinstance(attempts, list):
            return None
        route_reasons = [attempt.get("failure_reason") if isinstance(attempt, dict) else None for attempt in attempts]
        if not route_reasons:
            route_reasons = [current.get("failure_reason")]
        if any(not isinstance(reason, str) or reason not in _EVAL_FAILURE_REASONS for reason in route_reasons):
            return None
        reasons.extend(route_reasons)
    for reason in reasons:
        category, retryable = _EVAL_FAILURE_REASONS[reason]
        if not retryable:
            return {"category": category, "retryable": False, "reason": reason}
    reason = reasons[-1]
    category, _ = _EVAL_FAILURE_REASONS[reason]
    if any(_EVAL_FAILURE_REASONS[previous][0] != category for previous in reasons[:-1]):
        return {"category": "unattributed_transport_failure", "retryable": True, "reason": "mixed_transport_errors"}
    return {"category": category, "retryable": True, "reason": reason}


_RESPONSE_SOURCE_KEYS = (
    "schema_version", "trace_id", "step_index", "raw_response_sha256", "call_id",
    "terminal_attempt_id", "route", "response_route", "http_response_complete",
)


def _source_generated_id(value: Any, prefix: str) -> str | None:
    """只允许客户端生成的有界不透明身份，不能把供应商字符串或测试标记当作来源。"""
    return value if isinstance(value, str) and re.fullmatch(prefix + r"[0-9a-f]{32}", value) else None


def _source_attempt_ids(attempts: Any) -> list[str] | None:
    """校验单次调用的有序且唯一attempt身份；空列表仅表示尚未开始HTTP的本地失败。"""
    if not isinstance(attempts, list):
        return None
    identities: list[str] = []
    for index, attempt in enumerate(attempts, start=1):
        identity = _source_generated_id(attempt.get("attempt_id"), "llm_attempt_") if isinstance(attempt, dict) else None
        if (identity is None or type(attempt.get("attempt_index")) is not int
                or attempt["attempt_index"] != index or identity in identities):
            return None
        identities.append(identity)
    return identities


def _returned_diagnostic_leaf(diagnostics: Any) -> tuple[dict[str, Any] | None, list[str] | None, bool]:
    """逐层验证失败primary与实际返回fallback的绑定，不借另一调用的成功正文证明来源。"""
    current, path, identities_valid = diagnostics, [], True
    seen: set[int] = set()
    call_ids: set[str] = set()
    failed_attempt_ids: set[str] = set()
    for _ in range(9):
        if (not isinstance(current, dict) or id(current) in seen
                or type(current.get("schema_version")) is not int or current["schema_version"] != 1):
            return None, None, False
        seen.add(id(current))
        current_call = _source_generated_id(current.get("call_id"), "llm_call_")
        if current_call is not None and current_call in call_ids:
            return None, None, False
        if current_call is not None:
            call_ids.add(current_call)
        identities_valid = identities_valid and current_call is not None
        if current.get("route") == "primary":
            terminal_ids = _source_attempt_ids(current.get("attempts"))
            return current, path, bool(identities_valid and terminal_ids is not None
                                       and not failed_attempt_ids.intersection(terminal_ids))
        if current.get("route") != "fallback":
            return None, None, False
        primary = current.get("primary")
        # complete()仅在本地primary抛错后进入fallback；成功wrapper不能缺失、错绑或伪造该失败分支。
        if (current.get("error_type") is not None or not isinstance(primary, dict)
                or type(primary.get("schema_version")) is not int or primary["schema_version"] != 1
                or primary.get("route") != "primary" or current_call is None
                or primary.get("call_id") != current_call):
            return None, None, False
        error_type = primary.get("error_type")
        if not isinstance(error_type, str) or not 0 < len(error_type) <= 160 or not error_type.isidentifier():
            return None, None, False
        primary_ids = _source_attempt_ids(primary.get("attempts"))
        if primary_ids is None or failed_attempt_ids.intersection(primary_ids):
            return None, None, False
        failed_attempt_ids.update(primary_ids)
        current = current.get("fallback")
        path.append("fallback")
    return None, None, False


def _model_response_source(raw_response: Any, *, trace_id: Any, step_index: Any, diagnostics: Any) -> dict[str, Any]:
    """构建来源值且不改变正文；HTTP完整性必须与实际返回叶节点和原始长度共同吻合。"""
    is_text = isinstance(raw_response, str)
    leaf, path, identities_valid = _returned_diagnostic_leaf(diagnostics)
    call_id = _source_generated_id(leaf.get("call_id"), "llm_call_") if leaf is not None else None
    terminal_id = None
    http_complete = False
    attempts = leaf.get("attempts") if leaf is not None else None
    if isinstance(attempts, list) and attempts:
        attempt_ids = _source_attempt_ids(attempts)
        terminal = attempts[-1] if isinstance(attempts[-1], dict) else {}
        if attempt_ids:
            terminal_id = attempt_ids[-1]
        if terminal.get("api") == "responses":
            # Responses 的正文来自已结束的原生文本块，按提取时存下的哈希校验。
            content_matches = is_text and responses_content_matches(terminal, raw_response)
        else:
            content = terminal.get("content")
            expected_content = _diagnostic_text_field({"content": raw_response}, "content") if is_text else None
            # Chat Completions 的缺失/null/非字符串正文不能冒充已返回的空字符串。
            content_matches = (type(terminal.get("choice_count")) is int and terminal["choice_count"] >= 1
                               and isinstance(content, dict) and expected_content is not None and all(
                                   key in content and type(content[key]) is type(value) and content[key] == value
                                   for key, value in expected_content.items()
                               ))
        http_complete = bool(
            identities_valid and call_id is not None and terminal_id is not None and is_text
            and leaf.get("error_type") is None and terminal.get("error_type") is None
            and type(terminal.get("http_status")) is int and terminal["http_status"] == 200
            and terminal.get("body_complete") is True and terminal.get("response_json_parsed") is True
            and content_matches
        )
    safe_trace = trace_id if isinstance(trace_id, str) and 0 < len(trace_id) <= 160 and trace_id.isprintable() else None
    return {
        "schema_version": 1, "trace_id": safe_trace,
        "step_index": step_index if type(step_index) is int and step_index > 0 else None,
        # surrogatepass只保证异常Unicode仍可审计，不清洗或替换模型正文。
        "raw_response_sha256": hashlib.sha256(raw_response.encode("utf-8", errors="surrogatepass")).hexdigest() if is_text else None,
        "call_id": call_id, "terminal_attempt_id": terminal_id,
        "route": diagnostics.get("route") if path is not None else None,
        "response_route": path, "http_response_complete": http_complete,
    }


def model_response_source(raw_response: Any, *, trace_id: str, step_index: int) -> dict[str, Any]:
    """把本次返回值的独立诊断绑定到trace/步骤/正文哈希，不保留正文、推理或认证。

    call_id和terminal_attempt_id指向实际返回的HTTP叶节点；response_route记录从外层
    调用到该叶节点的fallback路径。普通字符串仅有文本身份，不能为空响应提供HTTP证明。
    """
    return _model_response_source(raw_response, trace_id=trace_id, step_index=step_index,
                                  diagnostics=completion_diagnostics(raw_response))


def compact_model_response_source(source: Any) -> dict[str, Any] | None:
    """按严格类型和字段允许列表投影来源；额外诊断、正文与推理字段一律不进入上下文。"""
    if not isinstance(source, dict) or not all(key in source for key in _RESPONSE_SOURCE_KEYS):
        return None
    if (type(source["schema_version"]) is not int or source["schema_version"] != 1
            or not isinstance(source["trace_id"], str) or not 0 < len(source["trace_id"]) <= 160
            or not source["trace_id"].isprintable() or type(source["step_index"]) is not int or source["step_index"] <= 0
            or not isinstance(source["raw_response_sha256"], str)
            or re.fullmatch(r"[0-9a-f]{64}", source["raw_response_sha256"]) is None
            or type(source["http_response_complete"]) is not bool):
        return None
    for key, prefix in (("call_id", "llm_call_"), ("terminal_attempt_id", "llm_attempt_")):
        if source[key] is not None and _source_generated_id(source[key], prefix) is None:
            return None
    route, path = source["route"], source["response_route"]
    if route is not None and (not isinstance(route, str) or route not in {"primary", "fallback"}):
        return None
    if (route is None and path is not None or route == "primary" and path != []
            or route == "fallback" and (not isinstance(path, list) or not 1 <= len(path) <= 8
                                        or any(item != "fallback" for item in path))):
        return None
    if source["http_response_complete"] and (source["call_id"] is None or source["terminal_attempt_id"] is None or route is None):
        return None
    return {key: deepcopy(source[key]) for key in _RESPONSE_SOURCE_KEYS}


def validate_model_response_source(
    source: Any, *, raw_response: str, trace_id: str, step_index: int,
    diagnostics: dict[str, Any] | None = None, require_http: bool = False,
) -> bool:
    """严格核对来源与本次原始响应；空串永远要求完整HTTP证明，不靠空哈希放行。

    评测从已保存trace传入diagnostics；生产返回值也可携带它。缺失诊断只能验证普通非空
    文本身份，require_http=True时绝不把普通字符串、缺失或错误attempt升级为HTTP来源。
    """
    compacted = compact_model_response_source(source)
    if compacted is None or compacted != source or not isinstance(raw_response, str):
        return False
    if diagnostics is not None and not isinstance(diagnostics, dict):
        return False
    actual_diagnostics = completion_diagnostics(raw_response) if diagnostics is None else diagnostics
    expected = _model_response_source(raw_response, trace_id=trace_id, step_index=step_index, diagnostics=actual_diagnostics)
    # 已提供调用诊断时不能在不一致后退化成普通文本来源；非空真实响应也须长度/末次attempt吻合。
    proof_required = require_http or raw_response == "" or bool(actual_diagnostics)
    return source == expected and (expected["http_response_complete"] or not proof_required)


def _diagnostic_string(value: Any, *, secrets: tuple[str, ...] = ()) -> str | None:
    """仅保留有界标识文本，并移除当前凭证的精确回显；不处理模型正文。"""
    if not isinstance(value, str):
        return None
    for secret in secrets:
        if secret:
            value = value.replace(secret, "[redacted]")
    return "".join(character if character.isprintable() else " " for character in value)[:160]


def _diagnostic_text_field(message: dict[str, Any], field_name: str) -> dict[str, Any]:
    """文本诊断只保留存在性、类型及长度，尤其不复制推理原文。"""
    value = message.get(field_name)
    is_text = isinstance(value, str)
    return {
        "present": field_name in message,
        "kind": "string" if is_text else "null" if value is None else "non_string",
        "length": len(value) if is_text else None,
        "empty": value == "" if is_text else None,
        "whitespace_only": bool(value) and not value.strip() if is_text else None,
    }


def _response_diagnostics(
    raw: Any, response: Any, *, secrets: tuple[str, ...], api_protocol: str = "chat_completions",
) -> dict[str, Any]:
    """完整JSON读取后立即投影协议元数据，文本缺失时也保留供应商终止与用量证据。"""
    payload = raw if isinstance(raw, dict) else {}
    choices = payload.get("choices")
    first = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
    message = first.get("message") if isinstance(first.get("message"), dict) else {}
    status = getattr(response, "status", None)
    headers = getattr(response, "headers", None)
    request_ids = {}
    if headers is not None and callable(getattr(headers, "get", None)):
        for name in DIAGNOSTIC_REQUEST_ID_HEADERS:
            value = _diagnostic_string(headers.get(name), secrets=secrets)
            if value is not None:
                request_ids[name] = value
    common = {
        "http_status": status if type(status) is int and 100 <= status <= 599 else None,
        "request_ids": request_ids,
        "response_id": _diagnostic_string(payload.get("id"), secrets=secrets),
        "returned_model": _diagnostic_string(payload.get("model"), secrets=secrets),
        "body_complete": True,
        "response_json_parsed": True,
    }
    if api_protocol == "responses":
        return {**common, "api": "responses"}
    usage = {}
    raw_usage = payload.get("usage")
    if isinstance(raw_usage, dict):
        for name in DIAGNOSTIC_USAGE_FIELDS:
            value = raw_usage.get(name)
            if type(value) is int and 0 <= value <= 10**12:
                usage[name] = value
        for name, fields in (("completion_tokens_details", ("reasoning_tokens", "accepted_prediction_tokens", "rejected_prediction_tokens", "audio_tokens")),
                             ("prompt_tokens_details", ("cached_tokens", "audio_tokens"))):
            detail = raw_usage.get(name)
            if isinstance(detail, dict):
                projected = {key: detail[key] for key in fields if type(detail.get(key)) is int and 0 <= detail[key] <= 10**12}
                if projected:
                    usage[name] = projected
    return {
        **common,
        "finish_reason": _diagnostic_string(first.get("finish_reason"), secrets=secrets),
        "usage": usage,
        "choice_count": len(choices) if isinstance(choices, list) else None,
        "content": _diagnostic_text_field(message, "content"),
        "reasoning_fields": {name: _diagnostic_text_field(message, name) for name in ("reasoning_content", "reasoning")},
    }


class AgentLLMClient(Protocol):
    """定义智能体llmclient需要遵守的抽象接口契约。"""
    def complete(self, messages: list[dict[str, str]], *, trace_id: str, timeout_seconds: float) -> str:
        ...


@dataclass(slots=True)
class AgentLLMConfig:
    """配置模型认证、请求预算和推理模式；供应商专用参数由客户端按提供方发送。"""
    api_key: str
    model: str
    base_url: str
    provider: str = "openai_compatible"
    temperature: float = 0.2
    max_tokens: int = 3200
    response_format: str = "json_object"
    retry_attempts: int = 3
    retry_base_delay_seconds: float = 0.5
    retry_max_delay_seconds: float = 4.0
    max_estimated_tokens_per_day: int = 0
    max_concurrency: int = 3
    thinking_mode: str = "disabled"
    reasoning_effort: str | None = None
    attempt_timeout_seconds: float | None = None
    first_token_timeout_seconds: float | None = None
    stream: bool = True
    stream_include_usage: bool | None = None
    api_protocol: str = "chat_completions"

    def __post_init__(self) -> None:
        """限制客户端发出的请求格式、推理选项、流式参数及传输预算。"""
        if self.provider == "opencode_go" and self.base_url.rstrip("/") not in {OPENCODE_GO_BASE_URL, _OPENCODE_GO_LEGACY_BASE_URL}:
            raise ValueError("OpenCode Go credentials require the official Go endpoint")
        if self.api_protocol not in {"chat_completions", "responses"}:
            raise ValueError("api_protocol must be chat_completions or responses")
        if self.response_format not in ("json_object", "text", ""):
            raise ValueError("response_format must be json_object, text or blank")
        if self.thinking_mode not in ("enabled", "disabled"):
            raise ValueError("thinking_mode must be enabled or disabled")
        if self.reasoning_effort is not None and self.reasoning_effort not in ("low", "high", "max"):
            raise ValueError("reasoning_effort must be None, low, high or max")
        if not isinstance(self.stream, bool):
            raise ValueError("stream must be a boolean")
        if self.stream_include_usage is not None and not isinstance(self.stream_include_usage, bool):
            raise ValueError("stream_include_usage must be None or a boolean")
        if self.attempt_timeout_seconds is not None and (
            isinstance(self.attempt_timeout_seconds, bool)
            or not isinstance(self.attempt_timeout_seconds, (int, float))
            or not math.isfinite(self.attempt_timeout_seconds)
            or self.attempt_timeout_seconds <= 0
        ):
            raise ValueError("attempt_timeout_seconds must be None or a finite positive number")
        if self.first_token_timeout_seconds is not None and (
            isinstance(self.first_token_timeout_seconds, bool)
            or not isinstance(self.first_token_timeout_seconds, (int, float))
            or not math.isfinite(self.first_token_timeout_seconds)
            or self.first_token_timeout_seconds <= 0
        ):
            raise ValueError("first_token_timeout_seconds must be None or a finite positive number")

    @classmethod
    def from_env(cls) -> "AgentLLMConfig | None":
        """读取本地调用配置；缺少认证或模型时不启用远端，非法显式推理配置则报错。"""
        api_key = (
            os.getenv("MAHJONG_LLM_API_KEY")
            or os.getenv("MAHJONG_DEEPSEEK_API_KEY")
            or os.getenv("DEEPSEEK_API_KEY")
        )
        model = os.getenv("MAHJONG_LLM_MODEL")
        if not api_key or not model:
            return None
        provider = (os.getenv("MAHJONG_LLM_PROVIDER") or "openai_compatible").strip().lower()
        return cls(
            api_key=api_key,
            model=model,
            provider=provider,
            base_url=(os.getenv("MAHJONG_LLM_BASE_URL") or default_base_url(provider)).rstrip("/"),
            temperature=env_float("MAHJONG_LLM_TEMPERATURE", 0.2),
            max_tokens=env_int("MAHJONG_LLM_MAX_COMPLETION_TOKENS", 3200),
            response_format=os.getenv("MAHJONG_LLM_RESPONSE_FORMAT", "json_object"),
            retry_attempts=max(1, env_int("MAHJONG_LLM_RETRY_ATTEMPTS", 3)),
            retry_base_delay_seconds=max(0.0, env_float("MAHJONG_LLM_RETRY_BASE_DELAY_SECONDS", 0.5)),
            retry_max_delay_seconds=max(0.0, env_float("MAHJONG_LLM_RETRY_MAX_DELAY_SECONDS", 4.0)),
            max_estimated_tokens_per_day=max(0, env_int("MAHJONG_LLM_MAX_ESTIMATED_TOKENS_PER_DAY", 0)),
            max_concurrency=max(1, env_int("MAHJONG_LLM_MAX_CONCURRENCY", 3)),
            thinking_mode=os.getenv("MAHJONG_LLM_THINKING_MODE", "disabled"),
            reasoning_effort=os.getenv("MAHJONG_LLM_REASONING_EFFORT"),
            attempt_timeout_seconds=optional_positive_env_float("MAHJONG_LLM_ATTEMPT_TIMEOUT_SECONDS"),
            first_token_timeout_seconds=optional_positive_env_float("MAHJONG_LLM_FIRST_TOKEN_TIMEOUT_SECONDS"),
            stream=strict_env_bool("MAHJONG_LLM_STREAM", True),
            stream_include_usage=optional_env_bool("MAHJONG_LLM_STREAM_INCLUDE_USAGE"),
            api_protocol=os.getenv("MAHJONG_LLM_API_PROTOCOL", "chat_completions"),
        )

    def request_diagnostics(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """投影实际发送的协议参数；发出请求前用同一构造器得到配置摘要，不记录消息、地址或凭证。"""
        if payload is None:
            _, payload = self._request_payload([])
        response_format = (payload.get("response_format") or (payload.get("text") or {}).get("format") or {}).get("type")
        diagnostics = {
            "max_tokens": payload.get("max_output_tokens", payload.get("max_tokens")),
            "response_format": _diagnostic_string(response_format, secrets=(self.api_key,)),
            "thinking_mode": (payload.get("thinking") or {}).get("type"),
            "reasoning_effort": payload.get("reasoning_effort") or (payload.get("reasoning") or {}).get("effort"),
        }
        if self.api_protocol == "responses":
            diagnostics["api_protocol"] = self.api_protocol
        return diagnostics

    def _should_send_stream_include_usage(self) -> bool:
        """按协议和供应商决定是否附带 ``stream_options.include_usage``。

        Responses 流在 ``response.completed`` 事件内原生携带用量且不接受 ``stream_options``；
        智谱 GLM / Z.ai 原生流末尾自带 ``usage``，部分兼容网关会拒绝未知 ``stream_options``，
        其余 OpenAI / DeepSeek / 火山方舟 / OpenCode Go 等默认开启以保留完整用量诊断。
        """
        if not self.stream or self.api_protocol != "chat_completions":
            return False
        if self.stream_include_usage is not None:
            return self.stream_include_usage
        return self.provider not in _STREAM_OPTIONS_UNSUPPORTED_PROVIDERS

    def _request_payload(self, messages: list[dict[str, str]]) -> tuple[str, dict[str, Any]]:
        """按供应商和协议构造请求，保留 Runtime 的消息角色和顺序。"""
        base_url = self.base_url.rstrip("/")
        if self.api_protocol == "responses":
            payload: dict[str, Any] = {
                "model": self.model,
                "input": messages,
                "max_output_tokens": self.max_tokens,
                "store": False,
            }
            if self.stream:
                payload["stream"] = True
            if self.response_format:
                payload["text"] = {"format": {"type": self.response_format}}
            if self.thinking_mode == "enabled" and self.reasoning_effort is not None:
                payload["reasoning"] = {"effort": self.reasoning_effort}
            if self.provider == "opencode_go":
                base_url = OPENCODE_GO_BASE_URL
            return f"{base_url}/responses", payload

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.stream:
            payload["stream"] = True
            if self._should_send_stream_include_usage():
                payload["stream_options"] = {"include_usage": True}
        if self.response_format:
            payload["response_format"] = {"type": self.response_format}
        if self.provider in {"deepseek", "opencode_go"}:
            payload["thinking"] = {"type": self.thinking_mode}
            if self.thinking_mode == "enabled":
                # DeepSeek 推理模式忽略采样温度，仅在明确配置时发送推理强度。
                payload.pop("temperature")
                if self.reasoning_effort is not None:
                    payload["reasoning_effort"] = self.reasoning_effort
        elif self.provider in {"zai", "glm", "bigmodel"}:
            payload["thinking"] = {"type": "disabled"}
        elif self.provider in {"volcengine", "ark"} or (
            "ark." in base_url and "volces.com" in base_url and "doubao" in self.model.lower()
        ):
            # 火山方舟豆包系列默认开启深度思考，按配置显式透传 thinking 开关以控制延迟。
            payload["thinking"] = {"type": self.thinking_mode}
        return f"{base_url}/chat/completions", payload


def _remaining_response_seconds(deadline: float, monotonic_fn: Any) -> float:
    """统一检查本次读取截止时间，持续到达的数据不能重新获得一份预算。"""
    remaining = deadline - monotonic_fn()
    if remaining <= 0:
        raise TimeoutError("LLM response deadline exceeded")
    return remaining


class _DeadlineSocket:
    """仅代理本次响应的底层接收，保留 CPython SocketIO 的引用释放协议。

    HTTPResponse.read1 的 chunk 头及 trailer 仍会内部循环 readline；在 recv_into
    边界检查期限才能约束这些读取，同时保留 BufferedReader 已经预读的正文。
    """

    def __init__(self, socket: Any, deadline: float, monotonic_fn: Any) -> None:
        """借用现有连接，不创建 socket、线程或定时器，也不改变 HTTP 解析器。"""
        self._socket = socket
        self._deadline = deadline
        self._monotonic_fn = monotonic_fn

    def set_deadline(self, deadline: float) -> None:
        """在收到首个实质生成 token 后将读取期限切换为整包截止时间，不突破总预算。"""
        self._deadline = deadline

    def recv_into(self, *args: Any, **kwargs: Any) -> int:
        """每次实际接收前收紧 socket 等待时间，并拒绝超时后才到达的数据。"""
        self._socket.settimeout(_remaining_response_seconds(self._deadline, self._monotonic_fn))
        count = self._socket.recv_into(*args, **kwargs)
        _remaining_response_seconds(self._deadline, self._monotonic_fn)
        return count

    def __getattr__(self, name: str) -> Any:
        """委托关闭及 _decref_socketios 等原协议，避免代理延长底层连接生命周期。"""
        return getattr(self._socket, name)


class _SSEEventParser:
    """增量解码 UTF-8 字节流并按 WHATWG Server-Sent Events 规范切分事件帧。

    跨 TCP 分片的多字节中文字符和 ``\\r\\n`` 折行均在缓冲器内严格对齐；未遇到事件空行前
    就发生 EOF 的半截 JSON 行不会被误当作完整事件派发，交由上层按截断流处理。
    """

    def __init__(self) -> None:
        """初始化增量 UTF-8 解码器与单次响应独立的事件行缓冲。"""
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="strict")
        self._stripped_bom = False
        self._buffer = ""
        self._event_type: str | None = None
        self._data_lines: list[str] = []

    def feed(self, chunk: bytes, *, eof: bool = False) -> list[tuple[str | None, str]]:
        """喂入新到达的字节块，返回本次已完成边界的所有 ``(event_type, data)`` 事件。"""
        try:
            text = self._decoder.decode(chunk, final=eof)
        except UnicodeDecodeError as exc:
            if eof:
                # 连接在多字节 UTF-8 字符中间提前断开，属于不完整响应体而非业务 JSON 格式错误。
                raise IncompleteRead(b"", 1) from exc
            raise
        if not self._stripped_bom and (text or eof):
            if text.startswith("\ufeff"):
                text = text[1:]
            if text or eof:
                self._stripped_bom = True
        self._buffer += text
        lines, self._buffer = self._extract_lines(self._buffer, eof=eof)
        events: list[tuple[str | None, str]] = []
        for line in lines:
            self._consume_line(line, events)
        if eof and self._data_lines:
            # 仅容忍末尾 data: [DONE] 省略最后一个空行；未闭合的 JSON 帧保持截断语义。
            trailing = "\n".join(self._data_lines)
            if trailing.strip() == "[DONE]":
                events.append((self._event_type, trailing))
            self._event_type = None
            self._data_lines.clear()
        return events

    @staticmethod
    def _extract_lines(buffer: str, *, eof: bool) -> tuple[list[str], str]:
        """按 ``\\r\\n``、``\\n`` 或独立 ``\\r`` 提取完整行，避免跨分片把 ``\\r\\n`` 拆成两行。"""
        if not buffer:
            return [], ""
        pending_cr = ""
        work = buffer
        if not eof and work.endswith("\r"):
            pending_cr = "\r"
            work = work[:-1]
        lines: list[str] = []
        start = 0
        index = 0
        length = len(work)
        while index < length:
            ch = work[index]
            if ch == "\r":
                lines.append(work[start:index])
                if index + 1 < length and work[index + 1] == "\n":
                    index += 2
                else:
                    index += 1
                start = index
            elif ch == "\n":
                lines.append(work[start:index])
                index += 1
                start = index
            else:
                index += 1
        remainder = work[start:] + pending_cr
        if eof and remainder:
            lines.append(remainder)
            remainder = ""
        return lines, remainder

    def _consume_line(self, line: str, events: list[tuple[str | None, str]]) -> None:
        """消费单行 SSE 文本，忽略 ``:`` 开头的心跳注释行并在空行处派发累积事件。"""
        if line == "":
            if self._data_lines:
                events.append((self._event_type, "\n".join(self._data_lines)))
                self._data_lines.clear()
            self._event_type = None
            return
        if line.startswith(":"):
            return
        if ":" in line:
            field_name, _, value = line.partition(":")
            if value.startswith(" "):
                value = value[1:]
        else:
            field_name, value = line, ""
        if field_name == "data":
            self._data_lines.append(value)
        elif field_name == "event":
            self._event_type = value


@dataclass(slots=True)
class _ChatCompletionsStreamAssembler:
    """按 OpenAI 兼容 Chat Completions SSE 协议拼包，严格分离推理增量与正文增量。

    必须收到 ``data: [DONE]`` 终止帧才视为流完整结束；末尾 ``choices: []`` 的独立 ``usage``
    帧会保留先前累积的候选与 ``finish_reason``，最终输出与非流式响应等价的字典结构。
    """

    event_count: int = 0
    first_token_received: bool = False
    partial_content_length: int = 0
    partial_reasoning_length: int = 0
    stream_stage: str = "waiting_first_token"
    response_id: str | None = None
    returned_model: str | None = None
    finish_reason: str | None = None
    _latest_usage: dict[str, Any] | None = None
    _choice_indices: set[int] = field(default_factory=set)
    _content_parts: list[str] = field(default_factory=list)
    _saw_content_str: bool = False
    _saw_content_key: bool = False
    _saw_content_non_str: Any = None
    _reasoning_content_parts: list[str] = field(default_factory=list)
    _saw_reasoning_content_str: bool = False
    _reasoning_parts: list[str] = field(default_factory=list)
    _saw_reasoning_str: bool = False
    _done_received: bool = False

    def feed_event(self, _event_type: str | None, data: str) -> None:
        """处理单条 Chat Completions SSE ``data`` 载荷，更新首字标记与脱敏长度计数。"""
        stripped = data.strip()
        if not stripped:
            return
        if stripped == "[DONE]":
            self._done_received = True
            return
        payload = json.loads(data)
        if not isinstance(payload, dict):
            raise ValueError("Chat Completions SSE data frame must be a JSON object")
        if "error" in payload and payload["error"] is not None and not payload.get("choices"):
            err = payload["error"]
            code = err.get("code") if isinstance(err, dict) else None
            status_code = code if type(code) is int else None
            msg = err.get("message") if isinstance(err, dict) and isinstance(err.get("message"), str) else "SSE stream upstream error"
            retryable = status_code not in _NON_RETRYABLE_STREAM_ERROR_CODES
            raise _SSEUpstreamError(msg, status_code=status_code, retryable=retryable)

        self.event_count += 1
        if isinstance(payload.get("id"), str) and payload["id"]:
            self.response_id = payload["id"]
        if isinstance(payload.get("model"), str) and payload["model"]:
            self.returned_model = payload["model"]
        if isinstance(payload.get("usage"), dict):
            self._latest_usage = payload["usage"]

        choices = payload.get("choices")
        if not isinstance(choices, list):
            return
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            raw_index = choice.get("index")
            index = raw_index if type(raw_index) is int and raw_index >= 0 else 0
            self._choice_indices.add(index)
            if index != 0:
                continue
            reason = choice.get("finish_reason")
            if isinstance(reason, str) and reason:
                self.finish_reason = reason
            delta = choice.get("delta")
            if not isinstance(delta, dict):
                delta = choice.get("message") if isinstance(choice.get("message"), dict) else None
            if not isinstance(delta, dict):
                continue

            if isinstance(delta.get("reasoning_content"), str):
                self._saw_reasoning_content_str = True
                piece = delta["reasoning_content"]
                if piece:
                    self._reasoning_content_parts.append(piece)
                    self.partial_reasoning_length += len(piece)
                    self.first_token_received = True
                    if self.stream_stage == "waiting_first_token":
                        self.stream_stage = "streaming_reasoning"

            if isinstance(delta.get("reasoning"), str):
                self._saw_reasoning_str = True
                piece = delta["reasoning"]
                if piece:
                    self._reasoning_parts.append(piece)
                    self.partial_reasoning_length += len(piece)
                    self.first_token_received = True
                    if self.stream_stage == "waiting_first_token":
                        self.stream_stage = "streaming_reasoning"

            if "content" in delta:
                self._saw_content_key = True
                content_val = delta["content"]
                if isinstance(content_val, str):
                    self._saw_content_str = True
                    if content_val:
                        self._content_parts.append(content_val)
                        self.partial_content_length += len(content_val)
                        self.first_token_received = True
                        self.stream_stage = "streaming_content"
                elif not self._saw_content_str:
                    self._saw_content_non_str = content_val

    def current_content_text(self) -> str:
        """返回截至当前帧已收到的可见正文拼接前缀（严格不含任何推理字段）。"""
        return "".join(self._content_parts)

    def finalize(self) -> dict[str, Any]:
        """确认收到 ``[DONE]`` 终止帧并构造完整响应字典；半截断流抛出 ``IncompleteRead``。"""
        if not self._done_received:
            raise IncompleteRead(b"", 1)
        self.stream_stage = "completed"
        message: dict[str, Any] = {"role": "assistant"}
        if self._saw_content_str:
            message["content"] = "".join(self._content_parts)
        elif self._saw_content_key:
            message["content"] = self._saw_content_non_str
        if self._saw_reasoning_content_str:
            message["reasoning_content"] = "".join(self._reasoning_content_parts)
        if self._saw_reasoning_str:
            message["reasoning"] = "".join(self._reasoning_parts)

        choices_out: list[dict[str, Any]] = []
        if self._choice_indices:
            choices_out.append({
                "index": 0,
                "finish_reason": self.finish_reason,
                "message": message,
            })
            for extra_index in sorted(self._choice_indices - {0}):
                choices_out.append({"index": extra_index})

        synthesized: dict[str, Any] = {"choices": choices_out}
        if self.response_id is not None:
            synthesized["id"] = self.response_id
        if self.returned_model is not None:
            synthesized["model"] = self.returned_model
        if self._latest_usage is not None:
            synthesized["usage"] = self._latest_usage
        return synthesized


def _response_content_type(response: Any) -> str:
    """提取小写响应 Content-Type，兼容无 headers 属性的轻量单测响应替身。"""
    headers = getattr(response, "headers", None)
    if headers is None or not callable(getattr(headers, "get", None)):
        return ""
    raw = headers.get("Content-Type") or headers.get("content-type") or ""
    return raw.lower() if isinstance(raw, str) else ""


def _sniff_wire_mode(buffer: bytes, *, eof: bool) -> str | None:
    """在响应头未声明类型时区分 SSE 帧与离线测试桩返回的非流式整包 JSON。

    返回 ``"sse"``、``"json"`` 或 ``None``（分片过短尚不足以排除 SSE 前缀且未到 EOF）。
    """
    trimmed = buffer
    if trimmed.startswith(b"\xef\xbb\xbf"):
        trimmed = trimmed[3:]
    trimmed = trimmed.lstrip(b" \t\r\n")
    if not trimmed:
        return "json" if eof else None
    if trimmed.startswith((b"{", b"[")):
        return "json"
    if any(trimmed.startswith(prefix) for prefix in _SSE_SNIFF_PREFIXES):
        return "sse"
    if not eof and len(trimmed) < 6 and any(prefix.startswith(trimmed) for prefix in _SSE_SNIFF_PREFIXES):
        return None
    return "json"


class DailyTokenLedger:
    """进程级保守的每日令牌预算，供所有模型客户端共享。"""

    _lock = threading.Lock()
    _day = date.today()
    _usage: dict[str, int] = {}

    @classmethod
    def reserve(cls, key: str, estimated_tokens: int, limit: int) -> None:
        if limit <= 0:
            return
        with cls._lock:
            today = date.today()
            if cls._day != today:
                cls._day = today
                cls._usage.clear()
            current = cls._usage.get(key, 0)
            if current + estimated_tokens > limit:
                raise RuntimeError(
                    f"daily LLM token budget exceeded for {key}: "
                    f"{current}+{estimated_tokens}>{limit}"
                )
            cls._usage[key] = current + estimated_tokens


_ORIGINAL_URLLIB_OPEN = urllib.request.urlopen


def _create_connection_ipv4_first(
    address: tuple[str, int],
    timeout: float | None = socket._GLOBAL_DEFAULT_TIMEOUT,
    source_address: tuple[str, int] | None = None,
) -> socket.socket:
    """优先尝试 IPv4 建立 TCP 连接，仅当无可用 IPv4 地址时回退 IPv6。

    Python 标准库 ``urllib`` 未实现 Happy Eyeballs（RFC 8305）；在具有 IPv6 DNS 解析但
    IPv6 出口不通或高丢包的本机/办公网络下，串行等待 IPv6 SYN 超时会白白消耗 8~13 秒
    并击穿模型调用超时预算。这里仅在 LLM 客户端建连层按地址族重排，不修改全局 socket。
    """
    host, port = address
    infos = socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM)
    if not infos:
        raise OSError("getaddrinfo returns an empty list")
    ordered = sorted(infos, key=lambda item: (0 if item[0] == socket.AF_INET else 1))
    last_err: OSError | None = None
    for af, socktype, proto, _, sa in ordered:
        sock: socket.socket | None = None
        try:
            sock = socket.socket(af, socktype, proto)
            if timeout is not socket._GLOBAL_DEFAULT_TIMEOUT:
                sock.settimeout(timeout)
            if source_address:
                sock.bind(source_address)
            sock.connect(sa)
            return sock
        except OSError as exc:
            last_err = exc
            if sock is not None:
                sock.close()
    assert last_err is not None
    raise last_err


class _IPv4PreferredHTTPConnection(HTTPConnection):
    """覆盖 HTTP 建连入口以优先使用 IPv4。"""

    def connect(self) -> None:
        """按 IPv4 优先顺序建立明文 TCP 连接。"""
        self.sock = _create_connection_ipv4_first((self.host, self.port), self.timeout, self.source_address)
        if self._tunnel_host:
            self._tunnel()


class _IPv4PreferredHTTPSConnection(HTTPSConnection):
    """覆盖 HTTPS 建连入口以优先使用 IPv4 并保持原有 TLS 校验。"""

    def connect(self) -> None:
        """按 IPv4 优先顺序建立 TCP 连接并完成 TLS 握手。"""
        sock = _create_connection_ipv4_first((self.host, self.port), self.timeout, self.source_address)
        if self._tunnel_host:
            self.sock = sock
            self._tunnel()
            server_hostname = self._tunnel_host
        else:
            server_hostname = self.host
        self.sock = self._context.wrap_socket(sock, server_hostname=server_hostname)


class _IPv4PreferredHTTPHandler(urllib.request.HTTPHandler):
    """为 urllib 提供 IPv4 优先的 HTTP Handler。"""

    def http_open(self, req: urllib.request.Request) -> Any:
        """使用 IPv4 优先连接类打开 HTTP 请求。"""
        return self.do_open(_IPv4PreferredHTTPConnection, req)


class _IPv4PreferredHTTPSHandler(urllib.request.HTTPSHandler):
    """为 urllib 提供 IPv4 优先的 HTTPS Handler。"""

    def https_open(self, req: urllib.request.Request) -> Any:
        """使用 IPv4 优先连接类打开 HTTPS 请求。"""
        return self.do_open(_IPv4PreferredHTTPSConnection, req, context=self._context)


_IPV4_PREFERRED_OPENER = urllib.request.build_opener(
    _IPv4PreferredHTTPHandler(),
    _IPv4PreferredHTTPSHandler(),
)


def ipv4_preferred_urlopen(request: Any, *, timeout: float | None = None) -> Any:
    """默认 LLM 请求入口：若测试替换了 ``urllib.request.urlopen`` 则尊重测试替身，否则优先 IPv4。"""
    if urllib.request.urlopen is not _ORIGINAL_URLLIB_OPEN:
        return urllib.request.urlopen(request, timeout=timeout)
    if timeout is None:
        return _IPV4_PREFERRED_OPENER.open(request)
    return _IPV4_PREFERRED_OPENER.open(request, timeout=timeout)


@dataclass(slots=True)
class OpenAICompatibleAgentClient:
    """在同一超时和重试预算内调用 Chat Completions 或 Responses，并返回供 Runtime 校验的文本。"""

    config: AgentLLMConfig
    urlopen: Any = ipv4_preferred_urlopen
    fallback_client: AgentLLMClient | None = None
    sleep_fn: Any = time.sleep
    monotonic_fn: Any = time.monotonic
    random_fn: Any = random.random
    request_observer: Any = field(default=None, repr=False)
    _concurrency_gate: threading.BoundedSemaphore = field(init=False, repr=False)
    _concurrency_metrics_lock: threading.Lock = field(init=False, repr=False)
    _active_provider_requests: int = field(init=False, default=0, repr=False)
    _waiting_provider_requests: int = field(init=False, default=0, repr=False)
    _max_active_provider_requests: int = field(init=False, default=0, repr=False)
    _max_waiting_provider_requests: int = field(init=False, default=0, repr=False)
    _http_metrics: dict[str, int] = field(init=False, default_factory=lambda: {
        "http_attempts": 0, "http_retries": 0, "http_recoveries": 0, "http_timeouts": 0,
    }, repr=False)

    def __post_init__(self) -> None:
        """完成数据类初始化后的依赖组装和不变量校验。"""
        self._concurrency_gate = threading.BoundedSemaphore(max(1, int(self.config.max_concurrency)))
        self._concurrency_metrics_lock = threading.Lock()

    def _observe_request(self, trace_id: str, step: str, diagnostics: dict, attempt: int, **details: Any) -> None:
        """在 HTTP 边界记录状态，只传递安全字段，观察失败不改变重试或请求结果。"""
        if self.request_observer is None:
            return
        try:
            self.request_observer(trace_id, step, {
                "call_id": diagnostics["call_id"], "model": diagnostics["requested_model"],
                "attempt": attempt, **details,
            })
        except (OSError, ValueError):
            # 日志不可写不能阻断本次模型调用。
            pass

    @classmethod
    def from_env(cls) -> "OpenAICompatibleAgentClient | None":
        config = AgentLLMConfig.from_env()
        if config is None:
            return None
        fallback = fallback_client_from_env(config)
        return cls(config=config, fallback_client=fallback)

    def complete(
        self, messages: list[dict[str, str]], *, trace_id: str, timeout_seconds: float,
        reserve_retry_time: bool = True,
        thinking_mode_override: str | None = None,
        reasoning_effort_override: str | None = None,
        on_content_progress: Callable[[str], None] | None = None,
    ) -> str:
        """发起有界调用。由上游单独预留重投窗口时，HTTP 首请求可以使用整个当前时段。"""
        return self._complete(
            messages, trace_id=trace_id, timeout_seconds=timeout_seconds,
            attempts=max(1, self.config.retry_attempts), reserve_retry_time=reserve_retry_time,
            thinking_mode_override=thinking_mode_override,
            reasoning_effort_override=reasoning_effort_override,
            on_content_progress=on_content_progress,
        )

    def complete_once(
        self, messages: list[dict[str, str]], *, trace_id: str, timeout_seconds: float,
        thinking_mode_override: str | None = None,
        reasoning_effort_override: str | None = None,
        on_content_progress: Callable[[str], None] | None = None,
    ) -> str:
        """给已经预留时限的恢复调用一次完整的主路由网络尝试，共用并发和凭证约束。"""
        return self._complete(
            messages, trace_id=trace_id, timeout_seconds=timeout_seconds, attempts=1,
            use_fallback=False,
            thinking_mode_override=thinking_mode_override,
            reasoning_effort_override=reasoning_effort_override,
            on_content_progress=on_content_progress,
        )

    def _effective_config(
        self,
        *,
        thinking_mode_override: str | None = None,
        reasoning_effort_override: str | None = None,
    ) -> AgentLLMConfig:
        """构造单次请求的临时思考配置副本，不修改客户端共享配置。"""
        if thinking_mode_override is None and reasoning_effort_override is None:
            return self.config
        thinking_mode = self.config.thinking_mode if thinking_mode_override is None else thinking_mode_override
        if thinking_mode == "disabled":
            reasoning_effort = None
        elif reasoning_effort_override is not None:
            reasoning_effort = reasoning_effort_override
        else:
            reasoning_effort = self.config.reasoning_effort
        return replace(self.config, thinking_mode=thinking_mode, reasoning_effort=reasoning_effort)

    def _complete(
        self, messages: list[dict[str, str]], *, trace_id: str, timeout_seconds: float, attempts: int,
        use_fallback: bool = True, reserve_retry_time: bool = True,
        thinking_mode_override: str | None = None,
        reasoning_effort_override: str | None = None,
        on_content_progress: Callable[[str], None] | None = None,
    ) -> str:
        """在已选路由策略下保留相同的调用级预算、并发门禁和诊断合同。"""
        started = time.perf_counter()
        diagnostics: dict[str, Any] = {
            "schema_version": 1, "call_id": f"llm_call_{uuid.uuid4().hex}", "route": "primary",
            "provider": _diagnostic_string(self.config.provider, secrets=(self.config.api_key,)),
            "requested_model": _diagnostic_string(self.config.model, secrets=(self.config.api_key,)),
            "timeout_budget_seconds": timeout_seconds if math.isfinite(timeout_seconds) else None,
            "attempts": [],
        }
        external_deadline = external_call_deadline.get()
        if external_deadline is not None:
            diagnostics["requested_timeout_budget_seconds"] = diagnostics["timeout_budget_seconds"]
            if external_deadline <= time.monotonic():
                raise ExternalCallBudgetExhausted(diagnostics, started=started)
        estimated = sum(estimate_tokens(item.get("content", "")) for item in messages) + self.config.max_tokens
        try:
            DailyTokenLedger.reserve(
                f"{self.config.provider}:{self.config.model}",
                estimated,
                self.config.max_estimated_tokens_per_day,
            )
        except RuntimeError as budget_error:
            # 预算失败仍在备用模型路径之外，报告只补充本地拒绝证据。
            diagnostics.update(error_type=type(budget_error).__name__, failure_reason="daily_token_budget",
                               total_elapsed_ms=round((time.perf_counter() - started) * 1000, 3))
            budget_error._completion_diagnostics = deepcopy(diagnostics)
            raise
        if external_deadline is not None:
            # 估算及本地预算检查的耗时也占用补试窗口，不能把它加回 HTTP 尝试。
            remaining_external = external_deadline - time.monotonic()
            if remaining_external <= 0:
                raise ExternalCallBudgetExhausted(diagnostics, started=started)
            timeout_seconds = min(timeout_seconds, remaining_external)
            diagnostics["timeout_budget_seconds"] = timeout_seconds
        deadline = self.monotonic_fn() + max(0.0, timeout_seconds)
        try:
            content = self._complete_primary_with_concurrency_limit(
                messages,
                trace_id=trace_id,
                deadline=deadline,
                diagnostics=diagnostics,
                attempts=attempts,
                reserve_retry_time=reserve_retry_time,
                use_fallback=use_fallback,
                thinking_mode_override=thinking_mode_override,
                reasoning_effort_override=reasoning_effort_override,
                on_content_progress=on_content_progress,
            )
            diagnostics["total_elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
            return LLMCompletionText(content, diagnostics)
        except Exception as primary_error:
            diagnostics["error_type"] = type(primary_error).__name__
            diagnostics["total_elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
            primary_error._completion_diagnostics = deepcopy(diagnostics)
            if not use_fallback or self.fallback_client is None:
                raise
            remaining = deadline - self.monotonic_fn()
            if remaining <= 0:
                raise primary_error
            try:
                if on_content_progress is not None and isinstance(self.fallback_client, OpenAICompatibleAgentClient):
                    content = self.fallback_client.complete(
                        messages,
                        trace_id=trace_id,
                        timeout_seconds=remaining,
                        on_content_progress=on_content_progress,
                    )
                else:
                    content = self.fallback_client.complete(messages, trace_id=trace_id, timeout_seconds=remaining)
                _remaining_response_seconds(deadline, self.monotonic_fn)
                return LLMCompletionText(content, {
                    "schema_version": 1, "call_id": diagnostics["call_id"], "route": "fallback",
                    "primary": diagnostics, "fallback": completion_diagnostics(content),
                    "total_elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
                })
            except Exception as fallback_error:
                combined = RuntimeError(
                    f"primary and fallback LLM calls failed; primary={primary_error}; fallback={fallback_error}"
                )
                combined._completion_diagnostics = {
                    "schema_version": 1, "call_id": diagnostics["call_id"], "route": "fallback",
                    "primary": diagnostics, "fallback": completion_diagnostics(fallback_error),
                    "error_type": type(fallback_error).__name__,
                    "total_elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
                }
                raise combined from fallback_error

    def _complete_primary_with_concurrency_limit(
        self,
        messages: list[dict[str, str]],
        *,
        trace_id: str,
        deadline: float,
        diagnostics: dict[str, Any],
        attempts: int,
        reserve_retry_time: bool,
        use_fallback: bool = True,
        thinking_mode_override: str | None = None,
        reasoning_effort_override: str | None = None,
        on_content_progress: Callable[[str], None] | None = None,
    ) -> str:
        """在启动重试循环前应用提供方背压。

        队列等待会消耗与 HTTP 请求相同的端到端超时。这可以防止主代理、文案和审查者调用的突发压垮单个提供方，同时防止无界本地队列。
        """

        queue_started = time.perf_counter()
        with self._concurrency_metrics_lock:
            self._waiting_provider_requests += 1
            self._max_waiting_provider_requests = max(
                self._max_waiting_provider_requests,
                self._waiting_provider_requests,
            )
        remaining = deadline - self.monotonic_fn()
        acquired = False
        try:
            if remaining > 0:
                acquired = self._concurrency_gate.acquire(timeout=remaining)
        finally:
            diagnostics["queue_wait_ms"] = round((time.perf_counter() - queue_started) * 1000, 3)
            with self._concurrency_metrics_lock:
                self._waiting_provider_requests -= 1
        if not acquired:
            diagnostics["failure_reason"] = "provider_slot_timeout" if remaining > 0 else "request_deadline_exhausted"
            raise RuntimeError("LLM concurrency queue timed out before a provider slot became available")

        try:
            with self._concurrency_metrics_lock:
                self._active_provider_requests += 1
                self._max_active_provider_requests = max(
                    self._max_active_provider_requests,
                    self._active_provider_requests,
                )
            remaining = deadline - self.monotonic_fn()
            if remaining <= 0:
                diagnostics["failure_reason"] = "provider_slot_timeout"
                raise RuntimeError("LLM request timed out while waiting for a provider slot")
            return self._complete_with_retry(messages, trace_id=trace_id, deadline=deadline,
                                             diagnostics=diagnostics, attempts=attempts,
                                             reserve_retry_time=reserve_retry_time,
                                             use_fallback=use_fallback,
                                             thinking_mode_override=thinking_mode_override,
                                             reasoning_effort_override=reasoning_effort_override,
                                             on_content_progress=on_content_progress)
        finally:
            with self._concurrency_metrics_lock:
                self._active_provider_requests -= 1
            self._concurrency_gate.release()

    def concurrency_metrics(self) -> dict[str, int | float | None]:
        """只公开背压、HTTP 尝试与传输恢复计数，不记录认证、请求正文或模型推理内容。"""
        with self._concurrency_metrics_lock:
            return {
                "configured_max_concurrency": max(1, int(self.config.max_concurrency)),
                "active_provider_requests": self._active_provider_requests,
                "waiting_provider_requests": self._waiting_provider_requests,
                "max_active_provider_requests": self._max_active_provider_requests,
                "max_waiting_provider_requests": self._max_waiting_provider_requests,
                "configured_attempt_timeout_seconds": self.config.attempt_timeout_seconds,
                **self._http_metrics,
            }

    def _record_http_metric(self, name: str) -> None:
        """在既有指标锁内累计传输事实，与模型动作合同纠错次数分开。"""
        with self._concurrency_metrics_lock:
            self._http_metrics[name] += 1

    def _record_http_timeout(self, error: Exception) -> bool:
        """统计原生超时及 urllib 保留原异常的封装，不按错误文本猜测类型。"""
        if not _native_transport_timeout(error):
            return False
        self._record_http_metric("http_timeouts")
        return True

    def _read_response_body(self, response: Any, *, deadline: float) -> bytes:
        """在同一截止时间内读取完整正文；成功和 HTTP 错误响应共用此边界。

        CPython 的成功响应直接是 HTTPResponse，HTTPError.fp 才包装该对象。
        经核验的 HTTPResponse.fp.raw 是 SocketIO；局部替换其 _sock 不丢预读数据。
        这约束正文与 chunk 元数据，不更换 urllib 的连接、TLS 或响应头读取实现。
        仅有 read() 的注入测试响应保持单次读取，并在返回后核对期限。
        """
        actual = response.fp if isinstance(response, urllib.error.HTTPError) else response
        socket_io = proxy = original_socket = None
        _remaining_response_seconds(deadline, self.monotonic_fn)
        if isinstance(actual, HTTPResponse) and actual.fp is not None:
            socket_io = getattr(actual.fp, "raw", None)
            if not isinstance(socket_io, SocketIO) or getattr(socket_io, "_sock", None) is None:
                raise RuntimeError("HTTPResponse has no deadline-capable SocketIO")
            original_socket = socket_io._sock
            proxy = _DeadlineSocket(original_socket, deadline, self.monotonic_fn)
            socket_io._sock = proxy
        try:
            read1 = getattr(actual, "read1", None)
            if not callable(read1):
                body = actual.read()
                _remaining_response_seconds(deadline, self.monotonic_fn)
                return body
            expected_length = actual.length if isinstance(actual, HTTPResponse) and not actual.chunked else None
            chunks: list[bytes] = []
            received = 0
            while True:
                _remaining_response_seconds(deadline, self.monotonic_fn)
                chunk = read1(64 * 1024)
                _remaining_response_seconds(deadline, self.monotonic_fn)
                if not chunk:
                    break
                chunks.append(chunk)
                received += len(chunk)
            # read1 对 Content-Length 提前 EOF 不主动报错，必须保留原 read 的完整性保障。
            if expected_length is not None and received < expected_length:
                raise IncompleteRead(b"", expected_length - received)
            return b"".join(chunks)
        finally:
            # EOF/关闭时 SocketIO 已把 _sock 设为 None；不能恢复引用而复活已释放的连接。
            if socket_io is not None and socket_io._sock is proxy:
                socket_io._sock = original_socket

    def _read_and_parse_response(
        self,
        response: Any,
        *,
        api_protocol: str,
        attempt_started_monotonic: float,
        ttft_deadline: float | None,
        attempt_deadline: float,
        attempt_diagnostics: dict[str, Any],
        on_content_progress: Callable[[str], None] | None = None,
    ) -> Any:
        """流式读取并解析 SSE 或向后兼容的非流式 JSON 响应，支持首字到达后放宽截止时间。

        首字到达前，底层 ``_DeadlineSocket`` 受 ``ttft_deadline`` 约束，心跳注释或空握手帧
        不能延长等待窗口；一旦收到首个非空推理或正文 token，立即切换为 ``attempt_deadline``，
        并在失败或超时退出时安全记录已生成长度与阶段诊断（绝不保存推理或正文原文）。
        """
        actual = response.fp if isinstance(response, urllib.error.HTTPError) else response
        socket_io = proxy = original_socket = None
        active_deadline = ttft_deadline if ttft_deadline is not None else attempt_deadline
        _remaining_response_seconds(active_deadline, self.monotonic_fn)
        if isinstance(actual, HTTPResponse) and actual.fp is not None:
            socket_io = getattr(actual.fp, "raw", None)
            if not isinstance(socket_io, SocketIO) or getattr(socket_io, "_sock", None) is None:
                raise RuntimeError("HTTPResponse has no deadline-capable SocketIO")
            original_socket = socket_io._sock
            proxy = _DeadlineSocket(original_socket, active_deadline, self.monotonic_fn)
            socket_io._sock = proxy

        content_type = _response_content_type(response)
        wire_mode: str | None = (
            "sse" if "text/event-stream" in content_type
            else "json" if "application/json" in content_type
            else None
        )
        sse_parser: _SSEEventParser | None = _SSEEventParser() if wire_mode == "sse" else None
        assembler: _ChatCompletionsStreamAssembler | ResponsesStreamAssembler | None = (
            (ResponsesStreamAssembler() if api_protocol == "responses" else _ChatCompletionsStreamAssembler())
            if wire_mode == "sse"
            else None
        )
        first_token_seen = False
        ttft_ms: float | None = None
        secrets = (self.config.api_key,)

        def mark_first_token() -> None:
            nonlocal active_deadline, first_token_seen, ttft_ms
            if first_token_seen:
                return
            first_token_seen = True
            ttft_ms = round(max(0.0, (self.monotonic_fn() - attempt_started_monotonic) * 1000.0), 3)
            active_deadline = attempt_deadline
            if proxy is not None:
                proxy.set_deadline(attempt_deadline)

        last_reported_content_len = 0

        def consume_sse_bytes(data: bytes, *, eof: bool) -> None:
            nonlocal last_reported_content_len
            assert sse_parser is not None and assembler is not None
            for event_type, event_data in sse_parser.feed(data, eof=eof):
                assembler.feed_event(event_type, event_data)
                if assembler.first_token_received:
                    mark_first_token()
                if on_content_progress is not None and assembler.partial_content_length > last_reported_content_len:
                    last_reported_content_len = assembler.partial_content_length
                    try:
                        on_content_progress(assembler.current_content_text())
                    except Exception:
                        # 投机预热回调异常必须与主传输隔离，不能中断正常模型收包。
                        pass

        def flush_stream_diagnostics() -> None:
            if assembler is None:
                if ttft_deadline is not None:
                    attempt_diagnostics["first_token_received"] = first_token_seen
                    if ttft_ms is not None:
                        attempt_diagnostics["ttft_ms"] = ttft_ms
                return
            attempt_diagnostics["streamed"] = True
            attempt_diagnostics["first_token_received"] = first_token_seen
            attempt_diagnostics["ttft_ms"] = ttft_ms
            attempt_diagnostics["stream_stage"] = assembler.stream_stage
            attempt_diagnostics["sse_event_count"] = assembler.event_count
            attempt_diagnostics["partial_content_length"] = assembler.partial_content_length
            attempt_diagnostics["partial_reasoning_length"] = assembler.partial_reasoning_length
            if assembler.response_id is not None and attempt_diagnostics.get("response_id") is None:
                attempt_diagnostics["response_id"] = _diagnostic_string(assembler.response_id, secrets=secrets)
            if assembler.returned_model is not None and attempt_diagnostics.get("returned_model") is None:
                attempt_diagnostics["returned_model"] = _diagnostic_string(assembler.returned_model, secrets=secrets)
            finish_reason = getattr(assembler, "finish_reason", None)
            if finish_reason is not None and attempt_diagnostics.get("finish_reason") is None:
                attempt_diagnostics["finish_reason"] = _diagnostic_string(finish_reason, secrets=secrets)

        try:
            read1 = getattr(actual, "read1", None)
            if not callable(read1):
                body = actual.read()
                _remaining_response_seconds(active_deadline, self.monotonic_fn)
                if wire_mode is None:
                    wire_mode = _sniff_wire_mode(body, eof=True)
                if wire_mode == "sse":
                    sse_parser = _SSEEventParser()
                    assembler = ResponsesStreamAssembler() if api_protocol == "responses" else _ChatCompletionsStreamAssembler()
                    consume_sse_bytes(body, eof=True)
                    _remaining_response_seconds(attempt_deadline, self.monotonic_fn)
                    return assembler.finalize()
                if body.strip():
                    mark_first_token()
                _remaining_response_seconds(attempt_deadline, self.monotonic_fn)
                return json.loads(body.decode("utf-8"))

            expected_length = actual.length if isinstance(actual, HTTPResponse) and not actual.chunked else None
            sniff_buffer = bytearray()
            json_chunks: list[bytes] = []
            received = 0
            while True:
                _remaining_response_seconds(active_deadline, self.monotonic_fn)
                chunk = read1(64 * 1024)
                _remaining_response_seconds(active_deadline, self.monotonic_fn)
                if not chunk:
                    break
                received += len(chunk)
                if wire_mode is None:
                    sniff_buffer.extend(chunk)
                    decided = _sniff_wire_mode(bytes(sniff_buffer), eof=False)
                    if decided is None:
                        continue
                    wire_mode = decided
                    buffered = bytes(sniff_buffer)
                    sniff_buffer.clear()
                    if wire_mode == "sse":
                        sse_parser = _SSEEventParser()
                        assembler = ResponsesStreamAssembler() if api_protocol == "responses" else _ChatCompletionsStreamAssembler()
                        consume_sse_bytes(buffered, eof=False)
                    else:
                        json_chunks.append(buffered)
                        if buffered.strip():
                            mark_first_token()
                elif wire_mode == "sse":
                    consume_sse_bytes(chunk, eof=False)
                else:
                    json_chunks.append(chunk)
                    if not first_token_seen and chunk.strip():
                        mark_first_token()

            if wire_mode is None:
                buffered = bytes(sniff_buffer)
                sniff_buffer.clear()
                wire_mode = _sniff_wire_mode(buffered, eof=True)
                if wire_mode == "sse":
                    sse_parser = _SSEEventParser()
                    assembler = ResponsesStreamAssembler() if api_protocol == "responses" else _ChatCompletionsStreamAssembler()
                    consume_sse_bytes(buffered, eof=True)
                    if expected_length is not None and received < expected_length:
                        raise IncompleteRead(b"", expected_length - received)
                    return assembler.finalize()
                json_chunks.append(buffered)
                if buffered.strip():
                    mark_first_token()

            if expected_length is not None and received < expected_length:
                raise IncompleteRead(b"", expected_length - received)

            if wire_mode == "sse":
                consume_sse_bytes(b"", eof=True)
                return assembler.finalize()
            return json.loads(b"".join(json_chunks).decode("utf-8"))
        finally:
            flush_stream_diagnostics()
            if socket_io is not None and socket_io._sock is proxy:
                socket_io._sock = original_socket

    def _complete_with_retry(
        self,
        messages: list[dict[str, str]],
        *,
        trace_id: str,
        deadline: float,
        diagnostics: dict[str, Any],
        attempts: int,
        reserve_retry_time: bool,
        use_fallback: bool = True,
        thinking_mode_override: str | None = None,
        reasoning_effort_override: str | None = None,
        on_content_progress: Callable[[str], None] | None = None,
    ) -> str:
        """在同一总超时和次数预算内重试传输失败，支持 TTFT 首字超时快速熔断切备用。"""
        effective_config = self._effective_config(
            thinking_mode_override=thinking_mode_override,
            reasoning_effort_override=reasoning_effort_override,
        )
        endpoint, payload = effective_config._request_payload(messages)
        api_protocol = effective_config.api_protocol
        diagnostics["request"] = effective_config.request_diagnostics(payload)
        last_error: Exception | None = None
        fast_fail_to_fallback = bool(use_fallback and self.fallback_client is not None)
        if effective_config.first_token_timeout_seconds is not None:
            effective_ttft_cap: float | None = effective_config.first_token_timeout_seconds
        elif fast_fail_to_fallback and effective_config.stream:
            # 挂载备用模型且开启流式时，默认启用首字超时保护，避免主路由彻底卡死耗尽总预算。
            effective_ttft_cap = DEFAULT_FALLBACK_FIRST_TOKEN_TIMEOUT_SECONDS
        else:
            effective_ttft_cap = None
        # 常规调用给第二次尝试保留时间。上游已分配重投窗口时，首请求使用整个当前时段；
        # 快速失败且仍有时间则按原配置重试，显式单次超时仍是上限。
        attempt_time_divisor = min(2, attempts) if reserve_retry_time else 1
        attempt_cap = max(0.0, deadline - self.monotonic_fn()) / attempt_time_divisor
        if self.config.attempt_timeout_seconds is not None:
            attempt_cap = min(attempt_cap, self.config.attempt_timeout_seconds)
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json; charset=utf-8",
            "X-Trace-Id": trace_id,
        }
        if effective_config.stream:
            headers["Accept"] = "text/event-stream, application/json"
        if self.config.provider == "opencode_go":
            # 按前缀或显式会话生成稳定路由键，提升 KV Cache 命中率且不泄露原始会话或渠道 ID。
            scope = _LLM_CONVERSATION_SCOPE.get()
            session = _opencode_session_key(messages, model=effective_config.model, scope=scope, trace_id=trace_id)
            digest = hmac.new(self.config.api_key.encode(), session.encode(), "sha256").hexdigest()
            headers.update({"X-Opencode-Session": f"ses_{digest[:32]}", "User-Agent": "mahjong-ops-agent/1.0"})
        for attempt in range(1, attempts + 1):
            remaining = deadline - self.monotonic_fn()
            if remaining <= 0:
                break
            attempt_started_monotonic = self.monotonic_fn()
            attempt_deadline = min(deadline, attempt_started_monotonic + attempt_cap)
            request = urllib.request.Request(
                endpoint,
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            attempt_diagnostics: dict[str, Any] = {
                "attempt_id": f"llm_attempt_{uuid.uuid4().hex}", "attempt_index": attempt,
                "body_complete": False, "response_json_parsed": False,
            }
            diagnostics["attempts"].append(attempt_diagnostics)
            http_started = time.perf_counter()
            phase = "before_request"
            ttft_deadline: float | None = None
            try:
                request_timeout = _remaining_response_seconds(attempt_deadline, self.monotonic_fn)
                # 有效单次预算只收紧，不能因后续尝试构建更快而悄悄扩大。
                attempt_cap = min(attempt_cap, request_timeout)
                attempt_diagnostics["timeout_seconds"] = request_timeout
                if effective_ttft_cap is not None:
                    initial_timeout = min(request_timeout, effective_ttft_cap)
                    ttft_deadline = min(attempt_deadline, attempt_started_monotonic + initial_timeout)
                    attempt_diagnostics["first_token_timeout_seconds"] = initial_timeout
                else:
                    initial_timeout = request_timeout
                self._record_http_metric("http_attempts")
                if attempt > 1:
                    self._record_http_metric("http_retries")
                self._observe_request(trace_id, "llm_http_attempt_started", diagnostics, attempt)
                phase = "response_headers"
                with self.urlopen(request, timeout=initial_timeout) as response:
                    phase = "response_body"
                    attempt_diagnostics.update(_response_diagnostics(
                        {}, response, secrets=(self.config.api_key,), api_protocol=api_protocol,
                    ))
                    attempt_diagnostics.update(body_complete=False, response_json_parsed=False)
                    raw = self._read_and_parse_response(
                        response,
                        api_protocol=api_protocol,
                        attempt_started_monotonic=attempt_started_monotonic,
                        ttft_deadline=ttft_deadline,
                        attempt_deadline=attempt_deadline,
                        attempt_diagnostics=attempt_diagnostics,
                        on_content_progress=on_content_progress,
                    )
                    attempt_diagnostics["body_complete"] = True
                    attempt_diagnostics.update(_response_diagnostics(
                        raw, response, secrets=(self.config.api_key,), api_protocol=api_protocol,
                    ))
                phase = "response_parsed"
                if api_protocol == "responses":
                    parsed = parse_responses_output(raw)
                    attempt_diagnostics.update(parsed.diagnostics)
                    if parsed.text is None:
                        attempt_diagnostics["error_type"] = "LLMResponseFormatError"
                        raise LLMResponseFormatError(parsed.error or "Responses output has no text", diagnostics)
                    content = parsed.text
                else:
                    content = content_from_response(raw, diagnostics=diagnostics)
                _remaining_response_seconds(attempt_deadline, self.monotonic_fn)
                if attempt > 1:
                    self._record_http_metric("http_recoveries")
                return content
            except urllib.error.HTTPError as exc:
                attempt_diagnostics.update(_response_diagnostics(
                    {}, exc, secrets=(self.config.api_key,), api_protocol=api_protocol,
                ))
                attempt_diagnostics.update(http_status=exc.code, error_type=type(exc).__name__, body_complete=False, response_json_parsed=False)
                attempt_diagnostics["failure_reason"] = _eval_failure_reason(exc, phase)
                try:
                    with exc:
                        body = self._read_response_body(exc, deadline=attempt_deadline)
                        attempt_diagnostics["body_complete"] = True
                        note = http_error_note(exc, body)
                except (urllib.error.URLError, TimeoutError, IncompleteRead, ConnectionError) as body_error:
                    self._record_http_timeout(body_error)
                    note = f"LLM HTTP error {exc.code} {exc.reason}: response body failed: {type(body_error).__name__}: {body_error}"
                last_error = RuntimeError(note)
                if exc.code not in RETRYABLE_HTTP_STATUS:
                    raise last_error from exc
            except LLMResponseFormatError as exc:
                attempt_diagnostics["failure_reason"] = _eval_failure_reason(exc, phase)
                raise
            except (_SSEUpstreamError, ResponsesStreamError) as exc:
                safe_msg = _diagnostic_string(str(exc), secrets=(self.config.api_key,)) or "SSE stream error"
                attempt_diagnostics["error_type"] = type(exc).__name__
                attempt_diagnostics["failure_reason"] = _eval_failure_reason(exc, phase)
                if exc.status_code is not None:
                    attempt_diagnostics["stream_error_code"] = exc.status_code
                last_error = RuntimeError(f"LLM stream error: {safe_msg}")
                if not exc.retryable:
                    raise last_error from exc
            # 响应体截断发生在JSON解析前；与既有网络失败共用次数与总超时预算，
            # 不把不完整文本交给模型动作解析，更不据语义判定结果重试。
            except (urllib.error.URLError, TimeoutError, IncompleteRead, ConnectionError, json.JSONDecodeError, UnicodeDecodeError) as exc:
                attempt_diagnostics["error_type"] = type(exc).__name__
                attempt_diagnostics["failure_reason"] = _eval_failure_reason(exc, phase)
                is_timeout = self._record_http_timeout(exc)
                if is_timeout:
                    attempt_diagnostics["transport_timeout"] = True
                    if phase == "response_headers" and ttft_deadline is not None:
                        attempt_diagnostics.setdefault("first_token_received", False)
                        attempt_diagnostics.setdefault("stream_stage", "waiting_headers")
                    if ttft_deadline is not None and not attempt_diagnostics.get("first_token_received", False):
                        attempt_diagnostics["ttft_timeout_triggered"] = True
                last_error = RuntimeError(f"LLM request failed: {type(exc).__name__}: {exc}")
                # 首字未到达超时且存在可用备用模型时，立即熔断跳过主路由后续重试，把剩余总预算留给备用模型。
                if is_timeout and fast_fail_to_fallback and not attempt_diagnostics.get("first_token_received", False):
                    raise last_error from exc
            finally:
                attempt_diagnostics["http_elapsed_ms"] = round((time.perf_counter() - http_started) * 1000, 3)

            if attempt >= attempts:
                break
            delay = min(
                self.config.retry_max_delay_seconds,
                self.config.retry_base_delay_seconds * (2 ** (attempt - 1)),
            )
            delay *= 1.0 + max(0.0, min(1.0, float(self.random_fn()))) * 0.1
            remaining = deadline - self.monotonic_fn()
            if remaining <= delay:
                break
            self._observe_request(
                trace_id, "llm_http_retry_scheduled", diagnostics, attempt,
                error_type=attempt_diagnostics.get("error_type"),
                http_status=attempt_diagnostics.get("http_status"),
                delay_ms=round(delay * 1000),
            )
            if delay > 0:
                self.sleep_fn(delay)
        if last_error is not None:
            raise last_error
        diagnostics["failure_reason"] = "request_deadline_exhausted"
        raise RuntimeError("LLM request timed out before response completed")


@dataclass(slots=True)
class StaticAgentClient:
    """按预设顺序返回模型输出的确定性测试客户端。"""

    outputs: list[str]
    calls: list[dict[str, Any]] = field(default_factory=list)

    def complete(self, messages: list[dict[str, str]], *, trace_id: str, timeout_seconds: float) -> str:
        self.calls.append({"trace_id": trace_id, "timeout_seconds": timeout_seconds, "messages": messages})
        if not self.outputs:
            raise RuntimeError("StaticAgentClient has no output left")
        return self.outputs.pop(0)


def content_from_response(raw: dict[str, Any], *, diagnostics: dict[str, Any] | None = None) -> str:
    """仅提取协议中的原始文本；空串交给既有动作合同拒绝，缺失文本保留安全诊断。"""
    choices = raw.get("choices") if isinstance(raw, dict) else None
    if not isinstance(choices, list) or not choices:
        raise LLMResponseFormatError("LLM response has no choices", diagnostics or {})
    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    if not isinstance(message, dict) or not isinstance(message.get("content"), str):
        raise LLMResponseFormatError("LLM response has no text content", diagnostics or {})
    return str(message["content"])


def http_error_note(exc: urllib.error.HTTPError, body: bytes) -> str:
    """只格式化已经受截止时间约束且完整读完的错误体，不能在错误处理里重新无界读取。"""
    return f"LLM HTTP error {exc.code} {exc.reason}: {body.decode('utf-8', errors='replace')[:300]}"


def default_base_url(provider: str) -> str:
    """构建默认baseurl实现，供未显式注入依赖的本地运行使用。"""
    if provider == "opencode_go":
        return OPENCODE_GO_BASE_URL
    if provider == "deepseek":
        return "https://api.deepseek.com"
    if provider in {"zai", "glm", "bigmodel"}:
        return "https://api.z.ai/api/paas/v4"
    return "https://api.openai.com/v1"


def same_model_route(primary: AgentLLMConfig, provider: str, base_url: str) -> bool:
    """提供方和带路径的接口地址都一致时，才认为工作负载使用同一模型连接。"""
    return (provider, base_url.rstrip("/")) == (primary.provider, primary.base_url.rstrip("/"))


def auxiliary_api_key(
    setting: str, provider: str, base_url: str, *, primary: AgentLLMConfig | None,
) -> str:
    """辅助模型可显式配置凭证，仅在同一连接上允许继承主模型或备用路由凭证。"""
    explicit = os.getenv(setting)
    if explicit:
        return explicit
    primary_key = getattr(primary, "api_key", None)
    if isinstance(primary, AgentLLMConfig) and primary_key and same_model_route(primary, provider, base_url):
        return primary_key
    fallback_base = os.getenv("MAHJONG_LLM_FALLBACK_BASE_URL", "").strip().rstrip("/")
    fallback_key = os.getenv("MAHJONG_LLM_FALLBACK_API_KEY", "").strip()
    if fallback_base and fallback_key and base_url.rstrip("/") == fallback_base:
        return fallback_key
    raise ValueError(f"{setting} is required for an auxiliary model with an independent connection")


def auxiliary_response_format(
    setting: str, provider: str, base_url: str, *, primary: AgentLLMConfig | None = None,
) -> str:
    """相同供应商和地址复用主模型的请求格式，独立连接默认使用 JSON 模式。"""
    explicit = os.getenv(setting)
    if explicit is not None:
        return explicit
    primary = primary or AgentLLMConfig.from_env()
    if primary is not None and same_model_route(primary, provider, base_url):
        return primary.response_format
    return "json_object"


def auxiliary_api_protocol(
    setting: str, provider: str, base_url: str, *, primary: AgentLLMConfig | None,
) -> str:
    """同一路由上的模型共享请求协议，独立模型可显式选择 Responses。"""
    explicit = os.getenv(setting)
    if explicit is not None:
        return explicit
    primary = primary or AgentLLMConfig.from_env()
    if primary is not None and same_model_route(primary, provider, base_url):
        return primary.api_protocol
    return "chat_completions"


def fallback_client_from_env(primary: AgentLLMConfig | None = None) -> "OpenAICompatibleAgentClient | None":
    """根据环境构建可选的独立回退提供方。"""

    model = os.getenv("MAHJONG_LLM_FALLBACK_MODEL")
    api_key = os.getenv("MAHJONG_LLM_FALLBACK_API_KEY")
    if not model or not api_key:
        return None
    provider = (os.getenv("MAHJONG_LLM_FALLBACK_PROVIDER") or "openai_compatible").strip().lower()
    base_url = (os.getenv("MAHJONG_LLM_FALLBACK_BASE_URL") or default_base_url(provider)).rstrip("/")
    config = AgentLLMConfig(
        api_key=api_key,
        model=model,
        provider=provider,
        base_url=base_url,
        temperature=env_float("MAHJONG_LLM_FALLBACK_TEMPERATURE", env_float("MAHJONG_LLM_TEMPERATURE", 0.2)),
        max_tokens=env_int(
            "MAHJONG_LLM_FALLBACK_MAX_COMPLETION_TOKENS",
            env_int("MAHJONG_LLM_MAX_COMPLETION_TOKENS", 3200),
        ),
        response_format=auxiliary_response_format(
            "MAHJONG_LLM_FALLBACK_RESPONSE_FORMAT", provider, base_url, primary=primary,
        ),
        retry_attempts=max(1, env_int("MAHJONG_LLM_FALLBACK_RETRY_ATTEMPTS", 2)),
        retry_base_delay_seconds=max(0.0, env_float("MAHJONG_LLM_FALLBACK_RETRY_BASE_DELAY_SECONDS", 0.5)),
        retry_max_delay_seconds=max(0.0, env_float("MAHJONG_LLM_FALLBACK_RETRY_MAX_DELAY_SECONDS", 2.0)),
        max_estimated_tokens_per_day=max(
            0,
            env_int("MAHJONG_LLM_FALLBACK_MAX_ESTIMATED_TOKENS_PER_DAY", 0),
        ),
        max_concurrency=max(1, env_int("MAHJONG_LLM_FALLBACK_MAX_CONCURRENCY", 2)),
        attempt_timeout_seconds=optional_positive_env_float("MAHJONG_LLM_FALLBACK_ATTEMPT_TIMEOUT_SECONDS"),
        first_token_timeout_seconds=optional_positive_env_float("MAHJONG_LLM_FALLBACK_FIRST_TOKEN_TIMEOUT_SECONDS"),
        stream=strict_env_bool("MAHJONG_LLM_FALLBACK_STREAM", True),
        stream_include_usage=optional_env_bool("MAHJONG_LLM_FALLBACK_STREAM_INCLUDE_USAGE"),
        api_protocol=auxiliary_api_protocol("MAHJONG_LLM_FALLBACK_API_PROTOCOL", provider, base_url, primary=primary),
    )
    return OpenAICompatibleAgentClient(config=config)


def optional_env_bool(name: str) -> bool | None:
    """读取可选布尔环境变量；未设置返回 None，显式非法值报错以避免静默退回。"""
    raw = os.getenv(name)
    if raw is None:
        return None
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean")


def strict_env_bool(name: str, default: bool) -> bool:
    """读取带默认值的严格布尔环境变量；显式空串或未知枚举直接报错。"""
    parsed = optional_env_bool(name)
    return default if parsed is None else parsed


def env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def optional_positive_env_float(name: str) -> float | None:
    """未设置时交给调用端分配重试预算；显式空值、非数值或无限/非正值必须报错。"""
    raw = os.getenv(name)
    if raw is None:
        return None
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a finite positive number") from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return value


def escalate_thinking_on_retry_enabled() -> bool:
    """判断是否允许在出错重试、合同纠偏或审查打回时自动按需升级开启思考模式。"""
    raw = (os.getenv("MAHJONG_LLM_ESCALATE_THINKING_ON_RETRY") or "true").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def should_escalate_thinking_for_client(client: Any) -> bool:
    """仅当客户端为关闭思考的真实 HTTP 客户端且允许重试升级时返回 True。"""
    if not escalate_thinking_on_retry_enabled():
        return False
    return (
        isinstance(client, OpenAICompatibleAgentClient)
        and client.config.thinking_mode == "disabled"
    )
