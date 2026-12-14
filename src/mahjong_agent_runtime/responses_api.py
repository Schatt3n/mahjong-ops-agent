"""解析 Responses 非流式与 SSE 流式完成结果，将最终正文和可审计的元数据分开。"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from http.client import IncompleteRead
import hashlib
import json
from typing import Any


_RESPONSE_STATUSES = ("completed", "failed", "in_progress", "cancelled", "queued", "incomplete")
_INCOMPLETE_REASONS = ("max_output_tokens", "content_filter")


@dataclass(frozen=True, slots=True)
class ResponsesOutput:
    """单次 Responses 解析结果及脱敏诊断，空正文和无正文分别表示。"""

    text: str | None
    error: str | None
    diagnostics: dict[str, Any]


def _text_sha256(text: str) -> str:
    """以与主 Agent 来源证明相同的编码计算正文哈希，不替换异常 Unicode。"""
    return hashlib.sha256(text.encode("utf-8", errors="surrogatepass")).hexdigest()


def _responses_usage(value: Any) -> dict[str, Any]:
    """把供应商允许列表内的计数映射到 Runtime 通用用量字段。"""
    if not isinstance(value, dict):
        return {}
    usage = {}
    for original, normalized in (("input_tokens", "prompt_tokens"), ("output_tokens", "completion_tokens"),
                                 ("total_tokens", "total_tokens")):
        count = value.get(original)
        if type(count) is int and 0 <= count <= 10**12:
            usage[normalized] = count
    for original, normalized, field in (("input_tokens_details", "prompt_tokens_details", "cached_tokens"),
                                        ("output_tokens_details", "completion_tokens_details", "reasoning_tokens")):
        details = value.get(original)
        count = details.get(field) if isinstance(details, dict) else None
        if type(count) is int and 0 <= count <= 10**12:
            usage[normalized] = {field: count}
    return usage


def _final_text_blocks(output: list[Any]) -> tuple[list[str], int, str | None]:
    """提取已结束的助手文本块，避免把推理、工具或中间说明送入动作解析器。"""
    text_blocks: list[str] = []
    refusal_count = 0
    malformed = "LLM Responses output has an invalid message or content block"
    for item in output:
        if not isinstance(item, dict) or not isinstance(item.get("type"), str):
            return [], refusal_count, malformed
        if item["type"] != "message" or item.get("phase") == "commentary":
            continue
        if item.get("role") != "assistant" or item.get("phase") not in (None, "final_answer"):
            return [], refusal_count, malformed
        if item.get("status") != "completed":
            return [], refusal_count, "LLM Responses output message is not completed"
        content = item.get("content")
        if not isinstance(content, list):
            return [], refusal_count, malformed
        for block in content:
            if isinstance(block, dict) and block.get("type") == "refusal":
                refusal_count += 1
            elif isinstance(block, dict) and block.get("type") == "output_text" and isinstance(block.get("text"), str):
                text_blocks.append(block["text"])
            else:
                return [], refusal_count, malformed
    if refusal_count:
        return [], refusal_count, "LLM Responses output was refused"
    if not text_blocks:
        return [], refusal_count, "LLM Responses output has no text content"
    return text_blocks, refusal_count, None


def parse_responses_output(raw: Any) -> ResponsesOutput:
    """解析非流式 Responses；状态或正文不合格时保留诊断并阻止业务动作。"""
    payload = raw if isinstance(raw, dict) else {}
    status = payload.get("status")
    details = payload.get("incomplete_details")
    reason = details.get("reason") if isinstance(details, dict) else None
    output = payload.get("output")
    if payload.get("object") not in (None, "response") or not isinstance(output, list):
        blocks, refusals, error = [], 0, "LLM Responses payload has no valid output array"
    elif status != "completed" or details is not None or payload.get("error") is not None:
        blocks, refusals, error = [], 0, "LLM Responses response is not completed"
    else:
        blocks, refusals, error = _final_text_blocks(output)
    text = "".join(blocks) if error is None else None
    return ResponsesOutput(text, error, {
        "api": "responses",
        "response_status": status if status in _RESPONSE_STATUSES else None,
        "incomplete_reason": reason if reason in _INCOMPLETE_REASONS else None,
        "output_count": len(output) if isinstance(output, list) else None,
        "refusal_count": refusals,
        "choice_count": None,
        "finish_reason": None,
        "reasoning_fields": {},
        "usage": _responses_usage(payload.get("usage")),
        "content": {
            "present": text is not None,
            "kind": "output_text_blocks",
            "text_block_count": len(blocks),
            "length": len(text) if text is not None else None,
            "empty": text == "" if text is not None else None,
            "whitespace_only": bool(text) and not text.strip() if text is not None else None,
            "sha256": _text_sha256(text) if text is not None else None,
        },
    })


def responses_content_matches(attempt: dict[str, Any], text: str) -> bool:
    """校验原始文本块的提取证据，防止无正文或其他协议借用完整响应身份。"""
    if (attempt.get("api") != "responses" or attempt.get("response_status") != "completed"
            or attempt.get("incomplete_reason") is not None or attempt.get("choice_count") is not None
            or type(attempt.get("output_count")) is not int or attempt["output_count"] < 1
            or type(attempt.get("refusal_count")) is not int or attempt["refusal_count"] != 0):
        return False
    content = attempt.get("content")
    if (not isinstance(content, dict) or type(content.get("text_block_count")) is not int
            or content["text_block_count"] < 1):
        return False
    expected = {
        "present": True,
        "kind": "output_text_blocks",
        "length": len(text),
        "empty": text == "",
        "whitespace_only": bool(text) and not text.strip(),
        "sha256": _text_sha256(text),
    }
    return all(type(content.get(key)) is type(value) and content[key] == value for key, value in expected.items())


class ResponsesStreamError(RuntimeError):
    """封装 Responses SSE 流中途返回的上游错误事件，避免把半截流伪装成合法响应。"""

    def __init__(self, message: str, *, status_code: int | None = None, retryable: bool = True) -> None:
        """保留重试分类所需的结构化状态码，错误文本由调用端按允许列表脱敏。"""
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable


_TERMINAL_RESPONSE_EVENTS = frozenset({
    "response.completed",
    "response.done",
    "response.incomplete",
    "response.failed",
})
_REASONING_DELTA_EVENTS = frozenset({
    "response.reasoning_summary_text.delta",
    "response.reasoning_text.delta",
    "response.reasoning.delta",
})
_NON_RETRYABLE_ERROR_CODES = frozenset({400, 401, 403, 404, 422})


def _response_has_non_empty_output(payload: dict[str, Any]) -> bool:
    """检查终端 Responses 对象是否已经携带非空输出或推理摘要，用于首字状态兜底。"""
    output = payload.get("output")
    if not isinstance(output, list):
        return False
    for item in output:
        if not isinstance(item, dict):
            continue
        for block in item.get("content") or ():
            if isinstance(block, dict):
                text = block.get("text") if block.get("type") == "output_text" else block.get("refusal")
                if isinstance(text, str) and text:
                    return True
        for summary in item.get("summary") or ():
            if isinstance(summary, dict) and isinstance(summary.get("text"), str) and summary["text"]:
                return True
    return False


@dataclass(slots=True)
class ResponsesStreamAssembler:
    """按 Responses API SSE 事件协议拼装完整响应对象，并跟踪首字与阶段进度。

    只有收到明确终端事件（如 ``response.completed`` 或 ``response.incomplete``）才视为
    传输层流完整；连接提前断开会抛出 ``IncompleteRead``，防止半截文本进入动作解析。
    """

    event_count: int = 0
    first_token_received: bool = False
    partial_content_length: int = 0
    partial_reasoning_length: int = 0
    stream_stage: str = "waiting_first_token"
    response_id: str | None = None
    returned_model: str | None = None
    _base_response: dict[str, Any] = field(default_factory=dict)
    _items_by_index: dict[int, dict[str, Any]] = field(default_factory=dict)
    _terminal_response: dict[str, Any] | None = None

    def _ensure_message_item(self, output_index: int) -> dict[str, Any]:
        """在兼容网关省略 ``output_item.added`` 时补齐默认助手消息容器。"""
        item = self._items_by_index.get(output_index)
        if item is None:
            item = {
                "type": "message",
                "role": "assistant",
                "status": "in_progress",
                "content": [],
            }
            self._items_by_index[output_index] = item
        elif not isinstance(item.get("content"), list):
            item["content"] = []
        return item

    def _ensure_content_part(self, output_index: int, content_index: int, part_type: str) -> dict[str, Any]:
        """按输出项与内容块下标定位增量目标块，必要时按序补齐占位槽位。"""
        item = self._ensure_message_item(output_index)
        content: list[Any] = item["content"]
        while len(content) <= content_index:
            default_field = "refusal" if part_type == "refusal" else "text"
            content.append({"type": part_type, default_field: ""})
        part = content[content_index]
        if not isinstance(part, dict):
            default_field = "refusal" if part_type == "refusal" else "text"
            part = {"type": part_type, default_field: ""}
            content[content_index] = part
        return part

    def _update_response_meta(self, response_obj: Any) -> None:
        """同步生命周期事件携带的响应标识与模型名称，便于中途超时保留诊断线索。"""
        if not isinstance(response_obj, dict):
            return
        for key in ("id", "object", "model", "status", "usage", "incomplete_details", "error"):
            if key in response_obj:
                self._base_response[key] = deepcopy(response_obj[key])
        if isinstance(response_obj.get("id"), str) and response_obj["id"]:
            self.response_id = response_obj["id"]
        if isinstance(response_obj.get("model"), str) and response_obj["model"]:
            self.returned_model = response_obj["model"]

    def feed_event(self, event_type: str | None, data: str) -> None:
        """消费单帧 SSE 事件；``[DONE]`` 仅作尾部结束记号，不能替代终端响应事件。"""
        stripped = data.strip()
        if not stripped or stripped == "[DONE]":
            return
        payload = json.loads(data)
        if not isinstance(payload, dict):
            raise ValueError("Responses SSE data frame must be a JSON object")
        self.event_count += 1
        kind = event_type or (payload.get("type") if isinstance(payload.get("type"), str) else "")

        if kind == "error" or ("error" in payload and payload["error"] is not None and "response" not in payload):
            err = payload.get("error")
            code = err.get("code") if isinstance(err, dict) else None
            status_code = code if type(code) is int else None
            msg = err.get("message") if isinstance(err, dict) and isinstance(err.get("message"), str) else "Responses SSE stream error"
            retryable = status_code not in _NON_RETRYABLE_ERROR_CODES
            raise ResponsesStreamError(msg, status_code=status_code, retryable=retryable)

        if isinstance(payload.get("response"), dict):
            self._update_response_meta(payload["response"])

        out_idx = payload.get("output_index") if type(payload.get("output_index")) is int else 0
        part_idx = payload.get("content_index") if type(payload.get("content_index")) is int else 0

        if kind == "response.output_item.added" and isinstance(payload.get("item"), dict):
            self._items_by_index[out_idx] = deepcopy(payload["item"])
        elif kind == "response.output_item.done" and isinstance(payload.get("item"), dict):
            self._items_by_index[out_idx] = deepcopy(payload["item"])
        elif kind == "response.content_part.added" and isinstance(payload.get("part"), dict):
            item = self._ensure_message_item(out_idx)
            content = item["content"]
            while len(content) <= part_idx:
                content.append({"type": "output_text", "text": ""})
            content[part_idx] = deepcopy(payload["part"])
        elif kind == "response.content_part.done" and isinstance(payload.get("part"), dict):
            item = self._ensure_message_item(out_idx)
            content = item["content"]
            while len(content) <= part_idx:
                content.append({"type": "output_text", "text": ""})
            content[part_idx] = deepcopy(payload["part"])
        elif kind == "response.output_text.delta":
            delta = payload.get("delta")
            if isinstance(delta, str):
                part = self._ensure_content_part(out_idx, part_idx, "output_text")
                part["text"] = f"{part.get('text', '')}{delta}"
                if delta:
                    self.partial_content_length += len(delta)
                    self.first_token_received = True
                    self.stream_stage = "streaming_content"
        elif kind == "response.output_text.done":
            text = payload.get("text")
            if isinstance(text, str):
                part = self._ensure_content_part(out_idx, part_idx, "output_text")
                if not part.get("text") and text:
                    self.partial_content_length += len(text)
                part["text"] = text
                if text:
                    self.first_token_received = True
                    self.stream_stage = "streaming_content"
        elif kind == "response.refusal.delta":
            delta = payload.get("delta")
            if isinstance(delta, str):
                part = self._ensure_content_part(out_idx, part_idx, "refusal")
                part["refusal"] = f"{part.get('refusal', '')}{delta}"
                if delta:
                    self.first_token_received = True
                    self.stream_stage = "streaming_content"
        elif kind == "response.refusal.done":
            refusal = payload.get("refusal")
            if isinstance(refusal, str):
                part = self._ensure_content_part(out_idx, part_idx, "refusal")
                part["refusal"] = refusal
                if refusal:
                    self.first_token_received = True
                    self.stream_stage = "streaming_content"
        elif kind in _REASONING_DELTA_EVENTS:
            delta = payload.get("delta")
            if isinstance(delta, str) and delta:
                self.partial_reasoning_length += len(delta)
                self.first_token_received = True
                if self.stream_stage == "waiting_first_token":
                    self.stream_stage = "streaming_reasoning"

        if kind in _TERMINAL_RESPONSE_EVENTS and isinstance(payload.get("response"), dict):
            merged = {**self._base_response, **deepcopy(payload["response"])}
            merged.setdefault("object", "response")
            output = merged.get("output")
            if (not isinstance(output, list) or not output) and self._items_by_index:
                synthesized_items: list[dict[str, Any]] = []
                for index in sorted(self._items_by_index):
                    item = deepcopy(self._items_by_index[index])
                    if (
                        merged.get("status") == "completed"
                        and item.get("type") == "message"
                        and item.get("status") in (None, "in_progress")
                    ):
                        item["status"] = "completed"
                    synthesized_items.append(item)
                merged["output"] = synthesized_items
            if _response_has_non_empty_output(merged):
                self.first_token_received = True
            self._terminal_response = merged

    def current_content_text(self) -> str:
        """拼接当前已流式收到的非 commentary 助手输出文本前缀，供只读投机预热扫描。"""
        parts: list[str] = []
        for index in sorted(self._items_by_index):
            item = self._items_by_index[index]
            if not isinstance(item, dict) or item.get("type") != "message" or item.get("phase") == "commentary":
                continue
            for block in item.get("content") or ():
                if isinstance(block, dict) and block.get("type") == "output_text" and isinstance(block.get("text"), str):
                    parts.append(block["text"])
        return "".join(parts)

    def finalize(self) -> dict[str, Any]:
        """校验终端事件是否完整送达，返回可供 ``parse_responses_output`` 消费的对象。"""
        if self._terminal_response is None:
            raise IncompleteRead(b"", 1)
        self.stream_stage = "completed"
        return self._terminal_response
