"""基于 SSE 流式正文前缀的无副作用投机预热（独立话术预审与慢速外部只读工具预取）。

设计边界：
1. 所有数据库读取、隐私词提取与审查消息投影均在当前主执行线程完成，后台线程仅执行纯网络 I/O；
2. 投机阶段绝不修改 Store、绝不提前写入 Trace、绝不提前扣减正式预算计数器；
3. 主流程收到完整 SSE 终止帧并通过完整 ``AgentAction`` 合同校验后，仅在正式请求参数与预取快照
   100% 精确相等时复用在途/已完成结果；一旦流截断或尾部字段改变导致不一致，预取结果自动丢弃。
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from copy import deepcopy
from dataclasses import dataclass, field
import json
import os
import threading
from typing import Any, Callable

from .budget import TokenBudget
from .domains import external_info
from .domains.external_info import (
    ResolvedLocation,
    WeatherProvider,
    WebSearchProvider,
    check_external_query_privacy,
    external_search_enabled,
    resolve_weather_location,
)
from .models import AgentAction
from .stores import AgentStore
from .token_estimation import estimate_tokens


_WHITESPACE = " \t\r\n"
_MAX_SPECULATIVE_EXTERNAL_PREFETCHES = 2


def speculative_prefetch_enabled() -> bool:
    """判断运行时是否启用 SSE 流式投机预热（默认开启，可通过环境变量关闭对比）。"""
    raw = (os.getenv("MAHJONG_LLM_SPECULATIVE_PREFETCH") or "true").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def _skip_ws(text: str, index: int) -> int:
    """跳过 JSON 空白字符并返回下一个有效字符下标。"""
    length = len(text)
    while index < length and text[index] in _WHITESPACE:
        index += 1
    return index


class IncrementalActionScanner:
    """基于标准库 ``JSONDecoder.raw_decode`` 增量提取流式 ``AgentAction`` 已闭合字段与工具子块。

    不使用正则表达式猜测括号或转义字符：只有 ``raw_decode`` 完整解析成功的顶层属性值或
    ``tool_calls`` 数组内完整闭合的单个工具字典才会被产出。若底层发生传输重试导致前缀回退，
    扫描器会自动重置游标，避免跨尝试混用半截前缀。
    """

    def __init__(self) -> None:
        """初始化单次模型调用的增量扫描游标与已闭合对象缓存。"""
        self._decoder = json.JSONDecoder()
        self._reset()

    def _reset(self) -> None:
        """清空前一次尝试的缓存状态，供首次扫描或 HTTP 重试后从头解析。"""
        self._last_text = ""
        self._resume_pos: int | None = None
        self._expect_comma = False
        self._closed_fields: dict[str, Any] = {}
        self._closed_tool_calls: list[dict[str, Any]] = []

    def scan(self, partial_text: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """扫描最新累积正文前缀，返回 ``(已闭合顶层字段字典, 已闭合单个 tool_call 列表)``。"""
        if not partial_text:
            if self._last_text:
                self._reset()
            return {}, []
        if self._last_text and not partial_text.startswith(self._last_text):
            self._reset()
        self._last_text = partial_text

        length = len(partial_text)
        if self._resume_pos is None:
            start = _skip_ws(partial_text, 0)
            if start >= length or partial_text[start] != "{":
                return {}, []
            self._resume_pos = start + 1
            self._expect_comma = False

        pos = self._resume_pos
        expect_comma = self._expect_comma

        while pos < length:
            cursor = _skip_ws(partial_text, pos)
            if cursor >= length or partial_text[cursor] == "}":
                break
            if expect_comma:
                if partial_text[cursor] != ",":
                    break
                cursor = _skip_ws(partial_text, cursor + 1)
                if cursor >= length:
                    break
            if partial_text[cursor] != '"':
                break
            try:
                key, after_key = self._decoder.raw_decode(partial_text, cursor)
            except json.JSONDecodeError:
                break
            if not isinstance(key, str):
                break
            colon_pos = _skip_ws(partial_text, after_key)
            if colon_pos >= length or partial_text[colon_pos] != ":":
                break
            val_pos = _skip_ws(partial_text, colon_pos + 1)
            if val_pos >= length:
                break

            try:
                value, after_val = self._decoder.raw_decode(partial_text, val_pos)
            except json.JSONDecodeError:
                # 整个顶层字段尚未闭合；若当前正在流式输出 tool_calls 数组，则尝试提取其中已闭合的单个工具项。
                if key == "tool_calls" and partial_text[val_pos] == "[":
                    self._scan_partial_tool_array(partial_text, val_pos + 1)
                break

            self._closed_fields[key] = value
            if key == "tool_calls" and isinstance(value, list):
                self._closed_tool_calls = [item for item in value if isinstance(item, dict)]
            pos = after_val
            expect_comma = True
            self._resume_pos = pos
            self._expect_comma = True

        return dict(self._closed_fields), list(self._closed_tool_calls)

    def _scan_partial_tool_array(self, text: str, array_body_start: int) -> None:
        """在未闭合的 ``tool_calls`` 数组内提取截至当前已完整闭合的工具调用对象。"""
        length = len(text)
        cursor = array_body_start
        need_comma = False
        items: list[dict[str, Any]] = []
        while cursor < length:
            cursor = _skip_ws(text, cursor)
            if cursor >= length or text[cursor] == "]":
                break
            if need_comma:
                if text[cursor] != ",":
                    break
                cursor = _skip_ws(text, cursor + 1)
                if cursor >= length:
                    break
            try:
                element, after_elem = self._decoder.raw_decode(text, cursor)
            except json.JSONDecodeError:
                break
            if isinstance(element, dict):
                items.append(element)
            cursor = after_elem
            need_comma = True
        if len(items) > len(self._closed_tool_calls):
            self._closed_tool_calls = items


def _private_tokens_snapshot(store: AgentStore | None, sender_id: str) -> tuple[str, ...]:
    """在主线程只读提取客户私有备注与内部笔记快照，供外部预取做确定性防泄漏拦截。"""
    if store is None or not sender_id:
        return ()
    customer = getattr(store, "customers", {}).get(sender_id)
    if customer is None:
        return ()
    tokens: list[str] = []
    for raw in (customer.private_remark, customer.notes):
        value = str(raw or "").strip()
        if len(value) >= 3:
            tokens.append(value)
    return tuple(tokens)


def _budget_can_afford(budget: TokenBudget | None, messages: list[dict[str, str]]) -> bool:
    """只读判断审查预算是否充足，绝不递增 ``calls_this_turn``。"""
    if budget is None:
        return True
    if budget.calls_this_turn + 1 > budget.max_calls_per_turn:
        return False
    estimated = sum(estimate_tokens(item.get("content", "")) for item in messages)
    return estimated <= budget.max_tokens_per_call


def external_weather_prefetch_key(location: ResolvedLocation, *, days: int) -> tuple[Any, ...]:
    """生成天气查询的规范化精确匹配键。"""
    return ("lookup_local_weather", location.city, location.latitude, location.longitude, location.source, int(days))


def external_web_search_prefetch_key(query: str, *, topic: str, limit: int) -> tuple[Any, ...]:
    """生成公开网页检索的规范化精确匹配键。"""
    return ("search_public_web", query, topic, int(limit))


@dataclass(slots=True)
class _SpeculativeReviewTask:
    """保存单次投机发起的独立话术审查请求指纹与后台 Future。"""

    client: Any
    messages: list[dict[str, str]]
    future: Future[str]


@dataclass(slots=True)
class StepSpeculativeSession:
    """管理单个主模型步骤内的只读投机任务池，步骤退出时统一清理回收。

    所有涉及 ``AgentStore`` 的读取均在提交后台任务前由调用线程同步完成，
    后台 ``ThreadPoolExecutor`` 仅运行无状态的外部 HTTP 请求，彻底杜绝数据库锁竞争与脏写。
    """

    trace_id: str
    sender_id: str = ""
    private_tokens: tuple[str, ...] = ()
    weather_provider_factory: Callable[[], WeatherProvider] | None = None
    web_search_provider_factory: Callable[[], WebSearchProvider] | None = None
    review_preparer: Callable[[AgentAction], tuple[Any, list[dict[str, str]], float, TokenBudget | None] | None] | None = None
    is_stale_fn: Callable[[], bool] | None = None
    stats: dict[str, int] = field(default_factory=lambda: {
        "review_prefetched": 0,
        "review_hits": 0,
        "review_misses": 0,
        "external_prefetched": 0,
        "external_hits": 0,
    })
    _scanner: IncrementalActionScanner = field(default_factory=IncrementalActionScanner, init=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _executor: ThreadPoolExecutor | None = field(default=None, init=False, repr=False)
    _closed: bool = field(default=False, init=False, repr=False)
    _review_task: _SpeculativeReviewTask | None = field(default=None, init=False, repr=False)
    _attempted_review_signature: str | None = field(default=None, init=False, repr=False)
    _external_futures: dict[tuple[Any, ...], Future[Any]] = field(default_factory=dict, init=False, repr=False)

    def _ensure_executor(self) -> ThreadPoolExecutor | None:
        """按需惰性创建后台预热线程池；仅在实际命中可预热任务时才分配线程资源。"""
        if self._closed:
            return None
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="agent-speculative")
        return self._executor

    def on_stream_content_progress(self, partial_content: str) -> None:
        """接收 SSE 流式累积正文前缀，检测并触发无副作用的独立话术预审或外部工具预取。"""
        if self._closed or (self.is_stale_fn is not None and self.is_stale_fn()):
            return
        fields, tool_calls = self._scanner.scan(partial_content)
        if tool_calls:
            self._maybe_prefetch_external_tools(tool_calls)
        self._maybe_prefetch_reply_review(fields, tool_calls)

    def _maybe_prefetch_external_tools(self, tool_calls: list[dict[str, Any]]) -> None:
        """对流中已闭合且无前置依赖的外部只读查询工具发起隐私校验与后台网络预取。"""
        for raw_call in tool_calls:
            with self._lock:
                if self._closed or len(self._external_futures) >= _MAX_SPECULATIVE_EXTERNAL_PREFETCHES:
                    return
            name = raw_call.get("name")
            arguments = raw_call.get("arguments")
            depends_on = raw_call.get("depends_on")
            if not isinstance(name, str) or not isinstance(arguments, dict):
                continue
            if isinstance(depends_on, list) and len(depends_on) > 0:
                continue
            if name == "lookup_local_weather":
                self._submit_weather_prefetch(arguments)
            elif name == "search_public_web":
                self._submit_web_search_prefetch(arguments)

    def _submit_weather_prefetch(self, arguments: dict[str, Any]) -> None:
        """通过隐私检查与城市解析后，在后台预取天气 API 响应。"""
        raw_city = arguments.get("city")
        if raw_city is not None and not isinstance(raw_city, str):
            return
        raw_days = arguments.get("days", 3)
        if isinstance(raw_days, bool) or not isinstance(raw_days, int) or not 1 <= raw_days <= 5:
            return
        requested_city = str(raw_city or "").strip()
        if requested_city and check_external_query_privacy(requested_city, private_strings=self.private_tokens):
            return
        location = resolve_weather_location(requested_city or None)
        if location is None or not external_search_enabled():
            return
        key = external_weather_prefetch_key(location, days=raw_days)
        with self._lock:
            if self._closed or key in self._external_futures or len(self._external_futures) >= _MAX_SPECULATIVE_EXTERNAL_PREFETCHES:
                return
            executor = self._ensure_executor()
            if executor is None:
                return
            provider = (self.weather_provider_factory or external_info.default_weather_provider)()
            ctx = copy_context()
            self._external_futures[key] = executor.submit(ctx.run, provider.fetch_weather, location, days=raw_days)
            self.stats["external_prefetched"] += 1

    def _submit_web_search_prefetch(self, arguments: dict[str, Any]) -> None:
        """通过私域防泄漏检查后，在后台预取公开网页检索结果。"""
        raw_query = arguments.get("query")
        if not isinstance(raw_query, str) or not raw_query.strip():
            return
        query = raw_query.strip()
        raw_topic = arguments.get("topic", "general_knowledge")
        if not isinstance(raw_topic, str) or raw_topic not in {"mahjong_gameplay", "general_knowledge"}:
            return
        raw_limit = arguments.get("limit", 3)
        if isinstance(raw_limit, bool) or not isinstance(raw_limit, int) or not 1 <= raw_limit <= 4:
            return
        if check_external_query_privacy(query, private_strings=self.private_tokens):
            return
        if not external_search_enabled():
            return
        key = external_web_search_prefetch_key(query, topic=raw_topic, limit=raw_limit)
        with self._lock:
            if self._closed or key in self._external_futures or len(self._external_futures) >= _MAX_SPECULATIVE_EXTERNAL_PREFETCHES:
                return
            executor = self._ensure_executor()
            if executor is None:
                return
            provider = (self.web_search_provider_factory or external_info.default_web_search_provider)()
            ctx = copy_context()
            self._external_futures[key] = executor.submit(ctx.run, provider.search, query, topic=raw_topic, limit=raw_limit)
            self.stats["external_prefetched"] += 1

    def _maybe_prefetch_reply_review(self, fields: dict[str, Any], tool_calls: list[dict[str, Any]]) -> None:
        """在 ``reply_to_user`` 及前置状态字段闭合时，提前并发启动只读的独立话术安全审查。"""
        if self.review_preparer is None or tool_calls:
            return
        with self._lock:
            if self._closed or self._review_task is not None:
                return
        status = fields.get("objective_status")
        goal = fields.get("goal")
        state = fields.get("objective_state")
        reply = fields.get("reply_to_user")
        if (
            status not in {"waiting_user", "completed"}
            or not isinstance(goal, str)
            or not goal.strip()
            or not isinstance(state, dict)
            or not isinstance(reply, str)
            or not reply.strip()
        ):
            return
        if fields.get("response_mode") == "silent" or fields.get("needs_human") is True:
            return
        if "tool_calls" in fields and fields["tool_calls"] != []:
            return

        signature = json.dumps(
            {"goal": goal, "status": status, "state": state, "reply": reply},
            ensure_ascii=False,
            sort_keys=True,
        )
        if self._attempted_review_signature == signature:
            return
        self._attempted_review_signature = signature

        preview_action = AgentAction(
            goal=goal,
            objective_status=status,
            reasoning_summary=str(fields.get("reasoning_summary") or "speculative_preview"),
            reply_to_user=reply,
            tool_calls=[],
            needs_human=False,
            objective_state=deepcopy(state),
            response_mode="reply",
        )
        prepared = self.review_preparer(preview_action)
        if prepared is None:
            return
        client, messages, timeout_seconds, review_budget = prepared
        if not _budget_can_afford(review_budget, messages):
            return
        frozen_messages = deepcopy(messages)
        with self._lock:
            if self._closed or self._review_task is not None:
                return
            executor = self._ensure_executor()
            if executor is None:
                return
            ctx = copy_context()
            future = executor.submit(
                ctx.run,
                client.complete,
                deepcopy(frozen_messages),
                trace_id=self.trace_id,
                timeout_seconds=timeout_seconds,
            )
            self._review_task = _SpeculativeReviewTask(client=client, messages=frozen_messages, future=future)
            self.stats["review_prefetched"] += 1

    def consume_prefetched_reply_review(self, *, client: Any, messages: list[dict[str, str]]) -> str | None:
        """若正式审查客户端与完整消息载荷跟投机请求 100% 精确一致，则直接收割后台在途结果。"""
        with self._lock:
            task = self._review_task
            self._review_task = None
        if task is None:
            return None
        if task.client is not client or task.messages != messages:
            self.stats["review_misses"] += 1
            task.future.cancel()
            return None
        self.stats["review_hits"] += 1
        return task.future.result()

    def consume_prefetched_external_result(self, key: tuple[Any, ...]) -> tuple[bool, Any]:
        """按规范化参数键取出已预取的外部只读结果；返回 ``(是否命中, 结果值)``，异常原样重抛。"""
        with self._lock:
            future = self._external_futures.pop(key, None)
        if future is None:
            return False, None
        self.stats["external_hits"] += 1
        return True, future.result()

    def close(self) -> None:
        """结束当前步骤的投机作用域，取消尚未开始的后台任务并释放线程池引用。"""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            executor = self._executor
            self._executor = None
            review_task = self._review_task
            self._review_task = None
            externals = list(self._external_futures.values())
            self._external_futures.clear()
        if review_task is not None:
            review_task.future.cancel()
        for future in externals:
            future.cancel()
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)


_ACTIVE_SPECULATIVE_SESSION: ContextVar[StepSpeculativeSession | None] = ContextVar(
    "active_step_speculative_session",
    default=None,
)


def current_speculative_session() -> StepSpeculativeSession | None:
    """读取当前模型步绑定的投机预热会话；未启用或不在步骤作用域内时返回 ``None``。"""
    return _ACTIVE_SPECULATIVE_SESSION.get()


@contextmanager
def activate_step_speculative_session(
    *,
    store: AgentStore | None,
    trace_id: str,
    sender_id: str,
    review_preparer: Callable[[AgentAction], tuple[Any, list[dict[str, str]], float, TokenBudget | None] | None] | None = None,
    is_stale_fn: Callable[[], bool] | None = None,
) -> Any:
    """在单个模型步骤内激活流式投机预热上下文，退出时自动清理所有未消费任务。"""
    if not speculative_prefetch_enabled():
        yield None
        return
    session = StepSpeculativeSession(
        trace_id=trace_id,
        sender_id=sender_id,
        private_tokens=_private_tokens_snapshot(store, sender_id),
        review_preparer=review_preparer,
        is_stale_fn=is_stale_fn,
    )
    token = _ACTIVE_SPECULATIVE_SESSION.set(session)
    try:
        yield session
    finally:
        _ACTIVE_SPECULATIVE_SESSION.reset(token)
        session.close()


__all__ = [
    "IncrementalActionScanner",
    "StepSpeculativeSession",
    "activate_step_speculative_session",
    "current_speculative_session",
    "external_weather_prefetch_key",
    "external_web_search_prefetch_key",
    "speculative_prefetch_enabled",
]
