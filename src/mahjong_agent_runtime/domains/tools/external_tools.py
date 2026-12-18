"""实现受控只读外部信息查询工具：本地天气与公开网页检索。

所有外部调用统一收口在本模块与 ``ToolGateway``：
- 强制检查私域信息隐私拦截、单轮调用次数上限与离线开关；
- 返回结果均显式标注外部公开参考边界，绝不替代本地 Store 的房态、桌况、价格或本地规则。
"""

from __future__ import annotations

import threading
from typing import Any
from urllib.error import HTTPError, URLError

from ...models import ToolCall, ToolResult
from ...speculative_prefetch import (
    current_speculative_session,
    external_weather_prefetch_key,
    external_web_search_prefetch_key,
)
from ...stores import AgentStore
from ..external_info import (
    WeatherProvider,
    WebSearchProvider,
    check_external_query_privacy,
    default_weather_provider,
    default_web_search_provider,
    external_search_enabled,
    resolve_weather_location,
)

_MAX_EXTERNAL_CALLS_PER_TRACE = 2
_TRACE_CALL_COUNTS: dict[str, int] = {}
_TRACE_CALL_LOCK = threading.RLock()


def _consume_external_budget(trace_id: str) -> bool:
    """限制单轮（同一 trace_id）外部查询总次数，防止模型重复联网拖慢回复。"""
    key = str(trace_id or "").strip()
    if not key:
        return True
    with _TRACE_CALL_LOCK:
        count = _TRACE_CALL_COUNTS.get(key, 0)
        if count >= _MAX_EXTERNAL_CALLS_PER_TRACE:
            return False
        if len(_TRACE_CALL_COUNTS) > 256:
            _TRACE_CALL_COUNTS.clear()
        _TRACE_CALL_COUNTS[key] = count + 1
        return True


def _private_customer_tokens(store: AgentStore | None, sender_id: str) -> list[str]:
    """提取当前客户的私有备注等敏感字符串，用于在发往公网前做确定性防泄漏校验。"""
    if store is None or not sender_id:
        return []
    customer = getattr(store, "customers", {}).get(sender_id)
    if customer is None:
        return []
    tokens: list[str] = []
    for raw in (customer.private_remark, customer.notes):
        value = str(raw or "").strip()
        if len(value) >= 3:
            tokens.append(value)
    return tokens


def lookup_local_weather(
    store: AgentStore,
    call: ToolCall,
    trace_id: str,
    conversation_id: str,
    sender_id: str,
    sender_name: str,
    *,
    provider: WeatherProvider | None = None,
) -> ToolResult:
    """只读查询门店所在城市或顾客明确指定城市的实况及近期天气。"""
    _ = (conversation_id, sender_name)
    requested_city = str(call.arguments.get("city") or "").strip()
    days = int(call.arguments.get("days") or 3)
    if requested_city:
        privacy_violation = check_external_query_privacy(
            requested_city,
            private_strings=_private_customer_tokens(store, sender_id),
        )
        if privacy_violation:
            return ToolResult(
                name=call.name,
                called=False,
                allowed=False,
                result={"status": "blocked", "reason": privacy_violation},
                error=privacy_violation,
            )

    location = resolve_weather_location(requested_city or None)
    if location is None:
        return ToolResult(
            name=call.name,
            called=True,
            allowed=True,
            result={
                "status": "location_not_configured",
                "message": "门店尚未配置默认城市且顾客未说明城市，请先向顾客确认查询哪个城市。",
            },
        )

    if provider is None and not external_search_enabled():
        return ToolResult(
            name=call.name,
            called=True,
            allowed=True,
            result={
                "status": "external_lookup_disabled",
                "city": location.city,
                "message": "当前运行环境未开启外网天气查询。",
            },
        )

    if not _consume_external_budget(trace_id):
        return ToolResult(
            name=call.name,
            called=True,
            allowed=True,
            result={"status": "rate_limited", "message": "本轮外部查询次数已达上限。"},
        )

    active_provider = provider or default_weather_provider()
    spec_session = current_speculative_session() if provider is None else None
    try:
        hit = False
        weather: dict[str, Any] = {}
        if spec_session is not None:
            hit, weather = spec_session.consume_prefetched_external_result(
                external_weather_prefetch_key(location, days=days),
            )
        if not hit:
            weather = active_provider.fetch_weather(location, days=days)
    except LookupError as exc:
        return ToolResult(
            name=call.name,
            called=True,
            allowed=True,
            result={"status": "city_not_found", "city": location.city, "message": str(exc)},
        )
    except (HTTPError, URLError, OSError, TimeoutError, ValueError) as exc:
        return ToolResult(
            name=call.name,
            called=True,
            allowed=True,
            result={
                "status": "unavailable",
                "city": location.city,
                "reason": type(exc).__name__,
                "message": "天气服务暂时不可用，请自然说明暂未查到实时天气。",
            },
        )

    return ToolResult(
        name=call.name,
        called=True,
        allowed=True,
        result={
            "status": "ok",
            "source_boundary": "external_public_weather_reference",
            **weather,
        },
    )


def search_public_web(
    store: AgentStore,
    call: ToolCall,
    trace_id: str,
    conversation_id: str,
    sender_id: str,
    sender_name: str,
    *,
    provider: WebSearchProvider | None = None,
) -> ToolResult:
    """只读检索公开网络资料（未收录麻将玩法或通用公开知识），严格隔离私域信息。"""
    _ = (conversation_id, sender_name)
    query = str(call.arguments.get("query") or "").strip()
    topic = str(call.arguments.get("topic") or "general_knowledge").strip()
    limit = max(1, min(int(call.arguments.get("limit") or 3), 4))

    privacy_violation = check_external_query_privacy(
        query,
        private_strings=_private_customer_tokens(store, sender_id),
    )
    if privacy_violation:
        return ToolResult(
            name=call.name,
            called=False,
            allowed=False,
            result={"status": "blocked", "reason": privacy_violation},
            error=privacy_violation,
        )

    if provider is None and not external_search_enabled():
        return ToolResult(
            name=call.name,
            called=True,
            allowed=True,
            result={
                "status": "external_lookup_disabled",
                "topic": topic,
                "message": (
                    "当前运行环境未开启外网检索；若是已知通用常识或常见外地麻将玩法，"
                    "可直接基于已知常识简洁回应并说明属外地玩法，无需硬答没查到；仅在不确定的实时信息上如实说明。"
                ),
            },
        )

    if not _consume_external_budget(trace_id):
        return ToolResult(
            name=call.name,
            called=True,
            allowed=True,
            result={"status": "rate_limited", "topic": topic, "message": "本轮外部查询次数已达上限。"},
        )

    active_provider = provider or default_web_search_provider()
    spec_session = current_speculative_session() if provider is None else None
    try:
        hit = False
        items: list[dict[str, str]] = []
        if spec_session is not None:
            hit, items = spec_session.consume_prefetched_external_result(
                external_web_search_prefetch_key(query, topic=topic, limit=limit),
            )
        if not hit:
            items = active_provider.search(query, topic=topic, limit=limit)
    except (HTTPError, URLError, OSError, TimeoutError, ValueError) as exc:
        return ToolResult(
            name=call.name,
            called=True,
            allowed=True,
            result={
                "status": "unavailable",
                "topic": topic,
                "provider": getattr(active_provider, "provider_name", "unknown"),
                "reason": type(exc).__name__,
                "message": "外部检索暂时不可用，请基于已知常识谨慎回应或说明暂未查到。",
            },
        )

    return ToolResult(
        name=call.name,
        called=True,
        allowed=True,
        result={
            "status": "ok" if items else "no_results",
            "topic": topic,
            "provider": getattr(active_provider, "provider_name", "unknown"),
            "source_boundary": "external_public_reference_not_venue_rule",
            "results": items,
            **(
                {
                    "message": (
                        "外部检索未返回结果；若是已知通用常识或常见外地麻将玩法，"
                        "可直接基于已知常识简洁回答并标明属外地玩法，不要硬说没查到；仅在不确定的实时信息上如实说明。"
                    )
                }
                if not items
                else {}
            ),
        },
    )


__all__ = [
    "lookup_local_weather",
    "search_public_web",
]
