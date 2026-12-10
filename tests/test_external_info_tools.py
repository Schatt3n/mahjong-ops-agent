"""外部只读天气与公开检索工具单元测试（覆盖显式定位、隐私拦截、预算限流与上下文投影）。"""

from __future__ import annotations

from typing import Any

import pytest

from mahjong_agent_runtime.domains.context_builders.tool_results import tool_result_for_context
from mahjong_agent_runtime.domains import external_info
from mahjong_agent_runtime.domains.external_info import (
    BochaWebSearchProvider,
    DeepSeekWebSearchProvider,
    PublicReferenceSearchProvider,
    ResolvedLocation,
    SearXNGWebSearchProvider,
    SerperWebSearchProvider,
    TavilyWebSearchProvider,
    check_external_query_privacy,
    clean_external_text,
    default_web_search_provider,
    resolve_weather_location,
)
from mahjong_agent_runtime.domains.tools import external_tools
from mahjong_agent_runtime.domains.tools.gateway import ToolGateway
from mahjong_agent_runtime.domains.tools.registry import default_tool_definitions
from mahjong_agent_runtime.models import CustomerProfile, ToolCall
from mahjong_agent_runtime.stores.memory import InMemoryAgentStore


class _StubWeatherProvider:
    """确定性天气桩，用于隔离真实网络访问并校验入参。"""

    def __init__(self, *, error: Exception | None = None) -> None:
        self.error = error
        self.calls: list[tuple[ResolvedLocation, int]] = []

    def fetch_weather(self, location: ResolvedLocation, *, days: int = 3) -> dict[str, Any]:
        self.calls.append((location, days))
        if self.error is not None:
            raise self.error
        return {
            "city": location.city,
            "location_source": location.source,
            "current": {
                "condition": "小雨",
                "temperature_c": 16.5,
                "apparent_temperature_c": 15.2,
                "humidity_pct": 82,
                "wind_kmh": 11.0,
            },
            "daily_forecast": [
                {
                    "date": "2026-12-10",
                    "condition": "小雨",
                    "temp_min_c": 12.0,
                    "temp_max_c": 18.0,
                    "precip_prob_pct": 75,
                }
            ],
        }


class _StubWebSearchProvider:
    """确定性检索桩，用于隔离真实网络访问并校验查询词。"""

    provider_name = "stub_search"

    def __init__(self, items: list[dict[str, str]] | None = None, *, error: Exception | None = None) -> None:
        self.items = items if items is not None else []
        self.error = error
        self.calls: list[tuple[str, str, int]] = []

    def search(self, query: str, *, topic: str, limit: int = 3) -> list[dict[str, str]]:
        self.calls.append((query, topic, limit))
        if self.error is not None:
            raise self.error
        return list(self.items)[:limit]


def _make_store_with_customer() -> InMemoryAgentStore:
    store = InMemoryAgentStore()
    store.customers["cust_001"] = CustomerProfile(
        customer_id="cust_001",
        display_name="阿明",
        private_remark="拖欠茶水费VIP黑名单",
        notes="只打无烟",
    )
    return store


def test_registry_registers_read_only_parallel_external_tools() -> None:
    store = InMemoryAgentStore()
    definitions = default_tool_definitions(store)
    for name in ("lookup_local_weather", "search_public_web"):
        assert name in definitions
        definition = definitions[name]
        assert definition.risk_level == "low"
        assert definition.execution_mode == "read_only"
        assert definition.parallel_safe is True


def test_weather_location_never_guesses_ip_when_unconfigured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MAHJONG_VENUE_CITY", raising=False)
    monkeypatch.delenv("MAHJONG_VENUE_LATITUDE", raising=False)
    monkeypatch.delenv("MAHJONG_VENUE_LONGITUDE", raising=False)

    assert resolve_weather_location(None) is None

    store = _make_store_with_customer()
    stub = _StubWeatherProvider()
    res = external_tools.lookup_local_weather(
        store,
        ToolCall(name="lookup_local_weather", arguments={}),
        "trace_loc_missing",
        "conv_1",
        "cust_001",
        "阿明",
        provider=stub,
    )
    assert res.allowed is True
    assert res.result["status"] == "location_not_configured"
    assert stub.calls == []


def test_weather_uses_explicit_venue_config_or_user_city(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAHJONG_VENUE_CITY", "杭州")
    monkeypatch.setenv("MAHJONG_VENUE_LATITUDE", "30.2741")
    monkeypatch.setenv("MAHJONG_VENUE_LONGITUDE", "120.1551")

    store = _make_store_with_customer()
    stub = _StubWeatherProvider()

    res_venue = external_tools.lookup_local_weather(
        store,
        ToolCall(name="lookup_local_weather", arguments={"days": 2}),
        "trace_weather_1",
        "conv_1",
        "cust_001",
        "阿明",
        provider=stub,
    )
    assert res_venue.allowed is True
    assert res_venue.result["status"] == "ok"
    assert res_venue.result["city"] == "杭州"
    assert res_venue.result["location_source"] == "venue_config"
    assert res_venue.result["source_boundary"] == "external_public_weather_reference"
    assert stub.calls[0][0].latitude == pytest.approx(30.2741)
    assert stub.calls[0][0].longitude == pytest.approx(120.1551)

    res_user = external_tools.lookup_local_weather(
        store,
        ToolCall(name="lookup_local_weather", arguments={"city": "上海", "days": 3}),
        "trace_weather_2",
        "conv_1",
        "cust_001",
        "阿明",
        provider=stub,
    )
    assert res_user.result["status"] == "ok"
    assert res_user.result["city"] == "上海"
    assert res_user.result["location_source"] == "explicit_query"
    assert stub.calls[1][0].latitude is None


def test_weather_and_search_default_disabled_offline_via_gateway(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAHJONG_VENUE_CITY", "杭州")
    monkeypatch.delenv("MAHJONG_EXTERNAL_SEARCH_ENABLED", raising=False)

    store = _make_store_with_customer()
    gateway = ToolGateway(store)

    weather_res = gateway.execute(
        ToolCall(name="lookup_local_weather", arguments={}),
        trace_id="trace_offline_1",
        conversation_id="conv_1",
        sender_id="cust_001",
        sender_name="阿明",
        step_index=0,
    )
    assert weather_res.allowed is True
    assert weather_res.result["status"] == "external_lookup_disabled"

    search_res = gateway.execute(
        ToolCall(name="search_public_web", arguments={"query": "长沙麻将起手胡规则", "topic": "mahjong_gameplay"}),
        trace_id="trace_offline_2",
        conversation_id="conv_1",
        sender_id="cust_001",
        sender_name="阿明",
        step_index=1,
    )
    assert search_res.allowed is True
    assert search_res.result["status"] == "external_lookup_disabled"


def test_weather_graceful_degradation_on_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAHJONG_VENUE_CITY", "杭州")
    store = _make_store_with_customer()

    timeout_res = external_tools.lookup_local_weather(
        store,
        ToolCall(name="lookup_local_weather", arguments={}),
        "trace_weather_timeout",
        "conv_1",
        "cust_001",
        "阿明",
        provider=_StubWeatherProvider(error=TimeoutError("timed out")),
    )
    assert timeout_res.allowed is True
    assert timeout_res.result["status"] == "unavailable"
    assert timeout_res.result["reason"] == "TimeoutError"

    not_found_res = external_tools.lookup_local_weather(
        store,
        ToolCall(name="lookup_local_weather", arguments={"city": "不存在的火星城"}),
        "trace_weather_404",
        "conv_1",
        "cust_001",
        "阿明",
        provider=_StubWeatherProvider(error=LookupError("未找到城市")),
    )
    assert not_found_res.allowed is True
    assert not_found_res.result["status"] == "city_not_found"


@pytest.mark.parametrize(
    ("bad_query", "expected_reason"),
    [
        ("帮我查一下 13812345678 归属地", "privacy_blocked:phone_number"),
        ("发到 test.user@example.com 的攻略", "privacy_blocked:email"),
        ("wxid_abc123456 是谁", "privacy_blocked:wechat_id"),
        ("game_20261210_001 规则", "privacy_blocked:internal_identifier"),
        ("拖欠茶水费VIP黑名单 麻将规则", "privacy_blocked:private_customer_note"),
    ],
)
def test_privacy_guard_blocks_sensitive_queries_before_network(
    monkeypatch: pytest.MonkeyPatch,
    bad_query: str,
    expected_reason: str,
) -> None:
    monkeypatch.setenv("MAHJONG_EXTERNAL_SEARCH_ENABLED", "1")
    store = _make_store_with_customer()
    stub = _StubWebSearchProvider(items=[{"title": "不应返回", "snippet": "不应返回", "url": ""}])

    res = external_tools.search_public_web(
        store,
        ToolCall(name="search_public_web", arguments={"query": bad_query, "topic": "general_knowledge"}),
        "trace_privacy_1",
        "conv_1",
        "cust_001",
        "阿明",
        provider=stub,
    )
    assert res.allowed is False
    assert res.called is False
    assert res.error == expected_reason
    assert stub.calls == []


def test_search_public_web_gameplay_and_general_knowledge_and_rate_limit() -> None:
    store = _make_store_with_customer()
    stub = _StubWebSearchProvider(
        items=[
            {
                "title": "长沙麻将起手胡简介",
                "snippet": "大四喜、板板胡、缺一色、六六顺等常见起手胡牌型。",
                "url": "https://zh.wikipedia.org/wiki/长沙麻将",
            }
        ]
    )

    trace_id = "trace_rate_limit_unique"
    r1 = external_tools.search_public_web(
        store,
        ToolCall(name="search_public_web", arguments={"query": "长沙麻将起手胡规则", "topic": "mahjong_gameplay"}),
        trace_id,
        "conv_1",
        "cust_001",
        "阿明",
        provider=stub,
    )
    r2 = external_tools.search_public_web(
        store,
        ToolCall(name="search_public_web", arguments={"query": "咖啡因半衰期", "topic": "general_knowledge"}),
        trace_id,
        "conv_1",
        "cust_001",
        "阿明",
        provider=stub,
    )
    r3 = external_tools.search_public_web(
        store,
        ToolCall(name="search_public_web", arguments={"query": "第三次检索", "topic": "general_knowledge"}),
        trace_id,
        "conv_1",
        "cust_001",
        "阿明",
        provider=stub,
    )

    assert r1.result["status"] == "ok"
    assert r1.result["topic"] == "mahjong_gameplay"
    assert r1.result["source_boundary"] == "external_public_reference_not_venue_rule"
    assert r2.result["status"] == "ok"
    assert r2.result["topic"] == "general_knowledge"
    assert r3.result["status"] == "rate_limited"
    assert len(stub.calls) == 2


def test_clean_external_text_strips_html_and_truncates() -> None:
    raw = "<b>长沙麻将</b> &amp; <span>起手胡</span>   " + ("测" * 300)
    cleaned = clean_external_text(raw, max_chars=40)
    assert "<b>" not in cleaned
    assert "&amp;" not in cleaned
    assert "长沙麻将 & 起手胡" in cleaned
    assert len(cleaned) <= 40
    assert cleaned.endswith("…")


def test_provider_selection_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "MAHJONG_WEB_SEARCH_PROVIDER",
        "MAHJONG_DEEPSEEK_SEARCH_API_KEY",
        "MAHJONG_LLM_API_KEY",
        "MAHJONG_LLM_BASE_URL",
        "MAHJONG_LLM_PROVIDER",
        "MAHJONG_BOCHA_API_KEY",
        "MAHJONG_TAVILY_API_KEY",
        "MAHJONG_SERPER_API_KEY",
        "MAHJONG_SEARXNG_BASE_URL",
    ):
        monkeypatch.delenv(key, raising=False)

    assert isinstance(default_web_search_provider(), PublicReferenceSearchProvider)

    # 非 DeepSeek 官网代理地址不得误复用 LLM Key 调官网 Search API。
    monkeypatch.setenv("MAHJONG_LLM_API_KEY", "proxy-key")
    monkeypatch.setenv("MAHJONG_LLM_BASE_URL", "https://opencode.ai/zen/go/v1")
    assert isinstance(default_web_search_provider(), PublicReferenceSearchProvider)

    # 直连 DeepSeek 官网时自动复用 LLM Key。
    monkeypatch.setenv("MAHJONG_LLM_BASE_URL", "https://api.deepseek.com")
    assert isinstance(default_web_search_provider(), DeepSeekWebSearchProvider)

    monkeypatch.setenv("MAHJONG_SEARXNG_BASE_URL", "http://127.0.0.1:8080")
    assert isinstance(default_web_search_provider(), SearXNGWebSearchProvider)

    monkeypatch.setenv("MAHJONG_SERPER_API_KEY", "serper-test-key")
    assert isinstance(default_web_search_provider(), SerperWebSearchProvider)

    monkeypatch.setenv("MAHJONG_TAVILY_API_KEY", "tavily-test-key")
    assert isinstance(default_web_search_provider(), TavilyWebSearchProvider)

    monkeypatch.setenv("MAHJONG_BOCHA_API_KEY", "bocha-test-key")
    assert isinstance(default_web_search_provider(), BochaWebSearchProvider)

    monkeypatch.setenv("MAHJONG_WEB_SEARCH_PROVIDER", "deepseek")
    assert isinstance(default_web_search_provider(), DeepSeekWebSearchProvider)

    monkeypatch.setenv("MAHJONG_WEB_SEARCH_PROVIDER", "public_fallback")
    assert isinstance(default_web_search_provider(), PublicReferenceSearchProvider)


def test_deepseek_search_provider_parses_and_cleans_results(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_http_json(url: str, **kwargs: Any) -> dict[str, Any]:
        captured["url"] = url
        captured["kwargs"] = kwargs
        return {
            "results": [
                {
                    "title": "<b>长沙麻将</b>",
                    "site_name": "百度百科",
                    "snippet": "板板胡：起完牌后，玩家手上没有一张 2、5、8（将牌），即可胡牌。",
                    "summary": "长摘要",
                }
            ]
        }

    monkeypatch.setattr(external_info, "_http_json", fake_http_json)
    provider = DeepSeekWebSearchProvider("ds-test-key")
    items = provider.search("长沙麻将板板胡", topic="mahjong_gameplay", limit=2)
    assert captured["url"] == "https://api.deepseek.com/v1/tools/search"
    assert captured["kwargs"]["body"] == {"query": "长沙麻将板板胡", "count": 2, "need_content": False}
    assert items == [
        {
            "title": "长沙麻将",
            "snippet": "板板胡：起完牌后，玩家手上没有一张 2、5、8（将牌），即可胡牌。",
            "source": "百度百科",
        }
    ]


def test_tool_results_summary_preserves_external_fields() -> None:
    store = _make_store_with_customer()
    weather_res = external_tools.lookup_local_weather(
        store,
        ToolCall(name="lookup_local_weather", arguments={"city": "杭州"}),
        "trace_proj_1",
        "conv_1",
        "cust_001",
        "阿明",
        provider=_StubWeatherProvider(),
    )
    search_res = external_tools.search_public_web(
        store,
        ToolCall(name="search_public_web", arguments={"query": "立直麻将一发", "topic": "mahjong_gameplay"}),
        "trace_proj_2",
        "conv_1",
        "cust_001",
        "阿明",
        provider=_StubWebSearchProvider(
            items=[{"title": "立直麻将", "snippet": "宣告立直后一巡内胡牌称为一发。", "url": "https://example.com"}]
        ),
    )

    summarized = [tool_result_for_context(weather_res), tool_result_for_context(search_res)]
    assert summarized[0]["result"]["city"] == "杭州"
    assert summarized[0]["result"]["current"]["condition"] == "小雨"
    assert summarized[0]["result"]["source_boundary"] == "external_public_weather_reference"
    assert summarized[1]["result"]["topic"] == "mahjong_gameplay"
    assert summarized[1]["result"]["provider"] == "stub_search"
    assert summarized[1]["result"]["results"][0]["title"] == "立直麻将"


def test_check_external_query_privacy_allows_normal_queries() -> None:
    assert check_external_query_privacy("杭州西湖区今天天气") is None
    assert check_external_query_privacy("长沙麻将起手胡六六顺") is None
    assert check_external_query_privacy("咖啡因半衰期大概多久") is None
