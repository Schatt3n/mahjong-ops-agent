"""受控外部公开信息查询领域模块（本地天气与公开联网检索）。

设计边界：
- 仅提供只读、短超时、可插拔的外部公开信息查询能力，不写任何门店状态；
- 严格执行隐私拦截，禁止任何手机号、邮箱、微信 ID、内部标识或客户私有备注进入外网查询；
- 门店默认位置严格以显式配置为准（``MAHJONG_VENUE_CITY`` 及可选经纬度），绝不通过服务器 IP 猜测，
  避免部署到云端机房时错定位到机房所在城市；
- 默认离线关闭真实外网访问（须显式设置 ``MAHJONG_EXTERNAL_SEARCH_ENABLED=1``），确保单测与仿真可复现。
"""

from __future__ import annotations

from dataclasses import dataclass
import html
import json
import os
import re
from typing import Any, Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

EXTERNAL_SEARCH_ENABLED_ENV = "MAHJONG_EXTERNAL_SEARCH_ENABLED"
VENUE_CITY_ENV = "MAHJONG_VENUE_CITY"
VENUE_LATITUDE_ENV = "MAHJONG_VENUE_LATITUDE"
VENUE_LONGITUDE_ENV = "MAHJONG_VENUE_LONGITUDE"
WEB_SEARCH_PROVIDER_ENV = "MAHJONG_WEB_SEARCH_PROVIDER"

_DEFAULT_TIMEOUT_SECONDS = 4.5
_MAX_QUERY_CHARS = 120
_MAX_SNIPPET_CHARS = 220
_MAX_RESULTS = 4

_PHONE_RE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_WXID_RE = re.compile(r"\bwxid_[A-Za-z0-9_-]{4,}\b", re.IGNORECASE)
_INTERNAL_ID_RE = re.compile(r"\b(?:game|cust|conv|trace|draft|room|run)_[A-Za-z0-9_-]{3,}\b", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")

_WMO_WEATHER_CODES: dict[int, str] = {
    0: "晴",
    1: "大部晴朗",
    2: "多云",
    3: "阴",
    45: "雾",
    48: "冻雾",
    51: "毛毛雨",
    53: "小毛毛雨",
    55: "浓毛毛雨",
    61: "小雨",
    63: "中雨",
    65: "大雨",
    66: "冻小雨",
    67: "冻大雨",
    71: "小雪",
    73: "中雪",
    75: "大雪",
    77: "米雪",
    80: "阵雨",
    81: "中阵雨",
    82: "强阵雨",
    85: "阵雪",
    86: "强阵雪",
    95: "雷阵雨",
    96: "雷阵雨伴小冰雹",
    99: "雷阵雨伴大冰雹",
}


def external_search_enabled() -> bool:
    """检查是否显式开启了真实外网查询；测试与离线仿真默认关闭。"""
    raw = str(os.getenv(EXTERNAL_SEARCH_ENABLED_ENV, "0") or "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def clean_external_text(raw: Any, *, max_chars: int = _MAX_SNIPPET_CHARS) -> str:
    """清洗外部网页摘要：去 HTML、反转义、压缩空白并截断，降低提示词注入面。"""
    if not isinstance(raw, str):
        return ""
    stripped = _HTML_TAG_RE.sub(" ", html.unescape(raw))
    compact = " ".join(stripped.split()).strip()
    if len(compact) <= max_chars:
        return compact
    return compact[: max_chars - 1].rstrip() + "…"


def check_external_query_privacy(
    query: str,
    *,
    private_strings: list[str] | None = None,
) -> str | None:
    """确定性校验外网查询词，阻断任何私域敏感信息外泄；通过时返回 ``None``。"""
    text = str(query or "").strip()
    if not text:
        return "empty_query"
    if len(text) > _MAX_QUERY_CHARS:
        return "query_too_long"
    if _PHONE_RE.search(text):
        return "privacy_blocked:phone_number"
    if _EMAIL_RE.search(text):
        return "privacy_blocked:email"
    if _WXID_RE.search(text):
        return "privacy_blocked:wechat_id"
    if _INTERNAL_ID_RE.search(text):
        return "privacy_blocked:internal_identifier"
    lowered = text.lower()
    for secret in private_strings or ():
        token = str(secret or "").strip()
        if len(token) >= 3 and token.lower() in lowered:
            return "privacy_blocked:private_customer_note"
    return None


@dataclass(frozen=True, slots=True)
class ResolvedLocation:
    """经过显式配置或用户输入确认的查询地点，不包含自动 IP 猜测。"""

    city: str
    latitude: float | None = None
    longitude: float | None = None
    source: str = "explicit_query"


def resolve_weather_location(requested_city: str | None = None) -> ResolvedLocation | None:
    """解析天气查询地点：优先客人明确给出的城市，其次门店显式配置，绝不按服务器 IP 猜测。"""
    explicit = str(requested_city or "").strip()
    if explicit:
        return ResolvedLocation(city=explicit, source="explicit_query")
    configured_city = str(os.getenv(VENUE_CITY_ENV, "") or "").strip()
    raw_lat = str(os.getenv(VENUE_LATITUDE_ENV, "") or "").strip()
    raw_lon = str(os.getenv(VENUE_LONGITUDE_ENV, "") or "").strip()
    lat: float | None = None
    lon: float | None = None
    if raw_lat and raw_lon:
        try:
            lat_val = float(raw_lat)
            lon_val = float(raw_lon)
            if -90.0 <= lat_val <= 90.0 and -180.0 <= lon_val <= 180.0:
                lat, lon = lat_val, lon_val
        except ValueError:
            lat, lon = None, None
    if configured_city or (lat is not None and lon is not None):
        return ResolvedLocation(
            city=configured_city or f"{lat:.2f},{lon:.2f}",
            latitude=lat,
            longitude=lon,
            source="venue_config",
        )
    return None


class WeatherProvider(Protocol):
    """天气查询提供方接口，允许测试和仿真注入确定性 Stub。"""

    def fetch_weather(self, location: ResolvedLocation, *, days: int = 3) -> dict[str, Any]:
        """返回指定地点的实况与近期预报字典。"""
        ...


class WebSearchProvider(Protocol):
    """公开网页检索提供方接口，允许按环境变量切换不同搜索源或测试 Stub。"""

    provider_name: str

    def search(self, query: str, *, topic: str, limit: int = _MAX_RESULTS) -> list[dict[str, str]]:
        """返回经清洗的 ``[{title, snippet, source}]`` 结果列表。"""
        ...


def _http_json(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    body: dict[str, Any] | None = None,
    timeout: float = _DEFAULT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """发起短超时只读 JSON 请求，统一包装网络异常供上层降级。"""
    req_headers = {"User-Agent": "mahjong-ops-agent/1.0 (read-only)", **(headers or {})}
    data = None
    if body is not None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json; charset=utf-8")
    req = Request(url, data=data, headers=req_headers, method=method)
    with urlopen(req, timeout=timeout) as resp:
        raw = resp.read(512 * 1024).decode("utf-8", errors="replace")
    parsed = json.loads(raw)
    return parsed if isinstance(parsed, dict) else {"data": parsed}


class OpenMeteoWeatherProvider:
    """基于 Open-Meteo 的免 API Key 天气查询实现。"""

    def __init__(self, *, timeout_seconds: float = _DEFAULT_TIMEOUT_SECONDS) -> None:
        self.timeout_seconds = timeout_seconds

    def _geocode(self, city: str) -> tuple[str, float, float]:
        """将城市名解析为经纬度；找不到时抛出 ``LookupError``。"""
        query = urlencode({"name": city, "count": 1, "language": "zh", "format": "json"})
        data = _http_json(
            f"https://geocoding-api.open-meteo.com/v1/search?{query}",
            timeout=self.timeout_seconds,
        )
        results = data.get("results") or []
        if not results or not isinstance(results[0], dict):
            raise LookupError(f"未找到城市：{city}")
        first = results[0]
        resolved_name = str(first.get("name") or city)
        return resolved_name, float(first["latitude"]), float(first["longitude"])

    def fetch_weather(self, location: ResolvedLocation, *, days: int = 3) -> dict[str, Any]:
        """拉取 Open-Meteo 实时天气与未来数日预报。"""
        resolved_city = location.city
        lat = location.latitude
        lon = location.longitude
        if lat is None or lon is None:
            resolved_city, lat, lon = self._geocode(location.city)
        forecast_days = max(1, min(int(days or 3), 5))
        params = urlencode(
            {
                "latitude": f"{lat:.4f}",
                "longitude": f"{lon:.4f}",
                "current": "temperature_2m,relative_humidity_2m,precipitation,weather_code,wind_speed_10m",
                "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                "timezone": "Asia/Shanghai",
                "forecast_days": forecast_days,
            }
        )
        data = _http_json(
            f"https://api.open-meteo.com/v1/forecast?{params}",
            timeout=self.timeout_seconds,
        )
        current = data.get("current") or {}
        daily = data.get("daily") or {}
        cur_code = int(current.get("weather_code")) if current.get("weather_code") is not None else None
        forecast: list[dict[str, Any]] = []
        dates = daily.get("time") or []
        codes = daily.get("weather_code") or []
        t_max = daily.get("temperature_2m_max") or []
        t_min = daily.get("temperature_2m_min") or []
        rain_prob = daily.get("precipitation_probability_max") or []
        for idx, day_str in enumerate(dates[:forecast_days]):
            code_val = int(codes[idx]) if idx < len(codes) and codes[idx] is not None else None
            forecast.append(
                {
                    "date": str(day_str),
                    "weather": _WMO_WEATHER_CODES.get(code_val, "未知") if code_val is not None else "未知",
                    "temp_min_c": t_min[idx] if idx < len(t_min) else None,
                    "temp_max_c": t_max[idx] if idx < len(t_max) else None,
                    "precipitation_probability_max": rain_prob[idx] if idx < len(rain_prob) else None,
                }
            )
        return {
            "city": resolved_city,
            "location_source": location.source,
            "current": {
                "weather": _WMO_WEATHER_CODES.get(cur_code, "未知") if cur_code is not None else "未知",
                "temperature_c": current.get("temperature_2m"),
                "humidity_percent": current.get("relative_humidity_2m"),
                "precipitation_mm": current.get("precipitation"),
                "wind_speed_kmh": current.get("wind_speed_10m"),
                "observed_at": current.get("time"),
            },
            "daily_forecast": forecast,
        }


class BochaWebSearchProvider:
    """博查中文搜索 API 适配器（需配置 ``MAHJONG_BOCHA_API_KEY``）。"""

    provider_name = "bocha"

    def __init__(self, api_key: str, *, timeout_seconds: float = _DEFAULT_TIMEOUT_SECONDS) -> None:
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds

    def search(self, query: str, *, topic: str, limit: int = _MAX_RESULTS) -> list[dict[str, str]]:
        _ = topic
        data = _http_json(
            "https://api.bochaai.com/v1/web-search",
            method="POST",
            headers={"Authorization": f"Bearer {self.api_key}"},
            body={"query": query, "count": max(1, min(limit, _MAX_RESULTS)), "summary": True},
            timeout=self.timeout_seconds,
        )
        web_pages = ((data.get("data") or {}).get("webPages") or {}).get("value") or []
        results: list[dict[str, str]] = []
        for item in web_pages[:limit]:
            if not isinstance(item, dict):
                continue
            title = clean_external_text(item.get("name"), max_chars=80)
            snippet = clean_external_text(item.get("summary") or item.get("snippet"))
            if title or snippet:
                results.append({"title": title, "snippet": snippet, "source": "bocha"})
        return results


class TavilyWebSearchProvider:
    """Tavily 搜索 API 适配器（需配置 ``MAHJONG_TAVILY_API_KEY``）。"""

    provider_name = "tavily"

    def __init__(self, api_key: str, *, timeout_seconds: float = _DEFAULT_TIMEOUT_SECONDS) -> None:
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds

    def search(self, query: str, *, topic: str, limit: int = _MAX_RESULTS) -> list[dict[str, str]]:
        _ = topic
        data = _http_json(
            "https://api.tavily.com/search",
            method="POST",
            body={
                "api_key": self.api_key,
                "query": query,
                "max_results": max(1, min(limit, _MAX_RESULTS)),
                "search_depth": "basic",
            },
            timeout=self.timeout_seconds,
        )
        items = data.get("results") or []
        results: list[dict[str, str]] = []
        for item in items[:limit]:
            if not isinstance(item, dict):
                continue
            title = clean_external_text(item.get("title"), max_chars=80)
            snippet = clean_external_text(item.get("content"))
            if title or snippet:
                results.append({"title": title, "snippet": snippet, "source": "tavily"})
        return results


class SerperWebSearchProvider:
    """Serper 搜索 API 适配器（需配置 ``MAHJONG_SERPER_API_KEY``）。"""

    provider_name = "serper"

    def __init__(self, api_key: str, *, timeout_seconds: float = _DEFAULT_TIMEOUT_SECONDS) -> None:
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds

    def search(self, query: str, *, topic: str, limit: int = _MAX_RESULTS) -> list[dict[str, str]]:
        _ = topic
        data = _http_json(
            "https://google.serper.dev/search",
            method="POST",
            headers={"X-API-KEY": self.api_key},
            body={"q": query, "gl": "cn", "hl": "zh-cn", "num": max(1, min(limit, _MAX_RESULTS))},
            timeout=self.timeout_seconds,
        )
        items = data.get("organic") or []
        results: list[dict[str, str]] = []
        for item in items[:limit]:
            if not isinstance(item, dict):
                continue
            title = clean_external_text(item.get("title"), max_chars=80)
            snippet = clean_external_text(item.get("snippet"))
            if title or snippet:
                results.append({"title": title, "snippet": snippet, "source": "serper"})
        return results


class SearXNGWebSearchProvider:
    """自建 SearXNG 元搜索适配器（需配置 ``MAHJONG_SEARXNG_BASE_URL``）。"""

    provider_name = "searxng"

    def __init__(self, base_url: str, *, timeout_seconds: float = _DEFAULT_TIMEOUT_SECONDS) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def search(self, query: str, *, topic: str, limit: int = _MAX_RESULTS) -> list[dict[str, str]]:
        _ = topic
        params = urlencode({"q": query, "format": "json", "language": "zh-CN"})
        data = _http_json(f"{self.base_url}/search?{params}", timeout=self.timeout_seconds)
        items = data.get("results") or []
        results: list[dict[str, str]] = []
        for item in items[:limit]:
            if not isinstance(item, dict):
                continue
            title = clean_external_text(item.get("title"), max_chars=80)
            snippet = clean_external_text(item.get("content"))
            if title or snippet:
                results.append({"title": title, "snippet": snippet, "source": "searxng"})
        return results


class DeepSeekWebSearchProvider:
    """DeepSeek 官方独立 Search API 适配器（``POST /v1/tools/search``）。

    优先读取 ``MAHJONG_DEEPSEEK_SEARCH_API_KEY``；若未单独配置且当前主模型已直连
    ``api.deepseek.com``，则自动复用 ``MAHJONG_LLM_API_KEY``，无需另注册第三方搜索平台。
    """

    provider_name = "deepseek_search"

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = "https://api.deepseek.com",
        timeout_seconds: float = _DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def search(self, query: str, *, topic: str, limit: int = _MAX_RESULTS) -> list[dict[str, str]]:
        _ = topic
        data = _http_json(
            f"{self.base_url}/v1/tools/search",
            method="POST",
            headers={"Authorization": f"Bearer {self.api_key}"},
            body={
                "query": query,
                "count": max(1, min(limit, _MAX_RESULTS)),
                "need_content": False,
            },
            timeout=self.timeout_seconds,
        )
        items = data.get("results") or []
        results: list[dict[str, str]] = []
        for item in items[:limit]:
            if not isinstance(item, dict):
                continue
            title = clean_external_text(item.get("title"), max_chars=80)
            # 优先使用 snippet（贴合查询词的浓缩片段），缺失时回退到 summary。
            snippet = clean_external_text(item.get("snippet") or item.get("summary"))
            source = clean_external_text(item.get("site_name") or "deepseek_search", max_chars=40)
            if title or snippet:
                results.append({"title": title, "snippet": snippet, "source": source})
        return results


def _resolve_deepseek_search_api_key() -> str:
    """解析可用于 DeepSeek 官方 Search API 的密钥，避免把非官网代理 Key 发往官网接口。"""
    dedicated = str(os.getenv("MAHJONG_DEEPSEEK_SEARCH_API_KEY", "") or "").strip()
    if dedicated:
        return dedicated
    llm_key = str(os.getenv("MAHJONG_LLM_API_KEY", "") or "").strip()
    if not llm_key:
        return ""
    base_url = str(os.getenv("MAHJONG_LLM_BASE_URL", "") or "").strip().lower()
    provider = str(os.getenv("MAHJONG_LLM_PROVIDER", "") or "").strip().lower()
    if "api.deepseek.com" in base_url or (provider == "deepseek" and not base_url):
        return llm_key
    return ""


class PublicReferenceSearchProvider:
    """免 API Key 的公开百科与瞬时摘要兜底搜索源（中文维基百科 + DuckDuckGo Instant Answer）。"""

    provider_name = "public_fallback"

    def __init__(self, *, timeout_seconds: float = _DEFAULT_TIMEOUT_SECONDS) -> None:
        self.timeout_seconds = timeout_seconds

    def search(self, query: str, *, topic: str, limit: int = _MAX_RESULTS) -> list[dict[str, str]]:
        _ = topic
        results: list[dict[str, str]] = []
        # 优先查中文维基百科公开摘要接口，中文规则与常识质量更稳。
        try:
            wiki_params = urlencode(
                {
                    "action": "query",
                    "list": "search",
                    "srsearch": query,
                    "srlimit": max(1, min(limit, _MAX_RESULTS)),
                    "format": "json",
                    "utf8": 1,
                }
            )
            wiki = _http_json(
                f"https://zh.wikipedia.org/w/api.php?{wiki_params}",
                timeout=self.timeout_seconds,
            )
            for item in ((wiki.get("query") or {}).get("search") or [])[:limit]:
                if not isinstance(item, dict):
                    continue
                title = clean_external_text(item.get("title"), max_chars=80)
                snippet = clean_external_text(item.get("snippet"))
                if title or snippet:
                    results.append({"title": title, "snippet": snippet, "source": "zh.wikipedia.org"})
        except (HTTPError, URLError, OSError, ValueError):
            pass

        if len(results) >= limit:
            return results[:limit]

        # 维基未命中或不足时，用 DuckDuckGo 瞬时摘要补齐。
        try:
            ddg_params = urlencode({"q": query, "format": "json", "no_html": 1, "skip_disambig": 1})
            ddg = _http_json(
                f"https://api.duckduckgo.com/?{ddg_params}",
                timeout=self.timeout_seconds,
            )
            abstract = clean_external_text(ddg.get("AbstractText"))
            heading = clean_external_text(ddg.get("Heading"), max_chars=80)
            if abstract:
                results.append({"title": heading or query[:60], "snippet": abstract, "source": "duckduckgo"})
            for rel in (ddg.get("RelatedTopics") or [])[: max(0, limit - len(results))]:
                if isinstance(rel, dict) and rel.get("Text"):
                    results.append(
                        {
                            "title": clean_external_text(rel.get("FirstURL") or "", max_chars=60),
                            "snippet": clean_external_text(rel.get("Text")),
                            "source": "duckduckgo",
                        }
                    )
        except (HTTPError, URLError, OSError, ValueError):
            pass
        return results[:limit]


def default_weather_provider() -> WeatherProvider:
    """构建默认的免 Key 天气查询提供方。"""
    return OpenMeteoWeatherProvider()


def default_web_search_provider() -> WebSearchProvider:
    """按环境变量自动选择最合适的联网搜索后端，未配商用 Key 时降级到免 Key 公开兜底。"""
    explicit = str(os.getenv(WEB_SEARCH_PROVIDER_ENV, "auto") or "auto").strip().lower()
    bocha_key = str(os.getenv("MAHJONG_BOCHA_API_KEY", "") or "").strip()
    tavily_key = str(os.getenv("MAHJONG_TAVILY_API_KEY", "") or "").strip()
    serper_key = str(os.getenv("MAHJONG_SERPER_API_KEY", "") or "").strip()
    searxng_url = str(os.getenv("MAHJONG_SEARXNG_BASE_URL", "") or "").strip()
    deepseek_key = _resolve_deepseek_search_api_key()

    if explicit == "deepseek" and deepseek_key:
        return DeepSeekWebSearchProvider(deepseek_key)
    if explicit == "bocha" and bocha_key:
        return BochaWebSearchProvider(bocha_key)
    if explicit == "tavily" and tavily_key:
        return TavilyWebSearchProvider(tavily_key)
    if explicit == "serper" and serper_key:
        return SerperWebSearchProvider(serper_key)
    if explicit == "searxng" and searxng_url:
        return SearXNGWebSearchProvider(searxng_url)
    if explicit == "public_fallback":
        return PublicReferenceSearchProvider()

    if bocha_key:
        return BochaWebSearchProvider(bocha_key)
    if tavily_key:
        return TavilyWebSearchProvider(tavily_key)
    if serper_key:
        return SerperWebSearchProvider(serper_key)
    if searxng_url:
        return SearXNGWebSearchProvider(searxng_url)
    if deepseek_key:
        return DeepSeekWebSearchProvider(deepseek_key)
    return PublicReferenceSearchProvider()


__all__ = [
    "BochaWebSearchProvider",
    "DeepSeekWebSearchProvider",
    "EXTERNAL_SEARCH_ENABLED_ENV",
    "OpenMeteoWeatherProvider",
    "PublicReferenceSearchProvider",
    "ResolvedLocation",
    "SearXNGWebSearchProvider",
    "SerperWebSearchProvider",
    "TavilyWebSearchProvider",
    "VENUE_CITY_ENV",
    "VENUE_LATITUDE_ENV",
    "VENUE_LONGITUDE_ENV",
    "WEB_SEARCH_PROVIDER_ENV",
    "WeatherProvider",
    "WebSearchProvider",
    "check_external_query_privacy",
    "clean_external_text",
    "default_weather_provider",
    "default_web_search_provider",
    "external_search_enabled",
    "resolve_weather_location",
]
