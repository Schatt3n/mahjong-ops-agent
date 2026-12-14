"""解析明确的群协议与只读字段候选；字段齐全本身不构成业务授权。"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator
from datetime import datetime
from typing import Any

from ..domains import START_KIND_ASAP_WHEN_FULL
from ..domains.temporal import parse_context_datetime, resolve_local_time
from ..knowledge import default_terminology_repository


SEAT_CODE_PATTERN = re.compile(r"(?<!\d)(173|272|371)(?!\d)")
SEAT_STRUCTURE_PATTERN = re.compile(
    r"(?<!\d)(?P<known>[一二两三123])\s*(?:个?人)?\s*缺\s*(?P<needed>[一二两三123])(?:\s*个?人)?(?!\d)"
)
EXPLICIT_PARTY_SIZE_PATTERN = re.compile(
    r"(?:我这边|我们这边|我们|我这里|我们这里)\s*(?:有|是|就|只有)?\s*(?P<count>[一二两三四1234])\s*(?:个?人|位)"
)
SINGLE_PERSON_PATTERN = re.compile(
    r"(?:就我一个(?:人)?|我(?:这边)?(?:就|只有|是)?(?:一个人|1个人)|我自己(?:一个人)?)"
)
CLAIM_PATTERN = re.compile(
    r"^\s*(?P<item_no>\d{1,2})\s*(?:号|个|这个)?\s*(?:来|我来|可以|我可以|这个我来|打|我打|加我|算我一个)\s*[!！。.]?\s*$"
)
FIXED_TIME_PATTERN = re.compile(r"(?<!\d)(?P<hour>[01]?\d|2[0-3])\s*[:.：]\s*(?P<minute>[0-5]\d)(?!\d)")
_HAN_DIGITS = "一二三四五六七八九"
_HAN_MINUTE_CHARS = f"零〇两{_HAN_DIGITS}十几多"
_HAN_MINUTE_VALUE = re.compile(rf"(?:[零〇][{_HAN_DIGITS}]|[{_HAN_DIGITS}]?十[{_HAN_DIGITS}]?|[零〇两{_HAN_DIGITS}])")
# 带「分」时读完整词形供校验。省略分钟单位时只接十位或带零的词形，避开相邻金额、人数和时长。
CHINESE_TIME_PATTERN = re.compile(
    r"(?<!\d)(?P<hour>[0-2]?\d|[零一二两三四五六七八九十]{1,3})\s*[点时]"
    r"(?:(?P<half>半)|(?P<quarter>一刻|三刻)|"
    r"[ \t]*(?P<minute>[0-5]?\d(?=[ \t]*分(?!钟))|[0-5]\d)"
    r"(?:[ \t]*分(?!钟)|(?![\d]|[ \t]*(?:分|个|人|位|桌|局|元|块|档|毛|角|底|小时|钟头|[hH](?![a-zA-Z])|点|时|[.．][ \t]*\d)))|"
    rf"[ \t]*(?P<han_minute>[{_HAN_MINUTE_CHARS}]+(?=[ \t]*分(?!钟))"
    rf"|[{_HAN_DIGITS}]?十[{_HAN_DIGITS}几多]?|[零〇][{_HAN_DIGITS}])"
    rf"(?:[ \t]*分(?!钟)|(?![\d{_HAN_MINUTE_CHARS}]|[ \t]*(?:分|个|人|位|桌|局|元|块|档|点|时|[.．][ \t]*\d))))?"
)
# 「一点底」属于档位；「一点开的」及另起条件的「一点 底注一块」仍保留钟点候选。
_STAKE_MARKER_AFTER_POINT = re.compile(r"底(?!注\s*[0-9零〇一二两三四五六七八九十])|[块元档]")
CLOCK_QUALIFIER_PATTERN = re.compile(r"[ \t]*(之前|以前|之后|以后|前后|左右|前|后)")
STAKE_CAP_PATTERN = re.compile(r"(?<!\d)(?P<base>\d+(?:\.\d+)?)\s*[-—~至]\s*(?P<cap>\d+(?:\.\d+)?)(?!\d)")
EXPLICIT_CAP_CLAUSE_PATTERN = re.compile(
    r"(?:(?P<before>\d+(?:\.\d+)?)\s*(?:元|块|分)?\s*封顶|封顶\s*(?P<after>\d+(?:\.\d+)?)\s*(?:元|块|分)?)"
)
CONDITION_CLAUSE_PATTERN = re.compile(r"[^，,。；;！!？?\n]+[？?]?")
# 数字内部逗号留在分句中，避免把尚未支持的千分位金额误读成末尾几位。
NUMERIC_CONDITION_CLAUSE_PATTERN = re.compile(r"(?:[^，,。；;！!？?\n]|(?<=\d)[，,](?=\d))+[？?]?")
DECIMAL_STAKE_PATTERN = re.compile(r"(?<!\d)(?P<stake>0\.5|[1-9]\d*(?:\.\d+)?)\s*(?:块|元|档)?(?!\d)")
DURATION_PATTERN = re.compile(r"(?<!\d)(?P<hours>\d+(?:\.5)?)\s*(?:h|小时)", re.IGNORECASE)
HALF_STAKE_VARIANT_PATTERN = re.compile(r"(?<!\d)0(?:\s*[,，、]\s*|\s+)5(?!\d)")


def normalize_text(text: str, *, preserve_separators: bool = False) -> str:
    """规范数字与分隔符；开放式时间候选保留原分句边界。"""
    normalized = HALF_STAKE_VARIANT_PATTERN.sub("0.5", str(text or ""))
    if not preserve_separators:
        normalized = normalized.translate(str.maketrans("，,；;", "    "))
    return (
        normalized
        .replace("０", "0")
        .replace("１", "1")
        .replace("２", "2")
        .replace("３", "3")
        .replace("４", "4")
        .replace("５", "5")
        .replace("６", "6")
        .replace("７", "7")
        .replace("８", "8")
        .replace("９", "9")
        .strip()
    )


def parse_claim_item_no(text: str) -> int | None:
    """解析claimitemno，并把非结构化输入转换为稳定合同。"""
    match = CLAIM_PATTERN.fullmatch(normalize_text(text))
    return int(match.group("item_no")) if match else None


def parse_seat_structure(text: str) -> dict[str, Any]:
    """提取人数候选，不因一个联系人而猜测只有一个人，也不授予建局或占座权限。

    ``371``、``三缺一``与明确同行人数可以统一表示所需座位结构；是否属于查询、
    招募或确认参加由语义入口和主 Agent 判断，不能用本函数结果直接决定写状态。
    """

    normalized = normalize_text(text).lower()
    seat_match = SEAT_CODE_PATTERN.search(normalized)
    if seat_match is not None:
        code = seat_match.group(1)
        return _seat_structure(int(code[0]), int(code[2]))

    structure_match = SEAT_STRUCTURE_PATTERN.search(normalized)
    if structure_match is not None:
        known = _small_number(structure_match.group("known"))
        needed = _small_number(structure_match.group("needed"))
        if known + needed == 4:
            return _seat_structure(known, needed)

    party_match = EXPLICIT_PARTY_SIZE_PATTERN.search(normalized)
    if party_match is not None:
        known = _small_number(party_match.group("count"))
        return _seat_structure(known, 4 - known)
    if SINGLE_PERSON_PATTERN.fullmatch(normalized):
        return _seat_structure(1, 3)
    return {}


def explicit_own_party_candidates(text: str) -> list[int]:
    """从完整的己方人数分句提取词法依据，事实角色仍由主模型绑定。"""
    counts = set()
    for clause in _unquoted_condition_clauses(text, CONDITION_CLAUSE_PATTERN):
        if SINGLE_PERSON_PATTERN.fullmatch(clause):
            counts.add(1)
        if match := EXPLICIT_PARTY_SIZE_PATTERN.fullmatch(clause):
            counts.add(_small_number(match.group("count")))
    return sorted(counts)


def explicit_numeric_cap_candidates(text: str) -> list[float]:
    """提取独立的数字封顶分句，只为校对已绑定事实，语气、对象和适用范围仍由模型判断。"""
    caps = set()
    for clause in _unquoted_condition_clauses(text, NUMERIC_CONDITION_CLAUSE_PATTERN):
        if match := EXPLICIT_CAP_CLAUSE_PATTERN.fullmatch(clause.replace("．", ".")):
            value = float(match.group("before") or match.group("after"))
            if math.isfinite(value) and value > 0:
                caps.add(value)
    return sorted(caps)


def _unquoted_condition_clauses(text: str, pattern: re.Pattern[str]) -> Iterator[str]:
    """避开引语，保留分句中的问号以免把疑问剪成当前事实。"""
    quotes = [match.span() for match in re.finditer(r'“[^”]*”|‘[^’]*’|「[^」]*」|『[^』]*』|"[^"]*"', text)]
    for clause in pattern.finditer(text):
        if not any(clause.start() < end and start < clause.end() for start, end in quotes):
            yield normalize_text(clause.group())


def parse_game_post(text: str, *, anchor: datetime | None = None) -> dict[str, Any] | None:
    """只接受全句由明确协议字段组成的报局，任何未消费余文都交给语义入口。

    协议要求时间、档位和一个人数短码，允许玩法、烟况、ISO 日期与时长。
    不在任意自然语言里搜索这些字段，也不维护查询/否定/引用关键词黑名单。
    ``parse_explicit_need``仍可提取自然语言候选，但候选不具有这里的执行含义。
    """

    original = str(text or "").strip()
    normalized = normalize_text(original).lower()
    fields = _parse_post_protocol_fields(normalized)
    if fields is None:
        return None
    start_fields = _protocol_start_fields(fields, anchor=anchor)
    if start_fields is None:
        return None
    seat_structure = parse_seat_structure(fields["seat"])
    stake_fields, _ = _parse_stake(fields["stake"], excluded_span=None)
    smoke_preference = _parse_smoke(fields.get("smoke", ""))
    requested_game, variant = _parse_game_type(fields.get("game", ""))

    parsed: dict[str, Any] = {
        **start_fields,
        **stake_fields,
        **seat_structure,
        "current_player_count": seat_structure["known_player_count"],
        "source_text": original,
    }
    if smoke_preference:
        parsed["smoke_preference"] = smoke_preference
    if requested_game:
        parsed["requested_game"] = requested_game
    if variant:
        parsed["game_variant"] = variant
    duration_match = DURATION_PATTERN.fullmatch(fields.get("duration", ""))
    if duration_match:
        parsed["duration_hours"] = float(duration_match.group("hours"))
    return parsed


def _parse_post_protocol_fields(text: str) -> dict[str, str] | None:
    """消费完整字段协议，重复或未知字段均拒绝，避免从一句查询截取出可写片段。"""
    aliases = sorted(
        {
            normalize_text(alias).lower()
            for term in default_terminology_repository().terms
            if term.category in {"game_type", "game_variant"}
            for alias in term.aliases
        },
        key=len,
        reverse=True,
    )
    game_tokens = "|".join(re.escape(alias) for alias in aliases)
    token = re.compile(
        r"(?P<space>\s+)"
        r"|(?P<date>\d{4}-\d{2}-\d{2})(?!\d)"
        r"|(?P<time>人齐开|(?:[01]?\d|2[0-3])\s*[:.：]\s*[0-5]\d)(?!\d)"
        r"|(?P<seat>173|272|371)(?!\d)"
        r"|(?P<duration>\d+(?:\.5)?\s*(?:小时|h))(?!\d)"
        r"|(?P<smoke>无烟|禁烟|有烟|可烟|不限烟|烟不限)"
        + (rf"|(?P<game>{game_tokens})" if game_tokens else "")
        + r"|(?P<stake>(?:0\.5|[1-9]\d*(?:\.\d+)?)(?:\s*[-—~至]\s*\d+(?:\.\d+)?)?\s*(?:块|元|档)?)(?![\d.])"
    )
    fields: dict[str, str] = {}
    position = 0
    while position < len(text):
        match = token.match(text, position)
        if match is None:
            return None
        position = match.end()
        kind = match.lastgroup
        if kind == "space":
            continue
        if kind is None or kind in fields:
            return None
        fields[kind] = match.group(kind)
    return fields if {"seat", "time", "stake"}.issubset(fields) else None


def _protocol_start_fields(fields: dict[str, str], *, anchor: datetime | None) -> dict[str, Any] | None:
    """明确协议采用本地24小时钟，未知日期不进入此函数，不做最近时间猜测。"""
    if fields["time"] == "人齐开":
        if "date" in fields:
            return None
        return {"start_time_kind": START_KIND_ASAP_WHEN_FULL, "start_time": "人齐开"}
    stamp = parse_context_datetime(anchor)
    try:
        date = datetime.fromisoformat(fields["date"]) if "date" in fields else stamp
        clock = FIXED_TIME_PATTERN.fullmatch(fields["time"])
        if clock is None:
            return None
        planned = stamp.replace(
            year=date.year, month=date.month, day=date.day,
            hour=int(clock.group("hour")), minute=int(clock.group("minute")),
            second=0, microsecond=0,
        )
    except ValueError:
        return None
    return {
        "start_time_kind": "scheduled",
        "start_time": planned.strftime("%H:%M"),
        "planned_start_at": planned.isoformat(),
    }


def parse_explicit_need(text: str, *, anchor: datetime | None = None) -> dict[str, Any]:
    """提取可供模型核对的明确条件候选；本结果不能单独证明用户授权了写操作。"""

    normalized = normalize_text(text, preserve_separators=True).lower()
    start_fields, time_span = _parse_start_time(normalized, anchor=anchor)
    stake_fields, _ = _parse_stake(normalized, excluded_span=time_span)
    payload: dict[str, Any] = {**start_fields, **stake_fields}
    smoke = _parse_smoke(normalized)
    game, variant = _parse_game_type(normalized)
    if smoke:
        payload["smoke_preference"] = smoke
    if game:
        payload["requested_game"] = game
    if variant:
        payload["game_variant"] = variant
    payload.update(parse_seat_structure(normalized))
    duration_match = DURATION_PATTERN.search(normalized)
    if duration_match:
        payload["duration_hours"] = float(duration_match.group("hours"))
    return payload


def _chinese_clock_matches(text: str) -> Iterator[re.Match[str]]:
    """忽略紧连档位单位的带点数词，降噪不赋予剩余钟点业务含义。"""
    return (
        match for match in CHINESE_TIME_PATTERN.finditer(text)
        if _STAKE_MARKER_AFTER_POINT.match(text, match.end()) is None
    )


def _parse_start_time(text: str, *, anchor: datetime | None) -> tuple[dict[str, Any], tuple[int, int] | None]:
    """识别时钟及语法限定词，不替模型把到店、开场和散场判为同一动作。"""
    if "人齐开" in text or "齐了开" in text or "人齐就开" in text:
        return ({"start_time_kind": START_KIND_ASAP_WHEN_FULL, "start_time": "人齐开"}, None)
    match = FIXED_TIME_PATTERN.search(text)
    if match is None:
        match = next(_chinese_clock_matches(text), None)
    if match is None:
        return {}, None
    observation = _observe_clock(match, text, anchor=anchor)
    if observation is None:
        return {}, match.span()
    observation["clock_count"] = sum(1 for _ in FIXED_TIME_PATTERN.finditer(text)) + sum(
        1 for _ in _chinese_clock_matches(text)
    )
    if observation["qualifier"]:
        # 钟点邻接界限或约数时，只给模型该钟点线索，不把范围端点写成预定开场。
        return {"clock_observation": observation}, match.span()
    return ({
        "clock_observation": observation,
        "start_time_kind": "scheduled",
        "start_time": datetime.fromisoformat(observation["local_candidate_at"]).strftime("%H:%M"),
        "planned_start_at": observation["local_candidate_at"],
    }, match.span())


def observe_clock_candidates(
    text: str, *, anchor: datetime, include_source_spans: bool = False,
) -> list[dict[str, Any]]:
    """按原文出现顺序提供合法钟点，可保留其在输入文本中的位置供同句限定词校验。"""
    matches = sorted(
        (*FIXED_TIME_PATTERN.finditer(text), *_chinese_clock_matches(text)), key=lambda match: match.start(),
    )
    observations = []
    for match in matches:
        if (observation := _observe_clock(match, text, anchor=anchor)) is None:
            continue
        observation["clock_ref"] = len(observations) + 1
        if include_source_spans:
            observation["source_span"] = match.span()
        observations.append(observation)
    return observations


def has_unresolved_han_clock_minutes(text: str) -> bool:
    """识别有分钟词形、却无法从原话读出精确值的钟点。"""
    return any(
        (minute := match.group("han_minute")) is not None and _clock_han_minute(minute) is None
        for match in _chinese_clock_matches(text)
    )


def _observe_clock(match: re.Match[str], text: str, *, anchor: datetime | None) -> dict[str, Any] | None:
    """统一读取一种钟点词法证据，避免独立核对和群查询提取出不同的候选分钟。"""
    hour = _clock_hour(match.group("hour"))
    parts = match.groupdict()
    if han_minute := parts.get("han_minute"):
        minute = _clock_han_minute(han_minute)
    else:
        minute = {"一刻": 15, "半": 30, "三刻": 45}.get(parts.get("half") or parts.get("quarter"), int(parts.get("minute") or 0))
    if hour is None or hour > 23 or minute is None or minute > 59:
        # 近似词形如「三四点」「七点十几分」须保留原话，避免把前缀误作单一精确钟点。
        return None
    resolution = resolve_local_time(text[:match.start()], hour=hour, minute=minute, anchor=anchor)
    qualifier_match = CLOCK_QUALIFIER_PATTERN.match(text, match.end())
    return {
        "clock_text": match.group().strip(),
        "local_candidate_at": resolution.planned_at.isoformat(),
        "resolution": resolution.inference,
        "qualifier": qualifier_match.group(1) if qualifier_match else None,
    }


def _parse_stake(text: str, *, excluded_span: tuple[int, int] | None) -> tuple[dict[str, Any], tuple[int, int] | None]:
    cap_match = STAKE_CAP_PATTERN.search(text)
    if cap_match:
        return (
            {
                "stake": _clean_number(cap_match.group("base")),
                "base_stake": float(cap_match.group("base")),
                "cap_score": float(cap_match.group("cap")),
                "stake_label": f"{_clean_number(cap_match.group('base'))}-{_clean_number(cap_match.group('cap'))}",
            },
            cap_match.span(),
        )
    for match in DECIMAL_STAKE_PATTERN.finditer(text):
        if excluded_span and _spans_overlap(match.span(), excluded_span):
            continue
        if SEAT_CODE_PATTERN.fullmatch(match.group("stake")):
            continue
        value = _clean_number(match.group("stake"))
        return {"stake": value, "base_stake": float(match.group("stake")), "stake_label": value}, match.span()
    return {}, None


def _parse_smoke(text: str) -> str | None:
    if "无烟" in text or "禁烟" in text:
        return "no_smoking"
    if "烟都可" in text or "有烟无烟都" in text or "不限烟" in text or "烟不限" in text:
        return "any"
    if "有烟" in text or "可烟" in text:
        return "smoking"
    return None


def _parse_game_type(text: str) -> tuple[str | None, str | None]:
    matched = default_terminology_repository().first_match(
        text,
        categories={"game_type", "game_variant"},
    )
    if matched is not None:
        canonical = matched.term.canonical
        return (
            str(canonical.get("requested_game") or "") or None,
            str(canonical.get("game_variant") or "") or None,
        )
    return None, None


def _clean_number(value: str) -> str:
    number = float(value)
    return str(int(number)) if number.is_integer() else str(number)


def _small_number(value: str) -> int:
    chinese = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4}
    return chinese[value] if value in chinese else int(value)


def _clock_hour(value: str) -> int | None:
    """只转换单一钟点；近似范围、连写数字和无效十位留给模型理解。"""
    if value.isdigit():
        return int(value)
    digits = {"零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
    if "十" not in value:
        return digits.get(value)
    tens, ones = value.split("十", 1)
    decade = digits.get(tens) if tens else 1
    unit = digits.get(ones) if ones else 0
    if decade is None or unit is None:
        return None
    return decade * 10 + unit


def _clock_han_minute(value: str) -> int | None:
    """校验完整的汉字分钟词形，约数或不规范的连写不产生精确分钟。"""
    if not _HAN_MINUTE_VALUE.fullmatch(value):
        return None
    if value.startswith(("零", "〇")):
        return _clock_hour(value[1:]) if len(value) == 2 else 0
    minute = _clock_hour(value)
    return minute if minute is not None and minute <= 59 else None


def _seat_structure(known: int, needed: int) -> dict[str, Any]:
    if known < 1 or needed < 0 or known + needed != 4:
        return {}
    return {
        "seat_format": f"{known}7{needed}",
        "known_player_count": known,
        "needed_seats": needed,
    }


def _spans_overlap(left: tuple[int, int], right: tuple[int, int]) -> bool:
    return left[0] < right[1] and right[0] < left[1]


__all__ = ["parse_claim_item_no", "parse_explicit_need", "parse_game_post", "parse_seat_structure"]
