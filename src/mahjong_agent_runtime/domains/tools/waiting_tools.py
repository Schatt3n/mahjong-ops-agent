"""实现工具域中的候补tools能力，供可信工具网关调用。

"""

from __future__ import annotations

from datetime import datetime, time
from typing import Any

from ...models import (
    DEFAULT_TZ,
    StateTransition,
    ToolCall,
    ToolResult,
    WaitingDemand,
    WaitingDemandStatus,
    new_id,
    now,
)
from ...stores import AgentStore
from ..game_domain import current_game_query_start_range, normalize_requirement


def register_waiting_demand(
    store: AgentStore,
    call: ToolCall,
    trace_id: str,
    conversation_id: str,
    sender_id: str,
    sender_name: str,
) -> ToolResult:
    """保存已由模型解释的候补条件；区间原样落库，不在登记时强选单一底注。"""

    stamp = now()
    opening = current_game_query_start_range(call.arguments)
    expires_at = _expiry_from_arguments(call.arguments, stamp=stamp, opening_end=opening[1] if opening else None)
    if opening and not stamp < expires_at <= opening[1]:
        return ToolResult(name=call.name, called=False, allowed=False,
            error="候补截止必须在当前时间之后，且不晚于可接受的最晚开场。")
    normalized = normalize_requirement({key: call.arguments[key] for key in ("stake", "stake_range", "cap_score") if key in call.arguments})
    demand = WaitingDemand(
        demand_id=new_id("waiting"),
        conversation_id=conversation_id,
        sender_id=sender_id,
        sender_name=sender_name,
        demand={
            **normalized,
            "smoke_preference": _normalize_smoke(call.arguments.get("smoke_preference")),
            "time_preference": str(call.arguments.get("time_preference") or ""),
            **({"start_time_range": {"start_at": opening[0].isoformat(), "end_at": opening[1].isoformat()}}
               if opening else {}),
            "extra_constraints": [
                str(item).strip()
                for item in call.arguments.get("extra_constraints") or []
                if str(item).strip()
            ],
            "source_channel": _channel_from_conversation(conversation_id),
            "game_type": call.arguments.get("game_type"),
            "game_variant": call.arguments.get("game_variant"),
            "match_remaining_seats": call.arguments.get("match_remaining_seats"),
            **{key: call.arguments[key] for key in ("preferred_duration_hours", "excluded_game_id")
               if key in call.arguments},
        },
        created_at=stamp,
        expires_at=expires_at,
    )
    store.insert_waiting_demand(demand)
    transition = StateTransition(
        "waiting_demand",
        demand.demand_id,
        None,
        demand.status.value,
        "register_waiting_demand",
        trace_id,
    )
    return ToolResult(
        name=call.name,
        called=True,
        allowed=True,
        result={
            "waiting_demand": demand.to_dict(),
            "instruction": (
                "需求已登记。匹配时会生成通知待发稿，实际送达及客户确认要另有回执。"
            ),
        },
        state_transitions=[transition],
    )


def cancel_waiting_demand(
    store: AgentStore,
    call: ToolCall,
    trace_id: str,
    conversation_id: str,
    sender_id: str,
    sender_name: str,
) -> ToolResult:
    """取消候补需求，同步终止后续不应再执行的动作。

"""

    del sender_name
    cancelled = store.cancel_waiting_demands(
        conversation_id=conversation_id,
        sender_id=sender_id,
        demand_id=str(call.arguments.get("demand_id") or "") or None,
    )
    transitions = [
        StateTransition(
            "waiting_demand",
            item.demand_id,
            WaitingDemandStatus.ACTIVE.value,
            WaitingDemandStatus.CANCELLED.value,
            str(call.arguments.get("reason") or "cancel_waiting_demand"),
            trace_id,
        )
        for item in cancelled
    ]
    return ToolResult(
        name=call.name,
        called=True,
        allowed=True,
        result={
            "cancelled_demands": [item.to_dict() for item in cancelled],
            "cancelled_count": len(cancelled),
        },
        state_transitions=transitions,
    )


def _expiry_from_arguments(arguments: dict[str, Any], *, stamp: datetime, opening_end: datetime | None) -> datetime:
    """有确认的开场窗口时按末端到期，仍接受更早的明确通知截止。"""
    raw = str(arguments.get("expires_at") or "").strip()
    if raw:
        parsed = datetime.fromisoformat(raw)
        if opening_end is not None and parsed.utcoffset() is None:
            raise ValueError("已知开场区间的候补截止须使用带时区的时间。")
        return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=DEFAULT_TZ)
    if opening_end is not None:
        return opening_end
    return datetime.combine(stamp.date(), time(23, 59, 59), tzinfo=DEFAULT_TZ)


def _normalize_smoke(value: object) -> str:
    text = str(value or "").strip().lower()
    aliases = {
        "无烟": "no_smoking",
        "no_smoke": "no_smoking",
        "no_smoking": "no_smoking",
        "烟": "smoking",
        "有烟": "smoking",
        "smoking": "smoking",
        "不限": "any",
        "都可": "any",
        "any": "any",
    }
    return aliases.get(text, text)


def _channel_from_conversation(conversation_id: str) -> str:
    prefix = str(conversation_id or "").partition(":")[0].lower()
    return prefix if prefix in {"wechaty", "weixin", "wechat", "douyin", "xiaohongshu"} else "internal"


__all__ = ["cancel_waiting_demand", "register_waiting_demand"]
