"""老板引用 Agent 回复的实时旁路纠偏分析模块。

测试期间，只要老板在私聊或群聊中亲自引用了本账号（Agent）的某条回复进行点评或示范
（例如引用「？你这眼神不太行啊[捂脸]」并回复「我会说：？我是你爹」），本模块负责：
1. 确定性识别该引用是否指向本账号发出的消息；
2. 异步调用旁路模型分析原回复为何不自然、提炼老板口吻偏好与可复用范例；
3. 将原始纠偏三元组与分析结论落盘至本机 JSONL，供后续复盘与风格迭代，不阻塞主链路。
"""

from __future__ import annotations

import json
from pathlib import Path
import threading
from typing import Any

from ..models import now
from .owner_voice_harvester import _extract_json_object


_JSONL_WRITE_LOCK = threading.Lock()

_ANALYSIS_SYSTEM_PROMPT = """你在帮麻将馆老板复盘他的微信分身 Agent 的回复质量。
老板刚才在真实微信聊天里亲自引用了 Agent 发出的某条回复，并给出了点评或示范写法。
请结合近期上下文，用极简中文分析两件事：
1. Agent 原回复哪里生硬、不合群、没接准梗或不像老板本人；
2. 提炼 1 条精炼、可复用的老板说话偏好教训（不带“AI/模型/机器人”字眼，不超过 40 字）。

只输出 JSON object：
{
  "issue_category": "tone_too_polite|missed_joke|over_formal|context_mismatch|other",
  "why_unnatural": "一句话说明原回复哪里不对味",
  "owner_preference_lesson": "一句话提炼老板的真实表达偏好（<=40字）",
  "suggested_example": {"context": "极简前情", "reply": "老板示范或更对味的回复"}
}"""


def extract_owner_quoted_self_reply(payload: dict[str, Any]) -> dict[str, str] | None:
    """从微信原生自消息载荷中提取老板引用的本账号（Agent）回复；未命中则返回 None。"""
    if not isinstance(payload, dict):
        return None
    raw = payload.get("payload") if isinstance(payload.get("payload"), dict) else {}
    quote = raw.get("quote") if isinstance(raw.get("quote"), dict) else None
    if not isinstance(quote, dict):
        return None

    own_sender_id = str(payload.get("sender_id") or "").strip()
    quote_direction = str(quote.get("direction") or "").strip().lower()
    quote_sender_id = str(quote.get("senderId") or quote.get("sender_id") or "").strip()
    is_self_reply = quote_direction == "outgoing" or (
        bool(own_sender_id) and bool(quote_sender_id) and quote_sender_id == own_sender_id
    )
    if not is_self_reply:
        return None

    quoted_text = str(
        quote.get("embeddedText") or quote.get("text") or quote.get("body") or ""
    ).strip()
    if not quoted_text:
        return None
    return {
        "quoted_text": quoted_text[:300],
        "quoted_server_id": str(quote.get("serverId") or quote.get("server_id") or "").strip(),
        "quoted_sender_id": quote_sender_id,
    }


def analyze_and_record_owner_quote_feedback(
    *,
    llm_client: Any,
    conversation_id: str,
    is_room: bool,
    thread_id: str,
    quoted_text: str,
    owner_text: str,
    recent_context: list[dict[str, str]],
    output_jsonl_path: Path,
    quoted_server_id: str = "",
    quoted_source_trace_id: str = "",
    trace_log_path: str = "",
    trace_recorder: Any = None,
    trace_id: str = "owner-quote-feedback",
) -> dict[str, Any]:
    """运行一次旁路纠偏分析并落盘 JSONL；模型不可用或超时时仍保留原始纠偏记录。"""
    record: dict[str, Any] = {
        "recorded_at": now().isoformat(),
        "trace_id": trace_id,
        "conversation_id": str(conversation_id or ""),
        "is_room": bool(is_room),
        "thread_id": str(thread_id or ""),
        "quoted_server_id": str(quoted_server_id or ""),
        "quoted_source_trace_id": str(quoted_source_trace_id or ""),
        "trace_log_path": str(trace_log_path or ""),
        "quoted_agent_reply": str(quoted_text or "").strip()[:300],
        "owner_feedback": str(owner_text or "").strip()[:300],
        "recent_context": [
            {
                "sender": str(item.get("sender") or "")[:32],
                "text": str(item.get("text") or "").strip()[:160],
            }
            for item in (recent_context or [])[-8:]
            if str(item.get("text") or "").strip()
        ],
        "analysis": None,
        "analysis_status": "skipped_no_llm",
    }

    if llm_client is not None:
        user_payload = {
            "channel_type": "group" if is_room else "private",
            "recent_context": record["recent_context"],
            "quoted_agent_reply": record["quoted_agent_reply"],
            "owner_feedback": record["owner_feedback"],
        }
        try:
            response = llm_client.complete(
                [
                    {"role": "system", "content": _ANALYSIS_SYSTEM_PROMPT},
                    {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
                ],
                trace_id=trace_id,
                timeout_seconds=20.0,
            )
            raw_content = response if isinstance(response, str) else str(getattr(response, "content", "") or "")
            parsed = _extract_json_object(raw_content)
            if isinstance(parsed, dict):
                record["analysis"] = parsed
                record["analysis_status"] = "analyzed"
            else:
                record["analysis_status"] = "parse_failed"
        except Exception as exc:
            record["analysis_status"] = f"error:{type(exc).__name__}"

    output_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with _JSONL_WRITE_LOCK:
        with output_jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    if trace_recorder is not None:
        trace_recorder.record(
            trace_id,
            "owner_quote_feedback_analyzed",
            {
                "conversation_id": record["conversation_id"],
                "is_room": record["is_room"],
                "quoted_agent_reply": record["quoted_agent_reply"],
                "owner_feedback": record["owner_feedback"],
                "analysis_status": record["analysis_status"],
                "analysis": record["analysis"],
                "output_path": str(output_jsonl_path),
            },
        )
    return record
