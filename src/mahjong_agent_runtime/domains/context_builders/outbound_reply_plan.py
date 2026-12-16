"""私聊结构化出站回复规划：多气泡数组（reply_bubbles）与受控引用（quote_ref）。

本模块将「模型输出多气泡数组」和「按短索引选择私聊引用目标」的校验、投影与白名单映射
统一收口在一处，供主 Agent 与闲聊快速通道共用：
- 模型只接触极简的短索引（如 ``q1`` / ``q2``），不暴露底层微信 ``message_id`` / ``server_id``；
- 后端确定性映射回当前会话、对方发送的真实消息引用；非法或缺失时静默降级为普通发送；
- 审查改写后的最终文本若与原气泡不一致，立即失效旧气泡，确保不绕过安全审查防线。
"""

from __future__ import annotations

import re
from typing import Any

from mahjong_agent_runtime.models import ConversationRole, UserMessage

_LIST_PREFIX_RE = re.compile(r"^(?:[-*•]|\d+[.、）)])")
_SERVER_ID_RE = re.compile(r"^[1-9][0-9]*$")
_MAX_BUBBLES = 3
_MAX_BUBBLE_CHARS = 60
_MAX_QUOTE_TEXT_CHARS = 80


def is_private_conversation(message: UserMessage) -> bool:
    """判断当前消息是否属于私聊会话（群聊不启用多气泡与自动引用）。"""
    metadata = message.metadata if isinstance(message.metadata, dict) else {}
    if bool(metadata.get("is_room")):
        return False
    return not str(message.conversation_id or "").startswith(("group:", "wechaty:room:"))


def extract_native_message_ref(
    raw_observation: dict[str, Any] | None,
    *,
    fallback_message_id: str = "",
) -> dict[str, str] | None:
    """从原生入站观测中提取可安全用于微信引用的 ``{message_id, server_id}``。"""
    obs = raw_observation if isinstance(raw_observation, dict) else {}
    message_id = str(obs.get("message_id") or fallback_message_id or "").strip()
    raw_server_id = obs.get("server_id")
    server_id = str(raw_server_id).strip() if raw_server_id is not None else ""
    if not message_id or len(message_id) > 512 or not _SERVER_ID_RE.fullmatch(server_id):
        return None
    return {"message_id": message_id, "server_id": server_id}


def normalize_reply_bubbles(
    raw_bubbles: Any,
    *,
    max_bubbles: int = _MAX_BUBBLES,
    max_bubble_chars: int = _MAX_BUBBLE_CHARS,
) -> list[str]:
    """校验并规范化模型输出的多气泡数组；仅当包含 2~3 条非清单短句时返回列表。"""
    if not isinstance(raw_bubbles, list):
        return []
    cleaned: list[str] = []
    for item in raw_bubbles:
        if not isinstance(item, str):
            return []
        text = item.strip()
        if not text:
            continue
        cleaned.append(text)
    if len(cleaned) < 2 or len(cleaned) > max_bubbles:
        return []
    # 清单型内容或单条过长段落不拆散，避免破坏阅读结构。
    if any(_LIST_PREFIX_RE.match(item) or len(item) > max_bubble_chars for item in cleaned):
        return []
    return cleaned


def compose_reply_text(reply_to_user: str, raw_bubbles: Any) -> tuple[str, list[str]]:
    """统一合并模型输出的 ``reply_to_user`` 与 ``reply_bubbles``。

    - 若模型填了合法的 ``reply_bubbles``（2~3 条短句），以气泡拼合文本作为完整审查文本；
    - 若 ``reply_bubbles`` 仅含 1 条且 ``reply_to_user`` 为空，则回填该条作为单气泡文本；
    - 其余场景保持 ``reply_to_user`` 原样单气泡。
    """
    text = str(reply_to_user or "").strip()
    bubbles = normalize_reply_bubbles(raw_bubbles)
    if bubbles:
        return "\n".join(bubbles), bubbles
    if not text and isinstance(raw_bubbles, list):
        single = [item.strip() for item in raw_bubbles if isinstance(item, str) and item.strip()]
        if single:
            return "\n".join(single), []
    return text, []


def reconcile_approved_bubbles(
    approved_text: str,
    candidate_bubbles: list[str],
    *,
    allow_multi_bubble: bool = True,
) -> list[str]:
    """在安全审查与确定性过滤后核对气泡数组，防止改写后泄露旧气泡。"""
    if not allow_multi_bubble or not candidate_bubbles:
        return []
    normalized = normalize_reply_bubbles(candidate_bubbles)
    if not normalized:
        return []
    if str(approved_text or "").strip() != "\n".join(normalized):
        return []
    return normalized


def _compact_quote_preview(text: str) -> str:
    """将待引用消息压缩为单行短预览，控制动态上下文 token 开销。"""
    compact = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(compact) <= _MAX_QUOTE_TEXT_CHARS:
        return compact
    return compact[: _MAX_QUOTE_TEXT_CHARS - 1] + "…"


def _extract_turn_quote_refs(metadata: dict[str, Any] | None, fallback_text: str) -> list[tuple[dict[str, str], str]]:
    """从单条历史轮次或聚合批次 metadata 中提取一个或多个原生消息引用及对应文本。"""
    meta = metadata if isinstance(metadata, dict) else {}
    extracted: list[tuple[dict[str, str], str]] = []
    # 聚合批次（input_window）里每条碎片可能各自带有独立 native_message_ref。
    window = meta.get("input_window")
    if isinstance(window, dict) and isinstance(window.get("native_message_refs"), list):
        for item in window["native_message_refs"]:
            if not isinstance(item, dict):
                continue
            ref = extract_native_message_ref(item)
            preview = _compact_quote_preview(str(item.get("text") or ""))
            if ref and preview:
                extracted.append((ref, preview))
        if extracted:
            return extracted
    ref = extract_native_message_ref(meta.get("native_message_ref"))
    preview = _compact_quote_preview(fallback_text)
    if ref and preview:
        extracted.append((ref, preview))
    return extracted


def build_reply_quote_candidates(
    store: Any,
    message: UserMessage,
    *,
    max_candidates: int = 5,
    recent_turn_limit: int = 20,
) -> tuple[list[dict[str, str]], dict[str, dict[str, str]]]:
    """为私聊动态上下文构造最近可引用的对方消息短索引及后端白名单映射。

    返回 ``(candidates_for_model, ref_map_for_backend)``：
    - 仅收录当前私聊会话中对方发送、非本人、具备合法 ``{message_id, server_id}`` 的消息；
    - 按时间正序编号为 ``q1`` .. ``qN``（最新消息在最后），便于模型结合对话顺序判断是否需要引用。
    """
    if not is_private_conversation(message) or max_candidates <= 0:
        return [], {}
    collected: list[tuple[dict[str, str], str]] = []
    seen_server_ids: set[str] = set()

    def _add(ref: dict[str, str], preview: str) -> None:
        sid = ref["server_id"]
        if sid in seen_server_ids:
            return
        seen_server_ids.add(sid)
        collected.append((ref, preview))

    # 先从已持久化历史轮次按时间顺序收集对方发言。
    recent_turns = store.recent_turns(message.conversation_id, limit=recent_turn_limit) if store is not None else []
    for turn in recent_turns:
        if getattr(turn, "role", None) != ConversationRole.USER:
            continue
        meta = turn.metadata if isinstance(getattr(turn, "metadata", None), dict) else {}
        if meta.get("self_message") is True or meta.get("owner_message") is True:
            continue
        for ref, preview in _extract_turn_quote_refs(meta, str(getattr(turn, "content", "") or "")):
            _add(ref, preview)

    # 再补上当前尚未落库或刚聚合的消息碎片，避免当前轮多条连发无法被引用。
    current_meta = message.metadata if isinstance(message.metadata, dict) else {}
    if current_meta.get("self_message") is not True:
        for ref, preview in _extract_turn_quote_refs(current_meta, str(message.text or "")):
            _add(ref, preview)

    if not collected:
        return [], {}
    tail = collected[-max_candidates:]
    candidates: list[dict[str, str]] = []
    ref_map: dict[str, dict[str, str]] = {}
    for idx, (ref, preview) in enumerate(tail, start=1):
        short_ref = f"q{idx}"
        candidates.append({"ref": short_ref, "text": preview})
        ref_map[short_ref] = dict(ref)
    return candidates, ref_map


def resolve_selected_quote(
    quote_ref: Any,
    ref_map: dict[str, dict[str, str]] | None,
) -> dict[str, str] | None:
    """按本轮白名单映射解析模型选择的 ``quote_ref``；未选择或不在白名单时返回 ``None``。"""
    if not isinstance(quote_ref, str) or not ref_map:
        return None
    key = quote_ref.strip()
    if not key:
        return None
    target = ref_map.get(key)
    if not isinstance(target, dict):
        return None
    return extract_native_message_ref(target)
