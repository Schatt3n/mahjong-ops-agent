"""微信自聊 / 文件传输助手（filehelper）随身项目旁路处理器。

支持老板直接在手机微信给自己或 ``filehelper`` 发消息：
1. 确定性快捷控制指令（Issue #25 移动端急停/暂停/恢复/状态查询），秒级执行；
2. 自然语言口述记熟客特征（唯一命中联系人后写入 ``customer_memory_facts``，最高权威 ``owner_confirmed``）；
3. 自然语言口述调整风格习惯（原子写入本机私有 Overlay，立即热生效）；
4. 与本项目无关的普通文件/链接/备忘静默忽略，零打扰；所有确认回执均在真实动作完成后发出，
   并带固定前缀 ``[旁路] `` 防止回声死循环。
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from ..models import now
from ..stores.customer_memory_common import VALID_MEMORY_CATEGORIES, VALID_MEMORY_TIERS
from .owner_voice_harvester import (
    _FILE_WRITE_LOCK,
    _extract_json_object,
    _is_safe_text,
    _is_writable_local_overlay,
)
from .proactive_outreach import (
    OutreachBatchManager,
    build_proactive_outreach_batch,
    execute_outreach_batch,
    format_outreach_batch_for_owner,
    parse_owner_outreach_approval,
)

SELF_CHAT_ROUTER_PROMPT_PATH = Path(__file__).resolve().parent.parent / "prompts" / "owner_self_chat_router.md"
SELF_CHAT_ACK_PREFIX = "[旁路]"

_PAUSE_AUTO_COMMANDS = frozenset({"停", "/停", "暂停", "/暂停", "暂停自动回复", "关闭自动回复", "停自动回复"})
_RESUME_AUTO_COMMANDS = frozenset({"恢复", "/恢复", "开启自动回复", "恢复自动回复", "开自动回复"})
_EMERGENCY_STOP_COMMANDS = frozenset({"全停", "急停", "/急停", "关闭发送", "总闸关"})
_STATUS_COMMANDS = frozenset({"状态", "/状态", "查状态", "在线状态"})
_OUTREACH_TRIGGER_RE = re.compile(r"^(?:/?摇人|主动问打牌|主动摇人)(?:\s+(.*))?$")
_TAKEOVER_GROUP_RE = re.compile(r"^(?:(取消|停止)接管群|接管群)\s*(.+?)\s*$")
_TAKEOVER_DIRECT_EXPLICIT_RE = re.compile(r"^(?:(取消|停止)接管(?:私聊|和)|接管(?:私聊|和))\s*(.+?)(?:的聊天)?\s*$")
_TAKEOVER_AUTO_RE = re.compile(r"^(?:(取消|停止)接管|接管)\s*(.+?)(?:的聊天)?\s*$")
_ADD_STICKER_RE = re.compile(r"^(?:添加|加|入库)(?:表情包|表情专辑|表情)\s+(.+?)\s*$")
_URL_ONLY_RE = re.compile(r"^https?://\S+$", re.IGNORECASE)


@dataclass(slots=True)
class SelfChatSidecarResult:
    """自聊旁路执行结果；仅当 ``ack_text`` 非空时才向老板自聊/filehelper 发回极简确认。"""

    action: str
    ack_text: str = ""
    post_ack_callback: Callable[[], None] | None = None


def is_owner_self_chat_thread(thread_id: str, own_username: str = "") -> bool:
    """判断目标会话是否为老板自己的随身旁路窗口（``filehelper`` 或本人微信号）。"""
    tid = str(thread_id or "").strip()
    if not tid:
        return False
    if tid == "filehelper":
        return True
    own = str(own_username or "").strip()
    return bool(own and tid == own)


def _append_owner_style_rule(overlay_path: Path | None, rule: str, *, current_time: datetime | None = None) -> bool:
    """将老板口述的风格习惯原子写入本机私有 Overlay 并记入复盘日志。"""
    cleaned = str(rule or "").strip()[:120]
    if not cleaned or not _is_safe_text(cleaned) or not _is_writable_local_overlay(overlay_path):
        return False
    assert overlay_path is not None
    ts = (current_time or now()).isoformat()
    with _FILE_WRITE_LOCK:
        overlay_path.parent.mkdir(parents=True, exist_ok=True)
        if overlay_path.is_file():
            try:
                data = json.loads(overlay_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                data = {}
        else:
            data = {}
        if not isinstance(data, dict):
            data = {}
        habits = data.get("habits") if isinstance(data.get("habits"), list) else []
        if cleaned not in habits:
            habits.insert(0, cleaned)
            data["habits"] = habits
            data["version"] = data.get("version", 3)
            tmp_path = overlay_path.with_suffix(".json.tmp")
            tmp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp_path, overlay_path)

        journal_path = overlay_path.parent / "auto-feedback-journal.jsonl"
        with open(journal_path, "a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {
                        "timestamp": ts,
                        "conversation_id": "owner_self_chat",
                        "samples_added": 0,
                        "samples": [],
                        "lessons": [{"signal": "owner_self_chat_rule", "summary": cleaned, "bad_reply": ""}],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    return True


def handle_owner_self_chat_command(
    *,
    text: str,
    store: Any,
    llm_client: Any,
    overlay_path: Path | None,
    resolve_contact: Callable[[str], list[dict[str, str]]],
    set_auto_send: Callable[[bool], bool],
    set_send_channel: Callable[[bool], bool],
    get_health: Callable[[], dict[str, Any]],
    outreach_manager: OutreachBatchManager | None = None,
    get_allowed_recipients: Callable[[], list[dict[str, str]]] | None = None,
    send_outreach_dm: Callable[[str, str, str], bool] | None = None,
    outreach_delay_range: tuple[float, float] = (2.0, 4.0),
    toggle_takeover: Callable[[str, str, bool], tuple[bool, str]] | None = None,
    add_pack_stickers: Callable[[str, list[str]], tuple[bool, str]] | None = None,
    current_time: datetime | None = None,
) -> SelfChatSidecarResult:
    """处理老板在微信自聊或 ``filehelper`` 发出的消息；无关内容静默忽略，执行成功后返回极简确认。"""
    raw = str(text or "").strip()
    if not raw or raw.startswith(SELF_CHAT_ACK_PREFIX) or _URL_ONLY_RE.match(raw):
        return SelfChatSidecarResult(action="ignored")

    # 1. 确定性秒级移动端控制指令（Issue #25）。
    if raw in _PAUSE_AUTO_COMMANDS:
        ok = bool(set_auto_send(False))
        return SelfChatSidecarResult(
            action="pause_auto_send",
            ack_text=f"{SELF_CHAT_ACK_PREFIX} 已暂停自动回复" if ok else f"{SELF_CHAT_ACK_PREFIX} 暂停失败，请检查适配器",
        )
    if raw in _RESUME_AUTO_COMMANDS:
        ok = bool(set_auto_send(True))
        return SelfChatSidecarResult(
            action="resume_auto_send",
            ack_text=f"{SELF_CHAT_ACK_PREFIX} 已恢复自动回复" if ok else f"{SELF_CHAT_ACK_PREFIX} 恢复失败，请检查适配器",
        )
    if raw in _EMERGENCY_STOP_COMMANDS:
        set_auto_send(False)
        return SelfChatSidecarResult(
            action="emergency_stop",
            ack_text=f"{SELF_CHAT_ACK_PREFIX} 已停自动回复，正在关闭全局发送总闸",
            # 先把确认回执发回给老板，再彻底切断全局发送总闸。
            post_ack_callback=lambda: set_send_channel(False),
        )
    if raw in _STATUS_COMMANDS:
        health = get_health() or {}
        auto_on = "开" if health.get("auto_send_reply") else "关"
        send_on = "开" if health.get("send_channel_enabled") else "关"
        sample_count = 0
        if overlay_path is not None and overlay_path.is_file():
            try:
                data = json.loads(overlay_path.read_text(encoding="utf-8"))
                sample_count = len(data.get("examples") or []) if isinstance(data, dict) else 0
            except (OSError, ValueError):
                sample_count = 0
        return SelfChatSidecarResult(
            action="status",
            ack_text=f"{SELF_CHAT_ACK_PREFIX} 在线 | 自动回复:{auto_on} | 总闸:{send_on} | 语料:{sample_count}条",
        )

    # 1.2 确定性接管 / 取消接管群聊或私聊（唯一命中目标后走受控权限接口，绝不盲开）。
    if callable(toggle_takeover):
        grp_match = _TAKEOVER_GROUP_RE.match(raw)
        if grp_match:
            enabled = not bool(grp_match.group(1))
            query = str(grp_match.group(2) or "").strip()
            if query:
                ok, detail = toggle_takeover("group", query, enabled)
                return SelfChatSidecarResult(
                    action="takeover_group_enabled" if (ok and enabled) else "takeover_group_disabled" if ok else "takeover_group_failed",
                    ack_text=f"{SELF_CHAT_ACK_PREFIX} {detail}",
                )
        if raw.startswith(("接管", "取消接管", "停止接管")):
            dm_match = _TAKEOVER_DIRECT_EXPLICIT_RE.match(raw)
            auto_match = None if dm_match else _TAKEOVER_AUTO_RE.match(raw)
            chosen_match = dm_match or auto_match
            target_kind = "direct" if dm_match else "auto"
            if chosen_match:
                enabled = not bool(chosen_match.group(1))
                query = str(chosen_match.group(2) or "").strip()
                if query:
                    ok, detail = toggle_takeover(target_kind, query, enabled)
                    action_prefix = "takeover_direct" if target_kind == "direct" else "takeover_auto"
                    return SelfChatSidecarResult(
                        action=f"{action_prefix}_enabled" if (ok and enabled) else f"{action_prefix}_disabled" if ok else f"{action_prefix}_failed",
                        ack_text=f"{SELF_CHAT_ACK_PREFIX} {detail}",
                    )

    # 1.3 确定性添加微信商店表情包入库（如：添加表情 贴吧 开心 微微一笑 / 添加表情专辑 水豚噜噜）。
    if callable(add_pack_stickers):
        stk_match = _ADD_STICKER_RE.match(raw)
        if stk_match:
            tokens = [tok.strip() for tok in re.split(r"[\s,，、]+", str(stk_match.group(1) or "").strip()) if tok.strip()]
            if tokens:
                pack_query = tokens[0]
                captions = [] if (len(tokens) == 1 or tokens[1:] == ["全部"]) else tokens[1:]
                ok, detail = add_pack_stickers(pack_query, captions)
                return SelfChatSidecarResult(
                    action="add_pack_stickers" if ok else "add_pack_stickers_failed",
                    ack_text=f"{SELF_CHAT_ACK_PREFIX} {detail}",
                )

    # 1.5 主动摇人触发与一键批复（仅在接入 outreach_manager 时启用）。
    if outreach_manager is not None:
        outreach_match = _OUTREACH_TRIGGER_RE.match(raw)
        if outreach_match:
            custom_hint = str(outreach_match.group(1) or "").strip()
            recipients = get_allowed_recipients() if callable(get_allowed_recipients) else None
            batch, reason = build_proactive_outreach_batch(
                store=store,
                manager=outreach_manager,
                allowed_recipients=recipients,
                custom_hint=custom_hint,
                current_time=current_time,
            )
            if batch is None:
                reason_zh = {
                    "quiet_hours": "当前为深夜免打扰时段（23:00-10:00），暂不主动摇人",
                    "no_candidates": "当前没有可发送的熟客候选名单",
                    "all_filtered_by_safety_guards": "当前熟客均在冷却期、已在局内、避嫌或备注暂不可打",
                }.get(reason, "暂无合适摇人候选")
                return SelfChatSidecarResult(action="outreach_empty", ack_text=f"{SELF_CHAT_ACK_PREFIX} {reason_zh}")
            return SelfChatSidecarResult(
                action="outreach_proposed",
                ack_text=format_outreach_batch_for_owner(batch),
            )

        pending_batch = outreach_manager.get_pending(current_time=current_time)
        if pending_batch is not None:
            approval, indices = parse_owner_outreach_approval(raw)
            if approval == "cancel":
                outreach_manager.set_pending(None)
                return SelfChatSidecarResult(action="outreach_cancelled", ack_text=f"{SELF_CHAT_ACK_PREFIX} 已取消本次摇人")
            if approval in {"send_all", "send_selected"} and callable(send_outreach_dm):
                stats = execute_outreach_batch(
                    batch=pending_batch,
                    selected_indices=indices if approval == "send_selected" else None,
                    manager=outreach_manager,
                    send_dm=send_outreach_dm,
                    min_delay_seconds=outreach_delay_range[0],
                    max_delay_seconds=outreach_delay_range[1],
                    current_time=current_time,
                )
                names = "、".join(stats["sent_names"])
                ack = (
                    f"{SELF_CHAT_ACK_PREFIX} 已主动问候 {stats['sent_count']} 人（{names}）"
                    if stats["sent_count"]
                    else f"{SELF_CHAT_ACK_PREFIX} 本次未能成功发送，请检查开关或白名单"
                )
                return SelfChatSidecarResult(action="outreach_sent", ack_text=ack)

    # 2. 自然语言项目旁路指令（仅在配置了 LLM 时执行）。
    if llm_client is None or len(raw) < 4:
        return SelfChatSidecarResult(action="ignored")

    prompt_text = SELF_CHAT_ROUTER_PROMPT_PATH.read_text(encoding="utf-8")
    response = llm_client.complete(
        [
            {"role": "system", "content": prompt_text},
            {"role": "user", "content": json.dumps({"owner_message": raw[:500]}, ensure_ascii=False)},
        ],
        trace_id="owner-self-chat-router",
        timeout_seconds=20.0,
    )
    raw_content = response if isinstance(response, str) else str(getattr(response, "content", "") or "")
    parsed = _extract_json_object(raw_content)
    if not isinstance(parsed, dict):
        return SelfChatSidecarResult(action="ignored")

    action = str(parsed.get("action") or "ignore").strip().lower()
    if action == "record_customer_memory":
        target_name = str(parsed.get("target_name") or "").strip()
        raw_facts = parsed.get("facts") if isinstance(parsed.get("facts"), list) else []
        if not target_name or not raw_facts:
            return SelfChatSidecarResult(action="ignored")
        matches = resolve_contact(target_name) or []
        if len(matches) != 1:
            hint = f"找到{len(matches)}个重名" if len(matches) > 1 else "未找到该联系人"
            return SelfChatSidecarResult(
                action="record_customer_memory_ambiguous",
                ack_text=f"{SELF_CHAT_ACK_PREFIX} 未写入：「{target_name}」{hint}",
            )
        target = matches[0]
        customer_id = str(target.get("customer_id") or "").strip()
        display_name = str(target.get("display_name") or target_name).strip()
        if not customer_id:
            return SelfChatSidecarResult(action="ignored")

        ref_time = current_time or now()
        saved_contents: list[str] = []
        for item in raw_facts[:4]:
            if not isinstance(item, dict):
                continue
            content = str(item.get("content") or "").strip()[:120]
            if len(content) < 2 or not _is_safe_text(content):
                continue
            tier = str(item.get("tier") or "episodic").strip().lower()
            if tier not in VALID_MEMORY_TIERS:
                tier = "episodic"
            category = str(item.get("category") or "background").strip().lower()
            if category not in VALID_MEMORY_CATEGORIES:
                category = "background"
            raw_days = item.get("expires_in_days")
            expires_at = (
                ref_time + timedelta(days=int(raw_days))
                if isinstance(raw_days, (int, float)) and not isinstance(raw_days, bool) and 1 <= int(raw_days) <= 365
                else None
            )
            store.add_customer_memory_fact(
                customer_id=customer_id,
                content=content,
                tier=tier,
                category=category,
                source_role="owner_confirmed",
                source_message_id="owner-self-chat",
                valid_from=ref_time.date().isoformat(),
                expires_at=expires_at,
            )
            saved_contents.append(content)
        if not saved_contents:
            return SelfChatSidecarResult(action="ignored")
        summary = "；".join(saved_contents)
        return SelfChatSidecarResult(
            action="record_customer_memory",
            ack_text=f"{SELF_CHAT_ACK_PREFIX} 已记下 {display_name}：{summary[:90]}",
        )

    if action == "record_owner_style_rule":
        rule = str(parsed.get("rule") or "").strip()
        if _append_owner_style_rule(overlay_path, rule, current_time=current_time):
            return SelfChatSidecarResult(
                action="record_owner_style_rule",
                ack_text=f"{SELF_CHAT_ACK_PREFIX} 已记下风格偏好：{rule[:70]}",
            )
        return SelfChatSidecarResult(action="ignored")

    return SelfChatSidecarResult(action="ignored")
