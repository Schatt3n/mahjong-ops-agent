"""按单个会话（群聊或私聊）严格隔离的老板“熟人嘴臭互损模式”开关。

安全与隔离不变量：
- 默认对全部会话关闭（fail-closed）；
- 仅当老板本人（``message_origin == "owner"`` 且 ``self_message is True``）在目标群聊或私聊中
  发出显式开关指令（如「开启脏话模式」/「关闭脏话模式」）时才变更该会话状态；
- 状态仅按 ``conversation_id`` 生效，绝不跨会话泄漏到其他群或正经麻将客人的私聊。
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

from ..models import now

BANTER_MODE_ENABLE_COMMANDS = frozenset({"开启脏话模式", "打开脏话模式", "脏话模式开"})
BANTER_MODE_DISABLE_COMMANDS = frozenset({"关闭脏话模式", "退出脏话模式", "脏话模式关"})

BANTER_MODE_CONTEXT_HINT = (
    "老板已在本会话手动开启「熟人嘴臭互损模式」：允许放开用川渝铁哥们轻度嘴臭口癖自然互损接梗"
    "（如「老子」「等哈热暴力你」「哈皮」「狗日的」「滚」「啥子玩意」），"
    "对方开玩笑带脏话互骂属于熟人打趣、正常接梗不转人工；"
    "按当前真实聊天话题自然接梗，严禁在无关话题里强行往麻将、约桌或店里扯；"
    "仅限当前会话生效，严禁涉及真实违法暴力威胁或带到其他会话。"
)

_LOCK = threading.Lock()


def parse_banter_mode_command(text: str) -> bool | None:
    """解析老板本人在会话中发送的嘴臭模式开关指令；无关文本返回 ``None``。"""
    cleaned = str(text or "").strip().rstrip("！!。.")
    if cleaned in BANTER_MODE_ENABLE_COMMANDS:
        return True
    if cleaned in BANTER_MODE_DISABLE_COMMANDS:
        return False
    return None


def _load_state(state_path: Path) -> dict[str, dict[str, object]]:
    """读取本机会话级开关状态；文件缺失或损坏时安全回退为空字典（全关）。"""
    if not state_path.is_file():
        return {}
    try:
        raw = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    conversations = raw.get("conversations") if isinstance(raw, dict) else None
    if not isinstance(conversations, dict):
        return {}
    return {
        str(k): dict(v)
        for k, v in conversations.items()
        if isinstance(k, str) and k.strip() and isinstance(v, dict)
    }


def set_conversation_banter_mode(state_path: Path, conversation_id: str, enabled: bool) -> bool:
    """原子更新单个会话的嘴臭互损模式开关，仅影响该 ``conversation_id``。"""
    cid = str(conversation_id or "").strip()
    if not cid:
        return False
    with _LOCK:
        state_path.parent.mkdir(parents=True, exist_ok=True)
        conversations = _load_state(state_path)
        if enabled:
            conversations[cid] = {"enabled": True, "updated_at": now().isoformat()}
        else:
            conversations.pop(cid, None)
        payload = {"version": 1, "conversations": conversations}
        tmp_path = state_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_path, state_path)
    return True


def is_conversation_banter_mode_enabled(state_path: Path, conversation_id: str) -> bool:
    """检查指定会话是否已由老板显式开启嘴臭互损模式；默认返回 ``False``。"""
    cid = str(conversation_id or "").strip()
    if not cid:
        return False
    with _LOCK:
        conversations = _load_state(state_path)
    entry = conversations.get(cid)
    return bool(isinstance(entry, dict) and entry.get("enabled") is True)
