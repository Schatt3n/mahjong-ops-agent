"""验证按单个会话严格隔离的老板嘴臭互损模式开关。"""

from __future__ import annotations

from pathlib import Path

from mahjong_agent_runtime.domains.banter_mode import (
    is_conversation_banter_mode_enabled,
    parse_banter_mode_command,
    set_conversation_banter_mode,
)


def test_parse_banter_mode_commands() -> None:
    """显式开关指令精确识别，普通聊天文本返回 None。"""
    assert parse_banter_mode_command("开启脏话模式") is True
    assert parse_banter_mode_command("开启脏话模式！") is True
    assert parse_banter_mode_command("关闭脏话模式") is False
    assert parse_banter_mode_command("退出脏话模式。") is False
    assert parse_banter_mode_command("今晚打牌吗") is None


def test_banter_mode_isolated_per_conversation(tmp_path: Path) -> None:
    """在群 A 开启嘴臭模式绝不影响群 B 或私聊 C，关闭后立即清除。"""
    state_path = tmp_path / "banter-mode.json"
    conv_a = "wechaty:room:53058355206@chatroom"
    conv_b = "wechaty:room:99999999999@chatroom"
    conv_c = "wechaty:contact:wxid_customer"

    assert not is_conversation_banter_mode_enabled(state_path, conv_a)
    assert set_conversation_banter_mode(state_path, conv_a, True)
    assert is_conversation_banter_mode_enabled(state_path, conv_a)
    assert not is_conversation_banter_mode_enabled(state_path, conv_b)
    assert not is_conversation_banter_mode_enabled(state_path, conv_c)

    assert set_conversation_banter_mode(state_path, conv_a, False)
    assert not is_conversation_banter_mode_enabled(state_path, conv_a)
