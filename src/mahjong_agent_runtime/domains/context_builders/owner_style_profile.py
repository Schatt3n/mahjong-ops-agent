"""为主 Agent 和微信闲聊装配稳定的互动原则与可选门店口吻档案。

职责边界：
- 两个生成入口共享表达方式，各自保留原有的任务和输出合同；
- 明确声明该段落只影响表达风格，不改变任何业务事实、权限、隐私或工具合同；
- 可选档案缺失、为空或格式异常时只使用通用互动原则。
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

OWNER_STYLE_PROFILE_ENV_VAR = "MAHJONG_WECHAT_OWNER_STYLE_PROFILE_PATH"
_INTERACTION_PATH = Path(__file__).resolve().parents[2] / "prompts" / "owner_interaction.md"

_MAX_HABITS = 12
_MAX_TONE_RULES = 8
_MAX_EXAMPLES = 10
_MAX_ITEM_CHARS = 240

# 仅按路径与文件元信息缓存渲染结果，避免同进程重复解析并保证 Prompt Cache 字节稳定。
_RENDER_CACHE: dict[tuple[str, int, int], str] = {}


def resolve_owner_style_profile_path(env_value: str | None = None) -> Path | None:
    """从显式参数或环境变量解析老板口吻档案路径；未配置时返回 ``None``。"""
    raw = os.getenv(OWNER_STYLE_PROFILE_ENV_VAR, "") if env_value is None else env_value
    cleaned = str(raw or "").strip()
    if not cleaned:
        return None
    return Path(cleaned).expanduser()


def _clean_text(value: Any, *, limit: int = _MAX_ITEM_CHARS) -> str:
    """规范化单条配置文本，剔除首尾空白并限制长度以防提示词膨胀。"""
    if not isinstance(value, str):
        return ""
    compact = " ".join(value.strip().split())
    if not compact:
        return ""
    return compact[:limit]


def _render_profile_dict(data: dict[str, Any]) -> str:
    """把合法的口吻档案字典渲染为静态文本区块；无有效条目时返回空串。"""
    raw_habits = data.get("habits")
    habits = [
        cleaned
        for item in (raw_habits if isinstance(raw_habits, list) else [])
        if (cleaned := _clean_text(item))
    ][:_MAX_HABITS]

    raw_tone_rules = data.get("tone_rules")
    tone_rules = [
        cleaned
        for item in (raw_tone_rules if isinstance(raw_tone_rules, list) else [])
        if (cleaned := _clean_text(item))
    ][:_MAX_TONE_RULES]

    raw_examples = data.get("examples")
    examples: list[str] = []
    if isinstance(raw_examples, list):
        for entry in raw_examples[:_MAX_EXAMPLES]:
            if not isinstance(entry, dict):
                continue
            scenario = _clean_text(entry.get("scenario"), limit=80)
            good = _clean_text(entry.get("good"), limit=160)
            bad = _clean_text(entry.get("bad"), limit=160)
            if not good:
                continue
            parts: list[str] = []
            if scenario:
                parts.append(f"场景「{scenario}」")
            parts.append(f"自然说法：{good}")
            if bad:
                parts.append(f"避免：{bad}")
            examples.append("；".join(parts))

    if not habits and not tone_rules and not examples:
        return ""

    lines = [
        "\n\n【本店老板口吻档案】",
        "以下习惯与样例仅用于学习本门店平时微信聊天的底色、短句节奏与亲近感，务必因地制宜：结合当前顾客的熟络度、对方来话语气和当下话题灵活调整分寸，不要对所有人都生搬硬套同一种口吻；绝不能改变业务事实、权限边界、隐私限制或工具回执，也切勿把样例中的时间、人数、玩法、档位或昵称带入当前对话。",
    ]
    if habits:
        lines.append("常用表达习惯：")
        for item in habits:
            lines.append(f"- {item}")
    if tone_rules:
        lines.append("对象与话题风格切换：")
        for item in tone_rules:
            lines.append(f"- {item}")
    if examples:
        lines.append("口吻对照参考（仅学语气，不抄事实）：")
        for item in examples:
            lines.append(f"- {item}")
    return "\n".join(lines)


def render_owner_style_profile_section(path: Path | None) -> str:
    """读取本机口吻档案并渲染为可附加到系统提示词末尾的静态参考段。

    当路径未设置、文件不存在、JSON 非法或缺少有效内容时返回空串，确保运行时安全降级。
    """
    if path is None:
        return ""
    try:
        resolved = path.expanduser()
        stat_result = resolved.stat()
    except OSError:
        return ""
    if not resolved.is_file():
        return ""
    cache_key = (str(resolved), stat_result.st_mtime_ns, stat_result.st_size)
    cached = _RENDER_CACHE.get(cache_key)
    if cached is not None:
        return cached
    try:
        payload = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return ""
    rendered = _render_profile_dict(payload) if isinstance(payload, dict) else ""
    if len(_RENDER_CACHE) > 32:
        _RENDER_CACHE.clear()
    _RENDER_CACHE[cache_key] = rendered
    return rendered


def owner_system_prompt(prompt_path: Path, profile_path: Path | None) -> str:
    """只拼接静态文本以复用前缀缓存，来话、关系和实时处境由各入口的动态消息提供。"""
    task = prompt_path.read_text(encoding="utf-8")
    interaction = _INTERACTION_PATH.read_text(encoding="utf-8").strip()
    return f"{task}\n\n{interaction}" + render_owner_style_profile_section(profile_path)


__all__ = [
    "OWNER_STYLE_PROFILE_ENV_VAR",
    "owner_system_prompt",
    "render_owner_style_profile_section",
    "resolve_owner_style_profile_path",
]
