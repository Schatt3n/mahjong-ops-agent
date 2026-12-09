"""验证本机老板口吻档案的可选加载、静态前缀稳定性与安全降级。"""

from __future__ import annotations

import json
from pathlib import Path

from mahjong_agent_runtime.domains.context_builders.builder import (
    AgentContextBuilder,
    read_main_agent_system_contract,
)
from mahjong_agent_runtime.domains.context_builders.owner_style_profile import (
    OWNER_STYLE_PROFILE_ENV_VAR,
    render_owner_style_profile_section,
    resolve_owner_style_profile_path,
)
from mahjong_agent_runtime.domains.tools.gateway import ToolGateway
from mahjong_agent_runtime.models import UserMessage
from mahjong_agent_runtime.runtime import AgentRuntime
from mahjong_agent_runtime.stores.memory import InMemoryAgentStore


class _DummyLLMClient:
    """只用于验证构造透传的占位模型客户端。"""

    def complete(self, messages, *, timeout_seconds=None, cache_scope=None):  # pragma: no cover - 仅占位
        raise NotImplementedError


def test_resolve_owner_style_profile_path_handles_blank_and_env(monkeypatch, tmp_path: Path) -> None:
    """环境变量未配置或为空白时返回 None，配置后展开为路径。"""
    monkeypatch.delenv(OWNER_STYLE_PROFILE_ENV_VAR, raising=False)
    assert resolve_owner_style_profile_path() is None
    assert resolve_owner_style_profile_path("   ") is None

    target = tmp_path / "owner-style.json"
    monkeypatch.setenv(OWNER_STYLE_PROFILE_ENV_VAR, str(target))
    assert resolve_owner_style_profile_path() == target


def test_render_owner_style_profile_section_safe_fallback(tmp_path: Path) -> None:
    """缺失文件、损坏 JSON 或空内容时安全降级为空串，不抛异常。"""
    assert render_owner_style_profile_section(None) == ""
    assert render_owner_style_profile_section(tmp_path / "missing.json") == ""

    broken = tmp_path / "broken.json"
    broken.write_text("{not-json", encoding="utf-8")
    assert render_owner_style_profile_section(broken) == ""

    empty = tmp_path / "empty.json"
    empty.write_text(json.dumps({"version": 1, "habits": []}), encoding="utf-8")
    assert render_owner_style_profile_section(empty) == ""


def test_context_builder_injects_stable_owner_style_before_contract(tmp_path: Path) -> None:
    """配置口吻档案后，静态区块注入在系统合同之前，且保持合同解析和字节缓存稳定。"""
    profile_path = tmp_path / "owner-replies.json"
    profile_path.write_text(
        json.dumps(
            {
                "version": 2,
                "habits": ["常用“okk”“好滴”短句收尾。"],
                "tone_rules": ["因地制宜，熟客随和，新客礼貌利落。"],
                "examples": [
                    {
                        "scenario": "追问进度",
                        "good": "还没呢，还差俩。",
                        "bad": "当前仍处于待组局状态，还缺两位。",
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    store = InMemoryAgentStore()
    gateway = ToolGateway(store)
    msg = UserMessage(
        message_id="msg-1",
        conversation_id="conv-1",
        sender_id="cust-1",
        sender_name="阿明",
        text="今晚有局吗",
    )

    default_ctx = AgentContextBuilder(store, gateway).build(msg, trace_id="trace-default")
    styled_builder = AgentContextBuilder(store, gateway, owner_style_profile_path=profile_path)
    styled_ctx_1 = styled_builder.build(msg, trace_id="trace-styled-1")
    styled_ctx_2 = styled_builder.build(msg, trace_id="trace-styled-2")

    default_system = default_ctx.messages[0]["content"]
    styled_system_1 = styled_ctx_1.messages[0]["content"]
    styled_system_2 = styled_ctx_2.messages[0]["content"]

    assert "【本店老板口吻档案】" not in default_system
    assert "【本店老板口吻档案】" in styled_system_1
    assert "因地制宜" in styled_system_1
    assert "还没呢，还差俩。" in styled_system_1
    assert styled_system_1 == styled_system_2

    # 静态系统合同仍可完整解析，未破坏既有格式边界。
    contract = read_main_agent_system_contract(styled_ctx_1.messages[0])
    assert set(contract.keys()) == {"output_contract", "planning_contract", "available_tools"}


def test_agent_runtime_passes_owner_style_profile_path_to_builder(tmp_path: Path) -> None:
    """AgentRuntime 应把 owner_style_profile_path 原样透传给上下文构建器。"""
    profile_path = tmp_path / "owner-style.json"
    runtime = AgentRuntime(
        llm_client=_DummyLLMClient(),
        store=InMemoryAgentStore(),
        owner_style_profile_path=profile_path,
    )
    assert runtime.context_builder.owner_style_profile_path == profile_path
