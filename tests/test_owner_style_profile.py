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


def test_dynamic_style_rag_retrieves_relevant_examples_without_bloating_system_prompt(tmp_path: Path) -> None:
    """大样本库时系统提示词仅保留少量静态底色样例，每轮按来话动态召回最相关 Top-K 进动态上下文。"""
    from mahjong_agent_runtime.domains.context_builders.owner_style_profile import retrieve_owner_style_examples

    examples = [
        {
            "scenario": "满房改时间",
            "customer_said": "明天下午三点有空包间吗",
            "good": "三点没有房间诶，最快四点",
            "bad": "您好，明天下午三点已全部约满。",
            "tags": ["满房", "包间", "改时间"],
        },
        {
            "scenario": "熟客吐槽加班",
            "customer_said": "今晚加班到十点打不了了",
            "good": "不上了，上班哪有打牌爽",
            "tags": ["加班", "闲聊", "吐槽"],
        },
        {
            "scenario": "熟客调侃请喝奶茶",
            "customer_said": "请我喝杯霸王茶姬呗",
            "good": "喝！必须喝！我给你拿纯牛奶兑点东方树叶",
            "tags": ["奶茶", "互损", "闲聊"],
        },
        {
            "scenario": "查局现成371",
            "customer_said": "今晚有0.5无烟杭麻吗",
            "good": "刚好有一个，打吗？",
            "tags": ["查局", "371", "无烟"],
        },
        # 追加 20 条不同场景验证大库不膨胀 system prompt 且召回精准。
        *[
            {
                "scenario": f"其他日常场景{i}",
                "customer_said": f"随便聊聊天气和吃啥{i}",
                "good": f"随口接一句{i}",
                "tags": [f"杂项{i}"],
            }
            for i in range(20)
        ],
    ]
    profile_path = tmp_path / "large-style-library.json"
    profile_path.write_text(
        json.dumps({"version": 3, "merge_default_base": False, "habits": ["短句直出"], "examples": examples}, ensure_ascii=False),
        encoding="utf-8",
    )

    # 静态系统提示词只包含前 4 条底色样例，不会把第 5~24 条塞进 system 破坏缓存大小。
    static_section = render_owner_style_profile_section(profile_path)
    assert "三点没有房间诶，最快四点" in static_section
    assert "随口接一句15" not in static_section

    # 按来话动态召回：问奶茶应优先命中奶茶样本；问满房应优先命中满房样本。
    tea_hits = retrieve_owner_style_examples(profile_path, "今天这么赚请我喝奶茶呗", top_k=2)
    assert tea_hits and "东方树叶" in tea_hits[0]["good"]

    room_hits = retrieve_owner_style_examples(profile_path, "三点还有空包间吗", top_k=2)
    assert room_hits and "最快四点" in room_hits[0]["good"]

    # 主上下文构建器把动态召回写入 user 动态载荷，不污染 system 静态缓存。
    store = InMemoryAgentStore()
    gateway = ToolGateway(store)
    builder = AgentContextBuilder(store, gateway, owner_style_profile_path=profile_path)
    ctx_a = builder.build(UserMessage("conv-a", "u1", "阿明", "三点还有空包间吗", message_id="m1"), trace_id="ta")
    ctx_b = builder.build(UserMessage("conv-b", "u2", "老王", "请我喝奶茶呗", message_id="m2"), trace_id="tb")
    assert ctx_a.messages[0]["content"] == ctx_b.messages[0]["content"]
    assert "最快四点" in ctx_a.payload["owner_style_references"][0]["good"]
    assert "东方树叶" in ctx_b.payload["owner_style_references"][0]["good"]


def test_default_base_profile_loads_out_of_box_and_merges_with_local_overlay(monkeypatch, tmp_path: Path) -> None:
    """未配置个人档案时可回退仓库通用麻将话术底座；配置本机档案时本机风格优先叠加在底座之上。"""
    from mahjong_agent_runtime.domains.context_builders.owner_style_profile import (
        DEFAULT_OWNER_STYLE_PROFILE_PATH,
        retrieve_owner_style_examples,
    )

    monkeypatch.delenv(OWNER_STYLE_PROFILE_ENV_VAR, raising=False)
    resolved_default = resolve_owner_style_profile_path(fallback_to_default=True)
    assert resolved_default == DEFAULT_OWNER_STYLE_PROFILE_PATH
    base_hits = retrieve_owner_style_examples(resolved_default, "五毛的还有吗", top_k=2)
    assert base_hits and "一块" in base_hits[0]["good"]

    overlay = tmp_path / "local-overlay.json"
    overlay.write_text(
        json.dumps(
            {
                "version": 3,
                "habits": ["本机专属川味口癖：常用没得、看哈。"],
                "examples": [
                    {
                        "scenario": "满房但后续有空房",
                        "customer_said": "明天下午三点有空包间吗",
                        "good": "三点没有房间诶，最快四点",
                        "tags": ["满房", "包间"],
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    merged_static = render_owner_style_profile_section(overlay)
    assert "本机专属川味口癖" in merged_static
    assert "三点没有房间诶，最快四点" in merged_static
    # 本机未覆盖的通用麻将场景（如换档问局）仍能从仓库底座动态召回。
    merged_hits = retrieve_owner_style_examples(overlay, "五毛的还有吗", top_k=2)
    assert merged_hits and "一块" in merged_hits[0]["good"]


def test_casual_style_mode_filters_mahjong_noise_and_supports_persona_dimensions(tmp_path: Path) -> None:
    """闲聊模式应过滤麻将组局噪音、渲染多维性格底色，并仅在纯日常池内召回。"""
    from mahjong_agent_runtime.domains.context_builders.owner_style_profile import (
        render_owner_style_profile_section,
        retrieve_owner_style_examples,
    )

    profile = tmp_path / "casual-persona.json"
    profile.write_text(
        json.dumps(
            {
                "version": 3,
                "persona_dimensions": [
                    {"trait": "探索欲与好奇心", "guidance": "遇到不懂的新鲜事会自然好奇追问咋赚钱。"},
                    {"trait": "幽默与接梗快", "guidance": "讲段子从生活里随手取材，不硬编麻将梗。"},
                ],
                "habits": [
                    "查到三缺一直接报缺口。",
                    "微信聊天简短自然。",
                ],
                "examples": [
                    {
                        "scenario": "熟客查局",
                        "customer_said": "今晚七点有三缺一吗",
                        "good": "有，七点三缺一，来吗？",
                        "tags": ["查局", "三缺一"],
                    },
                    {
                        "scenario": "朋友怀疑是不是AI",
                        "customer_said": "不是，到底是不是ai啊",
                        "good": "？我不是人难道是鬼啊[捂脸]",
                        "tags": ["闲聊", "怀疑AI"],
                    },
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    casual_section = render_owner_style_profile_section(profile, style_mode="casual")
    assert "探索欲与好奇心" in casual_section
    assert "幽默与接梗快" in casual_section
    assert "三缺一" not in casual_section
    assert "凑一桌" not in casual_section

    casual_hits = retrieve_owner_style_examples(profile, "不是，到底是不是ai啊", top_k=4, domain="casual")
    assert casual_hits
    assert "鬼啊" in casual_hits[0]["good"]
    assert all("三缺一" not in item["good"] and "邀约" not in item.get("scenario", "") for item in casual_hits)
