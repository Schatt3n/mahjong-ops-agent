"""老板引用 Agent 回复触发旁路纠偏分析的单元测试。"""

from __future__ import annotations

import json
from pathlib import Path

from mahjong_agent_runtime.domains.owner_quote_feedback import (
    analyze_and_record_owner_quote_feedback,
    extract_owner_quoted_self_reply,
)


def test_extract_owner_quoted_self_reply_matches_real_wechat_payload() -> None:
    """真实微信自消息引用本账号回复时应精准提取被引用原文，引用对方消息时跳过。"""
    self_quote_payload = {
        "sender_id": "wxid_pu0vcewm2pnr21",
        "payload": {
            "quote": {
                "direction": "outgoing",
                "embeddedText": "？你这眼神不太行啊[捂脸]",
                "senderId": "wxid_pu0vcewm2pnr21",
                "serverId": "2999838555449743600",
                "type": 1,
            }
        },
    }
    extracted = extract_owner_quoted_self_reply(self_quote_payload)
    assert extracted == {
        "quoted_text": "？你这眼神不太行啊[捂脸]",
        "quoted_server_id": "2999838555449743600",
        "quoted_sender_id": "wxid_pu0vcewm2pnr21",
    }

    incoming_quote_payload = {
        "sender_id": "wxid_pu0vcewm2pnr21",
        "payload": {
            "quote": {
                "direction": "incoming",
                "embeddedText": "不过我两个都爱[旺柴]",
                "senderId": "wxid_bhk5m4tvqcnu11",
                "serverId": "2157702782429587666",
                "type": 1,
            }
        },
    }
    assert extract_owner_quoted_self_reply(incoming_quote_payload) is None


def test_analyze_and_record_owner_quote_feedback_persists_analysis_and_handles_failure(tmp_path: Path) -> None:
    """旁路分析成功时写入结构化结论，模型异常时仍完整落盘原始纠偏记录。"""
    out_file = tmp_path / "owner-quote-corrections.jsonl"

    class _OkClient:
        def complete(self, messages, *, trace_id: str, timeout_seconds: float):
            return json.dumps(
                {
                    "issue_category": "tone_too_polite",
                    "why_unnatural": "熟人互损时回复偏客气，不够直接。",
                    "owner_preference_lesson": "熟人开玩笑互怼时直接干脆反杀，别端着。",
                    "suggested_example": {"context": "对方调侃分不清真假", "reply": "？我是你爹"},
                },
                ensure_ascii=False,
            )

    rec1 = analyze_and_record_owner_quote_feedback(
        llm_client=_OkClient(),
        conversation_id="wechaty:contact:wxid_demo",
        is_room=False,
        thread_id="wxid_demo",
        quoted_text="？你这眼神不太行啊[捂脸]",
        owner_text="我会说：？我是你爹",
        recent_context=[{"sender": "对方", "text": "我已经分不清到底是ai还是你在和我说话了[旺柴]"}],
        output_jsonl_path=out_file,
    )
    assert rec1["analysis_status"] == "analyzed"
    assert rec1["analysis"]["issue_category"] == "tone_too_polite"

    class _FailClient:
        def complete(self, messages, *, trace_id: str, timeout_seconds: float):
            raise RuntimeError("upstream timeout")

    rec2 = analyze_and_record_owner_quote_feedback(
        llm_client=_FailClient(),
        conversation_id="wechaty:room:53058355206@chatroom",
        is_room=True,
        thread_id="53058355206@chatroom",
        quoted_text="问号啥意思",
        owner_text="别瞎脑补",
        recent_context=[],
        output_jsonl_path=out_file,
    )
    assert rec2["analysis_status"] == "error:RuntimeError"
    lines = out_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["owner_feedback"] == "我会说：？我是你爹"
    assert json.loads(lines[1])["quoted_agent_reply"] == "问号啥意思"


def test_self_chat_sidecar_takeover_and_add_pack_stickers() -> None:
    """验证自聊旁路的接管群/私聊与添加商店表情包指令能准确解析并回执。"""
    from mahjong_agent_runtime.domains.owner_self_chat_sidecar import handle_owner_self_chat_command

    takeover_calls: list[tuple[str, str, bool]] = []
    sticker_calls: list[tuple[str, list[str]]] = []

    def _toggle(kind: str, query: str, enabled: bool) -> tuple[bool, str]:
        takeover_calls.append((kind, query, enabled))
        return True, f"{'已接管' if enabled else '已取消接管'}{'群' if kind == 'group' else '私聊'}「{query}」"

    def _add_stk(pack: str, caps: list[str]) -> tuple[bool, str]:
        sticker_calls.append((pack, caps))
        return True, f"已从「{pack}」入库 {len(caps) or 24} 张表情"

    kwargs = dict(
        store=None,
        llm_client=None,
        overlay_path=None,
        resolve_contact=lambda q: [],
        set_auto_send=lambda en: True,
        set_send_channel=lambda en: True,
        get_health=lambda: {},
        toggle_takeover=_toggle,
        add_pack_stickers=_add_stk,
    )

    r1 = handle_owner_self_chat_command(text="接管群 测试吹水群2.0", **kwargs)
    assert r1.action == "takeover_group_enabled"
    assert "已接管群「测试吹水群2.0」" in r1.ack_text

    r2 = handle_owner_self_chat_command(text="取消接管群 测试吹水群2.0", **kwargs)
    assert r2.action == "takeover_group_disabled"

    r3 = handle_owner_self_chat_command(text="接管和老张的聊天", **kwargs)
    assert r3.action == "takeover_direct_enabled"
    assert "已接管私聊「老张」" in r3.ack_text

    r4 = handle_owner_self_chat_command(text="停止接管 老张", **kwargs)
    assert r4.action == "takeover_auto_disabled"

    r5 = handle_owner_self_chat_command(text="添加表情 贴吧 开心 微微一笑", **kwargs)
    assert r5.action == "add_pack_stickers"

    r6 = handle_owner_self_chat_command(text="添加表情专辑 水豚噜噜", **kwargs)
    assert r6.action == "add_pack_stickers"

    assert takeover_calls == [
        ("group", "测试吹水群2.0", True),
        ("group", "测试吹水群2.0", False),
        ("direct", "老张", True),
        ("auto", "老张", False),
    ]
    assert sticker_calls == [
        ("贴吧", ["开心", "微微一笑"]),
        ("水豚噜噜", []),
    ]

