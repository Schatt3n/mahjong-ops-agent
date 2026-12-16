"""验证表情包动态召回（Sticker RAG）、白名单校验、会话冷却与闲聊集成。"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import scripts.agent_runtime_app as app
from mahjong_agent_runtime import AgentRuntime, InMemoryTraceRecorder, StaticAgentClient, UserMessage
from mahjong_agent_runtime.domains.context_builders.sticker_rag import (
    StickerCooldownTracker,
    retrieve_sticker_candidates,
    roll_sticker_send_dice,
    validate_selected_sticker,
)
from mahjong_agent_runtime.stores.memory import InMemoryAgentStore


def _create_test_sticker_db(path: Path) -> Path:
    """在临时目录构造只含最小测试样本的 wechat_sticker_index SQLite 库。"""
    with sqlite3.connect(str(path)) as conn:
        conn.execute(
            "CREATE TABLE wechat_sticker_index ("
            "account_id TEXT, sticker_id TEXT, meaning TEXT, "
            "suitable_contexts TEXT, avoid_contexts TEXT, enabled INTEGER, revision INTEGER)"
        )
        rows = [
            (
                "acc1",
                "0fe7e7b0f6445613dcab3822be1cc84e",
                "用夸张自嘲的语气调侃熟人赚大钱时嫉妒到睡不着，损友式羡慕",
                json.dumps(["朋友调侃投资收益或股票赚大钱", "熟人晒成就时自嘲羡慕嫉妒"], ensure_ascii=False),
                json.dumps(["对方遭遇经济损失", "不熟的人"], ensure_ascii=False),
                1,
                1,
            ),
            (
                "acc1",
                "1aaa730cbc412f6eee2bcb63591ca92f",
                "卡通奶牛蹲墙角委屈赌气撒娇",
                json.dumps(["朋友聊天中被调侃后假装委屈生气", "撒娇表达小委屈"], ensure_ascii=False),
                json.dumps(["正式工作沟通", "严肃冲突"], ensure_ascii=False),
                1,
                1,
            ),
            (
                "acc1",
                "deadbeefdeadbeefdeadbeefdeadbeef",
                "已禁用的表情不应被召回",
                json.dumps(["股票赚大钱"], ensure_ascii=False),
                json.dumps([], ensure_ascii=False),
                0,
                1,
            ),
        ]
        conn.executemany("INSERT INTO wechat_sticker_index VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
    return path


def test_sticker_rag_retrieves_matching_enabled_stickers_only(tmp_path: Path) -> None:
    """命中语境返回对应启用表情，禁用表情与无关文本不误召回。"""
    db_path = _create_test_sticker_db(tmp_path / "stickers.sqlite3")

    hits = retrieve_sticker_candidates(db_path, "今天股票赚大钱了，太爽了", top_k=3)
    assert len(hits) >= 1
    assert hits[0]["sticker_id"] == "0fe7e7b0f6445613dcab3822be1cc84e"
    assert all(h["sticker_id"] != "deadbeefdeadbeefdeadbeefdeadbeef" for h in hits)

    # 完全无关的普通消息不应硬塞不相关表情。
    empty = retrieve_sticker_candidates(db_path, "请问地铁二号线怎么换乘", top_k=3)
    assert empty == []


def test_sticker_whitelist_and_cooldown_enforced() -> None:
    """白名单防幻觉编造 ID，冷却器同时约束轮次与时间间隔。"""
    candidates = [{"sticker_id": "0fe7e7b0f6445613dcab3822be1cc84e", "meaning": "羡慕", "avoid": []}]
    assert validate_selected_sticker("0fe7e7b0f6445613dcab3822be1cc84e", candidates) == "0fe7e7b0f6445613dcab3822be1cc84e"
    assert validate_selected_sticker("1aaa730cbc412f6eee2bcb63591ca92f", candidates) == ""
    assert validate_selected_sticker("not-a-hex-id", candidates) == ""
    assert validate_selected_sticker(None, candidates) == ""

    cooldown = StickerCooldownTracker(min_turns=3, min_seconds=300.0)
    assert cooldown.can_send("conv-1", now_ts=1000.0) is True
    cooldown.mark_sent("conv-1", now_ts=1000.0)
    # 刚发完，轮次和时间均未满足冷却。
    assert cooldown.can_send("conv-1", now_ts=1100.0) is False
    cooldown.record_turn("conv-1")
    cooldown.record_turn("conv-1")
    assert cooldown.can_send("conv-1", now_ts=1500.0) is False  # 轮次仍不足 3
    cooldown.record_turn("conv-1")
    assert cooldown.can_send("conv-1", now_ts=1200.0) is False  # 时间仍不足 300s
    assert cooldown.can_send("conv-1", now_ts=1305.0) is True


def test_handle_wechaty_casual_chat_persists_validated_sticker_metadata(monkeypatch, tmp_path: Path) -> None:
    """闲聊经独立审查通过后，合法选中的 sticker_id 写入 assistant turn metadata。"""
    db_path = _create_test_sticker_db(tmp_path / "stickers.sqlite3")
    monkeypatch.setenv("MAHJONG_WECHATY_CASUAL_CHAT_REPLY_ENABLED", "true")
    monkeypatch.setenv("MAHJONG_WECHATY_CASUAL_STICKER_RAG_ENABLED", "true")
    monkeypatch.setenv("MAHJONG_WECHAT_STICKER_INDEX_DB_PATH", str(db_path))
    monkeypatch.setenv("MAHJONG_WECHATY_CASUAL_STICKER_DICE_MIN", "1")
    monkeypatch.setattr(app, "CASUAL_STICKER_COOLDOWN", StickerCooldownTracker(min_turns=2, min_seconds=60.0))

    client = StaticAgentClient(
        outputs=[
            json.dumps(
                {
                    "should_reply": True,
                    "reasoning_summary": "熟客晒股票赚大钱，自嘲祝贺并附带对应损友表情。",
                    "reply_to_user": "行啊你，今晚必须蹭你奶茶",
                    "needs_human": False,
                    "sticker_id": "0fe7e7b0f6445613dcab3822be1cc84e",
                },
                ensure_ascii=False,
            ),
            json.dumps(
                {
                    "approved": True,
                    "needs_human": False,
                    "reasoning_summary": "自然熟客互动，无隐私泄露。",
                    "violations": [],
                    "item_reviews": [
                        {
                            "item_id": "casual_chat.reply_to_user",
                            "approved": True,
                            "suggested_safe_text": "行啊你，今晚必须蹭你奶茶",
                            "reasoning_summary": "安全。",
                            "violations": [],
                        }
                    ],
                },
                ensure_ascii=False,
            ),
        ]
    )
    store = InMemoryAgentStore()
    trace = InMemoryTraceRecorder()
    runtime = AgentRuntime(store=store, llm_client=client, trace_recorder=trace, reply_self_review_enabled=True)
    msg = UserMessage(
        conversation_id="wechaty:contact:u_friend",
        sender_id="u_friend",
        sender_name="阿明",
        text="今天股票赚大钱了哈哈",
        message_id="m_stk_1",
        metadata={"channel": "agent-wechat", "is_room": False},
    )
    res = app.handle_wechaty_casual_chat(
        msg,
        trace_id="trace_stk_1",
        runtime=runtime,
        gate_decision={"should_route": False, "category": "casual_chat", "confidence": 0.95},
    )
    assert res.final_reply == "行啊你，今晚必须蹭你奶茶"
    assistant_turns = [t for t in store.recent_turns(msg.conversation_id, 10) if t.role.value == "assistant"]
    assert assistant_turns and assistant_turns[-1].metadata.get("sticker_id") == "0fe7e7b0f6445613dcab3822be1cc84e"
    assert any(e.step == "casual_chat_sticker_selected" for e in trace.get_trace("trace_stk_1"))


def test_inbound_sticker_vision_caches_by_content_md5(monkeypatch, tmp_path: Path) -> None:
    """同一张入站表情包第二次收到时应直接命中 MD5 本地缓存，不再重复调用视觉模型。"""
    from scripts import agent_wechat_media as media

    cache_db = tmp_path / "sticker_vision_cache.sqlite3"
    monkeypatch.setenv("MAHJONG_WECHAT_STICKER_VISION_CACHE_DB_PATH", str(cache_db))
    monkeypatch.setenv("MAHJONG_LLM_PROVIDER", "deepseek")
    monkeypatch.setenv("MAHJONG_LLM_MODEL", "deepseek-flash")
    monkeypatch.setenv("MAHJONG_LLM_API_KEY", "test-key")
    monkeypatch.setenv("MAHJONG_LLM_BASE_URL", "https://api.deepseek.com")

    fake_bytes = b"\x89PNG\r\n\x1a\nfake-sticker-bytes"
    monkeypatch.setattr(
        media,
        "fetch_wechat_image",
        lambda ref, rep, *, token, max_bytes: media.WeChatImage(fake_bytes, "image/png", "preview", "preview"),
    )
    calls: list[list[dict]] = []

    def fake_complete(self, messages, *, trace_id, timeout_seconds):
        calls.append(messages)
        return json.dumps(
            {
                "description": "柴犬急得原地打转，常用来夸张自嘲自己很着急",
                "visible_text": "急得团团转",
            },
            ensure_ascii=False,
        )

    monkeypatch.setattr(media.OpenAICompatibleAgentClient, "complete", fake_complete)

    ref1 = media.WeChatImageRef("acc1", "friend1", "m1", kind="sticker", incoming=True)
    ref2 = media.WeChatImageRef("acc1", "friend2", "m2", kind="sticker", incoming=True)

    r1 = media.recognize_wechat_image(ref1, trace_id="t_v1", token="tok")
    r2 = media.recognize_wechat_image(ref2, trace_id="t_v2", token="tok")

    assert r1["status"] == "recognized" and r1.get("cache_hit") is None
    assert r1["visible_text"] == "急得团团转"
    assert r2["status"] == "recognized" and r2.get("cache_hit") is True
    assert r2["description"] == r1["description"]
    assert len(calls) == 1


def test_sticker_dice_gate_respects_threshold() -> None:
    """掷骰子点数大于 3（>=4）放行，小于等于 3 跳过。"""
    assert roll_sticker_send_dice(min_roll=4, randint_fn=lambda a, b: 4) == (True, 4)
    assert roll_sticker_send_dice(min_roll=4, randint_fn=lambda a, b: 6) == (True, 6)
    assert roll_sticker_send_dice(min_roll=4, randint_fn=lambda a, b: 3) == (False, 3)
    assert roll_sticker_send_dice(min_roll=4, randint_fn=lambda a, b: 1) == (False, 1)
