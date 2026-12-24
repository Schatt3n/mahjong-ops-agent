"""全自动老板语料与微信点评/用户反应沉淀旁路单元测试。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from mahjong_agent_runtime.domains.context_builders.owner_style_profile import (
    DEFAULT_OWNER_STYLE_PROFILE_PATH,
    retrieve_owner_style_examples,
)
from mahjong_agent_runtime.domains.owner_voice_harvester import (
    harvest_owner_voice_and_feedback,
    parse_harvested_feedback,
    persist_harvested_feedback,
)
from mahjong_agent_runtime.models import ConversationRole, ConversationTurn, UserMessage
from mahjong_agent_runtime.stores.memory import InMemoryAgentStore


class _StubHarvesterLLM:
    """与 AgentLLMClient.complete 真实签名一致的确定性桩模型。"""

    def __init__(self, content: str) -> None:
        self._content = content

    def complete(self, messages, *, trace_id: str, timeout_seconds: float) -> str:
        del messages, trace_id, timeout_seconds
        return self._content


class OwnerVoiceHarvesterTests(unittest.TestCase):
    """验证自动沉淀解析、安全过滤、原子写盘、热生效与防误写底座。"""

    def test_parse_blocks_sensitive_profane_and_trivial_replies(self) -> None:
        raw = json.dumps(
            {
                "samples": [
                    {
                        "signal": "owner_demo",
                        "domain": "casual",
                        "scenario": "含手机号必须拦截",
                        "customer_said": "联系我",
                        "good": "打我电话 13812345678",
                        "tags": ["闲聊"],
                    },
                    {
                        "signal": "owner_demo",
                        "domain": "casual",
                        "scenario": "纯水话拦截",
                        "customer_said": "好的",
                        "good": "嗯",
                        "tags": ["闲聊"],
                    },
                    {
                        "signal": "owner_critique",
                        "domain": "business",
                        "scenario": "老板点评回复太长",
                        "customer_said": "今晚十点半有三缺一吗",
                        "good": "十点半这会儿没现成桌，你们打啥玩法、多少底？",
                        "bad": "10:30这会儿没现成的桌哦。你们仨打啥玩法、多少底？烟呢，无烟的能打不？",
                        "tags": ["组局", "精简"],
                    },
                ],
                "lessons": [
                    {
                        "signal": "owner_critique",
                        "summary": "缺条件追问别糊成一大段，拆短句问核心项",
                        "bad_reply": "10:30这会儿没现成的桌哦……",
                    }
                ],
            },
            ensure_ascii=False,
        )
        samples, lessons = parse_harvested_feedback(raw)
        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0]["signal"], "owner_critique")
        self.assertEqual(len(lessons), 1)

    def test_never_writes_to_repo_default_base_profile(self) -> None:
        stats = persist_harvested_feedback(
            DEFAULT_OWNER_STYLE_PROFILE_PATH,
            samples=[
                {
                    "signal": "owner_demo",
                    "domain": "casual",
                    "scenario": "测试",
                    "customer_said": "吃了吗",
                    "good": "刚吃完面条",
                    "tags": ["闲聊"],
                }
            ],
            lessons=[],
        )
        self.assertEqual(stats, {"samples_added": 0, "lessons_logged": 0})

    def test_harvest_persists_atomically_preserves_manual_and_hot_reloads(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            overlay = Path(tmpdir) / "owner-replies-v1.json"
            overlay.write_text(
                json.dumps(
                    {
                        "version": 3,
                        "merge_default_base": False,
                        "examples": [
                            {
                                "domain": "casual",
                                "scenario": "人工精选样本",
                                "customer_said": "手工保留测试",
                                "good": "手工样本绝不能被滚动淘汰",
                                "tags": ["闲聊"],
                            }
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            store = InMemoryAgentStore()
            conv_id = "wechaty:contact:wxid_friend"
            store.append_user_turn(
                UserMessage(
                    conversation_id=conv_id,
                    sender_id="wxid_friend",
                    sender_name="毁风",
                    text="你这咖啡机好用不",
                    message_id="m-1",
                ),
                trace_id="t-1",
            )
            store.record_owner_reply(
                conv_id,
                customer_id="wxid_friend",
                turn=ConversationTurn(
                    role=ConversationRole.ASSISTANT,
                    content="凑合能喝，比速溶强点",
                    trace_id="t-2",
                    sender_name="老板",
                    metadata={"reply_author": "owner", "source_message_id": "m-owner-1", "delivery_status": "delivered"},
                ),
            )
            stub = _StubHarvesterLLM(
                json.dumps(
                    {
                        "samples": [
                            {
                                "signal": "owner_demo",
                                "domain": "casual",
                                "scenario": "聊咖啡机体验",
                                "customer_said": "你这咖啡机好用不",
                                "good": "凑合能喝，比速溶强点",
                                "tags": ["闲聊", "日常"],
                            }
                        ],
                        "lessons": [],
                    },
                    ensure_ascii=False,
                )
            )
            stats = harvest_owner_voice_and_feedback(
                store=store,
                llm_client=stub,
                overlay_path=overlay,
                conversation_id=conv_id,
            )
            self.assertEqual(stats["samples_added"], 1)
            # 写入后 Style RAG 立刻按 mtime 热刷新并可召回新样本。
            hits = retrieve_owner_style_examples(overlay, "咖啡机好用不", top_k=2, domain="casual")
            self.assertTrue(hits and "速溶" in hits[0]["good"])
            # 复盘日志已自动落盘。
            journal = Path(tmpdir) / "auto-feedback-journal.jsonl"
            self.assertTrue(journal.is_file())

    def test_parse_blocks_toxic_and_ungrounded_good_and_demotes_to_lessons(self) -> None:
        """模型凭空编造的客服腔/自招 AI 或老板未曾说过的 good 必须拦截并降级为 lessons，绝不入风格库。"""
        raw = json.dumps(
            {
                "samples": [
                    {
                        "signal": "user_negative_reaction",
                        "domain": "business",
                        "scenario": "客户要求转人工",
                        "customer_said": "转人工",
                        "good": "不好意思让您着急了，这就给您转接人工同事，麻烦稍等一下哈",
                        "bad": "喊啥子喊 人在",
                        "note": "不能用冲语气怼要求转人工的客户",
                        "tags": ["安抚"],
                    },
                    {
                        "signal": "owner_critique",
                        "domain": "casual",
                        "scenario": "老板只回了问号，模型自己编了自招 AI 示范",
                        "customer_said": "你用啥模型",
                        "good": "哈哈 就是个帮忙回消息打杂的AI助手",
                        "bad": "问这么细干啥，查户口嗦",
                        "note": "别反问回怼",
                        "tags": ["闲聊"],
                    },
                    {
                        "signal": "owner_critique",
                        "domain": "casual",
                        "scenario": "老板只回了问号，模型脑补了看似正常但老板没说过的话",
                        "customer_said": "今天好累",
                        "good": "辛苦啦早点休息注意身体",
                        "bad": "又咋个了 谁惹你了",
                        "note": "对方低落时语气要温和",
                        "tags": ["闲聊"],
                    },
                ],
                "lessons": [],
            },
            ensure_ascii=False,
        )
        samples, lessons = parse_harvested_feedback(raw, owner_utterances=["？"])
        self.assertEqual(samples, [])
        self.assertEqual(len(lessons), 3)
        self.assertTrue(any("转人工" in item["summary"] for item in lessons))

    def test_persist_deduplicates_auto_harvested_samples_by_bad_reply(self) -> None:
        """同一句翻车回复在滑动窗口中重复触发时，只应写入一次，不重复污染样本库。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            overlay = Path(tmpdir) / "owner-replies-v1.json"
            stats1 = persist_harvested_feedback(
                overlay,
                samples=[
                    {
                        "signal": "owner_critique",
                        "domain": "casual",
                        "scenario": "第一次入库",
                        "customer_said": "不想干了",
                        "good": "怎么了呢",
                        "bad": "又咋个了 哪个惹你了",
                        "tags": ["闲聊"],
                    }
                ],
                lessons=[],
            )
            stats2 = persist_harvested_feedback(
                overlay,
                samples=[
                    {
                        "signal": "owner_critique",
                        "domain": "casual",
                        "scenario": "滑动窗口重复入库",
                        "customer_said": "真的很烦不想干了",
                        "good": "怎么了呢，跟我说说",
                        "bad": "又咋个了，哪个惹你了！",
                        "tags": ["闲聊"],
                    }
                ],
                lessons=[],
            )
            self.assertEqual(stats1["samples_added"], 1)
            self.assertEqual(stats2["samples_added"], 0)


if __name__ == "__main__":
    unittest.main()
