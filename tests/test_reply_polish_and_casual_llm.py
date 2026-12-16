"""验证豆包关闭深度思考、轻量嘴巴润色链路、独立审查兜底与闲聊独立模型配置。"""

from __future__ import annotations

import json
import os
import unittest
from unittest.mock import patch

import scripts.agent_runtime_app as app
from mahjong_agent_runtime import AgentLLMConfig, AgentRuntime
from mahjong_agent_runtime.llm import StaticAgentClient
from mahjong_agent_runtime.models import UserMessage
from mahjong_agent_runtime.stores.memory import InMemoryAgentStore
from mahjong_agent_runtime.tracing import InMemoryTraceRecorder
from mahjong_agent_runtime.visibility import CustomerVisibleProcessor
from tests.test_runtime_architecture import action_json


class ReplyPolishAndDoubaoMouthTests(unittest.TestCase):
    """覆盖豆包 thinking=disabled 协议、轻量嘴巴润色降级及审查打回不循环。"""

    def test_volcengine_doubao_payload_sends_thinking_disabled(self) -> None:
        config = AgentLLMConfig(
            api_key="test-key",
            model="doubao-seed-2-1-lite-260915",
            provider="openai_compatible",
            base_url="https://ark.cn-beijing.volces.com/api/v3",
            thinking_mode="disabled",
        )
        url, payload = config._request_payload([{"role": "user", "content": "hi"}])
        self.assertTrue(url.endswith("/chat/completions"))
        self.assertEqual(payload.get("thinking"), {"type": "disabled"})

    def test_polish_skips_short_draft_and_falls_back_on_error(self) -> None:
        trace = InMemoryTraceRecorder()
        polish_client = StaticAgentClient([
            "今晚7点0.5无烟371，打不？",
            "今晚7点272，打不？",  # 篡改短码/丢失0.5，应被确定性护栏退回原稿
        ])
        processor = CustomerVisibleProcessor(
            llm_client=StaticAgentClient([]),
            trace_recorder=trace,
            timeout_seconds=10.0,
            reply_polish_client=polish_client,
        )
        msg = UserMessage("wechaty:contact:u1", "u1", "阿明", "今晚7点有0.5无烟吗", message_id="m1")

        # 极短原稿（<=4字）直接跳过，零额外调用。
        self.assertEqual(
            processor.polish_customer_reply(message=msg, trace_id="t0", draft="okk"),
            "okk",
        )
        self.assertEqual(len(polish_client.calls), 0)

        # 正常润色去除客服腔、保留稳定时间/底注/短码并记 trace。
        polished = processor.polish_customer_reply(
            message=msg,
            trace_id="t1",
            draft="您好，今晚7点0.5无烟杭麻目前371，请问您要加入吗？",
        )
        self.assertEqual(polished, "今晚7点0.5无烟371，打不？")
        self.assertEqual(len(polish_client.calls), 1)
        self.assertTrue(any(e.step == "reply_polish_applied" for e in trace.get_trace("t1")))

        # 润色篡改/丢弃稳定数字或短码时，确定性护栏直接退回原稿。
        drifted = processor.polish_customer_reply(
            message=msg,
            trace_id="t1_drift",
            draft="您好，今晚7点0.5无烟杭麻目前371，请问您要加入吗？",
        )
        self.assertEqual(drifted, "您好，今晚7点0.5无烟杭麻目前371，请问您要加入吗？")
        self.assertTrue(
            any(
                e.step == "reply_polish_fallback" and e.content.get("reason") == "stable_numeric_token_drift"
                for e in trace.get_trace("t1_drift")
            )
        )

        # 润色客户端抛异常时静默退回原稿，绝不阻塞主流程。
        fallback = processor.polish_customer_reply(
            message=msg,
            trace_id="t2",
            draft="三点全满了，最早四点有空房",
        )
        self.assertEqual(fallback, "三点全满了，最早四点有空房")
        self.assertTrue(any(e.step == "reply_polish_fallback" for e in trace.get_trace("t2")))

    def test_runtime_polishes_once_before_review_and_skips_after_review_rejection(self) -> None:
        store = InMemoryAgentStore()
        trace = InMemoryTraceRecorder()
        main_llm = StaticAgentClient([
            action_json(
                objective_status="waiting_user",
                reply_to_user="明天三点没有空包间了，最早四点才有空房哦",
            ),
            action_json(
                objective_status="waiting_user",
                reply_to_user="三点全满，四点起有房",
            ),
        ])
        polish_llm = StaticAgentClient([
            "三点没房，最快四点",
            "SHOULD_NOT_BE_CALLED_AFTER_REJECTION",
        ])
        review_llm = StaticAgentClient([
            json.dumps(
                {
                    "approved": False,
                    "needs_human": False,
                    "reasoning_summary": "测试打回润色后回复",
                    "violations": ["semantic_fact_loss"],
                    "item_reviews": [
                        {
                            "item_id": "reply_to_user",
                            "approved": False,
                            "follow_up_commitments": [],
                            "suggested_safe_text": "三点全满，四点起有房",
                            "reasoning_summary": "缺关键房态细节",
                            "violations": ["semantic_fact_loss"],
                        }
                    ],
                },
                ensure_ascii=False,
            ),
            json.dumps(
                {
                    "approved": True,
                    "needs_human": False,
                    "reasoning_summary": "测试通过重写回复",
                    "violations": [],
                    "item_reviews": [
                        {
                            "item_id": "reply_to_user",
                            "approved": True,
                            "follow_up_commitments": [],
                            "suggested_safe_text": "三点全满，四点起有房",
                            "reasoning_summary": "放行",
                            "violations": [],
                        }
                    ],
                },
                ensure_ascii=False,
            ),
        ])
        runtime = AgentRuntime(
            store=store,
            llm_client=main_llm,
            trace_recorder=trace,
            reply_self_review_enabled=True,
            reply_self_review_client=review_llm,
            reply_polish_client=polish_llm,
        )
        msg = UserMessage(
            "wechaty:contact:u2",
            "u2",
            "阿明",
            "三点有包间吗",
            message_id="m2",
            metadata={"channel": "agent-wechat", "is_room": False},
        )
        result = runtime.handle_user_message(msg, trace_id="t_polish_loop")
        self.assertEqual(result.final_reply, "三点全满，四点起有房")
        # 首次出稿润色 1 次，被审查打回后主模型重写不再二次润色。
        self.assertEqual(len(polish_llm.calls), 1)
        self.assertEqual(len(review_llm.calls), 2)

    def test_factory_builds_independent_casual_and_polish_clients_reusing_fallback_key(self) -> None:
        env = {
            "MAHJONG_LLM_PROVIDER": "deepseek",
            "MAHJONG_LLM_BASE_URL": "https://api.deepseek.com",
            "MAHJONG_LLM_API_KEY": "ds-key",
            "MAHJONG_LLM_MODEL": "deepseek-flash",
            "MAHJONG_LLM_FALLBACK_BASE_URL": "https://ark.cn-beijing.volces.com/api/v3",
            "MAHJONG_LLM_FALLBACK_API_KEY": "ark-key",
            "MAHJONG_WECHATY_CASUAL_CHAT_LLM_PROVIDER": "openai_compatible",
            "MAHJONG_WECHATY_CASUAL_CHAT_LLM_BASE_URL": "https://ark.cn-beijing.volces.com/api/v3",
            "MAHJONG_WECHATY_CASUAL_CHAT_LLM_MODEL": "doubao-seed-2-1-lite-260915",
            "MAHJONG_REPLY_POLISH_ENABLED": "true",
            "MAHJONG_REPLY_POLISH_LLM_PROVIDER": "openai_compatible",
            "MAHJONG_REPLY_POLISH_LLM_BASE_URL": "https://ark.cn-beijing.volces.com/api/v3",
            "MAHJONG_REPLY_POLISH_LLM_MODEL": "doubao-seed-2-1-lite-260915",
        }
        with patch.dict(os.environ, env, clear=False):
            casual = app.build_wechaty_casual_chat_client()
            polish = app.build_reply_polish_client()
            self.assertIsNotNone(casual)
            self.assertIsNotNone(polish)
            assert casual is not None and polish is not None
            self.assertEqual(casual.config.api_key, "ark-key")
            self.assertEqual(casual.config.model, "doubao-seed-2-1-lite-260915")
            self.assertEqual(casual.config.thinking_mode, "disabled")
            self.assertEqual(polish.config.api_key, "ark-key")
            self.assertEqual(polish.config.response_format, "")
            self.assertEqual(polish.config.thinking_mode, "disabled")


if __name__ == "__main__":
    unittest.main()
