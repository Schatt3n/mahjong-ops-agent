"""熟客长期记忆框架单元测试：FTS5 本地检索、Memory/SQLite 双 Store、异步抽取合并与双通道注入。"""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

from mahjong_agent_runtime.domains.memory_consolidation import (
    apply_consolidation_operations,
    consolidate_customer_memory,
    parse_consolidation_operations,
)
from mahjong_agent_runtime.models import ConversationRole, ConversationTurn, CustomerProfile, UserMessage, now
from mahjong_agent_runtime.retrieval import LocalSearchDocument, rank_documents_fts5
from mahjong_agent_runtime.stores.memory import InMemoryAgentStore
from mahjong_agent_runtime.stores.sqlite import SQLiteAgentStore


class _StubLLMClient:
    """确定性桩模型客户端，与 AgentLLMClient.complete 真实签名严格对齐。"""

    def __init__(self, content: str) -> None:
        self._content = content
        self.calls: list[list[dict]] = []

    def complete(self, messages, *, trace_id: str, timeout_seconds: float) -> str:
        del trace_id, timeout_seconds
        self.calls.append(messages)
        return self._content


class LocalFtsSearchTests(unittest.TestCase):
    """验证基于内置 SQLite FTS5 的统一中文轻量检索模块。"""

    def test_fts5_chinese_bm25_and_authority_ranking(self) -> None:
        docs = [
            LocalSearchDocument(doc_id="d1", text="只打无烟杭麻，平时喝冰可乐", tags="preference", weight=1.0),
            LocalSearchDocument(doc_id="d2", text="12月下旬去上海出差，期间晚上不打牌", tags="status", weight=1.0),
            LocalSearchDocument(doc_id="d3", text="老板亲口确认这个表情包是自己做的", tags="owner_statement", weight=1.35),
        ]
        hits = rank_documents_fts5("你去上海出差回来了吗", docs, top_k=2)
        self.assertTrue(hits)
        self.assertEqual(hits[0].doc_id, "d2")

        # 特殊标点与注入符号不应触发 FTS5 OperationalError。
        safe_hits = rank_documents_fts5('NOT OR "()*^:上海出差???', docs, top_k=2)
        self.assertEqual(safe_hits[0].doc_id, "d2")


class CustomerMemoryDualStoreTests(unittest.TestCase):
    """在 InMemoryAgentStore 与 SQLiteAgentStore 上执行完全一致的行为与隔离验证。"""

    def _run_dual_store_assertions(self, store) -> None:
        base_time = now()
        # 1. 添加核心偏好 + 临时近况 + 老板亲口确认口径。
        f_core = store.add_customer_memory_fact(
            customer_id="wxid_alice",
            content="只打无烟杭麻，常打0.5/1块",
            tier="core",
            category="preference",
            source_role="customer",
        )
        f_trip = store.add_customer_memory_fact(
            customer_id="wxid_alice",
            content="12月下旬去上海出差，期间晚上不打牌",
            tier="episodic",
            category="status",
            source_role="customer",
            expires_at=base_time + timedelta(days=10),
        )
        store.add_customer_memory_fact(
            customer_id="wxid_alice",
            content="老板亲口确认周六晚上给留大包间",
            tier="episodic",
            category="owner_statement",
            source_role="owner_confirmed",
            expires_at=base_time + timedelta(days=5),
        )
        # 另一个客户的记忆绝不能串入 alice。
        store.add_customer_memory_fact(
            customer_id="wxid_bob",
            content="Bob 的私密备注：只打2块川麻",
            tier="core",
            category="preference",
            source_role="customer",
        )

        # 2. 分层召回 + 跨客户严格隔离。
        ctx = store.customer_memory_context("wxid_alice", query="上海出差回来没", current_time=base_time)
        self.assertEqual([item["fact_id"] for item in ctx["core_facts"]], [f_core.fact_id])
        self.assertTrue(any("上海出差" in item["content"] for item in ctx["recalled_facts"]))
        all_text = json.dumps(ctx, ensure_ascii=False)
        self.assertNotIn("Bob", all_text)
        self.assertNotIn("川麻", all_text)

        # 3. UPDATE / supersede 覆盖旧事实，旧事实不再出现在活跃上下文中。
        replaced = store.supersede_customer_memory_fact(
            customer_id="wxid_alice",
            old_fact_id=f_trip.fact_id,
            new_content="已经从上海出差回到杭州，随时能约牌",
            tier="episodic",
            category="status",
            source_role="customer",
            expires_at=base_time + timedelta(days=7),
        )
        ctx_after = store.customer_memory_context("wxid_alice", query="上海出差回来没", current_time=base_time)
        recalled_ids = [item["fact_id"] for item in ctx_after["recalled_facts"]]
        self.assertIn(replaced.fact_id, recalled_ids)
        self.assertNotIn(f_trip.fact_id, recalled_ids)

        # 4. TTL 过期后自动失效，不污染未来对话。
        future_time = base_time + timedelta(days=30)
        expired_count = store.expire_stale_customer_memory_facts(current_time=future_time)
        self.assertGreaterEqual(expired_count, 1)
        ctx_future = store.customer_memory_context("wxid_alice", query="上海出差", current_time=future_time)
        self.assertEqual(ctx_future["recalled_facts"], [])
        # 长期无过期的 core 偏好依然稳固保留。
        self.assertEqual(len(ctx_future["core_facts"]), 1)

    def test_memory_store(self) -> None:
        self._run_dual_store_assertions(InMemoryAgentStore())

    def test_sqlite_store(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = SQLiteAgentStore(Path(tmpdir) / "runtime.sqlite3")
            try:
                self._run_dual_store_assertions(store)
            finally:
                store._connection.close()


class MemoryConsolidationTests(unittest.TestCase):
    """验证异步抽取解析、老板手打 owner_confirmed 识别与冲突合并落库。"""

    def test_parse_and_consolidate_with_owner_confirmed(self) -> None:
        store = InMemoryAgentStore()
        conv_id = "wechaty:contact:wxid_huifeng"
        store.append_user_turn(
            UserMessage(
                conversation_id=conv_id,
                sender_id="wxid_huifeng",
                sender_name="毁风",
                text="我下周去北京出差一周，这阵子不打牌了",
                message_id="m-1",
                metadata={"source_message_id": "m-1"},
            ),
            trace_id="t-1",
        )
        store.record_owner_reply(
            conv_id,
            customer_id="wxid_huifeng",
            turn=ConversationTurn(
                role=ConversationRole.ASSISTANT,
                content="行，等你从北京回来我请你喝冰美式",
                trace_id="t-2",
                sender_name="老板",
                metadata={"reply_author": "owner", "source_message_id": "m-owner-1", "delivery_status": "delivered"},
            ),
        )
        stub_llm = _StubLLMClient(
            json.dumps(
                {
                    "operations": [
                        {
                            "op": "ADD",
                            "target_fact_id": None,
                            "tier": "episodic",
                            "category": "status",
                            "content": "下周去北京出差一周，期间不打牌",
                            "source_role": "customer",
                            "expires_in_days": 10,
                        },
                        {
                            "op": "ADD",
                            "target_fact_id": None,
                            "tier": "episodic",
                            "category": "owner_statement",
                            "content": "老板亲口答应对方从北京回来请喝冰美式",
                            "source_role": "owner_confirmed",
                            "expires_in_days": 14,
                        },
                    ]
                },
                ensure_ascii=False,
            )
        )
        written = consolidate_customer_memory(
            store=store,
            llm_client=stub_llm,
            conversation_id=conv_id,
            customer_id="wxid_huifeng",
        )
        self.assertEqual(len(written), 2)
        # 确认喂给抽取模型的对话里正确把老板手打消息标为 owner_confirmed。
        prompt_payload = json.loads(stub_llm.calls[0][1]["content"])
        roles = [item["role"] for item in prompt_payload["recent_turns"]]
        self.assertIn("owner_confirmed", roles)

        # 验证解析器会过滤非法 op 和超短噪音。
        ops = parse_consolidation_operations('{"operations":[{"op":"NOOP","content":"忽略"},{"op":"ADD","content":"a"}]}')
        self.assertEqual(ops, [])

        # 验证跨客户伪造 target_fact_id 不会覆盖他人记忆。
        other_fact = store.add_customer_memory_fact(customer_id="wxid_other", content="他人原始记忆")
        apply_consolidation_operations(
            store,
            customer_id="wxid_huifeng",
            operations=[
                {
                    "op": "UPDATE",
                    "target_fact_id": other_fact.fact_id,
                    "tier": "episodic",
                    "category": "background",
                    "content": "试图越权覆盖",
                    "source_role": "customer",
                    "expires_in_days": None,
                }
            ],
        )
        still_active = store.list_customer_memory_facts("wxid_other", active_only=True)
        self.assertEqual(len(still_active), 1)
        self.assertEqual(still_active[0].content, "他人原始记忆")

    def test_consolidate_injects_only_current_customer_profile_facts(self) -> None:
        """验证记忆整理器仅注入当前客户的稳定 profile_facts，不串入私有备注或他人档案。"""
        store = InMemoryAgentStore()
        store.upsert_customer(
            CustomerProfile(
                customer_id="wxid_lin",
                display_name="林霭",
                profile_facts=["阿里拍卖测试工程师（P6）", "经常加班到凌晨"],
                private_remark="老板私有备注不应注入",
            )
        )
        store.upsert_customer(
            CustomerProfile(
                customer_id="wxid_other",
                display_name="其他人",
                profile_facts=["字节前端工程师"],
            )
        )
        conv_id = "wechaty:contact:wxid_lin"
        store.record_owner_reply(
            conv_id,
            customer_id="wxid_lin",
            turn=ConversationTurn(
                role=ConversationRole.ASSISTANT,
                content="字节的升降桌是真的舒服",
                trace_id="t-owner-self",
                sender_name="老板",
                metadata={"reply_author": "owner", "source_message_id": "m-owner-self", "delivery_status": "delivered"},
            ),
        )
        stub_llm = _StubLLMClient('{"operations": []}')
        written = consolidate_customer_memory(
            store=store,
            llm_client=stub_llm,
            conversation_id=conv_id,
            customer_id="wxid_lin",
        )
        self.assertEqual(written, [])
        prompt_payload = json.loads(stub_llm.calls[0][1]["content"])
        self.assertEqual(prompt_payload["known_profile_facts"], ["阿里拍卖测试工程师（P6）", "经常加班到凌晨"])
        payload_text = json.dumps(prompt_payload, ensure_ascii=False)
        self.assertNotIn("老板私有备注不应注入", payload_text)
        self.assertNotIn("字节前端工程师", payload_text)


if __name__ == "__main__":
    unittest.main()
