"""私聊结构化多气泡（reply_bubbles）与受控引用（quote_ref）单元测试。"""

from __future__ import annotations

import json
import unittest

from mahjong_agent_runtime.action_contract import parse_action
from mahjong_agent_runtime.domains.context_builders.outbound_reply_plan import (
    build_reply_quote_candidates,
    compose_reply_text,
    extract_native_message_ref,
    normalize_reply_bubbles,
    reconcile_approved_bubbles,
    resolve_selected_quote,
)
from mahjong_agent_runtime.models import AgentRuntimeResult, ConversationRole, ConversationTurn, UserMessage
from mahjong_agent_runtime.stores.sqlite.serialization import runtime_result_from_payload


class _StubStore:
    """最小内存会话记录桩，仅提供 recent_turns 接口。"""

    def __init__(self, turns: list[ConversationTurn]) -> None:
        self._turns = turns

    def recent_turns(self, conversation_id: str, limit: int = 20) -> list[ConversationTurn]:
        del conversation_id
        return self._turns[-limit:]


class OutboundReplyPlanTests(unittest.TestCase):
    """验证多气泡数组校验、审查改写防绕过、引用候选投影及白名单解析。"""

    def test_normalize_and_compose_reply_bubbles(self) -> None:
        self.assertEqual(
            normalize_reply_bubbles(["啥类型的麻将啊。", "漂亮妹妹这个我保证不了的哈", "抽不抽烟呢？打多大啊"]),
            ["啥类型的麻将啊。", "漂亮妹妹这个我保证不了的哈", "抽不抽烟呢？打多大啊"],
        )
        # 清单型与超 3 条不拆散。
        self.assertEqual(normalize_reply_bubbles(["1. 七点三缺一", "2. 八点二缺二"]), [])
        self.assertEqual(normalize_reply_bubbles(["一", "二", "三", "四"]), [])
        self.assertEqual(normalize_reply_bubbles(["只有一条"]), [])

        # 只填 reply_bubbles 未填 reply_to_user 时自动拼合。
        text, bubbles = compose_reply_text("", ["第一句", "第二句"])
        self.assertEqual(text, "第一句\n第二句")
        self.assertEqual(bubbles, ["第一句", "第二句"])

    def test_reconcile_drops_bubbles_when_review_rewrites_text(self) -> None:
        self.assertEqual(
            reconcile_approved_bubbles("第一句\n第二句", ["第一句", "第二句"], allow_multi_bubble=True),
            ["第一句", "第二句"],
        )
        # 安全审查改写文本后，必须丢弃旧气泡防止绕过。
        self.assertEqual(
            reconcile_approved_bubbles("改写后的单句", ["第一句", "第二句"], allow_multi_bubble=True),
            [],
        )
        # 群聊不启用多气泡。
        self.assertEqual(
            reconcile_approved_bubbles("第一句\n第二句", ["第一句", "第二句"], allow_multi_bubble=False),
            [],
        )

    def test_build_quote_candidates_and_whitelist_resolution(self) -> None:
        store = _StubStore([
            ConversationTurn(
                role=ConversationRole.USER,
                content="明年的艺术品市场你觉得行情会怎样",
                trace_id="t-1",
                metadata={"native_message_ref": {"message_id": "m-1", "server_id": "1001"}},
            ),
            ConversationTurn(
                role=ConversationRole.USER,
                content="老板自己发的消息不能进引用候选",
                trace_id="t-2",
                metadata={
                    "self_message": True,
                    "native_message_ref": {"message_id": "m-self", "server_id": "1002"},
                },
            ),
        ])
        current_msg = UserMessage(
            conversation_id="wechaty:contact:wxid_a",
            sender_id="wxid_a",
            sender_name="毁风",
            text="不是说\n难道剩下买基金了",
            message_id="batch-1:v2",
            metadata={
                "input_window": {
                    "native_message_refs": [
                        {"message_id": "m-2", "server_id": "1003", "text": "不是说"},
                        {"message_id": "m-3", "server_id": "1004", "text": "难道剩下买基金了"},
                    ]
                }
            },
        )
        candidates, ref_map = build_reply_quote_candidates(store, current_msg)
        self.assertEqual(
            candidates,
            [
                {"ref": "q1", "text": "明年的艺术品市场你觉得行情会怎样"},
                {"ref": "q2", "text": "不是说"},
                {"ref": "q3", "text": "难道剩下买基金了"},
            ],
        )
        self.assertEqual(resolve_selected_quote("q1", ref_map), {"message_id": "m-1", "server_id": "1001"})
        self.assertEqual(resolve_selected_quote("q3", ref_map), {"message_id": "m-3", "server_id": "1004"})
        self.assertIsNone(resolve_selected_quote("q99", ref_map))
        self.assertIsNone(resolve_selected_quote("", ref_map))
        self.assertIsNone(extract_native_message_ref({"message_id": "m-bad", "server_id": "not-digits"}))

        # 群聊不生成自动引用候选。
        room_msg = UserMessage(
            conversation_id="wechaty:room:123@chatroom",
            sender_id="wxid_a",
            sender_name="毁风",
            text="有人吗",
            metadata={"is_room": True, "native_message_ref": {"message_id": "m-r", "server_id": "2001"}},
        )
        room_candidates, room_map = build_reply_quote_candidates(store, room_msg)
        self.assertEqual(room_candidates, [])
        self.assertEqual(room_map, {})

    def test_action_contract_and_runtime_result_roundtrip(self) -> None:
        raw = json.dumps({
            "goal": "回应熟客并补问缺条件",
            "objective_status": "waiting_user",
            "reasoning_summary": "分两条极简气泡回复并引用第一句",
            "objective_state": {},
            "objective_plan": [],
            "plan_revision_reason": "",
            "reply_to_user": "",
            "reply_bubbles": ["啥类型的麻将啊。", "抽不抽烟呢？打多大啊"],
            "quote_ref": "q1",
            "tool_calls": [],
            "needs_human": False,
            "stop_reason": {
                "can_stop": True,
                "why": "等待客户补条件",
                "pending_work": [],
                "depends_on_tool_results": False,
            },
        }, ensure_ascii=False)
        action, errors = parse_action(raw)
        self.assertEqual(errors, [])
        self.assertEqual(action.reply_to_user, "啥类型的麻将啊。\n抽不抽烟呢？打多大啊")
        self.assertEqual(action.reply_bubbles, ["啥类型的麻将啊。", "抽不抽烟呢？打多大啊"])
        self.assertEqual(action.quote_ref, "q1")

        result = AgentRuntimeResult(
            trace_id="t-1",
            conversation_id="wechaty:contact:wxid_a",
            final_reply=action.reply_to_user,
            actions=[action],
            reply_bubbles=action.reply_bubbles,
            reply_quote={"message_id": "m-1", "server_id": "1001"},
        )
        restored = runtime_result_from_payload(result.to_dict())
        self.assertEqual(restored.reply_bubbles, ["啥类型的麻将啊。", "抽不抽烟呢？打多大啊"])
        self.assertEqual(restored.reply_quote, {"message_id": "m-1", "server_id": "1001"})


if __name__ == "__main__":
    unittest.main()
