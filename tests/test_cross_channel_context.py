"""跨群/私聊上下文交接、群友备注感知、好友校验与私聊转群聊脱敏边界单元测试。"""

from __future__ import annotations

import unittest
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import patch
from zoneinfo import ZoneInfo

from mahjong_agent_runtime.domains.cross_channel_context import (
    CrossChannelContextTracker,
    contains_private_leak_for_group_reply,
    detect_group_to_dm_intent,
    extract_dm_context_for_group_comprehension,
)
from mahjong_agent_runtime.models import ConversationRole, CustomerProfile, UserMessage
from mahjong_agent_runtime.stores.memory import InMemoryAgentStore

TZ = ZoneInfo("Asia/Shanghai")


class CrossChannelContextTests(unittest.TestCase):
    """覆盖老板/群友双方向群转私聊、非好友拦截、7天私聊+长期画像感知与群友备注投影。"""

    def test_detect_group_to_dm_intent_owner_and_member_directions(self) -> None:
        # 1. 老板引用群友说「私聊」→ 目标为被引用群友。
        owner_quote = detect_group_to_dm_intent(
            text="私聊说",
            is_owner=True,
            sender_id="wxid_owner",
            own_username="wxid_owner",
            quoted_sender_id="wxid_liu",
        )
        self.assertEqual(owner_quote["direction"], "owner_to_member")
        self.assertEqual(owner_quote["target_user_id"], "wxid_liu")

        # 2. 老板 @ 群友说「我加你」→ 目标为被 @ 群友。
        owner_mention = detect_group_to_dm_intent(
            text="@律 我加你",
            is_owner=True,
            sender_id="wxid_owner",
            own_username="wxid_owner",
            mentioned_user_ids=["wxid_liu"],
        )
        self.assertEqual(owner_mention["direction"], "owner_to_member")
        self.assertEqual(owner_mention["target_user_id"], "wxid_liu")

        # 3. 群友引用老板说「私发」→ 目标为该群友本人。
        member_quote = detect_group_to_dm_intent(
            text="私发我一下",
            is_owner=False,
            sender_id="wxid_eric",
            own_username="wxid_owner",
            quoted_sender_id="wxid_owner",
        )
        self.assertEqual(member_quote["direction"], "member_to_owner")
        self.assertEqual(member_quote["target_user_id"], "wxid_eric")

        # 4. 群友 @ 其他群友说「私聊」→ 与老板无关，必须返回 None。
        member_other = detect_group_to_dm_intent(
            text="@罗总 私聊",
            is_owner=False,
            sender_id="wxid_liu",
            own_username="wxid_owner",
            mentioned_user_ids=["wxid_eric"],
        )
        self.assertIsNone(member_other)

    def test_group_to_dm_handoff_ttl_and_dm_to_group_7day_comprehension(self) -> None:
        tracker = CrossChannelContextTracker(ttl_seconds=1800.0)
        tracker.record_group_to_dm_handoff(
            target_user_id="wxid_liu",
            room_id="53058355206@chatroom",
            room_name="珂颜乐色2.0",
            direction="owner_to_member",
            trigger_text="@律 私聊",
            public_context_messages=[{"sender": "刘峻甫-21M-高分子-宜宾(律)", "text": "那台电脑怎么修"}],
            now_monotonic=100.0,
        )
        active = tracker.get_group_to_dm_handoff("wxid_liu", now_monotonic=500.0)
        self.assertIsNotNone(active)
        self.assertEqual(active["room_name"], "珂颜乐色2.0")
        self.assertIsNone(tracker.get_group_to_dm_handoff("wxid_liu", now_monotonic=2000.0))

        # 前一天（24 小时前）的私聊记录 + 长期画像事实均应被内部感知，但显式标记禁止公屏泄露。
        now_dt = datetime(2026, 12, 22, 0, 30, tzinfo=TZ)
        yesterday_turn = SimpleNamespace(
            role=ConversationRole.USER,
            content="昨天加班到凌晨三点才睡",
            occurred_at=now_dt - timedelta(hours=24),
        )
        old_turn = SimpleNamespace(
            role=ConversationRole.USER,
            content="十天前的旧消息",
            occurred_at=now_dt - timedelta(days=10),
        )
        ctx = extract_dm_context_for_group_comprehension(
            recent_dm_turns=[old_turn, yesterday_turn],
            customer_profile_facts=["阿里拍卖P6测试，经常加班，西安人"],
            current_time=now_dt,
        )
        self.assertIsNotNone(ctx)
        self.assertTrue(ctx["private_only_do_not_disclose"])
        self.assertEqual(len(ctx["recent_dm_turns"]), 1)
        self.assertIn("昨天加班", ctx["recent_dm_turns"][0]["text"])
        self.assertIn("阿里拍卖P6测试", ctx["speaker_profile_facts"][0])

    def test_group_sender_remark_perception_and_non_friend_guard(self) -> None:
        import scripts.agent_runtime_app as app_mod

        label = app_mod._group_public_sender_label(
            sender_name="律",
            sender_id="wxid_liu",
            internal_remark_map={"wxid_liu": "刘峻甫-21M-高分子-宜宾"},
        )
        self.assertEqual(label, "刘峻甫-21M-高分子-宜宾(律)")

        label_with_room_nick = app_mod._group_public_sender_label(
            sender_name="Eric",
            sender_id="wxid_eric",
            internal_remark_map={"wxid_eric": "21D海工-罗睿-资阳"},
            room_nickname_map={"wxid_eric": "哥哥姐姐们照顾哈弟弟"},
        )
        self.assertEqual(label_with_room_nick, "21D海工-罗睿-资阳(Eric / 群昵称:哥哥姐姐们照顾哈弟弟)")

        # 非好友群友触发转私聊时必须跳过，不记录交接也不发送。
        store = InMemoryAgentStore()
        traces: list[tuple[str, dict]] = []
        runtime = SimpleNamespace(
            store=store,
            trace_recorder=SimpleNamespace(record=lambda tid, step, data, **kw: traces.append((step, data))),
        )
        with patch.object(
            app_mod,
            "get_group_room_role",
            return_value={"role": "friends_casual", "evolution_enabled": True},
        ), patch.object(
            app_mod,
            "_lookup_contact_directory_cache",
            return_value=({"wxid_liu": "刘峻甫"}, {"wxid_liu"}),
        ):
            handled = app_mod._dispatch_group_to_dm_handoff(
                runtime=runtime,
                payload={"payload": {"mentions": {"userIds": ["wxid_stranger"]}}},
                room_id="53058355206@chatroom",
                room_name="珂颜乐色2.0",
                conversation_id="wechaty:room:53058355206@chatroom",
                text="@陌生人 私聊",
                sender_id="wxid_owner",
                is_owner=True,
                source_message_id="m-stranger",
                trace_id="t-stranger",
            )
        self.assertFalse(handled)
        self.assertTrue(any(step == "group_to_dm_skipped_not_friend" for step, _ in traces))

        # 通讯录不可用（friends 为空）时必须 fail-closed 拦截，绝不外发。
        traces.clear()
        with patch.object(
            app_mod,
            "get_group_room_role",
            return_value={"role": "friends_casual", "evolution_enabled": True},
        ), patch.object(app_mod, "_lookup_contact_directory_cache", return_value=({}, set())):
            handled_empty = app_mod._dispatch_group_to_dm_handoff(
                runtime=runtime,
                payload={"payload": {"mentions": {"userIds": ["wxid_liu"]}}},
                room_id="53058355206@chatroom",
                room_name="珂颜乐色2.0",
                conversation_id="wechaty:room:53058355206@chatroom",
                text="@律 私聊",
                sender_id="wxid_owner",
                is_owner=True,
                source_message_id="m-empty",
                trace_id="t-empty",
            )
        self.assertFalse(handled_empty)
        self.assertTrue(any(step == "group_to_dm_skipped_not_friend" for step, _ in traces))

        # 麻将约牌群（mahjong_venue）绝不触发朋友群转私聊路径。
        with patch.object(
            app_mod,
            "get_group_room_role",
            return_value={"role": "mahjong_venue", "evolution_enabled": False},
        ):
            handled_mahjong = app_mod._dispatch_group_to_dm_handoff(
                runtime=runtime,
                payload={"payload": {"mentions": {"userIds": ["wxid_liu"]}}},
                room_id="mahjong-venue@chatroom",
                room_name="西溪麻将约牌群",
                conversation_id="wechaty:room:mahjong-venue@chatroom",
                text="@律 私聊",
                sender_id="wxid_owner",
                is_owner=True,
                source_message_id="m-mj",
                trace_id="t-mj",
            )
        self.assertFalse(handled_mahjong)

    def test_deterministic_private_leak_filter_blocks_remark_and_dm_verbatim(self) -> None:
        """确定性末端过滤必须拦住公屏照念老板私有备注或复述私聊原句。"""
        self.assertEqual(
            contains_private_leak_for_group_reply(
                "刘峻甫-21M-高分子-宜宾你还没睡啊",
                internal_remarks=["刘峻甫-21M-高分子-宜宾"],
            ),
            "private_remark_leak",
        )
        self.assertEqual(
            contains_private_leak_for_group_reply(
                "你昨天说昨天加班到凌晨三点才睡，今天别硬撑",
                dm_private_context={"recent_dm_turns": [{"speaker": "对方", "text": "昨天加班到凌晨三点才睡"}]},
            ),
            "private_dm_verbatim_leak",
        )
        self.assertIsNone(
            contains_private_leak_for_group_reply(
                "十点才起，已经算享福了",
                internal_remarks=["刘峻甫-21M-高分子-宜宾"],
                dm_private_context={"recent_dm_turns": [{"speaker": "对方", "text": "昨天加班到凌晨三点才睡"}]},
            )
        )


if __name__ == "__main__":
    unittest.main()
