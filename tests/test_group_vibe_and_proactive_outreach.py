"""受控群聊活人暖场、脱敏评测集与私聊主动摇人凑局引擎单元测试。"""

from __future__ import annotations

import json
import unittest
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from mahjong_agent_runtime.domains.group_vibe_banter import (
    GroupVibeCooldownTracker,
    evaluate_group_vibe_banter,
    precheck_group_vibe_candidate,
)
from mahjong_agent_runtime.domains.owner_self_chat_sidecar import handle_owner_self_chat_command
from mahjong_agent_runtime.domains.proactive_outreach import (
    OutreachBatchManager,
    build_proactive_outreach_batch,
    is_quiet_hours,
    parse_owner_outreach_approval,
)
from mahjong_agent_runtime.models import CustomerProfile, CustomerRelationship, Game, GameParticipant, GameStatus
from mahjong_agent_runtime.stores.memory import InMemoryAgentStore

TZ = ZoneInfo("Asia/Shanghai")


class _StubLLM:
    """与 AgentLLMClient.complete 真实签名一致的桩模型。"""

    def __init__(self, content: str) -> None:
        self._content = content
        self.call_count = 0

    def complete(self, messages, *, trace_id: str, timeout_seconds: float) -> str:
        del messages, trace_id, timeout_seconds
        self.call_count += 1
        return self._content


class GroupVibeAndOutreachTests(unittest.TestCase):
    """覆盖群聊暖场边界与主动摇人防骚扰、冷却、记忆、避嫌与手机端批复闭环。"""

    def test_dataset_is_valid_and_sanitized(self) -> None:
        dataset_path = Path("eval/datasets/group_chat_vibe_and_boundary_v1.json")
        data = json.loads(dataset_path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(data["cases"]), 6)
        raw = dataset_path.read_text(encoding="utf-8")
        self.assertNotIn("联胜路", raw)
        self.assertNotIn("wxid_", raw)

    def test_group_vibe_precheck_and_cooldown(self) -> None:
        self.assertEqual(precheck_group_vibe_candidate("@群友己 码发出来，我扫")[0], False)
        self.assertEqual(precheck_group_vibe_candidate("[Message recalled]")[0], False)
        self.assertEqual(precheck_group_vibe_candidate("有没有帅气的小哥哥")[0], True)

        cooldown = GroupVibeCooldownTracker(min_seconds=1200.0, min_messages_between=3)
        stub = _StubLLM(
            json.dumps(
                {
                    "should_reply": True,
                    "reasoning_summary": "群友调侃店里帅哥，轻松接一句活跃气氛",
                    "reply_to_user": "我们店不都是帅哥嘛[抠鼻]",
                },
                ensure_ascii=False,
            )
        )
        res1 = evaluate_group_vibe_banter(
            llm_client=stub,
            room_id="room-1@chatroom",
            current_text="有没有帅气的小哥哥",
            recent_public_messages=[{"sender": "店长", "text": "3. 6点一块无烟371，三娘局"}],
            cooldown=cooldown,
        )
        self.assertTrue(res1["should_reply"])
        self.assertEqual(res1["reply_to_user"], "我们店不都是帅哥嘛[抠鼻]")
        cooldown.mark_sent("room-1@chatroom")

        # 冷却期内绝不再次调模型或连刷。
        res2 = evaluate_group_vibe_banter(
            llm_client=stub,
            room_id="room-1@chatroom",
            current_text="还得会喂牌才行",
            recent_public_messages=[],
            cooldown=cooldown,
        )
        self.assertFalse(res2["should_reply"])
        self.assertEqual(res2["reason"], "cooldown_active")
        self.assertEqual(stub.call_count, 1)

    def test_proactive_outreach_filters_quiet_hours_memory_avoid_and_cooldown(self) -> None:
        self.assertTrue(is_quiet_hours(datetime(2026, 12, 17, 23, 30, tzinfo=TZ)))
        self.assertTrue(is_quiet_hours(datetime(2026, 12, 17, 8, 0, tzinfo=TZ)))
        self.assertFalse(is_quiet_hours(datetime(2026, 12, 17, 17, 30, tzinfo=TZ)))

        store = InMemoryAgentStore()
        for cid, name in [
            ("wxid_in_game", "已在局内"),
            ("wxid_trip", "出差熟客"),
            ("wxid_avoid", "避嫌熟客"),
            ("wxid_good_1", "可约张三"),
            ("wxid_good_2", "可约李四"),
        ]:
            store.customers[cid] = CustomerProfile(customer_id=cid, display_name=name)

        # 构造一个 3 缺 1 的 forming 缺口桌。
        game = Game(
            game_id="game_gap_1",
            conversation_id="wechaty:contact:wxid_in_game",
            requirement={"stake_level": "0.5", "smoking_policy": "non_smoking"},
            planned_start_at=datetime(2026, 12, 17, 19, 0, tzinfo=TZ),
            seats_total=4,
            status=GameStatus.FORMING,
            participants=[
                GameParticipant(customer_id="wxid_in_game", display_name="已在局内", seat_count=3, status="joined")
            ],
        )
        store.games[game.game_id] = game

        # 熟客长期记忆标记出差中，必须自动跳过。
        store.add_customer_memory_fact(
            customer_id="wxid_trip",
            content="这周去上海出差，期间晚上不打牌",
            tier="episodic",
            category="status",
            source_role="customer",
        )
        # 避嫌关系，必须自动跳过。
        store.customer_relationships["wxid_avoid:wxid_in_game"] = CustomerRelationship(
            customer_a_id="wxid_avoid",
            customer_b_id="wxid_in_game",
            avoid_playing=True,
        )

        manager = OutreachBatchManager(cooldown_hours=24.0)
        afternoon = datetime(2026, 12, 17, 17, 30, tzinfo=TZ)

        # 1. 手机端在 filehelper 发「摇人」生成待批复清单。
        r_prop = handle_owner_self_chat_command(
            text="摇人",
            store=store,
            llm_client=None,
            overlay_path=None,
            resolve_contact=lambda _: [],
            set_auto_send=lambda _: True,
            set_send_channel=lambda _: True,
            get_health=lambda: {},
            outreach_manager=manager,
            current_time=afternoon,
        )
        self.assertEqual(r_prop.action, "outreach_proposed")
        self.assertIn("可约张三", r_prop.ack_text)
        self.assertIn("可约李四", r_prop.ack_text)
        self.assertNotIn("出差熟客", r_prop.ack_text)
        self.assertNotIn("避嫌熟客", r_prop.ack_text)
        self.assertNotIn("已在局内", r_prop.ack_text)

        # 2. 老板手机回「发 1」只发第 1 条，完成后返回极简确认，且第 1 人进入 24h 冷却。
        sent_log: list[tuple[str, str]] = []
        r_send = handle_owner_self_chat_command(
            text="发 1",
            store=store,
            llm_client=None,
            overlay_path=None,
            resolve_contact=lambda _: [],
            set_auto_send=lambda _: True,
            set_send_channel=lambda _: True,
            get_health=lambda: {},
            outreach_manager=manager,
            send_outreach_dm=lambda cid, txt, key: (sent_log.append((cid, txt)) or True),
            outreach_delay_range=(0.0, 0.0),
            current_time=afternoon,
        )
        self.assertEqual(r_send.action, "outreach_sent")
        self.assertEqual(len(sent_log), 1)
        self.assertEqual(sent_log[0][0], "wxid_good_1")
        self.assertTrue(manager.is_in_cooldown("wxid_good_1", current_time=afternoon))
        self.assertFalse(manager.is_in_cooldown("wxid_good_2", current_time=afternoon))

        # 3. 深夜免打扰时段发「摇人」必须被硬拦截。
        batch_night, reason_night = build_proactive_outreach_batch(
            store=store,
            manager=manager,
            current_time=datetime(2026, 12, 17, 23, 30, tzinfo=TZ),
        )
        self.assertIsNone(batch_night)
        self.assertEqual(reason_night, "quiet_hours")
        self.assertEqual(parse_owner_outreach_approval("发 1, 3"), ("send_selected", [1, 3]))
        self.assertEqual(parse_owner_outreach_approval("算了"), ("cancel", []))

    def test_group_vibe_banter_receives_room_name_and_distinguished_senders(self) -> None:
        """验证群聊暖场向模型传入群名、当前发言人及带发言人区分的近期公开群消息。"""
        captured: list[dict] = []

        class _CapturingLLM:
            def complete(self, messages, *, trace_id: str, timeout_seconds: float) -> str:
                del trace_id, timeout_seconds
                captured.append(json.loads(messages[1]["content"]))
                return json.dumps(
                    {
                        "should_reply": False,
                        "reasoning_summary": "群友两人互相问答，不插嘴",
                        "reply_to_user": "",
                    },
                    ensure_ascii=False,
                )

        res = evaluate_group_vibe_banter(
            llm_client=_CapturingLLM(),
            room_id="53058355206@chatroom",
            room_name="珂颜乐色2.0",
            current_sender="21D海工-罗睿-资阳",
            current_text="你是啥子手机？",
            recent_public_messages=[
                {"sender": "律", "text": "罗总你那点赞机器人发一哈安"},
            ],
        )
        self.assertFalse(res["should_reply"])
        self.assertEqual(len(captured), 1)
        self.assertEqual(captured[0]["room_name"], "珂颜乐色2.0")
        self.assertEqual(captured[0]["current_sender"], "21D海工-罗睿-资阳")
        self.assertEqual(
            captured[0]["recent_public_messages"],
            [{"sender": "律", "text": "罗总你那点赞机器人发一哈安"}],
        )

    def test_recent_public_group_messages_reads_channel_observations(self) -> None:
        """验证 recent_turns 为空时，暖场上下文从 channel_observations 按正序提取可区分群友发言。"""
        from types import SimpleNamespace
        from scripts.agent_runtime_app import _recent_public_group_messages_for_banter

        store = InMemoryAgentStore()
        store.upsert_channel_observation(
            {
                "channel": "agent-wechat",
                "source_message_id": "m1",
                "room_id": "room-friends@chatroom",
                "sender_id": "wxid_liu",
                "sender_name": "律",
                "message_text": "罗总你那点赞机器人发一哈安",
                "self_message": False,
                "received_at": "2026-12-21T17:47:37+08:00",
            }
        )
        store.upsert_channel_observation(
            {
                "channel": "agent-wechat",
                "source_message_id": "m2",
                "room_id": "room-friends@chatroom",
                "sender_id": "wxid_luo",
                "sender_name": "群成员",
                "message_text": "你是啥子手机？",
                "self_message": False,
                "received_at": "2026-12-21T17:49:32+08:00",
            }
        )
        history = _recent_public_group_messages_for_banter(
            runtime=SimpleNamespace(store=store),
            room_id="room-friends@chatroom",
            conversation_id="wechaty:room:room-friends@chatroom",
            current_source_message_id="m2",
        )
        self.assertEqual(history, [{"sender": "律", "text": "罗总你那点赞机器人发一哈安", "time": "17:47"}])

    def test_recent_public_group_messages_keeps_media_placeholders_and_lazy_vision(self) -> None:
        """验证群聊上下文保留图片/表情包占位符，且按需读图带缓存不重复调用视觉模型。"""
        from types import SimpleNamespace
        from unittest.mock import patch
        import scripts.agent_runtime_app as app_mod

        app_mod._GROUP_VISION_SUMMARY_CACHE.clear()
        store = InMemoryAgentStore()
        raw_img = {
            "channel": "agent-wechat",
            "conversation_id": "wechaty:room:room-img@chatroom",
            "is_room": True,
            "message_id": "m_img",
            "source_message_id": "m_img",
            "payload": {
                "account_id": "acc-1",
                "threadId": "room-img@chatroom",
                "id": "m_img",
                "direction": "incoming",
                "native_type": 3,
                "type": 3,
            },
        }
        raw_sticker = {
            "channel": "agent-wechat",
            "conversation_id": "wechaty:room:room-img@chatroom",
            "is_room": True,
            "message_id": "m_sticker",
            "source_message_id": "m_sticker",
            "payload": {
                "account_id": "acc-1",
                "threadId": "room-img@chatroom",
                "id": "m_sticker",
                "direction": "incoming",
                "native_type": 47,
                "type": 47,
            },
        }
        store.upsert_channel_observation(
            {
                "channel": "agent-wechat",
                "source_message_id": "m_sticker",
                "room_id": "room-img@chatroom",
                "sender_id": "wxid_a",
                "sender_name": "老王",
                "message_type": "5",
                "message_text": "",
                "self_message": False,
                "received_at": "2026-12-21T21:03:10+08:00",
                "payload": {"raw_payload": raw_sticker},
            }
        )
        store.upsert_channel_observation(
            {
                "channel": "agent-wechat",
                "source_message_id": "m_img",
                "room_id": "room-img@chatroom",
                "sender_id": "wxid_lin",
                "sender_name": "林少龙",
                "message_type": "6",
                "message_text": "",
                "self_message": False,
                "received_at": "2026-12-21T21:03:16+08:00",
                "payload": {"raw_payload": raw_img},
            }
        )

        # 未开启按需读图时，必须保留 [表情包] 与 [图片] 占位，不能静默丢弃。
        plain = app_mod._recent_public_group_messages_for_banter(
            runtime=SimpleNamespace(store=store),
            room_id="room-img@chatroom",
            conversation_id="wechaty:room:room-img@chatroom",
            recognize_recent_images=False,
        )
        self.assertEqual(
            plain,
            [
                {"sender": "老王", "text": "[表情包]", "time": "21:03"},
                {"sender": "林少龙", "text": "[图片]", "time": "21:03"},
            ],
        )

        # 开启按需读图后，识别紧邻图片并缓存，第二次调用不重复请求模型。
        calls: list[dict] = []

        def _fake_recognize(ref, *, trace_id: str, token: str, allow_group: bool = False) -> dict:
            calls.append({"ref": ref, "allow_group": allow_group})
            if ref.kind == "sticker":
                return {
                    "status": "recognized",
                    "kind": "sticker",
                    "source_message_id": ref.message_id,
                    "description": "柴犬斜眼笑调侃",
                    "visible_text": "就这？",
                }
            return {
                "status": "recognized",
                "kind": "image",
                "source_message_id": ref.message_id,
                "description": "抖音视频截图，博主裹着被子躺在床上",
                "visible_text": "营养过剩哥 下午吃早饭喽",
            }

        with patch.object(app_mod, "recognize_wechat_image", side_effect=_fake_recognize), patch.object(
            app_mod, "agent_wechat_media_token", return_value="tok"
        ):
            enriched_1 = app_mod._recent_public_group_messages_for_banter(
                runtime=SimpleNamespace(store=store),
                room_id="room-img@chatroom",
                conversation_id="wechaty:room:room-img@chatroom",
                recognize_recent_images=True,
                trace_id="t-vision",
            )
            enriched_2 = app_mod._recent_public_group_messages_for_banter(
                runtime=SimpleNamespace(store=store),
                room_id="room-img@chatroom",
                conversation_id="wechaty:room:room-img@chatroom",
                recognize_recent_images=True,
                trace_id="t-vision-2",
            )
        self.assertEqual(len(calls), 2)
        self.assertTrue(all(item["allow_group"] for item in calls))
        self.assertIn("就这？", enriched_1[0]["text"])
        self.assertIn("营养过剩哥", enriched_1[1]["text"])
        self.assertEqual(enriched_1, enriched_2)

    def test_owner_recently_spoke_yields_group_banter_and_keeps_agent_replies_in_context(self) -> None:
        """验证老板 5 分钟内亲手发言会触发退场避让，而 Agent 自身群回复既进入上下文又不误触发老板避让。"""
        from types import SimpleNamespace
        import scripts.agent_runtime_app as app_mod

        store = InMemoryAgentStore()
        # 1. Agent 自己在 21:03 发出的群回复写入观测流，应作为「我」进入上下文，但不算老板亲手发言。
        store.upsert_channel_observation(
            {
                "channel": "agent-wechat",
                "source_message_id": "agent_group_reply:msg-1",
                "room_id": "room-yield@chatroom",
                "sender_id": "agent_self",
                "sender_name": "我",
                "message_text": "哪个博主，发来看看？",
                "message_type": "7",
                "is_room": True,
                "self_message": True,
                "route_reason": "group_agent_reply_sent",
                "received_at": "2026-12-21 21:03:23.000",
            }
        )
        t_2104 = datetime(2026, 12, 21, 21, 4, 0, tzinfo=TZ)
        self.assertFalse(
            app_mod._owner_recently_spoke_in_group(
                runtime=SimpleNamespace(store=store),
                room_id="room-yield@chatroom",
                window_seconds=300.0,
                current_time=t_2104,
            )
        )

        # 2. 老板本人在 21:15 亲手发言后，21:17（2 分钟后）必须避让，21:21（6 分钟后）恢复。
        store.upsert_channel_observation(
            {
                "channel": "agent-wechat",
                "source_message_id": "owner_msg_1",
                "room_id": "room-yield@chatroom",
                "sender_id": "wxid_owner",
                "sender_name": "群成员",
                "message_text": "没有把图片读进去",
                "message_type": "7",
                "is_room": True,
                "self_message": True,
                "route_reason": "group_owner_reply_observed",
                "received_at": "2026-12-21 21:15:57.148",
            }
        )
        self.assertTrue(
            app_mod._owner_recently_spoke_in_group(
                runtime=SimpleNamespace(store=store),
                room_id="room-yield@chatroom",
                window_seconds=300.0,
                current_time=datetime(2026, 12, 21, 21, 17, 38, tzinfo=TZ),
            )
        )
        self.assertFalse(
            app_mod._owner_recently_spoke_in_group(
                runtime=SimpleNamespace(store=store),
                room_id="room-yield@chatroom",
                window_seconds=300.0,
                current_time=datetime(2026, 12, 21, 21, 21, 38, tzinfo=TZ),
            )
        )

        # 3. 老板亲手发言和 Agent 群回复均完整按序进入群公开上下文。
        history = app_mod._recent_public_group_messages_for_banter(
            runtime=SimpleNamespace(store=store),
            room_id="room-yield@chatroom",
            conversation_id="wechaty:room:room-yield@chatroom",
        )
        self.assertEqual(
            history,
            [
                {"sender": "我", "text": "哪个博主，发来看看？", "time": "21:03"},
                {"sender": "我", "text": "没有把图片读进去", "time": "21:15"},
            ],
        )

    def test_recent_public_group_messages_reads_sqlite_text_field_correctly(self) -> None:
        """验证真实 SQLiteStore 返回的 text 字段能被群聊公开上下文完整读取（防 message_text 键名错位）。"""
        import tempfile
        from types import SimpleNamespace
        import scripts.agent_runtime_app as app_mod
        from mahjong_agent_runtime.stores.sqlite import SQLiteAgentStore

        with tempfile.TemporaryDirectory() as tmp:
            sqlite_store = SQLiteAgentStore(str(Path(tmp) / "test.sqlite3"))
            sqlite_store.upsert_channel_observation(
                {
                    "channel": "agent-wechat",
                    "source_message_id": "sql-m1",
                    "room_id": "53058355206@chatroom",
                    "sender_id": "wxid_owner",
                    "sender_name": "群成员",
                    "text": "@律 说话",
                    "message_type": "7",
                    "is_room": True,
                    "self_message": True,
                    "route_reason": "group_owner_reply_observed",
                    "received_at": "2026-12-21 23:57:39.255",
                }
            )
            sqlite_store.upsert_channel_observation(
                {
                    "channel": "agent-wechat",
                    "source_message_id": "sql-m2",
                    "room_id": "53058355206@chatroom",
                    "sender_id": "wxid_liu",
                    "sender_name": "律",
                    "text": "wsnd",
                    "message_type": "7",
                    "is_room": True,
                    "self_message": False,
                    "route_reason": "friends_casual_group_processed",
                    "received_at": "2026-12-21 23:57:48.235",
                }
            )
            history = app_mod._recent_public_group_messages_for_banter(
                runtime=SimpleNamespace(store=sqlite_store),
                room_id="53058355206@chatroom",
                conversation_id="wechaty:room:53058355206@chatroom",
                current_source_message_id="sql-m2",
            )
            self.assertEqual(history, [{"sender": "我", "text": "@律 说话", "time": "23:57"}])

    def test_stale_backlog_group_message_is_skipped_for_banter(self) -> None:
        """休眠唤醒或重连补读的过期历史群消息（>5 分钟）必须跳过闲聊回复，防止挖坟刷屏。"""
        import scripts.agent_runtime_app as app_mod

        now_dt = datetime(2026, 12, 22, 10, 0, 0, tzinfo=TZ)
        stale_payload = {"payload": {"createdAt": "2026-12-22T01:05:00+08:00"}}
        fresh_payload = {"payload": {"createdAt": "2026-12-22T09:59:30+08:00"}}
        is_stale, age = app_mod._is_stale_group_message_for_banter(stale_payload, max_age_seconds=300.0, current_time=now_dt)
        self.assertTrue(is_stale)
        self.assertGreater(age, 300.0)
        is_stale_fresh, _ = app_mod._is_stale_group_message_for_banter(fresh_payload, max_age_seconds=300.0, current_time=now_dt)
        self.assertFalse(is_stale_fresh)

    def test_private_user_message_prefers_native_wechat_created_at(self) -> None:
        """私聊 UserMessage.sent_at 应优先采用微信原生 createdAt（折算默认时区），缺失时再回退本机时间。"""
        import os
        from unittest.mock import patch
        import scripts.agent_runtime_app as app_mod

        base_payload = {
            "platform_name": "agent-wechat",
            "is_room": False,
            "self_message": False,
            "sender_id": "wxid_native_time_user",
            "sender_name": "熟客小王",
            "message_id": "msg-native-ts-1",
            "text": "今晚七点打吗",
            "message_type": 7,
            "payload": {
                "id": "msg-native-ts-1",
                "type": 1,
                "createdAt": "2026-12-22T01:05:30Z",
            },
        }
        with patch.dict(os.environ, {"MAHJONG_WECHATY_ROUTE_SCOPE": "all"}, clear=False):
            msg, _ = app_mod.build_wechaty_user_message(base_payload, channel="agent-wechat")
            self.assertIsNotNone(msg)
            assert msg is not None
            self.assertEqual(msg.sent_at, datetime(2026, 12, 22, 9, 5, 30, tzinfo=TZ))

            fallback_payload = {
                **base_payload,
                "message_id": "msg-native-ts-2",
                "payload": {"id": "msg-native-ts-2", "type": 1, "createdAt": "not-a-timestamp"},
            }
            before = app_mod.now()
            msg_fallback, _ = app_mod.build_wechaty_user_message(fallback_payload, channel="agent-wechat")
            after = app_mod.now()
            self.assertIsNotNone(msg_fallback)
            assert msg_fallback is not None
            self.assertGreaterEqual(msg_fallback.sent_at, before)
            self.assertLessEqual(msg_fallback.sent_at, after)

    def test_burst_cooldown_schedule_escalates_and_resets_after_window(self) -> None:
        """连发阻尼应按档位拉长冷却并在窗口过期后复位，避免群聊连刷成辩论机。"""
        tracker = GroupVibeCooldownTracker(
            min_seconds=15.0,
            min_messages_between=1,
            burst_window_seconds=300.0,
            burst_cooldown_schedule=(15.0, 90.0, 360.0),
        )
        room = "53058355206@chatroom"
        self.assertTrue(tracker.can_banter(room, now_monotonic=100.0))

        tracker.mark_sent(room, now_monotonic=100.0)
        tracker.record_group_message(room)
        self.assertFalse(tracker.can_banter(room, now_monotonic=110.0))
        self.assertTrue(tracker.can_banter(room, now_monotonic=116.0))

        tracker.mark_sent(room, now_monotonic=116.0)
        tracker.record_group_message(room)
        self.assertFalse(tracker.can_banter(room, now_monotonic=190.0))
        self.assertTrue(tracker.can_banter(room, now_monotonic=207.0))

        tracker.mark_sent(room, now_monotonic=207.0)
        tracker.record_group_message(room)
        self.assertFalse(tracker.can_banter(room, now_monotonic=500.0))
        self.assertTrue(tracker.can_banter(room, now_monotonic=570.0))

    def test_precheck_blocks_pure_punctuation_even_when_min_length_is_one(self) -> None:
        """纯标点消息（如单发问号）即使在允许单字的朋友群也应直接静默跳过。"""
        for text in ("？", "?", "...", "！！", "  。 "):
            ok, reason = precheck_group_vibe_candidate(text, min_length=1)
            self.assertFalse(ok, text)
            self.assertEqual(reason, "pure_punctuation")
        ok_word, _ = precheck_group_vibe_candidate("行", min_length=1)
        self.assertTrue(ok_word)

    def test_recent_group_messages_splits_stale_topic_gap_and_reuses_vision_cache(self) -> None:
        """群聊热窗口应按时间断层截断数小时前的旧话题，并整窗复用已缓存的识图摘要。"""
        import scripts.agent_runtime_app as app_mod

        room_id = "53058355206@chatroom"
        observations = [
            # 11:51 的旧话题，距 14:17 超过 45 分钟，应被时间断层切掉。
            {
                "source_message_id": "m-old",
                "sender_id": "u1",
                "sender_name": "老铁A",
                "text": "勾八AI",
                "received_at": "2026-12-24T11:51:00+08:00",
                "payload": {},
            },
            # 14:17 的新话题图片，已滑到倒数第 5 条，但命中缓存应零成本回填画面描述。
            {
                "source_message_id": "m-img",
                "sender_id": "u2",
                "sender_name": "老铁B",
                "text": "",
                "received_at": "2026-12-24T14:17:00+08:00",
                "payload": {"raw_payload": {"payload": {"type": 3, "createdAt": "2026-12-24T06:17:00Z"}}},
            },
            {
                "source_message_id": "m-t1",
                "sender_id": "u2",
                "sender_name": "老铁B",
                "text": "真的难绷",
                "received_at": "2026-12-24T14:18:00+08:00",
                "payload": {},
            },
            {
                "source_message_id": "m-t2",
                "sender_id": "u2",
                "sender_name": "老铁B",
                "text": "何不食肉糜现代版",
                "received_at": "2026-12-24T14:18:10+08:00",
                "payload": {},
            },
            {
                "source_message_id": "m-t3",
                "sender_id": "owner",
                "sender_name": "我",
                "self_message": True,
                "text": "打工度假还给发意外险不",
                "received_at": "2026-12-24T14:18:20+08:00",
                "payload": {},
            },
            {
                "source_message_id": "m-t4",
                "sender_id": "u3",
                "sender_name": "老铁C",
                "text": "真不是串吗",
                "received_at": "2026-12-24T14:18:40+08:00",
                "payload": {},
            },
        ]

        class _FakeStore:
            def list_channel_observations(self, *, room_id: str, limit: int = 20):
                return list(reversed(observations))[:limit]

        class _FakeRuntime:
            store = _FakeStore()

        app_mod._GROUP_VISION_SUMMARY_CACHE["m-img"] = "[图片] 画面：央视新闻评论区截图；图上文字：我真串不过央视新闻"
        try:
            recent = app_mod._recent_public_group_messages_for_banter(
                runtime=_FakeRuntime(),
                room_id=room_id,
                conversation_id=f"wechaty:room:{room_id}",
                limit=18,
                recognize_recent_images=False,
                reference_dt=datetime(2026, 12, 24, 14, 20, 0, tzinfo=TZ),
            )
        finally:
            app_mod._GROUP_VISION_SUMMARY_CACHE.pop("m-img", None)

        texts = [item["text"] for item in recent]
        self.assertNotIn("勾八AI", texts)
        self.assertEqual(len(texts), 5)
        self.assertIn("我真串不过央视新闻", texts[0])

    def test_group_vibe_debounce_gate_merges_burst_messages_to_latest(self) -> None:
        """群聊暖场防抖窗口内连发多条消息时，仅最后一条胜出评估，前序消息自动让位。"""
        import threading
        import time
        import scripts.agent_runtime_app as app_mod

        gate = app_mod.GroupVibeDebounceGate()
        room = "53058355206@chatroom"
        results: dict[int, bool] = {}

        def _worker(idx: int, start_delay: float) -> None:
            time.sleep(start_delay)
            results[idx] = gate.wait_and_claim(room, delay_seconds=0.08)

        threads = [
            threading.Thread(target=_worker, args=(1, 0.0)),
            threading.Thread(target=_worker, args=(2, 0.02)),
            threading.Thread(target=_worker, args=(3, 0.04)),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(results, {1: False, 2: False, 3: True})

    def test_group_vibe_debounce_gate_wakes_early_when_http_ingress_marks_newer_message(self) -> None:
        """同群串行消费时，HTTP 入站提前落库新消息应立刻唤醒前一条防抖线程让位释放锁。"""
        import threading
        import time
        import scripts.agent_runtime_app as app_mod

        gate = app_mod.GroupVibeDebounceGate()
        room = "53058355206@chatroom"
        gate.mark_arrived(room, "msg-1")

        def _incoming_msg2() -> None:
            time.sleep(0.03)
            gate.mark_arrived(room, "msg-2")

        t = threading.Thread(target=_incoming_msg2)
        t.start()
        t0 = time.monotonic()
        won_first = gate.wait_and_claim(room, delay_seconds=1.0, message_id="msg-1")
        elapsed = time.monotonic() - t0
        t.join()

        self.assertFalse(won_first)
        self.assertLess(elapsed, 0.4)
        self.assertTrue(gate.wait_and_claim(room, delay_seconds=0.05, message_id="msg-2"))

    def test_tag_scoped_owner_facts_only_visible_to_matching_contact_tags(self) -> None:
        """按 contact_tags 分层注入老板私域近况，未打标麻将客物理隔离零泄露。"""
        import json
        import tempfile
        from pathlib import Path
        from mahjong_agent_runtime.domains.group_friend_evolution import load_tag_scoped_owner_facts

        with tempfile.TemporaryDirectory() as tmp:
            facts_path = Path(tmp) / "tag-scoped-owner-facts.json"
            facts_path.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "tags": {
                            "股友": ["本人A股持仓示例标的A目前浮亏"],
                            "同校哥们": ["老家四川宜宾人"],
                        },
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            self.assertEqual(load_tag_scoped_owner_facts(facts_path, ["mahjong_player"]), [])
            self.assertEqual(load_tag_scoped_owner_facts(facts_path, []), [])
            matched = load_tag_scoped_owner_facts(facts_path, ["私人好友", "股友", "同校哥们"])
            self.assertEqual(len(matched), 2)
            self.assertIn("示例标的A", matched[0])
            self.assertIn("宜宾", matched[1])

    def test_repeated_short_spam_bait_skips_llm_after_self_reply(self) -> None:
        """群友轮流刷同一短词钓鱼且我方已表态过时，确定性静默退场，绝不重复调模型接茬。"""
        calls: list[int] = []

        class _BoomLLM:
            def complete(self, messages, *, trace_id: str, timeout_seconds: float) -> str:
                del messages, trace_id, timeout_seconds
                calls.append(1)
                return '{"should_reply": true, "reply_to_user": "这波团建我认了"}'

        res = evaluate_group_vibe_banter(
            llm_client=_BoomLLM(),
            room_id="room-spam@chatroom",
            room_role="friends_casual",
            current_text="pai",
            min_text_length=1,
            recent_public_messages=[
                {"sender": "群友A", "text": "pai", "time": "21:08"},
                {"sender": "我", "text": "？", "time": "21:08"},
                {"sender": "群友B", "text": "pai", "time": "21:14"},
                {"sender": "我", "text": "你们组队来是吧", "time": "21:14"},
            ],
        )
        self.assertFalse(res["should_reply"])
        self.assertEqual(res["reason"], "repeated_spam_bait")
        self.assertEqual(calls, [])

    def test_repeated_thread_media_md5_annotates_same_sticker(self) -> None:
        """同一会话重复收到相同字节指纹的表情包时，显式标注为同一个表情包避免模型误判为多张图。"""
        import scripts.agent_wechat_media as media_mod

        media_mod._RECENT_THREAD_MEDIA_MD5.clear()
        c1 = media_mod._record_thread_media_md5("wxid_demo", "abc123")
        c2 = media_mod._record_thread_media_md5("wxid_demo", "abc123")
        self.assertEqual(c1, 1)
        self.assertEqual(c2, 2)
        d1 = media_mod._annotate_repeated_media_description("sticker", "一只猫发呆", c1)
        d2 = media_mod._annotate_repeated_media_description("sticker", "一只猫发呆", c2)
        self.assertEqual(d1, "一只猫发呆")
        self.assertIn("同一个表情包", d2)
        self.assertIn("第2次发送", d2)


if __name__ == "__main__":
    unittest.main()
