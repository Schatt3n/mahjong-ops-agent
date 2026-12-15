"""验证 Runtime 侧微信私聊 typing 有界心跳会话与门禁边界。"""

from __future__ import annotations

import threading
import time
import unittest
from contextlib import nullcontext
from unittest.mock import patch

import scripts.agent_runtime_app as runtime_app
from mahjong_agent_runtime.models import UserMessage


def _make_message(
    *,
    conversation_id: str = "wechaty:contact:wxid_alice",
    metadata: dict | None = None,
) -> UserMessage:
    """构造最小化私聊/群聊测试消息。"""
    return UserMessage(
        conversation_id=conversation_id,
        sender_id="wxid_alice",
        sender_name="阿丽",
        text="今晚凑一桌吗",
        message_id="msg-1",
        metadata=metadata if metadata is not None else {
            "is_room": False,
            "native_reply_source": {"thread_id": "wxid_alice"},
        },
    )


class WechatTypingSessionTests(unittest.TestCase):
    """覆盖 typing 范围门禁、有界续期、快速退出不闪烁、异常与竞态清理。"""

    def test_scope_gate_only_enables_agent_wechat_direct_chat(self) -> None:
        direct_msg = _make_message()
        room_flag_msg = _make_message(metadata={"is_room": True, "native_reply_source": {"thread_id": "wxid_alice"}})
        room_id_msg = _make_message(
            conversation_id="wechaty:room:100@chatroom",
            metadata={"is_room": False, "native_reply_source": {"thread_id": "100@chatroom"}},
        )
        wecom_room_msg = _make_message(
            conversation_id="wechaty:contact:200@im.chatroom",
            metadata={"is_room": False},
        )

        env = {
            "MAHJONG_WECHAT_TYPING_ENABLED": "true",
            "MAHJONG_WECHATY_OUTBOUND_BASE_URL": "http://127.0.0.1:8793",
            "MAHJONG_WECHATY_CONTROL_TRANSPORT": "",
        }
        with patch.dict("os.environ", env, clear=False):
            session = runtime_app.wechat_typing_scope(direct_msg, channel="agent-wechat")
            self.assertIsInstance(session, runtime_app.WechatTypingSession)
            self.assertEqual(session.thread_id, "wxid_alice")

            self.assertIsInstance(runtime_app.wechat_typing_scope(direct_msg, channel="wechaty"), type(nullcontext()))
            self.assertIsInstance(runtime_app.wechat_typing_scope(direct_msg, channel="api"), type(nullcontext()))
            self.assertIsInstance(runtime_app.wechat_typing_scope(room_flag_msg, channel="agent-wechat"), type(nullcontext()))
            self.assertIsInstance(runtime_app.wechat_typing_scope(room_id_msg, channel="agent-wechat"), type(nullcontext()))
            self.assertIsInstance(runtime_app.wechat_typing_scope(wecom_room_msg, channel="agent-wechat"), type(nullcontext()))

        with patch.dict("os.environ", {**env, "MAHJONG_WECHAT_TYPING_ENABLED": "false"}, clear=False):
            self.assertIsInstance(runtime_app.wechat_typing_scope(direct_msg, channel="agent-wechat"), type(nullcontext()))

        with patch.dict("os.environ", {**env, "MAHJONG_WECHATY_CONTROL_TRANSPORT": "bridge"}, clear=False):
            self.assertIsInstance(runtime_app.wechat_typing_scope(direct_msg, channel="agent-wechat"), type(nullcontext()))

        with patch.dict("os.environ", {**env, "MAHJONG_WECHATY_OUTBOUND_BASE_URL": ""}, clear=False):
            self.assertIsInstance(runtime_app.wechat_typing_scope(direct_msg, channel="agent-wechat"), type(nullcontext()))

    def test_fast_completion_emits_no_typing_requests(self) -> None:
        events: list[tuple[str, bool]] = []

        def fake_sender(thread_id: str, *, active: bool, timeout_seconds: float) -> dict:
            events.append((thread_id, active))
            return {"ok": True, "skipped": False}

        session = runtime_app.WechatTypingSession(
            "wxid_alice",
            sender=fake_sender,
            initial_delay_seconds=0.3,
            refresh_interval_seconds=0.1,
            max_duration_seconds=1.0,
            async_stop=False,
        )
        with session:
            time.sleep(0.02)
        session.wait_finished()
        self.assertEqual(events, [])

    def test_bounded_refresh_and_stop_on_exit(self) -> None:
        events: list[tuple[str, bool]] = []

        def fake_sender(thread_id: str, *, active: bool, timeout_seconds: float) -> dict:
            events.append((thread_id, active))
            return {"ok": True, "skipped": False}

        session = runtime_app.WechatTypingSession(
            "wxid_alice",
            sender=fake_sender,
            initial_delay_seconds=0.0,
            refresh_interval_seconds=0.05,
            max_duration_seconds=0.14,
            async_stop=False,
        )
        with session:
            # 等待超过硬上限，确认不会无限续期。
            time.sleep(0.28)
        session.wait_finished()

        start_calls = [item for item in events if item[1] is True]
        stop_calls = [item for item in events if item[1] is False]
        self.assertGreaterEqual(len(start_calls), 2)
        self.assertLessEqual(len(start_calls), 4)
        self.assertEqual(stop_calls, [("wxid_alice", False)])

    def test_exception_still_clears_typing_and_propagates_error(self) -> None:
        events: list[bool] = []
        started = threading.Event()

        def fake_sender(thread_id: str, *, active: bool, timeout_seconds: float) -> dict:
            events.append(active)
            if active:
                started.set()
            return {"ok": True, "skipped": False}

        session = runtime_app.WechatTypingSession(
            "wxid_alice",
            sender=fake_sender,
            initial_delay_seconds=0.0,
            refresh_interval_seconds=0.5,
            max_duration_seconds=2.0,
            async_stop=False,
        )
        with self.assertRaisesRegex(RuntimeError, "boom"):
            with session:
                self.assertTrue(started.wait(timeout=1.0))
                raise RuntimeError("boom")
        session.wait_finished()
        self.assertEqual(events, [True, False])

    def test_adapter_skipped_stops_refresh_and_skips_stop(self) -> None:
        events: list[bool] = []
        called = threading.Event()

        def fake_sender(thread_id: str, *, active: bool, timeout_seconds: float) -> dict:
            events.append(active)
            called.set()
            return {"ok": True, "skipped": True, "reason": "auto_send_disabled"}

        session = runtime_app.WechatTypingSession(
            "wxid_alice",
            sender=fake_sender,
            initial_delay_seconds=0.0,
            refresh_interval_seconds=0.05,
            max_duration_seconds=0.5,
            async_stop=False,
        )
        with session:
            self.assertTrue(called.wait(timeout=1.0))
            time.sleep(0.15)
        session.wait_finished()
        self.assertEqual(events, [True])

    def test_network_failure_is_swallowed_without_blocking(self) -> None:
        attempts = 0
        called = threading.Event()

        def failing_sender(thread_id: str, *, active: bool, timeout_seconds: float) -> dict:
            nonlocal attempts
            attempts += 1
            called.set()
            raise OSError("adapter down")

        session = runtime_app.WechatTypingSession(
            "wxid_alice",
            sender=failing_sender,
            initial_delay_seconds=0.0,
            refresh_interval_seconds=0.5,
            max_duration_seconds=1.0,
            async_stop=False,
        )
        with session:
            self.assertTrue(called.wait(timeout=1.0))
        session.wait_finished()
        self.assertGreaterEqual(attempts, 1)

    def test_inflight_start_sends_late_stop_when_exited_early(self) -> None:
        events: list[bool] = []
        entered_sender = threading.Event()
        release_sender = threading.Event()

        def slow_sender(thread_id: str, *, active: bool, timeout_seconds: float) -> dict:
            events.append(active)
            if active:
                entered_sender.set()
                release_sender.wait(timeout=1.0)
            return {"ok": True, "skipped": False}

        session = runtime_app.WechatTypingSession(
            "wxid_alice",
            sender=slow_sender,
            initial_delay_seconds=0.0,
            refresh_interval_seconds=0.5,
            max_duration_seconds=2.0,
            async_stop=False,
        )
        with session:
            self.assertTrue(entered_sender.wait(timeout=1.0))
        release_sender.set()
        session.wait_finished()
        self.assertEqual(events, [True, False])


if __name__ == "__main__":
    unittest.main()
