"""微信自聊/filehelper 旁路与老板多维画像周期性综合单测。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from mahjong_agent_runtime.domains.owner_self_chat_sidecar import (
    handle_owner_self_chat_command,
    is_owner_self_chat_thread,
)
from mahjong_agent_runtime.domains.owner_voice_harvester import maybe_synthesize_owner_persona
from mahjong_agent_runtime.stores.memory import InMemoryAgentStore


class _StubLLM:
    """与 AgentLLMClient.complete 真实签名一致的桩模型。"""

    def __init__(self, content: str) -> None:
        self._content = content

    def complete(self, messages, *, trace_id: str, timeout_seconds: float) -> str:
        del messages, trace_id, timeout_seconds
        return self._content


class OwnerSelfChatSidecarTests(unittest.TestCase):
    """验证快捷急停、自聊记熟客特征、调风格、防回声与多维画像综合。"""

    def test_thread_detection_and_echo_guard(self) -> None:
        self.assertTrue(is_owner_self_chat_thread("filehelper", own_username="wxid_me"))
        self.assertTrue(is_owner_self_chat_thread("wxid_me", own_username="wxid_me"))
        self.assertFalse(is_owner_self_chat_thread("wxid_friend", own_username="wxid_me"))

        # 系统自己发出的 [旁路] 确认回执必须忽略，防止回声死循环。
        res = handle_owner_self_chat_command(
            text="[旁路] 已暂停自动回复",
            store=InMemoryAgentStore(),
            llm_client=None,
            overlay_path=None,
            resolve_contact=lambda _: [],
            set_auto_send=lambda _: True,
            set_send_channel=lambda _: True,
            get_health=lambda: {},
        )
        self.assertEqual(res.action, "ignored")
        self.assertEqual(res.ack_text, "")

    def test_deterministic_mobile_control_switches(self) -> None:
        state = {"auto": True, "channel": True}

        r_pause = handle_owner_self_chat_command(
            text="停",
            store=InMemoryAgentStore(),
            llm_client=None,
            overlay_path=None,
            resolve_contact=lambda _: [],
            set_auto_send=lambda en: (state.__setitem__("auto", en) or True),
            set_send_channel=lambda en: (state.__setitem__("channel", en) or True),
            get_health=lambda: {"auto_send_reply": state["auto"], "send_channel_enabled": state["channel"]},
        )
        self.assertEqual(r_pause.action, "pause_auto_send")
        self.assertFalse(state["auto"])
        self.assertIn("已暂停自动回复", r_pause.ack_text)

        r_emergency = handle_owner_self_chat_command(
            text="急停",
            store=InMemoryAgentStore(),
            llm_client=None,
            overlay_path=None,
            resolve_contact=lambda _: [],
            set_auto_send=lambda en: (state.__setitem__("auto", en) or True),
            set_send_channel=lambda en: (state.__setitem__("channel", en) or True),
            get_health=lambda: {},
        )
        self.assertEqual(r_emergency.action, "emergency_stop")
        self.assertTrue(state["channel"])  # 先发完回执再由回调断总闸
        assert r_emergency.post_ack_callback is not None
        r_emergency.post_ack_callback()
        self.assertFalse(state["channel"])

    def test_takeover_command_routes_group_direct_and_auto(self) -> None:
        calls: list[tuple[str, str, bool]] = []

        def _fake_toggle(kind: str, query: str, enabled: bool) -> tuple[bool, str]:
            calls.append((kind, query, enabled))
            return True, f"{kind}:{query}:{enabled}"

        for text, expected in [
            ("接管测试吹水群 2.0", ("auto", "测试吹水群 2.0", True)),
            ("接管群测试吹水群", ("group", "测试吹水群", True)),
            ("取消接管群 测试吹水群2.0", ("group", "测试吹水群2.0", False)),
            ("接管私聊 老张", ("direct", "老张", True)),
            ("停止接管老张的聊天", ("auto", "老张", False)),
        ]:
            res = handle_owner_self_chat_command(
                text=text,
                store=InMemoryAgentStore(),
                llm_client=None,
                overlay_path=None,
                resolve_contact=lambda _: [],
                set_auto_send=lambda _: True,
                set_send_channel=lambda _: True,
                get_health=lambda: {},
                toggle_takeover=_fake_toggle,
            )
            self.assertEqual(calls[-1], expected)
            self.assertIn("[旁路]", res.ack_text)

    def test_record_customer_memory_and_ambiguous_guard(self) -> None:
        store = InMemoryAgentStore()
        stub = _StubLLM(
            json.dumps(
                {
                    "action": "record_customer_memory",
                    "target_name": "毁风",
                    "facts": [
                        {
                            "content": "只打无烟杭麻",
                            "tier": "core",
                            "category": "preference",
                            "expires_in_days": None,
                        },
                        {
                            "content": "最近去北京出差一周",
                            "tier": "episodic",
                            "category": "status",
                            "expires_in_days": 10,
                        },
                    ],
                    "rule": "",
                },
                ensure_ascii=False,
            )
        )
        res = handle_owner_self_chat_command(
            text="记一下，毁风只打无烟杭麻，最近去北京出差一周",
            store=store,
            llm_client=stub,
            overlay_path=None,
            resolve_contact=lambda q: [{"customer_id": "wxid_huifeng", "display_name": "毁风。。。"}] if "毁风" in q else [],
            set_auto_send=lambda _: True,
            set_send_channel=lambda _: True,
            get_health=lambda: {},
        )
        self.assertEqual(res.action, "record_customer_memory")
        self.assertIn("已记下 毁风。。。", res.ack_text)
        facts = store.list_customer_memory_facts("wxid_huifeng", active_only=True)
        self.assertEqual(len(facts), 2)
        self.assertTrue(all(f.source_role == "owner_confirmed" for f in facts))

        # 重名歧义绝不瞎写。
        res_ambig = handle_owner_self_chat_command(
            text="记一下，毁风只打无烟",
            store=store,
            llm_client=stub,
            overlay_path=None,
            resolve_contact=lambda _: [
                {"customer_id": "wxid_1", "display_name": "毁风1"},
                {"customer_id": "wxid_2", "display_name": "毁风2"},
            ],
            set_auto_send=lambda _: True,
            set_send_channel=lambda _: True,
            get_health=lambda: {},
        )
        self.assertEqual(res_ambig.action, "record_customer_memory_ambiguous")
        self.assertIn("重名", res_ambig.ack_text)

    def test_periodic_persona_synthesis_updates_overlay_and_logs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            overlay = Path(tmpdir) / "owner-replies-v1.json"
            overlay.write_text(
                json.dumps(
                    {
                        "version": 3,
                        "persona_dimensions": [{"trait": "幽默", "guidance": "平时爱接梗"}],
                        "examples": [
                            {
                                "domain": "casual",
                                "scenario": f"日常场景{i}",
                                "customer_said": f"问题{i}",
                                "good": f"回复{i}",
                                "auto_harvested": True,
                            }
                            for i in range(12)
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            stub = _StubLLM(
                json.dumps(
                    {
                        "should_update": True,
                        "summary": "新增对新事物与投资话题的强烈探索欲",
                        "persona_dimensions": [
                            {"trait": "探索欲与好奇心", "guidance": "遇到不懂的新鲜事爱追问原理和赚钱门道"},
                            {"trait": "幽默接梗", "guidance": "熟人之间嘴松爱抖机灵"},
                        ],
                    },
                    ensure_ascii=False,
                )
            )
            out = maybe_synthesize_owner_persona(llm_client=stub, overlay_path=overlay, min_new_samples=12)
            self.assertTrue(out["updated"])
            saved = json.loads(overlay.read_text(encoding="utf-8"))
            self.assertEqual(saved["persona_last_synthesized_auto_count"], 12)
            traits = [item["trait"] for item in saved["persona_dimensions"]]
            # 原有手工维度“幽默”不被静默删除，同时新增综合出的新维度。
            self.assertIn("幽默", traits)
            self.assertIn("探索欲与好奇心", traits)
            self.assertTrue((Path(tmpdir) / "owner-persona-synthesis.jsonl").is_file())


if __name__ == "__main__":
    unittest.main()
