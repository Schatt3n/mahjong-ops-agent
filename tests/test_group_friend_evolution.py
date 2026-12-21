"""普通朋友群角色隔离、老板兴趣画像投影与旁路自进化闭环单元测试。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from mahjong_agent_runtime.domains.group_friend_evolution import (
    GroupFriendEvolutionTracker,
    get_group_room_role,
    load_distilled_evolution_lessons,
    load_owner_interest_hints,
    run_sidecar_group_reflection,
)


class _StubEvolutionLLM:
    """按调用顺序返回预设 JSON 的桩模型。"""

    def __init__(self, responses: list[dict]) -> None:
        self._responses = list(responses)
        self.calls: list[list[dict]] = []

    def complete(self, messages, *, trace_id: str, timeout_seconds: float) -> str:
        del trace_id, timeout_seconds
        self.calls.append(messages)
        item = self._responses.pop(0) if self._responses else {}
        return json.dumps(item, ensure_ascii=False)


class GroupFriendEvolutionTests(unittest.TestCase):
    """覆盖朋友群角色读取、兴趣画像投影、疑似露馅触发与去重蒸馏落盘。"""

    def test_room_role_defaults_to_mahjong_venue_and_loads_friends_casual(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            roles_path = Path(tmp) / "group-room-roles.json"
            roles_path.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "rooms": {
                            "53058355206@chatroom": {
                                "room_name": "珂颜乐色2.0",
                                "role": "friends_casual",
                                "cooldown_seconds": 0,
                                "evolution_enabled": True,
                            }
                        },
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            friends_cfg = get_group_room_role(roles_path, "53058355206@chatroom")
            self.assertEqual(friends_cfg["role"], "friends_casual")
            self.assertEqual(friends_cfg["cooldown_seconds"], 0)
            self.assertTrue(friends_cfg["evolution_enabled"])

            default_cfg = get_group_room_role(roles_path, "other-mahjong@chatroom")
            self.assertEqual(default_cfg["role"], "mahjong_venue")
            self.assertFalse(default_cfg["evolution_enabled"])

    def test_owner_interest_hints_projection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            overlay = Path(tmp) / "owner-replies-v1.json"
            overlay.write_text(
                json.dumps(
                    {
                        "persona_dimensions": [
                            {"trait": "探索欲与好奇心", "guidance": "对赚钱门道、新鲜事和AI技术感兴趣。"},
                            {"trait": "幽默与接梗快", "guidance": "爱自嘲或反损。"},
                        ]
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            hints = load_owner_interest_hints(overlay)
            self.assertEqual(len(hints), 2)
            self.assertIn("探索欲与好奇心", hints[0])

    def test_sidecar_reflection_triggers_on_suspect_ai_and_distills_lessons(self) -> None:
        tracker = GroupFriendEvolutionTracker(observation_ttl_seconds=600.0)
        tracker.record_agent_group_reply(
            room_id="53058355206@chatroom",
            room_name="珂颜乐色2.0",
            reply_text="哪个博主，发来看看？",
            context_messages=[{"sender": "林少龙", "text": "这个博主挺好玩的"}],
            now_monotonic=100.0,
        )
        # 普通单句不立即触发，疑似露馅词（假人）立即触发复盘快照且同一回复不重复触发。
        snap = tracker.collect_reflection_snapshot(
            room_id="53058355206@chatroom",
            sender="林少龙",
            text="你是几把假人",
            is_owner_intervention=False,
            now_monotonic=130.0,
        )
        self.assertIsNotNone(snap)
        self.assertEqual(snap["trigger"], "suspect_ai_feedback")
        self.assertIsNone(
            tracker.collect_reflection_snapshot(
                room_id="53058355206@chatroom",
                sender="林少龙",
                text="又说假人",
                is_owner_intervention=False,
                now_monotonic=140.0,
            )
        )

        with tempfile.TemporaryDirectory() as tmp:
            lessons_path = Path(tmp) / "group-evolution-lessons.jsonl"
            state_path = Path(tmp) / "group-evolution-state.json"
            stub = _StubEvolutionLLM(
                [
                    {
                        "exposed_as_ai": True,
                        "reaction_type": "exposed_ai",
                        "why_exposed": "群友刚发了图但未读图内容，还反问发来看看导致露馅。",
                        "avoid_next_time": "没看清前文图片或视频内容时不要反问发来看看，直接闭嘴或先看图。",
                    }
                ]
            )
            record = run_sidecar_group_reflection(
                snapshot=snap,
                llm_client=stub,
                lessons_jsonl_path=lessons_path,
                state_path=state_path,
                trace_id="test-evo",
            )
            self.assertIsNotNone(record)
            self.assertTrue(record["exposed_as_ai"])
            self.assertTrue(lessons_path.is_file())
            distilled = load_distilled_evolution_lessons(state_path)
            self.assertEqual(len(distilled), 1)
            self.assertIn("没看清前文图片", distilled[0])


if __name__ == "__main__":
    unittest.main()
