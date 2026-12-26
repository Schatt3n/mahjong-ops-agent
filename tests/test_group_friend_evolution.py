"""普通朋友群角色隔离、老板兴趣画像投影与旁路自进化闭环单元测试。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from mahjong_agent_runtime.domains.group_friend_evolution import (
    GroupFriendEvolutionTracker,
    GroupMoodStateTracker,
    get_group_room_role,
    load_distilled_evolution_lessons,
    load_owner_dynamic_interests,
    load_owner_interest_hints,
    load_room_member_aliases,
    record_owner_group_speech_and_maybe_summarize,
    run_sidecar_group_reflection,
)
from mahjong_agent_runtime.domains.group_vibe_banter import precheck_group_vibe_candidate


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
                                "room_background": "大学四川老铁吹水群，平时互损玩梗。",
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
            self.assertIn("四川老铁", friends_cfg["room_background"])
            self.assertEqual(friends_cfg["cooldown_seconds"], 0)
            self.assertTrue(friends_cfg["evolution_enabled"])

            default_cfg = get_group_room_role(roles_path, "other-mahjong@chatroom")
            self.assertEqual(default_cfg["role"], "mahjong_venue")
            self.assertEqual(default_cfg["room_background"], "")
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

    def test_owner_interest_hints_loads_caps_persona_traits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            friends_cfg = Path(tmp) / "friends-casual-examples.json"
            friends_cfg.write_text(
                json.dumps(
                    {
                        "style_notes": ["本人基础身份：王杰。"],
                        "persona_traits": [
                            {
                                "trait": "追问判断依据",
                                "weight": 0.95,
                                "when": "结论变了时追问依据",
                                "suppress": "证据已解释清楚",
                            },
                            {
                                "trait": "用互损确认默契",
                                "weight": 0.35,
                                "when": "双方正在接梗时短回一句",
                                "suppress": "对方求助或真烦",
                            },
                        ],
                        "dialogue_examples": [
                            {"tag": "凑热闹", "context": "朋友聊新房", "reply": "这周我就来"},
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            hints = load_owner_interest_hints(None, friends_style_path=friends_cfg)
            joined = "\n".join(hints)
            self.assertIn("性格激活原则", joined)
            self.assertIn("性格维度[追问判断依据|基线0.95]", joined)
            self.assertIn("激活=结论变了时追问依据；抑制=证据已解释清楚", joined)
            self.assertIn("性格维度[用互损确认默契|基线0.35]", joined)
            self.assertIn("真人范例(凑热闹)：朋友聊新房 -> 这周我就来", joined)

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

    def test_owner_critique_still_triggers_reflection_after_peer_feedback(self) -> None:
        """群友已触发过一次复盘后，老板随后亲自在群里点评仍应独立触发高权重 owner_critique 复盘。"""
        tracker = GroupFriendEvolutionTracker(observation_ttl_seconds=900.0)
        tracker.record_agent_group_reply(
            room_id="53058355206@chatroom",
            room_name="珂颜乐色2.0",
            reply_text="谁绑他了，他自己赖着不走[抠鼻]",
            context_messages=[{"sender": "罗睿", "text": "哪个喊你把杰哥绑起的？"}],
            now_monotonic=100.0,
        )
        peer_snap = tracker.collect_reflection_snapshot(
            room_id="53058355206@chatroom",
            sender="罗睿",
            text="你是假人吧，自己不认识自己",
            is_owner_intervention=False,
            now_monotonic=120.0,
        )
        self.assertIsNotNone(peer_snap)
        self.assertEqual(peer_snap["trigger"], "suspect_ai_feedback")

        # 老板 3 分钟后在群里点评，依然能够独立触发一次 owner_critique 复盘。
        owner_snap = tracker.collect_reflection_snapshot(
            room_id="53058355206@chatroom",
            sender="我",
            text="笑死，AI没意识到自己真名叫王杰",
            is_owner_intervention=True,
            now_monotonic=300.0,
        )
        self.assertIsNotNone(owner_snap)
        self.assertEqual(owner_snap["trigger"], "owner_critique")
        self.assertEqual(len(owner_snap["followups"]), 2)
        self.assertTrue(owner_snap["followups"][-1]["is_owner_intervention"])

    def test_owner_group_speech_harvests_and_merges_dynamic_interests(self) -> None:
        """老板在朋友群主动发言攒够 4 条后自动提炼兴趣话题，并自动并入 owner_persona_hints。"""
        with tempfile.TemporaryDirectory() as tmp:
            samples_path = Path(tmp) / "owner-interest-samples.jsonl"
            topics_path = Path(tmp) / "owner-interest-topics.json"
            overlay_path = Path(tmp) / "owner-replies-v1.json"
            overlay_path.write_text(
                json.dumps(
                    {"persona_dimensions": [{"trait": "本人身份与称呼", "guidance": "我叫王杰，常被叫杰哥。"}]},
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            stub = _StubEvolutionLLM(
                [{"topics": ["量化交易与尾盘量能", "AI Agent 与群聊拟真", "大厂职场与八卦"]}]
            )
            speeches = [
                "早上我就说今天量能不对劲",
                "这波量化抢筹太狠了，散户根本追不上",
                "我在给我的微信Agent加群聊自进化功能",
                "阿里P6现在卷得也太离谱了吧",
            ]
            topics: list[str] = []
            for idx, text in enumerate(speeches):
                topics = record_owner_group_speech_and_maybe_summarize(
                    room_id="51595357390@chatroom",
                    room_name="天才交易员",
                    text=text,
                    context_before=[{"sender": "群友", "text": f"前文{idx}"}],
                    samples_jsonl_path=samples_path,
                    topics_path=topics_path,
                    llm_client=stub,
                    trace_id=f"t-{idx}",
                )
            self.assertEqual(len(stub.calls), 1)
            self.assertEqual(topics, ["量化交易与尾盘量能", "AI Agent 与群聊拟真", "大厂职场与八卦"])
            self.assertEqual(load_owner_dynamic_interests(topics_path), topics)
            merged = load_owner_interest_hints(overlay_path, dynamic_topics_path=topics_path)
            self.assertTrue(any("量化交易与尾盘量能" in item for item in merged))

    def test_room_member_aliases_isolated_per_room_and_single_char_allowed(self) -> None:
        """验证旁路复盘沉淀的群成员外号事实按群严格隔离，且 min_length=1 允许单字/双字进模型评估。"""
        self.assertEqual(precheck_group_vibe_candidate("人机", min_length=1), (True, "ok"))
        self.assertEqual(precheck_group_vibe_candidate("滚", min_length=1), (True, "ok"))
        self.assertEqual(precheck_group_vibe_candidate("人机", min_length=3), (False, "too_short"))

        with tempfile.TemporaryDirectory() as tmp:
            lessons_path = Path(tmp) / "lessons.jsonl"
            state_path = Path(tmp) / "state.json"
            stub = _StubEvolutionLLM(
                [
                    {
                        "exposed_as_ai": True,
                        "reaction_type": "awkward_context",
                        "why_exposed": "把群友外号认成自己",
                        "avoid_next_time": "陌生缩写不确认时别认领为自己",
                        "member_alias_facts": ["jfgg = 刘峻甫（律），不是我本人"],
                    }
                ]
            )
            run_sidecar_group_reflection(
                snapshot={
                    "room_id": "room-a@chatroom",
                    "room_name": "测试群A",
                    "trigger": "owner_critique",
                    "agent_reply": "睡不着",
                    "context_before": [{"sender": "Eric", "text": "jfgg怎么还不睡"}],
                    "followups": [{"sender": "我(本人介入/点评)", "text": "jfgg是指刘峻甫", "is_owner_intervention": True}],
                },
                llm_client=stub,
                lessons_jsonl_path=lessons_path,
                state_path=state_path,
                trace_id="test-alias",
            )
            self.assertEqual(load_room_member_aliases(state_path, "room-a@chatroom"), ["jfgg = 刘峻甫（律），不是我本人"])
            self.assertEqual(load_room_member_aliases(state_path, "room-b@chatroom"), [])

    def test_alias_merge_filters_noise_and_deduplicates_subject_and_owner_window_caps_at_4m(self) -> None:
        """验证外号沉淀过滤空洞噪声并按称呼主体去重，且超过 4 分钟的老板发言不再错误归因到旧回复。"""
        tracker = GroupFriendEvolutionTracker(observation_ttl_seconds=900.0)
        tracker.record_agent_group_reply(
            room_id="room-c@chatroom",
            room_name="测试群C",
            reply_text="这视频有点东西",
            context_messages=[{"sender": "群友A", "text": "[分享链接]"}],
            now_monotonic=100.0,
        )
        # 超过 4 分钟（240s）后老板在其他话题发问号，不应错误归因到 5 分钟前的视频回复。
        self.assertIsNone(
            tracker.collect_reflection_snapshot(
                room_id="room-c@chatroom",
                sender="我",
                text="？",
                is_owner_intervention=True,
                now_monotonic=400.0,
            )
        )

        with tempfile.TemporaryDirectory() as tmp:
            lessons_path = Path(tmp) / "lessons.jsonl"
            state_path = Path(tmp) / "state.json"
            stub = _StubEvolutionLLM(
                [
                    {
                        "exposed_as_ai": False,
                        "reaction_type": "natural_accepted",
                        "why_exposed": "",
                        "avoid_next_time": "",
                        "member_alias_facts": [
                            "尖哥 = tk421，群友不是本人",
                            "尖哥：群成员，写Python",
                            "无映射结构的纯描述废话",
                        ],
                    }
                ]
            )
            run_sidecar_group_reflection(
                snapshot={
                    "room_id": "room-c@chatroom",
                    "room_name": "测试群C",
                    "trigger": "owner_critique",
                    "agent_reply": "收到",
                    "context_before": [],
                    "followups": [],
                },
                llm_client=stub,
                lessons_jsonl_path=lessons_path,
                state_path=state_path,
                trace_id="test-alias-dedup",
            )
            aliases = load_room_member_aliases(state_path, "room-c@chatroom")
            self.assertEqual(aliases, ["尖哥 = tk421，群友不是本人"])

    def test_group_mood_state_tracker_carries_feeling_and_expires_after_ttl(self) -> None:
        """验证老铁群情绪余温：跨时区正确折算本地作息，有效情绪在 TTL 内保留、过期后自动回落作息底色。"""
        from datetime import datetime, timedelta, timezone

        tz_cn = timezone(timedelta(hours=8))
        tracker = GroupMoodStateTracker(default_ttl_seconds=600.0)
        # 2026-12-25 为周五，UTC 06:30 折算东八区 14:30，应命中工作日下午而非清晨或周末。
        base_utc = tracker.get_mood_context("room-mood@chatroom", current_time=datetime(2026, 12, 25, 6, 30, tzinfo=timezone.utc), now_monotonic=100.0)
        self.assertIn("工作日下午（上班时段）", base_utc)
        self.assertNotIn("情绪余温", base_utc)
        # 2026-12-26 为周六，同为 14:30 应命中周末下午。
        weekend_ctx = tracker.get_mood_context("room-mood@chatroom", current_time=datetime(2026, 12, 26, 14, 30, tzinfo=tz_cn), now_monotonic=100.0)
        self.assertIn("周末下午", weekend_ctx)
        self.assertNotIn("上班", weekend_ctx)

        self.assertFalse(tracker.record_feeling("room-mood@chatroom", "   ", now_monotonic=100.0))
        self.assertTrue(tracker.record_feeling("room-mood@chatroom", "刚亏钱有点自嘲", now_monotonic=100.0))

        active = tracker.get_mood_context("room-mood@chatroom", current_time=datetime(2026, 12, 25, 14, 35, tzinfo=tz_cn), now_monotonic=400.0)
        self.assertIn("刚亏钱有点自嘲", active)

        expired = tracker.get_mood_context("room-mood@chatroom", current_time=datetime(2026, 12, 25, 14, 50, tzinfo=tz_cn), now_monotonic=800.0)
        self.assertNotIn("刚亏钱有点自嘲", expired)

        # 验证 @老板群名片（含微信携带的 \x7f 控制字符）放行，@具体他人 仍然拦截。
        self.assertEqual(
            precheck_group_vibe_candidate("@ 李洋-187 说话！心情咋样?", self_mention_names=["李洋-187"]),
            (True, "ok"),
        )
        self.assertEqual(
            precheck_group_vibe_candidate("@\x7f 李洋-187-制导-kling-25级-300万\u2005跳槽有背调没得", self_mention_names=["李洋-187-制导-kling-25级-300万"]),
            (True, "ok"),
        )
        self.assertEqual(
            precheck_group_vibe_candidate("@张三 说话！", self_mention_names=["李洋-187"]),
            (False, "mentions_specific_person"),
        )
        # 纯不可见空白昵称且无群名片时，依赖微信底层结构化 mentions_self / mentioned_user_ids 精确判定。
        self.assertEqual(
            precheck_group_vibe_candidate(
                "@\x7f\u2005今晚打牌不",
                self_mention_names=[],
                mentions_self=True,
                mentioned_user_ids=["wxid_owner_blank"],
            ),
            (True, "ok"),
        )
        self.assertEqual(
            precheck_group_vibe_candidate(
                "@\x7f\u2005今晚打牌不",
                self_mention_names=[],
                mentions_self=False,
                mentioned_user_ids=["wxid_other_blank"],
            ),
            (False, "mentions_specific_person"),
        )


if __name__ == "__main__":
    unittest.main()
