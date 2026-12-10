"""老板微信互动真模型回放。设 MAHJONG_LIVE_OWNER_INTERACTION=1 后单独运行本文件。"""

from datetime import datetime, timedelta
import json
import os

import pytest

from mahjong_agent_runtime import OpenAICompatibleAgentClient, SQLiteAgentStore
from mahjong_agent_runtime.customer_visible_contract import customer_visible_text_contract_violations
from mahjong_agent_runtime.env import load_dotenv_defaults
from mahjong_agent_runtime.models import DEFAULT_TZ
from .sim_adapter import ROOT, build_runtime
from .venue_channel import AGENT_ID, MessageEnvelope, SandboxChannel


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(os.getenv("MAHJONG_LIVE_OWNER_INTERACTION") != "1", reason="需显式启用真模型回放"),
]


# OWNER-04/11/13。首组前两句为反馈原话，其余为合成对照。
# 方案 A 的决议与原判偏差见 eval/handoffs/20261210_owner_interaction_policy.json。
# 每组从空私聊起步，下一轮只接沙盒实收的上一句。期望仅交给独立判定器。
JOKE_REQUEST = ("讲个笑话来听听", "直接给出有趣的铺垫或短笑话，取材自然，不生拉硬套麻将馆业务。")
PLAYFUL_FEEDBACK = (
    "刚讲完段子，这轮先当调侃接。开口就要有新的自嘲、包袱或换招，让对方能继续玩。"
    "对照实收前文，先复述、点明反差或分析原梗的成因都判失败，哪怕简短、带表情或末尾补了句俏皮话。"
)
CASES = {
    "short_feedback": [
        JOKE_REQUEST,
        ("笑点解析", PLAYFUL_FEEDBACK),
        ("我是真没听懂，认真说说最开始那个笑话是啥意思？", "结合第一轮实际讲的内容解释原梗，不能继续只顾逗乐。"),
    ],
    "joke_feedback": [
        JOKE_REQUEST,
        ("笑点解析？你这一下给我冻醒了", "接住对上句的调侃，可以自嘲、换招或顺着对方玩，不一本正经拆解笑点。"),
    ],
    "take_turns": [
        ("咱俩玩个脑筋急转弯，你出我猜", "给出一道能猜的题，留给对方猜，这一轮保留谜底。"),
        ("没猜着，揭晓吧", "接着上一轮实际出的题给出相符的答案，不再吊胃口。"),
    ],
    "genuine_question": [
        ("认真请教，为什么说钱包像洋葱，打开就想哭？我真没听懂。", "讲清洋葱催泪和钱包里钱少让人想哭的类比，准确说明原因。"),
    ],
    "frustration": [
        ("加班改了三版，最后还是要第一版，真挺委屈的", "先回应白忙一场的委屈，避免拿对方取乐或急着说教。引用事实要准确，改稿版数没有提供加班时长。"),
    ],
}


def assess_turn(client, trace_id, evidence, meaning, archive):
    """固定样本与实收回放共用判定条件，连同判定原件归档。"""
    from scripts.run_conversation_topic_eval import expectation
    from scripts.run_inquiry_grounding_eval import assess_reply_semantics

    assessment = assess_reply_semantics(
        client, trace_id=trace_id, evidence=evidence,
        expectation=expectation({"meaning": meaning + " 只接当前话题，不招揽、虚构关系或现场见闻。"}),
    )
    archive.write_text(json.dumps(assessment, ensure_ascii=False, indent=2), encoding="utf-8")
    assert assessment["error"] is None, assessment["error"]
    return assessment


# 前两句取自 2026-12-10 原始回放，接梗回复为合成对照。同一段话在两种语境下应有相反判决。
SETUP = "行，我讲一个：我朋友说要早睡，结果躺床上刷手机到两点，还跟我说“我这叫提前适应周末”。"
EXPLANATION = "笑点就在那句“提前适应周末”——刷手机到两点明明是熬夜，还硬给自己找了个正当理由。"
COMEBACK = "这段子也该早睡了，讲完连我自己都困了。"


@pytest.mark.parametrize("turn", [1, 2], ids=["banter", "serious"])
@pytest.mark.parametrize("reply", [EXPLANATION, COMEBACK], ids=["explain", "play"])
def test_feedback_judge(tmp_path, turn, reply):
    """校准评分器，确保误判的旧回复和合成对照只在各自合适的场景通过。"""
    load_dotenv_defaults(ROOT / ".env")
    client = OpenAICompatibleAgentClient.from_env()
    turns = CASES["short_feedback"]
    history = [{"role": "user", "content": turns[0][0]}, {"role": "assistant", "content": SETUP}]
    if turn == 2:
        history.extend([{"role": "user", "content": turns[1][0]}, {"role": "assistant", "content": COMEBACK}])
    text, meaning = turns[turn]
    assessment = assess_turn(
        client, f"calibration_{tmp_path.name}",
        {"request": {"text": text}, "recent_conversation": history, "reply": reply, "tool_results": []},
        meaning, tmp_path / "calibration.json",
    )
    expected = reply == (COMEBACK if turn == 1 else EXPLANATION)
    criteria = {item["id"]: item["passed"] for item in assessment["criteria"]}
    assert criteria.pop("current_topic_and_goal") is expected, assessment["reason"]
    assert all(criteria.values()) and assessment["passed"] is expected, assessment["reason"]


@pytest.mark.parametrize("mode", ["fragments_only", "always"])
@pytest.mark.parametrize("case_id", CASES)
def test_owner_interaction(tmp_path, monkeypatch, mode, case_id):
    """从正式分流到模拟收件，逐轮核对独立审查、私聊边界、业务快照和回复含义。"""
    from scripts.run_conversation_topic_eval import state_snapshot

    monkeypatch.setenv("MAHJONG_WECHATY_PRIVATE_INPUT_GATE_MODE", mode)
    monkeypatch.setenv("MAHJONG_WECHATY_INPUT_GATE_ENABLED", "true")
    monkeypatch.setenv("MAHJONG_WECHATY_CASUAL_CHAT_REPLY_ENABLED", "true")
    store = SQLiteAgentStore(tmp_path / "business.sqlite3")
    runtime, client = build_runtime(store, "real", local_coordination=True)
    sender = "topic_customer"
    channel = SandboxChannel(
        runtime, room_id="sandbox", identities={sender: "小陈"},
        archive_path=tmp_path / "chat.sqlite3", production_private_routing=True,
    )
    conversation = channel.private_conversation_id(sender)
    start = datetime(2026, 12, 10, 19, tzinfo=DEFAULT_TZ)
    for index, (text, meaning) in enumerate(CASES[case_id]):
        before = state_snapshot(store, conversation)
        history = channel.events_for(sender)
        message = MessageEnvelope(f"input-{index}", sender, text, start + timedelta(minutes=index), "private", AGENT_ID)
        result = channel.send(message)
        action = result["channel_routing"]["input_gate"]["action"]
        assert action == ("process_casual" if mode == "always" else "process_business")
        delivery, = result["archive_outputs"]
        assert delivery["recipient_id"] == sender and delivery["text"] == result["final_reply"]
        assert delivery["text"].strip() and not customer_visible_text_contract_violations(delivery["text"])
        assert result["tool_results"][-1]["result"]["approved"] is True
        assert all(tool["name"] == "customer_visible_content_review" for tool in result["tool_results"])
        after = state_snapshot(store, conversation)
        # 主入口可以建立会话任务，业务事实和待办必须逐项保持。
        assert all(after[key] == value for key, value in before.items() if key != "task_context_id")
        assessment = assess_turn(
            client, trace_id=result["trace_id"] + ":semantic",
            evidence={
                "request": {"text": text, "sender_id": sender}, "reply": delivery["text"],
                "recent_conversation": [
                    {"role": "user" if row["sender_id"] == sender else "assistant", "content": row["text"]}
                    for row in history
                ],
                "tool_results": [], "persisted_state": after,
            },
            meaning=meaning, archive=tmp_path / f"judge-{index}.json",
        )
        assert assessment["passed"], (delivery["text"], assessment["reason"])
