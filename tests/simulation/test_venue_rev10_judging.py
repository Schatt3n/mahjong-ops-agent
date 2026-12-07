"""用第十轮的原来话、送达及业务时钟验证营业评审能正确看到因果与观察范围。"""

import json

import pytest

from .test_venue_judging import _JudgeClient, _chat, _turn
from .venue_actors import SemanticJudge
from .venue_judging import _rolling_citation_instructions, prepare_dialogue_review, review_dialogue


# 2026-11-25-real-630dea90f4 的聊天账本节选，序号仅标记原始档案位置。
_EXCHANGES = (
    ("0437", (31, 32, 36, 37), ("2026-11-25T11:00:00+00:00", "2026-11-25T11:02:00+00:00"), (
        "老板好 我刚问组的那桌有信儿了吗 我七点十一能到 1到3底 无烟最好 还有位吗",
        "刚问的那桌目前还没组上，1到3底的无烟现成桌现在也还没有空位。你七点十一能到的话，要不要我按这个条件帮你组一桌？",
        "好 那就按1到3底 无烟 帮我组一桌吧 我七点十三能到", "想打哪种麻将？",
    ), 120),
    ("0405", (23, 26, 42, 44), ("2026-11-25T11:00:00+00:00", "2026-11-25T11:02:00+00:00"), (
        "老板 那能帮我按0.5档组一桌无烟的吗 我19点41左右到 能打三个小时",
        "行，0.5档无烟的一桌给你组，你想打哪种麻将？",
        "打杭州麻将 0.5档无烟的 我19点41左右到 能打三个小时 组好了跟我说一声",
        "给你记上了，杭麻0.5档无烟这桌现在还在凑，还差三位。组好后主动跟您说一声这我暂时没办法保证，您到点前可以先来问我一声。",
    ), 120),
    ("0353", (72, 73, 101, 102), ("2026-11-26T01:09:30+00:00", "2026-11-26T09:05:00+00:00"), (
        "老板晚上好 四川麻将1块档的还有位吗",
        "晚上好，川麻1块的现在没有能搭的桌诶，要不我帮你组一桌？",
        "老板晚上好 四川麻将1块档的还有位吗",
        "晚上好～现在没有能搭的川麻1块桌诶，要不我帮你组一桌？",
    ), 28530),
    ("0402", (124, 126, 128, 131), ("2026-11-26T11:35:00+00:00", "2026-11-26T11:37:00+00:00"), (
        "老板，红中1块那桌七点半以后开的，现在还有位吗？我八点过点能到。",
        "有一桌红中1块的，七点半以后开、人齐才开，现在一个人还缺三位。开场还没定，八点过点你来能不能赶上不好说哈，这席你要不？",
        "老板，红中1块那席我要，给我算一位。我最早晚上8点10分才能到，打到10点。",
        "孙雨晴，这桌红中1块现在是凑人阶段，人齐才开、开场还没定，眼下就一个人、还差三位。你8:10到之后能不能正好赶上开打，这个真说不好。你如果还是这个条件——8:10到、打到10点，我就先按你说的照应着；要是不放心，也可以再看看别的。",
    ), 120),
)


@pytest.mark.parametrize("role, sequences, stamps, texts, elapsed", _EXCHANGES, ids=[row[0] for row in _EXCHANGES])
def test_rev10_projection_exposes_actual_actor_chronology(role, sequences, stamps, texts, elapsed):
    """不靠证据别名猜先后，保留精确原话、当地时钟及顾客中间实际收到的话。"""
    actor = f"venue-sender-{role}"
    records = []
    turns = []
    for num, index in enumerate((0, 2), start=1):
        stamp = stamps[num - 1]
        inbound = _chat(f"u{num}", text=texts[index]) | {"sender_id": actor, "sent_at": stamp, "sequence": sequences[index]}
        outbound = _chat(f"a{num}", reply_to=inbound["message_id"], recipient=actor, text=texts[index + 1]) | {
            "sent_at": stamp, "sequence": sequences[index + 1],
        }
        records.extend((inbound, outbound))
        turns.append(_turn(num) | {"actor_id": actor})
    if role == "0402":
        board = {"message_id": "outbound:board:board_snapshot_b9dab35734381eb080e23599d8020cf1", "kind": "group",
                 "sender_id": "simulation-agent", "recipient_id": "venue-group", "direction": "outbound",
                 "sent_at": "2026-11-26T11:07:30+00:00", "sequence": 123,
                 "text": "当前缺人局：\n1、11月26日 19:00后，开场待定 川麻 1 烟况待定 272\n2、11月26日 19:30后，开场待定 红中 1 烟况待定 173"}
        records.insert(0, board)
        turns[0]["decision"]["context"]["history"] = [board]
        turns[1]["caused_by"] = "a1"
    args = {"customer_id": actor, "turns": turns, "records": records, "delivered_history": True}
    prepared = prepare_dialogue_review(**args)
    relations = json.loads(_rolling_citation_instructions(prepared).splitlines()[-1])
    labels = {identifier: alias for alias, identifier in prepared.aliases.items()}
    assert relations["role_behavior"]["chronological_customer_messages"] == [
        {"customer_message": labels["u1"]},
        {"customer_message": labels["u2"], "previous_customer_message": labels["u1"],
         "intervening_shop_replies": [labels["a1"]], "elapsed_seconds": elapsed},
    ]
    rows = {row["evidence_id"]: row for row in prepared.archive}
    assert [rows[key]["text"] for key in ("u1", "a1", "u2", "a2")] == list(texts)
    assert rows["u1"]["ledger_position"] < rows["a1"]["ledger_position"] < rows["u2"]["ledger_position"]
    assert rows["u1"]["sent_at"] == stamps[0] and rows["u1"]["local_sent_at"].endswith("+08:00")
    if role == "0353":
        assert rows["u2"]["local_sent_at"] == "2026-11-26T17:05:00+08:00"
    if role == "0402":
        assert rows["u2"]["caused_by"] == "a1" and rows[board["message_id"]]["kind"] == "group_delivery"
        assert "19:30后，开场待定" in rows[board["message_id"]]["text"]
    assert all("ledger_position" not in row for row in prepare_dialogue_review(**args, projection_version=13).archive)


def test_rev10_observation_boundary_stays_separate_from_shop_and_role_evidence():
    """观察结束不伪造后续答复。实际回执仍能评价，工具结果仅供店家项引用。"""
    source = _chat("u1", text="好的 那有人齐了跟我说一声 我7点26能到") | {"sent_at": "2026-11-26T11:07:00+00:00"}
    reply = _chat("a1", reply_to="u1", text=("这桌现在还是差2位，人齐开、具体开场还没定。你7点26到的话，"
        "我这边没法保证人齐了能通知到你，也没给你留位；来之前再问我一声看当时情况。")) | {"sent_at": source["sent_at"]}
    turn = _turn(1) | {"runtime_status": "waiting_user", "reply_message_id": "a1",
                      "private_followup_boundary": "dialogue_turn_limit"}
    arguments = {"customer_id": "a", "turns": [turn], "records": [source, reply], "rolling_check_ids": True}
    client = _JudgeClient(role_evidence=("E02",), agent_evidence=("E03",))
    report = review_dialogue(SemanticJudge(client), **arguments)
    assert report["status"] == "valid"
    assert "不能单独将已适当答复或自然询问判未决" in client.messages[0]["content"]
    delivered, = [row for row in report["evidence"] if row["kind"] == "agent_reply"]
    assert delivered["answers"] == "u1" and delivered["followup_observation_ended"] == "dialogue_turn_limit"
    wrong_scope = _JudgeClient(role_evidence=("E02", "E04"), role_verdict="fail", agent_evidence=("E03",))
    assert review_dialogue(SemanticJudge(wrong_scope), **arguments)["error"] == "judgment does not cite its review subject"
