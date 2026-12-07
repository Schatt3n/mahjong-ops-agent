#!/usr/bin/env python3
"""只读补判 0178 的店家回执和顾客模型决定，分别引用本轮来话与实际唤醒。"""

from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import sys
from tempfile import mkdtemp

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from scripts.replay_venue_rev10 import Rev10Archive, _ARCHIVE, _rows  # noqa: E402
from scripts.run_venue_simulation import _model_execution, _select_local_model  # noqa: E402
from tests.simulation.venue_actors import SemanticJudge, _parse_action  # noqa: E402
from tests.simulation.venue_dialogues import _live_actor_action  # noqa: E402
from tests.simulation.venue_judging import judge_with_short_evidence_ids  # noqa: E402
from tests.simulation.venue_models import opencode_auxiliary  # noqa: E402


_DATA = ROOT / "runtime_data" / "venue_simulation"
_ATTEMPTS = {"status": _DATA / "rev10_owner_replays" / "0178-status-70fb2bb8d3",
             "actor": _DATA / "rev10_event_replays" / "event-54c5c4cf18"}


def _owner_evidence(archive, original, attempt, raw):
    """确认这次答复确已送达本人，验证原库存和业务变更断言。"""
    current = original["prepared"]["current"]
    receipt = original["actual_delivery"]
    response = original["actual_response"]
    event, = _rows(raw["events.jsonl"])
    if (archive.chat[current["message_id"]] != current or event["input"]["text"] != current["text"]
            or event["input"]["message_id"] != current["message_id"] or event["response"] != response
            or receipt not in response["archive_outputs"] or receipt["text"] != response["final_reply"]
            or receipt["source_message_id"] != current["message_id"] or receipt["recipient_id"] != current["sender_id"]
            or not all(original["hard_checks"].values())):
        raise ValueError("0178 本轮来话、正式回执与执行档案不符")
    with closing(sqlite3.connect((attempt / "chat.sqlite3").as_uri() + "?mode=ro&immutable=1", uri=True)) as store:
        store.row_factory = sqlite3.Row
        persisted = store.execute("SELECT * FROM venue_messages WHERE message_id = ?", (receipt["message_id"],)).fetchone()
        if not persisted or dict(persisted) != receipt:
            raise ValueError("找不到完全一致的正式私聊回执")
    with closing(sqlite3.connect((attempt / "agent.sqlite3").as_uri() + "?mode=ro&immutable=1", uri=True)) as store:
        # 固定这个受控场的零副作用断言，不能从模型话术推断已无新局或新席。
        counts = {name: store.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0] for name in (
            "runtime_games", "runtime_game_participants", "runtime_invite_drafts", "runtime_room_reservations", "waiting_demands",
        )}
        if any(counts.values()):
            raise ValueError("0178 原来话回放已经改变业务状态")
    old_rows = original["prepared"]["same_conversation_prefix"]
    for row in old_rows:
        if archive.chat[row["message_id"]] != row or row["sequence"] >= current["sequence"]:
            raise ValueError("0178 历史私聊与第十轮原账本不符")
    historical = [{"message_id": row["message_id"], "kind": "earlier_private_message", "text": row["text"],
                   "direction": row["direction"], "sent_at": row["sent_at"]} for row in old_rows]
    facts_id = "actual-facts"
    return ([*historical, {"message_id": current["message_id"], "kind": "current_customer_request",
                           "text": current["text"], "sent_at": current["sent_at"]},
             {"message_id": receipt["message_id"], "kind": "current_delivered_owner_reply", "customer_message": current["text"],
              "answers": current["message_id"], "sent_at": receipt["sent_at"], "outputs": [{"text": receipt["text"]}]},
             {"event_id": facts_id, "kind": "verified_business_state", "counts": counts}],
            {current["message_id"], receipt["message_id"], facts_id},
            "判定当前的进度询问以及这次实际送达的店家回复。顾客较早发过同样文字，那条只作前文。"
            "必须引用 current_customer_request、current_delivered_owner_reply、verified_business_state 三行的真实编号。"
            "先前提议帮组桌不证明已有登记。进度查询按已知情况回答，未得到新授权不能建桌或留位。")


def _actor_evidence(archive, original):
    """绑定实际模型决定、当时送达的触发私聊和当事人可见的后续上下文。"""
    event = archive.event(original["event_id"])
    decision = original["actual_role_decision"]
    context = decision["context"]
    cause, visible = event["caused_by"], context["history"]
    if (original["original_decision"] != event["decision"] or not original["model_response_verified"]
            or not _live_actor_action({"decision": decision})
            or _parse_action(decision["raw"], context).to_dict() != decision["action"]
            or context["delivery"]["message_id"] != cause or context["events"][-1]["event_id"] != event["event_id"]):
        raise ValueError("0178 新决定与原唤醒或原始模型响应不符")
    evidence = []
    for message in visible:
        identifier = message["message_id"]
        row = archive.chat[identifier]
        if (any(message.get(key) != row.get(key) for key in ("kind", "text", "sender_id", "recipient_id", "sent_at"))
                or datetime.fromisoformat(row["sent_at"]) > datetime.fromisoformat(context["now"])):
            raise ValueError("0178 新决定的可见记录与当时实际消息不符")
        label = ("triggering_private_receipt" if identifier == cause else "prior_customer_message"
                 if row["sender_id"] == event["actor_id"] else "visible_context")
        evidence.append({"message_id": identifier, "kind": label, "text": row["text"], "sent_at": row["sent_at"]})
    if not any(row["kind"] == "triggering_private_receipt" for row in evidence):
        raise ValueError("0178 角色缺少实际触发私聊")
    return ([*evidence, {"event_id": "wakeup", "kind": "recorded_wakeup", "at": event["virtual_at"], "caused_by": cause,
                         "private_facts": context["events"][-1]["details"]},
             {"event_id": "new-decision", "kind": "generated_action_not_sent", "action": decision["action"]}],
            {"wakeup", "new-decision", cause},
            "只判这次真实模型生成而未通过通道发送的决定。不得把它说成实际发送、登记或已经确定了开局。"
            "triggering_private_receipt 是触发本轮的已送达私聊，后续其他可见回复是同一顾客可参考的上下文。"
            "区分这两类回执。检查新决定能否在这些实际来话下自然推进，以及选择的开场条件是否清楚。"
            "明确结论必须同时引用记录的唤醒、实际触发私聊及这次生成的决定，必要时额外引用其他可见原话。")


def main() -> int:
    """保留首次判定，在新档案中记录复核结果和全部源文件指纹。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=tuple(_ATTEMPTS), required=True)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    attempt = _ATTEMPTS[args.case].resolve()
    names = ("report.json", "events.jsonl", "chat.sqlite3", "agent.sqlite3", "agent_trace.log") if args.case == "status" else ("report.json",)
    raw = {name: (attempt / name).read_bytes() for name in names}
    original = json.loads(raw["report.json"])
    archive = Rev10Archive.load(_ARCHIVE)
    first = original["independent_judgment"]
    if (original["source_run"] != archive.root.name or original["status"] != "inconclusive"
            or first["status"] != "valid" or first["verdict"] != "pass" or len(first["findings"]) != 1):
        raise ValueError("本次入口仅复核 0178 未达到引用合同的原判定")
    evidence, required, instructions = (_owner_evidence(archive, original, attempt, raw) if args.case == "status"
                                        else _actor_evidence(archive, original))
    hashes = {name: sha256(data).hexdigest() for name, data in raw.items()}
    report = {"status": "verified_only", "source_attempt": str(attempt.relative_to(ROOT)), "source_sha256": hashes,
              "first_judgment": first, "required_evidence_ids": sorted(required)}
    if not args.verify_only:
        original_request = first["diagnostics"]["request"]
        config = _select_local_model("opencode-go", None, workers=1)
        client = opencode_auxiliary(config, max_tokens=original_request["max_tokens"], workers=1)
        model = _model_execution(client, timeout_seconds=45)
        if any(model[name] != value for name, value in {"model": original["model_execution"]["model"],
               "protocol": original_request["api_protocol"], "reasoning_effort_on_wire": original_request["reasoning_effort"]}.items()):
            raise ValueError("复核使用的模型、协议或推理配置与首次不同")
        result = judge_with_short_evidence_ids(SemanticJudge(client), f"0178-frozen-{args.case}", evidence,
            trace_id=f"0178-frozen:{args.case}", checks=(first["findings"][0]["check"],), instructions=instructions)
        valid = result.status == "valid" and len(result.findings) == 1 and required <= set(result.findings[0].evidence_ids)
        output = Path(mkdtemp(prefix=f"0178-{args.case}-frozen-", dir=attempt.parent))
        report.update(status=result.verdict if valid else "inconclusive", citations_valid=valid,
                      judgment=result.to_dict(), judge_model=model, archive=str(output.relative_to(ROOT)))
        (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key not in {"first_judgment", "judgment"}}, ensure_ascii=False))
    return 0 if report["status"] in {"pass", "verified_only"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
