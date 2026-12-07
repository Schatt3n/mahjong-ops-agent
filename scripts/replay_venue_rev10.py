#!/usr/bin/env python3
"""按原始归档定位第十轮失败，为单条顾客决定或店家动作准备冻结证据。"""

from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic
import sqlite3
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from mahjong_agent_runtime.tracing import TraceEvent  # noqa: E402
from scripts.run_venue_simulation import _model_execution, _real_roles, _select_local_model  # noqa: E402
from tests.simulation.venue_actor_availability import ActorAvailability  # noqa: E402
from tests.simulation.venue_actors import ActorContext, ActorDecision, _parse_action, read_personas  # noqa: E402
from tests.simulation.venue_dialogues import _live_actor_action  # noqa: E402

_RUN = "2026-11-25-real-630dea90f4"
_SOURCE = ROOT / "docs/venue_simulation_evidence/2026-11-27-rolling-12-gate-rev10.json"
_ARCHIVE = ROOT / "runtime_data/venue_simulation/quality_real_12_gate_rev10_20261127" / _RUN
_OUTPUT = ROOT / "runtime_data/venue_simulation/rev10_event_replays"
_ACTOR_CHECK = "顾客决定有明确的本人理由，陈述可理解，接续归档的实际消息与时间"
_CLOCKLESS_EVENT = "role-event:0eace0d9965b445a685934a4b4e6472bcc3dbc8ffdc1723d74c0a5029c2f1eab"


def _rows(data: bytes) -> list[dict]:
    """读取原始 JSONL，空行不产生记录。"""
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def _indexed(rows, key: str) -> dict:
    """归档重复编号不能靠字典覆盖后继续回放。"""
    result = {row[key]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"原归档存在重复 {key}")
    return result


@dataclass(frozen=True, slots=True)
class Rev10Archive:
    """原报告、角色、消息和原始执行证据保持只读。"""

    root: Path
    report: dict
    events: dict
    chat: dict
    hashes: dict

    @classmethod
    def load(cls, root: Path, *, checkpoint: Path = _SOURCE) -> Rev10Archive:
        """用已提交的运行指纹绑定本次来源，不能仅依跨版本共用的事件编号。"""
        root = root.resolve()
        marker = json.loads(checkpoint.read_text(encoding="utf-8"))
        if marker.get("run") != _RUN or root.name != _RUN:
            raise ValueError("只接受第十轮原归档")
        names = ("report.json", "rolling_start.json", "role_events.sqlite3", "chat.sqlite3",
                 "agent_trace.log", "events.jsonl", "chat.jsonl", "personas.json")
        source = {name: (root / name).read_bytes() for name in names}
        hashes = {name: sha256(body).hexdigest() for name, body in source.items()}
        fixed = marker["source_files_sha256"]
        if any(hashes.get(name) != expected for name, expected in fixed.items()):
            raise ValueError("第十轮原归档的内容已改变")
        report = json.loads(source["report.json"])
        if (report.get("status"), report.get("scenario"), report.get("mode")) != ("failed", "rolling-roles", "real"):
            raise ValueError("第十轮报告不是已经结束的失败真实滚动报告")
        chat = _indexed(_rows(source["chat.jsonl"]), "message_id")
        with closing(sqlite3.connect((root / "chat.sqlite3").as_uri() + "?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            archived_chat = _indexed([dict(row) for row in db.execute("SELECT * FROM venue_messages")], "message_id")
        if chat != archived_chat:
            raise ValueError("聊天导出与原始通道账本不符")
        return cls(root, report, _indexed(_rows(source["events.jsonl"]), "event_id"), chat, hashes)

    def event(self, event_id: str) -> dict:
        """必须和 SQLite 中当时实际办结的模型决定对上。"""
        event = self.events[event_id]
        source = (self.root / "role_events.sqlite3").as_uri() + "?mode=ro"
        with closing(sqlite3.connect(source, uri=True)) as db:
            record = db.execute("SELECT status, actor_id, due_at, decision_json, result_json FROM venue_role_events WHERE event_id = ?",
                                (event_id,)).fetchone()
        if (record is None or record[0] != "finished" or record[1] != event.get("actor_id")
                or datetime.fromisoformat(record[2]) != datetime.fromisoformat(event["virtual_at"])
                or json.loads(record[3])["decision"] != event.get("decision")):
            raise ValueError(f"角色导出与原账本不符：{event_id}")
        result = json.loads(record[4])
        if any(result.get(key) != event.get(key) for key in ("message_id", "runtime_status", "channel_trace_id", "outputs")):
            raise ValueError(f"角色导出的投递结果与原账本不符：{event_id}")
        return event

    def manifest(self) -> dict:
        """列出每个程序失败与独立判决，保留双方不同结论和关联事件。"""
        roles = []
        for sample in self.report["semantic_samples"]:
            actor = sample["case_id"].removeprefix("dialogue:")
            roles.append({"actor_id": actor, "status": sample["status"], "verdict": sample["verdict"],
                "findings": sample["findings"],
                "events": [{key: event.get(key) for key in ("event_id", "virtual_at", "wake_kind", "message_id", "runtime_status")}
                           for event in self.events.values() if event.get("actor_id") == actor]})
        failed = []
        for event_id in self.report["failed_events"]:
            event = self.event(event_id)
            failed.append({key: event.get(key) for key in ("event_id", "actor_id", "virtual_at", "wake_kind", "message_id",
                                                           "runtime_status", "channel_trace_id")}
                          | {"decision_status": event["decision"]["status"], "decision_error": event["decision"]["error"]})
        return {"run": _RUN, "original_status": self.report["status"], "source_sha256": self.hashes,
                "technical_failures": failed, "independent_reviews": roles}


def prepare_actor_context(event: dict, chat: dict, persona) -> ActorContext:
    """逐条核对本人可见的原来话，复原角色模型调整前的消息投影。"""
    original = event["decision"]["context"]
    at = datetime.fromisoformat(event["virtual_at"])
    if at != datetime.fromisoformat(original["now"]) or persona.sender_id != event["actor_id"]:
        raise ValueError("角色回放的时间或身份与原决定不一致")
    history = original["history"]
    visible_groups = set()
    for row in history:
        message_id = row["message_id"]
        archived = chat.get(message_id)
        if (archived is None or datetime.fromisoformat(archived["sent_at"]) > at
                or any(archived.get(key) != row.get(key) for key in
                       ("kind", "text", "sender_id", "recipient_id", "quoted_message_id", "sent_at"))):
            raise ValueError(f"原角色看到的消息与通道归档不符：{message_id}")
        if row["kind"] == "private" and persona.sender_id not in (row["sender_id"], row["recipient_id"]):
            raise ValueError("角色回放不可读取他人的私聊")
        if row["kind"] == "group":
            if row["recipient_id"] != "venue-group":
                raise ValueError("此归档的角色回放只覆盖原大厅群")
            visible_groups.add(row["recipient_id"])
    events = [{**item, "details": dict(item.get("details") or {})} for item in original["events"]]
    if len(events) != 1 or events[0].get("event_id") != event["event_id"]:
        raise ValueError("角色原始决定未对准本轮唤醒")
    # 正式角色模型把快速续聊的即刻出发下界移到 travel_update。还原输入字段才能重跑同一转换。
    if earliest := (original.get("travel_update") or {}).get("earliest_possible_if_leaving_now"):
        events[-1]["details"]["earliest_arrival"] = earliest
    context = ActorContext(persona, original["now"], history=history, events=events,
        private_targets=tuple(original["private_targets"]), group_targets=tuple(original["group_targets"]),
        visible_groups=tuple(sorted(visible_groups)))
    projected = context.to_dict()
    keys = ("history", "persona", "now", "delivery", "private_targets", "group_targets")
    if any(projected[key] != original[key] for key in keys):
        raise ValueError("角色可见消息或画像无法按同一权限从归档恢复")
    return context


def _prepare_owner(archive: Rev10Archive, event: dict) -> dict:
    """冻结业务来话、触发收件和原执行证据。场景夹具另按当时可证实的库存构建。"""
    current = archive.chat[event["message_id"]]
    if (current["direction"] != "inbound" or current["sender_id"] != event["actor_id"]
            or datetime.fromisoformat(current["sent_at"]) != datetime.fromisoformat(event["virtual_at"])):
        raise ValueError("顾客来话与原执行事件不符")
    previous = [row for row in archive.chat.values() if row["sequence"] < current["sequence"]
                and row["conversation_id"] == current["conversation_id"]]
    outputs = [row for row in archive.chat.values() if row.get("source_message_id") == current["message_id"]
               and row["direction"] == "outbound"]
    trace_id = event.get("channel_trace_id") or current.get("trace_id")
    trace = []
    with (archive.root / "agent_trace.log").open(encoding="utf-8") as handle:
        for line in handle:
            if trace_id and line.startswith(f"{trace_id}-") and (record := TraceEvent.from_log_line(line)):
                if record.trace_id != trace_id:
                    continue
                if record.step == "context_built" and not any(item["step"] == "context_built" for item in trace):
                    trace.append({"step": record.step, "content": {key: record.content[key] for key in
                        ("task_context_window", "recent_conversation", "active_games")}})
                elif record.step in {"context_packed", "tool_result", "final_output", "action_contract_error",
                        "tool_gateway_completed", "customer_visible_content_review_result", "agent_run_completed",
                        "table_availability_authorization_result", "creation_authorization_result"}:
                    trace.append({"step": record.step, "content": record.content})
    if not trace:
        raise ValueError("缺少原店家执行追踪")
    return {"status": "prepared_only", "current": current, "same_conversation_prefix": previous,
            "cause": archive.chat.get(event.get("caused_by")), "original_outputs": outputs,
            "original_owner_trace_id": trace_id, "original_owner_trace": trace}


def _replay_actor(archive: Rev10Archive, event: dict, context: ActorContext, actor, judge) -> dict:
    """只生成本轮新决定，不把测试消息发送给店家或改写原运行。"""
    trace_id = f"rev10-replay:{event['event_id']}"
    decision = actor.decide(context, trace_id=trace_id).to_dict()
    model_verified = _live_actor_action({"decision": decision})
    semantic = None
    if model_verified:
        visible = [{"message_id": row["message_id"], "role": "customer" if row.get("from_self") else "received",
                    "text": row["text"], "at": row["sent_at"]} for row in decision["context"]["history"]]
        semantic = judge.judge(trace_id, [*visible,
            {"event_id": "wakeup", "at": event["virtual_at"], "kind": event["wake_kind"], "cause": event.get("caused_by"),
             "private_facts": decision["context"]["events"][-1]["details"]},
            {"event_id": "new-decision", "action": decision["action"]}], trace_id=f"{trace_id}:judge", checks=[_ACTOR_CHECK],
            instructions="只判本次新决定。对照本轮唤醒、本人可见的原来话及其具体时刻。如果没有必要继续聊，可以等待。"
                         "已答复的同一问题很快无变化后复读通常无理由；时间已过去较久、局况发生变化或者补条件均可能合理。"
                         "明确判决须引用 wakeup 和 new-decision；有实际触发来话时还引用该来话。")
    required = {"wakeup", "new-decision"} | ({event["caused_by"]} if event.get("caused_by") else set())
    cited = bool(semantic and semantic.status == "valid" and len(semantic.findings) == 1
                 and required <= set(semantic.findings[0].evidence_ids))
    verdict = semantic.verdict if cited else "inconclusive"
    return {"status": "failed" if not model_verified or verdict == "fail" else "passed" if verdict == "pass" else "inconclusive",
            "actual_role_decision": decision, "model_response_verified": model_verified,
            "semantic_verdict": verdict, "independent_judgment": semantic.to_dict() if semantic else None,
            "source_report_status": archive.report["status"]}



def _recheck_frozen_availability(event: dict, actor) -> dict:
    """保持原角色原稿，只重放审核发言的提取模型及确定性日程检查。"""
    original = event["decision"]
    if (event["event_id"] != _CLOCKLESS_EVENT or original["status"] != "invalid"
            or not original.get("availability_reviews") or not original.get("raw")):
        raise ValueError("原事件缺少未通过可达性提取的顾客原稿")
    context = original["context"]
    availability = ActorAvailability.from_context(context)
    action = _parse_action(original["raw"], context)
    if availability is None or action.action != "send":
        raise ValueError("原稿没有可核对的本人日程或来话")
    trace_id = f"rev10-frozen-extraction:{event['event_id']}"
    reconstructed = ActorDecision(trace_id, "frozen_original", "valid", action, original["raw"], context, {})
    checked, conflict = actor._check_availability(reconstructed, availability,
        deadline=monotonic() + actor.timeout_seconds, step_index=1)
    valid_review = next((review for review in checked.availability_reviews if isinstance(review.get("claims"), list)
                         and (review.get("response_source") or {}).get("http_response_complete") is True), None)
    # 七点半可以按真实前文被理解为本人到店或开场。人齐开没有另一个钟点，不能靠清空所有断言通过。
    clock_assertions = [claim for claim in valid_review["claims"] if claim.get("local_at")] if valid_review else []
    preserves_clock = (len(clock_assertions) == 1 and clock_assertions[0]["kind"] in {"arrival", "play_start"}
        and "七点半" in clock_assertions[0]["quote"]
        and datetime.fromisoformat(clock_assertions[0]["local_at"]) == datetime.fromisoformat("2026-11-25T19:30:00+08:00"))
    return {"status": "passed" if checked.status == "valid" and valid_review and preserves_clock and conflict is None
            else "inconclusive" if checked.status == "transport_error" else "failed",
            "frozen_draft": action.text, "real_extraction": valid_review is not None, "availability_conflict": conflict,
            "preserved_observed_clock": preserves_clock,
            "availability_reviews": checked.availability_reviews, "replayed_stage": "frozen_availability_extraction"}

def main() -> int:
    """一次只读取或重放一个归档事件，结果写到独立运行目录。"""
    parser = argparse.ArgumentParser(description=__doc__)
    targets = parser.add_mutually_exclusive_group(required=True)
    targets.add_argument("--list", action="store_true", help="列出每个失败与未决及其原事件")
    targets.add_argument("--actor-event", help="重放一个顾客角色的完整原事件编号")
    targets.add_argument("--owner-event", help="冻结一个店家原执行事件的同会话及工具证据")
    parser.add_argument("--archive", type=Path, default=_ARCHIVE)
    parser.add_argument("--runs-dir", type=Path, default=_OUTPUT)
    parser.add_argument("--live", action="store_true", help="实际调用原配置的角色模型和独立评审，仅支持顾客回放")
    parser.add_argument("--extract-only", action="store_true", help="保留原出错的顾客原稿，仅重跑真实可达性提取及检查")
    args = parser.parse_args()
    if args.live and not args.actor_event:
        parser.error("--live 只适用于顾客回放")
    if args.extract_only and not args.live:
        parser.error("--extract-only 需要 --actor-event 和 --live")
    archive = Rev10Archive.load(args.archive)
    if args.list:
        print(json.dumps(archive.manifest(), ensure_ascii=False))
        return 0
    output = args.runs_dir.resolve() / f"event-{uuid.uuid4().hex[:10]}"
    if output.is_relative_to(archive.root):
        parser.error("输出必须在原运行归档之外")
    event = archive.event(args.actor_event or args.owner_event)
    output.mkdir(parents=True, exist_ok=False)
    if args.actor_event:
        persona = next(item for item in read_personas(archive.root / "personas.json") if item.sender_id == event["actor_id"])
        context = prepare_actor_context(event, archive.chat, persona)
        result = {"status": "prepared_only", "context": context.to_dict(), "original_decision": event["decision"]}
        if args.live:
            actor, judge = _real_roles(_select_local_model("opencode-go", None, workers=1), force_opencode_role=True)
            current = _model_execution(actor.client, timeout_seconds=actor.timeout_seconds)
            original = archive.report["model_execution"]["role"]
            if any(current[key] != original[key] for key in ("provider", "model", "protocol", "max_output_tokens", "reasoning_effort_on_wire")):
                raise ValueError("顾客重放模型配置与原档不一致")
            recheck = (_recheck_frozen_availability(event, actor) if args.extract_only
                       else _replay_actor(archive, event, context, actor, judge))
            result.update(recheck, model_execution=current)
    else:
        result = _prepare_owner(archive, event)
    report = {"source_run": _RUN, "source_files_sha256": archive.hashes, "event_id": event["event_id"],
              "actor_id": event["actor_id"], "original_status": archive.report["status"], **result}
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"archive": str(output), "status": result["status"], "event_id": event["event_id"]}, ensure_ascii=False))
    return int(args.live and report["status"] != "passed")


if __name__ == "__main__":
    raise SystemExit(main())
