"""在同一真模型、原话和沙盒入口下复跑主提示词，分别保留数据库及实际收件。"""
from __future__ import annotations

import argparse
from contextlib import closing
from hashlib import sha256
import json
import re
from pathlib import Path
import runpy
import sqlite3
import subprocess
import sys
from time import monotonic
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
ARCHIVES = ROOT / "runtime_data/venue_simulation"


class ReplayStep(NamedTuple):
    """一条已经沉淀的正式回放入口及本轮隔离目录。"""

    name: str
    script: Path
    arguments: tuple[str | Path, ...]
    output: Path


ORIGINAL_CASES = (
    "0437-waiting-match",
    "fixed-opening-after-refusal",
    "decline-and-replacement-invite",
    "fourth-seat-and-notice",
    "0235-selected-opening",
    "0178-previous-day-status",
)
COMBINATION_CASES = ("conditional-no-join", "confirmed-last-seat", "overnight-own-history")


def replay_steps(case: str, output: Path) -> tuple[ReplayStep, ...]:
    """保留曾经通过的前置回执，以相同输入单独核验各版本；新登记和新送达用同一版本。"""
    if case == "0437-waiting-match":
        work = ARCHIVES / "0437_other_table_replay_work"
        return (
            ReplayStep("register", work / "continue_actual.py", (
                "--out", output / "register", "--accept-notification-service"), output / "register"),
            ReplayStep("notify", work / "deliver_registered.py", (
                "--registered", output / "register", "--out", output / "notify"), output / "notify"),
        )
    if case == "fixed-opening-after-refusal":
        return (ReplayStep("conversation", ARCHIVES / "minimal_late_variation_driver/retry.py", (
            ARCHIVES / "minimal_late_mixed_QfOQNd", output), output),)
    original_decline = ARCHIVES / "duration_replacement_followup_FbZm8A"
    if case == "decline-and-replacement-invite":
        return (ReplayStep("conversation", ARCHIVES / "replay_duration_original.py", (
            "--source", original_decline, "--archive", output), output),)
    if case == "fourth-seat-and-notice":
        # 两版从同一份已实收的精准邀约开始；续招效果在前一项独立比较。
        return (ReplayStep("conversation", ARCHIVES / "replay_original_final_join.py", (
            "--original", original_decline, "--from-invite", ARCHIVES / "duration_original_terms_eJLUIA",
            "--archive", output), output),)
    if case == "0235-selected-opening":
        return (ReplayStep("conversation", ARCHIVES / "replay_0235_selected_opening_work/run.py", (
            "--source", ARCHIVES / "five_fixes_expansion_Bo7oHZ/12/2026-11-25-real-82b7f6823b",
            "--out", output), output),)
    if case == "0178-previous-day-status":
        return (ReplayStep("conversation", ARCHIVES / "0178_original_terminal_game_Hzf9kH/replay.py", (
            "--target", "120", "--archive", output), output),)
    if case in COMBINATION_CASES:
        return (ReplayStep("conversation", ROOT / "scripts/replay_venue_prompt_combinations.py", (
            "--case", case, "--artifact-dir", output), output),)
    raise ValueError(f"unknown case {case}")


def run_replay(prompt: Path, replay: Path, arguments: list[str]) -> None:
    """只替换沙盒装配时的主提示词路径，工具、审查和正式入站路径仍由原场景负责。"""
    from tests.simulation import sim_adapter

    original = sim_adapter.build_runtime

    def build_with_prompt(*args, **kwargs):
        runtime, client = original(*args, **kwargs)
        if kwargs.get("model_client") is None or getattr(client, "config", None) is None:
            raise ValueError("prompt comparison requires an explicitly selected real planner")
        runtime.context_builder.prompt_path = prompt
        return runtime, client

    sim_adapter.build_runtime = build_with_prompt
    sys.argv = [str(replay), *arguments]
    sys.path.insert(0, str(replay.parent))
    runpy.run_path(str(replay), run_name="__main__")


def read_only_database(path: Path):
    """保留仍存在的已提交 WAL；已封档且无 WAL 时按不可变副本读取。"""
    wal = path.with_name(f"{path.name}-wal")
    options = "mode=ro" if wal.exists() and wal.stat().st_size else "mode=ro&immutable=1"
    return closing(sqlite3.connect(path.resolve().as_uri() + "?" + options, uri=True))


def ledger_rows(path: Path) -> list[dict]:
    """实际渠道回执按数据库行读取；报告里的草稿不进入收件计数。"""
    if not path.exists():
        return []
    with read_only_database(path) as connection:
        connection.row_factory = sqlite3.Row
        if not connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='venue_messages'").fetchone():
            return []
        return [dict(row) for row in connection.execute(
            "SELECT sequence,message_id,source_message_id,quoted_message_id,trace_id,kind,direction,sender_id,recipient_id,text,sent_at "
            "FROM venue_messages ORDER BY sequence"
        )]


def runtime_fingerprint() -> str:
    """记录运行时代码与固定审查提示词指纹；两版独立固定的主提示词不参与此指纹。"""
    package = ROOT / "src/mahjong_agent_runtime"
    files = [*package.rglob("*.py"), *package.joinpath("prompts").glob("*.md"),
             *(ROOT / "tests/simulation").glob("*.py"), ROOT / "scripts/agent_runtime_app.py",
             ROOT / "scripts/run_venue_simulation.py"]
    digest = sha256()
    for file in sorted(files):
        if file.name == "agent_runtime_system.md":
            continue
        digest.update(file.relative_to(ROOT).as_posix().encode() + b"\0" + file.read_bytes() + b"\0")
    return digest.hexdigest()


def prompt_usage(path: Path, base: bytes, *, verified_setup_trace: Path | None = None) -> dict:
    """统计本轮真实主模型 trace，逐字核实并排除从已完成前置归档沿用的历史记录。"""
    planned_calls = 0
    system_prompt_variants = {}
    http_events = set()
    http_models = set()
    main_trace_ids = set()
    setup_evidence = None
    for trace in (path / "agent_trace.log", path / "agent_trace.jsonl"):
        if not trace.exists():
            continue
        with trace.open("rb") as handle:
            if verified_setup_trace is not None and trace.name == verified_setup_trace.name:
                prefix = verified_setup_trace.read_bytes()
                if not prefix or handle.read(len(prefix)) != prefix:
                    raise ValueError(f"前置 trace 字节不一致，不能把这次调用计为主提示词的独立证据：{trace.name}")
                setup_evidence = {"bytes": len(prefix), "sha256": sha256(prefix).hexdigest()}
            for raw_line in handle:
                line = raw_line.decode("utf-8")
                marker = line.find('{"')
                if marker == -1:
                    continue
                try:
                    event = json.loads(line[marker:])
                except ValueError:
                    continue
                if event.get("step") != "llm_prompt":
                    if str(event.get("step", "")).startswith("llm_http"):
                        http_events.add(event["step"])
                        if model := event.get("model"):
                            http_models.add(model)
                    continue
                messages = event.get("messages") or []
                system = next((row.get("content") for row in messages if row.get("role") == "system"), None)
                if not isinstance(system, str):
                    continue
                planned_calls += 1
                prefix = re.match(r"(.+?)-\d{4}-\d{2}-\d{2} ", line)
                if prefix is not None:
                    main_trace_ids.add(prefix[1])
                content = system.encode()
                digest = sha256(content).hexdigest()
                row = system_prompt_variants.setdefault(digest, {"bytes": len(content), "calls": 0,
                                                               "starts_with_frozen_prompt": content.startswith(base)})
                row["calls"] += 1
    return {"traced_main_prompt_calls": planned_calls, "effective_system_prompts": system_prompt_variants,
            "trace_http_events": sorted(http_events), "trace_http_models": sorted(http_models),
            "main_trace_ids": sorted(main_trace_ids), "verified_excluded_setup_trace": setup_evidence}


def summarize_step(step: ReplayStep, returncode: int, prompt: Path) -> dict:
    """聚合报告、实际收件与调用证据，保留各阶段失败和未形成状态。"""
    report_path = step.output / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    ledger_path = step.output / "chat.sqlite3"
    ledger = ledger_rows(ledger_path)
    # 第四席从已实收的旧邀请起步，后续任务不把这条前置当作新测试发送。
    if "original_input" in report and "exact_invite_checkpoint" in report:
        first = next((row["sequence"] for row in ledger
                      if row["message_id"] == report["original_input"]["message_id"]), None)
        ledger = [row for row in ledger if first is not None and row["sequence"] >= first]
    elif step.name == "notify":
        ledger = [row for row in ledger if (row.get("source_message_id") or "").startswith("new-table-match:")]
    elif "new_input_id" in report:
        first = next((row["sequence"] for row in ledger if row["message_id"] == report["new_input_id"]), None)
        ledger = [row for row in ledger if first is not None and row["sequence"] >= first]
    elif step.name == "register":
        target = (report.get("archived_messages") or {}).get("142", {}).get("message_id")
        first = next((row["sequence"] for row in ledger if row["message_id"] == target), None)
        ledger = [row for row in ledger if first is not None and row["sequence"] >= first]
    checks = dict(report.get("checks") or {})
    if "inbounds" in report and "original_invitation_receipt" in report and report["inbounds"]:
        first = min(row["sequence"] for row in report["inbounds"])
        ledger = [row for row in ledger if row["sequence"] >= first]
    if "new_input_id" in report and not report.get("checks", {}).get("candidate_actually_received_veto_outcome"):
        # 旧回放在个别输入聚合模式下比后端任务完成早一秒读回执；仅在精确相符时接受账本证据。
        task = report.get("result_task") or {}
        receipt, *duplicates = [row for row in ledger if row["direction"] == "outbound"
                               and row["message_id"] == f"outbound:{task.get('idempotency_key')}"
                               and row["recipient_id"] == task.get("subject_id")] or [None]
        if receipt and not duplicates and task.get("status") == "completed" and task.get("payload", {}).get("outcome") == "declined":
            checks["candidate_actual_receipt_by_task_id"] = True
    if "new_input_id" in report and report.get("final", {}).get("planned_start_at"):
        from mahjong_agent_runtime.customer_visible_contract import customer_visible_fixed_opening_mode_violations

        current = report["final"]
        table = {"planned_start_at": current["planned_start_at"],
                 "start_time_kind": current.get("requirement", {}).get("start_time_kind")}
        replies = [row["text"] for row in ledger if row["direction"] == "outbound"
                   and row["recipient_id"] == (report.get("actual_input") or {}).get("sender_id")
                   and row.get("source_message_id") == report["new_input_id"]
                   and row["text"].strip() not in {"稍等一下", "稍等一下。"}]
        checks["verified_fixed_opening_not_recast_as_full_table_opening"] = (
            bool(replies) and not any(customer_visible_fixed_opening_mode_violations(reply, table) for reply in replies))
    if step.name == "register":
        matches = (report.get("next_message_verification") or {}).get("waiting_demands") or []
        checks["one_actual_durable_waitlist_registration"] = len(matches) == 1
    usage = attach_prompt_proof(checks, report, step.output, prompt)
    passed = returncode == 0 and report.get("status") in {"passed", "routed_replay_complete"} and all(checks.values())
    return {
        "step": step.name, "status": "passed" if passed else ("failed" if report else "infrastructure_error"),
        "driver_status": report.get("status"), "returncode": returncode, "model": report.get("model"), "checks": checks,
        "report": str(report_path), "business_db": str(step.output / "agent.sqlite3"),
        "channel_db": str(ledger_path),
        "actual_inputs": [row for row in ledger if row["direction"] == "inbound"],
        "actual_outbound_receipts": [row for row in ledger if row["direction"] in {"outbound", "owner"}],
        "prompt_usage": usage,
    }


def attach_prompt_proof(checks: dict, report: dict, output: Path, prompt: Path) -> dict:
    """主模型证据与本轮来话及真实成局收件同 trace；旧的精准邀约只有前置作用。"""
    setup = report.get("exact_invite_checkpoint")
    setup_trace = Path(setup) / "agent_trace.jsonl" if setup else None
    usage = prompt_usage(output, prompt.read_bytes(), verified_setup_trace=setup_trace)
    trace_use = bool(usage["traced_main_prompt_calls"]) and all(
        item["starts_with_frozen_prompt"] for item in usage["effective_system_prompts"].values()
    )
    if setup:
        expected = {(report.get("original_turn") or {}).get("trace_id")}
        expected.update(delivery["message"]["trace_id"] for delivery in
                        (report.get("formation_deliveries") or {}).values())
        checks["only_byte_verified_preparatory_calls_excluded"] = bool(usage["verified_excluded_setup_trace"])
        checks["fresh_trace_includes_original_input_and_actual_notice_routes"] = (
            None not in expected and expected <= set(usage["main_trace_ids"]))
    checks["main_model_received_frozen_prompt"] = trace_use
    return usage


def recover_waitlist_archive(report_path: Path, report: dict) -> dict | None:
    """归档器未封档时复读真实私聊、工具回执及 SQLite；独审授权和后端动作各有凭证。"""
    if report.get("status") != "running_raw_followup" or not report.get("archived_messages", {}).get("142"):
        return None
    directory = report_path.parent
    source = report["archived_messages"]["142"]
    message_id = source["message_id"]
    sender_id = source["sender_id"]
    ledger = ledger_rows(directory / "chat.sqlite3")
    receipts = [row for row in ledger if row["direction"] == "outbound" and row["recipient_id"] == sender_id
                and row["source_message_id"] == message_id]
    events = [json.loads(line) for line in (directory / "write_authorization.jsonl").read_text(encoding="utf-8").splitlines()]
    relevant = [row for row in events if row.get("source_message_id") == message_id and row.get("sender_id") == sender_id]
    initial = [row for row in relevant if row.get("event") == "authorization"]
    if len(initial) != 1:
        return None
    with read_only_database(directory / "agent.sqlite3") as agent:
        active = agent.execute("SELECT status, count(*) FROM waiting_demands WHERE sender_id=? GROUP BY status",
                               (sender_id,)).fetchall()
    with read_only_database(directory / "chat.sqlite3") as channel:
        receive = channel.execute("SELECT response_json FROM venue_receipts WHERE message_id=?", (message_id,)).fetchone()
    received = json.loads(receive[0]) if receive and receive[0] else {}
    result = {
        "source_report_sha256": sha256(report_path.read_bytes()).hexdigest(),
        "input_message_id": message_id,
        "initial_independent_authorization": initial[0].get("status"),
        "initial_scopes": [item.get("scope") for item in initial[0].get("permissions", [])],
        "related_audit_event_types": [item["event"] for item in relevant],
        "runtime_status": received.get("status"),
        "durable_waiting_demands": dict(active),
        "actual_outbound_receipts": receipts,
        "barrier": "前置独立授权" if initial[0].get("status") == "no_permission" and not active else "归档未封档",
    }
    return result


def accepted_join_reconciliation(report_path: Path, report: dict) -> dict | None:
    """只接纳有独审及完整邀请、业务事务、收件证据的合法 accepted 路径。"""
    flag = "same_game_confirmed_through_authorized_tool"
    checks = report.get("checks") or {}
    if report.get("case") != "confirmed-last-seat" or checks.get(flag) is not False:
        return None
    if report.get("semantic_verdict") != "pass" or any(value is not True for key, value in checks.items() if key != flag):
        return None
    directory = report_path.parent
    source = report["input"]
    customer = source["sender_id"]
    game_id = report["persisted_facts"]["table_reference"]
    detail = report.get("actual_tool_results") or []
    accepted = [tool for tool in detail if tool.get("name") == "record_candidate_reply" and tool.get("called") is True
                and tool.get("allowed") is True and not tool.get("error") and not tool.get("deduplicated")
                and tool.get("result", {}).get("recorded_status") == "accepted"
                and tool["result"].get("game", {}).get("game_id") == game_id]
    if len(accepted) != 1:
        return None
    tool = accepted[0]
    if not any(row["customer_id"] == customer and row["status"] == "confirmed" and row["seat_count"] == 1
               for row in tool["result"]["game"]["participants"]):
        return None
    ledger = ledger_rows(directory / "chat.sqlite3")
    by_id = {row["message_id"]: row for row in ledger}
    initial = by_id.get(source["message_id"])
    invitation = by_id.get(source.get("quoted_message_id"))
    if not initial or not invitation:
        return None
    checkpoint = report.get("preceding_receipt") or {}
    if (initial["direction"] != "inbound" or initial["kind"] != "private" or initial["sender_id"] != customer
            or initial["text"] != source["text"] or initial["trace_id"] != report["inbound_trace_id"]
            or initial["quoted_message_id"] != invitation["message_id"] or invitation["direction"] != "owner"
            or invitation["recipient_id"] != customer or invitation["kind"] != "private"
            or checkpoint.get("message_id") != invitation["message_id"] or checkpoint.get("text") != invitation["text"]):
        return None
    candidates = [draft for draft in report["before"]["invite_drafts"].values() if draft["status"] == "sent"
                  and draft["game_id"] == game_id and draft["customer_id"] == customer
                  and draft["metadata"].get("manual_delivery_receipt") == invitation["message_id"]]
    if len(candidates) != 1:
        return None
    draft_id = candidates[0]["draft_id"]
    with read_only_database(directory / "agent.sqlite3") as db:
        row = db.execute("SELECT status,payload FROM runtime_games WHERE game_id=?", (game_id,)).fetchone()
        seat = db.execute("SELECT status,seat_count,source FROM runtime_game_participants WHERE game_id=? AND customer_id=?",
                          (game_id, customer)).fetchone()
        invite = db.execute("SELECT status FROM runtime_invite_drafts WHERE game_id=? AND customer_id=? AND draft_id=?",
                            (game_id, customer, draft_id)).fetchone()
        enrolled = dict(db.execute("SELECT customer_id,seat_count FROM runtime_game_participants WHERE game_id=? "
                                   "AND status IN ('joined','confirmed','arrived')", (game_id,)).fetchall())
        transitions = [json.loads(item[0]) for item in db.execute(
            "SELECT payload FROM runtime_state_transitions WHERE trace_id=?",
            (initial["trace_id"],)
        )]
    if not row or row[0] != "ready" or seat != ("confirmed", 1, "candidate_reply") or invite != ("confirmed",):
        return None
    required = {("invite_draft", draft_id, "sent", "confirmed"),
                ("game_participant", f"{game_id}:{customer}", None, "confirmed")}
    for observed in (transitions, tool["state_transitions"]):
        if not required <= {(item["entity_type"], item["entity_id"], item.get("from_status"), item.get("to_status"))
                            for item in observed if item["trace_id"] == initial["trace_id"]}:
            return None
    game = json.loads(row[1])
    source_game = report["before"]["games"][game_id]
    if (game["planned_start_at"] != source_game["planned_start_at"]
            or game["planned_end_at"] != source_game["planned_end_at"]
            or game["requirement"]["duration_hours"] != source_game["requirement"]["duration_hours"]
            or game.get("actual_started_at") is not None):
        return None
    deliveries = report["completion_receipts"]
    allowed = set(report["persisted_facts"]["active_members"])
    if len(allowed) != 4 or set(deliveries) != allowed or enrolled != dict.fromkeys(allowed, 1):
        return None
    receipt_ids = []
    for receiver, message in deliveries.items():
        saved = by_id.get(message["message_id"])
        if (not saved or saved["source_message_id"] != initial["message_id"]
                or (saved["direction"], saved["kind"], saved["recipient_id"], saved["text"]) !=
                ("outbound", "private", receiver, message["text"])):
            return None
        receipt_ids.append(saved["message_id"])
    if len(set(receipt_ids)) != 4:
        return None
    return {"assertion": flag, "source_report_sha256": sha256(report_path.read_bytes()).hexdigest(),
            "kind": "合法候选邀约接受", "recorded_status": "accepted", "same_seat_confirmed": True,
            "game_id": game_id, "incoming_trace_id": initial["trace_id"],
            "quoted_delivery_id": invitation["message_id"], "draft_id": draft_id, "seat_count": seat[1],
            "actual_formation_receipt_ids": receipt_ids, "same_fixed_terms_and_idempotence": True}


def paired_integrity(lanes: dict[str, dict]) -> dict:
    """核对两组真正进入收件箱的原话、系统合同外壳及共享运行时代码。"""
    legacy, candidate = lanes["legacy"], lanes["candidate"]
    step_keys = ("message_id", "sender_id", "recipient_id", "kind", "text", "sent_at")
    fingerprint = legacy["runtime_sha256"]
    common_cases = legacy["cases"].keys() & candidate["cases"].keys()
    pairs = {}
    for name in sorted(common_cases):
        left = {item["step"]: item for item in legacy["cases"][name]["steps"] if item.get("runtime_sha256")}
        right = {item["step"]: item for item in candidate["cases"][name]["steps"] if item.get("runtime_sha256")}
        pairs[name] = {}
        for step in left.keys() & right.keys():
            a, b = left[step], right[step]
            a_inputs = [tuple(row.get(key) for key in step_keys) for row in a["actual_inputs"]]
            b_inputs = [tuple(row.get(key) for key in step_keys) for row in b["actual_inputs"]]
            halves = [a, b]
            pairs[name][step] = {
                "same_actual_inputs": a_inputs == b_inputs,
                "actual_input_count": len(a_inputs),
                "same_runtime": all(item["runtime_sha256"] == fingerprint for item in halves)
                and candidate["runtime_sha256"] == fingerprint,
                "same_provider_model": a["prompt_usage"]["trace_http_models"] == b["prompt_usage"]["trace_http_models"],
                "received_respective_frozen_prompt": all(
                    item["checks"].get("main_model_received_frozen_prompt", False) for item in halves),
            }
    return {"cases": pairs, "runtime_sha256": fingerprint,
            "planned_case_set_equal": legacy["cases"].keys() == candidate["cases"].keys()}


def audit_summary(root: Path) -> int:
    """另存对照审计版，保留初次输出及对前置追踪证据的原始判断。"""
    lanes = {}
    for label in ("legacy", "candidate"):
        variant = root / label
        raw = variant / "comparison.json"
        evidence = raw.read_bytes()
        lane = json.loads(evidence)
        lane["raw_comparison_sha256"] = sha256(evidence).hexdigest()
        for case in lane["cases"].values():
            case["raw_status"] = case["status"]
            for step in case["steps"]:
                source = step.get("report")
                if source is None:
                    continue
                report_path = Path(source)
                report = json.loads(report_path.read_text(encoding="utf-8"))
                if not report.get("exact_invite_checkpoint"):
                    if step["step"] == "register" and (recovery := recover_waitlist_archive(report_path, report)):
                        step["archive_reconciliation"] = recovery
                    if reconciliation := accepted_join_reconciliation(report_path, report):
                        step["raw_status"] = step["status"]
                        step["archive_reconciliation"] = reconciliation
                        step["checks"][reconciliation["assertion"]] = True
                        step["status"] = "passed" if all(step["checks"].values()) else "failed"
                    continue
                step["raw_status"] = step["status"]
                step["prompt_usage"] = attach_prompt_proof(
                    step["checks"], report, report_path.parent, Path(lane["prompt"]))
                step["status"] = "passed" if (step["returncode"] == 0 and report.get("status") == "passed"
                                               and all(step["checks"].values())) else "failed"
            case["status"] = "passed" if all(step["status"] == "passed" for step in case["steps"]) else "failed"
        result = variant / "comparison_audited.json"
        result.write_text(json.dumps(lane, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(result)
        lanes[label] = lane
    parity = root / "paired_integrity.json"
    parity.write_text(json.dumps(paired_integrity(lanes), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


def execute(args) -> int:
    """每例独立子进程；分两种口吻时双方原话、通道和辅助模型配置保持一致。"""
    archive = args.artifact_dir.resolve()
    archive.mkdir(parents=True, exist_ok=True)
    variant = archive / args.label
    variant.mkdir(exist_ok=False)
    prompt = variant / "main-prompt.md"
    prompt.write_bytes(args.prompt.read_bytes())
    cases = args.case or list(ORIGINAL_CASES[:4])
    lane = {"label": args.label, "prompt": str(prompt), "prompt_sha256": sha256(prompt.read_bytes()).hexdigest(),
            "prompt_bytes": prompt.stat().st_size, "runtime_sha256": runtime_fingerprint(), "cases": {}}
    print(f"{args.label}: {prompt.stat().st_size} bytes", flush=True)

    def save_lane():
        path = variant / "comparison.json"
        temp = path.with_name(f".{path.name}.tmp")
        temp.write_text(json.dumps(lane, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temp.replace(path)

    save_lane()
    for case in cases:
        results = []
        case_output = variant / case
        for step in replay_steps(case, case_output):
            if results and results[-1]["status"] != "passed":
                results.append({"step": step.name, "status": "blocked_by_previous_step"})
                break
            command = [sys.executable, str(Path(__file__).resolve()), "--internal-replay", str(prompt), str(step.script),
                       *map(str, step.arguments)]
            trace_log = variant / f"{case}-{step.name}.console.log"
            started = monotonic()
            with trace_log.open("w", encoding="utf-8") as console:
                proc = subprocess.run(command, cwd=ROOT, stdout=console, stderr=subprocess.STDOUT, check=False)
            result = summarize_step(step, proc.returncode, prompt)
            result["elapsed_seconds"] = round(monotonic() - started, 3)
            result["console_log"] = str(trace_log)
            result["runtime_sha256"] = runtime_fingerprint()
            results.append(result)
            print(f"{args.label}/{case}/{step.name}: {result['status']}", flush=True)
        lane["cases"][case] = {"status": "passed" if all(step["status"] == "passed" for step in results) else "failed",
                               "steps": results}
        save_lane()
    return 0 if all(item["status"] == "passed" for item in lane["cases"].values()) else 1


def main() -> int:
    """主提示词路径显式固定；每次重跑保留原有归档。"""
    if len(sys.argv) == 3 and sys.argv[1] == "--audit-archive":
        return audit_summary(Path(sys.argv[2]).resolve())
    if len(sys.argv) > 1 and sys.argv[1] == "--internal-replay":
        run_replay(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4:])
        return 0
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--prompt", type=Path, required=True)
    cli.add_argument("--artifact-dir", type=Path, required=True)
    cli.add_argument("--label", choices=("legacy", "candidate"), required=True)
    cli.add_argument("--case", action="append", choices=ORIGINAL_CASES + COMBINATION_CASES)
    return execute(cli.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
