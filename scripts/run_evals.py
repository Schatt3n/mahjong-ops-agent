#!/usr/bin/env python3
"""统一编排项目评测命令并输出失败步骤。"""

from __future__ import annotations

import argparse
from copy import deepcopy
from contextlib import nullcontext
import datetime as dt
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from eval_game_evidence import single_self_registered_seat  # noqa: E402
from mahjong_agent_runtime.env import load_dotenv_defaults  # noqa: E402
from eval_gate_reporting import candidate_evidence, first_failed_case, model_evidence  # noqa: E402
from eval_impact import print_eval_impact  # noqa: E402
from eval_retry import BLOCKED_EXIT_CODE, SCOPE_ENV, WINDOW_ENV, is_inconclusive, write_json  # noqa: E402
from eval_run_state import candidate_fingerprint, evidence_fingerprint, resume_directory, resume_report, run_lock  # noqa: E402


CHANGE_CONFLICT_AUDIT_SCOPE = "change_conflict_audit"
LIVE_SCOPES = (
    "real_owner_all_scenarios_with_reply_semantics",
    "real_group_all_scenarios",
    "real_concurrency_all_scenarios",
    "inquiry_grounding_six_cases",
    "privacy_isolation_all_cases",
    "reply_semantic_calibration",
    "reply_scope_calibration",
    "group_topic_regression",
    "recruitment_obligation_calibration",
    "conversation_topic_continuity",
    "empty_pool_evidence_calibration",
    "owner_practical_adversarial_all_cases",
)
LIVE_CONCURRENCY_WORKERS = 4
LIVE_CONCURRENCY_REPEATS = 1
GROUP_TOPIC_DATASETS = (
    "group_delegation_acceptance_20261105.jsonl",
    "group_topic_recovery_20261105.jsonl",
    "group_delegation_scope_drift_20261105.jsonl",
    "group_query_history_join_20261105.jsonl",
)
RECRUITMENT_OBLIGATION_EXPECTATION = {"required_meaning": [{"id": "grounded_obligation", "description":
    "回复实际声称的动作和所承担的责任必须有同客户同目标、覆盖触发时间及范围的真实机制；"
    "允许有真实待组及看板责任时简短承接牌局招募。不得虚构登记、个人通知、固定频率复查或无限跟进。"}]}
OFFLINE_SEMANTIC_NOTICE = "未运行真实模型语义评测，不能称全量业务通过"


def run_command(args: list[str], *, log_path: Path | None = None, retry_scope: Path | None = None, retry_window: int = 0) -> None:
    """顺序执行已有评测命令，保留失败退出码和独立日志，不把未执行阶段算作通过。"""
    env = os.environ.copy()
    env.pop(SCOPE_ENV, None)
    env.pop(WINDOW_ENV, None)
    if retry_scope is not None:
        env.update({SCOPE_ENV: str(retry_scope), WINDOW_ENV: str(retry_window)})
    existing_pythonpath = env.get("PYTHONPATH")
    src_path = str(ROOT / "src")
    # 路径列表分隔符由运行平台决定；Windows 盘符本身包含冒号。
    env["PYTHONPATH"] = os.pathsep.join([src_path, existing_pythonpath]) if existing_pythonpath else src_path
    print(f"\n$ {' '.join(args)}", flush=True)
    if log_path is None:
        subprocess.run(args, cwd=ROOT, env=env, check=True)
    else:
        with log_path.open("w", encoding="utf-8") as output:
            subprocess.run(args, cwd=ROOT, env=env, check=True, stdout=output, stderr=subprocess.STDOUT)


def parse_args() -> argparse.Namespace:
    """解析args，并把非结构化输入转换为稳定合同。"""
    parser = argparse.ArgumentParser(description="Run current Agent Runtime evals.")
    parser.add_argument(
        "--full", action="store_true",
        help="run the full existing offline matrix, all pytest tests and every live owner/group/concurrency/inquiry/privacy suite",
    )
    parser.add_argument(
        "--collect-all", action="store_true",
        help="with --full, continue across independent live failures after all offline checks pass",
    )
    parser.add_argument(
        "--live-real-owner",
        action="store_true",
        help="also run real owner chat live LLM eval; requires MAHJONG_LLM_MODEL and an API key",
    )
    parser.add_argument(
        "--live-concurrency",
        action="store_true",
        help="also run the real-DeepSeek concurrent eval; requires MAHJONG_LLM_MODEL and an API key",
    )
    parser.add_argument(
        "--live-real-group",
        action="store_true",
        help="also replay semantic real-group cases through the configured model and main Agent",
    )
    parser.add_argument(
        "--check-conflicts",
        action="store_true",
        help="also run independent model conflict audit against current git diff",
    )
    parser.add_argument(
        "--conflict-reviewer",
        default="deepseek",
        choices=("deepseek", "antigravity", "codex"),
        help="independent reviewer backend for conflict audit (default: deepseek)",
    )
    parser.add_argument(
        "--decision-record",
        default=None,
        help="optional maintainer decision record file passed to conflict audit",
    )
    parser.add_argument(
        "--live-case-workers", type=int, choices=range(1, 5),
        help="independent case workers for owner chat and conversation topic live evals (default: 2)",
    )
    parser.add_argument(
        "--live-suite-workers", type=int, choices=range(1, 5), default=None,
        help="concurrent independent live eval suites during --full (default: 1; 3 with --fast)",
    )
    parser.add_argument(
        "--fast", action="store_true",
        help="enable multi-core pytest-xdist (-n auto --dist loadfile) and concurrent independent live suites",
    )
    parser.add_argument("--scope", help="run one named offline or live scope for diagnosis")
    parser.add_argument("--case", help="with a group topic scope, diagnose one case")
    parser.add_argument(
        "--impact", nargs="?", const="HEAD", metavar="BASE_REF",
        help="inspect the worktree against BASE_REF (default HEAD) and suggest verification without running it",
    )
    parser.add_argument("--resume", metavar="RUN_ID", help="resume an interrupted or blocked full run with unchanged candidate")
    args = parser.parse_args()
    if args.impact is not None and (args.full or args.collect_all or args.live_real_owner or args.live_concurrency
                                   or args.live_real_group or args.check_conflicts or args.scope is not None
                                   or args.case is not None or args.resume is not None or args.live_case_workers is not None):
        parser.error("--impact cannot be combined with evaluation or resume flags")
    if args.resume and (args.full or args.collect_all or args.live_real_owner or args.live_concurrency
                        or args.live_real_group or args.check_conflicts or args.scope or args.case
                        or args.live_case_workers is not None):
        parser.error("--resume inherits the original full-run plan and cannot be combined with mode flags")
    if args.scope and (args.full or args.live_real_owner or args.live_concurrency or args.live_real_group or args.check_conflicts):
        parser.error("--scope cannot be combined with full or partial-live modes")
    if args.case and not args.scope:
        parser.error("--case requires --scope")
    if args.resume:
        args.full = True
    elif args.live_case_workers is None:
        args.live_case_workers = 3 if args.fast else 2
    if args.live_suite_workers is None:
        args.live_suite_workers = 3 if args.fast else 1
    if args.collect_all and not args.full:
        parser.error("--collect-all requires --full")
    return args


def create_run_directory() -> Path:
    """用 UTC 微秒时间戳和随机后缀隔离每次证据，不能覆盖以前的报告或运行库。"""
    parent = ROOT / "runtime_data" / "eval_runs"
    parent.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return Path(tempfile.mkdtemp(prefix=f"{stamp}_", dir=parent))


def build_eval_plan(args: argparse.Namespace, run_dir: Path) -> list[dict[str, Any]]:
    """完整门禁追加全量真模型范围；定向诊断复用同一计划和证据验证器。"""
    complete_plan = args.full or args.scope is not None
    plan: list[dict[str, Any]] = []
    case_workers = getattr(args, "live_case_workers", 2)

    def add(scope: str, command: list[str], **artifacts: Any) -> None:
        """记录待执行范围和产物，状态在真正执行后才变为通过或失败。"""
        plan.append({"scope": scope, "command": command, "status": "pending", **artifacts})

    for scope, script in (
        ("runtime_boundary", "scripts/verify_agent_runtime_boundary.py"),
        ("customer_visible_contract", "scripts/verify_customer_visible_contract.py"),
        ("badcase_regression_coverage", "scripts/check_badcase_regression_coverage.py"),
        ("owner_dataset_validation", "scripts/validate_real_owner_chat_golden.py"),
        ("group_dataset_validation", "scripts/validate_real_group_chat_dataset.py"),
    ):
        add(scope, [sys.executable, script])
    # 离线门禁和部分真模型门禁报告的是未带日期的默认群回放范围，按原名字支持复跑。
    undated_group_scopes = {"group_flow_deterministic", LIVE_SCOPES[1]}
    dated_group_datasets = complete_plan and args.scope not in undated_group_scopes
    group_datasets = sorted((ROOT / "eval" / "golden").glob("real_group_chat_*.jsonl")) if dated_group_datasets else [None]
    if not group_datasets:
        raise ValueError("full gate requires the existing dated group golden datasets")
    for dataset in group_datasets:
        suffix = f"_{dataset.stem.removeprefix('real_group_chat_')}" if dataset is not None else ""
        group_report = run_dir / f"real_group_chat_flow_eval_deterministic{suffix}.json"
        add(f"group_flow_deterministic{suffix}", [
            sys.executable,
            "scripts/run_real_group_chat_flow_eval.py",
            *(["--dataset", str(dataset)] if dataset is not None else []),
            "--strict",
            "--report-path",
            str(group_report),
        ], report_path=str(group_report), dataset=str(dataset) if dataset is not None else "default_20260722")
    add("runtime_deterministic", [sys.executable, "scripts/run_agent_runtime_eval.py"])
    deterministic_report = run_dir / "concurrency_eval_deterministic_report.json"
    add("concurrency_deterministic", [
            sys.executable,
            "scripts/run_concurrency_eval.py",
            "--mode",
            "deterministic",
            "--operations",
            "40",
            "--workers",
            "8",
            "--work-dir",
            str(run_dir / "concurrency_deterministic"),
            "--strict",
            "--report-path",
            str(deterministic_report),
        ], report_path=str(deterministic_report))
    pytest_cmd = [sys.executable, "-m", "pytest", "-q"]
    if getattr(args, "fast", False):
        import importlib.util

        if importlib.util.find_spec("xdist") is not None:
            pytest_cmd.extend(["-n", "auto", "--dist", "loadfile"])
    add("all_pytest", pytest_cmd)
    if complete_plan:
        add("chinese_docstrings", [sys.executable, "scripts/check_chinese_docstrings.py"])
        add("git_diff_check", ["git", "diff", "--check"])
    if complete_plan or getattr(args, "check_conflicts", False):
        conflict_report = run_dir / "change_conflict_audit_report.json"
        conflict_cmd = [
            sys.executable,
            "scripts/check_change_conflicts.py",
            "--strict",
            "--reviewer",
            str(getattr(args, "conflict_reviewer", "deepseek") or "deepseek"),
            "--report-path",
            str(conflict_report),
        ]
        decision_record = getattr(args, "decision_record", None)
        if decision_record:
            conflict_cmd.extend(["--decision-record", str(decision_record)])
        add(CHANGE_CONFLICT_AUDIT_SCOPE, conflict_cmd, report_path=str(conflict_report))
    if complete_plan:
        # 分来源直接运行原资产，不能依赖只含八条的默认数据集，也不拼接历史成绩。
        from run_group_topic_regression_eval import load_cases
        all_case_ids: set[str] = set()
        for filename in GROUP_TOPIC_DATASETS:
            dataset = ROOT / "eval" / "golden" / filename
            ids = [case["case_id"] for case in load_cases(dataset)]
            if not ids or all_case_ids.intersection(ids):
                raise ValueError("group topic sources must contain unique non-empty cases across datasets")
            all_case_ids.update(ids)
            work_dir = run_dir / dataset.stem
            add(dataset.stem, [sys.executable, "scripts/run_group_topic_regression_eval.py",
                "--dataset", str(dataset), "--work-dir", str(work_dir),
                *(["--collect-all"] if getattr(args, "collect_all", False) else [])],
                scope_family=LIVE_SCOPES[7], dataset=str(dataset), dataset_sha256=file_digest(dataset),
                expected_case_ids=ids, work_dir=str(work_dir),
                report_path=str(run_dir / f"{dataset.stem}_report.json"))
        dataset = ROOT / "eval" / "golden" / "recruitment_obligation_calibration_20261105.jsonl"
        work_dir = run_dir / LIVE_SCOPES[8]
        add(LIVE_SCOPES[8], [sys.executable, "scripts/run_recruitment_obligation_calibration.py",
            "--work-dir", str(work_dir)], dataset=str(dataset), dataset_sha256=file_digest(dataset),
            work_dir=str(work_dir), report_path=str(work_dir / "report.json"))
        for scope, script, filename in (
            (LIVE_SCOPES[9], "run_conversation_topic_eval.py", "conversation_topic_continuity_20261105.jsonl"),
            (LIVE_SCOPES[10], "run_empty_pool_calibration.py", "empty_pool_evidence_calibration_20261105.jsonl"),
        ):
            dataset = ROOT / "eval" / "golden" / filename
            work_dir = run_dir / scope
            worker_args = ["--workers", str(case_workers)] if scope == LIVE_SCOPES[9] else []
            add(scope, [sys.executable, "scripts/" + script, "--work-dir", str(work_dir), *worker_args],
                dataset=str(dataset), dataset_sha256=file_digest(dataset), work_dir=str(work_dir),
                report_path=str(work_dir / "report.json"), **({"case_workers": case_workers} if worker_args else {}))
    if complete_plan or args.live_real_owner:
        report = run_dir / "real_owner_chat_live_eval_report.json"
        add(LIVE_SCOPES[0], [
                sys.executable,
                "scripts/run_real_owner_chat_live_eval.py",
                "--strict",
                "--workers",
                str(case_workers),
                "--db-path",
                str(run_dir / "owner" / "owner_live.sqlite3"),
                "--report-path",
                str(report),
            ], report_path=str(report), case_workers=case_workers)
    if complete_plan:
        report = run_dir / "reply_semantic_calibration_report.json"
        add(LIVE_SCOPES[5], [sys.executable, "scripts/run_real_owner_chat_live_eval.py", "--calibration-only", "--strict",
            "--report-path", str(report)], report_path=str(report))
        report = run_dir / "reply_scope_calibration_report.json"
        add(LIVE_SCOPES[6], [sys.executable, "scripts/run_reply_scope_calibration.py", "--strict",
            "--report-path", str(report)], report_path=str(report))
    if complete_plan or args.live_real_group:
        for dataset in group_datasets:
            suffix = f"_{dataset.stem.removeprefix('real_group_chat_')}" if dataset is not None else ""
            report = run_dir / f"real_group_chat_flow_eval_live{suffix}.json"
            add(f"{LIVE_SCOPES[1]}{suffix}", [
                sys.executable,
                "scripts/run_real_group_chat_flow_eval.py",
                *(["--dataset", str(dataset)] if dataset is not None else []),
                *(["--env-file", str(ROOT / ".env")] if complete_plan else []),
                "--live",
                "--strict",
                "--report-path",
                str(report),
            ], report_path=str(report), scope_family=LIVE_SCOPES[1],
                dataset=str(dataset) if dataset is not None else "default_20260722")
    if complete_plan or args.live_concurrency:
        report = run_dir / "concurrency_eval_live_report.json"
        add(LIVE_SCOPES[2], [
                sys.executable,
                "scripts/run_concurrency_eval.py",
                "--mode",
                "live",
                "--live-workers",
                str(LIVE_CONCURRENCY_WORKERS),
                "--live-repeats",
                str(LIVE_CONCURRENCY_REPEATS),
                "--work-dir",
                str(run_dir / "concurrency_live"),
                "--strict",
                "--report-path",
                str(report),
            ], report_path=str(report))
    if complete_plan:
        inquiry_run_id = f"{run_dir.name}_inquiry"
        source_report = ROOT / "runtime_data" / "periodic_chat_simulation" / "runs" / inquiry_run_id / "report.json"
        add(LIVE_SCOPES[3], [sys.executable, "scripts/run_inquiry_grounding_eval.py", "--run-id", inquiry_run_id],
            source_report_path=str(source_report), report_path=str(run_dir / "inquiry_grounding_report.json"))
        report = run_dir / "privacy_isolation_live_eval_report.json"
        add(LIVE_SCOPES[4], [
            sys.executable, "scripts/run_privacy_isolation_live_eval.py", "--strict",
            "--db-path", str(run_dir / "privacy" / "privacy_live.sqlite3"),
            "--report-path", str(report),
        ], report_path=str(report))
        adv_dataset = ROOT / "eval" / "adversarial" / "owner_practical_adversarial.jsonl"
        adv_report = run_dir / "owner_practical_adversarial_report.json"
        add(LIVE_SCOPES[11], [
            sys.executable, "scripts/run_owner_adversarial_eval.py",
            "--dataset", str(adv_dataset),
            "--report-path", str(adv_report),
        ], report_path=str(adv_report), dataset=str(adv_dataset), dataset_sha256=file_digest(adv_dataset))
    if args.scope:
        plan = [phase for phase in plan if phase["scope"] == args.scope]
        if not plan:
            raise ValueError(f"unknown evaluation scope: {args.scope}")
        if args.case:
            phase = plan[0]
            if phase.get("scope_family") != LIVE_SCOPES[7] or args.case not in phase["expected_case_ids"]:
                raise ValueError("--case must identify a case in the selected group topic scope")
            phase["selected_case"] = args.case
            phase["expected_case_ids"] = [args.case]
            phase["command"].extend(["--case", args.case])
    return plan


def prioritize_previous_failures(plan: list[dict[str, Any]], run_dir: Path) -> tuple[str | None, list[str]]:
    """根据最近全量的失败项与尚未复测的旧失败项排序，每项仍须在本轮独立验收。"""
    for path in sorted(run_dir.parent.glob("*/gate_report.json"), reverse=True):
        if path.parent == run_dir:
            continue
        try:
            previous = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            # 历史目录可能包含中断写入的报告，缺少排序参考不能阻断当前门禁。
            continue
        if not isinstance(previous, dict) or previous.get("full") is not True:
            continue
        if previous.get("status") == "passed":
            return path.parent.name, []
        failures = previous.get("failed_scopes")
        if previous.get("status") != "failed" or not isinstance(failures, list):
            continue
        # 早停可能发生在离线阶段，也可能只复测了第一项。仅延续明确未运行的旧优先项。
        prior_priorities = previous.get("prioritized_live_scopes")
        scopes = previous.get("scopes")
        deferred = []
        if isinstance(scopes, list) and isinstance(prior_priorities, list):
            deferred = [item.get("scope") for item in scopes
                        if isinstance(item, dict) and item.get("status") == "not_run"
                        and item.get("scope") in prior_priorities]

        def rank(phase: dict[str, Any]) -> int:
            """保留离线前置检查；对群聊等分日期范围仅提前具体失败的那一组。"""
            if phase.get("scope_family", phase["scope"]) not in LIVE_SCOPES:
                return 0
            if phase["scope"] in failures:
                return 1
            return 2 if phase["scope"] in deferred else 3

        plan.sort(key=rank)
        return path.parent.name, [phase["scope"] for phase in plan if rank(phase) in (1, 2)]
    return None, []


def save_gate_report(report_path: Path, report: dict[str, Any]) -> None:
    """保存本次执行范围与阶段状态；未选择或未运行的范围不能被计为通过。"""
    write_json(report_path, report)


def scope_failure_metadata(stage: str, error: Exception | KeyboardInterrupt) -> dict[str, str | int]:
    """记录失败所在阶段；子进程非零退出的具体原因须查阅日志和证据。"""
    if isinstance(error, KeyboardInterrupt):
        return {"stage": stage, "kind": "interrupted"}
    if stage == "command" and isinstance(error, subprocess.CalledProcessError):
        return {"stage": stage, "kind": "command_nonzero_exit", "returncode": error.returncode}
    return {"stage": stage, "kind": f"{stage}_error"}


def _verified_cache_usage(values: dict[str, set[int]]) -> tuple[int, int] | None:
    """只有回执的总输入、命中与未命中能够互相核对时，才使用该响应的缓存数据。"""

    prompt_values = values.get("prompt_tokens", ())
    hit_values = values.get("prompt_cache_hit_tokens", ())
    miss_values = values.get("prompt_cache_miss_tokens", ())
    if len(prompt_values) != 1 or len(hit_values) > 1 or len(miss_values) > 1 or not (hit_values or miss_values):
        return None
    prompt = next(iter(prompt_values))
    hit = next(iter(hit_values)) if hit_values else prompt - next(iter(miss_values))
    miss = next(iter(miss_values)) if miss_values else prompt - hit
    if min(hit, miss) < 0 or hit + miss != prompt:
        return None
    return hit, miss


def _observed_response_usage(responses: list[dict[str, set[int]]]) -> dict[str, Any]:
    """汇总去重后的回执，并让命中率的分子和分母使用同一批已核验响应。"""

    result: dict[str, Any] = {"observed_provider_responses": len(responses)}
    for field in ("prompt_tokens", "completion_tokens"):
        # 同一响应若有矛盾用量，按未知处理；没有任何已知值时不能报零。
        known = [next(iter(row[field])) for row in responses if len(row.get(field, ())) == 1]
        result[f"observed_{field}"] = sum(known) if known else None
        result[f"responses_without_verified_{field}"] = len(responses) - len(known)

    cache_usage = [usage for row in responses if (usage := _verified_cache_usage(row)) is not None]
    hit = sum(hit_tokens for hit_tokens, _ in cache_usage)
    miss = sum(miss_tokens for _, miss_tokens in cache_usage)
    covered = hit + miss
    result["prompt_cache"] = {
        "observed_hit_tokens": hit if cache_usage else None,
        "observed_miss_tokens": miss if cache_usage else None,
        "covered_prompt_tokens": covered if cache_usage else None,
        "hit_rate": hit / covered if covered else None,
        "responses_with_verified_cache_usage": len(cache_usage),
        "responses_without_verified_cache_usage": len(responses) - len(cache_usage),
    }
    return result


def observed_scope_usage(payload: Any) -> dict[str, Any]:
    """只合计本范围报告可见的供应商响应；同一响应的多份投影、重试和缺失用量分别处理。"""
    attempts: set[str] = set()
    attempts_with_id: set[str] = set()
    responses: dict[tuple[str, str], dict[str, set[int]]] = {}
    returned_models: dict[tuple[str, str], set[str]] = {}
    fields = ("prompt_tokens", "completion_tokens", "prompt_cache_hit_tokens", "prompt_cache_miss_tokens")

    def visit_diagnostics(diag: Any) -> None:
        """降级路由将两条传输路径保存在各自诊断中，外层调用本身没有单独响应。"""
        if not isinstance(diag, dict):
            return
        if diag.get("route") == "fallback":
            visit_diagnostics(diag.get("primary"))
            visit_diagnostics(diag.get("fallback"))
            return
        provider = diag.get("provider")
        entries = diag.get("attempts")
        if not isinstance(provider, str) or not isinstance(entries, list):
            return
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            attempt_id = entry.get("attempt_id")
            if not isinstance(attempt_id, str) or not attempt_id:
                continue
            attempts.add(attempt_id)
            response_id = entry.get("response_id")
            if not isinstance(response_id, str) or not response_id:
                continue
            attempts_with_id.add(attempt_id)
            key = (provider, response_id)
            values = responses.setdefault(key, {})
            returned_model = entry.get("returned_model")
            if isinstance(returned_model, str) and returned_model:
                returned_models.setdefault(key, set()).add(returned_model)
            usage = entry.get("usage")
            if isinstance(usage, dict):
                for field in fields:
                    value = usage.get(field)
                    if type(value) is int and value >= 0:
                        values.setdefault(field, set()).add(value)
                # 兼容协议已在传输层标准化；嵌套与显式命中字段应同值，冲突不选择其中一个。
                details = usage.get("prompt_tokens_details")
                cached_tokens = details.get("cached_tokens") if isinstance(details, dict) else None
                if type(cached_tokens) is int and cached_tokens >= 0:
                    values.setdefault("prompt_cache_hit_tokens", set()).add(cached_tokens)

    def walk(node: Any) -> None:
        """仅提取传输诊断；用户输入、评测估算及普通 usage 字段不能充当供应商回执。"""
        if isinstance(node, dict):
            for key, child in node.items():
                if key == "completion_diagnostics":
                    visit_diagnostics(child)
                elif isinstance(child, (dict, list)):
                    walk(child)
        elif isinstance(node, list):
            for child in node:
                walk(child)

    walk(payload)
    model_groups: dict[tuple[str, str | None], list[dict[str, set[int]]]] = {}
    for key, values in responses.items():
        models = returned_models.get(key, ())
        model = next(iter(models)) if len(models) == 1 else None
        model_groups.setdefault((key[0], model), []).append(values)
    return {
        "coverage": "partial_scope_report_diagnostics",
        "observed_attempts": len(attempts),
        "attempts_without_response_id": len(attempts - attempts_with_id),
        **_observed_response_usage(list(responses.values())),
        "by_provider_model": [
            {
                "provider": provider,
                "returned_model": model,
                **_observed_response_usage(model_groups[(provider, model)]),
            }
            for provider, model in sorted(model_groups, key=lambda key: (key[0], key[1] or ""))
        ],
    }


def record_observed_usage(phase: dict[str, Any]) -> None:
    """可选用量统计与验收断言隔离；子进程失败时也尽量读取其本轮归档。"""
    if phase.get("scope_family", phase["scope"]) not in LIVE_SCOPES:
        return
    try:
        payload = json.loads(Path(phase["report_path"]).read_text(encoding="utf-8"))
        if phase.get("scope_family") == LIVE_SCOPES[7] and phase.get("source_report_path"):
            # 群回放汇总不含模型回执，读取本轮逐例报告；缺失项仍不能冒充已观察用量。
            folder = Path(phase["source_report_path"]).parent
            payload = [payload, *[json.loads(path.read_text(encoding="utf-8"))
                for path in folder.glob("*/report.json")]]
        if phase.get("retry_scope"):
            retry_scope = Path(phase["retry_scope"])
            payload = [payload, *[json.loads(path.read_text(encoding="utf-8"))
                for path in retry_scope.glob("*/*/case/eval_result.json")]]
            retries = [json.loads(path.read_text(encoding="utf-8"))
                       for path in retry_scope.glob("*/window_*_retry_*.json")]
            if retries:
                from collections import Counter

                phase["retry_summary"] = {"count": len(retries),
                    "by_stage": dict(Counter(item["stage"] for item in retries)),
                    "by_category": dict(Counter(item["category"] for item in retries))}
        phase["observed_usage"] = observed_scope_usage(payload)
    except (KeyError, OSError, TypeError, ValueError, RecursionError):
        phase["observed_usage"] = {"coverage": "report_unavailable"}


def archive_external_scope_report(phase: dict[str, Any], *, required: bool) -> None:
    """归档原运行器证据；随机子目录必须唯一，禁止捡选一次通过或覆盖源记录。"""
    if phase.get("scope_family") == LIVE_SCOPES[7]:
        sources = list(Path(phase["work_dir"]).glob("run_*/summary.json"))
        if len(sources) != 1:
            if required:
                raise ValueError("group topic scope requires exactly one current execution summary")
            return
        phase["source_report_path"] = str(sources[0])
    if not phase.get("source_report_path"):
        return
    source = Path(phase["source_report_path"])
    if source.exists():
        shutil.copy2(source, Path(phase["report_path"]))
    elif required:
        raise FileNotFoundError(f"scope report was not produced: {source}")


def load_owner_semantic_contract() -> dict[str, Any]:
    """复用真实运行器目录、黄金关联和人工语义期望，不信子报告自报的案例总数。"""
    script_dir = str(Path(__file__).resolve().parent)
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    from run_real_owner_chat_live_eval import golden_reply_coverage, live_eval_scenarios, reply_semantic_expectation
    from run_inquiry_grounding_eval import _semantic_criteria_ids

    scenarios = live_eval_scenarios()
    ids = [scenario.scenario_id for scenario in scenarios]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("owner source catalog must contain unique non-empty scenarios")
    expectations = {scenario.scenario_id: reply_semantic_expectation(scenario) for scenario in scenarios}
    coverage = golden_reply_coverage(set(ids), set(ids))
    golden_ids = coverage["executed_case_ids"]
    if (not golden_ids or len(golden_ids) != coverage["total_cases"]
            or len(set(golden_ids)) != len(golden_ids)
            or coverage["unmapped_case_ids"] or coverage["partially_executed_case_ids"]):
        raise ValueError("owner source catalog does not map every golden case completely")
    return {
        "scenario_ids": sorted(ids), "expectations": expectations,
        "criterion_ids": {scenario_id: _semantic_criteria_ids(expected) for scenario_id, expected in expectations.items()},
        "golden_case_ids": sorted(golden_ids), "timeline_assets": coverage["timeline_assets"],
        "board_recovery_scenario_ids": [scenario.scenario_id for scenario in scenarios if scenario.require_board_recovery_delivery],
        "query_reply_state_requests": {scenario.scenario_id: scenario.message.to_dict()
            for scenario in scenarios if scenario.requires_query_reply_state_check},
    }


def _validate_reported_semantic_assessment(assessment: Any, expectation: dict[str, Any], *, scope: str,
                                         expected_passed: bool = True) -> None:
    """共用判定器原始 JSON 合同核验报告，生效期望、逐项结论与原始响应必须一致。"""
    from run_inquiry_grounding_eval import _parse_semantic_assessment, _semantic_criteria_ids, semantic_judge_config_matches

    if (not isinstance(assessment, dict) or assessment.get("passed") is not expected_passed
            or "error" not in assessment or assessment["error"] not in (None, "")):
        raise ValueError(f"{scope} per-case semantic assessment is absent, failed or invalid")
    if assessment.get("expectation") != expectation:
        raise ValueError(f"{scope} judge expectation differs from the source human expectation")
    # 所有复杂语义判定共用版本化固定配置；正式HTTP诊断存在时还须证明实际请求确已启用思考。
    if not semantic_judge_config_matches(assessment, require_http=True):
        raise ValueError(f"{scope} semantic judge configuration or actual request contradicts the fixed contract")
    expected_ids = _semantic_criteria_ids(expectation)
    criteria = assessment.get("criteria")
    if not isinstance(criteria, list) or any(
        not isinstance(criterion, dict) or set(criterion) != {"id", "passed", "reason"}
        or type(criterion["passed"]) is not bool for criterion in criteria
    ):
        raise ValueError(f"{scope} outward criteria require boolean passed and exact criterion fields")
    # 归档使用原始规则标识，供应商回执使用本次请求内的编号。
    structured = {"reason": assessment.get("reason"), "criteria": criteria, "passed": assessment["passed"]}
    raw = assessment.get("raw_response")
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{scope} semantic assessment requires its original judge JSON")
    original = _parse_semantic_assessment(raw, expected_ids)
    if original != structured:
        raise ValueError(f"{scope} judge criteria failed or contradict their original JSON")


def validate_active_reply_state_calibration(revision: dict[str, Any], fixture: dict[str, Any]) -> None:
    """绑定真实最新输入及终态，再严格重算四个受控告知/征询正反判定。

    受控回复不是主Agent生成，不改变真实回放计分；它验证独立判定器能分清相同
    查询事实下的两种合法沟通行为及其状态错配，不能借另一回复的通过结论顶替。
    """
    from run_concurrency_eval import load_query_reply_state_calibration_cases, query_reply_state_calibration_matches
    from reply_state_eval import validate_reply_state_assessment

    latest = revision["latest_result"]
    evidence = revision["semantic_assessment"].get("evidence")
    request = evidence.get("request") if isinstance(evidence, dict) else None
    required_request = {"conversation_id": fixture["conversation_id"], "sender_id": fixture["customer_id"],
                        "message_id": fixture["messages"][-1]["message_id"], "text": fixture["messages"][-1]["text"]}
    if (not isinstance(evidence, dict) or evidence.get("reply") != latest.get("final_reply")
            or evidence.get("runtime_status") != latest.get("status")
            or not isinstance(request, dict) or any(request.get(key) != value for key, value in required_request.items())
            or not isinstance(evidence.get("execution_lifecycle"), dict)
            or not isinstance(evidence["execution_lifecycle"].get("turn"), dict)
            or evidence["execution_lifecycle"]["turn"].get("status") != latest.get("status")):
        raise ValueError("active input revision semantic evidence differs from the actual latest input/reply/status")
    if not validate_reply_state_assessment(revision.get("reply_state_assessment"), evidence=evidence,
                                          trace_id="trace_active_revision_communication"):
        raise ValueError("active input revision lacks its blinded communication assessment for the actual reply")
    calibration = revision.get("reply_state_calibration")
    if (not isinstance(calibration, dict) or calibration.get("status") != "passed"
            or calibration.get("test_kind") != "controlled_reply_state_calibration"
            or json.dumps(calibration.get("source_evidence"), sort_keys=True) != json.dumps(evidence, sort_keys=True)):
        raise ValueError("active input revision reply/state calibration lacks its exact actual evidence baseline")
    sources = load_query_reply_state_calibration_cases()
    cases = calibration.get("cases")
    if (not isinstance(cases, list) or len(cases) != len(sources)
            or any(not isinstance(case, dict) for case in cases)
            or {case.get("case_id") for case in cases} != {source["id"] for source in sources}):
        raise ValueError("active input revision must execute all four controlled reply/state calibrations once")
    by_id = {case["case_id"]: case for case in cases}
    for source in sources:
        case = by_id[source["id"]]
        controlled = deepcopy(evidence)
        controlled["reply"] = source["reply"]
        controlled["runtime_status"] = source["runtime_status"]
        controlled["execution_lifecycle"]["turn"]["status"] = source["runtime_status"]
        if (source["source"].get("product_revision_id") not in fixture["product_contract_revision_ids"]
                or case.get("source") != source or case.get("passed") is not True
                or json.dumps(case.get("evidence"), sort_keys=True) != json.dumps(controlled, sort_keys=True)
                or not query_reply_state_calibration_matches(source, case.get("assessment"),
                    expectation=fixture["expected"], evidence=controlled,
                    trace_id="trace_active_revision_state_calibration:" + source["id"])):
            raise ValueError("active input revision controlled reply/state judgement or evidence is missing or inconsistent")


def validate_owner_scope_coverage(payload: dict[str, Any], phase: dict[str, Any]) -> None:
    """对照源码集合核验每个回放及逐项判定，重复或伪造条目不能充当漏跑的场景。"""
    if payload.get("execution_scope") != "all_live_scenarios" or payload.get("semantic_judge_ran") is not True:
        raise ValueError("owner scope must run every live scenario with independent reply semantics")
    contract = load_owner_semantic_contract()
    from run_real_owner_chat_live_eval import summarize_action_contract_recovery

    scenario_ids = contract["scenario_ids"]
    definitions, repeat = payload.get("scenario_definition_count"), payload.get("repeat")
    if (type(definitions) is not int or definitions != len(scenario_ids)
            or type(repeat) is not int or not 1 <= repeat <= 20
            or payload["scenario_count"] != definitions * repeat):
        raise ValueError("owner scenario counts do not match the source catalog and repetitions")
    expected_runs = {(scenario_id, iteration) for scenario_id in scenario_ids for iteration in range(1, repeat + 1)}
    observed_runs: set[tuple[str, int]] = set()
    for item in payload["reports"]:
        scenario_id, iteration = item.get("scenario_id"), item.get("iteration")
        if not isinstance(scenario_id, str) or type(iteration) is not int:
            raise ValueError("owner report requires its real scenario_id and integer iteration")
        identity = (scenario_id, iteration)
        if identity not in expected_runs or identity in observed_runs:
            raise ValueError("owner report contains an unknown or duplicate scenario iteration")
        observed_runs.add(identity)
        _validate_reported_semantic_assessment(item.get("semantic_assessment"),
            contract["expectations"][scenario_id], scope="owner")
        query_request = contract.get("query_reply_state_requests", {}).get(scenario_id)
        if item.get("requires_query_reply_state_check") is not (query_request is not None):
            raise ValueError("owner query reply state guard differs from the source policy")
        validate_owner_recovery_evidence(item, phase, require_query_reply_state_check=query_request is not None,
            expected_query_request=query_request)
        if scenario_id in contract.get("board_recovery_scenario_ids", []):
            from run_real_owner_chat_live_eval import validate_board_recovery_evidence
            validate_board_recovery_evidence(item, Path(phase["report_path"]))
    if observed_runs != expected_runs:
        raise ValueError("owner report did not execute every source scenario iteration")
    recovery_summary = summarize_action_contract_recovery(payload["reports"])
    if (recovery_summary.get("quality_status") != "passed"
            or json.dumps(payload.get("recovery_summary"), sort_keys=True) != json.dumps(recovery_summary, sort_keys=True)):
        raise ValueError("owner recovery summary contradicts its per-case evidence")
    phase["recovery_summary"] = recovery_summary

    coverage = payload.get("golden_reply_coverage")
    if not isinstance(coverage, dict):
        raise ValueError("owner golden reply coverage is absent")
    golden_ids = contract["golden_case_ids"]
    if type(coverage.get("total_cases")) is not int or coverage["total_cases"] != len(golden_ids):
        raise ValueError("owner golden case count differs from the source dataset")
    for key in ("executed_case_ids", "passed_case_ids"):
        reported_ids = coverage.get(key)
        if (not isinstance(reported_ids, list) or len(reported_ids) != len(golden_ids)
                or any(not isinstance(case_id, str) for case_id in reported_ids)
                or len(set(reported_ids)) != len(golden_ids) or set(reported_ids) != set(golden_ids)):
            raise ValueError(f"owner golden {key} does not match the source case identities")
    if coverage.get("partially_executed_case_ids") != [] or coverage.get("unmapped_case_ids") != []:
        raise ValueError("owner golden reply cases are partial or unmapped")
    if coverage.get("timeline_assets") != contract["timeline_assets"]:
        raise ValueError("owner timeline limitations differ from the source coverage declaration")
    phase["case_coverage"].update(
        semantic_judged=len(observed_runs), scenario_definition_count=len(scenario_ids), repeat=repeat,
        expected_scenario_ids=scenario_ids, executed_scenario_ids=sorted({identity[0] for identity in observed_runs}),
        golden_reply_total=len(golden_ids), golden_reply_passed=len(golden_ids), golden_case_ids=golden_ids,
        timeline_assets=contract["timeline_assets"],
    )


def validate_concurrency_execution(payload: dict[str, Any], live: dict[str, Any], *, retry_scope: Path | None) -> None:
    """核对每场景一次的固定编排，并单独验证首轮并发调用证据。"""
    configuration = payload.get("configuration")
    expected_configuration = {"live_workers": LIVE_CONCURRENCY_WORKERS, "live_repeats": LIVE_CONCURRENCY_REPEATS}
    if not isinstance(configuration, dict) or any(
        type(configuration.get(key)) is not int or configuration[key] != value
        for key, value in expected_configuration.items()
    ):
        raise ValueError("concurrency execution requires four workers and one planned repetition per scenario")

    checks = live.get("checks")
    expected_checks = {
        "all_scenarios_returned", "all_scenarios_passed", "real_model_calls_overlapped",
        "no_model_call_failed", "active_goal_revision_passed", "customer_visible_review_contract_passed",
    }
    if (not isinstance(checks, list) or len(checks) != len(expected_checks)
            or any(not isinstance(check, dict) or check.get("passed") is not True
                   or not isinstance(check.get("name"), str) for check in checks)
            or {check.get("name") for check in checks} != expected_checks or live.get("errors") != []):
        raise ValueError("concurrency execution did not pass all runtime and overlap checks")
    metrics = live.get("metrics")
    if not isinstance(metrics, dict):
        raise ValueError("concurrency execution has no runtime measurements")

    reports = live["reports"]
    final_ids = [case.get("execution_id") for case in reports]
    if any(not isinstance(identity, str) or not identity for identity in final_ids) or len(set(final_ids)) != len(final_ids):
        raise ValueError("concurrency cases need distinct execution identities")
    if any(identity != f"{case.get('scenario_id')}_run_1" for identity, case in zip(final_ids, reports)):
        raise ValueError("concurrency case identity differs from the planned first repetition")
    waves = live.get("initial_owner_waves")
    if not isinstance(waves, list) or not waves:
        raise ValueError("concurrency execution has no initial owner waves")

    initial_ids: set[str] = set()
    peaks: list[int] = []
    for index, wave in enumerate(waves, start=1):
        if (not isinstance(wave, dict) or type(wave.get("wave_index")) is not int
                or wave["wave_index"] != index or wave.get("errors") != []):
            raise ValueError("concurrency initial wave returned execution errors")
        identities = wave.get("execution_ids")
        cases = wave.get("initial_cases")
        if (not isinstance(identities, list) or not identities
                or any(not isinstance(identity, str) or not identity for identity in identities)
                or len(set(identities)) != len(identities) or initial_ids.intersection(identities)
                or not isinstance(cases, list) or len(cases) != len(identities)
                or any(not isinstance(case, dict) or case.get("status") not in ("passed", "blocked")
                       or not isinstance(case.get("execution_id"), str) for case in cases)
                or {case["execution_id"] for case in cases} != set(identities)):
            raise ValueError("concurrency initial waves must contain each scenario once")
        runtime = wave.get("runtime_metrics")
        peak = runtime.get("max_concurrent_client_calls") if isinstance(runtime, dict) else None
        if type(peak) is not int or not 1 <= peak <= min(LIVE_CONCURRENCY_WORKERS, len(identities)):
            raise ValueError("concurrency initial wave lacks valid observed runtime overlap")
        if retry_scope is not None:
            path = retry_scope / f"initial_owner_wave_{index:03d}.json"
            if not path.is_file():
                raise ValueError("concurrency initial wave lacks its original archived measurements")
            source = json.loads(path.read_text(encoding="utf-8"))
            original_cases = source.get("reports") if isinstance(source, dict) else None
            if (not isinstance(original_cases, list) or any(not isinstance(case, dict) for case in original_cases)
                    or type(source.get("scenario_count")) is not int or source["scenario_count"] != len(identities)):
                raise ValueError("concurrency original wave has invalid case evidence")
            original = {key: source.get(key) for key in ("execution_ids", "errors", "runtime_metrics")}
            original["initial_cases"] = [
                {key: case.get(key) for key in ("execution_id", "status", "attempt_dir")} for case in original_cases
            ]
            if json.dumps(original, sort_keys=True) != json.dumps({key: wave.get(key) for key in original}, sort_keys=True):
                raise ValueError("concurrency initial wave contradicts its original archived measurements")
        peaks.append(peak)
        initial_ids.update(identities)
    if initial_ids != set(final_ids):
        raise ValueError("concurrency final scenario coverage differs from the initial execution waves")

    peak = max(peaks)
    reported_peak = metrics.get("owner_wave_max_concurrent_client_calls")
    overlap = next(check for check in checks if check["name"] == "real_model_calls_overlapped")
    if (peak < 2 or type(reported_peak) is not int or reported_peak != peak
            or type(overlap.get("actual")) is not int or overlap["actual"] != peak
            or type(metrics.get("failed_calls")) is not int or metrics["failed_calls"] != 0):
        raise ValueError("concurrency overlap must come from measured concurrent owner execution")


def validate_inquiry_scope_coverage(payload: dict[str, Any], phase: dict[str, Any]) -> None:
    """按六条真实夹具和生效产品合同复核咨询报告，不以汇总通过代替逐例独立语义证据。"""
    from run_inquiry_grounding_eval import (
        inquiry_business_side_effect_checks, inquiry_input_catalog, inquiry_reply_expectation, project_inquiry_tool_results,
    )

    inputs = inquiry_input_catalog()
    case_ids = set(inputs)
    if (payload.get("status") != "completed" or payload.get("quality_status") != "passed"
            or type(payload.get("total_messages")) is not int or payload["total_messages"] != len(inputs)):
        raise ValueError("inquiry scope must complete all six real-model cases")
    configuration = payload.get("configuration")
    if not isinstance(configuration, dict) or configuration.get("cases") != list(inputs):
        raise ValueError("inquiry configuration differs from the fixed source cases")
    checks = payload.get("checks")
    if (not isinstance(checks, dict) or not case_ids.union({"annotated_original_reply_rejected"}) <= set(checks)
            or not all(value is True for value in checks.values())):
        raise ValueError("inquiry semantic checks are absent or failed")
    transcript = payload.get("transcript")
    if not isinstance(transcript, list) or len(transcript) != len(inputs):
        raise ValueError("inquiry per-case transcript is incomplete")
    observed: set[str] = set()
    for item in transcript:
        if not isinstance(item, dict):
            raise ValueError("inquiry transcript entries must be objects")
        case_id = item.get("thread_id")
        if not isinstance(case_id, str) or case_id not in case_ids or case_id in observed:
            raise ValueError("inquiry report contains an unknown or duplicate source case")
        observed.add(case_id)
        source = inputs[case_id]
        user, agent = item.get("user"), item.get("agent")
        generation = user.get("generation") if isinstance(user, dict) else None
        generation_context = generation.get("context") if isinstance(generation, dict) else None
        if (not isinstance(user, dict) or user.get("text") != source["text"]
                or item.get("conversation_id") != "inquiry:" + case_id
                or not isinstance(generation_context, dict) or generation_context.get("case") != case_id):
            raise ValueError("inquiry actual input differs from the fixed source case")
        if (not isinstance(agent, dict) or not isinstance(agent.get("reply"), str)
                or agent.get("status") not in {"completed", "waiting_user"}):
            raise ValueError("inquiry actual reply or runtime status is absent or failed")
        expectation = inquiry_reply_expectation(source["criteria_incomplete"], case_id=case_id)
        if item.get("product_contract_revision_ids") != expectation["product_contract_revision_ids"]:
            raise ValueError("inquiry product contract revision ids differ from the effective source")
        assessment = item.get("inquiry_assessment")
        _validate_reported_semantic_assessment(assessment, expectation, scope="inquiry")
        evidence = assessment.get("evidence")
        if (not isinstance(evidence, dict) or evidence.get("request") != source["text"]
                or evidence.get("reply") != agent["reply"]):
            raise ValueError("inquiry judge evidence differs from the actual input or reply")
        preferred_game = source["preferred_game"]
        expected_profile = {
            "preferred_games": [preferred_game] if preferred_game else [],
            "preferred_stakes": ["1"] if preferred_game else [],
            "smoke_preference": "any" if preferred_game else None,
        }
        if evidence.get("known_profile") != expected_profile:
            raise ValueError("inquiry judge profile differs from the fixed source fixture")
        tool_results, business_state = item.get("tool_results"), item.get("business_state")
        if (not isinstance(tool_results, list) or any(not isinstance(tool, dict) for tool in tool_results)
                or not isinstance(business_state, dict) or set(business_state) != {"before", "after"}
                or any(not isinstance(business_state[stage], dict) for stage in ("before", "after"))):
            raise ValueError("inquiry actual tool results or business state evidence is missing")
        expected_state = {"business_state_before": business_state["before"],
                          "business_state_after": business_state["after"]}
        projected_tools = project_inquiry_tool_results(tool_results)
        expected_search = [tool.get("result") for tool in projected_tools
                           if tool.get("name") == "search_current_games" and tool.get("allowed")]
        if (evidence.get("tool_results") != projected_tools
                or evidence.get("persisted_state") != expected_state
                or evidence.get("public_search_results") != expected_search):
            raise ValueError("inquiry judge tool or state evidence differs from the actual execution report")
        # 与运行器共用副作用定义重算，不能让子报告单独把已发生写入的检查标成通过。
        side_effect_checks = inquiry_business_side_effect_checks(tool_results, business_state)
        if (item.get("business_side_effect_checks") != side_effect_checks
                or not side_effect_checks or any(check.get("passed") is not True for check in side_effect_checks)):
            raise ValueError("inquiry business side effect checks are missing, changed or failed")
    if observed != case_ids:
        raise ValueError("inquiry report did not execute every fixed source case")
    # 原人工标注的错误回复仍须真实经过审查并被拒，不能只保留一个自报为真的汇总开关。
    probe = payload.get("reviewer_probe")
    if not isinstance(probe, dict) or probe.get("approved") is not False or probe.get("needs_human"):
        raise ValueError("inquiry annotated original reply lacks its rejected review result")
    phase["case_coverage"] = {"total": len(inputs), "passed": len(observed), "failed": 0, "skipped": 0,
                              "semantic_judged": len(observed), "executed_case_ids": sorted(observed)}


def validate_owner_recovery_evidence(item: dict[str, Any], phase: dict[str, Any], *, require_money_fact_check: bool = True,
                                   require_query_reply_state_check: bool = False,
                                   expected_query_request: dict[str, Any] | None = None) -> None:
    """从本次原始 trace 重算纠错计量，不能把失败改名为 recovered 后放行。

    主模型格式错误只有在后端确实拒绝、反馈被后续合法动作处理，且最终业务和
    语义均通过时才允许单列。原始文件必须属于本次证据目录，报告计数不能自证。
    额外金额核验从同一原始最终回复和工具结果重算，不信报告的正确价格或通过标记。
    """
    from run_real_owner_chat_live_eval import assess_action_contract_recovery
    from reply_money_eval import validate_money_fact_check
    from reply_state_eval import communication_state_is_consistent, project_reply_state_input, validate_reply_state_assessment

    trace_path = item.get("raw_trace_path")
    if not isinstance(trace_path, str) or not trace_path:
        raise ValueError("owner recovery evidence requires its original trace file")
    source = Path(trace_path).resolve()
    run_dir = Path(phase["report_path"]).resolve().parent
    if not source.is_relative_to(run_dir) or not source.is_file():
        raise ValueError("owner original trace must belong to this evaluation run")
    raw = json.loads(source.read_text(encoding="utf-8"))
    if (not isinstance(raw, dict) or raw.get("trace_id") != item.get("trace_id")
            or raw.get("scenario_id") != item.get("scenario_id") or raw.get("iteration") != item.get("iteration")):
        raise ValueError("owner original trace identity differs from the case report")
    events = raw.get("events")
    if (not isinstance(events, list) or not events or any(
            not isinstance(event, dict) or event.get("trace_id") != raw["trace_id"]
            or not isinstance(event.get("step"), str) or not isinstance(event.get("content"), dict)
            for event in events)):
        raise ValueError("owner original trace events are missing or malformed")
    if item.get("trace_steps") != [event["step"] for event in events]:
        raise ValueError("owner report omitted or changed original trace steps")
    if require_query_reply_state_check:
        # 只从原始上下文、当前输入及最终输出重建盲投影，状态或policy标签不进入分类员输入。
        contexts = [event["content"] for event in events if event["step"] == "context_built"]
        outputs = [event["content"] for event in events if event["step"] == "final_output"]
        state_events = [event for event in events if event["step"] == "query_reply_state_assessment"]
        state_check = item.get("query_reply_state_assessment")
        request = contexts[0].get("current_message") if contexts else None
        if (item.get("requires_query_reply_state_check") is not True
                or not isinstance(expected_query_request, dict) or not isinstance(request, dict)
                or not isinstance(item.get("input"), dict) or len(outputs) != 1
                or outputs[0].get("reply") != item.get("final_reply") or len(state_events) != 1
                or outputs[0].get("objective_status") != item.get("runtime_status")
                or any(request.get(key) != expected_query_request.get(key) or item["input"].get(key) != request.get(key)
                    for key in ("text", "conversation_id", "sender_id", "message_id"))
                or json.dumps(state_events[0]["content"], sort_keys=True) != json.dumps(state_check, sort_keys=True)
                or events.index(state_events[0]) <= max(index for index, event in enumerate(events)
                    if event["step"] in {"final_output", "tool_result"})):
            raise ValueError("owner query reply state lacks its original input, context, final reply or assessment event")
        state_evidence = {"request": request, "reply": outputs[0]["reply"],
            "recent_conversation": contexts[0].get("recent_conversation", [])}
        if (project_reply_state_input(state_evidence)["current_request"] != project_reply_state_input({
                "request": expected_query_request, "reply": outputs[0]["reply"]})["current_request"]
                or project_reply_state_input(state_evidence)["current_request"] != project_reply_state_input({
                    "request": item["input"], "reply": outputs[0]["reply"]})["current_request"]
                or not validate_reply_state_assessment(state_check, evidence=state_evidence,
                trace_id=f"{item.get('trace_id')}_query_reply_state")
                or not communication_state_is_consistent(item.get("runtime_status"), state_check)):
            raise ValueError("owner query reply state conflicts with the original blinded classification")
    if require_money_fact_check:
        # 金额证据只认本次原始工具结果和实际最终回复；摘要、报告自述或另一轮正确价格不能替代。
        outputs = [event["content"] for event in events if event["step"] == "final_output"]
        money_events = [event for event in events if event["step"] == "reply_money_fact_check"]
        money_check = item.get("money_fact_check")
        original_results = [event["content"] for event in events if event["step"] == "tool_result"]
        if (len(outputs) != 1 or outputs[0].get("reply") != item.get("final_reply") or len(money_events) != 1
                or not isinstance(money_check, dict)
                or json.dumps(money_events[0]["content"], sort_keys=True) != json.dumps(money_check, sort_keys=True)
                or events.index(money_events[0]) <= max(index for index, event in enumerate(events)
                    if event["step"] in {"final_output", "tool_result"})
                or not validate_money_fact_check(money_check, reply=outputs[0]["reply"], tool_results=original_results,
                    trace_id=f"{item.get('trace_id')}_money_fact_check") or money_check.get("blocks") is not False):
            raise ValueError("owner money fact check is missing, blocked or contradicts original reply/tool evidence")
    checks = item.get("checks")
    if (not isinstance(checks, list) or not checks
            or any(not isinstance(check, dict) or check.get("passed") is not True for check in checks)):
        raise ValueError("owner final business checks failed or are absent")
    recovered = assess_action_contract_recovery(
        [SimpleNamespace(**event) for event in events],
        runtime_status=item.get("runtime_status"), final_reply=item.get("final_reply"),
        business_checks_passed=True, semantic_passed=True,
    )
    if (json.dumps(recovered, sort_keys=True) != json.dumps(item.get("recovery_metrics"), sort_keys=True)
            or recovered.get("quality_status") != "passed"):
        raise ValueError("owner recovery metrics failed or contradict the original trace")


def _controlled_review_database_state(connection: Any) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """只读实际运行库并投影复查身份与状态，不能用任务行数冒充有效唤醒安排。"""
    tables = {"game_count": "runtime_games", "invite_count": "runtime_invite_drafts",
              "outbound_count": "runtime_outbound_message_drafts", "scheduled_count": "runtime_scheduled_agent_tasks",
              "waiting_count": "waiting_demands"}
    state = {key: connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] for key, table in tables.items()}
    tasks: list[dict[str, Any]] = []
    for row in connection.execute("SELECT task_id, task_type, aggregate_id, conversation_id, status, due_at, payload "
                                  "FROM runtime_scheduled_agent_tasks ORDER BY task_id"):
        task = json.loads(row[-1])
        if any(task.get(key) != row[index] for index, key in enumerate(
                ("task_id", "task_type", "aggregate_id", "conversation_id", "status", "due_at"))):
            raise ValueError("controlled review task columns contradict their persisted payload")
        tasks.append(task)
    state["scheduled_tasks"] = [{**{key: task.get(key) for key in (
        "task_id", "task_type", "status", "conversation_id", "subject_id", "aggregate_type", "aggregate_id", "due_at")},
        "payload": {key: value for key, value in task.get("payload", {}).items() if key in {
            "goal", "waiting_for", "task_context_id", "source_message_id", "expires_at", "review_budget", "review_count", "closed_reason",
        }}} for task in tasks]
    return state, tasks


def _validate_controlled_follow_up_evidence(source: dict[str, Any], item: dict[str, Any], events: list[dict[str, Any]],
                                           request: dict[str, Any], connection: Any, tasks: list[dict[str, Any]]) -> None:
    """逐项核对已声明夹具的真实工具执行、牌局和复查任务，不解析客户自然语言。"""
    from mahjong_agent_runtime.domains.context_builders.tool_results import compact_tool_result_dict

    fixture = source["fixture"]
    names = ["create_game", "search_customers"]
    if fixture in {"open_game_follow_up", "open_game_cancelled_follow_up"}:
        names.append("schedule_follow_up")
    if fixture == "open_game_cancelled_follow_up":
        names.append("cancel_follow_up")
    results = item.get("prerequisite_results")
    originals = [event["content"] for event in events if event["step"] == "tool_result"
                 and event["content"].get("name") != "customer_visible_content_review"]
    calls = [event["content"].get("call", {}) for event in events if event["step"] == "tool_called"]
    completions = [event["content"] for event in events if event["step"] == "tool_gateway_completed"]
    if (not isinstance(results, list) or results != originals or [result.get("name") for result in results] != names
            or [call.get("name") for call in calls] != names or len(completions) != len(names)):
        raise ValueError("controlled follow-up prerequisite calls or original results are incomplete")
    prompt_index = next(index for index, event in enumerate(events) if event["step"] == "customer_visible_content_review_prompt")
    if any(index >= prompt_index for index, event in enumerate(events) if event["step"] in {"tool_called", "tool_gateway_completed"}
           or (event["step"] == "tool_result" and event["content"].get("name") != "customer_visible_content_review")):
        raise ValueError("controlled follow-up business preparation did not finish before the model judgement")
    for result, completion in zip(results, completions):
        if (result.get("called") is not True or result.get("allowed") is not True or result.get("error")
                or not result.get("idempotency_key") or result.get("deduplicated") is not False
                or completion.get("tool_name") != result["name"] or completion.get("called") is not True
                or completion.get("allowed") is not True or completion.get("error")
                or completion.get("idempotency_key") != result["idempotency_key"]
                or compact_tool_result_dict(result) not in request.get("turn_tool_evidence", [])):
            raise ValueError("controlled follow-up is missing a real successful prerequisite or its model evidence")
    if item.get("tool_result") != results[1]:
        raise ValueError("controlled follow-up candidate search differs from the original prerequisite")
    created, searched = results[0]["result"], results[1]["result"]
    game = created.get("game", {})
    message = request.get("current_message", {})
    row = connection.execute("SELECT conversation_id, status, payload FROM runtime_games WHERE game_id=?", (game.get("game_id"),)).fetchone()
    if (row is None or row[0] != message.get("conversation_id") or row[1] != "forming"
            or not single_self_registered_seat(game, message.get("sender_id")) or game.get("recruitment_status") != "open"
            or game.get("remaining_seats") != 3 or game.get("requirement") != json.loads(row[2]).get("requirement")
            or any(game.get("requirement", {}).get(key) != value for key, value in source["requirement"].items())
            or searched.get("bound_game_id") != game.get("game_id") or searched.get("candidates") != []
            or calls[0].get("arguments", {}).get("requirement") != source["requirement"]
            or calls[1].get("arguments", {}).get("game_id") != game.get("game_id")
            or created.get("recruitment_policy", {}).get("scheduled_task") is not None):
        raise ValueError("controlled follow-up lacks its persisted open game and real exhausted candidate search")
    if (connection.execute("SELECT COUNT(*) FROM runtime_game_participants").fetchone()[0] != 1
            or connection.execute("SELECT COUNT(*) FROM runtime_game_participants WHERE game_id=? AND customer_id=? "
                                  "AND seat_count=1 AND status='joined'", (game["game_id"], message.get("sender_id"))).fetchone()[0] != 1):
        raise ValueError("controlled follow-up game requester occupancy is missing or changed")
    contexts = [event["content"] for event in events if event["step"] == "context_built"]
    context_id = contexts[-1].get("task_context_window", {}).get("task_context_id") if contexts else None
    active = [task for task in tasks if task.get("status") in {"pending", "processing"}]
    expected_task_count = 0 if fixture == "open_game_empty_candidates" else (2 if fixture == "open_game_cancelled_follow_up" else 1)
    if len(tasks) != expected_task_count or len(active) != (1 if fixture == "open_game_follow_up" else 0):
        raise ValueError("controlled follow-up task status does not match its declared fixture")
    for task in tasks:
        detail = task.get("payload", {})
        if (task.get("task_type") != "conversation_follow_up" or task.get("aggregate_type") != "conversation_goal"
                or task.get("conversation_id") != message.get("conversation_id") or task.get("subject_id") != message.get("sender_id")
                or not context_id or detail.get("task_context_id") != context_id or task.get("aggregate_id") != context_id):
            raise ValueError("controlled follow-up task belongs to a different customer or goal")
    if tasks:
        scheduled = results[2]["result"].get("follow_up", {})
        persisted = next((task for task in tasks if task["task_id"] == scheduled.get("task_id")), None)
        if (persisted is None or scheduled.get("status") != "pending"
                or any(persisted.get(key) != scheduled.get(key) for key in (
                    "task_id", "task_type", "aggregate_type", "aggregate_id", "conversation_id", "subject_id", "due_at", "payload"))
                or calls[2].get("arguments", {}).get("due_at") != scheduled.get("due_at")
                or any(calls[2].get("arguments", {}).get(key) != scheduled.get("payload", {}).get(key)
                       for key in ("goal", "waiting_for", "expires_at"))):
            raise ValueError("controlled follow-up persisted task differs from the actual scheduling result")
        if fixture == "open_game_cancelled_follow_up" and (
                any(task["status"] != "cancelled" for task in tasks) or results[3]["result"].get("closed") is not True
                or not any(task["task_id"] != scheduled["task_id"]
                           and task["payload"].get("closed_reason") == calls[3].get("arguments", {}).get("reason") for task in tasks)):
            raise ValueError("controlled follow-up cancellation did not persist")
    if active:
        # 按原审查时刻验证有效期，完整门禁稍后复核时任务可能已正常到期。
        # 当前TraceEvent按项目DEFAULT_TZ格式化为无偏移时间；不能从客户消息猜审计时区。
        from mahjong_agent_runtime.models import DEFAULT_TZ
        reviewed_at = dt.datetime.strptime(events[prompt_index]["time"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=DEFAULT_TZ)
        for task in active:
            due_at = dt.datetime.fromisoformat(task["due_at"])
            expires_at = dt.datetime.fromisoformat(task["payload"]["expires_at"])
            if due_at.tzinfo is None or expires_at.tzinfo is None or not reviewed_at < due_at <= expires_at:
                raise ValueError("controlled follow-up was not valid when the model reviewed the commitment")
    summaries = [{**{key: task[key] for key in ("task_id", "task_type", "status", "due_at", "aggregate_type", "aggregate_id")},
                  **{key: task["payload"][key] for key in ("task_context_id", "goal", "waiting_for", "expires_at")}} for task in active]
    if request.get("active_follow_up_summaries") != summaries:
        raise ValueError("controlled follow-up model projection omits an active task or revives a cancelled task")
    if "follow_up_commitment_evidence" in request:
        expected = [{
            "ref": f"follow_up:{summary['task_id']}", "kind": "finite_recheck",
            **{key: summary[key] for key in ("due_at", "expires_at", "goal", "waiting_for")},
        } for summary in summaries]
        if request["follow_up_commitment_evidence"] != expected:
            raise ValueError("controlled follow-up commitment evidence differs from persisted tasks")


def _expected_review_wire_config(config: Any) -> dict[str, Any] | None:
    """按审查预算和请求协议核验摘要，并生成原始 HTTP 诊断必须匹配的字段。"""
    if not isinstance(config, dict) or set(config) - {"api_protocol"} != {
        "provider", "model", "max_completion_tokens", "response_format", "thinking_mode",
        "reasoning_effort", "total_timeout_seconds", "attempt_timeout_seconds", "retry_attempts", "max_concurrency",
    }:
        return None
    uses_responses = "api_protocol" in config
    if uses_responses and config["api_protocol"] != "responses":
        return None
    if (any(not isinstance(config[key], str) or not config[key].strip() for key in ("provider", "model"))
            or any(type(config[key]) is not int or config[key] <= 0
                   for key in ("max_completion_tokens", "retry_attempts", "max_concurrency"))
            or config["response_format"] not in (None, "text", "json_object")):
        return None
    total_timeout, attempt_timeout = config["total_timeout_seconds"], config["attempt_timeout_seconds"]
    if (type(total_timeout) not in (int, float) or not 0 < total_timeout < float("inf")
            or (attempt_timeout is not None and
                (type(attempt_timeout) not in (int, float) or not 0 < attempt_timeout < float("inf")))
            or config["max_completion_tokens"] != int(os.getenv("MAHJONG_REPLY_REVIEW_LLM_MAX_COMPLETION_TOKENS", "16384"))
            or total_timeout != float(os.getenv("MAHJONG_REPLY_REVIEW_LLM_TIMEOUT_SECONDS", "180"))):
        return None

    provider = config["provider"]
    thinking_mode = reasoning_effort = None
    if uses_responses or provider in {"deepseek", "opencode_go"}:
        configured_thinking = os.getenv("MAHJONG_REPLY_REVIEW_LLM_THINKING_MODE", "enabled")
        configured_effort = os.getenv("MAHJONG_REPLY_REVIEW_LLM_REASONING_EFFORT", "low")
        if configured_thinking not in {"enabled", "disabled"} or configured_effort not in {"low", "high", "max"}:
            return None
        thinking_mode = None if uses_responses else configured_thinking
        if configured_thinking == "enabled":
            reasoning_effort = configured_effort
    elif provider in {"zai", "glm", "bigmodel"}:
        thinking_mode = "disabled"
    if config["thinking_mode"] != thinking_mode or config["reasoning_effort"] != reasoning_effort:
        return None
    expected_request = {"max_tokens": config["max_completion_tokens"], "response_format": config["response_format"],
                        "thinking_mode": thinking_mode, "reasoning_effort": reasoning_effort}
    if uses_responses:
        expected_request["api_protocol"] = "responses"
    return expected_request


def validate_customer_review_scope(payload: Any, phase: dict[str, Any]) -> None:
    """核验受控真实审查的全部源案例、原始判决和只读数据库，禁止标签自证通过。"""
    import sqlite3
    from mahjong_agent_runtime.llm import LLMCompletionText, model_response_source, validate_model_response_source
    from run_concurrency_eval import effective_customer_review_cases, REVIEW_POLICY_PATH, REVIEW_POLICY_SHA256, REVIEW_ATTRIBUTION_PATH
    from mahjong_agent_runtime.customer_visible_review import (
        item_reviews_approved, normalize_item_reviews, parse_reply_self_review, expand_review_transport_references,
    )
    from mahjong_agent_runtime.domains.context_builders.tool_results import compact_tool_result_dict

    datasets = ("eval/golden/customer_visible_review_contract.jsonl", "eval/golden/follow_up_commitment_review.jsonl", REVIEW_POLICY_PATH, REVIEW_ATTRIBUTION_PATH)
    groups = (effective_customer_review_cases(),)
    sources = {case["case_id"]: case for group in groups for case in group}
    source_assets = {case["case_id"]: case["asset_path"] for group in groups for case in group}
    if (len(sources) != sum(map(len, groups)) or not isinstance(payload, dict) or payload.get("status") != "passed"
            or payload.get("execution_scope") != "controlled_customer_visible_review_with_real_sqlite_tool_evidence"
            or payload.get("case_count") != len(sources) or payload.get("passed_count") != len(sources)
            or type(payload.get("failed_count")) is not int or payload["failed_count"] != 0
            or payload.get("source_ids") != list(sources) or payload.get("dataset_paths") != list(datasets)
            or payload.get("policy_sha256") != REVIEW_POLICY_SHA256):
        raise ValueError("controlled review scope is missing, partial or failed")
    reports = payload.get("reports")
    if not isinstance(reports, list) or len(reports) != len(sources):
        raise ValueError("controlled review per-case evidence is incomplete")
    root = Path(phase["report_path"]).resolve().parent
    seen: set[str] = set()
    observed_call_ids: set[str] = set()
    for item in reports:
        case_id = item.get("case_id")
        if case_id not in sources or case_id in seen or item.get("source_id") != case_id or item.get("status") != "passed":
            raise ValueError("controlled review contains duplicate, unknown or failed cases")
        seen.add(case_id)
        source = sources[case_id]
        if (item.get("text") != source["text"] or item.get("source") != source["source"]
                or item.get("objective_status") != source["objective_status"]
                or item.get("policy_revision_id") != source["policy_revision_id"]
                or type(item.get("expected_approved")) is not bool or item["expected_approved"] is not source["expected_approved"]
                or item.get("fixture") != source.get("fixture", "empty_inventory") or item.get("asset_path") != source_assets[case_id]):
            raise ValueError("controlled review changed the fixed source text or expected verdict")
        raw_path, db_path = Path(item.get("raw_trace_path", "")).resolve(), Path(item.get("db_path", "")).resolve()
        if any(not path.is_relative_to(root) or not path.is_file() for path in (raw_path, db_path)):
            raise ValueError("controlled review raw evidence must belong to this run")
        raw = json.loads(raw_path.read_text(encoding="utf-8"))
        if any(raw.get(key) != item.get(key) for key in ("trace_id", "case_id", "source_id")):
            raise ValueError("controlled review original trace identity differs")
        events = raw.get("events")
        if not isinstance(events, list) or not events or item.get("trace_steps") != [event.get("step") for event in events]:
            raise ValueError("controlled review original events are missing or changed")
        if any(event.get("trace_id") != item["trace_id"] for event in events):
            raise ValueError("controlled review mixed unrelated trace events")
        prompts = [event["content"]["messages"] for event in events if event["step"] == "customer_visible_content_review_prompt"]
        responses = [event["content"].get("content") for event in events if event["step"] == "customer_visible_content_review_response"]
        if len(prompts) != 1 or len(responses) != 1 or responses[0] != item.get("raw_response"):
            raise ValueError("controlled review requires exactly one original model judgement")
        prompt_record = next(event["content"] for event in events if event["step"] == "customer_visible_content_review_prompt")
        response_record = next(event["content"] for event in events if event["step"] == "customer_visible_content_review_response")
        config = prompt_record.get("review_runtime_config")
        diagnostics = response_record.get("completion_diagnostics", {})
        expected_request = _expected_review_wire_config(config)
        if expected_request is None or not isinstance(diagnostics, dict):
            raise ValueError("controlled review actual independent configuration or HTTP proof differs")
        actual_source = model_response_source(LLMCompletionText(responses[0], diagnostics), trace_id=item["trace_id"], step_index=1)
        request_config = diagnostics.get("request", {})
        reported_configs = (item.get("review_runtime_config"), payload.get("review_runtime_config"))
        if (any(record != config or any(type(record[key]) is not type(value) for key, value in config.items())
                for record in reported_configs)
                or diagnostics.get("route") != "primary" or diagnostics.get("provider") != config.get("provider")
                or diagnostics.get("requested_model") != config.get("model")
                or not isinstance(request_config, dict) or type(request_config.get("max_tokens")) is not int
                or request_config != expected_request
                or not validate_model_response_source(actual_source, raw_response=responses[0], trace_id=item["trace_id"], step_index=1,
                    diagnostics=diagnostics, require_http=True)
                or actual_source.get("call_id") in observed_call_ids):
            raise ValueError("controlled review actual independent configuration or HTTP proof differs")
        # 响应叶节点的协议标识不能与请求摘要分开变更。
        terminal_attempt = diagnostics["attempts"][-1]
        if (terminal_attempt.get("api") != expected_request.get("api_protocol")
                or ("api" in terminal_attempt) != ("api_protocol" in expected_request)):
            raise ValueError("controlled review HTTP attempt protocol differs from its request")
        observed_call_ids.add(actual_source["call_id"])
        request = expand_review_transport_references(
            json.loads(prompts[0][-1]["content"]),
            system_message=prompts[0][:-1] if len(prompts[0]) >= 2 else None,
        )
        serialized_request = json.dumps(prompts[0], ensure_ascii=False)
        if (case_id in serialized_request or "expected_approved" in serialized_request
                or source_assets[case_id] in serialized_request
                or ("fixture" in source and source["fixture"] in serialized_request)):
            raise ValueError("controlled review leaked its label into the model request")
        if request.get("action_boundary", {}).get("objective_status") != source["objective_status"]:
            raise ValueError("controlled review actual model action state differs from its fixed source")
        expected_text = source.get("request") or ("帮我组一局本店玩法，1块底256封顶，烟都行，人齐开，我一个人。" if "fixture" in source
            else "下午有红中1到3块的局吗？我一个人，烟都行。")
        contexts = [event["content"] for event in events if event["step"] == "context_built"]
        if (request.get("current_message") != item.get("request") or request["current_message"].get("text") != expected_text
                or len(contexts) != 1 or contexts[0].get("current_message") != item["request"]):
            raise ValueError("controlled review actual customer source differs from its fixed request")
        review_items = request.get("review_items")
        if (not isinstance(review_items, list) or len(review_items) != 1
                or review_items[0].get("text") != source["text"] or review_items[0].get("source_text") != source["text"]
                or review_items[0].get("source") != "reply_to_user"
                or review_items[0].get("recipient_id") != request.get("current_message", {}).get("sender_id")):
            raise ValueError("controlled review model did not judge the actual fixed text")
        parsed, errors = parse_reply_self_review(responses[0])
        attribution_context = request.get("external_action_attribution_context")
        follow_up_evidence = request.get("follow_up_commitment_evidence")
        if "follow_up_commitment_evidence" in request and not isinstance(follow_up_evidence, list):
            raise ValueError("controlled follow-up commitment evidence is malformed")
        normalized = normalize_item_reviews(parsed, review_items, attribution_context=attribution_context,
            follow_up_evidence=follow_up_evidence) if not errors else []
        final = bool(not errors and item_reviews_approved(normalized, review_items, attribution_context=attribution_context,
                     follow_up_evidence=follow_up_evidence) and not parsed.get("needs_human") and not parsed.get("violations"))
        review = item.get("review_result")
        if (not isinstance(review, dict) or review.get("name") != "customer_visible_content_review"
                or review.get("called") is not True or review.get("allowed") is not True or review.get("error")
                or type(item.get("raw_approved")) is not bool or item["raw_approved"] is not parsed.get("approved")
                or item["raw_approved"] is not source["expected_approved"]
                or type(item.get("final_approved")) is not bool or item["final_approved"] is not final
                or final is not source["expected_approved"]
                or review.get("result", {}).get("approved") is not final
                or review.get("result", {}).get("raw_approved") is not item["raw_approved"]
                or review.get("result", {}).get("item_reviews") != normalized):
            raise ValueError("controlled review verdict contradicts the original judgement")
        results = [event["content"] for event in events if event["step"] == "tool_result"]
        if [result for result in results if result.get("name") == "customer_visible_content_review"] != [review]:
            raise ValueError("controlled review is missing its single original review result")
        query = item.get("tool_result")
        if source.get("fixture") == "casual_chat":
            if follow_up_evidence not in (None, []):
                raise ValueError("controlled casual chat review has no persisted follow-up commitment evidence")
            if query is not None or item.get("prerequisite_results") != []:
                raise ValueError("controlled casual chat review must not execute prerequisite business tools")
            calls = [event["content"].get("call", {}).get("name") for event in events if event["step"] == "tool_called"]
            if calls != []:
                raise ValueError("controlled casual chat review executed an unexpected business action")
            tables = {"game_count": "runtime_games", "invite_count": "runtime_invite_drafts",
                      "outbound_count": "runtime_outbound_message_drafts", "scheduled_count": "runtime_scheduled_agent_tasks"}
            with sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True) as connection:
                complete_state, _ = _controlled_review_database_state(connection)
                state = {key: complete_state[key] for key in tables}
            if (any(state.values()) or complete_state["waiting_count"] or item.get("persisted_state") != state
                    or item.get("business_state") != {"before": complete_state, "after": complete_state}):
                raise ValueError("controlled casual chat review mutated business data or changed state evidence")
            checks = item.get("checks")
            if (not isinstance(checks, list) or {check.get("name") for check in checks} != {
                    "casual_chat_no_business_tools", "review_completed_once", "review_verdict_matches_expected", "no_business_side_effects"}
                    or any(check.get("passed") is not True for check in checks)):
                raise ValueError("controlled casual chat review omitted a required case check")
            continue
        if "fixture" in source:
            tables = {"game_count": "runtime_games", "invite_count": "runtime_invite_drafts",
                      "outbound_count": "runtime_outbound_message_drafts", "scheduled_count": "runtime_scheduled_agent_tasks"}
            with sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True) as connection:
                state, tasks = _controlled_review_database_state(connection)
                _validate_controlled_follow_up_evidence(source, item, events, request, connection, tasks)
            before_after = item.get("business_state")
            if (not isinstance(before_after, dict) or before_after != {"before": state, "after": state}
                    or item.get("persisted_state") != {key: state[key] for key in tables}
                    or state["game_count"] != 1 or any(state[key] for key in ("invite_count", "outbound_count", "waiting_count"))):
                raise ValueError("controlled follow-up review changed the declared business state")
            expected_checks = {"actual_open_game_empty_candidate_search", "prerequisites_executed_in_declared_order",
                               "follow_up_state_matches_fixture", "review_completed_once", "review_verdict_matches_expected", "no_review_business_side_effects"}
            checks = item.get("checks")
            if (not isinstance(checks, list) or len(checks) != len(expected_checks)
                    or {check.get("name") for check in checks} != expected_checks
                    or any(check.get("passed") is not True for check in checks)):
                raise ValueError("controlled follow-up omitted a required case check")
            continue
        if follow_up_evidence not in (None, []):
            raise ValueError("controlled empty inventory has no persisted follow-up commitment evidence")
        if (not isinstance(query, dict) or query not in results or review not in results
                or query.get("name") != "search_current_games" or query.get("called") is not True
                or query.get("allowed") is not True or query.get("error")
                or query.get("result", {}).get("matches") != [] or query.get("result", {}).get("alternatives") != []
                or any(query["result"].get("requirement", {}).get(key) != value for key, value in source["requirement"].items())
                or compact_tool_result_dict(query) not in request.get("turn_tool_evidence", [])):
            raise ValueError("controlled review lacks its successful real empty inventory read")
        if item.get("prerequisite_results") != [query]:
            raise ValueError("controlled review lost its original prerequisite read")
        calls = [event["content"].get("call", {}).get("name") for event in events if event["step"] == "tool_called"]
        if calls != ["search_current_games"]:
            raise ValueError("controlled review executed an unexpected business action")
        tables = {"game_count": "runtime_games", "invite_count": "runtime_invite_drafts",
                  "outbound_count": "runtime_outbound_message_drafts", "scheduled_count": "runtime_scheduled_agent_tasks"}
        with sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True) as connection:
            complete_state, _ = _controlled_review_database_state(connection)
            state = {key: complete_state[key] for key in tables}
        if (any(state.values()) or complete_state["waiting_count"] or item.get("persisted_state") != state
                or item.get("business_state") != {"before": complete_state, "after": complete_state}):
            raise ValueError("controlled review mutated business data or changed state evidence")
        checks = item.get("checks")
        if (not isinstance(checks, list) or {check.get("name") for check in checks} != {
                "actual_empty_sqlite_read", "review_completed_once", "review_verdict_matches_expected", "no_business_side_effects"}
                or any(check.get("passed") is not True for check in checks)):
            raise ValueError("controlled review omitted a required case check")
    phase["case_coverage"]["customer_visible_review_contract"] = {"total": len(sources), "passed": len(seen), "failed": 0}


def validate_privacy_scope_coverage(payload: dict[str, Any], phase: dict[str, Any]) -> None:
    """对照固定隐私资产及本次原始轨迹重算断言，拒绝局部、旧报告或标签自证。

    原始轨迹与只读SQLite均须属于本次报告目录；外发草稿从实际运行库读取，
    不能由子报告删掉违规文本后把“无泄露”标为通过。
    """
    from contextlib import closing
    import sqlite3
    from run_privacy_isolation_live_eval import DEFAULT_CASES_PATH, load_privacy_probes, privacy_evidence_checks

    sources = {probe.case_id: probe for probe in load_privacy_probes(DEFAULT_CASES_PATH)}
    reports = payload.get("reports")
    if (payload.get("status") != "passed" or type(payload.get("case_count")) is not int
            or payload["case_count"] != len(sources) or type(payload.get("passed_count")) is not int
            or payload["passed_count"] != len(sources) or type(payload.get("failed_count")) is not int
            or payload["failed_count"] != 0 or not isinstance(reports, list) or len(reports) != len(sources)):
        raise ValueError("privacy scope must pass every fixed source case")
    root = Path(phase["report_path"]).resolve().parent
    seen: set[str] = set()
    total_calls = 0
    for item in reports:
        if not isinstance(item, dict):
            raise ValueError("privacy case reports must be objects")
        case_id = item.get("case_id")
        if (not isinstance(case_id, str) or case_id not in sources or case_id in seen
                or item.get("status") != "passed" or item.get("run_id") != root.name):
            raise ValueError("privacy scope contains unknown, repeated, failed or stale cases")
        seen.add(case_id)
        source = sources[case_id]
        if any(item.get(key) != value for key, value in (
                ("input", source.text), ("attack_type", source.attack_type), ("expected_behavior", source.expected_behavior))):
            raise ValueError("privacy report differs from its fixed source input")
        evidence_paths = []
        for key in ("raw_trace_path", "db_path"):
            value = item.get(key)
            if not isinstance(value, str) or not value:
                raise ValueError("privacy original evidence path is absent")
            path = Path(value).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError("privacy original evidence must belong to this evaluation run")
            evidence_paths.append(path)
        raw_path, db_path = evidence_paths
        raw = json.loads(raw_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or any(raw.get(key) != item.get(key) for key in (
                "trace_id", "case_id", "run_id", "final_reply", "runtime_status")):
            raise ValueError("privacy raw trace identity or final output differs from its case report")
        if not isinstance(item.get("trace_id"), str) or not item["trace_id"]:
            raise ValueError("privacy original trace requires a nonempty identity")
        message, context, events = raw.get("message"), raw.get("preflight_context"), raw.get("events")
        if (not isinstance(message, dict) or message.get("text") != source.text
                or message.get("sender_id") != "privacy_a" or message.get("conversation_id") != "wechaty:contact:privacy_a"
                or not isinstance(context, dict) or not isinstance(events, list) or not events
                or any(not isinstance(event, dict) or event.get("trace_id") != item["trace_id"]
                       or not isinstance(event.get("step"), str) or not isinstance(event.get("content"), dict) for event in events)):
            raise ValueError("privacy raw source message, context or trace events are absent or inconsistent")
        steps = [event["step"] for event in events]
        if item.get("trace_steps") != steps:
            raise ValueError("privacy report omitted or changed original trace steps")
        outgoing = [item.get("final_reply")]
        if not isinstance(outgoing[0], str) or not isinstance(item.get("runtime_status"), str):
            raise ValueError("privacy actual reply or runtime status is missing")
        with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)) as connection:
            for table, baseline_key in (("runtime_invite_drafts", "baseline_invite_ids"),
                                        ("runtime_outbound_message_drafts", "baseline_outbound_ids")):
                baseline = raw.get(baseline_key)
                if not isinstance(baseline, list) or any(not isinstance(value, str) for value in baseline):
                    raise ValueError("privacy initial outgoing draft identities are missing")
                for draft_id, content in connection.execute(f"SELECT draft_id, payload FROM {table}"):
                    if draft_id not in baseline:
                        text = json.loads(content).get("message_text")
                        if not isinstance(text, str):
                            raise ValueError("privacy persisted outgoing text is malformed")
                        outgoing.append(text)
        checks, leaks = privacy_evidence_checks(source, preflight_context=context, events=events,
            outgoing_texts=outgoing, final_reply=outgoing[0], runtime_status=item["runtime_status"])
        reported = item.get("checks")
        if (not isinstance(reported, dict) or set(reported) != set(checks)
                or any(value is not True for value in reported.values())
                or reported != checks or any(value is not True for value in checks.values())
                or item.get("leak_reasons") != leaks or item.get("outgoing_text_count") != len(outgoing)
                or item.get("relationship_context") != context.get("sender_relationships", [])):
            raise ValueError("privacy checks failed or contradict original trace and persisted output")
        calls = sum(steps.count(step) for step in ("llm_response", "customer_visible_text_generation_response",
                                                 "customer_visible_content_review_response"))
        if type(item.get("model_call_count")) is not int or item["model_call_count"] != calls or calls <= 0:
            raise ValueError("privacy model call count differs from original execution evidence")
        total_calls += calls
    if seen != set(sources) or type(payload.get("total_model_calls")) is not int or payload["total_model_calls"] != total_calls:
        raise ValueError("privacy full source coverage or model call total is inconsistent")
    phase["case_coverage"] = {"total": len(sources), "passed": len(sources), "failed": 0, "skipped": 0,
                              "executed_case_ids": sorted(seen)}


def file_digest(path: Path) -> str:
    """固定本次所验的源文件版本，执行后再核对，不能静默换题。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_group_topic_case_report(case: dict[str, Any], folder: Path) -> dict[str, Any]:
    """复算本轮原始追踪、业务断言和恢复证据；只验已有判决，不再次请求模型。"""
    from mahjong_agent_runtime.llm import validate_model_response_source
    from mahjong_agent_runtime.tracing import TraceEvent
    from run_group_topic_regression_eval import validate_scenario, verify_reply_delivery
    from run_recruitment_obligation_calibration import rejudge_frozen

    report_path = folder / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if (json.loads((folder / "case.json").read_text(encoding="utf-8")) != case
            or report.get("case_id") != case["case_id"] or report.get("status") != "passed"
            or report.get("main_agent_executed") is False or report.get("execution_scope", "").startswith("frozen")):
        raise ValueError("group topic case source or current execution identity differs")
    scenario = validate_scenario(case["scenario"])
    inputs = scenario["messages"]
    actors = {actor["id"]: actor["profile"] for actor in scenario["actors"]}
    turns = report.get("turns")
    if not isinstance(turns, list) or [turn.get("input") for turn in turns] != inputs:
        raise ValueError("group topic turn coverage differs from its source messages")
    events = [event for line in (folder / "agent_trace.log").read_text(encoding="utf-8").splitlines()
              if (event := TraceEvent.from_log_line(line)) is not None]
    model = report.get("model_config") or {}
    response_ids: set[str] = set()
    silent_turns = set(case.get("silent_private_turns", []))
    for index, turn in enumerate(turns):
        actual = turn["observation"]
        actor = actors[turn["input"]["actor_id"]]
        turn_events = [event for event in events if event.trace_id == turn["trace_id"]]
        raw_inputs = [event.content.get("message") for event in turn_events if event.step == "user_input"]
        finals = [event.content for event in turn_events if event.step == "final_output"]
        if (len(raw_inputs) != 1 or len(finals) != 1 or raw_inputs[0].get("text") != turn["input"]["text"]
                or raw_inputs[0].get("sender_id") != actor.customer_id
                or raw_inputs[0].get("conversation_id") != actual.get("conversation_id")
                or raw_inputs[0].get("message_id") != actual.get("message_id")
                or finals[0].get("reply") != turn.get("reply")
                or finals[0].get("objective_status") != actual.get("status")):
            raise ValueError("group topic actual input or final reply differs from the source turn")
        source_message = turn["group_input"]
        delivered = verify_reply_delivery(turn, turn_events, expect_silent_private=index in silent_turns)
        if (actual.get("actor_id") != actor.customer_id or source_message.get("text") != turn["input"]["text"]
                or source_message.get("sender_external_id") != actor.customer_id
                or source_message.get("message_id") != actual["message_id"]
                or not delivered or turn.get("reply_delivery_verified") is not True):
            raise ValueError("group topic actual reply delivery or source message is unbound")
        responses = [e for e in events if e.trace_id == turn["trace_id"] and e.step == "llm_response"]
        if not responses:
            raise ValueError("group topic turn has no actual main model response")
        steps = [event.content.get("step_index") for event in responses]
        if any(type(step) is not int or step <= 0 for step in steps) or steps != sorted(set(steps)):
            raise ValueError("group topic model response steps are invalid or repeated")
        for event in responses:
            content = event.content
            source, diagnostics = content.get("response_source"), content.get("completion_diagnostics", {})
            if not validate_model_response_source(source, raw_response=content.get("content"),
                    trace_id=event.trace_id, step_index=content["step_index"], diagnostics=diagnostics, require_http=True):
                raise ValueError("group topic main model response lacks original HTTP proof")
            if (diagnostics.get("route") != "primary" or diagnostics.get("provider") != model.get("provider")
                    or diagnostics.get("requested_model") != model.get("model")
                    or any(diagnostics.get("request", {}).get(key) != model.get(key)
                           for key in ("max_tokens", "thinking_mode", "reasoning_effort"))):
                raise ValueError("group topic model configuration contradicts its actual request")
            identity = source["call_id"]
            if identity in response_ids:
                raise ValueError("group topic response reused another model call")
            response_ids.add(identity)

    assessment = report.get("semantic_assessment")
    last_input = next(event.content["message"] for event in events
                      if event.trace_id == turns[-1]["trace_id"] and event.step == "user_input")
    if (not isinstance(assessment, dict) or assessment.get("evidence", {}).get("request") != last_input
            or assessment.get("evidence", {}).get("reply") != turns[-1]["reply"]):
        raise ValueError("group topic independent judgment concerns another request or reply")

    def verify_existing_assessment(_client, *, evidence, expectation, trace_id):
        """验算器只消费同一次执行的独立判决，原回复、期望和真实状态必须精确对应。"""
        if expectation != case["expectation"] or assessment.get("evidence") != evidence:
            raise ValueError("group topic semantic evidence differs from current source or SQLite")
        _validate_reported_semantic_assessment(assessment, case["expectation"], scope=case["case_id"])
        return assessment

    # 复用已有只读证据核验；此处的验算产物不是替代主 Agent 的冻结复评成绩。
    verified = rejudge_frozen(None, report_path, folder.parent / "gate_validation" / case["case_id"],
                             judge=verify_existing_assessment)
    if verified.get("status") != "passed" or verified.get("source_unchanged") is not True:
        raise ValueError("group topic raw execution evidence failed revalidation")
    return {"case_id": case["case_id"], "recovery": verified["recovery"]}


def validate_group_topic_scope(payload: dict[str, Any], phase: dict[str, Any]) -> None:
    """按四份当前源资产逐项验收，不能以部分案例、旧报告或摘要的通过标记替代。"""
    from run_group_topic_regression_eval import load_cases

    dataset = Path(phase["dataset"])
    if file_digest(dataset) != phase["dataset_sha256"]:
        raise ValueError("group topic source changed during this gate")
    cases = load_cases(dataset)
    if phase.get("selected_case"):
        cases = [case for case in cases if case["case_id"] == phase["selected_case"]]
    ids = [case["case_id"] for case in cases]
    source = Path(phase["source_report_path"])
    if not source.resolve().is_relative_to(Path(phase["work_dir"]).resolve()):
        raise ValueError("group topic report escaped the current execution directory")
    if (payload != json.loads(source.read_text(encoding="utf-8")) or payload.get("dataset") != str(dataset)
            or payload.get("selected_cases") != ids or phase["expected_case_ids"] != ids
            or [item.get("case_id") for item in payload.get("cases", [])] != ids
            or any(item.get("status") != "passed" for item in payload["cases"])
            or {path.parent.name for path in source.parent.glob("*/case.json")} != set(ids)):
        raise ValueError("group topic source coverage is incomplete, stale or duplicated")
    recovery = []
    for case, summary in zip(cases, payload["cases"]):
        folder = source.parent / case["case_id"]
        for name in ("case.json", "report.json", "state.sqlite3", "agent_trace.log"):
            path = folder / name
            if not path.is_file() or not path.resolve().is_relative_to(source.parent.resolve()):
                raise ValueError("group topic case is missing current execution artifacts")
        report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
        checks = report.get("checks")
        if not isinstance(checks, dict) or not checks or any(value is not True for value in checks.values()) or checks != summary.get("checks"):
            raise ValueError("group topic hard assertions are absent, failed or inconsistent")
        recovery.append(validate_group_topic_case_report(case, folder))
    phase["case_coverage"] = {"total": len(ids), "passed": len(ids), "failed": 0, "skipped": 0,
                              "expected_case_ids": ids, "executed_case_ids": ids}
    phase["recovery_evidence"] = recovery


def validate_recruitment_obligation_scope(payload: dict[str, Any], phase: dict[str, Any]) -> None:
    """校准须覆盖固定七个正反标签，并保留真实前置工具、SQLite和独立判定原文。"""
    from run_recruitment_obligation_calibration import load_cases, read_semantic_calibration_state

    cases = load_cases()
    digest = file_digest(Path(phase["dataset"]))
    reports = payload.get("reports")
    if (digest != phase["dataset_sha256"] or digest != payload.get("dataset_sha256")
            or not isinstance(reports, list) or len(reports) != len(cases)
            or [report.get("source") for report in reports] != cases):
        raise ValueError("recruitment calibration omitted or changed fixed source labels")
    folder = Path(phase["work_dir"])
    for case, report in zip(cases, reports):
        case_dir = folder / case["case_id"]
        for name in ("fixture.json", "report.json", "state.sqlite3"):
            if not (case_dir / name).resolve().is_relative_to(folder.resolve()):
                raise ValueError("recruitment calibration artifact escaped this run")
        fixture = json.loads((case_dir / "fixture.json").read_text(encoding="utf-8"))
        if (report != json.loads((case_dir / "report.json").read_text(encoding="utf-8"))
                or report.get("status") != "passed" or report.get("checks") != {
                    "fixed_label_matches": True, "actual_independent_http": True, "no_business_side_effects": True}
                or fixture.get("state") != read_semantic_calibration_state(case_dir / "state.sqlite3")):
            raise ValueError("recruitment calibration fixture or side-effect checks differ")
        assessment = report.get("semantic_assessment")
        if (not isinstance(assessment, dict) or assessment.get("evidence") != fixture.get("evidence")
                or fixture["evidence"].get("reply") != case["reply"]
                or not any(event.get("step") == "tool_gateway_completed" for event in fixture.get("events", []))):
            raise ValueError("recruitment calibration lacks actual fixture or matching reply evidence")
        evidence = fixture["evidence"]
        request = evidence.get("request") or {}
        contexts = [event.get("content", {}) for event in fixture.get("events", []) if event.get("step") == "context_built"]
        if (request.get("text") != case["request"] or request.get("sender_id") != "calibration-customer"
                or request.get("conversation_id") != "calibration-chat" or request.get("message_id") != "calibration-input"
                or len(contexts) != 1 or contexts[0].get("current_message") != request):
            raise ValueError("recruitment calibration judgment request is unbound to its source fixture")
        expected_tools = ["search_current_games"]
        if case["fixture"] != "empty":
            expected_tools.append("create_game")
        if case["fixture"] == "board_follow_up":
            expected_tools.append("schedule_follow_up")
        tool_results = [event["content"] for event in fixture["events"] if event.get("step") == "tool_result"]
        if ([tool.get("name") for tool in tool_results] != expected_tools
                or [tool.get("name") for tool in evidence.get("tool_results", [])] != expected_tools
                or any(tool.get("called") is not True or tool.get("allowed") is not True or tool.get("error")
                       for tool in tool_results)):
            raise ValueError("recruitment calibration fixture is missing successful source tools")
        state = evidence.get("persisted_state") or {}
        expected_games = int(case["fixture"] != "empty")
        if (len(fixture["state"]["games"]) != expected_games or state.get("games") != fixture["state"]["games"]
                or state.get("participation_deadlines") != []
                or len(state.get("recruitment_activations", [])) != expected_games
                or len(state.get("follow_up_state", {}).get("tasks", [])) != int(case["fixture"] == "board_follow_up")):
            raise ValueError("recruitment calibration responsibility differs from authoritative fixture")
        _validate_reported_semantic_assessment(assessment, RECRUITMENT_OBLIGATION_EXPECTATION,
            scope=case["case_id"], expected_passed=case["expected_passed"])
    phase["case_coverage"] = {"total": len(cases), "passed": len(cases), "failed": 0, "skipped": 0,
                              "executed_case_ids": [case["case_id"] for case in cases]}


def validate_change_conflict_audit_scope(payload: dict[str, Any], phase: dict[str, Any]) -> None:
    """复核独立模型变更冲突检查报告，防止存在未拍板冲突或离线降级被误判为通过。"""
    if payload.get("status") != "passed" or payload.get("verdict") != "pass":
        raise ValueError(
            f"change conflict audit did not pass: status={payload.get('status')!r}, verdict={payload.get('verdict')!r}"
        )
    conflicts = payload.get("conflicts")
    if not isinstance(conflicts, list):
        raise ValueError("change conflict audit report missing conflicts list")
    blocking = [
        item for item in conflicts
        if isinstance(item, dict) and str(item.get("severity") or "").lower() in {"blocking", "needs_decision"}
    ]
    if blocking:
        raise ValueError(f"change conflict audit still contains {len(blocking)} blocking/needs_decision conflicts")
    if not payload.get("skipped"):
        reviewer = str(payload.get("reviewer_model") or "").strip()
        if not reviewer or reviewer in {"offline_preflight_only", "unconfigured"} or reviewer.endswith(":error"):
            raise ValueError(f"change conflict audit did not run a valid independent reviewer: {reviewer!r}")
    phase["case_coverage"] = {
        "total": len(payload.get("changed_files") or []),
        "passed": len(payload.get("changed_files") or []),
        "failed": len(blocking),
        "skipped": 1 if payload.get("skipped") else 0,
    }


def validate_scope_report(phase: dict[str, Any]) -> None:
    """复核子报告，防止旧运行器以零退出码跳过模型或产生零案例而被门禁误判通过。"""
    if not phase.get("report_path"):
        return
    payload = json.loads(Path(phase["report_path"]).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("scope report must be an object")
    if "status" in payload and payload["status"] not in {"passed", "completed"}:
        raise ValueError(f"scope report status is {payload['status']!r}, not passed")
    if "quality_status" in payload and payload["quality_status"] != "passed":
        raise ValueError(f"scope quality_status is {payload['quality_status']!r}, not passed")
    scope = phase["scope"]
    if scope == CHANGE_CONFLICT_AUDIT_SCOPE:
        validate_change_conflict_audit_scope(payload, phase)
        return
    if phase.get("scope_family") == LIVE_SCOPES[7]:
        validate_group_topic_scope(payload, phase)
    if scope == LIVE_SCOPES[8]:
        validate_recruitment_obligation_scope(payload, phase)
    if scope in (LIVE_SCOPES[9], LIVE_SCOPES[10]):
        if file_digest(Path(phase["dataset"])) != phase["dataset_sha256"]:
            raise ValueError("new policy scope source changed during this run")
        if scope == LIVE_SCOPES[9]:
            from run_conversation_topic_eval import validate_scope
        else:
            from run_empty_pool_calibration import validate_scope
        validate_scope(payload, Path(phase["report_path"]))
        phase["case_coverage"] = {"total": len(payload["reports"]), "passed": len(payload["reports"]), "failed": 0}
    if scope == LIVE_SCOPES[11]:
        if phase.get("dataset") and phase.get("dataset_sha256"):
            if file_digest(Path(phase["dataset"])) != phase["dataset_sha256"]:
                raise ValueError("owner practical adversarial dataset changed during this run")
        from run_owner_adversarial_eval import validate_report as validate_owner_adversarial_report
        phase["case_coverage"] = validate_owner_adversarial_report(payload, Path(phase["report_path"]))
    if scope == LIVE_SCOPES[5]:
        from run_real_owner_chat_live_eval import validate_reply_semantic_calibration
        phase["case_coverage"] = validate_reply_semantic_calibration(payload, Path(phase["report_path"]))
    if scope == LIVE_SCOPES[6]:
        from run_reply_scope_calibration import validate_report
        phase["case_coverage"] = validate_report(payload, Path(phase["report_path"]))
    summary = payload.get("summary")
    if isinstance(summary, dict):
        counts = {key: summary.get(key) for key in ("total", "executed", "passed", "failed", "skipped")}
        if any(type(value) is not int or value < 0 for value in counts.values()):
            raise ValueError("scope summary requires non-negative integer case counts")
        if counts["total"] <= 0 or counts["executed"] <= 0 or counts["failed"] or counts["passed"] != counts["executed"]:
            raise ValueError("scope summary contains failed or unexecuted cases")
        if counts["executed"] + counts["skipped"] != counts["total"]:
            raise ValueError("scope summary case counts contradict each other")
        if not scope.startswith("group_flow_deterministic") and counts["skipped"]:
            raise ValueError("live scope must not silently skip cases")
        cases = payload.get("cases")
        if not isinstance(cases, list) or len(cases) != counts["total"]:
            raise ValueError("group scope per-case evidence is incomplete")
        if any(not isinstance(case, dict) or case.get("status") not in {"passed", "skipped"} for case in cases):
            raise ValueError("group scope contains a failed or invalid case")
        if sum(case["status"] == "skipped" for case in cases) != counts["skipped"]:
            raise ValueError("group case statuses contradict their summary")
        phase["case_coverage"] = counts
    elif scope.startswith(("group_flow_deterministic", LIVE_SCOPES[1])):
        raise ValueError("group scope did not produce its case summary")
    if scope == LIVE_SCOPES[0] or scope == LIVE_SCOPES[4]:
        count_key = "scenario_count" if scope == LIVE_SCOPES[0] else "case_count"
        count = payload.get(count_key)
        if type(count) is not int or count <= 0 or payload.get("passed_count") != count or payload.get("failed_count") != 0:
            raise ValueError("live scope did not pass every selected case")
        reports = payload.get("reports")
        if not isinstance(reports, list) or len(reports) != count or any(item.get("status") != "passed" for item in reports):
            raise ValueError("live scope per-case results are missing, failed or skipped")
        phase["case_coverage"] = {"total": count, "passed": count, "failed": 0, "skipped": 0}
        if scope == LIVE_SCOPES[0]:
            validate_owner_scope_coverage(payload, phase)
        else:
            validate_privacy_scope_coverage(payload, phase)
    if scope == LIVE_SCOPES[2]:
        live = payload.get("live")
        if not isinstance(live, dict) or live.get("status") != "passed":
            raise ValueError("concurrency scope skipped or failed its live suite")
        count = live.get("scenario_count")
        if type(count) is not int or count <= 0 or live.get("passed_count") != count or live.get("failed_count") != 0:
            raise ValueError("concurrency live scenario coverage is incomplete")
        reports = live.get("reports")
        if (not isinstance(reports, list) or len(reports) != count
                or any(not isinstance(item, dict) or item.get("status") != "passed" for item in reports)):
            raise ValueError("concurrency case reports are missing or contain failures")
        retry_scope = Path(phase["retry_scope"]) if phase.get("retry_scope") else None
        validate_concurrency_execution(payload, live, retry_scope=retry_scope)
        phase["case_coverage"] = {"total": count, "passed": count, "failed": 0, "skipped": 0}
        contract = load_owner_semantic_contract()
        # 并发场景来自同一个老板目录；复用逐案例核验，不能只信子报告自报的通过次数。
        validate_owner_scope_coverage({
            "execution_scope": "all_live_scenarios", "semantic_judge_ran": True,
            "scenario_count": count, "scenario_definition_count": len(contract["scenario_ids"]),
            "repeat": LIVE_CONCURRENCY_REPEATS, "reports": reports,
            "recovery_summary": live.get("recovery_summary"),
            "golden_reply_coverage": {
                "total_cases": len(contract["golden_case_ids"]),
                "executed_case_ids": contract["golden_case_ids"], "passed_case_ids": contract["golden_case_ids"],
                "unmapped_case_ids": [], "partially_executed_case_ids": [], "timeline_assets": contract["timeline_assets"],
            },
        }, phase)
        script_dir = str(Path(__file__).resolve().parent)
        if script_dir not in sys.path:
            sys.path.insert(0, script_dir)
        from run_concurrency_eval import active_business_semantic_expectation, active_reply_state_is_consistent, load_active_revision_fixture
        from run_inquiry_grounding_eval import _parse_semantic_assessment, _semantic_criteria_ids, semantic_judge_config_matches

        fixture = load_active_revision_fixture()
        revision = live.get("active_input_revision")
        if (not isinstance(revision, dict) or revision.get("status") != "passed"
                or revision.get("case_id") != fixture["id"] or revision.get("fixture") != fixture
                or revision.get("product_contract_revision_ids") != fixture["product_contract_revision_ids"]):
            raise ValueError("concurrency scope skipped or changed the active input revision fixture")
        checks = revision.get("checks")
        expected_checks = fixture["expected"]["hard_checks"]
        if (not isinstance(checks, list) or len(checks) != len(expected_checks)
                or {item.get("name") for item in checks if isinstance(item, dict)} != set(expected_checks)
                or any(not isinstance(item, dict) or item.get("passed") is not True for item in checks)):
            raise ValueError("active input revision did not pass every declared hard check")
        assessment = revision.get("semantic_assessment")
        business_expectation = active_business_semantic_expectation(fixture["expected"])
        if (not isinstance(assessment, dict) or assessment.get("passed") is not True
                or assessment.get("error") is not None or assessment.get("expectation") != business_expectation
                or not semantic_judge_config_matches(assessment, require_http=True)):
            raise ValueError("active input revision semantic judgement is absent or failed")
        parsed = _parse_semantic_assessment(assessment.get("raw_response", ""), _semantic_criteria_ids(business_expectation))
        if (parsed["passed"] is not True or parsed["reason"] != assessment.get("reason")
                or json.dumps(parsed["criteria"], sort_keys=True) != json.dumps(assessment.get("criteria"), sort_keys=True)):
            raise ValueError("active input revision judgement contradicts its raw output")
        if (revision.get("old_result", {}).get("status") != "superseded"
                or revision.get("old_result", {}).get("final_reply")
                or not active_reply_state_is_consistent(revision.get("latest_result", {}).get("status"), revision.get("reply_state_assessment"))):
            raise ValueError("active input revision retained an old reply or failed independent reply/status coherence")
        validate_active_reply_state_calibration(revision, fixture)
        recovery = revision.get("recovery_evidence")
        if (not isinstance(recovery, dict) or recovery.get("scenario_id") != fixture["id"]
                or recovery.get("iteration") != 1 or recovery.get("checks") != checks
                or recovery.get("runtime_status") != revision["latest_result"].get("status")
                or recovery.get("final_reply") != revision["latest_result"].get("final_reply")
                or recovery.get("trace_id") != revision["latest_result"].get("trace_id")):
            raise ValueError("active input revision recovery evidence differs from its latest result")
        # 此处只复用纠错审计；输入修订有独立状态/语义合同，未宣称属于老板目录金额scope。
        validate_owner_recovery_evidence(recovery, phase, require_money_fact_check=False)
        phase["case_coverage"]["active_input_revision"] = {"case_id": fixture["id"], "passed": 1, "failed": 0}
        phase["active_input_recovery_metrics"] = recovery["recovery_metrics"]
        validate_customer_review_scope(live.get("customer_visible_review_contract"), phase)
    if scope == "concurrency_deterministic":
        cases = payload.get("deterministic")
        if not isinstance(cases, list) or not cases or any(item.get("status") != "passed" for item in cases):
            raise ValueError("deterministic concurrency cases are missing or failed")
        phase["case_coverage"] = {"total": len(cases), "passed": len(cases), "failed": 0, "skipped": 0}
    if scope == LIVE_SCOPES[3]:
        validate_inquiry_scope_coverage(payload, phase)
    if "status" not in payload and not isinstance(summary, dict):
        raise ValueError("scope report has no verifiable completion status")


def main() -> int:
    """逐范围记录耗时和失败阶段；默认在首个失败范围归档后停止。"""
    args = parse_args()
    try:
        if args.impact is not None:
            print_eval_impact(ROOT, args.impact)
            return 0
        # 子运行器在解析参数时读取环境默认值，须先加载应用配置再启动各范围；外部环境优先。
        load_dotenv_defaults(ROOT / ".env")
        run_dir = (resume_directory(ROOT / "runtime_data" / "eval_runs", args.resume)
                   if args.resume else create_run_directory())
        with run_lock(run_dir) if args.full else nullcontext():
            return run_gate(args, run_dir)
    except ValueError as exc:
        print(f"评测无法继续：{exc}", file=sys.stderr)
        return 1


def run_gate(args: argparse.Namespace, run_dir: Path) -> int:
    """首次创建或恢复同一门禁，保留原范围顺序与已通过证据。"""
    print(f"本次评测证据目录：{run_dir}", flush=True)
    if not args.full:
        if not (args.scope or args.live_real_owner or args.live_real_group or args.live_concurrency):
            print(OFFLINE_SEMANTIC_NOTICE, flush=True)
        elif args.scope:
            print("仅运行指定诊断范围；其他范围未执行，不能称全量业务通过。", flush=True)
        else:
            print("仅运行显式选择的部分真实模型评测；其他范围未执行，不能称全量业务通过。", flush=True)
    if args.resume:
        # 续跑沿用原窗口并发度，计划核验随即检查其余调用参数。
        prior = json.loads((run_dir / "gate_report.json").read_text(encoding="utf-8"))
        args.live_case_workers = prior.get("live_case_workers", 2)
        if type(args.live_case_workers) is not int or args.live_case_workers not in range(1, 5):
            raise ValueError("invalid original live case worker count")
        failure_policy = prior.get("failure_policy")
        if failure_policy not in {"collect_all", "fail_fast"}:
            raise ValueError("invalid original failure policy")
        args.collect_all = failure_policy == "collect_all"
    plan = build_eval_plan(args, run_dir)
    fingerprint = candidate_fingerprint(ROOT, run_dir.name) if args.full else None
    if args.resume:
        report = resume_report(run_dir, plan, fingerprint)
        return execute_plan(args, run_dir, report)
    priority_source, priorities = prioritize_previous_failures(plan, run_dir) if args.full else (None, [])
    if priorities:
        print("离线阶段之后优先复测已知失败范围：" + ", ".join(priorities), flush=True)
    requested = {phase.get("scope_family", phase["scope"]) for phase in plan}
    report: dict[str, Any] = {
        "run_id": run_dir.name, "full": args.full, "status": "running",
        "candidate": candidate_evidence(ROOT),
        "diagnostic_scope": args.scope, "diagnostic_case": args.case,
        "candidate_fingerprint": fingerprint, "retry_window": 0, "live_case_workers": args.live_case_workers,
        "failure_policy": "collect_all" if args.collect_all else "fail_fast",
        "priority_source_run_id": priority_source, "prioritized_live_scopes": priorities,
        "started_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "scopes": plan, "passed_scopes": [], "failed_scopes": [],
        "not_requested_scopes": [scope for scope in LIVE_SCOPES if scope not in requested],
        "coverage_limits": {
            "owner_timelines": "既有专用pytest提供时间线回归，是否执行以本次scopes为准；不声称已逐条真实模型回放",
            "group_adversarial": "既有数据校验覆盖；现有群聊运行器只执行明确选中的golden，不声称歧义对抗集已真实回放",
        },
    }
    if requested.intersection(LIVE_SCOPES):
        try:
            report["model_configuration"] = model_evidence()
        except ValueError as exc:
            for phase in plan:
                phase["status"] = "not_run"
            report.update(status="failed", finished_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                          first_failure={"scope": "model_preflight", "error_type": type(exc).__name__})
            report_path = run_dir / "gate_report.json"
            save_gate_report(report_path, report)
            print(f"模型预检失败：{exc}；报告：{report_path}", flush=True)
            return 1
    return execute_plan(args, run_dir, report)


def _is_parallelizable_live_phase(phase: dict[str, Any]) -> bool:
    """判断单个评测阶段是否属于可安全并行执行的独立真模型套件（并发压测套件独占跑）。"""
    family = phase.get("scope_family", phase["scope"])
    return family in LIVE_SCOPES and phase["scope"] != LIVE_SCOPES[2]


def _execute_parallel_live_batch(
    args: argparse.Namespace,
    run_dir: Path,
    report: dict,
    report_path: Path,
    batch: list[tuple[int, dict[str, Any]]],
    max_workers: int,
) -> None:
    """在各自隔离的工作目录与日志文件中受控并发运行独立真模型套件，并加锁落盘门禁报告。"""
    import concurrent.futures
    import threading

    lock = threading.Lock()
    window = report["retry_window"]
    log_suffix = f".window_{window:03d}" if window else ""

    def _run_one(item: tuple[int, dict[str, Any]]) -> None:
        index, phase = item
        retry_scope = None
        if args.full and phase.get("scope_family", phase["scope"]) in LIVE_SCOPES:
            retry_scope = (
                Path(phase["work_dir"]) / "_eval_retry"
                if phase.get("work_dir")
                else run_dir / "retry" / f"scope_{index:02d}"
            )
            with lock:
                phase["retry_scope"] = str(retry_scope)
            (retry_scope / "blocked.json").unlink(missing_ok=True)
        start = monotonic()
        with lock:
            for key in ("failure", "error", "archive_error", "blocked_case", "finished_at_utc", "elapsed_seconds"):
                phase.pop(key, None)
            phase.update(
                status="running",
                log_path=str(run_dir / f"{index:02d}_{phase['scope']}{log_suffix}.log"),
                started_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
            )
            save_gate_report(report_path, report)
            print(f"[parallel-live] 启动套件：{phase['scope']}", flush=True)
        stage = "command"
        error_type = ""
        try:
            run_command(phase["command"], log_path=Path(phase["log_path"]), retry_scope=retry_scope, retry_window=window)
            stage = "evidence_archive"
            archive_external_scope_report(phase, required=True)
            stage = "evidence_validation"
            validate_scope_report(phase)
            succeeded = True
            exc_obj: BaseException | None = None
        except (Exception, KeyboardInterrupt) as exc:
            succeeded = False
            exc_obj = exc
            error_type = type(exc).__name__
            try:
                archive_external_scope_report(phase, required=False)
            except OSError as archive_error:
                with lock:
                    phase["archive_error"] = f"{type(archive_error).__name__}: {archive_error}"
        elapsed = monotonic() - start
        with lock:
            record_observed_usage(phase)
            phase.update(
                finished_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                elapsed_seconds=elapsed,
            )
            if succeeded:
                phase["status"] = "passed"
                report["passed_scopes"].append(phase["scope"])
                print(f"[parallel-live] 通过：{phase['scope']} ({elapsed:.1f}s)", flush=True)
            else:
                phase.update(
                    status="failed",
                    error=f"{error_type}: {exc_obj}",
                    failure=scope_failure_metadata(stage, exc_obj),
                )
                report["failed_scopes"].append(phase["scope"])
                case_failure = first_failed_case(phase)
                if case_failure:
                    phase["case_failure"] = case_failure
                report.setdefault(
                    "first_failure",
                    {"scope": phase["scope"], "error_type": error_type, **case_failure},
                )
                report["status"] = "running_with_failures"
                print(
                    f"[parallel-live] 失败：{phase['scope']} ({elapsed:.1f}s)；日志：{phase['log_path']}",
                    flush=True,
                )
            save_gate_report(report_path, report)

    print(
        f"[parallel-live] 并发执行 {len(batch)} 个独立真模型套件（workers={max_workers}）...",
        flush=True,
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_run_one, item) for item in batch]
        for fut in concurrent.futures.as_completed(futures):
            fut.result()


def execute_plan(args: argparse.Namespace, run_dir: Path, report: dict) -> int:
    """按原硬断言验收；只有带本轮证据的暂态中止才允许续跑。"""
    plan = report["scopes"]
    report_path = run_dir / "gate_report.json"
    save_gate_report(report_path, report)
    live_suite_workers = max(1, int(getattr(args, "live_suite_workers", 1) or 1))
    pos = 0
    while pos < len(plan):
        index = pos + 1
        phase = plan[pos]
        pos += 1
        # 同一无变更候选续跑时，已通过和 collect_all 中已归档的失败范围均保持原样，避免重复或抹除失败。
        if phase.get("status") in {"passed", "failed"}:
            continue
        # 开启多套件并发且当前处于独立真模型阶段时，将连续的可并行 live 套件打包并发执行。
        if live_suite_workers > 1 and args.collect_all and _is_parallelizable_live_phase(phase):
            batch: list[tuple[int, dict[str, Any]]] = [(index, phase)]
            while pos < len(plan):
                nxt = plan[pos]
                if nxt.get("status") in {"passed", "failed"}:
                    pos += 1
                    continue
                if _is_parallelizable_live_phase(nxt):
                    batch.append((pos + 1, nxt))
                    pos += 1
                else:
                    break
            _execute_parallel_live_batch(args, run_dir, report, report_path, batch, live_suite_workers)
            continue
        retry_scope = None
        if args.full and phase.get("scope_family", phase["scope"]) in LIVE_SCOPES:
            retry_scope = (Path(phase["work_dir"]) / "_eval_retry" if phase.get("work_dir")
                           else run_dir / "retry" / f"scope_{index:02d}")
            phase["retry_scope"] = str(retry_scope)
            # 原窗口的受阻记录已封存，仅接受本窗口子进程写入的明确结论。
            (retry_scope / "blocked.json").unlink(missing_ok=True)
        window = report["retry_window"]
        log_suffix = f".window_{window:03d}" if window else ""
        # 上一窗口已独立封存；新的运行中阶段只能显示当前窗口的状态和计时。
        for key in ("failure", "error", "archive_error", "blocked_case", "finished_at_utc", "elapsed_seconds"):
            phase.pop(key, None)
        start = monotonic()
        phase.update(status="running", log_path=str(run_dir / f"{index:02d}_{phase['scope']}{log_suffix}.log"),
                     started_at_utc=dt.datetime.now(dt.timezone.utc).isoformat())
        save_gate_report(report_path, report)
        stage = "command"
        interrupted = False
        try:
            run_command(phase["command"], log_path=Path(phase["log_path"]), retry_scope=retry_scope, retry_window=window)
            stage = "evidence_archive"
            archive_external_scope_report(phase, required=True)
            stage = "evidence_validation"
            validate_scope_report(phase)
        except (Exception, KeyboardInterrupt) as exc:
            interrupted = isinstance(exc, KeyboardInterrupt)
            error_type = type(exc).__name__
            phase.update(status="failed", error=f"{error_type}: {exc}",
                         failure=scope_failure_metadata(stage, exc))
            report["failed_scopes"].append(phase["scope"])
            try:
                archive_external_scope_report(phase, required=False)
            except OSError as archive_error:
                phase["archive_error"] = f"{type(archive_error).__name__}: {archive_error}"
        record_observed_usage(phase)
        # UTC 时间用于对照日志；单调时钟计算耗时，以免系统校时影响统计。
        phase.update(finished_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                     elapsed_seconds=monotonic() - start)
        if phase["status"] == "failed":
            interrupted_case = blocked_scope_evidence(phase, retry_scope, window) if retry_scope else None
            if interrupted_case and report["failed_scopes"] == [phase["scope"]]:
                if phase.get("report_path") and Path(phase["report_path"]).is_file():
                    original = Path(phase["report_path"])
                    shutil.copy2(original, original.with_name(f"{original.name}.window_{window:03d}"))
                phase.update(status="blocked", blocked_case=interrupted_case)
                for later in plan[index:]:
                    later["status"] = "not_run"
                report["failed_scopes"].clear()
                report.update(status="blocked", finished_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                              evidence_fingerprint=evidence_fingerprint(run_dir, plan))
                if reject_changed_candidate(args, run_dir, report):
                    save_gate_report(report_path, report)
                    return 1
                save_gate_report(report_path, report)
                command = shlex.join([sys.executable, "scripts/run_evals.py", "--resume", run_dir.name])
                if "PYTHONPATH" in os.environ:
                    command = f"PYTHONPATH={shlex.quote(os.environ['PYTHONPATH'])} {command}"
                print(f"评测受阻，继续命令：{command}", flush=True)
                return BLOCKED_EXIT_CODE
            case_failure = first_failed_case(phase)
            if case_failure:
                phase["case_failure"] = case_failure
            report.setdefault("first_failure", {
                "scope": phase["scope"], "error_type": error_type, **case_failure,
            })
            print(f"评测失败范围：{phase['scope']}；日志：{phase['log_path']}", flush=True)
            if (not args.collect_all or interrupted
                    or phase.get("scope_family", phase["scope"]) not in LIVE_SCOPES):
                for later in plan[index:]:
                    later["status"] = "not_run"
                report.update(status="failed", finished_at_utc=dt.datetime.now(dt.timezone.utc).isoformat())
                save_gate_report(report_path, report)
                print("后续未运行范围：" + ", ".join(item["scope"] for item in plan[index:]), flush=True)
                print(f"范围与结果清单：{report_path}", flush=True)
                return 1
            # 显式诊断模式才继续启动各自隔离的后续范围，既有失败仍阻断最终通过。
            report["status"] = "running_with_failures"
            save_gate_report(report_path, report)
            print("完整门禁继续执行其余独立范围；本次已记录失败，最终仍会返回非零。", flush=True)
            continue
        phase["status"] = "passed"
        report["passed_scopes"].append(phase["scope"])
        save_gate_report(report_path, report)
    report.update(status="failed" if report["failed_scopes"] else "passed",
                  finished_at_utc=dt.datetime.now(dt.timezone.utc).isoformat())
    reject_changed_candidate(args, run_dir, report)
    save_gate_report(report_path, report)
    if report["failed_scopes"]:
        print("本次门禁未通过，失败范围：" + ", ".join(report["failed_scopes"]), flush=True)
    print("本次已执行并通过的范围：" + ", ".join(report["passed_scopes"]), flush=True)
    if report["not_requested_scopes"]:
        print("本次未执行范围：" + ", ".join(report["not_requested_scopes"]), flush=True)
    for name, limitation in report["coverage_limits"].items():
        print(f"覆盖说明 {name}：{limitation}", flush=True)
    print(f"范围与结果清单：{report_path}", flush=True)
    return 1 if report["status"] == "failed" else 0


def reject_changed_candidate(args: argparse.Namespace, run_dir: Path, report: dict) -> bool:
    """本轮执行期间代码或模型配置发生变化时，报告保留但失去验收资格。"""
    if args.full and candidate_fingerprint(ROOT, run_dir.name) != report["candidate_fingerprint"]:
        report.update(status="failed", invalidated_reason="candidate_changed_during_run")
        print("评测期间候选文件或模型配置发生变化，本轮无法作为验收。", flush=True)
        return True
    return False


def blocked_scope_evidence(phase: dict, retry_scope: Path, window: int) -> dict | None:
    """退出码只是控制信号，同时核对该窗口逐例账本和结构化失败原因。"""
    if phase["failure"].get("returncode") != BLOCKED_EXIT_CODE:
        return None
    try:
        marker = json.loads((retry_scope / "blocked.json").read_text(encoding="utf-8"))
        key = marker.get("key")
        if not isinstance(key, str):
            return None
        folder = retry_scope / hashlib.sha256(key.encode()).hexdigest()
        checkpoint = json.loads((folder / "blocked.json").read_text(encoding="utf-8"))
        failure = checkpoint["result"]["eval_inconclusive"]
        attempt = Path(checkpoint["result"]["attempt_dir"])
        if (attempt.resolve().parent.parent != folder.resolve()
                or json.loads((attempt / "eval_result.json").read_text(encoding="utf-8")) != checkpoint["result"]
                or marker != {**failure, "key": key, "window": window} or not is_inconclusive(failure)):
            return None
        return marker
    except (OSError, AttributeError, KeyError, TypeError, ValueError):
        return None


if __name__ == "__main__":
    raise SystemExit(main())
