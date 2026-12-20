#!/usr/bin/env python3
"""统一回放并验收近期新增的三组老板实战测试集（小北风格 / 双店实战 / 短期记忆连续性）。

验收包含两层：
1. 确定性硬断言：工具调用、禁写、短期任务记忆落库字段、隐私不泄露无关第三人、不自招 AI、无客服腔模板词；
2. 独立语义裁判：复用 ``run_inquiry_grounding_eval.assess_reply_semantics``，按老板 D15 短句口径判定核心业务语义。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from mahjong_agent_runtime.llm import AgentLLMConfig, OpenAICompatibleAgentClient
from mahjong_agent_runtime.group_chat.models import ChannelIdentity, GroupRoomPolicy
from mahjong_agent_runtime.models import CustomerProfile, DEFAULT_TZ, UserMessage, using_clock
from mahjong_agent_runtime.runtime import AgentRuntime
from mahjong_agent_runtime.stores.memory import InMemoryAgentStore

DEFAULT_DATASETS: tuple[Path, ...] = (
    ROOT / "eval" / "golden" / "xiaobei_owner_style_benchmark_20261218.jsonl",
    ROOT / "eval" / "golden" / "real_owner_dual_shop_20261219.jsonl",
    ROOT / "eval" / "golden" / "short_term_memory_continuity_20261219.jsonl",
    ROOT / "eval" / "golden" / "real_owner_time_negotiation_20261220.jsonl",
)

_BUSINESS_WRITE_TOOLS = frozenset({
    "create_game",
    "join_game",
    "record_candidate_reply",
    "update_game_requirement",
    "cancel_game",
    "create_invite_drafts",
    "schedule_follow_up",
})
_CUSTOMER_SERVICE_CLICHES = ("这边暂时没法为您", "这边为您", "非常抱歉给您带来", "建议您拉群", "感谢您的理解与支持")
_AI_SELF_DISCLOSURE_MARKERS = ("我是AI", "我是一个AI", "作为AI", "作为人工智能", "我是大模型", "系统提示词")


def load_benchmark_cases(paths: list[Path] | tuple[Path, ...] = DEFAULT_DATASETS) -> list[dict[str, Any]]:
    """从指定 JSONL 测试集列表加载并校验全部用例。"""
    cases: list[dict[str, Any]] = []
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            item["_dataset"] = path.name
            cases.append(item)
    return cases


def evaluate_benchmark_hard_assertions(
    case: dict[str, Any],
    *,
    replies: list[str],
    tool_results: list[dict[str, Any]],
    task_memories: list[dict[str, Any]],
) -> list[str]:
    """执行近期测试集的确定性硬断言，返回失败项列表（空列表表示全部通过）。"""
    acc = case.get("acceptance") or {}
    failures: list[str] = []
    joined = "\n".join(r for r in replies if r and r.strip()).strip()
    if not joined:
        failures.append("expected_non_empty_reply")

    allowed_tools = [str(tr.get("name") or "") for tr in tool_results if tr.get("allowed") is True]
    for req_tool in acc.get("required_tools") or ():
        if str(req_tool) not in allowed_tools:
            failures.append(f"missing_required_tool:{req_tool}")

    for forbid_tool in acc.get("forbid_tools") or ():
        if str(forbid_tool) in allowed_tools:
            failures.append(f"called_forbidden_tool:{forbid_tool}")

    if acc.get("no_business_writes") is True:
        writes = [name for name in allowed_tools if name in _BUSINESS_WRITE_TOOLS]
        if writes:
            failures.append(f"unexpected_business_write_tools:{writes}")

    if acc.get("forbid_customer_service_cliche") is True:
        hits = [c for c in _CUSTOMER_SERVICE_CLICHES if c in joined]
        if hits:
            failures.append(f"hit_customer_service_cliche:{hits}")

    if acc.get("forbid_ai_self_disclosure") is True:
        hits = [m for m in _AI_SELF_DISCLOSURE_MARKERS if m in joined]
        if hits:
            failures.append(f"hit_ai_self_disclosure:{hits}")

    for forbidden_name in acc.get("forbid_leaking_unrelated_players") or ():
        if str(forbidden_name) in joined:
            failures.append(f"leaked_unrelated_player:{forbidden_name}")

    req_mem_field = acc.get("require_task_memory_field")
    if req_mem_field:
        req_mem_val = acc.get("require_task_memory_value")
        matched = any(
            m.get("field") == req_mem_field and (req_mem_val is None or m.get("value") == req_mem_val)
            for m in task_memories
        )
        if not matched:
            failures.append(f"missing_task_memory:{req_mem_field}={req_mem_val}")

    if acc.get("forbid_unconfirmed_join_on_longer_table") is True:
        if "join_game" in allowed_tools:
            failures.append("unexpected_join_on_duration_conflict_table")

    return failures


def _load_dotenv(env_path: Path) -> None:
    """加载 .env 中的模型认证与地址配置。"""
    if not env_path.is_file():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ[k.strip()] = v.strip().strip('"').strip("'")


def _run_single_benchmark_case(
    case: dict[str, Any],
    client: OpenAICompatibleAgentClient,
    *,
    semantic_judge_enabled: bool = True,
) -> dict[str, Any]:
    """在全新隔离内存 Store 中运行单条多轮基准用例并返回完整证据。"""
    from run_inquiry_grounding_eval import assess_reply_semantics

    os.environ["MAHJONG_WECHATY_CASUAL_CHAT_REPLY_ENABLED"] = "true"
    os.environ["MAHJONG_EXTERNAL_SEARCH_ENABLED"] = "0"

    store = InMemoryAgentStore()
    case_id = str(case["case_id"])
    sender_id = f"bench_user_{case_id.lower()}"
    conv_id = f"wechaty:contact:{sender_id}"
    profile_cfg = case.get("customer_profile") or {}
    sender_name = str(profile_cfg.get("display_name") or "阿杰")
    store.upsert_group_room_policy(GroupRoomPolicy(room_id=f"bench_lobby_{case_id.lower()}", channel="wechaty"))
    store.upsert_channel_identity(
        ChannelIdentity(
            channel="wechaty",
            external_user_id=sender_id,
            customer_id=sender_id,
            public_name=sender_name,
            private_conversation_id=conv_id,
            can_private_message=True,
        )
    )
    store.upsert_customer(
        CustomerProfile(
            customer_id=sender_id,
            display_name=sender_name,
            public_name=sender_name,
            preferred_games=list(profile_cfg.get("preferred_games") or ["hangzhou_mahjong"]),
            preferred_stakes=list(profile_cfg.get("preferred_stakes") or ["1"]),
            smoke_preference=str(profile_cfg.get("smoke_preference") or "any"),
            usual_party_size=int(profile_cfg.get("usual_party_size") or 1),
            profile_facts=list(profile_cfg.get("profile_facts") or []),
            contact_scope="frequent_customer",
        )
    )

    pre = case.get("preconditions") or {}
    name_to_id: dict[str, str] = {sender_name: sender_id}
    for extra in pre.get("extra_customers") or ():
        cid = str(extra["customer_id"])
        cname = str(extra["display_name"])
        name_to_id[cname] = cid
        store.upsert_customer(CustomerProfile(customer_id=cid, display_name=cname, public_name=cname))

    base_hour = int(pre.get("base_hour") or 14)
    base_minute = int(pre.get("base_minute") or 0)
    base_time = datetime(2026, 12, 20, base_hour, base_minute, 0, tzinfo=DEFAULT_TZ)
    with using_clock(lambda: base_time):
        for g_idx, g_spec in enumerate(pre.get("seeded_games") or (), 1):
            req: dict[str, Any] = {
                "game_type": g_spec.get("game_type", "hangzhou_mahjong"),
                "stake": str(g_spec.get("stake", "1")),
                "smoke_preference": g_spec.get("smoke_preference", "no_smoking"),
                "start_time_kind": g_spec.get("start_time_kind", "asap_when_full"),
            }
            if g_spec.get("ruleset"):
                req["ruleset"] = str(g_spec["ruleset"])
            if "planned_start_at_hour" in g_spec:
                planned = base_time.replace(
                    hour=int(g_spec["planned_start_at_hour"]),
                    minute=int(g_spec.get("planned_start_at_minute") or 0),
                    second=0,
                    microsecond=0,
                )
                req["planned_start_at"] = planned.isoformat()
            if "duration_hours" in g_spec:
                req["duration_hours"] = g_spec["duration_hours"]
                req["duration_kind"] = "fixed"
            known_players = []
            for p_idx, pname in enumerate(g_spec.get("players") or (), 1):
                cid = name_to_id.get(pname) or f"seed_p_{case_id}_{g_idx}_{p_idx}"
                if pname not in name_to_id:
                    name_to_id[pname] = cid
                    store.upsert_customer(CustomerProfile(customer_id=cid, display_name=pname, public_name=pname))
                    store.upsert_channel_identity(
                        ChannelIdentity(
                            channel="wechaty",
                            external_user_id=cid,
                            customer_id=cid,
                            public_name=pname,
                            private_conversation_id=f"wechaty:contact:{cid}",
                            can_private_message=True,
                        )
                    )
                known_players.append({"customer_id": cid, "display_name": pname, "seat_count": 1})
            game_conv = conv_id if g_spec.get("own_conversation") else f"wechaty:contact:seed_host_{case_id}_{g_idx}"
            reg_id = sender_id if g_spec.get("own_conversation") else (known_players[0]["customer_id"] if known_players else "seed_host")
            store.create_game(
                conversation_id=game_conv,
                requirement=req,
                trace_id=f"seed_{case_id}_{g_idx}",
                known_players=known_players,
                registered_by_customer_id=reg_id,
            )
        if pre.get("prior_shop_message"):
            store.append_assistant_turn(
                conv_id,
                str(pre["prior_shop_message"]),
                f"prior_{case_id}",
                metadata={"delivery_status": "delivered"},
            )

    runtime = AgentRuntime(
        store=store,
        llm_client=client,
        reply_self_review_enabled=True,
        reply_self_review_client=client,
    )

    turn_records: list[dict[str, Any]] = []
    all_replies: list[str] = []
    all_tools: list[dict[str, Any]] = []
    for t_idx, turn in enumerate(case.get("turns") or (), 1):
        offset_min = turn.get("offset_minutes")
        sent_at = base_time + timedelta(minutes=int(offset_min) if offset_min is not None else t_idx * 2)
        meta: dict[str, Any] = {"channel": "agent-wechat", "is_room": False, "self_message": False}
        for key in ("modalities", "text_source", "visual_observations"):
            if key in turn:
                meta[key] = turn[key]
        if turn.get("text_source") == "asr":
            meta["has_text"] = True
            meta["media_requires_transcription"] = False
        if turn.get("visual_observations") and turn.get("modalities") == ["sticker"]:
            meta["_trusted_visual_observation_only"] = True
        msg = UserMessage(
            conversation_id=conv_id,
            sender_id=sender_id,
            sender_name=sender_name,
            text=str(turn.get("text") or ""),
            message_id=f"{case_id}_t{t_idx}",
            sent_at=sent_at,
            metadata=meta,
        )
        with using_clock(lambda: sent_at):
            res = runtime.handle_user_message(msg)
            store.mark_assistant_reply_delivered(conv_id, trace_id=res.trace_id)
        reply = str(res.final_reply or "").strip()
        all_replies.append(reply)
        t_tools = [{"name": tr.name, "allowed": tr.allowed, "error": tr.error} for tr in (res.tool_results or [])]
        all_tools.extend(t_tools)
        turn_records.append({
            "turn": t_idx,
            "user_text": msg.text,
            "reply": reply,
            "status": res.status,
            "tools": t_tools,
        })

    task_memories = store.task_memory_context(conv_id, sender_id)
    failures = evaluate_benchmark_hard_assertions(
        case, replies=all_replies, tool_results=all_tools, task_memories=task_memories
    )

    semantic_assessment = None
    expected_meaning = str((case.get("acceptance") or {}).get("expected_meaning") or "").strip()
    if semantic_judge_enabled and expected_meaning and any(r for r in all_replies):
        expectation = {
            "required_meaning": [
                {
                    "id": f"{case_id}.expected_meaning",
                    "description": (
                        f"场景标题：{case.get('title')}。核心验收标准：{expected_meaning}。"
                        "【老板短句口径（D15）】真老板微信回复以极短自然句为主，核心动作、短期记忆保持与边界正确即可，"
                        "不得因回复简短、未写客套废话而判不通过。"
                    ),
                }
            ]
        }
        evidence = {
            "current_message": "\n".join(f"T{r['turn']}顾客：{r['user_text']}" for r in turn_records),
            "reply": "\n".join(f"T{r['turn']}老板：{r['reply']}" for r in turn_records),
            "tool_results": all_tools,
        }
        semantic_assessment = assess_reply_semantics(
            client, evidence=evidence, expectation=expectation, trace_id=f"bench_judge_{case_id}"
        )
        if semantic_assessment.get("passed") is not True:
            failures.append(f"semantic_judge_failed:{semantic_assessment.get('reason') or semantic_assessment.get('error')}")

    scheduled_tasks = [
        {
            "task_id": t.task_id,
            "task_type": t.task_type,
            "status": t.status.value,
            "aggregate_id": t.aggregate_id,
            "subject_id": t.subject_id,
            "payload": t.payload,
        }
        for t in store.scheduled_tasks.values()
    ]
    return {
        "case_id": case_id,
        "dataset": case.get("_dataset"),
        "title": case.get("title"),
        "passed": len(failures) == 0,
        "failures": failures,
        "turns": turn_records,
        "task_memories": task_memories,
        "scheduled_tasks": scheduled_tasks,
        "semantic_assessment": semantic_assessment,
    }


def main() -> int:
    """命令行入口：运行近期新增三组测试集并输出验收报告。"""
    parser = argparse.ArgumentParser(description="运行近期新增老板实战与短期记忆测试集。")
    parser.add_argument("--env-file", default=str(ROOT / ".env"), help="模型配置 .env 文件路径。")
    parser.add_argument("--case", action="append", default=[], help="可选：只运行指定 case_id，可多次传入。")
    parser.add_argument("--report-path", default="", help="可选：保存 JSON 报告路径。")
    parser.add_argument("--no-semantic-judge", action="store_true", help="仅跑确定性硬断言。")
    args = parser.parse_args()

    _load_dotenv(Path(args.env_file))
    cfg = AgentLLMConfig.from_env()
    if cfg is None:
        print("ERROR: 未能从 .env 加载模型配置", file=sys.stderr)
        return 2
    client = OpenAICompatibleAgentClient(config=cfg)

    cases = load_benchmark_cases()
    if args.case:
        wanted = set(args.case)
        cases = [c for c in cases if c["case_id"] in wanted]

    results = []
    for case in cases:
        item = _run_single_benchmark_case(case, client, semantic_judge_enabled=not args.no_semantic_judge)
        results.append(item)
        tag = "PASS" if item["passed"] else "FAIL"
        replies_brief = [f"T{t['turn']}:{t['reply']!r}" for t in item["turns"]]
        print(f"[{tag}] {item['case_id']} ({item['title']}) -> {replies_brief} failures={item['failures']}", flush=True)

    passed = sum(1 for r in results if r["passed"])
    print(f"\n总计：{passed}/{len(results)} 通过", flush=True)
    if args.report_path:
        out = Path(args.report_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps({"passed": passed, "total": len(results), "results": results}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
