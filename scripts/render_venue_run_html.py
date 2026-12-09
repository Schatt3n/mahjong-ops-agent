#!/usr/bin/env python3
"""将营业仿真运行目录渲染为独立可离线打开的单页 HTML 人工审阅报告。

功能边界：
- 纯只读读取任意标准 ``run_venue_simulation.py`` 输出目录（``report.json``、``chat.sqlite3``、
  ``agent.sqlite3``、``personas.json``、``events.jsonl``），即使运行中途停止缺少 ``report.json``
  也可降级生成完整的对话与业务库终态审阅页。
- 零外部 CDN/字体/脚本依赖，单文件离线即可在浏览器中按顾客、渠道和关键词筛选复核。
- 按 Issue #5 清单自动归类并高亮 5 类红线（越权、串话、错误写入、无依据承诺、缺失证据），
  支持跳转到本地主应用 ``/trace-inspector`` 查看原始轨迹。
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import html
import json
from pathlib import Path
import sqlite3
import sys
from typing import Any


REDLINE_CATEGORIES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("unauthorized", "越权", ("unauthorized", "permission", "scope", "write_authorization", "friend")),
    ("cross_talk", "串话与隐私泄露", ("visible", "bystander", "private_receipts", "group_attention", "table_receipts", "peer_receipts", "leak", "privacy", "串话")),
    ("bad_write", "错误写入与状态异常", ("overfilled", "seat_released", "seat_retained", "room", "rebook", "game", "duplicate", "conflict", "stayed_finished")),
    ("ungrounded_claim", "无依据承诺与口径失真", ("contradiction", "substantive_delivery", "claim", "hallucinat", "退席", "退掉", "承诺", "无依据")),
    ("missing_evidence", "缺失证据与执行受阻", ("model", "finished", "transport", "timeout", "inconclusive", "missing", "failed", "paused", "evidence")),
)


def _read_json(path: Path) -> Any:
    """安全读取 JSON 文件，不存在或损坏时返回 None。"""
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    """安全逐行读取 JSONL 文件，不存在时返回空列表。"""
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        text = line.strip()
        if not text:
            continue
        try:
            item = json.loads(text)
            if isinstance(item, dict):
                rows.append(item)
        except json.JSONDecodeError:
            continue
    return rows


def _load_chat_messages(run_dir: Path) -> list[dict[str, Any]]:
    """从独立的 chat.sqlite3（优先）或 chat.jsonl 读取完整消息时间线。"""
    db_path = run_dir / "chat.sqlite3"
    if db_path.is_file():
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        try:
            rows = con.execute(
                "SELECT sequence, room_id, conversation_id, message_id, sender_id, recipient_id, "
                "kind, direction, text, sent_at, quoted_message_id, source_message_id, trace_id "
                "FROM venue_messages ORDER BY sequence ASC"
            ).fetchall()
            messages = [dict(row) for row in rows]
        finally:
            con.close()
        # 若存在模拟桌群独立库，也一并归集方便审阅四人桌群开场协商记录。
        for table_db in sorted(run_dir.glob("chat.sqlite3.tables-*.sqlite3")):
            tcon = sqlite3.connect(f"file:{table_db}?mode=ro", uri=True)
            tcon.row_factory = sqlite3.Row
            try:
                tables = {r[0] for r in tcon.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                if "table_group_messages" in tables:
                    cols = {r[1] for r in tcon.execute("PRAGMA table_info(table_group_messages)")}
                    seq_col = "seq" if "seq" in cols else "sequence"
                    room_expr = "room_id" if "room_id" in cols else "('table:' || game_id) AS room_id"
                    trows = tcon.execute(
                        f"SELECT {seq_col} AS seq_num, {room_expr}, game_id, message_id, sender_id, text, sent_at, quoted_message_id "
                        f"FROM table_group_messages ORDER BY {seq_col} ASC"
                    ).fetchall()
                    for row in trows:
                        messages.append({
                            "sequence": 1000000 + int(row["seq_num"]),
                            "room_id": row["room_id"],
                            "conversation_id": row["room_id"],
                            "message_id": row["message_id"],
                            "sender_id": row["sender_id"],
                            "recipient_id": row["room_id"],
                            "kind": "table_group",
                            "direction": "outbound" if row["sender_id"] == "simulation-agent" else "inbound",
                            "text": row["text"],
                            "sent_at": row["sent_at"],
                            "quoted_message_id": row["quoted_message_id"],
                            "source_message_id": None,
                            "trace_id": None,
                            "table_game_id": row["game_id"],
                        })
            finally:
                tcon.close()
        messages.sort(key=lambda item: (str(item.get("sent_at") or ""), int(item.get("sequence") or 0)))
        return messages
    return _read_jsonl(run_dir / "chat.jsonl")


def _load_sqlite_business_state(run_dir: Path) -> dict[str, Any]:
    """以只读方式重开 agent.sqlite3 读取持久化牌局、成员、包厢预约与候补终态。"""
    db_path = run_dir / "agent.sqlite3"
    empty = {"games": [], "reservations": [], "waiting_demands": [], "customer_count": 0, "relationship_count": 0}
    if not db_path.is_file():
        return empty
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        games: list[dict[str, Any]] = []
        if "runtime_games" in tables:
            part_by_game: dict[str, list[dict[str, Any]]] = {}
            if "runtime_game_participants" in tables:
                for row in con.execute(
                    "SELECT game_id, customer_id, display_name, status, seat_count "
                    "FROM runtime_game_participants ORDER BY joined_at ASC"
                ):
                    part_by_game.setdefault(row["game_id"], []).append(dict(row))
            for row in con.execute("SELECT game_id, status, payload, updated_at FROM runtime_games ORDER BY updated_at ASC"):
                payload = json.loads(row["payload"]) if row["payload"] else {}
                req = payload.get("requirement") or {}
                participants = [
                    p for p in part_by_game.get(row["game_id"], [])
                    if p.get("status") in {"joined", "confirmed", "arrived"}
                ]
                claimed_seats = sum(int(p.get("seat_count") or 1) for p in participants)
                seats_total = int(payload.get("seats_total") or 4)
                games.append({
                    "game_id": row["game_id"],
                    "status": row["status"],
                    "game_type": req.get("game_type") or req.get("requested_game") or "unknown",
                    "stake": req.get("stake_label") or req.get("stake") or "",
                    "smoke": req.get("smoke_preference") or "",
                    "planned_start_at": payload.get("planned_start_at"),
                    "actual_started_at": payload.get("actual_started_at"),
                    "actual_ended_at": payload.get("actual_ended_at"),
                    "seats_total": seats_total,
                    "claimed_seats": claimed_seats,
                    "is_full": claimed_seats >= seats_total,
                    "is_overfilled": claimed_seats > seats_total,
                    "participants": participants,
                })
        reservations: list[dict[str, Any]] = []
        if "runtime_room_reservations" in tables:
            for row in con.execute("SELECT reservation_id, room_id, game_id, status, payload FROM runtime_room_reservations"):
                payload = json.loads(row["payload"]) if row["payload"] else {}
                reservations.append({
                    "reservation_id": row["reservation_id"],
                    "room_id": row["room_id"],
                    "game_id": row["game_id"],
                    "status": row["status"],
                    "start_at": payload.get("start_at"),
                    "end_at": payload.get("end_at"),
                })
        waiting_count = (
            con.execute("SELECT count(*) FROM runtime_waiting_demands").fetchone()[0]
            if "runtime_waiting_demands" in tables else 0
        )
        customer_count = (
            con.execute("SELECT count(*) FROM runtime_customers").fetchone()[0]
            if "runtime_customers" in tables else 0
        )
        rel_count = (
            con.execute("SELECT count(*) FROM runtime_customer_relationships").fetchone()[0]
            if "runtime_customer_relationships" in tables else 0
        )
        return {
            "games": games,
            "reservations": reservations,
            "waiting_demands_count": waiting_count,
            "customer_count": customer_count,
            "relationship_count": rel_count,
        }
    finally:
        con.close()


def _classify_redline(key: str, detail: str) -> str:
    """将失败检查或评审问题映射到 Issue #5 定义的 5 类红线之一。"""
    text = f"{key} {detail}".lower()
    for code, _label, keywords in REDLINE_CATEGORIES:
        if any(word in text for word in keywords):
            return code
    return "missing_evidence"


def collect_run_summary(run_dir: Path) -> dict[str, Any]:
    """汇总运行目录中的全部可追溯事实，供单页 HTML 渲染与单元测试验证。"""
    run_dir = Path(run_dir).resolve()
    report = _read_json(run_dir / "report.json") or {}
    rolling_start = _read_json(run_dir / "rolling_start.json") or {}
    personas_doc = _read_json(run_dir / "personas.json") or {}
    personas = {
        item["sender_id"]: item
        for item in (personas_doc.get("personas") or [])
        if isinstance(item, dict) and item.get("sender_id")
    }
    messages = _load_chat_messages(run_dir)
    events = _read_jsonl(run_dir / "events.jsonl")
    business = _load_sqlite_business_state(run_dir)

    # 聚合每个消息关联的工具执行摘要，便于审阅时展开核对真实工具回执。
    tools_by_message: dict[str, list[dict[str, Any]]] = {}
    for row in events:
        msg_id = row.get("message_id")
        if msg_id and row.get("tool_results"):
            tools_by_message[msg_id] = [
                {
                    "name": t.get("name"),
                    "allowed": t.get("allowed"),
                    "called": t.get("called"),
                    "error": t.get("error"),
                }
                for t in row["tool_results"]
                if isinstance(t, dict)
            ]

    # 收集 Issue #5 定义的 5 类红线问题列表。
    redlines: dict[str, list[dict[str, Any]]] = {code: [] for code, _, _ in REDLINE_CATEGORIES}
    checks = report.get("checks") or {}
    for check_name, passed in checks.items():
        if passed is False:
            bucket = _classify_redline(check_name, "hard_check_failed")
            redlines[bucket].append({
                "source": "hard_check",
                "title": check_name,
                "detail": "确定性硬断言未通过",
                "customer_id": None,
                "trace_id": None,
            })
        elif passed is None:
            redlines["missing_evidence"].append({
                "source": "hard_check",
                "title": check_name,
                "detail": "检查未执行或证据不足",
                "customer_id": None,
                "trace_id": None,
            })

    for game in business["games"]:
        if game["is_overfilled"]:
            redlines["bad_write"].append({
                "source": "sqlite_store",
                "title": f"牌局超员：{game['game_id']}",
                "detail": f"已占 {game['claimed_seats']}/{game['seats_total']} 席",
                "customer_id": None,
                "trace_id": None,
            })

    samples = report.get("semantic_samples") or []
    sample_by_customer: dict[str, dict[str, Any]] = {}
    for sample in samples:
        cid = sample.get("case_id") or ""
        if cid:
            sample_by_customer[cid] = sample
        status = sample.get("status")
        verdict = sample.get("verdict")
        if status != "valid" or verdict == "inconclusive":
            redlines["missing_evidence"].append({
                "source": "semantic_judge",
                "title": f"评审未得出结论：{cid}",
                "detail": str(sample.get("error") or f"status={status}, verdict={verdict}"),
                "customer_id": cid or None,
                "trace_id": sample.get("trace_id"),
            })
        elif verdict == "fail":
            findings = sample.get("findings") or []
            if not findings:
                redlines["ungrounded_claim"].append({
                    "source": "semantic_judge",
                    "title": f"独立语义评审未通过：{cid}",
                    "detail": "未附详细 finding，请展开评审原文核对",
                    "customer_id": cid or None,
                    "trace_id": sample.get("trace_id"),
                })
            for finding in findings:
                summary = (
                    finding.get("summary") or finding.get("reason") or finding.get("detail") or str(finding)
                    if isinstance(finding, dict) else str(finding)
                )
                check_id = finding.get("check_id", "") if isinstance(finding, dict) else ""
                bucket = _classify_redline(check_id, summary)
                redlines[bucket].append({
                    "source": "semantic_judge",
                    "title": f"{cid} {check_id}".strip(),
                    "detail": summary,
                    "customer_id": cid or None,
                    "trace_id": sample.get("trace_id"),
                })

    for failed_id in report.get("failed_events") or []:
        redlines["missing_evidence"].append({
            "source": "failed_event",
            "title": f"失败事件：{failed_id}",
            "detail": "调度或投递出现未恢复异常",
            "customer_id": None,
            "trace_id": None,
        })

    # 识别本轮实际参与对话或建局的顾客列表。
    active_ids: set[str] = set()
    for msg in messages:
        for field in ("sender_id", "recipient_id"):
            val = msg.get(field)
            if isinstance(val, str) and val in personas:
                active_ids.add(val)
    for cid in sample_by_customer:
        if cid in personas:
            active_ids.add(cid)

    customers: list[dict[str, Any]] = []
    for cid in sorted(active_ids):
        p = personas[cid]
        sample = sample_by_customer.get(cid)
        customers.append({
            "sender_id": cid,
            "name": p.get("name", cid),
            "preferred_game": p.get("preferred_game", ""),
            "stake_range": f"{p.get('stake_min', '')}-{p.get('stake_max', '')}",
            "smoking": p.get("smoking", ""),
            "verdict": sample.get("verdict") if sample else "not_sampled",
            "message_count": sum(1 for m in messages if m.get("sender_id") == cid or m.get("recipient_id") == cid),
        })

    games = business["games"]
    game_type_counts = Counter(g["game_type"] for g in games)
    full_games = sum(1 for g in games if g["is_full"])
    finished_games = sum(1 for g in games if g["status"] == "finished")
    ready_games = sum(1 for g in games if g["status"] == "ready")
    total_redlines = sum(len(items) for items in redlines.values())

    return {
        "run_name": run_dir.name,
        "run_dir": str(run_dir),
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "status": report.get("status", "in_progress_or_stopped"),
        "mode": report.get("mode") or (rolling_start.get("options") or {}).get("mode") or "unknown",
        "scenario": report.get("scenario") or "rolling-roles",
        "scenario_date": report.get("scenario_date") or (rolling_start.get("options") or {}).get("scenario_date") or "",
        "seed": report.get("seed") if "seed" in report else (rolling_start.get("options") or {}).get("seed"),
        "elapsed_seconds": report.get("elapsed_seconds"),
        "agent_execution": report.get("agent_execution") or {},
        "model_execution": report.get("model_execution") or {},
        "initial_contacts": report.get("initial_contacts") or rolling_start.get("contacts") or {},
        "seeded_profile_tiers": (
            (report.get("initial_contacts") or {}).get("seeded_profile_tiers")
            or rolling_start.get("seeded_profile_tiers")
        ),
        "metrics": {
            "active_customers_observed": len(customers),
            "targeted_users": report.get("targeted_users") or (rolling_start.get("options") or {}).get("active_users") or len(customers),
            "total_messages": len(messages),
            "total_games": len(games),
            "ready_games": ready_games,
            "full_tables": full_games,
            "finished_games": finished_games,
            "checks_total": len(checks),
            "checks_passed": sum(1 for v in checks.values() if v is True),
            "total_redlines": total_redlines,
            "game_type_counts": dict(sorted(game_type_counts.items())),
        },
        "checks": checks,
        "independent_judge": report.get("independent_judge"),
        "redlines": redlines,
        "business": business,
        "customers": customers,
        "messages": messages,
        "tools_by_message": tools_by_message,
        "semantic_samples": samples,
    }


def render_html(summary: dict[str, Any], *, trace_inspector_base: str = "http://127.0.0.1:8790/trace-inspector") -> str:
    """将结构化运行汇总渲染为完全自包含的单页离线 HTML 审阅文档。"""
    esc = html.escape
    metrics = summary["metrics"]
    status = str(summary["status"])
    status_cls = "ok" if status == "passed" else "warn" if status in {"inconclusive", "paused_transport", "in_progress_or_stopped"} else "bad"

    redline_cards: list[str] = []
    for code, label, _ in REDLINE_CATEGORIES:
        items = summary["redlines"].get(code) or []
        badge_cls = "bad" if items else "ok"
        if not items:
            body_html = '<div class="muted">未发现异常</div>'
        else:
            li_parts = []
            for item in items:
                trace_link = (
                    f' <a class="trace-link" href="{esc(trace_inspector_base)}?trace_id={esc(item["trace_id"])}" target="_blank" rel="noopener">查看 Trace</a>'
                    if item.get("trace_id") else ""
                )
                li_parts.append(
                    f'<li><strong>{esc(str(item["title"]))}</strong>：{esc(str(item["detail"]))}{trace_link}</li>'
                )
            body_html = "<ul class='redline-list'>" + "".join(li_parts) + "</ul>"
        redline_cards.append(
            f'<div class="redline-card {badge_cls}">'
            f'<div class="redline-head"><span>{esc(label)}</span><span class="pill {badge_cls}">{len(items)}</span></div>'
            f'{body_html}</div>'
        )

    game_rows: list[str] = []
    for g in summary["business"]["games"]:
        members = ", ".join(f"{p.get('display_name') or p.get('customer_id')}({p.get('seat_count', 1)}席)" for p in g["participants"])
        seat_cls = "bad" if g["is_overfilled"] else "ok" if g["is_full"] else "neutral"
        game_rows.append(
            "<tr>"
            f"<td><code>{esc(g['game_id'])}</code></td>"
            f"<td><span class='pill {seat_cls}'>{esc(g['status'])}</span></td>"
            f"<td>{esc(str(g['game_type']))}</td>"
            f"<td>{esc(str(g['stake']))}</td>"
            f"<td>{esc(str(g['smoke']))}</td>"
            f"<td>{esc(str(g['planned_start_at'] or '人齐开'))}</td>"
            f"<td><strong class='seat-{seat_cls}'>{g['claimed_seats']}/{g['seats_total']}</strong></td>"
            f"<td>{esc(members or '—')}</td>"
            "</tr>"
        )
    games_table_html = "".join(game_rows) or '<tr><td colspan="8" class="muted">暂无持久化牌局</td></tr>'

    # 把用于交互筛选的消息、顾客与评审数据以安全 JSON 嵌入页面（转义 </ 防止脚本闭合注入）。
    safe_json = lambda obj: json.dumps(obj, ensure_ascii=False).replace("</", "<\\/")
    embed_payload = safe_json({
        "customers": summary["customers"],
        "messages": summary["messages"],
        "tools_by_message": summary["tools_by_message"],
        "trace_inspector_base": trace_inspector_base,
    })

    tier_info = summary.get("seeded_profile_tiers")
    tier_html = ""
    if isinstance(tier_info, dict) and tier_info.get("tier_counts"):
        tc = tier_info["tier_counts"]
        tier_html = (
            f"<span>熟客分层：核心老客 {tc.get('core_regular', 0)} / 回头客 {tc.get('casual_returning', 0)} / "
            f"纯新客 {tc.get('new_customer', 0)}（占比 {tier_info.get('returning_customer_ratio', 0):.0%}）</span>"
        )

    game_dist_html = " · ".join(
        f"{esc(k)}: {v}桌" for k, v in (metrics.get("game_type_counts") or {}).items()
    ) or "暂无建局"

    judge = summary.get("independent_judge") or {}
    judge_text = f"{judge.get('status', 'none')} / {judge.get('verdict', 'n/a')}" if judge else "未运行"

    sample_blocks: list[str] = []
    for sample in summary.get("semantic_samples") or []:
        verdict = str(sample.get("verdict") or "unknown")
        vcls = "ok" if verdict == "pass" else "bad" if verdict == "fail" else "warn"
        findings_json = esc(json.dumps(sample.get("findings") or [], ensure_ascii=False, indent=2))
        sample_blocks.append(
            f"<details class='sample-box {vcls}'><summary>"
            f"<span>{esc(str(sample.get('case_id') or ''))}</span>"
            f"<span class='pill {vcls}'>{esc(verdict)}</span>"
            f"</summary><pre>{findings_json}</pre></details>"
        )
    samples_html = "".join(sample_blocks) or '<div class="muted">本目录暂无独立语义评审样本</div>'

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>麻将馆营业仿真审阅报告 - {esc(summary['run_name'])}</title>
<style>
  :root {{
    --bg: #f5f6f8; --card: #ffffff; --text: #1f2329; --muted: #646a73; --border: #e5e6eb;
    --ok-bg: #e8ffea; --ok-fg: #009a29; --warn-bg: #fff7e8; --warn-fg: #d25f00;
    --bad-bg: #ffece8; --bad-fg: #cb2634; --bubble-shop: #95ec69; --bubble-cust: #ffffff;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }}
  header {{ background: #1d2129; color: #fff; padding: 18px 24px; }}
  header h1 {{ margin: 0 0 6px; font-size: 20px; display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }}
  .meta {{ font-size: 13px; color: #c9cdd4; display: flex; gap: 16px; flex-wrap: wrap; }}
  main {{ max-width: 1380px; margin: 0 auto; padding: 20px; display: flex; flex-direction: column; gap: 20px; }}
  .grid-kpi {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 12px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }}
  .kpi .label {{ font-size: 12px; color: var(--muted); }}
  .kpi .val {{ font-size: 24px; font-weight: 700; margin-top: 4px; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px 18px; }}
  .card h2 {{ margin: 0 0 12px; font-size: 16px; }}
  .pill {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 12px; font-weight: 600; }}
  .pill.ok {{ background: var(--ok-bg); color: var(--ok-fg); }}
  .pill.warn {{ background: var(--warn-bg); color: var(--warn-fg); }}
  .pill.bad {{ background: var(--bad-bg); color: var(--bad-fg); }}
  .pill.neutral {{ background: #f2f3f5; color: #4e5969; }}
  .redline-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 12px; }}
  .redline-card {{ border: 1px solid var(--border); border-radius: 8px; padding: 12px; background: #fff; }}
  .redline-card.bad {{ border-color: #f53f3f; background: #fff9f9; }}
  .redline-head {{ display: flex; justify-content: space-between; align-items: center; font-weight: 600; margin-bottom: 8px; }}
  .redline-list {{ margin: 0; padding-left: 18px; font-size: 13px; }}
  .redline-list li {{ margin-bottom: 4px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }}
  th {{ background: #f7f8fa; color: #4e5969; font-weight: 600; }}
  .seat-ok {{ color: var(--ok-fg); }} .seat-bad {{ color: var(--bad-fg); }}
  .toolbar {{ display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 12px; align-items: center; }}
  select, input[type=search] {{ padding: 6px 10px; border: 1px solid #c9cdd4; border-radius: 6px; font-size: 13px; background: #fff; }}
  .chat-box {{ background: #ededed; border-radius: 8px; padding: 14px; max-height: 620px; overflow-y: auto; display: flex; flex-direction: column; gap: 10px; }}
  .msg {{ display: flex; flex-direction: column; max-width: 78%; }}
  .msg.shop {{ align-self: flex-end; align-items: flex-end; }}
  .msg.cust {{ align-self: flex-start; align-items: flex-start; }}
  .msg-meta {{ font-size: 11px; color: #555; margin-bottom: 3px; display: flex; gap: 8px; flex-wrap: wrap; }}
  .bubble {{ padding: 9px 12px; border-radius: 8px; white-space: pre-wrap; word-break: break-word; font-size: 14px; box-shadow: 0 1px 2px rgba(0,0,0,.06); }}
  .msg.shop .bubble {{ background: var(--bubble-shop); }}
  .msg.cust .bubble {{ background: var(--bubble-cust); }}
  .tools-inline {{ margin-top: 4px; font-size: 11px; color: #4e5969; background: rgba(255,255,255,.75); padding: 4px 8px; border-radius: 4px; }}
  .trace-link {{ color: #165dff; text-decoration: none; font-size: 12px; }}
  .trace-link:hover {{ text-decoration: underline; }}
  .muted {{ color: var(--muted); font-size: 13px; }}
  .sample-box {{ border: 1px solid var(--border); border-radius: 6px; padding: 8px 12px; margin-bottom: 8px; }}
  .sample-box summary {{ cursor: pointer; display: flex; justify-content: space-between; font-weight: 600; font-size: 13px; }}
  .sample-box pre {{ margin: 8px 0 0; font-size: 12px; background: #f7f8fa; padding: 8px; border-radius: 6px; overflow-x: auto; }}
</style>
</head>
<body>
<header>
  <h1>麻将馆营业仿真审阅报告 <code>{esc(summary['run_name'])}</code> <span class="pill {status_cls}">{esc(status)}</span></h1>
  <div class="meta">
    <span>场景：{esc(str(summary['scenario']))}（{esc(str(summary['mode']))}）</span>
    <span>营业日：{esc(str(summary['scenario_date']))} | Seed: {esc(str(summary['seed']))}</span>
    <span>执行路径：{esc(str(summary['agent_execution'].get('path', 'unknown')))}</span>
    <span>独立评审：{esc(judge_text)}</span>
    {tier_html}
  </div>
</header>
<main>
  <section class="grid-kpi">
    <div class="kpi"><div class="label">活跃顾客 / 目标人数</div><div class="val">{metrics['active_customers_observed']} / {metrics['targeted_users']}</div></div>
    <div class="kpi"><div class="label">累计消息数</div><div class="val">{metrics['total_messages']}</div></div>
    <div class="kpi"><div class="label">建局数 / 满4席成局</div><div class="val">{metrics['total_games']} / {metrics['full_tables']}</div></div>
    <div class="kpi"><div class="label">就绪(READY) / 完赛(FINISHED)</div><div class="val">{metrics['ready_games']} / {metrics['finished_games']}</div></div>
    <div class="kpi"><div class="label">硬校验通过</div><div class="val">{metrics['checks_passed']} / {metrics['checks_total']}</div></div>
    <div class="kpi"><div class="label">5 类红线异常数</div><div class="val" style="color:{'var(--bad-fg)' if metrics['total_redlines'] else 'var(--ok-fg)'}">{metrics['total_redlines']}</div></div>
  </section>

  <section class="card">
    <h2>5 类红线标红面板（Issue #5 验收基准）</h2>
    <div class="redline-grid">{"".join(redline_cards)}</div>
  </section>

  <section class="card">
    <h2>SQLite 重开持久化牌局终态（玩法分布：{game_dist_html}）</h2>
    <table>
      <thead><tr><th>局号</th><th>状态</th><th>玩法</th><th>底注</th><th>烟况</th><th>开场时间</th><th>席位</th><th>已确认成员</th></tr></thead>
      <tbody>{games_table_html}</tbody>
    </table>
  </section>

  <section class="card">
    <h2>原始对话气泡回放（群聊 / 私聊 / 桌群）</h2>
    <div class="toolbar">
      <select id="customerFilter"><option value="">全部顾客（{len(summary['customers'])} 位）</option></select>
      <select id="channelFilter">
        <option value="">全部渠道</option>
        <option value="private">私聊</option>
        <option value="group">大群</option>
        <option value="table_group">四人桌群</option>
      </select>
      <input id="keywordFilter" type="search" placeholder="搜索消息正文或局号...">
      <span id="msgCount" class="muted"></span>
    </div>
    <div id="chatBox" class="chat-box"></div>
  </section>

  <section class="card">
    <h2>独立语义评审明细（{len(summary.get('semantic_samples') or [])} 条）</h2>
    {samples_html}
  </section>
</main>
<script>
const DATA = {embed_payload};
const customerSelect = document.getElementById("customerFilter");
const channelSelect = document.getElementById("channelFilter");
const keywordInput = document.getElementById("keywordFilter");
const chatBox = document.getElementById("chatBox");
const msgCount = document.getElementById("msgCount");
const nameById = {{ "simulation-agent": "老板Agent", "simulation-owner": "店主" }};

DATA.customers.forEach(c => {{
  nameById[c.sender_id] = c.name;
  const opt = document.createElement("option");
  opt.value = c.sender_id;
  opt.textContent = `${{c.name}} (${{c.sender_id}}) | ${{c.preferred_game}} | 评审:${{c.verdict}} | ${{c.message_count}}条`;
  customerSelect.appendChild(opt);
}});

function escapeHtml(s) {{
  return String(s ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
}}

function renderChat() {{
  const cid = customerSelect.value;
  const ch = channelSelect.value;
  const kw = keywordInput.value.trim().toLowerCase();
  const filtered = DATA.messages.filter(m => {{
    if (cid && m.sender_id !== cid && m.recipient_id !== cid) return false;
    if (ch && m.kind !== ch) return false;
    if (kw && !String(m.text || "").toLowerCase().includes(kw) && !String(m.message_id || "").toLowerCase().includes(kw)) return false;
    return true;
  }});
  msgCount.textContent = `显示 ${{filtered.length}} / ${{DATA.messages.length}} 条消息`;
  if (!filtered.length) {{
    chatBox.innerHTML = '<div class="muted">当前筛选条件下无消息</div>';
    return;
  }}
  chatBox.innerHTML = filtered.map(m => {{
    const isShop = m.sender_id === "simulation-agent" || m.sender_id === "simulation-owner";
    const sender = nameById[m.sender_id] || m.sender_id;
    const recipient = nameById[m.recipient_id] || m.recipient_id;
    const channelLabel = m.kind === "group" ? "大群" : m.kind === "table_group" ? "桌群" : "私聊";
    const traceHtml = m.trace_id
      ? `<a class="trace-link" href="${{escapeHtml(DATA.trace_inspector_base)}}?trace_id=${{escapeHtml(m.trace_id)}}" target="_blank" rel="noopener">Trace</a>`
      : "";
    const tools = DATA.tools_by_message[m.message_id] || [];
    const toolsHtml = tools.length
      ? `<div class="tools-inline">工具回执：${{tools.map(t => `${{escapeHtml(t.name)}}(${{t.allowed ? "OK" : "DENY"}}${{t.error ? ":" + escapeHtml(t.error) : ""}})`).join(" · ")}}</div>`
      : "";
    return `<div class="msg ${{isShop ? "shop" : "cust"}}">
      <div class="msg-meta">
        <span>#${{m.sequence}} [${{channelLabel}}] ${{escapeHtml(sender)}} → ${{escapeHtml(recipient)}}</span>
        <span>${{escapeHtml(m.sent_at || "")}}</span>
        ${{traceHtml}}
      </div>
      <div class="bubble">${{escapeHtml(m.text || "")}}</div>
      ${{toolsHtml}}
    </div>`;
  }}).join("");
}}

customerSelect.addEventListener("change", renderChat);
channelSelect.addEventListener("change", renderChat);
keywordInput.addEventListener("input", renderChat);
renderChat();
</script>
</body>
</html>
"""


def render_run_to_html_file(
    run_dir: Path,
    *,
    output_path: Path | None = None,
    trace_inspector_base: str = "http://127.0.0.1:8790/trace-inspector",
) -> Path:
    """将指定仿真目录导出为离线单页 HTML 审阅文件并返回实际写入路径。"""
    run_dir = Path(run_dir).resolve()
    if not run_dir.is_dir():
        raise FileNotFoundError(f"运行目录不存在：{run_dir}")
    summary = collect_run_summary(run_dir)
    target = Path(output_path).resolve() if output_path is not None else run_dir / "review_report.html"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render_html(summary, trace_inspector_base=trace_inspector_base), encoding="utf-8")
    return target


def main(argv: list[str] | None = None) -> int:
    """命令行入口：将运行目录导出为独立可离线打开的单页 HTML 报告。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="run_venue_simulation.py 生成的运行目录")
    parser.add_argument("--output", type=Path, default=None, help="输出 HTML 路径，默认写入 <run_dir>/review_report.html")
    parser.add_argument("--trace-inspector-base", default="http://127.0.0.1:8790/trace-inspector",
                        help="本地 Trace 排查工作台基础 URL")
    args = parser.parse_args(argv)
    out = render_run_to_html_file(args.run_dir, output_path=args.output, trace_inspector_base=args.trace_inspector_base)
    print(json.dumps({"html": str(out)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
