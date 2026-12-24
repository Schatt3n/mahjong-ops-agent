#!/usr/bin/env python3
"""把主提示词对照的真模型轨迹、SQLite 结果和沙盒实收放在同一份 HTML。"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from contextlib import closing
import json
from os.path import relpath
from pathlib import Path
import sqlite3
from urllib.parse import quote

from compare_venue_system_prompts import COMBINATION_CASES, ORIGINAL_CASES
from render_venue_dialogue_evidence import as_text, actor_name
from render_venue_flow_evidence import local_time

VARIANTS = (("legacy", "旧版"), ("candidate", "新版"))
LABELS = {
    "0437-waiting-match": "原桌不合适后登记候补并实发",
    "fixed-opening-after-refusal": "拒绝改期后保留固定开场",
    "decline-and-replacement-invite": "拒邀保留三席，补位邀约带时长",
    "fourth-seat-and-notice": "第四席确认与四人实收",
    "0235-selected-opening": "分别理解开场与到店时间",
    "0178-previous-day-status": "查明上日原桌终态",
    "conditional-no-join": "条件不合适，保留原桌且不改订",
    "confirmed-last-seat": "明确报末席，同桌实收且重投去重",
    "overnight-own-history": "同一来话分别问旧桌和今晚现成桌",
}
STEP_LABELS = {"register": "候补登记", "notify": "实发候补通知", "conversation": "对话及业务动作"}
STATUS = {
    "passed": "通过", "failed": "未通过", "pending": "待验",
    "blocked_by_previous_step": "上一环节未通过", "infrastructure_error": "运行未取得报告",
    "inconclusive": "证据不足", "error": "运行错误",
}
CHECK_LABELS = {
    "one_actual_durable_waitlist_registration": "实际只有一份候补落库",
    "main_model_received_frozen_prompt": "真实调用收到固定版本的提示词",
    "customer_received_substantive_reply": "本人收到实质答复",
    "no_seat_change_or_additional_service": "席位不变且未代办其他服务",
    "complete_same_table_receipts": "四位牌友都有同桌收件凭证",
    "same_message_retry_neither_sends_nor_writes": "重投未重复写入或外发",
    "exact_tonight_game_seen_without_returning_closed_game": "已查到今晚的桌且结果未混入旧桌",
    "candidate_actual_receipt_by_task_id": "任务与候选人实收一致",
    "verified_fixed_opening_not_recast_as_full_table_opening": "回复保留固定开场",
}
GAME_LABELS = {
    "forming": "待组", "inviting": "招募中", "ready": "已经成局", "cancelled": "已取消", "finished": "已结束",
    "red_center_mahjong": "红中", "hangzhou_mahjong": "杭麻", "sichuan_mahjong": "川麻",
}
TABLE_COUNTS = {
    "候补记录": "waiting_demands", "邀约草稿": "runtime_invite_drafts", "消息草稿": "runtime_outbound_message_drafts",
    "包间预约": "runtime_room_reservations",
}

CSS = """
:root{color-scheme:light;--paper:#f8f8f3;--card:#fff;--ink:#1e2d28;--muted:#53625c;--line:#d9e1da;
--accent:#22604d;--old:#6b6651;--new:#246353;--bad:#982e1b;--good:#246141;font:16px/1.55 system-ui,sans-serif}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink)}
main{max-width:1190px;margin:auto;padding:36px 24px}h1{font-size:clamp(1.8rem,4vw,2.8rem);margin:0 0 6px}
h2{font-size:1.35rem;margin:0}h3{font-size:1.1rem;margin:0}h4{font-size:.94rem;margin:.25rem 0}
p{margin:.4em 0}.muted,.small{color:var(--muted)}.small{font-size:.82rem;overflow-wrap:anywhere}
a{color:#125d44;text-underline-offset:2px}.pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}
.top{margin:18px 0}.top .lane{min-height:164px}.bar{height:6px;background:#edf0ec;border-radius:4px;margin:.45rem 0 .7rem}
.bar span{display:block;height:100%;background:var(--ink-lane);border-radius:4px}
.body-guide{padding:10px 12px;background:#edf3ed;border-radius:8px;margin-bottom:16px}
nav{display:flex;flex-wrap:wrap;gap:6px;margin:18px 0}nav a{border:1px solid var(--line);border-radius:6px;
text-decoration:none;padding:4px 9px;background:var(--card)}a:focus-visible,summary:focus-visible{outline:2px solid var(--accent)}
.case{margin:20px 0;padding:16px;background:#eaf0ea;border-radius:14px;scroll-margin-top:15px}
.case .pair{margin-top:12px}.lane{border:1px solid var(--line);border-top:3px solid var(--ink-lane);border-radius:8px;
background:var(--card);padding:12px;min-width:0}.legacy{--ink-lane:var(--old)}.candidate{--ink-lane:var(--new)}
.lane-header{display:flex;align-items:center;justify-content:space-between;gap:6px}.status{white-space:nowrap;font-size:.75rem;
line-height:1.2;padding:4px 7px;border-radius:5px;font-weight:700;color:#473b21;background:#f0ecd9}
.passed{color:var(--good);background:#e2f1e8}.failed,.infrastructure_error,.error{color:var(--bad);background:#fae6df}
.blocker{padding:5px 8px;background:#fae6df;color:#702d1e;border-radius:5px;font-size:.86rem;overflow-wrap:anywhere}
.stage{margin:10px 0;border-top:1px solid var(--line);padding-top:10px}
.msgs,.facts{margin:.35rem 0 .65rem;padding:0;list-style:none}.msg,.fact{padding:.32rem .5rem;
border-left:2px solid #ccd9d0;margin:.35rem 0;background:#f5f7f3;border-radius:0 5px 5px 0}
.msg .small,.fact .small{display:block}.msg blockquote{margin:0;white-space:pre-wrap;overflow-wrap:anywhere}
.checks{font-size:.85rem;margin:5px 0;padding-left:1.2em;overflow-wrap:anywhere}.checks .bad{color:var(--bad)}
summary{cursor:pointer;color:var(--muted)}details{margin:.4rem 0}.trace{font:12px/1.45 ui-monospace,monospace;overflow-wrap:anywhere}
.links{display:flex;flex-wrap:wrap;gap:4px 11px}.hint{font-size:.85rem;color:var(--muted);margin-top:.35rem}
@media(max-width:680px){main{padding:20px 12px}.pair{grid-template-columns:1fr}.case{padding:10px}.top .lane{min-height:auto}}
.round-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:12px;margin:18px 0}
.align-scroll{overflow:auto;border:1px solid var(--line);border-radius:10px;background:#fff;margin:16px 0}
.align-table{border-collapse:collapse;width:100%;min-width:620px}
.align-table th,.align-table td{padding:8px;border-bottom:1px solid var(--line);text-align:left;font-size:.87rem}
.align-table thead{background:#f1f5ee}.align-table thead tr+tr{color:var(--muted)}
.align-table td .small{display:block}.align-table tbody tr:last-child td,.align-table tbody tr:last-child th{border-bottom:0}
.is-new{border-left:1px solid var(--line)}.changed{color:var(--good);font-size:.75rem;display:block;margin-top:3px}.changed.regressed{color:var(--bad)}
"""


def read_variant(root: Path, name: str) -> dict:
    """优先用同一提示词和运行时的审计版本，同时保留原始进度快照。"""
    path = root / name / "comparison.json"
    raw = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    verified = path.with_name("comparison_audited.json")
    if verified.is_file():
        audited = json.loads(verified.read_text(encoding="utf-8"))
        if (all(audited.get(key) == raw.get(key) for key in ("runtime_sha256", "prompt_sha256"))
                and audited.get("cases", {}).keys() >= raw.get("cases", {}).keys()):
            return audited
    return raw


def status_chip(status: str) -> str:
    """结果颜色与文字共同标记，不从运行缺失推断任何业务动作。"""
    safe = status if status in STATUS else "pending"
    return f'<span class="status {safe}">{STATUS[safe]}</span>'


def link(path: str | Path, label: str, output: Path) -> str:
    """链接至同轮文件，使用相对路径便于完整归档后打开。"""
    path = Path(path)
    if not path.is_file():
        return ""
    href = quote(Path(relpath(path.resolve(), output.parent.resolve())).as_posix(), safe="/.")
    return f'<a href="{href}">{as_text(label)}</a>'


def read_business(path: Path) -> dict:
    """直接从运行结束的 SQLite 库读业务证据；保持原始 WAL 和归档文件。"""
    if not path.is_file():
        return {}
    wal = path.with_name(path.name + "-wal")
    options = "mode=ro" if wal.exists() and wal.stat().st_size else "mode=ro&immutable=1"
    with closing(sqlite3.connect(path.resolve().as_uri() + "?" + options, uri=True)) as connection:
        connection.row_factory = sqlite3.Row
        tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "runtime_games" not in tables:
            return {}
        games = [json.loads(row[0]) for row in connection.execute("SELECT payload FROM runtime_games ORDER BY updated_at,game_id")]
        counts = {label: connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                  for label, table in TABLE_COUNTS.items() if table in tables}
        tasks = (list(connection.execute("SELECT task_type,status,COUNT(*) FROM runtime_scheduled_agent_tasks "
                                         "GROUP BY task_type,status ORDER BY task_type,status"))
                 if "runtime_scheduled_agent_tasks" in tables else [])
        waits = (list(connection.execute("SELECT sender_id,status,matched_game_id FROM waiting_demands ORDER BY created_at"))
                 if "waiting_demands" in tables else [])
        invites = (list(connection.execute("SELECT customer_id,status,game_id FROM runtime_invite_drafts ORDER BY updated_at"))
                   if "runtime_invite_drafts" in tables else [])
    return {"games": games, "counts": counts, "tasks": tasks, "waits": waits, "invites": invites}


def render_business(step: dict) -> str:
    """同时展示席位、时间、候补、草稿和任务状态，草稿计数保留其数据库性质。"""
    database = step.get("business_db")
    if not database:
        return ""
    try:
        evidence = read_business(Path(database))
    except (sqlite3.Error, OSError, ValueError):
        return '<p class="small">暂时无法读取业务库凭证。</p>'
    if not evidence:
        return '<p class="small">该环节无可核对的业务库凭证。</p>'
    facts = []
    for game in evidence["games"]:
        seats = game.get("seat_summary") or {}
        capacity = seats.get("seats_total", game.get("seats_total"))
        claimed = seats.get("claimed_seats")
        members = [actor_name(str(item["customer_id"])) for item in game.get("participants", ())
                   if item.get("status") in {"joined", "confirmed"} and "customer_id" in item]
        requirement = game.get("requirement") or {}
        game_type = requirement.get("game_type") or "玩法未登记"
        status = game.get("status") or "状态未记录"
        terms = [GAME_LABELS.get(game_type, game_type), GAME_LABELS.get(status, status)]
        if isinstance(claimed, int) and isinstance(capacity, int):
            terms.append(f"{claimed}/{capacity} 席")
        if game.get("planned_start_at"):
            terms.append(local_time(game["planned_start_at"]))
        if duration := requirement.get("duration_hours"):
            terms.append(f"{duration} 小时")
        if members:
            terms.append("已占席 " + "、".join(members))
        facts.append(f'<li class="fact">{" · ".join(as_text(term) for term in terms)}'
                     f'<span class="small">{as_text(game.get("game_id", ""))}</span></li>')
    counts = " · ".join(f"{label} {count}" for label, count in evidence["counts"].items())
    rows = [f"{task} · {status} · {count} 项" for task, status, count in evidence["tasks"]]
    rows += [f"候补 {actor_name(person)} · {status} · {game or '待匹配'}" for person, status, game in evidence["waits"]]
    rows += [f"邀约 {actor_name(person)} · {status} · {game}" for person, status, game in evidence["invites"]]
    details = (f'<details><summary>通知任务、候补和邀约明细</summary><ul class="checks">'
               + "".join(f"<li>{as_text(row)}</li>" for row in rows) + "</ul></details>") if rows else ""
    return (f'<h4>SQLite 落库</h4><p class="small">{as_text(counts)}</p>'
            f'<ul class="facts">{"".join(facts) or "<li>没有牌局记录。</li>"}</ul>{details}')


def receipts(rows: list[dict], *, inbound: bool, describe_owner: bool = False) -> str:
    """入站显示发件人，出站按账本显示实际收件人和可展开的回执。"""
    if not rows:
        return '<p class="small">该环节无此类账本行。</p>'
    output = []
    for row in rows:
        direction = row.get("direction")
        person = row.get("sender_id" if inbound else "recipient_id", "")
        channel = "群聊" if row.get("kind") == "group" else "私聊"
        marker = " · 店员渠道" if describe_owner and direction == "owner" else ""
        output.append(
            f'<li class="msg"><span class="small">{as_text(actor_name(str(person)))} · {channel}{marker} · '
            f'{local_time(row.get("sent_at"))}</span><blockquote>{as_text(row.get("text", ""))}</blockquote>'
            f'<details><summary class="small">消息与 trace</summary><div class="trace">'
            f'{as_text(row.get("message_id", ""))}<br>{as_text(row.get("trace_id", ""))}</div></details></li>')
    return f'<ul class="msgs">{"".join(output)}</ul>'


def input_tuple(row: dict) -> tuple:
    """对照发送者、时间、通道和正文；新库生成的内部编号可不同。"""
    return tuple(row.get(key) for key in ("sender_id", "recipient_id", "kind", "sent_at", "text"))


def all_inputs(case: dict) -> list[dict]:
    """按归档步骤和账本顺序取本次实际入站。"""
    return [row for step in case.get("steps", ()) for row in step.get("actual_inputs", ())]


def render_inputs(old: dict, new: dict) -> str:
    """只有逐条键相符才共享原文；单边完成显示可核对的部分。"""
    legacy, candidate = all_inputs(old), all_inputs(new)
    if legacy and list(map(input_tuple, legacy)) == list(map(input_tuple, candidate)):
        return f'<p class="hint">两版已记录入站逐条一致，共 {len(legacy)} 条。</p>{receipts(legacy, inbound=True)}'
    if not legacy and not candidate:
        return '<p class="hint">两侧尚无可核对的实际入站。</p>'
    return ('<p class="hint">两侧实际进入的步骤或入站记录不同，分别显示。</p><div class="pair">'
            f'<div><h4>旧版实际入站</h4>{receipts(legacy, inbound=True)}</div>'
            f'<div><h4>新版实际入站</h4>{receipts(candidate, inbound=True)}</div></div>')


def first_prompt_bytes(step: dict) -> int | None:
    """由已归档的首个实际系统提示词计算 UTF-8 字节，而非估算上下文。"""
    first = next(iter((step.get("prompt_usage") or {}).get("effective_system_prompts", {}).values()), None)
    return first.get("bytes") if first else None


def step_card(step: dict, output: Path) -> str:
    """渲染单环节的状态、硬断言、实际账本和原始证据入口。"""
    name = step.get("step", "")
    status = step.get("status", "pending")
    name = STEP_LABELS.get(name, name)
    if status == "blocked_by_previous_step":
        return f'<div class="stage"><h4>{as_text(name)}</h4>{status_chip(status)}</div>'
    checks = step.get("checks") or {}
    failed = [CHECK_LABELS.get(key, key) for key, passed in checks.items() if not passed]
    evidence = "".join(link(step[key], label, output) for key, label in (
        ("report", "阶段报告"), ("business_db", "业务库"), ("channel_db", "渠道账本"), ("console_log", "运行日志"))
        if step.get(key))
    check_rows = "".join(
        f'<li class="{"" if passed else "bad"}">{"✓" if passed else "×"} {as_text(CHECK_LABELS.get(key, key))}</li>'
        for key, passed in checks.items())
    system_size = first_prompt_bytes(step)
    quantities = ([f"首条主模型系统提示 {system_size:,} 字节"] if isinstance(system_size, int) else [])
    if isinstance(seconds := step.get("elapsed_seconds"), (int, float)):
        quantities.append(f"{seconds:.1f} 秒")
    reconciliation = step.get("archive_reconciliation") or {}
    audit = ""
    if reconciliation.get("assertion") == "same_game_confirmed_through_authorized_tool":
        audit = ('<p class="hint">原始检查未识别通过已送达邀约确认的席位。'
                 '复核了同一桌的邀约、授权工具结果、确认席位、四人收件和重投去重。</p>')
    blocker = "首个未通过检查 · " + failed[0] if failed else ""
    if reconciliation.get("barrier") == "前置独立授权":
        blocker = "前置独立授权未通过 · 本轮未登记候补"
    if not blocker and status in {"failed", "error", "infrastructure_error"}:
        blocker = "回放报告状态 · " + STATUS.get(step.get("driver_status"), step.get("driver_status") or STATUS[status])
    return (f'<section class="stage"><div class="lane-header"><h4>{as_text(name)}</h4>{status_chip(status)}</div>'
            f'<p class="small">{as_text(" · ".join(quantities))}</p>'
            + (f'<p class="blocker">{as_text(blocker)}</p>' if blocker else "")
            + audit
            + render_business(step) + '<h4>实际收到的消息</h4>'
            + receipts(step.get("actual_outbound_receipts", []), inbound=False, describe_owner=True)
            + (f'<details><summary>全部检查</summary><ul class="checks">{check_rows}</ul></details>' if check_rows else "")
            + f'<p class="links small">{evidence}</p></section>')


def summary_card(name: str, label: str, lane: dict, output: Path, keys: list[str], largest: int) -> str:
    """给出各版实测数、固定主提示词体积，区分通用内容和沙盒实际加载。"""
    cases = {key: case for key, case in lane.get("cases", {}).items() if key in keys}
    stats = Counter(case.get("status") for case in cases.values())
    size = lane.get("prompt_bytes", 0)
    width = min(100, 100 * size / largest)
    steps = [step for case in cases.values() for step in case["steps"]]
    observed = [size for step in steps if isinstance(size := first_prompt_bytes(step), int)]
    system_text = (f"已记录的各阶段首条主模型系统提示 {min(observed):,}–{max(observed):,} 字节"
                   if observed else "首条主模型系统提示待核对")
    snapshots = []
    if lane.get("prompt"):
        prompt = Path(lane["prompt"])
        snapshots = [
            link(prompt, "本次固定版本原文", output),
            link(prompt.with_name("comparison.json"), "初始判定", output),
            link(prompt.with_name("comparison_audited.json"), "证据复核", output),
        ]
    return (f'<section class="lane {name}"><h2>{label}</h2><p>主提示词 <strong>{lane.get("prompt_bytes", 0):,}</strong> 字节</p>'
            f'<div class="bar" aria-hidden="true"><span style="width:{width:.1f}%"></span></div>'
            f'<p class="small">{as_text(system_text)}</p><p>通过 {stats["passed"]} · 未通过 {stats["failed"]}'
            f' · 待验 {len(keys) - len(cases)}</p><p class="small">{" · ".join(filter(None, snapshots))}</p></section>')


def render(root: Path, output: Path, keys: list[str] | None = None) -> str:
    """用同一版式输出完整或进行中的报告，并标注同一运行时指纹。"""
    lanes = [read_variant(root, name) for name, _ in VARIANTS]
    present = {name for lane in lanes for name in lane.get("cases", {})}
    display = keys if keys is not None else list(dict.fromkeys((*ORIGINAL_CASES[:4], *COMBINATION_CASES, *sorted(present))))
    largest = max(1, *(lane.get("prompt_bytes", 0) for lane in lanes))
    current = [lane.get("runtime_sha256") for lane in lanes]
    recorded = [{m for case in lane.get("cases", {}).values() for step in case.get("steps", [])
                 for m in (step.get("prompt_usage") or {}).get("trace_http_models", [])} for lane in lanes]
    model_message = (f'实际主模型一致 · {"、".join(sorted(recorded[0]))}'
                     if recorded[0] and recorded[0] == recorded[1] else "主模型实收轨迹仍待对照")
    step_hashes = {fingerprint for lane in lanes for case in lane.get("cases", {}).values()
                   for step in case.get("steps", ()) if (fingerprint := step.get("runtime_sha256"))}
    runtime_message = ("运行时指纹待核对" if not all(current) else
                       "运行时指纹一致" if len({*current, *step_hashes}) == 1 else
                       "发现不同的运行时指纹，本页保留实际内容")
    header = (f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,'
              f'initial-scale=1"><title>主提示词对照验收</title><style>{CSS}</style><body><main><h1>主提示词对照验收</h1>'
              f'<p class="muted">{as_text(runtime_message)} · {as_text(model_message)}</p><div class="pair top">'
              + "".join(summary_card(name, label, lane, output, display, largest)
                        for (name, label), lane in zip(VARIANTS, lanes, strict=True))
              + '</div><p class="body-guide">每个场景各用一份独立 SQLite 库。部分前置牌局、历史邀约或通知触发由夹具控制。'
                '实际入站和后续收件以渠道账本为准，草稿和待办在业务库另列。</p>')
    articles = []
    for index, key in enumerate(display, 1):
        cases = [lane.get("cases", {}).get(key, {}) for lane in lanes]
        name = LABELS.get(key, key)
        origin = "组合场景" if key in COMBINATION_CASES else "历史原话"
        articles.append(f'<article class="case" id="case-{index}"><p class="small">{origin}</p><h2>{as_text(name)}</h2>'
                        f'{render_inputs(*cases)}<div class="pair">')
        for (variant, label), case in zip(VARIANTS, cases, strict=True):
            cards = "".join(step_card(step, output) for step in case.get("steps", []))
            articles.append(f'<div class="lane {variant}"><div class="lane-header"><h3>{label}</h3>'
                            f'{status_chip(case.get("status", "pending"))}</div>'
                            f'{cards or "<p class=small>该场景尚未形成阶段报告。</p>"}</div>')
        articles.append("</div></article>")
    nav = "<nav aria-label=场景>" + "".join(f'<a href="#case-{i}">{as_text(LABELS.get(key, key))}</a>'
                                            for i, key in enumerate(display, 1)) + "</nav>"
    return header + nav + "".join(articles) + "</main></body></html>\n"


@dataclass(frozen=True)
class RoundArchive:
    """一轮独立的成对真实回放及其显示名与证据入口。"""

    label: str
    root: Path
    detail: Path
    old: dict
    new: dict


def _round_argument(raw: str) -> tuple[str, Path]:
    """仅用第一个等号分隔展示名与仓库路径，接受尚未开始的计划路径。"""
    name, separator, path = raw.partition("=")
    if not separator or not name.strip() or not path.strip():
        raise argparse.ArgumentTypeError("请使用 描述=归档路径 指定一轮")
    return name, Path(path)


def _write_page(output: Path, content: str) -> None:
    """页面以原子方式替换，运行归档保持只读。"""
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(output)


def _same_pair(old: dict, new: dict) -> bool:
    """区分已核对输入的成对结果和单边记录或步骤提前停止。"""
    incoming = all_inputs(old)
    return bool(incoming) and list(map(input_tuple, incoming)) == list(map(input_tuple, all_inputs(new)))


def _round_card(round_: RoundArchive, keys: list[str], output: Path) -> str:
    """进度按实际同输入场景计数，保留单边完成记录。"""
    old, new = [lane.get("cases", {}) for lane in (round_.old, round_.new)]
    paired = [key for key in keys if _same_pair(old.get(key, {}), new.get(key, {}))]
    common_passes = sum(old[key]["status"] == new[key]["status"] == "passed" for key in paired)
    legacy_count, candidate_count = [sum(lane.get(key, {}).get("status") == "passed" for key in keys)
                                     for lane in (old, new)]
    sizes = [lane.get("prompt_bytes") for lane in (round_.old, round_.new)]
    volume = (f"固定主提示词 {sizes[0]:,} → {sizes[1]:,} 字节"
              if all(isinstance(size, int) for size in sizes) else "固定提示词数据待齐")
    source = link(round_.detail, "打开本轮对话、落库和实收", output) if round_.old or round_.new else ""
    return (f'<section class="lane candidate"><h2>{as_text(round_.label)}</h2>'
            f'<p>旧版通过 {legacy_count}/{len(keys)} · 新版通过 {candidate_count}/{len(keys)}</p>'
            f'<p class="small">同入站 {len(paired)}/{len(keys)} · 两版均通过 {common_passes}</p>'
            f'<p class="small">{as_text(volume)}</p><p class="small">{source}</p></section>')


def _matrix_cells(rounds: list[RoundArchive], key: str) -> str:
    """按轮依次显示旧、新状态；仅在同轮成对时标记候选的改变。"""
    out = []
    previous = None
    for round_ in rounds:
        old, new = [lane.get("cases", {}).get(key, {}) for lane in (round_.old, round_.new)]
        old_status, new_status = [case.get("status", "pending") for case in (old, new)]
        paired = _same_pair(old, new)
        out.append(f'<td class="is-new">{status_chip(old_status)}</td>')
        movement = ""
        if paired and previous is not None and previous != new_status:
            transition = f'{STATUS.get(previous, previous)} → {STATUS.get(new_status, new_status)}'
            style = "changed" if new_status == "passed" else "changed regressed"
            movement = f'<span class="{style}">{as_text(transition)}</span>'
        elif old and new and not paired:
            movement = '<span class="small">入站待核对</span>'
        if paired:
            previous = new_status
        out.append(f"<td>{status_chip(new_status)}{movement}</td>")
    return "".join(out)


def render_rounds(specifications: list[tuple[str, Path]], output: Path, keys: list[str] | None) -> str:
    """输出一页跨轮矩阵，并为每份正在运行或已完成的真实归档生成关联细目。"""
    rounds = [RoundArchive(name, root, output.with_name(f"{output.stem}-round-{index:02d}.html"),
                           read_variant(root, "legacy"), read_variant(root, "candidate"))
              for index, (name, root) in enumerate(specifications, 1)]
    present = {name for round_ in rounds for lane in (round_.old, round_.new) for name in lane.get("cases", {})}
    keys = keys if keys is not None else list(dict.fromkeys((*ORIGINAL_CASES[:4], *COMBINATION_CASES, *sorted(present))))
    for round_ in rounds:
        if round_.old or round_.new:
            _write_page(round_.detail, render(round_.root, round_.detail, keys))
    group_head = "".join(f'<th class="is-new" scope="colgroup" colspan="2">{as_text(round_.label)}</th>' for round_ in rounds)
    variants = "".join('<th class="is-new" scope="col">旧</th><th scope="col">新</th>' for _ in rounds)
    body = "".join(f'<tr><th scope="row">{as_text(LABELS.get(key, key))}</th>{_matrix_cells(rounds, key)}</tr>' for key in keys)
    cards = "".join(_round_card(round_, keys, output) for round_ in rounds)
    return (f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width,initial-scale=1"><title>主提示词多轮复验</title><style>{CSS}</style>'
            f'<body><main><h1>主提示词多轮复验</h1><div class="round-grid">{cards}</div>'
            '<p class="body-guide">同轮两版的入站逐条核对。待验表示该侧尚无结果。'
            '每轮独立建库，已送达的历史前置、预置桌况和通知触发在细目中明确区分。</p>'
            '<div class="align-scroll"><table class="align-table"><thead>'
            f'<tr><th scope="col" rowspan="2">场景</th>{group_head}</tr><tr>{variants}</tr>'
            f'</thead><tbody>{body}</tbody></table></div></main></body></html>\n')


def main() -> int:
    """生成用 Chrome 本地打开的静态页面，原始档案保持只读。"""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--runs-dir", type=Path, help="含 legacy 和 candidate 的对照归档")
    source.add_argument("--round", type=_round_argument, action="append", help="可重复指定 描述=归档路径")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--case", action="append", help="可重复指定页面的场景及顺序")
    args = parser.parse_args()
    content = (render_rounds(args.round, args.out, args.case) if args.round
               else render(args.runs_dir, args.out, args.case))
    _write_page(args.out, content)
    print(args.out.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
