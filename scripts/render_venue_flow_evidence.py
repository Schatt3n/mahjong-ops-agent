#!/usr/bin/env python3
"""把经过脱敏的对话凭证清单渲染成离线可展开的流程报告。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

from render_venue_dialogue_evidence import CSS, as_text, time_text


PHASES = {
    "input": "来话", "facts": "权威事实", "execution": "模型 / 工具", "review": "审查", "delivery": "落库 / 实收",
}
STATES = {"passed": "通过", "failed": "有问题", "pending": "待验证", "unknown": "缺少证据", "partial": "部分通过"}
CASE_ID = re.compile(r"[A-Za-z0-9_-]+\Z")

FLOW_CSS = """
.banner{padding:39px 0 32px}.banner h1{font-size:clamp(31px,5vw,49px)}.banner p{line-height:1.55}
.gates{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin:18px 0 0}
.gate{background:#fff;border:1px solid var(--line);border-radius:10px;padding:12px 14px;min-width:0}
.gate span{margin-left:6px}.gate p{margin:5px 0 0;color:var(--muted);font-size:.86rem;line-height:1.4}
.flow-nav{position:sticky;top:0;z-index:2;background:var(--wash);padding:12px 0}
.flow-nav a{text-decoration:none;font-size:.88rem}.flow-nav a:focus-visible,.phase:focus-visible{outline:2px solid #386c66;outline-offset:3px}
.case{scroll-margin-top:74px}.case-heading{display:flex;align-items:center;justify-content:space-between;gap:10px}
.case-heading h2{margin:0}.finding{line-height:1.55;margin:10px 0}.impact{padding:9px 12px;border-left:3px solid #887454;
background:#f7f2e8;border-radius:0 6px 6px 0;margin:10px 0 18px;line-height:1.5}
.status{display:inline-block;padding:3px 7px;border:1px solid transparent;border-radius:5px;font-size:.75rem;font-weight:700;
white-space:nowrap;line-height:1.25}.status-passed{background:#e1f2e9;color:#23513e}.status-failed{background:#f8e5de;color:#84331e}
.status-pending,.status-partial{background:#fbefd8;color:#744e1b}.status-unknown{background:#ebeeeb;color:#47554f}
.flow{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:15px;margin:12px 0}.phase{position:relative;
font:inherit;text-align:left;padding:10px;border:1px solid var(--line);border-radius:9px;background:#fafbf9;color:var(--ink);
cursor:pointer;min-height:84px;min-width:0}.phase:not(:last-child)::after{content:'›';font-size:1.35rem;font-weight:700;
position:absolute;right:-13px;top:33%;color:#637a71;pointer-events:none}.phase[aria-expanded=true]{border-color:#34786a;
box-shadow:0 0 0 1px #34786a;background:#eff7f1}.phase .status{margin-top:8px}.phase strong{display:block;line-height:1.35}
.old-flag{background:#f8e5de;color:#84331e;display:inline-block;padding:3px 6px;margin:4px 0 0 4px;border-radius:5px;
font-size:.72rem;font-weight:750;white-space:nowrap}.bottleneck-note{border-left:3px solid #a14d36;background:#faeee7;padding:8px 10px}
.phase-panel{background:#f8fbf8;border:1px solid var(--line);border-radius:10px;padding:14px 15px;margin:12px 0 4px}
.phase-panel h3{margin:0 0 7px}.phase-panel p{line-height:1.5}.facts{display:grid;grid-template-columns:minmax(6rem,auto) minmax(0,1fr);
gap:7px 14px;margin:12px 0;font-size:.88rem;line-height:1.48}.facts dt{color:var(--muted)}.facts dd{margin:0;overflow-wrap:anywhere}
.proofs{padding-left:1.2em;font-size:.82rem;color:var(--muted);line-height:1.55}.case-extra{margin-top:15px}
.context-grid{display:grid;grid-template-columns:minmax(0,.85fr) minmax(0,1.15fr);gap:12px}.case-extra > details{background:#fff}
.context-grid h3{margin-top:0}.message blockquote{margin:4px 0}.receipts .status{margin-left:6px}.receipt-id{margin:2px 0 0}
.receipt-id[open] summary{margin-bottom:4px}[data-panel][hidden]{display:none}
@media(max-width:680px){.flow-nav{position:static}.case{scroll-margin-top:10px}.gates{gap:6px}.gate{padding:8px 7px}
.gate span{display:block;margin:4px 0}.context-grid{grid-template-columns:1fr}.flow{gap:5px}.phase{padding:7px;min-height:70px;
font-size:.82rem}.phase .status{white-space:normal}.phase:not(:last-child)::after{display:none}}
@media(max-width:410px){.case-heading{align-items:start}.flow{grid-template-columns:repeat(2,minmax(0,1fr))}.phase{min-height:58px}
.facts{grid-template-columns:minmax(0,1fr);gap:3px}.facts dd{margin-bottom:5px}}
"""


def status_chip(value: str) -> str:
    """把开放清单状态收敛到有限集合，避免用颜色替代状态说明。"""
    state = value if value in STATES else "unknown"
    return f'<span class="status status-{state}">{STATES[state]}</span>'


def local_time(value: str | None) -> str:
    """把 ISO 归档时间显示为店内时间，允许缺时间的证据存在。"""
    if not value:
        return ""
    try:
        return as_text(time_text(value))
    except (TypeError, ValueError):
        return as_text(value)


def list_messages(messages: list[dict], *, receipt_view: bool = False) -> str:
    """显示已标注脱敏角色的原文，以及收件编号或明确未送达的状态。"""
    if not messages:
        return '<p class="small">未附独立消息凭证。</p>'
    output = ['<ul class="dialogue receipts">' if receipt_view else '<ul class="dialogue">']
    for message in messages:
        name = message.get("recipient") if receipt_view else message.get("speaker")
        marker = status_chip(message["status"]) if message.get("status") else ""
        output.append(f'<li class="message"><span class="tag">{as_text(name or "未标注")}</span>{marker} '
                      f'<span class="small">{local_time(message.get("at"))}</span>')
        if message.get("text"):
            output.append(f'<blockquote>{as_text(message["text"])}</blockquote>')
        if message.get("receipt_id"):
            output.append(f'<details class="receipt-id small"><summary>消息编号</summary>'
                          f'<code>{as_text(message["receipt_id"])}</code></details>')
        output.append('</li>')
    return ''.join([*output, '</ul>'])


def list_events(events: list[dict]) -> str:
    """按顺序呈现业务执行、审查和持久化的标量摘要。"""
    if not events:
        return ""
    return '<dl class="facts">' + ''.join(f'<dt>{as_text(row["label"])}</dt><dd>{as_text(row["value"])}</dd>'
                                             for row in events) + '</dl>'


def evidence_panel(phase: str, node: dict, target: str, *, hide: bool) -> str:
    """流程节点只展示显式提交的可见凭证，不从缺失数据推断结果。"""
    parts = [f'<section id="{target}" class="phase-panel" data-panel{ " hidden" if hide else "" }>',
             f'<h3>{PHASES[phase]} {status_chip(node.get("status", "unknown"))}</h3>']
    if node.get("bottleneck"):
        parts.append(f'<p class="bottleneck-note"><strong>原卡点</strong>　{as_text(node["bottleneck"])}</p>')
    parts.extend((f'<p>{as_text(node.get("summary") or "此阶段暂无记录。")}</p>', list_events(node.get("events", []))))
    if node.get("messages"):
        parts.append(list_messages(node["messages"]))
    if node.get("sources"):
        items = ''.join(f'<li>{as_text(source["label"])} <code>{as_text(source["ref"])}</code></li>'
                        for source in node["sources"])
        parts.append(f'<details><summary>归档和事件凭证</summary><ul class="proofs">{items}</ul></details>')
    return ''.join([*parts, '</section>'])


def case_html(case: dict) -> str:
    """展示一项案例的五段流程、当时看板、相关顾客与真实收件。"""
    slug = case["id"]
    stages = {stage["kind"]: stage for stage in case.get("stages", [])}
    if len(stages) != len(case.get("stages", [])) or set(stages) - PHASES.keys():
        raise ValueError(f"案例 {slug} 包含重复或未知流程节点")
    selected = case.get("default_stage") or next((kind for kind in PHASES if stages.get(kind, {}).get("bottleneck")), "input")
    if selected not in PHASES:
        raise ValueError(f"案例 {slug} 指定了未知的默认阶段")
    sections = [f'<article class="case" id="case-{slug}"><div class="case-heading"><h2>{as_text(case["title"])}</h2>'
                f'{status_chip(case.get("status", "unknown"))}</div><p class="finding">{as_text(case.get("summary", ""))}</p>']
    if case.get("impact"):
        sections.append(f'<p class="impact">{as_text(case["impact"])}</p>')
    sections.append('<div class="flow" aria-label="证据流程">')
    for phase, label in PHASES.items():
        target = f'{slug}-{phase}'
        phase_data = stages.get(phase, {})
        old = '<span class="old-flag">原卡点</span>' if phase_data.get("bottleneck") else ''
        sections.append(f'<button type="button" class="phase" aria-controls="{target}" aria-expanded="{str(phase == selected).lower()}" '
                        f'data-phase="{target}"><strong>{label}</strong>{status_chip(phase_data.get("status", "unknown"))}{old}</button>')
    sections.append('</div>')
    sections.extend(evidence_panel(phase, stages.get(phase, {}), f'{slug}-{phase}', hide=phase != selected) for phase in PHASES)
    board = case.get("board") or {}
    sections.append('<div class="context-grid case-extra"><details><summary>当时群看板</summary>')
    if board.get("text"):
        sections.append(f'<p class="small">{local_time(board.get("at"))}</p><pre>{as_text(board["text"])}</pre>')
    if board.get("seats"):
        sections.append(f'<p class="small">{as_text(board["seats"])}</p>')
    elif not board.get("text"):
        sections.append('<p class="small">本案未取得同局群看板回执。</p>')
    if board.get("receipt_id") or board.get("snapshot_id"):
        sections.append('<details class="small"><summary>看板版本和发送凭证</summary>')
        sections.append(list_events([{"label": label, "value": board[key]} for key, label in (
            ("snapshot_id", "快照"), ("receipt_id", "群收件"),
        ) if board.get(key)]))
        sections.append('</details>')
    sections.append('</details><details><summary>同桌顾客与老板对话</summary>')
    for participant in case.get("participants", []):
        sections.append(f'<details><summary>顾客 {as_text(participant["uid"])} · {as_text(participant["role"])}</summary>'
                        f'{list_messages(participant.get("messages", []))}</details>')
    if not case.get("participants"):
        sections.append('<p class="small">本案未取得其他同桌顾客的私聊凭证。</p>')
    sections.append('</details></div><details><summary>实际收件与缺失回执</summary>')
    sections.append(list_messages(case.get("receipts", []), receipt_view=True))
    return ''.join([*sections, '</details></article>'])


def render(manifest: dict) -> str:
    """渲染离线单页。内容都经 HTML 转义，交互只切换本卡片凭证。"""
    cases = manifest["cases"]
    ids = [case["id"] for case in cases]
    if len(set(ids)) != len(ids) or not all(isinstance(value, str) and CASE_ID.fullmatch(value) for value in ids):
        raise ValueError("案例编号须唯一，且只用英文字母、数字、下划线或短横线")
    title = as_text(manifest["title"])
    subtitle = as_text(manifest.get("subtitle") or "点击各节点，查看同一轮的原话、局况、审查和收件凭证。")
    cards = ''.join(f'<div class="gate"><strong>{as_text(gate["size"])} 人</strong>{status_chip(gate.get("status", "unknown"))}'
                    f'<p>{as_text(gate["reason"])}</p></div>' for gate in manifest.get("gates", []))
    nav = ''.join(f'<a class="pill" href="#case-{case["id"]}">{as_text(case.get("short_title") or case["title"])}</a>' for case in cases)
    return (f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{title}</title><style>{CSS}{FLOW_CSS}</style><noscript><style>[data-panel][hidden]{{display:block}}</style></noscript></head>'
            f'<body><header class="banner"><div class="wrap"><h1>{title}</h1><p>{subtitle}</p></div></header>'
            f'<main class="wrap"><section class="gates" aria-label="扩容门槛">{cards}</section><nav class="flow-nav" aria-label="案例">{nav}</nav>'
            + ''.join(case_html(case) for case in cases) + '</main>'
            '''<script>document.querySelectorAll('.case').forEach(card => {
                const controls = [...card.querySelectorAll('[data-phase]')];
                const panels = [...card.querySelectorAll('[data-panel]')];
                controls.forEach(control => control.addEventListener('click', () => {
                    controls.forEach(button => button.setAttribute('aria-expanded', String(button === control)));
                    panels.forEach(panel => { panel.hidden = panel.id !== control.dataset.phase; });
                }));
            });</script></body></html>''')


def main() -> int:
    """在新路径生成报告，禁止覆盖已经交付的历史 HTML。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out", "--output", required=True, type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    html = render(manifest)
    with args.out.open("x", encoding="utf-8") as output:
        output.write(html)
    print(args.out.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
