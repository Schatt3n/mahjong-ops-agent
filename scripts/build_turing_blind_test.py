#!/usr/bin/env python3
"""生成私有微信图灵 A/B 盲测网页与答案账本。

从本机微信历史或仓库真老板 golden 样本中抽取真实对话上下文与真人回复 A，
让当前 Agent 在完全相同的上下文下生成回复 B，随机打乱 A/B 顺序后输出单文件
可交互静态 HTML（仅落盘到 runtime_data/，严禁提交到 Git）。
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import html
import json
from pathlib import Path
import random
import subprocess
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mahjong_agent_runtime.domains.group_friend_evolution import (  # noqa: E402
    load_distilled_evolution_lessons,
    load_owner_interest_hints,
    load_room_member_aliases,
)
from mahjong_agent_runtime.domains.group_vibe_banter import evaluate_group_vibe_banter  # noqa: E402
from mahjong_agent_runtime.env import load_dotenv_defaults  # noqa: E402
from mahjong_agent_runtime.llm import OpenAICompatibleAgentClient  # noqa: E402


TZ_CN = timezone(timedelta(hours=8))
DEFAULT_WX_BIN = ROOT / "runtime_data" / "agent-wechat-mahjong-listener" / "bin-v4.8.0" / "wx-v4.8.0-darwin-arm64"
DEFAULT_WX_DIR = ROOT / "runtime_data" / "agent-wechat-mahjong-listener" / "profile-v3.2.0"
DEFAULT_OUT_ROOT = ROOT / "runtime_data" / "turing_blind_tests"


def parse_args() -> argparse.Namespace:
    """解析命令行参数，支持指定群聊 ID、题数与随机种子。"""
    parser = argparse.ArgumentParser(description="生成私有微信图灵 A/B 盲测页")
    parser.add_argument("--room-id", type=str, default=os.getenv("MAHJONG_TURING_ROOM_ID", ""), help="目标微信群 ID")
    parser.add_argument("--room-name", type=str, default="朋友测试群", help="群聊展示名称")
    parser.add_argument("--count", type=int, default=10, help="抽取盲测题数（默认 10 题）")
    parser.add_argument("--seed", type=int, default=20261224, help="随机打乱 A/B 顺序的种子")
    parser.add_argument("--out-dir", type=Path, default=None, help="输出目录，默认 runtime_data/turing_blind_tests/<ts>")
    return parser.parse_args()


def _fetch_group_history(room_id: str, pages: int = 6) -> list[tuple[datetime, dict[str, Any]]]:
    """通过本机只读 wx CLI 拉取目标群近期消息并按时间正序去重。"""
    cursor: str | None = None
    seen: set[str] = set()
    ordered: list[tuple[datetime, dict[str, Any]]] = []
    for _ in range(pages):
        cmd = [
            str(DEFAULT_WX_BIN),
            "--data-dir",
            str(DEFAULT_WX_DIR),
            "--json",
            "messages",
            "list",
            room_id,
            "--limit",
            "100",
        ]
        if cursor:
            cmd += ["--cursor", cursor]
        raw = subprocess.check_output(cmd, text=True, timeout=15.0)
        data = json.loads(raw)
        items = data.get("messages") or data.get("items") or data.get("data") or []
        for msg in items:
            mid = str(msg.get("id") or "")
            if not mid or mid in seen:
                continue
            seen.add(mid)
            ts = str(msg.get("createdAt") or "")
            if not ts:
                continue
            try:
                dt = datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone(TZ_CN)
            except ValueError:
                continue
            ordered.append((dt, msg))
        cursor = data.get("nextCursor") or data.get("next_cursor")
        if not cursor or not items:
            break
    ordered.sort(key=lambda pair: pair[0])
    return ordered


def _load_agent_sent_texts() -> set[str]:
    """从本机运行 trace 收集所有 Agent 自动发出的群回复文本，防止误把旧版 AI 回复当成真人样本。"""
    sent_texts: set[str] = set()
    trace_path = ROOT / "logs" / "agent_runtime_trace.log"
    if not trace_path.is_file():
        return sent_texts
    for line in trace_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if "group_vibe_banter_approved" not in line and "agent_wechat_ingress_reply_completed" not in line:
            continue
        idx = line.find("{")
        if idx < 0:
            continue
        try:
            rec = json.loads(line[idx:])
        except ValueError:
            continue
        for key in ("reply", "text", "reply_to_user"):
            val = str(rec.get(key) or "").strip()
            if val:
                sent_texts.add(val)
    return sent_texts


def _extract_human_slices(
    ordered: list[tuple[datetime, dict[str, Any]]],
    *,
    count: int,
    agent_sent_texts: set[str],
) -> list[dict[str, Any]]:
    """从群聊历史中抽取本人亲手敲出的真实发言及紧邻前文，严格剔除旧版 AI 自动回复。"""
    skip_keywords = ("开启脏话", "关闭脏话", "转ai", "把你那pai", "勾八AI", "受不了了", "怎么这么蠢这个AI")
    candidates: list[dict[str, Any]] = []
    for idx, (dt, msg) in enumerate(ordered):
        if msg.get("direction") != "outgoing":
            continue
        text = str(msg.get("text") or msg.get("body") or "").strip()
        if len(text) < 3 or len(text) > 36 or text.startswith("["):
            continue
        if text in agent_sent_texts:
            continue
        if any(kw in text for kw in skip_keywords):
            continue
        # 需要紧邻上一条是别人（群友）发出的有效文字，确保 Agent 与真人面对同一触发消息。
        prev_idx = idx - 1
        if prev_idx < 0:
            continue
        pdt, pmsg = ordered[prev_idx]
        if pmsg.get("direction") == "outgoing" or (dt - pdt).total_seconds() > 300:
            continue
        ptext = str(pmsg.get("text") or pmsg.get("body") or "").strip()
        if len(ptext) < 2 or ptext.startswith("["):
            continue

        context_rows: list[dict[str, str]] = []
        for j in range(max(0, prev_idx - 8), prev_idx):
            cdt, cmsg = ordered[j]
            if (pdt - cdt).total_seconds() > 2700:
                continue
            ctext = str(cmsg.get("text") or cmsg.get("body") or "").strip()
            if not ctext or ctext.startswith("[type="):
                continue
            who = "我" if cmsg.get("direction") == "outgoing" else str(cmsg.get("senderName") or "群友")[:16]
            context_rows.append({"sender": who, "text": ctext[:140], "time": cdt.strftime("%H:%M")})
        if len(context_rows) < 2:
            continue
        candidates.append(
            {
                "timestamp": dt.strftime("%m-%d %H:%M"),
                "current_time": pdt.strftime("%H:%M"),
                "current_sender": str(pmsg.get("senderName") or "群友")[:18],
                "current_message": ptext[:180],
                "recent_public_messages": context_rows[-8:],
                "human_reply": text,
            }
        )

    # 均匀抽样，避免全部挤在同一段连续对话里。
    if len(candidates) <= count:
        return candidates
    step = len(candidates) / count
    return [candidates[int(i * step)] for i in range(count)]


def _render_blind_html(
    items: list[dict[str, Any]],
    silent_items: list[dict[str, Any]],
    *,
    room_name: str,
) -> str:
    """生成单文件零依赖交互式图灵 A/B 盲测 HTML（纯双方开口题，沉默题单独放底部复盘区）。"""
    data_json = json.dumps(items, ensure_ascii=False).replace("</", "<\\/")
    silent_json = json.dumps(silent_items, ensure_ascii=False).replace("</", "<\\/")
    safe_room = html.escape(room_name)
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>私有图灵 A/B 盲测（纯净版）· {safe_room}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif; background: #f3f5f8; color: #1f2329; margin: 0; padding: 24px; }}
  .wrap {{ max-width: 860px; margin: 0 auto; }}
  .header {{ background: #fff; border-radius: 14px; padding: 20px 24px; box-shadow: 0 2px 10px rgba(0,0,0,.05); margin-bottom: 20px; }}
  .header h1 {{ margin: 0 0 8px; font-size: 20px; }}
  .header p {{ margin: 0; color: #646a73; font-size: 14px; }}
  .card {{ background: #fff; border-radius: 14px; padding: 20px 24px; box-shadow: 0 2px 10px rgba(0,0,0,.05); margin-bottom: 18px; }}
  .meta {{ font-size: 12px; color: #8f959e; margin-bottom: 10px; }}
  .chat-box {{ background: #f7f8fa; border-radius: 10px; padding: 12px 14px; margin-bottom: 14px; font-size: 14px; line-height: 1.6; }}
  .chat-line {{ margin: 4px 0; }}
  .chat-line.trigger {{ background: #e8f3ff; border-left: 3px solid #3370ff; padding: 4px 8px; border-radius: 6px; margin-top: 8px; font-weight: 500; }}
  .sender {{ color: #646a73; margin-right: 6px; font-size: 13px; }}
  .options {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }}
  .opt {{ border: 2px solid #dee0e3; border-radius: 10px; padding: 12px 14px; cursor: pointer; transition: all .15s; background: #fff; }}
  .opt:hover {{ border-color: #3370ff; }}
  .opt.selected {{ border-color: #3370ff; background: #f0f5ff; }}
  .opt.correct {{ border-color: #00b42a; background: #e8ffea; }}
  .opt.wrong {{ border-color: #f53f3f; background: #ffece8; }}
  .opt-label {{ font-size: 12px; color: #8f959e; margin-bottom: 6px; }}
  .opt-text {{ font-size: 15px; font-weight: 500; }}
  .tags {{ margin-top: 10px; display: flex; flex-wrap: wrap; gap: 8px; }}
  .tag {{ font-size: 12px; padding: 4px 10px; border-radius: 999px; border: 1px solid #dee0e3; cursor: pointer; color: #646a73; background: #fff; }}
  .tag.active {{ background: #fff1f0; border-color: #f53f3f; color: #cf1322; }}
  .reveal-note {{ margin-top: 10px; font-size: 13px; color: #4e5969; display: none; background: #f7f8fa; padding: 8px 10px; border-radius: 8px; }}
  .silent-sec {{ margin-top: 28px; opacity: 0.92; }}
  .silent-sec h2 {{ font-size: 16px; color: #4e5969; margin: 0 0 12px; }}
  .footer {{ position: sticky; bottom: 16px; background: #fff; border-radius: 14px; padding: 16px 20px; box-shadow: 0 6px 20px rgba(0,0,0,.12); display: flex; align-items: center; justify-content: space-between; gap: 12px; }}
  button {{ background: #3370ff; color: #fff; border: none; border-radius: 8px; padding: 10px 18px; font-size: 14px; cursor: pointer; font-weight: 500; }}
  button.secondary {{ background: #f2f3f5; color: #1f2329; }}
  #scoreBox {{ font-size: 15px; font-weight: 600; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <h1>私有微信图灵 A/B 盲测（纯净版）· {safe_room}</h1>
    <p>已剔除全部历史 AI 回复，只保留<strong>你本人手打真话</strong>与<strong>新版 Agent 开口回复</strong>（A/B 随机打乱）。请点选<strong>你觉得哪一条是 AI 写的</strong>，全选后点击揭晓。</p>
  </div>
  <div id="list"></div>
  <div id="silentBox" class="silent-sec"></div>
  <div class="footer">
    <div id="scoreBox">已作答：0 / {len(items)}</div>
    <div style="display:flex;gap:10px;">
      <button class="secondary" onclick="exportResult()">导出标注 JSON</button>
      <button onclick="reveal()">揭晓图灵测试成绩</button>
    </div>
  </div>
</div>
<script>
const ITEMS = {data_json};
const SILENTS = {silent_json};
const FLAWS = ["模板词/网感重", "太礼貌端着", "复读/空洞捧哏", "没听懂指代", "不该抢话"];
const picks = {{}};
const flawPicks = {{}};
let revealed = false;

function esc(s) {{
  return String(s || "").replace(/[&<>"]/g, c => ({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}}[c]));
}}

function render() {{
  const root = document.getElementById("list");
  root.innerHTML = ITEMS.map((it, idx) => {{
    const chatHtml = it.context.map(m =>
      `<div class="chat-line"><span class="sender">[${{esc(m.time)}}] ${{esc(m.sender)}}:</span>${{esc(m.text)}}</div>`
    ).join("") + `<div class="chat-line trigger"><span class="sender">[${{esc(it.current_time)}}] ${{esc(it.current_sender)}}:</span>${{esc(it.current_message)}}</div>`;
    const optHtml = ["A", "B"].map(side => {{
      let cls = "opt";
      if (picks[idx] === side) cls += " selected";
      if (revealed) {{
        if (side === it.ai_side) cls += " correct";
        else if (picks[idx] === side) cls += " wrong";
      }}
      const badge = revealed ? (side === it.ai_side ? "（🤖 AI）" : "（🧑 真人）") : "";
      return `<div class="${{cls}}" onclick="pick(${{idx}}, '${{side}}')">
        <div class="opt-label">选项 ${{side}} ${{badge}}</div>
        <div class="opt-text">${{esc(it.options[side])}}</div>
      </div>`;
    }}).join("");
    const tagsHtml = FLAWS.map(t => {{
      const active = (flawPicks[idx] || []).includes(t) ? "active" : "";
      return `<span class="tag ${{active}}" onclick="toggleFlaw(${{idx}}, '${{t}}')">${{t}}</span>`;
    }}).join("");
    const noteStyle = revealed ? "display:block" : "display:none";
    return `<div class="card">
      <div class="meta">第 ${{idx + 1}} 题 · 历史时间 ${{esc(it.timestamp)}}</div>
      <div class="chat-box">${{chatHtml}}</div>
      <div class="options">${{optHtml}}</div>
      <div class="tags">${{tagsHtml}}</div>
      <div class="reveal-note" style="${{noteStyle}}">Agent 推理理由：${{esc(it.ai_reasoning || "（无）")}}</div>
    </div>`;
  }}).join("");

  const sroot = document.getElementById("silentBox");
  if (SILENTS.length) {{
    sroot.innerHTML = `<h2>附：新版 Agent 选择保持沉默的场次（不计入 A/B 盲测，共 ${{SILENTS.length}} 场）</h2>` + SILENTS.map((it, idx) =>
      `<div class="card"><div class="meta">沉默场次 #${{idx + 1}} · ${{esc(it.timestamp)}} · 触发消息：${{esc(it.current_message)}}</div>
      <div style="font-size:14px;">你当时回了：<strong>${{esc(it.human_reply)}}</strong></div>
      <div style="font-size:13px;color:#646a73;margin-top:6px;">Agent 沉默理由：${{esc(it.ai_reasoning || "（无）")}}</div></div>`
    ).join("");
  }}
  updateScore();
}}

function pick(idx, side) {{
  if (revealed) return;
  picks[idx] = side;
  render();
}}

function toggleFlaw(idx, tag) {{
  flawPicks[idx] = flawPicks[idx] || [];
  const i = flawPicks[idx].indexOf(tag);
  if (i >= 0) flawPicks[idx].splice(i, 1);
  else flawPicks[idx].push(tag);
  render();
}}

function updateScore() {{
  const answered = Object.keys(picks).length;
  const box = document.getElementById("scoreBox");
  if (!revealed) {{
    box.textContent = `已作答：${{answered}} / ${{ITEMS.length}}`;
    return;
  }}
  let hits = 0;
  ITEMS.forEach((it, idx) => {{ if (picks[idx] === it.ai_side) hits += 1; }});
  const foolRate = ITEMS.length ? Math.round(((ITEMS.length - hits) / ITEMS.length) * 100) : 0;
  box.textContent = `你揪出了 ${{hits}}/${{ITEMS.length}} 个 AI · AI 骗过率：${{foolRate}}%（越接近 50% 越像真人）`;
}}

function reveal() {{
  revealed = true;
  render();
}}

function exportResult() {{
  const out = ITEMS.map((it, idx) => ({{
    index: idx + 1,
    timestamp: it.timestamp,
    trigger: it.current_message,
    ai_side: it.ai_side,
    picked_ai: picks[idx] || null,
    caught: picks[idx] === it.ai_side,
    flaws: flawPicks[idx] || [],
    ai_reply: it.options[it.ai_side],
    human_reply: it.options[it.ai_side === "A" ? "B" : "A"],
  }}));
  const blob = new Blob([JSON.stringify(out, null, 2)], {{ type: "application/json" }});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "turing_blind_result.json";
  a.click();
}}

render();
</script>
</body>
</html>
"""


def main() -> int:
    """抽取真实群聊历史、剔除旧版 AI 回复、同题生成并输出纯净盲测网页。"""
    args = parse_args()
    load_dotenv_defaults(ROOT / ".env")
    client = OpenAICompatibleAgentClient.from_env()
    if client is None:
        raise SystemExit("缺少 MAHJONG_LLM_API_KEY / MAHJONG_LLM_MODEL 配置")

    ordered = _fetch_group_history(args.room_id, pages=8)
    agent_sent = _load_agent_sent_texts()
    slices = _extract_human_slices(ordered, count=args.count * 3, agent_sent_texts=agent_sent)
    if not slices:
        raise SystemExit("未提取到满足条件的真人发言切片")

    hints = load_owner_interest_hints(
        ROOT / "runtime_data" / "owner-voice" / "owner-replies-v1.json",
        friends_style_path=ROOT / "runtime_data" / "owner-voice" / "friends-casual-examples.json",
    )
    lessons = load_distilled_evolution_lessons(ROOT / "runtime_data" / "owner-voice" / "group-evolution-state.json")
    aliases = load_room_member_aliases(ROOT / "runtime_data" / "owner-voice" / "group-evolution-state.json", args.room_id)

    rng = random.Random(args.seed)
    blind_items: list[dict[str, Any]] = []
    silent_items: list[dict[str, Any]] = []
    for idx, sl in enumerate(slices, start=1):
        if len(blind_items) >= args.count:
            break
        res = evaluate_group_vibe_banter(
            llm_client=client,
            room_id=args.room_id,
            room_name=args.room_name,
            room_role="friends_casual",
            current_sender=sl["current_sender"],
            current_time=sl["current_time"],
            current_text=sl["current_message"],
            recent_public_messages=sl["recent_public_messages"],
            owner_persona_hints=hints,
            evolution_lessons=lessons,
            room_member_hints=aliases,
            min_text_length=1,
            trace_id=f"turing-blind-clean-{idx}",
        )
        if not res.get("should_reply") or not str(res.get("reply_to_user") or "").strip():
            silent_items.append(
                {
                    "timestamp": sl["timestamp"],
                    "current_message": sl["current_message"],
                    "human_reply": sl["human_reply"],
                    "ai_reasoning": str(res.get("reasoning_summary") or ""),
                }
            )
            continue
        ai_reply = str(res.get("reply_to_user") or "").strip()
        ai_side = rng.choice(["A", "B"])
        options = {
            ai_side: ai_reply,
            ("B" if ai_side == "A" else "A"): sl["human_reply"],
        }
        blind_items.append(
            {
                "timestamp": sl["timestamp"],
                "current_time": sl["current_time"],
                "current_sender": sl["current_sender"],
                "current_message": sl["current_message"],
                "context": sl["recent_public_messages"],
                "options": options,
                "ai_side": ai_side,
                "ai_reasoning": str(res.get("reasoning_summary") or ""),
            }
        )

    out_dir = args.out_dir or (DEFAULT_OUT_ROOT / datetime.now().strftime("%Y%m%d_%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)
    html_path = out_dir / "blind_test.html"
    key_path = out_dir / "answer_key.json"
    html_path.write_text(_render_blind_html(blind_items, silent_items, room_name=args.room_name), encoding="utf-8")
    key_path.write_text(
        json.dumps({"blind_items": blind_items, "silent_items": silent_items}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"已生成纯净版盲测页（A/B题={len(blind_items)}，沉默复盘={len(silent_items)}）: {html_path}")
    print(f"答案账本已保存: {key_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
