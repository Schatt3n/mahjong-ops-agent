#!/usr/bin/env python3
"""从只读沙盒收件、看板和工具账本生成同局对话核对页。"""

from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime, timedelta, timezone
from hashlib import file_digest
from html import escape
import json
from pathlib import Path
import sqlite3

ROOT = Path(__file__).resolve().parents[1] / "runtime_data/venue_simulation"
DEFAULT_RUNS = {
    "Rev12": ROOT / "quality_real_12_gate_rev12_20261127/2026-11-25-real-e38c7a1ca2",
    "Rev10": ROOT / "quality_real_12_gate_rev10_20261127/2026-11-25-real-630dea90f4",
}
DEFAULT_SMOKE = ROOT / "rev10_owner_replays/0103-smoke-a9ceb3f1a5/report.json"
TZ = timezone(timedelta(hours=8))
CASES = (
    {"id": "1", "run": "Rev12", "customer": "0146", "title": "查现成杭麻桌，能打多久？",
     "game_id": "game_8bbe07df698e", "focus": (41, 42), "boards": (40, 47),
     "finding": "19:20 开场的杭麻桌已有一席、还差三位。0146 如果加入才会变为还差两位。原回复把当前人数说反，也漏答两三个小时。22:00 是该桌上限，整桌约定时长仍未知。",
     "related": (("0437", "发起人", (26, 29), "创建该桌并占一席。"),
                 ("0022", "询问者", (49, 53), "查到了这张桌，随后明确不定这桌。没有占席。"))},
    {"id": "2", "run": "Rev12", "customer": "0146", "title": "委托组红中桌，成局后叫我",
     "game_id": "game_72c8ce0760bd", "focus": (56, 57, 58, 59), "boards": (60, 81, 86),
     "finding": "原回复时已经建桌且看板待发，仍差三位。稍后确有群看板送达。本轮候选查询返回 0 人，没有发出个人邀约。五小时只是本人估计，原回复遗漏时长和成局提醒进度。",
     "related": (("0103", "看板询问者", (75,), "引用该版看板并查到同一桌，问烟况和到店条件。没有占席。"),
                 ("0178", "看板询问者", (73,), "引用同一版看板，表示档位超预算。实际查询未返回合适结果。"),
                 ("0235", "看板话题询问者", (71,), "由已送达的看板事件触发，问待定烟况。实际查询未返回无烟匹配，也没有占席。"))},
    {"id": "3", "run": "Rev10", "customer": "0103", "title": "请店家确认同一桌的烟况",
     "game_id": "game_ad8dd295e97d", "focus": (106, 108, 111, 113), "boards": (105, 114, 123),
     "finding": "第一次问时一席已占。0151 后来确认占席，0103 再问时工具已读到两席。原轮只送达短句“稍等一下”。代问没有发出，0103 未占席。",
     "related": (("0353", "发起人", (101, 103), "创建七点以后的一元川麻桌并占一席。"),
                 ("0151", "确认参与者", (107, 110), "先查该桌，随后成功占一席。店家明说自动提醒暂未安排。"),
                 ("0235", "后续询问者", (115, 119), "查到同一桌的两席空位，后来提出提醒；未留位。"))},
    {"id": "4", "run": "Rev10", "customer": "0022", "title": "晚到能等我吗？还能提醒我吗？",
     "game_id": "game_f63a642b832f", "focus": (125, 127, 129, 130), "boards": (123,),
     "finding": "这是看板第 2 条红中桌，只约了 19:30 后才可能开。代问晚到的调用未执行。后续看位提醒未安排，0022 没有占席。",
     "related": (("0102", "发起人", (117, 120), "创建该桌并占一席。"),
                 ("0402", "有条件的报名者", (124, 128), "查到同一桌后明确提出留位，但到店与时长条件未获确认。两次留位调用都被拒，没增加席位。"))},
)
WRITE_TOOLS = {"create_game", "join_game", "record_candidate_reply", "update_game_status"}
AGENT = "simulation-agent"


def rows(path: Path) -> list[dict]:
    """读取已持久到本机的 JSONL。"""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read(path: Path) -> dict:
    """打开完整的只读报告。"""
    return json.loads(path.read_text(encoding="utf-8"))


def stamp(value: str) -> datetime:
    """统一按原时刻转换到门店时区。"""
    return datetime.fromisoformat(value).astimezone(TZ)


def succeeded(tool: dict) -> bool:
    """用实际执行的成功回执识别写入和匹配。"""
    return bool(tool.get("called") and tool.get("allowed") and not tool.get("error"))


def has_game(tool: dict, game_id: str) -> bool:
    """只使用工具返回的同局标识建立关联。"""
    if not succeeded(tool):
        return False
    result = tool.get("result") or {}
    return (result.get("game", {}).get("game_id") == game_id or result.get("bound_game_id") == game_id
            or any(match.get("game", {}).get("game_id") == game_id for match in result.get("matches", ())))


def actor_name(value: str) -> str:
    """报表用模拟编号对应角色，避免把账号误当现实身份。"""
    return value.removeprefix("venue-sender-")


def digest(path: Path) -> str:
    """按原文件计算指纹供本机核对。"""
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


class Archive:
    """对照只读业务库、出站账本和演员事件，拒绝未送达的看板正文。"""

    def __init__(self, path: Path):
        self.path = path.resolve()
        chat = rows(self.path / "chat.jsonl")
        self.chat = {row["sequence"]: row for row in chat}
        self.chat_by_id = {row["message_id"]: row for row in chat}
        self.events = {row["message_id"]: row for row in rows(self.path / "events.jsonl") if row.get("message_id")}
        self.published = {message_id: row for row in rows(self.path / "board_events.jsonl")
                          if row["kind"] == "board_publication" and row["status"] == "finished"
                          for message_id in (row.get("result") or {}).get("delivered_board_ids", ())}
        with self._db("chat.sqlite3") as db:
            saved = [dict(row) for row in db.execute("SELECT * FROM venue_messages ORDER BY sequence")]
        if saved != chat:
            raise ValueError(f"{self.path.name} 的导出与实际收件账本不符")
        with self._db("agent.sqlite3") as db:
            self.snapshots = {row["external_message_id"]: json.loads(row["payload"])
                              for row in db.execute("SELECT * FROM runtime_group_board_snapshots")}
        self.source = {"run": self.path.name, "path": str(self.path),
                       "sha256": {name: digest(self.path / name) for name in
                                  ("chat.jsonl", "events.jsonl", "board_events.jsonl", "chat.sqlite3", "agent.sqlite3")}}

    def _db(self, filename: str):
        """只读且不创建 WAL/SHM，适用于已结束的归档。"""
        path = self.path / filename
        wal = path.with_name(path.name + "-wal")
        if wal.is_file() and wal.stat().st_size:
            raise ValueError(f"{filename} 尚有未合并写入，不能用作只读历史快照")
        db = sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)
        db.row_factory = sqlite3.Row
        return closing(db)

    def trace_context(self, receipt: dict) -> dict:
        """客人所见的来源采用归档演员决定及显式引用，不按话术猜认同桌。"""
        event = self.events.get(receipt["message_id"]) or {}
        return {"trace_id": event.get("channel_trace_id") or receipt["trace_id"],
                "caused_by": event.get("caused_by"), "quoted": receipt.get("quoted_message_id"),
                "event_id": event.get("event_id"), "tools": event.get("tool_results", ())}

    def seat_events(self, game_id: str) -> list[dict]:
        """只有同局成功写工具可以把询问者变成已占席参与者。"""
        writes = []
        for event in self.events.values():
            incoming = self.chat_by_id[event["message_id"]]
            for tool in event.get("tool_results", ()):
                if tool["name"] not in WRITE_TOOLS or not has_game(tool, game_id):
                    continue
                game = tool["result"]["game"]
                writes.append({"sequence": incoming["sequence"], "sent_at": incoming["sent_at"],
                    "trace_id": event["channel_trace_id"], "tool": tool["name"], "status": game["status"],
                    "organizer": actor_name(game["organizer_id"]), "seats_total": game["seats_total"],
                    "open": game["remaining_seats"],
                    "people": [{"customer": actor_name(person["customer_id"]), "seat_count": person["seat_count"],
                                "status": person["status"]} for person in game.get("participants", ())
                               if person["status"] in {"joined", "confirmed"}]})
        return sorted(writes, key=lambda row: (stamp(row["sent_at"]), row["sequence"]))

    def recruitment(self, game_id: str, cutoff: int) -> dict:
        """核对招募搜索和邀约草稿，不将候选或待审记录计成私聊。"""
        searches, created_drafts = [], {}
        for event in self.events.values():
            incoming = self.chat_by_id[event["message_id"]]
            if incoming["sequence"] > cutoff:
                continue
            for tool in event.get("tool_results", ()):
                if not succeeded(tool):
                    continue
                result = tool.get("result") or {}
                if tool["name"] == "search_customers" and result.get("bound_game_id") == game_id:
                    searches.append({"sequence": incoming["sequence"], "count": len(result["candidates"]),
                                     "trace_id": event["channel_trace_id"]})
                if tool["name"] == "create_invite_drafts":
                    created_drafts.update({draft["draft_id"]: draft for draft in result.get("drafts", ())
                                           if draft["game_id"] == game_id})
        with self._db("agent.sqlite3") as db:
            durable = {row["draft_id"]: json.loads(row["payload"]) for row in db.execute(
                "SELECT draft_id, payload FROM runtime_invite_drafts WHERE game_id = ?", (game_id,))}
        missing = set(created_drafts) - durable.keys()
        if missing:
            raise ValueError("原邀约草稿缺少持久记录")
        pending = [draft for key, draft in durable.items() if key in created_drafts and draft["status"] == "pending_approval"]
        delivery_seqs = [row["sequence"] for draft in pending for row in self.chat.values()
                         if row["direction"] == "outbound" and row["kind"] == "private"
                         and row["recipient_id"] == draft["customer_id"] and row["text"] == draft["message_text"]]
        if delivery_seqs:
            raise ValueError("仍待审的同局草稿在渠道看到了相同内容，须人工核对")
        return {"verified_queries": searches, "created_drafts_by_cutoff": len(created_drafts),
                "durably_pending_without_matching_receipt": len(pending)}

    def board(self, sequence: int, game_id: str, cutoff: int) -> dict:
        """看板原文同时核对正式任务、快照和群收件，明确显示当版行号。"""
        receipt = self.chat[sequence]
        key = receipt["message_id"]
        snapshot = self.snapshots[key]
        event = self.published[key]
        item, = [item for item in snapshot["items"] if item["game_id"] == game_id]
        if (receipt["kind"], receipt["direction"], receipt["sender_id"], receipt["text"]) != (
                "group", "outbound", AGENT, snapshot["rendered_text"]):
            raise ValueError("正式群看板与实际收件不符")
        archived, = [row for row in event["result"]["publication"]["archive_outputs"] if row["message_id"] == key]
        if any(archived[field] != receipt[field] for field in ("text", "sent_at", "recipient_id", "trace_id")):
            raise ValueError("正式群看板发送任务与实际收件不符")
        if stamp(snapshot["created_at"]) != stamp(receipt["sent_at"]):
            raise ValueError("看板快照时间与实际送达时间不符")
        return {"receipt": receipt, "snapshot_id": snapshot["snapshot_id"], "event_id": event["event_id"],
                "row": item, "after_cutoff": sequence > cutoff}

    def related(self, inbound_seqs: tuple[int, ...], customer: str, board_ids: set[str], game_id: str) -> dict:
        """获取其他当事人的原话及实际送达，整段须有同局工具或明确看板引用。"""
        exchange = []
        verified = []
        for sequence in inbound_seqs:
            incoming = self.chat[sequence]
            if incoming["direction"] != "inbound" or actor_name(incoming["sender_id"]) != customer:
                raise ValueError("同局对话发件人与指定模拟角色不符")
            context = self.trace_context(incoming)
            if any(has_game(tool, game_id) for tool in context["tools"]):
                verified.append({"sequence": sequence, "reason": "返回本局的工具回执", "trace_id": context["trace_id"]})
            if any(key in board_ids for key in (context["caused_by"], context["quoted"])):
                verified.append({"sequence": sequence, "reason": "演员所见或引用的同版群看板", "trace_id": context["trace_id"]})
            outgoing = [row for row in self.chat.values() if row.get("source_message_id") == incoming["message_id"]
                        and row["direction"] == "outbound" and row["conversation_id"] == incoming["conversation_id"]]
            exchange.extend([incoming, *outgoing])
        if not verified:
            raise ValueError(f"{customer} 没有与该桌关联的有效回执")
        return {"messages": sorted(exchange, key=lambda row: row["sequence"]), "linked_evidence": verified}


def build_cases(archives: dict[str, Archive], selected: set[str]) -> list[dict]:
    """沿所选原对话的时间和牌局 ID 取同局、当时与后续材料。"""
    result = []
    for spec in CASES:
        if spec["id"] not in selected:
            continue
        archive = archives[spec["run"]]
        cutoff = spec["focus"][-1]
        boards = [archive.board(seq, spec["game_id"], cutoff) for seq in spec["boards"]]
        board_ids = {board["receipt"]["message_id"] for board in boards}
        writes = archive.seat_events(spec["game_id"])
        for board in boards:
            board["seats"] = next((row for row in reversed(writes) if row["sequence"] <= board["receipt"]["sequence"]), None)
        related = []
        for customer, role, inbound, note in spec["related"]:
            related.append({"customer": customer, "role": role, "summary": note,
                            **archive.related(inbound, customer, board_ids, spec["game_id"])})
        result.append({**spec, "cutoff_sequence": cutoff, "original": [archive.chat[seq] for seq in spec["focus"]],
                       "delivered_boards": boards, "related_dialogues": related, "seat_changes": writes,
                       "recruitment": archive.recruitment(spec["game_id"], cutoff), "as_of_seats": next((row for row in reversed(writes) if row["sequence"] <= cutoff), None)})
    return result


def replay_summary(path: Path, label: str) -> dict:
    """和本轮通道账本对照原话、受控续段及实际送达看板，保持各项验收状态。"""
    proof = read(path)
    db_path = (path.parent / "chat.sqlite3").resolve()
    with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.row_factory = sqlite3.Row
        archived = {row["message_id"]: dict(row) for row in db.execute("SELECT * FROM venue_messages")}

    def receipt(row: dict | None) -> dict | None:
        """只渲染与沙盒实际投递账本相符的消息。"""
        if not row:
            return None
        saved = archived.get(row["message_id"])
        if not saved or any(saved.get(field) != row[field] for field in
                            ("text", "sent_at", "sender_id", "recipient_id", "kind", "direction")):
            raise ValueError(f"{path.parent.name} 的复验消息与通道收件不符")
        return saved

    delivery = receipt(proof.get("actual_delivery") or proof.get("actual_initial_private"))
    controlled = proof.get("controlled_full_table") or {}
    controlled_notice = receipt(controlled.get("actual_host_delivery"))
    controlled_notices = [receipt(row) for row in controlled.get("actual_deliveries", ())
                          if row["message_id"] != (controlled_notice or {}).get("message_id")]
    receipts = dict(proof.get("actual_receipts") or {})
    for channel_kind, key in (("smoke_questions", "question_receipts"), ("requester_update", "update_receipts")):
        if proof.get(key):
            receipts[channel_kind] = [item["receipt"] for item in proof[key]]
    receipts = {kind: [receipt(row) for row in (values if isinstance(values, list) else [values]) if row]
                for kind, values in receipts.items()}
    controlled_replies = []
    for answer in proof.get("synthetic_occupant_inputs") or []:
        incoming = archived.get(answer.get("incoming"))
        if (not incoming or incoming["sender_id"] != answer["recipient"] or incoming["text"] != answer["text"]
                or incoming["kind"] != "private" or incoming["direction"] != "inbound"):
            raise ValueError(f"{path.parent.name} 的受控回复没有匹配的入站回执")
        controlled_replies.append({"inbound": incoming,
                                  "outputs": [receipt(row) for row in (answer.get("response") or {}).get("archive_outputs", ())]})
    if host := proof.get("controlled_host_inbound"):
        controlled_replies.append({"inbound": receipt(host), "outputs": []})
    model_replies = []
    if proof.get("recipient_reply_mode") == "recipient_model":
        if proof.get("recipient_inbound"):
            model_replies.append(model_recipient_summary(
                receipt(proof["recipient_inbound"]), proof.get("recipient_round") or {},
                receipts.get("host_question", ()), outcome=proof.get("recipient_outcome"),
            ))
        inputs = proof.get("model_recipient_inputs") or []
        for role in proof.get("recipient_rounds") or ():
            incoming = next((item for item in inputs if item["recipient"] == role.get("recipient_id")
                             and item["question_id"] == role.get("caused_by")), None)
            model_replies.append(model_recipient_summary(
                receipt(incoming["receipt"]) if incoming else None, role, receipts.get("smoke_questions", ()),
                outputs=[receipt(row) for row in ((incoming or {}).get("response") or {}).get("archive_outputs", ())],
            ))
    board = proof.get("verified_board")
    if board and board.get("status") == "passed":
        evidence = board["evidence"]
        actual_board = receipt(evidence["receipt"])
        business_path = (path.parent / "agent.sqlite3").resolve()
        with closing(sqlite3.connect(business_path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
            snapshot = db.execute("SELECT payload FROM runtime_group_board_snapshots WHERE snapshot_id = ?",
                                  (evidence["snapshot_id"],)).fetchone()
        if not snapshot:
            raise ValueError(f"{path.parent.name} 的复验看板未找到持久快照")
        snapshot = json.loads(snapshot[0])
        if (snapshot["rendered_text"] != actual_board["text"] or snapshot["external_message_id"] != actual_board["message_id"]
                or actual_board["kind"] != "group" or actual_board["direction"] != "outbound"
                or evidence["row"] not in snapshot["items"] or stamp(snapshot["created_at"]) != stamp(actual_board["sent_at"])):
            raise ValueError(f"{path.parent.name} 的复验看板、行号或发送凭证不符")
        board = {**board, "evidence": {**evidence, "receipt": actual_board}}
    return {"label": label, "path": str(path.resolve()), "status": proof["status"], "original_turn_status": proof.get("original_turn_status"),
            "actual_delivery": delivery, "controlled_notice": controlled_notice, "controlled_notices": controlled_notices,
            "controlled_notice_status": controlled.get("status"), "controlled_notice_semantics": controlled.get("semantic_verdict"),
            "verified_board": board, "facts": proof.get("facts"), "write_checks": proof.get("hard_checks") or proof.get("checks"),
            "actual_replies": [receipt(row) for row in proof.get("actual_replies") or []],
            "actual_receipts": receipts, "controlled_replies": controlled_replies, "model_replies": model_replies}


def model_recipient_summary(inbound, role, questions, *, outputs=(), outcome=None) -> dict:
    """核对真实模型只响应自己的实际收件，分别保留入站原话、等待或执行异常。"""
    decision = role.get("decision") or {}
    action = decision.get("action") or {}
    question = next((row for row in questions if row["message_id"] == role.get("caused_by")), None)
    uid = role.get("recipient_id")
    if not question or question["recipient_id"] != uid:
        raise ValueError("模型顾客收件与实际代问的收件人不符")
    if inbound and (decision.get("source"), decision.get("status"), role.get("visible_receipt_verified"),
                    action.get("action"), action.get("text"), action.get("recipient_id"), action.get("kind"),
                    inbound["sender_id"], inbound["direction"]) != (
                    "model", "valid", True, "send", inbound["text"], inbound["recipient_id"], inbound["kind"],
                    uid, "inbound"):
        raise ValueError("模拟顾客回复与实际模型决定或通道入站不符")
    return {"recipient_id": uid, "inbound": inbound, "caused_by": question["message_id"], "outcome": outcome,
            "decision_action": action.get("action"), "decision_status": decision.get("status"),
            "outputs": [row for row in outputs if row["recipient_id"] == uid and row["kind"] == "private"]}


def tier_summary(path: Path) -> dict:
    """按整档审计和实收账本展示结果、群看板及每位模拟顾客的对话。"""
    report = read(path)
    audit_path = path.with_name("expansion_audit.json")
    gate = read(audit_path).get("rolling_expansion_acceptance", {}) if audit_path.is_file() else {}
    summary = {"path": str(path.resolve()), "status": report.get("status"), "gate": gate.get("status")}
    rolling = report.get("rolling_roles") or {}
    archive = Archive(path.parent)
    chats = list(archive.chat.values())
    actor_ids = {event["actor_id"] for event in archive.events.values()
                 if isinstance(event.get("actor_id"), str) and event["actor_id"].startswith("venue-sender-")}
    source_by_actor = {actor: {row["message_id"] for row in chats if row["sender_id"] == actor
                              and row["direction"] == "inbound" and row["kind"] == "group"} for actor in actor_ids}
    case_dialogues = []
    for actor in sorted(actor_ids):
        same_private = {actor, AGENT}
        thread = [row for row in chats if (
            row["kind"] == "private" and {row["sender_id"], row["recipient_id"]} == same_private
            or row["kind"] == "group" and (row["message_id"] in source_by_actor[actor]
                or row["direction"] == "outbound" and row["sender_id"] == AGENT
                and row.get("source_message_id") in source_by_actor[actor])
        )]
        if thread:
            case_dialogues.append({"customer": actor_name(actor), "messages": thread})
    boards, seat_writes = [], {}
    for receipt in chats:
        snapshot = archive.snapshots.get(receipt["message_id"])
        if not snapshot or receipt["message_id"] not in archive.published or not snapshot.get("items"):
            continue
        verified_rows = []
        for item in snapshot["items"]:
            game_id = item["game_id"]
            board = archive.board(receipt["sequence"], game_id, receipt["sequence"])
            if game_id not in seat_writes:
                seat_writes[game_id] = archive.seat_events(game_id)
            seats = next((row for row in reversed(seat_writes[game_id]) if row["sequence"] <= receipt["sequence"]), None)
            verified_rows.append({"row": board["row"], "seats": seats})
        boards.append({"receipt": receipt, "snapshot_id": snapshot["snapshot_id"], "rows": verified_rows})
    summary.update(targeted_users=report.get("targeted_users"), active_users=rolling.get("real_decision_actors"),
                   semantic_samples=len(report.get("semantic_samples") or []), failed_events=len(report.get("failed_events") or []),
                   dialogues=case_dialogues, boards=boards)
    return summary


CSS = """
:root{color-scheme:light;--ink:#192626;--muted:#506561;--navy:#103e3b;--mint:#e4f1e9;--wash:#f3f6f1;--paper:#fff;
--line:#dce6df;--umber:#78492f;--tan:#f7eee4;font-family:-apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif}
*{box-sizing:border-box}body{margin:0;color:var(--ink);background:var(--wash)}.wrap{width:min(1100px,100% - 36px);margin:auto}
.banner{padding:56px 0 43px;background:var(--navy);color:white}.banner p{color:#dcf2e7;margin:10px 0 0;max-width:75ch}
h1{font-size:clamp(28px,6vw,51px);letter-spacing:-.04em;margin:0;line-height:1.17}h2{font-size:clamp(20px,4.5vw,28px);margin:2px 0 12px}
h3{font-size:1.06rem;margin-top:0}nav{display:flex;flex-wrap:wrap;gap:8px;padding:20px 0}.pill{border:1px solid var(--line);
border-radius:7px;padding:7px 11px;background:var(--paper);color:var(--navy)}a{color:var(--navy)}.small,.trace{font-size:.82rem;color:var(--muted)}
.trace{overflow-wrap:anywhere}article{padding:26px;margin-bottom:20px;background:var(--paper);border:1px solid var(--line);border-radius:15px;scroll-margin-top:15px}
.grid{display:grid;grid-template-columns:minmax(0,1.15fr) minmax(0,1fr);gap:20px;align-items:start}.card{padding:16px;background:#f9fbf9;
border:1px solid var(--line);border-radius:11px}.bar{border-left:3px solid #3f7e73;padding:9px 13px;background:var(--mint);
border-radius:0 7px 7px 0}.dialogue{list-style:none;padding:0;margin:0}.message{border-top:1px solid var(--line);padding:9px 0}
.message:last-child{padding-bottom:0}.tag{font-size:.75rem;color:#215e54;background:var(--mint);padding:2px 6px;border-radius:5px;font-weight:650}
.after{color:var(--umber);background:var(--tan)}blockquote{margin:4px 0 1px;white-space:pre-wrap;line-height:1.55;overflow-wrap:anywhere}
pre{white-space:pre-wrap;overflow-wrap:anywhere;margin:9px 0 4px;line-height:1.55;background:#eaf3ee;padding:10px;border-radius:7px;
font:inherit}.content{display:grid;gap:11px}.people{background:#f9fbf9;border:1px solid var(--line);padding:11px;border-radius:8px;margin-top:10px}
details{margin-top:11px;border:1px solid var(--line);border-radius:8px;padding:9px 13px}summary{cursor:pointer;font-weight:650}.related{margin:19px 0 0}.replay{margin-top:14px}
footer{padding:0 0 36px}.tight{margin:4px 0}.muted{color:var(--muted)}.break-all{overflow-wrap:anywhere}code{font-size:.84em;overflow-wrap:anywhere}
@media(max-width:730px){.grid{grid-template-columns:1fr}.banner{padding:40px 0 30px}article{padding:15px}}
"""


def time_text(value: str) -> str:
    """显示 UTC+8，并在存在时保留秒和微秒。"""
    return stamp(value).strftime("%m-%d %H:%M:%S.%f").rstrip("0").rstrip(".") if stamp(value).microsecond else stamp(value).strftime("%m-%d %H:%M:%S")


def as_text(value) -> str:
    """HTML 中所有证据原文以文本展示。"""
    return escape(str(value))


def dialogue(messages: list[dict], cutoff: int) -> str:
    """用原始收件序号和本地时间展示聊天。"""
    pieces = []
    for row in messages:
        actor = "店家" if row["sender_id"] == AGENT else f"顾客 {actor_name(row['sender_id'])}"
        kind = "群聊" if row["kind"] == "group" else "私聊"
        after = ' <span class="tag after">主对话之后</span>' if row["sequence"] > cutoff else ""
        pieces.append(f'<li class="message"><span class="tag">{actor} · {kind}</span> '
                      f'<span class="small">#{row["sequence"]} · {time_text(row["sent_at"])}</span>{after}'
                      f'<blockquote>{as_text(row["text"])}</blockquote></li>')
    return '<ul class="dialogue">' + ''.join(pieces) + '</ul>'


def seat_text(row: dict | None) -> str:
    """公开占位数量和模拟当事人角色不混用。"""
    if row is None:
        return "本版前没有找到同局成功写入回执。"
    occupied = "、".join(f"{person['customer']} {'发起人' if person['customer'] == row['organizer'] else '参与者'} {person['seat_count']}席"
                        for person in row["people"])
    return f"{occupied}。已占 {row['seats_total'] - row['open']}/{row['seats_total']}，空 {row['open']} 席。"


def board_card(board: dict) -> str:
    """同时显示目标行、完整群原文和逐条回执标识。"""
    row = board["receipt"]
    phase = "主对话之后" if board["after_cutoff"] else "主对话时已可见"
    tag_class = "tag after" if board["after_cutoff"] else "tag"
    return (f'<div class="card"><p class="tight"><span class="{tag_class}">{phase}</span> '
            f'<span class="small">群消息 #{row["sequence"]} · {time_text(row["sent_at"])}</span></p>'
            f'<p class="tight"><strong>第 {board["row"]["item_no"]} 行</strong>　{as_text(board["row"]["rendered_text"])}</p>'
            f'<p class="tight small">{as_text(seat_text(board["seats"]))}</p>'
            f'<pre aria-label="群看板实际送达原文">{as_text(row["text"])}</pre>'
            f'<details class="trace"><summary>看板版本与发送凭证</summary>'
            f'<p>版本 <code>{as_text(board["snapshot_id"])}</code></p>'
            f'<p>发送 <code>{as_text(row["message_id"])}</code></p>'
            f'<p>任务 <code>{as_text(board["event_id"])}</code></p></details></div>')


def result_label(status: str | None) -> str:
    """将真实运行状态显示成便于阅读的结果。"""
    return {"passed": "通过", "pass": "通过", "failed": "失败", "fail": "失败",
            "inconclusive": "待定", "prepared_only": "仅离线准备"}.get(status, status or "未出结果")


def replay_card(replay: dict) -> str:
    """将历史复验与受控满桌通知和原样本隔开呈现。"""
    delivery, notice = replay["actual_delivery"], replay["controlled_notice"]
    parts = [f'<div class="card replay"><h3>{as_text(replay["label"])}</h3>'
             f'<p class="tight">复验结果 {as_text(result_label(replay["status"]))}</p>']
    actual = replay["actual_replies"] or ([delivery] if delivery else [])
    for index, reply in enumerate(actual, 1):
        if reply:
            parts.append(f'<p class="small tight">原话第 {index} 轮店家实发 · {time_text(reply["sent_at"])}</p>'
                         f'<blockquote>{as_text(reply["text"])}</blockquote>')
    if notice:
        parts.append(f'<p class="small tight">受控补三席后的实际私聊 · {time_text(notice["sent_at"])} · '
                     f'独立语义复验 {as_text(result_label(replay["controlled_notice_semantics"]))}</p>'
                     f'<blockquote>{as_text(notice["text"])}</blockquote>')
    for peer_notice in replay["controlled_notices"]:
        parts.append(f'<p class="small tight">同局实际私聊 · 顾客 {as_text(actor_name(peer_notice["recipient_id"]))} · '
                     f'{time_text(peer_notice["sent_at"])}</p><blockquote>{as_text(peer_notice["text"])}</blockquote>')
    if board := replay.get("verified_board"):
        if board["status"] == "passed":
            parts.append(board_card(board["evidence"]))
        else:
            parts.append(f'<p class="small">群看板实际送达复验 {as_text(result_label(board["status"]))}。</p>')
    labels = {"host_question": "向原桌牌友实际代问", "requester_decision_update": "给询局人回告原桌协商结果",
              "requester_eta_reminder": "到点复查后实际私聊提醒", "smoke_questions": "向原桌参与人实际代问",
              "requester_update": "给询局人回告烟况"}
    for kind, receipts in replay["actual_receipts"].items():
        for row in receipts:
            recipient = actor_name(row["recipient_id"])
            parts.append(f'<p class="small tight">{as_text(labels.get(kind, "实际送达"))} · '
                         f'顾客 {as_text(recipient)} · {time_text(row["sent_at"])}</p>'
                         f'<blockquote>{as_text(row["text"])}</blockquote>')
    for model_reply in replay["model_replies"]:
        incoming = model_reply["inbound"]
        customer = as_text(actor_name(model_reply["recipient_id"]))
        if incoming:
            parts.append(f'<p class="small tight">模型顾客收件后回复 · 顾客 {customer} · '
                         f'{time_text(incoming["sent_at"])}</p><blockquote>{as_text(incoming["text"])}</blockquote>')
        elif model_reply["decision_status"] == "valid" and model_reply["decision_action"] in {"wait", "leave"}:
            parts.append(f'<p class="small">顾客 {customer} 收件后这轮未回话。</p>')
        else:
            parts.append(f'<p class="small">顾客 {customer} 这轮未取得回复回执。</p>')
        for reply in model_reply["outputs"]:
            parts.append(f'<p class="small tight">店家实际送达 · {time_text(reply["sent_at"])}</p>'
                         f'<blockquote>{as_text(reply["text"])}</blockquote>')
        if model_reply["outcome"] == "pending":
            parts.append('<p class="small">老板侧的协商结果仍待确认。</p>')
    for item in replay["controlled_replies"]:
        incoming = item["inbound"]
        parts.append(f'<p class="small tight">实际提交的受控顾客答复 · 顾客 {as_text(actor_name(incoming["sender_id"]))} · '
                     f'{time_text(incoming["sent_at"])}</p><blockquote>{as_text(incoming["text"])}</blockquote>')
        for response in item["outputs"]:
            if response["recipient_id"] == incoming["sender_id"] and response["kind"] == "private":
                parts.append(f'<p class="small tight">店家实际送达 · {time_text(response["sent_at"])}</p>'
                             f'<blockquote>{as_text(response["text"])}</blockquote>')
    if not any(actual) and not any(replay["actual_receipts"].values()) and not notice and not replay["verified_board"]:
        parts.append('<p class="small">可用报告中无实际送达回执。</p>')
    parts.append(f'<p class="trace">本机报告 <code>{as_text(replay["path"])}</code></p></div>')
    return ''.join(parts)


def render(report: dict) -> str:
    """产生无需外部资源的 HTML，保留原档与定向复验的证据边界。"""
    header = ('''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>同一张麻将桌发生了什么</title>
<style>''' + CSS + '''</style></head><body><header class="banner"><div class="wrap"><h1>同一张麻将桌发生了什么</h1>
<p>沙盒对话对应的群看板、占席和其他模拟顾客原话。时间为门店当地时间 UTC+8。原运行、定向复验和整档审计各自保留回执。</p>
</div></header><main class="wrap"><nav aria-label="跳到样本">''')
    output = [header]
    for case in report["cases"]:
        output.append(f'<a class="pill" href="#figure-{case["id"]}">图 {case["id"]} · {as_text(case["title"])}</a>')
    if report["tier_reports"]:
        output.append('<a class="pill" href="#tier-results">整档对话与看板</a>')
    output.append('</nav>')
    for case in report["cases"]:
        cutoff = case["cutoff_sequence"]
        output.append(f'<article id="figure-{case["id"]}"><p class="small tight">图 {case["id"]} · {case["run"]} · 顾客 {case["customer"]}</p>'
                      f'<h2>{as_text(case["title"])}</h2><p class="bar">{as_text(case["finding"])}</p>'
                      f'<p class="people"><strong>主对话结束时的席位</strong>　{as_text(seat_text(case["as_of_seats"]))}</p>'
                      f'<div class="grid"><section class="card"><h3>主对话实际送达</h3>{dialogue(case["original"], cutoff)}</section>'
                      f'<section><h3>同一局实际发布的群看板</h3><div class="content">')
        output.extend(board_card(board) for board in case["delivered_boards"])
        output.append(f'</div></section></div><section class="related"><h3>同桌相关模拟顾客的实际对话</h3>')
        for person in case["related_dialogues"]:
            links = "；".join(f'#{item["sequence"]} {item["reason"]} {item["trace_id"]}' for item in person["linked_evidence"])
            output.append(f'<details open><summary>{person["customer"]} · {as_text(person["role"])}</summary>'
                          f'<p class="small">{as_text(person["summary"])}</p>{dialogue(person["messages"], cutoff)}'
                          f'<p class="trace">{as_text(links)}</p></details>')
        output.append('</section>')
        recruitment = case["recruitment"]
        if recruitment["verified_queries"] or recruitment["created_drafts_by_cutoff"]:
            counts = "、".join(f'{item["count"]} 人' for item in recruitment["verified_queries"])
            query_note = f"实际候选查询结果 {counts}。" if counts else ""
            draft_count = recruitment["durably_pending_without_matching_receipt"]
            draft_note = f"{draft_count} 份草稿仍待审，收件账本中未见这些草稿的送达。" if draft_count else ""
            if query_note or draft_note:
                output.append(f'<p class="people"><strong>招募记录</strong>　{query_note}{draft_note}</p>')
        if replay := report["replays"].get(case["id"]):
            output.append(replay_card(replay))
        output.append(f'<p class="trace">同局凭证 <code>{as_text(case["game_id"])}</code></p></article>')
    if report["tier_reports"]:
        output.append('<article id="tier-results"><h2>整档对话与看板</h2>')
        for tier in report["tier_reports"]:
            output.append(f'<p>{as_text(tier["targeted_users"] or "人数未记录")} 人档 · 运行 {as_text(result_label(tier["status"]))}'
                          f' · 扩容门槛 {as_text(result_label(tier["gate"]))}</p>'
                          f'<p class="small">实际由模型扮演的顾客 {as_text(tier["active_users"])}，'
                          f'语义抽样 {tier["semantic_samples"]}，失败事件 {tier["failed_events"]}。</p>'
                          f'<p class="trace">{as_text(tier["path"])}</p>')
            output.append(f'<h3>模拟顾客与店家的实际对话 · {len(tier["dialogues"])} 人</h3>')
            for item in tier["dialogues"]:
                body = dialogue(item["messages"], item["messages"][-1]["sequence"])
                output.append(f'<details><summary>顾客 {as_text(item["customer"])} · {len(item["messages"])} 条</summary>{body}</details>')
            output.append(f'<h3 class="related">群看板 · {len(tier["boards"])} 次实际送达</h3>')
            for board in tier["boards"]:
                receipt = board["receipt"]
                details = ''.join(f'<p class="small">第 {row["row"]["item_no"]} 行 · {as_text(seat_text(row["seats"]))}</p>'
                                  for row in board["rows"])
                output.append(f'<details><summary>群消息 #{receipt["sequence"]} · {time_text(receipt["sent_at"])}</summary>'
                              f'<pre>{as_text(receipt["text"])}</pre>{details}'
                              f'<p class="trace"><code>{as_text(board["snapshot_id"])}</code></p></details>')
        output.append('</article>')
    output.append('<footer><details class="trace"><summary>本机原始归档及指纹</summary>')
    for name, source in report["sources"].items():
        output.append(f'<p>{as_text(name)} · {as_text(source["path"])}</p>')
        output.extend(f'<p><code>{as_text(file)} · {as_text(value)}</code></p>' for file, value in source["sha256"].items())
    output.append('</details></footer></main></body></html>')
    return '\n'.join(output) + '\n'


def main() -> int:
    """生成新的静态 HTML，附可复用 JSON，所有原始归档按只读打开。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rev10", type=Path, default=DEFAULT_RUNS["Rev10"])
    parser.add_argument("--rev12", type=Path, default=DEFAULT_RUNS["Rev12"])
    parser.add_argument("--smoke-replay", type=Path, default=DEFAULT_SMOKE)
    parser.add_argument("--lookup-replay", type=Path)
    parser.add_argument("--create-replay", type=Path)
    parser.add_argument("--late-replay", type=Path)
    parser.add_argument("--case", action="append", choices=[spec["id"] for spec in CASES],
                        help="只显示指定的原对话，可重复传入")
    parser.add_argument("--tier-report", action="append", default=[], type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    selected = set(args.case or (spec["id"] for spec in CASES))
    required = {spec["run"] for spec in CASES if spec["id"] in selected}
    archives = {key: Archive(path) for key, path in (("Rev10", args.rev10), ("Rev12", args.rev12)) if key in required}
    replays = {}
    for key, label, path in (("1", "0146 原话定向复验", args.lookup_replay),
                             ("2", "0146 原话定向复验与受控满桌", args.create_replay),
                             ("3", "0103 原话定向复验", args.smoke_replay),
                             ("4", "0022 两轮原话与到点提醒复验", args.late_replay)):
        if path and key in selected:
            replays[key] = replay_summary(path, label)
    report = {"sources": {key: archive.source for key, archive in archives.items()}, "cases": build_cases(archives, selected),
              "replays": replays, "tier_reports": [tier_summary(path) for path in args.tier_report]}
    output = args.output.resolve()
    if output.exists() or output.with_suffix(".json").exists() or any(output.is_relative_to(archive.path) for archive in archives.values()):
        raise ValueError("请使用原归档以外且尚未存在的新文件名")
    with output.open("x", encoding="utf-8") as stream:
        stream.write(render(report))
    with output.with_suffix(".json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
