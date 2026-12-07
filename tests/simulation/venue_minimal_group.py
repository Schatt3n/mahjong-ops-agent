"""四位顾客已分别占席后的独立小群确认，只根据实收原话作结论。"""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import timedelta
import json

from mahjong_agent_runtime.customer_visible_contract import customer_visible_text_contract_violations
from mahjong_agent_runtime.domains.game_commitments import active_game_participant_ids
from mahjong_agent_runtime.domains.invitation_policy import invite_duration_terms
from mahjong_agent_runtime.domains.stake_values import format_number
from mahjong_agent_runtime.group_chat.board_engine import BoardEngine
from mahjong_agent_runtime.llm import completion_diagnostics, model_response_source
from mahjong_agent_runtime.models import DEFAULT_TZ, GameStatus

from .venue_actors import ActorContext
from .venue_channel import AGENT_ID, MessageEnvelope
from .venue_scenario import VENUE
from .venue_table_group import StaleTableGroupRoster


_OUTBOUND_REVIEW = (
    "核对这家麻将馆的小群短消息。它必须符合所给的牌局条件和已实际送达的确认。"
    "邀大家确认时不能说已确认、已开或有确定包厢。结论只有四位都明确同意才可说定好了。"
    "未确认时可说明先不要出发，不能暗示已经开打。勿加入身份、内部信息或未经证实的事实。"
    '只返回 JSON {"approved":true或false}。'
)
_VOTE_REVIEW = (
    "只按四位顾客实际收到的同一份群内提议及实际回复核对。"
    "accept 仅限本人明确同意这一版所有条件，例如紧接明确提议说「行」「都可以」「我准时到」。"
    "decline 是本人明确不接受其中任何条件、赶不上或另提条件。"
    "附条件、疑问、只报大概到店或响应别人的发言，用 unclear。没有实收的回复不能补票。"
    '只返回 JSON {"votes":{"实际回复消息编号":"accept|decline|unclear"}}。'
)
_SMOKE_TEXT = {"no_smoking": "无烟", "smoking": "有烟", "any": "烟都行"}


def _outbound_review(client, trace_id, *, terms, text, stage, agreed):
    """文案经独立模型和固定末端过滤全部通过才交沙盒通道。"""
    result, audit = _review(client, _OUTBOUND_REVIEW, {
        "stage": stage, "table_terms": terms, "text": text, "all_four_confirmed": agreed,
    }, trace_id)
    violations = customer_visible_text_contract_violations(text)
    audit["terminal_violations"] = violations
    return result == {"approved": True} and not violations, audit


def _review(client, prompt, payload, trace_id):
    """保留真实原文与调用证据，异常时不能把未核验发言计作同意。"""
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]
    try:
        raw = client.complete(messages, trace_id=trace_id, timeout_seconds=35)
    except Exception as exc:
        return {}, {"input": payload, "error": type(exc).__name__, "diagnostics": completion_diagnostics(exc)}
    audit = {"input": payload, "raw": str(raw), "response_source": model_response_source(
        raw, trace_id=trace_id, step_index=1)}
    try:
        result = json.loads(str(raw))
    except (TypeError, ValueError):
        return {}, audit
    if not isinstance(result, dict) or (audit["response_source"] or {}).get("http_response_complete") is not True:
        return {}, audit
    return result, audit


def _facts(game):
    """只投影已登记的公开条件，默认门店地点不代表已安排到某个包厢。"""
    requirement = game.requirement
    return {
        "start_at": game.planned_start_at.astimezone(DEFAULT_TZ).isoformat(),
        "venue": VENUE["name"].removesuffix("（模拟）"),
        "gameplay": BoardEngine._display_game_name(requirement),
        "stake": BoardEngine._display_stake(requirement),
        "smoke": _SMOKE_TEXT.get(requirement.get("smoke_preference")),
        "duration_hours": invite_duration_terms(game)["duration_hours"],
    }


def confirm_group(*, store, channel, game, people, actor, reviewer, at, checkpoint) -> dict:
    """由四位已占席的模型角色实际确认固定时间和桌况，只在同版全员实收后发结论。"""
    current = store.require_game(game.game_id)
    audience = frozenset(people)
    if (len(audience) != 4 or current.status != GameStatus.READY or current.remaining_seats() != 0
            or active_game_participant_ids(current) != audience or current.seat_summary()["anonymous_seat_count"]
            or any(person.sender_id != uid for uid, person in people.items())
            or current.actual_started_at is not None or current.planned_start_at is None
            or at < current.updated_at or at + timedelta(seconds=50) >= current.planned_start_at):
        raise ValueError("小群确认要求原局四位具名顾客已占席且仍有发言时间")
    terms = _facts(current)
    if not terms["smoke"] or terms["gameplay"] == "玩法待确认" or terms["stake"] == "档位待定":
        raise ValueError("开小群前须先确认玩法、档位与烟况")
    client = getattr(reviewer, "client", reviewer)
    group = channel.open_table_group(current.game_id, at=at)
    if group.member_ids(at=at) != {AGENT_ID, *audience}:
        raise ValueError("小群名册与原局不一致")
    revision = group.roster_revision(at=at)
    report: dict = {"game_id": current.game_id, "room_id": group.room_id, "status": "opened", "passed": False,
                    "terms": terms, "roster": sorted(audience), "role_decisions": {}, "role_receipts": {},
                    "proposal_receipt": None, "final_receipt": None, "votes": {}, "reviews": {}}

    def record():
        """保留每次实收和独立决策，阻塞时也能查看部分链路。"""
        if checkpoint is not None:
            checkpoint(deepcopy(report))

    def unchanged(at_):
        """模型调用期间席位或条件可能变化，交付前重新绑定原提议。"""
        latest = store.require_game(current.game_id)
        try:
            group.require_current_delivery_roster(at=at_)
        except StaleTableGroupRoster:
            return False
        return (latest.status == GameStatus.READY and latest.actual_started_at is None
                and latest.planned_start_at is not None and _facts(latest) == terms
                and group.roster_revision(at=at_) == revision and active_game_participant_ids(latest) == audience)

    record()
    start = current.planned_start_at.astimezone(DEFAULT_TZ)
    when = start.strftime("%H:%M" if start.date() == at.astimezone(DEFAULT_TZ).date() else "%m月%d日 %H:%M")
    duration = f"，打{format_number(terms['duration_hours'])}小时" if terms["duration_hours"] else "，打多久还没定"
    proposal_text = f"{when}，{terms['venue']}，{terms['gameplay']}{terms['stake']}，{terms['smoke']}{duration}。大家都行吗？"
    prefix = f"minimal-table-confirm:{current.game_id}"
    approved, audit = _outbound_review(client, prefix + ":review-proposal", terms=terms,
                                      text=proposal_text, stage="proposal", agreed=False)
    report["reviews"]["proposal"] = audit
    if not approved:
        report["status"] = "proposal_review_rejected"
        record()
        return report
    if not unchanged(at):
        report["status"] = "table_changed"
        record()
        return report
    proposal_id = prefix + ":proposal"
    proposal = channel.send_table(MessageEnvelope(proposal_id, AGENT_ID, proposal_text, at, "group", group.room_id))
    if (set(proposal.recipient_ids) != audience or proposal.roster_revision != revision
            or any(group.received(uid, proposal_id) != proposal for uid in audience)):
        raise ValueError("单一确认提议须实际送达四名在席顾客")
    report["proposal_receipt"] = group.archive_row(proposal)
    report["status"] = "proposal_delivered"
    record()

    def decide(uid, person, reply_at):
        """各自根据同一份实收提议作答，实际群消息仍按时刻顺序交付。"""
        receipt = group.received(uid, proposal_id)
        history = [row for row in channel.events_for(uid)
                   if row["kind"] == "private" or row.get("room_id") == group.room_id]
        details = {"case_intent": (
            "老板刚在你这桌的小群问大家是否都接受这一整份条件。只按你本人的时间、偏好和实际收到的消息来决定。"
            "都可以才同意。有一项不合适就直说，拿不准也可以问或先不答。用微信短句。"
        )}
        return actor.decide(ActorContext(person, reply_at.isoformat(), history=history,
            events=[{"kind": "table_group_confirmation", "caused_by": receipt.message.message_id, "details": details}],
            private_targets=(), group_targets=(group.room_id,)), trace_id=f"{prefix}:actor:{uid}")
    stamps = {uid: at + timedelta(seconds=offset * 10) for offset, uid in enumerate(people, 1)}
    with ThreadPoolExecutor(max_workers=len(audience)) as pool:
        choices = {uid: pool.submit(decide, uid, person, stamps[uid]) for uid, person in people.items()}
        decisions = {uid: choice.result() for uid, choice in choices.items()}
    for uid, decision in decisions.items():
        reply_at = stamps[uid]
        report["role_decisions"][uid] = decision.to_dict()
        action = decision.action
        if (decision.source == "model" and decision.status == "valid"
                and (decision.response_source or {}).get("http_response_complete") is True
                and action is not None and action.action == "send" and action.kind == "group"
                and action.recipient_id == group.room_id and action.text):
            actual = channel.send_table(MessageEnvelope(f"{prefix}:reply:{uid}", uid, action.text,
                reply_at, "group", group.room_id, action.quote_message_id))
            if actual.roster_revision != revision or group.received(AGENT_ID, actual.message.message_id) != actual:
                raise ValueError("只能采集同一群提议实际送达店家的本人表态")
            report["role_receipts"][uid] = group.archive_row(actual)
        record()

    texts = {row["message_id"]: row["text"] for row in report["role_receipts"].values()
             if row["quoted_message_id"] in (None, proposal_id)}
    reviewed, vote_audit = _review(client, _VOTE_REVIEW, {"proposal": proposal_text, "replies": texts},
                                   prefix + ":review-votes") if texts else ({}, {})
    report["reviews"]["votes"] = vote_audit
    votes = reviewed.get("votes")
    if (set(reviewed) == {"votes"} and isinstance(votes, dict) and set(votes) == set(texts)
            and all(vote in ("accept", "decline", "unclear") for vote in votes.values())):
        report["votes"] = {uid: votes.get(row["message_id"], "unclear") for uid, row in report["role_receipts"].items()}
    final_at = at + timedelta(seconds=50)
    if not unchanged(final_at):
        report["status"] = "table_changed"
        record()
        return report
    agreed = set(report["votes"]) == audience and set(report["votes"].values()) == {"accept"}
    final_text = f"都确认了，就按{when}来哈。" if agreed else "还没都确认，先别出发。"
    approved, audit = _outbound_review(client, prefix + ":review-conclusion", terms=terms, text=final_text,
                                      stage="conclusion", agreed=agreed)
    report["reviews"]["conclusion"] = audit
    if not approved:
        report["status"] = "conclusion_review_rejected"
        record()
        return report
    if not unchanged(final_at):
        report["status"] = "table_changed"
        record()
        return report
    last_reply = next(reversed(report["role_receipts"].values()), None)
    final = channel.send_table(MessageEnvelope(prefix + ":conclusion", AGENT_ID, final_text,
        final_at, "group", group.room_id), source_message_id=last_reply["message_id"] if last_reply else None)
    delivered = set(final.recipient_ids) == audience and all(
        group.received(uid, final.message.message_id) == final for uid in audience)
    report["final_receipt"] = group.archive_row(final)
    report["checks"] = {"same_proposal_delivered_to_four": True,
        "four_actual_model_replies": set(report["role_receipts"]) == audience,
        "all_four_confirmed": agreed, "conclusion_delivered_to_four": delivered}
    report["passed"] = all(report["checks"].values())
    report["status"] = "confirmed" if report["passed"] else "waiting_for_confirmation"
    record()
    return report
