"""把晚到征询、原桌联系人答复和回告绑定，禁止征询过程写席位或开场。"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta
from hashlib import sha256
import json
import re
from typing import TYPE_CHECKING, Any

from .domains.delivered_game_offer import DELIVERED_GAME_OFFER, delivered_reference_matches_game
from .domains.game_commitments import active_game_participant_ids
from .domains.game_domain import OPENING_NOT_BEFORE, START_KIND_ASAP_WHEN_FULL, flexible_opening_not_before
from .domains.game_participants import participation_table_terms
from .domains.model_context import has_agreed_game_duration
from .domains.negotiation_reply_binding import matches_delivered_negotiation_reply
from .domains.table_availability_authorization import customer_arrival_clock_evidence
from .models import DEFAULT_TZ, ConversationRole, Game, GameStatus, ScheduledAgentTask, ScheduledTaskStatus, StateTransition, ToolResult, now

if TYPE_CHECKING:
    from .stores import AgentStore


LATE_ARRIVAL_QUESTION_TASK_TYPE = "late_arrival_question"
LATE_ARRIVAL_UPDATE_TASK_TYPE = "late_arrival_update"
TABLE_ETA_REMINDER_TASK_TYPE = "table_eta_reminder"
TABLE_ETA_REMINDER_CONDITIONS = ("not_ready", "no_seat", "not_ready_or_no_seat")
_ETA_REMINDER_GRACE = timedelta(minutes=10)
_ACTIVE_QUESTION_STATUSES = {ScheduledTaskStatus.PENDING, ScheduledTaskStatus.PROCESSING, ScheduledTaskStatus.COMPLETED}
_ORIGIN_LINK_TYPES = {"origin", "private_switch_created", "private_board_created"}
_ARRIVAL_QUESTION = re.compile(
    r"(?:^|[。！？!?，,])\s*(?:那(?:你)?|你)?\s*(?:大概|预计)?\s*几点\s*"
    r"(?:能|会|可以)?\s*(?:到店|到场|过来|到)[？?]\s*$"
)


class LateArrivalLookupRequired(ValueError):
    """本轮尚无准确查桌凭据，事务计划在安排任何征询之前退出。"""


class LateArrivalClockRequired(ValueError):
    """没有本人支持的同一到店钟点，不能替本人向第三方转述。"""


class LateArrivalAlreadySeated(ValueError):
    """本人已占座，当前工具无需也不能再按新候选人发起征询。"""


def _aware(value: Any) -> datetime | None:
    """只接受明确时区的时间，不由服务端为模型猜测日期或时区。"""
    try:
        at = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None
    return at.astimezone(DEFAULT_TZ) if at.utcoffset() is not None else None


def _private_input(turn, sender_id: str) -> bool:
    """只以存库的本人有效私聊作证，系统任务和撤回消息不能发起或同意协商。"""
    if turn is None or turn.role != ConversationRole.USER or turn.sender_id != sender_id:
        return False
    meta = turn.metadata
    return bool(meta.get("source_message_id") and not (
        meta.get("source") in {"group", "group_private_continuation"} or meta.get("is_room")
        or meta.get("room_id") or meta.get("group_topic_source") or meta.get("context_invalidated")
        or meta.get("self_message") or meta.get("system_trigger") or meta.get("internal_event")
        or meta.get("input_source") == "system_trigger"
    ))


def _same_turn_evidence(store, conversation_id: str, sender_id: str, trace_id: str, game_id: str):
    """读本人本轮私聊及最新精确查询，单独保留来话以判断已确认席位。"""
    source = None
    latest_search = None
    for turn in reversed(store.recent_turns(conversation_id, limit=60)):
        if turn.trace_id != trace_id or turn.metadata.get("context_invalidated"):
            continue
        if source is None and _private_input(turn, sender_id):
            source = turn
        if latest_search is not None or turn.role != ConversationRole.TOOL:
            continue
        try:
            results = json.loads(turn.content)
        except (ValueError, TypeError):
            continue
        if isinstance(results, list):
            latest_search = next((row for row in reversed(results) if isinstance(row, dict)
                and row.get("name") == "search_current_games" and row.get("called") is True
                and row.get("allowed") is True and not row.get("error")), None)
    result = latest_search.get("result") if latest_search else None
    matches = result.get("matches") if isinstance(result, dict) and not result.get("selection_truncated") else None
    match = matches[0] if isinstance(matches, list) and len(matches) == 1 else None
    game = match.get("game") if isinstance(match, dict) and match.get("match_kind") == "exact" else None
    if not isinstance(game, dict) or game.get("game_id") != game_id:
        return source, None, None
    return source, game, result.get("lookup_scope")


def _contacts(game: Game) -> list[str]:
    """每个已承诺座位方由其登记联系人答复；桌主始终负责自己的决定。"""
    return sorted({game.organizer_id} | {
        party.contact_id for party in game.parties if party.status in {"joined", "confirmed"} and party.contact_id
    })


def _has_delivered_arrival_question(store, game: Game, source, *, conversation_id: str, sender_id: str) -> bool:
    """只有实际送达且绑定同一桌的最后一条问话能解释本人的钟点短答。"""
    turns = store.recent_turns(conversation_id, limit=60)
    index = next((i for i, turn in enumerate(turns) if turn.role == ConversationRole.USER
                  and turn.trace_id == source.trace_id and turn.sender_id == sender_id
                  and turn.metadata.get("source_message_id") == source.metadata["source_message_id"]), 0)
    prior = next((turn for turn in reversed(turns[:index]) if turn.role == ConversationRole.USER or
                  (turn.role == ConversationRole.ASSISTANT and turn.metadata.get("delivery_status") == "delivered")), None)
    if prior is None or prior.role != ConversationRole.ASSISTANT or prior.metadata.get("context_invalidated"):
        return False
    source_task = source.metadata.get("task_context_id")
    if source_task and source_task != prior.metadata.get("task_context_id"):
        return False
    reference = prior.metadata.get(DELIVERED_GAME_OFFER)
    return bool(isinstance(reference, dict) and delivered_reference_matches_game(reference, game=game, recipient_id=sender_id)
                and _ARRIVAL_QUESTION.search(prior.content))


def _terms(game: Game) -> dict:
    """同一轮征询固定牌局条件与现有承诺方，任何改期或承诺变动都会使旧同意失效。"""
    value = participation_table_terms(game)
    value["planned_end_at"] = game.planned_end_at.isoformat() if game.planned_end_at else None
    value["claimed_seats"] = game.seats_total - game.remaining_seats()
    value["roster"] = sorted(
        [party.contact_id, party.seat_count, sorted(party.known_member_ids)]
        for party in game.parties if party.status in {"joined", "confirmed"}
    )
    for field in ("duration_hours", "duration", OPENING_NOT_BEFORE):
        if field in game.requirement:
            value["terms"][field] = game.requirement[field]
    return value


def _actionable(game: Game, arrival_at: datetime, at: datetime) -> bool:
    """仍在招募且确实需要商量晚到，过期与实际开打由权威牌局状态保护。"""
    if (game.status not in {GameStatus.FORMING, GameStatus.INVITING}
            or game.actual_started_at or game.remaining_seats() <= 0
            or game.requirement.get("recruitment_mode") == "board_only"
            or (game.expires_at is not None and game.expires_at <= at)):
        return False
    if game.requirement.get("start_time_kind") == START_KIND_ASAP_WHEN_FULL:
        opening_floor = flexible_opening_not_before(game.requirement)
        # 时间下界只说明不早于何时，不能从是否愿意等推导约定开场或散场。
        return (game.planned_start_at is None and (opening_floor is None or opening_floor < arrival_at)
                and (game.planned_end_at is None or arrival_at < game.planned_end_at))
    return bool(game.planned_start_at and game.planned_start_at < arrival_at
                and game.planned_end_at and arrival_at < game.planned_end_at)


def _contact(store, customer_id: str, channel: str, conversation_id: str | None = None):
    """在既有可私聊身份内选联系人，不接受模型提供的外部地址。"""
    profile = store.customers.get(customer_id)
    identity = store.get_channel_identity_for_customer(customer_id, channel=channel)
    if (not identity or identity.customer_id != customer_id or not identity.can_private_message
            or not identity.private_conversation_id or profile and profile.no_contact
            or conversation_id is not None and identity.private_conversation_id != conversation_id):
        return None
    return identity


def _candidate_private_routes(store, game: Game, candidate_id: str, conversation_id: str, *, room_id=None):
    """只借用这桌确有关系且仍授权外发的来源渠道，私聊对象由收件人身份决定。"""
    for link in sorted(store.game_conversation_links(game_id=game.game_id), key=lambda link: link.room_id):
        if link.link_type not in _ORIGIN_LINK_TYPES or room_id is not None and link.room_id != room_id:
            continue
        policy = store.get_group_room_policy(link.room_id)
        if not policy or not policy.managed or not policy.board_enabled or not policy.outbound_enabled:
            continue
        if candidate := _contact(store, candidate_id, policy.channel, conversation_id):
            yield policy, candidate


def _route(store, game: Game, candidate_id: str, candidate_conversation_id: str, *, room_id: str | None = None):
    """同一授权牌局来源渠道须能联系所有责任方，联系不齐便不能给出整桌同意。"""
    accounts = _contacts(game)
    if not game.organizer_id or candidate_id in accounts:
        return None
    for policy, candidate in _candidate_private_routes(store, game, candidate_id, candidate_conversation_id, room_id=room_id):
        contacts = {account: _contact(store, account, policy.channel) for account in accounts}
        if all(contacts.values()):
            return policy, candidate, contacts
    return None


def _base_payload(game, policy, candidate, contacts, source, arrival_at: datetime, *, approximate: bool) -> dict:
    """响应的稳定锚点覆盖候选人、整桌条件和到店约定，同方案重投复用原沟通。"""
    value = {
        "room_id": policy.room_id,
        "candidate_id": candidate.customer_id,
        "candidate_conversation_id": candidate.private_conversation_id,
        "arrival_at": arrival_at.isoformat(),
        "table_terms": _terms(game),
        "required_contact_ids": sorted(contacts),
        **({"arrival_is_estimate": True} if approximate else {}),
    }
    digest = sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    expiry = min(bound for bound in (arrival_at, game.planned_end_at, game.expires_at) if bound is not None)
    return {**value, "negotiation_id": f"late-arrival:{digest}", "source_message_id": source.metadata["source_message_id"],
            "source_trace_id": source.trace_id, "expires_at": expiry.isoformat()}


def _question(payload, game, contact, at) -> ScheduledAgentTask:
    """每位联系人单独收到最小问题，后端任务键承担重复发起的幂等。"""
    suffix = sha256(contact.customer_id.encode()).hexdigest()[:24]
    task_id = f"{payload['negotiation_id']}:question:{suffix}"
    return ScheduledAgentTask(
        task_id=task_id, task_type=LATE_ARRIVAL_QUESTION_TASK_TYPE, aggregate_type="game",
        aggregate_id=game.game_id, conversation_id=contact.private_conversation_id, subject_id=contact.customer_id,
        subject_name=contact.public_name, due_at=at, idempotency_key=task_id, payload=dict(payload))


def _question_tasks(store, negotiation_id: str) -> list[ScheduledAgentTask]:
    """同一时间提案的所有联系人问题共享一个不可变锚点。"""
    return [task for task in store.scheduled_tasks.values()
            if task.task_type == LATE_ARRIVAL_QUESTION_TASK_TYPE and task.payload.get("negotiation_id") == negotiation_id]


def _live_scope(store, task: ScheduledAgentTask, at: datetime, *, require_unexpired: bool = True):
    """执行要求有效期限；本人查旧指代时仍核对原桌、联系边界和当前群体。"""
    payload = task.payload
    arrival, expiry = _aware(payload.get("arrival_at")), _aware(payload.get("expires_at"))
    if task.aggregate_type != "game" or arrival is None or expiry is None or (require_unexpired and at >= expiry):
        return None
    try:
        game = store.require_game(task.aggregate_id)
    except ValueError:
        return None
    if not _actionable(game, arrival, at) or payload.get("table_terms") != _terms(game):
        return None
    latest = _latest_candidate_tasks(store, game_id=game.game_id, candidate_id=payload["candidate_id"])
    if not latest or latest[0].payload["negotiation_id"] != payload["negotiation_id"]:
        return None
    route = _route(store, game, payload["candidate_id"], payload["candidate_conversation_id"], room_id=payload["room_id"])
    if route is None or sorted(route[2]) != payload.get("required_contact_ids"):
        return None
    source = store.find_conversation_turn(payload["candidate_conversation_id"], message_id=payload["source_message_id"])
    if not _private_input(source, payload["candidate_id"]) or source.trace_id != payload.get("source_trace_id"):
        return None
    return game, arrival, route


def late_arrival_delivery_receipt(store, task: ScheduledAgentTask, *, at: datetime):
    """已登记的渠道回执须匹配这个人、会话、牌局和提案，排队不能替代送达。"""
    reference = store.resolve_message_reference(conversation_id=task.conversation_id, message_id=task.idempotency_key)
    if (reference is None or reference.conversation_id != task.conversation_id
            or reference.recipient_id != task.subject_id or reference.business_ref_type != task.task_type
            or reference.business_ref_id != task.aggregate_id or reference.created_at > at
            or reference.metadata.get("negotiation_id") != task.payload.get("negotiation_id")
            or (task.task_type == TABLE_ETA_REMINDER_TASK_TYPE
                and reference.metadata.get("request_message_id") != task.payload.get("source_message_id"))
            or not reference.metadata.get("delivery_id")):
        return None
    return reference


def _verified_decision(store, task, receipt, at: datetime) -> str | None:
    """答复撤回或对应送达变化后，已写入的答复也不足以继续占席。"""
    payload = task.payload
    if payload.get("decision") not in {"accepted", "declined"} or not receipt:
        return None
    if payload.get("question_delivery_id") != receipt.metadata["delivery_id"]:
        return None
    evidence = store.find_conversation_turn(task.conversation_id, message_id=payload["evidence_message_id"])
    if (not _private_input(evidence, task.subject_id) or evidence.trace_id != payload.get("evidence_trace_id")
            or evidence.occurred_at.utcoffset() is None or not receipt.created_at <= evidence.occurred_at <= at):
        return None
    return payload["decision"]


def _status(store, questions: list[ScheduledAgentTask], at: datetime) -> tuple[str, bool]:
    """拒绝立即生效，同意须全体责任方有已送达问题的可靠答复。"""
    receipts = [late_arrival_delivery_receipt(store, task, at=at) for task in questions]
    decisions = [_verified_decision(store, task, receipt, at) for task, receipt in zip(questions, receipts)]
    if "declined" in decisions:
        return "declined", any(receipts)
    if decisions and all(decision == "accepted" for decision in decisions):
        return "accepted", True
    if any(task.status not in _ACTIVE_QUESTION_STATUSES for task in questions):
        return "unavailable", any(receipts)
    return ("pending" if any(receipts) else "queued"), any(receipts)


def late_arrival_delivery_context(store: AgentStore, task: ScheduledAgentTask, *, at: datetime) -> dict | None:
    """只向工作器提供此任务的收件人与业务事实，已决或过期问题不得迟发。"""
    if task.task_type == TABLE_ETA_REMINDER_TASK_TYPE:
        return _eta_reminder_delivery_context(store, task, at)
    live = _live_scope(store, task, at)
    if live is None or task.task_type not in {LATE_ARRIVAL_QUESTION_TASK_TYPE, LATE_ARRIVAL_UPDATE_TASK_TYPE}:
        return None
    game, arrival, (policy, candidate, contacts) = live
    questions = _question_tasks(store, task.payload["negotiation_id"])
    if not questions or sorted(question.subject_id for question in questions) != sorted(contacts):
        return None
    status, contact_started = _status(store, questions, at)
    if task.task_type == LATE_ARRIVAL_QUESTION_TASK_TYPE:
        recipient = contacts.get(task.subject_id)
        if status in {"accepted", "declined", "unavailable"} or task.payload.get("decision"):
            return None
    else:
        recipient = candidate
        if task.payload.get("decision") != status or status not in {"accepted", "declined"}:
            return None
    if recipient is None or (recipient.customer_id, recipient.private_conversation_id) != (task.subject_id, task.conversation_id):
        return None
    return {"game": game, "policy": policy, "recipient": recipient, "arrival_at": arrival,
            **({"arrival_is_estimate": True} if task.payload.get("arrival_is_estimate") is True else {}),
            # 仅回告同一协商可引用此前已送达的问题，询问本身和到点提醒均没有这份证据。
            **({"contact_started": True} if task.task_type == LATE_ARRIVAL_UPDATE_TASK_TYPE and contact_started else {}),
            "decision": task.payload.get("decision"), "status": status}


def plan_late_arrival_request(store: AgentStore, *, game_id: str, arrival_at: datetime, sender_id: str,
                              conversation_id: str, trace_id: str, at: datetime):
    """在调用方写锁内校验真实来源、牌局及私聊授权，然后生成全部责任任务。"""
    source, observed, lookup_scope = _same_turn_evidence(store, conversation_id, sender_id, trace_id, game_id)
    if source is None:
        raise LateArrivalLookupRequired("请先按这桌原条件查到同一桌，再安排晚到核实。")
    if source.occurred_at.utcoffset() is None or source.occurred_at > at:
        raise ValueError("请先按这桌原条件查到同一桌，再安排晚到核实。")
    try:
        game = store.require_game(game_id)
    except ValueError as exc:
        if observed is None:
            raise LateArrivalLookupRequired("请先按这桌原条件查到同一桌，再安排晚到核实。") from exc
        raise ValueError("该桌目前无法安排晚到核实。") from exc
    if (game.status in {GameStatus.FORMING, GameStatus.INVITING, GameStatus.READY}
            and sender_id in active_game_participant_ids(game)):
        raise LateArrivalAlreadySeated("本人在原桌已有确认席位，晚到询问不会改变原位和开场。")
    flexible = game.requirement.get("start_time_kind") == START_KIND_ASAP_WHEN_FULL
    if observed is None or (flexible and lookup_scope != "specific_table"):
        raise LateArrivalLookupRequired("请先按这桌原条件查到同一桌，再安排晚到核实。")
    route = _route(store, game, sender_id, conversation_id)
    if arrival_at <= at or not _actionable(game, arrival_at, at) or route is None:
        raise ValueError("该桌当前局况、到店时间或联系人授权不足，暂不能完成征询。")
    if _aware(observed.get("planned_start_at")) != game.planned_start_at or _aware(observed.get("planned_end_at")) != game.planned_end_at:
        raise ValueError("该桌时间有变，请重新核实当前局况。")
    if flexible and _aware((observed.get("requirement") or {}).get(OPENING_NOT_BEFORE)) != flexible_opening_not_before(game.requirement):
        raise ValueError("该桌的开场下界有变，请重新核实当前局况。")
    policy, candidate, contacts = route
    previous = _latest_candidate_tasks(store, game_id=game_id, candidate_id=sender_id)
    arrival_evidence = customer_arrival_clock_evidence(
        source.content, sent_at=source.occurred_at,
        replacing_existing=bool(previous and previous[0].payload.get("candidate_conversation_id") == conversation_id),
    )
    if arrival_evidence is None and _has_delivered_arrival_question(
        store, game, source, conversation_id=conversation_id, sender_id=sender_id,
    ):
        arrival_evidence = customer_arrival_clock_evidence(source.content, sent_at=source.occurred_at,
                                                          answering_arrival_question=True)
    if arrival_evidence is None or arrival_at != arrival_evidence[0]:
        raise LateArrivalClockRequired("尚未确认顾客本人说过这个到店钟点，未安排晚到征询。")
    payload = _base_payload(game, policy, candidate, contacts, source, arrival_at, approximate=arrival_evidence[1])
    questions = _question_tasks(store, payload["negotiation_id"])
    if questions:
        if previous and previous[0].payload["negotiation_id"] != payload["negotiation_id"]:
            raise ValueError("另一个到店时间正在核实，请以最近的协商为准。")
        return questions, []
    if previous:
        payload["previous_negotiation_id"] = previous[0].payload["negotiation_id"]
    questions = [_question(payload, game, contact, at) for contact in contacts.values()]
    return questions, [StateTransition("scheduled_agent_task", task.task_id, None, task.status.value,
        "late_arrival_question_queued", trace_id) for task in questions]


def _latest_eta_reminder(store, *, game_id: str, sender_id: str, conversation_id: str):
    """依替换链认定同桌同人的最新提醒，同一时刻反复改时间也不复活旧安排。"""
    tasks = [task for task in store.scheduled_tasks.values() if task.task_type == TABLE_ETA_REMINDER_TASK_TYPE
             and (task.aggregate_id, task.subject_id, task.conversation_id) == (game_id, sender_id, conversation_id)]
    replaced = {task.payload.get("previous_reminder_id") for task in tasks}
    return next((task for task in tasks if task.task_id not in replaced), None)


def _eta_reminder_source(store, task):
    """重查本人原始请求是否仍有效，并维持与当前业务目标的绑定。"""
    source = store.find_conversation_turn(task.conversation_id, message_id=task.payload["source_message_id"])
    if not _private_input(source, task.subject_id) or source.trace_id != task.payload.get("source_trace_id"):
        return False
    task_context_id = task.payload.get("task_context_id")
    if not task_context_id:
        return True
    context = store.current_task_context(task.conversation_id, task.subject_id)
    return context is not None and context.task_context_id == task_context_id


def plan_table_eta_reminder(store: AgentStore, *, game_id: str, arrival_at: datetime, condition: str, sender_id: str,
                            conversation_id: str, trace_id: str, at: datetime):
    """写事务内登记经本轮来源和原桌查询支持的单次私聊提醒。"""
    if condition not in TABLE_ETA_REMINDER_CONDITIONS or not at < arrival_at <= at + timedelta(days=1):
        raise ValueError("需要本人说明的未来到店时点及明确的桌况提醒条件。")
    source, observed, lookup_scope = _same_turn_evidence(store, conversation_id, sender_id, trace_id, game_id)
    if source is None or source.occurred_at.utcoffset() is None or source.occurred_at > at:
        raise ValueError("需要当前本人私聊中的提醒请求。")
    if observed is None or lookup_scope != "specific_table":
        raise LateArrivalLookupRequired("请先按本轮原条件查到唯一一张原桌，再安排到点提醒。")
    arrival_evidence = customer_arrival_clock_evidence(source.content, sent_at=source.occurred_at)
    if arrival_evidence is None or arrival_evidence[0] != arrival_at:
        raise LateArrivalClockRequired("还没找到本人本轮确认的到店时间，未登记提醒。")
    game = store.require_game(game_id)
    route = next(_candidate_private_routes(store, game, sender_id, conversation_id), None)
    if route is None or not _actionable(game, arrival_at, at) or sender_id in active_game_participant_ids(game):
        raise ValueError("该桌当前局况或本人私聊渠道不支持提醒。")
    policy, candidate = route
    previous = _latest_eta_reminder(store, game_id=game_id, sender_id=sender_id, conversation_id=conversation_id)
    arrival_text = arrival_at.isoformat()
    if (previous and previous.payload["arrival_at"] == arrival_text and previous.payload["condition"] == condition
            and previous.payload["room_id"] == policy.room_id and previous.status in _ACTIVE_QUESTION_STATUSES
            and _eta_reminder_source(store, previous)):
        return previous, []
    source_id = source.metadata["source_message_id"]
    digest = sha256(json.dumps([game_id, sender_id, conversation_id, source_id, arrival_text, condition]).encode()).hexdigest()
    task_id = f"table-eta-reminder:{digest}"
    if existing := store.scheduled_tasks.get(task_id):
        return existing, []
    task = ScheduledAgentTask(
        task_id=task_id, task_type=TABLE_ETA_REMINDER_TASK_TYPE, aggregate_type="game", aggregate_id=game_id,
        conversation_id=conversation_id, subject_id=sender_id, subject_name=candidate.public_name, due_at=arrival_at,
        idempotency_key=task_id, payload={
            "room_id": policy.room_id, "arrival_at": arrival_text, "condition": condition,
            "source_message_id": source_id, "source_trace_id": source.trace_id,
            "task_context_id": source.metadata.get("task_context_id"),
            "expires_at": (arrival_at + _ETA_REMINDER_GRACE).isoformat(),
            "previous_reminder_id": previous.task_id if previous else None,
        },
    )
    return task, [StateTransition("scheduled_agent_task", task_id, None, task.status.value, "table_eta_reminder_queued", trace_id)]


def _eta_reminder_delivery_context(store, task, at):
    """在本人指定时刻核对同一桌当时状态，只返回命中提醒条件的最小事实。"""
    expires = _aware(task.payload.get("expires_at"))
    arrival = _aware(task.payload.get("arrival_at"))
    condition = task.payload.get("condition")
    if (task.aggregate_type != "game" or condition not in TABLE_ETA_REMINDER_CONDITIONS
            or expires is None or arrival is None or not arrival <= at < expires
            or not _eta_reminder_source(store, task)):
        return None
    latest = _latest_eta_reminder(store, game_id=task.aggregate_id, sender_id=task.subject_id,
                                  conversation_id=task.conversation_id)
    if latest is None or latest.task_id != task.task_id:
        return None
    try:
        game = store.require_game(task.aggregate_id)
    except ValueError:
        return None
    route = next(_candidate_private_routes(store, game, task.subject_id, task.conversation_id,
                                          room_id=task.payload["room_id"]), None)
    if route is None:
        return None
    seated = task.subject_id in active_game_participant_ids(game)
    closed = (game.status in {GameStatus.CANCELLED, GameStatus.FINISHED}
              or (game.expires_at is not None and game.expires_at <= at))
    seats = game.remaining_seats()
    # 本人后来占席只消除了「没位」，原先委托的「人没齐」仍要到点核对。
    no_seat = not seated and bool(closed or game.actual_started_at or seats == 0)
    not_ready = not closed and not game.actual_started_at and seats > 0
    if not (not_ready and condition in {"not_ready", "not_ready_or_no_seat"}
            or no_seat and condition in {"no_seat", "not_ready_or_no_seat"}):
        return None
    policy, recipient = route
    return {"game": game, "policy": policy, "recipient": recipient, "arrival_at": arrival,
            "reminder_status": "unavailable" if no_seat else "not_ready",
            "reminder_seat_reserved": seated, "reminder_remaining_seats": seats if not_ready else 0}


def _pending_decision_tasks(store, *, conversation_id: str, sender_id: str, at: datetime):
    """待答只来自已私聊送达的问题，候选人身份、原话和同桌其他人的答复不进入投影。"""
    for task in store.scheduled_tasks.values():
        if (task.task_type != LATE_ARRIVAL_QUESTION_TASK_TYPE or task.subject_id != sender_id
                or task.conversation_id != conversation_id or task.payload.get("decision")):
            continue
        context = late_arrival_delivery_context(store, task, at=at)
        receipt = late_arrival_delivery_receipt(store, task, at=at)
        if context and receipt:
            yield task, context, receipt


def _validate_reply_binding(store, task, receipt, evidence, *, at: datetime) -> None:
    """多件待答并存时使用原生问题引用，避免把同一句同意写入多份协商。"""
    if not matches_delivered_negotiation_reply(store, task, receipt, evidence, at=at):
        raise ValueError("请引用本人实际收到的对应协商问题，同一答复只能记录一次。")


def _update_task(saved, questions, status, at):
    """原子登记给原询局人的结果回告，接受与拒绝不改原桌和席位。"""
    payload = saved.payload
    task_id = f"{payload['negotiation_id']}:update"
    private = {k: payload[k] for k in ("negotiation_id", "room_id", "candidate_id", "candidate_conversation_id",
        "arrival_at", "expires_at", "table_terms", "required_contact_ids", "source_message_id", "source_trace_id")}
    if payload.get("arrival_is_estimate") is True:
        private["arrival_is_estimate"] = True
    return ScheduledAgentTask(
        task_id=task_id, task_type=LATE_ARRIVAL_UPDATE_TASK_TYPE, aggregate_type="game",
        aggregate_id=saved.aggregate_id, conversation_id=payload["candidate_conversation_id"],
        subject_id=payload["candidate_id"], subject_name="", due_at=at, idempotency_key=task_id,
        payload={**private, "decision": status, "decision_task_ids": sorted(task.task_id for task in questions)},
    )


def plan_late_arrival_decision(store: AgentStore, task_id: str, *, sender_id: str, conversation_id: str,
                               decision: str, evidence_message_id: str, trace_id: str, at: datetime):
    """在调用方事务中验证同一私聊、交付后本人原始答复和原桌未变，生成原子写入。"""
    task = store.scheduled_tasks.get(task_id)
    if (task is None or task.task_type != LATE_ARRIVAL_QUESTION_TASK_TYPE
            or task.subject_id != sender_id or task.conversation_id != conversation_id
            or decision not in {"accepted", "declined"}):
        raise ValueError("需要本人收到的晚到问题。")
    if task.payload.get("decision"):
        if task.payload["decision"] == decision and task.payload.get("evidence_message_id") == evidence_message_id:
            group_status, _ = _status(store, _question_tasks(store, task.payload["negotiation_id"]), at)
            return task, None, [], group_status
        raise ValueError("该晚到问题已经完成。")
    context = late_arrival_delivery_context(store, task, at=at)
    receipt = late_arrival_delivery_receipt(store, task, at=at)
    evidence = store.find_conversation_turn(conversation_id, message_id=evidence_message_id)
    if not context or not receipt or not _private_input(evidence, sender_id) or evidence.trace_id != trace_id:
        raise ValueError("需要在私聊答复本人收到的有效晚到问题。")
    if evidence.occurred_at.utcoffset() is None or not receipt.created_at <= evidence.occurred_at <= at:
        raise ValueError("晚到答复必须发生在问题送达后。")
    _validate_reply_binding(store, task, receipt, evidence, at=at)
    saved = replace(task, updated_at=at, payload={**task.payload, "decision": decision,
        "evidence_message_id": evidence_message_id, "evidence_trace_id": evidence.trace_id,
        "question_delivery_id": receipt.metadata["delivery_id"]})
    questions = [saved if other.task_id == task_id else other
                 for other in _question_tasks(store, task.payload["negotiation_id"])]
    status, _ = _status(store, questions, at)
    update = _update_task(saved, questions, status, at) if status in {"accepted", "declined"} else None
    changes = [StateTransition("scheduled_agent_task", saved.task_id, task.status.value, saved.status.value,
                               f"late_arrival_{decision}", trace_id)]
    if update is not None:
        changes.append(StateTransition("scheduled_agent_task", update.task_id, None, update.status.value,
                                       "late_arrival_update_queued", trace_id))
    return saved, update, changes, status


def _latest_candidate_tasks(store, *, game_id: str, candidate_id: str, conversation_id: str | None = None):
    """候选人最新提出的有效期版本优先，不能改用之前同一人的较早同意。"""
    proposals = [task for task in store.scheduled_tasks.values()
        if task.task_type == LATE_ARRIVAL_QUESTION_TASK_TYPE and task.aggregate_id == game_id
        and task.payload.get("candidate_id") == candidate_id]
    superseded = {task.payload.get("previous_negotiation_id") for task in proposals}
    latest = max((task for task in proposals if task.payload["negotiation_id"] not in superseded),
                 key=lambda task: (task.created_at, task.task_id), default=None)
    if latest is None or (conversation_id is not None and latest.payload["candidate_conversation_id"] != conversation_id):
        return []
    return [task for task in proposals if task.payload["negotiation_id"] == latest.payload["negotiation_id"]]


def _candidate_status(store, questions: list[ScheduledAgentTask], at: datetime) -> str:
    """全部原桌答复和候选人回告的回执齐备后，才允许申请人使用该同意。"""
    question = questions[0]
    if _live_scope(store, question, at) is None:
        return "stale"
    status, _ = _status(store, questions, at)
    if status != "accepted":
        return status
    update = store.scheduled_tasks.get(f"{question.payload['negotiation_id']}:update")
    if (update is None or update.task_type != LATE_ARRIVAL_UPDATE_TASK_TYPE
            or update.payload.get("decision") != "accepted"
            or update.payload.get("decision_task_ids") != sorted(task.task_id for task in questions)
            or not late_arrival_delivery_receipt(store, update, at=at)):
        return "pending"
    return "accepted"


def late_arrival_seat_status(store: AgentStore, *, game: Game, customer_id: str, at: datetime) -> str | None:
    """在席位事务中复查旧同意与新条件，不让后台征询本身成为报名授权。"""
    questions = _latest_candidate_tasks(store, game_id=game.game_id, candidate_id=customer_id)
    if not questions:
        return None
    arrival = _aware(questions[0].payload["arrival_at"])
    if game.planned_start_at is not None and arrival is not None and at <= game.planned_start_at and arrival <= game.planned_start_at:
        return None  # 原来申报的到店时间已赶得上新开场，按正常报名重新核实。
    if (game.requirement.get("start_time_kind") == START_KIND_ASAP_WHEN_FULL and not game.actual_started_at
            and arrival is not None and arrival <= at):
        return None  # 此次等人征询已到期，后来如明确报名，按届时真实空席重新核实。
    return _candidate_status(store, questions, at)


def late_arrival_result_for_candidate(store: AgentStore, *, game_id: str, conversation_id: str, sender_id: str,
                                      at: datetime) -> dict | None:
    """返回本人协商状态所需的最小桌况，不包含桌主身份、私聊或投票详情。"""
    questions = _latest_candidate_tasks(store, game_id=game_id, candidate_id=sender_id, conversation_id=conversation_id)
    if not questions:
        return None
    question = questions[0]
    payload = question.payload
    status = _candidate_status(store, questions, at)
    # 约定到店时间过去后，原请求仍可定位同一桌。它不能恢复同意、继续发话或授权占席。
    arrival = _aware(payload.get("arrival_at"))
    if status == "stale" and arrival is not None and at >= arrival:
        if _live_scope(store, question, at, require_unexpired=False) is not None:
            status = "arrival_elapsed"
    return _candidate_request_summary(question, status)


def _candidate_request_summary(question: ScheduledAgentTask, status: str) -> dict[str, Any]:
    """提供本人与原桌的协商事实。只对同桌已约定的散场时间计算本人可参与的剩余时长。"""
    payload = question.payload
    table = payload["table_terms"]
    summary = {"game_id": question.aggregate_id, "arrival_at": payload["arrival_at"],
               "planned_start_at": table["planned_start_at"], "status": status}
    if type(table.get("claimed_seats")) is int and 0 <= table["claimed_seats"] < 4:
        summary["remaining_seats"] = 4 - table["claimed_seats"]
    if table["terms"].get("start_time_kind") == START_KIND_ASAP_WHEN_FULL:
        summary["start_time_kind"] = START_KIND_ASAP_WHEN_FULL
        if opening_floor := table["terms"].get(OPENING_NOT_BEFORE):
            summary[OPENING_NOT_BEFORE] = opening_floor
    if payload.get("arrival_is_estimate") is True:
        summary["arrival_is_estimate"] = True
    arrival = _aware(payload["arrival_at"])
    agreed_end = _aware(table["planned_end_at"]) if has_agreed_game_duration(table["terms"]) else None
    if arrival and agreed_end and arrival < agreed_end:
        summary["planned_end_at"] = agreed_end.isoformat()
        summary["remaining_play_minutes"] = int((agreed_end - arrival).total_seconds() // 60)
    return summary


def late_arrival_context(store: AgentStore, *, conversation_id: str, sender_id: str, at: datetime) -> dict:
    """仅装配自己的待答项以及自己提出的晚到请求，不共享其他会话内容。"""
    pending = [
        {"decision_task_id": task.task_id, "game_id": task.aggregate_id,
         "planned_start_at": task.payload["table_terms"]["planned_start_at"], "arrival_at": task.payload["arrival_at"],
         "question_message_id": receipt.message_id, "question_delivered_at": receipt.created_at.isoformat()}
        for task, _, receipt in _pending_decision_tasks(store, conversation_id=conversation_id, sender_id=sender_id, at=at)
    ]
    game_ids = {task.aggregate_id for task in store.scheduled_tasks.values()
        if task.task_type == LATE_ARRIVAL_QUESTION_TASK_TYPE and task.payload.get("candidate_id") == sender_id
        and task.payload.get("candidate_conversation_id") == conversation_id}
    current = [result for game_id in sorted(game_ids) if (result := late_arrival_result_for_candidate(
        store, game_id=game_id, conversation_id=conversation_id, sender_id=sender_id, at=at
    )) is not None and result["status"] != "stale"]
    reminders = []
    reminder_games = {task.aggregate_id for task in store.scheduled_tasks.values()
                      if task.task_type == TABLE_ETA_REMINDER_TASK_TYPE and task.subject_id == sender_id
                      and task.conversation_id == conversation_id}
    for game_id in sorted(reminder_games):
        reminder = _latest_eta_reminder(store, game_id=game_id, sender_id=sender_id, conversation_id=conversation_id)
        if (reminder and reminder.status in {ScheduledTaskStatus.PENDING, ScheduledTaskStatus.PROCESSING}
                and at < datetime.fromisoformat(reminder.payload["expires_at"]) and _eta_reminder_source(store, reminder)):
            reminders.append(_eta_reminder_summary(reminder))
    return {**({"pending_late_arrival_decisions": pending} if pending else {}),
            **({"current_late_arrival_requests": current} if current else {}),
            **({"current_table_eta_reminders": reminders} if reminders else {})}


def request_late_arrival(store: AgentStore, call, trace_id, conversation_id, sender_id, sender_name) -> ToolResult:
    """登记本人查实的同桌晚到征询，工具回执只证明已落库的任务和渠道实际送达状态。"""
    arrival = _aware(call.arguments["arrival_at"])
    if arrival is None:
        return ToolResult(name=call.name, called=False, allowed=False,
                          error="需要带日期和时区的明确到店时间。")
    stamp = now()
    try:
        questions, changes = store.ensure_late_arrival_questions(game_id=call.arguments["game_id"],
            arrival_at=arrival, sender_id=sender_id, conversation_id=conversation_id, trace_id=trace_id, at=stamp)
    except ValueError as exc:
        details = {"late_arrival_request": {"game_id": call.arguments["game_id"], "arrival_at": arrival.isoformat(),
                    "status": "unavailable"}, "contact_started": False}
        if isinstance(exc, LateArrivalLookupRequired):
            details.update(
                retryable_no_effect=True,
                validation_error={"code": "late_arrival_current_table_lookup_required", "message": str(exc)},
                instruction="先按原条件查到同一张桌，再用本轮凭据重试。已明确委托的晚到征询无需再问。"
                            "等待真实回执前不要说已经联系或留位。",
            )
        if isinstance(exc, LateArrivalClockRequired):
            details.update(
                validation_error={"code": "late_arrival_customer_clock_required", "message": str(exc)},
                instruction="没有登记或发送晚到征询，也未占席。顾客只说晚一些时，只问大概几点能到。"
                            "已明确说了具体估计时，用本人原话里的钟点。不要猜分钟或重新征求已经明确的委托。",
            )
        if isinstance(exc, LateArrivalAlreadySeated):
            details.update(
                validation_error={"code": "late_arrival_already_seated", "message": str(exc)},
                instruction="按本人当前席位和原桌开场回答，无需重查开放局池或重试征询。"
                            "原席和开场未改，未征询同桌。其他人未确认时如实说明晚到仍待确定。",
            )
        return ToolResult(name=call.name, called=False, allowed=False, error=str(exc), result=details)
    status, started = _status(store, questions, stamp)
    return ToolResult(name=call.name, called=True, allowed=True, state_transitions=changes,
        result={"late_arrival_request": _candidate_request_summary(questions[0], status),
            "contact_started": started,
            "instruction": "按该桌实际状态说明进展。顾客在等确认后出门时，请明说原桌实际缺口、先别跑。"
                           "排队可以告知仍待确认；等牌友答复不要求申请人继续回答。原开场与空席不变。"})


def schedule_table_eta_reminder(store: AgentStore, call, trace_id, conversation_id, sender_id, sender_name) -> ToolResult:
    """安排同一原桌、本人到店时刻的单次条件提醒，回执只表明登记。"""
    args = call.arguments
    arrival = _aware(args["arrival_at"])
    if arrival is None:
        return ToolResult(call.name, False, False, error="需要带日期和时区的本人到店时间。")
    try:
        task, changes = store.ensure_table_eta_reminder(
            game_id=args["game_id"], arrival_at=arrival, condition=args["condition"],
            sender_id=sender_id, conversation_id=conversation_id, trace_id=trace_id, at=now(),
        )
    except ValueError as exc:
        retry = isinstance(exc, LateArrivalLookupRequired)
        return ToolResult(call.name, False, False, error=str(exc), result={
            "table_eta_reminder": {"status": "unavailable"}, "retryable_no_effect": retry,
            "instruction": "尚未登记提醒，不能承诺会主动通知。需要先查清原桌和本人到店时点。",
        })
    if task.status not in {ScheduledTaskStatus.PENDING, ScheduledTaskStatus.PROCESSING}:
        return ToolResult(call.name, False, False, error="该提醒任务已结束，未重新安排。")
    return ToolResult(call.name, True, True, state_transitions=changes, result={
        "table_eta_reminder": _eta_reminder_summary(task),
        "instruction": "只在本人到店时点按此条件复查并在命中时私聊本人。尚未送达提醒，也未留席、报名或改开场。",
    })


def _eta_reminder_summary(task: ScheduledAgentTask) -> dict:
    """只把本人提醒的条件和有限时点交回本人的规划及话术审查。"""
    return {"game_id": task.aggregate_id, "due_at": task.payload["arrival_at"],
            "expires_at": task.payload["expires_at"], "condition": task.payload["condition"], "status": task.status.value}


def record_late_arrival_decision(store: AgentStore, call, trace_id, conversation_id, sender_id, sender_name) -> ToolResult:
    """记录一位原桌联系人的本人答复；整体结果需要已送达的问题和全体同意。"""
    args = call.arguments
    try:
        saved, changes, status = store.resolve_late_arrival_question(args["decision_task_id"], decision=args["decision"],
            evidence_message_id=args["evidence_message_id"], sender_id=sender_id, conversation_id=conversation_id,
            trace_id=trace_id, at=now())
    except ValueError as exc:
        return ToolResult(name=call.name, called=False, allowed=False, error=str(exc),
                          result={"late_arrival_decision": {"status": "unavailable"}})
    return ToolResult(name=call.name, called=True, allowed=True, state_transitions=changes,
        result={"late_arrival_decision": {"game_id": saved.aggregate_id, "status": status},
                "instruction": "只确认当前联系人的答复，回告未送达前不说已通知。未改开场或占席。"})
