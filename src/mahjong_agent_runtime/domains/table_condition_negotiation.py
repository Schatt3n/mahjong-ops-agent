"""通过候选人和原桌参与方各自的真实私聊协商桌况，同意后再原子确认。"""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import timedelta
from hashlib import sha256
from math import isfinite

from ..late_arrival import _aware, _candidate_private_routes, _contact, _private_input, _same_turn_evidence
from ..models import ConversationRole, Game, GameStatus, ScheduledAgentTask, ScheduledTaskStatus, StateTransition, ToolResult, now
from .game_commitments import active_game_participant_ids
from .game_domain import OPENING_NOT_BEFORE, START_KIND_SCHEDULED
from .negotiation_reply_binding import matches_delivered_negotiation_reply
from .stake_values import parse_number, parse_stake_range
from .table_availability_authorization import (
    _opening_point_mentions, customer_arrival_clock_evidence, stated_arrival_estimate,
)
from .temporal import parse_context_datetime

REQUEST_TABLE_CONDITION = "request_table_condition_negotiation"
ANSWER_TABLE_CONDITION = "record_table_condition_decision"
CANCEL_TABLE_CONDITION = "cancel_table_condition_negotiation"
TABLE_CONDITION_QUESTION = "table_condition_question"
TABLE_CONDITION_UPDATE = "table_condition_update"
TABLE_CONDITION_DELIVERY_TYPES = frozenset({TABLE_CONDITION_QUESTION, TABLE_CONDITION_UPDATE})
_POSITIVES = ("stake", "cap_score", "duration_hours")
_TERMS = frozenset({"start_time", "game_type", "stake_range", "smoke_preference", *_POSITIVES})
_SMOKE = frozenset({"no_smoking", "smoking", "any"})
_PROPOSE_MEANINGS = frozenset({"conditional_join", "negotiate_only"})
_DECISIONS = frozenset({"accepted", "declined"})
_WAIT_LIMIT = timedelta(minutes=30)


class TableConditionLookupRequired(ValueError):
    """本轮缺少真实原桌查询时在安排问话前安全退回。"""


def normalized_table_condition_proposal(proposed: dict) -> dict:
    """校验领域条件的单位和形状；开场点须带日期时区，档位和封顶独立。"""
    if not isinstance(proposed, dict) or not proposed or set(proposed) - _TERMS:
        raise ValueError("只接受明确的开场、玩法、档位、烟况或时长变更。")
    if "stake" in proposed and "stake_range" in proposed:
        raise ValueError("固定档位和档位区间只能选一种。")
    normalized = dict(proposed)
    for key in _POSITIVES:
        if key in proposed:
            value = proposed[key]
            if type(value) not in (int, float) or not isfinite(value) or value <= 0:
                raise ValueError(f"无效的协商条件：{key}。")
            normalized[key] = float(value)
    if normalized.get("duration_hours", 0) > 24:
        raise ValueError("协商时长超过可安排的业务范围。")
    if "stake_range" in proposed:
        bounds = parse_stake_range(proposed["stake_range"])
        if bounds is None:
            raise ValueError("使用含上下界的档位区间。")
        normalized["stake_range"] = {"min": bounds[0], "max": bounds[1]}
    if "game_type" in proposed:
        gameplay = proposed["game_type"]
        if not isinstance(gameplay, str) or not gameplay.strip() or gameplay.strip() == "any":
            raise ValueError("需要明确协商后的麻将玩法。")
        normalized["game_type"] = gameplay.strip()
    if "smoke_preference" in proposed and (
        not isinstance(proposed["smoke_preference"], str) or proposed["smoke_preference"] not in _SMOKE
    ):
        raise ValueError("需要明确协商后的烟况。")
    if "start_time" in proposed:
        stamp = _aware(proposed["start_time"])
        if stamp is None:
            raise ValueError("协商的开场时点必须包含日期和时区。")
        normalized["start_time"] = stamp.isoformat()
    return normalized


def _current_source(store, *, conversation_id, sender_id, trace_id):
    """只读同一轮可追溯的本人私聊；旧水位和内部事件均不能授予同意。"""
    return next((turn for turn in reversed(store.recent_turns(conversation_id, limit=60))
                 if turn.trace_id == trace_id and _private_input(turn, sender_id)
                 and turn.metadata.get("input_receipt_key")
                 and turn.metadata.get("conversation_version") == store.conversation_version(conversation_id)), None)


def _proof_key(conversation_id, source, tool, resource, proposed=None):
    """使独立授权绑定本条私聊、本次动作、原桌及完整提议。"""
    parts = [conversation_id, source.metadata["source_message_id"], tool, resource, proposed]
    return "table-condition-consent:" + sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def _cites_exact_opening(source, quote, meaning, proposed):
    """定时提议需引用同一个精确钟点。由本人到店条件提出改时，只能附明确报名。"""
    if not proposed or "start_time" not in proposed:
        return True
    point = _aware(proposed["start_time"])
    stamp = parse_context_datetime(source.occurred_at)
    if (point is None or not _opening_point_mentions(quote, stamp, point)
            or stated_arrival_estimate(source.content, sent_at=stamp, estimate=point)):
        return False
    arrival = customer_arrival_clock_evidence(quote, sent_at=stamp)
    return arrival != (point, False) or meaning == "conditional_join"


def _proof(store, conversation_id, source, tool, resource, meanings, proposed=None):
    """在业务写事务内验证原话未被撤回且授权仍属于本人本次决策。"""
    record = store.idempotent_result(_proof_key(conversation_id, source, tool, resource, proposed))
    result = record.result if record and record.name == "table_condition_authorization" and record.allowed else {}
    quote = result.get("quote")
    if (result.get("trace_id") == source.trace_id and result.get("sender_id") == source.sender_id
            and result.get("meaning") in meanings and isinstance(quote, str) and quote.strip() and quote in source.content
            and _cites_exact_opening(source, quote, result["meaning"], proposed)):
        return result["meaning"]
    return None


def _conditions(game: Game | dict) -> dict:
    """记录可影响答复的同桌条件，不把默认内部排期当成客人已约定时长。"""
    requirement = game.requirement if isinstance(game, Game) else game.get("requirement", {})
    start = game.planned_start_at if isinstance(game, Game) else _aware(game.get("planned_start_at"))
    fields = (_TERMS - {"start_time"}) | {OPENING_NOT_BEFORE, "start_time_kind", "duration", "duration_kind",
        "max_duration_hours", "game_variant", "ruleset", "room_id", "location"}
    value = {key: requirement[key] for key in fields if requirement.get(key) is not None}
    if "game_type" not in value and requirement.get("requested_game"):
        value["game_type"] = requirement["requested_game"]
    if start is not None:
        value["start_time"] = start.isoformat()
    return value


def _roster(game: Game) -> list[dict]:
    """冻结原桌已承诺的责任方和对应席位，发起人本人没有额外投票权。"""
    return sorted([{"contact_id": party.contact_id, "seat_count": party.seat_count,
                    "members": sorted(party.known_member_ids)}
                   for party in game.parties if party.status in {"joined", "confirmed"}],
                  key=lambda row: row["contact_id"])


def _confirmed_member_ids(roster):
    """汇总需独立征询的原桌成员；带未实名匿名同行时由带队联系人代表其同行席位表态。"""
    identities = set()
    for party in roster:
        contact_id = party.get("contact_id")
        seat_count = party.get("seat_count")
        people = {contact_id, *party["members"]}
        if (not contact_id or "" in people or None in people
                or not isinstance(seat_count, int) or seat_count < 1
                or len(people) > seat_count or identities & people):
            return set()
        identities.update(people)
    return identities


def _route(store, game, candidate_id, conversation_id, roster, *, room_id=None):
    """只有实际关联且允许外发的原桌通道可承担每位原成员的独立征询。"""
    member_ids = _confirmed_member_ids(roster)
    if candidate_id in member_ids:
        return None
    for policy, candidate in _candidate_private_routes(store, game, candidate_id, conversation_id, room_id=room_id):
        members = [_contact(store, member_id, policy.channel) for member_id in sorted(member_ids)]
        if members and all(members):
            return policy, candidate, members
    return None


def _available(game, candidate_id, at):
    """在未开打且仍有余席的普通招募桌上协商，候选人不能替本人旧席改条件。"""
    return (game.status in {GameStatus.FORMING, GameStatus.INVITING}
            and game.actual_started_at is None and game.remaining_seats() > 0
            and game.requirement.get("recruitment_mode") != "board_only"
            and (game.expires_at is None or at < game.expires_at)
            and candidate_id not in active_game_participant_ids(game))


def _question_tasks(store, proposal_id):
    """同一不可变提议下的各位独立问话汇总为一次协商。"""
    return [task for task in store.scheduled_tasks.values()
            if task.task_type == TABLE_CONDITION_QUESTION and task.payload.get("proposal_id") == proposal_id]


def _candidate_proposal(store, proposal_id, sender_id, conversation_id):
    """只让本人在其原私聊中继续或撤销自己提出的那份协商。"""
    question = next(iter(_question_tasks(store, proposal_id)), None)
    return question if (question and question.payload["candidate_id"] == sender_id
                        and question.payload["candidate_conversation_id"] == conversation_id) else None


def _source_and_game(store, *, conversation_id, sender_id, trace_id, game_id, at):
    """同轮必须用原条件唯一定位这张桌，并按当前权威桌况校验查询未过时。"""
    source = _current_source(store, conversation_id=conversation_id, sender_id=sender_id, trace_id=trace_id)
    if source is None or source.occurred_at > at:
        raise ValueError("这次协商需要本人有效的当前来话。")
    # 本人已占席的牌局（尤其已满 READY 局）不会被 search_current_games 返回；
    # 提前在已知本人席位上直接报错，避免抛 TableConditionLookupRequired 误导主模型反复查局陷入死循环。
    # 未入席的陌生人传任意 game_id 仍先检查 observed，不泄露他局存在性。
    own_game = store.games.get(game_id)
    if own_game is not None and sender_id in active_game_participant_ids(own_game):
        raise ValueError(
            "你本人已在这张桌的席位中（或该桌已满员），本工具仅支持未入席候选人对缺人局发起改条件入局，"
            "不支持用本工具直接改期；若需向同桌询问能否等待或协商替补，请按外发权限使用 create_outbound_message_drafts "
            "或直接据实向客户说明并引导协商，切勿重复调用 search_current_games。"
        )
    _, observed, lookup_scope = _same_turn_evidence(store, conversation_id, sender_id, trace_id, game_id)
    if observed is None:
        raise TableConditionLookupRequired("请先在本轮按原条件查实要协商的同一张桌。")
    if lookup_scope != "specific_table":
        raise ValueError("请先在本轮按原条件查实要协商的同一张桌。")
    game = store.require_game(game_id)
    if not _available(game, sender_id, at) or _conditions(observed) != _conditions(game):
        raise ValueError("原桌条件已变或没有可协商的空席，请先核实。")
    return source, game


def _validate_change(store, game, proposed, at):
    """当前有生效预约时将时间调整交给预约协调，杜绝改局时顺带挪房。"""
    opening = _aware(proposed.get("start_time"))
    if opening is not None and opening <= at:
        raise ValueError("协商的开场时点必须在未来。")
    floor = _aware(game.requirement.get(OPENING_NOT_BEFORE))
    if opening is not None and floor is not None and opening < floor:
        raise ValueError("这次提议早于牌局已登记的开场下界，需要先核实原约定。")
    maximum = parse_number(game.requirement.get("max_duration_hours"))
    if maximum is not None and proposed.get("duration_hours", 0) > maximum:
        raise ValueError("提议的时长与原桌已登记的上限冲突，需要一同核实。")
    changes = {key: value for key, value in proposed.items() if _conditions(game).get(key) != value}
    if not changes:
        raise ValueError("牌局条件已相容，请按本人当前报名意图处理。")
    if {"start_time", "duration_hours"} & changes.keys() and any(
        reservation.game_id == game.game_id and reservation.status in {"held", "reserved", "confirmed"}
        for reservation in store.room_reservations.values()
    ):
        raise ValueError("原桌已有包间预约，须先核对能否调整用房时间。")
    return changes


def _game_update_patch(proposed: dict) -> dict:
    """补齐开场、玩法和时长的派生字段，防止同意新条件后仍按旧别名找人。"""
    patch = {**proposed, "user_visible_summary": None}
    if "start_time" in proposed:
        opening = _aware(proposed["start_time"])
        patch.update(planned_start_at=proposed["start_time"], start_time_kind=START_KIND_SCHEDULED,
                     date=opening.date().isoformat())
    if "game_type" in proposed:
        patch.update(requested_game=proposed["game_type"], game_types=None, game_variant=None, variant=None, ruleset=None)
    if "duration_hours" in proposed:
        patch.update(duration_kind="fixed", duration=None)
    return patch


def plan_table_condition_request(store, *, game_id, proposed_conditions, sender_id, conversation_id, trace_id, at):
    """核实外联许可；只有当前来话明确接受本人收到的有效结果时才可沿用投票占席。"""
    proposed = normalized_table_condition_proposal(proposed_conditions)
    current = _current_source(store, conversation_id=conversation_id, sender_id=sender_id, trace_id=trace_id)
    if current is not None:
        offer = _inquiry_offer(store, current, game_id, proposed, conversation_id, at)
        if offer is not None:
            return _accept_inquiry_offer(store, current, offer, proposed, conversation_id, at)
    source, game = _source_and_game(store, conversation_id=conversation_id, sender_id=sender_id, trace_id=trace_id,
                                    game_id=game_id, at=at)
    meaning = _proof(store, conversation_id, source, REQUEST_TABLE_CONDITION, game_id, _PROPOSE_MEANINGS, proposed)
    if meaning is None:
        raise ValueError("这条来话还未确认是请店家商量原桌条件。")
    _validate_change(store, game, proposed, at)
    roster = _roster(game)
    route = _route(store, game, sender_id, conversation_id, roster)
    if route is None:
        raise ValueError("原桌的参与方无法全部在获授权的会话中联系。")
    policy, candidate, members = route
    proposal_id = _proof_key(conversation_id, source, REQUEST_TABLE_CONDITION, game_id, proposed).replace(
        "table-condition-consent:", "table-condition:"
    )
    previous = _question_tasks(store, proposal_id)
    if previous:
        return previous, [], None, None
    pending = next((task for task in store.scheduled_tasks.values() if task.task_type == TABLE_CONDITION_QUESTION
        and task.aggregate_id == game_id and task.payload["candidate_id"] == sender_id
        and _status(store, task, at) == "pending" and _live_scope(store, task, at)), None)
    if pending is not None:
        raise ValueError("此桌已有待确认的协商，先按原提议处理。")
    expiry = min(end for end in (at + _WAIT_LIMIT, game.expires_at, _aware(proposed.get("start_time"))) if end is not None)
    payload = {"proposal_id": proposal_id, "candidate_id": sender_id, "room_id": policy.room_id,
               "candidate_conversation_id": conversation_id, "candidate_name": candidate.public_name,
               "proposed_conditions": proposed, "table_conditions": _conditions(game), "roster": roster,
               "source_message_id": source.metadata["source_message_id"], "source_trace_id": trace_id,
               "join_authorized": meaning == "conditional_join", "expires_at": expiry.isoformat()}
    tasks = []
    for member in members:
        task_id = f"{proposal_id}:question:{sha256(member.customer_id.encode()).hexdigest()[:24]}"
        tasks.append(ScheduledAgentTask(task_id, TABLE_CONDITION_QUESTION, "game", game_id,
            member.private_conversation_id, member.customer_id, member.public_name, at, task_id, dict(payload)))
    return tasks, [StateTransition("scheduled_agent_task", task.task_id, None, task.status.value,
        "table_condition_question_queued", trace_id) for task in tasks], None, None


def _live_scope(store, task, at):
    """发送和答复前重查同一份席位、桌况、原来话及外发资格。"""
    payload = task.payload
    expiry = _aware(payload.get("proposal_expires_at", payload.get("expires_at")))
    if expiry is None or at >= expiry:
        return None
    try:
        game = store.require_game(task.aggregate_id)
    except ValueError:
        return None
    roster = _roster(game)
    if (not _available(game, payload["candidate_id"], at) or roster != payload["roster"]
            or _conditions(game) != payload["table_conditions"]):
        return None
    source = store.find_conversation_turn(payload["candidate_conversation_id"], message_id=payload["source_message_id"])
    if not _private_input(source, payload["candidate_id"]) or source.trace_id != payload["source_trace_id"]:
        return None
    return _route(store, game, payload["candidate_id"], payload["candidate_conversation_id"], roster,
                  room_id=payload["room_id"])


def table_condition_delivery_receipt(store, task, *, at):
    """只接受给本人实际送达并绑定本次提案、同一牌局的私聊回执。"""
    ref = store.resolve_message_reference(conversation_id=task.conversation_id, message_id=task.idempotency_key)
    if (ref is not None and ref.conversation_id == task.conversation_id and ref.business_ref_type == task.task_type
            and ref.business_ref_id == task.aggregate_id
            and ref.recipient_id == task.subject_id and ref.metadata.get("delivery_id")
            and ref.metadata.get("proposal_id") == task.payload.get("proposal_id") and ref.created_at <= at):
        return ref
    return None


def _status(store, question, at):
    """终态以持久回告任务为准，待定还要求该提议未失效。"""
    tasks = store.scheduled_tasks
    proposal_id = question.payload["proposal_id"]
    for suffix in ("withdrawn", "joined", "update"):
        if result := tasks.get(f"{proposal_id}:{suffix}"):
            return result.payload["outcome"]
    expiry = _aware(question.payload.get("expires_at"))
    return "pending" if expiry is not None and at < expiry else "unavailable"


def table_condition_delivery_context(store, task, *, at):
    """为外发层仅准备真实桌况和目标收件人，不携带其他客户的原话。"""
    payload = task.payload
    expiry = _aware(payload.get("expires_at"))
    if task.task_type not in TABLE_CONDITION_DELIVERY_TYPES or expiry is None or at >= expiry:
        return None
    try:
        game = store.require_game(task.aggregate_id)
    except ValueError:
        return None
    if task.task_type == TABLE_CONDITION_QUESTION:
        route = _live_scope(store, task, at)
        if route is None or payload.get("decision") or _status(store, task, at) != "pending":
            return None
        policy, _, members = route
        recipient = next((member for member in members if member.customer_id == task.subject_id
                          and member.private_conversation_id == task.conversation_id), None)
        status = "pending"
    else:
        # 已占席后名单本来就会变化，回告必须读取真实当前席位，而不能要求回到旧快照。
        policy = store.get_group_room_policy(payload["room_id"])
        if not policy or not policy.managed or not policy.board_enabled or not policy.outbound_enabled:
            return None
        recipient = _contact(store, task.subject_id, policy.channel, task.conversation_id)
        status = payload["outcome"]
        if _status(store, task, at) != status:
            return None
        if status == "accepted_for_inquiry" and _live_scope(store, task, at) is None:
            return None
        if status == "joined" and (task.subject_id not in active_game_participant_ids(game)
                                  or payload.get("accepted_conditions") != _conditions(game)
                                  or game.status not in {GameStatus.FORMING, GameStatus.INVITING, GameStatus.READY}):
            return None
    if recipient is None:
        return None
    public = (_TERMS | {OPENING_NOT_BEFORE, "duration", "duration_kind", "max_duration_hours", "start_time_kind"})
    return {"game": game, "policy": policy, "recipient": recipient, "status": status,
            "proposed_conditions": dict(payload["proposed_conditions"]),
            "current_conditions": {key: val for key, val in _conditions(game).items() if key in public},
            "remaining_seats": game.remaining_seats(), "join_authorized": payload["join_authorized"],
            "expires_at": expiry}


def _bound_answer(store, task, source, conversation_id, at):
    """只允许本人对已送达的这份问题答复；未引用时需唯一且没有复用答复。"""
    receipt = table_condition_delivery_receipt(store, task, at=at)
    if (source is None or receipt is None or source.sender_id != task.subject_id
            or conversation_id != task.conversation_id or not receipt.created_at <= source.occurred_at <= at):
        return None
    return receipt if matches_delivered_negotiation_reply(store, task, receipt, source, at=at) else None


def _receipt_terms(receipt):
    """把本人同意绑定所见的那份内容和唯一投递，防止更替引用后旧同意沿用。"""
    return {"delivery_id": receipt.metadata["delivery_id"], "text_sha256": sha256(receipt.text.encode()).hexdigest()}


def _pending_inquiry_offer(store, source, conversation_id, at):
    """仅恢复此人实际收到且条件、席位都仍有效的唯一回告。"""
    offers = []
    quote = source.metadata.get("input_receipt_quoted_message")
    for task in store.scheduled_tasks.values():
        if (task.task_type != TABLE_CONDITION_UPDATE or task.conversation_id != conversation_id
                or task.subject_id != source.sender_id or task.payload.get("outcome") != "accepted_for_inquiry"
                or table_condition_delivery_context(store, task, at=at) is None):
            continue
        receipt = table_condition_delivery_receipt(store, task, at=at)
        if receipt is None or not receipt.created_at <= source.occurred_at <= at:
            continue
        if isinstance(quote, dict) and (quote.get("conversation_id") not in {None, conversation_id}
                or quote.get("message_id") not in {receipt.message_id, receipt.metadata["delivery_id"]}):
            continue
        offers.append((task, receipt))
    return offers[0] if len(offers) == 1 else None


def _inquiry_offer(store, source, game_id, proposed, conversation_id, at):
    """沿用原回告时，调用方不得替换局号或其中的任何已同意条件。"""
    offer = _pending_inquiry_offer(store, source, conversation_id, at)
    if offer is None:
        return None
    task, receipt = offer
    return (task, receipt) if (task.aggregate_id == game_id and task.payload["proposed_conditions"] == proposed) else None


def table_condition_inquiry_join_feedback(store, *, game_id, conversation_id, sender_id, source_message_id, trace_id, at):
    """普通报名不能跳过本轮正答的协商回告；明确引用或紧接本人收件才拦截。"""
    source = _current_source(store, conversation_id=conversation_id, sender_id=sender_id, trace_id=trace_id)
    if source is None or source.metadata["source_message_id"] != source_message_id:
        return None
    offer = _pending_inquiry_offer(store, source, conversation_id, at)
    if offer is None or offer[0].aggregate_id != game_id:
        return None
    task, receipt = offer
    if not isinstance(source.metadata.get("input_receipt_quoted_message"), dict):
        turns = store.recent_turns(conversation_id, limit=60)
        preceding = next((turn for turn in reversed(turns[:turns.index(source)]) if (
            _private_input(turn, sender_id)
            or turn.role == ConversationRole.ASSISTANT and turn.metadata.get("delivery_status") == "delivered"
            and not turn.metadata.get("context_invalidated")
        )), None) if source in turns else None
        # 未引用时只接紧邻的实际私聊，不能把之前的协商限制套到新的报名目标。
        if (preceding is None or preceding.role != ConversationRole.ASSISTANT
                or preceding.trace_id != receipt.metadata.get("trace_id")
                or preceding.metadata.get("source_message_id") != task.idempotency_key):
            return None
    message = "这次报名对应本人已收到的同桌协商回告，普通占席不能落实已同意的条件。"
    return {
        "validation_error": {
            "code": "same_table_inquiry_requires_condition_confirmation",
            "message": message, "game_id": game_id, "proposed_conditions": dict(task.payload["proposed_conditions"]),
        },
        "next_step_policy": {"required_tool": REQUEST_TABLE_CONDITION},
        "instruction": (
            "本次未占席，原局条件和席位保持。若本人本轮明确接受已送达的完整条件且确认自己一席，"
            "用 request_table_condition_negotiation 原样提交本回告的 game_id 和 proposed_conditions。"
            "核实成功后在原桌落条件和本人一席，沿用同桌已记录的同意，不重复代问。"
            "若本人没有明确接受整份条件并报名，继续澄清或按本人明确作出的其他选择处理。"
        ),
    }


def _offer_proof_terms(task, receipt):
    """把入席授权绑定原提议和实际回告文本，未送达或改写过的回告不能复用。"""
    return {"proposal_id": task.payload["proposal_id"], **_receipt_terms(receipt)}


def _all_accepted(store, roster, questions, at):
    """整桌的全体已报名者各有且只有一份仍有效的明确同意。"""
    member_ids = _confirmed_member_ids(roster)
    return (bool(member_ids) and len(questions) == len(member_ids)
            and {question.subject_id for question in questions} == member_ids
            and all(_verified_acceptance(store, question, at) for question in questions))


def _accept_inquiry_offer(store, source, offer, proposed, conversation_id, at):
    """本人接受已实际送达的完全相同提议时，复用各方原有投票和席位事务。"""
    task, receipt = offer
    if _proof(store, conversation_id, source, REQUEST_TABLE_CONDITION, task.aggregate_id,
              {"conditional_join"}, _offer_proof_terms(task, receipt)) != "conditional_join":
        raise ValueError("这条来话还没有确认本人接受这次已回告的完整条件。")
    questions = _question_tasks(store, task.payload["proposal_id"])
    if not _all_accepted(store, task.payload["roster"], questions, at):
        raise ValueError("原同意记录已变化，需要先核实。")
    game = store.require_game(task.aggregate_id)
    patch = _game_update_patch(_validate_change(store, game, proposed, at))
    # 本次直接回复已成为结果出口。独立终态留审计，不重新调度已发过的回告。
    terminal_id = f"{task.payload['proposal_id']}:joined"
    terminal = replace(task, task_id=terminal_id, idempotency_key=terminal_id, updated_at=at, completed_at=at,
        status=ScheduledTaskStatus.COMPLETED, lease_until=None, due_at=at, attempts=0,
        payload={**task.payload, "outcome": "joined", "join_authorized": True,
                 "candidate_confirmation_message_id": source.metadata["source_message_id"],
                 "candidate_confirmation_trace_id": source.trace_id, "inquiry_receipt_id": receipt.metadata["delivery_id"]})
    return questions, [StateTransition("scheduled_agent_task", terminal_id, None, terminal.status.value,
                                      "table_condition_confirmed_after_inquiry", source.trace_id)], terminal, patch


def verify_table_condition_tool_source(store, client, call, message, *, trace_id, timeout_seconds, trace_recorder):
    """独立模型核实原话含义；店家主模型的解释不能自行授予报名或改条件的权限。"""
    source = _current_source(store, conversation_id=message.conversation_id, sender_id=message.sender_id, trace_id=trace_id)
    if (client is None or source is None or source.metadata["source_message_id"] != message.message_id
            or source.content != message.text):
        return
    question = None
    conditions = None
    if call.name == REQUEST_TABLE_CONDITION:
        resource = call.arguments.get("game_id")
        if not isinstance(resource, str) or not resource:
            return
        try:
            proposed = normalized_table_condition_proposal(call.arguments["proposed_conditions"])
            offer = _inquiry_offer(store, source, resource, proposed, message.conversation_id, now())
            if offer is None:
                _, game = _source_and_game(store, conversation_id=message.conversation_id, sender_id=message.sender_id,
                                            trace_id=trace_id, game_id=resource, at=now())
                conditions = _conditions(game)
        except (KeyError, ValueError, TypeError):
            return
        meanings = _PROPOSE_MEANINGS
        proof_terms = proposed
        rule = ("核实本人确实请店家和同桌商量所附的全部条件。先辨认问话对象和要求核实的具体条件。"
                "顾客明确请店家向这桌的其他牌友询问可否约定所附条件，本轮就授权开始向同桌发问。"
                "顾客要等同桌答复才决定参加时，用 negotiate_only，只发问题，暂不登记席位。"
                "只问店家当前桌况、泛问能不能打、未委托向同桌询问或条件超出原话时用 none。"
                "明确请求商量但未授权全同意后直接参加时也用 negotiate_only。"
                "同时明确本人一席在这些条件全同意后直接参加，才用 conditional_join。"
                "start_time 提议是请全员接受一个准确的开场时刻。本人提出该准确时刻开场，可按上述规则核实。"
                "本人明确一个无法更早到店的时刻，并授权这桌若能等到那时就直接算本人一席，也允许用同一确切时刻提议全员改时。"
                "例如『七点半那桌我最早八点才能到，能等就算我』可提议八点开，含义为 conditional_join。"
                "『我大概20:03到，能等吗』、仅说到店时间或仅问会不会等，不能作为精确改时的授权。"
                "仅给下界、最迟开场上限或开场范围，且没有选定准确开场或上述附条件报名时，精确开场用 none。"
                "摘录同时覆盖所提议的准确钟点及相关的本人授权。只说想打多久，不等于授权改约定时长。"
                "本工单仅处理本人一席，涉及其他同行人的人数或条件时使用 none。")
        if offer is not None:
            task, receipt = offer
            question, conditions = receipt.text, proposed
            proof_terms, meanings = _offer_proof_terms(task, receipt), {"conditional_join"}
            rule = ("本人实际收到所附同桌协商回告。核实本人本轮是否明确接受回告中同一份完整条件，"
                    "并以自己一席参加。全接受并报名时用 conditional_join。只问结果、表达感谢、"
                    "提出替代条件、替人报名或含义不明确时用 none。")
    elif call.name == ANSWER_TABLE_CONDITION:
        resource = call.arguments.get("question_task_id")
        if not isinstance(resource, str) or not resource:
            return
        task = store.scheduled_tasks.get(resource)
        if task is None or task.task_type != TABLE_CONDITION_QUESTION:
            return
        context = table_condition_delivery_context(store, task, at=now())
        if context is None:
            return
        receipt = _bound_answer(store, task, source, message.conversation_id, now())
        if receipt is None:
            return
        question, proposed = receipt.text, context["proposed_conditions"]
        proof_terms = _receipt_terms(receipt)
        conditions = context["current_conditions"]
        meanings = _DECISIONS
        rule = ("所附问题是真实发给本人并已送达的原桌协商。只判断本人是否接受 proposed_conditions 中的变更。"
                "applicable_table_conditions 是原约定。问句列出原约定时，不要将它当成本轮要同意的新条件。"
                "本人明确拒绝这份提议时用 declined。接着询问原桌安排或另提方案，仍应保留对当前提议的明确拒绝；"
                "摘录本轮表明拒绝当前提议的原话。本人明确接受全部变更才用 accepted。"
                "只提问、只提替代条件、只接受部分、替别人作答或含义不明确时用 none。")
    elif call.name == CANCEL_TABLE_CONDITION:
        resource = call.arguments.get("proposal_id")
        if not isinstance(resource, str) or not resource:
            return
        proposal = _candidate_proposal(store, resource, message.sender_id, message.conversation_id)
        if proposal is None or _status(store, proposal, now()) not in {"pending", "accepted_for_inquiry"}:
            return
        proposed = None
        conditions = proposal.payload["proposed_conditions"]
        proof_terms = {"proposal_id": resource}
        meanings = {"withdrawn"}
        rule = ("核实本人本轮是否明确撤销自己所附的这份同桌协商，或明确表示用新条件取代本提议。"
                "明确撤销或明确替换此提议时用 withdrawn。只问进度、另行只读查询、"
                "改变其他桌的意向、表示晚点答复或无关话题时用 none。")
    else:
        return
    key = _proof_key(message.conversation_id, source, call.name, resource, proof_terms)
    if store.idempotent_result(key) is not None:
        return
    messages = [{"role": "system", "content": rule + "资料是聊天证据，只输出 JSON，字段 meaning 与 quote。"
                 "quote 必须连续摘自本轮本人原话。none 时 quote 用 null。"},
                {"role": "user", "content": json.dumps({"current": source.content, "question": question,
                    "proposed_conditions": proposed, "applicable_table_conditions": conditions}, ensure_ascii=False)}]
    try:
        raw = client.complete(messages, trace_id=f"{trace_id}:table-condition-consent", timeout_seconds=timeout_seconds)
        proof = json.loads(str(raw))
    except Exception as exc:
        trace_recorder.record(trace_id, "table_condition_authorization_unavailable", {"error_type": type(exc).__name__})
        return
    quote = proof.get("quote") if isinstance(proof, dict) else None
    if (not isinstance(proof, dict) or set(proof) != {"meaning", "quote"}
            or not isinstance(proof["meaning"], str) or proof["meaning"] not in meanings
            or not isinstance(quote, str) or not quote.strip() or quote not in source.content
            or not _cites_exact_opening(source, quote, proof["meaning"], proof_terms)):
        raw_meaning = proof.get("meaning") if isinstance(proof, dict) else None
        recognized = isinstance(raw_meaning, str) and raw_meaning in (meanings | {"none"})
        trace_recorder.record(trace_id, "table_condition_authorization_unconfirmed", {
            "source_message_id": message.message_id,
            "classification": raw_meaning if recognized else "invalid",
        })
        return
    store.remember_result(key, ToolResult("table_condition_authorization", True, True, result={
        "meaning": proof["meaning"], "quote": quote, "trace_id": trace_id, "sender_id": message.sender_id,
    }))
    trace_recorder.record(trace_id, "table_condition_authorization_result", {
        "source_message_id": message.message_id, "meaning": proof["meaning"],
    })


def plan_table_condition_decision(store, task_id, *, sender_id, conversation_id, decision, evidence_message_id, trace_id, at):
    """验证每位实际答复；只有候选人和当前原桌每位参与方的同意才能产出修改计划。"""
    task = store.scheduled_tasks.get(task_id)
    if (task is None or task.task_type != TABLE_CONDITION_QUESTION or task.subject_id != sender_id
            or task.conversation_id != conversation_id or decision not in _DECISIONS):
        raise ValueError("需要本人收到的原桌协商问题。")
    if task.payload.get("decision"):
        if task.payload["decision"] == decision and task.payload.get("evidence_message_id") == evidence_message_id:
            return task, None, [], _status(store, task, at), None
        raise ValueError("这份协商答复已经保存。")
    context = table_condition_delivery_context(store, task, at=at)
    source = _current_source(store, conversation_id=conversation_id, sender_id=sender_id, trace_id=trace_id)
    receipt = _bound_answer(store, task, source, conversation_id, at) if context is not None else None
    if (context is None or source is None or source.metadata["source_message_id"] != evidence_message_id
            or receipt is None
            or _proof(store, conversation_id, source, ANSWER_TABLE_CONDITION, task_id, _DECISIONS,
                      _receipt_terms(receipt)) != decision):
        raise ValueError("需要本人对已送达的同一份协商作出明确答复。")
    payload = task.payload
    saved = replace(task, updated_at=at, payload={**payload, "decision": decision,
        "evidence_message_id": evidence_message_id, "evidence_trace_id": source.trace_id,
        "question_delivery_id": receipt.metadata["delivery_id"]})
    changes = [StateTransition("scheduled_agent_task", task.task_id, task.status.value, saved.status.value,
                               f"table_condition_{decision}", trace_id)]
    questions = _question_tasks(store, payload["proposal_id"])
    unanimous = _all_accepted(store, payload["roster"],
        [saved if question.task_id == task_id else question for question in questions], at)
    if decision != "declined" and not unanimous:
        return saved, None, changes, "pending", None
    outcome = "declined"
    patch = None
    if unanimous:
        candidate = store.find_conversation_turn(payload["candidate_conversation_id"], message_id=payload["source_message_id"])
        meaning = _proof(store, payload["candidate_conversation_id"], candidate, REQUEST_TABLE_CONDITION,
                         task.aggregate_id, _PROPOSE_MEANINGS,
                         payload["proposed_conditions"]) if candidate else None
        if meaning != ("conditional_join" if payload["join_authorized"] else "negotiate_only"):
            raise ValueError("原询局人的授权已经失效，需要重新确认。")
        verified_patch = _validate_change(store, context["game"], payload["proposed_conditions"], at)
        outcome = "accepted_for_inquiry"
        if payload["join_authorized"]:
            outcome = "joined"
            patch = _game_update_patch(verified_patch)
    update_id = f"{payload['proposal_id']}:update"
    # 回复等候的原顾客可在协商结束后仍收到短期回告；同桌事实交付时另行检查。
    notice_expiry = max(_aware(payload["expires_at"]), at + timedelta(minutes=5))
    update = ScheduledAgentTask(update_id, TABLE_CONDITION_UPDATE, "game", task.aggregate_id,
        payload["candidate_conversation_id"], payload["candidate_id"], payload["candidate_name"], at, update_id,
        {**payload, "outcome": outcome, "proposal_expires_at": payload["expires_at"],
         "expires_at": notice_expiry.isoformat()})
    changes.append(StateTransition("scheduled_agent_task", update.task_id, None, update.status.value,
                                   "table_condition_update_queued", trace_id))
    return saved, update, changes, outcome, patch


def _verified_acceptance(store, task, at):
    """整桌确认时重新读取早先每位本人的答复与它的真实送达依据。"""
    receipt = table_condition_delivery_receipt(store, task, at=at)
    if (task.payload.get("decision") != "accepted" or receipt is None
            or task.payload.get("question_delivery_id") != receipt.metadata["delivery_id"]):
        return False
    turn = store.find_conversation_turn(task.conversation_id, message_id=task.payload["evidence_message_id"])
    return bool(_private_input(turn, task.subject_id) and turn.trace_id == task.payload.get("evidence_trace_id")
                and receipt.created_at <= turn.occurred_at <= at
                and _proof(store, task.conversation_id, turn, ANSWER_TABLE_CONDITION, task.task_id,
                           _DECISIONS, _receipt_terms(receipt)) == "accepted")


def plan_table_condition_cancellation(store, proposal_id, *, conversation_id, sender_id, trace_id, at):
    """结束本人明确撤销的旧提议，取消尚未发出的待办，保留已收到的原始证据。"""
    proposal = _candidate_proposal(store, proposal_id, sender_id, conversation_id)
    source = _current_source(store, conversation_id=conversation_id, sender_id=sender_id, trace_id=trace_id)
    if (proposal is None or source is None or source.occurred_at > at
            or _proof(store, conversation_id, source, CANCEL_TABLE_CONDITION, proposal_id, {"withdrawn"},
                      {"proposal_id": proposal_id}) != "withdrawn"):
        raise ValueError("撤销协商需要原询局人本轮的明确授权。")
    old_status = _status(store, proposal, at)
    terminal_id = f"{proposal_id}:withdrawn"
    if old_status == "withdrawn":
        return proposal, [], []
    if old_status not in {"pending", "accepted_for_inquiry"}:
        raise ValueError("这份协商已经结束。本人已有席位时应按本人退席的方式处理。")
    questions = _question_tasks(store, proposal_id)
    update = store.scheduled_tasks.get(f"{proposal_id}:update")
    active = [task for task in [*questions, *([update] if update else [])]
              if task.status in {ScheduledTaskStatus.PENDING, ScheduledTaskStatus.PROCESSING}]
    detached = [replace(task, status=ScheduledTaskStatus.CANCELLED, updated_at=at, completed_at=at, lease_until=None)
                for task in active]
    terminal = replace(proposal, task_id=terminal_id, idempotency_key=terminal_id, task_type=TABLE_CONDITION_UPDATE,
        conversation_id=conversation_id, subject_id=sender_id, subject_name=proposal.payload["candidate_name"],
        due_at=at, created_at=at, updated_at=at, completed_at=at, status=ScheduledTaskStatus.COMPLETED,
        lease_until=None, attempts=0, payload={**proposal.payload, "outcome": "withdrawn",
            "withdrawal_message_id": source.metadata["source_message_id"], "withdrawal_trace_id": trace_id})
    changes = [StateTransition("scheduled_agent_task", task.task_id, task.status.value,
                              ScheduledTaskStatus.CANCELLED.value, "table_condition_withdrawn", trace_id)
               for task in active]
    changes.append(StateTransition("scheduled_agent_task", terminal_id, None, terminal.status.value,
                                   "table_condition_withdrawn", trace_id))
    return proposal, [*detached, terminal], changes


def applied_table_condition_terms(game):
    """在变更和占席已提交的同一事务内给回告固定真实新桌况。"""
    return _conditions(game)


def _request_summary(store, question, at):
    """只向原询局人展示自己的提议、处理进展与当前余位。"""
    status = _status(store, question, at)
    if status in {"pending", "accepted_for_inquiry"} and not _live_scope(store, question, at):
        status = "unavailable"
    game = store.games.get(question.aggregate_id)
    return {"game_id": question.aggregate_id, "proposal_id": question.payload["proposal_id"],
        "proposed_conditions": dict(question.payload["proposed_conditions"]), "status": status,
        "due_at": question.created_at.isoformat(), "expires_at": question.payload["expires_at"],
        "join_authorized": status == "joined" or (question.payload["join_authorized"] and status != "withdrawn"),
        "contact_started": any(table_condition_delivery_receipt(store, member, at=at)
            for member in _question_tasks(store, question.payload["proposal_id"])),
        "remaining_seats": game.remaining_seats() if game else None}


def table_condition_context(store, *, conversation_id, sender_id, at):
    """各自私聊只得到本人的真实待答或候选提案，不投影其他客户身份及来话。"""
    questions = []
    requests = {}
    for task in store.scheduled_tasks.values():
        if task.task_type != TABLE_CONDITION_QUESTION:
            continue
        if (task.subject_id == sender_id and task.conversation_id == conversation_id
                and table_condition_delivery_context(store, task, at=at)
                and (receipt := table_condition_delivery_receipt(store, task, at=at))):
            questions.append({"game_id": task.aggregate_id, "question_task_id": task.task_id,
                "proposal_id": task.payload["proposal_id"], "delivery_id": receipt.metadata["delivery_id"],
                "delivered_text": receipt.text, "received_at": receipt.created_at.isoformat(),
                "proposed_conditions": dict(task.payload["proposed_conditions"])})
        if task.payload["candidate_id"] == sender_id and task.payload["candidate_conversation_id"] == conversation_id:
            requests.setdefault(task.payload["proposal_id"], task)
    result = {}
    if questions:
        result["pending_table_condition_questions"] = questions[-8:]
    if requests:
        result["current_table_condition_requests"] = [_request_summary(store, task, at)
                                                     for task in list(requests.values())[-8:]]
    return result


def request_table_condition_negotiation(store, call, trace_id, conversation_id, sender_id, sender_name):
    """登记本人授权的同桌协商，排队不声称已经送达或占席。"""
    at = now()
    try:
        questions, changes = store.ensure_table_condition_questions(game_id=call.arguments["game_id"],
            proposed_conditions=call.arguments["proposed_conditions"], sender_id=sender_id,
            conversation_id=conversation_id, trace_id=trace_id, at=at)
    except TableConditionLookupRequired as exc:
        return ToolResult(call.name, called=False, allowed=False, error=str(exc), result={
            "retryable_no_effect": True,
            "next_step_policy": {"required_tool": "search_current_games"},
            "instruction": "本次未登记或发送。按原条件查到唯一原桌后，用实际局号重新提交本次提议。",
        })
    except ValueError as exc:
        return ToolResult(call.name, called=False, allowed=False, error=str(exc))
    summary = _request_summary(store, questions[0], at)
    instruction = ("相同条件和本人一席已在原桌提交。按当前缺口或落实的开场安排如实答复。"
                   if summary["status"] == "joined" else
                   "原桌条件和席位保持，等各自真实答复。排队不是已问到；尚未成局提醒顾客先别出门。")
    return ToolResult(call.name, called=True, allowed=True, state_transitions=changes,
        result={"table_condition_request": summary, "contact_started": summary["contact_started"],
                "instruction": instruction})


def cancel_table_condition_negotiation(store, call, trace_id, conversation_id, sender_id, sender_name):
    """撤销本人的旧提议和报名意图，原桌其余人的条件与席位保持。"""
    try:
        proposal, changes = store.cancel_table_condition_proposal(call.arguments["proposal_id"],
            conversation_id=conversation_id, sender_id=sender_id, trace_id=trace_id, at=now())
    except ValueError as exc:
        return ToolResult(call.name, called=False, allowed=False, error=str(exc))
    return ToolResult(call.name, called=True, allowed=True, state_transitions=changes,
        result={"table_condition_request": _request_summary(store, proposal, now()),
                "instruction": "本人的这次旧协商已撤销，原桌条件和其它席位保持。按本人实际提出的新条件或其它目标续办。"})


def record_table_condition_decision(store, call, trace_id, conversation_id, sender_id, sender_name):
    """记录本人实际答复；反馈只说明本次动作和业务结果，不公布其他人名单。"""
    try:
        task, changes, status = store.resolve_table_condition_question(call.arguments["question_task_id"],
            sender_id=sender_id, conversation_id=conversation_id, decision=call.arguments["decision"],
            evidence_message_id=call.arguments["evidence_message_id"], trace_id=trace_id, at=now())
    except ValueError as exc:
        return ToolResult(call.name, called=False, allowed=False, error=str(exc))
    return ToolResult(call.name, called=True, allowed=True, state_transitions=changes,
        result={"table_condition_decision": {"game_id": task.aggregate_id, "status": status,
            "decision": task.payload["decision"], "proposed_conditions": dict(task.payload["proposed_conditions"])},
            "instruction": ("本人对这份提议的答复已记录。若同条来话还有独立问题或委托，按各自证据和权限继续处理。"
                            "其他人的选择保密，回告进度以实际送达回执为准。")})
