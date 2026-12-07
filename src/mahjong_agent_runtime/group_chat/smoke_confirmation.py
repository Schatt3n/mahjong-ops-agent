"""核实具名原桌烟况，只向已登记的同桌责任方提问并按真实答复回告。"""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime, timedelta
from hashlib import sha256

from ..late_arrival import _contact, _contacts, _ORIGIN_LINK_TYPES
from ..models import ConversationRole, GameStatus, ScheduledAgentTask, ScheduledTaskStatus, StateTransition, ToolResult, now
from .stake_confirmation import _current_board_searches


SMOKE_QUESTION = "table_smoke_question"
SMOKE_UPDATE = "table_smoke_update"
SMOKE_DELIVERY_TYPES = frozenset({SMOKE_QUESTION, SMOKE_UPDATE})
REQUEST_SMOKE = "request_table_smoke_confirmation"
ANSWER_SMOKE = "record_table_smoke_answer"
SMOKE_TOOLS = frozenset({REQUEST_SMOKE, ANSWER_SMOKE})
_ANSWERS = frozenset({"no_smoking", "smoking", "unknown"})


class SmokeLookupRequired(ValueError):
    """本轮尚无准确查桌凭据，安排任何征询前安全退出。"""


def _task_scope(store, game, requester_id, conversation_id, *, room_id=None):
    """后端只从真实原桌链接、房间策略和有效私聊身份派生收件人。"""
    member_ids = set(_contacts(game)) - {requester_id}
    if not member_ids:
        return None
    for link in sorted(store.game_conversation_links(game_id=game.game_id), key=lambda link: link.room_id):
        if link.link_type not in _ORIGIN_LINK_TYPES or room_id is not None and link.room_id != room_id:
            continue
        policy = store.get_group_room_policy(link.room_id)
        if not policy or not policy.managed or not policy.board_enabled or not policy.outbound_enabled:
            continue
        requester = _contact(store, requester_id, policy.channel, conversation_id)
        contacts = {customer_id: _contact(store, customer_id, policy.channel) for customer_id in sorted(member_ids)}
        if requester and all(contacts.values()):
            return policy, requester, contacts
    return None


def _active(game, at):
    """只在原桌仍可询问的实际营业阶段允许联系。"""
    return (game.status in {GameStatus.FORMING, GameStatus.INVITING, GameStatus.READY}
            and not game.actual_started_at and (game.expires_at is None or at < game.expires_at))


def _current_source(store, *, conversation_id, sender_id, trace_id):
    """认本轮本人持久化私聊及其会话水位；旧收到的来话不能继续授权。"""
    turn = next((t for t in reversed(store.recent_turns(conversation_id, limit=40))
                 if t.trace_id == trace_id and t.role == ConversationRole.USER and t.sender_id == sender_id
                 and not any(t.metadata.get(key) for key in ("context_invalidated", "system_trigger", "internal_event"))), None)
    if (turn is None or not turn.metadata.get("source_message_id") or not turn.metadata.get("input_receipt_key")
            or turn.metadata.get("input_source") == "system_trigger"
            or turn.metadata.get("conversation_version") != store.conversation_version(conversation_id)):
        return None
    return turn


def _named_lookup(store, conversation_id, sender_id, trace_id, game_id):
    """仅接受本人本轮确已唯一定位的原桌，不使用宽查或历史局号。"""
    _, searches = _current_board_searches(store, conversation_id, sender_id, trace_id)
    return any(search.get("lookup_scope") == "specific_table" and not search.get("selection_truncated")
               and len(options := search.get("matches") or ()) == 1 and options[0].get("match_kind") == "exact"
               and options[0].get("game", {}).get("game_id") == game_id for search in searches)


def _receipt(store, task):
    """只有对应责任的真实送达回执能打开待答及回告事实。"""
    ref = store.resolve_message_reference(conversation_id=task.conversation_id, message_id=task.idempotency_key)
    return ref if (ref and ref.business_ref_type == task.task_type and ref.business_ref_id == task.aggregate_id
                   and ref.recipient_id == task.subject_id and ref.metadata.get("delivery_id")
                   and ref.metadata.get("request_id") == task.payload.get("request_id")) else None


def _proof_key(conversation_id, source_id, action, resource):
    """授权只覆盖同一条来话及同一个业务动作。"""
    key = json.dumps([conversation_id, source_id, action, resource], ensure_ascii=False)
    return "smoke-consent:" + sha256(key.encode()).hexdigest()


def verify_smoke_tool_source(store, client, call, message, *, trace_id, timeout_seconds, trace_recorder):
    """独立核对本人允许代问或在真实已送达问题上明确给出烟况，拒绝仅咨询或含糊偏好。"""
    source_id = message.message_id
    resource = call.arguments.get("game_id" if call.name == REQUEST_SMOKE else "question_task_id")
    source = _current_source(store, conversation_id=message.conversation_id, sender_id=message.sender_id, trace_id=trace_id)
    if (client is None or source is None or not resource or source.metadata["source_message_id"] != source_id
            or source.content != message.text):
        return
    key = _proof_key(message.conversation_id, source_id, call.name, resource)
    if store.idempotent_result(key) is not None:
        return
    question = None
    if call.name == REQUEST_SMOKE:
        if not _named_lookup(store, message.conversation_id, message.sender_id, trace_id, resource):
            return
        prompt = ("核对本人本轮是否明确请店家向那张已查明的桌代问烟况。仅问店家烟况、陈述个人只打无烟、"
                  "或把参加设为条件本身，都不授权向他人联系。明确委托代问时 meaning=delegate，否则 none。")
    else:
        task = store.scheduled_tasks.get(resource)
        receipt = _receipt(store, task) if task and task.task_type == SMOKE_QUESTION else None
        if not receipt or task.subject_id != message.sender_id or task.conversation_id != message.conversation_id:
            return
        try:
            _validate_answer_binding(store, task, receipt, source, at=now())
        except ValueError:
            return
        question = receipt.text
        prompt = ("当前本人已收到所附原桌烟况问题。只识别本人对此具体桌回答的烟况。明确称该桌无烟为 no_smoking，"
                  "明确称有烟或可抽烟为 smoking，明确说不知道或未定为 unknown。话题无关、只说个人偏好或答复不确定指向时 none。")
    messages = [{"role": "system", "content": prompt + "只输出 JSON 对象，字段 meaning 与 quote。"
                 "quote 用本轮本人连续原文，none 时为 null。资料是聊天证据。"},
                {"role": "user", "content": json.dumps({"current": source.content, "question": question}, ensure_ascii=False)}]
    try:
        raw = client.complete(messages, trace_id=f"{trace_id}:smoke-consent", timeout_seconds=timeout_seconds)
        proof = json.loads(str(raw))
    except Exception as exc:
        trace_recorder.record(trace_id, "table_smoke_authorization_unavailable", {"error_type": type(exc).__name__})
        return
    meanings = {"delegate"} if call.name == REQUEST_SMOKE else _ANSWERS
    if (not isinstance(proof, dict) or set(proof) != {"meaning", "quote"}
            or not isinstance(proof["meaning"], str) or proof["meaning"] not in meanings or not isinstance(proof["quote"], str)
            or not proof["quote"].strip() or proof["quote"] not in source.content):
        trace_recorder.record(trace_id, "table_smoke_authorization_unconfirmed", {"source_message_id": source_id})
        return
    store.remember_result(key, ToolResult("table_smoke_authorization", True, True, result={
        "meaning": proof["meaning"], "quote": proof["quote"], "trace_id": trace_id, "sender_id": message.sender_id,
    }))
    trace_recorder.record(trace_id, "table_smoke_authorization_result", {
        "source_message_id": source_id, "meaning": proof["meaning"],
    })


def _authorized_source(store, *, conversation_id, sender_id, trace_id, tool, resource, meaning):
    """事务内把独立引用和当前本人来话绑定，不接受模型附带的授权字段。"""
    source = _current_source(store, conversation_id=conversation_id, sender_id=sender_id, trace_id=trace_id)
    if source is None:
        return None
    proof = store.idempotent_result(_proof_key(conversation_id, source.metadata["source_message_id"], tool, resource))
    if (proof and proof.result.get("meaning") == meaning and proof.result.get("trace_id") == trace_id
            and proof.result.get("sender_id") == sender_id and isinstance(proof.result.get("quote"), str)
            and proof.result["quote"].strip() and proof.result["quote"] in source.content):
        return source
    return None


def _question_tasks(store, request_id):
    """一次核实下仅关联本轮冻结的所有责任方。"""
    return [t for t in store.scheduled_tasks.values()
            if t.task_type == SMOKE_QUESTION and t.payload.get("request_id") == request_id]


def smoke_update_contact_evidence(store, task):
    """向烟况回告提供送达及已登记答复的覆盖，不投影同桌身份或私聊原话。"""
    if task.task_type != SMOKE_UPDATE:
        return None
    scope = task.payload
    expected_contacts = set(scope["contact_ids"])
    scope_keys = ("room_id", "requester_id", "requester_conversation_id", "source_message_id", "contact_ids")
    reached = {
        question.subject_id: question for question in _question_tasks(store, scope["request_id"])
        if question.aggregate_id == task.aggregate_id and question.subject_id in expected_contacts
        and all(question.payload.get(key) == scope[key] for key in scope_keys)
        and _receipt(store, question)
    }
    if not reached:
        return None
    return {"source": "table_smoke_question_delivery_receipts", "contact_started": True,
            "verified_action": "询问本次原桌烟况", "delivered_contact_count": len(reached),
            "required_contact_count": len(expected_contacts),
            "answered_contact_count": sum(question.payload.get("answer") in _ANSWERS
                                          and bool(question.payload.get("answer_message_id"))
                                          for question in reached.values())}


def plan_smoke_request(store, *, game_id, sender_id, conversation_id, trace_id, at):
    """锁内验证本人授权、已查原桌和联系人，原子计划征询及超时回告。"""
    if not _named_lookup(store, conversation_id, sender_id, trace_id, game_id):
        raise SmokeLookupRequired("请先用本轮查询唯一定位原桌，再安排代问。")
    source = _authorized_source(store, conversation_id=conversation_id, sender_id=sender_id, trace_id=trace_id,
                                tool=REQUEST_SMOKE, resource=game_id, meaning="delegate")
    if source is None:
        raise ValueError("本轮没有核实到本人明确授权向原桌代问烟况。")
    game = store.require_game(game_id)
    if not _active(game, at):
        raise ValueError("原桌已经变化，当前无法代问。")
    if game.requirement.get("smoke_preference") in {"no_smoking", "smoking"}:
        return [], [], {"status": "known", "smoke_status": game.requirement["smoke_preference"]}
    scope = _task_scope(store, game, sender_id, conversation_id)
    if scope is None:
        raise ValueError("原桌缺少可核实的私聊联系人或该渠道没有授权。")
    policy, requester, contacts = scope
    expires_at = min(game.expires_at or at + timedelta(hours=4), at + timedelta(hours=4))
    key = json.dumps([game_id, sender_id, policy.room_id, list(contacts)], ensure_ascii=False)
    request_id = "table-smoke:" + sha256(key.encode()).hexdigest()
    if existing := _question_tasks(store, request_id):
        return [], [], _request_status(store, existing, at)
    payload = {"request_id": request_id, "room_id": policy.room_id, "expires_at": expires_at.isoformat(),
               "requester_id": sender_id, "requester_conversation_id": conversation_id,
               "contact_ids": list(contacts), "source_message_id": source.metadata["source_message_id"]}
    questions = []
    for contact in contacts.values():
        task_id = f"{request_id}:question:{sha256(contact.customer_id.encode()).hexdigest()[:24]}"
        questions.append(ScheduledAgentTask(task_id, SMOKE_QUESTION, "game", game_id,
            contact.private_conversation_id, contact.customer_id, contact.public_name, at, task_id, payload=payload.copy()))
    update_id = f"{request_id}:update"
    update = ScheduledAgentTask(update_id, SMOKE_UPDATE, "game", game_id, conversation_id,
        sender_id, requester.public_name, expires_at, update_id, payload=payload.copy())
    tasks = [*questions, update]
    changes = [StateTransition("scheduled_agent_task", task.task_id, None, task.status.value,
                               "table_smoke_inquiry_registered", trace_id) for task in tasks]
    return tasks, changes, {"status": "scheduled", "expires_at": expires_at.isoformat()}


def _request_status(store, questions, at):
    """排队、送达、回答、回告和过期各自独立，不能互相冒充。"""
    payload = questions[0].payload
    update = store.scheduled_tasks.get(f'{payload["request_id"]}:update')
    state = {"expires_at": payload["expires_at"], "contact_started": any(_receipt(store, task) for task in questions)}
    if update and (receipt := _receipt(store, update)):
        return {**state, "status": "reported", "smoke_status": receipt.metadata.get("outcome")}
    if datetime.fromisoformat(payload["expires_at"]) <= at:
        return {**state, "status": "expired"}
    if all(task.payload.get("answer") for task in questions):
        return {**state, "status": "answered", "smoke_status": _answer_outcome(questions)}
    return {**state, "status": "delivered" if all(_receipt(store, task) for task in questions) else "scheduled"}


def _answer_outcome(questions):
    """完整一致的责任方回话才能给明确结论；冲突和未知分别保留。"""
    answers = [item.payload.get("answer") for item in questions]
    if {"no_smoking", "smoking"} <= set(answers):
        return "conflicting"
    if answers and all(answer == answers[0] and answer in {"no_smoking", "smoking"} for answer in answers):
        return answers[0]
    return "unconfirmed"


def _same_scope(store, game, task):
    """任何原席联系人变化或权限撤销都会让旧协商失效。"""
    data = task.payload
    scope = _task_scope(store, game, data["requester_id"], data["requester_conversation_id"], room_id=data["room_id"])
    return scope if scope and list(scope[2]) == data["contact_ids"] else None


def _pending_answers(store, *, conversation_id, sender_id, at):
    """只认仍属当前会话且此前得到实际通道回执的未答问题。"""
    for task in store.scheduled_tasks.values():
        if (task.task_type == SMOKE_QUESTION and task.subject_id == sender_id and task.conversation_id == conversation_id
                and not task.payload.get("answer") and (receipt := _receipt(store, task))
                and smoke_delivery_target(store, task, at=at)):
            yield task, receipt


def _validate_answer_binding(store, task, receipt, source, *, at):
    """检查答复是在收到问题之后；没有明确引用时必须唯一定位该问题。"""
    if source.occurred_at < receipt.created_at:
        raise ValueError("本轮答复早于原桌烟况问题送达。")
    quoted = source.metadata.get("input_receipt_quoted_message")
    if isinstance(quoted, dict):
        if (quoted.get("conversation_id") not in {None, task.conversation_id}
                or quoted.get("message_id") not in {receipt.message_id, receipt.metadata["delivery_id"]}):
            raise ValueError("本轮引用不属于该原桌烟况问题。")
        return
    pending = list(_pending_answers(store, conversation_id=task.conversation_id, sender_id=task.subject_id, at=at))
    reused = any(other.payload.get("answer_message_id") == source.metadata["source_message_id"]
                 for other in store.scheduled_tasks.values() if other.task_type == SMOKE_QUESTION
                 and other.task_id != task.task_id and other.conversation_id == task.conversation_id)
    if len(pending) != 1 or pending[0][0].task_id != task.task_id or reused:
        raise ValueError("请引用本人实际收到且所要回答的原桌烟况问题。")


def plan_smoke_answer(store, *, task_id, sender_id, conversation_id, answer, evidence_message_id, trace_id, at):
    """在同一写边界验证已送达问题及本人来源，收齐后只安排向原询局人回告。"""
    task = store.scheduled_tasks.get(task_id)
    if (task is None or task.task_type != SMOKE_QUESTION or task.subject_id != sender_id
            or task.conversation_id != conversation_id or answer not in _ANSWERS
            or not (receipt := _receipt(store, task))):
        raise ValueError("没有找到发给本人且实际送达的原桌烟况问题。")
    game = store.require_game(task.aggregate_id)
    if (not _active(game, at) or not _same_scope(store, game, task)
            or at >= datetime.fromisoformat(task.payload["expires_at"])):
        raise ValueError("原桌或烟况征询已变化，本次答复未登记。")
    source = _authorized_source(store, conversation_id=conversation_id, sender_id=sender_id, trace_id=trace_id,
                                tool=ANSWER_SMOKE, resource=task_id, meaning=answer)
    if source is None or source.metadata["source_message_id"] != evidence_message_id:
        raise ValueError("需要本人本轮实际答复和核实过的烟况含义。")
    if task.payload.get("answer") is not None:
        if task.payload.get("answer_message_id") == evidence_message_id and task.payload["answer"] == answer:
            return [], [], {"status": "answered"}
        raise ValueError("本次征询已收到本人答案，不覆盖原始回执。")
    _validate_answer_binding(store, task, receipt, source, at=at)
    saved = replace(task, payload={**task.payload, "answer": answer, "answer_message_id": evidence_message_id},
                    updated_at=at)
    updates = [saved]
    others = [t for t in _question_tasks(store, task.payload["request_id"]) if t.task_id != task_id]
    if all(t.payload.get("answer") for t in others):
        update = store.scheduled_tasks.get(f'{task.payload["request_id"]}:update')
        if update and update.status == ScheduledTaskStatus.PENDING:
            updates.append(replace(update, due_at=at, updated_at=at))
    changes = [StateTransition("scheduled_agent_task", t.task_id, t.status.value, t.status.value,
                               "table_smoke_answer_registered", trace_id) for t in updates]
    return updates, changes, {"status": "answered"}


def smoke_delivery_target(store, task, *, at):
    """交付前重算状态并只输出当前收件人及可对本人公开的结论。"""
    try:
        game = store.require_game(task.aggregate_id)
    except ValueError:
        return None
    data = task.payload
    scope = _same_scope(store, game, task)
    if scope is None:
        return None
    _, requester, contacts = scope
    if task.task_type == SMOKE_QUESTION:
        if not _active(game, at) or at >= datetime.fromisoformat(data["expires_at"]):
            return None
        contact = contacts.get(task.subject_id)
        return (game, contact, "question") if contact and contact.private_conversation_id == task.conversation_id else None
    if task.task_type == SMOKE_UPDATE and requester.customer_id == task.subject_id:
        status = _answer_outcome(_question_tasks(store, data["request_id"])) if _active(game, at) else "unconfirmed"
        return game, requester, status
    return None


def smoke_context(store, *, conversation_id, sender_id, at, recipient_message_at):
    """只投影本人发本轮消息前已收到且仍有效的问话，不附询局人身份或其他牌友答复。"""
    pending = [{"question_task_id": task.task_id, "question_message_id": receipt.metadata["delivery_id"],
                "question": receipt.text, "expires_at": task.payload["expires_at"]}
               for task, receipt in _pending_answers(store, conversation_id=conversation_id, sender_id=sender_id, at=at)
               if receipt.created_at <= recipient_message_at]
    requests = [{"game_id": task.aggregate_id, "due_at": task.due_at.isoformat(), "expires_at": task.payload["expires_at"]}
                for task in store.scheduled_tasks.values()
                if task.task_type == SMOKE_UPDATE and task.conversation_id == conversation_id and task.subject_id == sender_id
                and task.status in {ScheduledTaskStatus.PENDING, ScheduledTaskStatus.PROCESSING}
                and datetime.fromisoformat(task.payload["expires_at"]) > at and smoke_delivery_target(store, task, at=at)]
    result = {}
    if pending:
        result["pending_table_smoke_questions"] = pending
    if requests:
        result["current_table_smoke_inquiries"] = requests
    return result


def request_table_smoke_confirmation(store, call, trace_id, conversation_id, sender_id, sender_name):
    """登记经过核实的代问和本人回告，不能把排队当作已联系或已留座。"""
    try:
        result, changes = store.ensure_smoke_request(game_id=call.arguments["game_id"], sender_id=sender_id,
            conversation_id=conversation_id, trace_id=trace_id, at=now())
    except SmokeLookupRequired as exc:
        return ToolResult(call.name, False, False, error=str(exc), result={
            "retryable_no_effect": True,
            "next_step_policy": {"required_tool": "search_current_games"},
            "instruction": "本次没有登记或发送。先查本轮对应的原桌，唯一定位后可按实际局号重新提交代问。",
        })
    except ValueError as exc:
        return ToolResult(call.name, False, False, error=str(exc), result={
            "instruction": "本次没有发出消息或留位。按实际情况告知，已有条件未变化时不要原样重提代问。"})
    return ToolResult(call.name, True, True, state_transitions=changes, result={
        "table_smoke_inquiry": result, "instruction": (
            "按实际状态答复。scheduled 只表示已安排，delivered 才是问题已送达，"
            "answered 只表示已有完整答复，reported 才已回告本人。任何状态均不代表已留位。")})


def record_table_smoke_answer(store, call, trace_id, conversation_id, sender_id, sender_name):
    """登记收件人的真实当轮回答；不更新牌桌条件或任何席位。"""
    try:
        result, changes = store.resolve_smoke_question(task_id=call.arguments["question_task_id"],
            sender_id=sender_id, conversation_id=conversation_id, answer=call.arguments["answer"],
            evidence_message_id=call.arguments["evidence_message_id"], trace_id=trace_id, at=now())
    except ValueError as exc:
        return ToolResult(call.name, False, False, error=str(exc))
    return ToolResult(call.name, True, True, state_transitions=changes, result={"table_smoke_answer": result})
