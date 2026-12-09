"""验证逐席协商只使用真实同人答复，且两个 Store 原子保持和更新席位。"""

import json
from datetime import datetime, timedelta
from unittest.mock import Mock

import pytest

from mahjong_agent_runtime import InMemoryAgentStore, InMemoryTraceRecorder, SQLiteAgentStore, ToolCall, ToolGateway, UserMessage
from mahjong_agent_runtime.domains.context_builders.tool_results import tool_result_for_context
from mahjong_agent_runtime.domains.full_table_notice import FULL_TABLE_NOTICE_TASK_TYPE
from mahjong_agent_runtime.domains.table_condition_negotiation import (
    ANSWER_TABLE_CONDITION, CANCEL_TABLE_CONDITION, REQUEST_TABLE_CONDITION, TABLE_CONDITION_QUESTION,
    TABLE_CONDITION_UPDATE, cancel_table_condition_negotiation, record_table_condition_decision,
    request_table_condition_negotiation, table_condition_context,
    table_condition_delivery_context, verify_table_condition_tool_source,
)
from mahjong_agent_runtime.group_chat.models import ChannelIdentity, GroupRoomPolicy
from mahjong_agent_runtime.models import MessageReference, QuotedMessageRef, using_clock

AT = datetime.fromisoformat("2026-11-26T19:05:00+08:00")
OPENING = AT.replace(minute=30)
PROPOSED = AT.replace(hour=20, minute=0)
PROPOSAL = {"start_time": PROPOSED.isoformat(), "smoke_preference": "no_smoking"}
MEMBERS = ("first", "second", "third")
ROOM = "club"
CHANNEL = "wechaty"


@pytest.fixture(params=["memory", "sqlite"])
def store(request, tmp_path):
    with using_clock(lambda: AT):
        if request.param == "memory":
            yield InMemoryAgentStore()
            return
        db = SQLiteAgentStore(tmp_path / "terms.sqlite")
        try:
            yield db
        finally:
            db._connection.close()


def _private(account):
    return "private:" + account


def _seed(store, count, *, anonymous=False, duration_hours=None):
    store.upsert_group_room_policy(GroupRoomPolicy(room_id=ROOM, channel=CHANNEL))
    for account in (*MEMBERS, "guest"):
        store.upsert_channel_identity(ChannelIdentity(channel=CHANNEL, external_user_id=account,
            customer_id=account, public_name=account, private_conversation_id=_private(account),
            can_private_message=True, is_friend=True))
    requirement = {"game_type": "hangzhou_mahjong", "stake": "2", "smoke_preference": "any",
                   "planned_start_at": OPENING.isoformat(), "start_time_kind": "scheduled"}
    if duration_hours is not None:
        requirement.update(duration_kind="fixed", duration_hours=duration_hours)
    game, _ = store.create_game(conversation_id=_private("first"), organizer_id="first", organizer_name="第一位",
        requirement=requirement,
        known_players=[{"customer_id": account, "display_name": account,
                        "seat_count": 2 if anonymous else 1} for account in MEMBERS[:count]],
        trace_id="setup")
    store.ensure_game_board_arrangement(game.game_id, trace_id="setup-board")
    return game.game_id


def _input(store, account, text, message_id, trace, *, quoted=None):
    message = UserMessage(_private(account), account, account, text, message_id, AT, quoted_message=quoted)
    store.accept_user_input(message, message_key=message_id, trace_id=trace)
    return message


def _verify(store, call, message, trace, meaning):
    verifier = Mock()
    verifier.complete.return_value = json.dumps({"meaning": meaning, "quote": None if meaning == "none" else message.text})
    verify_table_condition_tool_source(store, verifier, call, message, trace_id=trace,
        timeout_seconds=1, trace_recorder=InMemoryTraceRecorder())
    return verifier


def _request(store, game_id, *, mode="conditional_join", scope="specific_table", proposal=PROPOSAL,
             message_id="request", text=None):
    texts = {"none": "这桌八点还能打吗？", "negotiate_only": "帮我问问能不能改八点开无烟，我再决定。",
             "conditional_join": "帮我问下，这桌八点开无烟的话我一个人就来。"}
    trace_id = f"trace:{message_id}"
    source = _input(store, "guest", texts[mode] if text is None else text, message_id, trace_id)
    observed = store.require_game(game_id).to_dict()
    store.append_tool_turn(source.conversation_id, json.dumps([{"name": "search_current_games", "called": True,
        "allowed": True, "result": {"matches": [{"match_kind": "exact", "game": observed}], "lookup_scope": scope}}]),
        trace_id)
    call = ToolCall(REQUEST_TABLE_CONDITION, {"game_id": game_id, "proposed_conditions": proposal})
    _verify(store, call, source, trace_id, mode)
    return request_table_condition_negotiation(store, call, trace_id, source.conversation_id, "guest", "顾客")


def _questions(store):
    return {task.subject_id: task for task in store.scheduled_tasks.values() if task.task_type == TABLE_CONDITION_QUESTION}


def _update(store):
    task, = [task for task in store.scheduled_tasks.values() if task.task_type == TABLE_CONDITION_UPDATE]
    return task


def _delivered(store, task, text, *, trace_id=None):
    store.register_message_reference(MessageReference(task.idempotency_key, task.conversation_id,
        task.task_type, task.aggregate_id, text=text, channel=CHANNEL, recipient_id=task.subject_id,
        metadata={"delivery_id": "sent:" + task.task_id, "proposal_id": task.payload["proposal_id"],
                  **({"trace_id": trace_id} if trace_id else {})}))
    if trace_id:
        store.append_assistant_turn(task.conversation_id, text, trace_id,
            metadata={"delivery_status": "delivered", "source_message_id": task.idempotency_key})


def _confirm_inquiry(store, game_id, update, proposed, *, meaning="conditional_join"):
    source = _input(store, "guest", "行，那我一个人来，给我记上。", "confirm", "confirm-trace",
        quoted=QuotedMessageRef(message_id=update.idempotency_key, conversation_id=update.conversation_id))
    call = ToolCall(REQUEST_TABLE_CONDITION, {"game_id": game_id, "proposed_conditions": proposed})
    _verify(store, call, source, "confirm-trace", meaning)
    return request_table_condition_negotiation(store, call, "confirm-trace", source.conversation_id, "guest", "客人")


def _cancel(store, proposal_id, *, account="guest", meaning="withdrawn", message_id="cancel"):
    trace = f"trace:{message_id}"
    text = "这桌改八点无烟的那个提议算了，我不搭了。" if meaning == "withdrawn" else "这天气真热。"
    source = _input(store, account, text, message_id, trace)
    call = ToolCall(CANCEL_TABLE_CONDITION, {"proposal_id": proposal_id})
    _verify(store, call, source, trace, meaning)
    return cancel_table_condition_negotiation(store, call, trace, source.conversation_id, account, "本人")


def _answer(store, question, *, decision="accepted", delivered=True, recipient_override=None, verify_meaning=None):
    task_identity = recipient_override or question.subject_id
    if delivered:
        _delivered(store, question, "这桌改八点开、无烟，你能接受吗？")
    source_id = f"answer:{task_identity}"
    trace_id = f"trace:{task_identity}"
    word = "我可以" if decision == "accepted" else "我等不到八点"
    source = _input(store, task_identity, word, source_id, trace_id,
        quoted=QuotedMessageRef(message_id=question.idempotency_key, conversation_id=question.conversation_id))
    call = ToolCall(ANSWER_TABLE_CONDITION, {"question_task_id": question.task_id, "decision": decision,
                                          "evidence_message_id": source_id})
    _verify(store, call, source, trace_id, verify_meaning or decision)
    return record_table_condition_decision(store, call, trace_id, source.conversation_id, task_identity, "本人")


def test_wrong_vote_argument_is_rejected_with_actionable_schema_feedback(store):
    """接受同一提议时，邻近工具的参数不能落票，返回具体字段供主模型纠正。"""
    tools = ToolGateway(store).tools
    assert "本人明确确认参加" in tools["join_game"].description
    assert "record_candidate_reply" not in tools["join_game"].description
    assert "独立问题或委托时，按各自证据和权限继续处理" in tools[ANSWER_TABLE_CONDITION].description
    game_id = _seed(store, 3)
    assert _request(store, game_id).allowed
    question = _questions(store)["first"]
    before = store.require_game(game_id).to_dict()
    error = ToolGateway(store).execute(ToolCall(ANSWER_TABLE_CONDITION, {
        "decision_task_id": question.task_id, "decision": "accepted", "evidence_message_id": "reply",
    }), trace_id="wrong-arg", conversation_id=question.conversation_id, sender_id=question.subject_id,
        sender_name="顾客", source_message_id="reply", step_index=1)
    assert not error.called and not error.allowed and not error.state_transitions
    assert error.error == "missing required argument: question_task_id"
    assert error.result == {}
    assert store.require_game(game_id).to_dict() == before
    assert _answer(store, question).allowed
    assert store.require_game(game_id).to_dict() == before


def test_pending_condition_projects_a_verified_own_question_at_receipt_time(store):
    """仅本人私聊已送达的提议提供原来的问句和实际送达时间。"""
    game_id = _seed(store, 2)
    assert _request(store, game_id).allowed
    first, second = (_questions(store)[account] for account in MEMBERS[:2])
    received_at = AT + timedelta(minutes=1)
    delivered_text = "七点半那桌改到八点，打无烟，你行吗？"

    for task, recipient, text in (
        (first, "first", delivered_text),
        (second, "unrelated-customer", "另一收件人的消息"),
    ):
        store.register_message_reference(MessageReference(
            task.idempotency_key, task.conversation_id, task.task_type, task.aggregate_id,
            text=text, channel=CHANNEL, recipient_id=recipient, created_at=received_at,
            metadata={"delivery_id": f"sent:{task.task_id}", "proposal_id": task.payload["proposal_id"]},
        ))

    for account, conversation_id, at in (
        ("first", first.conversation_id, AT),
        ("first", second.conversation_id, received_at),
        ("second", first.conversation_id, received_at),
        ("second", second.conversation_id, received_at),
        ("guest", _private("guest"), received_at),
    ):
        context = table_condition_context(store, conversation_id=conversation_id, sender_id=account, at=at)
        assert not context.get("pending_table_condition_questions")

    context = table_condition_context(
        store, conversation_id=first.conversation_id, sender_id="first", at=received_at,
    )
    question, = context["pending_table_condition_questions"]
    assert question["question_task_id"] == first.task_id
    assert question["delivery_id"] == f"sent:{first.task_id}"
    assert question["proposed_conditions"] == PROPOSAL
    assert question["delivered_text"] == delivered_text
    assert question["received_at"] == received_at.isoformat()


@pytest.mark.parametrize("count", [1, 2, 3])
def test_only_complete_acceptance_changes_opening_and_one_seat(store, count):
    """每位已报名者独立确认，最后一票改变同一桌条件并为候选人记一席。"""
    game_id = _seed(store, count)
    request = _request(store, game_id)
    assert request.allowed, request.error
    assert request.result["table_condition_request"]["contact_started"] is False
    questions = _questions(store)
    assert set(questions) == set(MEMBERS[:count])
    original = store.require_game(game_id).to_dict()
    for index, question in enumerate(questions.values(), 1):
        assert table_condition_context(store, conversation_id=question.conversation_id, sender_id=question.subject_id,
                                       at=AT).get("pending_table_condition_questions", []) == []
        resolution = _answer(store, question)
        assert resolution.allowed, resolution.error
        if index < count:
            assert store.require_game(game_id).to_dict() == original
            assert resolution.result["table_condition_decision"]["status"] == "pending"
    game = store.require_game(game_id)
    assert game.planned_start_at == PROPOSED and game.requirement["smoke_preference"] == "no_smoking"
    assert game.remaining_seats() == 3 - count
    assert any(participant.customer_id == "guest" and participant.seat_count == 1 for participant in game.participants)
    assert game.status.value == ("ready" if count == 3 else "forming")
    assert _update(store).subject_id == "guest"
    outcome = table_condition_delivery_context(store, _update(store), at=AT)
    assert outcome["status"] == "joined" and outcome["remaining_seats"] == 3 - count
    full_notice_recipients = {task.subject_id for task in store.scheduled_tasks.values()
                              if task.task_type == FULL_TABLE_NOTICE_TASK_TYPE}
    assert full_notice_recipients == (set(MEMBERS) if count == 3 else set())
    pending_board = [task for task in store.scheduled_tasks.values() if task.task_type == "publish_group_board"]
    assert any(task.aggregate_id == ROOM and task.due_at == AT for task in pending_board)
    public_games = store.get_board_eligible_games(ROOM)
    assert (count == 3 and not public_games) or public_games[0].planned_start_at == PROPOSED
    if isinstance(store, SQLiteAgentStore):
        reopened = SQLiteAgentStore(store.path)
        try:
            assert reopened.require_game(game_id).planned_start_at == PROPOSED
            assert reopened.require_game(game_id).remaining_seats() == 3 - count
        finally:
            reopened._connection.close()


@pytest.mark.parametrize("mode,decision,outcome", [
    ("conditional_join", "declined", "declined"), ("negotiate_only", "accepted", "accepted_for_inquiry"),
])
def test_refusal_and_inquiry_leave_original_table_unchanged(store, mode, decision, outcome):
    """谈不拢或仅受托问问都保留原桌，只向询局人安排进展回告。"""
    game_id = _seed(store, 1)
    original = store.require_game(game_id).to_dict()
    assert _request(store, game_id, mode=mode).allowed
    response = _answer(store, _questions(store)["first"], decision=decision)
    assert response.allowed
    assert _update(store).payload["outcome"] == outcome
    assert store.require_game(game_id).to_dict() == original


def test_refusing_delivered_five_hour_extension_preserves_original_four_hours_and_seats(store):
    """已报名者的短答引用同桌已送达变更，只记该次拒绝，原条件和全部席位保持。"""
    game_id = _seed(store, 3, duration_hours=4)
    original = store.require_game(game_id).to_dict()
    proposed = {"duration_hours": 5.0}
    assert _request(store, game_id, proposal=proposed,
                    text="帮我问下这桌能不能延长到五小时，可以的话算我一位。").allowed
    question = _questions(store)["third"]
    offered_text = "原来四小时那桌想延到五小时，你能接受吗？"
    _delivered(store, question, offered_text)
    previous, = table_condition_context(store, conversation_id=question.conversation_id,
        sender_id=question.subject_id, at=AT)["pending_table_condition_questions"]
    assert previous["game_id"] == game_id and previous["proposed_conditions"] == proposed
    assert previous["delivered_text"] == offered_text

    trace_id = "five-hour-extension-vote"
    message = _input(store, "third", "不行啊", "decline-extension", trace_id,
        quoted=QuotedMessageRef(message_id=previous["delivery_id"], conversation_id=question.conversation_id))
    vote = ToolCall(ANSWER_TABLE_CONDITION, {"question_task_id": question.task_id, "decision": "declined",
                                            "evidence_message_id": message.message_id})
    verifier = _verify(store, vote, message, trace_id, "declined")
    evidence = json.loads(verifier.complete.call_args.args[0][1]["content"])
    assert evidence["question"] == offered_text and evidence["current"] == message.text
    assert evidence["applicable_table_conditions"]["duration_hours"] == 4
    assert evidence["proposed_conditions"] == proposed

    result = record_table_condition_decision(store, vote, trace_id, message.conversation_id, "third", "本人")
    assert result.called and result.allowed, result.error
    assert result.result["table_condition_decision"]["decision"] == "declined"
    assert _update(store).payload["outcome"] == "declined"
    assert _update(store).subject_id == "guest"
    assert store.scheduled_tasks[question.task_id].payload["evidence_message_id"] == message.message_id
    assert set(store.games) == {game_id} and store.require_game(game_id).to_dict() == original


@pytest.mark.parametrize(("text", "meaning"), [
    ("八点开不行，原来七点半的安排还在吗？", "declined"),
    ("原来七点半的安排还在吗？", "none"),
])
def test_only_explicit_veto_with_a_followup_question_closes_the_proposal(store, text, meaning):
    """同桌在拒绝后仍可问原安排，只问原安排则不替本人投票。"""
    game_id = _seed(store, 3)
    original = store.require_game(game_id).to_dict()
    assert _request(store, game_id).allowed
    questions = _questions(store)
    assert _answer(store, questions["first"]).allowed
    assert _answer(store, questions["second"]).allowed
    question = questions["third"]
    _delivered(store, question, "这桌改八点开、无烟，你能接受吗？")
    message = _input(store, "third", text, "mixed-answer", "mixed-trace")
    call = ToolCall(ANSWER_TABLE_CONDITION, {"question_task_id": question.task_id, "decision": "declined",
                                          "evidence_message_id": "mixed-answer"})
    verifier = _verify(store, call, message, "mixed-trace", meaning)
    model_messages = verifier.complete.call_args.args[0]
    assert "仍应保留对当前提议的明确拒绝" in model_messages[0]["content"]
    model_context = json.loads(model_messages[1]["content"])
    assert model_context["current"] == text
    assert model_context["proposed_conditions"] == PROPOSAL
    assert model_context["applicable_table_conditions"]["start_time"] == OPENING.isoformat()
    result = record_table_condition_decision(store, call, "mixed-trace", message.conversation_id, "third", "本人")
    assert result.allowed is (meaning == "declined")
    if meaning == "declined":
        assert _update(store).payload["outcome"] == "declined"
        assert store.scheduled_tasks[question.task_id].payload["evidence_message_id"] == message.message_id
        projected = tool_result_for_context(result)["result"]
        assert set(projected) == {"table_condition_decision", "instruction"}
        assert projected["table_condition_decision"] == {
            "status": "declined", "game_id": game_id, "proposed_conditions": PROPOSAL, "decision": "declined",
        }
        assert "独立问题或委托，按各自证据和权限继续处理" in projected["instruction"]
        assert "其他人的选择保密" in projected["instruction"]
        assert "回告进度以实际送达回执为准" in projected["instruction"]
    else:
        assert not any(task.task_type == TABLE_CONDITION_UPDATE for task in store.scheduled_tasks.values())
        assert "decision" not in store.scheduled_tasks[question.task_id].payload
    assert store.require_game(game_id).to_dict() == original


@pytest.mark.parametrize("mode,scope", [("none", "specific_table"), ("conditional_join", "personal")])
def test_inquiry_or_unverified_table_cannot_start_direct_messages(store, mode, scope):
    """只问现状或查个人选项时不会代问，更不会修改整桌。"""
    game_id = _seed(store, 1)
    assert not _request(store, game_id, mode=mode, scope=scope).allowed
    assert not _questions(store)


@pytest.mark.parametrize("text,point,meaning", [
    ("我大概20:03到，能等到那时候吗？", AT.replace(hour=20, minute=3), "conditional_join"),
    ("最早八点才能到，能等就算我。", AT.replace(hour=20, minute=3), "conditional_join"),
    ("我最早八点才到，帮我问问能不能等。", PROPOSED, "negotiate_only"),
    ("最迟八点前能开的话我就搭。", PROPOSED, "conditional_join"),
])
def test_exact_opening_rejects_unsubstantiated_time_or_uncommitted_arrival(store, text, point, meaning):
    """即使语义审查误认精确开场，证据仍须支持同一明确时刻和相应权限。"""
    game_id = _seed(store, 1)
    original = store.require_game(game_id).to_dict()
    assert not _request(store, game_id, mode=meaning, text=text, proposal={"start_time": point.isoformat()}).allowed
    assert not _questions(store)
    assert store.require_game(game_id).to_dict() == original


def test_clear_earliest_arrival_and_conditional_join_can_agree_on_exact_opening(store):
    """本人到店下界与明确报名合为八点开场的提议，经原成员同意后登记。"""
    game_id = _seed(store, 1)
    original = store.require_game(game_id).to_dict()
    result = _request(store, game_id, text="七点半那桌我最早八点才能到，能等就算我。",
                      proposal={"start_time": PROPOSED.isoformat()})
    assert result.allowed, result.error
    assert store.require_game(game_id).to_dict() == original
    assert _answer(store, _questions(store)["first"]).result["table_condition_decision"]["status"] == "joined"
    game = store.require_game(game_id)
    assert game.planned_start_at == PROPOSED and game.remaining_seats() == 2
    assert _update(store).payload["outcome"] == "joined"


@pytest.mark.parametrize("delivered,recipient,verify_meaning", [
    (False, None, None), (True, "second", None), (True, None, "none"),
])
def test_decision_requires_real_receipt_and_independent_same_person_consent(store, delivered, recipient, verify_meaning):
    """缺投递、他人代答和含糊答复均无法充当本人的同意。"""
    game_id = _seed(store, 1)
    assert _request(store, game_id).allowed
    result = _answer(store, _questions(store)["first"], delivered=delivered, recipient_override=recipient,
                     verify_meaning=verify_meaning)
    assert not result.allowed
    assert store.require_game(game_id).remaining_seats() == 3
    assert not any(task.task_type == TABLE_CONDITION_UPDATE for task in store.scheduled_tasks.values())


def test_new_participant_invalidates_prior_question(store):
    """新报名改变整桌参与方，原有单人答复不能改动另一人的条件。"""
    game_id = _seed(store, 1)
    assert _request(store, game_id).allowed
    store.join_game(game_id=game_id, customer_id="second", display_name="第二位", trace_id="new-seat")
    assert not _answer(store, _questions(store)["first"]).allowed
    assert store.require_game(game_id).remaining_seats() == 2
    assert store.require_game(game_id).planned_start_at == OPENING


def test_accepted_inquiry_is_not_an_offer_after_roster_changes(store):
    """只代问的好消息保持原议案与席位作用域，名单变化后停止旧回告。"""
    game_id = _seed(store, 1)
    assert _request(store, game_id, mode="negotiate_only").allowed
    assert _answer(store, _questions(store)["first"]).allowed
    task = _update(store)
    assert table_condition_delivery_context(store, task, at=AT)["status"] == "accepted_for_inquiry"
    store.join_game(game_id=game_id, customer_id="second", display_name="第二位", trace_id="new-seat")
    assert table_condition_delivery_context(store, task, at=AT) is None
    assert store.require_game(game_id).planned_start_at == OPENING


def test_party_contact_represents_anonymous_companion_seats_in_negotiation(store):
    """按维护者决议 A2：带未实名匿名同行时，由带队联系人代表其所带席位参与同桌条件协商。"""
    game_id = _seed(store, 1, anonymous=True)
    assert store.require_game(game_id).remaining_seats() == 2
    assert _request(store, game_id).allowed
    questions = _questions(store)
    assert set(questions) == {"first"}
    assert _answer(store, questions["first"]).allowed
    game = store.require_game(game_id)
    assert game.planned_start_at == PROPOSED
    assert game.remaining_seats() == 1


def test_named_companion_in_same_party_still_requires_independent_vote(store):
    """决议 A2 相邻反例：同一报名方内已实名的同行成员仍须各自独立征询，联系人不能代其拍板。"""
    store.upsert_group_room_policy(GroupRoomPolicy(room_id=ROOM, channel=CHANNEL))
    for account in (*MEMBERS, "guest"):
        store.upsert_channel_identity(ChannelIdentity(
            channel=CHANNEL, external_user_id=account, customer_id=account, public_name=account,
            private_conversation_id=_private(account), can_private_message=True, is_friend=True,
        ))
    game, _ = store.create_game(
        conversation_id=_private("first"),
        organizer_id="first",
        organizer_name="first",
        requirement={
            "game_type": "hangzhou_mahjong",
            "stake": "2",
            "smoke_preference": "any",
            "planned_start_at": OPENING.isoformat(),
            "start_time_kind": "scheduled",
        },
        known_players=[{
            "customer_id": "first",
            "display_name": "first",
            "seat_count": 2,
            "known_member_ids": ["first", "second"],
        }],
        trace_id="seed-named-party",
    )
    store.ensure_game_board_arrangement(game.game_id, trace_id="seed-named-party-board")
    assert _request(store, game.game_id).allowed
    questions = _questions(store)
    assert set(questions) == {"first", "second"}
    # 仅联系人一人同意时，原桌不得提前变更
    assert _answer(store, questions["first"]).allowed
    assert store.require_game(game.game_id).planned_start_at == OPENING
    # 已实名同行也明确同意后才正式更新原桌
    assert _answer(store, questions["second"]).allowed
    assert store.require_game(game.game_id).planned_start_at == PROPOSED


def test_reserved_time_cannot_move_as_a_side_effect_of_negotiation(store):
    """已有房间占用需独立协调，普通变更不能无声挪房或放弃预约。"""
    game_id = _seed(store, 1)
    store.configure_rooms(["room1"])
    room, _ = store.reserve_room(conversation_id=_private("first"), game_id=game_id, start_at=OPENING,
        end_at=OPENING + timedelta(hours=2), room_id="room1", trace_id="reservation")
    result = _request(store, game_id)
    assert not result.allowed and "包间" in result.error
    assert store.room_reservations[room.reservation_id].start_at == OPENING
    assert not _questions(store)


def test_explicit_confirmation_reuses_the_same_delivered_proposal(store):
    """看到受托代问的实际回告再报名时，持久原票继续生效且不再问任何人一遍。"""
    game_id = _seed(store, 2)
    assert _request(store, game_id, mode="negotiate_only").allowed
    questions = _questions(store)
    for question in questions.values():
        assert _answer(store, question).allowed
    update = _update(store)
    _delivered(store, update, "大家都能接受八点开无烟，你要来吗？")
    result = _confirm_inquiry(store, game_id, update, PROPOSAL)
    assert result.allowed, result.error
    assert result.result["table_condition_request"]["status"] == "joined"
    assert result.result["table_condition_request"]["join_authorized"] is True
    assert {task.task_id for task in _questions(store).values()} == {task.task_id for task in questions.values()}
    game = store.require_game(game_id)
    assert game.planned_start_at == PROPOSED and game.remaining_seats() == 1
    assert table_condition_delivery_context(store, update, at=AT) is None
    marker = store.scheduled_tasks[f"{update.payload['proposal_id']}:joined"]
    assert marker.status.value == "completed" and marker.payload["candidate_confirmation_message_id"] == "confirm"


@pytest.mark.parametrize("delivered,terms,meaning", [
    (False, PROPOSAL, "conditional_join"),
    (True, {**PROPOSAL, "smoke_preference": "smoking"}, "conditional_join"),
    (True, PROPOSAL, "none"),
])
def test_reusing_votes_requires_exact_delivered_terms_and_clear_consent(store, delivered, terms, meaning):
    """无投递证据、条件有变化或客户未明确报名时保留原桌。"""
    game_id = _seed(store, 1)
    assert _request(store, game_id, mode="negotiate_only").allowed
    assert _answer(store, _questions(store)["first"]).allowed
    update = _update(store)
    if delivered:
        _delivered(store, update, "大家都能接受八点开无烟，你要来吗？")
    result = _confirm_inquiry(store, game_id, update, terms, meaning=meaning)
    assert not result.allowed
    assert store.require_game(game_id).planned_start_at == OPENING
    assert store.require_game(game_id).remaining_seats() == 3 and len(_questions(store)) == 1


def _pending_duration_inquiry(store):
    game_id = _seed(store, 3)
    terms = {"duration_hours": 3.0}
    assert _request(store, game_id, mode="negotiate_only", proposal=terms,
                    text="帮我问下这桌能不能打三个小时，我再决定。").allowed
    for question in _questions(store).values():
        assert _answer(store, question).allowed
    update = _update(store)
    _delivered(store, update, "这桌都能打3小时，你要来吗？", trace_id="inquiry-delivery")
    return game_id, update, terms


@pytest.mark.parametrize("tool", ["join_game", "record_candidate_reply"])
@pytest.mark.parametrize("quoted", [False, True])
def test_plain_signup_cannot_bypass_conditions_of_the_delivered_inquiry(store, tool, quoted):
    """误选普通占席的两条工具路径都无副作用，复用真实回告才一起写入时长和第四席。"""
    game_id, update, terms = _pending_duration_inquiry(store)
    before = store.require_game(game_id).to_dict()
    tasks = {key: task.to_dict() for key, task in store.scheduled_tasks.items()}
    quote = QuotedMessageRef(update.idempotency_key, conversation_id=update.conversation_id)
    source = _input(store, "guest", "行 就按八点这个打三小时 算我一位", "guest-confirm", "guest-confirm-trace",
                    quoted=quote if quoted else None)
    transitions = list(store.transitions)
    gateway = ToolGateway(store)
    call = ToolCall(tool, {"game_id": game_id, "customer_id": "guest", "display_name": "顾客",
                          **({"status": "confirmed"} if tool == "record_candidate_reply" else {})})

    def execute(call):
        return gateway.execute(call, trace_id="guest-confirm-trace", conversation_id=source.conversation_id,
            sender_id=source.sender_id, sender_name=source.sender_name, source_message_id=source.message_id, step_index=1)

    denied = execute(call)
    assert not denied.called and not denied.allowed and not denied.state_transitions
    assert denied.result["validation_error"] == {
        "code": "same_table_inquiry_requires_condition_confirmation", "message": denied.error,
        "game_id": game_id, "proposed_conditions": terms,
    }
    assert denied.result["next_step_policy"]["required_tool"] == REQUEST_TABLE_CONDITION
    assert store.idempotent_result(denied.idempotency_key) is None
    assert store.require_game(game_id).to_dict() == before
    assert {key: task.to_dict() for key, task in store.scheduled_tasks.items()} == tasks
    assert store.transitions == transitions
    canonical = ToolCall(REQUEST_TABLE_CONDITION, {"game_id": game_id, "proposed_conditions": terms})
    _verify(store, canonical, source, "guest-confirm-trace", "conditional_join")
    success = execute(canonical)
    assert success.allowed, success.error
    updated = store.require_game(game_id)
    assert updated.remaining_seats() == 0 and updated.requirement["duration_hours"] == 3
    assert updated.planned_end_at == OPENING + timedelta(hours=3)
    marker = store.scheduled_tasks[f"{update.payload['proposal_id']}:joined"]
    assert marker.payload["candidate_confirmation_message_id"] == source.message_id
    assert marker.payload["inquiry_receipt_id"] == "sent:" + update.task_id


@pytest.mark.parametrize("change", ["other_game", "decline", "intervening_private_exchange"])
def test_inquiry_confirmation_guard_keeps_ordinary_unrelated_actions_available(store, change):
    """另桌占席、拒绝和已改聊后的普通占席都保留原合同。"""
    game_id, update, _ = _pending_duration_inquiry(store)
    target = game_id
    if change == "other_game":
        other, _ = store.create_game(conversation_id="other", organizer_id="other", organizer_name="其他顾客",
            requirement={"planned_start_at": PROPOSED.isoformat(), "start_time_kind": "scheduled",
                         "game_type": "hangzhou_mahjong", "stake": "2"}, known_players=[], trace_id="other-game")
        target = other.game_id
    elif change == "intervening_private_exchange":
        _input(store, "guest", "这次按原约定，也可以打。", "different-terms", "different-terms-trace")
        store.append_assistant_turn(update.conversation_id, "这桌还是之前的安排。", "different-terms-trace",
                                    metadata={"delivery_status": "delivered"})
    source = _input(store, "guest", "那我参加。", "guest-next", "guest-next-trace")
    observed = store.require_game(target).to_dict()
    store.append_tool_turn(source.conversation_id, json.dumps([{"name": "search_current_games",
        "called": True, "allowed": True, "result": {"matches": [{"game": observed}]}}]), "guest-next-trace")
    arguments = {"game_id": target, "customer_id": "guest", "display_name": "顾客"}
    tool = ToolCall("record_candidate_reply", {**arguments, "status": "declined"}) if change == "decline" else (
        ToolCall("join_game", arguments)
    )
    result = ToolGateway(store).execute(tool, trace_id="guest-next-trace", conversation_id=source.conversation_id,
        sender_id=source.sender_id, sender_name=source.sender_name, source_message_id=source.message_id, step_index=1)
    assert result.allowed and result.called, result.error
    assert "duration_hours" not in store.require_game(game_id).requirement
    assert store.require_game(game_id).remaining_seats() == (0 if change == "intervening_private_exchange" else 1)


def test_only_applicants_clear_withdrawal_blocks_a_later_vote(store):
    """他人或无关聊天保留待议状态；本人撤销后旧票不能占席。"""
    game_id = _seed(store, 2)
    assert _request(store, game_id).allowed
    questions = _questions(store)
    proposal_id = questions["first"].payload["proposal_id"]
    assert _answer(store, questions["first"]).allowed
    assert not _cancel(store, proposal_id, account="second", message_id="wrong-cancel").allowed
    assert not _cancel(store, proposal_id, meaning="none", message_id="casual").allowed
    assert store.scheduled_tasks[questions["second"].task_id].status.value == "pending"
    cancellation = _cancel(store, proposal_id)
    assert cancellation.allowed and cancellation.result["table_condition_request"]["status"] == "withdrawn"
    assert all(task.status.value == "cancelled" for task in _questions(store).values())
    assert not _answer(store, questions["second"]).allowed
    assert store.require_game(game_id).planned_start_at == OPENING
    assert store.require_game(game_id).remaining_seats() == 2
    assert _request(store, game_id, message_id="replacement").allowed
    new_questions = [task for task in store.scheduled_tasks.values()
                     if task.task_type == TABLE_CONDITION_QUESTION and task.status.value == "pending"]
    assert len(new_questions) == 2 and all(task.payload["proposal_id"] != proposal_id for task in new_questions)


def test_other_delivered_question_text_cannot_reuse_earlier_vote(store):
    """后续确认不得复用绑定到不同文本和投递回执的旧同意。"""
    game_id = _seed(store, 2)
    assert _request(store, game_id).allowed
    questions = _questions(store)
    first = questions["first"]
    assert _answer(store, first).allowed
    store.register_message_reference(MessageReference(first.idempotency_key, first.conversation_id,
        first.task_type, first.aggregate_id, text="这桌还是原定七点半开，可以吗？",
        channel=CHANNEL, recipient_id=first.subject_id,
        metadata={"delivery_id": "retransmit:" + first.task_id, "proposal_id": first.payload["proposal_id"]}))
    assert _answer(store, questions["second"]).allowed
    assert not any(task.task_type == TABLE_CONDITION_UPDATE for task in store.scheduled_tasks.values())
    assert store.require_game(game_id).planned_start_at == OPENING


def test_last_seat_failure_rolls_back_all_writes(store, monkeypatch):
    """即使条件已尝试更新，随后占席拒绝也不能留下半套新条件或完成话。"""
    game_id = _seed(store, 1)
    assert _request(store, game_id).allowed
    original = store.require_game(game_id).to_dict()

    def reject_occupied_overlap(self, **kwargs):
        assert self.require_game(game_id).planned_start_at == PROPOSED
        raise ValueError("与已经确认的场次重叠")

    join_method = "_record_candidate_reply_in_transaction" if isinstance(store, SQLiteAgentStore) else "join_game"
    monkeypatch.setattr(type(store), join_method, reject_occupied_overlap)
    response = _answer(store, _questions(store)["first"])
    assert not response.allowed
    assert store.require_game(game_id).to_dict() == original
    assert not _questions(store)["first"].payload.get("decision")
    assert not any(task.task_type == TABLE_CONDITION_UPDATE for task in store.scheduled_tasks.values())
