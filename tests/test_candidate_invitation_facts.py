from __future__ import annotations

import json

import pytest

from mahjong_agent_runtime import AgentAction, InMemoryAgentStore, SQLiteAgentStore, ToolCall, ToolGateway, UserMessage
from mahjong_agent_runtime.copywriting import build_customer_visible_text_generation_payload, parse_customer_visible_text_generation
from mahjong_agent_runtime.customer_visible_review import build_reply_self_review_payload, normalize_item_reviews
from mahjong_agent_runtime.domains.invitation_policy import (
    INVITE_AGREED_DURATION_REQUIRED,
    INVITE_DECLINE_NOT_WITHDRAWAL,
    invite_includes_agreed_duration,
)
from mahjong_agent_runtime.domains.tools.mutation_tools import record_candidate_reply
from mahjong_agent_runtime.services.visible_action_service import _tool_visible_items


def _game(store, requirement):
    return store.create_game(conversation_id="organizer-dm", requirement={"game_type": "hangzhou_mahjong", "start_time_kind": "asap_when_full", **requirement}, trace_id="setup", known_players=[{"customer_id": "organizer", "display_name": "顾客1"}], registered_by_customer_id="organizer")[0]


def _invite(game_id, text):
    return ToolCall("create_invite_drafts", {
        "game_id": game_id, "invitations": [{"customer_id": "candidate", "display_name": "顾客2", "message_text": text}],
    })


def _review(items, **kwargs):
    return normalize_item_reviews({"item_reviews": [
        {"item_id": item["item_id"], "approved": True, "violations": [], "suggested_safe_text": item["text"]}
        for item in items
    ]}, items, **kwargs)


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_known_invite_duration_is_available_for_generation_and_required_before_write_or_send(backend, tmp_path):
    store = InMemoryAgentStore() if backend == "memory" else SQLiteAgentStore(tmp_path / "invitations.sqlite3")
    game = _game(store, {"duration_hours": 3})
    message = UserMessage(conversation_id=game.conversation_id, sender_id=game.primary_participant().customer_id,
                          sender_name=game.primary_participant().display_name, text="帮我再问一位")
    omitted = _invite(game.game_id, "今晚杭麻一块，无烟，来吗？")
    action = AgentAction(goal="补一位", objective_status="needs_tool", reasoning_summary="", tool_calls=[omitted])
    items = _tool_visible_items(store, action, message)
    assert items[0]["invite_agreed_duration_hours"] == 3
    assert not _review(items)[0]["approved"]
    assert _review(items)[0]["violations"] == [f"customer_visible_contract:{INVITE_AGREED_DURATION_REQUIRED}"]

    gateway = ToolGateway(store)
    blocked = gateway.execute(omitted, conversation_id=game.conversation_id, sender_id=game.primary_participant().customer_id,
                              sender_name=game.primary_participant().display_name, trace_id="no-duration", step_index=1)
    assert not blocked.called and blocked.result["validation_error"]["code"] == INVITE_AGREED_DURATION_REQUIRED
    assert not store.invite_drafts

    # 历史草稿可能已经存在，发送时仍要使用当前桌的已约时长再确认。
    stale = store.create_invite_drafts(game_id=game.game_id, invitations=[{
        "customer_id": "other-candidate", "message_text": "今晚杭麻一块，无烟，来吗？",
        "metadata": {"content_review_approved": True},
    }], trace_id="historic-draft")[0][0]
    with pytest.raises(ValueError, match=INVITE_AGREED_DURATION_REQUIRED):
        store.claim_manual_invite_delivery(stale.draft_id, trace_id="must-not-send")
    assert store.invite_drafts[stale.draft_id].status.value == "pending_approval"

    proper = _invite(game.game_id, "今晚杭麻一块，无烟，打三个小时，来吗？")
    created = gateway.execute(proper, conversation_id=game.conversation_id, sender_id=game.primary_participant().customer_id,
                              sender_name=game.primary_participant().display_name, trace_id="duration-restored", step_index=1)
    assert created.called and created.allowed
    assert created.result["drafts"][0]["message_text"] == proper.arguments["invitations"][0]["message_text"]
    assert created.result["drafts"][0]["status"] == "pending_approval"
    continuation = created.result["continuation"]
    assert continuation["authoritative_facts"]["invite_delivery_verified"] is False
    assert "说已经问人或答应后续通知，分别要有该动作的实证" in continuation["instruction"]


def test_duration_cap_or_other_conversation_is_not_projected_as_fixed_invite_duration():
    store = InMemoryAgentStore()
    cap_only = _game(store, {"max_duration_hours": 3})
    fixed_other = store.create_game(conversation_id="other-owner", requirement={"duration_hours": 4}, trace_id="other-game", known_players=[{"customer_id": "someone-else", "display_name": "其他顾客"}], registered_by_customer_id="someone-else")[0]
    action = AgentAction(goal="核对", objective_status="needs_tool", reasoning_summary="", tool_calls=[
        _invite(cap_only.game_id, "今晚杭麻，打吗？"),
        _invite(fixed_other.game_id, "今晚有桌，打吗？"),
    ])
    message = UserMessage(conversation_id=cap_only.conversation_id, sender_id=cap_only.primary_participant().customer_id,
                          sender_name=cap_only.primary_participant().display_name, text="帮我问下人")
    assert all("invite_agreed_duration_hours" not in item for item in _tool_visible_items(store, action, message))


def test_draft_review_keeps_per_recipient_facts_and_omits_organizer_context():
    """多收件人同批审查只读取对应桌况，其他会话和发起人的私聊不进入请求。"""
    store = InMemoryAgentStore()
    owned = _game(store, {"duration_hours": 3, "user_visible_summary": "不应传送的内部摘要"})
    foreign = store.create_game(conversation_id="foreign", requirement={"duration_hours": 4}, trace_id="other-game", known_players=[{"customer_id": "someone-else", "display_name": "其他牌友"}], registered_by_customer_id="someone-else")[0]
    message = UserMessage(conversation_id=owned.conversation_id, sender_id=owned.primary_participant().customer_id,
                          sender_name=owned.primary_participant().display_name, text="不要转达的发起人原话")
    first = _invite(owned.game_id, "今晚杭麻，打三小时，来吗？")
    second = _invite(foreign.game_id, "今晚有局，想打吗？")
    second.arguments["invitations"][0]["customer_id"] = "other-candidate"
    action = AgentAction(goal="不应投影的主模型解释", objective_status="needs_tool", reasoning_summary="",
                         tool_calls=[first, second])
    context = {"sender_profile": {"notes": "画像备注"}, "sender_relationships": [{"note": "关系备注"}],
               "active_games": [foreign.to_dict()], "recent_conversation": [{"content": "私聊历史"}],
               "turn_tool_evidence": [{"result": {"note": "工具内部备注"}}]}
    payload = build_reply_self_review_payload(message=message, action=action, context_payload=context,
        review_scope="tool_calls", review_items=_tool_visible_items(store, action, message))
    owned_item, foreign_item = payload["review_items"]
    assert owned_item["recipient_visible_table"]["game_id"] == owned.game_id
    assert owned_item["recipient_visible_table"]["requirement"]["duration_hours"] == 3
    assert "seat_summary" not in owned_item["recipient_visible_table"]
    assert "needed_seats" not in owned_item["recipient_visible_table"]["requirement"]
    assert "recipient_visible_table" not in foreign_item and "invite_agreed_duration_hours" not in foreign_item
    assert not {"current_message", "sender_relationships", "sender_profile", "recent_conversation_tail",
                "turn_tool_evidence", "active_games"} & payload.keys()
    serialized = json.dumps(payload, ensure_ascii=False)
    assert all(value not in serialized for value in (
        message.text, action.goal, "画像备注", "关系备注", "私聊历史", "工具内部备注",
        "不应传送的内部摘要", "其他牌友", foreign.game_id,
    ))


@pytest.mark.parametrize(("text", "duration", "accepted"), [
    ("无烟，打三小时，来吗？", 3, True),
    ("打3个小时", 3, True),
    ("打两三个小时", 3, False),
    ("打2个半小时", 2.5, True),
    ("打两个小时十五分钟", 2.25, True),
    ("打两个小时十五分钟", 2, False),
    ("打半个小时", 0.5, True),
    ("打四十五分钟", 0.75, True),
    ("三小时后开始，来吗？", 3, False),
    ("三小时半后开始，来吗？", 3, False),
    ("打两小时", 3, False),
    ("打3小时左右", 3, False),
    ("约打三小时", 3, False),
    ("打2到3小时", 3, False),
    ("最多3小时", 3, False),
])
def test_explicit_invite_duration_keeps_common_time_notation(text, duration, accepted):
    assert invite_includes_agreed_duration(text, duration) is accepted


def test_invite_copywriting_preserves_exact_duration_and_never_roughens_original_facts():
    item = {"item_id": "draft", "source": "create_invite_drafts", "text": "晚八点杭麻，打3小时，来吗？",
            "invite_agreed_duration_hours": 3}
    message = UserMessage(conversation_id="c", sender_id="u", sender_name="顾客1", text="再喊一个")
    action = AgentAction(goal="补一位", objective_status="needs_tool", reasoning_summary="")
    payload = build_customer_visible_text_generation_payload(
        message=message, action=action, items=[item], context_payload={}, generation_scope="tool_calls",
    )
    assert payload["items"][0]["invite_agreed_duration_hours"] == 3
    assert not {"current_request", "game_query_strategy_contract", "reply_relevance_contract", "action_boundary"} & payload.keys()
    serialized = json.dumps(payload, ensure_ascii=False)
    assert message.text not in serialized
    assert "invite_agreed_duration_hours" in payload["output_contract"]["invariants"][1]

    def parse(text):
        return parse_customer_visible_text_generation(json.dumps({"reasoning_summary": "", "item_rewrites": [{
            "item_id": item["item_id"], "final_text": text, "semantic_preserved": True,
        }]}), [item])[1]

    assert not parse("晚八点杭麻，打三小时，打吗？")
    assert any(INVITE_AGREED_DURATION_REQUIRED in error for error in parse("晚八点杭麻，打3小时左右，来吗？"))


@pytest.mark.parametrize("already_seated", [False, True])
def test_review_does_not_turn_an_invite_decline_into_a_seat_withdrawal(already_seated):
    store = InMemoryAgentStore()
    game = _game(store, {})
    draft = store.create_invite_drafts(
        game_id=game.game_id, invitations=_invite(game.game_id, "今晚杭麻，打吗？").arguments["invitations"],
        trace_id="invite-setup",
    )[0][0]
    store.update_invite_delivery_status(draft_id=draft.draft_id, status="sent", trace_id="sent", reason="sent")
    if already_seated:
        store.record_candidate_reply(game_id=game.game_id, customer_id="candidate", display_name="顾客2",
                                     status="accepted", trace_id="seat-confirmed")
    call = ToolCall("record_candidate_reply", {
        "game_id": game.game_id, "customer_id": "candidate", "display_name": "顾客2", "status": "declined",
    })
    message = UserMessage(conversation_id="candidate-dm", sender_id="candidate", sender_name="顾客2", text="这次不打了")
    receipt = record_candidate_reply(store, call, "decline", message.conversation_id, message.sender_id, message.sender_name)
    assert receipt.called and receipt.allowed
    action = AgentAction(goal="回答拒绝", objective_status="completed", reasoning_summary="")
    items = [{"item_id": "reply_to_user", "source": "reply_to_user", "recipient_id": message.sender_id,
              "text": "好，这桌给你退掉了。"}]
    payload = build_reply_self_review_payload(
        message=message, action=action, review_items=items, review_scope="reply_to_user",
        context_payload={"turn_tool_evidence": [receipt.to_dict()]},
    )
    decline_only = payload.get("current_invite_decline_without_seat_release") is True
    assert decline_only is not already_seated
    review = _review(items, decline_without_seat_release=decline_only)[0]
    assert review["approved"] is already_seated
    if not already_seated:
        assert f"customer_visible_contract:{INVITE_DECLINE_NOT_WITHDRAWAL}" in review["violations"]
        for text in ("好，这次先不算你。", "好，知道啦。", "没有帮你退席。"):
            assert _review([{**items[0], "text": text}], decline_without_seat_release=True)[0]["approved"]
