"""从原 0103 私聊验证实际烟况联系、独立授权以及真实回告。"""

import json
from dataclasses import replace
from datetime import datetime, timedelta

import pytest

from mahjong_agent_runtime import AgentRuntime, InMemoryAgentStore, SQLiteAgentStore, StaticAgentClient
from mahjong_agent_runtime.domains.context_builders.builder import read_main_agent_system_contract
from mahjong_agent_runtime.group_chat.models import ChannelIdentity
from mahjong_agent_runtime.group_chat.smoke_confirmation import ANSWER_SMOKE, REQUEST_SMOKE, SMOKE_QUESTION, SMOKE_UPDATE
from mahjong_agent_runtime.group_chat.smoke_delivery import _write_smoke_message
from mahjong_agent_runtime.models import MessageReference, ScheduledAgentTask, ToolCall, using_clock
from scripts.replay_venue_rev10_smoke import HOST, REQUESTER, SEAT, _SmokeReplayGuard, _execute, _seed_origin, _source
from scripts.replay_venue_rev10_owner import Rev10Archive, _ARCHIVE, _ROOM, _local
from .test_venue_write_guard import permission
from .venue_actors import ModelActor, read_personas
from .venue_channel import AGENT_ID, MessageEnvelope, SandboxChannel
from .venue_fixture import _call, _reply


class _AvailabilityModel:
    """独立模型桩依据当轮证据许可代问和诚实回答。"""

    def complete(self, messages, **_kwargs):
        scope = messages[0]["content"]
        data = json.loads(messages[-1]["content"])
        if "meaning 与 quote" in scope:
            text = data["current"]
            if "代问" in scope and "麻烦帮我问问这桌" in text:
                return json.dumps({"meaning": "delegate", "quote": text}, ensure_ascii=False)
            if data["question"] and "无烟" in data["question"] and "无烟" in text:
                return json.dumps({"meaning": "no_smoking", "quote": text}, ensure_ascii=False)
            if data["question"] and text in {"能抽。", "烟况没定。"}:
                return json.dumps({"meaning": "smoking" if text == "能抽。" else "unknown", "quote": text}, ensure_ascii=False)
            return '{"meaning":"none","quote":null}'
        return json.dumps({
            "clock_role": "arrival_estimate", "lookup_scope": "specific_table", "opening_window": None,
            "accepted_stake_range": None, "known_cap_score": None, "has_fixed_opening_authority": False,
            "opening_customer_ref": None, "current_ref": 3, "supporting_customer_refs": [1, 3],
        })


class _WriteModel:
    """按授权范围返回只用当前来话和可见问题的沙盒预检桩。"""

    def complete(self, messages, **_kwargs):
        context = json.loads(messages[-1]["content"])
        current = context["current"]["text"]
        if "麻烦帮我问问这桌" in current:
            return permission("table_smoke_inquiry", current)
        if any("这桌是无烟的吗" in row["text"] for row in context["history"] if row["speaker"] == "venue"):
            return permission("table_smoke_answer", current)
        return '{"permissions":[]}'


class _ReplyReviewModel:
    """验证老板正式回执已交给独立审查端，回答使用实际安排引用。"""

    def __init__(self, *, fail_question_once=False, first_rejection_suggestion=None):
        self.calls = []
        self.fail_question_once = fail_question_once
        self.first_rejection_suggestion = first_rejection_suggestion

    def complete(self, messages, **_kwargs):
        from mahjong_agent_runtime.customer_visible_review import expand_review_transport_references

        data = expand_review_transport_references(
            json.loads(messages[-1]["content"]),
            system_message=messages[:-1],
        )
        self.calls.append(data)
        if data["review_scope"] == SMOKE_QUESTION and self.fail_question_once:
            self.fail_question_once = False
            raise ConnectionError("simulated first review interruption")
        rejected = self.first_rejection_suggestion is not None and len(self.calls) == 1
        findings = ["leaks_internal_workflow", "semantic_contradiction"] if rejected else []
        items = []
        for item in data["review_items"]:
            commitments = []
            if "回了跟你说" in item["text"]:
                arrange, = [row for row in data["follow_up_commitment_evidence"]
                            if row["ref"].startswith("table_smoke_inquiry:")]
                commitments = [{"quote": "回了跟你说", "kind": "finite_recheck", "arrangement_ref": arrange["ref"]}]
            items.append({"item_id": item["item_id"], "approved": not findings, "violations": findings,
                          "reasoning_summary": "与对应实际安排一致",
                          "suggested_safe_text": self.first_rejection_suggestion if rejected else item["text"],
                          "follow_up_commitments": commitments})
        return json.dumps({"approved": not findings, "needs_human": False, "violations": findings,
                           "reasoning_summary": "按实际状态放行", "item_reviews": items}, ensure_ascii=False)


class _ShopModel:
    """只提出工具和话术计划，实际持久化和发送由正式层执行。"""

    def __init__(self):
        self.pre_lookup_probe_game_id = None

    def complete(self, messages, **_kwargs):
        data = json.loads(messages[-1]["content"])
        if "smoke_outcome" in data:
            return json.dumps({"text": {
                "question": "川麻这桌是无烟的吗？", "no_smoking": "我刚问了一圈同桌，都说这桌不抽烟。",
                "conflicting": "这桌有人说能抽，有人说无烟。", "unconfirmed": "烟况还没确认。",
            }[data["smoke_outcome"]]}, ensure_ascii=False)
        message = data["current_message"]
        prior = data.get("previous_tool_results") or []
        if message["sender_id"] == REQUESTER:
            if not prior and self.pre_lookup_probe_game_id:
                # 夹具注入待审桌号来尝试未核验的工具调用，顾客当前请求中仍看不到这桌。
                assert all(game["game_id"] != self.pre_lookup_probe_game_id for game in data["active_games"])
                return _call(REQUEST_SMOKE, {"game_id": self.pre_lookup_probe_game_id})
            if not prior or prior[-1]["name"] == REQUEST_SMOKE and not prior[-1]["allowed"]:
                return _call("search_current_games", {"lookup_scope": "specific_table", "requirement": {
                    "game_type": "sichuan_mahjong", "stake": 1, "start_time_kind": "asap_when_full",
                }})
            if prior[-1]["name"] == "search_current_games":
                if "麻烦帮我问问这桌" not in message["text"]:
                    return _reply("这桌烟况还没定。")
                evidence = data["turn_tool_evidence"]
                result = next(row["result"] for row in evidence if row["name"] == "search_current_games" and row["called"])
                return _call(REQUEST_SMOKE, {"game_id": result["matches"][0]["game"]["game_id"]})
            return _reply("我帮你问一下这桌，回了跟你说。")
        if not prior:
            question, = data["pending_table_smoke_questions"]
            specs = read_main_agent_system_contract(messages[0])["available_tools"]
            assert ANSWER_SMOKE in {spec["name"] for spec in specs}
            meaning = {"能抽。": "smoking", "烟况没定。": "unknown"}.get(message["text"], "no_smoking")
            return _call(ANSWER_SMOKE, {"question_task_id": question["question_task_id"], "answer": meaning,
                                        "evidence_message_id": message["message_id"]})
        return _reply("好，晓得了。")


@pytest.mark.parametrize("mode", ["authorized", "scheduled_retry", "recover_after_lookup", "plain_inquiry"])
def test_rev10_smoke_inquiry_actual_sandbox_reopened_receipts(tmp_path, mode):
    """两张实际私聊和回告持久化，纯询问时同一桌也不能外发。"""
    if not _ARCHIVE.is_dir():
        pytest.skip("immutable Rev10 archive is not present in this checkout")
    archive = Rev10Archive.load(_ARCHIVE)
    prepared = _source(archive)
    store = SQLiteAgentStore(tmp_path / "agent.sqlite3")
    guard = _SmokeReplayGuard(_WriteModel(), tmp_path / "write_authorization.jsonl", prepared)
    reviewer = _ReplyReviewModel(fail_question_once=mode == "scheduled_retry")
    shop = _ShopModel()
    runtime = AgentRuntime(llm_client=shop, store=store,
                           tool_gateway=guard.guarded_gateway(store),
                           table_availability_client=_AvailabilityModel(), reply_self_review_enabled=True,
                           reply_self_review_client=reviewer)
    channel = SandboxChannel(runtime, room_id=_ROOM, identities={HOST: "原桌主", SEAT: "同桌", REQUESTER: "询局人"},
                             archive_path=tmp_path / "chat.sqlite3", write_guard=guard, show_verified_write_scope=True)
    game_id = _seed_origin(store, channel, prepared)
    if mode == "recover_after_lookup":
        shop.pre_lookup_probe_game_id = game_id
    if mode != "plain_inquiry":
        result = _execute(store, channel, prepared, game_id, tmp_path / "events.jsonl", judge=None, controlled_reply=True)
        assert result["status"] == "inconclusive" and all(result["hard_checks"].values()), json.dumps({"checks": result["hard_checks"], "questions": result["question_receipts"],
             "business_differences": result["business_differences"]}, ensure_ascii=False, indent=2)
        assert guard.summary()["authorized_scopes"] == {"table_smoke_inquiry": 1, "table_smoke_answer": 2}
        assert result["recipient_reply_mode"] == "controlled_input" and "model_recipient_inputs" not in result
        assert len(result["question_receipts"]) == 2 and len(result["update_receipts"]) == 1
        assert result["update_receipts"][0]["receipt"]["text"] == "我刚问了一圈同桌，都说这桌不抽烟。"
        if mode == "recover_after_lookup":
            first, search, retried = [tool for tool in result["actual_response"]["tool_results"]
                                      if tool["name"] in {REQUEST_SMOKE, "search_current_games"}]
            assert not first["called"] and not first["allowed"] and first["state_transitions"] == []
            assert first["result"]["retryable_no_effect"] is True
            assert search["called"] and search["allowed"] and search["result"]["matches"][0]["match_kind"] == "exact"
            assert retried["called"] and retried["allowed"] and not retried["deduplicated"]
            assert retried["idempotency_key"] == first["idempotency_key"]
        question_reviews = [row for row in reviewer.calls if row["review_scope"] == SMOKE_QUESTION]
        expected_questions = 3 if mode == "scheduled_retry" else 2
        assert len(question_reviews) == expected_questions
        assert all("action_evidence" not in row["review_items"][0] for row in question_reviews)
        retries = result["scheduled_delivery_retries"]
        if mode == "scheduled_retry":
            retry, = retries
            row, = retry["actual_receipts"]
            assert row["source_message_id"] == prepared["current"]["message_id"]
            evidence = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
            assert [record["phase"] for record in evidence] == [
                "original_request", "scheduled_delivery_retry", "controlled_recipient_answer", "controlled_recipient_answer",
            ]
            receipt_by_uid = {item["recipient_id"]: item["receipt"] for item in result["question_receipts"]}
            assert all(_local(entry["input"]["virtual_at"]) > _local(receipt_by_uid[entry["input"]["customer_id"]]["sent_at"])
                       for entry in evidence[2:])
        else:
            assert retries == []
        update, = [row for row in reviewer.calls if row["review_scope"] == SMOKE_UPDATE]
        assert update["review_items"][0]["action_evidence"] == {
            "source": "table_smoke_question_delivery_receipts", "contact_started": True,
            "verified_action": "询问本次原桌烟况", "delivered_contact_count": 2, "required_contact_count": 2,
            "answered_contact_count": 2,
        }
        facts, = update["active_game_visible_summaries"]
        assert set(facts) == {"table_start", "table_type", "smoke_outcome", "seat_reserved", "smoke_question_delivered"}
        assert facts["smoke_question_delivered"] is True
        assert facts["seat_reserved"] is False
        return

    at = _local(prepared["current"]["sent_at"])
    message = MessageEnvelope("pure-inquiry", REQUESTER, "老板，这桌无烟吗？", at, "private", AGENT_ID)
    with using_clock(lambda: at):
        response = channel.send(message)
    assert response["final_reply"] == "这桌烟况还没定。"
    assert not any(task.task_type in {SMOKE_QUESTION, SMOKE_UPDATE} for task in store.scheduled_tasks.values())
    assert not channel.events_for(HOST) and not channel.events_for(SEAT)
    with using_clock(lambda: at + timedelta(seconds=1)):
        denied = runtime.tool_gateway.execute(ToolCall(REQUEST_SMOKE, {"game_id": game_id}),
            trace_id=response["trace_id"], conversation_id=channel.private_conversation_id(REQUESTER),
            sender_id=REQUESTER, sender_name="询局人", source_message_id=message.message_id, step_index=4)
    assert denied.error and not denied.state_transitions


@pytest.mark.parametrize("choice,expected", [(("无烟。", "能抽。"), "conflicting"), (("烟况没定。", None), "unconfirmed")])
def test_actual_smoke_recipients_receive_only_own_history_and_can_disagree_or_wait(tmp_path, choice, expected):
    """两位顾客独立看本人历史和实际问题，分歧与未回都要有对应的真实回告。"""
    if not _ARCHIVE.is_dir():
        pytest.skip("immutable Rev10 archive is not present in this checkout")
    archive = Rev10Archive.load(_ARCHIVE)
    prepared = _source(archive)
    people = {person.sender_id: person for person in read_personas(archive.root / "personas.json")}
    store = SQLiteAgentStore(tmp_path / "agent.sqlite3")
    guard = _SmokeReplayGuard(_WriteModel(), tmp_path / "write_authorization.jsonl", prepared)
    runtime = AgentRuntime(llm_client=_ShopModel(), store=store, tool_gateway=guard.guarded_gateway(store),
                           table_availability_client=_AvailabilityModel(), reply_self_review_enabled=True,
                           reply_self_review_client=_ReplyReviewModel())
    channel = SandboxChannel(runtime, room_id=_ROOM, identities={uid: people[uid].name for uid in (HOST, SEAT, REQUESTER)},
                             archive_path=tmp_path / "chat.sqlite3", write_guard=guard, show_verified_write_scope=True)
    choices = dict(zip((HOST, SEAT), choice))
    seen = set()

    class RoleClient:
        def complete(self, messages, **_options):
            context = json.loads(messages[-1]["content"])
            question = context["delivery"]
            uid = question["recipient_id"]
            assert question["text"] == "川麻这桌是无烟的吗？" and context["persona"]["persona_id"] == people[uid].persona_id
            assert any(item["kind"] == "group" for item in context["history"])
            assert all(uid in (item.get("sender_id"), item.get("recipient_id")) for item in context["history"]
                       if item["kind"] == "private")
            seen.add(uid)
            text = choices[uid]
            return json.dumps({"action": "send", "kind": "private", "recipient_id": AGENT_ID,
                "text": text} if text else {"action": "wait"}, ensure_ascii=False)

    try:
        game_id = _seed_origin(store, channel, prepared)
        result = _execute(store, channel, prepared, game_id, tmp_path / "events.jsonl", judge=None,
                          actor=ModelActor(RoleClient()), personas=people)
        assert seen == {HOST, SEAT}
        assert result["status"] == "inconclusive", [key for key, ok in result["hard_checks"].items() if not ok]
        assert all(result["hard_checks"].values())
        assert result["recipient_reply_mode"] == "recipient_model" and "synthetic_occupant_inputs" not in result
        assert result["expected_smoke_outcome"] == result["update_receipts"][0]["outcome"] == expected
        assert {row["recipient"]: row["receipt"]["text"] for row in result["model_recipient_inputs"]} == {
            uid: text for uid, text in choices.items() if text
        }
    finally:
        store._connection.close()


@pytest.mark.parametrize("receipt_scope", ["unsent", "other_request", "recipient_mismatch", "matched"])
def test_smoke_review_approval_requires_scoped_question_delivery(receipt_scope):
    """真实回复审查须拒绝无同次已送达证据的已问声明，模型批准也不能豁免。"""
    stamp = datetime.fromisoformat("2026-11-26T18:37:00+08:00")
    store = InMemoryAgentStore()
    writer = StaticAgentClient(['{"text":"我问了同桌，烟况还没定。"}'])
    reviewer = _ReplyReviewModel()
    runtime = AgentRuntime(llm_client=writer, store=store, reply_self_review_enabled=True,
                           reply_self_review_client=reviewer)
    with using_clock(lambda: stamp):
        game, _ = store.create_game(conversation_id="p:host", requirement={"game_type": "sichuan_mahjong", "start_time_kind": "asap_when_full"}, trace_id="created", known_players=[{"customer_id": "host", "display_name": "桌主"}], registered_by_customer_id="host")
        candidate = ChannelIdentity("test", "guest", "guest", "询局人", "p:guest", can_private_message=True)
        scope = {"request_id": "right-request", "room_id": "room", "requester_id": "guest",
                 "requester_conversation_id": "p:guest", "source_message_id": "actual-ask",
                 "contact_ids": ["host", "other-player"]}
        update = ScheduledAgentTask("update", SMOKE_UPDATE, "game", game.game_id, "p:guest", "guest", "询局人",
                                    stamp, "update", payload=scope)
        question = ScheduledAgentTask("question", SMOKE_QUESTION, "game", game.game_id, "p:host", "host", "桌主",
                                      stamp, "question", payload=scope)
        if receipt_scope == "other_request":
            question = replace(question, payload={**scope, "request_id": "unrelated-request"})
        store.scheduled_tasks[question.task_id] = question
        if receipt_scope != "unsent":
            store.register_message_reference(MessageReference(
                message_id=question.idempotency_key, conversation_id=question.conversation_id,
                business_ref_type=SMOKE_QUESTION, business_ref_id=game.game_id, text="这桌烟况定了吗？",
                recipient_id="intruder" if receipt_scope == "recipient_mismatch" else question.subject_id,
                metadata={"delivery_id": "actual-private-dm", "request_id": question.payload["request_id"]},
            ))
        if receipt_scope == "matched":
            assert _write_smoke_message(runtime, update, (game, candidate, "unconfirmed"), "notice") == "我问了同桌，烟况还没定。"
        else:
            with pytest.raises(RuntimeError, match="needs approved content review"):
                _write_smoke_message(runtime, update, (game, candidate, "unconfirmed"), "notice")
    reviewed, = reviewer.calls
    item, = reviewed["review_items"]
    if receipt_scope == "matched":
        assert item["action_evidence"]["contact_started"] is True
        assert item["action_evidence"]["delivered_contact_count"] == 1
        assert item["action_evidence"]["required_contact_count"] == 2
        assert item["action_evidence"]["answered_contact_count"] == 0
    else:
        assert "action_evidence" not in item


@pytest.mark.parametrize("case", ["first_pass", "new_draft", "same_draft", "no_safe_suggestion", "unsafe_suggestion"])
def test_scheduled_smoke_review_has_no_fake_customer_text(case):
    """原失败问话须作为唯一待审正文；只在正式拒绝后生成不同文案并再审。"""
    original = "11月26日19:00后这桌川麻，是无烟、还是有烟抽？"
    suggestion = "想确认下11月26日19:00后那桌川麻是无烟、还是有烟抽？"
    second_draft = {"new_draft": "想确认一下，11月26日19:00后那桌川麻会抽烟吗？", "same_draft": original}.get(case)
    stamp = datetime.fromisoformat("2026-11-26T18:37:00+08:00")
    store = InMemoryAgentStore()
    writer = StaticAgentClient([json.dumps({"text": draft}, ensure_ascii=False)
                                for draft in (original, second_draft) if draft is not None])
    reviewer = _ReplyReviewModel(first_rejection_suggestion={"first_pass": None, "no_safe_suggestion": "",
        "unsafe_suggestion": "那桌烟况见 pending_table_smoke_questions。"}.get(case, suggestion))
    runtime = AgentRuntime(llm_client=writer, store=store, reply_self_review_enabled=True,
                           reply_self_review_client=reviewer)
    with using_clock(lambda: stamp):
        game, _ = store.create_game(conversation_id="p:host", requirement={"game_type": "sichuan_mahjong", "start_time_kind": "asap_when_full",
                         "opening_not_before_at": "2026-11-26T19:00:00+08:00"}, trace_id="table", known_players=[{"customer_id": "host", "display_name": "桌主"}], registered_by_customer_id="host")
        host = ChannelIdentity("test", "host", "host", "桌主", "p:host", can_private_message=True)
        task = ScheduledAgentTask("question", SMOKE_QUESTION, "game", game.game_id, "p:host", "host", "桌主",
                                  stamp, "question")
        if case in {"same_draft", "no_safe_suggestion", "unsafe_suggestion"}:
            with pytest.raises(RuntimeError, match="needs approved content review"):
                _write_smoke_message(runtime, task, (game, host, "question"), "scheduled")
        else:
            assert _write_smoke_message(runtime, task, (game, host, "question"), "scheduled") == (second_draft or original)
    assert len(writer.calls) == (1 if second_draft is None else 2)
    assert [row["review_items"][0]["text"] for row in reviewer.calls] == (
        [original, second_draft] if second_draft not in {None, original} else [original])
    for row in reviewer.calls:
        current = row["current_message"]
        assert current["text"] == "" and current["metadata"]["input_source"] == "system_trigger"
        assert current["metadata"]["system_trigger"]["trigger_type"] == SMOKE_QUESTION
        item, = row["review_items"]
        assert item["source"] == "scheduled_private_notice" and "action_evidence" not in item
        assert row["customer_visibility_contract"]["content_under_review"] == "review_items[].text"
    if second_draft is not None:
        retry = json.loads(writer.calls[1]["messages"][-1]["content"])
        assert retry["review_status"] == "revise_rejected_body"
        transported = json.dumps(writer.calls[1]["messages"], ensure_ascii=False)
        assert original not in transported and suggestion not in transported
