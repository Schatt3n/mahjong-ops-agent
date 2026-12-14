from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import json

import pytest

from mahjong_agent_runtime import (
    AgentRuntime,
    CustomerProfile,
    InMemoryAgentStore,
    InMemoryTraceRecorder,
    SQLiteAgentStore,
    ScheduledAgentTaskScheduler,
    StaticAgentClient,
    UserMessage,
)
from mahjong_agent_runtime.models import RecruitmentStatus, ScheduledTaskStatus, now


def _store(kind: str, tmp_path, name: str = "future_recruitment"):
    if kind == "memory":
        return InMemoryAgentStore()
    return SQLiteAgentStore(tmp_path / f"{name}.sqlite3")


def _future_requirement(start_at, *, stake: str = "0.5") -> dict:
    return {
        "game_type": "hangzhou_mahjong",
        "variant": "caiqiao",
        "stake": stake,
        "smoke_preference": "no_smoking",
        "start_time_kind": "scheduled",
        "planned_start_at": start_at.isoformat(),
        "duration_hours": 4,
        "known_player_count": 1,
        "needed_seats": 3,
    }


def test_iso_start_time_is_used_by_lifecycle_and_recruitment_policy():
    store = InMemoryAgentStore()
    start_at = now() + timedelta(hours=8)
    game = store.create_game(conversation_id="future_iso_start_time", requirement={
            **_future_requirement(start_at),
            "start_time": start_at.isoformat(),
            "planned_start_at": None,
        }, trace_id="trace_future_iso_start_time", known_players=[{"customer_id": "customer_a", "display_name": "客户A"}], registered_by_customer_id="customer_a")[0]

    assert game.planned_start_at == start_at
    assert game.planned_end_at == start_at + timedelta(hours=4)
    assert game.expires_at == start_at + timedelta(hours=4)
    assert game.recruitment_opens_at == start_at - timedelta(hours=2)
    assert game.recruitment_status == RecruitmentStatus.SCHEDULED
    assert store.scheduled_task_for_game(game.game_id) is not None


def test_create_game_normalizes_role_label_without_losing_requester_seats():
    store = InMemoryAgentStore()
    start_at = now() + timedelta(hours=8)
    game = store.create_game(conversation_id="future_requester_seats", requirement=_future_requirement(start_at), trace_id="trace_future_requester_seats", known_players=[
            {
                "customer_id": "customer_a",
                "display_name": "客户A",
                "status": "organizer",
                "seat_count": 2,
                "known_member_ids": ["customer_a"],
                "anonymous_seat_count": 1,
            }
        ], registered_by_customer_id="customer_a")[0]

    assert game.participants[0].status == "joined"
    assert game.seat_summary()["claimed_seats"] == 2
    assert game.seat_summary()["remaining_seats"] == 2


def _create_future_game(store, start_at, *, conversation_id: str = "future_owner", stake: str = "0.5"):
    return store.create_game(conversation_id=conversation_id, requirement=_future_requirement(start_at, stake=stake), trace_id=f"trace_create_{conversation_id}", known_players=[
            {
                "customer_id": "customer_a",
                "display_name": "客户A",
                "status": "confirmed",
                "seat_count": 1,
            }
        ], registered_by_customer_id="customer_a")[0]


def _action_json(*, status: str, tool_calls: list[dict] | None = None, reply: str = "") -> str:
    calls = tool_calls or []
    needs_tool = status == "needs_tool"
    return json.dumps(
        {
            "goal": "在预约局招募窗口开放后继续找人",
            "objective_status": status,
            "reasoning_summary": "根据预约局当前状态继续执行。",
            "objective_state": {
                "current_phase": "recruit_candidates" if needs_tool else "done",
                "known_facts": {},
                "missing_facts": [],
                "blockers": [],
            },
            "objective_plan": [
                {
                    "step_id": "recruit",
                    "title": "查询候选人并生成邀约",
                    "status": "in_progress" if needs_tool else "done",
                    "tool": calls[0]["name"] if calls else None,
                    "depends_on": [],
                    "decision_rule": "以最新工具结果为准。",
                }
            ],
            "plan_revision_reason": "预约局已进入招募窗口。",
            "reply_to_user": reply,
            "tool_calls": calls,
            "needs_human": False,
            "stop_reason": {
                "can_stop": not needs_tool,
                "why": "已完成内部调度" if not needs_tool else "还需要执行工具",
                "pending_work": [] if not needs_tool else [calls[0]["name"]],
                "depends_on_tool_results": False,
            },
            "badcase": None,
        },
        ensure_ascii=False,
    )


@pytest.mark.parametrize("kind", ["memory", "sqlite"])
def test_future_game_is_visible_but_private_recruitment_waits_until_two_hours_before_start(
    kind: str,
    tmp_path,
    monkeypatch,
) -> None:
    store = _store(kind, tmp_path)
    start_at = now() + timedelta(hours=8)
    game = _create_future_game(store, start_at)

    assert game.recruitment_status == RecruitmentStatus.SCHEDULED
    assert game.recruitment_opens_at == start_at - timedelta(hours=2)
    assert store.active_games(game.conversation_id)[0].game_id == game.game_id
    task = store.scheduled_task_for_game(game.game_id)
    assert task is not None
    assert task.status == ScheduledTaskStatus.PENDING
    assert task.due_at == game.recruitment_opens_at

    with pytest.raises(ValueError, match="private candidate outreach is not open yet"):
        store.create_invite_drafts(
            game_id=game.game_id,
            invitations=[
                {
                    "customer_id": "candidate_a",
                    "display_name": "候选人A",
                    "message_text": "明天下午一点，0.5无烟，打吗？",
                }
            ],
            trace_id="trace_early_invite",
        )

    opened, transition = store.open_game_recruitment(
        game.game_id,
        trace_id="trace_open_window",
        at=game.recruitment_opens_at,
    )
    assert opened.recruitment_status == RecruitmentStatus.OPEN
    assert transition is not None
    monkeypatch.setattr(
        "mahjong_agent_runtime.domains.game_domain.now",
        lambda: game.recruitment_opens_at + timedelta(seconds=1),
    )
    drafts, _ = store.create_invite_drafts(
        game_id=game.game_id,
        invitations=[
            {
                "customer_id": "candidate_a",
                "display_name": "候选人A",
                "message_text": "明天下午一点，0.5无烟，打吗？",
            }
        ],
        trace_id="trace_window_invite",
    )
    assert len(drafts) == 1
    assert store.require_game(game.game_id).recruitment_status == RecruitmentStatus.ACTIVE


@pytest.mark.parametrize("kind", ["memory", "sqlite"])
def test_same_customer_can_hold_non_overlapping_today_and_tomorrow_games(kind: str, tmp_path) -> None:
    store = _store(kind, tmp_path, "multiple_days")
    today_start = now() + timedelta(hours=1)
    tomorrow_start = now() + timedelta(days=1, hours=1)
    first = _create_future_game(store, today_start, conversation_id="same_customer")
    second = _create_future_game(store, tomorrow_start, conversation_id="same_customer", stake="1")

    assert [item.game_id for item in store.active_games("same_customer")] == [first.game_id, second.game_id]
    assert store.scheduled_task_for_game(first.game_id) is None
    assert store.scheduled_task_for_game(second.game_id) is not None


def test_sqlite_future_task_survives_restart_and_only_one_node_claims_it(tmp_path) -> None:
    path = tmp_path / "future_restart.sqlite3"
    initial_store = SQLiteAgentStore(path)
    start_at = now() + timedelta(hours=8)
    game = _create_future_game(initial_store, start_at)
    due_at = game.recruitment_opens_at
    assert due_at is not None

    restarted = SQLiteAgentStore(path)
    persisted = restarted.scheduled_task_for_game(game.game_id)
    assert persisted is not None
    assert persisted.due_at == due_at
    stores = [SQLiteAgentStore(path), SQLiteAgentStore(path)]

    def claim(index: int):
        return stores[index].claim_scheduled_task(persisted.task_id, at=due_at)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(claim, range(2)))

    assert sum(item is not None for item in results) == 1
    final_task = SQLiteAgentStore(path).scheduled_task_for_game(game.game_id)
    assert final_task is not None
    assert final_task.status == ScheduledTaskStatus.PROCESSING
    assert final_task.attempts == 1


@pytest.mark.parametrize("kind", ["memory", "sqlite"])
def test_scheduler_executes_due_task_once_and_persists_completion(kind: str, tmp_path) -> None:
    store = _store(kind, tmp_path, "scheduler_once")
    start_at = now() + timedelta(hours=8)
    game = _create_future_game(store, start_at)
    task = store.scheduled_task_for_game(game.game_id)
    assert task is not None
    handled: list[str] = []
    trace = InMemoryTraceRecorder()
    scheduler = ScheduledAgentTaskScheduler(
        store=store,
        handler=lambda claimed, _trace_id: handled.append(claimed.task_id),
        trace_recorder=trace,
    )

    assert scheduler.run_due_once(at=task.due_at) == 1
    assert scheduler.run_due_once(at=task.due_at + timedelta(minutes=1)) == 0
    assert handled == [task.task_id]
    persisted = store.scheduled_task_for_game(game.game_id)
    assert persisted is not None
    assert persisted.status == ScheduledTaskStatus.COMPLETED
    assert persisted.attempts == 1


@pytest.mark.parametrize("kind", ["memory", "sqlite"])
def test_scheduler_retries_failed_work_without_duplicate_parallel_execution(kind: str, tmp_path) -> None:
    store = _store(kind, tmp_path, "scheduler_retry")
    game = _create_future_game(store, now() + timedelta(hours=8))
    task = store.scheduled_task_for_game(game.game_id)
    assert task is not None
    attempts: list[str] = []

    def fail_once(claimed, _trace_id):
        attempts.append(claimed.task_id)
        if len(attempts) == 1:
            raise RuntimeError("temporary provider timeout")

    scheduler = ScheduledAgentTaskScheduler(
        store=store,
        handler=fail_once,
        trace_recorder=InMemoryTraceRecorder(),
        retry_delay_seconds=30,
        max_attempts=3,
    )

    assert scheduler.run_due_once(at=task.due_at) == 1
    retrying = store.scheduled_task_for_game(game.game_id)
    assert retrying is not None
    assert retrying.status == ScheduledTaskStatus.PENDING
    assert retrying.attempts == 1
    assert retrying.last_error == "RuntimeError: temporary provider timeout"
    assert scheduler.run_due_once(at=retrying.due_at) == 1
    completed = store.scheduled_task_for_game(game.game_id)
    assert completed is not None
    assert completed.status == ScheduledTaskStatus.COMPLETED
    assert completed.attempts == 2


@pytest.mark.parametrize("kind", ["memory", "sqlite"])
def test_cancelling_future_game_cancels_pending_recruitment_task(kind: str, tmp_path) -> None:
    store = _store(kind, tmp_path, "cancel_future")
    game = _create_future_game(store, now() + timedelta(hours=8))

    store.update_game_status(
        game_id=game.game_id,
        status="cancelled",
        reason="requester_cancelled_future_reservation",
        trace_id="trace_cancel_future",
    )

    task = store.scheduled_task_for_game(game.game_id)
    assert task is not None
    assert task.status == ScheduledTaskStatus.CANCELLED


@pytest.mark.parametrize("kind", ["memory", "sqlite"])
@pytest.mark.parametrize("proxy", [True, False], ids=["proxy", "requester_withdrew"])
def test_scheduled_recruitment_keeps_original_conversation_subject(kind, proxy, tmp_path, monkeypatch):
    """代约、接管、退席及重新排期都不能把别人的身份接入原会话。"""
    from mahjong_agent_runtime.models import using_clock
    from mahjong_agent_runtime.task_context import TaskContextManager
    from scripts import agent_runtime_app as app

    store = _store(kind, tmp_path)
    request = UserMessage("dm:a", "a", "阿甲", "替阿乙组一桌" if proxy else "我和阿乙约一桌")
    store.upsert_customer(CustomerProfile("a", "阿甲"))
    original = TaskContextManager(store).prepare(request, trace_id="origin").context
    store.append_user_turn(request, "origin")
    private = UserMessage("dm:b", "b", "阿乙", "阿乙的无关私聊原文")
    TaskContextManager(store).prepare(private, trace_id="private")
    store.append_user_turn(private, "private")
    players = [{"customer_id": "b", "display_name": "阿乙"}]
    if not proxy:
        players.insert(0, {"customer_id": "a", "display_name": "阿甲"})
    game, _ = store.create_game(
        conversation_id=request.conversation_id, registered_by_customer_id=request.sender_id,
        requirement=_future_requirement(now() + timedelta(hours=8)),
        known_players=players, trace_id="origin",
    )
    task = store.scheduled_task_for_game(game.game_id)
    assert (task.conversation_id, task.subject_id, task.subject_name) == ("dm:a", "a", "阿甲")
    assert task.payload["task_context_id"] == original.task_context_id

    if proxy:
        store.record_candidate_reply(game_id=game.game_id, customer_id="b", display_name="阿乙",
            status="confirmed", seat_count=1, trace_id="takeover")
    else:
        store.record_candidate_reply(game_id=game.game_id, customer_id="a", display_name="阿甲",
            status="declined", seat_count=1, trace_id="withdraw")
    replacement, _ = store.activate_task_context(
        conversation_id="dm:a", customer_id="a", trace_id="new-goal", activity_at=now(), started_at=now(),
        reason="new_goal", force_new=True, archive_previous=False,
    )
    assert replacement.task_context_id != original.task_context_id
    game, _ = store.update_game_requirement(
        game_id=game.game_id, requirement_patch={"planned_start_at": (now() + timedelta(hours=9)).isoformat()},
        reason="推迟开场", trace_id="reschedule",
    )
    assert game.active_participant_ids() == {"b"}
    task = store.scheduled_task_for_game(game.game_id)
    assert task.subject_id == "a" and task.payload["task_context_id"] == original.task_context_id
    client = StaticAgentClient(outputs=[_action_json(status="completed", reply="内部招募检查已完成。")])
    runtime = AgentRuntime(llm_client=client, store=store, trace_recorder=InMemoryTraceRecorder())
    monkeypatch.setattr(app, "get_runtime", lambda: runtime)
    scheduler = ScheduledAgentTaskScheduler(store, app.handle_due_scheduled_agent_task, runtime.trace_recorder)
    with using_clock(lambda: task.due_at):
        assert scheduler.run_task_once(task.task_id, at=task.due_at) == 1
    assert store.scheduled_task_for_game(game.game_id).status == ScheduledTaskStatus.COMPLETED
    payload = json.loads(client.calls[0]["messages"][-1]["content"])
    message = payload["current_message"]
    assert (message["conversation_id"], message["sender_id"], message["sender_name"]) == ("dm:a", "a", "阿甲")
    assert [item["task_context_id"] for item in payload["recovered_task_contexts"]] == [original.task_context_id]
    assert request.text in str(payload) and private.text not in str(payload)
    assert store.recent_turns("dm:a", 1)[0].metadata["delivery_mode"] == "internal_only"
    assert store.recent_turns("dm:b", 1)[0].content == private.text
    assert not store.outbound_message_drafts


@pytest.mark.parametrize("kind", ["memory", "sqlite"])
def test_first_future_window_after_proxy_takeover_checks_source_before_opening(kind, tmp_path, monkeypatch):
    """先确认后延期时，原委托会话仍属代约人；错绑凭证须在开启招募前拒绝。"""
    from dataclasses import replace
    from mahjong_agent_runtime.models import using_clock
    from mahjong_agent_runtime.task_context import TaskContextManager
    from scripts import agent_runtime_app as app

    store = _store(kind, tmp_path)
    request = UserMessage("dm:a", "a", "阿甲", "替阿乙组一桌")
    original = TaskContextManager(store).prepare(request, trace_id="origin").context
    store.append_user_turn(request, "origin")
    game, _ = store.create_game(
        conversation_id="dm:a", registered_by_customer_id="a", trace_id="origin",
        requirement=_future_requirement(now() + timedelta(hours=1)),
        known_players=[{"customer_id": "b", "display_name": "阿乙"}],
    )
    assert store.scheduled_task_for_game(game.game_id) is None
    store.record_candidate_reply(game_id=game.game_id, customer_id="b", display_name="阿乙",
        status="confirmed", seat_count=1, trace_id="takeover")
    game, _ = store.update_game_requirement(
        game_id=game.game_id, requirement_patch={"planned_start_at": (now() + timedelta(hours=8)).isoformat()},
        reason="推迟开场", trace_id="postpone",
    )
    task = store.scheduled_task_for_game(game.game_id)
    assert task.subject_id == "a" and task.payload["task_context_id"] == original.task_context_id
    client = StaticAgentClient(outputs=[])
    runtime = AgentRuntime(llm_client=client, store=store, trace_recorder=InMemoryTraceRecorder())
    monkeypatch.setattr(app, "get_runtime", lambda: runtime)
    with using_clock(lambda: task.due_at):
        with pytest.raises(ValueError, match="conversation mismatch"):
            app.handle_due_scheduled_agent_task(replace(task, conversation_id="dm:b"), "wrong-conversation")
        with pytest.raises(ValueError, match="task context mismatch"):
            app.handle_due_scheduled_agent_task(replace(task, subject_id="b"), "wrong-subject")
        with pytest.raises(ValueError, match="task context mismatch"):
            app.handle_due_scheduled_agent_task(replace(task, payload={}), "missing-task")
    assert not client.calls
    assert store.require_game(game.game_id).recruitment_status == RecruitmentStatus.SCHEDULED


@pytest.mark.parametrize("kind", ["memory", "sqlite"])
def test_unbound_proxy_takeover_cannot_leave_a_partial_reschedule(kind, tmp_path):
    """缺少原任务且登记人已改变时，首次排期拒绝须连同改期和迁移记录一起撤销。"""
    store = _store(kind, tmp_path)
    game, _ = store.create_game(
        conversation_id="dm:a", registered_by_customer_id="a", trace_id="origin",
        requirement=_future_requirement(now() + timedelta(hours=1)),
        known_players=[{"customer_id": "b", "display_name": "阿乙"}],
    )
    store.record_candidate_reply(game_id=game.game_id, customer_id="b", display_name="阿乙",
        status="confirmed", seat_count=1, trace_id="takeover")
    before = store.require_game(game.game_id).to_dict()
    with pytest.raises(ValueError, match="registered conversation subject"):
        store.update_game_requirement(
            game_id=game.game_id, requirement_patch={"planned_start_at": (now() + timedelta(hours=8)).isoformat()},
            reason="推迟开场", trace_id="postpone",
        )
    assert store.require_game(game.game_id).to_dict() == before
    assert store.scheduled_task_for_game(game.game_id) is None
    assert not any(item.trace_id == "postpone" for item in store.transitions)


def test_due_internal_event_reenters_main_agent_and_creates_candidate_draft(monkeypatch) -> None:
    store = InMemoryAgentStore()
    store.upsert_customer(
        CustomerProfile(
            customer_id="candidate_a",
            display_name="候选人A",
            preferred_games=["hangzhou_mahjong"],
            preferred_stakes=["0.5"],
            smoke_preference="no_smoking",
        )
    )
    game = _create_future_game(store, now() + timedelta(hours=8), conversation_id="future_agent_loop")
    task = store.scheduled_task_for_game(game.game_id)
    assert task is not None
    event_at = task.due_at + timedelta(seconds=1)
    monkeypatch.setattr("mahjong_agent_runtime.domains.game_domain.now", lambda: event_at)
    opened, _ = store.open_game_recruitment(game.game_id, trace_id="trace_open", at=event_at)
    client = StaticAgentClient(
        outputs=[
            _action_json(
                status="needs_tool",
                tool_calls=[
                    {
                        "name": "search_customers",
                        "arguments": {
                            "requirement": opened.requirement,
                            "exclude_customer_ids": ["customer_a"],
                            "limit": 8,
                        },
                        "reason": "招募窗口已开放，查询当前合适候选人。",
                    }
                ],
            ),
            _action_json(
                status="needs_tool",
                tool_calls=[
                    {
                        "name": "create_invite_drafts",
                        "arguments": {
                            "game_id": game.game_id,
                            "invitations": [
                                {
                                    "customer_id": "candidate_a",
                                    "display_name": "候选人A",
                                    "message_text": "明天下午一点，0.5无烟，打4小时，来吗？",
                                }
                            ],
                        },
                        "reason": "为匹配候选人生成待发送邀约。",
                    }
                ],
            ),
            _action_json(status="completed", reply="内部招募任务已执行。"),
        ]
    )
    runtime = AgentRuntime(
        llm_client=client,
        store=store,
        trace_recorder=InMemoryTraceRecorder(),
    )

    result = runtime.handle_system_event(
        UserMessage(
            conversation_id=task.conversation_id,
            sender_id=task.subject_id,
            sender_name=task.subject_name,
            text="预约局招募窗口已开放，请根据当前事实继续找人。",
            message_id=task.idempotency_key,
            metadata={
                "internal_event": True,
                "event_type": "game_recruitment_window_opened",
                "game_id": game.game_id,
            },
        ),
        trace_id="trace_future_agent_loop",
    )

    assert [call.name for action in result.actions for call in action.tool_calls] == [
        "search_customers",
        "create_invite_drafts",
    ]
    assert result.final_reply == "内部招募任务已执行。"
    assert len(store.invite_drafts) == 1
    draft = next(iter(store.invite_drafts.values()))
    assert draft.customer_id == "candidate_a"
    assert draft.message_text == "明天下午一点，0.5无烟，打4小时，来吗？"
    assistant_turn = store.recent_turns(game.conversation_id, 1)[0]
    assert assistant_turn.metadata["internal_event"] is True
    assert assistant_turn.metadata["delivery_mode"] == "internal_only"


@pytest.mark.parametrize("kind", ["memory", "sqlite"])
def test_scheduled_create_game_preserves_recruitment_policy_in_compacted_tool_feedback(kind: str, tmp_path) -> None:
    """未来定时局建局回执经工具结果压缩后，仍须保留 recruitment_policy 及暂不找人指令。"""
    from mahjong_agent_runtime import ToolCall, ToolGateway
    from mahjong_agent_runtime.domains.context_builders.tool_results import compact_tool_result_dict

    store = _store(kind, tmp_path)
    start_at = now() + timedelta(hours=8)
    gateway = ToolGateway(store)
    result = gateway.execute(
        ToolCall(
            name="create_game",
            arguments={"requirement": {
                    "game_type": "national_standard_mahjong",
                    "stake": "1",
                    "smoke_preference": "no_smoking",
                    "start_time_kind": "scheduled",
                    "planned_start_at": start_at.isoformat(),
                }, "known_players": [{"customer_id": "customer_a", "display_name": "客户A", "seat_count": 1}]},
        ),
        trace_id="trace_sched_compact",
        conversation_id="conv_sched_compact",
        sender_id="customer_a",
        sender_name="客户A",
        step_index=1,
    )
    assert result.called and result.allowed, result.error
    compacted = compact_tool_result_dict(result.to_dict())
    assert compacted["result"]["recruitment_policy"]["status"] == "scheduled"
    assert "Do not call search_customers" in compacted["result"]["continuation"]["instruction"]


@pytest.mark.parametrize("kind", ["memory", "sqlite"])
def test_update_game_requirement_accepts_structured_max_duration_hours(kind: str, tmp_path) -> None:
    """更新组局条件工具应支持结构化 max_duration_hours 并持久化到牌局需求。"""
    from mahjong_agent_runtime import ToolCall, ToolGateway

    store = _store(kind, tmp_path)
    game = _create_future_game(store, now() + timedelta(hours=8), conversation_id="conv_patch_dur")
    gateway = ToolGateway(store)
    result = gateway.execute(
        ToolCall(
            name="update_game_requirement",
            arguments={
                "game_id": game.game_id,
                "requirement_patch": {"max_duration_hours": 4},
                "reason": "客户补充本桌最多打四小时",
            },
        ),
        trace_id="trace_patch_dur",
        conversation_id="conv_patch_dur",
        sender_id=game.primary_participant().customer_id,
        sender_name=game.primary_participant().display_name,
        step_index=1,
    )
    assert result.called and result.allowed, result.error
    assert store.require_game(game.game_id).requirement["max_duration_hours"] == 4


def test_review_commitment_evidence_includes_scheduled_recruitment_task(tmp_path) -> None:
    """create_game 落库的 scheduled_recruitment 持久任务应投影为审查依据，避免误拒“到时帮你凑”。"""
    from mahjong_agent_runtime import ToolCall, ToolGateway
    from mahjong_agent_runtime.customer_visible_review import (
        _active_commitment_evidence,
        _follow_up_commitment_violations,
    )

    store = _store("sqlite", tmp_path)
    start_at = now() + timedelta(hours=24)
    gateway = ToolGateway(store)
    result = gateway.execute(
        ToolCall(
            name="create_game",
            arguments={"requirement": {
                    "game_type": "national_standard_mahjong",
                    "stake": "1",
                    "smoke_preference": "no_smoking",
                    "start_time_kind": "scheduled",
                    "planned_start_at": start_at.isoformat(),
                }, "known_players": [{"customer_id": "requester", "display_name": "周岚", "seat_count": 1}]},
        ),
        trace_id="trace_sched_review_ev",
        conversation_id="conv_sched_review_ev",
        sender_id="requester",
        sender_name="周岚",
        step_index=1,
    )
    assert result.called and result.allowed, result.error
    game_id = result.result["game"]["game_id"]
    msg = UserMessage(
        conversation_id="conv_sched_review_ev",
        sender_id="requester",
        sender_name="周岚",
        text="帮我找明天下午两点国标1块无烟的，我一个人。",
        message_id="msg_sched_review_ev",
    )
    evidence = _active_commitment_evidence({}, msg, [], [result.to_dict()])
    expected_ref = f"game:{game_id}:scheduled_recruitment"
    assert any(item["ref"] == expected_ref and item["kind"] == "finite_recheck" for item in evidence)
    violations = _follow_up_commitment_violations(
        "没找到现成的，登记好了：明天下午两点国标1块无烟，还差3位，到时我帮你凑。",
        [{"quote": "到时我帮你凑", "kind": "finite_recheck", "arrangement_ref": expected_ref}],
        evidence,
    )
    assert violations == []
