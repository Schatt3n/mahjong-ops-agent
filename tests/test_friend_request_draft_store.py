"""验证好友申请能够并发防重、按账号隔离并在重启后核对原回执。"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from threading import Barrier

import pytest

from mahjong_agent_runtime import InMemoryAgentStore, SQLiteAgentStore
from mahjong_agent_runtime.friend_request_drafts import FriendRequestDraft
from mahjong_agent_runtime.models import using_clock


STAMP = datetime.fromisoformat("2026-12-07T18:00:00+08:00")


def _draft(draft_id="draft-1", *, scope="fixture-scope", updated_at=STAMP):
    return FriendRequestDraft(
        draft_id=draft_id,
        scope=scope,
        room_id="fixture-group",
        message_id="fixture-message",
        display_name="测试申请人",
        recipient_ref="fixture-opaque-ref",
        greeting="你好，我是店主。",
        expires_at=STAMP + timedelta(minutes=5),
        trace_id="draft-trace",
        updated_at=updated_at,
    )


@pytest.fixture(params=["memory", "sqlite"])
def store(request, tmp_path):
    if request.param == "memory":
        yield InMemoryAgentStore()
        return
    sqlite_store = SQLiteAgentStore(tmp_path / "drafts.sqlite3")
    try:
        yield sqlite_store
    finally:
        sqlite_store._connection.close()


def test_save_friend_draft_reuses_original_and_lists_only_bound_scope(store):
    draft = _draft()
    saved = store.save_friend_request_draft(draft)
    duplicate = replace(draft, greeting="替换招呼语", recipient_ref="wrong-ref", scope="wrong-scope")
    assert store.save_friend_request_draft(duplicate) == saved == draft
    assert store.get_friend_request_draft(draft.draft_id) == draft
    assert store.get_friend_request_draft("missing") is None

    other = _draft("other-draft", scope="other-scope", updated_at=STAMP + timedelta(minutes=1))
    same_scope = _draft("same-scope-draft", updated_at=(STAMP - timedelta(seconds=1)).astimezone(UTC))
    store.save_friend_request_draft(other)
    store.save_friend_request_draft(same_scope)
    assert store.list_friend_request_drafts(limit=1) == [other]
    assert store.list_friend_request_drafts(scope=draft.scope, limit=1) == [draft]
    assert store.list_friend_request_drafts(scope=draft.scope) == [draft, same_scope]
    assert store.list_friend_request_drafts(scope="missing") == []
    assert store.list_friend_request_drafts(limit=0) == []


def test_friend_draft_claim_fences_concurrent_confirmation_and_expiry(store):
    draft = _draft()
    store.save_friend_request_draft(draft)
    expired_at = draft.expires_at.astimezone(UTC)
    assert store.claim_friend_request_draft(draft.draft_id, at=expired_at) is None
    assert store.get_friend_request_draft(draft.draft_id) == draft
    assert store.claim_friend_request_draft("missing", at=STAMP) is None

    contender = SQLiteAgentStore(store.path) if isinstance(store, SQLiteAgentStore) else store
    barrier = Barrier(2)

    def claim(active_store):
        barrier.wait(timeout=5)
        return active_store.claim_friend_request_draft(draft.draft_id, at=STAMP)

    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            attempts = [executor.submit(claim, active_store) for active_store in (store, contender)]
            results = [attempt.result(timeout=8) for attempt in attempts]
        claimed = [result for result in results if result is not None]
        assert claimed == [replace(draft, state="submitting")]
        assert store.save_friend_request_draft(draft) == claimed[0]
        assert store.claim_friend_request_draft(draft.draft_id, at=STAMP) is None
    finally:
        if contender is not store:
            contender._connection.close()


@pytest.mark.parametrize("terminal", ["succeeded", "failed"])
def test_friend_draft_status_keeps_strongest_evidence(store, terminal):
    draft = _draft()
    store.save_friend_request_draft(draft)
    assert store.record_friend_request_draft_result(draft.draft_id, state=terminal, trace_id="unclaimed") == draft
    assert store.record_friend_request_draft_result("missing", state=terminal, trace_id="missing") is None
    assert store.claim_friend_request_draft(draft.draft_id, at=STAMP).state == "submitting"

    with using_clock(lambda: STAMP + timedelta(seconds=1)):
        unknown = store.record_friend_request_draft_result(draft.draft_id, state="unknown", trace_id="submit-trace")
    assert unknown.state == "unknown"
    assert unknown.trace_id == "submit-trace"
    with using_clock(lambda: STAMP + timedelta(seconds=3)):
        pending = store.record_friend_request_draft_result(draft.draft_id, state="pending", trace_id="pending-trace")
    assert pending.state == "pending"
    assert pending.updated_at > unknown.updated_at
    assert store.record_friend_request_draft_result(draft.draft_id, state="unknown", trace_id="lost") == pending

    result = store.record_friend_request_draft_result(draft.draft_id, state=terminal, trace_id="final-trace")
    assert result.state == terminal
    assert result.trace_id == "final-trace"
    opposite = "failed" if terminal == "succeeded" else "succeeded"
    assert store.record_friend_request_draft_result(draft.draft_id, state=opposite, trace_id="contradiction") == result
    assert store.get_friend_request_draft(draft.draft_id) == result


def test_sqlite_friend_draft_reopens_submission_and_preserves_exact_intent(tmp_path):
    path = tmp_path / "restart-drafts.sqlite3"
    draft = _draft()
    first = SQLiteAgentStore(path)
    try:
        first.save_friend_request_draft(draft)
        claimed = first.claim_friend_request_draft(draft.draft_id, at=STAMP)
    finally:
        first._connection.close()

    second = SQLiteAgentStore(path)
    try:
        assert second.list_friend_request_drafts(scope=draft.scope) == [claimed]
        assert second.claim_friend_request_draft(draft.draft_id, at=STAMP) is None
        recovered = second.record_friend_request_draft_result(draft.draft_id, state="pending", trace_id="receipt")
        assert recovered.state == "pending"
        assert recovered.trace_id == "receipt"
        assert recovered.recipient_ref == draft.recipient_ref
        assert recovered.greeting == draft.greeting
        assert recovered.room_id == draft.room_id
        assert recovered.message_id == draft.message_id
    finally:
        second._connection.close()


def test_sqlite_adds_friend_drafts_to_existing_schema_without_touching_evidence(tmp_path):
    path = tmp_path / "existing.sqlite3"
    before = SQLiteAgentStore(path)
    try:
        evidence = before.record_badcase({"reason": "fixture"}, trace_id="existing-trace", conversation_id="fixture")
        with before._connection:
            before._connection.execute("DROP TABLE runtime_friend_request_drafts")
    finally:
        before._connection.close()

    upgraded = SQLiteAgentStore(path)
    try:
        assert upgraded.badcases == [evidence]
        assert upgraded.list_friend_request_drafts() == []
        assert upgraded.save_friend_request_draft(_draft()) == _draft()
    finally:
        upgraded._connection.close()
