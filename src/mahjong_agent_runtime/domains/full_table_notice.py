"""把私聊成局的持久化状态转换为受托管群约束的单收件人通知任务。"""

from __future__ import annotations

from datetime import datetime, timedelta
import hashlib
import json
from typing import TYPE_CHECKING

from ..models import Game, GameStatus, ScheduledAgentTask, StateTransition

if TYPE_CHECKING:
    from ..group_chat.models import ChannelIdentity


FULL_TABLE_NOTICE_TASK_TYPE = "group_game_full_notice"
DIRECT_FULL_TABLE_NOTICE = "direct_full_table_notice"
_OCCUPIED_PARTICIPATION = {"joined", "confirmed"}


def full_table_notice_facts(game: Game) -> dict:
    """回告只投影满桌和开场条件，避免连带重述档位、时长、包间或其他顾客。"""
    return {
        "status": game.status.value,
        "remaining_seats": game.remaining_seats(),
        "planned_start_at": game.planned_start_at.isoformat() if game.planned_start_at else None,
        "public_requirement": {
            key: game.requirement[key] for key in ("game_type", "start_time_kind", "start_time") if key in game.requirement
        },
    }


def ready_table_fingerprint(game: Game) -> str:
    """给同一场成局的时间和实际席位取稳定摘要，重开或改期后旧任务不能误发。"""
    snapshot = [
        full_table_notice_facts(game),
        sorted((row.customer_id, row.seat_count) for row in game.participants if row.status in _OCCUPIED_PARTICIPATION),
    ]
    return hashlib.sha256(json.dumps(snapshot, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def full_table_private_contact(store, game: Game, *, room_id: str, customer_id: str) -> ChannelIdentity | None:
    """根据原局关联和同一渠道好友授权核对收件人，群派生通知不跨账号或降级公开发送。"""
    policy = store.get_group_room_policy(room_id)
    if (policy is None or not policy.managed or not policy.board_enabled or not policy.outbound_enabled
            or not any(link.room_id == room_id for link in store.game_conversation_links(game_id=game.game_id))
            or not any(row.customer_id == customer_id and row.status in _OCCUPIED_PARTICIPATION for row in game.participants)):
        return None
    identity = store.get_channel_identity_for_customer(customer_id, channel=policy.channel)
    profile = store.customers.get(customer_id)
    if identity is None or not identity.is_friend or not identity.can_private_message or getattr(profile, "no_contact", False):
        return None
    return identity


def _full_table_notice_contact(
    store, game: Game, *, room_ids: list[str], customer_id: str,
) -> tuple[str, ChannelIdentity] | None:
    """按房间排序选择首个授权好友路线，避免同一人收到跨群重复通知。"""
    for room_id in room_ids:
        identity = full_table_private_contact(store, game, room_id=room_id, customer_id=customer_id)
        if identity is not None:
            return room_id, identity
    return None


def full_table_notice_creation_receipt(
    store, game_id: str, *, conversation_id: str, customer_id: str, at: datetime,
) -> dict[str, str | bool] | None:
    """从已提交的局况核对本人组局中的提醒状态和当前私聊路线，读取不创建任务或通知责任。"""
    try:
        game = store.require_game(game_id)
    except ValueError:
        return None
    if (game.conversation_id != conversation_id or not game.has_active_participant(customer_id)
            or game.status != GameStatus.FORMING or game.remaining_seats() == 0 or game.actual_started_at is not None
            or game.expires_at is not None and game.expires_at <= at):
        return None
    rooms = sorted({link.room_id for link in store.game_conversation_links(game_id=game.game_id)})
    contact = _full_table_notice_contact(store, game, room_ids=rooms, customer_id=customer_id)
    return {
        "status": "not_triggered",
        "same_conversation_private_route_verified": (
            contact is not None and contact[1].private_conversation_id == conversation_id
        ),
    }


def _full_table_notice_key(game_id: str, customer_id: str, fingerprint: str) -> str:
    """同一次成局对同一位顾客只有一个独立的通知责任。"""
    return f"{FULL_TABLE_NOTICE_TASK_TYPE}:{game_id}:{customer_id}:{fingerprint}"


def full_table_join_reply_evidence(
    game: Game, transitions: list[StateTransition], *, customer_id: str, sender_id: str,
) -> dict[str, str] | None:
    """提示补满的顾客可在本次报名回执得知成局；只以真正的满桌迁移为据。"""
    if customer_id != sender_id or not any(
        transition.entity_type == "game" and transition.entity_id == game.game_id
        and transition.reason == "seats_full" and transition.to_status == GameStatus.READY.value
        for transition in transitions
    ):
        return None
    return {
        "status": "ready",
        "reply_instruction": "本人报名让这桌刚好人齐；简短确认加上你刚好人齐即可（如「okk，齐了」），不必说“留好位”或重复客套。"
        "未实际开打就别说已经开打或保证准点。",
    }


def full_table_task_for_direct_reply(store, message, tool_evidence: list[dict], *, trace_id: str) -> ScheduledAgentTask | None:
    """从本轮成功入座、当前满桌快照和确切私聊收件路线绑定可合并的通知。"""
    game_ids = {
        game["game_id"]
        for tool in tool_evidence
        if tool.get("name") in {"join_game", "record_candidate_reply"}
        and tool.get("called") is True and tool.get("allowed") is True and not tool.get("error")
        and isinstance(result := tool.get("result"), dict)
        and (result.get("full_table_notice") or {}).get("status") == "ready"
        and isinstance(game := result.get("game"), dict) and game.get("game_id")
    }
    if len(game_ids) != 1:
        return None
    game = store.games.get(game_ids.pop())
    if game is None or game.status != GameStatus.READY or game.remaining_seats() != 0 or game.actual_started_at is not None:
        return None
    key = _full_table_notice_key(game.game_id, message.sender_id, ready_table_fingerprint(game))
    task = store.scheduled_tasks.get(key)
    if (task is None or task.conversation_id != message.conversation_id or task.subject_id != message.sender_id
            or task.payload.get("completion_reply_trace_id") != trace_id):
        return None
    return task


def full_table_notice_tasks(
    store, game: Game, *, filled_by: str, at: datetime, trace_id: str, notify_filled_by: bool,
) -> list[ScheduledAgentTask]:
    """满桌写事务内安排已占席者的通知，已有专用结果回告的申请人由该回告送达。"""
    expires_at = game.planned_start_at or at + timedelta(minutes=30)
    if (game.status != GameStatus.READY or game.remaining_seats() != 0 or game.actual_started_at is not None
            or expires_at <= at):
        return []
    rooms = sorted({link.room_id for link in store.game_conversation_links(game_id=game.game_id)})
    fingerprint = ready_table_fingerprint(game)
    tasks = []
    for participant in game.participants:
        if (participant.status not in _OCCUPIED_PARTICIPATION
                or participant.customer_id == filled_by and not notify_filled_by):
            continue
        contact = _full_table_notice_contact(store, game, room_ids=rooms, customer_id=participant.customer_id)
        if contact is None:
            continue
        room_id, identity = contact
        key = _full_table_notice_key(game.game_id, identity.customer_id, fingerprint)
        payload = {"room_id": room_id, "channel": identity.channel, "fingerprint": fingerprint,
                   "expires_at": expires_at.isoformat()}
        if participant.customer_id == filled_by:
            payload["completion_reply_trace_id"] = trace_id
        tasks.append(ScheduledAgentTask(
            task_id=key, idempotency_key=key, task_type=FULL_TABLE_NOTICE_TASK_TYPE,
            aggregate_type="game", aggregate_id=game.game_id,
            conversation_id=identity.private_conversation_id, subject_id=identity.customer_id,
            subject_name=identity.public_name, due_at=at, created_at=at, updated_at=at,
            payload=payload,
        ))
    return tasks
