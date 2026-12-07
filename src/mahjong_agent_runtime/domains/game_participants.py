"""封装牌局参与者相关的领域规则和不变量。

"""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime
from hashlib import sha256
from typing import TYPE_CHECKING, Any
from ..models import (
    ConversationRole,
    Game,
    GameParticipant,
    GameStatus,
    Party,
    now,
)
from .game_domain import START_KIND_ASAP_WHEN_FULL, normalize_requirement
from .model_context import has_agreed_game_duration
from .value_utils import is_blank_value

if TYPE_CHECKING:
    from ..stores import AgentStore


class ParticipationTermsChangedError(ValueError):
    """占席事务读取的牌桌与本轮审核依据不一致，席位写入未发生。"""


CREATION_PARTY_UNCONFIRMED = "party_seats_unconfirmed"
BOOKED_WITHDRAWAL_CONTRACT = "booked_seat_withdrawal"
TABLE_GROUP_DEPARTURE_SOURCE = "table_group_departure"


class BookedWithdrawalRejected(ValueError):
    """占用席位的退席授权缺失或已经过期，事务不改原席。"""

    def __init__(self, *, stale: bool = False) -> None:
        """区分本人尚未授权和授权依据在写入前变化。"""
        self.code = "booked_withdrawal_scope_changed" if stale else "booked_withdrawal_authorization_required"
        super().__init__("本轮来话或原桌席位已变化，未退席。" if stale else "未核实顾客明确同意退掉原桌席位，未退席。")

    def feedback(self) -> dict[str, Any]:
        """当前可独立完成的查局照常推进，保留对原席的明确授权要求。"""
        return {"validation_error": {"code": self.code, "message": str(self)}, "instruction": (
            "本次未释放席位。撤回等待请求、赶不上原开场或另问新桌本身不授权退席。"
            "继续处理顾客另问的新桌。需要确定是否退出时，只问是否撤原桌本人登记的席位。"
        )}


class ParticipationDeadlineRequiresConfirmation(ValueError):
    """本人仍有明确离店界限，当前牌桌不能证明符合该界限。"""

    def __init__(self, deadline: dict[str, Any], agreed_end: datetime | None) -> None:
        """保存此次报名的可核验条件，供业务拒绝回执使用。"""
        self.deadline = deadline
        self.agreed_end = agreed_end
        super().__init__("顾客的最晚离店条件与当前桌况尚未核实相容，未占席。")

    def validation_error(self) -> dict[str, Any]:
        """只反馈实际同桌约定和本人来源，内部排期默认值不构成可对客承诺。"""
        return {
            "code": "participation_departure_requires_confirmation",
            "message": str(self),
            "customer_deadline": self.deadline,
            "agreed_end_at": self.agreed_end.isoformat() if self.agreed_end else None,
        }


class LateParticipationRequiresConfirmation(ValueError):
    """核实晚到的责任尚未得到当前桌况下的明确同意，占席没有执行。"""

    def __init__(self, status: str) -> None:
        self.status = status
        super().__init__("本桌尚无可用于此次晚到报名的确认，未占席。")

    def validation_error(self) -> dict[str, str]:
        """给模型返回可恢复的阻塞原因，同时保留可审计的稳定规则编号。"""
        return {"code": "late_participation_requires_confirmation", "status": self.status, "message": str(self)}


def participation_table_terms(game: Game) -> dict[str, Any]:
    """提供辨认牌桌的持久化条件，保留实际开场但不给出房态期限。"""

    fields = ("game_type", "game_variant", "stake", "stake_range", "base_stake", "cap_score", "smoke_preference",
              "start_time_kind", "start_time", "duration_kind")
    return {"game_id": game.game_id, "planned_start_at": game.planned_start_at.isoformat() if game.planned_start_at else None,
            "terms": {key: deepcopy(game.requirement[key]) for key in fields if key in game.requirement}}


def booked_withdrawal_state(game: Game, participant: GameParticipant | None) -> dict[str, Any] | None:
    """冻结当前本人席位和影响退席授权的桌况，供写事务做精确比较。"""
    if participant is None or participant.status not in {"joined", "confirmed"}:
        return None
    return {
        "table": participation_table_terms(game), "game_status": game.status.value,
        "planned_end_at": game.planned_end_at.isoformat() if game.planned_end_at else None,
        "game_updated_at": game.updated_at.isoformat(), "seat": participant.to_dict(),
    }


def booked_withdrawal_source_current(store: AgentStore, source: dict[str, Any]) -> bool:
    """按持久来源核对同会话同轮的本人来话与当前顺序，撤回或换轮即失效。"""
    conversation_id = source["conversation_id"]
    if not source["message_id"] or store.conversation_version(conversation_id) != source["conversation_version"]:
        return False
    turn = store.find_conversation_turn(conversation_id, message_id=source["message_id"])
    return bool(turn and turn.role == ConversationRole.USER and turn.sender_id == source["sender_id"]
                and turn.trace_id == source["trace_id"] and not turn.metadata.get("context_invalidated")
                and sha256(turn.content.encode()).hexdigest() == source["message_sha256"])


def validate_group_departure_reply(
    participant: GameParticipant | None, status: str, seat_count: int, *, reported_by: tuple[str, str] | None,
) -> None:
    """守住可信自退群的写入标记，原组局联系人代报和未占座回复不能使用。"""
    if (status != "declined" or reported_by is not None or seat_count != 1 or participant is None
            or participant.status not in {"joined", "confirmed"} or participant.seat_count != 1
            or participant.anonymous_seat_count or set(participant.known_member_ids) - {participant.customer_id}):
        raise ValueError("verified group departure must release exactly the customer's existing seat")


def validate_booked_withdrawal(
    store: AgentStore, game: Game, participant: GameParticipant | None, status: str,
    authorization: dict[str, Any] | None,
) -> None:
    """同一写事务重查当前座位和授权。候选本来没有席位，后来占席时仍先要证据。"""
    if status != "declined" or authorization is None:
        return
    state = booked_withdrawal_state(game, participant)
    expected = authorization.get("state")
    if state is None and expected is None:
        return
    if state is not None:
        state["audit_revision"] = store.game_participation_revision(game.game_id, participant.customer_id)
    if state != expected or not booked_withdrawal_source_current(store, authorization["source"]):
        raise BookedWithdrawalRejected(stale=True)


def validate_current_participation_terms(game: Game, expected_participation_terms: dict[str, Any] | None) -> None:
    """在占席写锁内核对独立授权，已约定时长的桌允许沿用未审的空标记。"""

    if expected_participation_terms and (deadline := expected_participation_terms.get("customer_departure_deadline")):
        agreed_end = game.planned_end_at if has_agreed_game_duration(game.requirement) else None
        latest = deadline.get("must_end_by")
        if latest is None or agreed_end is None or agreed_end > datetime.fromisoformat(latest):
            raise ParticipationDeadlineRequiresConfirmation(deadline, agreed_end)
        expected_participation_terms = expected_participation_terms.get("reviewed_table_terms")
    if expected_participation_terms is None:
        return
    if expected_participation_terms == {} and has_agreed_game_duration(game.requirement):
        return
    if expected_participation_terms != participation_table_terms(game):
        raise ParticipationTermsChangedError("留位授权与当前桌况不一致或时长条件未确认。未占席。")


def validate_game_accepts_confirmation(game: Game) -> None:
    """在 Store 写锁或事务内重查入局前置状态；旧查询不能复活已关闭或过期的局。"""
    if game.status not in {GameStatus.FORMING, GameStatus.INVITING, GameStatus.READY} or (game.expires_at is not None and game.expires_at <= now()):
        raise ValueError(f"game does not accept participation confirmation in current status or expiry: {game.game_id}")


def planned_start_has_passed(game: Game, *, at: datetime) -> bool:
    """固定开场之后的新增占席需要晚到确认；人齐开没有这个时间门槛。"""
    return (
        game.planned_start_at is not None
        and game.requirement.get("start_time_kind") != START_KIND_ASAP_WHEN_FULL
        and at > game.planned_start_at
    )


def validate_late_participation(store: AgentStore, game: Game, *, customer_id: str, seat_count: int) -> None:
    """开场已过或已有晚到协商时，新增承诺需要本人对应当前桌况的有效同意。"""
    if game.planned_start_at is None or game.requirement.get("start_time_kind") == START_KIND_ASAP_WHEN_FULL:
        return
    current = next((participant for participant in game.participants if participant.customer_id == customer_id), None)
    if current is not None and current.status in {"joined", "confirmed"} and current.seat_count >= seat_count:
        return

    # 候选人的本人参与授权仍由入口核对；此处只接收店方已落账的协商结果。
    from ..late_arrival import late_arrival_seat_status

    stamp = now()
    status = late_arrival_seat_status(store, game=game, customer_id=customer_id, at=stamp)
    if status == "accepted":
        if seat_count != 1:
            raise LateParticipationRequiresConfirmation("seat_count_not_approved")
    elif status is not None or planned_start_has_passed(game, at=stamp):
        raise LateParticipationRequiresConfirmation(status or "unverified")


def confirmed_candidate_seat_members(
    *, customer_id: str, seat_count: int, existing_participant: GameParticipant | None,
) -> tuple[list[str], int]:
    """把已确认的候选人数分为具名与匿名席，保留此前已核实的成员。

    报名只给人数时只识别本人。要把席位减少到具名人数以下，须先走独立的退席流程。
    调用方在占席事务内、更新任何邀约或席位前执行校验。
    """
    existing_members = existing_participant.known_member_ids if existing_participant is not None else []
    known_members = list(dict.fromkeys([customer_id, *existing_members]))
    if seat_count < len(known_members):
        raise ValueError("本次确认人数少于已登记的具名成员，未修改原席。")
    return known_members, seat_count - len(known_members)


def normalize_game_participants(
    *,
    organizer_id: str,
    organizer_name: str,
    known_players: list[dict[str, Any]],
    default_requester_seat_count: int = 1,
) -> list[GameParticipant]:
    """规范化牌局参与者，消除等价输入之间的表示差异。

"""
    participants: list[GameParticipant] = []
    seen: set[str] = set()

    requester_id = str(organizer_id or "").strip()
    if requester_id:
        requester_payload = next(
            (
                item
                for item in known_players
                if isinstance(item, dict) and str(item.get("customer_id") or "").strip() == requester_id
            ),
            {},
        )
        other_known_seats = 0
        for item in known_players:
            if not isinstance(item, dict):
                continue
            customer_id = str(item.get("customer_id") or "").strip()
            if not customer_id or customer_id == requester_id:
                continue
            other_known_seats += seat_count_from_payload(item, default=1)
        requester_default_seat_count = default_requester_seat_count
        if not payload_has_explicit_seat_count(requester_payload):
            requester_default_seat_count = max(1, int(default_requester_seat_count or 1) - other_known_seats)
        requester_seat_count = seat_count_from_payload(requester_payload, default=requester_default_seat_count)
        requester_known_member_ids = known_member_ids_from_payload(requester_payload, default_id=requester_id)
        participants.append(
            GameParticipant(
                customer_id=requester_id,
                display_name=str(organizer_name or requester_id),
                status=canonical_game_participant_status(requester_payload.get("status")),
                source="requester",
                seat_count=requester_seat_count,
                party_id=party_id_for_contact(requester_id),
                known_member_ids=requester_known_member_ids,
                anonymous_seat_count=anonymous_seat_count_from_payload(
                    requester_payload,
                    seat_count=requester_seat_count,
                    known_member_ids=requester_known_member_ids,
                ),
            )
        )
        seen.add(requester_id)

    for item in known_players:
        if not isinstance(item, dict):
            continue
        customer_id = str(item.get("customer_id") or "").strip()
        if not customer_id or customer_id in seen:
            continue
        seat_count = seat_count_from_payload(item, default=1)
        known_member_ids = known_member_ids_from_payload(item, default_id=customer_id)
        participants.append(
            GameParticipant(
                customer_id=customer_id,
                display_name=str(item.get("display_name") or customer_id),
                status=canonical_game_participant_status(item.get("status")),
                source=str(item.get("source") or "participant"),
                seat_count=seat_count,
                party_id=party_id_for_contact(customer_id),
                known_member_ids=known_member_ids,
                anonymous_seat_count=anonymous_seat_count_from_payload(
                    item,
                    seat_count=seat_count,
                    known_member_ids=known_member_ids,
                ),
            )
        )
        seen.add(customer_id)
    return participants

def canonical_game_participant_status(value: Any) -> str:
    """生成规范的牌局参与者状态表示，供比较和持久化使用。

    """

    status = str(value or "").strip().lower()
    return "joined" if not status or status == "organizer" else status

def normalize_game_parties(participants: list[GameParticipant]) -> list[Party]:
    """规范化牌局parties，消除等价输入之间的表示差异。"""
    parties: list[Party] = []
    seen: set[str] = set()
    for participant in participants:
        party_id = participant.party_id or party_id_for_contact(participant.customer_id)
        if party_id in seen:
            continue
        seen.add(party_id)
        seat_count = max(1, min(4, int(participant.seat_count or 1)))
        known_member_ids = list(participant.known_member_ids or [participant.customer_id])
        parties.append(
            Party(
                party_id=party_id,
                contact_id=participant.customer_id,
                contact_name=participant.display_name,
                seat_count=seat_count,
                known_member_ids=known_member_ids,
                anonymous_seat_count=max(
                    0,
                    int(participant.anonymous_seat_count or max(0, seat_count - len(known_member_ids))),
                ),
                status=participant.status,
                source=participant.source,
            )
        )
    return parties

def normalize_requirement_with_party(requirement: dict[str, Any], parties: list[Party]) -> dict[str, Any]:
    """规范化组局条件withparty，消除等价输入之间的表示差异。"""
    normalized = dict(requirement)
    claimed_seats = sum(max(1, int(item.seat_count)) for item in parties if item.status in {"joined", "confirmed"})
    if claimed_seats:
        # 参与者行是聚合内的事实源；需求人数只是这些行的快照，
        # 不能维护一份由模型掌控、可能与真实占位漂移的平行计数。
        normalized["known_player_count"] = claimed_seats
        normalized["needed_seats"] = max(0, 4 - claimed_seats)
        normalized["seat_format"] = f"{claimed_seats}7{max(0, 4 - claimed_seats)}"
    if parties:
        normalized["requesting_party"] = parties[0].to_dict()
        normalized["seat_claims"] = [item.to_dict() for item in parties]
    return normalize_requirement(normalized)

def refresh_requirement_seat_snapshot(requirement: dict[str, Any], parties: list[Party], remaining_seats: int) -> dict[str, Any]:
    normalized = dict(requirement)
    claimed_seats = sum(max(1, int(item.seat_count)) for item in parties if item.status in {"joined", "confirmed"})
    normalized["known_player_count"] = claimed_seats
    normalized["needed_seats"] = max(0, int(remaining_seats))
    normalized.pop("requesting_party", None)
    normalized.pop("seat_claims", None)
    return normalize_requirement_with_party(normalized, parties)

def seat_count_from_payload(payload: dict[str, Any], *, default: int = 1) -> int:
    payload = payload if isinstance(payload, dict) else {}
    for key in ("seat_count", "seats", "party_size", "player_count", "current_player_count", "known_player_count"):
        value = payload.get(key)
        if is_blank_value(value):
            continue
        try:
            return max(1, min(4, int(value)))
        except (TypeError, ValueError):
            continue
    return max(1, min(4, int(default or 1)))

def payload_has_explicit_seat_count(payload: dict[str, Any]) -> bool:
    payload = payload if isinstance(payload, dict) else {}
    for key in ("seat_count", "seats", "party_size", "player_count", "current_player_count", "known_player_count"):
        if not is_blank_value(payload.get(key)):
            return True
    return False

def requested_seat_count_from_search_requirement(requirement: dict[str, Any], *, default: int = 1) -> int:
    requirement = requirement if isinstance(requirement, dict) else {}
    requesting_party = requirement.get("requesting_party")
    if isinstance(requesting_party, dict):
        party_payload = {
            key: value
            for key, value in requesting_party.items()
            if key not in {"known_player_count", "current_player_count", "needed_seats"}
        }
        if payload_has_explicit_seat_count(party_payload):
            return seat_count_from_payload(party_payload, default=default)
    sender_party_payload = {
        key: value
        for key, value in requirement.items()
        if key not in {"known_player_count", "current_player_count", "needed_seats"}
    }
    return seat_count_from_payload(sender_party_payload, default=default)

def known_member_ids_from_payload(payload: dict[str, Any], *, default_id: str) -> list[str]:
    payload = payload if isinstance(payload, dict) else {}
    for key in ("known_member_ids", "member_customer_ids", "members", "customer_ids"):
        value = payload.get(key)
        if not isinstance(value, list):
            continue
        ids = [str(item).strip() for item in value if str(item or "").strip()]
        if ids:
            return ids
    return [default_id] if default_id else []

def anonymous_seat_count_from_payload(
    payload: dict[str, Any],
    *,
    seat_count: int,
    known_member_ids: list[str],
) -> int:
    payload = payload if isinstance(payload, dict) else {}
    for key in ("anonymous_seat_count", "unknown_member_count", "unknown_seat_count"):
        value = payload.get(key)
        if is_blank_value(value):
            continue
        try:
            return max(0, min(4, int(value)))
        except (TypeError, ValueError):
            continue
    return max(0, int(seat_count or 1) - len(known_member_ids))

def party_id_for_contact(contact_id: str) -> str:
    return f"party_{str(contact_id or '').strip()}"

def join_projection(game: Game, *, sender_id: str | None, requested_seats: int = 1) -> dict[str, Any]:
    """投影当前请求加入后的容量，不把超容截断后的零剩余误报为刚好人齐。

    已在局中的发送者不重复占座；查询投影不承担已入局party人数变更的写入语义。
    未明确的请求人数沿用调用方既有默认值，不从目标局人数反推己方人数。
    """
    already_joined = bool(
        sender_id
        and any(item.customer_id == sender_id and item.status in {"joined", "confirmed"} for item in game.participants)
    )
    remaining_before = game.remaining_seats()
    seats_to_add = 0 if already_joined else max(1, min(4, int(requested_seats or 1)))
    remaining_after = max(0, remaining_before - seats_to_add)
    return {
        "sender_id": sender_id,
        "sender_already_joined": already_joined,
        "requested_seats": seats_to_add,
        "remaining_seats_before_join": remaining_before,
        "remaining_seats_after_join": remaining_after,
        "would_fill_game": remaining_before > 0 and seats_to_add == remaining_before,
        "would_overfill_game": seats_to_add > remaining_before,
    }
