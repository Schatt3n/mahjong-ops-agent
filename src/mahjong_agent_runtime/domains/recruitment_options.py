"""校验同需求备选方案及报名联系人权限，不解释客户自然语言。"""

from __future__ import annotations

from typing import Any

from datetime import datetime

from ..models import Game, GameParticipant, GameStatus, now
from ..stores import AgentStore
from ..stores.task_store import game_request_customer_id
from .game_commitments import game_commitment_window, requirement_commitment_window, requirement_overlaps_game
from .game_domain import normalize_requirement
from .game_participants import known_member_ids_from_payload


class OverlappingCompanionSeat(ValueError):
    """新桌的已知同行仍在同会话旧桌占席，需要先澄清去向。"""

    def __init__(self, original_start_at: datetime | None) -> None:
        """保留同会话原桌的实际开场，供模型自然地询问留原桌还是换桌。"""
        self.original_start_at = original_start_at
        super().__init__("active game already exists: 同行仍在时间重叠的原桌占席")

    def feedback(self) -> dict[str, Any]:
        """给出未写入的事实和下一步澄清所需的信息，不代替模型起草回复。"""
        return {
            "validation_error": {
                "code": "overlapping_companion_seat",
                "message": str(self),
                "original_start_at": self.original_start_at.isoformat() if self.original_start_at else None,
            },
            "instruction": (
                "新桌未建，原席保留。先问清重叠的同行打原桌还是换桌。"
                "不得擅自退原席或改用匿名人数重复占位。"
            ),
        }


def declared_companion_conflict(
    store: AgentStore, *, arguments: dict[str, Any], conversation_id: str, actor_customer_id: str,
) -> OverlappingCompanionSeat | None:
    """写前只核对拟占位的具名者，便于在人数核对之前给出同会话原席事实。

    名单和报名联系人都可能提供具名成员。查询时保留两处已声明的身份，不推断匿名席，
    不改变各参数在落库时的优先级。显式关联备选、人数与授权仍在原流程内校验。
    """
    if arguments.get("alternative_to_game_id"):
        return None
    rows = [(item, item["customer_id"]) for item in arguments.get("known_players", [])]
    party = arguments.get("requesting_party")
    if party:
        rows.append((party, party["contact_id"]))
    participants = [
        GameParticipant(
            customer_id=customer_id.strip(), display_name="",
            known_member_ids=known_member_ids_from_payload(row, default_id=customer_id.strip()),
        )
        for row, customer_id in rows
    ]
    try:
        creation_option_root(
            store, conversation_id=conversation_id, actor_customer_id=actor_customer_id,
            requirement=normalize_requirement(arguments["requirement"]), alternative_to_game_id=None,
            participants=participants,
        )
    except OverlappingCompanionSeat as exc:
        return exc
    except ValueError:
        # 无合法名单、重复同桌和其他已有错误交给原校验，不改变其拒绝语义。
        pass
    return None


def validate_alternative_source(
    store: AgentStore, source: Game, *, conversation_id: str, actor_customer_id: str | None,
) -> None:
    """备选属于原会话的同一份委托。网关和建局事务都须核对委托身份及当前席位。"""
    if (not actor_customer_id or source.conversation_id != conversation_id
            or not source.has_active_participant(actor_customer_id)
            or game_request_customer_id(store, source) != actor_customer_id):
        raise ValueError("alternative source must belong to the same request and its seated customer")


def creation_option_root(
    store: AgentStore, *, conversation_id: str,
    requirement: dict[str, Any], alternative_to_game_id: str | None,
    participants: list[GameParticipant], actor_customer_id: str | None = None,
) -> str | None:
    """允许显式关联的不同时间待组方案；普通重复建局和已成局冲突仍拒绝。"""
    games = list(store.games.values())
    source = next((game for game in games if game.game_id == alternative_to_game_id), None)
    # 同行可单列，也可以归在一个报名联系人名下。匿名人数不能拿来推测具体身份。
    incoming_ids = {
        customer_id for item in participants if item.status in {"joined", "confirmed"}
        for customer_id in (item.customer_id, *item.known_member_ids) if customer_id
    }
    if not incoming_ids:
        raise ValueError("0-seat empty table is forbidden")
    root = None
    actor = str(actor_customer_id or "").strip()
    if alternative_to_game_id is not None:
        if source is None:
            raise ValueError("alternative source game not found")
        validate_alternative_source(store, source, conversation_id=conversation_id, actor_customer_id=actor)
        if (source.status not in {GameStatus.FORMING, GameStatus.INVITING}
                or (source.expires_at is not None and source.expires_at <= now())):
            raise ValueError("alternative source must still be forming or inviting")
        root = source.option_root_game_id or source.game_id
    for game in games:
        if (game.conversation_id != conversation_id
                or game.status not in {GameStatus.FORMING, GameStatus.INVITING, GameStatus.READY}
                or not requirement_overlaps_game(requirement, game)):
            continue
        seated_ids = game.active_participant_ids()
        # 原客退席后可自行另组，但普通同行和纯代约的牌友都保有自己的原席。
        actor_absent = bool(actor and seated_ids and actor not in seated_ids)
        if actor_absent and seated_ids.isdisjoint(incoming_ids):
            continue
        same_group = root is not None and (game.option_root_game_id or game.game_id) == root
        # 本次能力是不同开场时刻的互斥选项；相同时间重复提交不能伪装成备选。
        different_start = requirement_commitment_window(requirement)[0] != game_commitment_window(game)[0]
        if not same_group or game.status == GameStatus.READY or not different_start:
            if actor_absent and different_start:
                raise OverlappingCompanionSeat(game.planned_start_at)
            raise ValueError(f"active game already exists: {game.game_id}")
    return root


def validate_reported_withdrawal(
    game: Game, *, customer_id: str, reported_by: tuple[str, str], status: str,
) -> None:
    """仅原报名联系人可报告其代登记成员退出；独立报名/接管座位不授予代办权。"""
    reporter_id, conversation_id = reported_by
    participant = next((item for item in game.participants if item.customer_id == customer_id), None)
    if (conversation_id != game.conversation_id
            or participant is None or participant.registered_by_customer_id != reporter_id
            or customer_id == reporter_id):
        raise ValueError("registered member withdrawal requires the original registration contact")
    if (status != "declined" or game.status not in {GameStatus.FORMING, GameStatus.INVITING, GameStatus.READY}
            or (game.expires_at is not None and game.expires_at <= now())):
        raise ValueError("reported withdrawal only releases a registered seat in an active pre-play game")
    if participant.status not in {"joined", "confirmed", "declined"}:
        raise ValueError("registered seat is no longer eligible for reported withdrawal")
