"""实现工具域中的continuation能力，供可信工具网关调用。

"""

from __future__ import annotations

from typing import Any

from ...models import Game
from ...stores import AgentStore
from ..customer_domain import current_game_decision_required_fields
from ..game_domain import merge_requirement_patch, normalize_requirement
from ..invitation_policy import invite_duration_terms
from ..model_context import public_game_lookup_projection


def create_game_continuation(game: Game) -> dict[str, Any]:
    """创建牌局continuation，并返回持久化后的权威结果。

    """

    remaining = game.remaining_seats()
    if remaining <= 0:
        return _continuation(
            can_stop=True,
            obligation_id=f"game:{game.game_id}:recruitment",
            reason="The newly created game is already full.",
            game=game,
        )
    if game.recruitment_status.value == "scheduled":
        return _continuation(
            can_stop=True,
            obligation_id=f"game:{game.game_id}:scheduled_recruitment",
            reason="Recruitment is durably delegated to the scheduled trigger window.",
            game=game,
            instruction=(
                "Recruitment window has not opened yet (recruitment_status=scheduled). "
                "Do not call search_customers or create_invite_drafts now; acknowledge briefly in natural owner tone "
                "(e.g. you will look for players closer to the time) without restating the user's terms or saying 'registered'."
            ),
        )
    return _continuation(
        can_stop=False,
        obligation_id=f"game:{game.game_id}:candidate_discovery",
        reason="The game is immediately recruitable and still has open seats.",
        game=game,
        pending_capabilities=["discover_candidates"],
        suggested_tools=["search_customers"],
        instruction=(
            "Do not finish with only an acknowledgement. Continue the existing plan by discovering candidates "
            "for this game; preserve the authoritative game_id, requirement, seat summary, and excluded members."
        ),
    )


def customer_search_continuation(
    store: AgentStore,
    *,
    conversation_id: str,
    sender_id: str,
    requirement: dict[str, Any],
    candidates: list[dict[str, Any]],
    game: Game | None = None,
) -> dict[str, Any] | None:
    """仅为真实进行中牌局返回续办合同，群看板责任与私人邀约保持可区分的证据。"""

    game = game or find_recruitment_game(
        store,
        conversation_id=conversation_id,
        sender_id=sender_id,
        requirement=requirement,
    )
    if game is None:
        return None
    board_arrangement = store.game_board_arrangement(game.game_id)
    # 历史已发布快照不证明本次条件/人数已更新；当前只以待处理或处理中任务作为刷新责任。
    board_path = bool(board_arrangement["linked_room_count"]) and bool(board_arrangement["pending_task_count"])
    if board_path:
        # 已由后端持久安排群刷新时，候选人存在不意味着必须额外私聊；渠道不交给模型选择。
        # can_stop只结束同步轮，不证明任务已发布、已经联系候选人或承担未来自动私聊通知。
        return _continuation(
            can_stop=True,
            allowed_terminal_statuses=["completed", "waiting_user"],
            obligation_id=f"game:{game.game_id}:candidate_outreach",
            reason=(
                "The game has an authoritative board arrangement with a durable pending or processing "
                "group-board refresh responsibility. The synchronous turn may stop without private outreach."
            ),
            game=game,
            board_arrangement=board_arrangement,
            pending_capabilities=[],
            suggested_tools=["create_invite_drafts"] if candidates else [],
            instruction=(
                "You may stop the recruitment tool work and rely on the arranged group-board path. "
                "A short acknowledgement is sufficient only when no customer-facing condition remains. "
                "Scheduling is not publication; only publication_sent=true proves "
                "a successful board snapshot. Outbound permissions remain independently enforced by the backend. "
                "This arrangement does not mean people were privately contacted, another candidate search was "
                "scheduled, or the requester will receive an automatic private notification. "
                + ("Private invitation drafts are optional, not required; if independently appropriate and authorized, "
                   "use only returned candidates and the existing reviewed-draft path. Do not select groups, change "
                   "channels or enable sending permissions."
                   if candidates else "No invitation draft can be created without candidates.")
            ),
        )
    if not candidates:
        # 候选耗尽允许结束同步轮；开放局只是持久需求，不会自动创建复查或通知任务。
        # 后续责任须由独立的真实安排支撑，不能让工具合同凭局状态承诺继续运行。
        return _continuation(
            can_stop=True,
            allowed_terminal_statuses=["completed", "waiting_user"],
            obligation_id=f"game:{game.game_id}:candidate_outreach",
            reason=(
                "The active game still has open seats, but the current candidate search is exhausted; "
                "the game remains stored and discoverable by future inbound queries. "
                "This result does not schedule another search or a notification."
            ),
            game=game,
            board_arrangement=board_arrangement,
            pending_capabilities=[],
            suggested_tools=[],
            instruction=(
                "The recruitment tool work may stop. A short acknowledgement is sufficient only when no customer-facing condition remains. "
                "Do not claim people were contacted "
                "or promise repeated searching or a later reply without separate authoritative arrangements covering "
                "that responsibility; an open game alone is not such an arrangement. "
                "The board arrangement does not provide an active group publication responsibility; do not claim "
                "that a group refresh or publication was arranged. "
                "No invitation draft can be created without candidates."
            ),
        )
    return _continuation(
        can_stop=False,
        obligation_id=f"game:{game.game_id}:candidate_outreach",
        reason="Candidates were found for an active game with open seats, but no invitation draft exists yet.",
        game=game,
        board_arrangement=board_arrangement,
        pending_capabilities=["prepare_candidate_outreach"],
        suggested_tools=["create_invite_drafts"],
        instruction=(
            "Continue with candidate outreach for this game. Use only returned candidates, create reviewed invite "
            "drafts for the needed seats, and do not expose internal candidate details to the requester."
        ),
    )


def invite_draft_continuation(game_id: str, draft_count: int) -> dict[str, Any]:
    """结束同步草稿阶段，保留外发与后续通知各自需要真实回执的边界。"""

    return {
        "version": 1,
        "can_stop": True,
        "allowed_terminal_statuses": ["completed", "waiting_user"],
        "obligation_id": f"game:{game_id}:candidate_outreach",
        "reason": f"已完成 {max(0, int(draft_count))} 份候选邀约草稿的落库。本工具未发送邀约。",
        "authoritative_facts": {
            "game_id": game_id, "draft_count": max(0, int(draft_count)), "invite_delivery_verified": False,
        },
        "pending_capabilities": [],
        "suggested_tools": [],
        "instruction": (
            "可以结束本轮工具调用。先答顾客问的实际局况，再按回执说当前进度。"
            "这份回执只证明草稿已记录。说已经问人或答应后续通知，分别要有该动作的实证；"
            "对客严禁提及“消息已拟好/草稿已建/待审批回头再发”等后台过程，直接用老板自然动作短句（如“ok，我先找找人，顺便跟他确认一下”）收口。"
        ),
    }


def _continuation(
    *,
    can_stop: bool,
    obligation_id: str,
    reason: str,
    game: Game,
    allowed_terminal_statuses: list[str] | None = None,
    pending_capabilities: list[str] | None = None,
    suggested_tools: list[str] | None = None,
    instruction: str = "",
    board_arrangement: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """投影权威牌局与可选看板责任；安排事实不升级为已外发或持续通知承诺。"""
    seat_summary = game.seat_summary()
    excluded = sorted(
        {
            str(item.get("contact_id") or "")
            for item in game.seat_claims()
            if str(item.get("contact_id") or "").strip()
        }
    )
    authoritative_facts = {
        "game_id": game.game_id,
        "requirement": dict(game.requirement),
        "seat_summary": seat_summary,
        "exclude_customer_ids": excluded,
        "recruitment_status": game.recruitment_status.value,
    }
    if board_arrangement is not None:
        authoritative_facts["board_arrangement"] = dict(board_arrangement)
    if "create_invite_drafts" in (suggested_tools or []):
        # 拟发给候选人的条件单独投影。相邻席位摘要供店家决策与回告委托人，不能据此写进私邀。
        visible = public_game_lookup_projection(game.to_dict())
        terms = {key: value for key, value in visible["requirement"].items() if key in {
            "game_type", "game_variant", "variant", "stake", "stake_range", "stake_label",
            "cap_score", "smoke_preference", "start_time_kind", "start_time",
        }}
        if game.planned_start_at is not None:
            terms["planned_start_at"] = game.planned_start_at.isoformat()
        if (duration := invite_duration_terms(game)["duration_hours"]) is not None:
            terms["duration_hours"] = duration
        authoritative_facts["candidate_invite_terms"] = terms
        instruction += (
            " Drafts for candidates use candidate_invite_terms, including exactly the agreed duration when present. "
            "Seat counts and other participants do not belong in those drafts."
        )
    return {
        "version": 1,
        "can_stop": bool(can_stop),
        "allowed_terminal_statuses": list(allowed_terminal_statuses or (["completed", "waiting_user"] if can_stop else [])),
        "obligation_id": obligation_id,
        "reason": reason,
        "authoritative_facts": authoritative_facts,
        "pending_capabilities": list(pending_capabilities or []),
        "suggested_tools": list(suggested_tools or []),
        "instruction": instruction,
    }


def bind_candidate_search_requirement(
    store: AgentStore,
    *,
    conversation_id: str,
    sender_id: str,
    requirement: dict[str, Any],
    game_id: str | None = None,
) -> tuple[dict[str, Any], Game | None, str | None]:
    """当已存在持久化的 Game 事实时，将候选发现绑定到这些事实。

    模型可以提出用于排序的偏好，但不得在 ``create_game`` 之后成为占用情况的第二真源。显式 ``game_id`` 为首选。为增强韧性，可以推断经过身份验证的会话中单个兼容的进行中牌局。若存在多个兼容牌局，则作为歧义拒绝，而不是静默搜索错误的牌桌。
    """

    proposed = normalize_requirement(requirement)
    active_games = [
        game
        for game in store.active_games(conversation_id)
        if game.remaining_seats() > 0 and game.recruitment_status.value != "scheduled"
    ]
    requested_game_id = str(game_id or "").strip()
    if requested_game_id:
        game = next((item for item in active_games if item.game_id == requested_game_id), None)
        if game is None:
            return proposed, None, (
                "candidate search game is not an active recruitable game in this conversation: "
                f"{requested_game_id}"
            )
        conflicts = current_game_decision_required_fields(proposed, game.requirement)
        if conflicts:
            return proposed, None, (
                "candidate search requirement conflicts with the authoritative game on: "
                + ",".join(conflicts)
            )
    else:
        compatible = [
            game
            for game in active_games
            if not current_game_decision_required_fields(proposed, game.requirement)
        ]
        if not compatible:
            return proposed, None, None
        if len(compatible) > 1:
            return proposed, None, (
                "candidate search is ambiguous across active games; retry with the game_id returned by create_game"
            )
        game = compatible[0]

    seat_summary = game.seat_summary()
    # Game是事实源，接管档位时须清掉提案中互斥的固定值/区间及其派生字段。
    # 直接拼字典会把合法查询和权威局各自的表示混成一个非法条件对象。
    bound = merge_requirement_patch(proposed, dict(game.requirement))
    bound.update(
        {
            "known_player_count": seat_summary["claimed_seats"],
            "needed_seats": seat_summary["remaining_seats"],
            "remaining_seats": seat_summary["remaining_seats"],
            "seats_total": seat_summary["seats_total"],
            "seat_format": f"{seat_summary['claimed_seats']}7{seat_summary['remaining_seats']}",
            "seat_claims": game.seat_claims(),
        }
    )
    if game.seat_claims():
        bound["requesting_party"] = game.seat_claims()[0]
    return normalize_requirement(bound), game, None


def find_recruitment_game(
    store: AgentStore,
    *,
    conversation_id: str,
    sender_id: str,
    requirement: dict[str, Any],
) -> Game | None:
    """查找recruitment牌局；找不到时按合同返回空值。"""
    games = [
        game
        for game in store.active_games(conversation_id)
        if game.remaining_seats() > 0
        and game.recruitment_status.value != "scheduled"
        and not current_game_decision_required_fields(requirement, game.requirement)
    ]
    if not games:
        return None
    games.sort(
        key=lambda game: (
            game.has_active_participant(sender_id),
            game.updated_at,
            game.created_at,
            game.game_id,
        ),
        reverse=True,
    )
    return games[0]


__all__ = [
    "bind_candidate_search_requirement",
    "create_game_continuation",
    "customer_search_continuation",
    "find_recruitment_game",
    "invite_draft_continuation",
]
