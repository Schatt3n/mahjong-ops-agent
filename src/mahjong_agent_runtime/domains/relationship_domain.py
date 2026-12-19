"""封装关系domain相关的领域规则和不变量。

"""

from __future__ import annotations

from typing import Any
from ..models import (
    CustomerProfile,
    Game,
    GameParticipant,
    TaskMemory,
)
from .model_context import customer_visible_name
from .value_utils import is_blank_value

def relationship_pair_key(customer_id: str, other_customer_id: str) -> str:
    left = str(customer_id or "").strip()
    right = str(other_customer_id or "").strip()
    return "::".join(sorted([left, right]))

def relationship_anchor_ids(requirement: dict[str, Any], excluded_customer_ids: set[str] | list[str] | None = None) -> list[str]:
    """从已知对局成员和当前请求身份取避嫌依据，忽略已废弃的建局字段。"""
    anchors: list[str] = []
    for key in (
        "existing_player_ids",
        "known_player_ids",
        "participant_ids",
        "current_player_ids",
        "avoid_conflict_with_customer_ids",
    ):
        value = requirement.get(key)
        if isinstance(value, (list, tuple, set)):
            anchors.extend(str(item) for item in value if not is_blank_value(item))
        elif not is_blank_value(value):
            anchors.append(str(value))
    for key in ("requester_id", "sender_id"):
        value = requirement.get(key)
        if not is_blank_value(value):
            anchors.append(str(value))
    anchors.extend(str(item) for item in excluded_customer_ids or [] if not is_blank_value(item))
    return list(dict.fromkeys(item for item in anchors if item))

def task_memory_anchor_ids(
    requirement: dict[str, Any],
    *,
    sender_id: str | None = None,
    excluded_customer_ids: set[str] | list[str] | None = None,
) -> list[str]:
    anchors = relationship_anchor_ids(requirement, excluded_customer_ids)
    if sender_id:
        anchors.append(str(sender_id))
    requesting_party = requirement.get("requesting_party")
    if isinstance(requesting_party, dict):
        for key in ("contact_id", "customer_id"):
            value = requesting_party.get(key)
            if not is_blank_value(value):
                anchors.append(str(value))
        for member_id in requesting_party.get("known_member_ids") or []:
            if not is_blank_value(member_id):
                anchors.append(str(member_id))
    for item in requirement.get("seat_claims") or []:
        if not isinstance(item, dict):
            continue
        for key in ("contact_id", "customer_id"):
            value = item.get(key)
            if not is_blank_value(value):
                anchors.append(str(value))
        for member_id in item.get("known_member_ids") or []:
            if not is_blank_value(member_id):
                anchors.append(str(member_id))
    return list(dict.fromkeys(item for item in anchors if str(item or "").strip()))

def is_avoid_playing_memory(memory: TaskMemory) -> bool:
    """判断任务记忆是否表达“不想和某位牌友同桌”的短期避嫌约束。"""
    memory_type = str(memory.memory_type or "").strip().lower()
    field_name = str(memory.field or "").strip().lower()
    is_avoid_type = memory_type in {
        "relationship", "avoid_playing", "avoid_playing_with", "avoid_play", "preference", "constraint", "task_constraint",
    } or memory_type.startswith("avoid")
    if not is_avoid_type:
        return False
    is_avoid_field = field_name in {
        "avoid_playing", "avoid_customer", "avoid_playing_with", "avoid_participant", "not_play_with",
    } or "avoid" in field_name or "not_play" in field_name
    if not is_avoid_field:
        return False
    value = memory.value
    if isinstance(value, bool):
        return value
    normalized = str(value or "").strip().lower()
    if normalized in {"false", "0", "no", "none", "null", ""}:
        return False
    if normalized in {"true", "1", "yes", "avoid", "不打", "不和他打", "不和她打"}:
        return True
    # 模型常直接把避嫌对象昵称写在 value 中；只要已绑定 target_customer_id 即视为有效避嫌。
    return bool(str(memory.target_customer_id or "").strip())

def game_contains_customer(game: Game, customer_id: str) -> bool:
    target = str(customer_id or "").strip()
    if not target:
        return False
    for participant in game.participants:
        if str(participant.customer_id or "").strip() == target:
            return True
        if target in {str(item) for item in participant.known_member_ids or []}:
            return True
    for party in game.parties:
        if str(party.contact_id or "").strip() == target:
            return True
        if target in {str(item) for item in party.known_member_ids or []}:
            return True
    return False

def score_customer_relationships(
    customer_id: str,
    anchor_ids: list[str],
    relationship_lookup,
) -> tuple[int, list[str], bool]:
    score = 0
    reasons: list[str] = []
    for anchor_id in anchor_ids:
        if not anchor_id or anchor_id == customer_id:
            continue
        relationship = relationship_lookup(customer_id, anchor_id)
        if relationship is None:
            continue
        if relationship.avoid_playing:
            return 0, [f"avoid_playing_with:{anchor_id}"], True
        played_count = max(0, int(relationship.played_together_count))
        if played_count > 0:
            score += min(15, 5 + played_count)
            reasons.append(f"played_together_with:{anchor_id}")
    return score, reasons, False

def relationship_context_for_sender(
    *,
    sender_id: str,
    games: list[Game],
    customers: dict[str, CustomerProfile],
    relationship_lookup,
) -> list[dict[str, Any]]:
    context: list[dict[str, Any]] = []
    seen: set[str] = set()
    for game in games:
        for participant in game.active_participants():
            target_id = str(participant.customer_id or "")
            if not target_id or target_id == sender_id or target_id in seen:
                continue
            seen.add(target_id)
            relationship = relationship_lookup(sender_id, target_id)
            played_count = int(relationship.played_together_count) if relationship else 0
            avoid_playing = bool(relationship.avoid_playing) if relationship else False
            if avoid_playing:
                label = "avoid_playing"
            elif played_count > 0:
                label = "played_before"
            else:
                label = "no_prior_play_record"
            context.append(
                {
                    "customer_id": target_id,
                    "display_name": customer_visible_name(customers, target_id, participant.display_name),
                    "played_together_count": played_count,
                    "avoid_playing": avoid_playing,
                    "relationship_label": label,
                    # 关系事实可以影响匹配，但不等于客户可见事实。
                    # 主模型和审查模型接收显式可见性策略标记，
                    # 不能仅凭字段存在就推断可以对外披露。
                    "visibility": "internal_matching_only",
                    "customer_visible": False,
                    "private_relationship_notes_omitted": bool(relationship and relationship.notes),
                }
            )
    return context


def relationship_avoid_initiated_by(
    relationship: CustomerRelationship | None,
    customer_id: str,
) -> bool:
    """判断一条避嫌关系是否明确由 ``customer_id`` 本人发起。

    历史无向记录（``avoid_initiated_by_customer_ids`` 为空）返回 ``False``，
    确保不会在来源不明时误把他人私下避嫌泄露给当前顾客。
    """
    if relationship is None or not relationship.avoid_playing:
        return False
    target = str(customer_id or "").strip()
    if not target:
        return False
    valid_members = {str(relationship.customer_a_id or "").strip(), str(relationship.customer_b_id or "").strip()}
    if target not in valid_members:
        return False
    initiators = {
        str(item).strip()
        for item in (relationship.avoid_initiated_by_customer_ids or [])
        if str(item or "").strip()
    }
    return target in initiators


def game_participant_customer_ids(game: Game) -> list[str]:
    """收集牌局内全部已知在席参与者的客户 ID（去重保序），供关系冲突与避嫌检查复用。"""
    ids: list[str] = []
    for participant in game.active_participants():
        if str(participant.customer_id or "").strip():
            ids.append(str(participant.customer_id).strip())
        for member_id in participant.known_member_ids or []:
            if str(member_id or "").strip():
                ids.append(str(member_id).strip())
    for party in game.parties:
        if party.status not in {"joined", "confirmed"}:
            continue
        if str(party.contact_id or "").strip():
            ids.append(str(party.contact_id).strip())
        for member_id in party.known_member_ids or []:
            if str(member_id or "").strip():
                ids.append(str(member_id).strip())
    return list(dict.fromkeys(ids))


def self_avoided_public_names_in_game(
    *,
    sender_id: str,
    game: Game,
    customers: dict[str, CustomerProfile],
    relationship_lookup,
    self_task_memory_avoid_ids: set[str] | list[str] | None = None,
) -> list[str]:
    """返回牌局中仅由 ``sender_id`` 本人明确发起避嫌的牌友公开昵称列表。

    边界：
    - 仅包含 ``sender_id`` 自己主动记录（长期单向关系或当前任务记忆）的避嫌对象；
    - 绝不包含“对方私下避嫌本人”或来源不明的旧记录，也不包含同桌无关第三人；
    - 返回值仅使用公开展示名，不暴露内部 ID 或私有备注。
    """
    actor = str(sender_id or "").strip()
    if not actor:
        return []
    task_avoid = {str(item).strip() for item in (self_task_memory_avoid_ids or []) if str(item or "").strip()}
    participant_fallback_names: dict[str, str] = {}
    for participant in game.participants:
        pid = str(participant.customer_id or "").strip()
        if pid and pid not in participant_fallback_names:
            participant_fallback_names[pid] = str(participant.display_name or "")

    names: list[str] = []
    for target_id in game_participant_customer_ids(game):
        if target_id == actor:
            continue
        relationship = relationship_lookup(actor, target_id)
        if target_id in task_avoid or relationship_avoid_initiated_by(relationship, actor):
            visible = customer_visible_name(customers, target_id, participant_fallback_names.get(target_id, ""))
            if visible and visible not in names:
                names.append(visible)
    return names


def game_has_any_avoid_conflict(
    *,
    sender_id: str,
    game: Game,
    relationship_lookup,
    self_task_memory_avoid_ids: set[str] | list[str] | None = None,
) -> bool:
    """判断 ``sender_id`` 与 ``game`` 内任意成员之间是否存在长期或任务级避嫌冲突。"""
    actor = str(sender_id or "").strip()
    if not actor:
        return False
    task_avoid = {str(item).strip() for item in (self_task_memory_avoid_ids or []) if str(item or "").strip()}
    for target_id in game_participant_customer_ids(game):
        if target_id == actor:
            continue
        if target_id in task_avoid:
            return True
        relationship = relationship_lookup(actor, target_id)
        if relationship is not None and relationship.avoid_playing:
            return True
    return False
