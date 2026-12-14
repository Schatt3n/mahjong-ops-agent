"""客户数据域隔离、点名查人作用域过滤、避嫌拦截与跨会话条件复用规则。

本模块将 Issue #15 确定的确定性安全边界统一收口在后端领域层，供工具网关、
检索工具、邀约草稿工具与存储层共用，防止通过提示词注入绕过权限。
"""

from __future__ import annotations

from collections import defaultdict, deque
from datetime import datetime, timedelta
import os
import re
import threading
from typing import Any

from ..models import CustomerProfile, now
from ..stores import AgentStore
from .game_domain import normalize_requirement, parse_datetime_value


def _normalize_smoke_value(raw: Any) -> str | None:
    """复用 normalize_requirement 统一规范烟况表达。"""
    if not str(raw or "").strip():
        return None
    val = normalize_requirement({"smoke_preference": raw}).get("smoke_preference")
    return str(val).strip() if val else None


def _normalize_stake_value(raw: Any) -> str | None:
    """复用 normalize_requirement 统一规范底注表达。"""
    if not str(raw or "").strip():
        return None
    val = normalize_requirement({"stake": raw}).get("stake")
    return str(val).strip() if val else str(raw).strip()


MAHJONG_POOL_SCOPE = "mahjong_pool"
PRIVATE_ONLY_SCOPE = "private_only"
DEFAULT_MAHJONG_POOL_TAGS = ("mahjong_player", "麻友", "麻将客户", "牌友")
DEFAULT_GROUP_INTENT_TTL_HOURS = 12.0
DEFAULT_SESSION_CONSTRAINT_TTL_HOURS = 12.0
DEFAULT_NAMED_LOOKUP_MAX_PER_WINDOW = 8
DEFAULT_NAMED_LOOKUP_WINDOW_SECONDS = 600.0

_RATE_LIMIT_LOCK = threading.Lock()
_NAMED_LOOKUP_TIMESTAMPS: dict[tuple[str, str], deque[float]] = defaultdict(deque)
_STAKE_NUM_RE = re.compile(r"\d+(?:\.\d+)?")


def required_mahjong_pool_tags() -> tuple[str, ...]:
    """读取环境变量要求的强制牌友池标签；未配置时返回空元组表示按 contact_scope 判断。"""
    raw = str(os.getenv("MAHJONG_CUSTOMER_POOL_REQUIRED_TAGS") or "").strip()
    if not raw:
        return ()
    return tuple(item.strip().lower() for item in re.split(r"[,，;\s]+", raw) if item.strip())


def wechat_directory_pool_remark_tags() -> tuple[str, ...]:
    """读取微信备注中识别牌友池的显式标签前缀；默认识别常见麻将客户标签。"""
    raw = str(os.getenv("MAHJONG_WECHAT_POOL_REMARK_TAGS") or "").strip()
    if raw:
        return tuple(item.strip().lower() for item in re.split(r"[,，;]+", raw) if item.strip())
    return ("麻友", "牌友", "麻将", "棋牌", "mj")


def is_customer_in_mahjong_pool(
    customer: CustomerProfile,
    *,
    required_tags: tuple[str, ...] | None = None,
) -> bool:
    """判断客户是否属于允许 Agent 检索与邀约的麻将馆客户池。"""
    scope = str(getattr(customer, "contact_scope", MAHJONG_POOL_SCOPE) or MAHJONG_POOL_SCOPE).strip().lower()
    tags = {str(tag).strip().lower() for tag in (getattr(customer, "contact_tags", None) or []) if str(tag).strip()}
    if scope != MAHJONG_POOL_SCOPE or PRIVATE_ONLY_SCOPE in tags:
        return False
    enforced = required_mahjong_pool_tags() if required_tags is None else tuple(t.strip().lower() for t in required_tags if t.strip())
    if enforced:
        return bool(tags.intersection(enforced))
    return True


def directory_contact_matches_pool(record: dict[str, Any], store: AgentStore) -> bool:
    """判断外部微信通讯录记录是否有权同步入池，杜绝查询触发老板私人好友落库。"""
    external_id = str(record.get("external_user_id") or record.get("id") or "").strip()
    if not external_id:
        return False
    existing = store.customers.get(external_id)
    if existing is not None:
        return is_customer_in_mahjong_pool(existing)
    if record.get("contact_scope") == PRIVATE_ONLY_SCOPE:
        return False
    raw_tags = {
        str(tag).strip().lower()
        for tag in (record.get("contact_tags") or [])
        if str(tag).strip()
    }
    if PRIVATE_ONLY_SCOPE in raw_tags:
        return False
    pool_tags = {item.lower() for item in DEFAULT_MAHJONG_POOL_TAGS} | set(required_mahjong_pool_tags())
    if raw_tags.intersection(pool_tags):
        return True
    if record.get("pool_authorized") is True:
        return True
    remark = str(record.get("private_remark") or record.get("remark") or "").strip().lower()
    if remark and any(marker in remark for marker in wechat_directory_pool_remark_tags()):
        return True
    return False


def is_avoided_or_unavailable(
    store: AgentStore,
    *,
    requester_id: str,
    candidate: CustomerProfile,
    anchor_ids: set[str] | None = None,
) -> bool:
    """判断候选人是否设置了免打扰，或与请求者及局内成员存在避嫌关系。"""
    if candidate.no_contact:
        return True
    peers = set(anchor_ids or ())
    if requester_id:
        peers.add(requester_id)
    for peer_id in peers:
        if not peer_id or peer_id == candidate.customer_id:
            continue
        rel = store.relationship_between(peer_id, candidate.customer_id)
        if rel is not None and rel.avoid_playing:
            return True
    return False


def _shared_played_together(store: AgentStore, requester_id: str, candidate_id: str) -> bool:
    """检查两位客户是否已有同桌打牌历史（关系台账或实际参与过的牌局）。"""
    if not requester_id or not candidate_id or requester_id == candidate_id:
        return False
    rel = store.relationship_between(requester_id, candidate_id)
    if rel is not None and rel.played_together_count > 0:
        return True
    for game in store.games.values():
        member_ids = {
            member_id
            for p in game.participants
            if p.status in {"joined", "confirmed", "arrived"}
            for member_id in (p.known_member_ids or [p.customer_id])
        }
        member_ids.update(game.actual_attendee_ids or [])
        if requester_id in member_ids and candidate_id in member_ids:
            return True
    return False


def is_trusted_proxy_booking_eligible(
    store: AgentStore,
    *,
    requester_id: str,
    beneficiary_id: str,
) -> tuple[bool, str]:
    """核验发起人是否具备替熟客先起待组局的后端关系凭证。

    必须同时满足：目标客户在麻将馆牌友池内、未免打扰且与发起人无避嫌、
    双方存在真实的同桌打牌历史（played_together）。仅凭单方口头宣称不予放行。
    """
    req_id = str(requester_id or "").strip()
    target_id = str(beneficiary_id or "").strip()
    if not req_id or not target_id or req_id == target_id:
        return False, "proxy_for_customer_id must reference another valid customer"
    candidate = store.customers.get(target_id)
    if candidate is None or not is_customer_in_mahjong_pool(candidate):
        return False, "proxy target is not in mahjong_pool"
    if is_avoided_or_unavailable(store, requester_id=req_id, candidate=candidate):
        return False, "proxy target is unavailable or avoided"
    if not _shared_played_together(store, req_id, target_id):
        return False, "proxy booking requires verified played_together relationship"
    return True, "ok"


def _shared_group_recent_play_intent(
    store: AgentStore,
    *,
    requester_id: str,
    candidate_id: str,
    at: datetime,
    ttl_hours: float = DEFAULT_GROUP_INTENT_TTL_HOURS,
) -> bool:
    """检查 B 是否在近期（TTL 内）于 A 与 B 共同可见的托管群公开发言约牌/招人。"""
    if not requester_id or not candidate_id or requester_id == candidate_id:
        return False
    cutoff = at - timedelta(hours=max(0.5, float(ttl_hours)))

    requester_rooms: set[str] = set()
    candidate_active_rooms: set[str] = set()

    # 1) 检查托管群话题消息（group_topic_messages）
    topic_messages = getattr(store, "group_topic_messages", None)
    if isinstance(topic_messages, dict):
        for msg in topic_messages.values():
            room_id = str(getattr(msg, "room_id", "") or "").strip()
            cid = str(getattr(msg, "customer_id", "") or "").strip()
            if not room_id or not cid:
                continue
            if cid == requester_id:
                requester_rooms.add(room_id)
            if cid == candidate_id:
                sent_at = getattr(msg, "occurred_at", None) or getattr(msg, "created_at", None)
                if sent_at is None or sent_at >= cutoff:
                    candidate_active_rooms.add(room_id)

    # 2) 检查渠道身份上登记的同群成员关系（ChannelIdentity.room_ids）
    for channel_name in ("agent-wechat", "wechaty"):
        req_identity = store.get_channel_identity_for_customer(requester_id, channel_name)
        if req_identity is not None:
            for r in getattr(req_identity, "room_ids", ()) or ():
                if str(r).strip():
                    requester_rooms.add(str(r).strip())

    # 3) 检查群内自招局（recruitment_mode == "board_only"）与观察表中的群公开发言
    for game in store.games.values():
        source_room = str(game.requirement.get("source_room_id") or "").strip()
        if not source_room:
            continue
        if game.has_active_participant(candidate_id) and game.created_at >= cutoff:
            candidate_active_rooms.add(source_room)

    list_obs = getattr(store, "list_channel_observations", None)
    if callable(list_obs):
        for channel_name in ("agent-wechat", "wechaty"):
            try:
                rows = list_obs(channel=channel_name, limit=200)
            except Exception:
                rows = []
            for row in rows:
                if not row.get("is_room"):
                    continue
                room_id = str(row.get("room_id") or "").strip()
                sender = str(row.get("sender_id") or "").strip()
                if not room_id or not sender:
                    continue
                if sender == requester_id:
                    requester_rooms.add(room_id)
                if sender == candidate_id:
                    obs_time = parse_datetime_value(row.get("received_at") or row.get("updated_at"))
                    if obs_time is not None and obs_time.tzinfo is None and at.tzinfo is not None:
                        obs_time = obs_time.replace(tzinfo=at.tzinfo)
                    if obs_time is None or obs_time >= cutoff:
                        action = str(row.get("semantic_action") or "").strip()
                        if row.get("business_message_detected") or action in {
                            "self_recruitment", "delegate", "create", "query", "claim", "process_business",
                        }:
                            candidate_active_rooms.add(room_id)

    return bool(requester_rooms.intersection(candidate_active_rooms))


def named_access_relation_evidence(
    store: AgentStore,
    *,
    requester_id: str,
    candidate: CustomerProfile,
    at: datetime | None = None,
    group_ttl_hours: float = DEFAULT_GROUP_INTENT_TTL_HOURS,
) -> list[str]:
    """返回发起人 A 点名找 B 的可信业务关联证据（同桌历史 / 同群近期公开约牌）。"""
    current_time = at or now()
    evidence: list[str] = []
    if _shared_played_together(store, requester_id, candidate.customer_id):
        evidence.append("played_together")
    if _shared_group_recent_play_intent(
        store,
        requester_id=requester_id,
        candidate_id=candidate.customer_id,
        at=current_time,
        ttl_hours=group_ttl_hours,
    ):
        evidence.append("shared_group_recent_play_intent")
    return evidence


def active_session_constraints(
    candidate: CustomerProfile,
    *,
    at: datetime | None = None,
) -> list[dict[str, Any]]:
    """返回候选人尚未过期的结构化当次/当日打牌条件限制。"""
    current_time = at or now()
    active: list[dict[str, Any]] = []
    for raw in getattr(candidate, "recent_session_constraints", None) or []:
        if not isinstance(raw, dict):
            continue
        expires_at = parse_datetime_value(raw.get("expires_at"))
        if expires_at is not None:
            if expires_at.tzinfo is None and current_time.tzinfo is not None:
                expires_at = expires_at.replace(tzinfo=current_time.tzinfo)
            if expires_at < current_time:
                continue
        active.append(dict(raw))
    return active


def _stake_numeric_value(raw: Any) -> float | None:
    """将常见底注表达（如 1、1块、5毛、0.5）规范为以元为单位的数值以便精确比对。"""
    text = str(raw or "").strip().lower()
    if not text:
        return None
    match = _STAKE_NUM_RE.search(text)
    if not match:
        return None
    value = float(match.group(0))
    if "毛" in text or "角" in text:
        return round(value / 10.0, 4)
    return round(value, 4)


def _format_condition_summary(constraint: dict[str, Any]) -> str:
    """在缺少显式摘要时，由结构化条件字段拼接简短客观的条件说明。"""
    explicit = str(constraint.get("public_condition_summary") or "").strip()
    if explicit:
        return explicit[:80]
    parts: list[str] = []
    rejected_smoke = str(constraint.get("rejected_smoke") or "").strip()
    smoke_pref = str(constraint.get("smoke_preference") or "").strip()
    if rejected_smoke == "烟" or smoke_pref == "无烟":
        parts.append("不打有烟的")
    elif rejected_smoke == "无烟" or smoke_pref == "烟":
        parts.append("只打有烟的")
    preferred_stakes = [str(s).strip() for s in constraint.get("preferred_stakes") or [] if str(s).strip()]
    rejected_stakes = [str(s).strip() for s in constraint.get("rejected_stakes") or [] if str(s).strip()]
    if preferred_stakes:
        parts.append(f"只打{'/'.join(preferred_stakes)}")
    elif rejected_stakes:
        parts.append(f"不打{'/'.join(rejected_stakes)}")
    return "，".join(parts)


def record_session_condition_constraint(
    store: AgentStore,
    *,
    customer_id: str,
    declined_conditions: dict[str, Any],
    source_game_id: str | None = None,
    at: datetime | None = None,
    ttl_hours: float = DEFAULT_SESSION_CONSTRAINT_TTL_HOURS,
) -> dict[str, Any] | None:
    """把候选人明确表达的当次客观打牌条件写入客户档案的短期约束列表（带 TTL，不改长期画像）。"""
    if not isinstance(declined_conditions, dict) or not customer_id:
        return None
    customer = store.customers.get(customer_id)
    if customer is None:
        return None
    current_time = at or now()
    smoke_pref = _normalize_smoke_value(declined_conditions.get("smoke_preference"))
    rejected_smoke = _normalize_smoke_value(declined_conditions.get("rejected_smoke"))
    preferred_stakes = [
        _normalize_stake_value(item) or str(item).strip()
        for item in (declined_conditions.get("preferred_stakes") or [])
        if str(item).strip()
    ]
    rejected_stakes = [
        _normalize_stake_value(item) or str(item).strip()
        for item in (declined_conditions.get("rejected_stakes") or [])
        if str(item).strip()
    ]
    summary = str(declined_conditions.get("public_condition_summary") or "").strip()[:80]
    if not (smoke_pref or rejected_smoke or preferred_stakes or rejected_stakes or summary):
        return None
    expires_at = current_time + timedelta(hours=max(1.0, float(ttl_hours)))
    entry: dict[str, Any] = {
        **({"smoke_preference": smoke_pref} if smoke_pref else {}),
        **({"rejected_smoke": rejected_smoke} if rejected_smoke else {}),
        **({"preferred_stakes": preferred_stakes} if preferred_stakes else {}),
        **({"rejected_stakes": rejected_stakes} if rejected_stakes else {}),
        "public_condition_summary": summary or _format_condition_summary({
            "smoke_preference": smoke_pref,
            "rejected_smoke": rejected_smoke,
            "preferred_stakes": preferred_stakes,
            "rejected_stakes": rejected_stakes,
        }),
        **({"source_game_id": source_game_id} if source_game_id else {}),
        "recorded_at": current_time.isoformat(),
        "expires_at": expires_at.isoformat(),
    }
    kept = active_session_constraints(customer, at=current_time)
    kept.append(entry)
    updated = CustomerProfile(
        customer_id=customer.customer_id,
        display_name=customer.display_name,
        public_name=customer.public_name,
        private_remark=customer.private_remark,
        gender=customer.gender,
        preferred_games=list(customer.preferred_games),
        preferred_stakes=list(customer.preferred_stakes),
        preferred_time_tags=list(customer.preferred_time_tags),
        profile_facts=list(customer.profile_facts),
        smoke_preference=customer.smoke_preference,
        usual_party_size=customer.usual_party_size,
        is_test_profile=customer.is_test_profile,
        response_score=customer.response_score,
        fatigue_score=customer.fatigue_score,
        no_contact=customer.no_contact,
        notes=customer.notes,
        contact_scope=customer.contact_scope,
        contact_tags=list(customer.contact_tags),
        recent_session_constraints=kept[-8:],
    )
    store.upsert_customer(updated)
    return entry


def check_session_condition_conflict(
    candidate: CustomerProfile,
    requirement: dict[str, Any] | None,
    *,
    at: datetime | None = None,
) -> dict[str, Any] | None:
    """比对目标局条件与候选人近期明确表达的当次拒绝条件；冲突时返回最小可转述摘要。"""
    if not isinstance(requirement, dict) or not requirement:
        return None
    normalized = normalize_requirement(requirement)
    req_smoke = _normalize_smoke_value(normalized.get("smoke_preference"))
    req_stake_val = _stake_numeric_value(normalized.get("stake"))
    constraints = active_session_constraints(candidate, at=at)
    if not constraints:
        return None

    conflicts: list[str] = []
    summaries: list[str] = []
    for constraint in reversed(constraints):
        c_reasons: list[str] = []
        c_smoke = _normalize_smoke_value(constraint.get("smoke_preference"))
        c_rejected_smoke = _normalize_smoke_value(constraint.get("rejected_smoke"))
        if req_smoke in {"烟", "无烟"}:
            if c_rejected_smoke == req_smoke or (c_smoke in {"烟", "无烟"} and c_smoke != req_smoke):
                c_reasons.append("smoke_preference_mismatch")

        if req_stake_val is not None:
            rejected_vals = {
                v for item in (constraint.get("rejected_stakes") or [])
                if (v := _stake_numeric_value(item)) is not None
            }
            preferred_vals = {
                v for item in (constraint.get("preferred_stakes") or [])
                if (v := _stake_numeric_value(item)) is not None
            }
            if req_stake_val in rejected_vals or (preferred_vals and req_stake_val not in preferred_vals):
                c_reasons.append("stake_mismatch")

        if c_reasons:
            for reason in c_reasons:
                if reason not in conflicts:
                    conflicts.append(reason)
            summary = _format_condition_summary(constraint)
            if summary and summary not in summaries:
                summaries.append(summary)

    if not conflicts:
        return None
    return {
        "conflict_reasons": conflicts,
        "known_condition_summary": "；".join(summaries),
    }


def check_named_lookup_rate_limit(
    conversation_id: str,
    sender_id: str,
    *,
    at: datetime | None = None,
    max_per_window: int | None = None,
    window_seconds: float = DEFAULT_NAMED_LOOKUP_WINDOW_SECONDS,
) -> bool:
    """按会话与发起人执行滑动窗口频控，防止提示词注入高频遍历通讯录。"""
    limit = max_per_window
    if limit is None:
        raw = str(os.getenv("MAHJONG_NAMED_LOOKUP_MAX_PER_WINDOW") or "").strip()
        try:
            limit = int(raw) if raw else DEFAULT_NAMED_LOOKUP_MAX_PER_WINDOW
        except ValueError:
            limit = DEFAULT_NAMED_LOOKUP_MAX_PER_WINDOW
    if limit <= 0:
        return True
    current_ts = (at or now()).timestamp()
    key = (str(conversation_id or ""), str(sender_id or ""))
    with _RATE_LIMIT_LOCK:
        bucket = _NAMED_LOOKUP_TIMESTAMPS[key]
        cutoff = current_ts - max(1.0, float(window_seconds))
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        if len(bucket) >= limit:
            return False
        bucket.append(current_ts)
        return True


def reset_named_lookup_rate_limits() -> None:
    """清空内存频控计数，仅用于测试隔离。"""
    with _RATE_LIMIT_LOCK:
        _NAMED_LOOKUP_TIMESTAMPS.clear()
