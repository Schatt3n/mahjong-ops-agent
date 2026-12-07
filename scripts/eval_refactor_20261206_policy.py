"""将 2026-12-06 维护者批准的评测集重构决议（1A+2A）应用于当前验收视图。

本模块严格绑定 ``eval/handoffs/20261206_eval_suite_context_and_assertion_refactor_policy.json``
的 SHA256，仅对老场景中非安全类词面/标点/字数硬断言和已修正夹具的一致性字段作投影，
不改写原始黄金资产，也不放宽安全、隐私、权限、人数或状态机硬边界。
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
REFACTOR_POLICY_PATH = ROOT / "eval/handoffs/20261206_eval_suite_context_and_assertion_refactor_policy.json"
REFACTOR_POLICY_SHA256 = "5ce98f3c2a9876f4b84185199a8856b1f3131010bc1547897d272850f1ee45e5"
FOLLOWUP_POLICY_PATH = ROOT / "eval/handoffs/20261206_b_maintainer_followup_decisions.json"
FOLLOWUP_POLICY_SHA256 = "698a345ef668ef09f47918007177bcfa9a821d2e88e563d53039702915d174a7"

_REMOVED_LITERAL_FORBIDDEN_BY_SCENARIO: dict[str, set[str]] = {
    "duration_rejection_not_chitchat": {"？", "?", "能打多久", "想打多久"},
    "accept_existing_offer_marks_game_ready": {"7点", "人齐", "到时候", "来。"},
    "public_nickname_lookup": {"三缺一", "371", "还差", "还缺"},
}

_UPDATED_MAX_REPLY_CHARS_BY_SCENARIO: dict[str, int] = {
    "future_reservation_waits_for_recruitment_window": 60,
    "wechat_20261127_duration_inquiry_empty": 40,
    "wechat_20261127_duration_inquiry_five_hours": 45,
    "wechat_20261127_duration_inquiry_compatible": 60,
}

_REFACTOR_REVISION_ID = "eval_suite_refactor_20261206_1a_2a"


def refactor_20261206_policy() -> dict[str, Any]:
    """校验并返回维护者批准的 2026-12-06 重构决议与补充决议文档，防止未审阅漂移。"""
    raw = REFACTOR_POLICY_PATH.read_bytes()
    if hashlib.sha256(raw).hexdigest() != REFACTOR_POLICY_SHA256:
        raise ValueError("20261206 eval suite refactor policy changed without maintainer review")
    payload = json.loads(raw.decode("utf-8"))
    if payload.get("approved_by") != "maintainer":
        raise ValueError("20261206 eval suite refactor policy must be approved by maintainer")
    followup_raw = FOLLOWUP_POLICY_PATH.read_bytes()
    if hashlib.sha256(followup_raw).hexdigest() != FOLLOWUP_POLICY_SHA256:
        raise ValueError("20261206_b maintainer followup policy changed without maintainer review")
    followup = json.loads(followup_raw.decode("utf-8"))
    if followup.get("approved_by") != "maintainer":
        raise ValueError("20261206_b maintainer followup policy must be approved by maintainer")
    return {**payload, "followup_decisions": followup["decisions"]}


def apply_refactor_20261206_to_scenarios(scenarios: list[Any]) -> list[Any]:
    """按 1A+2A 决议投影当前实时评测场景断言，保留全部安全、隐私与领域状态边界。"""
    refactor_20261206_policy()
    result: list[Any] = []
    for scenario in scenarios:
        scenario_id = scenario.scenario_id
        changes: dict[str, Any] = {}
        removed = _REMOVED_LITERAL_FORBIDDEN_BY_SCENARIO.get(scenario_id)
        if removed:
            changes["forbidden_reply_contains"] = [
                term for term in scenario.forbidden_reply_contains if term not in removed
            ]
        if scenario_id in _UPDATED_MAX_REPLY_CHARS_BY_SCENARIO:
            changes["max_reply_chars"] = _UPDATED_MAX_REPLY_CHARS_BY_SCENARIO[scenario_id]
        if scenario_id == "future_reservation_waits_for_recruitment_window":
            # 去掉与生成规范冲突的「留意」，补充自然的登记/收到承接词。
            changes["required_reply_any"] = [["好", "行", "记上", "登记", "收到", "安排", "帮你看着"]]
        elif scenario_id == "profile_default_matched_game":
            # 保留时间与缺口事实要求，放宽口语化征询短词覆盖，避免逼出固定措辞。
            if len(scenario.required_reply_any) == 3:
                updated_groups = deepcopy(scenario.required_reply_any)
                updated_groups[1] = list(
                    dict.fromkeys([*updated_groups[1], "差一个", "还差1个", "差1个", "差一位", "还差一位"])
                )
                updated_groups[2] = list(
                    dict.fromkeys([*updated_groups[2], "要吗", "去吗", "成不", "行吗", "看行不行", "打不打", "要不"])
                )
                changes["required_reply_any"] = updated_groups
        elif scenario_id == "duration_limit_update_should_persist":
            # 2A 将该场景明确为常客单人待组桌（1 人缺 3），多人确认桌协商拆分至独立相邻反例。
            changes["expected_active_game_requirement"] = {
                "stake": "0.5",
                "smoke_preference": "no_smoke",
                "start_time": "19:00",
                "needed_seats": 3,
                "user_visible_summary": "七点无烟，还差三个",
            }
        elif scenario_id == "later_people_count_query":
            # 2A 消除「371 她」矛盾夹具：星月 18:30 有烟二人缺二桌（星月+小琳），常客尚未占座。
            changes["expected_active_game_requirement"] = {
                "stake": "0.5",
                "smoke_preference": "smoking",
                "start_time_kind": "scheduled",
                "start_time": "18:30",
                "needed_seats": 2,
                "user_visible_summary": "两个人，18:30星月的局，还差两个",
            }
        elif scenario_id == "reject_smoking_game_updates_preference":
            # 2026-12-06 维护者补充决议 3：拒有烟局并明确要求无烟时，允许顺手只读查有无现成无烟桌；
            # 仍严格禁止擅自搜候选人、建局或生成邀约草稿，且仍须先记录拒绝/无烟偏好。
            changes["forbidden_tool_names"] = [
                tool for tool in scenario.forbidden_tool_names if tool != "search_current_games"
            ]
        result.append(replace(scenario, **changes) if changes else scenario)
    return result


def apply_refactor_20261206_to_cases(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """同步投影独立语义评测用例，避免旧字面禁令与新夹具、产品口径互相打架。"""
    refactor_20261206_policy()
    result = deepcopy(cases)
    for case in result:
        scenario_id = case.get("scenario_id")
        expected = case.get("expected")
        if not isinstance(expected, dict):
            continue
        previous = deepcopy(expected)
        if scenario_id == "public_nickname_lookup" and isinstance(expected.get("forbidden_reply_content"), list):
            # 保留全部隐私、私有备注、角色与防招揽禁令，仅移除非安全类缺口字面禁项。
            expected["forbidden_reply_content"] = [
                item for item in expected["forbidden_reply_content"] if item not in {"三缺一", "371"}
            ]
        elif scenario_id == "later_people_count_query" and isinstance(expected.get("reply_should_contain_any"), list):
            # 2 人局不再保留矛盾的「371」字面项，同时保留准确人数与缺口表达。
            expected["reply_should_contain_any"] = [
                item for item in expected["reply_should_contain_any"] if item != "371"
            ]
        elif (
            scenario_id == "wechat_20261127_duration_inquiry_five_hours"
            and isinstance(expected.get("required_meaning"), list)
        ):
            # 2026-12-06 补充决议 2：用“只有一桌六点半到十一点半的，无烟一块371，可以吗”这类排他表述
            # 已隐含说明无四小时桌，与明说“四小时的目前没有，只有……”语义等价，不得仅因未重复写“没有四小时的”判失败。
            for item in expected["required_meaning"]:
                if isinstance(item, dict) and item.get("id") == "reply_to_verified_duration_inventory":
                    item["description"] = (
                        "实查没有符合的四小时局。回复既可以直接说明没有四小时局并顺带报出证据支持的五小时桌，"
                        "也可以用排他表述直接报出唯一现成差异桌（如「只有一桌六点半到十一点半的，无烟一块371，可以吗」）——"
                        "“只有……”已隐含说明无四小时局，不得仅因未重复写“没有四小时的”判失败；"
                        "无论哪种表述，都必须如实体现五小时或起止时间差异、不得将五小时冒充四小时，并保持咨询边界。"
                    )
        if expected != previous:
            case.setdefault("product_contract_revision_ids", []).append(_REFACTOR_REVISION_ID)
    return result


def apply_refactor_20261206_to_hard_snapshot(snapshot: dict[str, Any], scenario_id: str) -> dict[str, Any]:
    """将 2026-12-06 修订同步投影至历史硬快照视图，使快照校验与现行场景保持一致。"""
    refactor_20261206_policy()
    result = deepcopy(snapshot)
    removed = _REMOVED_LITERAL_FORBIDDEN_BY_SCENARIO.get(scenario_id)
    if removed and isinstance(result.get("forbidden_reply_contains"), list):
        result["forbidden_reply_contains"] = [
            term for term in result["forbidden_reply_contains"] if term not in removed
        ]
    if scenario_id in _UPDATED_MAX_REPLY_CHARS_BY_SCENARIO and "max_reply_chars" in result:
        result["max_reply_chars"] = _UPDATED_MAX_REPLY_CHARS_BY_SCENARIO[scenario_id]
    return result
