"""生成、解析并回写客户可见话术，使业务动作与表达方式保持解耦。"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .customer_visible_contract import (
    FORBIDDEN_CUSTOMER_SERVICE_PHRASES,
    PREFERRED_CANDIDATE_INVITE_PHRASES,
    PREFERRED_OPERATION_ACK_PHRASES,
    PREFERRED_REQUESTER_CURRENT_GAME_PHRASES,
    customer_visible_text_contract_violations,
)
from .models import AgentAction, ToolResult, UserMessage
from .domains.invitation_policy import INVITE_AGREED_DURATION_REQUIRED, invite_includes_agreed_duration
from .domains.query_contract import game_query_strategy_contract


DEFAULT_CUSTOMER_VISIBLE_TEXT_PROMPT_PATH = Path(__file__).with_name("prompts").joinpath(
    "customer_visible_text_generation.md"
)

REAL_OWNER_WECHAT_STYLE_EXAMPLES: tuple[dict[str, str], ...] = (
    {
        "scenario": "给老客户报一个匹配的现成局",
        "good": "七点三缺一，可以不？",
        "bad": "已为您查询到一个符合您条件的0.5无烟杭麻局，请问是否加入？",
        "style_note": "只给决策信息，少复述画像默认或用户已知条件。",
    },
    {
        "scenario": "长段闲聊后回答当前局进展",
        "good": "还没有，还差俩",
        "bad": "当前局仍处于待组局状态，目前还缺2位候选人。",
        "style_note": "接回业务状态，不像系统汇报。",
    },
    {
        "scenario": "回答当前有几个人并给公开昵称",
        "good": "两个人，18.30 星月的局，371 她，打吗？",
        "bad": "目前该局已有2名参与者，公开昵称为星月，是否方便加入？",
        "style_note": "保留公开昵称、时间和缺口，不暴露私有备注。",
    },
    {
        "scenario": "用户接受现成局",
        "good": "okk",
        "bad": "好的，已为您安排，后续请耐心等待通知。",
        "style_note": "确认类回复可以非常短。",
    },
    {
        "scenario": "用户因时长不合适拒绝",
        "good": "好吧，好吧",
        "bad": "已记录您的时长偏好，后续将为您推荐更合适的局。",
        "style_note": "不把内部画像更新讲给客户。",
    },
)


@dataclass(slots=True)
class CustomerVisibleTextGeneration:
    """话术生成模型返回的可见文本、生成依据与置信信息。"""

    reasoning_summary: str = ""
    item_rewrites: list[dict[str, Any]] = field(default_factory=list)

    def rewrite_by_item_id(self) -> dict[str, str]:
        return {
            str(item.get("item_id") or ""): str(item.get("final_text") or "").strip()
            for item in self.item_rewrites
            if str(item.get("item_id") or "").strip() and str(item.get("final_text") or "").strip()
        }

    def to_dict(self) -> dict[str, Any]:
        """转换为只包含可序列化字段的字典表示。"""
        return {
            "reasoning_summary": self.reasoning_summary,
            "item_rewrites": [dict(item) for item in self.item_rewrites],
        }


def build_customer_visible_text_generation_payload(
    *,
    message: UserMessage,
    action: AgentAction,
    items: list[dict[str, Any]],
    context_payload: dict[str, Any],
    generation_scope: str,
) -> dict[str, Any]:
    """仅投影本次获准的文本与当前请求供润色，不复制完整内部上下文。

    该任务仍用于邀请等工具草稿；风格建议不能替代事实、收件人可见性或授权检查。
    主流程最终回复已由主Agent直接生成，不通过这里另行润色。
    """
    _ = context_payload
    public_items = [
        {
            "item_id": str(item.get("item_id") or ""),
            "source": str(item.get("source") or ""),
            "text": str(item.get("text") or ""),
            **({"invite_agreed_duration_hours": item["invite_agreed_duration_hours"]}
               if item.get("source") == "create_invite_drafts" and "invite_agreed_duration_hours" in item else {}),
        }
        for item in items
    ]
    has_invite_duration = any("invite_agreed_duration_hours" in item for item in public_items)
    if generation_scope == "tool_calls":
        # 候选邀约与外发草稿面向其他收件人，不传发起人原话、引用、主模型动作边界及整份查局策略，
        # 只保留各条文稿本身与后端绑定的已约时长，避免隐私越界并显著压缩生成载荷。
        return {
            "generation_scope": generation_scope,
            "items": public_items,
            "generation_goal": (
                "Rewrite only the outbound/invitation text in items into natural mahjong-shop owner WeChat wording. "
                "Keep recipient decision facts intact without leaking organizer context or seat shortages."
            ),
            "semantic_source_of_truth": (
                "Only each item's own text and its verified invite_agreed_duration_hours (when provided) are allowed as factual sources. "
                "Preserve the fixed duration exactly; do not turn it into an approximation, cap or range. "
                "Include invite_agreed_duration_hours in that candidate invitation even if the original draft omitted it. "
                "For candidate invitations (source=create_invite_drafts), remove seat counts, shortage codes (such as 173/272/371/三缺一), "
                "and other customer identities while keeping time, game type, stake, smoke preference, and agreed duration."
                if has_invite_duration else
                "Only each item's own text is allowed as factual source. "
                "For candidate invitations (source=create_invite_drafts), remove seat counts, shortage codes (such as 173/272/371/三缺一), "
                "and other customer identities while keeping all valid public decision facts."
            ),
            "style_quality_contract": {
                "voice": "mahjong_shop_owner_wechat",
                "target": "short, direct, decision-focused Chinese that a mahjong-shop owner would send in WeChat",
                "forbidden_customer_service_phrases": list(FORBIDDEN_CUSTOMER_SERVICE_PHRASES),
                "preferred_short_phrases": list(PREFERRED_CANDIDATE_INVITE_PHRASES),
                "must_preserve_if_present": ["time", "game type", "stake", "smoking condition", "duration", "next decision question"],
            },
            "forbidden_changes": [
                "Do not add people, counts, missing seats, relationships, confirmed status, invite status, or tool execution facts.",
                "Do not disclose seat counts, shortage codes, or other customer identities in candidate invitations.",
                "Do not expose internal process details such as drafts, approval, tools, candidate counts, or backend state labels.",
                "Do not turn an uncertain or unagreed duration into a fixed duration, and never roughen an exact invite_agreed_duration_hours.",
            ],
            "output_contract": {
                "format": "json_object",
                "required_keys": ["reasoning_summary", "item_rewrites"],
                "item_rewrites_contract": {
                    "one_item_per_input_item": True,
                    "item_id": "must equal input items[].item_id",
                    "final_text": "required non-empty customer-visible Chinese text",
                    "semantic_preserved": "required boolean true; false means backend will discard the rewrite",
                    "used_facts": "array of public facts used",
                    "withheld_facts": "array of facts intentionally not disclosed",
                    "style_checks": "array of style/self-check notes",
                    "change_summary": "short description of wording-only changes",
                },
                "invariants": [
                    "Do not output tool calls or Markdown.",
                    "Only use facts explicitly present in each item's text and its verified invite_agreed_duration_hours when provided.",
                    "Do not invent external actions such as already sent or already asked.",
                    "Do not expose internal enum values or backend state labels.",
                    "Every rewrite must set semantic_preserved=true.",
                ],
                "available_tools": [],
            },
        }
    return {
        "generation_scope": generation_scope,
        "game_query_strategy_contract": game_query_strategy_contract(),
        "current_request": {
            "text": str(message.text or ""),
            "quoted_text": str(message.quoted_message.text or "") if message.quoted_message else "",
        },
        "items": public_items,
        "action_boundary": {
            "objective_status": action.objective_status,
            "needs_human": action.needs_human,
            "tool_call_names": [call.name for call in action.tool_calls],
        },
        "generation_goal": (
            "Rewrite only the customer-visible text in items into natural mahjong-shop owner WeChat wording. "
            "This is a semantic-preserving surface rewrite stage, not a business reasoning stage."
        ),
        "semantic_source_of_truth": (
            ("Only items[].text and an item's verified invite_agreed_duration_hours are allowed as factual sources. "
             "Preserve the fixed duration exactly; do not turn it into an approximation, cap or range. "
             "Include it in the candidate invitation even if the original draft omitted it. "
             if has_invite_duration
             else "Only items[].text is allowed as factual source for output. ")
            + "current_request is only used to decide "
            "which already-present facts directly answer the user; it must never introduce new output facts."
        ),
        "reply_relevance_contract": {
            "applies_when": "generation_scope=reply_to_user",
            "priority": (
                "Preserving a coherent customer decision summary overrides brevity. Relevance trimming may remove "
                "adjacent background only when it does not remove an option identifier or decision anchor needed "
                "by the actual current_request or authorized proposal. Available facts are not a mandatory reply checklist."
            ),
            "rule": (
                "Keep the shortest text that fully answers current_request. Facts in items[].text that only describe "
                "adjacent background state may be withheld when the user did not ask for them."
            ),
            "coherent_option_summary_rule": (
                "First check whether the actual current_request or authorized proposal requires a game-status, "
                "player-count, shortage or progress answer, or a decision option. Only in that scope, if an item combines count/status with time, public "
                "nickname or game label, shortage code, or a decision question, treat those clauses as one coherent "
                "option summary and preserve them together. A draft's extra background cannot expand the request; "
                "a names-only or non-progress single-attribute question may omit unrelated time, shortage or invitations. "
                "Counts, shortages and progress are status queries, not single-attribute exemptions; preserve all "
                "their decision anchors even when the user did not explicitly ask for a full summary. "
                "Keep information actually necessary to identify the requested object; never trim by field name alone."
            ),
            "examples_of_unrequested_adjacency": [
                "A name-list question does not also require shortage, time, or a join call-to-action.",
                "Casual chat does not require repeating an active game's time, seat status, or participants.",
                "A pure fact supplement does not require repeating the supplied facts before a short acknowledgement.",
            ],
            "invite_boundary": (
                "When generation_scope is an invite/draft scope, preserve every decision fact needed by the recipient; "
                "do not apply reply-only omission rules."
            ),
        },
        "style_examples": [dict(item) for item in REAL_OWNER_WECHAT_STYLE_EXAMPLES],
        "style_examples_boundary": (
            "style_examples are real owner wording references for tone only. "
            "Never copy facts from examples into a rewrite unless the same facts already appear in items[].text."
        ),
        "allowed_changes": [
            "Normalize awkward visible wording already present in the item text, such as 1 -> 1块 when it is a stake.",
            "Translate internal enum-like words already present in the item text into natural customer wording.",
            "Shorten customer-service wording into natural WeChat wording while preserving the same meaning.",
            "Remove a pure leading salutation when it does not carry business meaning.",
            "For reply_to_user only, omit an adjacent background clause that does not answer current_request; list it in withheld_facts.",
        ],
        "style_quality_contract": {
            "voice": "mahjong_shop_owner_wechat",
            "target": "short, direct, decision-focused Chinese that a mahjong-shop owner would send in WeChat",
            "forbidden_customer_service_phrases": list(FORBIDDEN_CUSTOMER_SERVICE_PHRASES),
            "preferred_short_phrases": [
                *PREFERRED_REQUESTER_CURRENT_GAME_PHRASES,
                *PREFERRED_CANDIDATE_INVITE_PHRASES,
                *PREFERRED_OPERATION_ACK_PHRASES,
            ],
            "source_specific_preferences": [
                "For a real game option, 你打吗/可以不/可以吗/来吗 are natural alternatives; do not bind a fixed closing to recipient role.",
                "Omit already clear unchanged conditions for the actual recipient; keep new differences and unknown decision facts. An accurate echo alone is a style issue.",
            ],
            "must_preserve_if_present": [
                "time",
                "public nickname/group nickname",
                "seat count or shortage code",
                "stake",
                "smoking condition",
                "duration",
                "next decision question",
            ],
            "must_preserve_scope": (
                "Preserve these facts when needed for the actual requested answer, game option or recipient decision. "
                "For reply_to_user, unrelated adjacency may be withheld under reply_relevance_contract; "
                "invite/draft recipients still require all their decision facts."
            ),
        },
        "forbidden_changes": [
            "Do not add people, counts, missing seats, relationships, confirmed status, invite status, or tool execution facts.",
            "Do not infer from active games, customer profiles, conversation history, or tool results; they are intentionally not provided.",
            "Do not turn an uncertain or multi-option reply into a definite operational promise.",
            "Do not expose internal process details such as drafts, approval, tools, candidate counts, or backend state labels.",
            "Do not remove a fact that current_request needs for the customer to understand an option or make the next decision.",
        ],
        "output_contract": {
            "format": "json_object",
            "required_keys": ["reasoning_summary", "item_rewrites"],
            "item_rewrites_contract": {
                "one_item_per_input_item": True,
                "item_id": "must equal input items[].item_id",
                "final_text": "required non-empty customer-visible Chinese text",
                "semantic_preserved": "required boolean true; false means backend will discard the rewrite",
                "used_facts": "array of public facts used",
                "withheld_facts": "array of facts intentionally not disclosed",
                "style_checks": "array of style/self-check notes",
                "change_summary": "short description of wording-only changes",
            },
            "invariants": [
                "Do not output tool calls.",
                "Do not output Markdown.",
                "Only use facts explicitly present in input items[].text and that item's verified invite_agreed_duration_hours when provided.",
                "Use current_request only to enforce reply relevance, never as a source of new output facts.",
                "Never repair missing business facts in this stage.",
                "Do not invent external actions such as already sent or already asked.",
                "Do not expose internal enum values or backend state labels.",
                "Keep customer-visible wording short and natural.",
                "Every rewrite must set semantic_preserved=true.",
            ],
            "available_tools": [],
        },
    }


def parse_customer_visible_text_generation(
    raw_response: str,
    items: list[dict[str, Any]],
) -> tuple[CustomerVisibleTextGeneration, list[str]]:
    """解析客户客户可见textgeneration，并把非结构化输入转换为稳定合同。"""
    try:
        payload = json.loads(raw_response)
    except json.JSONDecodeError as exc:
        return CustomerVisibleTextGeneration(), [f"text generation is not valid JSON: {exc.msg}"]
    if not isinstance(payload, dict):
        return CustomerVisibleTextGeneration(), ["text generation JSON root must be object"]
    errors: list[str] = []
    if not isinstance(payload.get("reasoning_summary"), str):
        errors.append("reasoning_summary must be string")
    raw_rewrites = payload.get("item_rewrites")
    if not isinstance(raw_rewrites, list):
        errors.append("item_rewrites must be array")
        raw_rewrites = []
    input_ids = [str(item.get("item_id") or "") for item in items]
    invite_durations = {str(item.get("item_id") or ""): item.get("invite_agreed_duration_hours") for item in items
                        if item.get("source") == "create_invite_drafts"}
    rewrite_ids: list[str] = []
    normalized: list[dict[str, Any]] = []
    for index, raw in enumerate(raw_rewrites, start=1):
        if not isinstance(raw, dict):
            errors.append(f"item_rewrites[{index}] must be object")
            continue
        item_id = str(raw.get("item_id") or "")
        final_text = str(raw.get("final_text") or "").strip()
        semantic_preserved = raw.get("semantic_preserved")
        rewrite_ids.append(item_id)
        if not item_id:
            errors.append(f"item_rewrites[{index}].item_id is required")
        if item_id not in input_ids:
            errors.append(f"item_rewrites[{index}].item_id must match an input item_id")
        if not final_text:
            errors.append(f"item_rewrites[{index}].final_text is required")
        if semantic_preserved is not True:
            errors.append(f"item_rewrites[{index}].semantic_preserved must be true")
        text_violations = customer_visible_text_contract_violations(final_text)
        if not invite_includes_agreed_duration(final_text, invite_durations.get(item_id)):
            text_violations.append(INVITE_AGREED_DURATION_REQUIRED)
        if text_violations:
            errors.append(f"item_rewrites[{index}].final_text violates customer-visible contract: {', '.join(text_violations)}")
        normalized.append(
            {
                "item_id": item_id,
                "final_text": final_text,
                "semantic_preserved": semantic_preserved is True,
                "used_facts": normalize_string_list(raw.get("used_facts")),
                "withheld_facts": normalize_string_list(raw.get("withheld_facts")),
                "style_checks": normalize_string_list(raw.get("style_checks")),
                "change_summary": str(raw.get("change_summary") or "").strip(),
            }
        )
    if len(raw_rewrites) != len(items):
        errors.append("item_rewrites must contain exactly one entry per input item")
    missing_ids = [item_id for item_id in input_ids if item_id not in rewrite_ids]
    if missing_ids:
        errors.append(f"item_rewrites missing item_id(s): {', '.join(missing_ids)}")
    return CustomerVisibleTextGeneration(str(payload.get("reasoning_summary") or ""), normalized), errors


def normalize_string_list(value: Any) -> list[str]:
    """规范化stringlist，消除等价输入之间的表示差异。"""
    if not isinstance(value, list):
        return []
    return [str(item) for item in value if str(item).strip()]


def action_with_customer_visible_rewrites(action: AgentAction, rewrites: dict[str, str]) -> AgentAction:
    if not rewrites:
        return action
    payload = action.to_dict()
    if "reply_to_user" in rewrites:
        payload["reply_to_user"] = rewrites["reply_to_user"]
    for call_index, call in enumerate(payload.get("tool_calls") or [], start=1):
        if not isinstance(call, dict):
            continue
        arguments = call.get("arguments")
        if not isinstance(arguments, dict):
            continue
        for item_index, invitation in enumerate(arguments.get("invitations") or [], start=1):
            if not isinstance(invitation, dict):
                continue
            item_id = f"tool_calls[{call_index}].arguments.invitations[{item_index}].message_text"
            if item_id in rewrites:
                invitation["message_text"] = rewrites[item_id]
        for item_index, draft in enumerate(arguments.get("drafts") or [], start=1):
            if not isinstance(draft, dict):
                continue
            item_id = f"tool_calls[{call_index}].arguments.drafts[{item_index}].message_text"
            if item_id in rewrites:
                draft["message_text"] = rewrites[item_id]
    return AgentAction.from_payload(payload)


def generation_feedback_tool_result(
    *,
    generation: CustomerVisibleTextGeneration,
    items: list[dict[str, Any]],
) -> ToolResult:
    return ToolResult(
        name="customer_visible_text_generation",
        called=True,
        allowed=True,
        result={
            "items": items,
            "reasoning_summary": generation.reasoning_summary,
            "item_rewrites": generation.item_rewrites,
        },
    )
