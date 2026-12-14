"""维护“模型工具名称 -> 合同 -> 具体处理函数”的动态注册表。"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any, Callable

from ...models import ToolCall, ToolResult
from ...stores import AgentStore
from .audit_tools import record_badcase, record_user_memory, update_context_checkpoint
from .draft_tools import create_invite_drafts, create_outbound_message_drafts
from .external_tools import lookup_local_weather, search_public_web
from .mutation_tools import (
    create_game,
    join_game,
    record_candidate_reply,
    record_registered_member_withdrawal,
    reserve_room,
    update_game_requirement,
    update_game_status,
)
from .schemas import (
    badcase_schema,
    checkpoint_schema,
    invitation_schema,
    known_player_schema,
    memory_schema,
    non_empty_string,
    outbound_message_draft_schema,
    query_requirement_schema,
    requesting_party_schema,
    requirement_schema,
    requirement_patch_schema,
    stake_range_schema,
)
from .search_tools import (
    ContactDirectoryLookup,
    canonical_search_current_games_arguments,
    canonical_search_customers_arguments,
    check_room_availability,
    search_current_games,
    search_customers,
)
from .shared import CANDIDATE_REPLY_STATUSES, GAME_STATUSES
from .waiting_tools import cancel_waiting_demand, register_waiting_demand
from .follow_up_tools import schedule_follow_up, cancel_follow_up, set_participation_deadline, clear_participation_deadline


ToolHandler = Callable[[ToolCall, str, str, str, str], ToolResult]
ToolArgumentsCanonicalizer = Callable[[dict[str, Any]], dict[str, Any]]


@dataclass(slots=True)
class ToolDefinition:
    """登记工具名称、风险等级、JSON 参数合同及受控执行器。"""

    name: str
    description: str
    risk_level: str
    execution_mode: str
    schema: dict[str, Any]
    handler: ToolHandler | None = None
    parallel_safe: bool = False
    arguments_canonicalizer: ToolArgumentsCanonicalizer | None = None
    retry_no_effect_failures: bool = False

    def canonical_arguments(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """生成规范的arguments表示，供比较和持久化使用。

"""

        if self.arguments_canonicalizer is None:
            return dict(arguments)
        return self.arguments_canonicalizer(dict(arguments))

    def to_prompt_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "risk_level": self.risk_level,
            "execution_mode": self.execution_mode,
            "parallel_safe": self.parallel_safe,
            "schema": self.schema,
        }


def default_tool_definitions(
    store: AgentStore,
    *,
    contact_directory_lookup: ContactDirectoryLookup | None = None,
) -> dict[str, ToolDefinition]:
    """构建默认工具表，并用 ``partial`` 将当前 Store 绑定到具体 handler。

    上游：``ToolGateway.__post_init__``。下游：``search_tools``、``mutation_tools``、
    ``draft_tools`` 等模块中的具体函数。运行时按工具名称字符串动态分发，所以阅读调用链
    时应从这里继续找对应 ``partial(...)``，而不是只依赖 IDE 的静态调用层级。
    """
    from ...group_chat.stake_confirmation import (
        record_board_candidate_decision,
        request_board_candidate_confirmation,
        request_board_stake_confirmation,
    )
    from ...group_chat.smoke_confirmation import record_table_smoke_answer, request_table_smoke_confirmation
    from ...late_arrival import (
        TABLE_ETA_REMINDER_CONDITIONS, record_late_arrival_decision, request_late_arrival, schedule_table_eta_reminder,
    )
    from ..table_condition_negotiation import (
        ANSWER_TABLE_CONDITION, CANCEL_TABLE_CONDITION, REQUEST_TABLE_CONDITION,
        cancel_table_condition_negotiation, record_table_condition_decision, request_table_condition_negotiation,
    )

    return {
        REQUEST_TABLE_CONDITION: ToolDefinition(
            REQUEST_TABLE_CONDITION,
            "本人明确想跟同一桌商量改变开场、玩法、档位、烟况或时长时登记提议。先按原条件查到唯一原桌。"
            "只传本人实际提议的变化。proposed_conditions.start_time 是须含日期和偏移的 ISO 开场时点，不能用到店估计代替。"
            "由后端逐位联系在席参与方，独立核验本人是代问还是明确按此条件参加。排队不等于已发，"
            "同意收齐前保留原桌，申请人已有明确参加授权时才可在最后一位同意后同时变更条件和确认一席。",
            "medium", "state_write",
            {"type": "object", "required": ["game_id", "proposed_conditions"], "additionalProperties": False,
             "properties": {"game_id": non_empty_string, "proposed_conditions": {
                 "type": "object", "minProperties": 1, "additionalProperties": False, "properties": {
                     "start_time": non_empty_string, "game_type": non_empty_string,
                     "stake": {"type": "number", "exclusiveMinimum": 0}, "stake_range": stake_range_schema,
                     "cap_score": {"type": "number", "exclusiveMinimum": 0},
                     "smoke_preference": {"type": "string", "enum": ["no_smoking", "smoking", "any"]},
                     "duration_hours": {"type": "number", "exclusiveMinimum": 0, "maximum": 24},
                 },
             }}},
            partial(request_table_condition_negotiation, store), retry_no_effect_failures=True,
        ),
        ANSWER_TABLE_CONDITION: ToolDefinition(
            ANSWER_TABLE_CONDITION,
            "记录本人对 pending_table_condition_questions 中已实际送达的这一版桌况提议的明确答复。"
            "将该条的 question_task_id 原样写入同名参数，evidence_message_id 是本轮本人消息的 ID，decision 只用 accepted 或 declined。"
            "先记录对这份提议的明确表态。明确拒绝后又发问或另提方案，仍登记拒绝。来话中还有独立问题或委托时，按各自证据和权限继续处理。"
            "仅追问、只补充仍待确认的条件，或还不清楚在答哪份提议时，保留待答；别替对方选择同意或拒绝。"
            "后端收齐适用的本人答复后核对原桌、授权和容量，才决定是否改条件和确认新席。",
            "medium", "state_write",
            {"type": "object", "required": ["question_task_id", "decision", "evidence_message_id"],
             "additionalProperties": False, "properties": {
                 "question_task_id": non_empty_string, "evidence_message_id": non_empty_string,
                 "decision": {"type": "string", "enum": ["accepted", "declined"]},
             }},
            partial(record_table_condition_decision, store),
        ),
        CANCEL_TABLE_CONDITION: ToolDefinition(
            CANCEL_TABLE_CONDITION,
            "当前申请人本人明确撤销或替换这次还在协商的提议时，停止原提议。"
            "只用 current_table_condition_requests 中本人的 proposal_id。只问进展、另查或闲聊不表示撤销。"
            "停止旧提议不会释放已经确认的原席，也不会给新桌报名。",
            "medium", "state_write",
            {"type": "object", "required": ["proposal_id"], "additionalProperties": False,
             "properties": {"proposal_id": non_empty_string}},
            partial(cancel_table_condition_negotiation, store),
        ),
        "schedule_table_eta_reminder": ToolDefinition(
            "schedule_table_eta_reminder",
            "仅当顾客本人明确请你在本人估计到店时，按条件私聊提醒同一原桌的桌况时使用。"
            "先按原桌条件实际查到唯一一桌，再填本人明确说的带时区 ISO 到店时间。"
            "condition=not_ready 表示人没凑齐，no_seat 表示届时不能确认还有可参加的位，"
            "not_ready_or_no_seat 表示顾客明确要求任一情形提醒。只安排一次，不占席、不要求同桌等候，"
            "不猜提醒条件或提前承诺实际发送。",
            "medium", "state_write",
            {"type": "object", "required": ["game_id", "arrival_at", "condition"], "additionalProperties": False,
             "properties": {"game_id": non_empty_string, "arrival_at": non_empty_string,
                            "condition": {"type": "string", "enum": list(TABLE_ETA_REMINDER_CONDITIONS)}}},
            partial(schedule_table_eta_reminder, store), retry_no_effect_failures=True,
        ),
        "request_late_arrival": ToolDefinition(
            "request_late_arrival",
            "顾客尚未在原桌占座、明确问能否按本人说明的到店时间搭一张仍在招募的现成桌时，登记向该桌相关报名联系人确认。"
            "该桌可以有固定开场，也可以是人齐开且开场未定；若有固定开场，本工具用于需要协调的晚到。"
            "只能使用本轮查到的原桌及本人实际提供的未来到店时间，arrival_at 必须是带时区的完整 ISO 时间。"
            "顾客只说稍晚一点时先问大概几点，不猜分钟。本人已给出具体估计时保留大概或左右的含义。"
            "后端按桌况选择收件人与通道。只登记核实和回告责任，排队不代表已送达或已占座，不会改整桌开场。",
            "medium", "state_write",
            {"type": "object", "required": ["game_id", "arrival_at"], "additionalProperties": False,
             "properties": {"game_id": non_empty_string, "arrival_at": non_empty_string}},
            partial(request_late_arrival, store), retry_no_effect_failures=True,
        ),
        "record_late_arrival_decision": ToolDefinition(
            "record_late_arrival_decision",
            "将本私聊收件人对一条已送达的晚到征询的明确答复记在原桌。"
            "只能使用 pending_late_arrival_decisions 中匹配的待答项和本人本轮作答的真实消息编号。"
            "同意本人能等与同意整桌改时间是不同事情；本工具只记录最初询问的到店条件，不改开场、不分配席位。",
            "medium", "state_write",
            {"type": "object", "required": ["decision_task_id", "decision", "evidence_message_id"],
             "additionalProperties": False, "properties": {
                 "decision_task_id": non_empty_string, "evidence_message_id": non_empty_string,
                 "decision": {"type": "string", "enum": ["accepted", "declined"]},
             }},
            partial(record_late_arrival_decision, store),
        ),
        "record_board_candidate_decision": ToolDefinition(
            "record_board_candidate_decision",
            "仅记录桌主本人私聊中对一个具体候选能否补位的明确答复。"
            "使用 pending_board_candidate_decisions 中的 decision_task_id，evidence_message_id 必须是本人实际作答的消息。"
            "同意会登记向原询局人的回告，待送达不等于已通知，更不等于对方确认或已占座。"
            "档位补充、候选人的个人情况提问或对其他话题的同意不能代替此答复。",
            "medium", "state_write",
            {"type": "object", "required": ["decision_task_id", "decision", "evidence_message_id"],
             "additionalProperties": False, "properties": {
                 "decision_task_id": non_empty_string, "evidence_message_id": non_empty_string,
                 "decision": {"type": "string", "enum": ["accepted", "declined"]},
             }},
            partial(record_board_candidate_decision, store),
        ),
        "request_board_stake_confirmation": ToolDefinition(
            "request_board_stake_confirmation",
            "只使用本人私聊本轮 search_current_games 成功返回的待核实档位备选，安排私下问桌主。"
            "新消息补充人数等条件时，合并原询局的有效条件后先重查，再传本轮返回的 game_id。"
            "只有历史结果或缺少本轮查询证据时，先查局。同一有效备选仍存在时可重试。"
            "档位、收件人、频道均不能由模型填写。"
            "每桌仅安排一次核实，并为本人登记档位确认后的私聊回告。"
            "立即回复本人当前已知情况；排队不代表已送达、得到答复、推荐成功或占座。",
            "medium", "state_write",
            {"type": "object", "required": ["game_id"], "additionalProperties": False,
             "properties": {"game_id": non_empty_string}},
            partial(request_board_stake_confirmation, store),
            retry_no_effect_failures=True,
        ),
        "request_table_smoke_confirmation": ToolDefinition(
            "request_table_smoke_confirmation",
            "本人私聊明确请店家向指定原桌代问烟况，且本轮按原条件查到唯一一张桌时调用。"
            "只问店家是否无烟或表达个人偏好时不调用。收件人和频道由后端按同桌与私聊权限确定。"
            "同桌同请求去重，排队不等于已送达或有答案，不更新桌况或占座。",
            "medium", "state_write",
            {"type": "object", "required": ["game_id"], "additionalProperties": False,
             "properties": {"game_id": non_empty_string}},
            partial(request_table_smoke_confirmation, store), retry_no_effect_failures=True,
        ),
        "record_table_smoke_answer": ToolDefinition(
            "record_table_smoke_answer",
            "登记本人对 pending_table_smoke_questions 中真实已收到的原桌问题给出的当前答复。"
            "必须引用本轮实际来话，区分无烟、有烟或未定。只更新这次征询，不修改局况、席位或参与者。"
            "收齐回告也要等真实交付。",
            "medium", "state_write",
            {"type": "object", "required": ["question_task_id", "answer", "evidence_message_id"],
             "additionalProperties": False, "properties": {
                 "question_task_id": non_empty_string, "evidence_message_id": non_empty_string,
                 "answer": {"type": "string", "enum": ["no_smoking", "smoking", "unknown"]},
             }},
            partial(record_table_smoke_answer, store),
        ),
        "request_board_candidate_confirmation": ToolDefinition(
            "request_board_candidate_confirmation",
            "在本人私聊明确请求协商性别软偏好时，安排问档位已知的自招局桌主能否补位。"
            "game_id 来自本轮 search_current_games 成功返回的待桌主确认备选。"
            "candidate_gender 仅用本人明确允许为本次问桌主转述的性别，不从画像推断或写入画像。"
            "没有本轮查询证据时先查局。任务状态只表示安排进度，不证明已送达、已同意或已占座。",
            "medium", "state_write",
            {"type": "object", "required": ["game_id", "candidate_gender"], "additionalProperties": False,
             "properties": {"game_id": non_empty_string,
                            "candidate_gender": {"type": "string", "enum": ["男", "女"]}}},
            partial(request_board_candidate_confirmation, store),
            retry_no_effect_failures=True,
        ),
        "set_participation_deadline": ToolDefinition(
            "set_participation_deadline", "本人明确要求到某时仍未成局就退出时，保存独立席位的持久条件责任。只影响本人，不取消整局，不代同行退出；多席未拆分先澄清。deadline_at为带时区ISO未来时间，不晚于本局expires_at；可超过24小时。重复消息幂等，改期原子撤销旧截止。",
            "medium", "state_write", {"type":"object", "required":["game_id","deadline_at"],
                "additionalProperties":False, "properties":{"game_id":non_empty_string,"deadline_at":non_empty_string}},
            partial(set_participation_deadline, store), retry_no_effect_failures=True),
        "clear_participation_deadline": ToolDefinition(
            "clear_participation_deadline", "本人明确撤销最晚等待条件时，只撤销该局本人截止，不改变参与状态；重复调用幂等。",
            "medium", "state_write", {"type":"object", "required":["game_id"],
                "additionalProperties":False, "properties":{"game_id":non_empty_string}},
            partial(clear_participation_deadline, store), retry_no_effect_failures=True),
        "schedule_follow_up": ToolDefinition(
            "schedule_follow_up", "保存当前目标的有限复查计划；due_at至少在当前60秒以后，due_at不晚于expires_at且expires_at在当前24小时内。到期重新判断，不保证执行个人退出；明确最晚等待退出用set_participation_deadline。客户自己会联系或无需再跟进时不调用。",
            "medium", "state_write", {"type": "object", "required": ["goal", "waiting_for", "due_at", "expires_at"], "additionalProperties": False,
            "properties": {"goal": non_empty_string, "waiting_for": {"type": "string", "enum": ["customer", "players", "commitment"], "description": "等待对象：稍后复查是否有合适现成局/牌友用 players；等当前顾客答复/补条件用 customer；等已约事项履约或出发确认用 commitment。"},
                           "due_at": {**non_empty_string, "description": "带时区 ISO 到期时刻；顾客指定相对时长（如五分钟后）时，严格按当前来话时刻 sent_at 精确加上对应分钟数，不要错加。"}, "expires_at": non_empty_string, "review_budget": {"type": "integer", "minimum": 1, "maximum": 3}}},
            partial(schedule_follow_up, store)),
        "cancel_follow_up": ToolDefinition(
            "cancel_follow_up", "客户回答、取消、改目标或无需再跟进时结束当前目标的复查。", "medium", "state_write",
            {"type": "object", "required": ["reason"], "additionalProperties": False, "properties": {"reason": non_empty_string}}, partial(cancel_follow_up, store)),
        "check_room_availability": ToolDefinition(
            "check_room_availability",
            "只读查询真实房间库存。明确起止传 start_at 和 end_at；问现在能否玩指定时长只传 duration_minutes，时长有指定起点则加 start_at。没有给时段或时长才传空对象，从后端当前时间起查四小时。查询不预约房间；未配置库存时不能声称有房。",
            "low",
            "read_only",
            {
                "type": "object",
                # 明确起止和相对时长互斥，防止同时收到相冲突的结束时间。
                "anyOf": [
                    {"maxProperties": 0},
                    {"required": ["start_at", "end_at"], "maxProperties": 2},
                    {"required": ["duration_minutes"], "maxProperties": 1},
                    {"required": ["start_at", "duration_minutes"], "maxProperties": 2},
                ],
                "additionalProperties": False,
                "properties": {
                    "start_at": non_empty_string,
                    "end_at": non_empty_string,
                    "duration_minutes": {"type": "integer", "minimum": 1},
                },
            },
            partial(check_room_availability, store),
            parallel_safe=True,
        ),
        "reserve_room": ToolDefinition(
            "reserve_room",
            "在已确认时间区间内原子占用一个可用房间。必须先查询库存；成功才表示已暂占，不能凭模型文字承诺。",
            "medium",
            "state_write",
            {
                "type": "object",
                "required": ["start_at", "end_at"],
                "additionalProperties": False,
                "properties": {
                    "game_id": {"type": "string"},
                    "room_id": {"type": "string"},
                    "start_at": non_empty_string,
                    "end_at": non_empty_string,
                },
            },
            partial(reserve_room, store),
        ),
        "search_current_games": ToolDefinition(
            "search_current_games",
            "只读按 requirement 查询；所选条件须写入参数。查询、画像复用和缺项策略以 planning_contract.game_query_strategy_contract 为准。玩法不限时省略 game_type 或传查询保留通配值 any，其余玩法标识按原值过滤。start_time_kind 是开场方式，不代表现在时段；现在不等于人齐开。固定时间若已确认日期/时区，requirement.start_time保留日内钟点且requirement.planned_start_at须实际提交同来源完整带时区ISO锚，不能只留模型已知事实；日期未知或时间不限不硬填。顾客本轮放宽或取消先前的时间、烟况或底注限制时，须移除对应旧过滤字段，不得沿用已放开的旧条件。个人匹配已知己方人数时必须写入 arguments.requirement.requesting_party.seat_count，排除容量不足；查询不能把 requesting_party 放在 arguments 顶层，create_game 才使用顶层 requesting_party。known_player_count/needed_seats/seat_format 仅为目标桌况，不能替代己方人数；未知不猜。",
            "low",
            "read_only",
            {"type": "object", "required": ["requirement"], "additionalProperties": False, "properties": {
                "requirement": query_requirement_schema, "limit": {"type": "integer", "minimum": 1, "maximum": 20},
                "include_nearby": {"type": "boolean", "description": "开局区间附带±30分钟临近选项，默认 true（直接省略即可）；顾客说具体钟点（如约6点半）查现成桌时须保持默认以查看临近可拼桌，仅在顾客明确给出最早到店硬下界或明确不看区间外时间时才传 false。"},
                "lookup_scope": {"type": "string", "enum": ["specific_table", "personal"],
                                 "description": "同轮既问原桌又要另找时，每次查局必填。specific_table 只定位原桌，personal 只按顾客条件另找。"},
            }},
            partial(search_current_games, store),
            parallel_safe=True,
            arguments_canonicalizer=canonical_search_current_games_arguments,
        ),
        "search_customers": ToolDefinition(
            "search_customers",
            "只读查询麻将馆牌友池候选人或按称呼在合理作用域内检索指定牌友。只要顾客点名找人、问人或替熟客代约，无论打牌条件是否说齐，都必须先调本工具传 name_query（有目标局或条件时同时传 game_id 或 requirement），由后端执行牌友池隔离、同桌/同群近期约牌作用域消歧、熟客代约关系核验、避嫌拦截与当次条件冲突预检，严禁泄露备注原文或试探老板私人好友。若是在 create_game 后继续找人，必须传该工具结果中的 game_id；没有关联局且非点名查人时才使用 requirement 做独立候选查询。",
            "low",
            "read_only",
            {
                "type": "object",
                "anyOf": [
                    {"required": ["game_id"]},
                    {"required": ["requirement"]},
                    {"required": ["name_query"]},
                ],
                "additionalProperties": False,
                "properties": {
                    "game_id": non_empty_string,
                    "name_query": non_empty_string,
                    "requirement": {**requirement_schema, "minProperties": 1},
                    "exclude_customer_ids": {"type": "array", "items": {"type": "string"}},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 20},
                },
            },
            partial(search_customers, store, contact_directory_lookup=contact_directory_lookup),
            parallel_safe=True,
            arguments_canonicalizer=canonical_search_customers_arguments,
        ),
        "register_waiting_demand": ToolDefinition(
            "register_waiting_demand",
            "客户明确请店家有合适的局就主动通知时登记候补。已有明确通知委托可直接登记，无需先证明全场没有合适桌。未表达烟况或精准时段可省略；只想找别桌时可排除本人已看到且明确拒绝的局。跨日候补须先确认开场范围。登记不代表已经通知或占席。",
            "medium",
            "state_write",
            {
                "type": "object",
                "anyOf": [{"required": ["stake"]}, {"required": ["stake_range"]}],
                "additionalProperties": False,
                "properties": {
                    "stake": non_empty_string,
                    "stake_range": requirement_schema["properties"]["stake_range"],
                    "cap_score": {"type": "number", "exclusiveMinimum": 0},
                    "game_type": non_empty_string,
                    "game_variant": non_empty_string,
                    "match_remaining_seats": {"type": "integer", "minimum": 1, "maximum": 3},
                    "smoke_preference": {
                        "type": "string",
                        "enum": ["烟", "无烟", "不限"],
                    },
                    "time_preference": {
                        "type": "string", "minLength": 1,
                        "description": "客户说的相对时段；未给具体范围时不猜钟点，使用当日有效期。",
                    },
                    "preferred_duration_hours": {
                        "type": "number", "exclusiveMinimum": 0, "maximum": 24,
                        "description": "期望收到通知的桌局时长。个人偏好只供候补匹配，不写进任何现有局。",
                    },
                    "excluded_game_id": {
                        "type": "string", "minLength": 1,
                        "description": "本人刚明确排除的已知牌局，只对本次候补查询生效。",
                    },
                    "start_time_range": query_requirement_schema["properties"]["start_time_range"],
                    "extra_constraints": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "expires_at": {"type": "string",
                                   "description": "带时区的候补失效时点。有 start_time_range 时默认取区间末端，可指定较早的通知截止。"},
                },
            },
            partial(register_waiting_demand, store),
        ),
        "cancel_waiting_demand": ToolDefinition(
            "cancel_waiting_demand",
            "客户明确撤销本人某项候补通知时，用该项 demand_id 取消；明确撤销本人的全部候补才可省略 ID。拒绝某一桌或说自己等一等，不撤销独立的匹配通知。后端按鉴权身份限制范围。",
            "medium",
            "state_write",
            {
                "type": "object",
                "required": ["reason"],
                "additionalProperties": False,
                "properties": {
                    "demand_id": {"type": "string"},
                    "reason": non_empty_string,
                },
            },
            partial(cancel_waiting_demand, store),
        ),
        "create_game": ToolDefinition(
            "create_game",
            "创建待组局记录（组织者始终为门店/老板，所有顾客均为参与者，禁止0人空桌）。只落库，不发消息、不确认房间。同一需求另建不同时间备选时，必须传alternative_to_game_id关联原局；普通重复建局仍拒绝。固定时间且距离开局超过招募提前量时，后端持久化定时任务。已知成员用真实customer_id，不以匿名同行代替。本人上桌时填本人真实customer_id，同行按顾客明确的人数占席，无需逐个查熟客关系；若当前发话人明确自己不上桌、纯替熟客代约，必须先调search_customers核验拿到trusted_proxy_booking_eligible=true后，将known_players填为被代约熟客本人（占1席，一缺三找人，不要填发话人且省略requesting_party），建局后再调create_invite_drafts向该熟客发确认消息。纯代约未经熟客核验禁止占座。",
            "medium",
            "state_write",
            {
                "type": "object",
                "required": ["requirement"],
                "additionalProperties": False,
                "description": "建局业务参数仅含下面声明的字段。调用理由放外层tool_calls[].reason；这里不接收reason、game_id或organizer_id，备选来源使用alternative_to_game_id。",
                "properties": {
                    "requirement": requirement_schema,
                    "known_players": {"type": "array", "items": known_player_schema},
                    "requesting_party": requesting_party_schema,
                    "alternative_to_game_id": {**non_empty_string, "description": "同一会话中待组根方案或已有备选game_id；不是新会话，也不能关联已成局。"},
                },
            },
            partial(create_game, store),
        ),
        "join_game": ToolDefinition(
            "join_game",
            "把当前已鉴权客户加入指定局。仅用于本人明确确认参加；后端原子校验容量、跨局冲突和状态机，并写入独立参与者表。",
            "medium",
            "state_write",
            {
                "type": "object",
                "required": ["game_id", "customer_id", "display_name"],
                "additionalProperties": False,
                "properties": {
                    "game_id": {**non_empty_string, "description": "逐字符复制客户所确认选项在真实查询回执中的完整牌局 ID。"},
                    "customer_id": non_empty_string,
                    "display_name": non_empty_string,
                    "seat_count": {"type": "integer", "minimum": 1, "maximum": 4},
                },
            },
            partial(join_game, store),
        ),
        "create_invite_drafts": ToolDefinition(
            "create_invite_drafts",
            "创建待审批邀约草稿。只生成草稿，不代表已发送。候选人文本仅写时间、玩法、档位、烟况等获准公共条件及参加征询。"
            "同桌已有约定时长时，私邀必须明确带上；个人时长偏好和系统预计散场不算。"
            "不写其他人身份、还邀请了谁或人数缺口。未来局在recruitment_opens_at之前拒绝；不要通过改话术绕过。",
            "medium",
            "draft_write",
            {
                "type": "object",
                "required": ["game_id", "invitations"],
                "additionalProperties": False,
                "properties": {
                    "game_id": non_empty_string,
                    "invitations": {"type": "array", "items": invitation_schema, "minItems": 1},
                },
            },
            partial(create_invite_drafts, store),
        ),
        "update_game_requirement": ToolDefinition(
            "update_game_requirement",
            "更新尚未成局的组局条件。仅用于客户明确补充或协商确认后的时间、时长、玩法、档位、烟况等条件；有权限且现有参与方已同意的变更须先落库再按新条件征询候补，不等待候补入局才补写，也不提前替候补占座。不能修改参与者、座位快照或生命周期计算字段。",
            "medium",
            "state_write",
            {
                "type": "object",
                "required": ["game_id", "requirement_patch", "reason"],
                "additionalProperties": False,
                "properties": {
                    "game_id": non_empty_string,
                    "requirement_patch": requirement_patch_schema,
                    "reason": non_empty_string,
                },
            },
            partial(update_game_requirement, store),
        ),
        "record_registered_member_withdrawal": ToolDefinition(
            "record_registered_member_withdrawal",
            "原报名联系人报告自己代登记的同行成员退出，保留原game_id重新补位。只允许本局组织者在建局会话管理registered_by_customer_id为本人的成员；成员独立答复接管后不可代改。不是替成员本人回复，不取消整局。",
            "medium", "state_write",
            {"type": "object", "required": ["game_id", "customer_id", "reason"], "additionalProperties": False,
             "properties": {"game_id": non_empty_string, "customer_id": non_empty_string, "reason": non_empty_string}},
            partial(record_registered_member_withdrawal, store),
        ),
        "create_outbound_message_drafts": ToolDefinition(
            "create_outbound_message_drafts",
            "创建通道无关的待审批外发消息草稿。只落库，不代表已发送，可用于当前用户回复、群消息或其他渠道输出。",
            "medium",
            "draft_write",
            {
                "type": "object",
                "required": ["drafts"],
                "additionalProperties": False,
                "properties": {
                    "drafts": {"type": "array", "items": outbound_message_draft_schema, "minItems": 1},
                },
            },
            partial(create_outbound_message_drafts, store),
        ),
        "record_candidate_reply": ToolDefinition(
            "record_candidate_reply",
            "记录本轮对已送达邀约的明确答复，或已有参与状态、代表座位数的变化。"
            "已核实本人明确拒绝已送达的同桌邀约时，先记录 declined 再回复，即使本人从未占席；若本人同时明确说明了客观打牌条件限制（如不打有烟的、只打5毛的），一并填入 declined_conditions，便于当天其他同条件组局直接转告、不重复打扰。"
            "拒邀只结清这份邀约。本人明确拒绝按原桌现行条件参加或明确退出时，才处理本人已有席位。"
            "只拒绝条件变更或另一桌时，保留原席位。以实际工具回执为准。"
            "不另找只停止为该人找另一桌，原桌其余顾客的招募委托仍有效。"
            "status 可表示 accepted/confirmed/arrived/declined/negotiating/no_reply。negotiating/no_reply 只用于尚未占座的候选人。"
            "已占座的人商量到店或开场时间时不改变参与状态。记忆写入不能代替本工具。"
            "已有状态和所代表席位均没变化时不重复记录。明确代表多人时用 seat_count 记录实际人数。",
            "medium",
            "state_write",
            {
                "type": "object",
                "required": ["game_id", "customer_id", "display_name", "status"],
                "additionalProperties": False,
                "properties": {
                    "game_id": non_empty_string,
                    "customer_id": non_empty_string,
                    "display_name": non_empty_string,
                    "status": {"type": "string", "enum": CANDIDATE_REPLY_STATUSES},
                    "seat_count": {"type": "integer", "minimum": 1, "maximum": 4},
                    "declined_conditions": {
                        "type": "object",
                        "additionalProperties": False,
                        "description": "候选人拒邀时明确说出的客观打牌条件限制（仅写烟况、底注等公开打牌条件，不写私人理由或原文）。",
                        "properties": {
                            "smoke_preference": {"type": "string", "enum": ["烟", "无烟", "不限"]},
                            "rejected_smoke": {"type": "string", "enum": ["烟", "无烟"]},
                            "preferred_stakes": {"type": "array", "items": non_empty_string},
                            "rejected_stakes": {"type": "array", "items": non_empty_string},
                            "public_condition_summary": non_empty_string,
                        },
                    },
                },
            },
            partial(record_candidate_reply, store),
        ),
        "update_game_status": ToolDefinition(
            "update_game_status",
            "只按状态机更新局的生命周期状态。非法状态迁移由后端拒绝；本工具不能修改时长、烟况、档位、时间或人数等 requirement，不能为了记录用户约束而调用。",
            "medium",
            "state_write",
            {
                "type": "object",
                "required": ["game_id", "status", "reason"],
                "additionalProperties": False,
                "properties": {
                    "game_id": non_empty_string,
                    "status": {"type": "string", "enum": GAME_STATUSES},
                    "reason": non_empty_string,
                },
            },
            partial(update_game_status, store),
        ),
        "record_badcase": ToolDefinition(
            "record_badcase",
            "记录 badcase/eval 候选样本，不改变业务状态。",
            "low",
            "audit_write",
            badcase_schema,
            partial(record_badcase, store),
        ),
        "record_user_memory": ToolDefinition(
            "record_user_memory",
            "记录用户表达的当前任务约束和待确认长期画像候选。新表达且会影响已授权撮合的任务约束，先记录再查局或找候选人；记录不产生下游授权。实际隔离以当前 task_context_id 为准，scope 标签不授权跨任务承诺，也不代表已实现对应日历到期。长期画像候选只进入待审核队列，不直接改客户画像，也不代替当前局状态写入。",
            "medium",
            "state_write",
            memory_schema,
            partial(record_user_memory, store),
        ),
        "update_context_checkpoint": ToolDefinition(
            "update_context_checkpoint",
            "更新当前会话的长期上下文 checkpoint。模型负责总结需要跨窗口保留的事实、待确认问题和当前任务状态；工具只校验并存储。",
            "medium",
            "state_write",
            checkpoint_schema,
            partial(update_context_checkpoint, store),
        ),
        "lookup_local_weather": ToolDefinition(
            "lookup_local_weather",
            "只读查询门店所在城市或顾客明确指定城市的实况与近几日天气。不传 city 时仅使用门店显式配置城市，不猜测服务器 IP；若返回 location_not_configured 则向顾客确认城市。",
            "low",
            "read_only",
            {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "city": non_empty_string,
                    "days": {"type": "integer", "minimum": 1, "maximum": 5},
                },
            },
            partial(lookup_local_weather, store),
            parallel_safe=True,
        ),
        "search_public_web": ToolDefinition(
            "search_public_web",
            "只读检索公开网络资料，仅用于本店术语库未收录的外地麻将玩法（topic=mahjong_gameplay）或顾客聊到的正经通用公开知识（topic=general_knowledge）。禁止把客户昵称、手机号、微信ID、内部局号、私域备注等放入 query；检索结果仅作外部参考，不可冒充本店房态、价格或本地规则。",
            "low",
            "read_only",
            {
                "type": "object",
                "additionalProperties": False,
                "required": ["query"],
                "properties": {
                    "query": non_empty_string,
                    "topic": {
                        "type": "string",
                        "enum": ["mahjong_gameplay", "general_knowledge"],
                    },
                    "limit": {"type": "integer", "minimum": 1, "maximum": 4},
                },
            },
            partial(search_public_web, store),
            parallel_safe=True,
        ),
    }
