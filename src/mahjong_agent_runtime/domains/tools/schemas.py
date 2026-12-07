"""声明工具参数的结构协议；类型校验不替模型选择客户玩法或查询范围。"""

from __future__ import annotations

stake_range_schema = {
    "type": "object",
    "required": ["min", "max"],
    "additionalProperties": False,
    "properties": {"min": {"type": "number", "exclusiveMinimum": 0}, "max": {"type": "number", "exclusiveMinimum": 0}},
    "description": "底注闭区间，0<min<=max；不表示封顶。",
}
requirement_schema = {
    "type": "object", "additionalProperties": True,
    "properties": {
        "game_type": {
            "type": "string",
            "description": "开放玩法标识。个人匹配传可靠默认；盘点按显式范围。",
        },
        "stake_range": stake_range_schema,
    },
}
# 更新只接受业务输入；人数和生命周期派生字段没有可写入口。
requirement_patch_schema = {
    "type": "object", "additionalProperties": False, "minProperties": 1,
    "description": "仅提交本次改变的业务条件。planned_end_at、人数、seat_format、参与者和生命周期由后端推导，不得提交。",
    "properties": {
        "game_type": {"type": "string", "minLength": 1},
        "game_variant": {"type": "string", "minLength": 1},
        "variant": {"type": "string", "minLength": 1},
        "stake": {"description": "固定底注，数字或数值字符串；与stake_range互斥。"},
        "base_stake": {"description": "固定底注的数值表示。"},
        "stake_range": stake_range_schema,
        "cap_score": {"description": "独立封顶，数字或数值字符串。"},
        "smoke_preference": {"type": "string", "minLength": 1},
        "preferred_gender": {"type": "string", "enum": ["男", "女"], "description": "组织者声明的同桌软偏好。"},
        "required_gender": {"type": "string", "enum": ["男", "女"], "description": "组织者明确声明的同桌硬限制。"},
        "start_time_kind": {"type": "string", "enum": ["scheduled", "asap_when_full"]},
        "start_time": {"type": "string", "minLength": 1},
        "planned_start_at": {"type": "string", "minLength": 1,
                             "description": "已确认的带时区ISO开场时间；结束时间自动由时长计算。"},
        "start_at": {"type": "string", "minLength": 1},
        "duration_hours": {"type": "number", "minimum": 0.1},
        "max_duration_hours": {
            "type": "number",
            "minimum": 0.1,
            "description": "顾客明确声明的本桌最长可打小时数上限，必须写进此结构化字段而不要放进 extra_constraints。",
        },
        "min_duration_hours": {
            "type": "number",
            "minimum": 0.1,
            "description": "顾客明确声明的最短时长小时数。",
        },
        "duration_kind": {"type": "string", "minLength": 1},
        "time_preference": {"type": "string"},
        "extra_constraints": {
            "type": "array",
            "items": {"type": "string"},
            "description": "仅放无法用结构化字段表达的补充说明；固定时长或时长上限须写入 duration_hours/max_duration_hours。",
        },
        "user_visible_summary": {"type": "string"},
        "stake_label": {"type": "string"},
    },
}
non_empty_string = {"type": "string", "minLength": 1}
known_player_schema = {
    "type": "object",
    "required": ["customer_id", "display_name"],
    "additionalProperties": True,
    "properties": {
        "customer_id": non_empty_string,
        "display_name": non_empty_string,
        "status": {"type": "string", "enum": ["joined", "confirmed"]},
        "source": {"type": "string"},
        "seat_count": {"type": "integer", "minimum": 1, "maximum": 4},
        "known_member_ids": {"type": "array", "items": {"type": "string"}},
        "anonymous_seat_count": {"type": "integer", "minimum": 0, "maximum": 4},
    },
}
requesting_party_schema = {
    "type": "object",
    "required": ["contact_id", "contact_name", "seat_count"],
    "additionalProperties": True,
    "properties": {
        "contact_id": non_empty_string,
        "contact_name": non_empty_string,
        "seat_count": {"type": "integer", "minimum": 1, "maximum": 4},
        "known_member_ids": {"type": "array", "items": {"type": "string"}},
        "anonymous_seat_count": {"type": "integer", "minimum": 0, "maximum": 4},
        "source": {"type": "string"},
    },
}
# 查询仅表达容量约束，不要求取得建局所需的联系人资料；字段层级仍必须明确，
# 避免模型提供的人数被查询处理器静默忽略。未知人数可以省略，不能由桌况猜测。
query_requirement_schema = {
    **requirement_schema,
    "description": "本次检索实际采用的条件；已知且仍适用的条件须逐项写入参数，只写在目标或 known_facts 中不构成过滤。未知条件可省略，盘点不自动补个人条件。",
    "properties": {
        **requirement_schema["properties"],
        "stake": {
            "description": "固定底注，传数字或数值字符串；明确固定值使用 stake，不改写为上下界相同的 stake_range。个人查现成桌若顾客未改档位且存在可靠唯一常打底注（如 0.5）或区间，须实际写入 stake 或 stake_range，省略不会自动套用画像。",
        },
        # 显式声明检索已支持的 canonical 字段，避免模型只能在附加字段中猜参数。
        # 不收紧既有规范化器接受的标量/多值形式，也不把排序条件宣传为硬过滤。
        "smoke_preference": {
            "description": "烟况适配条件，首选 no_smoking（无烟）、smoking（有烟）、any（明确不限）；也保留既有烟况表达及多值。已知无烟或有烟须实际传入，省略不会自动应用画像；冲突桌只能按真实画像支持作为待确认备选，不能当严格匹配。",
        },
        "cap_score": {
            "description": "独立封顶，传数字或数值字符串；与 stake 或 stake_range 分开。已知封顶冲突会排除，目标封顶未知不能当作已证实相符；不把封顶数字当底注区间上界。",
        },
        "duration_kind": {
            "description": "时长类别，如 fixed 或 overnight，也保留既有多值表达；现有检索以此排序，不保证排除不同类别或验证精确小时数。未知或不限不补值。",
        },
        "duration_hours": {
            "type": "number", "minimum": 0.1,
            "description": "本次明确要求的精确小时数。与已知开场日期或区间写入同一次 requirement，纠正开场查询时保留时长。已知不同的局排除，未确认时长只作为待核实选项。与系统生命周期默认时长分开。",
        },
        "max_duration_hours": {
            "type": "number", "minimum": 0.1,
            "description": "客户明确的最多可打小时数，含边界的硬上限；已知超过上限的局排除，时长未知不能当符合。仅有时长类别或派生结束时间不等于已约定小时数。",
        },
        "must_end_by": {
            **non_empty_string,
            "description": "仅用于个人查现成局时已核实的硬离店时点，使用带时区 ISO 时间。逐桌根据自身开场与约定时长核对，时长或开场未知只待核实。柔性希望、盘点、点名查原桌及建局不填写。",
        },
        "start_time_kind": {
            "type": "string",
            "description": "可选开场方式。个人查现成桌带具体钟点或时间段时应使用 start_time_range 并省略此键，不要因为说了单个钟点就填 scheduled；仅明确要求人齐开且无时段时填 asap_when_full，或已有固定开场授权且未用 start_time_range 时填 scheduled。",
        },
        "start_time_range": {
            "type": "object", "required": ["start_at", "end_at"], "additionalProperties": False,
            "description": "个人查现成桌的首选开场时间字段，使用两个带时区的 ISO 日期时间闭区间；即使顾客只说单个钟点（如明天下午两点），也优先传 start_at 与 end_at 相同的 start_time_range 并省略 planned_start_at、start_time、start_time_kind。不能与 planned_start_at 同时提交；未定开局的局不能当作区间内确定匹配。",
            "properties": {"start_at": non_empty_string, "end_at": non_empty_string},
        },
        "start_time": {
            "type": "string", "minLength": 1,
            "description": "日内钟点 HH:MM，不能从消息时间或宽时段起点编造。已使用 start_time_range 查现成桌时省略此键；仅在不用 start_time_range 且已有完整日期/时区时才与 planned_start_at 一同提交。",
        },
        "planned_start_at": {
            "type": "string", "minLength": 1,
            "description": "仅在已有固定开场授权且未使用 start_time_range 时提交的带时区ISO日期时间；普通个人查现成桌（含单个钟点）优先改用 start_time_range 并省略本字段。日期未知不猜，盘点或时间不限可省略。",
        },
        "requesting_party": {
            "type": "object",
            "additionalProperties": False,
            "properties": dict(requesting_party_schema["properties"]),
            "description": "个人查现成桌时，只要本轮或同任务前文已明确己方人数（如一人=1、272=2、三缺一=3），必须写入 requirement.requesting_party.seat_count 以校验容量，不得省略；未知才省略，不是目标桌已有人数。",
        },
    },
}
invitation_schema = {
    "type": "object",
    "required": ["customer_id", "display_name", "message_text"],
    "additionalProperties": True,
    "properties": {
        "customer_id": non_empty_string,
        "display_name": non_empty_string,
        "message_text": non_empty_string,
        "metadata": {"type": "object", "additionalProperties": True},
    },
}
outbound_message_draft_schema = {
    "type": "object",
    "required": ["recipient_id", "recipient_name", "channel", "message_text", "purpose"],
    "additionalProperties": False,
    "properties": {
        "recipient_id": non_empty_string,
        "recipient_name": non_empty_string,
        "channel": non_empty_string,
        "message_text": non_empty_string,
        "purpose": non_empty_string,
        "metadata": {"type": "object", "additionalProperties": True},
    },
}
checkpoint_schema = {
    "type": "object",
    "required": ["summary"],
    "additionalProperties": False,
    "properties": {
        "summary": non_empty_string,
        "facts": {"type": "object", "additionalProperties": True},
        "open_questions": {"type": "array", "items": non_empty_string},
    },
}
badcase_schema = {
    "type": "object",
    "required": ["reason", "input", "actual", "expected"],
    "additionalProperties": True,
    "properties": {
        "reason": non_empty_string,
        "input": {"type": "object", "additionalProperties": True},
        "actual": {"type": "object", "additionalProperties": True},
        "expected": {"type": "object", "additionalProperties": True},
        "tags": {"type": "array", "items": non_empty_string},
        "metadata": {"type": "object", "additionalProperties": True},
    },
}
memory_item_schema = {
    "type": "object",
    "required": ["customer_id", "memory_type", "field", "value", "evidence", "confidence"],
    "additionalProperties": True,
    "properties": {
        "customer_id": non_empty_string,
        "memory_type": non_empty_string,
        "field": {
            **non_empty_string,
            "description": (
                "稳定的结构化字段名。时长上限使用 max_duration_hours，明确约定时长使用 duration_hours；"
                "避免同一语义在不同轮次使用不同字段名。"
            ),
        },
        "value": {},
        "target_customer_id": {"type": "string"},
        "target_customer_name": {"type": "string"},
        "operation": {"type": "string"},
        "evidence": non_empty_string,
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "risk_level": {"type": "string", "enum": ["low", "medium", "high"]},
        "scope": {"type": "string", "enum": ["current_task", "session", "today", "long_term"]},
        "metadata": {"type": "object", "additionalProperties": True},
    },
}
memory_schema = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "task_memories": {"type": "array", "items": memory_item_schema},
        "pending_long_term_memories": {"type": "array", "items": {
            **memory_item_schema,
            "properties": {**memory_item_schema["properties"],
                "evidence": {**non_empty_string, "description": "从这位顾客实际发来的原话连续逐字复制，不能转述、拼接或引用其他人。"},
                "evidence_message_id": {**non_empty_string,
                    "description": "本轮本人原话可省；引用本任务内较早的本人原话时，填写真实来源消息 ID。"},
            },
        }},
    },
}
