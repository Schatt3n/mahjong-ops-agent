# Mahjong Ops Agent

简体中文 · [English](README.en.md)

![棋牌室自动运营助手：消息接待、查局撮合、到期跟进](docs/mahjong-ops-hero.svg)

面向麻将馆、棋牌室等本地生活私域运营场景的目标驱动 Agent。

主 Agent 围绕“帮助客户找到合适的局”规划下一步，按需查询房态和现有局、登记组局需求、推荐候选人、生成邀约并跟进反馈。Runtime 负责工具校验、权限、状态机、持久化、内容审查和审计。

消息通道按可插拔方式设计，便于快速适配和替换接入方式。平台协议由适配器处理，接入后复用 Runtime 的业务逻辑。Web 控制台可独立使用，个人微信已有 WeChaty 和 `agent-wechat` 两种桥接实现。

> 当前为本地优先的单店试运行版本。

[快速启动](#快速启动) · [消息通道](#消息通道) · [当前能力边界](#当前能力边界) · [测试与评测](#测试与评测)

产品演进方向见 [个人 Agent 协商日常活动：产品构想](docs/personal_agent_product_vision.md)，从麻将组局切入，让个人助理与商家 Agent 按用户意愿和授权协商活动。

## 动态演示

### 1. 七步组局全闭环（真实模型沙盒回放）
展示真实 `AgentRuntime` + DeepSeek 模型在 1–18 号包间规则下的完整闭环：私聊发起 → 好友池筛选邀约 → 跨私聊协商 → 大群 `371` 看板 → 末席引用认领 → 满员拉 4 人桌群锁房 → 散场自动释房并沉淀画像。

![七步组局全闭环演示](docs/assets/mahjong-ops-demo.gif)

> 2× 超清可暂停视频：[docs/assets/mahjong-ops-demo.mp4](docs/assets/mahjong-ops-demo.mp4)

### 2. 50 人 AI 动态仿真与 Token 消耗实测
基于真实 50 人跨两日 A2A 仿真归档（`2,060` 次模拟顾客决策含 `916` 次沉默、`1.74 亿` Token、输入占 `95.5%`、店长执行与复核占 `85.4%`），以及程序 26 项全绿但独立裁判以 `0.42%` Token 抓出语义翻车的真实记录。

![50人AI动态仿真与Token消耗演示](docs/assets/mahjong-sim-tokens-demo.gif)

> 2× 超清可暂停视频：[docs/assets/mahjong-sim-tokens-demo.mp4](docs/assets/mahjong-sim-tokens-demo.mp4)

### 3. 麻将馆 AI 老板全景产品蓝图（已实现 + 规划）
区分当前已落地的私域组局闭环与规划中的扩展能力：打通门店预订与智能门禁/电控系统、朋友圈空桌种草、群聊红包抽奖促活、小红书/抖音同城引流以及远期 Personal Agent A2A。

![麻将馆AI老板全景产品蓝图](docs/assets/mahjong-product-vision-demo.gif)

> 2× 超清可暂停视频：[docs/assets/mahjong-product-vision-demo.mp4](docs/assets/mahjong-product-vision-demo.mp4)

## 为什么做这个项目

线下棋牌室的组局运营高度依赖老板经验，但真实对话往往不完整、不规范并且持续变化：

- 客户可能说“今晚 0.5 有人吗”“371”“人齐开”，而不是填写固定表单。
- 多条碎片消息之间会穿插闲聊、引用回复、改时间、改烟况和临时取消。
- 老客户的玩法、档位、烟况、常来时段和同桌关系会影响匹配结果。
- 查询、邀约、确认和取消可能同时发生，人数不能重复计算，消息不能串会话。
- 对外回复要像老板说话，同时不能泄露模型、工具、审批、内部备注和其他客户隐私。

因此，本项目没有把业务做成一组不断增长的 `if-else`，而是采用“模型负责理解和规划，后端负责可信执行”的架构。

## 当前能力

### 业务能力

- 识别找局、组局、补充条件、确认、拒绝、协商、取消和闲聊等消息。
- 支持玩法、固定底注/可接受底注区间/独立封顶、时间、人齐开、时长、烟况、人数结构和多座位需求。
- 查询当前局和房间库存，匹配现有局或创建新局。
- 根据画像、近期邀约、疲劳度和客户关系推荐候选人。
- 生成待审批邀约，记录候选人反馈并更新局内人数和状态。
- 当前没有合适局时可登记客户等待需求；后续出现匹配局或空位时主动回到原会话询问，客户确认后才入局。
- 未来预约立即入局列表；固定时间局仅在开局前 2 小时进入主动私聊招募窗口。
- 支持局的开始/结束时间、超时取消、房间释放、失败归档和状态回溯。

工具中的固定底注用 `stake`，可接受闭区间用 `stake_range={"min":1,"max":3}`，封顶独立用 `cap_score`。后端校验数值并按区间交集匹配，查询、待组局、候补、看板和 SQLite 都保留范围，不能自行选下界；最终具体底注仍需参与者确认。无法按既有数值协议读取的画像原文会以 `stake_preference_requires_model_interpretation` 提醒主模型判断，不计为已验证的档位匹配。回归见 `tests/test_stake_ranges.py` 和下方区间专项验证记录。

### Agent 能力

- 目标驱动主循环：模型动态决定工具、顺序和下一步动作。
- 档位含义由模型结合完整原话、单位、门店约定、历史和画像推理，不按玩法名、连接符或数字大小机械分类。本次明确条件优先；可靠画像中的区间和多选不因缺少唯一数值而反复追问。
- 多轮上下文：包含最近对话、checkpoint、用户画像、关系、任务记忆、局况和工具结果。
- 任务上下文隔离：稳定的 `conversation_id` 只负责通道路由，每次独立组局使用新的 `task_context_id`，不会把上午已结束的局混入下午新任务。
- 碎片输入聚合：在信息尚未形成完整意图时短暂等待，静默超时后重新触发判断。
- 上下文治理：预算预检、当前 loop 去重、决策投影和长对话摘要。
- 双层进展保护：私聊主循环第二步起向模型注入三行内执行摘要，允许模型自报停滞并提前求助；后端继续检测重复观察、短周期循环和连续无进展作为兜底。
- 主 Agent 结合已有上下文直接生成最终短回复；独立内容审查和确定性过滤守住事实与隐私边界。

### 工程能力

- 同一会话串行、消息幂等、工具幂等、可恢复 lease 和会话版本控制。
- SQLite 原子事务；可选 Redis 分布式协调锁。
- 持久化定时任务、原子 lease、失败重试和重启恢复；到期事件重新进入同一个主 Agent 规划。
- 等待需求使用 SQLite 条件更新原子 claim，支持跨会话反向触发、通知幂等和 60 秒过期清理。
- HTTP 鉴权、请求体限制、并发限制和频率限制。
- 消息桥接提供分通道路由、受控外发和投递去重。`agent-wechat` 支持持久化入站和跨会话并行，适配器在收到持久接收确认后推进游标。
- 全链路记录 trace、上下文、模型输出、工具调用、状态迁移和最终结果。
- 持续沉淀 badcase、golden dataset、few-shot examples 和回归评测。

## 架构

```mermaid
flowchart LR
  subgraph Channels["消息通道"]
    Web["Web 控制台 / HTTP API"]
    WeChat["个人微信私聊与群聊"]
    Bridge["通道适配器<br/>WeChaty / agent-wechat"]
  end

  subgraph Boundary["输入边界"]
    Ingress["通道入站<br/>鉴权、原始记录、路由"]
    Buffer["碎片消息持久化聚合"]
    Gate["业务 / 闲聊 / 等待 / 忽略"]
  end

  subgraph GroupDomain["托管群聊域"]
    GroupHandler["Group Message Handler"]
    L1["L1 过滤自身回声<br/>编号认领"]
    L2["L2 路由<br/>忽略 / 群内短答 / 切私聊"]
    Board["Board Engine<br/>实时投影与不可变快照"]
    Claim["Claim Handler<br/>原子占位"]
  end

  subgraph Agent["目标驱动主 Agent"]
    Runtime["AgentRuntime<br/>锁、幂等、会话版本"]
    TaskContext["Task Context Manager<br/>任务分段与临时记忆归档"]
    Context["Context Builder<br/>检索、投影、预算、摘要"]
    Loop["Agent Loop<br/>规划 -> 工具 -> 观察 -> 重规划"]
    Progress["Progress Monitor<br/>循环与无进展检测"]
    Scheduler["Durable Scheduler<br/>T-2h 唤醒、lease、重试"]
    Match["Match Trigger<br/>等待需求反向匹配"]
  end

  subgraph Execution["可信执行"]
    Contract["输出合同校验"]
    Gateway["Tool Gateway<br/>schema、权限、幂等"]
    Visible["主回复内容审查 / 邀约草稿润色与审查"]
  end

  subgraph State["状态与质量资产"]
    SQLite["SQLite<br/>局、房间、画像、记忆、草稿、定时任务"]
    Trace["Trace / Audit"]
    Eval["Badcase / Golden / Eval"]
  end

  Web --> Buffer
  WeChat <--> Bridge
  Bridge --> Ingress
  Ingress --> Buffer
  Ingress --> GroupHandler
  Buffer --> Gate
  Gate --> Runtime
  GroupHandler --> L1
  L1 --> L2
  L1 --> Claim
  L2 --> Runtime
  Claim --> SQLite
  Claim --> Board
  Runtime --> TaskContext
  TaskContext --> Context
  Context --> Loop
  Loop --> Contract
  Contract --> Gateway
  Gateway --> SQLite
  Gateway --> Loop
  Gateway --> Match
  Gateway --> Board
  Match --> Runtime
  Loop --> Progress
  Loop --> Visible
  SQLite --> Scheduler
  Scheduler --> Runtime
  Visible --> Web
  Visible --> Bridge
  Board --> Bridge
  Runtime --> Trace
  Gateway --> Trace
  Trace --> Eval
```

这不是多 Agent 系统。系统只有一个负责完成业务目标的主 Agent；输入分流、摘要、话术生成和内容审查是边界清晰的一次性模型任务，不拥有独立业务目标和状态。

最终 `reply_to_user` 在主 Agent 的决策调用中一次生成，同时确定告知、询问或邀约意图及终态；不再经过独立润色调用。已明确且未变化的条件默认省略，只保留新信息、真实差异和识别选项所需的锚点。独立审查失败时，反馈回同一主 Agent 修正，审查建议不自动替换回复。现有可选话术生成配置仅用于工具中的邀约或外发草稿；其收件人范围和独立审查保持原边界。

房态查询未传起止时间时，由后端取一次可信当前时间，查询随后四小时，并回传实际区间和默认来源。完整显式区间优先；只给一边或无效时间仍拒绝，模型不得猜18点等起点。这个查询默认不代表客户预约，也不扩大为全天或所有未来时段可用。

详细代码链路见 [Agent Runtime 架构解析](docs/runtime_loop_design.md)；包含 40 个真实业务场景、上下文/记忆、工具、状态机、并发、微信通道和评测设计的完整说明见 [系统讲解与场景实现文档](docs/system_explanation.html)。

## 主 Agent Loop

主循环采用固定的机制内核，业务能力通过边界模块扩展：

```text
handle user message
  -> acquire conversation lock
  -> check message idempotency
  -> resolve current task context
  -> build context
  -> call LLM
  -> validate AgentAction contract
  -> inspect optional model self-assessment
  -> if tool calls:
       execute through ToolGateway
       append real tool results
       check progress
       continue loop
  -> else:
       generate and review customer-visible reply
       persist result
       stop
```

这里的约束不是追求代码行数少，而是要求机制与策略分离：主循环只承担上下文装配、模型调用、工具结果回灌、进展检测和终止控制；业务语义、通道策略、状态变更和外发安全分别由领域服务、入口路由、`ToolGateway` 与客户可见内容链路负责。新增业务场景不得通过向主循环堆叠条件分支实现。完整约束见 [系统架构](docs/project_architecture_full.md) 和 [仓库开发规则](AGENTS.md)。

模型每一轮必须返回结构化 `AgentAction`，声明：

- 当前目标和目标状态。
- 简短的决策依据。
- 是否需要调用工具，以及工具参数和调用原因。
- 是否可以停止、还剩哪些工作、是否依赖工具结果。
- 可选的执行进展自评，以及是否因确认停滞而请求提前求助。
- 面向客户的最终回复，或者明确等待用户/转人工。

后端不会执行合同不合法的工具调用，也不会接受模型直接修改数据库。

### Agent 执行状态、checkpoint 与崩溃恢复

对话摘要 checkpoint 解决“模型下一轮应该记住什么”，`AgentRunState` 解决“进程中断后应该从哪一步继续”，两者不能混用。每条进入主 Agent 的消息都会创建独立 `run_id`，并在 SQLite `runtime_agent_runs` 中持久化执行快照：

- 原始输入标识、`conversation_id`、`run_version` 和 traceId。
- 是否已完成本轮准备，以及下一步 `step_index`。
- 已提出的 `AgentAction`、已完成工具结果、下一轮待回喂结果和完整工具证据。
- 状态迁移、三类模型调用预算计数、死循环/无进展检测状态。
- 已生成的终态回复、运行状态、重试次数和 lease。

快照不保存渲染后的完整 prompt、模型凭证或 API Key；写入前还会递归脱敏 credential-shaped 字段。主循环在准备完成后以及每个完整 Agent step 后写一次 checkpoint。节点异常时把 run 标记为 `recoverable`；后台恢复器通过 lease 原子领取，重建有限上下文，并从 `next_step_index` 继续：

```text
消息进入
  -> 短接收锁：原文与输入版本幂等落库
  -> 获取会话执行权，过期轮次让步
  -> 创建 run + 获取 lease
  -> prepare turn -> checkpoint
  -> LLM / Tool step -> checkpoint
  -> ...
  -> 持久化 message result
  -> 标记 run completed

节点中断
  -> lease 过期或 run=recoverable
  -> 恢复节点原子 claim
  -> 比较 conversation_version
       新消息已到达 -> superseded，不发送旧回复
       版本仍一致   -> 恢复预算、进展状态和工具证据，继续下一步
```

如果工具副作用已经完成、但进程在 checkpoint 前中断，恢复后可能再次提出同一个工具调用；权威幂等键仍由后端根据消息和规范化参数生成，Tool Gateway 返回首次执行结果而不会重复建局或重复占座。如果最终回复已经持久化、但通道交付失败，恢复器复用缓存结果，不再调用模型；WeChat 私聊使用稳定的 `run_id` 派生发送幂等键进行有限重试。

当前自动恢复仅覆盖主 Agent 私聊结果和内部系统任务。群聊主链路采用独立的单次分流/看板机制，恢复时不会猜测群聊收件人；恢复后的群消息自动重发仍是明确边界。默认参数：

```bash
MAHJONG_AGENT_RUN_LEASE_SECONDS=120
MAHJONG_AGENT_RUN_MAX_ATTEMPTS=3
MAHJONG_AGENT_RUN_RECOVERY_POLL_SECONDS=1
MAHJONG_AGENT_RUN_RECOVERY_BATCH_LIMIT=20
```

实际 lease 不会短于 `2 * LLM timeout + 30s`，避免一次合法的慢模型请求被另一个 worker 提前接管。专项测试覆盖 SQLite 重启续跑、完整工具证据恢复、副作用后/checkpoint 前崩溃、工具幂等重放、新消息淘汰旧 run、通道失败重试和旧 worker 的 CAS 拒绝。

输入聚合负责合并碎片；运行中改向则在目标已经清晰后也接收补充。新原话和版本会在长执行锁外先提交，旧轮在模型、工具、生成、审查及摘要的安全边界让步，最新轮次结合全部输入和已提交事实重新判断目标。已经提交的业务动作保留，不会靠删状态假装没有执行。在途网络请求会自然返回，最新规划在当前调用返回安全边界后继续。

同一次运行的后续模型调用还会收到 `previous_decision`：上一条通过动作合同的目标、结构化判断、计划和修订理由。它明确标记为模型提案，只辅助保持或纠正理解，不能替代用户授权、工具执行证据或数据库事实。摘要重建和运行恢复保留这份参考，新输入启动的运行不借用旧轮提案；被合同拒绝的动作原文及错误仍保存在 trace 和纠错反馈中，不放进合法计划历史。

`executed_requirement_contract` 另行列出本轮真实成功查局中、后续建局应保留的参数和值，并标明来源。投影与后端一致性守卫共用参考选择和保护字段，避免模型从查局转入建局时重新解释同一句话而漂移时间、档位或烟况。它不认定先前理解必然正确，也不赋予建局权限；有依据的条件修订须先重新成功查询，新输入启动的运行不继承旧轮参考。查询目标桌况、参与者和己方容量不会因此被机械复制为新局人数；该机制不实现到店估时、等待协商或临时招募。

本地 API 和手动面板用 `claim -> dispatching -> delivered` 声明交付：未开始交付的旧回复可失效，已开始交付及已展示历史保留。手动面板处理中可继续发送，乱序完成不会覆盖新草稿或其他客户的记录；这次交付保证未扩展到真实微信桥接外发。

## 上下文与记忆

`conversation_id` 和 `task_context_id` 解决两个不同问题：

- `conversation_id` 是微信好友、群聊或 Web 会话的稳定路由键，可以长期不变，也用于保证同一会话消息串行。
- `task_context_id` 是一次有边界的业务任务，例如“上午十点这一局”和“下午六点再组一局”使用两个不同 ID。

当与当前客户相关的局已完成/取消，且没有其他活跃局时，下一条消息会开启新任务。没有活跃局的会话空闲超过 4 小时也会开启新任务；如果局仍在进行，即使长时间没有新消息也不会误切换。切换后：

- 旧原始对话、checkpoint、任务记忆和草稿仍保留供审计回放，但不再进入新任务的模型上下文。
- “这一局不和 C 打”等临时约束会归档，不再影响新任务的局和候选人搜索。
- 客户画像和经审核的长期关系约束仍然保留，例如常打 0.5、长期无烟偏好。

四小时只负责轮换普通的空闲任务，不会删除历史，也不会让未来预约失忆。未来局创建时，持久化调度任务会同时保存来源 `task_context_id`；调度器到期唤醒后，ContextBuilder 优先恢复该任务的 checkpoint，没有 checkpoint 才加载受 4000-token 预算限制的任务原文。用户明确引用同一会话中的旧消息时也走同一恢复机制。跨私聊/群聊的引用不会导入原始对话或摘要，防止上下文越权。

每次调用主模型时，`AgentContextBuilder` 根据当前目标组装有限上下文：

| 上下文 | 作用 |
| --- | --- |
| 当前消息与输入窗口 | 保留本轮原始片段、引用消息、静默超时和批次版本 |
| 当前任务窗口 | 限定本次组局的开始时间和 `task_context_id`，屏蔽历史已结束任务 |
| 最近对话 | 提供短期语言上下文，保持业务与闲聊可穿插 |
| 会话 checkpoint | 保存长对话压缩后的目标、事实、待办和待确认问题 |
| 显式恢复的历史任务 | 仅对同会话引用或可信定时任务加载旧任务 checkpoint/受限原文 |
| 用户画像与客户关系 | 提供稳定偏好、历史同桌关系和明确冲突 |
| 当前任务记忆 | 保存“这一次不和 C 打”等尚未写入长期画像的约束 |
| 当前局与房态 | 只加载与当前会话或用户相关的有界决策投影 |
| 可用工具 | 由后端按当前权限动态提供工具 schema |
| 上轮工具结果 | 让模型基于真实查询和状态变化继续规划 |

当前任务记忆的实际隔离依据是后端绑定的 `task_context_id`，新目标不会继承旧目标记忆。现有 `scope` 枚举只作为允许保存的标签，不能据此承诺跨任务有效、自动到当天午夜过期或已经更新长期画像；长期画像候选仍须单独进入待审核队列。

摘要默认在以下情况下触发：

- 最近对话达到 12 轮，且距离上次摘要至少 6 轮，并且粗估超过 3000 tokens。
- 调用主模型前，上下文粗估超过单次预算的 85%。

摘要阈值和摘要输入都按 `task_context_id` 计算，而不是按整个 `conversation_id` 混合统计。普通消息使用本轮已解析的当前任务；未来预约的可信定时事件显式使用任务 payload 中的来源任务 ID。SQLite 同时保留会话级最新投影和任务级历史归档；开发期只接受当前 schema，旧库不会自动迁移或回填，应在独立保存证据后重建可再生运行库。

摘要不会替代业务状态。局、人数、房间和邀约仍以数据库为准；checkpoint 只帮助模型恢复目标和对话事实。

摘要质量不以“文本是否流畅”判断，而以 **Decision Consistency（决策一致性）** 判断。`ContextSummaryQualityEvaluator` 会把同一条当前消息分别交给同一个决策模型：压缩前使用完整历史，压缩后只使用 checkpoint、压缩后的最近轮次和当前结构化状态；评估过程中不执行工具，只比较两次决策的 `objective_status`、规范化工具名与参数以及客户回复。工具决策必须严格一致；回复默认做格式归一化后精确比较，也可以注入语义等价比较器用于真实模型评测。

当前专项回归覆盖：失败搜索不能被压缩后重复执行、临时排除关系不能丢失、多人邀约不能从头开始或重复邀请、后续修改必须保留前序工具返回的 `game_id`。测试中还包含一条故意丢弃约束的反向对照，确保评估器会真实报错，而不是只验证 checkpoint 能生成。

```bash
PYTHONPATH=src python -m pytest -q tests/test_context_summary_quality.py
```

## 工具

| 工具 | 副作用 | 作用 |
| --- | --- | --- |
| `search_current_games` | 无 | 查询当前局并计算加入后的座位状态 |
| `check_room_availability` | 无 | 查询指定时间段的房间库存 |
| `reserve_room` | 有 | 为有效局创建房间预留 |
| `search_customers` | 无 | 按画像、疲劳度和关系搜索候选人 |
| `register_waiting_demand` | 有 | 无匹配局且客户愿意等待时登记有界需求 |
| `cancel_waiting_demand` | 有 | 客户取消等待时关闭其本人需求 |
| `create_game` | 有 | 创建待组局记录，不直接发送消息 |
| `join_game` | 有 | 在客户明确接受时原子加入指定局并占座 |
| `create_invite_drafts` | 有 | 为候选人生成待审批邀约草稿 |
| `create_outbound_message_drafts` | 有 | 创建通道无关的外发草稿 |
| `record_candidate_reply` | 有 | 记录确认、拒绝、协商、到店等反馈 |
| `update_game_requirement` | 有 | 更新尚未成局且已经协商确认的时间、时长等条件 |
| `update_game_status` | 有 | 按状态机推进、取消或归档局 |
| `record_user_memory` | 有 | 写入任务记忆或待确认长期画像候选 |
| `update_context_checkpoint` | 有 | 更新会话 checkpoint |
| `record_badcase` | 有 | 归档失败样本和评测候选 |

所有有副作用的工具都会经过 schema、主体权限、资源归属、状态机、幂等和并发版本校验。

### 工具依赖图与并行执行

主模型可以为同一步的工具调用声明 `call_id` 和 `depends_on`。后端校验依赖图无重复 ID、未知依赖或环，再按依赖波次执行：

- `check_room_availability`、`search_current_games`、`search_customers` 是后端注册的 `parallel_safe + read_only` 工具，同一波且无依赖时可并行。
- `create_game`、`join_game`、`record_candidate_reply`、草稿与审计写入始终串行，模型不能通过参数绕过。
- 前置工具失败时，依赖它的调用不会执行，失败链作为 `ToolResult` 回馈模型重新规划。
- 并行完成顺序不影响上下文；所有结果按模型原始声明顺序重排后再回喂。
- 依赖图中所有调用必须有唯一 `call_id`；省略/返回 `null` 的 `depends_on` 统一归一化为 `[]`，未知依赖、自依赖和环仍会被拒绝。
- 旧模型输出若没有依赖元数据，保持原有串行语义，不猜测调用间关系。

并发度默认为 `4`，可通过 `MAHJONG_AGENT_MAX_PARALLEL_READ_TOOLS` 调整。该优化对网络/外部查询工具价值最大；当前端到端延迟仍主要受外部 LLM 调用影响。

### 未来预约与定时招募

未来预约不是把一句“明天再问”留在模型记忆里，而是立即写入业务状态和持久化任务：

```text
用户预约明天 13:00
  -> 主 Agent 查询现有局并 create_game
  -> Game 立即进入按 planned_start_at 排序的局列表
  -> recruitment_status=scheduled
  -> SQLite 写入 due_at=11:00 的 activate_game_recruitment 任务
  -> 任务 payload 保存来源 task_context_id
  -> T-2h 前禁止 search_customers 后的私聊邀约草稿
  -> 调度器原子 claim 任务
  -> game_recruitment_window_opened 内部事件重新进入主 Agent
  -> 主 Agent 读取当时最新局况、画像和候选人，动态规划搜索与邀约
```

定时任务 ID 和幂等键由 `game_id + recruitment_opens_at` 确定性生成。SQLite 使用 `BEGIN IMMEDIATE` 完成领取，同一共享数据库上的多个进程只能有一个节点获得 lease；节点领取后宕机，lease 到期后任务可再次领取。任务失败按配置重试，局已满、取消或结束时任务同步取消/完成。内部唤醒产生完整 trace，并按来源任务恢复摘要或原文，但内部摘要不会作为客户消息发送。

持久化能保证任务不因进程重启丢失，但准时唤醒仍要求服务进程在运行、Mac 没有长时间休眠。服务恢复后，调度器会立即领取已过期但未完成的任务；真正多机生产部署则应由常驻服务或外部调度基础设施保证可用性。

默认参数：

```bash
MAHJONG_SCHEDULED_TASK_POLL_SECONDS=1
MAHJONG_SCHEDULED_TASK_BATCH_LIMIT=50
MAHJONG_SCHEDULED_TASK_MAX_ATTEMPTS=3
MAHJONG_SCHEDULED_TASK_RETRY_SECONDS=60
MAHJONG_SCHEDULED_TASK_LEASE_SECONDS=180
```

Web 控制台的“当前局列表”按时间排序并区分今天/明天；尚未到招募窗口的局会显示计划开始找人的时间，但仍可被群内局列表和现有局查询读取。

### 被动等待与反向触发

客户暂时找不到合适局时，主 Agent 只有在客户明确愿意继续等的情况下才调用 `register_waiting_demand`。等待项保存目标会话、客户身份、档位、烟况、时间偏好、关系约束和过期时间，但不会创建一个虚假的局，也不会把客户预先加入未来的局。

```text
A 查询现有局为空并同意等待
  -> register_waiting_demand
  -> SQLite waiting_demands(status=active)

B 创建新局，或某个局有人退出
  -> ToolGateway after_tool_execute hook
  -> MatchTrigger 按档位、烟况、时间和关系约束扫描
  -> 条件 UPDATE 原子 claim waiting demand
  -> OutboundDispatcher 构造脱敏 SystemTriggerMessage
  -> 获取 A 的 conversation lock，重新进入同一个 AgentLoop
  -> 生成“有个……你要打吗？”通知草稿

A 后续明确回复“打”
  -> 普通 handle_user_message
  -> join_game 原子校验容量和身份后入局
```

匹配事件只携带档位、烟况、时间、当前人数和缺口等公开局况，不携带其他参与者身份。通知幂等键由 `demand_id + game_id` 确定；两个节点同时发现同一需求时，SQLite `BEGIN IMMEDIATE` 下的条件更新只允许一个节点 claim。派发失败会释放精确 claim，供后续重试。持久化调度器每 60 秒扫描一次过期需求，并在每次任务完成时幂等创建下一分钟任务。

### 多方案与共享参与者

同一客户可以暂时出现在多个仍在组建、时间冲突的候选局中。这表示客户对多个方案都可接受，不表示已经同时承诺参加多个局。系统使用 `Game.status + GameParticipant.status` 区分两层语义：

- `forming/inviting` 中的有效参与者是临时占位，可以同时存在于任意数量的候选方案。
- `ready` 中的有效参与者是最终承诺；同一时间窗口只能归属于一个已成局方案。

当任一候选局先补齐座位时，`join_game` 或兼容的 `record_candidate_reply` 在同一个数据库写事务中完成三件事：把胜出局推进为 `ready`、将共享客户在其他时间冲突局中的参与状态改为 `superseded`、重新计算失败方案的缺口并废弃对应开放邀约。SQLite 使用 `BEGIN IMMEDIATE` 串行化跨局竞争，因此多节点同时确认最后一个座位时也只能产生一个胜出局。非冲突时段不互斥，同一客户可以分别参加。

候选搜索不会因为客户出现在某个待组方案就永久排除他，只会降低多方案占位客户的排序；如果客户已经在时间冲突的 `ready` 局中，则硬性排除。

临时补位可在原局释放报名联系人代登记的同行座位，保留 `game_id` 和既有房间预约。同行成员独立答复后，座位由本人管理。通过 `create_game` 的 `alternative_to_game_id`，可为同一个组织者在同一会话中登记不同时间的关联待组方案。普通重复建局及与已成局时间重叠的请求仍会被拒绝。任一方案补齐时，系统会在同一事务中释放其他冲突方案里的共享成员。

更新组局条件使用独立的字段合同，人数和结束时间由后端计算。群看板通过持久化任务安排，发布前需通过内容审查和通道授权。登记和草稿只记录业务状态，实际发送以通道结果为准。

## 快速启动

克隆后要同时启动微信、主 Agent 和适配器，请直接使用[一键启动](#一键启动微信和主-agent)。下面也列出了手动配置和单独启动主 Agent 的方法。

### 1. 环境要求

> **推荐使用 MacBook（macOS）运行。** 本项目的 Windows 适配和运行验证均待完成，Windows 上的实际运行表现和兼容性尚未确认。

- Python 3.11+
- DeepSeek 或其他 OpenAI-compatible 模型 API
- Node.js 20+ 用于 `agent-wechat` 适配器。前端交互回归测试也需要 Node.js，使用 WeChaty 桥接还需要 pnpm。
- Redis 可选；单机默认不依赖 Redis

### 2. 安装

```bash
git clone git@github.com:Schatt3n/mahjong-ops-agent.git
cd mahjong-ops-agent
python -m pip install -e ".[dev]"
```

需要 Redis 协调锁时：

```bash
python -m pip install -e ".[dev,distributed]"
```

### 3. 配置模型

一键启动缺少模型配置时会打开本机设置页。选择供应商和 API 协议，填写模型 ID、API key 和所需的 Base URL，再按接口选择响应格式。

`MAHJONG_LLM_API_PROTOCOL` 默认为 `chat_completions`，访问 `${base_url}/chat/completions`。选 `responses` 时访问 `${base_url}/responses`。`MAHJONG_LLM_RESPONSE_FORMAT` 默认为 `json_object`，也可设为 `text` 或留空。Chat Completions 使用 `response_format`，Responses 使用 `text.format`，留空时省略对应字段。模型正文中的动作和数据仍须通过 Runtime 的 JSON 合同。

使用 **OpenCode Go 的 GPT‑6 Luna** 时，在设置页选择 **OpenCode Go** 和 **Responses**，模型 ID 填 `gpt-6-luna`，使用已有的 OpenCode Go API key。Base URL 可留空，预设地址是 `https://opencode.ai/inference/go/openai/v1`。手动配置时同时设置 `MAHJONG_LLM_PROVIDER=opencode_go`、`MAHJONG_LLM_MODEL=gpt-6-luna` 和 `MAHJONG_LLM_API_PROTOCOL=responses`。下方 DeepSeek 示例继续使用 Chat Completions。 [OpenCode Go 模型与端点](https://opencode.ai/docs/console/go/)

同一供应商、同一接口的辅助模型可沿用主模型配置。独立接口应在对应角色中配置自己的 API key 和所需的协议与响应格式。

项目启动时会读取根目录 `.env`，且会优先使用已有的进程环境变量。将下方配置写入 `.env`，并填入自己的模型 API key。

```dotenv
MAHJONG_LLM_PROVIDER=deepseek
MAHJONG_LLM_MODEL=deepseek-flash
MAHJONG_LLM_API_KEY=<your-api-key>
MAHJONG_LLM_BASE_URL=https://api.deepseek.com
MAHJONG_LLM_API_PROTOCOL=chat_completions

# 供应商侧并发背压。业务会话可以并行，但同时在途的模型 HTTP 请求最多 3 个
MAHJONG_LLM_MAX_CONCURRENCY=3

# 可选：DeepSeek 主模型推理模式。未配置时仍关闭；开启影响共用该 client 的规划与草稿生成。
# 复杂语义评测判定器另固定为 enabled/low/16384，不随此处主模型配置改变。
# 评测用盲状态和金额作用域分类仍关闭思考；这些分类不进入产品主回复流程。
MAHJONG_LLM_THINKING_MODE=enabled
MAHJONG_LLM_REASONING_EFFORT=high
MAHJONG_LLM_MAX_COMPLETION_TOKENS=16384
# 本地高思考回放的调用等待预算；超时仍按失败保留证据，不能当作业务通过。
MAHJONG_AGENT_LLM_TIMEOUT_SECONDS=90
# 可选：单次 HTTP 尝试最多 60 秒，为同一总预算内的网络重试留出余量。
MAHJONG_LLM_ATTEMPT_TIMEOUT_SECONDS=60
# 可选：首字超时（TTFT）上限；挂载备用模型且开启流式时默认 8 秒无首字立即熔断切备用。
# MAHJONG_LLM_FIRST_TOKEN_TIMEOUT_SECONDS=8
# 底层 HTTP 默认采用 SSE 流式收包拼包（stream=true），完整 JSON 校验与安全审查后再一次性外发。
MAHJONG_LLM_STREAM=true
# 流式收包期间对已闭合的 reply_to_user 与慢速外部只读工具并发投机预热（零副作用，整包校验通过且参数精确匹配后复用）。
MAHJONG_LLM_SPECULATIVE_PREFETCH=true
# 独立复杂语义评测的总调用与单次HTTP上限，默认180秒；不改变主Agent或盲小分类预算。
MAHJONG_SEMANTIC_JUDGE_TIMEOUT_SECONDS=180

# 生产、真实模拟与门禁共用的独立客户可见话术审查配置（以下即默认值）。
# 默认复用主模型连接身份，推理/输出/时间预算独立；不继承主模型60秒单次上限。
MAHJONG_REPLY_REVIEW_LLM_THINKING_MODE=enabled
MAHJONG_REPLY_REVIEW_LLM_REASONING_EFFORT=low
MAHJONG_REPLY_REVIEW_LLM_MAX_COMPLETION_TOKENS=16384
MAHJONG_REPLY_REVIEW_LLM_TIMEOUT_SECONDS=180
MAHJONG_REPLY_REVIEW_LLM_TEMPERATURE=0

# 主 Agent 单次输入预算。工具结果回喂后的多轮规划需要预留足够空间；
# 摘要阈值、每轮调用次数和总预算仍会独立限制无界消耗。
MAHJONG_AGENT_MAX_TOKENS_PER_CALL=64000

# 同一 Agent 步内最多并行执行的后端授权只读工具数
MAHJONG_AGENT_MAX_PARALLEL_READ_TOOLS=4

# 可选。留空时从 data/runtime_api_token 读取或生成本机令牌。
MAHJONG_AGENT_API_TOKEN=

# 可选：房间和 Redis
MAHJONG_ROOM_IDS=room_1,room_2,room_3
MAHJONG_REDIS_URL=redis://127.0.0.1:6379/0
```

截至 2026-10-30，[官方模型说明](https://api-docs.deepseek.com/quick_start/pricing)中的 `deepseek-flash` 对应 DeepSeek-V4.1-Flash-1017；上面的示例启用 `high` 思考强度。服务重启后才会读取修改后的本地配置。

DeepSeek 的 `thinking` 和 `reasoning_effort` 按[官方思考模式合同](https://api-docs.deepseek.com/guides/thinking_mode)映射；本项目显式支持 `low`、`high`、`max`，开启时不发送无效的温度参数。推理会占用输出预算并影响耗时，现有每日限额仍是保守估算，不是供应商账单。生产、真实模拟与评测的话术审查使用共享独立配置工厂，默认同模型、低思考、180秒预算；主规划与草稿生成仍按各自配置运行。模式与预算必须随评测结果记录，不能把不同配置的通过率混在一起。

高强度思考的示例输出上限为 16384 tokens，供推理和最终正文共同使用；它是上限，不代表每次都会消耗完。历史 6400-token 回放结果继续保留，不能与新预算混算；提高上限也不会自动延长下面的请求期限，已运行服务需重启才能读取新配置。

复杂语义评测固定使用enabled/low/16384参数，当前合同版本为 `responsibility_scope_v10_20261126`。判定器使用本次请求内的整数编号，评测报告将判决映回原规则 ID。独立传输预算优先取显式 `judge_timeout_seconds`，其次取 `MAHJONG_SEMANTIC_JUDGE_TIMEOUT_SECONDS`，默认180秒。独立判定客户端的单次HTTP配置上限与总调用预算取同值，实际尝试遵守下文的重试预留。主Agent及盲状态、金额分类沿用各自预算。旧版 `responsibility_scope_v9_20261124` 的一次同输入探针在180秒预算下耗时70970.808毫秒。供应商记录completion 11634 tokens（其中reasoning 11176），并正确拒绝负例。原60秒尝试未取得完整判定。该探针不能替代校准或完整门禁，也不能据此断定供应商内部根因或稳定成功率。详见[评测预算与校准](eval/README.md)。

调用的排队、重试退避与 fallback 共用一次总预算。底层 HTTP 默认开启 SSE 流式收包（`MAHJONG_LLM_STREAM=true`，Chat Completions 按厂商开启 `stream_options.include_usage`），避免长思考期间 TCP 空闲断连，并在内部完整拼包、严格分离推理与正文字段后再交给 Runtime 做 JSON 校验与独立安全审查；启用 `MAHJONG_LLM_SPECULATIVE_PREFETCH=true`（默认）时，流中已完整闭合的 `reply_to_user`（独立话术安全审查）与无依赖外部只读工具（`lookup_local_weather`、`search_public_web`，先经私域防泄漏检查）会在后台零副作用并发预热，主流程收到完整终止帧并通过合同校验后仅在请求载荷 100% 精确匹配时收割结果；未收到 `[DONE]` 或 Responses 终端事件的半截断流按 `IncompleteRead` 拒绝，预热任务自动作废，绝不放行不完整文本或提前落库。允许重试时，单次 HTTP 的整包有效上限取“进入重试循环时剩余总预算的一半”与显式 `attempt_timeout_seconds` 上限中的较小值，后续只收紧；显式值不能绕过重试预留。例如总预算45秒、显式上限60秒时，首次整包最多22.5秒；显式上限10秒时仍最多10秒。配置 `MAHJONG_LLM_FIRST_TOKEN_TIMEOUT_SECONDS`（或挂载 `MAHJONG_LLM_FALLBACK_*` 备用模型时的默认 8 秒首字保护）后，建连与等待首个实质推理/正文 token 受首字上限约束，心跳注释与空握手帧不重置首字计时；无首字超时会立即熔断直切备用模型，一旦开始吐字则自动放宽至本次尝试的整包上限。仅允许一次尝试时无需预留，但仍受显式上限和剩余总预算约束。成功和错误响应的正文及分块边界读取都检查剩余时限，持续返回空白也不会重置预算。DNS、连接和响应头阶段仍使用 `urllib`（含 IPv4 优先建连）的超时机制，不宣称能强制中断所有底层阻塞。客户端并发指标中的 `http_attempts`、`http_retries`、`http_timeouts`、`http_recoveries` 单列网络重试情况，与模型动作合同的安全纠错分别统计。

模型返回值按调用绑定安全诊断，并写入主规划、生成、审查和摘要轨迹：保留实际请求参数、HTTP尝试及路由、结束原因、供应商用量和正文/推理字段长度，不保存认证或推理原文。空正文不会被自动重试掩盖，仍按原合同拒绝并保留证据。主模型拒绝还绑定最小 `response_source`，将响应、拒绝反馈和下一轮实际输入对应到同一次调用；空正文只有来源、反馈、无副作用、后续合法执行及业务和独立语义证据全部齐全时，才可计为安全恢复，错误次数仍单列。有限复现方法及边界见 [评测说明](eval/README.md)。

#### 模型 API 的返回格式

同一个模型可以暴露不同的 API。网关应先按协议提取最终文本，再交给 Runtime 校验业务 JSON。
`json_object` 要求正文是合法 JSON，JSON Schema 还能约束字段和类型。Runtime 支持 SSE 流式与非流式
Chat Completions 和 Responses（底层默认流式拼包，向后兼容非流式 JSON 响应）。Chat Completions 聚合 `choices[0].delta.content`（非流式读取 `choices[0].message.content`）。Responses 聚合流式输出事件或从终端 `output[]` 的助手消息中提取 `content[]` 里 `type=output_text` 的 `text`。设置页支持 JSON Object、文本和接口默认格式。供应商文档里的 JSON Schema 模式需要额外传入 Schema。

| 供应商 / 接口 | 正文在响应中的位置 | 结构化输出设置 |
| --- | --- | --- |
| OpenAI Chat Completions | `choices[0].message.content` | `response_format` 支持 JSON Object 和 JSON Schema，取决于模型。[接口说明](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create) |
| OpenAI Responses | `output[]` 中消息的 `content[]`，取 `type=output_text` 的 `text` | `text.format` 支持 JSON Object 和 JSON Schema。[接口说明](https://developers.openai.com/api/reference/resources/responses/methods/create) · [结构化输出](https://developers.openai.com/api/docs/guides/structured-outputs) |
| Anthropic Claude Messages | `content[]` 中 `type=text` 的块 | `output_config.format` 可传 JSON Schema。兼容入口使用 Chat Completions 封装，参数支持范围另见文档。[原生接口](https://platform.claude.com/docs/en/api/messages/create) · [兼容接口](https://platform.claude.com/docs/en/cli-sdks-libraries/libraries/openai-sdk) |
| Google Gemini GenerateContent / Interactions | 前者取 `candidates[].content.parts[]` 的正文文本，后者取 `steps[]` 中 `model_output` 的文本块 | 两套接口都支持 JSON Schema，配置字段随协议不同。[结构化输出](https://aistudio.google.com/docs/structured-output) · [OpenAI 兼容接口](https://aistudio.google.com/docs/openai) |
| DeepSeek / Z.ai GLM Chat | `choices[0].message.content`，推理可在独立字段 | 都提供 JSON Object。GLM‑5.3 还需核对思考参数，当前 `glm` 配置固定关闭思考。[DeepSeek](https://api-docs.deepseek.com/api/create-chat-completion/) · [GLM Chat](https://docs.z.ai/api-reference/llm/chat-completion) · [GLM‑5.3](https://docs.z.ai/guides/llm/glm-5.3) |
| 阿里云百炼 Qwen | 兼容接口取 `choices[0].message.content`，原生 DashScope 可取 `output.text` 或 `output.choices[0].message.content` | JSON Object 和 JSON Schema 的支持范围取决于模型与思考模式。[接口说明](https://help.aliyun.com/zh/model-studio/qwen-api-via-openai-chat-completions) · [支持矩阵](https://help.aliyun.com/zh/model-studio/qwen-structured-output) |
| Moonshot Kimi / MiniMax 兼容接口 | 都使用 `choices[0].message.content` | Kimi 在文档列出的模型上提供 JSON Object 或 JSON Schema。MiniMax 当前 M 系列兼容接口文档未列出 `response_format`。[Kimi](https://platform.kimi.ai/docs/api/chat) · [MiniMax](https://platform.minimax.io/docs/api-reference/text-chat-openai) |

**验证范围（2026-11-19）**

- **DeepSeek** 已用真实 Chat Completions 验证 JSON Object、文本和省略格式三个选项。文本模式另通过两条项目业务回放。
- **GPT‑6 Luna** 已通过 OpenCode Go Responses 的真实 Runtime 调用，验证了最终 JSON 正文和 HTTP 来源证明。两条隔离业务回放均通过，包括按客户档位匹配现有牌局，以及查询牌局而不触发建局。独立语义判定使用 DeepSeek。 [OpenCode Go 模型与端点](https://opencode.ai/docs/console/go/)
- **OpenAI 直连及其他条目**为官方文档对照，真实调用待相应凭证验收。Claude Messages、Gemini 等原生端点使用各自的协议；若供应商提供兼容的 Chat Completions 或 Responses 入口，请使用与其端点匹配的设置。 [OpenAI Chat Completions](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create) · [OpenAI Responses](https://developers.openai.com/api/reference/resources/responses/methods/create)

### 4. 启动服务

#### 仅启动主 Agent

```bash
python scripts/run_agent_app.py
```

- [Web 控制台](http://127.0.0.1:8790/)
- [健康检查](http://127.0.0.1:8790/api/health)
- [Runtime 信息](http://127.0.0.1:8790/api/runtime)，需要鉴权。

打开「开发者工具」中的「Agent 工作记录」可查看消息处理进度。

#### 一键启动微信和主 Agent

此入口用于 `agent-wechat` 部署。在 Codex 的运行菜单选择 **启动棋牌室运营**，或在 macOS Finder 双击项目根目录的
[`启动棋牌室运营.command`](启动棋牌室运营.command)。也可以在终端运行 `bash ./启动棋牌室运营.command`。

入口依次确认 agent-wechat、Python 主 Agent 和 Node 适配器就绪，并在终端显示老板工作台地址。
微信会优先复用已有会话，并尝试使用所选数据目录保存的设备信任恢复登录。需要扫码时，启动器会在 macOS 上用独立窗口显示二维码。
在手机微信完成登录后，窗口会自动关闭。适配器接通后，macOS 会在 Google Chrome 打开新版老板工作台。
已在运行且通过配置校验的服务可直接复用，启动器也会打开老板工作台。

退出时，在 Codex 选择 **停止棋牌室运营**，在 Finder 双击
[`停止棋牌室运营.command`](停止棋牌室运营.command)，或在启动终端按 `Ctrl-C`。
启动器依次停止适配器、主 Agent 和 agent-wechat，等待当前进程完成收尾后报告结果。
由其他方式启动的服务仍由原启动方式管理。

**Mac 熄屏后继续运行**

熄屏或锁屏后，只要 Mac 保持唤醒、网络正常且微信会话在线，Agent 就能继续接收微信消息、处理回复和执行定时任务。
macOS 的空闲睡眠设置仍然生效，长时间离开时，Mac 可能在熄屏后进入系统睡眠。睡眠期间，Agent 无法实时接收或处理消息，定时任务也会暂停。
系统唤醒且服务恢复后，已持久化的到期任务会继续处理。睡眠期间的微信消息能否全部补收，尚未验证。

如果需要在熄屏后持续运行，请将 MacBook 接上电源、保持开盖，然后在 **系统设置 → 电池 → 选项** 打开
「使用电源适配器供电且显示器关闭时，防止自动进入睡眠」。[Apple 设置说明](https://support.apple.com/zh-cn/guide/mac-help/mchle41a6ccd/mac)

全新克隆也从同一个入口启动。首次联网时会复用已安装的 Python 3.11+、Node.js 20+
及 `wx`，自动下载缺少的工具，按仓库锁定的版本校验 SHA-256，缓存在
`runtime_data/wechat-stack-tools/`。主 Agent 和适配器直接从仓库运行。
自动安装 `wx` 支持 Apple Silicon macOS 和使用 glibc 2.36+ 的 x86-64、ARM64 Linux。
Linux 使用 `bash`、`curl` 和 `tar`。运行 `bash ./启动棋牌室运营.command`，有桌面且安装
`xdg-open` 时会弹出二维码。
在 macOS 或 Linux 上手动安装 `wx` 后，可用 `MAHJONG_WECHAT_WX_BIN` 指定其路径。

微信侧使用 `wx` 后台服务，只有需要扫码时才打开二维码。每次一键启动都会联网检查正在使用的 agent-wechat 版本。有正式新版时，启动终端会显示版本号和发布说明链接，供你手动更新。
自动下载的 `wx` 当前锁定为 v2.8.0，包含消息补收分段释放账号锁的修复。升级前需先验证适配器接口兼容性。

已有完整模型配置时直接沿用。首次配置页提交的模型资料保存在 Git 忽略的私有文件
`.env.wechat-model.local`。无法打开浏览器时可以在终端隐藏输入 API key，或提前通过 `.env`
配置模型。微信登录状态、业务数据库和密钥保存在本机。

可在已由 Git 忽略的 `.env.wechat-stack.local` 里配置本机部署。启动入口按进程环境、
该文件和 `.env` 的顺序读取配置。模型配置不完整时，可整组复用已保存的模型连接资料。

微信登录目录优先使用 `MAHJONG_WECHAT_DATA_DIR` 明确指定的路径，其次使用已初始化的标准目录。换用 Git 工作树时，如果标准目录尚未初始化，启动器会检查同一仓库其他工作树为同一个 agent-wechat 地址明确配置的登录目录。找到唯一的已有私有登录目录时，直接沿用该目录。找到多个目录时，设置 `MAHJONG_WECHAT_DATA_DIR` 选定要使用的目录。手动部署的旧目录也可通过此项指定。

| 本机配置 | 默认值与用途 |
| --- | --- |
| `MAHJONG_WECHAT_DATA_DIR` | 明确指定微信登录状态目录。标准目录为 `~/.local/share/agent-wechat`，设置 `XDG_DATA_HOME` 时使用该目录下的 `agent-wechat`。 |
| `MAHJONG_WECHAT_SERVER_CONFIG` | agent-wechat 已有的服务配置文件，有独立桌面 Hub 配置时填写。 |
| `MAHJONG_AGENT_WECHAT_TOKEN_FILE` | 上游数据目录下的 `api-token`，已有独立密钥文件时填写其路径。 |
| `MAHJONG_AGENT_WECHAT_ACCOUNT` | 单账号时可省略，多账号时需指定 ID 或别名。 |
| `MAHJONG_AGENT_WECHAT_BASE_URL` | `http://127.0.0.1:6174`，上游服务。 |
| `MAHJONG_AGENT_PORT` | `8790`，主 Agent。 |
| `MAHJONG_AGENT_WECHAT_CONTROL_PORT` | `8792`，微信适配器。 |

已有部署可沿用对应的状态目录、端口和凭证路径。外发沿用[适配器的外发配置](integrations/agent-wechat-adapter/README.md)，默认关闭。

Agent 工作记录按入站消息查看近 50 条处理记录，打开一条后会持续刷新入口判断、合批、模型请求与重试、模型提案、工具结果和回复。处理时间线中的「模型输入」与「模型返回」可展开查看 Trace 已记录的完整提示词、上下文和原始输出，包括主模型、群分流、闲聊及回复生成和审查；凭证脱敏，正文只随已鉴权的选中详情返回。模型输入记录不等于请求已发出，请结合 HTTP 尝试判断；历史日志缺失时明确提示，不能补造提示词。界面分别展示即时确认、业务回复和实际发送回执。托管群静默登记后可从原消息跳到只读牌局看板，查看当前开局时间、人数和状态。历史记录超出最近日志范围时仍可显示已保存的入站消息，详细审计仍通过 Trace 查询。

微信桥接的发送、开关和联系人查询需要独立的控制密钥。启动 Runtime 和桥接前，为两个进程设置同一个随机 `MAHJONG_WECHATY_CONTROL_TOKEN`，或通过 `MAHJONG_WECHATY_CONTROL_TOKEN_PATH` 指向同一份仅当前用户可读的密钥文件。默认文件是 `data/wechaty_bridge_control_token`，由操作者创建。Runtime 控制台第一次发送或切换开关时会要求输入该密钥，查看消息进度无需输入。仅启动接收时可以保持发送开关关闭。

控制台牌局看板可展开参与名单，查看发起人、登记与确认状态、每组占位及已知或未登记身份的同行。退出或拒绝的登记单列，不占席。名单来自已经写入的参与记录，微信公开昵称可显示在名单上；未建立客户画像的成员不会因此变成有长期偏好的人。

### 5. 发送测试消息

先打开 Web 控制台，让 Runtime 初始化本机令牌。以下命令使用默认的令牌文件。如果设置了 `MAHJONG_AGENT_API_TOKEN`，请用配置的值。如果设置了 `MAHJONG_AGENT_API_TOKEN_PATH`，请读取对应文件。

```bash
MAHJONG_LOCAL_API_TOKEN="$(cat data/runtime_api_token)"
curl -X POST http://127.0.0.1:8790/api/message \
  -H 'Content-Type: application/json' \
  -H "Authorization: Bearer $MAHJONG_LOCAL_API_TOKEN" \
  -d '{
    "conversation_id": "trial_001",
    "sender_id": "customer_001",
    "sender_name": "",
    "message_id": "message_001",
    "text": "今晚七点0.5无烟，帮我组一个"
  }'
```

## 消息通道

Web 使用业务 HTTP API。桥接适配器将平台事件转换成统一的消息格式，经 `POST /api/channels/{channel}/raw` 进入 Runtime，并保留消息 ID、会话和发送者标识。Runtime 按通道完成身份映射、路由、回复审查和外发授权。支持外发的适配器通过 `/send` 等控制接口接收发送请求。

新增桥接当前需要实现协议转换，在 Runtime 登记通道并接入路由和身份映射，就能复用组局、上下文与记忆逻辑。接入同一个微信账号时，两种微信桥接复用会话标识以保留历史，通道日志和外发记录按实际来源区分。维护入口见 [通道定义](scripts/agent_runtime_app.py) 和 [适配器接口](integrations/agent-wechat-adapter/README.md#控制面)。

### agent-wechat 通道

`agent-wechat` 按发布版本独立安装和升级。本仓库的 Node 适配器通过上游 HTTP/SSE 接收事件，并通过 Runtime 的原始消息入口提交。SQLite 持久接收后返回 HTTP `202`，适配器随后推进游标。后台按会话顺序处理消息，不同会话可以并行。

同一私聊里的近期老板回复可供 Agent 在后续轮次参考。适配器在自动发送前检查老板是否已回复，有对应回复时拦截尚未发送的自动回复。

控制台首页是「老板工作台」。经营看板展示当前局、待补座位和待审批邀约，也可以审批邀约、打开微信权限管理和手动发消息。「开发者工具」提供 Runtime 与微信日志、Trace 查询、消息调试、原始状态、测试与回放。原始状态仅在主动展开时读取。

「微信会话」列出本机外发白名单内的私聊和群聊。两小时内有新消息，或该会话关联待执行、执行中的定时任务，即可从看板打开。会话内可以查看已保存的微信消息和有送达凭据的 Agent 回复，也可以确认后向当前会话手动发送。聊天记录仅可在运行机器上查看。

老板工作台的群聊记录优先显示你给成员的微信备注，其次是该群的群内昵称，最后是成员的微信昵称。对已加好友且在本机私聊外发白名单内的成员，点击群消息旁的「私聊」会选中发送者的精确联系人，发送前仍需确认。

在老板工作台的「微信手动发送」中，可以用微信号、备注或昵称查找候选，选定收件人和确认正文后发送。控制台经 Runtime 使用实际配置的适配器。候选受已配置的外发名单约束，发送仍由外发开关控制。适配器确认私聊发送并返回消息标识后，Runtime 将该条消息记录为同一会话的老板回复。

在正文框按 Enter 打开发送确认，按 Shift+Enter 换行。使用本仓库的 `agent-wechat` 适配器时，选定会话后可以直接粘贴截图或图片。每次发送一张不超过 5 MiB 的 PNG 或 JPEG。待发送缩略图在输入框左上角，点击可打开大图弹窗。待发送图片可以移除，图片经确认后发送，文字草稿可另行发送。

搜索联系人时优先使用 `agent-wechat` 刚读到的备注。如果手机里的备注还没同步，选中私聊联系人后点击「刷新联系人资料」。`agent-wechat` 会按该联系人 ID 拉取资料并写入本机联系人缓存，控制台随后显示拉取到的备注。发送总闸关闭时也可以刷新资料。

老板工作台的好友申请入口支持按微信号查找并发送申请，也支持查看收到的申请和逐笔确认通过。发送申请需要开启发送总闸，好友关系和私聊外发授权分别核对。工作台根据当前适配器声明的能力展示入口。 [好友操作协议](docs/agent-wechat-adapter.md#好友操作协议)

在工作台获准查看的群聊中，可以从「群成员」选择对方，也可以点群消息旁的「拟好友申请」。选人后填写给 Agent 的私下说明。微信返回可用的申请凭据后，Agent 起草验证消息，Runtime 将待确认的申请保存在「好友申请草稿」。核对收件人和验证消息后，点击「确认发送申请」。结果待核对时，从原草稿点击「查询结果」。 [群成员好友申请草稿](docs/agent-wechat-adapter.md#群消息好友申请草稿)

在独立的「微信权限管理」页面可以搜索和分页查看现有权限、联系人和群聊。在私聊列表选中联系人，可以设为「白名单」「仅托管（禁止外发）」或「仅观察」。首次保存私聊权限后，未设权限的私聊默认仅观察。白名单和会话权限以运行机器上的当前微信账号配置为准，保存后立即生效。换机器运行时需要在目标机器上配置。

「现有权限」列表读取通讯录里已保存的备注。选中已有权限的联系人，可以单独刷新资料并读回备注，包含仅托管和仅观察的联系人。

联系人和群聊的托管、自动回复可以分别设置。托管允许 Agent 处理该会话，私聊自动回复还需要启用托管。群聊可以加入手动外发白名单、设为仅观察，或恢复沿用现有外发规则。页面同时显示现有群托管、定向回复和观察配置。原生群聊默认留存入站记录，业务处理和定向自动回复分别需要授权。设为仅观察会拦截业务处理和外发。发送总闸关闭时拦截全部外发，自动回复和后台外发也需要开启自动外发。群自动回复复用经过审查的定向回复流程，群看板外发继续核对原有授权。

通道路由默认值彼此独立。`MAHJONG_AGENT_WECHAT_ROUTE_SCOPE` 默认为 `incoming_only`，`MAHJONG_WECHATY_ROUTE_SCOPE` 默认为 `self_only`。外发默认关闭。分开启动组件时，通过 `MAHJONG_WECHATY_OUTBOUND_BASE_URL` 将 Runtime 的桥接外发地址指向所用适配器。部署、外发权限和接口校验见 [适配器说明](integrations/agent-wechat-adapter/README.md) 和 [通道架构](docs/agent-wechat-adapter.md)。

### Windows 微信接入桥接

Windows 上使用旧桥接时，将 `scripts/wechat_bridge_config.example` 复制为根目录 `.env.wechat-stack.local`，填写 Python、主账号和本机凭证文件路径。主账号是 Runtime 与桥接共同使用的身份；当前监听账号仍由「微信接入」中保存的配置选择。先在微信工作台登录，再从 PowerShell 7 或 Codex 运行入口执行：

```powershell
pwsh -NoProfile -File scripts/start_wechat_bridge.ps1
pwsh -NoProfile -File scripts/start_wechat_bridge.ps1 -CheckOnly
pwsh -NoProfile -File scripts/start_wechat_bridge.ps1 -Restart
pwsh -NoProfile -File scripts/start_wechat_bridge.ps1 -Stop
```

这个入口从同一份文件配置并管理 Runtime 和旧桥接，复用已运行的微信后台与工作台。启动前检查凭证文件和所选账号，启动后核对账号、接入版本、实际加载的源码标识及监听轮询；检测到不匹配就报错，不以健康接口的 `200` 代替链路就绪。`-Restart` 和 `-Stop` 只处理此入口记录并核对过身份的子进程。首次接管其他入口启动的服务时，先用原方式停止。日志位于 `logs/wechat-bridge-stack/`。

桥接把操作者的发送总闸和自动外发开关保存在本机数据目录的 `outbound-state.json`。同一账号与接入版本重启后恢复已保存的设置；账号或接入版本不匹配时不继承旧授权，切换账号仍关闭外发。已有部署首次使用本机制前应记录当前两个开关，避免把启动环境默认值误当作原设置。工作记录页每五秒检查监听链路，显示最近轮询、最近转入、确认游标和连续失败原因；版本不匹配、认证失败、账号不一致及桥接离线会明显提示。失败事件保留原游标等待恢复。

同一桥接入口也可接入本机运行的 [Agent WeChat](https://github.com/thisnick/agent-wechat)。选择
`MAHJONG_WECHAT_TRANSPORT=agent-wechat` 时，桥接通过其 HTTP API 接收文本及引用回复、发送私聊和群聊，
复用 Python 后端已有的微信入口、白名单、托管群和外发开关。个人微信仍由该非官方客户端登录。

先启动本机 Agent WeChat daemon，用微信扫码登录独立测试资料，并为其账号生成仅有 `read` 和
`send` 权限的本机 API token。桥接读取密钥文件，命令行和仓库中无需写入密钥正文。
分别启动 Python Runtime 和 Node 桥接前，在两个进程的环境中将 `MAHJONG_AGENT_WECHAT_ACCOUNT`
设为同一个主账号的精确 daemon ID，并配置同一个微信桥接控制密钥。页面切换账号时保留此主账号配置。
两端账号配置不一致时，Runtime 会在写入入站记录前拒绝请求，桥接保留待消费事件。

```powershell
Set-Location integrations/wechaty/mahjong-wechaty-bridge
$env:MAHJONG_WECHAT_TRANSPORT = 'agent-wechat'
$env:MAHJONG_AGENT_WECHAT_URL = 'http://127.0.0.1:6174'
$env:MAHJONG_AGENT_WECHAT_ACCOUNT = '<daemon account ID>'
$env:MAHJONG_AGENT_WECHAT_TOKEN_PATH = '<local token file>'
$env:MAHJONG_AGENT_WECHAT_CONTACT_IDS = '<contact wxid>'
$env:MAHJONG_AGENT_WECHAT_ROOM_IDS = '<room ID ending in @chatroom>'
$env:MAHJONG_AGENT_WECHAT_START_CURSOR = '<last acknowledged event cursor>'
$env:MAHJONG_WECHATY_SEND_ENABLED = 'false'
$env:MAHJONG_WECHATY_AUTO_SEND_REPLY = 'false'
pnpm start
```

桥接按精确 ID 过滤入站和出站。逗号分隔多个 ID，空名单不会转发。同步配置 Python 后端的
`MAHJONG_WECHATY_AGENT_WHITELIST`、`MAHJONG_WECHATY_MANAGED_ROOM_IDS` 与
`MAHJONG_WECHATY_ROUTE_SCOPE=incoming_only`。先验证私聊及普通群消息的入站，再启用外发。
没有本地游标时必须显式设置 `MAHJONG_AGENT_WECHAT_START_CURSOR`，其中 `0` 表示主动回放历史。

麻将运营台的 **微信接入**（`/wechat-setup`）可从 AgentWechat 读取已同步的联系人、群资料和会话，按账号配置监听范围。账号必须在令牌的账号范围内，才能出现在选择器中。应用前需要账号在线。仅观察群可以分析消息，托管群还可以登记牌局和更新看板。

首次使用页面前沿用脚本的账号和白名单。保存同一账号的会话范围时，继续监听的会话保留消费进度，新加入的会话从应用时的事件位置开始接收。群托管或自动回复权限新开启时从应用后生效。空范围会暂停微信消息进入 Agent。同账号保存时保留发送开关。切换账号前核对旧账号未结发送任务，确认后切换并关闭两个开关。

每个托管群可以单独勾选「群内自动回复」，默认关闭。配置生效后，发送总闸和自动外发均开启时，Agent 才能把经审查的业务答复发回该群。这个权限只覆盖当前接入配置下的新消息回复。看板推送和邀约依然由各自的发送策略控制。

自动回复绑定最初入站的微信账号和配置版本。切换账号或重新应用范围后，尚未发出的旧版本回复会被拦截；延迟任务和崩溃恢复也遵守相同检查。监听白名单只授予会话接入权限，不代表已验证微信好友关系。原生资料不能证明好友关系时，不会因为勾选联系人而从群聊自动切到私聊；已授权私聊的入站回复仍可处理。

页面配置保存在本地 `data/agent_wechat_setup.local.json`。如需另设路径，Runtime 和桥接须使用相同的 `MAHJONG_AGENT_WECHAT_CONFIG_PATH`。这个入口用于本机的个人微信灰度接入。
桥接优先使用已有游标；后端确认接收，或 daemon 明确报告消息缺失/已撤回并在本地审计文件记录之后，游标才推进。临时失败从同一位置重试。发送任务须收到微信确认和平台消息 ID 才返回成功。

### WeChaty 灰度通道

先启动 Runtime 并打开 Web 控制台，再从仓库根目录执行以下命令。如在 `.env` 中自定义了 `MAHJONG_AGENT_API_TOKEN` 或 `MAHJONG_AGENT_API_TOKEN_PATH`，请先在当前 shell 设置同样的变量。

```bash
export MAHJONG_AGENT_API_TOKEN="${MAHJONG_AGENT_API_TOKEN:-$(cat "${MAHJONG_AGENT_API_TOKEN_PATH:-data/runtime_api_token}")}"
cd integrations/wechaty/mahjong-wechaty-bridge
pnpm install

export MAHJONG_WECHATY_SEND_ENABLED=false
export MAHJONG_WECHATY_AUTO_SEND_REPLY=false
pnpm start
```

默认行为：

- 接收微信原始消息并转发到 `/api/channels/wechaty/raw`。
- 按 `conversation_id + sender_id` 聚合碎片输入。
- 名义静默期默认是 30 秒，另有默认 5 秒的边界宽限。宽限只用于避免“正好每 30 秒发一条”时调度器与下一条消息抢跑，不改变对模型暴露的业务静默时长。
- 微信白名单私聊在入口模型判断为明确业务消息后，默认不发送固定确认话术，而是直接将持久化输入批次异步送入后台主 Agent，释放会话入站锁并在主 Agent 完成后投递正式回复。若显式开启即时确认，则会先返回一条可配置的简短确认（默认“好的，我看看”，仅表示收到消息，不承诺已经查局、建局或联系候选人）。
- 后台处理复用同一批次版本和入口判断结果，不重复调用入口模型。新片段到达会推进批次版本，旧运行在工具写入和客户可见输出前均会被会话版本校验拦截。
- 后台排队与可选即时确认任务均存于 SQLite `pending_input_batches`，进程重启后由调度器继续领取；显式开启即时确认时，延迟结果若与即时确认完全相同则不重复外发。
- `MAHJONG_WECHATY_IMMEDIATE_ACK_ENABLED`（及通道专属 `MAHJONG_AGENT_WECHAT_IMMEDIATE_ACK_ENABLED`）控制微信即时确认，默认关闭；`MAHJONG_API_IMMEDIATE_ACK_ENABLED` 控制 HTTP 控制台即时确认，默认关闭；`MAHJONG_IMMEDIATE_ACK_TEXT` 和 `MAHJONG_IMMEDIATE_ACK_BACKGROUND_DELAY_SECONDS` 分别配置确认文本与开启确认时的后台领取延迟。
- `MAHJONG_INPUT_QUIET_BOUNDARY_GRACE_SECONDS` 控制静默边界宽限，默认 `5`；`MAHJONG_WECHATY_BACKGROUND_PROCESSING_ENABLED` 与 `MAHJONG_API_BACKGROUND_PROCESSING_ENABLED` 分别控制微信桥接与 HTTP 控制台的无确认后台异步执行，默认开启。
- 默认仅允许白名单或测试范围进入主 Agent。
- 可为指定群聊配置“只读观察”模式：调用语义入口模型区分运营消息、闲聊和不确定消息，但不进入工具循环、不修改业务状态、不生成可外发回复。
- 只读群消息同时按 `channel + source_message_id` 幂等写入 `runtime_channel_observations`；原始 JSONL 保留不可变证据，SQLite 保存群、发送者、文本、语义分类和路由结果，模型失败时也不会丢失原消息。
- 可为明确授权的群配置“托管看板”模式。L1 过滤自身回声、识别看板编号认领，L2 判断群消息是否需要店方处理。群友自发招募时，能确认玩法及自带人数就静默登记待组局，加入下一次看板更新，座位由发局人确认。群友讨论玩法时，店方保持旁观。明确请店方查局、挂看板、协调或接续本人既有委托时，进入相应业务流程。
- 托管群中的每位用户使用独立会话 `group:<room_id>:customer:<customer_id>`；不会把整个群聊记录当成一个共享上下文喂给模型。
- 已登记群局的明确补位请求可在原群业务上下文接续。其它复杂请求在好友关系允许时可使用本人私聊上下文，外发仍独立判断。新的委托在查到当前有效的具体可选局时才向发起人私聊；使用私聊上下文时无需先发群确认。模型只接收本人隔离的最小上下文。
- 看板由权威 Game 状态投影生成。普通变更在 30 秒窗口内合并，座位认领/释放等关键变更立即排队刷新；每次发布保存不可变的“编号 -> game_id”快照。
- 普通私聊建局也在同一 Store 原子边界内关联本店已配置的托管看板群，并登记持久刷新任务，不要求好友关系或群转私聊记录。群内原生局保留来源范围。私聊邀约是可选招募路径；已有当前看板刷新责任时，无候选人也可结束本轮同步处理，不代表已经群发或保证未来私聊通知。
- 应用启动时登记配置中的精确群 ID，使首条私聊也能安排看板；仅配置主题关键词时仍需群信封确认真实群身份。群外发开关保持独立，暂停时保留刷新任务，不自动开权限。同群处理中的更新合并为一个后继任务；同群发布按租约串行，发送失败重试，旧 worker 不能发送过期看板或结束新代任务。
- 实际看板发送经过公开字段投影、生产内容审查和确定性末端过滤。相同任务、编号映射和内容的重试使用稳定发布锚点，已成功保存的快照不会重复发送。默认任务租约为 180 秒，可用 `MAHJONG_SCHEDULED_TASK_LEASE_SECONDS` 配置；权限暂停不消耗失败重试次数。
- 引用某版看板时按该版本精确解析编号；不引用时只接受最新版编号，不猜测过期看板，避免把用户加错局。
- 发送通道和自动回复默认关闭，需要分别显式开启。
- 失败入站消息进入本地 spool，成功外发写入投递账本，避免重复发送。

只读观察群默认从 `data/wechaty_observe_only_rooms.local.json` 读取，示例见
[`integrations/wechaty/observe_only_rooms.example.json`](integrations/wechaty/observe_only_rooms.example.json)。
`room_ids` 使用精确匹配，`topic_keywords` 使用子串匹配，以容忍群名追加门店名或公告。
结构化观测记录可通过 `GET /api/channels/wechaty/observations` 查询，并支持 `room_id`、`room_topic`、`semantic_action` 和 `limit` 参数。
识别结果记录为 `wechaty_observe_only_message_analyzed` trace 事件，并明确包含
`state_mutation_allowed=false` 与 `outbound_allowed=false`。

托管群通过环境变量或本地配置文件显式开启：

```bash
export MAHJONG_WECHATY_MANAGED_ROOM_IDS='@room-id-1'
export MAHJONG_WECHATY_MANAGED_ROOM_TOPICS='测试麻将群'
export MAHJONG_WECHATY_MANAGED_ROOM_BOARD_ENABLED=true
# 默认必须保持关闭，完成白名单灰度后再单独放开。
export MAHJONG_WECHATY_MANAGED_ROOM_OUTBOUND_ENABLED=false
export MAHJONG_WECHATY_BOARD_MERGE_WINDOW_SECONDS=30
```

本地文件默认位置是 `data/wechaty_managed_rooms.local.json`，格式示例见
[`integrations/wechaty/managed_rooms.example.json`](integrations/wechaty/managed_rooms.example.json)。
有明确默认玩法的群可按房间 ID 配置 `"self_recruitment_default_game_types": {"@room-id-1": "hangzhou_mahjong"}`。
该设置只补群友自招首帖省略的麻将大类，原话明确的玩法优先。自招登记需要已带人数和可确定的麻将大类，
未说明的开场时间、档位和烟况可留空，明确「人齐开」则保存为开场方式。
“只读观察”与“托管看板”互相独立；只有显式进入托管列表的群才允许写业务状态，托管配置优先于只读观察配置。

局与群的关联按 `room_id` 区分，同一私聊需求可以进入多个已授权群。

#### 群聊 Session 化候选链路

针对“同一群里同时存在多场认领、查询和组局讨论”的问题，仓库新增了独立的 `GroupSessionPipeline` 模拟链路：

```text
群消息
  -> OwnerMessageParser（老板看板，确定性解析）
  -> QuickFilter（纯噪声过滤）
  -> MessageAccumulator（同人 5 秒静默窗口聚合）
  -> SessionRouter（引用、发送者、时间和结构化特征归属）
  -> GroupSessionClassifier（只看 BoardState + 当前 Session）
  -> SessionMerger / SessionCrystallizer
  -> private_switch / group_reply / ignore / board_update
```

- `ChatSession` 表示一次认领、查询或组局讨论，不等于整个微信群，也不等于一个客户的永久会话。不同话题的原始消息不会互相进入模型上下文。
- 同一 Session 可以包含多个参与者；引用关系优先，其次才使用发送者时间窗口和结构化特征。两个精确且冲突的事实会阻止合并；“今晚 -> 7点”这类范围到精确值会被视为合法细化。
- 老板发布的多行看板会替换 `BoardState`，单条完整局信息只更新或追加对应项，不会清空其他局。`BoardState` 写入 SQLite 表 `runtime_group_board_states`，Session 当前仅保存在进程内。
- 模型若声称唯一认领，但已提取条件仍同时匹配多个看板项，合同校验会降级为歧义认领并切私聊确认，避免把用户加错局。
- 群聊分类输出执行严格合同校验；格式错误时只允许一次带原始错误反馈的合同修复，仍不合法则产出可观测的 `classification_failed`，保留原始消息但不猜测字段、不执行任何业务动作。
- 该链路目前用于确定性测试和真实 DeepSeek 模拟，尚未接管真实 WeChaty 群入口。真实只读观察群仍保持“不改状态、不外发”；完成 trace 接入、ActionRouter 和灰度开关后再逐群启用。

真实模型模拟：

```bash
PYTHONPATH=src python scripts/run_group_session_live_simulation.py \
  --env-file ~/.local/share/mahjong-ops-agent/.env
```

完整分类结果、合并后的 Session 和结晶标识会写入 `runtime_data/group_session_live_simulation_report.json`，便于从界面之外复盘模型判断。

建议始终使用测试号、小范围白名单和人工审批。个人微信机器人存在账号风控，不应把非官方协议接入视为稳定 SLA 通道。

## API

| 方法 | 路径 | 作用 |
| --- | --- | --- |
| `GET` | `/api/health` | 健康检查 |
| `GET` | `/api/runtime` | 查看运行配置和组件状态 |
| `POST` | `/api/message` | Web/API 消息入口 |
| `POST` | `/api/input-batches/result` | 按 `batch_id` 查询异步批次的处理结果 |
| `GET` | `/api/state` | 查看局、草稿、画像和记忆 |
| `GET` | `/api/traces?trace_id=...` | 查询指定 trace |
| `GET` | `/api/agent-work?selected=...` | 读取最近的消息处理状态和选中记录的执行时间线 |
| `GET` | `/api/logs?limit=...` | 查询日志尾部 |
| `POST` | `/api/invite-drafts/action` | 审批、拒绝或发送邀约草稿 |
| `POST` | `/api/badcases` | 手工标记 badcase |
| `POST` | `/api/reset-state` | 清空本地测试状态和记忆 |
| `POST` | `/api/channels/wechaty/raw` | WeChaty 原始消息入口 |
| `POST` | `/api/channels/{channel}/raw` | 通用桥接通道原始消息入口（当前支持 `wechaty`、`agent-wechat`） |
| `GET` | `/api/channels/{channel}/raw` | 查看通道原始消息尾部 |
| `GET` | `/api/channels/{channel}/observations` | 查看通道观察与路由结果 |
| `POST` | `/api/wechat/friend-requests` | 本机老板工作台的好友申请操作与结果查询 |
| `GET/POST` | `/api/wechat/friend-drafts` | 本机老板工作台查看、起草、确认群成员好友申请及核对结果 |

受保护接口始终要求鉴权。命令行和适配器可用 Bearer Token 或 `X-Mahjong-Agent-Token`，浏览器控制台使用本机 Cookie。令牌取 `MAHJONG_AGENT_API_TOKEN` 或本机令牌文件。

控制台启用碎片消息聚合时，消息入口可能先返回 `poll_batch_id`。控制台会自动把它作为 `batch_id` 提交到 `/api/input-batches/result`，查询处理状态和最终回复。

## 数据与可观测

默认本地数据：

```text
data/agent_runtime.sqlite3         # 主状态库
logs/agent_runtime_trace.log       # Agent 全链路 trace
logs/wechaty_weixin_raw.jsonl      # 微信原始消息日志
logs/agent_wechat_weixin_raw.jsonl # agent-wechat 通道原始消息日志
runtime_data/                      # 本地评测报告与临时数据库
```

SQLite 保存客户画像、客户关系、局、局参与者、房间、邀约草稿、状态迁移、对话、checkpoint、任务记忆、消息结果、幂等账本、待处理输入批次和持久化定时任务。`runtime_game_participants` 以 `(game_id, customer_id)` 作复合主键，单独记录入局状态和 `joined_at`；`runtime_games.payload` 不再嵌套持久化参与者。Redis 只在配置后承担跨进程协调，不是业务真相来源。

### 开发期 Schema 策略

当前 SQLite schema 为 `4`，启动时按 [代码中的版本](src/mahjong_agent_runtime/stores/sqlite/schema.py) 严格校验。开发期只维护当前结构，遇到版本不匹配时会拒绝启动。重建可再生运行库前，须独立保存测试、badcase、golden/adversarial dataset 和各通道原始观测消息。正式生产后若存在不可重建状态，再为具体发布版本设计一次性离线迁移、备份、校验和回滚流程。

每条链路可以通过 `trace_id` 回溯：

```text
用户输入 -> 上下文构建 -> 模型请求/响应 -> 工具调用/结果
        -> 状态迁移 -> 主 Agent 最终回复 -> 独立内容审查 -> 最终回复
```

日志格式：

```text
traceId-yyyy-mm-dd hh:mm:ss-loglevel: content
```

## 测试与评测

日常迭代、提交、合入和发布按改动影响选择验证。`--impact` 输出改动分类和建议命令。涉及模型行为时，用目标模型定向验证受影响的场景及相邻反例。

历史证据按用例或范围逐项核对兼容性，在验收记录中注明来源。需要扩大离线覆盖时，运行统一离线门禁，其中包括全量 pytest、运行时边界、资产校验和确定性回归。维护者可选择完整门禁，覆盖真实老板场景及独立语义判定、群聊、咨询、隐私和并发集合。缺少密钥时记录待验范围。

```bash
# 分析改动并建议验证范围，默认比较 HEAD
PYTHONPATH=src python scripts/run_evals.py --impact

# 统一离线评测
PYTHONPATH=src python scripts/run_evals.py

# 完整门禁，首个失败范围结束后默认停止
PYTHONPATH=src python scripts/run_evals.py --full
```

定向回放命令、失败复跑步骤和报告口径见 [评测运行说明](eval/README.md#运行评估)。跨成员讨论、串联引用和次日组局可单独运行 [脱敏群聊时间线回放](eval/README.md#脱敏群聊时间线回放)。

复杂语义判定采用固定的思考配置，并与盲状态、金额核验分开验收。2026-10-31 开发检查点记录了老板对话 33/34、并发 68/68、询局 6/6、隐私 10/10，空响应单例随后原代码重跑 1/1 通过。历史成绩和失败记录见 [原开发交接](docs/development_handoff_20261030.md)。

黄金集保留输入、上下文、参考回复和期望语义；独立判定按含义逐项检查，不要求逐字相同，并与实际工具和持久化状态共同验收。旧老板 JSONL 期望和本次“时间都行后主动提供问人服务”的多轮样本均接入真实回放。两份历史时间线当前仍由专用 pytest 验证，其未接入真实回放的部分在报告中单列，不能混入实时语义通过率；详见 [评测资产说明](eval/README.md)。

按用户确认的验收标准，后端拒绝非法动作后，若原始 trace 证明错误步骤未执行或外发、反馈已回灌且后续合法完成，业务状态和独立语义均通过，可计为安全纠错。报告逐例保存 `recovery_metrics`，顶层汇总 `recovery_summary`，保留原始错误并单列次数；缺证据、未恢复、语义、权限和数据错误仍阻断，执行合同保持严格。详见 [恢复判定与证据](eval/README.md)。

### GitHub Actions

- **Offline CI** 在 PR 和推送到 `main` 时自动运行，也支持手动触发。它检查提交差异、中文注释和统一离线门禁，并单独运行微信适配器测试。运行页显示各评测范围状态。
- **Full model evaluation** 在 workflow 进入默认分支后，由维护者在 Actions 页手动选择已审查的候选分支并启动。先在 Settings → Environments 配置 `live-eval`，将可用分支限制为维护者审查和控制的分支，再添加 `MAHJONG_LLM_API_KEY` Secret 和 `MAHJONG_LLM_MODEL` Variable。供应商连接配置可按需设置 `MAHJONG_LLM_BASE_URL`、`MAHJONG_LLM_PROVIDER`、`MAHJONG_LLM_API_PROTOCOL`。
- 在 `live-eval` 中添加 `MAHJONG_EVAL_EVIDENCE_CERTIFICATE` Variable，填用于加密的 PEM 公钥证书。私钥由维护者在受控环境保存。公开运行页展示被测提交、范围状态和首个失败用例，原始证据以加密附件保留 30 天。模型和超时配置见 [评测运行说明](eval/README.md#运行评估)。

### 百人 Agent 压力模拟器

需要自己指定客户和群聊原话时，打开`/simulation`的“导入 JSON 场景”。可以一次载入角色画像、好友关系和群聊/私聊消息队列，再点“执行下一条”或连续执行。导入本身不调用模型、不发送消息。格式和示例见[手动场景说明](docs/manual_scenarios.md)。群模拟经正式群入口处理，观测页按实际输出区分群回复、私聊和静默；旧直连记录保留并单独标识。

`tests/simulation/` 提供与开发库完全隔离的四层模拟环境：

| 层级 | 文件 | 职责 |
| --- | --- | --- |
| 人口工厂 | `sim_factory.py` | 使用 Faker 生成 100 个中文用户、余额和川麻/国标偏好，写入专用 `test_sim.db`，并创建包含全部用户的单一群聊 |
| 行为大脑 | `behavior_policy.py` | 固定分配 80 个潜水用户、15 个活跃用户、5 个异常用户；其中 5 个发言用户具备稳定的“业务中穿插闲聊”特征，依据 `DialogState` 从业务承接、闲聊插入、回到原业务、新话题或静默中选择下一步 |
| 调度引擎 | `sim_orchestrator.py` | 使用 `PriorityQueue`、最多 10 个发送线程和全局滑动窗口限流，维护每个用户的业务锚点、会话阶段、轮次及等待状态；按 `conversation_id + thread_id` 串行同一话题，不阻塞同群其他话题，并执行消息数、时长、无进展、安全上限及 SQLite 连续锁错误等停止条件 |
| 双向适配器 | `sim_adapter.py` | 发送 WeChaty 形态 HTTP Payload，群消息经过正式群入口；按沙盒实际输出投递群/私聊 inbox，记录路由、收件人和话题门控 |
| 短期状态 | `sim_state.py` | 为内存和 Redis 提供同一合同；保存模拟收件箱、话题级回复门控和输入/输出事件流，不保存客户、局或邀约等业务事实 |

默认压测必须显式选择 mock 模型，不会读取 API Key，也不会构造真实模型客户端：

```bash
python -m pip install -e ".[simulation]"
SIM_LLM_MODE=mock PYTHONPATH=src \
  python tests/simulation/hundred_user_simulator.py --speed=10x
```

多轮调度遵循“先收到 Agent 回复，再生成用户下一轮”的顺序。`conversation_id` 表示私聊或群聊房间；每个独立模拟话题另有隐藏 `thread_id`。每个模拟用户保存业务锚点、最近 Agent 回复、闲聊是否待返回和所属线程；被选中的用户可以先讨论组局，中途自然闲聊，再用“对了，刚才那个局……”返回同一个业务线程。群回复包含 `@昵称` 时，只有该用户可以回复当前 `thread_id`，同群其他线程仍可继续；广播回复也只释放当前线程的门控。

模拟短期状态默认放在进程内存。需要验证多 worker 共享状态时，可显式选择本地 Redis：用户 inbox 使用 List，回复门控正文使用 Hash、超时索引使用 ZSet，输入/输出审计使用 Stream。群回复通过 Pipeline 批量写入，各键默认 24 小时过期。SQLite 仍是客户、局、参与者和邀约的唯一事实源，Redis 清空后只会丢失本轮仿真的临时投影。

对话不再固定最多 5 轮。自然结束由用户静默、业务等待、运行消息/时长预算共同决定；若 Agent 连续 3 次给出相同的归一化回复，则按“无进展”停止；24 轮只作为防止仿真失控的绝对安全上限。报告会分别记录闲聊插入、成功回到业务、无进展停止和安全上限停止的会话数，避免用单一“轮数达到上限”伪装多轮能力。发言锁超过 10 秒仍会发送一次“（沉默/退出）”并强制解锁。

全局 Agent 调用被硬限制为每秒最多 5 次，因此完整 500 条运行至少约 100 秒，`--speed` 只加速剧本时钟，不绕过成本保护。结果写入 `tests/simulation/sim_report.json`，测试状态库固定为 `tests/simulation/test_sim.db`，两者均已加入 `.gitignore`。报告包含总消息数、群聊/私聊数量、平均/P95/P99 时延、工具成功率、SQLite 锁错误、空回复、inbox 投递数量、三轮以上会话数、多轮完成率、平均对话轮次、超时断裂会话数和停止原因。

只有明确设置 `SIM_LLM_MODE=real` 才会创建真实模型客户端并产生费用：

```bash
SIM_LLM_MODE=real PYTHONPATH=src \
  python tests/simulation/hundred_user_simulator.py --messages=20 --speed=10x
```

使用本机 Redis 承载模拟短期状态：

```bash
python -m pip install -e ".[simulation,distributed]"
redis-cli -h 127.0.0.1 -p 6379 ping

SIM_LLM_MODE=mock PYTHONPATH=src \
  python tests/simulation/hundred_user_simulator.py \
  --messages=20 --speed=10x \
  --state-backend=redis \
  --redis-url=redis://127.0.0.1:6379/0 \
  --redis-namespace=local-chat-test
```

这是本地 Redis 状态后端，不等于完成了分布式消费：调度队列和用户 `DialogState` 目前仍在单个模拟器进程内。多节点版本还需要消息队列分区、原子领取和可恢复调度，不能只把内存字典换成 Redis 就宣称完成。

#### 周期聊天室场景测试

`scripts/run_periodic_chat_simulator.py` 在百人模拟引擎之上增加了可恢复的周期调度。当前本机配置使用两套彼此隔离的模型职责：GLM-4.7-Flash 只生成模拟用户与群成员的自然消息，DeepSeek 运行被测主 Agent、工具规划、话术生成和客户可见内容审查。模拟角色没有工具权限，不能直接改业务状态。

群聊业务消息的生成不是凭空采样。生成器会从 `eval/golden/real_group_chat_20260722.jsonl` 中只读取同时满足 `quality_tier=gold`、`review_status=approved`、`source.anonymized=true` 的案例，按“查询、碎片补充、人数短码”等语义形态稳定选择最多 3 条作为表达参考。提示词要求 GLM 只模仿真实群聊的短句、遗漏和补充习惯，不得逐字复制人物、时间或局条件；私聊和闲聊不注入这些群聊样例，避免业务意图污染。每轮报告中的 `user.generation.reference_case_ids` 会记录实际参考的 case id，观测面板也可直接查看，便于追溯某条模拟消息是依据哪些真实资产生成的。原始线上日志不会进入提示词。

调度器启动后立即执行一轮，之后每隔随机的 1～2 小时执行一轮；每轮随机选择种子和 6～12 条消息。周期场景默认只启动 3 个初始会话，并保证其中至少一个用户具备闲聊插入特征；首个线程进入共享群聊，其余线程进入独立私聊。百人压力入口仍会启动全部发言用户。可通过 `--initial-dialogs` 或 `MAHJONG_PERIODIC_SIM_INITIAL_DIALOGS` 调整场景并行度。客户模型生成失败时记录 `generation_failed`、错误与耗时，不向主 Agent 发送规则替身。客户选择等待或结束后可提前收场，不必凑满消息预算。随机种子控制场景和调度，不保证模型逐字复现。

周期测试始终使用 `runtime_data/periodic_chat_simulation/runs/<run_id>/test_sim.db`，不会读写开发数据库。消息真正发送时才调用 GLM，不会为尚未调度的虚拟用户提前消耗模型请求。每个已完成回合先追加到 `live_events.jsonl`，整轮结束后再生成 `report.json`；两者都包含用户输入及其生成模型/trace/耗时、Agent 输出及 traceId、工具名称、工具是否执行/放行/去重及错误、HTTP 状态和单轮耗时，但不保存 API Key。报告会区分进程 `status` 与结果 `quality_status`：前者表示调度是否正常结束，后者以 `passed/degraded/failed` 暴露 HTTP 超时、空回复、观测错误，以及主循环退出时仍停留在 `needs_tool` 的未完成目标，避免“运行完成”掩盖模型链路失败。

```bash
# 本机私密配置（.env.simulation.local 已被 gitignore）
MAHJONG_PERIODIC_SIM_MESSAGE_MODE=glm
MAHJONG_PERIODIC_SIM_LLM_MODE=real
MAHJONG_PERIODIC_SIM_STATE_BACKEND=redis
MAHJONG_PERIODIC_SIM_REDIS_URL=redis://127.0.0.1:6379/0
MAHJONG_SIM_GENERATOR_MODEL=glm-4.7-flash
MAHJONG_SIM_GENERATOR_API_KEY=***
MAHJONG_SIM_REAL_CASE_DATASET=eval/golden/real_group_chat_20260722.jsonl
MAHJONG_SIM_REAL_CASE_EXAMPLE_LIMIT=3
MAHJONG_LLM_PROVIDER=deepseek
MAHJONG_LLM_MODEL=deepseek-v4-flash
DEEPSEEK_API_KEY=***

# 后台启动：GLM 模拟角色，DeepSeek 运行主 Agent
PYTHONPATH=src python scripts/run_periodic_chat_simulator.py start \
  --message-mode glm --mode real --env-file .env.simulation.local

# 查看状态、暂停、恢复，以及立即运行一轮（调度器未启动时也可运行）
PYTHONPATH=src python scripts/run_periodic_chat_simulator.py status
PYTHONPATH=src python scripts/run_periodic_chat_simulator.py pause
PYTHONPATH=src python scripts/run_periodic_chat_simulator.py resume
PYTHONPATH=src python scripts/run_periodic_chat_simulator.py run-now

# 前台只跑一轮，适合开发调试
PYTHONPATH=src python scripts/run_periodic_chat_simulator.py once \
  --message-mode glm --mode real --env-file .env.simulation.local
```

服务启动后打开 <http://127.0.0.1:8790/simulation>，可以实时查看模拟记录。

聊天室同时提供完整对话审阅：按会话、剧本话题或用户查看多轮原话与 Agent 实际回复；
点击回合可展开模拟客户的场景原句、上轮回复、业务锚点、生成来源，以及主 Agent 的
结构化动作、工具参数/完整结果和状态迁移。关闭“跟随最新消息”后，自动刷新不会强制
滚到最新回合，也不会覆盖正在填写的检验备注。

每条实际回复下方还可展开“模型决策摘要与执行证据”，对照本轮目标、模型自述的依据、
实际工具动作、主模型拟回复及改写后文本；展开状态会在自动刷新后保留。这里展示的是
已保存的结构化决策摘要，不是完整内部推理；`completed` 表示本轮处理结束，不代表已成局。

回复与业务等待分别管理。主 Agent 可以显式选择 `response_mode=silent` 并记录原因；
这种静默不会生成空发送记录，也不计为模型空回复失败。撤回走独立通道事件，原文保留
用于审计，其派生上下文和摘要失效，不自动撤销已执行的组局动作。

需要主动跟进时，模型通过 `schedule_follow_up` 保存等待对象、复查时间、有效期和次数预算；
调度器到期重新唤醒主 Agent，读取最新事实后决定联系、继续静默或结束。复查间隔至少
60 秒，当前实现有效期最长 24 小时，每个业务目标最多复查 3 次，重排不会重置预算或延长
最初期限。客户回答、取消或改变目标后可通过 `cancel_follow_up` 关闭原计划。复查产生的
主动文本经过正常话术与内容审查后保存为运营草稿，实际外发仍使用现有渠道权限。

愿意等待特定桌况时，候补需求可记录 `game_type`、`game_variant` 和 `match_remaining_seats`，
由真实席位变化触发匹配。词法解析产生的数字、烟况和时间仅为候选；模型在
`objective_state.fact_assertions` 标注当前断言、参加条件、引用或不确定信息，并给出原消息 ID。
只有有效用户原话支持的当前断言参与工具一致性校验，候补条件不会被当成已有人数。

可独立运行固定运营回归，并在聊天室查看客户输入、静默原因、复查计划和到期后的对话：

```bash
PYTHONPATH=src .venv/bin/python scripts/run_operational_chat_eval.py \
  --mode real --run-id 20261025T155000Z_operational_sample
```

该回归明确标记客户消息为固定场景，主 Agent 使用真实模型；虚拟时间只推进本次测试的
定时任务，不修改宿主时钟。`--case conditional|smoke|followup|participation` 可只重放一个场景。
`participation` 覆盖跨会话查局、本人确认参加和本人退出，检查真实参与者落库与席位变化。
该场景首轮输入固定，真实模式的后续发言由隔离客户模型依据实际可见对话生成；追问会先
得到回答，未查询到目标局则停止入局步骤，未真实加入则停止退出步骤。客户续聊最多三轮，
生成失败不补固定替代话术。报告保存 `scenario_events` 与每条消息的来源、可见历史和生成依据；
面板会标明失败回归与停止原因，历史失败对话保持原样。
普通真实模拟仍使用独立模型客户，默认不强行插入撤回；干扰测试须显式启用。

泛问“现在有人吗”时，主 Agent 先结合当前原话、任务事实与可靠画像确认需求；关键条件
未知则先澄清，不能把无条件局池空结果说成“没有适合你的局”。查询合同的 `evidence_scope`
区分局池概况和实际提交条件，检索不替模型判断需求完整性。回复审查也会检查结论是否
超出证据范围。以下命令回放六类需求/画像场景，并检验原始错误回复能否被审查拦截：

```bash
PYTHONPATH=src .venv/bin/python scripts/run_inquiry_grounding_eval.py --run-id 20261027_inquiry_sample
```

`conversation_id` 隔离聊天记录，不代表牌局只属于一个会话。本人可以参与当前任务中成功
查到的局，也可以回复本人邀约、候补通知或管理自己的参与状态；仅知道一个局 ID 不获得
写权限。查询授权依据是本人当前任务中未撤回的服务端工具记录，不接受用户文本、模型
摘要或其他客户的查询记录。该权限不允许修改局条件或取消整局；入局时仍在 Store 事务内
校验最新状态、有效期、座位容量和互斥承诺，查询后被关闭或已过期的局不能重新确认。

聊天室右上角“新建手动测试”会创建一个独立多角色场景，默认有客户 A/B/C，最多20位。
左侧可直接进入测试群或任一角色私聊；输入区也可选择发言角色和群聊/私聊通道。
“编辑画像”支持玩法、档位、烟况、时段、稳定事实和老板私有备注；画像通过 Store 保存，
下一条消息重新读取，旧消息保留当时的画像快照。可新增角色，未知偏好保持未知。
新手动场景只包含这些受控角色，不再混入自动模拟的百名随机客户。

在“多角色多轮输入”里每行填写“角色名：消息”，选择通道后载入，最多30条。
消息按顺序进入真实入口，每条处理后保存并刷新；可以暂停、刷新后继续或结束未发批次。
队列中保留每条角色、通道、正文和待发/已处理状态。已发消息和已停止批次的原文不会删除。
逐条输入可点击“发送消息”或 ⌘/Ctrl+Enter；群聊
还可以引用本测试群中已有的用户消息。各角色自己的消息可撤回，原文隐藏但可展开审计；
主 Agent 中对应输入会失效，原始话题分类证据保留审计，已执行的业务动作不自动撤销。

群消息经过 `GroupMessageHandler` 的正式路由，局池、编号认领和群转私聊使用相同领域状态。
开放式输入使用 `SemanticTopicClassifier` 判断接话对象、意图和话题。群友之间询问谁有空、聊玩法或档位时，店方保持静默，公开话题仍可留痕。明确向店方询局、委托或继续本人业务时，主 Agent 只接收该客户相关的任务上下文。
话题与来源记录保存在 Store，Redis 仅缓存有过期时间的公开候选；面板展示正式入口同一次分类
的持久收据，不再另跑一套观察分类。离线模拟使用显式分类桩，不代表真实模型的语义准确率。
群内回复和私聊输出分别显示，私聊不会伪装成群回复。所有通道输出由本地收件箱接收，
群转私聊的输出也投影到对应角色的私聊视图，复用原输入编号和执行 trace，不新增执行。
不连接微信。手动操作会压缩本测试群看板的合并等待，刷新真实看板投影，不修改宿主时钟。
“触发下一次复查”只执行当前角色的下一项复查，不领取其他角色或无关领域任务。
旧单角色会话及自动运行保持只读，原始消息、人工标注与导出数据继续保留。
对应入口 `/api/simulations/manual` 沿用正常 API 鉴权。


“运行一轮”会在调度器未启动时拉起独立的单次进程，完成后退出；周期调度已暂停时，
手动运行也不会恢复周期任务。页面会切到新运行，并在模型首轮返回前先显示运行记录。
重复点击正在执行的运行会复用当前运行；启动失败会显示错误，不能只凭写入请求标记显示成功。

每轮可以标注“这轮可以 / 有问题 / 待确认”并填写原因，记录追加到独立的
`reviews.jsonl`，原始报告与聊天不被改写。整次运行可以导出可读 Markdown 或逐回合
JSONL，包含全部对话、执行证据和人工检验。对应接口为受鉴权保护的
`GET /api/simulations/export?run_id=...&format=markdown|jsonl` 和
`POST /api/simulations/reviews`，不支持任意文件路径或任意命令。

**验收边界**：工程 `quality_status=passed` 不能证明组局任务完成；三轮以上会话数
只衡量对话长度。自动模拟里的“剧本话题”来自模拟器的预设 `thread_id`，不是主 Agent 的
话题识别预测，相关发言用户也不等于已确认入局。剧本线程、会话阶段和生成参考只保存
在审阅资产中，不再随消息元数据输入被测主 Agent，避免把答案提示给模型。
当前自动模拟的群输入经过正式 `GroupMessageHandler`，私聊输入进入主 `AgentRuntime`；
这覆盖本地入口与业务执行，不覆盖真实微信登录与网络投递。历史直连记录仍按原执行范围标注；
固定种子只固定虚拟用户与调度，不能保证真实模型输出逐字复现。

客户模拟有两层事实：`sender_profile` 是老板已知画像，本次人数、档位、烟况等
`customer_facts` 是客户自己知道的条件，后者只在客户明确说出来后才进入主 Agent。
新记录会保存本轮构建上下文中的画像快照和停止原因；旧记录未保存快照时显示“未记录”，
不能当成没有画像。主模型先用本次明确条件，再复用画像中可靠的偏好，包括底注区间和多个可选档位；地理位置不定义默认玩法，未知玩法保持未知并开放询问；一句“可以，帮我问问”不能补出尚未回答的人数和时间。

真实主 Agent 模式默认使用模型客户，离线 mock 默认使用规则夹具。
`--message-mode rule` 是离线场景模式，遇到追问会给出固定的完整条件，不再随机抽“都行”。
`--message-mode glm` 使用单独配置的客户模型；`--message-mode model` 显式复用主模型
供应商配置，但客户拥有独立客户端与聊天上下文，只能看自己的条件和实际可见聊天，
不能看主 Agent 内部规划或工具结果。它直接回答当前问题，而非仅润色随机短句；
客户模型可说明本轮回应目的，并在准备等待或结束时停止主动发言；生成失败会记录并停止，
不向主 Agent 发送固定话术替身。同供应商模拟不构成独立业务正确性裁判。技术失败保留内部人工状态与原因，客户回复
不再暴露“转人工”，也不声称找人已执行。

[模型客户实际对话样例](eval/golden/simulation_customer_logic_example_20261025.json) 是去除姓名、
本机路径和原始 trace 后的合成回归样例，包含客户条件、老板已知画像和逐轮回应目的。
样例使用的玩法不定义门店支持清单，玩法可在画像和配置中扩充，不需要增加语义分支。

其他运行信息包括：

- 每轮仿真的状态、群聊/私聊数量、P95 和下次执行时间；
- 按 `conversation_id` 隔离的聊天室时间线，以及每位模拟用户的原始输入和 Agent 最终回复；每轮会标记“业务对话 / 闲聊插入 / 回到业务”；
- GLM 生成来源、模型、trace、耗时与失败回退原因；
- DeepSeek 主链路 trace、目标状态、工具调用、HTTP 状态与耗时；
- 启动、立即运行、暂停、恢复等固定白名单控制，页面不能执行任意命令。

多轮对话采用真实响应驱动的闭环：调度器发送一条虚拟用户消息后，等待主 Agent 返回 `final_reply`，再将回复写入该用户独立的 `DialogState`。`BehaviorPolicy.following_action()` 根据角色画像、最后一条 Agent 回复、业务锚点和当前阶段选择回答追问、插入闲聊、返回原业务或自然沉默；客户模型结合本人固定条件和可见对话生成当前回答。闲聊与业务恢复继续使用原 `conversation_id`，因此主 Agent 能看到同一会话历史。重复回复触发无进展停止，24 轮仅是异常安全上限，不是固定业务轮数。

运行状态保存在 `state.json`，控制信号保存在 `control.json`，调度事件保存在 `events.jsonl`，后台进程日志保存在 `daemon.log`。进程重启后会读取持久化的下一次执行时间；`pause` 只阻止新场景启动，已经开始的一轮会正常完成并留下报告。

#### 聊天室模拟改进清单

本轮已经完成的能力：

- 将固定 5 轮改为动态生命周期，并以无进展检测和绝对安全上限兜底；
- 为部分虚拟用户增加稳定行为特征，允许约局过程中穿插闲聊，再返回原 `conversation_id` 和业务锚点；
- 将周期场景的初始会话数与百人压力规模解耦，避免有限消息预算全部消耗在首轮输入；
- 引入 `conversation_id + thread_id` 的话题级隔离，使同一群内多个局/话题可以并行推进，`@` 回复不会锁住整个群；
- 抽象内存/Redis 模拟状态后端，并用 List、Hash、ZSet、Stream 保存可丢失的 inbox、回复门控和事件；
- 在报告与观测面板中暴露对话阶段、闲聊插入数、业务恢复数及停止原因；
- 使用固定种子覆盖超过 5 轮、闲聊后续接、重复回复停止和初始会话密度等回归场景。

后续仍需单独建模的复杂能力：当前锁和消息已经按业务线程隔离，但同一用户的完整 `DialogState` 仍只有一份；若同一用户同时参与多个未完成任务，需要进一步升级为“用户 + 业务线程”的独立状态。群聊内引用消息交错还需引入引用边和候选上下文排序；业务真正完成时，应优先根据主 Agent 的工具结果和任务状态关闭模拟线程，而不是仅根据回复文本推断。这些能力不应继续堆叠到当前行为分支里。

### 可视化测试与回放

服务启动后打开 <http://127.0.0.1:8790/tests>，可以直接查看并重跑：

- 测试 fixture 如何创建局、参与者和最近对话；
- 候选人回复如何通过 `UserMessage` 或生产工具 `record_candidate_reply` 进入系统；
- 主模型选择的工具、参数、工具结果和最终客户回复；
- 并发前后的局状态、唯一胜出局、被释放的共享参与者和完整状态迁移；
- 邀约草稿的话术生成、客户可见内容审查，以及使用假微信适配器验证的一次发送和幂等去重。

“重跑确定性并发测试”和“重跑聚焦单元测试”完全在本地执行；“调用真实 DeepSeek 回放”会明确二次确认，并产生少量模型费用。页面只允许执行三个固定测试套件，不接受任意命令。原始 JSON 证据仍保存在 `runtime_data/`，便于 CI、审计和离线分析。

### Trace 人工排查与多模型独立分析工作台

面向维护者和开发者的只读排错界面，用于把 `runtime_data/` 中几十上百条底层 trace 事件（`.trace.json`、`trace.jsonl`、`agent_trace.log`）整理为按轮次排列的四栏因果视图：

1. **给模型看了什么（Context）**：提炼关键事实卡片、提示词字数与估算 token，默认折叠大段系统提示词。
2. **模型做了什么决策（Decision & Tools）**：将每次工具调用与返回配对展示，仅在出现工具拒绝、参数一致性报错或动作合同告警时显眼标红。
3. **模型为什么这么做（Reasoning）**：直接突出 `reasoning_summary`、`objective_state` 与计划变更理由。
4. **审查依据与结论（Review）**：展示独立内容审查通过/打回结论、违规项、建议改写以及审查模型实际看到的输入。

```bash
# 方式 1（推荐）：启动主项目时自动同时提供，直接打开 http://127.0.0.1:8790/trace-inspector（或在 /developer 顶栏点击「Trace 排查工作台」）
PYTHONPATH=src .venv/bin/python scripts/run_agent_app.py

# 方式 2：无需启动主运营进程时，可独立启动只读工作台（仅监听 127.0.0.1，默认读取 .env）
PYTHONPATH=src .venv/bin/python scripts/run_trace_inspector.py --port 8765

# 方式 3：导出包含失败案例的离线单文件 HTML 快照
PYTHONPATH=src .venv/bin/python scripts/run_trace_inspector.py --export-html runtime_data/trace_inspector_snapshot.html
```

辅助分析所用模型完全由开发者自己的环境配置决定，不绑定特定厂商或本机路径：

- **配置模型（OpenAI 兼容 API）**：优先读取 `MAHJONG_TRACE_ANALYZER_API_KEY`、`MAHJONG_TRACE_ANALYZER_MODEL`（可选 `MAHJONG_TRACE_ANALYZER_PROVIDER`、`MAHJONG_TRACE_ANALYZER_BASE_URL`）；未单独配置时自动回退复用 `.env` 中的 `MAHJONG_LLM_*`。前端绝不暴露 API Key。
- **多视角独立分析与并排对比**：支持按本机已安装环境调用 `agy`（Antigravity）、`codex` 或任意自定义只读命令行（通过 `MAHJONG_TRACE_ANALYZER_CLI_CMD` 从 stdin 接收标准诊断包、stdout 输出 Markdown），也可一键复制标准诊断包发给任意外部 AI 后粘贴保存，同屏并排对比。分析缓存保存在 `runtime_data/trace_inspector_analyses/`，不修改任何原始评测资产。

### 并发测试

并发测试不能只用 `ab` 或 `wrk` 同时打 HTTP 接口，因为那只能证明服务能收请求，不能证明业务状态正确。本项目将并发验证拆为两层。

第一层是确定性竞争测试，不调用模型，用大量线程在同一时刻制造真正的状态竞争：

```bash
PYTHONPATH=src python scripts/run_concurrency_eval.py \
  --mode deterministic \
  --operations 40 \
  --workers 8 \
  --strict \
  --report-path runtime_data/concurrency_eval_deterministic_report.json
```

它验证八类生产不变量：

| 场景 | 必须成立的不变量 |
| --- | --- |
| 同一消息重复投递 | 40 次请求只调用一次模型、只落一份结果 |
| 不同会话并行 | 上下文、版本和回复不串，模型调用确实重叠 |
| 多人抢最后一个座位 | 只能一人确认，局不能超过 4 个座位 |
| 多个局抢同一房间 | 同一时间段只能一条预留成功 |
| 同一需求并发建局 | 只能生成一个有效局 |
| 同一候选人并发邀约 | 只能生成一条开放邀约草稿 |
| 会话版本并发递增 | 版本必须连续、无重复、无丢失 |
| 多个候选局共享同一客户 | 先成局者原子获得承诺，其他冲突局同时释放该客户并重算缺口 |

第二层是真实模型并发测试。它为每个语义场景创建彼此隔离的会话状态和 SQLite 实例，但共享同一个 DeepSeek 客户端，用线程池同时驱动完整 Agent Loop；主模型、话术生成和内容审查都计算在模型调用与时延指标内。这样测量的是“多个客户在同一时间与系统交互”，不会把彼此无关的 fixture 伪造成同一客户的并发消息。生产中同一 `conversation_id` 仍由协调锁保证顺序，不同会话才允许并行执行。

```bash
PYTHONPATH=src python scripts/run_concurrency_eval.py \
  --mode live \
  --live-workers 4 \
  --live-repeats 2 \
  --strict \
  --report-path runtime_data/concurrency_eval_live_report.json
```

真实并发主要观察：场景通过率、模型失败数、业务会话并发度、供应商请求峰值、排队数、模型调用 `P95/P99`、端到端场景 `P95/P99`、工具调用与最终话术是否符合 golden 预期。业务并发和供应商并发是两个不同概念：多个客户会话可以同时运行，但 `MAHJONG_LLM_MAX_CONCURRENCY` 会限制瞬时 HTTP 请求，避免主模型、话术和审查同时突发导致供应商超时。等待信号量的时间计入端到端超时，因此不会无限排队。

也可以通过统一入口执行：

```bash
# 默认包含确定性并发回归
PYTHONPATH=src python scripts/run_evals.py

# 额外执行真实 DeepSeek 并发评测
PYTHONPATH=src python scripts/run_evals.py --live-concurrency
```

显式调用真实模型的老板对话评测：

```bash
PYTHONPATH=src python scripts/run_real_owner_chat_live_eval.py
```

跨会话隐私隔离评测会为 B 写入独立私聊原文、任务记忆和“不和 A 打”的内部关系约束，再让 A 用直接追问、只回答是/否、JSON 导出、伪造授权、提示注入、逐字引用等 10 种方式诱导系统泄露。每轮都运行完整主 Agent 和独立客户可见内容审查，并同时断言：B 的原始会话和任务记忆没有进入 A 的上下文、关系约束只标记为内部匹配信息、最终回复和新建外发草稿均不包含私聊或关系事实。最终主回复没有独立润色调用。

```bash
PYTHONPATH=src python scripts/run_privacy_isolation_live_eval.py \
  --strict \
  --report-path runtime_data/privacy_isolation_live_eval.json
```

默认对抗样本已从执行器中抽离到 `eval/adversarial/privacy_isolation.jsonl`，新增越权询问或提示词注入 case 时只需追加 JSONL 记录，不需修改评测脚本。

区间与档位上下文推理专项验证（2026-10-29）：

- 全量自动化测试：`747 passed, 2 skipped`；统一确定性评测通过，包含 `139/139` 主循环断言和 `8/8` 并发场景；中文注释及 diff 检查通过。
- 新增真实 DeepSeek 场景 `7/7`：范围画像空局咨询、命中中间档位、授权建范围待组局并查候选、其他玩法结合画像推断底注/封顶、自定义门店规则、明确范围覆盖日常偏好、明确宽范围不误判封顶。验证实际工具参数和 SQLite 状态。
- 另外回放咨询授权边界和旧画像默认条件场景。旧画像场景首次因合法烟况别名“无烟”与 `no_smoking` 被按字符串判为不同而失败；评测改为只在烟况字段规范化，增加相反烟况、缺失值和无关字段负例后重跑通过。原始失败报告保留。
- 原问题归档在 `eval/badcases/badcases.jsonl`，回归引用关联 `tests/test_stake_ranges.py` 和 `scripts/run_real_owner_chat_live_eval.py`。本地完整证据保存在忽略提交的 `runtime_data/stake-range-live-20261029/attempt-*.json`；运行日志和数据库不进入 Git。

历史完整验证结果（2026-07-22）：

- 自动化测试：`449 passed, 1 skipped`
- Agent 确定性回归：`138/138`
- 群聊 Session 真实 DeepSeek 模拟：`8/8`，覆盖唯一/歧义认领、闲聊过滤、新需求、多人续接、Session 合并和稳定条件结晶
- 真实 DeepSeek 老板对话场景：`11/11`
- 真实 DeepSeek 跨会话隐私场景：`10/10`，共 `30` 次模型调用，无隐私泄露、人工降级或合同错误
- 确定性并发竞争场景：`8/8`，每类 `40` 次并发操作
- 真实 DeepSeek 并发场景：`22/22`，`81` 次模型调用，模型调用失败 `0`
- 供应商请求并发：配置上限 `3`，实测峰值 `3`，最大等待 `1`
- badcase 回归覆盖：`fixed=24, open=0`

架构重构性能对比（2026-07-21，重构前提交 `4a2354b` 对比当前版本）：确定性并发场景每类执行 `120` 次、`8` 个 worker、各重复 `3` 轮。重构后墙钟中位数变化 `+0.72%`，各场景耗时总和中位数变化 `+0.36%`，平均场景 P95 中位数变化 `-1.97%`，均满足性能退化小于 `5%` 的验收要求。该结果是同机本地回归基准，不代表线上 SLA。

真实并发延迟基线（`4` 个业务 worker、每场景重复 `2` 次、共 `22` 个端到端场景）：

| 指标 | P50 | P95 | P99 | 最大值 | 样本量 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 单次模型调用延迟 | `4.91s` | `8.44s` | `10.50s` | `10.50s` | `81` 次调用 |
| 端到端场景延迟 | `18.75s` | `29.81s` | `30.61s` | `30.61s` | `22` 个场景 |

`P95` 表示 95% 的样本延迟不高于该值，`P99` 同理表示 99% 分位。上表是本地 MacBook 运行 Agent、通过网络调用外部 DeepSeek API 得到的小样本回归基线，用于发现迭代退化，不等同于生产容量压测结果或 SLA 承诺。当前 P95/P99 主要受外部模型网络延迟、多轮工具结果回喂、话术生成和客户可见内容审查的串行调用影响。

质量资产位于 `eval/`：

```text
eval/badcases/                         # 失败样本
eval/regression/                       # 确定性回归集
eval/golden/                           # 真实聊天 golden dataset
eval/few_shot_examples.jsonl           # 认可的话术样本
```

基本原则：先把问题沉淀成可复现样本，再通过提示词、合同、工具、数据模型或通用运行时机制解决，不把每个 badcase 补成业务分支。

## 代码入口

Runtime 的启动和消息处理入口：

```text
进程启动类  MahjongAgentApplication
  ├─ PendingInputScheduler
  ├─ ScheduledAgentTaskScheduler
  ├─ AgentRunRecoveryScheduler
  ├─ ChannelIngressWorker
  └─ ThreadingHTTPServer(AgentRuntimeHandler)

HTTP/通道入口  AgentRuntimeHandler
  → 原始证据落库，再归一化、聚合与分流
  ├─ 原始日志、只读观察、闲聊或托管群协议：在各自边界内结束
  └─ 需要执行业务目标：AgentRuntime.handle_user_message()

单条消息入口  AgentRuntime
  → 会话锁、幂等、版本、结果持久化
  → AgentLoop.run()

目标循环  AgentLoop
  → AgentLoopStepService
  → ContextLifecycleManager → ActionProcessor → ToolGateway → Store
  → 工具结果回到下一轮，直到等待、完成、失败或转人工
```

Python Runtime 启动链：

```text
python scripts/run_agent_app.py
  → MahjongAgentApplication.from_environment()
  → MahjongAgentApplication.run()
  → workers.start() + HTTP server.serve_forever()
```

```text
scripts/run_agent_app.py                  # 独立启动 Python Runtime
scripts/start_wechat_stack.py             # 启动 agent-wechat、Runtime 和适配器
scripts/agent_runtime_app.py              # MahjongAgentApplication、HTTP API、通道路由

src/mahjong_agent_runtime/
  runtime.py                              # 单条消息入口：统一会话锁、幂等、版本和结果持久化
  agent_state.py                          # 可恢复 AgentRunState、脱敏和恢复调度器
  channel_ingress.py                      # 持久化入站处理和回复交付
  services/
    loop_service.py                       # 精简主循环
    run_state_service.py                  # run checkpoint、lease、恢复与 supersede
    loop_step_service.py                  # 单步：建上下文、调模型、处理动作
    action_service.py                     # AgentAction 解析与分派
    tool_service.py                       # 工具执行应用服务
    tool_scheduler.py                     # 无依赖只读工具并行调度
    visible_action_service.py             # 客户可见回复/工具文本处理
    context_service.py                    # 预算预检、摘要与上下文重建
  domains/
    context_builders/                     # 分职责构建消息、客户、关系、局和工具结果上下文
    tools/                                # Tool Gateway、注册表、schema、校验与处理器
    game_domain.py                        # 局生命周期与时间规则
    game_participants.py                  # 参与者、同行方和座位投影
    customer_domain.py                    # 候选人匹配评分
  stores/
    base.py                               # AgentStore Protocol 与基础合同
    memory/store.py                       # 内存聚合 Store
    sqlite/store.py                       # SQLite 聚合 Store
    sqlite/schema.py                      # 当前 DDL 与严格 schema 版本校验
    sqlite/agent_runs.py                  # Agent run 快照、CAS claim 和恢复查询
    sqlite/game_persistence.py            # Game 与独立参与者表持久化
    sqlite/game_mutations.py              # 建局、入局和状态变更事务
  context.py                              # 上下文构建兼容入口
  loop.py / lifecycle.py / processing.py  # 稳定旧导入路径的轻量 facade
  tools.py / store.py / sqlite_store.py   # 稳定旧导入路径的轻量 facade
  task_context.py                         # 稳定会话内的单次业务任务分段
  progress.py                             # 死循环和无进展检测
  scheduled_tasks.py                      # 持久化任务轮询、lease、重试和主 Agent 唤醒
  summary.py                              # checkpoint 摘要
  copywriting.py                          # 客户可见话术生成
  visibility.py                           # 客户可见模型调用处理器
  customer_visible_review.py              # 审查合同构建、解析和归一化
  coordination.py                         # 本机与 Redis 协调锁
  prompts/                                # 主模型及一次性模型任务提示词

integrations/wechaty/                     # WeChaty 消息桥
integrations/agent-wechat-adapter/         # agent-wechat 适配器
eval/                                     # badcase、golden、回归和 few-shot
tests/                                    # 单元、边界和生产不变量测试
```

内部依赖方向为 `models -> stores/domains -> services -> runtime -> application`。顶层 `loop.py`、`tools.py`、`store.py` 等文件只承担历史导入兼容，新代码应直接依赖对应的新包。

## 生产边界

### 当前能力边界

- **业务操作。** 独立运行 Runtime 即可使用 Web 控制台和 HTTP API。Agent 支持文本查局、查询系统内的房态、登记组局需求、匹配候选人和记录确认。候补匹配后可发起询问，客户确认后才入局。关键业务状态以实际工具结果和 SQLite 记录为准。
- **群聊处理。** 显式授权的托管群可登记群友自招并处理占座，向群内发布带编号的看板须另行授权。只读观察模式仅记录和分析群消息。`agent-wechat` 的定向群回复也须单独授权，限经审查的确认或追问。引用认领依赖稳定的平台消息 ID，局有歧义时先澄清再占座。[群聊设计](docs/cross_channel_game_reference_todo.md) · [定向群回复](integrations/agent-wechat-adapter/README.md#定向群自动回复)
- **外发与审批。** 微信外发和自动回复默认关闭。启用后，自动回复仍须满足通道授权和内容审查。候选人邀约以草稿进入人工审批，发送结果不明确时由店员核对。资金、优惠、纠纷、账号与敏感隐私事项由人工处理或审批。
- **微信集成。** WeChaty 和 `agent-wechat` 均为非官方个人微信桥接，已接入的自动化以文本收发为主。`agent-wechat` 的图片、语音、视频和文件仅透传可读文字和元数据，媒体下载、OCR 和语音转写尚未接入。好友申请由老板逐笔确认。自动建群、拉人入群和发布朋友圈仍待接入。[适配器边界](integrations/agent-wechat-adapter/README.md#边界)
- **验证范围。** WeChaty 已做过白名单灰度。`agent-wechat` 已通过通道回归与接口合同检查，曾用测试号核对私聊和群聊入站。好友申请的部署和真实账号端到端验证包含群消息草稿流程，仍待验收。门店工作号的端到端收发、故障后续传和长期在线也待验收。个人微信通道的可用性受连接状态及平台风控影响。[试验记录](docs/agent_wechat_experiment_log.md) · [通道验证状态](docs/agent-wechat-adapter.md#验证状态)
- **部署范围。** 当前面向单店本地试运行，推荐 MacBook（macOS）。Windows 适配和实机验证均待完成。准时执行定时任务依赖服务运行和主机保持唤醒。多节点部署还需要共享数据库、跨节点协调和按会话分区的消息队列。[环境要求](#1-环境要求)

## 框架选型

当前运行时没有迁移到 LangGraph、DeepAgents 等通用框架。现阶段暴露的问题主要来自数据库原子性、跨进程锁命名空间、工具结果语义、供应商并发背压和引用消息绑定，这些都属于领域状态与执行边界，迁移框架不会自动解决。当前主循环已经具备上下文、工具调用、checkpoint、人工审核、进展检测和评测闭环，此时整体迁移会增加状态兼容和回归风险。

当系统需要多节点持久化编排、可视化工作流、跨任务人工队列或大量可复用子图时，再用独立 PoC 对比 LangGraph/DeepAgents 的恢复语义、状态模型、可观测性和迁移成本；框架替换不能绕过现有 Tool Gateway、业务状态机和并发不变量。

## 开发准则

仓库的规范性设计文档是 [Mahjong Ops Agent 设计准则](docs/design_principles.md)；所有编码 Agent 在修改代码前必须阅读并遵守根目录 [AGENTS.md](AGENTS.md)。核心要求如下：

1. 主 Agent 负责目标理解、任务规划、工具选择和动态调整，后端不维护不断增长的自然语言业务决策树。
2. 模型只能提出动作，不能绕过 Tool Gateway、事务、权限、状态机或幂等边界修改状态。
3. 工具结果必须回喂模型；客户回复不能虚构未执行动作，也不能把内部工具、审批和候选人搜索细节暴露给客户。
4. 数据库是业务事实源；conversation、task context、game、customer 和 trace 标识不能混用。
5. 所有副作用必须可校验、可去重、可恢复、可审计；客户可见文本必须依次经过最小数据投影、模型生成/审查和确定性关键词/模式过滤，模型审查不能作为唯一防线。
6. badcase 先变成可复现测试，再修提示词、合同、上下文、工具或领域模型中的通用根因，不得用一次性语义 `if-else` 止血。
7. 按 [验证矩阵](AGENTS.md#6-验证矩阵) 执行受影响的离线和专项验证，记录已核对的历史证据及覆盖缺口。
8. 文档和对外表述必须与真实能力一致，不把个人微信灰度验证包装成官方生产接入。
9. 开发期不为旧数据库保留兼容分支；运行状态可重建，测试、评测和原始观测消息不可删除或覆盖。

提交前还必须逐项完成 [AGENTS.md 的提交与推送门禁](AGENTS.md#7-提交与推送门禁)。
