# agent-wechat 通道架构与接入

本文说明麻将馆运营 Agent 如何接入 [agent-wechat](https://github.com/thisnick/agent-wechat)。
**agent-wechat 独立部署，本仓库通过 Node 适配器接入。**

## 职责边界

```text
┌────────────────────────────────────────────────────────────┐
│ Python Runtime（本仓库）                                    │
│ 用户画像 / 短期与长期记忆 / 业务状态 / 权限 / 回复审查      │
└───────────────▲───────────────────────────┬────────────────┘
                │ POST raw 入站              │ POST /send 出站
┌───────────────┴───────────────────────────▼────────────────┐
│ Node 适配器（integrations/agent-wechat-adapter）             │
│ SSE 跟随 / 消息规范化 / 游标 / 重放队列 / 发送幂等 / 消歧    │
└───────────────▲───────────────────────────┬────────────────┘
                │ HTTP + SSE                 │ 受控发送
┌───────────────┴───────────────────────────▼────────────────┐
│ agent-wechat daemon（上游，独立安装和升级）                  │
│ 微信登录 / 本地消息库 / 联系人同步 / 发送队列                │
└───────────────────────────────────────────────────────────┘
```

每层只通过公开接口通信：

- Python Runtime 不导入 agent-wechat 的 Rust crate，不读取它的 SQLite、锁文件或缓存。
- Node 适配器不修改上游源码，不解析内部数据库，只使用上游 HTTP/SSE API。
- 上游使用独立版本、独立进程和独立账号目录；升级不需要把整棵源码合并回业务仓库。

上游源码和安装包分别由 [上游仓库](https://github.com/thisnick/agent-wechat) 和
[Releases](https://github.com/thisnick/agent-wechat/releases) 提供。适配器的 `contract-lock.json`
基于 v4.2.0（commit `4078ab6`）的 OpenAPI。

## 好友操作维护者决议（2026-12-07）

维护者确认采用以下两项约定。

- 老板逐笔确认招呼语。有正文时沿用现有客户可见内容审查的通用提示词和结果合同。Runtime 先筛查凭证，仅在审查明确批准原文、统一末端过滤通过后，才把原文交给适配器。
- `send` 或 `accept` 缺少可信执行证据，或适配器以 HTTP `200` 返回 `operation.state: unknown` 时，Runtime 返回 HTTP `502`。响应包含 `ok: false`、`error: friend_operation_unknown`、`message`、原 `scope`、`operation: {state: unknown}` 和 `trace_id`。工作台保留原 `scope` 与 `request_id`，后续只调用 `status`。`status` 读到 `unknown` 时返回 HTTP `200`。状态查询通信失败时返回 HTTP `502` 和 `friend_adapter_unavailable`，可继续查询原操作。

## 端口与数据流

| 端口 | 服务 | 用途 |
| --- | --- | --- |
| `6174` | 上游 agent-wechat daemon | 账号、消息、联系人、群、事件流、发送 |
| `8790` | Python Runtime | `/api/channels/agent-wechat/raw` 与业务 API |
| `8792` | Node 适配器控制面 | `/send`、`/send-channel`、`/auto-send`、`/typing`、`/resolve`、`/friend-requests`、`/health` |

### 入站

```text
上游 SSE message.committed
  -> 适配器 GET /v1/accounts/{a}/messages/{id}
  -> 区分老板跨设备回复、适配器外发回声和客户消息
  -> 映射为 Wechaty 兼容的 raw 载荷
  -> POST http://127.0.0.1:8790/api/channels/agent-wechat/raw
  -> SQLite 持久接收，HTTP 202，适配器推进游标
  -> 后台写入私聊老板上下文或处理客户消息
```

适配器收到持久接收确认就推进游标。入站路由和到期输入批次各自最多并行处理四个会话，同一队列中的同一会话按顺序消费。
不同会话可以同时生成回复或同时审查。主模型和回复审查各用自己的模型请求并发上限。
原始消息也写到 `logs/agent_wechat_weixin_raw.jsonl`。消息详情拉取或持久接收失败时，适配器保留游标，重连后按原顺序补读。
客户之后接着问时，即使上一次业务任务已经归档，Agent 仍能参考同一私聊里近期的老板回复及相关对话。当前局况和实际执行仍由业务工具确认。

### 出站

```text
业务状态 -> 回复生成 -> 末端内容审查 -> Runtime 外发客户端
  -> POST http://127.0.0.1:8792/send
  -> 适配器解析目标（wxid / 群 id 或唯一完全匹配的备注）
  -> 自动回复复查老板是否已有回复
  -> 上游 POST /v1/accounts/{a}/sends + Idempotency-Key
  -> 轮询发送状态
```

适配器复用现有 wechaty 桥接的 `/health`、`/send`、`/send-channel`、`/auto-send` 合同，
因此 Runtime 业务代码不需要知道上游协议。只需要把
`MAHJONG_WECHATY_OUTBOUND_BASE_URL` 指向 `http://127.0.0.1:8792`。
入站触发的自动回复会先保存审查结果，再由独立的串行外发线程调用仅限本机且需令牌的 `/deliver-ingress-reply`。
外发等待期间，入站处理线程仍可处理其他会话。同一会话等待该次外发得到结果后继续消费。
交接失败时同一来源会在后台重试，发送仍使用同一个幂等键。
私聊中，老板的回复同步到 daemon 后，会挡住该轮尚未发送的自动回复。群聊按对原消息的精确引用判断。

### 私聊输入状态指示器（agent-wechat v4.8.0+）

Runtime 在私聊输入聚合完成、真正进入模型生成回复（主业务或闲聊）时，通过 `WechatTypingSession` 异步调用本机控制面 `POST /typing`（转发至上游 `PUT /v1/accounts/{a}/threads/{id}/typing`），在对方手机顶栏展示「对方正在输入…」：

- **严格门禁**：仅限 1:1 个人私聊，且须同时满足非 `dryRun`、`sendChannelEnabled=true`、`autoSendReply=true` 以及目标在允许自动回复的白名单内；群聊、只读观察与静默决策一律跳过。
- **有界续期**：起手延迟 0.5s 防闪烁，每 5s 续期一次，总时长硬上限 18s（可通过 `MAHJONG_WECHAT_TYPING_*` 调整，设为 `MAHJONG_WECHAT_TYPING_ENABLED=false` 可关闭），不会无限挂起。
- **零阻塞清理**：无论回复完成、静默、被新消息取代还是异常退出，均异步发送 `active=false` 清除状态；任何网络或上游故障都会静默降级，绝不阻塞正式回复。

## 会话命名空间与 wxid

agent-wechat 和 wechaty 操作的是同一个工作微信号、同一批 `wxid` 和群 id。为了让既有
看板、群聚合和私聊历史在切换通道时不中断，适配器把会话 id 继续写成：

```text
私聊：wechaty:contact:<wxid>
群聊：wechaty:room:<room-id>@chatroom
```

但原始证据、通道观察、身份记录和外发草稿仍保留真实通道名 `agent-wechat`，不会把两个
通道的事实混在一起。

`threadId` / `senderId` 是通道寻址键，不是业务客户主键。业务侧应维护自己的
`customer_id`，通过映射表绑定 `(channel, external_id)`；备注、昵称和群名只作展示。
微信身份可能变化，当前适配器**不做自动身份迁移**。如果 `wxid` 变化，只能用手机号、
备注、历史聊天、业务凭证等证据人工重新确认，然后更新映射，不能按名字自动合并。

## 找人、重名与群聊

- 先按精确 id 匹配，再按唯一的**完全同名**匹配；备注、昵称、显示名和微信号都可参与
  展示与检索。
- 重名、仅前缀命中、包含匹配或远程搜索结果无法唯一确定时，返回 HTTP `409` 和候选，
  绝不自动挑一个收件人。
- 私聊使用对方 `wxid`；群聊必须使用以 `@chatroom` 结尾的群 id。
- 群聊不是共享私聊上下文。群消息进入群会话链，不能把群成员的个人画像或私聊记忆直接
  拼进群回复。
- 上游联系人检索没有拼音和纠错；中文同音字、输入错误仍需要上层确认。

## 安全闸门

外发默认全关，必须同时打开两个开关才会真正发送：

```bash
MAHJONG_AGENT_WECHAT_SEND_ENABLED=true
MAHJONG_AGENT_WECHAT_AUTO_SEND_REPLY=true
```

其他约束：

- 客户可见文本必须经过 Runtime 末端过滤，适配器不承担业务审查。
- 同一源消息的自动回复会用稳定幂等键去重；只有上游 `accepted` 才记入投递账本。
- `needs_review` 表示消息是否到达未知，只告警并要求人工核对聊天窗口，禁止自动重发。
- 控制面只监听回环地址；配置 `MAHJONG_AGENT_WECHAT_CONTROL_TOKEN` 后，除 `/health`
  外都需要同一个令牌。
- 个人微信接入是非官方灰度通道，存在账号风控；必须使用独立工作号、小范围白名单和人工
  兜底，不承诺稳定 SLA。

## 启动顺序

日常使用可选择[一键启动微信和主 Agent](../README.md#一键启动微信和主-agent)。分开启动或联调组件时按以下步骤操作。

本项目的推荐平台和验证状态见 [环境要求](../README.md#1-环境要求)。下文的 Profile 说明针对上游 `wx` 的登录方式。

1. 安装并启动上游，完成扫码登录：

```bash
npm install -g @agent-wechat/cli
wx serve                 # 默认 127.0.0.1:6174
# 首次使用上游 wx 时新建独立 Profile
wx accounts create --alias mahjong-work
wx auth login
wx accounts list
```

`wx auth login --official` 仅在 Linux 接管已有官方微信数据时使用；必须先退出官方微信、
备份 Profile，并在 daemon 运行期间保持官方应用关闭。macOS 和 Windows 只能新建独立
Profile，且新 Profile 不会获得完整历史聊天记录。

2. 启动 Python Runtime，确认 `GET /api/health` 正常，并设置入站与出站配置。

```bash
export MAHJONG_AGENT_WECHAT_ROUTE_SCOPE=incoming_only
export MAHJONG_WECHATY_OUTBOUND_BASE_URL=http://127.0.0.1:8792
```

`MAHJONG_WECHATY_ROUTE_SCOPE` 与 `MAHJONG_AGENT_WECHAT_ROUTE_SCOPE` 缺省值彼此独立：
前者保持 `self_only`，后者为 `incoming_only`。客户消息按各通道的入口范围处理，老板回复走独立的会话记录入口。

3. 启动适配器；先使用 `--dry-run` 验证能读到事件，再打开受控投递：

```bash
cd integrations/agent-wechat-adapter
node src/main.mjs --dry-run
node src/main.mjs
```

4. 先保持发送开关关闭，验收私聊和群聊入站、联系人消歧和观察记录；确认后再逐账号打开
   外发。完整环境变量见
   [适配器 README](../integrations/agent-wechat-adapter/README.md)。

## 当前能力

| 能力 | 状态 |
| --- | --- |
| 私聊 / 群聊文本入站 | 支持 |
| 私聊 / 群聊文本外发 | 支持，受双开关和幂等控制 |
| 联系人 / 群检索与消歧 | 支持，重名返回候选 |
| 老板跨设备回复 | 私聊记录为会话上下文；群聊保留原始观察，按引用阻止重复回复 |
| 适配器外发回声、系统消息 | 默认过滤，可为排查打开转发 |
| 图片、表情包 | 微信工作台内可预览和打开原件。已授权的客户私聊可结合会话上下文识别。 |
| 语音、视频、文件、引用 | 透传消息 ID、类型、可读正文和元数据。 |
| 朋友圈 | 上游当前没有路由，不支持 |
| 发起和通过好友申请 | 通过统一协议接入，由本机老板逐笔确认 |
| 修改备注 | 本适配器未开放备注写入 |
| 群管理 | 上游有部分路由，但适配器未开放 |

## 好友操作协议

老板工作台向本机 Runtime 的 `POST /api/wechat/friend-requests` 发送同源 JSON 请求。Runtime 负责本机鉴权、逐笔确认，以及发出前的招呼语审查和过滤，通过已配置的控制面调用适配器的 `POST /friend-requests`。适配器使用控制面令牌或 Runtime API 令牌鉴权，并负责平台字段映射、账号隔离和幂等回读。换通道时，新适配器实现同一个控制接口，工作台与 Runtime 复用原有流程。 [适配器配置](../integrations/agent-wechat-adapter/README.md#控制面)

更换适配器时，按目标适配器的部署方式同时检查 `MAHJONG_WECHATY_OUTBOUND_BASE_URL`、控制传输配置和对应的控制令牌。

请求以 `action` 选择操作。成功响应包含 `ok: true` 和 `scope`。`scope` 绑定当前适配器、上游服务和账号，后续请求原样带回。切换账号或通道后，重新获取能力和引用。查找结果、申请编号、申请版本和分页游标均由适配器给出，工作台原样回传。现有适配器缺少该路由时，Runtime 返回两项能力均不可用，省略 `scope`。

| `action` | 请求字段 | 成功响应的其他字段 |
| --- | --- | --- |
| `capabilities` | 无 | `capabilities.send`、`capabilities.accept` 分别报告两项能力。可选的 `capabilities.group_members` 报告按群成员名单选人的能力。`send_enabled` 表示发送总闸状态 |
| `search` | `scope`、`query`（微信号） | `item` 为 `null` 或含 `display_name`、`recipient_ref` 和可选的 `expires_at`（ISO 8601 时间）。`recipient_ref` 为空时该结果不可提交 |
| `resolve_group_message` | `scope`、`room_id`、`message_id` | 只读解析精确群消息的发送者。有可用申请凭据时，`item` 含 `display_name`、`recipient_ref` 和 `expires_at`。上游缺少凭据时返回 `item: null` |
| `list_group_members` | `scope`、`room_id`，可选 `cursor` | 分页读取获准查看的群的已保存成员名单。`items` 含 `member_ref`、`display_name`、`display_id`，`next_cursor` 为空表示没有下一页 |
| `resolve_group_member` | `scope`、`room_id`、`member_ref` | 复核选中的成员并获取申请凭据，`item` 使用与 `resolve_group_message` 相同的字段。已经是好友时返回 `friend_already_contact` |
| `list` | `scope`，可选 `cursor` | `items` 含 `request_ref`、`display_name`、`actionable`，及可选的验证消息 `message`、脱敏显示编号 `display_id`、更新时间 `updated_at`（ISO 8601）。`next_cursor` 为空表示没有下一页 |
| `get` | `scope`、`request_ref` | `item` 包含上述申请字段和当前 `version` |
| `send` | `scope`、`recipient_ref`、`request_id`、`confirmed: true`，可选 `message` | `operation` |
| `accept` | `scope`、`request_ref`、`version`、`request_id`、`confirmed: true` | `operation` |
| `status` | 原 `scope` 和 `request_id` | `operation` |

`operation.state` 为 `pending`、`succeeded`、`failed` 或 `unknown`。`pending` 表示上游已受理，`succeeded` 表示该项操作已确认完成。实际好友关系以同步证据为准，适配器可用 `operation.friend_confirmed` 单独报告已核实的关系。`unknown` 表示结果待确认，适配器可在 HTTP `200` 响应中返回该状态。重复提交同一请求使用同一个幂等键。Runtime 为提交和回读响应附上同一 `trace_id`。发生明确错误时返回 `ok: false`、机器可读的 `error` 和可展示的 `message`。Runtime 的未知回执处理见[维护者决议](#好友操作维护者决议2026-12-07)。

发送申请需要开启发送总闸。通过申请使用独立能力和老板确认，两项操作在只读演练模式下均禁止写入。好友关系、私聊白名单和自动回复授权分别核对。

## 群消息好友申请草稿

草稿入口仅对本机老板开放。在已授权查看的群中，从「群成员」选人，或从一条入站消息点击「拟好友申请」。群成员名单来自当前账号的本机微信缓存，成员可以没有群消息。适配器使用绑定当前账号和群的选择引用，核对成员身份并尝试向微信获取申请凭据。来源无法核实或微信未返回可用凭据时，Runtime 停在起草前。群消息正文、成员标识和申请引用留在可信执行层，Agent 只接收老板填写的这次说明。

`GET /api/wechat/friend-drafts` 读取当前通道和账号的持久记录。`POST /api/wechat/friend-drafts` 执行 `prepare`、`approve` 或 `status`。`prepare` 接受一个来源 `message_id` 或 `member_ref`，保存绑定原账号、群、收件引用、有效期和验证消息的待确认草稿。老板在卡片上核对后确认，Runtime 原子领取该草稿，沿用现有 `send` 的招呼语审查、发送总闸和幂等合同。适配器在提交前复核原群的浏览授权，并复查从名单选出的目标仍在群内。凭据过期时重新选择目标起草。待核对的草稿保留原操作，用 `status` 查询。工作台重开后仍可从当前账号的草稿列表查回。

## 工作台媒体

在微信工作台打开会话后，点击图片或表情包的「查看原件」。页面显示实际获取的质量。上游只提供预览或无法取得原件时，会展示可用版本或获取结果。

媒体由工作台的鉴权接口按账号、会话和消息读取。图片和表情包下载需要支持媒体资源与传输接口的 Hub。本机灰度验证使用 AgentWeChat v2.8.0。需要支持 `vweixinf.tc.qq.com` 来源时，可对 v2.8.0 源码应用[兼容补丁](../integrations/agent-wechat-adapter/patches/agent-wechat-v2.8.0-vweixinf-sticker.patch) 后构建 Hub。上游进展见 [PR #611](https://github.com/thisnick/agent-wechat/pull/611)。

在已授权的客户私聊中，已配置的视觉模型先提取画面和文字，Agent 再结合本会话来判断含义。识别只使用受限的图片预览。纯媒体不会授权业务写操作。微信发送仍受对应会话权限和外发开关控制。

## 上游升级

跟随 GitHub Release / `v*` tag，不跟随 `main`。升级前先跑合同检查：

```bash
cd integrations/agent-wechat-adapter
npm run contract:check  # 默认校验固定发布的 v4.2.0 OpenAPI
node scripts/check-upstream.mjs --file /path/to/new/openapi.json
```

准备升级到新 tag 时，先对新版 OpenAPI 跑检查，再显式更新锁和版本元数据：

```bash
node scripts/write-contract-lock.mjs --url <new-openapi-url> \
  --version vX.Y.Z --commit <commit-sha>
```

锁文件覆盖适配器依赖的路由、schema 必填项及所用字段、发送幂等头和
发送状态集合。新增路由不阻断，删除或修改依赖项会非零退出。合同无漂移后再做真实账号
灰度，不能仅凭单元测试升级生产。

## 故障处置

| 现象 | 处置 |
| --- | --- |
| Runtime 不可达 | 适配器保留最后确认的游标，恢复后重连补读。旧重放队列可通过 `POST /replay-spool` 导入 |
| SSE 断线 | 适配器指数退避重连，最长 30 秒；从最后游标续传 |
| 游标过期 | 定位上游最早仍保留的事件，记录已清理的区间，并用 JSON 分页补齐保留窗口。首次启动且历史重放关闭时仍从日志末尾开始 |
| 发送 `needs_review` | 人工查看手机/微信窗口，确认是否到达；不得自动重试 |
| 目标重名或找不到 | 使用返回的候选和精确 id 重新确认，不要放宽成模糊匹配 |
| 账号风控或掉线 | 关闭发送开关，人工接管；恢复后重新验证入站再开外发 |

## 验证状态

当前已通过 Python 通道回归、Node 适配器单元测试和 OpenAPI 合同检查，但**尚未完成真实
工作号的扫码、私聊/群聊收发和长期在线验收**。在真实灰度完成前，只能把本通道视为开发
联调可用，不能对外承诺生产稳定性。

真实好友申请待用两个自有测试号验收。范围包括按微信号查找、从群成员名单和群消息选人、草稿确认与回执恢复，以及发出、收到、通过到好友关系同步的完整过程。
