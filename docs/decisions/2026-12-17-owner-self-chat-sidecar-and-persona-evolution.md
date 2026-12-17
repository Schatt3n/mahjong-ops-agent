# 维护者决议：微信自聊/filehelper 旁路回执通道与老板多维画像全自动演进

- **日期**：2026-12-17
- **决议人**：项目维护者（老板）
- **关联 Issue**：#25, #27

## 决议事项

1. **允许 `owner_self_chat_ack` 专用极简回执通道（严格限定 `filehelper` 与老板本人账号）**
   - **决议**：老板在微信给自己微信号或 `filehelper` 发出的消息整体走随身旁路分流（`filehelper` 与本人微信号不是外部客户，非项目备忘/链接静默忽略，不写入普通客户对话历史）；涉及项目的指令在真实执行完成后通过 `source="owner_self_chat_ack"` 发回带 `[旁路] ` 前缀的极简确认。
   - **适配器权限边界**：保留 `sendChannelEnabled` 检查；因 `filehelper` 与本人号不在外部客户 `contactPolicy` 名单内，故该分支有意跳过 `contactPolicy` 与 `autoSendReply` 校验，但严格要求目标只能是 `filehelper` 或非空 `adapter.selfUsername`，任何其他目标或媒体请求一律显式 403 拒绝。
   - **急停时序**：发「急停」时先立即关停 `auto_send_reply` 止血，随后发回确认回执，并在 `finally` 中保证无论回执成败必关停全局 `send_channel`。
   - **防回声**：任何以 `[旁路]` 开头的消息直接忽略，不触发循环。

2. **允许后台全自动周期性综合演进本机 `persona_dimensions`（保留手工维度不静默删除）**
   - **决议**：每累积 12 条新自动沉淀样本，后台异步综合分析并更新本机私有 Overlay 的 `persona_dimensions`，同时保留老板原有手工维度不被静默删除，并将每次综合记录完整追加到 `owner-persona-synthesis.jsonl` 便于随时回溯；绝不修改 Git 仓库默认底座。

3. **自聊记熟客特征时的联系人歧义保护**
   - **决议**：仅当联系人解析唯一命中（`len(matches) == 1`）时才写入 `customer_memory_facts`（`source_role="owner_confirmed"`）；查无此人或重名歧义时拒绝写入并回执提示老板澄清。
