# 维护者决议：受控群聊活人暖场机制与私聊主动摇人凑局引擎

- **日期**：2026-12-17
- **决议人**：项目维护者（老板）

## 决议事项

1. **托管群受控活人暖场（`MAHJONG_GROUP_VIBE_BANTER_ENABLED`）**
   - **决议**：仅在环境变量显式开启 `MAHJONG_GROUP_VIBE_BANTER_ENABLED=true` 且目标群已逐群显式授权 `auto_reply=true` 时生效（默认关闭）；仅接收群内公开对话与公开看板摘要（零私聊上下文），强制单群 20 分钟冷却且间隔 ≥3 条新消息，前置正则拦截 `@他人`、收款码、撤回消息；生成的单句短文本（≤40 字、无换行）必须经现有 `review_customer_visible_content(review_scope="group_auto_reply")` 与 `customer_visible_text_contract_violations` 双重审核通过后才允许通过 `scoped_group_reply` 独立回执发出。

2. **私聊主动摇人凑局引擎（`filehelper` 手机端一键触发与批复）**
   - **决议**：采用「手机端 `filehelper` 推极简清单 → 老板回 `发` / `发 1 2` 人工批复 → 按 2~4 秒安全间隔逐条发送」模式；严格遵守深夜免打扰（23:00-10:00）、客户级 24 小时冷却、熟客长期记忆出差/暂不可打跳过、以及避嫌关系跳过。
   - **白名单 Fail-Closed**：生产环境显式传入 `/contact-policy` 授权名单时严格 fail-closed（空名单或接口异常时直接返回 `no_candidates`，绝不回退全量 `store.customers` 客户池）。
