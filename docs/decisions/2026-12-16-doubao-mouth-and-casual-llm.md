# 决议记录：闲聊豆包独立路由 + 本地风格样本库动态召回（Style RAG）（2026-12-16）

## 背景与拍板结论

经多轮真模型盲测与老板终审，维护者拍板最终采用**「主业务 DeepSeek 单模型 + 闲聊豆包关思考 + 本地风格样本库动态召回（Style RAG）」**方案上线：

1. **主业务停用二次润色转述，回归单模型直出**：
   - 本机生产环境关闭 `MAHJONG_REPLY_POLISH_ENABLED=false`，消除二次转述带来的延迟与翻译腔；既有润色护栏与单测保持原状不放宽。
2. **微信闲聊入口（`wechaty_casual_chat`）**：
   - 保持独立路由至火山方舟 `doubao-seed-2-1-lite-260915`（`thinking: {"type": "disabled"}`），仅在生产 `OpenAICompatibleAgentClient` 下启用，避免绕过单测替身注入；
   - 闲聊入口在 `scripts/agent_runtime_app.py:handle_wechaty_casual_chat` 中原本就已接入既有独立审查（`reply_self_review`）与末端确定性过滤（本次未改动审查接线，仅优化生成前提示词）；`wechaty_casual_chat_reply.md` 大幅瘦身，前置极简短句与纯闲聊不顺手拉客原则，保留 3 条核心身份/隐私/伪承接/越权硬红线与风格反例参考。
3. **本地风格样本库动态召回（Style RAG）**：
   - `owner_style_profile.py` 的静态 `system` 段仅放 `habits`、`tone_rules` 与最多 4 条底色样例，保持字节级稳定以 100% 复用 Prompt Cache；
   - 新增 `retrieve_owner_style_examples(...)` 支持数百条本地私有样本按本轮顾客来话毫秒级动态召回 Top-4，分别注入主业务 `payload["owner_style_references"]` 与闲聊 `context_payload["owner_style_references"]`，并附带明确契约（仅学口吻与节奏，绝不抄袭样例事实）。
4. **私聊闲聊表情包动态召回（Sticker RAG，Issue #22 第一阶段）**：
   - 新增 `sticker_rag.py` 从本机只读 `data/agent_runtime.stickers.sqlite3`（`wechat_sticker_index` 启用项）按当前来话毫秒级动态召回 Top-3 候选表情注入闲聊动态上下文（绝不进入 `system` 前缀缓存）；
   - 模型在闲聊 JSON 中可选附带 `sticker_id`（宁缺毋滥，严肃/退单/无合适候选填 `null`）；
   - 后端确定性硬闸门：文字回复须先经独立审查 `approved=True` 且未改写、校验 `sticker_id` 必须命中本轮候选白名单、且通过会话轮次+时间双重冷却（默认 4 轮 + 600s）后，才在文字回复确认 `accepted` 送达后通过既有受控 `/send-sticker` 通道补发，失败记 WARN trace 不阻塞主文字回复。
5. **仓库通用麻将馆话术底座 + 本机个人风格两层融合（Base + Overlay）**：
   - 老板拍板将 50 条完全脱敏、不含任何特定门店经营硬承诺与隐私信息的通用麻将馆运营话术沉入 `src/mahjong_agent_runtime/prompts/default_owner_style_profile.json`（静态底色 6~8 条，吃前缀缓存 1 折），使项目开箱即具备真实麻将馆老板运营口吻；
   - 生产组装（`resolve_owner_style_profile_path(fallback_to_default=True)`）默认回退到该通用底座；当本机配置了私有个人档案（`MAHJONG_WECHAT_OWNER_STYLE_PROFILE_PATH`）时，自动以「本机优先 + 底座补齐」的方式两层叠加（本机可显式设 `merge_default_base=false` 完全覆盖）。
6. **私聊有界 2~3 气泡拆句连发 + 微信原生小表情多样化**：
   - 根据真实朋友测试反馈与老板亲授 3 气泡示范，在共用 `owner_interaction.md` 引导私聊将多点信息拆成 2~3 条极短气泡、多样化自然安放微信原生小表情（避免总贴末尾或反复只用 `[旺柴]`）；
   - 仅在私聊外发层（`adapter.mjs:splitPrivateReplyBubbles`）对 2~3 行非清单短句拆成 2~3 个微信气泡、间隔 850ms 顺序发出（共用主幂等锚点与 `:part2`/`:part3` 派生键，独立审查与过滤仍审核完整正文，群聊与列表永不拆分）。
