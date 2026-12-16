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
