# 主系统提示词对照

[历史基线原文](agent_runtime_system_legacy.md)是提取时实际使用的 93,333 字节主提示词，SHA-256 为 `86c6fca8e2c4ffbadf65d26d0f99fcab88b9abf91a5d6b807fb2ccc51d134043`。[当前主提示词](../../src/mahjong_agent_runtime/prompts/agent_runtime_system.md)保留收敛后的通用原则。

新版继续使用现有工具和审查边界。当前原话、已核实引用、同一任务历史、席位和余位、相关通知任务及实收回执由上下文构建器按权限提供。可信聚合输入的片段顺序和同批次已送达的接收确认只随该次来话出现。新表达的必要条件由记忆工具按任务隔离保存。席位、权限、可公开内容、调度和发送仍由后端核对。

## 规则放在哪里

- 面向本轮顾客的公开信息以可见投影为准。共同打牌次数和关系标签按各自的用途与权限处理。历史基线对内部关系数据曾同时写保密和用于回话两项要求。
- 顾客回复已送达的桌况提议时，待答上下文带上本人当时收到的原文和时间。协商答复工具区分对原提议的表态和同句话里的其他询问。写入仍需原有的身份、来源和同桌核验。
- 搜索到候选人时，续办回执单独给出可写进邀约的公开条件，保留已约定的精确时长。给委托人看的席位摘要和给候选人的邀约正文各按收件范围核对。发送前的审查拒绝回喂实际命中的限制。
- 候补登记和撤销按各自工具合同解释。同桌拒邀、自己等待和撤销匹配通知使用本人的真实授权，规划合同保留通用规则。

## 已确认的退群口径

- **核实顾客主动退出专属牌桌群，默认不打，开打前释放本人一席，然后私聊了解原因。** 私聊先问具体情况，顾客愿意聊但说得含糊时再沿线索追问一次。共享群、只有成员缺失、管理员移出和桌况不明均保留原席。[历史转写](../golden/real_owner_chat_transcript_20260704.md#沉淀出的评估重点)同时记载明确说不打及退群。[旧回放](../../scripts/run_real_owner_chat_live_eval.py)只有「5小时也不行吗」「不行啊」，缺少明确退出原话和同桌退群事件，保留其原样、断言与历次结果。真实事件按独立用例验收。见[老板做事规则](../../docs/owner_operating_rules.md#看板消息和口吻)。

## 对照口径

- 归档的来话按原文复投。固定开场、拒邀、补发精准邀约、最后一席和候补通知绕开自然流量差异，各自使用相同沙盒前置。新组合场景另行标记。
- 两版走同一正式主 Agent、工具、审查和沙盒通道配置。同一用例各自使用新的业务库和收件账本。依赖前一步已明确发生的动作才进入后一步，前半段失败的后续显示未运行。
- 查局说明、草稿、待发任务和实收分别保留。核对同一局和收件人，原桌是否被占席或改动也在库中检查。
- 每个版本保留实际发送的系统消息摘要、模型请求、回复和收件。正文文件的字节数与完整系统消息的实际字节数分别计算。

## 本地复跑

[对照入口](../../scripts/compare_venue_system_prompts.py)可逐项接受 `--case`。原话用例依赖已保留的本地回放驱动与 SQLite 归档，组合定义在[新组合场景](../../scripts/replay_venue_prompt_combinations.py)。从仓库根目录用现有 OpenCode Go 测试配置运行以下命令，输出路径应为新的空目录。

```bash
PYTHONPATH=src:. python scripts/compare_venue_system_prompts.py \
  --prompt eval/prompt_comparison/agent_runtime_system_legacy.md \
  --artifact-dir runtime_data/venue_simulation/prompt_compare_new --label legacy
PYTHONPATH=src:. python scripts/compare_venue_system_prompts.py \
  --prompt src/mahjong_agent_runtime/prompts/agent_runtime_system.md \
  --artifact-dir runtime_data/venue_simulation/prompt_compare_new --label candidate
```

默认先跑历史原话组。要扩充选例，两路都传同样的一组 `--case`。结果存到各版本的 `comparison.json`，取证时保留两边的业务库、聊天库和模型 trace。合并报告从实际账本读取发送结果。
