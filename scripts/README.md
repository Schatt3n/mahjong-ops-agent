# `scripts/` 目录索引

为方便维护者快速区分“线上运行代码”“运维门禁工具”与“评测/归档脚本”，本目录按职责分为四类：

## 1. 线上启动与运行配套（生产入口）
- `start_wechat_stack.py` / `wechat_stack_stop.py`：一键拉起 / 热重启 / 停止 6174 + 8793 + 8790 全套服务（默认关闭自动外发）。
- `run_agent_app.py` / `agent_runtime_app.py`：8790 Runtime HTTP 服务薄壳入口与进程生命周期装配（核心编排已归位 `src/mahjong_agent_runtime/app/`）。
- `agent_wechat_media.py`：微信图片/表情包下载、MD5 缓存与重复指纹判重、本地语音 ASR。
- `agent_work_console.py` / `owner_friend_drafts.py` / `wechat_friend_requests.py`：老板工作台后端视图与待办/加好友草稿接口。
- `trace_inspector.py` / `simulation_observability.py` / `test_observability.py`：Trace 排查面板、仿真回放与测试可观测后端。

## 2. 常用运维、门禁与日常观测工具
- `daily_metrics_report.py`：零依赖每日实盘指标汇总战报（入站、送达、审稿率、延迟 P50/P95、旁路统计）。
- `run_evals.py` / `run_tests.py`：离线与完整评测门禁入口。
- `check_change_conflicts.py`：合入前独立模型变更冲突检查（`--strict`）。
- `check_chinese_docstrings.py`：中文 docstring 与注释质量检查。
- `check_badcase_regression_coverage.py` / `check_agent_wechat_update.py`：回归覆盖与适配器更新核查。

## 3. 评测、仿真与数据集校验脚本
- `run_*_eval.py` / `run_*_calibration.py` / `run_*_probe.py` / `run_venue_chaos_cards.py`：各专项真模型与离线评测脚本。
- `build_turing_blind_test.py`：图灵盲测题集生成器。
- `validate_real_*` / `eval_*.py` / `manual_*simulation*.py` / 仍在被引用的 `replay_venue_*.py`：评测数据集校验与定向复验脚本。

## 4. 历史阶段性归档（`scripts/archive/`）
- 存放早期无外部引用的单次仿真回放、重评与渲染脚本（13 个），保留历史证据但不再干扰 `scripts/` 顶层浏览。
