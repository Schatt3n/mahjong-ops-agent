"""每日实盘可观测指标汇总（daily_metrics）单元测试。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from mahjong_agent_runtime.app.daily_metrics import (
    compute_daily_metrics,
    format_daily_metrics_markdown,
)


class DailyMetricsTests(unittest.TestCase):
    """验证流式日志聚合、轮转文件合并、分位数延迟与旁路指标统计。"""

    def test_aggregates_trace_rotated_files_and_sidecar_logs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            trace_log = root / "agent_runtime_trace.log"
            trace_rot = Path(f"{trace_log}.1")
            ov_dir = root / "owner-voice"
            ov_dir.mkdir()

            trace_rot.write_text(
                "\n".join([
                    'trace_a-2026-12-23 10:00:01-INFO: {"step": "agent-wechat_raw_message_received"}',
                    'trace_a-2026-12-23 10:00:02-INFO: {"step": "customer_visible_content_review_result", "approved": true, "needs_human": false}',
                    'trace_a-2026-12-23 10:00:03-INFO: {"step": "agent_wechat_ingress_reply_completed", "delivery_state": "accepted"}',
                    'trace_a-2026-12-23 10:00:03-INFO: {"completion_diagnostics": {"attempts": [{"http_elapsed_ms": 1200.0, "http_status": 200}]}}',
                ]) + "\n",
                encoding="utf-8",
            )
            trace_log.write_text(
                "\n".join([
                    'trace_b-2026-12-24 11:00:01-INFO: {"step": "agent-wechat_raw_message_received"}',
                    'trace_b-2026-12-24 11:00:02-INFO: {"step": "agent_wechat_group_reply_skipped", "reason": "repeated_spam_bait"}',
                    'trace_b-2026-12-24 11:00:03-INFO: {"step": "customer_visible_content_review_result", "approved": false, "needs_human": true}',
                    'trace_b-2026-12-24 11:00:04-INFO: {"step": "manual_wechat_send_result", "sent": true}',
                    'trace_b-2026-12-24 11:00:05-INFO: {"completion_diagnostics": {"attempts": [{"http_elapsed_ms": 2000.0, "http_status": 200}, {"http_elapsed_ms": 4000.0, "http_status": 502}]}}',
                ]) + "\n",
                encoding="utf-8",
            )
            (ov_dir / "auto-feedback-journal.jsonl").write_text(
                json.dumps({"timestamp": "2026-12-24T12:00:00+08:00", "samples_added": 2, "lessons": [{"summary": "x"}]}) + "\n",
                encoding="utf-8",
            )
            (ov_dir / "group-evolution-lessons.jsonl").write_text(
                json.dumps({"recorded_at": "2026-12-24T12:05:00+08:00", "exposed_as_ai": True}) + "\n",
                encoding="utf-8",
            )

            report = compute_daily_metrics(trace_log, owner_voice_dir=ov_dir, days=7)
            self.assertTrue(report["ok"])
            self.assertEqual(report["days_returned"], 2)
            d23, d24 = report["daily"]
            self.assertEqual(d23["date"], "2026-12-23")
            self.assertEqual(d23["delivery_accepted"], 1)
            self.assertEqual(d23["review_pass_rate_pct"], 100.0)
            self.assertEqual(d23["llm_p50_ms"], 1200.0)

            self.assertEqual(d24["date"], "2026-12-24")
            self.assertEqual(d24["group_reply_skipped"], 1)
            self.assertEqual(d24["review_needs_human"], 1)
            self.assertEqual(d24["manual_sends"], 1)
            self.assertEqual(d24["llm_http_errors"], 1)
            self.assertEqual(d24["sidecar_samples_added"], 2)
            self.assertEqual(d24["group_exposed_as_ai"], 1)

            md = format_daily_metrics_markdown(report)
            self.assertIn("2026-12-24", md)
            self.assertIn("repeated_spam_bait", md)


if __name__ == "__main__":
    unittest.main()
