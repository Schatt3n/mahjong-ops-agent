"""校验 2026-12-13 真实双店询局与拉群观测资产的结构完整性与脱敏安全性。"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "eval" / "adversarial" / "real_venue_dual_shop_20261213.jsonl"
REVIEW_DOC_PATH = ROOT / "eval" / "real_venue_dual_shop_20261213_review.md"

# 严禁任何真实微信号、群号、门店名、地名、昵称或转账金额残留在脱敏资产与复盘文档中。
FORBIDDEN_RAW_TOKENS = (
    "wxid_",
    "@chatroom",
    "小北",
    "大牌计划",
    "西溪北苑",
    "星月",
    "小姚",
    "闲林",
    "126.00",
    "a34731303",
)


def test_real_venue_dual_shop_20261213_asset_schema_and_sanitization() -> None:
    """验证 4 条脱敏时间线结构合法、消息完整且零隐私明文残留。"""
    raw_text = DATASET_PATH.read_text(encoding="utf-8")
    review_text = REVIEW_DOC_PATH.read_text(encoding="utf-8")

    for token in FORBIDDEN_RAW_TOKENS:
        assert token not in raw_text, f"JSONL 残留未脱敏标识: {token}"
        assert token not in review_text, f"复盘文档残留未脱敏标识: {token}"

    rows = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
    assert len(rows) == 4
    ids = [row["id"] for row in rows]
    assert ids == [
        "real_venue_alpha_dm_20261213_001",
        "real_venue_beta_dm_20261213_001",
        "real_venue_beta_table_group_withdrawal_20261213_001",
        "real_venue_alpha_table_group_lifecycle_20261213_001",
    ]

    total_messages = 0
    for row in rows:
        assert row["schema_version"] == 1
        assert row["source"]["anonymized"] is True
        assert row["source"]["capture_date"] == "2026-12-13"
        messages = row["messages"]
        assert len(messages) == len(row["source"]["source_refs"])
        assert all(ref.startswith("sha256:") and len(ref) == len("sha256:") + 16 for ref in row["source"]["source_refs"])
        total_messages += len(messages)

    assert total_messages == 106
