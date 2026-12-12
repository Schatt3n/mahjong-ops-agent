"""验证 search_customers 按姓名检索、微信通讯录同步与私有备注隐私隔离（Memory + SQLite 双实现）。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mahjong_agent_runtime.domains.tools.gateway import ToolGateway
from mahjong_agent_runtime.models import CustomerProfile, ToolCall
from mahjong_agent_runtime.stores.memory import InMemoryAgentStore
from mahjong_agent_runtime.stores.sqlite import SQLiteAgentStore


def _make_store(kind: str, tmp_path: Path):
    """按参数创建隔离的 Memory 或 SQLite Store 实例。"""
    if kind == "memory":
        return InMemoryAgentStore()
    return SQLiteAgentStore(tmp_path / "contact_directory.sqlite3")


@pytest.mark.parametrize("store_kind", ["memory", "sqlite"])
def test_search_customers_by_name_syncs_directory_and_hides_private_remark(store_kind: str, tmp_path: Path) -> None:
    """按备注名搜索微信好友时自动同步客户与通道身份，但返回结果绝不泄露私有备注原文。"""
    store = _make_store(store_kind, tmp_path)
    # 预先写入部分已有画像，验证同步只补齐公开名/备注而不覆盖既有偏好。
    store.upsert_customer(
        CustomerProfile(
            customer_id="penghaozhou",
            display_name="phzzzz",
            preferred_games=["杭州麻将"],
            preferred_stakes=["1-2块"],
        )
    )

    def fake_directory(query: str, limit: int) -> list[dict]:
        assert query == "彭浩洲"
        assert limit >= 1
        return [
            {
                "channel": "agent-wechat",
                "external_user_id": "penghaozhou",
                "public_name": "phzzzz",
                "private_remark": "20M-软工-彭浩洲-广安成都",
                "is_friend": True,
                "can_private_message": True,
                "private_conversation_id": "wechaty:contact:penghaozhou",
            }
        ]

    gateway = ToolGateway(store=store, contact_directory_lookup=fake_directory)
    res = gateway.execute(
        ToolCall(name="search_customers", arguments={"name_query": "彭浩洲"}),
        trace_id="trace-dir-1",
        conversation_id="wechaty:contact:wxid_sender",
        sender_id="wxid_sender",
        sender_name="阿甫",
        step_index=1,
    )

    assert res.called is True and res.allowed is True and res.error is None
    assert res.result["lookup_mode"] == "name_query"
    candidates = res.result["candidates"]
    assert len(candidates) == 1
    hit = candidates[0]
    assert hit["customer"]["customer_id"] == "penghaozhou"
    assert hit["customer"]["public_name"] == "phzzzz"
    assert hit["customer"]["preferred_games"] == ["杭州麻将"]
    assert hit["can_private_message"] is True
    assert "private_remark" in hit["customer"]["private_fields_omitted"]

    # 严格隐私断言：老板私有备注原文绝不出现在工具返回给模型的任何字段中。
    serialized = json.dumps(res.result, ensure_ascii=False)
    assert "20M-软工-彭浩洲-广安成都" not in serialized
    assert "广安成都" not in serialized

    # 验证 Store 中持久化状态完整：客户备注与可私聊身份均已落库；再次同步不覆盖已有 public_name/private_remark。
    persisted_customer = store.customers["penghaozhou"]
    assert persisted_customer.private_remark == "20M-软工-彭浩洲-广安成都"
    assert persisted_customer.preferred_games == ["杭州麻将"]
    identity = store.get_channel_identity("agent-wechat", "penghaozhou")
    assert identity is not None
    assert identity.is_friend is True
    assert identity.can_private_message is True

    # 已有 public_name 与 private_remark 时，外部目录不会覆盖系统里已保存的值。
    override_gateway = ToolGateway(
        store=store,
        contact_directory_lookup=lambda q, lim: [{
            "channel": "agent-wechat",
            "external_user_id": "penghaozhou",
            "public_name": "新昵称不应覆盖",
            "private_remark": "新备注不应覆盖",
            "is_friend": True,
            "can_private_message": True,
        }],
    )
    override_gateway.execute(
        ToolCall(name="search_customers", arguments={"name_query": "彭浩洲"}),
        trace_id="trace-dir-preserve",
        conversation_id="wechaty:contact:wxid_sender",
        sender_id="wxid_sender",
        sender_name="阿甫",
        step_index=2,
    )
    assert store.customers["penghaozhou"].public_name == "phzzzz"
    assert store.customers["penghaozhou"].private_remark == "20M-软工-彭浩洲-广安成都"


@pytest.mark.parametrize("store_kind", ["memory", "sqlite"])
def test_search_customers_by_name_respects_no_contact_sender_exclusion_and_fallback(
    store_kind: str, tmp_path: Path
) -> None:
    """免打扰客户与本人不会被返回，外部目录故障时安全降级回本地库。"""
    store = _make_store(store_kind, tmp_path)
    store.upsert_customer(
        CustomerProfile(
            customer_id="wxid_self",
            display_name="徐又任",
            public_name="徐又任",
        )
    )
    store.upsert_customer(
        CustomerProfile(
            customer_id="wxid_dnd",
            display_name="Uzenxu_dnd",
            public_name="Uzenxu_dnd",
            private_remark="徐又任-勿扰",
            no_contact=True,
        )
    )
    store.upsert_customer(
        CustomerProfile(
            customer_id="wxid_txd14j28fid422",
            display_name="Uzenxu",
            public_name="Uzenxu",
            private_remark="20M软工-宜宾-徐又任",
        )
    )

    def broken_directory(query: str, limit: int) -> list[dict]:
        raise RuntimeError("adapter offline")

    gateway = ToolGateway(store=store, contact_directory_lookup=broken_directory)
    res = gateway.execute(
        ToolCall(name="search_customers", arguments={"name_query": "徐又任"}),
        trace_id="trace-dir-2",
        conversation_id="wechaty:contact:wxid_self",
        sender_id="wxid_self",
        sender_name="本人",
        step_index=1,
    )

    assert res.called is True and res.allowed is True and res.error is None
    assert res.result.get("directory_lookup_fallback") is True
    ids = [item["customer"]["customer_id"] for item in res.result["candidates"]]
    assert ids == ["wxid_txd14j28fid422"]


def test_lookup_wechat_contact_directory_filters_groups_and_isolates_remark(monkeypatch: pytest.MonkeyPatch) -> None:
    """应用层微信目录适配器只返回个人好友，且绝不把老板备注写入 public_name。"""
    import scripts.agent_runtime_app as app

    monkeypatch.setenv("MAHJONG_WECHATY_OUTBOUND_BASE_URL", "http://127.0.0.1:8793")
    monkeypatch.setattr(
        app,
        "wechat_console_bridge",
        lambda path, **kwargs: (
            {
                "ok": True,
                "candidates": [
                    {
                        "id": "44365102698@chatroom",
                        "kind": "group",
                        "displayName": "徐又任牌友群",
                        "nickname": "徐又任牌友群",
                    },
                    {
                        "id": "wxid_txd14j28fid422",
                        "kind": "direct",
                        "displayName": "20M软工-宜宾-徐又任",
                        "remark": "20M软工-宜宾-徐又任",
                        "nickname": "Uzenxu",
                    },
                ],
            },
            200,
        ),
    )

    rows = app.lookup_wechat_contact_directory("徐又任", limit=8)
    assert len(rows) == 1
    assert rows[0]["external_user_id"] == "wxid_txd14j28fid422"
    assert rows[0]["public_name"] == "Uzenxu"
    assert rows[0]["private_remark"] == "20M软工-宜宾-徐又任"
    assert rows[0]["can_private_message"] is True
