"""用店家审批入口把已审邀约实际投递到各自的沙盒收件账本。"""

from __future__ import annotations

from unittest.mock import patch

from mahjong_agent_runtime.domains.invitation_policy import manual_invite_message_id
from mahjong_agent_runtime.models import InviteStatus, using_clock
from scripts import agent_runtime_app

from .venue_channel import OWNER_ID


def _received_invitation(channel, *, message_id, recipient):
    """精确取本店本次已完成的私聊回执，避免读任何其他客户历史。"""
    with channel._database() as db:
        row = db.execute("""
            SELECT message.* FROM venue_messages AS message
            JOIN venue_receipts AS receipt USING (room_id, message_id)
            WHERE message.room_id = ? AND message.message_id = ?
                AND message.kind = 'private' AND message.direction = 'owner'
                AND message.sender_id = ? AND message.recipient_id = ?
                AND receipt.status = 'completed'
        """, (channel.room_id, message_id, OWNER_ID, recipient)).fetchone()
    if row is None:
        raise RuntimeError(f"沙盒邀约未实际送达 {recipient}")
    return dict(row)


def deliver_invites(*, runtime, channel, game, candidate_ids, at, checkpoint) -> dict:
    """模拟店家逐份批准同桌原稿，收件成功且引用落库后按 UID 留档。"""
    candidates = tuple(candidate_ids)
    if channel.runtime is not runtime or at.utcoffset() is None:
        raise ValueError("邀约须使用同一沙盒 Runtime 和带时区的时钟")
    if not candidates or len(candidates) != len(set(candidates)) or game.primary_participant().customer_id in candidates:
        raise ValueError("邀约须明确提供互不重复的候选人")
    if not set(candidates) <= channel.owner_friends.keys():
        raise ValueError("候选人必须在当前沙盒的店家好友名单中")

    drafts = runtime.store.invite_drafts.values()
    chosen = {}
    for uid in candidates:
        matches = [draft for draft in drafts if draft.game_id == game.game_id and draft.customer_id == uid
                   and draft.status in {InviteStatus.PENDING_APPROVAL, InviteStatus.SENT}]
        if len(matches) != 1 or matches[0].metadata.get("content_review_approved") is not True:
            raise ValueError(f"{uid} 没有唯一且已经独立审查通过的同桌邀约草稿")
        chosen[uid] = matches[0]

    def bridge(path, *, payload=None, timeout_seconds=None):
        """只接正式审批的精确私聊请求，任何其他路由一律留在沙盒外发边界内拒绝。"""
        if path == "/health" and payload is None:
            return {"send_channel_enabled": True}
        if path != "/send" or not isinstance(payload, dict):
            raise ValueError(f"沙盒邀约不支持桥接请求 {path}")
        uid = payload.get("to")
        draft = chosen.get(uid)
        if (draft is None or payload.get("target_type") != "contact" or payload.get("exact_target") is not True
                or payload.get("source") != "human_approved_invite" or payload.get("business_ref_type") != "invite_draft"
                or payload.get("draft_id") != draft.draft_id or payload.get("business_ref_id") != draft.draft_id
                or payload.get("text") != draft.message_text):
            raise ValueError("沙盒桥接请求与已审邀约草稿不一致")
        message_id = f"minimal-invite:{draft.draft_id}"
        result = channel.publish_owner(kind="private", recipient_id=uid, text=draft.message_text,
                                       sent_at=at, message_id=message_id)
        receipt = _received_invitation(channel, message_id=message_id, recipient=uid)
        if result.get("status") != "delivered" or receipt["text"] != draft.message_text:
            raise RuntimeError("沙盒邀约回执与原文不一致")
        return {"ok": True, "contact_id": uid, "text": receipt["text"], "message_id": message_id}

    receipts = {}
    # 仅在独立回放进程的该段调用里用沙盒替身接管桥接，请求不会到达微信。
    with using_clock(lambda: at), patch.object(agent_runtime_app, "request_local_json", bridge):
        for uid, draft in chosen.items():
            expected_id = f"minimal-invite:{draft.draft_id}"
            if draft.status == InviteStatus.SENT and manual_invite_message_id(draft) != expected_id:
                raise ValueError(f"{uid} 的邀约缺少本沙盒发送凭证")
            approval = agent_runtime_app.handle_invite_draft_action(runtime, {
                "draft_id": draft.draft_id, "action": "approve_send", "trace_id": f"minimal-approve:{draft.draft_id}",
            })
            saved = runtime.store.invite_drafts[draft.draft_id]
            if approval.get("sent") is not True or saved.status != InviteStatus.SENT \
                    or manual_invite_message_id(saved) != expected_id:
                raise RuntimeError(f"{uid} 的邀约审批缺少已落库的发送凭证")
            receipt = _received_invitation(channel, message_id=expected_id, recipient=uid)
            conversation_id = channel.private_conversation_id(uid)
            if receipt["conversation_id"] != conversation_id or receipt["text"] != saved.message_text:
                raise RuntimeError("邀约回执不属于目标客户会话或正文不一致")
            link = agent_runtime_app.link_delivered_message_reference(runtime, {
                "conversation_id": conversation_id, "platform_message_id": expected_id, "source_message_id": draft.draft_id,
                "business_ref_type": "invite_draft", "business_ref_id": draft.draft_id, "text": receipt["text"],
            })
            reference = link.get("reference") or {}
            if link.get("ok") is not True or reference.get("recipient_id") != uid \
                    or reference.get("business_ref_id") != draft.draft_id:
                raise RuntimeError(f"{uid} 的已送达邀约未关联同一草稿")
            receipts[uid] = receipt
            checkpoint(dict(receipts))
    return receipts
