"""生产群聊消息入口：协调规则分流、私聊切换和主智能体调用。"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from datetime import datetime, timedelta
from typing import Any

from ..models import GameStatus, MessageReference, UserMessage, new_id, now
from .board_engine import BoardEngine
from .claim_handler import ClaimHandler
from .intent_router import L2IntentRouter
from .messenger import GroupMessenger
from .models import ChannelSwitch, GroupHandleResult, GroupMessage, RoutingDecision
from .notify_dispatcher import NotifyDispatcher
from .rule_engine import L1RuleEngine
from .semantic_topic_router import SemanticTopicTransportTimeout
from .topic_context import GROUP_TABLE_REPLY, group_table_reply_reference, selected_topic_binding
from .topic_recovery import (
    execute_group_topic_recovery, group_ingress_key, load_group_topic_recovery,
    protect_group_topic_source, queue_group_topic_recovery,
)


class GroupMessageHandler:
    """群聊统一入口，在共享房间内隔离公告、认领和用户对话。

    群聊不是一条属于所有成员的连续会话。本类先处理可确定执行的看板协议，
    再判断是否应切到私聊，只有确实需要开放式决策时才进入主 AgentLoop。
    因而不会把整个群的历史消息直接当成某一位用户的上下文。

    导航：Wechaty 托管群由应用层 ``route_wechaty_raw_to_agent`` 进入这里；当前生产链
    没有装配共享原文的 ``GroupSessionPipeline``。决策顺序是 L1 自身回声/编号认领协议
    -> 有界语义路由与持久话题关联 -> 后端通道选择 -> 单成员隔离的主 Agent。
    """

    def __init__(
        self,
        *,
        rule_engine: L1RuleEngine,
        intent_router: L2IntentRouter,
        board_engine: BoardEngine,
        claim_handler: ClaimHandler,
        notify_dispatcher: NotifyDispatcher,
        messenger: GroupMessenger,
        runtime: Any,
        clock: Callable[[], datetime] = now,
        prepare_reply_delivery: Callable[[Any], bool] | None = None,
    ) -> None:
        self.rule_engine = rule_engine
        self.intent_router = intent_router
        self.board_engine = board_engine
        self.claim_handler = claim_handler
        self.notify_dispatcher = notify_dispatcher
        self.messenger = messenger
        self.runtime = runtime
        self.clock = clock
        self.prepare_reply_delivery = prepare_reply_delivery
        self.store = intent_router.store

    def handle(self, msg: GroupMessage, *, trace_id: str) -> GroupHandleResult:
        """同渠道同群的同一发送人依次处理；续发条件可读取前一条建立的牌局与话题绑定。"""

        with self._group_ingress_lock(msg):
            return self._handle_message(msg, trace_id=trace_id)

    def _group_ingress_lock(self, msg):
        """使用独立入口锁，包住同人重试和新消息，避免旧语义落在新取消之后。"""
        coordination = getattr(self.runtime, "coordination_manager", None)
        return coordination.lock(f"group-ingress:{group_ingress_key(msg)}") if coordination else nullcontext()

    def retry_group_topic(self, batch, *, authorize=None) -> GroupHandleResult:
        """到期后只重做原群语义入口，后端在首次写入前同店家争抢接手凭证。"""
        source = load_group_topic_recovery(batch)
        with self._group_ingress_lock(source):
            return execute_group_topic_recovery(self.store, batch, route=self._route_topic,
                apply=self._apply_topic_route, trace_recorder=self._trace_recorder(), authorize=authorize)

    def _handle_message(self, msg: GroupMessage, *, trace_id: str) -> GroupHandleResult:
        """按 L1 确定性协议、通道路由、主 Agent 的优先级处理已协调的群消息。"""

        # 编号认领针对已发布看板。群友发出的新牌局条件先经过语义分流。
        l1_result = self.rule_engine.process(msg)
        if l1_result.action == "ignore":
            return GroupHandleResult(action="ignore")
        existing = protect_group_topic_source(self.store, msg, trace_id=trace_id)
        if existing is not None:
            return existing
        if l1_result.action == "claim" and l1_result.item_no is not None:
            claim = self.claim_handler.process_claim(
                msg,
                l1_result.item_no,
                trace_id=trace_id,
            )
            return GroupHandleResult(
                action="claim",
                game_id=claim.game_id,
                detail={
                    "status": claim.status,
                    "reason": claim.reason,
                    "deduplicated": claim.deduplicated,
                },
            )

        try:
            routing = self._route_topic(msg, trace_id=trace_id)
        except SemanticTopicTransportTimeout:
            batch = queue_group_topic_recovery(self.store, msg, trace_id=trace_id, at=self.clock())
            if batch is None:
                raise
            if recorder := self._trace_recorder():
                recorder.record(trace_id, "group_topic_retry_queued", {"batch_id": batch.batch_id,
                    "batch_version": batch.version, "source_message_id": msg.message_id, "room_id": msg.room_id,
                    "technical_failure": "read_timeout"})
            return GroupHandleResult(action="group_topic_retry_queued", detail={"batch_id": batch.batch_id})
        return self._apply_topic_route(msg, routing, trace_id=trace_id)

    def _trace_recorder(self):
        """从真正的运行时拿审计记录器，模拟旁录器沿用同一证据。"""
        return getattr(self.runtime, "trace_recorder", None) or getattr(
            getattr(self.runtime, "runtime", None), "trace_recorder", None)

    def _route_topic(self, msg, *, trace_id, before_record=None):
        """单独记录首个写入前的群语义阶段，其他错误不能触发同源自动重试。"""
        recorder = self._trace_recorder()
        if recorder is not None:
            recorder.record(trace_id, "group_semantic_routing_started", {})
        try:
            routing = self.intent_router.route(msg, trace_id=trace_id,
                **({"before_record": before_record} if before_record is not None else {}))
        except Exception as exc:
            # 语义分类在主循环之前执行，失败也必须保留原始来源与异常证据；否则面板
            # 只能看到 RuntimeError 类型，无法区分供应商超时与合同未恢复。只写内部trace。
            if recorder is not None:
                recorder.record(trace_id, "group_semantic_routing_error", {
                    "source_message": msg.to_dict(), "error_type": type(exc).__name__,
                    "error": str(exc), "audit": getattr(exc, "audit", None),
                    "completion_diagnostics": getattr(exc, "diagnostics", {}),
                }, level="ERROR")
            raise
        if recorder is not None:
            recorder.record(trace_id, "group_semantic_routing_completed", {"action": routing.action})
        return routing

    def _apply_topic_route(self, msg: GroupMessage, routing: RoutingDecision, *, trace_id: str) -> GroupHandleResult:
        """分类后的业务照常执行；发生异常时也不能重跑整个群入口。"""
        if routing.action == "ignore":
            return GroupHandleResult(action="ignore", detail={"topic_routing": routing.topic_routing})
        if routing.action == "register_self_recruitment":
            game = self.board_engine.register_self_recruitment(
                msg, routing.topic_routing, trace_id=trace_id, tool_gateway=self.runtime.tool_gateway,
            )
            topic = routing.topic_routing.get("topic")
            if game and topic:
                primary = game.primary_participant()
                if primary is not None:
                    self.store.bind_group_topic_customer(topic_id=topic["topic_id"], customer_id=primary.customer_id,
                        conversation_id=game.conversation_id, game_ids=[game.game_id],
                        source_message_id=msg.message_id, at=msg.sent_at)
            return GroupHandleResult(action=routing.action, game_id=game.game_id if game else None,
                detail={"topic_routing": routing.topic_routing,
                        "board_arrangement": self.store.game_board_arrangement(game.game_id) if game else None})
        if routing.action == "private_switch":
            return self._handle_private_switch(msg, routing, trace_id=trace_id)
        if routing.action == "agent_loop":
            return self._handle_agent_loop(msg, routing, trace_id=trace_id)
        raise ValueError("unsupported group routing action")

    def _handle_private_switch(
        self,
        msg: GroupMessage,
        routing: RoutingDecision,
        *,
        trace_id: str,
    ) -> GroupHandleResult:
        """用本人隔离上下文处理委托；实际发送必须等到本轮结果提供联系理由。"""
        identity = self.store.get_channel_identity(msg.channel, msg.sender_external_id)
        if identity is None or not identity.can_private_message or routing.switch_context is None:
            raise ValueError("private route has no authorized identity")
        self.store.record_channel_switch(ChannelSwitch(
            switch_id=new_id("channel_switch"), room_id=msg.room_id, customer_id=identity.customer_id,
            source_conversation_id=msg.conversation_id, source_message_id=msg.message_id,
            private_conversation_id=identity.private_conversation_id,
            trigger_summary="从群内接收本人需求，私聊继续处理。",
            created_at=self.clock(), expires_at=self.clock() + timedelta(minutes=10),
        ))
        message = self._user_input(msg, routing, identity.private_conversation_id, identity.customer_id, private=True)
        result = self.runtime.handle_user_message(message, trace_id=trace_id)
        self._bind_result(msg, routing, message, result)
        decision = routing.topic_routing["message"]["classification"]
        # 模型调用期间联系人可能撤销权限。已按私聊生成的正文即使无法送达也不能转群。
        latest_identity = self.store.get_channel_identity(msg.channel, msg.sender_external_id)
        still_private = (latest_identity is not None and latest_identity.can_private_message
                         and latest_identity.customer_id == identity.customer_id
                         and latest_identity.private_conversation_id == identity.private_conversation_id)
        # 好友群转私委托若因缺少人数/时间等关键信息进入 waiting_user 追问，
        # 在未设 no_contact 时允许私聊外发追问以继续办理；已完成且无现成可选局的新委托仍保持零外发。
        can_contact = not getattr(self.store.customers.get(identity.customer_id), "no_contact", False)
        can_deliver = still_private and result.status in {"completed", "waiting_user"} and (
            decision["intent"] not in {"delegate", "create"}
            or decision["goal_relation"] == "continue"
            or (
                can_contact
                and (
                    result.status == "waiting_user"
                    or any(self._live_option(tool) for tool in result.tool_results)
                )
            )
        )
        delivery_id = ""
        if can_deliver and result.final_reply and self._prepare_delivery(result):
            delivery_id = self.notify_dispatcher.send_private_switch_reply(
                identity, result, trace_id=trace_id, source_message=msg,
            )
        return GroupHandleResult(action="private_switch",
            detail={"private_conversation_id": identity.private_conversation_id, "topic_routing": routing.topic_routing,
                    "private_delivery_id": delivery_id,
                    "private_reply_suppressed": bool(result.final_reply and not can_deliver)})

    @staticmethod
    def _exact_options(tool) -> list:
        """只承认真实查询成功返回的精确选项，排除画像排序及未核实的备选。"""
        if tool.name == "search_current_games" and tool.called and tool.allowed and not tool.error:
            return tool.result.get("matches", [])
        return []

    def _live_option(self, tool, *, fills_table: bool = False) -> bool:
        """只凭真实精确选项联系；群兜底还须有能够补齐桌位的方案。"""
        for match in self._exact_options(tool):
            if fills_table and not (match.get("join_projection") or {}).get("would_fill_game"):
                continue
            snapshot = match["game"]
            try:
                game = self.store.require_game(snapshot["game_id"])
            except ValueError:
                continue
            if (game.status in {GameStatus.FORMING, GameStatus.INVITING} and game.remaining_seats() > 0
                    and game.updated_at.isoformat() == snapshot.get("updated_at")
                    and game.requirement.get("recruitment_mode") != "board_only"
                    and (game.expires_at is None or game.expires_at > self.clock())):
                return True
        return False

    def _handle_agent_loop(self, msg: GroupMessage, routing: RoutingDecision, *, trace_id: str) -> GroupHandleResult:
        """每位群成员拥有独立会话；只把当前原话和可验证的话题引用交给主 Agent。"""
        identity = self.store.get_channel_identity(msg.channel, msg.sender_external_id)
        sender_id = identity.customer_id if identity else f"{msg.channel}:{msg.sender_external_id}"
        conversation_id = f"group:{msg.room_id}:customer:{sender_id}"
        message = self._user_input(msg, routing, conversation_id, sender_id, private=False)
        result = self.runtime.handle_user_message(message, trace_id=trace_id)
        self._bind_result(msg, routing, message, result)
        decision = routing.topic_routing["message"]["classification"]
        # 对公开提问或委托的简短承接仍可公开回复。具体参加征询优先私下；只有
        # 无可用私聊且有补齐方案时，群内才承接这一类面向本人的征询。
        choice_reply = decision["intent"] in {"delegate", "create"} and any(
            self._exact_options(tool) for tool in result.tool_results)
        current_identity = self.store.get_channel_identity(msg.channel, msg.sender_external_id) if choice_reply else None
        allow_group_reply = not choice_reply or (
            current_identity is not None and current_identity.customer_id == sender_id
            and not current_identity.can_private_message
            and not getattr(self.store.customers.get(sender_id), "no_contact", False)
            and any(self._live_option(tool, fills_table=True) for tool in result.tool_results)
        )
        reply = result.final_reply if allow_group_reply and result.final_reply and self._prepare_delivery(result) else ""
        if reply:
            # 群回复同时保留原生复查锚点与桥接账号版本；独立看板不继承本次回复权限。
            metadata = {"trace_id": trace_id, "source_message_id": msg.message_id, "message_type": "agent_reply"}
            if revision := msg.metadata.get("agent_wechat_revision"):
                metadata["agent_wechat_revision"] = revision
                metadata["agent_wechat_account"] = msg.metadata.get("agent_wechat_account", "")
                metadata["agent_wechat_event_cursor"] = msg.metadata.get("agent_wechat_event_cursor")
            if "native_reply_source" in msg.metadata:
                metadata["native_reply_source"] = msg.metadata["native_reply_source"]
            outbound_id = self.messenger.send_group_message(msg.room_id, reply, metadata=metadata)
            self._save_group_table_reply(msg, message, result, outbound_id)
        return GroupHandleResult(action="agent_loop", reply=reply,
                                 detail={"topic_routing": routing.topic_routing})

    def _save_group_table_reply(self, msg, message, result, outbound_id):
        """将已审查且实际交付的单桌回复绑定外部消息号，不保存模型猜测的局号。"""
        if (not isinstance(outbound_id, str) or not outbound_id or outbound_id == msg.message_id
                or outbound_id.startswith(("suppressed:", "wechaty_out_", "simulation-output:"))):
            return
        confirm = getattr(self.messenger, "confirmed_group_reply_id", None)
        if callable(confirm):
            if not confirm(msg.room_id, outbound_id):
                return
        elif msg.channel.split(":", 1)[0] == "wechaty":
            # 微信适配器可能返回本地来源编号，只有明确的实际平台消息号可被引用。
            return
        from ..customer_visible_review import CUSTOMER_VISIBLE_CONTENT_REVIEW_TOOL_NAME, customer_visible_content_review_approved
        from ..domains.delivered_game_offer import seat_facts_for_reply

        review = next((tool for tool in reversed(result.tool_results)
                       if tool.name == CUSTOMER_VISIBLE_CONTENT_REVIEW_TOOL_NAME
                       and tool.result.get("review_scope") == "reply_to_user"), None)
        if review is None or not customer_visible_content_review_approved(review):
            return
        items = review.result.get("items") or []
        if (len(items) != 1 or items[0].get("recipient_id") != message.sender_id
                or items[0].get("text") != result.final_reply):
            return
        facts = items[0].get("seat_claim_evidence") or []
        if len(facts) != 1 or facts[0].get("reply_table_reference_verified") is not True:
            return
        current = seat_facts_for_reply(self.store, message, [], trace_id=result.trace_id)
        if len(current) != 1 or current[0].get("game_id") != facts[0].get("game_id"):
            return
        existing = self.store.resolve_message_reference(conversation_id=msg.conversation_id, message_id=outbound_id)
        if existing is not None and existing.conversation_id == msg.conversation_id:
            return
        self.store.register_message_reference(MessageReference(
            message_id=outbound_id, conversation_id=msg.conversation_id, business_ref_type=GROUP_TABLE_REPLY,
            business_ref_id=current[0]["game_id"], text=result.final_reply, channel=msg.channel,
            recipient_id=msg.room_id, created_at=self.clock(),
            metadata={"room_id": msg.room_id, "source_message_id": msg.message_id,
                      "source_trace_id": result.trace_id, "reference_role": "transport_response"},
        ))

    def _prepare_delivery(self, result) -> bool:
        """调用通道交付栅栏前，先在业务入口确认本轮确实需要发送。"""
        return self.prepare_reply_delivery is None or self.prepare_reply_delivery(result)

    def _user_input(self, msg, routing, conversation_id, customer_id, *, private):
        """保留消息原文、时间和来源；分类不是授权，ContextBuilder 会回查持久凭据。"""
        metadata = {
            "source": "group_private_continuation" if private else "group",
            "source_conversation_id": msg.conversation_id,
            "group_topic_source": {"channel": msg.channel, "room_id": msg.room_id,
                                   "external_user_id": msg.sender_external_id},
        }
        if not private:
            metadata.update(room_id=msg.room_id, reply_constraints=routing.reply_constraints.to_dict())
            if group_table_reply_reference(self.store, channel=msg.channel, room_id=msg.room_id,
                    conversation_id=msg.conversation_id, message_id=msg.quoted_message_id, at=msg.sent_at) is not None:
                metadata["group_table_reply_quote_id"] = msg.quoted_message_id
        return UserMessage(conversation_id=conversation_id, sender_id=customer_id, sender_name=msg.sender_name,
                           text=msg.text, message_id=msg.message_id, sent_at=msg.sent_at, metadata=metadata)

    def _bind_result(self, msg, routing, message, result):
        """保存本人任务与真实牌局引用；话题本身不创建牌局，也不更改参加状态。"""
        topic = routing.topic_routing.get("topic")
        if topic is None:
            return
        binding = selected_topic_binding(self.store, routing.topic_routing.get("message"), message.conversation_id)
        task = self.store.get_task_context(binding["task_context_id"]) if binding else None
        # 真实运行时在接收输入时已选好任务；测试替身没有任务时仍可记录通道关联。
        prior = binding
        game_ids = set(prior["game_ids"] if prior and task and prior.get("task_context_id") == task.task_context_id else [])
        game_ids.update(t.entity_id for t in result.state_transitions if t.entity_type == "game"
                        and t.entity_id in self.store.games and self.store.games[t.entity_id].has_active_participant(message.sender_id))
        self.store.bind_group_topic_customer(topic_id=topic["topic_id"], customer_id=message.sender_id,
            conversation_id=message.conversation_id, task_context_id=task.task_context_id if task else None,
            game_ids=sorted(game_ids), source_message_id=msg.message_id, allow_conversation_change=True, at=msg.sent_at)


__all__ = ["GroupMessageHandler"]
