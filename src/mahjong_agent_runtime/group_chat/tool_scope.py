"""将经持久来源验证的只读询局边界转成工具权限，不参与自然语言识别。"""

from ..models import UserMessage
from .topic_context import verified_topic_message


def is_full_table_notice_trigger(message: UserMessage) -> bool:
    """按运行时系统消息协议识别满桌通知，普通来话的相同内容不进入该范围。"""
    metadata = message.metadata if isinstance(message.metadata, dict) else {}
    trigger = metadata.get("system_trigger")
    return (
        metadata.get("input_source") == "system_trigger" and isinstance(trigger, dict)
        and trigger.get("trigger_type") == "group_game_full"
        and message.message_id == f"system-trigger:{trigger.get('trigger_id')}"
    )


def waiting_match_notice_game(message: UserMessage) -> dict | None:
    """只从有系统凭据的候补通知读取唯一对应桌，普通顾客文字不能指定。"""
    metadata = message.metadata
    trigger = metadata.get("system_trigger")
    if (metadata.get("input_source") == "system_trigger" and isinstance(trigger, dict)
            and trigger.get("trigger_type") == "waiting_demand_match_found"
            and message.message_id == f"system-trigger:{trigger.get('trigger_id')}"
            and isinstance(game := trigger.get("game"), dict)):
        return game
    return None


def unresolved_topic_target(store, record):
    """判断持久分类是否缺少可验证的本人目标；不解释原话，也不按最近任务补空引用。"""
    classification = record['classification']
    if classification.get('intent')=='uncertain' or classification.get('goal_relation')=='uncertain' or classification.get('topic_action')=='uncertain':
        return True
    if classification.get('intent') not in {'update','cancel'}:
        return False
    selected = classification.get('task_context_id')
    topic_id = record.get('topic_id')
    if classification.get('goal_relation')!='continue' or not topic_id or not selected:
        return True
    context = store.get_task_context(selected)
    if context is None or context.customer_id != record['customer_id']:
        return True
    return not any(binding.get('task_context_id')==selected and binding['conversation_id']==context.conversation_id
                   for binding in store.list_group_topic_customer_bindings(topic_id,record['customer_id']))


def tool_execution_scope(store, message):
    """查询或目标不确定时允许读取与记录本人上下文，拒绝占座、建局及外发副作用。"""
    if is_full_table_notice_trigger(message):
        # 成局是在可信事实下通知已占席者，不能借该收件人的会话另开任何业务动作。
        return "full_table_notice_read_only"
    if waiting_match_notice_game(message) is not None:
        return "waiting_match_notice_read_only"
    # 只有合并转发卡片时，卡片中的第三人没有以当前客户身份调用任何工具的权限。
    if message.metadata.get("_trusted_forwarded_reference_only") is True:
        return "forwarded_reference_only"
    # 图片或表情单独发来时只提供观察资料。
    if message.metadata.get("_trusted_visual_observation_only") is True:
        return "visual_read_only"
    record = verified_topic_message(store, message)
    if record and (record['classification'].get('intent')=='query' or unresolved_topic_target(store,record)):
        return 'query_only'
    return None
