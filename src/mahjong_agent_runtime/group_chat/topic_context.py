"""核验群输入的持久来源，向本人任务投影必要条件；话题不授予业务写权限。"""

from __future__ import annotations

from datetime import datetime, timedelta
import hashlib

from ..models import Game, now
from .projections import public_group_game_summary
from .topic_models import PUBLIC_TOPIC_FIELDS, validate_public_topic_summary


GROUP_TABLE_REPLY = 'group_table_reply'


def group_table_reply_reference(store, *, channel, room_id, conversation_id, message_id, at):
    """仅识别精确同群且已经交付的店家桌况回复，不接受索引的跨会话回退。"""
    if not all(isinstance(value, str) and value for value in (channel, room_id, conversation_id, message_id)):
        return None
    reference = store.resolve_message_reference(conversation_id=conversation_id, message_id=message_id)
    if (reference is None or reference.business_ref_type != GROUP_TABLE_REPLY or not reference.business_ref_id
            or reference.message_id != message_id or reference.conversation_id != conversation_id
            or reference.channel != channel or reference.recipient_id != room_id
            or reference.metadata.get('room_id') != room_id or not reference.text.strip()
            or reference.metadata.get('reference_role') != 'transport_response' or reference.created_at > at):
        return None
    return reference


def verified_topic_message(store, message):
    """忽略无持久凭据的外部 metadata，拒绝跨客户、跨群或改写原文的任务恢复。"""
    source = (message.metadata or {}).get('group_topic_source')
    if not isinstance(source, dict):
        return None
    channel, room = source.get('channel'), source.get('room_id')
    external = source.get('external_user_id')
    if not all(isinstance(x, str) and x for x in (channel, room, external)) or not message.message_id:
        return None
    identity = store.get_channel_identity(channel, external)
    customer = identity.customer_id if identity else f'{channel}:{external}'
    if customer != message.sender_id:
        return None
    record = store.get_group_topic_message(channel, room, customer, message.message_id)
    if not record or record['text'] != message.text or datetime.fromisoformat(record['sent_at']) != message.sent_at:
        return None
    group_conversation = f'group:{room}:customer:{customer}'
    if message.conversation_id == group_conversation:
        return record
    if not identity or not identity.can_private_message or message.conversation_id != identity.private_conversation_id:
        return None
    # 身份允许私聊不等于本条询局应转私聊；验证持久分类及既有个人绑定，防止 metadata 擅改通道。
    classification = record['classification']
    if classification.get('intent') in {'delegate', 'create', 'claim'}:
        return record
    if record.get('topic_id') and classification.get('goal_relation') == 'continue':
        bindings = store.list_group_topic_customer_bindings(record['topic_id'], customer)
        if any(b['conversation_id'] == message.conversation_id and b.get('task_context_id')
               and b['task_context_id'] == classification.get('task_context_id') for b in bindings):
            return record
    return None


def selected_topic_binding(store, record, conversation_id):
    """只接受本人已绑定的目标；重复接收同一消息时恢复第一次选择的任务。"""
    if not record or not record.get('topic_id'):
        return None
    bindings = store.list_group_topic_customer_bindings(record['topic_id'], record['customer_id'])
    exact = [b for b in bindings if b['conversation_id'] == conversation_id
             and b.get('source_message_id') == record['message_id'] and b.get('task_context_id')]
    if exact:
        return exact[0]
    selected = record['classification'].get('task_context_id')
    if record['classification'].get('goal_relation') != 'continue' or not selected:
        return None
    return next((b for b in bindings if b.get('task_context_id') == selected
                 and b['conversation_id'] == conversation_id), None)


def _own_constraints(row):
    """只投影强类型个人条件，原文、自由备注与身份字段不会借分类记录混入上下文。"""
    value = row['classification'].get('constraints', {})
    if not isinstance(value, dict):
        return {}
    result = {}
    for key in PUBLIC_TOPIC_FIELDS:
        if key in value:
            try:
                result.update(validate_public_topic_summary({key: value[key]}))
            except (ValueError, TypeError):
                continue
    party_size = value.get('party_size')
    if type(party_size) is int and 1 <= party_size <= 4:
        result['party_size'] = party_size
    for key in ('planned_start_at', 'latest_arrival_at', 'latest_wait_at', 'end_at'):
        stamp = value.get(key)
        if isinstance(stamp, str):
            try:
                parsed = datetime.fromisoformat(stamp)
                if parsed.tzinfo is not None:
                    result[key] = stamp
            except ValueError:
                continue
    if value.get('source_message_id') == row['message_id']:
        result['source_message_id'] = row['message_id']
    return result


def member_dm_reference_projection(store, message, *, at=None, room_policy=None):
    """本人私聊才可按可信身份读取群来源，投影仅用于辨别指代，不进入授权证据。"""
    meta = message.metadata or {}
    origin = meta.get('_member_dm_identity')
    if (not isinstance(origin, dict) or meta.get('is_room') is not False or meta.get('self_message') is not False
            or meta.get('source') == 'group' or meta.get('group_topic_source') or meta.get('internal_event')
            or meta.get('system_trigger') or meta.get('input_source') == 'system_trigger'):
        return None
    allowed_rooms = origin.get('allowed_room_ids')
    if not isinstance(allowed_rooms, list) or not allowed_rooms or not all(isinstance(r, str) for r in allowed_rooms):
        return None
    if room_policy is not None:
        allowed_rooms = sorted(set(allowed_rooms).intersection(room_policy(message)))
        if not allowed_rooms:
            return None
    identity = store.get_channel_identity(origin.get('channel'), origin.get('external_user_id'))
    # 渠道入站可能仍用外部账号作 sender_id。查询始终使用持久映射中的稳定客户 ID。
    if identity is None or identity.private_conversation_id != message.conversation_id:
        return None
    bridge_scope = identity.channel.removeprefix('wechaty:bridge:') if identity.channel.startswith('wechaty:bridge:') else ''
    channel_sender = f'{bridge_scope}:{identity.external_user_id}' if bridge_scope else identity.external_user_id
    if message.sender_id not in (identity.customer_id, channel_sender):
        return None
    account = origin.get('account_id', '')
    if not isinstance(account, str) or (identity.channel == 'agent-wechat' and not account):
        return None
    clock = at or now()
    rows = store.list_member_dm_reference_sources(identity, since=clock-timedelta(hours=24),
                                                  until=min(clock, message.sent_at), allowed_rooms=allowed_rooms, account=account)
    items = []
    for row in rows:
        # 群名可能是成员名拼接的自动标题，用稳定群代号区分来源，原消息号只留在审计账本。
        room_ref = hashlib.sha256(f"{row['channel']}\0{row['room_id']}".encode()).hexdigest()[:16]
        # 群友交流只说明提到的玩法，即使分类结果附带时间等字段，也不能变成本人意向。
        discussion = row['intent'] == 'member_discussion'
        facts = {} if discussion else _own_constraints(row)
        facts.pop('source_message_id', None)
        for key in ('planned_start_at', 'latest_arrival_at', 'latest_wait_at', 'end_at'):
            if key in facts:
                facts[key] = datetime.fromisoformat(facts[key]).isoformat()
        items.append({'room_ref': room_ref, 'sent_at': row['member_dm_sent_at'], 'topic': row['intent'],
                      'conditions': facts,
                      **({'discussed_subject': row['discussed_subject']} if discussion and row['discussed_subject'] else {})})
    if not items:
        return None
    return {'source_role': 'own_public_group_reference', 'items': items,
            'contract': '仅供理解本人当前私聊的指代。discussed_subject 只说明本人公开提到的玩法。'
                        '不同群代号代表不同来源，指代不清先问本人。'
                        '任何来源均不授予占座、建局、改局或外发权限。'}


def _own_goal_sources(store, record, selected, at):
    """按持久来源绑定收集本人目标，不按同 topic 或时间邻近推定属于同一需求。

    群转私聊新建上下文时，委托消息仍精确引用原群任务；只沿该明确关系继承结构条件。
    递归范围有界，旧于窗口的事实仍由原任务 checkpoint 保存，不拷贝群原文到私聊历史。
    """
    topic_id, customer_id = record['topic_id'], record['customer_id']
    bindings = store.list_group_topic_customer_bindings(topic_id, customer_id)
    owned = {}
    for binding in bindings:
        task_id = binding.get('task_context_id')
        context = store.get_task_context(task_id) if task_id else None
        if context and context.customer_id == customer_id and context.conversation_id == binding['conversation_id']:
            owned.setdefault(task_id, set()).add(binding.get('source_message_id'))
    if selected not in owned:
        return [record], []
    candidates = store.list_group_topic_customer_messages(topic_id, customer_id, limit=30)
    candidates = [row for row in candidates if datetime.fromisoformat(row['sent_at']) <= at]
    target_ids, visited = {selected}, set()
    rows = {record['source_key']: record}
    while target_ids - visited:
        task_id = next(iter(target_ids - visited))
        visited.add(task_id)
        for row in candidates:
            if row['message_id'] not in owned[task_id]:
                continue
            rows[row['source_key']] = row
            prior = row['classification'].get('task_context_id')
            if row['classification'].get('goal_relation') == 'continue' and prior in owned:
                target_ids.add(prior)
    games = list(dict.fromkeys(g for b in bindings if b.get('task_context_id') == selected for g in b['game_ids']))
    ordered = sorted(rows.values(), key=lambda row: (datetime.fromisoformat(row['sent_at']), row['message_id']))
    return ordered[-6:], games


def _verified_board_target(store, record, *, require_delivered=False, exact_game_id=None, require_sole_quote=False):
    """从路由记录复核当时的快照。只有回复审查可用同轮唯一实查结果补足缺失引用。"""
    classification = record['classification']
    reference = classification.get('board_reference')
    source = (classification.get('routing_audit') or {}).get('board_source') or {}
    if source.get('reference_status') not in {'quoted', 'latest'}:
        return None
    snapshot_id = source.get('snapshot_id')
    if not snapshot_id:
        return None
    if reference is None:
        if exact_game_id is None or 'board_reference' in classification:
            return None
        display_no = None
    elif isinstance(reference, dict) and reference.get('snapshot_id') == snapshot_id and type(reference.get('display_no')) is int:
        display_no = reference['display_no']
    else:
        return None
    snapshot = store.get_board_snapshot(snapshot_id)
    if snapshot is None or snapshot.room_id != record['room_id']:
        return None
    if require_delivered and (not snapshot.external_message_id
            or snapshot.external_message_id != source.get('board_message_id')
            or snapshot.created_at > datetime.fromisoformat(record['sent_at'])):
        return None
    if require_sole_quote:
        inbound = ((classification.get('audit') or {}).get('input') or {}).get('message') or {}
        if (classification.get('intent') != 'query' or source['reference_status'] != 'quoted'
                or len(snapshot.items) != 1 or inbound.get('quoted_message_id') != snapshot.external_message_id
                or inbound.get('message_id') != record['message_id']):
            return None
    items = [item for item in snapshot.items
             if (item.item_no == display_no if display_no is not None else item.game_id == exact_game_id)]
    if len(items) != 1:
        return None
    item, = items
    if exact_game_id is not None and item.game_id != exact_game_id:
        return None
    try:
        game = store.require_game(item.game_id)
    except (KeyError, ValueError):
        game = None
    return {'snapshot_id': snapshot_id, 'display_no': item.item_no, 'reference_status': source['reference_status'],
            'game': public_group_game_summary(game) if game is not None else {'status': 'missing'}}


def verified_group_board_reply_game_id(store, message, *, exact_game_id=None):
    """核实原桌来自同群已送达的看板。没有查局时只接受实际引用、且已选定的单桌快照。"""
    metadata = message.metadata or {}
    if (metadata.get('source') != 'group' or metadata.get('internal_event') or metadata.get('system_trigger')
            or metadata.get('input_source') == 'system_trigger'):
        return None
    record = verified_topic_message(store, message)
    if (record is None or metadata.get('room_id') != record['room_id']
            or message.conversation_id != f"group:{record['room_id']}:customer:{record['customer_id']}"):
        return None
    target = _verified_board_target(store, record, require_delivered=True, exact_game_id=exact_game_id,
                                    require_sole_quote=exact_game_id is None)
    return target['game'].get('game_id') if target else None


def verified_group_reply_table(store, message) -> Game | None:
    """按本条原始引文读取原局当前状态。识别此桌仅供答复使用，不授予报名或改局权限。"""
    metadata = message.metadata or {}
    quoted_id = metadata.get('group_table_reply_quote_id')
    if (not quoted_id or metadata.get('source') != 'group' or metadata.get('internal_event')
            or metadata.get('system_trigger') or metadata.get('input_source') == 'system_trigger'):
        return None
    record = verified_topic_message(store, message)
    if (record is None or metadata.get('room_id') != record['room_id']
            or message.conversation_id != f"group:{record['room_id']}:customer:{record['customer_id']}"):
        return None
    inbound = ((record['classification'].get('audit') or {}).get('input') or {}).get('message') or {}
    if inbound.get('quoted_message_id') != quoted_id or inbound.get('message_id') != message.message_id:
        return None
    reference = group_table_reply_reference(store, channel=record['channel'], room_id=record['room_id'],
        conversation_id=metadata.get('source_conversation_id'), message_id=quoted_id, at=message.sent_at)
    if reference is not None:
        try:
            return store.require_game(reference.business_ref_id)
        except (KeyError, ValueError):
            return None
    return None


def verified_board_claim_reference(store, message):
    """只给当前来源的报名动作绑定一桌；存在引用但已无法核验时，明确保留阻断信号。"""
    record = verified_topic_message(store, message)
    if record is None or record['classification'].get('intent') != 'claim':
        return None
    if 'board_reference' not in record['classification']:
        return None
    target = _verified_board_target(store, record)
    return {'game_id': target['game'].get('game_id') if target is not None else None}


def topic_context_projection(store, message):
    """只输出本人条件和来源引用；公共卡片不能覆盖个人事实，也不能代表建局授权。"""
    record = verified_topic_message(store, message)
    if record is None:
        return None
    classification = record['classification']
    rows, game_ids = [record], []
    if record.get('topic_id') and classification.get('goal_relation') == 'continue':
        rows, game_ids = _own_goal_sources(store, record, classification.get('task_context_id'), message.sent_at)
    if record.get('topic_id') and classification.get('intent') in {'delegate', 'create'}:
        bindings = store.list_group_topic_customer_bindings(record['topic_id'], record['customer_id'])
        games = store.games
        registered_ids = [game_id for b in bindings
            if b['conversation_id'] == message.conversation_id for game_id in b['game_ids']
            if game_id in games and games[game_id].has_active_participant(record['customer_id'])]
        game_ids = list(dict.fromkeys(game_ids + registered_ids))
    facts = [{'source_message_id': row['message_id'], 'sent_at': row['sent_at'], 'constraints': _own_constraints(row)}
             for row in rows]
    context = {'topic_id': record.get('topic_id'), 'intent': classification['intent'],
               'goal_relation': classification.get('goal_relation'), 'related_game_ids': game_ids,
               'own_condition_sources': facts,
               'contract': '分类与条件是当前用户原话的解释建议，不是执行授权或已完成状态。询局不占座、不自动建局。明确委托后，若本人已登记的related_game_ids可定位原局，应按原局查找补位、复用看板，不另建一桌。board_only自招局只安排群看板，画像排序不证明有符合条件的人。条件冲突以本轮原话和数据库事实核对，无法确定目标时先澄清。没有具体可参加选项的全新群转私聊委托，完成实际工作后使用silent；群内承接可简短反馈或静默。面向个人的参加征询优先私聊。只有明确能补齐的具体选项且无法私聊，才考虑在原群用公开昵称简短征询本人，或请本人主动联系店方。只提公开局况，勿公开其他人的身份或通道偏好。'}
    board_target = _verified_board_target(store, record)
    if board_target is not None:
        context['board_target'] = board_target
        context['contract'] += (
            'board_target是本条引用编号对应的唯一看板条目，game是其当前公开局况。'
            '明确报名时按本条原话的个人条件查询并核对同一个game_id，仍须真实工具权限和落库。'
            '这一桌满了、已不可用或条件不合时，说明或澄清；没有新的明确同意，不得替客户选另一桌。'
        )
    if quoted_table := verified_group_reply_table(store, message):
        context['quoted_table_reply'] = public_group_game_summary(quoted_table)
        context['contract'] += 'quoted_table_reply是这条来话实际引用的店家回复所指同一桌的当前公开局况。历史看板只定位原桌，席位以当前状态为准。'
    return context
