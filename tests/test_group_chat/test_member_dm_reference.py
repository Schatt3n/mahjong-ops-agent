"""用两种事实源验证群发言只可单向供本人私聊指代，并保留来源失效语义。"""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from mahjong_agent_runtime import InMemoryAgentStore, SQLiteAgentStore, UserMessage
from mahjong_agent_runtime.group_chat.models import ChannelIdentity, GroupRoomPolicy
from mahjong_agent_runtime.group_chat.topic_context import member_dm_reference_projection
from mahjong_agent_runtime.group_chat.topic_service import TopicRoutingService
from mahjong_agent_runtime.group_chat.topic_models import GroupReferenceRecall
from topic_test_helpers import FixedTopicClassifier

APP_PATH = Path(__file__).resolve().parents[2] / 'scripts/agent_runtime_app.py'
SPEC = importlib.util.spec_from_file_location('app_for_member_dm_tests', APP_PATH)
app = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(app)

STAMP = datetime(2026, 12, 10, 4, tzinfo=timezone.utc)
ROOM = 'first@chatroom'
OTHER = 'second@chatroom'
CHANNEL = 'agent-wechat'


@pytest.fixture(params=['memory', 'sqlite'])
def store(request, tmp_path):
    value = InMemoryAgentStore() if request.param == 'memory' else SQLiteAgentStore(tmp_path/'group.sqlite')
    for customer in ('a', 'b'):
        value.upsert_channel_identity(ChannelIdentity(channel=CHANNEL, external_user_id=customer, customer_id=customer,
            public_name='同一个昵称', private_conversation_id=f'wechaty:contact:{customer}'))
    yield value
    if request.param == 'sqlite':
        value._connection.close()


def policy(store, room=ROOM, **kwargs):
    return store.upsert_group_room_policy(GroupRoomPolicy(room_id=room, channel=CHANNEL, **kwargs))


def private(customer='a', rooms=(ROOM, OTHER)):
    return UserMessage(conversation_id=f'wechaty:contact:{customer}', sender_id=customer, sender_name='同一个昵称',
        text='群里说的那桌呢', message_id='dm-id', sent_at=STAMP, metadata={'is_room': False, 'self_message': False,
        '_member_dm_identity': {'channel': CHANNEL, 'external_user_id': customer, 'allowed_room_ids': list(rooms), 'account_id': 'operator'}})


def record(store, message_id, *, customer='a', room=ROOM, age=1, plain=True):
    stamp = STAMP - timedelta(hours=age)
    store.record_group_topic_message(channel=CHANNEL, room_id=room, customer_id=customer, message_id=message_id,
        text=f'不能投影的本人原文 {message_id} 中提到他人和私人原因', sent_at=STAMP, intent='query', public_summary={},
        member_dm_external_id=customer if plain else None, member_dm_sent_at=stamp, member_dm_account='operator',
        classification={'constraints': {'game_type': 'hangzhou_mahjong', 'source_message_id': message_id,
            'private_notes': '第三人私事', 'time_window': {'start': '17:00'}}, 'reasoning': '绝密解释'})


def test_private_identity_and_both_opt_ins_are_required(store):
    original = policy(store)
    record(store, 'm')
    dm = private()
    project = lambda message: member_dm_reference_projection(store, message, at=STAMP)
    assert original.allow_member_dm_reference is False
    assert project(dm) is None
    policy(store, managed=False, allow_member_dm_reference=True)
    assert project(dm) is None
    policy(store, allow_member_dm_reference=True)
    wrong_account = private()
    wrong_account.metadata['_member_dm_identity']['account_id'] = 'other-operator'
    assert project(wrong_account) is None
    store.revoke_group_topic_reference(GroupReferenceRecall(CHANNEL, ROOM, 'a', 'm', 'other-operator'))
    assert project(dm)['items'][0]['conditions'] == {'game_type': 'hangzhou_mahjong', 'time_window': {'start': '17:00'}}
    assert project(private('b')) is None
    assert project(private(rooms=[])) is None
    assert project(replace(dm, conversation_id='wechaty:contact:b')) is None
    for bad in ({'is_room': True}, {'self_message': True}, {'source': 'group'}, {'internal_event': True},
                {'_member_dm_identity': {}}, {'group_topic_source': {'room_id': ROOM}}):
        assert project(replace(dm, metadata={**dm.metadata, **bad})) is None
    policy(store)
    assert project(dm) is None


@pytest.mark.parametrize('channel,scope', [(CHANNEL, ''), ('wechaty:bridge:secondary', 'secondary:')])
def test_channel_account_can_map_to_distinct_stable_customer(store, channel, scope):
    store.upsert_group_room_policy(GroupRoomPolicy(room_id=ROOM, channel=channel, allow_member_dm_reference=True))
    dm = private()
    dm.sender_id = scope + 'a'
    dm.conversation_id = 'wechaty:contact:' + dm.sender_id
    dm.metadata['_member_dm_identity']['channel'] = channel
    dm.metadata['_member_dm_identity']['account_id'] = 'operator' if channel == CHANNEL else ''
    store.upsert_channel_identity(ChannelIdentity(channel=channel, external_user_id='a', customer_id='stable',
        public_name='同一个昵称', private_conversation_id=dm.conversation_id))
    store.record_group_topic_message(channel=channel, room_id=ROOM, customer_id='stable', message_id='original',
        text='本人公开简短讨论', sent_at=STAMP, intent='member_discussion',
        member_dm_external_id='a', member_dm_sent_at=STAMP, member_dm_account='operator' if channel == CHANNEL else '')
    assert member_dm_reference_projection(store, dm, at=STAMP)['items'][0]['topic'] == 'member_discussion'
    assert member_dm_reference_projection(store, private('b'), at=STAMP) is None
    store.upsert_channel_identity(ChannelIdentity(channel=channel, external_user_id='a', customer_id='replacement',
        public_name='同一个昵称', private_conversation_id=dm.conversation_id))
    assert member_dm_reference_projection(store, dm, at=STAMP) is None


def test_three_latest_valid_sources_across_rooms_and_scoped_tombstones(store):
    for room in (ROOM, OTHER):
        policy(store, room, allow_member_dm_reference=True)
    for msg, room, age in [('old', ROOM, 25), ('at-cutoff', ROOM, 24), ('third', OTHER, 5),
                           ('second', OTHER, 4), ('first', ROOM, 2), ('future', ROOM, -1)]:
        record(store, msg, room=room, age=age)
    record(store, 'recalled-before-classification', room=OTHER, age=0.2, plain=False)
    store.revoke_group_topic_reference(GroupReferenceRecall(CHANNEL, ROOM, 'a', 'recalled-before-classification', 'operator'))
    record(store, 'recalled-before-classification', age=0.1)
    record(store, 'same-nickname', customer='b', age=0.1)
    dm = private()
    def items(at):
        value = member_dm_reference_projection(store, replace(dm, sent_at=at), at=at)
        return value['items'] if value else []
    rows = items(STAMP)
    stamps = [datetime.fromisoformat(r['sent_at']) for r in rows]
    assert stamps == [STAMP - timedelta(hours=h) for h in (2, 4, 5)]
    assert rows[0]['room_ref'] != rows[1]['room_ref'] == rows[2]['room_ref']
    assert all(set(r) == {'room_ref', 'sent_at', 'topic', 'conditions'} for r in rows)
    for secret in ('不能投影', '第三人私事', '绝密解释', '@chatroom', 'source_message_id', 'recalled-before-classification'):
        assert secret not in str(rows)
    for _ in range(2):
        store.revoke_group_topic_reference(GroupReferenceRecall(CHANNEL, OTHER, 'a', 'second', 'operator'))
    assert store.get_group_topic_message(CHANNEL, OTHER, 'a', 'second')['text']
    assert datetime.fromisoformat(items(STAMP)[-1]['sent_at']) == STAMP-timedelta(hours=24)
    assert not items(STAMP+timedelta(hours=26))


def test_trusted_ingress_classification_and_physical_recall(store, monkeypatch):
    runtime = SimpleNamespace(store=store)
    monkeypatch.setattr(app, 'get_runtime', lambda: runtime)
    monkeypatch.setattr(app, 'configured_wechaty_managed_rooms', lambda: {
        'room_ids': {ROOM}, 'member_dm_reference_room_ids': {ROOM}})
    monkeypatch.setattr(app, 'wechaty_observe_only_room_hits', lambda p: [])
    dm = private()
    store.append_user_turn(replace(dm, text='不得反向进入群分类的私聊秘密'), 'dm')
    raw = {'id': 'good', 'accountId': 'operator', 'account_id': 'operator', 'threadId': ROOM, 'senderId': 'a',
           'type': 1, 'direction': 'incoming', 'createdAt': (STAMP-timedelta(hours=3)).isoformat()}
    payload = {'is_room': True, 'self_message': False, 'sender_id': 'a', 'platform_name': CHANNEL,
               'conversation_id': f'wechaty:room:{ROOM}', 'message_type': 7, 'room': {'id': ROOM, 'topic': '成员名拼接'},
               'message_id': 'good', 'source_message_id': 'good', 'payload': raw}
    class CheckedClassifier(FixedTopicClassifier):
        def classify(self, **kwargs):
            assert '私聊秘密' not in str(kwargs)
            result = super().classify(**kwargs)
            result['constraints'] = {'game_type': 'sichuan_mahjong'}
            return result
    service = TopicRoutingService(store, CheckedClassifier())
    for message_id, extra in [('good', {}), ('quote', {'quote': {'embeddedText': '第三人私事'}}),
                              ('forward', {'chatHistory': {'items': [{'body': '第三人私事'}]}}),
                              ('mention', {'mentions': {'members': ['b']}}), ('unknown-time', {'createdAt': None})]:
        row = {**payload, 'message_id': message_id, 'source_message_id': message_id,
               'payload': {**raw, 'id': message_id, **extra}}
        inbound = replace(dm, conversation_id=row['conversation_id'], message_id=message_id,
                          metadata={'text_source': 'text'}, text='本人公开聊川麻')
        group = app.build_managed_group_message(runtime, row, inbound, channel=CHANNEL)
        service.classify(group, trace_id=message_id)
        stored = store.get_group_topic_message(CHANNEL, ROOM, 'a', message_id)
        assert ('member_dm_external_id' in stored) is (message_id == 'good')
    projected = member_dm_reference_projection(store, dm, at=STAMP)
    assert len(projected['items']) == 1
    assert projected['items'][0]['conditions'] == {'game_type': 'sichuan_mahjong'}
    recall = {**payload, 'message_id': 'recall-event', 'source_message_id': 'recall-event', 'target_message_id': 'good',
              'event_type': 'message_recalled', 'payload': {**raw, 'recall': {'observedAt': STAMP.isoformat()}}}
    app.route_channel_raw_to_agent({**recall, 'sender_id': 'b'}, channel=CHANNEL, trace_id='forged')
    assert member_dm_reference_projection(store, dm, at=STAMP) == projected
    assert app.route_channel_raw_to_agent(recall, channel=CHANNEL, trace_id='recall')['audit']['reason'] == 'group_reference_recalled'
    assert member_dm_reference_projection(store, dm, at=STAMP) is None


@pytest.mark.parametrize('fields', [
    {'message_type': 4},
    {'payload': {'chatHistory': {'items': []}}},
    {'payload': {'quote': {'appMessageType': 19}}},
    {'text': '<msg><appmsg><type>19</type></appmsg></msg>'},
    {'text': '<msg><appmsg><type>57</type><refermsg><content><![CDATA[<msg><appmsg><type>19</type>'
             '</appmsg></msg>]]></content></refermsg></appmsg></msg>'},
])
def test_puppet_group_forwarded_cards_and_quotes_stop_before_any_agent(fields):
    payload = {'is_room': True, 'room': {'id': '@@puppet'}, 'message_type': 7, **fields}
    assert app.route_channel_raw_to_agent(payload, channel='wechaty', trace_id='card')['audit']['reason'] == 'forwarded_chat_history'
    assert not app._wechaty_group_forwarded_card({'is_room': True, 'message_type': 7, 'text': '普通本人发言'})


@pytest.mark.parametrize('late_source', [False, True], ids=['existing', 'reordered'])
def test_async_ack_revokes_physical_source_even_across_identity_changes(store, monkeypatch, tmp_path, late_source):
    # 群工作线程尚未领取；直接读本人的私聊投影，验证入队与失效是同一提交。
    monkeypatch.setattr(app, 'channel_raw_log_path', lambda channel: tmp_path / 'raw.jsonl')
    monkeypatch.setattr(app, 'TRACE_PATH', tmp_path / 'trace.jsonl')
    policy(store, allow_member_dm_reference=True)
    dm = private()
    identity = store.get_channel_identity(CHANNEL, 'a')
    if not late_source:
        record(store, 'original')
        assert member_dm_reference_projection(store, dm, at=STAMP) is not None
    store.upsert_channel_identity(replace(identity, customer_id='temporary'))
    event = {'event_type': 'message_recalled', 'message_id': 'recall-receipt', 'source_message_id': 'recall-receipt',
        'is_room': True, 'self_message': False, 'platform_name': CHANNEL, 'target_message_id': 'original',
        'conversation_id': f'wechaty:room:{ROOM}', 'room': {'id': ROOM}, 'sender_id': 'a',
        'payload': {'id': 'original', 'threadId': ROOM, 'senderId': 'a', 'direction': 'incoming',
                    'accountId': 'operator', 'account_id': 'operator', 'recall': {'observedAt': STAMP.isoformat()}}}
    runtime = SimpleNamespace(store=store)
    assert app.queue_agent_wechat_raw(runtime, event)['accepted'] is True
    assert store.next_channel_ingress(set())['source_message_id'] == 'recall-receipt'
    assert app.queue_agent_wechat_raw(runtime, event)['deduplicated'] is True
    store.upsert_channel_identity(identity)
    if late_source:
        record(store, 'original')
    assert member_dm_reference_projection(store, dm, at=STAMP) is None
    assert store.get_group_topic_message(CHANNEL, ROOM, 'a', 'original')['text']
    record(store, 'original', customer='b')
    assert member_dm_reference_projection(store, private('b'), at=STAMP) is not None


def test_observe_keywords_rechecked_by_account_on_queued_dm_and_room_rename(store, monkeypatch, tmp_path):
    """群事件尚未消费也可收窄缓冲中的私聊范围，同一群号的另一账号标题不能覆盖。"""
    from functools import partial

    observe = {'room_ids': set(), 'topic_keywords': set()}
    monkeypatch.setattr(app, 'configured_wechaty_observe_only_rooms', lambda: observe)
    monkeypatch.setattr(app, 'configured_wechaty_managed_rooms', lambda: {
        'room_ids': {ROOM, OTHER}, 'member_dm_reference_room_ids': {ROOM, OTHER}})
    monkeypatch.setattr(app, 'agent_wechat_group_permission_rule', lambda *args: {})
    monkeypatch.setattr(app, 'TRACE_PATH', tmp_path / 'trace.log')
    monkeypatch.setattr(app, 'channel_raw_log_path', lambda channel: tmp_path / 'raw.jsonl')
    runtime = SimpleNamespace(store=store)
    dm = private()
    dm.metadata['channel'] = CHANNEL
    allowed_now = partial(app.allowed_member_dm_room_ids, store=store)
    for room in (ROOM, OTHER):
        policy(store, room, allow_member_dm_reference=True)
        record(store, 'm' + room, room=room)
    dm.metadata['_member_dm_identity']['allowed_room_ids'] = allowed_now(dm)
    def enqueue(room, topic, source, account='operator'):
        app.queue_agent_wechat_raw(runtime, {'is_room': True, 'room': {'id': room, 'topic': topic},
            'message_id': source, 'sender_id': 'a', 'conversation_id': f'wechaty:room:{room}',
            'payload': {'account_id': account, 'accountId': account, 'threadId': room}})
    def references():
        result = member_dm_reference_projection(store, dm, at=STAMP, room_policy=allowed_now)
        return result['items'] if result else []
    enqueue(ROOM, '周末 Live 群', 'first-name')
    enqueue(OTHER, '东城牌友群', 'other-name')
    first, second = references()
    observe['topic_keywords'].add('lIvE')
    assert allowed_now(dm) == [OTHER]
    assert len(references()) == 1
    assert references()[0]['room_ref'] in {first['room_ref'], second['room_ref']}
    enqueue(OTHER, '私密 LIVE 观察群', 'renamed')
    enqueue(OTHER, '另一账号的普通群', 'different-account', account='other-operator')
    assert references() == []
    enqueue(OTHER, '', 'unknown-title')
    assert references() == []
    enqueue(OTHER, '东城公开群', 'restored-title')
    assert len(references()) == 1 and '东城' not in str(references())


def test_member_discussion_uses_own_confirmed_subject_without_personal_conditions(store):
    policy(store, allow_member_dm_reference=True)
    # 别人先谈川麻换三张，测试分类器把同一份公开摘要也给了接话者的后续两句。
    summary = {'game_type': 'sichuan_mahjong', 'ruleset': '换三张', 'time_window': {'start': '17:00'}}
    def discuss(customer, source, text, age, previous=None):
        kwargs = ({'topic_id': previous['topic']['topic_id'], 'expected_version': previous['topic']['version']}
                  if previous else {})
        stamp = STAMP - timedelta(minutes=age)
        return store.record_group_topic_message(
            channel=CHANNEL, room_id=ROOM, customer_id=customer, message_id=source,
            text=text, sent_at=stamp, intent='member_discussion', public_summary=summary,
            classification={'constraints': {}, 'public_summary': summary}, member_dm_external_id=customer,
            member_dm_sent_at=stamp, member_dm_account='operator', **kwargs)

    starter = discuss('b', 'starter', '我想约五点川麻换三张。', 8)
    own_variant = discuss('a', 'own-variant', '川麻换三张怎么玩呀？', 5, starter)
    own_game = discuss('a', 'own-game', '我问的就是川麻。', 4, own_variant)
    discuss('a', 'any-topic', '那大家怎么看？', 3, own_game)
    items = member_dm_reference_projection(store, private(), at=STAMP)['items']
    assert [item.get('discussed_subject') for item in items] == [
        None, {'game_type': 'sichuan_mahjong'}, {'game_type': 'sichuan_mahjong', 'ruleset': '换三张'},
    ]
    assert all(item['topic'] == 'member_discussion' and item['conditions'] == {} for item in items)
    for private_value in ('五点', '17:00', '怎么玩', '想约', '怎么看', 'own-game', 'starter'):
        assert private_value not in str(items)
