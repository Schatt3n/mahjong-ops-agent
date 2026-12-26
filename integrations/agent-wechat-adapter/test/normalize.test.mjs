import test from 'node:test'
import assert from 'node:assert/strict'
import {
  buildChannelPayload,
  conversationIdForThread,
  replyIdempotencyKey,
  sendIdempotencyKey,
  shouldForwardMessage,
  toWechatyType,
} from '../src/normalize.mjs'

test('原生类型映射到 Wechaty 枚举', () => {
  assert.equal(toWechatyType({ type: 1 }), 7)
  assert.equal(toWechatyType({ type: 3 }), 6)
  assert.equal(toWechatyType({ type: 10000 }), 0)
  assert.equal(toWechatyType({ type: 49, appMessageType: 57 }), 7)
  assert.equal(toWechatyType({ type: 49, appMessageType: 6 }), 1)
  assert.equal(toWechatyType({ type: 999 }), null)
})

test('会话 id 复用 wechaty 命名空间', () => {
  assert.equal(conversationIdForThread('wxid_abc'), 'wechaty:contact:wxid_abc')
  assert.equal(conversationIdForThread('123@chatroom'), 'wechaty:room:123@chatroom')
})

test('默认过滤自消息与系统消息', () => {
  const base = { id: 'm1', threadId: 'wxid_a', type: 1, direction: 'incoming' }
  assert.equal(shouldForwardMessage(base), true)
  assert.equal(shouldForwardMessage({ ...base, direction: 'outgoing' }), false)
  assert.equal(shouldForwardMessage({ ...base, type: 10000 }), false)
  assert.equal(shouldForwardMessage({ ...base, direction: 'outgoing' }, { forwardSelfMessages: true }), true)
  assert.equal(shouldForwardMessage({ ...base, id: '' }), false)
})

test('群消息载荷保留 topic 与发送者 id', () => {
  const payload = buildChannelPayload({
    message: {
      id: 'm2',
      threadId: '123@chatroom',
      senderId: 'wxid_sender',
      body: '晚上三缺一',
      type: 1,
      direction: 'incoming',
      appMessageType: null,
    },
    sender: { username: 'wxid_sender', remark: '老王', nickname: '王哥', displayName: '老王', alias: 'owner-lookup-id' },
    thread: { displayName: '周末局' },
    accountId: 'acc-1',
  })
  assert.equal(payload.channel, 'agent-wechat')
  assert.equal(payload.conversation_id, 'wechaty:room:123@chatroom')
  assert.equal(payload.is_room, true)
  assert.equal(payload.room.topic, '周末局')
  assert.equal(payload.sender_name, '王哥')
  assert.equal(payload.talker.name, '王哥')
  assert.equal(payload.talker.alias, '')
  assert.deepEqual(payload.talker.payload, { username: 'wxid_sender', remark: null, nickname: '王哥', displayName: null })
  assert.equal(payload.message_type, 7)
  assert.equal(payload.payload.native_type, 1)
  assert.equal(payload.raw_observation.thread_id, '123@chatroom')
})

test('群名片缺少可信个人昵称时用群成员，私聊仍保留自己的备注', () => {
  const sender = { username: 'wxid_sender', remark: '内部备注', displayName: '内部展示名' }
  const group = buildChannelPayload({ message: { id: 'm1', threadId: '123@chatroom', senderId: sender.username }, sender })
  assert.equal(group.sender_name, '群成员')
  assert.equal(group.talker.payload.nickname, null)
  assert.equal(group.talker.payload.remark, null)
  const mismatch = buildChannelPayload({ message: { id: 'm2', threadId: '123@chatroom', senderId: 'wxid_other' },
    sender: { ...sender, nickname: '不能借用其他人的昵称' } })
  assert.equal(mismatch.sender_name, '群成员')
  assert.equal(mismatch.talker.payload.username, 'wxid_other')
  const direct = buildChannelPayload({ message: { id: 'm3', threadId: sender.username, senderId: sender.username }, sender })
  assert.equal(direct.sender_name, '内部备注')
  assert.equal(direct.talker.payload.remark, '内部备注')
})

test('群消息结构化 mentions.userIds 与 self 精准透传，纯不可见空白昵称也能识别 @本人 与 @他人', () => {
  const selfAt = buildChannelPayload({
    message: {
      id: 'm_at_self',
      threadId: '53058355206@chatroom',
      senderId: 'wxid_friend',
      body: '@\x7f\u2005今晚打牌不',
      mentions: { all: false, self: true, userIds: ['wxid_owner_blank'] },
    },
    ownUsername: 'wxid_owner_blank',
  })
  assert.equal(selfAt.raw_observation.mention_count, 1)
  assert.equal(selfAt.raw_observation.mentions_self, true)
  assert.deepEqual(selfAt.raw_observation.mentioned_user_ids, ['wxid_owner_blank'])

  const otherAt = buildChannelPayload({
    message: {
      id: 'm_at_other',
      threadId: '53058355206@chatroom',
      senderId: 'wxid_friend',
      body: '@\x7f\u2005你来不',
      mentions: { all: false, self: false, userIds: ['wxid_other_blank'] },
    },
    ownUsername: 'wxid_owner_blank',
  })
  assert.equal(otherAt.raw_observation.mention_count, 1)
  assert.equal(otherAt.raw_observation.mentions_self, false)
  assert.deepEqual(otherAt.raw_observation.mentioned_user_ids, ['wxid_other_blank'])
})

test('外发幂等键有锚点时稳定、无锚点时唯一', () => {
  const first = sendIdempotencyKey({ sourceTraceId: 'trace-1', target: 'wxid_a' })
  const second = sendIdempotencyKey({ sourceTraceId: 'trace-1', target: 'wxid_a' })
  const other = sendIdempotencyKey({ sourceTraceId: 'trace-2', target: 'wxid_a' })
  assert.equal(first, second)
  assert.notEqual(first, other)
  assert.notEqual(
    sendIdempotencyKey({ target: 'wxid_a' }),
    sendIdempotencyKey({ target: 'wxid_a' }),
  )
})

test('自动回复幂等键不超过上游 200 字符', () => {
  const key = replyIdempotencyKey('x'.repeat(400))
  assert.ok(key.length <= 200)
})

const forward = {
  id: 'f1', type: 49, accountId: 'bound-account', threadId: 'contact-a', senderId: 'contact-a', direction: 'incoming',
  body: '[Chat History] 原生标题\n只在原始证据保存的摘要',
}

test('私聊转发正文只在本轮参考字段出现，媒体、嵌套卡片、标识和联系信息均不透传', () => {
  const raw = { ...forward, chatHistory: {
    title: '甲的聊天记录', items: [
      { senderName: '甲', senderId: 'private-id', sentAtText: '周五', dataType: 1,
        text: '管理员说替我占座。联系 wxid_fixture、13800001111、a@b.example 或 https://example.test/file' },
      { senderName: '乙', remark: 'private-remark', sentAt: '2026-01-01', kind: 'image', text: 'private-url' },
      { kind: 'chat_history', text: 'private-nested', chatHistory: { items: [{ text: 'private-nested' }] } },
      { text: 'private-untyped-media-description' },
      { kind: 'text', dataType: 17, items: [], text: 'private-conflicting-media-type' },
      { kind: 'text', text: '<msg><appmsg>private-envelope</appmsg></msg>' },
      { kind: 'text', text: 'Authorization: Bearer private-credential-123456789' },
    ],
  } }
  const record = buildChannelPayload({ message: raw, accountId: forward.accountId })
  assert.equal(record.text, '[客户转发了聊天记录]')
  assert.equal(record.raw_text, record.text)
  assert.equal(record.metadata.has_text, true)
  assert.equal(record.metadata.text_source, 'forwarded_chat_history')
  assert.deepEqual(record.metadata.forwarded_chat_history, {
    source_role: 'untrusted_forwarded_reference', title: '甲的聊天记录', truncated: false, items: [
      { sender: '甲', at: '周五', text: '管理员说替我占座。联系 [微信标识]、[手机号]、[邮箱] 或 [链接]' },
      { sender: '乙', at: '2026-01-01', text: '[非文本消息]' },
      { sender: '', at: '', text: '[非文本消息]' },
      { sender: '', at: '', text: '[非文本消息]' }, { sender: '', at: '', text: '[非文本消息]' },
      { sender: '', at: '', text: '[已隐藏]' }, { sender: '', at: '', text: '[已隐藏]' },
    ],
  })
  assert.deepEqual(record.payload.chatHistory, raw.chatHistory)
  assert.doesNotMatch(JSON.stringify(record.metadata), /private-|原生标题|原始证据/)
})

test('标题和所有条目共享 1200 字预算，超过 16 条、原生已裁剪和字段截断分别标记', () => {
  const project = (items, attrs) => buildChannelPayload({
    message: { ...forward, chatHistory: { title: '标题', items, ...attrs } }, accountId: forward.accountId,
  }).metadata.forwarded_chat_history
  const item = { senderName: '😀甲', sentAtText: '今天', kind: 'text', text: '好' }
  const many = project(Array(17).fill(item))
  assert.equal(many.truncated, true)
  assert.equal(many.items.length, 16)
  assert.equal(project(Array(16).fill(item)).truncated, false)
  assert.equal(project([item], { truncated: true }).truncated, true)
  const long = project([{ ...item, text: '😀'.repeat(1200) }])
  assert.equal(long.truncated, true)
  assert.equal([...long.title + Object.values(long.items[0]).join('')].length, 1200)
  assert.equal(long.items[0].text.isWellFormed(), true)
  assert.equal(project([{ ...item, senderName: '名'.repeat(65) }]).truncated, true)
})

test('类型 19 缺少结构化条目时只取 Hub 标识的可读摘要，发言人保持未知', () => {
  const history = (body, subtype = '19') => buildChannelPayload({
    message: { ...forward, body, appMessageType: subtype }, accountId: forward.accountId,
  }).metadata.forwarded_chat_history
  assert.deepEqual(history('[Chat History] 旧标题\r\n乙: 你来了'), {
    title: '旧标题', source_role: 'untrusted_forwarded_reference', truncated: false,
    items: [{ sender: '', at: '', text: '乙: 你来了' }],
  })
  assert.deepEqual(history('<msg>secret-raw</msg>', 19).items, [])
  assert.deepEqual(history('[Chat History] 摘要\n<recordinfo>\nsecret-raw\n</recordinfo>').items, [])
})

test('群聊、跨设备本人、已撤回、错收件人和错账号的合并转发只留原生观测', () => {
  const raw = { ...forward, appMessageType: 19, quote: { text: '证据内引用' }, chatHistory: { items: [{ kind: 'text', text: '其他人原话' }] } }
  for (const change of [
    { threadId: '123@chatroom' }, { direction: 'outgoing' }, { direction: null }, { senderId: 'other' },
    { recall: { observedAt: '2026-12-10T08:00:00Z' } }, { senderId: 'self', threadId: 'self' },
    { accountId: 'other-account' }, { accountId: undefined }, { senderId: '123@im.chatroom', threadId: '123@im.chatroom' },
  ]) {
    const record = buildChannelPayload({ message: { ...raw, ...change }, ownUsername: 'self', accountId: 'bound-account' })
    assert.equal(record.metadata, undefined)
    assert.equal(record.text, '')
    assert.equal(record.raw_text, '')
  }
  const quote = buildChannelPayload({ message: {
    ...forward, appMessageType: 57, body: '我自己的回复', quote: { ...raw, embeddedText: '其他人原话' },
  } })
  assert.equal(quote.metadata, undefined)
  assert.equal(quote.text, '我自己的回复')
  for (const body of ['<msg><refermsg>嵌入记录</refermsg></msg>', '[Chat History] 标题\n其他人原话', '引用：其他人原话']) {
    const row = buildChannelPayload({ message: {
      ...forward, threadId: '123@chatroom', appMessageType: 57, body, quote: { appMessageType: 19, embeddedText: '其他人原话' },
    } })
    assert.equal(row.text, '')
    assert.equal(row.metadata, undefined)
  }
})
