import assert from 'node:assert/strict'
import test from 'node:test'
import { consoleConversation } from '../src/conversation-console.mjs'

test('合并转发按会话展示标题、受限条目或原生摘要，仅投影可读字段', async () => {
  const accountId = 'fixture-account'
  const threadId = 'wxid_fixture'
  const base = { accountId, threadId, type: 49, direction: 'incoming', createdAt: '2026-01-02T08:00:00Z' }
  const wrapped = { appMessageType: 19, body: '[Chat History] 转发的聊天记录\n甲: 你好',
    chatHistory: { items: [
      { senderName: '甲', sentAtText: '2026-01-01 09:28', kind: 'text', text: '<b>文字</b>' },
      { senderName: '乙', sentAt: '2026-01-01T01:28:00Z', kind: 'image', text: 'secret-media-url', original: 'secret-filename' },
      { senderName: '甲', kind: 'other', nested: { text: 'secret-unsupported' } },
    ] } }
  const longItem = { senderName: '甲'.repeat(65), sentAtText: '0'.repeat(65),
    kind: 'text', text: '字'.repeat(998) + '😀后续' }
  const rows = [
    { ...base, id: 'history', ...wrapped },
    { ...base, id: 'shape-only', chatHistory: { title: '群聊', truncated: true, items: [longItem, ...Array(32).fill(longItem)] } },
    { ...base, id: 'legacy', appMessageType: 19, body: '[Chat History] 旧版摘要\r\n甲: 你好\r\n乙: 早' },
    { ...base, id: 'envelope', appMessageType: 19, body: '<msg>secret-envelope</msg>' },
    { ...base, id: 'recalled', ...wrapped, recall: { recalledAt: 'yesterday' } },
    { ...base, id: 'other', ...wrapped, threadId: 'wxid_foreign' },
    { ...base, id: 'other-sharing', appMessageType: 5, body: '普通卡片' },
  ]
  const client = { accountId, contactPolicy: async () => ({ direct: true, recipients: [{ thread_id: threadId }],
    groupPermissions: [] }), listThreadMessages: async () => ({ items: rows }) }

  const { status, payload } = await consoleConversation({ client, threadId, kind: 'direct', limit: 40 })
  assert.equal(status, 200)
  const [history, capped, summary, envelope, recalled, sharing] = payload.items
  assert.equal(history.text, '转发的聊天记录')
  assert.deepEqual(history.chat_history, { title: history.text, items: [
    { sender: '甲', at: '2026-01-01 09:28', text: '<b>文字</b>' },
    { sender: '乙', at: '2026-01-01T01:28:00Z', text: '[图片]' }, { sender: '甲', at: '', text: '[消息]' },
  ], total: 3 })
  assert.equal(capped.chat_history.title, '群聊')
  assert.equal(capped.chat_history.items.length, 32)
  assert.equal(capped.chat_history.total, 33)
  assert.equal(capped.chat_history.truncated, true)
  assert.deepEqual(capped.chat_history.items[0], {
    sender: '甲'.repeat(63) + '…', at: '0'.repeat(63) + '…', text: '字'.repeat(998) + '…',
  })
  assert.deepEqual(summary.chat_history, { title: '旧版摘要', total: 0, items: [], summary: '甲: 你好\r\n乙: 早' })
  assert.deepEqual(envelope.chat_history, { title: '合并转发的聊天记录', total: 0, items: [] })
  assert.equal(recalled.text, '消息已撤回')
  assert.equal(recalled.chat_history, undefined)
  assert.equal(sharing.text, '[分享消息]')
  assert.equal(sharing.chat_history, undefined)
  assert.doesNotMatch(JSON.stringify(payload), /secret-|wxid_foreign/)
})

test('拍一拍消息在工作台展示可读文案与拍一拍标签，XML 封装回退为 [拍一拍]', async () => {
  const accountId = 'fixture-account'
  const threadId = '53058355206@chatroom'
  const base = { accountId, threadId, type: 49, direction: 'incoming', senderId: null, createdAt: '2026-12-24T09:22:47Z' }
  const rows = [
    {
      ...base, id: 'pat-readable', appMessageType: 62,
      body: '"甲" 拍了拍 "乙"',
      summary: { kind: 'pat', fromId: 'wxid_a', pattedId: 'wxid_b', targetsSelf: true },
    },
    {
      ...base, id: 'pat-xml', appMessageType: 62,
      body: '<msg><appmsg><title>secret-xml</title></appmsg></msg>',
      summary: { kind: 'pat' },
    },
    {
      ...base, id: 'pat-empty', appMessageType: 62,
      body: '',
      summary: { kind: 'pat' },
    },
  ]
  const client = {
    accountId,
    contactPolicy: async () => ({
      direct: false, group: true,
      recipients: [{ thread_id: threadId, label: '测试群' }],
      groupPermissions: [{ thread_id: threadId, mode: 'allowlist', label: '测试群' }],
    }),
    listThreadMessages: async () => ({ items: rows }),
  }

  const { status, payload } = await consoleConversation({ client, directory: {}, threadId, kind: 'group', limit: 20 })
  assert.equal(status, 200)
  const [readable, xmlRow, emptyRow] = payload.items
  assert.equal(readable.text, '"甲" 拍了拍 "乙"')
  assert.equal(readable.speaker, '拍一拍')
  assert.equal(xmlRow.text, '[拍一拍]')
  assert.equal(xmlRow.speaker, '拍一拍')
  assert.equal(emptyRow.text, '[拍一拍]')
  assert.equal(emptyRow.speaker, '拍一拍')
  assert.doesNotMatch(JSON.stringify(payload), /secret-xml/)
})

test('群聊中好友缺少本地备注时自动异步补刷一次，不重复触发且忽略非好友', async () => {
  const accountId = 'fixture-remark-refresh-account'
  const threadId = '53058355206@chatroom'
  const base = { accountId, threadId, type: 1, direction: 'incoming', createdAt: '2026-12-25T08:00:00Z' }
  const rows = [
    { ...base, id: 'm1', senderId: 'wxid_friend_no_remark', body: 'hi' },
    { ...base, id: 'm2', senderId: 'wxid_friend_has_remark', body: 'hello' },
    { ...base, id: 'm3', senderId: 'wxid_non_friend', body: 'yo' },
  ]
  const refreshed = []
  const contacts = {
    wxid_friend_no_remark: { accountId, username: 'wxid_friend_no_remark', relation: 'friend', remark: '', nickname: 'Eric' },
    wxid_friend_has_remark: { accountId, username: 'wxid_friend_has_remark', relation: 'friend', remark: '张笑睿', nickname: '张小闲' },
    wxid_non_friend: { accountId, username: 'wxid_non_friend', relation: 'non_contact', remark: '', nickname: '路人' },
  }
  const client = {
    accountId,
    contactPolicy: async () => ({
      direct: false, group: true,
      recipients: [{ thread_id: threadId, label: '测试群' }],
      groupPermissions: [{ thread_id: threadId, mode: 'allowlist', label: '测试群' }],
    }),
    listThreadMessages: async () => ({ items: rows }),
    getContact: async id => contacts[id],
    getGroupMember: async (gid, id) => ({ accountId, groupId: gid, username: id, nickname: contacts[id]?.nickname || '' }),
    startContactRefresh: async id => {
      refreshed.push(id)
      return { status: 'ok' }
    },
  }

  const first = await consoleConversation({ client, directory: {}, threadId, kind: 'group', limit: 20 })
  assert.equal(first.status, 200)
  await new Promise(resolve => setTimeout(resolve, 20))
  assert.deepEqual(refreshed, ['wxid_friend_no_remark'])

  // 同一进程再次打开同一个群，不再重复触发刷新。
  const second = await consoleConversation({ client, directory: {}, threadId, kind: 'group', limit: 20 })
  assert.equal(second.status, 200)
  await new Promise(resolve => setTimeout(resolve, 20))
  assert.deepEqual(refreshed, ['wxid_friend_no_remark'])
})
