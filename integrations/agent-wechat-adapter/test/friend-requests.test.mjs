import test from 'node:test'
import assert from 'node:assert/strict'
import { AgentWechatClient } from '../src/client.mjs'
import { ControlSwitches, startControlServer } from '../src/control.mjs'

const REQUEST = {
  id: 'fr_upstream_peer', peerId: 'wxid_unpublished', direction: 'incoming', displayName: '李先生',
  actionable: true, message: '周末球友', version: 'provider-version-1', updatedAt: 1796328000,
  history: [{ message: 'retained' }],
}
const GROUP = '100@chatroom'
const OTHER_GROUP = '200@chatroom'
const GROUP_MESSAGE = 'msg_test-group-1'
const GROUP_SENDER = 'wxid_person_exact'
const SILENT_MEMBER = 'wxid_silent_member'
const KNOWN_FRIEND = 'wxid_known_friend'
const SECOND_MEMBER = 'wxid_second_silent_member'

/** 多个未发言成员可重名，内部标识和资料中的微信号都只给假 Hub 使用。 */
function rosterMember(id, props = {}) {
  return { id, username: id, roomDisplayName: '同名成员', nickname: '个人昵称', ...props }
}

/** 连接真实本机控制路由和假 Hub，整个测试只在回环端口交换合成请求。 */
async function withHub(options, run) {
  const calls = []
  const writes = []
  const operations = new Map()
  const intents = new Map()
  const hub = { account: 'account-a', own: 'own-private', server: 'hub-identity', version: '2.8.0', admin: true,
    found: { source: 'wechat', displayName: 'tester_2026', recipientRef: 'provider-recipient-ticket',
      expiresAt: Math.floor(Date.now() / 1000) + 120, contactId: null },
    groupFound: { source: 'wechat', displayName: GROUP_SENDER, recipientRef: 'provider-group-ticket',
      expiresAt: Math.floor(Date.now() / 1000) + 120, contactId: null },
    rosterFound: { source: 'wechat', displayName: SILENT_MEMBER, recipientRef: 'provider-roster-ticket',
      expiresAt: Math.floor(Date.now() / 1000) + 120, contactId: null },
    rosterLookupOverrides: {}, rosterContactOverrides: {}, rosterMissingContact: true,
    authorizedRooms: [GROUP], groupMessageOverrides: {}, groupLookupOverrides: {}, ...options.hub }
  const client = new AgentWechatClient({ baseUrl: 'http://127.0.0.1:6174', accountId: hub.account,
    token: 'upstream-secret', fetchImpl: async (input, init) => {
      const url = new URL(input)
      const method = init.method
      const key = init.headers['Idempotency-Key']
      const path = url.pathname
      const body = init.body ? JSON.parse(init.body) : null
      calls.push({ path, method, key, body, redirect: init.redirect })
      const json = (payload, status = 200) => Response.json(payload, { status })
      const error = (status, code) => json({ error: { code, message: 'raw upstream error' } }, status)
      if (path === '/v1/status') return json({ state: 'ready', serverId: hub.server, dataDir: '/private',
        version: { backend: 'native', product: 'agent-wechat', apiVersion: 1, version: hub.version } })
      const accountPath = `/v1/accounts/${hub.account}`
      if (path === accountPath) return json({ id: hub.account, ownUsername: hub.own })
      if (path === `${accountPath}/contact-mutations/by-idempotency-key`) {
        if (!hub.admin) return error(403, 'forbidden')
        const opKey = url.searchParams.get('key')
        if (hub.lookupUnavailable && !opKey.endsWith('probe')) return json(null)
        return operations.has(opKey) ? json(operations.get(opKey)) : error(404, 'not_found')
      }
      if (path === `${accountPath}/messages/${GROUP_MESSAGE}`) {
        return json({ id: GROUP_MESSAGE, accountId: hub.account, threadId: GROUP, direction: 'incoming', type: 1,
          senderId: GROUP_SENDER, body: '不返回这段群消息', ...hub.groupMessageOverrides })
      }
      if (path === `${accountPath}/groups/${encodeURIComponent(GROUP)}/members/${GROUP_SENDER}`) {
        return json({ groupId: GROUP, username: GROUP_SENDER, state: 'present', member: {
          id: GROUP_SENDER, username: GROUP_SENDER, roomDisplayName: '本群昵称', alias: '别名不寻址',
        }, ...hub.groupLookupOverrides })
      }
      if ([GROUP, OTHER_GROUP].some(room => path === `${accountPath}/groups/${encodeURIComponent(room)}/members`)) {
        assert.equal(method, 'GET')
        assert.equal(url.searchParams.get('limit'), '30')
        const cursor = url.searchParams.get('cursor')
        const room = path.includes(encodeURIComponent(GROUP)) ? GROUP : OTHER_GROUP
        const items = [rosterMember(SILENT_MEMBER, { alias: 'weixin_silent_member' }), rosterMember(KNOWN_FRIEND),
          rosterMember(hub.own), rosterMember('gh_example'), rosterMember('member@openim'),
          rosterMember('wxid_wrong', { username: 'wxid_other' }), { id: 'tombstone', deleted: true }]
        if (cursor) {
          assert.equal(cursor, 'roster-page-2')
          return json({ items: [rosterMember(SECOND_MEMBER, { roomDisplayName: SECOND_MEMBER, nickname: null,
            displayName: 'weixin_second', alias: 'weixin_second' })], nextCursor: null })
        }
        return json({ items, nextCursor: 'roster-page-2', groupId: room })
      }
      const rosterTarget = [SILENT_MEMBER, KNOWN_FRIEND, SECOND_MEMBER].find(id =>
        path === `${accountPath}/groups/${encodeURIComponent(GROUP)}/members/${id}`)
      if (rosterTarget) {
        return json({ groupId: GROUP, username: rosterTarget, state: 'present',
          member: rosterMember(rosterTarget, { alias: 'weixin_silent_member' }), ...hub.rosterLookupOverrides })
      }
      if (path === `${accountPath}/contacts/${KNOWN_FRIEND}`) {
        return json({ id: KNOWN_FRIEND, username: KNOWN_FRIEND, relation: 'friend' })
      }
      if (path === `${accountPath}/contacts/${SILENT_MEMBER}`) {
        if (hub.rosterMissingContact) return error(404, 'not_found')
        return json({ id: SILENT_MEMBER, username: SILENT_MEMBER, relation: 'non_contact', ...hub.rosterContactOverrides })
      }
      if (path === `${accountPath}/search/contacts`) {
        if (body.query === SILENT_MEMBER) return json(hub.rosterFound)
        if (body.query !== GROUP_SENDER) return json(hub.found)
        if (hub.revokeGroupWhileSearching) hub.authorizedRooms = []
        return json(hub.groupFound)
      }
      if (path === `${accountPath}/contact-requests` && method === 'GET') {
        assert.equal(url.searchParams.get('direction'), 'incoming')
        const cursor = url.searchParams.get('cursor')
        assert.ok(cursor === null || cursor === 'upstream-page-cursor')
        const otherRequest = { ...REQUEST, id: 'fr_other_peer', peerId: 'wxid_other_unpublished' }
        return json({ items: cursor ? [] : [REQUEST, otherRequest, { id: 'tombstone' }],
          nextCursor: cursor ? null : 'upstream-page-cursor' })
      }
      if (path === `${accountPath}/contact-requests/${REQUEST.id}` && method === 'GET') return json(REQUEST)
      if (path === `${accountPath}/contact-requests` || path === `${accountPath}/contact-requests/${REQUEST.id}/accept`) {
        assert.equal(method, 'POST')
        assert.ok(key)
        writes.push({ path, method, key, body })
        if (!hub.admin) return error(403, 'forbidden')
        const action = path.endsWith('/accept') ? 'accept_request' : 'send_request'
        const intent = JSON.stringify([action, body])
        if (intents.has(key)) {
          return intents.get(key) === intent ? json(operations.get(key), 202) : error(409, 'idempotency_conflict')
        }
        if (hub.reject) return error(hub.reject.status, hub.reject.code)
        const op = { accountId: hub.account, id: 'upstream-operation', kind: 'contact_mutation', state: 'queued',
          result: { action, remoteOutcome: 'not_attempted', private: 'retained' } }
        operations.set(key, op)
        intents.set(key, intent)
        if (hub.loseResponse) throw new Error('private upstream request details')
        return json(op, 202)
      }
      return error(404, 'unexpected_test_route')
    } })
  client.contactPolicy = async () => ({ direct: false, group: false, recipients: [],
    groupPermissions: hub.authorizedRooms.map(thread_id => ({ thread_id, mode: 'allowlist' })) })
  const config = { controlHost: '127.0.0.1', controlPort: 0, requestBodyLimitBytes: 32_768, dryRun: false,
    controlToken: '', agentToken: 'runtime-token', ...options.config }
  const switches = new ControlSwitches({ sendChannelEnabled: options.sendEnabled ?? true })
  const control = await startControlServer({ config, client, switches, logger: { info() {} } })
  const call = async (action, fields = {}, token = 'runtime-token') => {
    const response = await fetch(`http://127.0.0.1:${control.server.address().port}/friend-requests`, {
      method: 'POST', headers: { 'Content-Type': 'application/json', 'X-Mahjong-Agent-Token': token },
      body: JSON.stringify({ action, ...fields }),
    })
    return { status: response.status, body: await response.json() }
  }
  try {
    await run({ call, hub, calls, writes, operations, switches })
  } finally {
    await control.close()
  }
}

test('好友能力需要 Runtime 令牌和原生账号 admin 权限，旧版本不尝试写入', async () => {
  await withHub({}, async ({ call, hub, calls, writes }) => {
    assert.equal((await call('capabilities', {}, 'wrong')).body.code, 'friend_unauthorized')
    assert.equal(calls.length, 0)
    const result = await call('capabilities')
    assert.deepEqual(result.body.capabilities, { send: true, accept: true, group_members: true })
    assert.equal(result.body.send_enabled, true)
    assert.equal(Object.hasOwn(result.body, 'dataDir'), false)
    hub.admin = false
    assert.deepEqual((await call('capabilities')).body.capabilities, { send: false, accept: false })
    const found = (await call('search', { scope: result.body.scope, query: 'tester_2026' })).body.item
    const denied = await call('send', { scope: result.body.scope, request_id: 'request-01',
      recipient_ref: found.recipient_ref, confirmed: true })
    assert.equal(denied.body.code, 'friend_admin_required')
    hub.version = '2.5.0'
    assert.deepEqual((await call('capabilities')).body.capabilities, { send: false, accept: false })
    assert.equal((await call('list', { scope: result.body.scope })).body.code, 'friend_unsupported')
    assert.equal(writes.length, 0)
  })
  await withHub({ config: { agentToken: '' } }, async ({ call, calls }) => {
    assert.equal((await call('capabilities', {}, '')).status, 401)
    assert.equal(calls.length, 0)
  })
})

test('主动申请固定收件人，Hub 对重复提交校验原始内容，丢失响应可只读核对', async () => {
  await withHub({ hub: { version: '3.10.0', loseResponse: true } }, async ({ call, hub, calls, writes, operations, switches }) => {
    const { scope } = (await call('capabilities')).body
    const { item } = (await call('search', { scope, query: 'tester_2026' })).body
    assert.equal(item.expires_at, new Date(hub.found.expiresAt * 1000).toISOString())
    assert.equal(item.display_name, 'tester_2026')
    assert.equal(JSON.stringify(item).includes(hub.found.recipientRef), false)
    const input = { scope, recipient_ref: item.recipient_ref, request_id: 'request-01', message: '你好' }
    assert.equal((await call('send', input)).body.code, 'friend_confirmation_required')
    switches.sendChannelEnabled = false
    assert.equal((await call('send', { ...input, confirmed: true })).body.code, 'friend_send_disabled')
    switches.sendChannelEnabled = true
    assert.deepEqual((await call('send', { ...input, confirmed: true })).body.operation, { state: 'unknown' })
    assert.deepEqual(writes.map(({ body }) => body), [{ recipientRef: hub.found.recipientRef, message: '你好' }])
    assert.ok(calls.every(({ redirect }) => redirect === 'error'))
    assert.deepEqual((await call('status', input)).body.operation, { state: 'pending' })
    assert.equal(writes.length, 1)
    assert.deepEqual((await call('send', { ...input, confirmed: true })).body.operation, { state: 'pending' })
    assert.equal(writes.length, 2)
    assert.equal(writes[1].key, writes[0].key)
    const conflict = await call('send', { ...input, confirmed: true, message: '不同问候' })
    assert.equal(conflict.body.code, 'friend_idempotency_conflict')
    assert.equal(writes[2].key, writes[0].key)
    assert.equal(operations.size, 1)
    const receipt = operations.get(writes[0].key)
    receipt.state = 'succeeded'
    receipt.result.remoteOutcome = 'accepted'
    assert.deepEqual((await call('status', input)).body.operation, { state: 'succeeded' })
    assert.deepEqual((await call('status', { scope, request_id: 'request-02' })).body.operation, { state: 'unknown' })
    hub.lookupUnavailable = true
    assert.equal((await call('send', { ...input, confirmed: true, request_id: 'request-03' })).body.code,
      'friend_adapter_unavailable')
    assert.equal(writes.length, 3)
    hub.own = 'owner-switched'
    const current = await call('capabilities')
    assert.notEqual(scope, current.body.scope)
    assert.equal((await call('send', { ...input, confirmed: true, scope: current.body.scope })).body.code,
      'friend_scope_mismatch')
    assert.equal((await call('send', { ...input, confirmed: true })).body.code, 'friend_scope_mismatch')
    assert.equal(writes.length, 3)
  })
})

test('查看并通过当前申请，回执只在收到联系人同步证据后确认好友', async () => {
  await withHub({ sendEnabled: false }, async ({ call, hub, writes, operations }) => {
    const { scope } = (await call('capabilities')).body
    const { items: [row, other], next_cursor } = (await call('list', { scope })).body
    assert.deepEqual(Object.keys(row), ['request_ref', 'display_name', 'display_id', 'message', 'actionable', 'updated_at'])
    assert.equal(row.display_name, '李先生')
    assert.equal(row.display_name, other.display_name)
    assert.match(row.display_id, /^申请编号 [A-F0-9]{10}$/)
    assert.notEqual(row.display_id, other.display_id)
    assert.equal((await call('list', { scope })).body.items[0].display_id, row.display_id)
    assert.equal(row.updated_at, new Date(REQUEST.updatedAt * 1000).toISOString())
    assert.equal(next_cursor.includes('upstream-page-cursor'), false)
    assert.deepEqual((await call('list', { scope, cursor: next_cursor })).body.items, [])
    const { item } = (await call('get', { scope, request_ref: row.request_ref })).body
    assert.equal(item.request_ref, row.request_ref)
    assert.equal(item.display_id, row.display_id)
    assert.equal(JSON.stringify(item).includes(REQUEST.version), false)
    const input = { scope, request_ref: item.request_ref, version: item.version, request_id: 'request-01', confirmed: true }
    const tampered = 'a' + item.version
    assert.equal((await call('accept', { ...input, version: tampered })).body.code, 'friend_scope_mismatch')
    hub.reject = { status: 412, code: 'stale_contact_request' }
    assert.equal((await call('accept', input)).body.code, 'friend_request_changed')
    hub.reject = null
    assert.deepEqual((await call('accept', input)).body.operation, { state: 'pending' })
    assert.deepEqual(writes[1].body, { expectedVersion: REQUEST.version })
    assert.equal(writes[0].key, writes[1].key)
    const receipt = operations.get(writes[1].key)
    receipt.state = 'succeeded'
    Object.assign(receipt.result, { remoteOutcome: 'accepted', relationship: 'awaiting_contact_sync',
      profileProjection: 'awaiting_contact_sync' })
    assert.deepEqual((await call('status', input)).body.operation, { state: 'succeeded' })
    Object.assign(receipt.result, { relationship: 'contact', profileProjection: 'complete' })
    assert.deepEqual((await call('status', input)).body.operation, { state: 'succeeded', friend_confirmed: true })
    const found = (await call('search', { scope, query: 'tester_2026' })).body.item
    const reused = await call('send', { scope, recipient_ref: found.recipient_ref, request_id: input.request_id, confirmed: true })
    assert.equal(reused.body.code, 'friend_idempotency_conflict')
    assert.equal(writes.length, 2)
  })
})

test('只读演练拒绝两种写，过期收件人需重新搜索', async () => {
  await withHub({ config: { dryRun: true } }, async ({ call, writes }) => {
    const { scope, send_enabled } = (await call('capabilities')).body
    const { item } = (await call('search', { scope, query: 'tester_2026' })).body
    const input = { scope, recipient_ref: item.recipient_ref, request_id: 'request-01', confirmed: true }
    assert.equal(send_enabled, false)
    assert.equal((await call('send', input)).body.code, 'friend_dry_run')
    assert.equal((await call('accept', input)).body.code, 'friend_dry_run')
    assert.equal(writes.length, 0)
  })
  await withHub({}, async ({ call, hub, writes }) => {
    const { scope } = (await call('capabilities')).body
    hub.found.expiresAt = 1
    const { item } = (await call('search', { scope, query: 'tester_2026' })).body
    const input = { scope, recipient_ref: item.recipient_ref, request_id: 'request-01', confirmed: true }
    assert.equal((await call('send', input)).body.code, 'friend_recipient_expired')
    assert.equal(writes.length, 0)
  })
})

test('群消息只为原群原消息中的确切发件人解析收件人，确认前复核原群权限', async () => {
  await withHub({}, async ({ call, hub, calls, writes }) => {
    const { scope } = (await call('capabilities')).body
    const source = { scope, room_id: GROUP, message_id: GROUP_MESSAGE }
    const resolved = await call('resolve_group_message', source)
    assert.equal(resolved.status, 200)
    assert.equal(resolved.body.item.display_name, '本群昵称')
    assert.ok(resolved.body.item.recipient_ref)
    assert.deepEqual(Object.keys(resolved.body.item), ['display_name', 'recipient_ref', 'expires_at'])
    assert.deepEqual(calls.filter(({ path }) => path.endsWith('/search/contacts')).map(({ body }) => body),
      [{ query: GROUP_SENDER }])
    assert.ok(calls.every(({ redirect }) => redirect === 'error'))
    assert.equal(writes.length, 0)

    const confirmed = { scope, confirmed: true, request_id: 'group-draft-01', message: '你好' }
    assert.equal((await call('send', confirmed)).body.code, 'friend_scope_mismatch')
    assert.equal((await call('send', { ...confirmed, recipient_ref: hub.groupFound.recipientRef })).body.code,
      'friend_scope_mismatch')
    const approval = { ...confirmed, recipient_ref: resolved.body.item.recipient_ref }
    hub.authorizedRooms = ['200@chatroom']
    assert.equal((await call('send', approval)).body.code, 'friend_group_source_unavailable')
    assert.equal(writes.length, 0)
    hub.authorizedRooms = [GROUP]
    assert.deepEqual((await call('send', approval)).body.operation, { state: 'pending' })
    assert.deepEqual(writes.map(({ body }) => body), [{ recipientRef: hub.groupFound.recipientRef, message: '你好' }])
  })
})

test('群消息账号、来源、消息状态及成员回读不符时拦截，缺少可用发送引用时不生成草稿', async () => {
  await withHub({}, async ({ call, hub, calls, writes }) => {
    const { scope } = (await call('capabilities')).body
    const source = { scope, room_id: GROUP, message_id: GROUP_MESSAGE }
    assert.equal((await call('resolve_group_message', { ...source, room_id: '200@chatroom' })).body.code,
      'friend_group_source_unavailable')
    for (const overrides of [{ accountId: 'wrong-account' }, { threadId: '200@chatroom' }, { id: 'wrong-message' },
      { direction: 'outgoing' }, { recall: {} }, { type: 10000 }, { type: 10002 }, { senderId: 'gh_example' },
      { senderId: hub.own }]) {
      hub.groupMessageOverrides = overrides
      assert.equal((await call('resolve_group_message', source)).body.code, 'friend_group_source_unavailable')
    }
    hub.groupMessageOverrides = {}
    for (const overrides of [{ groupId: '200@chatroom' }, { accountId: 'wrong-account' }, { username: 'different' },
      { state: 'unconfirmed' }, { member: { id: 'different', username: GROUP_SENDER } }]) {
      hub.groupLookupOverrides = overrides
      assert.equal((await call('resolve_group_message', source)).body.code, 'friend_group_source_unavailable')
    }
    hub.groupLookupOverrides = {}
    assert.equal(calls.some(({ path }) => path.endsWith('/search/contacts')), false)
    hub.groupFound.recipientRef = null
    assert.equal((await call('resolve_group_message', source)).body.item, null)
    hub.groupFound.recipientRef = 'provider-group-ticket'
    hub.groupFound.contactId = GROUP_SENDER
    assert.equal((await call('resolve_group_message', source)).body.item, null)
    hub.groupFound.contactId = null
    hub.groupFound.displayName = 'different-query'
    assert.equal((await call('resolve_group_message', source)).body.code, 'friend_adapter_unavailable')
    hub.groupFound.displayName = GROUP_SENDER
    hub.revokeGroupWhileSearching = true
    assert.equal((await call('resolve_group_message', source)).body.code, 'friend_group_source_unavailable')
    hub.own = 'different-current-account'
    assert.equal((await call('resolve_group_message', source)).body.code, 'friend_scope_mismatch')
    assert.equal(writes.length, 0)
  })
})

test('群名单分页选择未发言成员并仅按本人精确标识查询，现有好友不进入查询', async () => {
  await withHub({ hub: { authorizedRooms: [GROUP, OTHER_GROUP] } }, async ({ call, calls, writes }) => {
    const { scope } = (await call('capabilities')).body
    const page = await call('list_group_members', { scope, room_id: GROUP })
    assert.equal(page.status, 200)
    const { items, next_cursor } = page.body
    assert.equal(items.length, 2)
    assert.deepEqual(items.map(item => item.display_name), ['同名成员', '同名成员'])
    assert.match(items[0].display_id, /^群成员编号 [A-F0-9]{10}$/)
    assert.notEqual(items[0].display_id, items[1].display_id)
    assert.deepEqual(Object.keys(items[0]), ['member_ref', 'display_name', 'display_id'])
    assert.equal(JSON.stringify(page.body).includes(SILENT_MEMBER), false)
    assert.equal(JSON.stringify(page.body).includes('weixin_silent_member'), false)
    assert.notEqual(next_cursor, 'roster-page-2')
    assert.equal((await call('list_group_members', { scope, room_id: GROUP })).body.items[0].display_id, items[0].display_id)
    assert.notEqual((await call('list_group_members', { scope, room_id: OTHER_GROUP })).body.items[0].display_id,
      items[0].display_id)
    const second = await call('list_group_members', { scope, room_id: GROUP, cursor: next_cursor })
    assert.equal(second.body.items[0].display_name, '群成员')
    assert.equal(second.body.next_cursor, null)

    const selection = { scope, room_id: GROUP, member_ref: items[0].member_ref }
    const resolved = await call('resolve_group_member', selection)
    assert.equal(resolved.status, 200)
    assert.equal(resolved.body.item.display_name, '同名成员')
    assert.ok(resolved.body.item.recipient_ref)
    assert.deepEqual(Object.keys(resolved.body.item), ['display_name', 'recipient_ref', 'expires_at'])
    const existing = await call('resolve_group_member', { ...selection, member_ref: items[1].member_ref })
    assert.equal(existing.status, 409)
    assert.equal(existing.body.code, 'friend_already_contact')
    assert.deepEqual(calls.filter(({ path }) => path.endsWith('/search/contacts')).map(({ body }) => body),
      [{ query: SILENT_MEMBER }])
    assert.equal(calls.some(({ path }) => path.includes('/messages')), false)
    assert.ok(calls.every(({ redirect }) => redirect === 'error'))
    assert.equal(writes.length, 0)
  })
})

test('群名单引用拒绝跨群、伪造及已离开的成员，确认发送前再次复读权限和资格', async () => {
  await withHub({ hub: { authorizedRooms: [GROUP, OTHER_GROUP] } }, async ({ call, hub, calls, writes }) => {
    const { scope } = (await call('capabilities')).body
    const { items: [row], next_cursor } = (await call('list_group_members', { scope, room_id: GROUP })).body
    const selection = { scope, room_id: GROUP, member_ref: row.member_ref }
    assert.equal((await call('list_group_members', { scope, room_id: OTHER_GROUP, cursor: next_cursor })).body.code,
      'friend_scope_mismatch')
    assert.equal((await call('resolve_group_member', { ...selection, room_id: OTHER_GROUP })).body.code,
      'friend_scope_mismatch')
    assert.equal((await call('resolve_group_member', { ...selection, member_ref: SILENT_MEMBER })).body.code,
      'friend_scope_mismatch')
    assert.equal((await call('resolve_group_member', { ...selection, scope: 'wrong-account' })).body.code,
      'friend_scope_mismatch')
    hub.rosterLookupOverrides = { state: 'unconfirmed', member: null }
    assert.equal((await call('resolve_group_member', selection)).body.code, 'friend_group_source_unavailable')
    hub.rosterLookupOverrides = { accountId: 'other-account' }
    assert.equal((await call('resolve_group_member', selection)).body.code, 'friend_group_source_unavailable')
    hub.rosterLookupOverrides = {}
    hub.rosterMissingContact = false
    hub.rosterContactOverrides = { username: 'wrong-member' }
    assert.equal((await call('resolve_group_member', selection)).body.code, 'friend_adapter_unavailable')
    assert.equal(calls.some(({ path }) => path.endsWith('/search/contacts')), false)
    hub.rosterContactOverrides = {}
    hub.rosterFound.recipientRef = null
    assert.equal((await call('resolve_group_member', selection)).body.item, null)
    hub.rosterFound.recipientRef = 'provider-roster-ticket'
    const resolved = await call('resolve_group_member', selection)
    const approval = { scope, confirmed: true, request_id: 'roster-draft-01',
      recipient_ref: resolved.body.item.recipient_ref, message: '你好' }
    hub.authorizedRooms = [OTHER_GROUP]
    assert.equal((await call('list_group_members', { scope, room_id: GROUP })).body.code, 'friend_group_source_unavailable')
    assert.equal((await call('resolve_group_member', selection)).body.code, 'friend_group_source_unavailable')
    assert.equal((await call('send', approval)).body.code, 'friend_group_source_unavailable')
    hub.authorizedRooms = [GROUP]
    hub.rosterLookupOverrides = { state: 'unconfirmed', member: null }
    const before = calls.filter(({ path }) => path.endsWith(`/members/${SILENT_MEMBER}`)).length
    assert.equal((await call('send', approval)).body.code, 'friend_group_source_unavailable')
    assert.equal(calls.filter(({ path }) => path.endsWith(`/members/${SILENT_MEMBER}`)).length, before + 1)
    assert.equal(writes.length, 0)
    hub.rosterLookupOverrides = {}
    assert.deepEqual((await call('send', approval)).body.operation, { state: 'pending' })
    assert.deepEqual(writes.map(({ body }) => body), [{ recipientRef: hub.rosterFound.recipientRef, message: '你好' }])
  })
})
