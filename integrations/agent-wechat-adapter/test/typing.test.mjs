/**
 * 验证 agent-wechat v4.8.0 typing 指示器的客户端封装与控制面受控路由。
 */
import test from 'node:test'
import assert from 'node:assert/strict'
import { AgentWechatClient, UpstreamError } from '../src/client.mjs'
import { ControlSwitches, startControlServer } from '../src/control.mjs'

/** 启动临时控制面并确保测试结束后关闭。 */
async function withTypingServer(options, fn) {
  const calls = []
  const policy = options.policy || {
    direct: true,
    group: false,
    recipients: [{ thread_id: 'wxid_allowed', label: '熟客小王', managed: true, auto_reply: true }],
    observed: [{ thread_id: 'wxid_observe', label: '只读观察' }],
    managedOnly: [{ thread_id: 'wxid_managed_only', label: '仅托管不自动回', managed: true, auto_reply: false }],
    groupPermissions: [],
  }
  const client = {
    accountId: 'acc_1',
    contactPolicy: async () => policy,
    setThreadTyping: async (args) => {
      calls.push(args)
      if (options.upstreamError) throw options.upstreamError
      return options.upstreamResponse ?? { delivered: true, status: 'sent' }
    },
    ...options.clientOverrides,
  }
  const switches = new ControlSwitches({
    sendChannelEnabled: options.sendChannelEnabled ?? true,
    autoSendReply: options.autoSendReply ?? true,
  })
  const config = {
    upstreamBaseUrl: 'http://127.0.0.1:6174',
    controlHost: '127.0.0.1',
    controlPort: 0,
    controlToken: 'secret-token',
    agentToken: 'secret-token',
    requestBodyLimitBytes: 64 * 1024,
    sendWaitTimeoutMs: 1_000,
    dryRun: false,
    ...options.configOverrides,
  }
  const warnings = []
  const control = await startControlServer({
    config,
    client,
    directory: { contacts: [], groups: [], refresh: async () => {}, resolve: async () => ({ candidates: [] }) },
    switches,
    adapter: { account: { id: 'acc_1' }, selfUsername: 'me', cursor: '1' },
    logger: { info() {}, warn(msg) { warnings.push(msg) }, error() {} },
  })
  const port = control.server.address().port
  const postTyping = async (body, { token = 'secret-token' } = {}) => {
    const headers = { 'Content-Type': 'application/json' }
    if (token) headers['X-Mahjong-Agent-Token'] = token
    const response = await fetch(`http://127.0.0.1:${port}/typing`, {
      method: 'POST',
      headers,
      body: JSON.stringify(body),
    })
    return { status: response.status, body: await response.json() }
  }
  try {
    await fn({ postTyping, calls, warnings, switches })
  } finally {
    await control.close()
  }
}

test('AgentWechatClient.setThreadTyping 按 v4.8.0 协议发送启停并在本地跳过群聊', async () => {
  const requests = []
  const client = new AgentWechatClient({
    baseUrl: 'http://127.0.0.1:6174',
    token: 'wx-token',
    accountId: 'acc_1',
    fetchImpl: async (url, init) => {
      requests.push({ url, method: init.method, headers: init.headers, body: JSON.parse(init.body) })
      return new Response(JSON.stringify({ delivered: true, status: 'sent' }), { status: 200 })
    },
  })

  const started = await client.setThreadTyping({ threadId: 'wxid_alice', active: true, mode: 'typing' })
  assert.equal(started.delivered, true)
  assert.equal(requests.length, 1)
  assert.equal(requests[0].method, 'PUT')
  assert.equal(requests[0].url, 'http://127.0.0.1:6174/v1/accounts/acc_1/threads/wxid_alice/typing')
  assert.equal(requests[0].headers.Authorization, 'Bearer wx-token')
  assert.equal(requests[0].headers['Idempotency-Key'], undefined)
  assert.deepEqual(requests[0].body, { active: true, mode: 'typing' })

  await client.setThreadTyping({ threadId: 'wxid_alice', active: false })
  assert.equal(requests.length, 2)
  assert.deepEqual(requests[1].body, { active: false })

  const groupSkipped = await client.setThreadTyping({ threadId: '100@chatroom', active: true })
  assert.deepEqual(groupSkipped, { delivered: false, status: 'unsupported_thread' })
  const wecomSkipped = await client.setThreadTyping({ threadId: '200@im.chatroom', active: true })
  assert.deepEqual(wecomSkipped, { delivered: false, status: 'unsupported_thread' })
  assert.equal(requests.length, 2)
})

test('控制面 /typing 强制校验鉴权和参数格式', async () => {
  await withTypingServer({}, async ({ postTyping, calls }) => {
    const unauthorized = await postTyping({ thread_id: 'wxid_allowed', active: true }, { token: '' })
    assert.equal(unauthorized.status, 401)

    const missingThread = await postTyping({ active: true })
    assert.equal(missingThread.status, 400)

    const badActive = await postTyping({ thread_id: 'wxid_allowed', active: 'yes' })
    assert.equal(badActive.status, 400)

    const badMode = await postTyping({ thread_id: 'wxid_allowed', active: true, mode: 'video' })
    assert.equal(badMode.status, 400)

    assert.equal(calls.length, 0)
  })
})

test('控制面 /typing 在群聊、只读演练、开关关闭与非自动回复名单时安全跳过', async () => {
  await withTypingServer({}, async ({ postTyping, calls, switches }) => {
    const groupRes = await postTyping({ thread_id: '100@chatroom', active: true })
    assert.equal(groupRes.status, 200)
    assert.equal(groupRes.body.skipped, true)
    assert.equal(groupRes.body.reason, 'unsupported_thread')

    const unknownRes = await postTyping({ thread_id: 'wxid_stranger', active: true })
    assert.equal(unknownRes.body.skipped, true)
    assert.equal(unknownRes.body.reason, 'recipient_not_allowed')

    const observeRes = await postTyping({ thread_id: 'wxid_observe', active: true })
    assert.equal(observeRes.body.skipped, true)
    assert.equal(observeRes.body.reason, 'recipient_not_allowed')

    const managedOnlyRes = await postTyping({ thread_id: 'wxid_managed_only', active: true })
    assert.equal(managedOnlyRes.body.skipped, true)
    assert.equal(managedOnlyRes.body.reason, 'recipient_not_allowed')

    switches.autoSendReply = false
    const autoOff = await postTyping({ thread_id: 'wxid_allowed', active: true })
    assert.equal(autoOff.body.skipped, true)
    assert.equal(autoOff.body.reason, 'auto_send_disabled')

    switches.autoSendReply = true
    switches.sendChannelEnabled = false
    const channelOff = await postTyping({ thread_id: 'wxid_allowed', active: true })
    assert.equal(channelOff.body.skipped, true)
    assert.equal(channelOff.body.reason, 'send_channel_disabled')

    assert.equal(calls.length, 0)
  })

  await withTypingServer({ configOverrides: { dryRun: true } }, async ({ postTyping, calls }) => {
    const dryRes = await postTyping({ thread_id: 'wxid_allowed', active: true })
    assert.equal(dryRes.body.skipped, true)
    assert.equal(dryRes.body.reason, 'dry_run')
    assert.equal(calls.length, 0)
  })
})

test('控制面 /typing 对授权私聊正常透传并在上游故障时静默降级', async () => {
  await withTypingServer({}, async ({ postTyping, calls }) => {
    const startRes = await postTyping({ thread_id: 'wxid_allowed', active: true })
    assert.equal(startRes.status, 200)
    assert.equal(startRes.body.ok, true)
    assert.equal(startRes.body.skipped, false)
    assert.equal(startRes.body.delivered, true)

    const stopRes = await postTyping({ thread_id: 'wxid_allowed', active: false })
    assert.equal(stopRes.status, 200)
    assert.equal(stopRes.body.active, false)
    assert.equal(calls.length, 2)
    assert.equal(calls[0].active, true)
    assert.equal(calls[1].active, false)
  })

  await withTypingServer(
    { upstreamError: new UpstreamError('upstream timeout', { status: 504, code: 'timeout' }) },
    async ({ postTyping, warnings }) => {
      const degraded = await postTyping({ thread_id: 'wxid_allowed', active: true })
      assert.equal(degraded.status, 200)
      assert.equal(degraded.body.ok, false)
      assert.equal(degraded.body.degraded, true)
      assert.equal(degraded.body.error, 'timeout')
      assert.equal(warnings.length, 1)
    },
  )
})
