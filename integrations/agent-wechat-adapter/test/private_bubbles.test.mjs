import test from 'node:test'
import assert from 'node:assert/strict'

import { resolveAutoReplyQuote, resolvePrivateReplyBubbles } from '../src/adapter.mjs'
import { ControlSwitches, startControlServer } from '../src/control.mjs'

/** 启动临时控制面以验证 /send 在结构化多气泡、自动回复引用与人工发送上的边界。 */
async function withBubbleControlServer(fn, { getMessage = null } = {}) {
  const sentCalls = []
  let seq = 0
  const client = {
    accountId: 'acc',
    contactPolicy: async () => ({
      direct: false,
      group: false,
      recipients: [],
      observed: [],
      groupPermissions: [],
    }),
    getSendByKey: async () => {
      throw Object.assign(new Error('not found'), { status: 404 })
    },
    ...(getMessage ? { getMessage } : {}),
    sendText: async (req) => {
      seq += 1
      sentCalls.push(req)
      return { id: `send-${seq}` }
    },
    waitForSend: async (id) => ({
      id,
      state: 'accepted',
      accountId: 'acc',
      destination: 'wxid_friend',
      localMessageId: `wx-out-${id}`,
    }),
  }
  const directory = {
    hasExactContact: async (target) => target === 'wxid_friend',
    resolve: async (target) => ({
      exact: true,
      matches: [{ id: target, kind: 'direct', displayName: '毁风' }],
      recommendedId: target,
    }),
  }
  const switches = new ControlSwitches({ sendChannelEnabled: true, autoSendReply: true })
  const config = {
    controlHost: '127.0.0.1',
    controlPort: 0,
    dryRun: false,
    sendWaitTimeoutMs: 5000,
    privateBubbleDelayMs: 0,
    requestBodyLimitBytes: 1024 * 1024,
  }
  const control = await startControlServer({
    config,
    client,
    directory,
    switches,
    adapter: { account: { id: 'acc' }, selfUsername: 'me', cursor: '1' },
    logger: { info() {}, warn() {}, error() {} },
  })
  const port = control.server.address().port
  const postSend = async (body) => {
    const res = await fetch(`http://127.0.0.1:${port}/send`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    })
    return { status: res.status, body: await res.json() }
  }
  try {
    await fn({ postSend, sentCalls })
  } finally {
    await control.close()
  }
}

test('仅当显式提供 2~3 条非清单短句 reply_bubbles 时拆多气泡，纯换行文本保持单气泡', () => {
  assert.deepEqual(
    resolvePrivateReplyBubbles('a\nb', ['啥类型的麻将啊。', '漂亮妹妹这个我保证不了的哈。', '抽不抽烟呢？打多大啊']),
    ['啥类型的麻将啊。', '漂亮妹妹这个我保证不了的哈。', '抽不抽烟呢？打多大啊'],
  )
  // 未提供结构化 reply_bubbles 时，文本中的 \n 不再触发魔法拆分。
  assert.deepEqual(
    resolvePrivateReplyBubbles('第一行\n第二行'),
    ['第一行\n第二行'],
  )
  assert.deepEqual(
    resolvePrivateReplyBubbles('1. 七点三缺一\n2. 八点二缺二', ['1. 七点三缺一', '2. 八点二缺二']),
    ['1. 七点三缺一\n2. 八点二缺二'],
  )
  assert.deepEqual(
    resolvePrivateReplyBubbles('a\nb\nc\nd', ['a', 'b', 'c', 'd']),
    ['a\nb\nc\nd'],
  )
})

test('延迟聚合私聊回复支持结构化 reply_bubbles + 合法 quote，仅首气泡携带 quote 与 replySource', async () => {
  await withBubbleControlServer(
    async ({ postSend, sentCalls }) => {
      const { status, body } = await postSend({
        to: 'wxid_friend',
        target_type: 'contact',
        exact_target: true,
        text: '基金绿起来也不含糊[旺柴]\n买啥都跌，跟你一个命',
        reply_bubbles: ['基金绿起来也不含糊[旺柴]', '买啥都跌，跟你一个命'],
        quote: { message_id: 'msg-100', server_id: '99887766' },
        source: 'delayed_input_batch_reply',
        source_trace_id: 'trace-bubble-1',
        native_reply_source: { account_id: 'acc', thread_id: 'wxid_friend', seq: 10 },
      })
      assert.equal(status, 200)
      assert.equal(body.ok, true)
      assert.equal(sentCalls.length, 2)
      assert.equal(sentCalls[0].text, '基金绿起来也不含糊[旺柴]')
      assert.equal(sentCalls[1].text, '买啥都跌，跟你一个命')
      assert.deepEqual(sentCalls[0].quote, { messageId: 'msg-100', serverId: '99887766' })
      assert.equal(sentCalls[1].quote, undefined)
      assert.ok(sentCalls[0].replySource)
      assert.equal(sentCalls[1].replySource, undefined)
      assert.equal(sentCalls[1].idempotencyKey, `${sentCalls[0].idempotencyKey}:part2`)
    },
    {
      getMessage: async (id) => ({
        id,
        threadId: 'wxid_friend',
        accountId: 'acc',
        serverId: '99887766',
        recall: false,
      }),
    },
  )
})

test('私聊自动回复的 quote 目标已撤回或跨会话时优雅降级为普通发送，不阻断回复', async () => {
  await withBubbleControlServer(
    async ({ postSend, sentCalls }) => {
      const { status, body } = await postSend({
        to: 'wxid_friend',
        target_type: 'contact',
        exact_target: true,
        text: '那晚点再说',
        quote: { message_id: 'msg-recalled', server_id: '123456' },
        source: 'delayed_input_batch_reply',
        source_trace_id: 'trace-quote-fallback',
      })
      assert.equal(status, 200)
      assert.equal(body.ok, true)
      assert.equal(sentCalls.length, 1)
      assert.equal(sentCalls[0].text, '那晚点再说')
      assert.equal(sentCalls[0].quote, undefined)
    },
    {
      getMessage: async (id) => ({
        id,
        threadId: 'wxid_friend',
        accountId: 'acc',
        serverId: '123456',
        recall: true,
      }),
    },
  )

  const crossThread = await resolveAutoReplyQuote({
    client: {
      accountId: 'acc',
      getMessage: async () => ({ threadId: 'wxid_other', accountId: 'acc', serverId: '123456', recall: false }),
    },
    rawQuote: { message_id: 'msg-other', server_id: '123456' },
    threadId: 'wxid_friend',
    accountId: 'acc',
    logger: { warn() {} },
  })
  assert.equal(crossThread, null)
})

test('人工手动经 /send 发送含换行文本时保持单气泡原样发送', async () => {
  await withBubbleControlServer(async ({ postSend, sentCalls }) => {
    const { status, body } = await postSend({
      to: 'wxid_friend',
      target_type: 'contact',
      exact_target: true,
      text: '第一句\n第二句',
      reply_bubbles: ['第一句', '第二句'],
    })
    assert.equal(status, 200)
    assert.equal(body.ok, true)
    assert.equal(sentCalls.length, 1)
    assert.equal(sentCalls[0].text, '第一句\n第二句')
  })
})

test('owner_self_chat_ack 仅允许发给 filehelper 或老板本人，且自动回复关闭时仍可回执', async () => {
  const sentCalls = []
  const client = {
    accountId: 'acc',
    contactPolicy: async () => ({ direct: false, group: false, recipients: [], observed: [], groupPermissions: [] }),
    getSendByKey: async () => { throw Object.assign(new Error('not found'), { status: 404 }) },
    sendText: async (req) => { sentCalls.push(req); return { id: 'send-ack-1' } },
    waitForSend: async (id) => ({ id, state: 'accepted', accountId: 'acc', destination: 'filehelper', localMessageId: 'ack-1' }),
  }
  const directory = { hasExactContact: async () => true, resolve: async (t) => ({ exact: true, matches: [{ id: t, kind: 'direct' }], recommendedId: t }) }
  const switches = new ControlSwitches({ sendChannelEnabled: true, autoSendReply: false })
  const control = await startControlServer({
    config: { controlHost: '127.0.0.1', controlPort: 0, dryRun: false, sendWaitTimeoutMs: 5000, requestBodyLimitBytes: 1024 * 1024 },
    client,
    directory,
    switches,
    adapter: { account: { id: 'acc' }, selfUsername: 'wxid_owner_self', cursor: '1' },
    logger: { info() {}, warn() {}, error() {} },
  })
  const port = control.server.address().port
  try {
    const okRes = await fetch(`http://127.0.0.1:${port}/send`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ to: 'filehelper', text: '[旁路] 已暂停自动回复', source: 'owner_self_chat_ack', source_trace_id: 'ack-1' }),
    })
    assert.equal(okRes.status, 200)
    assert.equal(sentCalls.length, 1)
    assert.equal(sentCalls[0].threadId, 'filehelper')

    // 严禁借用 owner_self_chat_ack 发给外部联系人（显式 403 硬拒绝，绝不回退普通分支）。
    const deniedRes = await fetch(`http://127.0.0.1:${port}/send`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ to: 'wxid_stranger', text: '[旁路] 越权测试', source: 'owner_self_chat_ack' }),
    })
    assert.equal(deniedRes.status, 403)
  } finally {
    await control.close()
  }
})
