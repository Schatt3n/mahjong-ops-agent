import test from 'node:test'
import assert from 'node:assert/strict'

import { splitPrivateReplyBubbles } from '../src/adapter.mjs'
import { ControlSwitches, startControlServer } from '../src/control.mjs'

/** 启动临时控制面以验证 /send 在延迟聚合回复与人工发送上的多气泡拆分边界。 */
async function withBubbleControlServer(fn) {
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

test('私聊恰好 2~3 行短句拆分为多气泡，清单与超过 3 行原样保留单气泡', () => {
  assert.deepEqual(
    splitPrivateReplyBubbles('都快十点了哥，八点那场赶不上啦[捂脸]\n你是说明晚八点还是今晚晚点打呀'),
    ['都快十点了哥，八点那场赶不上啦[捂脸]', '你是说明晚八点还是今晚晚点打呀'],
  )
  assert.deepEqual(
    splitPrivateReplyBubbles('啥类型的麻将啊。\n漂亮妹妹这个我保证不了的哈。\n抽不抽烟呢？打多大啊'),
    ['啥类型的麻将啊。', '漂亮妹妹这个我保证不了的哈。', '抽不抽烟呢？打多大啊'],
  )
  assert.deepEqual(splitPrivateReplyBubbles('刚好有一个，打吗？'), ['刚好有一个，打吗？'])
  assert.deepEqual(splitPrivateReplyBubbles('第一行\n第二行\n第三行\n第四行'), ['第一行\n第二行\n第三行\n第四行'])
  assert.deepEqual(splitPrivateReplyBubbles('1. 七点三缺一\n2. 八点二缺二'), ['1. 七点三缺一\n2. 八点二缺二'])
  assert.deepEqual(splitPrivateReplyBubbles('- 方案A\n- 方案B'), ['- 方案A\n- 方案B'])
})

test('延迟聚合私聊回复经 /send 自动拆成多气泡连发，仅首条携带 replySource', async () => {
  await withBubbleControlServer(async ({ postSend, sentCalls }) => {
    const { status, body } = await postSend({
      to: 'wxid_friend',
      target_type: 'contact',
      exact_target: true,
      text: '基金绿起来也不含糊[旺柴]\n买啥都跌，跟你一个命',
      source: 'delayed_input_batch_reply',
      source_trace_id: 'trace-bubble-1',
      native_reply_source: { account_id: 'acc', thread_id: 'wxid_friend', seq: 10 },
    })
    assert.equal(status, 200)
    assert.equal(body.ok, true)
    assert.equal(sentCalls.length, 2)
    assert.equal(sentCalls[0].text, '基金绿起来也不含糊[旺柴]')
    assert.equal(sentCalls[1].text, '买啥都跌，跟你一个命')
    assert.ok(sentCalls[0].replySource)
    assert.equal(sentCalls[1].replySource, undefined)
    assert.equal(sentCalls[1].idempotencyKey, `${sentCalls[0].idempotencyKey}:part2`)
  })
})

test('人工手动经 /send 发送含换行文本时保持单气泡原样发送', async () => {
  await withBubbleControlServer(async ({ postSend, sentCalls }) => {
    const { status, body } = await postSend({
      to: 'wxid_friend',
      target_type: 'contact',
      exact_target: true,
      text: '第一句\n第二句',
    })
    assert.equal(status, 200)
    assert.equal(body.ok, true)
    assert.equal(sentCalls.length, 1)
    assert.equal(sentCalls[0].text, '第一句\n第二句')
  })
})
