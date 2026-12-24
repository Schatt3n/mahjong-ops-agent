import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import test from 'node:test'
import { ControlSwitches, startControlServer } from '../src/control.mjs'

/** 启动带桩客户端的本地控制面，验证 /send-file 鉴权、校验与发送链路。 */
async function withFileControl({ client, sendChannelEnabled = true } = {}) {
  const switches = new ControlSwitches({ sendChannelEnabled, autoSendReply: false })
  const server = await startControlServer({
    config: {
      controlHost: '127.0.0.1',
      controlPort: 0,
      controlToken: 'test-control-token',
      dryRun: false,
      requestBodyLimitBytes: 1024 * 1024,
      sendWaitTimeoutMs: 5000,
    },
    client,
    directory: { contacts: [], groups: [], findExactGroup: async () => null },
    switches,
    logger: { info() {}, warn() {}, error() {} },
  })
  const port = server.server.address().port
  const baseUrl = `http://127.0.0.1:${port}`
  const post = (pathname, body, token = 'test-control-token') => fetch(`${baseUrl}${pathname}`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
    },
    body: JSON.stringify(body),
  })
  return { post, close: () => server.close() }
}

test('/send-file 强制鉴权、拦截非法文件名与空文件，并正常调用 client.sendFile 返回回执', async () => {
  const received = []
  const policy = {
    direct: true,
    group: false,
    recipients: [{ thread_id: 'wxid_friend_1', label: '老朋友' }],
    groupPermissions: [],
  }
  const client = {
    accountId: 'acc_1',
    contactPolicy: async () => policy,
    sendFile: async (args) => {
      received.push(args)
      return {
        id: 'job_file_1',
        state: 'accepted',
        accountId: 'acc_1',
        destination: args.threadId,
        serverId: '99887766',
        localMessageId: 'local_file_1',
        deduplicated: false,
      }
    },
  }
  const { post, close } = await withFileControl({ client })
  try {
    const rawBytes = Buffer.from('hello mahjong file', 'utf8')
    const base64 = rawBytes.toString('base64')
    const sha256 = createHash('sha256').update(rawBytes).digest('hex')
    const baseBody = {
      to: 'wxid_friend_1',
      target_type: 'direct',
      exact_target: true,
      source_trace_id: 'trace_manual_file_001',
      file: { filename: '账单.txt', content_type: 'text/plain', content_base64: base64 },
    }

    // 未携带令牌拒绝。
    const unauth = await post('/send-file', baseBody, '')
    assert.equal(unauth.status, 401)

    // 路径穿越文件名拒绝。
    const badName = await post('/send-file', {
      ...baseBody,
      file: { ...baseBody.file, filename: '../secret.txt' },
    })
    assert.equal(badName.status, 400)

    // 空文件拒绝。
    const emptyFile = await post('/send-file', {
      ...baseBody,
      file: { ...baseBody.file, content_base64: '' },
    })
    assert.equal(emptyFile.status, 400)

    // 合法文件发送成功并传给 client.sendFile。
    const okRes = await post('/send-file', baseBody)
    assert.equal(okRes.status, 200)
    const okJson = await okRes.json()
    assert.equal(okJson.ok, true)
    assert.equal(okJson.state, 'accepted')
    assert.equal(okJson.server_message_id, '99887766')
    assert.equal(received.length, 1)
    assert.equal(received[0].threadId, 'wxid_friend_1')
    assert.equal(received[0].filename, '账单.txt')
    assert.equal(received[0].contentType, 'text/plain')
    assert.equal(received[0].sha256, sha256)
    assert.deepEqual(received[0].bytes, rawBytes)
  } finally {
    await close()
  }
})
