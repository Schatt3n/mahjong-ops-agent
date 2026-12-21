import test from 'node:test'
import assert from 'node:assert/strict'
import { AgentWechatClient } from '../src/client.mjs'
import { ControlSwitches, startControlServer } from '../src/control.mjs'
import { getMoment, likeMoment, listMoments, unlikeMoment, validMomentId } from '../src/moments.mjs'

const SAMPLE_POST = {
  id: '15081444156163830266',
  author: 'wxid_friend_1',
  authorName: '熟客老王',
  text: '周末晒太阳',
  kind: 'images',
  createdAt: 1797848243,
  likedByMe: false,
  likes: [],
  comments: [],
  media: [{ index: 0, kind: 'image', width: 1440, height: 1081, full: true }],
  location: null,
  share: null,
  deleted: false,
}

/** 构造只命中本地桩的 Hub 客户端，校验鉴权头、账号作用域与禁止重定向。 */
function stubClient(handler) {
  return new AgentWechatClient({
    baseUrl: 'http://stub',
    accountId: 'acc',
    token: 'hub-token',
    fetchImpl: async (url, init) => {
      const prefix = 'http://stub/v1/accounts/acc/'
      assert.ok(url.startsWith(prefix), `unexpected url: ${url}`)
      assert.equal(init.headers.Authorization, 'Bearer hub-token')
      assert.equal(init.redirect, 'error')
      return handler(url.slice(prefix.length), init)
    },
  })
}

/** 启动绑定回环临时端口的控制面服务并在用例结束后关闭。 */
async function withMomentsControlServer({ client, sendChannelEnabled = false, dryRun = false, controlToken = 'ctrl-secret' }, fn) {
  const switches = new ControlSwitches({ sendChannelEnabled, autoSendReply: false })
  const config = {
    upstreamBaseUrl: 'http://stub',
    controlHost: '127.0.0.1',
    controlPort: 0,
    controlToken,
    agentToken: '',
    requestBodyLimitBytes: 64 * 1024,
    sendWaitTimeoutMs: 1_000,
    dryRun,
  }
  const control = await startControlServer({
    config,
    client,
    directory: { contacts: [], groups: [], refresh: async () => {}, resolve: async () => ({ candidates: [] }) },
    switches,
    adapter: { account: { id: 'acc' }, selfUsername: 'me', cursor: '42' },
    logger: { info() {}, warn() {}, error() {} },
  })
  const { port } = control.server.address()
  try {
    await fn(`http://127.0.0.1:${port}`, switches)
  } finally {
    await control.close()
  }
}

test('朋友圈 ID 校验拒绝路径穿越与空值', () => {
  assert.equal(validMomentId('15081444156163830266'), true)
  assert.equal(validMomentId('post_123-abc'), true)
  for (const bad of ['', '../escape', '123/like', '123?a=1', 'a b', null, undefined]) {
    assert.equal(validMomentId(bad), false)
  }
})

test('listMoments 与 getMoment 正确转发查询参数并规范化返回结构', async () => {
  const calls = []
  const client = stubClient((path, init) => {
    calls.push({ path, method: init.method })
    if (path.startsWith('moments?')) {
      return Response.json({
        items: [SAMPLE_POST, { id: '../bad' }],
        next: SAMPLE_POST.id,
        notice: null,
      })
    }
    if (path === `moments/${SAMPLE_POST.id}?refresh=true`) {
      return Response.json(SAMPLE_POST)
    }
    assert.fail(`unexpected path: ${path}`)
  })

  const listed = await listMoments(client, { author: 'wxid_friend_1', limit: 5, refresh: true })
  assert.equal(listed.ok, true)
  assert.equal(listed.items.length, 1)
  assert.equal(listed.items[0].id, SAMPLE_POST.id)
  assert.equal(listed.items[0].authorName, '熟客老王')
  assert.equal(listed.next, SAMPLE_POST.id)
  assert.equal(calls[0].path, 'moments?author=wxid_friend_1&limit=5&refresh=true')

  const detail = await getMoment(client, SAMPLE_POST.id, { refresh: true })
  assert.equal(detail.ok, true)
  assert.equal(detail.post.id, SAMPLE_POST.id)
  assert.equal(detail.post.text, '周末晒太阳')
})

test('likeMoment 与 unlikeMoment 调用上游幂等端点并拒绝非法 ID', async () => {
  const calls = []
  const client = stubClient((path, init) => {
    calls.push({ path, method: init.method })
    return Response.json({ ok: true })
  })

  const liked = await likeMoment(client, SAMPLE_POST.id)
  assert.deepEqual(liked, { ok: true, id: SAMPLE_POST.id, liked: true, result: { ok: true } })
  const unliked = await unlikeMoment(client, SAMPLE_POST.id)
  assert.deepEqual(unliked, { ok: true, id: SAMPLE_POST.id, liked: false, result: { ok: true } })
  assert.deepEqual(calls, [
    { path: `moments/${SAMPLE_POST.id}/like`, method: 'POST' },
    { path: `moments/${SAMPLE_POST.id}/like`, method: 'DELETE' },
  ])

  await assert.rejects(likeMoment(client, '../escape'), { status: 400 })
  await assert.rejects(unlikeMoment(client, 'bad/id'), { status: 400 })
})

test('控制面 /moments 路由强制鉴权、外发总开关门禁与 dry-run 保护', async () => {
  const hubCalls = []
  const client = stubClient((path, init) => {
    hubCalls.push({ path, method: init.method })
    if (path.startsWith('moments?')) return Response.json({ items: [SAMPLE_POST], next: null, notice: null })
    if (path === `moments/${SAMPLE_POST.id}`) return Response.json(SAMPLE_POST)
    if (path === `moments/${SAMPLE_POST.id}/like`) return Response.json({ changed: true })
    assert.fail(`unexpected hub call: ${init.method} ${path}`)
  })

  await withMomentsControlServer({ client, sendChannelEnabled: false }, async (baseUrl, switches) => {
    // 1. 未带凭证一律 401。
    const unauth = await fetch(`${baseUrl}/moments`)
    assert.equal(unauth.status, 401)

    const authHeaders = { Authorization: 'Bearer ctrl-secret', 'Content-Type': 'application/json' }

    // 2. 只读列表与详情在关闭外发总闸时依然可查。
    const listResp = await fetch(`${baseUrl}/moments?limit=3`, { headers: authHeaders })
    assert.equal(listResp.status, 200)
    const listJson = await listResp.json()
    assert.equal(listJson.ok, true)
    assert.equal(listJson.items[0].id, SAMPLE_POST.id)

    const detailResp = await fetch(`${baseUrl}/moments/detail?id=${SAMPLE_POST.id}`, { headers: authHeaders })
    assert.equal(detailResp.status, 200)
    assert.equal((await detailResp.json()).post.id, SAMPLE_POST.id)

    // 3. 外发总闸关闭时，点赞/取消点赞一律 403 拦截且绝不打到上游 Hub。
    const blockedLike = await fetch(`${baseUrl}/moments/like`, {
      method: 'POST',
      headers: authHeaders,
      body: JSON.stringify({ id: SAMPLE_POST.id }),
    })
    assert.equal(blockedLike.status, 403)
    assert.equal(hubCalls.length, 2)

    // 4. 开启外发总闸后，可正常手动点赞和取消点赞。
    const enableResp = await fetch(`${baseUrl}/send-channel`, {
      method: 'POST',
      headers: authHeaders,
      body: JSON.stringify({ enabled: true }),
    })
    assert.equal(enableResp.status, 200)
    const okLike = await fetch(`${baseUrl}/moments/like`, {
      method: 'POST',
      headers: authHeaders,
      body: JSON.stringify({ id: SAMPLE_POST.id }),
    })
    assert.equal(okLike.status, 200)
    assert.equal((await okLike.json()).liked, true)

    const okUnlike = await fetch(`${baseUrl}/moments/unlike`, {
      method: 'POST',
      headers: authHeaders,
      body: JSON.stringify({ id: SAMPLE_POST.id }),
    })
    assert.equal(okUnlike.status, 200)
    assert.equal((await okUnlike.json()).liked, false)

    // 5. 非法 ID 返回 400。
    const badLike = await fetch(`${baseUrl}/moments/like`, {
      method: 'POST',
      headers: authHeaders,
      body: JSON.stringify({ id: '../evil' }),
    })
    assert.equal(badLike.status, 400)
  })

  // 6. dry-run 模式下读写均返回 409。
  await withMomentsControlServer({ client, sendChannelEnabled: true, dryRun: true }, async (baseUrl) => {
    const dryResp = await fetch(`${baseUrl}/moments`, { headers: { Authorization: 'Bearer ctrl-secret' } })
    assert.equal(dryResp.status, 409)
  })
})
