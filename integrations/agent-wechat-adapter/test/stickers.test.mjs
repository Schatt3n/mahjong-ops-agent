import test from 'node:test'
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { AgentWechatClient } from '../src/client.mjs'
import { listSavedStickers, readSavedStickerPreview, sendSavedSticker } from '../src/stickers.mjs'

const id = '0123456789abcdef0123456789abcdef'
const assetId = `sticker_saved_${id}`
const bytes = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jR3QAAAAASUVORK5CYII=', 'base64')
const sourceSha256 = '1'.repeat(64)
const digest = data => createHash('sha256').update(data).digest('hex')
const preview = { contentType: 'image/png', byteLength: bytes.length, sha256: digest(bytes), sourceSha256,
  contentUrl: 'https://untrusted.example.com/thumbnail' }
const asset = { id: assetId, accountId: 'acc', kind: 'sticker', variant: 'original', state: 'available',
  sha256: sourceSha256, preview, contentUrl: '/elsewhere' }
const sendOptions = { threadId: 'wxid_target', stickerId: id, idempotencyKey: 'fixture-key', timeoutMs: 2000, checkSwitches() {} }
const receipt = { accountId: 'acc', id: 'job_1', threadId: sendOptions.threadId, kind: 'sticker_send',
  state: 'available', result: { serverAcceptance: 'accepted', profileWriteback: 'complete', messageId: 'local-1', serverMessageId: '321' } }

/** 全部请求只进入本地测试替身，并逐次检查认证、禁止重定向和账号作用域。 */
function clientFor(action) {
  const client = new AgentWechatClient({ baseUrl: 'http://stub', accountId: 'acc', token: 'fixture', fetchImpl: async (url, init) => {
    const base = 'http://stub/v1/accounts/acc/'
    assert.ok(url.startsWith(base))
    assert.equal(init.headers.Authorization, 'Bearer fixture')
    assert.equal(init.redirect, 'error')
    return action(url.slice(base.length), init)
  } })
  client.contactPolicy = async () => ({ direct: true, recipients: [{ thread_id: sendOptions.threadId }] })
  return client
}

test('收藏列表保留顺序与空标题，剥除链接、原件和无效的路径标识', async () => {
  const other = 'f'.repeat(32)
  const client = clientFor(path => {
    assert.equal(path, 'custom-stickers')
    return Response.json({ items: [{ id, caption: null, original: null }, { id: '../escape' },
      { id: other, caption: '笑'.repeat(127) + '😀结尾', original: asset }] })
  })
  assert.deepEqual(await listSavedStickers(client), { ok: true, items: [
    { id, caption: null }, { id: other, caption: '笑'.repeat(127) + '😀' },
  ] })
})

test('按单条收藏身份下载缺失的原件，只返回经校验的私有预览', async () => {
  const calls = []
  const job = { id: 'job_download', kind: 'download', assetId, accountId: 'acc', state: 'queued' }
  const client = clientFor((path, init) => {
    calls.push(path)
    if (path === 'sticker-downloads') {
      assert.deepEqual(JSON.parse(init.body), { stickerId: id })
      assert.ok(init.headers['Idempotency-Key'])
      return Response.json(job)
    }
    if (path === 'jobs/job_download') return Response.json({ ...job, state: 'available' })
    if (path === `media/${assetId}/content?representation=preview`) {
      return new Response(bytes, { headers: { 'Content-Type': 'image/png', 'X-Source-Sha256': sourceSha256 } })
    }
    assert.equal(path, `custom-stickers/${id}`)
    return Response.json({ id, original: calls.length === 1 ? { ...asset, state: 'pending', preview: null } : asset })
  })
  assert.deepEqual(await readSavedStickerPreview(client, id), {
    bytes, contentType: 'image/png', variant: 'thumbnail', representation: 'preview',
  })
  assert.equal(calls.length, 5)
})

test('预览拒绝穿越、越权附件、外链、过大的派生图及伪装的图片', async () => {
  for (const badId of ['../ab', 'https://other.example/a', encodeURIComponent('../escape'), id + '/file', 'a'.repeat(31) + '\n']) {
    await assert.rejects(readSavedStickerPreview(clientFor(() => assert.fail('禁止离开适配器')), badId), { status: 400 })
  }
  const mutations = [
    { item: { id: 'other', original: asset } },
    { asset: { accountId: 'other' } }, { asset: { id: '../escape' } }, { asset: { kind: 'image' } },
    { preview: { byteLength: 8 * 1024 * 1024 + 1 } }, { preview: { contentType: 'image/svg+xml' } },
    { preview: { sourceSha256: 'a'.repeat(64) } }, { preview: { sha256: 'a'.repeat(64) }, binary: bytes },
    { binary: Buffer.from('<html>a pretend picture</html>') },
    { binary: Buffer.from(bytes).fill(255, 16, 20) },
  ]
  for (const entry of mutations) {
    const blob = entry.binary
    const client = clientFor(path => {
      if (path === `custom-stickers/${id}`) {
        const metadata = { ...preview, ...(blob && { byteLength: blob.length, sha256: digest(blob) }), ...entry.preview }
        return Response.json(entry.item || { id, original: { ...asset, ...entry.asset, preview: metadata } })
      }
      assert.ok(blob)
      return new Response(blob, { headers: { 'Content-Type': 'image/png', 'X-Source-Sha256': sourceSha256 } })
    })
    await assert.rejects(readSavedStickerPreview(client, id))
  }
})

test('收藏表情发送使用原生 Saved 来源、幂等头与最终发送回执，重试只读取原任务', async () => {
  let submissions = 0
  const client = clientFor((path, init) => {
    if (path === 'sends/by-idempotency-key?key=fixture-key') {
      return submissions ? Response.json(receipt) : Response.json({}, { status: 404 })
    }
    if (path === 'jobs/job_1') return Response.json(receipt)
    assert.equal(path, 'sends')
    assert.equal(init.headers['Idempotency-Key'], 'fixture-key')
    assert.deepEqual(JSON.parse(init.body), { kind: 'sticker', threadId: sendOptions.threadId, source: { kind: 'saved', stickerId: id } })
    submissions++
    return Response.json({ ...receipt, state: 'queued', result: {} })
  })
  for (const deduplicated of [false, true]) {
    assert.deepEqual(await sendSavedSticker(client, sendOptions), { state: 'accepted', id: receipt.id, accountId: 'acc',
      destination: receipt.threadId, localMessageId: 'local-1', serverId: '321', deduplicated })
  }
  assert.equal(submissions, 1)
})

test('临提交撤权和待确认的上游回执各按原状态处理', async () => {
  const client = clientFor(path => {
    assert.ok(path.startsWith('sends/by-idempotency-key'))
    return Response.json({}, { status: 404 })
  })
  await assert.rejects(sendSavedSticker(client, { ...sendOptions, checkSwitches() { throw new Error('send channel disabled') } }))
  client.contactPolicy = async () => ({ direct: true, recipients: [] })
  await assert.rejects(sendSavedSticker(client, sendOptions), { status: 403 })
  for (const changed of [{ accountId: 'other' }, { threadId: 'other' }, { kind: 'download' }, { result: {} },
    { state: 'failed', result: { serverAcceptance: 'uncertain' } }]) {
    const changedClient = clientFor(() => Response.json({ ...receipt, ...changed }))
    assert.equal((await sendSavedSticker(changedClient, sendOptions)).state, 'needs_review')
  }
  const uncertain = clientFor(path => {
    if (path.includes('by-idempotency-key')) return Response.json({}, { status: 404 })
    throw new Error('connection closed')
  })
  assert.equal((await sendSavedSticker(uncertain, sendOptions)).state, 'needs_review')
})
