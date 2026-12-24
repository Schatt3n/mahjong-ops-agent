/** 老板工作台收藏表情：只读当前账号的收藏投影，并把原生下载或发送任务核对到具体来源。 */
import { setTimeout as pause } from 'node:timers/promises'
import { randomUUID } from 'node:crypto'
import { UpstreamError } from './client.mjs'

const PREVIEW_LIMIT = 8 * 1024 * 1024
const MAX_EDGE = 4096
const PNG = Buffer.from('89504e470d0a1a0a', 'hex')

/** 微信以规范化的小写 MD5 表示表情内容，路径和媒体 URL 均不能作为选择项。 */
export function validStickerId(id) {
  return typeof id === 'string' && id.length === 32 && !/[^0-9a-f]/.test(id)
}

/** 校验可选的微信官方表情商店专辑 ID，拒绝空白、路径字符或异常超长字符串。 */
export function validStickerPackId(packId) {
  return typeof packId === 'string' && /^[A-Za-z0-9._-]{1,128}$/.test(packId)
}

/** 列表仅保留点选所需的标识和短标题；单条详情才包含带鉴权的媒体引用。 */
export async function listSavedStickers(client) {
  const page = await client.accountRequest('/custom-stickers')
  if (!Array.isArray(page?.items)) throw new UpstreamError('invalid sticker list', { status: 502 })
  return { ok: true, items: page.items.filter(item => validStickerId(item?.id)).map(item => ({
    id: item.id,
    caption: typeof item.caption === 'string' ? Array.from(item.caption.toWellFormed()).slice(0, 128).join('') : null,
  })) }
}

/** 固定解析 PNG 的 IHDR 或 JPEG 的帧头，在输出前核对实际图片类型及像素边长。 */
function previewFits(bytes, mime) {
  const fits = (width, height) => width > 0 && height > 0 && width <= MAX_EDGE && height <= MAX_EDGE
  if (mime === 'image/png') {
    return bytes.length >= 33 && bytes.subarray(0, 8).equals(PNG) && bytes.readUInt32BE(8) === 13 &&
      bytes.toString('ascii', 12, 16) === 'IHDR' && fits(bytes.readUInt32BE(16), bytes.readUInt32BE(20))
  }
  if (bytes.length < 4 || bytes.readUInt16BE(0) !== 0xffd8) return false
  let offset = 2
  while (offset + 4 <= bytes.length && bytes[offset] === 0xff) {
    while (bytes[offset] === 0xff) offset++
    if (offset + 3 > bytes.length) return false
    const marker = bytes[offset++]
    if (marker === 0xda || marker === 0xd9) return false
    const length = bytes.readUInt16BE(offset)
    if (length < 2 || offset + length > bytes.length) return false
    if ([0xc0, 0xc1, 0xc2].includes(marker)) {
      return length >= 8 && fits(bytes.readUInt16BE(offset + 5), bytes.readUInt16BE(offset + 3))
    }
    offset += length
  }
  return false
}

/** 同一任务只跟随原账号、原类型和原标识，切换资源或超过时限时由调用方保守处理。 */
async function finishJob(client, job, matches, signal) {
  const id = job?.id
  if (typeof id !== 'string' || !/^[A-Za-z0-9_-]{1,128}$/.test(id)) return null
  while (job?.id === id && job.accountId === client.accountId && matches(job)) {
    if (!['running', 'queued'].includes(job.state)) return job
    await pause(250, undefined, { signal })
    job = await client.mediaJob(id, { signal })
  }
  return null
}

/** 先向 Hub 读单条收藏，再按需取得原图并回读预览；所有响应 URL 和路径字段均不参与寻址。 */
export async function readSavedStickerPreview(client, stickerId, signal) {
  if (!validStickerId(stickerId)) throw new UpstreamError('invalid sticker', { status: 400 })
  const deadline = AbortSignal.timeout(15_000)
  const options = { signal: signal ? AbortSignal.any([signal, deadline]) : deadline }
  const assetId = `sticker_saved_${stickerId}`
  const readAsset = async () => {
    const item = await client.accountRequest(`/custom-stickers/${stickerId}`, options)
    if (item?.id !== stickerId || !item.original) throw new UpstreamError('sticker unavailable', { status: 404 })
    const asset = item.original
    if (asset.id !== assetId || asset.accountId !== client.accountId || asset.kind !== 'sticker' ||
        asset.variant !== 'original' || asset.messageId != null) throw new UpstreamError('invalid sticker asset', { status: 502 })
    return asset
  }
  let asset = await readAsset()
  if (asset.state !== 'available') {
    if (asset.state === 'unavailable' && !asset.retryable) throw new UpstreamError('sticker unavailable', { status: 404 })
    // 下载键属于本次读取。失败任务会被 Hub 按键永久复用，重新点选应能重新取得原图。
    const download = await client.accountRequest('/sticker-downloads', {
      ...options, method: 'POST', headers: { 'Idempotency-Key': `mahjong-sticker-preview:${randomUUID()}` },
      body: { stickerId },
    })
    const result = await finishJob(client, download, job => job.kind === 'download' && job.assetId === assetId, options.signal)
    if (result?.state !== 'available') throw new UpstreamError('sticker download unavailable', { status: 502 })
    asset = await readAsset()
  }
  const preview = asset.preview
  if (asset.state !== 'available' || !['image/png', 'image/jpeg'].includes(preview?.contentType)) {
    throw new UpstreamError('sticker preview unavailable', { status: 404 })
  }
  if (!/^[a-f0-9]{64}$/.test(preview.sha256) || !/^[a-f0-9]{64}$/.test(asset.sha256) ||
      preview.sourceSha256 !== asset.sha256 || !Number.isSafeInteger(preview.byteLength) || preview.byteLength <= 0) {
    throw new UpstreamError('invalid sticker preview metadata', { status: 502 })
  }
  if (preview.byteLength > PREVIEW_LIMIT) throw new UpstreamError('sticker preview too large', { status: 413 })
  const bytes = await client.mediaContent(assetId, preview, { ...options, representation: 'preview', maxBytes: PREVIEW_LIMIT })
  if (!previewFits(bytes, preview.contentType)) throw new UpstreamError('unsupported sticker preview', { status: 415 })
  return { bytes, contentType: preview.contentType, variant: 'thumbnail', representation: 'preview' }
}

/** 同一人工请求只追踪原生幂等任务；支持自定义收藏与已添加商店专辑（packId）表情发送。 */
export async function sendSavedSticker(client, { threadId, stickerId, packId = null, idempotencyKey, checkSwitches, timeoutMs }) {
  const signal = AbortSignal.timeout(Math.max(1, timeoutMs))
  let job
  try {
    job = await client.getSendByKey(idempotencyKey, { signal, redirect: 'error' })
  } catch (error) {
    if (error.status !== 404) throw error
  }
  const deduplicated = Boolean(job)
  if (!job) job = await client.submitSavedSticker({ threadId, stickerId, packId, idempotencyKey, checkSwitches, signal })
  try {
    job = await finishJob(client, job, item => item.kind === 'sticker_send' && item.threadId === threadId, signal)
  } catch {
    // 提交后即便轮询失败，也只允许沿原幂等键回读，禁止将超时回报为发送失败。
    return { state: 'needs_review' }
  }
  if (!job) return { state: 'needs_review' }
  const { result, id } = job
  if (job.state === 'available' && result?.serverAcceptance === 'accepted' && result.profileWriteback === 'complete' &&
      typeof result.messageId === 'string' && /^[^\s\p{Cc}]{1,256}$/u.test(result.messageId) &&
      typeof result.serverMessageId === 'string' && /^[1-9]\d{0,19}$/.test(result.serverMessageId)) {
    return { id, state: 'accepted', accountId: client.accountId, destination: threadId, deduplicated,
      serverId: result.serverMessageId, localMessageId: result.messageId }
  }
  const rejected = ['failed', 'cancelled', 'unsupported', 'expired'].includes(job.state) &&
    !['uncertain', 'accepted'].includes(result?.serverAcceptance)
  return { id, state: rejected ? job.state : 'needs_review' }
}
