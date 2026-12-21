/** 朋友圈能力适配：通过当前账号的原生 Hub 接口提供只读列表/详情及受控点赞/取消点赞。 */
import { UpstreamError } from './client.mjs'

const MOMENT_ID_RE = /^[0-9A-Za-z_-]{1,64}$/
const AUTHOR_ID_RE = /^[0-9A-Za-z_@.-]{1,128}$/
const DEFAULT_LIMIT = 20
const MAX_LIMIT = 100

/** 校验朋友圈动态 ID，拒绝路径穿越与非法字符。 */
export function validMomentId(id) {
  return typeof id === 'string' && MOMENT_ID_RE.test(id)
}

/** 校验可选的作者微信号过滤参数，防止拼入非法查询字符。 */
export function validAuthorId(author) {
  return typeof author === 'string' && AUTHOR_ID_RE.test(author)
}

/** 解析并钳制分页条数（1..100，默认 20）。 */
function normalizeLimit(rawLimit) {
  if (rawLimit === undefined || rawLimit === null || rawLimit === '') return DEFAULT_LIMIT
  const parsed = Number(rawLimit)
  if (!Number.isInteger(parsed) || parsed < 1 || parsed > MAX_LIMIT) {
    throw new UpstreamError(`limit must be an integer between 1 and ${MAX_LIMIT}`, {
      status: 400,
      code: 'invalid_moments_limit',
    })
  }
  return parsed
}

/** 规范化单条朋友圈动态投影，只保留稳定可消费的公开字段。 */
function normalizeMomentItem(item) {
  if (!item || typeof item !== 'object' || !validMomentId(item.id)) return null
  return {
    id: item.id,
    author: typeof item.author === 'string' ? item.author : '',
    authorName: typeof item.authorName === 'string' ? item.authorName : '',
    text: typeof item.text === 'string' ? item.text : '',
    kind: typeof item.kind === 'string' ? item.kind : '',
    createdAt: Number.isFinite(Number(item.createdAt)) ? Number(item.createdAt) : null,
    likedByMe: Boolean(item.likedByMe),
    likes: Array.isArray(item.likes) ? item.likes : [],
    comments: Array.isArray(item.comments) ? item.comments : [],
    media: Array.isArray(item.media) ? item.media : [],
    location: item.location && typeof item.location === 'object' ? item.location : null,
    share: item.share && typeof item.share === 'object' ? item.share : null,
    deleted: Boolean(item.deleted),
  }
}

/** 拉取朋友圈动态流或指定好友的相册（按时间倒序）。 */
export async function listMoments(client, { author = '', before = '', limit = DEFAULT_LIMIT, refresh = false } = {}, signal) {
  const params = new URLSearchParams()
  const cleanAuthor = String(author || '').trim()
  if (cleanAuthor) {
    if (!validAuthorId(cleanAuthor)) {
      throw new UpstreamError('invalid author id', { status: 400, code: 'invalid_moments_author' })
    }
    params.set('author', cleanAuthor)
  }
  const cleanBefore = String(before || '').trim()
  if (cleanBefore) {
    if (!validMomentId(cleanBefore)) {
      throw new UpstreamError('invalid before cursor', { status: 400, code: 'invalid_moments_before' })
    }
    params.set('before', cleanBefore)
  }
  params.set('limit', String(normalizeLimit(limit)))
  if (refresh) params.set('refresh', 'true')

  const page = await client.accountRequest(`/moments?${params.toString()}`, { signal })
  if (!Array.isArray(page?.items)) {
    throw new UpstreamError('invalid moments list response', { status: 502, code: 'invalid_moments_response' })
  }
  return {
    ok: true,
    items: page.items.map(normalizeMomentItem).filter(Boolean),
    next: typeof page.next === 'string' && page.next ? page.next : null,
    notice: page.notice ?? null,
  }
}

/** 读取单条朋友圈动态及其完整点赞与评论列表。 */
export async function getMoment(client, momentId, { refresh = false } = {}, signal) {
  if (!validMomentId(momentId)) {
    throw new UpstreamError('invalid moment id', { status: 400, code: 'invalid_moment_id' })
  }
  const query = refresh ? '?refresh=true' : ''
  const raw = await client.accountRequest(`/moments/${encodeURIComponent(momentId)}${query}`, { signal })
  const post = normalizeMomentItem(raw?.post || raw)
  if (!post) {
    throw new UpstreamError('invalid moment detail response', { status: 502, code: 'invalid_moments_response' })
  }
  return { ok: true, post }
}

/** 给指定朋友圈动态点赞；上游按动态 ID 保持幂等（已点赞再次调用不报错）。 */
export async function likeMoment(client, momentId, signal) {
  if (!validMomentId(momentId)) {
    throw new UpstreamError('invalid moment id', { status: 400, code: 'invalid_moment_id' })
  }
  const result = await client.accountRequest(`/moments/${encodeURIComponent(momentId)}/like`, {
    method: 'POST',
    signal,
  })
  return { ok: true, id: momentId, liked: true, result: result ?? null }
}

/** 取消对指定朋友圈动态的点赞；上游保持幂等。 */
export async function unlikeMoment(client, momentId, signal) {
  if (!validMomentId(momentId)) {
    throw new UpstreamError('invalid moment id', { status: 400, code: 'invalid_moment_id' })
  }
  const result = await client.accountRequest(`/moments/${encodeURIComponent(momentId)}/like`, {
    method: 'DELETE',
    signal,
  })
  return { ok: true, id: momentId, liked: false, result: result ?? null }
}
