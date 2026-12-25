/**
 * 本地控制面：兼容 wechaty 桥接的外发合同，并提供联系人消歧、定向刷新与开关查询。
 *
 * 只绑定回环地址。`/health` 永远可读；配置了控制 token 时其余路由必须带
 * `X-Mahjong-Agent-Token` 或 `Authorization: Bearer`。Python Runtime 通过
 * `MAHJONG_WECHATY_OUTBOUND_TOKEN` 发送同一个 token。定向联系人刷新和后台回复
 * 必须经过鉴权，未配置控制 token 时使用共用的 Runtime token。
 */
import http from 'node:http'
import { createHash, timingSafeEqual } from 'node:crypto'
import { UpstreamError } from './client.mjs'
import { readObservedMedia } from './media.mjs'
import { listSavedStickers, readSavedStickerPreview, sendSavedSticker, validStickerId, validStickerPackId } from './stickers.mjs'
import { getMoment, likeMoment, listMoments, unlikeMoment, validMomentId } from './moments.mjs'
import { displayNameOf, isChatroomId, isPersonalContact, sendIdempotencyKey } from './normalize.mjs'
import { filterListedGroups } from './group-directory.mjs'
import { directAutomation, groupAutomation, groupPermissionMode, hasManualRecipientScope, isDirectContactId,
  isGroupPermissionId, permitsRecipientSend, validAutomation } from './contact-policy.mjs'
import {
  consoleConversation,
  consoleConversations,
  consoleConversationScope,
  scheduleMissingFriendRemarkRefresh,
} from './conversation-console.mjs'
import { recordConversationSend } from './conversation-sends.mjs'
import { FriendRequestError, handleFriendRequests } from './friend-requests.mjs'
import {
  resolveAutoReplyQuote,
  resolvePrivateReplyBubbles,
  sendRemainingPrivateBubbles,
} from './adapter.mjs'

const MAX_TEXT_LENGTH = 10_000
const MAX_IMAGE_BYTES = 5 * 1024 * 1024
const MAX_IMAGE_BASE64_LENGTH = 4 * Math.ceil(MAX_IMAGE_BYTES / 3)
const IMAGE_BODY_LIMIT = MAX_IMAGE_BASE64_LENGTH + 8192
const MAX_FILE_BYTES = 20 * 1024 * 1024
const MAX_FILE_BASE64_LENGTH = 4 * Math.ceil(MAX_FILE_BYTES / 3)
const FILE_BODY_LIMIT = MAX_FILE_BASE64_LENGTH + 16384
const IMAGE_SIGNATURES = new Map([
  ['image/png', Buffer.from('89504e470d0a1a0a', 'hex')],
  ['image/jpeg', Buffer.from('ffd8ff', 'hex')],
])

class HttpError extends Error {
  constructor(status, message, details = {}) {
    super(message)
    this.name = 'HttpError'
    this.status = status
    this.details = details
  }
}

/** 常量时间比较 token，避免长度差异泄漏。 */
function tokenMatches(provided, expected) {
  const left = Buffer.from(String(provided || ''))
  const right = Buffer.from(String(expected || ''))
  if (!left.length || left.length !== right.length) return false
  return timingSafeEqual(left, right)
}

/** 从请求头提取控制面 token，兼容专用头和 Bearer。 */
function requestToken(request) {
  const header = request.headers['x-mahjong-agent-token']
  if (typeof header === 'string' && header) return header
  const authorization = String(request.headers.authorization || '')
  return authorization.toLowerCase().startsWith('bearer ') ? authorization.slice(7).trim() : ''
}

/** 以 no-store JSON 响应控制面请求，避免缓存敏感状态。 */
function sendJson(response, status, payload) {
  const body = JSON.stringify(payload, null, 2)
  response.writeHead(status, {
    'Content-Type': 'application/json; charset=utf-8',
    'Cache-Control': 'no-store',
    'Content-Length': Buffer.byteLength(body),
  })
  response.end(body)
}

/** 私有响应只返回已核验的媒体质量，并禁止浏览器缓存或猜测内容类型。 */
function sendMedia(response, media) {
  const headers = {
    'Content-Type': media.contentType,
    'Content-Length': media.bytes.length,
    'Cache-Control': 'private, no-store',
    'X-Content-Type-Options': 'nosniff',
    'X-Mahjong-Media-Variant': media.variant,
    'X-Mahjong-Media-Representation': media.representation,
  }
  if (media.contentType === 'image/x-wxgf') headers['Content-Disposition'] = 'attachment; filename="sticker.wxgf"'
  response.writeHead(200, headers)
  response.end(media.bytes)
}

/** 限长读取 JSON 请求体；超限直接断开，避免把内存打满。 */
async function readJsonBody(request, limitBytes, { privateBody = false } = {}) {
  if (Number(request.headers['content-length']) > limitBytes) {
    throw new HttpError(413, `request body exceeds ${limitBytes} bytes`)
  }
  const chunks = []
  let total = 0
  for await (const chunk of request) {
    total += chunk.length
    if (total > limitBytes) throw new HttpError(413, `request body exceeds ${limitBytes} bytes`)
    chunks.push(chunk)
  }
  if (!chunks.length) return {}
  try {
    const parsed = JSON.parse(Buffer.concat(chunks).toString('utf8'))
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      throw new Error('body must be a JSON object')
    }
    return parsed
  } catch (error) {
    throw new HttpError(400, privateBody ? 'invalid JSON body' : `invalid JSON body: ${error?.message || error}`)
  }
}

/** 媒体手动发送必须绑定已选的精确会话及稳定的人工请求标识。 */
function requireManualMediaEnvelope(body) {
  if ('text' in body || body.source != null || body.exact_target !== true ||
      typeof body.source_trace_id !== 'string' || !/^[A-Za-z0-9_-]{8,128}$/.test(body.source_trace_id)) {
    throw new HttpError(400, 'media sends require an exact, manually selected recipient and request identity')
  }
}

/** 图片只接受固定 MIME 和标准 Base64，错误与回执均不回显剪贴板内容。 */
function readImageSendBody(body) {
  const { content_type: contentType, content_base64: base64 } = body.image || {}
  const signature = IMAGE_SIGNATURES.get(contentType)
  if (!signature || typeof base64 !== 'string' || !base64) {
    throw new HttpError(400, 'a PNG or JPEG image is required')
  }
  if (base64.length > MAX_IMAGE_BASE64_LENGTH) throw new HttpError(413, 'image exceeds 5 MiB')
  const bytes = Buffer.from(base64, 'base64')
  if (bytes.length > MAX_IMAGE_BYTES) throw new HttpError(413, 'image exceeds 5 MiB')
  if (bytes.toString('base64') !== base64 || !bytes.subarray(0, signature.length).equals(signature)) {
    throw new HttpError(400, 'invalid image data')
  }
  return { contentType, bytes, sha256: createHash('sha256').update(bytes).digest('hex') }
}

/** 普通文件校验文件名、非空标准 Base64 和 20 MiB 上限，错误与回执不回显文件内容。 */
function readFileSendBody(body) {
  const { filename: rawName, content_type: rawType, content_base64: base64 } = body.file || {}
  const filename = typeof rawName === 'string' ? rawName.trim() : ''
  if (!filename || filename.length > 255 || /[\\/\0\p{Cc}]/u.test(filename) || filename === '.' || filename === '..') {
    throw new HttpError(400, 'a valid filename is required')
  }
  const contentType = typeof rawType === 'string' && rawType.trim() && rawType.length <= 128 && !/[\r\n\0\p{Cc}]/u.test(rawType)
    ? rawType.trim()
    : 'application/octet-stream'
  if (typeof base64 !== 'string' || !base64) {
    throw new HttpError(400, 'file content is required')
  }
  if (base64.length > MAX_FILE_BASE64_LENGTH) throw new HttpError(413, 'file exceeds 20 MiB')
  const bytes = Buffer.from(base64, 'base64')
  if (!bytes.length) throw new HttpError(400, 'file content cannot be empty')
  if (bytes.length > MAX_FILE_BYTES) throw new HttpError(413, 'file exceeds 20 MiB')
  if (bytes.toString('base64') !== base64) {
    throw new HttpError(400, 'invalid file data')
  }
  return { filename, contentType, bytes, sha256: createHash('sha256').update(bytes).digest('hex') }
}

/** 运行时开关；只在内存中保存，进程重启回到配置里的安全默认。 */
export class ControlSwitches {
  constructor({ sendChannelEnabled = false, autoSendReply = false } = {}) {
    this.sendChannelEnabled = Boolean(sendChannelEnabled)
    this.autoSendReply = Boolean(autoSendReply)
    this.sendChannelUpdatedAt = new Date().toISOString()
    this.autoSendReplyUpdatedAt = new Date().toISOString()
  }
}

/** 在联系人/群缓存里按精确 id 查找，优先于名字匹配。 */
function exactTarget(directory, kind, target) {
  if (kind === 'group') {
    const group = directory.groups.find((item) => String(item.id || item.roomId || '') === target)
    return group ? { threadId: target, kind: 'group', displayName: displayNameOf(group, target) } : null
  }
  const contact = directory.contacts.find((item) => String(item.username || item.id || '') === target)
  return isPersonalContact(contact) ? { threadId: target, kind: 'direct', displayName: displayNameOf(contact, target) } : null
}

/**
 * 把用户输入解析成唯一会话。
 *
 * 允许“精确 wxid/群 id”或“唯一完全匹配的名字”；重名、仅前缀命中和模糊命中一律
 * 返回 409 + 候选，绝不替业务系统挑人。已选会话模式只接受当前精确标识，避免旧选择被同名联系人替代。
 */
export async function resolveTarget(directory, rawTarget, rawKind = '', {
  exactOnly = false, allowedRecipients = null, allowUnlistedGroups = false, allowUnlistedDirect = false, excludedIds = null,
} = {}) {
  const target = String(rawTarget || '').trim()
  if (!target) throw new HttpError(400, 'target is required')
  const kindHint = String(rawKind || '').toLowerCase()
  const kind = ['room', 'group'].includes(kindHint) ? 'group' : ['contact', 'direct'].includes(kindHint) ? 'direct' : ''

  if (exactOnly) {
    if (kind === 'direct' && !(await directory.hasExactContact(target))) {
      throw new HttpError(409, 'selected contact is no longer available; choose an exact target again')
    }
    return { threadId: target, kind }
  }

  await directory.refresh()
  if (target.endsWith('@chatroom')) {
    return { threadId: target, kind: 'group', displayName: exactTarget(directory, 'group', target)?.displayName || target }
  }
  const byId = exactTarget(directory, kind || 'direct', target) || (kind ? null : exactTarget(directory, 'group', target))
  if (byId && !excludedIds?.has(byId.threadId) && (!allowedRecipients || byId.kind === 'group' || allowUnlistedDirect ||
      allowedRecipients.some(item => item.thread_id === byId.threadId))) return byId

  const resolved = await directory.resolve(target, { kind, allowedRecipients, allowUnlistedGroups, allowUnlistedDirect, excludedIds })
  if (resolved.recommendedId && !resolved.ambiguous) {
    const candidate = resolved.candidates.find((item) => item.id === resolved.recommendedId)
    return {
      threadId: resolved.recommendedId,
      kind: candidate?.kind === 'group' ? 'group' : 'direct',
      displayName: candidate?.displayName || resolved.recommendedId,
    }
  }
  throw new HttpError(409, 'target is ambiguous or not found; confirm an exact candidate', {
    query: target,
    kind: resolved.kind,
    candidates: resolved.candidates,
    exact_count: resolved.exactCount,
    ambiguous: resolved.ambiguous,
  })
}

/** 从实时外发名单选目标；已选择的会话只按精确标识匹配，名称只用于原有调用。 */
function resolveAllowedTarget(recipients, rawTarget, kind, { exactOnly = false } = {}) {
  const target = String(rawTarget || '').trim()
  if (!target) throw new HttpError(400, 'target is required')
  const eligible = recipients.filter(item =>
    !kind || (isChatroomId(item.thread_id) ? 'group' : 'direct') === kind)
  let recipient = eligible.find(item => item.thread_id === target)
  if (!recipient && !exactOnly) {
    const named = eligible.filter(item => [item.label, ...(item.aliases || [])].includes(target))
    if (named.length > 1) throw new HttpError(409, 'multiple allowlisted recipients have this name; use an exact identifier')
    recipient = named[0]
  }
  if (!recipient) throw new HttpError(403, 'recipient is outside the outbound allowlist')
  return { threadId: recipient.thread_id, kind: isChatroomId(recipient.thread_id) ? 'group' : 'direct' }
}

/** 手动候选可以匹配群覆盖，自动路径继续只读取原有授权；群观察不进入候选。 */
function permissionLookup(policy, manual) {
  const observed = new Set()
  const labels = new Map(policy.recipients.map(item => [item.thread_id, item]))
  for (const entry of policy.groupPermissions || []) {
    if (entry.mode === 'observe') observed.add(entry.thread_id)
    else if (manual && entry.mode === 'allowlist' && !labels.has(entry.thread_id)) labels.set(entry.thread_id, entry)
  }
  for (const id of observed) labels.delete(id)
  return {
    allowedRecipients: policy.direct || policy.group || labels.size ? [...labels.values()] : null,
    allowUnlistedGroups: !policy.group,
    allowUnlistedDirect: !policy.direct,
    excludedIds: observed,
  }
}

/** 联系人权限页只暴露操作者选择需要的姓名、备注和精确标识。 */
function contactPolicyPayload(policy, candidates = []) {
  if (!policy || policy.invalid) throw new HttpError(409, '联系人权限文件不可读或不属于当前微信账号。')
  const entries = [
    ...policy.recipients.filter(item => isDirectContactId(item.thread_id)).map(item =>
      ({ id: item.thread_id, displayName: item.label, mode: 'allowlist' })),
    ...(policy.managedOnly || []).map(item => ({ id: item.thread_id, displayName: item.label, mode: 'managed_only' })),
    ...policy.observed.map(item => ({ id: item.thread_id, displayName: item.label, mode: 'observe' })),
  ].map(row => ({ ...row, automation: directAutomation(policy, row.id) }))
  const modes = new Map(entries.map(item => [item.id, item.mode]))
  return {
    ok: true,
    managed: policy.managed,
    entries,
    candidates: candidates.filter(item => isDirectContactId(item.id)).map(item => ({
      id: item.id,
      kind: 'direct',
      displayName: item.displayName,
      remark: item.remark ?? null,
      nickname: item.nickname ?? null,
      alias: item.alias ?? null,
      mode: modes.get(item.id) || 'unassigned',
      automation: directAutomation(policy, item.id),
    })),
  }
}

/** 只接收授权布尔值，群授权开始时间由适配器写入。 */
function requestedAutomation(body) {
  if (!validAutomation(body) || (body.mode === 'observe' && (body.managed === true || body.auto_reply === true))) {
    throw new HttpError(400, '仅观察时不能开启托管或自动回复。请核对权限选项。')
  }
  const flags = {}
  if (body.managed !== undefined) flags.managed = body.managed
  if (body.auto_reply !== undefined) flags.auto_reply = body.auto_reply
  return flags
}

/** 授权需核实当前通讯录；名单中已知的精确联系人可在通讯录不可用时撤销。 */
async function updateContactPermission(body, client, directory) {
  const { recipient_id: id, mode } = body
  if (!isDirectContactId(id) || !['allowlist', 'managed_only', 'observe'].includes(mode)) {
    throw new HttpError(400, '请选择精确的微信联系人和有效权限。')
  }
  const automation = requestedAutomation(body)
  if (mode === 'managed_only' && (automation.managed === false || automation.auto_reply === true)) {
    throw new HttpError(400, '仅托管允许处理私聊消息，自动回复必须关闭。')
  }
  const previous = await client.contactPolicy()
  if (previous.invalid) {
    throw new HttpError(409, '联系人权限文件不可读或不属于当前微信账号。')
  }
  const known = mode === 'observe' && [...previous.recipients, ...previous.observed, ...(previous.managedOnly || [])]
    .find(item => item.thread_id === id)
  const person = known ? { username: id, displayName: known.label } : await directory.findExactContact(id).catch(() => {
    throw new HttpError(502, '暂时无法核对当前微信通讯录，请稍后重试。')
  })
  if (!person) throw new HttpError(404, '当前通讯录中找不到这个联系人，请重新选择。')
  const { name, ...contact } = publicContact(person)
  const policy = await client.saveContactPermission(id, name, mode, automation).catch(() => {
    throw new HttpError(500, '保存联系人权限失败，请检查本机权限文件是否可写。')
  })
  if (policy?.conflict) throw new HttpError(400, '私聊自动回复需要开启托管。')
  const { candidates: [recipient], ...result } = contactPolicyPayload(policy, [{ ...contact, displayName: name }])
  return { ...result, recipient }
}

/** 只暴露联系人展示与寻址字段，不返回内部 payload。 */
function publicContact(contact) {
  const id = String(contact.username || contact.id || '')
  return {
    id,
    name: displayNameOf(contact, id),
    remark: contact.remark ?? null,
    nickname: contact.nickname ?? null,
    alias: contact.alias ?? null,
  }
}

/** 刷新已选的精确私聊联系人；权限页可读回仅托管或观察资料，无需授予外发。 */
async function refreshSelectedContact(body, client, directory, { policyRecord = false } = {}) {
  const id = body.recipient_id
  // 排除 URI 路径特例和群标识，避免请求被解释成另一条路由或群对象。
  if (!isDirectContactId(id)) {
    throw new HttpError(400, '请选择一位微信联系人后刷新资料。')
  }
  const policy = await client.contactPolicy()
  if (policyRecord) {
    if (policy.invalid) throw new HttpError(409, '联系人权限文件不可读或不属于当前微信账号。')
    const entries = [...policy.recipients, ...policy.observed, ...(policy.managedOnly || [])]
    if (!entries.some(item => item.thread_id === id)) throw new HttpError(404, '权限名单中没有这个联系人。')
  } else if (policy.direct) {
    resolveAllowedTarget(policy.recipients, id, 'direct', { exactOnly: true })
  }
  let result
  try {
    result = await directory.refreshContact(id)
  } catch (error) {
    if (error.code === 'refresh_contact_not_found') {
      throw new HttpError(404, '未找到可刷新的微信联系人。')
    }
    if (error.code === 'refresh_contact_failed') {
      throw new HttpError(502, '微信未完成这次联系人刷新，请稍后重试。')
    }
    throw new HttpError(502, '暂时无法核对微信联系人刷新结果，请稍后重试。')
  }
  if (result.pending) return { ok: false, pending: true }
  const { name, ...contact } = publicContact(result.contact)
  return { ok: true, recipient: { ...contact, kind: 'direct', displayName: name }, projection: result.projection }
}

/** 只暴露群名称和群 id，避免泄漏多余的上游字段。 */
function publicRoom(group) {
  const id = String(group.id || group.roomId || '')
  return {
    id,
    name: displayNameOf(group, id),
    topic: String(group.displayName || ''),
    remark: group.remark ?? null,
  }
}

/** 输出可编辑群权限和当前生效值；原名单的群在继承时仍有白名单资格。 */
function groupPermissionRow(policy, id, displayName) {
  const override = groupPermissionMode(policy, id)
  const inherited = policy.group && policy.recipients.some(entry => entry.thread_id === id)
  return {
    id, kind: 'group', displayName, remark: null, nickname: null, alias: null,
    mode: override || (inherited ? 'allowlist' : 'unassigned'), override, automation: groupAutomation(policy, id),
  }
}

/** 精确匹配已保存的通讯录资料，缺失的联系人仍以权限标签显示和搜索。 */
function permissionEntries(policy, savedContacts, needle) {
  const byId = new Map(savedContacts.filter(item => item && item.deleted !== true)
    .map(item => [String(item.username || item.id || ''), item]))
  const matches = (...fields) => !needle || fields.some(value =>
    typeof value === 'string' && value.toLocaleLowerCase().includes(needle))
  const contacts = []
  for (const row of contactPolicyPayload(policy).entries) {
    const saved = byId.get(row.id)
    const { name, remark = null, nickname = null, alias = null } = saved ? publicContact(saved) : {}
    const displayName = name && name !== row.id ? name : row.displayName
    if (matches(row.id, row.displayName, displayName, remark, nickname, alias)) {
      contacts.push({ ...row, kind: 'direct', displayName, remark, nickname, alias })
    }
  }
  const groups = new Map()
  for (const entry of [...policy.recipients, ...policy.groupPermissions]) {
    if (isGroupPermissionId(entry.thread_id)) groups.set(entry.thread_id, entry.label)
  }
  const groupRows = [...groups].filter(([id, label]) => matches(id, label))
    .map(([id, label]) => groupPermissionRow(policy, id, label))
  return [...contacts, ...groupRows]
}

/** 权限和通讯录列表只读本机已保存资料，不触发微信同步或放行外发。 */
async function readPermissionRoster(client, directory, params) {
  const view = params.get('view') || 'policy'
  const query = (params.get('query') || '').trim()
  const cursor = params.get('cursor') || ''
  const limitText = params.get('limit') || '40'
  const limit = Number(limitText)
  if (!['policy', 'contacts', 'groups'].includes(view) || Buffer.byteLength(query) > 256 ||
      Buffer.byteLength(cursor) > 8192 || !/^\d+$/u.test(limitText) || !Number.isInteger(limit) || limit < 1 || limit > 100) {
    throw new HttpError(400, '联系人和群的分页参数无效。')
  }
  const policy = await client.contactPolicy()
  if (policy.invalid) throw new HttpError(409, '联系人权限文件不可读或不属于当前微信账号。')
  const info = { ok: true, account_id: client.accountId, managed: policy.managed }
  if (view === 'policy') {
    const offset = Number(cursor || '0')
    if ((cursor && !/^\d+$/u.test(cursor)) || !Number.isSafeInteger(offset)) {
      throw new HttpError(400, '授权名单分页参数无效。')
    }
    const needle = query.toLocaleLowerCase()
    if (policy.recipients.some(item => isDirectContactId(item.thread_id)) || policy.observed.length || policy.managedOnly?.length) {
      await directory.refreshSavedContacts()
    }
    const entries = permissionEntries(policy, directory.contacts, needle)
    return { ...info, items: entries.slice(offset, offset + limit),
      nextCursor: offset + limit < entries.length ? String(offset + limit) : null }
  }

  // 群目录和详情共用读取预算，给 Runtime 的控制面代理留出响应时间。
  const groupReadSignal = view === 'groups' ? AbortSignal.timeout(8_000) : undefined
  let upstream
  try {
    const options = { search: query, cursor: cursor || null, limit }
    upstream = view === 'groups'
      ? await client.listGroups(options, { signal: groupReadSignal })
      : await client.listContacts(options)
  } catch (error) {
    if (error.status === 409) throw new HttpError(409, '通讯录分页已过期，请重新加载。')
    throw new HttpError(502, '暂时无法读取当前微信通讯录，请稍后重试。')
  }
  const nextCursor = upstream?.nextCursor ?? null
  if (!Array.isArray(upstream?.items) || (nextCursor !== null &&
      (typeof nextCursor !== 'string' || !nextCursor || Buffer.byteLength(nextCursor) > 8192))) {
    throw new HttpError(502, '暂时无法读取当前微信通讯录，请稍后重试。')
  }
  const current = upstream.items.filter(row => row && row.deleted !== true)
  if (view === 'groups') {
    const groups = current.filter(room => isGroupPermissionId(String(room.id || room.roomId || '')))
    const listed = await filterListedGroups(client, groups, { signal: groupReadSignal })
    const items = listed.map(publicRoom).map(room => groupPermissionRow(policy, room.id, room.name))
    return { ...info, items, nextCursor }
  }
  const rows = current.filter(isPersonalContact).map(publicContact)
    .map(({ name, ...contact }) => ({ ...contact, displayName: name }))
  return { ...info, items: contactPolicyPayload(policy, rows).candidates, nextCursor }
}

/** 新授予群白名单须核实当前群目录，已登记的群可无需连接即撤销或继承。 */
async function updateGroupPermission(body, client, directory) {
  const { recipient_id: id, mode } = body
  if (!isGroupPermissionId(id) || !['allowlist', 'observe', 'inherit'].includes(mode)) {
    throw new HttpError(400, '请选择精确的微信群和有效权限。')
  }
  const automation = requestedAutomation(body)
  const policy = await client.contactPolicy()
  if (policy.invalid) throw new HttpError(409, '联系人权限文件不可读或不属于当前微信账号。')
  const known = mode !== 'allowlist' && !Object.values(automation).includes(true) &&
    [...policy.groupPermissions, ...policy.recipients].find(item => item.thread_id === id)
  const room = known ? { roomId: id, displayName: known.label } : await directory.findExactGroup(id).catch(() => {
    throw new HttpError(502, '暂时无法核对当前微信群目录，请稍后重试。')
  })
  if (!room) throw new HttpError(404, '当前目录中找不到这个微信群，请重新选择。')
  const name = displayNameOf(room, id)
  const saved = await client.saveGroupPermission(id, name, mode, automation).catch(() => {
    throw new HttpError(500, '保存群权限失败，请检查本机权限文件是否可写。')
  })
  if (!saved || saved.invalid) throw new HttpError(409, '联系人权限文件不可读或不属于当前微信账号。')
  return { ok: true, account_id: client.accountId, item: groupPermissionRow(saved, id, name) }
}

/** 兼容旧回执，并保留上游给出的本地消息 ID 和创建时间供已投递消息对账。 */
function statePayload(state) {
  const accepted = state?.state === 'accepted'
  const localId = accepted && typeof state.localMessageId === 'string' ? state.localMessageId : ''
  const serverId = accepted && typeof state.serverId === 'string' ? state.serverId : ''
  const createdAt = accepted && typeof state.createdAt === 'string' ? state.createdAt : ''
  return {
    send_id: String(state?.id || ''),
    state: String(state?.state || ''),
    message_id: String(state?.localMessageId || state?.serverId || ''),
    ...(localId ? { local_message_id: localId } : {}),
    ...(serverId ? { server_message_id: serverId } : {}),
    ...(createdAt ? { message_created_at: createdAt } : {}),
    error_code: state?.errorCode ? String(state.errorCode) : null,
  }
}

/**
 * 启动控制面。
 *
 * 返回 `{ server, close }`；调用方负责在收到信号时关闭。
 */
export async function startControlServer({ config, client, directory, switches, adapter, logger = console }) {
  const server = http.createServer(async (request, response) => {
    const pathname = new URL(request.url || '/', 'http://127.0.0.1').pathname
    try {
      if (request.method === 'OPTIONS') {
        sendJson(response, 200, { ok: true })
        return
      }
      if (pathname === '/health' && request.method === 'GET') {
        const policy = await client.contactPolicy()
        sendJson(response, 200, {
          ok: true,
          adapter: 'agent-wechat',
          upstream_base_url: config.upstreamBaseUrl,
          account_id: adapter?.account?.id || client.accountId || '',
          own_username: adapter?.selfUsername || '',
          dry_run: Boolean(config.dryRun),
          send_channel_enabled: switches.sendChannelEnabled,
          send_channel_updated_at: switches.sendChannelUpdatedAt,
          auto_send_reply: switches.autoSendReply,
          direct_contact_policy_enabled: policy.direct,
          outbound_recipient_policy_enabled: policy.direct || policy.group,
          contact_policy_editable: !config.dryRun,
          auto_send_reply_updated_at: switches.autoSendReplyUpdatedAt,
          known_contact_count: directory.contacts.length,
          known_room_count: directory.groups.length,
          cursor: String(adapter?.cursor || ''),
        })
        return
      }

      if (pathname === '/friend-requests' && request.method === 'POST') {
        // 好友状态与写操作始终要求可信 Runtime 凭据，独立于其他回环控制路由的配置。
        const token = config.controlToken || config.agentToken
        if (!token || !tokenMatches(requestToken(request), token)) {
          throw new FriendRequestError(401, 'friend_unauthorized')
        }
        const body = await readJsonBody(request, config.requestBodyLimitBytes)
        const result = await handleFriendRequests({ body, client, config, switches, token, directory })
        sendJson(response, 200, result)
        return
      }

      if (config.controlToken && !tokenMatches(requestToken(request), config.controlToken)) {
        sendJson(response, 401, { ok: false, error: 'unauthorized' })
        return
      }

      if (pathname === '/listener-status' && request.method === 'GET') {
        // SSE 监听独立于健康检查；只返回有据可查的连接状态和已确认游标。
        sendJson(response, 200, { ok: true, transport: 'agent-wechat-native',
          listener: { ready: false, ...adapter?.listener, confirmed_cursor: adapter?.cursor ?? null } })
        return
      }

      if (['/moments', '/moments/detail'].includes(pathname) && request.method === 'GET') {
        // 朋友圈动态属于当前账号的私有数据，回环调用也必须携带受信任控制面凭证。
        const token = config.controlToken || config.agentToken
        if (!token || !tokenMatches(requestToken(request), token)) {
          sendJson(response, 401, { ok: false, error: 'unauthorized' })
          return
        }
        if (config.dryRun) {
          sendJson(response, 409, { ok: false, error: 'moments is disabled in dry-run mode', code: 'moments_dry_run' })
          return
        }
        const query = new URL(request.url, 'http://127.0.0.1').searchParams
        const refresh = ['1', 'true', 'yes'].includes(String(query.get('refresh') || '').toLowerCase())
        const controller = new AbortController()
        response.once('close', () => controller.abort())
        if (pathname === '/moments') {
          const payload = await listMoments(
            client,
            {
              author: query.get('author') || '',
              before: query.get('before') || '',
              limit: query.get('limit') || undefined,
              refresh,
            },
            controller.signal,
          )
          sendJson(response, 200, payload)
        } else {
          const ids = query.getAll('id')
          if (ids.length !== 1 || !validMomentId(ids[0])) throw new HttpError(400, 'invalid moment id')
          const payload = await getMoment(client, ids[0], { refresh }, controller.signal)
          sendJson(response, 200, payload)
        }
        return
      }

      if (['/moments/like', '/moments/unlike'].includes(pathname) && request.method === 'POST') {
        // 朋友圈写操作同时受控制面鉴权与外发总开关约束，默认仅允许显式手动触发。
        const token = config.controlToken || config.agentToken
        if (!token || !tokenMatches(requestToken(request), token)) {
          sendJson(response, 401, { ok: false, error: 'unauthorized' })
          return
        }
        if (config.dryRun) {
          sendJson(response, 409, { ok: false, error: 'moments is disabled in dry-run mode', code: 'moments_dry_run' })
          return
        }
        if (!switches.sendChannelEnabled) {
          sendJson(response, 403, { ok: false, error: 'send channel is disabled', code: 'send_channel_disabled' })
          return
        }
        const body = await readJsonBody(request, 8192)
        const momentId = typeof body.id === 'string' ? body.id.trim() : ''
        if (!validMomentId(momentId)) throw new HttpError(400, 'invalid moment id')
        const controller = new AbortController()
        response.once('close', () => controller.abort())
        const result = pathname === '/moments/like'
          ? await likeMoment(client, momentId, controller.signal)
          : await unlikeMoment(client, momentId, controller.signal)
        logger.info?.(`moments ${pathname === '/moments/like' ? 'like' : 'unlike'} id=${momentId}`)
        sendJson(response, 200, result)
        return
      }

      if (['/stickers', '/stickers/preview'].includes(pathname) && request.method === 'GET') {
        // 收藏属于当前账号的私有资料，回环调用也须带 Runtime 的凭证。
        const token = config.controlToken || config.agentToken
        if (!token || !tokenMatches(requestToken(request), token)) {
          sendJson(response, 401, { ok: false, error: 'unauthorized' })
          return
        }
        if (pathname === '/stickers') {
          sendJson(response, 200, await listSavedStickers(client))
        } else {
          const ids = new URL(request.url, 'http://127.0.0.1').searchParams.getAll('id')
          if (ids.length !== 1 || !validStickerId(ids[0])) throw new HttpError(400, 'invalid sticker id')
          const controller = new AbortController()
          response.once('close', () => controller.abort())
          const media = await readSavedStickerPreview(client, ids[0], controller.signal)
          if (!response.destroyed) sendMedia(response, media)
        }
        return
      }

      if (pathname === '/media' && request.method === 'GET') {
        // Unlike ordinary loopback controls, media always requires a trusted Runtime credential.
        const token = config.controlToken || config.agentToken
        if (!token || !tokenMatches(requestToken(request), token)) {
          sendJson(response, 401, { ok: false, error: 'media_unauthorized', code: 'media_unauthorized' })
          return
        }
        if (config.dryRun) throw new UpstreamError('media is disabled in dry-run mode', { status: 409, code: 'media_dry_run' })
        const query = new URL(request.url, 'http://127.0.0.1').searchParams
        const keys = ['account_id', 'thread_id', 'message_id', 'representation']
        if (keys.some(key => query.getAll(key).length !== 1)) {
          throw new UpstreamError('an exact media reference is required', { status: 400, code: 'invalid_media_reference' })
        }
        const accountId = query.get('account_id')
        const threadId = query.get('thread_id')
        const requireScope = async () => {
          const scope = await consoleConversationScope(client, accountId)
          if (!scope.has(threadId)) {
            throw new UpstreamError('media source was not found', { status: 404, code: 'media_source_mismatch' })
          }
        }
        const controller = new AbortController()
        response.once('close', () => controller.abort())
        await requireScope()
        if (controller.signal.aborted) return
        const media = await readObservedMedia(client, {
          accountId, threadId, messageId: query.get('message_id'), representation: query.get('representation'),
          signal: controller.signal,
        })
        // A permission removal during a download also invalidates the response.
        await requireScope()
        if (!response.destroyed) sendMedia(response, media)
        return
      }

      if (pathname === '/send-channel' && request.method === 'GET') {
        sendJson(response, 200, {
          ok: true,
          send_channel_enabled: switches.sendChannelEnabled,
          updated_at: switches.sendChannelUpdatedAt,
        })
        return
      }
      if (pathname === '/send-channel' && request.method === 'POST') {
        const body = await readJsonBody(request, config.requestBodyLimitBytes)
        if (typeof body.enabled !== 'boolean') throw new HttpError(400, 'enabled must be boolean')
        if (body.enabled && config.dryRun) throw new HttpError(409, 'dry_run mode cannot enable sending')
        switches.sendChannelEnabled = body.enabled
        switches.sendChannelUpdatedAt = new Date().toISOString()
        logger.info?.(`send_channel_enabled=${switches.sendChannelEnabled}`)
        sendJson(response, 200, {
          ok: true,
          send_channel_enabled: switches.sendChannelEnabled,
          updated_at: switches.sendChannelUpdatedAt,
        })
        return
      }

      if (pathname === '/auto-send' && request.method === 'GET') {
        sendJson(response, 200, {
          ok: true,
          auto_send_reply: switches.autoSendReply,
          updated_at: switches.autoSendReplyUpdatedAt,
        })
        return
      }
      if (pathname === '/auto-send' && request.method === 'POST') {
        const body = await readJsonBody(request, config.requestBodyLimitBytes)
        if (typeof body.enabled !== 'boolean') throw new HttpError(400, 'enabled must be boolean')
        if (body.enabled && config.dryRun) throw new HttpError(409, 'dry_run mode cannot enable sending')
        switches.autoSendReply = body.enabled
        switches.autoSendReplyUpdatedAt = new Date().toISOString()
        logger.info?.(`auto_send_reply=${switches.autoSendReply}`)
        sendJson(response, 200, {
          ok: true,
          auto_send_reply: switches.autoSendReply,
          updated_at: switches.autoSendReplyUpdatedAt,
        })
        return
      }

      if (pathname === '/contacts' && request.method === 'GET') {
        await directory.refresh()
        sendJson(response, 200, { ok: true, contacts: directory.contacts.filter(isPersonalContact).map(publicContact) })
        return
      }
      if (['/contacts/refresh', '/contact-policy/refresh'].includes(pathname) && request.method === 'POST') {
        const token = config.controlToken || config.agentToken
        if (!token || !tokenMatches(requestToken(request), token)) {
          sendJson(response, 401, { ok: false, error: 'unauthorized' })
          return
        }
        const policyRecord = pathname === '/contact-policy/refresh'
        if (policyRecord && config.dryRun) throw new HttpError(409, '只读演练期间不能刷新联系人资料。')
        const body = await readJsonBody(request, config.requestBodyLimitBytes)
        const result = await refreshSelectedContact(body, client, directory, { policyRecord })
        sendJson(response, result.pending ? 202 : 200, result)
        return
      }
      if ((pathname === '/permission-roster' && request.method === 'GET') ||
          (pathname === '/group-permission' && request.method === 'POST')) {
        const token = config.controlToken || config.agentToken
        if (!token || !tokenMatches(requestToken(request), token)) {
          sendJson(response, 401, { ok: false, error: 'unauthorized' })
          return
        }
        if (pathname === '/permission-roster') {
          const params = new URL(request.url, 'http://127.0.0.1').searchParams
          sendJson(response, 200, await readPermissionRoster(client, directory, params))
          return
        }
        if (config.dryRun) throw new HttpError(409, '只读演练模式不能保存群权限。')
        const body = await readJsonBody(request, config.requestBodyLimitBytes)
        sendJson(response, 200, await updateGroupPermission(body, client, directory))
        return
      }
      if (['/console-conversations', '/console-conversation'].includes(pathname) && request.method === 'GET') {
        const token = config.controlToken || config.agentToken
        if (!token || !tokenMatches(requestToken(request), token)) {
          sendJson(response, 401, { ok: false, error: 'unauthorized' })
          return
        }
        if (pathname === '/console-conversations') {
          sendJson(response, 200, await consoleConversations(client))
          return
        }
        const params = new URL(request.url, 'http://127.0.0.1').searchParams
        const threadId = params.get('thread_id') || ''
        const kind = params.get('kind') || ''
        const cursor = params.get('cursor') || ''
        const limitText = params.get('limit') || '40'
        const limit = Number(limitText)
        if (!(kind === 'direct' && isDirectContactId(threadId) || kind === 'group' && isGroupPermissionId(threadId)) ||
          Buffer.byteLength(cursor) > 8192 || /\p{Cc}/u.test(cursor) || !/^\d{1,2}$/u.test(limitText) || limit < 1 || limit > 60) {
          throw new HttpError(400, '请选择有效的微信会话。')
        }
        const { status, payload } = await consoleConversation({ client, directory, ledgerPath: config.deliveryLedgerPath,
          threadId, kind, cursor, limit, ownUsername: adapter?.selfUsername })
        sendJson(response, status, payload)
        return
      }
      if (pathname === '/contact-policy' && ['GET', 'POST'].includes(request.method)) {
        const token = config.controlToken || config.agentToken
        if (!token || !tokenMatches(requestToken(request), token)) {
          sendJson(response, 401, { ok: false, error: 'unauthorized' })
          return
        }
        if (request.method === 'POST') {
          if (config.dryRun) throw new HttpError(409, '只读演练期间不能修改联系人权限。')
          const body = await readJsonBody(request, config.requestBodyLimitBytes)
          sendJson(response, 200, await updateContactPermission(body, client, directory))
          return
        }
        const query = (new URL(request.url, 'http://127.0.0.1').searchParams.get('query') || '').trim()
        if (Buffer.byteLength(query) > 256) throw new HttpError(400, '搜索词太长。')
        const policy = await client.contactPolicy()
        const result = query && !policy.invalid ? await directory.resolve(query, { kind: 'direct' }) : { candidates: [] }
        sendJson(response, 200, contactPolicyPayload(policy, result.candidates))
        return
      }
      if (pathname === '/rooms' && request.method === 'GET') {
        await directory.refresh()
        const rooms = await filterListedGroups(client, directory.groups)
        sendJson(response, 200, { ok: true, rooms: rooms.map(publicRoom) })
        return
      }

      if (pathname === '/group-members' && request.method === 'GET') {
        const token = config.controlToken || config.agentToken
        if (!token || !tokenMatches(requestToken(request), token)) {
          sendJson(response, 401, { ok: false, error: 'unauthorized' })
          return
        }
        const query = new URL(request.url, 'http://127.0.0.1').searchParams
        const roomId = String(query.get('room_id') || '').trim()
        if (!isChatroomId(roomId)) throw new HttpError(400, 'invalid room_id')
        const members = []
        let cursor = null
        for (let pageIdx = 0; pageIdx < 5; pageIdx += 1) {
          const page = await client.listGroupMembers(roomId, cursor)
          const items = Array.isArray(page?.items) ? page.items : []
          for (const item of items) {
            if (!item || typeof item !== 'object') continue
            const id = String(item.id || item.username || '').trim()
            if (!id) continue
            members.push({
              id,
              username: String(item.username || id),
              nickname: typeof item.nickname === 'string' ? item.nickname : '',
              roomDisplayName: typeof item.roomDisplayName === 'string' ? item.roomDisplayName : '',
              displayName: typeof item.displayName === 'string' ? item.displayName : '',
            })
          }
          const next = typeof page?.nextCursor === 'string' ? page.nextCursor : (typeof page?.next === 'string' ? page.next : '')
          if (!next || next === cursor || members.length >= 150) break
          cursor = next
        }
        // 新设备或重建 profile 后台首次拉取托管群成员时，顺手异步补刷本地 remark 为空的好友备注。
        const missingRemarkIds = []
        for (const member of members) {
          const cached = directory.contact?.(member.id)
          if (cached && cached.relation === 'friend' && !String(cached.remark || '').trim()) {
            missingRemarkIds.push(member.id)
          }
        }
        scheduleMissingFriendRemarkRefresh({
          client,
          accountId: client.accountId,
          contactIds: missingRemarkIds,
        })
        sendJson(response, 200, { ok: true, room_id: roomId, members })
        return
      }

      if (pathname === '/resolve' && request.method === 'GET') {
        const url = new URL(request.url || '/', 'http://127.0.0.1')
        const query = url.searchParams.get('query') || ''
        const rawKind = url.searchParams.get('kind') || ''
        const kind = ['room', 'group'].includes(rawKind.toLowerCase())
          ? 'group'
          : ['contact', 'direct'].includes(rawKind.toLowerCase())
            ? 'direct'
            : ''
        const policy = await client.contactPolicy()
        const resolved = await directory.resolve(query, { kind, ...permissionLookup(policy, true) })
        sendJson(response, 200, { ok: true, ...resolved })
        return
      }

      if (['/send', '/send-image', '/send-file', '/send-sticker'].includes(pathname) && request.method === 'POST') {
        const imageSend = pathname === '/send-image'
        const fileSend = pathname === '/send-file'
        const stickerSend = pathname === '/send-sticker'
        const token = config.controlToken || config.agentToken
        if ((imageSend || fileSend || stickerSend) && (!token || !tokenMatches(requestToken(request), token))) {
          sendJson(response, 401, { ok: false, error: 'unauthorized' })
          return
        }
        const bodyLimit = fileSend ? FILE_BODY_LIMIT : imageSend ? IMAGE_BODY_LIMIT : config.requestBodyLimitBytes
        const body = await readJsonBody(request, bodyLimit,
          { privateBody: imageSend || fileSend || stickerSend })
        const result = await handleSend({ body, config, client, directory, switches, adapter, logger, imageSend, fileSend, stickerSend })
        sendJson(response, 200, result)
        return
      }

      if (pathname === '/deliver-ingress-reply' && request.method === 'POST') {
        const token = config.controlToken || config.agentToken
        if (!token || !tokenMatches(requestToken(request), token)) {
          sendJson(response, 401, { ok: false, error: 'unauthorized' })
          return
        }
        const { payload, result } = await readJsonBody(request, config.requestBodyLimitBytes)
        const delivery = await deliverIngressReply(adapter, payload, result)
        sendJson(response, 200, { ok: true, ...delivery })
        return
      }

      if (pathname === '/typing' && request.method === 'POST') {
        const token = config.controlToken || config.agentToken
        if (!token || !tokenMatches(requestToken(request), token)) {
          sendJson(response, 401, { ok: false, error: 'unauthorized' })
          return
        }
        const body = await readJsonBody(request, config.requestBodyLimitBytes)
        const outcome = await handleTyping({ body, config, client, switches, logger })
        sendJson(response, 200, outcome)
        return
      }

      if (pathname === '/replay-spool' && request.method === 'POST') {
        await adapter?.replaySpool?.()
        sendJson(response, 200, { ok: true, replayed: true })
        return
      }

      sendJson(response, 404, { ok: false, error: 'not found' })
    } catch (error) {
      if (pathname === '/friend-requests') {
        const outcome = error instanceof FriendRequestError ? error : error instanceof HttpError
          ? new FriendRequestError(error.status, 'invalid_friend_request')
          : new FriendRequestError(503, 'friend_adapter_unavailable')
        if (!response.destroyed) sendJson(response, outcome.status, outcome.payload())
        return
      }
      if (['/stickers', '/stickers/preview'].includes(pathname)) {
        const status = [400, 403, 404, 409, 413, 415].includes(error.status) ? error.status : 502
        if (!response.destroyed) sendJson(response, status, { ok: false, error: 'sticker_unavailable' })
        return
      }
      if (pathname === '/media') {
        if (response.destroyed) return
        const pending = ['AbortError', 'TimeoutError'].includes(error?.name)
        const status = pending ? 503 : error instanceof UpstreamError &&
          [400, 404, 409, 410, 413, 503].includes(error.status) ? error.status : 502
        const code = pending ? 'media_pending' : error instanceof UpstreamError &&
          /^[a-z0-9_]{1,80}$/.test(error.code || '') ? error.code : 'media_unavailable'
        sendJson(response, status, { ok: false, error: code, code })
        return
      }
      const status = error instanceof HttpError ? error.status : 500
      if (status >= 500) logger.error?.(`control ${pathname} failed: ${error?.stack || error}`)
      sendJson(response, status, { ok: false, error: error?.message || String(error), ...(error?.details || {}) })
    }
  })

  await new Promise((resolve, reject) => {
    server.once('error', reject)
    server.listen(config.controlPort, config.controlHost, () => {
      server.off('error', reject)
      resolve()
    })
  })
  logger.info?.(`control server=http://${config.controlHost}:${config.controlPort}`)

  return {
    server,
    close: () =>
      new Promise((resolve) => {
        server.close(() => resolve())
      }),
  }
}

/** 只交还同一账号的原生入站回复，继续走既有自动外发授权、去重和人工回复检查。 */
async function deliverIngressReply(adapter, payload, result) {
  const raw = payload?.payload
  const source = payload?.source_message_id
  if (payload?.channel !== 'agent-wechat' || payload.self_message ||
      raw?.direction !== 'incoming' || !adapter?.account?.id || raw.account_id !== adapter.account.id ||
      typeof source !== 'string' || !source || raw.id !== source ||
      typeof raw.threadId !== 'string' || !raw.threadId ||
      result?.ok !== true || result.channel !== 'agent-wechat' ||
      !result.route_result || typeof result.route_result !== 'object' || Array.isArray(result.route_result)) {
    throw new HttpError(400, 'invalid ingress reply source')
  }
  const outcome = await adapter.maybeSendReply(payload, result)
  const state = outcome?.state
  if (state === 'accepted' && outcome.accountId === raw.account_id && outcome.destination === raw.threadId) {
    const messageId = outcome.serverId || outcome.localMessageId
    return { delivery_state: state, ...(typeof messageId === 'string' && messageId ? { message_id: messageId } : {}) }
  }
  if (state === 'accepted') return { delivery_state: 'needs_review' }
  if (['failed', 'needs_review', 'cancelled', 'already_delivered', 'owner_already_replied'].includes(state)) {
    return { delivery_state: state }
  }
  // 等待超时留下的非终态可能已被微信接受，保留待核对结果，避免后台重复投递。
  return { delivery_state: state ? 'needs_review' : 'withheld' }
}

/** 受控转发私聊输入状态指示器；权限与自动回复同源，任何上游异常均降级返回而不阻塞主流程。 */
async function handleTyping({ body, config, client, switches, logger }) {
  const threadId = typeof body?.thread_id === 'string'
    ? body.thread_id.trim()
    : typeof body?.to === 'string'
      ? body.to.trim()
      : ''
  if (!threadId) throw new HttpError(400, 'thread_id is required')
  if ('active' in body && typeof body.active !== 'boolean') {
    throw new HttpError(400, 'active must be boolean')
  }
  const active = body.active !== false
  const mode = body.mode === undefined ? 'typing' : String(body.mode)
  if (!['typing', 'recording'].includes(mode)) {
    throw new HttpError(400, 'mode must be typing or recording')
  }
  if (!isDirectContactId(threadId)) {
    return { ok: true, skipped: true, reason: 'unsupported_thread', thread_id: threadId }
  }
  if (config.dryRun) {
    return { ok: true, skipped: true, reason: 'dry_run', thread_id: threadId }
  }
  if (!switches.sendChannelEnabled) {
    return { ok: true, skipped: true, reason: 'send_channel_disabled', thread_id: threadId }
  }
  if (!switches.autoSendReply) {
    return { ok: true, skipped: true, reason: 'auto_send_disabled', thread_id: threadId }
  }
  const policy = await client.contactPolicy()
  if (policy.invalid || !permitsRecipientSend(policy, threadId, false)) {
    return { ok: true, skipped: true, reason: 'recipient_not_allowed', thread_id: threadId }
  }
  if (typeof client.setThreadTyping !== 'function') {
    return { ok: true, skipped: true, reason: 'typing_unsupported', thread_id: threadId }
  }
  try {
    const upstream = await client.setThreadTyping({ threadId, active, mode, timeoutMs: 2_000 })
    return {
      ok: true,
      skipped: false,
      thread_id: threadId,
      active,
      mode,
      delivered: Boolean(upstream?.delivered),
      status: String(upstream?.status || ''),
    }
  } catch (error) {
    logger?.warn?.(`typing ${active ? 'start' : 'stop'} degraded thread=${threadId}: ${error?.message || error}`)
    return {
      ok: false,
      degraded: true,
      thread_id: threadId,
      active,
      error: String(error?.code || error?.name || 'typing_failed'),
    }
  }
}

/** 执行一次外发；仅在控制面调用，业务权限和内容审查已在 Runtime 完成。 */
async function handleSend({ body, config, client, directory, switches, adapter, logger, imageSend, fileSend, stickerSend }) {
  // 备用桥接的账号及接入版本只在该桥接有效，延迟回复也不能跨传输外发。
  if ('agent_wechat_account' in body || 'agent_wechat_revision' in body) {
    throw new HttpError(409, 'WeChat transport changed; select the recipient again')
  }
  if (config.dryRun) throw new HttpError(409, 'dry_run mode does not send messages')
  if (!switches.sendChannelEnabled) throw new HttpError(409, 'send channel is disabled')
  if (body.source === 'owner_self_chat_ack') {
    const selfAckTarget = String(body.to || '').trim()
    const ownUsername = String(adapter?.selfUsername || '').trim()
    const allowedSelfTarget = selfAckTarget === 'filehelper' || (Boolean(ownUsername) && selfAckTarget === ownUsername)
    if (imageSend || fileSend || stickerSend || !allowedSelfTarget) {
      throw new HttpError(403, 'owner_self_chat_ack is restricted to filehelper or self account')
    }
    const ackText = String(body.text || '').trim()
    if (!ackText) throw new HttpError(400, 'text is required')
    const anchor = String(body.source_trace_id || body.source_message_id || '').trim()
    const idempotencyKey = sendIdempotencyKey({ sourceTraceId: anchor, target: selfAckTarget })
    const intent = await client.sendText({
      threadId: selfAckTarget,
      text: ackText,
      idempotencyKey,
      manual: true,
      requireManualScope: false,
      ownerSelfAck: true,
      ownerSelfUsername: ownUsername,
    })
    const state = await client.waitForSend(intent.id, { timeoutMs: config.sendWaitTimeoutMs })
    const payload = statePayload(state || intent)
    return {
      ok: payload.state === 'accepted',
      to: selfAckTarget,
      target_type: 'direct',
      thread_id: selfAckTarget,
      deduplicated: false,
      ...payload,
      reference_pending: false,
    }
  }
  const manual = body.source == null || body.source === 'human_approved_invite'
  const policy = await client.contactPolicy()
  const hasGroupOverlay = policy.groupPermissions?.some(entry => entry.mode === 'allowlist')
  if (!switches.autoSendReply && !(manual && (policy.direct || policy.group || hasGroupOverlay))) {
    // 定向模式只单独放开手动发送及人工审批；自动路径仍须经过自动回复开关。
    throw new HttpError(409, 'auto send switch is disabled')
  }
  const mediaSend = imageSend || fileSend || stickerSend
  if (mediaSend) requireManualMediaEnvelope(body)
  const image = imageSend ? readImageSendBody(body) : null
  const file = fileSend ? readFileSendBody(body) : null
  if (stickerSend && (!validStickerId(body.sticker_id) || 'image' in body || 'file' in body)) {
    throw new HttpError(400, 'a saved sticker id is required')
  }
  const stickerPackId = stickerSend && body.pack_id != null && String(body.pack_id).trim() !== ''
    ? String(body.pack_id).trim()
    : null
  if (stickerSend && stickerPackId !== null && !validStickerPackId(stickerPackId)) {
    throw new HttpError(400, 'invalid sticker pack id')
  }
  const text = mediaSend ? '' : String(body.text || '')
  if (!mediaSend && !text.trim()) throw new HttpError(400, 'text is required')
  if (text.length > MAX_TEXT_LENGTH) throw new HttpError(413, `text exceeds ${MAX_TEXT_LENGTH} characters`)

  const targetType = String(body.target_type || body.targetType || '').toLowerCase()
  const kind = ['room', 'group'].includes(targetType)
    ? 'group'
    : ['contact', 'direct', 'private'].includes(targetType)
      ? 'direct'
      : ''
  if ('exact_target' in body && typeof body.exact_target !== 'boolean') {
    throw new HttpError(400, 'exact_target must be boolean')
  }
  const exactOnly = body.exact_target === true
  const target = exactOnly ? body.to : (body.to || body.room_id || body.roomId || body.contact_id || body.weixin || '')
  // 控制台选中后只能提交一个无空白的会话标识和类型，禁止再解释输入框中的名称。
  if (exactOnly && (typeof target !== 'string' || !/^[^\s\p{Cc}]+$/u.test(target) ||
    !kind || isChatroomId(target) !== (kind === 'group'))) {
    throw new HttpError(400, 'exact target requires a matching conversation id and target_type')
  }
  const lookup = permissionLookup(policy, manual)
  const resolved = policy.group || (policy.direct && kind === 'direct')
    ? resolveAllowedTarget(lookup.allowedRecipients, target, kind, { exactOnly })
    : await resolveTarget(directory, target, kind, { exactOnly, ...lookup })
  // 延迟与恢复回执不能借用手动、看板或已单独授权的旧托管群发送路径。
  const legacyManagedGroupReply = body.source === 'managed_group_domain' && body.message_type !== 'game_board' &&
    Boolean(body.source_message_id || body.native_reply_source)
  const incomingReply = !manual && (Boolean(body.native_reply_source) || legacyManagedGroupReply ||
    ['delayed_input_batch_reply', 'recovered_agent_run_reply'].includes(body.source))
  if (!permitsRecipientSend(policy, resolved.threadId, manual, { incomingReply, legacyManagedGroupReply })) {
    throw new HttpError(403, 'recipient is outside the outbound allowlist')
  }
  const scoped = hasManualRecipientScope(policy, resolved.threadId)
  if (stickerSend && !scoped) throw new HttpError(403, 'recipient is outside the outbound allowlist')
  if (!switches.autoSendReply && !(manual && scoped)) {
    throw new HttpError(409, 'auto send switch is disabled')
  }

  const anchor = String(body.source_trace_id || body.sourceTraceId || body.trace_id || body.source_message_id || '').trim()
  // 媒体重试只认同一会话和同一份内容，不能与文字任务共用回执。
  let sourceTraceId = anchor
  if (image) sourceTraceId = `image:${anchor}:${image.sha256}`
  if (file) sourceTraceId = `file:${anchor}:${file.sha256}`
  if (stickerSend) sourceTraceId = `sticker:${anchor}:${body.sticker_id}`
  const idempotencyKey = sendIdempotencyKey({
    sourceTraceId, target: resolved.threadId,
  })
  // 只有现有控制面明确知道来源的发送才标识为店主或 Agent，回执须经原生确认。
  const author = manual ? 'owner' : ['delayed_input_batch_reply', 'recovered_agent_run_reply', 'managed_group_domain']
    .includes(body.source) ? 'agent' : null

  if (!mediaSend && anchor) {
    // 上游按幂等键保存发送意图；重试时直接复用已接受的结果。
    try {
      const existing = await client.getSendByKey(idempotencyKey)
      if (existing && String(existing.state || '') === 'accepted') {
        if (author) recordConversationSend(config.deliveryLedgerPath, { client, threadId: resolved.threadId,
          state: existing, author, logger })
        return {
          ok: true,
          deduplicated: true,
          to: target,
          target_type: resolved.kind,
          thread_id: resolved.threadId,
          ...statePayload(existing),
          reference_pending: false,
        }
      }
    } catch (error) {
      if (Number(error?.status) !== 404) throw error
    }
  }

  if (manual && groupPermissionMode(policy, resolved.threadId) === 'allowlist') {
    const room = await directory.findExactGroup(resolved.threadId).catch(() => {
      throw new HttpError(502, '暂时无法核对当前微信群目录，请稍后重试。')
    })
    if (!room) throw new HttpError(409, '当前目录中找不到这个微信群，请重新选择。')
  }
  // 名单解析、群目录核对和回执查询期间开关可能已调整，提交新的外发前再核对。
  const checkSwitches = () => {
    if (!switches.sendChannelEnabled) throw new HttpError(409, 'send channel is disabled')
    if (!switches.autoSendReply && !(manual && scoped)) throw new HttpError(409, 'auto send switch is disabled')
    return !switches.autoSendReply
  }
  const requireManualScope = checkSwitches()
  const isPrivateAutoReply = !mediaSend && !manual && incomingReply && resolved.kind === 'direct'
    && !isChatroomId(resolved.threadId) && ['delayed_input_batch_reply', 'recovered_agent_run_reply'].includes(body.source)
  let quote = null
  if (body.quote != null) {
    if (manual && !mediaSend) {
      const rawQuote = body.quote
      const messageId = typeof rawQuote?.message_id === 'string' ? rawQuote.message_id.trim() : ''
      const serverId = typeof rawQuote?.server_id === 'string' ? rawQuote.server_id.trim() : ''
      if (!messageId || messageId.length > 512 || !/^[1-9][0-9]*$/.test(serverId)) {
        throw new HttpError(400, 'invalid quote reference')
      }
      if (typeof client.getMessage === 'function') {
        let targetMsg
        try {
          targetMsg = await client.getMessage(messageId, { signal: AbortSignal.timeout(3000) })
        } catch {
          throw new HttpError(404, 'quoted message was not found')
        }
        if (!targetMsg || targetMsg.threadId !== resolved.threadId || targetMsg.recall ||
            (client.accountId && targetMsg.accountId && targetMsg.accountId !== client.accountId) ||
            String(targetMsg.serverId || '') !== serverId) {
          throw new HttpError(409, 'quoted message does not match target conversation')
        }
      }
      quote = { messageId, serverId }
    } else if (isPrivateAutoReply) {
      // 私聊自动回复的引用经白名单校验；目标不存在或已撤回时优雅降级为不引用普通发送。
      quote = await resolveAutoReplyQuote({
        client,
        rawQuote: body.quote,
        threadId: resolved.threadId,
        accountId: client.accountId,
        logger,
      })
    } else {
      throw new HttpError(400, 'quote is only supported for manual or private auto-reply text sends')
    }
  }
  const bubbles = isPrivateAutoReply ? resolvePrivateReplyBubbles(text, body.reply_bubbles) : [text]
  const firstText = bubbles[0] || text
  let intent
  try {
    const mediaOptions = { threadId: resolved.threadId, idempotencyKey, timeoutMs: config.sendWaitTimeoutMs, checkSwitches }
    if (stickerSend) {
      intent = await sendSavedSticker(client, { ...mediaOptions, stickerId: body.sticker_id, packId: stickerPackId })
    } else if (image) {
      intent = await client.sendImage({ ...mediaOptions, ...image })
    } else if (file) {
      intent = await client.sendFile({ ...mediaOptions, ...file })
    } else {
      intent = await client.sendText({
        threadId: resolved.threadId, text: firstText, idempotencyKey, manual, requireManualScope,
        ...(quote ? { quote } : {}),
        ...(incomingReply ? { incomingReply, legacyManagedGroupReply } : {}),
        ...(!manual && body.native_reply_source ? { replySource: body.native_reply_source } : {}),
      })
    }
  } catch (error) {
    if (error?.code === 'owner_already_replied') {
      // 抑制结果是正常终态，调用方不用重试，也不能把它记为已投递。
      return { ok: true, suppressed: true, reason: 'owner_already_replied' }
    }
    if (error?.code === 'outbound_recipient_denied') throw new HttpError(403, error.message)
    if (error?.code === 'auto_send_required') throw new HttpError(409, error.message)
    if (stickerSend && error instanceof UpstreamError) {
      throw new HttpError([400, 403, 404, 409].includes(error.status) ? error.status : 502, '微信通道暂时无法发送所选收藏表情。')
    }
    if (image && error instanceof UpstreamError && error.status === 404) {
      throw new HttpError(501, '当前 AgentWeChat 不支持手动发送图片。', { code: 'wechat_image_send_unsupported' })
    }
    if (image && error instanceof UpstreamError) throw new HttpError(502, '微信通道暂时无法处理这张图片。')
    if (file && error instanceof UpstreamError && error.status === 404) {
      throw new HttpError(501, '当前 AgentWeChat 不支持手动发送文件。', { code: 'wechat_file_send_unsupported' })
    }
    if (file && error instanceof UpstreamError) throw new HttpError(502, '微信通道暂时无法处理这个文件。')
    throw error
  }
  if (!mediaSend && !intent?.id) throw new HttpError(502, 'upstream returned no send id', { send: intent })
  const state = mediaSend ? intent : await client.waitForSend(intent.id, { timeoutMs: config.sendWaitTimeoutMs })
  const payload = statePayload(state || intent)
  logger.info?.(
    `manual send target=${resolved.threadId} kind=${resolved.kind} state=${payload.state || '-'} send=${payload.send_id || '-'}`,
  )
  if (payload.state === 'accepted') {
    if (author) recordConversationSend(config.deliveryLedgerPath, { client, threadId: resolved.threadId,
      state: state || intent, author, logger })
    if (isPrivateAutoReply && bubbles.length >= 2 && switches.sendChannelEnabled && switches.autoSendReply) {
      await sendRemainingPrivateBubbles({
        client,
        bubbles,
        baseRequest: {
          threadId: resolved.threadId,
          manual: false,
          requireManualScope,
          incomingReply: true,
          legacyManagedGroupReply: false,
        },
        idempotencyKey,
        delayMs: config.privateBubbleDelayMs,
        waitTimeoutMs: config.sendWaitTimeoutMs,
        canContinue: () => Boolean(switches.sendChannelEnabled && switches.autoSendReply),
        onAccepted: ({ state: partState, intent: partIntent }) => {
          if (author) recordConversationSend(config.deliveryLedgerPath, {
            client, threadId: resolved.threadId, state: partState || partIntent, author, logger,
          })
        },
        logger,
        logContext: `target=${resolved.threadId} source=${body.source}`,
      })
    }
    return {
      ok: true,
      to: target,
      target_type: resolved.kind,
      thread_id: resolved.threadId,
      deduplicated: mediaSend ? intent.deduplicated : false,
      ...payload,
      reference_pending: false,
    }
  }
  if (payload.state === 'needs_review') {
    return {
      ok: false,
      error: 'send outcome is unknown; check the chat manually and do NOT retry automatically',
      to: target,
      target_type: resolved.kind,
      thread_id: resolved.threadId,
      ...payload,
    }
  }
  return {
    ok: false,
    error: `send did not reach accepted state: ${payload.state || 'unknown'}`,
    to: target,
    target_type: resolved.kind,
    thread_id: resolved.threadId,
    ...payload,
  }
}
