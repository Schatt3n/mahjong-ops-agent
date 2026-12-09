/** 在本地控制面翻译好友合同。账号、Hub、申请版本与幂等键均由适配器绑定。 */
import { createCipheriv, createDecipheriv, createHash, createHmac, randomBytes } from 'node:crypto'
import { UpstreamError } from './client.mjs'
import { isGroupPermissionId } from './contact-policy.mjs'
import { consoleConversationScope, exactContact, friendGroupMember, friendGroupSender,
  isFriendGroupIdentity } from './conversation-console.mjs'
import { displayNameOf, isPersonalContact } from './normalize.mjs'

const ACTIONS = ['capabilities', 'search', 'resolve_group_message', 'list_group_members',
  'resolve_group_member', 'list', 'get', 'send', 'accept', 'status']
const MAX_REFERENCE_BYTES = 8192
const OPERATION_ACTIONS = { send: 'send_request', accept: 'accept_request' }
const ERROR_MESSAGE = {
  friend_unauthorized: '好友操作需要工作台授权。',
  invalid_friend_request: '好友操作参数无效。',
  friend_scope_mismatch: '微信账号或连接已变化，请重新选择。',
  friend_unsupported: '当前微信连接不支持这项好友操作。',
  friend_admin_required: '当前微信连接缺少好友操作权限。',
  friend_recipient_expired: '联系人搜索结果已失效，请重新搜索。',
  friend_request_changed: '好友申请已变化，请重新查看后确认。',
  friend_send_disabled: '微信发送总闸已关闭。',
  friend_idempotency_conflict: '此操作编号已用于另一项好友操作。',
  friend_dry_run: '只读演练期间无法提交好友操作。',
  friend_confirmation_required: '提交前请核对并确认好友操作。',
  friend_not_found: '未找到该好友申请。',
  friend_already_contact: '这位群成员已经是微信好友。',
  friend_group_source_unavailable: '当前无法核实好友申请的群来源。',
  friend_adapter_unavailable: '暂时无法读取微信好友操作结果。',
}
const UPSTREAM_REJECTIONS = new Map([
  ['stale_recipient_reference', [409, 'friend_recipient_expired']],
  ['invalid_recipient_reference', [409, 'friend_recipient_expired']],
  ['stale_contact_request', [409, 'friend_request_changed']],
  ['contact_request_not_actionable', [409, 'friend_request_changed']],
  ['idempotency_conflict', [409, 'friend_idempotency_conflict']],
  ['invalid_contact_input', [400, 'invalid_friend_request']],
  ['invalid_contact_request_id', [400, 'invalid_friend_request']],
  ['not_found', [404, 'friend_not_found']],
])

/** 返回固定提示并封住上游路径、凭据、账号和原始响应体。 */
export class FriendRequestError extends Error {
  constructor(status, code) {
    super(ERROR_MESSAGE[code])
    this.status = status
    this.code = code
  }

  /** 来自该控制路由的唯一对外错误格式。 */
  payload() {
    return { ok: false, error: this.code, code: this.code, message: this.message }
  }
}

/** 做出确定性输入限制，避免把浏览器给的值当成上游路径或操作标识。 */
function opaque(value) {
  return typeof value === 'string' && !!value && Buffer.byteLength(value) <= MAX_REFERENCE_BYTES &&
    !/[\s\p{Cc}]/u.test(value)
}

/** 固定 JSON 序列的散列用于持久化绑定，输出不携带上游账号或目录信息。 */
function digest(values) {
  return createHash('sha256').update(JSON.stringify(values)).digest('base64url')
}

/** Hub stable serverId 标识数据目录。账号资料复读避免读到已切换的个人微信。 */
async function loadScope(client) {
  const accountId = client.accountId
  if (!accountId) throw new FriendRequestError(503, 'friend_adapter_unavailable')
  const [status, account] = await Promise.all([client.friendBackendStatus(), client.friendAccountRequest()])
  if (status?.state !== 'ready' || !opaque(status.serverId) || account?.id !== accountId || client.accountId !== accountId) {
    throw new FriendRequestError(503, 'friend_adapter_unavailable')
  }
  const identity = status.version
  const ownUsername = typeof account.ownUsername === 'string' ? account.ownUsername : ''
  // Hub 能力列表没有好友标志，先核对最早已验证的 v2.8.0，再用只读路由探测 admin 权限。
  const version = /^(\d+)\.(\d+)\.\d+$/.exec(identity?.version || '')
  const supported = !!ownUsername && identity?.product === 'agent-wechat' && identity.backend === 'native' &&
    identity.apiVersion === 1 && !!version && (Number(version[1]) > 2 || Number(version[1]) === 2 && Number(version[2]) >= 8)
  const scope = digest(['agent-wechat', identity?.backend, status.serverId, accountId, ownUsername])
  return { scope, supported, accountId, ownUsername }
}

/** 加密上游引用并认证类型及作用域，防止篡改、跨账号重放和暴露原生工单标识。 */
function referenceCodec(token, scope) {
  const key = createHmac('sha256', token).update('mahjong agent-wechat friend-requests v1').digest()
  const associatedData = Buffer.from(scope)
  return {
    /** 生成同账号内的显示编号，方便区分重名申请，编号不用于提交。 */
    displayId(requestId) {
      const tag = createHmac('sha256', key).update(JSON.stringify([scope, 'display-id', requestId])).digest('hex')
      return `申请编号 ${tag.slice(0, 10).toUpperCase()}`
    },
    /** 在同群内区分同名成员，编号在其他群或账号中不可关联。 */
    memberDisplayId(roomId, memberId) {
      const tag = createHmac('sha256', key).update(JSON.stringify([scope, 'member-display-id', roomId, memberId])).digest('hex')
      return `群成员编号 ${tag.slice(0, 10).toUpperCase()}`
    },
    seal(kind, value, details = {}) {
      if (!opaque(value)) throw new FriendRequestError(503, 'friend_adapter_unavailable')
      const iv = randomBytes(12)
      const cipher = createCipheriv('aes-256-gcm', key, iv)
      cipher.setAAD(associatedData)
      const data = Buffer.concat([cipher.update(JSON.stringify({ kind, value, ...details }), 'utf8'), cipher.final()])
      const encoded = Buffer.concat([iv, cipher.getAuthTag(), data]).toString('base64url')
      if (!opaque(encoded)) throw new FriendRequestError(503, 'friend_adapter_unavailable')
      return encoded
    },
    open(kind, ref) {
      try {
        if (!opaque(ref) || !/^[A-Za-z0-9_-]+$/.test(ref)) throw new Error('invalid reference')
        const encoded = Buffer.from(ref, 'base64url')
        if (encoded.length <= 28 || encoded.toString('base64url') !== ref) throw new Error('invalid reference')
        const decipher = createDecipheriv('aes-256-gcm', key, encoded.subarray(0, 12))
        decipher.setAAD(associatedData)
        decipher.setAuthTag(encoded.subarray(12, 28))
        const data = Buffer.concat([decipher.update(encoded.subarray(28)), decipher.final()])
        const decoded = JSON.parse(data.toString('utf8'))
        if (decoded?.kind !== kind || !opaque(decoded.value)) throw new Error('invalid reference')
        return decoded
      } catch {
        throw new FriendRequestError(409, 'friend_scope_mismatch')
      }
    },
  }
}

/** 上游历史含原始账号与历史票据，只把确认所需的当前申请摘要交给工作台。 */
function projectRequest(row, refs, requestRef = null) {
  if (row?.direction !== 'incoming' || typeof row.actionable !== 'boolean' || !opaque(row.id)) return null
  const displayName = row.displayName === row.peerId ? '' : row.displayName
  const updatedAt = unixDate(row.updatedAt)
  return {
    request_ref: requestRef || refs.seal('request', row.id),
    display_name: ownerText(displayName),
    display_id: refs.displayId(row.id),
    ...(typeof row.message === 'string' && row.message ? { message: ownerText(row.message) } : {}),
    actionable: row.actionable,
    ...(updatedAt ? { updated_at: updatedAt } : {}),
    ...(requestRef ? { version: refs.seal('version', row.version, { requestId: row.id }) } : {}),
  }
}

/** 控制台只展示有界的纯文本，过滤控制字符并避免在截断处拆分 Unicode 码点。 */
function ownerText(value) {
  if (typeof value !== 'string') return ''
  return Array.from(value.replace(/\p{Cc}/gu, ' ')).slice(0, 256).join('')
}

/** 保存的时间使用 Unix 秒，统一返回可直接显示的 UTC 时间。 */
function unixDate(seconds) {
  if (!Number.isSafeInteger(seconds) || seconds <= 0) return null
  const time = new Date(seconds * 1000)
  return Number.isNaN(time.valueOf()) ? null : time.toISOString()
}

/** 只在已有工作台浏览授权内解析群发件人，禁止用内部群标识扩大可见范围。 */
async function requireFriendGroup(client, accountId, roomId) {
  if (!isGroupPermissionId(roomId)) throw new FriendRequestError(400, 'invalid_friend_request')
  const current = await consoleConversationScope(client, accountId)
  if (current.get(roomId)?.kind !== 'group') throw new FriendRequestError(404, 'friend_group_source_unavailable')
}

/** 查找好友申请需要上游签发有效期内的引用，匹配到的已知好友不提供发送引用。 */
async function searchRecipient(client, refs, query, groupSource = null, displayName = null) {
  let found
  try {
    found = await client.searchFriendRecipient(query)
  } catch (error) {
    if (error instanceof UpstreamError && error.code === 'contact_discovery_rejected') return null
    throw error
  }
  const expiry = unixDate(found?.expiresAt)
  if (found?.source !== 'wechat' || !expiry || (groupSource && found.displayName !== query)) {
    throw new FriendRequestError(503, 'friend_adapter_unavailable')
  }
  const sendable = found.recipientRef && !found.contactId
  if (groupSource && (!sendable || found.expiresAt <= Math.floor(Date.now() / 1000))) return null
  return { display_name: ownerText(groupSource ? displayName : found.displayName),
    recipient_ref: sendable ? refs.seal('recipient', found.recipientRef, {
      expires: found.expiresAt,
      ...(groupSource ? { groupSource } : {}),
    }) : null,
    expires_at: expiry }
}

/** 名单显示只使用成员可读资料；资料回退到微信标识时以群内显示编号区分成员。 */
function rosterDisplayName(member) {
  const identity = new Set([member.id, member.alias].filter(value => typeof value === 'string')
    .map(value => value.toLowerCase()))
  return [member.roomDisplayName, member.nickname, member.displayName].map(name => ownerText(name).trim())
    .find(name => name && !identity.has(name.toLowerCase())) || '群成员'
}

/** 列表仅分页读取已授权的原群，并把精确成员和原生续页游标分别加密绑定到该群；传入通讯录时同步标注已有好友状态。 */
async function listGroupMembers({ body, client, refs, accountId, ownUsername, directory = null }) {
  const roomId = body.room_id
  await requireFriendGroup(client, accountId, roomId)
  const cursor = body.cursor == null ? null : refs.open('group-members-cursor', body.cursor)
  if (cursor && cursor.roomId !== roomId) throw new FriendRequestError(409, 'friend_scope_mismatch')
  const page = await client.listGroupMembers(roomId, cursor?.value ?? null)
  if (!Array.isArray(page?.items) || (page.accountId !== undefined && page.accountId !== accountId) ||
      (page.groupId !== undefined && page.groupId !== roomId) ||
      (page.nextCursor !== null && (!opaque(page.nextCursor) || page.nextCursor === cursor?.value))) {
    throw new FriendRequestError(503, 'friend_adapter_unavailable')
  }
  await requireFriendGroup(client, accountId, roomId)
  const knownContacts = new Map()
  let directScope = new Map()
  if (directory) {
    if (typeof directory.refreshSavedContacts === 'function') {
      await directory.refreshSavedContacts().catch(() => {})
    }
    for (const contact of Array.isArray(directory.contacts) ? directory.contacts : []) {
      const cid = String(contact?.username || contact?.id || '')
      if (cid && isPersonalContact(contact)) knownContacts.set(cid, contact)
    }
    directScope = await consoleConversationScope(client).catch(() => new Map())
  }
  const seen = new Set()
  const items = []
  for (const member of page.items) {
    const id = member?.id
    if (!isFriendGroupIdentity(id, ownUsername) || member.username !== id || seen.has(id) ||
        (member.accountId !== undefined && member.accountId !== accountId) || !isPersonalContact(member)) continue
    seen.add(id)
    const friend = knownContacts.get(id) || null
    const allowlisted = Boolean(friend && directScope.get(id)?.kind === 'direct')
    items.push({
      member_ref: refs.seal('group-member', id, { roomId }),
      display_name: friend ? displayNameOf(friend, id) : rosterDisplayName(member),
      display_id: refs.memberDisplayId(roomId, id),
      ...(friend ? {
        is_friend: true,
        direct_allowlisted: allowlisted,
        direct_recipient: { id, kind: 'direct', displayName: displayNameOf(friend, id) },
      } : {}),
    })
  }
  return { items, next_cursor: page.nextCursor === null ? null : refs.seal('group-members-cursor', page.nextCursor, { roomId }) }
}

/** 复读当前群内的精确成员；只有原生目录仍能证明成员身份时才允许后续查找或发送。 */
async function requireRosterMember(client, accountId, ownUsername, roomId, memberId) {
  if (!isFriendGroupIdentity(memberId, ownUsername)) throw new FriendRequestError(404, 'friend_group_source_unavailable')
  let lookup
  try {
    lookup = await client.getGroupMember(roomId, memberId, { redirect: 'error' })
  } catch (error) {
    if (!(error instanceof UpstreamError && error.status === 404)) throw error
  }
  const member = friendGroupMember(lookup, accountId, roomId, memberId)
  if (!member) throw new FriendRequestError(404, 'friend_group_source_unavailable')
  return member
}

/** 现有好友无需申请；详情缺失时继续由微信确认，其他读取异常按原失败返回。 */
async function mayRequestRosterMember(client, accountId, memberId) {
  let contact
  try {
    contact = await client.getContact(memberId, { redirect: 'error' })
  } catch (error) {
    if (error instanceof UpstreamError && error.status === 404 && ['not_found', 'contact_not_found'].includes(error.code)) {
      return true
    }
    throw error
  }
  if (!exactContact(contact, memberId, accountId) || !['friend', 'non_contact', 'unknown'].includes(contact.relation)) {
    throw new FriendRequestError(503, 'friend_adapter_unavailable')
  }
  return contact.relation !== 'friend'
}

/** 从群名单直接选择，按精确微信标识查找；上游不返回陌生人的匹配 ID，不能用可变别名代替。 */
async function resolveGroupMember({ body, client, refs, accountId, ownUsername }) {
  const roomId = body.room_id
  await requireFriendGroup(client, accountId, roomId)
  const selected = refs.open('group-member', body.member_ref)
  if (selected.roomId !== roomId) throw new FriendRequestError(409, 'friend_scope_mismatch')
  const memberId = selected.value
  const member = await requireRosterMember(client, accountId, ownUsername, roomId, memberId)
  const eligible = await mayRequestRosterMember(client, accountId, memberId)
  await requireFriendGroup(client, accountId, roomId)
  if (!eligible) throw new FriendRequestError(409, 'friend_already_contact')
  const item = await searchRecipient(client, refs, memberId, { roomId, memberId }, rosterDisplayName(member))
  await requireFriendGroup(client, accountId, roomId)
  return item
}

/** 只按经过复核的本群发件人精确标识向上游查询，群昵称及附带的名片不参与寻址。 */
async function resolveGroupMessage({ body, client, refs, accountId, ownUsername }) {
  const { room_id: roomId, message_id: messageId } = body
  if (!isGroupPermissionId(roomId) || !opaque(messageId) || Buffer.byteLength(messageId) > 512 ||
      /[/\\]/u.test(messageId) || messageId === '.' || messageId === '..') {
    throw new FriendRequestError(400, 'invalid_friend_request')
  }
  const unavailable = () => new FriendRequestError(404, 'friend_group_source_unavailable')
  await requireFriendGroup(client, accountId, roomId)
  let sender, lookup
  try {
    const message = await client.getMessage(messageId, { redirect: 'error' })
    sender = friendGroupSender(message, ownUsername)
    if (!sender || message.id !== messageId || message.accountId !== accountId || message.threadId !== roomId) {
      throw unavailable()
    }
    lookup = await client.getGroupMember(roomId, sender, { redirect: 'error' })
  } catch (error) {
    if (error instanceof UpstreamError && error.status === 404) throw unavailable()
    throw error
  }
  const member = friendGroupMember(lookup, accountId, roomId, sender)
  if (!member) throw unavailable()
  const displayName = [member.roomDisplayName, member.nickname, member.displayName]
    .find(name => typeof name === 'string' && name.trim() && name !== sender) || '群成员'
  await requireFriendGroup(client, accountId, roomId)
  const item = await searchRecipient(client, refs, sender, { roomId, messageId, senderId: sender }, displayName)
  await requireFriendGroup(client, accountId, roomId)
  return item
}

/** 只有当前账号的好友写操作才可以显示结果或交给 Hub 的幂等校验读取。 */
function validOperation(operation, accountId) {
  return operation?.accountId === accountId && operation?.kind === 'contact_mutation' &&
    Object.values(OPERATION_ACTIONS).includes(operation?.result?.action)
}

/** 对照原生操作身份、远端回执和联系人同步；HTTP 202 仅表示进入处理流程。 */
function projectOperation(operation, accountId, action, requestId) {
  if (!validOperation(operation, accountId)) return { state: 'unknown' }
  if (action && (operation.result.action !== OPERATION_ACTIONS[action] ||
      requestId && operation.result.requestId && operation.result.requestId !== requestId)) {
    throw new FriendRequestError(409, 'friend_idempotency_conflict')
  }
  if (operation.state === 'succeeded' && operation.result.remoteOutcome === 'accepted') {
    const result = { state: 'succeeded' }
    if (operation.result.action === OPERATION_ACTIONS.accept && operation.result.relationship === 'contact' &&
        operation.result.profileProjection === 'complete') result.friend_confirmed = true
    return result
  }
  if (['queued', 'running', 'submitting', 'received', 'projecting'].includes(operation.state)) return { state: 'pending' }
  if (['failed', 'cancelled'].includes(operation.state) &&
      ['rejected', 'not_attempted'].includes(operation.result.remoteOutcome)) return { state: 'failed' }
  return { state: 'unknown' }
}

/** read/probe 的 404 只有附带 Hub 约定错误码时才表示该键尚无操作。 */
async function findOperation(client, key) {
  try {
    const operation = await client.getFriendOperationByKey(key)
    if (!operation || typeof operation !== 'object' || Array.isArray(operation)) {
      throw new FriendRequestError(503, 'friend_adapter_unavailable')
    }
    return operation
  } catch (error) {
    if (error instanceof UpstreamError && error.status === 404 && error.code === 'not_found') return null
    throw error
  }
}

/** 归一到受控错误。对写操作的非明确拒绝按不确定状态保留，不再提交。 */
function translateError(error) {
  if (error instanceof FriendRequestError) return error
  if (error instanceof UpstreamError && error.status >= 400 && error.status < 500) {
    if (error.status === 401 || error.status === 403) return new FriendRequestError(403, 'friend_admin_required')
    const mapped = UPSTREAM_REJECTIONS.get(error.code)
    if (mapped) return new FriendRequestError(...mapped)
  }
  return null
}

/** 使用 Hub 幂等回执去重，保留未知写结果供按键读取。 */
async function mutate({ body, client, switches, config, refs, accountId, ownUsername, operationKey }) {
  if (body.confirmed !== true) throw new FriendRequestError(409, 'friend_confirmation_required')
  if (config.dryRun) throw new FriendRequestError(409, 'friend_dry_run')
  const sending = body.action === 'send'
  const recipient = sending ? refs.open('recipient', body.recipient_ref) : null
  const request = sending ? null : refs.open('request', body.request_ref)
  const version = sending ? null : refs.open('version', body.version)
  if (request && version.requestId !== request.value) throw new FriendRequestError(409, 'friend_request_changed')
  const message = body.message === undefined ? '' : body.message
  if (sending && (typeof message !== 'string' || Array.from(message).length > 256 || /\p{Cc}/u.test(message))) {
    throw new FriendRequestError(400, 'invalid_friend_request')
  }
  const existing = await findOperation(client, operationKey)
  if (existing !== null) {
    if (!validOperation(existing, accountId)) return { state: 'unknown' }
    projectOperation(existing, accountId, body.action, request?.value)
  }
  if (sending && existing === null && recipient.expires <= Math.floor(Date.now() / 1000)) {
    throw new FriendRequestError(409, 'friend_recipient_expired')
  }
  // 群权限及名单成员资格可能在草稿确认前撤销；保留微信发出的原精确引用。
  const group = recipient?.groupSource
  if (group) {
    await requireFriendGroup(client, accountId, group.roomId)
    if (group.memberId) {
      await requireRosterMember(client, accountId, ownUsername, group.roomId, group.memberId)
      await requireFriendGroup(client, accountId, group.roomId)
    }
  }
  // 预查回执期间总闸可能改变，发送前最后一刻读取它。
  if (sending && !switches.sendChannelEnabled) throw new FriendRequestError(409, 'friend_send_disabled')
  try {
    // 已知回执的人工重复提交也使用同一个键，Hub 先检验原始参数再返回回执，无需再执行微信动作。
    // 结果恢复只走 status 的读取路径。
    const operation = sending
      ? await client.sendFriendRequest(recipient.value, message, operationKey)
      : await client.acceptFriendRequest(request.value, version.value, operationKey)
    return projectOperation(operation, accountId, body.action, request?.value)
  } catch (error) {
    const rejection = translateError(error)
    if (rejection) throw rejection
    return { state: 'unknown' }
  }
}

/** 执行统一好友接口。读与写都固定当前 Hub、账号和后端，写另外要求可信人工确认。 */
export async function handleFriendRequests({ body, client, config, switches, token, directory = null }) {
  if (!ACTIONS.includes(body.action)) throw new FriendRequestError(400, 'invalid_friend_request')
  try {
    const { scope, supported, accountId, ownUsername } = await loadScope(client)
    const reply = { ok: true, scope }
    if (body.action === 'capabilities') {
      let allowed = false
      if (supported) {
        try {
          await findOperation(client, 'mahjong-friend-capability-probe')
          allowed = true
        } catch (error) {
          if (!(error instanceof UpstreamError && [401, 403].includes(error.status))) throw error
        }
      }
      return { ...reply, capabilities: { send: allowed, accept: allowed, ...(allowed ? { group_members: true } : {}) },
        send_enabled: !config.dryRun && switches.sendChannelEnabled }
    }
    if (body.scope !== scope) throw new FriendRequestError(409, 'friend_scope_mismatch')
    if (!supported) throw new FriendRequestError(409, 'friend_unsupported')
    const refs = referenceCodec(token, scope)
    if (body.action === 'search') {
      if (!opaque(body.query) || Array.from(body.query).length > 128) throw new FriendRequestError(400, 'invalid_friend_request')
      return { ...reply, item: await searchRecipient(client, refs, body.query) }
    }
    if (body.action === 'resolve_group_message') {
      return { ...reply, item: await resolveGroupMessage({ body, client, refs, accountId, ownUsername }) }
    }
    if (body.action === 'list_group_members') {
      return { ...reply, ...(await listGroupMembers({ body, client, refs, accountId, ownUsername, directory })) }
    }
    if (body.action === 'resolve_group_member') {
      return { ...reply, item: await resolveGroupMember({ body, client, refs, accountId, ownUsername }) }
    }
    if (body.action === 'list') {
      const cursor = body.cursor == null ? null : refs.open('cursor', body.cursor).value
      const page = await client.listIncomingFriendRequests(cursor)
      if (!Array.isArray(page?.items)) throw new FriendRequestError(503, 'friend_adapter_unavailable')
      return { ...reply, items: page.items.map(row => projectRequest(row, refs)).filter(Boolean),
        next_cursor: page.nextCursor ? refs.seal('cursor', page.nextCursor) : null }
    }
    if (body.action === 'get') {
      const { value } = refs.open('request', body.request_ref)
      const row = await client.getFriendRequest(value)
      const item = row?.id === value ? projectRequest(row, refs, body.request_ref) : null
      if (!item) throw new FriendRequestError(404, 'friend_not_found')
      return { ...reply, item }
    }
    if (typeof body.request_id !== 'string' || !/^[A-Za-z0-9_-]{8,128}$/.test(body.request_id)) {
      throw new FriendRequestError(400, 'invalid_friend_request')
    }
    const operationKey = `mahjong-friend-${digest([scope, body.request_id])}`
    if (body.action === 'status') {
      const operation = await findOperation(client, operationKey)
      return { ...reply, operation: projectOperation(operation, accountId) }
    }
    return { ...reply, operation: await mutate({ body, client, switches, config, refs, accountId, ownUsername, operationKey }) }
  } catch (error) {
    throw translateError(error) || new FriendRequestError(503, 'friend_adapter_unavailable')
  }
}
