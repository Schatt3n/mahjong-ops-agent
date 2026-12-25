/** 店主会话读面只投影本机精确白名单里的真实微信记录，不改变账号读状态。 */
import { isDirectContactId, isGroupPermissionId, permitsRecipientSend } from './contact-policy.mjs'
import { deriveConversationAuthors } from './conversation-sends.mjs'
import { mediaKindOf } from './media.mjs'
import { displayNameOf, isPersonalContact, SYSTEM_MESSAGE_TYPE } from './normalize.mjs'

const DIRECTORY_BUDGET_MS = 4000
const HISTORY_BUDGET_MS = 5000
const MEMBER_BUDGET_MS = 2400
const MAX_TRACKED_REMARK_REFRESH_KEYS = 5000
const _attemptedRemarkRefreshKeys = new Set()

/**
 * 后台低频补刷缺失微信备注的好友资料，解决新设备或重建 profile 后本地 contact.db 仅存基础摘要的问题。
 * 同一进程内每个 accountId:contactId 最多触发一次，异步串行执行且绝不阻塞当前接口返回。
 */
export function scheduleMissingFriendRemarkRefresh({ client, accountId, contactIds, maxPerBatch = 12 }) {
  if (!client || typeof client.startContactRefresh !== 'function' || !accountId) return 0
  const pending = []
  for (const rawId of contactIds || []) {
    const id = String(rawId || '').trim()
    if (!id || !isDirectContactId(id)) continue
    const key = `${accountId}:${id}`
    if (_attemptedRemarkRefreshKeys.has(key)) continue
    if (_attemptedRemarkRefreshKeys.size >= MAX_TRACKED_REMARK_REFRESH_KEYS) {
      const oldest = _attemptedRemarkRefreshKeys.values().next().value
      if (oldest !== undefined) _attemptedRemarkRefreshKeys.delete(oldest)
    }
    _attemptedRemarkRefreshKeys.add(key)
    pending.push(id)
    if (pending.length >= maxPerBatch) break
  }
  if (!pending.length) return 0
  void (async () => {
    for (const id of pending) {
      try {
        await client.startContactRefresh(id, { signal: AbortSignal.timeout(MEMBER_BUDGET_MS) })
      } catch {
        // 补刷仅作尽力而为，失败或超时静默忽略，不影响主链路。
      }
    }
  })()
  return pending.length
}
const ACTIVE_WINDOW_MS = 2 * 60 * 60_000
const HISTORY_MEDIA_LABELS = new Map([[3, '图片'], [34, '语音'], [43, '视频'], [47, '表情'], [48, '位置'], [49, '分享消息']])
const FORWARDED_KIND_LABELS = new Map([
  ['text', '文本'], ['image', '图片'], ['voice', '语音'], ['video', '视频'], ['sticker', '表情'],
  ['link', '链接'], ['location', '位置'], ['music', '音乐'], ['file', '文件'], ['contact_card', '名片'],
  ['chat_history', '聊天记录'], ['mini_program', '小程序'], ['note', '笔记'],
  ['channels', '视频号'], ['channels_live', '视频号直播'],
])

/** 只从显式出站资格派生可浏览范围；未限定的旧手动通道不构成聊天记录授权。 */
function conversationCandidates(policy) {
  const items = new Map()
  if (policy.invalid) return items
  for (const entry of policy.recipients) {
    const id = entry.thread_id
    if (policy.direct && isDirectContactId(id)) items.set(id, { id, kind: 'direct', displayName: entry.label })
    if (policy.group && isGroupPermissionId(id) && permitsRecipientSend(policy, id, true)) {
      items.set(id, { id, kind: 'group', displayName: entry.label })
    }
  }
  for (const entry of policy.groupPermissions) {
    if (entry.mode === 'allowlist' && isGroupPermissionId(entry.thread_id)) {
      const id = entry.thread_id
      items.set(id, { id, kind: 'group', displayName: entry.label })
    }
  }
  return items
}

/** 只在 Hub 仍绑定请求中的账号时返回浏览范围，避免切换账号后沿用原会话权限。 */
export async function consoleConversationScope(client, accountId) {
  const candidates = conversationCandidates(await client.contactPolicy())
  return accountId && client.accountId === accountId ? candidates : new Map()
}

/** 时间必须带时区且属于已经发生的消息，避免缺省时间或未来时间误标会话活动。 */
function savedTime(value, now = Date.now()) {
  if (typeof value !== 'string' || !/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})$/u.test(value)) return null
  const milliseconds = Date.parse(value)
  return Number.isFinite(milliseconds) && milliseconds <= now ? new Date(milliseconds).toISOString() : null
}

/** 方向未知的系统通知不能作为客户活动或店主消息。 */
function savedDirection(row) {
  if (Number(row?.type) === SYSTEM_MESSAGE_TYPE) return null
  return row?.direction === 'incoming' ? 'inbound' : row?.direction === 'outgoing' ? 'outbound' : null
}

/** 原生历史的账号、会话和格式都必须匹配，不能借用其他会话的游标读取内容。 */
function isThreadMessage(row, accountId, threadId) {
  return row?.accountId === accountId && row.threadId === threadId && typeof row.id === 'string' &&
    row.id.length > 0 && row.id.length <= 512 && !/\p{Cc}/u.test(row.id)
}

/** 批量读取只扫当前授权 ID；即使详情暂时不可读，也保留候选供任务归并。 */
export async function consoleConversations(client) {
  const accountId = client.accountId
  const policy = await client.contactPolicy()
  const items = [...conversationCandidates(policy).values()].map(item => ({ ...item, last_at: null }))
  if (!accountId || !items.length) {
    return { ok: true, account_id: accountId, items: [], partial: Boolean(!accountId || policy.invalid) }
  }
  const signal = AbortSignal.timeout(DIRECTORY_BUDGET_MS)
  const now = Date.now()
  const checked = new Set()
  let nextIndex = 0
  await Promise.all(Array.from({ length: Math.min(items.length, 4) }, async () => {
    while (nextIndex < items.length && !signal.aborted) {
      const item = items[nextIndex++]
      try {
        const thread = await client.getThread(item.id, { signal })
        if (thread?.accountId !== accountId || thread.id !== item.id || thread.kind !== item.kind) continue
        if (typeof thread.displayName === 'string' && thread.displayName.trim() && thread.displayName !== item.id) {
          item.displayName = thread.displayName.trim()
        }
        const latest = thread.lastMessage
        const lastAt = savedTime(latest?.createdAt, now)
        if (savedDirection(latest)) {
          item.last_at = lastAt
        } else if (lastAt && Date.parse(lastAt) >= now - ACTIVE_WINDOW_MS) {
          // 最新记录可能是系统通知，只为近期会话补查有限的一页真实消息。
          const page = await client.listThreadMessages(item.id, { limit: 20, signal })
          if (!Array.isArray(page?.items)) continue
          item.last_at = page.items.filter(row => isThreadMessage(row, accountId, item.id) && savedDirection(row))
            .map(row => savedTime(row.createdAt, now)).filter(Boolean).sort().at(-1) || null
          if (!item.last_at && page.nextCursor) continue
        }
        checked.add(item.id)
      } catch (error) {
        // 目录尚无此会话属于可确认的空结果；超时和快照错误保留为部分读取。
        if (error.status === 404) checked.add(item.id)
      }
    }
  }))
  const currentPolicy = await client.contactPolicy()
  const current = conversationCandidates(currentPolicy)
  if (client.accountId !== accountId) return { ok: true, account_id: client.accountId, items: [], partial: true }
  const visible = items.filter(item => current.get(item.id)?.kind === item.kind)
  return { ok: true, account_id: accountId, items: visible,
    partial: Boolean(currentPolicy.invalid || visible.some(item => !checked.has(item.id))) }
}

/** 识别微信原生“拍一拍”应用消息（type=49 且 appMessageType=62 或 summary.kind=pat）。 */
function isPatMessage(row) {
  return Number(row?.type) === 49 && (Number(row?.appMessageType) === 62 || row?.summary?.kind === 'pat')
}

/** 仅输出可展示的正文或附件类型；保留撤回与拍一拍提示，省去媒体和其它原生内部字段。 */
function savedText(row) {
  if (row.recall) return '消息已撤回'
  const type = Number(row.type)
  const quote = type === 49 && Number(row.appMessageType) === 57
  const pat = isPatMessage(row)
  const text = typeof row.body === 'string' ? row.body : ''
  // 引用回复与拍一拍在原生已投影为可读文字时保留；微信消息封装的 XML、媒体与卡片载荷不传给页面。
  const rawEnvelope = /^\s*<(?:\?xml\b|!DOCTYPE\b|msg(?:\s|[>/])|appmsg(?:\s|[>/])|refermsg(?:\s|[>/]))/iu.test(text)
  if ((type === 1 || quote || pat) && text.trim() && !rawEnvelope) {
    // 截断不能把表情的代理对拆成无效的 UTF-8。
    const visible = text.length <= 10_000 ? text : text.slice(0, 10_000).replace(/[\ud800-\udbff]$/u, '') + '…'
    return visible.toWellFormed()
  }
  return `[${quote ? '引用回复' : pat ? '拍一拍' : HISTORY_MEDIA_LABELS.get(type) || '消息'}]`
}

/** 限制单个展示字段的长度，保留完整的 Unicode 字符和可见的截断标记。 */
function forwardedText(value, limit) {
  if (typeof value !== 'string') return ''
  const trimmed = value.trim()
  if (trimmed.length <= limit) return trimmed.toWellFormed()
  return trimmed.slice(0, limit - 1).replace(/[\ud800-\udbff]$/u, '').toWellFormed() + '…'
}

/** 仅为老板当前打开的会话展开合并转发，附件、嵌套卡片和其他原生字段只显示类型。 */
function savedChatHistory(row) {
  const source = row.chatHistory
  const entries = Array.isArray(source?.items) ? source.items : null
  if (row.recall || (row.appMessageType !== 19 && row.appMessageType !== '19' && !entries)) return null
  const body = typeof row.body === 'string' && row.body.startsWith('[Chat History]') ? row.body : ''
  const firstBreak = body.search(/[\r\n]/u)
  const heading = body.slice('[Chat History]'.length, firstBreak < 0 ? undefined : firstBreak)
  const title = forwardedText(source?.title, 160) || forwardedText(heading, 160) || '合并转发的聊天记录'
  const items = []
  for (const entry of (entries || []).slice(0, 32)) {
    if (!entry || typeof entry !== 'object' || Array.isArray(entry)) continue
    const kind = entry.kind || (entry.dataType === 1 ? 'text' : '')
    const text = kind === 'text' ? forwardedText(entry.text, 1000) : ''
    items.push({
      sender: forwardedText(entry.senderName, 64),
      at: forwardedText(entry.sentAtText, 64) || forwardedText(entry.sentAt, 64),
      text: text || '[' + (FORWARDED_KIND_LABELS.get(kind) || '消息') + ']',
    })
  }
  // 部分原生消息只有 Hub 生成的多行摘要，保留其格式，不从冒号推测发送者或递归解析 XML。
  const summary = !entries?.length && firstBreak >= 0 ? forwardedText(body.slice(firstBreak), 1000) : ''
  return { title, items, total: entries?.length || 0, ...(summary ? { summary } : {}),
    ...(source?.truncated === true ? { truncated: true } : {}) }
}

/** 投影原消息的引用块摘要（仅保留公开昵称、文本摘要与服务端 ID），供工作台展示。 */
function savedQuote(row) {
  const q = row?.quote
  if (!q || typeof q !== 'object') return null
  const sender = typeof q.senderName === 'string' ? q.senderName.replace(/[\r\n]+/g, ' ').trim().slice(0, 64) : ''
  const rawText = typeof q.embeddedText === 'string' ? q.embeddedText.replace(/\r\n?/g, '\n').trim() : ''
  const fallback = HISTORY_MEDIA_LABELS.get(Number(q.type)) || (q.embeddedImage ? '图片' : '消息')
  const text = (rawText || `[${fallback}]`).slice(0, 160)
  const serverId = typeof q.serverId === 'string' && /^[1-9][0-9]*$/.test(q.serverId) ? q.serverId : null
  return { ...(sender ? { sender } : {}), text, ...(serverId ? { server_id: serverId } : {}) }
}

/** 生成当前消息可被引用的原生锚点，仅对未撤回且具备正整数 serverId 的消息开放。 */
function quoteRefOf(row) {
  if (!row || row.recall) return null
  const serverId = typeof row.serverId === 'string' && /^[1-9][0-9]*$/.test(row.serverId) ? row.serverId : null
  if (!serverId || typeof row.id !== 'string' || !row.id) return null
  return { message_id: row.id, server_id: serverId }
}

/** 只接受和消息发件人完全相同的联系人记录，显示缓存也不能用昵称或别名猜测身份。 */
export function exactContact(row, id, accountId) {
  return row && row.deleted !== true && exactProfileId(row, id) &&
    (row.accountId === undefined || row.accountId === accountId) ? row : null
}

/** 原生资料可包含两种字段表示同一个 ID；同时存在时不能彼此冲突。 */
function exactProfileId(row, id) {
  return Boolean(row) && (row.username === id || row.id === id) &&
    (row.username === undefined || row.username === id) && (row.id === undefined || row.id === id)
}

/** 群成员资料只有与源账号、群和发件人一致时可使用，上游缓存缺行时不得猜测。 */
function exactGroupMember(lookup, accountId, groupId, sender) {
  return lookup?.state === 'present' && lookup.groupId === groupId && lookup.username === sender &&
    (lookup.accountId === undefined || lookup.accountId === accountId) && exactProfileId(lookup.member, sender) &&
    (lookup.member.accountId === undefined || lookup.member.accountId === accountId) ? lookup.member : null
}

/** 好友申请要求确定的普通微信个人身份，群名片以外的业务、群和企业标识不可寻址。 */
export function friendGroupMember(lookup, accountId, groupId, sender) {
  const member = exactGroupMember(lookup, accountId, groupId, sender)
  return member && member.id === sender && member.username === sender && isPersonalContact(member) ? member : null
}

/** 群成员名单和消息入口共用普通个人标识规则，并排除当前账号本人。 */
export function isFriendGroupIdentity(id, ownUsername) {
  return isDirectContactId(id) && id !== ownUsername && !id.includes('@') && isPersonalContact({ id })
}

/** 只从真实入站消息提取好友草稿的精确发送者，撤回、系统和店主消息均不可发起草稿。 */
export function friendGroupSender(message, ownUsername) {
  const sender = message?.senderId
  return message?.direction === 'incoming' && !message.recall && Number.isInteger(message.type) &&
    message.type > 0 && message.type !== SYSTEM_MESSAGE_TYPE && message.type !== 10002 &&
    isFriendGroupIdentity(sender, ownUsername)
    ? sender : null
}

/** 名字只作工作台显示；去掉空白并限制可展示长度。 */
function speakerName(value) {
  return typeof value === 'string' ? value.trim().slice(0, 256).toWellFormed() : ''
}

/** 同页相同发件人只查一次。当前已存关系是新增私聊入口的唯一好友证据。 */
async function groupSpeakerProfiles({ client, directory, accountId, groupId, rows }) {
  const ids = [...new Set(rows.filter(item => item.direction === 'inbound').map(item => item.row.senderId)
    .filter(isDirectContactId))]
  const profiles = new Map()
  for (const id of ids) {
    const cached = exactContact(directory.contact?.(id), id, accountId)
    profiles.set(id, { speaker: speakerName(cached?.remark) || speakerName(cached?.nickname), friend: null })
  }
  if (!ids.length) return profiles
  const signal = AbortSignal.timeout(MEMBER_BUDGET_MS)
  const missingRemarkIds = []
  let nextIndex = 0
  await Promise.all(Array.from({ length: Math.min(ids.length, 4) }, async () => {
    while (nextIndex < ids.length && !signal.aborted) {
      const id = ids[nextIndex++]
      const [current, lookup] = await Promise.allSettled([
        client.getContact(id, { signal }), client.getGroupMember(groupId, id, { signal }),
      ])
      const contact = current.status === 'fulfilled' ? exactContact(current.value, id, accountId) : null
      // 暂时查不到资料可保留显示缓存，但已删除、404 或返回错人的联系人不再展示旧备注。
      const cached = current.status === 'rejected' && current.reason?.status !== 404
        ? exactContact(directory.contact?.(id), id, accountId) : null
      const memberReceipt = lookup.status === 'fulfilled' ? lookup.value : null
      const member = exactGroupMember(memberReceipt, accountId, groupId, id)
      const savedContact = contact || cached
      if (contact?.relation === 'friend' && !speakerName(contact?.remark)) {
        missingRemarkIds.push(id)
      }
      // 404 意味本地通讯录缺少这个人；其余读取失败或错人结果不能作为可用关系证据。
      const relationRead = current.status === 'rejected' ? current.reason?.status === 404 : Boolean(contact)
      profiles.set(id, {
        speaker: speakerName(savedContact?.remark) || speakerName(member?.roomDisplayName) ||
          speakerName(savedContact?.nickname) || speakerName(member?.nickname),
        friend: contact?.relation === 'friend' ? contact : null,
        canDraftFriend: relationRead && contact?.relation !== 'friend' &&
          !!friendGroupMember(memberReceipt, accountId, groupId, id),
      })
    }
  }))
  scheduleMissingFriendRemarkRefresh({ client, accountId, contactIds: missingRemarkIds })
  return profiles
}

/** 读取一个已授权会话的一页已保存记录，外发身份只有在真实送达证据支持时才标记。 */
export async function consoleConversation({ client, directory, ledgerPath, threadId, kind, cursor, limit, ownUsername }) {
  const accountId = client.accountId
  const currentScope = () => consoleConversationScope(client, accountId)
  if ((await currentScope()).get(threadId)?.kind !== kind) {
    return { status: 404, payload: { ok: false, error: '当前本机白名单中没有这个会话。' } }
  }

  let page
  try {
    page = await client.listThreadMessages(threadId, { cursor: cursor || null, limit, signal: AbortSignal.timeout(HISTORY_BUDGET_MS) })
  } catch (error) {
    if (error.status === 409) return { status: 409, payload: { ok: false, error: '聊天记录已更新，请重新打开会话。' } }
    if (error.status !== 404) return { status: 502, payload: { ok: false, error: '暂时无法读取本机微信聊天记录。' } }
    page = { items: [], nextCursor: null }
  }
  const nextCursor = page?.nextCursor ?? null
  if (!Array.isArray(page?.items) || (nextCursor !== null &&
      (typeof nextCursor !== 'string' || !nextCursor || nextCursor === cursor ||
        Buffer.byteLength(nextCursor) > 8192 || /\p{Cc}/u.test(nextCursor)))) {
    return { status: 502, payload: { ok: false, error: '暂时无法核对本机微信聊天记录。' } }
  }
  const seen = new Set()
  const rows = []
  const now = Date.now()
  for (const row of page.items.slice(0, limit)) {
    if (!isThreadMessage(row, accountId, threadId) || seen.has(row.id)) continue
    const direction = savedDirection(row)
    const at = savedTime(row.createdAt, now)
    if (!at || !direction) continue
    seen.add(row.id)
    rows.push({ row, at, direction })
  }
  const [authors, profiles] = await Promise.all([
    deriveConversationAuthors({ client, ledgerPath, threadId,
      messages: rows.filter(item => item.direction === 'outbound').map(item => item.row) }),
    kind === 'group' ? groupSpeakerProfiles({ client, directory, accountId, groupId: threadId, rows }) : new Map(),
  ])
  const latest = await currentScope()
  if (latest.get(threadId)?.kind !== kind) return { status: 404, payload: { ok: false, error: '当前本机白名单中没有这个会话。' } }
  const items = rows.map(({ row, at, direction }) => {
    const chatHistory = savedChatHistory(row)
    const mediaKind = chatHistory ? null : mediaKindOf(row)
    const quote = savedQuote(row)
    const quoteRef = quoteRefOf(row)
    const profile = direction === 'inbound' ? profiles.get(row.senderId) : null
    const privateScope = profile?.friend && latest.get(row.senderId)?.kind === 'direct'
    const directRecipient = privateScope ? { id: row.senderId, kind: 'direct',
      displayName: speakerName(displayNameOf(profile.friend, row.senderId)) } : null
    return {
      id: row.id, at, direction, text: chatHistory?.title ?? (mediaKind === 'sticker' ? '[表情]' : savedText(row)),
      ...(chatHistory ? { chat_history: chatHistory } : {}),
      ...(mediaKind ? { media: { kind: mediaKind } } : {}),
      ...(quote ? { quote } : {}),
      ...(quoteRef ? { quote_ref: quoteRef } : {}),
      author: direction === 'inbound' ? 'contact' : authors.get(row.id) || 'outbound',
      speaker: profile?.speaker || (isPatMessage(row) ? '拍一拍' : null),
      ...(directRecipient ? { direct_recipient: directRecipient } : {}),
      ...(profile?.canDraftFriend && friendGroupSender(row, ownUsername) ? { friend_draft_available: true } : {}),
    }
  })
  return { status: 200, payload: { ok: true, account_id: accountId, id: threadId, kind, items, nextCursor } }
}
