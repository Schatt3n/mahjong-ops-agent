/**
 * agent-wechat 原生消息 -> Mahjong Runtime raw 通道合同。
 *
 * Runtime 的 wechaty 入口读取的是 Wechaty 的 `message_type` 枚举，而 agent-wechat
 * 暴露的是微信原生 type。两者不同，必须在这里显式映射，不能让下游猜。
 * 会话 id 仍使用 `wechaty:contact:` / `wechaty:room:` 命名空间，因为两条通道操作
 * 同一个微信号和同一批 wxid，历史看板与群聚合不能因为换通道而断开。
 */
import { createHash, randomUUID } from 'node:crypto'

/** 微信原生 type -> Wechaty 枚举。 */
export const WECHATY_TYPE_BY_NATIVE = new Map([
  [1, 7], // 文本
  [3, 6], // 图片
  [34, 2], // 语音
  [43, 15], // 视频
  [47, 5], // 表情
  [48, 8], // 位置
  [49, 14], // 应用消息：链接、文件、引用等
  [10000, 0], // 系统提示
])

/** type 49 的 appMessageType -> Wechaty 枚举。 */
export const WECHATY_TYPE_BY_APP_MESSAGE = new Map([
  [5, 14], // 链接
  [6, 1], // 文件
  [8, 5], // 收藏表情
  [19, 14], // 合并转发
  [57, 7], // 引用回复，正文仍是文本
])

export const SYSTEM_MESSAGE_TYPE = 10000

const FORWARDED_ITEM_LIMIT = 16
const FORWARDED_CHAR_LIMIT = 1200
const FORWARDED_ENVELOPE = /(?:<|&lt;)(?:\?xml\b|!DOCTYPE\b|!?\[CDATA\[|\/?(?:msg|appmsg|recordinfo|recorditem|refermsg|dataitem|datalist)(?:\s|[>/]|&gt;))/iu
const PRIVATE_KEY_HEADER = /-----BEGIN .*PRIVATE KEY-----/iu

/** 原消息和微信引用摘要均可标明 app 子类型，只识别原生结构，不从普通用户发言猜测。 */
function isForwardedHistory(record) {
  return record?.appMessageType === 19 || record?.appMessageType === '19' || Array.isArray(record?.chatHistory?.items)
}

/** 引用转发卡片时仅保留当前作者的回复。原生 XML、仅有摘要或混入引文的正文只保留观测证据。 */
function forwardedQuoteReply(body, quote) {
  if (FORWARDED_ENVELOPE.test(body) || body.includes('[Chat History]')) return ''
  const excerpt = typeof quote.embeddedText === 'string' ? quote.embeddedText.trim() : ''
  return excerpt && body.includes(excerpt) ? '' : body
}

/** 转发中的展示字段也可能携带账号、联系方式或凭证；在裁剪前处理，避免留下秘密的半截。 */
function redactForwardedField(value) {
  if (typeof value !== 'string') return ''
  const field = value.toWellFormed().trim()
  if (FORWARDED_ENVELOPE.test(field) || PRIVATE_KEY_HEADER.test(field) ||
      /\bBearer\s+[a-z0-9._~+/=-]{12,}|\b(?:api[_-]?key|(?:access[_-]?|refresh[_-]?)?token|password|secret|cookie)["']?\s*[:=]/iu.test(field)) {
    return '[已隐藏]'
  }
  return field
    .replace(/(?:https?|file|weixin):\/\/[^\s<>"']+/giu, '[链接]')
    .replace(/\b(?:wxid_[a-z0-9_-]+|[a-z0-9_-]+@(?:im\.)?chatroom)\b/giu, '[微信标识]')
    .replace(/(?<![a-z0-9._%+-])[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}/giu, '[邮箱]')
    .replace(/(?<!\d)\d{17}[\dX](?!\d)/giu, '[证件号]')
    .replace(/(?<!\d)(?:(?:\+?86)[ -]?)?1[3-9]\d[ -]?\d{4}[ -]?\d{4}(?!\d)/gu, '[手机号]')
    .replace(/\bsk-[a-z0-9_-]{16,}/giu, '[凭证]')
}

/** 与工作台使用相同的原生字段；模型仅看文本和附件占位，所有嵌套记录、媒体及原生 ID 留在原件。 */
function privateForwardedReference(message) {
  const source = message.chatHistory
  const body = typeof message.body === 'string' && message.body.startsWith('[Chat History]') ? message.body : ''
  const lines = body.slice('[Chat History]'.length).split(/\r\n?|\n/u, FORWARDED_ITEM_LIMIT + 2)
  const entries = Array.isArray(source?.items) && source.items.length ? source.items :
    // 旧 Hub 只有标题和可读摘要；每行保留匿名引文，绝不从冒号推断作者。
    (FORWARDED_ENVELOPE.test(body) || PRIVATE_KEY_HEADER.test(body) ? [] : lines.slice(1).map(text => ({ kind: 'text', text })))
  let truncated = source?.truncated === true || entries.length > FORWARDED_ITEM_LIMIT
  let remaining = FORWARDED_CHAR_LIMIT
  // 标题、说话人、时间和正文共用 Unicode 字符预算，避免逐字段截断后总量仍超标。
  function bounded(value, limit = remaining) {
    const chars = [...redactForwardedField(value)]
    const used = Math.min(chars.length, remaining, limit)
    truncated ||= used < chars.length
    remaining -= used
    return chars.slice(0, used).join('')
  }
  const title = bounded(source?.title, 160) || bounded(lines[0], 160) || bounded('合并转发的聊天记录')
  const items = []
  for (const entry of entries.slice(0, FORWARDED_ITEM_LIMIT)) {
    if (!remaining) {
      truncated = true
      break
    }
    if (!entry || typeof entry !== 'object' || Array.isArray(entry)) continue
    // 原生 text 也可能是媒体描述；仅允许明确文本类型，嵌套记录不能冒充文本项。
    const isText = (entry.kind === 'text' || (!entry.kind && entry.dataType === 1)) &&
      (entry.dataType == null || entry.dataType === 1) && !Array.isArray(entry.items)
    items.push({
      sender: bounded(entry.senderName, 64),
      at: bounded(entry.sentAtText, 64) || bounded(entry.sentAt, 64),
      text: bounded(isText ? entry.text : '[非文本消息]'),
    })
  }
  return { source_role: 'untrusted_forwarded_reference', title, items, truncated }
}

/** 区分其他设备同步的本人消息与 daemon 本地发送回声。 */
export function isOwnerMessageEvent(event, threadId) {
  const data = event?.data
  return event?.kind === 'message.committed' && data?.direction === 'outgoing' &&
    (data.origin === 'live' || data.origin === 'catchup') && data.threadId === threadId
}

/** 群会话 id 以 @chatroom 结尾，其余按私聊处理。 */
export function isChatroomId(threadId) {
  return String(threadId || '').trim().endsWith('@chatroom')
}

const NON_PERSONAL_CONTACT_CATEGORIES = new Set(['business', 'system', 'group', 'openim_customer_service'])

/** 识别可作为个人联系人候选的资料。旧版本缺失分类时，只按原生标识识别公众号和独立客服。 */
export function isPersonalContact(contact) {
  const id = String(contact?.username || contact?.id || '').trim().toLowerCase()
  if (!id || contact.deleted === true || NON_PERSONAL_CONTACT_CATEGORIES.has(contact.classification?.category)) {
    return false
  }
  // 好友关系字段不能识别公众号，备注和别名也可能与公众号标识相同。
  return !isChatroomId(id) && !id.endsWith('@im.chatroom') && !id.endsWith('@qy_g') &&
    !id.endsWith('@kefu.openim') && !/^gh_[a-z0-9]+$/u.test(id)
}

/** 把原生消息类型折算成 Runtime 认识的 Wechaty 枚举，未知类型返回 null。 */
export function toWechatyType(message) {
  const nativeType = Number(message?.type)
  if (nativeType === 49) {
    const mapped = WECHATY_TYPE_BY_APP_MESSAGE.get(Number(message?.appMessageType))
    if (mapped !== undefined) return mapped
  }
  const mapped = WECHATY_TYPE_BY_NATIVE.get(nativeType)
  return mapped === undefined ? null : mapped
}

/** 构造与 wechaty 桥接一致的会话 id，保证历史聚合连续。 */
export function conversationIdForThread(threadId) {
  const id = String(threadId || '').trim()
  return isChatroomId(id) ? `wechaty:room:${id}` : `wechaty:contact:${id}`
}

/** 按备注 > 昵称 > 显示名 > id 的顺序挑选展示名，仅用于记录，不作为寻址键。 */
export function displayNameOf(contact, fallback = '') {
  if (!contact) return fallback
  return (
    String(contact.remark || '').trim() ||
    String(contact.nickname || '').trim() ||
    String(contact.displayName || '').trim() ||
    String(contact.username || contact.id || '').trim() ||
    fallback
  )
}

/**
 * 判断一条消息是否应该交给业务系统。
 *
 * 通过事件确认的本人跨设备消息由适配器交给独立上下文入口；这里保留诊断开关。
 * 媒体消息即使没有正文也保留，由 Runtime 判断是否需要 OCR/转写。
 */
export function shouldForwardMessage(message, { forwardSelfMessages = false, forwardSystemMessages = false } = {}) {
  if (!message || !message.id || !message.threadId) return false
  if (Number(message.type) === SYSTEM_MESSAGE_TYPE && !forwardSystemMessages) return false
  if (String(message.direction || '') === 'outgoing' && !forwardSelfMessages) return false
  return true
}

/**
 * 构建 raw 入站载荷。
 *
 * `sender` 与 `thread` 只是本次采集到的展示信息；寻址仍使用 senderId / threadId。
 * 群聊的主题来自 thread.displayName，缺失时不编造。
 */
export function buildChannelPayload({ message, sender = null, thread = null, accountId = '', ownUsername = '' }) {
  const threadId = String(message?.threadId || '').trim()
  const isRoom = isChatroomId(threadId)
  const senderId = String(message?.senderId || '').trim()
  // 群消息可进入公开业务上下文，店主的私有备注只在工作台显示。
  const exactSender = senderId && (sender?.username || sender?.id) === senderId
  const nickname = exactSender && typeof sender?.nickname === 'string' ? sender.nickname.trim() : ''
  const senderName = isRoom ? nickname || '群成员' : displayNameOf(sender, senderId)
  const body = typeof message?.body === 'string' ? message.body : ''
  const wechatyType = toWechatyType(message)
  const isHistory = isForwardedHistory(message)
  const directIncoming = !isRoom && !message.recall && message.direction === 'incoming' &&
    isPersonalContact({ id: threadId }) && thread?.kind !== 'group' && senderId !== ownUsername &&
    message.senderId === threadId && message.threadId === threadId && Boolean(accountId) && message.accountId === accountId
  const history = isHistory && directIncoming ? privateForwardedReference(message) : null
  // 主文本只陈述本人的转发动作。原始 body 留在审计信封，转发正文只经本轮只读字段进入模型。
  let text = body
  if (isHistory) text = history ? '[客户转发了聊天记录]' : ''
  else if (isForwardedHistory(message.quote)) text = forwardedQuoteReply(body, message.quote)

  const room = isRoom
    ? {
        id: threadId,
        topic: String(thread?.displayName || '').trim(),
        payload: { kind: 'group', id: threadId, displayName: thread?.displayName ?? null },
      }
    : null

  const talker = {
    id: senderId,
    name: senderName,
    alias: isRoom ? '' : String(sender?.alias || '').trim(),
    payload: {
      username: isRoom ? senderId : String(sender?.username || senderId),
      remark: isRoom ? null : sender?.remark ?? null,
      nickname: isRoom ? nickname || null : sender?.nickname ?? null,
      displayName: isRoom ? null : sender?.displayName ?? null,
    },
  }

  const rawMentions = message?.mentions && typeof message.mentions === 'object' ? message.mentions : null
  const rawMentionList = Array.isArray(rawMentions?.userIds)
    ? rawMentions.userIds
    : (Array.isArray(rawMentions?.members) ? rawMentions.members : [])
  const mentionedUserIds = rawMentionList
    .map(item => (typeof item === 'string' ? item : (item?.username || item?.id || '')))
    .map(id => String(id || '').trim())
    .filter(Boolean)
    .slice(0, 20)
  const mentionsSelf = Boolean(rawMentions?.self) || (Boolean(ownUsername) && mentionedUserIds.includes(ownUsername))
  const mentionsAll = Boolean(rawMentions?.all)

  return {
    captured_at: new Date().toISOString(),
    channel: 'agent-wechat',
    platform_name: 'agent-wechat',
    conversation_id: conversationIdForThread(threadId),
    message_id: String(message.id),
    source_message_id: String(message.id),
    message_type: wechatyType === null ? '' : wechatyType,
    is_room: isRoom,
    room,
    sender_id: senderId,
    sender_name: senderName,
    talker,
    listener: { id: accountId, name: '', payload: { account_id: accountId } },
    text,
    raw_text: text,
    ...(history ? { metadata: {
      has_text: true, text_source: 'forwarded_chat_history', forwarded_chat_history: history,
    } } : {}),
    self_message: String(message.direction || '') === 'outgoing',
    payload: {
      ...message,
      native_type: message.type,
      wechaty_type: wechatyType,
      account_id: accountId,
    },
    raw_observation: {
      source: 'agent-wechat',
      message_id: String(message.id),
      thread_id: threadId,
      native_type: message.type,
      app_message_type: message.appMessageType ?? null,
      wechaty_type: wechatyType,
      direction: message.direction ?? null,
      has_body: Boolean(body.trim()),
      server_id: message.serverId ?? null,
      quote_message_id: message.quote?.messageId ?? message.quote?.id ?? null,
      mention_count: mentionedUserIds.length,
      mentions_self: mentionsSelf,
      mentions_all: mentionsAll,
      mentioned_user_ids: mentionedUserIds,
      media_present: Boolean(message.media?.length || message.image || message.file),
      text_empty: !body.trim(),
    },
  }
}

/** 生成稳定外发幂等键；超长时截断并附哈希后缀，保证不超过上游 200 字符限制。 */
export function replyIdempotencyKey(sourceMessageId) {
  const base = `mahjong-reply:${String(sourceMessageId || '').trim()}`
  if (base.length <= 200) return base
  let hash = 0
  for (const char of base) hash = (hash * 31 + char.codePointAt(0)) >>> 0
  return `${base.slice(0, 180)}:${hash.toString(16)}`
}

/**
 * 生成手动外发幂等键。
 *
 * 有业务锚点（source_trace_id / source_message_id）时跨重试稳定，上游据此返回同一
 * 发送意图；没有锚点时使用一次性键，避免把“相同文本的两次正常发送”误去重。
 */
export function sendIdempotencyKey({ sourceTraceId = '', target = '' } = {}) {
  const anchor = String(sourceTraceId || '').trim()
  if (!anchor) return `mahjong-send:${randomUUID()}`
  const raw = `mahjong-send:${anchor}:${String(target || '').trim()}`
  if (raw.length <= 200) return raw
  const digest = createHash('sha256').update(raw).digest('hex').slice(0, 32)
  return `mahjong-send:${digest}`
}
