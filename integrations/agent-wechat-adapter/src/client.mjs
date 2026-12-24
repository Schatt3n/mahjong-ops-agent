/**
 * 通过当前账号的 HTTP/SSE 接口读取目录、事件和媒体并提交发送。二进制内容遵守 Hub 的大小及完整性合同。
 */
import { createHash } from 'node:crypto'
import { isChatroomId, isOwnerMessageEvent, SYSTEM_MESSAGE_TYPE } from './normalize.mjs'
import { isDirectContactId, readContactPolicy, saveContactPolicy, saveGroupPermission,
  hasManualRecipientScope, permitsRecipientSend } from './contact-policy.mjs'

export class UpstreamError extends Error {
  constructor(message, { status = 0, code = '', body = null } = {}) {
    super(message)
    this.name = 'UpstreamError'
    this.status = status
    this.code = code
    this.body = body
  }
}

/** 把任意值编码为稳定查询串，忽略 null/undefined。 */
function buildQuery(params = {}) {
  const search = new URLSearchParams()
  for (const [key, value] of Object.entries(params)) {
    if (value === null || value === undefined || value === '') continue
    search.set(key, String(value))
  }
  const text = search.toString()
  return text ? `?${text}` : ''
}

export class AgentWechatClient {
  #policyWrites = Promise.resolve()

  /** 绑定上游账号和可选的本地外发名单，真实名单不进入源码。 */
  constructor({ baseUrl, token, accountId = '', fetchImpl = globalThis.fetch, timeoutMs = 30_000,
    outboundAllowlistPath = '', managedContactPolicyPath = '' }) {
    this.baseUrl = String(baseUrl || '').replace(/\/+$/, '')
    this.token = token || ''
    this.accountId = accountId
    this.fetchImpl = fetchImpl
    this.timeoutMs = timeoutMs
    this.outboundAllowlistPath = outboundAllowlistPath
    this.managedContactPolicyPath = managedContactPolicyPath
  }

  /** 获取实时权限；已有外发配置同时约束群，控制台的默认权限文件仅约束私聊。 */
  contactPolicy() {
    return readContactPolicy(this.outboundAllowlistPath || this.managedContactPolicyPath,
      this.accountId, Boolean(this.outboundAllowlistPath))
  }

  /** 保留按账号读取外发名单的客户端接口，无定向约束时返回 null。 */
  async outboundRecipients() {
    const policy = await this.contactPolicy()
    return policy.direct || policy.group ? policy.recipients : null
  }

  /** 同一控制服务的并发编辑按序读取和替换文件，避免两个联系人变更相互覆盖。 */
  async saveContactPermission(id, label, mode, automation) {
    return this.#queuePermissionWrite(saveContactPolicy, id, label, mode, automation)
  }

  /** 群覆盖进入同一写队列，避免并发的私聊和群编辑覆盖对方的数据。 */
  async saveGroupPermission(id, label, mode, automation) {
    return this.#queuePermissionWrite(saveGroupPermission, id, label, mode, automation)
  }

  /** 串行执行读改写，单次失败不阻塞后续编辑。 */
  #queuePermissionWrite(save, id, label, mode, automation) {
    const write = this.#policyWrites.then(() => save(
      this.outboundAllowlistPath || this.managedContactPolicyPath,
      this.accountId, Boolean(this.outboundAllowlistPath), id, label, mode, automation,
    ))
    this.#policyWrites = write.catch(() => {})
    return write
  }

  /** 发起普通 JSON 请求；非 2xx 统一转成带状态码的上游错误。 */
  async request(pathSuffix, { method = 'GET', body, headers = {}, signal = null, timeoutMs = null, redirect } = {}) {
    const url = `${this.baseUrl}${pathSuffix}`
    const finalHeaders = { Accept: 'application/json', ...headers }
    if (this.token) finalHeaders.Authorization = `Bearer ${this.token}`
    // multipart 的边界由 fetch 生成，避免把二进制上传封装成 JSON。
    const multipart = body instanceof FormData
    if (body !== undefined && !multipart) finalHeaders['Content-Type'] = 'application/json; charset=utf-8'

    const controller = new AbortController()
    const timer = setTimeout(() => controller.abort(), timeoutMs ?? this.timeoutMs)
    const onAbort = () => controller.abort()
    if (signal) {
      if (signal.aborted) controller.abort()
      else signal.addEventListener('abort', onAbort, { once: true })
    }

    try {
      const response = await this.fetchImpl(url, {
        method,
        headers: finalHeaders,
        body: multipart || body === undefined ? body : JSON.stringify(body),
        signal: controller.signal,
        redirect,
      })
      const text = await response.text()
      let parsed = null
      if (text) {
        try {
          parsed = JSON.parse(text)
        } catch {
          parsed = { raw: text }
        }
      }
      if (!response.ok) {
        const code = String(parsed?.error?.code || parsed?.code || '')
        throw new UpstreamError(`agent-wechat ${method} ${pathSuffix} -> HTTP ${response.status} ${code}`.trim(), {
          status: response.status,
          code,
          body: parsed,
        })
      }
      return parsed
    } finally {
      clearTimeout(timer)
      if (signal) signal.removeEventListener('abort', onAbort)
    }
  }

  /** 返回可用账号；用于启动时确认只有一个可操作账号。 */
  async listAccounts() {
    const payload = await this.request('/v1/accounts')
    return Array.isArray(payload) ? payload : payload?.items || []
  }

  async status() {
    return this.request('/v1/status')
  }

  /** 读取单条已保存消息的规范化视图。 */
  async getMessage(messageId, { signal, redirect } = {}) {
    return this.request(`/v1/accounts/${encodeURIComponent(this.accountId)}/messages/${encodeURIComponent(messageId)}`, { signal, redirect })
  }

  /** List attachments to distinguish available quality from advertised variants. */
  async mediaAssets(messageId, { signal } = {}) {
    return this.request(`/v1/accounts/${encodeURIComponent(this.accountId)}/messages/${encodeURIComponent(messageId)}/media`, { signal, redirect: 'error' })
  }

  /** Start a transfer only for the asset and quality already bound to the message. */
  async transferMedia(messageId, assetId, quality, { signal } = {}) {
    return this.request(`/v1/accounts/${encodeURIComponent(this.accountId)}/messages/${encodeURIComponent(messageId)}/media-transfers`, {
      method: 'POST', body: { messageId, assetId, quality }, signal, redirect: 'error',
    })
  }

  /** Read a transfer job whose message and asset binding the caller verifies. */
  async mediaJob(jobId, { signal } = {}) {
    return this.request(`/v1/accounts/${encodeURIComponent(this.accountId)}/jobs/${encodeURIComponent(jobId)}`, { signal, redirect: 'error' })
  }

  /** Bound the stream and verify its MIME type, size, digest, and preview source before serving bytes. */
  async mediaContent(assetId, expected, { representation, maxBytes, signal }) {
    const query = representation === 'preview' ? '?representation=preview' : ''
    const url = `${this.baseUrl}/v1/accounts/${encodeURIComponent(this.accountId)}/media/${encodeURIComponent(assetId)}/content${query}`
    const headers = this.token ? { Authorization: `Bearer ${this.token}` } : {}
    const response = await this.fetchImpl(url, { headers, signal, redirect: 'error' })
    const contentType = (response.headers.get('content-type') || '').split(';', 1)[0].trim().toLowerCase()
    const contentLength = response.headers.get('content-length')
    try {
      if (!response.ok || !response.body) {
        throw new UpstreamError('media content unavailable', { status: response.status })
      }
      if (contentLength !== null && /^\d+$/.test(contentLength) && Number(contentLength) > maxBytes) {
        throw new UpstreamError('media content exceeds the byte limit', { status: 413, code: 'media_too_large' })
      }
      if (contentType !== expected.contentType || contentLength !== null && String(expected.byteLength) !== contentLength ||
          (representation === 'preview' && response.headers.get('x-source-sha256') !== expected.sourceSha256)) {
        throw new UpstreamError('media content metadata does not match', { status: 502, code: 'media_integrity_failed' })
      }
      const chunks = []
      let total = 0
      const hash = createHash('sha256')
      for await (const chunk of response.body) {
        total += chunk.length
        if (total > maxBytes) {
          throw new UpstreamError('media content exceeds the byte limit', { status: 413, code: 'media_too_large' })
        }
        if (total > expected.byteLength) {
          throw new UpstreamError('media content length does not match', { status: 502, code: 'media_integrity_failed' })
        }
        chunks.push(chunk)
        hash.update(chunk)
      }
      if (total !== expected.byteLength || hash.digest('hex') !== expected.sha256) {
        throw new UpstreamError('media content integrity did not verify', { status: 502, code: 'media_integrity_failed' })
      }
      return Buffer.concat(chunks, total)
    } finally {
      if (response.body && !response.body.locked) await response.body.cancel().catch(() => {})
    }
  }

  /** 读取一页事件；返回 { items, nextCursor }。 */
  async listEvents({ after = '0', limit = 200, signal } = {}) {
    const query = buildQuery({ after, limit })
    const payload = await this.request(`/v1/accounts/${encodeURIComponent(this.accountId)}/events${query}`, { signal })
    return {
      items: Array.isArray(payload?.items) ? payload.items : [],
      nextCursor: String(payload?.nextCursor ?? after),
    }
  }

  /** 外发前独立复查事件尾部，覆盖等待同步 Runtime 响应时 SSE 尚未处理的老板回复。 */
  async checkForOwnerReply(threadId, source) {
    const unavailable = () => new UpstreamError('could not check for a newer owner reply', {
      status: 503, code: 'owner_reply_check_unavailable',
    })
    if (source.account_id !== this.accountId || source.thread_id !== threadId ||
        typeof source.cursor !== 'string' || !/^[1-9]\d{0,18}$/.test(source.cursor)) throw unavailable()

    const room = isChatroomId(threadId)
    if (room && !source.server_id) return false
    const sourceTime = Date.parse(source.created_at)
    const signal = AbortSignal.timeout(2000)
    const limit = 200
    let after = source.cursor
    // 历史积压时只查有限页，超过时本次不发，避免长期占用入站跟随循环。
    for (let page = 0; page < 4; page += 1) {
      const { items, nextCursor } = await this.listEvents({ after, limit, signal })
      for (const event of items) {
        if (!isOwnerMessageEvent(event, threadId)) continue
        const message = await this.getMessage(event.data.messageId, { signal })
        if (!message?.id || message.threadId !== threadId) throw unavailable()
        if (message.direction !== 'outgoing' || message.recall || Number(message.type) === SYSTEM_MESSAGE_TYPE ||
            Date.parse(message.createdAt) < sourceTime) continue
        const quotedId = message.quote?.serverId
        // 群内可能有多人提问，只按精确引用关联。私聊中明确引用其他消息时也保留本轮。
        if (quotedId && source.server_id) {
          if (quotedId === source.server_id) return true
        } else if (!room) {
          return true
        }
      }
      if (items.length < limit) return false
      if (after === nextCursor) throw unavailable()
      after = nextCursor
    }
    throw unavailable()
  }

  /**
   * 以 SSE 方式跟随事件。
   *
   * daemon 会先回一行注释表示已连接，然后每 500ms 推送新增事件。这里按行解析
   * `data:` 负载；`error` 事件抛出，由调用方决定重连还是补齐游标。
   */
  async streamEvents({ after = '0', signal, onConnected, onEvent }) {
    const query = buildQuery({ after })
    const url = `${this.baseUrl}/v1/accounts/${encodeURIComponent(this.accountId)}/events/stream${query}`
    const headers = { Accept: 'text/event-stream' }
    if (this.token) headers.Authorization = `Bearer ${this.token}`

    const response = await this.fetchImpl(url, { headers, signal })
    if (!response.ok || !response.body) {
      const text = await response.text().catch(() => '')
      let code = ''
      try {
        const error = JSON.parse(text)
        code = String(error?.error?.code || error?.code || '')
      } catch {
        /* 非 JSON 的 HTTP 错误只保留状态码。 */
      }
      throw new UpstreamError(`event stream failed: HTTP ${response.status} ${text}`.slice(0, 400), {
        status: response.status,
        code,
      })
    }

    // 只有服务端接受 SSE 请求后，才把已连接状态交给适配器。
    onConnected?.()
    const decoder = new TextDecoder()
    let buffer = ''
    let eventType = ''
    let dataLines = []

    for await (const chunk of response.body) {
      buffer += decoder.decode(chunk, { stream: true })
      let index = buffer.indexOf('\n')
      while (index >= 0) {
        const rawLine = buffer.slice(0, index).replace(/\r$/, '')
        buffer = buffer.slice(index + 1)
        if (rawLine === '') {
          if (dataLines.length > 0) {
            const payloadText = dataLines.join('\n')
            dataLines = []
            if (eventType === 'error') {
              let code = 'stream_failed'
              try {
                code = JSON.parse(payloadText)?.error?.code || code
              } catch {
                /* 保留默认错误码 */
              }
              throw new UpstreamError(`event stream requires recovery: ${code}`, { code })
            }
            const parsed = JSON.parse(payloadText)
            if (signal?.aborted) return
            await onEvent(parsed)
          }
          eventType = ''
        } else if (rawLine.startsWith(':')) {
          /* 心跳注释，忽略 */
        } else if (rawLine.startsWith('data:')) {
          dataLines.push(rawLine.slice(5).replace(/^ /, ''))
        } else if (rawLine.startsWith('event:')) {
          eventType = rawLine.slice(6).trim()
        }
        index = buffer.indexOf('\n')
      }
    }
  }

  /** 提交文本外发；同一 Idempotency-Key 重放会返回原始结果。 */
  async sendText({ threadId, text, idempotencyKey, quote = null, mentions = null, replySource = null,
    manual = false, requireManualScope = false, scopedGroupReply = null, incomingReply = false,
    legacyManagedGroupReply = false, ownerSelfAck = false, ownerSelfUsername = '' }) {
    if (!idempotencyKey) throw new Error('idempotencyKey is required')
    if (replySource && await this.checkForOwnerReply(threadId, replySource)) {
      throw new UpstreamError('owner already replied', { status: 409, code: 'owner_already_replied' })
    }
    const body = { threadId, text }
    if (quote) body.quote = quote
    if (mentions) body.mentions = mentions
    const isVerifiedSelfAck = ownerSelfAck === true && (
      threadId === 'filehelper' || (Boolean(ownerSelfUsername) && threadId === ownerSelfUsername)
    )
    if (!isVerifiedSelfAck) {
      await this.#checkSendPermission(threadId, manual, () => requireManualScope, {
        scopedGroupReply, incomingReply: incomingReply || Boolean(replySource), legacyManagedGroupReply,
      })
    }
    return this.request(`/v1/accounts/${encodeURIComponent(this.accountId)}/sends`, {
      method: 'POST',
      headers: { 'Idempotency-Key': idempotencyKey },
      body,
    })
  }

  /** 在原生发送提交前最后读取当前权限，避免回执检查或暂存上传期间的撤销竞态。 */
  async #checkSendPermission(threadId, manual, checkSwitches, options = {}) {
    const policy = await this.contactPolicy()
    if (!permitsRecipientSend(policy, threadId, manual, options)) {
      throw new UpstreamError('recipient is outside the outbound allowlist', { status: 403, code: 'outbound_recipient_denied' })
    }
    if (checkSwitches() && !hasManualRecipientScope(policy, threadId)) {
      throw new UpstreamError('auto send switch is disabled', { status: 409, code: 'auto_send_required' })
    }
  }

  /** 私有目录、收藏和媒体操作固定在当前账号下，拒绝上游重定向。 */
  accountRequest(path, options = {}) {
    return this.request(`/v1/accounts/${encodeURIComponent(this.accountId)}${path}`, { ...options, redirect: 'error' })
  }

  /** 复核最新名单及发送总闸后，按收藏标识提交原生表情；连接中断保留待核对状态。 */
  async submitSavedSticker({ threadId, stickerId, packId = null, idempotencyKey, checkSwitches, signal }) {
    await this.#checkSendPermission(threadId, true, () => {
      checkSwitches()
      return true  // 收藏或已添加商店专辑表情始终要求收件人具有明确的手动发送授权。
    })
    signal.throwIfAborted()
    const source = typeof packId === 'string' && packId.trim()
      ? { kind: 'pack', packId: packId.trim(), stickerId }
      : { kind: 'saved', stickerId }
    try {
      return await this.accountRequest('/sends', { method: 'POST', signal,
        headers: { 'Idempotency-Key': idempotencyKey },
        body: { kind: 'sticker', threadId, source },
      })
    } catch (error) {
      if (error instanceof UpstreamError && error.status >= 400 && error.status < 500) throw error
      return null
    }
  }

  /** 暂存图片并提交原生媒体任务；同一幂等键重试只读取既有任务和回执。 */
  async sendImage({ threadId, bytes, contentType, sha256, idempotencyKey, timeoutMs, checkSwitches }) {
    const signal = AbortSignal.timeout(Math.max(1, timeoutMs))
    const account = `/v1/accounts/${encodeURIComponent(this.accountId)}`
    const options = { signal, redirect: 'error' }

    // 按包含图片摘要的幂等键恢复，已提交任务无需再次上传或提交。
    let existing
    try {
      existing = await this.getSendByKey(idempotencyKey, options)
    } catch (error) {
      if (error?.status !== 404) throw error
    }
    if (existing) return { ...await this.#imageReceipt(existing, threadId, signal), deduplicated: true }

    await this.#checkSendPermission(threadId, true, checkSwitches)
    const file = new Blob([bytes], { type: contentType })
    const form = new FormData()
    form.set('file', file, contentType === 'image/png' ? 'clipboard.png' : 'clipboard.jpg')
    const upload = await this.request(`${account}/uploads`, { ...options, method: 'POST', body: form })
    if (typeof upload?.id !== 'string' || !upload.id || upload.byteLength !== bytes.length || upload.sha256 !== sha256) {
      throw new UpstreamError('image upload could not be verified', { status: 502, code: 'image_upload_unverified' })
    }

    let job
    let submitted = false
    try {
      await this.#checkSendPermission(threadId, true, checkSwitches)
      signal.throwIfAborted()
      submitted = true
      job = await this.request(`${account}/sends`, {
        ...options, method: 'POST', headers: { 'Idempotency-Key': idempotencyKey },
        body: { threadId, kind: 'image', sourceId: upload.id, imageQuality: 'original' },
      })
    } catch (error) {
      // 提交前中止或服务明确拒绝时可清理暂存。提交结果不明时保留原任务所需的源。
      if (!submitted || error?.status >= 400 && error.status < 500) {
        await this.request(`${account}/uploads/${encodeURIComponent(upload.id)}`, {
          method: 'DELETE', redirect: 'error', timeoutMs: 1000,
        }).catch(() => {})
        throw error
      }
      return { state: 'needs_review' }
    }

    // 并发提交同键时上游可返回先前任务，单独清理此次未被引用的临时上传。
    const deduplicated = typeof job?.sourceId === 'string' && job.sourceId !== upload.id
    if (deduplicated) {
      // 同一幂等键由 Hub 按媒体摘要核验。原任务使用其他暂存 ID 时，按键复核再采用结果。
      try {
        const prior = await this.getSendByKey(idempotencyKey, options)
        if (prior?.id !== job.id || prior.sourceId !== job.sourceId ||
            !this.#matchesImageJob(prior, threadId)) return { state: 'needs_review' }
        job = prior
      } catch {
        return { state: 'needs_review' }
      }
      await this.request(`${account}/uploads/${encodeURIComponent(upload.id)}`, {
        ...options, method: 'DELETE', timeoutMs: 1000,
      }).catch(() => {})
    }
    return { ...await this.#imageReceipt(job, threadId, signal), deduplicated }
  }

  /** 暂存普通文件并提交原生文件发送任务；同一幂等键重试只读取既有任务和回执。 */
  async sendFile({ threadId, bytes, filename, contentType, sha256, idempotencyKey, timeoutMs, checkSwitches }) {
    const signal = AbortSignal.timeout(Math.max(1, timeoutMs))
    const account = `/v1/accounts/${encodeURIComponent(this.accountId)}`
    const options = { signal, redirect: 'error' }

    // 按包含文件摘要的幂等键恢复，已提交任务无需再次上传或提交。
    let existing
    try {
      existing = await this.getSendByKey(idempotencyKey, options)
    } catch (error) {
      if (error?.status !== 404) throw error
    }
    if (existing) return { ...await this.#imageReceipt(existing, threadId, signal), deduplicated: true }

    await this.#checkSendPermission(threadId, true, checkSwitches)
    const file = new Blob([bytes], { type: contentType || 'application/octet-stream' })
    const form = new FormData()
    form.set('file', file, filename || 'attachment.bin')
    const upload = await this.request(`${account}/uploads`, { ...options, method: 'POST', body: form })
    if (typeof upload?.id !== 'string' || !upload.id || upload.byteLength !== bytes.length || upload.sha256 !== sha256) {
      throw new UpstreamError('file upload could not be verified', { status: 502, code: 'file_upload_unverified' })
    }

    let job
    let submitted = false
    try {
      await this.#checkSendPermission(threadId, true, checkSwitches)
      signal.throwIfAborted()
      submitted = true
      job = await this.request(`${account}/sends`, {
        ...options, method: 'POST', headers: { 'Idempotency-Key': idempotencyKey },
        body: { threadId, kind: 'file', sourceId: upload.id },
      })
    } catch (error) {
      if (!submitted || error?.status >= 400 && error.status < 500) {
        await this.request(`${account}/uploads/${encodeURIComponent(upload.id)}`, {
          method: 'DELETE', redirect: 'error', timeoutMs: 1000,
        }).catch(() => {})
        throw error
      }
      return { state: 'needs_review' }
    }

    const deduplicated = typeof job?.sourceId === 'string' && job.sourceId !== upload.id
    if (deduplicated) {
      try {
        const prior = await this.getSendByKey(idempotencyKey, options)
        if (prior?.id !== job.id || prior.sourceId !== job.sourceId ||
            !this.#matchesImageJob(prior, threadId)) return { state: 'needs_review' }
        job = prior
      } catch {
        return { state: 'needs_review' }
      }
      await this.request(`${account}/uploads/${encodeURIComponent(upload.id)}`, {
        ...options, method: 'DELETE', timeoutMs: 1000,
      }).catch(() => {})
    }
    return { ...await this.#imageReceipt(job, threadId, signal), deduplicated }
  }

  /** 媒体任务身份必须绑定当前微信账号、会话和已暂存的源。 */
  #matchesImageJob(job, threadId) {
    return typeof job?.id === 'string' && Boolean(job.id) &&
      typeof job.sourceId === 'string' && Boolean(job.sourceId) &&
      job.accountId === this.accountId && job.threadId === threadId && job.kind === 'send'
  }

  /** 核对任务归属及原生消息标识。提交后无法确认的状态始终进入人工核对。 */
  async #imageReceipt(initial, threadId, signal) {
    if (!this.#matchesImageJob(initial, threadId)) return { state: 'needs_review' }
    const { id, sourceId } = initial
    let job = initial
    while (this.#matchesImageJob(job, threadId) && job.id === id && job.sourceId === sourceId) {
      if (job.state === 'accepted') {
        const localMessageId = Array.isArray(job.result?.messageIds) && job.result.messageIds.length === 1 &&
          job.result.profileProjection !== 'unknown' ? job.result.messageIds[0] : ''
        const serverId = typeof job.serverMessageId === 'string' && /^[1-9]\d{0,19}$/.test(job.serverMessageId)
          ? job.serverMessageId : ''
        const localId = typeof localMessageId === 'string' && /^[^\s\p{Cc}]{1,256}$/u.test(localMessageId)
          ? localMessageId : ''
        if (serverId || localId) {
          return { id, state: 'accepted', accountId: this.accountId, destination: threadId,
            serverId, localMessageId: localId }
        }
      } else if (['failed', 'cancelled', 'expired', 'unsupported'].includes(job.state)) {
        return { id, state: job.state }
      } else if (!['queued', 'running'].includes(job.state)) {
        break
      }
      if (signal.aborted) break
      await new Promise(resolve => setTimeout(resolve, 250))
      if (signal.aborted) break
      try {
        job = await this.mediaJob(id, { signal })
      } catch {
        break
      }
    }
    return { id, state: 'needs_review' }
  }

  async getSend(sendId) {
    return this.request(`/v1/accounts/${encodeURIComponent(this.accountId)}/sends/${encodeURIComponent(sendId)}`)
  }

  /** 按当前账号及幂等键读取原生文本回执或媒体任务。 */
  async getSendByKey(key, options) {
    return this.request(
      `/v1/accounts/${encodeURIComponent(this.accountId)}/sends/by-idempotency-key${buildQuery({ key })}`,
      options,
    )
  }

  async listContacts({ search = '', cursor = null, limit = 200 } = {}) {
    return this.request(
      `/v1/accounts/${encodeURIComponent(this.accountId)}/contacts${buildQuery({ search, cursor, limit })}`,
    )
  }

  /** 按精确微信标识读取守护进程已保存的联系人资料。 */
  async getContact(contactId, { signal, redirect } = {}) {
    const path = `/v1/accounts/${encodeURIComponent(this.accountId)}/contacts/${encodeURIComponent(contactId)}`
    return this.request(path, { signal, redirect })
  }

  /** 请求上游拉取并保存一个联系人，返回用于核对结果的操作记录。 */
  async startContactRefresh(contactId, { signal } = {}) {
    const path = `/v1/accounts/${encodeURIComponent(this.accountId)}/contacts/${encodeURIComponent(contactId)}/refresh`
    return this.request(path, { method: 'POST', body: {}, signal })
  }

  /** 在当前账号下查询操作，避免用另一个账号的结果覆盖本机目录。 */
  async getOperation(operationId, { signal } = {}) {
    const path = `/v1/accounts/${encodeURIComponent(this.accountId)}/operations/${encodeURIComponent(operationId)}`
    return this.request(path, { signal })
  }

  /** 好友操作与读取均使用当前账号，拒绝重定向，避免发送私有申请资料到其他服务。 */
  friendAccountRequest(path = '', options = {}) {
    return this.accountRequest(path, options)
  }

  /** 读取 Hub 身份以绑定好友操作的授权范围，重启相同 Hub 时可继续核对回执。 */
  friendBackendStatus() {
    return this.request('/v1/status', { redirect: 'error' })
  }

  /** 搜索单个微信号并取得上游限定账号与会话的短期收件人引用。 */
  searchFriendRecipient(query) {
    return this.friendAccountRequest('/search/contacts', { method: 'POST', body: { query } })
  }

  /** 列出收到的申请及其可操作标记，页面继续使用同一账号的游标。 */
  listIncomingFriendRequests(cursor) {
    return this.friendAccountRequest(`/contact-requests${buildQuery({ direction: 'incoming', cursor, limit: 30 })}`)
  }

  /** 获取单个申请的当前版本，供操作者确认精确申请。 */
  getFriendRequest(id) {
    return this.friendAccountRequest(`/contact-requests/${encodeURIComponent(id)}`)
  }

  /** 原生 Hub 使用幂等键查既有操作，这条读取也由上游校验账号 admin 权限。 */
  getFriendOperationByKey(key) {
    return this.friendAccountRequest(`/contact-mutations/by-idempotency-key${buildQuery({ key })}`)
  }

  /** 提交好友申请并返回 Hub 操作记录，调用方独立核对真实结果。 */
  sendFriendRequest(recipientRef, message, key) {
    return this.friendAccountRequest('/contact-requests', {
      method: 'POST', body: { recipientRef, message }, headers: { 'Idempotency-Key': key },
    })
  }

  /** 通过一个已确认版本的收到申请，版本冲突由 Hub 在写入前拦截。 */
  acceptFriendRequest(id, expectedVersion, key) {
    return this.friendAccountRequest(`/contact-requests/${encodeURIComponent(id)}/accept`, {
      method: 'POST', body: { expectedVersion }, headers: { 'Idempotency-Key': key },
    })
  }

  /** 读取原生群目录的一页，允许控制台将列表和成员状态核对限制在同一时限内。 */
  async listGroups({ search = '', cursor = null, limit = 200 } = {}, { signal } = {}) {
    return this.request(
      `/v1/accounts/${encodeURIComponent(this.accountId)}/groups${buildQuery({ search, cursor, limit })}`,
      { signal },
    )
  }

  /** 只读取当前账号中该群的保存详情，以核对账号是否仍在群内。 */
  async getGroup(groupId, { signal } = {}) {
    const path = `/v1/accounts/${encodeURIComponent(this.accountId)}/groups/${encodeURIComponent(groupId)}`
    return this.request(path, { signal })
  }

  /** 分页读取指定群的已保存成员，不刷新目录或产生微信群操作。 */
  listGroupMembers(groupId, cursor) {
    const path = `/groups/${encodeURIComponent(groupId)}/members`
    return this.friendAccountRequest(`${path}${buildQuery({ cursor, limit: 30 })}`)
  }

  /** 只读指定群中一个精确成员的保存资料，不主动同步群通讯录。 */
  async getGroupMember(groupId, username, { signal, redirect } = {}) {
    const path = `/v1/accounts/${encodeURIComponent(this.accountId)}/groups/${encodeURIComponent(groupId)}/members/${encodeURIComponent(username)}`
    return this.request(path, { signal, redirect })
  }

  async listThreads({ search = '', kind = '', cursor = null, limit = 200 } = {}) {
    return this.request(
      `/v1/accounts/${encodeURIComponent(this.accountId)}/threads${buildQuery({ search, kind, cursor, limit })}`,
    )
  }

  /** 读取当前账号下一个已保存会话的摘要，不触发微信同步。 */
  async getThread(threadId, { signal } = {}) {
    return this.request(`/v1/accounts/${encodeURIComponent(this.accountId)}/threads/${encodeURIComponent(threadId)}`, { signal })
  }

  /** 按精确会话获取本机已保存的一页历史；上游不透明游标须沿用原会话。 */
  async listThreadMessages(threadId, { cursor = null, limit = 40, signal } = {}) {
    const path = `/v1/accounts/${encodeURIComponent(this.accountId)}/threads/${encodeURIComponent(threadId)}/messages`
    return this.request(`${path}${buildQuery({ cursor, limit })}`, { signal })
  }

  /** 向 1:1 个人私聊发送或清除“对方正在输入…”状态；非私聊直接跳过，不发上游请求。 */
  async setThreadTyping({ threadId, active = true, mode = 'typing', timeoutMs = 2_000, signal = null } = {}) {
    if (!this.accountId || !isDirectContactId(threadId)) {
      return { delivered: false, status: 'unsupported_thread' }
    }
    const normalizedMode = mode === 'recording' ? 'recording' : 'typing'
    const body = active ? { active: true, mode: normalizedMode } : { active: false }
    return this.request(
      `/v1/accounts/${encodeURIComponent(this.accountId)}/threads/${encodeURIComponent(threadId)}/typing`,
      { method: 'PUT', body, timeoutMs, signal },
    )
  }

  /** 轮询外发状态直到终态；needs_review 必须交人工确认，不能自动重发。 */
  async waitForSend(sendId, { timeoutMs = 60_000, intervalMs = 1_000, signal = null } = {}) {
    const deadline = Date.now() + timeoutMs
    let last = null
    while (Date.now() < deadline) {
      if (signal?.aborted) throw new Error('send wait aborted')
      last = await this.getSend(sendId)
      const state = String(last?.state || '')
      if (['accepted', 'failed', 'needs_review', 'cancelled'].includes(state)) return last
      await new Promise((resolve) => setTimeout(resolve, intervalMs))
    }
    return last
  }
}
