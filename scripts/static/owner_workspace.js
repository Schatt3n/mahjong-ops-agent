// 老板工作台仅加载运营投影和微信通道状态。调试数据由独立开发者页面按需读取。
let stateRefreshGeneration = 0;
let selectedWechatRecipient = null;
let wechatSearchTimer = null;
let wechatSearchRequest = null;
let wechatRecipientRefreshBusy = false;
let wechatSendBusy = false;
let wechatChannelState = {};
let wechatChannelRevision = 0;
let wechatSwitchBusy = false;
const pendingWechatSends = new Map();
const wechatDrafts = new Map(), wechatSendReceipts = new Map();
const wechatAttachmentDrafts = new Map();
let wechatStickerRequest = null;
// 与手动发送接口保持一致，限制的是编码前的图片/文件字节数。
const wechatImageMaxBytes = 5 * 1024 * 1024;
const wechatFileMaxBytes = 20 * 1024 * 1024;
const wechatImageTypes = new Set(['image/png','image/jpeg']);
let unboundWechatDraft = '';
let recentWechatRequest = null, recentWechatSignature = null;
let wechatHistoryRequest = null, wechatHistoryItems = [], wechatHistoryCursor = null, wechatHistoryExpanded = false;
let wechatMediaRequest = null, wechatMediaObjectUrl = null;
const wechatQuoteDrafts = new Map();
let handoffRefreshGeneration = 0, handoffSignature = '';
const pendingHandoffClaims = new Set();
const wechatFriends = {scope:'', send:false, accept:false, sendEnabled:false, gateRevision:0, busy:false,
  search:null, detail:null, cursor:null, receipt:undefined};
const wechatFriendReceiptKey = 'mahjong.owner.wechat-friend-receipt';
let wechatFriendDraftSource = null, wechatFriendDraftRows = [], wechatFriendDraftRevision = 0;
let wechatFriendDraftListBusy = false;
let wechatGroupMemberRoom = null, wechatGroupMemberRoster = null;
const pendingWechatFriendDraftActions = new Set();
const wechatFriendDraftStates = {
  awaiting_confirmation:'待确认', submitting:'正在提交', pending:'微信正在处理',
  failed:'发送失败', unknown:'结果待核对', succeeded:'好友申请已发出', expired:'草稿已过期',
};
const recoverableWechatFriendDraftStates = new Set(['submitting','pending','unknown']);

function wechatRecipientKey(recipient){
  return recipient ? JSON.stringify([recipient.kind,recipient.id,recipient.agent_wechat_account,recipient.agent_wechat_revision]) : '';
}
function formatWechatTime(value){
  const date = new Date(value || '');
  if(!Number.isFinite(date.getTime())) return '';
  const time = date.toLocaleTimeString('zh-CN',{hour:'2-digit',minute:'2-digit'});
  return localDateKey(date) === localDateKey(new Date()) ? time : `${date.toLocaleDateString('zh-CN')} ${time}`;
}

// 只显示后端投影的活跃会话。轮询结果不变时保留列表焦点和滚动位置。
async function loadWechatConversations({quiet = false} = {}){
  if(recentWechatRequest) return;
  const request = new AbortController();
  recentWechatRequest = request;
  if(!quiet) wechatListStatus.textContent = '正在读取最近会话。';
  try{
    const res = await fetch('/api/wechat/conversations',{cache:'no-store',signal:request.signal});
    const data = await res.json();
    if(res.status === 401 || res.status === 403){
      recentWechatSignature = null;
      wechatConversationList.replaceChildren();
    }
    if(!res.ok || data.ok !== true || !Array.isArray(data.items)) throw new Error(wechatError(data,res.status));
    const signature = JSON.stringify(data.items);
    if(signature !== recentWechatSignature){
      recentWechatSignature = signature;
      wechatConversationList.replaceChildren();
      for(const row of data.items){
        const item = document.createElement('li');
        const button = document.createElement('button');
        button.type = 'button';
        button.dataset.key = wechatRecipientKey(row);
        button.textContent = row.displayName || row.id;
        const details = document.createElement('span');
        details.textContent = [row.kind === 'group' ? '群聊' : '私聊',formatWechatTime(row.last_at),
          row.pending_tasks > 0 ? `${row.pending_tasks} 项待处理` : '',row.displayName !== row.id && row.id]
          .filter(Boolean).join(' · ');
        button.append(details);
        button.onclick = () => selectWechatRecipient(row,{focusComposer:false});
        item.append(button);
        wechatConversationList.append(item);
      }
      syncWechatConversationSelection();
    }
    wechatListStatus.textContent = data.partial === true ? '部分会话暂时无法读取，正在重试。'
      : data.items.length ? '' : '近两小时暂无活动会话，也没有会话待处理。';
  }catch{
    wechatListStatus.textContent = '暂时无法读取最近会话，请稍后刷新。';
  }finally{
    recentWechatRequest = null;
  }
}
function syncWechatConversationSelection(){
  const key = wechatRecipientKey(selectedWechatRecipient);
  for(const button of wechatConversationList.querySelectorAll('button')){
    button.setAttribute('aria-pressed',String(button.dataset.key === key));
  }
}
function clearWechatHistory(){
  wechatHistoryRequest?.abort();
  wechatHistoryRequest = null;
  wechatHistoryItems = [];
  wechatHistoryCursor = null;
  wechatHistoryExpanded = false;
  wechatHistoryList.replaceChildren();
  wechatHistoryTitle.textContent = '聊天记录';
  wechatHistoryRefresh.hidden = true;
  wechatHistoryOlder.hidden = true;
  wechatHistoryStatus.textContent = '选择会话后查看聊天记录。';
  clearWechatFriendDraftSource();
  setWechatGroupMemberRoom();
}

// 只有服务端核实的群消息作者才能作为精确私聊目标，旧消息按钮随当前群聊失效。
function addWechatPrivateAction(info,row,message,conversation){
  const recipient = message.direct_recipient;
  if(conversation?.kind !== 'group' || message.direction !== 'inbound' || message.author !== 'contact'
      || recipient?.kind !== 'direct' || typeof recipient.id !== 'string' || !recipient.id.trim()) return;
  const groupKey = wechatRecipientKey(conversation);
  const name = recipient.displayName || recipient.id;
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'secondary wechat-private-action';
  button.textContent = '私聊';
  button.setAttribute('aria-label',`私聊 ${name}（${recipient.id}）`);
  button.onclick = () => {
    if(row.parentNode !== wechatHistoryList || wechatRecipientKey(selectedWechatRecipient) !== groupKey) return;
    selectWechatRecipient({id:recipient.id,kind:'direct',displayName:name});
  };
  info.append(button);
}

// 草稿只能从工作台已授权且当前显示的那条群消息开始。已有可私聊好友沿用原入口。
function addWechatFriendDraftAction(info,row,message,conversation){
  if(conversation?.kind !== 'group' || message.direction !== 'inbound' || message.author !== 'contact' ||
      message.direct_recipient || message.friend_draft_available !== true) return;
  const groupKey = wechatRecipientKey(conversation);
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'secondary wechat-private-action';
  button.textContent = '拟好友申请';
  if(message.speaker) button.setAttribute('aria-label',`为${message.speaker}拟好友申请`);
  button.onclick = () => {
    if(row.parentNode !== wechatHistoryList || wechatRecipientKey(selectedWechatRecipient) !== groupKey) return;
    openWechatFriendDraftComposer({groupKey,room_id:conversation.id,message_id:message.id},
      message.speaker ? `群消息发送者：${message.speaker}` : '群消息发送者');
  };
  info.append(button);
}
function wechatMediaUrl(conversation, message, variant){
  const params = new URLSearchParams({
    thread_id:conversation.id,kind:conversation.kind,message_id:message.id,variant,
  });
  return `/api/wechat/media?${params}`;
}
function wechatMediaVideoElement(){
  if(typeof wechatMediaVideo !== 'undefined') return wechatMediaVideo;
  return typeof document?.getElementById === 'function' ? document.getElementById('wechatMediaVideo') : null;
}
function clearWechatMedia(){
  wechatMediaRequest?.abort();
  wechatMediaRequest = null;
  wechatMediaImage.hidden = true;
  wechatMediaImage.onerror = null;
  wechatMediaImage.removeAttribute('src');
  const videoEl = wechatMediaVideoElement();
  if(videoEl){
    try { videoEl.pause(); } catch {}
    videoEl.hidden = true;
    videoEl.onerror = null;
    videoEl.removeAttribute('src');
    if(typeof videoEl.load === 'function') videoEl.load();
  }
  wechatMediaDownload.hidden = true;
  wechatMediaDownload.removeAttribute('href');
  if(wechatMediaObjectUrl) URL.revokeObjectURL(wechatMediaObjectUrl);
  wechatMediaObjectUrl = null;
}

// 预览复用现有图片地址。关闭弹窗只清理弹窗引用，草稿图片由输入框管理。
function showWechatImagePreview(src,title){
  clearWechatMedia();
  wechatMediaTitle.textContent = title;
  wechatMediaStatus.textContent = '';
  wechatMediaImage.alt = title;
  wechatMediaImage.onerror = () => {
    wechatMediaImage.hidden = true;
    wechatMediaStatus.textContent = '图片暂时无法预览。';
  };
  wechatMediaImage.src = src;
  wechatMediaImage.hidden = false;
  if(!wechatMediaViewer.open) wechatMediaViewer.showModal();
}

async function openWechatMedia(conversation,message,label){
  clearWechatMedia();
  const request = new AbortController();
  wechatMediaRequest = request;
  wechatMediaTitle.textContent = label + '原件';
  wechatMediaStatus.textContent = '正在加载原件…';
  if(!wechatMediaViewer.open) wechatMediaViewer.showModal();
  try {
    const response = await fetch(wechatMediaUrl(conversation,message,'original'),{cache:'no-store',signal:request.signal});
    if(!response.ok){
      const data = await response.json().catch(() => ({}));
      if(wechatMediaRequest !== request) return;
      wechatMediaStatus.textContent = data.reason === 'sticker_source_not_allowed' ? '这条表情包的来源暂不支持。'
        : response.status === 404 || response.status === 410 ? '原件暂不可用，可能已过期或撤回。'
        : '读取原件失败，请稍后重试。';
      return;
    }
    const blob = await response.blob();
    if(wechatMediaRequest !== request) return;
    const extensions = {'image/png':'png','image/jpeg':'jpg','image/gif':'gif','image/webp':'webp',
      'image/x-wxgf':'wxgf','application/octet-stream':'bin',
      'video/mp4':'mp4','video/quicktime':'mov','video/webm':'webm'};
    const extension = extensions[blob.type];
    const isVideo = blob.type.startsWith('video/');
    const mediaVariant = response.headers.get('X-Mahjong-Media-Variant');
    const validVariant = isVideo ? ['original','normal','standard'].includes(mediaVariant) : mediaVariant === 'original';
    if(!extension || !validVariant){
      wechatMediaStatus.textContent = '微信没有提供可验证的原件。';
      return;
    }
    wechatMediaObjectUrl = URL.createObjectURL(blob);
    wechatMediaDownload.href = wechatMediaObjectUrl;
    wechatMediaDownload.download = `wechat-original.${extension}`;
    wechatMediaDownload.hidden = false;
    if(isVideo){
      const videoEl = wechatMediaVideoElement();
      if(videoEl){
        wechatMediaStatus.textContent = '';
        videoEl.onerror = () => {
          if(wechatMediaRequest !== request) return;
          videoEl.hidden = true;
          wechatMediaStatus.textContent = '浏览器无法直接播放此视频，可以下载查看。';
        };
        videoEl.src = wechatMediaObjectUrl;
        videoEl.hidden = false;
      }else{
        wechatMediaStatus.textContent = '视频已就绪，可点击下载查看。';
      }
    }else if(!['wxgf','bin'].includes(extension)){
      wechatMediaStatus.textContent = '';
      wechatMediaImage.alt = label + '原件';
      wechatMediaImage.onerror = () => {
        if(wechatMediaRequest !== request) return;
        wechatMediaImage.hidden = true;
        wechatMediaStatus.textContent = '浏览器无法显示此原件，可以下载查看。';
      };
      wechatMediaImage.src = wechatMediaObjectUrl;
      wechatMediaImage.hidden = false;
    }else{
      wechatMediaStatus.textContent = '微信原格式，可下载查看。';
    }
  }catch(error){
    if(wechatMediaRequest === request) wechatMediaStatus.textContent = '读取原件失败，请稍后重试。';
  }
}
wechatMediaViewer.addEventListener('close',() => {
  if(!wechatMediaViewer.open) clearWechatMedia();
});

// 点击缩略图时图片直接放大预览，视频直接打开原件播放与下载。查看原件按钮单独请求原始文件。
function renderWechatMedia(conversation,message){
  const kind = message.media?.kind;
  const label = {image:'图片',sticker:'表情包',video:'视频'}[kind];
  if(!conversation || !label) return null;
  const attachment = document.createElement('div');
  attachment.className = 'wechat-attachment';
  const preview = document.createElement('button');
  preview.type = 'button';
  preview.className = 'wechat-attachment-preview';
  preview.setAttribute('aria-label',kind === 'video' ? '播放视频' : `查看${label}预览`);
  preview.setAttribute('aria-haspopup','dialog');
  const image = document.createElement('img');
  image.loading = 'lazy';
  image.alt = '';
  image.onerror = () => { preview.hidden = true; };
  image.src = wechatMediaUrl(conversation,message,'preview');
  preview.onclick = () => kind === 'video'
    ? openWechatMedia(conversation,message,label)
    : showWechatImagePreview(image.src,label + '预览');
  preview.append(image);
  const open = document.createElement('button');
  open.type = 'button';
  open.className = 'secondary';
  open.textContent = kind === 'video' ? '播放 / 下载视频' : '查看原件';
  open.onclick = () => openWechatMedia(conversation,message,label);
  attachment.append(preview,open);
  const vision = message.media.vision;
  if(vision?.description || vision?.visible_text){
    const note = document.createElement('p');
    note.className = 'wechat-visual-note';
    note.textContent = ['Agent 识别',vision.description,vision.visible_text].filter(Boolean).join('\n');
    attachment.append(note);
  }
  return attachment;
}
function wechatQuoteElements(){
  const box = typeof wechatQuoteDraft !== 'undefined' ? wechatQuoteDraft
    : (typeof document?.getElementById === 'function' ? document.getElementById('wechatQuoteDraft') : null);
  const text = typeof wechatQuoteDraftText !== 'undefined' ? wechatQuoteDraftText
    : (typeof document?.getElementById === 'function' ? document.getElementById('wechatQuoteDraftText') : null);
  return {box, text};
}
function renderWechatQuoteDraft(){
  const {box, text} = wechatQuoteElements();
  if(!box || !text) return;
  const key = wechatRecipientKey(selectedWechatRecipient);
  const draft = key ? wechatQuoteDrafts.get(key) : null;
  if(!draft){
    box.hidden = true;
    text.textContent = '';
    return;
  }
  text.textContent = `引用 ${draft.preview}`;
  box.hidden = false;
}
function clearWechatQuoteDraft(targetKey){
  const key = targetKey || wechatRecipientKey(selectedWechatRecipient);
  if(key) wechatQuoteDrafts.delete(key);
  renderWechatQuoteDraft();
}
function selectWechatQuote(conversation, message){
  const key = wechatRecipientKey(conversation);
  if(!key || !message?.quote_ref?.message_id || !message?.quote_ref?.server_id) return;
  const author = {agent:'Agent',owner:'老板',outbound:'我'}[message.author];
  const sender = author || message.speaker || '对方';
  const snippet = String(message.text || '').replace(/\s+/g,' ').trim().slice(0,80) || '[消息]';
  wechatQuoteDrafts.set(key, {
    quote_ref: {message_id: message.quote_ref.message_id, server_id: message.quote_ref.server_id},
    preview: `${sender}：${snippet}`,
  });
  renderWechatQuoteDraft();
  if(typeof wechatText?.focus === 'function') wechatText.focus();
}
function addWechatQuoteAction(info, message, conversation){
  if(!conversation || !message?.quote_ref?.message_id || !message?.quote_ref?.server_id) return;
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'secondary wechat-private-action';
  button.textContent = '引用';
  button.onclick = () => selectWechatQuote(conversation, message);
  info.append(button);
}
function renderWechatQuoteBlock(message){
  const q = message?.quote;
  if(!q || !q.text) return null;
  const block = document.createElement('blockquote');
  block.className = 'wechat-quote-block';
  block.textContent = q.sender ? `引用 ${q.sender}：${q.text}` : `引用：${q.text}`;
  return block;
}
// 转发明细只在老板的当前消息气泡中展开，标题、署名和正文均作为文本节点。
function renderWechatChatHistory(history){
  if(!Array.isArray(history?.items)) return null;
  const details = document.createElement('details');
  details.className = 'wechat-forwarded';
  const summary = document.createElement('summary');
  const title = history.title || '聊天记录';
  const count = history.truncated ? `已获取 ${history.total} 条` : `${history.total} 条`;
  summary.textContent = history.total ? `${title}（${count}）` : title;
  details.append(summary);
  for(const entry of history.items){
    const line = document.createElement('p');
    const meta = document.createElement('small');
    meta.textContent = [entry.sender,entry.at].filter(Boolean).join(' · ');
    const content = document.createElement('span');
    content.textContent = entry.text;
    line.append(meta,content);
    details.append(line);
  }
  if(!history.items.length || history.total > history.items.length){
    const note = document.createElement('small');
    note.textContent = history.items.length ? `仅展示前 ${history.items.length} 条` : (history.summary || '暂无可读明细');
    details.append(note);
  }
  if(history.truncated){
    const note = document.createElement('small');
    note.textContent = '微信仅提供了部分记录。';
    details.append(note);
  }
  return details;
}
// 轮询更新消息时保留已打开的转发卡片，切换会话后由当前列表重新确定。
function renderWechatHistory(items, older){
  const conversation = selectedWechatRecipient;
  const height = wechatHistoryWrap.scrollHeight;
  const offset = wechatHistoryWrap.scrollTop;
  const atBottom = height - offset - wechatHistoryWrap.clientHeight < 48;
  const hadMessages = wechatHistoryList.childElementCount > 0;
  const openCards = new Set(Array.from(wechatHistoryList.children)
    .filter(row => row.querySelector?.('details[open]')).map(row => row.dataset.messageId));
  wechatHistoryList.replaceChildren();
  for(const message of items){
    const row = document.createElement('li');
    row.dataset.direction = message.direction;
    const info = document.createElement('span');
    const author = {agent:'Agent',owner:'老板',outbound:'微信外发'}[message.author];
    info.className = 'wechat-message-meta';
    info.textContent = [author || message.speaker || '对方',formatWechatTime(message.at)].filter(Boolean).join(' · ');
    addWechatPrivateAction(info,row,message,conversation);
    addWechatFriendDraftAction(info,row,message,conversation);
    addWechatQuoteAction(info,message,conversation);
    const body = document.createElement('div');
    body.className = 'wechat-message-body';
    const card = renderWechatChatHistory(message.chat_history);
    if(card){
      row.dataset.messageId = message.id;
      card.open = openCards.has(message.id);
      body.append(card);
    }else{
      body.textContent = message.text;
    }
    const attachment = renderWechatMedia(conversation,message);
    if(attachment) body.append(attachment);
    const quoteBlock = renderWechatQuoteBlock(message);
    if(quoteBlock) row.append(info,quoteBlock,body);
    else row.append(info,body);
    wechatHistoryList.append(row);
  }
  if(older) wechatHistoryWrap.scrollTop = offset + wechatHistoryWrap.scrollHeight - height;
  else if(atBottom || !hadMessages) wechatHistoryWrap.scrollTop = wechatHistoryWrap.scrollHeight;
}

// 按精确会话和请求核对回执。翻页时保留此前消息，自动刷新只更新未翻页的最新窗口。
async function loadWechatConversation({older = false,quiet = false} = {}){
  const recipient = selectedWechatRecipient;
  const cursor = older ? wechatHistoryCursor : null;
  if(!recipient || (older && !cursor) || (quiet && wechatHistoryExpanded)) return;
  if(wechatHistoryRequest && (quiet || older)) return;
  wechatHistoryRequest?.abort();
  const request = new AbortController();
  wechatHistoryRequest = request;
  const sameRequest = () => wechatHistoryRequest === request && wechatRecipientKey(selectedWechatRecipient) === wechatRecipientKey(recipient);
  wechatHistoryOlder.disabled = true;
  if(!quiet) wechatHistoryStatus.textContent = '正在读取聊天记录。';
  const params = new URLSearchParams({thread_id:recipient.id,kind:recipient.kind,limit:'40'});
  if(cursor) params.set('cursor',cursor);
  try{
    const res = await fetch(`/api/wechat/conversation?${params}`,{cache:'no-store',signal:request.signal});
    const data = await res.json();
    if(!sameRequest()) return;
    if(!res.ok && [401,403,404].includes(res.status)){
      wechatHistoryItems = [];
      wechatHistoryCursor = null;
      wechatHistoryExpanded = false;
      wechatHistoryList.replaceChildren();
      clearWechatFriendDraftSource();
      setWechatGroupMemberRoom();
      wechatHistoryOlder.hidden = true;
      wechatHistoryStatus.textContent = '当前没有可查看的聊天记录。';
      return;
    }
    if(!res.ok || data.ok !== true || data.id !== recipient.id || data.kind !== recipient.kind || !Array.isArray(data.items)){
      throw new Error(wechatError(data,res.status));
    }
    const unique = new Map((older ? [...data.items,...wechatHistoryItems] : data.items).map(item => [item.id,item]));
    const items = [...unique.values()].sort((a,b) => Date.parse(a.at) - Date.parse(b.at));
    if(JSON.stringify(items) !== JSON.stringify(wechatHistoryItems)) renderWechatHistory(items,older);
    wechatHistoryItems = items;
    setWechatGroupMemberRoom(recipient);
    if(wechatFriendDraftSource && !currentWechatFriendDraftSource(wechatFriendDraftSource)) clearWechatFriendDraftSource();
    wechatHistoryExpanded = older;
    wechatHistoryCursor = data.nextCursor || null;
    wechatHistoryOlder.hidden = !wechatHistoryCursor;
    wechatHistoryStatus.textContent = items.length ? '' : '暂无已记录的聊天消息。';
  }catch{
    if(sameRequest()) wechatHistoryStatus.textContent = '暂时无法读取聊天记录，请稍后刷新。';
  }finally{
    if(sameRequest()){
      wechatHistoryRequest = null;
      wechatHistoryOlder.disabled = false;
    }
  }
}

// 草稿和发送回执按会话保留。开发者交接的未绑定草稿只在人工择人后进入会话编辑框。
function switchWechatRecipient(recipient){
  const before = wechatRecipientKey(selectedWechatRecipient);
  const after = wechatRecipientKey(recipient);
  selectedWechatRecipient = recipient;
  if(before === after) return false;
  if(before){
    if(wechatText.value) wechatDrafts.set(before,wechatText.value);
    else wechatDrafts.delete(before);
  }else{
    unboundWechatDraft = wechatText.value;
  }
  if(after && wechatDrafts.has(after)) wechatText.value = wechatDrafts.get(after);
  else{
    wechatText.value = unboundWechatDraft;
    if(after) unboundWechatDraft = '';
  }
  wechatSendOutput.textContent = wechatSendReceipts.get(after) || '';
  wechatImageDraftStatus.textContent = '';
  closeWechatStickers();
  renderWechatImageDraft();
  clearWechatHistory();
  syncWechatConversationSelection();
  return true;
}

function setWechatSendReceipt(key,feedback){
  wechatSendReceipts.set(key,feedback);
  if(wechatRecipientKey(selectedWechatRecipient) === key) wechatSendOutput.textContent = feedback;
}

function createMessageId(){
  if(globalThis.crypto && typeof globalThis.crypto.randomUUID === 'function'){
    return `web_${globalThis.crypto.randomUUID()}`;
  }
  return `web_${Date.now()}_${Math.random().toString(16).slice(2)}`;
}
// 定期刷新只加载运营所需字段，迟到的响应不会覆盖较新的汇总和列表。
async function loadState(){
  void loadAgentHandoffs();
  const generation = ++stateRefreshGeneration;
  const status = document.getElementById('stateSummaryStatus');
  try{
    const res = await fetch('/api/state?view=console', {cache:'no-store'});
    if(!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    if(generation !== stateRefreshGeneration) return true;
    renderInviteDrafts(data.invite_drafts);
    renderGameSchedule(data.active_game_schedule);
    for(const count of document.querySelectorAll('[data-state-count]')){
      const key = count.dataset.stateCount;
      count.textContent = key === 'open_seats'
        ? data.active_game_schedule.reduce((total, game) => total + Number(game.seat_summary?.remaining_seats || 0), 0)
        : data.summary[key];
    }
    liveStatus.textContent = '更新于 ' + new Date().toLocaleTimeString('zh-CN');
    status.hidden = true;
    return true;
  }catch(error){
    if(generation !== stateRefreshGeneration) return true;
    status.textContent = `状态刷新失败（${error.message}）`;
    status.hidden = false;
    return false;
  }
}

// 只展示当前已落库的待办。网络失败保留提示，过期列表不能接手新版本。
async function loadAgentHandoffs(){
  const generation = ++handoffRefreshGeneration;
  try{
    const response = await fetch('/api/agent-handoffs',{cache:'no-store'});
    const data = await response.json();
    if(generation !== handoffRefreshGeneration) return;
    if(!response.ok || data.ok !== true || !Array.isArray(data.items)) throw new Error('handoff_unavailable');
    const signature = JSON.stringify(data.items);
    if(handoffSignature !== signature){
      handoffSignature = signature;
      agentHandoffItems.replaceChildren(...data.items.map(renderAgentHandoff));
    }
    agentHandoffStatus.textContent = data.items.length ? '' : '暂无待接手会话。';
  }catch{
    if(generation !== handoffRefreshGeneration) return;
    handoffSignature = '';
    agentHandoffItems.replaceChildren();
    agentHandoffStatus.textContent = '暂时无法读取待办。';
  }
}
function renderAgentHandoff(item){
  const entry = document.createElement('article');
  entry.className = 'draft-item';
  const detail = document.createElement('div');
  detail.className = 'draft-meta';
  // 群待办和同一人的私聊可同时存在，店家要先定位原会话再接手。
  detail.textContent = [item.room ? `群聊 ${item.room}` : '',item.customer,formatWechatTime(item.updated_at),
    item.retrying ? '系统仍在处理' : '等待接手', item.wait_delivered ? '客户已收到稍等' : '']
    .filter(Boolean).join(' · ');
  const request = document.createElement('p');
  request.className = 'draft-text';
  request.textContent = item.request || '请查看原会话。';
  const actions = document.createElement('div');
  actions.className = 'handoff-actions';
  const claim = document.createElement('button');
  claim.type = 'button';
  claim.textContent = item.kind === 'table_departure_follow_up'
    ? (item.outreach_blocked ? '标记已阅' : '接手退群跟进')
    : '接手并暂停自动处理';
  claim.disabled = pendingHandoffClaims.has(item.run_id);
  claim.onclick = () => claimAgentHandoff(item,claim);
  const trace = document.createElement('a');
  trace.href = '/api/traces?trace_id=' + encodeURIComponent(item.trace_id);
  trace.textContent = '查看处理记录';
  trace.target = '_blank';
  trace.rel = 'noopener noreferrer';
  actions.append(claim);
  if(item.trace_id) actions.append(trace);
  entry.append(detail,request,actions);
  return entry;
}
async function claimAgentHandoff(item,button){
  if(pendingHandoffClaims.has(item.run_id)) return;
  pendingHandoffClaims.add(item.run_id);
  button.disabled = true;
  try{
    const response = await fetch('/api/agent-handoffs/claim',{
      method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({run_id:item.run_id,run_version:item.run_version})
    });
    if(!response.ok && response.status !== 409) throw new Error('handoff_unavailable');
    await loadAgentHandoffs();
    agentHandoffStatus.textContent = response.ok
      ? (item.outreach_blocked ? '已阅退群记录。' : item.kind === 'table_departure_follow_up'
        ? '已接手退群跟进。' : '已接手。请在微信原会话继续回复。')
      : '此待办已更新，请查看最新列表。';
  }catch{
    agentHandoffStatus.textContent = '暂时无法接手，请重试。';
  }finally{
    pendingHandoffClaims.delete(item.run_id);
    button.disabled = false;
  }
}
function localDateKey(date){
  const y=date.getFullYear(); const m=String(date.getMonth()+1).padStart(2,'0'); const d=String(date.getDate()).padStart(2,'0');
  return `${y}-${m}-${d}`;
}
function scheduleDateLabel(key){
  const today=new Date(); const tomorrow=new Date(today); tomorrow.setDate(today.getDate()+1);
  if(key===localDateKey(today)) return '今天';
  if(key===localDateKey(tomorrow)) return '明天';
  return key;
}
function gameTypeLabel(requirement){
  const variant=String(requirement.variant||'').toLowerCase();
  if(variant.includes('caiqiao')||variant==='cq') return 'cq';
  const type=String(requirement.game_type||'').toLowerCase();
  if(type.includes('sichuan')) return '川麻';
  if(type.includes('red')||type.includes('hongzhong')) return '红中';
  if(type.includes('hangzhou')) return '杭麻';
  return requirement.game_type||'麻将';
}
function smokeLabel(value){
  const smoke=String(value||'').toLowerCase();
  if(smoke.includes('no_smok')||smoke==='无烟') return '无烟';
  if(smoke) return smoke.includes('allow')||smoke.includes('either') ? '烟都可' : String(value);
  return '';
}
function formatGameScheduleLine(game){
  const req=game.requirement||{}; const seats=game.seat_summary||{};
  const claimed=Number(seats.claimed_seats??0); const remaining=Number(seats.remaining_seats??game.remaining_seats??0);
  const code=remaining>0 ? `${claimed}7${remaining}` : '已满';
  const start=game.planned_start_at ? new Date(game.planned_start_at).toLocaleTimeString('zh-CN',{hour:'2-digit',minute:'2-digit',hour12:false}) : '人齐开';
  const stake=req.stake_label||req.stake||req.base_stake||''; const smoke=smokeLabel(req.smoke_preference);
  return [gameTypeLabel(req)+code,start,smoke,stake?`${stake}块`:null].filter(Boolean).join('  ');
}
function renderGameSchedule(games){
  gameSchedule.replaceChildren();
  if(!games.length){
    const empty=document.createElement('div'); empty.className='status'; empty.textContent='暂无待组局。'; gameSchedule.appendChild(empty); return;
  }
  const groups=new Map();
  for(const game of games){
    const key=game.planned_start_at ? localDateKey(new Date(game.planned_start_at)) : localDateKey(new Date());
    if(!groups.has(key)) groups.set(key,[]); groups.get(key).push(game);
  }
  for(const [key,items] of groups){
    const section=document.createElement('section'); section.className='schedule-day';
    const title=document.createElement('h3'); title.textContent=scheduleDateLabel(key); section.appendChild(title);
    for(const game of items){
      const line=document.createElement('div'); line.className='schedule-line'; line.textContent=formatGameScheduleLine(game);
      const status=document.createElement('span'); status.className='schedule-status';
      status.textContent=game.room_assignment ? '已满桌' : game.recruitment_status==='scheduled' ? `将在 ${new Date(game.recruitment_opens_at).toLocaleTimeString('zh-CN',{hour:'2-digit',minute:'2-digit',hour12:false})} 开始找人` : '可开始找人';
      line.appendChild(status);
      if(game.room_assignment) line.appendChild(renderRoomAssignment(game.room_assignment));
      if(game.table_group) line.appendChild(renderTableGroup(game.table_group));
      section.appendChild(line);
    }
    gameSchedule.appendChild(section);
  }
}
// 分桌名单来自本机工作台，是否真有房由提交时的同一事务复核。
function renderRoomAssignment(assignment){
  const row=document.createElement('div'); row.className='room-assignment';
  const description=document.createElement('span');
  description.textContent=assignment.public_room_label || (assignment.available_room_ids.length ? '待分桌' : '待分桌 · 暂无空房');
  row.appendChild(description);
  if(!assignment.public_room_label && assignment.available_room_ids.length){
    const button=document.createElement('button'); button.type='button'; button.className='secondary';
    button.textContent='分桌'; button.addEventListener('click',()=>openRoomAssignment(assignment));
    row.appendChild(button);
  }
  return row;
}
function openRoomAssignment(assignment){
  const dialog=document.getElementById('roomAssignmentDialog');
  const form=document.getElementById('roomAssignmentForm');
  const room=form.elements.namedItem('room_id');
  room.replaceChildren(...assignment.available_room_ids.map(id=>new Option(id,id)));
  form.elements.namedItem('public_room_label').value='';
  form.dataset.gameId=assignment.game_id;
  document.getElementById('roomAssignmentStatus').hidden=true;
  dialog.showModal();
}
async function submitRoomAssignment(event){
  event.preventDefault();
  const form=event.currentTarget;
  const button=form.querySelector('button[type=submit]');
  if(button.disabled) return;
  const status=document.getElementById('roomAssignmentStatus');
  const request={game_id:form.dataset.gameId,...Object.fromEntries(new FormData(form))};
  button.disabled=true;
  status.hidden=true;
  try{
    const response=await fetch('/api/game-room/assign',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(request)});
    const result=await response.json();
    if(!response.ok || !result.ok){
      status.textContent=response.status===409 ? '牌局或房态已变，请刷新列表再分桌。' : '未能分桌，请检查房间及顾客可见桌名。';
      status.hidden=false;
      return;
    }
    form.closest('dialog').close();
    await loadState();
  }catch{
    status.textContent='暂未收到回执，可用相同条件重试。';
    status.hidden=false;
  }finally{
    button.disabled=false;
  }
}

// 老板只从当前牌局选择专属群和已识别的人。显示名不传作业务标识。
function renderTableGroup(binding){
  const row = document.createElement('div');
  row.className = 'room-assignment';
  const summary = document.createElement('span');
  summary.textContent = binding.paused ? '牌桌群托管已停用' : binding.room_id ? '牌桌群 · ' + binding.label : '';
  if(binding.room_id && !binding.customers.length) summary.textContent += ' · 暂无已识别席位';
  if(summary.textContent) row.append(summary);
  if(binding.paused || (binding.room_id && !binding.customers.length)) return row;
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'secondary';
  button.textContent = binding.room_id ? '确认顾客主动退群' : '绑定牌桌群';
  button.addEventListener('click', () => openTableGroupAction(binding));
  row.append(button);
  return row;
}

// 明确属实且仍处于退群状态时再提交。请求重试沿用相同标识，避免重复退席。
function openTableGroupAction(binding){
  const dialog = document.getElementById('tableGroupDialog');
  const form = document.getElementById('tableGroupForm');
  const button = form.querySelector('button[type=submit]');
  const departure = Boolean(binding.room_id);
  const operation = departure ? '确认顾客主动退群' : '绑定牌桌群';
  document.getElementById('tableGroupTitle').textContent = operation;
  document.getElementById('tableGroupHelp').textContent = departure
    ? '请先确认本人主动退群，且还没有重新加入。本次按本人不打处理，私聊跟进受微信发送权限限制。'
    : '只选为这一桌临时建的群。顾客主动退出这个群时，默认该顾客这桌不打。';
  document.getElementById('tableGroupChoiceLabel').textContent = departure ? '主动退群的顾客' : '这桌的专属微信群';
  button.textContent = operation;
  const options = departure ? binding.customers : binding.choices;
  form.elements.namedItem('choice').replaceChildren(
    new Option('请选择', ''),
    ...options.map(item => new Option(item.label, departure ? item.customer_id : item.room_id)),
  );
  form.dataset.gameId = binding.game_id;
  form.dataset.roomId = binding.room_id || '';
  form.dataset.requestId = createMessageId();
  button.disabled = false;
  document.getElementById('tableGroupStatus').hidden = true;
  dialog.showModal();
}

// 席位释放和微信跟进是两份回执。重新打开的弹窗不能被上一次提交结果关闭。
async function submitTableGroupAction(event){
  event.preventDefault();
  const form = event.currentTarget;
  const button = form.querySelector('button[type=submit]');
  const status = document.getElementById('tableGroupStatus');
  const choice = form.elements.namedItem('choice');
  if(button.disabled || !choice.value) return;
  const departure = Boolean(form.dataset.roomId);
  const requestId = form.dataset.requestId;
  const request = departure
    ? {game_id:form.dataset.gameId,room_id:form.dataset.roomId,customer_id:choice.value,request_id:requestId}
    : {game_id:form.dataset.gameId,room_id:choice.value};
  button.disabled = true;
  status.hidden = true;
  try{
    const response = await fetch('/api/table-group/' + (departure ? 'confirm-departure' : 'bind'), {
      method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(request),
    });
    const result = await response.json();
    if(form.dataset.requestId !== requestId){
      if(response.ok && result.ok) await loadState();
      return;
    }
    if(!response.ok || !result.ok){
      status.textContent = result.outcome === 'no_seat' ? '该顾客当前没有可释放的席位。'
        : '牌局、席位或托管权限已变，请刷新后再确认。';
      status.hidden = false;
      return;
    }
    const output = document.getElementById('tableGroupOutput');
    const followUp = result.follow_up === 'scheduled' ? '已安排私聊询问。'
      : result.follow_up === 'owner_needed' ? '原因需要店家跟进。' : '';
    output.textContent = departure
      ? (result.outcome === 'seat_released' ? '已释放该顾客本人席位。' : '该顾客的席位包含同行，请核实后处理。') + followUp
      : '已绑定这桌的专属微信群。';
    output.hidden = false;
    form.closest('dialog').close();
    await loadState();
  }catch{
    if(form.dataset.requestId === requestId){
      status.textContent = '暂未收到回执，可在这个窗口重试同一次操作。';
      status.hidden = false;
    }
  }finally{
    if(form.dataset.requestId === requestId) button.disabled = false;
  }
}

function renderInviteDrafts(drafts){
  inviteDrafts.replaceChildren();
  const openItems = drafts.filter(item => ['pending_approval', 'delivery_reconciliation_required'].includes(item.status));
  if(!openItems.length){
    const empty = document.createElement('div');
    empty.className = 'status';
    empty.textContent = '暂无待审批邀约。';
    inviteDrafts.appendChild(empty);
    return;
  }
  for(const draft of openItems){
    const item = document.createElement('div');
    item.className = 'draft-item';
    const meta = document.createElement('div');
    meta.className = 'draft-meta';
    meta.textContent = `${draft.display_name || draft.customer_id} · ${draft.game_id} · ${draft.metadata?.content_review_approved ? '已过对外内容审查' : '未过对外内容审查'}`;
    const message = document.createElement('div');
    message.className = 'draft-text';
    message.textContent = draft.message_text;
    if(draft.status === 'delivery_reconciliation_required'){
      // 发起后没有可核实回执，保留店家核对入口，但不给重复审批或拒绝按钮。
      const status = document.createElement('div');
      status.className = 'status';
      status.textContent = '发送结果待核对，请查看原聊天记录。';
      item.append(meta, message, status);
      inviteDrafts.appendChild(item);
      continue;
    }
    const approve = document.createElement('button');
    approve.textContent = '通过并发送';
    approve.disabled = draft.metadata?.content_review_approved !== true;
    approve.onclick = () => decideInviteDraft(draft.draft_id, 'approve_send');
    const reject = document.createElement('button');
    reject.className = 'danger';
    reject.textContent = '拒绝';
    reject.onclick = () => decideInviteDraft(draft.draft_id, 'reject');
    item.append(meta, message, approve, document.createTextNode(' '), reject);
    inviteDrafts.appendChild(item);
  }
}
async function decideInviteDraft(draftId, action){
  const verb = action === 'approve_send' ? '发送这条邀约' : '拒绝这条邀约';
  if(!confirm(`确认${verb}？`)) return;
  inviteDraftOutput.textContent = '正在处理邀约…';
  try{
    const res = await fetch('/api/invite-drafts/action',{
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify({draft_id:draftId, action})
    });
    const data = await res.json();
    if(res.ok && data.ok && action === 'reject'){
      inviteDraftOutput.textContent = '已拒绝这条邀约。';
    }else if(res.ok && data.ok && data.sent === true){
      inviteDraftOutput.textContent = '邀约已发送。';
    }else{
      inviteDraftOutput.textContent = data.message || data.error || '暂未确认邀约处理结果。';
    }
    await loadState();
  }catch{
    inviteDraftOutput.textContent = '暂未收到处理回执，请刷新邀约。';
  }
}
// 搜索与选择分开管理。改动输入会立即作废已选目标和所有在途候选。
function cancelWechatRecipientSearch(){
  clearTimeout(wechatSearchTimer);
  wechatSearchTimer = null;
  wechatSearchRequest?.abort();
  wechatSearchRequest = null;
  wechatRecipientCandidates.replaceChildren();
  wechatRecipientCandidates.hidden = true;
}
function queueWechatRecipientSearch(event){
  cancelWechatRecipientSearch();
  switchWechatRecipient(null);
  updateWechatSendControl();
  wechatRecipientStatus.textContent = '';
  const query = wechatTarget.value.trim();
  // 中文输入法仍在组字时没有完整搜索词，提交选字后才查。
  if(!query || event?.isComposing) return;
  wechatRecipientStatus.textContent = '正在查找收件人…';
  const request = new AbortController();
  wechatSearchRequest = request;
  wechatSearchTimer = setTimeout(() => void searchWechatRecipients(query, request.signal), 250);
}
async function searchWechatRecipients(query, signal){
  try{
    const params = new URLSearchParams({query});
    const res = await fetch(`/api/wechat/recipients?${params}`, {cache:'no-store', signal});
    const data = await res.json();
    // 即使取消发生在 JSON 解析期间，迟到的结果也不能重新打开候选。
    if(signal.aborted) return;
    if(!res.ok || data.ok !== true){
      wechatRecipientStatus.textContent = '查找收件人失败。' + wechatError(data, res.status);
      return;
    }
    const candidates = data.candidates || [];
    for(const recipient of candidates){
      const row = document.createElement('li');
      const button = document.createElement('button');
      button.type = 'button';
      button.textContent = recipient.displayName || recipient.id;
      const details = document.createElement('span');
      const distinctions = new Set([
        recipient.kind === 'group' ? '群聊' : '联系人',
        recipient.remark, recipient.nickname, recipient.alias, recipient.id
      ].filter(value => value && value !== button.textContent));
      details.textContent = [...distinctions].join(' · ');
      button.append(details);
      button.onclick = () => selectWechatRecipient(recipient);
      row.append(button);
      wechatRecipientCandidates.append(row);
    }
    wechatRecipientCandidates.hidden = candidates.length === 0;
    wechatRecipientStatus.textContent = candidates.length ? '请选择收件人。' : '没有找到匹配的收件人。';
  }catch{
    if(!signal.aborted) wechatRecipientStatus.textContent = '无法查找收件人，请稍后再试。';
  }
}
// 候选是普通按钮。Tab 可访问，方向键可从搜索框进入并在结果内切换。
function navigateWechatRecipients(event){
  if(event.isComposing) return;
  if(event.key === 'Escape' && !selectedWechatRecipient){
    event.preventDefault();
    cancelWechatRecipientSearch();
    wechatRecipientStatus.textContent = '';
    wechatTarget.focus();
    return;
  }
  if(wechatRecipientCandidates.hidden || !['ArrowDown','ArrowUp'].includes(event.key)) return;
  const buttons = [...wechatRecipientCandidates.querySelectorAll('button')];
  if(!buttons.length) return;
  event.preventDefault();
  const index = buttons.indexOf(event.target);
  const step = event.key === 'ArrowDown' ? 1 : -1;
  if(index < 0){
    buttons[step === 1 ? 0 : buttons.length - 1].focus();
    return;
  }
  buttons[(index + step + buttons.length) % buttons.length].focus();
}
function dismissWechatRecipients(event){
  // 某些浏览器点击候选时不会转移焦点，保留列表直到点击动作完成。
  if(selectedWechatRecipient || !event.relatedTarget || event.currentTarget.contains(event.relatedTarget)) return;
  cancelWechatRecipientSearch();
  wechatRecipientStatus.textContent = '';
}
function selectWechatRecipient(recipient,{focusComposer = true} = {}){
  const target = {id:recipient.id,kind:recipient.kind,name:recipient.displayName || recipient.id};
  if(recipient.agent_wechat_account && recipient.agent_wechat_revision){
    target.agent_wechat_account = recipient.agent_wechat_account;
    target.agent_wechat_revision = recipient.agent_wechat_revision;
  }
  const changed = switchWechatRecipient(target);
  cancelWechatRecipientSearch();
  wechatTarget.value = target.name;
  wechatHistoryTitle.textContent = `与${target.name}的聊天记录`;
  wechatHistoryRefresh.hidden = false;
  showSelectedWechatRecipient();
  if(changed) void loadWechatConversation();
  if(focusComposer) wechatText.focus();
  else wechatHistoryTitle.focus();
}
function showSelectedWechatRecipient(feedback = ''){
  const {name, id} = selectedWechatRecipient;
  const selection = name === id ? `已选中 ${id}` : `已选中 ${name} · ${id}`;
  wechatRecipientStatus.textContent = feedback ? `${selection}。${feedback}` : selection;
  renderWechatQuoteDraft();
  updateWechatSendControl();
}
// 只拉取明确选中的个人联系人。切换选择后守住当前页面，忽略旧选择的回执。
async function refreshWechatRecipient(){
  const selected = selectedWechatRecipient;
  if(wechatRecipientRefreshBusy || selected?.kind !== 'direct' || wechatTarget.value !== selected.name) return;
  wechatRecipientRefreshBusy = true;
  showSelectedWechatRecipient('正在拉取联系人资料…');
  try{
    const res = await fetch('/api/wechat/recipients/refresh', {
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify({recipient_id:selected.id})
    });
    const data = await res.json();
    if(selectedWechatRecipient !== selected || wechatTarget.value !== selected.name) return;
    if(res.status === 202 && data.pending === true){
      showSelectedWechatRecipient(data.message || '微信仍在刷新资料，请稍后重试。');
      return;
    }
    if(!res.ok || data.ok !== true){
      showSelectedWechatRecipient('刷新联系人资料失败。' + wechatError(data, res.status));
      return;
    }
    const recipient = data.recipient;
    if(recipient?.id !== selected.id || recipient.kind !== 'direct'){
      showSelectedWechatRecipient('刷新回执与所选联系人不一致。');
      return;
    }
    selectedWechatRecipient = {...selected, name:recipient.displayName || selected.name};
    wechatTarget.value = selectedWechatRecipient.name;
    wechatHistoryTitle.textContent = `与${selectedWechatRecipient.name}的聊天记录`;
    const feedback = data.projection === 'partial' ? '微信这次只完成了部分同步，当前显示本机已保存的资料。'
      : recipient.remark ? '已拉取并保存联系人资料。' : '资料已刷新，这次没有返回微信备注。';
    showSelectedWechatRecipient(feedback);
  }catch{
    if(selectedWechatRecipient === selected && wechatTarget.value === selected.name){
      showSelectedWechatRecipient('暂时无法确认联系人资料刷新结果。');
    }
  }finally{
    wechatRecipientRefreshBusy = false;
    updateWechatSendControl();
  }
}
// 修改收件人立即作废原选择。拉取资料与人工确认发送各自等待回执。
function updateWechatSendControl(){
  const recipient = selectedWechatRecipient;
  const selectionMatches = recipient && wechatTarget.value === recipient.name;
  const directSelected = selectionMatches && recipient.kind === 'direct';
  wechatRecipientRefreshButton.hidden = !directSelected;
  wechatRecipientRefreshButton.disabled = !directSelected || wechatRecipientRefreshBusy;
  const attachment = wechatAttachmentDrafts.get(wechatRecipientKey(recipient));
  wechatImageDraftRemove.disabled = wechatSendBusy;
  if(globalThis.wechatStickerToggle){
    globalThis.wechatStickerToggle.disabled = wechatSendBusy || !selectionMatches || !!attachment;
  }
  if(globalThis.wechatFileToggle){
    globalThis.wechatFileToggle.disabled = wechatSendBusy || !selectionMatches || !!attachment;
  }
  wechatSendButton.textContent = attachment
    ? (attachment.stickerId ? '确认发送表情包' : attachment.isFile ? '确认发送文件' : '确认发送图片')
    : '确认发送';
  wechatSendButton.disabled = wechatSendBusy || !selectionMatches || (!attachment && !wechatText.value.trim());
}

// 回车复用人工发送确认。选字和换行交给浏览器，按住回车只触发一次确认。
function handleWechatComposerKeydown(event){
  if(event.key !== 'Enter' || event.shiftKey || event.ctrlKey || event.altKey || event.metaKey ||
      event.isComposing || event.keyCode === 229) return;
  event.preventDefault();
  if(!event.repeat) void sendWechatMessage();
}

function formatWechatFileSize(bytes){
  if(!Number.isFinite(bytes) || bytes < 1024) return `${Math.max(0, Math.round(bytes || 0))} B`;
  if(bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

// 图片、文件和收藏表情共用会话内的附件位置，与同时编辑的正文分别确认。
function renderWechatImageDraft(){
  const draft = wechatAttachmentDrafts.get(wechatRecipientKey(selectedWechatRecipient));
  wechatImageDraft.hidden = !draft;
  const openBtn = globalThis.wechatImageDraftOpen;
  const fileInfo = globalThis.wechatFileDraftInfo;
  if(!draft){
    wechatImageDraftPreview.removeAttribute('src');
    if(openBtn) openBtn.hidden = false;
    if(fileInfo){ fileInfo.hidden = true; fileInfo.textContent = ''; }
  }else if(draft.isFile){
    wechatImageDraftPreview.removeAttribute('src');
    if(openBtn) openBtn.hidden = true;
    if(fileInfo){
      fileInfo.hidden = false;
      fileInfo.textContent = `文件：${draft.filename}（${formatWechatFileSize(draft.size)}）`;
    }
    wechatImageDraftRemove.textContent = '移除文件';
  }else{
    if(openBtn) openBtn.hidden = false;
    if(fileInfo){ fileInfo.hidden = true; fileInfo.textContent = ''; }
    wechatImageDraftPreview.alt = draft.caption || (draft.stickerId ? '待发送表情包' : '待发送图片');
    if(wechatImageDraftPreview.getAttribute?.('src') !== draft.url) wechatImageDraftPreview.src = draft.url;
    wechatImageDraftRemove.textContent = draft.stickerId ? '取消表情包' : '移除图片';
    openBtn?.setAttribute('aria-label',`预览${wechatImageDraftPreview.alt}`);
  }
}

// 预览复用所选附件的本机地址，沿用绑定到当前收件人的草稿。
function openWechatImageDraft(){
  const draft = wechatAttachmentDrafts.get(wechatRecipientKey(selectedWechatRecipient));
  if(draft && !draft.isFile && draft.url) showWechatImagePreview(draft.url,draft.stickerId ? '待发送表情包预览' : '待发送图片预览');
}

// 收起时取消在途列表和旧缩略图的选择资格，切换会话也走这个入口。
function closeWechatStickers(){
  wechatStickerRequest?.abort();
  wechatStickerRequest = null;
  const {wechatStickerToggle:toggle,wechatStickerPicker:picker,wechatStickerGrid:grid} = globalThis;
  if(picker) picker.hidden = true;
  toggle?.setAttribute('aria-expanded','false');
  grid?.replaceChildren();
}

// 展开后才请求当前账号的收藏，缩略图只使用同源预览接口。点选后仍需人工确认发送。
async function toggleWechatStickers(){
  const {wechatStickerToggle:toggle,wechatStickerPicker:picker,wechatStickerGrid:grid,wechatStickerStatus:status} = globalThis;
  if(!picker || !toggle || !grid || !status || toggle.disabled) return;
  if(!picker.hidden){
    closeWechatStickers();
    return;
  }
  const key = wechatRecipientKey(selectedWechatRecipient);
  const request = new AbortController();
  wechatStickerRequest = request;
  picker.hidden = false;
  toggle.setAttribute('aria-expanded','true');
  status.textContent = '正在读取收藏表情包…';
  try{
    const res = await fetch('/api/wechat/stickers',{cache:'no-store',signal:request.signal});
    const data = await res.json();
    if(request.signal.aborted) return;
    if(!res.ok || data.ok !== true || !Array.isArray(data.items)) throw new Error(wechatError(data,res.status));
    for(const item of data.items){
      if(!item || typeof item.id !== 'string' || !item.id) continue;
      const label = item.caption || `收藏表情 ${grid.childElementCount + 1}`;
      const url = '/api/wechat/stickers/preview?' + new URLSearchParams({id:item.id});
      const button = document.createElement('button');
      button.type = 'button';
      button.disabled = true;
      button.setAttribute('aria-label',`选择${label}`);
      button.title = label;
      const image = document.createElement('img');
      image.alt = label;
      image.loading = 'lazy';
      image.onload = () => { button.disabled = false; };
      image.onerror = () => {
        image.alt = '预览不可用';
        button.disabled = true;
        button.title = `${label} · 预览不可用`;
      };
      image.src = url;
      button.append(image);
      button.onclick = () => {
        if(request.signal.aborted || button.disabled || key !== wechatRecipientKey(selectedWechatRecipient)
            || !key || wechatSendBusy || wechatAttachmentDrafts.has(key)) return;
        wechatAttachmentDrafts.set(key,{stickerId:item.id,caption:label,url,requestId:createMessageId()});
        closeWechatStickers();
        wechatImageDraftStatus.textContent = '';
        renderWechatImageDraft();
        updateWechatSendControl();
        wechatSendButton.focus();
      };
      grid.append(button);
    }
    status.textContent = grid.childElementCount ? '' : '暂无收藏表情包。';
  }catch(error){
    if(!request.signal.aborted) status.textContent = '读取收藏表情包失败。' + error.message;
  }
}

// 将粘贴、拖入或选择的文件暂存为当前会话草稿；5 MiB 以内 PNG/JPEG 默认按图片发，其余按文件发。
function stageWechatAttachmentFiles(files, {forceFile = false} = {}){
  const recipient = selectedWechatRecipient;
  const key = wechatRecipientKey(recipient);
  const [file] = files;
  if(!file) return;
  if(!recipient || wechatTarget.value !== recipient.name){
    wechatImageDraftStatus.textContent = '请先选择收件人，再添加图片或文件。';
    return;
  }
  if(wechatSendBusy){
    wechatImageDraftStatus.textContent = '请等待当前发送回执后再添加附件。';
    return;
  }
  if(wechatAttachmentDrafts.get(key)?.stickerId){
    wechatImageDraftStatus.textContent = '请先发送或取消已选表情包。';
    return;
  }
  if(files.length > 1 || wechatAttachmentDrafts.has(key)){
    wechatImageDraftStatus.textContent = '每次发送一个附件。已有附件时，请先发送或移除。';
    return;
  }
  if(!file.size){
    wechatImageDraftStatus.textContent = '不支持发送空文件。';
    return;
  }
  const asImage = !forceFile && wechatImageTypes.has(file.type) && file.size <= wechatImageMaxBytes;
  if(asImage){
    closeWechatStickers();
    wechatAttachmentDrafts.set(key,{file,url:URL.createObjectURL(file),requestId:createMessageId()});
    wechatImageDraftStatus.textContent = '';
    renderWechatImageDraft();
    updateWechatSendControl();
    return;
  }
  if(file.size > wechatFileMaxBytes){
    wechatImageDraftStatus.textContent = '文件最大支持 20 MiB。';
    return;
  }
  const filename = String(file.name || '').trim() || 'attachment.bin';
  closeWechatStickers();
  wechatAttachmentDrafts.set(key,{
    file,
    isFile:true,
    filename,
    size:file.size,
    requestId:createMessageId(),
  });
  wechatImageDraftStatus.textContent = '';
  renderWechatImageDraft();
  updateWechatSendControl();
}

// 接管剪贴板里的图片或文件，纯文本仍由浏览器按光标位置粘贴。
function pasteWechatImage(event){
  const clipboard = event.clipboardData;
  if(!clipboard) return;
  const directFiles = [...(clipboard.files || [])].filter(Boolean);
  const itemFiles = directFiles.length ? directFiles : [...(clipboard.items || [])]
    .filter(item => item.kind === 'file')
    .map(item => item.getAsFile()).filter(Boolean);
  if(!itemFiles.length) return;
  event.preventDefault();
  stageWechatAttachmentFiles(itemFiles);
}

// 支持将本地文件直接拖拽到输入框区域作为待发附件。
function dropWechatFile(event){
  const files = [...(event.dataTransfer?.files || [])].filter(Boolean);
  if(!files.length) return;
  event.preventDefault();
  stageWechatAttachmentFiles(files);
}

// 点击“发文件”按钮触发隐藏文件选择器。
function openWechatFilePicker(){
  const input = globalThis.wechatFileInput;
  if(!input || globalThis.wechatFileToggle?.disabled) return;
  input.value = '';
  input.click();
}

// 处理文件选择器选中的文件，按普通文件方式发送。
function selectWechatFileInput(event){
  const files = [...(event?.target?.files || [])].filter(Boolean);
  if(event?.target) event.target.value = '';
  if(!files.length) return;
  stageWechatAttachmentFiles(files, {forceFile:true});
}

// 移除或发送成功后释放粘贴图片的对象地址；失败时保留附件和重试编号。
function clearWechatImageDraft(key){
  const draft = wechatAttachmentDrafts.get(key);
  if(!draft) return;
  if(draft.file && draft.url) URL.revokeObjectURL(draft.url);
  wechatAttachmentDrafts.delete(key);
  renderWechatImageDraft();
}

// 取消仅清除当前会话的附件，正在发送的草稿保留至回执返回。
function removeCurrentWechatImageDraft(){
  if(wechatSendBusy) return;
  clearWechatImageDraft(wechatRecipientKey(selectedWechatRecipient));
  wechatImageDraftStatus.textContent = '';
  updateWechatSendControl();
  wechatText.focus();
}

// 预览使用本地对象 URL，只有人工确认发送后才读取并编码完整文件。
function readWechatImage(file){
  return new Promise((resolve,reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve({
      content_type:file.type,
      content_base64:reader.result.slice(reader.result.indexOf(',') + 1)
    });
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(file);
  });
}

// 仅在人工确认发送后读取并 Base64 编码普通文件。
function readWechatFile(file, filename){
  return new Promise((resolve,reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve({
      filename:filename || file.name || 'attachment.bin',
      content_type:file.type || 'application/octet-stream',
      content_base64:reader.result.slice(reader.result.indexOf(',') + 1)
    });
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(file);
  });
}
function wechatError(data, status){
  return data.message || data.error || `HTTP ${status}`;
}
function wechatSwitchLabel(enabled){
  if(enabled === true) return '开启';
  if(enabled === false) return '暂停';
  return '未知';
}
function renderWechatChannelState(update){
  wechatChannelState = {...wechatChannelState, ...update};
  const state = wechatChannelState;
  const status = [
    `发送总闸：${wechatSwitchLabel(state.send_channel_enabled)}`,
    `自动外发：${wechatSwitchLabel(state.auto_send_reply)}`
  ];
  if(state.direct_contact_policy_enabled){
    status.push('私聊外发按名单管理。白名单内的手动发送需要开启总闸，自动外发还需要开启自动外发开关。');
  }else if(state.outbound_recipient_policy_enabled){
    status.push('已启用外发白名单。名单内的手动发送只需开启总闸。');
  }else if(state.adapter === 'agent-wechat'){
    status.push('当前未启用私聊白名单。未单独授权的手动发送也需要开启自动外发。');
  }
  wechatChannelStatus.textContent = status.join(' · ');
  if(wechatFriends.scope && typeof update.send_channel_enabled === 'boolean'){
    const revision = ++wechatFriends.gateRevision;
    if(!update.send_channel_enabled){
      wechatFriends.sendEnabled = false;
      renderWechatFriendControls();
    }else if(!wechatFriends.sendEnabled){
      void refreshWechatFriendSendGate(revision,wechatFriends.scope);
    }
  }
}
async function loadWechatChannelStatus(){
  if(wechatSwitchBusy) return;
  const revision = ++wechatChannelRevision;
  try{
    const res = await fetch('/api/wechat/health', {cache:'no-store'});
    const data = await res.json();
    if(revision !== wechatChannelRevision) return;
    if(!res.ok || !data.ok){
      wechatChannelStatus.textContent = '微信发送通道不可用。' + wechatError(data, res.status);
      return;
    }
    renderWechatChannelState({
      ...data,
      direct_contact_policy_enabled:data.direct_contact_policy_enabled === true,
      outbound_recipient_policy_enabled:data.outbound_recipient_policy_enabled === true
    });
  }catch{
    if(revision === wechatChannelRevision) wechatChannelStatus.textContent = '微信发送通道不可用。';
  }
}
async function postWechatControl(path, payload){
  const headers = {'Content-Type':'application/json'};
  const body = JSON.stringify(payload);
  const res = await fetch(path,{method:'POST',headers,body});
  const data = await res.json();
  if(res.status !== 403 || data.error !== 'bridge_control_token_required') return {res,data};
  const token = prompt('请输入微信桥接控制密钥');
  if(!token?.trim()) return {res,data};
  const authorized = await fetch(path,{method:'POST',headers:{...headers,'X-Mahjong-Bridge-Token':token.trim()},body});
  return {res:authorized,data:await authorized.json()};
}
async function setWechatSwitch(path, enabled, question){
  if(wechatSwitchBusy || !confirm(question)) return;
  wechatSwitchBusy = true;
  ++wechatChannelRevision;
  try{
    const {res,data} = await postWechatControl(path, {enabled});
    if(res.ok && data.ok){
      renderWechatChannelState(data);
    }else{
      wechatChannelStatus.textContent = '切换失败。' + wechatError(data, res.status);
    }
  }catch{
    wechatChannelStatus.textContent = '暂时无法确认开关状态。';
  }finally{
    wechatSwitchBusy = false;
  }
}
function setWechatAutoSend(enabled){
  return setWechatSwitch('/api/wechat/auto-send', enabled, enabled
    ? '确认开启自动外发？消息仍受发送总闸和收件人权限限制。'
    : '确认暂停自动外发？');
}
function setWechatSendChannel(enabled){
  return setWechatSwitch('/api/wechat/send-channel', enabled, enabled
    ? '确认开启微信发送总闸？消息仍受收件人配置限制。'
    : '确认暂停微信发送总闸？暂停后，手动发送和自动外发都会被挡住。');
}
// 确认后绑定精确会话和发送内容。附件独立发送，保留编辑框内的文字和引用草稿。
async function sendWechatMessage(){
  const recipient = selectedWechatRecipient;
  const key = wechatRecipientKey(recipient);
  const attachment = wechatAttachmentDrafts.get(key);
  const quoteDraft = attachment ? null : wechatQuoteDrafts.get(key);
  const text = wechatText.value;
  if(wechatSendBusy || !recipient || wechatTarget.value !== recipient.name || (!attachment && !text.trim())) return;
  const kind = recipient.kind === 'group' ? '群聊' : '联系人';
  const confirmBody = attachment?.stickerId
    ? `发送表情包「${attachment.caption}」`
    : attachment?.isFile
      ? `发送文件「${attachment.filename}」（${formatWechatFileSize(attachment.size)}）`
      : attachment
        ? '发送这张图片'
        : (quoteDraft ? `引用 ${quoteDraft.preview}\n\n${text}` : text);
  if(!confirm(`确认发给${kind}「${recipient.name}」（${recipient.id}）？

${confirmBody}`)) return;
  const payload = {recipient_id:recipient.id, kind:recipient.kind};
  const signature = attachment ? null : JSON.stringify([key, text, quoteDraft?.quote_ref || null]);
  if(!attachment){
    if(!pendingWechatSends.has(signature)) pendingWechatSends.set(signature, createMessageId());
    payload.text = text;
    if(quoteDraft?.quote_ref) payload.quote = quoteDraft.quote_ref;
    payload.request_id = pendingWechatSends.get(signature);
  }else{
    payload.request_id = attachment.requestId;
    if(attachment.stickerId) payload.sticker_id = attachment.stickerId;
  }
  if(recipient.agent_wechat_account && recipient.agent_wechat_revision){
    payload.agent_wechat_account = recipient.agent_wechat_account;
    payload.agent_wechat_revision = recipient.agent_wechat_revision;
  }
  wechatSendBusy = true;
  updateWechatSendControl();
  setWechatSendReceipt(key,'正在等待发送回执…');
  try{
    if(attachment?.file){
      try{
        if(attachment.isFile){
          payload.file = await readWechatFile(attachment.file, attachment.filename);
        }else{
          payload.image = await readWechatImage(attachment.file);
        }
      }catch{
        setWechatSendReceipt(key, attachment.isFile ? '读取文件失败。请移除这个文件后重新添加。' : '读取图片失败。请移除这张图片后重新粘贴。');
        return;
      }
    }
    const {res,data} = await postWechatControl('/api/wechat/send', payload);
    if(res.ok && data.ok === true && data.sent === true){
      if(attachment){
        clearWechatImageDraft(key);
      }else{
        pendingWechatSends.delete(signature);
        if(wechatDrafts.get(key) === text) wechatDrafts.delete(key);
        clearWechatQuoteDraft(key);
      }
      const context = data.context_recorded ? '已记录到会话上下文。' : '';
      setWechatSendReceipt(key,`已发送给「${recipient.name}」。${context}`);
      if(wechatRecipientKey(selectedWechatRecipient) === key){
        if(attachment) wechatImageDraftStatus.textContent = '';
        if(!attachment && wechatText.value === text) wechatText.value = '';
        void loadWechatConversation();
      }
      void loadWechatConversations({quiet:true});
    }else{
      const heading = data.delivery_uncertain ? '发送结果待核对。' : '未发送。';
      setWechatSendReceipt(key,heading + wechatError(data,res.status));
    }
  }catch{
    setWechatSendReceipt(key,'暂未收到发送回执。请先在微信核对。');
  }finally{
    wechatSendBusy = false;
    updateWechatSendControl();
  }
}

// 只有工作台成功读取当前授权群聊后，才开放该群的成员列表。
function setWechatGroupMemberRoom(conversation){
  const toggle = globalThis.wechatGroupMembersToggle;
  if(!toggle) return;
  const room = conversation?.kind === 'group'
    ? {groupKey:wechatRecipientKey(conversation),room_id:conversation.id} : null;
  if(room?.groupKey !== wechatGroupMemberRoom?.groupKey){
    closeWechatGroupMembers();
    wechatGroupMemberRoom = room;
  }
  toggle.hidden = !room;
}

// 关闭时清除游标与成员引用，已打开的群消息草稿可以继续编辑。
function closeWechatGroupMembers(){
  const roster = wechatGroupMemberRoster;
  if(!roster) return;
  roster.request?.abort();
  resetWechatGroupMembers(roster);
  wechatGroupMemberRoster = null;
  wechatGroupMembers.hidden = true;
  wechatGroupMembersToggle.setAttribute('aria-expanded','false');
}

// 更换列表作用域或刷新时，旧成员按钮和草稿来源同时失效。
function resetWechatGroupMembers(roster){
  roster.scope = '';
  roster.cursor = null;
  roster.members.clear();
  wechatGroupMemberItems.replaceChildren();
  wechatGroupMemberMore.hidden = true;
  if(wechatFriendDraftSource?.roster === roster) clearWechatFriendDraftSource();
}

// 按需读取成员能力，避免每次切换会话都读取完整群名单。
function toggleWechatGroupMembers(){
  if(wechatGroupMemberRoster){
    closeWechatGroupMembers();
    return;
  }
  const room = wechatGroupMemberRoom;
  if(!room || room.groupKey !== wechatRecipientKey(selectedWechatRecipient)) return;
  wechatGroupMemberRoster = {...room,scope:'',cursor:null,members:new Map()};
  wechatGroupMembers.hidden = false;
  wechatGroupMembersToggle.setAttribute('aria-expanded','true');
  return loadWechatGroupMembers();
}

// 已有好友直接切去私聊（未入白名单时经老板确认一键加入白名单并私聊），非好友则打开拟好友申请。
async function openWechatGroupFriendDirect(roster,member,label){
  const target = member?.direct_recipient;
  if(!target || target.kind !== 'direct' || !target.id) return;
  if(member.direct_allowlisted){
    selectWechatRecipient(target);
    return;
  }
  const name = target.displayName || target.id;
  if(!confirm(`好友「${name}」尚未加入本机私聊白名单，是否现在加入白名单并切到私聊？`)) return;
  wechatGroupMemberStatus.textContent = `正在把「${name}」加入私聊白名单…`;
  try{
    const {res,data} = await postWechatControl('/api/wechat/contact-policy',{recipient_id:target.id,mode:'allowlist'});
    if(!res.ok || data.ok !== true){
      wechatGroupMemberStatus.textContent = data.message || data.error || '加入私聊白名单失败，请稍后重试。';
      return;
    }
    member.direct_allowlisted = true;
    if(label) label.textContent = '已是好友 · 点击私聊';
    wechatGroupMemberStatus.textContent = '';
    selectWechatRecipient(target);
  }catch{
    wechatGroupMemberStatus.textContent = '加入私聊白名单失败，请稍后重试。';
  }
}

// 显示适配器投影的昵称与脱敏标识，操作引用只保留在内存及提交参数中。
function addWechatGroupMember(roster,member){
  if(typeof member?.member_ref !== 'string' || !member.member_ref || typeof member.display_name !== 'string' ||
      typeof member.display_id !== 'string' || !member.display_id || roster.members.has(member.member_ref)) return;
  roster.members.set(member.member_ref,member);
  const row = document.createElement('li');
  const button = document.createElement('button');
  const label = document.createElement('span');
  button.type = 'button';
  button.textContent = member.display_name || '群成员';
  const isFriend = member.is_friend === true && member.direct_recipient?.kind === 'direct';
  label.textContent = isFriend
    ? (member.direct_allowlisted ? '已是好友 · 点击私聊' : '已是好友 · 点击加白名单并私聊')
    : member.display_id;
  button.append(label);
  button.onclick = () => {
    if(wechatGroupMemberRoster !== roster || roster.members.get(member.member_ref) !== member ||
        roster.groupKey !== wechatRecipientKey(selectedWechatRecipient)) return;
    if(isFriend){
      void openWechatGroupFriendDirect(roster,member,label);
      return;
    }
    const {groupKey,room_id} = roster;
    openWechatFriendDraftComposer({groupKey,room_id,member_ref:member.member_ref,roster},
      `群成员：${member.display_name || '群成员'} · ${member.display_id}`);
  };
  row.append(button);
  wechatGroupMemberItems.append(row);
}

// 每页都固定到打开名单时的群和账号。迟到回执、越权和换账号均不能重用旧成员。
async function loadWechatGroupMembers(more = false){
  const roster = wechatGroupMemberRoster;
  if(!roster || roster.request || more && !roster.cursor ||
      roster.groupKey !== wechatRecipientKey(selectedWechatRecipient)) return;
  if(!more) resetWechatGroupMembers(roster);
  const cursor = roster.cursor;
  const request = new AbortController();
  roster.request = request;
  wechatGroupMemberRefresh.disabled = wechatGroupMemberMore.disabled = true;
  wechatGroupMemberStatus.textContent = '正在读取群成员。';
  const current = () => roster === wechatGroupMemberRoster && !request.signal.aborted;
  try{
    if(!more){
      const data = await requestWechatFriend({action:'capabilities'},request.signal);
      if(!current()) return;
      if(data.capabilities?.group_members !== true || !data.scope){
        wechatGroupMemberStatus.textContent = '当前微信通道暂不支持读取群成员。';
        return;
      }
      roster.scope = data.scope;
    }
    const payload = {action:'list_group_members',scope:roster.scope,room_id:roster.room_id,...(cursor ? {cursor} : {})};
    const {items,next_cursor} = await requestWechatFriend(payload,request.signal);
    if(!current()) return;
    if(!Array.isArray(items)) throw new Error('暂时无法读取群成员。');
    for(const member of items) addWechatGroupMember(roster,member);
    roster.cursor = typeof next_cursor === 'string' && next_cursor !== cursor ? next_cursor : null;
    wechatGroupMemberMore.hidden = !roster.cursor;
    wechatGroupMemberStatus.textContent = roster.members.size ? '' : '暂无可选的群成员。';
  }catch(error){
    if(!current()) return;
    if(error.code === 'friend_scope_mismatch' || [401,403,404].includes(error.httpStatus)){
      resetWechatGroupMembers(roster);
    }
    wechatGroupMemberStatus.textContent = error.httpStatus || error.code ? error.message : '暂时无法读取群成员。';
  }finally{
    if(current()){
      roster.request = null;
      wechatGroupMemberRefresh.disabled = wechatGroupMemberMore.disabled = false;
    }
  }
}

// 群消息和名单入口共用老板私下说明，与确定的收件来源一起交给后端。
function openWechatFriendDraftComposer(source,label){
  wechatFriendDraftSource = source;
  wechatFriendDraftTarget.textContent = label;
  wechatFriendDraftComposer.hidden = false;
  wechatFriendDraftInstruction.value = '';
  wechatFriendDraftInstruction.disabled = false;
  wechatFriendDraftPrepare.disabled = false;
  wechatFriendDraftComposerStatus.textContent = '';
  wechatFriendDraftInstruction.focus();
}

// 草稿来源随当前群和当前消息或名单变化，老板的私下说明留在当前编辑框。
function currentWechatFriendDraftSource(source){
  if(wechatFriendDraftSource !== source || wechatRecipientKey(selectedWechatRecipient) !== source.groupKey) return false;
  if(source.member_ref) return wechatGroupMemberRoster === source.roster && source.roster.members.has(source.member_ref);
  return wechatHistoryItems.some(item => item.id === source.message_id && item.friend_draft_available === true &&
    !item.direct_recipient && item.direction === 'inbound' && item.author === 'contact');
}

// 换群、取消或失去消息权限时销毁编辑框和该消息的临时来源。
function clearWechatFriendDraftSource(){
  if(!wechatFriendDraftSource) return;
  wechatFriendDraftSource = null;
  wechatFriendDraftComposer.hidden = true;
  wechatFriendDraftInstruction.value = '';
  wechatFriendDraftComposerStatus.textContent = '';
}

// 当前接口只接收工作台动作。会话正文、上游账号字段和模型选择均不加入请求。
async function postWechatFriendDraft(payload){
  const response = await fetch('/api/wechat/friend-drafts',{
    method:'POST',cache:'no-store',redirect:'error',
    headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)
  });
  return {response,data:await response.json()};
}

// 只提交一种来源引用。重复查看同一准备结果时沿用该请求编号。
async function prepareWechatFriendDraft(event){
  event.preventDefault();
  const source = wechatFriendDraftSource;
  if(!source || source.busy || !currentWechatFriendDraftSource(source)) return;
  const instruction = wechatFriendDraftInstruction.value.trim();
  if(!instruction) return;
  if(source.instruction !== instruction){
    source.instruction = instruction;
    source.request_id = createMessageId();
  }
  const {room_id,message_id,member_ref,request_id} = source;
  const binding = member_ref ? {member_ref} : {message_id};
  source.busy = true;
  wechatFriendDraftPrepare.disabled = true;
  wechatFriendDraftInstruction.disabled = true;
  wechatFriendDraftComposerStatus.textContent = '正在生成好友申请草稿。';
  try{
    const {response,data} = await postWechatFriendDraft({action:'prepare',room_id,...binding,instruction,request_id});
    if(!response.ok || data.ok !== true || !validWechatFriendDraft(data.draft)){
      if(wechatFriendDraftSource === source){
        if(source.roster && data.error === 'friend_scope_mismatch'){
          resetWechatGroupMembers(source.roster);
          wechatGroupMemberStatus.textContent = '微信账号已变更，请刷新群成员后再选择。';
        }else{
          wechatFriendDraftComposerStatus.textContent = wechatError(data,response.status);
        }
      }
      return;
    }
    // 换群或取消后，持久记录由当前账号的草稿列表重新读取，旧请求不抢回页面焦点。
    if(wechatFriendDraftSource !== source){
      if(wechatFriendDrafts.open) void loadWechatFriendDrafts();
      return;
    }
    updateWechatFriendDraft(data.draft);
    clearWechatFriendDraftSource();
    wechatFriendDrafts.open = true;
    wechatFriendDraftListStatus.textContent = '';
    renderWechatFriendDrafts(data.draft.draft_id);
  }catch{
    if(wechatFriendDraftSource === source){
      wechatFriendDraftComposerStatus.textContent = '生成结果待确认。请先在好友申请草稿中查看。';
    }
  }finally{
    source.busy = false;
    if(wechatFriendDraftSource === source){
      wechatFriendDraftPrepare.disabled = false;
      wechatFriendDraftInstruction.disabled = false;
    }
  }
}

// 审批卡只展示后端持久化的目标和原样文案，按钮动作使用精确草稿编号。
function validWechatFriendDraft(draft){
  return draft && typeof draft.draft_id === 'string' && draft.draft_id &&
    typeof draft.display_name === 'string' && typeof draft.greeting === 'string' &&
    Object.hasOwn(wechatFriendDraftStates,draft.state);
}

// 一次更新使已经发出的旧列表读取失效，避免请求回执被较旧的待确认状态覆盖。
function updateWechatFriendDraft(draft){
  ++wechatFriendDraftRevision;
  wechatFriendDraftRows = [draft,...wechatFriendDraftRows.filter(row => row.draft_id !== draft.draft_id)];
}

// 结果不明确时卡片只提供查询。确认按钮本身就是老板对当前文本和目标的批准。
function renderWechatFriendDrafts(focusId){
  wechatFriendDraftItems.replaceChildren();
  for(const draft of wechatFriendDraftRows){
    const card = document.createElement('article');
    card.className = 'wechat-friend-card wechat-friend-draft-card';
    const target = document.createElement('strong');
    target.textContent = draft.display_name;
    target.tabIndex = -1;
    const greeting = document.createElement('p');
    greeting.textContent = draft.greeting || '验证消息留空';
    const state = document.createElement('p');
    state.className = 'status';
    const expires = draft.state === 'awaiting_confirmation' ? formatWechatTime(draft.expires_at) : '';
    state.textContent = [wechatFriendDraftStates[draft.state],expires && `有效至 ${expires}`,draft.display_id]
      .filter(Boolean).join(' · ');
    card.append(target,greeting,state);
    const canApprove = draft.state === 'awaiting_confirmation';
    if(canApprove || recoverableWechatFriendDraftStates.has(draft.state)){
      const actions = document.createElement('div');
      actions.className = 'wechat-actions';
      const button = document.createElement('button');
      button.type = 'button';
      button.className = canApprove ? '' : 'secondary';
      button.textContent = canApprove ? '确认发送申请' : '查询结果';
      button.disabled = pendingWechatFriendDraftActions.has(draft.draft_id);
      button.onclick = () => changeWechatFriendDraft(draft,canApprove ? 'approve' : 'status');
      actions.append(button);
      card.append(actions);
    }
    wechatFriendDraftItems.append(card);
    if(draft.draft_id === focusId) target.focus();
  }
}

// 打开草稿区后从 Runtime 读取持久记录，普通刷新不撤销仍待核对的发送。
async function loadWechatFriendDrafts(){
  if(wechatFriendDraftListBusy) return;
  const revision = wechatFriendDraftRevision;
  wechatFriendDraftListBusy = true;
  wechatFriendDraftReload.disabled = true;
  wechatFriendDraftListStatus.textContent = '正在读取好友申请草稿。';
  try{
    const response = await fetch('/api/wechat/friend-drafts',{cache:'no-store',redirect:'error'});
    const data = await response.json();
    if(revision !== wechatFriendDraftRevision) return;
    if(!response.ok && ([401,403,404].includes(response.status) || data.error === 'friend_unsupported')){
      wechatFriendDraftRows = [];
      renderWechatFriendDrafts();
    }
    if(!response.ok || data.ok !== true || !Array.isArray(data.items)) throw new Error(wechatError(data,response.status));
    const previous = new Map(wechatFriendDraftRows.map(draft => [draft.draft_id,draft]));
    wechatFriendDraftRows = data.items.filter(validWechatFriendDraft).map(draft => {
      const local = previous.get(draft.draft_id);
      return draft.state === 'awaiting_confirmation' && recoverableWechatFriendDraftStates.has(local?.state) ? local : draft;
    });
    renderWechatFriendDrafts();
    wechatFriendDraftListStatus.textContent = wechatFriendDraftRows.length ? '' : '暂无好友申请草稿。';
  }catch(error){
    if(revision === wechatFriendDraftRevision) wechatFriendDraftListStatus.textContent = error.message;
  }finally{
    wechatFriendDraftListBusy = false;
    wechatFriendDraftReload.disabled = false;
  }
}

// 发送前固定到当前草稿记录。断连或结果不明时留在原编号上，下一次操作只可查询。
async function changeWechatFriendDraft(draft,action){
  const {draft_id} = draft;
  if(pendingWechatFriendDraftActions.has(draft_id) || !wechatFriendDraftRows.includes(draft)) return;
  const approving = action === 'approve';
  if(approving ? draft.state !== 'awaiting_confirmation' : !recoverableWechatFriendDraftStates.has(draft.state)) return;
  pendingWechatFriendDraftActions.add(draft_id);
  if(approving) updateWechatFriendDraft({...draft,state:'submitting'});
  renderWechatFriendDrafts();
  const payload = {action,draft_id,...(approving ? {confirmed:true} : {})};
  try{
    const {response,data} = await postWechatFriendDraft(payload);
    if(!validWechatFriendDraft(data.draft) || data.draft.draft_id !== draft_id){
      throw new Error(response.ok ? '草稿回执待核对。' : wechatError(data,response.status));
    }
    updateWechatFriendDraft(data.draft);
    wechatFriendDraftListStatus.textContent = response.ok && data.ok === true ? '' : wechatError(data,response.status);
  }catch(error){
    if(approving) updateWechatFriendDraft({...draft,state:'unknown'});
    wechatFriendDraftListStatus.textContent = error.message || '操作结果待确认。请查询原草稿。';
  }finally{
    pendingWechatFriendDraftActions.delete(draft_id);
    renderWechatFriendDrafts();
  }
}

// 工作台只调用通道合同。转发失败或回执缺失时保留原操作编号用于读回。
async function requestWechatFriend(payload,signal){
  const response = await fetch('/api/wechat/friend-requests',{
    method:'POST',cache:'no-store',redirect:'error',signal,
    headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)
  });
  const data = await response.json();
  if(!response.ok || data.ok !== true){
    const error = new Error(wechatError(data,response.status));
    error.httpStatus = response.status;
    error.code = data.error;
    throw error;
  }
  if(payload.scope && payload.scope !== data.scope){
    const error = new Error('微信通道或账号已变化。');
    error.code = 'friend_scope_mismatch';
    throw error;
  }
  return data;
}

// 普通发送开关只负责立即暂停。重新启用须由同账号的好友能力确认，避免只读演练误开。
async function refreshWechatFriendSendGate(revision,scope){
  try{
    const data = await requestWechatFriend({action:'capabilities'});
    if(wechatFriends.gateRevision !== revision || wechatFriends.scope !== scope) return;
    if(data.scope !== scope){
      wechatFriends.send = wechatFriends.accept = false;
      bindWechatFriendScope(typeof data.scope === 'string' ? data.scope : '');
      wechatFriendPanelStatus.textContent = '微信通道或账号已变化，请刷新好友申请。';
    }
    wechatFriends.sendEnabled = data.scope === scope && data.capabilities?.send === true && data.send_enabled === true;
    renderWechatFriendControls();
  }catch{
    // 失败时维持关闭，老板仍可主动刷新好友申请。
  }
}

// 待核对的写操作只存通道范围和查询凭证，招呼语与好友资料仅留在当前页面内存。
function rememberWechatFriendReceipt(receipt){
  wechatFriends.receipt = receipt;
  try{
    if(receipt && wechatFriendNeedsStatus(receipt)){
      const {scope,request_id,action,state,friend_confirmed} = receipt;
      sessionStorage.setItem(wechatFriendReceiptKey,JSON.stringify({scope,request_id,action,state,friend_confirmed}));
    }else{
      sessionStorage.removeItem(wechatFriendReceiptKey);
    }
  }catch{
    // 禁用浏览器存储时，本页仍保留待核对的回执。
  }
}

// 重新打开页面时仅恢复必要回执，任何恢复都只允许查询操作状态。
function restoreWechatFriendReceipt(){
  if(wechatFriends.receipt !== undefined) return;
  wechatFriends.receipt = null;
  try{
    const receipt = JSON.parse(sessionStorage.getItem(wechatFriendReceiptKey));
    if(receipt && typeof receipt.scope === 'string' &&
        /^friend_[a-f0-9-]{36}$/u.test(receipt.request_id) &&
        ['send','accept'].includes(receipt.action) &&
        ['pending','unknown','succeeded'].includes(receipt.state) && wechatFriendNeedsStatus(receipt)){
      wechatFriends.receipt = receipt;
    }
  }catch{
    // 过期或无法读取的浏览器数据不作为一次新操作。
  }
}

// 未完成的回执保留查询机会，等待核实结果、关系同步或老板手动关闭。
function wechatFriendNeedsStatus(receipt){
  return ['pending','unknown'].includes(receipt.state) ||
    receipt.action === 'accept' && receipt.state === 'succeeded' && receipt.friend_confirmed !== true;
}

// 通道能力、发送总闸与确认后的回执约束分别控制按钮。
function renderWechatFriendControls(){
  const {busy,send,accept,sendEnabled,search,detail,scope,receipt} = wechatFriends;
  const canCheck = receipt && wechatFriendNeedsStatus(receipt);
  wechatFriendSendPanel.hidden = !send;
  wechatFriendSendGate.hidden = sendEnabled;
  wechatFriendInboxPanel.hidden = !accept;
  wechatFriendSearchButton.disabled = busy;
  wechatFriendInboxRefresh.disabled = busy;
  wechatFriendMore.disabled = busy;
  wechatFriendReload.disabled = busy;
  wechatFriendSend.disabled = busy || canCheck || !send || !sendEnabled || !search?.recipient_ref;
  wechatFriendAccept.disabled = busy || canCheck || !accept || !detail?.actionable || !detail?.version;
  wechatFriendStatus.hidden = !canCheck;
  wechatFriendStatus.disabled = busy || scope !== receipt?.scope;
  wechatFriendDismiss.hidden = !canCheck;
  wechatFriendDismiss.disabled = busy;
  wechatFriendReceipt.textContent = receipt ? wechatFriendReceiptText(receipt,scope) : '';
}

// 已受理和好友关系同步是不同事实，成功提示只显示回执确认的阶段。
function wechatFriendReceiptText(receipt,scope){
  if(receipt.scope !== scope) return '此回执属于另一个微信通道或账号。切回原账号后可查询。';
  if(receipt.state === 'pending') return '微信正在处理。请查询操作结果。';
  if(receipt.state === 'unknown') return '操作结果待核对。请查询原操作，或在微信中核对。';
  if(receipt.state === 'failed') return receipt.error || '本次申请操作失败。';
  if(receipt.action === 'send') return '好友申请已发出，等待对方通过。';
  return receipt.friend_confirmed === true ? '已通过申请，好友关系已同步。'
    : '已通过申请，好友关系待同步。请查询或关闭回执后再处理下一条。';
}

// 输入变化即撤销此前查找结果，避免把已有验证消息用到新目标。
function clearWechatFriendSearch(){
  wechatFriends.search = null;
  wechatFriendSearchCard.hidden = true;
  wechatFriendSearchStatus.textContent = '';
  wechatFriendGreeting.value = '';
  renderWechatFriendControls();
}

// 切换通道或账号立即清除旧引用和展示资料，原操作回执仍属于原账号。
function bindWechatFriendScope(scope){
  if(scope === wechatFriends.scope) return;
  if(wechatGroupMemberRoster?.scope && wechatGroupMemberRoster.scope !== scope) setWechatGroupMemberRoom();
  wechatFriends.scope = scope;
  wechatFriends.sendEnabled = false;
  wechatFriends.detail = null;
  wechatFriendDetail.hidden = true;
  wechatFriendInbox.replaceChildren();
  wechatFriends.cursor = null;
  wechatFriendMore.hidden = true;
  wechatFriendInboxStatus.textContent = '';
  clearWechatFriendSearch();
}

// 打开面板或主动刷新时读取能力，应用更新后加载当前账号的待处理申请。
async function loadWechatFriendCapabilities(){
  if(wechatFriends.busy) return;
  restoreWechatFriendReceipt();
  const gateRevision = ++wechatFriends.gateRevision;
  wechatFriends.busy = true;
  renderWechatFriendControls();
  wechatFriendPanelStatus.textContent = '正在读取好友申请能力。';
  try{
    const data = await requestWechatFriend({action:'capabilities'});
    const scope = typeof data.scope === 'string' ? data.scope : '';
    bindWechatFriendScope(scope);
    wechatFriends.send = Boolean(scope) && data.capabilities?.send === true;
    wechatFriends.accept = Boolean(scope) && data.capabilities?.accept === true;
    if(wechatFriends.gateRevision === gateRevision) wechatFriends.sendEnabled = data.send_enabled === true;
    wechatFriendPanelStatus.textContent = wechatFriends.send || wechatFriends.accept
      ? '' : '当前微信通道未提供好友申请操作。';
  }catch(error){
    wechatFriends.send = wechatFriends.accept = false;
    wechatFriendPanelStatus.textContent = error.message || '暂时无法读取微信通道。';
  }finally{
    wechatFriends.busy = false;
    renderWechatFriendControls();
  }
  if(wechatFriends.accept) await loadWechatFriendInbox();
}

// 搜索返回后仍需匹配当前查询，明确展示查找时使用的精确微信号。
async function searchWechatFriend(event){
  event.preventDefault();
  if(wechatFriends.busy || !wechatFriends.send) return;
  const query = wechatFriendQuery.value.trim();
  if(!query || /\s/u.test(query)){
    wechatFriendSearchStatus.textContent = '请输入一个完整的微信号。';
    return;
  }
  clearWechatFriendSearch();
  const scope = wechatFriends.scope;
  wechatFriends.busy = true;
  renderWechatFriendControls();
  wechatFriendSearchStatus.textContent = '正在查找。';
  try{
    const {item} = await requestWechatFriend({action:'search',scope,query});
    if(wechatFriends.scope !== scope || wechatFriendQuery.value.trim() !== query) return;
    if(!item){
      wechatFriendSearchStatus.textContent = '未找到这个微信号。';
      return;
    }
    wechatFriends.search = {...item,query};
    wechatFriendSearchTarget.textContent = item.display_name && item.display_name !== query
      ? `${item.display_name}（${query}）` : query;
    wechatFriendSearchCard.hidden = !item.recipient_ref;
    wechatFriendSearchStatus.textContent = item.recipient_ref ? '' : '找到此人，当前无法发起申请。';
  }catch(error){
    if(wechatFriends.scope === scope && wechatFriendQuery.value.trim() === query){
      wechatFriendSearchStatus.textContent = error.message;
    }
  }finally{
    wechatFriends.busy = false;
    renderWechatFriendControls();
  }
}

// 收到的申请使用同一账号游标分页，刷新时关闭旧详情，确保重新选择精确申请。
async function loadWechatFriendInbox(older = false){
  if(wechatFriends.busy || !wechatFriends.accept || older && !wechatFriends.cursor) return;
  if(!older){
    wechatFriends.detail = null;
    wechatFriendDetail.hidden = true;
    wechatFriendInbox.replaceChildren();
    wechatFriends.cursor = null;
    wechatFriendMore.hidden = true;
  }
  const {scope,cursor} = wechatFriends;
  wechatFriends.busy = true;
  renderWechatFriendControls();
  wechatFriendInboxStatus.textContent = '正在读取申请。';
  try{
    const {items,next_cursor} = await requestWechatFriend({action:'list',scope,
      ...(cursor ? {cursor} : {})});
    if(wechatFriends.scope !== scope) return;
    for(const item of items){
      const row = document.createElement('li');
      const button = document.createElement('button');
      button.type = 'button';
      button.textContent = wechatFriendApplicantLabel(item);
      button.onclick = () => readWechatFriendDetail(item.request_ref);
      row.append(button);
      wechatFriendInbox.append(row);
    }
    wechatFriends.cursor = next_cursor || null;
    wechatFriendMore.hidden = !wechatFriends.cursor;
    wechatFriendInboxStatus.textContent = wechatFriendInbox.childElementCount ? '' : '暂无收到的好友申请。';
  }catch(error){
    if(wechatFriends.scope === scope) wechatFriendInboxStatus.textContent = error.message;
  }finally{
    wechatFriends.busy = false;
    renderWechatFriendControls();
  }
}

// 同名申请显示适配器确认的识别信息，不把操作引用当作联系人名称。
function wechatFriendApplicantLabel(item){
  const time = item.updated_at || item.received_at;
  return [item.display_name || '微信好友申请',item.display_id,formatWechatTime(time)].filter(Boolean).join(' · ');
}

// 读取详情后用当前申请版本确认，通过时不能复用旧版本或其他申请的信息。
async function readWechatFriendDetail(request_ref){
  if(wechatFriends.busy || !wechatFriends.accept) return;
  const scope = wechatFriends.scope;
  wechatFriends.busy = true;
  wechatFriends.detail = null;
  wechatFriendDetail.hidden = true;
  renderWechatFriendControls();
  wechatFriendInboxStatus.textContent = '正在读取申请详情。';
  try{
    const {item} = await requestWechatFriend({action:'get',scope,request_ref});
    if(wechatFriends.scope !== scope) return;
    if(item?.request_ref !== request_ref) throw new Error('申请详情与所选记录不一致。');
    wechatFriends.detail = item;
    wechatFriendApplicant.textContent = wechatFriendApplicantLabel(item);
    wechatFriendVerification.textContent = item.message || '未填写验证消息。';
    wechatFriendDetail.hidden = false;
    wechatFriendInboxStatus.textContent = item.actionable ? '' : '这条申请当前不可通过。';
  }catch(error){
    if(wechatFriends.scope === scope) wechatFriendInboxStatus.textContent = error.message;
  }finally{
    wechatFriends.busy = false;
    renderWechatFriendControls();
  }
}

// 只有老板看到当前精确微信号、收件信息和验证消息并明确确认后才可以发送。
async function sendWechatFriendRequest(){
  if(wechatFriendSend.disabled) return;
  const search = wechatFriends.search;
  const {recipient_ref,query} = search;
  if(wechatFriendQuery.value.trim() !== query) return;
  const message = wechatFriendGreeting.value.trim();
  if(!confirm(`确认向「${wechatFriendSearchTarget.textContent}」发送好友申请？${message ? `\n\n${message}` : ''}`)) return;
  const receipt = await submitWechatFriendOperation({action:'send',recipient_ref,message});
  if(receipt && receipt.state !== 'failed' && wechatFriends.search === search) clearWechatFriendSearch();
}

// 一次明确确认只提交选中详情中的申请编号和版本。
function acceptWechatFriendRequest(){
  if(wechatFriendAccept.disabled) return;
  const {request_ref,version} = wechatFriends.detail;
  if(!confirm(`确认通过「${wechatFriendApplicant.textContent}」的好友申请？\n\n${wechatFriendVerification.textContent}`)) return;
  wechatFriends.detail = null;
  wechatFriendDetail.hidden = true;
  return submitWechatFriendOperation({action:'accept',request_ref,version});
}

// 写入发出前保留本次请求编号。缺失或不完整的回执只允许查原操作。
async function submitWechatFriendOperation(payload){
  const {scope,busy,receipt:current} = wechatFriends;
  if(busy || !scope || current && wechatFriendNeedsStatus(current)) return;
  let request_id;
  try{
    request_id = `friend_${globalThis.crypto.randomUUID()}`;
  }catch{
    wechatFriendPanelStatus.textContent = '无法生成操作编号。请在本机浏览器打开工作台。';
    return;
  }
  const receipt = {scope,request_id,action:payload.action,state:'unknown'};
  rememberWechatFriendReceipt(receipt);
  await readWechatFriendOperation(receipt,{...payload,scope,request_id,confirmed:true});
  return wechatFriends.receipt;
}

// 核对原操作时保留已经证实的成功和好友关系，后续读取失败不能推翻先前回执。
async function readWechatFriendOperation(receipt,payload){
  wechatFriends.busy = true;
  renderWechatFriendControls();
  try{
    const {operation} = await requestWechatFriend(payload);
    if(['pending','succeeded','failed','unknown'].includes(operation?.state)){
      const state = receipt.state === 'succeeded' ? 'succeeded' : operation.state;
      const friend_confirmed = receipt.friend_confirmed === true ||
        operation.state === 'succeeded' && operation.friend_confirmed === true;
      rememberWechatFriendReceipt({...receipt,state,friend_confirmed});
      if(wechatFriends.scope === receipt.scope) wechatFriendPanelStatus.textContent = '';
    }
  }catch(error){
    if(payload.action !== 'status' && error.httpStatus >= 400 && error.httpStatus < 500 && error.httpStatus !== 408){
      rememberWechatFriendReceipt({...receipt,state:'failed',error:error.message});
    }else{
      wechatFriendPanelStatus.textContent = error.httpStatus ? error.message : '暂时无法查询结果。';
    }
  }finally{
    wechatFriends.busy = false;
    renderWechatFriendControls();
  }
}

// 查询回执永远走状态读取，打开页面、刷新名单和网络失败均不产生第二次写入。
function checkWechatFriendOperation(){
  if(wechatFriendStatus.disabled || wechatFriendStatus.hidden) return;
  const receipt = wechatFriends.receipt;
  return readWechatFriendOperation(receipt,{action:'status',scope:receipt.scope,request_id:receipt.request_id});
}

// 老板也可在手机上核对后关闭待查询回执，关闭本身不触发微信操作。
function dismissWechatFriendOperation(){
  if(wechatFriendDismiss.disabled || wechatFriendDismiss.hidden) return;
  if(!confirm('请先在微信中核对这次操作。确认已核对并关闭回执？')) return;
  rememberWechatFriendReceipt(null);
  renderWechatFriendControls();
}

// 开发者仅在明确交接时存下草稿，进入工作台立即取出，不绑定收件人或发送。
function restoreTrialDraft(){
  try{
    const draft = sessionStorage.getItem('mahjong.owner.wechat-draft');
    if(!draft) return;
    sessionStorage.removeItem('mahjong.owner.wechat-draft');
    if(!wechatText.value){
      wechatText.value = draft;
      updateWechatSendControl();
      wechatText.focus({preventScroll:true});
    }
  }catch{
    // 关闭浏览器会话存储时，仍可手动输入正文。
  }
}
function initOwnerWorkspace(){
  // Chromium 的中文选字完成事件通过事件监听触发，保留精确候选确认。
  wechatTarget.addEventListener('input', queueWechatRecipientSearch);
  wechatTarget.addEventListener('compositionend', () => queueWechatRecipientSearch());
  wechatText.addEventListener('keydown', handleWechatComposerKeydown);
  wechatText.addEventListener('paste', pasteWechatImage);
  wechatText.addEventListener('dragover', (event) => {
    if([...(event.dataTransfer?.types || [])].includes('Files')) event.preventDefault();
  });
  wechatText.addEventListener('drop', dropWechatFile);
  restoreTrialDraft();
  void loadWechatChannelStatus();
  void loadState();
  void loadWechatConversations();
  setInterval(() => {
    if(document.hidden) return;
    void loadState();
    void loadWechatConversations({quiet:true});
    void loadWechatConversation({quiet:true});
  }, 2500);
}
initOwnerWorkspace();
