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
const wechatImageDrafts = new Map();
// 与手动发送接口保持一致，限制的是编码前的图片字节数。
const wechatImageMaxBytes = 5 * 1024 * 1024;
const wechatImageTypes = new Set(['image/png','image/jpeg']);
let unboundWechatDraft = '';
let recentWechatRequest = null, recentWechatSignature = null;
let wechatHistoryRequest = null, wechatHistoryItems = [], wechatHistoryCursor = null, wechatHistoryExpanded = false;
let wechatMediaRequest = null, wechatMediaObjectUrl = null;
let handoffRefreshGeneration = 0, handoffSignature = '';
const pendingHandoffClaims = new Set();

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
function wechatMediaUrl(conversation, message, variant){
  const params = new URLSearchParams({
    thread_id:conversation.id,kind:conversation.kind,message_id:message.id,variant,
  });
  return `/api/wechat/media?${params}`;
}
function clearWechatMedia(){
  wechatMediaRequest?.abort();
  wechatMediaRequest = null;
  wechatMediaImage.hidden = true;
  wechatMediaImage.onerror = null;
  wechatMediaImage.removeAttribute('src');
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
      'image/x-wxgf':'wxgf','application/octet-stream':'bin'};
    const extension = extensions[blob.type];
    if(!extension || response.headers.get('X-Mahjong-Media-Variant') !== 'original'){
      wechatMediaStatus.textContent = '微信没有提供可验证的原件。';
      return;
    }
    wechatMediaObjectUrl = URL.createObjectURL(blob);
    wechatMediaDownload.href = wechatMediaObjectUrl;
    wechatMediaDownload.download = `wechat-original.${extension}`;
    wechatMediaDownload.hidden = false;
    if(!['wxgf','bin'].includes(extension)){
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

// 点击缩略图时在预览窗口沿用同一资源。查看原件的按钮会单独请求原始文件。
function renderWechatMedia(conversation,message){
  const label = {image:'图片',sticker:'表情包'}[message.media?.kind];
  if(!conversation || !label) return null;
  const attachment = document.createElement('div');
  attachment.className = 'wechat-attachment';
  const preview = document.createElement('button');
  preview.type = 'button';
  preview.className = 'wechat-attachment-preview';
  preview.setAttribute('aria-label',`查看${label}预览`);
  preview.setAttribute('aria-haspopup','dialog');
  const image = document.createElement('img');
  image.loading = 'lazy';
  image.alt = '';
  image.onerror = () => { preview.hidden = true; };
  image.src = wechatMediaUrl(conversation,message,'preview');
  preview.onclick = () => showWechatImagePreview(image.src,label + '预览');
  preview.append(image);
  const open = document.createElement('button');
  open.type = 'button';
  open.className = 'secondary';
  open.textContent = '查看原件';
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
function renderWechatHistory(items, older){
  const conversation = selectedWechatRecipient;
  const height = wechatHistoryWrap.scrollHeight;
  const offset = wechatHistoryWrap.scrollTop;
  const atBottom = height - offset - wechatHistoryWrap.clientHeight < 48;
  const hadMessages = wechatHistoryList.childElementCount > 0;
  wechatHistoryList.replaceChildren();
  for(const message of items){
    const row = document.createElement('li');
    row.dataset.direction = message.direction;
    const info = document.createElement('span');
    const author = {agent:'Agent',owner:'老板',outbound:'微信外发'}[message.author];
    info.className = 'wechat-message-meta';
    info.textContent = [author || message.speaker || '对方',formatWechatTime(message.at)].filter(Boolean).join(' · ');
    addWechatPrivateAction(info,row,message,conversation);
    const body = document.createElement('p');
    body.className = 'wechat-message-body';
    body.textContent = message.text;
    const attachment = renderWechatMedia(conversation,message);
    if(attachment) body.append(attachment);
    row.append(info,body);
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
  const image = wechatImageDrafts.get(wechatRecipientKey(recipient));
  wechatImageDraftRemove.disabled = wechatSendBusy;
  wechatSendButton.textContent = image ? '确认发送图片' : '确认发送';
  wechatSendButton.disabled = wechatSendBusy || !selectionMatches || (!image && !wechatText.value.trim());
}

// 回车复用人工发送确认。选字和换行交给浏览器，按住回车只触发一次确认。
function handleWechatComposerKeydown(event){
  if(event.key !== 'Enter' || event.shiftKey || event.ctrlKey || event.altKey || event.metaKey ||
      event.isComposing || event.keyCode === 229) return;
  event.preventDefault();
  if(!event.repeat) void sendWechatMessage();
}

// 输入框只显示选中会话的图片草稿。切换会话时复用该会话自己的文件地址。
function renderWechatImageDraft(){
  const draft = wechatImageDrafts.get(wechatRecipientKey(selectedWechatRecipient));
  wechatImageDraft.hidden = !draft;
  if(!draft) wechatImageDraftPreview.removeAttribute('src');
  else if(wechatImageDraftPreview.src !== draft.url) wechatImageDraftPreview.src = draft.url;
}

// 预览草稿只读取本地图片，沿用绑定到当前收件人的草稿。
function openWechatImageDraft(){
  const draft = wechatImageDrafts.get(wechatRecipientKey(selectedWechatRecipient));
  if(draft) showWechatImagePreview(draft.url,'待发送图片预览');
}

// 只接管剪贴板里的图片文件，纯文本仍由浏览器按光标位置粘贴。
function pasteWechatImage(event){
  const clipboard = event.clipboardData;
  if(!clipboard) return;
  const files = [...clipboard.files].filter(file => file.type.startsWith('image/'));
  const images = files.length ? files : [...clipboard.items]
    .filter(item => item.kind === 'file' && item.type.startsWith('image/'))
    .map(item => item.getAsFile()).filter(Boolean);
  if(!images.length) return;
  event.preventDefault();
  const recipient = selectedWechatRecipient;
  const key = wechatRecipientKey(recipient);
  const [file] = images;
  if(!recipient || wechatTarget.value !== recipient.name){
    wechatImageDraftStatus.textContent = '请先选择收件人，再粘贴图片。';
  }else if(wechatSendBusy){
    wechatImageDraftStatus.textContent = '请等待当前发送回执后再粘贴图片。';
  }else if(images.length > 1 || wechatImageDrafts.has(key)){
    wechatImageDraftStatus.textContent = '每次发送一张图片。已有图片时，请先发送或移除。';
  }else if(!wechatImageTypes.has(file.type) || !file.size || file.size > wechatImageMaxBytes){
    wechatImageDraftStatus.textContent = '请选择 5 MiB 以内的 PNG 或 JPEG 图片。';
  }else{
    wechatImageDrafts.set(key,{file,url:URL.createObjectURL(file),requestId:createMessageId()});
    wechatImageDraftStatus.textContent = '';
    renderWechatImageDraft();
    updateWechatSendControl();
  }
}

// 移除或发送成功后释放本地预览；失败时保留原文件和重试编号。
function clearWechatImageDraft(key){
  const draft = wechatImageDrafts.get(key);
  if(!draft) return;
  URL.revokeObjectURL(draft.url);
  wechatImageDrafts.delete(key);
  renderWechatImageDraft();
}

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
// 确认后绑定精确会话和发送内容。图片独立发送，保留编辑框内的文字草稿。
async function sendWechatMessage(){
  const recipient = selectedWechatRecipient;
  const key = wechatRecipientKey(recipient);
  const image = wechatImageDrafts.get(key);
  const text = wechatText.value;
  if(wechatSendBusy || !recipient || wechatTarget.value !== recipient.name || (!image && !text.trim())) return;
  const kind = recipient.kind === 'group' ? '群聊' : '联系人';
  if(!confirm(`确认发给${kind}「${recipient.name}」（${recipient.id}）？

${image ? '发送这张图片' : text}`)) return;
  const payload = {recipient_id:recipient.id, kind:recipient.kind};
  const signature = image ? null : JSON.stringify([key, text]);
  if(!image){
    if(!pendingWechatSends.has(signature)) pendingWechatSends.set(signature, createMessageId());
    payload.text = text;
    payload.request_id = pendingWechatSends.get(signature);
  }else{
    payload.request_id = image.requestId;
  }
  if(recipient.agent_wechat_account && recipient.agent_wechat_revision){
    payload.agent_wechat_account = recipient.agent_wechat_account;
    payload.agent_wechat_revision = recipient.agent_wechat_revision;
  }
  wechatSendBusy = true;
  updateWechatSendControl();
  setWechatSendReceipt(key,'正在等待发送回执…');
  try{
    if(image){
      try{
        payload.image = await readWechatImage(image.file);
      }catch{
        setWechatSendReceipt(key,'读取图片失败。请移除这张图片后重新粘贴。');
        return;
      }
    }
    const {res,data} = await postWechatControl('/api/wechat/send', payload);
    if(res.ok && data.ok === true && data.sent === true){
      if(image){
        clearWechatImageDraft(key);
      }else{
        pendingWechatSends.delete(signature);
        if(wechatDrafts.get(key) === text) wechatDrafts.delete(key);
      }
      const context = data.context_recorded ? '已记录到会话上下文。' : '';
      setWechatSendReceipt(key,`已发送给「${recipient.name}」。${context}`);
      if(wechatRecipientKey(selectedWechatRecipient) === key){
        if(image) wechatImageDraftStatus.textContent = '';
        if(!image && wechatText.value === text) wechatText.value = '';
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
  restoreTrialDraft();
  void loadWechatChannelStatus();
  void loadState();
  void loadWechatConversations();
  setInterval(() => {
    if(document.hidden) return;
    void loadState();
    void loadWechatConversations({quiet:true});
    void loadWechatConversation({quiet:true});
  }, 6000);
}
initOwnerWorkspace();
