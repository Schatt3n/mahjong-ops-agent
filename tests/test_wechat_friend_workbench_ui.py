"""老板工作台好友申请使用明确确认、通道范围和只读回执查询。"""

import json

import pytest

from .test_wechat_manual_send_ui import _run_console_case


FRIEND_WORKBENCH = r"""
const ids = [
  'PanelStatus','Reload','SendPanel','InboxPanel','SendGate','Query','SearchButton','SearchStatus',
  'SearchCard','SearchTarget','Greeting','Send','InboxRefresh','InboxStatus','Inbox','More',
  'Detail','Applicant','Verification','Accept','Receipt','Status','Dismiss',
];
for(const id of ids) globalThis['wechatFriend'+id] = new Element();
globalThis.crypto = require('node:crypto').webcrypto;
const actionBody = index => {
  const request = requests[index];
  assert.equal(request.url,'/api/wechat/friend-requests');
  assert.equal(request.options.method,'POST');
  return JSON.parse(request.options.body);
};
const capabilities = (scope,send,accept,sendEnabled = false) =>
  ({ok:true,scope,capabilities:{send,accept},send_enabled:sendEnabled});
const ownerFormEvent = {preventDefault(){}};
"""


def test_friend_search_and_confirmation_recover_with_original_request_id():
    """发送总闸生效，迟到搜索失效，重载后只核对已有操作。"""
    _run_console_case(FRIEND_WORKBENCH + r"""
assert.equal(requests.length,0);
const opening = loadWechatFriendCapabilities();
assert.deepEqual(actionBody(0),{action:'capabilities'});
respond(requests[0],capabilities('bound-scope',true,false));
await opening;
assert.equal(wechatFriendInboxPanel.hidden,true);
assert.equal(wechatFriendSendPanel.hidden,false);
assert.equal(wechatFriendSendGate.hidden,false);

wechatFriendQuery.value = 'first-id';
const stale = searchWechatFriend(ownerFormEvent);
wechatFriendQuery.value = 'second-id';
clearWechatFriendSearch();
respond(requests[1],{ok:true,scope:'bound-scope',item:{display_name:'第一人',recipient_ref:'first-ref'}});
await stale;
assert.equal(wechatFriendSearchCard.hidden,true);

const search = searchWechatFriend(ownerFormEvent);
assert.deepEqual(actionBody(2),{action:'search',scope:'bound-scope',query:'second-id'});
respond(requests[2],{ok:true,scope:'bound-scope',item:{display_name:'<b>第二人</b>',recipient_ref:'second-ref'}});
await search;
assert.equal(wechatFriendSearchTarget.textContent,'<b>第二人</b>（second-id）');
assert.equal(wechatFriendSend.disabled,true);
await sendWechatFriendRequest();
assert.equal(confirmations.length,0);
renderWechatChannelState({send_channel_enabled:true});
assert.deepEqual(actionBody(3),{action:'capabilities'});
respond(requests[3],capabilities('bound-scope',true,false,false));
await settle();
assert.equal(wechatFriendSend.disabled,true);
renderWechatChannelState({send_channel_enabled:true});
assert.deepEqual(actionBody(4),{action:'capabilities'});
assert.equal(wechatFriendSend.disabled,true);
respond(requests[4],capabilities('bound-scope',true,false,true));
await settle();
assert.equal(wechatFriendSend.disabled,false);
assert.equal(wechatFriendSendGate.hidden,true);
wechatFriendGreeting.value = '你好，我是店主';
await sendWechatFriendRequest();
assert.equal(requests.length,5);
assert.deepEqual(confirmations,['确认向「<b>第二人</b>（second-id）」发送好友申请？\n\n你好，我是店主']);

confirmed = true;
const send = sendWechatFriendRequest();
const operation = actionBody(5);
assert.match(operation.request_id,/^friend_[a-f0-9-]{36}$/);
assert.deepEqual(operation,{action:'send',scope:'bound-scope',recipient_ref:'second-ref',message:'你好，我是店主',
  request_id:operation.request_id,confirmed:true});
requests[5].reject(new Error('offline'));
await send;
assert.equal(wechatFriendSend.disabled,true);
assert.match(wechatFriendReceipt.textContent,/原操作/);
const stored = sessionStorage.getItem(wechatFriendReceiptKey);
assert.doesNotMatch(stored,/店主|second-ref|second-id/);
wechatFriends.receipt = undefined;
restoreWechatFriendReceipt();
const follow = checkWechatFriendOperation();
assert.deepEqual(actionBody(6),{action:'status',scope:'bound-scope',request_id:operation.request_id});
respond(requests[6],{ok:true,scope:'bound-scope',operation:{state:'succeeded'}});
await follow;
assert.match(wechatFriendReceipt.textContent,/申请已发出/);
assert.equal(sessionStorage.getItem(wechatFriendReceiptKey),null);
""")


def test_friend_accept_uses_exact_version_and_reads_friend_sync_separately():
    """通过时用已读详情版本，成功后继续区分好友同步状态。"""
    _run_console_case(FRIEND_WORKBENCH + r"""
const opening = loadWechatFriendCapabilities();
respond(requests[0],capabilities('bound-scope',false,true));
await settle();
const first = {request_ref:'first-ref',display_name:'同名用户',actionable:true};
respond(requests[1],{ok:true,scope:'bound-scope',items:[first],next_cursor:'older'});
await opening;
assert.equal(wechatFriendSendPanel.hidden,true);
assert.equal(wechatFriendInboxPanel.hidden,false);
assert.equal(wechatFriendMore.hidden,false);

const paging = loadWechatFriendInbox(true);
assert.deepEqual(actionBody(2),{action:'list',scope:'bound-scope',cursor:'older'});
const second = {...first,request_ref:'second-ref',message:'<img src=x>'};
respond(requests[2],{ok:true,scope:'bound-scope',items:[second],next_cursor:null});
await paging;
assert.equal(wechatFriendInbox.children.length,2);
const reading = wechatFriendInbox.children[1].children[0].onclick();
assert.deepEqual(actionBody(3),{action:'get',scope:'bound-scope',request_ref:'second-ref'});
respond(requests[3],{ok:true,scope:'bound-scope',item:{...second,version:'version-2'}});
await reading;
assert.equal(wechatFriendVerification.textContent,'<img src=x>');
assert.equal(wechatFriendAccept.disabled,false);

confirmed = true;
const accepted = acceptWechatFriendRequest();
const operation = actionBody(4);
assert.deepEqual(operation,{action:'accept',scope:'bound-scope',request_ref:'second-ref',version:'version-2',
  request_id:operation.request_id,confirmed:true});
assert.equal(confirmations[0],'确认通过「同名用户」的好友申请？\n\n<img src=x>');
respond(requests[4],{ok:true,scope:'bound-scope',operation:{state:'succeeded',friend_confirmed:false}});
await accepted;
assert.match(wechatFriendReceipt.textContent,/好友关系待同步/);
assert.equal(wechatFriendStatus.hidden,false);

const readingNext = wechatFriendInbox.children[0].children[0].onclick();
respond(requests[5],{ok:true,scope:'bound-scope',item:{...first,version:'version-1'}});
await readingNext;
assert.equal(wechatFriendAccept.disabled,true);
await acceptWechatFriendRequest();
assert.equal(requests.length,6);

const transient = checkWechatFriendOperation();
assert.deepEqual(actionBody(6),{action:'status',scope:'bound-scope',request_id:operation.request_id});
respond(requests[6],{ok:true,scope:'bound-scope',operation:{state:'unknown'}});
await transient;
assert.match(wechatFriendReceipt.textContent,/已通过申请，好友关系待同步/);
assert.equal(wechatFriendStatus.hidden,false);
assert.equal(wechatFriendAccept.disabled,true);

const synced = checkWechatFriendOperation();
assert.deepEqual(actionBody(7),{action:'status',scope:'bound-scope',request_id:operation.request_id});
respond(requests[7],{ok:true,scope:'bound-scope',operation:{state:'succeeded',friend_confirmed:true}});
await synced;
assert.match(wechatFriendReceipt.textContent,/好友关系已同步/);
assert.equal(wechatFriendStatus.hidden,true);
assert.equal(wechatFriendAccept.disabled,false);
""")


@pytest.mark.parametrize("action", ["send", "accept"])
def test_friend_http_unknown_retains_original_request_for_explicit_lookup(action):
    """后端返回待确认时保存原操作，等待老板手动查询回执。"""
    _run_console_case(FRIEND_WORKBENCH + f"const action = {json.dumps(action)};\n" + r"""
const sending = action === 'send';
const scope = 'bound-scope';
const pending = {request_ref:'fixture-request',version:'fixture-version',display_name:'申请人',actionable:true};
const opening = loadWechatFriendCapabilities();
respond(requests[0],capabilities(scope,sending,!sending,true));
if(!sending){
  await settle();
  respond(requests[1],{ok:true,scope,items:[pending],next_cursor:null});
}
await opening;

if(sending){
  wechatFriendQuery.value = 'fixture-contact';
  const search = searchWechatFriend(ownerFormEvent);
  respond(requests.at(-1),{ok:true,scope,item:{display_name:'联系人',recipient_ref:'fixture-recipient'}});
  await search;
}else{
  const detail = wechatFriendInbox.children[0].children[0].onclick();
  respond(requests.at(-1),{ok:true,scope,item:pending});
  await detail;
}
confirmed = true;
const submit = sending ? sendWechatFriendRequest : acceptWechatFriendRequest;
const attempted = submit();
const operation = actionBody(requests.length-1);
assert.equal(operation.action,action);
assert.match(operation.request_id,/^friend_[a-f0-9-]{36}$/);
const message = '提交结果待确认，请查询原操作。';
respond(requests.at(-1),{ok:false,error:'friend_operation_unknown',message,scope,
  operation:{state:'unknown'},trace_id:'trace-fixture'},502);
await attempted;
await settle();

assert.equal(wechatFriendPanelStatus.textContent,message);
assert.match(wechatFriendReceipt.textContent,/操作结果待核对/);
assert.equal(wechatFriendStatus.hidden,false);
const saved = JSON.parse(sessionStorage.getItem(wechatFriendReceiptKey));
assert.deepEqual(saved,{scope,request_id:operation.request_id,action,state:'unknown'});
await submit();
assert.equal(confirmations.length,1);
assert.deepEqual(requests.map((_,index)=>actionBody(index).action),
  sending ? ['capabilities','search','send'] : ['capabilities','list','get','accept']);

const checking = checkWechatFriendOperation();
assert.deepEqual(actionBody(requests.length-1),{action:'status',scope,request_id:operation.request_id});
respond(requests.at(-1),{ok:true,scope,operation:{state:'succeeded',friend_confirmed:!sending}});
await checking;
assert.match(wechatFriendReceipt.textContent,sending ? /申请已发出/ : /好友关系已同步/);
assert.equal(wechatFriendPanelStatus.textContent,'');
assert.equal(wechatFriendStatus.hidden,true);
assert.equal(sessionStorage.getItem(wechatFriendReceiptKey),null);
""")


def test_friend_workbench_drops_selections_and_pins_receipts_on_channel_switch():
    """换通道后清空旧目标，禁止用新范围查询此前账号的请求。"""
    _run_console_case(FRIEND_WORKBENCH + r"""
const opening = loadWechatFriendCapabilities();
respond(requests[0],capabilities('scope-A',true,false));
await opening;
wechatFriendQuery.value = 'first-id';
const search = searchWechatFriend(ownerFormEvent);
rememberWechatFriendReceipt({scope:'scope-A',action:'send',
  request_id:'friend_8a1b1387-b377-4d77-979b-dbc5fc536719',state:'unknown'});

renderWechatChannelState({send_channel_enabled:true});
assert.deepEqual(actionBody(2),{action:'capabilities'});
respond(requests[2],capabilities('scope-B',false,false));
await settle();
respond(requests[1],{ok:true,scope:'scope-A',item:{display_name:'第一位',recipient_ref:'from-A'}});
await search;
assert.equal(wechatFriends.search,null);
assert.equal(wechatFriendSearchCard.hidden,true);
assert.equal(wechatFriendSendPanel.hidden,true);
assert.equal(wechatFriendInboxPanel.hidden,true);
assert.equal(wechatFriendStatus.disabled,true);
assert.match(wechatFriendPanelStatus.textContent,/请刷新好友申请/);
assert.match(wechatFriendReceipt.textContent,/切回原账号/);
await checkWechatFriendOperation();
await sendWechatFriendRequest();
await acceptWechatFriendRequest();
assert.equal(requests.length,3);
assert.deepEqual(confirmations,[]);
""")
