"""从获准查看的群消息或群成员名单起草申请，再按后台草稿确认或查回执。"""

from .test_wechat_manual_send_ui import _run_console_case


DRAFT_WORKBENCH = r"""
const draftFields = ['Composer','Target','Instruction','ComposerStatus','Prepare','s','ListStatus','Reload','Items'];
for(const field of draftFields) globalThis['wechatFriendDraft'+field] = new Element();
wechatFriendDraftComposer.hidden = true;
const rosterFields = ['s','sToggle','Status','Items','Refresh','More'];
for(const field of rosterFields) globalThis['wechatGroupMember'+field] = new Element();
wechatGroupMembers.hidden = wechatGroupMembersToggle.hidden = wechatGroupMemberMore.hidden = true;
globalThis.crypto = require('node:crypto').webcrypto;
const group = {id:'fixture-group@chatroom',kind:'group',displayName:'测试群'};
const candidate = {id:'group-fixture-source',at:'2026-11-19T04:00:00Z',direction:'inbound',author:'contact',
  speaker:'群内显示名',text:'仅聊天记录可见的群消息',friend_draft_available:true};
const draft = {draft_id:'friend_draft_'+ 'a'.repeat(32),display_name:'<b>已核实目标</b>',
  greeting:'<em>你好，我是牌馆老板。</em>',state:'awaiting_confirmation',expires_at:'2030-01-01T00:00:00Z'};
const history = (conversation,items) => ({
  ok:true,id:conversation.id,kind:conversation.kind,items,nextCursor:null
});
const formEvent = {preventDefault(){}};
const lastRequest = () => requests.at(-1);
const actionBody = () => {
  assert.equal(lastRequest().url,'/api/wechat/friend-drafts');
  assert.equal(lastRequest().options.method,'POST');
  return JSON.parse(lastRequest().options.body);
};
const groupMemberAction = () => {
  assert.equal(lastRequest().url,'/api/wechat/friend-requests');
  return JSON.parse(lastRequest().options.body);
};
const groupMembersCapability = scope => ({ok:true,scope,capabilities:{group_members:true}});
const draftCard = () => wechatFriendDraftItems.children[0];
const draftCardButton = () => draftCard().children[3]?.children[0];
"""


def test_group_friend_draft_one_confirmation_and_read_only_recovery():
    """群消息只提供受控引用，老板看过准确卡片再确认一次。"""
    _run_console_case(DRAFT_WORKBENCH + r"""
selectWechatRecipient(group);
respond(lastRequest(),history(group,[
  candidate,
  {...candidate,id:'already-friend',direct_recipient:{...second}},
  {...candidate,id:'unauthorized-source',friend_draft_available:false},
  {...candidate,id:'own-outbound',direction:'outbound',author:'owner'},
]));
await settle();
const actions = wechatHistoryList.children.map(row=>row.children[0].children.map(button=>button.textContent));
assert.deepEqual(actions,[['拟好友申请'],['私聊'],[],[]]);
wechatHistoryList.children[0].children[0].children[0].onclick();
assert.equal(wechatFriendDraftComposer.hidden,false);
assert.match(wechatFriendDraftTarget.textContent,/群内显示名/);
assert.equal(focused,wechatFriendDraftInstruction);
wechatFriendDraftInstruction.value = '请加这位群成员，说明我是牌馆老板';
const preparing = prepareWechatFriendDraft(formEvent);
const preparedBody = actionBody();
assert.deepEqual(preparedBody,{action:'prepare',room_id:group.id,message_id:candidate.id,
  instruction:'请加这位群成员，说明我是牌馆老板',request_id:preparedBody.request_id});
assert.doesNotMatch(lastRequest().options.body,/群内显示名|仅聊天记录可见/);
respond(lastRequest(),{ok:true,draft});
await preparing;
assert.equal(wechatFriendDraftComposer.hidden,true);
assert.equal(wechatFriendDraftInstruction.value,'');
assert.equal(wechatFriendDrafts.open,true);
assert.equal(draftCard().children[0].textContent,draft.display_name);
assert.equal(draftCard().children[1].textContent,draft.greeting);
assert.equal(draftCard().children[1].children.length,0);
assert.equal(draftCardButton().textContent,'确认发送申请');
assert.equal(requests.length,2);

const approval = draftCardButton();
const approving = approval.onclick();
assert.deepEqual(actionBody(),{action:'approve',draft_id:draft.draft_id,confirmed:true});
await approval.onclick();
assert.equal(requests.length,3);
assert.deepEqual(confirmations,[]);
assert.equal(draftCardButton().disabled,true);
respond(lastRequest(),{
  ok:false,error:'friend_operation_unknown',message:'提交结果待确认，请查询原草稿。',
  draft:{...draft,state:'unknown'},
},502);
await approving;
assert.equal(draftCardButton().textContent,'查询结果');

const reloading = loadWechatFriendDrafts();
assert.equal(lastRequest().options.method,undefined);
respond(lastRequest(),{ok:true,items:[draft]});
await reloading;
assert.equal(draftCardButton().textContent,'查询结果');
const checking = draftCardButton().onclick();
assert.deepEqual(actionBody(),{action:'status',draft_id:draft.draft_id});
respond(lastRequest(),{ok:true,draft:{...draft,state:'succeeded'}});
await checking;
assert.match(draftCard().children[2].textContent,/好友申请已发出/);
assert.equal(draftCardButton(),undefined);
assert.deepEqual(requests.filter(request=>request.options.method==='POST').map(request=>JSON.parse(request.options.body).action),
  ['prepare','approve','status']);
""", exercise_conversations=True)


def test_friend_draft_source_is_cleared_when_switching_group_and_list_restores_durable_cards():
    """换群后旧消息与私下说明清除，待核对的持久草稿仍可查询。"""
    _run_console_case(DRAFT_WORKBENCH + r"""
const otherGroup = {...group,id:'other-fixture@chatroom'};
selectWechatRecipient(group);
respond(lastRequest(),history(group,[candidate]));
await settle();
const oldAction = wechatHistoryList.children[0].children[0].children[0];
oldAction.onclick();
wechatFriendDraftInstruction.value = '只用于此前的群消息';
const preparing = prepareWechatFriendDraft(formEvent);
const oldPreparation = lastRequest();

selectWechatRecipient(otherGroup);
assert.equal(wechatFriendDraftComposer.hidden,true);
assert.equal(wechatFriendDraftInstruction.value,'');
oldAction.onclick();
await prepareWechatFriendDraft(formEvent);
assert.equal(requests.length,3);
respond(lastRequest(),history(otherGroup,[]));
await settle();
respond(oldPreparation,{ok:true,draft});
await preparing;
assert.equal(Boolean(wechatFriendDrafts.open),false);
assert.equal(wechatFriendDraftItems.children.length,0);

const restoring = loadWechatFriendDrafts();
assert.equal(lastRequest().url,'/api/wechat/friend-drafts');
assert.equal(lastRequest().options.method,undefined);
const expired = {...draft,draft_id:'friend_draft_'+'b'.repeat(32),state:'expired',greeting:''};
respond(lastRequest(),{ok:true,items:[{...draft,state:'pending'},expired]});
await restoring;
assert.equal(wechatFriendDraftItems.children.length,2);
assert.equal(draftCardButton().textContent,'查询结果');
assert.equal(wechatFriendDraftItems.children[1].children.length,3);
assert.match(wechatFriendDraftItems.children[1].children[2].textContent,/已过期/);
assert.deepEqual(requests.filter(request=>request.options.method==='POST').map(request=>JSON.parse(request.options.body).action),
  ['prepare']);
""", exercise_conversations=True)


def test_friend_draft_can_choose_silent_member_by_exact_paginated_reference():
    """空聊天的授权群仍可从带脱敏标识的分页名单选中唯一成员。"""
    _run_console_case(DRAFT_WORKBENCH + r"""
selectWechatRecipient(group);
assert.equal(wechatGroupMembersToggle.hidden,true);
respond(lastRequest(),history(group,[]));
await settle();
assert.equal(wechatGroupMembersToggle.hidden,false);
assert.equal(requests.length,1);

const opening = toggleWechatGroupMembers();
assert.deepEqual(groupMemberAction(),{action:'capabilities'});
respond(lastRequest(),groupMembersCapability('scope-A'));
await settle();
assert.deepEqual(groupMemberAction(),{action:'list_group_members',scope:'scope-A',room_id:group.id});
const sameName = '<b>同一个昵称</b>';
const firstMatch = {member_ref:'sealed-member-1',display_name:sameName,display_id:'成员 · 71CF'};
const secondMatch = {member_ref:'sealed-member-2',display_name:sameName,display_id:'成员 · E113'};
respond(lastRequest(),{ok:true,scope:'scope-A',items:[firstMatch],next_cursor:'sealed-next'});
await opening;
assert.equal(wechatGroupMemberMore.hidden,false);

const paging = loadWechatGroupMembers(true);
assert.deepEqual(groupMemberAction(),{action:'list_group_members',scope:'scope-A',room_id:group.id,cursor:'sealed-next'});
respond(lastRequest(),{ok:true,scope:'scope-A',items:[secondMatch],next_cursor:null});
await paging;
assert.equal(wechatGroupMemberMore.hidden,true);
const members = wechatGroupMemberItems.children.map(row=>row.children[0]);
assert.deepEqual(members.map(button=>button.textContent),[sameName,sameName]);
assert.deepEqual(members.map(button=>button.children[0].textContent),[firstMatch.display_id,secondMatch.display_id]);
members[1].onclick();
assert.equal(wechatFriendDraftComposer.hidden,false);
assert.equal(wechatFriendDraftTarget.textContent,`群成员：${sameName} · ${secondMatch.display_id}`);
wechatFriendDraftInstruction.value = '请加这个群成员，说明我是牌馆老板';
const incoming = prepareWechatFriendDraft(formEvent);
const prepared = actionBody();
assert.deepEqual(prepared,{action:'prepare',room_id:group.id,member_ref:secondMatch.member_ref,
  instruction:'请加这个群成员，说明我是牌馆老板',request_id:prepared.request_id});
const approvedCard = {...draft,display_name:sameName,display_id:secondMatch.display_id};
respond(lastRequest(),{ok:true,draft:approvedCard});
await incoming;
assert.equal(draftCard().children[0].textContent,approvedCard.display_name);
assert.equal(draftCard().children[1].textContent,approvedCard.greeting);
assert.match(draftCard().children[2].textContent,/E113/u);
assert.equal(draftCardButton().textContent,'确认发送申请');
assert.equal(confirmations.length,0);
""", exercise_conversations=True)


def test_group_member_roster_drops_old_room_pages_and_account_scope():
    """换群和账号变化作废旧分页与成员选择，重新读取时再次握手。"""
    _run_console_case(DRAFT_WORKBENCH + r"""
const other = {...group,id:'other-fixture@chatroom'};
selectWechatRecipient(group);
respond(lastRequest(),history(group,[]));
await settle();
const oldLoading = toggleWechatGroupMembers();
respond(lastRequest(),groupMembersCapability('scope-A'));
await settle();
const oldPage = lastRequest();
selectWechatRecipient(other);
assert.equal(oldPage.options.signal.aborted,true);
assert.equal(wechatGroupMembers.hidden,true);
respond(lastRequest(),history(other,[]));
await settle();

const open = toggleWechatGroupMembers();
respond(lastRequest(),groupMembersCapability('scope-B'));
await settle();
assert.deepEqual(groupMemberAction(),{action:'list_group_members',scope:'scope-B',room_id:other.id});
const local = {member_ref:'from-B',display_id:'成员 · 120A',display_name:'当前群成员'};
respond(lastRequest(),{ok:true,scope:'scope-B',items:[local],next_cursor:'next-B'});
await open;
respond(oldPage,{ok:true,scope:'scope-A',items:[{...local,member_ref:'from-A',display_name:'旧群成员'}],next_cursor:'next-A'});
await oldLoading;
assert.equal(wechatGroupMemberItems.children.length,1);
const oldPick = wechatGroupMemberItems.children[0].children[0];
oldPick.onclick();
assert.equal(wechatFriendDraftComposer.hidden,false);

const next = loadWechatGroupMembers(true);
assert.equal(groupMemberAction().cursor,'next-B');
respond(lastRequest(),{ok:false,error:'friend_scope_mismatch',message:'微信账号或通道已变更。'},409);
await next;
assert.equal(wechatGroupMemberItems.children.length,0);
assert.equal(wechatGroupMemberMore.hidden,true);
assert.equal(wechatFriendDraftComposer.hidden,true);
oldPick.onclick();
assert.equal(wechatFriendDraftComposer.hidden,true);

const refreshing = loadWechatGroupMembers();
assert.deepEqual(groupMemberAction(),{action:'capabilities'});
respond(lastRequest(),{ok:true,scope:'legacy',capabilities:{send:true,accept:true}});
await refreshing;
assert.match(wechatGroupMemberStatus.textContent,/暂不支持读取群成员/);
assert.equal(wechatGroupMemberItems.children.length,0);
assert.deepEqual(groupMemberAction(),{action:'capabilities'});
""", exercise_conversations=True)


def test_friend_draft_shows_upstream_missing_credentials_without_a_send_card():
    """上游缺少申请凭据时，群消息入口显示具体原因并保留说明。"""
    _run_console_case(DRAFT_WORKBENCH + r"""
selectWechatRecipient(group);
respond(lastRequest(),history(group,[{...candidate,speaker:'霍达'}]));
await settle();
wechatHistoryList.children[0].children[0].children[0].onclick();
wechatFriendDraftInstruction.value = '帮我加这位群成员';
const preparing = prepareWechatFriendDraft(formEvent);
const message = '微信暂未提供向这位群成员申请好友的凭据。';
respond(lastRequest(),{ok:false,error:'friend_group_source_unavailable',message},409);
await preparing;
assert.equal(wechatFriendDraftComposerStatus.textContent,message);
assert.equal(wechatFriendDraftInstruction.value,'帮我加这位群成员');
assert.equal(Boolean(wechatFriendDrafts.open),false);
assert.equal(wechatFriendDraftItems.children.length,0);
assert.deepEqual(requests.filter(request=>request.options.method==='POST').map(request=>JSON.parse(request.options.body).action),
  ['prepare']);
""", exercise_conversations=True)
