import test from 'node:test'
import assert from 'node:assert/strict'

import { splitPrivateReplyBubbles } from '../src/adapter.mjs'

test('私聊恰好 2~3 行短句拆分为多气泡，清单与超过 3 行原样保留单气泡', () => {
  assert.deepEqual(
    splitPrivateReplyBubbles('都快十点了哥，八点那场赶不上啦[捂脸]\n你是说明晚八点还是今晚晚点打呀'),
    ['都快十点了哥，八点那场赶不上啦[捂脸]', '你是说明晚八点还是今晚晚点打呀'],
  )
  assert.deepEqual(
    splitPrivateReplyBubbles('啥类型的麻将啊。\n漂亮妹妹这个我保证不了的哈。\n抽不抽烟呢？打多大啊'),
    ['啥类型的麻将啊。', '漂亮妹妹这个我保证不了的哈。', '抽不抽烟呢？打多大啊'],
  )
  assert.deepEqual(splitPrivateReplyBubbles('刚好有一个，打吗？'), ['刚好有一个，打吗？'])
  assert.deepEqual(splitPrivateReplyBubbles('第一行\n第二行\n第三行\n第四行'), ['第一行\n第二行\n第三行\n第四行'])
  assert.deepEqual(splitPrivateReplyBubbles('1. 七点三缺一\n2. 八点二缺二'), ['1. 七点三缺一\n2. 八点二缺二'])
  assert.deepEqual(splitPrivateReplyBubbles('- 方案A\n- 方案B'), ['- 方案A\n- 方案B'])
})
