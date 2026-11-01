# -*- coding: utf-8 -*-
import json
from pathlib import Path

root=Path(r'C:\Users\Administrator\Desktop\shex\实机记录\堵蛇续测_20261027')
out=root/'20261028_反馈后续测核对表.md'
scores={279:12,280:20,281:14,282:22,283:4,284:0,285:0,286:45}
special={
 279:'两次泛白前，追击何时应撤离？后一次靠近刺球的路线是否应更早转向？',
 280:'曾出现贴身碰撞攻击，是否形成有效围堵？泛白前如何脱出？',
 281:'没有泛白但结算14格；中后段长度变化是真实损失还是识别误差？哪里值得改变？',
 282:'pf00897、pf00924放弃了刺球附近的钻石，是否合理，还是余量过大？敌蛇死亡哪些由红蛇造成？',
 283:'泛白前是否应放弃进攻或拾取，具体应在哪帧如何转向？',
 284:'多次放弃靠近刺球的目标，是否存在可以安全吃到的钻石？三次泛白应如何避免？',
 285:'红蛇长到约34格后，在pf00899附近进入危险区域，至pf00919泛白；应在哪一帧选择什么路线保住长度？首次泛白与蓝蛇消失是否同归于尽？',
 286:'结算45格、无泛白；哪些堵截是红蛇主动造成，哪些机会可以更早把握？pf00720附近放弃的钻石是否合理？'}

lines=['# 用户反馈后的实机续测核对表（2026-10-28）','',
'请在最后一列直接填写；可写不确定或跳过。pf编号是原始采集帧，可在对应局的 frames_dump 中查找，录像播放器时间仅用于定位，请前后多看几秒。敌蛇事件是自动发现的消失／复活线索，可能漏计，也不能单独证明红蛇击杀。','',
'你此前填写的核对表保留不变。根据你的意见，本轮比较两项独立候选：A（279–283）在后段红蛇达到20格时，对靠近刺球或可能与敌头交叉的拾取路线增加保护；B（284–286）进一步对所有长度的拾取及远距离追击增加刺球余量，贴身封口没有因此被直接禁止。余量是决策保守度，不是游戏内部碰撞真值。','',
'| 局 | 结算与证据 | 需要你核对 | 你的填写 |','|---|---|---|---|']
for n in range(279,287):
    folders=list(root.glob('round_%d_*'%n))
    if not folders:
        lines.append(f'| {n} | 未完成 | 无有效记录 | |');continue
    p=folders[0]
    if not (p/'opponent_deaths.json').exists():
        lines.append(f'| {n} | 未完成 | 无有效记录 | |');continue
    s=json.loads((p/'opponent_deaths.json').read_text(encoding='utf8'))
    frames=[json.loads(x) for x in (p/'video_frames.jsonl').read_text(encoding='utf8').splitlines()]
    logs=list((p/'logs').glob('live*.jsonl'))
    a=[json.loads(x) for x in logs[0].read_text(encoding='utf8').splitlines()] if logs else []
    def position(t):
        i=min(range(len(frames)),key=lambda j:abs(frames[j]['wall']-t))
        logged=[x for x in a if x.get('captured_at') is not None]
        f=min(logged,key=lambda x:abs(x['captured_at']-t))['f'] if logged else None
        return f'pf{f:05d}（{i//900:02d}:{i/15%60:04.1f}）' if f is not None else f'录像 {i//900:02d}:{i/15%60:04.1f}'
    enemy=[('蓝' if e['kind']=='blu' else '紫')+position(e['death_at'])+('，红泛白遮挡' if e.get('crossed_red_whiteout') else '') for e in s['events']]
    deaths=[position(x['captured_at']) for i,x in enumerate(a) if x.get('whiteout') and (i==0 or not a[i-1].get('whiteout')) and x.get('captured_at') is not None]
    guards=[x for x in a if x.get('late_pickup_rejections')]
    guard=position(guards[0]['captured_at']) if guards else '未记录到'
    evidence=f'[录像]({(p/"gameplay.mp4").as_posix()}) / [结算]({(p/"result.png").as_posix()})；红蛇结算{scores.get(n,"待核实")}格；泛白：'+('、'.join(deaths) if deaths else '未记录到')+'；敌蛇线索：'+('、'.join(enemy) if enemy else '未记录到')+'；保护首次触发：'+guard+'。'
    lines.append(f'| {n} | {evidence} | {special[n]} 自动计数是否有漏计？ |  |')
lines.extend(['','## 进一步取舍','','| 需要你的意见 | 你的填写 |','|---|---|','| 当刺球接近钻石但尚未接触时，哪几局过于保守或仍然冒险？请给局号和pf帧。 | |','| 哪些攻击是值得保留的成功堵截？若红蛇明显更长，有哪些本应撤离的例子？ | |','| 第281局无泛白但最终较短；除死亡以外，是否有你观察到的具体掉长度或被干扰机制？ | |','','完成后告诉我，我会结合你的逐局判断再继续实机验证。'])
out.write_text('\n'.join(lines)+'\n',encoding='utf8')
print(out)
