import json, glob, statistics
from pathlib import Path
root=Path(r'C:\Users\Administrator\Desktop\shex\实机记录\堵蛇续测_20261027')
out=root/'20261028_十局核对表.md'
lines=['# 十局实机核对表（2026-10-28）','','请直接在“你的核对与建议”列填写。录像时间为视频播放器的时间，按实际录像帧索引与15帧/秒换算；事件位置为采样近似值，请前后多看几秒。每局事件的发生原因均待人工确认；“蓝/紫”仅表示消失并复活符合自动统计条件，不代表红蛇击杀。','', '第208局人工示范识别峰值73格、蓝4紫5；本轮长度是画面识别峰值，可能受遮挡和颜色影响，不等同结算长度。第269–270局为基线，第271–278局为追击终点逃生检查候选。', '', '| 局数 | 结果与待核对片段（录像播放器时间） | 需要你确认 | 你的核对与建议 |','|---|---|---|---|']
for n in range(269,279):
 ds=list(root.glob(f'round_{n}_*'))
 if not ds: lines.append(f'| {n} | 未完成 | 等待有效实机记录 |  |');continue
 p=ds[0];summary=json.loads((p/'opponent_deaths.json').read_text(encoding='utf8')); v=[json.loads(s) for s in (p/'video_frames.jsonl').read_text(encoding='utf8').splitlines()]; logs=list((p/'logs').glob('live_*.jsonl')); a=[json.loads(s) for s in logs[0].read_text(encoding='utf8').splitlines()] if logs else []
 batch=list((p/'logs').glob('batch_*.json')); b=json.loads(batch[0].read_text(encoding='utf8'))[0] if batch else {}
 def mark(t):
  if not v:return '?'
  i=min(range(len(v)),key=lambda i:abs(v[i]['wall']-t));return f'{i//900:02d}:{(i/15)%60:04.1f}'
 events=[('蓝' if e['kind']=='blu' else '紫')+mark(e['death_at'])+('（红泛白遮挡）' if e.get('crossed_red_whiteout') else '') for e in summary['events']]
 deaths=[mark(x['captured_at']) for i,x in enumerate(a) if x.get('whiteout') and (i==0 or not a[i-1].get('whiteout')) and x.get('captured_at') is not None]
 vid=(p/'gameplay.mp4').as_posix(); info=f'[录像]({vid})；峰值 {b.get("peak","?")} 格，红泛白 {b.get("deaths","?")} 次；蓝/紫消失复活 {summary["enemy_counts"]["blu"]}/{summary["enemy_counts"]["pur"]}。'
 info+='敌蛇片段：'+('、'.join(events) if events else '无符合条件的记录')+'；红蛇泛白：'+('、'.join(deaths) if deaths else '无')+'。'
 q='敌蛇消失是否死亡、原因及红蛇是否主动造成？红蛇泛白前哪里应转向或撤离？'
 if n==269:q+=' 两次蓝蛇片段附近分别有橙蛇、刺球，请判断碰撞对象。'
 if n==270:q+=' 约开局9秒的边缘追击后受困，是否应更早撤出？'
 lines.append(f'| {n} | {info} | {q} |  |')
lines += ['', '## 希望你给出的整体建议', '', '| 问题 | 你的填写 |','|---|---|','| 长度与攻击发生冲突时，优先顺序如何取舍？是否有你希望达到的长度区间或时点？ |  |','| 哪些近身动作最接近第208局，哪些是无效追逐？可指出局号和时间。 |  |','| 在高风险截路时，可接受怎样的红蛇死亡风险？ |  |','', '录像为棋盘录制，视频播放速度按固定15帧/秒编码；播放器时间与真实比赛经过时间不完全相同。统计仅用于定位，事件归因需结合前后画面。']
out.write_text('\n'.join(lines)+'\n',encoding='utf8'); print(out)
