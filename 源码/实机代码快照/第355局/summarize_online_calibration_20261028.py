# -*- coding: utf-8 -*-
"""Write an audit from preserved match evidence; no game control."""
import json,statistics
from pathlib import Path

root=Path(r'C:\Users\Administrator\Desktop\shex\实机记录\堵蛇续测_20261027')
out=root/'20261028_长度与运行中校准记录.md'
scores={287:10,288:6,289:19,290:6,291:0,292:10,293:13,294:11,295:0,296:9,297:13,298:14,299:12,300:8,302:74,303:2,304:47,305:10,306:6,307:0,308:11,309:11,310:0,311:9}
lines=['# 长度策略与运行中校准实机记录','',
'结算数值由结果画面中玩家101010读取，不使用识别峰值替代结算。第301局前台中断、没有完整结算，不计入有效比较。第302局红蛇结算74格，其录像、原始截图、诊断掩膜和开局代码快照完整保留。','',
'第287–292局测试长度差策略；293、294局为初始提前量探索；295–299局测试8毫秒在线步长；300、302–303局增加刺球短时记忆；304、306局为4毫秒步长，305、307局为8毫秒对照。308–311局维持同样的对照，只保存原始截图，不再生成诊断掩膜。','',
'表中的“半格偏差”取可用于校准的、已去重转向事件中，绝对像素残差≥16像素的数量；这只是基于采样画面的代理指标，不是吃到钻石的成功率、准确率或游戏内部输入延迟。红蛇泛白和敌蛇消失由程序识别，可能存在漏计或误计。','',
'| 局 | 对照 | 红蛇结算 | 红泛白段 | 半格偏差 / 可用转弯 | 运行中调整次数 | 画面帧龄中位数 | 证据 |','|---|---|---:|---:|---:|---:|---:|---|']
for n in range(287,312):
    matches=list(root.glob(f'round_{n}_*'))
    if not matches:continue
    p=matches[0];summary_path=p/'opponent_deaths.json'
    if not summary_path.exists():continue
    s=json.loads(summary_path.read_text(encoding='utf8'))
    if not s.get('complete'):
        lines.append(f'| {n} | 无效 | — | — | — | — | — | [记录]({p.as_posix()}) |');continue
    log=next((p/'logs').glob('live*.jsonl'));a=[json.loads(line) for line in log.read_text(encoding='utf8').splitlines()]
    ev={}
    for x in a:
        e=x.get('precision_turn_event')
        if e:ev[(e.get('sequence'),e.get('at'))]=e
    valid=[e for e in ev.values() if e.get('calibration_eligible')]
    large=sum(abs(e['error_px'])>=16 for e in valid)
    updates=sum(bool(e.get('calibration_update')) for e in ev.values())
    age=[x['frame_age_ms'] for x in a if isinstance(x.get('frame_age_ms'),(int,float))]
    bpath=list((p/'logs').glob('batch*.json'))
    b=json.loads(bpath[0].read_text(encoding='utf8'))[0] if bpath else {}
    tag=s.get('tag','').replace('|','/')
    evidence=f'[录像]({(p/"gameplay.mp4").as_posix()}) / [结算]({(p/"result.png").as_posix()})'
    metric=f'{large}/{len(valid)}' if valid else '未记录'
    score=scores.get(n,'待核实')
    ageval=f'{statistics.median(age):.1f}ms' if age else '—'
    lines.append(f'| {n} | {tag} | {score} | {b.get("deaths","—")} | {metric} | {updates} | {ageval} | {evidence} |')
lines += ['', '## 保留与限制', '',
'- 蓝紫蛇消失后复活只是线索，不等于红蛇主动击杀；不完整或未复活的事件可能漏计。',
'- 刺球记忆仅在检测中断时保留至多0.8秒的估计，带有年龄与不确定性，不冒充新观测；可能因此错过可安全取得的物品。',
'- 每局局面不同，样本量有限；单局74格或组间少量差异不能证明某个步长最优。需要结合拾取和避球画面继续验证。',
'- 第302局pf00207附近的记录残差约31像素，但后续帧可见红蛇取得底部目标钻石；不能将半格偏差直接当作拾取失败。',
'- [第302局录像]('+str(root/'round_302_145504'/'gameplay.mp4').replace('\\','/')+')、[结算]('+str(root/'round_302_145504'/'result.png').replace('\\','/')+')及代码快照保持原样。']
out.write_text('\n'.join(lines)+'\n',encoding='utf8')
print(out)
