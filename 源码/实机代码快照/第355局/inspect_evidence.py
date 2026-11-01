"""Summarize recorded control evidence without operating the game."""
import collections
import json
import math
from pathlib import Path
import sys

RECORDS=Path(r'C:\Users\Administrator\Desktop\shex\实机记录\堵蛇续测_20261027')
for number in map(int,sys.argv[1:]):
    folder=next(RECORDS.glob(f'round_{number:03d}_*'))
    rows=[]
    for path in sorted((folder/'logs').glob('live*.jsonl')):
        for line in path.read_text(encoding='utf8').splitlines():
            try:rows.append(json.loads(line))
            except ValueError:pass
    play=[r for r in rows if r.get('phase')=='PLAYING']
    close=[];turns=[];last={};flips=collections.Counter();heads=collections.Counter()
    for r in play:
        for kind,h in (r.get('opponent_heads')or{}).items():
            heads[kind]+=1
            p=h.get('pixel',[(x+.5)*32 for x in h['cell']]);old=last.get(kind)
            if old and 0<r['t']-old[0]<.2:
                dist=math.dist(p,old[1])
                if dist>70:flips[kind]+=1
            last[kind]=(r['t'],p)
        why=r.get('why','')
        if why.startswith(('attack_anticipated','attack_contact','attack_immediate','attack_wrap','attack_encircle')):
            entry={k:r.get(k)for k in('match_elapsed','red_len','head_px_f','policy_heading','dir','why','opponent_heads','planned_route','attack')}
            if not close or why!=close[-1]['why'] or r.get('match_elapsed',0)-close[-1]['match_elapsed']>.4:close.append(entry)
    white=[]
    for r in play:
        if r.get('whiteout') and (not white or r['t']-white[-1]>2):white.append(r['t'])
    summary=json.loads((folder/'opponent_deaths.json').read_text(encoding='utf8')) if (folder/'opponent_deaths.json').exists() else {}
    report=dict(round=number,counts=summary.get('enemy_counts'),complete=summary.get('complete'),
        red_peak=max([r.get('red_len',0)or 0 for r in play]or[0]),whiteout_times=white,
        actions=dict(collections.Counter(r.get('why')for r in play)),head_frames=dict(heads),head_jumps_70px=dict(flips),
        last_attack=next((r['attack']for r in reversed(play)if r.get('attack')),{}),close_actions=close)
    (folder/'control_review.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    small={k:v for k,v in report.items() if k not in('close_actions','last_attack')}
    small['last_attack']={k:report['last_attack'].get(k)for k in('close_stats','wrap_rejections','attempts')}
    small['close_actions']=close
    print(json.dumps(small,ensure_ascii=False,indent=2))
