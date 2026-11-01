"""Compare strategy head positions against previously recorded board motion."""
import json,sys,math
from pathlib import Path
from types import SimpleNamespace as NS
import cv2
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'engine'))
from attack_endpoint_heads import EndpointAttackHeads
manual=Path(r'C:\Users\Administrator\Desktop\shex\实机记录\round_208_手动示范_230919')
rows=[json.loads(s)for s in(manual/'manual_perception.jsonl').read_text(encoding='utf8').splitlines()]
cap=cv2.VideoCapture(str(manual/'manual_board.mp4'));tracker=EndpointAttackHeads();index=-1;output=[]
for row in rows:
    if row['elapsed']>15:break
    while index<row['frame']:
        ok,bgr=cap.read();index+=1
        if not ok:break
    if not ok:break
    snakes={k:NS(cells={tuple(c)for c in s['cells']})for k,s in row['snakes'].items()}
    heads=tracker.update(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),snakes,row['opponent_heads'],row['wall'])
    entry=dict(elapsed=row['elapsed'],heads=heads,native=row['opponent_heads']);output.append(entry)
    if 4.9<row['elapsed']<6.2:print(json.dumps(entry))
cap.release()
(HERE/'endpoint_manual_review.json').write_text(json.dumps(output,ensure_ascii=False,indent=2),encoding='utf8')
print('frames',len(output),'blue',sum('blu'in r['heads']for r in output),'purple',sum('pur'in r['heads']for r in output))
