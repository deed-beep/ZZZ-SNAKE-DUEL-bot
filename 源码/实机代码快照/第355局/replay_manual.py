"""Evaluate candidate decisions on the user's saved demonstration, read only."""
import json,sys
from pathlib import Path
from collections import Counter
import cv2
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'desktop_hooks'))
from app_engine_loader import install
from app_paths import read_json,write_json
from app_settings import defaults
OUT=HERE/'offline_manual';OUT.mkdir(exist_ok=True)
install(HERE/'engine',defaults(),read_json(HERE/'desktop_hooks/parameter_catalog.json'),OUT)
import run_precise_candidate as entry
from opponent_attack import AttackMixin
from perception import SnakeTracker
class Policy(AttackMixin,entry.Policy):pass
policy=Policy();per=entry.Perception();tracker=SnakeTracker()
folder=Path(r'C:\Users\Administrator\Desktop\shex\实机记录\round_208_手动示范_230919')
metadata=[json.loads(s)for s in(folder/'frames.jsonl').read_text(encoding='utf8').splitlines()]
start=read_json(folder/'manual_summary.json')['start_wall'];cap=cv2.VideoCapture(str(folder/'manual_board.mp4'))
first=next(i for i,r in enumerate(metadata)if r['wall']>=start-.3);cap.set(cv2.CAP_PROP_POS_FRAMES,first)
rows=[];previous=start-.4;until=float(sys.argv[1])if len(sys.argv)>1 else 9.
for i in range(first,len(metadata)):
    ok,bgr=cap.read()
    if not ok:break
    if i%2:continue
    stamp=metadata[i]['wall'];elapsed=stamp-start
    if elapsed>until:break
    image=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
    snakes,items,flags=per.run(image,t=max(0.,elapsed));flags['sample_t']=elapsed
    st=tracker.update(snakes,items,flags,stamp-previous);previous=stamp
    st.update(t=elapsed,match_elapsed=max(0.,elapsed),_attack_image=image)
    dec=policy.decide(st)
    rows.append(dict(frame=i,elapsed=round(elapsed,3),why=dec[-1],direction=dec[0],length=policy.last.get('length'),
        head=policy.last.get('head_px'),heads=policy.last.get('opponent_heads'),heading=policy.last.get('heading'),
        attack=policy.last.get('attack')))
cap.release();per.close()
write_json(OUT/'decisions.json',rows)
print(json.dumps(dict(frames=len(rows),modes=Counter(r['why']for r in rows),
    examples=[r for r in rows if r['why'].startswith(('attack_contact','attack_immediate','attack_anticipated','attack_wrap'))]),ensure_ascii=False,indent=2))
