import argparse,subprocess,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--matches',type=int,default=1);a=p.parse_args()
if not 1<=a.matches<=100:raise SystemExit('matches must be 1..100')
for _ in range(a.matches):
    numbers=[int(x.name.split('_')[1])for x in(HERE/'records').glob('round_*')]
    number=max([200]+numbers)+1
    code=subprocess.call([sys.executable,'-X','utf8',str(HERE/'run_round.py'),'--number',str(number),'--attack','--release','60'])
    if code:raise SystemExit(code)
