import sys,unittest,json,glob
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).parent/'engine_review_ball_candidate_20261028'))
from late_pickup_guard import rejection
class BallGuard(unittest.TestCase):
 def test_observed_279_chase_is_flagged(self):
  p=glob.glob(r'C:\Users\Administrator\Desktop\shex\实机记录\堵蛇续测_20261027\round_279*\logs\live*.jsonl')[0]
  x=next(x for x in map(json.loads,open(p,encoding='utf8')) if x['f']==807)
  red=SimpleNamespace(length=x['red_len'],head_px=x['head_px_f'])
  balls=[{'p':((v[0]+.5)*32,(v[1]+.5)*32),'t':x['t']} for v in x['ball_cells']]
  self.assertEqual(rejection('pressure',x['planned_route'],red,x['match_elapsed'],balls,{},x['t'],160),'near_ball')
 def test_neck_seal_not_blocked(self):
  red=SimpleNamespace(length=12,head_px=(100,100))
  self.assertIsNone(rejection('encircle',[(3,3),(4,3)],red,50,[{'p':(144,112),'t':50}],{},50,160))
 def test_normal_no_ball_chase_allowed(self):
  red=SimpleNamespace(length=12,head_px=(100,100))
  self.assertIsNone(rejection('pressure',[(3,3),(4,3)],red,50,[],{},50,160))
if __name__=='__main__':unittest.main()
