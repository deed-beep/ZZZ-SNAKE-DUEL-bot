import sys,unittest
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).parent/'engine_growth_candidate_20261028'))
from opponent_attack import AttackMixin
class ChaseEscapeTest(unittest.TestCase):
 def run_chase(self,escape):
  s=SimpleNamespace(_chase_enemy=None,_chase_until=0,_attack_info={},_geometry_growth=0,_risk={},_food=set(),attack_budget_ms=10000,_heading=(1,0),follower=SimpleNamespace(speed_s=200,lead_s=.17))
  s._target_heads=lambda st,now:{'blu':{'at':now,'direction':(1,0),'cell':(8,8),'pixel':(272,272),'speed':200}}
  s._approach=lambda *args:[(2,8),(3,8),(4,8),(5,8),(6,8),(7,8)]
  s._route_safe=lambda *args:True
  s._pickup_escape=lambda *args,**kwargs:escape
  red=SimpleNamespace(head_px=(80,272),head_cell=(2,8),cells={(2,8)},length=15)
  import time
  return AttackMixin._chase_prefix(s,red,set(),[],{},10,time.perf_counter())
 def test_reject_without_exit(self):self.assertEqual(self.run_chase(None),[])
 def test_allow_with_exit(self):self.assertTrue(self.run_chase([(7,8),(7,9)]))
if __name__=='__main__':unittest.main()
