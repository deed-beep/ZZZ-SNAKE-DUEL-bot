import sys,unittest
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).parent/'engine_length_priority_20261028'))
from opponent_attack import AttackMixin
from policy_long_strategy import Policy, BaselinePolicy
class Parent:
 def _decision_state(self,st,belief):return {'length':st['red_length']}
class Harness(AttackMixin,Parent):
 def __init__(self):
  self._locked_enemy=None;self._lock_until=0;self._opponent_heads={'blu':{'cell':(1,1)},'pur':{'cell':(2,2)}}
  self._attack_plan=self._pressure_plan=self._enclosure_plan=self._cage_plan=self._neck_seal_plan=self._wrap_state=self._contact_pending=None
  self._chase_enemy=None;self._chase_until=0
class GateTests(unittest.TestCase):
 def setup_case(self,red,blue,purple):
  s=Harness();snakes={}
  for name,n in [('blu',blue),('pur',purple)]:
   if n is not None:snakes[name]=SimpleNamespace(length=n,cells=set(range(n)))
  st={'red_length':red,'snakes':snakes};s._decision_state(st,None);return s,st
 def test_exact_five_allowed_six_blocked(self):
  s,st=self.setup_case(20,15,14);self.assertTrue(s._length_gate['blu']['eligible']);self.assertFalse(s._length_gate['pur']['eligible']);self.assertEqual(set(s._target_heads(st,0)),{'blu'})
 def test_short_red_or_unknown_is_not_targeted(self):
  s,st=self.setup_case(10,20,None);self.assertFalse(s._length_gate['blu']['eligible']);self.assertEqual(s._length_gate['pur']['reason'],'unknown');self.assertFalse(s._target_heads(st,0))
 def test_eligible_longer_enemy_keeps_attack(self):
  s,st=self.setup_case(12,24,3);self.assertTrue(s._length_gate['blu']['eligible']);self.assertFalse(s._length_gate['pur']['eligible'])
 def test_existing_plans_cancel_when_length_margin_crosses(self):
  s,st=self.setup_case(22,15,20);s._neck_seal_plan={'enemy':'blu'};s._contact_pending={'info':{'enemy':'blu'}};s._pressure_plan={'enemy':'pur'};s._chase_enemy='blu';s._prune_attack_plans();self.assertIsNone(s._neck_seal_plan);self.assertIsNone(s._contact_pending);self.assertIsNone(s._chase_enemy);self.assertIsNotNone(s._pressure_plan)
 def test_late_long_snake_still_ranks_diamonds(self):
  p=Policy.__new__(Policy);p._long_priority=True;p.long_active=False
  rows=[(1.,('dia',0,(1,1),0),[(0,0),(1,0)]),(1.,('bean',0,(2,1),0),[(0,0),(1,0)])]
  with patch.object(BaselinePolicy,'_rank_actual_approaches',return_value=rows):out=p._rank_actual_approaches([],None,None,None,None)
  self.assertEqual([r[1][0] for r in out],['dia'])
if __name__=='__main__':unittest.main()
