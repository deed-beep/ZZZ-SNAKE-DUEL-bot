import sys,unittest
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).parent/'engine_review_candidate_20261028'))
from late_pickup_guard import rejection
class GuardTests(unittest.TestCase):
 def setUp(self):
  self.red=SimpleNamespace(length=24,head_px=(464,80));self.path=[(14,2),(14,3),(14,4)];self.ball=[dict(p=(400,176),t=51.7)]
 def check(self,kind='dia',length=24,elapsed=51.75,balls=None,heads=None):
  self.red.length=length
  return rejection(kind,self.path,self.red,elapsed,self.ball if balls is None else balls,heads or {},51.75,160.)
 def test_user_ball_case_is_rejected(self):self.assertEqual(self.check(),'near_ball')
 def test_early_or_short_can_still_collect(self):
  self.assertIsNone(self.check(length=19));self.assertIsNone(self.check(elapsed=40))
 def test_attack_not_blocked(self):self.assertIsNone(self.check(kind='encircle'))
 def test_stale_ball_does_not_act_as_measured(self):self.assertIsNone(self.check(balls=[dict(p=(400,176),t=50.)]))
 def test_distant_ball_allows_collection(self):self.assertIsNone(self.check(balls=[dict(p=(100,100),t=51.7)]))
 def test_enemy_crossing_rejects(self):
  h={'blu':dict(cell=(14,4),direction=(0,-1),speed=150.,at=51.7)}
  self.assertEqual(self.check(balls=[],heads=h),'head_crossing')
if __name__=='__main__':unittest.main()
