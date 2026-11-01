import sys,unittest,json,glob
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).parent/'engine_online_ballmemory_20261028'))
from ball_memory import recent,predict
from late_pickup_guard import rejection
class Tests(unittest.TestCase):
 def test_288_gap_was_longer_than_old_memory(self):
  p=glob.glob(r'C:\Users\Administrator\Desktop\shex\实机记录\堵蛇续测_20261027\round_288*\logs\live*.jsonl')[0]
  with open(p,encoding='utf8') as f:a={x['f']:x for x in map(json.loads,f) if 827<=x['f']<=835}
  self.assertIn([17,13],a[827]['ball_cells']);self.assertNotIn([17,13],a[834]['ball_cells'])
  elapsed=a[834]['t']-a[827]['t'];self.assertGreater(elapsed,.25)
  ball=dict(p=(560.,432.),v=(0.,0.),t=a[827]['t']);self.assertTrue(recent(ball,a[834]['t']))
 def test_memory_expires_and_marks_uncertainty(self):
  ball=dict(p=(100.,100.),v=(20.,0.),t=10.)
  self.assertTrue(recent(ball,10.6));self.assertFalse(recent(ball,10.81))
  center,uncertainty=predict(ball,10.6);self.assertEqual(center,(105.,100.));self.assertGreater(uncertainty,0.)
 def test_stale_ball_can_reject_nearby_pickup(self):
  red=SimpleNamespace(length=22,head_px=(100,100));ball=dict(p=(144.,144.),v=(0.,0.),t=9.4)
  self.assertEqual(rejection('dia',[(3,3),(4,4)],red,50,[ball],{},10,160),'near_ball')
  self.assertIsNone(rejection('dia',[(3,3),(4,4)],red,50,[ball],{},10.3,160))
if __name__=='__main__':unittest.main()
