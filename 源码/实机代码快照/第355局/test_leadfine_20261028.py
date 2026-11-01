import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path('engine_leadfine_20261028').resolve()))
from turn_calibration import TurnCalibrator
class FineTests(unittest.TestCase):
 def test_late_votes_increase_four_ms(self):
  c=TurnCalibrator();v=.17
  for i,e in enumerate([32,32,0,0,32]):v,u=c.update('held',v,e,i*.2,True)
  self.assertAlmostEqual(v,.174);self.assertEqual(u['direction'],'earlier')
 def test_early_votes_decrease_four_ms(self):
  c=TurnCalibrator();v=.17
  for i,e in enumerate([-32,-32,0,0,-32]):v,u=c.update('held',v,e,i*.2,True)
  self.assertAlmostEqual(v,.166);self.assertEqual(u['direction'],'later')
 def test_no_update_for_invalid_or_isolated(self):
  c=TurnCalibrator();v=.17
  for i,e in enumerate([0,0,32,0,0,60]):v,u=c.update('held',v,e,i*.2,True)
  self.assertEqual(v,.17)
 def test_mode_separation(self):
  c=TurnCalibrator();v=.17
  for i in range(3):v,u=c.update('held',v,32,.1*i,True)
  for i in range(3):v,u=c.update('stacked',v,32,1+.1*i,True)
  self.assertEqual(v,.17)
if __name__=='__main__':unittest.main()
