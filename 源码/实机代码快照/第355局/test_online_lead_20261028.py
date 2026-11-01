import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent/'engine_online_lead_20261028'))
from turn_calibration import TurnCalibrator
class Tests(unittest.TestCase):
 def test_repeated_late_turns_advance_8ms(self):
  c=TurnCalibrator();v=.17;changes=[]
  for i,e in enumerate([30,31,0,32,0]):v,u=c.update('held',v,e,i*.2,True);changes.append(u)
  self.assertAlmostEqual(v,.178);self.assertEqual(changes[-1]['direction'],'earlier')
 def test_repeated_early_turns_delay(self):
  c=TurnCalibrator();v=.17
  for i,e in enumerate([-32,-30,0,-31,0]):v,u=c.update('held',v,e,i*.2,True)
  self.assertAlmostEqual(v,.162);self.assertEqual(u['direction'],'later')
 def test_one_outlier_and_rejected_sample_do_not_adjust(self):
  c=TurnCalibrator();v=.17
  for i,e in enumerate([0,0,32,0,0,80]):v,u=c.update('held',v,e,i*.2,True)
  self.assertAlmostEqual(v,.17);self.assertIsNone(u)
  for i in range(6):v,u=c.update('held',v,32,4+i*.1,False)
  self.assertAlmostEqual(v,.17)
 def test_modes_and_stale_history_are_separate(self):
  c=TurnCalibrator();v=.17
  for i in range(3):v,_=c.update('held',v,32,i*.1,True)
  for i in range(2):v,u=c.update('stacked',v,32,.4+i*.1,True)
  self.assertAlmostEqual(v,.17);self.assertIsNone(u)
  for i in range(3):v,u=c.update('held',v,32,20+i*.1,True)
  self.assertAlmostEqual(v,.17);self.assertIsNone(u)
 def test_bound(self):
  c=TurnCalibrator();v=.318
  for i in range(5):v,u=c.update('held',v,32,i*.1,True)
  self.assertEqual(v,.32)
if __name__=='__main__':unittest.main()
