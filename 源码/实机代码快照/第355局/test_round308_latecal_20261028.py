import sys,unittest,importlib.util
from pathlib import Path
base=Path.cwd();sys.path.insert(0,str(base/'engine_round308_latecal_20261028'))
from turn_calibration import TurnCalibrator
from latency_precision import PrecisionFollower
spec=importlib.util.spec_from_file_location('original_calibrator',base/'engine_leadbase_compact_20261028'/'turn_calibration.py');original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
class Tests(unittest.TestCase):
 def test_first_25_seconds_matches_308(self):
  a=original.TurnCalibrator();b=TurnCalibrator();x=y=.17
  for i,e in enumerate([32,32,0,0,32,-32,-32,-32,0,0,32,0]):
   t=i*.4;x,_=a.update('held',x,e,t,True);y,_=b.update('held',y,e,t,True,'early');self.assertAlmostEqual(x,y)
 def test_late_uses_four_samples_and_four_ms(self):
  c=TurnCalibrator();v=.17
  for i,e in enumerate([32,32,0,32]):v,u=c.update('held',v,e,26+i*.2,True,'late')
  self.assertAlmostEqual(v,.174);self.assertEqual(u['phase'],'late')
 def test_modes_and_phases_do_not_mix(self):
  c=TurnCalibrator();v=.17
  for i in range(3):v,_=c.update('held',v,32,i*.1,True,'early')
  for i in range(3):v,u=c.update('held',v,32,26+i*.1,True,'late')
  self.assertEqual(v,.17);self.assertIsNone(u)
  for i in range(3):v,u=c.update('stacked',v,32,27+i*.1,True,'late')
  self.assertEqual(v,.17);self.assertIsNone(u)
 def test_transition_turn_is_not_used_as_late_evidence(self):
  f=PrecisionFollower(no_boost=True);f._calibration_phase='late';f.previous_px=(100.,100.);f.previous_t=1.;f.speed_s=200.
  f.turn_pending=dict(dir=(0,1),corner=(100.,100.),at=.9,mode='held',remaining=40.,issued_speed=200.,learn=True,calibration_phase='early',**{'from':(1,0)})
  f.observe((100.,110.),1.1);self.assertFalse(f.turn_event['calibration_eligible']);self.assertEqual(f.turn_event['calibration_phase'],'late')
 def test_unknown_clock_does_not_reset_late(self):
  f=PrecisionFollower(no_boost=True);f.set_context(1,20,0,False,match_elapsed=30);f.set_context(2,20,0,False,match_elapsed=None);self.assertEqual(f._calibration_phase,'late')
if __name__=='__main__':unittest.main()
