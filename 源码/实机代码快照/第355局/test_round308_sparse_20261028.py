import sys,unittest,importlib.util
from pathlib import Path
base=Path.cwd();sys.path.insert(0,str(base/'engine_round308_latecal_sparse_20261028'))
from turn_calibration import TurnCalibrator
spec=importlib.util.spec_from_file_location('old',base/'engine_leadbase_compact_20261028'/'turn_calibration.py');old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
class Tests(unittest.TestCase):
 def test_strong_four_turn_signal_still_updates(self):
  c=TurnCalibrator();v=.17
  for i,e in enumerate([32,32,0,32]):v,u=c.update('held',v,e,30+i*.3,True,'late')
  self.assertAlmostEqual(v,.174);self.assertEqual(len(u['votes']),4)
 def test_sparse_consistent_late_votes(self):
  c=TurnCalibrator();v=.17
  for i,e in enumerate([32,0,32,0,0,32]):v,u=c.update('held',v,e,30+i*.3,True,'late')
  self.assertAlmostEqual(v,.174);self.assertEqual(len(u['votes']),6)
 def test_ambiguous_opposite_votes_do_not_adjust(self):
  c=TurnCalibrator();v=.17
  for i,e in enumerate([32,-32,32,-32,0,32]):v,u=c.update('held',v,e,30+i*.3,True,'late')
  self.assertAlmostEqual(v,.17);self.assertIsNone(u)
 def test_early_identical_to_308(self):
  a=old.TurnCalibrator();b=TurnCalibrator();x=y=.17
  for i,e in enumerate([32,32,0,0,32,-32,-32,-32,0,0,32,0]):
   x,_=a.update('held',x,e,i*.4,True);y,_=b.update('held',y,e,i*.4,True,'early');self.assertAlmostEqual(x,y)
if __name__=='__main__':unittest.main()
