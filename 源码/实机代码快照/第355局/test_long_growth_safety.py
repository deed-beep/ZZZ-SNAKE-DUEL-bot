import sys,unittest
from types import SimpleNamespace
sys.path.insert(0,r'D:\实机记录2\研究工作\engine')
from policy_clear_route import Policy as Clear
from policy_long_strategy import Policy as Long, nearby_ball
from enemy_wall_guard import blocked_corridor
from latency_precision import PrecisionFollower, BaselineFollower
from turn_calibration import TurnCalibrator
class History:
 def occupied(self,n):return set()
class Tests(unittest.TestCase):
 def test_nearby_ball_predicts_motion_and_expires(self):
  ball={'p':(200.,100.),'v':(-80.,0.),'t':10.,'variation':25.}
  self.assertTrue(nearby_ball((0.,100.),[ball],10.))
  self.assertFalse(nearby_ball((0.,100.),[ball],11.))
  self.assertFalse(nearby_ball((0.,100.),[{'p':(500.,100.),'v':(0.,0.),'t':10.}],10.))
 def test_sparse_turn_errors_adjust_only_with_consistent_evidence(self):
  c=TurnCalibrator();lead=.17;change=None
  for i,e in enumerate([32,0,0,32,0,0,32]):lead,change=c.update('held',lead,e,i*.4,True,'early')
  self.assertAlmostEqual(lead,.174);self.assertEqual(change['direction'],'earlier')
  c=TurnCalibrator();lead=.17
  for i,e in enumerate([32,0,-32,32,0,0,32]):lead,change=c.update('held',lead,e,i*.4,True,'early')
  self.assertEqual(lead,.17);self.assertIsNone(change)
 def pickup_policy(self):
  p=Clear.__new__(Clear);p._crossed_low_value={};p._pickup_sample=None;p._low_value_pixels={};p._contested_missing={};p._item_pixel=lambda st,kind,cell:(400.,368.);return p
 def test_enemy_along_wall_corridor(self):
  route=[(0,13),(0,12),(0,11),(0,10),(0,9),(0,8),(0,7)]
  self.assertTrue(blocked_corridor(route,{(1,10),(1,9),(1,8),(1,7)}))
  self.assertFalse(blocked_corridor(route,{(1,10)}))
  self.assertFalse(blocked_corridor(route,{(2,10),(2,9)}))
 def test_speed_floor_uses_fresh_same_mode_only(self):
  p=PrecisionFollower(no_boost=True);p.native_timing=True;p.fast_active=False;p.speed_s=300.;p.previous_t=1.;p.length=20
  p._straight_rates.extend([(0.8,380.,20),(0.9,390.,20),(1.,400.,20)])
  orig=BaselineFollower.command;BaselineFollower.command=lambda self,*a,**kw:self.speed_s
  try:
   self.assertEqual(p.command(),360.);self.assertEqual(p.speed_s,300.)
   p.native_timing=False;self.assertEqual(p.command(),300.)
  finally:BaselineFollower.command=orig
 def test_crossed_diamond_not_stale(self):
  p=self.pickup_policy();r=SimpleNamespace(head_age=0,eye_state='normal',head_px=(400.25,384.09));st={'items':{'dia':[]},'snakes':{}};c=[('dia',5,(12,11),0)]
  self.assertEqual(p._filter_crossed_pickups(c,st,r,1.),c);r.head_px=(400.02,363.93);self.assertEqual(p._filter_crossed_pickups(c,st,r,1.07),[])
  self.assertEqual(p._filter_crossed_pickups(c,st,r,2.),c)
 def test_tile_entry_or_near_miss_not_consumption(self):
  p=self.pickup_policy();r=SimpleNamespace(head_age=0,eye_state='normal',head_px=(408.,384.));st={'items':{'dia':[]},'snakes':{}};c=[('dia',5,(12,11),0)]
  self.assertEqual(p._filter_crossed_pickups(c,st,r,1.),c);r.head_px=(408.,364.);self.assertEqual(p._filter_crossed_pickups(c,st,r,1.07),c)
 def test_buffer_commit_only_while_safe_and_stationary(self):
  p=Clear.__new__(Clear);p._geometry_growth=0;p._buffer_attempt={'dir':(0,1),'at':10.,'point':(32.,32.),'route':[(1,1),(1,2),(1,3)]}
  red=SimpleNamespace(head_cell=(1,1),head_px=(33.,33.));p._route_safe=lambda path,red,hard,growth:not hard
  self.assertEqual(p._buffer_commit(red,set(),10.1),[(1,1),(1,2),(1,3)])
  self.assertIsNone(p._buffer_commit(red,{(1,2)},10.1))
  self.assertIsNone(p._buffer_commit(red,set(),10.17))
  red.head_px=(40.,32.);self.assertIsNone(p._buffer_commit(red,set(),10.1))
 def test_long_slow_latches_then_recovers(self):
  p=Long.__new__(Long);p.long_active=True;p._long_slow_until=0.;p._strategy_now=10.;p._long_slow_info={};p.body_history=History();p._geometry_growth=0;p._food={};p._last_hard=set();p.follower=SimpleNamespace(fast_active=False)
  red=SimpleNamespace(head_cell=(10,10),head_px=(336.,336.),length=45,cells={(10,10)},path_trust='uncertain',path=[])
  p.last={'head':(10,10),'length':45,'path_trust':'uncertain','policy_body_path':[],'route':[]};st={'snakes':{'red':red}}
  p._update_long_slow(st,((1,0),True,False,'trapped'));self.assertGreater(p._long_slow_until,10.)
  p._strategy_now=10.4;p._update_long_slow(st,((1,0),True,False,'survive_full'));self.assertGreater(p._long_slow_until,10.4)
  p._strategy_now=10.9;p._update_long_slow(st,((1,0),True,False,'survive_full'));self.assertLess(p._long_slow_until,10.9)
if __name__=='__main__':unittest.main(verbosity=2)
