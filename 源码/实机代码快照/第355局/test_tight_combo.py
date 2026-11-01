import sys,time,unittest
sys.path.insert(0,r'D:\实机记录2\研究工作\engine')
from tight_combo import plan
from input_pad import Pad
class Buttons:
 XUSB_GAMEPAD_A=16
 XUSB_GAMEPAD_DPAD_UP=1
 XUSB_GAMEPAD_DPAD_DOWN=2
 XUSB_GAMEPAD_DPAD_LEFT=4
 XUSB_GAMEPAD_DPAD_RIGHT=8
class VG: XUSB_BUTTON=Buttons
class Fake:
 def __init__(self):self.stick=(0,0);self.buttons=set();self.reports=[]
 def left_joystick_float(self,x_value_float,y_value_float): self.stick=(round(x_value_float),round(-y_value_float))
 def update(self):self.reports.append((self.stick,frozenset(self.buttons)))
 def reset(self):self.stick=(0,0);self.buttons.clear()
 def press_button(self,button):self.buttons.add(button)
 def release_button(self,button):self.buttons.discard(button)
class TestCombo(unittest.TestCase):
 def make(self,kind='U'):
  end=(1,2) if kind=='U' else (3,2)
  return plan([(0,1),(1,1),(2,1),(2,2),end],{'dir':(0,1),'cell':(2,1)},(1,0),400,.06,safe=True)
 def test_plan_u_z(self):
  self.assertEqual(self.make()['second'],(-1,0));self.assertEqual(self.make('Z')['second'],(1,0))
  self.assertEqual(self.make('Z')['kind'],'Z');self.assertAlmostEqual(self.make()['interval'],.06)
  self.assertIsNone(plan([(0,1),(1,1),(2,1),(2,2),(2,3),(1,3)],{'dir':(0,1),'cell':(2,1)},(1,0),400,.06,safe=True))
  self.assertIsNone(plan([(2,1),(2,2),(1,2)],{'dir':(0,1),'cell':(2,1),'remaining':-5,'issued_lead':.17},(1,0),400,.06,safe=True))
 def test_mixed_input_and_handoff(self):
  f=Fake();p=Pad(f,VG);p.set_dir((0,1));self.assertTrue(p.start_combo(self.make(),captured_at=time.perf_counter(),guard=lambda:True));time.sleep(.09)
  self.assertEqual(f.stick,(0,1));self.assertIn(Buttons.XUSB_GAMEPAD_DPAD_LEFT,f.buttons)
  p.apply_decision((1,0),True,observed_dir=(0,1),fixed_accel=True)
  self.assertEqual(f.stick,(0,1));self.assertIn(Buttons.XUSB_GAMEPAD_DPAD_LEFT,f.buttons)
  p.apply_decision((-1,0),True,observed_dir=(-1,0),fixed_accel=True)
  self.assertEqual(f.stick,(-1,0));self.assertNotIn(Buttons.XUSB_GAMEPAD_DPAD_LEFT,f.buttons);p.reset()
 def test_z_old_heading_not_ack(self):
  f=Fake();p=Pad(f,VG);p.set_dir((0,1));p.start_combo(self.make('Z'),captured_at=time.perf_counter(),guard=lambda:True);time.sleep(.09)
  p.apply_decision((1,0),True,observed_dir=(1,0),fixed_accel=True)
  self.assertIn(Buttons.XUSB_GAMEPAD_DPAD_RIGHT,f.buttons)
  p.apply_decision((0,1),True,observed_dir=(0,1),fixed_accel=True)
  p.apply_decision((1,0),True,observed_dir=(1,0),fixed_accel=True)
  self.assertNotIn(Buttons.XUSB_GAMEPAD_DPAD_RIGHT,f.buttons);self.assertEqual(f.stick,(1,0));p.reset()
 def test_cancel_guard_and_reset(self):
  for mode in ('cancel','guard','reset'):
   f=Fake();p=Pad(f,VG);p.set_dir((0,1));p.start_combo(self.make(),captured_at=time.perf_counter(),guard=lambda:mode!='guard')
   if mode=='cancel':p.cancel_combo('test')
   if mode=='reset':p.reset()
   time.sleep(.09);self.assertFalse(any(x['event']=='second_sent' for x in p.combo_events),mode)
 def test_start_rearm_delay(self):
  t=[10.0];f=Fake();p=Pad(f,VG,clock=lambda:t[0]);p.set_accel(True);p.rearm_accel(wait_for_motion=False,release_seconds=.08)
  t[0]=10.079;p.service(t[0]);self.assertFalse(p._accel)
  t[0]=10.081;p.service(t[0]);self.assertTrue(p._accel)
 def test_no_direction_honours_explicit_slowdown(self):
  f=Fake();p=Pad(f,VG);p.set_accel(True)
  p.apply_decision(None,False,evidence=True,fixed_accel=False,preserve_accel=True)
  self.assertFalse(p._accel);self.assertNotIn(Buttons.XUSB_GAMEPAD_A,f.buttons)
 def test_emergency_clears_both(self):
  f=Fake();p=Pad(f,VG);p.set_dir((0,1));p.start_combo(self.make(),captured_at=time.perf_counter(),guard=lambda:True);time.sleep(.09);p.cancel_combo('emergency')
  self.assertEqual(f.stick,(0,0));self.assertFalse(f.buttons);p.set_dir((1,0));self.assertEqual(f.stick,(1,0))
if __name__=='__main__':unittest.main(verbosity=2)
