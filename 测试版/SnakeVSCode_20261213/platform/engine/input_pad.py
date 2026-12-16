"""Input: virtual Xbox pad (vgamepad/ViGEmBus) and physical pad reader (XInput).

Both the left stick and the D-pad steer the snake, and button A is the
accelerate key.  The bot drives the stick because that is what a human uses, but
`USE_DPAD` switches to the D-pad if the game turns out to prefer buttons.

XInput is read straight from xinput1_4.dll through ctypes: no extra dependency,
and it gives the raw state as the game itself sees it, which is what the
recording script needs to log a human's play.
"""
from __future__ import annotations

from collections import deque
import ctypes
import time
import threading
from functools import wraps
from ctypes import wintypes

from config import GAME_HZ, MASH_MIN_INTERVAL, DIR_PULSE_MS, DIR_HOLD
from timed_directions import TimedDirections
from scheduled_turns import ScheduledTurns

USE_DPAD = False                 # False = left stick, True = D-pad

# direction vectors in screen space (y grows downward)
UP, DOWN, LEFT, RIGHT = (0, -1), (0, 1), (-1, 0), (1, 0)


def _synchronized(fn):
    @wraps(fn)
    def wrapped(self, *args, **kwargs):
        with self._io_lock:
            return fn(self, *args, **kwargs)
    return wrapped

# ============================================================ virtual pad
class Pad(TimedDirections,ScheduledTurns):
    """Writes to a virtual X360 pad."""

    def __init__(self, backend=None, vg=None, clock=None):
        # Dependency injection keeps offline tests completely away from ViGEm.
        if vg is None:
            import vgamepad as vg
        self._io_lock = threading.RLock()
        self._combo_timer = None
        self._boost_timer = None
        self._boost_transition = None
        self._combo = None
        self._combo_seq = 0
        self.combo_events = []
        self._readback_index = None
        self._readback_last = 0.
        self._readback_value = None
        self._vg = vg
        self.pad = backend if backend is not None else vg.VX360Gamepad()
        self._clock = clock or time.perf_counter
        self.init_timed_controls()
        self.init_scheduled_turns()
        self._dir = None
        self._dpad_dir = None
        self._last_command = None
        self._last_turn_command=None;self._last_turn_command_at=None
        self._turn_reports = deque(maxlen=12)
        self._resource_escape_dir=None;self.resource_escape_events=[]
        self._accel = False
        self._match_accel_hold = False
        self._match_accel_trace = []
        self._match_accel_tries = 0
        self._match_accel_edge_at = 0.
        self._rearm_at = None
        self._rearm_waiting = False
        self._respawn_motion = []
        self.rearm_events = []
        self._a_released_at = float('-inf')
        self._mash_last = float('-inf')
        # A 30 ms pulse can fall entirely between two 15 Hz samples.
        self._pulse_s = max(DIR_PULSE_MS / 1000.0, 1.25 / GAME_HZ)
        self._release_at = None
        self._button_release_at = None
        self._tap_button = None
        self._turn_pending = None
        self._turn_boost_after = 0.0
        self.last_execution = {}
        # Input-effectiveness loop: a turn that the game never acknowledged is
        # re-asserted with a real edge instead of being assumed to have landed.
        self._rekick_at = None
        self._rekick_dir = None
        self.input_resends = 0
        self.input_resend_give_ups = 0
        self.input_resend_events = []

    @_synchronized
    def reset(self):
        self.cancel_boost_sequence()
        self.cancel_scheduled_turn('reset')
        self.cancel_timed_turn('reset')
        self.cancel_combo('reset')
        self.pad.reset()
        self.pad.update()
        self._dpad_dir = None
        self._dir = None
        self._last_command = None
        self._last_turn_command=None;self._last_turn_command_at=None;self._resource_escape_dir=None
        self._turn_reports.clear()
        self._accel = False
        self._match_accel_hold = False
        self._match_accel_trace.clear()
        self._match_accel_tries = 0
        self._rearm_at = None
        self._rearm_waiting = False
        self._respawn_motion = []
        self._a_released_at = self._clock()
        self._release_at = None
        self._button_release_at = None
        self._tap_button = None
        self._turn_pending = None
        self._turn_boost_after = 0.0
        self._rekick_at = None
        self._rekick_dir = None

    @_synchronized
    def cancel_combo(self, reason):
        c=self._combo
        if self._combo_timer is not None:
            self._combo_timer.cancel()
            self._combo_timer=None
        if c is not None:
            # Hand back to the stick in a defined order. On cancellation,
            # neutralise both direction sources before any emergency input.
            if self._dpad_dir is not None:
                if reason=='complete' and c['phase']=='sent':
                    self._push_stick(c['second'])
                    self._dir=c['second'];self._last_command=c['second']
                    self._set_dpad(None)
                else:
                    self._set_dpad(None)
                    self._neutral_stick()
                    self._dir=None;self._last_command=None;self._turn_pending=None
            self.combo_events.append(dict(id=c['id'],event='cancel',reason=reason,at=self._clock()))
        self._combo=None

    @_synchronized
    def start_combo(self, plan, *, captured_at, guard):
        if self._combo is not None or self._dir != tuple(plan['first']):return False
        now=self._clock()
        first_at=now
        if plan.get('resource_only'):
            issued=self.issued_bend()
            if (not issued or tuple(issued['dir'])!=self._dir or
                    tuple(issued.get('cell') or ())!=tuple(plan['corner'])):return False
            first_at=issued['report_at']
        due=first_at+plan['interval']
        if due<=now:return False
        if plan.get('stages'):
            return self._start_triple(plan,captured_at,guard,first_at)
        self.cancel_timed_turn('combo')
        self._combo_seq+=1
        ident=self._combo_seq
        self._combo=dict(id=ident,first=tuple(plan['first']),second=tuple(plan['second']),
                         at=first_at,due=due,captured_at=captured_at,
                         phase='waiting',first_seen=False,plan=plan,accel=self._accel)
        self.combo_events.append(dict(id=ident,event='scheduled',at=now,first_report_at=first_at,
                                      due=due,first=plan['first'],second=plan['second'],
                                      corner=plan.get('corner'),second_corner=plan.get('second_corner')))
        def fire():
            with self._io_lock:
                c=self._combo
                if c is None or c['id']!=ident:return
                actual=self._clock()
                if self._accel!=c['accel']:
                    self.cancel_combo('acceleration_changed');return
                deadline=float(plan.get('max_elapsed_s',.190))
                if actual-c['due']>.035 or actual-captured_at>deadline or not guard():
                    self.cancel_combo('late_or_guard');return
                if plan.get('repeat_direction'):
                    self._push_stick(c['second'])
                    self.combo_events.append(dict(id=ident,event='same_direction_sent',at=self._clock(),
                                                  due=c['due'],direction=c['second']))
                    self._combo=None
                    self._combo_timer=None
                    return
                # Give the D-pad its own second-direction report, then align
                # the stick too. r515 retained Down on the stick while Right
                # was on the D-pad, and the actual snake turned one row late.
                self._set_dpad(c['second']);sent=self._clock()
                self._dir=c['second'];self._last_command=c['second']
                self.note_turn_report(c['second'],sent)
                if 'second_corner' in plan:
                    corner=tuple(plan['second_corner'])
                    self.record_bend({'dir':c['second'],'from':c['first'],'cell':corner,
                                      'corner':tuple(plan.get('second_px') or [(v+.5)*32 for v in corner]),
                                      'at':sent,'issued_speed':plan['speed'],'learn':False},c['second'])
                self._turn_pending=c['second'];c['phase']='sent';c['sent_at']=sent
                c['hold_until']=sent+.24
                self._combo_timer=None
                readback=self.virtual_readback(force=True)
                self.combo_events.append(dict(id=ident,event='second_sent',at=sent,
                                              due=c['due'],direction=c['second'],channel='dpad',
                                              stick_direction=c['first'],readback=readback))
                def reinforce_stick():
                    with self._io_lock:
                        current=self._combo
                        if current is None or current['id']!=ident or current['phase']!='sent':return
                        if self._clock()>current['hold_until'] or not guard():return
                        self._push_stick(current['second'])
                        stamp=self._clock()
                        self.combo_events.append(dict(id=ident,event='second_stick_reinforced',at=stamp,
                            direction=current['second'],channel='stick',
                            elapsed_from_dpad_ms=round((stamp-current['sent_at'])*1000.,3),
                            readback=self.virtual_readback(force=True)))
                        self._combo_timer=None
                follow=threading.Timer(.008,reinforce_stick);follow.daemon=True
                self._combo_timer=follow;follow.start()
        self._combo_timer=threading.Timer(max(0.,due-self._clock()),fire)
        self._combo_timer.daemon=True;self._combo_timer.start()
        return True

    def _start_triple(self, plan, captured_at, guard, first_at):
        self.cancel_timed_turn('triple')
        self._combo_seq+=1
        ident=self._combo_seq
        stages=plan['stages']
        self._combo=dict(id=ident,first=tuple(plan['first']),second=tuple(plan['second']),at=first_at,
                         due=first_at+stages[0]['interval'],captured_at=captured_at,phase='waiting',
                         first_seen=False,plan=plan,accel=self._accel,stage=0)
        self.combo_events.append(dict(id=ident,event='triple_scheduled',at=self._clock(),first_report_at=first_at,
                                      directions=[plan[key] for key in ('first','second','third')],
                                      intervals_ms=[1000.*stage['interval'] for stage in stages],
                                      corners=[plan[key] for key in ('corner','second_corner','third_corner')]))

        def fire():
            with self._io_lock:
                current=self._combo
                if current is None or current['id']!=ident:
                    return
                now=self._clock()
                if (self._accel!=current['accel'] or now-current['due']>.025 or not guard()
                        or now-current['at']+.001>=plan['control_period'] or now-captured_at>plan['max_elapsed_s']):
                    self.cancel_combo('triple_deadline_or_guard');return
                index=current['stage']
                stage=stages[index]
                direction=tuple(stage['direction'])
                incoming=current['first']
                self._set_dpad(direction,align_stick=True)
                sent=self._clock()
                self._dir=self._last_command=direction
                if not stage['repeated']:
                    self.note_turn_report(direction,sent)
                    self.record_bend(dict(dir=direction,**{'from':incoming},cell=tuple(stage['corner']),
                                          corner=tuple(stage['pixel']),at=sent,issued_speed=plan['speed'],learn=False),direction)
                    self._turn_pending=direction
                self.combo_events.append(dict(id=ident,event=('triple_second_sent','triple_third_sent')[index],
                                              at=sent,due=current['due'],direction=direction,repeated=stage['repeated'],
                                              interval_ms=1000.*(sent-current['at']),period_ms=1000.*plan['control_period'],
                                              corner=stage['corner']))
                if index+1==len(stages):
                    self._combo_timer=None
                    if stage['repeated']:
                        self._set_dpad(None)
                        self._combo=None
                    else:
                        current.update(phase='sent',sent_at=sent,hold_until=sent+.24)
                    return
                upcoming=stages[index+1]
                current.pop('first_observed_at',None)
                current.update(first=direction,second=tuple(upcoming['direction']),at=sent,due=sent+upcoming['interval'],
                               first_seen=False,stage=index+1,
                               plan=dict(plan,first=direction,second=tuple(upcoming['direction']),
                                         second_corner=tuple(upcoming['corner']),repeat_direction=upcoming['repeated']))
                arm()

        def arm():
            self._combo_timer=threading.Timer(max(0.,self._combo['due']-self._clock()),fire)
            self._combo_timer.daemon=True
            self._combo_timer.start()

        arm()
        return True

    @_synchronized
    def combo_snapshot(self):
        return dict(state=None if self._combo is None else dict(self._combo),dpad=self._dpad_dir,events=list(self.combo_events[-8:]))

    @_synchronized
    def armed_triple(self, now):
        current=self._combo
        if (current and current['phase']=='waiting' and current['plan'].get('stages')
                and now<current['due']+.025 and now-current['captured_at']<=current['plan']['max_elapsed_s']):
            return current['plan']
        first=self._scheduled_turn
        if first and first.get('combo',{}).get('stages') and now<first['due']+.025:
            return first['combo']
        return None

    @_synchronized
    def virtual_readback(self,force=False):
        now=self._clock()
        if not force and now-self._readback_last<.20:return self._readback_value
        self._readback_last=now
        try:
            if self._readback_index is None:
                if not hasattr(self.pad,'_busp') or not hasattr(self.pad,'_devicep'):return None
                from vgamepad.win import vigem_client
                idx=ctypes.c_ulong()
                status=vigem_client.vigem_target_x360_get_user_index(self.pad._busp,self.pad._devicep,ctypes.byref(idx))
                if status!=0x20000000 or idx.value>=4:return None
                self._readback_index=int(idx.value)
            state=PhysicalPad(self._readback_index).read()
            self._readback_value=dict(index=self._readback_index,at=now,state=state)
        except Exception:
            self._readback_value=None
        return self._readback_value

    def _push_stick(self, d):
        self.pad.left_joystick_float(x_value_float=float(d[0]), y_value_float=float(-d[1]))
        self.pad.update()

    def _neutral_stick(self):
        self.pad.left_joystick_float(x_value_float=0.0, y_value_float=0.0)
        self.pad.update()

    def _set_dpad(self, d, align_stick=False):
        B=self._vg.XUSB_BUTTON
        table={(1,0):B.XUSB_GAMEPAD_DPAD_RIGHT,(-1,0):B.XUSB_GAMEPAD_DPAD_LEFT,
               (0,1):B.XUSB_GAMEPAD_DPAD_DOWN,(0,-1):B.XUSB_GAMEPAD_DPAD_UP}
        for btn in table.values():self.pad.release_button(button=btn)
        if d is not None:self.pad.press_button(button=table[tuple(d)])
        if align_stick and d is not None:
            self.pad.left_joystick_float(x_value_float=float(d[0]),y_value_float=float(-d[1]))
        self.pad.update()
        self._dpad_dir=None if d is None else tuple(d)

    def _push(self, d):
        if USE_DPAD:
            B = self._vg.XUSB_BUTTON
            table = {(1, 0): B.XUSB_GAMEPAD_DPAD_RIGHT, (-1, 0): B.XUSB_GAMEPAD_DPAD_LEFT,
                     (0, 1): B.XUSB_GAMEPAD_DPAD_DOWN, (0, -1): B.XUSB_GAMEPAD_DPAD_UP}
            for btn in table.values():
                self.pad.release_button(button=btn)
            self.pad.press_button(button=table[d])
        else:
            self.pad.left_joystick_float(x_value_float=float(d[0]), y_value_float=float(-d[1]))
        self.pad.update()

    def _release(self):
        if USE_DPAD:
            B = self._vg.XUSB_BUTTON
            for btn in (B.XUSB_GAMEPAD_DPAD_RIGHT, B.XUSB_GAMEPAD_DPAD_LEFT,
                        B.XUSB_GAMEPAD_DPAD_DOWN, B.XUSB_GAMEPAD_DPAD_UP):
                self.pad.release_button(button=btn)
        else:
            self.pad.left_joystick_float(x_value_float=0.0, y_value_float=0.0)
        self.pad.update()

    def hold_dir(self, d):
        """Push the stick (or D-pad) and LEAVE it pushed.  Idempotent."""
        if d is None:
            return
        d = (int(d[0]), int(d[1]))
        if d == self._dir:
            return
        self._push(d)
        self._dir = d

    def release_dir(self):
        """Recentre.  The snake keeps travelling the way it was going."""
        self.cancel_timed_turn('release_direction')
        self.cancel_scheduled_turn('release_direction')
        if self._resource_escape_dir is not None:self._set_dpad(None);self._resource_escape_dir=None
        if self._dir is None:
            return
        self._release()
        self._dir = None
        self._release_at = None

    @_synchronized
    def service(self, now=None):
        """Finish scheduled pulses; call once per control frame (no sleeps)."""
        now = self._clock() if now is None else now
        if self._rearm_at is not None and now >= self._rearm_at:
            self._rearm_at = None
            self.set_accel(True)
            self.rearm_events.append(dict(kind='held',at=now))
        if self._button_release_at is not None and now >= self._button_release_at:
            self.pad.release_button(button=self._tap_button)
            self.pad.update()
            if self._tap_button == self._vg.XUSB_BUTTON.XUSB_GAMEPAD_A:
                self._accel = False
                self._a_released_at = now
            self._tap_button = None
            self._button_release_at = None
        if self._release_at is not None and now >= self._release_at:
            self.release_dir()
        self._service_input_resend(now)

    INPUT_RESEND_AFTER_S = .34
    INPUT_RESEND_LIMIT = 3

    def _service_input_resend(self, now):
        """Make a turn command that never took effect actually arrive.

        `apply_decision` only clears `_turn_pending` once the head's heading has
        changed to the commanded direction, so an unacknowledged turn is a real
        "the game did not see that press" signal (XInput slot, focus, or the edge
        falling between two game samples). It is re-asserted with an actual edge —
        neutral for one game frame, then the direction again — and on the third
        attempt the D-pad channel is asserted alongside the stick. After the
        limit the direction is given up and counted; it is never retried forever.
        """
        if self._rekick_at is not None:
            if now < self._rekick_at:
                return
            self._rekick_at = None
            direction = self._rekick_dir
            self._rekick_dir = None
            if direction is None or self._turn_pending != direction:
                return
            self._push(direction)
            if self.input_resends >= 2:
                self._set_dpad(direction)
            self.input_resends += 1
            self.input_resend_events.append(dict(at=now, direction=list(direction),
                                                 attempt=self.input_resends))
            return
        pending = self._turn_pending
        issued = self._last_turn_command_at
        if pending is None or issued is None:
            return
        if now - issued < self.INPUT_RESEND_AFTER_S:
            return
        if self.input_resends >= self.INPUT_RESEND_LIMIT:
            self._turn_pending = None
            self.input_resend_give_ups += 1
            self.input_resend_events.append(dict(at=now, direction=list(pending),
                                                 attempt='gave_up'))
            return
        self._rekick_dir = (int(pending[0]), int(pending[1]))
        self._rekick_at = now + max(.020, 1.0 / GAME_HZ)
        self._release()

    @staticmethod
    def _direction(d):
        if d is None:
            return None
        d = tuple(d)
        if d not in (UP, DOWN, LEFT, RIGHT):
            raise ValueError('direction must be one cardinal unit vector')
        return d

    @_synchronized
    def set_dir(self, d):
        """Non-blocking sampled pulse, or persistent hold if DIR_HOLD is set."""
        now = self._clock()
        self.service(now)
        d = self._direction(d)
        if d is None:
            self.release_dir()
            return
        if d != self._dir:
            self.hold_dir(d)
            self._release_at = None if DIR_HOLD else now + self._pulse_s
        self._last_command = d

    @_synchronized
    def apply_decision(self, d, accel=False, mash=False, *, observed_dir=None,
                       turn_ready=True, evidence=True, now=None,
                       fixed_accel=None, preserve_accel=False,observed_at=None,observed_reliable=True,force_escape=False,
                       steering_delay_s=0.,timing_key=None,bend=None):
        """Execute a decision without blocking the perception loop.

        Adaptive acceleration releases A for turns.  fixed_accel=True/False
        instead keeps A in one state while the match is active.  A brief loss
        of visual evidence may release the stick without changing that state.
        turn_ready=False defers a planned turn until the pixel head reaches its
        waypoint; callers must provide that spatial condition.
        """
        now = self._clock() if now is None else now
        self.service(now)
        if not evidence:
            self.cancel_boost_sequence()
            self.cancel_combo('no_evidence')
            if preserve_accel:
                self.release_dir()
                self._last_command = None
                self._turn_pending = None
            else:
                self.reset()
            self.last_execution = dict(dir=None, accel=self._accel, pending=None,
                                       reason='no_game_evidence')
            return self.last_execution
        d = self._direction(d)
        observed_dir = self._direction(observed_dir)
        if observed_reliable:self.observe_timed_turn(observed_dir,observed_at,now)
        if force_escape and d is not None:
            self.cancel_scheduled_turn('resource_escape')
            self.cancel_combo('resource_escape');self.cancel_timed_turn('resource_escape')
            if fixed_accel is not None:self.set_accel(fixed_accel)
            if self._resource_escape_dir!=d:
                self._set_dpad(None);self._push_stick(d);self._set_dpad(d)
                self.note_turn_report(d)
                self.resource_escape_events.append(dict(at=self._clock(),direction=d,channels=['stick','dpad']))
            self._resource_escape_dir=d;self._dir=d;self._last_command=d;self._turn_pending=d;self._release_at=None
            self.last_execution=dict(dir=d,accel=self._accel,pending=d,reason='resource_perpendicular_escape')
            return self.last_execution
        if self._resource_escape_dir is not None:
            self._set_dpad(None);self._resource_escape_dir=None
        issued=self.issued_bend() if timing_key else None
        if issued and observed_at is not None and d is not None and now-issued['report_at']<.22:
            pre_report=observed_at<issued['report_at']
            waiting=(observed_reliable and observed_dir==issued['from'] and d==issued['dir'])
            if pre_report or waiting:
                if fixed_accel is not None:self.set_accel(fixed_accel)
                self.last_execution=dict(dir=self._dir,accel=self._accel,pending=issued['dir'],reason='await_issued_bend')
                return self.last_execution
        scheduled=self._scheduled_turn
        if scheduled is not None:
            if d==scheduled['direction'] and observed_reliable and observed_dir==d:
                self.cancel_scheduled_turn('already_observed')
            elif d==scheduled['direction']:
                if fixed_accel is not None:self.set_accel(fixed_accel)
                old=scheduled.get('bend') or {}
                fresh=(bend and bend.get('dir')==d and observed_reliable and observed_dir==bend.get('from')
                       and observed_at is not None and observed_at>scheduled['captured_at'])
                moved=fresh and bend.get('cell')!=old.get('cell')
                revise=fresh and abs((now+steering_delay_s)-scheduled['due'])>.012
                if moved or revise:
                    self.cancel_scheduled_turn('new_corner' if moved else 'fresh_eye_eta')
                else:
                    self.last_execution=dict(dir=self._dir,accel=self._accel,pending=d,reason='scheduled_turn_wait')
                    return self.last_execution
            else:
                self.cancel_scheduled_turn('new_direction')
        c=self._combo
        if c is not None:
            stamp=now if observed_at is None else observed_at
            if observed_reliable and observed_dir==c['first'] and c['at']<=stamp<=now+.005 and 'first_observed_at' not in c:
                c['first_observed_at']=stamp
                self.combo_events.append(dict(id=c['id'],event='first_visual_ack',at=now,observed_at=stamp,
                    capture_delay_ms=round((stamp-c['at'])*1000.,3),direction=c['first']))
            if (observed_reliable and c['phase']=='sent' and observed_dir==c['second']
                    and 'first_observed_at' in c and c['sent_at']<=stamp<=now+.005 and 'second_observed_at' not in c):
                c['second_observed_at']=stamp
                self.combo_events.append(dict(id=c['id'],event='second_visual_ack',at=now,observed_at=stamp,
                    capture_delay_ms=round((stamp-c['sent_at'])*1000.,3),direction=c['second']))
            if 'first_observed_at' in c:c['first_seen']=True
            if d is None:
                self.cancel_combo('no_direction')
            elif c['phase']=='waiting':
                d=c['first']
            elif now<c['hold_until'] and 'second_observed_at' not in c:
                d=c['second']
            else:
                self.cancel_combo('complete')
        if d is None:
            if preserve_accel:
                # An explicit slowdown still applies even if there is no
                # safe steering direction. Preserve only when unspecified.
                if fixed_accel is not None:self.set_accel(fixed_accel)
                self.release_dir()
                self._last_command = None
                self._turn_pending = None
            else:
                self.reset()
            self.last_execution = dict(dir=None, accel=self._accel, pending=None,
                                       reason='no_direction')
            return self.last_execution
        if fixed_accel is not None:
            mash = False
            self.set_accel(fixed_accel)
        confirmed = (observed_reliable and self._turn_pending is not None and observed_dir == self._turn_pending
                and (observed_at is None or self._last_turn_command_at is None
                     or observed_at >= self._last_turn_command_at))
        if confirmed:
            self._turn_pending = None
            self.input_resends = 0
        locked = (self._release_at is not None and now < self._release_at)
        if locked and self._dir is not None and d != self._dir:
            d = self._dir
        measured = observed_dir if observed_reliable else None
        turning = d != (measured or self._last_command)
        if turning and not turn_ready:
            if fixed_accel is None:
                self.set_accel(False)
            self.last_execution = dict(dir=self._last_command, accel=self._accel,
                                       pending=d, reason='await_waypoint')
            return self.last_execution
        if (turning and self.resource_dual_enabled and .008<=steering_delay_s<=.350 and self._combo is None
                and (d!=self._last_command or self._dir is None)):
            self.schedule_first_turn(d,float(steering_delay_s),observed_at if observed_at is not None else now,timing_key,bend)
            self.last_execution=dict(dir=self._dir,accel=self._accel,pending=d,reason='scheduled_turn_wait')
            return self.last_execution
        if turning:
            if self._turn_pending != d:
                self._turn_boost_after = now + self._pulse_s
                self.input_resends = 0          # a new command, a new attempt budget
            self._turn_pending = d
        boost = (bool(fixed_accel) if fixed_accel is not None else
                 bool(accel and not turning and self._turn_pending is None
                      and now >= self._turn_boost_after and not mash))
        # Update A first, even when it was held on the previous frame.
        if not (mash and self._tap_button == self._vg.XUSB_BUTTON.XUSB_GAMEPAD_A):
            self.set_accel(boost)
        new_direction=d != self._last_command or (self._turn_pending is not None and self._dir is None)
        if new_direction:
            if self._combo is None:self.cancel_timed_turn('direction_change')
            self.hold_dir(d)
            if turning:
                self.note_turn_report(d)
                self.record_bend(bend,d)
            self._release_at = None if DIR_HOLD else now + self._pulse_s
            if turning and self.resource_dual_enabled and self._combo is None:self.start_timed_turn(d)
        self._last_command = d
        if mash:
            self.mash_accel(now=now)
        self.last_execution = dict(dir=d, accel=self._accel,
                                   pending=self._turn_pending,
                                   reason='turn_pending' if self._turn_pending else
                                          'turn_confirmed' if confirmed else 'applied')
        return self.last_execution

    @_synchronized
    def note_turn_report(self,direction,at=None):
        stamp=self._clock() if at is None else at
        self._last_turn_command,self._last_turn_command_at=tuple(direction),stamp
        self._turn_reports.append((stamp,tuple(direction)))

    @_synchronized
    def turn_reports(self):
        return tuple(self._turn_reports)

    @_synchronized
    def issued_turn(self):
        return self._last_turn_command,self._last_turn_command_at

    @_synchronized
    def scheduled_leg(self):
        turn=self._scheduled_turn
        return (turn['id'],turn['direction'],turn['due'],turn['captured_at']) if turn else None

    @_synchronized
    def apply_continuity(self, direction, *, fixed_accel, captured_at, known_turn, keep_schedule=None):
        # A timer may have submitted a different command while vision ran.
        if self.issued_turn()!=known_turn:
            direction=keep_schedule=None
        self.cancel_combo('uncertain_head')
        scheduled=self._scheduled_turn
        if scheduled is not None:
            scheduled.pop('combo',None)
            if scheduled['id']==keep_schedule:
                if fixed_accel is not None:self.set_accel(fixed_accel)
                self.last_execution=dict(dir=self._dir,accel=self._accel,pending=scheduled['direction'],
                                         reason='verified_schedule_retained')
                return self._dir or scheduled['direction']
            if direction==scheduled['direction'] and self._clock()<scheduled['due']:
                direction=None
            self.cancel_scheduled_turn('unverified_route')
        if direction is None:
            self.apply_decision(None, evidence=False, preserve_accel=True)
            if fixed_accel is not None:self.set_accel(fixed_accel)
            return None
        result=self.apply_decision(direction, self._accel, observed_at=captured_at,
                                   observed_reliable=False, fixed_accel=fixed_accel, preserve_accel=True)
        return result['dir']

    @_synchronized
    def set_accel(self, on):
        """Button A.  Holding A gives speed AND leaks a bean from the tail about
        every 5.7 s (measured: +0.375 beans/s with A held vs +0.200 without)."""
        on = self._match_accel_hold or bool(on)
        if on and self._rearm_waiting:
            return
        if on and self._rearm_at is not None and self._clock() < self._rearm_at:
            return
        if on == self._accel:
            return
        B = self._vg.XUSB_BUTTON
        if on:
            self.pad.press_button(button=B.XUSB_GAMEPAD_A)
        else:
            self.pad.release_button(button=B.XUSB_GAMEPAD_A)
        self.pad.update()
        self._accel = on
        if not on:
            self._a_released_at = self._clock()

    @_synchronized
    def cancel_boost_sequence(self):
        if self._boost_timer is not None:
            self._boost_timer.cancel()
        self._boost_timer = None
        self._boost_transition = None

    @_synchronized
    def schedule_boost_sequence(self, pressed, period):
        first, second = pressed
        if first == second or self._accel != first or not .035 <= period <= .160:
            self.cancel_boost_sequence()
            return
        if self._boost_transition == pressed:
            return
        self.cancel_boost_sequence()
        self._boost_transition = pressed
        due = self._clock() + period

        def fire():
            with self._io_lock:
                if self._boost_timer is not timer:
                    return
                self._boost_timer = None
                self._boost_transition = None
                if self._accel == first and self._clock()-due <= .025 and self._timed_guard():
                    self.set_accel(second)
                    if self._accel != first:
                        self.cancel_scheduled_turn('acceleration_changed')

        timer = threading.Timer(period, fire)
        timer.daemon = True
        self._boost_timer = timer
        timer.start()

    @_synchronized
    def hold_match_accel(self):
        if self._match_accel_hold:
            return
        if self._tap_button == self._vg.XUSB_BUTTON.XUSB_GAMEPAD_A:
            self._tap_button = None
            self._button_release_at = None
            # The scheduled menu release has been cancelled; the report now
            # belongs to the held in-round accelerator state.
            self._accel = True
        self.rearm_match_accel()

    @_synchronized
    def rearm_match_accel(self, wait_for_motion=False, retry=False):
        """Reassert the A edge at entry or respawn, keeping tactical releases disabled."""
        self._match_accel_hold = False
        self._match_accel_trace.clear()
        self._match_accel_tries = self._match_accel_tries+1 if retry else 0
        self._match_accel_edge_at = self._clock()
        self.rearm_accel(wait_for_motion=wait_for_motion, release_seconds=.08)
        self._match_accel_hold = True

    @_synchronized
    def note_match_respawn(self):
        """Keep A held through whiteout and accept new speed evidence for this life."""
        self._match_accel_trace.clear()
        self._match_accel_tries = 0

    @_synchronized
    def verify_match_accel(self, stamp, point, direction):
        """Detect ordinary-speed straight motion despite an already held A report."""
        if not self._match_accel_hold or not self._accel or direction is None or point is None:
            self._match_accel_trace.clear()
            return
        trace = self._match_accel_trace
        direction = tuple(direction)
        point = tuple(point)
        axis = 0 if direction[0] else 1
        if trace and (stamp-trace[-1][0] > .22 or direction != trace[-1][2] or
                      abs(point[1-axis]-trace[-1][1][1-axis]) > 4):
            trace.clear()
        trace.append((stamp, point, direction))
        while trace and stamp-trace[0][0] > .65:
            trace.pop(0)
        elapsed = stamp-trace[0][0]
        if (elapsed < .40 or self._rearm_at is not None or self._rearm_waiting or
                self._clock()-self._match_accel_edge_at < .85 or self._match_accel_tries >= 2):
            return
        rate = (point[axis]-trace[0][1][axis])*direction[axis]/elapsed
        if 100 <= rate <= 220:
            self.rearm_events.append(dict(kind='verified_slow_repress', at=self._clock(),
                                          measured_px_s=round(rate, 2)))
            self.rearm_match_accel(retry=True)

    @_synchronized
    def stop_accel_schedule(self):
        self._rearm_at = None
        self._rearm_waiting = False
        self._respawn_motion = []
        self.set_accel(False)

    @_synchronized
    def rearm_accel(self,wait_for_motion=False,release_seconds=None):
        """Release before pressing A; respawn retains its motion gate."""
        if self._match_accel_hold:
            return
        self.set_accel(False)
        self._rearm_waiting=wait_for_motion
        self._respawn_motion=[]
        delay=max(.70,10./GAME_HZ) if release_seconds is None else max(.05,float(release_seconds))
        self._rearm_at=None if wait_for_motion else self._clock()+delay
        self.rearm_events.append(dict(kind='wait_motion' if wait_for_motion else 'release',at=self._clock()))

    @_synchronized
    def confirm_respawn_motion(self,red,allowed,now):
        """Fresh slit eyes and consecutive observed movement end the spawn wait."""
        if not self._rearm_waiting:return False
        if (not allowed or red is None or not red.alive or red.head_px is None
                or red.eye_state not in ('normal','item') or red.head_age!=0):
            self._respawn_motion=[]
            return False
        point=tuple(red.head_px)
        if self._respawn_motion:
            stamp,previous=self._respawn_motion[-1]
            distance=sum(abs(point[i]-previous[i]) for i in (0,1))
            if now-stamp>.35 or distance>64:self._respawn_motion=[]
            elif distance<3:return False
        self._respawn_motion.append((now,point))
        self._respawn_motion=self._respawn_motion[-3:]
        if len(self._respawn_motion)>=3 and now-self._respawn_motion[0][0]>=.12:
            self._rearm_waiting=False
            delay=float(getattr(self,"resource_respawn_delay",max(.70,10./GAME_HZ)))
            self._rearm_at=self._clock()+delay
            self.rearm_events.append(dict(kind='motion_confirmed_release',release_seconds=delay,at=self._clock(),
                                          press_due=self._rearm_at))
            return True
        return False

    @_synchronized
    def tap(self, name, hold_ms=110):
        """Press and release one named button.

        Needed to drive the game's own menus (A leaves the result screen, X starts
        matchmaking) so a run does not depend on a human being there.  Named rather
        than raw so the call sites read as what they do.
        """
        B = self._vg.XUSB_BUTTON
        table = {"a": B.XUSB_GAMEPAD_A, "b": B.XUSB_GAMEPAD_B, "x": B.XUSB_GAMEPAD_X,
                 "y": B.XUSB_GAMEPAD_Y, "start": B.XUSB_GAMEPAD_START,
                 "back": B.XUSB_GAMEPAD_BACK,
                 "lb": B.XUSB_GAMEPAD_LEFT_SHOULDER,
                 "rb": B.XUSB_GAMEPAD_RIGHT_SHOULDER}
        btn = table.get(name.lower())
        if btn is None:
            return False
        now = self._clock()
        self.service(now)
        if self._button_release_at is not None:
            return False
        self.pad.press_button(button=btn)
        self.pad.update()
        self._tap_button = btn
        self._button_release_at = now + max(hold_ms / 1000.0, self._pulse_s)
        if name.lower() == 'a':
            self._accel = True
        return True

    @_synchronized
    def mash_accel(self, force=False, now=None):
        """Schedule one sampled A press and a full sampled release interval."""
        now = self._clock() if now is None else now
        self.service(now)
        interval = max(MASH_MIN_INTERVAL, self._pulse_s + 1.0 / GAME_HZ)
        if self._button_release_at is not None:
            return False
        if not force and now - self._mash_last < interval:
            return False
        if now - self._a_released_at < 1.0 / GAME_HZ:
            return False
        # A genuinely new edge is required; holding A is not a mash.
        if self._accel:
            self.set_accel(False)
            self._mash_last = now
            return False
        B = self._vg.XUSB_BUTTON
        self.pad.press_button(button=B.XUSB_GAMEPAD_A)
        self.pad.update()
        self._accel = True
        self._tap_button = B.XUSB_GAMEPAD_A
        self._button_release_at = now + self._pulse_s
        self._mash_last = now
        return True


# ========================================================== physical pad
class XInputState(ctypes.Structure):
    _fields_ = [("dwPacketNumber", wintypes.DWORD),
                ("wButtons", wintypes.WORD),
                ("bLeftTrigger", ctypes.c_ubyte),
                ("bRightTrigger", ctypes.c_ubyte),
                ("sThumbLX", ctypes.c_short),
                ("sThumbLY", ctypes.c_short),
                ("sThumbRX", ctypes.c_short),
                ("sThumbRY", ctypes.c_short)]


_BTN = {"dpad_up": 0x0001, "dpad_down": 0x0002, "dpad_left": 0x0004, "dpad_right": 0x0008,
        "start": 0x0010, "back": 0x0020, "left_thumb": 0x0040, "right_thumb": 0x0080,
        "left_shoulder": 0x0100, "right_shoulder": 0x0200,
        "a": 0x1000, "b": 0x2000, "x": 0x4000, "y": 0x8000}


class PhysicalPad:
    """Reads the human's real controller through XInput."""

    def __init__(self, index=0):
        self.index = index
        self.dll = None
        for name in ("xinput1_4.dll", "xinput1_3.dll", "xinput9_1_0.dll"):
            try:
                self.dll = ctypes.windll.LoadLibrary(name)
                break
            except OSError:
                continue
        if self.dll is None:
            raise RuntimeError("no XInput DLL available")

    def read(self):
        st = XInputState()
        rc = self.dll.XInputGetState(ctypes.c_uint(self.index), ctypes.byref(st))
        if rc != 0:
            return None
        btns = {k: bool(st.wButtons & v) for k, v in _BTN.items()}
        lx = st.sThumbLX / 32767.0
        ly = st.sThumbLY / 32767.0
        dead = 0.25
        if abs(lx) < dead:
            lx = 0.0
        if abs(ly) < dead:
            ly = 0.0
        d = None
        if abs(lx) > abs(ly):
            d = (1, 0) if lx > 0 else (-1, 0)
        elif ly != 0:
            # XInput Y is positive upward; screen y grows downward
            d = (0, -1) if ly > 0 else (0, 1)
        return dict(buttons=btns, stick=(round(lx, 3), round(ly, 3)),
                    dir=d, accel=btns["a"],
                    triggers=(st.bLeftTrigger, st.bRightTrigger),
                    right_stick=(round(st.sThumbRX / 32767.0, 3),
                                 round(st.sThumbRY / 32767.0, 3)))


if __name__ == "__main__":
    p = PhysicalPad()
    print("reading physical pad for 5 s (Ctrl+C to stop) ...")
    t0 = time.time()
    while time.time() - t0 < 5:
        s = p.read()
        if s is None:
            print("  no controller on index 0"); time.sleep(0.5); continue
        held = [k for k, v in s["buttons"].items() if v]
        print(f"  dir={s['dir']} stick={s['stick']} accel={s['accel']} held={held}")
        time.sleep(0.2)
