"""Deliver a first turn at a wall-clock deadline between visual observations."""
import threading

class ScheduledTurns:
    def init_scheduled_turns(self):
        self._scheduled_turn=None;self._scheduled_timer=None;self._scheduled_seq=0;self.scheduled_events=[]
        self._issued_bend=None

    def record_bend(self,plan,direction):
        self._issued_bend=(dict(plan,report_at=self._last_turn_command_at)
                           if plan and tuple(plan.get('dir',()))==direction else None)

    def issued_bend(self):
        with self._io_lock:
            bend=self._issued_bend
            if bend and bend['report_at']==self._last_turn_command_at:
                return dict(bend)
    def cancel_scheduled_turn(self,reason):
        with self._io_lock:
            if self._scheduled_timer:self._scheduled_timer.cancel()
            if self._scheduled_turn:self.scheduled_events.append(dict(event='cancel',reason=reason,at=self._clock(),id=self._scheduled_turn['id']))
            self._scheduled_turn=None;self._scheduled_timer=None
    def retime_actuation(self,clock,mode,prior_ms,applied_ms):
        with self._io_lock:
            current=self._scheduled_turn
            delta=(applied_ms-prior_ms)/1000.
            if not current or current.get('timing_key')!=(clock,mode) or abs(delta)<.003:return
            delay=max(0.,current['due']-self._clock()-delta)
            self.cancel_scheduled_turn('live_actuation_update')
            self.schedule_first_turn(current['direction'],delay,current['captured_at'],(clock,mode),current.get('bend'))
            updated=self._scheduled_turn
            updated['at']=current['at']
            if current.get('combo'):
                updated['combo']=current['combo']
                updated['combo_guard']=current['combo_guard']

    def schedule_first_turn(self,direction,delay,captured_at,timing_key=None,bend=None):
        with self._io_lock:
            current=self._scheduled_turn
            if current and current['direction']==direction:return True
            self.cancel_scheduled_turn('replace')
            now=self._clock();self._scheduled_seq+=1
            state=dict(id=self._scheduled_seq,direction=direction,at=now,due=now+delay,captured_at=captured_at,delay_ms=round(delay*1000,3),timing_key=timing_key,bend=dict(bend) if bend else None)
            self._scheduled_turn=state;self.scheduled_events.append(dict(state,event='scheduled'))
            def fire():
                with self._io_lock:
                    if self._scheduled_turn is not state:return
                    actual=self._clock()
                    if actual-state['due']>.025 or not self._timed_guard():self.cancel_scheduled_turn('late_or_guard');return
                    self._scheduled_turn=None;self._scheduled_timer=None
                    self.cancel_timed_turn('scheduled_first_turn')
                    self.hold_dir(direction);self._last_command=direction;self._turn_pending=direction
                    self.note_turn_report(direction)
                    self.record_bend(state['bend'],direction)
                    self._release_at=None
                    self.scheduled_events.append(dict(event='sent',id=state['id'],at=self._clock(),due=state['due'],
                                                     direction=direction,jitter_ms=round((actual-state['due'])*1000,3)))
                    self.resource_dual_delay_s=.008;self.start_timed_turn(direction)
                    if state.get('combo'):
                        cp=dict(state['combo']);cp['max_elapsed_s']+=max(0.,state['due']-state['at'])
                        self.start_combo(cp,captured_at=captured_at,guard=state['combo_guard'])
            timer=threading.Timer(delay,fire);timer.daemon=True;self._scheduled_timer=timer;timer.start();return True
    def defer_scheduled_combo(self,plan,guard):
        with self._io_lock:
            state=self._scheduled_turn
            if state is None or tuple(plan['first'])!=state['direction']:return False
            state['combo']=plan;state['combo_guard']=guard
            return True
    def scheduled_snapshot(self):
        with self._io_lock:
            state=self._scheduled_turn
            return dict(state={k:v for k,v in state.items() if k not in ('combo_guard',)} if state else None,
                        events=self.scheduled_events[-16:])
