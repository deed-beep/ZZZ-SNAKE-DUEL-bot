"""Millisecond stick/D-pad cooperation, independent of recording FPS."""
import threading

class TimedDirections:
    def init_timed_controls(self):
        self._latency_report = None
        self.resource_dual_enabled=False;self.resource_dual_delay_s=.008
        self._timed_seq=0;self._timed_state=None;self._timed_ack=None
        self._timed_timers=[];self._timed_events=[];self._timed_guard=lambda:False

    def enable_timed_controls(self,guard):
        with self._io_lock:
            self.resource_dual_enabled=True;self._timed_guard=guard
            self._pulse_s=.050

    def cancel_timed_turn(self,reason):
        with self._io_lock:
            for timer in getattr(self,'_timed_timers',[]):timer.cancel()
            self._timed_timers=[]
            state=getattr(self,'_timed_state',None)
            if state is not None:
                if self._combo is None and self._dpad_dir==state['direction']:self._set_dpad(None)
                self._timed_events.append(dict(event='cancel',reason=reason,id=state['id'],at=self._clock()))
            self._timed_state=None;self._timed_ack=None

    def observe_timed_turn(self,direction,observed_at,now):
        with self._io_lock:
            ack=self._timed_ack
            if ack is None:return
            stamp=now if observed_at is None else observed_at
            if direction==ack['direction'] and ack['stick_at']<=stamp<=now+.005:
                self._timed_events.append(dict(event='visual_ack',id=ack['id'],at=now,observed_at=stamp,
                    capture_delay_ms=round((stamp-ack['stick_at'])*1000.,3),direction=direction,
                    stick_at=ack['stick_at'],dpad_at=ack.get('dpad_at')))
                self._timed_ack=None
            elif now-ack['stick_at']>.8:self._timed_ack=None

    def start_timed_turn(self,direction):
        with self._io_lock:
            if not self.resource_dual_enabled or self._combo is not None:return False
            delay=max(.008,float(self.resource_dual_delay_s))
            if delay>.250:return False
            self.cancel_timed_turn('new_direction');self._timed_seq+=1
            now=self._clock();ident=self._timed_seq
            # The caller has already submitted this stick report to Windows.
            self._latency_report=(ident,self._last_turn_command_at,tuple(direction),self._combo_seq)
            state=dict(id=ident,direction=tuple(direction),stick_at=now,due=now+delay,delay_ms=round(delay*1000.,3))
            self._timed_state=state;self._timed_ack=dict(state)
            self._timed_events.append(dict(event='stick_sent',at=now,**state))
            def send():
                with self._io_lock:
                    current=self._timed_state
                    if current is None or current['id']!=ident or self._combo is not None:return
                    actual=self._clock()
                    if actual-current['due']>.025 or not self._timed_guard():
                        self.cancel_timed_turn('late_or_guard');return
                    self._set_dpad(tuple(direction));at=self._clock();current['dpad_at']=at
                    if self._timed_ack and self._timed_ack['id']==ident:self._timed_ack['dpad_at']=at
                    self._timed_events.append(dict(event='dpad_sent',id=ident,at=at,direction=tuple(direction),
                        due=current['due'],jitter_ms=round((at-current['due'])*1000.,3)))
                    def release():
                        with self._io_lock:
                            current=self._timed_state
                            if current is None or current['id']!=ident:return
                            if self._combo is None and self._dpad_dir==tuple(direction):self._set_dpad(None)
                            self._timed_events.append(dict(event='dpad_released',id=ident,at=self._clock()))
                            self._timed_state=None;self._timed_timers=[]
                    timer=threading.Timer(.050,release);timer.daemon=True;self._timed_timers.append(timer);timer.start()
            timer=threading.Timer(delay,send);timer.daemon=True;self._timed_timers.append(timer);timer.start()
            return True

    def latency_input(self):
        with self._io_lock:
            sample=self._latency_report
            if sample and (not sample[1] or sample[1]!=self._last_turn_command_at
                           or self._combo is not None or sample[3]!=self._combo_seq
                           or self._resource_escape_dir is not None):
                sample=None
            return sample,self._accel

    def timed_snapshot(self):
        with self._io_lock:
            return dict(enabled=self.resource_dual_enabled,state=dict(self._timed_state) if self._timed_state else None,
                        events=list(self._timed_events[-24:]))
