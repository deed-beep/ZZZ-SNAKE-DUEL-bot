"""Long-body policy hooks; the r179 pixel steering/timing stays unchanged."""
from collections import deque
from policy_clear_route import Policy as BaselinePolicy, OPPOSITE
import time
import math
from copy import copy
from causal_planner import tail_witness
from sweep_planner import walk
from config import CELL
from long_strategy_geometry import chamber,head_crossing
from ball_memory import predict, recent


def nearby_ball(head_px, balls, now):
    if head_px is None:return False
    for ball in balls:
        if not recent(ball,now):continue
        # Include near-future motion and uncertainty, since a ball can change
        # speed or briefly disappear behind another sprite.
        for horizon in (0.,.25,.5):
            center,uncertainty=predict(ball,now,horizon)
            if math.dist(head_px,center)<=5*CELL+uncertainty:return True
    return False


class Policy(BaselinePolicy):
    variant=BaselinePolicy.variant+'+long_escape_fallback_and_late_protect'

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.long_active=False
        self._long_lengths=deque(maxlen=3)
        self._long_hints=[]
        self._strategy_now=0.
        self._strategy_elapsed=0.
        self._long_priority=False
        self._long_head_conflicts=0
        self._long_slow_until=0.
        self._long_slow_info={}

    def decide(self,st,belief=None):
        self._strategy_now=float(st.get('t',0.))
        self._strategy_elapsed=float(st.get('match_elapsed')or 0.)
        result=super().decide(st,belief)
        self._update_long_slow(st,result)
        self.last.update(long_slow=bool(self._strategy_now<self._long_slow_until),
            long_slow_info=dict(self._long_slow_info),long_strategy_active=bool(self.long_active),
            long_survival_priority=bool(self._long_priority),long_escape_hints=len(self._long_hints),
            long_head_conflicts=int(self._long_head_conflicts))
        return result

    def _update_long_slow(self,st,result):
        self._long_slow_info={}
        if not self.long_active:
            self._long_slow_until=0.;return
        red=st['snakes'].get('red');path=self.last.get('route') or []
        if red is None or red.head_cell is None:return
        working=copy(red)
        working.path=list(self.last.get('policy_body_path') or [])
        working.path_trust=self.last.get('path_trust','uncertain')
        working.head_cell=self.last.get('head',red.head_cell)
        working.length=int(self.last.get('length',red.length))
        working.cells=set(red.cells)|set(self.body_history.occupied(working.length))
        why=result[3] if result and len(result)>3 else ''
        stacked=bool(getattr(self.follower,'fast_active',False))
        ball_near=nearby_ball(red.head_px,getattr(self,'_ball_motion',[]),self._strategy_now)
        risky=(ball_near or why=='trapped' or (stacked and why in ('emergency_partial','buffer_immediate_escape','buffer_escape_commit')))
        area=exits=None;near_tail=False
        if len(path)>=2:
            prefix=list(path[:min(5,len(path))])
            area,exits,near_tail=chamber(prefix,working,self._last_hard,self._geometry_growth,self._food)
            # Narrow, constrained regions are measured estimates, not proof of
            # a dead end or a prediction that an unseen tail has vacated.
            # Local area remains diagnostic; it alone no longer forces slow.
        if risky:self._long_slow_until=max(self._long_slow_until,self._strategy_now+(.75 if ball_near else .55))
        self._long_slow_info=dict(reason=why,area=area,exits=exits,near_tail=near_tail,
                                  risky=bool(risky),stacked=stacked,ball_near=bool(ball_near),until=self._long_slow_until)

    def _decision_state(self,st,belief):
        ds=super()._decision_state(st,belief)
        raw=st['snakes'].get('red')
        if raw is not None and raw.head_age==0:
            self._long_lengths.append(int(ds['length']))
            if sum(n>=35 for n in self._long_lengths)>=2:
                self.long_active=True
            # Actual losses can occur in head contact; do not keep long-only
            # strategy on a measured short snake after a sustained collapse.
            if len(self._long_lengths)==3 and max(self._long_lengths)<30:
                self.long_active=False
        self._long_priority=self.long_active and self._strategy_elapsed>=45.
        return ds

    def _rank_actual_approaches(self,*args,**kwargs):
        ranked=super()._rank_actual_approaches(*args,**kwargs)
        if self._long_priority:
            ranked=[row for row in ranked if row[1][0]=='dia']
        if not self.long_active or not ranked:return ranked
        red,hard=args[1],args[2]
        budget=time.perf_counter()+.003
        adjusted=[];details=[]
        for cost,candidate,path in ranked:
            area=exits=None;tail=False;penalty=0.
            if time.perf_counter()<budget:
                area,exits,tail=chamber(path,red,hard,self._geometry_growth,self._food)
                # A long snake must not enter a small one-exit pocket just
                # to collect food. Unordered bodies remain conservatively solid.
                if exits<=1 and area<min(64,max(28,red.length)):
                    details.append(dict(kind=candidate[0],cell=candidate[2],steps=len(path)-1,
                                        rejected='long_narrow',chamber=area,outlets=exits))
                    continue
            adjusted.append((cost+penalty,candidate,path))
            details.append(dict(kind=candidate[0],cell=candidate[2],steps=len(path)-1,
                cost=round(float(cost+penalty),3),chamber=area,outlets=exits,tail_contact=bool(tail)))
        adjusted.sort(key=lambda row:row[0]);self._candidate_review=details
        return adjusted

    def _route_safe(self,path,red,hard,growth):
        if not super()._route_safe(path,red,hard,growth):return False
        if self.long_active and head_crossing(path,red.head_px,self.follower.speed_s,
                                            self._opponent_heads,self._strategy_now):
            self._long_head_conflicts+=1
            return False
        return True

    def _pickup_escape(self,path,red,hard,growth,**kwargs):
        result=super()._pickup_escape(path,red,hard,growth,**kwargs)
        if self.long_active and result and kwargs.get('return_route'):
            # This is a fallback, not a command to follow the entire witness.
            # A fresh safe pickup still takes priority outside the final window.
            hint=[tuple(c)for c in result]
            self._long_hints=[(t,r)for t,r in self._long_hints
                              if self._strategy_now-t<4. and r!=hint][-3:]
            self._long_hints.append((self._strategy_now,hint))
        return result

    def _survive(self,red,hard):
        if self.long_active:
            # Only a complete, trusted head-to-tail sequence permits release
            # times; a guessed or occluded tail is never treated as already free.
            if red.path_trust=='ordered' and red.path and tuple(red.path[0])==tuple(red.head_cell):
                segment=max(1,min(3,math.ceil(self.follower.route_speed_s*self.follower.lead_s/CELL)))
                axis=0 if self._heading and self._heading[0] else 1
                remain=(((red.head_cell[axis]+.5)*CELL-red.head_px[axis])*self._heading[axis]) if self._heading else 0.
                initial=max(0,min(4,math.ceil((self.follower.speed_s*self.follower.lead_s-8-remain)/CELL)))
                tail=tail_witness([red.head_cell],red.path,self._heading,hard,
                                  growth=self._geometry_growth,segment=segment,initial=initial,limit=650)
                if tail and len(tail)>=2 and walk(red.path,tail,self._geometry_growth,self._food) is not None and self._route_safe(tail,red,hard,self._geometry_growth):
                    self._survival_route=tail
                    return tail,'long_follow_tail'
            for at,hint in reversed(self._long_hints):
                if self._strategy_now-at>4. or red.head_cell not in hint:continue
                route=hint[hint.index(red.head_cell):]
                if len(route)<4:continue
                first=(route[1][0]-route[0][0],route[1][1]-route[0][1])
                if first==OPPOSITE.get(self._heading):continue
                if self._route_safe(route,red,hard,self._geometry_growth):
                    self._survival_route=route
                    return route,'long_escape_rechecked'
        return super()._survive(red,hard)
