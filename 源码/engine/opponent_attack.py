"""Reach a perpendicular cut before an enemy, then continue through an exit."""
import math,time
import cv2,numpy as np
from collections import deque

DIRS=((1,0),(-1,0),(0,1),(0,-1))
CELL=32
from attack_neck_seal import NeckSealControl

def inside(c):return 0<=c[0]<29 and 0<=c[1]<25

def flood(start,blocked,limit=90):
    seen=set();queue=deque([start])
    while queue and len(seen)<limit:
        c=queue.popleft()
        if c in seen or c in blocked or not inside(c):continue
        seen.add(c)
        queue.extend((c[0]+d[0],c[1]+d[1])for d in DIRS)
    return len(seen)

class AttackMixin(NeckSealControl):
    attack_enabled=True
    attack_min_length=10
    attack_budget_ms=10.
    attack_margin_seconds=.16
    attack_max_steps=4

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self._attack_plan=None;self._attack_info={};self._attack_attempts=0;self._attack_next=0.
        self._pressure_plan=None;self._enclosure_plan=None;self._enclosure_next=0.
        self._contact_pending=None;self._attack_length=0
        from attack_head_pixels import PixelAttackHeads
        self._pixel_heads=PixelAttackHeads()
        self._locked_enemy=None;self._lock_until=0.
        self._close_stats=dict(eligible=0,body_reject=0,exit_reject=0,taken=0)
        self._wrap_state=None
        self._chase_enemy=None;self._chase_until=0.
        self._cage_plan=None
        self._wrap_rejections={}
        from attack_endpoint_heads import EndpointAttackHeads
        self._endpoint_heads=EndpointAttackHeads()
        self._neck_seal_plan=None;self._neck_seal_next=0.;self._seal_cooldowns={}
        self._seal_last_contact=None
        self._seal_stats=dict(searches=0,proposals=0,planned=0,touches=0,aborted=0)
        self._length_gate={}

    def _target_heads(self,st,now):
        eligible={k:h for k,h in self._opponent_heads.items()
                  if self._length_gate.get(k,{}).get('eligible',False)}
        if self._locked_enemy:
            snake=st['snakes'].get(self._locked_enemy)
            if now>self._lock_until or snake is None or len(snake.cells)<3 or self._locked_enemy not in eligible:self._locked_enemy=None
        if self._locked_enemy:
            head=eligible.get(self._locked_enemy)
            return {self._locked_enemy:head}if head else {}
        return eligible

    def _decision_state(self,st,belief):
        ds=super()._decision_state(st,belief);self._attack_length=int(ds['length'])
        self._length_gate={}
        for kind in ('blu','pur'):
            snake=st['snakes'].get(kind)
            visible=len(snake.cells) if snake is not None else 0
            length=int(snake.length) if snake is not None and visible>=3 else None
            eligible=length is not None and self._attack_length>self.attack_min_length and self._attack_length-length<=5
            self._length_gate[kind]=dict(red=self._attack_length,opponent=length,visible_cells=visible,
                eligible=eligible,reason=('unknown' if length is None else 'short_red' if self._attack_length<=self.attack_min_length else 'red_ahead' if self._attack_length-length>5 else 'within_five'))
        return ds

    def _prune_attack_plans(self):
        for attr in ('_attack_plan','_pressure_plan','_enclosure_plan','_cage_plan','_neck_seal_plan','_wrap_state','_contact_pending'):
            plan=getattr(self,attr,None)
            if not plan:continue
            enemy=plan.get('enemy') or (plan.get('info') or {}).get('enemy')
            if enemy and not self._length_gate.get(enemy,{}).get('eligible',False):
                setattr(self,attr,None)
        if self._chase_enemy and not self._length_gate.get(self._chase_enemy,{}).get('eligible',False):
            self._chase_enemy=None;self._chase_until=0.

    def _risk_map(self,st,hard):
        risk=super()._risk_map(st,hard)
        image=st.get('_attack_image')
        if image is not None:
            self._opponent_heads=self._endpoint_heads.update(image,st['snakes'],self._opponent_heads,float(st.get('t',0.)))
        return risk

    def _planning_blocked(self,head,hard):
        if self.attack_enabled and any(v['eligible'] for v in self._length_gate.values()):
            return set(hard)
        return super()._planning_blocked(head,hard)

    def _route_safe(self,path,red,hard,growth):
        if not self.attack_enabled or red.length<=self.attack_min_length:
            return super()._route_safe(path,red,hard,growth)
        from policy_clear_route import Policy as RoutePolicy
        if not RoutePolicy._route_safe(self,path,red,hard,growth):return False
        now=self._strategy_now;speed=max(100.,float(self.follower.speed_s));previous=red.head_px;distance=0.
        for cell in path[1:]:
            point=tuple((v+.5)*CELL for v in cell);segment=sum(abs(point[i]-previous[i])for i in(0,1))
            samples=max(1,int(segment/10)+1)
            for sample in range(1,samples+1):
                eta=(distance+segment*sample/samples)/speed
                if eta>.5:return True
                q=tuple(previous[i]+(point[i]-previous[i])*sample/samples for i in(0,1))
                for kind,h in self._opponent_heads.items():
                    if kind not in('blu','pur')or not 0<=now-h['at']<=.25:continue
                    pixel=h.get('pixel',tuple((v+.5)*CELL for v in h['cell']))
                    age=0. if 'pixel'in h else now-h['at']
                    enemy=tuple(pixel[i]+h['direction'][i]*h['speed']*(age+eta)for i in(0,1))
                    if abs(q[0]-enemy[0])<28 and abs(q[1]-enemy[1])<28:return False
            distance+=segment;previous=point
        return True

    def _contact_safe(self,path,red,hard):
        from policy_clear_route import Policy as RoutePolicy
        # Forecast head paths are timed competition, not permanently occupied
        # cells. Actual bodies and the original moving-ball test stay solid.
        return RoutePolicy._route_safe(self,path,red,hard,self._geometry_growth)

    def _contact_move(self,red,ds,hard,own,st):
        # Growth-first: no independent near-head pursuit or multi-stage wrap.
        return None

    def _legacy_contact_move(self,red,ds,hard,own,st):
        if not self.attack_enabled or red.length<=self.attack_min_length or self._heading not in DIRS:return None
        self._prune_attack_plans()
        now=float(st.get('t',0.));physical=self.collision_cells(st)
        seal=self._neck_seal_move(red,ds,physical,st,now)
        if seal is not None:return seal
        wrap=self._continue_wrap(red,ds,physical,st,now)
        if wrap is not None:return wrap
        pending=self._contact_pending
        if pending and now-pending['at']<=.28 and self._heading!=pending['desired']:
            path=pending['route']
            if red.head_cell in path:
                path=path[path.index(red.head_cell):]
                if len(path)>1 and self._contact_safe(path,red,physical):
                    self._attack_info=dict(pending['info'],contact=True,committed=True)
                    return self._emit(red,ds,pending['desired'],'attack_contact_commit',path,waypoint=pending['waypoint'])
        self._contact_pending=None
        anticipated=self._anticipated_lead_cut(red,ds,physical,st,now)
        if anticipated is not None:return anticipated
        # Reproduce the manual near-head race while the *future* lead is only
        # half to one tile. Trigger before that lead becomes a distant crossing.
        # At high speed an unprojected "turn here" can already be two tiles
        # late. The anticipated variant proves the in-flight corridor first.
        near=self._immediate_lead_cut(red,ds,physical,st,now)if self.follower.speed_s<180. else None
        if near is not None:return near
        candidates=[];speed=max(100.,float(self.follower.speed_s))
        for kind,h in self._target_heads(st,now).items():
            if kind not in('blu','pur')or not 0<=now-h['at']<=.25:continue
            facing=tuple(h['direction'])
            if facing!=self._heading:continue
            enemy=tuple(h.get('pixel',tuple((v+.5)*CELL for v in h['cell'])))
            delta=tuple(red.head_px[i]-enemy[i]for i in(0,1));axis=0 if facing[0]else 1;side=1-axis
            ahead=delta[axis]*facing[axis];lateral=delta[side]
            if not -.1*CELL<=ahead<=2.2*CELL or not .25*CELL<=abs(lateral)<=2.3*CELL:continue
            desired=(0,-1 if lateral>0 else 1)if axis==0 else(-1 if lateral>0 else 1,0)
            center=(red.head_cell[axis]+.5)*CELL
            remaining=(center-red.head_px[axis])*facing[axis]
            advance=max(0,min(2,math.ceil((speed*self.follower.lead_s-remaining-4)/CELL)))
            corner=tuple(red.head_cell[i]+advance*facing[i]for i in(0,1))
            corner_px=tuple((v+.5)*CELL for v in corner)
            enemy_eta=(corner_px[axis]-enemy[axis])*facing[axis]/max(100.,h['speed'])
            along=max(0.,(corner_px[axis]-red.head_px[axis])*facing[axis])
            our_eta=(along+abs(red.head_px[side]-enemy[side]))/speed
            if our_eta+.045>=enemy_eta or enemy_eta>.85:continue
            route=[tuple(red.head_cell[i]+k*facing[i]for i in(0,1))for k in range(advance+1)]
            width=max(2,min(4,int(math.ceil(abs(corner_px[side]-enemy[side])/CELL))+1))
            route.extend(tuple(corner[i]+k*desired[i]for i in(0,1))for k in range(1,width+1))
            if not self._contact_safe(route,red,physical):continue
            exit_route=self._pickup_escape(route,red,physical,0,segment=1,require_tail=False,
                debt=self._geometry_growth,food=self._food,return_route=True)
            if not exit_route:continue
            info=dict(enemy=kind,contact=True,ahead_cells=round(ahead/CELL,3),lateral_cells=round(lateral/CELL,3),
                      our_eta=round(our_eta,3),enemy_eta=round(enemy_eta,3),route=route,refined_head=enemy,corner=corner)
            candidates.append((abs(lateral)+.2*ahead,route,desired,info))
        if not candidates:return None
        _,route,desired,info=min(candidates,key=lambda row:row[0])
        self._attack_info=info;self.follower.turn_pending=None
        pixel=tuple((v+.5)*CELL for v in route[-1])
        direction,_,waypoint=self.follower.command(red.head_px,self._heading,route,('contact',route[-1]),pixel,
            set(DIRS)-{tuple(-v for v in self._heading)})
        if direction==desired:
            self._contact_pending=dict(at=now,desired=desired,route=route,info=info,waypoint=waypoint)
            if self._wrap_state is None:
                self._wrap_state=dict(enemy=info['enemy'],current=desired,remaining=[tuple(-v for v in self._heading),tuple(-v for v in desired)],
                    started=now,issued=now,issue_point=tuple((v+.5)*CELL for v in info['corner']),last_head=tuple(info['refined_head']),last_seen=now)
        return self._emit(red,ds,direction,'attack_contact_'+info['enemy'],route,waypoint=waypoint)

    def _anticipated_lead_cut(self,red,ds,physical,st,now):
        speed=max(100.,float(self.follower.speed_s));heading=self._heading
        axis=0 if heading[0]else 1;side=1-axis
        center=(red.head_cell[axis]+.5)*CELL
        remaining=(center-red.head_px[axis])*heading[axis]
        advance=max(0,min(3,math.ceil((speed*self.follower.lead_s-remaining-4)/CELL)))
        if not advance:return None
        corner=tuple(red.head_cell[i]+advance*heading[i]for i in(0,1))
        corner_px=tuple((v+.5)*CELL for v in corner)
        travel=max(0.,(corner_px[axis]-red.head_px[axis])*heading[axis])/speed
        for kind,h in self._target_heads(st,now).items():
            if kind not in('blu','pur')or not 0<=now-h['at']<=.25 or tuple(h['direction'])!=heading:continue
            enemy=h.get('pixel',tuple((v+.5)*CELL for v in h['cell']))
            lateral=red.head_px[side]-enemy[side]
            current=(red.head_px[axis]-enemy[axis])*heading[axis]
            future=(corner_px[axis]-enemy[axis])*heading[axis]-h['speed']*travel
            if not -CELL<=current<=.45*CELL or not .5*CELL<=abs(lateral)<=1.6*CELL or not .55*CELL<=future<=1.5*CELL:continue
            desired=(0,-1 if lateral>0 else 1)if axis==0 else(-1 if lateral>0 else 1,0)
            our_eta=travel+abs(lateral)/speed;enemy_eta=(corner_px[axis]-enemy[axis])*heading[axis]/max(100.,h['speed'])
            if our_eta+.035>=enemy_eta:continue
            route=[tuple(red.head_cell[i]+k*heading[i]for i in(0,1))for k in range(advance+1)]
            route.extend(tuple(corner[i]+k*desired[i]for i in(0,1))for k in(1,2))
            if not self._contact_safe(route,red,physical):continue
            escape=self._pickup_escape(route,red,physical,0,segment=1,require_tail=True,
                debt=self._geometry_growth,food=self._food,return_route=True)
            if not escape:continue
            info=dict(enemy=kind,contact=True,anticipated=True,current_lead_cells=round(current/CELL,3),
                predicted_lead_cells=round(future/CELL,3),corner=corner,route=route,existing_lead_s=self.follower.lead_s)
            direction,_,waypoint=self.follower.command(red.head_px,heading,route,('anticipated',corner),
                tuple((v+.5)*CELL for v in route[-1]),set(DIRS)-{tuple(-v for v in heading)})
            if direction!=desired:continue
            self._attack_info=info
            self._wrap_state=dict(enemy=kind,current=desired,remaining=[tuple(-v for v in heading),tuple(-v for v in desired)],
                started=now,issued=now,issue_point=corner_px,last_head=tuple(enemy),last_seen=now)
            self._contact_pending=dict(at=now,desired=desired,route=route,info=info,waypoint=waypoint)
            return self._emit(red,ds,desired,'attack_anticipated_'+kind,route,waypoint=waypoint)
        return None

    def _immediate_lead_cut(self,red,ds,physical,st,now):
        speed=max(100.,float(self.follower.speed_s));heading=self._heading
        queued=self.follower.turn_pending;axis=getattr(red,'eye_travel_axis',None)
        if (queued and red.head_age==0 and getattr(red,'head_from_eyes',False)and
                axis in((1,0),(0,1))and tuple(abs(v)for v in queued['dir'])==tuple(axis)):
            heading=tuple(queued['dir'])
        for kind,h in self._target_heads(st,now).items():
            if kind not in('blu','pur')or not 0<=now-h['at']<=.25 or tuple(h['direction'])!=heading:continue
            enemy=h.get('pixel',tuple((v+.5)*CELL for v in h['cell']))
            along=0 if heading[0]else 1;side=1-along
            ahead=(red.head_px[along]-enemy[along])*heading[along];lateral=red.head_px[side]-enemy[side]
            lead=ahead+(speed-h['speed'])*self.follower.lead_s
            if not .25*CELL<=ahead<=1.25*CELL or not .5*CELL<=abs(lateral)<=1.6*CELL:continue
            self._close_stats['eligible']+=1
            desired=(0,-1 if lateral>0 else 1)if along==0 else(-1 if lateral>0 else 1,0)
            route=None
            for width in(2,1):
                candidate=[red.head_cell]+[tuple(red.head_cell[i]+step*desired[i]for i in(0,1))for step in range(1,width+1)]
                if not self._contact_safe(candidate,red,physical):
                    self._close_stats['body_reject']+=1;continue
                escape=self._pickup_escape(candidate,red,physical,0,segment=1,require_tail=True,
                    debt=self._geometry_growth,food=self._food,return_route=True)
                if escape:route=candidate;break
                self._close_stats['exit_reject']+=1
            if route is None:continue
            info=dict(enemy=kind,contact=True,immediate=True,current_lead_cells=round(ahead/CELL,3),predicted_lead_cells=round(lead/CELL,3),
                lateral_cells=round(lateral/CELL,3),route=route)
            self.follower.turn_pending=None;self._heading=heading;self._attack_info=info
            self._close_stats['taken']+=1
            self._contact_pending=dict(at=now,desired=desired,route=route,info=info,waypoint=red.head_px)
            self._wrap_state=dict(enemy=kind,current=desired,remaining=[tuple(-v for v in heading),tuple(-v for v in desired)],
                started=now,issued=now,issue_point=tuple(red.head_px),last_head=tuple(enemy),last_seen=now)
            return self._emit(red,ds,desired,'attack_immediate_'+kind,route,waypoint=red.head_px)
        return None

    def _continue_wrap(self,red,ds,physical,st,now):
        state=self._wrap_state
        if not state:return None
        def rejected(reason):
            self._wrap_rejections[reason]=self._wrap_rejections.get(reason,0)+1
            return None
        snake=st['snakes'].get(state['enemy'])
        if now-state['started']>1.5 or snake is None or len(snake.cells)<3 or not state['remaining']:
            self._wrap_state=None;return None
        h=self._opponent_heads.get(state['enemy'])
        if h and 0<=now-h['at']<=.3:
            state['last_head']=tuple(h.get('pixel',tuple((v+.5)*CELL for v in h['cell'])));state['last_seen']=now
        if now-state['last_seen']>.45:return rejected('enemy_stale')
        heading=self._heading;wanted=tuple(state['current']);axis=getattr(red,'eye_travel_axis',None)
        moved=sum((red.head_px[i]-state['issue_point'][i])*wanted[i]for i in(0,1))
        if (heading!=wanted and red.head_age==0 and getattr(red,'head_from_eyes',False)and moved>=8
                and axis in((1,0),(0,1))and tuple(abs(v)for v in wanted)==tuple(axis)):heading=wanted
        if heading!=wanted or now-state['issued']<.09:return rejected('await_actual_turn')
        enemy=state['last_head'];next_direction=tuple(state['remaining'][0])
        speed=max(100.,self.follower.speed_s);axis=0 if heading[0]else 1
        remaining=((red.head_cell[axis]+.5)*CELL-red.head_px[axis])*heading[axis]
        advance=max(0,min(3,math.ceil((speed*self.follower.lead_s-remaining-4)/CELL)))
        cached=state.get('followup')
        if cached and red.head_cell in cached['route']:
            route=cached['route'][cached['route'].index(red.head_cell):]
            if len(route)>1 and self._contact_safe(route,red,physical):
                direction,_,waypoint=self.follower.command(red.head_px,heading,route,('wrap',cached['corner']),
                    tuple((v+.5)*CELL for v in route[-1]),set(DIRS)-{tuple(-v for v in heading)})
                self._heading=heading
                if direction==next_direction:
                    state.pop('followup',None);state['remaining'].pop(0)
                    state.update(current=next_direction,issued=now,issue_point=tuple((v+.5)*CELL for v in cached['corner']))
                    info=dict(enemy=state['enemy'],contact=True,wrap=True,fixed_corner=True,route=route,
                        remaining_turns=len(state['remaining']))
                    self._attack_info=info
                    self._contact_pending=dict(at=now,desired=next_direction,route=route,info=info,waypoint=waypoint)
                    return self._emit(red,ds,next_direction,'attack_wrap_'+state['enemy'],route,waypoint=waypoint)
                self._attack_info=dict(enemy=state['enemy'],wrap_approach=True,fixed_corner=True,route=route,corner=cached['corner'])
                return self._emit(red,ds,heading,'attack_wrap_approach_'+state['enemy'],route,waypoint=waypoint)
            state.pop('followup',None)
        # Put the return leg beside the victim, never along its current lane.
        # A plain earliest-corner calculation created a head-on return in r246.
        for extra in range(6-advance):
            steps=advance+extra
            corner=tuple(red.head_cell[i]+steps*heading[i]for i in(0,1))
            corner_px=tuple((v+.5)*CELL for v in corner)
            eta=max(0.,sum((corner_px[i]-red.head_px[i])*heading[i]for i in(0,1)))/speed
            future_enemy=tuple(enemy[i]+(h['direction'][i]*h['speed']*eta if h else 0.)for i in(0,1))
            ahead=sum((corner_px[i]-future_enemy[i])*heading[i]for i in(0,1))
            if ahead>=.75*CELL:advance=steps;break
        toward=sum((future_enemy[i]-corner_px[i])*next_direction[i]for i in(0,1))
        if not .75*CELL<=ahead<=3.25*CELL or not 0.<=toward<=2.5*CELL:return rejected('geometry_window')
        route=None
        for steps in(2,1):
            candidate=[tuple(red.head_cell[i]+k*heading[i]for i in(0,1))for k in range(advance+1)]
            candidate.extend(tuple(corner[i]+k*next_direction[i]for i in(0,1))for k in range(1,steps+1))
            if not self._contact_safe(candidate,red,physical):rejected('physical_body_or_ball');continue
            escape=self._pickup_escape(candidate,red,physical,0,segment=1,require_tail=True,
                debt=self._geometry_growth,food=self._food,return_route=True)
            if escape:route=candidate;break
            rejected('tail_escape')
        if route is None:return None
        direction,_,waypoint=self.follower.command(red.head_px,heading,route,('wrap',corner),
            tuple((v+.5)*CELL for v in route[-1]),set(DIRS)-{tuple(-v for v in heading)})
        if direction!=next_direction:
            state['followup']=dict(route=route,corner=corner)
            self._heading=heading;self._attack_info=dict(enemy=state['enemy'],wrap_approach=True,route=route,corner=corner)
            rejected('await_future_corner')
            return self._emit(red,ds,heading,'attack_wrap_approach_'+state['enemy'],route,waypoint=waypoint)
        state['remaining'].pop(0);state.update(current=next_direction,issued=now,issue_point=corner_px)
        info=dict(enemy=state['enemy'],contact=True,wrap=True,remaining_turns=len(state['remaining']),
            ahead_cells=round(ahead/CELL,3),toward_cells=round(toward/CELL,3),route=route)
        self._heading=heading;self._attack_info=info
        self._contact_pending=dict(at=now,desired=next_direction,route=route,info=info,waypoint=waypoint)
        return self._emit(red,ds,next_direction,'attack_wrap_'+state['enemy'],route,waypoint=waypoint)

    def _rank_actual_approaches(self,candidates,red,hard,own,st):
        now=float(st.get('t',0.));started=time.perf_counter();chosen=[]
        self._prune_attack_plans()
        if red.length<=self.attack_min_length:
            diamonds=[c for c in candidates if c[0]=='dia']
            if diamonds:candidates=diamonds+[c for c in candidates if c[0]=='grn']
        self._attack_info=dict(enabled=self.attack_enabled,eligible=red.length>self.attack_min_length)
        if self.attack_enabled and red.length>self.attack_min_length and red.eye_state!='buffer':
            heads=self._target_heads(st,now)
            near=any(sum(abs(red.head_px[i]-(h['cell'][i]+.5)*CELL)for i in(0,1))<=4*CELL for h in heads.values())
            if near:chosen=self._tight_cages(red,hard,own,st,now,started)
        food=super()._rank_actual_approaches(candidates,red,hard,own,st)
        self._attack_info.update(planning_ms=round((time.perf_counter()-started)*1000,3),attempts=self._attack_attempts)
        # A distant chase is only a positioning option. Nearby growth can
        # build a longer lasting wall faster than an unproductive pursuit.
        # Positioning pressure is optional: favour a nearby safe pickup,
        # while leaving confirmed cages, enclosures and intercepts unchanged.
        # The main loop still checks route and escape safety for every choice.
        return sorted(chosen+food,key=lambda row:row[0] + (0.75 if row[1][0] == 'pressure' else 0.0))

    def _tight_cages(self,red,hard,own,st,now,started):
        """Three adjacent exits; the victim's advancing neck closes the fourth.

        Commit only when all three walls can be laid before entry and the
        oldest wall remains through the collision buffer. No timing overrides.
        """
        heads=self._target_heads(st,now);saved=self._cage_plan
        if saved:
            h=heads.get(saved['enemy'])
            if (h and now-saved['at']<1.15 and tuple(h['direction'])==saved['direction']
                    and red.head_cell in saved['route']):
                route=saved['route'][saved['route'].index(red.head_cell):]
                if len(route)>=2 and self._route_safe(route,red,hard,self._geometry_growth):
                    self._attack_info.update(saved['info'],cached=True)
                    return [(-300.,('encircle',0.,route[-1],0.),route)]
        self._cage_plan=None;speed=max(100.,self.follower.speed_s);proposals=[]
        for kind,h in heads.items():
            if kind not in('blu','pur')or not 0<=now-h['at']<=.25:continue
            f=tuple(h['direction']);side=(-f[1],f[0]);enemy=tuple(h['cell'])
            pixel=h.get('pixel',tuple((v+.5)*CELL for v in enemy))
            for ahead in(1,2,3):
                center=tuple(enemy[i]+ahead*f[i]for i in(0,1))
                if any(tuple(enemy[i]+k*f[i]for i in(0,1))in hard for k in range(1,ahead+1)):continue
                entry=sum(((center[i]+.5)*CELL-pixel[i])*f[i]for i in(0,1))/max(100.,h['speed'])
                if not .12<entry<.85:continue
                for sign in(-1,1):
                    a=tuple(center[i]+sign*side[i]for i in(0,1))
                    arc=[a,tuple(a[i]+f[i]for i in(0,1)),tuple(center[i]+f[i]for i in(0,1)),
                         tuple(center[i]-sign*side[i]+f[i]for i in(0,1)),tuple(center[i]-sign*side[i]for i in(0,1))]
                    if any(not inside(c)or c in hard or(c in red.cells and c!=red.head_cell)for c in arc):continue
                    distance=sum(abs(a[i]-red.head_cell[i])for i in(0,1))
                    if distance>3:continue
                    finish=(distance+4)*CELL/speed
                    retention=(red.length-1)*CELL/speed
                    if finish+.035>=entry or distance*CELL/speed+retention<entry+.5:continue
                    proposals.append((finish,kind,h,arc,entry,retention))
        proposals.sort(key=lambda p:p[0])
        for _,kind,h,arc,entry,retention in proposals[:4]:
            if(time.perf_counter()-started)*1000>self.attack_budget_ms:break
            if arc[0]==red.head_cell:approach=[red.head_cell]
            else:
                approach=self._approach(('cage',arc[0]),red.head_cell,red.head_px,self._heading,hard,own,
                    speed,self.follower.lead_s,red.length+self._geometry_growth,self._risk)
            if not approach:continue
            route=list(approach)+arc[1:]
            # Eight steps maximum to complete the wall, including approach.
            if len(route)-1>8:continue
            if len(set(route))!=len(route):continue
            first=(route[1][0]-route[0][0],route[1][1]-route[0][1])
            if first==tuple(-v for v in self._heading):continue
            correction=sum(abs((route[0][i]+.5)*CELL-red.head_px[i])for i in(0,1))/speed
            finish=(len(route)-1)*CELL/speed+correction
            if finish+.035>=entry:continue
            if not self._route_safe(route,red,hard,self._geometry_growth):continue
            escape=self._pickup_escape(route,red,hard,0,segment=1,require_tail=True,
                debt=self._geometry_growth,food=self._food,return_route=True)
            if not escape:continue
            info=dict(enemy=kind,enclosure=True,tight_cage=True,route=route,entry_eta=round(entry,3),
                      wall_ready_eta=round(finish,3),wall_retention=round(retention,3),room_after_cut=1)
            self._cage_plan=dict(at=now,route=route,info=info,enemy=kind,direction=tuple(h['direction']))
            self._attack_info.update(info,cached=False);self._attack_attempts+=1
            return [(-300.,('encircle',0.,route[-1],0.),route)]
        return []

    def _enclosures(self,red,hard,own,st,now,started):
        saved=self._enclosure_plan
        if saved and self._heading in DIRS and now-saved['at']<1.8 and red.head_cell in saved['route']:
            route=saved['route'][saved['route'].index(red.head_cell):]
            if len(route)>=3 and self._route_safe(route,red,hard,self._geometry_growth):
                self._attack_info.update(saved['info'],cached=True)
                return [(-200.,('encircle',0.,route[-1],0.),route)]
        self._enclosure_plan=None
        if now<self._enclosure_next:return []
        self._enclosure_next=now+.2
        generation_end=started+self.attack_budget_ms*.0005
        proposals=[]
        for kind,h in self._target_heads(st,now).items():
            if time.perf_counter()>generation_end:break
            if kind not in('blu','pur')or not 0<=now-h['at']<=.3:continue
            enemy=tuple(h['cell']);direction=tuple(h['direction'])
            blocked=set(hard)|set(red.cells);blocked.discard(enemy)
            before=flood(enemy,blocked,100)
            # Three sides of a small rectangle. The fourth side may already
            # be a wall/neck/body. Never close a red loop through its own neck.
            for ahead in(0,2,4):
                if time.perf_counter()>generation_end:break
                center=tuple(enemy[i]+ahead*direction[i]for i in(0,1))
                if not inside(center)or center in blocked:continue
                if any(tuple(enemy[i]+k*direction[i]for i in(0,1))in blocked for k in range(1,ahead+1)):continue
                probe=center if ahead else enemy
                room_before=flood(probe,blocked,100)
                for rx,ry in((1,1),(2,1),(1,2),(2,2)):
                    if time.perf_counter()>generation_end:break
                    left,right=center[0]-rx,center[0]+rx;top,bottom=center[1]-ry,center[1]+ry
                    ring=([(x,top)for x in range(left,right)]+[(right,y)for y in range(top,bottom)]+
                          [(x,bottom)for x in range(right,left,-1)]+[(left,y)for y in range(bottom,top,-1)])
                    for index in range(0,len(ring),max(1,len(ring)//4)):
                        if time.perf_counter()>generation_end:break
                        begin=ring[index]
                        distance=sum(abs(begin[i]-red.head_cell[i])for i in(0,1))
                        if not inside(begin)or begin in blocked or distance>7:continue
                        for sign in(-1,1):
                            count=min(len(ring)-2,max(5,(3*len(ring))//4))
                            arc=[ring[(index+sign*k)%len(ring)]for k in range(count+1)]
                            if any(not inside(c)or c in blocked for c in arc):continue
                            barrier=blocked|set(arc);barrier.discard(probe)
                            room=flood(probe,barrier,100)
                            if room>24 or room_before-room<4:continue
                            proposals.append((room+.45*distance,kind,h,arc,room,room_before))
            # Closing a short existing doorway uses the current body as most
            # of the enclosure. End beyond the door so our head can escape.
            for step in range(2,7):
                if time.perf_counter()>generation_end:break
                cut=tuple(enemy[i]+step*direction[i]for i in(0,1))
                if not inside(cut)or cut in blocked:continue
                room=flood(enemy,blocked|{cut},100)
                if room<=24 and before-room>=4:
                    for side in((-direction[1],direction[0]),(direction[1],-direction[0])):
                        arc=[tuple(cut[i]+k*side[i]for i in(0,1))for k in range(3)]
                        if all(inside(c)and c not in blocked for c in arc):
                            distance=sum(abs(cut[i]-red.head_cell[i])for i in(0,1))
                            proposals.append((room+.45*distance-2.,kind,h,arc,room,before))
        proposals.sort(key=lambda p:p[0]);ranked=[]
        for score,kind,h,arc,room,before in proposals[:6]:
            if (time.perf_counter()-started)*1000>self.attack_budget_ms:break
            approach=self._approach(('enclosure',arc[0]),red.head_cell,red.head_px,self._heading,hard,own,
                self.follower.speed_s,self.follower.lead_s,red.length+self._geometry_growth,self._risk)
            if not approach:continue
            route=approach+arc[1:]
            if len(set(route))!=len(route)or len(route)>red.length+6:continue
            if not self._route_safe(route,red,hard,self._geometry_growth):continue
            # A complete ring is useful only if its oldest side will still be
            # part of our body. Do not score a wall that has already vacated.
            laid=set(route[-max(1,red.length):]);missing=set(arc)-laid
            if missing:continue
            info=dict(enemy=kind,enclosure=True,room_before=before,room_after_cut=room,route=route)
            ranked.append((-200.+score,('encircle',0.,route[-1],0.),route,info))
        if not ranked:return []
        ranked.sort(key=lambda p:p[0]);cost,target,route,info=ranked[0]
        self._enclosure_plan=dict(at=now,route=route,info=info)
        self._attack_info.update(info,cached=False);self._attack_attempts+=1
        return [(cost,target,route)]

    def _pressure(self,red,hard,own,st,now,started):
        if self._heading not in DIRS:return []
        heads=self._target_heads(st,now)
        if not any(sum(abs(red.head_px[i]-(h['cell'][i]+.5)*CELL)for i in(0,1))<=4*CELL for h in heads.values()):
            return self._chase_prefix(red,hard,own,st,now,started)
        saved=self._pressure_plan
        target_head=self._opponent_heads.get(saved['enemy'])if saved else None
        if (saved and target_head and tuple(target_head['direction'])==saved['direction']
                and now-saved['at']<.2 and red.head_cell in saved['route']):
            route=saved['route'][saved['route'].index(red.head_cell):]
            if len(route)>=3 and self._route_safe(route,red,hard,self._geometry_growth):
                self._attack_info.update(enemy=saved['enemy'],stage=route[-1],pressure=True,route=route,cached=True)
                return [(max(.3,(len(route)-1)*CELL/max(100.,self.follower.speed_s)*.75),('pressure',0.,route[-1],0.),route)]
        self._pressure_plan=None
        proposals=[]
        for kind,h in self._target_heads(st,now).items():
            if kind not in('blu','pur')or not 0<=now-h['at']<=.25:continue
            d=tuple(h['direction']);side=(-d[1],d[0]);enemy=tuple(h['cell'])
            for ahead in(1,2,3,4,5,6,7):
                for offset in(-1,1,-2,2):
                    cell=tuple(enemy[i]+d[i]*ahead+side[i]*offset for i in(0,1))
                    if not inside(cell)or cell in hard or cell in red.cells:continue
                    staging=tuple(cell[i]-2*d[i]for i in(0,1))
                    if not inside(staging)or staging in hard or(staging in red.cells and staging!=red.head_cell):continue
                    distance=sum(abs(cell[i]-red.head_cell[i])for i in(0,1))
                    if not 2<=distance<=14:continue
                    travel=distance*CELL/max(100.,self.follower.route_speed_s)
                    lead_at_arrival=ahead-h['speed']*travel/CELL
                    if not .25<=lead_at_arrival<=1.75:continue
                    edge=min(enemy[0],28-enemy[0],enemy[1],24-enemy[1])
                    proposals.append((distance+.8*abs(offset)+.3*edge+abs(lead_at_arrival-.8),kind,h,cell,staging))
        proposals.sort(key=lambda p:p[0])
        for _,kind,h,cell,staging in proposals[:8]:
            if (time.perf_counter()-started)*1000>self.attack_budget_ms+2.:break
            route=self._approach(('pressure',staging),red.head_cell,red.head_px,self._heading,hard,own,
                self.follower.speed_s,self.follower.lead_s,red.length+self._geometry_growth,self._risk)
            if not route:continue
            d=tuple(h['direction']);route=list(route)+[tuple(staging[i]+step*d[i]for i in(0,1))for step in(1,2)]
            if not 3<=len(route)<=15 or len(set(route))!=len(route):continue
            travel=((len(route)-1)*CELL+sum(abs((route[0][i]+.5)*CELL-red.head_px[i])for i in(0,1)))/max(100.,self.follower.speed_s)
            lead=sum((cell[i]-h['cell'][i])*d[i]for i in(0,1))-h['speed']*travel/CELL
            if not .15<=lead<=1.5:continue
            if not self._route_safe(route,red,hard,self._geometry_growth):continue
            self._attack_info.update(enemy=kind,stage=cell,pressure=True,route=route,parallel_arrival=True,expected_lead=round(lead,3))
            self._pressure_plan=dict(at=now,route=route,enemy=kind,direction=d)
            return [(max(.3,travel*.75),('pressure',0.,cell,0.),route)]
        return self._chase_prefix(red,hard,own,st,now,started)

    def _chase_prefix(self,red,hard,own,st,now,started):
        heads=self._target_heads(st,now)
        if self._chase_enemy and now<self._chase_until and self._chase_enemy in heads:
            heads={self._chase_enemy:heads[self._chase_enemy]}
        proposals=[]
        for kind,h in heads.items():
            if kind not in('blu','pur')or not 0<=now-h['at']<=.3:continue
            d=tuple(h['direction']);side=(-d[1],d[0]);enemy=h.get('pixel',tuple((v+.5)*CELL for v in h['cell']))
            distance=sum(abs(red.head_px[i]-enemy[i])for i in(0,1))
            horizon=max(.15,min(.8,distance/max(100.,self.follower.speed_s)*.6))
            for extra in(0.,.2):
                for sign in(-1,1):
                    point=tuple(enemy[i]+d[i]*(h['speed']*(horizon+extra)+CELL)+side[i]*sign*CELL for i in(0,1))
                    goal=(max(0,min(28,int(point[0]//CELL))),max(0,min(24,int(point[1]//CELL))))
                    if goal in hard or goal in red.cells:continue
                    cost=sum(abs(goal[i]-red.head_cell[i])for i in(0,1))+.2*extra
                    proposals.append((cost,kind,h,goal))
        proposals.sort(key=lambda p:p[0])
        for index,(_,kind,h,goal)in enumerate(proposals[:6]):
            if index and(time.perf_counter()-started)*1000>self.attack_budget_ms+4:break
            full=self._approach(('chase',goal),red.head_cell,red.head_px,self._heading,hard,own,
                self.follower.speed_s,self.follower.lead_s,red.length+self._geometry_growth,self._risk)
            if not full or len(full)<2:continue
            route=list(full[:6])
            if not self._route_safe(route,red,hard,self._geometry_growth):continue
            # A chase prefix must leave a route out, not merely reach its endpoint.
            escape=self._pickup_escape(route,red,hard,0,segment=1,require_tail=True,
                debt=self._geometry_growth,food=self._food,return_route=True)
            if not escape:continue
            self._attack_info.update(enemy=kind,chase=True,stage=goal,route=route,full_steps=len(full)-1)
            self._chase_enemy=kind;self._chase_until=now+1.
            cost=(len(route)-1)*CELL/max(100.,self.follower.speed_s)+.35
            return [(cost,('pressure',0.,route[-1],0.),route)]
        return []

    def _intercepts(self,red,hard,own,st,now,started):
        saved=self._attack_plan
        heads=self._target_heads(st,now)
        if saved and self._heading in DIRS and now-saved['at']<.4 and red.head_cell in saved['route']:
            route=saved['route'][saved['route'].index(red.head_cell):]
            h=heads.get(saved['enemy'])
            if (len(route)>=3 and h and tuple(h['direction'])==saved['enemy_direction']and
                    (route[1][0]-route[0][0],route[1][1]-route[0][1])!=tuple(-v for v in self._heading)and
                    self._route_safe(route,red,hard,self._geometry_growth)):
                self._attack_info.update(saved['info'],cached=True)
                return [(-100.,('block',0.,route[-1],0.),route)]
        self._attack_plan=None
        if now<self._attack_next:return []
        self._attack_next=now+.12
        speed=max(100.,self.follower.route_speed_s)
        proposals=[]
        for kind,h in heads.items():
            if kind not in('blu','pur')or not 0<=now-h['at']<=.22:continue
            direction=tuple(h['direction']);enemy=tuple(h['cell']);rate=max(140.,float(h['speed']))
            for steps in range(1,self.attack_max_steps+1):
                cut=tuple(enemy[i]+direction[i]*steps for i in(0,1))
                if not inside(cut)or cut in hard:continue
                pixel=h.get('pixel',tuple((v+.5)*CELL for v in enemy))
                eta=sum(((cut[i]+.5)*CELL-pixel[i])*direction[i]for i in(0,1))/rate
                if 'pixel'not in h:eta-=now-h['at']
                distance=sum(abs((cut[i]+.5)*CELL-red.head_px[i])for i in(0,1))
                margin=.055 if h.get('endpoint_witness')else self.attack_margin_seconds
                if distance/speed+margin>=eta or eta>.9:continue
                free_sides=sum(inside((cut[0]+d[0],cut[1]+d[1]))and(cut[0]+d[0],cut[1]+d[1])not in hard
                               for d in DIRS if d[0]*direction[0]+d[1]*direction[1]==0)
                edge=min(cut[0],28-cut[0],cut[1],24-cut[1])
                proposals.append((distance/speed+.12*free_sides+.035*edge,kind,h,cut,eta))
        proposals.sort(key=lambda p:p[0]);best=[]
        for _,kind,h,cut,enemy_eta in proposals[:10]:
            if (time.perf_counter()-started)*1000>self.attack_budget_ms:break
            path=self._approach(('block',cut),red.head_cell,red.head_px,self._heading,hard,own,
                self.follower.speed_s,self.follower.lead_s,red.length+self._geometry_growth,self._risk)
            if not path or not 2<=len(path)<=10:continue
            across=(path[-1][0]-path[-2][0],path[-1][1]-path[-2][1]);facing=tuple(h['direction'])
            if across[0]*facing[0]+across[1]*facing[1]!=0:continue
            distance=sum(sum(abs((b[i]-a[i])*CELL)for i in(0,1))for a,b in zip(path,path[1:]))
            distance+=sum(abs((path[0][i]+.5)*CELL-red.head_px[i])for i in(0,1))
            own_eta=distance/speed
            margin=.055 if h.get('endpoint_witness')else self.attack_margin_seconds
            if own_eta+margin>=enemy_eta:continue
            extended=list(path)
            for k in range(1,4):
                c=(cut[0]+k*across[0],cut[1]+k*across[1])
                if not inside(c)or c in hard or c in red.cells:break
                extended.append(c)
            if len(extended)-len(path)<2:continue
            if not self._route_safe(extended,red,hard,self._geometry_growth):continue
            enemy=tuple(h['cell'])
            # The red body is the moving barrier. Prefer cuts that leave the
            # victim little space, never paths that also trap our own head.
            occupied=set(hard)|set(red.cells)|set(extended[1:]);occupied.discard(enemy)
            space=flood(enemy,occupied,80)
            score=own_eta+.004*space+.05*(len(extended)-1)
            info=dict(enemy=kind,cut=cut,our_eta=round(own_eta,3),enemy_eta=round(enemy_eta,3),
                      room_after_cut=space,route=extended)
            best.append((score,extended,info,tuple(h['direction'])))
        if not best:return []
        best.sort(key=lambda p:p[0])
        rows=[]
        for score,path,info,direction in best[:2]:
            rows.append((-100.+score,('block',0.,path[-1],0.),path))
        score,path,info,direction=best[0]
        self._attack_plan=dict(at=now,route=path,enemy=info['enemy'],enemy_direction=direction,info=info)
        self._attack_info.update(info,cached=False);self._attack_attempts+=1
        return rows

    def _emit(self,red,ds,d,why,route=None,target=None,waypoint=None):
        if why=='pickup_block':why='attack_intercept_'+str(self._attack_info.get('enemy','unknown'))
        if why=='pickup_pressure':why='attack_pressure_'+str(self._attack_info.get('enemy','unknown'))
        if why=='pickup_encircle':why='attack_encircle_'+str(self._attack_info.get('enemy','unknown'))
        if why.startswith(('attack_immediate_','attack_anticipated_','attack_contact_','attack_encircle_','attack_wrap_','attack_neck_seal_'))and self._attack_info.get('enemy')in('blu','pur'):
            self._locked_enemy=self._attack_info['enemy'];self._lock_until=self._strategy_now+3.
        result=super()._emit(red,ds,d,why,route,target,waypoint)
        self.last['attack']=dict(self._attack_info,locked_enemy=self._locked_enemy,close_stats=dict(self._close_stats),
            wrap_rejections=dict(self._wrap_rejections),seal_stats=dict(self._seal_stats),last_body_contact=self._seal_last_contact)
        return result
