"""Close a head pocket by joining a red wall to the victim's observed body."""
import math,time
from collections import deque
from sweep_planner import walk
DIRS=((1,0),(-1,0),(0,1),(0,-1))

def inside(c):return 0<=c[0]<29 and 0<=c[1]<25

def pocket(start,blocked,limit=12):
    seen=set();todo=deque([start])
    while todo and len(seen)<limit:
        c=todo.popleft()
        if c in seen or c in blocked or not inside(c):continue
        seen.add(c);todo.extend((c[0]+d[0],c[1]+d[1])for d in DIRS)
    return seen

def search(body,heading,hard,victim,enemy_head,food,growth,initial=0,budget_ms=5.,max_steps=8):
    """All traversed cells stay free; only the final contact may hit victim body.

    Return full routes ending in one intentional body contact. The actual red
    wall is the simulated retained body BEFORE that final occupied cell.
    """
    if not body or heading not in DIRS or enemy_head not in victim:return []
    start=body[0];victim=set(victim);neck=victim-{enemy_head}
    if not neck:return []
    base=set(hard)|set(body);base.discard(enemy_head)
    before=pocket(enemy_head,base)
    if len(before)<=1:return []
    deadline=time.perf_counter()+budget_ms/1000
    frontier=[([start],heading,0,0)];found=[];nodes=0
    while frontier and time.perf_counter()<deadline:
        route,facing,straight,turns=frontier.pop();nodes+=1
        if len(route)>max_steps:continue
        for d in DIRS:
            if d==tuple(-v for v in facing):continue
            bend=d!=facing
            if bend and (turns>=3 or (turns==0 and len(route)-1<initial)):continue
            c=(route[-1][0]+d[0],route[-1][1]+d[1])
            if not inside(c)or c in route:continue
            if c in neck:
                if len(route)<2 or len(route)>max_steps:continue
                if abs(c[0]-enemy_head[0])+abs(c[1]-enemy_head[1])>3:continue
                retained=walk(body,route,growth,food)
                if retained is None:continue
                blocked=set(hard)|set(retained[0]);blocked.discard(enemy_head)
                room=pocket(enemy_head,blocked,10)
                exits=sum(inside((enemy_head[0]+v[0],enemy_head[1]+v[1]))and
                    (enemy_head[0]+v[0],enemy_head[1]+v[1])not in blocked for v in DIRS)
                if not room or len(room)>6 or len(before)<=len(room):continue
                # The final free cell must have an outward perpendicular escape
                # once the touch puts the red head into its collision buffer.
                end=route[-1]
                escape=[(end[0]+v[0],end[1]+v[1])for v in DIRS if v[0]*d[0]+v[1]*d[1]==0]
                escape=[q for q in escape if inside(q)and q not in blocked and q not in room]
                if not escape:continue
                score=len(route)+1.5*turns+2*len(room)+3*exits
                found.append(dict(score=score,route=route+[c],pocket=sorted(room),exits=exits,
                    contact_cell=c,contact_from=end,contact_direction=d,escape=escape,nodes=nodes))
                continue
            if c in hard or c in body or c==enemy_head:continue
            if min(abs(c[0]-enemy_head[0])+abs(c[1]-enemy_head[1]),
                   abs(c[0]-start[0])+abs(c[1]-start[1]))>5:continue
            candidate=route+[c]
            if walk(body,candidate,growth,food)is None:continue
            frontier.append((candidate,d,1 if bend else straight+1,turns+int(bend)))
    return sorted(found,key=lambda r:r['score'])[:12]

class NeckSealControl:
    def decide(self,st,belief=None):
        red=st['snakes'].get('red');plan=self._neck_seal_plan;now=float(st.get('t',0.))
        self._seal_motion_prior=getattr(self,'_seal_previous_pose',None)
        if red is not None and red.head_px is not None and red.head_age==0:
            self._seal_previous_pose=(now,tuple(red.head_px))
        if plan and red is not None and red.eye_state=='buffer':
            point=tuple((v+.5)*32 for v in plan['contact_cell'])
            near=red.head_px is not None and math.dist(red.head_px,point)<=52
            if near:
                self._seal_stats['touches']+=1
                self._seal_last_contact=dict(enemy=plan['enemy'],at=now,cell=plan['contact_cell'],
                    point=tuple(red.head_px),evidence='player_collision_buffer_near_planned_body_contact')
            else:self._seal_stats['aborted']+=1
            self._seal_cooldowns[plan['enemy']]=now+1.4
            self._neck_seal_plan=None;self._wrap_state=None;self._contact_pending=None
            # The ordinary buffer escape now turns away after this one touch.
        return super().decide(st,belief)

    def _neck_seal_safe(self,route,red,physical,st,plan):
        kind=plan['enemy'];victim=st['snakes'].get(kind);target=plan['contact_cell']
        if victim is None or target not in victim.cells:return False
        h=self._opponent_heads.get(kind)
        if not h or target==tuple(h['cell']):return False
        if any(target in s.cells for k,s in st['snakes'].items()if k not in('red',kind)):return False
        # Keep all physical checks except this single observed target-body cell.
        if any(c in physical for c in route[1:-1]):return False
        # The blue head escaped through an unfinished front wall in r266.
        # Prove arrival at each crossing using its observed sub-cell position.
        pixel=h.get('pixel',tuple((v+.5)*32 for v in h['cell']))
        facing=tuple(h['direction']);rate=max(90.,h['speed']);speed=max(100.,self.follower.speed_s)
        previous=red.head_px;distance=0.
        for c in route[1:-1]:
            point=tuple((v+.5)*32 for v in c)
            distance+=sum(abs(point[i]-previous[i])for i in(0,1));previous=point
            along=sum((point[i]-pixel[i])*facing[i]for i in(0,1))
            lateral=abs((point[0]-pixel[0])*facing[1]-(point[1]-pixel[1])*facing[0])
            if along>0 and lateral<20 and distance/speed+.035>=along/rate:return False
        from policy_clear_route import Policy as RoutePolicy
        return RoutePolicy._route_safe(self,route,red,set(physical)-{target},self._geometry_growth)

    def _neck_seal_move(self,red,ds,physical,st,now):
        if self._heading not in DIRS:return None
        plan=self._neck_seal_plan
        if plan:
            h=self._opponent_heads.get(plan['enemy'])
            valid=now-plan['at']<=1.25 and h is not None and tuple(h['cell'])in plan['pocket']
            route=plan['route']
            if valid and red.head_cell in route:
                route=route[route.index(red.head_cell):]
                if len(route)>1 and self._neck_seal_safe(route,red,physical,st,plan):
                    return self._neck_seal_emit(route,red,ds,plan)
            self._neck_seal_plan=None;self._seal_stats['aborted']+=1
        if red.path_trust!='ordered'or not red.path:return None
        if now<self._neck_seal_next:return None
        self._neck_seal_next=now+.12
        speed=max(100.,self.follower.speed_s,self.follower.route_speed_s);axis=0 if self._heading[0]else 1
        remaining=((red.head_cell[axis]+.5)*32-red.head_px[axis])*self._heading[axis]
        initial=max(0,min(3,math.ceil((speed*self.follower.lead_s-remaining-4)/32)))
        for kind,h in self._target_heads(st,now).items():
            if kind not in('blu','pur')or not h.get('endpoint_witness')or not 0<=now-h['at']<=.22:continue
            if now<self._seal_cooldowns.get(kind,0.):continue
            enemy=tuple(h['cell'])
            if sum(abs(enemy[i]-red.head_cell[i])for i in(0,1))>4:continue
            victim=st['snakes'].get(kind)
            if victim is None:continue
            self._seal_stats['searches']+=1
            proposals=search(red.path,self._heading,physical,set(victim.cells),enemy,self._food,
                self._geometry_growth,initial,budget_ms=5.)
            self._seal_stats['proposals']+=len(proposals)
            for candidate in proposals:
                plan=dict(candidate,enemy=kind,at=now)
                route=plan['route']
                if not self._neck_seal_safe(route,red,physical,st,plan):continue
                self._neck_seal_plan=plan;self._seal_stats['planned']+=1
                self._wrap_state=None;self._contact_pending=None
                return self._neck_seal_emit(route,red,ds,plan)
        return None

    def _neck_seal_emit(self,route,red,ds,plan):
        point=tuple((v+.5)*32 for v in plan['contact_cell'])
        heading=self._heading;early_ack=False
        first=(route[1][0]-route[0][0],route[1][1]-route[0][1])
        axis=getattr(red,'eye_travel_axis',None);old=getattr(self,'_seal_motion_prior',None)
        # In r267 the eyes had already rotated, but the displacement majority
        # needed one more frame. That frame moved the next corner one tile late.
        if (first!=heading and first!=tuple(-v for v in heading)and red.head_age==0 and
                getattr(red,'head_from_eyes',False)and axis==tuple(abs(v)for v in first)and old and
                0<self._strategy_now-old[0]<=.2):
            progress=sum((red.head_px[i]-old[1][i])*first[i]for i in(0,1))
            if 3<progress<80:
                heading=first;early_ack=True
                if self.follower.turn_pending and tuple(self.follower.turn_pending['dir'])==first:
                    self.follower.turn_pending=None
        self._heading=heading
        direction,_,waypoint=self.follower.command(red.head_px,heading,route,('neck_seal',plan['contact_cell']),
            point,set(DIRS)-{tuple(-v for v in heading)})
        self._attack_info=dict(enemy=plan['enemy'],neck_seal=True,intentional_body_contact=True,
            route=route,contact_cell=plan['contact_cell'],contact_from=plan['contact_from'],
            pocket=plan['pocket'],remaining_exits=plan['exits'],escape=plan['escape'],eye_turn_ack=early_ack)
        return self._emit(red,ds,direction,'attack_neck_seal_'+plan['enemy'],route,waypoint=waypoint)
