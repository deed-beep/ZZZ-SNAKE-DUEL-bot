"""Rule-based policy. Recognition and controller receipts are its only inputs."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, replace
from math import ceil
from statistics import median
from time import perf_counter

import numpy as np

from board_route_search import (
    BITS, COLS, DIRS, LEGAL, NEXT, Scene, corner_margin, curls_into_recent_path, fill_count, follow_tail, forecast,
    gap, layer_after_stair_bend, layer_from_stairs, layer_legs, resource_route, route_room,
    search, staircase, sweep, xy,
)
from decision_control import Decision
from head_pixels import LocalEyes
from red_head import HeadEstimate
from tail_release import RivalTails, TailRelease, VisibleTailEdge


@dataclass(frozen=True)
class Turn:
    source: int
    action: int
    corner: int
    stamp: float
    eye: tuple | None
    vacancy_deadline_ms: float | None = None
    tail_direction: int | None = None


@dataclass
class FastU:
    first: int
    second: int
    corner: int
    exit_corner: int
    offered: float
    first_report: float | None = None
    second_report: float | None = None
    middle_seen: bool = False


@dataclass
class RivalMotion:
    cell: int
    direction: int
    changed_at: float
    rates: tuple = ()
    family: int | None = None

    @property
    def speed(self):
        return median(self.rates) if self.rates else 12.8


def pixels_to_corner(cell, heading, eye):
    dx,dy = DIRS[heading]
    x,y = xy(cell)
    return (x*32+16-eye[0])*dx+(y*32+16-eye[1])*dy


class ExplicitPolicy:
    def __init__(self, boost_mode='hold', *, verify_layering=False, global_targets=False,
                 native_targets=False, fast_uturns=False, rival_race=False, native_obstacles=False,
                 harvest_baseline=False):
        if boost_mode not in ('hold','off'):
            raise ValueError('规则决策支持固定持 A 或固定松 A。')
        self.boost_mode = boost_mode
        self.verify_layering = verify_layering
        self.global_targets = global_targets
        self.fast_uturns = fast_uturns
        self.rival_race = rival_race
        self.native_obstacles = native_obstacles
        self.harvest_baseline = harvest_baseline
        self.scan_icons = None
        if native_targets:
            from resource_outlines import resources
            self.scan_icons = resources
        self.native_image = None
        self.replay_lag = None
        self.match_elapsed = 0.
        self.witness = LocalEyes()
        self.pickups = Counter()
        self.layers_completed = 0
        self.layer_number = 0
        self.layer_events = []
        self.fast_events = []
        self.pickup_events = []
        self.tail_events = []
        self.timing_events = []
        self.survival_events = []
        self.lead = .101
        self.reset()

    def reset(self):
        self.witness.reset()
        self.eye = None
        self.recovery_eye = None
        self.native_anchor = None
        self.native_history = deque(maxlen=48)
        self.pending = None
        self.pending_calibration = None
        self.fast_u = None
        self.fast_u_first_report = None
        self.rescue_pulse = False
        self.last_rescue_pulse = None
        self.planned = None
        self.route = []
        self.bend = None
        self.reason = 'reset'
        self.previous = None
        self.trail = deque(maxlen=180)
        self.item_seen = {}
        self.native_items = {}
        self.icon_candidates = {}
        self.icon_ms = -float('inf')
        self.life_growth = 0
        self.last_green_ms = -float('inf')
        self.rival_tracks = []
        self.race_log = {}
        self.visual_blocks = 0
        self.tail = TailRelease()
        self.rival_tails = RivalTails()
        self.visible_tail = VisibleTailEdge()
        self.tail_forecast = {}
        self.release_times = {}
        self.release_owners = {}
        self.tail_sources = ()
        self.tail_planned = {}
        self.tail_open = set()
        self.one_gap_steps = 0
        self.last_gap_head = None
        self.safety_arc = 0
        self.last_survival_probe = None
        self.last_layer_ms = -float('inf')

    def refine_head(self, head, stamp):
        self.eye = None
        self.recovery_eye = None
        if self.native_image is None:
            return head
        expected = DIRS[self.pending.action] if self.pending else None
        predicted = self.predict_missing_head(stamp)
        guesses = [head]
        if predicted is not None and (not head.observed or predicted!=replace(head,observed=False)):
            guesses.append(predicted)
        anchor = self.native_anchor
        if anchor is not None and self.pending is not None and stamp-anchor[0]<=205:
            before,point,facing = anchor
            turn = self.pending
            approach = pixels_to_corner(turn.corner,turn.source,point)
            reach = (stamp-before)*self.witness.speed/1000.
            if facing==DIRS[turn.source] and -17<=approach<=reach+12:
                x,y = xy(turn.corner)
                distance = max(0., min(40.,reach-max(0.,approach)))
                dx,dy = DIRS[turn.action]
                turning = self.head_at((x*32+16+dx*distance,y*32+16+dy*distance),turn.action)
                if turning not in guesses:
                    guesses.append(turning)
        for guess in guesses:
            measurement = self.witness.measure(self.native_image,guess,stamp,expected)
            if measurement is None:
                continue
            point,cell,direction = measurement
            credible = True
            if anchor is not None and stamp-anchor[0]<=205:
                before,previous,facing = anchor
                dx,dy = point[0]-previous[0],point[1]-previous[1]
                moving = dx*direction[0]+dy*direction[1]>=4
                credible = (abs(dx)+abs(dy)<=16+.60*(stamp-before)
                            and direction!=(-facing[0],-facing[1])
                            and (direction==facing or moving))
            if credible:
                self.native_anchor = stamp,point,direction
                self.recovery_eye = None
                self.eye = point
                heading = DIRS.index(direction)
                self.native_history.append((cell[1]*COLS+cell[0],heading,point,stamp))
                return replace(head,x=cell[0],y=cell[1],state_id=heading+1,observed=True)
        if predicted is not None:
            difference = abs(predicted.x-head.x)+abs(predicted.y-head.y)
            if difference>2 or not head.observed or (head.state_id-predicted.state_id)%4==2:
                return predicted
            if head.state_id!=predicted.state_id:
                self.recovery_eye = None
        return head

    def predict_missing_head(self, stamp):
        if self.native_anchor is None or not 0<=stamp-self.native_anchor[0]<=130:
            return None
        before,point,direction = self.native_anchor
        traveled = min(54.,(stamp-before)*self.witness.speed/1000.)
        pixels = tuple(p+traveled*v for p,v in zip(point,direction))
        self.recovery_eye = pixels
        return self.head_at(pixels,DIRS.index(direction))

    @staticmethod
    def head_at(pixels, heading):
        direction = DIRS[heading]
        x = min(28,max(0,int((pixels[0]+16*direction[0])//32)))
        y = min(24,max(0,int((pixels[1]+16*direction[1])//32)))
        return HeadEstimate(x,y,heading+1,False)

    def update_scene(self, board, start, heading, observed, stamp):
        flat = board.ravel()
        occupied = np.flatnonzero(((flat>=1)&(flat<=11))|(flat>=16))
        solid = sum(BITS[i] for i in occupied if i!=start)
        if self.native_obstacles and self.native_image is not None:
            supplemental = self.visible_blocks(flat,start,solid)
            self.visual_blocks = len(supplemental)
            solid |= sum(BITS[cell] for cell in supplemental)
        heads = [(int(i),int(flat[i])-5) for i in np.flatnonzero((flat>=5)&(flat<=8))]
        enemy = [(cell,direction) for cell,direction in heads if gap(cell,start)<=12]
        arrival,fringe = forecast(enemy,solid)
        items = {int(i):int(flat[i]) for i in np.flatnonzero((flat>=12)&(flat<=15))}
        self.tail_planned = {cell:plan for cell,plan in self.tail_planned.items() if stamp<=plan[0]}
        self.tail_open.intersection_update(self.tail_planned)
        self.tail_open.update(cell for cell in self.tail_planned
                              if cell!=start and not solid & BITS[cell])
        if self.scan_icons is not None and self.native_image is not None:
            if stamp-self.icon_ms>=52:
                found = {y*COLS+x:13 if icon['kind']=='dia' else 14
                         for icon in self.scan_icons(self.native_image) for x,y in (icon['cell'],)
                         if 0<=x<COLS and 0<=y<25}
                self.native_items = {point:kind for point,kind in found.items()
                                     if items.get(point)==kind or self.icon_candidates.get(point)==kind}
                self.icon_candidates = found
                self.icon_ms = stamp
            items.update({point:kind for point,kind in self.native_items.items()
                          if point!=start and not solid & BITS[point]})
        if observed:
            if self.previous != start:
                step = self.previous
                crossed = []
                for _ in range(2):
                    if step is None:
                        break
                    step = NEXT[step][heading]
                    crossed.append(step)
                    if step==start or step<0:
                        break
                if step==start:
                    for point in crossed:
                        self.trail.appendleft(point)
                        self.tail.step_head()
                        if point in self.tail_open:
                            _,owner = self.tail_planned[point]
                            self.tail_events.append(dict(event='cleared_tail_cell_entered',cell=xy(point),
                                                         owner=owner,at=stamp))
                            self.tail_open.discard(point)
                            self.tail_planned.pop(point,None)
                        held = self.item_seen.pop(point,None)
                        if held and held[0]<=14 and held[2]>=2 and stamp-held[1]<180 and point not in items:
                            kind = held[0]
                            self.pickups[{12:'bean',13:'dia',14:'grn'}[kind]] += 1
                            self.pickup_events.append(dict(kind=kind,cell=xy(point),stamp_ms=stamp))
                            self.life_growth += 5 if kind==13 else int(kind==12)
                            self.tail.ate(5 if kind==13 else int(kind==12))
                            if kind==14:
                                self.last_green_ms=stamp
                elif self.eye is not None:
                    self.trail.clear()
                    self.trail.appendleft(start)
                self.previous = start
        for point,kind in items.items():
            seen = self.item_seen.get(point)
            count = seen[2]+1 if seen and seen[0]==kind and stamp-seen[1]<120 else 1
            self.item_seen[point] = kind,stamp,count
        self.item_seen = {p:v for p,v in self.item_seen.items() if stamp-v[1]<260}
        seen_tail = np.flatnonzero(flat==9)
        self.tail_forecast = self.tail.forecast(flat,int(seen_tail[0]) if len(seen_tail)==1 else None,
                                               start,self.trail,stamp,self.witness.speed)
        self.safety_arc = self.body_arc(start,int(seen_tail[0]) if len(seen_tail)==1 else None)
        wake = self.tail.wake
        if observed and len(wake)>=2 and start==wake[-2] and not solid & BITS[wake[-1]]:
            if self.last_gap_head!=start:
                self.one_gap_steps += 1
                self.last_gap_head = start
                self.tail_events.append(dict(event='one_cell_gap',head=xy(start),open=xy(wake[-1]),
                                             tail=xy(self.tail.cell),chain=self.one_gap_steps,at=stamp))
        elif observed and start!=self.last_gap_head:
            self.one_gap_steps = 0
        rival_tail_cells = np.flatnonzero(flat==10).tolist()
        rival_releases = self.rival_tails.update(flat,rival_tail_cells,start,stamp,self.witness.speed)
        if self.native_image is not None and self.global_targets and not self.harvest_baseline:
            self.visible_tail.update(self.native_image,flat,rival_tail_cells,start,stamp)
        self.tail_sources = tuple([self.tail,*[track for track,_ in rival_releases]])
        self.release_times = dict(self.tail.times)
        self.release_owners = dict.fromkeys(self.release_times,'own')
        releases = dict(self.tail_forecast)
        for track,predictions in rival_releases:
            for cell,step in predictions.items():
                releases[cell] = max(step,releases.get(cell,0))
                self.release_times[cell] = max(track.times[cell],self.release_times.get(cell,0.))
                self.release_owners[cell] = 'opponent'
        self.tail_forecast = releases
        rivals = self.track_rivals(heads,stamp) if self.rival_race else ()
        if rivals:
            for point,direction,rate in rivals:
                if gap(point,start)>10:
                    continue
                along = point
                for step in range(1,5):
                    along = NEXT[along][direction]
                    if along<0 or solid & BITS[along]:
                        break
                    envelope = max(1,round(step*(self.witness.speed/32.)/rate))
                    arrival[along] = min(arrival.get(along,99),envelope)
                    if step<=2:
                        for turn in ((direction-1)%4,(direction+1)%4):
                            side = NEXT[along][turn]
                            if side>=0 and not solid & BITS[side]:
                                fringe[side] = min(fringe.get(side,99),envelope+1)
        return Scene(solid,items,arrival,fringe,releases,rivals)

    def body_arc(self, start, tail):
        if tail is None or tail!=self.tail.cell or not self.trail or self.trail[0]!=start:
            return 0
        occupied = 0
        previous = start
        for point in tuple(self.trail)[1:]:
            if point==start or occupied & BITS[point] or point not in NEXT[previous]:
                return 0
            occupied |= BITS[point]
            if point==tail:
                return occupied
            previous = point
        return 0

    def visible_blocks(self, flat, start, solid):
        votes = np.zeros((25,COLS),dtype=np.uint8)
        for y in (10,16,22):
            for x in (10,16,22):
                r,g,b = np.moveaxis(self.native_image[y::32,x::32].astype(np.int16),-1,0)
                votes += (((r>158)&(r-g>24)&(r-b>46))
                          |((b>160)&(b-g>94)&(r-g>20))|((b>174)&(r<105)&(b-g>99)))
        return [int(cell) for cell in np.flatnonzero(votes.ravel()>=8)
                if cell!=start and gap(cell,start)<=9 and not solid & BITS[cell]
                and (flat[cell]==0 or flat[cell]==12)
                and any(adj>=0 and (solid & BITS[adj] or adj in self.trail) for adj in NEXT[cell])]

    def track_rivals(self, heads, stamp):
        unmatched = list(self.rival_tracks)
        current = []
        for point,direction in heads:
            family = self.rival_family(point,direction)
            neighbors = [track for track in unmatched if gap(track.cell,point)<=4 and
                         (family is None or track.family is None or family==track.family)]
            old = min(neighbors,key=lambda track:(
                gap(track.cell,point)+int(track.direction!=direction)),default=None)
            if old is None:
                current.append(RivalMotion(point,direction,stamp,family=family))
                continue
            unmatched.remove(old)
            if point==old.cell:
                current.append(replace(old,direction=direction) if (old.direction-direction)%2==1 else old)
                continue
            ax,ay = xy(old.cell)
            bx,by = xy(point)
            dx,dy = DIRS[direction]
            dt = stamp-old.changed_at
            steps = (bx-ax)*dx+(by-ay)*dy
            rate = steps*1000/dt if dt>0 and (bx-ax)*dy+(by-ay)*dx==0 else 0.
            history = (*old.rates[-4:],rate) if 6.<=rate<=22. else old.rates
            current.append(RivalMotion(point,direction,stamp,history,family if family is not None else old.family))
        self.rival_tracks = current
        return tuple((track.cell,track.direction,track.speed) for track in current)

    def rival_family(self, point, direction):
        if self.native_image is None:
            return None
        x,y = xy(point)
        dx,dy = DIRS[direction]
        x,y = x*32+16-12*dx,y*32+16-12*dy
        crop = self.native_image[max(0,y-6):y+7,max(0,x-6):x+7]
        r,g,b = np.moveaxis(crop.astype(np.int16),-1,0)
        votes = (np.count_nonzero((r>155)&(g>105)&(r-b>55)),
                 np.count_nonzero((b>155)&(r>90)&(r-g>24)),
                 np.count_nonzero((b>155)&(r<100)&(b-g>40)))
        return int(np.argmax(votes)) if max(votes)>crop.shape[0]*crop.shape[1]*.30 else None

    def drain_layering(self):
        events,self.layer_events = self.layer_events,[]
        return events

    def drain_fast_turns(self):
        events,self.fast_events = self.fast_events,[]
        return events

    def drain_pickups(self):
        events,self.pickup_events = self.pickup_events,[]
        return events

    def drain_tail(self):
        events,self.tail_events = self.tail_events,[]
        return events

    def drain_timing(self):
        events,self.timing_events = self.timing_events,[]
        return events

    def drain_survival(self):
        events,self.survival_events = self.survival_events,[]
        return events

    def calibrate_bend(self, turn, stamp, speed, *, learn):
        error = -pixels_to_corner(turn.corner,turn.source,self.eye)
        lead = self.lead
        if abs(error)<=52:
            if learn:
                self.lead = max(.070,min(.138,lead+.16*max(-24.,min(24.,error))/speed))
            self.timing_events.append(dict(corner=xy(turn.corner),error_px=round(error,2),
                                           before_ms=round(1000*lead,2),after_ms=round(1000*self.lead,2),
                                           speed_px_s=round(speed,2),age_ms=round(stamp-turn.stamp,2)))

    def follow_fast_u(self, scene, start, heading, stamp, observed, sent):
        pair = self.fast_u
        self.fast_u_first_report = None
        if not pair or not sent:
            return None
        now = stamp + self.replay_lag*1000 if self.replay_lag is not None else perf_counter()*1000
        if pair.first_report is None and sent.direction==pair.first+1 and sent.timestamp_ms>=pair.offered:
            pair.first_report = sent.timestamp_ms
        if pair.first_report is None:
            if stamp-pair.offered>150:
                self.fast_u = None
            return None
        if observed and heading==pair.first and start==pair.exit_corner:
            pair.middle_seen = True
            self.get_existing(scene,start,heading,stamp,observed)
        if (pair.second_report is None and sent.direction==pair.second+1
                and 0<sent.timestamp_ms-pair.first_report<=60):
            pair.second_report = sent.timestamp_ms
            self.fast_events.append(dict(event='pair_sent',first=pair.first+1,second=pair.second+1,
                                         first_report_ms=pair.first_report,second_report_ms=pair.second_report,
                                         interval_ms=pair.second_report-pair.first_report,
                                         corners=(xy(pair.corner),xy(pair.exit_corner))))
        if pair.second_report is not None:
            exit_cell = NEXT[pair.exit_corner][pair.second]
            if observed and heading==pair.second and (start==exit_cell or self.eye is not None
                    and start==NEXT[exit_cell][pair.second]):
                if pair.middle_seen:
                    verified = dict(event='pair_realized',first=pair.first+1,second=pair.second+1,
                                    interval_ms=pair.second_report-pair.first_report,
                                    corners=(xy(pair.corner),xy(pair.exit_corner)))
                    self.fast_events.append(verified)
                    if self.planned and 'layer' in self.planned:
                        self.planned.setdefault('fast_pairs',{})[(pair.corner,pair.exit_corner)] = verified
                self.fast_u = None
                self.pending = None
                return None
            if now-pair.second_report <= 220:
                self.reason = 'fast_u_wait_for_motion'
                return pair.second,(pair.second,)
            self.fast_u = None
            return None
        elapsed = now-pair.first_report
        exit_cell = NEXT[pair.exit_corner][pair.second]
        if elapsed>=59.5 or not scene.safe(exit_cell):
            self.fast_u = None
            return None
        if elapsed>=37:
            self.fast_u_first_report = pair.first_report
            self.reason = 'fast_u_second'
            return pair.second,(pair.second,)
        self.reason = 'fast_u_first_hold'
        return pair.first,(pair.first,)

    def record_layer(self, index, stamp, heading, observed=True):
        route = self.planned
        if 'layer' not in route or not observed or index==0:
            return
        if route['moves'][index-1]!=heading:
            return
        seen = route.setdefault('seen',set())
        seen.add(index)
        samples = route['witnesses']
        point = xy(route['cells'][index])
        lateral = 1 if DIRS[heading][0] else 0
        if (self.eye is not None and abs(self.eye[lateral]-(point[lateral]*32+16))<=8
                and (not samples or index>samples[-1]['index'])):
            samples.append(dict(cell=point,eye=self.eye,facing=DIRS[heading],index=index,capture_ms=stamp))
        if index!=len(route['moves']) or route.get('verified'):
            return
        legs = layer_legs(route['moves'])
        if not legs:
            return
        for leg_number,(first,last,direction) in enumerate(legs):
            visual = [sample for sample in samples if first<=sample['index']<=last]
            if leg_number in (1,3):
                if not visual and not {first,last}.issubset(seen):
                    return
            else:
                axis = 0 if DIRS[direction][0] else 1
                if len(visual)<2 or abs(visual[-1]['eye'][axis]-visual[0]['eye'][axis])<52:
                    return
        route['verified'] = True
        self.layers_completed += 1
        cells = route['cells']
        fast_pairs = route.get('fast_pairs',{})
        timing = [fast_pairs[key] for key in ((cells[legs[a][1]],cells[legs[b][1]]) for a,b in ((0,1),(2,3)))
                  if key in fast_pairs]
        self.layer_events.append(dict(kind='completed',pattern='double_u',id=route['layer'],trigger=route['trigger'],
                                      path=tuple(map(xy,route['cells'])),witnesses=samples,
                                      observed_steps=sorted(seen),legs=legs,fast_pairs=timing))

    def get_existing(self, scene, start, heading, stamp, observed=True):
        route = self.planned
        if not route:
            return None
        prev = route['index']
        path,moves = route['cells'],route['moves']
        idx = next((i for i in range(prev,min(len(path),prev+4)) if path[i]==start),None)
        if idx is None:
            return None
        if idx>prev and moves[idx-1]!=heading:
            if idx==len(moves) or moves[idx]!=heading:
                return None
        self.record_layer(idx,stamp,heading,observed)
        route['index'] = idx
        if idx==len(moves):
            return None
        safe = 0
        for step,cell in enumerate(path[idx+1:],1):
            if not scene.safe(cell,step,speculative='tail_follow' in route):
                if ('tail_follow' in route and step==1 and moves[idx]!=heading
                        and 0<self.release_times.get(cell,999)<80 and cell not in scene.arrival):
                    safe = step
                    continue
                break
            safe = step
        if (safe < min(4,len(moves)-idx)
                or ('layer' in route and safe!=len(moves)-idx)):
            return None
        if 'goal' in route and idx>=4 and (
                route['goal'] not in scene.items or idx>=8):
            return None
        if 'layer' not in route and idx>=5 and all(m==heading for m in moves[idx:idx+3]):
            return None
        return path[idx:idx+safe+1],moves[idx:idx+safe]

    def plan_route(self, scene, start, heading, stamp, forced):
        if self.planned and 'layer' in self.planned and self.planned['index']<len(self.planned['moves']):
            self.layer_events.append(dict(kind='abandoned',id=self.planned['layer'],
                                          progress=self.planned['index'],reason='route_invalidated'))
            self.last_layer_ms=stamp
        length = max(4+self.life_growth,max(scene.releases.values(),default=0)-1)
        near_tails = [track for track in self.tail_sources if track.cell is not None and track.path
                      and gap(start,track.cell)<=9]
        open_area = fill_count(start,scene.solid,85)
        narrow = open_area<=max(19,min(48,length+9))
        escape_scene = scene
        if scene.releases:
            scene = replace(scene,releases={})
        baseline = None
        danger_near = any(gap(start,cell)<=3 for cell in scene.arrival)
        if (not self.harvest_baseline and near_tails and (self.eye is not None or self.recovery_eye is not None)
                and escape_scene.releases and (narrow or danger_near)):
            baseline = search(scene,start,heading,forced=forced,length=length,horizon=11)
            ordinary_exit = fill_count(baseline.cells[-1],scene.solid|baseline.mask,32)
            if len(baseline.moves)<9 or (narrow and ordinary_exit<17):
                future = search(escape_scene,start,heading,forced=forced,length=length,horizon=12)
                alternatives = [(future.cells,future.moves)]
                for track in near_tails[:2]:
                    via_wake = follow_tail(escape_scene,start,heading,track.wake,track.path,forced=forced)
                    if via_wake is not None:
                        alternatives.append(via_wake)
                for cells,moves in alternatives:
                    route_mask = sum(BITS[cell] for cell in cells)
                    exit_space = fill_count(cells[-1],escape_scene.solid_at(len(moves))|route_mask,48)
                    uses_release = any(cell in escape_scene.releases for cell in cells[1:])
                    if uses_release and (len(moves)>=len(baseline.moves)+2 or exit_space>ordinary_exit+7):
                        self.planned = dict(cells=cells,moves=moves,index=0,tail_follow=True)
                        return cells,moves
        pickup_close = any(kind>=13 and gap(start,cell)<=3 for cell,kind in scene.items.items())
        demonstration = (self.verify_layering and self.layers_completed==0
                         and 4<self.match_elapsed<45 and (length>=12 or self.match_elapsed>=24))
        pocket = (length>=10 and fill_count(start,scene.solid,75)<=max(32,min(65,2*length+8)))
        on_stairs = staircase(self.trail) and not pickup_close
        pressure = 0
        if on_stairs:
            sx,sy = xy(start)
            pressure = sum(bool(scene.solid & BITS[y*COLS+x])
                           for x in range(max(0,sx-3),min(COLS,sx+4))
                           for y in range(max(0,sy-3),min(25,sy+4)))
        compensate = on_stairs and pressure>=9
        layer = None
        if (not self.harvest_baseline and self.eye is not None and stamp-self.last_layer_ms>1500
                and (pocket or compensate or demonstration and not pickup_close)):
            bridge = 1 if self.fast_uturns and self.witness.speed>=450 else 2
            layer = sweep(scene,start,heading,length=length,forced=forced,bridge=bridge)
        if layer:
            cells,moves = layer
            self.layer_number += 1
            self.last_layer_ms = stamp
            trigger = 'pocket' if pocket else 'staircase_compensation' if compensate else 'verification'
            self.planned = dict(cells=cells,moves=moves,index=0,layer=self.layer_number,trigger=trigger,witnesses=[])
            self.layer_events.append(dict(kind='planned',pattern='double_u',id=self.layer_number,trigger=trigger,
                                          path=tuple(map(xy,cells)),legs=layer_legs(moves)))
            return cells,moves
        if self.global_targets and self.eye is not None:
            self.race_log = {}
            directed = resource_route(scene,start,heading,forced=forced,length=length,
                                      boost_left=max(0.,10.-(stamp-self.last_green_ms)/1000),
                                      elapsed=self.match_elapsed,own_speed=self.witness.speed/32.,
                                      race_log=self.race_log)
            if directed:
                _,cells,moves,goal = directed
                self.planned = dict(cells=cells,moves=moves,index=0,goal=goal)
                return cells,moves
        plan = baseline or search(scene,start,heading,forced=forced,length=length)
        if not plan.moves and forced:
            plan = search(scene,start,heading,length=length)
        self.planned = dict(cells=plan.cells,moves=plan.moves,index=0)
        return plan.cells,plan.moves

    def protect_route(self, scene, start, heading, path, moves, forced, stamp):
        if self.harvest_baseline or any(flag in self.planned for flag in ('tail_follow','layer','survival')):
            return path,moves
        length = 4+self.life_growth
        limit = min(35,max(17,length//2+8))
        defense = replace(scene,solid=scene.solid|self.safety_arc,releases={})
        remaining = route_room(defense,path,limit)
        arc_conflict = any(defense.solid & BITS[point] for point in path[1:5])
        curling = curls_into_recent_path(self.trail,moves,heading)
        if arc_conflict:
            remaining = 0
        if remaining>=limit-5:
            return path,moves

        if stamp-self.last_layer_ms>850:
            folded = (layer_after_stair_bend(defense,self.trail,start,heading,moves,length=length,forced=forced)
                      or layer_from_stairs(defense,start,heading,moves,length=length,forced=forced))
            if folded:
                course,directions = folded
                done = course.index(start)
                if route_room(defense,course[done:],limit)>=remaining+5:
                    self.layer_number += 1
                    self.last_layer_ms = stamp
                    trigger = 'staircase_compensation'
                    self.planned = dict(cells=course,moves=directions,index=done,layer=self.layer_number,
                                        trigger=trigger,witnesses=[])
                    if done:
                        self.seed_layer_witnesses(course,directions,done,stamp)
                    self.layer_events.append(dict(kind='planned',pattern='double_u',id=self.layer_number,
                                                  trigger=trigger,path=tuple(map(xy,course)),legs=layer_legs(directions),
                                                  observed_prefix_steps=done))
                    return course[done:],directions[done:]

        safe = search(defense,start,heading,forced=forced,length=length,horizon=12,survival=True)
        if curling and curls_into_recent_path(self.trail,safe.moves,heading):
            branch = next(i for i,move in enumerate(safe.moves) if move!=heading)
            safe = search(defense,start,heading,forced=max(forced,branch+1),
                          length=length,horizon=12,survival=True)
        if not safe.moves and forced:
            safe = search(defense,start,heading,length=length,horizon=12,survival=True)
        opened = route_room(defense,safe.cells,limit)
        event = dict(at=stamp,head=xy(start),old_room=remaining,escape_room=opened,tight_turn=curling,
                     original=tuple(map(xy,path[:8])),escape=tuple(map(xy,safe.cells[:8])))
        divergence = next((i for i,(before,after) in enumerate(zip(path,safe.cells)) if before!=after),None)
        if (divergence is not None and divergence<=3 and len(safe.moves)>=7 and opened>=remaining+6):
            self.survival_events.append(dict(event='avoid_self_enclosure',**event))
            self.planned = dict(cells=safe.cells,moves=safe.moves,index=0,survival=True)
            return safe.cells,safe.moves
        if self.last_survival_probe!=path[:4]:
            self.last_survival_probe = path[:4]
            self.survival_events.append(dict(event='no_wider_exit',**event))
        return path,moves

    def seed_layer_witnesses(self, course, directions, completed, now):
        index = {point:step for step,point in enumerate(course[1:completed+1],1)}
        samples = self.planned['witnesses']
        for point,direction,eye,stamp in self.native_history:
            step = index.get(point)
            if (step is None or now-stamp>850 or directions[step-1]!=direction
                    or (samples and step<=samples[-1]['index'])):
                continue
            cell = xy(point)
            lateral = 1 if DIRS[direction][0] else 0
            if abs(eye[lateral]-(cell[lateral]*32+16))<=8:
                samples.append(dict(cell=cell,eye=eye,facing=DIRS[direction],
                                    index=step,capture_ms=stamp))

    def last_exit(self, scene, start, heading, stamp, eye):
        """Try a forecast-risky turn when the forward tile is already occupied."""
        solid = scene.solid|self.safety_arc
        ahead = NEXT[start][heading]
        if ahead>=0 and not solid & BITS[ahead]:
            return None
        if eye is not None and pixels_to_corner(start,heading,eye)<-14.:
            return None
        choices = [(move,NEXT[start][move]) for move in LEGAL[heading][1:]
                   if NEXT[start][move]>=0 and not solid & BITS[NEXT[start][move]]]
        if not choices:
            return None
        action,landing = max(choices,key=lambda choice:(
            scene.arrival.get(choice[1],99)>1,
            fill_count(choice[1],solid|BITS[start],24),
            scene.fringe.get(choice[1],99)))
        self.pending = Turn(heading,action,start,stamp,eye)
        self.rescue_pulse = True
        self.last_rescue_pulse = start,action
        self.route = [xy(start),xy(landing)]
        self.bend = xy(start)
        self.reason = 'last_clear_turn'
        self.survival_events.append(dict(event='last_clear_turn',at=stamp,head=xy(start),
                                         corner=xy(start),direction=action+1,dpad_pulse=True))
        return action,(action,)

    def turn_through_tail_gap(self, scene, start, heading, stamp, eye, lead_px):
        """Cross one retreating tail cell, then turn along the open lane."""
        forward = NEXT[start][heading]
        prefix = (start,)
        solid = scene.solid|self.safety_arc
        speed = self.witness.speed
        for bend,corner in enumerate((start,forward)):
            if corner<0 or (bend and not scene.safe(corner)):
                break
            distance = pixels_to_corner(corner,heading,eye)
            ahead = NEXT[corner][heading]
            if bend:
                prefix += (corner,)
            if -12<=distance<=lead_px and (ahead<0 or solid & BITS[ahead]):
                for action in LEGAL[heading][1:]:
                    landing = NEXT[corner][action]
                    if (landing<0 or self.safety_arc & BITS[landing] or not solid & BITS[landing]
                            or scene.arrival.get(landing,99)<=bend+3):
                        continue
                    egress = NEXT[landing][heading]
                    if not scene.safe(egress,bend+2) or fill_count(egress,solid,16)<16:
                        continue
                    release = self.visible_tail.clearance(landing,action,stamp)
                    deadline = 1000.*(max(0.,distance)+32.)/speed
                    if release is None or release+16.>=deadline:
                        continue
                    route = prefix+(landing,egress)
                    moves = (heading,)*bend+(action,heading)
                    self.pending = Turn(heading,action,corner,stamp,eye,stamp+deadline,action)
                    self.planned = dict(cells=route,moves=moves,index=0,survival=True)
                    self.rescue_pulse = True
                    self.route = list(map(xy,route))
                    self.bend = xy(corner)
                    self.reason = 'turn_through_tail_gap'
                    self.tail_events.append(dict(event='turn_through_visible_tail',cell=xy(landing),
                                                 owner='opponent',exit=xy(egress),direction=action+1,
                                                 time_to_release_ms=round(release,1),
                                                 arrival_deadline_ms=round(deadline,1),at=stamp))
                    return action,moves[bend:]
        return None

    def follow(self, scene, start, heading, stamp, observed, sent):
        self.rescue_pulse = False
        eye = self.eye
        speed = self.witness.speed
        if self.pending_calibration is not None:
            previous = self.pending_calibration
            if stamp-previous.stamp>280 or heading!=previous.action:
                self.pending_calibration = None
            elif eye is not None and observed:
                self.calibrate_bend(previous,stamp,speed,learn=False)
                self.pending_calibration = None
        lag = self.replay_lag if self.replay_lag is not None else max(0.,min(.065,(perf_counter()*1000-stamp)/1000))
        lead_px = speed*(lag+self.lead+.010)
        next_cell = NEXT[start][heading]
        next_again = NEXT[next_cell][heading] if next_cell>=0 else -1
        forward_danger = not scene.safe(next_cell) or not scene.safe(next_again,2)
        recovering = not observed and self.recovery_eye is not None and forward_danger
        steering_eye = eye if eye is not None else self.recovery_eye if recovering else None
        quick = self.follow_fast_u(scene,start,heading,stamp,observed,sent)
        if quick is not None:
            return quick
        if self.pending is not None:
            turn = self.pending
            dx,dy = DIRS[turn.action]
            actual = eye is not None and turn.eye is not None and (
                (eye[0]-turn.eye[0])*dx+(eye[1]-turn.eye[1])*dy>=4.)
            x,y = xy(start)
            cx,cy = xy(turn.corner)
            grid_ack = (observed and eye is None and 0<(x-cx)*dx+(y-cy)*dy<=2
                        and (x-cx)*dy+(y-cy)*dx==0)
            entering = NEXT[turn.corner][turn.action]
            margin = 22. if self.release_owners.get(entering)=='opponent' else 12.
            release = self.release_times.get(entering,999)
            if turn.tail_direction is not None:
                estimate = self.visible_tail.clearance(entering,turn.tail_direction,stamp)
                release,margin = (estimate if estimate is not None else 999),16.
            safe_to_finish = (scene.safe(entering) or turn.vacancy_deadline_ms is not None
                              and stamp+release+margin<turn.vacancy_deadline_ms)
            passed = (steering_eye is not None and heading==turn.source
                      and pixels_to_corner(turn.corner,turn.source,steering_eye)<-23.)
            if heading==turn.action and (actual or grid_ack):
                if actual:
                    self.calibrate_bend(turn,stamp,speed,learn=True)
                else:
                    self.pending_calibration = turn
                self.pending = None
                if turn.tail_direction is not None:
                    egress = NEXT[entering][turn.source]
                    if (scene.safe(egress) and (start==entering
                            or eye is not None and pixels_to_corner(entering,heading,eye)<=lead_px)):
                        self.pending = Turn(heading,turn.source,entering,stamp,eye)
                        self.rescue_pulse = True
                        self.bend = xy(entering)
                        self.reason = 'turn_out_of_tail_gap'
                        self.tail_events.append(dict(event='turn_out_of_visible_tail',cell=xy(entering),
                                                     exit=xy(egress),direction=turn.source+1,at=stamp))
                        return turn.source,(turn.source,)
            elif (not passed and stamp-turn.stamp<=220 and (heading in (turn.source,turn.action) or not observed)
                  and (heading==turn.action or (not observed and not recovering and turn.tail_direction is None)
                       or safe_to_finish)):
                self.reason = 'await_turn'
                return turn.action,(turn.action,)
            else:
                if passed:
                    self.survival_events.append(dict(event='missed_bend_replan',at=stamp,
                                                     head=xy(start),corner=xy(turn.corner)))
                self.pending = None
                self.planned = None
        held = heading
        if not observed and sent is not None:
            held = sent.direction-1
            if self.recovery_eye is None:
                self.reason = 'await_head_observation'
                return held,(held,)
        forced = 0
        # The snake keeps moving during capture, inference and game input lag.
        if steering_eye is not None:
            needed = max(0,min(3,ceil((lead_px-pixels_to_corner(start,heading,steering_eye)-9)/32)))
            cell = start
            for offset in range(1,needed+1):
                cell = NEXT[cell][heading]
                if not scene.safe(cell,offset):
                    break
                forced = offset
        elif scene.safe(NEXT[start][heading]):
            forced = 1
        planned = self.get_existing(scene,start,heading,stamp,observed)
        if (not self.harvest_baseline and recovering
                and (planned is None or not any(key in self.planned for key in ('survival','tail_follow')))):
            defense = replace(scene,solid=scene.solid|self.safety_arc,releases={})
            safe = search(defense,start,heading,forced=forced,length=4+self.life_growth,horizon=9,survival=True)
            if len(safe.moves)>=3:
                self.planned = dict(cells=safe.cells,moves=safe.moves,index=0,survival=True)
                planned = safe.cells,safe.moves
            else:
                planned = None
        if planned is None:
            planned = self.plan_route(scene,start,heading,stamp,forced)
            if 'tail_follow' in self.planned:
                for step,cell in enumerate(planned[0][1:9],1):
                    if cell in scene.releases and scene.safe(cell,step,speculative=True):
                        self.tail_planned[cell] = (stamp+850,self.release_owners.get(cell,'unknown'))
                        self.tail_events.append(dict(event='future_tail_route',cell=xy(cell),steps=step,
                                                     owner=self.release_owners.get(cell,'unknown'),
                                                     release=scene.releases[cell],at=stamp))
        path,moves = planned
        if self.global_targets and observed and len(moves)>=3:
            path,moves = self.protect_route(scene,start,heading,path,moves,forced,stamp)
        if not self.harvest_baseline and self.global_targets and steering_eye is not None and len(moves)<4:
            gate = self.turn_through_tail_gap(scene,start,heading,stamp,steering_eye,lead_px)
            if gate is not None:
                return gate
        self.route = list(map(xy,path))
        self.bend = None
        if not moves:
            if not self.harvest_baseline and (observed or recovering):
                result = self.last_exit(scene,start,heading,stamp,steering_eye)
                if result is not None:
                    return result
            self.reason = 'trapped'
            return held,(held,)
        self.reason = ('tail_escape' if 'tail_follow' in self.planned else 'layering' if 'layer' in self.planned
                       else 'escape_before_pocket' if 'survival' in self.planned else
                       'resource_route' if 'goal' in self.planned else 'route')
        if not observed and not recovering and scene.safe(NEXT[start][held]):
            self.reason = 'hold_during_occlusion'
            return held,(held,)
        bend = next((i for i,m in enumerate(moves) if m!=heading),None)
        if bend is None:
            return heading,moves
        corner = path[bend]
        self.bend = xy(corner)
        action = moves[bend]
        adjustment = 0.
        if steering_eye is not None:
            remaining = pixels_to_corner(corner,heading,steering_eye)
            if self.global_targets and 'tail_follow' not in self.planned:
                defense = replace(scene,solid=scene.solid|self.safety_arc,releases={})
                adjustment = corner_margin(defense,corner,heading,action,bend+1)
            if remaining>lead_px+speed*adjustment and (bend or scene.safe(NEXT[start][heading])):
                return heading,moves
        elif bend:
            return heading,moves
        landing = path[bend+1]
        clear = scene.safe(landing,bend+1)
        vacancy_deadline = None
        if not clear and 'tail_follow' in self.planned and steering_eye is not None:
            lead_to_bend = 1000*pixels_to_corner(corner,heading,steering_eye)/speed
            margin = 22. if self.release_owners.get(landing)=='opponent' else 12.
            clear = (self.release_times.get(landing,999)+margin<lead_to_bend
                     and scene.arrival.get(landing,99)>bend+2)
            if clear:
                vacancy_deadline = stamp+lead_to_bend
                self.tail_events.append(dict(event='turn_for_future_gap',cell=xy(landing),
                                             owner=self.release_owners.get(landing,'unknown'),
                                             time_to_release_ms=self.release_times[landing],
                                             time_to_bend_ms=lead_to_bend,at=stamp))
        if bend>2 or not clear:
            if not self.harvest_baseline and (recovering or observed):
                result = self.last_exit(scene,start,heading,stamp,steering_eye)
                if result is not None:
                    return result
            return heading,moves
        if self.global_targets and not self.harvest_baseline:
            solid = scene.solid | sum(BITS[cell] for cell in path[:bend+1])
            travel = max(13,min(40,(4+self.life_growth)//2+6))
            straight = NEXT[corner][heading]
            if (scene.safe(straight,bend+1) and fill_count(path[bend+1],solid,travel)<travel
                    and fill_count(straight,solid,travel)>=travel):
                self.planned = None
                self.reason = 'avoid_closing_pocket'
                return heading,(heading,)
        self.pending = Turn(heading,action,corner,stamp,eye,vacancy_deadline)
        if recovering:
            key = corner,action
            if key!=self.last_rescue_pulse and (sent is None or stamp-sent.timestamp_ms>=28):
                self.rescue_pulse = True
                self.last_rescue_pulse = key
            self.survival_events.append(dict(event='occluded_escape_turn',at=stamp,
                                             head=xy(start),corner=xy(corner),direction=action+1,
                                             dpad_pulse=self.rescue_pulse))
        if adjustment:
            self.survival_events.append(dict(event='corner_margin',at=stamp,head=xy(start),
                                             corner=xy(corner),adjustment_ms=1000*adjustment))
        if (self.fast_uturns and observed and eye is not None and speed>=450 and len(moves)>=bend+4
                and moves[bend+1]==(heading+2)%4 and scene.safe(path[bend+2],bend+2)):
            self.fast_u = FastU(action,moves[bend+1],corner,path[bend+1],stamp)
        self.reason = 'send_turn'
        return action,moves[bend:]

    def decide(self, board, head, timestamp_ms, sent):
        start = head.y*COLS+head.x
        heading = head.state_id-1
        scene = self.update_scene(board,start,heading,head.observed,timestamp_ms)
        direction,plan = self.follow(scene,start,heading,timestamp_ms,head.observed,sent)
        return Decision(direction+1,self.boost_mode=='hold',.83 if head.observed else .52,
                        tuple(move+1 for move in plan[:3]),direction!=heading)
