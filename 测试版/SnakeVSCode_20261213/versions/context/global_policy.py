"""Closed-loop global CfC policy. The inherited code supplies vision and motion tracking."""
from collections import Counter
from dataclasses import replace
from math import floor
from time import perf_counter

import torch

from board_route_search import BITS, LEGAL, NEXT, DIRS, xy, gap
from decision_control import Decision
from explicit_decision import ExplicitPolicy, Turn, pixels_to_corner
from global_cfc import GlobalCfC, WEIGHTS, WIDTH, encode


class GlobalPolicy(ExplicitPolicy):
    def __init__(self, variant):
        self.variant = variant
        self.alignment = 'original'
        self.resource_mode = 'original'
        self.rival_mode = 'original'
        self.stats = Counter()
        self.net = GlobalCfC().eval()
        weights = WEIGHTS.with_name('global_cfc_v3.pt') if variant in ('v3','v5') else WEIGHTS
        self.net.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
        super().__init__(global_targets=True, native_targets=True, rival_race=True)
        self.boost_mode = 'auto'

    def reset(self):
        super().reset()
        self.state = torch.zeros(1, 3, WIDTH)
        self.last_update = None
        self.last_heading = None
        self.telemetry = None
        self.last_good = None
        self.cnn_sample = self.cnn_track = None
        self.cnn_rescue = False
        self.requested_a = True
        self.rearm_until = -1.
        self.slow_since = None

    def confirmed_motion(self,stamp):
        """Only accept a directional change after actual progress in the new lane."""
        sample = self.cnn_sample
        prior = self.cnn_track
        self.cnn_track = None
        if not sample or not sample['used']:
            return
        x,y,d,score = sample['candidates'][0]
        if score < .90:
            return
        self.cnn_track = stamp,x,y,d,False
        if not prior or prior[3]!=d or not 0 < stamp-prior[0] <= 85:
            return
        dx,dy = DIRS[d-1]
        move = x-prior[1],y-prior[2]
        if move==(dx,dy) or (move==(0,0) and prior[4]):
            self.cnn_track = stamp,x,y,d,True
            return x,y,d

    def refine_head(self, head, stamp):
        if getattr(self,'direct_confidence',None) is not None:
            # The network supplies the cell and direction. Pixel eyes only measure
            # sub-cell position for steering and speed, never relabel a strong peak.
            self.eye=self.recovery_eye=None
            if self.native_image is not None:
                m=self.witness.measure(self.native_image,head,stamp,DIRS[head.state_id-1])
                if m and m[2]==DIRS[head.state_id-1] and tuple(m[1])==(head.x,head.y):
                    self.eye=m[0]
                    self.native_anchor=stamp,m[0],m[2]
                    self.native_history.append((head.y*29+head.x,head.state_id-1,m[0],stamp))
            if self.eye is None:
                estimate=self.predict_missing_head(stamp)
                if estimate and not head.observed:
                    self.stats['motion_fallback']+=1
                    return estimate
                if not estimate or estimate.state_id!=head.state_id or abs(estimate.x-head.x)+abs(estimate.y-head.y)>1:
                    self.recovery_eye=None
            self.stats['direct']+=1
            return head
        refined = super().refine_head(head, stamp)
        self.cnn_rescue = False
        if self.alignment=='fused':
            motion=self.confirmed_motion(stamp)
            if motion:
                x,y,d=motion
                if ((refined.state_id-d)%2==1 and abs(refined.x-x)+abs(refined.y-y)<=3
                        and (not self.eye or self.pending and self.pending.action==d-1)):
                    self.eye=self.recovery_eye=self.native_anchor=self.last_good=None
                    self.cnn_rescue = True
                    self.stats['cnn_motion'] += 1
                    return replace(head,x=x,y=y,state_id=d,observed=True)
        if self.variant == 'v1':
            return refined
        if self.eye is not None:
            self.last_good = (stamp, refined)
        elif self.last_good:
            before, old = self.last_good
            age = stamp - before
            distance = abs(refined.x-old.x) + abs(refined.y-old.y)
            limit = 212 if self.variant == 'v5' else 150
            if 0 < age <= limit and distance > 1.25 + .019 * age:
                predicted = self.predict_missing_head(stamp)
                if predicted:
                    self.stats['jump_rejected'] += 1
                    return predicted
        return refined

    def predict_missing_head(self, stamp):
        estimate = super().predict_missing_head(stamp)
        if estimate or self.variant != 'v5' or not self.native_anchor:
            return estimate
        before, point, facing = self.native_anchor
        age = stamp - before
        if not 130 < age <= 212:
            return None
        # Bridge a short loss of the eye pair at the border. Keep the last
        # confirmed heading until the new lane is observed.
        travel = min(82., age * self.witness.speed / 1000)
        px = tuple(min(bound, max(16., p+travel*d)) for p,d,bound in zip(point,facing,(912,784)))
        self.recovery_eye = px
        return self.head_at(px, DIRS.index(facing))

    def warmup(self):
        self.stats.clear()
        self.pickups.clear()

    @torch.inference_mode()
    def decide(self, board, head, timestamp_ms, sent):
        stamp = timestamp_ms
        start = head.y * 29 + head.x
        heading = head.state_id - 1
        scene = self.update_scene(board, start, heading, head.observed, stamp)
        if self.variant != 'v1':
            # Keep the recent body trail when the recognizer drops an occupied cell.
            trail = set(list(self.trail)[1:4])
            scene = replace(scene, solid=scene.solid | sum(BITS[p] for p in trail
                            if p != start and gap(p,start) <= 3))
        speed = self.witness.speed
        adjustment=None
        if self.rival_mode=='timed':
            from rival_time13 import adjust
            scene,adjustment=adjust(scene,start,self.rival_tracks,stamp,speed)
            for name,count in zip(('rival_relaxed','rival_cut','rival_watch'),adjustment):
                self.stats[name]+=count
        eye = self.eye or self.recovery_eye
        lag = self.replay_lag if self.replay_lag is not None else max(0., min(.065, perf_counter()-stamp/1000))
        lead_px = speed * (lag + self.lead + .010)
        offset = pixels_to_corner(start, heading, eye) if eye else 16.
        margin = 16 if self.variant == 'v2' else 9
        if self.variant == 'v5':
            # The last two lanes by a wall show a one-cell early bias.
            wall = (head.y,28-head.x,24-head.y,head.x)[heading]
            margin = 1 if wall <= 4 else 4
        if self.alignment in ('timed','fused'):
            # v3 full: observed bends concentrated one cell before the requested lane.
            wall=(head.y,28-head.x,24-head.y,head.x)[heading]
            margin=0 if wall<=4 else 3
            if self.eye is None and self.recovery_eye is None:
                margin=4
        steps = max(0, min(3, floor((lead_px - offset + margin) / 32)))
        root, path, blocked = start, [start], 0
        for step in range(1, steps+1):
            ahead = NEXT[root][heading]
            if not scene.safe(ahead, step):
                break
            if self.variant != 'v1' and not any(
                    scene.safe(NEXT[ahead][d], step+1) and not blocked & BITS[NEXT[ahead][d]]
                    for d in LEGAL[heading]):
                self.stats['closed_front'] += 1
                break
            blocked |= BITS[root]
            path.append(ahead)
            root = ahead

        last_a = self.requested_a if self.variant in ('v3','v5') else (sent.boost if sent else True)
        paths=[] if self.resource_mode in ('diamond4','food4') else None
        raw = encode(scene, root, heading, blocked, speed, head.observed, last_a,paths)
        priority=None
        if paths is not None:
            from global_cfc import diamond_routes
            priority=diamond_routes(raw,paths)
        dt = 25 if self.last_update is None else stamp-self.last_update
        if self.last_heading != heading or dt > 150 or dt <= 0:
            self.state.zero_()
        self.last_update, self.last_heading = stamp, heading
        scores, button, self.state = self.net(torch.tensor([raw]), self.state, min(6., max(0., dt/25)))
        self.requested_a = bool(button.item() >= 0)
        if self.variant in ('v3','v5'):
            if self.requested_a and speed < 225 and self.eye and len(self.witness.speeds) >= 3:
                if self.slow_since is None:
                    self.slow_since = stamp
                elif stamp - self.slow_since >= 400 and stamp - self.rearm_until > 1700:
                    self.rearm_until = stamp + 85
                    self.stats['speed_rearm'] += 1
                    self.slow_since = None
            elif speed >= 225 or not self.requested_a:
                self.slow_since = None
        boost = self.requested_a and stamp >= self.rearm_until
        logits = scores[0].tolist()
        moves = LEGAL[heading]
        legal = [i for i, row in enumerate(raw) if row[1]]
        if not legal:
            legal = [i for i, row in enumerate(raw) if row[0]]
        best = max(range(3), key=logits.__getitem__)
        chosen = max(legal, key=logits.__getitem__) if legal else 0
        if priority and priority['routes']:
            routes=priority['routes']
            # Preserve escape moves, immediate power-ups and already issued turns.
            if self.resource_mode=='food4':
                from global_cfc import food_conflict
                valid_routes=food_conflict(raw,paths,priority,chosen)
                priority['bean_route']=paths[chosen][0]==priority['bean']
            else:
                valid_routes=[i for i in routes if raw[chosen][10]<.999 and raw[i][7]<=raw[chosen][7]
                              and raw[i][3]>=min(.50,raw[chosen][3])]
            if valid_routes:
                chosen=max(valid_routes,key=logits.__getitem__)
                priority['applied']=True
        action = moves[chosen]
        source = 'lnn' if legal and best == chosen else 'mask' if legal else 'trapped'
        self.bend = None
        if self.variant != 'v1' and self.pending_calibration:
            old = self.pending_calibration
            if stamp-old.stamp > 260 or heading != old.action:
                self.pending_calibration = None
            elif self.eye:
                self.calibrate_bend(old, stamp, speed, learn=False)
                self.pending_calibration = None
        if self.pending:
            turn = self.pending
            if heading == turn.action:
                if self.variant != 'v1':
                    self.pending_calibration = turn
                if self.eye and turn.eye:
                    dx, dy = DIRS[heading]
                    if (self.eye[0]-turn.eye[0])*dx + (self.eye[1]-turn.eye[1])*dy >= 4:
                        self.calibrate_bend(turn, stamp, speed, learn=True)
                        self.pending_calibration = None
                        if self.variant != 'v1':
                            self.lead = min(.112, max(.087, self.lead))
                self.pending = None
            elif (heading == turn.source and stamp-turn.stamp <= 202
                  and (not eye or pixels_to_corner(turn.corner, heading, eye) >= -20)
                  and scene.safe(NEXT[turn.corner][turn.action])):
                source = 'pending'
                action = turn.action
                self.bend = xy(turn.corner)
            else:
                self.pending = None
                self.stats['cancelled'] += 1
        if source != 'pending' and action != heading:
            self.pending = Turn(heading, action, root, stamp, self.eye)
            self.bend = xy(root)
            self.stats['turns'] += 1
        self.stats[source] += 1
        if priority and priority['routes'] and source!='pending':
            self.stats['diamond_preferred']+=1
            if chosen in priority['routes']:
                self.stats['diamond_followed']+=1
                if best!=chosen:self.stats['diamond_redirect']+=1
        self.stats['frames'] += 1
        self.stats['a_off'] += int(not boost)
        self.reason = 'global_' + source
        self.route = list(map(xy, path))
        if NEXT[root][action] >= 0:
            self.route.append(xy(NEXT[root][action]))
        self.telemetry = dict(source=source, raw_direction=moves[best]+1, scores=[round(v,3) for v in logits],
                              requested_a=self.requested_a, rearming=stamp < self.rearm_until,
                              cnn_rescue=self.cnn_rescue, resource_mode=self.resource_mode, resource_priority=priority,
                              rival_mode=self.rival_mode, rival_adjustment=adjustment,
                              a_logit=round(button.item(),3), root=xy(root), lead_ms=round(self.lead*1000,2),
                              speed=round(speed,2), features=raw, margin_px=margin, lag_ms=round(lag*1000,2),
                              projected_eye=self.recovery_eye if self.eye is None else None)
        return Decision(action+1, boost, float(scores[0].softmax(-1)[chosen]), (action+1,), source != 'lnn')
