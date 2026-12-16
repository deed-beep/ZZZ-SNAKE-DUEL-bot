"""Estimate when the visible red tail will free cells near its endpoint."""

from collections import deque
from math import ceil
from statistics import median

import cv2
import numpy as np

from board_route_search import DIRS, NEXT, gap, xy


class TailRelease:
    def __init__(self):
        self.moves = deque(maxlen=5)
        self.wake = deque(maxlen=8)
        self.times = {}
        self.path = ()
        self.cell = self.candidate = self.behind = None
        self.changed_at = self.candidate_at = 0.
        self.growth_debt = 0

    def step_head(self):
        self.growth_debt = max(0,self.growth_debt-1)

    def ate(self, amount):
        self.growth_debt += amount

    def observe(self, seen, now):
        if seen is None:
            self.candidate = None
            return
        if seen!=self.candidate:
            self.candidate = seen
            self.candidate_at = now
            if self.cell is None or seen not in NEXT[self.cell] or not self.moves:
                return
        if seen==self.cell or (now-self.candidate_at<12 and
                               (self.cell is None or seen not in NEXT[self.cell] or not self.moves)):
            return
        before = self.cell
        stamp = self.candidate_at
        interval = stamp-self.changed_at
        if before is not None and seen in NEXT[before] and 32<=interval<=195:
            self.moves.append(interval)
            self.behind = before
            self.wake.append(before)
        else:
            self.moves.clear()
            self.behind = None
            self.wake.clear()
        self.cell = seen
        self.changed_at = stamp

    def forecast(self, board, seen, head, reverse_trail, now, head_speed):
        self.observe(seen,now)
        self.times = {}
        self.path = ()
        if seen!=self.cell or seen is None or len(self.moves)<2 or self.growth_debt>8:
            return {}
        period = median(tuple(self.moves)[-3:])
        age = now-self.changed_at
        if age>max(150.,1.6*period):
            return {}
        head_period = 32000./max(180.,head_speed)
        start = max(.35*period,period-age)+.45*max(period,head_period)+self.growth_debt*head_period
        self.path = tuple(self.ordered_tail(board,head,reverse_trail))
        self.times = {point:start+offset*period for offset,point in enumerate(self.path)}
        return {point:ceil(when/head_period) for point,when in self.times.items()}

    def ordered_tail(self, board, head, reverse_trail):
        recent = {}
        trail = tuple(reverse_trail)
        for before,after in zip(trail,trail[1:]):
            if after<0 or before not in NEXT[after]:
                break
            recent.setdefault(after,before)
        path = [self.cell]
        previous = self.behind
        for _ in range(7):
            here = path[-1]
            choices = [point for point in NEXT[here] if point>=0 and point!=previous
                       and point!=head and point not in path and board[point]==11]
            hinted = recent.get(here)
            if hinted in choices and (len(choices)==1 or recent.get(hinted) in NEXT[hinted]):
                follow = hinted
            elif len(choices)==1:
                follow = choices[0]
            else:
                break
            previous = here
            path.append(follow)
        return path


class RivalTails:
    def __init__(self):
        self.tracks = []

    def update(self, board, candidates, head, now, head_speed):
        remaining = set(candidates)
        observations = []
        unmatched = []
        for track in self.tracks:
            reference = track.candidate if track.candidate is not None else track.cell
            if reference in remaining:
                observations.append((track,reference))
                remaining.remove(reference)
            elif reference is not None:
                unmatched.append((track,reference))
        for track,reference in unmatched:
            near = [cell for cell in NEXT[reference] if cell in remaining]
            if len(near)==1 and sum(near[0] in NEXT[other] for _,other in unmatched)==1:
                observations.append((track,near[0]))
                remaining.remove(near[0])
        observations.extend((TailRelease(),cell) for cell in sorted(remaining))
        self.tracks = [track for track,_ in observations]
        result = []
        for track,cell in observations:
            forecast = track.forecast(board,cell,head,(),now,head_speed)
            if forecast:
                result.append((track,forecast))
        return result


class VisibleTailEdge:
    """Track a nearby enemy tail tip even when its grid label flickers."""

    def __init__(self):
        self.samples = {}

    @staticmethod
    def measure(rgb, cell, direction):
        x,y = (32*v+16 for v in xy(cell))
        dx,dy = DIRS[direction]
        distance = np.arange(-27,51)
        cross = np.arange(-2,3)[:,None]
        xs,ys = x+dx*distance+dy*cross,y+dy*distance+dx*cross
        if xs.min()<0 or xs.max()>=rgb.shape[1] or ys.min()<0 or ys.max()>=rgb.shape[0]:
            return None
        hsv = cv2.cvtColor(rgb[ys,xs],cv2.COLOR_RGB2HSV).astype(np.int16)
        hue = int(np.median(hsv[:,-12:,0]))
        if 76<=hue<=105:
            return None
        difference = np.abs(hsv[...,0]-hue)
        color = (np.minimum(difference,180-difference)<=11) & (hsv[...,1]>85) & (hsv[...,2]>95)
        occupied = np.count_nonzero(color,axis=0)>=3
        if not np.all(occupied[-6:]):
            return None
        clear = np.flatnonzero(~occupied[:-2] & ~occupied[1:-1] & ~occupied[2:])
        if not len(clear):
            return None
        tip = int(distance[clear[-1]+3])-3
        if not -21<=tip<=36:
            return None
        return (x*dx+y*dy)+tip

    def update(self, rgb, board, tails, head, stamp):
        seeds = {}
        for tail in tails:
            if gap(tail,head)>4:
                continue
            x,y = xy(tail)
            for d,neighbor in enumerate(NEXT[tail]):
                if neighbor>=0 and board[neighbor]==11:
                    seeds[d,y if d%2 else x] = (tail,stamp)
        for key,(tail,label_at,_,_,_) in self.samples.items():
            if key not in seeds and stamp-label_at<=195 and gap(tail,head)<=4:
                seeds[key] = tail,label_at

        prior = self.samples
        self.samples = {}
        for key,(tail,label_at) in seeds.items():
            direction,_ = key
            tip = self.measure(rgb,tail,direction)
            previous = prior.get(key)
            if tip is None:
                if previous is not None and stamp-previous[3]<=80:
                    self.samples[key] = previous
                continue
            if previous is not None:
                _,_,last,last_at,last_rate = previous
                elapsed = stamp-last_at
                if 10<=elapsed<=105 and 1.5<=tip-last<=elapsed*.70:
                    rate = (tip-last)/elapsed
                    if last_rate is not None:
                        rate = .30*rate+.70*last_rate
                    self.samples[key] = tail,label_at,tip,stamp,rate
                    continue
                if 0<elapsed<=65 and -1<=tip-last<1.5:
                    self.samples[key] = tail,label_at,last,last_at,last_rate
                    continue
            self.samples[key] = tail,label_at,tip,stamp,None

    def clearance(self, cell, direction, stamp):
        x,y = xy(cell)
        sample = self.samples.get((direction,y if direction%2 else x))
        if sample is None:
            return None
        tail,_,tip,last_at,rate = sample
        if rate is None or stamp-last_at>80 or gap(tail,cell)>1:
            return None
        dx,dy = DIRS[direction]
        center = (32*x+16)*dx+(32*y+16)*dy
        if not -36<=tip-center<=20:
            return None
        # This opening is for turning out at the center, before traversing the far edge.
        return max(0.,(center+8-tip)/max(.10,rate)-(stamp-last_at))
