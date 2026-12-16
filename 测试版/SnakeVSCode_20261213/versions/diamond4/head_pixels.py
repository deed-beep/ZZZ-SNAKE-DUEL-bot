"""Read sub-cell red-snake eye position from the native video crop."""

from collections import deque
from math import hypot
from statistics import median

import cv2
import numpy as np

from board_route_search import DIRS as VECTORS


def distance(a, b):
    return abs(a[0]-b[0])+abs(a[1]-b[1])


class LocalEyes:
    def __init__(self):
        from calibrated.eye_features import eye_pairs, params, visual_heading, white_slits
        self.slits, self.pairs, self.heading = white_slits, eye_pairs, visual_heading
        self.params = params(1.)
        self.reset()

    def reset(self):
        self.latest = None
        self.straights = deque(maxlen=12)
        self.speeds = deque(maxlen=18)

    def measure(self, rgb, head, stamp, expected=None):
        # The CNN narrows the native eye search to about three cells on a side.
        heading = VECTORS[head.state_id-1]
        origin = (head.x*32+16-heading[0]*11, head.y*32+16-heading[1]*11)
        left, top = max(0, int(origin[0])-48), max(0, int(origin[1])-48)
        right, bottom = min(928, int(origin[0])+49), min(800, int(origin[1])+49)
        tile = cv2.cvtColor(rgb[top:bottom,left:right], cv2.COLOR_RGB2BGR)
        marks = self.slits(tile, self.params)
        if len(marks) < 2 or len(marks) > 12:
            return None
        options = []
        for pair in self.pairs(tile, marks, self.params):
            mx,my = pair['mid']
            eye = (mx+left, my+top)
            gap = hypot(eye[0]-origin[0], eye[1]-origin[1])
            if gap > 27 or pair['hits'] < 21:
                continue
            facing = self.heading(tile, (mx,my), pair['axis'], self.params)
            if facing not in VECTORS:
                continue
            if facing != heading and facing != expected and (head.observed or facing == (-heading[0],-heading[1])):
                continue
            cell = (min(28,max(0,int((eye[0]+16*facing[0])//32))),
                    min(24,max(0,int((eye[1]+16*facing[1])//32))))
            if distance(cell,(head.x,head.y)) > 1:
                continue
            if self.latest is not None:
                before,previous,_ = self.latest
                if 0 < stamp-before < 135 and hypot(eye[0]-previous[0],eye[1]-previous[1]) > 10+ .56*(stamp-before):
                    continue
            options.append((gap + .025*pair['quality'], eye, facing, cell))
        if not options:
            return None
        _,eye,facing,cell = min(options)
        axis = 0 if facing[0] else 1
        if self.straights and (self.straights[-1][2]!=facing or stamp-self.straights[-1][0]>120
                               or abs(eye[1-axis]-self.straights[-1][1][1-axis])>6):
            self.straights.clear()
        self.straights.append((stamp,eye,facing))
        while stamp-self.straights[0][0]>310:
            self.straights.popleft()
        dt=stamp-self.straights[0][0]
        if dt>=135:
            speed=(eye[axis]-self.straights[0][1][axis])*facing[axis]*1000/dt
            if 175<=speed<=580:
                self.speeds.append(speed)
        self.latest=stamp,eye,facing
        return eye,cell,facing

    @property
    def speed(self):
        return median(self.speeds) if self.speeds else 375.


