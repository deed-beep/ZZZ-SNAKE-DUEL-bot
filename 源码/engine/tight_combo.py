"""Plan a single-cell U or Z from a route whose safety has already been checked."""
import math

DIRS={(1,0),(-1,0),(0,1),(0,-1)}

def plan(route, pending, heading, speed, captured_age, *, safe, max_age=.105):
    if not safe or not pending or not route or captured_age<0 or captured_age>max_age:
        return None
    heading=tuple(heading or ()); first=tuple(pending.get("dir",()))
    corner=tuple(pending.get("cell",()))
    if heading not in DIRS or first not in DIRS or sum(a*b for a,b in zip(heading,first))!=0:
        return None
    route=[tuple(c) for c in route]
    if corner not in route:return None
    i=route.index(corner)
    if i+2>=len(route):return None
    a=route[i+1];b=route[i+2]
    if (a[0]-corner[0],a[1]-corner[1])!=first:return None
    second=(b[0]-a[0],b[1]-a[1])
    if second not in (heading,(-heading[0],-heading[1])):return None
    if not math.isfinite(speed) or not 150<=speed<=650:return None
    remaining=pending.get('remaining')
    if remaining is not None and remaining < max(8.,.5*speed*float(pending.get('issued_lead',.17))):
        return None
    # First actuation and game sampling both have latency; 0.75 cell is an
    # initial hypothesis, not a calibrated game-frame measurement.
    interval=max(.040,min(.145,.75*32./speed))
    return dict(kind='Z' if second==heading else 'U',first=first,second=second,corner=corner,second_corner=a,
                interval=interval,speed=float(speed),path=route)
