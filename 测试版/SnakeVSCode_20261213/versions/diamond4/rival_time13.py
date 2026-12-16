"""Convert observed opponent progress into hard vs soft near-turn occupancy."""
from dataclasses import replace
from board_route_search import BITS,NEXT,LEGAL,gap

def adjust(scene,start,tracks,stamp,speed):
    if not tracks:return scene,(0,0,0)
    arrival=dict(scene.arrival);fringe=dict(scene.fringe)
    soften=set();protect=set();cut=set();watch=set()
    for tr in tracks:
        c=tr.cell;d=tr.direction
        if gap(c,start)>9:continue
        front=NEXT[c][d]
        blocked=front<0 or bool(scene.solid & BITS[front])
        sides=[NEXT[c][s] for s in LEGAL[d][1:] if NEXT[c][s]>=0 and not scene.solid & BITS[NEXT[c][s]]]
        age=stamp-tr.changed_at
        if blocked:
            if len(sides)==1 and age<155:cut.add(sides[0])
            else:watch.update(sides)
            continue
        protect.add(front)
        second=NEXT[front][d]
        if second>=0 and not scene.solid & BITS[second]:
            # Slow or stalled rivals retain their first cell. Their second cell
            # stays a soft risk until forward progress is observed.
            if age>158 or (len(tr.rates)>=2 and tr.speed<.76*speed/32):
                soften.add(second)
            else:protect.add(second)
        if age<145:
            watch.update(sides)
            for s in LEGAL[d][1:]:
                cross=NEXT[front][s]
                if cross>=0 and not scene.solid & BITS[cross]:watch.add(cross)
    soft=0
    for c in soften-protect-cut:
        if arrival.get(c,99)<=2:
            arrival[c]=3;fringe[c]=min(1,fringe.get(c,99));soft+=1
    hard=0
    for c in cut:
        if arrival.get(c,99)>2:hard+=1
        arrival[c]=min(2,arrival.get(c,99))
    stronger=0
    for c in watch-cut:
        if fringe.get(c,99)>0:stronger+=1
        fringe[c]=0
    return replace(scene,arrival=arrival,fringe=fringe),(soft,hard,stronger)
