"""Search Snake Duel moves directly from occupancy and the timing of hazards."""

from collections import deque
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import groupby
from typing import NamedTuple


COLS, ROWS = 29, 25
SIZE = COLS*ROWS
DIRS = ((0,-1),(1,0),(0,1),(-1,0))
ALL = (1 << SIZE)-1
BITS = tuple(1 << i for i in range(SIZE))


def xy(cell):
    return cell%COLS, cell//COLS


def neighbors(cell):
    x,y = xy(cell)
    return tuple((y+dy)*COLS+x+dx if 0<=x+dx<COLS and 0<=y+dy<ROWS else -1 for dx,dy in DIRS)


NEXT = tuple(neighbors(i) for i in range(SIZE))
ADJ = tuple(sum(BITS[i] for i in sides if i>=0) for sides in NEXT)
EDGE = tuple(min(x,COLS-1-x,y,ROWS-1-y) for x,y in map(xy,range(SIZE)))
LEGAL = tuple((d,(d+1)%4,(d-1)%4) for d in range(4))
LEFT = sum(BITS[y*COLS] for y in range(ROWS))
RIGHT = LEFT << (COLS-1)
popcount = getattr(int,'bit_count',lambda bits:bin(bits).count('1'))


def gap(a, b):
    return abs(a%COLS-b%COLS)+abs(a//COLS-b//COLS)


def staircase(reverse_trail):
    cells = tuple(reverse_trail)[:10]
    steps = []
    for after,before in zip(cells,cells[1:]):
        if after not in NEXT[before]:
            break
        steps.append(NEXT[before].index(after))
    runs = [(direction,sum(1 for _ in run)) for direction,run in groupby(steps)]
    return (len(runs)>=4 and max(count for _,count in runs[:4])<=3
            and runs[0][0]==runs[2][0] and runs[1][0]==runs[3][0]
            and (runs[0][0]-runs[1][0])%2==1)


def curls_into_recent_path(reverse_trail, moves, heading):
    """Detect an upcoming third tight turn in one direction."""
    if not moves:
        return False
    positions = tuple(reverse_trail)[:15]
    recent = []
    for after,before in zip(positions,positions[1:]):
        if after not in NEXT[before]:
            break
        recent.append(NEXT[before].index(after))
    if not recent or recent[0]!=heading:
        return False
    legs = [(direction,sum(1 for _ in run)) for direction,run in groupby(reversed(recent))]
    if len(legs)<3:
        return False
    bend = next((i for i,direction in enumerate(moves) if direction!=heading),None)
    if bend is None or bend+legs[-1][1]>5 or legs[-2][1]>5:
        return False
    first,second,third = (direction for direction,_ in legs[-3:])
    turn = (second-first)%4
    return turn in (1,3) and (third-second)%4==turn and (moves[bend]-third)%4==turn


def fill_count(cell, solid, limit):
    seen = wave = BITS[cell]
    for _ in range(32):
        if not wave or popcount(seen)>=limit:
            break
        wave = (((wave & ~LEFT)>>1) | ((wave & ~RIGHT)<<1)
                | (wave>>COLS) | ((wave<<COLS)&ALL)) & ~(solid|seen)
        seen |= wave
    return popcount(seen)


def forecast(enemies, solid):
    """Hard block current bodies and plausible near-term head-on conflicts."""
    arrival = {}
    fringe = {}
    for center,direction in enemies:
        pos = center
        for step in range(1,5):
            pos = NEXT[pos][direction]
            if pos<0 or solid & BITS[pos]:
                break
            arrival[pos] = min(step,arrival.get(pos,99))
            if step<=2:
                for side in LEGAL[direction][1:]:
                    cross = NEXT[pos][side]
                    if cross>=0 and not solid & BITS[cross]:
                        fringe[cross] = min(step+1,fringe.get(cross,99))
        for side in LEGAL[direction][1:]:
            cross = NEXT[center][side]
            if cross>=0 and not solid & BITS[cross]:
                fringe[cross] = min(1,fringe.get(cross,99))
    return arrival,fringe


@dataclass(frozen=True)
class Scene:
    solid: int
    items: dict
    arrival: dict
    fringe: dict
    releases: dict
    rivals: tuple = ()

    def solid_at(self, step, growth=0):
        return self.solid & ~sum(BITS[cell] for cell,release in self.releases.items() if release+growth<=step)

    def safe(self, cell, step=1, *, growth=0, speculative=False):
        if cell<0 or self.arrival.get(cell,99)<=step+1:
            return False
        if not self.solid & BITS[cell]:
            return True
        return speculative and step>1 and self.releases.get(cell,999)+growth<=step


class Path(NamedTuple):
    cells: tuple
    moves: tuple
    mask: int
    facing: int
    leg: int
    reward: float
    growth: int
    costs: float
    value: float


def rival_reach(scene, targets):
    """Time the next few moves and the routes rivals can take to live pickups."""
    estimates = {}
    for cell,heading,speed in scene.rivals:
        close = {point for point in targets if gap(cell,point)<=15}
        if not close:
            continue
        queue = [(0.,cell,heading,0)]
        costs = {(cell,heading):0.}
        for _ in range(260):
            if not queue or not close:
                break
            time,point,direction,depth = heappop(queue)
            if time>costs.get((point,direction),float('inf')):
                continue
            if point in close:
                estimates[point] = min(time,estimates.get(point,float('inf')))
                close.remove(point)
            if depth>=16:
                continue
            for move in LEGAL[direction]:
                nxt = NEXT[point][move]
                if nxt<0 or scene.solid & BITS[nxt]:
                    continue
                eta = time+1./speed+(.023 if move!=direction else 0.)
                if depth==0:
                    eta -= .025
                state = (nxt,move)
                if eta<costs.get(state,float('inf')):
                    costs[state] = eta
                    heappush(queue,(eta,nxt,move,depth+1))
    return estimates


def route_room(scene, cells, cap):
    """Measure remaining exits after the path has occupied its own prefix."""
    used = BITS[cells[0]]
    min_room = cap
    for step,cell in enumerate(cells[1:11],1):
        if scene.solid & BITS[cell]:
            return 0
        used |= BITS[cell]
        if step in (3,6,9) or step==len(cells)-1:
            room = fill_count(cell,scene.solid|used,cap)
            min_room = min(min_room,room)
    return min_room


def corner_margin(scene, corner, incoming, outgoing, step):
    """Timing adjustment in seconds when one neighboring turn tile is hazardous."""
    before,after = NEXT[corner][(incoming+2)%4],NEXT[corner][incoming]
    early = before>=0 and scene.safe(NEXT[before][outgoing],max(1,step-1))
    late = scene.safe(after,step) and scene.safe(NEXT[after][outgoing],step+1)
    if early and not late:
        return .012
    if late and not early:
        return -.017
    return 0.


def search(scene, start, heading, *, forced=0, length=4, horizon=13, width=15, survival=False):
    """Keep several legal continuations, simulate growth, and check end space."""
    weights = {12:2.6,13:31.,14:36.,15:-9.}
    if survival:
        weights = {15:-9.}
    targets = sorted(((cell,weights[kind]) for cell,kind in scene.items.items()
                      if kind in weights and kind in (13,14)),
                     key=lambda item:gap(start,item[0])-.07*item[1])[:5]
    priority = {}

    def approach(cell):
        if cell not in priority:
            priority[cell] = max((max(0., .50*value-1.25*gap(cell,item)) for item,value in targets),
                                 default=0.)
        return priority[cell]

    root = Path((start,),(),BITS[start],heading,2,0.,0,0.,0.)
    threshold = min(32,max(9,length//2))
    initial_areas = ({move:fill_count(NEXT[start][move],scene.solid|BITS[start],threshold+8)
                      for move in LEGAL[heading] if scene.safe(NEXT[start][move])} if survival else {})
    wide = max(initial_areas.values(),default=0)
    band = [root]
    deepest = band
    for step in range(1,horizon+1):
        new_band = []
        for path in band:
            prev = path.cells[-1]
            options = (heading,) if step<=forced else LEGAL[path.facing]
            for action in options:
                if step==1 and not forced and wide>=threshold+5 and initial_areas.get(action,0)<threshold:
                    continue
                cell = NEXT[prev][action]
                if not scene.safe(cell,step,growth=path.growth,speculative=True) or path.mask & BITS[cell]:
                    continue
                turning = action != path.facing
                close = scene.fringe.get(cell,99)
                risk = (2.8 if close<=step else 1.3 if close==step+1 else 0.)
                turns = ((.8 if path.leg>=2 else 3.9) if turning else 0.)
                if turning and not path.moves:
                    turns += .7
                available = scene.solid_at(step,path.growth) if scene.releases else scene.solid
                escape = popcount(ADJ[cell] & ~(available|path.mask))
                costs = path.costs + risk + turns + (.30 if EDGE[cell]==0 else 0.)
                costs += 2.0 if escape==0 else 1.8 if survival and escape==1 else .40 if escape==1 else 0.
                item = scene.items.get(cell,0)
                reward = path.reward+weights.get(item,0.)/(1.+.045*(step-1))
                growth = path.growth+(5 if item==13 else int(item==12))
                score = reward-costs+(1.4 if survival else .55)*escape+approach(cell)
                new_band.append(Path(path.cells+(cell,),path.moves+(action,),path.mask|BITS[cell],action,
                                     1 if turning else path.leg+1,reward,growth,costs,score))
        if not new_band:
            break
        new_band.sort(key=lambda path:path.value,reverse=True)
        band = []
        shapes = set()
        first_counts = [0]*4
        # Retain the best position, orientation and initial move combinations.
        for path in new_band:
            state = path.cells[-1],path.facing,path.moves[0],path.growth
            first = path.moves[0]
            if state not in shapes and (step<=forced or first_counts[first]<max(3,2*width//3)):
                shapes.add(state)
                first_counts[first] += 1
                band.append(path)
                if len(band)>=width:
                    break
        deepest = band
    if not deepest[0].moves:
        return root
    best = None
    for path in deepest[:8]:
        required = min(100,max(15,length+path.growth+9))
        area = fill_count(path.cells[-1],scene.solid_at(len(path.moves),path.growth)|path.mask,required+20)
        room = .10*min(area,required+12)-2.1*max(0,min(required,len(path.moves)+9)-area)
        if survival:
            room += .45*route_room(scene,path.cells,min(42,required))
        score = path.value+room
        if best is None or score>best[0]:
            best = score,path
    return best[1]


def resource_route(scene, start, heading, *, forced, length, boost_left, elapsed,
                   own_speed=12., race_log=None):
    """Find a safe route to a board-wide target, including space beyond it."""
    values = {13:38., 14:47. if boost_left<2. else 27. if boost_left<6. else 18.}
    if elapsed>=54.:
        values[14] = min(values[14],24.)
    targets = {cell:values[kind] for cell,kind in scene.items.items()
               if kind in values and not scene.solid & BITS[cell]}
    if not targets:
        return None
    arrivals = rival_reach(scene,targets)
    neighbors_by_target = {cell:tuple((other,reward) for other,reward in targets.items() if other!=cell)
                           for cell in targets}
    best_cost = {}
    root = (0.,0.,(start,),(),BITS[start],heading,3,0,0.)
    queue = [root]
    goal_paths = {}
    distances = dict.fromkeys(targets,0)
    pending = deque(targets)
    while pending:
        cell = pending.popleft()
        distance = distances[cell]+1
        for neighbor in NEXT[cell]:
            if neighbor>=0 and not scene.solid & BITS[neighbor] and neighbor not in distances:
                distances[neighbor] = distance
                pending.append(neighbor)

    def heuristic(cell):
        return distances.get(cell,45)

    for _ in range(740):
        if not queue:
            break
        _,cost,cells,moves,mask,facing,leg,growth,pickups = heappop(queue)
        here,depth = cells[-1],len(moves)
        if depth and cost>best_cost.get((here,facing,min(2,leg),min(5,depth)),float('inf')):
            continue
        if here in targets and depth and here not in goal_paths:
            goal_paths[here] = cost,cells,moves,mask,facing,growth,pickups
            if len(goal_paths)>=min(5,len(targets)):
                break
        if depth>=38:
            continue
        actions = (heading,) if depth<forced else LEGAL[facing]
        for move in actions:
            nxt = NEXT[here][move]
            if not scene.safe(nxt,depth+1,growth=growth,speculative=True) or mask & BITS[nxt]:
                continue
            change = move!=facing
            extra = .60 if change else 0.
            if change and leg<2:
                extra += 2.9
            if change and depth<9:
                late = NEXT[nxt][facing]
                if late>=0 and (scene.solid & BITS[late]):
                    extra += .35
            future = scene.solid_at(depth+1,growth) if scene.releases else scene.solid
            available = popcount(ADJ[nxt] & ~(future|mask))
            if available==0:
                continue
            extra += (1.05 if available==1 else .20 if available==2 else 0.)
            pressure = scene.fringe.get(nxt,99)
            if pressure<=depth+2:
                extra += 2.6 if depth<5 else 1.4
            item = scene.items.get(nxt,0)
            if item==15:
                extra += 7.
            gained = (5 if item==13 else int(item==12))
            score = cost+1.+extra
            key = (nxt,move,1 if change else min(2,leg+1),min(5,depth+1))
            if score>=best_cost.get(key,float('inf')):
                continue
            best_cost[key] = score
            reward = pickups+(2.0 if item==12 else 5.0 if item in (13,14) else 0.)
            heappush(queue,(score+1.15*heuristic(nxt),score,cells+(nxt,),moves+(move,),mask|BITS[nxt],
                           move,1 if change else leg+1,growth+gained,reward))

    best = None
    for goal,(cost,cells,moves,mask,facing,growth,pickups) in goal_paths.items():
        remaining = scene.solid_at(len(moves),growth)
        space = fill_count(goal,remaining|mask,min(145,length+growth+30))
        if space<min(11,max(5,length)):
            continue
        continuation = Scene(remaining|(mask & ~BITS[goal]),scene.items,scene.arrival,scene.fringe,{})
        straight = NEXT[goal][facing]
        keep_crossing = int(bool(scene.rivals) and continuation.safe(straight))
        end = search(continuation,goal,facing,length=length+growth,forced=keep_crossing,horizon=7,width=8)
        if len(end.moves)<5 and keep_crossing:
            end = search(continuation,goal,facing,length=length+growth,horizon=7,width=8)
        if len(end.moves)<5:
            continue
        next_value = max((r/(6.+gap(goal,other)) for other,r in neighbors_by_target[goal]
                          if not mask & BITS[other]),default=0.)
        danger = max(0,min(65,length+growth)-space)
        value = (targets[goal]+min(8.,pickups)+2.5*next_value)/(1.+.060*cost)-.38*danger
        if goal in arrivals:
            mine = len(moves)/own_speed+.016*sum(a!=b for a,b in zip(moves,moves[1:]))+.026
            theirs = arrivals[goal]
            advantage = theirs-mine
            if advantage < -.12:
                value *= .68
            elif advantage < .025:
                value *= .90 if space>=length+8 else .74
            elif advantage < .36 and space>=min(length+6,50):
                value += 6.5
            if race_log is not None:
                race_log[goal] = dict(ours_ms=round(1000*mine,1),rival_ms=round(1000*theirs,1),
                                       margin_ms=round(1000*advantage,1),exit_space=space)
        if best is None or value>best[0]:
            best = value,cells+end.cells[1:],moves+end.moves,goal
    return best


def sweep(scene, start, heading, *, length, forced=0, bridge=2, across=None, first_leg=None, prefix=()):
    """Build three lanes joined by two compact folds and leave an open exit."""
    best = None
    distances = range(max(4,forced+1),9) if first_leg is None else (max(4,first_leg),)
    sides = LEGAL[heading][1:] if across is None else (across,)
    for advance in distances:
        for back in range(max(4,advance-1),min(8,advance+1)+1):
            for side in sides:
                moves = ((heading,)*advance+(side,)*bridge+((heading+2)%4,)*back+(side,)*bridge+(heading,)*4)
                cells = list(prefix) if prefix else [start]
                completed = len(cells)-1
                if completed>=len(moves):
                    continue
                if any(NEXT[a][move]!=b for a,b,move in zip(cells,cells[1:],moves)):
                    continue
                initial_direction = side if prefix else heading
                pending = moves[completed:]
                if any(direction!=initial_direction for direction in pending[:forced]):
                    continue
                mask = sum(BITS[cell] for cell in cells)
                growth = 0
                for step,direction in enumerate(pending,1):
                    cell = NEXT[cells[-1]][direction]
                    if (not scene.safe(cell,step,growth=growth,speculative=True)
                            or mask & BITS[cell] or cell in scene.fringe):
                        break
                    cells.append(cell)
                    mask |= BITS[cell]
                    item = scene.items.get(cell,0)
                    growth += 5 if item==13 else int(item==12)
                else:
                    cap = min(45,max(14,length//2+7))
                    area = fill_count(cells[-1],scene.solid_at(len(pending),growth)|mask,cap)
                    if area>=min(21,max(9,length//3)):
                        reward = sum(3 if scene.items.get(c)==14 else 2 if scene.items.get(c)==13 else 0
                                     for c in cells)
                        score = (reward,area-2*(abs(advance-5)+abs(advance-back)))
                        if best is None or score>best[0]:
                            best = score,tuple(cells),moves
    return (best[1],best[2]) if best else None


def layer_from_stairs(scene, start, heading, moves, *, length, forced):
    legs = [(direction,sum(1 for _ in run)) for direction,run in groupby(moves)]
    if len(legs)<3:
        return None
    (initial,advance),(side,bridge),(after,_) = legs[:3]
    if initial!=heading or after!=heading or (side-heading)%2!=1 or advance>7 or bridge>2:
        return None
    return sweep(scene,start,heading,length=length,forced=forced,bridge=bridge,
                 across=side,first_leg=advance)


def layer_after_stair_bend(scene, reverse_trail, start, heading, moves, *, length, forced):
    trace = tuple(reverse_trail)[:12]
    if not trace or trace[0]!=start:
        return None
    recent = []
    for after,before in zip(trace,trace[1:]):
        if after not in NEXT[before]:
            break
        recent.append(NEXT[before].index(after))
    legs = [(direction,sum(1 for _ in run)) for direction,run in groupby(recent)]
    if len(legs)<2 or legs[0][0]!=heading:
        return None
    side,traveled = legs[0]
    main,advance = legs[1]
    remaining = next((i for i,direction in enumerate(moves) if direction!=side),None)
    if (remaining is None or moves[remaining]!=main or (side-main)%2!=1
            or not 4<=advance<=8 or not 1<=traveled+remaining<=2 or remaining<forced):
        return None
    prefix = tuple(reversed(trace[:advance+traveled+1]))
    if len(set(prefix))!=len(prefix):
        return None
    return sweep(scene,prefix[0],main,length=length,forced=forced,bridge=traveled+remaining,
                 across=side,first_leg=advance,prefix=prefix)


def follow_tail(scene, start, heading, wake, tail, *, forced):
    """Find a short continuation through the tail wake with one spare cell."""
    order = tuple(wake)[-4:]+tuple(tail)
    ranks = {cell:index for index,cell in enumerate(order)}
    if not order or not scene.releases:
        return None
    band = [(0.,0,(start,),(),BITS[start],heading,0)]
    best = None
    first_tail = len(order)-len(tail)
    for step in range(1,12):
        following = []
        for score,followed,cells,moves,mask,direction,growth in band:
            endpoint = first_tail+sum(scene.releases.get(cell,99)+growth<=step for cell in tail)
            current = cells[-1]
            for move in (heading,) if step<=forced else LEGAL[direction]:
                point = NEXT[current][move]
                if not scene.safe(point,step,speculative=True,growth=growth) or mask & BITS[point]:
                    continue
                index = ranks.get(point,-1)
                previous = ranks.get(current,-1)
                gap_to_tail = endpoint-index-1 if index>=0 else 99
                in_wake = index>=0 and 1<=gap_to_tail<=3 and (previous<0 or index==previous+1)
                uses = followed+int(in_wake)
                value = score+(4.-.8*abs(gap_to_tail-1) if in_wake else -.10)
                value -= .35 if move!=direction else 0.
                item = scene.items.get(point,0)
                added = 5 if item==13 else int(item==12)
                updated = (value,uses,cells+(point,),moves+(move,),mask|BITS[point],move,growth+added)
                following.append(updated)
                if uses>=3 and step>=6:
                    ranked = (uses,value,step)
                    if best is None or ranked>best[0]:
                        best = ranked,updated[2],updated[3]
        if not following:
            break
        following.sort(reverse=True)
        band = following[:16]
    return (best[1],best[2]) if best else None


def layer_legs(moves):
    """Return indexed legs only for a continuous, compact pair of U turns."""
    legs = []
    start = 1
    for direction,run in groupby(moves):
        count = sum(1 for _ in run)
        legs.append((start,start+count-1,direction))
        start += count
    if len(legs)!=5:
        return ()
    (forward,bridge,back,second,finish) = (leg[2] for leg in legs)
    sizes = tuple(end-start+1 for start,end,_ in legs)
    if (forward==finish and back==(forward+2)%4 and bridge==second
            and (bridge-forward)%2==1 and sizes[1]==sizes[3] and sizes[1] in (1,2)
            and min(sizes[0],sizes[2])>=4 and abs(sizes[0]-sizes[2])<=1 and sizes[4]>=3):
        return tuple(legs)
    return ()
