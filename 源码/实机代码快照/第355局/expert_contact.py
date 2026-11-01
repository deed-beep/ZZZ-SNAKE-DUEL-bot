"""Small rotation-normalized rule library from the user's manual demonstration."""
import json,math
from pathlib import Path

def features(point,head,heading,enemy,direction,own,other):
    side=(-heading[1],heading[0]);relative=tuple(enemy[i]-point[i]for i in(0,1))
    result=[sum(relative[i]*heading[i]for i in(0,1))/32,
            sum(relative[i]*side[i]for i in(0,1))/32,
            sum(direction[i]*heading[i]for i in(0,1)),sum(direction[i]*side[i]for i in(0,1))]
    for occupied in(own,other):
        for d in(heading,side,tuple(-v for v in side)):
            result.extend(int(tuple(head[i]+step*d[i]for i in(0,1))in occupied)for step in(1,2,3))
    return result

def mirrored(values):
    v=list(values);v[1]=-v[1];v[3]=-v[3]
    for begin in(4,13):v[begin+3:begin+6],v[begin+6:begin+9]=v[begin+6:begin+9],v[begin+3:begin+6]
    return v

class ExpertContact:
    _examples=None
    def __init__(self):
        if type(self)._examples is None:
            path=Path(__file__).resolve().parent/'assets/manual_headlock_examples.json'
            type(self)._examples=json.loads(path.read_text(encoding='utf8'))['examples']
    def suggest(self,point,head,heading,heads,own,other,now):
        candidates=[]
        for kind,h in heads.items():
            if kind not in('blu','pur')or not 0<=now-h['at']<=.3:continue
            enemy=tuple((v+.5)*32 for v in h['cell'])
            if sum(abs(point[i]-enemy[i])for i in(0,1))>3.8*32:continue
            x=features(point,head,heading,enemy,h['direction'],own,other)
            distances=[]
            for example in self._examples:
                y=example['x'];distance=sum((a-b)**2*(1. if i<2 else .8 if i<4 else .12)for i,(a,b)in enumerate(zip(x,y)))
                distances.append((distance,example['action']))
            distances.sort();nearest=distances[:5]
            if not nearest or nearest[0][0]>4.:continue
            votes={-1:0.,0:0.,1:0.}
            for distance,action in nearest:votes[action]+=1./(.2+distance)**2
            action=max(votes,key=votes.get);confidence=votes[action]/sum(votes.values())
            if confidence<.64:continue
            side=(-heading[1],heading[0]);desired=heading if action==0 else tuple(action*v for v in side)
            candidates.append(dict(enemy=kind,desired=desired,confidence=round(confidence,3),
                distance=round(math.sqrt(nearest[0][0]),3),example_action=action))
        return sorted(candidates,key=lambda c:c['distance']-.3*c['confidence'])
