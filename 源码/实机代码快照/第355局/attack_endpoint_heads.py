"""Track visible body endpoints by motion, without interpreting flash as a head."""
import math
from statistics import median
from collections import deque
import cv2
import numpy as np

DIRS=((1,0),(-1,0),(0,1),(0,-1))

class EndpointAttackHeads:
    def __init__(self):
        self.previous={};self.heads={};self.rates={};self.stats={}

    @staticmethod
    def endpoints(mask,cells):
        result=[]
        height,width=mask.shape
        for cell in cells:
            neighbors=[(cell[0]+d[0],cell[1]+d[1])for d in DIRS if (cell[0]+d[0],cell[1]+d[1])in cells]
            if len(neighbors)!=1:continue
            direction=tuple(cell[i]-neighbors[0][i]for i in(0,1))
            cx,cy=((v+.5)*32 for v in cell)
            x0,y0=max(0,int(cx-25)),max(0,int(cy-25));x1,y1=min(width,int(cx+26)),min(height,int(cy+26))
            ys,xs=np.nonzero(mask[y0:y1,x0:x1]);xs=xs+x0;ys=ys+y0
            if not len(xs):continue
            band=np.abs((ys-cy)if direction[0]else(xs-cx))<=9
            xs,ys=xs[band],ys[band]
            if len(xs)<35:continue
            axis=xs if direction[0]else ys;sign=direction[0]or direction[1]
            nose=float(np.max(axis)if sign>0 else np.min(axis))
            point=[float(np.median(xs)),float(np.median(ys))]
            point[0 if direction[0]else 1]=nose-sign*14
            result.append(dict(cell=tuple(map(int,cell)),pixel=tuple(point),direction=direction))
        return result

    def update(self,image,snakes,native,now):
        hue,sat,val=cv2.split(cv2.cvtColor(image,cv2.COLOR_RGB2HSV))
        # The purple NOSE is H126..128 in the manual demonstration.
        # H>=129 keeps its pale tail while dropping the nose entirely.
        masks={'blu':(hue>=99)&(hue<=123)&(sat>=65)&(val>=80),
               'pur':(hue>=124)&(hue<=160)&(sat>=55)&(val>=80)}
        output={k:v for k,v in native.items()if k not in masks}
        for kind,mask in masks.items():
            snake=snakes.get(kind);cells={tuple(map(int,c))for c in snake.cells}if snake else set()
            candidates=self.endpoints(mask,cells);previous=self.previous.get(kind,[])
            old=self.heads.get(kind);seed=native.get(kind);ranked=[]
            if old and not 0<=now-old['at']<=.4:old=None
            for candidate in candidates:
                p=candidate['pixel'];d=candidate['direction']
                if old:
                    dt=now-old['at'];delta=tuple(p[i]-old['pixel'][i]for i in(0,1))
                    distance=sum(abs(v)for v in delta)
                    if distance>max(36.,500.*dt+12.):continue
                    if d==tuple(-v for v in old['direction']):continue
                    progress=sum(delta[i]*d[i]for i in(0,1))
                    if progress < -5:continue
                    predicted=tuple(old['pixel'][i]+old['direction'][i]*old['speed']*dt for i in(0,1))
                    error=math.dist(p,predicted)
                    ranked.append((error,candidate,progress,dt,'endpoint_continuity'))
                else:
                    # Both ends translate. The head moves OUT of the body;
                    # the tail moves INTO it, so outward motion disambiguates.
                    for before in previous:
                        dt=now-before['at']
                        if not .025<=dt<=.3:continue
                        delta=tuple(p[i]-before['pixel'][i]for i in(0,1))
                        forward=sum(delta[i]*d[i]for i in(0,1))
                        cross=abs(delta[0]*d[1]-delta[1]*d[0])
                        if 3<=forward<=500*dt+8 and cross<8 and tuple(before['direction'])==d:
                            corroborated=seed and math.dist(p,seed.get('pixel',tuple((v+.5)*32 for v in seed['cell'])))<40 and tuple(seed['direction'])==d
                            ranked.append((cross+(0 if corroborated else 15),candidate,forward,dt,'endpoint_motion'))
            chosen=min(ranked,key=lambda x:x[0])if ranked else None
            if chosen:
                error,value,progress,dt,witness=chosen
                value=dict(value)
                rates=self.rates.setdefault(kind,deque(maxlen=7))
                if dt>.025 and progress>3 and (not old or tuple(value['direction'])==tuple(old['direction'])):
                    rate=progress/dt
                    if 80<=rate<=480:rates.append(rate)
                speed=median(rates)if rates else (old or seed or{}).get('speed',160.)
                # A repeated endpoint does not renew evidence forever: a head
                # can buffer, but static disconnected fragments are not live.
                stamp=now if progress>1 or not old or tuple(value['direction'])!=tuple(old['direction'])else old['at']
                value.update(speed=float(speed),at=stamp,endpoint_witness=witness,error_px=round(error,2))
                self.heads[kind]=value
                if 0<=now-stamp<=.3:output[kind]=value
            elif old and now-old['at']<=.18:
                # Retain the last observed point with its original timestamp.
                output[kind]=dict(old,endpoint_held=True)
            else:
                self.heads.pop(kind,None)
                if not cells:self.rates.pop(kind,None)
            self.previous[kind]=[dict(c,at=now)for c in candidates]
        return output
