"""Sub-cell enemy cap motion from witnessed new pixels, never a guessed tile."""
import cv2,numpy as np
from collections import deque

class PixelAttackHeads:
    def __init__(self):self.previous={};self.heads={};self.history={};self.rates={};self.native_stamp={}

    def refine(self,image,native,now):
        hsv=cv2.cvtColor(image,cv2.COLOR_RGB2HSV);hue,sat,val=cv2.split(hsv)
        masks={'blu':(hue>=101)&(hue<=128)&(sat>=90)&(val>=80),
               'pur':(hue>=129)&(hue<=160)&(sat>=65)&(val>=80)}
        result=dict(native)
        for kind,mask in masks.items():
            old=self.heads.get(kind);grid=native.get(kind)
            if grid and self.native_stamp.get(kind)!=grid['at']:
                stamp=self.native_stamp.get(kind)
                if stamp is None or now-stamp>1.:self.rates[kind]=deque(maxlen=5)
                self.rates.setdefault(kind,deque(maxlen=5)).append(float(grid['speed']))
                self.native_stamp[kind]=grid['at']
            if old and not 0<=now-old['at']<=.35:old=None
            base=old if old and(grid is None or old['at']>=grid['at']-.01)else grid
            if base is None:
                self.previous[kind]=mask;self.history.setdefault(kind,deque(maxlen=3)).append(mask);continue
            point=base.get('pixel',tuple((v+.5)*32 for v in base['cell']))
            history=self.history.get(kind)
            previous=np.logical_or.reduce(list(history))if history else None;updated=None
            if previous is not None and old is not None:
                px,py=old['pixel'];x0=max(0,int(px-46));y0=max(0,int(py-46))
                x1=min(image.shape[1],int(px+47));y1=min(image.shape[0],int(py+47))
                born=(mask[y0:y1,x0:x1]&~previous[y0:y1,x0:x1]).astype('uint8')
                count,labels,stats,centers=cv2.connectedComponentsWithStats(born,8)
                candidates=[]
                for label in range(1,count):
                    area=int(stats[label,cv2.CC_STAT_AREA])
                    if not 15<=area<=850:continue
                    ys,xs=np.nonzero(labels==label);xs=xs+x0;ys=ys+y0
                    dt=now-old['at']
                    # A new bend can form one L-shaped component with the last
                    # forward strip. Its centroid still points straight; the
                    # witnessed lateral sector reveals the turn earlier.
                    if .02<=dt<=.35:
                        for direction in((-old['direction'][1],old['direction'][0]),(old['direction'][1],-old['direction'][0])):
                            side=(xs-px)*direction[0]+(ys-py)*direction[1]
                            forward=(xs-px)*old['direction'][0]+(ys-py)*old['direction'][1]
                            select=(side>=18)&(side<=43)&(forward>=-16)&(forward<=30)
                            if np.count_nonzero(select)<15:continue
                            bx,by=xs[select],ys[select];axis=bx if direction[0]else by;sign=direction[0]or direction[1]
                            tip=[float(np.median(bx)),float(np.median(by))]
                            tip[0 if direction[0]else 1]=float(axis.min()if sign<0 else axis.max())-sign*14
                            distance=abs(tip[0]-px)+abs(tip[1]-py)
                            if not 2<=distance<=max(32.,600*dt):continue
                            rate=max(100.,min(480.,distance/dt))
                            value=dict(cell=tuple(int(v//32)for v in tip),pixel=tuple(tip),direction=direction,
                                speed=.6*old['speed']+.4*rate,at=now,pixel_witness=True,lateral_witness=True,new_pixels=int(select.sum()))
                            candidates.append((distance*.65,value))
                    center=centers[label]+np.array([x0,y0]);delta=center-np.array([px,py]);a,b=abs(delta[0]),abs(delta[1])
                    if not 10<=max(a,b)<=43 or max(a,b)<1.35*max(1.,min(a,b)):continue
                    direction=(1 if delta[0]>0 else -1,0)if a>b else(0,1 if delta[1]>0 else -1)
                    if direction==tuple(-v for v in old['direction']):continue
                    axis=xs if direction[0]else ys;sign=direction[0]or direction[1]
                    nose=float(axis.min()if sign<0 else axis.max())
                    tip=[float(np.median(xs)),float(np.median(ys))];tip[0 if direction[0]else 1]=nose-sign*14
                    distance=abs(tip[0]-px)+abs(tip[1]-py);dt=now-old['at']
                    if not .02<=dt<=.35 or not 2<=distance<=max(32.,600*dt):continue
                    rate=max(100.,min(480.,distance/dt))
                    value=dict(cell=tuple(int(v//32)for v in tip),pixel=tuple(tip),direction=direction,
                               speed=.6*old['speed']+.4*rate,at=now,pixel_witness=True,new_pixels=area)
                    candidates.append((distance,value))
                if candidates:
                    candidates.sort(key=lambda p:p[0]);updated=candidates[0][1]
            if updated is not None:base=updated
            base=dict(base);base['pixel']=tuple(base.get('pixel',point))
            # Pixel cap shape jumps at corners. Use witnessed tile traversal
            # rates for ETA, preserving the sub-cell position/direction.
            if self.rates.get(kind):base['speed']=float(np.median(list(self.rates[kind])))
            self.heads[kind]=base;self.previous[kind]=mask
            self.history.setdefault(kind,deque(maxlen=3)).append(mask)
            if 0<=now-base['at']<=.3:result[kind]=base
        return result
