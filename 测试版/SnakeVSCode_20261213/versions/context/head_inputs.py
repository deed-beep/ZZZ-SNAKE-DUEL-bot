"""Optional pixel evidence and reflection transforms, identical to the training cache."""
import cv2
import numpy as np
import torch
D=np.array([[0,-1],[1,0],[0,1],[-1,0]])
def paired_pixels(im,lead=.5):
    vis=np.zeros((4,4),np.float32)
    mask=cv2.inRange(im,(204,204,199),(255,255,255))
    _,_,stats,center=cv2.connectedComponentsWithStats(mask)
    ids=np.where((stats[:,4]>=2)&(stats[:,4]<=19)&(stats[:,2]<=7)&(stats[:,3]<=7))[0]
    for j,idx in enumerate(ids[:-1]):
        x,y=center[idx]
        for nxt in ids[j+1:]:
            u,v=center[nxt]
            if v-y>8:break
            d=np.hypot(x-u,y-v)
            if not (4<d<8.6 and min(abs(x-u),abs(y-v))<2.3):continue
            cx=int((x+u)/2+.5);cy=int((y+v)/2+.5)
            r,g,bv=im[max(0,cy-6):cy+7,max(0,cx-6):cx+7].astype('int16').transpose(2,0,1)
            warm=((r>=g+8)&(r>166)&(r>bv+20)).mean()
            score=warm-.065*abs(d-6)-.03*abs(stats[nxt,4]-stats[idx,4])
            if score>max(.22,vis[0,2]):
                vis[0]=((x+u+1)/2,(y+v+1)/2,score,int(abs(x-u)<abs(y-v)))
    return evidence(vis[:1],lead)[0]

def evidence(V,lead=.5):
    # Only current pixels. Encode subcell positions, paired-eye orientation and visual confidence.
    N=len(V);q=np.zeros((N,25,29,8),np.uint8)
    t=np.flatnonzero(V[:,2]>.22);x,y,c,axis=V[t].T
    x=x/16-.5;y=y/16-.5
    for direction,(a,h) in enumerate(D):
        xx=np.floor(x+.5+lead*a).astype(int);yy=np.floor(y+.5+lead*h).astype(int)
        s=(xx>=0)&(xx<29)&(yy>=0)&(yy<25)&(axis==(direction%2))
        q[t[s],yy[s],xx[s],direction]=255
        delta=(xx-x)*a+(yy-y)*h
        q[t[s],yy[s],xx[s],4+direction]=np.rint((delta[s]*.84+.08+(.5-lead)*.84).clip(.0,1)*255)
    return q

def aug(x,f):
    if not f:return x
    b,h,w=x.shape[0],25,29
    dims=([3,6] if f&1 else [])+([2,5] if f&2 else [])
    y=x[...,:80].reshape(b,4,h,w,5,4,4).flip(dims).reshape(b,4,h,w,80)
    if x.shape[-1]==80:return y
    a=x[...,80:].reshape(b,4,h,w,2,4).flip([i for i in dims if i<4])
    ix=[2,1,0,3] if f&2 else [0,1,2,3]
    if f&1:ix[1],ix[3]=3,1
    return torch.cat([y,torch.stack([a[...,i] for i in ix],-1).reshape(b,4,h,w,8)],4)

def restore(z,f):
    if f:
        dims=([3] if f&1 else [])+([2] if f&2 else [])
        z=z.flip(dims)
        ids=[2,1,0,3] if f&2 else [0,1,2,3]
        if f&1:ids[1],ids[3]=3,1
        k=z[:,:16].reshape(-1,4,4,25,29)
        z=torch.cat([torch.stack([k[:,:,i] for i in ids],2).reshape(-1,16,25,29),z[:,16:]],1)
    return z
