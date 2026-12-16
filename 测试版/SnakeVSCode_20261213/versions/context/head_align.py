"""Shared final 1x1 convolutions for all four possible motion directions."""
import torch
from torch import nn
from torch.nn import functional as F
class Align(nn.Module):
    def __init__(self):
        super().__init__()
        self.vote=nn.Sequential(nn.Conv2d(12,24,1),nn.SiLU(),nn.Conv2d(24,16,1),nn.SiLU(),nn.Conv2d(16,1,1))

    def forward(self,s,body,eye,jitter=None):
        # Neighbouring cells in the local direction axis, with zero wraparound.
        b=s.shape[0]
        e=eye[...,:4].permute(0,3,1,2).float()/255
        phase=eye[...,4:].permute(0,3,1,2).float()/255
        def shift(v):
            p=F.pad(v,(1,1,1,1))
            a=torch.stack((p[:,0,:-2,1:-1],p[:,1,1:-1,2:],p[:,2,2:,1:-1],p[:,3,1:-1,:-2]),1)
            c=torch.stack((p[:,0,2:,1:-1],p[:,1,1:-1,:-2],p[:,2,:-2,1:-1],p[:,3,1:-1,2:]),1)
            return a,c
        if jitter is not None:
            l,r=shift(s)
            s=torch.where(jitter<.10,l,torch.where(jitter>.9,r,s))
        l,r=shift(s);a,c=shift(e);g,h=shift(phase)
        tail=body.sigmoid()
        area=F.avg_pool2d(tail,3,1,1)*4
        m=torch.stack([s*.12,l*.12,r*.12,e,a,c,phase,g,h,tail.expand_as(s),area.expand_as(s),s.amax((2,3),keepdim=True).expand_as(s)*.1],2)
        return self.vote(m.flatten(0,1)).reshape(b,4,25,29)
