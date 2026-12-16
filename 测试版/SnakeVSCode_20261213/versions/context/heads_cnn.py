"""Shared input layout for training and the live board stream. No game state or label input."""
import torch
from torch import nn
import torch.nn.functional as F
LAGS=(0,10,36,78)
def pixels(x):
    rgb=x.permute(0,3,1,2).float()
    avg=F.avg_pool2d(rgb,4)
    eye=F.max_pool2d((rgb.amin(1,keepdim=True)-150).clamp(0,100)*2.5,4)
    dark=F.max_pool2d((108-rgb.amax(1,keepdim=True)).clamp(0,100)*2.5,4)
    return F.pixel_unshuffle(torch.cat([avg,eye,dark],1),4).permute(0,2,3,1).round().byte()
def block(a,b,k=3):
    return nn.Sequential(nn.Conv2d(a,b,k,padding=k//2,bias=False),nn.BatchNorm2d(b),nn.SiLU())
class Heads(nn.Module):
    def __init__(self,width=64,in_channels=80,skip=False):
        super().__init__()
        self.skip=skip
        if skip:self.eye_gain=nn.Parameter(torch.tensor(5.5))
        self.c=in_channels
        self.stem=nn.Sequential(block(in_channels,48,1),block(48,32,1))
        self.fuse=block(32*5+8,width,1)
        self.mix=nn.Sequential(block(width,width),block(width,width))
        self.out=nn.Sequential(block(width,width),nn.Conv2d(width,24,1))
    def forward(self,x,dt):
        B=x.shape[0]
        t=self.stem((x.reshape(-1,25,29,self.c).to(dtype=self.stem[0][0].weight.dtype)/127.5-1).permute(0,3,1,2))
        z=t.permute(0,2,3,1).reshape(B,4,25,29,32)
        delta=(dt.to(t.dtype).view(B,1,1,4)/100).expand(-1,25,29,-1)
        feat=torch.cat((z[:,0],z[:,1],z[:,2],z[:,3],z[:,0]-z[:,1],delta,torch.ones_like(delta)),3)
        q=self.fuse(feat.permute(0,3,1,2))
        z=self.out(q+self.mix(q)).float()
        if self.skip:
            # A residual link retains sub-cell eye evidence even in a closed loop.
            paired=x[:,0,:,:,80:84].permute(0,3,1,2).float()/255
            z=torch.cat((z[:,:4]+self.eye_gain*paired,z[:,4:]),1)
        return z
