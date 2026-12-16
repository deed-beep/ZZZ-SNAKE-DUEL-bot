"""Causal CNN over distinct raw head heatmaps. No corrected states or commands."""
import torch
from torch import nn

LAGS13=(0,12,45,94,165)
class Motion13(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv=nn.Sequential(nn.Conv2d(45,40,3,padding=1),nn.SiLU(),
            nn.Conv2d(40,40,3,padding=1),nn.SiLU(),
            nn.Conv2d(40,24,3,padding=1),nn.SiLU(),nn.Conv2d(24,4,1))
        self.scale=nn.Parameter(torch.tensor(.88))
    def forward(self,s,dt):
        rel=s.float()-s.amax((2,3,4),keepdim=True).float()
        enc=(1+rel/14).clamp(0,1)
        prob=rel.flatten(2).softmax(-1).reshape_as(rel)
        t=dt.float()[:,:,None,None].expand(-1,-1,25,29)/180
        x=torch.cat((enc.flatten(1,2),prob.flatten(1,2),t),1)
        a=self.conv(x.contiguous(memory_format=torch.channels_last)).float()
        return self.scale*rel[:,0].clamp_min(-9)+a

def spatial_head(current,motion):
    # Preserve direction and subcell evidence. The temporal branch contributes
    # shared spatial support at a coarser resolution for all four directions.
    q=nn.functional.max_pool2d(motion.amax(1,keepdim=True),3,1,1)
    return (current-current.amax((1,2,3),keepdim=True)).clamp_min(-12)+.85*(q-q.amax((2,3),keepdim=True))
