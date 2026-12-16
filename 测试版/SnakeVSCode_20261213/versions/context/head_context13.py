"""Learn a spatial distribution for the next head location from past visual evidence."""
from torch import nn
import torch
from torch.nn import functional as F
TIMES=(12,45,94,165,250,370,530,740)
class Context13(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(nn.Conv2d(24,24,3,padding=1),nn.SiLU(),
            nn.Conv2d(24,24,3,padding=1),nn.SiLU(),nn.Conv2d(24,16,3,padding=2,dilation=2),
            nn.SiLU(),nn.Conv2d(16,1,1))
    def forward(self,past,dt):
        maps=past.float()
        p=maps.flatten(2).softmax(2).view_as(maps)
        strength=(1+(maps-maps.amax((2,3,4),keepdim=True))/12).clamp(0,1)
        x=torch.cat((p.sum(2),strength.amax(2),dt[:,:,None,None].float().expand(-1,-1,25,29)/800),1)
        return self.layers(x.contiguous(memory_format=torch.channels_last)).float()
def combine(score,prior):
    p=F.max_pool2d(prior,3,1,1)
    return score+.9*(p-p.amax((2,3),keepdim=True)).clamp(min=-10)
