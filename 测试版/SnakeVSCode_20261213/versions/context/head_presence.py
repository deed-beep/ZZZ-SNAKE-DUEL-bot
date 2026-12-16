"""Shared colour-independent presence head for up to three rivals."""
from torch import nn
import torch
class Presence(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc=nn.Sequential(nn.Linear(12,16),nn.SiLU(),nn.Linear(16,1))
    def features(self,z):
        s=z[:,4:16].reshape(-1,3,2900)
        m=z[:,17:20].flatten(2)
        top,idx=s.topk(3,dim=2)
        b=m.topk(12,dim=2).values
        c=m.gather(2,idx%725)
        return torch.cat([top/10,c/10,b[:,:,:3]/10,b[:,:,5:6]/10,b[:,:,11:12]/10,s.softmax(2).amax(2,keepdim=True)],2)
    def forward(self,z):
        return self.fc(self.features(z)).squeeze(-1)
