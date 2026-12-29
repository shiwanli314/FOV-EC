"""InceptionTime members for the observed-prefix experiment.

Ismail Fawaz et al. (2020), https://doi.org/10.1007/s10618-020-00710-y
Authors' implementation: https://github.com/hfawaz/InceptionTime
Six modules and five independent initializations, 16 rather than 32 filters
per branch. A singleton height makes the temporal convolutions compatible
with channels-last memory layout. All kernels operate along time only.
"""
import torch
from torch import nn

# Training epochs, batch size, initial learning rate, number of independent models.
CONFIG=(24,512,.003,5)
WIDTH=16

def conv(n,out,k=1):
    return nn.Conv2d(n,out,kernel_size=(1,k),padding=(0,k//2),bias=False)

class Block(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.bottle=conv(n,WIDTH)
        self.branches=nn.ModuleList(conv(WIDTH,WIDTH,k) for k in (40,20,10))
        self.pool=nn.Sequential(nn.MaxPool2d((1,3),stride=1,padding=(0,1)),conv(n,WIDTH))
        self.norm=nn.BatchNorm2d(WIDTH*4)
    def forward(self,x):
        u=self.bottle(x)
        # Drop the first padded position to implement even-width SAME padding.
        signals=[op(u)[...,1:] for op in self.branches]
        return self.norm(torch.cat([*signals,self.pool(x)],dim=1)).relu()

class Group(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.stack=nn.Sequential(Block(n),Block(WIDTH*4),Block(WIDTH*4))
        self.shortcut=nn.Sequential(conv(n,WIDTH*4),nn.BatchNorm2d(WIDTH*4))
    def forward(self,x):
        return (self.stack(x)+self.shortcut(x)).relu()

class InceptionTime(nn.Module):
    """One member. The caller averages five posterior scores, never logits."""
    def __init__(self):
        super().__init__()
        self.stages=nn.Sequential(Group(6),Group(WIDTH*4))
        self.fc=nn.Linear(WIDTH*4+40,1)
    def forward(self,z,x):
        h=z.unsqueeze(2).contiguous(memory_format=torch.channels_last)
        h=self.stages(h).mean((2,3))
        return self.fc(torch.cat((h,x),dim=1)).ravel()
