"""Small residual 1D network for the unchanged four-channel CTG input."""
import torch
from torch import nn
from .hybrid import BinaryCTGModel


class ResidualBlock(nn.Module):
    def __init__(self, ci, co, stride):
        super().__init__()
        self.body=nn.Sequential(nn.Conv1d(ci,co,7,stride,padding=3,bias=False),nn.BatchNorm1d(co),nn.ReLU(),
            nn.Conv1d(co,co,7,padding=3,bias=False),nn.BatchNorm1d(co))
        self.skip=nn.Sequential(nn.Conv1d(ci,co,1,stride,bias=False),nn.BatchNorm1d(co)) if ci!=co or stride!=1 else nn.Identity()
    def forward(self,x):return torch.relu(self.body(x)+self.skip(x))


class SmallResNet(nn.Module):
    def __init__(self,dropout=.3):
        super().__init__()
        self.network=nn.Sequential(nn.Conv1d(4,16,15,4,padding=7,bias=False),nn.BatchNorm1d(16),nn.ReLU(),
            ResidualBlock(16,16,2),ResidualBlock(16,32,2),ResidualBlock(32,64,2),
            nn.AdaptiveAvgPool1d(8),nn.Flatten(),nn.Linear(512,64),nn.ReLU(),
            nn.Dropout(dropout),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,1))
    def forward(self,x):return self.network(x).squeeze(1)


class SignalCNN(BinaryCTGModel):
    """Exactly the earlier signal-only binary model, with a one-input API."""
    def __init__(self,dropout=.3):super().__init__('signal',dropout)
    def forward(self,x):return super().forward(x,None)


def build_model(name,dropout=.3):
    return {'cnn':SignalCNN,'resnet':SmallResNet}[name](dropout)
