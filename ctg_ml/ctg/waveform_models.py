"""Small train-from-scratch temporal models consuming all 4Hz samples and masks."""
import torch
from torch import nn

class DilatedBlock(nn.Module):
    def __init__(self,d):
        super().__init__();self.layers=nn.Sequential(nn.Conv1d(32,32,5,padding=2*d,dilation=d,bias=False),nn.GroupNorm(4,32),nn.GELU(),nn.Dropout(.15),nn.Conv1d(32,32,5,padding=2*d,dilation=d,bias=False),nn.GroupNorm(4,32))
    def forward(self,x):return torch.nn.functional.gelu(x+self.layers(x))

class WaveTCN(nn.Module):
    def __init__(self):
        super().__init__();self.stem=nn.Sequential(nn.Conv1d(4,24,17,stride=4,padding=8,bias=False),nn.GroupNorm(4,24),nn.GELU(),nn.Conv1d(24,32,9,stride=4,padding=4,bias=False),nn.GroupNorm(4,32),nn.GELU());self.temporal=nn.Sequential(*[DilatedBlock(d) for d in [1,2,4,8,16,32]]);self.head=nn.Sequential(nn.Linear(160,64),nn.GELU(),nn.Dropout(.3),nn.Linear(64,3))
    def forward(self,x):
        z=self.temporal(self.stem(x));z=torch.cat([torch.nn.functional.adaptive_avg_pool1d(z,4).flatten(1),z.amax(2)],1);return self.head(z)

class WavePatchTransformer(nn.Module):
    def __init__(self):
        super().__init__();self.embed=nn.Sequential(nn.Linear(320,64),nn.LayerNorm(64));self.position=nn.Parameter(torch.zeros(1,90,64));nn.init.normal_(self.position,std=.02)
        layer=nn.TransformerEncoderLayer(d_model=64,nhead=4,dim_feedforward=128,dropout=.2,activation='gelu',batch_first=True,norm_first=True)
        self.encoder=nn.TransformerEncoder(layer,2,enable_nested_tensor=False);self.norm=nn.LayerNorm(64);self.head=nn.Sequential(nn.Linear(128,64),nn.GELU(),nn.Dropout(.3),nn.Linear(64,3))
    def forward(self,x):
        # 90 chronological 20-second patches; flatten raw channels, no averaging.
        z=x.unfold(2,80,80).permute(0,2,1,3).reshape(x.shape[0],90,320);z=self.norm(self.encoder(self.embed(z)+self.position));return self.head(torch.cat([z.mean(1),z.amax(1)],1))

def build(name):return {'tcn':WaveTCN,'patch_transformer':WavePatchTransformer}[name]()
