"""Binary CTG models using paired numerical traces and deterministic plot images."""
import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import nn
from .model import TinyCTGCNN
from .features import runs

IMAGE_VERSION = 'paired-plot-v1'
IMAGE_HEIGHT, IMAGE_WIDTH = 128, 512


def render_ctg(x):
    """FHR and UC panels, fixed axes, no text/IDs/labels; gaps are not joined.

    Render 4x larger then area-average to retain subpixel trace coverage.
    The image is another representation of the same 30-minute signal, not
    extra patients or a scanned hospital CTG. It loses fine temporal detail.
    """
    x = np.asarray(x)
    if x.shape != (4, 7200):
        raise ValueError('Expected normalized CTG [4,7200]')
    scale = 4
    canvas = Image.new('L', (IMAGE_WIDTH*scale, IMAGE_HEIGHT*scale), 0)
    draw = ImageDraw.Draw(canvas)
    for values, valid, top, bottom, high in [
        (x[0]*50+140, x[2]>.5, 4, 60, 250),
        (x[1]*100, x[3]>.5, 68, 124, 200),
    ]:
        for a,b in runs(valid & np.isfinite(values)):
            points = [(float(i*(IMAGE_WIDTH-1)*scale/7199),
                       float((bottom-np.clip(values[i]/high,0,1)*(bottom-top))*scale)) for i in range(a,b)]
            if len(points)>1:
                draw.line(points, fill=255, width=scale)
            elif points:
                draw.point(points[0],fill=255)
    return np.asarray(canvas.resize((IMAGE_WIDTH,IMAGE_HEIGHT),Image.Resampling.BOX),dtype=np.uint8).copy()


class TraceEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        original=TinyCTGCNN()
        self.encoder=original.encoder
        self.pool=original.pool
        self.projection=nn.Sequential(nn.Flatten(),nn.Linear(512,64),nn.ReLU())

    def forward(self,x):
        return self.projection(self.pool(self.encoder(x)))


class ImageEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        layers=[]
        for ci,co in [(1,8),(8,16),(16,32),(32,64)]:
            layers += [nn.Conv2d(ci,co,3,stride=2,padding=1,bias=False),nn.BatchNorm2d(co),nn.ReLU()]
        self.network=nn.Sequential(*layers,nn.AdaptiveAvgPool2d((2,8)),nn.Flatten(),nn.Linear(1024,64),nn.ReLU())

    def forward(self,x):
        return self.network(x)


class BinaryCTGModel(nn.Module):
    def __init__(self,mode='hybrid',dropout=.3):
        super().__init__()
        if mode not in ['signal','image','hybrid']:
            raise ValueError(mode)
        self.mode=mode
        self.signal=TraceEncoder() if mode!='image' else None
        self.image=ImageEncoder() if mode!='signal' else None
        self.head=nn.Sequential(nn.Dropout(dropout),nn.Linear(128 if mode=='hybrid' else 64,32),nn.ReLU(),nn.Linear(32,1))

    def forward(self,signal,image):
        pieces=[]
        if self.signal is not None: pieces.append(self.signal(signal))
        if self.image is not None: pieces.append(self.image(image))
        return self.head(torch.cat(pieces,dim=1)).squeeze(1)
