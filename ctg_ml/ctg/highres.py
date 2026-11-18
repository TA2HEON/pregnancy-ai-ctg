"""Full temporal-resolution CTG plots, shared CNN and chronological GRU."""
import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import nn
from .features import runs

IMAGE_VERSION = 'six-5min-128x1200-v1'


def render_patches(x):
    """One horizontal pixel per 4Hz sample; no horizontal resizing.

    Each record stays one labeled example. Missing runs are not joined.
    Vertical coordinates match the previous low-resolution renderer.
    """
    x = np.asarray(x)
    if x.shape != (4, 7200):
        raise ValueError('Expected normalized CTG [4,7200]')
    result = []
    for start in range(0, 7200, 1200):
        chunk = x[:, start:start+1200]
        canvas = Image.new('L', (1200, 128*4), 0)
        draw = ImageDraw.Draw(canvas)
        for values, valid, top, bottom, high in [
            (chunk[0]*50+140, chunk[2]>.5, 4, 60, 250),
            (chunk[1]*100, chunk[3]>.5, 68, 124, 200)]:
            yy = (bottom-np.clip(values/high, 0, 1)*(bottom-top))*4
            for a, b in runs(valid & np.isfinite(values)):
                points = [(i, float(yy[i])) for i in range(a, b)]
                if len(points)>1:
                    draw.line(points, fill=255, width=4)
                elif points:
                    draw.point(points[0], fill=255)
        result.append(np.asarray(canvas.resize((1200,128), Image.Resampling.BOX), dtype=np.uint8).copy())
    return np.stack(result)


class HighResCTG(nn.Module):
    def __init__(self, dropout=.3):
        super().__init__()
        layers = []
        for ci, co, stride in [(1,8,(2,1)),(8,16,(2,2)),(16,32,(2,2)),(32,64,(2,2))]:
            layers += [nn.Conv2d(ci,co,3,stride=stride,padding=1,bias=False), nn.BatchNorm2d(co), nn.ReLU()]
        self.encoder = nn.Sequential(*layers, nn.AdaptiveAvgPool2d((2,8)), nn.Flatten(), nn.Linear(1024,64), nn.ReLU())
        self.sequence = nn.GRU(64,64,batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,1))

    def forward(self, images):
        if images.ndim!=5 or tuple(images.shape[1:])!=(6,1,128,1200):
            raise ValueError('Expected [batch,6,1,128,1200]')
        b = images.shape[0]
        features = self.encoder(images.reshape(b*6,1,128,1200)).reshape(b,6,64)
        _, hidden = self.sequence(features)
        return self.head(hidden[-1]).squeeze(1)
