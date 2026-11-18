import torch
from torch import nn


class TinyCTGCNN(nn.Module):
    def __init__(self, dropout=0.2):
        super().__init__()
        layers = []
        for cin, cout, kernel, stride in [(4,16,15,4),(16,32,9,4),(32,64,7,2),(64,64,5,2)]:
            layers.extend([nn.Conv1d(cin,cout,kernel,stride=stride,padding=kernel//2,bias=False),
                           nn.BatchNorm1d(cout),nn.ReLU()])
        self.encoder = nn.Sequential(*layers)
        # Fixed input length 7200 -> 113 timesteps. A fixed pool exports cleanly
        # to mobile ONNX operators, unlike arbitrary adaptive pooling shapes.
        self.pool = nn.AvgPool1d(kernel_size=15, stride=14)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(64*8,32), nn.ReLU(), nn.Linear(32,3))

    def forward(self, x):
        return self.head(self.pool(self.encoder(x)))


class ProbabilityModel(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return torch.softmax(self.model(x), dim=1)
