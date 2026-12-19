import torch, torch.nn as nn
class Net(nn.Module):
    def __init__(s):
        super().__init__()
        s.f=nn.Sequential(nn.Conv2d(1,16,3,padding=1),nn.BatchNorm2d(16),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(16,32,3,padding=1),nn.BatchNorm2d(32),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,padding=1),nn.BatchNorm2d(64),nn.ReLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten())
        s.emb=nn.Linear(64,32); s.cls=nn.Linear(32,7); s.mu=nn.Linear(32,2)
    def forward(s,x):
        e=torch.relu(s.emb(s.f(x))); o=s.mu(e); return s.cls(e),o[:,0],torch.nn.functional.softplus(o[:,1])+0.04,e
