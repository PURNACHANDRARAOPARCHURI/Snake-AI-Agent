import torch
import torch.nn as nn
import torch.nn.functional as F
class DuelingDQN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1=nn.Linear(24,512)
        self.fc2=nn.Linear(512,512)
        self.fc3=nn.Linear(512,256)
        self.val_fn=nn.Linear(256,128)
        self.val=nn.Linear(128,1)
        self.adv_fn=nn.Linear(256,128)
        self.adv=nn.Linear(128,3)
    def forward(self,x):
        x=F.relu(self.fc1(x))
        x=F.relu(self.fc2(x))
        x=F.relu(self.fc3(x))
        v=F.relu(self.val_fn(x))
        v=self.val(v)
        a=F.relu(self.adv_fn(x))
        a=self.adv(a)
        q=v+(a-a.mean(dim=1,keepdim=True))
        return q