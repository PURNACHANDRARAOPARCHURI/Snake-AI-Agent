from model import DuelingDQN
import random
import torch
from collections import deque
import numpy as np
class Agent:
    def __init__(self):
        self.model=DuelingDQN()
        self.target_model=DuelingDQN()
        self.target_model.load_state_dict(self.model.state_dict())
        self.gamma=0.95
        self.epsilon=1.0
        self.memory=deque(maxlen=100000)
        self.optimizer=torch.optim.Adam(self.model.parameters(),lr=0.0005)
        self.criterion=torch.nn.SmoothL1Loss()
        self.losses = []
    def remember(self,s,a,r,s_,d):
        self.memory.append((s,a,r,s_,d))
    def choose_action(self,state):
        if random.random()<self.epsilon:
            return random.randint(0,2)
        state=torch.tensor(state,dtype=torch.float).unsqueeze(0)
        return torch.argmax(self.model(state)).item()
    def train_step(self):
        if len(self.memory)<2000:
            return
        batch=random.sample(self.memory,min(128,len(self.memory)))
        state,action,reward,next_state,dones=zip(*batch)
        state=torch.tensor(state,dtype=torch.float)
        next_state=torch.tensor(next_state,dtype=torch.float)
        actions=torch.tensor(action,dtype=torch.long)
        reward=torch.tensor(reward,dtype=torch.float)
        dones=torch.tensor(dones,dtype=torch.bool)
        q_pred_taken = self.model(state).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_actions = self.model(next_state).argmax(dim=1)
            next_q       = self.target_model(next_state).gather(1, next_actions.unsqueeze(1)).squeeze(1)
            target_vals  = reward + self.gamma * next_q * (~dones)
        loss = self.criterion(q_pred_taken, target_vals)
        self.losses.append(loss.item())
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()


