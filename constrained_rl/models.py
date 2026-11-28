"""Combat-only inherited PPO and action-conditioned remaining-floor estimates."""

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from combat_rl.ppo import ActorCritic
from .features import DIMENSION, HEADS, SIZES


class CombatPolicy(ActorCritic):
    def __init__(self, widths):
        super().__init__(widths)
        del self.reward_head

    def forward(self, features, phases, masks):
        hidden = self.encoder(features)
        logits = self.combat_head(hidden).masked_fill(~masks,-torch.inf)
        return Categorical(logits=logits,validate_args=False),self.critic(hidden).squeeze(-1)


class ReturnValues(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(DIMENSION,128),nn.Tanh(),nn.Linear(128,64),nn.Tanh())
        self.heads = nn.ModuleDict({head:nn.Linear(64,width) for head,width in zip(HEADS,SIZES) if head!='stat'})
        self.stats = nn.Sequential(nn.Linear(68,32),nn.Tanh(),nn.Linear(32,1))

    @property
    def device(self):
        return self.encoder[0].weight.device

    def forward(self,head,states,actions):
        hidden = self.encoder(states)
        if head=='stat':
            return self.stats(torch.cat((hidden,torch.log1p(actions/100)),dim=1)).squeeze(1)
        return self.heads[head](hidden).gather(1,actions[:,None]).squeeze(1)


def arrays(model):
    return {k:v.detach().cpu().numpy().copy() for k,v in model.state_dict().items()}


def train_values(model,optimizer,replay,rng,updates,batch):
    result = {}
    for head, buffer in replay.items():
        if not buffer:
            continue
        totals = []
        choices = list(buffer)
        for _ in range(updates):
            observation, action, target = zip(*rng.sample(choices,min(batch,len(choices))))
            x = torch.as_tensor(np.asarray(observation,dtype=np.float32),device=model.device)
            a = torch.as_tensor(action,device=model.device,dtype=torch.float32 if head=='stat' else torch.long)
            y = torch.as_tensor(target,device=model.device,dtype=torch.float32)/10
            loss = nn.functional.mse_loss(model(head,x,a),y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            totals.append(float(loss.detach()))
        result['loss_'+head] = sum(totals)/len(totals)
    return result
