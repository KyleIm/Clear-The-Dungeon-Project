"""Combat-only inherited PPO and action-conditioned remaining-floor estimates."""

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from combat_rl.ppo import ActorCritic
from combat_rl.environment import game_data
from .features import DIMENSION, HEADS, INFERENCE_DIMENSION, SKILL_ACTION_HEADS, SIZES, skill_catalog
from .replay import Replay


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
        self.encoder = nn.Sequential(nn.Linear(INFERENCE_DIMENSION,128),nn.Tanh(),nn.Linear(128,64),nn.Tanh())
        self.register_buffer('skill_traits', torch.from_numpy(skill_catalog(game_data()).copy()), persistent=False)
        self.heads = nn.ModuleDict({head:nn.Linear(64,width) for head,width in zip(HEADS,SIZES) if head!='stat'})
        self.stats = nn.Sequential(nn.Linear(68,32),nn.Tanh(),nn.Linear(32,1))

    @property
    def device(self):
        return self.encoder[0].weight.device

    def forward(self,head,states,actions):
        if head in SKILL_ACTION_HEADS:
            candidate = self.skill_traits[actions.clamp_max(len(self.skill_traits)-1)]
        else:
            candidate = states.new_zeros((len(states), self.skill_traits.shape[1]))
        hidden = self.encoder(torch.cat((states,candidate),dim=1))
        if head=='stat':
            return self.stats(torch.cat((hidden,torch.log1p(actions/100)),dim=1)).squeeze(1)
        return self.heads[head](hidden).gather(1,actions[:,None]).squeeze(1)


def arrays(model):
    weights = {k:v.detach().cpu().numpy().copy() for k,v in model.state_dict().items()}
    if isinstance(model, ReturnValues):
        # Candidate traits are static. Cache their first-layer terms once per worker publication.
        traits = model.skill_traits.detach().cpu().numpy()
        weights['candidate_projection'] = np.einsum('ni,oi->no',traits,weights['encoder.0.weight'][:,DIMENSION:])
    return weights


def value_inputs(model, head, observations, actions):
    x = torch.as_tensor(np.asarray(observations,dtype=np.float32),device=model.device)
    a = torch.as_tensor(actions,device=model.device,dtype=torch.float32 if head=='stat' else torch.long)
    return x,a


@torch.inference_mode()
def predict_values(model, head, records):
    x,a = value_inputs(model,head,[row.observation() for row in records],[row.action for row in records])
    return (model(head,x,a) * 10).cpu().numpy()


def train_values(model,optimizer,replay,rng,updates,batch):
    result = {}
    for head, buffer in replay.items():
        if not buffer:
            continue
        totals = []
        if isinstance(buffer,Replay):
            batches = ([(e.observation(),e.action,e.target,w) for e,w in rows]
                       for rows in buffer.batches(rng,batch,updates))
        else:
            choices = list(buffer)
            batches = ([(*row,1.) for row in rng.sample(choices,min(batch,len(choices)))] for _ in range(updates))
        for rows in batches:
            observation, action, target, weight = zip(*rows)
            x,a = value_inputs(model,head,observation,action)
            y = torch.as_tensor(target,device=model.device,dtype=torch.float32)/10
            w = torch.as_tensor(weight,device=model.device,dtype=torch.float32)
            loss = (nn.functional.mse_loss(model(head,x,a),y,reduction='none')*w).sum()/w.sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            totals.append(float(loss.detach()))
        result['loss_'+head] = sum(totals)/len(totals)
    return result
