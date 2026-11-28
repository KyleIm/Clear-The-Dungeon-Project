"""Batched PPO stays in the parent; Reward and Shop scoring bridge in each worker."""

import numpy as np

from .environment import Run
from .features import DIMENSION, SKILL_ACTION_HEADS


def linear(x,name,weights):
    return np.einsum('...i,oi->...o',x,weights[name+'.weight'])+weights[name+'.bias']


def score(weights, head, x, actions):
    if head=='legacy_reward':
        for layer in ('encoder.0','encoder.2'):
            x = np.tanh(linear(x,layer,weights))
        return linear(x,'reward_head',weights)[actions]
    first = np.einsum('i,oi->o',x,weights['encoder.0.weight'][:,:DIMENSION])+weights['encoder.0.bias']
    if head in SKILL_ACTION_HEADS:
        projection = weights['candidate_projection']
        first = first + projection[np.minimum(actions,len(projection)-1)]
    x = np.tanh(linear(np.tanh(first),'encoder.2',weights))
    if head in SKILL_ACTION_HEADS:
        key = 'heads.'+head
        return 10*(np.einsum('ni,ni->n',x,weights[key+'.weight'][actions])+weights[key+'.bias'][actions])
    if head=='stat':
        allocations = np.log1p(np.asarray(actions,dtype=np.float32)/100)
        combined = np.concatenate((np.broadcast_to(x,(len(actions),len(x))),allocations),axis=1)
        return 10*linear(np.tanh(linear(combined,'stats.0',weights)),'stats.2',weights)[:,0]
    return 10*linear(x,'heads.'+head,weights)[actions]


def handle(runs,slot,op,arg):
    if op=='model':
        runs[-1] = arg
        return None
    if op=='restore':
        runs[slot] = arg
        return None
    if op=='reset':
        run = runs[slot] = Run(*arg)
        return run.observation()
    run = runs[slot]
    if op=='snapshot':
        return run
    if op!='step':
        raise ValueError(f'Unknown worker operation {op}')
    previous = run.actions
    reward = run.combat(arg,lambda head,x,actions:score(runs[-1],head,x,actions))
    result, replay = run.result() if run.done else (None,{})
    return reward,run.actions-previous,None if run.done else run.observation(),result,replay
