"""Bridge rewards and complete shops between genuine Combat PPO decisions."""

from collections import Counter, defaultdict, deque
from random import Random

import numpy as np

from combat_rl.environment import REWARD_CHOICES, Run as LegacyRun
from .features import RANK_FIELDS, encode, shop_distance
from .shop import ActionLimit, configure


def utility(floor, outcome):
    return floor + int(outcome=='cleared')


class Run(LegacyRun):
    def __init__(self, game_seed, policy_seed, action_cap, mode, stat_candidates=32, samples=12):
        super().__init__(game_seed,policy_seed,action_cap)
        self.mode = mode
        self.stat_candidates = stat_candidates
        self.samples = samples
        self.sample_rng = Random(f'constrained-replay:{policy_seed}')
        self.shop_region = None
        self.rerolled = False
        self.primitive = Counter()
        self.purchases = Counter()
        self.skills = Counter()
        self.loadouts = defaultdict(Counter)
        self.context = defaultdict(Counter)
        self.q_bands = defaultdict(Counter)
        self.experience = defaultdict(list)
        self.seen = Counter()
        self.tail = deque(maxlen=12)

    def observe_value(self,head,features,action,value):
        if value is not None:
            self.q_bands[head][str(int(np.floor(value)))] += 1
        if self.mode in ('warmup','explore'):
            self.seen[head] += 1
            rows = self.experience[head]
            index = len(rows) if len(rows)<self.samples else self.sample_rng.randrange(self.seen[head])
            if index<self.samples:
                row = (features.astype(np.float16),action,self.game.floor)
                if index==len(rows):
                    rows.append(row)
                else:
                    rows[index] = row

    def reward_decision(self,score):
        legal = list(self._decision_actions())
        ids = [a for a,_ in legal]
        x = encode(self,'reward')
        if self.mode=='no_edit':
            values = score('legacy_reward',self.observation()[0],ids)
        elif self.mode=='warmup':
            values = None
        else:
            values = score('reward',x,ids)
        random = values is None or (self.mode=='explore' and self.policy_rng.random()<.20)
        index = self.policy_rng.randrange(len(ids)) if random else int(np.argmax(values))
        identifier, selected = legal[index]
        value = None if values is None or self.mode=='no_edit' else float(values[index])
        self.observe_value('reward',x,identifier,value)
        self.reward_actions[selected[1]] += 1
        p = self.game.player
        hp = min(9,int(10*p.hp/max(1,p.max_hp)))
        balance = (self.game.gold//250)*250
        drift = [getattr(p,k)-getattr(p,'base_'+k) for k in RANK_FIELDS]
        relation = ('mixed' if min(drift)<0<max(drift) else 'below' if min(drift)<0 else
                    'above' if max(drift)>0 else 'same')
        distance = shop_distance(self.game)
        tags = [('overall','all'),('hp',str(hp)),('gold',str(balance)),('stat_drift',relation),
                ('shop_distance',str(distance))]
        if self.mode in ('eval','eval_pre_q','no_edit'):
            tags += [('learned',k) for k in dict.fromkeys(p.learned_skills) if k!='lock']
            tags += [('equipped',k) for k in p.current_skills if k!='lock']
            tags += [('joint',f'hp={hp};gold={balance};drift={relation};distance={distance}')]
        for tag in tags:
            self.context[(*tag,selected[1])].update(random=int(random),greedy=int(not random))
            if value is not None:
                for j,q in zip(ids,values):
                    self.context[(*tag,REWARD_CHOICES[j])].update(q_count=1,q_sum=float(q),q_square=float(q*q))
        self.advance(selected)

    def advance(self,action):
        old = self.state['phase']
        old_area = self.game.area
        old_floor = self.game.floor
        self.state = self.game.step(action)
        self.actions += 1
        self.floor = max(self.floor,self.game.floor)
        self.primitive[action[0]] += 1
        if old!='shop' and self.game.phase=='shop':
            self.shop_region = old_area
        if old=='combat':
            p,m = self.game.player,self.game.monster
            self.tail.append((old_floor,m.name,action[1],m.ram_action,p.hp,m.hp))

    def combat(self,action_id,score):
        action = dict(self._decision_actions())[action_id]
        assert self.state['phase']=='combat'
        before = self.floor
        self.combat_actions['sacrifice' if action_id==6 else f'slot_{action_id+1}'] += 1
        self.skills[action[1]] += 1
        loadout = tuple(k for k in self.game.player.current_skills if k!='lock')
        self.loadouts[loadout]['turns'] += 1
        wins = self.game.wins
        self.advance(action)
        self.loadouts[loadout]['wins'] += self.game.wins-wins
        self.loadouts[loadout]['deaths'] += self.game.phase=='game_over'
        while not self.done and self.game.phase!='combat':
            if self.game.phase=='event':
                action = self.policy_rng.choice(self.game.get_legal_actions())
                self.event_actions.append(dict(floor=self.game.floor,action=action))
                self.advance(action)
            elif self.game.phase=='reward':
                self.reward_decision(score)
            else:
                try:
                    if self.mode!='no_edit':
                        visit = configure(self,score,self.mode in ('warmup','explore'))
                        if self.done:
                            self.state = self.game.get_state()
                            break  # Ended inside the shop, never recorded as an exit.
                        self.shop_exits.append(visit)
                    self.advance(('leave_shop',))
                except ActionLimit:
                    self.state = self.game.get_state()
                    break
        value = utility(self.floor,self.game.phase)-before
        self.reward += value
        return value

    def result(self):
        row = super().result()
        if row['outcome']=='timeout':
            row['timeout_phase'] = self.game.phase
            row['timeout_monster'] = self.game.monster.name if self.game.phase=='combat' else None
            tail = list(self.tail)
            repeats = len(tail)>=8 and len(set(tail))==1
            row['detail'] = ('action_limit_with_repeated_snapshot' if repeats and self.game.phase=='combat'
                             else 'action_limit_inside_shop' if self.game.phase=='shop' else 'action_limit')
            row['last_turns'] = tail
        # Exclude unresolved targets. Their episode and timeout telemetry remain in SQLite.
        target = utility(self.floor,row['outcome'])
        replay = {head:[(x,a,target-f,f) for x,a,f in records] for head,records in self.experience.items()}
        row.update(mode=self.mode,skills=dict(self.skills),primitive=dict(self.primitive),
                   loadout_outcomes=[(list(slots),dict(counts)) for slots,counts in self.loadouts.items()],
                   reward_context=[(*k,dict(c)) for k,c in self.context.items()],
                   q_bands={h:dict(c) for h,c in self.q_bands.items()})
        return row, replay if row['outcome']!='timeout' else {}
