"""Standalone, checkpointed Phase 3C schedule."""

import argparse
from copy import deepcopy
from functools import partial
import json
from pathlib import Path
from random import Random
from shutil import copyfile, disk_usage
from time import perf_counter
from uuid import uuid4

from combat_rl.performance import Profile, Resources
from combat_rl.report import Store as EpisodeStore
from combat_rl.runner import ROOT, act_batch, batch, fill_bootstraps, load as load_ppo, seed
from combat_rl.workers import Workers
from experiments.random_baseline_large import run_lock

from .features import HEADS
from .replay import Replay, bucket, pack
from .schedule import phase
from .workers import handle

DEFAULT = ROOT/'constrained_rl/training.json'
REFERENCE = ROOT/'data/combat_reward_rl_optimized/latest.pt'
PPO_CONFIG = ROOT/'combat_rl/training_optimized.json'
VERSION = 'constrained-phase3c-3'


class Store(EpisodeStore):
    def bind(self, identity, marks=None):
        self.db.execute('CREATE TABLE IF NOT EXISTS run_identity (id INTEGER PRIMARY KEY, token TEXT NOT NULL)')
        if marks is None:
            self.db.execute('INSERT INTO run_identity VALUES(1,?)',(identity,))
            self.flush()
        else:
            if self.db.execute('SELECT token FROM run_identity WHERE id=1').fetchone()!=(identity,):
                raise ValueError('SQLite and checkpoint belong to different experiments')
            if any(self.db.execute(f'SELECT coalesce(max(id),0) FROM {table}').fetchone()[0]<row
                   for table,row in marks.items()):
                raise ValueError('SQLite is missing checkpoint-committed rows')
            self.restore(marks)


def config(path):
    cfg = json.loads(path.read_text(encoding='utf-8'))
    for key in ('episodes','segment_episodes','workers','processes','evaluation_episodes','reference_episodes','rollout_rounds',
                'checkpoint_rounds','action_cap','stat_candidates','samples_per_head','buffer_per_head',
                'q_updates','q_batch','disk_reserve_mib','final_exploitation'):
        if type(cfg[key]) is not int or cfg[key]<1:
            raise ValueError(f'{key} must be a positive integer')
    if (cfg['episodes']%cfg['segment_episodes'] or cfg['workers']%cfg['processes']
            or cfg['buffer_per_head']%4 or cfg['q_batch']%4 or cfg['final_exploitation']%cfg['segment_episodes']
            or cfg['final_exploitation']>=cfg['episodes']
            or cfg['device'] not in ('cpu','cuda') or not 0<cfg['q_learning_rate']<1):
        raise ValueError('Inconsistent budget, workers or learning configuration')
    return cfg


class Experiment:
    def __init__(self,cfg,store,output,resources,old):
        import torch
        from .models import CombatPolicy, ReturnValues

        self.torch, self.cfg, self.store, self.output, self.resources = torch,cfg,store,output,resources
        self.device = torch.device(cfg['device'])
        if self.device.type=='cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable in the project environment')
        training = json.loads(PPO_CONFIG.read_text(encoding='utf-8'))
        self.ppo_cfg = old['ppo_cfg'] if old else training['ppo']
        self.widths = old['widths'] if old else training['hidden_dims']
        torch.set_num_threads(training['cpu_threads'])
        torch.manual_seed(seed(cfg['master_seed'],'new-models'))
        self.combat = CombatPolicy(self.widths).to(self.device)
        self.q = ReturnValues().to(self.device)
        self.ppo_opt = torch.optim.Adam(self.combat.parameters(),lr=self.ppo_cfg['learning_rate'])
        self.q_opt = torch.optim.Adam(self.q.parameters(),lr=cfg['q_learning_rate'])
        self.replay = old['replay'] if old else {h:Replay(cfg['buffer_per_head']) for h in HEADS}
        self.rng = Random(seed(cfg['master_seed'],'sample-replay'))
        self.state = dict(episodes=0,started=0,actions=0,rounds=0,last_eval=-1,reference_done=False,
                          train_seconds=0.,evaluation_seconds=0.,wall_seconds=0.)
        self.profile = Profile()
        self.active = {}
        self.old = old
        self.identity = old['identity'] if old else uuid4().hex
        store.bind(self.identity,old['marks'] if old else None)
        if old:
            self.combat.load_state_dict(old['combat'])
            self.q.load_state_dict(old['q'])
            self.ppo_opt.load_state_dict(old['ppo_opt'])
            self.q_opt.load_state_dict(old['q_opt'])
            self.state.update(old['state'])
            self.active.update(old['active'])
            self.profile.totals.update(old['profiles'][0])
            self.profile.counts.update(old['profiles'][1])
            self.rng.setstate(old['rng'])
            torch.set_rng_state(old['torch_rng'])
            if self.device.type=='cuda':
                torch.cuda.set_rng_state_all(old['cuda_rng'])
        self.actor = self.combat if self.device.type=='cpu' else deepcopy(self.combat).cpu()
        self.runtime = dict(inference_batch=cfg['workers'],bundle_inference=False)
        self.prior_wall = self.state['wall_seconds']
        self.started_at = perf_counter()

    def pool(self, profile):
        return Workers(self.cfg['processes'],self.cfg['workers']//self.cfg['processes'],profile,apply_handler=handle)

    def publish(self,pool,model):
        from .models import arrays
        pool.call('model',dict.fromkeys(range(self.cfg['processes']),arrays(model)))

    def request(self,index,kind,evaluation):
        master = self.cfg['evaluation_seed' if evaluation else 'master_seed']
        tag = 'evaluation' if evaluation else 'constrained-training'
        return (seed(master,tag+'-game',index),seed(master,tag+'-policy',index),self.cfg['action_cap'],
                kind,self.cfg['stat_candidates'],self.cfg['samples_per_head'])

    def refill(self,pool,slots,boundary,kind):
        requests = {}
        for slot in slots:
            if self.state['started']>=boundary:
                break
            requests[slot] = self.request(self.state['started'],kind,False)
            self.state['started'] += 1
        self.active.update(pool.call('reset',requests))

    def save(self,pool,archive=False):
        self.state['wall_seconds'] = self.prior_wall+perf_counter()-self.started_at
        with self.profile.measure('checkpoint'):
            state = dict(version=VERSION,config=self.cfg,identity=self.identity,state=self.state,
                         active=self.active,workers=pool.call('snapshot',dict.fromkeys(self.active)),
                         marks=self.store.marks(),replay=self.replay,
                         combat=self.combat.state_dict(),q=self.q.state_dict(),ppo_opt=self.ppo_opt.state_dict(),
                         q_opt=self.q_opt.state_dict(),ppo_cfg=self.ppo_cfg,widths=self.widths,
                         rng=self.rng.getstate(),torch_rng=self.torch.get_rng_state(),
                         cuda_rng=self.torch.cuda.get_rng_state_all() if self.device.type=='cuda' else None,
                         profiles=(dict(self.profile.totals),dict(self.profile.counts)))
            latest,temp = self.output/'latest.pt',self.output/'latest.tmp'
            self.torch.save(state,temp)
            temp.replace(latest)
            if archive:
                copyfile(latest,temp)
                temp.replace(self.output / f"episode-{self.state['episodes']:07}.pt")

    def rollout(self,pool,boundary,kind):
        from combat_rl.ppo import Transition, update
        from .models import predict_values

        start = perf_counter()
        prior_episodes,prior_actions = self.state['episodes'],self.state['actions']
        trajectory,pending = [],{}
        optimize = kind!='explore'
        for _ in range(self.cfg['rollout_rounds']):
            if not self.active:
                break
            slots = list(self.active)
            chosen,logs,values = act_batch(self.actor,list(self.active.values()),self.runtime,self.profile)
            if pending:
                fill_bootstraps(trajectory,pending,dict(zip(slots,values)))
            replies = pool.call('step',dict(zip(slots,map(int,chosen))))
            finished = []
            for i,slot in enumerate(slots):
                reward,actions,observation,row,replay = replies[slot]
                self.state['actions'] += actions
                if optimize:
                    trajectory.append(Transition(*self.active[slot],int(chosen[i]),float(logs[i]),
                                                 float(values[i]),reward,0,row is not None,slot))
                    if row is None:
                        pending[slot] = len(trajectory)-1
                if row is None:
                    self.active[slot] = observation
                else:
                    self.state['episodes'] += 1
                    del self.active[slot]
                    finished.append(slot)
                    for head,items in replay.items():
                        for x,action,target,decision_floor in items:
                            self.replay[head].add(pack(x,action,target,self.state['episodes'],row['floor'],
                                                       row['outcome'],bucket(x,decision_floor)))
                    self.store.episode('train',self.state['episodes'],dict(row,segment=boundary))
            self.refill(pool,finished,boundary,kind)
        with self.profile.measure('archive_replay'):
            for head, buffer in self.replay.items():
                buffer.archive_evicted(partial(predict_values,self.q,head))
        metrics = {}
        if optimize:
            if pending:
                next_values = self.actor.values(batch(self.active[s] for s in pending),profile=self.profile)
                fill_bootstraps(trajectory,pending,dict(zip(pending,next_values)))
            metrics = update(self.combat,self.ppo_opt,trajectory,self.ppo_cfg,profile=self.profile)
            if self.actor is not self.combat:
                self.actor.load_state_dict(self.combat.state_dict())
        elapsed = perf_counter()-start
        self.state['train_seconds'] += elapsed
        self.state['rounds'] += 1
        episode_rate = (self.state['episodes']-prior_episodes)/elapsed
        action_rate = (self.state['actions']-prior_actions)/elapsed
        self.store.update(self.state['episodes'],dict(metrics,kind=kind,segment=boundary,seconds=elapsed,
                          episodes_per_second=episode_rate,actions_per_second=action_rate))
        print(f"{self.state['episodes']:,}/{self.cfg['episodes']:,} | {kind} | {episode_rate:.1f} games/s | "
              f'{action_rate:.0f} actions/s',flush=True)
        if disk_usage(self.output).free < self.cfg['disk_reserve_mib']*1024**2:
            self.save(pool)
            raise OSError('Output disk reserve reached. Free space and resume from latest.pt.')

    def evaluate(self,pool,step,actor,mode,model):
        self.publish(pool,model)
        active = {}
        index = actions = completed = 0
        begin = perf_counter()
        count = self.cfg['reference_episodes' if mode=='no_edit' else 'evaluation_episodes']

        def refill(slots):
            nonlocal index
            requests = {}
            for slot in slots:
                if index>=count:
                    break
                requests[slot] = self.request(index,mode,True)
                index += 1
            active.update(pool.call('reset',requests))

        refill(range(self.cfg['workers']))
        while active:
            selected,_,_ = actor.act(batch(active.values()),deterministic=True)
            replies = pool.call('step',dict(zip(active,map(int,selected))))
            finished = []
            for slot,(_,delta,obs,row,_) in replies.items():
                actions += delta
                if row is None:
                    active[slot] = obs
                else:
                    del active[slot]
                    finished.append(slot)
                    self.store.episode('reference_no_edit' if mode=='no_edit' else mode,step,row)
                    completed += 1
            refill(finished)
        elapsed = perf_counter()-begin
        self.state['evaluation_seconds'] += elapsed
        self.store.evaluation(step,mode,dict(episodes=completed,actions=actions,seconds=elapsed))
        print(f'Evaluation {step:,} | {mode} | {completed} games | {elapsed:.2f}s',flush=True)

    def run(self,stop,reference):
        from combat_rl.ppo import ActorCritic
        from .models import predict_values, train_values

        span = self.cfg['segment_episodes']
        policy_phase = partial(phase,span=span,budget=self.cfg['episodes'],
                               final_exploitation=self.cfg['final_exploitation'])
        with self.pool(self.profile) as pool:
            if self.old:
                pool.call('restore',self.old['workers'])
            if not self.state['reference_done']:
                self.save(pool)
                historical = load_ppo(reference)
                if historical['state']['episodes']!=1_000_000:
                    raise ValueError('No-edit reference requires the Phase 3B-2 million-episode checkpoint')
                with self.torch.random.fork_rng(devices=[]):
                    actor = ActorCritic(historical['config']['hidden_dims'])
                actor.load_state_dict(historical['model'])
                self.evaluate(pool,0,actor,'no_edit',actor)
                self.state['reference_done'] = True
                self.save(pool)
            published = None
            while True:
                n = self.state['episodes']
                if n%span==0 and n!=self.state['last_eval']:
                    self.save(pool)
                    if n and policy_phase(n-1) in ('warmup','explore'):
                        self.evaluate(pool,n,self.actor,'eval_pre_q',self.q)
                        start = perf_counter()
                        metrics = train_values(self.q,self.q_opt,self.replay,self.rng,
                                               self.cfg['q_updates'],self.cfg['q_batch'])
                        elapsed = perf_counter()-start
                        self.state['train_seconds'] += elapsed
                        self.store.update(n,dict(metrics,kind='q_update',segment=n,seconds=elapsed,
                                                 replay={h:len(v) for h,v in self.replay.items()}))
                    self.evaluate(pool,n,self.actor,'eval',self.q)
                    self.state['last_eval'] = n
                    diagnostic_rng = Random(seed(self.cfg['master_seed'],'replay-diagnostics',n))
                    diagnostics = {head:buffer.diagnostics(partial(predict_values,self.q,head),diagnostic_rng,span,
                                                          include_actions=head!='stat')
                                   for head,buffer in self.replay.items()}
                    self.store.update(n,dict(kind='boundary',state=self.state,profile=self.profile.summary(),
                                             resources=self.resources.summary(),
                                             replay_diagnostics=diagnostics,
                                             budget=self.cfg['episodes'],
                                             final_exploitation_start=self.cfg['episodes']-self.cfg['final_exploitation'],
                                             disk_free=disk_usage(self.output).free,
                                             sqlite_bytes=sum(p.stat().st_size for p in self.output.glob('training.sqlite3*')),
                                             checkpoint_bytes=sum(p.stat().st_size for p in self.output.glob('*.pt'))))
                    self.save(pool,archive=True)
                    published = None
                if n>=stop:
                    return
                kind = policy_phase(n)
                if kind!=published:
                    self.publish(pool,self.q)
                    published = kind
                boundary = (n//span+1)*span
                self.refill(pool,(slot for slot in range(self.cfg['workers']) if slot not in self.active),boundary,kind)
                self.rollout(pool,boundary,kind)
                if self.state['rounds']%self.cfg['checkpoint_rounds']==0:
                    self.save(pool)


def train(cfg,output,reference=REFERENCE,*,resume=False,stop=None):
    import torch

    check = (ROOT/'data').resolve()
    forbidden = {'adaptive_shop_v2','adaptive_shop_v3','baseline_relative_shop','alternating_ppo_dqn',
                 'alternating_combat_shop','baseline_random_1m','baseline_random_1000','combat_reward_rl',
                 'combat_reward_rl_optimized','constrained_shop_rl','constrained_shop_traits'}
    if any(output.resolve().is_relative_to(check/name) for name in forbidden) or output.resolve().is_relative_to(reference.resolve().parent):
        raise ValueError('Use a fresh directory outside previous experiments')
    stop = cfg['episodes'] if stop is None else stop
    if not 0<stop<=cfg['episodes'] or stop%cfg['segment_episodes']:
        raise ValueError('Select a whole segment within the budget')
    output.mkdir(parents=True,exist_ok=True)
    if disk_usage(output).free < cfg['disk_reserve_mib']*1024**2:
        raise OSError('Insufficient free disk space')
    latest, db = output/'latest.pt',output/'training.sqlite3'
    with run_lock(output):
        old = None
        if resume:
            if not latest.is_file() or not db.is_file():
                raise ValueError('Resume needs the matching SQLite and latest checkpoint')
            old = torch.load(latest,map_location='cpu',weights_only=False)
            if old.get('version')!=VERSION:
                raise ValueError('This checkpoint uses an incompatible replay or run schema. Start a fresh run in a separate output directory.')
            if (old['config']!=cfg
                    or old['state']['started']>stop):
                raise ValueError('Resume requires the original settings and a stop above already-started episodes')
        elif db.exists() or latest.exists():
            raise ValueError('Run directory exists. Resume it or choose a fresh directory.')
        with Store(db,batch_size=1024) as store, Resources() as resources:
            Experiment(cfg,store,output,resources,old).run(stop,reference)


def main():
    from .report import report
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('train','resume','report'))
    parser.add_argument('--config',type=Path,default=DEFAULT)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--reference',type=Path,default=REFERENCE)
    parser.add_argument('--stop-at',type=int)
    args = parser.parse_args()
    cfg = config(args.config)
    directory = args.output or ROOT/cfg['output']
    if args.command!='report':
        train(cfg,directory,args.reference,resume=args.command=='resume',stop=args.stop_at)
        print('Checkpoint saved. Building report before exit.',flush=True)
    print(report(directory),flush=True)


if __name__=='__main__':
    main()
