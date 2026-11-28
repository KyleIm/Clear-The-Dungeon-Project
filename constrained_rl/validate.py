"""Small CUDA lifecycle check and an isolated, fully funded shop check."""

import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
from tempfile import mkdtemp
from time import perf_counter

import numpy as np
import torch

from .environment import Run
from .report import read, report
from .runner import ROOT, DEFAULT, REFERENCE, config, train
from .shop import configure


def fingerprint(path):
    stat = path.stat()
    return stat.st_size,stat.st_mtime_ns,hashlib.sha256(path.read_bytes()).hexdigest() if stat.st_size<10**7 else None


def shops():
    start = perf_counter()
    rerolls = 0
    for seed in range(20):
        run = Run(seed,seed+1,10000,'eval')
        game = run.game
        game.phase = 'shop'
        game.floor = 10
        game.gold = 2_500
        game.player.base_ACC = 3
        game.player.learned_skills += [k for k in game.data.skills if k not in game.player.learned_skills][:12]
        run.state = game.get_state()
        choose_reroll = seed%2==0

        def score(head,x,options):
            if head=='gold':
                return np.array([float(k==96 and choose_reroll) for k in options])
            return np.arange(len(options))

        before = game.reroll_rng.getstate()
        row = configure(run,score,seed%4==0)
        assert row['unused_stat_points']==row['constraint_violations']==0
        assert row['remaining_mana']<min(s['mana_cost'] for s in row['slots'])
        assert not row['spendable_gold'] and row['rerolls']<=1
        assert (game.reroll_rng.getstate()!=before)==bool(row['rerolls'])
        rerolls += row['rerolls']
    assert 0<rerolls<20
    print(f'20 funded legal shops in {perf_counter()-start:.3f}s, with {rerolls} real rerolls',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    parser.add_argument('--reference',type=Path,default=REFERENCE)
    args=parser.parse_args()
    cfg=config(DEFAULT)
    cfg.update(device=args.device,episodes=60,segment_episodes=20,workers=4,processes=2,
               evaluation_episodes=4,rollout_rounds=16,checkpoint_rounds=2,action_cap=1024,q_updates=3,
               q_batch=32,buffer_per_head=128,stat_candidates=6,samples_per_head=8)
    # Keep the independent historical comparison on its original panel and cap.
    cfg['action_cap']=10000
    out=Path(mkdtemp(prefix='constrained_rl_validation_',dir=ROOT/'data'))
    (out/'settings.json').write_text(json.dumps(cfg,indent=2)+'\n',encoding='utf-8')
    protected=[args.reference,ROOT/'data/combat_reward_rl_optimized/training.sqlite3']
    prior=[fingerprint(p) for p in protected if p.exists()]
    print(out,flush=True)
    shops()
    train(cfg,out,args.reference,stop=40)
    with closing(sqlite3.connect(out/'training.sqlite3')) as db,db:
        db.execute("INSERT INTO updates(step,payload) VALUES (41,'{\"uncheckpointed\":true}')")
    train(cfg,out,args.reference,resume=True)

    def cp(n):
        return torch.load(out/f'episode-{n:07}.pt',map_location='cpu',weights_only=False)

    early, first, frozen, last = (cp(n) for n in (0,20,40,60))
    legacy=torch.load(args.reference,map_location='cpu',weights_only=False)
    assert not torch.equal(early['combat']['encoder.0.weight'],legacy['model']['encoder.0.weight'])
    assert any(not torch.equal(early['combat'][k],first['combat'][k]) for k in first['combat'])
    assert all(torch.equal(first['combat'][k],frozen['combat'][k]) for k in first['combat'])
    assert any(not torch.equal(first['q'][k],frozen['q'][k]) for k in first['q'])
    assert all(torch.equal(frozen['q'][k],last['q'][k]) for k in last['q'])
    assert any(not torch.equal(frozen['combat'][k],last['combat'][k]) for k in last['combat'])
    assert last['state']['episodes']==last['state']['last_eval']==60
    with read(out/'training.sqlite3') as db:
        assert not db.execute("SELECT 1 FROM updates WHERE payload LIKE '%uncheckpointed%'").fetchone()
        for t,n in last['marks'].items():
            assert db.execute(f'SELECT coalesce(max(id),0) FROM {t}').fetchone()[0]==n
        mean,count=db.execute("SELECT avg(floor),count(*) FROM episodes WHERE split='reference_no_edit'").fetchone()
        assert count==128
        print(f'Reproduced no-edit reference: {mean:.8f} mean floor over {count} games')
        if args.reference.resolve()==REFERENCE.resolve():
            assert abs(mean-13.390625)<1e-9
    assert [fingerprint(p) for p in protected if p.exists()]==prior
    print(report(out))
    print('Verified initial weights, alternating learner isolation, resume, SQLite and historical comparison.')


if __name__=='__main__':
    main()
