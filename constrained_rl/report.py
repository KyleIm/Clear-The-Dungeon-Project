"""Stream an English report from committed telemetry."""

import csv
import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

from combat_rl.environment import REWARD_CHOICES, game_data
from combat_rl.report import EpisodeStats
from combat_rl.runner import ROOT
from .features import ITEMS, TYPES, names

NAMES = {'reference_no_edit':'Phase 3B-2 PPO + No-edit Shop','eval':'Constrained policy evaluation',
         'eval_pre_q':'Evaluation before Q update','train':'Training'}


def read(path):
    return closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True))


def table(path,header,records):
    with path.open('w',newline='',encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(header.split(','))
        writer.writerows(records)


def report(directory):
    output = directory/'report'
    groups = defaultdict(EpisodeStats)
    reward,q_bands,shop,loadouts = (defaultdict(Counter) for _ in range(4))
    outcomes = Counter()
    selections = Counter()
    updates, timing = [], []
    resources = []
    baselines = {}
    fixed = defaultdict(dict)
    with read(directory/'training.sqlite3') as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='run_identity'").fetchone():
            raise ValueError('Choose a constrained Phase 3C run')
        for index,(split,step,payload) in enumerate(db.execute('SELECT split,step,payload FROM episodes ORDER BY id'),1):
            if index%10_000==0:
                print(f'Report: {index:,} episodes read',flush=True)
            row = json.loads(payload)
            step = row.get('segment',step)
            k = split,step
            groups[k].add(row)
            if split!='train':
                fixed[k][row['game_seed'],row['policy_seed']] = row['floor']
            for skill,n in row['skills'].items():
                selections[(*k,skill)] += n
            for loadout,counts in row['loadout_outcomes']:
                loadouts[(*k,' / '.join(loadout))].update(counts)
            for axis,value,action,counts in row['reward_context']:
                reward[(*k,axis,value,action)].update(counts)
            for head,counts in row['q_bands'].items():
                q_bands[(*k,head)].update(counts)
            if row['outcome']=='timeout':
                outcomes[(*k,row['floor'],row['timeout_phase'],row['timeout_monster'] or '',row['detail'])] += 1
            for visit in row['shop_exits']:
                c = shop[(*k,visit['floor'])]
                c.update([('gold_spent',visit['gold_spent']),('starting_gold',visit['entry_gold']),
                          ('exit_gold',visit['exit_gold']),('rerolls',visit['rerolls']),
                          ('unused_stats',visit['unused_stat_points']),('remaining_mana',visit['remaining_mana']),
                          ('constraint_violations',visit['constraint_violations'])])
                if 'minimum_mana_violations' in visit:
                    c['minimum_mana_violations',visit['minimum_mana_violations']] += 1
                c.update(('equipped_zero_uses',int(s['uses']==0)) for s in visit['slots'])
                c.update((name,value) for name,value in visit['stats'].items())
                c.update([('previous_loadout',' / '.join(visit['old_slots'])),
                          ('loadout',' / '.join(s['skill'] for s in visit['slots'])),
                          ('loadout_change',' / '.join(visit['old_slots'])+' → '+' / '.join(s['skill'] for s in visit['slots']))])
                c.update(('learned',skill) for skill in visit['learned'])
                c.update(('memorize:'+s['skill'],s['uses']) for s in visit['slots'])
                for item,count in visit['purchases'].items():
                    c['purchase:'+item,None] += count
        for step,p in db.execute('SELECT step,payload FROM updates ORDER BY id'):
            row = json.loads(p)
            if row['kind']=='boundary':
                resources.append((step,row))
            else:
                updates.append((step,row))
        for step,policy,p in db.execute('SELECT step,policy,payload FROM evaluations ORDER BY id'):
            row = json.loads(p)
            timing.append((step,policy,row['episodes'],row['actions'],row['seconds']))
    if not groups:
        raise ValueError('The run has no committed episode telemetry')
    historical = ROOT/'data/combat_reward_rl_optimized/training.sqlite3'
    if historical.is_file():
        with read(historical) as db:
            for split,name in (('eval','Phase 3B-2 PPO + Random Shop'),('random','Phase 3A matched Uniform Random')):
                baselines[name] = {(int(g),int(s)):f for g,s,f in db.execute(
                    'SELECT game_seed,policy_seed,floor FROM episodes WHERE split=? AND step=1000000',(split,))}
    baselines[NAMES['reference_no_edit']] = fixed.get(('reference_no_edit',0),{})
    matched = []
    for (split,step),observed in sorted(fixed.items()):
        if split!='eval':
            continue
        for name,ref in baselines.items():
            diffs = [observed[k]-ref[k] for k in observed.keys()&ref.keys()]
            if diffs:
                matched.append((step,name,len(diffs),sum(d>0 for d in diffs),sum(d==0 for d in diffs),
                                sum(d<0 for d in diffs),sum(diffs)/len(diffs)))

    output.mkdir(parents=True,exist_ok=True)
    table(output/'floor_reach.csv','split,step,floor,reached,episodes',
          ((*k,f,sum(n for depth,n in c.floors.items() if depth>=f),c.episodes)
           for k,c in sorted(groups.items()) for f in range(1,101)))
    table(output/'paired.csv','step,reference,pairs,farther,tied,shorter,mean_floor_delta',matched)
    table(output/'reward_context.csv','split,step,axis,bucket,reward,random,greedy,q_count,q_mean,q_sd',
          ((*k,c['random'],c['greedy'],c['q_count'],c['q_sum']/c['q_count'] if c['q_count'] else None,
            max(0,c['q_square']/c['q_count']-(c['q_sum']/c['q_count'])**2)**.5 if c['q_count'] else None)
           for k,c in sorted(reward.items())))
    table(output/'q_bands.csv','split,step,head,floor_of_chosen_q,count',
          ((*k,v,n) for k,c in sorted(q_bands.items()) for v,n in sorted(c.items(),key=lambda x:int(x[0]))))
    table(output/'shop.csv','split,step,floor,metric,value,count',
          ((*k,field,value,n) for k,c in sorted(shop.items()) for (field,value),n in c.items()))
    skill_totals = Counter()
    for (split,step,skill),n in selections.items():
        skill_totals[split,step] += n
    table(output/'combat.csv','split,step,skill,selections,share',
          ((*k,n,n/skill_totals[k[:2]]) for k,n in sorted(selections.items())))
    table(output/'loadouts.csv','split,step,loadout,combat_turns,wins,deaths',
          ((*k,c['turns'],c['wins'],c['deaths']) for k,c in sorted(loadouts.items())))
    table(output/'timeouts.csv','split,step,floor,phase,monster,reason,count',
          ((*k,n) for k,n in sorted(outcomes.items())))
    table(output/'updates.csv','step,kind,seconds,episodes_per_second,actions_per_second,metric,value',
          ((step,row['kind'],row['seconds'],row.get('episodes_per_second'),row.get('actions_per_second'),name,value)
           for step,row in updates for name,value in row.items() if name.endswith('_loss') or name.startswith('loss_') or name=='seconds'))
    table(output/'evaluation.csv','step,policy,episodes,actions,seconds',timing)
    table(output/'shop_mana.csv','split,step,floor,slots,zero_uses,zero_use_rate,minimum_violations',
          ((*k,c['equipped_zero_uses',0]+c['equipped_zero_uses',1],c['equipped_zero_uses',1],
            c['equipped_zero_uses',1]/(c['equipped_zero_uses',0]+c['equipped_zero_uses',1]),
            sum(int(v)*n for (field,v),n in c.items() if field=='minimum_mana_violations'))
           for k,c in sorted(shop.items()) if c['equipped_zero_uses',0]+c['equipped_zero_uses',1]))
    (output/'resource_snapshots.json').write_text(json.dumps(dict(resources),indent=2)+'\n',encoding='utf-8')
    before_after = []
    for (split,step),before in sorted(fixed.items()):
        if split != 'eval_pre_q' or ('eval',step) not in fixed:
            continue
        after = fixed['eval',step]
        keys = before.keys() & after.keys()
        if keys:
            differences = [after[key]-before[key] for key in keys]
            n = len(keys)
            before_after.append((step,n,sum(before[k] for k in keys)/n,sum(after[k] for k in keys)/n,
                                 sum(differences)/n,sum(x>0 for x in differences),sum(x==0 for x in differences),
                                 sum(x<0 for x in differences)))
    table(output/'q_evaluation_delta.csv','step,pairs,mean_before,mean_after,mean_delta,farther,tied,shorter',before_after)

    replay = [(step,head,partition,row) for step,boundary in resources
              for head,buffers in boundary.get('replay_diagnostics',{}).items() for partition,row in buffers.items()]
    table(output/'replay_occupancy.csv','step,head,partition,experiences,capacity,fraction,compressed_bytes',
          ((s,h,p,r['count'],r['capacity'],r['count']/r['capacity'],r['compressed_bytes']) for s,h,p,r in replay))
    skill_names, _ = names(game_data())
    labels = dict(reward=REWARD_CHOICES,skill=skill_names,mana=skill_names,
                  gold=tuple('discount '+key for key in skill_names)+ITEMS+TYPES+('Reroll','Hold'))
    table(output/'replay_distribution.csv','step,head,partition,dimension,value,count,fraction',
          ((s,h,p,kind,labels[h][int(value)] if kind=='actions' else value,n,
            n/sum(r[kind].values()) if kind=='absolute_error_sample' else n/r['count'])
           for s,h,p,r in replay for kind in ('outcomes','progress','episode_blocks','actions','absolute_error_sample')
           for value,n in r[kind].items()))

    lines=['# Phase 3C · Constrained Shop Q-learning and Combat PPO','',
           '| Cohort | Boundary | Episodes | Mean floor | Median | Max | Clears | Clear rate | Timeouts |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for (split,step),c in sorted(groups.items()):
        s=c.summary()
        lines.append(f"| {NAMES[split]} | {step:,} | {c.episodes:,} | {s['mean_floor']:.3f} | {s['median_floor']:g} | "
                     f"{s['max_floor']} | {c.outcomes['cleared']} | {s['clear_rate']:.2%} | {c.outcomes['timeout']} |")
    lines+=['','## Paired evaluation comparisons','',
            '| Boundary | Reference | Pairs | Farther / tied / shorter | Mean floor delta |',
            '|---:|---|---:|---|---:|']
    for step,name,n,win,tie,loss,delta in matched:
        lines.append(f'| {step:,} | {name} | {n} | {win} / {tie} / {loss} | {delta:+.3f} |')
    if resources:
        state=resources[-1][1]['state']
        lines+=['',f"Measured training {state['train_seconds']:,.1f} s and evaluation {state['evaluation_seconds']:,.1f} s."]
        last = resources[-1][1]
        start = last.get('final_exploitation_start')
        if start is not None and last['state']['last_eval'] >= start:
            lines+=['','## Final exploitation', '', '| Boundary | Fixed-panel mean floor | Clear rate |',
                    '|---:|---:|---:|']
            for (split,step), group in sorted(groups.items()):
                if split=='eval' and step >= start:
                    result = group.summary()
                    lines.append(f"| {step:,} | {result['mean_floor']:.3f} | {result['clear_rate']:.2%} |")
    lines+=['','![Fixed-panel floor depth and losses](progress.png)','',
            '- [Per-floor reach](floor_reach.csv) and [paired comparisons](paired.csv)',
            '- [Reward selections and legal Q statistics in context](reward_context.csv) and [selected Q bands](q_bands.csv)',
            '- [Shop allocations and purchases](shop.csv), [Combat skills](combat.csv) and [loadout outcomes](loadouts.csv)',
            '- [Minimum mana and zero-use slots](shop_mana.csv) and [paired pre/post-Q evaluations](q_evaluation_delta.csv)',
            '- [Replay occupancy](replay_occupancy.csv) and [replay action, age, outcome and absolute-error distributions](replay_distribution.csv)',
            '- [Timeout causes](timeouts.csv), [rollout and loss timing](updates.csv), [evaluation time](evaluation.csv) and [resources and disk](resource_snapshots.json)',
            '', 'Recorded Q estimates are in additional floors, with one extra utility unit for a clear. '
            'Promotion-based experiments from the prior Phase 3C are excluded. Low sample counts in context or loadout tables limit inference.']
    (output/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    plot(output,groups,updates,baselines)
    return output/'report.md'


def plot(output,groups,updates,refs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for split in ('train','eval'):
        series=[(step,c.summary()['mean_floor']) for (s,step),c in sorted(groups.items()) if s==split]
        if series:
            ax[0].plot(*zip(*series),marker='.',label=NAMES[split])
    for name,values in refs.items():
        if values:
            ax[0].axhline(sum(values.values())/len(values),linestyle='--',label=name)
    keys={k for _,row in updates for k in row if k.endswith('_loss') or k.startswith('loss_')}
    for key in sorted(keys):
        series=[(step,row[key]) for step,row in updates if key in row]
        ax[1].plot(*zip(*series),label=key)
    for a,y in zip(ax,('Mean furthest floor','Loss')):
        a.set(xlabel='Completed training episodes',ylabel=y)
        a.grid(alpha=.25)
        if a.lines:
            a.legend(fontsize=7)
    fig.savefig(output/'progress.png',dpi=140)
    plt.close(fig)
