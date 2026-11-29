"""Read archived telemetry and reproduce the three-phase research analysis."""
import argparse
import json
import sqlite3
from contextlib import closing
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.cluster import MiniBatchKMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss,
                             confusion_matrix, precision_recall_curve, roc_auc_score, roc_curve,
                             silhouette_score)
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from final_analysis import compare, holm, panel

SEED = 42
PHASES = ('3A', '3B', '3C')
STATS = ['hp', 'attack', 'defense', 'speed']
RESOURCES = ['unused_stat_points', 'max_mana', 'remaining_mana', 'used_mana',
             'entry_gold', 'exit_gold', 'gold_spent', 'slots_count', 'zero_use_slots']


def read(path):
    return closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True))


def save(fig, output, name):
    fig.tight_layout()
    fig.savefig(output / (name + '.png'), dpi=130)
    plt.close(fig)


def historical(data, out):
    paths = [data/'baseline_random_1m/baseline.sqlite3', data/'combat_reward_rl_optimized/training.sqlite3',
             data/'constrained_shop_rl_1m/training.sqlite3']
    curves, summaries, learning = [], [], []
    for i, (phase, path) in enumerate(zip(PHASES, paths)):
        with read(path) as db:
            filt = '' if i == 0 else " WHERE split='train'"
            hist = db.execute('SELECT floor,count(*) FROM episodes'+filt+' GROUP BY floor').fetchall()
            depth, count = np.asarray(hist).T
            floors = np.repeat(depth, count)
            outcomes = dict(db.execute('SELECT outcome,count(*) FROM episodes'+filt+' GROUP BY outcome'))
            runtime = 'sum(runtime_s)' if i == 0 else 'NULL'
            actions, seconds = db.execute(f'SELECT sum(actions), {runtime} FROM episodes'+filt).fetchone()
            if i:
                learning += [(phase,*row) for row in db.execute(
                    "SELECT step,avg(floor) FROM episodes WHERE split='eval' GROUP BY step")]
                if i == 1:
                    seconds = json.loads(db.execute("SELECT payload FROM updates ORDER BY id DESC LIMIT 1").fetchone()[0]).get('train_seconds')
                    if seconds is None:
                        seconds = 15118.51  # Published Phase 3B run, collection and optimization.
                else:
                    raw = db.execute("SELECT payload FROM updates WHERE step=1000000 ORDER BY id DESC LIMIT 1").fetchone()[0]
                    seconds = json.loads(raw)['state']['train_seconds']
            n = len(floors)
            interval = binomtest(outcomes.get('cleared',0),n).proportion_ci()
            summaries.append(dict(phase=phase,episodes=n,mean=floors.mean(),median=np.median(floors),
                sd=floors.std(ddof=1), maximum=floors.max(), reach50=(floors>=50).sum(),
                reach100=(floors>=100).sum(), clear=outcomes.get('cleared',0),clear_rate=outcomes.get('cleared',0)/n,
                clear_ci_low=interval.low,clear_ci_high=interval.high, timeout=outcomes.get('timeout',0),
                timeout_rate=outcomes.get('timeout',0)/n,seconds=seconds, actions=actions,
                episodes_per_timed_second=n/seconds, actions_per_timed_second=actions/seconds,
                **dict(zip(('p05','p25','p75','p95'),np.quantile(floors,[.05,.25,.75,.95])))))
            curves += [(phase,f,int(count[depth>=f].sum())/n) for f in range(1,101)]
    with read(paths[1]) as ppo, read(paths[2]) as hybrid:
        panels = [panel(db,split,1_000_000,128) for db,split in
                  ((ppo,'random'),(ppo,'eval'),(hybrid,'eval'))]
    from final_analysis import describe
    pd.DataFrame([dict(phase=p, **describe(f)) for p,f in zip(PHASES,panels)]).to_csv(out/'evaluation.csv',index=False)
    evaluation_reach = [(phase,floor,float(frame.floor.ge(floor).mean()))
                        for phase,frame in zip(PHASES,panels) for floor in range(1,101)]
    pd.DataFrame(evaluation_reach,columns=['phase','floor','probability']).to_csv(out/'evaluation_reach.csv',index=False)
    rng = np.random.default_rng(SEED)
    pairs = pd.DataFrame([dict(reference=PHASES[i],candidate=PHASES[j],
                               **compare(panels[j],panels[i],20_000,rng)) for i,j in combinations(range(3),2)])
    pairs['holm_p'] = holm(pairs.permutation_p)
    pairs.to_csv(out/'paired.csv',index=False)
    summary = pd.DataFrame(summaries).set_index('phase')
    summary.to_csv(out/'historical.csv')
    reach = pd.DataFrame(curves,columns=['phase','floor','probability'])
    reach.to_csv(out/'reach.csv',index=False)
    for log in (False,True):
        fig,ax = plt.subplots()
        for phase,group in reach.groupby('phase'):
            ax.step(group.floor, group.probability.where(group.probability>0) if log else group.probability,
                    where='post',label=phase)
        ax.set(xlabel='Floor',ylabel='Reach probability',title='Historical floor reach')
        if log:
            ax.set_yscale('log')
        ax.legend()
        save(fig,out,'reach_log' if log else 'reach')
    fig,axes = plt.subplots(1,2,figsize=(9,4))
    summary[['mean','median']].plot.bar(ax=axes[0],title='Mean and median floor')
    summary.maximum.plot.bar(ax=axes[1],title='Maximum floor')
    save(fig,out,'floor_summary')
    fig,ax = plt.subplots()
    for phase in PHASES[1:]:
        points=[(step,value) for key,step,value in learning if key==phase]
        ax.plot(*zip(*points),label=phase)
    ax.set(xlabel='Training episodes',ylabel='Fixed-panel mean floor',title='Learning curves')
    ax.legend()
    save(fig,out,'learning')


def feature_row(phase, episode, exit, floor, slots, final, outcome, categories):
    stats = exit.get('stats',exit)
    row = dict(phase=phase,episode=episode,shop_floor=floor,final=final,outcome=outcome,
               **{k:stats.get(k,np.nan) for k in STATS})
    row.update({k:exit[k] for k in ('unused_stat_points','max_mana','remaining_mana','entry_gold','exit_gold')})
    row['used_mana'] = sum(uses*cost for _,uses,cost in slots)
    row['gold_spent'] = row['entry_gold'] - row['exit_gold']
    row['slots_count'] = len(slots)
    row['zero_use_slots'] = sum(uses==0 for _,uses,_ in slots)
    for name,uses,cost in slots:
        row['equipped:'+name] = 1
        row['uses:'+name] = uses
        row['mana_share:'+name] = uses*cost/max(row['max_mana'],1)
        key = 'category:'+str(categories[name])
        row[key] = row.get(key,0)+1
    return row


def build_data(data):
    categories = {r['name']:r['category'] for r in json.loads((data/'skills.json').read_text(encoding='utf8'))}
    rows = []
    for chunk in pd.read_csv(data/'shop_exit_replay/shops.csv',chunksize=4096):
        for row in chunk.to_dict('records'):
            floor=row['shop_floor']
            if floor in (10,20):
                rows.append(feature_row('3A',row['game_id'],row,floor,json.loads(row['slots']),row['final_floor'],
                                        row['outcome'],categories))
    for phase,folder in zip(PHASES[1:],('combat_reward_rl_optimized','constrained_shop_rl_1m')):
        with read(data/folder/'training.sqlite3') as db:
            # A uniform systematic sample of training completion positions throughout each run.
            cursor=db.execute("SELECT step,payload FROM episodes WHERE split='train' AND floor>=11 AND step % 20=7")
            while batch := cursor.fetchmany(256):
                for episode,payload in batch:
                    r=json.loads(payload)
                    for ex in r['shop_exits']:
                        floor=ex['floor']
                        if floor in (10,20):
                            slots=[(s['skill'],s['uses'],s['mana_cost']) for s in ex['slots']]
                            rows.append(feature_row(phase,episode,ex,floor,slots,r['floor'],r['outcome'],categories))
    df=pd.DataFrame(rows)
    skill=[c for c in df if ':' in c]
    df=pd.concat([df.drop(columns=skill),df[skill].fillna(0).astype('float32')],axis=1)
    df['group']=df.phase+':'+df.episode.astype(str)
    return df,skill


def metrics(y,p):
    pred=p>=.5
    return dict(roc_auc=roc_auc_score(y,p),average_precision=average_precision_score(y,p),
                balanced_accuracy=balanced_accuracy_score(y,pred),brier=brier_score_loss(y,p),
                **dict(zip(('tn','fp','fn','tp'),confusion_matrix(y,pred,labels=[0,1]).ravel())))


def classify(df,skill,out):
    rows, importance, coefficients = [],[],[]
    fig,axes = plt.subplots(1,2,figsize=(10,4))
    for floor in (10,20):
        eligible=df[(df.shop_floor==floor)&df.phase.ne('3B')].copy()
        eligible['y']=eligible.final.ge(floor+10)
        for split in ('group','temporal'):
            if split=='temporal' and floor!=10:
                continue
            work=eligible if split=='group' else eligible[eligible.phase.eq('3C')]
            if split=='group':
                tr,te=next(StratifiedGroupKFold(5,shuffle=True,random_state=SEED).split(
                    work,work.y,work.group))
                train,test=work.iloc[tr],work.iloc[te]
            else:
                train,test=work[work.episode<=800000],work[work.episode>800000]
            assert set(train.group).isdisjoint(test.group)
            for ablation,cols in {'A':STATS,'B':STATS+RESOURCES,'C':STATS+RESOURCES+skill}.items():
                for model in (DummyClassifier(strategy='prior'),LogisticRegression(max_iter=500),
                              RandomForestClassifier(n_estimators=80,max_depth=13,min_samples_leaf=8,
                                                     random_state=SEED,n_jobs=4)):
                    name=type(model).__name__
                    pipe=make_pipeline(ColumnTransformer([('features',StandardScaler(),cols)]),model)
                    cv=StratifiedGroupKFold(3,shuffle=True,random_state=SEED)
                    scores=cross_val_score(pipe,train,train.y,groups=train.group,cv=cv,scoring='roc_auc') if split=='group' else []
                    pipe.fit(train,train.y)
                    p=pipe.predict_proba(test)[:,1]
                    rows.append(dict(floor=floor,split=split,features=ablation,model=name,train=len(train),
                                     test=len(test),positive=test.y.sum(),cv_auc=np.mean(scores) if len(scores) else np.nan,
                                     **metrics(test.y,p)))
                    if floor==10 and split=='group' and ablation=='C':
                        fpr,tpr,_=roc_curve(test.y,p)
                        precision,recall,_=precision_recall_curve(test.y,p)
                        axes[0].plot(fpr,tpr,label=name)
                        axes[1].plot(recall,precision,label=name)
                        if name=='LogisticRegression':
                            coefficients=list(zip(cols,model.coef_[0]))
                        if name=='RandomForestClassifier':
                            # Test data only. Subsample for repeated permutation cost.
                            evaluation=test.sample(min(2000,len(test)),random_state=SEED)
                            perm=permutation_importance(pipe,evaluation[cols],evaluation.y,scoring='roc_auc',
                                                        n_repeats=3,random_state=SEED,n_jobs=1)
                            importance=list(zip(cols,perm.importances_mean,perm.importances_std))
    for ax,title,x,y in zip(axes,('ROC','Precision–recall'),('False-positive rate','Recall'),('True-positive rate','Precision')):
        ax.set(title=title,xlabel=x,ylabel=y)
        ax.legend(fontsize=7)
    save(fig,out,'classifier_curves')
    scores=pd.DataFrame(rows)
    scores.to_csv(out/'models.csv',index=False)
    pd.DataFrame(coefficients,columns=['feature','coefficient']).to_csv(out/'coefficients.csv',index=False)
    imp=pd.DataFrame(importance,columns=['feature','auc_drop','sd']).sort_values('auc_drop',ascending=False)
    imp.to_csv(out/'importance.csv',index=False)
    fig,ax=plt.subplots()
    imp.head(12).iloc[::-1].plot.barh(x='feature',y='auc_drop',legend=False,ax=ax)
    ax.set(title='Held-out permutation importance',xlabel='Mean ROC-AUC drop')
    save(fig,out,'importance')
    fig,ax=plt.subplots()
    scores[(scores.floor==10)&(scores.split=='group')].pivot(index='features',columns='model',values='roc_auc').plot.bar(ax=ax)
    ax.set(title='Floor 10 feature ablation',ylabel='Held-out ROC-AUC')
    save(fig,out,'ablation')


def cluster(df,skill,out,shared=False):
    work = df[df.shop_floor.eq(10) & (shared | df.phase.ne('3B'))].reset_index(drop=True).copy()
    groups = [RESOURCES, skill] if shared else [STATS, RESOURCES, skill]
    x=np.column_stack([StandardScaler().fit_transform(work[g])/np.sqrt(len(g)) for g in groups])
    candidates=[]
    for k in range(2,8):
        model=MiniBatchKMeans(n_clusters=k,n_init=5,random_state=SEED,batch_size=1024)
        labels=model.fit_predict(x)
        candidates.append((k,silhouette_score(x,labels,sample_size=min(2500,len(x)),random_state=SEED),labels))
    k,_,work['cluster']=max(candidates,key=lambda row:row[1])
    pca=PCA(n_components=2,random_state=SEED)
    xy=pca.fit_transform(x)
    pd.DataFrame({'component':[1,2],'explained_variance':pca.explained_variance_ratio_}).to_csv(out/'pca.csv',index=False)
    work['reached20']=work.final.ge(20)
    profiles=work.groupby('cluster').agg(n=('final','size'),mean_floor=('final','mean'),reach20=('reached20','mean'))
    fields = [field for group in groups for field in group]
    means=work.groupby('cluster')[fields].mean()
    profiles.join(means).to_csv(out/'cluster_profiles.csv')
    mix=pd.crosstab(work.phase,work.cluster,normalize='index')
    mix.to_csv(out/'cluster_phase_share.csv')
    sil=pd.DataFrame([(k,v) for k,v,_ in candidates],columns=['clusters','silhouette'])
    sil.to_csv(out/'silhouette.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,field in zip(axes,('cluster','phase')):
        for label, group in work.groupby(field):
            ax.scatter(*xy[group.index].T,s=3,alpha=.18,label=label,rasterized=True)
        ax.set(title='PCA by '+field,xlabel='PC 1',ylabel='PC 2')
        ax.legend(fontsize=7)
    save(fig,out,'pca')
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    sil.plot(x='clusters',y='silhouette',legend=False,ax=axes[0],title='Silhouette by cluster count')
    mix.plot.bar(stacked=True,ax=axes[1],title='Cluster share by phase')
    profiles.reach20.plot.bar(ax=axes[2],title='Floor 20 reach by cluster')
    save(fig,out,'cluster_results')
    fig,ax=plt.subplots(figsize=(9,4))
    fields = RESOURCES if shared else STATS + RESOURCES
    scaled=(means[fields]-work[fields].mean())/work[fields].std().replace(0,1)
    view=ax.imshow(scaled,aspect='auto',cmap='coolwarm')
    ax.set(xticks=range(len(fields)),xticklabels=fields,yticks=range(k),ylabel='Cluster',
           title='Cluster means relative to pooled builds')
    ax.tick_params(axis='x',rotation=75)
    fig.colorbar(view,ax=ax,label='Standard deviations')
    save(fig,out,'cluster_heatmap')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path('data'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--shared-only',action='store_true',help='Run resource and skill clustering across all three phases')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    if not (args.data/'skills.json').is_file():
        raise ValueError('Use the repository data directory with static skills and local run artifacts')
    if not args.shared_only:
        historical(args.data,args.output)
        print('Historical and paired analyses complete',flush=True)
    df,skill=build_data(args.data)
    if args.shared_only:
        cluster(df,skill,args.output,shared=True)
        print('Shared clustering complete',flush=True)
        return
    df.groupby(['phase','shop_floor']).agg(n=('final','size'),timeouts=('outcome',lambda x:x.eq('timeout').sum()),
        main_stats=('hp','count')).to_csv(args.output/'shop_coverage.csv')
    fields=STATS+RESOURCES
    df.groupby(['phase','shop_floor'])[fields].mean().to_csv(args.output/'shop_policy_means.csv')
    classify(df,skill,args.output)
    print('Supervised analysis complete',flush=True)
    cluster(df,skill,args.output)
    print('Clustering complete',flush=True)


if __name__=='__main__':
    main()
