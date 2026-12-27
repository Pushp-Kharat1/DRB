#!/usr/bin/env python3
import argparse,pathlib,json,collections,statistics,math
import numpy as np
a=argparse.ArgumentParser();a.add_argument('directory',type=pathlib.Path);a.add_argument('--baseline',default='drb');x=a.parse_args()
plan=json.loads((x.directory/'plan.json').read_text())['trials']; rows=[];fail=[]
for i in plan:
    p=x.directory/(i['id']+'.json');e=x.directory/(i['id']+'.execution.json')
    if not p.exists():
        fail.append(i|{'status':'no_result','execution':json.loads(e.read_text()) if e.exists() else None});continue
    r=json.loads(p.read_text())
    if r['status']!='ok':fail.append(i|{'status':r['status'],'error':r.get('error')});continue
    rows.append(i|{'r':r})
def stats(v):
    if not v:return None
    v=np.asarray(v);return dict(n=len(v),median=float(np.median(v)),q25=float(np.quantile(v,.25)),q75=float(np.quantile(v,.75)),min=float(v.min()),max=float(v.max()))
def block(i):return tuple(i[k] for k in ('case','seed','threads','budget','repeat','layout','weak'))
base={block(i):i for i in rows if i['name']==x.baseline};paired=collections.defaultdict(list);group=collections.defaultdict(list)
for i in rows:
    group[(i['name'],i['case'],i['threads'],i['budget'],i['layout'],i['weak'])].append(i)
    b=base.get(block(i))
    if b and i['name']!=x.baseline:
        u,v=b['r'],i['r'];same_input=u['hashes']==v['hashes']
        paired[(i['name'],i['case'],i['threads'],i['budget'],i['layout'],i['weak'])].append({'seed':i['seed'],'repeat':i['repeat'],'same_input':same_input,'prediction_exact':u['prediction_sha256']==v['prediction_sha256'],'model_exact':u.get('model_sha256') is not None and u.get('model_sha256')==v.get('model_sha256'),'fit_speedup':u['stages']['fit']['wall_ns']/v['stages']['fit']['wall_ns'],'prediction_speedup':u['stages']['first_batch_predict']['wall_ns']/v['stages']['first_batch_predict']['wall_ns']})
summary=[]
for k,vs in group.items():
    s={'group':k,'n':len(vs),'quality_reached':sum(v['r']['quality_pass'] for v in vs)}
    for name in ['fit','first_batch_predict','serialize','restore']:
        s[name]={j:stats([v['r']['stages'][name][j] for v in vs if name in v['r']['stages']]) for j in ['wall_ns','cpu_ns']}
    s['rss_bytes']=stats([v['r']['ru_maxrss_bytes'] for v in vs])
    s['quality']={m:stats([v['r']['metrics'][m] for v in vs if m in v['r']['metrics']]) for m in {m for v in vs for m in v['r']['metrics']}}
    s['tree_count']=stats([v['r']['tree_count'] for v in vs if 'tree_count' in v['r']])
    summary.append(s)
pairs=[]
for k,v in paired.items():
    s={'group':k,'raw_pairs':v}
    # Seed-block bootstrap, preserves dependent repetitions under the same data seed.
    seeds=sorted(set(q['seed'] for q in v));rng=np.random.default_rng(17399)
    for key in ('fit_speedup','prediction_speedup'):
        per=[np.median([q[key] for q in v if q['seed']==seed]) for seed in seeds]
        s[key]=stats(per)
        s[key]['seed_block_bootstrap_95']=[float(z) for z in np.quantile(np.median(rng.choice(per,(2000,len(per)),replace=True),axis=1),[.025,.975])] if len(per)>=3 else None
    pairs.append(s)
# earliest quality-attaining measured budget; report thresholds not reached. No interpolation or continuation cost claim.
ttq=[]
for key in sorted(set((i['name'],i['case'],i['seed'],i['threads'],i['repeat']) for i in rows)):
    rr=[i for i in rows if tuple(i[k] for k in ('name','case','seed','threads','repeat'))==key and i['r']['quality_pass']]
    best=min(rr,key=lambda i:i['r']['stages']['fit']['wall_ns']) if rr else None
    ttq.append({'group':key,'reached':bool(best),'sampled_budget_fastest':best['budget'] if best else None,'observed_fit_ns':best['r']['stages']['fit']['wall_ns'] if best else None})
# Descriptive Pareto over median quality, time, inference latency, peak RSS.
# Compare only same case/thread/layout/weak and exact same observed seed/repetition cells.
fronts=[]
for key in sorted(set((i['case'],i['threads'],i['layout'],i['weak']) for i in rows)):
    cells=[i for i in rows if tuple(i[k] for k in ('case','threads','layout','weak'))==key]
    combos=collections.defaultdict(list)
    for i in cells:combos[(i['name'],i['budget'])].append(i)
    points=[]
    for k,vs in combos.items():
        def obj(i):
            r=i['r'];m=r['metrics'];quality= -m['average_precision'] if 'average_precision' in m else -m['accuracy'] if 'accuracy' in m else m['rmse']
            return [quality,r['stages']['fit']['wall_ns'],r['stages']['first_batch_predict']['wall_ns'],r['ru_maxrss_bytes']]
        points.append({'engine':k[0],'budget':k[1],'seed_repeats':sorted((v['seed'],v['repeat']) for v in vs),'objectives':np.median([obj(v) for v in vs],axis=0).tolist()})
    for u in points:
        u['dominated_by']=[(v['engine'],v['budget']) for v in points if v is not u and v['seed_repeats']==u['seed_repeats'] and all(a<=b for a,b in zip(v['objectives'],u['objectives'])) and any(a<b for a,b in zip(v['objectives'],u['objectives']))]
    fronts.append({'group':key,'objectives':'minimize negative AP or negative accuracy or RMSE, fit wall ns, first batch wall ns, process lifetime peak RSS','points':points})
print(json.dumps({'pareto':fronts,'planned':len(plan),'successful':len(rows),'failed_or_unrun':fail,'summary':summary,'paired':pairs,'sampled_time_to_quality':ttq},indent=2))
