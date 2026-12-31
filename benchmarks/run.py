#!/usr/bin/env python3
"""Generate an immutable plan then execute it serially. One fit per fresh process."""
import argparse,json,pathlib,random,sys,subprocess,hashlib,itertools,time,os
P=pathlib.Path(__file__).resolve().parent
M=json.loads((P/'matrix.json').read_text())
a=argparse.ArgumentParser(); a.add_argument('--config',type=pathlib.Path,required=True);a.add_argument('--out',type=pathlib.Path,required=True);a.add_argument('--execute',action='store_true'); a.add_argument('--max-trials',type=int)
x=a.parse_args();cfg=json.loads(x.config.read_text());x.out.mkdir(parents=True,exist_ok=True)
assert cfg['role'] in ('diagnostic','smoke')
assert 1<=cfg['repetitions']<=M['repetitions']
cases={w['id']:w for w in M['cases']}; plan=[]
for case,seed,threads,budget,rep in itertools.product(cfg['cases'],cfg['seeds'],cfg['threads'],cfg['budgets'],range(cfg['repetitions'])):
    assert case in cases and seed in M['seed_roles'][cfg['role']]
    order=list(cfg['engines']);rng=random.Random(f'DRB-bench-v1|{case}|{seed}|{threads}|{budget}|{rep}');rng.shuffle(order)
    # pair each engine within a block; for consecutive repeat reverse the original randomized order.
    if rep%2:
        other=list(cfg['engines']);random.Random(f'DRB-bench-v1|{case}|{seed}|{threads}|{budget}|{rep-1}').shuffle(other);order=other[::-1]
    for name in order:
        e=cfg['engines'][name]
        item=dict(case=case,seed=seed,threads=threads,budget=budget,repeat=rep,name=name,role=cfg['role'],engine=e['engine'],python=e['python'],sha=e.get('expected_extension_sha'),layout=cfg.get('layout','C'),weak=cfg.get('weak',False),csr=e.get('csr',False))
        # auto modes have no budget control, only one fit per seed/repetition/thread.
        if cases[case]['kind']!='binary' and e['engine'].startswith('drb') and budget!=cfg['budgets'][0]:continue
        item['id']=hashlib.sha256(json.dumps(item,sort_keys=True).encode()).hexdigest()[:20];plan.append(item)
manifest={'matrix_sha256':hashlib.sha256((P/'matrix.json').read_bytes()).hexdigest(),'worker_sha256':hashlib.sha256((P/'bench.py').read_bytes()).hexdigest(),'config_sha256':hashlib.sha256(x.config.read_bytes()).hexdigest(),'trials':plan}
q=x.out/'plan.json'; txt=json.dumps(manifest,indent=2)
if q.exists():assert q.read_text()==txt,'refusing changed frozen plan'
else:q.write_text(txt)
print(len(plan),'planned trials',flush=True)
if not x.execute:sys.exit(0)
done=0
for i in plan:
    dest=x.out/(i['id']+'.json');log=x.out/(i['id']+'.log');event=x.out/(i['id']+'.execution.json')
    if dest.exists() or event.exists():continue # preserve all failures and timeouts; explicitly new plan for retries
    if x.max_trials is not None and done>=x.max_trials:break
    cmd=[i['python'],str(P/'bench.py'),'--engine',i['engine'],'--case',i['case'],'--role',i['role'],'--seed',str(i['seed']),'--threads',str(i['threads']),'--budget',str(i['budget']),'--repeat',str(i['repeat']),'--layout',i['layout'],'--out',str(dest)]
    if i['sha']:cmd+=['--expected-extension-sha',i['sha']]
    if i['weak']:cmd+=['--weak']
    if i['csr']:cmd+=['--sparse-csr']
    if cfg.get('affinity'):
        # enforce only CPUs inside the actual available affinity set
        cpus=cfg['affinity'][:i['threads']]
        assert len(cpus)==i['threads'] and set(cpus)<=os.sched_getaffinity(0)
        cmd=['taskset','-c',','.join(map(str,cpus))]+cmd
    ts=time.time(); rc=None
    with log.open('x') as f:
        try:rc=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,timeout=min(cfg.get('timeout_seconds',300),M['limits']['timeout_seconds']),check=False).returncode
        except subprocess.TimeoutExpired:rc='timeout'
        except OSError as e:rc=str(e)
    event.write_text(json.dumps({'id':i['id'],'cmd':cmd,'exit':rc,'seconds':time.time()-ts}))
    done+=1;print(i['name'],i['case'],i['seed'],rc,flush=True)
