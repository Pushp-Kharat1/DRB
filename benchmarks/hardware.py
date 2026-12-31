#!/usr/bin/env python3
"""Collect portable descriptive host identity; no instruction-forcing or qualification claim."""
import os,platform,pathlib,json,sys,shutil,argparse
p=argparse.ArgumentParser();p.add_argument('--out',type=pathlib.Path,required=True);a=p.parse_args()
def read(path):
    try:return pathlib.Path(path).read_text()
    except OSError:return None
cpu=read('/proc/cpuinfo')
r=dict(platform=platform.platform(),machine=platform.machine(),python=sys.version,logical_cpu_count=os.cpu_count(),available_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None)
if cpu:
    blocks=[b for b in cpu.split('\n\n') if b.strip()]
    info=[]
    for b in blocks:
        d=dict(x.split(':',1) for x in b.splitlines() if ':' in x);info.append({k.strip():v.strip() for k,v in d.items()})
    r['reported_model_names']=sorted({i.get('model name','unknown') for i in info})
    r['reported_feature_flags_union']=sorted(set(f for i in info for f in (i.get('flags') or i.get('Features') or '').split()))
    r['reported_package_core_pairs']=sorted({(i['physical id'],i['core id']) for i in info if 'physical id' in i and 'core id' in i})
r['linux_perf_binary_present']=bool(shutil.which('perf'))
r['linux_perf_event_paranoid']=read('/proc/sys/kernel/perf_event_paranoid')
r['cgroup_cpu_max']=read('/sys/fs/cgroup/cpu.max')
r['cgroup_memory_max']=read('/sys/fs/cgroup/memory.max')
r['meminfo']=read('/proc/meminfo')
r['qualification']='Metadata only; no ISA execution verification, physical-core count, topology attestation, effective memory bandwidth or PMU access established.'
a.out.parent.mkdir(parents=True,exist_ok=True)
with a.out.open('x') as f:json.dump(r,f,indent=2)
print(a.out)
