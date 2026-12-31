"""Synthetic report files only: no native build or benchmark."""
import copy,json,pathlib,subprocess,sys,tempfile
script=pathlib.Path(__file__).with_name('summarize.py')
with tempfile.TemporaryDirectory() as td:
    root=pathlib.Path(td)
    plan=[]
    base={'status':'ok','hashes':dict(x='x',y='y',q='q',t='t',train_indices='tr',eval_indices='ev'),
        'actual_input_hashes':dict(train_values='x',eval_values='q',dtype='float64',format='C'),
        'metrics':{'average_precision':.5,'roc_auc':.75},'quality_pass':True,'prediction_sha256':'p','model_sha256':'m',
        'stages':{'fit':{'wall_ns':100,'cpu_ns':100},'first_batch_predict':{'wall_ns':100,'cpu_ns':100}},
        'ru_maxrss_bytes':100,'tree_count':3,'roundtrip_exact':True}
    def put(name,seed,report):
        i=dict(id=f'{name}-{seed}',name=name,case='binary',seed=seed,threads=1,budget=3,repeat=0,layout='C',weak=False)
        plan.append(i)
        (root/(i['id']+'.json')).write_text(json.dumps(report))
    faster=copy.deepcopy(base);faster['stages']['fit']['wall_ns']=50
    for seed in (1,2):
        put('drb',seed,base)
        put('fast',seed,faster)
        csr=copy.deepcopy(faster);csr['actual_input_hashes']['format']='csr'
        put('csr',seed,csr)
        if seed==2:
            diff=copy.deepcopy(faster);diff['hashes']['x']='different'
        else:diff=faster
        put('partial',seed,diff)
    invalid=copy.deepcopy(base);invalid['roundtrip_exact']=False;put('bad',1,invalid)
    missing=copy.deepcopy(faster);del missing['actual_input_hashes'];put('missing',1,missing)
    failed=copy.deepcopy(base);failed['status']='failed';put('failure',1,failed)
    unsupported=copy.deepcopy(base);unsupported['status']='unsupported';put('unsup',1,unsupported)
    (root/'plan.json').write_text(json.dumps({'trials':plan}))
    result=json.loads(subprocess.check_output([sys.executable,str(script),str(root)],text=True))
    groups={v['group'][0]:v for v in result['paired']}
    assert groups['fast']['comparable_pairs']==2 and groups['fast']['fit_speedup']['median']==2
    assert groups['csr']['comparable_pairs']==0 and groups['csr']['excluded_pairs']==2 and groups['csr']['fit_speedup'] is None
    assert groups['partial']['comparable_pairs']==1 and groups['partial']['fit_speedup']['median']==2
    assert groups['missing']['fit_speedup'] is None
    assert 'fit_speedup' not in groups['csr']['raw_pairs'][0]
    points={v['engine']:v for v in result['pareto'][0]['points']}
    assert ['fast',3] in points['drb']['dominated_by']
    assert ['csr',3] not in points['drb']['dominated_by']
    assert ['partial',3] not in points['drb']['dominated_by']
    failed={v['name'] for v in result['failed_or_unrun']}
    assert failed=={'bad','failure','unsup'}
    print('PASS: matched identity, CSR and missing identities excluded, mixed group ratios, zero comparable groups, Pareto identity and failure retention')
