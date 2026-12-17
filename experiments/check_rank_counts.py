"""Independent cross-check of the main paper counts from saved choices and matrices."""
from pathlib import Path
from collections import Counter
from statistics import NormalDist
import csv,json,math
d=Path('results/ranking')
def upper(k,n):
    p=k/n
    z=NormalDist().inv_cdf(.975)
    return (p+z*z/(2*n)+z*math.sqrt(p*(1-p)/n+z*z/(4*n*n)))/(1+z*z/n)
def check(a,field,margin=True):
    m=a[field+'_metrics']
    (tn,fp),(fn,tp)=m['confusion_matrix']
    f=tp/(2*tp+fn+fp)+tn/(2*tn+fn+fp)
    assert abs(f-m['macro_f1'])<1e-9
    return (f>=.8 and tp/(tp+fn)>=.8 and fp/(tn+fp)<=.1 and m['ece_15']<=.1
        and a['efficiency']['serialized_model_bytes']<=1048576 and a['efficiency']['single_record_latency_ms_p95']<=5
        and (not margin or upper(fp,tn+fp)<=.1))
runs={}
for file in (d/'runs').glob('*.json'):
    r=json.loads(file.read_text())
    k=(r['dataset']['source'],str(r['seed']))
    acts=r['safe_resumption']['actions']
    for a in acts:
        for field,flag in [('validation','selection_validation_passed'),('shadow_validation','shadow_validation_passed'),('pooled','pooled_passed'),('final_audit','final_audit_passed')]:
            assert check(a,field)==a[flag]
    runs[k]=acts
assert len(runs)==60
print(len(runs)*7*4,'gate evaluations agree with reconstructed scores and Wilson limits')
for n in [1322,2644]:
    print('Phase I threshold',n,max(k for k in range(n) if upper(k,n)<=.10))
rows=list(csv.DictReader((d/'decisions.csv').open()))
assert len(rows)==len(set((r['source'],r['seed'],r['policy'],r['rank'],r['mode']) for r in rows))==1440
for row in rows:
    bank=runs[row['source'],row['seed']]
    def order(a):
        b=a['label_budget']
        f=-a['pooled_metrics' if row['policy']=='pooled' else 'validation_metrics']['macro_f1']
        return ({'Small':b,'F1':f,'Large':-b}[row['rank']],b,a['efficiency']['serialized_model_bytes'],f,a['action'])
    idx=sorted(range(7),key=lambda i:order(bank[i]))
    fun=lambda i,field:check(bank[i],field,row['mode']=='Wilson')
    if row['policy']=='pooled':idx=[i for i in idx if fun(i,'pooled')]
    else:
        idx=[i for i in idx if fun(i,'validation')]
        if row['policy']=='nominated':idx=idx[:1]
        if row['policy']!='selection_only':idx=[i for i in idx if fun(i,'shadow_validation')]
    assert row['index']==(str(idx[0]) if idx else '')
    assert row['state']==('W' if not idx else 'P' if check(bank[idx[0]],'final_audit') else 'F')
print(len(rows),'decisions verified independently')
for i in [0,2,4,6]:
    print('Fixed model',i,sum(check(bank[i],'final_audit') for bank in runs.values()))
g=runs['nf_unsw_nb15_v2','3006']
print('3006 alert delta',g[2]['final_audit_metrics']['confusion_matrix'][0][1]-g[6]['final_audit_metrics']['confusion_matrix'][0][1])
for rank in ['Small','F1','Large']:
    sub=[r for r in csv.DictReader((d/'substitutions.csv').open()) if r['rank']==rank]
    print(rank,len(sub),'substitutions',sum(int(r['fp'])>0 for r in sub),'more FP',sum(int(r['fn'])>0 for r in sub),'more FN')
    print(Counter(r['change'] for r in sub))
    for mode in ['Wilson','Point']:
        print(mode,Counter(r['state'] for r in rows if r['rank']==rank and r['mode']==mode and r['policy']=='pooled'))
