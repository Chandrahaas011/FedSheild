"""Post hoc diagnostic on the 60 new splits. Compare exactly matched flows per pair."""
from experiments.rank_sensitivity import ROOT, RANKS, SOURCES, evaluate, save
from experiments.safe_resumption_common import uncertainty_aware_gate_passes, gate_passes
from statistics import mean
import json

def main():
    cases, lines, capped = [], [], []
    for path in sorted((ROOT/'runs').glob('*.json')):
        r=json.loads(path.read_text())
        s=r['safe_resumption']
        bank=s['actions']
        rows=list(evaluate(r))
        for rank in RANKS:
            w,p=[x for x in rows if x['rank']==rank and x['policy']=='pooled']
            def key(i):
                a=bank[i]
                b,f=a['label_budget'],-a['pooled_metrics']['macro_f1']
                return ({'Small':b,'F1':f,'Large':-b}[rank],b,a['efficiency']['serialized_model_bytes'],f,a['action'])
            for mode,check in [('Wilson',lambda *args: uncertainty_aware_gate_passes(*args)[0]),('Point',gate_passes)]:
                ids=[i for i,a in enumerate(bank) if a['label_budget']<=500 and check(a['pooled_metrics'],a['efficiency'],s['gate_criteria'])]
                idx=min(ids,key=key) if ids else None
                state=('P' if bank[idx]['final_audit_passed'] else 'F') if ids else 'W'
                capped.append(dict(source=r['dataset']['source'],seed=r['seed'],rank=rank,mode=mode,index=idx,state=state))
            if w['index'] is None or w['index']==p['index']:
                continue
            assert p['index'] is not None
            def errors(x):
                cm=bank[x['index']]['final_audit_metrics']['confusion_matrix']
                return cm[0][1],cm[1][0]
            u,v=errors(w)
            a,b=errors(p)
            cases.append(dict(source=r['dataset']['source'],seed=r['seed'],rank=rank,
                        change=w['state']+p['state'],before=w['budget'],after=p['budget'],fp=a-u,fn=b-v))
    save('substitutions.csv',cases)
    save('capped.csv',capped)
    for rank in RANKS:
        for src in SOURCES:
            g=[x for x in cases if x['rank']==rank and x['source']==src]
            if not g: continue
            line=[rank, 'UNSW' if src==SOURCES[0] else 'ToN',len(g),sum(x['fp']>0 for x in g),*[f"{mean(x[k] for x in g):+.1f}" for k in ('fp','fn')]]
            lines.append(' & '.join(map(str,line)).replace('+',r'$+$').replace('-',r'$-$')+r' \\')
        for mode in ('Wilson','Point'):
            h=[x for x in capped if x['rank']==rank and x['mode']==mode]
            print(rank,mode,[sum(x['state']==s for x in h) for s in 'PFW'])
    print(*lines,sep='\n')
    (ROOT/'burden.tex').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':
    main()
