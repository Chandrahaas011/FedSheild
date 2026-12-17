"""Check the pooled contrast on saved, earlier fits. Do not tune on the new data."""
from experiments.rank_sensitivity import ROOT, RANKS, evaluate, save, SOURCES
from pathlib import Path
from collections import Counter
import json

def main():
    rows, table = [], []
    for start, folder in [(1000,'revision/repeat'),(2000,'revision/fresh'),(3000,'ranking')]:
        records=[json.loads(f.read_text()) for f in sorted((Path('results')/folder/'runs').glob('*.json'))]
        n = 30 if start==3000 else 20
        assert len(records)==2*n and {(r['dataset']['source'],r['seed']) for r in records}=={(s,i) for i in range(start,start+n) for s in SOURCES}
        actions = [r['safe_resumption']['actions'] for r in records]
        controls = [sum(next(a['final_audit_passed'] for a in bank if a['label_budget']==b and a['action'] in ('no_adaptation','compact_retraining')) for bank in actions) for b in (0,100,500,2000)]
        vals=[x for r in records for x in evaluate(r) if x['policy']=='pooled']
        for rank in RANKS:
            w,p = [[x for x in vals if x['rank']==rank and x['mode']==m] for m in ('Wilson','Point')]
            delta=Counter(x['state']+y['state'] for x,y in zip(w,p) if x['index']!=y['index'])
            assert not delta['PW'] and not delta['FW']
            counts=[sum(x['state']==s for x in g) for g in (w,p) for s in 'PFW']
            print(start,rank,counts,delta,controls)
            rows.extend(w+p)
            table.append(' & '.join(map(str,[start,rank,*counts,controls[-1]]))+r' \\')
        if start==3000:
            for r in records[::30]:
                print(r['dataset']['source'],r['dataset']['class_counts'],r['dataset']['rows'])
            print(Counter((v['rank'],v['mode'],v['action'],v['budget']) for v in vals))
    save('history.csv',rows)
    (ROOT/'history.tex').write_text('\n'.join(table)+'\n')

if __name__=='__main__':
    main()
