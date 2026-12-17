"""Cross-check the quantitative statements in the final replication section."""
import csv
import json
from pathlib import Path
from collections import Counter
from experiments.replay_margin import ROOT, replay, gate_passes, uncertainty_aware_gate_passes


def main():
    rows = list(csv.DictReader((ROOT / 'paired.csv').open(encoding='utf8')))
    assert len(rows) == 640
    fresh = [r for r in rows if r['block'] == 'fresh']
    by_policy = {}
    for policy in ('selection_only', 'nominated', 'screen_all', 'pooled'):
        def index(mode):
            return {(r['source'], r['seed']): r for r in fresh if r['policy'] == policy and r['mode'] == mode}
        w, p = index('Wilson'), index('Point')
        assert len(w) == 40 and w.keys() == p.keys()
        by_policy[policy] = w
        changes = Counter((w[k]['state'],p[k]['state']) for k in w
                          if (w[k]['budget'],w[k]['action']) != (p[k]['budget'],p[k]['action']))
        print(policy, changes)
        if policy == 'pooled':
            assert changes == {('passed','failed'):5, ('passed','passed'):2, ('withheld','passed'):2}
            assert all(w[k]['budget']=='2000' and p[k]['budget'] in ('100','500') for k in w
                       if w[k]['budget'] and w[k]['budget']!=p[k]['budget'])
            assert sum(r['point_failure']=='True' for r in p.values()) == 2
        if policy == 'nominated':
            assert sum(v for (x,y),v in changes.items() if x=='withheld') == 12
            assert [k for k in w if w[k]['budget'] and not p[k]['budget']] == [('nf_unsw_nb15_v2','2012')]
    fallback = [k for k,r in by_policy['screen_all'].items()
                if r['budget'] and not by_policy['nominated'][k]['budget']]
    print('Additional approvals', fallback)
    assert len(fallback)==6 and all('unsw' in k[0] for k in fallback)
    record = json.loads(next((ROOT/'fresh/runs').glob('*_nf_unsw*to*2012.json')).read_text())
    study = record['safe_resumption']
    for a in study['actions']:
        if a['action'] != 'compact_retraining':
            continue
        for part in ('validation', 'shadow_validation'):
            args = a[part+'_metrics'], a['efficiency'], study['gate_criteria']
            print('UNSW 2012', a['label_budget'], part, args[0]['false_positive_rate'],
                  uncertainty_aware_gate_passes(*args), gate_passes(*args))
    for path in Path('results/validation_budget/runs').glob('*.json'):
        for r in replay(json.loads(path.read_text())):
            if r['mode']=='Wilson' and r['state']=='failed':
                assert not r['point_failure']
                print('Earlier failure',r)
    print('All paired checks passed')


if __name__ == '__main__':
    main()
