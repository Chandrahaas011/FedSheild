"""Pre-specified paired comparison of ranking rules. Run from the project root."""
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean, stdev
from experiments.safe_resumption_common import gate_passes, uncertainty_aware_gate_passes

ROOT = Path("results/ranking")
RANKS = ("Small", "F1", "Large")
POLICIES = ("selection_only", "nominated", "screen_all", "pooled")
NAMES = ("Selection", "Confirm", "Fallback", "Pool")
SOURCES = ("nf_unsw_nb15_v2", "nf_ton_iot_v2")


def decisions(bank, rank, margin):
    """No audit fields are passed to the selector."""
    def order(part):
        def key(a):
            budget = a["label_budget"]
            f = -a[part+"_metrics"]["macro_f1"]
            priority = {"Small": budget, "F1": f, "Large": -budget}[rank]
            return priority, budget, a["efficiency"]["serialized_model_bytes"], f, a["action"]
        return sorted((a for a in bank if a[part][margin]), key=key)
    eligible = order("validation")
    first = next(iter(eligible), None)
    confirm = first if first and first["shadow_validation"][margin] else None
    fallback = next((a for a in eligible if a["shadow_validation"][margin]), None)
    return [a["index"] if a else None for a in (first, confirm, fallback, next(iter(order("pooled")), None))]


def evaluate(record):
    study = record["safe_resumption"]
    actions = study["actions"]
    assert len(actions) == 7
    bank = []
    for index, a in enumerate(actions):
        b = {k:a[k] for k in ("label_budget", "action", "efficiency")}
        b["index"] = index
        for part, field in (("validation","selection_validation_passed"),
                            ("shadow_validation","shadow_validation_passed"),("pooled","pooled_passed")):
            b[part+"_metrics"] = a[part+"_metrics"]
            args = a[part+"_metrics"],a["efficiency"],study["gate_criteria"]
            wilson = uncertainty_aware_gate_passes(*args)[0]
            assert wilson == a[field]
            b[part] = {"Wilson":wilson, "Point":gate_passes(*args)}
        bank.append(b)
    locked = {(rank, mode):decisions(bank, rank, mode) for rank in RANKS for mode in ("Wilson","Point")}
    for policy, i in zip(POLICIES, locked["Small","Wilson"]):
        old = study["policy_comparison"][policy]
        assert (old["action"],old["label_budget"]) == ((actions[i]["action"], actions[i]["label_budget"]) if i is not None else (None,None))
    for (rank, mode), choices in locked.items():
        for policy, i in zip(POLICIES,choices):
            row = dict(source=record["dataset"]["source"],seed=record["seed"],policy=policy,
                       rank=rank,mode=mode,index=i,budget=None,action=None,state="W",f1=None,fpr=None,
                       upper=None,point_fail=0,latency=None)
            if i is not None:
                a = actions[i]
                m = a["final_audit_metrics"]
                args = m, a["efficiency"], study["gate_criteria"]
                passed, upper = uncertainty_aware_gate_passes(*args)
                assert passed == a["final_audit_passed"]
                row.update(action=a["action"], budget=a["label_budget"], state="P" if passed else "F",
                           f1=m["macro_f1"], fpr=m["false_positive_rate"], upper=upper,
                           point_fail=int(not gate_passes(*args)), latency=a["efficiency"]["single_record_latency_ms_p95"])
            yield row


def save(name, rows):
    with (ROOT/name).open("w",newline="") as f:
        out = csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def main():
    records = [json.loads(p.read_text()) for p in sorted((ROOT/"runs").glob("*.json"))]
    assert len(records)==60 and {(r["dataset"]["source"],r["seed"]) for r in records} == {
        (s,i) for s in SOURCES for i in range(3000,3030)}
    rows = [x for r in records for x in evaluate(r)]
    save("decisions.csv",rows)
    summaries,paired,table,transitions,directions = [],[],[],[],[]
    for rank in RANKS:
        for policy,label in zip(POLICIES,NAMES):
            for source in ("both",*SOURCES):
                pair = []
                cells = [rank,label]
                for mode in ("Wilson","Point"):
                    group = [r for r in rows if r["policy"]==policy and r["rank"]==rank and
                             r["mode"]==mode and source in ("both",r["source"])]
                    pair.append(group)
                    c = Counter(r["state"] for r in group)
                    approved = [r for r in group if r["state"]!="W"]
                    stat = dict(rank=rank,policy=policy,source=source,mode=mode,passed=c["P"],failed=c["F"],
                                withheld=c["W"],point_fail=sum(r["point_fail"] for r in approved),
                                f1=mean(r["f1"] for r in approved),sd=stdev(r["f1"] for r in approved),
                                budget=mean(r["budget"] for r in approved),
                                p95_mean=mean(r["latency"] for r in approved))
                    summaries.append(stat)
                    cells.extend([str(c["P"]),str(c["F"]),str(c["W"])])
                changes = Counter()
                for w,p in zip(*pair):
                    assert (w["seed"],w["source"]) == (p["seed"],p["source"])
                    if w["index"] != p["index"]:
                        changes[w["state"]+p["state"]] += 1
                paired.append(dict(rank=rank,policy=policy,source=source,**{k:changes[k] for k in
                    ("WP","WF","PW","FW","PP","PF","FP","FF")}))
                if source=="both":
                    table.append(" & ".join(cells)+r" \\")
                    if policy=="pooled":
                        transitions.append(" & ".join([rank]+[str(changes[k]) for k in ("WP","WF","PP","PF","FP","FF")])+r" \\")
                elif policy=="pooled":
                    cells[1] = "UNSW" if source==SOURCES[0] else "ToN"
                    directions.append(" & ".join(cells)+r" \\")
    save("summary.csv",summaries)
    save("pairs.csv",paired)
    for name,lines in (("rankrows",table),("rankchanges",transitions),("rankdirections",directions)):
        (ROOT/(name+".tex")).write_text("\n".join(lines)+"\n")
    print(*table,*transitions,*directions,sep="\n")


if __name__ == "__main__":
    main()
