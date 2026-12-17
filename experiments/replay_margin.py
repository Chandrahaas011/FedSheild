"""Paired admission-margin ablation with a fixed audit."""
import csv
import json
from math import floor, sqrt
from pathlib import Path
from statistics import mean, stdev

from experiments.safe_resumption_common import gate_passes, uncertainty_aware_gate_passes, wilson_upper_bound

ROOT = Path("results/revision")
POLICIES = ("selection_only", "nominated", "screen_all", "pooled")


def choose(actions, criteria, margin):
    def accepts(a, role):
        args = a[role + "_metrics"], a["efficiency"], criteria
        return uncertainty_aware_gate_passes(*args)[0] if margin else gate_passes(*args)

    def rank(role):
        return sorted((a for a in actions if accepts(a, role)),
                      key=lambda a: (a["label_budget"], a["efficiency"]["serialized_model_bytes"],
                                     -a[role + "_metrics"]["macro_f1"], a["action"]))

    eligible = rank("validation")
    first = next(iter(eligible), None)
    confirmed = [a for a in eligible if accepts(a, "shadow_validation")]
    return dict(selection_only=first, nominated=first if first in confirmed else None,
                screen_all=next(iter(confirmed), None), pooled=next(iter(rank("pooled")), None))


def replay(record):
    study = record["safe_resumption"]
    criteria = study["gate_criteria"]
    actions = study["actions"]
    assert len(actions) == 7
    choices = {m: choose(actions, criteria, m == "Wilson") for m in ("Wilson", "Point")}
    for mode, winners in choices.items():
        for policy, a in winners.items():
            row = dict(source=record["dataset"]["source"], seed=record["seed"], mode=mode,
                       policy=policy, action="", budget="", state="withheld", point_failure=False,
                       f1="", fpr="", upper="")
            if a:
                audit = a["final_audit_metrics"]
                args = audit, a["efficiency"], criteria
                passed, upper = uncertainty_aware_gate_passes(*args)
                row.update(action=a["action"], budget=a["label_budget"],
                           state="passed" if passed else "failed", point_failure=not gate_passes(*args),
                           f1=audit["macro_f1"], fpr=audit["false_positive_rate"], upper=upper)
            if mode == "Wilson":
                actual = study["policy_comparison"][policy]
                assert (actual["action"] or "", actual["label_budget"] if a else "", actual["unsafe_resumption"]) == (
                    row["action"], row["budget"], row["state"] == "failed")
            yield row


def cutoff(n):
    """Largest integer FP count passing the specified Wilson endpoint."""
    k = floor(.1*n - 1.959963984540054 * sqrt(.09*n))
    assert wilson_upper_bound(k, n) <= .1 < wilson_upper_bound(k+1, n)
    return k


def thresholds(records):
    lines = []
    for target in sorted({r["dataset"]["target"] for r in records}):
        sizes = {tuple(r["dataset"]["class_counts"][k]["0"] for k in
                       ("target_validation", "target_shadow_validation", "target_audit"))
                 for r in records if r["dataset"]["target"] == target}
        ((n, shadow, audit),) = sizes
        assert n == shadow
        label = "UNSW" if "unsw" in target else "ToN"
        cells = [f"{cutoff(count)}/{count}" for count in (n, 2*n, audit)]
        lines.append(" & ".join([label, *cells]) + r" \\")
    Path("paper/shadow_policy/cutoffs.tex").write_text("\n".join(lines)+"\n")


def main():
    Path("paper/shadow_policy").mkdir(parents=True, exist_ok=True)
    rows = []
    for block, start in (("repeat", 1000), ("fresh", 2000)):
        records = [json.loads(p.read_text()) for p in sorted((ROOT / block / "runs").glob("*.json"))]
        expected = {(s, i) for s in ("nf_unsw_nb15_v2", "nf_ton_iot_v2") for i in range(start, start+20)}
        assert len(records) == 40 and {(r["dataset"]["source"], r["seed"]) for r in records} == expected
        for record in records:
            if block == "repeat":
                old = json.loads((Path("results/validation_budget/runs") / (record["experiment_id"]+".json")).read_text())
                assert list(replay(old)) == list(replay(record))
            rows.extend(dict(block=block, **item) for item in replay(record))
    thresholds(records)  # last block, fresh splits
    with (ROOT/"paired.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    lines = []
    for i, policy in enumerate(POLICIES):
        label = ("Selection only", "Confirm one", "Screen all", "Pooled")[i]
        cells = [label]
        for mode in ("Wilson", "Point"):
            group = [r for r in rows if r["block"] == "fresh" and r["policy"] == policy and r["mode"] == mode]
            f1 = [r["f1"] for r in group if r["state"] != "withheld"]
            counts = [sum(r["state"] == s for r in group) for s in ("passed", "failed", "withheld")]
            direct = sum(r["point_failure"] for r in group)
            summary[policy+"_"+mode] = dict(passed=counts[0], failed=counts[1], withheld=counts[2],
                point_failures=direct, mean=mean(f1), sd=stdev(f1))
            cells.extend(map(str, [*counts, direct]))
            if mode == "Wilson":
                original = group
            else:
                changes = [(x,y) for x,y in zip(original,group) if (x["action"],x["budget"]) != (y["action"],y["budget"])]
                if policy == "pooled":
                    pooled_changes = changes
                summary[policy+"_changes"] = dict(total=len(changes), added=sum(x["state"]=="withheld" for x,y in changes),
                    transitions=[(x["state"],y["state"]) for x,y in changes])
        lines.append(" & ".join(cells)+r" \\")
    (ROOT/"summary.json").write_text(json.dumps(summary, indent=2))
    Path("paper/shadow_policy/margins.tex").write_text("\n".join(lines)+"\n")
    switches = []
    for x, y in pooled_changes:
        assert (x["source"], x["seed"]) == (y["source"], y["seed"])
        direction = "ToN" if "ton" in x["source"] else "UNSW"
        prior = str(x["budget"] or "--")
        switches.append(f'{direction} & {x["seed"]} & {prior} & {y["budget"]} & '
                        f'{y["fpr"]:.4f} & {y["upper"]:.4f} & {y["state"].title()}' + r" \\")
    Path("paper/shadow_policy/switches.tex").write_text("\n".join(switches)+"\n")
    print("Verified repeat and fresh runs")
    print(*lines, sep="\n")


if __name__ == "__main__":
    main()
