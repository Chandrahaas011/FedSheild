"""Verify the locked validation-budget cohort and generate the manuscript assets."""
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from experiments.safe_resumption_common import uncertainty_aware_gate_passes

ROOT = Path("results/validation_budget")
PAPER = Path("paper/shadow_policy")
POLICIES = {"selection_only": "Selection only", "nominated": "Confirm one",
            "screen_all": "Screen all", "pooled": "Pooled"}
SOURCES = {"nf_unsw_nb15_v2": "UNSW to ToN", "nf_ton_iot_v2": "ToN to UNSW"}


def summarize():
    PAPER.mkdir(parents=True, exist_ok=True)
    records = [json.loads(p.read_text()) for p in sorted((ROOT / "runs").glob("*.json"))]
    keys = [(r["dataset"]["source"], r["seed"]) for r in records]
    wanted = {(src, seed) for src in SOURCES for seed in range(1000, 1020)}
    assert len(records) == len(wanted) and set(keys) == wanted
    states = {}
    rows = []
    pairs = Counter()
    cases = []
    missed = Counter()
    workload = Counter()
    failures = []
    for r in records:
        src, seed = r["dataset"]["source"], r["seed"]
        study = r["safe_resumption"]
        policies = study["policy_comparison"]
        actions = study["actions"]
        assert len(actions) == 7 and len(policies) == 4
        for a in actions:
            pooled = a["pooled_metrics"]
            cm = lambda m: np.array(a[m]["confusion_matrix"])
            assert np.array_equal(cm("pooled_metrics"), cm("validation_metrics") + cm("shadow_validation_metrics"))
            passed, upper = uncertainty_aware_gate_passes(pooled, a["efficiency"], study["gate_criteria"])
            assert passed == a["pooled_passed"] and upper == a["pooled_fpr_upper"]
        ordered = sorted((a for a in actions if a["pooled_passed"]), key=lambda a: (
            a["label_budget"], a["efficiency"]["serialized_model_bytes"],
            -a["pooled_metrics"]["macro_f1"], a["action"]))
        expected = (ordered[0]["action"], ordered[0]["label_budget"]) if ordered else (None, None)
        assert expected == (policies["pooled"]["action"], policies["pooled"]["label_budget"])
        eligible = sorted((a for a in actions if a["selection_validation_passed"]), key=lambda a: (
            a["label_budget"], a["efficiency"]["serialized_model_bytes"],
            -a["validation_metrics"]["macro_f1"], a["action"]))
        first_pass = next((i for i,a in enumerate(eligible,1) if a["shadow_validation_passed"]), len(eligible))
        workload.update({"ranked": first_pass, "eligible": len(eligible), "confirm": int(bool(eligible)),
                         "exhaustive": len(actions)})
        for name, d in policies.items():
            chosen = [a for a in actions if (a["action"], a["label_budget"]) == (d["action"], d["label_budget"])]
            assert bool(chosen) == d["gate_passed"]
            if chosen:
                passed, _ = uncertainty_aware_gate_passes(chosen[0]["final_audit_metrics"],
                            chosen[0]["efficiency"], study["gate_criteria"])
                assert passed == d["final_audit_passed"] and passed != d["unsafe_resumption"]
            state = "withheld" if not chosen else ("passed" if passed else "failed")
            if not chosen and any(a["final_audit_passed"] for a in actions):
                missed[name] += 1
            if state == "failed":
                a = chosen[0]
                failures.append(dict(source=src,seed=seed,policy=name, budget=a["label_budget"],
                                     pooled_upper=a["pooled_fpr_upper"], audit_upper=a["final_audit_fpr_wilson_upper_95"],
                                     audit_rate=a["final_audit_metrics"]["false_positive_rate"]))
            states[src,seed,name] = state
            rows.append(dict(source=src,seed=seed,policy=name,state=state,action=d["action"],budget=d["label_budget"]))
        pair = (states[src,seed,"pooled"], states[src,seed,"nominated"])
        pairs[pair] += 1
        if pair[0] != pair[1] or policies["pooled"]["label_budget"] != policies["nominated"]["label_budget"]:
            cases.append(dict(source=src, seed=seed, pooled=pair[0], confirm=pair[1],
                              pooled_budget=policies["pooled"]["label_budget"], confirm_budget=policies["nominated"]["label_budget"]))
    with (ROOT/"decisions.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    table = []
    totals = {}
    for name, label in POLICIES.items():
        cells = []
        for src in SOURCES:
            outcomes = [states[src,seed,name] for seed in range(1000,1020)]
            cells.extend([str(sum(x != "withheld" for x in outcomes)),str(outcomes.count("passed")),str(outcomes.count("failed"))])
        counts=Counter(r["state"] for r in rows if r["policy"]==name)
        totals[name]=dict(counts)
        table.append(" & ".join([label]+cells)+r" \\")
    (PAPER/"budget_rows.tex").write_text(r"\newcommand{\budgetRows}{%"+"\n"+"\n".join(table)+"%\n}\n")
    summary = dict(runs=len(records), totals=totals, pooled_vs_confirm={f"{a}/{b}":n for (a,b),n in pairs.items()}, cases=cases, available_when_withheld=dict(missed), shadow_checks=dict(workload), failures=failures)
    (ROOT/"summary.json").write_text(json.dumps(summary,indent=2))
    colors=["#e4e7e9","#247365","#ac4a26"]
    names=["withheld","passed","failed"]
    fig,axes=plt.subplots(2,1,figsize=(7,3.05),sharex=True)
    for ax,(src,label) in zip(axes,SOURCES.items()):
        grid=[[names.index(states[src,seed,p]) for seed in range(1000,1020)] for p in POLICIES]
        ax.imshow(grid,cmap=ListedColormap(colors),vmin=0,vmax=2,aspect="auto",interpolation="nearest")
        for row, col in np.argwhere(np.asarray(grid) == 2):
            ax.text(col, row, "×", color="white", ha="center", va="center", fontsize=9)
        ax.set_yticks(range(4),list(POLICIES.values()),fontsize=8)
        ax.set_title(label,loc="left",fontsize=9,fontweight="bold",pad=3)
        ax.set_xticks(np.arange(-.5,20),minor=True);ax.set_yticks(np.arange(-.5,4),minor=True)
        ax.grid(which="minor",color="white",linewidth=1)
        ax.tick_params(which="both",length=0)
        for spine in ax.spines.values(): spine.set_visible(False)
    axes[-1].set_xticks(range(0,20,2),[str(i) for i in range(1000,1020,2)],fontsize=8)
    axes[-1].set_xlabel("Split seed",fontsize=8)
    fig.legend([Patch(color=c) for c in colors],["Withheld","Resumed, audit passed","Resumed, audit failed"],
               ncol=3,loc="lower center",frameon=False,fontsize=8)
    fig.subplots_adjust(left=.15,right=.99,top=.90,bottom=.26,hspace=.46)
    with plt.rc_context({"pdf.fonttype": 42}):
        fig.savefig(PAPER/"validation_budget.pdf",bbox_inches="tight",pad_inches=.04)
    plt.close(fig)


if __name__ == "__main__":
    summarize()
