"""Generate the paired recovery tables and figure from saved run JSON."""
from __future__ import annotations

import csv
import json
import statistics as stats
from pathlib import Path

from scipy.stats import binomtest

ROOT = Path("results/shadow_policy")
POLICIES = {"selection_only": "Selection only", "screen_all": "Screen all", "nominated": "Confirm one"}
COHORTS = {"clean": set(range(40, 50)), "noisy": set(range(40, 45))}
SOURCES = {"nf_unsw_nb15_v2", "nf_ton_iot_v2"}


def load(cohort):
    result = [json.loads(path.read_text(encoding="utf-8"))
              for path in sorted((ROOT / cohort).glob("shadow_policy_*.json"))]
    observed = [(r["dataset"]["source"], r["seed"]) for r in result]
    expected = {(source, seed) for source in SOURCES for seed in COHORTS[cohort]}
    if set(observed) != expected or len(observed) != len(expected):
        raise ValueError(f"Incomplete or duplicate runs in {cohort}")
    return result


def rows_for(cohort, records):
    for record in records:
        recovery = record["safe_resumption"]
        actions = {(a["action"], a["label_budget"]): a for a in recovery["actions"]}
        baseline = actions["no_adaptation", 0]
        for name, decision in recovery["policy_comparison"].items():
            selected = actions.get((decision["action"], decision["label_budget"]))
            resumed = decision["gate_passed"]
            nominee = recovery["selection_nominee"]
            shadow_checks = {"selection_only": 0, "nominated": int(nominee is not None),
                             "screen_all": len(actions)}
            yield {
                "cohort": cohort,
                "source": record["dataset"]["source"],
                "target": record["dataset"]["target"],
                "seed": record["seed"],
                "policy": name,
                "resumed": int(resumed),
                "safe": int(resumed and decision["final_audit_passed"]),
                "unsafe": int(decision["unsafe_resumption"]),
                "action": decision["action"],
                "review_labels": decision["label_budget"],
                "selected_audit_f1": selected["final_audit_metrics"]["macro_f1"] if selected else None,
                "selected_audit_fpr": selected["final_audit_metrics"]["false_positive_rate"] if selected else None,
                "selected_latency_p95_ms": selected["efficiency"]["single_record_latency_ms_p95"] if selected else None,
                "selected_bytes": selected["efficiency"]["serialized_model_bytes"] if selected else None,
                "source_only_audit_f1": baseline["final_audit_metrics"]["macro_f1"],
                "matched_source_only_audit_f1": baseline["final_audit_metrics"]["macro_f1"] if selected else None,
                "shadow_candidate_checks": shadow_checks[name],
                "raw_result": record["experiment_id"] + ".json",
            }


def summarize(rows):
    for cohort in COHORTS:
        for source in ("both", *sorted(SOURCES)):
            for policy in POLICIES:
                group = [r for r in rows if r["cohort"] == cohort and r["policy"] == policy
                         and (source == "both" or r["source"] == source)]
                outcome = {k: sum(r[k] for r in group) for k in ("resumed", "safe", "unsafe", "shadow_candidate_checks")}
                numerical = {}
                for key in ("selected_audit_f1", "selected_latency_p95_ms", "selected_bytes",
                            "source_only_audit_f1", "matched_source_only_audit_f1"):
                    values = [r[key] for r in group if r[key] is not None]
                    numerical[key + "_mean"] = stats.mean(values) if values else None
                    numerical[key + "_sample_std"] = stats.stdev(values) if len(values) > 1 else None
                yield dict(cohort=cohort, source=source, policy=policy, runs=len(group),
                           coverage=outcome["resumed"] / len(group), **outcome, **numerical)


def paired_tests(rows):
    pairs = {}
    for r in rows:
        if r["cohort"] == "clean" and r["policy"] in {"screen_all", "nominated"}:
            pairs.setdefault((r["source"], r["seed"]), {})[r["policy"]] = r
    for endpoint in ("resumed", "unsafe"):
        screen_only = sum(p["screen_all"][endpoint] > p["nominated"][endpoint] for p in pairs.values())
        nominated_only = sum(p["nominated"][endpoint] > p["screen_all"][endpoint] for p in pairs.values())
        discordant = screen_only + nominated_only
        p_value = binomtest(screen_only, discordant).pvalue if discordant else 1.0
        yield dict(endpoint=endpoint, pairs=len(pairs), screen_only=screen_only,
                   nominated_only=nominated_only, exact_p=p_value)


def figure(summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, panels = plt.subplots(1, 2, figsize=(7.1, 2.45), layout="constrained", sharey=True)
    for ax, (cohort, title) in zip(panels, (("clean", "Clean review labels"), ("noisy", "10% review-label flips"))):
        data = [r for r in summary if r["cohort"] == cohort and r["source"] == "both"]
        y = range(len(data))
        safe = [r["safe"] for r in data]
        unsafe = [r["unsafe"] for r in data]
        withheld = [r["runs"] - r["resumed"] for r in data]
        ax.barh(y, safe, color="#28675b", label="Passed audit")
        ax.barh(y, unsafe, left=safe, color="#a6452d", hatch="///", label="Failed audit")
        ax.barh(y, withheld, left=[a + b for a, b in zip(safe, unsafe)],
                color="#dadfe1", label="Withheld")
        ax.set_yticks(list(y), [POLICIES[r["policy"]] for r in data])
        ax.set(title=title, xlabel="Paired runs", xlim=(0, data[0]["runs"]))
        ax.set_xticks(range(0, data[0]["runs"] + 1, data[0]["runs"] // 5))
        ax.spines[["top", "right"]].set_visible(False)
    panels[0].invert_yaxis()
    handles, labels = panels[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False, fontsize=9)
    fig.savefig(ROOT / "policy_outcomes.pdf")
    fig.savefig(ROOT / "policy_outcomes.png", dpi=180)
    plt.close(fig)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    rows = [row for cohort in COHORTS for row in rows_for(cohort, load(cohort))]
    summary = list(summarize(rows))
    tests = list(paired_tests(rows))
    write_csv(ROOT / "per_policy_run.csv", rows)
    write_csv(ROOT / "summary.csv", summary)
    write_csv(ROOT / "paired_tests.csv", tests)
    figure(summary)
    print(json.dumps({"summary": summary, "paired_tests": tests}, indent=2))


if __name__ == "__main__":
    main()
