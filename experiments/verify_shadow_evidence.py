"""Check paired decisions, summarize baseline reproductions, and record shadow vetoes."""
from __future__ import annotations

import json
import statistics
from pathlib import Path

from experiments.safe_resumption_common import choose_resumption_action, uncertainty_aware_gate_passes
from experiments.summarize_shadow_policy import COHORTS, ROOT, load


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_and_describe(cohort):
    counts = {"checks_if_screening_only_eligible": 0, "identical_shadow_choices": 0, "runs": 0}
    vetoes = []
    for record in load(cohort):
        study = record["safe_resumption"]
        counts["runs"] += 1
        assert record["protocol"]["resource_measurement_role"] == "target selection validation"
        criteria = study["gate_criteria"]
        actions = study["actions"]
        for action in actions:
            for metric_key, pass_key in (
                ("validation_metrics", "selection_validation_passed"),
                ("shadow_validation_metrics", "shadow_validation_passed"),
                ("final_audit_metrics", "final_audit_passed"),
            ):
                passed, _ = uncertainty_aware_gate_passes(action[metric_key], action["efficiency"], criteria)
                assert action[pass_key] == passed
        eligible = [action for action in actions if action["selection_validation_passed"]]
        counts["checks_if_screening_only_eligible"] += len(eligible)
        screened = [action for action in eligible if action["shadow_validation_passed"]]
        nominee = choose_resumption_action(eligible, pass_key="selection_validation_passed")
        best_screened = choose_resumption_action(screened, pass_key="selection_validation_passed")
        confirmed = nominee if nominee is not None and nominee["shadow_validation_passed"] else None
        # Replay the same two-gate decision in rank order, stopping at the first pass.
        remaining = eligible.copy()
        winner = None
        checks = 0
        while remaining and winner is None:
            candidate = choose_resumption_action(remaining, pass_key="selection_validation_passed")
            checks += 1
            if candidate["shadow_validation_passed"]:
                winner = candidate
            remaining.remove(candidate)
        assert winner is best_screened
        counts["ranked_checks"] = counts.get("ranked_checks", 0) + checks
        if best_screened is confirmed:
            counts["identical_shadow_choices"] += 1
        for policy, selected in zip(("selection_only", "screen_all", "nominated"),
                                    (nominee, best_screened, confirmed)):
            decision = study["policy_comparison"][policy]
            assert decision["gate_passed"] == (selected is not None)
            if selected is not None:
                assert (decision["action"], decision["label_budget"]) == (selected["action"], selected["label_budget"])
                assert decision["unsafe_resumption"] == (not selected["final_audit_passed"])
        if nominee is not None and confirmed is None:
            vetoes.append(dict(run=record["experiment_id"], review_budget=nominee["label_budget"],
                               shadow_macro_f1=nominee["shadow_validation_metrics"]["macro_f1"],
                               shadow_recall=nominee["shadow_validation_metrics"]["per_class"]["Malicious"]["recall"],
                               shadow_fpr=nominee["shadow_validation_metrics"]["false_positive_rate"],
                               shadow_fpr_upper=nominee["shadow_validation_fpr_wilson_upper_95"],
                               shadow_ece=nominee["shadow_validation_metrics"]["ece_15"],
                               audit_passed=nominee["final_audit_passed"]))
    return {**counts, "vetoes": vetoes}


def baseline_reproduction():
    root = Path("results/baseline")
    report = {}
    for protocol in ("random", "chronological"):
        runs = [read(path) for path in sorted((root / "cicids").glob(f"baseline_{protocol}_*.json"))]
        assert {run["seed"] for run in runs} == {0, 1, 2}
        values = [run["metrics"]["macro_f1"] for run in runs]
        report[protocol] = dict(n=len(runs), mean_macro_f1=statistics.mean(values),
                                macro_f1_sample_std=statistics.stdev(values))
    fixed = []
    for path in sorted((root / "shadow").glob("shadow_resumption_*.json")):
        old = read(path)["safe_resumption"]
        new = read(ROOT / "compat" / path.name)["safe_resumption"]
        fields = ("decision", "action", "label_budget", "final_audit_passed")
        assert all(old["selected_policy"][key] == new["selected_policy"][key] for key in fields)
        assert [a["final_audit_metrics"] for a in old["actions"]] == [a["final_audit_metrics"] for a in new["actions"]]
        fixed.append(path.stem)
    assert len(fixed) == 6
    return {**report, "matching_recovery_runs": fixed}


def main():
    report = {cohort: verify_and_describe(cohort) for cohort in COHORTS}
    report["baseline_reproduction"] = baseline_reproduction()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
