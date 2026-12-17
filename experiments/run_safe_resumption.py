"""Evaluate resource-bounded, validation-gated recovery after cross-testbed shift."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import yaml

from experiments.domain_shift_common import label_blind_source_roles, label_blind_window_indices
from experiments.research_common import git_state, hardware_metadata, save_result, utc_now
from experiments.run_cross_netflow import DATASET_KEYS, signed_log1p
from experiments.run_domain_shift_validation import load_label_blind_partitions
from experiments.safe_resumption_common import (
    allocate_recovery_roles,
    attach_review_label_noise,
    choose_resumption_action,
    confirm_resumption_action,
    gate_passes,
    nested_balanced_review,
    uncertainty_aware_gate_passes,
)
from src.evaluation.efficiency import benchmark_model
from src.evaluation.research_metrics import binary_metrics
from src.models.domain_shift import MarginalShiftSentinel
from src.models.lightweight import build_lightweight_model
from src.models.recovery import ProbabilityRecalibrator


def _arrays(frame, feature_names):
    return (
        signed_log1p(frame[feature_names].to_numpy(dtype=np.float64)),
        frame["binary_label"].to_numpy(dtype=np.int8),
    )


def _diagnosis(
    X_source_train: np.ndarray,
    X_source_validation: np.ndarray,
    X_target_audit: np.ndarray,
    feature_names: list[str],
    settings: dict,
    recovery: dict,
    seed: int,
) -> dict:
    roles = label_blind_source_roles(
        len(X_source_validation), int(settings["window_size"]), seed
    )
    detector = MarginalShiftSentinel(
        method="jsd_mean",
        window_size=int(settings["window_size"]),
        quantile_bins=int(settings["quantile_bins"]),
        calibration_alpha=float(settings["calibration_alpha"]),
        maximum_reference_rows=int(settings["maximum_reference_rows"]),
        maximum_ks_reference_rows=int(settings["maximum_ks_reference_rows"]),
        minimum_calibration_windows=int(settings["minimum_calibration_windows"]),
        seed=seed,
    ).fit(X_source_train).calibrate(
        X_source_validation[roles["calibration"]],
        X_source_validation[roles["audit"]],
    )
    windows, tail = label_blind_window_indices(
        len(X_target_audit), detector.window_size, seed + 11201
    )
    windows = windows[: int(recovery["diagnosis_windows"])]
    score_matrix = np.vstack(
        [detector.feature_scores(X_target_audit[index]) for index in windows]
    )
    mean_scores = score_matrix.mean(axis=0)
    std_scores = score_matrix.std(axis=0, ddof=1) if len(windows) > 1 else np.zeros_like(mean_scores)
    order = np.argsort(-mean_scores)
    top_n = int(recovery["diagnosis_top_features"])
    ranked = [
        {
            "rank": rank + 1,
            "feature": feature_names[int(index)],
            "mean_jsd": float(mean_scores[index]),
            "std_jsd": float(std_scores[index]),
            "share_of_total_mean_jsd": float(mean_scores[index] / mean_scores.sum()),
        }
        for rank, index in enumerate(order[:top_n])
    ]
    return {
        "method": "mean per-feature JSD on label-blind final-audit windows",
        "windows": int(len(windows)),
        "incomplete_rows_omitted": int(tail),
        "threshold": float(detector.threshold_),
        "window_score_mean": float(score_matrix.mean(axis=1).mean()),
        "top_features": ranked,
        "all_feature_mean_jsd": {
            feature_names[index]: float(mean_scores[index]) for index in range(len(feature_names))
        },
    }


def _evaluate_gate(model, X, y, efficiency, criteria, mode):
    metrics = binary_metrics(y, model.predict_proba(X)[:, 1])
    if mode == "wilson_fpr_upper_95":
        passed, fpr_upper = uncertainty_aware_gate_passes(metrics, efficiency, criteria)
    elif mode == "point":
        passed, fpr_upper = gate_passes(metrics, efficiency, criteria), None
    else:
        raise ValueError(f"Unsupported recovery gate_mode: {mode}")
    return metrics, passed, fpr_upper


def _policy_summary(selected, selection_basis):
    return {
        "decision": "SAFE_TO_RESUME" if selected is not None else "RECALIBRATION_REQUIRED",
        "action": selected["action"] if selected is not None else None,
        "label_budget": selected["label_budget"] if selected is not None else None,
        "gate_passed": selected is not None,
        "final_audit_passed": selected["final_audit_passed"] if selected is not None else None,
        "unsafe_resumption": selected is not None and not selected["final_audit_passed"],
        "selection_basis": selection_basis,
    }


def run(config: dict, source: str, target: str, seed: int, force: bool = False) -> dict:
    experiment_prefix = config.get("experiment_prefix", "safe_resumption")
    experiment_id = f"{experiment_prefix}_{source}_to_{target}_seed{seed}"
    output_dir = Path(config["output_dir"])
    result_path = output_dir / f"{experiment_id}.json"
    if result_path.exists() and not force:
        return json.loads(result_path.read_text(encoding="utf-8"))
    recovery = config["recovery"]
    criteria = recovery["gate"]
    gate_mode = recovery.get("gate_mode", "point")
    shadow_policy = recovery.get("shadow_policy", "screen_all")
    if shadow_policy not in {"screen_all", "nominated"}:
        raise ValueError(f"Unsupported recovery shadow_policy: {shadow_policy}")
    if shadow_policy == "nominated" and not recovery.get("shadow_validation_rows"):
        raise ValueError("Nominated shadow policy requires a shadow-validation partition")
    metadata = json.loads(Path(config["metadata_path"]).read_text(encoding="utf-8"))
    feature_names = metadata["common_feature_columns"]

    load_start = time.perf_counter()
    parts, overlap_removed = load_label_blind_partitions(config, source, target, seed)
    target_roles = allocate_recovery_roles(
        parts["target"],
        int(recovery["maximum_review_rows"]),
        int(recovery["validation_rows"]),
        int(recovery["final_audit_rows"]),
        seed,
        int(recovery.get("shadow_validation_rows", 0)),
    )
    X_source_train, y_source_train = _arrays(parts["train"], feature_names)
    X_source_validation, y_source_validation = _arrays(parts["validation"], feature_names)
    X_target_validation, y_target_validation = _arrays(target_roles["validation"], feature_names)
    has_shadow = "shadow_validation" in target_roles
    load_seconds = time.perf_counter() - load_start

    source_start = time.perf_counter()
    source_model = build_lightweight_model(recovery["source_model"], seed)
    source_model.fit(X_source_train, y_source_train)
    source_training_seconds = time.perf_counter() - source_start
    artifact_dir = Path(config["artifact_dir"])
    actions = []
    models = {}

    def record_candidate(action, budget, model, duration):
        artifact_path = artifact_dir / f"{experiment_id}_{action}_{budget}.joblib"
        if action == "no_adaptation":
            artifact_path = artifact_dir / f"{experiment_id}_no_adaptation.joblib"
        efficiency = benchmark_model(model, X_target_validation, artifact_path)
        metrics, passed, upper = _evaluate_gate(
            model, X_target_validation, y_target_validation, efficiency, criteria, gate_mode
        )
        actions.append({
            "action": action,
            "label_budget": budget,
            "training_seconds": duration,
            "validation_metrics": metrics,
            "efficiency": efficiency,
            "selection_validation_passed": passed,
            "validation_fpr_wilson_upper_95": upper,
            "shadow_validation_metrics": None,
            "shadow_validation_passed": None,
            "shadow_validation_fpr_wilson_upper_95": None,
            "gate_mode": gate_mode,
        })
        models[action, budget] = model

    record_candidate("no_adaptation", 0, source_model, source_training_seconds)

    review_noise_rate = float(recovery.get("review_label_noise_rate", 0.0))
    configured_by_class = recovery.get("review_label_noise_by_class")
    review_noise_by_class = (
        {int(label): float(rate) for label, rate in configured_by_class.items()}
        if configured_by_class is not None else None
    )
    noisy_review_pool = attach_review_label_noise(
        target_roles["review"], review_noise_rate, seed, review_noise_by_class
    )
    for budget in recovery["label_budgets"]:
        review = nested_balanced_review(noisy_review_pool, int(budget), seed)
        X_review = signed_log1p(review[feature_names].to_numpy(dtype=np.float64))
        y_review = review["recovery_training_label"].to_numpy(dtype=np.int8)

        start = time.perf_counter()
        recalibrated = ProbabilityRecalibrator(source_model, seed).fit(X_review, y_review)
        duration = time.perf_counter() - start
        record_candidate("recalibration", int(budget), recalibrated, duration)

        for specification in recovery.get("additional_retraining_models", []):
            start = time.perf_counter()
            robust_model = build_lightweight_model(
                specification["model"], seed + int(budget) + 17003
            )
            robust_model.fit(X_review, y_review)
            record_candidate(
                specification["action"], int(budget), robust_model, time.perf_counter() - start
            )

        start = time.perf_counter()
        retrained = build_lightweight_model("decision_tree", seed + int(budget))
        retrained.fit(X_review, y_review)
        record_candidate("compact_retraining", int(budget), retrained, time.perf_counter() - start)

    nominee = choose_resumption_action(actions, pass_key="selection_validation_passed")
    selected_by_policy = {"selection_only": nominee}

    if has_shadow:
        X_shadow_validation, y_shadow_validation = _arrays(
            target_roles["shadow_validation"], feature_names
        )
        def evaluate_shadow(candidate):
            model = models[candidate["action"], candidate["label_budget"]]
            metrics, passed, upper = _evaluate_gate(
                model, X_shadow_validation, y_shadow_validation,
                candidate["efficiency"], criteria, gate_mode,
            )
            candidate.update(
                shadow_validation_metrics=metrics,
                shadow_validation_passed=passed,
                shadow_validation_fpr_wilson_upper_95=upper,
            )
            return passed

        # Confirm and freeze the single-candidate decision before the comparison
        # branch screens any other model on shadow validation.
        selected_by_policy["nominated"] = confirm_resumption_action(nominee, evaluate_shadow)
        for candidate in actions:
            if candidate is not nominee:
                evaluate_shadow(candidate)
            candidate["gate_passed"] = (
                candidate["selection_validation_passed"] and candidate["shadow_validation_passed"]
            )
        selected_by_policy["screen_all"] = choose_resumption_action(actions)
    else:
        for candidate in actions:
            candidate["gate_passed"] = candidate["selection_validation_passed"]

    if recovery.get("compare_pooled_validation"):
        if not has_shadow:
            raise ValueError("Pooled validation requires both validation partitions")
        X_pooled = np.concatenate((X_target_validation, X_shadow_validation))
        y_pooled = np.concatenate((y_target_validation, y_shadow_validation))
        ranked = []
        for candidate in actions:
            model = models[candidate["action"], candidate["label_budget"]]
            metrics, passed, upper = _evaluate_gate(
                model, X_pooled, y_pooled, candidate["efficiency"], criteria, gate_mode
            )
            candidate.update(pooled_metrics=metrics, pooled_passed=passed, pooled_fpr_upper=upper)
            if passed:
                ranked.append(dict(candidate, validation_metrics=metrics))
        winner = choose_resumption_action(ranked, pass_key="pooled_passed")
        selected_by_policy["pooled"] = next(
            (a for a in actions if winner is not None and
             (a["action"], a["label_budget"]) == (winner["action"], winner["label_budget"])), None
        )

    primary_policy = shadow_policy if has_shadow else "selection_only"
    selected = selected_by_policy[primary_policy]
    if shadow_policy == "nominated":
        for candidate in actions:
            candidate["gate_passed"] = candidate is selected

    # Only now transform and predict on final audit. The gate's resource values
    # were measured on selection validation and shared by the three policies.
    X_target_audit, y_target_audit = _arrays(target_roles["audit"], feature_names)
    for candidate in actions:
        model = models[candidate["action"], candidate["label_budget"]]
        metrics, passed, upper = _evaluate_gate(
            model, X_target_audit, y_target_audit, candidate["efficiency"], criteria, gate_mode
        )
        candidate.update(
            final_audit_metrics=metrics,
            final_audit_passed=passed,
            final_audit_fpr_wilson_upper_95=upper,
            unsafe_resumption=candidate["gate_passed"] and not passed,
            source_retention_metrics=binary_metrics(
                y_source_validation, model.predict_proba(X_source_validation)[:, 1]
            ),
        )

    selection_rules = {
        "pooled": "rank using the gate and macro-F1 on the union of selection and shadow",
        "selection_only": "rank candidates passing selection validation",
        "nominated": "nominate on selection validation, then confirm once on shadow",
        "screen_all": "rank candidates passing both selection and shadow validation",
    }
    policy_comparison = {
        key: _policy_summary(candidate, selection_rules[key])
        for key, candidate in selected_by_policy.items()
    }
    selected_summary = policy_comparison[primary_policy]
    diagnosis = _diagnosis(
        X_source_train,
        X_source_validation,
        X_target_audit,
        feature_names,
        config["domain_shift_validation"],
        recovery,
        seed,
    )
    baseline = actions[0]
    source_meta = metadata["datasets"][source]
    target_meta = metadata["datasets"][target]
    result = {
        "experiment_id": experiment_id,
        "created_at": utc_now(),
        "status": "complete",
        "code_version": git_state(),
        "dataset": {
            "name": "UQ NetFlow-v2 bounded safe-resumption study",
            "source": source,
            "target": target,
            "raw_archive_sha256": {
                "source": source_meta["archive_sha256"],
                "target": target_meta["archive_sha256"],
            },
            "rows": {
                "source_train": int(len(parts["train"])),
                "source_validation": int(len(parts["validation"])),
                **{f"target_{name}": int(len(frame)) for name, frame in target_roles.items()},
            },
            "class_counts": {
                f"target_{name}": {
                    str(label): int(count)
                    for label, count in frame["binary_label"].value_counts().items()
                }
                for name, frame in target_roles.items()
            },
        },
        "protocol": {
            "name": config.get(
                "protocol_name", "resource_bounded_validation_gated_safe_resumption"
            ),
            "base_protocol": "supervised_cross_dataset_recovery",
            "source": source,
            "target": target,
            "sampling_seed": seed,
            "cross_dataset_overlap_rows_removed_from_target": overlap_removed,
            "review_usage": "adaptation only; balanced nested labeled budgets",
            "validation_usage": "resumption gate and action selection only",
            "shadow_validation_usage": (
                "independent second resumption gate only; final audit excluded"
                if "shadow_validation" in target_roles else None
            ),
            "final_audit_usage": "prediction and reporting after the policies are fixed",
            "resource_measurement_role": "target selection validation",
            "shadow_policy": shadow_policy if has_shadow else None,
            "gate_mode": gate_mode,
            "review_label_noise_rate": review_noise_rate,
            "review_label_noise_by_class": review_noise_by_class,
            "review_label_noise_usage": "training review labels only; validation, shadow, and audit labels remain clean",
        },
        "seed": seed,
        "model": {
            "name": "safe_resumption_policy",
            "source_estimator": recovery["source_model"],
            "actions": recovery["actions"],
        },
        "feature_set": {
            "method": "common_conservative_netflow_v2",
            "count": len(feature_names),
            "names": feature_names,
        },
        "metrics": baseline["final_audit_metrics"],
        "efficiency": baseline["efficiency"],
        "durations": {
            "data_load_seconds": load_seconds,
            "source_training_seconds": source_training_seconds,
            "all_recovery_training_seconds": float(sum(action["training_seconds"] for action in actions[1:])),
        },
        "hardware": hardware_metadata(),
        "safe_resumption": {
            "gate_criteria": criteria,
            "gate_mode": gate_mode,
            "review_label_noise_rate": review_noise_rate,
            "review_label_noise_by_class": review_noise_by_class,
            "label_budgets": [int(value) for value in recovery["label_budgets"]],
            "actions": actions,
            "selected_policy": selected_summary,
            "policy_comparison": policy_comparison,
            "selection_nominee": (
                {"action": nominee["action"], "label_budget": nominee["label_budget"]}
                if nominee is not None else None
            ),
            "diagnosis": diagnosis,
        },
        "notes": [
            "Target labels are used only after shift detection and within explicit recovery roles.",
            "Review, resumption-validation, and final-audit rows are disjoint.",
            "The selected action and label budget use validation and resource measurements only; final-audit metrics are reporting-only.",
            "SAFE_TO_RESUME is a protocol decision under frozen criteria, not a guarantee of production safety.",
            "Feature-level JSD is descriptive shift attribution, not causal attack explanation.",
        ],
    }
    save_result(result, output_dir)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/safe_resumption.yaml")
    parser.add_argument("--source", choices=DATASET_KEYS, required=True)
    parser.add_argument("--target", choices=DATASET_KEYS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    result = run(config, args.source, args.target, args.seed, args.force)
    print(json.dumps({
        "experiment_id": result["experiment_id"],
        **result["safe_resumption"]["selected_policy"],
    }, indent=2))


if __name__ == "__main__":
    main()
