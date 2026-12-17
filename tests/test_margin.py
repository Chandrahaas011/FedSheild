from experiments.replay_margin import choose


def test_margin_only_at_admission():
    criteria = dict(minimum_macro_f1=.8, minimum_malicious_recall=.8, maximum_false_positive_rate=.1,
                    maximum_ece=.1, maximum_model_bytes=100, maximum_single_record_latency_p95_ms=5)
    def candidate(budget, fp):
        m = dict(macro_f1=.9, per_class={"Malicious": {"recall": .95}}, false_positive_rate=fp/1000,
                 ece_15=.01, confusion_matrix=[[1000-fp, fp], [50, 950]])
        return dict(action="tree", label_budget=budget, efficiency=dict(
            serialized_model_bytes=90, single_record_latency_ms_p95=1),
            validation_metrics=m, shadow_validation_metrics=m, pooled_metrics=m)
    cheap, reserve = candidate(100, 99), candidate(500, 10)
    actions = [reserve, cheap]
    assert all(a is cheap for a in choose(actions, criteria, False).values())
    assert all(a is reserve for a in choose(actions, criteria, True).values())
    cheap["validation_metrics"] = reserve["validation_metrics"]
    selected = choose(actions, criteria, True)
    assert selected["nominated"] is None
    assert selected["screen_all"] is reserve
    assert selected["selection_only"] is cheap
