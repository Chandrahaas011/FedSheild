from experiments.rank_sensitivity import decisions


def test_ranking_is_independent_of_audit_and_can_lose_a_nominee():
    bank = []
    for i, (budget, f1) in enumerate(((100, .81), (500, .95), (2000, .92))):
        candidate = dict(index=i, action="tree", label_budget=budget,
                         efficiency={"serialized_model_bytes":100})
        for part in ("pooled", "validation", "shadow_validation"):
            candidate[part] = {"Wilson":i > 0,"Point":part != "shadow_validation" or i > 0}
            candidate[part + "_metrics"] = {"macro_f1":f1}
        bank.append(candidate)
    assert decisions(bank,"Small","Point") == [0,None,1,0]
    assert decisions(bank,"Small","Wilson") == [1,1,1,1]
    assert decisions(bank,"F1","Point") == [1,1,1,1]
    assert decisions(bank,"Large","Point") == [2,2,2,2]
    bank[2]["pooled_metrics"]["macro_f1"] = .98
    assert decisions(bank,"F1","Point") == [1,1,1,2]
