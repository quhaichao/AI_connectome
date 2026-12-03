"""Paper dependency extracted from the original analysis; see provenance/code_extraction.json."""
from types import SimpleNamespace
import numpy as np

def select_nodes(pairs, count, selector, n_group=15):
    parts = {
        g: [
            tuple(x)
            for x in pairs.loc[
                pairs.timing_group == g, ["first_position", "second_position"]
            ].to_numpy(int)
        ]
        for g in ("early", "late")
    }
    cfg = SimpleNamespace(hidden_size=count, min_total_pairs=5, n_group_neurons=n_group)
    result = selector(parts["early"], parts["late"], cfg)
    assert not set(result["early_nodes"]) & set(result["late_nodes"])
    return result

def performance(logits, labels):
    maximum = logits.max(1)
    loss = (
        np.log(np.exp(logits - maximum[:, None]).sum(1))
        + maximum
        - logits[np.arange(len(labels)), labels]
    )
    return logits.argmax(1) == labels, loss

def sample_roles(logits, early, late, labels):
    correct = logits.argmax(1) == labels
    e = correct & (early.argmax(1) != labels)
    l = correct & (late.argmax(1) != labels)
    top = np.partition(logits, -2, axis=1)[:, -2:]
    margin = top[:, 1] - top[:, 0]
    categories = {
        "early_only": e & ~l,
        "late_only": l & ~e,
        "shared": e & l,
        "neither": correct & ~e & ~l,
    }
    assert np.array_equal(sum(categories.values()), correct.astype(int))
    median = np.median(margin[correct]) if correct.any() else np.nan
    high = margin >= median
    row = {"n_correct": int(correct.sum()), "correct_margin_median": median}
    for name, mask in categories.items():
        row[name + "_n"] = int(mask.sum())
        row[name + "_fraction"] = mask.sum() / max(correct.sum(), 1)
        row[name + "_margin_median"] = float(np.median(margin[mask])) if mask.any() else np.nan
        row[name + "_high_confidence_fraction"] = float(high[mask].mean()) if mask.any() else np.nan
    row["affected_jaccard"] = (e & l).sum() / max((e | l).sum(), 1)
    category = np.full(len(labels), "initially_wrong", dtype="U16")
    for name, mask in categories.items():
        category[mask] = name
    return row, category, margin, correct, high

def neuron_selector():
    from timing_neuron_selector import select_top_timing_neurons
    import inspect
    return select_top_timing_neurons, inspect.getsource(select_top_timing_neurons)
