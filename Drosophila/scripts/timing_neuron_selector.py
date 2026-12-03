from __future__ import annotations
import numpy as np

def select_top_timing_neurons(
    early_pairs: Sequence[tuple[int, int]],
    late_pairs: Sequence[tuple[int, int]],
    config: ExperimentConfig,
) -> dict[str, np.ndarray]:
    """Select 15 disjoint neurons per group using the existing timing-bias rule."""
    early_count = np.zeros(config.hidden_size)
    late_count = np.zeros(config.hidden_size)
    total_count = np.zeros(config.hidden_size)
    for i, j in early_pairs:
        early_count[[i, j]] += 1
        total_count[[i, j]] += 1
    for i, j in late_pairs:
        late_count[[i, j]] += 1
        total_count[[i, j]] += 1

    early_ratio = early_count / (total_count + 1e-8)
    late_ratio = late_count / (total_count + 1e-8)
    timing_bias = early_ratio - late_ratio
    valid = np.where(total_count >= config.min_total_pairs)[0]
    early_order = sorted(valid.tolist(), key=lambda x: (timing_bias[x], total_count[x]), reverse=True)
    late_order = sorted(valid.tolist(), key=lambda x: (timing_bias[x], -total_count[x]))

    early_nodes = np.asarray(early_order[: config.n_group_neurons], dtype=int)
    early_set = set(early_nodes.tolist())
    late_nodes = np.asarray(
        [node for node in late_order if node not in early_set][: config.n_group_neurons], dtype=int
    )
    if len(early_nodes) != config.n_group_neurons or len(late_nodes) != config.n_group_neurons:
        raise ValueError(
            "The fixed selection rule did not yield 15 disjoint neurons per group: "
            f"early={len(early_nodes)}, late={len(late_nodes)}, valid={len(valid)}."
        )
    return {
        "early_nodes": early_nodes,
        "late_nodes": late_nodes,
        "early_count": early_count,
        "late_count": late_count,
        "total_count": total_count,
        "timing_bias": timing_bias,
    }
