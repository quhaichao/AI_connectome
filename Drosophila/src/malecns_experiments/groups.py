from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .graph import GraphData
from .io import load_yaml, write_json


def _connectivity_features(
    graph: GraphData,
    inputs: np.ndarray,
    weight_override: np.ndarray | None = None,
) -> np.ndarray:
    features = np.zeros((graph.num_nodes, 5), dtype=np.float64)
    input_mask = np.zeros(graph.num_nodes, dtype=bool)
    input_mask[inputs] = True
    weights = graph.weight if weight_override is None else weight_override
    if len(weights) != graph.num_edges:
        raise ValueError("weight_override must match graph edge count")
    for start, stop in graph.edge_chunks(2_000_000):
        source, target = graph.src[start:stop], graph.dst[start:stop]
        weight = np.abs(weights[start:stop])
        for column, nodes, values in (
            (0, source, weight != 0), (1, source, weight),
            (2, target, weight != 0), (3, target, weight),
            (4, target, weight * input_mask[source]),
        ):
            features[:, column] += np.bincount(nodes, weights=values, minlength=graph.num_nodes)
    return features


def _matched_sample(
    targets: np.ndarray, candidates: np.ndarray, target_features: np.ndarray,
    candidate_features: np.ndarray, signs: np.ndarray, rng: np.random.Generator,
    *, match_direct: bool,
) -> np.ndarray:
    scale = np.log1p(target_features).std(axis=0).clip(0.1)
    target_space = np.log1p(target_features) / scale
    candidate_space = np.log1p(candidate_features) / scale
    available = np.zeros(len(signs), dtype=bool)
    available[candidates] = True
    selected = []
    for target in rng.permutation(targets):
        valid = available & (signs == signs[target])
        if match_direct:
            valid &= (candidate_features[:, -1] > 0) == (target_features[target, -1] > 0)
        pool = np.flatnonzero(valid)
        if not len(pool):
            raise ValueError("Insufficient candidates for sign/direct-access matching")
        distance = np.square(candidate_space[pool] - target_space[target]).sum(axis=1)
        shortlist = np.argpartition(distance, min(7, len(pool) - 1))[:min(8, len(pool))]
        chosen = int(pool[rng.choice(shortlist)])
        selected.append(chosen)
        available[chosen] = False
    return np.sort(selected)


@dataclass
class ResolvedGroups:
    indices: dict[str, np.ndarray]
    report: dict[str, Any]


def _rule_mask(nodes: pd.DataFrame, rule: dict[str, Any]) -> np.ndarray:
    column = str(rule["column"])
    if column not in nodes.columns:
        return np.zeros(len(nodes), dtype=bool)
    values = nodes[column].fillna("").astype(str)
    if "equals" in rule:
        wanted = str(rule["equals"])
        return values.str.casefold().eq(wanted.casefold()).to_numpy()
    pattern = str(rule.get("pattern", ".*"))
    return values.str.contains(pattern, case=bool(rule.get("case_sensitive", False)), regex=True).to_numpy()


def _resolve_one(nodes: pd.DataFrame, spec: dict[str, Any], seed: int) -> np.ndarray:
    if "body_ids" in spec:
        body_column = next((name for name in ("bodyId", "body_id", "root_id") if name in nodes.columns), None)
        if body_column is None:
            raise KeyError("body_ids selector requested but nodes table has no body ID column")
        wanted = {int(value) for value in spec["body_ids"]}
        mask = nodes[body_column].astype(np.int64).isin(wanted).to_numpy()
    else:
        any_rules = list(spec.get("any", []))
        all_rules = list(spec.get("all", []))
        if not any_rules and not all_rules:
            raise ValueError("Each group needs body_ids, any, or all rules")
        mask = np.zeros(len(nodes), dtype=bool) if any_rules else np.ones(len(nodes), dtype=bool)
        for rule in any_rules:
            mask |= _rule_mask(nodes, rule)
        for rule in all_rules:
            mask &= _rule_mask(nodes, rule)
    indices = nodes.loc[mask, "node_index"].to_numpy(dtype=np.int64)
    maximum = spec.get("max_nodes")
    if maximum is not None and len(indices) > int(maximum):
        rng = np.random.default_rng(seed)
        indices = np.sort(rng.choice(indices, size=int(maximum), replace=False))
    minimum = int(spec.get("min_nodes", 1))
    if len(indices) < minimum:
        raise ValueError(f"Group matched {len(indices)} nodes, fewer than min_nodes={minimum}")
    return np.sort(indices)


def resolve_groups(
    nodes: pd.DataFrame,
    config_path: str | Path,
    *,
    seed: int,
    io_policy: str = "biological",
    randomize_groups: tuple[str, ...] = ("orn", "output"),
    graph: GraphData | None = None,
) -> ResolvedGroups:
    config = load_yaml(config_path)
    specs = config.get("groups")
    if not isinstance(specs, dict):
        raise TypeError("cell group config needs a 'groups' mapping")
    ordered = nodes.sort_values("node_index").reset_index(drop=True)
    indices: dict[str, np.ndarray] = {}
    for offset, (name, raw_spec) in enumerate(specs.items()):
        if not isinstance(raw_spec, dict):
            raise TypeError(f"Group {name!r} must be a mapping")
        indices[str(name)] = _resolve_one(ordered, raw_spec, seed + offset)

    matching_report = {}
    if io_policy in {"random_matched", "connectivity_matched"}:
        biological = {name: values.copy() for name, values in indices.items()}
        if io_policy == "connectivity_matched" and graph is None:
            raise ValueError("Connectivity matching requires graph data")
        original_features = (
            _connectivity_features(graph, biological["orn"])
            if io_policy == "connectivity_matched" else None
        )
        rng = np.random.default_rng(seed + 90_000)
        available = np.arange(len(ordered), dtype=np.int64)
        # Random sensory/readout groups must not overlap biological groups that
        # remain fixed (for example DAN and KC).  This keeps the control focused
        # on input/output localization rather than accidental group overlap.
        used: set[int] = {
            int(index)
            for name, values in indices.items()
            if name not in randomize_groups
            for index in values.tolist()
        }
        names_to_randomize = sorted(randomize_groups, key=lambda name: name != "orn")
        for name in names_to_randomize:
            if name not in indices:
                raise KeyError(f"Cannot randomize missing group: {name}")
            candidates = np.asarray([value for value in available if int(value) not in used])
            if len(candidates) < len(indices[name]):
                raise ValueError("Not enough unused neurons for random-matched groups")
            if io_policy == "connectivity_matched":
                if name not in {"orn", "output"}:
                    raise ValueError("Connectivity matching supports orn/output only")
                current_features = _connectivity_features(graph, indices["orn"])
                columns = [0, 1] if name == "orn" else [2, 3, 4]
                replacement = _matched_sample(
                    biological[name], candidates, original_features[:, columns],
                    current_features[:, columns], graph.node_sign, rng,
                    match_direct=name == "output",
                )
                matching_report[name] = {
                    "method": "random_choice_among_8_nearest_log_features_without_replacement",
                    "exact_sign_match": True,
                    "feature_columns": columns,
                    "biological_mean": original_features[biological[name]][:, columns].mean(axis=0).tolist(),
                    "matched_mean": current_features[replacement][:, columns].mean(axis=0).tolist(),
                    "biological_quantiles": np.quantile(
                        original_features[biological[name]][:, columns], [0.1, 0.5, 0.9], axis=0
                    ).tolist(),
                    "matched_quantiles": np.quantile(
                        current_features[replacement][:, columns], [0.1, 0.5, 0.9], axis=0
                    ).tolist(),
                    "biological_direct_count": int((original_features[biological[name], 4] > 0).sum()),
                    "matched_direct_count": int((current_features[replacement, 4] > 0).sum()),
                    "overlap_with_biological": int(np.intersect1d(replacement, biological[name]).size),
                }
                if name == "orn":
                    matching_report[name].pop("biological_direct_count")
                    matching_report[name].pop("matched_direct_count")
            else:
                replacement = np.sort(rng.choice(candidates, size=len(indices[name]), replace=False))
            indices[name] = replacement
            used.update(map(int, replacement))
    elif io_policy != "biological":
        raise ValueError(f"Unknown io_policy: {io_policy}")

    body_column = next((name for name in ("bodyId", "body_id", "root_id") if name in ordered.columns), None)
    report_groups: dict[str, Any] = {}
    for name, values in indices.items():
        selected = ordered.set_index("node_index").loc[values]
        type_column = "type" if "type" in selected.columns else None
        types = [] if type_column is None else selected[type_column].fillna("<missing>").astype(str).value_counts().head(20).index.tolist()
        report_groups[name] = {
            "count": len(values),
            "node_indices_head": values[:20].tolist(),
            "body_ids_head": [] if body_column is None else selected[body_column].head(20).astype(np.int64).tolist(),
            "top_types": types,
        }
    report = {
        "config_path": str(Path(config_path)),
        "io_policy": io_policy,
        "randomize_groups": list(randomize_groups) if io_policy != "biological" else [],
        "connectivity_matching": matching_report,
        "groups": report_groups,
    }
    return ResolvedGroups(indices=indices, report=report)


def save_group_report(groups: ResolvedGroups, path: str | Path) -> None:
    write_json(path, groups.report)
