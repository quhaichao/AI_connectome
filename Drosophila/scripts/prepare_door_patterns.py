"""Build a measured DoOR odor panel in the exact MaleCNS ORN order."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def _maximin_panel(values: np.ndarray, names: list[str], count: int) -> list[int]:
    """Select the best cosine-diverse panel across all greedy starting odors."""
    norms = np.linalg.norm(values, axis=1)
    if np.any(norms == 0):
        raise ValueError("Candidate panel contains a zero response")
    normalized = values / norms[:, None]
    similarity = normalized @ normalized.T
    best: tuple[tuple[float, ...], float, list[int]] | None = None
    for first in range(len(names)):
        selected = [first]
        while len(selected) < count:
            remaining = [index for index in range(len(names)) if index not in selected]
            selected.append(
                min(
                    remaining,
                    key=lambda index: (float(similarity[index, selected].max()), names[index]),
                )
            )
        panel_similarity = similarity[np.ix_(selected, selected)]
        signature = tuple(
            sorted(panel_similarity[np.triu_indices(count, 1)], reverse=True)
        )
        candidate = (signature, -float(norms[selected].sum()), selected)
        if best is None or candidate[:2] < best[:2]:
            best = candidate
    assert best is not None
    return best[2]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nodes", type=Path, required=True)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--mappings", type=Path, required=True)
    parser.add_argument("--odors", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--exclude-odors", type=Path,
        help="Optional CSV containing InChIKey values to exclude from selection",
    )
    parser.add_argument("--num-odors", type=int, default=16)
    parser.add_argument("--min-glomeruli", type=int, default=35)
    return parser


def main() -> None:
    args = _parser().parse_args()
    nodes = pd.read_parquet(args.nodes)
    orn = nodes[nodes["class"].eq("olfactory")].sort_values("node_index").copy()
    orn["glomerulus"] = orn["type"].str.removeprefix("ORN_")
    responses = pd.read_csv(args.responses, sep=";", index_col=0)
    mappings = pd.read_csv(args.mappings, sep=";")
    odors = pd.read_csv(args.odors, sep=";")
    if "SFR" not in responses.index:
        raise ValueError("DoOR response matrix has no SFR row")

    mapping = mappings[
        mappings["dataset.existing"].fillna(False).astype(bool)
        & mappings["code"].notna()
        & mappings["receptor"].isin(responses.columns)
        & mappings["code"].isin(orn["glomerulus"].dropna())
    ][["receptor", "code"]].drop_duplicates()
    glomeruli = sorted(mapping["code"].unique())
    measured = pd.DataFrame(False, index=responses.index, columns=glomeruli)
    glomerular = pd.DataFrame(np.nan, index=responses.index, columns=glomeruli)
    for glomerulus, rows in mapping.groupby("code"):
        columns = rows["receptor"].tolist()
        glomerular[glomerulus] = responses[columns].mean(axis=1, skipna=True)
        measured[glomerulus] = responses[columns].notna().any(axis=1)

    coverage = measured.sum(axis=1)
    odor_names = odors.set_index("InChIKey")["Name"]
    controls = {"sfr", "oil", "water"}
    valid_keys = {
        key for key, name in odor_names.dropna().items()
        if str(name).casefold() not in controls
    }
    if args.exclude_odors:
        excluded = set(pd.read_csv(args.exclude_odors)["InChIKey"].dropna())
        valid_keys -= excluded
    candidates = [
        key for key in responses.index
        if key in valid_keys and coverage[key] >= args.min_glomeruli
    ]
    if len(candidates) < args.num_odors:
        raise ValueError(
            f"Only {len(candidates)} odors cover >= {args.min_glomeruli} glomeruli"
        )

    # Greedily retain the largest shared measured glomerular panel.
    coverage_panel: list[str] = []
    common = set(measured.columns[measured.loc["SFR"]])
    while len(coverage_panel) < args.num_odors:
        best = max(
            (key for key in candidates if key not in coverage_panel),
            key=lambda key: (len(common & set(measured.columns[measured.loc[key]])), coverage[key], key),
        )
        coverage_panel.append(best)
        common &= set(measured.columns[measured.loc[best]])
    common = sorted(common)
    if not common:
        raise ValueError("Selected odors have no commonly measured glomeruli")

    spontaneous = glomerular.loc["SFR", common]
    eligible = [key for key in candidates if measured.loc[key, common].all()]
    corrected = glomerular.loc[eligible, common].subtract(spontaneous).clip(lower=0.0)
    nonzero = np.linalg.norm(corrected.to_numpy(dtype=np.float64), axis=1) > 0
    eligible = [key for key, keep in zip(eligible, nonzero, strict=True) if keep]
    corrected = corrected.loc[eligible]
    if len(eligible) < args.num_odors:
        raise ValueError("Too few nonzero odors share the selected glomerular panel")
    selected = [eligible[index] for index in _maximin_panel(
        corrected.to_numpy(dtype=np.float64), eligible, args.num_odors
    )]
    response = glomerular.loc[selected, common].subtract(spontaneous).clip(lower=0.0)
    if response.isna().any().any():
        raise ValueError("Unexpected missing value after common-glomerulus selection")
    patterns = np.zeros((len(selected), len(orn)), dtype=np.float32)
    for glomerulus in common:
        patterns[:, orn["glomerulus"].eq(glomerulus).to_numpy()] = (
            response[glomerulus].to_numpy(dtype=np.float32)[:, None]
        )
    if np.any(np.linalg.norm(patterns, axis=1) == 0):
        raise ValueError("At least one selected odor has zero positive response after SFR correction")
    normalized = patterns / np.linalg.norm(patterns, axis=1, keepdims=True)
    pair_similarity = (normalized @ normalized.T)[np.triu_indices(len(patterns), 1)]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, patterns)
    odor_table = odors.set_index("InChIKey").reindex(selected).reset_index()
    odor_table.insert(0, "odor_id", np.arange(len(odor_table)))
    odor_table.to_csv(args.output.with_suffix(".odors.csv"), index=False)
    metadata = {
        "source": "DoOR.data v2.0.1",
        "responses": str(args.responses),
        "mappings": str(args.mappings),
        "nodes": str(args.nodes),
        "num_odors": len(selected),
        "num_orns": len(orn),
        "selected_inchikeys": selected,
        "excluded_odors": str(args.exclude_odors) if args.exclude_odors else None,
        "common_glomeruli": common,
        "common_glomerulus_count": len(common),
        "selection": "multistart greedy maximin cosine diversity after common-mask construction",
        "pairwise_cosine_mean": float(pair_similarity.mean()),
        "pairwise_cosine_max": float(pair_similarity.max()),
        "malecns_glomeruli_without_door": sorted(
            set(orn["glomerulus"].dropna()) - set(mapping["code"])
        ),
        "transform": "max(normalized DoOR response - SFR, 0)",
        "missing_policy": "one common measured-glomerulus mask for every selected odor",
    }
    args.output.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
