"""Fixed-panel MBON structure/function analysis and paired FC interventions.

All graphs are loaded read-only. No NxN whole-CNS matrices are constructed.
"""

from __future__ import annotations

import copy
import gc
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

os.environ.setdefault("MPLCONFIGDIR", "/tmp/malecns-matplotlib")
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from .graph import GraphData
from .groups import resolve_groups
from .io import ensure_empty_dir, load_yaml, read_json, seed_everything, write_json, write_yaml
from .model import FullCNSRateNetwork
from .task import OlfactoryConditioningTask
from .training import _odor_group_ids, _select_plastic_edges, calibrate_readout


def correlation(values: np.ndarray) -> np.ndarray:
    """Columns are neurons; constant neurons stay undefined rather than zero FC."""
    values = np.asarray(values, dtype=np.float64)
    centered = values - values.mean(axis=0)
    gram = centered.T @ centered
    scale = np.sqrt(np.maximum(np.diag(gram), 0))
    denominator = np.outer(scale, scale)
    return np.clip(
        np.divide(gram, denominator, out=np.full_like(gram, np.nan), where=denominator > 1e-30),
        -1,
        1,
    )


def upper(matrix: np.ndarray) -> np.ndarray:
    return matrix[np.triu_indices(len(matrix), 1)]


def association(x: np.ndarray, y: np.ndarray, *, rank: bool = False) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = np.asarray(x)[mask], np.asarray(y)[mask]
    if len(x) < 3 or np.ptp(x) < 1e-15 or np.ptp(y) < 1e-15:
        return math.nan
    if rank:
        x, y = pd.Series(x).rank().to_numpy(), pd.Series(y).rank().to_numpy()
    return float(np.corrcoef(x, y)[0, 1])


def activity_views(
    activity: np.ndarray, odors: np.ndarray, window: tuple[int, int] | str
) -> dict[str, np.ndarray]:
    if window == "temporal_max":
        values = np.asarray(activity, dtype=np.float64).max(axis=1)
    else:
        values = np.asarray(activity[:, window[0] : window[1]], dtype=np.float64).mean(axis=1)
    residual = values.copy()
    condition, half_a, half_b = [], [], []
    for odor in np.unique(odors):
        indices = np.flatnonzero(odors == odor)
        mean = values[indices].mean(axis=0)
        condition.append(mean)
        residual[indices] -= mean
        half_a.append(values[indices[::2]].mean(axis=0))
        half_b.append(values[indices[1::2]].mean(axis=0))
    signal = np.asarray(condition)
    centered = signal - signal.mean(axis=0)
    u, s, vt = np.linalg.svd(centered, full_matrices=False)
    return {
        "signal_fc": correlation(signal),
        "residual_fc": correlation(residual),
        "pc1_removed_fc": correlation(centered - np.outer(u[:, 0] * s[0], vt[0])),
        "split_a_fc": correlation(np.asarray(half_a)),
        "split_b_fc": correlation(np.asarray(half_b)),
        "mean_activity": values.mean(axis=0),
        "activity_variance": values.var(axis=0),
    }


class InputProfiles:
    """MBON input profiles on the full source universe, retaining implicit zeros."""

    def __init__(self, graph: GraphData, mbon: np.ndarray, kc: np.ndarray):
        self.mbon = mbon
        positions = np.full(graph.num_nodes, -1, dtype=np.int64)
        positions[mbon] = np.arange(len(mbon))
        self.edges = np.flatnonzero(positions[graph.dst] >= 0)
        self.src = np.asarray(graph.src[self.edges])
        self.rows = positions[graph.dst[self.edges]]
        self.sources, self.columns = np.unique(self.src, return_inverse=True)
        self.source_count = graph.num_nodes
        self.kc_count = len(kc)
        self.kc_columns = np.isin(self.sources, kc)
        self.base = np.asarray(graph.weight[self.edges], dtype=np.float64)
        self.counts = np.asarray(graph.count[self.edges], dtype=np.float64)
        self.node_positions = positions
        self.indegree = np.bincount(self.rows, minlength=len(mbon))

    def matrices(self, weights: np.ndarray) -> dict[str, np.ndarray]:
        profiles = np.zeros((len(self.mbon), len(self.sources)), dtype=np.float64)
        np.add.at(profiles, (self.rows, self.columns), weights)
        direct = np.zeros((len(self.mbon), len(self.mbon)))
        source_positions = self.node_positions[self.src]
        keep = source_positions >= 0
        np.add.at(direct, (self.rows[keep], source_positions[keep]), weights[keep])
        return {
            "all_is": input_similarity(profiles, self.source_count),
            "kc_is": input_similarity(profiles[:, self.kc_columns], self.kc_count),
            "direct_signed": (direct + direct.T) / 2,
            "direct_abs": (np.abs(direct) + np.abs(direct.T)) / 2,
        }

    def current(self, model: FullCNSRateNetwork) -> np.ndarray:
        ids = torch.as_tensor(self.edges, device=model.base_weight.device)
        with torch.no_grad():
            if model.training_mode == "local_plasticity":
                return model.mutable_weight[ids].cpu().numpy().astype(np.float64)
            weights = model.base_weight[ids]
            if model.training_mode == "full_edges":
                weights = weights * model.edge_multiplier(model.edge_delta[ids])
            elif model.training_mode == "constrained_edges":
                selected = model.plastic_edge_indices.cpu().numpy()
                locations = np.searchsorted(selected, self.edges)
                valid = locations < len(selected)
                valid[valid] &= selected[locations[valid]] == self.edges[valid]
                weights = weights.clone()
                weights[torch.as_tensor(np.flatnonzero(valid), device=ids.device)] *= (
                    model.edge_multiplier(
                        model.edge_delta[torch.as_tensor(locations[valid], device=ids.device)]
                    )
                )
            return weights.cpu().numpy().astype(np.float64)


def input_similarity(profiles: np.ndarray, universe: int) -> np.ndarray:
    if universe < profiles.shape[1] or universe < 2:
        raise ValueError("Invalid presynaptic source universe")
    sums = profiles.sum(axis=1)
    gram = profiles @ profiles.T - np.outer(sums, sums) / universe
    scale = np.sqrt(np.maximum(np.diag(gram), 0))
    denominator = np.outer(scale, scale)
    return np.clip(
        np.divide(gram, denominator, out=np.full_like(gram, np.nan), where=denominator > 1e-30),
        -1,
        1,
    )


def difference_stat(fc: np.ndarray, similarity: np.ndarray, direct: np.ndarray) -> float:
    x, y, z = upper(fc), upper(similarity), upper(direct)
    mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    return association(x[mask], y[mask]) - association(x[mask], z[mask])


def node_bootstrap(
    fc: np.ndarray, similarity: np.ndarray, direct: np.ndarray, *, seed: int, repeats: int = 200
) -> tuple[float, float]:
    """Exploratory neuron-resampling interval, NOT independent biological replication."""
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(repeats):
        nodes = rng.integers(0, len(fc), len(fc))
        a, b = np.triu_indices(len(nodes), 1)
        keep = nodes[a] != nodes[b]
        a, b = nodes[a[keep]], nodes[b[keep]]
        x, y, z = fc[a, b], similarity[a, b], direct[a, b]
        mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
        values.append(association(x[mask], y[mask]) - association(x[mask], z[mask]))
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    return tuple(np.quantile(values, [0.025, 0.975])) if len(values) else (math.nan, math.nan)


def pair_onsets(
    steps: np.ndarray,
    fc: np.ndarray,
    similarity: np.ndarray,
    threshold: float = 0.5,
    fc_floor: float = 0.01,
    is_floor: float = 0.001,
) -> pd.DataFrame:
    """Positive, sustained rises; decreases are not relabeled as increases."""
    f, s = np.stack([upper(m) for m in fc]), np.stack([upper(m) for m in similarity])
    df, ds = f - f[0], s - s[0]
    rows = []
    for pair in range(f.shape[1]):
        if not np.isfinite(df[:, pair]).all() or not np.isfinite(ds[:, pair]).all():
            continue
        # Require a net rise, so a transient peak is not declared structural alignment.
        if df[-1, pair] < fc_floor or ds[-1, pair] < is_floor:
            continue
        onsets = []
        for delta in (df[:, pair], ds[:, pair]):
            above = delta >= threshold * delta.max()
            hits = np.flatnonzero(above[:-1] & above[1:])
            onsets.append(int(steps[hits[0]]) if len(hits) else None)
        if all(value is not None for value in onsets):
            rows.append(
                {
                    "pair": pair,
                    "fc_onset": onsets[0],
                    "is_onset": onsets[1],
                    "delay": onsets[1] - onsets[0],
                    "threshold": threshold,
                }
            )
    return pd.DataFrame(rows, columns=["pair", "fc_onset", "is_onset", "delay", "threshold"])


def prediction(
    fc: np.ndarray,
    similarities: np.ndarray,
    sc: np.ndarray,
    mean: np.ndarray,
    variance: np.ndarray,
    indegree: np.ndarray,
    *,
    early: int,
    seed: int,
    extra_covariates: np.ndarray | None = None,
) -> dict[str, float | int]:
    """Future IS change, controlling early IS; split neurons, not dependent pairs."""
    a, b = np.triu_indices(fc.shape[1], 1)
    early_is = upper(similarities[early])
    target = upper(similarities[-1]) - early_is
    covariates = np.column_stack(
        [
            upper(similarities[0]),
            early_is,
            upper(sc),
            mean[early][a] + mean[early][b],
            variance[early][a] + variance[early][b],
            indegree[a] + indegree[b],
        ]
    )
    if extra_covariates is not None:
        covariates = np.column_stack([covariates, extra_covariates])
    predictor = upper(fc[early])
    valid = np.isfinite(covariates).all(axis=1) & np.isfinite(target) & np.isfinite(predictor)
    if valid.sum() < 20 or np.std(target[valid]) < 1e-10:
        return {
            "pairs": int(valid.sum()),
            "partial_r": math.nan,
            "heldout_delta_r2": math.nan,
            "prediction_splits": 0,
        }
    partial_scale = covariates[valid].std(axis=0)
    partial_scale[partial_scale < 1e-30] = 1
    baseline = np.column_stack(
        [
            np.ones(valid.sum()),
            (covariates[valid] - covariates[valid].mean(axis=0)) / partial_scale,
        ]
    )
    residual_y = target[valid] - baseline @ np.linalg.lstsq(baseline, target[valid], rcond=None)[0]
    residual_x = (
        predictor[valid] - baseline @ np.linalg.lstsq(baseline, predictor[valid], rcond=None)[0]
    )
    rng = np.random.default_rng(seed)
    changes = []
    for _ in range(20):
        nodes = rng.permutation(fc.shape[1])
        train_nodes = np.zeros(fc.shape[1], dtype=bool)
        train_nodes[nodes[: len(nodes) * 2 // 3]] = True
        train = valid & train_nodes[a] & train_nodes[b]
        test = valid & ~train_nodes[a] & ~train_nodes[b]
        if train.sum() < 20 or test.sum() < 10:
            continue
        center, scale = covariates[train].mean(axis=0), covariates[train].std(axis=0)
        scale[scale < 1e-30] = 1
        x = np.column_stack([np.ones(len(target)), (covariates - center) / scale])
        pscale = max(predictor[train].std(), 1e-12)
        full = np.column_stack([x, (predictor - predictor[train].mean()) / pscale])
        denominator = np.square(target[test] - target[test].mean()).sum()
        if denominator < 1e-20:
            continue
        errors = []
        for design in (x, full):
            beta = np.linalg.lstsq(design[train], target[train], rcond=None)[0]
            errors.append(np.square(target[test] - design[test] @ beta).sum())
        changes.append((errors[0] - errors[1]) / denominator)
    return {
        "pairs": int(valid.sum()),
        "partial_r": association(residual_x, residual_y),
        "heldout_delta_r2": float(np.median(changes)) if changes else math.nan,
        "prediction_splits": len(changes),
    }


class FCPerturbation:
    """Within-minibatch reassignment preserves exact per-neuron activity marginals.

    A shared permutation of both neurons preserves pair FC exactly. The sham's
    total RMS is matched approximately. Legacy decrease changes one neuron;
    paired_decrease reindexes both neurons for either active direction (the
    configuration also accepts paired_reassignment). Increase maximizes FC and
    includes identity to avoid lowering FC when already at the ceiling. All modes
    alter relationships with other neurons, so none is a pure FC-only intervention.
    """

    def __init__(
        self,
        pairs: list[tuple[int, int]],
        mode: str,
        seed: int,
        window: tuple[int, int],
        candidates: int = 64,
        target_schedule: dict[tuple[int, int, int, int], float] | None = None,
        paired_decrease: bool = False,
    ):
        if mode not in {"decrease", "increase", "preserve"} or candidates < 2:
            raise ValueError("Intervention requires decrease/increase/preserve and >=2 candidates")
        self.pairs, self.mode, self.window = pairs, mode, window
        self.generator = torch.Generator(device="cpu").manual_seed(seed)
        self.candidates = candidates
        self.target_schedule = target_schedule
        self.paired_decrease = paired_decrease
        self.training_step = 0
        self.strata: torch.Tensor | None = None
        self.records: list[dict[str, float | int]] = []

    def __call__(self, state: torch.Tensor, time_index: int) -> torch.Tensor:
        if not self.window[0] <= time_index < self.window[1] or not self.pairs:
            return state
        result = state.clone()
        for first, second in self.pairs:
            x, y = state[:, first].detach(), state[:, second].detach()
            xc, yc = x - x.mean(), y - y.mean()
            denominator = xc.norm() * yc.norm()
            if float(denominator) < 1e-20:
                continue
            if self.strata is None:
                permutations = torch.stack(
                    [
                        torch.randperm(len(y), generator=self.generator)
                        for _ in range(self.candidates)
                    ]
                )
            else:
                if len(self.strata) != len(y):
                    raise ValueError("Permutation strata must match the minibatch")
                strata = self.strata.cpu()
                blocks = [
                    torch.nonzero(strata == label, as_tuple=True)[0]
                    for label in torch.unique(strata)
                ]
                candidates_list = []
                for _ in range(self.candidates):
                    permutation = torch.arange(len(y))
                    for block in blocks:
                        permutation[block] = block[
                            torch.randperm(len(block), generator=self.generator)
                        ]
                    candidates_list.append(permutation)
                permutations = torch.stack(candidates_list)
            permutations = permutations.to(state.device)
            if self.mode == "increase":
                # Identity guarantees that correlation never decreases when candidates
                # offer no further headroom. The common shuffle still treats both cells.
                permutations = torch.cat(
                    [
                        permutations,
                        torch.arange(len(y), device=state.device)[None],
                    ]
                )
            if self.mode == "preserve":
                # Short swaps cover small amplitudes that random full permutations miss.
                swaps = []
                for left in range(len(y)):
                    for right in range(left + 1, len(y)):
                        if self.strata is not None and self.strata[left] != self.strata[right]:
                            continue
                        permutation = torch.arange(len(y))
                        permutation[left], permutation[right] = right, left
                        swaps.append(permutation)
                if swaps:
                    permutations = torch.cat([permutations, torch.stack(swaps).to(state.device)])
            candidates = y[permutations]
            scores = ((candidates - y.mean()) * xc).sum(dim=1) / denominator
            before = (xc * yc).sum() / denominator
            rms = (candidates - y).square().mean(dim=1).sqrt()
            shared = permutations[0]
            if self.mode in {"decrease", "increase"} and self.paired_decrease:
                # Common reindexing leaves candidate FC unchanged while both cells are treated.
                candidates = candidates[:, shared]
                rms = ((candidates - y).square() + (x[shared] - x).square()).mean(1).sqrt()
            decrease = int(scores.argmin())
            active_choice = int(scores.argmax()) if self.mode == "increase" else decrease
            target_rms = rms[active_choice]
            if self.target_schedule is not None:
                address = (self.training_step, time_index, first, second)
                if address not in self.target_schedule:
                    continue
                target_rms = target_rms.new_tensor(self.target_schedule[address])
            if self.mode == "preserve":
                # Joint reassignment preserves FC and both marginal distributions.
                rms = ((candidates - y).square() + (x[permutations] - x).square()).mean(1).sqrt()
            matched = (rms - target_rms).abs() <= 0.2 * target_rms.clamp_min(1e-20)
            chosen = (
                active_choice if self.mode != "preserve" else int((rms - target_rms).abs().argmin())
            )
            if self.mode == "preserve":
                result[:, first] = state[permutations[chosen], first]
            if self.mode in {"decrease", "increase"} and self.paired_decrease:
                result[:, first] = state[shared, first]
                result[:, second] = state[permutations[chosen][shared], second]
            else:
                result[:, second] = state[permutations[chosen], second]
            changed_x = result[:, first].detach() - result[:, first].detach().mean()
            changed_y = result[:, second].detach() - result[:, second].detach().mean()
            achieved = (changed_x * changed_y).sum() / denominator
            self.records.append(
                {
                    "time": time_index,
                    "step": self.training_step,
                    "first": first,
                    "second": second,
                    "fc_before": float(before),
                    "fc_after": float(achieved),
                    "activity_rms": float(rms[chosen]),
                    "target_rms": float(target_rms),
                    "rms_matched": int(matched[chosen]),
                    "changed_neurons": 1
                    if self.mode != "preserve" and not self.paired_decrease
                    else 2,
                }
            )
        return result


@torch.no_grad()
def probe_model(
    model: FullCNSRateNetwork,
    task: OlfactoryConditioningTask,
    mbon: np.ndarray,
    *,
    repeats: int,
    batch_size: int,
    seed: int,
    window: tuple[int, int],
    extra_indices: np.ndarray | None = None,
) -> dict[str, Any]:
    task.generator.manual_seed(seed)
    model.eval()
    activities, odors, logits, labels = [], [], [], []
    device = model.base_weight.device
    indices = torch.as_tensor(
        mbon if extra_indices is None else np.concatenate([mbon, extra_indices]), device=device
    )
    for start in range(0, task.num_odors * repeats, batch_size):
        batch = task.sample(
            min(batch_size, task.num_odors * repeats - start),
            device,
            step=0,
            reinforced=False,
            balanced=True,
            balanced_start=start,
        )
        output, activity, _ = model(batch.sensory, batch.dopamine, record_indices=indices)
        activities.append(activity.cpu().numpy())
        odors.append(batch.odor_ids.cpu().numpy())
        logits.append(output.cpu())
        labels.append(batch.labels.cpu())
    activity, odor_ids = np.concatenate(activities), np.concatenate(odors)
    extra_activity = activity[:, :, len(mbon) :]
    activity = activity[:, :, : len(mbon)]
    output, target = torch.cat(logits), torch.cat(labels)
    return {
        **activity_views(activity, odor_ids, window),
        "activity": activity,
        "extra_activity": extra_activity,
        "odor_ids": odor_ids,
        "accuracy": float((output.argmax(1) == target).float().mean()),
        "loss": float(torch.nn.functional.cross_entropy(output, target)),
        "predicted_class": output.argmax(1).numpy(),
        "class_labels": target.numpy(),
        "class_confusion": np.bincount(
            target.numpy() * task.num_classes + output.argmax(1).numpy(),
            minlength=task.num_classes**2,
        ).reshape(task.num_classes, task.num_classes),
    }


def select_pairs(
    fc: np.ndarray,
    mbon: np.ndarray,
    count: int,
    fc_range: tuple[float, float] = (0.2, 0.98),
    target: float | None = None,
) -> list[tuple[int, int]]:
    a, b = np.triu_indices(len(fc), 1)
    values = fc[a, b]
    eligible = np.flatnonzero(np.isfinite(values) & (values > fc_range[0]) & (values < fc_range[1]))
    used, pairs = set(), []
    order = (
        np.argsort(values[eligible])[::-1]
        if target is None
        else np.argsort(abs(values[eligible] - target), kind="stable")
    )
    for index in eligible[order]:
        first, second = int(mbon[a[index]]), int(mbon[b[index]])
        if first not in used and second not in used:
            pairs.append((first, second))
            used.update((first, second))
        if len(pairs) == count:
            break
    return pairs


@torch.no_grad()
def project_input_budgets(
    delta: torch.Tensor, base: torch.Tensor, groups: torch.Tensor
) -> torch.Tensor:
    """Keep each postsynaptic/sign group's initial absolute input sum, within ±3 log bounds."""
    count = int(groups.max()) + 1
    target = torch.zeros(count, device=base.device, dtype=base.dtype).index_add_(
        0, groups, base.abs()
    )
    low = torch.full_like(target, float(delta.min()) - 3.0)
    high = torch.full_like(target, float(delta.max()) + 3.0)
    for _ in range(40):
        center = (low + high) / 2
        weights = base.abs() * (delta - center[groups]).clamp(-3, 3).exp()
        mass = torch.zeros_like(target).index_add_(0, groups, weights)
        low = torch.where(mass > target, center, low)
        high = torch.where(mass > target, high, center)
    return (delta - ((low + high) / 2)[groups]).clamp(-3, 3)


def learning_rate_factor(milestones: dict, step: int) -> float:
    factor = 1.0
    for milestone, value in sorted((int(k), float(v)) for k, v in milestones.items()):
        if milestone < 0 or not 0 < value <= 1:
            raise ValueError(
                "Learning-rate milestones require nonnegative steps and factors in (0,1]"
            )
        if step >= milestone:
            factor = value
    return factor


def protocol_optimizer(model, protocol, condition):
    groups = [{"params": list(model.readout.parameters()), "lr": protocol.get("readout_lr", 0.001)}]
    if model.edge_delta is not None:
        groups.append(
            {
                "params": [model.edge_delta],
                "lr": condition.get("edge_lr", protocol.get("edge_lr", 0.03)),
            }
        )
    config = condition.get("optimizer", protocol.get("optimizer", {}))
    name = config.get("name", "adamw")
    decay = float(config.get("weight_decay", 0.0001))
    if name == "adamw":
        return torch.optim.AdamW(groups, weight_decay=decay)
    if name == "sgd":
        return torch.optim.SGD(
            groups, weight_decay=decay, momentum=float(config.get("momentum", 0.0))
        )
    raise ValueError(f"Unknown protocol optimizer: {name}")


def run_protocol(
    config_path: str | Path, *, step_observer=None, resume_from=None
) -> dict[str, Any]:
    protocol = load_yaml(config_path)
    if resume_from is not None:
        if len(protocol["seeds"]) != 1 or len(protocol["conditions"]) != 1:
            raise ValueError("Resume requires exactly one seed and condition")
        if protocol.get("input_diagnostics") or protocol["conditions"][0].get("perturbation"):
            raise ValueError("Resume currently supports unperturbed runs without input diagnostics")
    base_path = Path(config_path).parent / protocol.get("base_config", "base.yaml")
    base = load_yaml(base_path)
    root = ensure_empty_dir(protocol["output_root"])
    write_yaml(root / "protocol.yaml", protocol)
    write_yaml(root / "resolved_base.yaml", base)
    graph = GraphData.load(base["graph_dir"])
    groups = resolve_groups(graph.nodes(), base["cell_groups"], seed=1, graph=graph).indices
    groups["pn"] = graph.nodes().loc[lambda n: n["class"].eq("ALPN"), "node_index"].to_numpy()
    mbon = groups["mbon"]
    profiles = InputProfiles(graph, mbon, groups["kc"])
    kc_panel = np.sort(
        np.random.default_rng(7103).choice(
            groups["kc"],
            size=min(int(protocol.get("kc_panel_size", 0)), len(groups["kc"])),
            replace=False,
        )
    )
    kc_profiles = InputProfiles(graph, kc_panel, groups["pn"]) if len(kc_panel) else None
    pn_panel = groups["pn"] if protocol.get("record_pn_panel", False) else np.array([], np.int64)
    pn_profiles = InputProfiles(graph, pn_panel, groups["orn"]) if len(pn_panel) else None
    extra_panel = np.concatenate([kc_panel, pn_panel])
    anatomical = profiles.matrices(profiles.counts)
    np.savez_compressed(root / "anatomical_structure.npz", **anatomical, node_indices=mbon)
    graph.nodes().set_index("node_index").loc[mbon].to_csv(root / "mbon_annotations.csv")
    orn_types = _odor_group_ids(graph.nodes(), groups, base["model"], base["cell_groups"], 1)
    steps = int(protocol["steps"])
    snapshots = sorted({0, steps, *protocol["snapshot_steps"]})
    if any(step < 0 or step > steps for step in snapshots):
        raise ValueError("Snapshot steps outside training range")
    if protocol["probe_repeats"] < 2:
        raise ValueError("At least two repeats per odor are required")
    window = tuple(protocol["response_window"])
    if (
        not 0
        <= window[0]
        < window[1]
        <= protocol.get("task", {}).get("sequence_length", base["task"]["sequence_length"])
    ):
        raise ValueError("Response window outside probe sequence (probes are unreinforced)")
    results = []
    for seed in protocol["seeds"]:
        for condition in protocol["conditions"]:
            name, mode = condition["name"], condition["training_mode"]
            out = ensure_empty_dir(root / f"{name}-seed{seed}")
            seed_everything(seed)
            device = torch.device(protocol.get("device", base["device"]))
            if device.type == "cuda" and not torch.cuda.is_available():
                raise RuntimeError("CUDA unavailable; run in the authorized GPU environment")
            mc = copy.deepcopy(base["model"])
            mc.update(condition.get("model", {}))
            mc["training_mode"] = mode
            task_config = dict(base["task"])
            task_config.update(protocol.get("task", {}))
            task_config.update(condition.get("task", {}))
            task_config["reversal_step"] = None
            train_task = OlfactoryConditioningTask(
                task_config, len(groups["orn"]), seed + 100, orn_group_ids=orn_types
            )
            plastic = _select_plastic_edges(graph, groups, mc, seed)
            model = FullCNSRateNetwork(
                graph,
                groups,
                plastic,
                training_mode=mode,
                leak=mc.get("leak", 0.2),
                activation=mc.get("activation", "relu"),
                recurrent_backend=mc.get("recurrent_backend", "sparse_fixed"),
                gradient_checkpointing=mc.get("gradient_checkpointing", False),
                train_readout=mc.get("train_readout", True),
                num_classes=train_task.num_classes,
                cached_fixed_backward=mc.get("cached_fixed_backward", False),
                readout_pool=mc.get("readout_pool", "temporal_max"),
                readout_window=tuple(mc["readout_window"]) if mc.get("readout_window") else None,
                local_learning_rate=mc.get("local_learning_rate", 3000),
                local_homeostasis=mc.get("local_homeostasis", 0.0001),
                local_eligibility_decay=mc.get("local_eligibility_decay", 0.9),
                local_max_factor=mc.get("local_max_factor", 5.0),
            ).to(device)
            readout_std = condition.get("readout_init_std")
            if readout_std is not None:
                if not math.isfinite(float(readout_std)) or float(readout_std) <= 0:
                    raise ValueError("readout_init_std must be finite and positive")
                generator = torch.Generator(device="cpu").manual_seed(seed)
                with torch.no_grad():
                    values = torch.randn(model.readout.weight.shape, generator=generator) * float(
                        readout_std
                    )
                    model.readout.weight.copy_(values.to(device))
                    model.readout.bias.zero_()
            probe_config = dict(task_config, concentration_min=1.0, concentration_max=1.0)
            probe_config.update(protocol.get("probe_task", {}))
            probe_config.update(condition.get("probe_task", {}))
            probe_task = OlfactoryConditioningTask(
                probe_config,
                len(groups["orn"]),
                protocol.get("calibration_seed", seed + 200),
                orn_group_ids=orn_types,
            )
            calibrate_readout(
                model,
                probe_task,
                samples=protocol["probe_repeats"] * task_config["num_odors"],
                batch_size=protocol["probe_batch_size"],
                min_scale=1e-6,
                device=device,
            )
            initial = probe_model(
                model,
                probe_task,
                mbon,
                repeats=protocol["probe_repeats"],
                batch_size=protocol["probe_batch_size"],
                seed=seed + 60000,
                window=window,
            )
            perturbation_site = condition.get("perturbation_site", "state")
            if perturbation_site not in {"state", "readout_features"}:
                raise ValueError("Unknown perturbation site")
            selection_fc = (
                activity_views(initial["activity"], initial["odor_ids"], "temporal_max")[
                    "signal_fc"
                ]
                if perturbation_site == "readout_features"
                else initial["signal_fc"]
            )
            pairs = select_pairs(
                selection_fc,
                mbon,
                protocol.get("perturb_pairs", 3),
                tuple(condition.get("pair_fc_range", (0.2, 0.98))),
                condition.get("pair_fc_target"),
            )
            perturb_mode = condition.get("perturbation")
            pair_reference = condition.get("pair_reference_run")
            if condition.get("pair_reference_condition"):
                pair_reference = str(root / f"{condition['pair_reference_condition']}-seed{seed}")
            if pair_reference:
                reference = read_json(Path(pair_reference.format(seed=seed)) / "manifest.json")
                if (
                    reference["seed"] != seed
                    or reference["valence_map"] != train_task.initial_valence.tolist()
                ):
                    raise ValueError("Pair reference must match seed and task labels")
                pairs = [tuple(pair) for pair in reference["pairs"]]
            target_schedule = None
            if perturb_mode == "preserve":
                target_name = condition.get(
                    "target_condition", name.replace("preserve", "decrease")
                )
                target_path = root / f"{target_name}-seed{seed}" / "perturbation_checks.csv"
                if not target_path.exists():
                    raise ValueError(
                        "Run the paired active intervention before its preserve control"
                    )
                # Reuse the decrease branch's independent selection exactly; CUDA
                # reduction roundoff can otherwise reorder nearly tied pair scores.
                pairs = [
                    tuple(pair) for pair in read_json(target_path.parent / "manifest.json")["pairs"]
                ]
                target_events = pd.read_csv(target_path)
                target_schedule = {
                    (int(row.step), int(row.time), int(row.first), int(row.second)): float(
                        row.activity_rms
                    )
                    for row in target_events.itertuples()
                }
            intervention_pairs = pairs
            if perturbation_site == "readout_features":
                if (
                    not np.array_equal(groups["output"], mbon)
                    or model.readout_pool != "temporal_max"
                ):
                    raise ValueError(
                        "Feature FC intervention requires the MBON temporal_max readout"
                    )
                intervention_pairs = [
                    (int(np.searchsorted(mbon, a)), int(np.searchsorted(mbon, b))) for a, b in pairs
                ]
            intervention = (
                FCPerturbation(
                    intervention_pairs,
                    perturb_mode,
                    seed + 50000,
                    (0, 1)
                    if perturbation_site == "readout_features"
                    else tuple(condition.get("perturbation_window", window)),
                    target_schedule=target_schedule,
                    paired_decrease=condition.get(
                        "paired_reassignment", condition.get("paired_decrease", False)
                    ),
                )
                if perturb_mode
                else None
            )
            if perturb_mode and not pairs:
                raise RuntimeError("No nonconstant high-FC pairs available for intervention")
            optimizer = protocol_optimizer(model, protocol, condition)
            # Optional independently sampled decoder warmup, with internal weights frozen.
            warmup_steps = int(condition.get("decoder_warmup_steps", 0))
            if warmup_steps:
                for parameter in model.readout.parameters():
                    parameter.requires_grad_(True)
                decoder_optimizer = torch.optim.AdamW(model.readout.parameters(), lr=0.003)
                probe_task.generator.manual_seed(seed + 90000)
                for warmup in range(warmup_steps):
                    batch = probe_task.sample(
                        protocol["batch_size"], device, step=0, reinforced=False
                    )
                    with torch.no_grad():
                        _, recorded, _ = model(
                            batch.sensory, batch.dopamine, record_indices=model.group_output
                        )
                        features = model.pool_recorded_output(recorded)
                        features = (features - model.readout_center) / model.readout_scale
                    decoder_optimizer.zero_grad(set_to_none=True)
                    torch.nn.functional.cross_entropy(
                        model.readout(features), batch.labels
                    ).backward()
                    decoder_optimizer.step()
                for parameter in model.readout.parameters():
                    parameter.requires_grad_(mc.get("train_readout", True))
                del decoder_optimizer
            start_step = 0
            if resume_from is not None:
                if mode != "constrained_edges" or warmup_steps:
                    raise ValueError("Resume requires constrained_edges without decoder warmup")
                checkpoint = torch.load(resume_from, map_location="cpu", weights_only=False)
                start_step = int(checkpoint["step"])
                if not 0 <= start_step <= steps:
                    raise ValueError("Checkpoint step outside requested training range")
                parameters = dict(model.named_parameters())
                if parameters.keys() != checkpoint["parameters"].keys():
                    raise ValueError("Checkpoint parameter names differ")
                with torch.no_grad():
                    for key, parameter in parameters.items():
                        parameter.copy_(checkpoint["parameters"][key])
                    model.readout_center.copy_(checkpoint["readout_center"])
                    model.readout_scale.copy_(checkpoint["readout_scale"])
                optimizer.load_state_dict(checkpoint["optimizer"])
                train_task.generator.set_state(checkpoint["train_generator"])
                torch.set_rng_state(checkpoint["torch_rng"])
                if device.type == "cuda":
                    torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
                write_json(
                    out / "resume_source.json",
                    {"checkpoint": str(Path(resume_from).resolve()), "start_step": start_step},
                )
            np.savez_compressed(
                out / "initial_readout.npz",
                readout_weight=model.readout.weight.detach().cpu().numpy(),
                readout_bias=model.readout.bias.detach().cpu().numpy(),
                readout_center=model.readout_center.detach().cpu().numpy(),
                readout_scale=model.readout_scale.detach().cpu().numpy(),
            )
            saved, metrics, update_records = [], [], []
            initial_plastic = model.base_weight[model.plastic_edge_indices].detach().clone()
            pathway_masks = {}
            for pathway, pre, post in [
                ("kc_mbon", groups["kc"], groups["mbon"]),
                ("pn_kc", groups["pn"], groups["kc"]),
                ("mbon_mbon", groups["mbon"], groups["mbon"]),
            ]:
                mask = np.isin(graph.src[plastic], pre) & np.isin(graph.dst[plastic], post)
                pathway_masks[pathway] = torch.as_tensor(mask, device=device)
            if protocol.get("extended_edge_diagnostics", False):
                pathway_masks["other"] = ~torch.stack(list(pathway_masks.values())).any(0)
            recurrent_mask = pathway_masks["mbon_mbon"]
            recurrent_ids = torch.nonzero(recurrent_mask).flatten()
            recurrent_base = initial_plastic[recurrent_mask]
            if len(recurrent_ids):
                addresses = graph.dst[plastic][recurrent_mask.cpu().numpy()] * 2 + (
                    recurrent_base.cpu().numpy() < 0
                )
                _, group_ids = np.unique(addresses, return_inverse=True)
                budget_groups = torch.as_tensor(group_ids, device=device)
                initial_budgets = torch.zeros(int(group_ids.max()) + 1, device=device).index_add_(
                    0, budget_groups, recurrent_base.abs()
                )
            preserve_budget = bool(condition.get("preserve_recurrent_input_budget", False))
            if preserve_budget and (mode != "constrained_edges" or not len(recurrent_ids)):
                raise ValueError("Recurrent input budgets require constrained recurrent plasticity")
            multipliers = {
                key: float(
                    condition.get("pathway_update_multipliers", {}).get(
                        key,
                        condition.get("recurrent_update_multiplier", 1.0)
                        if key == "mbon_mbon"
                        else 1.0,
                    )
                )
                for key in pathway_masks
            }
            if any(not math.isfinite(value) or value <= 0 for value in multipliers.values()):
                raise ValueError("Pathway update multipliers must be positive and finite")
            started = time.perf_counter()
            np.save(out / "plastic_edge_indices.npy", plastic)
            np.save(out / "odor_patterns.npy", train_task.patterns.numpy())
            if protocol.get("input_diagnostics", False):
                diagnostic_rows = []
                diagnostic_indices = torch.as_tensor(
                    np.concatenate([mbon, kc_panel]), device=device
                )
                probe_task.generator.manual_seed(seed + 70000)
                with torch.no_grad():
                    batch = probe_task.sample(32, device, step=0, reinforced=False, balanced=True)
                    noiseless = torch.zeros_like(batch.sensory)
                    noiseless[
                        :, probe_task.odor_start : probe_task.odor_start + probe_task.odor_steps
                    ] = (
                        probe_task.patterns[batch.odor_ids.cpu()].to(device).unsqueeze(1)
                        * probe_task.odor_amplitude
                    )
                    for stimulus, sensory in [
                        ("regular", batch.sensory),
                        ("odor_only", noiseless),
                        ("noise_only", batch.sensory - noiseless),
                        ("blank", torch.zeros_like(noiseless)),
                    ]:
                        _, activity, _ = model(
                            sensory, batch.dopamine, record_indices=diagnostic_indices
                        )
                        for panel, values in [
                            ("mbon", activity[:, :, : len(mbon)]),
                            ("kc", activity[:, :, len(mbon) :]),
                        ]:
                            if values.shape[-1] == 0:
                                continue
                            values = values.cpu().numpy()
                            for t in range(values.shape[1]):
                                diagnostic_rows.append(
                                    {
                                        "stimulus": stimulus,
                                        "panel": panel,
                                        "time": t,
                                        "activity_rms": float(np.sqrt(np.mean(values[:, t] ** 2))),
                                        "active_fraction": float(np.mean(values[:, t] > 1e-8)),
                                        "participation_fraction": float(
                                            np.mean(
                                                values[:, t].mean(axis=1) ** 2
                                                / np.maximum(
                                                    (values[:, t] ** 2).mean(axis=1), 1e-30
                                                )
                                            )
                                        ),
                                    }
                                )
                pd.DataFrame(diagnostic_rows).to_csv(out / "input_diagnostics.csv", index=False)
            for step in range(start_step, steps + 1):
                # Optional recording must leave parameters and training RNG unchanged.
                if step_observer is not None:
                    step_observer(
                        model=model, step=step, out=out, optimizer=optimizer, train_task=train_task
                    )
                lr_factor = learning_rate_factor(protocol.get("lr_milestones", {}), step)
                optimizer.param_groups[0]["lr"] = protocol.get("readout_lr", 0.001) * lr_factor
                if len(optimizer.param_groups) > 1:
                    optimizer.param_groups[1]["lr"] = (
                        condition.get("edge_lr", protocol.get("edge_lr", 0.03)) * lr_factor
                    )
                if step in snapshots:
                    measured = probe_model(
                        model,
                        probe_task,
                        mbon,
                        repeats=protocol["probe_repeats"],
                        batch_size=protocol["probe_batch_size"],
                        seed=protocol.get("probe_seed", seed + 40000),
                        window=window,
                        extra_indices=(
                            extra_panel
                            if step in protocol.get("pn_snapshot_steps", snapshots)
                            else kc_panel
                        )
                        if len(extra_panel)
                        else None,
                    )
                    weights = profiles.current(model)
                    with torch.no_grad():
                        if mode == "local_plasticity":
                            current_plastic = model.mutable_weight[model.plastic_edge_indices]
                        elif model.edge_delta is not None:
                            current_plastic = initial_plastic * model.edge_delta.clamp(-3, 3).exp()
                        else:
                            current_plastic = initial_plastic
                        change = current_plastic - initial_plastic
                        relative_l1 = float(
                            change.abs().sum() / initial_plastic.abs().sum().clamp_min(1e-30)
                        )
                        relative_l2 = float(change.norm() / initial_plastic.norm().clamp_min(1e-30))
                    changed_counts = {}
                    if protocol.get("extended_edge_diagnostics", False):
                        changed_counts = {"changed_edges": int(torch.count_nonzero(change))}
                        for pathway, mask in pathway_masks.items():
                            changed_counts[f"{pathway}_changed_edges"] = int(
                                torch.count_nonzero(change[mask])
                            )
                    pathway_changes = {}
                    for pathway, mask in pathway_masks.items():
                        pathway_changes[f"{pathway}_relative_l1"] = float(
                            change[mask].abs().sum()
                            / initial_plastic[mask].abs().sum().clamp_min(1e-30)
                        )
                        pathway_changes[f"{pathway}_relative_l2"] = float(
                            change[mask].norm() / initial_plastic[mask].norm().clamp_min(1e-30)
                        )
                        pathway_changes[f"{pathway}_edge_count"] = int(mask.sum())
                    if len(recurrent_ids):
                        current_budgets = torch.zeros_like(initial_budgets).index_add_(
                            0, budget_groups, current_plastic[recurrent_mask].abs()
                        )
                        valid_budgets = initial_budgets > 0
                        pathway_changes["recurrent_budget_max_relative_error"] = float(
                            (
                                (current_budgets - initial_budgets).abs()[valid_budgets]
                                / initial_budgets[valid_budgets]
                            ).max()
                        )
                    baseline = profiles.base
                    dot = np.bincount(
                        profiles.rows, weights=baseline * weights, minlength=len(mbon)
                    )
                    norm = np.bincount(profiles.rows, weights=baseline**2, minlength=len(mbon))
                    gain = np.divide(dot, norm, out=np.ones_like(dot), where=norm > 0)
                    shape_energy = np.sum((weights - baseline * gain[profiles.rows]) ** 2)
                    change_energy = np.sum((weights - baseline) ** 2)
                    shape_fraction = (
                        float(shape_energy / change_energy) if change_energy > 1e-25 else 0.0
                    )
                    clamp_fraction = (
                        float((model.edge_delta.abs() >= 3).float().mean())
                        if model.edge_delta is not None
                        else 0.0
                    )
                    structural = profiles.matrices(weights)
                    np.savez_compressed(
                        out / f"connectome_step_{step:08d}.npz",
                        **{
                            k: v
                            for k, v in measured.items()
                            if k != "extra_activity" or not protocol.get("record_pn_panel", False)
                        },
                        **structural,
                        node_indices=mbon,
                        afferent_weights=weights,
                        afferent_edge_indices=profiles.edges,
                        **(
                            {
                                "readout_credit_axis": (
                                    (model.readout.weight[1] - model.readout.weight[0])
                                    / model.readout_scale
                                )
                                .detach()
                                .cpu()
                                .numpy()
                            }
                            if train_task.num_classes == 2
                            else {
                                "readout_credit_axes": (
                                    (model.readout.weight - model.readout.weight.mean(0))
                                    / model.readout_scale
                                )
                                .detach()
                                .cpu()
                                .numpy()
                            }
                        ),
                    )
                    if kc_profiles is not None:
                        kc_weights = kc_profiles.current(model)
                        np.savez_compressed(
                            out / f"kc_step_{step:08d}.npz",
                            **activity_views(
                                measured["extra_activity"][:, :, : len(kc_panel)],
                                measured["odor_ids"],
                                window,
                            ),
                            **kc_profiles.matrices(kc_weights),
                            node_indices=kc_panel,
                            activity=measured["extra_activity"][:, :, : len(kc_panel)],
                            odor_ids=measured["odor_ids"],
                            afferent_weights=kc_weights,
                            afferent_edge_indices=kc_profiles.edges,
                        )
                    if pn_profiles is not None and step in protocol.get(
                        "pn_snapshot_steps", snapshots
                    ):
                        pn_activity = measured["extra_activity"][:, :, len(kc_panel) :]
                        pn_weights = pn_profiles.current(model)
                        np.savez_compressed(
                            out / f"pn_step_{step:08d}.npz",
                            **activity_views(pn_activity, measured["odor_ids"], window),
                            **pn_profiles.matrices(pn_weights),
                            node_indices=pn_panel,
                            activity=pn_activity,
                            odor_ids=measured["odor_ids"],
                            afferent_weights=pn_weights,
                            afferent_edge_indices=pn_profiles.edges,
                        )
                    saved.append(step)
                    metrics.append(
                        {
                            "step": step,
                            "training_samples": step * protocol["batch_size"],
                            **pathway_changes,
                            **changed_counts,
                            "mbon_input_shape_fraction": shape_fraction,
                            "edge_clamp_fraction": clamp_fraction,
                            "relative_l1": relative_l1,
                            "relative_l2": relative_l2,
                            "accuracy": measured["accuracy"],
                            "loss": measured["loss"],
                            "elapsed_s": time.perf_counter() - started,
                            "lr_factor": lr_factor,
                        }
                    )
                    pd.DataFrame(metrics).to_csv(out / "learning.csv", index=False)
                    pd.DataFrame(update_records).to_csv(out / "updates.csv", index=False)
                    print(
                        f"{name} seed={seed} step={step} acc={measured['accuracy']:.3f}", flush=True
                    )
                if step == steps:
                    break
                model.train()
                batch = train_task.sample(
                    protocol["batch_size"], device, step=step, reinforced=True
                )
                active = (
                    intervention
                    if (
                        intervention
                        and condition.get("perturb_start", protocol["perturb_start"])
                        <= step
                        < condition.get("perturb_stop", protocol["perturb_stop"])
                    )
                    else None
                )
                optimizer.zero_grad(set_to_none=True)
                if active is not None:
                    active.training_step = step
                    active.strata = (
                        batch.labels.detach().cpu()
                        if condition.get("perturb_within_valence", False)
                        else None
                    )
                logits, _, update = model(
                    batch.sensory,
                    batch.dopamine,
                    collect_local_update=mode == "local_plasticity",
                    activity_transform=active if perturbation_site == "state" else None,
                    readout_transform=active if perturbation_site == "readout_features" else None,
                )
                loss = (
                    torch.nn.functional.cross_entropy(logits, batch.labels)
                    + 0.001 * model.prior_loss()
                )
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError(
                        f"Nonfinite training loss: {name} seed={seed} step={step}"
                    )
                gradient_diagnostics = {}
                if loss.requires_grad:
                    loss.backward()
                    gradient = model.edge_delta.grad if model.edge_delta is not None else None
                    gradient_rms = (
                        float(gradient.square().mean().sqrt()) if gradient is not None else math.nan
                    )
                    gradient_diagnostics = {}
                    if (
                        protocol.get("extended_edge_diagnostics", False)
                        and step % 50 == 0
                        and gradient is not None
                    ):
                        gradient_diagnostics["edge_gradient_nonzero_fraction"] = float(
                            (gradient != 0).float().mean()
                        )
                        for pathway, mask in pathway_masks.items():
                            selected_gradient = gradient[mask]
                            gradient_diagnostics[f"{pathway}_gradient_rms"] = (
                                float(selected_gradient.square().mean().sqrt())
                                if selected_gradient.numel()
                                else 0.0
                            )
                            gradient_diagnostics[f"{pathway}_gradient_nonzero_fraction"] = (
                                float((selected_gradient != 0).float().mean())
                                if selected_gradient.numel()
                                else 0.0
                            )
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    previous_delta = (
                        model.edge_delta.detach().clone()
                        if model.edge_delta is not None
                        and any(value != 1.0 for value in multipliers.values())
                        else None
                    )
                    optimizer.step()
                    if previous_delta is not None:
                        # Scale actual Adam increments, preserving its moment estimates.
                        with torch.no_grad():
                            for pathway, multiplier in multipliers.items():
                                mask = pathway_masks[pathway]
                                model.edge_delta[mask] = previous_delta[mask] + multiplier * (
                                    model.edge_delta[mask] - previous_delta[mask]
                                )
                    if preserve_budget:
                        with torch.no_grad():
                            model.edge_delta[recurrent_ids] = project_input_budgets(
                                model.edge_delta[recurrent_ids], recurrent_base, budget_groups
                            )
                else:
                    gradient_rms = math.nan
                update_records.append(
                    {
                        "step": step,
                        "loss": float(loss.detach()),
                        "edge_gradient_rms": gradient_rms,
                        **gradient_diagnostics,
                        "local_update_rms": float(update.square().mean().sqrt())
                        if update is not None
                        else math.nan,
                        "local_update_mean": float(update.mean())
                        if update is not None
                        else math.nan,
                    }
                )
                if update is not None:
                    model.apply_local_update(update)
            np.savez_compressed(
                out / "learned_state.npz",
                plastic_weights=current_plastic.detach().cpu().numpy(),
                plastic_edge_indices=plastic,
                readout_weight=model.readout.weight.detach().cpu().numpy(),
                readout_bias=model.readout.bias.detach().cpu().numpy(),
                readout_center=model.readout_center.cpu().numpy(),
                readout_scale=model.readout_scale.cpu().numpy(),
            )
            pd.DataFrame(metrics).to_csv(out / "learning.csv", index=False)
            pd.DataFrame(update_records).to_csv(out / "updates.csv", index=False)
            torch.save(
                {
                    "step": steps,
                    "parameters": {k: v.detach().cpu() for k, v in model.named_parameters()},
                    "optimizer": optimizer.state_dict(),
                    "train_generator": train_task.generator.get_state(),
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
                    "readout_center": model.readout_center.detach().cpu(),
                    "readout_scale": model.readout_scale.detach().cpu(),
                },
                out / "training_checkpoint.pt",
            )
            if intervention:
                pd.DataFrame(intervention.records).to_csv(
                    out / "perturbation_checks.csv", index=False
                )
            manifest = {
                "seed": seed,
                "condition": name,
                "training_mode": mode,
                "train_readout": mc.get("train_readout", True),
                "readout_window": mc.get("readout_window"),
                "task_config": task_config,
                "probe_task_config": probe_config,
                "valence_map": train_task.initial_valence.tolist(),
                "class_map": train_task.initial_valence.tolist(),
                "num_classes": train_task.num_classes,
                "label_mode": train_task.label_mode,
                "valence_geometry": getattr(train_task, "valence_geometry", None),
                "cached_fixed_backward": mc.get("cached_fixed_backward", False),
                "decoder_warmup_steps": warmup_steps,
                "plastic_edge_policy": mc.get("plastic_edge_policy", "kc_to_mbon"),
                "plastic_edges": len(plastic),
                "perturbation": perturb_mode,
                "perturbation_version": 4 if perturbation_site == "readout_features" else 3,
                "perturbation_site": perturbation_site,
                "paired_decrease": condition.get("paired_decrease", False),
                "paired_reassignment": condition.get(
                    "paired_reassignment", condition.get("paired_decrease", False)
                ),
                "pair_reference_run": pair_reference.format(seed=seed) if pair_reference else None,
                "pair_fc_range": condition.get("pair_fc_range", [0.2, 0.98]),
                "pair_fc_target": condition.get("pair_fc_target"),
                "perturbation_window": condition.get("perturbation_window", window),
                "perturb_within_valence": condition.get("perturb_within_valence", False),
                "intervention_pairs": intervention_pairs,
                "target_condition": target_name if perturb_mode == "preserve" else None,
                "reference_condition": condition.get(
                    "reference_condition",
                    {
                        "constrained_edges": "constrained",
                        "local_plasticity": "local",
                        "readout": "readout",
                    }.get(mode, mode),
                ),
                "pairs": pairs,
                "steps": saved,
                "graph": str(graph.root.resolve()),
                "response_window": window,
                "probe_repeats": protocol["probe_repeats"],
                "probe_seed": protocol.get("probe_seed", seed + 40000),
                "calibration_seed": protocol.get("calibration_seed", seed + 200),
                "optimizer": condition.get(
                    "optimizer",
                    protocol.get("optimizer", {"name": "adamw", "weight_decay": 0.0001}),
                ),
                "readout_init_std": readout_std,
                "readout_lr": protocol.get("readout_lr", 0.001),
                "edge_lr": condition.get("edge_lr", protocol.get("edge_lr", 0.03)),
                "selection": "reference manifest pairs"
                if pair_reference or perturb_mode == "preserve"
                else "independent initial panel (seed+60000), node-disjoint pairs; recorded FC range and target",
                "indegree": profiles.indegree.tolist(),
                "synthetic_odors": not bool(task_config.get("odor_patterns_file")),
                "status": "COMPLETED",
            }
            write_json(out / "manifest.json", manifest)
            results.append(str(out))
            del model, optimizer, initial, measured, structural
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    summary = analyze_protocol(root, root / "analysis")
    return {"runs": results, "analysis": summary}


def analyze_protocol(
    runs_root: str | Path,
    output_dir: str | Path,
    conditions: list[str] | None = None,
    response_view: str = "saved",
) -> dict[str, Any]:
    root, output = Path(runs_root), ensure_empty_dir(output_dir)
    runs = sorted(path.parent for path in root.glob("*/manifest.json"))
    if conditions is not None:
        runs = [run for run in runs if read_json(run / "manifest.json")["condition"] in conditions]
    if not runs:
        raise FileNotFoundError("No completed connectome protocol runs")
    all_metrics, predictions, timing_records, matrices = [], [], [], {}
    for run in runs:
        manifest = read_json(run / "manifest.json")
        metadata = {"condition": manifest["condition"], "seed": manifest["seed"]}
        data = []
        for path in sorted(run.glob("connectome_step_*.npz")):
            with np.load(path) as archive:
                item = {key: archive[key] for key in archive.files}
                if response_view != "saved":
                    window = {"early": (7, 14), "late": (14, 20), "temporal_max": "temporal_max"}[
                        response_view
                    ]
                    item.update(activity_views(item["activity"], item["odor_ids"], window))
                data.append(item)
        steps = np.asarray(manifest["steps"])
        if len(steps) != len(data):
            raise ValueError("Missing connectome snapshots")
        fc = np.stack([item["signal_fc"] for item in data])
        similarity = np.stack([item["all_is"] for item in data])
        kc = np.stack([item["kc_is"] for item in data])
        matrices[(manifest["condition"], manifest["seed"])] = (steps, fc, similarity)
        anatomy = np.load(root / "anatomical_structure.npz")
        for step, item in zip(steps, data, strict=True):
            row = {
                **metadata,
                "step": int(step),
                "accuracy": float(item["accuracy"]),
                "signal_reliability": association(
                    upper(item["split_a_fc"]), upper(item["split_b_fc"])
                ),
                "fc_change": float(np.nanmean(np.abs(upper(item["signal_fc"]) - upper(fc[0])))),
                "is_change": float(
                    np.nanmean(np.abs(upper(item["all_is"]) - upper(similarity[0])))
                ),
                "kc_is_change": float(np.nanmean(np.abs(upper(item["kc_is"]) - upper(kc[0])))),
            }
            for view in ("signal_fc", "residual_fc", "pc1_removed_fc"):
                x, y, z = upper(item[view]), upper(item["all_is"]), upper(item["direct_signed"])
                valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
                for rank, label in ((False, "pearson"), (True, "spearman")):
                    row[f"{view}_is_{label}"] = association(x[valid], y[valid], rank=rank)
                    row[f"{view}_sc_{label}"] = association(x[valid], z[valid], rank=rank)
                row[f"{view}_kc_is_pearson"] = association(x, upper(item["kc_is"]))
                row[f"{view}_sc_abs_pearson"] = association(x, upper(item["direct_abs"]))
                row[f"{view}_anatomical_is_pearson"] = association(x, upper(anatomy["all_is"]))
                row[f"{view}_anatomical_sc_pearson"] = association(
                    x, upper(anatomy["direct_signed"])
                )
                row[f"{view}_valid_pairs"] = int(valid.sum())
            connected = upper(item["direct_abs"]) > 0
            row["directly_connected_pairs"] = int(connected.sum())
            row["signal_fc_is_connected_pearson"] = association(
                upper(item["signal_fc"])[connected], upper(item["all_is"])[connected]
            )
            row["signal_fc_sc_connected_pearson"] = association(
                upper(item["signal_fc"])[connected], upper(item["direct_signed"])[connected]
            )
            row["signal_fc_sc_abs_connected_pearson"] = association(
                upper(item["signal_fc"])[connected], upper(item["direct_abs"])[connected]
            )
            row["difference"] = row["signal_fc_is_pearson"] - row["signal_fc_sc_pearson"]
            row["difference_ci_low"], row["difference_ci_high"] = node_bootstrap(
                item["signal_fc"], item["all_is"], item["direct_signed"], seed=manifest["seed"]
            )
            all_metrics.append(row)
        early = int(np.searchsorted(steps, steps[-1] / 3))
        for name, series in (("all", similarity), ("kc", kc)):
            result = prediction(
                fc,
                series,
                data[0]["direct_signed"],
                np.stack([item["mean_activity"] for item in data]),
                np.stack([item["activity_variance"] for item in data]),
                np.asarray(manifest["indegree"]),
                early=early,
                seed=manifest["seed"],
            )
            predictions.append(
                {**metadata, "input_scope": name, "early_step": int(steps[early]), **result}
            )
            # Recurrent plasticity changes direct SC; control only information available early.
            if not np.allclose(data[early]["direct_signed"], data[0]["direct_signed"]):
                controlled = prediction(
                    fc,
                    series,
                    data[0]["direct_signed"],
                    np.stack([item["mean_activity"] for item in data]),
                    np.stack([item["activity_variance"] for item in data]),
                    np.asarray(manifest["indegree"]),
                    early=early,
                    seed=manifest["seed"],
                    extra_covariates=np.column_stack(
                        [
                            upper(data[early]["direct_signed"]),
                            upper(data[early]["direct_abs"]),
                        ]
                    ),
                )
                predictions.append(
                    {
                        **metadata,
                        "input_scope": name + "_early_sc_control",
                        "early_step": int(steps[early]),
                        **controlled,
                    }
                )
            for threshold in (0.25, 0.5, 0.75):
                pairs = pair_onsets(steps, fc, series, threshold)
                for row in pairs.to_dict("records"):
                    timing_records.append({**metadata, "input_scope": name, **row})
    metrics = pd.DataFrame(all_metrics)
    predicted = pd.DataFrame(predictions)
    timing = pd.DataFrame(
        timing_records,
        columns=[
            "condition",
            "seed",
            "input_scope",
            "pair",
            "fc_onset",
            "is_onset",
            "delay",
            "threshold",
        ],
    )
    metrics.to_csv(output / "structure_function.csv", index=False)
    predicted.to_csv(output / "future_is_prediction.csv", index=False)
    timing.to_csv(output / "pair_onsets.csv", index=False)
    timing_summary = (
        timing.groupby(["condition", "seed", "input_scope", "threshold"])["delay"]
        .agg(
            pairs="size",
            median_delay="median",
            fc_first_fraction=lambda values: float((values > 0).mean()),
            simultaneous_fraction=lambda values: float((values == 0).mean()),
        )
        .reset_index()
    )
    timing_summary.to_csv(output / "timing_summary.csv", index=False)
    _plot_results(metrics, predicted, timing, matrices, output)
    _plot_static(runs[0], output)
    _plot_timing_summary(timing_summary, output)
    _perturbation_summary(runs, matrices, output)
    result = {
        "status": "COMPLETED",
        "runs": len(runs),
        "snapshots": len(metrics),
        "response_view": response_view,
        "output": str(output.resolve()),
        "independent_specimens": 1,
        "interpretation": "Model experiments on one MaleCNS specimen; seeds are computational replicates.",
        "intervals": "Neuron bootstrap is exploratory; independent-run inference requires multiple seeds.",
        "temporal_rule": "Positive net rise, two consecutive threshold crossings; threshold sensitivity 25/50/75%.",
        "prediction": "Future IS minus early IS; covariate controls; held-out neuron splits.",
        "perturbation": "See perturbation_summary.csv: preserve FC and strength matching must pass separately.",
    }
    write_json(output / "summary.json", result)
    return result


def _plot_results(metrics, predicted, timing, matrices, output):
    conditions = metrics.condition.unique()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    for condition in conditions:
        frame = metrics[metrics.condition == condition]
        grouped = frame.groupby("step")
        for axis, key in zip(
            axes, ["signal_fc_is_pearson", "signal_fc_sc_pearson", "difference"], strict=True
        ):
            mean = grouped[key].mean()
            axis.plot(mean.index, mean, marker="o", label=condition)
            for _, run in frame.groupby("seed"):
                axis.plot(run.step, run[key], alpha=0.2)
    for axis, title in zip(
        axes,
        ["FC vs all-input IS", "FC vs direct signed SC", "Difference: r(FC, IS) - r(FC, SC)"],
        strict=True,
    ):
        axis.set(
            title=title,
            xlabel="Training updates",
            ylabel="Pearson r" if axis != axes[2] else "Difference",
        )
        axis.axhline(0, color="grey", lw=0.6)
    axes[0].legend(fontsize=7)
    fig.savefig(output / "q1_structure_function.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    for condition in conditions:
        frame = metrics[metrics.condition == condition].groupby("step").mean(numeric_only=True)
        axes[0].plot(frame.index, frame.fc_change, marker="o", label=f"{condition}: FC")
        axes[0].plot(frame.index, frame.is_change, ls="--", label=f"{condition}: IS")
        axes[1].plot(frame.index, frame.accuracy, marker="o", label=condition)
    axes[0].set(
        title="Absolute reconfiguration (not necessarily an increase)",
        xlabel="Training updates",
        ylabel="Mean |change from baseline|",
    )
    axes[1].set(
        title="Unreinforced fixed-panel evaluation", xlabel="Training updates", ylabel="Accuracy"
    )
    axes[0].legend(fontsize=6)
    axes[1].legend(fontsize=7)
    fig.savefig(output / "q2_dynamics.png", dpi=180)
    plt.close(fig)
    # Same pair order in both panels, with no smoothing or future-based interpolation.
    key = next((key for key in matrices if key[0] == "constrained"), next(iter(matrices)))
    steps, fc, similarity = matrices[key]
    selected = timing[
        (timing.condition == key[0])
        & (timing.seed == key[1])
        & (timing.input_scope == "all")
        & (timing.threshold == 0.5)
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    if len(selected):
        selected = selected.sort_values(["fc_onset", "is_onset"])
        indices = selected.pair.to_numpy(dtype=int)
        for axis, series, title in zip(
            axes[:2], [fc, similarity], ["FC rise", "IS rise"], strict=True
        ):
            vectors = np.stack([upper(m) for m in series])[:, indices]
            delta = vectors - vectors[0]
            normalized = delta / delta.max(axis=0)
            axis.imshow(normalized.T, aspect="auto", origin="lower", cmap="viridis")
            axis.set_xticks(np.arange(len(steps)), labels=steps, rotation=45)
            axis.set(title=title, xlabel="Training updates", ylabel="Same neuron pairs")
        axes[2].hist(selected.delay, bins=min(15, max(3, len(selected))), color="#4477aa")
        axes[2].axvline(0, color="black", lw=1)
        axes[2].set(
            title=f"{key[0]}, seed {key[1]}: {len(selected)} eligible pairs",
            xlabel="IS onset - FC onset (updates)",
            ylabel="Pair count",
        )
    else:
        for axis in axes:
            axis.text(
                0.5,
                0.5,
                "No eligible sustained co-rising pairs\nCannot claim FC precedes IS",
                ha="center",
                va="center",
                transform=axis.transAxes,
            )
            axis.set_axis_off()
    fig.savefig(output / "q2_pair_timing.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    primary = predicted[predicted.input_scope == "all"]
    for axis, metric, title in zip(
        axes,
        ["partial_r", "heldout_delta_r2"],
        ["Early FC vs future IS change, adjusted", "Added prediction on held-out neurons"],
        strict=True,
    ):
        for index, condition in enumerate(conditions):
            values = primary[primary.condition == condition][metric].dropna()
            axis.scatter(np.full(len(values), index), values, label=condition)
        axis.set_xticks(np.arange(len(conditions)), labels=conditions, rotation=35, ha="right")
        axis.axhline(0, color="grey", lw=0.7)
        axis.set(
            title=title,
            ylabel="Partial Pearson r" if metric == "partial_r" else "Median held-out delta R2",
        )
    fig.savefig(output / "q2_prediction.png", dpi=180)
    plt.close(fig)
    # Baseline matrices and scatters are actual MaleCNS results, never schematic data.
    item = next(iter(matrices.values()))
    baseline_fc, baseline_is = item[1][0], item[2][0]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    for axis, matrix, title in zip(
        axes[:2],
        [baseline_fc, baseline_is],
        ["Baseline MBON signal FC", "Baseline all-input IS"],
        strict=True,
    ):
        image = axis.imshow(matrix, vmin=-1, vmax=1, cmap="coolwarm")
        axis.set(title=title, xlabel="MBON", ylabel="MBON")
        fig.colorbar(image, ax=axis, shrink=0.7)
    axes[2].scatter(upper(baseline_is), upper(baseline_fc), s=3, alpha=0.25)
    axes[2].set(xlabel="Input similarity", ylabel="Signal FC", title="Baseline MBON pairs")
    fig.savefig(output / "q1_baseline_matrices.png", dpi=180)
    plt.close(fig)


def _perturbation_summary(runs, matrices, output):
    rows = []
    for run in runs:
        manifest = read_json(run / "manifest.json")
        path = run / "perturbation_checks.csv"
        if not path.exists():
            continue
        checks = pd.read_csv(path)
        row = {
            "condition": manifest["condition"],
            "seed": manifest["seed"],
            "fc_shift": float((checks.fc_after - checks.fc_before).mean()),
            "rms_matched_fraction": float(checks.rms_matched.mean()),
            "max_abs_fc_shift": float((checks.fc_after - checks.fc_before).abs().max()),
            "fc_check_passed": bool(
                (checks.fc_after - checks.fc_before).mean() < -0.1
                if manifest["perturbation"] == "decrease"
                else (checks.fc_after - checks.fc_before).mean() > 0.02
                if manifest["perturbation"] == "increase"
                else (checks.fc_after - checks.fc_before).abs().max() < 1e-5
            ),
            "mean_activity_rms": float(checks.activity_rms.mean()),
            "events": len(checks),
        }
        if manifest["perturbation"] == "preserve" and "step" in checks:
            target_name = manifest.get("target_condition") or manifest["condition"].replace(
                "preserve", "decrease"
            )
            target_path = (
                run.parent / f"{target_name}-seed{manifest['seed']}" / "perturbation_checks.csv"
            )
            targets = pd.read_csv(target_path)
            paired = checks.merge(
                targets,
                on=["step", "time", "first", "second"],
                suffixes=("_preserve", "_decrease"),
                validate="one_to_one",
            )
            row["actual_paired_events"] = len(paired)
            row["actual_mean_rms_ratio"] = float(
                paired.activity_rms_preserve.mean() / paired.activity_rms_decrease.mean()
            )
        _steps, fc, similarity = matrices[(manifest["condition"], manifest["seed"])]
        baseline = matrices.get(
            (manifest.get("reference_condition", "constrained"), manifest["seed"])
        )
        if baseline:
            row["final_is_difference_from_unperturbed"] = float(
                np.nanmean(upper(similarity[-1]) - upper(baseline[2][-1]))
            )
            row["final_fc_difference_from_unperturbed"] = float(
                np.nanmean(upper(fc[-1]) - upper(baseline[1][-1]))
            )
        with np.load(next(run.glob("connectome_step_*.npz"))) as archive:
            nodes = archive["node_indices"]
        pair_positions = [
            (int(np.flatnonzero(nodes == a)[0]), int(np.flatnonzero(nodes == b)[0]))
            for a, b in manifest["pairs"]
        ]
        if baseline and pair_positions:
            row["target_pair_final_is_difference"] = float(
                np.mean([similarity[-1, a, b] - baseline[2][-1, a, b] for a, b in pair_positions])
            )
            row["target_pair_final_fc_difference"] = float(
                np.mean([fc[-1, a, b] - baseline[1][-1, a, b] for a, b in pair_positions])
            )
        rows.append(row)
    pd.DataFrame(rows).to_csv(output / "perturbation_summary.csv", index=False)
    if not rows:
        return
    frame = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for index, condition in enumerate(frame.condition.unique()):
        subset = frame[frame.condition == condition]
        axes[0].scatter(np.full(len(subset), index), subset.fc_shift)
        axes[1].scatter(np.full(len(subset), index), subset.rms_matched_fraction)
    for axis in axes:
        axis.set_xticks(
            np.arange(frame.condition.nunique()), labels=frame.condition.unique(), rotation=30
        )
    axes[0].set(title="Achieved training-time FC intervention", ylabel="Mean FC after - before")
    axes[1].set(
        title="Approximate intervention-strength matching",
        ylabel="Fraction within 20% RMS tolerance",
        ylim=(-0.05, 1.05),
    )
    fig.savefig(output / "q2_perturbation_checks.png", dpi=180)
    plt.close(fig)
    if "target_pair_final_is_difference" in frame:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
        for index, condition in enumerate(frame.condition.unique()):
            subset = frame[frame.condition == condition]
            offsets = np.linspace(-0.12, 0.12, len(subset))
            axes[0].scatter(index + offsets, subset.target_pair_final_is_difference)
            axes[1].scatter(index + offsets, subset.target_pair_final_fc_difference)
        for axis in axes:
            axis.set_xticks(
                np.arange(frame.condition.nunique()),
                labels=frame.condition.unique(),
                rotation=25,
                ha="right",
            )
            axis.axhline(0, color="grey", lw=0.8)
            axis.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)
        axes[0].set(
            title="Selected pairs: final IS after intervention withdrawal",
            ylabel="Final IS - unperturbed IS",
        )
        axes[1].set(
            title="Selected pairs: final unreinforced signal FC",
            ylabel="Final FC - unperturbed FC",
        )
        fig.savefig(output / "q2_perturbation_effects.png", dpi=180)
        plt.close(fig)


def _plot_static(run: Path, output: Path) -> None:
    with np.load(run / "connectome_step_00000000.npz") as archive:
        data = {key: archive[key] for key in archive.files}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    fc = upper(data["signal_fc"])
    for axis, key, label in zip(
        axes,
        ["all_is", "direct_signed", "direct_abs"],
        ["All-input IS", "Direct signed SC", "Direct absolute SC"],
        strict=True,
    ):
        structural = upper(data[key])
        valid = np.isfinite(fc) & np.isfinite(structural)
        axis.scatter(structural[valid], fc[valid], s=3, alpha=0.2, rasterized=True)
        axis.locator_params(axis="x", nbins=4)
        if key != "all_is":
            axis.ticklabel_format(axis="x", style="sci", scilimits=(0, 0), useMathText=True)
        axis.set(
            xlabel=label,
            ylabel="Signal FC",
            title=f"Baseline MBON pairs: r = {association(fc, structural):.3f}",
        )
    fig.savefig(output / "q1_pair_scatter.png", dpi=180)
    plt.close(fig)


def _plot_timing_summary(summary: pd.DataFrame, output: Path) -> None:
    primary = summary[summary.threshold == 0.5]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    labels = []
    for index, ((condition, scope), frame) in enumerate(
        primary.groupby(["condition", "input_scope"])
    ):
        labels.append(f"{condition}\n{scope} inputs")
        offsets = np.linspace(-0.12, 0.12, len(frame))
        axes[0].scatter(index + offsets, frame.median_delay)
        axes[1].scatter(index + offsets, frame.fc_first_fraction)
    for axis in axes:
        axis.set_xticks(np.arange(len(labels)), labels=labels, rotation=30, ha="right")
        if not labels:
            axis.text(
                0.5, 0.5, "No eligible co-rising pairs", ha="center", transform=axis.transAxes
            )
    axes[0].axhline(0, color="grey", lw=0.8)
    axes[0].set(title="Sustained rises: one point per seed", ylabel="Median IS onset - FC onset")
    axes[1].set(
        title="Fraction of eligible pairs with FC first", ylabel="Fraction", ylim=(-0.05, 1.05)
    )
    fig.savefig(output / "q2_timing_summary.png", dpi=180)
    plt.close(fig)
