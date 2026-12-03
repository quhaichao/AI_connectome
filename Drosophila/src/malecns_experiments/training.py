from __future__ import annotations

import csv
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .graph import GraphData, find_edges_between_groups
from .groups import resolve_groups, save_group_report
from .io import (
    ensure_empty_dir,
    load_yaml,
    resolve_device,
    runtime_manifest,
    seed_everything,
    write_json,
)
from .learning_metrics import evaluation_steps, normalized_area, summarize_phase
from .model import FullCNSRateNetwork
from .task import OlfactoryConditioningTask


def _randomized_weights(graph: GraphData, seed: int) -> np.ndarray:
    original = np.asarray(graph.weight, dtype=np.float32)
    signs = np.sign(original)
    nonzero = original != 0
    magnitude = np.zeros_like(original)
    shuffled = np.abs(original[nonzero]).copy()
    rng = np.random.default_rng(seed)
    rng.shuffle(shuffled)
    magnitude[nonzero] = shuffled
    target_total = np.bincount(
        np.asarray(graph.dst, dtype=np.int64),
        weights=np.abs(np.asarray(graph.weight, dtype=np.float64)),
        minlength=graph.num_nodes,
    )
    effective = magnitude
    shuffled_total = np.bincount(
        np.asarray(graph.dst, dtype=np.int64),
        weights=effective.astype(np.float64),
        minlength=graph.num_nodes,
    )
    destination = np.asarray(graph.dst, dtype=np.int64)
    randomized = np.divide(
        effective * target_total[destination],
        shuffled_total[destination],
        out=np.zeros_like(effective),
        where=shuffled_total[destination] > 0,
    ).astype(np.float32)
    return randomized * signs


def _select_plastic_edges(
    graph: GraphData,
    groups: dict[str, np.ndarray],
    model_config: dict[str, Any],
    seed: int,
) -> np.ndarray:
    policy = str(model_config.get("plastic_edge_policy", "kc_to_mbon"))
    if policy == "edge_indices_file":
        candidates = np.load(model_config["plastic_edge_indices_file"])
        if candidates.ndim != 1 or candidates.dtype.kind not in "iu":
            raise ValueError("Plastic edge indices must be a one-dimensional integer array")
        if not len(candidates) or candidates[0] < 0 or candidates[-1] >= graph.num_edges:
            raise ValueError("Plastic edge indices outside graph")
        if np.any(candidates[1:] <= candidates[:-1]):
            raise ValueError("Plastic edge indices must be sorted and unique")
        if "plastic_edge_budget" not in model_config:
            return candidates.astype(np.int64, copy=False)
    elif policy == "mbon_recurrent":
        candidates = find_edges_between_groups(graph, groups["mbon"], groups["mbon"])
    elif policy in {
        "kc_to_mbon",
        "pn_kc_mbon",
        "kc_mbon_recurrent",
        "pn_kc_mbon_recurrent",
    }:
        candidates = find_edges_between_groups(
            graph,
            groups["kc"],
            groups["mbon"],
            chunk_size=int(model_config.get("edge_chunk_size", 2_000_000)),
        )
        if policy in {"pn_kc_mbon", "pn_kc_mbon_recurrent"}:
            upstream = find_edges_between_groups(graph, groups["pn"], groups["kc"])
            candidates = np.union1d(candidates, upstream)
        if policy.endswith("_recurrent"):
            recurrent = find_edges_between_groups(graph, groups["mbon"], groups["mbon"])
            candidates = np.union1d(candidates, recurrent)
    elif policy == "output_afferents":
        candidates = np.flatnonzero(np.isin(np.asarray(graph.dst), groups["output"])).astype(
            np.int64
        )
    else:
        raise ValueError(f"Unknown plastic edge policy: {policy}")
    budget = int(model_config.get("plastic_edge_budget", len(candidates)))
    if budget < 1 or budget > len(candidates):
        raise ValueError(f"plastic_edge_budget must be in [1, {len(candidates)}], got {budget}")
    rng = np.random.default_rng(int(model_config.get("plastic_edge_seed", seed + 80_000)))
    return np.sort(rng.choice(candidates, size=budget, replace=False))


@torch.no_grad()
def _initialize_fixed_readout(
    model: FullCNSRateNetwork,
    mode: str,
    seed: int,
) -> None:
    if mode != "shared_random_opponent":
        raise ValueError(f"Unknown fixed readout mode: {mode}")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    axis = torch.randn(model.readout.in_features, generator=generator)
    axis /= axis.norm().clamp_min(1e-12)
    model.readout.weight.copy_(torch.stack((-axis, axis)).to(model.readout.weight.device))
    model.readout.bias.zero_()


def _odor_group_ids(
    nodes,
    groups: dict[str, np.ndarray],
    model_config: dict[str, Any],
    cell_groups: str | Path,
    seed: int,
) -> np.ndarray:
    ordered = nodes.sort_values("node_index").set_index("node_index")
    template = str(model_config.get("odor_group_template", "selected_nodes"))
    if template == "selected_nodes":
        indices = groups["orn"]
    elif template == "biological_orn":
        indices = resolve_groups(nodes, cell_groups, seed=seed).indices["orn"]
        if len(indices) != len(groups["orn"]):
            raise ValueError("Biological ORN template must match selected input count")
    else:
        raise ValueError(f"Unknown odor group template: {template}")
    return ordered.loc[indices, "type"].fillna("<missing>").astype(str).to_numpy()


@torch.no_grad()
def calibrate_readout(
    model: FullCNSRateNetwork,
    task: OlfactoryConditioningTask,
    *,
    samples: int,
    batch_size: int,
    min_scale: float,
    device: torch.device,
) -> dict[str, Any]:
    if samples < 2 or batch_size < 1 or not math.isfinite(min_scale) or min_scale <= 0:
        raise ValueError("Calibration needs samples >= 2, batch_size >= 1 and min_scale > 0")
    model.eval()
    features: list[torch.Tensor] = []
    for start in range(0, samples, batch_size):
        batch = task.sample(min(batch_size, samples - start), device, step=0, reinforced=False)
        _, activity, _ = model(batch.sensory, batch.dopamine, record_indices=model.group_output)
        assert activity is not None
        pool = getattr(model, "pool_recorded_output", None)
        pooled = pool(activity) if pool is not None else activity[:, -1]
        features.append(pooled.double().cpu())
    values = torch.cat(features)
    if not torch.isfinite(values).all():
        raise ValueError("Non-finite output features during calibration")
    center = values.mean(dim=0)
    deviation = values.std(dim=0, correction=0)
    scale = deviation.clamp_min(min_scale)
    model.readout_center.copy_(center)
    model.readout_scale.copy_(scale)
    return {
        "samples": samples,
        "reinforced": False,
        "min_scale": min_scale,
        "raw_feature_rms": float(values.square().mean().sqrt()),
        "scale_min": float(scale.min()),
        "scale_median": float(scale.median()),
        "scale_max": float(scale.max()),
        "floored_features": int((deviation < min_scale).sum()),
    }


@torch.no_grad()
def evaluate(
    model: FullCNSRateNetwork,
    task: OlfactoryConditioningTask,
    *,
    step: int,
    batches: int,
    batch_size: int,
    device: torch.device,
    details_path: Path | None = None,
) -> dict[str, float]:
    if batches < 1 or batch_size < 1:
        raise ValueError("Evaluation batches and batch_size must be positive")
    model.eval()
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    positive_probabilities: list[torch.Tensor] = []
    positive_labels: list[torch.Tensor] = []
    signed_margins: list[torch.Tensor] = []
    counts = torch.zeros(task.num_odors, dtype=torch.long)
    correct_by_odor = torch.zeros(task.num_odors, dtype=torch.long)
    margin_by_odor = torch.zeros(task.num_odors, dtype=torch.float64)
    requested = batches * batch_size
    samples = math.ceil(requested / task.num_odors) * task.num_odors
    for start in range(0, samples, batch_size):
        batch = task.sample(
            min(batch_size, samples - start),
            device,
            step=step,
            reinforced=False,
            balanced=True,
            balanced_start=start,
        )
        logits, _, _ = model(batch.sensory, batch.dopamine)
        total_loss += float(loss_fn(logits, batch.labels))
        correct = (logits.argmax(dim=1) == batch.labels).cpu()
        odors = batch.odor_ids.cpu()
        counts += torch.bincount(odors, minlength=task.num_odors)
        correct_by_odor += torch.bincount(odors[correct], minlength=task.num_odors)
        total_correct += int(correct.sum())
        total_examples += len(batch.labels)
        positive_probabilities.append(torch.softmax(logits, dim=1)[:, 1].cpu())
        positive_labels.append(batch.labels.cpu())
        margin = logits[:, 1] - logits[:, 0]
        signed_margin = torch.where(batch.labels == 1, margin, -margin).cpu()
        signed_margins.append(signed_margin)
        margin_by_odor += torch.bincount(
            odors, weights=signed_margin.double(), minlength=task.num_odors
        )
    probabilities = torch.cat(positive_probabilities)
    labels = torch.cat(positive_labels)
    margins = torch.cat(signed_margins)
    appetitive = probabilities[labels == 1]
    aversive = probabilities[labels == 0]
    preference = (
        float(appetitive.mean() - aversive.mean())
        if len(appetitive) and len(aversive)
        else math.nan
    )
    accuracy_by_odor = correct_by_odor.double() / counts
    valences = task.valence_map(step)
    class_accuracy = [
        float(correct_by_odor[valences == label].sum() / counts[valences == label].sum())
        for label in (0, 1)
        if (valences == label).any()
    ]
    reversed_mask = torch.zeros(task.num_odors, dtype=torch.bool)
    if task.reversal_step is not None:
        reversed_mask[task.reversal_odors] = True
    if details_path is not None:
        write_json(
            details_path,
            {
                "label_step": step,
                "requested_examples": requested,
                "actual_examples": total_examples,
                "odors": [
                    {
                        "odor_id": odor,
                        "label": int(valences[odor]),
                        "examples": int(counts[odor]),
                        "correct": int(correct_by_odor[odor]),
                        "accuracy": float(accuracy_by_odor[odor]),
                        "mean_signed_margin": float(margin_by_odor[odor] / counts[odor]),
                    }
                    for odor in range(task.num_odors)
                ],
            },
        )
    return {
        "eval_loss": total_loss / max(total_examples, 1),
        "eval_accuracy": total_correct / max(total_examples, 1),
        "preference_index": preference,
        "eval_examples": total_examples,
        "eval_balanced_accuracy": float(np.mean(class_accuracy)),
        "eval_margin_mean": float(margins.mean()),
        "eval_margin_median": float(margins.median()),
        "eval_positive_margin_fraction": float((margins > 0).float().mean()),
        "eval_worst_odor_accuracy": float(accuracy_by_odor.min()),
        "eval_odors_covered": int((counts > 0).sum()),
        "eval_min_examples_per_odor": int(counts.min()),
        "eval_reversed_accuracy": (
            float(accuracy_by_odor[reversed_mask].mean()) if reversed_mask.any() else math.nan
        ),
        "eval_retained_accuracy": (
            float(accuracy_by_odor[~reversed_mask].mean()) if (~reversed_mask).any() else math.nan
        ),
    }


@torch.no_grad()
def record_activity(
    model: FullCNSRateNetwork,
    task: OlfactoryConditioningTask,
    output_path: Path,
    analysis_indices: np.ndarray,
    *,
    step: int,
    samples: int,
    batch_size: int,
    device: torch.device,
) -> None:
    model.eval()
    index_tensor = torch.as_tensor(analysis_indices, dtype=torch.long, device=device)
    activities: list[torch.Tensor] = []
    logits_parts: list[torch.Tensor] = []
    labels_parts: list[torch.Tensor] = []
    odors_parts: list[torch.Tensor] = []
    for start in range(0, samples, batch_size):
        current = min(batch_size, samples - start)
        batch = task.sample(
            current, device, step=step, reinforced=False, balanced=True, balanced_start=start
        )
        logits, activity, _ = model(batch.sensory, batch.dopamine, record_indices=index_tensor)
        if activity is None:
            raise RuntimeError("Activity recording returned no states")
        activities.append(activity.cpu())
        logits_parts.append(logits.cpu())
        labels_parts.append(batch.labels.cpu())
        odors_parts.append(batch.odor_ids.cpu())
    np.savez_compressed(
        output_path,
        activity=torch.cat(activities).numpy(),
        logits=torch.cat(logits_parts).numpy(),
        labels=torch.cat(labels_parts).numpy(),
        odor_ids=torch.cat(odors_parts).numpy(),
        node_indices=analysis_indices,
    )


def _analysis_indices(
    num_nodes: int, groups: dict[str, np.ndarray], count: int, seed: int
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mandatory = np.unique(
        np.concatenate(
            [
                groups[name]
                for name in ("orn", "dan_positive", "dan_negative", "kc", "mbon", "output")
            ]
        )
    )
    if len(mandatory) >= count:
        return np.sort(rng.choice(mandatory, size=count, replace=False)).astype(np.int64)
    remainder = np.setdiff1d(np.arange(num_nodes), mandatory, assume_unique=False)
    extra = rng.choice(remainder, size=min(count - len(mandatory), len(remainder)), replace=False)
    return np.sort(np.concatenate([mandatory, extra])).astype(np.int64)


def _save_checkpoint(
    model: FullCNSRateNetwork,
    optimizer: torch.optim.Optimizer,
    config: dict[str, Any],
    output_path: Path,
    step: int,
) -> None:
    payload: dict[str, Any] = {
        "format_version": 1,
        "step": step,
        "config": config,
        "training_mode": model.training_mode,
        "readout_state": {key: value.cpu() for key, value in model.readout.state_dict().items()},
        "readout_normalization": {
            "center": model.readout_center.cpu(),
            "scale": model.readout_scale.cpu(),
        },
        "optimizer_state": optimizer.state_dict(),
    }
    if model.edge_delta is not None:
        payload["edge_delta"] = model.edge_delta.detach().cpu()
    if model.training_mode == "local_plasticity":
        payload["plastic_edge_indices"] = model.plastic_edge_indices.cpu()
        payload["plastic_edge_weight"] = model.mutable_weight.index_select(
            0, model.plastic_edge_indices
        ).cpu()
    torch.save(payload, output_path)


def train_from_config(
    config_path: str | Path, *, config_override: dict[str, Any] | None = None
) -> dict[str, Any]:
    total_started = time.perf_counter()
    config = load_yaml(config_path)
    if config_override:
        config = {**config, **config_override}
    seed = int(config.get("seed", 1))
    seed_everything(seed)
    device = resolve_device(str(config.get("device", "cpu")))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    output = ensure_empty_dir(config["output_dir"])
    graph = GraphData.load(config["graph_dir"], mmap=True)
    nodes = graph.nodes()

    model_config = dict(config["model"])
    group_result = resolve_groups(
        nodes,
        config["cell_groups"],
        seed=int(model_config.get("io_seed", seed)),
        io_policy=str(model_config.get("io_policy", "biological")),
        randomize_groups=tuple(model_config.get("randomize_groups", ["orn", "output"])),
        graph=graph,
    )
    groups = group_result.indices
    save_group_report(group_result, output / "group_report.json")
    np.savez_compressed(output / "resolved_groups.npz", **groups)
    plastic_edges = _select_plastic_edges(graph, groups, model_config, seed)
    training_mode = str(model_config.get("training_mode", "readout"))
    if training_mode in {"local_plasticity", "constrained_edges"} and len(plastic_edges) == 0:
        raise RuntimeError("No KC->MBON edges found; inspect cell group definitions")

    weight_mode = str(model_config.get("weight_mode", "connectome"))
    if weight_mode not in {"connectome", "random_permutation"}:
        raise ValueError(f"Unknown weight_mode: {weight_mode}")
    base_weight_override = None
    weight_seed = int(model_config.get("weight_seed", seed + 70_000))
    if weight_mode == "random_permutation":
        base_weight_override = _randomized_weights(graph, weight_seed)

    orn_types = _odor_group_ids(
        nodes,
        groups,
        model_config,
        config["cell_groups"],
        int(model_config.get("io_seed", seed)),
    )
    task_config = dict(config["task"])
    task_config.setdefault("odor_pattern_seed", seed + 177)
    config["task"] = task_config
    train_task = OlfactoryConditioningTask(
        task_config, len(groups["orn"]), seed + 100, orn_group_ids=orn_types
    )
    if train_task.num_classes != 2:
        raise ValueError(
            "Use the connectome protocol for multiclass tasks; standalone metrics are binary"
        )
    eval_task = OlfactoryConditioningTask(
        task_config, len(groups["orn"]), seed + 10_000, orn_group_ids=orn_types
    )
    activity_task = OlfactoryConditioningTask(
        task_config, len(groups["orn"]), seed + 20_000, orn_group_ids=orn_types
    )
    np.save(output / "odor_patterns.npy", train_task.patterns.numpy())
    model = FullCNSRateNetwork(
        graph,
        groups,
        plastic_edges,
        training_mode=training_mode,
        leak=float(model_config.get("leak", 0.2)),
        activation=str(model_config.get("activation", "relu")),
        edge_chunk_size=int(model_config.get("edge_chunk_size", 2_000_000)),
        gradient_checkpointing=bool(model_config.get("gradient_checkpointing", True)),
        train_readout=bool(model_config.get("train_readout", True)),
        local_eligibility_decay=float(model_config.get("local_eligibility_decay", 0.9)),
        local_learning_rate=float(model_config.get("local_learning_rate", 1e-3)),
        local_max_factor=float(model_config.get("local_max_factor", 5.0)),
        local_homeostasis=float(model_config.get("local_homeostasis", 0.0)),
        recurrent_backend=str(model_config.get("recurrent_backend", "scatter")),
        base_weight_override=base_weight_override,
        readout_pool=str(model_config.get("readout_pool", "final")),
    ).to(device)
    fixed_readout_mode = model_config.get("fixed_readout")
    fixed_readout_seed = int(model_config.get("fixed_readout_seed", 90_001))
    if fixed_readout_mode is not None:
        if bool(model_config.get("train_readout", True)):
            raise ValueError("fixed_readout requires train_readout: false")
        _initialize_fixed_readout(model, str(fixed_readout_mode), fixed_readout_seed)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not parameters:
        raise RuntimeError("No gradient-trained parameters; enable the readout or an edge mode")
    training_config = dict(config["training"])
    steps = int(training_config.get("steps", 1000))
    batch_size = int(training_config.get("batch_size", 2))
    threshold = float(training_config.get("accuracy_threshold", 0.8))
    consecutive = int(training_config.get("threshold_consecutive_evals", 3))
    early_steps = int(training_config.get("early_aulc_steps", min(100, steps)))
    schedule = evaluation_steps(training_config, steps, train_task.reversal_step)
    if batch_size < 1 or consecutive < 1 or not 0 < threshold <= 1:
        raise ValueError("Invalid batch size, threshold or consecutive evaluation count")
    calibration = None
    normalization = model_config.get("readout_normalization", "none")
    if normalization not in {"none", "calibrated"}:
        raise ValueError(f"Unknown readout normalization: {normalization}")
    if normalization == "calibrated":
        calibration_started = time.perf_counter()
        calibration_task = OlfactoryConditioningTask(
            dict(config["task"]),
            len(groups["orn"]),
            seed + 30_000,
            orn_group_ids=orn_types,
        )
        calibration_task.patterns = train_task.patterns.clone()
        calibration = calibrate_readout(
            model,
            calibration_task,
            samples=int(training_config.get("calibration_samples", 128)),
            batch_size=int(training_config.get("calibration_batch_size", 2)),
            min_scale=float(model_config.get("readout_min_scale", 1e-6)),
            device=device,
        )
        calibration["elapsed_s"] = time.perf_counter() - calibration_started
        np.savez_compressed(
            output / "readout_normalization.npz",
            center=model.readout_center.cpu().numpy(),
            scale=model.readout_scale.cpu().numpy(),
        )
        write_json(output / "readout_calibration.json", calibration)
    parameter_groups = []
    readout_parameters = [
        parameter for parameter in model.readout.parameters() if parameter.requires_grad
    ]
    if readout_parameters:
        parameter_groups.append({"params": readout_parameters})
    if model.edge_delta is not None:
        parameter_groups.append(
            {
                "params": [model.edge_delta],
                "lr": float(
                    training_config.get(
                        "edge_learning_rate", training_config.get("learning_rate", 1e-3)
                    )
                ),
            }
        )
    optimizer = torch.optim.AdamW(
        parameter_groups,
        lr=float(training_config.get("learning_rate", 1e-3)),
        weight_decay=float(training_config.get("weight_decay", 0.0)),
    )
    loss_fn = nn.CrossEntropyLoss()
    prior_strength = float(training_config.get("connectome_prior_strength", 1e-3))
    eval_batches = int(training_config.get("eval_batches", 50))
    eval_batch_size = int(training_config.get("eval_batch_size", batch_size))
    grad_clip = float(training_config.get("grad_clip", 1.0))
    fixed_eval_panel = bool(training_config.get("fixed_eval_panel", False))
    balanced_training = bool(training_config.get("balanced_training", False))
    network_warmup_steps = int(training_config.get("network_warmup_steps", 0))
    if network_warmup_steps < 0 or network_warmup_steps > steps:
        raise ValueError("network_warmup_steps must be between zero and training steps")
    analysis_indices = _analysis_indices(
        graph.num_nodes, groups, int(training_config.get("analysis_nodes", 256)), seed + 2
    )

    manifest = {
        "metrics_version": 2,
        "config": config,
        "config_path": str(Path(config_path)),
        "graph_manifest": graph.manifest,
        "runtime": runtime_manifest(),
        "device": str(device),
        "seed": seed,
        "training_mode": training_mode,
        "task": train_task.metadata(),
        "plastic_edge_count": len(plastic_edges),
        "trainable_parameters": model.trainable_parameter_count(),
        "analysis_nodes": analysis_indices.tolist(),
        "readout_calibration": calibration,
        "evaluation_steps": sorted(schedule),
        "evaluation_noise_seed": "seed + 10000 + completed_updates",
    }
    protocol = {
        "metrics_version": 2,
        "task": {
            key: value
            for key, value in task_config.items()
            if key not in {"odor_pattern_seed", "valence_seed"}
        },
        "training": training_config,
        "readout_normalization": normalization,
        "readout_min_scale": model_config.get("readout_min_scale", 1e-6),
        "leak": model.leak,
        "activation": model.activation_name,
        "readout_pool": model.readout_pool,
        "fixed_readout": fixed_readout_mode,
        "fixed_readout_seed": fixed_readout_seed if fixed_readout_mode else None,
        "plastic_edge_policy": model_config.get("plastic_edge_policy", "kc_to_mbon"),
    }
    protocol_id = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()[:16]
    manifest["benchmark_protocol"] = protocol_id
    write_json(output / "run_manifest.json", manifest)

    metrics_path = output / "metrics.csv"
    fields = [
        "step",
        "phase",
        "phase_step",
        "training_samples",
        "phase_training_samples",
        "train_loss",
        "task_loss",
        "prior_loss",
        "eval_loss",
        "eval_accuracy",
        "preference_index",
        "eval_examples",
        "grad_norm",
        "local_update_norm",
        "weight_drift",
        "elapsed_s",
        "eval_balanced_accuracy",
        "eval_worst_odor_accuracy",
        "eval_odors_covered",
        "eval_min_examples_per_odor",
        "eval_reversed_accuracy",
        "eval_retained_accuracy",
        "eval_margin_mean",
        "eval_margin_median",
        "eval_positive_margin_fraction",
    ]
    history: list[dict[str, Any]] = []
    started = time.perf_counter()
    record_steps = {0, steps}
    for fraction in training_config.get("record_fractions", [0.0, 0.1, 1.0]):
        record_steps.add(round(float(fraction) * steps))
    with metrics_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        latest_training: dict[str, Any] = {
            key: None
            for key in ("train_loss", "task_loss", "prior_loss", "grad_norm", "local_update_norm")
        }

        def log_evaluation(completed: int, phase: str, label_step: int) -> None:
            offset = train_task.reversal_step if phase == "reversal" else 0
            phase_step = completed - int(offset or 0)
            eval_task.generator.manual_seed(
                seed + 10_000 if fixed_eval_panel else seed + 10_000 + completed
            )
            scores = evaluate(
                model,
                eval_task,
                step=label_step,
                batches=eval_batches,
                batch_size=eval_batch_size,
                device=device,
                details_path=output / f"evaluation_{phase}_{completed:08d}.json",
            )
            row = {
                "step": completed,
                "phase": phase,
                "phase_step": phase_step,
                "training_samples": completed * batch_size,
                "phase_training_samples": phase_step * batch_size,
                **latest_training,
                **scores,
                "weight_drift": model.weight_drift(),
                "elapsed_s": time.perf_counter() - started,
            }
            writer.writerow(row)
            stream.flush()
            history.append(row)
            print(
                f"step={completed} phase={phase} acc={row['eval_accuracy']:.3f} "
                f"preference={row['preference_index']:.3f}",
                flush=True,
            )

        for step in range(steps + 1):
            if step in schedule:
                reversal = train_task.reversal_step
                if reversal is not None and step == reversal:
                    log_evaluation(step, "acquisition", step - 1)
                    log_evaluation(step, "reversal", step)
                else:
                    phase = (
                        "reversal" if reversal is not None and step > reversal else "acquisition"
                    )
                    log_evaluation(step, phase, step)
            if step in record_steps:
                record_activity(
                    model,
                    activity_task,
                    output / f"activity_step_{step:08d}.npz",
                    analysis_indices,
                    step=step,
                    samples=int(training_config.get("activity_samples", 32)),
                    batch_size=int(training_config.get("activity_batch_size", batch_size)),
                    device=device,
                )
            if step == steps:
                break
            model.train()
            batch = train_task.sample(
                batch_size,
                device,
                step=step,
                reinforced=True,
                balanced=balanced_training,
                balanced_start=step * batch_size,
            )
            optimizer.zero_grad(set_to_none=True)
            network_learning_enabled = step >= network_warmup_steps
            logits, _, local_update = model(
                batch.sensory,
                batch.dopamine,
                collect_local_update=(
                    training_mode == "local_plasticity" and network_learning_enabled
                ),
            )
            task_loss = loss_fn(logits, batch.labels)
            prior = model.prior_loss()
            loss = task_loss + prior_strength * prior
            loss.backward()
            if model.edge_delta is not None and not network_learning_enabled:
                model.edge_delta.grad = None
            grad_norm = float(torch.nn.utils.clip_grad_norm_(parameters, grad_clip))
            optimizer.step()
            local_norm = 0.0
            if local_update is not None:
                local_norm = model.apply_local_update(local_update)
            latest_training = {
                "train_loss": float(loss.detach()),
                "task_loss": float(task_loss.detach()),
                "prior_loss": float(prior.detach()),
                "grad_norm": grad_norm,
                "local_update_norm": local_norm,
            }

    _save_checkpoint(model, optimizer, config, output / "checkpoint_final.pt", steps)
    x = np.asarray([row["step"] for row in history], dtype=np.float64)
    accuracy = np.asarray([row["eval_accuracy"] for row in history], dtype=np.float64)
    preference = np.asarray([row["preference_index"] for row in history], dtype=np.float64)
    phases = {
        phase: summarize_phase(
            [row for row in history if row["phase"] == phase],
            batch_size=batch_size,
            threshold=threshold,
            consecutive=consecutive,
            early_steps=early_steps,
        )
        for phase in ("acquisition", "reversal")
        if any(row["phase"] == phase for row in history)
    }
    acquisition = phases["acquisition"]
    summary = {
        "seed": seed,
        "condition": config.get(
            "condition", f"{training_mode}-{model_config.get('io_policy', 'biological')}"
        ),
        "sweep_signature": config.get("sweep_signature"),
        "io_seed": int(model_config.get("io_seed", seed)),
        "odor_pattern_seed": task_config["odor_pattern_seed"],
        "valence_seed": task_config.get("valence_seed"),
        "graph_seed": graph.manifest.get("seed"),
        "metrics_version": 2,
        "benchmark_protocol": protocol_id,
        "status": "COMPLETED",
        "steps": steps,
        "training_mode": training_mode,
        "graph_method": graph.manifest.get("method", "real"),
        "weight_mode": weight_mode,
        "weight_seed": weight_seed if weight_mode == "random_permutation" else None,
        "io_policy": model_config.get("io_policy", "biological"),
        "recurrent_backend": model_config.get("recurrent_backend", "scatter"),
        "readout_pool": model.readout_pool,
        "fixed_readout": fixed_readout_mode,
        "fixed_readout_seed": fixed_readout_seed if fixed_readout_mode else None,
        "plastic_edge_policy": model_config.get("plastic_edge_policy", "kc_to_mbon"),
        "edge_learning_rate": float(
            training_config.get("edge_learning_rate", training_config.get("learning_rate", 1e-3))
        ),
        "elapsed_s": time.perf_counter() - started,
        "total_elapsed_s": time.perf_counter() - total_started,
        "calibration_elapsed_s": calibration["elapsed_s"] if calibration else 0.0,
        "calibration_samples": calibration["samples"] if calibration else 0,
        "training_samples": steps * batch_size,
        "num_odors": train_task.num_odors,
        "reversal_step": train_task.reversal_step,
        "final_eval_accuracy": float(accuracy[-1]),
        "best_eval_accuracy": float(accuracy.max()),
        "accuracy_aulc": normalized_area(x, accuracy),
        "preference_aulc": normalized_area(x, preference),
        "early_accuracy_aulc": acquisition["early_accuracy_aulc"],
        "early_training_samples": acquisition["early_samples"],
        "final_preference_index": float(preference[-1]),
        "final_eval_margin_mean": float(history[-1]["eval_margin_mean"]),
        "final_eval_margin_median": float(history[-1]["eval_margin_median"]),
        "steps_to_accuracy_threshold": acquisition["steps_to_accuracy_threshold"],
        "samples_to_accuracy_threshold": acquisition["samples_to_accuracy_threshold"],
        "samples_to_sustained_accuracy_threshold": (
            acquisition["samples_to_sustained_accuracy_threshold"]
        ),
        "sustained_threshold_reached": acquisition["sustained_threshold_reached"],
        "threshold_consecutive_evals": consecutive,
        "reversal_accuracy_aulc": phases.get("reversal", {}).get("accuracy_aulc"),
        "reversal_samples_to_sustained_accuracy_threshold": (
            phases.get("reversal", {}).get("samples_to_sustained_accuracy_threshold")
        ),
        "reversal_sustained_threshold_reached": (
            phases.get("reversal", {}).get("sustained_threshold_reached")
        ),
        "phase_metrics": phases,
        "accuracy_threshold": threshold,
        "plastic_edge_count": len(plastic_edges),
        "trainable_parameters": model.trainable_parameter_count(),
        "final_weight_drift": model.weight_drift(),
        **model.weight_change_metrics(),
        "peak_cuda_allocated_gib": (
            torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else 0.0
        ),
        "peak_cuda_reserved_gib": (
            torch.cuda.max_memory_reserved(device) / 1024**3 if device.type == "cuda" else 0.0
        ),
        "final_reversed_accuracy": (
            history[-1]["eval_reversed_accuracy"]
            if math.isfinite(history[-1]["eval_reversed_accuracy"])
            else None
        ),
        "final_retained_accuracy": (
            history[-1]["eval_retained_accuracy"]
            if math.isfinite(history[-1]["eval_retained_accuracy"])
            else None
        ),
        "final_eval_loss": history[-1]["eval_loss"],
        "metrics_file": str(metrics_path),
        "checkpoint": str(output / "checkpoint_final.pt"),
    }
    summary["total_elapsed_s"] = time.perf_counter() - total_started
    write_json(output / "summary.json", summary)
    return summary
