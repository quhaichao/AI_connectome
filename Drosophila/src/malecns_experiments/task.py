from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch


def _geometry_balanced_labels(
    patterns: torch.Tensor,
    *,
    seed: int,
    trials: int = 10_000,
    max_opposite_similarity: float | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Choose a balanced random labeling unrelated to odor-response geometry."""
    count = len(patterns)
    if count % 2:
        raise ValueError("Geometry-balanced valence requires an even number of odors")
    if trials < 1:
        raise ValueError("valence_balance_trials must be positive")
    similarity = (patterns @ patterns.T).cpu().numpy()
    upper = np.triu_indices(count, 1)
    rng = np.random.default_rng(seed)
    best: tuple[float, np.ndarray, float, float, float] | None = None
    base = np.r_[np.zeros(count // 2, dtype=np.int64), np.ones(count // 2, dtype=np.int64)]
    for _ in range(trials):
        labels = rng.permutation(base)
        same = labels[upper[0]] == labels[upper[1]]
        same_mean = float(similarity[upper][same].mean())
        opposite_mean = float(similarity[upper][~same].mean())
        opposite_max = float(similarity[upper][~same].max())
        if max_opposite_similarity is not None and opposite_max > max_opposite_similarity:
            continue
        candidate = (abs(same_mean - opposite_mean), labels, same_mean, opposite_mean, opposite_max)
        if best is None or candidate[0] < best[0]:
            best = candidate
    if best is None:
        raise ValueError(
            "No sampled balanced valence map satisfies valence_max_opposite_similarity"
        )
    return torch.as_tensor(best[1]), {
        "same_label_cosine_mean": best[2],
        "opposite_label_cosine_mean": best[3],
        "absolute_gap": best[0],
        "maximum_opposite_label_cosine": best[4],
    }


@dataclass
class ConditioningBatch:
    sensory: torch.Tensor
    dopamine: torch.Tensor
    labels: torch.Tensor
    odor_ids: torch.Tensor


class OlfactoryConditioningTask:
    """Valence conditioning or odor-identity classification at annotated ORN nodes.

    The default odor code is a reproducible sparse ORN population code. A measured
    odor-response matrix can replace it through odor_patterns_file.
    Odor identity uses one class per odor and has no binary dopamine reinforcement.
    """

    def __init__(
        self,
        config: dict[str, Any],
        num_orn: int,
        seed: int,
        orn_group_ids: np.ndarray | None = None,
    ) -> None:
        self.num_orn = int(num_orn)
        self.num_odors = int(config.get("num_odors", 2))
        if self.num_odors < 2:
            raise ValueError("Olfactory conditioning needs at least two odors")
        self.label_mode = str(config.get("label_mode", "valence"))
        if self.label_mode not in {"valence", "odor_identity"}:
            raise ValueError(f"Unknown label_mode: {self.label_mode}")
        self.num_classes = self.num_odors if self.label_mode == "odor_identity" else 2
        self.sequence_length = int(config.get("sequence_length", 24))
        self.odor_start = int(config.get("odor_start", 3))
        self.odor_steps = int(config.get("odor_steps", 6))
        self.reinforcement_start = int(config.get("reinforcement_start", 10))
        self.reinforcement_steps = int(config.get("reinforcement_steps", 4))
        self.odor_amplitude = float(config.get("odor_amplitude", 1.0))
        self.dopamine_amplitude = float(config.get("dopamine_amplitude", 1.0))
        self.noise_std = float(config.get("noise_std", 0.02))
        self.concentration_min = float(config.get("concentration_min", 1.0))
        self.concentration_max = float(config.get("concentration_max", 1.0))
        if not 0 < self.concentration_min <= self.concentration_max:
            raise ValueError("Concentration range must be positive and ordered")
        self.reversal_step = config.get("reversal_step")
        if self.label_mode == "odor_identity" and self.reversal_step is not None:
            raise ValueError("Valence reversal is undefined for odor-identity classification")
        if self.reversal_step is not None:
            self.reversal_step = int(self.reversal_step)
            if self.reversal_step < 1:
                raise ValueError("reversal_step must be positive")
        self.reversal_odors = list(config.get("reversal_odors", range(self.num_odors)))
        if (
            not self.reversal_odors
            or len(set(self.reversal_odors)) != len(self.reversal_odors)
            or any(
                not isinstance(odor, int) or not 0 <= odor < self.num_odors
                for odor in self.reversal_odors
            )
        ):
            raise ValueError("reversal_odors must contain unique valid odor indices")
        self.initial_valence = 1 - torch.arange(self.num_odors, dtype=torch.long) % 2
        self.valence_seed = config.get("valence_seed")
        if self.valence_seed is not None:
            permutation = np.random.default_rng(int(self.valence_seed)).permutation(self.num_odors)
            self.initial_valence = self.initial_valence[torch.as_tensor(permutation)]
        if self.odor_start + self.odor_steps > self.sequence_length:
            raise ValueError("odor window exceeds sequence length")
        if self.reinforcement_start + self.reinforcement_steps > self.sequence_length:
            raise ValueError("reinforcement window exceeds sequence length")
        self.generator = torch.Generator(device="cpu").manual_seed(seed)
        pattern_file = config.get("odor_patterns_file")
        if pattern_file:
            patterns = np.load(Path(pattern_file))
            if patterns.shape != (self.num_odors, self.num_orn):
                raise ValueError(
                    f"odor pattern shape {patterns.shape} != {(self.num_odors, self.num_orn)}"
                )
            self.pattern_source = str(Path(pattern_file))
            pattern_tensor = torch.as_tensor(patterns, dtype=torch.float32)
        else:
            rng = np.random.default_rng(int(config.get("odor_pattern_seed", seed + 77)))
            patterns = np.zeros((self.num_odors, self.num_orn), dtype=np.float32)
            pattern_mode = str(config.get("odor_pattern_mode", "independent_sparse"))
            if pattern_mode == "independent_sparse":
                fraction = float(config.get("active_orn_fraction", 0.2))
                active = max(1, min(self.num_orn, round(self.num_orn * fraction)))
                for odor in range(self.num_odors):
                    chosen = rng.choice(self.num_orn, size=active, replace=False)
                    patterns[odor, chosen] = rng.uniform(0.7, 1.3, size=active)
                self.pattern_source = "deterministic_sparse_orn_code"
            elif pattern_mode == "glomerular_correlated":
                if orn_group_ids is None or len(orn_group_ids) != self.num_orn:
                    raise ValueError("Glomerular odor codes require one group ID per ORN")
                group_ids = np.asarray(orn_group_ids)
                unique_groups, inverse = np.unique(group_ids, return_inverse=True)
                fraction = float(config.get("active_glomerulus_fraction", 0.2))
                active = max(1, min(len(unique_groups), round(len(unique_groups) * fraction)))
                for odor in range(self.num_odors):
                    chosen = rng.choice(len(unique_groups), size=active, replace=False)
                    amplitudes = rng.uniform(0.7, 1.3, size=active)
                    for group_index, amplitude in zip(chosen, amplitudes, strict=True):
                        patterns[odor, inverse == group_index] = amplitude
                self.pattern_source = f"glomerular_correlated_code:{len(unique_groups)}_groups"
            else:
                raise ValueError(f"Unknown odor_pattern_mode: {pattern_mode}")
            pattern_tensor = torch.as_tensor(patterns)
        norms = torch.linalg.vector_norm(pattern_tensor, dim=1, keepdim=True).clamp_min(1e-8)
        self.patterns = pattern_tensor / norms
        mode = config.get("valence_mode", "random_balanced")
        if self.label_mode == "odor_identity":
            self.initial_valence = torch.arange(self.num_odors, dtype=torch.long)
        elif mode == "geometry_balanced":
            self.initial_valence, self.valence_geometry = _geometry_balanced_labels(
                self.patterns,
                seed=int(config.get("valence_seed", seed)),
                trials=int(config.get("valence_balance_trials", 10000)),
                max_opposite_similarity=config.get("valence_max_opposite_similarity"),
            )
        elif mode != "random_balanced":
            raise ValueError(f"Unknown valence mode: {mode}")

    def valence_map(self, step: int) -> torch.Tensor:
        mapping = self.initial_valence.clone()
        if self.reversal_step is not None and step >= self.reversal_step:
            mapping[self.reversal_odors] = 1 - mapping[self.reversal_odors]
        return mapping

    def sample(
        self,
        batch_size: int,
        device: torch.device,
        *,
        step: int,
        reinforced: bool,
        balanced: bool = False,
        balanced_start: int = 0,
    ) -> ConditioningBatch:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if balanced:
            odor_ids = (torch.arange(batch_size) + balanced_start) % self.num_odors
        else:
            odor_ids = torch.randint(
                self.num_odors, (batch_size,), generator=self.generator, dtype=torch.long
            )
        labels = self.valence_map(step).index_select(0, odor_ids)
        sensory = self.noise_std * torch.randn(
            batch_size,
            self.sequence_length,
            self.num_orn,
            generator=self.generator,
        )
        selected = self.patterns.index_select(0, odor_ids)
        concentration = self.concentration_min + (
            self.concentration_max - self.concentration_min
        ) * torch.rand(batch_size, generator=self.generator)
        sensory[:, self.odor_start : self.odor_start + self.odor_steps] += (
            self.odor_amplitude * concentration[:, None, None] * selected.unsqueeze(1)
        )
        dopamine = torch.zeros(batch_size, self.sequence_length, dtype=torch.float32)
        if reinforced and self.label_mode == "valence":
            modulation = torch.where(labels == 1, 1.0, -1.0) * self.dopamine_amplitude
            dopamine[
                :, self.reinforcement_start : self.reinforcement_start + self.reinforcement_steps
            ] = modulation.unsqueeze(1)
        return ConditioningBatch(
            sensory=sensory.to(device),
            dopamine=dopamine.to(device),
            labels=labels.to(device),
            odor_ids=odor_ids.to(device),
        )

    def metadata(self) -> dict[str, Any]:
        return {
            "name": "olfactory_conditioning",
            "num_orn": self.num_orn,
            "num_odors": self.num_odors,
            "num_classes": self.num_classes,
            "label_mode": self.label_mode,
            "class_map": self.initial_valence.tolist(),
            "sequence_length": self.sequence_length,
            "odor_window": [self.odor_start, self.odor_start + self.odor_steps],
            "reinforcement_window": [
                self.reinforcement_start,
                self.reinforcement_start + self.reinforcement_steps,
            ],
            "pattern_source": self.pattern_source,
            "concentration_range": [self.concentration_min, self.concentration_max],
            "reversal_step": self.reversal_step,
            "reversal_odors": self.reversal_odors,
            "initial_valence": self.initial_valence.tolist(),
            "valence_seed": self.valence_seed,
        }
