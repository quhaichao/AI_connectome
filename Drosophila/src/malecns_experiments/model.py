from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .graph import GraphData

TrainingMode = Literal["readout", "local_plasticity", "constrained_edges", "full_edges"]


class _FixedSparseDrive(torch.autograd.Function):
    """Use cached CSR transpose for state gradients; graph weights remain frozen."""

    @staticmethod
    def forward(ctx, state, adjacency, transpose):
        ctx.save_for_backward(transpose)
        return torch.sparse.mm(adjacency, state.T).T

    @staticmethod
    def backward(ctx, gradient):
        (transpose,) = ctx.saved_tensors
        return torch.sparse.mm(transpose, gradient.T).T, None, None


class _TrainableSparseDrive(torch.autograd.Function):
    """Sparse state gradients and chunked edge gradients without dense adjacency."""

    @staticmethod
    def forward(ctx, state, weights, adjacency, transpose, src, dst, chunk_size):
        ctx.save_for_backward(state, transpose, src, dst)
        ctx.chunk_size = chunk_size
        return torch.sparse.mm(adjacency, state.T).T.contiguous()

    @staticmethod
    def backward(ctx, gradient):
        state, transpose, src, dst = ctx.saved_tensors
        state_gradient = (
            torch.sparse.mm(transpose, gradient.T).T if ctx.needs_input_grad[0] else None
        )
        edge_gradient = state.new_empty(src.numel())
        for start in range(0, src.numel(), ctx.chunk_size):
            stop = min(start + ctx.chunk_size, src.numel())
            edge_gradient[start:stop] = (
                state[:, src[start:stop]] * gradient[:, dst[start:stop]]
            ).sum(0)
        return state_gradient, edge_gradient, None, None, None, None, None


class FullCNSRateNetwork(nn.Module):
    """Full MaleCNS sparse rate network with several explicitly different learners."""

    def __init__(
        self,
        graph: GraphData,
        groups: dict[str, np.ndarray],
        plastic_edge_indices: np.ndarray,
        *,
        training_mode: TrainingMode,
        leak: float = 0.2,
        activation: str = "relu",
        edge_chunk_size: int = 2_000_000,
        gradient_checkpointing: bool = True,
        train_readout: bool = True,
        num_classes: int = 2,
        local_eligibility_decay: float = 0.9,
        local_learning_rate: float = 1e-3,
        local_max_factor: float = 5.0,
        local_homeostasis: float = 0.0,
        recurrent_backend: str = "scatter",
        base_weight_override: np.ndarray | None = None,
        readout_pool: str = "final",
        cached_fixed_backward: bool = False,
        readout_window: tuple[int, int] | None = None,
        edge_parameterization: str = "exponential",
    ) -> None:
        super().__init__()
        if num_classes < 2 or int(num_classes) != num_classes:
            raise ValueError("num_classes must be an integer >= 2")
        if num_classes != 2 and training_mode == "local_plasticity":
            raise ValueError("Local valence plasticity only supports binary classification")
        if training_mode not in {"readout", "local_plasticity", "constrained_edges", "full_edges"}:
            raise ValueError(f"Unknown training mode: {training_mode}")
        if not 0 < leak <= 1:
            raise ValueError("leak must be in (0, 1]")
        for required in ("orn", "dan_positive", "dan_negative", "kc", "mbon", "output"):
            if required not in groups:
                raise KeyError(f"Missing required cell group: {required}")
        if edge_parameterization not in {"exponential", "linear"}:
            raise ValueError("Unknown edge parameterization")
        self.edge_parameterization = edge_parameterization
        self.num_nodes = graph.num_nodes
        self.training_mode = training_mode
        self.leak = float(leak)
        self.activation_name = activation
        self.edge_chunk_size = int(edge_chunk_size)
        self.gradient_checkpointing = bool(gradient_checkpointing)
        self.local_eligibility_decay = float(local_eligibility_decay)
        self.local_learning_rate = float(local_learning_rate)
        self.local_max_factor = float(local_max_factor)
        self.local_homeostasis = float(local_homeostasis)
        if recurrent_backend not in {"scatter", "sparse_fixed", "sparse_trainable"}:
            raise ValueError("Unknown recurrent backend")
        self.recurrent_backend = recurrent_backend
        if readout_pool not in {"final", "temporal_mean", "temporal_max"}:
            raise ValueError(f"Unknown readout_pool: {readout_pool}")
        self.readout_pool = readout_pool
        if readout_window is not None and not 0 <= readout_window[0] < readout_window[1]:
            raise ValueError("Invalid readout window")
        if readout_window is not None and readout_pool == "final":
            raise ValueError("Windowed readout requires temporal pooling")
        self.readout_window = readout_window

        self.register_buffer("src", torch.tensor(np.asarray(graph.src), dtype=torch.long))
        self.register_buffer("dst", torch.tensor(np.asarray(graph.dst), dtype=torch.long))
        if base_weight_override is None:
            base = torch.tensor(np.asarray(graph.weight), dtype=torch.float32)
        else:
            weights = np.asarray(base_weight_override, dtype=np.float32)
            if weights.shape != (graph.num_edges,):
                raise ValueError("base_weight_override must match graph edge count")
            base = torch.tensor(weights, dtype=torch.float32)
        self.register_buffer("base_weight", base)
        self.register_buffer("evaluation_adjacency", None, persistent=False)
        if recurrent_backend == "sparse_trainable":
            if gradient_checkpointing:
                raise ValueError("sparse_trainable does not need gradient checkpointing")
            # GraphData has one edge per ordered cell pair; reject duplicates explicitly.
            for prefix, row, col in (("csr", graph.dst, graph.src), ("csc", graph.src, graph.dst)):
                keys = np.asarray(row, dtype=np.int64) * graph.num_nodes + col
                order = np.argsort(keys)
                if np.any(keys[order][1:] == keys[order][:-1]):
                    raise ValueError("sparse_trainable requires unique ordered edges")
                crow = np.r_[0, np.cumsum(np.bincount(row, minlength=graph.num_nodes))]
                for suffix, value in (("order", order), ("crow", crow), ("col", col[order])):
                    self.register_buffer(
                        f"{prefix}_{suffix}",
                        torch.tensor(value, dtype=torch.long),
                        persistent=False,
                    )
            self._drive_weights = self._drive_adjacency = self._drive_transpose = None
            self._drive_cache_version = None
        if recurrent_backend == "sparse_fixed" and training_mode != "full_edges":
            adjacency = (
                torch.sparse_coo_tensor(
                    torch.stack((self.dst, self.src)),
                    base,
                    (self.num_nodes, self.num_nodes),
                )
                .coalesce()
                .to_sparse_csr()
            )
            self.register_buffer("fixed_adjacency", adjacency, persistent=False)
            if cached_fixed_backward and training_mode == "constrained_edges":
                self.register_buffer(
                    "fixed_transpose", adjacency.transpose(0, 1).to_sparse_csr(), persistent=False
                )
        self.register_buffer(
            "plastic_edge_indices",
            torch.as_tensor(np.asarray(plastic_edge_indices), dtype=torch.long),
        )
        sorted_plastic = np.asarray(plastic_edge_indices, dtype=np.int64)
        self._plastic_chunk_bounds: dict[int, tuple[int, int]] = {}
        for start in range(0, graph.num_edges, self.edge_chunk_size):
            stop = min(start + self.edge_chunk_size, graph.num_edges)
            left = int(np.searchsorted(sorted_plastic, start, side="left"))
            right = int(np.searchsorted(sorted_plastic, stop, side="left"))
            self._plastic_chunk_bounds[start] = (left, right)
        for name in ("orn", "dan_positive", "dan_negative", "kc", "mbon", "output"):
            self.register_buffer(f"group_{name}", torch.as_tensor(groups[name], dtype=torch.long))
        if recurrent_backend == "sparse_trainable":
            selected = slice(None) if training_mode == "full_edges" else self.plastic_edge_indices
            self.register_buffer("drive_src", self.src[selected].clone(), persistent=False)
            self.register_buffer("drive_dst", self.dst[selected].clone(), persistent=False)

        if training_mode == "local_plasticity":
            self.register_buffer("mutable_weight", base.clone())
            self.edge_delta = None
        elif training_mode == "constrained_edges":
            self.register_buffer("mutable_weight", torch.empty(0))
            self.edge_delta = nn.Parameter(
                torch.zeros(len(plastic_edge_indices), dtype=torch.float32)
            )
        elif training_mode == "full_edges":
            self.register_buffer("mutable_weight", torch.empty(0))
            self.edge_delta = nn.Parameter(torch.zeros(graph.num_edges, dtype=torch.float32))
        else:
            self.register_buffer("mutable_weight", torch.empty(0))
            self.edge_delta = None

        self.readout = nn.Linear(len(groups["output"]), int(num_classes))
        self.register_buffer("readout_center", torch.zeros(len(groups["output"])))
        self.register_buffer("readout_scale", torch.ones(len(groups["output"])))
        self.readout.weight.requires_grad_(train_readout)
        self.readout.bias.requires_grad_(train_readout)

    def _activation(self, value: torch.Tensor) -> torch.Tensor:
        if self.activation_name == "relu":
            return torch.relu(value)
        if self.activation_name == "softplus":
            return torch.nn.functional.softplus(value)
        if self.activation_name == "tanh":
            return torch.tanh(value)
        raise ValueError(f"Unknown activation: {self.activation_name}")

    def edge_multiplier(self, delta: torch.Tensor) -> torch.Tensor:
        """Linear experiments project parameters after updates; historical mode is unchanged."""
        if self.edge_parameterization == "linear":
            return 1.0 + delta
        return delta.clamp(-3.0, 3.0).exp()

    def _weight_chunk(self, start: int, stop: int) -> torch.Tensor:
        if self.training_mode == "local_plasticity":
            return self.mutable_weight[start:stop]
        base = self.base_weight[start:stop]
        if self.training_mode == "full_edges":
            assert self.edge_delta is not None
            return base * self.edge_multiplier(self.edge_delta[start:stop])
        if self.training_mode == "constrained_edges":
            assert self.edge_delta is not None
            left, right = self._plastic_chunk_bounds[start]
            if left == right:
                return base
            result = base.clone()
            local_positions = self.plastic_edge_indices[left:right] - start
            result[local_positions] *= self.edge_multiplier(self.edge_delta[left:right])
            return result
        return base

    def recurrent_drive(self, state: torch.Tensor) -> torch.Tensor:
        if self.recurrent_backend == "sparse_trainable":
            if torch.is_grad_enabled() and self._drive_parameters.requires_grad:
                return _TrainableSparseDrive.apply(
                    state,
                    self._drive_parameters,
                    self._drive_adjacency,
                    self._drive_transpose,
                    self.drive_src,
                    self.drive_dst,
                    min(self.edge_chunk_size, 1_000_000),
                )
            return torch.sparse.mm(self._drive_adjacency, state.T).T
        if self.evaluation_adjacency is not None:
            return torch.sparse.mm(self.evaluation_adjacency, state.T).T
        if hasattr(self, "fixed_adjacency"):
            output = (
                _FixedSparseDrive.apply(state, self.fixed_adjacency, self.fixed_transpose)
                if hasattr(self, "fixed_transpose") and state.requires_grad
                else torch.sparse.mm(self.fixed_adjacency, state.T).T
            )
            edge_ids = self.plastic_edge_indices
            if self.training_mode in {"local_plasticity", "constrained_edges"}:
                base = self.base_weight[edge_ids]
                if self.training_mode == "local_plasticity":
                    difference = self.mutable_weight[edge_ids] - base
                else:
                    difference = base * (
                        self.edge_delta
                        if self.edge_parameterization == "linear"
                        else torch.expm1(self.edge_delta.clamp(-3.0, 3.0))
                    )
                messages = state.index_select(1, self.src[edge_ids]) * difference
                output = output.index_add(1, self.dst[edge_ids], messages)
            return output
        output = torch.zeros_like(state)
        for start in range(0, self.src.numel(), self.edge_chunk_size):
            stop = min(start + self.edge_chunk_size, self.src.numel())
            src = self.src[start:stop]
            dst = self.dst[start:stop]
            messages = state.index_select(1, src) * self._weight_chunk(start, stop).unsqueeze(0)
            output.index_add_(1, dst, messages)
        return output

    def _step(
        self,
        state: torch.Tensor,
        sensory_t: torch.Tensor,
        dopamine_t: torch.Tensor,
    ) -> torch.Tensor:
        drive = self.recurrent_drive(state)
        drive.index_add_(1, self.group_orn, sensory_t)
        positive = torch.clamp(dopamine_t, min=0).unsqueeze(1)
        negative = torch.clamp(-dopamine_t, min=0).unsqueeze(1)
        if self.group_dan_positive.numel():
            drive.index_add_(
                1,
                self.group_dan_positive,
                positive.expand(-1, self.group_dan_positive.numel())
                / max(self.group_dan_positive.numel() ** 0.5, 1.0),
            )
        if self.group_dan_negative.numel():
            drive.index_add_(
                1,
                self.group_dan_negative,
                negative.expand(-1, self.group_dan_negative.numel())
                / max(self.group_dan_negative.numel() ** 0.5, 1.0),
            )
        candidate = self._activation(drive)
        return (1.0 - self.leak) * state + self.leak * candidate

    def _local_observe(
        self,
        previous: torch.Tensor,
        current: torch.Tensor,
        dopamine_t: torch.Tensor,
        eligibility: torch.Tensor,
        update: torch.Tensor,
    ) -> None:
        edge_count = self.plastic_edge_indices.numel()
        with torch.no_grad():
            for start in range(0, edge_count, self.edge_chunk_size):
                stop = min(start + self.edge_chunk_size, edge_count)
                edge_ids = self.plastic_edge_indices[start:stop]
                pre = previous.detach().index_select(1, self.src.index_select(0, edge_ids))
                post = current.detach().index_select(1, self.dst.index_select(0, edge_ids))
                eligibility[:, start:stop].mul_(self.local_eligibility_decay).add_(pre * post)
                update[start:stop].add_(
                    (dopamine_t.detach().unsqueeze(1) * eligibility[:, start:stop]).mean(dim=0)
                )

    def forward(
        self,
        sensory: torch.Tensor,
        dopamine: torch.Tensor,
        *,
        collect_local_update: bool = False,
        record_indices: torch.Tensor | None = None,
        activity_transform: Callable[[torch.Tensor, int], torch.Tensor] | None = None,
        readout_transform: Callable[[torch.Tensor, int], torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        if sensory.ndim != 3 or sensory.shape[2] != self.group_orn.numel():
            raise ValueError("sensory must have shape [batch, time, number_of_ORNs]")
        if dopamine.shape != sensory.shape[:2]:
            raise ValueError("dopamine must have shape [batch, time]")
        drive_version = (
            self.edge_delta._version if self.edge_delta is not None else self.base_weight._version
        )
        if self.recurrent_backend == "sparse_trainable" and (
            torch.is_grad_enabled() or self._drive_cache_version != drive_version
        ):
            if self.training_mode == "constrained_edges":
                self._drive_parameters = self.base_weight[
                    self.plastic_edge_indices
                ] * self.edge_multiplier(self.edge_delta)
                self._drive_weights = self.base_weight.detach().clone()
                self._drive_weights[self.plastic_edge_indices] = self._drive_parameters.detach()
            else:
                self._drive_weights = torch.cat(
                    [
                        self._weight_chunk(
                            start, min(start + self.edge_chunk_size, self.src.numel())
                        )
                        for start in range(0, self.src.numel(), self.edge_chunk_size)
                    ]
                )
                self._drive_parameters = self._drive_weights
            size = (self.num_nodes, self.num_nodes)
            self._drive_adjacency = torch.sparse_csr_tensor(
                self.csr_crow, self.csr_col, self._drive_weights.detach()[self.csr_order], size=size
            )
            self._drive_transpose = (
                torch.sparse_csr_tensor(
                    self.csc_crow,
                    self.csc_col,
                    self._drive_weights.detach()[self.csc_order],
                    size=size,
                )
                if torch.is_grad_enabled()
                else None
            )
            self._drive_cache_version = drive_version
        if self.training_mode == "full_edges" and self.recurrent_backend == "sparse_fixed":
            if torch.is_grad_enabled():
                self.evaluation_adjacency = None
            elif self.evaluation_adjacency is None:
                weight = self.base_weight * self.edge_multiplier(self.edge_delta)
                self.evaluation_adjacency = (
                    torch.sparse_coo_tensor(
                        torch.stack((self.dst, self.src)),
                        weight,
                        (self.num_nodes, self.num_nodes),
                    )
                    .coalesce()
                    .to_sparse_csr()
                )
        state = torch.zeros(
            sensory.shape[0], self.num_nodes, device=sensory.device, dtype=sensory.dtype
        )
        activity: list[torch.Tensor] = []
        pooled_features = None
        eligibility = update = None
        if collect_local_update:
            if self.training_mode != "local_plasticity":
                raise ValueError("collect_local_update is only valid for local_plasticity")
            eligibility = torch.zeros(
                sensory.shape[0],
                self.plastic_edge_indices.numel(),
                device=sensory.device,
                dtype=sensory.dtype,
            )
            update = torch.zeros(
                self.plastic_edge_indices.numel(), device=sensory.device, dtype=sensory.dtype
            )
        use_checkpoint = (
            self.training
            and self.gradient_checkpointing
            and self.training_mode in {"constrained_edges", "full_edges"}
        )
        if self.readout_window is not None and self.readout_window[1] > sensory.shape[1]:
            raise ValueError("Readout window exceeds sequence")
        pool_steps = 0
        simulation_steps = sensory.shape[1]
        if (
            record_indices is None
            and not collect_local_update
            and activity_transform is None
            and self.readout_window is not None
        ):
            # The state is reset every call; an unobserved post-readout tail cannot affect the loss.
            simulation_steps = self.readout_window[1]
        for time_index in range(simulation_steps):
            previous = state
            if use_checkpoint:
                state = checkpoint(
                    self._step,
                    state,
                    sensory[:, time_index],
                    dopamine[:, time_index],
                    use_reentrant=False,
                )
            else:
                state = self._step(state, sensory[:, time_index], dopamine[:, time_index])
            if activity_transform is not None:
                state = activity_transform(state, time_index)
            if update is not None and eligibility is not None:
                self._local_observe(previous, state, dopamine[:, time_index], eligibility, update)
            if record_indices is not None:
                activity.append(state.index_select(1, record_indices))
            if self.readout_window is not None and not (
                self.readout_window[0] <= time_index < self.readout_window[1]
            ):
                continue
            pool_steps += 1
            current_features = state.index_select(1, self.group_output)
            if self.readout_pool == "temporal_mean":
                pooled_features = (
                    current_features
                    if pooled_features is None
                    else pooled_features + current_features
                )
            elif self.readout_pool == "temporal_max":
                pooled_features = (
                    current_features
                    if pooled_features is None
                    else torch.maximum(pooled_features, current_features)
                )
        features = state.index_select(1, self.group_output)
        if self.readout_pool == "temporal_mean":
            features = pooled_features / pool_steps
        elif self.readout_pool == "temporal_max":
            features = pooled_features
        normalized_features = (features - self.readout_center) / self.readout_scale
        if readout_transform is not None:
            normalized_features = readout_transform(normalized_features, 0)
        logits = self.readout(normalized_features)
        recorded = torch.stack(activity, dim=1) if activity else None
        return logits, recorded, update

    def pool_recorded_output(self, activity: torch.Tensor) -> torch.Tensor:
        if self.readout_window is not None:
            activity = activity[:, self.readout_window[0] : self.readout_window[1]]
        if self.readout_pool == "temporal_mean":
            return activity.mean(dim=1)
        if self.readout_pool == "temporal_max":
            return activity.amax(dim=1)
        return activity[:, -1]

    @torch.no_grad()
    def apply_local_update(self, update: torch.Tensor) -> float:
        if self.training_mode != "local_plasticity":
            raise RuntimeError("Local updates require local_plasticity mode")
        if update.numel() == 0:
            return 0.0
        edge_ids = self.plastic_edge_indices
        base = self.base_weight.index_select(0, edge_ids)
        current = self.mutable_weight.index_select(0, edge_ids)
        factor = torch.exp(torch.clamp(self.local_learning_rate * update, -0.2, 0.2))
        magnitude = current.abs() * factor
        maximum = base.abs() * self.local_max_factor
        magnitude = torch.minimum(magnitude, maximum)
        changed = torch.sign(base) * magnitude
        if self.local_homeostasis > 0:
            changed.lerp_(base, self.local_homeostasis)
        self.mutable_weight.index_copy_(0, edge_ids, changed)
        return float(torch.linalg.vector_norm(update).cpu())

    def prior_loss(self) -> torch.Tensor:
        if self.edge_delta is None:
            return self.readout.weight.new_zeros(())
        return self.edge_delta.square().mean()

    @torch.no_grad()
    def weight_drift(self) -> float:
        if self.training_mode == "local_plasticity":
            current = self.mutable_weight.index_select(0, self.plastic_edge_indices)
            base = self.base_weight.index_select(0, self.plastic_edge_indices)
            return float((current - base).abs().mean() / base.abs().mean().clamp_min(1e-8))
        if self.edge_delta is not None:
            return float(self.edge_delta.abs().mean())
        return 0.0

    def trainable_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)

    @torch.no_grad()
    def weight_change_metrics(self) -> dict[str, float | int]:
        plastic_base = self.base_weight[self.plastic_edge_indices]
        if self.training_mode == "local_plasticity":
            plastic_current = self.mutable_weight[self.plastic_edge_indices]
        elif self.edge_delta is not None:
            delta = self.edge_delta
            if self.training_mode == "full_edges":
                delta = delta[self.plastic_edge_indices]
            plastic_current = plastic_base * self.edge_multiplier(delta)
        else:
            plastic_current = plastic_base
        absolute_change = squared_change = base_absolute = base_squared = 0.0
        changed = nonzero = 0
        for start in range(0, self.src.numel(), self.edge_chunk_size):
            stop = min(start + self.edge_chunk_size, self.src.numel())
            base = self.base_weight[start:stop]
            difference = self._weight_chunk(start, stop) - base
            absolute_change += float(difference.abs().sum())
            squared_change += float(difference.square().sum())
            base_absolute += float(base.abs().sum())
            base_squared += float(base.square().sum())
            changed += int(torch.count_nonzero(difference))
            nonzero += int(torch.count_nonzero(base))
        return {
            "plastic_relative_l1_change": float(
                (plastic_current - plastic_base).abs().sum()
                / plastic_base.abs().sum().clamp_min(1e-30)
            ),
            "edge_relative_l1_change": absolute_change / max(base_absolute, 1e-30),
            "edge_relative_l2_change": (squared_change / max(base_squared, 1e-30)) ** 0.5,
            "changed_edge_count": changed,
            "nonzero_edge_count": nonzero,
            "nonzero_plastic_edge_count": int(
                torch.count_nonzero(self.base_weight.index_select(0, self.plastic_edge_indices))
            ),
        }
