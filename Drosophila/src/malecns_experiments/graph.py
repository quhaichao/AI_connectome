from __future__ import annotations

import shutil
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .io import ensure_empty_dir, read_json, sha256_file, write_json

ARRAY_FILES = ("body_id.npy", "node_sign.npy", "src.npy", "dst.npy", "count.npy", "weight.npy")


@dataclass
class GraphData:
    root: Path
    body_id: np.ndarray
    node_sign: np.ndarray
    src: np.ndarray
    dst: np.ndarray
    count: np.ndarray
    weight: np.ndarray
    manifest: dict[str, Any]

    @property
    def num_nodes(self) -> int:
        return int(self.body_id.shape[0])

    @property
    def num_edges(self) -> int:
        return int(self.src.shape[0])

    @classmethod
    def load(cls, root: str | Path, *, mmap: bool = True) -> GraphData:
        directory = Path(root)
        required = (*ARRAY_FILES, "nodes.parquet", "manifest.json")
        missing = [name for name in required if not (directory / name).exists()]
        if missing:
            raise FileNotFoundError(f"Incomplete graph artifact at {directory}: {missing}")
        mode = "r" if mmap else None
        arrays = {name[:-4]: np.load(directory / name, mmap_mode=mode) for name in ARRAY_FILES}
        return cls(directory, manifest=read_json(directory / "manifest.json"), **arrays)

    def nodes(self) -> pd.DataFrame:
        return pd.read_parquet(self.root / "nodes.parquet")

    def edge_chunks(self, chunk_size: int) -> Iterator[tuple[int, int]]:
        for start in range(0, self.num_edges, chunk_size):
            yield start, min(start + chunk_size, self.num_edges)


def transform_counts(count: np.ndarray, method: str) -> np.ndarray:
    values = np.asarray(count, dtype=np.float32)
    if method == "raw":
        return values.copy()
    if method == "log1p":
        return np.log1p(values).astype(np.float32, copy=False)
    if method == "sqrt":
        return np.sqrt(values).astype(np.float32, copy=False)
    if method == "binary":
        return np.ones_like(values, dtype=np.float32)
    raise ValueError(f"Unknown weight transform: {method}")


def build_normalized_weights(
    src: np.ndarray,
    dst: np.ndarray,
    count: np.ndarray,
    node_sign: np.ndarray,
    output_path: str | Path,
    *,
    num_nodes: int,
    transform: str,
    recurrent_gain: float,
    chunk_size: int = 2_000_000,
) -> dict[str, float]:
    incoming = np.zeros(num_nodes, dtype=np.float64)
    for start in range(0, len(src), chunk_size):
        stop = min(start + chunk_size, len(src))
        magnitude = transform_counts(count[start:stop], transform).astype(np.float64)
        incoming += np.bincount(np.asarray(dst[start:stop]), weights=magnitude, minlength=num_nodes)
    output = np.lib.format.open_memmap(output_path, mode="w+", dtype=np.float32, shape=(len(src),))
    for start in range(0, len(src), chunk_size):
        stop = min(start + chunk_size, len(src))
        magnitude = transform_counts(count[start:stop], transform)
        denominator = incoming[np.asarray(dst[start:stop])]
        normalized = np.divide(
            magnitude,
            denominator,
            out=np.zeros_like(magnitude, dtype=np.float32),
            where=denominator > 0,
        )
        normalized *= np.asarray(node_sign[np.asarray(src[start:stop])], dtype=np.float32)
        output[start:stop] = np.float32(recurrent_gain) * normalized
    output.flush()
    nonzero = incoming[incoming > 0]
    return {
        "incoming_magnitude_min_nonzero": float(nonzero.min()) if len(nonzero) else 0.0,
        "incoming_magnitude_max": float(incoming.max(initial=0.0)),
        "targets_with_input": len(nonzero),
    }


def graph_hashes(root: str | Path) -> dict[str, str]:
    directory = Path(root)
    return {
        name: sha256_file(directory / name)
        for name in (*ARRAY_FILES, "nodes.parquet")
        if (directory / name).exists()
    }


def audit_graph(root: str | Path, *, verify_hashes: bool = True) -> dict[str, Any]:
    graph = GraphData.load(root)
    errors: list[str] = []
    warnings: list[str] = []
    if not (len(graph.src) == len(graph.dst) == len(graph.count) == len(graph.weight)):
        errors.append("edge arrays have inconsistent lengths")
    if graph.num_edges:
        if int(graph.src.min()) < 0 or int(graph.dst.min()) < 0:
            errors.append("negative endpoint")
        if int(graph.src.max()) >= graph.num_nodes or int(graph.dst.max()) >= graph.num_nodes:
            errors.append("endpoint outside node range")
        if np.any(np.asarray(graph.count) <= 0):
            errors.append("non-positive contact count")
        if not np.all(np.isfinite(np.asarray(graph.weight))):
            errors.append("non-finite dynamic weight")
    if len(np.unique(np.asarray(graph.body_id))) != graph.num_nodes:
        errors.append("body IDs are not unique")
    if verify_hashes:
        expected = graph.manifest.get("files", {})
        if not expected:
            warnings.append("manifest has no hashes")
        for name, digest in expected.items():
            path = graph.root / name
            if not path.exists():
                errors.append(f"missing manifest file: {name}")
            elif sha256_file(path) != digest:
                errors.append(f"hash mismatch: {name}")
    return {
        "status": "PASS" if not errors else "FAIL",
        "root": str(Path(root)),
        "num_nodes": graph.num_nodes,
        "num_edges": graph.num_edges,
        "contacts": float(np.asarray(graph.count, dtype=np.float64).sum()),
        "self_edges": int(np.count_nonzero(np.asarray(graph.src) == np.asarray(graph.dst))),
        "zero_dynamic_edges": int(np.count_nonzero(np.asarray(graph.weight) == 0)),
        "errors": errors,
        "warnings": warnings,
    }


def find_edges_between_groups(
    graph: GraphData,
    pre_nodes: np.ndarray,
    post_nodes: np.ndarray,
    *,
    chunk_size: int = 2_000_000,
) -> np.ndarray:
    pre_mask = np.zeros(graph.num_nodes, dtype=bool)
    post_mask = np.zeros(graph.num_nodes, dtype=bool)
    pre_mask[np.asarray(pre_nodes, dtype=np.int64)] = True
    post_mask[np.asarray(post_nodes, dtype=np.int64)] = True
    parts: list[np.ndarray] = []
    for start, stop in graph.edge_chunks(chunk_size):
        keep = pre_mask[np.asarray(graph.src[start:stop])] & post_mask[np.asarray(graph.dst[start:stop])]
        if np.any(keep):
            parts.append(np.flatnonzero(keep).astype(np.int64) + start)
    return np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)


def _duplicate_fraction(src: np.ndarray, dst: np.ndarray, num_nodes: int) -> float:
    if len(src) == 0:
        return 0.0
    codes = np.asarray(src, dtype=np.uint64) * np.uint64(num_nodes) + np.asarray(dst, dtype=np.uint64)
    return float(1.0 - len(np.unique(codes)) / len(codes))


def _truncated_distances(
    src: np.ndarray,
    dst: np.ndarray,
    seeds: np.ndarray,
    num_nodes: int,
    max_hops: int,
    *,
    reverse: bool = False,
) -> np.ndarray:
    distance = np.full(num_nodes, max_hops + 1, dtype=np.int8)
    distance[seeds] = 0
    frontier = np.zeros(num_nodes, dtype=bool)
    frontier[seeds] = True
    for hop in range(1, max_hops + 1):
        edge_mask = frontier[dst] if reverse else frontier[src]
        reached = np.unique(src[edge_mask] if reverse else dst[edge_mask])
        reached = reached[distance[reached] == max_hops + 1]
        if not len(reached):
            break
        distance[reached] = hop
        frontier.fill(False)
        frontier[reached] = True
    return distance


def _pathway_codes(
    nodes: pd.DataFrame,
    src: np.ndarray,
    dst: np.ndarray,
    *,
    mode: str,
    max_hops: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    ordered = nodes.sort_values("node_index").reset_index(drop=True)
    orn = ordered["class"].fillna("").astype(str).str.casefold().eq("olfactory").to_numpy()
    mbon = (
        ordered["class"].fillna("").astype(str).str.contains("MBON", case=False, regex=False)
        | ordered["type"].fillna("").astype(str).str.startswith("MBON")
    ).to_numpy()
    if not orn.any() or not mbon.any():
        raise ValueError("Pathway controls require annotated olfactory and MBON nodes")
    forward = _truncated_distances(
        src, dst, np.flatnonzero(orn), len(ordered), max_hops
    )
    reverse = _truncated_distances(
        src, dst, np.flatnonzero(mbon), len(ordered), max_hops, reverse=True
    )
    path_label = np.char.add(
        np.char.add(forward.astype(str), "|"), reverse.astype(str)
    )
    if mode == "path_degree_configuration":
        labels = path_label
    elif mode == "path_module_configuration":
        class_name = ordered["class"].fillna("").astype(str).to_numpy()
        superclass = ordered["superclass"].fillna("<missing>").astype(str).to_numpy()
        biological = np.where(class_name != "", class_name, superclass)
        labels = np.char.add(np.char.add(biological.astype(str), "|"), path_label)
    else:
        raise ValueError(f"Unknown pathway mode: {mode}")
    codes, names = pd.factorize(labels, sort=True)
    details = {
        "pathway_output": "MBON",
        "pathway_max_hops": max_hops,
        "pathway_strata": len(names),
        "orn_count": int(orn.sum()),
        "output_count": int(mbon.sum()),
        "forward_distance_histogram": np.bincount(
            forward, minlength=max_hops + 2
        ).tolist(),
        "reverse_distance_histogram": np.bincount(
            reverse, minlength=max_hops + 2
        ).tolist(),
    }
    return codes.astype(np.int64), details


def create_graph_variant(
    source_dir: str | Path,
    output_dir: str | Path,
    method: str,
    seed: int,
    *,
    module_column: str = "superclass",
    chunk_size: int = 2_000_000,
    pathway_max_hops: int = 4,
) -> dict[str, Any]:
    """Create scalable whole-graph nulls.

    degree_configuration permutes destination stubs. It exactly preserves row-level
    in/out degree in the directed multigraph, but may introduce parallel edges and
    autapses; their fractions are recorded rather than silently removed.
    """
    source = GraphData.load(source_dir, mmap=False)
    output = ensure_empty_dir(output_dir)
    rng = np.random.default_rng(seed)
    src = np.asarray(source.src, dtype=np.int32).copy()
    dst = np.asarray(source.dst, dtype=np.int32).copy()
    count = np.asarray(source.count, dtype=np.float32).copy()
    node_sign = np.asarray(source.node_sign, dtype=np.float32).copy()
    details: dict[str, Any] = {}

    if method == "degree_configuration":
        rng.shuffle(dst)
        details["degree_semantics"] = "exact directed multigraph in/out degree preservation"
    elif method == "weight_shuffle":
        rng.shuffle(count)
    elif method == "module_configuration":
        nodes = source.nodes().sort_values("node_index")
        if module_column not in nodes.columns:
            raise KeyError(f"Missing module column {module_column!r}")
        codes, labels = pd.factorize(nodes[module_column].fillna("<missing>").astype(str), sort=True)
        block = codes[src].astype(np.int64) * (int(codes.max()) + 1) + codes[dst]
        order = np.argsort(block, kind="stable")
        boundaries = np.flatnonzero(np.diff(block[order])) + 1
        for indices in np.split(order, boundaries):
            shuffled = dst[indices].copy()
            rng.shuffle(shuffled)
            dst[indices] = shuffled
        details.update(module_column=module_column, module_count=len(labels))
    elif method in {"path_degree_configuration", "path_module_configuration"}:
        codes, path_details = _pathway_codes(
            source.nodes(), src, dst, mode=method, max_hops=pathway_max_hops
        )
        block = codes[src] * (int(codes.max()) + 1) + codes[dst]
        order = np.argsort(block, kind="stable")
        boundaries = np.flatnonzero(np.diff(block[order])) + 1
        for indices in np.split(order, boundaries):
            shuffled = dst[indices].copy()
            rng.shuffle(shuffled)
            dst[indices] = shuffled
        details.update(
            **path_details,
            degree_semantics="exact in/out degree preservation",
            block_semantics="exact edge counts between pathway strata",
        )
    elif method == "erdos_renyi":
        src = rng.integers(0, source.num_nodes, size=source.num_edges, dtype=np.int32)
        dst = rng.integers(0, source.num_nodes, size=source.num_edges, dtype=np.int32)
        rng.shuffle(count)
    else:
        raise ValueError(f"Unknown graph variant method: {method}")

    shutil.copy2(source.root / "body_id.npy", output / "body_id.npy")
    shutil.copy2(source.root / "nodes.parquet", output / "nodes.parquet")
    np.save(output / "node_sign.npy", node_sign)
    np.save(output / "src.npy", src)
    np.save(output / "dst.npy", dst)
    np.save(output / "count.npy", count)
    transform = str(source.manifest.get("weight_transform", "log1p"))
    gain = float(source.manifest.get("recurrent_gain", 1.0))
    normalization = build_normalized_weights(
        src, dst, count, node_sign, output / "weight.npy",
        num_nodes=source.num_nodes, transform=transform, recurrent_gain=gain,
        chunk_size=chunk_size,
    )
    manifest: dict[str, Any] = {
        "artifact_version": 1,
        "kind": "graph_variant",
        "method": method,
        "seed": seed,
        "num_nodes": source.num_nodes,
        "num_edges": source.num_edges,
        "parent_graph": str(Path(source_dir)),
        "parent_files": source.manifest.get("files", {}),
        "weight_transform": transform,
        "recurrent_gain": gain,
        "parallel_edge_fraction": _duplicate_fraction(src, dst, source.num_nodes),
        "self_edge_fraction": float(np.mean(src == dst)),
        "normalization": normalization,
        "details": details,
    }
    manifest["files"] = graph_hashes(output)
    write_json(output / "manifest.json", manifest)
    return manifest
