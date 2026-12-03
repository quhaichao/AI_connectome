"""Paper dependency extracted from the original analysis; see provenance/code_extraction.json."""
import copy,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch,yaml
from malecns_experiments.graph import GraphData
from malecns_experiments.groups import resolve_groups
from malecns_experiments.io import sha256_file
from malecns_experiments.model import FullCNSRateNetwork
from malecns_experiments.task import OlfactoryConditioningTask
from malecns_experiments.training import _odor_group_ids
NAME='unset'
OUT=Path('reports/unset')
ROOT=Path('runs/unset')
CFG=Path('configs/unset.yaml')


def prepare(*, seed=1, calibration_seed=20261022, initial_graph_dir=None):
    assert not OUT.exists() and not ROOT.exists() and not CFG.exists()
    OUT.mkdir(parents=True)
    source = GraphData.load("data/processed/malecns-v1-signed")
    graph = GraphData.load(
        initial_graph_dir or "data/processed/odor-identity-all-mbon-inputs-adamw-seed1"
    )
    base = yaml.safe_load(Path("configs/initialization_base_template.yaml").read_text())
    groups = resolve_groups(graph.nodes(), base["cell_groups"], seed=1, graph=graph).indices
    groups["pn"] = graph.nodes().loc[lambda n: n["class"].eq("ALPN"), "node_index"].to_numpy()
    orn_types = _odor_group_ids(graph.nodes(), groups, base["model"], base["cell_groups"], 1)
    manifest = json.loads(Path("data/initialization/calibration_task.json").read_text())
    ids = np.load(Path("data/initialization/plastic_edges.npy"))
    model = (
        FullCNSRateNetwork(
            graph,
            groups,
            np.array([], dtype=np.int64),
            training_mode="readout",
            num_classes=16,
            recurrent_backend="sparse_fixed",
            train_readout=False,
            gradient_checkpointing=False,
            readout_pool="temporal_mean",
            readout_window=(6, 14),
        )
        .cuda()
        .eval()
    )
    # Independent calibration RNG; labels and odor identities are never accessed.
    task = OlfactoryConditioningTask(
        manifest["probe_task_config"], len(groups["orn"]), calibration_seed, orn_group_ids=orn_types
    )
    task.generator.manual_seed(calibration_seed)
    sums = np.zeros(graph.num_nodes)
    squares = np.zeros(graph.num_nodes)
    count = 0
    clock = 0
    original_drive = model.recurrent_drive

    def observe(state):
        nonlocal clock, count
        if 6 <= clock < 14:
            x = state.double()
            sums[:] += x.sum(0).cpu().numpy()
            squares[:] += (x * x).sum(0).cpu().numpy()
            count += len(state)
        clock += 1
        return original_drive(state)

    model.recurrent_drive = observe
    with torch.inference_mode():
        for _ in range(16):
            clock = 0
            batch = task.sample(32, "cuda", step=0, reinforced=False)
            model(batch.sensory, batch.dopamine, record_indices=model.group_mbon)
    mean, q = sums / count, squares / count
    assert count == 4096 and np.isfinite(q).all()
    np.savez_compressed(
        OUT / "source_calibration_moments.npz",
        mean=mean,
        second_moment=q,
        samples=512,
        state_observations=count,
        seed=calibration_seed,
    )
    del model
    torch.cuda.empty_cache()
    w = np.array(graph.weight)
    mbon_in = np.flatnonzero(
        np.isin(graph.dst, groups["mbon"])
        & (graph.weight != 0)
        & ~np.isin(graph.src, groups["mbon"])
    )
    source_label = np.full(graph.num_nodes, "other", dtype="U5")
    for k in ["pn", "kc"]:
        source_label[groups[k]] = k
    scales = {}
    for k in ["pn", "kc", "other"]:
        edge = mbon_in[source_label[graph.src[mbon_in]] == k]
        scales[k] = float(np.sqrt(q[graph.src[edge]].mean()))
        assert scales[k] > 0
    normalized_scale = np.array([scales[k] for k in source_label[graph.src[mbon_in]]])
    v = w[mbon_in].astype(float)
    mu = mean[graph.src[mbon_in]] / normalized_scale
    dst = graph.dst[mbon_in]
    dot = np.bincount(dst, weights=v * mu, minlength=graph.num_nodes)
    norm = np.bincount(dst, weights=mu * mu, minlength=graph.num_nodes)
    correction = np.divide(dot, norm, out=np.zeros_like(dot), where=norm > 0)
    # Project random coefficients off the mean-input direction in normalized source units.
    v -= correction[dst] * mu
    candidate = v / normalized_scale
    target = np.bincount(
        dst,
        weights=graph.weight[mbon_in].astype(float) ** 2 * q[graph.src[mbon_in]],
        minlength=graph.num_nodes,
    )
    actual = np.bincount(
        dst, weights=candidate * candidate * q[graph.src[mbon_in]], minlength=graph.num_nodes
    )
    gain = np.sqrt(np.divide(target, actual, out=np.ones_like(target), where=actual > 0))
    w[mbon_in] = candidate * gain[dst]
    outside = np.ones(graph.num_edges, bool)
    outside[ids] = False
    assert np.array_equal(w[outside], source.weight[outside])
    assert np.array_equal(w == 0, graph.weight == 0) and np.isfinite(w).all()
    remaining_dc = np.bincount(
        dst, weights=w[mbon_in].astype(float) * mean[graph.src[mbon_in]], minlength=graph.num_nodes
    )
    np.testing.assert_allclose(remaining_dc[groups["mbon"]], 0, atol=1e-12)
    newproxy = np.bincount(
        dst,
        weights=w[mbon_in].astype(float) ** 2 * q[graph.src[mbon_in]],
        minlength=graph.num_nodes,
    )
    np.testing.assert_allclose(
        newproxy[groups["mbon"]], target[groups["mbon"]], rtol=2e-7, atol=1e-25
    )
    kept = np.setdiff1d(ids, mbon_in)
    np.testing.assert_array_equal(w[kept], graph.weight[kept])
    dest = Path("data/processed") / NAME
    assert not dest.exists()
    dest.mkdir()
    for fn in ["body_id.npy", "node_sign.npy", "src.npy", "dst.npy", "count.npy", "nodes.parquet"]:
        (dest / fn).symlink_to(Path("../malecns-v1-signed") / fn)
    np.save(dest / "weight.npy", w)
    gm = copy.deepcopy(graph.manifest)
    gm["kind"] = "unlabeled_source_rms_and_mean_calibrated_mbon_initialization"
    gm["files"]["weight.npy"] = sha256_file(dest / "weight.npy")
    (dest / "manifest.json").write_text(json.dumps(gm, indent=2) + "\n")
    np.save(OUT / "plastic_edges.npy", ids)
    np.save(OUT / "added_edges.npy", np.load(Path("data/initialization/added_edges.npy")))
    base["graph_dir"] = str(dest)
    bp = Path("configs") / f"base_{NAME}.yaml"
    bp.write_text(yaml.safe_dump(base, sort_keys=False))
    cfg = yaml.safe_load(Path("configs/initialization_protocol_template.yaml").read_text())
    cfg.update(
        base_config=bp.name,
        output_root=str(ROOT),
        seeds=[seed],
        probe_seed=40000 + seed,
        calibration_seed=200 + seed,
    )
    cfg["conditions"][0].update(name="activity-calibrated-AdamW", base_config=bp.name)
    cfg["conditions"][0]["model"]["plastic_edge_indices_file"] = str(
        (OUT / "plastic_edges.npy").resolve()
    )
    CFG.write_text(yaml.safe_dump(cfg, sort_keys=False))
    rows = []
    for name, mask in [
        ("pn", source_label[graph.src[mbon_in]] == "pn"),
        ("kc", source_label[graph.src[mbon_in]] == "kc"),
        ("other", source_label[graph.src[mbon_in]] == "other"),
    ]:
        selected = mbon_in[mask]
        rows.append(
            {
                "source": name,
                "edges": len(selected),
                "source_rms": scales[name],
                "original_weight_rms": float(np.sqrt((graph.weight[selected] ** 2).mean())),
                "calibrated_weight_rms": float(np.sqrt((w[selected] ** 2).mean())),
                "initial_sign_changes": int(
                    (np.sign(w[selected]) != np.sign(graph.weight[selected])).sum()
                ),
            }
        )
    pd.DataFrame(rows).to_csv(OUT / "initialization.csv", index=False)
    design = {
        "config": str(CFG),
        "config_sha256": sha256_file(CFG),
        "graph": str(dest),
        "graph_weight_sha256": sha256_file(dest / "weight.npy"),
        "source_weight_sha256": sha256_file(source.root / "weight.npy"),
        "baseline_graph_weight_sha256": sha256_file(graph.root / "weight.npy"),
        "baseline_run": "saved calibration task template",
        "plastic_edges": len(ids),
        "added_edges": len(np.load(OUT / "added_edges.npy")),
        "calibration_seed": calibration_seed,
        "seed": seed,
        "calibration_trials": 512,
        "uses_labels": False,
        "uses_fc": False,
        "rule": "Nonrecursive MBON afferents: source-group RMS normalization (PN/KC/other), project random coefficients off normalized mean-input direction, rescale per target to preserve baseline diagonal E(input^2) proxy. One pass only; recurrent afferents and PN-KC unchanged.",
        "limits": "Data-dependent initialization, includes scale and mean calibration jointly; not an isolated scale-only intervention. Recurrent source activity can shift after initialization; diagonal variance proxy ignores cross-source covariance.",
        "optimization": f"Original AdamW readout.0003 edge-log.006, seed{seed}/1000steps, same task/noise; independent probe RNGs; random initial signs fixed by log updates.",
        "zero_support_preserved": True,
        "outside_scope_unchanged": True,
        "mean_residual_max": float(abs(remaining_dc[groups["mbon"]]).max()),
    }
    (OUT / "design.json").write_text(json.dumps(design, indent=2) + "\n")
    print(json.dumps(design, indent=2), flush=True)
    print(pd.DataFrame(rows).to_string(index=False), flush=True)
