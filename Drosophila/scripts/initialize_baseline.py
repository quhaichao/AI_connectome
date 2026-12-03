"""Paper dependency extracted from the original analysis; see provenance/code_extraction.json."""
import copy,json
from pathlib import Path
import numpy as np
import calibrate_initialization as calibration
from malecns_experiments.graph import GraphData
from malecns_experiments.io import sha256_file


def run(seed, *, name=None, prepare_only=False):
    assert isinstance(seed, int) and seed > 0
    name = name or f"odor-identity-activity-calibrated-mbon-adamw-seed{seed}"
    out = Path("reports") / name
    root = Path("runs") / name
    initial = Path("data/processed") / f"{name}-uncalibrated"
    assert not out.exists() and not initial.exists() and not root.exists()
    source = GraphData.load("data/processed/malecns-v1-signed")
    three = np.load("data/initialization/three.npy")
    added = np.load("data/initialization/added_edges.npy")
    ids = np.union1d(three, added)
    fanin = np.bincount(source.dst[source.weight != 0], minlength=source.num_nodes)
    w = np.array(source.weight)
    for selected, rng_seed in [(three, 314158 + seed), (added, 271827 + seed)]:
        w[selected] = (
            np.random.default_rng(rng_seed).standard_normal(len(selected))
            * 0.01
            / np.sqrt(fanin[source.dst[selected]])
        )
    assert len(ids) == 103823 and np.array_equal(w == 0, source.weight == 0)
    outside = np.ones(source.num_edges, bool)
    outside[ids] = False
    np.testing.assert_array_equal(w[outside], source.weight[outside])
    initial.mkdir()
    for fn in ["body_id.npy", "node_sign.npy", "src.npy", "dst.npy", "count.npy", "nodes.parquet"]:
        (initial / fn).symlink_to(Path("../malecns-v1-signed") / fn)
    np.save(initial / "weight.npy", w)
    manifest = copy.deepcopy(source.manifest)
    manifest["files"]["weight.npy"] = sha256_file(initial / "weight.npy")
    manifest["kind"] = "independent_all_effective_mbon_inputs_and_pn_kc_random_initialization"
    (initial / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    calibration.NAME, calibration.OUT, calibration.ROOT = name, out, root
    calibration.CFG = Path("configs") / f"{name}.yaml"
    calibration.RUN = root / f"activity-calibrated-AdamW-seed{seed}"
    calibration.prepare(seed=seed, calibration_seed=20261021 + seed, initial_graph_dir=initial)
    return calibration.CFG
