"""Replay baseline seed 5 to 350 updates, measuring every update without interpolation."""
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
import yaml

from extend_calibrated_mbon_training import checkpoint_state
from malecns_experiments.connectome_analysis import run_protocol, upper
from malecns_experiments.io import sha256_file

BATCH = 'fc-ramp20-replication20-20261031'
OLD = Path('runs') / f'{BATCH}-baseline-seed5/baseline-seed5'
ROOT = Path('runs') / f'{BATCH}-baseline-seed5-dense350'
RUN = ROOT / 'baseline-seed5'
CFG = Path('configs') / f'{BATCH}-baseline-seed5-dense350.yaml'
REPORT = Path('reproduced') / 'dense_replay_validation'


def main():
    REPORT.mkdir(exist_ok=True, parents=True)
    original = yaml.safe_load((Path('configs') / f'{BATCH}-baseline-seed5.yaml').read_text())
    cfg = dict(original, steps=350, snapshot_steps=list(range(351)), output_root=str(ROOT))
    assert {k:v for k,v in cfg.items() if k not in ['steps', 'snapshot_steps', 'output_root']} == {
        k:v for k,v in original.items() if k not in ['steps', 'snapshot_steps', 'output_root']}
    if CFG.exists():
        assert yaml.safe_load(CFG.read_text()) == cfg
    else:
        CFG.write_text(yaml.safe_dump(cfg, sort_keys=False))
    old_steps = [t for t in original['snapshot_steps'] if t <= 350]
    if not (RUN / 'manifest.json').exists():
        assert not ROOT.exists(), 'Partial replay retained; inspect before restarting.'
        started = time.monotonic()

        def observer(*, model, step, out, optimizer, train_task):
            if step in old_steps:
                ids = model.plastic_edge_indices
                weights = model.base_weight[ids] * model.edge_delta.clamp(-3, 3).exp()
                np.savez_compressed(out / f'all_three_weights_step_{step:08d}.npz',
                    indices=ids.cpu().numpy(), weights=weights.detach().cpu().numpy(),
                    readout_weight=model.readout.weight.detach().cpu().numpy(),
                    readout_bias=model.readout.bias.detach().cpu().numpy())
            if step % 50 == 0:
                cp = checkpoint_state(model, optimizer, train_task, step)
                cp.update(readout_center=model.readout_center.detach().cpu().clone(),
                          readout_scale=model.readout_scale.detach().cpu().clone())
                torch.save(cp, out / 'dense_latest_checkpoint.tmp')
                (out / 'dense_latest_checkpoint.tmp').replace(out / 'dense_latest_checkpoint.pt')
            if step % 10 == 0:
                status = dict(status='RUNNING', step=step, target=350,
                              elapsed_seconds=round(time.monotonic()-started, 1))
                (REPORT / 'progress.json').write_text(json.dumps(status, indent=2)+'\n')
                print(json.dumps(status), flush=True)

        run_protocol(CFG, step_observer=observer)
    manifest = json.loads((RUN / 'manifest.json').read_text())
    assert manifest['status'] == 'COMPLETED' and manifest['steps'] == list(range(351))
    comparisons = []
    for step in old_steps:
        row = dict(step=step)
        for prefix, keys in [('all_three_weights', ['indices', 'weights', 'readout_weight', 'readout_bias']),
                             ('connectome', ['signal_fc', 'all_is', 'activity'])]:
            name = f'{prefix}_step_{step:08d}.npz'
            with np.load(OLD / name) as a, np.load(RUN / name) as b:
                for key in keys:
                    assert np.array_equal(np.isnan(a[key]), np.isnan(b[key]))
                    if key == 'indices' or (step == 0 and prefix == 'all_three_weights'):
                        np.testing.assert_array_equal(a[key], b[key])
                    difference = np.abs(a[key]-b[key])
                    row[key+'_max_abs'] = float(np.nanmax(difference))
                    row[key+'_mean_abs'] = float(np.nanmean(difference))
                    row[key+'_relative_l1'] = float(np.nansum(difference)/max(np.nansum(np.abs(a[key])), 1e-30))
        comparisons.append(row)
        pd.DataFrame(comparisons).to_csv(REPORT / 'original_checkpoint_comparison.csv', index=False)
        assert row['signal_fc_mean_abs'] < .005 and row['all_is_mean_abs'] < .005
        assert row['weights_relative_l1'] < .005
    with np.load(Path('results/figure3/heatmap_source.npz')) as source:
        pair_ids = source['pair_indices']
        selected = pair_ids  # Final archived heatmap already contains the retained 800 pairs.
    for step in range(351):
        with np.load(RUN / f'connectome_step_{step:08d}.npz') as z:
            for key in ['signal_fc', 'all_is']:
                assert np.isfinite(upper(z[key])[selected]).all()
    validation = dict(status='PASS', seed=5, condition='baseline', updates=350,
        actual_measurements=351, sampling_interval=1, interpolation=False,
        original_initial_weights_and_readout_exactly_equal=True,
        original_checkpoints_compared=len(old_steps),
        max_fc_mean_abs_difference=max(r['signal_fc_mean_abs'] for r in comparisons),
        max_is_mean_abs_difference=max(r['all_is_mean_abs'] for r in comparisons),
        max_weights_relative_l1_difference=max(r['weights_relative_l1'] for r in comparisons),
        config=str(CFG), config_sha256=sha256_file(CFG), original_run=str(OLD), dense_run=str(RUN),
        note='Same seed and training settings; sparse CUDA reductions may introduce roundoff on replay.')
    (REPORT / 'validation.json').write_text(json.dumps(validation, indent=2)+'\n')
    if not (RUN / 'dense_sampling_validation.json').exists():
        (RUN / 'dense_sampling_validation.json').write_text(json.dumps(validation, indent=2)+'\n')
    (REPORT / 'progress.json').write_text(json.dumps(dict(status='COMPLETED', step=350, target=350), indent=2)+'\n')
    print(json.dumps(validation, indent=2), flush=True)


if __name__ == '__main__':
    main()
