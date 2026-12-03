"""Paper dependency extracted from the original analysis; see provenance/code_extraction.json."""
import fcntl,json,os,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch,yaml
import initialize_baseline as initialization
from extend_calibrated_mbon_training import checkpoint_state
from malecns_experiments.connectome_analysis import probe_model,run_protocol
from malecns_experiments.io import sha256_file,write_json
from malecns_experiments.task import OlfactoryConditioningTask
BATCH='fc-ramp20-replication20-20261031'
REPORT=Path('reports')/BATCH
SNAPSHOTS=sorted({*range(0,1001,10),*range(0,31,2),750})
INDEPENDENT=(0,10,20,50,100,300,500,750,1000)
def edge_lr(variant,step):
    assert variant=='baseline'
    return .006


def prepare(seed):
    REPORT.mkdir(parents=True,exist_ok=True)
    name = f'{BATCH}-init-seed{seed}'
    cfg_path = Path('configs') / f'{name}.yaml'
    ready = REPORT / f'initialization_seed{seed}.json'
    with (REPORT / f'initialization_seed{seed}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not cfg_path.exists():
            initialization.run(seed, name=name, prepare_only=True)
        cfg = yaml.safe_load(cfg_path.read_text())
        base = yaml.safe_load((cfg_path.parent / cfg['base_config']).read_text())
        info = dict(seed=seed, config=str(cfg_path), config_sha256=sha256_file(cfg_path),
                    graph=base['graph_dir'], graph_sha256=sha256_file(Path(base['graph_dir']) / 'weight.npy'),
                    report=str(Path('reports') / name))
        write_json(ready, info)
        return cfg_path, info

def run_one(seed, variant, *, steps=1000, resume_from=None, suffix=''):
    source, info = prepare(seed)
    name = f'{BATCH}-{variant}-seed{seed}{suffix}'
    cfg_path = Path('configs') / f'{name}.yaml'
    cfg = yaml.safe_load(source.read_text())
    snapshots = sorted({s for s in SNAPSHOTS if s <= steps} | {steps}
                       | set(range(1010, steps + 1, 10)))
    cfg.update(output_root=str(Path('runs') / name), steps=steps, snapshot_steps=snapshots)
    cfg['conditions'][0]['name'] = variant
    cfg['replication_intervention'] = variant
    if cfg_path.exists():
        assert yaml.safe_load(cfg_path.read_text()) == cfg
    else:
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    run = Path(cfg['output_root']) / f'{variant}-seed{seed}'
    status_path = REPORT / f'{variant}_seed{seed}{suffix}.json'
    if run.exists():
        raise FileExistsError(f'Existing run: {run}; use --resume-from and a fresh --suffix')
    start_step = 0
    if resume_from:
        cp = torch.load(resume_from, map_location='cpu', weights_only=False)
        start_step = int(cp['step'])
        assert cp['replication']['seed'] == seed and cp['replication']['variant'] == variant
        assert cp['replication']['graph_sha256'] == info['graph_sha256']
    base = yaml.safe_load((cfg_path.parent / cfg['base_config']).read_text())
    tc = dict(base['task'])
    tc.update(cfg.get('task', {}))
    tc.update(cfg['conditions'][0].get('task', {}))
    tc.update(cfg['conditions'][0].get('probe_task', {}))
    tc['reversal_step'] = None
    state = {'step': None}
    records = []
    expected_ids = np.load(Path(info['report']) / 'plastic_edges.npy')
    provenance = dict(seed=seed, variant=variant, graph_sha256=info['graph_sha256'],
                      config=str(cfg_path), config_sha256=sha256_file(cfg_path))

    def observer(*, model, step, out, optimizer, train_task):
        first = state['step'] is None
        state['step'] = step
        if first:
            np.testing.assert_array_equal(model.plastic_edge_indices.cpu().numpy(), expected_ids)
            assert len(expected_ids) == 103823
            assert len(optimizer.param_groups) == 2
            assert optimizer.param_groups[1]['params'][0] is model.edge_delta
            def before_update(opt, args, kwargs):
                t = state['step']
                opt.param_groups[1]['lr'] = edge_lr(variant, t)
                assert opt.param_groups[0]['lr'] == .0003
                assert model.edge_delta.grad is not None
                assert bool(torch.isfinite(model.edge_delta.grad).all())
                records.append(dict(step=t, edge_lr=opt.param_groups[1]['lr'],
                                    readout_lr=opt.param_groups[0]['lr']))
            optimizer.register_step_pre_hook(before_update)
        if step in cfg['snapshot_steps']:
            assert all(bool(torch.isfinite(p).all()) for p in model.parameters())
            ids = model.plastic_edge_indices
            weights = model.base_weight[ids] * model.edge_delta.clamp(-3, 3).exp()
            np.savez_compressed(out / f'all_three_weights_step_{step:08d}.npz',
                                indices=ids.cpu().numpy(), weights=weights.detach().cpu().numpy(),
                                readout_weight=model.readout.weight.detach().cpu().numpy(),
                                readout_bias=model.readout.bias.detach().cpu().numpy())
            pd.DataFrame(records, columns=['step', 'edge_lr', 'readout_lr']).to_csv(
                out / 'update_intervention_log.csv', index=False)
        if first or step % 50 == 0 or step == 20 or step == steps:
            cp = checkpoint_state(model, optimizer, train_task, step)
            cp.update(readout_center=model.readout_center.detach().cpu().clone(),
                      readout_scale=model.readout_scale.detach().cpu().clone(), replication=provenance)
            temporary = out / 'latest_checkpoint.tmp'
            torch.save(cp, temporary)
            temporary.replace(out / 'latest_checkpoint.pt')
        if step in INDEPENDENT or step == steps:
            rng = train_task.generator.get_state().clone()
            task = OlfactoryConditioningTask(tc, train_task.num_orn, 200 + seed)
            assert torch.equal(task.patterns, train_task.patterns)
            measured = probe_model(model, task, model.group_mbon.cpu().numpy(),
                                   repeats=128, batch_size=32, seed=92000 + seed, window=(6, 14))
            assert np.isfinite(measured['loss'])
            np.savez_compressed(out / f'independent_step_{step:08d}.npz', **measured)
            assert torch.equal(rng, train_task.generator.get_state())
        if step in cfg['snapshot_steps']:
            status = dict(status='RUNNING', seed=seed, variant=variant, updates_completed=step,
                          target_updates=steps, run=str(run), pid=os.getpid(),
                          next_edge_lr=edge_lr(variant, step), updated_unix=time.time())
            write_json(status_path, status)
            print(json.dumps(status), flush=True)

    write_json(status_path, dict(status='INITIALIZING', seed=seed, variant=variant,
                                run=str(run), pid=os.getpid()))
    result = run_protocol(cfg_path, step_observer=observer, resume_from=resume_from)
    cp = torch.load(run / 'training_checkpoint.pt', map_location='cpu', weights_only=False)
    assert cp['step'] == steps and len(cp['optimizer']['state']) == 3
    cp['replication'] = provenance
    torch.save(cp, run / 'training_checkpoint.tmp')
    (run / 'training_checkpoint.tmp').replace(run / 'training_checkpoint.pt')
    learning, updates = pd.read_csv(run / 'learning.csv'), pd.read_csv(run / 'updates.csv')
    assert np.isfinite(learning[['loss', 'accuracy']]).all().all()
    assert np.isfinite(updates[['loss', 'edge_gradient_rms']]).all().all()
    assert len(updates) == steps - start_step
    write_json(run / 'replication_complete.json', dict(provenance=provenance, result=result))
    write_json(status_path, dict(status='COMPLETED', seed=seed, variant=variant,
                                updates_completed=steps, run=str(run), updated_unix=time.time()))

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description='Train a fresh baseline run; archived runs are never overwritten.')
 p.add_argument('--seed',type=int,default=5)
 p.add_argument('--steps',type=int,default=1000)
 p.add_argument('--suffix',default='-reproduction')
 p.add_argument('--resume-from')
 a=p.parse_args()
 run_one(a.seed,'baseline',steps=a.steps,suffix=a.suffix,resume_from=a.resume_from)
