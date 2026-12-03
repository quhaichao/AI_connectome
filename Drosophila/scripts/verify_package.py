"""Check package integrity, internal symlinks, panel cohorts and key numeric invariants."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda:f.read(8*1024*1024),b''):h.update(data)
    return h.hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--full',action='store_true',help='SHA256 every archived/project file, excluding environment and regenerated outputs');a=p.parse_args()
    links=[]
    for folder in ['data','runs','results','configs','scripts','src','reports']:
        for path in (ROOT/folder).rglob('*'):
            if path.is_symlink():
                assert path.exists() and path.resolve().is_relative_to(ROOT),(path,path.resolve());links.append(str(path.relative_to(ROOT)))
    for folder in ['scripts','src','configs']:
        for path in (ROOT/folder).rglob('*'):
            if path.suffix in ['.py','.yaml']:
                text=path.read_text();assert ('/'+'malecns'+'-biolearning/') not in text and ('/'+'AI_'+'connectom/') not in text,path
                if path.suffix=='.py':compile(text,str(path),'exec')
    import yaml
    def check_paths(obj,config):
        if isinstance(obj,dict):
            for key,value in obj.items():
                if key in ['graph_dir','cell_groups','plastic_edge_indices_file','odor_patterns_file'] and isinstance(value,str):
                    assert (ROOT/value).exists(),(config,key,value)
                elif key=='base_config' and isinstance(value,str):
                    assert (config.parent/value).exists(),(config,key,value)
                check_paths(value,config)
        elif isinstance(obj,list):
            for value in obj:check_paths(value,config)
    for config in (ROOT/'configs').glob('*.yaml'):check_paths(yaml.safe_load(config.read_text()),config)
    baseline=[]
    for seed in range(5,25):
        run=ROOT/f'runs/fc-ramp20-replication20-20261031-baseline-seed{seed}/baseline-seed{seed}'
        m=json.loads((run/'manifest.json').read_text());assert m['status']=='COMPLETED' and len(m['steps'])==113 and m['steps'][-1]==1000
        assert len(list(run.glob('connectome_step_*.npz')))==113
        assert len(list(run.glob('all_three_weights_step_*.npz')))==113
        assert len(list(run.glob('independent_step_*.npz')))==9
        for t in m['steps']:assert (run/f'connectome_step_{t:08d}.npz').is_file()
        g=pd.read_csv(ROOT/f'results/early_late/baseline/seed{seed}/neuron_groups.csv');assert g.group.eq('early').sum()==g.group.eq('late').sum()==15
        baseline.append(seed)
    dense=ROOT/'runs/fc-ramp20-replication20-20261031-baseline-seed5-dense350/baseline-seed5'
    m=json.loads((dense/'manifest.json').read_text());np.testing.assert_array_equal(m['steps'],np.arange(351))
    cells=pd.read_csv(ROOT/'results/figure4_structure/selected_cells.csv');assert cells.group.value_counts().loc[['early','late']].tolist()==[20,20]
    with np.load(ROOT/'results/figure3/heatmap_source.npz') as z:
        assert z['normalized_fc'].shape==(351,800) and z['normalized_is'].shape==(351,800)
    timing=pd.read_csv(ROOT/'results/figure3/joint_timing.csv');assert len(timing)==558 and timing.delay.median()==172
    assert len(list((ROOT/'data/mbon-morphology-v1/swc').glob('*.swc')))==97
    checked=0
    if a.full:
        manifest=json.loads((ROOT/'provenance/checksums.json').read_text())
        for name,expected in manifest.items():
            path=ROOT/name;assert path.is_file(),name;assert digest(path)==expected,name;checked+=1
    result={'status':'PASS','seeds':baseline,'baseline_snapshots_per_seed':113,'dense_seed5_snapshots':351,'structure_groups':[20,20],'swc_neurons':97,'external_symlinks':0,'internal_symlinks':len(links),'full_checksums_checked':checked,'source_read_guard_enabled':__import__('os').environ.get('MALECNS_FORBID_SOURCE')=='1'}
    out=ROOT/'reproduced/validation';out.mkdir(parents=True,exist_ok=True);(out/'package_verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
