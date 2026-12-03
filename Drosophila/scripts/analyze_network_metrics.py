"""Recompute the complete metric family needed for Fig4 p-r and its original FDR."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import analyze_figure4_network_importance as original
ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scope',choices=['both','olfactory','wholebrain'],default='both')
    a=p.parse_args()
    out=ROOT/'reproduced/network_metrics';out.mkdir(parents=True,exist_ok=True);original.OUT=out
    original.self_check()
    meta=pd.read_csv(ROOT/'data/annotations/graph_node_metadata.csv').sort_values('node_index').reset_index(drop=True)
    np.testing.assert_array_equal(meta.node_index,np.arange(len(meta)))
    ids=pd.read_csv(ROOT/'results/cell_membership/individual_neuron_ranking20.csv').node_index.sort_values().to_numpy()
    graph=ROOT/'data/processed/malecns-v1-signed'
    src,dst,count=[np.load(graph/(k+'.npy'),mmap_mode='r') for k in ['src','dst','count']]
    active=np.load(ROOT/'data/processed/fc-ramp20-replication20-20261031-init-seed5/weight.npy',mmap_mode='r')!=0
    for scope in ['olfactory','wholebrain'] if a.scope=='both' else [a.scope]:
        original.compute_scope(meta,src[active],dst[active],count[active],ids,scope)
        actual=pd.read_csv(out/(scope+'_importance97.csv')).set_index('node_index')
        expected=pd.read_csv(ROOT/'results/network_metrics'/ (scope+'_importance97.csv')).set_index('node_index')
        for key in ['in_degree','out_degree','harmonic_in','harmonic_out','lesion_orn','lesion_uniform']:
            np.testing.assert_allclose(actual[key],expected.loc[actual.index,key],rtol=1e-10,atol=1e-12)
    if all((out/(s+'_importance97.csv')).exists() for s in ['wholebrain','olfactory']):
        data=pd.concat([pd.read_csv(out/(s+'_importance97.csv')) for s in ['wholebrain','olfactory']],ignore_index=True)
        ranks=pd.read_csv(ROOT/'results/cell_membership/individual_neuron_ranking20.csv')
        data=data.merge(ranks[['node_index','somaSide','net_selections','early_seeds','late_seeds']],on='node_index',validate='many_to_one')
        data.to_csv(out/'network_importance_all_cells.csv',index=False)
    print('PASS requested graph metrics reproduced',flush=True)
if __name__=='__main__':main()
