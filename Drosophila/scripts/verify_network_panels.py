"""Recompute the three displayed structural metrics directly from the full topology."""
import gc,json
from pathlib import Path
import igraph as ig
import numpy as np
import pandas as pd
from scipy import sparse
import analyze_figure4_network_importance as original
ROOT=Path(__file__).resolve().parents[1]

def main():
    original.self_check()
    meta=pd.read_csv(ROOT/'data/annotations/graph_node_metadata.csv').sort_values('node_index').reset_index(drop=True)
    cells=pd.read_csv(ROOT/'results/figure4_structure/selected_cells.csv');ids=cells.node_index.to_numpy()
    graph=ROOT/'data/processed/malecns-v1-signed'
    src,dst,count=[np.load(graph/(k+'.npy'),mmap_mode='r') for k in ['src','dst','count']]
    active=np.load(ROOT/'data/processed/fc-ramp20-replication20-20261031-init-seed5/weight.npy',mmap_mode='r')!=0
    expected=pd.read_csv(ROOT/'results/network_metrics/network_importance_all_cells.csv')
    rows=[]
    for scope in ['olfactory','wholebrain']:
        vertices=np.flatnonzero(meta['class'].isin(original.CLASSES)|meta.type.eq('APL')) if scope=='olfactory' else np.arange(len(meta))
        lookup=np.full(len(meta),-1,int);lookup[vertices]=np.arange(len(vertices));local=lookup[ids]
        mask=active&(lookup[src]>=0)&(lookup[dst]>=0)
        s,t,c=lookup[src[mask]],lookup[dst[mask]],count[mask].astype(float)
        a=sparse.csr_matrix((c,(s,t)),shape=(len(vertices),len(vertices)))
        reference=expected[expected.scope.eq(scope)].set_index('node_index').loc[ids]
        if scope=='olfactory':
            g=ig.Graph(n=len(vertices),edges=np.column_stack([s,t]),directed=True)
            harmonic=np.array(g.harmonic_centrality(vertices=local.tolist(),mode='in',normalized=True))
            indegree=a.getnnz(0)[local]
            np.testing.assert_allclose(harmonic,reference.harmonic_in,rtol=1e-12,atol=1e-12);np.testing.assert_array_equal(indegree,reference.in_degree)
            del g
        else:
            orn=meta.iloc[vertices]['class'].eq('olfactory').to_numpy();mbon=meta.iloc[vertices]['class'].eq('MBON').to_numpy()
            loss,_=original.propagation_loss(a,local,orn,mbon)
            np.testing.assert_allclose(loss[:,1],reference.lesion_orn,rtol=1e-9,atol=1e-12)
        rows.append({'scope':scope,'nodes':len(vertices),'edges':int(a.nnz),'cells':len(ids),'status':'PASS'})
        print('PASS displayed metrics',scope,flush=True)
        del a,s,t,c;gc.collect()
    out=ROOT/'reproduced/validation';out.mkdir(parents=True,exist_ok=True);(out/'network_panels.json').write_text(json.dumps({'status':'PASS','full_graph_inputs_verified':True,'scopes':rows},indent=2))
if __name__=='__main__':main()
