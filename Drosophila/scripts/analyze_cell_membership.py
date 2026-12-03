"""Count individual-cell selections across the 20 seeds, without anatomical regrouping."""
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]

def main():
    rows=[]
    for seed in range(5,25):
        g=pd.read_csv(ROOT/f'results/early_late/baseline/seed{seed}/neuron_groups.csv')
        assert g.group.eq('early').sum()==g.group.eq('late').sum()==15
        g['seed']=seed;rows.append(g)
    long=pd.concat(rows,ignore_index=True)
    expected=pd.read_csv(ROOT/'results/cell_membership/individual_neuron_ranking20.csv')
    d=expected[['node_index','bodyId','type','somaSide']].copy().set_index('node_index')
    for group in ['early','late']:
        d[group+'_seeds']=long.group.eq(group).groupby(long.node_index).sum().reindex(d.index,fill_value=0).astype(int)
    d['net_selections']=d.early_seeds-d.late_seeds
    assert d.early_seeds.sum()==d.late_seeds.sum()==300
    for key in ['early_seeds','late_seeds','net_selections']:
        np.testing.assert_array_equal(d[key],expected.set_index('node_index').loc[d.index,key])
    out=ROOT/'reproduced/cell_membership';out.mkdir(parents=True,exist_ok=True)
    d.reset_index().sort_values(['net_selections','early_seeds','node_index'],ascending=[False,False,True]).to_csv(out/'individual_neuron_ranking20.csv',index=False)
    long.to_csv(out/'individual_neuron_by_seed20.csv',index=False)
    print('PASS: all 97 neuron selection counts reproduced directly from 20 seed groups')
if __name__=='__main__':main()
