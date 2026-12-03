"""Recompute Fig3 from seed5 ordinary and dense raw snapshots, preserving selection."""
import json,shutil
from pathlib import Path
import numpy as np
import pandas as pd
import plot_figure3_baseline_seed5 as base
from plot_figure3 import render
ROOT=Path(__file__).resolve().parents[1]

def main():
    out=ROOT/'reproduced/figure3';out.mkdir(parents=True,exist_ok=True)
    base.OUT=out;base.prepare()
    with np.load(out/'heatmap_source.npz') as z:
        columns=z['order'][:800];ids=z['pair_indices'][columns]
        exported={'steps':np.arange(351),'pair_indices':ids,'source_column_indices':columns,'original_display_rows':np.arange(800),'original_fc_max_positive_slope_step':z['fc_max_positive_slope_step'][columns]}
    dense=ROOT/'runs/fc-ramp20-replication20-20261031-baseline-seed5-dense350/baseline-seed5'
    steps=exported['steps'];edges=np.r_[0,(steps[1:]+steps[:-1])/2,350]
    kernel=sum(np.exp(-.5*((steps[:,None]-c[None,:])/20)**2) for c in [steps,-steps,700-steps]);w=kernel*np.diff(edges)[None,:];w/=w.sum(1,keepdims=True);exported['smoothing_weights']=w
    for metric,key in [('fc','signal_fc'),('is','all_is')]:
        raw=[]
        for t in steps:
            with np.load(dense/f'connectome_step_{t:08d}.npz') as z:raw.append(base.upper(z[key])[ids])
        raw=np.asarray(raw);smooth=w@raw;lo,hi=np.quantile(smooth,[.05,.95],axis=0)
        exported.update({'raw_'+metric:raw,'smooth_'+metric:smooth,'normalized_'+metric:np.clip((smooth-lo)/(hi-lo),0,1),'normalization_p05_'+metric:lo,'normalization_p95_'+metric:hi})
    slope=np.diff(exported['smooth_fc'],axis=0);rise=steps[slope.argmax(0)+1].astype(float)
    assert (slope.max(0)>0).all();exported['fc_max_positive_slope_step']=rise;exported['order']=np.lexsort((ids,rise))
    with np.load(ROOT/'results/figure3/heatmap_source.npz') as expected:
        for key,value in exported.items():np.testing.assert_allclose(value,expected[key],rtol=1e-11,atol=1e-12)
    np.savez_compressed(out/'heatmap_source.npz',**exported)
    rows=pd.read_csv(out/'heatmap_rows.csv').iloc[:800].copy().rename(columns={'display_row':'original_display_row','display_fc_max_slope_step':'original_display_fc_max_slope_step'})
    rows['display_row']=np.argsort(exported['order']);rows['display_fc_max_slope_step']=rise;rows.sort_values('display_row').to_csv(out/'heatmap_rows.csv',index=False)
    delay=pd.read_csv(out/'joint_timing.csv').delay.to_numpy();edges=np.arange(np.floor(delay.min()/25)*25,np.ceil(delay.max()/25)*25+1,25);counts,_=np.histogram(delay,edges)
    pd.DataFrame({'bin_left':edges[:-1],'bin_right':edges[1:],'count':counts,'percent':100*counts/len(delay)}).to_csv(out/'histogram_source.csv',index=False)
    for name in ['training_source.csv','all_pair_timing.csv','joint_timing.csv','histogram_source.csv','heatmap_rows.csv']:
        pd.testing.assert_frame_equal(pd.read_csv(out/name),pd.read_csv(ROOT/'results/figure3'/name),check_dtype=False,atol=1e-10,rtol=1e-10)
    summary=json.loads((out/'analysis_summary.json').read_text());summary.update(heatmap_pairs=800,heatmap_display_step_max=350,heatmap_normalization_quantiles=[.05,.95]);(out/'analysis_summary.json').write_text(json.dumps(summary,indent=2))
    (out/'validation.json').write_text(json.dumps({'status':'PASS','raw_snapshot_numerical_reproduction':True,'every_exported_heatmap_array_checked':True,'training_and_timing_csvs_checked':True},indent=2))
    render(out,out)
    print('PASS Fig3 f-h reproduced from raw snapshots',flush=True)
if __name__=='__main__':main()
