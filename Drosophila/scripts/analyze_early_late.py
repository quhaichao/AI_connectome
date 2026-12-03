"""Recompute baseline pair groups and classifier-column masks from archived probes."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import analyze_replication20_early_late as original
from analyze_calibrated_modules import loss_stages
from refine_timing_heatmaps import trailing_average
from analyze_ramp20_modules_groups import group_sources,time_kernel
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reproduced/early_late'

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    original.OUT=OUT
    original.export_stimuli()
    effects=[]; bins=[]; checks=[]; settings=[]
    for seed in range(5,25):
        data=original.load_data(seed,'baseline')
        dest=OUT/'baseline'/f'seed{seed}';dest.mkdir(parents=True,exist_ok=True)
        cutoff=loss_stages(data,{'trailing_average':trailing_average})['T3']
        pairs,members,selection=group_sources(data,dest,cutoff)
        archived=ROOT/'results/early_late/baseline'/f'seed{seed}'
        for filename,frame in [('selected_pairs.csv',pairs),('neuron_groups.csv',members)]:
            pd.testing.assert_frame_equal(frame,pd.read_csv(archived/filename),check_dtype=False,atol=1e-10,rtol=1e-10)
        rows,bb,cc=original.evaluate(data,members,dest)
        effects.extend(rows);bins.extend(bb);checks.extend(cc);settings.append(selection)
        a,b=np.triu_indices(len(data['nodes']),1)
        w,_=time_kernel(data['steps']);smooth=w@data['matrices']['FC'][:,a,b]
        frame=pd.DataFrame({'step':data['steps']})
        for group in ['early','late']:
            ids=pairs.loc[pairs.timing_group.eq(group),'pair_index'].to_numpy(int)
            frame[group+'_mean_signed_fc']=smooth[:,ids].mean(1)
        frame.to_csv(dest/'group_trajectory_source.csv',index=False)
        if seed==5:
            pd.DataFrame(smooth[:,pairs.pair_index].T,index=pairs.pair_index,columns=data['steps']).rename_axis('pair_index').to_csv(OUT/'seed5_smoothed_pair_FC.csv')
        print(f'PASS selection and masks seed {seed}',flush=True)
    for filename,rows in [('functional_effects',effects),('concentration_effects',bins),('inference_validation',checks),('selection_summary',settings)]:
        pd.DataFrame(rows).to_csv(OUT/(filename+'.csv'),index=False)
    for filename in ['functional_effects','concentration_effects']:
        actual=pd.read_csv(OUT/(filename+'.csv'));expected=pd.read_csv(ROOT/'results/early_late'/(filename+'.csv'))
        pd.testing.assert_frame_equal(actual,expected,check_dtype=False,atol=1e-9,rtol=1e-9)
    (OUT/'validation.json').write_text(json.dumps({'status':'PASS','seeds':list(range(5,25)),'original_groups_and_effects_reproduced':True},indent=2))
if __name__=='__main__':main()
