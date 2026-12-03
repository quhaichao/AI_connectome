"""Paper dependency extracted from the original analysis; see provenance/code_extraction.json."""
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
BATCH='fc-ramp20-replication20-20261031'
REPORT=Path('results')
OUT=REPORT/'early_late'
SEEDS=list(range(5,25))
VARIANTS=('baseline',)
GROUPS=('early','late')


def run_path(seed, variant):
    return Path('runs') / f'{BATCH}-{variant}-seed{seed}' / f'{variant}-seed{seed}'

def export_stimuli():
    """CPU replay of the saved independent probe RNG, using the frozen training Task."""
    import torch
    from malecns_experiments.task import OlfactoryConditioningTask
    target = OUT/'stimuli'
    target.mkdir(parents=True,exist_ok=True)
    checks=[]
    for seed in SEEDS:
        run=run_path(seed,'baseline')
        m=json.loads((run/'manifest.json').read_text())
        n_orn=np.load(run/'odor_patterns.npy').shape[1]
        task=OlfactoryConditioningTask(m['probe_task_config'],n_orn,200+seed)
        np.testing.assert_array_equal(task.patterns.numpy(),np.load(run/'odor_patterns.npy'))
        task.generator.manual_seed(92000+seed)
        concentrations=[]; odors=[]; labels=[]
        digest=hashlib.sha256()
        for start in range(0,2048,32):
            replay=torch.Generator().set_state(task.generator.get_state())
            torch.randn(32,task.sequence_length,n_orn,generator=replay)
            conc=task.concentration_min+(task.concentration_max-task.concentration_min)*torch.rand(32,generator=replay)
            batch=task.sample(32,torch.device('cpu'),step=0,reinforced=False,balanced=True,balanced_start=start)
            assert torch.equal(replay.get_state(),task.generator.get_state())
            concentrations.append(conc.numpy()); odors.append(batch.odor_ids.numpy()); labels.append(batch.labels.numpy())
            digest.update(batch.sensory.numpy().tobytes())
        concentration=np.concatenate(concentrations)
        odor_ids=np.concatenate(odors); class_labels=np.concatenate(labels)
        for variant in VARIANTS:
            directory=run_path(seed,variant)
            current=json.loads((directory/'manifest.json').read_text())
            assert current['probe_task_config']==m['probe_task_config']
            assert current['calibration_seed']==200+seed
            for step in (750,1000):
                with np.load(directory/f'independent_step_{step:08d}.npz') as z:
                    np.testing.assert_array_equal(z['odor_ids'],odor_ids)
                    np.testing.assert_array_equal(z['class_labels'],class_labels)
        np.savez_compressed(target/f'seed{seed}.npz',concentration=concentration,odor_ids=odor_ids,class_labels=class_labels)
        checks.append(dict(seed=seed,rng=92000+seed,all_64_batch_generator_states_equal=True,
                           labels_and_odors_match_both_conditions_at_750_1000=True,sensory_sha256=digest.hexdigest()))
        print(f'STIMULUS VERIFIED seed{seed}',flush=True)
    (target/'validation.json').write_text(json.dumps(checks,indent=2)+'\n')

def load_data(seed,variant):
    run=run_path(seed,variant)
    m=json.loads((run/'manifest.json').read_text())
    steps=np.asarray(m['steps'])
    matrices={k:[] for k in ['FC','split_a','split_b']}
    for step in steps:
        with np.load(run/f'connectome_step_{step:08d}.npz') as z:
            for k,src in [('FC','signal_fc'),('split_a','split_a_fc'),('split_b','split_b_fc')]:
                matrices[k].append(z[src])
            nodes=z['node_indices']
    common=np.load(REPORT/'cohorts'/f'common_pairs_seed{seed}.npy')
    a,b=np.triu_indices(len(nodes),1)
    panel=np.unique(np.r_[a[common],b[common]])
    valid=np.zeros(len(nodes),bool);valid[panel]=True
    np.testing.assert_array_equal(common,valid[a]&valid[b])
    matrices={k:np.asarray(v)[:,panel][:,:,panel] for k,v in matrices.items()}
    assert np.isfinite(matrices['FC']).all()
    learning=pd.read_csv(run/'learning.csv')
    np.testing.assert_array_equal(steps,learning.step)
    return dict(seed=seed,variant=variant,run=run,manifest=m,steps=steps,nodes=nodes[panel],panel=panel,
                matrices=matrices,loss=learning.loss.to_numpy())

def evaluate(data,members,dest):
    from analyze_calibrated_figure4 import performance,sample_roles
    run=data['run'];seed=data['seed'];variant=data['variant']
    with np.load(OUT/'stimuli'/f'seed{seed}.npz') as z:
        concentration=z['concentration'];odor_ids=z['odor_ids'];class_labels=z['class_labels']
    with np.load(run/'initial_readout.npz') as z:
        center=z['readout_center'].astype(float);scale=z['readout_scale'].astype(float)
    weak=concentration<.6875
    rows=[];trials=[];bins=[];checks=[]
    for step in (750,1000):
        with np.load(run/f'independent_step_{step:08d}.npz') as z:
            response=z['activity'][:,6:14].mean(1).astype(float)
            labels=z['class_labels'];expected=z['predicted_class'];expected_loss=float(z['loss'])
            np.testing.assert_array_equal(labels,class_labels)
            np.testing.assert_array_equal(z['odor_ids'],odor_ids)
        with np.load(run/f'all_three_weights_step_{step:08d}.npz') as z:
            weight=z['readout_weight'].astype(float);bias=z['readout_bias'].astype(float)
        features=(response-center)/scale
        logits=features@weight.T+bias
        intact,loss=performance(logits,labels)
        np.testing.assert_array_equal(logits.argmax(1),expected)
        assert abs(loss.mean()-expected_loss)<1e-6
        row=dict(seed=seed,condition=variant,step=step,intact_accuracy=float(intact.mean()),intact_ce=float(loss.mean()))
        masks={};mask_correct={}
        for group in GROUPS:
            ids=members.loc[members.group==group,'panel_position'].to_numpy(int)
            assert len(ids)==15
            masked=logits-features[:,ids]@weight[:,ids].T
            # Verify algebra against explicitly zeroing the 15 classifier columns.
            explicit=weight.copy();explicit[:,ids]=0
            np.testing.assert_allclose(masked,features@explicit.T+bias,rtol=1e-8,atol=1e-9)
            masks[group]=masked
            correct,altered=performance(masked,labels);mask_correct[group]=correct
            supported=intact&~correct;harmed=~intact&correct
            row.update({group+'_gain_pp':float(100*(intact.mean()-correct.mean())),
                        group+'_masked_accuracy':float(correct.mean()),group+'_supported_n':int(supported.sum()),
                        group+'_harmed_n':int(harmed.sum()),
                        group+'_weak_fraction':float(weak[supported].mean()) if supported.any() else np.nan,
                        group+'_loss_increase':float((altered-loss).mean())})
            for bin_id in range(4):
                selected=np.digitize(concentration,[.6875,1.125,1.5625])==bin_id
                bins.append(dict(seed=seed,condition=variant,step=step,group=group,bin=bin_id,n=int(selected.sum()),
                                 intact_accuracy=float(intact[selected].mean()),
                                 gain_pp=float(100*(intact[selected].mean()-correct[selected].mean()))))
        roles,category,margin,_,_=sample_roles(logits,masks['early'],masks['late'],labels)
        row.update(roles)
        row.update(importance_gap_pp=row['early_gain_pp']-row['late_gain_pp'],
                   late_minus_early_weak_pp=100*(row['late_weak_fraction']-row['early_weak_fraction']),
                   late_minus_early_margin=row['late_only_margin_median']-row['early_only_margin_median'])
        for group in GROUPS:
            selected=category==group+'_only'
            row[group+'_only_weak_fraction']=float(weak[selected].mean()) if selected.any() else np.nan
        row['early_greater']=row['importance_gap_pp']>0
        row['late_positive']=row['late_gain_pp']>0
        row['late_harder']=row['late_minus_early_weak_pp']>0
        row['complete_pattern']=row['early_greater'] and row['late_positive'] and row['late_harder']
        rows.append(row)
        trials.append(pd.DataFrame(dict(seed=seed,condition=variant,step=step,trial=np.arange(2048),
                                        class_label=labels,odor_id=odor_ids,concentration=concentration,
                                        intact_correct=intact,category=category,intact_margin=margin,
                                        early_mask_correct=mask_correct['early'],late_mask_correct=mask_correct['late'])))
        checks.append(dict(seed=seed,condition=variant,step=step,predictions_exact=True,
                           loss_absolute_error=float(abs(loss.mean()-expected_loss)),explicit_column_mask_matches=True))
    pd.DataFrame(rows).to_csv(dest/'functional_effects.csv',index=False)
    pd.concat(trials).to_csv(dest/'trial_roles.csv',index=False)
    pd.DataFrame(bins).to_csv(dest/'concentration_effects.csv',index=False)
    return rows,bins,checks
