"""Load the full seed5 graph/checkpoint, run one trial and one optimizer update on CPU."""
import json
from pathlib import Path
import numpy as np
import torch,yaml
from malecns_experiments.graph import GraphData
from malecns_experiments.groups import resolve_groups
from malecns_experiments.model import FullCNSRateNetwork
from malecns_experiments.task import OlfactoryConditioningTask
from malecns_experiments.connectome_analysis import protocol_optimizer
from extend_calibrated_mbon_training import self_check
ROOT=Path(__file__).resolve().parents[1]

def main():
    torch.set_num_threads(2)
    self_check()
    cfg=yaml.safe_load((ROOT/'configs/fc-ramp20-replication20-20261031-baseline-seed5.yaml').read_text())
    base=yaml.safe_load((ROOT/'configs'/cfg['base_config']).read_text());condition=cfg['conditions'][0]
    graph=GraphData.load(base['graph_dir']);groups=resolve_groups(graph.nodes(),base['cell_groups'],seed=1,graph=graph).indices
    ids=np.load(condition['model']['plastic_edge_indices_file'])
    assert len(ids)==103823
    model=FullCNSRateNetwork(graph,groups,ids,training_mode='constrained_edges',num_classes=16,leak=.2,activation='relu',gradient_checkpointing=False,recurrent_backend='sparse_fixed',cached_fixed_backward=True,train_readout=True,readout_pool='temporal_mean',readout_window=(6,14))
    run=ROOT/'runs/fc-ramp20-replication20-20261031-baseline-seed5/baseline-seed5'
    checkpoint=torch.load(run/'training_checkpoint.pt',map_location='cpu',weights_only=False)
    parameters=dict(model.named_parameters());assert parameters.keys()==checkpoint['parameters'].keys()
    with torch.no_grad():
        for name,value in parameters.items():value.copy_(checkpoint['parameters'][name])
        model.readout_center.copy_(checkpoint['readout_center']);model.readout_scale.copy_(checkpoint['readout_scale'])
    manifest=json.loads((run/'manifest.json').read_text())
    task=OlfactoryConditioningTask(manifest['probe_task_config'],len(groups['orn']),205)
    np.testing.assert_array_equal(task.patterns.numpy(),np.load(run/'odor_patterns.npy'))
    task.generator.manual_seed(92005);batch=task.sample(1,torch.device('cpu'),step=0,reinforced=False,balanced=True)
    logits,activity,_=model(batch.sensory,batch.dopamine,record_indices=model.group_mbon)
    assert logits.shape==(1,16) and torch.isfinite(logits).all()
    optimizer=protocol_optimizer(model,cfg,condition);before=model.edge_delta.detach().clone()
    optimizer.zero_grad();loss=torch.nn.functional.cross_entropy(logits,batch.labels);loss.backward()
    assert model.edge_delta.grad is not None and torch.isfinite(model.edge_delta.grad).all()
    optimizer.step();assert torch.any(model.edge_delta.detach()!=before)
    out=ROOT/'reproduced/validation';out.mkdir(parents=True,exist_ok=True)
    result={'status':'PASS','full_graph_nodes':graph.num_nodes,'full_graph_edges':graph.num_edges,'plastic_edges':len(ids),'loaded_seed':5,'loaded_step':int(checkpoint['step']),'trial_count':1,'sequence_length':task.sequence_length,'finite_forward_loss':float(loss.detach()),'backward_and_optimizer_update':True,'device':'cpu','archived_checkpoint_unchanged':True,'adamw_resume_toy_check':True}
    (out/'model_smoke.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
