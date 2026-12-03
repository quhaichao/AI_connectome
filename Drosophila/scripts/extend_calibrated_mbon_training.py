"""Paper dependency extracted from the original analysis; see provenance/code_extraction.json."""
import copy
from types import SimpleNamespace
import numpy as np
import torch
from malecns_experiments.connectome_analysis import protocol_optimizer

def restore_training_state(model, optimizer, task, checkpoint, readout):
    parameters = dict(model.named_parameters())
    if parameters.keys() != checkpoint["parameters"].keys():
        raise ValueError("Checkpoint parameter names do not match model")
    with torch.no_grad():
        for name, parameter in parameters.items():
            parameter.copy_(checkpoint["parameters"][name])
        model.readout_center.copy_(torch.as_tensor(readout["readout_center"]))
        model.readout_scale.copy_(torch.as_tensor(readout["readout_scale"]))
    optimizer.load_state_dict(checkpoint["optimizer"])
    task.generator.set_state(checkpoint["train_generator"])
    torch.set_rng_state(checkpoint["torch_rng"])
    if next(model.parameters()).device.type == "cuda":
        if len(checkpoint["cuda_rng"]) != torch.cuda.device_count():
            raise ValueError("CUDA generator count differs from saved checkpoint")
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
    return int(checkpoint["step"])

def checkpoint_state(model, optimizer, task, step):
    return {
        "step": step,
        "parameters": {k: v.detach().cpu().clone() for k, v in model.named_parameters()},
        "optimizer": copy.deepcopy(optimizer.state_dict()),
        "train_generator": task.generator.get_state(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if next(model.parameters()).is_cuda else [],
    }

def self_check():
    """A resumed AdamW trajectory must match uninterrupted parameters and moments."""

    def toy():
        model = torch.nn.Module()
        model.readout = torch.nn.Linear(2, 2)
        model.edge_delta = torch.nn.Parameter(torch.ones(2))
        model.register_buffer("readout_center", torch.tensor([0.2, -0.1]))
        model.register_buffer("readout_scale", torch.tensor([0.7, 1.3]))
        optimizer = protocol_optimizer(model, {"readout_lr": 0.003, "edge_lr": 0.006}, {})
        task = SimpleNamespace(generator=torch.Generator().manual_seed(19))
        return model, optimizer, task

    def update(model, optimizer, task):
        features = torch.rand((4, 2), generator=task.generator) + torch.rand(4, 2)
        features = (features - model.readout_center) / model.readout_scale
        optimizer.zero_grad()
        loss = model.readout(features * model.edge_delta).square().mean()
        loss.backward()
        optimizer.step()

    torch.manual_seed(7)
    model, optimizer, task = toy()
    update(model, optimizer, task)
    saved = checkpoint_state(model, optimizer, task, 1)
    readout = {key: value.detach().numpy().copy() for key, value in model.named_buffers()}
    update(model, optimizer, task)
    expected = checkpoint_state(model, optimizer, task, 2)
    resumed, adam, resumed_task = toy()
    assert restore_training_state(resumed, adam, resumed_task, saved, readout) == 1
    update(resumed, adam, resumed_task)
    actual = checkpoint_state(resumed, adam, resumed_task, 2)
    assert all(torch.equal(v, actual["parameters"][k]) for k, v in expected["parameters"].items())
    assert torch.equal(expected["train_generator"], actual["train_generator"])
    assert torch.equal(expected["torch_rng"], actual["torch_rng"])
    for key, state in expected["optimizer"]["state"].items():
        for field, value in state.items():
            assert torch.equal(value, actual["optimizer"]["state"][key][field])
    print("PASS: resumed AdamW parameters, moments, task RNG and global RNG match exactly.")
