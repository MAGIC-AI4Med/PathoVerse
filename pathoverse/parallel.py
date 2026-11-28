"""Native FSDP2, sharded AdamW checkpoint state, and synchronized inference."""

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard, register_fsdp_forward_method
from torch.distributed.tensor import DTensor, distribute_tensor

from .runtime import get_dist_info


def strategy_for(section, override=None):
    strategy = override or section.get("strategy", "fsdp")
    if strategy not in ("ddp", "fsdp"):
        raise ValueError("strategy must be ddp or fsdp")
    section["strategy"] = strategy
    return strategy


def use_fsdp(strategy, world):
    return strategy == "fsdp" and world > 1


def shard_model(model, *, inference=False):
    """Shard decoder groups separately; keep embeddings and custom modules in the root."""
    _, world = get_dist_info()
    mesh = init_device_mesh("cuda", (world,))
    for layer in model.language_model.layers:
        fully_shard(layer, mesh=mesh, reshard_after_forward=True)
    fully_shard(model, mesh=mesh, reshard_after_forward=True)
    model._fsdp_enabled = True
    if inference:
        register_fsdp_forward_method(model, "predict")
    return model


def prediction_indices(length, rank, world, *, synchronized=False):
    """Pad FSDP ranks to equal local lengths without duplicating exported rows."""
    real = list(range(rank, length, world))
    if not synchronized or length == 0:
        return real, len(real)
    size = (length + world - 1) // world
    return real + [0] * (size - len(real)), len(real)


def clip_sharded_grad_norm(parameters, max_norm, device):
    """Compute a single global norm over disjoint FSDP2 gradient shards."""
    gradients = []
    squared = torch.zeros((), device=device, dtype=torch.float32)
    for param in parameters:
        if param.grad is None:
            continue
        if not isinstance(param.grad, DTensor):
            raise RuntimeError("Expected a sharded FSDP2 gradient")
        local = param.grad.to_local()
        gradients.append(local)
        squared += torch.linalg.vector_norm(
            local.detach(), dtype=torch.float32
        ).square()
    dist.all_reduce(squared)
    norm = squared.sqrt()
    if not torch.isfinite(norm):
        raise FloatingPointError("Nonfinite global FSDP gradient norm")
    coefficient = (max_norm / (norm + 1e-6)).clamp(max=1.0)
    for grad in gradients:
        grad.mul_(coefficient)
    return float(norm)


def _optimizer_params(optimizer):
    state = optimizer.state_dict()
    return {
        pid: param
        for saved, group in zip(
            state["param_groups"], optimizer.param_groups, strict=True
        )
        for pid, param in zip(saved["params"], group["params"], strict=True)
    }


def save_sharded_optimizer(optimizer, directory):
    """Save only AdamW's initialized states; inactive routed adapters stay uninitialized."""
    from torch.distributed.checkpoint import save

    state = optimizer.state_dict()
    spec = {}
    for pid, values in state["state"].items():
        spec[pid] = {
            key: {
                "shape": list(value.shape),
                "dtype": str(value.dtype).removeprefix("torch."),
            }
            for key, value in values.items()
        }
    save({"state": state["state"]}, checkpoint_id=directory)
    return {"param_groups": state["param_groups"], "spec": spec}


def load_sharded_optimizer(optimizer, directory, metadata):
    """Load optimizer chunks into current parameter placements (FSDP or replicated)."""
    from torch.distributed.checkpoint import load

    params = _optimizer_params(optimizer)
    state = {}
    for pid, values in metadata["spec"].items():
        param = params[pid]
        state[pid] = {}
        for key, info in values.items():
            dtype = getattr(torch, info["dtype"])
            if info["shape"] == list(param.shape) and key != "step":
                value = torch.empty_like(param, dtype=dtype)
            else:
                value = torch.empty(info["shape"], dtype=dtype, device="cpu")
            state[pid][key] = value
    container = {"state": state}
    load(container, checkpoint_id=directory)
    optimizer.load_state_dict(
        {"state": container["state"], "param_groups": metadata["param_groups"]}
    )


def load_replicated_optimizer(optimizer, state, *, fsdp=False):
    """Load replicated optimizer state into the selected strategy."""
    if fsdp:
        params = _optimizer_params(optimizer)
        for pid, values in state["state"].items():
            param = params[pid]
            for key, value in values.items():
                if (
                    isinstance(value, torch.Tensor)
                    and key != "step"
                    and value.shape == param.shape
                ):
                    values[key] = distribute_tensor(
                        value, param.device_mesh, param.placements
                    )
    optimizer.load_state_dict(state)
