import pytest
import torch
from torch import nn

from pathoverse.parallel import prediction_indices, strategy_for, use_fsdp
from pathoverse.routed_lora import (
    ROUTE_FAMILIES,
    RoutedLoRALinear,
    _RoutedLoRARouteCache,
)


def test_fsdp_prediction_padding_preserves_original_records():
    for length in (0, 1, 3, 11):
        for world in (2, 4):
            assignments = [
                prediction_indices(length, rank, world, synchronized=True)
                for rank in range(world)
            ]
            assert len({len(indices) for indices, _ in assignments}) == 1
            assert sorted(
                i for indices, valid in assignments for i in indices[:valid]
            ) == list(range(length))
            for rank, (indices, valid) in enumerate(assignments):
                assert indices[:valid] == list(range(rank, length, world))


def test_strategy_selection():
    cfg = {}
    assert strategy_for(cfg) == "fsdp"
    assert strategy_for(cfg, "ddp") == "ddp"
    assert strategy_for(cfg) == "ddp"
    assert use_fsdp("fsdp", 2)
    assert not use_fsdp("fsdp", 1)
    assert not use_fsdp("ddp", 4)
    with pytest.raises(ValueError, match="strategy"):
        strategy_for(cfg, "invalid")


def test_routed_gradients_touch_only_globally_active_families():
    layer = RoutedLoRALinear(nn.Linear(4, 4), 2, 2, 0)
    active = [True, True, False, False, False, False]
    layer.set_route_family(_RoutedLoRARouteCache(torch.tensor([0]), 6, active))
    layer(torch.randn(1, 2, 4)).sum().backward()
    remote = layer.family_lora[ROUTE_FAMILIES[1]]
    for p in remote.parameters():
        assert p.grad is not None
        assert not p.grad.any()
    assert all(
        p.grad is None for p in layer.family_lora[ROUTE_FAMILIES[2]].parameters()
    )


def test_sparse_optimizer_checkpoint_roundtrip(tmp_path):
    from pathoverse.parallel import load_sharded_optimizer, save_sharded_optimizer

    source = nn.Linear(4, 3)
    inactive = nn.Linear(4, 3)
    optimizer = torch.optim.AdamW(
        [*source.parameters(), *inactive.parameters()], lr=0.01
    )
    source(torch.ones(2, 4)).sum().backward()
    optimizer.step()
    metadata = save_sharded_optimizer(optimizer, tmp_path / "optimizer")

    target = nn.Linear(4, 3)
    target_inactive = nn.Linear(4, 3)
    restored = torch.optim.AdamW(
        [*target.parameters(), *target_inactive.parameters()], lr=1.0
    )
    load_sharded_optimizer(restored, tmp_path / "optimizer", metadata)
    original_state, restored_state = optimizer.state_dict(), restored.state_dict()
    assert original_state["param_groups"] == restored_state["param_groups"]
    assert original_state["state"].keys() == restored_state["state"].keys()
    for pid, values in original_state["state"].items():
        for key, value in values.items():
            torch.testing.assert_close(restored_state["state"][pid][key], value)
    assert all(p not in restored.state for p in target_inactive.parameters())
