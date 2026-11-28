from __future__ import annotations

import math
from typing import Dict, Mapping, Optional, Sequence, Tuple, Union

import torch
from torch import nn

ROUTE_FAMILIES = (
    "morphology_clinicopathology",
    "molecular_biomarker",
    "protein_program",
    "transcriptomic_program",
    "immune_microenvironment",
    "outcome",
)


def zero_grad_anchor(value: torch.Tensor) -> torch.Tensor:
    """Return an exact zero with zero gradients, even for nonfinite inputs."""
    return value.reshape(-1)[:0].sum()


def normalize_routed_lora_family_config(
    route_families: Sequence[str],
    family_rank: Optional[Union[int, Mapping[str, int]]],
    family_alpha: Optional[Union[float, Mapping[str, float]]],
    default_rank: int,
    default_alpha: float,
) -> Tuple[Dict[str, int], Dict[str, float]]:
    """Expand scalar or per-family routed-LoRA rank/alpha settings."""
    route_families = tuple(route_families)
    expected = set(route_families)

    def _expand(value, default, cast, name):
        value = default if value is None else value
        if isinstance(value, Mapping):
            provided = set(value)
            if provided != expected:
                missing = sorted(expected - provided)
                unexpected = sorted(provided - expected)
                raise ValueError(
                    f"{name} mapping keys must exactly match route_families; "
                    f"missing={missing!r}, unexpected={unexpected!r}."
                )
            resolved = {family: cast(value[family]) for family in route_families}
        else:
            resolved = {family: cast(value) for family in route_families}
        invalid = {family: value for family, value in resolved.items() if value <= 0}
        if invalid:
            raise ValueError(f"{name} values must be positive, got {invalid!r}.")
        return resolved

    ranks = _expand(family_rank, default_rank, int, "family_rank")
    alphas = _expand(family_alpha, default_alpha, float, "family_alpha")
    return ranks, alphas


class _RoutedLoRARouteCache:
    """Share immutable route indices across all routed LoRA layers."""

    def __init__(
        self, route_family: torch.Tensor, num_families: int, active_families=None
    ):
        self.active_families = active_families
        self.route_family = route_family
        self.num_families = int(num_families)
        self._routes: Dict[Tuple[torch.device, int], torch.Tensor] = {}
        self._indices: Dict[Tuple[torch.device, int], Tuple[torch.Tensor, ...]] = {}

    def route_for_input(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim < 2:
            raise ValueError(
                f"Routed LoRA expects at least 2D input, got {tuple(x.shape)}."
            )
        key = (x.device, int(x.size(0)))
        if key not in self._routes:
            route = self.route_family.to(device=x.device, dtype=torch.long).view(-1)
            if x.size(0) == route.numel():
                expanded_route = route
            elif route.numel() > 0 and x.size(0) % route.numel() == 0:
                expanded_route = route.repeat_interleave(x.size(0) // route.numel())
            else:
                raise ValueError(
                    f"Cannot align per-sample route shape {tuple(route.shape)} "
                    f"with linear input shape {tuple(x.shape)}."
                )
            self._routes[key] = expanded_route
        return self._routes[key]

    def indices_for_input(self, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        key = (x.device, int(x.size(0)))
        if key not in self._indices:
            route = self.route_for_input(x)
            self._indices[key] = tuple(
                (route == family_id).nonzero(as_tuple=True)[0]
                for family_id in range(self.num_families)
            )
        return self._indices[key]


class RoutedLoRAAdapter(nn.Module):
    """FP32 additive LoRA with a zero-initialized up projection."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        alpha: float,
        dropout: float = 0.0,
    ):
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {rank}.")
        self.lora_A = nn.Linear(in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, out_features, bias=False)
        self.scaling = float(alpha) / float(rank)
        self.dropout = nn.Dropout(float(dropout)) if dropout > 0 else nn.Identity()
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lora_B(self.lora_A(self.dropout(x))) * self.scaling


class RoutedLoRALinear(nn.Module):
    """Base linear layer with shared and per-sample family LoRA branches."""

    def __init__(
        self,
        base_linear: nn.Linear,
        rank: int,
        alpha: float,
        dropout: float,
        route_families: Sequence[str] = ROUTE_FAMILIES,
        family_rank: Optional[Union[int, Mapping[str, int]]] = None,
        family_alpha: Optional[Union[float, Mapping[str, float]]] = None,
    ):
        super().__init__()
        if not isinstance(base_linear, nn.Linear):
            raise TypeError(f"Expected nn.Linear, got {type(base_linear)!r}.")
        self.base_linear = base_linear
        self.base_linear.requires_grad_(False)
        family_ranks, family_alphas = normalize_routed_lora_family_config(
            route_families, family_rank, family_alpha, rank, alpha
        )
        with torch.device(base_linear.weight.device):
            self.shared_lora = RoutedLoRAAdapter(
                base_linear.in_features, base_linear.out_features, rank, alpha, dropout
            )
            self.family_lora = nn.ModuleDict(
                {
                    family: RoutedLoRAAdapter(
                        base_linear.in_features,
                        base_linear.out_features,
                        family_ranks[family],
                        family_alphas[family],
                        dropout,
                    )
                    for family in route_families
                }
            )
        self.family_ranks = family_ranks
        self.family_alphas = family_alphas
        self.route_families = tuple(route_families)
        self._route_family = None

    def set_route_family(
        self, route_family: Optional[Union[torch.Tensor, _RoutedLoRARouteCache]]
    ) -> None:
        self._route_family = route_family

    def _route_for_input(self, x: torch.Tensor) -> torch.Tensor:
        route = self._route_family
        if route is None:
            raise RuntimeError(
                "RoutedLoRALinear received no route_family. "
                "Every routed forward must provide a per-sample route."
            )
        if isinstance(route, _RoutedLoRARouteCache):
            return route.route_for_input(x)
        route = route.to(device=x.device, dtype=torch.long).view(-1)
        if x.ndim < 2:
            raise ValueError(
                f"Routed LoRA expects at least 2D input, got {tuple(x.shape)}."
            )
        if x.size(0) == route.numel():
            return route
        if route.numel() > 0 and x.size(0) % route.numel() == 0:
            # Flattened tokens and beams retain contiguous sample order.
            return route.repeat_interleave(x.size(0) // route.numel())
        raise ValueError(
            f"Cannot align per-sample route shape {tuple(route.shape)} with "
            f"linear input shape {tuple(x.shape)}."
        )

    def _route_indices_for_input(self, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        route = self._route_family
        if isinstance(route, _RoutedLoRARouteCache):
            return route.indices_for_input(x)
        route = self._route_for_input(x)
        return tuple(
            (route == family_id).nonzero(as_tuple=True)[0]
            for family_id in range(len(self.route_families))
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_linear(x) + self.shared_lora(x)
        residual = torch.zeros_like(out)
        route_indices = self._route_indices_for_input(x)
        active = getattr(self._route_family, "active_families", None)
        for family_id, (family, idx) in enumerate(
            zip(self.route_families, route_indices)
        ):
            if idx.numel() == 0:
                # Include globally active adapters in every rank's reduce-scatter.
                if active is not None and active[family_id] and torch.is_grad_enabled():
                    anchor = sum(
                        (
                            zero_grad_anchor(p)
                            for p in self.family_lora[family].parameters()
                            if p.requires_grad
                        ),
                        out.new_zeros(()),
                    )
                    out = out + anchor.to(out.dtype)
                continue
            family_out = self.family_lora[family](x.index_select(0, idx))
            residual = residual.index_add(0, idx, family_out)
        return out + residual


def replace_linear_with_routed_lora(
    module: nn.Module,
    target_modules: Sequence[str],
    rank: int,
    alpha: float,
    dropout: float,
    route_families: Sequence[str] = ROUTE_FAMILIES,
    family_rank: Optional[Union[int, Mapping[str, int]]] = None,
    family_alpha: Optional[Union[float, Mapping[str, float]]] = None,
) -> int:
    """Replace matching leaf linear modules in-place and return the count."""
    target_modules = set(str(name) for name in target_modules)
    replaced = 0
    for child_name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and child_name in target_modules:
            setattr(
                module,
                child_name,
                RoutedLoRALinear(
                    child,
                    rank,
                    alpha,
                    dropout,
                    route_families=route_families,
                    family_rank=family_rank,
                    family_alpha=family_alpha,
                ),
            )
            replaced += 1
        else:
            replaced += replace_linear_with_routed_lora(
                child,
                target_modules,
                rank,
                alpha,
                dropout,
                route_families=route_families,
                family_rank=family_rank,
                family_alpha=family_alpha,
            )
    return replaced
