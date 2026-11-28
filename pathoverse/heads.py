"""FP32 alignment and task heads."""

import math

import torch
from torch import nn
from torch.nn import functional as F

EPS = 1e-8


class RegressionHead(nn.Module):
    def __init__(self, in_dim: int, hidden_mult: float = 0.0):
        super().__init__()
        if hidden_mult > 0:
            hidden_dim = int(in_dim * hidden_mult)
            self.head = nn.Sequential(
                nn.Linear(in_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1)
            )
        else:
            self.head = nn.Linear(in_dim, 1)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                gain = 0.1 if m.out_features == 1 else 1.0
                nn.init.xavier_uniform_(m.weight, gain=gain)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)


def logistic_hazard_loss(
    logits: torch.Tensor,
    target_y: torch.Tensor,
    at_risk_mask: torch.Tensor,
) -> torch.Tensor:
    """Masked discrete-time logistic hazard loss; inputs have shape (N, K)."""
    bce = F.binary_cross_entropy_with_logits(
        logits, target_y, reduction="none"
    )
    return (bce * at_risk_mask).sum() / (at_risk_mask.sum() + EPS)


class WSIProjectorMLP(nn.Module):
    """Single MLP projector for one WSI encoder source."""

    def __init__(self, input_dim: int, output_dim: int, hidden_mult: float = 2.0):
        super().__init__()

        if hidden_mult > 0:
            hidden_dim = int(output_dim * hidden_mult)
            self.layers = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, output_dim),
            )
        else:
            self.layers = nn.Linear(input_dim, output_dim)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class SurvivalHead(nn.Module):
    def __init__(self, hidden_size, num_intervals=6, dropout=0.6, hidden_mult=0):
        super().__init__()
        if hidden_mult:
            width = int(hidden_size * hidden_mult)
            self.head = nn.Sequential(
                nn.Linear(hidden_size, width),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(width, num_intervals),
            )
        else:
            self.head = nn.Sequential(
                nn.Dropout(dropout), nn.Linear(hidden_size, num_intervals)
            )
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, hidden):
        return self.head(hidden)


class WSIProjector(nn.Module):
    def __init__(self, dims, hidden_size, hidden_mult=0, dropout=0.3):
        super().__init__()
        self.projectors = nn.ModuleList(
            [WSIProjectorMLP(d, hidden_size, hidden_mult) for d in dims]
        )
        self.post_norms = nn.ModuleList([nn.LayerNorm(hidden_size) for _ in dims])
        for norm in self.post_norms:
            nn.init.constant_(norm.weight, 1 / math.sqrt(hidden_size))
        self.dropout = nn.Dropout(dropout)

    def forward(self, features):
        if len(features) != len(self.projectors):
            raise ValueError("WSI source count does not match model configuration")
        return torch.stack(
            [
                self.dropout(norm(projector(x.float())))
                for x, projector, norm in zip(
                    features, self.projectors, self.post_norms
                )
            ],
            dim=1,
        )
