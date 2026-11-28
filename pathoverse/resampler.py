from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.init import trunc_normal_


class PatchDecoderBlock(nn.Module):
    """Pre-norm query decoder block: self-attn, patch cross-attn, FFN."""

    def __init__(self, dim: int, num_heads: int, dropout: float):
        super().__init__()
        attn_kwargs = dict(
            embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.self_norm = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(**attn_kwargs)
        self.cross_norm = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(**attn_kwargs)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        patch_tokens: torch.Tensor,
        patch_key_padding_mask: torch.Tensor,
        need_weights: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        normed = self.self_norm(x)
        ctx, _ = self.self_attn(
            query=normed, key=normed, value=normed, need_weights=False
        )
        x = x + self.dropout(ctx)

        normed = self.cross_norm(x)
        ctx, attn_heads = self.cross_attn(
            query=normed,
            key=patch_tokens,
            value=patch_tokens,
            key_padding_mask=patch_key_padding_mask,
            need_weights=need_weights,
            average_attn_weights=False,
        )
        x = x + self.dropout(ctx)
        x = x + self.dropout(self.ffn(self.ffn_norm(x)))
        return x, attn_heads


class PromptConditionedPatchResampler(nn.Module):
    """Single-stage prompt-conditioned decoder stack for WSI patch grids."""

    def __init__(
        self,
        patch_dim: int = 768,
        llm_hidden_size: int = 2560,
        resampler_dim: int = 1024,
        num_query: int = 8,
        num_layers: int = 2,
        num_heads: int = 8,
        dropout: float = 0.0,
        use_local_conv: bool = True,
        query_init_std: float = 0.5,
    ):
        super().__init__()
        if resampler_dim % num_heads != 0:
            raise ValueError(
                f"resampler_dim={resampler_dim} must be divisible by num_heads={num_heads}."
            )

        self.patch_dim = int(patch_dim)
        self.llm_hidden_size = int(llm_hidden_size)
        self.resampler_dim = int(resampler_dim)
        self.num_query = int(num_query)
        self.num_layers = int(num_layers)
        self.query_init_std = float(query_init_std)
        if self.num_query <= 0:
            raise ValueError(f"num_query must be positive, got {self.num_query}.")
        if self.num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {self.num_layers}.")
        if self.query_init_std <= 0:
            raise ValueError(
                f"query_init_std must be positive, got {self.query_init_std}."
            )

        self.patch_proj = nn.Linear(self.patch_dim, self.resampler_dim)
        self.patch_norm = nn.LayerNorm(self.resampler_dim)
        self.coord_proj = nn.Sequential(
            nn.Linear(4, self.resampler_dim),
            nn.GELU(),
            nn.Linear(self.resampler_dim, self.resampler_dim),
        )
        if use_local_conv:
            self.local_mixer = nn.Sequential(
                nn.Conv2d(
                    self.resampler_dim,
                    self.resampler_dim,
                    3,
                    padding=1,
                    groups=self.resampler_dim,
                    bias=False,
                ),
                nn.GELU(),
                nn.Conv2d(self.resampler_dim, self.resampler_dim, 1, bias=True),
            )
        else:
            self.local_mixer = None

        self.prompt_proj = nn.Linear(self.llm_hidden_size, self.resampler_dim)
        self.prompt_norm = nn.LayerNorm(self.resampler_dim)
        self.query_tokens = nn.Parameter(
            torch.empty(self.num_query, self.resampler_dim)
        )
        self.query_id = nn.Parameter(torch.empty(self.num_query, self.resampler_dim))
        attn_kwargs = dict(
            embed_dim=self.resampler_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.prompt_attn = nn.MultiheadAttention(**attn_kwargs)
        self.decoder_blocks = nn.ModuleList(
            [
                PatchDecoderBlock(self.resampler_dim, num_heads, dropout)
                for _ in range(self.num_layers)
            ]
        )
        self.to_llm = nn.Linear(self.resampler_dim, self.llm_hidden_size)
        self.output_norm = nn.LayerNorm(self.llm_hidden_size)
        self.dropout = nn.Dropout(dropout)
        self._init_weights()

    def _init_weights(self):
        trunc_normal_(self.query_tokens, std=self.query_init_std)
        trunc_normal_(self.query_id, std=self.query_init_std)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def set_output_rms(self, rms: float) -> None:
        if rms is None or not math.isfinite(float(rms)) or float(rms) <= 0:
            return
        with torch.no_grad():
            nn.init.constant_(self.output_norm.weight, float(rms))
            nn.init.zeros_(self.output_norm.bias)

    @staticmethod
    def _shape_valid_mask(
        features: torch.Tensor, feature_shapes: Optional[torch.Tensor]
    ) -> torch.Tensor:
        b, _, h, w = features.shape
        device = features.device
        if feature_shapes is None:
            shape_mask = torch.ones((b, h, w), dtype=torch.bool, device=device)
        else:
            feature_shapes = feature_shapes.to(device=device)
            rows = torch.arange(h, device=device).view(1, h, 1)
            cols = torch.arange(w, device=device).view(1, 1, w)
            valid_h = feature_shapes[:, 0].view(b, 1, 1).clamp(min=1, max=h)
            valid_w = feature_shapes[:, 1].view(b, 1, 1).clamp(min=1, max=w)
            shape_mask = (rows < valid_h) & (cols < valid_w)
        nonzero_mask = features.detach().float().abs().sum(dim=1) > 0
        valid_mask = shape_mask & nonzero_mask
        empty = ~valid_mask.flatten(1).any(dim=1)
        if empty.any():
            valid_mask[empty, 0, 0] = True
        return valid_mask

    @staticmethod
    def _coord_features(
        batch_size: int, height: int, width: int, device: torch.device
    ) -> torch.Tensor:
        rows = torch.arange(height, device=device, dtype=torch.float32)
        cols = torch.arange(width, device=device, dtype=torch.float32)
        grid_r, grid_c = torch.meshgrid(rows, cols, indexing="ij")
        norm_r = grid_r / max(height - 1, 1)
        norm_c = grid_c / max(width - 1, 1)
        coords = torch.stack([norm_r, norm_c, norm_r * 2 - 1, norm_c * 2 - 1], dim=-1)
        return coords.view(1, height * width, 4).expand(batch_size, -1, -1)

    @staticmethod
    def _safe_prompt_mask(
        prompt_embeds: torch.Tensor, prompt_attention_mask: Optional[torch.Tensor]
    ):
        batch_size, length, _ = prompt_embeds.shape
        if prompt_attention_mask is None:
            mask = torch.ones(
                (batch_size, length), dtype=torch.bool, device=prompt_embeds.device
            )
        else:
            mask = prompt_attention_mask.to(device=prompt_embeds.device).bool()
        empty = ~mask.any(dim=1)
        if empty.any():
            prompt_embeds = prompt_embeds.clone()
            prompt_embeds[empty, 0] = 0
            mask = mask.clone()
            mask[empty, 0] = True
        return prompt_embeds, mask

    def _condition_queries(self, prompt_tokens, prompt_mask):
        shared_queries = (
            (self.query_tokens + self.query_id)
            .unsqueeze(0)
            .expand(prompt_tokens.size(0), -1, -1)
        )
        queries = shared_queries
        conditioned, _ = self.prompt_attn(
            query=queries,
            key=prompt_tokens,
            value=prompt_tokens,
            key_padding_mask=~prompt_mask,
            need_weights=False,
        )
        return queries + self.dropout(conditioned)

    @staticmethod
    def _raise_if_nonfinite(name: str, value: torch.Tensor, extra: str = "") -> None:
        if torch.isfinite(value).all():
            return
        value32 = value.detach().float()
        finite = value32[torch.isfinite(value32)]
        if finite.numel() > 0:
            min_value = float(finite.min().item())
            max_value = float(finite.max().item())
        else:
            min_value = float("nan")
            max_value = float("nan")
        suffix = f" {extra}" if extra else ""
        raise RuntimeError(
            f"Non-finite tensor detected in {name}:{suffix} "
            f"shape={tuple(value.shape)} dtype={value.dtype} "
            f"min={min_value:.6g} max={max_value:.6g}"
        )

    def forward(
        self,
        features: torch.Tensor,
        prompt_embeds: torch.Tensor,
        prompt_attention_mask: Optional[torch.Tensor] = None,
        feature_shapes: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if features.ndim != 4:
            raise ValueError(
                f"Expected features with shape (B, C, H, W), got {tuple(features.shape)}."
            )
        if features.size(1) != self.patch_dim:
            raise ValueError(
                f"Expected patch_dim={self.patch_dim}, got C={features.size(1)}."
            )

        b, _, h, w = features.shape
        prompt_embeds, prompt_attention_mask = self._safe_prompt_mask(
            prompt_embeds, prompt_attention_mask
        )
        valid_mask = self._shape_valid_mask(features, feature_shapes)

        patch_tokens = features.permute(0, 2, 3, 1).reshape(b, h * w, self.patch_dim)
        patch_tokens = self.patch_norm(self.patch_proj(patch_tokens))
        coords = self._coord_features(b, h, w, features.device).to(
            dtype=patch_tokens.dtype
        )
        patch_tokens = patch_tokens + self.coord_proj(coords)

        if self.local_mixer is not None:
            grid_tokens = (
                patch_tokens.view(b, h, w, self.resampler_dim)
                .permute(0, 3, 1, 2)
                .contiguous()
            )
            grid_tokens = grid_tokens * valid_mask.unsqueeze(1).to(
                dtype=grid_tokens.dtype
            )
            mixed = self.local_mixer(grid_tokens)
            mixed = mixed * valid_mask.unsqueeze(1).to(dtype=mixed.dtype)
            patch_tokens = patch_tokens + mixed.permute(0, 2, 3, 1).reshape(
                b, h * w, self.resampler_dim
            )

        self._raise_if_nonfinite("prompt_embeds", prompt_embeds)
        prompt_dtype = self.prompt_proj.weight.dtype
        prompt_embeds_fp32 = prompt_embeds.float()
        prompt_proj_weight = self.prompt_proj.weight.float()
        prompt_proj_bias = (
            self.prompt_proj.bias.float() if self.prompt_proj.bias is not None else None
        )
        prompt_tokens = F.linear(
            prompt_embeds_fp32, prompt_proj_weight, prompt_proj_bias
        )
        prompt_tokens = F.layer_norm(
            prompt_tokens,
            self.prompt_norm.normalized_shape,
            self.prompt_norm.weight.float(),
            self.prompt_norm.bias.float(),
            self.prompt_norm.eps,
        )
        self._raise_if_nonfinite(
            "prompt_tokens", prompt_tokens, extra="after_prompt_proj_norm"
        )
        prompt_tokens = prompt_tokens.to(dtype=prompt_dtype)

        patch_key_padding = ~valid_mask.flatten(1)
        visual_tokens = self._condition_queries(prompt_tokens, prompt_attention_mask)
        for layer_idx, block in enumerate(self.decoder_blocks):
            visual_tokens, _ = block(
                visual_tokens,
                patch_tokens,
                patch_key_padding,
                need_weights=layer_idx == len(self.decoder_blocks) - 1,
            )
        return self.output_norm(self.to_llm(visual_tokens))
