from __future__ import annotations

import math
from typing import Any, Dict, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F


from .layers import (
    SocialForceConfig,
    SocialForceBlock,
    merge_aux,
    representation_diagnostics,
)


class EEGPatchTokenizer(nn.Module):
    """
    EEG patch tokenizer for raw signals [B, C, T].
    Each channel-wise 100-sample segment becomes one token.
    """

    def __init__(
        self,
        patch_size: int = 100,
        patch_stride: int = 100,
        d_model: int = 256,
        dropout: float = 0.1,
        pad_to_full_patch: bool = True,
        normalize_patch: bool = True,
    ) -> None:
        super().__init__()
        self.patch_size = int(patch_size)
        self.patch_stride = int(patch_stride)
        self.pad_to_full_patch = bool(pad_to_full_patch)
        if self.patch_size <= 0 or self.patch_stride <= 0:
            raise ValueError("patch_size and patch_stride must be positive.")

        self.patch_norm = nn.LayerNorm(self.patch_size) if normalize_patch else nn.Identity()
        self.patch_embed = nn.Linear(self.patch_size, d_model)
        self.st_embed = nn.Sequential(
            nn.Linear(2, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.dropout = nn.Dropout(dropout)

    def _pad_length(self, t: int) -> int:
        if t < self.patch_size:
            return self.patch_size - t
        last_start = math.ceil((t - self.patch_size) / self.patch_stride) * self.patch_stride
        needed = last_start + self.patch_size
        return max(0, needed - t)

    def forward(self, x_bct: Tensor) -> Tuple[Tensor, Dict[str, Any]]:
        if x_bct.ndim != 3:
            raise ValueError(f"Expected x shape [B, C, T], got {tuple(x_bct.shape)}")
        bsz, channels, original_t = x_bct.shape
        x = x_bct.float()

        if self.pad_to_full_patch:
            pad = self._pad_length(original_t)
            if pad > 0:
                x = F.pad(x, (0, pad), mode="constant", value=0.0)
        elif original_t < self.patch_size:
            raise ValueError(f"Signal length {original_t} is shorter than patch_size={self.patch_size}")

        _, _, t_eff = x.shape
        patches = x.unfold(dimension=-1, size=self.patch_size, step=self.patch_stride)
        # [B, C, Nt, P] -> [B, Nt, C, P]
        patches = patches.permute(0, 2, 1, 3).contiguous()
        bsz, num_time_patches, channels, _ = patches.shape

        token = self.patch_embed(self.patch_norm(patches))
        token = token.reshape(bsz, num_time_patches * channels, -1)

        # Coordinates are normalized to [-1, 1] so that channel/time scales are comparable.
        ch_idx = torch.arange(channels, device=x.device, dtype=x.dtype)
        tm_idx = torch.arange(num_time_patches, device=x.device, dtype=x.dtype)
        ch_coord = 2.0 * ch_idx / max(channels - 1, 1) - 1.0
        centers = tm_idx * self.patch_stride + 0.5 * (self.patch_size - 1)
        tm_coord = 2.0 * centers / max(t_eff - 1, 1) - 1.0
        grid_t, grid_c = torch.meshgrid(tm_coord, ch_coord, indexing="ij")
        coords = torch.stack([grid_c, grid_t], dim=-1).reshape(1, num_time_patches * channels, 2)
        coords = coords.expand(bsz, -1, -1)

        token = self.dropout(token + self.st_embed(coords))
        info = {
            "num_tokens": num_time_patches * channels,
            "num_time_patches": num_time_patches,
            "num_channels": channels,
            "effective_length": t_eff,
        }
        return token, info


class EEGPatchSocialForceClassifier(nn.Module):
    """Raw EEG classifier: patch embedding + spatiotemporal encoding + SocialForce blocks."""

    def __init__(
        self,
        num_classes: int,
        max_tokens: int,
        patch_size: int = 100,
        patch_stride: int = 100,
        d_model: int = 256,
        n_heads: int = 8,
        n_layers: int = 2,
        d_ff: int = 512,
        q_dim: int = 64,
        c_dim: int = 64,
        social_steps: int = 4,
        dt: float = 0.25,
        dropout: float = 0.1,
        variant: str = "closed_form",
        use_cls_token: bool = True,
        pad_to_full_patch: bool = True,
        normalize_patch: bool = True,
        **social_kwargs: Any,
    ) -> None:
        super().__init__()
        self.variant = variant
        self.use_cls_token = bool(use_cls_token)
        self.tokenizer = EEGPatchTokenizer(
            patch_size=patch_size,
            patch_stride=patch_stride,
            d_model=d_model,
            dropout=dropout,
            pad_to_full_patch=pad_to_full_patch,
            normalize_patch=normalize_patch,
        )

        self.sf_cfg = SocialForceConfig(
            input_dim=d_model,
            num_classes=num_classes,
            seq_len=int(max_tokens),
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            d_ff=d_ff,
            q_dim=q_dim,
            c_dim=c_dim,
            social_steps=social_steps,
            dt=dt,
            dropout=dropout,
            use_cls_token=use_cls_token,
            use_pos_embedding=False,
            **social_kwargs,
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model)) if self.use_cls_token else None
        self.blocks = nn.ModuleList([SocialForceBlock(self.sf_cfg, variant=variant) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )
        self._init_parameters()

    def _init_parameters(self) -> None:
        if self.cls_token is not None:
            nn.init.normal_(self.cls_token, std=0.02)

    def forward(self, x_bct: Tensor) -> Tuple[Tensor, Dict[str, Any]]:
        h, token_info = self.tokenizer(x_bct)
        if h.shape[1] > self.sf_cfg.seq_len:
            raise ValueError(
                f"Token count {h.shape[1]} exceeds max_tokens={self.sf_cfg.seq_len}. "
                "Increase max_tokens or reduce channels/time length."
            )

        bsz = h.shape[0]
        if self.cls_token is not None:
            h = torch.cat([self.cls_token.expand(bsz, -1, -1), h], dim=1)

        aux_items = []
        for block in self.blocks:
            h, aux = block(h)
            aux_items.append(aux)

        h = self.norm(h)
        pooled = h[:, 0] if self.cls_token is not None else h.mean(dim=1)
        logits = self.head(pooled)

        aux = merge_aux(aux_items)
        if self.sf_cfg.compute_diagnostics:
            aux.update(representation_diagnostics(h, has_cls_token=self.cls_token is not None))
        aux.update({
            "num_tokens": h.new_tensor(float(token_info["num_tokens"])).detach(),
            "num_time_patches": h.new_tensor(float(token_info["num_time_patches"])).detach(),
            "num_channels": h.new_tensor(float(token_info["num_channels"])).detach(),
            "effective_length": h.new_tensor(float(token_info["effective_length"])).detach(),
        })
        return logits, aux


if __name__ == "__main__":
    x = torch.randn(2, 6, 3000)
    for variant in ["closed_form", "iterative"]:
        model = EEGPatchSocialForceClassifier(
            num_classes=5,
            max_tokens=6 * 30,
            variant=variant,
            d_model=64,
            n_heads=4,
            n_layers=1,
            d_ff=128,
            q_dim=32,
            c_dim=32,
        )
        y, aux = model(x)
        print(variant, y.shape, int(aux["num_tokens"].item()))
