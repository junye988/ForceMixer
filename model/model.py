from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .layers import SocialForceBlock, SocialForceConfig, merge_aux
from .tokenizer import EEGPatchTokenizer


def _light_representation_diagnostics(h: Tensor) -> Dict[str, Tensor]:
    """Cheap patch-token diagnostics; there is no CLS token to remove."""
    bsz, n_tokens, _ = h.shape
    eps = 1e-6

    normalized = F.normalize(h, dim=-1)
    cosine = torch.matmul(normalized, normalized.transpose(1, 2)).clamp(-1.0, 1.0)
    mask = 1.0 - torch.eye(n_tokens, device=h.device, dtype=h.dtype).view(1, n_tokens, n_tokens)
    denom = mask.sum() * bsz + eps

    mean_cosine = (cosine * mask).sum() / denom
    pair_dist = (2.0 - 2.0 * cosine).clamp_min(0.0).sqrt()
    mean_pair_dist = (pair_dist * mask).sum() / denom
    crowd_fraction = (((cosine > 0.85).to(h.dtype)) * mask).sum() / denom
    return {
        "hidden_mean_cosine": mean_cosine.detach(),
        "hidden_pair_dist": mean_pair_dist.detach(),
        "hidden_crowd_fraction": crowd_fraction.detach(),
    }


class GatedValueSocialForceBlock(nn.Module):
    """SocialForce block plus a weak, learnable direct value-mixing bypass."""

    def __init__(
        self,
        sf_cfg: SocialForceConfig,
        variant: str = "closed_form",
        value_bypass_init: float = 0.05,
        value_bypass_dropout: Optional[float] = None,
    ) -> None:
        super().__init__()
        self.social_block = SocialForceBlock(sf_cfg, variant=variant)
        bypass_dropout = sf_cfg.dropout if value_bypass_dropout is None else float(value_bypass_dropout)

        self.value_norm = nn.LayerNorm(sf_cfg.d_model)
        self.value_attn = nn.MultiheadAttention(
            embed_dim=sf_cfg.d_model,
            num_heads=sf_cfg.n_heads,
            dropout=bypass_dropout,
            batch_first=True,
        )
        self.value_dropout = nn.Dropout(bypass_dropout)

        init = min(max(float(value_bypass_init), 1e-4), 1.0 - 1e-4)
        self.value_gate_logit = nn.Parameter(
            torch.tensor(math.log(init / (1.0 - init)), dtype=torch.float32)
        )

    def forward(self, x: Tensor) -> Tuple[Tensor, Dict[str, Tensor]]:
        # The value path reads the same patch-only input as the SocialForce path.
        bypass_source = x
        h, aux = self.social_block(x)

        z = self.value_norm(bypass_source)
        value_update, _ = self.value_attn(z, z, z, need_weights=False)
        gate = torch.sigmoid(self.value_gate_logit)
        h = h + gate * self.value_dropout(value_update)

        aux = dict(aux)
        aux["value_gate"] = gate.detach()
        aux["value_update_norm"] = value_update.norm(dim=-1).mean().detach()
        return h, aux


class EEGPatchSocialForceGatedValueQueryPoolClassifier(nn.Module):
    """Patch-only SocialForce classifier with final-layer learned-query pooling.

    The learnable pooling query is never appended to the patch sequence. It does
    not participate in SocialForce attraction, repulsion, confidence, distance
    scaling, or the gated value bypass. After the last block, it performs one
    REVE-style dot-product attention pooling operation over the final patch tokens.
    """

    def __init__(
        self,
        num_classes: int,
        max_tokens: int,
        patch_size: int = 100,
        patch_stride: int = 100,
        d_model: int = 256,
        n_heads: int = 8,
        n_layers: int = 4,
        d_ff: int = 512,
        q_dim: int = 64,
        c_dim: int = 64,
        social_steps: int = 4,
        dt: float = 0.25,
        dropout: float = 0.1,
        variant: str = "closed_form",
        pad_to_full_patch: bool = True,
        normalize_patch: bool = True,
        value_bypass_init: float = 0.05,
        value_bypass_dropout: Optional[float] = None,
        pool_query_init_std: float = 0.02,
        pool_head_dropout: Optional[float] = None,
        **social_kwargs: Any,
    ) -> None:
        super().__init__()
        self.variant = variant
        self.tokenizer = EEGPatchTokenizer(
            patch_size=patch_size,
            patch_stride=patch_stride,
            d_model=d_model,
            dropout=dropout,
            pad_to_full_patch=pad_to_full_patch,
            normalize_patch=normalize_patch,
        )

        # use_cls_token=False is structural, not a run-time option in this model.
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
            use_cls_token=False,
            use_pos_embedding=False,
            compute_diagnostics=False,
            **social_kwargs,
        )
        self.blocks = nn.ModuleList(
            [
                GatedValueSocialForceBlock(
                    self.sf_cfg,
                    variant=variant,
                    value_bypass_init=value_bypass_init,
                    value_bypass_dropout=value_bypass_dropout,
                )
                for _ in range(n_layers)
            ]
        )

        self.final_token_norm = nn.LayerNorm(d_model)
        self.pool_query = nn.Parameter(torch.empty(1, 1, d_model))
        head_dropout = dropout if pool_head_dropout is None else float(pool_head_dropout)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(head_dropout),
            nn.Linear(d_model, num_classes),
        )
        nn.init.normal_(self.pool_query, mean=0.0, std=float(pool_query_init_std))

    def _query_pool(self, h: Tensor) -> Tuple[Tensor, Tensor]:
        """Pool final-layer patch tokens with one learned query and no QKV projections."""
        query = self.pool_query.to(dtype=h.dtype).expand(h.shape[0], -1, -1)
        scores = torch.matmul(query, h.transpose(1, 2)) / math.sqrt(h.shape[-1])
        weights = torch.softmax(scores, dim=-1)
        pooled = torch.matmul(weights, h).squeeze(1)
        return pooled, weights

    def forward(
        self,
        x_bct: Tensor,
        return_pool_attention: bool = False,
    ) -> Tuple[Tensor, Dict[str, Any]]:
        h, token_info = self.tokenizer(x_bct)
        if h.shape[1] > self.sf_cfg.seq_len:
            raise ValueError(
                f"Token count {h.shape[1]} exceeds max_tokens={self.sf_cfg.seq_len}. "
                "Increase max_tokens or reduce channels/time length."
            )

        aux_items = []
        for block in self.blocks:
            h, aux = block(h)
            aux_items.append(aux)

        # Only the final-layer patch tokens are exposed to the pooling query.
        h = self.final_token_norm(h)
        pooled, pool_attention = self._query_pool(h)
        logits = self.head(pooled)

        aux = merge_aux(aux_items)
        aux.update(_light_representation_diagnostics(h))

        eps = 1e-6
        attention = pool_attention.squeeze(1)
        entropy = -(attention * (attention + eps).log()).sum(dim=-1)
        normalized_entropy = entropy / math.log(max(attention.shape[-1], 2))
        aux.update(
            {
                "num_tokens": h.new_tensor(float(token_info["num_tokens"])).detach(),
                "num_time_patches": h.new_tensor(float(token_info["num_time_patches"])).detach(),
                "num_channels": h.new_tensor(float(token_info["num_channels"])).detach(),
                "effective_length": h.new_tensor(float(token_info["effective_length"])).detach(),
                "pool_attention_entropy": normalized_entropy.mean().detach(),
                "pool_effective_tokens": entropy.exp().mean().detach(),
                "pool_max_weight": attention.max(dim=-1).values.mean().detach(),
                "pool_query_norm": self.pool_query.norm(dim=-1).mean().detach(),
                "pooled_norm": pooled.norm(dim=-1).mean().detach(),
            }
        )
        if return_pool_attention:
            aux["pool_attention"] = pool_attention.detach()
        return logits, aux


if __name__ == "__main__":
    x = torch.randn(2, 4, 3000)
    model = EEGPatchSocialForceGatedValueQueryPoolClassifier(
        num_classes=5,
        max_tokens=120,
        d_model=64,
        n_heads=4,
        n_layers=1,
        d_ff=128,
        q_dim=32,
        c_dim=32,
    )
    y, info = model(x, return_pool_attention=True)
    print(y.shape, info["pool_attention"].shape, int(info["num_tokens"].item()))
