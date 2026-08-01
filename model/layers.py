from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple, Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass
class SocialForceConfig:
    # Input/models shape. seq_len is the maximum number of non-CLS tokens.
    input_dim: int = 16
    num_classes: int = 2
    seq_len: int = 200
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 256
    q_dim: int = 64
    c_dim: int = 64

    # Social dynamics.
    social_steps: int = 4
    dt: float = 0.25
    dropout: float = 0.1
    use_cls_token: bool = True
    use_pos_embedding: bool = True

    use_drive: bool = True
    use_attraction: bool = True
    use_repulsion: bool = True
    use_damping: bool = True
    use_boundary_force: bool = False

    q_semantic_scale_init: float = 0.10
    goal_delta_scale: float = 1.00

    # Bounded confidence C_ij.
    confidence_quantile: float = 0.30
    confidence_temperature: float = 0.08
    symmetric_confidence: bool = True

    # Redundancy-aware personal space.
    distance_quantile: float = 0.15
    radius_gamma: float = 1.00
    redundancy_radius_scale: float = 0.75
    decay_beta: float = 0.50
    repulsion_chunk_size: int = 64

    # Positive physical coefficients.
    min_mass: float = 0.05
    min_damping: float = 0.01
    min_goal_k: float = 0.01
    min_repulsion: float = 0.01
    min_attraction_sigma: float = 0.05
    boundary_radius: float = 6.0
    boundary_strength: float = 0.05
    eps: float = 1e-6

    # Optional auxiliary losses. Default training can use task loss only.
    enable_energy_loss: bool = False
    enable_crowd_loss: bool = False
    enable_damp_loss: bool = False
    enable_radius_loss: bool = False
    lambda_energy: float = 0.0
    lambda_crowd: float = 0.0
    lambda_damp: float = 0.0
    lambda_radius: float = 0.0

    collect_dynamics: bool = False
    compute_diagnostics: bool = True


def _positive(raw: Tensor, minimum: float) -> Tensor:
    return minimum + F.softplus(raw)


def _deterministic_algorithms_enabled() -> bool:
    query = getattr(torch, "are_deterministic_algorithms_enabled", None)
    return bool(query()) if query is not None else False


def _linear_quantile_order_statistic(values: Tensor, quantile: float) -> Tensor:
    """Exact scalar linear quantile without CUDA ``torch.quantile`` limits.

    ``torch.quantile`` with its default ``interpolation='linear'`` sorts a
    flattened tensor and interpolates at ``q * (n - 1)``. We select the same
    bracketing order statistics directly, avoiding the CUDA quantile kernel's
    input-size guard. Strict deterministic runs use ``sort``; ordinary runs use
    the lower-memory ``kthvalue`` path. Callers pass detached statistics.
    """

    q = float(quantile)
    if not math.isfinite(q) or not 0.0 <= q <= 1.0:
        raise ValueError(f"quantile must be finite and in [0,1], got {quantile!r}")
    flat = values.reshape(-1).float().contiguous()
    count = int(flat.numel())
    if count == 0:
        raise ValueError("Cannot compute a quantile of an empty tensor")

    if count <= 2**24:
        # Match torch.quantile exactly on its supported float32 range: its
        # Python scalar q is converted to the input dtype before rank math.
        rank = float(
            (torch.tensor(q, dtype=torch.float32) * float(count - 1)).item()
        )
    else:
        # torch.quantile rejects this range; extend the same formula with a
        # precise Python rank instead of failing only because of its API guard.
        rank = q * float(count - 1)
    lower_index = int(math.floor(rank))
    upper_index = int(math.ceil(rank))
    if _deterministic_algorithms_enabled():
        ordered = torch.sort(flat).values
        lower = ordered[lower_index]
        if upper_index == lower_index:
            result = lower
        else:
            upper = ordered[upper_index]
            result = torch.lerp(lower, upper, rank - float(lower_index))
    else:
        lower = torch.kthvalue(flat, lower_index + 1).values
        if upper_index == lower_index:
            result = lower
        else:
            upper = torch.kthvalue(flat, upper_index + 1).values
            result = torch.lerp(lower, upper, rank - float(lower_index))
    # Match torch.quantile: a NaN anywhere in the reduced input yields NaN.
    return torch.where(torch.isnan(flat).any(), flat.new_tensor(float("nan")), result)


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class RelationScoreOnlyAttention(nn.Module):
    """QK-only relation score. It estimates who interacts with whom, but does not mix values."""

    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h: Tensor) -> Tensor:
        bsz, n_tokens, d_model = h.shape
        q = self.q_proj(h).view(bsz, n_tokens, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(bsz, n_tokens, self.n_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        diag = torch.eye(n_tokens, device=h.device, dtype=torch.bool).view(1, 1, n_tokens, n_tokens)
        scores = scores.masked_fill(diag, -1e4)
        alpha = torch.softmax(scores, dim=-1)
        alpha = self.dropout(alpha).mean(dim=1)
        pair_mask = 1.0 - torch.eye(n_tokens, device=h.device, dtype=h.dtype).view(1, n_tokens, n_tokens)
        alpha = alpha * pair_mask
        return alpha / (alpha.sum(dim=-1, keepdim=True) + 1e-6)


class _BaseSocialForceLayer(nn.Module):
    """Shared variables for iterative and closed-form social-force layers."""

    def __init__(self, cfg: SocialForceConfig) -> None:
        super().__init__()
        self.cfg = cfg
        total_len = cfg.seq_len + (1 if cfg.use_cls_token else 0)
        self.social_anchor = nn.Parameter(torch.randn(1, total_len, cfg.q_dim) * 0.02)
        self.q_delta = nn.Linear(cfg.d_model, cfg.q_dim)
        self.q_norm = nn.LayerNorm(cfg.q_dim)
        self.goal_delta = nn.Sequential(
            nn.Linear(cfg.d_model * 2, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, cfg.q_dim),
        )

        self.relation_scorer = RelationScoreOnlyAttention(cfg.d_model, cfg.n_heads, cfg.dropout)
        self.confidence_proj = nn.Linear(cfg.d_model, cfg.c_dim, bias=False)
        self.attraction_proj = nn.Linear(cfg.q_dim, cfg.q_dim, bias=False)

        self.write_q = nn.Linear(cfg.q_dim, cfg.d_model, bias=False)
        self.write_v = nn.Linear(cfg.q_dim, cfg.d_model, bias=False)
        self.write_e = nn.Linear(cfg.q_dim, cfg.d_model, bias=False)

        self.raw_q_semantic_scale = nn.Parameter(torch.tensor(cfg.q_semantic_scale_init))
        self.raw_mass = nn.Parameter(torch.tensor(0.0))
        self.raw_damping = nn.Parameter(torch.tensor(-1.0))
        self.raw_goal_k = nn.Parameter(torch.tensor(0.0))
        self.raw_repulsion = nn.Parameter(torch.tensor(-1.0))
        self.raw_attraction_sigma = nn.Parameter(torch.tensor(0.0))

        self.redundancy_midpoint = nn.Parameter(torch.tensor(0.35))
        self.redundancy_tau = nn.Parameter(torch.tensor(0.20))
        self.alpha_q = nn.Parameter(torch.tensor(0.10))
        self.alpha_v = nn.Parameter(torch.tensor(0.10))
        self.alpha_e = nn.Parameter(torch.tensor(0.10))

    def _pair_mask(self, n_tokens: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        return 1.0 - torch.eye(n_tokens, device=device, dtype=dtype).view(1, n_tokens, n_tokens)

    def _initial_position(self, h: Tensor) -> Tensor:
        if h.shape[1] > self.social_anchor.shape[1]:
            raise ValueError(
                f"Token length {h.shape[1]} exceeds configured maximum {self.social_anchor.shape[1]}. "
                "Increase cfg.seq_len."
            )
        anchor = self.social_anchor[:, : h.shape[1]]
        semantic_scale = self.raw_q_semantic_scale.clamp(0.0, 2.0)
        return self.q_norm(anchor + semantic_scale * torch.tanh(self.q_delta(h)))

    def _goal_features(self, h: Tensor) -> Tensor:
        if self.cfg.use_cls_token:
            context = h[:, :1].expand(-1, h.shape[1], -1)
        else:
            context = h.mean(dim=1, keepdim=True).expand(-1, h.shape[1], -1)
        return torch.cat([h, context], dim=-1)

    def _bounded_confidence(self, h: Tensor, pair_mask: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        cfg = self.cfg
        u = F.normalize(self.confidence_proj(h), dim=-1)
        cosine = torch.matmul(u, u.transpose(1, 2)).clamp(-1.0, 1.0)
        semantic_dist = (1.0 - cosine).clamp_min(0.0)
        n_tokens = h.shape[1]
        if n_tokens <= 1:
            return torch.zeros_like(semantic_dist), semantic_dist, torch.zeros_like(semantic_dist[..., :1])

        masked = semantic_dist.detach().masked_fill(pair_mask <= 0, float("inf"))
        kth = max(0, min(n_tokens - 2, math.ceil(cfg.confidence_quantile * (n_tokens - 1)) - 1))
        if _deterministic_algorithms_enabled():
            epsilon = torch.sort(masked, dim=-1).values[
                ..., kth : kth + 1
            ].clamp_min(cfg.eps)
        else:
            epsilon = torch.kthvalue(
                masked, kth + 1, dim=-1, keepdim=True
            ).values.clamp_min(cfg.eps)
        directed = torch.sigmoid((epsilon - semantic_dist) / cfg.confidence_temperature) * pair_mask
        if cfg.symmetric_confidence:
            confidence = torch.sqrt((directed * directed.transpose(1, 2)).clamp_min(0.0) + cfg.eps) * pair_mask
        else:
            confidence = directed
        return confidence, semantic_dist, epsilon.detach()

    def _content_redundancy(self, h: Tensor) -> Tensor:
        normalized = F.normalize(h, dim=-1)
        cosine = torch.matmul(normalized, normalized.transpose(1, 2)).clamp(-1.0, 1.0)
        tau = self.redundancy_tau.abs().clamp_min(0.02)
        return torch.sigmoid((cosine - self.redundancy_midpoint) / tau)

    def _distance_scale(self, dist: Tensor, pair_mask: Tensor) -> Tensor:
        values = dist.detach()[pair_mask.expand_as(dist) > 0]
        if values.numel() == 0:
            return dist.new_tensor(1.0)
        return (
            _linear_quantile_order_statistic(values, self.cfg.distance_quantile)
            .to(dist.dtype)
            .clamp_min(self.cfg.eps)
        )

    def _repulsion_force_chunked(
        self,
        q: Tensor,
        dist: Tensor,
        redundancy: Tensor,
        personal_radius: Tensor,
        decay: Tensor,
        pair_mask: Tensor,
        repulsion_k: Tensor,
    ) -> Tensor:
        cfg = self.cfg
        chunks = []
        n_tokens = q.shape[1]
        chunk_size = max(1, cfg.repulsion_chunk_size)
        for start in range(0, n_tokens, chunk_size):
            end = min(start + chunk_size, n_tokens)
            diff = q[:, start:end, None, :] - q[:, None, :, :]
            dist_chunk = dist[:, start:end, :].unsqueeze(-1)
            direction = diff / (dist_chunk + cfg.eps)
            exponent = ((personal_radius[:, start:end, :] - dist[:, start:end, :]) / decay).clamp(min=-8.0, max=6.0)
            scale = redundancy[:, start:end, :].unsqueeze(-1) * repulsion_k * torch.exp(exponent).unsqueeze(-1)
            mask = pair_mask[:, start:end, :].unsqueeze(-1)
            chunks.append((scale * direction * mask).sum(dim=2) / max(n_tokens - 1, 1))
        return torch.cat(chunks, dim=1)

    def _common_fields(self, h: Tensor) -> Dict[str, Tensor]:
        cfg = self.cfg
        bsz, n_tokens, _ = h.shape
        dtype, device = h.dtype, h.device
        pair_mask = self._pair_mask(n_tokens, device, dtype)

        q0 = self._initial_position(h)
        goal = q0 + cfg.goal_delta_scale * torch.tanh(self.goal_delta(self._goal_features(h)))
        alpha = self.relation_scorer(h)
        confidence, semantic_dist, epsilon = self._bounded_confidence(h, pair_mask)
        redundancy = self._content_redundancy(h) * pair_mask

        initial_dist = torch.cdist(q0.detach(), q0.detach()).clamp_min(cfg.eps)
        scale = self._distance_scale(initial_dist, pair_mask)
        personal_radius = cfg.radius_gamma * scale * (1.0 + cfg.redundancy_radius_scale * redundancy)
        decay = (cfg.decay_beta * scale).clamp_min(cfg.eps)

        return {
            "q0": q0,
            "goal": goal,
            "alpha": alpha,
            "confidence": confidence,
            "semantic_dist": semantic_dist,
            "epsilon": epsilon,
            "redundancy": redundancy,
            "initial_dist": initial_dist,
            "scale": scale,
            "personal_radius": personal_radius,
            "decay": decay,
            "pair_mask": pair_mask,
            "mass": _positive(self.raw_mass, cfg.min_mass),
            "damping": _positive(self.raw_damping, cfg.min_damping),
            "goal_k": _positive(self.raw_goal_k, cfg.min_goal_k),
            "repulsion_k": _positive(self.raw_repulsion, cfg.min_repulsion),
            "attraction_sigma": _positive(self.raw_attraction_sigma, cfg.min_attraction_sigma) * scale,
            "bsz_tensor": h.new_tensor(float(bsz)),
        }

    def _write_back(self, delta_q: Tensor, velocity: Tensor, goal_residual: Tensor) -> Tensor:
        return (
            self.alpha_q * self.write_q(delta_q)
            + self.alpha_v * self.write_v(velocity)
            + self.alpha_e * self.write_e(goal_residual)
        )


class ClosedFormSocialForceLayer(_BaseSocialForceLayer):
    """Frozen-field steady-state update: build the social field at q0 and solve one force balance."""

    def forward(self, h: Tensor) -> Tuple[Tensor, Dict[str, Tensor]]:
        cfg = self.cfg
        f = self._common_fields(h)
        q0, goal = f["q0"], f["goal"]
        alpha, confidence, redundancy = f["alpha"], f["confidence"], f["redundancy"]
        dist0 = torch.cdist(q0, q0).clamp_min(cfg.eps)
        pair_mask = f["pair_mask"]
        bsz, n_tokens = q0.shape[0], q0.shape[1]

        mass, damping = f["mass"], f["damping"]
        goal_k, repulsion_k = f["goal_k"], f["repulsion_k"]
        attraction_sigma = f["attraction_sigma"]
        personal_radius, decay = f["personal_radius"], f["decay"]

        tau = max(float(max(cfg.social_steps, 1)) * float(cfg.dt), cfg.eps)
        beta = mass / (tau * tau)
        if cfg.use_damping:
            beta = beta + damping / tau

        if cfg.use_drive:
            k_g = goal_k.view(1, 1, 1)
            t_g = goal
            drive_force0 = k_g * (t_g - q0)
        else:
            k_g = q0.new_zeros(1, 1, 1)
            t_g = q0
            drive_force0 = torch.zeros_like(q0)

        if cfg.use_attraction:
            distance_gate = torch.exp(-dist0.square() / (2.0 * attraction_sigma.square() + cfg.eps))
            att_weight = alpha * confidence * distance_gate * pair_mask
            wq0 = self.attraction_proj(q0)
            attraction_force0 = torch.bmm(att_weight, wq0) - att_weight.sum(dim=-1, keepdim=True) * wq0
            k_a = att_weight.sum(dim=-1, keepdim=True).clamp_min(0.0)
            t_a = q0 + attraction_force0 / (k_a + cfg.eps)
        else:
            attraction_force0 = torch.zeros_like(q0)
            k_a = q0.new_zeros(bsz, n_tokens, 1)
            t_a = q0

        if cfg.use_repulsion:
            repulsion_force0 = self._repulsion_force_chunked(
                q=q0,
                dist=dist0,
                redundancy=redundancy,
                personal_radius=personal_radius,
                decay=decay,
                pair_mask=pair_mask,
                repulsion_k=repulsion_k,
            )
            exponent = ((personal_radius - dist0) / decay).clamp(min=-8.0, max=6.0)
            rep_weight = redundancy * torch.exp(exponent) * pair_mask
            k_r = repulsion_k.view(1, 1, 1) * rep_weight.sum(dim=-1, keepdim=True) / max(n_tokens - 1, 1)
            t_r = q0 + repulsion_force0 / (k_r + cfg.eps)
        else:
            repulsion_force0 = torch.zeros_like(q0)
            k_r = q0.new_zeros(bsz, n_tokens, 1)
            t_r = q0

        if cfg.use_boundary_force:
            q_norm = q0.norm(dim=-1, keepdim=True).clamp_min(cfg.eps)
            overflow = F.relu(q_norm - cfg.boundary_radius)
            boundary_force0 = -cfg.boundary_strength * overflow * q0 / q_norm
            k_b = cfg.boundary_strength * (overflow / q_norm).clamp_min(0.0)
            t_b = q0 + boundary_force0 / (k_b + cfg.eps)
        else:
            boundary_force0 = torch.zeros_like(q0)
            k_b = q0.new_zeros(bsz, n_tokens, 1)
            t_b = q0

        beta_b = beta.view(1, 1, 1)
        denom = beta_b + k_g + k_a + k_r + k_b
        q_star = (beta_b * q0 + k_g * t_g + k_a * t_a + k_r * t_r + k_b * t_b) / denom.clamp_min(cfg.eps)

        delta_q = q_star - q0
        pseudo_v = delta_q / tau
        goal_residual = goal - q_star
        update = self._write_back(delta_q, pseudo_v, goal_residual)

        dist_star = torch.cdist(q_star, q_star).clamp_min(cfg.eps)
        denom_pairs = pair_mask.sum() * bsz + cfg.eps
        crowd = F.relu(personal_radius - dist_star).square() * pair_mask
        kinetic = 0.5 * mass * pseudo_v.square().sum(dim=-1).mean()
        goal_energy = 0.5 * goal_k * (q_star - goal).square().sum(dim=-1).mean()
        balance = (
            beta_b * (q0 - q_star)
            + k_g * (t_g - q_star)
            + k_a * (t_a - q_star)
            + k_r * (t_r - q_star)
            + k_b * (t_b - q_star)
        )
        force0 = drive_force0 + attraction_force0 + repulsion_force0 + boundary_force0

        aux: Dict[str, Any] = {
            "energy_loss": kinetic + goal_energy,
            "crowd_loss": crowd.sum() / denom_pairs,
            "damp_loss": damping * pseudo_v.square().sum(dim=-1).mean(),
            "radius_loss": F.relu(q_star.norm(dim=-1) - cfg.boundary_radius).square().mean(),
            "avg_pair_dist": (dist_star * pair_mask).sum().detach() / denom_pairs,
            "crowd_fraction": ((dist_star < personal_radius).to(h.dtype) * pair_mask).sum().detach() / denom_pairs,
            "relation_entropy": relation_entropy(alpha).detach(),
            "confidence_mean": (confidence * pair_mask).sum().detach() / denom_pairs,
            "confidence_entropy": binary_entropy(confidence, pair_mask).detach(),
            "distance_scale": f["scale"].detach(),
            "semantic_epsilon": f["epsilon"].mean().detach(),
            "mass": mass.detach(),
            "damping": damping.detach(),
            "goal_k": goal_k.detach(),
            "repulsion_k": repulsion_k.detach(),
            "steady_beta": beta.detach(),
            "balance_error": balance.norm(dim=-1).mean().detach(),
            "delta_q_norm": delta_q.norm(dim=-1).mean().detach(),
            "pseudo_v_norm": pseudo_v.norm(dim=-1).mean().detach(),
            "drive_force_norm": drive_force0.norm(dim=-1).mean().detach(),
            "attraction_force_norm": attraction_force0.norm(dim=-1).mean().detach(),
            "repulsion_force_norm": repulsion_force0.norm(dim=-1).mean().detach(),
            "boundary_force_norm": boundary_force0.norm(dim=-1).mean().detach(),
            "total_force0_norm": force0.norm(dim=-1).mean().detach(),
        }
        if cfg.collect_dynamics:
            zero_v = torch.zeros_like(q0)
            aux["dynamics"] = {
                "q": torch.stack([q0.detach(), q_star.detach()], dim=1),
                "v": torch.stack([zero_v.detach(), pseudo_v.detach()], dim=1),
                "pair_dist": torch.stack([dist0.detach(), dist_star.detach()], dim=1),
                "alpha": alpha.detach(),
                "confidence": confidence.detach(),
                "semantic_dist": f["semantic_dist"].detach(),
                "redundancy": redundancy.detach(),
                "goal": goal.detach(),
                "q0": q0.detach(),
                "q_star": q_star.detach(),
            }
        return update, aux


class IterativeSocialForceLayer(_BaseSocialForceLayer):
    """Explicit S-step social-force rollout used as an interpretable/heavy baseline."""

    def forward(self, h: Tensor) -> Tuple[Tensor, Dict[str, Tensor]]:
        cfg = self.cfg
        f = self._common_fields(h)
        q0, goal = f["q0"], f["goal"]
        q = q0
        v = torch.zeros_like(q)
        alpha, confidence, redundancy = f["alpha"], f["confidence"], f["redundancy"]
        pair_mask = f["pair_mask"]
        personal_radius, decay = f["personal_radius"], f["decay"]
        mass, damping = f["mass"], f["damping"]
        goal_k, repulsion_k = f["goal_k"], f["repulsion_k"]
        attraction_sigma = f["attraction_sigma"]
        bsz = h.shape[0]

        energy_loss = h.new_tensor(0.0)
        crowd_loss = h.new_tensor(0.0)
        damp_loss = h.new_tensor(0.0)
        radius_loss = h.new_tensor(0.0)
        avg_dist_acc = h.new_tensor(0.0)
        crowd_fraction_acc = h.new_tensor(0.0)

        dynamics = None
        if cfg.collect_dynamics:
            dynamics = {
                "q": [q.detach()],
                "v": [v.detach()],
                "drive_norm": [],
                "attraction_norm": [],
                "repulsion_norm": [],
                "boundary_norm": [],
                "total_force_norm": [],
                "pair_dist": [],
            }

        for _ in range(max(1, cfg.social_steps)):
            dist = torch.cdist(q, q).clamp_min(cfg.eps)
            drive_force = goal_k * (goal - q) if cfg.use_drive else torch.zeros_like(q)

            if cfg.use_attraction:
                distance_gate = torch.exp(-dist.square() / (2.0 * attraction_sigma.square() + cfg.eps))
                att_weight = alpha * confidence * distance_gate * pair_mask
                wq = self.attraction_proj(q)
                attraction_force = torch.bmm(att_weight, wq) - att_weight.sum(dim=-1, keepdim=True) * wq
            else:
                attraction_force = torch.zeros_like(q)

            if cfg.use_repulsion:
                repulsion_force = self._repulsion_force_chunked(
                    q=q,
                    dist=dist,
                    redundancy=redundancy,
                    personal_radius=personal_radius,
                    decay=decay,
                    pair_mask=pair_mask,
                    repulsion_k=repulsion_k,
                )
            else:
                repulsion_force = torch.zeros_like(q)

            if cfg.use_boundary_force:
                q_norm = q.norm(dim=-1, keepdim=True).clamp_min(cfg.eps)
                overflow = F.relu(q_norm - cfg.boundary_radius)
                boundary_force = -cfg.boundary_strength * overflow * q / q_norm
            else:
                boundary_force = torch.zeros_like(q)

            force = drive_force + attraction_force + repulsion_force + boundary_force
            accel = force / mass
            v = (v + cfg.dt * accel) / (1.0 + cfg.dt * damping / mass) if cfg.use_damping else v + cfg.dt * accel
            q = q + cfg.dt * v

            kinetic = 0.5 * mass * v.square().sum(dim=-1).mean()
            goal_energy = 0.5 * goal_k * (q - goal).square().sum(dim=-1).mean()
            energy_loss = energy_loss + kinetic + goal_energy
            damp_loss = damp_loss + damping * v.square().sum(dim=-1).mean()
            crowd = F.relu(personal_radius - dist).square() * pair_mask
            denom_pairs = pair_mask.sum() * bsz + cfg.eps
            crowd_loss = crowd_loss + crowd.sum() / denom_pairs
            radius_loss = radius_loss + F.relu(q.norm(dim=-1) - cfg.boundary_radius).square().mean()
            avg_dist_acc = avg_dist_acc + (dist * pair_mask).sum() / denom_pairs
            crowd_fraction_acc = crowd_fraction_acc + ((dist < personal_radius).to(h.dtype) * pair_mask).sum() / denom_pairs

            if dynamics is not None:
                dynamics["drive_norm"].append(drive_force.norm(dim=-1).detach())
                dynamics["attraction_norm"].append(attraction_force.norm(dim=-1).detach())
                dynamics["repulsion_norm"].append(repulsion_force.norm(dim=-1).detach())
                dynamics["boundary_norm"].append(boundary_force.norm(dim=-1).detach())
                dynamics["total_force_norm"].append(force.norm(dim=-1).detach())
                dynamics["pair_dist"].append(dist.detach())
                dynamics["q"].append(q.detach())
                dynamics["v"].append(v.detach())

        steps = float(max(1, cfg.social_steps))
        delta_q = q - q0
        goal_residual = goal - q
        update = self._write_back(delta_q, v, goal_residual)
        denom_pairs = pair_mask.sum() * bsz + cfg.eps

        aux: Dict[str, Any] = {
            "energy_loss": energy_loss / steps,
            "crowd_loss": crowd_loss / steps,
            "damp_loss": damp_loss / steps,
            "radius_loss": radius_loss / steps,
            "avg_pair_dist": (avg_dist_acc / steps).detach(),
            "crowd_fraction": (crowd_fraction_acc / steps).detach(),
            "relation_entropy": relation_entropy(alpha).detach(),
            "confidence_mean": (confidence * pair_mask).sum().detach() / denom_pairs,
            "confidence_entropy": binary_entropy(confidence, pair_mask).detach(),
            "distance_scale": f["scale"].detach(),
            "semantic_epsilon": f["epsilon"].mean().detach(),
            "mass": mass.detach(),
            "damping": damping.detach(),
            "goal_k": goal_k.detach(),
            "repulsion_k": repulsion_k.detach(),
            "delta_q_norm": delta_q.norm(dim=-1).mean().detach(),
            "pseudo_v_norm": v.norm(dim=-1).mean().detach(),
        }
        if dynamics is not None:
            aux["dynamics"] = {
                "q": torch.stack(dynamics["q"], dim=1),
                "v": torch.stack(dynamics["v"], dim=1),
                "drive_norm": torch.stack(dynamics["drive_norm"], dim=1),
                "attraction_norm": torch.stack(dynamics["attraction_norm"], dim=1),
                "repulsion_norm": torch.stack(dynamics["repulsion_norm"], dim=1),
                "boundary_norm": torch.stack(dynamics["boundary_norm"], dim=1),
                "total_force_norm": torch.stack(dynamics["total_force_norm"], dim=1),
                "pair_dist": torch.stack(dynamics["pair_dist"], dim=1),
                "alpha": alpha.detach(),
                "confidence": confidence.detach(),
                "semantic_dist": f["semantic_dist"].detach(),
                "redundancy": redundancy.detach(),
                "goal": goal.detach(),
                "q0": q0.detach(),
            }
        return update, aux


class SocialForceBlock(nn.Module):
    def __init__(self, cfg: SocialForceConfig, variant: str = "closed_form") -> None:
        super().__init__()
        self.force_norm = nn.LayerNorm(cfg.d_model)
        if variant in {"closed_form", "closed", "steady"}:
            self.social_force = ClosedFormSocialForceLayer(cfg)
        elif variant in {"iterative", "rollout", "euler"}:
            self.social_force = IterativeSocialForceLayer(cfg)
        else:
            raise ValueError("variant must be 'closed_form' or 'iterative'")
        self.ffn_norm = nn.LayerNorm(cfg.d_model)
        self.ffn = FeedForward(cfg.d_model, cfg.d_ff, cfg.dropout)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: Tensor) -> Tuple[Tensor, Dict[str, Tensor]]:
        update, aux = self.social_force(self.force_norm(x))
        x = x + self.dropout(update)
        x = x + self.ffn(self.ffn_norm(x))
        return x, aux


def relation_entropy(alpha: Tensor) -> Tensor:
    eps = 1e-6
    ent = -(alpha * (alpha + eps).log()).sum(dim=-1)
    denom = torch.log(alpha.new_tensor(float(max(alpha.shape[-1] - 1, 1)))).clamp_min(eps)
    return ent.mean() / denom


def binary_entropy(x: Tensor, mask: Tensor) -> Tensor:
    eps = 1e-6
    ent = -(x * (x + eps).log() + (1.0 - x) * (1.0 - x + eps).log())
    return (ent * mask).sum() / (mask.sum() * x.shape[0] + eps)


def merge_aux(aux_items: list[Dict[str, Any]]) -> Dict[str, Any]:
    if not aux_items:
        return {}
    merged: Dict[str, Any] = {}
    keys = set().union(*(item.keys() for item in aux_items))
    for key in keys:
        if key == "dynamics":
            merged[key] = [item[key] for item in aux_items if key in item]
            continue
        values = [item[key] for item in aux_items if key in item]
        if not values:
            continue
        if torch.is_tensor(values[0]):
            merged[key] = torch.stack(values).mean() if values[0].ndim == 0 else torch.stack(values).mean(dim=0)
        else:
            merged[key] = values
    return merged


def representation_diagnostics(h: Tensor, has_cls_token: bool = True) -> Dict[str, Tensor]:
    if has_cls_token and h.shape[1] > 1:
        h = h[:, 1:]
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
    centered = h - h.mean(dim=1, keepdim=True)
    singular_values = torch.linalg.svdvals(centered.float())
    probs = singular_values / (singular_values.sum(dim=-1, keepdim=True) + eps)
    entropy = -(probs * (probs + eps).log()).sum(dim=-1)
    effective_rank = entropy.exp().mean() / min(n_tokens, h.shape[-1])
    return {
        "hidden_mean_cosine": mean_cosine.detach(),
        "hidden_pair_dist": mean_pair_dist.detach(),
        "hidden_crowd_fraction": crowd_fraction.detach(),
        "hidden_effective_rank": effective_rank.detach(),
    }


def socialforce_training_loss(
    logits: Tensor,
    targets: Tensor,
    aux: Dict[str, Tensor],
    cfg: SocialForceConfig,
) -> Tuple[Tensor, Dict[str, Tensor]]:
    task_loss = F.cross_entropy(logits, targets)
    total = task_loss
    losses: Dict[str, Tensor] = {"task": task_loss.detach()}
    if cfg.enable_energy_loss and cfg.lambda_energy > 0:
        total = total + cfg.lambda_energy * aux["energy_loss"]
        losses["energy"] = aux["energy_loss"].detach()
    if cfg.enable_crowd_loss and cfg.lambda_crowd > 0:
        total = total + cfg.lambda_crowd * aux["crowd_loss"]
        losses["crowd"] = aux["crowd_loss"].detach()
    if cfg.enable_damp_loss and cfg.lambda_damp > 0:
        total = total + cfg.lambda_damp * aux["damp_loss"]
        losses["damp"] = aux["damp_loss"].detach()
    if cfg.enable_radius_loss and cfg.lambda_radius > 0:
        total = total + cfg.lambda_radius * aux["radius_loss"]
        losses["radius"] = aux["radius_loss"].detach()
    losses["total"] = total.detach()
    return total, losses


# Compatibility aliases for old experiment names.
SocialForceV3Config = SocialForceConfig
ClosedFormSocialForceV3Layer = ClosedFormSocialForceLayer
IterativeSocialForceV3Layer = IterativeSocialForceLayer
SocialForceV3Block = SocialForceBlock
socialforce_v3_training_loss = socialforce_training_loss
