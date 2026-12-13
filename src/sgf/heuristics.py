"""Clean-room formulations for patent-withheld SGF heuristics (SPEC Sec. 4).

All coefficients are read exclusively from `SGFHeuristicsConfig` with zero
magic constants scattered across `field.py` or `cache.py`.
"""

from __future__ import annotations

import re

import torch
from torch import Tensor

from sgf.config import SGFHeuristicsConfig

_STRUCTURED_PAYLOAD_RE = re.compile(
    r"(?:\d|[=:]|\b[A-Z][A-Za-z0-9_]{1,}\b|\b[0-9a-fA-F]{6,}\b)"
)


def has_structured_payload(text: str) -> bool:
    """Detect structured payload signals (digits, assignment, named entities, passkeys)."""
    return bool(_STRUCTURED_PAYLOAD_RE.search(text))


def should_admit_statement(
    max_nll: float,
    mean_nll: float,
    text: str,
    cfg: SGFHeuristicsConfig,
) -> bool:
    """Surprisal-gated orbital memory admission rule (SPEC Sec. 4.2)."""
    if max_nll >= cfg.surprisal_max_nats:
        return True
    return mean_nll >= cfg.surprisal_mean_nats and has_structured_payload(text)


def score_stage2_candidate(
    attn_score: float,
    idf_score: float,
    recency_norm: float,
    cfg: SGFHeuristicsConfig,
) -> float:
    """Combine query-key attention probe with Stage 1 IDF and recency tie-breaking."""
    return (
        cfg.stage2_attn_weight * attn_score
        + cfg.stage2_idf_weight * idf_score
        + cfg.stage2_recency_weight * recency_norm
    )


def compute_pairwise_merge_cost(
    kappa: Tensor,
    mass: Tensor,
    attn_ema: Tensor,
    topic_id: Tensor,
    valid_mask: Tensor,
    cfg: SGFHeuristicsConfig,
) -> Tensor:
    """Compute upper-triangular pairwise merge cost C(i, j) per KV head (SPEC Sec. 4.1).

    C(i, j) = (1 - cos(kappa_i, kappa_j))
              + lambda_mass * ln(1 + M_i * M_j)
              + lambda_attn * (attn_ema_i + attn_ema_j)
              + lambda_topic * I[topic_i != topic_j]

    Invalid slots and lower-triangular/diagonal entries (i >= j) are set to +inf.

    Args:
        kappa: `[H_kv, C, D_h]` pre-RoPE key centroids.
        mass: `[H_kv, C]` fp32 token masses.
        attn_ema: `[H_kv, C]` fp32 attention EMA weights.
        topic_id: `[H_kv, C]` int16 topic codebook indices.
        valid_mask: `[H_kv, C]` bool mask of active wells.
        cfg: Isolated heuristics configuration.

    Returns:
        `cost`: `[H_kv, C, C]` fp32 upper-triangular merge cost matrix.
    """
    _, cap, _ = kappa.shape
    kappa_f = kappa.to(dtype=torch.float32)
    norms = torch.linalg.vector_norm(kappa_f, dim=-1, keepdim=True) + cfg.cosine_eps
    unit_k = kappa_f / norms
    cos_sim = torch.bmm(unit_k, unit_k.transpose(-1, -2))
    cos_dist = 1.0 - cos_sim

    mass_prod = mass.unsqueeze(-1) * mass.unsqueeze(-2)
    mass_term = cfg.lambda_mass * torch.log1p(mass_prod)

    attn_term = cfg.lambda_attn * (attn_ema.unsqueeze(-1) + attn_ema.unsqueeze(-2))

    topic_diff = (topic_id.unsqueeze(-1) != topic_id.unsqueeze(-2)).to(dtype=torch.float32)
    topic_term = cfg.lambda_topic * topic_diff

    cost = cos_dist + mass_term + attn_term + topic_term

    # Mask out invalid pairs and lower-triangle + diagonal (keep strictly i < j)
    pair_valid = valid_mask.unsqueeze(-1) & valid_mask.unsqueeze(-2)
    triu_mask = torch.triu(
        torch.ones((cap, cap), dtype=torch.bool, device=kappa.device),
        diagonal=1,
    ).unsqueeze(0)
    allowed = pair_valid & triu_mask
    return cost.masked_fill(~allowed, float("inf"))


def combine_well_pair(
    kappa_i: Tensor,
    nu_i: Tensor,
    mass_i: Tensor,
    pos_i: Tensor,
    attn_i: Tensor,
    topic_i: Tensor,
    kappa_j: Tensor,
    nu_j: Tensor,
    mass_j: Tensor,
    pos_j: Tensor,
    attn_j: Tensor,
    topic_j: Tensor,
    cfg: SGFHeuristicsConfig,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Merge pair (i, j) with mass conservation and sharpness preservation (SPEC Sec. 3.3, 4.1).

    When M_heavy / M_young >= sharpness_mass_ratio and p_young > p_heavy, preserve the
    younger well's crisp (kappa, nu, pos, topic) while summing mass M' = M_i + M_j.
    Otherwise compute the mass-weighted centroid.
    """
    m_total = mass_i + mass_j
    w_i = (mass_i / m_total).unsqueeze(-1)
    w_j = (mass_j / m_total).unsqueeze(-1)

    kappa_avg = (w_i * kappa_i.float() + w_j * kappa_j.float()).to(dtype=kappa_i.dtype)
    nu_avg = (w_i * nu_i.float() + w_j * nu_j.float()).to(dtype=nu_i.dtype)
    pos_avg = (mass_i * pos_i + mass_j * pos_j) / m_total
    attn_avg = (mass_i * attn_i + mass_j * attn_j) / m_total
    topic_heavy = torch.where(mass_i >= mass_j, topic_i, topic_j)

    # Sharpness preservation check: heavy well absorbing much younger unit/light well
    i_heavy_j_young = (mass_i >= cfg.sharpness_mass_ratio * mass_j) & (pos_j > pos_i)
    j_heavy_i_young = (mass_j >= cfg.sharpness_mass_ratio * mass_i) & (pos_i > pos_j)
    use_j = i_heavy_j_young
    use_i = j_heavy_i_young

    use_j_vec = use_j.unsqueeze(-1)
    use_i_vec = use_i.unsqueeze(-1)

    kappa_out = torch.where(use_j_vec, kappa_j, torch.where(use_i_vec, kappa_i, kappa_avg))
    nu_out = torch.where(use_j_vec, nu_j, torch.where(use_i_vec, nu_i, nu_avg))
    pos_out = torch.where(use_j, pos_j, torch.where(use_i, pos_i, pos_avg))
    topic_out = torch.where(use_j, topic_j, torch.where(use_i, topic_i, topic_heavy))

    return kappa_out, nu_out, m_total, pos_out, attn_avg, topic_out


def update_attn_and_monopoly(
    mass: Tensor,
    attn_ema: Tensor,
    monopoly_steps: Tensor,
    valid_mask: Tensor,
    step_gist_attn: Tensor,
    cfg: SGFHeuristicsConfig,
) -> None:
    """In-place update of attention EMA and monopoly release rule (SPEC Sec. 4.1).

    Zero host-device syncs.

    Args:
        mass: `[H_kv, C]` fp32 well masses (modified in place on monopoly release).
        attn_ema: `[H_kv, C]` fp32 EMA of post-softmax attention weights.
        monopoly_steps: `[H_kv, C]` int32 consecutive monopoly step counter.
        valid_mask: `[H_kv, C]` bool active well mask.
        step_gist_attn: `[H_kv, C]` fp32 attention weights received by each well this step.
        cfg: Isolated heuristics configuration.
    """
    masked_attn = torch.where(valid_mask, step_gist_attn, torch.zeros_like(step_gist_attn))

    # Update EMA: (1 - decay) * ema + decay * step_attn
    decay = cfg.attn_ema_decay
    attn_ema.mul_(1.0 - decay).add_(masked_attn, alpha=decay)
    attn_ema.masked_fill_(~valid_mask, 0.0)

    # Check monopoly share over total gist attention mass per head
    gist_total = masked_attn.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    gist_share = masked_attn / gist_total
    is_monopoly = valid_mask & (gist_share > cfg.monopoly_attn_threshold)

    next_steps = torch.where(is_monopoly, monopoly_steps + 1, torch.zeros_like(monopoly_steps))
    release = valid_mask & (next_steps >= cfg.monopoly_max_steps)

    # Release monopoly by resetting mass to 1.0 (removes +ln(M_i) dominance) and zeroing counter
    mass.copy_(torch.where(release, torch.ones_like(mass), mass))
    monopoly_steps.copy_(torch.where(release, torch.zeros_like(next_steps), next_steps))
