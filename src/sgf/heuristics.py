"""Clean-room formulations for patent-withheld SGF heuristics (SPEC Sec. 4).

All coefficients are read exclusively from `SGFHeuristicsConfig` with zero
magic constants scattered across `field.py` or `cache.py`.
"""

from __future__ import annotations

import re

import torch
import triton
import triton.language as tl
from torch import Tensor

from sgf.config import SGFHeuristicsConfig

_STRUCTURED_PAYLOAD_RE = re.compile(r"(?:\d|[=:]|\b[A-Z][A-Za-z0-9_]{1,}\b|\b[0-9a-fA-F]{6,}\b)")
_EXPLICIT_BINDING_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9_]{0,31}\s*(?::=|=)\s*[A-Za-z0-9_.\-'\"]+")
_TRIU_MASK_CACHE: dict[tuple[int, torch.device], Tensor] = {}


def _get_triu_mask(cap: int, device: torch.device) -> Tensor:
    key = (cap, device)
    mask = _TRIU_MASK_CACHE.get(key)
    if mask is None:
        mask = torch.triu(
            torch.ones((cap, cap), dtype=torch.bool, device=device),
            diagonal=1,
        ).unsqueeze(0)
        _TRIU_MASK_CACHE[key] = mask
    return mask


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
    if mean_nll >= cfg.surprisal_mean_nats and has_structured_payload(text):
        return True
    return max_nll >= cfg.surprisal_mean_nats and bool(_EXPLICIT_BINDING_RE.search(text))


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
    triu_mask: Tensor | None = None,
) -> Tensor:
    """Compute upper-triangular pairwise merge cost C(i, j) per KV head (SPEC Sec. 4.1).

    C(i, j) = (1 - cos(kappa_i, kappa_j))
              + lambda_mass * ln(1 + M_i * M_j)
              + lambda_attn * (attn_ema_i + attn_ema_j)
              + lambda_topic * I[topic_i != topic_j]

    Invalid slots and lower-triangular/diagonal entries (i >= j) are set to +inf.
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

    pair_valid = valid_mask.unsqueeze(-1) & valid_mask.unsqueeze(-2)
    if triu_mask is None:
        triu_mask = _get_triu_mask(cap, kappa.device)
    allowed = pair_valid & triu_mask
    return cost.masked_fill(~allowed, float("inf"))


@triton.jit  # type: ignore[untyped-decorator]
def _sgf_merge_nn_kernel(  # type: ignore[no-untyped-def]
    K_ptr,
    Mass_ptr,
    Attn_ptr,
    Topic_ptr,
    Valid_ptr,
    OutCost_ptr,
    OutIdx_ptr,
    stride_kh,
    stride_kc,
    stride_kd,
    stride_sh,
    stride_sc,
    cap,
    cosine_eps,
    lambda_mass,
    lambda_attn,
    lambda_topic,
    HEAD_DIM: tl.constexpr,
    BLOCK_I: tl.constexpr,
    BLOCK_J: tl.constexpr,
    USE_TC_DOT: tl.constexpr,
) -> None:
    pid_i = tl.program_id(0)
    pid_h = tl.program_id(1)

    offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    offs_d = tl.arange(0, HEAD_DIM)
    mask_i = offs_i < cap

    k_base = K_ptr + pid_h * stride_kh
    s_off_i = pid_h * stride_sh + offs_i * stride_sc

    v_i = tl.load(Valid_ptr + s_off_i, mask=mask_i, other=False).to(tl.int1)
    active_i = mask_i & v_i

    k_i_raw = tl.load(
        k_base + offs_i[:, None] * stride_kc + offs_d[None, :] * stride_kd,
        mask=active_i[:, None],
        other=0.0,
    )
    if USE_TC_DOT:
        # Evaluate self-norm^2 through the exact same BF16/FP16 Tensor-Core MMA tree as the
        # cross-dot numerator so sub-22-bit MMA alignment cancels and cos(k, k) == 1.0 exactly.
        diag_i = offs_i[:, None] == offs_i[None, :]
        norm2_i = tl.sum(tl.where(diag_i, tl.dot(k_i_raw, tl.trans(k_i_raw)), 0.0), axis=1)
        inv_norm_i = 1.0 / (tl.sqrt(norm2_i) + cosine_eps)
    else:
        k_i_f = k_i_raw.to(tl.float32)
        inv_norm_i = 1.0 / (tl.sqrt(tl.sum(k_i_f * k_i_f, axis=1)) + cosine_eps)
        u_i = k_i_f * inv_norm_i[:, None]

    m_i = tl.load(Mass_ptr + s_off_i, mask=active_i, other=0.0).to(tl.float32)
    a_i = tl.load(Attn_ptr + s_off_i, mask=active_i, other=0.0).to(tl.float32)
    t_i = tl.load(Topic_ptr + s_off_i, mask=active_i, other=0).to(tl.int32)

    best_cost = tl.full((BLOCK_I,), float("inf"), dtype=tl.float32)
    best_idx = tl.zeros((BLOCK_I,), dtype=tl.int64)

    for start_j in range(0, cap, BLOCK_J):
        offs_j = start_j + tl.arange(0, BLOCK_J)
        mask_j = offs_j < cap
        s_off_j = pid_h * stride_sh + offs_j * stride_sc

        v_j = tl.load(Valid_ptr + s_off_j, mask=mask_j, other=False).to(tl.int1)
        active_j = mask_j & v_j

        k_j_raw = tl.load(
            k_base + offs_j[:, None] * stride_kc + offs_d[None, :] * stride_kd,
            mask=active_j[:, None],
            other=0.0,
        )
        if USE_TC_DOT:
            diag_j = offs_j[:, None] == offs_j[None, :]
            norm2_j = tl.sum(tl.where(diag_j, tl.dot(k_j_raw, tl.trans(k_j_raw)), 0.0), axis=1)
            inv_norm_j = 1.0 / (tl.sqrt(norm2_j) + cosine_eps)
            cos_ij = tl.dot(k_i_raw, tl.trans(k_j_raw)) * (
                inv_norm_i[:, None] * inv_norm_j[None, :]
            )
        else:
            k_j_f = k_j_raw.to(tl.float32)
            inv_norm_j = 1.0 / (tl.sqrt(tl.sum(k_j_f * k_j_f, axis=1)) + cosine_eps)
            u_j = k_j_f * inv_norm_j[:, None]
            cos_ij = tl.dot(u_i, tl.trans(u_j), allow_tf32=False)

        m_j = tl.load(Mass_ptr + s_off_j, mask=active_j, other=0.0).to(tl.float32)
        a_j = tl.load(Attn_ptr + s_off_j, mask=active_j, other=0.0).to(tl.float32)
        t_j = tl.load(Topic_ptr + s_off_j, mask=active_j, other=0).to(tl.int32)

        cost_ij = (
            (1.0 - cos_ij)
            + lambda_mass * tl.log(1.0 + m_i[:, None] * m_j[None, :])
            + lambda_attn * (a_i[:, None] + a_j[None, :])
            + tl.where(t_i[:, None] != t_j[None, :], lambda_topic, 0.0)
        )
        allowed = active_i[:, None] & active_j[None, :] & (offs_i[:, None] != offs_j[None, :])
        cost_ij = tl.where(allowed, cost_ij, float("inf"))

        tile_min, tile_arg = tl.min(cost_ij, axis=1, return_indices=True)
        better = tile_min < best_cost
        best_idx = tl.where(better, (start_j + tile_arg).to(tl.int64), best_idx)
        best_cost = tl.where(better, tile_min, best_cost)

    tl.store(OutCost_ptr + s_off_i, best_cost, mask=mask_i)
    tl.store(OutIdx_ptr + s_off_i, best_idx, mask=mask_i)


def compute_merge_nearest_neighbors(
    kappa: Tensor,
    mass: Tensor,
    attn_ema: Tensor,
    topic_id: Tensor,
    valid_mask: Tensor,
    cfg: SGFHeuristicsConfig,
    out_cost: Tensor | None = None,
    out_idx: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Compute symmetric row-wise nearest neighbor `(nn_cost, nn_idx)` of `C(i, j)` (`i != j`).

    Uses a single fused `@triton.jit` kernel on CUDA (eliminating `[H_kv, C, C]` DRAM
    materialization) and falls back to `compute_pairwise_merge_cost` on CPU / non-supported dims.
    """
    h_kv, cap, head_dim = kappa.shape
    if (
        kappa.is_cuda
        and head_dim in (32, 64, 128, 256)
        and kappa.is_contiguous()
        and mass.is_contiguous()
        and attn_ema.is_contiguous()
        and topic_id.is_contiguous()
        and valid_mask.is_contiguous()
    ):
        nn_cost = (
            out_cost
            if out_cost is not None
            else torch.empty((h_kv, cap), dtype=torch.float32, device=kappa.device)
        )
        nn_idx = (
            out_idx
            if out_idx is not None
            else torch.empty((h_kv, cap), dtype=torch.int64, device=kappa.device)
        )
        use_tc = kappa.dtype in (torch.bfloat16, torch.float16)
        if use_tc:
            block = 64
            stages = 2
        else:
            block = 16 if head_dim == 256 else 32
            stages = 1
        grid = (triton.cdiv(cap, block), h_kv)
        _sgf_merge_nn_kernel[grid](
            kappa,
            mass,
            attn_ema,
            topic_id,
            valid_mask,
            nn_cost,
            nn_idx,
            kappa.stride(0),
            kappa.stride(1),
            kappa.stride(2),
            mass.stride(0),
            mass.stride(1),
            cap,
            cfg.cosine_eps,
            cfg.lambda_mass,
            cfg.lambda_attn,
            cfg.lambda_topic,
            HEAD_DIM=head_dim,
            BLOCK_I=block,
            BLOCK_J=block,
            USE_TC_DOT=use_tc,
            num_stages=stages,
            num_warps=4,
        )
        return nn_cost, nn_idx

    cost_upper = compute_pairwise_merge_cost(kappa, mass, attn_ema, topic_id, valid_mask, cfg)
    cost_sym = torch.minimum(cost_upper, cost_upper.transpose(-1, -2))
    res_cost, res_idx = cost_sym.min(dim=-1)
    if out_cost is not None:
        out_cost.copy_(res_cost)
        res_cost = out_cost
    if out_idx is not None:
        out_idx.copy_(res_idx)
        res_idx = out_idx
    return res_cost, res_idx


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


@triton.jit  # type: ignore[untyped-decorator]
def _sgf_monopoly_inplace_kernel(  # type: ignore[no-untyped-def]
    Mass_ptr,
    Ema_ptr,
    Steps_ptr,
    Valid_ptr,
    Attn_ptr,
    stride_h,
    cap,
    decay,
    mono_thresh,
    mono_max_steps,
    BLOCK_C: tl.constexpr,
) -> None:
    pid_h = tl.program_id(0)
    offs = tl.arange(0, BLOCK_C)
    mask = offs < cap
    base = pid_h * stride_h + offs

    valid = tl.load(Valid_ptr + base, mask=mask, other=False).to(tl.int1) & mask
    step_attn = tl.load(Attn_ptr + base, mask=valid, other=0.0).to(tl.float32)
    ema = tl.load(Ema_ptr + base, mask=valid, other=0.0).to(tl.float32)
    m = tl.load(Mass_ptr + base, mask=valid, other=0.0).to(tl.float32)
    steps = tl.load(Steps_ptr + base, mask=valid, other=0).to(tl.int32)

    new_ema = tl.where(valid, (1.0 - decay) * ema + decay * step_attn, 0.0)
    gist_total = tl.maximum(tl.sum(step_attn, axis=0), 1e-8)
    is_mono = valid & ((step_attn / gist_total) > mono_thresh)
    next_steps = tl.where(is_mono, steps + 1, 0)
    release = valid & (next_steps >= mono_max_steps)

    new_m = tl.where(release, 1.0, m)
    new_steps = tl.where(release, 0, next_steps)

    tl.store(Ema_ptr + base, new_ema, mask=mask)
    tl.store(Mass_ptr + base, new_m, mask=mask)
    tl.store(Steps_ptr + base, new_steps, mask=mask)


def update_attn_and_monopoly(
    mass: Tensor,
    attn_ema: Tensor,
    monopoly_steps: Tensor,
    valid_mask: Tensor,
    step_gist_attn: Tensor,
    cfg: SGFHeuristicsConfig,
) -> None:
    """In-place update of attention EMA and monopoly release rule (SPEC Sec. 4.1).

    Zero host-device syncs; uses a single fused `@triton.jit` kernel on CUDA.
    """
    h_kv, cap = mass.shape
    if (
        mass.is_cuda
        and cap <= 2048
        and mass.is_contiguous()
        and attn_ema.is_contiguous()
        and monopoly_steps.is_contiguous()
        and valid_mask.is_contiguous()
    ):
        attn_c = step_gist_attn if step_gist_attn.is_contiguous() else step_gist_attn.contiguous()
        block_c = triton.next_power_of_2(cap)
        _sgf_monopoly_inplace_kernel[(h_kv,)](
            mass,
            attn_ema,
            monopoly_steps,
            valid_mask,
            attn_c,
            mass.stride(0),
            cap,
            cfg.attn_ema_decay,
            cfg.monopoly_attn_threshold,
            cfg.monopoly_max_steps,
            BLOCK_C=block_c,
            num_warps=4,
        )
        return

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
