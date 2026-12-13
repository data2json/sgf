"""Float-position RoPE, exact orthogonal inverse RoPE, and composed shift algebra.

Implements SPEC Sec. 3.1 with full support for partial rotary dimensions
(rotary_dim <= head_dim, e.g., Qwen3.5) and arbitrary float32 frame positions.
"""

from __future__ import annotations

import torch
from torch import Tensor


def _rotate_half(x: Tensor) -> Tensor:
    """Rotate-half operator: [-x[..., d/2:], x[..., :d/2]]."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def _compute_cos_sin(
    positions: Tensor,
    inv_freq: Tensor,
) -> tuple[Tensor, Tensor]:
    """Compute float64-precision trig angles and return float32 cos/sin matching rotary_dim.

    Using float64 for the angle product `positions * inv_freq` prevents catastrophic
    phase loss at large true token positions (up to t = 1e7+).

    Args:
        positions: Float or integer tensor of arbitrary shape `(...)`.
        inv_freq: 1D tensor of shape `(rotary_dim // 2,)` with rotary inverse frequencies.

    Returns:
        `(cos, sin)` each of shape `(..., rotary_dim)` in `torch.float32`.
    """
    pos_f64 = positions.to(dtype=torch.float64)
    freq_f64 = inv_freq.to(device=positions.device, dtype=torch.float64)
    angles = pos_f64.unsqueeze(-1) * freq_f64
    emb = torch.cat((angles, angles), dim=-1)
    cos = torch.cos(emb).to(dtype=torch.float32)
    sin = torch.sin(emb).to(dtype=torch.float32)
    return cos, sin


def _broadcast_trig(trig: Tensor, x_rot: Tensor) -> Tensor:
    """Broadcast `trig` of shape `(..., rotary_dim)` to match `x_rot`."""
    while trig.ndim < x_rot.ndim:
        trig = trig.unsqueeze(0)
    return trig


def apply_rope_pos(
    x: Tensor,
    positions: Tensor,
    inv_freq: Tensor,
) -> Tensor:
    """Apply forward RoPE R(t) at arbitrary float positions `t`.

    Supports partial rotary dimensions: if `rotary_dim = 2 * inv_freq.shape[0] < head_dim`,
    only `x[..., :rotary_dim]` is rotated and `x[..., rotary_dim:]` is passed through unchanged.

    Args:
        x: Key/query tensor of shape `(..., head_dim)`.
        positions: Position tensor broadcastable to `x.shape[:-1]`.
        inv_freq: 1D rotary inverse frequency tensor of shape `(rotary_dim // 2,)`.

    Returns:
        Rotated tensor with the same shape and dtype as `x`.
    """
    rotary_dim = inv_freq.shape[0] * 2
    head_dim = x.shape[-1]
    if rotary_dim > head_dim:
        raise ValueError(f"rotary_dim ({rotary_dim}) exceeds head_dim ({head_dim})")

    orig_dtype = x.dtype
    cos, sin = _compute_cos_sin(positions, inv_freq)

    x_rot = x[..., :rotary_dim].to(dtype=torch.float32)
    cos_b = _broadcast_trig(cos, x_rot)
    sin_b = _broadcast_trig(sin, x_rot)

    rotated = (x_rot * cos_b + _rotate_half(x_rot) * sin_b).to(dtype=orig_dtype)

    if rotary_dim == head_dim:
        return rotated
    return torch.cat((rotated, x[..., rotary_dim:]), dim=-1)


def invert_rope_pos(
    x: Tensor,
    positions: Tensor,
    inv_freq: Tensor,
) -> Tensor:
    """Apply exact orthogonal inverse RoPE R(-t) from arbitrary float positions `t`.

    R(-t) x = x cos(t*theta) - rot(x) sin(t*theta).
    Non-rotated tail dimensions (`rotary_dim:`) are passed through unchanged.
    """
    rotary_dim = inv_freq.shape[0] * 2
    head_dim = x.shape[-1]
    if rotary_dim > head_dim:
        raise ValueError(f"rotary_dim ({rotary_dim}) exceeds head_dim ({head_dim})")

    orig_dtype = x.dtype
    cos, sin = _compute_cos_sin(positions, inv_freq)

    x_rot = x[..., :rotary_dim].to(dtype=torch.float32)
    cos_b = _broadcast_trig(cos, x_rot)
    sin_b = _broadcast_trig(sin, x_rot)

    unrotated = (x_rot * cos_b - _rotate_half(x_rot) * sin_b).to(dtype=orig_dtype)

    if rotary_dim == head_dim:
        return unrotated
    return torch.cat((unrotated, x[..., rotary_dim:]), dim=-1)


def composed_rope_shift(
    x: Tensor,
    from_positions: Tensor,
    to_positions: Tensor,
    inv_freq: Tensor,
) -> Tensor:
    """Shift a post-RoPE tensor from `from_positions` to `to_positions` in one rotation.

    Computes R(to_positions - from_positions) x using float64 delta to preserve precision.
    """
    delta = to_positions.to(dtype=torch.float64) - from_positions.to(dtype=torch.float64)
    rotary_dim = inv_freq.shape[0] * 2
    head_dim = x.shape[-1]
    if rotary_dim > head_dim:
        raise ValueError(f"rotary_dim ({rotary_dim}) exceeds head_dim ({head_dim})")

    orig_dtype = x.dtype
    freq_f64 = inv_freq.to(device=delta.device, dtype=torch.float64)
    angles = delta.unsqueeze(-1) * freq_f64
    emb = torch.cat((angles, angles), dim=-1)
    cos = torch.cos(emb).to(dtype=torch.float32)
    sin = torch.sin(emb).to(dtype=torch.float32)

    x_rot = x[..., :rotary_dim].to(dtype=torch.float32)
    cos_b = _broadcast_trig(cos, x_rot)
    sin_b = _broadcast_trig(sin, x_rot)

    shifted = (x_rot * cos_b + _rotate_half(x_rot) * sin_b).to(dtype=orig_dtype)

    if rotary_dim == head_dim:
        return shifted
    return torch.cat((shifted, x[..., rotary_dim:]), dim=-1)
