"""Fused pure-Triton SGF FlashAttention kernel with per-slot +ln(M_i) logit bias.

Avoids materializing dense `[B, H_q, Q, K]` attention masks (saving ~64 MB on
Q=2048 prefill) by reading a compact `[B, H_kv, K]` fp32 `slot_bias` vector
(`0.0` for exact tokens, `+ln(M_i)` for valid gist wells, `-inf` for empty wells)
and evaluating the trailing causal triangle in registers.

Supports GQA natively (zero `repeat_interleave` copy) and `head_dim` in {64, 128, 256}.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit  # type: ignore[untyped-decorator]
def _sgf_attn_fwd_kernel(  # type: ignore[no-untyped-def]
    Q_ptr,
    K_ptr,
    V_ptr,
    Bias_ptr,
    Out_ptr,
    stride_qb,
    stride_qh,
    stride_qm,
    stride_qd,
    stride_kb,
    stride_kh,
    stride_kn,
    stride_kd,
    stride_vb,
    stride_vh,
    stride_vn,
    stride_vd,
    stride_bb,
    stride_bh,
    stride_bn,
    stride_ob,
    stride_oh,
    stride_om,
    stride_od,
    q_len,
    k_len,
    causal_start,
    sm_scale,
    num_kv_groups,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
) -> None:
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    num_q_heads = tl.num_programs(1)  # when batch=1; general batch handled below
    _ = num_q_heads
    # pid_bh encodes (b, h_q) via grid=(cdiv(Q, BLOCK_M), B * H_q)
    # Caller passes H_q via stride/indexing: we compute b and h_q from a 3D grid instead.
    pid_b = tl.program_id(2)
    h_q = pid_bh
    h_kv = h_q // num_kv_groups

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    q_mask = offs_m < q_len

    q_ptrs = (
        Q_ptr
        + pid_b * stride_qb
        + h_q * stride_qh
        + offs_m[:, None] * stride_qm
        + offs_d[None, :] * stride_qd
    )
    q = tl.load(q_ptrs, mask=q_mask[:, None], other=0.0).to(tl.float32)

    m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

    k_base = K_ptr + pid_b * stride_kb + h_kv * stride_kh
    v_base = V_ptr + pid_b * stride_vb + h_kv * stride_vh
    b_base = Bias_ptr + pid_b * stride_bb + h_kv * stride_bh

    for start_n in range(0, k_len, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        n_mask = offs_n < k_len

        k_ptrs = k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd
        v_ptrs = v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd
        b_ptrs = b_base + offs_n * stride_bn

        k = tl.load(k_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)
        v = tl.load(v_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)
        slot_bias = tl.load(b_ptrs, mask=n_mask, other=float("-inf")).to(tl.float32)

        # QK^T * scale + per-slot +ln(M_i) bias
        qk = tl.dot(q, tl.trans(k), allow_tf32=False) * sm_scale
        qk = qk + slot_bias[None, :]

        # Trailing causal mask for the Q current tokens at [causal_start .. k_len - 1]
        is_future = offs_n[None, :] > (causal_start + offs_m[:, None])
        qk = tl.where(is_future | (~n_mask[None, :]), float("-inf"), qk)

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new[:, None])

        # Handle rows where all scores are -inf safely
        p = tl.where(m_new[:, None] == float("-inf"), 0.0, p)
        alpha = tl.where(m_i == float("-inf"), 0.0, alpha)

        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p, v, allow_tf32=False)
        m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    out = acc * inv_l[:, None]

    out_ptrs = (
        Out_ptr
        + pid_b * stride_ob
        + h_q * stride_oh
        + offs_m[:, None] * stride_om
        + offs_d[None, :] * stride_od
    )
    tl.store(out_ptrs, out.to(Out_ptr.dtype.element_ty), mask=q_mask[:, None])


def sgf_triton_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    slot_bias: Tensor,
    sm_scale: float | None = None,
) -> Tensor:
    """Compute SGF attention with per-slot `+ln(M_i)` bias using a fused Triton kernel.

    Args:
        q: `[B, H_q, Q, D_h]` query tensor on CUDA.
        k: `[B, H_kv, K, D_h]` key tensor on CUDA (`K >= Q`, trailing `Q` slots are causal).
        v: `[B, H_kv, K, D_h]` value tensor on CUDA.
        slot_bias: `[B, H_kv, K]` fp32 additive bias (`0.0` exact, `+ln(M_i)` gist, `-inf` empty).
        sm_scale: Optional attention scale (defaults to `1 / sqrt(D_h)`).

    Returns:
        `out`: `[B, H_q, Q, D_h]` attention output in `q.dtype`.
    """
    bsz, h_q, q_len, head_dim = q.shape
    _, h_kv, k_len, _ = k.shape
    if head_dim not in (64, 128, 256):
        raise ValueError(
            f"sgf_triton_attention supports head_dim in (64, 128, 256), got {head_dim}"
        )
    if h_q % h_kv != 0:
        raise ValueError(f"h_q ({h_q}) must be divisible by h_kv ({h_kv})")

    num_kv_groups = h_q // h_kv
    scale = (1.0 / math.sqrt(head_dim)) if sm_scale is None else sm_scale
    causal_start = k_len - q_len

    q_c = q.contiguous()
    k_c = k.contiguous()
    v_c = v.contiguous()
    b_c = slot_bias.to(dtype=torch.float32).contiguous()
    out = torch.empty_like(q_c)

    block_m = 16 if (q_len <= 16 or head_dim == 256) else 32
    block_n = 16 if head_dim == 256 else (32 if head_dim == 128 else 64)
    grid = (triton.cdiv(q_len, block_m), h_q, bsz)

    _sgf_attn_fwd_kernel[grid](
        q_c,
        k_c,
        v_c,
        b_c,
        out,
        q_c.stride(0),
        q_c.stride(1),
        q_c.stride(2),
        q_c.stride(3),
        k_c.stride(0),
        k_c.stride(1),
        k_c.stride(2),
        k_c.stride(3),
        v_c.stride(0),
        v_c.stride(1),
        v_c.stride(2),
        v_c.stride(3),
        b_c.stride(0),
        b_c.stride(1),
        b_c.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        q_len,
        k_len,
        causal_start,
        scale,
        num_kv_groups,
        HEAD_DIM=head_dim,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_stages=1,
        num_warps=4,
    )
    return out
