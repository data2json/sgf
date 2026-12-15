"""vLLM V1 AttentionBackend plugin for Semantic Gravity Fields (SGF — Resident Field tier).

Provides:
- `SGFSessionPool`: Bounded-VRAM LRU pool of `SGFFieldLayer`s keyed by vLLM runner
  request-table slot (`CommonAttentionMetadata.req_idx`) for global full-attention layers,
  recycling pre-allocated buffers in place so long-running servers never leak VRAM.
- `SGFAttentionMetadataBuilder`: Extracts CPU-side `query_start_loc_cpu` and unique
  runner `req_idx` slots (avoiding prefix-cache block-0 aliasing and extra GPU syncs).
- `SGFAttentionImpl`: Shifts vLLM true-position RoPE into the bounded SGF frame,
  executes fused pure-Triton `sgf_triton_attention` (`+ln(M_i)` slot bias), pins
  anchor tokens (`A = 64` default), and updates live attention EMA & monopoly release.
- `SGFAttentionBackend`: vLLM V1 `AttentionBackend` shim (`customize_spec` shrinks unused
  vLLM paged KV allocations so `128K+` contexts serve in flat VRAM). Note: implements the
  Resident Field tier (`anchor + gist + bridge + window`); Stage 2 Orbital Memory recall
  is provided in the Hugging Face `SGFRunner` / `SGFCache` stack.
"""

from __future__ import annotations

import logging
import os
from collections import OrderedDict
from dataclasses import replace
from typing import Any, ClassVar

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import Tensor

from sgf.cache import _build_default_inv_freq
from sgf.config import SGFConfig
from sgf.field import SGFFieldLayer
from sgf.rope import _rotate_half, apply_rope_pos, invert_rope_pos
from sgf.triton_attn import sgf_triton_attention

logger = logging.getLogger(__name__)

try:
    from vllm.v1.attention.backends.registry import (
        AttentionBackendEnum as _VLLMAttentionBackendEnum,
    )
    from vllm.v1.attention.backends.registry import register_backend as _vllm_register_backend
    from vllm.v1.attention.backends.triton_attn import (
        TritonAttentionBackend as _VLLMAttentionBackend,
    )
    from vllm.v1.attention.backends.triton_attn import (
        TritonAttentionImpl as _VLLMAttentionImpl,
    )
    from vllm.v1.attention.backends.triton_attn import (
        TritonAttentionMetadataBuilder as _VLLMMetadataBuilder,
    )
except ImportError:
    _VLLMAttentionBackendEnum = None
    _vllm_register_backend = None
    _VLLMAttentionBackend = object
    _VLLMAttentionImpl = object
    _VLLMMetadataBuilder = object


_LAST_META_CACHE: tuple[Any, list[str], list[int], list[int | None]] | None = None
_ACTIVE_SGF_IMPLS: list[SGFAttentionImpl] = []
_REHYDRATE_CAPTURE_SPAN: tuple[int, int] | None = None
_REHYDRATE_CAPTURED_KV: list[tuple[Tensor, Tensor] | None] = []
_WARMED_DEC_TAIL_KERNELS: set[tuple[int, int, torch.dtype]] = set()
_WARMED_ATTN_MONO_KERNELS: set[tuple[int, int, int, int, torch.dtype]] = set()
_WARMED_GIST_ROPE_KERNELS: set[tuple[int, int, torch.dtype]] = set()
_WARMED_INV_ROPE_KERNELS: set[tuple[int, int, torch.dtype]] = set()
_WARMED_SHIFT_SCALAR_KERNELS: set[tuple[int, torch.dtype]] = set()


@triton.jit  # type: ignore[untyped-decorator]
def _sgf_shift_rope_inplace_2d_kernel(  # type: ignore[no-untyped-def]
    X_ptr,
    Cos_ptr,
    Sin_ptr,
    stride_row,
    n_rows,
    HALF_ROT: tl.constexpr,
    BLOCK_R: tl.constexpr,
) -> None:
    pid = tl.program_id(0)
    offs_half = tl.arange(0, HALF_ROT)
    c1 = tl.load(Cos_ptr + offs_half).to(tl.float32)
    s1 = tl.load(Sin_ptr + offs_half).to(tl.float32)

    for dr in tl.static_range(0, BLOCK_R):
        row = pid * BLOCK_R + dr
        if row < n_rows:
            base = X_ptr + row * stride_row
            x1 = tl.load(base + offs_half).to(tl.float32)
            x2 = tl.load(base + HALF_ROT + offs_half).to(tl.float32)
            y1 = (x1 * c1 - x2 * s1).to(X_ptr.dtype.element_ty)
            y2 = (x2 * c1 + x1 * s1).to(X_ptr.dtype.element_ty)
            tl.store(base + offs_half, y1)
            tl.store(base + HALF_ROT + offs_half, y2)


@triton.jit  # type: ignore[untyped-decorator]
def _sgf_shift_qk_deltas_kernel(  # type: ignore[no-untyped-def]
    Q_ptr,
    K_ptr,
    QOut_ptr,
    KOut_ptr,
    Cos_ptr,
    Sin_ptr,
    Meta_ptr,
    stride_qb,
    stride_qh,
    stride_kb,
    stride_kh,
    stride_qob,
    stride_qoh,
    stride_kob,
    stride_koh,
    stride_cos,
    num_q_heads,
    HEAD_DIM: tl.constexpr,
    HALF_ROT: tl.constexpr,
) -> None:
    pid_hk = tl.program_id(0)
    pid_b = tl.program_id(1)

    delta = tl.load(Meta_ptr + pid_b * 5 + 4).to(tl.int32)
    abs_d = tl.abs(delta)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_half = tl.arange(0, HALF_ROT)

    if pid_hk < num_q_heads:
        src = Q_ptr + pid_b * stride_qb + pid_hk * stride_qh
        dst = QOut_ptr + pid_b * stride_qob + pid_hk * stride_qoh
    else:
        kh = pid_hk - num_q_heads
        src = K_ptr + pid_b * stride_kb + kh * stride_kh
        dst = KOut_ptr + pid_b * stride_kob + kh * stride_koh

    full_v = tl.load(src + offs_d)
    tl.store(dst + offs_d, full_v)

    if delta != 0:
        c1 = tl.load(Cos_ptr + abs_d * stride_cos + offs_half).to(tl.float32)
        s_raw = tl.load(Sin_ptr + abs_d * stride_cos + offs_half).to(tl.float32)
        s1 = tl.where(delta >= 0, s_raw, -s_raw)
        x1 = tl.load(src + offs_half).to(tl.float32)
        x2 = tl.load(src + HALF_ROT + offs_half).to(tl.float32)
        y1 = (x1 * c1 - x2 * s1).to(QOut_ptr.dtype.element_ty)
        y2 = (x2 * c1 + x1 * s1).to(QOut_ptr.dtype.element_ty)
        tl.store(dst + offs_half, y1)
        tl.store(dst + HALF_ROT + offs_half, y2)


@triton.jit  # type: ignore[untyped-decorator]
def _sgf_invert_rope_slice_kernel(  # type: ignore[no-untyped-def]
    X_ptr,
    Out_ptr,
    Cos_ptr,
    Sin_ptr,
    stride_xh,
    stride_xn,
    stride_xd,
    stride_oh,
    stride_on,
    stride_cos,
    start_pos,
    length,
    HEAD_DIM: tl.constexpr,
    HALF_ROT: tl.constexpr,
    BLOCK_N: tl.constexpr,
) -> None:
    pid_n = tl.program_id(0)
    pid_h = tl.program_id(1)

    offs_d = tl.arange(0, HEAD_DIM)
    offs_half = tl.arange(0, HALF_ROT)

    for dn in tl.static_range(0, BLOCK_N):
        col = pid_n * BLOCK_N + dn
        if col < length:
            src = X_ptr + pid_h * stride_xh + col * stride_xn
            dst = Out_ptr + pid_h * stride_oh + col * stride_on

            x_full = tl.load(src + offs_d * stride_xd)
            tl.store(dst + offs_d, x_full)

            pos = start_pos + col
            c1 = tl.load(Cos_ptr + pos * stride_cos + offs_half).to(tl.float32)
            s1 = tl.load(Sin_ptr + pos * stride_cos + offs_half).to(tl.float32)
            x1 = tl.load(src + offs_half * stride_xd).to(tl.float32)
            x2 = tl.load(src + (HALF_ROT + offs_half) * stride_xd).to(tl.float32)
            u1 = (x1 * c1 + x2 * s1).to(Out_ptr.dtype.element_ty)
            u2 = (x2 * c1 - x1 * s1).to(Out_ptr.dtype.element_ty)
            tl.store(dst + offs_half, u1)
            tl.store(dst + HALF_ROT + offs_half, u2)


@triton.jit  # type: ignore[untyped-decorator]
def _sgf_gist_rope_and_bias_into_kernel(  # type: ignore[no-untyped-def]
    Kappa_ptr,
    GistPos_ptr,
    Mass_ptr,
    Valid_ptr,
    InvFreq_ptr,
    DstK_ptr,
    DstB_ptr,
    stride_dkh,
    stride_dkn,
    stride_dbh,
    cap,
    HEAD_DIM: tl.constexpr,
    HALF_ROT: tl.constexpr,
    BLOCK_C_TILE: tl.constexpr,
    WRITE_BIAS: tl.constexpr,
) -> None:
    pid_c = tl.program_id(0)
    pid_h = tl.program_id(1)

    offs_half = tl.arange(0, HALF_ROT)
    offs_d = tl.arange(0, HEAD_DIM)
    inv_f = tl.load(InvFreq_ptr + offs_half).to(tl.float32)

    for dc in tl.static_range(0, BLOCK_C_TILE):
        col = pid_c * BLOCK_C_TILE + dc
        if col < cap:
            s_idx = pid_h * cap + col
            src_col = Kappa_ptr + s_idx * HEAD_DIM
            dst_col = DstK_ptr + pid_h * stride_dkh + col * stride_dkn

            k_full = tl.load(src_col + offs_d)
            tl.store(dst_col + offs_d, k_full)

            pos = tl.load(GistPos_ptr + s_idx).to(tl.float32)
            ang = pos * inv_f
            c1 = tl.cos(ang)
            s1 = tl.sin(ang)
            x1 = tl.load(src_col + offs_half).to(tl.float32)
            x2 = tl.load(src_col + HALF_ROT + offs_half).to(tl.float32)
            y1 = (x1 * c1 - x2 * s1).to(DstK_ptr.dtype.element_ty)
            y2 = (x2 * c1 + x1 * s1).to(DstK_ptr.dtype.element_ty)
            tl.store(dst_col + offs_half, y1)
            tl.store(dst_col + HALF_ROT + offs_half, y2)

            if WRITE_BIAS:
                v_ok = tl.load(Valid_ptr + s_idx).to(tl.int1)
                m_val = tl.maximum(tl.load(Mass_ptr + s_idx).to(tl.float32), 1.0)
                b_val = tl.where(v_ok, tl.log(m_val), float("-inf"))
                tl.store(DstB_ptr + pid_h * stride_dbh + col, b_val)


@triton.jit  # type: ignore[untyped-decorator]
def _sgf_fused_lse_monopoly_kernel(  # type: ignore[no-untyped-def]
    QLast_ptr,
    KRead_ptr,
    Bias_ptr,
    LSE_ptr,
    GOff_ptr,
    PtrTable_ptr,
    GistAttn_ptr,
    stride_qb,
    stride_qh,
    stride_kb,
    stride_kh,
    stride_kn,
    stride_bb,
    stride_bh,
    stride_lseb,
    stride_lseh,
    stride_ab,
    stride_ah,
    cap,
    sm_scale,
    decay,
    mono_thresh,
    mono_max_steps,
    HEAD_DIM: tl.constexpr,
    GROUPS: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_TILE: tl.constexpr,
) -> None:
    pid_h = tl.program_id(0)
    pid_b = tl.program_id(1)

    offs_d = tl.arange(0, HEAD_DIM)
    g_off = tl.load(GOff_ptr + pid_b).to(tl.int32)
    k_base = KRead_ptr + pid_b * stride_kb + pid_h * stride_kh
    b_base = Bias_ptr + pid_b * stride_bb + pid_h * stride_bh
    a_base = GistAttn_ptr + pid_b * stride_ab + pid_h * stride_ah

    for start_c in range(0, cap, BLOCK_TILE):
        offs_t = start_c + tl.arange(0, BLOCK_TILE)
        t_mask = offs_t < cap
        col_idx = g_off + offs_t
        k_tile = tl.load(
            k_base + col_idx[:, None] * stride_kn + offs_d[None, :],
            mask=t_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        b_tile = tl.load(b_base + col_idx, mask=t_mask, other=float("-inf")).to(tl.float32)
        valid_b = t_mask & (b_tile > -1.0e30)

        prob_sum = tl.zeros((BLOCK_TILE,), dtype=tl.float32)
        for g in tl.static_range(0, GROUPS):
            h_q = pid_h * GROUPS + g
            q_g = tl.load(QLast_ptr + pid_b * stride_qb + h_q * stride_qh + offs_d).to(tl.float32)
            lse_g = tl.load(LSE_ptr + pid_b * stride_lseb + h_q * stride_lseh).to(tl.float32)
            scores_g = tl.sum(k_tile * q_g[None, :], axis=1) * sm_scale + b_tile
            p_g = tl.where(valid_b & (lse_g < 1.0e30), tl.exp(scores_g - lse_g), 0.0)
            prob_sum += p_g
        tl.store(a_base + offs_t, prob_sum * (1.0 / GROUPS), mask=t_mask)

    tl.debug_barrier()

    t_base = PtrTable_ptr + pid_b * 4
    mass_ptr = tl.load(t_base + 0).to(tl.pointer_type(tl.float32))
    ema_ptr = tl.load(t_base + 1).to(tl.pointer_type(tl.float32))
    steps_ptr = tl.load(t_base + 2).to(tl.pointer_type(tl.int32))
    valid_ptr = tl.load(t_base + 3).to(tl.pointer_type(tl.int8))

    offs = tl.arange(0, BLOCK_C)
    mask = offs < cap
    base = pid_h * cap + offs

    v_i8 = tl.load(valid_ptr + base, mask=mask, other=0)
    valid = mask & (v_i8 != 0)

    step_attn = tl.load(a_base + offs, mask=valid, other=0.0).to(tl.float32)
    ema = tl.load(ema_ptr + base, mask=valid, other=0.0).to(tl.float32)
    m = tl.load(mass_ptr + base, mask=valid, other=0.0).to(tl.float32)
    steps = tl.load(steps_ptr + base, mask=valid, other=0).to(tl.int32)

    new_ema = tl.where(valid, (1.0 - decay) * ema + decay * step_attn, 0.0)
    gist_total = tl.maximum(tl.sum(step_attn, axis=0), 1e-8)
    is_mono = valid & ((step_attn / gist_total) > mono_thresh)
    next_steps = tl.where(is_mono, steps + 1, 0)
    release = valid & (next_steps >= mono_max_steps)

    new_m = tl.where(release, 1.0, m)
    new_steps = tl.where(release, 0, next_steps)

    tl.store(ema_ptr + base, new_ema, mask=mask)
    tl.store(mass_ptr + base, new_m, mask=mask)
    tl.store(steps_ptr + base, new_steps, mask=mask)


@triton.jit  # type: ignore[untyped-decorator]
def _sgf_batched_decode_tail_step_kernel(  # type: ignore[no-untyped-def]
    TailPreK_ptr,
    TailPos_ptr,
    DecK_ptr,
    DecV_ptr,
    DecBias_ptr,
    QIn_ptr,
    QOut_ptr,
    KIn_ptr,
    Val_ptr,
    Cos_ptr,
    Sin_ptr,
    Meta_ptr,
    stride_tpb,
    stride_tph,
    stride_tpn,
    stride_posb,
    stride_dkb,
    stride_dkh,
    stride_dkn,
    stride_dbb,
    stride_dbh,
    stride_qib,
    stride_qih,
    stride_qob,
    stride_qoh,
    stride_kib,
    stride_kih,
    stride_vb,
    stride_vh,
    stride_cos,
    g_end,
    max_tail_plus1,
    lut_len,
    HEAD_DIM: tl.constexpr,
    HALF_ROT: tl.constexpr,
    GROUPS: tl.constexpr,
    BLOCK_T: tl.constexpr,
) -> None:
    pid_t = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_b = tl.program_id(2)

    m_base = Meta_ptr + pid_b * 5
    tail_len = tl.load(m_base + 0).to(tl.int32)
    t_start = tl.load(m_base + 1).to(tl.int32)
    q_start = tl.load(m_base + 2).to(tl.int32)
    true_pos = tl.load(m_base + 3).to(tl.float32)
    delta = tl.load(m_base + 4).to(tl.int32)

    offs_half = tl.arange(0, HALF_ROT)
    offs_d = tl.arange(0, HEAD_DIM)

    # Fused Q delta-RoPE shift on pid_t == 0 (eliminates separate _sgf_shift_qk_deltas_kernel)
    if pid_t == 0 and tail_len >= 0:
        abs_d = tl.where(delta < 0, -delta, delta)
        cd = tl.load(Cos_ptr + abs_d * stride_cos + offs_half).to(tl.float32)
        sd_raw = tl.load(Sin_ptr + abs_d * stride_cos + offs_half).to(tl.float32)
        sd = tl.where(delta < 0, -sd_raw, sd_raw)
        for g in tl.static_range(0, GROUPS):
            hq = pid_h * GROUPS + g
            qi_p = QIn_ptr + pid_b * stride_qib + hq * stride_qih
            qo_p = QOut_ptr + pid_b * stride_qob + hq * stride_qoh
            q_full = tl.load(qi_p + offs_d)
            tl.store(qo_p + offs_d, q_full)
            if delta != 0:
                qx1 = tl.load(qi_p + offs_half).to(tl.float32)
                qx2 = tl.load(qi_p + HALF_ROT + offs_half).to(tl.float32)
                qy1 = (qx1 * cd - qx2 * sd).to(QOut_ptr.dtype.element_ty)
                qy2 = (qx2 * cd + qx1 * sd).to(QOut_ptr.dtype.element_ty)
                tl.store(qo_p + offs_half, qy1)
                tl.store(qo_p + HALF_ROT + offs_half, qy2)

    tp_bh = TailPreK_ptr + pid_b * stride_tpb + pid_h * stride_tph
    dk_bh = DecK_ptr + pid_b * stride_dkb + pid_h * stride_dkh
    dv_bh = DecV_ptr + pid_b * stride_dkb + pid_h * stride_dkh
    db_bh = DecBias_ptr + pid_b * stride_dbb + pid_h * stride_dbh

    for dt in tl.static_range(0, BLOCK_T):
        col = pid_t * BLOCK_T + dt
        if col < tail_len:
            pos_c = tl.minimum(tl.maximum(t_start + col, 0), lut_len - 1)
            c1 = tl.load(Cos_ptr + pos_c * stride_cos + offs_half).to(tl.float32)
            s1 = tl.load(Sin_ptr + pos_c * stride_cos + offs_half).to(tl.float32)
            pre_col = tp_bh + col * stride_tpn
            dk_col = dk_bh + (g_end + col) * stride_dkn
            x1 = tl.load(pre_col + offs_half).to(tl.float32)
            x2 = tl.load(pre_col + HALF_ROT + offs_half).to(tl.float32)
            y1 = (x1 * c1 - x2 * s1).to(DecK_ptr.dtype.element_ty)
            y2 = (x2 * c1 + x1 * s1).to(DecK_ptr.dtype.element_ty)
            tl.store(dk_col + offs_half, y1)
            tl.store(dk_col + HALF_ROT + offs_half, y2)
            tl.store(db_bh + g_end + col, 0.0)
        elif col == tail_len:
            ki_ptr = KIn_ptr + pid_b * stride_kib + pid_h * stride_kih
            va_ptr = Val_ptr + pid_b * stride_vb + pid_h * stride_vh
            dk_col = dk_bh + (g_end + col) * stride_dkn
            dv_col = dv_bh + (g_end + col) * stride_dkn
            pre_col = tp_bh + col * stride_tpn

            k_full = tl.load(ki_ptr + offs_d)
            v_full = tl.load(va_ptr + offs_d)
            tl.store(dk_col + offs_d, k_full)
            tl.store(dv_col + offs_d, v_full)
            tl.store(pre_col + offs_d, k_full)
            tl.store(db_bh + g_end + col, 0.0)

            k1 = tl.load(ki_ptr + offs_half).to(tl.float32)
            k2 = tl.load(ki_ptr + HALF_ROT + offs_half).to(tl.float32)
            if delta != 0:
                abs_d = tl.where(delta < 0, -delta, delta)
                cd = tl.load(Cos_ptr + abs_d * stride_cos + offs_half).to(tl.float32)
                sd_raw = tl.load(Sin_ptr + abs_d * stride_cos + offs_half).to(tl.float32)
                sd = tl.where(delta < 0, -sd_raw, sd_raw)
                ks1 = k1 * cd - k2 * sd
                ks2 = k2 * cd + k1 * sd
                tl.store(dk_col + offs_half, ks1.to(DecK_ptr.dtype.element_ty))
                tl.store(dk_col + HALF_ROT + offs_half, ks2.to(DecK_ptr.dtype.element_ty))
                k1 = ks1
                k2 = ks2

            pos_q = tl.minimum(tl.maximum(q_start, 0), lut_len - 1)
            cq = tl.load(Cos_ptr + pos_q * stride_cos + offs_half).to(tl.float32)
            sq = tl.load(Sin_ptr + pos_q * stride_cos + offs_half).to(tl.float32)
            u1 = (k1 * cq + k2 * sq).to(TailPreK_ptr.dtype.element_ty)
            u2 = (k2 * cq - k1 * sq).to(TailPreK_ptr.dtype.element_ty)
            tl.store(pre_col + offs_half, u1)
            tl.store(pre_col + HALF_ROT + offs_half, u2)
            if pid_h == 0:
                tl.store(TailPos_ptr + pid_b * stride_posb + col, true_pos)
        elif col < max_tail_plus1:
            tl.store(db_bh + g_end + col, float("-inf"))


class SGFSessionPool:
    """Manages fixed-capacity `SGFFieldLayer` instances per `(layer_idx, req_id)`."""

    def __init__(
        self,
        num_kv_heads: int,
        head_dim: int,
        inv_freq: Tensor,
        sgf_config: SGFConfig | None = None,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        anchor_target: int | None = None,
        max_resident_requests: int | None = None,
        preallocate_slots: bool | None = None,
    ) -> None:
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.sgf_config = sgf_config or SGFConfig()
        env_anchor = int(os.environ.get("SGF_VLLM_ANCHOR_SIZE", "64"))
        raw_anchor = env_anchor if anchor_target is None else anchor_target
        self.anchor_target: int = max(0, min(raw_anchor, self.sgf_config.max_anchor_size))
        env_max_reqs = int(os.environ.get("SGF_VLLM_MAX_REQUESTS", "64"))
        self.max_resident_requests: int = max(
            8, env_max_reqs if max_resident_requests is None else max_resident_requests
        )
        env_prealloc = os.environ.get("SGF_VLLM_PREALLOC", "0").strip().lower() in (
            "1",
            "true",
            "yes",
        )
        self.preallocate_slots: bool = (
            env_prealloc if preallocate_slots is None else preallocate_slots
        )
        self.device = torch.device(device)
        self.dtype = dtype
        self.inv_freq = inv_freq.to(device=self.device, dtype=torch.float32)
        self.inv_freq_f64: Tensor = self.inv_freq.to(dtype=torch.float64)
        self.rotary_dim = int(self.inv_freq.shape[0] * 2)
        # Precomputed integer-position cos/sin LUT covering 16K positions + fast negative shifts
        lut_len = max(16384, self.sgf_config.frame_span + self.sgf_config.max_anchor_size + 8192)
        pos_f64 = torch.arange(lut_len, device=self.device, dtype=torch.float64)
        angles = pos_f64.unsqueeze(-1) * self.inv_freq_f64
        emb = torch.cat((angles, angles), dim=-1)
        self.cos_lut: Tensor = torch.cos(emb).to(dtype=torch.float32)
        self.sin_lut: Tensor = torch.sin(emb).to(dtype=torch.float32)
        self.pos_arange_lut: Tensor = torch.arange(16384, device=self.device, dtype=torch.float32)
        self._delta_rope_cache: dict[int, tuple[Tensor, Tensor]] = {}
        self._batch_delta_cache: tuple[tuple[int, ...], Tensor, Tensor] | None = None
        # Pre-allocated reusable read scratch buffers (zero torch.cat / torch.zeros per step)
        scratch_cap = (
            self.sgf_config.max_anchor_size
            + self.sgf_config.well_capacity
            + self.sgf_config.recalled_max
            + self.sgf_config.bridge_size
            + self.sgf_config.window_size
            + 2048
        )
        self.read_k_buf: Tensor = torch.empty(
            (1, num_kv_heads, scratch_cap, head_dim), dtype=dtype, device=self.device
        )
        self.read_v_buf: Tensor = torch.empty(
            (1, num_kv_heads, scratch_cap, head_dim), dtype=dtype, device=self.device
        )
        self.read_bias_buf: Tensor = torch.zeros(
            (1, num_kv_heads, scratch_cap), dtype=torch.float32, device=self.device
        )
        # Batched decode scratch buffers (grown on demand for B > 1 decode batches)
        tail_cap = self.sgf_config.bridge_size + self.sgf_config.window_size + 16
        self.dec_tail_cap: int = tail_cap
        self.dec_k_buf: Tensor = torch.empty(
            (16, num_kv_heads, 1280, head_dim), dtype=dtype, device=self.device
        )
        self.dec_v_buf: Tensor = torch.empty(
            (16, num_kv_heads, 1280, head_dim), dtype=dtype, device=self.device
        )
        self.dec_bias_buf: Tensor = torch.full(
            (16, num_kv_heads, 1280), float("-inf"), dtype=torch.float32, device=self.device
        )
        self.dec_tail_pre_k: Tensor = torch.empty(
            (16, num_kv_heads, tail_cap, head_dim), dtype=dtype, device=self.device
        )
        self.dec_tail_pos: Tensor = torch.empty(
            (16, tail_cap), dtype=torch.float32, device=self.device
        )
        self.dec_meta_gpu: Tensor = torch.zeros((16, 5), dtype=torch.int32, device=self.device)
        self.dec_meta_cpu: Tensor = torch.zeros(
            (16, 5), dtype=torch.int32, device="cpu", pin_memory=(self.device.type == "cuda")
        )
        self.dec_meta_cpu_list: Any = self.dec_meta_cpu.numpy()
        self.q_shift_buf: Tensor = torch.empty((16, 64, head_dim), dtype=dtype, device=self.device)
        self.k_shift_buf: Tensor = torch.empty(
            (16, num_kv_heads, head_dim), dtype=dtype, device=self.device
        )
        self.lse_buf: Tensor = torch.empty((16, 64), dtype=torch.float32, device=self.device)
        self.gist_attn_buf: Tensor = torch.empty(
            (16, num_kv_heads, self.sgf_config.well_capacity),
            dtype=torch.float32,
            device=self.device,
        )
        self.mono_ptrs_cpu: Tensor = torch.zeros((16, 4), dtype=torch.int64, device="cpu")
        self.mono_ptrs_gpu: Tensor = torch.zeros((16, 4), dtype=torch.int64, device=self.device)
        self.mono_goff_cpu: Tensor = torch.zeros((16,), dtype=torch.int32, device="cpu")
        self.mono_goff_gpu: Tensor = torch.zeros((16,), dtype=torch.int32, device=self.device)
        self._mono_cache_key: (
            tuple[tuple[tuple[int, int, int, int], ...], tuple[int, ...]] | None
        ) = None
        # Tracks (layer_idx, req_id, gist_ver, rope_L, synced_L, is_dirty, g_end) in dec_*_buf[row]
        self.dec_slot_owner: list[tuple[int, str, int, int, int, bool, int] | None] = [None] * 16
        self.dec_bias_buf.fill_(float("-inf"))
        half_rot = self.rotary_dim // 2

        inv_warm_key = (head_dim, half_rot, dtype)
        if (
            self.device.type == "cuda"
            and head_dim in (64, 128, 256)
            and half_rot in (16, 32, 64, 128)
            and inv_warm_key not in _WARMED_INV_ROPE_KERNELS
        ):
            _WARMED_INV_ROPE_KERNELS.add(inv_warm_key)
            dummy_x = torch.zeros((66, num_kv_heads + 2, head_dim), dtype=dtype, device=self.device)
            x_t = dummy_x[:, :num_kv_heads, :].transpose(0, 1)
            out_t = torch.empty((num_kv_heads, 66, head_dim), dtype=dtype, device=self.device)
            for warm_len in (1, 2, 64):
                _sgf_invert_rope_slice_kernel[(triton.cdiv(warm_len, 4), num_kv_heads)](
                    x_t,
                    out_t,
                    self.cos_lut,
                    self.sin_lut,
                    x_t.stride(0),
                    x_t.stride(1),
                    x_t.stride(2),
                    out_t.stride(0),
                    out_t.stride(1),
                    self.cos_lut.stride(0),
                    0,
                    warm_len,
                    HEAD_DIM=head_dim,
                    HALF_ROT=half_rot,
                    BLOCK_N=4,
                    num_warps=4,
                )

        g_warm_key = (head_dim, half_rot, dtype)
        if (
            self.device.type == "cuda"
            and head_dim in (64, 128, 256)
            and half_rot in (16, 32, 64, 128)
            and g_warm_key not in _WARMED_GIST_ROPE_KERNELS
        ):
            _WARMED_GIST_ROPE_KERNELS.add(g_warm_key)
            c_w = self.sgf_config.well_capacity
            dummy_pos = torch.zeros((num_kv_heads, c_w), dtype=torch.float32, device=self.device)
            dummy_valid = torch.zeros((num_kv_heads, c_w), dtype=torch.bool, device=self.device)
            dk_slice = self.dec_k_buf[0, :, :c_w, :]
            db_slice = self.dec_bias_buf[0, :, :c_w]
            for wb_flag in (False, True):
                _sgf_gist_rope_and_bias_into_kernel[(triton.cdiv(c_w, 4), num_kv_heads)](
                    dk_slice,
                    dummy_pos,
                    dummy_pos,
                    dummy_valid,
                    self.inv_freq,
                    dk_slice,
                    db_slice,
                    dk_slice.stride(0),
                    dk_slice.stride(1),
                    db_slice.stride(0),
                    c_w,
                    HEAD_DIM=head_dim,
                    HALF_ROT=half_rot,
                    BLOCK_C_TILE=4,
                    WRITE_BIAS=wb_flag,
                    num_warps=4,
                )
            self.dec_bias_buf.fill_(float("-inf"))
        self._layers: OrderedDict[tuple[int, str], SGFFieldLayer] = OrderedDict()
        self._free_layers: list[SGFFieldLayer] = []
        if self.preallocate_slots:
            for _ in range(self.max_resident_requests):
                self._free_layers.append(
                    SGFFieldLayer(
                        num_kv_heads=self.num_kv_heads,
                        head_dim=self.head_dim,
                        config=self.sgf_config,
                        device=self.device,
                        dtype=self.dtype,
                    )
                )
        # Cached gist RoPE + bias keyed by (layer_idx, req_id) -> (version, cached_L, k_rot, b)
        self._gist_cache: dict[tuple[int, str], tuple[int, int, Tensor, Tensor]] = {}
        # Fast contiguous identity-regime slot pool (L <= S, anchor == 0, recalled == 0):
        # Maps (layer_idx, req_id) -> slot_idx in id_k_buf / id_v_buf / id_bias_buf
        id_cap = self.sgf_config.frame_span
        self.id_cap: int = id_cap
        self.id_k_buf: Tensor = torch.empty(
            (16, num_kv_heads, id_cap, head_dim), dtype=dtype, device=self.device
        )
        self.id_v_buf: Tensor = torch.empty(
            (16, num_kv_heads, id_cap, head_dim), dtype=dtype, device=self.device
        )
        self.id_bias_buf: Tensor = torch.full(
            (16, num_kv_heads, id_cap), float("-inf"), dtype=torch.float32, device=self.device
        )
        self.id_slot_map: dict[tuple[int, str], int] = {}
        self.id_slot_len: dict[tuple[int, str], int] = {}
        self._next_id_slot: int = 0
        self.max_id_slots: int = 16
        self._batch_prefill_field: SGFFieldLayer | None = None
        if self.device.type == "cuda":
            self.get_batch_prefill_field(8)

        # Reusable contiguous bulk-ingest staging buffers & 16xB_max CUDA-graph macro-absorber
        ingest_cap = self.sgf_config.bridge_size + self.sgf_config.window_size + 8192
        self.ingest_k_buf: Tensor = torch.empty(
            (num_kv_heads, ingest_cap, head_dim), dtype=dtype, device=self.device
        )
        self.ingest_v_buf: Tensor = torch.empty(
            (num_kv_heads, ingest_cap, head_dim), dtype=dtype, device=self.device
        )
        self.ingest_pos_buf: Tensor = torch.empty(
            (ingest_cap,), dtype=torch.float32, device=self.device
        )
        self._bulk16_graph: torch.cuda.CUDAGraph | None = None
        self._bulk16_layer: SGFFieldLayer | None = None
        self._bulk16_k: Tensor | None = None
        self._bulk16_v: Tensor | None = None
        self._bulk16_pos: Tensor | None = None
        if (
            self.device.type == "cuda"
            and self.dtype in (torch.bfloat16, torch.float16)
            and self.sgf_config.n_wells >= 256
        ):
            self._ensure_bulk16_cudagraph()

        sh_warm_key = (half_rot, dtype)
        if (
            self.device.type == "cuda"
            and half_rot in (16, 32, 64, 128)
            and sh_warm_key not in _WARMED_SHIFT_SCALAR_KERNELS
        ):
            _WARMED_SHIFT_SCALAR_KERNELS.add(sh_warm_key)
            dummy_sh = torch.zeros((65, head_dim), dtype=dtype, device=self.device)
            for warm_nr in (16, 24, 65):
                _sgf_shift_rope_inplace_2d_kernel[(triton.cdiv(warm_nr, 4),)](
                    dummy_sh,
                    self.cos_lut[0],
                    self.sin_lut[0],
                    dummy_sh.stride(0),
                    warm_nr,
                    HALF_ROT=half_rot,
                    BLOCK_R=4,
                    num_warps=4,
                )

    def get_batch_prefill_field(self, min_reqs: int) -> SGFFieldLayer:
        """Return reusable multi-request `SGFFieldLayer` workspace (`>= min_reqs * H_kv` heads)."""
        need_h = max(8, min_reqs) * self.num_kv_heads
        if self._batch_prefill_field is None or self._batch_prefill_field.num_kv_heads < need_h:
            self._batch_prefill_field = SGFFieldLayer(
                num_kv_heads=need_h,
                head_dim=self.head_dim,
                config=self.sgf_config,
                device=self.device,
                dtype=self.dtype,
            )
        return self._batch_prefill_field

    def get_id_slot(self, layer_idx: int, req_id: str) -> int | None:
        key = (layer_idx, req_id)
        slot = self.id_slot_map.get(key)
        if slot is not None:
            return slot
        if self._next_id_slot >= self.max_id_slots:
            return None
        slot = self._next_id_slot
        self._next_id_slot += 1
        self.id_slot_map[key] = slot
        self.id_slot_len[key] = 0
        self.id_bias_buf[slot].fill_(float("-inf"))
        return slot

    def _get_delta_cos_sin(self, delta_pos: int) -> tuple[Tensor, Tensor]:
        abs_d = abs(delta_pos)
        if abs_d < self.cos_lut.shape[0]:
            cos_lut = self.cos_lut[abs_d]
            sin_lut = self.sin_lut[abs_d] if delta_pos >= 0 else -self.sin_lut[abs_d]
            return cos_lut, sin_lut
        cached = self._delta_rope_cache.get(delta_pos)
        if cached is not None:
            return cached
        if len(self._delta_rope_cache) >= 512:
            self._delta_rope_cache.clear()
        ang = float(delta_pos) * self.inv_freq_f64
        emb = torch.cat((ang, ang), dim=-1)
        cos = torch.cos(emb).to(dtype=torch.float32)
        sin = torch.sin(emb).to(dtype=torch.float32)
        self._delta_rope_cache[delta_pos] = (cos, sin)
        return cos, sin

    def shift_rope_scalar(self, x: Tensor, delta_pos: int) -> Tensor:
        """Apply exact constant position shift `R(delta_pos)` to `x[..., :rotary_dim]`."""
        if delta_pos == 0:
            return x
        rdim = self.rotary_dim
        half_rot = rdim // 2
        cos, sin = self._get_delta_cos_sin(delta_pos)
        if x.is_cuda and half_rot in (16, 32, 64, 128) and x.shape[-1] == self.head_dim:
            out = x.clone() if x.is_contiguous() else x.contiguous()
            flat = out.view(-1, self.head_dim)
            n_rows = int(flat.shape[0])
            if n_rows > 0:
                _sgf_shift_rope_inplace_2d_kernel[(triton.cdiv(n_rows, 4),)](
                    flat,
                    cos,
                    sin,
                    flat.stride(0),
                    n_rows,
                    HALF_ROT=half_rot,
                    BLOCK_R=4,
                    num_warps=4,
                )
            return out
        x_rot = x[..., :rdim].float()
        shifted = (x_rot * cos + _rotate_half(x_rot) * sin).to(dtype=x.dtype)
        if rdim == x.shape[-1]:
            return shifted
        return torch.cat((shifted, x[..., rdim:]), dim=-1)

    def _ensure_bulk16_cudagraph(self) -> None:
        """Capture a 16-step (`16 * bridge_size` tokens) CUDA graph for zero-CPU bulk absorption."""
        if self._bulk16_graph is not None or self.device.type != "cuda":
            return
        b_max = self.sgf_config.bridge_size
        chunk_16 = 16 * b_max
        gl = SGFFieldLayer(
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            config=self.sgf_config,
            device=self.device,
            dtype=self.dtype,
        )
        n_w = self.sgf_config.n_wells
        k_init = torch.zeros(
            (self.num_kv_heads, n_w, self.head_dim), dtype=self.dtype, device=self.device
        )
        p_init = torch.arange(n_w, dtype=torch.float32, device=self.device)
        gl.bulk_init_wells(k_init, k_init, p_init)

        gk = torch.zeros(
            (self.num_kv_heads, chunk_16, self.head_dim), dtype=self.dtype, device=self.device
        )
        gv = torch.zeros(
            (self.num_kv_heads, chunk_16, self.head_dim), dtype=self.dtype, device=self.device
        )
        gp = torch.zeros((chunk_16,), dtype=torch.float32, device=self.device)

        # Warmup on side stream before CUDAGraph capture
        s = torch.cuda.Stream(device=self.device)  # type: ignore[no-untyped-call]
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for step in range(16):
                c0 = step * b_max
                c1 = c0 + b_max
                gl.absorb_tokens(gk[:, c0:c1, :], gv[:, c0:c1, :], gp[c0:c1])
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=s):
                for step in range(16):
                    c0 = step * b_max
                    c1 = c0 + b_max
                    gl.absorb_tokens(gk[:, c0:c1, :], gv[:, c0:c1, :], gp[c0:c1])
        torch.cuda.current_stream(self.device).wait_stream(s)

        self._bulk16_layer = gl
        self._bulk16_k = gk
        self._bulk16_v = gv
        self._bulk16_pos = gp
        self._bulk16_graph = graph

    def absorb_bulk_stream(
        self,
        layer: SGFFieldLayer,
        k_seq: Tensor,
        v_seq: Tensor,
        pos_seq: Tensor,
    ) -> None:
        """Absorb `M` pre-RoPE tokens (`M % bridge_size == 0`) with 16x CUDAGraph acceleration."""
        b_max = self.sgf_config.bridge_size
        n_w = self.sgf_config.n_wells
        m_tot = int(k_seq.shape[1])
        cur = 0

        # Ensure layer has reached steady-state `_max_active_wells == n_wells` & `_free_idx_valid`
        while cur < m_tot and (layer._max_active_wells < n_w or not layer._free_idx_valid):
            end = min(cur + b_max, m_tot)
            layer.absorb_tokens(k_seq[:, cur:end, :], v_seq[:, cur:end, :], pos_seq[cur:end])
            cur = end

        chunk_16 = 16 * b_max
        can_use_graph = (
            (m_tot - cur) >= chunk_16
            and self.device.type == "cuda"
            and self.dtype in (torch.bfloat16, torch.float16)
            and layer.sink_token_lut is None
            and torch.cuda.get_sync_debug_mode() == 0
            and not torch.cuda.is_current_stream_capturing()
        )
        if can_use_graph:
            self._ensure_bulk16_cudagraph()
            gl = self._bulk16_layer
            gk = self._bulk16_k
            gv = self._bulk16_v
            gp = self._bulk16_pos
            graph = self._bulk16_graph
            if (
                gl is not None
                and gk is not None
                and gv is not None
                and gp is not None
                and graph is not None
            ):
                gl.kappa.copy_(layer.kappa)
                gl.nu.copy_(layer.nu)
                gl.mass.copy_(layer.mass)
                gl.pos.copy_(layer.pos)
                gl.attn_ema.copy_(layer.attn_ema)
                gl.monopoly_steps.copy_(layer.monopoly_steps)
                gl.topic_id.copy_(layer.topic_id)
                gl.valid_mask.copy_(layer.valid_mask)
                gl.codebook.copy_(layer.codebook)
                gl._codebook_tc.copy_(layer._codebook_tc)
                gl._codebook_inv_norm.copy_(layer._codebook_inv_norm)
                gl.codebook_initialized.copy_(layer.codebook_initialized)
                gl._free_idx_buf.copy_(layer._free_idx_buf)
                gl._free_idx_valid = True
                gl._max_active_wells = n_w

                n_replays = 0
                while cur + chunk_16 <= m_tot:
                    gk.copy_(k_seq[:, cur : cur + chunk_16, :])
                    gv.copy_(v_seq[:, cur : cur + chunk_16, :])
                    gp.copy_(pos_seq[cur : cur + chunk_16])
                    graph.replay()
                    cur += chunk_16
                    n_replays += 1

                layer.kappa.copy_(gl.kappa)
                layer.nu.copy_(gl.nu)
                layer.mass.copy_(gl.mass)
                layer.pos.copy_(gl.pos)
                layer.attn_ema.copy_(gl.attn_ema)
                layer.monopoly_steps.copy_(gl.monopoly_steps)
                layer.topic_id.copy_(gl.topic_id)
                layer.valid_mask.copy_(gl.valid_mask)
                layer.codebook.copy_(gl.codebook)
                layer._codebook_tc.copy_(gl._codebook_tc)
                layer._codebook_inv_norm.copy_(gl._codebook_inv_norm)
                layer.codebook_initialized.copy_(gl.codebook_initialized)
                layer._free_idx_buf.copy_(gl._free_idx_buf)
                layer._free_idx_valid = True
                layer._max_active_wells = n_w
                layer.has_gist = True
                layer.gist_version += n_replays * 16

        while cur < m_tot:
            end = min(cur + b_max, m_tot)
            layer.absorb_tokens(k_seq[:, cur:end, :], v_seq[:, cur:end, :], pos_seq[cur:end])
            cur = end

    def shift_rope_batch_deltas(self, x: Tensor, deltas: list[int]) -> Tensor:
        """Apply per-request shifts `deltas` (`len == B`) across `x` (`[B, H, D_h]`)."""
        d0 = deltas[0]
        if all(d == d0 for d in deltas):
            return self.shift_rope_scalar(x, d0)
        rdim = self.rotary_dim
        d_key = tuple(deltas)
        if self._batch_delta_cache is not None and self._batch_delta_cache[0] == d_key:
            _, cos_b, sin_b = self._batch_delta_cache
        else:
            lut_n = self.cos_lut.shape[0]
            if all(-lut_n < d <= 0 for d in deltas):
                idx_t = torch.tensor([-d for d in deltas], device=self.device, dtype=torch.long)
                cos_b = self.cos_lut.index_select(0, idx_t).unsqueeze(1)
                sin_b = (-self.sin_lut.index_select(0, idx_t)).unsqueeze(1)
            else:
                d_f64 = torch.tensor(deltas, device=self.device, dtype=torch.float64).unsqueeze(-1)
                ang = d_f64 * self.inv_freq_f64
                emb = torch.cat((ang, ang), dim=-1)
                cos_b = torch.cos(emb).to(dtype=torch.float32).unsqueeze(1)
                sin_b = torch.sin(emb).to(dtype=torch.float32).unsqueeze(1)
            self._batch_delta_cache = (d_key, cos_b, sin_b)
        x_rot = x[..., :rdim].float()
        shifted = (x_rot * cos_b + _rotate_half(x_rot) * sin_b).to(dtype=x.dtype)
        if rdim == x.shape[-1]:
            return shifted
        return torch.cat((shifted, x[..., rdim:]), dim=-1)

    def apply_rope_bounded_float(self, x: Tensor, positions: Tensor) -> Tensor:
        """Fast fp32 RoPE for bounded frame positions `positions <= 4096` (phase err < 1e-6)."""
        rdim = self.rotary_dim
        angles = positions.unsqueeze(-1) * self.inv_freq
        emb = torch.cat((angles, angles), dim=-1)
        x_rot = x[..., :rdim].float()
        rotated = (x_rot * torch.cos(emb) + _rotate_half(x_rot) * torch.sin(emb)).to(dtype=x.dtype)
        if rdim == x.shape[-1]:
            return rotated
        return torch.cat((rotated, x[..., rdim:]), dim=-1)

    def write_gist_rope_into(
        self,
        ly: SGFFieldLayer,
        dst_k: Tensor,
        dst_b: Tensor | None = None,
    ) -> None:
        """Compute gist frame positions and write rotated `kappa` (and optional bias) in-place."""
        gist_pos = ly.get_gist_frame_positions()
        half_rot = self.rotary_dim // 2
        c = self.sgf_config.well_capacity
        if (
            self.device.type == "cuda"
            and self.head_dim in (64, 128, 256)
            and half_rot in (16, 32, 64, 128)
            and dst_k.stride(-1) == 1
        ):
            write_b = dst_b is not None
            b_t = dst_b if dst_b is not None else self.dec_bias_buf[0, :, :c]
            _sgf_gist_rope_and_bias_into_kernel[(triton.cdiv(c, 4), self.num_kv_heads)](
                ly.kappa,
                gist_pos,
                ly.mass,
                ly.valid_mask,
                self.inv_freq,
                dst_k,
                b_t,
                dst_k.stride(0),
                dst_k.stride(1),
                b_t.stride(0),
                c,
                HEAD_DIM=self.head_dim,
                HALF_ROT=half_rot,
                BLOCK_C_TILE=4,
                WRITE_BIAS=write_b,
                num_warps=4,
            )
            return
        dst_k.copy_(self.apply_rope_bounded_float(ly.kappa, gist_pos))
        if dst_b is not None:
            dst_b.copy_(ly.get_gist_logit_bias())

    def apply_rope_inplace_int(self, buf: Tensor, start: int, length: int) -> None:
        """Apply forward RoPE in-place on `buf[..., :rotary_dim]` for `[start..start+length-1]`."""
        end = start + length
        rdim = self.rotary_dim
        if end > self.cos_lut.shape[0]:
            pos = torch.arange(start, end, device=self.device, dtype=torch.float32)
            buf.copy_(apply_rope_pos(buf, pos, self.inv_freq))
            return
        cos = self.cos_lut[start:end]
        sin = self.sin_lut[start:end]
        x_rot = buf[..., :rdim].float()
        buf[..., :rdim].copy_((x_rot * cos + _rotate_half(x_rot) * sin).to(dtype=buf.dtype))

    def apply_rope_from_pre_into(
        self,
        src_pre: Tensor,
        dst_post: Tensor,
        start: int,
        length: int,
    ) -> None:
        """Rotate `src_pre[..., :rotary_dim]` into `dst_post[..., :rotary_dim]` only."""
        end = start + length
        rdim = self.rotary_dim
        if end > self.cos_lut.shape[0]:
            pos = torch.arange(start, end, device=self.device, dtype=torch.float32)
            dst_post[..., :rdim].copy_(apply_rope_pos(src_pre[..., :rdim], pos, self.inv_freq))
            return
        cos = self.cos_lut[start:end]
        sin = self.sin_lut[start:end]
        x_rot = src_pre[..., :rdim].float()
        dst_post[..., :rdim].copy_(
            (x_rot * cos + _rotate_half(x_rot) * sin).to(dtype=dst_post.dtype)
        )

    def flush_dec_slot(self, slot_idx: int) -> None:
        """Materialize buffered decode tail from `dec_tail_pre_k` / `dec_v_buf` back to layer."""
        owner = self.dec_slot_owner[slot_idx]
        if owner is None:
            return
        l_idx, rid, g_ver, rope_l, sync_tok, is_dirty, g_end = owner
        if not is_dirty:
            return
        ly = self._layers.get((l_idx, rid))
        if ly is not None:
            b = ly.bridge_len
            w = ly.window_len
            if b > 0:
                ly.bridge_k[:, :b, :].copy_(self.dec_tail_pre_k[slot_idx, :, :b, :])
                ly.bridge_v[:, :b, :].copy_(self.dec_v_buf[slot_idx, :, g_end : g_end + b, :])
                ly.bridge_pos[:b].copy_(self.dec_tail_pos[slot_idx, :b])
            if w > 0:
                ly.window_k[:, :w, :].copy_(self.dec_tail_pre_k[slot_idx, :, b : b + w, :])
                ly.window_v[:, :w, :].copy_(
                    self.dec_v_buf[slot_idx, :, g_end + b : g_end + b + w, :]
                )
                ly.window_pos[:w].copy_(self.dec_tail_pos[slot_idx, b : b + w])
                ly.window_head = 0
            ly.tail_is_post_rope = False
        self.dec_slot_owner[slot_idx] = (l_idx, rid, g_ver, rope_l, sync_tok, False, g_end)

    def flush_all_dirty_dec_slots(self) -> None:
        """Flush all dirty batched-decode slots back into their `SGFFieldLayer` instances."""
        for idx, owner in enumerate(self.dec_slot_owner):
            if owner is not None and owner[5]:
                self.flush_dec_slot(idx)

    def flush_dirty_for_key(self, layer_idx: int, req_id: str) -> None:
        """Flush any dirty batched-decode slot matching `(layer_idx, req_id)`."""
        for idx, owner in enumerate(self.dec_slot_owner):
            if owner is not None and owner[0] == layer_idx and owner[1] == req_id and owner[5]:
                self.flush_dec_slot(idx)

    def apply_rope_int_slice(self, x: Tensor, start: int, length: int) -> Tensor:
        """Fast forward RoPE for contiguous integer positions `[start .. start + length - 1]`."""
        end = start + length
        if end > self.cos_lut.shape[0]:
            pos = torch.arange(start, end, device=self.device, dtype=torch.float32)
            return apply_rope_pos(x, pos, self.inv_freq)
        rdim = self.rotary_dim
        cos = self.cos_lut[start:end]
        sin = self.sin_lut[start:end]
        x_rot = x[..., :rdim].float()
        rotated = (x_rot * cos + _rotate_half(x_rot) * sin).to(dtype=x.dtype)
        if rdim == x.shape[-1]:
            return rotated
        return torch.cat((rotated, x[..., rdim:]), dim=-1)

    def invert_rope_int_slice(self, x: Tensor, start: int, length: int) -> Tensor:
        """Fast inverse RoPE for contiguous integer positions `[start .. start + length - 1]`."""
        end = start + length
        if end > self.cos_lut.shape[0]:
            pos = torch.arange(start, end, device=self.device, dtype=torch.float32)
            return invert_rope_pos(x, pos, self.inv_freq)
        half_rot = self.rotary_dim // 2
        if (
            x.is_cuda
            and x.ndim == 3
            and x.stride(-1) == 1
            and self.head_dim in (64, 128, 256)
            and half_rot in (16, 32, 64, 128)
        ):
            h_kv = x.shape[0]
            out = torch.empty((h_kv, length, self.head_dim), dtype=x.dtype, device=self.device)
            _sgf_invert_rope_slice_kernel[(triton.cdiv(length, 4), h_kv)](
                x,
                out,
                self.cos_lut,
                self.sin_lut,
                x.stride(0),
                x.stride(1),
                x.stride(2),
                out.stride(0),
                out.stride(1),
                self.cos_lut.stride(0),
                start,
                length,
                HEAD_DIM=self.head_dim,
                HALF_ROT=half_rot,
                BLOCK_N=4,
                num_warps=4,
            )
            return out
        rdim = self.rotary_dim
        cos = self.cos_lut[start:end]
        sin = self.sin_lut[start:end]
        x_rot = x[..., :rdim].float()
        unrotated = (x_rot * cos - _rotate_half(x_rot) * sin).to(dtype=x.dtype)
        if rdim == x.shape[-1]:
            return unrotated
        return torch.cat((unrotated, x[..., rdim:]), dim=-1)

    def current_tokens(self, layer_idx: int, req_id: str) -> int:
        """Return total tokens currently ingested for `(layer_idx, req_id)`."""
        key = (layer_idx, req_id)
        ly = self._layers.get(key)
        if ly is not None:
            return ly.total_tokens
        return self.id_slot_len.get(key, 0)

    def get_or_create(
        self,
        layer_idx: int,
        req_id: str,
        protected_req_ids: set[str] | None = None,
    ) -> SGFFieldLayer:
        key = (layer_idx, req_id)
        layer = self._layers.get(key)
        if layer is not None:
            if len(self._layers) >= self.max_resident_requests:
                self._layers.move_to_end(key)
            return layer
        if self._free_layers:
            layer = self._free_layers.pop()
            layer.reset()
        elif len(self._layers) >= self.max_resident_requests:
            evict_key: tuple[int, str] | None = None
            if protected_req_ids is not None:
                for cand_key in self._layers:
                    if cand_key[1] not in protected_req_ids:
                        evict_key = cand_key
                        break
            if evict_key is None:
                raise RuntimeError(
                    f"SGFSessionPool capacity exhausted ({self.max_resident_requests} active "
                    f"slots) while allocating {(layer_idx, req_id)}. Increase "
                    "SGF_VLLM_MAX_REQUESTS or release finished requests via "
                    "release_request() / reset_slot()."
                )
            layer = self._layers.pop(evict_key)
            self._gist_cache.pop(evict_key, None)
            self._mono_cache_key = None
            for idx, owner in enumerate(self.dec_slot_owner):
                if owner is not None and owner[0] == evict_key[0] and owner[1] == evict_key[1]:
                    self.dec_slot_owner[idx] = None
            layer.reset()
        else:
            layer = SGFFieldLayer(
                num_kv_heads=self.num_kv_heads,
                head_dim=self.head_dim,
                config=self.sgf_config,
                device=self.device,
                dtype=self.dtype,
            )
        self._layers[key] = layer
        return layer

    def reset_slot(self, layer_idx: int, req_id: str) -> None:
        """Reset per-slot state in place and recycle resident GPU buffers."""
        key = (layer_idx, req_id)
        old_layer = self._layers.pop(key, None)
        if old_layer is not None:
            old_layer.reset()
            if len(self._layers) + len(self._free_layers) < self.max_resident_requests:
                self._free_layers.append(old_layer)
        self._gist_cache.pop(key, None)
        self._mono_cache_key = None
        for idx, owner in enumerate(self.dec_slot_owner):
            if owner is not None and owner[0] == layer_idx and owner[1] == req_id:
                self.dec_slot_owner[idx] = None
        if key in self.id_slot_map:
            self.id_slot_len[key] = 0
            self.id_bias_buf[self.id_slot_map[key]].fill_(float("-inf"))

    def release_request(self, req_id: str) -> None:
        """Free (or recycle when `preallocate_slots=True`) all slots owned by `req_id`."""
        to_del = [k for k in self._layers if k[1] == req_id]
        for k in to_del:
            old_ly = self._layers.pop(k)
            if self.preallocate_slots and (
                len(self._layers) + len(self._free_layers) < self.max_resident_requests
            ):
                old_ly.reset()
                self._free_layers.append(old_ly)
            self._gist_cache.pop(k, None)
        if to_del:
            self._mono_cache_key = None
        for idx, owner in enumerate(self.dec_slot_owner):
            if owner is not None and owner[1] == req_id:
                self.dec_slot_owner[idx] = None
        id_del = [k for k in self.id_slot_map if k[1] == req_id]
        for k in id_del:
            del self.id_slot_map[k]
            self.id_slot_len.pop(k, None)

    def total_resident_bytes(self) -> int:
        return sum(layer.resident_bytes() for layer in self._layers.values())

    def total_pool_bytes(self) -> int:
        """Total bytes across both active `_layers` and pre-allocated `_free_layers`."""
        return self.total_resident_bytes() + sum(
            layer.resident_bytes() for layer in self._free_layers
        )


class SGFAttentionImpl(_VLLMAttentionImpl):  # type: ignore[misc]
    """vLLM V1 AttentionImpl backed by `SGFSessionPool` and `sgf_triton_attention`."""

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        *args: Any,
        pool: SGFSessionPool | None = None,
        layer_idx: int = 0,
        **kwargs: Any,
    ) -> None:
        if _VLLMAttentionImpl is not object and pool is None:
            super().__init__(
                num_heads,
                head_size,
                scale,
                num_kv_heads,
                *args,
                **kwargs,
            )
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.layer_idx = layer_idx
        if pool is not None:
            self.pool = pool
        else:
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            inv_freq: Tensor | None = None
            try:
                from vllm.config import get_current_vllm_config

                vcfg = get_current_vllm_config()
                cache_cfg = getattr(vcfg, "cache_config", None)
                if cache_cfg is not None and getattr(cache_cfg, "enable_prefix_caching", False):
                    raise ValueError(
                        "SGFAttentionBackend requires --no-enable-prefix-caching "
                        "(enable_prefix_caching=False) because prefix-cache hits skip "
                        "past-token ingestion into SGF wells."
                    )
                hf_tc = getattr(
                    vcfg.model_config,
                    "hf_text_config",
                    getattr(vcfg.model_config, "hf_config", None),
                )
                if hf_tc is not None:
                    inv_freq = _build_default_inv_freq(hf_tc, dev)
            except (ImportError, AttributeError, RuntimeError, AssertionError) as exc:
                logger.warning(
                    "SGFAttentionImpl could not read vLLM config (%s); "
                    "falling back to default RoPE base 10,000,000.",
                    exc,
                )
                inv_freq = None
            if inv_freq is None:
                rotary_dim = max(32, head_size // 4)
                inv_freq = (
                    1.0
                    / (
                        10_000_000.0
                        ** (
                            torch.arange(0, rotary_dim, 2, dtype=torch.float64, device=dev)
                            / rotary_dim
                        )
                    )
                ).to(dtype=torch.float32)
            self.pool = SGFSessionPool(
                num_kv_heads=num_kv_heads,
                head_dim=head_size,
                inv_freq=inv_freq,
                device=dev,
                dtype=torch.bfloat16,
            )
        self._pending_recalled: tuple[Tensor, Tensor, int] | None = None
        if pool is None:
            _ACTIVE_SGF_IMPLS.append(self)
        self._maybe_warmup_attn_and_monopoly()

    def _maybe_warmup_attn_and_monopoly(self) -> None:
        if self.pool.device.type != "cuda" or self.head_size not in (64, 128, 256):
            return
        groups = self.num_heads // self.num_kv_heads
        c = self.pool.sgf_config.well_capacity
        block_c = triton.next_power_of_2(max(c, 16))
        if groups > 16 or block_c > 2048:
            return
        wkey = (self.num_heads, self.num_kv_heads, self.head_size, block_c, self.pool.dtype)
        if wkey in _WARMED_ATTN_MONO_KERNELS:
            return
        _WARMED_ATTN_MONO_KERNELS.add(wkey)

        if self.num_heads > self.pool.lse_buf.shape[1]:
            self.pool.lse_buf = torch.empty(
                (self.pool.lse_buf.shape[0], self.num_heads),
                dtype=torch.float32,
                device=self.pool.device,
            )

        # Pre-warm strided (Q=1, even & odd K) and contiguous (Q=1, Q=32) Triton attention variants
        q1 = torch.zeros(
            (2, self.num_heads, 1, self.head_size),
            dtype=self.pool.dtype,
            device=self.pool.device,
        )
        for k_w in (64, 65):
            if k_w <= self.pool.dec_k_buf.shape[2]:
                sgf_triton_attention(
                    q1,
                    self.pool.dec_k_buf[:2, :, :k_w, :],
                    self.pool.dec_v_buf[:2, :, :k_w, :],
                    self.pool.dec_bias_buf[:2, :, :k_w],
                    sm_scale=self.scale,
                    out_lse=self.pool.lse_buf[:2, : self.num_heads],
                )
                sgf_triton_attention(
                    q1,
                    self.pool.dec_k_buf[:2, :, :k_w, :],
                    self.pool.dec_v_buf[:2, :, :k_w, :],
                    self.pool.dec_bias_buf[:2, :, :k_w],
                    sm_scale=self.scale,
                )
        for q_w in (1, 2, 32, 33):
            qc = torch.zeros(
                (1, self.num_heads, q_w, self.head_size),
                dtype=self.pool.dtype,
                device=self.pool.device,
            )
            for k_w in (64, 65, 66):
                if k_w >= q_w and k_w <= self.pool.read_k_buf.shape[2]:
                    sgf_triton_attention(
                        qc,
                        self.pool.read_k_buf[:, :, :k_w, :],
                        self.pool.read_v_buf[:, :, :k_w, :],
                        self.pool.read_bias_buf[:, :, :k_w],
                        sm_scale=self.scale,
                        out_lse=self.pool.lse_buf[:1, : self.num_heads],
                    )
                    sgf_triton_attention(
                        qc,
                        self.pool.read_k_buf[:, :, :k_w, :],
                        self.pool.read_v_buf[:, :, :k_w, :],
                        self.pool.read_bias_buf[:, :, :k_w],
                        sm_scale=self.scale,
                    )

        dummy_ly = SGFFieldLayer(
            self.num_kv_heads,
            self.head_size,
            self.pool.sgf_config,
            self.pool.device,
            self.pool.dtype,
        )
        dummy_ly.has_gist = True
        self._update_monopoly_from_lse(
            [dummy_ly, dummy_ly],
            self.pool.q_shift_buf[:2, : self.num_heads, :],
            self.pool.dec_k_buf[:2, :, : max(64, c), :],
            self.pool.dec_bias_buf[:2, :, : max(64, c)],
            self.pool.lse_buf[:2, : self.num_heads],
            [0, 0],
        )
        half_rot = self.pool.rotary_dim // 2
        if half_rot in (16, 32, 64, 128):
            if self.num_heads > self.pool.q_shift_buf.shape[1]:
                self.pool.q_shift_buf = torch.empty(
                    (self.pool.q_shift_buf.shape[0], self.num_heads, self.head_size),
                    dtype=self.pool.dtype,
                    device=self.pool.device,
                )
            dqkv = torch.zeros(
                (2, self.num_heads + 2 * self.num_kv_heads, self.head_size),
                dtype=self.pool.dtype,
                device=self.pool.device,
            )
            dq = dqkv[:, : self.num_heads, :]
            for k_w in (64, 65):
                if k_w <= self.pool.dec_k_buf.shape[2]:
                    sgf_triton_attention(
                        q1,
                        self.pool.dec_k_buf[:2, :, :k_w, :],
                        self.pool.dec_v_buf[:2, :, :k_w, :],
                        self.pool.dec_bias_buf[:2, :, :k_w],
                        sm_scale=self.scale,
                        out_lse=self.pool.lse_buf[:2, : self.num_heads],
                        out=dq.unsqueeze(2),
                    )
            groups_w = self.num_heads // self.num_kv_heads
            dq_c = torch.zeros(
                (2, self.num_heads, self.head_size), dtype=self.pool.dtype, device=self.pool.device
            )
            dk_c = torch.zeros(
                (2, self.num_kv_heads, self.head_size),
                dtype=self.pool.dtype,
                device=self.pool.device,
            )
            self.pool.dec_meta_gpu.fill_(-1)
            for warm_mt in (0, 1):
                _sgf_batched_decode_tail_step_kernel[(1, self.num_kv_heads, 1)](
                    self.pool.dec_tail_pre_k,
                    self.pool.dec_tail_pos,
                    self.pool.dec_k_buf,
                    self.pool.dec_v_buf,
                    self.pool.dec_bias_buf,
                    dq_c,
                    self.pool.q_shift_buf,
                    dk_c,
                    dk_c,
                    self.pool.cos_lut,
                    self.pool.sin_lut,
                    self.pool.dec_meta_gpu,
                    self.pool.dec_tail_pre_k.stride(0),
                    self.pool.dec_tail_pre_k.stride(1),
                    self.pool.dec_tail_pre_k.stride(2),
                    self.pool.dec_tail_pos.stride(0),
                    self.pool.dec_k_buf.stride(0),
                    self.pool.dec_k_buf.stride(1),
                    self.pool.dec_k_buf.stride(2),
                    self.pool.dec_bias_buf.stride(0),
                    self.pool.dec_bias_buf.stride(1),
                    dq_c.stride(0),
                    dq_c.stride(1),
                    self.pool.q_shift_buf.stride(0),
                    self.pool.q_shift_buf.stride(1),
                    dk_c.stride(0),
                    dk_c.stride(1),
                    dk_c.stride(0),
                    dk_c.stride(1),
                    self.pool.cos_lut.stride(0),
                    0,
                    warm_mt,
                    int(self.pool.cos_lut.shape[0]),
                    HEAD_DIM=self.head_size,
                    HALF_ROT=half_rot,
                    GROUPS=groups_w,
                    BLOCK_T=4,
                    num_warps=4,
                )
            self.pool.dec_meta_gpu.zero_()

    def _fill_kv_and_bias_into(
        self,
        req_id: str,
        layer: SGFFieldLayer,
        k_cur_post: Tensor,
        v_cur: Tensor,
        k_dst: Tensor,
        v_dst: Tensor,
        b_dst: Tensor,
    ) -> int:
        """Fill `[H_kv, K_total, D_h]` KV and `[H_kv, K_total]` bias into pre-allocated slices."""
        cfg = self.pool.sgf_config

        a = layer.anchor_len
        r = layer.recalled_len
        b = layer.bridge_len
        w = layer.window_len
        q_len = k_cur_post.shape[1]
        s = cfg.frame_span
        bounded = (layer.total_tokens + r) > (a + s)
        tail_start_i = a + s - (r + b + w)
        off = 0

        if a > 0:
            k_dst[:, off : off + a, :].copy_(layer.anchor_k[:, :a, :])
            self.pool.apply_rope_inplace_int(k_dst[:, off : off + a, :], 0, a)
            v_dst[:, off : off + a, :].copy_(layer.anchor_v[:, :a, :])
            b_dst[:, off : off + a].zero_()
            off += a

        if layer.has_gist:
            c = cfg.well_capacity
            cache_key = (self.layer_idx, req_id)
            cached = self.pool._gist_cache.get(cache_key)
            if cached is not None and cached[0] == layer.gist_version:
                b_gist = cached[3]
                if not bounded or (layer.total_tokens - cached[1]) < 8:
                    k_gist_rot = cached[2]
                else:
                    gist_pos = layer.get_gist_frame_positions()
                    k_gist_rot = self.pool.apply_rope_bounded_float(layer.kappa, gist_pos)
                    self.pool._gist_cache[cache_key] = (
                        layer.gist_version,
                        layer.total_tokens,
                        k_gist_rot,
                        b_gist,
                    )
            else:
                gist_pos = layer.get_gist_frame_positions()
                k_gist_rot = self.pool.apply_rope_bounded_float(layer.kappa, gist_pos)
                b_gist = layer.get_gist_logit_bias()
                self.pool._gist_cache[cache_key] = (
                    layer.gist_version,
                    layer.total_tokens,
                    k_gist_rot,
                    b_gist,
                )
            k_dst[:, off : off + c, :].copy_(k_gist_rot)
            b_dst[:, off : off + c].copy_(b_gist)
            v_dst[:, off : off + c, :].copy_(layer.nu)
            off += c

        tail_off = off
        if r > 0:
            k_dst[:, off : off + r, :].copy_(layer.recalled_k[:, :r, :])
            v_dst[:, off : off + r, :].copy_(layer.recalled_v[:, :r, :])
            off += r
        if b > 0:
            k_dst[:, off : off + b, :].copy_(layer.bridge_k[:, :b, :])
            v_dst[:, off : off + b, :].copy_(layer.bridge_v[:, :b, :])
            off += b
        if w > 0:
            head = layer.window_head
            if head == 0 or w < cfg.window_size:
                k_dst[:, off : off + w, :].copy_(layer.window_k[:, :w, :])
                v_dst[:, off : off + w, :].copy_(layer.window_v[:, :w, :])
            else:
                p1 = w - head
                k_dst[:, off : off + p1, :].copy_(layer.window_k[:, head:w, :])
                k_dst[:, off + p1 : off + w, :].copy_(layer.window_k[:, :head, :])
                v_dst[:, off : off + p1, :].copy_(layer.window_v[:, head:w, :])
                v_dst[:, off + p1 : off + w, :].copy_(layer.window_v[:, :head, :])
            off += w

        tail_len = off - tail_off
        if tail_len > 0:
            if not (layer.tail_is_post_rope and not bounded and r == 0):
                if layer.tail_is_post_rope:
                    if w > 0 and layer.window_head != 0:
                        head = layer.window_head
                        layer.window_k[:, :w, :].copy_(
                            torch.cat(
                                (layer.window_k[:, head:w, :], layer.window_k[:, :head, :]),
                                dim=1,
                            )
                        )
                        layer.window_v[:, :w, :].copy_(
                            torch.cat(
                                (layer.window_v[:, head:w, :], layer.window_v[:, :head, :]),
                                dim=1,
                            )
                        )
                        layer.window_pos[:w].copy_(
                            torch.cat((layer.window_pos[head:w], layer.window_pos[:head]), dim=0)
                        )
                        layer.window_head = 0
                    if b > 0:
                        b_start_old = max(0, layer.total_tokens - b - w)
                        layer.bridge_k[:, :b, :].copy_(
                            self.pool.invert_rope_int_slice(
                                layer.bridge_k[:, :b, :], b_start_old, b
                            )
                        )
                        k_dst[:, tail_off + r : tail_off + r + b, :].copy_(layer.bridge_k[:, :b, :])
                    if w > 0:
                        w_start_old = max(0, layer.total_tokens - w)
                        layer.window_k[:, :w, :].copy_(
                            self.pool.invert_rope_int_slice(
                                layer.window_k[:, :w, :], w_start_old, w
                            )
                        )
                        k_dst[:, tail_off + r + b : off, :].copy_(layer.window_k[:, :w, :])
                    layer.tail_is_post_rope = False
                t_start = tail_start_i if bounded else max(a, layer.total_tokens - b - w)
                self.pool.apply_rope_inplace_int(k_dst[:, tail_off:off, :], t_start, tail_len)
            b_dst[:, tail_off:off].zero_()

        k_dst[:, off : off + q_len, :].copy_(k_cur_post)
        v_dst[:, off : off + q_len, :].copy_(v_cur)
        b_dst[:, off : off + q_len].zero_()
        return off + q_len

    def _assemble_kv_and_bias(
        self,
        req_id: str,
        layer: SGFFieldLayer,
        k_cur_post: Tensor,
        v_cur: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Assemble `[1, H_kv, K_total, D_h]` KV tensors and compact `[1, H_kv, K_total]` bias."""
        cfg = self.pool.sgf_config
        total_k = (
            layer.anchor_len
            + (cfg.well_capacity if layer.has_gist else 0)
            + layer.recalled_len
            + layer.bridge_len
            + layer.window_len
            + k_cur_post.shape[1]
        )
        if total_k > self.pool.read_k_buf.shape[2]:
            new_cap = max(total_k, self.pool.read_k_buf.shape[2] * 2)
            self.pool.read_k_buf = torch.empty(
                (1, self.num_kv_heads, new_cap, self.head_size),
                dtype=self.pool.dtype,
                device=self.pool.device,
            )
            self.pool.read_v_buf = torch.empty(
                (1, self.num_kv_heads, new_cap, self.head_size),
                dtype=self.pool.dtype,
                device=self.pool.device,
            )
            self.pool.read_bias_buf = torch.zeros(
                (1, self.num_kv_heads, new_cap),
                dtype=torch.float32,
                device=self.pool.device,
            )

        self._fill_kv_and_bias_into(
            req_id,
            layer,
            k_cur_post,
            v_cur,
            self.pool.read_k_buf[0],
            self.pool.read_v_buf[0],
            self.pool.read_bias_buf[0],
        )
        return (
            self.pool.read_k_buf[:, :, :total_k, :],
            self.pool.read_v_buf[:, :, :total_k, :],
            self.pool.read_bias_buf[:, :, :total_k],
        )

    def _frame_q_start(self, layer: SGFFieldLayer) -> int:
        cap = max(layer.anchor_len, self.pool.anchor_target) + self.pool.sgf_config.frame_span
        return min(layer.total_tokens + layer.recalled_len, cap)

    def _ingest_single_layer(
        self,
        layer: SGFFieldLayer,
        k_cur: Tensor,
        v_cur: Tensor,
        k_is_pre_rope: bool = False,
    ) -> None:
        """Ingest `k_cur, v_cur` (`[H_kv, Q, D_h]`) into `anchor -> window -> bridge -> gist`."""
        q_len = k_cur.shape[1]
        w_max = self.pool.sgf_config.window_size
        b_max = self.pool.sgf_config.bridge_size
        a_target = self.pool.anchor_target

        # Bulk prefill fast path for empty layer with q_len > a_target + w_max:
        # De-rotate once from frame_q_start, pin [0 : a_target] anchor, absorb middle into gist,
        # and copy tail into window.
        if layer.total_tokens == 0 and q_len > (a_target + w_max):
            q_start = self._frame_q_start(layer)
            t_end = q_len
            true_pos = (
                self.pool.pos_arange_lut[:t_end]
                if t_end <= self.pool.pos_arange_lut.shape[0]
                else torch.arange(0, t_end, device=self.pool.device, dtype=torch.float32)
            )
            k_all_pre = (
                k_cur if k_is_pre_rope else self.pool.invert_rope_int_slice(k_cur, q_start, q_len)
            )
            if a_target > 0:
                layer.anchor_k[:, :a_target, :].copy_(k_all_pre[:, :a_target, :])
                layer.anchor_v[:, :a_target, :].copy_(v_cur[:, :a_target, :])
                layer.anchor_len = a_target
            n_gist_end = q_len - w_max
            n_gist = n_gist_end - a_target
            n_init = min(n_gist, self.pool.sgf_config.n_wells)
            layer.bulk_init_wells(
                k_all_pre[:, a_target : a_target + n_init, :],
                v_cur[:, a_target : a_target + n_init, :],
                true_pos[a_target : a_target + n_init],
            )
            cur = a_target + n_init
            rem_init = n_gist_end - cur
            full_init = (rem_init // b_max) * b_max
            if full_init > 0:
                self.pool.absorb_bulk_stream(
                    layer,
                    k_all_pre[:, cur : cur + full_init, :],
                    v_cur[:, cur : cur + full_init, :],
                    true_pos[cur : cur + full_init],
                )
                cur += full_init
            while cur < n_gist_end:
                end = min(cur + b_max, n_gist_end)
                layer.absorb_tokens(
                    k_all_pre[:, cur:end, :],
                    v_cur[:, cur:end, :],
                    true_pos[cur:end],
                )
                cur = end
            layer.window_k[:, :w_max, :].copy_(k_all_pre[:, n_gist_end:q_len, :])
            layer.window_v[:, :w_max, :].copy_(v_cur[:, n_gist_end:q_len, :])
            layer.window_pos[:w_max].copy_(true_pos[n_gist_end:q_len])
            layer.window_len = w_max
            layer.window_head = 0
            layer.tail_is_post_rope = False
            layer.total_tokens = q_len
            return

        if a_target > 0 and layer.tail_is_post_rope and layer.total_tokens == 0:
            layer.tail_is_post_rope = False

        if layer.tail_is_post_rope or k_is_pre_rope:
            k_store = k_cur
        else:
            q_start = self._frame_q_start(layer)
            k_store = self.pool.invert_rope_int_slice(k_cur, q_start, q_len)

        t_end = layer.total_tokens + q_len
        if t_end <= self.pool.pos_arange_lut.shape[0]:
            true_pos = self.pool.pos_arange_lut[layer.total_tokens : t_end]
        else:
            true_pos = torch.arange(
                layer.total_tokens, t_end, device=self.pool.device, dtype=torch.float32
            )

        # Direct ring-bypass fast path for large continuation chunks (eliminates ~18K .copy_())
        if (
            layer.anchor_len == a_target
            and layer.window_len == w_max
            and not layer.tail_is_post_rope
            and layer.sink_token_lut is None
            and q_len >= w_max
        ):
            b_cur = layer.bridge_len
            n_new_evict = q_len - w_max
            m_evict = b_cur + w_max + n_new_evict
            if m_evict > self.pool.ingest_k_buf.shape[1]:
                new_ic = max(m_evict, self.pool.ingest_k_buf.shape[1] * 2)
                self.pool.ingest_k_buf = torch.empty(
                    (self.num_kv_heads, new_ic, self.head_size),
                    dtype=self.pool.dtype,
                    device=self.pool.device,
                )
                self.pool.ingest_v_buf = torch.empty(
                    (self.num_kv_heads, new_ic, self.head_size),
                    dtype=self.pool.dtype,
                    device=self.pool.device,
                )
                self.pool.ingest_pos_buf = torch.empty(
                    (new_ic,), dtype=torch.float32, device=self.pool.device
                )

            ik = self.pool.ingest_k_buf
            iv = self.pool.ingest_v_buf
            ip = self.pool.ingest_pos_buf
            off_e = 0
            if b_cur > 0:
                ik[:, :b_cur, :].copy_(layer.bridge_k[:, :b_cur, :])
                iv[:, :b_cur, :].copy_(layer.bridge_v[:, :b_cur, :])
                ip[:b_cur].copy_(layer.bridge_pos[:b_cur])
                off_e = b_cur
            head = layer.window_head
            if head == 0:
                ik[:, off_e : off_e + w_max, :].copy_(layer.window_k[:, :w_max, :])
                iv[:, off_e : off_e + w_max, :].copy_(layer.window_v[:, :w_max, :])
                ip[off_e : off_e + w_max].copy_(layer.window_pos[:w_max])
            else:
                p1 = w_max - head
                ik[:, off_e : off_e + p1, :].copy_(layer.window_k[:, head:w_max, :])
                ik[:, off_e + p1 : off_e + w_max, :].copy_(layer.window_k[:, :head, :])
                iv[:, off_e : off_e + p1, :].copy_(layer.window_v[:, head:w_max, :])
                iv[:, off_e + p1 : off_e + w_max, :].copy_(layer.window_v[:, :head, :])
                ip[off_e : off_e + p1].copy_(layer.window_pos[head:w_max])
                ip[off_e + p1 : off_e + w_max].copy_(layer.window_pos[:head])
            off_e += w_max
            if n_new_evict > 0:
                ik[:, off_e:m_evict, :].copy_(k_store[:, :n_new_evict, :])
                iv[:, off_e:m_evict, :].copy_(v_cur[:, :n_new_evict, :])
                ip[off_e:m_evict].copy_(true_pos[:n_new_evict])

            rem_b = m_evict % b_max
            m_absorb = m_evict - rem_b
            if m_absorb > 0:
                self.pool.absorb_bulk_stream(
                    layer, ik[:, :m_absorb, :], iv[:, :m_absorb, :], ip[:m_absorb]
                )
            if rem_b > 0:
                layer.bridge_k[:, :rem_b, :].copy_(ik[:, m_absorb:m_evict, :])
                layer.bridge_v[:, :rem_b, :].copy_(iv[:, m_absorb:m_evict, :])
                layer.bridge_pos[:rem_b].copy_(ip[m_absorb:m_evict])
            layer.bridge_len = rem_b

            layer.window_k[:, :w_max, :].copy_(k_store[:, n_new_evict:q_len, :])
            layer.window_v[:, :w_max, :].copy_(v_cur[:, n_new_evict:q_len, :])
            layer.window_pos[:w_max].copy_(true_pos[n_new_evict:q_len])
            layer.window_len = w_max
            layer.window_head = 0
            layer.total_tokens += q_len
            return

        cursor = 0
        if layer.anchor_len < a_target:
            take_a = min(a_target - layer.anchor_len, q_len)
            a_end = layer.anchor_len + take_a
            layer.anchor_k[:, layer.anchor_len : a_end, :].copy_(k_store[:, :take_a, :])
            layer.anchor_v[:, layer.anchor_len : a_end, :].copy_(v_cur[:, :take_a, :])
            layer.anchor_len = a_end
            cursor += take_a
        while cursor < q_len:
            rem = q_len - cursor
            space_w = w_max - layer.window_len
            if space_w > 0:
                take = min(space_w, rem)
                w_end = layer.window_len + take
                layer.window_k[:, layer.window_len : w_end, :].copy_(
                    k_store[:, cursor : cursor + take, :]
                )
                layer.window_v[:, layer.window_len : w_end, :].copy_(
                    v_cur[:, cursor : cursor + take, :]
                )
                layer.window_pos[layer.window_len : w_end].copy_(true_pos[cursor : cursor + take])
                layer.window_len = w_end
                cursor += take
            else:
                space_b = b_max - layer.bridge_len
                if space_b == 0:
                    self._flush_bridge_layer(layer)
                    space_b = b_max
                shift = min(rem, space_b, w_max)
                head = layer.window_head
                b_end = layer.bridge_len + shift

                if head + shift <= w_max:
                    layer.bridge_k[:, layer.bridge_len : b_end, :].copy_(
                        layer.window_k[:, head : head + shift, :]
                    )
                    layer.bridge_v[:, layer.bridge_len : b_end, :].copy_(
                        layer.window_v[:, head : head + shift, :]
                    )
                    layer.bridge_pos[layer.bridge_len : b_end].copy_(
                        layer.window_pos[head : head + shift]
                    )
                    layer.window_k[:, head : head + shift, :].copy_(
                        k_store[:, cursor : cursor + shift, :]
                    )
                    layer.window_v[:, head : head + shift, :].copy_(
                        v_cur[:, cursor : cursor + shift, :]
                    )
                    layer.window_pos[head : head + shift].copy_(true_pos[cursor : cursor + shift])
                    layer.window_head = (head + shift) % w_max
                else:
                    p1 = w_max - head
                    p2 = shift - p1
                    layer.bridge_k[:, layer.bridge_len : layer.bridge_len + p1, :].copy_(
                        layer.window_k[:, head:w_max, :]
                    )
                    layer.bridge_k[:, layer.bridge_len + p1 : b_end, :].copy_(
                        layer.window_k[:, :p2, :]
                    )
                    layer.bridge_v[:, layer.bridge_len : layer.bridge_len + p1, :].copy_(
                        layer.window_v[:, head:w_max, :]
                    )
                    layer.bridge_v[:, layer.bridge_len + p1 : b_end, :].copy_(
                        layer.window_v[:, :p2, :]
                    )
                    layer.bridge_pos[layer.bridge_len : layer.bridge_len + p1].copy_(
                        layer.window_pos[head:w_max]
                    )
                    layer.bridge_pos[layer.bridge_len + p1 : b_end].copy_(layer.window_pos[:p2])
                    layer.window_k[:, head:w_max, :].copy_(k_store[:, cursor : cursor + p1, :])
                    layer.window_k[:, :p2, :].copy_(k_store[:, cursor + p1 : cursor + shift, :])
                    layer.window_v[:, head:w_max, :].copy_(v_cur[:, cursor : cursor + p1, :])
                    layer.window_v[:, :p2, :].copy_(v_cur[:, cursor + p1 : cursor + shift, :])
                    layer.window_pos[head:w_max].copy_(true_pos[cursor : cursor + p1])
                    layer.window_pos[:p2].copy_(true_pos[cursor + p1 : cursor + shift])
                    layer.window_head = p2

                layer.bridge_len = b_end
                cursor += shift

                if layer.bridge_len >= b_max:
                    self._flush_bridge_layer(layer)

        layer.total_tokens += q_len

    def _promote_id_slot_to_field(self, req_id: str) -> SGFFieldLayer:
        """Promote a request from the fast identity-regime slot buffer into `SGFFieldLayer`."""
        key = (self.layer_idx, req_id)
        layer = self.pool.get_or_create(
            self.layer_idx, req_id, protected_req_ids=getattr(self, "_step_active_reqs", None)
        )
        slot = self.pool.id_slot_map.pop(key, None)
        cur_len = self.pool.id_slot_len.pop(key, 0)
        if slot is not None and cur_len > 0:
            self._ingest_single_layer(
                layer,
                self.pool.id_k_buf[slot, :, :cur_len, :],
                self.pool.id_v_buf[slot, :, :cur_len, :],
            )
        return layer

    def forward_single_request(
        self,
        req_id: str,
        query: Tensor,
        key: Tensor,
        value: Tensor,
    ) -> Tensor:
        """Run one SGF forward step for `req_id` using `sgf_triton_attention`.

        Args:
            req_id: Unique vLLM request identifier.
            query: `[Q, H_q, D_h]` post-RoPE query tensor.
            key: `[Q, H_kv, D_h]` post-RoPE key tensor.
            value: `[Q, H_kv, D_h]` value tensor.

        Returns:
            `out`: `[Q, H_q, D_h]` attention output.
        """
        key_id = (self.layer_idx, req_id)
        q_len = query.shape[0]
        # Fast contiguous identity-regime path while L <= S and anchor_target == 0
        if (
            self.pool.anchor_target == 0
            and self._pending_recalled is None
            and key_id not in self.pool._layers
        ):
            cur_len = self.pool.id_slot_len.get(key_id, 0)
            slot = (
                self.pool.get_id_slot(self.layer_idx, req_id)
                if cur_len + q_len <= self.pool.id_cap
                else None
            )
            if slot is not None:
                k_cur = key.transpose(0, 1)
                v_cur = value.transpose(0, 1)
                new_len = cur_len + q_len
                self.pool.id_k_buf[slot, :, cur_len:new_len, :].copy_(k_cur)
                self.pool.id_v_buf[slot, :, cur_len:new_len, :].copy_(v_cur)
                self.pool.id_bias_buf[slot, :, cur_len:new_len].zero_()
                self.pool.id_slot_len[key_id] = new_len
                q_b = query.transpose(0, 1).unsqueeze(0)
                out_b = sgf_triton_attention(
                    q_b,
                    self.pool.id_k_buf[slot : slot + 1, :, :new_len, :],
                    self.pool.id_v_buf[slot : slot + 1, :, :new_len, :],
                    self.pool.id_bias_buf[slot : slot + 1, :, :new_len],
                    sm_scale=self.scale,
                )
                return out_b[0].transpose(0, 1)
            layer = self._promote_id_slot_to_field(req_id)
        else:
            layer = self.pool.get_or_create(
                self.layer_idx, req_id, protected_req_ids=getattr(self, "_step_active_reqs", None)
            )
        self.pool.flush_dirty_for_key(self.layer_idx, req_id)

        # Inject pending Stage 2 Orbital Recall KV blocks into [recalled pool] when ready
        if self._pending_recalled is not None:
            rec_k, rec_v, inject_at = self._pending_recalled
            if layer.total_tokens + q_len >= inject_at:
                r_cur = min(int(rec_k.shape[1]), self.pool.sgf_config.recalled_max)
                layer.recalled_k[:, :r_cur, :].copy_(
                    rec_k[:, :r_cur, :].to(device=self.pool.device, dtype=self.pool.dtype)
                )
                layer.recalled_v[:, :r_cur, :].copy_(
                    rec_v[:, :r_cur, :].to(device=self.pool.device, dtype=self.pool.dtype)
                )
                layer.recalled_len = r_cur
                self._pending_recalled = None

        q_b = query.transpose(0, 1).unsqueeze(0)  # [1, H_q, Q, D_h]
        k_cur = key.transpose(0, 1)  # [H_kv, Q, D_h]
        v_cur = value.transpose(0, 1)

        if layer.total_tokens == 0 and layer.recalled_len == 0:
            # Initial prefill on empty layer has zero gist/tail bias -> zero-copy cuDNN FlashAttn
            out_b = F.scaled_dot_product_attention(
                q_b,
                k_cur.unsqueeze(0),
                v_cur.unsqueeze(0),
                is_causal=(q_len > 1),
                scale=self.scale,
                enable_gqa=True,
            )
            self._ingest_single_layer(layer, k_cur, v_cur)
            return out_b[0].transpose(0, 1)

        # Shift vLLM true-position RoPE [true_start ..] into bounded SGF frame [frame_q_start ..]
        delta = self._frame_q_start(layer) - layer.total_tokens
        if delta != 0:
            q_b = self.pool.shift_rope_scalar(q_b, delta)
            k_cur = self.pool.shift_rope_scalar(k_cur, delta)

        k_all, v_all, slot_bias = self._assemble_kv_and_bias(req_id, layer, k_cur, v_cur)
        if layer.has_gist:
            if self.num_heads > self.pool.lse_buf.shape[1]:
                self.pool.lse_buf = torch.empty(
                    (max(16, self.pool.lse_buf.shape[0]), self.num_heads),
                    dtype=torch.float32,
                    device=self.pool.device,
                )
            lse_1 = self.pool.lse_buf[:1, : self.num_heads]
            out_b = sgf_triton_attention(
                q_b, k_all, v_all, slot_bias, sm_scale=self.scale, out_lse=lse_1
            )
            self._update_monopoly_from_lse(
                [layer], q_b[:, :, -1, :], k_all, slot_bias, lse_1, [layer.anchor_len]
            )
        else:
            out_b = sgf_triton_attention(q_b, k_all, v_all, slot_bias, sm_scale=self.scale)
        self._ingest_single_layer(layer, k_cur, v_cur)
        return out_b[0].transpose(0, 1)  # [Q, H_q, D_h]

    def _update_monopoly_from_lse(
        self,
        layers: list[SGFFieldLayer],
        q_last_2d: Tensor,
        k_read: Tensor,
        slot_bias: Tensor,
        lse: Tensor,
        g_offsets: list[int],
    ) -> None:
        """Fused 2-launch Triton monopoly updater reading only `C` gist columns + `lse`."""
        bsz = len(layers)
        groups = self.num_heads // self.num_kv_heads
        c = self.pool.sgf_config.well_capacity
        block_c = triton.next_power_of_2(max(c, 16))
        if (
            self.pool.device.type != "cuda"
            or self.head_size not in (64, 128, 256)
            or groups > 16
            or block_c > 2048
            or not all(ly.has_gist for ly in layers)
        ):
            self._update_monopoly_probe(
                layers, q_last_2d.unsqueeze(2), k_read, slot_bias, g_offsets
            )
            return

        if bsz > self.pool.gist_attn_buf.shape[0]:
            new_b = max(bsz, self.pool.gist_attn_buf.shape[0] * 2)
            self.pool.gist_attn_buf = torch.empty(
                (new_b, self.num_kv_heads, c), dtype=torch.float32, device=self.pool.device
            )
            self.pool.mono_ptrs_cpu = torch.zeros((new_b, 4), dtype=torch.int64, device="cpu")
            self.pool.mono_ptrs_gpu = torch.zeros(
                (new_b, 4), dtype=torch.int64, device=self.pool.device
            )
            self.pool.mono_goff_cpu = torch.zeros((new_b,), dtype=torch.int32, device="cpu")
            self.pool.mono_goff_gpu = torch.zeros(
                (new_b,), dtype=torch.int32, device=self.pool.device
            )
            self.pool._mono_cache_key = None

        cache_key = (
            tuple(
                (
                    ly.mass.data_ptr(),
                    ly.attn_ema.data_ptr(),
                    ly.monopoly_steps.data_ptr(),
                    ly.valid_mask.data_ptr(),
                )
                for ly in layers
            ),
            tuple(g_offsets),
        )
        if self.pool._mono_cache_key != cache_key:
            ptrs_cpu = self.pool.mono_ptrs_cpu
            goff_cpu = self.pool.mono_goff_cpu
            for i, (ly, go) in enumerate(zip(layers, g_offsets, strict=True)):
                ptrs_cpu[i, 0] = ly.mass.data_ptr()
                ptrs_cpu[i, 1] = ly.attn_ema.data_ptr()
                ptrs_cpu[i, 2] = ly.monopoly_steps.data_ptr()
                ptrs_cpu[i, 3] = ly.valid_mask.data_ptr()
                goff_cpu[i] = go
            self.pool.mono_ptrs_gpu[:bsz].copy_(ptrs_cpu[:bsz], non_blocking=True)
            self.pool.mono_goff_gpu[:bsz].copy_(goff_cpu[:bsz], non_blocking=True)
            self.pool._mono_cache_key = cache_key

        q_c = q_last_2d if q_last_2d.stride(-1) == 1 else q_last_2d.contiguous()
        h_cfg = self.pool.sgf_config.heuristics
        _sgf_fused_lse_monopoly_kernel[(self.num_kv_heads, bsz)](
            q_c,
            k_read,
            slot_bias,
            lse,
            self.pool.mono_goff_gpu,
            self.pool.mono_ptrs_gpu,
            self.pool.gist_attn_buf,
            q_c.stride(0),
            q_c.stride(1),
            k_read.stride(0),
            k_read.stride(1),
            k_read.stride(2),
            slot_bias.stride(0),
            slot_bias.stride(1),
            lse.stride(0),
            lse.stride(1),
            self.pool.gist_attn_buf.stride(0),
            self.pool.gist_attn_buf.stride(1),
            c,
            self.scale,
            h_cfg.attn_ema_decay,
            h_cfg.monopoly_attn_threshold,
            h_cfg.monopoly_max_steps,
            HEAD_DIM=self.head_size,
            GROUPS=groups,
            BLOCK_C=block_c,
            BLOCK_TILE=16,
            num_warps=4,
        )

    def _update_monopoly_probe(
        self,
        layers: list[SGFFieldLayer],
        q_last: Tensor,
        k_read: Tensor,
        slot_bias: Tensor,
        g_offsets: list[int],
    ) -> None:
        """GQA-grouped 1-token last-query softmax probe for live `attn_ema` & monopoly release."""
        bsz = q_last.shape[0]
        groups = self.num_heads // self.num_kv_heads
        c = self.pool.sgf_config.well_capacity
        q_grp = q_last.reshape(bsz, self.num_kv_heads, groups, self.head_size).to(
            dtype=k_read.dtype
        )
        scores = torch.matmul(
            q_grp, k_read.transpose(-1, -2)
        ).float() * self.scale + slot_bias.unsqueeze(2)
        probs = F.softmax(scores, dim=-1)  # [B, H_kv, G, K]
        g0 = g_offsets[0]
        if all(g == g0 for g in g_offsets) and all(ly.has_gist for ly in layers):
            gist_attn_b = probs[:, :, :, g0 : g0 + c].mean(dim=2)  # [B, H_kv, C]
            for i, ly in enumerate(layers):
                ly.update_monopoly(gist_attn_b[i])
            return
        for i, (ly, g_off) in enumerate(zip(layers, g_offsets, strict=True)):
            if ly.has_gist:
                ly.update_monopoly(probs[i, :, :, g_off : g_off + c].mean(dim=1))

    def _flush_bridge_layer(self, layer: SGFFieldLayer) -> None:
        """Flush bridge into gist wells, lazily de-rotating if stored post-RoPE."""
        b = layer.bridge_len
        if b == 0:
            return
        if layer.tail_is_post_rope:
            k_pre_b = invert_rope_pos(
                layer.bridge_k[:, :b, :], layer.bridge_pos[:b], self.pool.inv_freq
            )
            layer.absorb_tokens(
                k_pre_b,
                layer.bridge_v[:, :b, :],
                layer.bridge_pos[:b],
                layer.bridge_token_ids[:b],
            )
            layer.bridge_len = 0
        else:
            layer.flush_bridge()

    def _run_batched_decode(
        self,
        active_reqs: list[tuple[str, int]],
        query: Tensor,
        key: Tensor,
        value: Tensor,
        out_buf: Tensor,
    ) -> None:
        """Execute batched `Q == 1` decode for `active_reqs` into `out_buf[:len(active_reqs)]`."""
        bsz = len(active_reqs)
        keys = [(self.layer_idx, rid) for rid, _ in active_reqs]
        if (
            self.pool.anchor_target == 0
            and bsz <= self.pool.max_id_slots
            and all(
                (k not in self.pool._layers)
                and (self.pool.id_slot_len.get(k, 0) + 1 <= self.pool.id_cap)
                for k in keys
            )
        ):
            raw_slots = [self.pool.get_id_slot(self.layer_idx, rid) for rid, _ in active_reqs]
            if all(s is not None for s in raw_slots):
                slots = [int(s) for s in raw_slots if s is not None]
                lens = [self.pool.id_slot_len[k] for k in keys]
                if slots == list(range(bsz)) and len(set(lens)) == 1:
                    t = lens[0]
                    new_t = t + 1
                    self.pool.id_k_buf[:bsz, :, t, :].copy_(key[:bsz])
                    self.pool.id_v_buf[:bsz, :, t, :].copy_(value[:bsz])
                    self.pool.id_bias_buf[:bsz, :, t].zero_()
                    for k in keys:
                        self.pool.id_slot_len[k] = new_t
                    q_batch = query[:bsz].unsqueeze(2)
                    out_batch = sgf_triton_attention(
                        q_batch,
                        self.pool.id_k_buf[:bsz, :, :new_t, :],
                        self.pool.id_v_buf[:bsz, :, :new_t, :],
                        self.pool.id_bias_buf[:bsz, :, :new_t],
                        sm_scale=self.scale,
                    )
                    out_buf[:bsz].copy_(out_batch[:, :, 0, :])
                    return

        cfg = self.pool.sgf_config
        layers = [self._promote_id_slot_to_field(rid) for rid, _ in active_reqs]
        k_lens = [
            ly.anchor_len
            + (cfg.well_capacity if ly.has_gist else 0)
            + ly.recalled_len
            + ly.bridge_len
            + ly.window_len
            + 1
            for ly in layers
        ]
        max_k = max(k_lens)
        if (
            bsz > self.pool.dec_k_buf.shape[0]
            or max_k > self.pool.dec_k_buf.shape[2]
            or self.num_heads > self.pool.q_shift_buf.shape[1]
        ):
            self.pool.flush_all_dirty_dec_slots()
            new_b = max(bsz, self.pool.dec_k_buf.shape[0])
            new_k = max(max_k, self.pool.dec_k_buf.shape[2])
            self.pool.dec_k_buf = torch.empty(
                (new_b, self.num_kv_heads, new_k, self.head_size),
                dtype=self.pool.dtype,
                device=self.pool.device,
            )
            self.pool.dec_v_buf = torch.empty(
                (new_b, self.num_kv_heads, new_k, self.head_size),
                dtype=self.pool.dtype,
                device=self.pool.device,
            )
            self.pool.dec_bias_buf = torch.full(
                (new_b, self.num_kv_heads, new_k),
                float("-inf"),
                dtype=torch.float32,
                device=self.pool.device,
            )
            self.pool.dec_tail_pre_k = torch.empty(
                (new_b, self.num_kv_heads, self.pool.dec_tail_cap, self.head_size),
                dtype=self.pool.dtype,
                device=self.pool.device,
            )
            self.pool.dec_tail_pos = torch.empty(
                (new_b, self.pool.dec_tail_cap),
                dtype=torch.float32,
                device=self.pool.device,
            )
            self.pool.dec_meta_cpu = torch.zeros((new_b, 5), dtype=torch.int32, device="cpu")
            self.pool.dec_meta_gpu = torch.zeros(
                (new_b, 5), dtype=torch.int32, device=self.pool.device
            )
            self.pool.dec_meta_cpu = torch.zeros(
                (new_b, 5),
                dtype=torch.int32,
                device="cpu",
                pin_memory=(self.pool.device.type == "cuda"),
            )
            self.pool.dec_meta_cpu_list = self.pool.dec_meta_cpu.numpy()
            self.pool.q_shift_buf = torch.empty(
                (new_b, max(self.num_heads, self.pool.q_shift_buf.shape[1]), self.head_size),
                dtype=self.pool.dtype,
                device=self.pool.device,
            )
            self.pool.k_shift_buf = torch.empty(
                (new_b, self.num_kv_heads, self.head_size),
                dtype=self.pool.dtype,
                device=self.pool.device,
            )
            self.pool.dec_slot_owner = [None] * new_b

        dec_k = self.pool.dec_k_buf[:bsz, :, :max_k, :]
        dec_v = self.pool.dec_v_buf[:bsz, :, :max_k, :]
        dec_b = self.pool.dec_bias_buf[:bsz, :, :max_k]

        ly0 = layers[0]
        s = cfg.frame_span
        a0 = ly0.anchor_len
        w0 = ly0.window_len
        half_rot = self.pool.rotary_dim // 2
        lut_n = int(self.pool.cos_lut.shape[0])
        deltas = [self._frame_q_start(ly) - ly.total_tokens for ly in layers]

        if (
            ly0.has_gist
            and w0 == cfg.window_size
            and ly0.recalled_len == 0
            and not ly0.tail_is_post_rope
            and self.head_size in (64, 128, 256)
            and half_rot in (16, 32, 64, 128)
            and all(
                ly.has_gist
                and ly.anchor_len == a0
                and ly.recalled_len == 0
                and not ly.tail_is_post_rope
                and ly.window_len == w0
                and (ly.bridge_len + w0) < lut_n
                for ly in layers
            )
        ):
            c = cfg.well_capacity
            g_off = a0
            g_end = a0 + c
            rdim = self.pool.rotary_dim

            if any(
                (
                    (owner := self.pool.dec_slot_owner[i]) is not None
                    and (owner[0] != self.layer_idx or owner[1] != rid)
                )
                for i, (rid, _) in enumerate(active_reqs)
            ):
                self.pool.flush_all_dirty_dec_slots()

            max_tail_plus1 = 0
            all_deltas_in_lut = True
            flat_meta: list[int] = []
            for i, ((rid, _), ly) in enumerate(zip(active_reqs, layers, strict=True)):
                b_i = ly.bridge_len
                tail_i = b_i + w0
                if tail_i + 1 > max_tail_plus1:
                    max_tail_plus1 = tail_i + 1
                bounded_i = ly.total_tokens > (a0 + s)
                t_start_i = (a0 + s - tail_i) if bounded_i else max(a0, ly.total_tokens - tail_i)
                q_start_i = (a0 + s) if bounded_i else min(ly.total_tokens, a0 + s)
                d_i = deltas[i]
                if abs(d_i) >= lut_n:
                    all_deltas_in_lut = False
                flat_meta.extend((tail_i, t_start_i, q_start_i, ly.total_tokens, d_i))

                owner = self.pool.dec_slot_owner[i]
                if (
                    owner is not None
                    and owner[0] == self.layer_idx
                    and owner[1] == rid
                    and owner[2] == ly.gist_version
                    and owner[4] == ly.total_tokens
                ):
                    if bounded_i and (ly.total_tokens - owner[3]) >= 8:
                        self.pool.write_gist_rope_into(ly, dec_k[i, :, g_off:g_end, :])
                        self.pool.dec_slot_owner[i] = (
                            self.layer_idx,
                            rid,
                            ly.gist_version,
                            ly.total_tokens,
                            owner[4],
                            owner[5],
                            g_end,
                        )
                else:
                    self.pool.flush_dirty_for_key(self.layer_idx, rid)
                    if a0 > 0:
                        dec_k[i, :, :a0, :].copy_(ly.anchor_k[:, :a0, :])
                        self.pool.apply_rope_inplace_int(dec_k[i, :, :a0, :], 0, a0)
                        dec_v[i, :, :a0, :].copy_(ly.anchor_v[:, :a0, :])
                        dec_b[i, :, :a0].zero_()
                    self.pool.write_gist_rope_into(
                        ly, dec_k[i, :, g_off:g_end, :], dec_b[i, :, g_off:g_end]
                    )
                    dec_v[i, :, g_off:g_end, :].copy_(ly.nu)

                    t_off = 0
                    if b_i > 0:
                        self.pool.dec_tail_pre_k[i, :, :b_i, :].copy_(ly.bridge_k[:, :b_i, :])
                        dec_v[i, :, g_end : g_end + b_i, :].copy_(ly.bridge_v[:, :b_i, :])
                        self.pool.dec_tail_pos[i, :b_i].copy_(ly.bridge_pos[:b_i])
                        t_off = b_i
                    head = ly.window_head
                    if head == 0:
                        self.pool.dec_tail_pre_k[i, :, t_off : t_off + w0, :].copy_(
                            ly.window_k[:, :w0, :]
                        )
                        dec_v[i, :, g_end + t_off : g_end + tail_i, :].copy_(ly.window_v[:, :w0, :])
                        self.pool.dec_tail_pos[i, t_off:tail_i].copy_(ly.window_pos[:w0])
                    else:
                        p1 = w0 - head
                        self.pool.dec_tail_pre_k[i, :, t_off : t_off + p1, :].copy_(
                            ly.window_k[:, head:w0, :]
                        )
                        self.pool.dec_tail_pre_k[i, :, t_off + p1 : tail_i, :].copy_(
                            ly.window_k[:, :head, :]
                        )
                        dec_v[i, :, g_end + t_off : g_end + t_off + p1, :].copy_(
                            ly.window_v[:, head:w0, :]
                        )
                        dec_v[i, :, g_end + t_off + p1 : g_end + tail_i, :].copy_(
                            ly.window_v[:, :head, :]
                        )
                        self.pool.dec_tail_pos[i, t_off : t_off + p1].copy_(ly.window_pos[head:w0])
                        self.pool.dec_tail_pos[i, t_off + p1 : tail_i].copy_(ly.window_pos[:head])
                    if rdim < self.head_size:
                        dec_k[i, :, g_end : g_end + tail_i, rdim:].copy_(
                            self.pool.dec_tail_pre_k[i, :, :tail_i, rdim:]
                        )
                    self.pool.dec_slot_owner[i] = (
                        self.layer_idx,
                        rid,
                        ly.gist_version,
                        ly.total_tokens,
                        ly.total_tokens,
                        False,
                        g_end,
                    )

            meta_np = self.pool.dec_meta_cpu_list
            for i in range(bsz):
                base_i = i * 5
                meta_np[i, 0] = flat_meta[base_i]
                meta_np[i, 1] = flat_meta[base_i + 1]
                meta_np[i, 2] = flat_meta[base_i + 2]
                meta_np[i, 3] = flat_meta[base_i + 3]
                meta_np[i, 4] = flat_meta[base_i + 4]
            self.pool.dec_meta_gpu[:bsz].copy_(self.pool.dec_meta_cpu[:bsz], non_blocking=True)
            v_sub = value[:bsz]
            groups_d = self.num_heads // self.num_kv_heads
            if (
                all_deltas_in_lut
                and self.pool.device.type == "cuda"
                and query.stride(-1) == 1
                and key.stride(-1) == 1
            ):
                q_in = query[:bsz]
                q_out = self.pool.q_shift_buf[:bsz, : self.num_heads, :]
                k_in = key[:bsz]
                q_use = q_out
            else:
                q_use = self.pool.shift_rope_batch_deltas(query[:bsz], deltas)
                q_in = q_use
                q_out = q_use
                k_in = self.pool.shift_rope_batch_deltas(key[:bsz], deltas)
                self.pool.dec_meta_gpu[:bsz, 4].zero_()

            grid_t = (triton.cdiv(max_tail_plus1, 4), self.num_kv_heads, bsz)
            _sgf_batched_decode_tail_step_kernel[grid_t](
                self.pool.dec_tail_pre_k,
                self.pool.dec_tail_pos,
                self.pool.dec_k_buf,
                self.pool.dec_v_buf,
                self.pool.dec_bias_buf,
                q_in,
                q_out,
                k_in,
                v_sub,
                self.pool.cos_lut,
                self.pool.sin_lut,
                self.pool.dec_meta_gpu,
                self.pool.dec_tail_pre_k.stride(0),
                self.pool.dec_tail_pre_k.stride(1),
                self.pool.dec_tail_pre_k.stride(2),
                self.pool.dec_tail_pos.stride(0),
                self.pool.dec_k_buf.stride(0),
                self.pool.dec_k_buf.stride(1),
                self.pool.dec_k_buf.stride(2),
                self.pool.dec_bias_buf.stride(0),
                self.pool.dec_bias_buf.stride(1),
                q_in.stride(0),
                q_in.stride(1),
                q_out.stride(0),
                q_out.stride(1),
                k_in.stride(0),
                k_in.stride(1),
                v_sub.stride(0),
                v_sub.stride(1),
                self.pool.cos_lut.stride(0),
                g_end,
                max_tail_plus1,
                lut_n,
                HEAD_DIM=self.head_size,
                HALF_ROT=half_rot,
                GROUPS=groups_d,
                BLOCK_T=4,
                num_warps=4,
            )

            if bsz > self.pool.lse_buf.shape[0] or self.num_heads > self.pool.lse_buf.shape[1]:
                self.pool.lse_buf = torch.empty(
                    (
                        max(bsz, self.pool.lse_buf.shape[0]),
                        max(self.num_heads, self.pool.lse_buf.shape[1]),
                    ),
                    dtype=torch.float32,
                    device=self.pool.device,
                )
            lse_b = self.pool.lse_buf[:bsz, : self.num_heads]
            q_batch = q_use.unsqueeze(2)
            out_view = out_buf[:bsz].unsqueeze(2)
            out_batch = sgf_triton_attention(
                q_batch,
                dec_k,
                dec_v,
                dec_b,
                sm_scale=self.scale,
                out_lse=lse_b,
                out=out_view,
            )
            if out_batch.data_ptr() != out_view.data_ptr():
                out_buf[:bsz].copy_(out_batch[:, :, 0, :])
            self._update_monopoly_from_lse(layers, q_use, dec_k, dec_b, lse_b, [g_off] * bsz)

            b_max = cfg.bridge_size
            new_tail = b_max + w0
            for i, ((rid, _), ly) in enumerate(zip(active_reqs, layers, strict=True)):
                b_next = ly.bridge_len + 1
                if b_next < b_max:
                    ly.bridge_len = b_next
                    ly.total_tokens += 1
                    prev_o = self.pool.dec_slot_owner[i]
                    rope_l = prev_o[3] if prev_o is not None else ly.total_tokens
                    self.pool.dec_slot_owner[i] = (
                        self.layer_idx,
                        rid,
                        ly.gist_version,
                        rope_l,
                        ly.total_tokens,
                        True,
                        g_end,
                    )
                else:
                    ly.absorb_tokens(
                        self.pool.dec_tail_pre_k[i, :, :b_max, :],
                        self.pool.dec_v_buf[i, :, g_end : g_end + b_max, :],
                        self.pool.dec_tail_pos[i, :b_max],
                    )
                    ly.bridge_len = 0
                    ly.total_tokens += 1
                    self.pool.dec_tail_pre_k[i, :, :w0, :].copy_(
                        self.pool.dec_tail_pre_k[i, :, b_max:new_tail, :].clone()
                    )
                    self.pool.dec_v_buf[i, :, g_end : g_end + w0, :].copy_(
                        self.pool.dec_v_buf[i, :, g_end + b_max : g_end + new_tail, :].clone()
                    )
                    if rdim < self.head_size:
                        self.pool.dec_k_buf[i, :, g_end : g_end + w0, rdim:].copy_(
                            self.pool.dec_k_buf[
                                i, :, g_end + b_max : g_end + new_tail, rdim:
                            ].clone()
                        )
                    self.pool.dec_tail_pos[i, :w0].copy_(
                        self.pool.dec_tail_pos[i, b_max:new_tail].clone()
                    )
                    self.pool.write_gist_rope_into(
                        ly,
                        self.pool.dec_k_buf[i, :, g_off:g_end, :],
                        self.pool.dec_bias_buf[i, :, g_off:g_end],
                    )
                    self.pool.dec_v_buf[i, :, g_off:g_end, :].copy_(ly.nu)
                    self.pool.dec_slot_owner[i] = (
                        self.layer_idx,
                        rid,
                        ly.gist_version,
                        ly.total_tokens,
                        ly.total_tokens,
                        True,
                        g_end,
                    )
            return

        q_use = self.pool.shift_rope_batch_deltas(query[:bsz], deltas)
        k_use = self.pool.shift_rope_batch_deltas(key[:bsz], deltas)
        self.pool.flush_all_dirty_dec_slots()
        for i, ((rid, _), ly, k_len) in enumerate(zip(active_reqs, layers, k_lens, strict=True)):
            self.pool.dec_slot_owner[i] = None
            k_cur = k_use[i : i + 1].transpose(0, 1)
            v_cur = value[i : i + 1].transpose(0, 1)
            self._fill_kv_and_bias_into(rid, ly, k_cur, v_cur, dec_k[i], dec_v[i], dec_b[i])
            if k_len < max_k:
                dec_b[i, :, k_len:max_k].fill_(float("-inf"))

        q_batch = q_use.unsqueeze(2)
        out_batch = sgf_triton_attention(q_batch, dec_k, dec_v, dec_b, sm_scale=self.scale)
        out_buf[:bsz].copy_(out_batch[:, :, 0, :])
        self._update_monopoly_probe(layers, q_batch, dec_k, dec_b, [ly.anchor_len for ly in layers])

        for i, ly in enumerate(layers):
            self._ingest_single_layer(
                ly, k_use[i : i + 1].transpose(0, 1), value[i : i + 1].transpose(0, 1)
            )

    def _forward_batched_empty_prefills(
        self,
        req_ids_p: list[str],
        q_len: int,
        query_p: Tensor,
        key_p: Tensor,
        value_p: Tensor,
        out_dst: Tensor,
    ) -> None:
        """Batch initial `Q > A + W` prefills across `P` empty requests in parallel."""
        p_cnt = len(req_ids_p)
        h_kv = self.num_kv_heads
        h_tot = p_cnt * h_kv
        a_target = self.pool.anchor_target
        w_max = self.pool.sgf_config.window_size
        b_max = self.pool.sgf_config.bridge_size

        q_cat = query_p.view(p_cnt, q_len, self.num_heads, self.head_size).transpose(1, 2)
        k_cat = key_p.view(p_cnt, q_len, h_kv, self.head_size).transpose(1, 2)
        v_cat = value_p.view(p_cnt, q_len, h_kv, self.head_size).transpose(1, 2)

        out_b = F.scaled_dot_product_attention(
            q_cat,
            k_cat,
            v_cat,
            is_causal=(q_len > 1),
            scale=self.scale,
            enable_gqa=True,
        )
        out_dst.copy_(out_b.transpose(1, 2).reshape(p_cnt * q_len, self.num_heads, self.head_size))

        true_pos = (
            self.pool.pos_arange_lut[:q_len]
            if q_len <= self.pool.pos_arange_lut.shape[0]
            else torch.arange(0, q_len, device=self.pool.device, dtype=torch.float32)
        )
        k_flat = k_cat.contiguous().view(h_tot, q_len, self.head_size)
        v_flat = v_cat.contiguous().view(h_tot, q_len, self.head_size)
        k_all_pre = self.pool.invert_rope_int_slice(k_flat, 0, q_len)

        bf = self.pool.get_batch_prefill_field(p_cnt)
        bf.reset(active_heads=h_tot)

        n_gist_end = q_len - w_max
        n_gist = n_gist_end - a_target
        n_init = min(n_gist, self.pool.sgf_config.n_wells)
        bf.bulk_init_wells(
            k_all_pre[:, a_target : a_target + n_init, :],
            v_flat[:, a_target : a_target + n_init, :],
            true_pos[a_target : a_target + n_init],
            active_heads=h_tot,
        )
        cur = a_target + n_init
        while cur < n_gist_end:
            end = min(cur + b_max, n_gist_end)
            bf.absorb_tokens(
                k_all_pre[:, cur:end, :],
                v_flat[:, cur:end, :],
                true_pos[cur:end],
                active_heads=h_tot,
            )
            cur = end

        for p_i, rid in enumerate(req_ids_p):
            self.pool.flush_dirty_for_key(self.layer_idx, rid)
            ly = self.pool.get_or_create(
                self.layer_idx, rid, protected_req_ids=getattr(self, "_step_active_reqs", None)
            )
            h0 = p_i * h_kv
            h1 = h0 + h_kv
            if a_target > 0:
                ly.anchor_k[:, :a_target, :].copy_(k_all_pre[h0:h1, :a_target, :])
                ly.anchor_v[:, :a_target, :].copy_(v_flat[h0:h1, :a_target, :])
                ly.anchor_len = a_target
            ly.kappa.copy_(bf.kappa[h0:h1])
            ly.nu.copy_(bf.nu[h0:h1])
            ly.mass.copy_(bf.mass[h0:h1])
            ly.pos.copy_(bf.pos[h0:h1])
            ly.attn_ema.zero_()
            ly.monopoly_steps.zero_()
            ly.topic_id.copy_(bf.topic_id[h0:h1])
            ly.valid_mask.copy_(bf.valid_mask[h0:h1])
            ly.codebook.copy_(bf.codebook[h0:h1])
            ly._codebook_tc.copy_(bf._codebook_tc[h0:h1])
            ly._codebook_inv_norm.copy_(bf._codebook_inv_norm[h0:h1])
            ly.codebook_initialized.copy_(bf.codebook_initialized[h0:h1])
            ly._free_idx_buf.copy_(bf._free_idx_buf[h0:h1])
            ly._free_idx_valid = bf._free_idx_valid
            ly._max_active_wells = bf._max_active_wells
            ly.has_gist = True
            ly.gist_version += 1

            ly.window_k[:, :w_max, :].copy_(k_all_pre[h0:h1, n_gist_end:q_len, :])
            ly.window_v[:, :w_max, :].copy_(v_flat[h0:h1, n_gist_end:q_len, :])
            ly.window_pos[:w_max].copy_(true_pos[n_gist_end:q_len])
            ly.window_len = w_max
            ly.window_head = 0
            ly.bridge_len = 0
            ly.tail_is_post_rope = False
            ly.total_tokens = q_len

    def _dispatch_prefill_sequence(
        self,
        reqs: list[tuple[str, int]],
        start_offset: int,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        out_buf: Tensor,
    ) -> None:
        """Dispatch `reqs`, batching contiguous same-length empty-layer bulk prefills."""
        min_bulk_q = self.pool.anchor_target + self.pool.sgf_config.window_size
        use_id_regime = self.pool.anchor_target == 0
        idx = 0
        n = len(reqs)
        offset = start_offset
        while idx < n:
            rid, ql = reqs[idx]
            can_bulk = (
                ql > min_bulk_q
                and (not use_id_regime or ql > self.pool.id_cap)
                and self.pool.current_tokens(self.layer_idx, rid) == 0
            )
            if can_bulk:
                run_end = idx + 1
                while run_end < n:
                    rid2, ql2 = reqs[run_end]
                    if (
                        ql2 == ql
                        and self.pool.current_tokens(self.layer_idx, rid2) == 0
                        and rid2 != rid
                    ):
                        run_end += 1
                    else:
                        break
                p_cnt = run_end - idx
                if p_cnt >= 2:
                    span = p_cnt * ql
                    self._forward_batched_empty_prefills(
                        [r for r, _ in reqs[idx:run_end]],
                        ql,
                        query[offset : offset + span],
                        key[offset : offset + span],
                        value[offset : offset + span],
                        out_buf[offset : offset + span],
                    )
                    offset += span
                    idx = run_end
                    continue
            out_buf[offset : offset + ql].copy_(
                self.forward_single_request(
                    rid,
                    query[offset : offset + ql],
                    key[offset : offset + ql],
                    value[offset : offset + ql],
                )
            )
            offset += ql
            idx += 1

    def forward(
        self,
        layer: Any,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        kv_cache: Any,
        attn_metadata: Any,
        output: Tensor | None = None,
        **kwargs: Any,
    ) -> Tensor:
        """vLLM V1 `AttentionImpl.forward` entrypoint dispatching per request in the batch."""
        if attn_metadata is None or (isinstance(kv_cache, torch.Tensor) and kv_cache.numel() == 0):
            # vLLM dummy/warmup or profile_run pass before real KV cache is allocated
            if output is not None:
                output.zero_()
                return output
            return torch.zeros_like(query)

        # Stage 2 Orbital Recall ephemeral scratch prefill: zero mutation of live SGFFieldLayers
        if _REHYDRATE_CAPTURE_SPAN is not None:
            n_cap_reqs = 1
            if hasattr(attn_metadata, "query_lens"):
                n_cap_reqs = sum(1 for ql in attn_metadata.query_lens if ql > 0)
            elif hasattr(attn_metadata, "sgf_query_lens"):
                n_cap_reqs = sum(1 for ql in attn_metadata.sgf_query_lens if ql > 0)
            elif hasattr(attn_metadata, "query_start_loc"):
                n_cap_reqs = max(1, int(attn_metadata.query_start_loc.shape[0]) - 1)
            if n_cap_reqs > 1:
                raise RuntimeError(
                    f"SGF Stage 2 rehydration capture requires an isolated single-request batch "
                    f"(got {n_cap_reqs} active requests)."
                )
            span_start, span_end = _REHYDRATE_CAPTURE_SPAN
            q_len_r = int(query.shape[0])
            q_b = query.transpose(0, 1).unsqueeze(0)
            k_cur = key.transpose(0, 1)
            v_cur = value.transpose(0, 1)
            out_b = F.scaled_dot_product_attention(
                q_b,
                k_cur.unsqueeze(0),
                v_cur.unsqueeze(0),
                is_causal=(q_len_r > 1),
                scale=self.scale,
                enable_gqa=True,
            )
            if span_end <= q_len_r and span_start < span_end:
                k_pre_span = self.pool.invert_rope_int_slice(
                    k_cur[:, span_start:span_end, :], span_start, span_end - span_start
                )
                v_span = v_cur[:, span_start:span_end, :].detach().clone()
                if self in _ACTIVE_SGF_IMPLS:
                    idx_l = _ACTIVE_SGF_IMPLS.index(self)
                    if idx_l < len(_REHYDRATE_CAPTURED_KV):
                        _REHYDRATE_CAPTURED_KV[idx_l] = (k_pre_span.detach().clone(), v_span)
            out_res = out_b[0].transpose(0, 1)
            if output is not None:
                output.copy_(out_res)
                return output
            return out_res

        if hasattr(attn_metadata, "req_ids") and hasattr(attn_metadata, "query_lens"):
            req_ids: list[str] = attn_metadata.req_ids
            query_lens: list[int] = attn_metadata.query_lens
        elif hasattr(attn_metadata, "sgf_req_ids") and hasattr(attn_metadata, "sgf_query_lens"):
            req_ids = attn_metadata.sgf_req_ids
            query_lens = attn_metadata.sgf_query_lens
            exp_past_list: list[int | None] = getattr(
                attn_metadata, "sgf_expected_past", [None] * len(req_ids)
            )
            for rid, ql, exp_past in zip(req_ids, query_lens, exp_past_list, strict=True):
                if ql > 0 and exp_past is not None:
                    cur_tok = self.pool.current_tokens(self.layer_idx, rid)
                    if exp_past == 0:
                        if cur_tok != 0:
                            self.pool.reset_slot(self.layer_idx, rid)
                    elif cur_tok != exp_past:
                        raise RuntimeError(
                            f"SGF state desync for {rid} on layer {self.layer_idx}: "
                            f"expected {exp_past} past tokens, found {cur_tok}. "
                            "Disable prefix caching (--no-enable-prefix-caching) or ensure "
                            "finished requests are released cleanly."
                        )
        elif hasattr(attn_metadata, "query_start_loc"):
            # Fallback if custom metadata builder wasn't invoked
            global _LAST_META_CACHE
            if _LAST_META_CACHE is not None and _LAST_META_CACHE[0] is attn_metadata:
                _, req_ids, query_lens, exp_past_list = _LAST_META_CACHE
            else:
                loc_list: list[int] = attn_metadata.query_start_loc.tolist()
                n_reqs = len(loc_list) - 1
                query_lens = [loc_list[i + 1] - loc_list[i] for i in range(n_reqs)]
                bt = getattr(attn_metadata, "block_table", None)
                if bt is not None and bt.ndim == 2 and bt.shape[0] >= n_reqs and bt.shape[1] >= 1:
                    blk0: list[int] = bt[:n_reqs, 0].tolist()
                    req_ids = [f"vllm_blk_{b0}" for b0 in blk0]
                else:
                    req_ids = [f"vllm_slot_{i}" for i in range(n_reqs)]
                exp_past_list = [None] * n_reqs
                if hasattr(attn_metadata, "seq_lens") and attn_metadata.seq_lens is not None:
                    seq_lens_list: list[int] = attn_metadata.seq_lens.tolist()
                    for i, ql in enumerate(query_lens):
                        if i < len(seq_lens_list) and ql > 0:
                            exp_past_list[i] = seq_lens_list[i] - ql
                _LAST_META_CACHE = (attn_metadata, req_ids, query_lens, exp_past_list)

            for rid, ql, exp_past in zip(req_ids, query_lens, exp_past_list, strict=True):
                if ql > 0 and exp_past is not None:
                    cur_tok = self.pool.current_tokens(self.layer_idx, rid)
                    if exp_past == 0:
                        if cur_tok != 0:
                            self.pool.reset_slot(self.layer_idx, rid)
                    elif cur_tok != exp_past:
                        raise RuntimeError(
                            f"SGF state desync for {rid} on layer {self.layer_idx}: "
                            f"expected {exp_past} past tokens, found {cur_tok}. "
                            "Disable prefix caching (--no-enable-prefix-caching) or ensure "
                            "finished requests are released cleanly."
                        )
        else:
            req_ids = ["default"]
            query_lens = [int(query.shape[0])]

        out_buf = output if output is not None else torch.empty_like(query)

        # Fast batched Triton decode (including mixed chunked-prefill batches with leading Q==1)
        active_reqs = [(rid, ql) for rid, ql in zip(req_ids, query_lens, strict=True) if ql > 0]
        if self._pending_recalled is not None and len(active_reqs) > 1:
            raise RuntimeError(
                f"SGF _pending_recalled orbital injection requires num_reqs == 1 "
                f"(got {len(active_reqs)} concurrent requests); serialize requests via "
                "SGFVLLMRunner or clear_vllm_recalled_pool()."
            )
        self._step_active_reqs: set[str] = {rid for rid, _ in active_reqs}
        if len(active_reqs) > 1 and all(ql == 1 for _, ql in active_reqs):
            self._run_batched_decode(active_reqs, query, key, value, out_buf)
            return out_buf

        if len(active_reqs) > 1:
            n_lead_dec = 0
            while n_lead_dec < len(active_reqs) and active_reqs[n_lead_dec][1] == 1:
                n_lead_dec += 1
            if n_lead_dec >= 2:
                self._run_batched_decode(
                    active_reqs[:n_lead_dec],
                    query[:n_lead_dec],
                    key[:n_lead_dec],
                    value[:n_lead_dec],
                    out_buf[:n_lead_dec],
                )
                self._dispatch_prefill_sequence(
                    active_reqs[n_lead_dec:], n_lead_dec, query, key, value, out_buf
                )
                return out_buf

        self._dispatch_prefill_sequence(active_reqs, 0, query, key, value, out_buf)
        return out_buf


class SGFAttentionMetadataBuilder(_VLLMMetadataBuilder):  # type: ignore[misc]
    """Attaches unique runner `req_idx` slots and CPU `query_lens` once per step."""

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: Any,
        fast_build: bool = False,
    ) -> Any:
        meta = super().build(common_prefix_len, common_attn_metadata, fast_build=fast_build)
        qsl_cpu = getattr(common_attn_metadata, "query_start_loc_cpu", None)
        if qsl_cpu is not None:
            loc_list: list[int] = qsl_cpu.tolist()
        else:
            loc_list = common_attn_metadata.query_start_loc.tolist()
        n_reqs = len(loc_list) - 1
        query_lens = [loc_list[i + 1] - loc_list[i] for i in range(n_reqs)]

        req_idx_np = getattr(common_attn_metadata, "req_idx", None)
        if req_idx_np is not None and len(req_idx_np) >= n_reqs:
            # Unique active runner-table slot per request (immune to prefix-cache block-0 sharing)
            req_ids = [f"vllm_reqslot_{int(req_idx_np[i])}" for i in range(n_reqs)]
        else:
            bt = getattr(common_attn_metadata, "block_table_tensor", None)
            if bt is not None and bt.ndim == 2 and bt.shape[0] >= n_reqs and bt.shape[1] >= 1:
                blk0: list[int] = bt[:n_reqs, 0].tolist()
                req_ids = [f"vllm_blk_{b0}" for b0 in blk0]
            else:
                req_ids = [f"vllm_slot_{i}" for i in range(n_reqs)]

        exp_past: list[int | None] = [None] * n_reqs
        sl_cpu = getattr(common_attn_metadata, "seq_lens_cpu_upper_bound", None)
        seq_lens = sl_cpu if sl_cpu is not None else getattr(common_attn_metadata, "seq_lens", None)
        if seq_lens is not None:
            sl_list: list[int] = seq_lens[:n_reqs].tolist()
            for i in range(min(n_reqs, len(sl_list))):
                exp_past[i] = sl_list[i] - query_lens[i]

        meta.sgf_req_ids = req_ids
        meta.sgf_query_lens = query_lens
        meta.sgf_expected_past = exp_past
        return meta


class SGFAttentionBackend(_VLLMAttentionBackend):  # type: ignore[misc]
    """vLLM V1 AttentionBackend descriptor for Semantic Gravity Fields."""

    forward_includes_kv_cache_update: bool = True
    _cached_max_model_len: ClassVar[int] = 4096
    supported_dtypes: ClassVar[list[torch.dtype]] = [
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ]

    @classmethod
    def customize_spec(cls, spec: Any) -> Any:
        """Shrink unused vLLM paged KV footprint so high concurrency & 128K+ fit in flat VRAM."""
        try:
            from vllm.config import get_current_vllm_config

            vcfg = get_current_vllm_config()
            if vcfg is not None and getattr(vcfg, "model_config", None) is not None:
                cls._cached_max_model_len = int(vcfg.model_config.max_model_len)
        except (ImportError, AttributeError, RuntimeError, AssertionError) as exc:
            logger.warning(
                "SGFAttentionBackend.customize_spec could not read vLLM config (%s); "
                "using cached max_model_len=%d.",
                exc,
                cls._cached_max_model_len,
            )
        max_len = max(4096, cls._cached_max_model_len)
        # Scale dummy page bytes inversely with max_model_len (16..1024 B/tok vs 2048 B/tok default)
        scaled_bytes = max(16, min(1024, ((1024 * 8192) // max_len // 16) * 16))
        return replace(spec, num_head_slots=1, state_content_bytes=scaled_bytes)

    @staticmethod
    def get_name() -> str:
        return "CUSTOM"

    @staticmethod
    def get_impl_cls() -> type[SGFAttentionImpl]:
        return SGFAttentionImpl

    @staticmethod
    def get_builder_cls() -> type[Any]:
        return SGFAttentionMetadataBuilder

    @staticmethod
    def get_supported_head_sizes() -> list[int]:
        return [64, 128, 256]


def get_active_sgf_impls() -> list[SGFAttentionImpl]:
    """Return all live `SGFAttentionImpl` global-attention layers registered in this process."""
    return list(_ACTIVE_SGF_IMPLS)


def begin_rehydration_capture(span_start: int, span_end: int) -> None:
    """Enable ephemeral scratch capture for Stage 2 Orbital Recall KV rehydration."""
    global _REHYDRATE_CAPTURE_SPAN, _REHYDRATE_CAPTURED_KV
    _REHYDRATE_CAPTURE_SPAN = (span_start, span_end)
    _REHYDRATE_CAPTURED_KV = [None] * len(_ACTIVE_SGF_IMPLS)


def end_rehydration_capture() -> list[tuple[Tensor, Tensor]]:
    """Disable ephemeral scratch capture and return captured pre-RoPE `(k_pre, v)` per layer."""
    global _REHYDRATE_CAPTURE_SPAN, _REHYDRATE_CAPTURED_KV
    _REHYDRATE_CAPTURE_SPAN = None
    captured = [kv for kv in _REHYDRATE_CAPTURED_KV if kv is not None]
    _REHYDRATE_CAPTURED_KV = []
    return captured


def set_vllm_recalled_pool(
    per_layer_kv: list[tuple[Tensor, Tensor]],
    inject_at_token: int = 1,
) -> None:
    """Stage pre-RoPE `(k_pre, v)` blocks for each global layer's `[recalled pool]`."""
    for impl, (k_pre, v) in zip(_ACTIVE_SGF_IMPLS, per_layer_kv, strict=False):
        impl._pending_recalled = (k_pre, v, inject_at_token)


def clear_vllm_recalled_pool() -> None:
    """Clear `[recalled pool]` across all registered vLLM `SGFAttentionImpl` layers."""
    for impl in _ACTIVE_SGF_IMPLS:
        impl._pending_recalled = None
        for ly in impl.pool._layers.values():
            ly.recalled_len = 0


def register_sgf_vllm_backend() -> None:
    """vLLM general_plugins entrypoint registering `SGFAttentionBackend` as `CUSTOM`."""
    if _vllm_register_backend is not None and _VLLMAttentionBackendEnum is not None:
        _vllm_register_backend(
            _VLLMAttentionBackendEnum.CUSTOM, "sgf.vllm_backend.SGFAttentionBackend"
        )
