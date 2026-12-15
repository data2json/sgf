"""Pre-allocated resident GPU field layer, sink filter, disjoint batch merge, and frame mapper.

Implements SPEC Sec. 3.2–3.4 with zero host-device synchronizations in hot loops.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from sgf.config import SGFConfig
from sgf.heuristics import (
    combine_well_pair,
    compute_merge_nearest_neighbors,
    update_attn_and_monopoly,
)

_WARMED_MERGE_KERNELS: set[tuple[int, int, int, torch.dtype]] = set()
_WARMED_FRAME_POS_KERNELS: set[int] = set()


@triton.jit
def _triton_fmax(a, b):  # type: ignore[no-untyped-def]
    return tl.maximum(a, b)


@triton.jit  # type: ignore[untyped-decorator]
def _sgf_gist_frame_pos_kernel(  # type: ignore[no-untyped-def]
    Pos_ptr,
    Valid_ptr,
    Out_ptr,
    cap,
    l_f,
    g_far,
    g_near,
    wb,
    BLOCK_C: tl.constexpr,
) -> None:
    pid_h = tl.program_id(0)
    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < cap
    h_off = pid_h * cap

    valid = tl.load(Valid_ptr + h_off + offs_c, mask=mask_c, other=False).to(tl.int1) & mask_c
    n_valid = tl.sum(valid.to(tl.int32), axis=0)
    if n_valid == 0:
        tl.store(Out_ptr + h_off + offs_c, 0.0, mask=mask_c)
        return

    p = tl.load(Pos_ptr + h_off + offs_c, mask=valid, other=float("inf")).to(tl.float32)
    p_old = tl.min(p, axis=0)
    age = tl.maximum(l_f - p, wb)
    denom_d = tl.maximum(l_f - p_old - wb, 1.0)
    u = tl.minimum(tl.maximum((age - wb) / denom_d, 0.0), 1.0)
    x_tilde = tl.where(valid, g_near - u * (g_near - g_far), float("inf"))

    INF_KEY: tl.constexpr = 1 << 62
    xt_bits = tl.maximum(x_tilde, 0.0).to(tl.int32, bitcast=True).to(tl.int64)
    sort_key = tl.where(valid, (xt_bits << 16) | offs_c.to(tl.int64), INF_KEY)
    sorted_key = tl.sort(sort_key, dim=0)

    valid_sorted = offs_c < n_valid
    orig_slot = (sorted_key & 0xFFFF).to(tl.int32)
    sorted_xt = ((sorted_key >> 16) & 0x7FFFFFFF).to(tl.int32).to(tl.float32, bitcast=True)

    n_val_f = n_valid.to(tl.float32)
    gap = tl.minimum((g_near - g_far) / tl.maximum(n_val_f - 1.0, 1.0), 1.0)
    rank_f = offs_c.to(tl.float32)
    lo = g_far + rank_f * gap
    hi = g_near - tl.maximum(n_val_f - 1.0 - rank_f, 0.0) * gap

    x_prime = tl.where(valid_sorted, tl.minimum(tl.maximum(sorted_xt, lo), hi), -1.0e30)
    shifted = x_prime - rank_f * gap
    cum_shifted = tl.associative_scan(shifted, axis=0, combine_fn=_triton_fmax)
    x_sorted = cum_shifted + rank_f * gap

    tl.store(Out_ptr + h_off + offs_c, 0.0, mask=mask_c & (~valid))
    tl.store(Out_ptr + h_off + orig_slot, x_sorted, mask=valid_sorted)


@triton.jit  # type: ignore[untyped-decorator]
def _sgf_find_free_and_zero_topics_kernel(  # type: ignore[no-untyped-def]
    Valid_ptr,
    FreeIdx_ptr,
    TopicCnt_ptr,
    cap,
    b_max,
    k_topics,
    BLOCK_C: tl.constexpr,
    BLOCK_K: tl.constexpr,
) -> None:
    pid_h = tl.program_id(0)
    offs_k = tl.arange(0, BLOCK_K)
    tl.store(TopicCnt_ptr + pid_h * k_topics + offs_k, 0.0, mask=offs_k < k_topics)

    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < cap
    valid_c = tl.load(Valid_ptr + pid_h * cap + offs_c, mask=mask_c, other=True).to(tl.int1)
    is_free = mask_c & (~valid_c)
    free_int = is_free.to(tl.int32)
    free_rank = tl.cumsum(free_int, axis=0) - free_int
    tl.store(
        FreeIdx_ptr + pid_h * b_max + free_rank,
        offs_c.to(tl.int32),
        mask=is_free & (free_rank < b_max),
    )


@triton.jit  # type: ignore[untyped-decorator]
def _sgf_token_topic_and_scatter_kernel(  # type: ignore[no-untyped-def]
    K_in_ptr,
    V_in_ptr,
    Pos_in_ptr,
    TokenIds_ptr,
    SinkLut_ptr,
    Codebook_ptr,
    FreeIdx_ptr,
    TopicSum_ptr,
    TopicCnt_ptr,
    Kappa_ptr,
    Nu_ptr,
    Mass_ptr,
    Pos_ptr,
    Attn_ptr,
    Mono_ptr,
    Topic_ptr,
    Valid_ptr,
    stride_kih,
    stride_kim,
    stride_kid,
    stride_vih,
    stride_vim,
    stride_vid,
    stride_pim,
    stride_tid,
    m,
    cap,
    b_max,
    k_topics,
    vocab_size,
    use_sink_filter,
    cosine_eps,
    HEAD_DIM: tl.constexpr,
) -> None:
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    if pid_m >= m:
        return

    if use_sink_filter != 0:
        tid = tl.load(TokenIds_ptr + pid_m * stride_tid).to(tl.int64)
        valid_tid = (tid >= 0) & (tid < vocab_size)
        safe_tid = tl.where(valid_tid, tid, 0)
        is_sink = tl.load(SinkLut_ptr + safe_tid, mask=valid_tid, other=False).to(tl.int1)
        keep = ~is_sink
    else:
        keep = True

    offs_d = tl.arange(0, HEAD_DIM)
    k_in = tl.load(K_in_ptr + pid_h * stride_kih + pid_m * stride_kim + offs_d * stride_kid).to(
        tl.float32
    )
    v_in = tl.load(V_in_ptr + pid_h * stride_vih + pid_m * stride_vim + offs_d * stride_vid)
    pos_in = tl.load(Pos_in_ptr + pid_m * stride_pim).to(tl.float32)

    k_norm = k_in / (tl.sqrt(tl.sum(k_in * k_in, axis=0)) + cosine_eps)
    cb_h_base = Codebook_ptr + pid_h * k_topics * HEAD_DIM

    best_sim = -1.0e30
    best_topic = tl.full((), 0, dtype=tl.int32)
    for t in range(0, k_topics):
        cb_t = tl.load(cb_h_base + t * HEAD_DIM + offs_d).to(tl.float32)
        cb_norm = cb_t / (tl.sqrt(tl.sum(cb_t * cb_t, axis=0)) + cosine_eps)
        sim = tl.sum(k_norm * cb_norm, axis=0)
        if sim > best_sim:
            best_sim = sim
            best_topic = t

    if keep:
        sum_base = TopicSum_ptr + (pid_h * k_topics + best_topic) * HEAD_DIM
        tl.atomic_add(sum_base + offs_d, k_in)
        tl.atomic_add(TopicCnt_ptr + pid_h * k_topics + best_topic, 1.0)

    dest = tl.load(FreeIdx_ptr + pid_h * b_max + pid_m).to(tl.int64)
    if dest < cap:
        s_dst = pid_h * cap + dest
        tl.store(
            Kappa_ptr + s_dst * HEAD_DIM + offs_d,
            k_in.to(Kappa_ptr.dtype.element_ty),
        )
        tl.store(
            Nu_ptr + s_dst * HEAD_DIM + offs_d,
            v_in.to(Nu_ptr.dtype.element_ty),
        )
        tl.store(Mass_ptr + s_dst, tl.where(keep, 1.0, 0.0))
        tl.store(Pos_ptr + s_dst, pos_in)
        tl.store(Attn_ptr + s_dst, 0.0)
        tl.store(Mono_ptr + s_dst, 0)
        tl.store(Topic_ptr + s_dst, best_topic.to(tl.int16))
        tl.store(Valid_ptr + s_dst, keep)


@triton.jit  # type: ignore[untyped-decorator]
def _sgf_tc_topic_and_scatter_kernel(  # type: ignore[no-untyped-def]
    K_in_ptr,
    V_in_ptr,
    Pos_in_ptr,
    TokenIds_ptr,
    SinkLut_ptr,
    CbTC_ptr,
    CbInvNorm_ptr,
    FreeIdx_ptr,
    TopicSum_ptr,
    TopicCnt_ptr,
    Kappa_ptr,
    Nu_ptr,
    Mass_ptr,
    Pos_ptr,
    Attn_ptr,
    Mono_ptr,
    Topic_ptr,
    Valid_ptr,
    stride_kih,
    stride_kim,
    stride_kid,
    stride_vih,
    stride_vim,
    stride_vid,
    stride_pim,
    stride_tid,
    m,
    cap,
    free_stride,
    vocab_size,
    use_sink_filter,
    cosine_eps,
    HEAD_DIM: tl.constexpr,
    K_TOPICS: tl.constexpr,
) -> None:
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)

    offs_m = pid_m * 16 + tl.arange(0, 16)
    mask_m = offs_m < m
    offs_d = tl.arange(0, HEAD_DIM)
    offs_k = tl.arange(0, K_TOPICS)

    k_tile = tl.load(
        K_in_ptr + pid_h * stride_kih + offs_m[:, None] * stride_kim + offs_d[None, :] * stride_kid,
        mask=mask_m[:, None],
        other=0.0,
    )
    cb_base = CbTC_ptr + pid_h * K_TOPICS * HEAD_DIM
    cb_tile = tl.load(cb_base + offs_k[:, None] * HEAD_DIM + offs_d[None, :])
    cb_inv = tl.load(CbInvNorm_ptr + pid_h * K_TOPICS + offs_k).to(tl.float32)

    k_f = k_tile.to(tl.float32)
    k_inv = 1.0 / (tl.sqrt(tl.sum(k_f * k_f, axis=1)) + cosine_eps)
    sims = tl.dot(k_tile, tl.trans(cb_tile)) * (k_inv[:, None] * cb_inv[None, :])
    best_topics = tl.argmax(sims, axis=1, tie_break_left=True).to(tl.int32)

    local_r = tl.arange(0, 16)
    for r in range(0, 16):
        row_m = pid_m * 16 + r
        if row_m < m:
            if use_sink_filter != 0:
                tid = tl.load(TokenIds_ptr + row_m * stride_tid).to(tl.int64)
                valid_tid = (tid >= 0) & (tid < vocab_size)
                safe_tid = tl.where(valid_tid, tid, 0)
                is_sink = tl.load(SinkLut_ptr + safe_tid, mask=valid_tid, other=False).to(tl.int1)
                keep = ~is_sink
            else:
                keep = True

            b_top = tl.sum(tl.where(local_r == r, best_topics, 0), axis=0)
            k_row = tl.load(
                K_in_ptr + pid_h * stride_kih + row_m * stride_kim + offs_d * stride_kid
            )
            v_row = tl.load(
                V_in_ptr + pid_h * stride_vih + row_m * stride_vim + offs_d * stride_vid
            )
            pos_in = tl.load(Pos_in_ptr + row_m * stride_pim).to(tl.float32)

            if keep:
                sum_base = TopicSum_ptr + (pid_h * K_TOPICS + b_top) * HEAD_DIM
                tl.atomic_add(sum_base + offs_d, k_row.to(tl.float32))
                tl.atomic_add(TopicCnt_ptr + pid_h * K_TOPICS + b_top, 1.0)

            dest = tl.load(FreeIdx_ptr + pid_h * free_stride + row_m).to(tl.int64)
            if dest < cap:
                s_dst = pid_h * cap + dest
                tl.store(
                    Kappa_ptr + s_dst * HEAD_DIM + offs_d, k_row.to(Kappa_ptr.dtype.element_ty)
                )
                tl.store(Nu_ptr + s_dst * HEAD_DIM + offs_d, v_row.to(Nu_ptr.dtype.element_ty))
                tl.store(Mass_ptr + s_dst, tl.where(keep, 1.0, 0.0))
                tl.store(Pos_ptr + s_dst, pos_in)
                tl.store(Attn_ptr + s_dst, 0.0)
                tl.store(Mono_ptr + s_dst, 0)
                tl.store(Topic_ptr + s_dst, b_top.to(tl.int16))
                tl.store(Valid_ptr + s_dst, keep)


@triton.jit  # type: ignore[untyped-decorator]
def _sgf_update_codebook_ema_kernel(  # type: ignore[no-untyped-def]
    Codebook_ptr,
    CbTC_ptr,
    CbInvNorm_ptr,
    CbInit_ptr,
    TopicSum_ptr,
    TopicCnt_ptr,
    k_topics,
    eta,
    cosine_eps,
    HEAD_DIM: tl.constexpr,
) -> None:
    pid_t = tl.program_id(0)
    pid_h = tl.program_id(1)
    offs_d = tl.arange(0, HEAD_DIM)
    idx_tk = pid_h * k_topics + pid_t
    sum_ptrs = TopicSum_ptr + idx_tk * HEAD_DIM + offs_d

    cnt = tl.load(TopicCnt_ptr + idx_tk).to(tl.float32)
    if cnt > 0.0:
        sum_k = tl.load(sum_ptrs).to(tl.float32)
        tl.store(sum_ptrs, 0.0)
        tl.store(TopicCnt_ptr + idx_tk, 0.0)
        mean_k = sum_k / cnt
        cb_ptrs = Codebook_ptr + idx_tk * HEAD_DIM + offs_d
        init_ptr = CbInit_ptr + idx_tk
        is_init = tl.load(init_ptr).to(tl.int1)
        cb_old = tl.load(cb_ptrs).to(tl.float32)
        cb_new = tl.where(is_init, (1.0 - eta) * cb_old + eta * mean_k, mean_k)
        tl.store(cb_ptrs, cb_new)
        cb_tc = cb_new.to(CbTC_ptr.dtype.element_ty)
        tl.store(CbTC_ptr + idx_tk * HEAD_DIM + offs_d, cb_tc)
        cb_tc_f = cb_tc.to(tl.float32)
        inv_n = 1.0 / (tl.sqrt(tl.sum(cb_tc_f * cb_tc_f, axis=0)) + cosine_eps)
        tl.store(CbInvNorm_ptr + idx_tk, inv_n)
        tl.store(init_ptr, True)


@triton.jit  # type: ignore[untyped-decorator]
def _sgf_select_disjoint_pairs_kernel(  # type: ignore[no-untyped-def]
    Valid_ptr,
    NNCost_ptr,
    NNIdx_ptr,
    InDeg_ptr,
    ScratchKey_ptr,
    PairI_ptr,
    PairJ_ptr,
    NumPairs_ptr,
    FreeIdx_ptr,
    cap,
    n_wells,
    max_pairs,
    b_max,
    BLOCK_C: tl.constexpr,
) -> None:
    pid_h = tl.program_id(0)
    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < cap
    h_off = pid_h * cap
    scr_base = ScratchKey_ptr + pid_h * BLOCK_C
    INF_KEY: tl.constexpr = 1 << 62

    valid = tl.load(Valid_ptr + h_off + offs_c, mask=mask_c, other=False).to(tl.int1) & mask_c
    n_active = tl.sum(valid.to(tl.int32), axis=0)
    excess = tl.maximum(n_active - n_wells, 0)
    if excess == 0:
        tl.store(NumPairs_ptr + pid_h, 0)
        is_free0 = mask_c & (~valid)
        f0 = is_free0.to(tl.int32)
        r0 = tl.cumsum(f0, axis=0) - f0
        tl.store(
            FreeIdx_ptr + pid_h * b_max + r0,
            offs_c.to(tl.int32),
            mask=is_free0 & (r0 < b_max),
        )
        return

    nn_cost = tl.load(NNCost_ptr + h_off + offs_c, mask=valid, other=float("inf")).to(tl.float32)
    nn_idx = tl.load(NNIdx_ptr + h_off + offs_c, mask=valid, other=0).to(tl.int32)
    finite_valid = valid & (nn_cost < float("inf"))

    nn_of_nn = tl.load(NNIdx_ptr + h_off + nn_idx, mask=finite_valid, other=-1).to(tl.int32)
    in_mutual = finite_valid & (nn_of_nn == offs_c)
    is_mutual_rep = in_mutual & (offs_c < nn_idx)

    # Check if target j = nn_idx is itself in a mutual pair without extra barrier
    safe_nn2 = tl.maximum(nn_of_nn, 0)
    nn3 = tl.load(NNIdx_ptr + h_off + safe_nn2, mask=finite_valid & (nn_of_nn >= 0), other=-1).to(
        tl.int32
    )
    cost_j = tl.load(NNCost_ptr + h_off + nn_idx, mask=finite_valid, other=float("inf")).to(
        tl.float32
    )
    target_in_mutual = (cost_j < float("inf")) & (nn3 == nn_idx)

    tl.store(InDeg_ptr + h_off + offs_c, 0, mask=mask_c)
    tl.store(scr_base + offs_c, INF_KEY)
    tl.debug_barrier()

    tl.atomic_add(InDeg_ptr + h_off + nn_idx, 1, mask=finite_valid)
    tl.debug_barrier()

    in_deg = tl.load(InDeg_ptr + h_off + offs_c, mask=mask_c, other=1).to(tl.int32)
    is_pure_leaf = finite_valid & (in_deg == 0)
    is_leaf_cand = is_pure_leaf & (~target_in_mutual)

    cost_bits = tl.maximum(nn_cost, 0.0).to(tl.int32, bitcast=True).to(tl.int64)
    leaf_key = tl.where(is_leaf_cand, (cost_bits << 16) | offs_c.to(tl.int64), INF_KEY)
    tl.atomic_min(scr_base + nn_idx, leaf_key, mask=is_leaf_cand)
    tl.debug_barrier()

    best_for_hub = tl.load(scr_base + nn_idx, mask=is_leaf_cand, other=INF_KEY)
    is_best_leaf = is_leaf_cand & (leaf_key == best_for_hub)
    is_t12 = is_mutual_rep | is_best_leaf

    # Sibling pure-leaf fallback: sort remaining pure leaves by (nn_idx, cost_bits, slot)
    is_rem_leaf = is_pure_leaf & (~is_best_leaf)
    rem_key = tl.where(
        is_rem_leaf,
        (nn_idx.to(tl.int64) << 42) | (cost_bits << 10) | offs_c.to(tl.int64),
        INF_KEY,
    )
    sorted_rem = tl.sort(rem_key, dim=0)
    tl.debug_barrier()
    tl.store(scr_base + offs_c, sorted_rem)
    tl.debug_barrier()

    half_mask = offs_c < (BLOCK_C // 2)
    even_idx = tl.minimum(2 * offs_c, BLOCK_C - 2)
    k0 = tl.load(scr_base + even_idx, mask=half_mask, other=INF_KEY)
    k1 = tl.load(scr_base + even_idx + 1, mask=half_mask, other=INF_KEY)
    sib_ok = half_mask & (k0 < INF_KEY) & (k1 < INF_KEY)
    sib_i = (k0 & 0x3FF).to(tl.int32)
    sib_j = (k1 & 0x3FF).to(tl.int32)
    c0 = ((k0 >> 10) & 0x7FFFFFFF).to(tl.int32).to(tl.float32, bitcast=True)
    c1 = ((k1 >> 10) & 0x7FFFFFFF).to(tl.int32).to(tl.float32, bitcast=True)
    sib_cost_bits = tl.maximum(c0 + c1 + 1.0, 0.0).to(tl.int32, bitcast=True).to(tl.int64)
    sib_cand_key = (sib_cost_bits << 20) | (sib_i.to(tl.int64) << 10) | sib_j.to(tl.int64)

    t12_cand_key = tl.where(
        is_t12,
        (cost_bits << 20) | (offs_c.to(tl.int64) << 10) | nn_idx.to(tl.int64),
        INF_KEY,
    )
    tl.debug_barrier()
    tl.store(scr_base + offs_c, t12_cand_key)
    tl.debug_barrier()
    tl.store(scr_base + sib_i, sib_cand_key, mask=sib_ok)
    tl.debug_barrier()

    all_cand = tl.load(scr_base + offs_c)
    sorted_cand = tl.sort(all_cand, dim=0)

    take_limit = tl.minimum(excess, max_pairs)
    do_take = (offs_c < take_limit) & (sorted_cand < INF_KEY)
    out_i = ((sorted_cand >> 10) & 0x3FF).to(tl.int32)
    out_j = (sorted_cand & 0x3FF).to(tl.int32)
    p_base = pid_h * max_pairs
    tl.store(PairI_ptr + p_base + offs_c, out_i, mask=do_take)
    tl.store(PairJ_ptr + p_base + offs_c, out_j, mask=do_take)
    n_take = tl.sum(do_take.to(tl.int32), axis=0)
    tl.store(NumPairs_ptr + pid_h, n_take)

    # Pre-populate FreeIdx_ptr for the next absorb_tokens call (eliminating find_free launch)
    tl.debug_barrier()
    tl.store(InDeg_ptr + h_off + offs_c, valid.to(tl.int32), mask=mask_c)
    tl.debug_barrier()
    tl.store(InDeg_ptr + h_off + out_j, 0, mask=do_take)
    tl.debug_barrier()
    post_valid = tl.load(InDeg_ptr + h_off + offs_c, mask=mask_c, other=1) != 0
    is_free = mask_c & (~post_valid)
    free_int = is_free.to(tl.int32)
    free_rank = tl.cumsum(free_int, axis=0) - free_int
    tl.store(
        FreeIdx_ptr + pid_h * b_max + free_rank,
        offs_c.to(tl.int32),
        mask=is_free & (free_rank < b_max),
    )


@triton.jit  # type: ignore[untyped-decorator]
def _sgf_combine_pairs_kernel(  # type: ignore[no-untyped-def]
    Kappa_ptr,
    Nu_ptr,
    Mass_ptr,
    Pos_ptr,
    Attn_ptr,
    Topic_ptr,
    Valid_ptr,
    PairI_ptr,
    PairJ_ptr,
    NumPairs_ptr,
    cap,
    max_pairs,
    sharpness_ratio,
    HEAD_DIM: tl.constexpr,
) -> None:
    pid_p = tl.program_id(0)
    pid_h = tl.program_id(1)
    n_pairs = tl.load(NumPairs_ptr + pid_h).to(tl.int32)
    if pid_p >= n_pairs:
        return

    idx_i = tl.load(PairI_ptr + pid_h * max_pairs + pid_p).to(tl.int64)
    idx_j = tl.load(PairJ_ptr + pid_h * max_pairs + pid_p).to(tl.int64)

    si = pid_h * cap + idx_i
    sj = pid_h * cap + idx_j
    offs_d = tl.arange(0, HEAD_DIM)

    m_i = tl.load(Mass_ptr + si).to(tl.float32)
    p_i = tl.load(Pos_ptr + si).to(tl.float32)
    a_i = tl.load(Attn_ptr + si).to(tl.float32)
    t_i = tl.load(Topic_ptr + si).to(tl.int16)

    m_j = tl.load(Mass_ptr + sj).to(tl.float32)
    p_j = tl.load(Pos_ptr + sj).to(tl.float32)
    a_j = tl.load(Attn_ptr + sj).to(tl.float32)
    t_j = tl.load(Topic_ptr + sj).to(tl.int16)

    k_i = tl.load(Kappa_ptr + si * HEAD_DIM + offs_d).to(tl.float32)
    v_i = tl.load(Nu_ptr + si * HEAD_DIM + offs_d).to(tl.float32)
    k_j = tl.load(Kappa_ptr + sj * HEAD_DIM + offs_d).to(tl.float32)
    v_j = tl.load(Nu_ptr + sj * HEAD_DIM + offs_d).to(tl.float32)

    m_tot = m_i + m_j
    w_i = m_i / m_tot
    w_j = m_j / m_tot

    use_j = (m_i >= sharpness_ratio * m_j) & (p_j > p_i)
    use_i = (m_j >= sharpness_ratio * m_i) & (p_i > p_j)

    k_out = tl.where(use_j, k_j, tl.where(use_i, k_i, w_i * k_i + w_j * k_j))
    v_out = tl.where(use_j, v_j, tl.where(use_i, v_i, w_i * v_i + w_j * v_j))
    p_out = tl.where(use_j, p_j, tl.where(use_i, p_i, w_i * p_i + w_j * p_j))
    a_out = w_i * a_i + w_j * a_j
    t_heavy = tl.where(m_i >= m_j, t_i, t_j)
    t_out = tl.where(use_j, t_j, tl.where(use_i, t_i, t_heavy))

    tl.store(Kappa_ptr + si * HEAD_DIM + offs_d, k_out.to(Kappa_ptr.dtype.element_ty))
    tl.store(Nu_ptr + si * HEAD_DIM + offs_d, v_out.to(Nu_ptr.dtype.element_ty))
    tl.store(Mass_ptr + si, m_tot)
    tl.store(Pos_ptr + si, p_out)
    tl.store(Attn_ptr + si, a_out)
    tl.store(Topic_ptr + si, t_out)

    tl.store(Mass_ptr + sj, 0.0)
    tl.store(Valid_ptr + sj, False)


def compute_gist_frame_positions(
    pos: Tensor,
    valid_mask: Tensor,
    total_tokens: int,
    anchor_len: int,
    recalled_len: int,
    bridge_len: int,
    window_len: int,
    frame_span: int,
) -> Tensor:
    """Compute bounded monotonic read-position frame for gist wells (SPEC Sec. 3.4).

    Uses vectorized `torch.cummax` with zero host-device synchronizations.

    Args:
        pos: `[H_kv, C]` fp32 mass-weighted true token positions.
        valid_mask: `[H_kv, C]` bool active well mask.
        total_tokens: Total true tokens ingested so far (L).
        anchor_len: Exact anchor length (A).
        recalled_len: Active recalled pool token count (R_cur).
        bridge_len: Active bridge token count (B_cur).
        window_len: Active window token count (W_cur).
        frame_span: Total non-anchor frame span (S).

    Returns:
        `x_frame`: `[H_kv, C]` fp32 read positions for each well slot (0.0 for invalid slots).
    """
    if total_tokens <= anchor_len + frame_span:
        return torch.where(valid_mask, pos, torch.zeros_like(pos))

    h_kv, cap = pos.shape
    device = pos.device

    t_tail = recalled_len + bridge_len + window_len
    g_far = float(anchor_len)
    g_near = float(anchor_len + frame_span - t_tail - 1)
    wb = float(window_len + bridge_len)
    l_f = float(total_tokens)

    block_c = triton.next_power_of_2(max(cap, 16))
    if pos.is_cuda and block_c <= 1024 and pos.is_contiguous() and valid_mask.is_contiguous():
        out = torch.empty_like(pos)
        _sgf_gist_frame_pos_kernel[(h_kv,)](
            pos,
            valid_mask,
            out,
            cap,
            l_f,
            g_far,
            g_near,
            wb,
            BLOCK_C=block_c,
            num_warps=4,
        )
        return out

    # 1. Normalized true-age projection
    n_valid = valid_mask.sum(dim=-1, keepdim=True)  # [H_kv, 1]
    pos_masked_inf = pos.masked_fill(~valid_mask, float("inf"))
    p_old_raw = pos_masked_inf.amin(dim=-1, keepdim=True)
    p_old = torch.where(n_valid > 0, p_old_raw, torch.full_like(p_old_raw, l_f))

    age = torch.clamp(l_f - pos, min=wb)
    denom_d = torch.clamp(l_f - p_old - wb, min=1.0)
    u = torch.clamp((age - wb) / denom_d, min=0.0, max=1.0)
    x_tilde = g_near - u * (g_near - g_far)

    # 2. Sort valid wells ascending by x_tilde; invalid slots go to the end (+inf)
    x_tilde_sort_key = x_tilde.masked_fill(~valid_mask, float("inf"))
    sorted_x_tilde, sort_idx = torch.sort(x_tilde_sort_key, dim=-1)

    # 3. Monotonic minimum-gap pass via O(n) torch.cummax
    n_valid_f = n_valid.to(dtype=torch.float32)
    gap_denom = torch.clamp(n_valid_f - 1.0, min=1.0)
    gap = torch.clamp((g_near - g_far) / gap_denom, max=1.0)  # [H_kv, 1]

    rank = torch.arange(cap, device=device, dtype=torch.float32).unsqueeze(0)  # [1, C]
    lo = g_far + rank * gap
    hi = g_near - torch.clamp(n_valid_f - 1.0 - rank, min=0.0) * gap

    # Clamp invalid tail entries safely before cummax
    valid_sorted = rank < n_valid_f
    x_prime = torch.where(
        valid_sorted,
        torch.clamp(sorted_x_tilde, min=lo, max=hi),
        torch.full_like(sorted_x_tilde, float("-inf")),
    )

    shifted = x_prime - rank * gap
    x_sorted = torch.cummax(shifted, dim=-1).values + rank * gap
    x_sorted = torch.where(valid_sorted, x_sorted, torch.zeros_like(x_sorted))

    # 4. Unsort back to original well slot order
    x_frame = torch.zeros_like(pos)
    x_frame.scatter_(dim=-1, index=sort_idx, src=x_sorted)
    return x_frame


def build_sink_token_lut(
    vocab_size: int,
    sink_token_ids: list[int],
    device: torch.device,
) -> Tensor:
    """Create a precomputed boolean lookup table `[vocab_size]` for sink-token filtering."""
    lut = torch.zeros(vocab_size, dtype=torch.bool, device=device)
    valid_ids = [tid for tid in sink_token_ids if 0 <= tid < vocab_size]
    if valid_ids:
        lut[torch.tensor(valid_ids, dtype=torch.long, device=device)] = True
    return lut


class SGFFieldLayer:
    """Pre-allocated resident field state for a single global full-attention layer.

    Holds all resident tiers (`anchor`, `gist`, `recalled`, `bridge`, `window`) in
    fixed-capacity pre-allocated GPU buffers so VRAM stays strictly flat for L > A + S.
    """

    def __init__(
        self,
        num_kv_heads: int,
        head_dim: int,
        config: SGFConfig,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
        sink_token_lut: Tensor | None = None,
    ) -> None:
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.config = config
        self.device = device
        self.dtype = dtype
        self.sink_token_lut = sink_token_lut

        h = num_kv_heads
        d = head_dim
        c = config.well_capacity  # N_wells + B
        k_topics = config.heuristics.num_topics

        # --- Gist well state (SPEC Sec. 3.2) ---
        self.kappa: Tensor = torch.zeros((h, c, d), dtype=dtype, device=device)
        self.nu: Tensor = torch.zeros((h, c, d), dtype=dtype, device=device)
        self.mass: Tensor = torch.zeros((h, c), dtype=torch.float32, device=device)
        self.pos: Tensor = torch.zeros((h, c), dtype=torch.float32, device=device)
        self.attn_ema: Tensor = torch.zeros((h, c), dtype=torch.float32, device=device)
        self.monopoly_steps: Tensor = torch.zeros((h, c), dtype=torch.int32, device=device)
        self.topic_id: Tensor = torch.zeros((h, c), dtype=torch.int16, device=device)
        self.valid_mask: Tensor = torch.zeros((h, c), dtype=torch.bool, device=device)

        # Online EMA topic codebook
        self.codebook: Tensor = torch.zeros((h, k_topics, d), dtype=torch.float32, device=device)
        self._codebook_tc: Tensor = torch.zeros((h, k_topics, d), dtype=dtype, device=device)
        self._codebook_inv_norm: Tensor = torch.zeros(
            (h, k_topics), dtype=torch.float32, device=device
        )
        self.codebook_initialized: Tensor = torch.zeros(
            (h, k_topics), dtype=torch.bool, device=device
        )

        # --- Exact pre-allocated tier buffers ---
        a_max = config.max_anchor_size
        r_max = config.recalled_max
        b_max = config.bridge_size
        w_max = config.window_size

        self.anchor_k: Tensor = torch.zeros((h, a_max, d), dtype=dtype, device=device)
        self.anchor_v: Tensor = torch.zeros((h, a_max, d), dtype=dtype, device=device)
        self.anchor_len: int = 0

        self.recalled_k: Tensor = torch.zeros((h, r_max, d), dtype=dtype, device=device)
        self.recalled_v: Tensor = torch.zeros((h, r_max, d), dtype=dtype, device=device)
        self.recalled_len: int = 0

        self.bridge_k: Tensor = torch.zeros((h, b_max, d), dtype=dtype, device=device)
        self.bridge_v: Tensor = torch.zeros((h, b_max, d), dtype=dtype, device=device)
        self.bridge_pos: Tensor = torch.zeros((b_max,), dtype=torch.float32, device=device)
        self.bridge_token_ids: Tensor = torch.full((b_max,), -1, dtype=torch.long, device=device)
        self.bridge_len: int = 0

        self.window_k: Tensor = torch.zeros((h, w_max, d), dtype=dtype, device=device)
        self.window_v: Tensor = torch.zeros((h, w_max, d), dtype=dtype, device=device)
        self.window_pos: Tensor = torch.zeros((w_max,), dtype=torch.float32, device=device)
        self.window_token_ids: Tensor = torch.full((w_max,), -1, dtype=torch.long, device=device)
        self.window_len: int = 0
        self.window_head: int = 0

        self.has_gist: bool = False
        self._max_active_wells: int = 0
        self.gist_version: int = 0
        self.tail_is_post_rope: bool = True
        self.total_tokens: int = 0

        # Tiny 1D/2D index & scratch constants for zero-alloc merge
        block_c_pow2 = triton.next_power_of_2(max(c, 16))
        max_pairs = max(c // 2, 1)
        self._block_c_pow2: int = block_c_pow2
        self._block_k_pow2: int = triton.next_power_of_2(max(k_topics, 16))
        self._max_pairs: int = max_pairs
        self._slot_arange: Tensor = torch.arange(c, device=device).unsqueeze(0)
        self._head_arange: Tensor = torch.arange(h, device=device)
        self._step_rank_c: Tensor = torch.arange(c, device=device).unsqueeze(0)
        self._nn_cost_buf: Tensor = torch.empty((h, c), dtype=torch.float32, device=device)
        self._nn_idx_buf: Tensor = torch.empty((h, c), dtype=torch.int64, device=device)
        self._merged_j_buf: Tensor = torch.zeros((h, c), dtype=torch.int32, device=device)
        self._best_leaf_buf: Tensor = torch.empty(
            (h, block_c_pow2), dtype=torch.int64, device=device
        )
        self._free_idx_buf: Tensor = (
            torch.arange(b_max, dtype=torch.int32, device=device)
            .unsqueeze(0)
            .expand(h, b_max)
            .contiguous()
        )
        self._init_free_idx: Tensor = self._free_idx_buf.clone()
        self._free_idx_valid: bool = True
        self._bulk_idx_buf: Tensor = (
            torch.arange(c, dtype=torch.int32, device=device).unsqueeze(0).expand(h, c).contiguous()
        )
        self._topic_sum_buf: Tensor = torch.zeros(
            (h, k_topics, d), dtype=torch.float32, device=device
        )
        self._topic_cnt_buf: Tensor = torch.zeros((h, k_topics), dtype=torch.float32, device=device)
        self._pair_i_buf: Tensor = torch.empty((h, max_pairs), dtype=torch.int32, device=device)
        self._pair_j_buf: Tensor = torch.empty((h, max_pairs), dtype=torch.int32, device=device)
        self._num_pairs_buf: Tensor = torch.zeros((h,), dtype=torch.int32, device=device)

        warm_key = (d, block_c_pow2, k_topics, dtype)
        if (
            device.type == "cuda"
            and d in (32, 64, 128, 256)
            and block_c_pow2 <= 1024
            and warm_key not in _WARMED_MERGE_KERNELS
        ):
            _WARMED_MERGE_KERNELS.add(warm_key)
            _sgf_find_free_and_zero_topics_kernel[(h,)](
                self.valid_mask,
                self._free_idx_buf,
                self._topic_cnt_buf,
                c,
                b_max,
                k_topics,
                BLOCK_C=block_c_pow2,
                BLOCK_K=self._block_k_pow2,
                num_warps=4,
            )
            lut_w = self.sink_token_lut if self.sink_token_lut is not None else self.valid_mask
            use_tc_topic = (
                dtype in (torch.bfloat16, torch.float16) and k_topics == 64 and d in (64, 128, 256)
            )
            for warm_m in (0, 1, b_max):
                p_view = self.bridge_pos[1:] if (warm_m == 1 and b_max > 1) else self.bridge_pos
                k_view = self.bridge_k[:, 1:, :] if (warm_m == 1 and b_max > 1) else self.bridge_k
                v_view = self.bridge_v[:, 1:, :] if (warm_m == 1 and b_max > 1) else self.bridge_v
                if use_tc_topic:
                    _sgf_tc_topic_and_scatter_kernel[(max(1, triton.cdiv(warm_m, 16)), h)](
                        k_view,
                        v_view,
                        p_view,
                        self.bridge_token_ids,
                        lut_w,
                        self._codebook_tc,
                        self._codebook_inv_norm,
                        self._free_idx_buf,
                        self._topic_sum_buf,
                        self._topic_cnt_buf,
                        self.kappa,
                        self.nu,
                        self.mass,
                        self.pos,
                        self.attn_ema,
                        self.monopoly_steps,
                        self.topic_id,
                        self.valid_mask,
                        k_view.stride(0),
                        k_view.stride(1),
                        k_view.stride(2),
                        v_view.stride(0),
                        v_view.stride(1),
                        v_view.stride(2),
                        p_view.stride(0),
                        self.bridge_token_ids.stride(0),
                        warm_m,
                        c,
                        b_max,
                        0,
                        0,
                        config.heuristics.cosine_eps,
                        HEAD_DIM=d,
                        K_TOPICS=64,
                        num_warps=4,
                    )
                else:
                    _sgf_token_topic_and_scatter_kernel[(b_max, h)](
                        k_view,
                        v_view,
                        p_view,
                        self.bridge_token_ids,
                        lut_w,
                        self.codebook,
                        self._free_idx_buf,
                        self._topic_sum_buf,
                        self._topic_cnt_buf,
                        self.kappa,
                        self.nu,
                        self.mass,
                        self.pos,
                        self.attn_ema,
                        self.monopoly_steps,
                        self.topic_id,
                        self.valid_mask,
                        k_view.stride(0),
                        k_view.stride(1),
                        k_view.stride(2),
                        v_view.stride(0),
                        v_view.stride(1),
                        v_view.stride(2),
                        p_view.stride(0),
                        self.bridge_token_ids.stride(0),
                        warm_m,
                        c,
                        b_max,
                        k_topics,
                        0,
                        0,
                        config.heuristics.cosine_eps,
                        HEAD_DIM=d,
                        num_warps=4,
                    )
            _sgf_update_codebook_ema_kernel[(k_topics, h)](
                self.codebook,
                self._codebook_tc,
                self._codebook_inv_norm,
                self.codebook_initialized,
                self._topic_sum_buf,
                self._topic_cnt_buf,
                k_topics,
                config.heuristics.topic_ema_rate,
                config.heuristics.cosine_eps,
                HEAD_DIM=d,
                num_warps=4,
            )
            compute_merge_nearest_neighbors(
                self.kappa,
                self.mass,
                self.attn_ema,
                self.topic_id,
                self.valid_mask,
                config.heuristics,
                out_cost=self._nn_cost_buf,
                out_idx=self._nn_idx_buf,
            )
            _sgf_select_disjoint_pairs_kernel[(h,)](
                self.valid_mask,
                self._nn_cost_buf,
                self._nn_idx_buf,
                self._merged_j_buf,
                self._best_leaf_buf,
                self._pair_i_buf,
                self._pair_j_buf,
                self._num_pairs_buf,
                self._free_idx_buf,
                c,
                config.n_wells,
                max_pairs,
                b_max,
                BLOCK_C=block_c_pow2,
                num_warps=4,
            )
            _sgf_combine_pairs_kernel[(max_pairs, h)](
                self.kappa,
                self.nu,
                self.mass,
                self.pos,
                self.attn_ema,
                self.topic_id,
                self.valid_mask,
                self._pair_i_buf,
                self._pair_j_buf,
                self._num_pairs_buf,
                c,
                max_pairs,
                config.heuristics.sharpness_mass_ratio,
                HEAD_DIM=d,
                num_warps=4,
            )
            update_attn_and_monopoly(
                self.mass,
                self.attn_ema,
                self.monopoly_steps,
                self.valid_mask,
                self._nn_cost_buf,
                config.heuristics,
            )
            self._topic_sum_buf.zero_()
            self._topic_cnt_buf.zero_()
            self._free_idx_buf.copy_(self._init_free_idx)
            self._free_idx_valid = True
            self.codebook.zero_()
            self._codebook_tc.zero_()
            self._codebook_inv_norm.zero_()
            self.codebook_initialized.fill_(False)
            self.mass.zero_()
            self.pos.zero_()
            self.topic_id.zero_()
            self.valid_mask.fill_(False)
        if (
            device.type == "cuda"
            and block_c_pow2 <= 1024
            and block_c_pow2 not in _WARMED_FRAME_POS_KERNELS
        ):
            _WARMED_FRAME_POS_KERNELS.add(block_c_pow2)
            _sgf_gist_frame_pos_kernel[(h,)](
                self.pos,
                self.valid_mask,
                self._nn_cost_buf,
                c,
                2048.0,
                0.0,
                512.0,
                512.0,
                BLOCK_C=block_c_pow2,
                num_warps=4,
            )

    def resident_bytes(self) -> int:
        """Total bytes of all pre-allocated resident tensors in this layer."""
        tensors = (
            self.kappa,
            self.nu,
            self.mass,
            self.pos,
            self.attn_ema,
            self.monopoly_steps,
            self.topic_id,
            self.valid_mask,
            self.codebook,
            self.codebook_initialized,
            self.anchor_k,
            self.anchor_v,
            self.recalled_k,
            self.recalled_v,
            self.bridge_k,
            self.bridge_v,
            self.bridge_pos,
            self.bridge_token_ids,
            self.window_k,
            self.window_v,
            self.window_pos,
            self.window_token_ids,
        )
        return sum(t.numel() * t.element_size() for t in tensors)

    def reset(self, active_heads: int | None = None) -> None:
        """Reset all logical state in-place so pre-allocated GPU buffers can be recycled."""
        h_use = self.num_kv_heads if active_heads is None else active_heads
        self.mass[:h_use].zero_()
        self.attn_ema[:h_use].zero_()
        self.monopoly_steps[:h_use].zero_()
        self.valid_mask[:h_use].fill_(False)
        self._codebook_tc[:h_use].zero_()
        self._codebook_inv_norm[:h_use].zero_()
        self.codebook_initialized[:h_use].fill_(False)
        self._topic_cnt_buf[:h_use].zero_()
        self._topic_sum_buf[:h_use].zero_()
        self._free_idx_buf[:h_use].copy_(self._init_free_idx[:h_use])
        self._free_idx_valid = True
        self.anchor_len = 0
        self.recalled_len = 0
        self.bridge_len = 0
        self.window_len = 0
        self.window_head = 0
        self.has_gist = False
        self._max_active_wells = 0
        self.gist_version += 1
        self.tail_is_post_rope = True
        self.total_tokens = 0

    def _assign_and_update_topics(self, k_pre: Tensor, keep_mask: Tensor) -> Tensor:
        """Assign nearest codebook topic and update winning centroids via EMA (zero sync).

        Args:
            k_pre: `[H_kv, m, D_h]` incoming pre-RoPE keys.
            keep_mask: `[H_kv, m]` bool mask of non-sink tokens.

        Returns:
            `topics`: `[H_kv, m]` int16 topic indices.
        """
        h_cfg = self.config.heuristics
        eps = h_cfg.cosine_eps
        eta = h_cfg.topic_ema_rate
        k_f = k_pre.to(dtype=torch.float32)
        k_norm = k_f / (torch.linalg.vector_norm(k_f, dim=-1, keepdim=True) + eps)

        cb_norm = self.codebook / (
            torch.linalg.vector_norm(self.codebook, dim=-1, keepdim=True) + eps
        )
        # Cosine similarity: [H_kv, m, K_topics]
        sim = torch.bmm(k_norm, cb_norm.transpose(-1, -2))
        best_topic = sim.argmax(dim=-1)  # [H_kv, m]

        # Online EMA update of winning codebook vectors using scatter_add
        h_kv, _, d_h = k_f.shape
        k_topics = self.codebook.shape[1]
        weight = keep_mask.to(dtype=torch.float32).unsqueeze(-1)  # [H_kv, m, 1]
        weighted_k = k_f * weight

        sum_k = torch.zeros((h_kv, k_topics, d_h), dtype=torch.float32, device=self.device)
        count_k = torch.zeros((h_kv, k_topics, 1), dtype=torch.float32, device=self.device)
        idx_exp = best_topic.unsqueeze(-1).expand(-1, -1, d_h)
        sum_k.scatter_add_(dim=1, index=idx_exp, src=weighted_k)
        count_k.scatter_add_(dim=1, index=best_topic.unsqueeze(-1), src=weight)

        has_update = count_k > 0
        mean_k = sum_k / count_k.clamp(min=1.0)

        init_exp = self.codebook_initialized.unsqueeze(-1)
        ema_updated = (1.0 - eta) * self.codebook + eta * mean_k
        new_cb = torch.where(init_exp, ema_updated, mean_k)
        self.codebook.copy_(torch.where(has_update, new_cb, self.codebook))
        self._codebook_tc.copy_(self.codebook.to(dtype=self.dtype))
        cb_tc_f = self._codebook_tc.to(dtype=torch.float32)
        self._codebook_inv_norm.copy_(1.0 / (torch.linalg.vector_norm(cb_tc_f, dim=-1) + eps))
        self.codebook_initialized.logical_or_(has_update.squeeze(-1))

        return best_topic.to(dtype=torch.int16)

    def absorb_tokens(
        self,
        k_pre: Tensor,
        v: Tensor,
        positions: Tensor,
        token_ids: Tensor | None = None,
        active_heads: int | None = None,
    ) -> None:
        """Absorb a batch of tokens (length m <= B) into gist wells and merge to N_wells.

        Zero host-device synchronizations.

        Args:
            k_pre: `[H_kv, m, D_h]` pre-RoPE keys.
            v: `[H_kv, m, D_h]` values.
            positions: `[m]` fp32 true token positions.
            token_ids: Optional `[m]` int64 token IDs for sink filtering.
            active_heads: Optional prefix of heads `<= num_kv_heads` to process.
        """
        m = k_pre.shape[1]
        if not self.config.enable_gist or m == 0:
            return
        if m > self.config.bridge_size:
            raise ValueError(
                f"absorb_tokens batch size {m} exceeds bridge_size {self.config.bridge_size}"
            )

        h_kv = self.num_kv_heads if active_heads is None else active_heads
        c = self.config.well_capacity
        b_max = self.config.bridge_size
        k_topics = self.config.heuristics.num_topics

        if (
            self.device.type == "cuda"
            and self.head_dim in (32, 64, 128, 256)
            and self._block_c_pow2 <= 1024
        ):
            use_sink = int(
                self.config.enable_sink_filter
                and self.sink_token_lut is not None
                and token_ids is not None
            )
            tid_t = token_ids if token_ids is not None else self.bridge_token_ids
            lut_t = self.sink_token_lut if self.sink_token_lut is not None else self.valid_mask
            vocab_sz = int(self.sink_token_lut.shape[0]) if self.sink_token_lut is not None else 0

            if not self._free_idx_valid:
                _sgf_find_free_and_zero_topics_kernel[(h_kv,)](
                    self.valid_mask,
                    self._free_idx_buf,
                    self._topic_cnt_buf,
                    c,
                    b_max,
                    k_topics,
                    BLOCK_C=self._block_c_pow2,
                    BLOCK_K=self._block_k_pow2,
                    num_warps=4,
                )
            if (
                self.dtype in (torch.bfloat16, torch.float16)
                and k_topics == 64
                and self.head_dim in (64, 128, 256)
                and k_pre.dtype == self.dtype
            ):
                _sgf_tc_topic_and_scatter_kernel[(triton.cdiv(m, 16), h_kv)](
                    k_pre,
                    v,
                    positions,
                    tid_t,
                    lut_t,
                    self._codebook_tc,
                    self._codebook_inv_norm,
                    self._free_idx_buf,
                    self._topic_sum_buf,
                    self._topic_cnt_buf,
                    self.kappa,
                    self.nu,
                    self.mass,
                    self.pos,
                    self.attn_ema,
                    self.monopoly_steps,
                    self.topic_id,
                    self.valid_mask,
                    k_pre.stride(0),
                    k_pre.stride(1),
                    k_pre.stride(2),
                    v.stride(0),
                    v.stride(1),
                    v.stride(2),
                    positions.stride(0),
                    tid_t.stride(0),
                    m,
                    c,
                    b_max,
                    vocab_sz,
                    use_sink,
                    self.config.heuristics.cosine_eps,
                    HEAD_DIM=self.head_dim,
                    K_TOPICS=64,
                    num_warps=4,
                )
            else:
                _sgf_token_topic_and_scatter_kernel[(b_max, h_kv)](
                    k_pre,
                    v,
                    positions,
                    tid_t,
                    lut_t,
                    self.codebook,
                    self._free_idx_buf,
                    self._topic_sum_buf,
                    self._topic_cnt_buf,
                    self.kappa,
                    self.nu,
                    self.mass,
                    self.pos,
                    self.attn_ema,
                    self.monopoly_steps,
                    self.topic_id,
                    self.valid_mask,
                    k_pre.stride(0),
                    k_pre.stride(1),
                    k_pre.stride(2),
                    v.stride(0),
                    v.stride(1),
                    v.stride(2),
                    positions.stride(0),
                    tid_t.stride(0),
                    m,
                    c,
                    b_max,
                    k_topics,
                    vocab_sz,
                    use_sink,
                    self.config.heuristics.cosine_eps,
                    HEAD_DIM=self.head_dim,
                    num_warps=4,
                )
            _sgf_update_codebook_ema_kernel[(k_topics, h_kv)](
                self.codebook,
                self._codebook_tc,
                self._codebook_inv_norm,
                self.codebook_initialized,
                self._topic_sum_buf,
                self._topic_cnt_buf,
                k_topics,
                self.config.heuristics.topic_ema_rate,
                self.config.heuristics.cosine_eps,
                HEAD_DIM=self.head_dim,
                num_warps=4,
            )
            self._free_idx_valid = False
        else:
            # 1. Sink filter
            if (
                self.config.enable_sink_filter
                and self.sink_token_lut is not None
                and token_ids is not None
            ):
                valid_tid = (token_ids >= 0) & (token_ids < self.sink_token_lut.shape[0])
                safe_tid = token_ids.clamp(min=0, max=self.sink_token_lut.shape[0] - 1)
                is_sink = valid_tid & self.sink_token_lut[safe_tid]
                keep_1d = ~is_sink
            else:
                keep_1d = torch.ones((m,), dtype=torch.bool, device=self.device)

            keep_mask = keep_1d.unsqueeze(0).expand(h_kv, m)

            # 2. Assign topics and update codebook
            topics = self._assign_and_update_topics(k_pre, keep_mask)

            # 3. Find m unoccupied slots per head without nonzero() sync
            free_order = (
                (~self.valid_mask)
                .to(dtype=torch.int32)
                .argsort(dim=-1, descending=True, stable=True)
            )
            dest_idx = free_order[:, :m]  # [H_kv, m]
            dest_idx_vec = dest_idx.unsqueeze(-1).expand(-1, -1, self.head_dim)

            pos_exp = positions.to(dtype=torch.float32).unsqueeze(0).expand(h_kv, m)
            ones_m = torch.ones((h_kv, m), dtype=torch.float32, device=self.device)
            zeros_f = torch.zeros((h_kv, m), dtype=torch.float32, device=self.device)
            zeros_i = torch.zeros((h_kv, m), dtype=torch.int32, device=self.device)

            # Scatter incoming tokens into free slots (only mark valid where keep_mask is True)
            self.kappa.scatter_(dim=1, index=dest_idx_vec, src=k_pre.to(dtype=self.dtype))
            self.nu.scatter_(dim=1, index=dest_idx_vec, src=v.to(dtype=self.dtype))
            self.mass.scatter_(dim=1, index=dest_idx, src=torch.where(keep_mask, ones_m, zeros_f))
            self.pos.scatter_(dim=1, index=dest_idx, src=pos_exp)
            self.attn_ema.scatter_(dim=1, index=dest_idx, src=zeros_f)
            self.monopoly_steps.scatter_(dim=1, index=dest_idx, src=zeros_i)
            self.topic_id.scatter_(dim=1, index=dest_idx, src=topics)
            self.valid_mask.scatter_(dim=1, index=dest_idx, src=keep_mask)

        # 4. Merge back down to N_wells only when upper-bound active count exceeds N_wells
        self._max_active_wells += m
        if self._max_active_wells > self.config.n_wells:
            excess_upper = self._max_active_wells - self.config.n_wells
            self._merge_to_budget(max_merges_needed=excess_upper, active_heads=h_kv)
            self._max_active_wells = self.config.n_wells
        self.has_gist = True
        self.gist_version += 1

    def bulk_init_wells(
        self,
        k_pre: Tensor,
        v: Tensor,
        positions: Tensor,
        active_heads: int | None = None,
    ) -> None:
        """One-shot direct initialization of up to N_wells into an empty layer (zero merge)."""
        m = int(k_pre.shape[1])
        if not self.config.enable_gist or m == 0:
            return
        h_kv = self.num_kv_heads if active_heads is None else active_heads
        c = self.config.well_capacity
        b_max = self.config.bridge_size
        k_topics = self.config.heuristics.num_topics
        if (
            self.device.type == "cuda"
            and self.head_dim in (32, 64, 128, 256)
            and m <= c
            and self._block_c_pow2 <= 1024
        ):
            self._topic_cnt_buf[:h_kv].zero_()
            lut_t = self.sink_token_lut if self.sink_token_lut is not None else self.valid_mask
            if (
                self.dtype in (torch.bfloat16, torch.float16)
                and k_topics == 64
                and self.head_dim in (64, 128, 256)
                and k_pre.dtype == self.dtype
            ):
                _sgf_tc_topic_and_scatter_kernel[(triton.cdiv(m, 16), h_kv)](
                    k_pre,
                    v,
                    positions,
                    self.bridge_token_ids,
                    lut_t,
                    self._codebook_tc,
                    self._codebook_inv_norm,
                    self._bulk_idx_buf,
                    self._topic_sum_buf,
                    self._topic_cnt_buf,
                    self.kappa,
                    self.nu,
                    self.mass,
                    self.pos,
                    self.attn_ema,
                    self.monopoly_steps,
                    self.topic_id,
                    self.valid_mask,
                    k_pre.stride(0),
                    k_pre.stride(1),
                    k_pre.stride(2),
                    v.stride(0),
                    v.stride(1),
                    v.stride(2),
                    positions.stride(0),
                    self.bridge_token_ids.stride(0),
                    m,
                    c,
                    c,
                    0,
                    0,
                    self.config.heuristics.cosine_eps,
                    HEAD_DIM=self.head_dim,
                    K_TOPICS=64,
                    num_warps=4,
                )
            else:
                _sgf_token_topic_and_scatter_kernel[(m, h_kv)](
                    k_pre,
                    v,
                    positions,
                    self.bridge_token_ids,
                    lut_t,
                    self.codebook,
                    self._bulk_idx_buf,
                    self._topic_sum_buf,
                    self._topic_cnt_buf,
                    self.kappa,
                    self.nu,
                    self.mass,
                    self.pos,
                    self.attn_ema,
                    self.monopoly_steps,
                    self.topic_id,
                    self.valid_mask,
                    k_pre.stride(0),
                    k_pre.stride(1),
                    k_pre.stride(2),
                    v.stride(0),
                    v.stride(1),
                    v.stride(2),
                    positions.stride(0),
                    self.bridge_token_ids.stride(0),
                    m,
                    c,
                    c,
                    k_topics,
                    0,
                    0,
                    self.config.heuristics.cosine_eps,
                    HEAD_DIM=self.head_dim,
                    num_warps=4,
                )
            _sgf_update_codebook_ema_kernel[(k_topics, h_kv)](
                self.codebook,
                self._codebook_tc,
                self._codebook_inv_norm,
                self.codebook_initialized,
                self._topic_sum_buf,
                self._topic_cnt_buf,
                k_topics,
                self.config.heuristics.topic_ema_rate,
                self.config.heuristics.cosine_eps,
                HEAD_DIM=self.head_dim,
                num_warps=4,
            )
            if m + b_max <= c:
                self._free_idx_buf[:h_kv].copy_(self._bulk_idx_buf[:h_kv, m : m + b_max])
                self._free_idx_valid = True
            else:
                self._free_idx_valid = False
            self._max_active_wells = m
            self.has_gist = True
            self.gist_version += 1
            return

        keep_mask = torch.ones((self.num_kv_heads, m), dtype=torch.bool, device=self.device)
        topics = self._assign_and_update_topics(k_pre, keep_mask)
        self.kappa[:, :m, :].copy_(k_pre.to(dtype=self.dtype))
        self.nu[:, :m, :].copy_(v.to(dtype=self.dtype))
        self.mass[:, :m].fill_(1.0)
        self.pos[:, :m].copy_(positions.to(dtype=torch.float32).unsqueeze(0))
        self.attn_ema[:, :m].zero_()
        self.monopoly_steps[:, :m].zero_()
        self.topic_id[:, :m].copy_(topics)
        self.valid_mask[:, :m].fill_(True)
        self._max_active_wells = m
        self.has_gist = True
        self.gist_version += 1

    def _merge_to_budget(self, max_merges_needed: int, active_heads: int | None = None) -> None:
        """Reduce active wells per head to <= N_wells via 2 fused mutual-NN rounds.

        Two rounds eliminate high-dimensional hubness leftovers (where 1 round on
        `C = 448, D_h = 256` merges ~50 of 64 pairs), guaranteeing `<= N_wells` active
        wells and strict mass conservation across arbitrarily long streams.
        """
        h_cfg = self.config.heuristics
        n_wells = self.config.n_wells
        cap = self.config.well_capacity
        b_max = self.config.bridge_size
        h_use = self.num_kv_heads if active_heads is None else active_heads
        slot_arange = self._slot_arange  # [1, C]
        k_step = min(max(max_merges_needed + b_max, 1), cap // 2)
        step_rank = self._step_rank_c[:, :k_step]

        n_rounds = 1 if (cap >= 256 and max_merges_needed <= b_max) else 2
        if (
            self.device.type == "cuda"
            and self.head_dim in (32, 64, 128, 256)
            and self._block_c_pow2 <= 1024
        ):
            for _ in range(n_rounds):
                compute_merge_nearest_neighbors(
                    self.kappa[:h_use],
                    self.mass[:h_use],
                    self.attn_ema[:h_use],
                    self.topic_id[:h_use],
                    self.valid_mask[:h_use],
                    h_cfg,
                    out_cost=self._nn_cost_buf[:h_use],
                    out_idx=self._nn_idx_buf[:h_use],
                )
                _sgf_select_disjoint_pairs_kernel[(h_use,)](
                    self.valid_mask,
                    self._nn_cost_buf,
                    self._nn_idx_buf,
                    self._merged_j_buf,
                    self._best_leaf_buf,
                    self._pair_i_buf,
                    self._pair_j_buf,
                    self._num_pairs_buf,
                    self._free_idx_buf,
                    cap,
                    n_wells,
                    self._max_pairs,
                    b_max,
                    BLOCK_C=self._block_c_pow2,
                    num_warps=4,
                )
                _sgf_combine_pairs_kernel[(self._max_pairs, h_use)](
                    self.kappa,
                    self.nu,
                    self.mass,
                    self.pos,
                    self.attn_ema,
                    self.topic_id,
                    self.valid_mask,
                    self._pair_i_buf,
                    self._pair_j_buf,
                    self._num_pairs_buf,
                    cap,
                    self._max_pairs,
                    h_cfg.sharpness_mass_ratio,
                    HEAD_DIM=self.head_dim,
                    num_warps=4,
                )
            self._free_idx_valid = True
            return

        for _ in range(n_rounds):
            nn_cost, nn_idx = compute_merge_nearest_neighbors(
                self.kappa,
                self.mass,
                self.attn_ema,
                self.topic_id,
                self.valid_mask,
                h_cfg,
                out_cost=self._nn_cost_buf,
                out_idx=self._nn_idx_buf,
            )
            finite_valid = self.valid_mask & torch.isfinite(nn_cost)
            nn_of_nn = nn_idx.gather(1, nn_idx)
            in_mutual = finite_valid & (nn_of_nn == slot_arange)
            is_mutual_rep = in_mutual & (slot_arange < nn_idx)

            # Also admit at most one pure leaf (in_deg == 0) per non-mutual hub target:
            # provably vertex-disjoint from all mutual pairs and all other leaf pairs,
            # preventing high-dimensional hubness from starving budget reduction.
            self._merged_j_buf.zero_()
            in_deg = self._merged_j_buf.scatter_add_(1, nn_idx, finite_valid.to(dtype=torch.int32))
            is_leaf_cand = finite_valid & (in_deg == 0) & (~in_mutual.gather(1, nn_idx))
            cost_bits = nn_cost.clamp(min=0.0).view(torch.int32).to(dtype=torch.int64)
            unique_key = torch.where(
                is_leaf_cand,
                (cost_bits << 16) | slot_arange,
                torch.full_like(nn_idx, (1 << 62)),
            )
            self._best_leaf_buf.fill_(1 << 62)
            self._best_leaf_buf.scatter_reduce_(
                1, nn_idx, unique_key, reduce="amin", include_self=True
            )
            is_best_leaf = is_leaf_cand & (unique_key == self._best_leaf_buf.gather(1, nn_idx))
            can_pair12 = is_mutual_rep | is_best_leaf

            # Sibling pure-leaf fallback: pair remaining (in_deg == 0 & ~is_best_leaf) leaves
            # grouped by shared hub target nn_idx so star hubs never starve budget compliance.
            half_c = cap // 2
            is_rem_leaf = finite_valid & (in_deg == 0) & (~is_best_leaf)
            rem_key = torch.where(
                is_rem_leaf,
                (nn_idx << 32) | cost_bits,
                torch.full_like(nn_idx, (1 << 62)),
            )
            _, rem_order = torch.sort(rem_key, dim=-1)
            sib_i = rem_order[:, 0 : 2 * half_c : 2]
            sib_j = rem_order[:, 1 : 2 * half_c : 2]
            sib_ok = is_rem_leaf.gather(1, sib_i) & is_rem_leaf.gather(1, sib_j)

            partner_idx = nn_idx.clone().scatter_(
                1, sib_i, torch.where(sib_ok, sib_j, nn_idx.gather(1, sib_i))
            )
            can_pair = can_pair12.clone().scatter_(1, sib_i, sib_ok | can_pair12.gather(1, sib_i))
            sib_cost = nn_cost.gather(1, sib_i) + nn_cost.gather(1, sib_j) + 1.0
            cand_cost = nn_cost.clone().scatter_(
                1, sib_i, torch.where(sib_ok, sib_cost, nn_cost.gather(1, sib_i))
            )

            # Sort disjoint pairs by ascending cost (direct NN pairs always precede sibling pairs)
            pair_cost = cand_cost.masked_fill(~can_pair, float("inf"))
            _, order = torch.sort(pair_cost, dim=-1)  # [H_kv, C]
            idx_i_all = order[:, :k_step]
            idx_j_all = partner_idx.gather(1, idx_i_all)

            excess = (self.valid_mask.sum(dim=-1, keepdim=True) - n_wells).clamp(min=0)
            pair_ok = can_pair.gather(1, idx_i_all)
            do_merge = (step_rank < excess) & pair_ok

            idx_i_vec = idx_i_all.unsqueeze(-1).expand(-1, -1, self.head_dim)
            idx_j_vec = idx_j_all.unsqueeze(-1).expand(-1, -1, self.head_dim)

            k_i = self.kappa.gather(1, idx_i_vec)
            v_i = self.nu.gather(1, idx_i_vec)
            m_i = self.mass.gather(1, idx_i_all)
            p_i = self.pos.gather(1, idx_i_all)
            a_i = self.attn_ema.gather(1, idx_i_all)
            t_i = self.topic_id.gather(1, idx_i_all)

            k_j = self.kappa.gather(1, idx_j_vec)
            v_j = self.nu.gather(1, idx_j_vec)
            m_j = self.mass.gather(1, idx_j_all)
            p_j = self.pos.gather(1, idx_j_all)
            a_j = self.attn_ema.gather(1, idx_j_all)
            t_j = self.topic_id.gather(1, idx_j_all)

            k_m, v_m, m_m, p_m, a_m, t_m = combine_well_pair(
                k_i,
                v_i,
                m_i,
                p_i,
                a_i,
                t_i,
                k_j,
                v_j,
                m_j,
                p_j,
                a_j,
                t_j,
                h_cfg,
            )

            do_vec = do_merge.unsqueeze(-1)
            self.kappa.scatter_(1, idx_i_vec, torch.where(do_vec, k_m, k_i))
            self.nu.scatter_(1, idx_i_vec, torch.where(do_vec, v_m, v_i))
            self.mass.scatter_(1, idx_i_all, torch.where(do_merge, m_m, m_i))
            self.pos.scatter_(1, idx_i_all, torch.where(do_merge, p_m, p_i))
            self.attn_ema.scatter_(1, idx_i_all, torch.where(do_merge, a_m, a_i))
            self.topic_id.scatter_(1, idx_i_all, torch.where(do_merge, t_m, t_i))

            self._merged_j_buf.zero_()
            self._merged_j_buf.scatter_add_(1, idx_j_all, do_merge.to(dtype=torch.int32))
            merged_j = self._merged_j_buf > 0
            self.mass.masked_fill_(merged_j, 0.0)
            self.valid_mask.masked_fill_(merged_j, False)

    def flush_bridge(self) -> None:
        """Absorb all currently buffered bridge tokens into gist wells."""
        if self.bridge_len == 0:
            return
        b = self.bridge_len
        self.absorb_tokens(
            self.bridge_k[:, :b, :],
            self.bridge_v[:, :b, :],
            self.bridge_pos[:b],
            self.bridge_token_ids[:b],
        )
        self.bridge_len = 0

    def update_monopoly(self, step_gist_attn: Tensor) -> None:
        """Update attention EMA and apply monopoly release rule in place."""
        update_attn_and_monopoly(
            self.mass,
            self.attn_ema,
            self.monopoly_steps,
            self.valid_mask,
            step_gist_attn,
            self.config.heuristics,
        )

    def get_gist_frame_positions(self) -> Tensor:
        """Return `[H_kv, C]` bounded float32 frame positions for all gist well slots."""
        return compute_gist_frame_positions(
            pos=self.pos,
            valid_mask=self.valid_mask,
            total_tokens=self.total_tokens,
            anchor_len=self.anchor_len,
            recalled_len=self.recalled_len,
            bridge_len=self.bridge_len,
            window_len=self.window_len,
            frame_span=self.config.frame_span,
        )

    def get_gist_logit_bias(self) -> Tensor:
        """Return `[H_kv, C]` additive attention logit bias (+ln(M_i) valid, -inf invalid)."""
        safe_mass = self.mass.clamp(min=1.0)
        log_mass = torch.log(safe_mass)
        mass_cap = self.config.heuristics.gist_logit_mass_cap
        if mass_cap is not None:
            active_sum = torch.where(self.valid_mask, self.mass, torch.zeros_like(self.mass)).sum(
                dim=-1, keepdim=True
            )
            log_mass = log_mass - torch.log((active_sum / mass_cap).clamp(min=1.0))
        return torch.where(self.valid_mask, log_mass, torch.full_like(log_mass, float("-inf")))
