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


@triton.jit  # type: ignore[untyped-decorator]
def _sgf_absorb_scatter_kernel(  # type: ignore[no-untyped-def]
    K_in_ptr,
    V_in_ptr,
    Pos_in_ptr,
    TokenIds_ptr,
    SinkLut_ptr,
    Codebook_ptr,
    CbInit_ptr,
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
    vocab_size,
    use_sink_filter,
    cosine_eps,
    eta,
    HEAD_DIM: tl.constexpr,
    K_TOPICS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
) -> None:
    pid_h = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    mask_m = offs_m < m

    if use_sink_filter != 0:
        tids = tl.load(TokenIds_ptr + offs_m * stride_tid, mask=mask_m, other=-1).to(tl.int64)
        valid_tid = mask_m & (tids >= 0) & (tids < vocab_size)
        safe_tid = tl.where(valid_tid, tids, 0)
        is_sink = tl.load(SinkLut_ptr + safe_tid, mask=valid_tid, other=False).to(tl.int1)
        keep_m = mask_m & (~is_sink)
    else:
        keep_m = mask_m

    k_in = tl.load(
        K_in_ptr + pid_h * stride_kih + offs_m[:, None] * stride_kim + offs_d[None, :] * stride_kid,
        mask=mask_m[:, None],
        other=0.0,
    ).to(tl.float32)
    v_in = tl.load(
        V_in_ptr + pid_h * stride_vih + offs_m[:, None] * stride_vim + offs_d[None, :] * stride_vid,
        mask=mask_m[:, None],
        other=0.0,
    )
    pos_in = tl.load(Pos_in_ptr + offs_m * stride_pim, mask=mask_m, other=0.0).to(tl.float32)

    k_norm = k_in / (tl.sqrt(tl.sum(k_in * k_in, axis=1))[:, None] + cosine_eps)

    best_sim = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    best_topic = tl.zeros((BLOCK_M,), dtype=tl.int32)
    cb_h_base = Codebook_ptr + pid_h * K_TOPICS * HEAD_DIM

    for t in tl.static_range(0, K_TOPICS):
        cb_t = tl.load(cb_h_base + t * HEAD_DIM + offs_d).to(tl.float32)
        cb_t_norm = cb_t / (tl.sqrt(tl.sum(cb_t * cb_t, axis=0)) + cosine_eps)
        sim_t = tl.sum(k_norm * cb_t_norm[None, :], axis=1)
        better = sim_t > best_sim
        best_sim = tl.where(better, sim_t, best_sim)
        best_topic = tl.where(better, t, best_topic)

    for t in tl.static_range(0, K_TOPICS):
        win_mask = keep_m & (best_topic == t)
        cnt = tl.sum(win_mask.to(tl.float32), axis=0)
        sum_t = tl.sum(tl.where(win_mask[:, None], k_in, 0.0), axis=0)
        mean_t = sum_t / tl.maximum(cnt, 1.0)
        init_ptr = CbInit_ptr + pid_h * K_TOPICS + t
        is_init = tl.load(init_ptr).to(tl.int1)
        cb_old = tl.load(cb_h_base + t * HEAD_DIM + offs_d).to(tl.float32)
        cb_new = tl.where(is_init, (1.0 - eta) * cb_old + eta * mean_t, mean_t)
        has_upd = cnt > 0.0
        tl.store(cb_h_base + t * HEAD_DIM + offs_d, cb_new, mask=has_upd)
        tl.store(init_ptr, True, mask=has_upd)

    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < cap
    s_base = pid_h * cap
    valid_c = tl.load(Valid_ptr + s_base + offs_c, mask=mask_c, other=True).to(tl.int1)
    is_free = mask_c & (~valid_c)
    free_int = is_free.to(tl.int32)
    free_rank = tl.cumsum(free_int, axis=0) - free_int

    match = is_free[None, :] & (free_rank[None, :] == offs_m[:, None])
    dest_idx = tl.min(tl.where(match, offs_c[None, :], cap), axis=1)
    can_store = mask_m & (dest_idx < cap)

    s_dst = s_base + dest_idx
    tl.store(
        Kappa_ptr + s_dst[:, None] * HEAD_DIM + offs_d[None, :],
        k_in.to(Kappa_ptr.dtype.element_ty),
        mask=can_store[:, None],
    )
    tl.store(
        Nu_ptr + s_dst[:, None] * HEAD_DIM + offs_d[None, :],
        v_in.to(Nu_ptr.dtype.element_ty),
        mask=can_store[:, None],
    )
    tl.store(Mass_ptr + s_dst, tl.where(keep_m, 1.0, 0.0), mask=can_store)
    tl.store(Pos_ptr + s_dst, pos_in, mask=can_store)
    tl.store(Attn_ptr + s_dst, 0.0, mask=can_store)
    tl.store(Mono_ptr + s_dst, 0, mask=can_store)
    tl.store(Topic_ptr + s_dst, best_topic.to(tl.int16), mask=can_store)
    tl.store(Valid_ptr + s_dst, keep_m, mask=can_store)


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

    _, cap = pos.shape
    device = pos.device

    t_tail = recalled_len + bridge_len + window_len
    g_far = float(anchor_len)
    g_near = float(anchor_len + frame_span - t_tail - 1)
    wb = float(window_len + bridge_len)
    l_f = float(total_tokens)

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
        self._slot_arange: Tensor = torch.arange(c, device=device).unsqueeze(0)
        self._head_arange: Tensor = torch.arange(h, device=device)
        self._step_rank_c: Tensor = torch.arange(c, device=device).unsqueeze(0)
        self._nn_cost_buf: Tensor = torch.empty((h, c), dtype=torch.float32, device=device)
        self._nn_idx_buf: Tensor = torch.empty((h, c), dtype=torch.int64, device=device)
        self._merged_j_buf: Tensor = torch.zeros((h, c), dtype=torch.int32, device=device)
        self._best_leaf_buf: Tensor = torch.empty((h, c), dtype=torch.int64, device=device)

        warm_b_m = triton.next_power_of_2(max(b_max, 16))
        warm_b_c = triton.next_power_of_2(max(c, 16))
        warm_key = (d, warm_b_m, warm_b_c, dtype)
        if (
            device.type == "cuda"
            and d in (32, 64, 128, 256)
            and warm_b_m <= 64
            and warm_b_c <= 512
            and k_topics <= 32
            and warm_key not in _WARMED_MERGE_KERNELS
        ):
            _WARMED_MERGE_KERNELS.add(warm_key)
            _sgf_absorb_scatter_kernel[(h,)](
                self.bridge_k,
                self.bridge_v,
                self.bridge_pos,
                self.bridge_token_ids,
                self.sink_token_lut if self.sink_token_lut is not None else self.valid_mask,
                self.codebook,
                self.codebook_initialized,
                self.kappa,
                self.nu,
                self.mass,
                self.pos,
                self.attn_ema,
                self.monopoly_steps,
                self.topic_id,
                self.valid_mask,
                self.bridge_k.stride(0),
                self.bridge_k.stride(1),
                self.bridge_k.stride(2),
                self.bridge_v.stride(0),
                self.bridge_v.stride(1),
                self.bridge_v.stride(2),
                self.bridge_pos.stride(0),
                self.bridge_token_ids.stride(0),
                0,
                c,
                int(self.sink_token_lut.shape[0]) if self.sink_token_lut is not None else 0,
                0,
                config.heuristics.cosine_eps,
                config.heuristics.topic_ema_rate,
                HEAD_DIM=d,
                K_TOPICS=k_topics,
                BLOCK_M=warm_b_m,
                BLOCK_C=warm_b_c,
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
            update_attn_and_monopoly(
                self.mass,
                self.attn_ema,
                self.monopoly_steps,
                self.valid_mask,
                self._nn_cost_buf,
                config.heuristics,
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

    def reset(self) -> None:
        """Reset all logical state in-place so pre-allocated GPU buffers can be recycled."""
        self.mass.zero_()
        self.attn_ema.zero_()
        self.monopoly_steps.zero_()
        self.valid_mask.fill_(False)
        self.codebook_initialized.fill_(False)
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
        self.codebook_initialized.logical_or_(has_update.squeeze(-1))

        return best_topic.to(dtype=torch.int16)

    def absorb_tokens(
        self,
        k_pre: Tensor,
        v: Tensor,
        positions: Tensor,
        token_ids: Tensor | None = None,
    ) -> None:
        """Absorb a batch of tokens (length m <= B) into gist wells and merge to N_wells.

        Zero host-device synchronizations.

        Args:
            k_pre: `[H_kv, m, D_h]` pre-RoPE keys.
            v: `[H_kv, m, D_h]` values.
            positions: `[m]` fp32 true token positions.
            token_ids: Optional `[m]` int64 token IDs for sink filtering.
        """
        m = k_pre.shape[1]
        if m == 0:
            return
        if m > self.config.bridge_size:
            raise ValueError(
                f"absorb_tokens batch size {m} exceeds bridge_size {self.config.bridge_size}"
            )

        h_kv = self.num_kv_heads
        c = self.config.well_capacity
        k_topics = self.config.heuristics.num_topics
        block_m = triton.next_power_of_2(max(self.config.bridge_size, 16))
        block_c = triton.next_power_of_2(max(c, 16))

        if (
            self.device.type == "cuda"
            and self.head_dim in (32, 64, 128, 256)
            and m <= block_m <= 64
            and block_c <= 512
            and k_topics <= 32
        ):
            use_sink = int(
                self.config.enable_sink_filter
                and self.sink_token_lut is not None
                and token_ids is not None
            )
            tid_t = token_ids if token_ids is not None else self.bridge_token_ids
            lut_t = self.sink_token_lut if self.sink_token_lut is not None else self.valid_mask
            vocab_sz = int(self.sink_token_lut.shape[0]) if self.sink_token_lut is not None else 0
            _sgf_absorb_scatter_kernel[(h_kv,)](
                k_pre,
                v,
                positions,
                tid_t,
                lut_t,
                self.codebook,
                self.codebook_initialized,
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
                vocab_sz,
                use_sink,
                self.config.heuristics.cosine_eps,
                self.config.heuristics.topic_ema_rate,
                HEAD_DIM=self.head_dim,
                K_TOPICS=k_topics,
                BLOCK_M=block_m,
                BLOCK_C=block_c,
                num_warps=4,
            )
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
            self._merge_to_budget(max_merges_needed=excess_upper)
            self._max_active_wells = self.config.n_wells
        self.has_gist = True
        self.gist_version += 1

    def bulk_init_wells(self, k_pre: Tensor, v: Tensor, positions: Tensor) -> None:
        """One-shot direct initialization of up to N_wells into an empty layer (zero merge)."""
        m = int(k_pre.shape[1])
        if m == 0:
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

    def _merge_to_budget(self, max_merges_needed: int) -> None:
        """Reduce active wells per head to <= N_wells via 2 fused mutual-NN rounds.

        Two rounds eliminate high-dimensional hubness leftovers (where 1 round on
        `C = 448, D_h = 256` merges ~50 of 64 pairs), guaranteeing `<= N_wells` active
        wells and strict mass conservation across arbitrarily long streams.
        """
        h_cfg = self.config.heuristics
        n_wells = self.config.n_wells
        cap = self.config.well_capacity
        slot_arange = self._slot_arange  # [1, C]
        k_step = min(max(max_merges_needed + self.config.bridge_size, 1), cap // 2)
        step_rank = self._step_rank_c[:, :k_step]

        n_rounds = 1 if (cap >= 256 and max_merges_needed <= self.config.bridge_size) else 2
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
        return torch.where(self.valid_mask, log_mass, torch.full_like(log_mass, float("-inf")))
