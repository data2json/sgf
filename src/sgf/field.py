"""Pre-allocated resident GPU field layer, sink filter, disjoint batch merge, and frame mapper.

Implements SPEC Sec. 3.2–3.4 with zero host-device synchronizations in hot loops.
"""

from __future__ import annotations

import torch
from torch import Tensor

from sgf.config import SGFConfig
from sgf.heuristics import (
    combine_well_pair,
    compute_pairwise_merge_cost,
    update_attn_and_monopoly,
)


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

        # Tiny 1D index constants for zero-alloc merge
        self._slot_arange: Tensor = torch.arange(c, device=device).unsqueeze(0)
        self._head_arange: Tensor = torch.arange(h, device=device)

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
        free_order = (~self.valid_mask).to(dtype=torch.int32).argsort(
            dim=-1, descending=True, stable=True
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
        """Reduce active wells per head to <= N_wells via vectorized mutual-NN rounds."""
        h_cfg = self.config.heuristics
        n_wells = self.config.n_wells
        h_kv = self.num_kv_heads
        cap = self.config.well_capacity
        slot_arange = self._slot_arange  # [1, C]

        # On large capacities (C >= 256), 1 mutual-NN round finds ~C/3 (~149) disjoint pairs,
        # >2x bridge_size=64; smaller capacities use 2 rounds for guaranteed budget compliance.
        n_rounds = 1 if (cap >= 256 and max_merges_needed <= cap // 6) else 2
        for _ in range(n_rounds):
            cost_upper = compute_pairwise_merge_cost(
                self.kappa,
                self.mass,
                self.attn_ema,
                self.topic_id,
                self.valid_mask,
                h_cfg,
            )  # [H_kv, C, C] upper-triangular (+inf on diag & lower)
            cost_sym = torch.minimum(cost_upper, cost_upper.transpose(-1, -2))

            nn_cost, nn_idx = cost_sym.min(dim=-1)  # [H_kv, C]
            nn_of_nn = nn_idx.gather(1, nn_idx)
            is_mutual = (
                self.valid_mask
                & (nn_of_nn == slot_arange)
                & (slot_arange < nn_idx)
                & torch.isfinite(nn_cost)
            )  # [H_kv, C]

            # Sort mutual pairs by ascending cost so lowest-cost pairs come first
            pair_cost = nn_cost.masked_fill(~is_mutual, float("inf"))
            _, order = torch.sort(pair_cost, dim=-1)  # [H_kv, C]
            k_step = min(max_merges_needed, cap // 2)
            idx_i_all = order[:, :k_step]
            idx_j_all = nn_idx.gather(1, idx_i_all)

            excess = (self.valid_mask.sum(dim=-1, keepdim=True) - n_wells).clamp(min=0)
            step_rank = torch.arange(k_step, device=self.device).unsqueeze(0)
            pair_ok = is_mutual.gather(1, idx_i_all)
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
                k_i, v_i, m_i, p_i, a_i, t_i,
                k_j, v_j, m_j, p_j, a_j, t_j,
                h_cfg,
            )

            do_vec = do_merge.unsqueeze(-1)
            self.kappa.scatter_(1, idx_i_vec, torch.where(do_vec, k_m, k_i))
            self.nu.scatter_(1, idx_i_vec, torch.where(do_vec, v_m, v_i))
            self.mass.scatter_(1, idx_i_all, torch.where(do_merge, m_m, m_i))
            self.pos.scatter_(1, idx_i_all, torch.where(do_merge, p_m, p_i))
            self.attn_ema.scatter_(1, idx_i_all, torch.where(do_merge, a_m, a_i))
            self.topic_id.scatter_(1, idx_i_all, torch.where(do_merge, t_m, t_i))

            merged_j = (
                torch.zeros((h_kv, cap), dtype=torch.int32, device=self.device)
                .scatter_add_(1, idx_j_all, do_merge.to(dtype=torch.int32))
                > 0
            )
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
