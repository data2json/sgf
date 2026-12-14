"""vLLM V1 AttentionBackend plugin for Semantic Gravity Fields (SGF).

Provides:
- `SGFSessionPool`: Fixed-VRAM per-request pool of `SGFFieldLayer`s keyed by
  `(layer_idx, req_id)` for global full-attention layers (leaving vLLM's native
  hybrid recurrent state manager untouched for Gated DeltaNet / Mamba layers).
- `SGFAttentionImpl`: Executes bounded SGF frame RoPE + fused pure-Triton
  `sgf_triton_attention` with compact `[1, H_kv, K]` `+ln(M_i)` slot bias.
- `SGFAttentionBackend`: vLLM V1 `AttentionBackend` registration shim (optional
  `vllm` dependency; imports cleanly when `vllm` is absent).
"""

from __future__ import annotations

from typing import Any, ClassVar

import torch
from torch import Tensor

from sgf.config import SGFConfig
from sgf.field import SGFFieldLayer
from sgf.rope import _rotate_half, apply_rope_pos, invert_rope_pos
from sgf.triton_attn import sgf_triton_attention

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
except ImportError:
    _VLLMAttentionBackendEnum = None
    _vllm_register_backend = None
    _VLLMAttentionBackend = object
    _VLLMAttentionImpl = object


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
    ) -> None:
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.sgf_config = sgf_config or SGFConfig()
        self.device = torch.device(device)
        self.dtype = dtype
        self.inv_freq = inv_freq.to(device=self.device, dtype=torch.float32)
        self.rotary_dim = int(self.inv_freq.shape[0] * 2)
        # Precomputed integer-position cos/sin LUT for fast bounded-frame RoPE
        lut_len = max(4096, self.sgf_config.frame_span + self.sgf_config.max_anchor_size + 2048)
        pos_f64 = torch.arange(lut_len, device=self.device, dtype=torch.float64)
        angles = pos_f64.unsqueeze(-1) * self.inv_freq.to(dtype=torch.float64)
        emb = torch.cat((angles, angles), dim=-1)
        self.cos_lut: Tensor = torch.cos(emb).to(dtype=torch.float32)
        self.sin_lut: Tensor = torch.sin(emb).to(dtype=torch.float32)
        self.pos_arange_lut: Tensor = torch.arange(
            16384, device=self.device, dtype=torch.float32
        )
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
        self.dec_k_buf: Tensor = torch.empty(
            (16, num_kv_heads, 1280, head_dim), dtype=dtype, device=self.device
        )
        self.dec_v_buf: Tensor = torch.empty(
            (16, num_kv_heads, 1280, head_dim), dtype=dtype, device=self.device
        )
        self.dec_bias_buf: Tensor = torch.full(
            (16, num_kv_heads, 1280), float("-inf"), dtype=torch.float32, device=self.device
        )
        self._layers: dict[tuple[int, str], SGFFieldLayer] = {}
        # Cached gist RoPE + bias keyed by (layer_idx, req_id) -> (version, cached_L, k_rot, b)
        self._gist_cache: dict[tuple[int, str], tuple[int, int, Tensor, Tensor]] = {}
        # Fast contiguous identity-regime slot pool (L <= A + S, recalled == 0):
        # Maps (layer_idx, req_id) -> slot_idx in id_k_buf / id_v_buf / id_bias_buf
        id_cap = self.sgf_config.frame_span + self.sgf_config.max_anchor_size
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
    def apply_rope_inplace_int(self, buf: Tensor, start: int, length: int) -> None:
        """Apply forward RoPE in-place on `buf[..., :rotary_dim]` for `[start..start+length-1]`."""
        end = start + length
        rdim = self.rotary_dim
        if end > self.cos_lut.shape[0]:
            pos = torch.arange(start, end, device=self.device, dtype=torch.float32)
            buf.copy_(apply_rope_pos(buf, pos, self.inv_freq))
            return
        cos = self.cos_lut[start:end].unsqueeze(0)
        sin = self.sin_lut[start:end].unsqueeze(0)
        x_rot = buf[..., :rdim].float()
        buf[..., :rdim].copy_((x_rot * cos + _rotate_half(x_rot) * sin).to(dtype=buf.dtype))

    def apply_rope_int_slice(self, x: Tensor, start: int, length: int) -> Tensor:
        """Fast forward RoPE for contiguous integer positions `[start .. start + length - 1]`."""
        end = start + length
        if end > self.cos_lut.shape[0]:
            pos = torch.arange(start, end, device=self.device, dtype=torch.float32)
            return apply_rope_pos(x, pos, self.inv_freq)
        rdim = self.rotary_dim
        cos = self.cos_lut[start:end].unsqueeze(0)
        sin = self.sin_lut[start:end].unsqueeze(0)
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
        rdim = self.rotary_dim
        cos = self.cos_lut[start:end].unsqueeze(0)
        sin = self.sin_lut[start:end].unsqueeze(0)
        x_rot = x[..., :rdim].float()
        unrotated = (x_rot * cos - _rotate_half(x_rot) * sin).to(dtype=x.dtype)
        if rdim == x.shape[-1]:
            return unrotated
        return torch.cat((unrotated, x[..., rdim:]), dim=-1)

    def get_or_create(self, layer_idx: int, req_id: str) -> SGFFieldLayer:
        key = (layer_idx, req_id)
        layer = self._layers.get(key)
        if layer is None:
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
        """Reset per-slot state when a new request starts prefilling from position 0."""
        key = (layer_idx, req_id)
        self._layers.pop(key, None)
        self._gist_cache.pop(key, None)
        if key in self.id_slot_map:
            self.id_slot_len[key] = 0
            self.id_bias_buf[self.id_slot_map[key]].fill_(float("-inf"))
    def release_request(self, req_id: str) -> None:
        """Free all `SGFFieldLayer` slots owned by a finished request."""
        to_del = [k for k in self._layers if k[1] == req_id]
        for k in to_del:
            del self._layers[k]
            self._gist_cache.pop(k, None)
        id_del = [k for k in self.id_slot_map if k[1] == req_id]
        for k in id_del:
            del self.id_slot_map[k]
            self.id_slot_len.pop(k, None)

    def total_resident_bytes(self) -> int:
        return sum(layer.resident_bytes() for layer in self._layers.values())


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
            rotary_dim = max(32, head_size // 4)
            inv_freq = (
                1.0
                / (
                    10_000_000.0
                    ** (torch.arange(0, rotary_dim, 2, dtype=torch.float64) / rotary_dim)
                )
            ).to(dtype=torch.float32)
            self.pool = SGFSessionPool(
                num_kv_heads=num_kv_heads,
                head_dim=head_size,
                inv_freq=inv_freq,
                device="cuda" if torch.cuda.is_available() else "cpu",
                dtype=torch.bfloat16,
            )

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
                        k_dst[:, tail_off + r : tail_off + r + b, :].copy_(
                            layer.bridge_k[:, :b, :]
                        )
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

    def _ingest_single_layer(
        self,
        layer: SGFFieldLayer,
        k_cur: Tensor,
        v_cur: Tensor,
    ) -> None:
        """Ingest `k_cur, v_cur` (`[H_kv, Q, D_h]`) into `window -> bridge -> gist`."""
        q_len = k_cur.shape[1]
        w_max = self.pool.sgf_config.window_size
        b_max = self.pool.sgf_config.bridge_size

        # Bulk prefill fast path for empty layer with q_len > w_max:
        # De-rotate once, absorb [0 : q_len - w_max] directly into gist, copy tail into window.
        if layer.total_tokens == 0 and q_len > w_max:
            t_end = q_len
            true_pos = (
                self.pool.pos_arange_lut[:t_end]
                if t_end <= self.pool.pos_arange_lut.shape[0]
                else torch.arange(0, t_end, device=self.pool.device, dtype=torch.float32)
            )
            k_all_pre = self.pool.invert_rope_int_slice(k_cur, 0, q_len)
            n_gist = q_len - w_max
            n_init = min(n_gist, self.pool.sgf_config.n_wells)
            layer.bulk_init_wells(
                k_all_pre[:, :n_init, :],
                v_cur[:, :n_init, :],
                true_pos[:n_init],
            )
            cur = n_init
            while cur < n_gist:
                end = min(cur + b_max, n_gist)
                layer.absorb_tokens(
                    k_all_pre[:, cur:end, :],
                    v_cur[:, cur:end, :],
                    true_pos[cur:end],
                )
                cur = end
            layer.window_k[:, :w_max, :].copy_(k_all_pre[:, n_gist:q_len, :])
            layer.window_v[:, :w_max, :].copy_(v_cur[:, n_gist:q_len, :])
            layer.window_pos[:w_max].copy_(true_pos[n_gist:q_len])
            layer.window_len = w_max
            layer.window_head = 0
            layer.tail_is_post_rope = False
            layer.total_tokens = q_len
            return

        if layer.tail_is_post_rope:
            k_store = k_cur
        else:
            q_start = min(layer.total_tokens + layer.recalled_len, self.pool.sgf_config.frame_span)
            k_store = self.pool.invert_rope_int_slice(k_cur, q_start, q_len)

        t_end = layer.total_tokens + q_len
        if t_end <= self.pool.pos_arange_lut.shape[0]:
            true_pos = self.pool.pos_arange_lut[layer.total_tokens : t_end]
        else:
            true_pos = torch.arange(
                layer.total_tokens, t_end, device=self.pool.device, dtype=torch.float32
            )

        cursor = 0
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
                    layer.window_pos[head : head + shift].copy_(
                        true_pos[cursor : cursor + shift]
                    )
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
                    layer.bridge_pos[layer.bridge_len + p1 : b_end].copy_(
                        layer.window_pos[:p2]
                    )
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
        layer = self.pool.get_or_create(self.layer_idx, req_id)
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
        # Fast contiguous identity-regime path while L <= A + S and not yet promoted to field
        if key_id not in self.pool._layers:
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
            layer = self.pool.get_or_create(self.layer_idx, req_id)

        q_b = query.transpose(0, 1).unsqueeze(0)  # [1, H_q, Q, D_h]
        k_cur = key.transpose(0, 1)  # [H_kv, Q, D_h]
        v_cur = value.transpose(0, 1)

        k_all, v_all, slot_bias = self._assemble_kv_and_bias(req_id, layer, k_cur, v_cur)
        out_b = sgf_triton_attention(q_b, k_all, v_all, slot_bias, sm_scale=self.scale)
        self._ingest_single_layer(layer, k_cur, v_cur)
        return out_b[0].transpose(0, 1)  # [Q, H_q, D_h]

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
        if attn_metadata is None:
            # vLLM dummy/warmup pass before metadata is attached
            if output is not None:
                output.zero_()
                return output
            return torch.zeros_like(query)

        if hasattr(attn_metadata, "req_ids") and hasattr(attn_metadata, "query_lens"):
            req_ids: list[str] = attn_metadata.req_ids
            query_lens: list[int] = attn_metadata.query_lens
        elif hasattr(attn_metadata, "query_start_loc"):
            # Standard vLLM V1 TritonAttentionMetadata: single-sync tolist()
            loc_list: list[int] = attn_metadata.query_start_loc.tolist()
            n_reqs = len(loc_list) - 1
            query_lens = [loc_list[i + 1] - loc_list[i] for i in range(n_reqs)]
            # Prefer stable physical block-0 ID so mixed-length continuous batching
            # never aliases requests when batch indices shift.
            bt = getattr(attn_metadata, "block_table", None)
            if bt is not None and bt.ndim == 2 and bt.shape[0] >= n_reqs and bt.shape[1] >= 1:
                blk0: list[int] = bt[:n_reqs, 0].tolist()
                req_ids = [f"vllm_blk_{b0}" for b0 in blk0]
            else:
                req_ids = [f"vllm_slot_{i}" for i in range(n_reqs)]
            if hasattr(attn_metadata, "seq_lens") and attn_metadata.seq_lens is not None:
                seq_lens_list: list[int] = attn_metadata.seq_lens.tolist()
                for i, (rid, ql) in enumerate(zip(req_ids, query_lens, strict=True)):
                    if i < len(seq_lens_list) and ql > 0 and seq_lens_list[i] == ql:
                        self.pool.reset_slot(self.layer_idx, rid)
        else:
            req_ids = ["default"]
            query_lens = [int(query.shape[0])]

        out_buf = output if output is not None else torch.empty_like(query)

        # Fast batched Triton decode when all active requests in the batch have q_len == 1
        active_reqs = [(rid, ql) for rid, ql in zip(req_ids, query_lens, strict=True) if ql > 0]
        if len(active_reqs) > 1 and all(ql == 1 for _, ql in active_reqs):
            bsz = len(active_reqs)
            # Ultra-fast zero-copy batched identity-regime path (all reqs in id_slot_map)
            keys = [(self.layer_idx, rid) for rid, _ in active_reqs]
            if bsz <= self.pool.max_id_slots and all(
                (k not in self.pool._layers)
                and (self.pool.id_slot_len.get(k, 0) + 1 <= self.pool.id_cap)
                for k in keys
            ):
                raw_slots = [self.pool.get_id_slot(self.layer_idx, rid) for rid, _ in active_reqs]
                if all(s is not None for s in raw_slots):
                    slots = [int(s) for s in raw_slots if s is not None]
                    lens = [self.pool.id_slot_len[k] for k in keys]
                    # Fast vectorized path when slots are contiguous [0..bsz-1] and equal length
                    if slots == list(range(bsz)) and len(set(lens)) == 1:
                        t = lens[0]
                        new_t = t + 1
                        self.pool.id_k_buf[:bsz, :, t, :].copy_(key[:bsz])
                        self.pool.id_v_buf[:bsz, :, t, :].copy_(value[:bsz])
                        self.pool.id_bias_buf[:bsz, :, t].zero_()
                        for k in keys:
                            self.pool.id_slot_len[k] = new_t
                        q_batch = query[:bsz].unsqueeze(2)  # [B, H_q, 1, D_h]
                        out_batch = sgf_triton_attention(
                            q_batch,
                            self.pool.id_k_buf[:bsz, :, :new_t, :],
                            self.pool.id_v_buf[:bsz, :, :new_t, :],
                            self.pool.id_bias_buf[:bsz, :, :new_t],
                            sm_scale=self.scale,
                        )
                        out_buf[:bsz].copy_(out_batch[:, :, 0, :])
                        return out_buf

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
            if bsz > self.pool.dec_k_buf.shape[0] or max_k > self.pool.dec_k_buf.shape[2]:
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

            dec_k = self.pool.dec_k_buf[:bsz, :, :max_k, :]
            dec_v = self.pool.dec_v_buf[:bsz, :, :max_k, :]
            dec_b = self.pool.dec_bias_buf[:bsz, :, :max_k]

            for i, ((rid, _), ly, k_len) in enumerate(
                zip(active_reqs, layers, k_lens, strict=True)
            ):
                k_cur = key[i : i + 1].transpose(0, 1)  # [H_kv, 1, D_h]
                v_cur = value[i : i + 1].transpose(0, 1)
                self._fill_kv_and_bias_into(
                    rid, ly, k_cur, v_cur, dec_k[i], dec_v[i], dec_b[i]
                )
                if k_len < max_k:
                    dec_b[i, :, k_len:max_k].fill_(float("-inf"))

            q_batch = query[:bsz].unsqueeze(2)  # [B, H_q, 1, D_h]
            out_batch = sgf_triton_attention(q_batch, dec_k, dec_v, dec_b, sm_scale=self.scale)
            out_buf[:bsz].copy_(out_batch[:, :, 0, :])

            for i, ly in enumerate(layers):
                self._ingest_single_layer(
                    ly, key[i : i + 1].transpose(0, 1), value[i : i + 1].transpose(0, 1)
                )
            return out_buf

        offset = 0
        for req_id, q_len in zip(req_ids, query_lens, strict=True):
            if q_len <= 0:
                continue
            q_slice = query[offset : offset + q_len]
            k_slice = key[offset : offset + q_len]
            v_slice = value[offset : offset + q_len]
            out_buf[offset : offset + q_len].copy_(
                self.forward_single_request(req_id, q_slice, k_slice, v_slice)
            )
            offset += q_len

        return out_buf


class SGFAttentionBackend(_VLLMAttentionBackend):  # type: ignore[misc]
    """vLLM V1 AttentionBackend descriptor for Semantic Gravity Fields."""

    forward_includes_kv_cache_update: bool = True
    supported_dtypes: ClassVar[list[torch.dtype]] = [
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ]

    @staticmethod
    def get_name() -> str:
        return "CUSTOM"

    @staticmethod
    def get_impl_cls() -> type[SGFAttentionImpl]:
        return SGFAttentionImpl

    @staticmethod
    def get_supported_head_sizes() -> list[int]:
        return [64, 128, 256]


def register_sgf_vllm_backend() -> None:
    """vLLM general_plugins entrypoint registering `SGFAttentionBackend` as `CUSTOM`."""
    if _vllm_register_backend is not None and _VLLMAttentionBackendEnum is not None:
        _vllm_register_backend(
            _VLLMAttentionBackendEnum.CUSTOM, "sgf.vllm_backend.SGFAttentionBackend"
        )
