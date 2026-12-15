"""SGFCache: transformers Cache interface targeting global full-attention layers.

Implements SPEC Sec. 2.2, 3.1–3.4:
- Wraps only unbounded global full-attention layers with pre-allocated `SGFFieldLayer`s.
- Delegates Gated DeltaNet / linear-attention / sliding-window layers untouched to
  native `DynamicCache` fixed-size state buffers.
- Injects bounded frame RoPE positions and additive `+ln(M_i)` gist logit biases via
  lightweight `forward_pre_hook`s on global attention modules.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.hooks import RemovableHandle
from transformers.cache_utils import DynamicCache
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from sgf.config import SGFConfig
from sgf.field import SGFFieldLayer
from sgf.rope import apply_rope_pos, invert_rope_pos
from sgf.triton_attn import sgf_triton_attention

_SGF_TRITON_ATTN_NAME = "sgf_triton"
_SGF_TRITON_REGISTERED = False


def _ensure_sgf_triton_registered() -> None:
    """Register `sgf_triton` in Hugging Face `ALL_ATTENTION_FUNCTIONS` once."""
    global _SGF_TRITON_REGISTERED
    if _SGF_TRITON_REGISTERED:
        return

    def _sgf_hf_attention_forward(
        module: nn.Module,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attention_mask: Tensor | None,
        dropout: float = 0.0,
        scaling: float | None = None,
        **kwargs: Any,
    ) -> tuple[Tensor, None]:
        sgf_cache: SGFCache | None = getattr(module, "_sgf_attached_cache", None)
        layer_idx: int = int(getattr(module, "layer_idx", -1))
        if sgf_cache is not None:
            slot_bias = sgf_cache._active_slot_bias.pop(layer_idx, None)
            if slot_bias is not None:
                out = sgf_triton_attention(query, key, value, slot_bias, sm_scale=scaling)
                return out.transpose(1, 2).contiguous(), None
        return sdpa_attention_forward(
            module,
            query,
            key,
            value,
            attention_mask,
            dropout=dropout,
            scaling=scaling,
            **kwargs,
        )

    ALL_ATTENTION_FUNCTIONS.register(_SGF_TRITON_ATTN_NAME, _sgf_hf_attention_forward)
    _SGF_TRITON_REGISTERED = True


def _resolve_text_config(model_config: Any) -> Any:
    """Return `text_config` for multimodal-wrapped configs (e.g. Qwen3.5), else config itself."""
    return getattr(model_config, "text_config", model_config)


def get_global_layer_indices(model_config: Any) -> list[int]:
    """Identify indices of unbounded global full-attention layers in a model config."""
    tc = _resolve_text_config(model_config)
    num_layers: int = int(tc.num_hidden_layers)
    layer_types: list[str] | None = getattr(tc, "layer_types", None)
    if layer_types is None:
        return list(range(num_layers))
    return [idx for idx, ltype in enumerate(layer_types) if ltype == "full_attention"]


def _build_default_inv_freq(text_config: Any, device: torch.device) -> Tensor:
    """Compute rotary inverse frequencies from a Hugging Face text config."""
    head_dim: int = int(
        getattr(text_config, "head_dim", text_config.hidden_size // text_config.num_attention_heads)
    )
    rope_params: dict[str, Any] = getattr(text_config, "rope_parameters", None) or {}
    partial_factor: float = float(
        rope_params.get(
            "partial_rotary_factor",
            getattr(text_config, "partial_rotary_factor", 1.0),
        )
    )
    rope_theta: float = float(
        rope_params.get("rope_theta", getattr(text_config, "rope_theta", 10000.0))
    )
    rotary_dim = int(head_dim * partial_factor)
    idx = torch.arange(0, rotary_dim, 2, dtype=torch.float64, device=device)
    return (1.0 / (rope_theta ** (idx / rotary_dim))).to(dtype=torch.float32)


class SGFCache(DynamicCache):
    """Fixed-VRAM Semantic Gravity Fields cache compatible with Hugging Face `transformers`.

    Subclasses `DynamicCache` so hybrid models like `Qwen/Qwen3.5-0.8B` retain native
    fixed-size Gated DeltaNet recurrent/conv states on `linear_attention` layers while
    global `full_attention` layers are bounded by `SGFFieldLayer`.
    """

    def __init__(
        self,
        model_config: Any,
        sgf_config: SGFConfig | None = None,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        sink_token_lut: Tensor | None = None,
        anchor_target: int = 0,
    ) -> None:
        tc = _resolve_text_config(model_config)
        super().__init__(config=tc)

        self.text_config = tc
        self.sgf_config = sgf_config or SGFConfig()
        self.device = torch.device(device)
        self.dtype = dtype
        self.anchor_target = min(anchor_target, self.sgf_config.max_anchor_size)

        self.num_attention_heads: int = int(tc.num_attention_heads)
        self.num_kv_heads: int = int(tc.num_key_value_heads)
        self.num_kv_groups: int = self.num_attention_heads // self.num_kv_heads
        self.head_dim: int = int(getattr(tc, "head_dim", tc.hidden_size // tc.num_attention_heads))

        self.global_layer_indices: list[int] = get_global_layer_indices(model_config)
        self._last_global_layer: int = (
            self.global_layer_indices[-1] if self.global_layer_indices else -1
        )

        self.inv_freq: Tensor = _build_default_inv_freq(tc, self.device)
        self.total_tokens: int = 0
        self.recalled_len: int = 0
        self._pending_token_ids: Tensor | None = None
        self._last_q_probe: dict[int, Tensor] = {}
        self._last_mask_row: dict[int, Tensor] = {}
        self._active_slot_bias: dict[int, Tensor] = {}
        self._hook_handles: list[RemovableHandle] = []
        self._hooked_modules: list[nn.Module] = []
        self._prev_attn_impl: str | None = None
        self._use_triton_attn: bool = self.device.type == "cuda" and self.head_dim in (
            64,
            128,
            256,
        )
        slot_cap = (
            self.sgf_config.max_anchor_size
            + self.sgf_config.well_capacity
            + self.sgf_config.recalled_max
            + self.sgf_config.bridge_size
            + self.sgf_config.window_size
            + 4096
        )
        self._slot_bias_bufs: dict[int, Tensor] = (
            {
                idx: torch.zeros(
                    (1, self.num_kv_heads, slot_cap), dtype=torch.float32, device=self.device
                )
                for idx in self.global_layer_indices
            }
            if self._use_triton_attn
            else {}
        )

        self.field_layers: dict[int, SGFFieldLayer] = {
            idx: SGFFieldLayer(
                num_kv_heads=self.num_kv_heads,
                head_dim=self.head_dim,
                config=self.sgf_config,
                device=self.device,
                dtype=self.dtype,
                sink_token_lut=sink_token_lut,
            )
            for idx in self.global_layer_indices
        }

    def set_pending_token_ids(self, token_ids: Tensor | None) -> None:
        """Provide the current step's 1D token IDs for sink filtering during absorption."""
        self._pending_token_ids = token_ids

    def clear_recalled_pool(self) -> None:
        """Clear the turn-ephemeral `[recalled pool]` across all global layers."""
        self.recalled_len = 0
        for layer in self.field_layers.values():
            layer.recalled_len = 0

    def set_recalled_pool(self, rehydrated_kv: dict[int, tuple[Tensor, Tensor]]) -> None:
        """Load pre-RoPE `(k_pre, v)` blocks into `[recalled pool]` per global layer.

        Args:
            rehydrated_kv: Mapping `layer_idx -> (k_pre, v)` each of shape `[H_kv, R_cur, D_h]`.
        """
        r_max = self.sgf_config.recalled_max
        self.clear_recalled_pool()
        if r_max == 0:
            return
        max_r = 0
        for layer_idx, (k_pre, v) in rehydrated_kv.items():
            layer = self.field_layers.get(layer_idx)
            if layer is None:
                continue
            r_len = min(int(k_pre.shape[1]), r_max)
            if r_len <= 0:
                continue
            layer.recalled_k[:, :r_len, :].copy_(
                k_pre[:, :r_len, :].to(device=self.device, dtype=self.dtype)
            )
            layer.recalled_v[:, :r_len, :].copy_(
                v[:, :r_len, :].to(device=self.device, dtype=self.dtype)
            )
            layer.recalled_len = r_len
            max_r = max(max_r, r_len)
        self.recalled_len = max_r

    def resident_bytes(self) -> int:
        """Total pre-allocated resident field bytes across all global layers."""
        return sum(layer.resident_bytes() for layer in self.field_layers.values())

    def get_seq_length(self, layer_idx: int = 0) -> int:
        """Return bounded query start position for `position_ids` generation (SPEC Sec. 3.4)."""
        cap = self.anchor_target + self.sgf_config.frame_span
        return min(self.total_tokens + self.recalled_len, cap)

    def _build_read_kv(
        self,
        layer: SGFFieldLayer,
        key_cur_post: Tensor,
        val_cur: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Assemble `[anchor, gist, recalled, bridge, window, current]` with bounded RoPE."""
        k_parts: list[Tensor] = []
        v_parts: list[Tensor] = []

        a = layer.anchor_len
        r = layer.recalled_len
        b = layer.bridge_len
        w = layer.window_len
        s = self.sgf_config.frame_span
        bounded = (self.total_tokens + r) > (a + s)
        t_tail = r + b + w
        tail_start = float(a + s - t_tail)

        # 1. Anchor: integer positions [0 .. A-1]
        if a > 0:
            a_pos = torch.arange(a, device=self.device, dtype=torch.float32)
            k_parts.append(apply_rope_pos(layer.anchor_k[:, :a, :], a_pos, self.inv_freq))
            v_parts.append(layer.anchor_v[:, :a, :])

        # 2. Gist wells: always include all C slots (invalid slots masked with -inf in bias)
        gist_pos = layer.get_gist_frame_positions()  # [H_kv, C]
        k_parts.append(apply_rope_pos(layer.kappa, gist_pos, self.inv_freq))
        v_parts.append(layer.nu)

        # 3. Recalled pool (always positioned immediately behind bridge)
        if r > 0:
            r_start = tail_start if bounded else float(max(a, self.total_tokens - b - w))
            r_pos = torch.arange(r, device=self.device, dtype=torch.float32) + r_start
            k_parts.append(apply_rope_pos(layer.recalled_k[:, :r, :], r_pos, self.inv_freq))
            v_parts.append(layer.recalled_v[:, :r, :])

        # 4. Bridge
        if b > 0:
            if bounded:
                b_pos = torch.arange(b, device=self.device, dtype=torch.float32) + (tail_start + r)
            else:
                b_pos = layer.bridge_pos[:b] + float(r)
            k_parts.append(apply_rope_pos(layer.bridge_k[:, :b, :], b_pos, self.inv_freq))
            v_parts.append(layer.bridge_v[:, :b, :])

        # 5. Window
        if w > 0:
            if bounded:
                w_pos = torch.arange(w, device=self.device, dtype=torch.float32) + (
                    tail_start + r + b
                )
            else:
                w_pos = layer.window_pos[:w] + float(r)
            k_parts.append(apply_rope_pos(layer.window_k[:, :w, :], w_pos, self.inv_freq))
            v_parts.append(layer.window_v[:, :w, :])

        # 6. Current query tokens (already rotated at [q_start .. q_start + Q - 1])
        k_parts.append(key_cur_post)
        v_parts.append(val_cur)

        k_cat = torch.cat(k_parts, dim=1).unsqueeze(0)  # [1, H_kv, K_total, D_h]
        v_cat = torch.cat(v_parts, dim=1).unsqueeze(0)
        return k_cat, v_cat

    def _ingest_tokens(
        self,
        layer: SGFFieldLayer,
        k_pre: Tensor,
        v: Tensor,
        start_true_pos: int,
        token_ids: Tensor | None,
    ) -> None:
        """Ingest `(k_pre, v)` into `anchor -> window -> bridge -> gist` without reallocating."""
        q_len = k_pre.shape[1]
        if q_len == 0:
            return

        pos = torch.arange(
            start_true_pos, start_true_pos + q_len, device=self.device, dtype=torch.float32
        )
        tids = (
            token_ids.to(device=self.device, dtype=torch.long)
            if token_ids is not None
            else torch.full((q_len,), -1, dtype=torch.long, device=self.device)
        )

        cursor = 0

        # 1. Fill anchor if not yet full
        if layer.anchor_len < self.anchor_target:
            take = min(self.anchor_target - layer.anchor_len, q_len - cursor)
            a_end = layer.anchor_len + take
            layer.anchor_k[:, layer.anchor_len : a_end, :].copy_(
                k_pre[:, cursor : cursor + take, :]
            )
            layer.anchor_v[:, layer.anchor_len : a_end, :].copy_(v[:, cursor : cursor + take, :])
            layer.anchor_len = a_end
            cursor += take

        # 2. Stream remaining tokens into window -> bridge -> gist
        w_max = self.sgf_config.window_size
        b_max = self.sgf_config.bridge_size

        # Fast zero-alloc ring-bypass when window is full and incoming chunk >= w_max:
        # avoids O(Q / B) full-window `.clone()` shifts while preserving exact FIFO absorption.
        if layer.window_len == w_max and (q_len - cursor) >= w_max:
            n_new_evict = (q_len - cursor) - w_max
            w_idx = 0
            # 1. Drain old window tokens [0 .. w_max - 1] through bridge -> absorb_tokens
            while w_idx < w_max:
                if layer.bridge_len == 0 and (w_max - w_idx) >= b_max:
                    layer.absorb_tokens(
                        layer.window_k[:, w_idx : w_idx + b_max, :],
                        layer.window_v[:, w_idx : w_idx + b_max, :],
                        layer.window_pos[w_idx : w_idx + b_max],
                        layer.window_token_ids[w_idx : w_idx + b_max],
                    )
                    w_idx += b_max
                else:
                    take_w = min(b_max - layer.bridge_len, w_max - w_idx)
                    b_end = layer.bridge_len + take_w
                    layer.bridge_k[:, layer.bridge_len : b_end, :].copy_(
                        layer.window_k[:, w_idx : w_idx + take_w, :]
                    )
                    layer.bridge_v[:, layer.bridge_len : b_end, :].copy_(
                        layer.window_v[:, w_idx : w_idx + take_w, :]
                    )
                    layer.bridge_pos[layer.bridge_len : b_end].copy_(
                        layer.window_pos[w_idx : w_idx + take_w]
                    )
                    layer.bridge_token_ids[layer.bridge_len : b_end].copy_(
                        layer.window_token_ids[w_idx : w_idx + take_w]
                    )
                    layer.bridge_len = b_end
                    w_idx += take_w
                    if layer.bridge_len >= b_max:
                        layer.flush_bridge()

            # 2. Drain incoming pre-window eviction tokens [cursor .. cursor + n_new_evict - 1]
            evict_end = cursor + n_new_evict
            while cursor < evict_end:
                if layer.bridge_len == 0 and (evict_end - cursor) >= b_max:
                    layer.absorb_tokens(
                        k_pre[:, cursor : cursor + b_max, :],
                        v[:, cursor : cursor + b_max, :],
                        pos[cursor : cursor + b_max],
                        tids[cursor : cursor + b_max],
                    )
                    cursor += b_max
                else:
                    take_n = min(b_max - layer.bridge_len, evict_end - cursor)
                    b_end = layer.bridge_len + take_n
                    layer.bridge_k[:, layer.bridge_len : b_end, :].copy_(
                        k_pre[:, cursor : cursor + take_n, :]
                    )
                    layer.bridge_v[:, layer.bridge_len : b_end, :].copy_(
                        v[:, cursor : cursor + take_n, :]
                    )
                    layer.bridge_pos[layer.bridge_len : b_end].copy_(pos[cursor : cursor + take_n])
                    layer.bridge_token_ids[layer.bridge_len : b_end].copy_(
                        tids[cursor : cursor + take_n]
                    )
                    layer.bridge_len = b_end
                    cursor += take_n
                    if layer.bridge_len >= b_max:
                        layer.flush_bridge()

            # 3. Copy trailing w_max tokens directly into window
            layer.window_k[:, :w_max, :].copy_(k_pre[:, cursor : cursor + w_max, :])
            layer.window_v[:, :w_max, :].copy_(v[:, cursor : cursor + w_max, :])
            layer.window_pos[:w_max].copy_(pos[cursor : cursor + w_max])
            layer.window_token_ids[:w_max].copy_(tids[cursor : cursor + w_max])
            layer.window_len = w_max
            cursor += w_max

        while cursor < q_len:
            rem = q_len - cursor
            space_w = w_max - layer.window_len

            if space_w > 0:
                take = min(space_w, rem)
                w_end = layer.window_len + take
                layer.window_k[:, layer.window_len : w_end, :].copy_(
                    k_pre[:, cursor : cursor + take, :]
                )
                layer.window_v[:, layer.window_len : w_end, :].copy_(
                    v[:, cursor : cursor + take, :]
                )
                layer.window_pos[layer.window_len : w_end].copy_(pos[cursor : cursor + take])
                layer.window_token_ids[layer.window_len : w_end].copy_(tids[cursor : cursor + take])
                layer.window_len = w_end
                cursor += take
            else:
                # Shift oldest tokens from window into bridge (bounded by bridge space)
                space_b = b_max - layer.bridge_len
                if space_b == 0:
                    layer.flush_bridge()
                    space_b = b_max

                shift = min(rem, space_b, w_max)
                b_end = layer.bridge_len + shift
                layer.bridge_k[:, layer.bridge_len : b_end, :].copy_(layer.window_k[:, :shift, :])
                layer.bridge_v[:, layer.bridge_len : b_end, :].copy_(layer.window_v[:, :shift, :])
                layer.bridge_pos[layer.bridge_len : b_end].copy_(layer.window_pos[:shift])
                layer.bridge_token_ids[layer.bridge_len : b_end].copy_(
                    layer.window_token_ids[:shift]
                )
                layer.bridge_len = b_end

                # Shift window left by `shift` and append `shift` new tokens
                keep = w_max - shift
                if keep > 0:
                    layer.window_k[:, :keep, :].copy_(layer.window_k[:, shift:w_max, :].clone())
                    layer.window_v[:, :keep, :].copy_(layer.window_v[:, shift:w_max, :].clone())
                    layer.window_pos[:keep].copy_(layer.window_pos[shift:w_max].clone())
                    layer.window_token_ids[:keep].copy_(layer.window_token_ids[shift:w_max].clone())

                layer.window_k[:, keep:w_max, :].copy_(k_pre[:, cursor : cursor + shift, :])
                layer.window_v[:, keep:w_max, :].copy_(v[:, cursor : cursor + shift, :])
                layer.window_pos[keep:w_max].copy_(pos[cursor : cursor + shift])
                layer.window_token_ids[keep:w_max].copy_(tids[cursor : cursor + shift])
                cursor += shift

                if layer.bridge_len >= b_max:
                    layer.flush_bridge()

        layer.total_tokens += q_len

    def update(
        self,
        key_states: Tensor,
        value_states: Tensor,
        layer_idx: int,
        cache_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> tuple[Tensor, Tensor]:
        """Update cache for `layer_idx`, applying SGF field logic on global layers only."""
        if layer_idx not in self.field_layers:
            return super().update(key_states, value_states, layer_idx, cache_kwargs=cache_kwargs)

        layer = self.field_layers[layer_idx]
        if key_states.shape[0] != 1:
            raise ValueError(f"SGFCache currently requires batch_size=1, got {key_states.shape[0]}")

        q_len = key_states.shape[2]
        q_start = self.get_seq_length(layer_idx)
        q_pos = torch.arange(q_start, q_start + q_len, device=self.device, dtype=torch.float32)

        k_cur_post = key_states[0]  # [H_kv, Q, D_h]
        v_cur = value_states[0]

        # 1. Build read KV sequence BEFORE mutating resident state with current tokens
        k_read, v_read = self._build_read_kv(layer, k_cur_post, v_cur)

        # 1b. Lightweight 1-token last-query softmax probe for live attn_ema & monopoly release
        q_probe = self._last_q_probe.pop(layer_idx, None)
        mask_row = self._last_mask_row.pop(layer_idx, None)
        if q_probe is not None and mask_row is not None:
            q_gqa = q_probe.float().view(1, self.num_kv_heads, self.num_kv_groups, self.head_dim)
            scores = torch.matmul(q_gqa, k_read.float().transpose(-1, -2)).view(
                1, self.num_attention_heads, 1, -1
            ) / math.sqrt(self.head_dim)
            scores = scores + mask_row.float()
            probs = F.softmax(scores, dim=-1)
            a_len = layer.anchor_len
            c_len = self.sgf_config.well_capacity
            gist_probs = probs[0, :, 0, a_len : a_len + c_len]
            step_gist_attn = gist_probs.view(self.num_kv_heads, self.num_kv_groups, c_len).mean(
                dim=1
            )
            layer.update_monopoly(step_gist_attn)

        # 2. De-rotate current keys to pre-RoPE and ingest into resident tiers
        k_pre_cur = invert_rope_pos(k_cur_post, q_pos, self.inv_freq)
        self._ingest_tokens(
            layer=layer,
            k_pre=k_pre_cur,
            v=v_cur,
            start_true_pos=self.total_tokens,
            token_ids=self._pending_token_ids,
        )

        # 3. Advance global true token counter once per forward pass (on last global layer)
        if layer_idx == self._last_global_layer:
            self.total_tokens += q_len

        return k_read, v_read

    def build_attention_bias(
        self,
        layer_idx: int,
        q_len: int,
        dtype: torch.dtype,
    ) -> Tensor:
        """Build `[1, H_q, Q, K_total]` additive attention mask with `+ln(M_i)` gist bias."""
        layer = self.field_layers[layer_idx]
        a = layer.anchor_len
        c = self.sgf_config.well_capacity
        tail = layer.recalled_len + layer.bridge_len + layer.window_len
        k_total = a + c + tail + q_len

        mask = torch.zeros(
            (1, self.num_attention_heads, q_len, k_total), dtype=dtype, device=self.device
        )

        # Gist bias: [H_kv, C] -> repeat for GQA -> [1, H_q, 1, C]
        gist_bias_kv = layer.get_gist_logit_bias().to(dtype=dtype)
        gist_bias_q = gist_bias_kv.repeat_interleave(self.num_kv_groups, dim=0)
        mask[:, :, :, a : a + c] = gist_bias_q.unsqueeze(0).unsqueeze(2)

        # Causal mask for the trailing Q current tokens
        if q_len > 1:
            causal_upper = torch.triu(
                torch.full((q_len, q_len), float("-inf"), dtype=dtype, device=self.device),
                diagonal=1,
            )
            mask[:, :, :, a + c + tail :] = causal_upper.unsqueeze(0).unsqueeze(0)

        return mask

    def build_slot_bias(self, layer_idx: int, q_len: int) -> Tensor:
        """Build compact `[1, H_kv, K_total]` fp32 slot bias (zero 4D `[Q, K]` allocation)."""
        layer = self.field_layers[layer_idx]
        a = layer.anchor_len
        c = self.sgf_config.well_capacity
        tail = layer.recalled_len + layer.bridge_len + layer.window_len
        k_total = a + c + tail + q_len

        buf = self._slot_bias_bufs.get(layer_idx)
        if buf is None or k_total > buf.shape[2]:
            new_cap = max(k_total, (buf.shape[2] * 2) if buf is not None else 4096)
            buf = torch.zeros(
                (1, self.num_kv_heads, new_cap), dtype=torch.float32, device=self.device
            )
            self._slot_bias_bufs[layer_idx] = buf

        view = buf[:, :, :k_total]
        view.zero_()
        view[0, :, a : a + c].copy_(layer.get_gist_logit_bias())
        return view

    def attach_to_model(self, model: nn.Module) -> list[RemovableHandle]:
        """Register forward pre-hooks on global attention modules to inject SGF logit bias."""
        self.detach()

        attn_impl = str(getattr(self.text_config, "_attn_implementation", "sdpa"))
        if not self._use_triton_attn and "flash_attention" in attn_impl:
            raise ValueError(
                f"SGFCache requires 'sdpa' or 'eager' attention on CPU / non-Triton head_dim "
                f"to honor +ln(M_i) and -inf additive masks, got attn_implementation={attn_impl!r}."
            )

        if self._use_triton_attn:
            _ensure_sgf_triton_registered()
            self._prev_attn_impl = attn_impl
            self.text_config._attn_implementation = _SGF_TRITON_ATTN_NAME
            # Pre-warm Triton Q=1 and Q=16 kernels upfront so streaming VRAM stays flat
            wq1 = torch.zeros(
                (1, self.num_attention_heads, 1, self.head_dim),
                device=self.device,
                dtype=self.dtype,
            )
            wq32 = torch.zeros(
                (1, self.num_attention_heads, 32, self.head_dim),
                device=self.device,
                dtype=self.dtype,
            )
            wk = torch.zeros(
                (1, self.num_kv_heads, 64, self.head_dim),
                device=self.device,
                dtype=self.dtype,
            )
            wb = torch.zeros((1, self.num_kv_heads, 64), device=self.device, dtype=torch.float32)
            sgf_triton_attention(wq1, wk, wk, wb)
            sgf_triton_attention(wq32, wk, wk, wb)

        # Sync inv_freq from the live model if present
        base_model = getattr(model, "model", model)
        rotary_emb = getattr(base_model, "rotary_emb", None)
        if rotary_emb is not None and hasattr(rotary_emb, "inv_freq"):
            self.inv_freq = rotary_emb.inv_freq.detach().to(device=self.device, dtype=torch.float32)

        layers_mod = getattr(base_model, "layers", None)
        if layers_mod is None:
            return []

        for idx in self.global_layer_indices:
            decoder_layer = layers_mod[idx]
            attn_mod = getattr(decoder_layer, "self_attn", None)
            if attn_mod is None:
                continue
            if self._use_triton_attn:
                attn_mod._sgf_attached_cache = self
                self._hooked_modules.append(attn_mod)

            def _make_pre_hook(
                layer_index: int,
            ) -> Any:
                def _pre_hook(
                    _module: nn.Module,
                    args: tuple[Any, ...],
                    kwargs: dict[str, Any],
                ) -> tuple[tuple[Any, ...], dict[str, Any]]:
                    cache_arg = kwargs.get("cache", kwargs.get("past_key_values"))
                    if cache_arg is not self:
                        return args, kwargs
                    hidden_states: Tensor = (
                        kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
                    )
                    q_len = hidden_states.shape[1]
                    if self._use_triton_attn:
                        slot_bias = self.build_slot_bias(layer_idx=layer_index, q_len=q_len)
                        self._active_slot_bias[layer_index] = slot_bias
                        mask_row_1 = slot_bias.repeat_interleave(
                            self.num_kv_groups, dim=1
                        ).unsqueeze(2)
                        sgf_mask_out: Tensor | None = None
                    else:
                        dense_mask = self.build_attention_bias(
                            layer_idx=layer_index,
                            q_len=q_len,
                            dtype=hidden_states.dtype,
                        )
                        mask_row_1 = dense_mask[:, :, -1:, :]
                        sgf_mask_out = dense_mask

                    # Compute 1-token last-query probe for live attn_ema & monopoly release
                    q_proj = getattr(_module, "q_proj", None)
                    if q_proj is not None:
                        h_last = hidden_states[:, -1:, :]
                        q_raw = q_proj(h_last)
                        if q_raw.shape[-1] == self.num_attention_heads * self.head_dim * 2:
                            q_raw, _ = torch.chunk(
                                q_raw.view(1, 1, self.num_attention_heads, self.head_dim * 2),
                                2,
                                dim=-1,
                            )
                        else:
                            q_raw = q_raw.view(1, 1, self.num_attention_heads, self.head_dim)
                        q_norm = getattr(_module, "q_norm", None)
                        if q_norm is not None:
                            q_raw = q_norm(q_raw)
                        q_last = q_raw.transpose(1, 2)  # [1, H_q, 1, D_h]
                        q_pos_last = torch.tensor(
                            [self.get_seq_length(layer_index) + q_len - 1],
                            device=self.device,
                            dtype=torch.float32,
                        )
                        q_last = apply_rope_pos(q_last, q_pos_last, self.inv_freq)
                        self._last_q_probe[layer_index] = q_last.detach()
                        self._last_mask_row[layer_index] = mask_row_1.detach()

                    new_kwargs = dict(kwargs)
                    new_kwargs["attention_mask"] = sgf_mask_out
                    return args, new_kwargs

                return _pre_hook

            handle = attn_mod.register_forward_pre_hook(_make_pre_hook(idx), with_kwargs=True)
            self._hook_handles.append(handle)

        return self._hook_handles

    def detach(self) -> None:
        """Remove all registered forward pre-hooks and restore prior attention backend."""
        for handle in self._hook_handles:
            handle.remove()
        self._hook_handles.clear()
        for mod in self._hooked_modules:
            if hasattr(mod, "_sgf_attached_cache"):
                delattr(mod, "_sgf_attached_cache")
        self._hooked_modules.clear()
        self._active_slot_bias.clear()
        if self._prev_attn_impl is not None:
            self.text_config._attn_implementation = self._prev_attn_impl
            self._prev_attn_impl = None
