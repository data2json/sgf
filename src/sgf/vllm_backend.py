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
from sgf.rope import apply_rope_pos, invert_rope_pos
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
        self._layers: dict[tuple[int, str], SGFFieldLayer] = {}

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

    def release_request(self, req_id: str) -> None:
        """Free all `SGFFieldLayer` slots owned by a finished request."""
        to_del = [k for k in self._layers if k[1] == req_id]
        for k in to_del:
            del self._layers[k]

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

    def _assemble_kv_and_bias(
        self,
        layer: SGFFieldLayer,
        k_cur_post: Tensor,
        v_cur: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Assemble `[1, H_kv, K_total, D_h]` KV tensors and compact `[1, H_kv, K_total]` bias."""
        cfg = self.pool.sgf_config
        inv_freq = self.pool.inv_freq
        dev = self.pool.device

        a = layer.anchor_len
        r = layer.recalled_len
        b = layer.bridge_len
        w = layer.window_len
        q_len = k_cur_post.shape[1]
        s = cfg.frame_span
        bounded = (layer.total_tokens + r) > (a + s)
        tail_start = float(a + s - (r + b + w))

        k_parts: list[Tensor] = []
        v_parts: list[Tensor] = []
        bias_parts: list[Tensor] = []

        if a > 0:
            a_pos = torch.arange(a, device=dev, dtype=torch.float32)
            k_parts.append(apply_rope_pos(layer.anchor_k[:, :a, :], a_pos, inv_freq))
            v_parts.append(layer.anchor_v[:, :a, :])
            bias_parts.append(torch.zeros((self.num_kv_heads, a), device=dev, dtype=torch.float32))

        gist_pos = layer.get_gist_frame_positions()
        k_parts.append(apply_rope_pos(layer.kappa, gist_pos, inv_freq))
        v_parts.append(layer.nu)
        bias_parts.append(layer.get_gist_logit_bias())

        if r > 0:
            r_start = tail_start if bounded else float(max(a, layer.total_tokens - b - w))
            r_pos = torch.arange(r, device=dev, dtype=torch.float32) + r_start
            k_parts.append(apply_rope_pos(layer.recalled_k[:, :r, :], r_pos, inv_freq))
            v_parts.append(layer.recalled_v[:, :r, :])
            bias_parts.append(torch.zeros((self.num_kv_heads, r), device=dev, dtype=torch.float32))

        if b > 0:
            b_pos = (
                torch.arange(b, device=dev, dtype=torch.float32) + (tail_start + r)
                if bounded
                else layer.bridge_pos[:b] + float(r)
            )
            k_parts.append(apply_rope_pos(layer.bridge_k[:, :b, :], b_pos, inv_freq))
            v_parts.append(layer.bridge_v[:, :b, :])
            bias_parts.append(torch.zeros((self.num_kv_heads, b), device=dev, dtype=torch.float32))

        if w > 0:
            w_pos = (
                torch.arange(w, device=dev, dtype=torch.float32) + (tail_start + r + b)
                if bounded
                else layer.window_pos[:w] + float(r)
            )
            k_parts.append(apply_rope_pos(layer.window_k[:, :w, :], w_pos, inv_freq))
            v_parts.append(layer.window_v[:, :w, :])
            bias_parts.append(torch.zeros((self.num_kv_heads, w), device=dev, dtype=torch.float32))

        k_parts.append(k_cur_post)
        v_parts.append(v_cur)
        bias_parts.append(torch.zeros((self.num_kv_heads, q_len), device=dev, dtype=torch.float32))

        k_all = torch.cat(k_parts, dim=1).unsqueeze(0)
        v_all = torch.cat(v_parts, dim=1).unsqueeze(0)
        bias_all = torch.cat(bias_parts, dim=1).unsqueeze(0)
        return k_all, v_all, bias_all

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
        layer = self.pool.get_or_create(self.layer_idx, req_id)
        q_len = query.shape[0]
        q_b = query.transpose(0, 1).unsqueeze(0)  # [1, H_q, Q, D_h]
        k_cur = key.transpose(0, 1)  # [H_kv, Q, D_h]
        v_cur = value.transpose(0, 1)

        k_all, v_all, slot_bias = self._assemble_kv_and_bias(layer, k_cur, v_cur)
        out_b = sgf_triton_attention(q_b, k_all, v_all, slot_bias, sm_scale=self.scale)

        # De-rotate incoming keys and ingest into window -> bridge -> gist
        q_start = min(layer.total_tokens + layer.recalled_len, self.pool.sgf_config.frame_span)
        q_pos = torch.arange(
            q_start, q_start + q_len, device=self.pool.device, dtype=torch.float32
        )
        k_pre = invert_rope_pos(k_cur, q_pos, self.pool.inv_freq)
        true_pos = torch.arange(
            layer.total_tokens,
            layer.total_tokens + q_len,
            device=self.pool.device,
            dtype=torch.float32,
        )

        # Ingest into window -> bridge -> gist (only merges once per B=64 tokens)
        w_max = self.pool.sgf_config.window_size
        b_max = self.pool.sgf_config.bridge_size
        cursor = 0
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
                    v_cur[:, cursor : cursor + take, :]
                )
                layer.window_pos[layer.window_len : w_end].copy_(true_pos[cursor : cursor + take])
                layer.window_len = w_end
                cursor += take
            else:
                space_b = b_max - layer.bridge_len
                if space_b == 0:
                    layer.flush_bridge()
                    space_b = b_max
                shift = min(rem, space_b, w_max)
                b_end = layer.bridge_len + shift
                layer.bridge_k[:, layer.bridge_len : b_end, :].copy_(layer.window_k[:, :shift, :])
                layer.bridge_v[:, layer.bridge_len : b_end, :].copy_(layer.window_v[:, :shift, :])
                layer.bridge_pos[layer.bridge_len : b_end].copy_(layer.window_pos[:shift])
                layer.bridge_len = b_end

                keep = w_max - shift
                if keep > 0:
                    layer.window_k[:, :keep, :].copy_(layer.window_k[:, shift:w_max, :].clone())
                    layer.window_v[:, :keep, :].copy_(layer.window_v[:, shift:w_max, :].clone())
                    layer.window_pos[:keep].copy_(layer.window_pos[shift:w_max].clone())
                layer.window_k[:, keep:w_max, :].copy_(k_pre[:, cursor : cursor + shift, :])
                layer.window_v[:, keep:w_max, :].copy_(v_cur[:, cursor : cursor + shift, :])
                layer.window_pos[keep:w_max].copy_(true_pos[cursor : cursor + shift])
                cursor += shift

                if layer.bridge_len >= b_max:
                    layer.flush_bridge()

        layer.total_tokens += q_len

        return out_b[0].transpose(0, 1)  # [Q, H_q, D_h]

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
            # Standard vLLM V1 TritonAttentionMetadata: derive per-request query lengths
            q_loc = attn_metadata.query_start_loc
            n_reqs = int(q_loc.numel()) - 1
            query_lens = [int((q_loc[i + 1] - q_loc[i]).item()) for i in range(n_reqs)]
            req_ids = [f"vllm_slot_{i}" for i in range(n_reqs)]
        else:
            req_ids = ["default"]
            query_lens = [int(query.shape[0])]

        outs: list[Tensor] = []
        offset = 0
        for req_id, q_len in zip(req_ids, query_lens, strict=True):
            if q_len <= 0:
                continue
            q_slice = query[offset : offset + q_len]
            k_slice = key[offset : offset + q_len]
            v_slice = value[offset : offset + q_len]
            outs.append(self.forward_single_request(req_id, q_slice, k_slice, v_slice))
            offset += q_len

        result = torch.cat(outs, dim=0) if outs else torch.zeros_like(query)
        if output is not None:
            output[: result.shape[0]].copy_(result)
            return output
        return result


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
