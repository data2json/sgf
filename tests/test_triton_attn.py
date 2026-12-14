"""Numerical accuracy tests for the pure-Triton SGF +ln(M_i) attention kernel."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from sgf.triton_attn import sgf_triton_attention


def _reference_sgf_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    slot_bias: torch.Tensor,
) -> torch.Tensor:
    bsz, h_q, q_len, head_dim = q.shape
    _, h_kv, k_len, _ = k.shape
    groups = h_q // h_kv
    k_exp = k.repeat_interleave(groups, dim=1).float()
    v_exp = v.repeat_interleave(groups, dim=1).float()
    bias_exp = slot_bias.repeat_interleave(groups, dim=1).float().unsqueeze(2)  # [B, H_q, 1, K]

    scores = torch.matmul(q.float(), k_exp.transpose(-1, -2)) / math.sqrt(head_dim)
    scores = scores + bias_exp

    if q_len > 1:
        causal = torch.triu(
            torch.full((q_len, q_len), float("-inf"), device=q.device, dtype=torch.float32),
            diagonal=1,
        )
        scores[:, :, :, k_len - q_len :] += causal.unsqueeze(0).unsqueeze(0)

    probs = F.softmax(scores, dim=-1)
    return torch.matmul(probs, v_exp).to(dtype=q.dtype)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernel")
@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("q_len", [1, 64])
@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-3), (torch.bfloat16, 1e-2)])
def test_sgf_triton_attention_matches_reference(
    head_dim: int,
    q_len: int,
    dtype: torch.dtype,
    tol: float,
) -> None:
    torch.manual_seed(42)
    device = torch.device("cuda")
    bsz, h_q, h_kv = 1, 8, 2
    past_len = 512
    k_len = past_len + q_len

    q = (torch.randn(bsz, h_q, q_len, head_dim, device=device) * 0.25).to(dtype=dtype)
    k = (torch.randn(bsz, h_kv, k_len, head_dim, device=device) * 0.25).to(dtype=dtype)
    v = (torch.randn(bsz, h_kv, k_len, head_dim, device=device) * 0.25).to(dtype=dtype)

    # Mix of 0.0 (exact), +ln(M_i) (valid gist), and -inf (empty gist)
    slot_bias = torch.zeros((bsz, h_kv, k_len), device=device, dtype=torch.float32)
    slot_bias[:, :, 16:200] = torch.log(
        torch.randint(1, 50, (bsz, h_kv, 184), device=device).float()
    )
    slot_bias[:, :, 200:260] = float("-inf")

    ref = _reference_sgf_attention(q, k, v, slot_bias)
    out = sgf_triton_attention(q, k, v, slot_bias)

    assert out.shape == ref.shape
    assert out.dtype == dtype
    max_err = (out.float() - ref.float()).abs().max().item()
    assert max_err < tol, f"Triton SGF attn max err {max_err} >= {tol}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for vLLM SGF backend")
def test_vllm_sgf_session_pool_and_forward() -> None:
    """Verify multi-request SGFSessionPool + SGFAttentionImpl.forward on CUDA."""
    from types import SimpleNamespace

    from sgf.config import SGFConfig
    from sgf.vllm_backend import SGFAttentionBackend, SGFAttentionImpl, SGFSessionPool

    device = torch.device("cuda")
    head_dim = 256
    rotary_dim = 64
    inv_freq = (
        1.0 / (1_000_000.0 ** (torch.arange(0, rotary_dim, 2, dtype=torch.float64) / rotary_dim))
    ).to(dtype=torch.float32, device=device)

    pool = SGFSessionPool(
        num_kv_heads=2,
        head_dim=head_dim,
        inv_freq=inv_freq,
        sgf_config=SGFConfig(n_wells=64, bridge_size=16, window_size=32, recalled_max=16),
        device=device,
        dtype=torch.bfloat16,
        anchor_target=0,
    )
    impl = SGFAttentionImpl(
        num_heads=8,
        head_size=head_dim,
        scale=1.0 / math.sqrt(head_dim),
        num_kv_heads=2,
        pool=pool,
        layer_idx=3,
    )
    assert SGFAttentionBackend.get_name() == "CUSTOM"
    assert 256 in SGFAttentionBackend.get_supported_head_sizes()

    # Batched forward across 2 concurrent requests (prefill Q=16 + decode Q=1)
    q = torch.randn(17, 8, head_dim, device=device, dtype=torch.bfloat16) * 0.25
    k = torch.randn(17, 2, head_dim, device=device, dtype=torch.bfloat16) * 0.25
    v = torch.randn(17, 2, head_dim, device=device, dtype=torch.bfloat16) * 0.25
    meta = SimpleNamespace(req_ids=["req-a", "req-b"], query_lens=[16, 1])

    out = impl.forward(None, q, k, v, None, meta)
    assert out.shape == (17, 8, head_dim)
    assert torch.isfinite(out).all()

    pool.release_request("req-a")
    pool.release_request("req-b")
    assert pool.total_resident_bytes() == 0

    # Verify batched bounded decode (L > A + S) with heterogeneous bridge_len matches single-request
    q_pre = torch.randn(305, 8, head_dim, device=device, dtype=torch.bfloat16) * 0.25
    k_pre = torch.randn(305, 2, head_dim, device=device, dtype=torch.bfloat16) * 0.25
    v_pre = torch.randn(305, 2, head_dim, device=device, dtype=torch.bfloat16) * 0.25
    meta_pre = SimpleNamespace(req_ids=["b0", "b1", "s0", "s1"], query_lens=[150, 155, 0, 0])
    impl.forward(None, q_pre, k_pre, v_pre, None, meta_pre)
    impl.forward_single_request("s0", q_pre[:150], k_pre[:150], v_pre[:150])
    impl.forward_single_request("s1", q_pre[150:], k_pre[150:], v_pre[150:])

    for _ in range(20):
        qd = torch.randn(2, 8, head_dim, device=device, dtype=torch.bfloat16) * 0.25
        kd = torch.randn(2, 2, head_dim, device=device, dtype=torch.bfloat16) * 0.25
        vd = torch.randn(2, 2, head_dim, device=device, dtype=torch.bfloat16) * 0.25
        out_batched = impl.forward(
            None, qd, kd, vd, None, SimpleNamespace(req_ids=["b0", "b1"], query_lens=[1, 1])
        )
        out_s0 = impl.forward_single_request("s0", qd[0:1], kd[0:1], vd[0:1])
        out_s1 = impl.forward_single_request("s1", qd[1:2], kd[1:2], vd[1:2])
        assert torch.allclose(out_batched[0:1], out_s0, atol=1e-2)
        assert torch.allclose(out_batched[1:2], out_s1, atol=1e-2)

    # Verify live monopoly / attn_ema probe ran during bounded decode
    assert pool.get_or_create(3, "b0").attn_ema.sum().item() > 0.0
    assert pool.get_or_create(3, "s0").attn_ema.sum().item() > 0.0

    for rid in ("b0", "b1", "s0", "s1"):
        pool.release_request(rid)

    # Verify batched same-length empty prefill matches single-request empty prefill
    q_bp = torch.randn(320, 8, head_dim, device=device, dtype=torch.bfloat16) * 0.25
    k_bp = torch.randn(320, 2, head_dim, device=device, dtype=torch.bfloat16) * 0.25
    v_bp = torch.randn(320, 2, head_dim, device=device, dtype=torch.bfloat16) * 0.25
    out_bp = impl.forward(
        None, q_bp, k_bp, v_bp, None, SimpleNamespace(req_ids=["bp0", "bp1"], query_lens=[160, 160])
    )
    out_sp0 = impl.forward_single_request("sp0", q_bp[:160], k_bp[:160], v_bp[:160])
    out_sp1 = impl.forward_single_request("sp1", q_bp[160:], k_bp[160:], v_bp[160:])
    assert torch.allclose(out_bp[:160], out_sp0, atol=1e-2)
    assert torch.allclose(out_bp[160:], out_sp1, atol=1e-2)
    assert torch.allclose(
        pool.get_or_create(3, "bp0").mass, pool.get_or_create(3, "sp0").mass, atol=1e-3
    )
    assert torch.allclose(
        pool.get_or_create(3, "bp1").mass, pool.get_or_create(3, "sp1").mass, atol=1e-3
    )
    for rid in ("bp0", "bp1", "sp0", "sp1"):
        pool.release_request(rid)

    # Verify anchor pinning + true-position -> bounded-frame RoPE shift invariance
    from sgf.rope import apply_rope_pos

    pool_a = SGFSessionPool(
        num_kv_heads=2,
        head_dim=head_dim,
        inv_freq=inv_freq,
        sgf_config=SGFConfig(n_wells=64, bridge_size=16, window_size=32, recalled_max=16),
        device=device,
        dtype=torch.float32,
        anchor_target=8,
    )
    impl_a = SGFAttentionImpl(
        num_heads=8,
        head_size=head_dim,
        scale=1.0 / math.sqrt(head_dim),
        num_kv_heads=2,
        pool=pool_a,
        layer_idx=0,
    )
    k_pre_all = torch.randn(200, 2, head_dim, device=device, dtype=torch.float32) * 0.25
    q_pre_all = torch.randn(200, 8, head_dim, device=device, dtype=torch.float32) * 0.25
    v_all = torch.randn(200, 2, head_dim, device=device, dtype=torch.float32) * 0.25

    # Simulate vLLM rotating q and k by TRUE positions [0 .. 159], then [160 .. 199]
    pos_0 = torch.arange(0, 160, device=device, dtype=torch.float32)
    q_rot_0 = apply_rope_pos(q_pre_all[:160].transpose(0, 1), pos_0, inv_freq).transpose(0, 1)
    k_rot_0 = apply_rope_pos(k_pre_all[:160].transpose(0, 1), pos_0, inv_freq).transpose(0, 1)
    impl_a.forward_single_request("anc-req", q_rot_0, k_rot_0, v_all[:160])

    pos_1 = torch.arange(160, 200, device=device, dtype=torch.float32)
    q_rot_1 = apply_rope_pos(q_pre_all[160:].transpose(0, 1), pos_1, inv_freq).transpose(0, 1)
    k_rot_1 = apply_rope_pos(k_pre_all[160:].transpose(0, 1), pos_1, inv_freq).transpose(0, 1)
    out_1 = impl_a.forward_single_request("anc-req", q_rot_1, k_rot_1, v_all[160:])
    assert torch.isfinite(out_1).all()

    ly_a = pool_a.get_or_create(0, "anc-req")
    assert ly_a.anchor_len == 8
    # Anchor [0..7] and most recent window token [199] must recover exact pre-RoPE keys
    assert torch.allclose(ly_a.anchor_k[:, :8, :], k_pre_all[:8].transpose(0, 1), atol=1e-4)
    last_w_slot = (ly_a.window_head + ly_a.window_len - 1) % 32
    assert torch.allclose(ly_a.window_k[:, last_w_slot, :], k_pre_all[199], atol=1e-4)

    # Default anchor_target=64 + fail-closed capacity guard (no silent eviction) & desync guard
    pool_lru = SGFSessionPool(
        num_kv_heads=2,
        head_dim=head_dim,
        inv_freq=inv_freq,
        sgf_config=SGFConfig(n_wells=64, bridge_size=16, window_size=32, recalled_max=16),
        device=device,
        dtype=torch.bfloat16,
        max_resident_requests=8,
    )
    assert pool_lru.anchor_target == 64
    for r_i in range(8):
        pool_lru.get_or_create(0, f"seq-{r_i}")
    assert len(pool_lru._layers) == 8
    with pytest.raises(RuntimeError, match="capacity exhausted"):
        pool_lru.get_or_create(0, "seq-overflow")
    pool_lru.reset_slot(0, "seq-0")
    pool_lru.get_or_create(0, "seq-8")
    assert len(pool_lru._layers) == 8

    # Token-count mismatch (exp_past > 0 != cur_tok) must raise instead of silently resetting
    q_d = torch.randn(1, 8, head_dim, device=device, dtype=torch.bfloat16) * 0.25
    k_d = torch.randn(1, 2, head_dim, device=device, dtype=torch.bfloat16) * 0.25
    v_d = torch.randn(1, 2, head_dim, device=device, dtype=torch.bfloat16) * 0.25
    bad_meta = SimpleNamespace(
        sgf_req_ids=["desync-req"],
        sgf_query_lens=[1],
        sgf_expected_past=[42],
    )
    with pytest.raises(RuntimeError, match="SGF state desync"):
        impl.forward(None, q_d, k_d, v_d, None, bad_meta)
