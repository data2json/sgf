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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for CUDAGraph absorber")
def test_cudagraph_bulk_absorb_matches_step_by_step() -> None:
    """Verify 16x CUDAGraph bulk absorption and ring-bypass match step-by-step absorption."""
    from sgf.config import SGFConfig
    from sgf.field import SGFFieldLayer
    from sgf.vllm_backend import SGFAttentionImpl, SGFSessionPool

    torch.manual_seed(20261215)
    device = torch.device("cuda")
    head_dim = 256
    rotary_dim = 64
    num_kv_heads = 2
    cfg = SGFConfig(n_wells=384, bridge_size=64, window_size=384, recalled_max=256)
    inv_freq = (
        1.0 / (1_000_000.0 ** (torch.arange(0, rotary_dim, 2, dtype=torch.float64) / rotary_dim))
    ).to(dtype=torch.float32, device=device)

    pool = SGFSessionPool(
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        inv_freq=inv_freq,
        sgf_config=cfg,
        device=device,
        dtype=torch.bfloat16,
        anchor_target=64,
    )

    # 1. Direct `absorb_bulk_stream` (2 CUDAGraph 16x64 replays + 3 tail steps = 2,240 tokens)
    ly_bulk = SGFFieldLayer(num_kv_heads, head_dim, cfg, device=device, dtype=torch.bfloat16)
    ly_ref = SGFFieldLayer(num_kv_heads, head_dim, cfg, device=device, dtype=torch.bfloat16)

    k_init = torch.randn(num_kv_heads, 384, head_dim, device=device, dtype=torch.bfloat16) * 0.25
    v_init = torch.randn(num_kv_heads, 384, head_dim, device=device, dtype=torch.bfloat16) * 0.25
    pos_init = torch.arange(0, 384, device=device, dtype=torch.float32)
    ly_bulk.bulk_init_wells(k_init, v_init, pos_init)
    ly_ref.bulk_init_wells(k_init, v_init, pos_init)

    n_steps = 35  # 35 * 64 = 2,240 tokens = 2 * 1,024 + 3 * 64
    m_tot = n_steps * cfg.bridge_size
    k_seq = torch.randn(num_kv_heads, m_tot, head_dim, device=device, dtype=torch.bfloat16) * 0.25
    v_seq = torch.randn(num_kv_heads, m_tot, head_dim, device=device, dtype=torch.bfloat16) * 0.25
    pos_seq = torch.arange(384, 384 + m_tot, device=device, dtype=torch.float32)

    pool.absorb_bulk_stream(ly_bulk, k_seq, v_seq, pos_seq)
    assert pool._bulk16_graph is not None

    for s in range(n_steps):
        c0 = s * cfg.bridge_size
        c1 = c0 + cfg.bridge_size
        ly_ref.absorb_tokens(k_seq[:, c0:c1, :], v_seq[:, c0:c1, :], pos_seq[c0:c1])

    assert torch.equal(ly_bulk.valid_mask, ly_ref.valid_mask)
    assert torch.equal(ly_bulk.topic_id, ly_ref.topic_id)
    assert torch.allclose(ly_bulk.mass, ly_ref.mass, atol=1e-5, rtol=1e-5)
    assert torch.allclose(ly_bulk.pos, ly_ref.pos, atol=1e-4, rtol=1e-5)
    assert torch.allclose(ly_bulk.kappa, ly_ref.kappa, atol=1e-3, rtol=1e-3)
    assert torch.allclose(ly_bulk.nu, ly_ref.nu, atol=1e-3, rtol=1e-3)
    assert torch.allclose(
        ly_bulk.mass.sum(dim=-1),
        torch.full((num_kv_heads,), float(384 + m_tot), device=device),
        atol=1e-2,
    )

    # 2. Ring-bypass + CUDAGraph continuation in `_ingest_single_layer` vs `< window_size` steps
    impl = SGFAttentionImpl(
        num_heads=8,
        head_size=head_dim,
        scale=1.0 / math.sqrt(head_dim),
        num_kv_heads=num_kv_heads,
        pool=pool,
        layer_idx=0,
    )
    ly_fast = pool.get_or_create(0, "fast-stream")
    ly_step = pool.get_or_create(0, "step-stream")

    total_stream = 832 + 100 + 2500
    k_stream = (
        torch.randn(num_kv_heads, total_stream, head_dim, device=device, dtype=torch.bfloat16)
        * 0.25
    )
    v_stream = (
        torch.randn(num_kv_heads, total_stream, head_dim, device=device, dtype=torch.bfloat16)
        * 0.25
    )

    # Seed both streams identically and advance by 100 tokens so window_head != 0 and bridge_len > 0
    impl._ingest_single_layer(
        ly_fast, k_stream[:, :832, :], v_stream[:, :832, :], k_is_pre_rope=True
    )
    impl._ingest_single_layer(
        ly_step, k_stream[:, :832, :], v_stream[:, :832, :], k_is_pre_rope=True
    )
    impl._ingest_single_layer(
        ly_fast, k_stream[:, 832:932, :], v_stream[:, 832:932, :], k_is_pre_rope=True
    )
    impl._ingest_single_layer(
        ly_step, k_stream[:, 832:932, :], v_stream[:, 832:932, :], k_is_pre_rope=True
    )
    assert ly_fast.window_head == 100
    assert ly_fast.bridge_len == 36

    # Fast stream ingests 2,500 tokens in one call (ring-bypass + 2 CUDAGraph replays + rem bridge);
    # Step stream ingests the same 2,500 tokens in 25 slices of 100 (< window_size=384).
    impl._ingest_single_layer(
        ly_fast, k_stream[:, 932:, :], v_stream[:, 932:, :], k_is_pre_rope=True
    )
    for c0 in range(932, total_stream, 100):
        c1 = min(c0 + 100, total_stream)
        impl._ingest_single_layer(
            ly_step, k_stream[:, c0:c1, :], v_stream[:, c0:c1, :], k_is_pre_rope=True
        )

    assert ly_fast.total_tokens == ly_step.total_tokens == total_stream
    assert ly_fast.bridge_len == ly_step.bridge_len
    b_rem = ly_fast.bridge_len
    assert torch.equal(ly_fast.valid_mask, ly_step.valid_mask)
    assert torch.allclose(ly_fast.mass, ly_step.mass, atol=1e-5, rtol=1e-5)
    assert torch.allclose(ly_fast.kappa, ly_step.kappa, atol=1e-3, rtol=1e-3)
    assert torch.allclose(ly_fast.nu, ly_step.nu, atol=1e-3, rtol=1e-3)
    assert torch.equal(ly_fast.anchor_k, ly_step.anchor_k)
    assert torch.equal(ly_fast.anchor_v, ly_step.anchor_v)
    assert torch.equal(ly_fast.bridge_k[:, :b_rem, :], ly_step.bridge_k[:, :b_rem, :])
    assert torch.equal(ly_fast.bridge_v[:, :b_rem, :], ly_step.bridge_v[:, :b_rem, :])

    def _chronological_window(ly: SGFFieldLayer) -> tuple[torch.Tensor, torch.Tensor]:
        w = ly.window_len
        h = ly.window_head
        wk = torch.cat((ly.window_k[:, h:w, :], ly.window_k[:, :h, :]), dim=1)
        wv = torch.cat((ly.window_v[:, h:w, :], ly.window_v[:, :h, :]), dim=1)
        return wk, wv

    wk_fast, wv_fast = _chronological_window(ly_fast)
    wk_step, wv_step = _chronological_window(ly_step)
    assert torch.equal(wk_fast, wk_step)
    assert torch.equal(wv_fast, wv_step)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for LSE monopoly kernel")
def test_monopoly_cache_key_safe_on_layer_release() -> None:
    """Verify `_mono_cache_key` uses `mass.data_ptr()` and invalidates cleanly on slot release."""
    from types import SimpleNamespace

    from sgf.config import SGFConfig
    from sgf.vllm_backend import SGFAttentionImpl, SGFSessionPool

    torch.manual_seed(99)
    device = torch.device("cuda")
    head_dim = 128
    inv_freq = (
        1.0 / (1_000_000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim))
    ).to(dtype=torch.float32, device=device)
    cfg = SGFConfig(n_wells=64, bridge_size=16, window_size=32, recalled_max=16)

    pool = SGFSessionPool(
        num_kv_heads=2,
        head_dim=head_dim,
        inv_freq=inv_freq,
        sgf_config=cfg,
        device=device,
        dtype=torch.bfloat16,
        anchor_target=8,
        preallocate_slots=False,
    )
    impl = SGFAttentionImpl(
        num_heads=8,
        head_size=head_dim,
        scale=1.0 / math.sqrt(head_dim),
        num_kv_heads=2,
        pool=pool,
        layer_idx=0,
    )

    # Prefill past anchor + window (8 + 32 = 40) so gist wells are active, then run 1 decode step
    q_p = torch.randn(96, 8, head_dim, device=device, dtype=torch.bfloat16) * 0.25
    k_p = torch.randn(96, 2, head_dim, device=device, dtype=torch.bfloat16) * 0.25
    v_p = torch.randn(96, 2, head_dim, device=device, dtype=torch.bfloat16) * 0.25
    impl.forward(None, q_p, k_p, v_p, None, SimpleNamespace(req_ids=["old"], query_lens=[96]))

    q_1 = torch.randn(1, 8, head_dim, device=device, dtype=torch.bfloat16) * 0.25
    k_1 = torch.randn(1, 2, head_dim, device=device, dtype=torch.bfloat16) * 0.25
    v_1 = torch.randn(1, 2, head_dim, device=device, dtype=torch.bfloat16) * 0.25
    impl.forward(None, q_1, k_1, v_1, None, SimpleNamespace(req_ids=["old"], query_lens=[1]))

    ly_old = pool.get_or_create(0, "old")
    old_ptrs = (
        ly_old.mass.data_ptr(),
        ly_old.attn_ema.data_ptr(),
        ly_old.monopoly_steps.data_ptr(),
        ly_old.valid_mask.data_ptr(),
    )
    old_mass_shape = tuple(ly_old.mass.shape)
    assert pool._mono_cache_key == ((old_ptrs,), (8,))
    assert int(pool.mono_ptrs_gpu[0, 0].item()) == old_ptrs[0]

    # Release request: `_mono_cache_key` must be cleared immediately
    del ly_old
    pool.release_request("old")
    assert pool._mono_cache_key is None

    # Hold same-bin tensors in the CUDA caching allocator so the new layer gets distinct addresses
    _blockers = [torch.empty(old_mass_shape, dtype=torch.float32, device=device) for _ in range(4)]

    impl.forward(None, q_p, k_p, v_p, None, SimpleNamespace(req_ids=["new"], query_lens=[96]))
    impl.forward(None, q_1, k_1, v_1, None, SimpleNamespace(req_ids=["new"], query_lens=[1]))

    ly_new = pool.get_or_create(0, "new")
    new_ptrs = (
        ly_new.mass.data_ptr(),
        ly_new.attn_ema.data_ptr(),
        ly_new.monopoly_steps.data_ptr(),
        ly_new.valid_mask.data_ptr(),
    )
    assert new_ptrs != old_ptrs
    assert pool._mono_cache_key == ((new_ptrs,), (8,))
    assert int(pool.mono_ptrs_gpu[0, 0].item()) == new_ptrs[0]
    assert int(pool.mono_ptrs_gpu[0, 1].item()) == new_ptrs[1]
    assert float(ly_new.attn_ema.sum().item()) > 0.0
    assert len(_blockers) == 4
