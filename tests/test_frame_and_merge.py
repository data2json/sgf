"""Gate 2 acceptance tests for frame invariants, mass conservation, and zero CUDA syncs."""

from __future__ import annotations

import pytest
import torch

from sgf.config import SGFConfig
from sgf.field import SGFFieldLayer, build_sink_token_lut, compute_gist_frame_positions


@pytest.mark.parametrize("total_tokens", [1_000, 4_096, 32_768, 262_144, 1_000_000, 10_000_000])
@pytest.mark.parametrize("n_active", [1, 2, 16, 128, 384])
def test_frame_position_invariants_fuzz(total_tokens: int, n_active: int) -> None:
    """Verify g_far <= x_0 < ... < x_{n-1} <= g_near and min gap >= gap - 1e-5 up to L=10M."""
    torch.manual_seed(total_tokens + n_active)
    h_kv = 4
    cap = 448
    anchor_len = 32
    recalled_len = 64
    bridge_len = 32
    window_len = 384
    frame_span = 1024

    # Construct random true positions in [anchor_len, total_tokens - window_len - bridge_len]
    max_pos = max(anchor_len + 1, total_tokens - window_len - bridge_len)
    pos = torch.zeros((h_kv, cap), dtype=torch.float32)
    valid = torch.zeros((h_kv, cap), dtype=torch.bool)

    for h in range(h_kv):
        perm = torch.randperm(cap)[:n_active]
        valid[h, perm] = True
        # Include clustered / duplicate positions to stress-test the cummax gap pass
        raw_p = torch.rand(n_active) * (max_pos - anchor_len) + anchor_len
        if n_active >= 4:
            raw_p[:3] = raw_p[0]  # deliberate ties
        pos[h, perm] = raw_p

    x_frame = compute_gist_frame_positions(
        pos=pos,
        valid_mask=valid,
        total_tokens=total_tokens,
        anchor_len=anchor_len,
        recalled_len=recalled_len,
        bridge_len=bridge_len,
        window_len=window_len,
        frame_span=frame_span,
    )

    if total_tokens <= anchor_len + frame_span:
        # Identity regime
        assert torch.allclose(x_frame[valid], pos[valid])
        return

    t_tail = recalled_len + bridge_len + window_len
    g_far = float(anchor_len)
    g_near = float(anchor_len + frame_span - t_tail - 1)
    expected_gap = min(1.0, (g_near - g_far) / max(n_active - 1, 1))

    for h in range(h_kv):
        vals = x_frame[h, valid[h]].sort().values
        assert vals.numel() == n_active
        assert vals[0].item() >= g_far - 1e-4
        assert vals[-1].item() <= g_near + 1e-4
        assert vals[-1].item() <= anchor_len + frame_span
        if n_active > 1:
            diffs = vals[1:] - vals[:-1]
            assert diffs.min().item() >= expected_gap - 1e-4


def test_mass_conservation_and_logit_bias_over_1000_absorptions() -> None:
    """Verify total non-sink token mass is strictly conserved across 1,000+ absorptions."""
    torch.manual_seed(7)
    cfg = SGFConfig(n_wells=64, bridge_size=16, enable_sink_filter=True)
    device = torch.device("cpu")
    sink_lut = build_sink_token_lut(vocab_size=100, sink_token_ids=[0, 1, 2], device=device)

    layer = SGFFieldLayer(
        num_kv_heads=2,
        head_dim=32,
        config=cfg,
        device=device,
        dtype=torch.float32,
        sink_token_lut=sink_lut,
    )

    expected_mass = 0.0
    pos_cursor = 0
    # 1000 absorptions of 8 tokens each -> 8000 tokens compressed into 64 wells
    for _ in range(1000):
        m = 8
        k = torch.randn(2, m, 32, dtype=torch.float32)
        v = torch.randn(2, m, 32, dtype=torch.float32)
        p = torch.arange(pos_cursor, pos_cursor + m, dtype=torch.float32)
        # Token 0 is sink, others are non-sink
        tids = torch.tensor([0, 5, 10, 15, 20, 25, 30, 35], dtype=torch.long)
        expected_mass += 7.0
        pos_cursor += m

        layer.absorb_tokens(k, v, p, tids)

    # Active wells must be <= N_wells
    active_counts = layer.valid_mask.sum(dim=-1)
    assert (active_counts <= cfg.n_wells).all()

    # Mass must be strictly conserved per head
    total_mass = layer.mass.sum(dim=-1)
    assert torch.allclose(total_mass, torch.full_like(total_mass, expected_mass), atol=1e-2)

    # Logit bias must equal +ln(M_i) for valid slots and -inf for invalid slots
    bias = layer.get_gist_logit_bias()
    valid_bias = bias[layer.valid_mask]
    expected_bias = torch.log(layer.mass[layer.valid_mask])
    assert torch.allclose(valid_bias, expected_bias, atol=1e-5)
    assert torch.isneginf(bias[~layer.valid_mask]).all()


def test_monopoly_release_resets_mass() -> None:
    cfg = SGFConfig(n_wells=8, bridge_size=4, enable_sink_filter=False)
    layer = SGFFieldLayer(
        num_kv_heads=1,
        head_dim=16,
        config=cfg,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    k = torch.randn(1, 4, 16)
    v = torch.randn(1, 4, 16)
    p = torch.arange(4, dtype=torch.float32)
    layer.absorb_tokens(k, v, p)

    # Artificially boost slot 0 mass
    layer.mass[0, 0] = 50.0
    monopoly_attn = torch.zeros_like(layer.mass)
    monopoly_attn[0, 0] = 0.9
    monopoly_attn[0, 1] = 0.1

    for _ in range(cfg.heuristics.monopoly_max_steps):
        layer.update_monopoly(monopoly_attn)

    # After monopoly_max_steps, slot 0 mass should be reset to 1.0
    assert layer.mass[0, 0].item() == pytest.approx(1.0)
    assert layer.monopoly_steps[0, 0].item() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton merge NN")
def test_triton_merge_nn_and_high_dim_hubness_mass_conservation() -> None:
    """Verify fused Triton merge-NN matches reference and conserves mass at D_h=256, C=448."""
    from sgf.heuristics import compute_merge_nearest_neighbors, compute_pairwise_merge_cost

    torch.manual_seed(37)
    device = torch.device("cuda")
    cfg = SGFConfig(n_wells=384, bridge_size=64, enable_sink_filter=False)
    layer = SGFFieldLayer(
        num_kv_heads=2,
        head_dim=256,
        config=cfg,
        device=device,
        dtype=torch.bfloat16,
    )
    # Seed 384 initial wells, then stream 200 x 64-token flushes (13,184 total tokens)
    k0 = torch.randn(2, 384, 256, device=device, dtype=torch.bfloat16)
    v0 = torch.randn(2, 384, 256, device=device, dtype=torch.bfloat16)
    p0 = torch.arange(384, device=device, dtype=torch.float32)
    layer.bulk_init_wells(k0, v0, p0)

    # Check exact agreement between Triton merge-NN and dense reference cost_sym.min(-1)
    nn_cost, nn_idx = compute_merge_nearest_neighbors(
        layer.kappa,
        layer.mass,
        layer.attn_ema,
        layer.topic_id,
        layer.valid_mask,
        cfg.heuristics,
    )
    ref_upper = compute_pairwise_merge_cost(
        layer.kappa,
        layer.mass,
        layer.attn_ema,
        layer.topic_id,
        layer.valid_mask,
        cfg.heuristics,
    )
    ref_sym = torch.minimum(ref_upper, ref_upper.transpose(-1, -2))
    ref_cost, ref_idx = ref_sym.min(dim=-1)
    assert torch.allclose(nn_cost[:2, :384], ref_cost[:2, :384], atol=1e-4)
    assert torch.equal(nn_idx[:2, :384], ref_idx[:2, :384])

    total_ingested = 384
    for step in range(200):
        kb = torch.randn(2, 64, 256, device=device, dtype=torch.bfloat16)
        vb = torch.randn(2, 64, 256, device=device, dtype=torch.bfloat16)
        pb = torch.arange(total_ingested, total_ingested + 64, device=device, dtype=torch.float32)
        layer.absorb_tokens(kb, vb, pb)
        total_ingested += 64
        assert (layer.valid_mask.sum(dim=-1) <= cfg.n_wells).all(), f"Overflow at step {step}"

    expected = torch.tensor([float(total_ingested), float(total_ingested)], device=device)
    assert torch.allclose(layer.mass.sum(dim=-1), expected, rtol=1e-4, atol=1e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for sync debug test")
def test_zero_cuda_host_device_syncs() -> None:
    """Confirm zero CUDA host-device syncs in absorb_tokens and frame mapping."""
    device = torch.device("cuda")
    cfg = SGFConfig(n_wells=64, bridge_size=16, enable_sink_filter=True)
    sink_lut = build_sink_token_lut(vocab_size=100, sink_token_ids=[0, 1], device=device)

    layer = SGFFieldLayer(
        num_kv_heads=2,
        head_dim=64,
        config=cfg,
        device=device,
        dtype=torch.bfloat16,
        sink_token_lut=sink_lut,
    )

    # Pre-allocate inputs outside sync debug mode
    k_batches = [torch.randn(2, 16, 64, device=device, dtype=torch.bfloat16) for _ in range(10)]
    v_batches = [torch.randn(2, 16, 64, device=device, dtype=torch.bfloat16) for _ in range(10)]
    p_batches = [
        torch.arange(i * 16, (i + 1) * 16, device=device, dtype=torch.float32) for i in range(10)
    ]
    t_batches = [torch.arange(16, device=device, dtype=torch.long) for _ in range(10)]
    attn_step = torch.rand(2, cfg.well_capacity, device=device, dtype=torch.float32)

    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        for k, v, p, t in zip(k_batches, v_batches, p_batches, t_batches, strict=True):
            layer.absorb_tokens(k, v, p, t)
            layer.total_tokens += 16
            _ = layer.get_gist_frame_positions()
            _ = layer.get_gist_logit_bias()
            layer.update_monopoly(attn_step)
    finally:
        torch.cuda.set_sync_debug_mode("default")


def test_enable_gist_false_leaves_wells_empty() -> None:
    """enable_gist=False drops evicted tokens instead of populating gist wells."""
    cfg = SGFConfig(n_wells=16, bridge_size=4, enable_gist=False)
    layer = SGFFieldLayer(
        num_kv_heads=2,
        head_dim=32,
        config=cfg,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    k = torch.randn(2, 4, 32, dtype=torch.float32)
    v = torch.randn(2, 4, 32, dtype=torch.float32)
    p = torch.arange(4, dtype=torch.float32)
    layer.bulk_init_wells(k, v, p)
    layer.absorb_tokens(k, v, p)
    assert not bool(layer.valid_mask.any())
    bias = layer.get_gist_logit_bias()
    assert bool(torch.isneginf(bias).all())
