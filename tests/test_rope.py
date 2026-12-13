"""Gate 1 acceptance tests for SGFConfig and float-position RoPE algebra."""

from __future__ import annotations

import pytest
import torch

from sgf.config import SGFConfig, SGFHeuristicsConfig
from sgf.rope import apply_rope_pos, composed_rope_shift, invert_rope_pos


def _make_inv_freq(rotary_dim: int, base: float = 10000.0) -> torch.Tensor:
    idx = torch.arange(0, rotary_dim, 2, dtype=torch.float64)
    return (1.0 / (base ** (idx / rotary_dim))).to(dtype=torch.float32)


def test_config_defaults_match_spec() -> None:
    cfg = SGFConfig()
    assert cfg.n_wells == 384
    assert cfg.recalled_max == 192
    assert cfg.bridge_size == 64
    assert cfg.window_size == 384
    assert cfg.frame_span == 1024
    assert cfg.well_capacity == 448

    h = cfg.heuristics
    assert isinstance(h, SGFHeuristicsConfig)
    assert h.lambda_mass == 0.08
    assert h.lambda_attn == 2.0
    assert h.lambda_topic == 0.25
    assert h.sharpness_mass_ratio == 16.0
    assert h.monopoly_max_steps == 64


@pytest.mark.parametrize("rotary_fraction", [0.25, 0.5, 1.0])
@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-5), (torch.bfloat16, 5e-3)])
def test_rope_round_trip_precision(
    rotary_fraction: float,
    dtype: torch.dtype,
    tol: float,
) -> None:
    torch.manual_seed(42)
    head_dim = 128
    rotary_dim = int(head_dim * rotary_fraction)
    inv_freq = _make_inv_freq(rotary_dim, base=1_000_000.0)

    # Test arbitrary float positions up to t = 1e7
    positions = torch.tensor(
        [0.0, 1.5, 42.25, 1023.75, 65536.125, 1_000_000.5, 10_000_000.0],
        dtype=torch.float64,
    )
    # Unit-scale keys (comparable to RMSNorm'd transformer keys)
    k_pre = (torch.randn(4, len(positions), head_dim, dtype=torch.float32) * 0.25).to(dtype=dtype)

    k_post = apply_rope_pos(k_pre, positions, inv_freq)
    k_rec = invert_rope_pos(k_post, positions, inv_freq)

    assert k_post.dtype == dtype
    assert k_rec.dtype == dtype

    max_err = (k_pre.float() - k_rec.float()).abs().max().item()
    assert max_err < tol, f"Round-trip max error {max_err} >= {tol}"

    # Non-rotated tail dimensions must be bit-identical
    if rotary_dim < head_dim:
        assert torch.equal(k_pre[..., rotary_dim:], k_post[..., rotary_dim:])
        assert torch.equal(k_pre[..., rotary_dim:], k_rec[..., rotary_dim:])


@pytest.mark.parametrize("rotary_fraction", [0.25, 0.5, 1.0])
def test_composed_rope_shift_precision(rotary_fraction: float) -> None:
    torch.manual_seed(123)
    head_dim = 128
    rotary_dim = int(head_dim * rotary_fraction)
    inv_freq = _make_inv_freq(rotary_dim, base=1_000_000.0)

    t1 = torch.tensor([10.0, 500.25, 128_000.5, 5_000_000.0], dtype=torch.float64)
    t2 = torch.tensor([128.0, 612.75, 900.125, 1024.0], dtype=torch.float64)

    k_pre = torch.randn(2, len(t1), head_dim, dtype=torch.float32)
    k_t1 = apply_rope_pos(k_pre, t1, inv_freq)
    k_t2_direct = apply_rope_pos(k_pre, t2, inv_freq)
    k_t2_shifted = composed_rope_shift(k_t1, t1, t2, inv_freq)

    max_err = (k_t2_direct - k_t2_shifted).abs().max().item()
    assert max_err < 1e-5, f"Composed shift max error {max_err} >= 1e-5"
