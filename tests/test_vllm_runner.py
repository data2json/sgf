"""Unit tests for vLLM Stage 2 capture, single-chunk/batched injection guards, and SGFVLLMRunner."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from sgf.config import SGFConfig
from sgf.orbital_store import OrbitalRecord
from sgf.vllm_backend import (
    _ACTIVE_SGF_IMPLS,
    SGFAttentionImpl,
    SGFSessionPool,
    begin_rehydration_capture,
    clear_vllm_recalled_pool,
    end_rehydration_capture,
    set_vllm_recalled_pool,
)
from sgf.vllm_runner import SGFVLLMRunner


def _make_impl(device: torch.device) -> SGFAttentionImpl:
    cfg = SGFConfig(
        window_size=64,
        bridge_size=16,
        recalled_max=32,
        n_wells=64,
    )
    pool = SGFSessionPool(
        sgf_config=cfg,
        num_kv_heads=2,
        head_dim=64,
        inv_freq=torch.ones(32, device=device),
        dtype=torch.float32,
        device=device,
    )
    return SGFAttentionImpl(
        num_heads=4,
        head_size=64,
        scale=64**-0.5,
        num_kv_heads=2,
        layer_idx=0,
        pool=pool,
    )


def test_single_chunk_prompt_injects_recalled_before_first_token() -> None:
    """A single-chunk prompt (total_tokens == 0) must inject [recalled pool] before SDPA."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    impl = _make_impl(device)
    _ACTIVE_SGF_IMPLS.clear()
    _ACTIVE_SGF_IMPLS.append(impl)
    try:
        q = torch.randn(32, 4, 64, device=device)
        k = torch.randn(32, 2, 64, device=device)
        v = torch.randn(32, 2, 64, device=device)
        rec_k = torch.randn(2, 8, 64, device=device)
        rec_v = torch.randn(2, 8, 64, device=device)
        set_vllm_recalled_pool([(rec_k, rec_v)], inject_at_token=16)

        meta = SimpleNamespace(req_ids=["req_single"], query_lens=[32])
        kv_dummy = torch.zeros(1, device=device)
        out = impl.forward(None, q, k, v, kv_dummy, meta)

        assert out.shape == (32, 4, 64)
        assert torch.isfinite(out).all()
        layer = impl.pool.get_or_create(0, "req_single")
        assert layer.recalled_len == 8
        assert impl._pending_recalled is None
    finally:
        clear_vllm_recalled_pool()
        _ACTIVE_SGF_IMPLS.clear()


def test_concurrent_batch_raises_on_capture_and_pending_recalled() -> None:
    """Capture mode and _pending_recalled must fail loudly if num_reqs > 1."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    impl = _make_impl(device)
    _ACTIVE_SGF_IMPLS.clear()
    _ACTIVE_SGF_IMPLS.append(impl)
    try:
        q = torch.randn(16, 4, 64, device=device)
        k = torch.randn(16, 2, 64, device=device)
        v = torch.randn(16, 2, 64, device=device)
        meta_2 = SimpleNamespace(req_ids=["r1", "r2"], query_lens=[8, 8])
        kv_dummy = torch.zeros(1, device=device)

        begin_rehydration_capture(2, 6)
        try:
            with pytest.raises(RuntimeError, match="isolated single-request batch"):
                impl.forward(None, q, k, v, kv_dummy, meta_2)
        finally:
            end_rehydration_capture()

        rec_k = torch.randn(2, 4, 64, device=device)
        rec_v = torch.randn(2, 4, 64, device=device)
        set_vllm_recalled_pool([(rec_k, rec_v)], inject_at_token=1)
        with pytest.raises(RuntimeError, match="requires num_reqs == 1"):
            impl.forward(None, q, k, v, kv_dummy, meta_2)
    finally:
        clear_vllm_recalled_pool()
        _ACTIVE_SGF_IMPLS.clear()


class _FakeTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [i + 1 for i, _ in enumerate(text.split())]

    def apply_chat_template(
        self,
        msgs: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        return " ".join(m["content"] for m in msgs)


class _FakeLLM:
    def __init__(self) -> None:
        self._tok = _FakeTokenizer()

    def get_tokenizer(self) -> _FakeTokenizer:
        return self._tok

    def generate(self, prompts: Any, sampling_params: Any, use_tqdm: bool = False) -> list[Any]:
        # Does not populate _REHYDRATE_CAPTURED_KV, simulating a partial/failed capture
        return [SimpleNamespace(outputs=[SimpleNamespace(text="ok", token_ids=[1])])]


def test_vllm_runner_fails_loudly_when_multiprocessing_or_partial_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SGFVLLMRunner must raise on empty active impls (MP enabled) or incomplete Stage 2 capture."""
    import sys

    fake_vllm = SimpleNamespace(SamplingParams=lambda **kw: kw)
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)

    runner = SGFVLLMRunner(llm=_FakeLLM(), sgf_config=SGFConfig(enable_orbital=True))
    _ACTIVE_SGF_IMPLS.clear()
    try:
        with pytest.raises(RuntimeError, match="VLLM_ENABLE_V1_MULTIPROCESSING=0"):
            runner.ask_document("Some body text.", question="What is the code?")

        # Register 1 active impl, then trigger _rehydrate_candidates_vllm with a no-op LLM
        device = torch.device("cpu")
        _ACTIVE_SGF_IMPLS.append(_make_impl(device))
        rec = OrbitalRecord(
            record_id=1,
            true_token_pos=10,
            turn_id=1,
            statement_text="The secret code is ALPHA-42.",
            preceding_128tok_text="",
            turn_excerpt="The secret code is ALPHA-42.",
            created_ts=0.0,
            entity_keys=("alpha",),
            entity_attr_key=("alpha", "code"),
            is_active=True,
            supersedes_id=None,
            mean_nll=3.0,
            max_nll=4.0,
            token_count=6,
        )
        with pytest.raises(RuntimeError, match="Incomplete Stage 2 KV capture"):
            runner._rehydrate_candidates_vllm([(rec, 1.0)])
    finally:
        clear_vllm_recalled_pool()
        _ACTIVE_SGF_IMPLS.clear()
        runner.close()


def test_single_chunk_bulk_prefill_with_recalled_preserves_pre_rope_keys() -> None:
    """Single-chunk bulk prefill (q_len > anchor + window) with recalled memory must store
    exact pre-RoPE keys in anchor and window, not keys rotated by recalled_len.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    head_dim = 64
    inv_freq = 1.0 / (10_000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    inv_freq = inv_freq.to(device=device)

    cfg = SGFConfig(
        window_size=512,
        bridge_size=64,
        recalled_max=64,
        n_wells=128,
    )
    pool = SGFSessionPool(
        sgf_config=cfg,
        num_kv_heads=2,
        head_dim=head_dim,
        inv_freq=inv_freq,
        dtype=torch.float32,
        device=device,
        anchor_target=64,
    )
    impl = SGFAttentionImpl(
        num_heads=4,
        head_size=head_dim,
        scale=head_dim**-0.5,
        num_kv_heads=2,
        layer_idx=0,
        pool=pool,
    )
    _ACTIVE_SGF_IMPLS.clear()
    _ACTIVE_SGF_IMPLS.append(impl)
    try:
        q_len = 640  # > anchor_target (64) + window_size (512) = 576 -> enters bulk prefill path
        r_len = 16
        torch.manual_seed(7)
        q_post = torch.randn(q_len, 4, head_dim, device=device)
        k_pre_true = torch.randn(2, q_len, head_dim, device=device)
        k_post = k_pre_true.clone()
        pool.apply_rope_inplace_int(k_post, 0, q_len)
        k_post_qhd = k_post.transpose(0, 1).contiguous()
        v = torch.randn(q_len, 2, head_dim, device=device)

        rec_k = torch.randn(2, r_len, head_dim, device=device)
        rec_v = torch.randn(2, r_len, head_dim, device=device)
        set_vllm_recalled_pool([(rec_k, rec_v)], inject_at_token=1)

        meta = SimpleNamespace(req_ids=["req_bulk"], query_lens=[q_len])
        kv_dummy = torch.zeros(1, device=device)
        out = impl.forward(None, q_post, k_post_qhd, v, kv_dummy, meta)

        assert out.shape == (q_len, 4, head_dim)
        assert torch.isfinite(out).all()
        layer = impl.pool.get_or_create(0, "req_bulk")
        assert layer.recalled_len == r_len
        assert layer.total_tokens == q_len
        assert torch.allclose(layer.anchor_k[:, :64, :], k_pre_true[:, :64, :], atol=1e-4)
        assert torch.allclose(layer.window_k[:, :512, :], k_pre_true[:, 128:640, :], atol=1e-4)

        # Follow-up decode step must also succeed cleanly
        q_dec = torch.randn(1, 4, head_dim, device=device)
        k_dec = torch.randn(1, 2, head_dim, device=device)
        v_dec = torch.randn(1, 2, head_dim, device=device)
        meta_dec = SimpleNamespace(req_ids=["req_bulk"], query_lens=[1])
        out_dec = impl.forward(None, q_dec, k_dec, v_dec, kv_dummy, meta_dec)
        assert out_dec.shape == (1, 4, head_dim)
        assert torch.isfinite(out_dec).all()
    finally:
        clear_vllm_recalled_pool()
        _ACTIVE_SGF_IMPLS.clear()


def test_optional_the_and_three_step_superseding_chain() -> None:
    """_OF_IS_RE must match without leading 'the', and A -> B -> C must retire both A and B."""
    from sgf.orbital_store import OrbitalStore, extract_entity_and_attr

    ea1, _ = extract_entity_and_attr("Launch code of Apollo is X1.")
    ea2, _ = extract_entity_and_attr("Launch code of Apollo is X2.")
    ea3, _ = extract_entity_and_attr("The launch code of Apollo is now X3.")
    assert ea1 == ("apollo", "launch_code")
    assert ea2 == ea1
    assert ea3 == ea1

    store = OrbitalStore()
    tok = _FakeTokenizer()
    try:
        nll = torch.full((64,), 4.0, dtype=torch.float32)
        r1 = store.ingest_text("Launch code of Apollo is X1.", nll, 0, 1, tok)[0]
        r2 = store.ingest_text("Launch code of Apollo is X2.", nll, 20, 2, tok)[0]
        r3 = store.ingest_text("The launch code of Apollo is now X3.", nll, 40, 3, tok)[0]
        assert not store.meta[r1.record_id].is_active
        assert not store.meta[r2.record_id].is_active
        assert store.meta[r3.record_id].is_active

        # Verify A -> B -> C filtering drops BOTH A (r1) and B (r2), keeping only C (r3)
        cands = [
            (store.get_record(r1.record_id), 1.0),
            (store.get_record(r2.record_id), 1.0),
            (r3, 1.0),
        ]
        active_ea_keys = {
            rec.entity_attr_key
            for rec, _ in cands
            if rec.is_active and rec.entity_attr_key is not None
        }
        filtered = [
            rec
            for rec, _ in cands
            if rec.is_active
            or (rec.entity_attr_key is None or rec.entity_attr_key not in active_ea_keys)
        ]
        assert [r.record_id for r in filtered] == [r3.record_id]
    finally:
        store.close()
