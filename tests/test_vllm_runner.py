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
