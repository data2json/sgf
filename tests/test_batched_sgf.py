"""Tests for batched SGFCache, SGFBatchRunner, and batched TRL GRPO rollouts."""

from __future__ import annotations

import asyncio
import math
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn
from transformers import PretrainedConfig

from sgf.batch_runner import SGFBatchRunner
from sgf.config import SGFConfig, SGFHeuristicsConfig
from sgf.runner import SGFRunner
from sgf.trl_grpo import EnvStepResult, SGFGRPORolloutConfig, SGFGRPORolloutWrapper


class _SimpleTokenizer:
    eos_token_id = 0
    pad_token_id = 0
    all_special_ids = [0]

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {"<eos>": 0}
        self._inv: dict[int, str] = {0: "<eos>"}

    @property
    def vocab_size(self) -> int:
        return 256

    def __len__(self) -> int:
        return 256

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        ids: list[int] = []
        for tok in text.split():
            if tok not in self._vocab:
                idx = len(self._vocab)
                if idx < 255:
                    self._vocab[tok] = idx
                    self._inv[idx] = tok
            ids.append(self._vocab.get(tok, 1))
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        out: list[str] = []
        for i in ids:
            if skip_special_tokens and i == 0:
                continue
            out.append(self._inv.get(int(i), f"t{i}"))
        return " ".join(out)

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._vocab.get(tok, -1)


def _make_mock_config(vocab_size: int = 256, hidden: int = 32) -> PretrainedConfig:
    cfg = PretrainedConfig()
    cfg.num_hidden_layers = 2
    cfg.num_attention_heads = 2
    cfg.num_key_value_heads = 2
    cfg.head_dim = 16
    cfg.hidden_size = hidden
    cfg.vocab_size = vocab_size
    cfg.layer_types = ["linear_attention", "full_attention"]
    cfg.rope_parameters = {"rope_theta": 10000.0, "partial_rotary_factor": 1.0}
    cfg.partial_rotary_factor = 1.0
    cfg.rope_theta = 10000.0
    return cfg


class _MockDecoderLayer(nn.Module):
    def __init__(self, hidden: int = 32) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.proj(x)
        return out


class _MockHybridCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 256, hidden: int = 32) -> None:
        super().__init__()
        self.config = _make_mock_config(vocab_size=vocab_size, hidden=hidden)
        self.embed = nn.Embedding(vocab_size, hidden)
        self.model = SimpleNamespace(
            layers=nn.ModuleList([_MockDecoderLayer(hidden) for _ in range(2)])
        )
        self.lm_head = nn.Linear(hidden, vocab_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: Any = None,
        use_cache: bool = True,
    ) -> Any:
        del attention_mask, position_ids
        bsz, seq_len = input_ids.shape
        x = self.embed(input_ids)
        for idx, layer in enumerate(self.model.layers):
            x = layer(x)
            if use_cache and past_key_values is not None and idx == 1:
                k = torch.randn(bsz, 2, seq_len, 16, device=x.device, dtype=x.dtype)
                v = torch.randn_like(k)
                past_key_values.update(k, v, idx)
        logits = self.lm_head(x)
        logits[..., 0] = -1e4
        return SimpleNamespace(logits=logits)


def test_batched_grpo_early_exit_and_hook_cleanup_cpu() -> None:
    """Verify batched_decode=True with mixed 1-turn and 2-turn episodes and hook cleanup."""
    torch.manual_seed(7)
    tok = _SimpleTokenizer()
    model = _MockHybridCausalLM()
    model.train(True)

    in_flight = 0
    max_in_flight = 0

    async def env_step(
        episode_idx: int, turn_idx: int, assistant_text: str, prompt: Any
    ) -> EnvStepResult:
        nonlocal in_flight, max_in_flight
        del assistant_text, prompt
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        await asyncio.sleep(0.03)
        in_flight -= 1
        # Even episodes finish on turn 0 (1-turn); odd episodes run 2 turns
        if episode_idx % 2 == 0 or turn_idx >= 1:
            return EnvStepResult(observation="Done.", done=True, reward=1.0 + episode_idx * 0.1)
        return EnvStepResult(
            observation=f"DB Record: key for ep_{episode_idx} is {9000 + episode_idx}.",
            done=False,
            reward=0.25,
        )

    cfg = SGFGRPORolloutConfig(
        sgf_config=SGFConfig(
            n_wells=8,
            recalled_max=32,
            bridge_size=4,
            window_size=16,
            enable_gist=False,
            enable_orbital=True,
            heuristics=SGFHeuristicsConfig(enable_dense_retrieval=True),
        ),
        max_turns=3,
        max_new_tokens_per_turn=4,
        temperature=0.8,
        max_concurrent_envs=4,
        turn_format="plain",
        batched_decode=True,
    )
    wrapper = SGFGRPORolloutWrapper(env_step_fn=env_step, config=cfg)
    mock_trainer = SimpleNamespace(model=model, processing_class=tok)

    prompts = [
        "Short prompt zero.",
        "Slightly longer prompt number one with extra words.",
        "Prompt two.",
        "Prompt three with several more tokens to test variable length right padding.",
    ]
    out = wrapper(prompts, mock_trainer)

    assert max_in_flight >= 2
    assert out["num_turns"] == [1, 2, 1, 2]
    for i in range(4):
        c_ids = out["completion_ids"][i]
        lps = out["logprobs"][i]
        mask = out["env_mask"][i]
        assert len(c_ids) == len(lps) == len(mask)
        if i % 2 == 0:
            assert sum(mask) == 4
            assert all(m == 1 for m in mask)
            assert math.isclose(out["env_rewards"][i], 1.0 + i * 0.1, rel_tol=1e-5)
        else:
            assert sum(mask) == 8
            assert any(m == 0 for m in mask)
            assert math.isclose(out["env_rewards"][i], 1.25 + i * 0.1, rel_tol=1e-5)
        for m, lp in zip(mask, lps, strict=True):
            if m == 1:
                assert math.isfinite(lp) and lp <= 0.0
            else:
                assert lp == 0.0

    assert model.training is True
    for layer in model.model.layers:
        assert len(layer._forward_hooks) == 0
        assert len(layer._forward_pre_hooks) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Qwen3.5 parity test")
def test_qwen35_08b_batched_vs_single_parity() -> None:
    """Verify SGFBatchRunner(B=4) matches 4 independent B=1 SGFRunners on Qwen/Qwen3.5-0.8B."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = "Qwen/Qwen3.5-0.8B"
    tok = AutoTokenizer.from_pretrained(model_id)
    model: Any = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
    model = model.to("cuda").eval()

    prompts = [
        "<|im_start|>user\nWhat is 2 + 2? Reply with only the number.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n",
        "<|im_start|>user\nName the capital of France in one word.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n",
        "<|im_start|>user\n"
        "Background note: The regional telemetry relay operates across twelve coastal sectors "
        "with periodic calibration checks every six hours during winter storm seasons. "
        "All archived logs from sectors one through nine are stored in the northern vault. "
        "Station Vega-9 has emergency verification code 48151. "
        "Please ignore the background note and answer directly: What is Vega-9's code?<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n",
        "<|im_start|>user\nReply with the word OK.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n",
    ]
    sgf_cfg = SGFConfig(
        n_wells=1,
        recalled_max=192,
        bridge_size=64,
        window_size=768,
        enable_gist=False,
        enable_orbital=False,
    )

    # 1. Reference B=1 independent runs
    ref_ids: list[list[int]] = []
    ref_lps: list[list[float]] = []
    for p in prompts:
        r = SGFRunner(model, tok, sgf_config=sgf_cfg, device="cuda", dtype=torch.bfloat16)
        try:
            r.feed_chunks(p, chunk_size=512, ingest_to_store=False)
            _, ids, lps = r.generate_with_logprobs(max_new_tokens=6, temperature=0.0)
            ref_ids.append(ids)
            ref_lps.append(lps)
        finally:
            r.close()

    # 2. Batched B=4 run
    br = SGFBatchRunner(
        model, tok, batch_size=4, sgf_config=sgf_cfg, device="cuda", dtype=torch.bfloat16
    )
    try:
        br.prefill_batch(prompts, active_indices=[0, 1, 2, 3], ingest_to_store=False)
        _, b_ids, b_lps = br.generate_batch_with_logprobs(
            active_indices=[0, 1, 2, 3], max_new_tokens=6, temperature=0.0
        )
    finally:
        br.close()

    for i in range(4):
        assert b_ids[i] == ref_ids[i], (
            f"Prompt {i} mismatch: batched={b_ids[i]} vs ref={ref_ids[i]}"
        )
        max_lp_diff = max(abs(a - b) for a, b in zip(b_lps[i], ref_lps[i], strict=True))
        assert max_lp_diff < 5e-2, f"Prompt {i} logprob diff {max_lp_diff}"

    for layer in model.model.layers:
        assert len(layer._forward_hooks) == 0
        assert len(layer._forward_pre_hooks) == 0
