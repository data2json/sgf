"""Tests for the async multi-turn TRL GRPOTrainer rollout wrapper."""

from __future__ import annotations

import asyncio
import math
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn
from transformers import PretrainedConfig

from sgf.config import SGFConfig, SGFHeuristicsConfig
from sgf.trl_grpo import (
    EnvStepResult,
    SGFGRPORolloutConfig,
    SGFGRPORolloutWrapper,
    make_env_reward_func,
)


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
                else:
                    idx = (hash(tok) % 250) + 1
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


class _MockDecoderLayer(nn.Module):
    def __init__(self, hidden: int = 32) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.proj(x)
        return out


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
        # Keep non-EOS logits finite and above EOS so mock episodes run all requested tokens
        logits[..., 0] = -1e4
        return SimpleNamespace(logits=logits)


def test_async_multiturn_rollout_contract_concurrency_and_hook_cleanup() -> None:
    """Verify TRL rollout_func contract, async env overlap, env_mask, logprobs, and hook cleanup."""
    torch.manual_seed(0)
    tok = _SimpleTokenizer()
    model = _MockHybridCausalLM()
    model.train(True)  # Simulate active training mode inside GRPOTrainer

    in_flight = 0
    max_in_flight = 0

    async def env_step(
        episode_idx: int, turn_idx: int, assistant_text: str, prompt: Any
    ) -> EnvStepResult:
        nonlocal in_flight, max_in_flight
        del assistant_text, prompt
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        await asyncio.sleep(0.05)
        in_flight -= 1
        if turn_idx == 0:
            return EnvStepResult(
                observation=(
                    f"Tool output for episode {episode_idx}: key_val = {1000 + episode_idx}."
                ),
                done=False,
                reward=0.25,
            )
        return EnvStepResult(
            observation="Episode complete.",
            done=True,
            reward=1.0 + 0.1 * episode_idx,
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
    )
    wrapper = SGFGRPORolloutWrapper(env_step_fn=env_step, config=cfg)
    mock_trainer = SimpleNamespace(model=model, processing_class=tok)

    prompts = [f"Solve task {i} using the tool." for i in range(4)]
    out = wrapper(prompts, mock_trainer)

    # Confirm multiple async environment steps genuinely overlapped in flight
    assert max_in_flight >= 2, f"Expected concurrent async env overlap, got max={max_in_flight}"

    # TRL 1.15.0 required & optional keys
    for key in ("prompt_ids", "completion_ids", "logprobs", "env_mask", "env_rewards", "num_turns"):
        assert key in out
        assert len(out[key]) == 4

    for i in range(4):
        c_ids = out["completion_ids"][i]
        lps = out["logprobs"][i]
        mask = out["env_mask"][i]
        assert len(c_ids) == len(lps) == len(mask)
        assert out["num_turns"][i] == 2
        assert math.isclose(out["env_rewards"][i], 1.25 + 0.1 * i, rel_tol=1e-5)

        # Exactly 8 assistant tokens (4 per turn) with finite <= 0 logprobs
        assert sum(mask) == 8
        # Environment observation tokens must be present and masked with 0 and 0.0 logprob
        assert any(m == 0 for m in mask)
        for m, lp in zip(mask, lps, strict=True):
            if m == 1:
                assert math.isfinite(lp) and lp <= 0.0
            else:
                assert lp == 0.0

    # Reward func helper works cleanly with TRL's extra_fields forwarding
    reward_fn = make_env_reward_func()
    rewards = reward_fn(completions=[""] * 4, env_rewards=out["env_rewards"])
    assert rewards == out["env_rewards"]

    # Training mode restored & zero leftover forward hooks on model layers
    assert model.training is True
    for layer in model.model.layers:
        assert len(layer._forward_hooks) == 0
        assert len(layer._forward_pre_hooks) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Qwen3.5 smoke test")
def test_qwen35_08b_trl_grpo_rollout_smoke() -> None:
    """Smoke test SGFGRPORolloutWrapper on Qwen/Qwen3.5-0.8B with 2 async multi-turn episodes."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = "Qwen/Qwen3.5-0.8B"
    tok = AutoTokenizer.from_pretrained(model_id)
    model: Any = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
    model = model.to("cuda").eval()

    async def env_step(ep: int, turn: int, assistant_text: str, prompt: Any) -> EnvStepResult:
        del assistant_text, prompt
        await asyncio.sleep(0.01)
        if turn == 0:
            return EnvStepResult(
                observation=f"Database record: secret_pin for user_{ep} is {7000 + ep}.",
                done=False,
                reward=0.0,
            )
        return EnvStepResult(observation="Done.", done=True, reward=1.0)

    cfg = SGFGRPORolloutConfig(
        max_turns=2,
        max_new_tokens_per_turn=16,
        temperature=0.0,
        max_concurrent_envs=2,
        turn_format="chatml",
        disable_thinking=True,
    )
    wrapper = SGFGRPORolloutWrapper(env_step_fn=env_step, config=cfg)
    mock_trainer = SimpleNamespace(model=model, processing_class=tok)

    out = wrapper(["Look up user_0's pin.", "Look up user_1's pin."], mock_trainer)
    assert len(out["completion_ids"]) == 2
    for i in range(2):
        assert len(out["completion_ids"][i]) == len(out["logprobs"][i]) == len(out["env_mask"][i])
        assert sum(out["env_mask"][i]) > 0
        assert any(m == 0 for m in out["env_mask"][i])
        assert out["env_rewards"][i] == 1.0
    # Zero leftover hooks on Qwen3.5 decoder layers
    for layer in model.model.layers:
        assert len(layer._forward_hooks) == 0
        assert len(layer._forward_pre_hooks) == 0
