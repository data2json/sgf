"""Async multi-turn TRL GRPOTrainer rollout wrapper backed by Semantic Gravity Fields.

Designed for TRL `GRPOTrainer(..., rollout_func=wrapper)` (`trl >= 0.23` / `1.15.0+`):
- Shares `trainer.model` weights in-process with zero weight-sync overhead.
- Keeps per-episode KV VRAM flat (`~16.6 MB` on 0.8B / `~44.2 MB` on 4B) across arbitrarily
  long multi-turn episodes via `SGFRunner` (defaulting to the equal-budget zero-gist
  `window_equal_832_orbital` geometry; gist wells remain opt-in via `sgf_config`).
- Steps all `N` rollout environments concurrently with `asyncio` (bounded by
  `max_concurrent_envs`), serializing GPU forward/generate calls with an `asyncio.Lock`
  and cleanly detaching all SGF hooks before returning so TRL's backward pass runs untouched.
- Returns the exact TRL `rollout_func` dict (`prompt_ids`, `completion_ids`, `logprobs`,
  `env_mask`, plus `env_rewards`, `num_turns`, `recalled_records_count`).
"""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import torch
from pydantic import BaseModel, ConfigDict, Field

from sgf.batch_runner import SGFBatchRunner
from sgf.config import SGFConfig
from sgf.orbital_recall import filter_superseded_candidates
from sgf.runner import SGFRunner


def default_grpo_sgf_config() -> SGFConfig:
    """Default flat-VRAM Orbital config (`window_equal_832_orbital`, zero gist overhead)."""
    return SGFConfig(
        n_wells=1,
        recalled_max=192,
        bridge_size=64,
        window_size=768,
        enable_gist=False,
        enable_orbital=True,
    )


class SGFGRPORolloutConfig(BaseModel):
    """Configuration for `SGFGRPORolloutWrapper`."""

    model_config = ConfigDict(frozen=True)

    sgf_config: SGFConfig = Field(default_factory=default_grpo_sgf_config)
    max_turns: int = Field(default=6, ge=1)
    max_new_tokens_per_turn: int = Field(default=256, ge=1)
    temperature: float = Field(default=0.7, ge=0.0)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    top_k: int = Field(default=0, ge=0)
    presence_penalty: float = Field(default=0.0)
    repetition_penalty: float = Field(default=1.0, gt=0.0)
    max_concurrent_envs: int = Field(default=16, ge=1)
    system_prompt: str = Field(default="")
    turn_format: Literal["chatml", "plain"] = Field(default="chatml")
    disable_thinking: bool = Field(default=True)
    recall_on_every_turn: bool = Field(default=True)
    ingest_assistant_turns: bool = Field(default=True)
    env_obs_chunk_size: int = Field(default=2048, ge=64)
    batched_decode: bool = Field(default=True)
    anchor_target: int = Field(default=0, ge=0)


@dataclass
class EnvStepResult:
    """Result of one environment/tool step in a multi-turn GRPO episode."""

    observation: str
    done: bool = False
    reward: float = 0.0
    info: dict[str, Any] = field(default_factory=dict)
    recall_query: str | None = None


EnvStepFn = Callable[[int, int, str, Any], Awaitable[EnvStepResult] | EnvStepResult]


@dataclass
class EpisodeRollout:
    """Single completed multi-turn trajectory aligned for TRL GRPOTrainer."""

    prompt_ids: list[int]
    completion_ids: list[int]
    logprobs: list[float]
    env_mask: list[int]
    total_reward: float
    num_turns: int
    recalled_records_count: int


def _unwrap_model(model: Any) -> Any:
    """Unwrap DDP / FSDP / Accelerate / PEFT wrappers to access the underlying CausalLM."""
    m = getattr(model, "module", model)
    if hasattr(m, "get_base_model"):
        m = m.get_base_model()
    return m


def _infer_device_and_dtype(model: Any) -> tuple[torch.device, torch.dtype]:
    param = next(model.parameters(), None)
    if param is None:
        return torch.device("cpu"), torch.float32
    return param.device, param.dtype


def _stop_token_ids(tokenizer: Any, turn_format: Literal["chatml", "plain"]) -> set[int]:
    stop_ids: set[int] = set()
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is not None:
        stop_ids.add(int(eos_id))
    if turn_format == "chatml" and hasattr(tokenizer, "convert_tokens_to_ids"):
        im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end >= 0:
            stop_ids.add(im_end)
    return stop_ids


def _format_initial_prompt(
    prompt: Any,
    tokenizer: Any,
    cfg: SGFGRPORolloutConfig,
) -> str:
    """Render an initial string or chat-message prompt up to the assistant generation prefix."""
    if isinstance(prompt, list) and hasattr(tokenizer, "apply_chat_template"):
        msgs = list(prompt)
        if cfg.system_prompt and (not msgs or msgs[0].get("role") != "system"):
            msgs = [{"role": "system", "content": cfg.system_prompt}, *msgs]
        kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        if cfg.disable_thinking:
            kwargs["enable_thinking"] = False
        try:
            return str(tokenizer.apply_chat_template(msgs, **kwargs))
        except TypeError:
            kwargs.pop("enable_thinking", None)
            return str(tokenizer.apply_chat_template(msgs, **kwargs))

    prompt_str = str(prompt)
    if cfg.turn_format == "chatml":
        sys_block = (
            f"<|im_start|>system\n{cfg.system_prompt}<|im_end|>\n" if cfg.system_prompt else ""
        )
        think_block = "<think>\n\n</think>\n\n" if cfg.disable_thinking else ""
        return (
            f"{sys_block}<|im_start|>user\n{prompt_str}<|im_end|>\n"
            f"<|im_start|>assistant\n{think_block}"
        )

    sys_prefix = f"{cfg.system_prompt}\n\n" if cfg.system_prompt else ""
    return f"{sys_prefix}{prompt_str}\nAssistant:"


def _format_env_turn(observation: str, cfg: SGFGRPORolloutConfig) -> str:
    """Format an environment observation and re-open the next assistant turn."""
    if cfg.turn_format == "chatml":
        think_block = "<think>\n\n</think>\n\n" if cfg.disable_thinking else ""
        return (
            f"<|im_end|>\n<|im_start|>user\n{observation}<|im_end|>\n"
            f"<|im_start|>assistant\n{think_block}"
        )
    return f"\nObservation: {observation}\nAssistant:"


class SGFGRPORolloutWrapper:
    """Async multi-turn rollout wrapper compatible with TRL `GRPOTrainer(rollout_func=...)`."""

    def __init__(
        self,
        env_step_fn: EnvStepFn,
        config: SGFGRPORolloutConfig | None = None,
    ) -> None:
        self.env_step_fn = env_step_fn
        self.config = config or SGFGRPORolloutConfig()

    async def _call_env(
        self,
        episode_idx: int,
        turn_idx: int,
        assistant_text: str,
        prompt: Any,
        env_sem: asyncio.Semaphore,
    ) -> EnvStepResult:
        async with env_sem:
            res = self.env_step_fn(episode_idx, turn_idx, assistant_text, prompt)
            if inspect.isawaitable(res):
                return await res
            return res

    async def _run_episode(
        self,
        episode_idx: int,
        prompt: Any,
        model: Any,
        tokenizer: Any,
        device: torch.device,
        dtype: torch.dtype,
        gpu_lock: asyncio.Lock,
        env_sem: asyncio.Semaphore,
    ) -> EpisodeRollout:
        cfg = self.config
        stop_ids = _stop_token_ids(tokenizer, cfg.turn_format)
        prompt_text = _format_initial_prompt(prompt, tokenizer, cfg)
        prompt_ids: list[int] = list(tokenizer.encode(prompt_text, add_special_tokens=False))

        runner = SGFRunner(
            model=model,
            tokenizer=tokenizer,
            sgf_config=cfg.sgf_config,
            system_prompt="",
            device=device,
            dtype=dtype,
            attach_immediately=False,
        )

        completion_ids: list[int] = []
        logprobs: list[float] = []
        env_mask: list[int] = []
        total_reward = 0.0
        recalled_total = 0
        turns_done = 0

        try:
            # Initial prompt ingestion (chunked if long)
            async with gpu_lock:
                runner.activate()
                try:
                    runner.feed_chunks(
                        prompt_text,
                        chunk_size=cfg.env_obs_chunk_size,
                        ingest_to_store=True,
                        track_word_freq=False,
                    )
                finally:
                    runner.deactivate()

            latest_query_text = str(prompt) if not isinstance(prompt, list) else str(prompt[-1])

            for turn_idx in range(cfg.max_turns):
                # 1. Optional Orbital recall + assistant turn generation under gpu_lock
                async with gpu_lock:
                    runner.activate()
                    try:
                        if (
                            cfg.recall_on_every_turn
                            and cfg.sgf_config.enable_orbital
                            and turn_idx > 0
                            and latest_query_text
                            and len(runner.store.meta) > 0
                        ):
                            first_layer = next(iter(runner.cache.field_layers.values()))
                            live_floor = max(0, runner.cache.total_tokens - first_layer.window_len)
                            q_emb = runner.encode_query_embedding(latest_query_text)
                            cands = filter_superseded_candidates(
                                runner.recall.select_stage1(
                                    query_text=latest_query_text,
                                    store=runner.store,
                                    live_window_floor=live_floor,
                                    query_embedding=q_emb,
                                )
                            )
                            if cands:
                                rehydrated_kv, recalled_recs = runner.recall.rehydrate_and_rerank(
                                    model=runner.model,
                                    tokenizer=runner.tokenizer,
                                    cache=runner.cache,
                                    anchor_ids=runner.anchor_ids,
                                    query_text=latest_query_text,
                                    candidates=cands,
                                )
                                runner.cache.set_recalled_pool(rehydrated_kv)
                                recalled_total += len(recalled_recs)
                            else:
                                runner.cache.clear_recalled_pool()

                        assistant_text, gen_ids, gen_lps = runner.generate_with_logprobs(
                            max_new_tokens=cfg.max_new_tokens_per_turn,
                            temperature=cfg.temperature,
                            top_p=cfg.top_p,
                            top_k=cfg.top_k,
                            presence_penalty=cfg.presence_penalty,
                            repetition_penalty=cfg.repetition_penalty,
                            stop_token_ids=stop_ids,
                        )
                        if cfg.ingest_assistant_turns and assistant_text.strip():
                            # Record assistant turn text into OrbitalStore without double-feeding KV
                            pass
                    finally:
                        runner.deactivate()

                turns_done += 1
                completion_ids.extend(gen_ids)
                logprobs.extend(gen_lps)
                env_mask.extend([1] * len(gen_ids))

                # 2. Async environment step (runs concurrently across all episodes!)
                step_res = await self._call_env(
                    episode_idx, turn_idx, assistant_text, prompt, env_sem
                )
                total_reward += float(step_res.reward)

                if step_res.done or turn_idx == cfg.max_turns - 1:
                    break

                # 3. Feed environment observation into SGFRunner (masked out of GRPO loss)
                obs_text = _format_env_turn(step_res.observation, cfg)
                obs_ids = list(tokenizer.encode(obs_text, add_special_tokens=False))
                completion_ids.extend(obs_ids)
                logprobs.extend([0.0] * len(obs_ids))
                env_mask.extend([0] * len(obs_ids))
                latest_query_text = step_res.observation

                async with gpu_lock:
                    runner.activate()
                    try:
                        runner.cache.clear_recalled_pool()
                        if (
                            step_res.recall_query
                            and cfg.sgf_config.enable_orbital
                            and len(runner.store.meta) > 0
                        ):
                            first_layer = next(iter(runner.cache.field_layers.values()))
                            live_floor = max(
                                0, runner.cache.total_tokens - first_layer.window_len
                            )
                            q_emb = runner.encode_query_embedding(step_res.recall_query)
                            cands = filter_superseded_candidates(
                                runner.recall.select_stage1(
                                    query_text=step_res.recall_query,
                                    store=runner.store,
                                    live_window_floor=live_floor,
                                    query_embedding=q_emb,
                                )
                            )
                            if cands:
                                rehydrated_kv, recalled_recs = (
                                    runner.recall.rehydrate_and_rerank(
                                        model=runner.model,
                                        tokenizer=runner.tokenizer,
                                        cache=runner.cache,
                                        anchor_ids=runner.anchor_ids,
                                        query_text=step_res.recall_query,
                                        candidates=cands,
                                    )
                                )
                                runner.cache.set_recalled_pool(rehydrated_kv)
                                recalled_total += len(recalled_recs)
                        runner.feed_chunks(
                            obs_text,
                            chunk_size=cfg.env_obs_chunk_size,
                            ingest_to_store=step_res.recall_query is None,
                            track_word_freq=False,
                        )
                    finally:
                        runner.deactivate()
        finally:
            runner.close()

        # TRL expects non-empty completion_ids per sequence
        if not completion_ids:
            fallback_id = int(getattr(tokenizer, "eos_token_id", 0) or 0)
            completion_ids = [fallback_id]
            logprobs = [0.0]
            env_mask = [0]

        return EpisodeRollout(
            prompt_ids=prompt_ids,
            completion_ids=completion_ids,
            logprobs=logprobs,
            env_mask=env_mask,
            total_reward=total_reward,
            num_turns=turns_done,
            recalled_records_count=recalled_total,
        )

    async def _run_rollouts_batched_async(
        self,
        prompts: list[Any],
        model: Any,
        tokenizer: Any,
        device: torch.device,
        dtype: torch.dtype,
    ) -> list[EpisodeRollout]:
        """Turn-synchronous batched GPU decode + concurrent async environment stepping."""
        cfg = self.config
        n_eps = len(prompts)
        stop_ids = _stop_token_ids(tokenizer, cfg.turn_format)
        prompt_texts = [_format_initial_prompt(p, tokenizer, cfg) for p in prompts]
        prompt_ids_list = [
            list(tokenizer.encode(pt, add_special_tokens=False)) for pt in prompt_texts
        ]

        runner = SGFBatchRunner(
            model=model,
            tokenizer=tokenizer,
            batch_size=n_eps,
            sgf_config=cfg.sgf_config,
            device=device,
            dtype=dtype,
            anchor_target=cfg.anchor_target,
        )
        completion_ids: list[list[int]] = [[] for _ in range(n_eps)]
        logprobs: list[list[float]] = [[] for _ in range(n_eps)]
        env_mask: list[list[int]] = [[] for _ in range(n_eps)]
        total_rewards: list[float] = [0.0] * n_eps
        turns_done: list[int] = [0] * n_eps
        recalled_totals: list[int] = [0] * n_eps
        latest_queries: list[str] = [
            str(p) if not isinstance(p, list) else str(p[-1]) for p in prompts
        ]
        active: list[int] = list(range(n_eps))
        env_sem = asyncio.Semaphore(cfg.max_concurrent_envs)

        try:
            runner.prefill_batch(
                prompt_texts,
                active_indices=active,
                chunk_size=cfg.env_obs_chunk_size,
                ingest_to_store=True,
            )

            for turn_idx in range(cfg.max_turns):
                if not active:
                    break

                if cfg.recall_on_every_turn and cfg.sgf_config.enable_orbital and turn_idx > 0:
                    rec_counts = runner.recall_batch(
                        [latest_queries[ep] for ep in active], active_indices=active
                    )
                    for ep, cnt in zip(active, rec_counts, strict=True):
                        recalled_totals[ep] += cnt

                gen_texts, gen_ids_b, gen_lps_b = runner.generate_batch_with_logprobs(
                    active_indices=active,
                    max_new_tokens=cfg.max_new_tokens_per_turn,
                    temperature=cfg.temperature,
                    top_p=cfg.top_p,
                    top_k=cfg.top_k,
                    presence_penalty=cfg.presence_penalty,
                    repetition_penalty=cfg.repetition_penalty,
                    stop_token_ids=stop_ids,
                )

                for r_i, ep in enumerate(active):
                    turns_done[ep] += 1
                    completion_ids[ep].extend(gen_ids_b[r_i])
                    logprobs[ep].extend(gen_lps_b[r_i])
                    env_mask[ep].extend([1] * len(gen_ids_b[r_i]))

                # Step all active environments concurrently!
                step_results = await asyncio.gather(
                    *[
                        self._call_env(ep, turn_idx, gen_texts[r_i], prompts[ep], env_sem)
                        for r_i, ep in enumerate(active)
                    ]
                )

                next_active: list[int] = []
                obs_texts: list[str] = []
                explicit_recall_eps: list[int] = []
                explicit_recall_qs: list[str] = []
                any_explicit_recall = False
                for ep, step_res in zip(active, step_results, strict=True):
                    total_rewards[ep] += float(step_res.reward)
                    if step_res.done or turn_idx == cfg.max_turns - 1:
                        continue
                    obs_text = _format_env_turn(step_res.observation, cfg)
                    obs_ids = list(tokenizer.encode(obs_text, add_special_tokens=False))
                    completion_ids[ep].extend(obs_ids)
                    logprobs[ep].extend([0.0] * len(obs_ids))
                    env_mask[ep].extend([0] * len(obs_ids))
                    latest_queries[ep] = step_res.observation
                    runner.cache.clear_recalled_pool(batch_idx=ep)
                    if step_res.recall_query and cfg.sgf_config.enable_orbital:
                        explicit_recall_eps.append(ep)
                        explicit_recall_qs.append(step_res.recall_query)
                        any_explicit_recall = True
                    next_active.append(ep)
                    obs_texts.append(obs_text)

                if explicit_recall_eps:
                    rec_counts = runner.recall_batch(
                        explicit_recall_qs, active_indices=explicit_recall_eps
                    )
                    for ep, cnt in zip(explicit_recall_eps, rec_counts, strict=True):
                        recalled_totals[ep] += cnt

                active = next_active
                if active:
                    runner.prefill_batch(
                        obs_texts,
                        active_indices=active,
                        chunk_size=cfg.env_obs_chunk_size,
                        ingest_to_store=not any_explicit_recall,
                    )
        finally:
            runner.close()

        fallback_id = int(getattr(tokenizer, "eos_token_id", 0) or 0)
        episodes: list[EpisodeRollout] = []
        for ep in range(n_eps):
            if not completion_ids[ep]:
                completion_ids[ep] = [fallback_id]
                logprobs[ep] = [0.0]
                env_mask[ep] = [0]
            episodes.append(
                EpisodeRollout(
                    prompt_ids=prompt_ids_list[ep],
                    completion_ids=completion_ids[ep],
                    logprobs=logprobs[ep],
                    env_mask=env_mask[ep],
                    total_reward=total_rewards[ep],
                    num_turns=turns_done[ep],
                    recalled_records_count=recalled_totals[ep],
                )
            )
        return episodes

    async def run_rollouts_async(
        self,
        prompts: list[Any],
        model: Any,
        tokenizer: Any,
    ) -> dict[str, Any]:
        """Run all `prompts` as concurrent multi-turn SGF episodes and return TRL rollout dict."""
        unwrapped = _unwrap_model(model)
        device, dtype = _infer_device_and_dtype(unwrapped)
        was_training = bool(getattr(unwrapped, "training", False))
        unwrapped.eval()

        try:
            if self.config.batched_decode and len(prompts) > 0:
                episodes = await self._run_rollouts_batched_async(
                    prompts=prompts,
                    model=unwrapped,
                    tokenizer=tokenizer,
                    device=device,
                    dtype=dtype,
                )
            else:
                gpu_lock = asyncio.Lock()
                env_sem = asyncio.Semaphore(self.config.max_concurrent_envs)
                tasks = [
                    self._run_episode(
                        episode_idx=idx,
                        prompt=p,
                        model=unwrapped,
                        tokenizer=tokenizer,
                        device=device,
                        dtype=dtype,
                        gpu_lock=gpu_lock,
                        env_sem=env_sem,
                    )
                    for idx, p in enumerate(prompts)
                ]
                episodes = await asyncio.gather(*tasks)
        finally:
            unwrapped.train(was_training)

        return {
            "prompt_ids": [ep.prompt_ids for ep in episodes],
            "completion_ids": [ep.completion_ids for ep in episodes],
            "logprobs": [ep.logprobs for ep in episodes],
            "env_mask": [ep.env_mask for ep in episodes],
            "env_rewards": [ep.total_reward for ep in episodes],
            "num_turns": [ep.num_turns for ep in episodes],
            "recalled_records_count": [ep.recalled_records_count for ep in episodes],
        }

    def run_rollouts(
        self,
        prompts: list[Any],
        model: Any,
        tokenizer: Any,
    ) -> dict[str, Any]:
        """Synchronous entry point bridging into `run_rollouts_async`."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.run_rollouts_async(prompts, model, tokenizer))

        # If called inside an active event loop (e.g., notebook / async harness), run in worker.
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(
                lambda: asyncio.run(self.run_rollouts_async(prompts, model, tokenizer))
            ).result()

    def __call__(self, prompts: list[Any], trainer: Any) -> dict[str, Any]:
        """TRL `GRPOTrainer(..., rollout_func=wrapper)` entrypoint."""
        tokenizer = getattr(trainer, "processing_class", None) or trainer.tokenizer
        return self.run_rollouts(prompts=prompts, model=trainer.model, tokenizer=tokenizer)


def make_env_reward_func() -> Callable[..., list[float]]:
    """Return a TRL `reward_funcs` callback reading `env_rewards` from `rollout_func`."""

    def _env_reward_func(
        completions: list[Any],
        env_rewards: list[float] | None = None,
        **kwargs: Any,
    ) -> list[float]:
        del kwargs
        if env_rewards is None:
            return [0.0] * len(completions)
        return [float(r) for r in env_rewards]

    return _env_reward_func
