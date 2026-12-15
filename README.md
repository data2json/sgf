# Semantic Gravity Fields (`sgf`)

Clean-room PyTorch implementation of **Semantic Gravity Fields (SGF)** for fixed-VRAM long-context inference on unmodified language models, based on Curtis Siemens's [*Fixed Memory, Long Context: Semantic Gravity Fields for Unmodified Language Models*](https://arxiv.org/abs/2612.17084v1).

> **Clean-room note:** Slot budgets (`S = 1,024`) are derived from the paper's reported frame/byte tables, and the pairwise merge cost `C(i, j)`, surprisal write gate, and two-stage recall scorer are clean-room approximations isolated in [`src/sgf/heuristics.py`](src/sgf/heuristics.py).

## Highlights (`Qwen/Qwen3.5-0.8B` on RTX 4090)

- **Hybrid-aware caching (`SGFCache`):** Wraps only global `full_attention` layers (`[3, 7, 11, 15, 19, 23]` on `Qwen3.5-0.8B`) and leaves Gated DeltaNet `linear_attention` layers on their native fixed-size recurrent/conv states.
- **Flat VRAM plateau (`16K` → `1,048,576` tokens):** `16.63 MB` resident KV cache across all 6 global layers (`-0.014 MB` PyTorch allocated VRAM drift from `16K` → `1,048,576` tokens — **`4.0×`** past `Qwen3.5-0.8B`'s `262,144` native position limit — in `benchmarks/long_memory_1m_log.md`; `±0.5 MB` verified in `tests/test_flat_vram.py`).
- **Zero prompt injection:** Orbital Memory gates statements by continuous `fp32` prefill surprisal, stores them in a `≤ 4 MB` RAM inverted index + LRU backed by SQLite3 WAL, and rehydrates top candidates back into `[recalled pool]` via unpadded shared-weight prefill from position `0`.

## Quickstart

Requires Python `>= 3.12` and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
uv run ruff check src tests scripts
uv run mypy src tests scripts
uv run pytest -q
```

### Reproducing the `1M+` Token, `38`-Turn & Held-Out Long-Memory Suites

```bash
uv run python scripts/bench_long_memory_1m.py
uv run python scripts/bench_heldout_recall.py
uv run python scripts/bench_unseen_eval.py
uv run python scripts/bench_ablations_128k.py
uv run python scripts/bench_unseen_paraphrase_128k.py
uv run python scripts/bench_unseen_512k_1m.py
```

- **Continuous `1,048,576`-token stream (`benchmarks/long_memory_1m_log.md`, commit `a49bb10`):** Streams `65,536` distinct non-repeating natural-English sentences (`256K → 512K → 1M`, **`4.0×`** past `Qwen3.5-0.8B`'s `262,144` native limit) at **`12,770`–`14,569 tok/s`** with live continuous `fp32` prefill NLL surprisal gating (`4,670` admitted records, `10.2 MB` SQLite WAL), bounded RoPE `q_pos = 1,043`, `16.63 MB` `SGFCache` resident VRAM, and **`-0.014 MB` PyTorch allocated VRAM drift** from `16K` (`1,496.92 MB`) to `1,048,576` tokens (`1,496.90 MB`; `2,952.0 MB` PyTorch peak). On the 10 synthetic out-of-window probes (1 sample each across `256K`, `512K`, `1M`) plus 1 in-window sanity probe (`180` tokens back at `L = 1,048,576`), **Orbital OFF scores `0/10` out-of-window** (`1/11` counting the in-window probe), while **Orbital ON achieves `10/10` out-of-window `orbital_recall_hit_rate` and `9/10` out-of-window greedy `end_to_end_accuracy`** (`10/11` counting the in-window probe — passing needles up to **`1,016,576` tokens ago**, 4-stage `OMEGA111 → … → KAPPA999` updates, and `840K`-span contested 5-hop `W5 → 319042`, while on `V5` all 5 hops rehydrate into `[recalled pool]` (`109` KV tokens) and `0.8B` greedy decoding emits `4` from `V5 = V4`).
- **`38`-turn SQLite disk-paged conversation (`benchmarks/long_memory_1m_log.md`, `262,302` cumulative tokens):** `32` discussion turns (`~8K` tok/turn) + `6` live `on_user_turn` query turns under a `64 KB` RAM LRU payload cap (`52` records in RAM LRU out of `1,324` records in `3.2 MB` SQLite WAL): **`6/6` (`100%`) exact answer match** with **`6/6` target facts paged back on demand from SQLite** (Turn-1/4/7 facts `205K`–`254K` tokens ago, 4-stage & 3-stage updates, and cross-turn 5-hop `K1..K5 → 763195`).
- **Multi-seed diverse-format regression suite (`benchmarks/heldout_recall_log.md`, commit `a49bb10`):** `3` random seeds (`101, 202, 303`) × `8` diverse probe formats = **`24` trials** at `131,072` tokens/seed on a disjoint archive prose corpus (narrative verb facts, hyphenated hex serials, 2-fact multi-key prompts ~55K tokens apart, possessive updates, unstructured verb-paraphrase updates, contested 5-hop `reg_a1..reg_a5` chains, decimal measurements, and EOF frequency summaries). **Scored `18/24` (`75.0%`) on unseen formats (`a12ae35`); both failure causes (`0/3` on synthetic EOF frequency records blocked by `live_window_floor`, and `0/3` on `reg_a2 = reg_a1.` trailing punctuation / lowercase underscore IDs) were fixed in `7afe1f1`, and those formats now pass `24/24` as a regression suite.**
- **Frozen unseen-format held-out evaluation (`benchmarks/unseen_eval_log.md`, commit `a49bb10`):** Authored and run **once** with `src/sgf/` frozen at `7afe1f1` (zero post-hoc tuning; first-run results reported verbatim): `3` seeds (`404, 505, 606`) × `6` newly authored formats = **`18` trials** at `131,072` tokens/seed on a disjoint craft prose corpus. First-run scores: **`18/18` (`100.0%`) `orbital_recall_hit_rate`** and **`15/18` (`83.3%`) greedy `end_to_end_accuracy`** (`3/3` on `quoted_radio_speech`, `parenthetical_badge`, `calendar_date_event`, and `manifest_correction`; `2/3` on `prose_alias_3hop` where Seed 505 recalled 68 KV tokens and `0.8B` answered `102000`; `1/3` on `multikey_three_facts` where all 3 seeds recalled all 3 tags / 72 KV tokens and Seeds 505 & 606 hit the `40`-token generation cap mid-bullet-list before emitting the 3rd tag).
- **`128K` development ablations & real-text perplexity (`benchmarks/ablations_128k_log.md`, commit `9e33a8e`):** Development ablation on `Qwen/Qwen3.5-0.8B` (`L = 131,072` tokens, 5 exact + 5 paraphrased zero-lexical-overlap probes in numbered `Archive entry #1000..` filler; `L=19` and novelty threshold `0.45` were selected after probing this corpus):
  - **Before dense retrieval (pure lexical Stage 1, commit `e54c569`):** `stock_full_attn` scored **`6/10`** (`3/5` exact, `3/5` paraphrased), while `sgf_full` and `window_plus_orbital` both scored **`1/10`** (`1/5` exact, **`0/5` paraphrased**; `1/10` recall hits), `plain_prompt_rag` scored `0/10`, and both Orbital-OFF modes scored `0/10`.
  - **After wiring `L=19` mean-pooled hidden-state novelty gating & hybrid dense Stage-1 retrieval (zero external embedding model, commit `9e33a8e`):** `sgf_full` rose to `8/10` (`4/5` exact, `4/5` paraphrased; `9/10` recall hits) vs. `stock_full_attn` `6/10`, `window_plus_orbital` (`384`-tok window) `5/10`, `plain_prompt_rag` `5/10`, and `0/10` for Orbital-OFF modes.
  - **Real long-context perplexity (Orbital OFF, Post-4K tokens, including equal-budget `832`-slot window):** On `32,768` tokens of real Python code (`src/sgf/*.py`), Post-4K PPL is **`2.158`** (`stock_full_attn`) vs. **`2.991`** (`window_equal_832`, `768 window + 64 bridge`, zero gist) vs. **`3.178`** (`sgf_gist_on`, `384 gist + 64 bridge + 384 window`) vs. **`3.209`** (`window_only`, `384 window + 64 bridge`). On `22,528` tokens of real technical prose (`SPEC.md + HILLCLIMB.md + README.md`), Post-4K PPL is **`8.847`** (`stock_full_attn`) vs. **`12.105`** (`window_equal_832`) vs. **`12.562`** (`sgf_gist_on`) vs. **`13.031`** (`window_only`). At equal active slot budget (`832` non-anchor slots), a plain wider sliding window beats gist wells on both code (`-0.187` PPL) and prose (`-0.457` PPL).
- **Frozen 3-seed unseen paraphrased & equal-budget `128K` head-to-head (`benchmarks/unseen_paraphrase_128k_log.md`, commit `c3f3723`):** Written and run **once** with `src/sgf/` frozen at `9e33a8e` (`3` seeds `707, 808, 909` × `6` newly authored probes — `4` paraphrased zero-lexical-overlap + `2` exact update/4-hop = `18` trials/mode at `131,072` tokens on a disjoint geophysical/botanical numbered log corpus; first-run results reported verbatim):
  - **`stock_full_attn` (`1,536.0 MB` KV):** **`11/18`** exact match (`8/12` paraphrased, `3/6` exact), `13,184 tok/s` ingest, `248 ms` mean query.
  - **`sgf_full` (`16.63 MB`, `384 gist + 192 recalled + 64 bridge + 384 window`):** **`12/18`** exact match (`6/12` paraphrased, `6/6` exact), **`16/18` (`88.9%`) recall hits**, `9,662 tok/s` ingest, `1,493 ms` mean query.
  - **`window_equal_832_orbital` (`16.58 MB`, `0 gist + 192 recalled + 64 bridge + 768 window`, equal `1,024` non-anchor slots):** **`11/18`** exact match (`5/12` paraphrased, `6/6` exact), **`16/18` (`88.9%`) recall hits**, `12,047 tok/s` ingest, `1,388 ms` mean query.
  - **Takeaway:** Dense `L=19` retrieval generalizes to unseen paraphrases (`16/18` recall hits), putting both `sgf_full` (`12/18`) and `window_equal_832_orbital` (`11/18`) roughly on par with Stock `128K` full attention (`11/18`) at `92×` smaller KV cache — with Stock stronger on paraphrased comprehension (`8/12` vs. `6/12` / `5/12`) and `6×` faster per query, and Orbital stronger on multi-hop chains (`3/3` vs. `0/3` on `exact_chain_4hop`). At equal memory budget (`1,024` non-anchor slots), gist wells add only `+1/18` over `window_equal_832_orbital` while costing `~20%` ingest speed and losing on Orbital-OFF perplexity.
- **Frozen 2-seed unseen `512K` → `1M` four-mode head-to-head (`benchmarks/unseen_512k_1m_log.md`, commit `9e013af`):** Written and run **once** with `src/sgf/` frozen at `9e33a8e` (`2` seeds `1001, 2002` × `8` newly authored unseen templates — `6` paraphrased zero-lexical-overlap + `2` exact update/4-hop — at BOTH **`512K`** (`2.0×` native) and **`1M`** (`4.0×` native) = `16` trials/mode per checkpoint, `128` total evaluations on a disjoint infrastructure/science numbered log corpus; first-run results reported verbatim):
  - **At `512K` (`524,288` tok):** `sgf_full` **`8/16`** (`4/12` para, `4/4` exact; `15/16` recall hits; `16.63 MB` KV, `2.94 GB` peak, `10,065 tok/s`) vs. `window_equal_832_orbital` **`5/16`** (`2/12` para, `3/4` exact; `14/16` hits; `16.58 MB` KV, `12,573 tok/s`) vs. `plain_dense_rag` **`3/16`** (`1/12` para, `2/4` exact; `14/16` hits) vs. `stock_yarn_rope` (YaRN `factor=4.0`) **`3/16`** (`2/12` para, `1/4` exact; `6,144 MB` KV, `15.79 GB` peak, `4,329 tok/s`).
  - **At `1M` (`1,048,576` tok):** `sgf_full` **`7/16`** (`4/12` para, `3/4` exact; `12/16` hits; `16.63 MB` KV, `2.94 GB` peak, `10,034 tok/s`) and `window_equal_832_orbital` **`7/16`** (`4/12` para, `3/4` exact; `14/16` hits; `16.58 MB` KV, `12,468 tok/s`) vs. `plain_dense_rag` **`5/16`** (`4/12` para, `1/4` exact; `14/16` hits) vs. `stock_yarn_rope` **`CUDA_OOM`** on 24 GB RTX 4090 (even with `512`-tok chunks and `expandable_segments:True`).
  - **Takeaway:** Beyond `262K`, Orbital KV rehydration beats both YaRN full attention (`15/32` & `12/32` vs. `3/16` at `512K` and OOM at `1M`, at `~2.3×–2.9×` faster ingest and `5.4×` lower peak VRAM) and `plain_dense_rag` (`15/32` & `12/32` vs. `8/32` despite identical `28/32` Stage-1 recall hits). At `1M`, `sgf_full` and `window_equal_832_orbital` tie (`7/16` vs. `7/16`), and across `512K–1M` the dominant remaining error is `Qwen3.5-0.8B` failing to extract the answer from already-recalled paraphrased records (`27–28/32` recall hits vs. `12–15/32` exact answers).
- **Frozen 4-seed `512K` scaling & gist-power check (`Qwen/Qwen3.5-0.8B` vs. `Qwen/Qwen3.5-4B`, commit `f6f3d28`, `src/sgf/` frozen at `9e33a8e`):** Same 8 unseen templates across `4` seeds (`1001, 2002, 3003, 4004` = `32` trials/mode, `96` evals per model, zero tuning on `4B`):
  - **`Qwen/Qwen3.5-0.8B` (`benchmarks/unseen_512k_08b_4seed_log.md`, `16.6 MB` KV, `2.96 GB` peak):** `sgf_full` **`13/32`** (`5/24` para, `8/8` exact; `29/32` hits; `44.8%` acc-given-hit; `10,131 tok/s`) vs. `window_equal_832_orbital` **`9/32`** (`3/24` para, `6/8` exact; `27/32` hits; `33.3%` acc-given-hit; `12,668 tok/s`) vs. `plain_dense_rag` **`7/32`** (`3/24` para, `4/8` exact; `27/32` hits; `25.9%` acc-given-hit).
  - **`Qwen/Qwen3.5-4B` (`benchmarks/unseen_512k_4b_4seed_log.md`, `44.3 MB` KV, `9.69 GB` peak — Stock `512K` KV alone is `16 GB` + `8 GB` weights, exceeding a `24 GB` GPU):** Frozen on `9e33a8e` (`f6f3d28`), `sgf_full` scored **`18/32`** (`14/24` para, `4/8` exact; `22/32` hits; `81.8%` acc-given-hit), `window_equal_832_orbital` scored **`17/32`** (`14/24` para, `3/8` exact; `21/32` hits; `81.0%` acc-given-hit), and `plain_dense_rag` scored **`12/32`** (`9/24` para, `3/8` exact; `20/32` hits; `60.0%` acc-given-hit).
  - **`Qwen/Qwen3.5-4B` after global-layer dense hook & novelty fix (`benchmarks/unseen_512k_4b_4seed_v2_log.md`, commit `d17a0cb`):** Snapping `dense_layer_fraction=0.75` to the nearest global `full_attention` layer (`L=23` on `4B` instead of DeltaNet `L=25`, `L=19` on `0.8B`), raising `dense_novelty_cos_threshold=0.52`, and exempting explicit `(entity, attr)` assignments lifts `4B` recall hits to **`26–28/32` (`81%–88%`)** and exact match to **`21/32` (`65.6%`)** on BOTH **`sgf_full`** (`14/24` para, `7/8` exact; `28/32` hits; `5,126 tok/s`) and **`window_equal_832_orbital`** (`14/24` para, `7/8` exact; `26/32` hits; **`80.8%` acc-given-hit**; `6,092 tok/s`) vs. **`plain_dense_rag` `15/32`** (`11/24` para, `4/8` exact; `26/32` hits; `57.7%` acc-given-hit).
  - **Takeaway:** Scaling to `4B` lifts reading accuracy given a recall hit from **`33%–45%` → `81%`**, and Orbital KV rehydration beats `plain_dense_rag` by **`+6/32`** (`21/32` vs. `15/32`, `+23%` acc-given-hit at identical `26/32` Stage-1 recall hits and `~2.0s` latency). On `4B`, `sgf_full` and `window_equal_832_orbital` are an exact **`21/32` tie**, while `window_equal_832_orbital` ingests `19%` faster (`6,092` vs. `5,126 tok/s`).
- **Standalone hidden-state dense retrieval & novelty probe (`benchmarks/hidden_state_probe_log.md`, commit `e54c569`):** Tested `Qwen/Qwen3.5-0.8B`'s own hidden states (zero external embedding model) on the exact same `131,066`-token (`4,137`-sentence) Suite A corpus before wiring anything into `src/sgf/`. **`Layer 19` mean-pooled** achieves **`5/5` Recall@5 (`10/10` Recall@5 across exact + paraphrased probes; `4/5` Recall@1 on paraphrased; `Layer 23` mean-pooled gets `5/5` Recall@1 on paraphrased)**, and adjacent-sentence cosine similarity cleanly separates numbered filler (`mean = 0.968`, `p05 = 0.955`) from planted needles (`mean = 0.733`, `max = 0.810` — `0.145` separation margin).
- **Sink-filter default note:** `SGFRunner` now builds the tokenizer `sink_token_lut` automatically when `enable_sink_filter=True` (the default in `SGFConfig`); earlier tagged runs left `sink_token_lut=None` or set `enable_sink_filter=False`.

### Reproducing the Chat-Template Runs (`18k` / `21k` / `128k`)

```bash
uv run python scripts/eval_chat_template.py --mode 18k --seed 42
uv run python scripts/eval_chat_template.py --mode 21k --seed 42
uv run python scripts/eval_chat_template.py --mode 128k --seed 42
```

### TRL `GRPOTrainer` Async Multi-Turn Rollout Wrapper (`SGFGRPORolloutWrapper`)

`src/sgf/trl_grpo.py` provides an in-process async multi-turn `rollout_func` for TRL `GRPOTrainer` (`trl >= 0.23` / `1.15.0+`) that shares `trainer.model` weights directly (zero weight sync), keeps per-episode KV VRAM flat (`~16.6 MB` on `0.8B` / `~44.2 MB` on `4B` using the equal-budget `window_equal_832_orbital` default), steps all `N` rollout environments concurrently with `asyncio`, and cleanly detaches all SGF hooks before TRL's backward pass:

```python
from trl import GRPOConfig, GRPOTrainer
from sgf.trl_grpo import (
    EnvStepResult,
    SGFGRPORolloutConfig,
    SGFGRPORolloutWrapper,
    make_env_reward_func,
)

async def my_env_step(episode_idx: int, turn_idx: int, assistant_text: str, prompt) -> EnvStepResult:
    # Runs concurrently across all episodes in the batch
    obs, done, reward = await run_tool_async(episode_idx, turn_idx, assistant_text)
    return EnvStepResult(observation=obs, done=done, reward=reward)

rollout_wrapper = SGFGRPORolloutWrapper(
    env_step_fn=my_env_step,
    config=SGFGRPORolloutConfig(max_turns=6, max_new_tokens_per_turn=256),
)
trainer = GRPOTrainer(
    model="Qwen/Qwen3.5-0.8B",
    args=GRPOConfig(num_generations=4, max_completion_length=1536),
    train_dataset=dataset,
    rollout_func=rollout_wrapper,
    reward_funcs=[make_env_reward_func()],
)
```

### vLLM V1 Backend Plugin (`SGFAttentionBackend` + `SGFVLLMRunner`)

`sgf` registers a vLLM V1 `CUSTOM` attention backend (`sgf.vllm_backend.SGFAttentionBackend`) via `[project.entry-points."vllm.general_plugins"]`:

- **Resident Field tier (`vllm_backend.py`):** Pre-allocated `anchor + gist + recalled + bridge + window` (`A = 64` default anchor via `SGF_VLLM_ANCHOR_SIZE`), exact BF16 Tensor-Core `64×64` merge-NN & `16×64` topic scatter, `16×64` (`1,024`-tok) `CUDAGraph` bulk prefill absorber, fused pure-Triton `+ln(M_i)` attention, 1-launch fused GQA LSE monopoly EMA/release, runner `req_idx` slot isolation with fail-closed active-step protection, optional upfront pool pre-allocation (`SGF_VLLM_PREALLOC=1` with `SGF_VLLM_MAX_REQUESTS`), and `customize_spec` dummy-page shrinking for `128K+` flat-VRAM serving. Prefix caching is refused at startup — always pass `--no-enable-prefix-caching`. Note: vLLM's attention backend interface does not emit request-completion callbacks, so finished requests are not automatically freed; the pool stays populated up to `SGF_VLLM_MAX_REQUESTS` (`64` default) and reclaims slots not used in the current step via LRU eviction (which can include a paused live request, causing it to fail loudly with a state-desync error) unless `release_request()` is called explicitly.
- **Two-Tier Orbital Recall (`SGFVLLMRunner` in `vllm_runner.py`):** Pairs `SGFAttentionBackend` with `OrbitalStore` + `OrbitalRecall.select_stage1()` + ephemeral shared-weight vLLM KV rehydration directly into `[recalled pool]` with zero prompt injection. Current constraints vs. the Hugging Face `SGFRunner`:
  - Requires `VLLM_ENABLE_V1_MULTIPROCESSING=0` (in-process `EngineCore`; fails loudly otherwise).
  - Serializes `ask_document()` to one active request at a time (`num_reqs == 1` during Stage 2 capture and `[recalled pool]` injection; fails loudly on concurrent batches).
  - Uses structured-payload admission gating (`has_structured_payload`) rather than NLL surprisal gating, because vLLM `LLM.generate()` does not return full-body per-token prefill logits.
- **Post-hardening throughput (`benchmarks/vllm_throughput_log.md`):** `8 × 2,048 / 64` random-dataset `vllm bench throughput` on `Qwen/Qwen3.5-0.8B` (`--max-num-seqs 64 --no-enable-prefix-caching`, commit `491cf4a`): **`10,824.48` total tok/s** (`328.01` output tok/s, `5.13` req/s — **`88.9%`** of Stock C++ `FLASH_ATTN`'s `12,172.30` total tok/s measured on the same commit).
- **Verified recall & speed (`benchmarks/vllm_recall_log.md`, commit `7afe1f1`):** Reproduced via `VLLM_ENABLE_V1_MULTIPROCESSING=0 .venv-vllm/bin/python scripts/bench_vllm_recall.py` with non-repeating varied filler: `32K` (`37K` tok) and `128K` (`127.9K` tok) mid-document needles miss with orbital OFF (`38.6K` and `41.2K tok/s`) and pass with orbital ON (**`26.4K`–`29.7K tok/s`**); contested `128K` 5-hop variable tracking passes on both chains (`V5 → 847291`, `W5 → 319042`, all 10 hops in `[recalled pool]`, **`28.3K`–`28.6K tok/s`**); and `128K` competing-value update retires `ALPHA-111` and returns `BETA-999` (**`30.5K tok/s`**).
- **`32K` concurrent streaming vs. Standard vLLM (`benchmarks/vllm_vs_stock_concurrency_log.md`):** Reproduced via `VLLM_ENABLE_V1_MULTIPROCESSING=0 .venv-vllm/bin/python scripts/bench_vllm_vs_stock_concurrency.py` (`1 / 4 / 8 / 16 / 32 / 64` simultaneous `~32.8K`-token streams, **`2.10M` total tokens** at `64` streams, line-0 anchor passkey in repeated filler): **`47,576.6 tok/s`** (**`0.79×`** of Stock C++ `FLASH_ATTN`'s `60,428.7 tok/s`), **`5,343.7 MB` SGF PyTorch peak allocated memory vs. `2,205.0 MB` on Stock** (`torch.cuda.max_memory_allocated()`, which includes SGF's `1,064.2 MB` 64-slot field pool and prefill/decode scratch inside PyTorch while Stock's KV blocks live outside PyTorch's caching allocator), and `64/64` line-0 passkey recall on both backends.
- **Slot pool & short-prompt active-batch capacity on RTX 4090 (`benchmarks/vllm_resident_capacity_log.md`):** Reproduced via `VLLM_ENABLE_V1_MULTIPROCESSING=0 .venv-vllm/bin/python scripts/bench_vllm_resident_capacity.py` at `--gpu-memory-utilization 0.85` using `60`-line (`~1.5K`-token) active prompts (line-0 passkey in repeated filler): **`320 / 320` simultaneously active short-prompt streams** (`--max-num-seqs 320`, `max_model_len=33,824`, `SGF_VLLM_MAX_REQUESTS=320`, `5.32 GB` SGF pool, `320/320` line-0 recall), and **`832` pre-allocated fixed-size `SGFFieldLayer` slots fitting in GPU memory** (`SGF_VLLM_PREALLOC=1 SGF_VLLM_MAX_REQUESTS=832 --max-num-seqs 64`, `max_model_len=131,072`, `13.84 GB` SGF pool: verified with `64` active `~1.5K`-token requests at `64/64` line-0 recall plus `768` empty parked slots; `512` slots is the balanced setting).
- **Multi-stream `4K` concurrency (`benchmarks/vllm_concurrency_log.md`):** Reproduced via `VLLM_ENABLE_V1_MULTIPROCESSING=0 .venv-vllm/bin/python scripts/bench_vllm_concurrency.py` (`1 / 2 / 4 / 8 / 16 / 32` concurrent `~4K`-prompt / `12`-output streams, Resident Field tier only, no orbital recall): `32/32` anchor-pinned stream isolation, `1,064.2 MB` full 64-slot SGF pool (`64 × 16.63 MB`), and `+11.8 MB` Host RAM RSS (no `OrbitalStore`).

```bash
vllm bench throughput \
  --model Qwen/Qwen3.5-0.8B \
  --dtype bfloat16 \
  --max-model-len 131072 \
  --gpu-memory-utilization 0.5 \
  --enforce-eager \
  --language-model-only \
  --no-enable-prefix-caching \
  --attention-config '{"backend":"CUSTOM"}' \
  --input-len 128000 \
  --output-len 64 \
  --num-prompts 1
```

## Layout

- `src/sgf/config.py` — Pydantic v2 `SGFConfig` & `SGFHeuristicsConfig`
- `src/sgf/rope.py` — `float64`-angle RoPE, exact orthogonal inverse RoPE, and composed shift
- `src/sgf/heuristics.py` — Pairwise merge cost, fused `@triton.jit` merge-NN kernel, sharpness/monopoly rules, surprisal gate, recall scorer
- `src/sgf/field.py` — Pre-allocated `SGFFieldLayer`, disjoint NN + leaf-forest batch merge, `torch.cummax` frame mapper
- `src/sgf/triton_attn.py` — Fused pure-Triton FlashAttention kernel with compact `[B, H_kv, K]` `+ln(M_i)` slot bias
- `src/sgf/cache.py` — `SGFCache` (`transformers.DynamicCache` subclass) wired to `sgf_triton_attention` on CUDA + live monopoly probe
- `src/sgf/vllm_backend.py` — vLLM V1 `CUSTOM` `AttentionBackend` (Resident Field tier + Stage 2 KV capture/injection, `128K+` flat-VRAM `customize_spec`)
- `src/sgf/vllm_runner.py` — `SGFVLLMRunner` (serialized Two-Tier vLLM orchestrator with structured-payload Orbital Memory & KV rehydration)
- `src/sgf/orbital_store.py` — Statement splitter, superseding chains, RAM index/LRU + SQLite WAL
- `src/sgf/orbital_recall.py` — Stage 1 IDF + 5-hop closure & Stage 2 shared-weight KV rehydration
- `src/sgf/runner.py` — Continuous cross-chunk surprisal, long-doc chunking, logprob decoding, and turn loop
- `src/sgf/trl_grpo.py` — Async multi-turn TRL `GRPOTrainer` `rollout_func` wrapper (`SGFGRPORolloutWrapper`, `env_mask`, `make_env_reward_func`)
- `scripts/eval_chat_template.py` — Qwen3.5 chat-template + Instruct sampling evaluation
- `scripts/bench_long_memory_1m.py` — `1,048,576`-token (`256K → 512K → 1M`) non-repeating prose & `38`-turn SQLite-paged conversational memory suite (writes `benchmarks/long_memory_1m_log.md` & `.json`)
- `scripts/bench_heldout_recall.py` — Multi-seed 3 × 8 (`24`-trial) `128K` diverse-format regression suite (writes `benchmarks/heldout_recall_log.md` & `.json`)
- `scripts/bench_unseen_eval.py` — Frozen unseen-format 3 × 6 (`18`-trial) `128K` held-out generalization benchmark (writes `benchmarks/unseen_eval_log.md` & `.json`)
- `scripts/bench_ablations_128k.py` — `128K` development ablations (Stock Full Attention, Full SGF, Window+Orbital `enable_gist=False`, Plain Prompt RAG, Orbital OFF), paraphrased queries & equal-budget real-text perplexity suite (writes `benchmarks/ablations_128k_log.md` & `.json`)
- `scripts/bench_unseen_paraphrase_128k.py` — Frozen 3-seed × 6-probe (`18` trials/mode) unseen paraphrased & equal-budget `128K` head-to-head (`stock_full_attn` vs. `sgf_full` vs. `window_equal_832_orbital`, writes `benchmarks/unseen_paraphrase_128k_log.md` & `.json`)
- `scripts/bench_unseen_512k_1m.py` — Frozen 2-seed × 8-template `512K → 1M` four-mode head-to-head (`stock_yarn_rope` vs. `plain_dense_rag` vs. `window_equal_832_orbital` vs. `sgf_full`, writes `benchmarks/unseen_512k_1m_log.md` & `.json`)
- `scripts/probe_hidden_state_retrieval.py` — Standalone `Qwen3.5-0.8B` hidden-state dense retrieval & adjacent-sentence cosine novelty probe (writes `benchmarks/hidden_state_probe_log.md` & `.json`)
- `scripts/bench_vllm_recall.py` — Live vLLM Two-Tier SGF recall & speed benchmark (writes `benchmarks/vllm_recall_log.md`)
- `scripts/bench_vllm_concurrency.py` — Multi-stream (`1/2/4/8/16/32`) vLLM throughput, recall, VRAM & Host RAM sweep (writes `benchmarks/vllm_concurrency_log.md`)
- `scripts/bench_vllm_vs_stock_concurrency.py` — Head-to-head `32K` (`1..64` streams) Standard vLLM (`FLASH_ATTN`) vs. SGF (`CUSTOM`) comparison (writes `benchmarks/vllm_vs_stock_concurrency_log.md` & `.json`)
- `scripts/bench_vllm_resident_capacity.py` — RTX 4090 `--gpu-memory-utilization 0.85` short-prompt (`~1.5K`-tok) active-batch (`320/320`) & pre-allocated fixed-size slot-pool (`832` slots: `64` active + `768` parked) sweep (writes `benchmarks/vllm_resident_capacity_log.md`)
- `benchmarks/vllm_throughput_log.md` — Post-hardening `8 × 2,048 / 64` Stock vs. SGF `vllm bench throughput` log (`10,824.48` vs. `12,172.30 tok/s`, `88.9%`)
- `benchmarks/vllm_recall_log.md` — Varied-filler vLLM recall & throughput log (`1.5K` single-chunk, `32K` & `128K` orbital OFF vs ON)
- `benchmarks/vllm_concurrency_log.md` — Logged `1 / 2 / 4 / 8 / 16 / 32`-stream `4K` throughput, recall, VRAM & Host RAM results
- `benchmarks/vllm_vs_stock_concurrency_log.md` — Logged `1 / 4 / 8 / 16 / 32 / 64`-stream `32K` (`2.1M` tok) Stock vs. SGF streaming results
- `benchmarks/vllm_resident_capacity_log.md` — Logged `320/320` short-prompt active-batch & `832`-slot pre-allocated pool (`64` active + `768` parked) capacity on RTX 4090
- `benchmarks/long_memory_1m_log.md` — Logged `1,048,576`-token (`4.0×` native context) flat-VRAM, Orbital OFF vs. ON recall, and `38`-turn SQLite-paged conversational memory results
- `benchmarks/heldout_recall_log.md` — Logged 3-seed × 8-format regression suite (`18/24` initial untuned on `a12ae35`; `24/24` post-fix regression on `a49bb10`)
- `benchmarks/unseen_eval_log.md` — Logged frozen unseen-format 3-seed × 6-format (`18`-trial) first-run results on `a49bb10` (`18/18` recall hits, `15/18` exact answers; zero `src/sgf/` changes after `7afe1f1`)
- `benchmarks/ablations_128k_log.md` — Logged `128K` development ablation & equal-budget (`832`-slot) real-text perplexity comparison on `9e33a8e`
- `benchmarks/unseen_paraphrase_128k_log.md` — Logged frozen 3-seed unseen paraphrased & equal-budget `128K` head-to-head (`stock_full_attn` `11/18` vs. `sgf_full` `12/18` vs. `window_equal_832_orbital` `11/18`, `16/18` recall hits) on `c3f3723`
- `benchmarks/unseen_512k_1m_log.md` — Logged frozen 2-seed `512K → 1M` four-mode head-to-head (`sgf_full` `8/16 & 7/16`, `window_equal_832_orbital` `5/16 & 7/16`, `plain_dense_rag` `3/16 & 5/16`, `stock_yarn_rope` `3/16 & OOM`) on `9e013af`
- `benchmarks/unseen_512k_08b_4seed_log.md`, `benchmarks/unseen_512k_4b_4seed_log.md` & `benchmarks/unseen_512k_4b_4seed_v2_log.md` — Logged 4-seed `512K` head-to-head on `Qwen3.5-0.8B` (`13/32` / `9/32` / `7/32`) and `Qwen3.5-4B` (`18/32` / `17/32` / `12/32` frozen on `f6f3d28`; `21/32` / `21/32` / `15/32` after global-layer dense hook fix `d17a0cb`)
- `benchmarks/hidden_state_probe_log.md` — Logged standalone `Qwen3.5-0.8B` hidden-state dense retrieval (`Layer 19` mean-pooled `10/10` Recall@5) & cosine novelty probe on `e54c569`
- `HILLCLIMB.md` — Detailed GPU kernel & Two-Tier Orbital optimization specification
- `SPEC.md` — Full clean-room technical specification

## License

Apache-2.0
