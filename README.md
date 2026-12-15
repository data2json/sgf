# Semantic Gravity Fields (`sgf`)

Clean-room PyTorch implementation of **Semantic Gravity Fields (SGF)** for fixed-VRAM long-context inference on unmodified language models, based on Curtis Siemens's [*Fixed Memory, Long Context: Semantic Gravity Fields for Unmodified Language Models*](https://arxiv.org/abs/2612.17084v1).

> **Clean-room note:** Slot budgets (`S = 1,024`) are derived from the paper's reported frame/byte tables, and the pairwise merge cost `C(i, j)`, surprisal write gate, and two-stage recall scorer are clean-room approximations isolated in [`src/sgf/heuristics.py`](src/sgf/heuristics.py).

## Highlights (`Qwen/Qwen3.5-0.8B` on RTX 4090)

- **Hybrid-aware caching (`SGFCache`):** Wraps only global `full_attention` layers (`[3, 7, 11, 15, 19, 23]` on `Qwen3.5-0.8B`) and leaves Gated DeltaNet `linear_attention` layers on their native fixed-size recurrent/conv states.
- **Flat VRAM plateau:** `16.63 MB` resident KV cache across all 6 global layers (`0.000 MB` drift from 11K → 128K in the 128K chat-template run; `±0.5 MB` verified from 8K → 128K in `tests/test_flat_vram.py`).
- **Zero prompt injection:** Orbital Memory gates statements by continuous `fp32` prefill surprisal, stores them in a `≤ 4 MB` RAM inverted index + LRU backed by SQLite3 WAL, and rehydrates top candidates back into `[recalled pool]` via unpadded shared-weight prefill from position `0`.

## Quickstart

Requires Python `>= 3.12` and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
uv run ruff check src tests scripts
uv run mypy src tests scripts
uv run pytest -q
```

### Reproducing the Chat-Template Runs (`18k` / `21k` / `128k`)

```bash
uv run python scripts/eval_chat_template.py --mode 18k --seed 42
uv run python scripts/eval_chat_template.py --mode 21k --seed 42
uv run python scripts/eval_chat_template.py --mode 128k --seed 42
```

### vLLM V1 Backend Plugin (`SGFAttentionBackend` + `SGFVLLMRunner`)

`sgf` registers a vLLM V1 `CUSTOM` attention backend (`sgf.vllm_backend.SGFAttentionBackend`) via `[project.entry-points."vllm.general_plugins"]`:

- **Resident Field tier (`vllm_backend.py`):** Pre-allocated `anchor + gist + recalled + bridge + window` (`A = 64` default anchor via `SGF_VLLM_ANCHOR_SIZE`), exact BF16 Tensor-Core `64×64` merge-NN & `16×64` topic scatter, `16×64` (`1,024`-tok) `CUDAGraph` bulk prefill absorber, fused pure-Triton `+ln(M_i)` attention, 1-launch fused GQA LSE monopoly EMA/release, runner `req_idx` slot isolation with fail-closed active-step protection, optional upfront pool pre-allocation (`SGF_VLLM_PREALLOC=1` with `SGF_VLLM_MAX_REQUESTS`), and `customize_spec` dummy-page shrinking for `128K+` flat-VRAM serving. Prefix caching is refused at startup — always pass `--no-enable-prefix-caching`. Note: vLLM's attention backend interface does not emit request-completion callbacks, so finished requests are not automatically freed; the pool stays populated up to `SGF_VLLM_MAX_REQUESTS` (`64` default) and reclaims slots not used in the current step via LRU eviction (which can include a paused live request, causing it to fail loudly with a state-desync error) unless `release_request()` is called explicitly.
- **Two-Tier Orbital Recall (`SGFVLLMRunner` in `vllm_runner.py`):** Pairs `SGFAttentionBackend` with `OrbitalStore` + `OrbitalRecall.select_stage1()` + ephemeral shared-weight vLLM KV rehydration directly into `[recalled pool]` with zero prompt injection. Current constraints vs. the Hugging Face `SGFRunner`:
  - Requires `VLLM_ENABLE_V1_MULTIPROCESSING=0` (in-process `EngineCore`; fails loudly otherwise).
  - Serializes `ask_document()` to one active request at a time (`num_reqs == 1` during Stage 2 capture and `[recalled pool]` injection; fails loudly on concurrent batches).
  - Uses structured-payload admission gating (`has_structured_payload`) rather than NLL surprisal gating, because vLLM `LLM.generate()` does not return full-body per-token prefill logits.
- **Post-hardening throughput (`benchmarks/vllm_throughput_log.md`):** `8 × 2,048 / 64` random-dataset `vllm bench throughput` on `Qwen/Qwen3.5-0.8B` (`--max-num-seqs 64 --no-enable-prefix-caching`, commit `491cf4a`): **`10,824.48` total tok/s** (`328.01` output tok/s, `5.13` req/s — **`88.9%`** of Stock C++ `FLASH_ATTN`'s `12,172.30` total tok/s measured on the same commit).
- **Verified recall & speed (`benchmarks/vllm_recall_log.md`):** Reproduced via `VLLM_ENABLE_V1_MULTIPROCESSING=0 .venv-vllm/bin/python scripts/bench_vllm_recall.py` with non-repeating varied filler: `32K` (`37K` tok) and `128K` (`127.9K` tok) mid-document needles miss with orbital OFF (`42.5K` and `46.0K tok/s`) and pass with orbital ON (**`29.1K`–`32.8K tok/s`**); contested `128K` 5-hop variable tracking passes on both chains (`V5 → 847291`, `W5 → 319042`, all 10 hops in `[recalled pool]`, **`31.2K`–`31.3K tok/s`**); and `128K` competing-value update retires `ALPHA-111` and returns `BETA-999` (**`33.8K tok/s`**).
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
- `src/sgf/runner.py` — Continuous cross-chunk surprisal, long-doc chunking, and turn loop
- `scripts/eval_chat_template.py` — Qwen3.5 chat-template + Instruct sampling evaluation
- `scripts/bench_vllm_recall.py` — Live vLLM Two-Tier SGF recall & speed benchmark (writes `benchmarks/vllm_recall_log.md`)
- `scripts/bench_vllm_concurrency.py` — Multi-stream (`1/2/4/8/16/32`) vLLM throughput, recall, VRAM & Host RAM sweep (writes `benchmarks/vllm_concurrency_log.md`)
- `scripts/bench_vllm_vs_stock_concurrency.py` — Head-to-head `32K` (`1..64` streams) Standard vLLM (`FLASH_ATTN`) vs. SGF (`CUSTOM`) comparison (writes `benchmarks/vllm_vs_stock_concurrency_log.md` & `.json`)
- `scripts/bench_vllm_resident_capacity.py` — RTX 4090 `--gpu-memory-utilization 0.85` short-prompt (`~1.5K`-tok) active-batch (`320/320`) & pre-allocated fixed-size slot-pool (`832` slots: `64` active + `768` parked) sweep (writes `benchmarks/vllm_resident_capacity_log.md`)
- `benchmarks/vllm_throughput_log.md` — Post-hardening `8 × 2,048 / 64` Stock vs. SGF `vllm bench throughput` log (`10,824.48` vs. `12,172.30 tok/s`, `88.9%`)
- `benchmarks/vllm_recall_log.md` — Varied-filler vLLM recall & throughput log (`1.5K` single-chunk, `32K` & `128K` orbital OFF vs ON)
- `benchmarks/vllm_concurrency_log.md` — Logged `1 / 2 / 4 / 8 / 16 / 32`-stream `4K` throughput, recall, VRAM & Host RAM results
- `benchmarks/vllm_vs_stock_concurrency_log.md` — Logged `1 / 4 / 8 / 16 / 32 / 64`-stream `32K` (`2.1M` tok) Stock vs. SGF streaming results
- `benchmarks/vllm_resident_capacity_log.md` — Logged `320/320` short-prompt active-batch & `832`-slot pre-allocated pool (`64` active + `768` parked) capacity on RTX 4090
- `HILLCLIMB.md` — Detailed GPU kernel & Two-Tier Orbital optimization specification
- `SPEC.md` — Full clean-room technical specification

## License

Apache-2.0
