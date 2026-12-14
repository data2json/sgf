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

### vLLM V1 Backend Plugin (Resident Field Tier)

`sgf` registers a vLLM V1 `CUSTOM` attention backend (`sgf.vllm_backend.SGFAttentionBackend`) via `[project.entry-points."vllm.general_plugins"]`:

- **Scope boundary:** The Hugging Face `SGFRunner` + `SGFCache` stack implements the full two-tier system (**Resident Field** + **Surprisal-Gated SQLite/RAM Orbital Memory** + Stage 2 shared-weight KV rehydration). The vLLM V1 plugin implements the **Resident Field tier** (`anchor + gist + bridge + window`, `A = 64` default anchor via `SGF_VLLM_ANCHOR_SIZE`, fused pure-Triton `+ln(M_i)` attention, live 1-token GQA monopoly EMA/release, runner `req_idx` slot isolation with LRU buffer recycling, and `customize_spec` dummy-page shrinking for `128K+` flat-VRAM serving). Pass `--no-enable-prefix-caching` when sharing common prefixes across requests so vLLM does not skip prefill tokens before SGF ingests them.

```bash
vllm bench throughput \
  --model Qwen/Qwen3.5-0.8B \
  --dtype bfloat16 \
  --max-model-len 131072 \
  --gpu-memory-utilization 0.5 \
  --enforce-eager \
  --language-model-only \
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
- `src/sgf/vllm_backend.py` — vLLM V1 `CUSTOM` `AttentionBackend` (Resident Field tier, `128K+` flat-VRAM `customize_spec`)
- `src/sgf/orbital_store.py` — Statement splitter, superseding chains, RAM index/LRU + SQLite WAL
- `src/sgf/orbital_recall.py` — Stage 1 IDF + 5-hop closure & Stage 2 shared-weight KV rehydration
- `src/sgf/runner.py` — Continuous cross-chunk surprisal, long-doc chunking, and turn loop
- `scripts/eval_chat_template.py` — Qwen3.5 chat-template + Instruct sampling evaluation
- `SPEC.md` — Full clean-room technical specification

## License

Apache-2.0
