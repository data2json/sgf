# Coding Agent Instructions — Semantic Gravity Fields (`AGENTS.md`)

`SPEC.md` in this directory is the single source of truth for the clean-room implementation of **Semantic Gravity Fields (SGF)** (`arXiv:2612.17084v1`). Read `SPEC.md` completely before creating or modifying any code.

---

## 1. Environment, Tooling & Licensing Rules

* **Package Manager (`uv` only):** Use `uv` exclusively (`uv sync`, `uv add`, `uv run pytest`, `uv run ruff check`, `uv run ruff format --check`, `uv run mypy src tests`). Never invoke `pip`, `pip install`, `conda`, or system Python directly.
* **Python, Wheels & Acceleration Extensions:** Target Python `>=3.12` on `thegreenbox` (Ubuntu 24.04, NVIDIA RTX 4090 24 GB). Prefer pre-built binary wheels for `torch`, `triton`, `transformers`, `flash-linear-attention`, and `pydantic` v2; building permissive upstream CUDA/C++ acceleration packages (such as `causal-conv1d`) from source via `uv` is permitted when pre-built wheels are unavailable for the active Python/PyTorch ABI. Implement SGF's own custom fused GPU operations in pure PyTorch (`torch.compile`-friendly) or `@triton.jit`.
* **Permissive FOSS Licensing Only:** Every runtime and dev dependency must carry a permissive license (`Apache-2.0`, `MIT`, `BSD-2-Clause`, `BSD-3-Clause`, or `PSF-2.0`). Packages licensed under `GPLv3`, `AGPLv3`, or any `*GPLv3` variant are strictly prohibited.
* **Code Quality Gates:** Every commit/milestone must pass:
  * `uv run ruff check src tests`
  * `uv run mypy src tests`
  * `uv run pytest -q`

---

## 2. Non-Negotiable Architecture & GPU Invariants

1. **Zero Host-Device Syncs in Hot Loops:** Inside `SGFCache.update()`, well absorption, pairwise merge, and read-position frame mapping, do **not** call `.item()`, `.cpu()`, `.numpy()`, `.tolist()`, `nonzero()` (dynamic-shape sync), or `torch.cuda.synchronize()`. Use fixed-shape masks (`valid_mask: [H_kv, C]`) and tensorized reductions so the decode loop remains CUDA-graph and `torch.compile` compatible.
2. **Pre-Allocated Resident Footprint:** Allocate per-layer resident tensors (`kappa`, `nu`, `mass`, `pos`, `attn_ema`, `monopoly_steps`, `topic_id`, `codebook`, `anchor`, `recalled`, `bridge`, `window`) upfront at cache initialization. Once true token length $L > A + S$, `SGFCache` persistent GPU memory must stay completely flat ($\pm 0.5\text{ MB}$).
3. **Hybrid Backbone Awareness (`Qwen/Qwen3.5-0.8B` & `Qwen/Qwen3.5-4B`):** `Qwen3.5` alternates fixed-state Gated DeltaNet linear layers with global full-attention layers. Inspect each layer type at initialization: attach `SGFFieldLayer` **only** to unbounded global full-attention layers, and delegate linear-attention / fixed sliding-window layers untouched to their native fixed-size state buffers. Support pure full-attention models (`Llama`, `Qwen2.5`) seamlessly through the same layer-type predicate.
4. **Heuristic Isolation:** Keep all four clean-room approximations for patent-withheld components—pairwise merge cost $C(i, j)$, sharpness/monopoly rules, surprisal write gate, and two-stage recall scorer—isolated in `src/sgf/heuristics.py` and configured via `Pydantic` v2 (`SGFHeuristicsConfig`) with zero magic constants scattered across `field.py` or `cache.py`.
5. **No Prompt Injection for Recall:** Rehydrated orbital records must enter attention strictly as pre-RoPE $(k_{\text{pre}}, v)$ blocks inside `[recalled pool]`, generated via a shared-weight prefill from position `0` on `[anchor_ids] + [preceding_128tok_ids] + [record_markup_ids]`. Never paste recalled text into the user prompt or system prompt.

---

## 3. Repository Layout

```text
/projects/sgf/
├── AGENTS.md
├── SPEC.md
├── pyproject.toml
├── src/
│   └── sgf/
│       ├── __init__.py
│       ├── config.py           # Pydantic v2 SGFConfig & SGFHeuristicsConfig (S=1024 defaults)
│       ├── rope.py             # Float-position RoPE, exact orthogonal inverse RoPE, composed shift
│       ├── heuristics.py       # Merge cost C(i,j), sharpness/monopoly rules, surprisal gate, recall scorer
│       ├── field.py            # Pre-allocated WellState, sink LUT filter, disjoint batch merge, cummax frame
│       ├── cache.py            # SGFCache (transformers Cache interface) targeting global attention layers
│       ├── orbital_store.py    # Statement splitter, RAM inverted index + LRU, SQLite WAL store, EOF freq summary
│       ├── orbital_recall.py   # Lexical IDF + 1-hop link expansion, shared-weight KV rehydrator & attn reranker
│       └── runner.py           # Sec. 3.5 long-doc body/tail chunking & Sec. 3.6 conversational turn engine
└── tests/
    ├── test_rope.py            # Round-trip & composed-shift precision tests (fp32 & bf16)
    ├── test_frame_and_merge.py # Age map, cummax gap invariants to L=10M, mass conservation & logit bias
    ├── test_flat_vram.py       # Qwen/Qwen3.5-0.8B 4K -> 128K+ streaming flat-VRAM & finite-logit assertion
    ├── test_orbital_store.py   # Surprisal gate, entity superseding chains, SQLite paging & EOF freq record
    └── test_end_to_end_niah.py # Decoupled recall_hit_rate vs answer_match on NIAH, 5-hop VT & competing updates
```

---

## 4. Ordered Verification Gates

Execute and verify these gates sequentially. Do not advance to the next gate until `ruff`, `mypy`, and `pytest` pass on the current gate.

### Gate 1 — Project Scaffold, Config & RoPE Algebra (`config.py`, `rope.py`)

* Initialize `pyproject.toml` (`requires-python = ">=3.12"`, `Apache-2.0` license, `src/` layout, `ruff`, `mypy`, `pytest`).
* Implement `SGFConfig` and `SGFHeuristicsConfig` in `src/sgf/config.py` matching Section 2.1 and Section 4 of `SPEC.md`.
* Implement `apply_rope_pos`, `invert_rope_pos`, and `composed_rope_shift` in `src/sgf/rope.py` supporting partial rotary dimensions (`rotary_dim <= head_dim`, important for `Qwen3.5`) and float32 frame coordinates.
* **Acceptance Check (`tests/test_rope.py`):** Max round-trip error $< 10^{-5}$ (`fp32`) and $< 5 \times 10^{-3}$ (`bf16`) across arbitrary positions up to $t = 10^7$ and partial rotary fractions (`0.25`, `0.5`, `1.0`).

### Gate 2 — Resident Field, Merge Kernel & Frame Mapper (`heuristics.py`, `field.py`)

* Implement pre-allocated `SGFFieldLayer` tensors, sink-token boolean LUT filtering, online EMA topic codebook updates, batched pairwise merge cost $C(i, j)$, greedy disjoint pair merging with mass conservation and sharpness/monopoly rules, $+\ln M_i$ attention logit bias generation, and the `torch.cummax` minimum-gap frame mapper.
* **Acceptance Check (`tests/test_frame_and_merge.py`):**
  * Fuzz $L \in [10^3, 10^7]$ and active well counts $n \in [1, 384]$: verify $g_{\text{far}} \le x_0 < \dots < x_{n-1} \le g_{\text{near}}$ and $\min_i (x_{i+1} - x_i) \ge \text{gap} - 10^{-5}$.
  * Verify total non-sink token mass $\sum_i M_i$ is conserved across 1,000 consecutive absorptions (except when monopoly release explicitly resets mass) and confirm zero CUDA host-device syncs via `torch.cuda.set_sync_debug_mode("error")`.

### Gate 3 — `Qwen/Qwen3.5-0.8B` Global-Layer Hook & Flat-VRAM Proof (`cache.py`)

* Implement `SGFCache` wrapping global full-attention layers of `Qwen/Qwen3.5-0.8B` (leaving Gated DeltaNet layers on their native recurrent state) and injecting the additive $+\ln M_i$ logit bias + bounded frame RoPE positions.
* **Acceptance Check (`tests/test_flat_vram.py`):** Stream $64\text{K}$ to $128\text{K}$ tokens in $2,048$-token chunks with `orbital=False` on RTX 4090. Verify `torch.cuda.memory_allocated()` delta between $8\text{K}$ and $128\text{K}$ is within $\pm 0.5\text{ MB}$, all logits remain finite, and greedy continuation produces coherent non-looping text.

### Gate 4 — Surprisal-Gated Orbital Store & Shared-Weight KV Rehydrator (`orbital_store.py`, `orbital_recall.py`)

* Implement statement segmentation, zero-extra-pass prefill NLL surprisal gating, `(entity, attribute)` superseding chains, `4 MB` RAM inverted index + SQLite WAL paging, and EOF word-frequency summary records.
* Implement Stage 1 lexical IDF + 1-hop graph expansion and Stage 2 shared-weight batched prefill (`[anchor][preceding_128tok][record_markup]` from position `0`), slicing `record_markup` pre-RoPE KV states, query-key attention reranking, and packing into `[recalled pool]`.
* **Acceptance Check (`tests/test_orbital_store.py`):** Verify high-surprisal passkeys/quotes pass the gate while low-surprisal filler drops, updated values retire prior records via `supersedes_id`, disk-paged records remain selectable before Stage 2 runs, and rehydrated KV shapes match `[H_kv, R_cur, D_h]` with zero prompt text mutation.

### Gate 5 — End-to-End Turn Runner & Decoupled Recall Suite (`runner.py`)

* Implement `SGFRunner` executing Section 5 of `SPEC.md` (both conversational delta turns and long-document `body`/`tail` ingestion).
* **Acceptance Check (`tests/test_end_to_end_niah.py`):** Run synthetic `niah_single`, `niah_multikey`, 5-hop `variable_tracking`, and competing-value update probes at $32\text{K}$ and $128\text{K}$ tokens on `Qwen/Qwen3.5-0.8B`, reporting decoupled `orbital_recall_hit_rate` ($\ge 95\%$ target on synthetic needles/chains) alongside `end_to_end_accuracy` and resident VRAM MB.
