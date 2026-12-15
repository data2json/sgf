# SGF Performance Hill-Climbing Specification (`HILLCLIMB.md`)

This document is an explicit, implementation-ready performance roadmap for an autonomous programming agent optimizing **Semantic Gravity Fields (SGF)** on `thegreenbox` (NVIDIA RTX 4090 24 GB).

Read `AGENTS.md` and `SPEC.md` first. Every optimization below **must** preserve all architectural, numerical, licensing, and safety invariants defined in `AGENTS.md` and `SPEC.md`.

---

## 1. Hardware, Target Model Geometry & Current Baselines

### 1.1 Hardware & Model Constants (`Qwen/Qwen3.5-0.8B`)

* **GPU:** NVIDIA RTX 4090 (`sm_89` Ada Lovelace, `24 GB` GDDR6X, `1,008 GB/s` HBM bandwidth, `72 MB` L2 cache, **`128` SMs**, `82.6 TFLOPS` FP32 SIMT vs. **`330.3 TFLOPS` BF16 Tensor Core MMA**).
* **Backbone (`Qwen/Qwen3.5-0.8B`, `bfloat16`):**
  * `24` transformer layers: `18` Gated DeltaNet linear-attention layers (untouched) + **`6` global full-attention layers** wrapped by `SGFAttentionImpl` / `SGFCache`.
  * `H_q = 8`, `H_kv = 2` (`GROUPS = H_q // H_kv = 4`), `head_dim = 256`.
  * **Partial RoPE:** `partial_rotary_factor = 0.25` $\implies$ **`rotary_dim = 64` (`HALF_ROT = 32`)**; the trailing **`192` of `256` head dimensions (`75%`) are unrotated pass-through channels**.
* **Default SGF Resident Geometry (`SGFConfig` + `SGFSessionPool`):**
  * `anchor_target (A) = 64` (env `SGF_VLLM_ANCHOR_SIZE`, max `128`), `n_wells = 384`, `bridge_size (B) = 64`, **`well_capacity (C) = 448`**, `recalled_max (R_max) = 192`, `window_size (W) = 384`, `frame_span (S) = 1024`, `num_topics (K_topics) = 64`.

### 1.2 Baseline Metrics (Commit `2a938e8`)

| Benchmark | Workload | Current SGF Baseline | Reference / Ceiling |
| :--- | :--- | :--- | :--- |
| **Throughput (`benchmarks/vllm_throughput_log.md`)** | `vllm bench throughput` (`8 × 2,048 in / 64 out`, `--enforce-eager`, `CUSTOM`) | **`10,510.06` total tok/s** (`318.49` out tok/s, `4.98` req/s) | Stock C++ `FLASH_ATTN` (unbounded KV): **`12,141.28` tok/s** (`86.6%` achieved) |
| **Two-Tier Recall (`benchmarks/vllm_recall_log.md`)** | `128K` single-needle (`127,902` tok), Orbital **OFF** vs. **ON** | OFF: **`4.27 s` (`29,935.6` tok/s)**<br>ON: **`5.60 s` (`22,824.3` tok/s)** | Eliminate most of the **`+1.33 s`** Orbital CPU/rehydration overhead (`target: <= 4.65 s`, `>= 27.5K tok/s`) |
| **Two-Tier 5-Hop VT (`benchmarks/vllm_recall_log.md`)** | `128K` contested 5-hop VT (`10` recalled records), Orbital **ON** | **`5.82–5.83 s` (`21,815–21,865` tok/s)** (`10/10` hops recalled, **PASS**) | Cut 10 serial `llm.generate` calls to 1–2 batched calls (`target: <= 4.75 s`, `>= 26.8K tok/s`) |
| **Concurrency (`benchmarks/vllm_concurrency_log.md`)** | `1 / 2 / 4 / 8 / 16 / 32` streams (`~4K` in / `12` out, Resident tier) | Peak **`32,936.0` tok/s** (16 streams), `32/32` recall, `1,064.2 MB` SGF pool | Must maintain `32/32` recall & flat `1,064.2 MB` SGF VRAM |

---

## 2. Hard Invariants & Known Triton Pitfalls (Read Before Editing)

1. **Zero Host-Device Syncs in Hot Loops:** Never introduce `.item()`, `.cpu()`, `.numpy()`, `.tolist()`, `nonzero()`, or `torch.cuda.synchronize()` inside `SGFFieldLayer`, `SGFCache.update()`, or `SGFAttentionImpl.forward()`. (`tests/test_frame_and_merge.py` runs under `torch.cuda.set_sync_debug_mode("error")`.)
2. **Flat Resident VRAM:** Pre-allocate any new per-layer or per-pool scratch buffers once in `SGFFieldLayer.__init__` or `SGFSessionPool.__init__` (updating `SGFFieldLayer.resident_bytes()` if per-layer persistent state grows, while keeping total 6-layer cache state `< 25 MB/request` and flat within `±0.5 MB` from `8K` to `128K+` in `tests/test_flat_vram.py`).
3. **Heuristic Isolation:** Keep merge-cost formula parameters inside `src/sgf/heuristics.py` reading from `SGFHeuristicsConfig`.
4. **No Prompt Injection:** Stage 2 Orbital Recall must enter attention strictly via `layer.recalled_k` / `layer.recalled_v` (`[recalled pool]`).
5. **CRITICAL PITFALL — Triton JIT Stride & Divisibility Specialization:**
   * Triton specializes compiled kernels on pointer alignment (`% 16 == 0`), stride values (`stride == 1` vs. dynamic stride), and integer argument divisibility (`% 16 == 0`).
   * **Historical Regression (`autoresearch/classic-261214-2010` Run 1):** Warming a Triton kernel with a non-contiguous slice while runtime passed a contiguous tensor caused a mid-benchmark Triton JIT compilation during `vllm bench throughput`, dropping throughput from `10,367` to `7,680 tok/s`!
   * **Rule:** Every new or modified `@triton.jit` kernel **must** be pre-warmed in `SGFFieldLayer.__init__`, `SGFSessionPool.__init__`, or `SGFAttentionImpl._maybe_warmup_attn_and_monopoly()` with the **exact tensor layouts/strides and both `% 16 == 0` and `% 16 != 0` scalar lengths** used at runtime.
6. **FP32 Test Compatibility:** Unit tests instantiate `SGFFieldLayer` and `SGFSessionPool` with `dtype=torch.float32` and `head_dim in {32, 64, 128, 256}` on both CPU and CUDA. Guard `bf16`/`fp16` Tensor-Core paths with `USE_TC: tl.constexpr` (`dtype in (torch.bfloat16, torch.float16)`) so `float32` inputs continue to pass `atol=1e-3..1e-4` assertions.

---

## 3. Verification Gates & Benchmark Commands

Run all commands from `/home/essobi/sgf`.

### 3.1 Mandatory Correctness & Static Gates (Run After Every Edit)

```bash
uv run ruff check src tests scripts
uv run ruff format --check src tests scripts
uv run mypy src tests
uv run pytest -q
.venv-vllm/bin/python -m pytest -q tests/test_triton_attn.py tests/test_vllm_runner.py
```

### 3.2 Primary Throughput Benchmark (`8 × 2,048 / 64`)

Run at least 2 back-to-back trials (after system idle check via `nvidia-smi`) to separate true gains from `±40 tok/s` run-to-run noise:

```bash
.venv-vllm/bin/vllm bench throughput \
  --model Qwen/Qwen3.5-0.8B \
  --dtype bfloat16 \
  --max-model-len 16384 \
  --max-num-seqs 64 \
  --gpu-memory-utilization 0.5 \
  --enforce-eager \
  --language-model-only \
  --no-enable-prefix-caching \
  --attention-config '{"backend":"CUSTOM"}' \
  --input-len 2048 \
  --output-len 64 \
  --num-prompts 8
```

### 3.3 Two-Tier Orbital Recall & `128K` Speed Benchmark

All `9` Orbital-ON / single-chunk probes **must** report `PASS` (the `2` mid-document Orbital-OFF control probes `32K_mid_orbital_OFF` and `128K_mid_orbital_OFF` are expected `MISS` controls):

```bash
VLLM_ENABLE_V1_MULTIPROCESSING=0 .venv-vllm/bin/python scripts/bench_vllm_recall.py
```

### 3.4 Multi-Stream Concurrency Sweep (`1..32` Streams)

Must achieve `1/1`, `2/2`, `4/4`, `8/8`, `16/16`, and `32/32` exact anchor recall:

```bash
VLLM_ENABLE_V1_MULTIPROCESSING=0 .venv-vllm/bin/python scripts/bench_vllm_concurrency.py
```

---

## 4. Ordered Optimization Workpackages (`WP-1` through `WP-8`)

Execute one workpackage at a time. Benchmark, verify all gates, and keep/commit or revert before starting the next workpackage.

---

### WP-1: `64×64` BF16 Tensor-Core `_sgf_merge_nn_kernel` + Pre-Normalized `unit_kappa` (Highest Prefill Impact)

* **Target Files:**
  * `src/sgf/heuristics.py` lines `107–259` (`_sgf_merge_nn_kernel`, `compute_merge_nearest_neighbors`)
  * `src/sgf/field.py` lines `111–203` (`_sgf_token_topic_and_scatter_kernel`), lines `378–446` (`_sgf_combine_pairs_kernel`), lines `587–822` (`SGFFieldLayer.__init__`), lines `1192–1238` (`_merge_to_budget`)
  * `src/sgf/vllm_backend.py` lines `2369–2384` (`_forward_batched_empty_prefills` state copy)
* **Bottleneck Diagnosis:**
  * During a `2,048`-token prefill (`A=64, W=384, N_wells=384, B=64`), `absorb_tokens` runs `19` times per global layer (`114` launches per batch; `~11,880` launches on a `128K` prefill).
  * In `_sgf_merge_nn_kernel` (`heuristics.py:143–175`), `head_dim == 256` forces `BLOCK_I = 16, BLOCK_J = 16, num_stages = 1`. Each block loads `bf16` `kappa`, casts to `fp32`, recomputes `norm_j = tl.sqrt(tl.sum(k_j * k_j, axis=1))` inside the inner `start_j` loop (`28 × 28 = 784` vector norms per head!), and calls `tl.dot(u_i, tl.trans(u_j), allow_tf32=False)`, which executes on **FP32 SIMT CUDA cores (`82.6 TFLOPS`)** instead of **BF16 Tensor Cores (`330.3 TFLOPS`)**.
* **Implementation Specification:**
  1. **Pre-allocate `self.unit_kappa` (`[H_kv, C, D_h]`, same `dtype` as `self.kappa`) in `SGFFieldLayer.__init__`** (and include it in `resident_bytes()` or maintain it as a derived merge workspace buffer `_unit_kappa_buf`; note: `2 * 448 * 256 * 2 B = 448 KB/layer`, `2.6 MB` across 6 layers — well under the `25 MB` budget, or compute `unit_kappa` once at the start of each merge round via a 1-pass `[C, D_h]` row-normalization kernel `(cdiv(C, 32), H_kv)` so `resident_bytes()` in `SGFFieldLayer` does not even change if `bf` / per-pool scratch is used, OR maintain `self._unit_kappa_buf` on `SGFFieldLayer` excluded from logical state / updated in `_sgf_token_topic_and_scatter_kernel` and `_sgf_combine_pairs_kernel`).
     * *Tip:* Computing `unit_kappa` in a tiny pre-pass kernel `_sgf_normalize_kappa_kernel[(cdiv(cap, 16), h_kv)]` right inside `compute_merge_nearest_neighbors` (writing into a caller-supplied `unit_buf: Tensor | None` of shape `[H_kv, C, D_h]` in `kappa.dtype`) requires **zero changes** to `_sgf_token_topic_and_scatter_kernel`, `_sgf_combine_pairs_kernel`, or `_forward_batched_empty_prefills` copy lists, and normalizes each of the `448` rows **once** instead of `28` times!
  2. **Upgrade `_sgf_merge_nn_kernel` to BF16/FP16 Tensor-Core MMA:**
     * Pass `USE_TC_DOT: tl.constexpr = kappa.dtype in (torch.bfloat16, torch.float16)`.
     * When `USE_TC_DOT` is `True`:
       * `u_i` (`[BLOCK_I, HEAD_DIM]`) and `u_j` (`[BLOCK_J, HEAD_DIM]`) stay in `bf16`/`fp16` (`unit_buf` already normalized in `fp32` then cast to `bf16`).
       * `cos_ij = tl.dot(u_i, tl.trans(u_j))` uses native `bf16` Tensor Cores accumulating directly into `fp32`!
       * Set **`BLOCK_I = 64, BLOCK_J = 64, num_stages = 2, num_warps = 4`** (for `C = 448`, `448 / 64 = 7` exact tiles with zero tail waste: **`7 × 7 = 49` Tensor-Core tiles** vs. `28 × 28 = 784` FP32 SIMT tiles — a **16× tile-count reduction**!).
     * When `USE_TC_DOT` is `False` (`float32` unit tests): keep the exact `fp32` `allow_tf32=False` path (`BLOCK_I = 16 if head_dim == 256 else 32`).
  3. **Warmup:** Ensure `SGFFieldLayer.__init__` warms `compute_merge_nearest_neighbors` with `unit_buf` so zero JIT occurs during benchmarks.
* **Verification:**
  * `tests/test_frame_and_merge.py` (`test_mass_conservation_and_logit_bias_over_1000_absorptions`) and `tests/test_triton_attn.py` (`out_bp` vs `out_sp0` mass parity `atol=1e-3`) must pass.

---

### WP-2: BF16 Tensor-Core Topic Assignment (`[64, 256] @ [256, 64]`) + Pre-Normalized Codebook

* **Target Files:**
  * `src/sgf/field.py` lines `111–235` (`_sgf_token_topic_and_scatter_kernel`, `_sgf_update_codebook_ema_kernel`), lines `597–602` & `978–1024` & `1100–1146`
  * `src/sgf/vllm_backend.py` lines `2377–2378` (if a persistent `codebook_norm` buffer is added)
* **Bottleneck Diagnosis:**
  * `_sgf_token_topic_and_scatter_kernel` launches `(b_max=64, h_kv)` blocks (1 token per block!) and executes a **64-iteration sequential `for t in range(0, k_topics):` loop** (`field.py:173–179`), loading the entire `64 × 256` `fp32` codebook (`64 KB`) in every single token block (`64 × 64 KB = 4 MB` per head = `64 MB` L2 traffic per absorb × `19` absorbs = `1.2 GB`/layer!) and recomputing `tl.sqrt(tl.sum(cb_t * cb_t))` `4,096` times per head!
* **Implementation Specification:**
  1. Pre-allocate `self._codebook_norm_bf16` (or `self.codebook_norm` `[H_kv, K_topics, D_h]` in `self.dtype`, zero-initialized on `reset()` and copied in `_forward_batched_empty_prefills`).
  2. In `_sgf_update_codebook_ema_kernel` (`field.py:206–234`), whenever `cnt > 0.0` updates `cb_new`, immediately compute `cb_unit = cb_new / (tl.sqrt(tl.sum(cb_new * cb_new, axis=0)) + cosine_eps)` and store `cb_unit.to(CbNorm_ptr.dtype.element_ty)` into `codebook_norm`!
  3. Replace the per-token scalar loop for `m >= 16` (including `m = 64` in `absorb_tokens` and `m = 384` tiled by `BLOCK_M = 64` in `bulk_init_wells`) with a **tiled `[BLOCK_M=64, HEAD_DIM] × [HEAD_DIM, BLOCK_K=64]` Tensor-Core kernel** (`grid = (cdiv(m, 64), h_kv)` when `k_topics == 64`):
     * Load `[64, HEAD_DIM]` of `K_in`, normalize rows in `fp32` (`k_norm`), cast to `bf16` (when `USE_TC_DOT`), load `[64, HEAD_DIM]` of `codebook_norm` **once per head**, compute `sims = tl.dot(k_norm_tc, tl.trans(cb_norm_tc))` (`[64, 64]`), and take `best_topic = tl.argmax(sims, axis=1)` (`[64]`)!
     * Scatter surviving tokens to `FreeIdx_ptr` and `tl.atomic_add` into `TopicSum_ptr` / `TopicCnt_ptr` (note: for `bulk_init_wells` where `m = 384`, `FreeIdx_ptr` is `_bulk_idx_buf` with stride `c`, whereas `absorb_tokens` uses `_free_idx_buf` with stride `b_max` — keep `free_stride` explicit!).
  4. **Warmup:** Warm both `m = 64` (`absorb_tokens`), `m = 1` (single-token / unaligned tail), and `m = 384` (`bulk_init_wells`) in `SGFFieldLayer.__init__`, then reset buffers.

---

### WP-3: Causal Early-Exit (`hi_n`) & GQA-Packed Split-K Decode in `sgf_triton_attention`

* **Target Files:**
  * `src/sgf/triton_attn.py` lines `21–252`
  * `src/sgf/vllm_backend.py` lines `529–556` (`SGFSessionPool` Split-K workspace) and `1097–1205` (`_maybe_warmup_attn_and_monopoly`)
* **Bottleneck Diagnosis:**
  1. **Prefill (`Q > 1`) Causal Waste:** In `_sgf_attn_fwd_kernel` (`triton_attn.py:89`), `for start_n in range(0, k_len, BLOCK_N):` iterates all the way to `k_len` for every `pid_m`. On `Q = 2,048` chunked prefills (`k_len = 2,944`, `causal_start = 896`), `pid_m = 0` (`offs_m = 0..31`) computes `tl.dot(q, k^T)` and `tl.dot(p, v)` across `2,016` future tokens that are 100% masked to `-inf` (**~35% of total prefill attention FLOPs and HBM bandwidth wasted**).
  2. **Decode (`Q == 1`) GQA & Occupancy Waste:** On `8 × 2,048 / 64` decode (`B = 8, H_q = 8, H_kv = 2, G = 4, K ≈ 961, D_h = 256`), `grid = (1, 8, 8) = 64` blocks leaves **64 of 128 SMs idle**, puts `1` valid row + `15` zero rows into `BLOCK_M = 16` `tl.dot`, and reads the exact same `[K, 256]` `K` and `V` tensors **4 separate times** per KV head across the 4 GQA query heads.
* **Implementation Specification:**
  * **Part A — Two-Phase Causal Loop + `exp2` in `_sgf_attn_fwd_kernel` (`Q > 1`):**
    * Upper bound for `pid_m`: `hi_n = tl.minimum(k_len, causal_start + (pid_m + 1) * BLOCK_M)` (when `causal_start >= 0`; note `causal_start = k_len - q_len`).
    * Unmasked full-tile bound: `full_n = (tl.minimum(k_len, tl.maximum(causal_start + pid_m * BLOCK_M, 0)) // BLOCK_N) * BLOCK_N`.
    * **Loop 1 (`range(0, full_n, BLOCK_N)`):** No `n_mask` needed on `K`/`V`/`Bias` loads (`offs_n < k_len` is guaranteed!) and **no `is_future` comparison/masking** (`offs_n <= causal_start + offs_m` is guaranteed for all pairs in the tile!). Only `slot_bias` `-inf` entries can mask gist slots.
    * **Loop 2 (`range(full_n, hi_n, BLOCK_N)`):** At most `1–2` boundary tiles applying `is_future | (~n_mask)`.
    * Optional fast math: multiply `qk` and `slot_bias` by `RCP_LN2 = 1.4426950408889634` and use `tl.math.exp2` (hardware single-cycle MUFU instruction on Ada), remembering to convert `lse_val` back to natural log (`m_i * LN2 + tl.log(l_i)`) when `WRITE_LSE=True`!
  * **Part B — GQA-Packed Split-K Decode Kernel (`q_len == 1`, `USE_TC_DOT=True`, `num_kv_groups <= 16`):**
    * Dispatch when `q_len == 1 and use_tc and num_kv_groups <= 16 and k_len >= 128`:
      * Choose `SPLIT_K = 8` (when `bsz <= 8` and `k_len >= 512`) or `SPLIT_K = 4` (`grid = (SPLIT_K, h_kv, bsz)` $\implies$ `8 × 2 × 8 = 128` blocks = **100% SM occupancy** on RTX 4090!).
      * Each block `(pid_s, pid_hkv, pid_b)` loads all `G = num_kv_groups` query heads `[pid_hkv * G .. pid_hkv * G + G - 1]` into rows `0..G-1` of a `[16, HEAD_DIM]` `bf16` register tile (padding rows `G..15` with `0.0`).
      * Processes its assigned slice `[s_start, s_end)` of `K`, `V`, and `Bias` in `BLOCK_N = 64` tiles — reading **`K` and `V` once per `h_kv` instead of `G = 4` times** — and writes partial `(m_part, l_part, acc_part)` to pre-allocated module/pool workspace `[B, H_q, SPLIT_K, D_h]` + `[B, H_q, SPLIT_K, 2]`.
      * Launch a tiny reduction kernel `_sgf_splitk_reduce_kernel[(h_q, bsz)]` (`64` blocks, reading `SPLIT_K = 4..8` vectors) that writes final `Out` (`[B, H_q, 1, D_h]`) and `LSE` (`[B, H_q]` when `WRITE_LSE=True`).
    * **Pre-allocate** Split-K partial buffers (or lazy-grow once like `lse_buf`) and **pre-warm** in `_maybe_warmup_attn_and_monopoly()` for both `WRITE_LSE=True` and `WRITE_LSE=False`, and both `out=None` and strided `out=dq.unsqueeze(2)`!
* **Verification:**
  * `tests/test_triton_attn.py` checks `q_len in (1, 64)` across `head_dim in (64, 128, 256)` and `dtype in (fp32, bf16)` (`max_err < 1e-2` in `bf16`, `< 1e-3` in `fp32`), plus LSE-driven `attn_ema > 0.0`. Add explicit `q_len = 1, k_len = 961` and `q_len = 512, k_len = 1408` parity tests against `_reference_sgf_attention` (including `out_lse` parity!).

---

### WP-4: Fuse `_sgf_gist_attn_from_lse_kernel` + `_sgf_monopoly_batch_inplace_kernel` into One Launch

* **Target File:** `src/sgf/vllm_backend.py` lines `222–333` and `1732–1826` (`_update_monopoly_from_lse`)
* **Bottleneck Diagnosis:**
  * Every decode step across all 6 global layers (`6 × 64 = 384` times per `64`-token generation), `_update_monopoly_from_lse` launches **two** kernels:
    1. `_sgf_gist_attn_from_lse_kernel` with `grid = (cdiv(448, 16) = 28, H_kv, B)`, which reloads `q_g` (`GROUPS × 256`) and `lse_g` **28 times** per `(H_kv, B)` and writes `[B, H_kv, 448]` `fp32` probabilities to `gist_attn_buf` in DRAM.
    2. `_sgf_monopoly_batch_inplace_kernel` with `grid = (H_kv, B)`, reading `gist_attn_buf` back from DRAM to compute `tl.sum(step_attn)` and update `ema`, `mass`, `monopoly_steps`.
* **Implementation Specification:**
  1. Write a single fused kernel `_sgf_fused_lse_monopoly_kernel` with `grid = (self.num_kv_heads, bsz)` (for `C <= 512`, `BLOCK_C = 512`, `BLOCK_TILE = 32`):
     * Load `g_off = tl.load(GOff_ptr + pid_b)` and the 4 layer pointers (`mass_ptr`, `ema_ptr`, `steps_ptr`, `valid_ptr`) from `PtrTable_ptr + pid_b * 4`.
     * Load `q_grp` (`[16, HEAD_DIM]` `bf16` with rows `0..GROUPS-1` populated, or `GROUPS` vectors `[HEAD_DIM]` in registers) and `lse_g` (`[GROUPS]`) **once**.
     * Loop `for tile_idx in tl.static_range(0, BLOCK_C // 32):` (`14` tiles for `cap = 448`), loading `[32, HEAD_DIM]` of `KRead_ptr` (`g_off + start_c ..`) and `[32]` of `Bias_ptr`, computing `prob_tile` (`[32]` average across `GROUPS`), accumulating `gist_total += tl.sum(prob_tile)`, and storing `prob_tile` into `GistAttn_ptr` (L1/L2 scratch) or holding in registers / updating in a second register pass.
     * *(Even cleaner 1-kernel register/L1 pattern):* Since `cap = 448 <= 512`, storing `prob_tile` (`32` floats) to `GistAttn_ptr` in pass 1 of the **same threadblock** and reading `[0..BLOCK_C)` back in pass 2 of the **same threadblock** hits **100% L1 cache**, eliminates the second kernel launch barrier completely, loads `q_g` **once instead of 28×**, and avoids `BLOCK_C × HEAD_DIM` register pressure! (Call `tl.debug_barrier()` between pass 1 stores to `GistAttn_ptr` and the vectorized `BLOCK_C` load in pass 2 if different warps/lanes touch different `offs_c`, or have each lane accumulate its own `offs_c` slots in registers: with `BLOCK_C = 512` and `BLOCK_TILE = 32`, `512 / 32 = 16` scalars per vector — or simply `tl.debug_barrier()` after L1 store!)
  2. **Subtle Correctness Bonus:** If `tl.sum(release.to(tl.int32)) > 0` (a monopoly well's `mass` was reset to `1.0`), also write `0.0` (`ln(1.0)`) to `Bias_ptr + pid_b * stride_bb + pid_h * stride_bh + g_off + offs` where `release` is `True` so cached `dec_bias_buf` reflects the released logit bias immediately without waiting for the next `absorb_tokens`!
  3. **Warmup:** Update `_maybe_warmup_attn_and_monopoly()` to warm `_sgf_fused_lse_monopoly_kernel`.

---

### WP-5: Fused Batched Partial-RoPE Gist Update & Zero-Cold-Miss Decode Slot Handoff

* **Target File:** `src/sgf/vllm_backend.py`
  * Lines `170–220` (`_sgf_gist_rope_and_bias_into_kernel`), `755–795` (`write_gist_rope_into`)
  * Lines `389–466` (`_sgf_batched_decode_tail_step_kernel` partial-RoPE redundant loads/stores)
  * Lines `2047–2120` (`_run_batched_decode` gist refresh & step-0 cold-slot initialization)
  * Lines `2358–2393` (`_forward_batched_empty_prefills` per-request scatter copies)
* **Bottleneck Diagnosis:**
  1. **Partial-RoPE Traffic Waste (`Qwen3.5` has `rotary_dim = 64`, `head_dim = 256`):**
     * In `_sgf_gist_rope_and_bias_into_kernel` (`vllm_backend.py:201–213`), when `WRITE_BIAS=False` (every 8th decode step refreshing gist RoPE positions in `dec_k`), `dec_k[..., 64:256]` (`75%` of the tensor!) is **already populated and invariant to RoPE position changes**. Yet the kernel loads all `256` dims of `kappa`, stores all `256` dims to `dec_k`, then reloads `kappa[..., :64]` and overwrites `dec_k[..., :64]` (`320` dims read + `320` dims written instead of `64` read + `64` written = **5× redundant memory traffic**!).
     * Similarly, in `_sgf_batched_decode_tail_step_kernel` (`vllm_backend.py:399–407` and `436–463`), `q_full` and `k_full` load/store all `256` dims and then reload and overwrite `:64`. Splitting into `offs_half` (`0..31`), `HALF_ROT + offs_half` (`32..63`), and pass-through `offs_pass` (`64..255` copied once) removes all duplicate loads and duplicate stores.
  2. **16 Serial Kernel Launches Every 8 Decode Steps:**
     * At `vllm_backend.py:2055`, `for i in range(bsz):` calls `write_gist_rope_into(ly, dec_k[i, :, g_off:g_end, :])` per request, launching `_sgf_gist_frame_pos_kernel[(2,)]` (only 2 SMs active!) + `_sgf_gist_rope_and_bias_into_kernel[(112, 2)]` = **`16` serial launches + `8` `torch.empty_like` allocations per layer** (`96` launches across 6 layers every 8 steps!).
  3. **~230 Tiny `.copy_()` Launches Across Prefill End → Decode Step 0:**
     * `_forward_batched_empty_prefills` (`vllm_backend.py:2358–2393`) runs `16` small `.copy_()`/`.zero_()` calls per request (`128` launches/layer), and decode step 0 (`vllm_backend.py:2067–2119`) immediately misses `dec_slot_owner` and runs another `~14` `.copy_()`/RoPE calls per request (`~112` launches/layer).
* **Implementation Specification:**
  1. Add `ROTARY_ONLY: tl.constexpr` to `_sgf_gist_rope_and_bias_into_kernel`: when `ROTARY_ONLY=True`, only load `src_col + offs_half` and `src_col + HALF_ROT + offs_half` (`64` dims) and store rotated `y1, y2` (`64` dims), skipping `offs_d` (`256` dims) completely. When `ROTARY_ONLY=False`, copy only pass-through dims `[2 * HALF_ROT : HEAD_DIM]` (when `2 * HALF_ROT < HEAD_DIM`) plus rotated `[0 : 2 * HALF_ROT]` once (zero double-writes!).
  2. Fuse batched gist frame-position computation + rotary update across `B` requests: pass a pointer table (`pos_ptr, valid_ptr, mass_ptr, kappa_ptr` + scalar `[l_f, g_far, g_near, wb]` per batch item `b`) into a batched `(H_kv, B_refresh)` frame+RoPE kernel (1–2 launches total for all `B` requests instead of `16` launches + `8` tensor allocations!).
  3. At the end of `_forward_batched_empty_prefills` (when `p_cnt <= dec_k_buf.shape[0]` and `self.pool.dec_slot_owner` has no conflicting dirty owners, or after flushing dirty slots), optionally pre-populate `dec_slot_owner[0..p_cnt-1]` (`dec_k_buf`, `dec_v_buf`, `dec_bias_buf`, `dec_tail_pre_k`, `dec_tail_pos`) in batched form so decode step 0 enters the `owner` fast path with **zero** cold-start copies.

---

### WP-6: Multi-Chunk `32K` / `128K` Prefill Fast Path (In-Place Partial RoPE + Direct Bulk Absorb)

* **Target File:** `src/sgf/vllm_backend.py`
  * Lines `704–715` (`shift_rope_scalar`)
  * Lines `1526–1601` (`_ingest_single_layer` non-empty chunk loop)
  * Lines `1707–1730` (`forward_single_request` chunks `1..N`)
* **Bottleneck Diagnosis:**
  * On `32K` (`18` chunks of `2,048`) and `128K` (`63` chunks of `2,048`), chunks `1..N` enter `forward_single_request` with `layer.total_tokens > 0`:
    1. `shift_rope_scalar(q_b, delta)` (`vllm_backend.py:704–715`) slices `x[..., :64].float()`, runs `_rotate_half` (`torch.cat`), casts back to `bf16`, and runs `torch.cat((shifted, x[..., 64:]), dim=-1)` — allocating a full `[1, 8, 2048, 256]` (`8 MB`) tensor and copying `192` unrotated channels across 5 eager PyTorch ops per chunk per layer!
    2. `_ingest_single_layer` (`vllm_backend.py:1526–1600`) loops `64` tokens at a time (`32` iterations per `2,048` chunk!), copying tokens into `window_k/v`, then copying them out of `window_k/v` into `bridge_k/v`, then calling `_flush_bridge_layer` (`~192` small slice copies per chunk per layer!).
* **Implementation Specification:**
  1. **Fast Triton Partial-RoPE Shift for 3D/4D Slices (`shift_rope_scalar`):**
     * Clone `x` once (`out = x.clone()`, or mutate a dedicated scratch buffer for `q_b` / `k_cur` since `q_b = query.transpose(0, 1).unsqueeze(0)` is non-owning view of `query` — **do NOT mutate caller `query` or `key` in-place unless confirmed unused downstream by vLLM; `out = x.contiguous()` makes a single contiguous copy** and a 1-launch Triton kernel rotates `out[..., :rotary_dim]` in-place using `cos_lut[abs_d]`, `sin_lut[abs_d]`, replacing 5 eager allocations/cats with 1 copy + 1 in-place `64`-dim rotary kernel!).
     * Even better: `k_cur` is shifted by `delta` (`frame_q_start - total_tokens`) for attention read, and then **immediately inverted from `frame_q_start` back to pre-RoPE** in `_ingest_single_layer` (`invert_rope_int_slice(k_cur, q_start, q_len)`)! Notice that `key` arriving from vLLM is **already at true positions `[total_tokens .. total_tokens + q_len - 1]`**, or after shifting to `[q_start .. q_start + q_len - 1]`, `q_start <= 1088` is **always inside `cos_lut` (`16,384`)**, whereas `total_tokens` at `128K` exceeds `cos_lut` — so inverting from `q_start` after shifting is actually *faster* because it hits the `cos_lut` Triton `_sgf_invert_rope_slice_kernel`! Keep that `q_start` LUT property intact.
  2. **Direct Ring-Bypass Bulk Absorption in `_ingest_single_layer` when `layer.window_len == w_max` and `q_len >= w_max + b_max`:**
     * When `layer.anchor_len == a_target`, `layer.window_len == w_max`, `not layer.tail_is_post_rope`, and `q_len >= w_max`:
       * All `b_cur` tokens currently in `bridge`, all `w_max` tokens currently in `window` (ordered `[head:w_max]` then `[:head]`), and the first `q_len - w_max` tokens of `k_store, v_cur` are chronologically older than the new trailing `w_max` window (`k_store[:, q_len - w_max :]`)!
       * Flush `(existing bridge + linearized window + k_store[:, :q_len - w_max])` directly through `layer.absorb_tokens(..., m=b_max)` in contiguous `64`-token slices (keeping any `< b_max` remainder in `layer.bridge_*`), and copy `k_store[:, q_len - w_max :]` / `v_cur[:, q_len - w_max :]` into `layer.window_k` / `layer.window_v` (`window_head = 0`) **once**!
       * Verify exact chronological order (`bridge` $\to$ `window[head:]` $\to$ `window[:head]` $\to$ `new[:q_len - w_max]`) so `absorb_tokens` receives the exact same 64-token batches as the ring loop!

---

### WP-7: Tier 2 Orbital CPU Indexing Fast Path (`OrbitalStore.ingest_text`)

* **Target Files:**
  * `src/sgf/orbital_store.py` lines `105–113`, `159–203`, `452–533`
  * `src/sgf/vllm_runner.py` lines `91–127` (`_index_body_statements`)
* **Bottleneck Diagnosis (`+1.1 s` of the `+1.33 s` `128K` Orbital overhead):**
  1. **Hidden 3rd Full-`128K` Single-Threaded Tokenization:** `SGFVLLMRunner.ask_document` encodes `prompt_text` (`128K` tokens) at `vllm_runner.py:258`, then `segment_statements` batch-encodes all ~8,000 split clauses (`128K` tokens) at `orbital_store.py:177`, **and then `OrbitalStore.ingest_text` line `480` calls `all_ids = tokenizer.encode(text, add_special_tokens=False)` a THIRD time on the entire `500 KB` `128K` body string** just to slice `all_ids[tok_start - 128 : tok_start]` for the 1–10 admitted statements!
  2. **16,000 PyTorch Tensor Slice + `.item()` Dispatches Before Payload Filtering:** In `orbital_store.py:489–499`, for all ~8,000 segments, Python slices `seg_nll = nll_cpu[s_idx:e_idx]` and calls `float(seg_nll.max().item())` and `float(seg_nll.mean().item())` **before** checking `has_structured_payload(span_text)`. In vLLM (`_index_body_statements`), `token_surprisals` is a uniform constant `surprisal_mean_nats + 0.25` (`< surprisal_max_nats`), and even in HF `SGFRunner` converting `nll_cpu.tolist()` (or checking `global_max < tau_max`) avoids 16,000 PyTorch C++ dispatcher round-trips.
  3. **100K-Token Python Stopword Loop (`_word_freq`):** `orbital_store.py:464` runs `self._word_freq.update(extract_content_tokens(text))`, allocating ~100K lowercase Python strings in a list before updating `Counter`.
* **Implementation Specification:**
  1. **Eliminate Line 480 `tokenizer.encode(text)`:**
     * Add an internal helper `_segment_statements_with_ids(...) -> list[tuple[str, int, int, list[int]]]` (keeping the public `segment_statements` signature `list[tuple[str, int, int]]` unchanged for external callers/tests!).
     * Inside `ingest_text`, do **not** call `tokenizer.encode(text, add_special_tokens=False)`. Instead, when a span at index `span_idx` is admitted, walk backwards over `spans_with_ids[span_idx - 1], spans_with_ids[span_idx - 2], ...` (plus `prev_ids` only if `tok_start < ctx_window` and `preceding_context_text` is non-empty) to gather the `<= 128` preceding token IDs and decode `ctx_text` **only for admitted statements**!
     * *(Note: Verify `tests/test_orbital_store.py` still passes 100%, including sub-chunked `> 96`-token clauses where `sub_ids = ids[sub_start:sub_end]` carries its exact sub-slice IDs, and short `< min_tokens` skipped parts whose `ids` can still be retained in a flat or per-part list if needed for exact preceding context.)*
  2. **Eliminate 16,000 PyTorch `.item()` Calls in `ingest_text`:**
     * Add an optional parameter `uniform_surprisal: float | None = None` to `OrbitalStore.ingest_text` (or detect `token_surprisals.ndim == 0` / pass `uniform_surprisal=self.config.heuristics.surprisal_mean_nats + 0.25` from `SGFVLLMRunner._index_body_statements`, without even allocating a `128,000`-element `torch.full` tensor!).
     * When `uniform_surprisal is not None`: `max_nll = mean_nll = uniform_surprisal`; if `max_nll < self.heuristics.surprisal_max_nats` and `mean_nll >= self.heuristics.surprisal_mean_nats`, short-circuit immediately on `if not has_structured_payload(span_text): continue` with **zero** tensor operations!
     * For non-uniform `token_surprisals` (HF `SGFRunner` path): check `global_max = float(nll_cpu.max().item())` once; if `global_max < tau_max`, check `has_structured_payload(span_text)` **before** slicing `nll_cpu[s_idx:e_idx]`!
  3. **C-Accelerated Word Frequency Counting:**
     * When `track_word_freq` is `True`: update a temporary or `self._word_freq` via `Counter(_TOKEN_RE.findall(text.lower()))`, then remove `_STOPWORDS` and 1-character ASCII keys (`for k in [w for w in counts if len(w) < 2 or w in _STOPWORDS]: del counts[k]` — iterates over `~500` unique vocabulary types instead of `100,000` token occurrences!).

---

### WP-8: Batched Stage 2 vLLM KV Rehydration (`K` Serial `llm.generate` Calls $\to$ `1` Batched Call)

* **Target Files:**
  * `src/sgf/vllm_backend.py` lines `64–65`, `2472–2513`, `2710–2724`
  * `src/sgf/vllm_runner.py` lines `128–215` (`_rehydrate_candidates_vllm`)
  * `tests/test_vllm_runner.py` lines `78–106` (backward-compatibility contract!)
* **Bottleneck Diagnosis:**
  * In `SGFVLLMRunner._rehydrate_candidates_vllm` (`vllm_runner.py:174–196`), when `chosen` contains `K` records (e.g., `K = 10` on `128K_vt_5hop_V5` and `128K_vt_5hop_W5`), it executes **`10` sequential `self.llm.generate([{"prompt_token_ids": full_ids}], sp_rehydrate)` calls**, running 24 transformer layers + scheduler + sampler 10 separate times (`~250–350 ms`).
* **Implementation Specification:**
  1. **Preserve Existing Single-Request Guard on `begin_rehydration_capture(span_start, span_end)`:**
     * `tests/test_vllm_runner.py:78–97` (`test_concurrent_batch_raises_on_capture_and_pending_recalled`) explicitly tests that `begin_rehydration_capture(2, 6)` raises `RuntimeError(..., match="isolated single-request batch")` when `n_cap_reqs > 1`. **Keep `begin_rehydration_capture(span_start, span_end)` and `end_rehydration_capture()` working with that exact error message!**
  2. **Add `begin_rehydration_capture_batch(spans: list[tuple[int, int]]) -> None` and `end_rehydration_capture_batch() -> list[list[tuple[Tensor, Tensor]]]`:**
     * In `SGFAttentionImpl.forward()` (`vllm_backend.py:2473`):
       * Resolve per-request `q_lens_cap: list[int]` from `attn_metadata.query_lens` / `sgf_query_lens` / `query_start_loc` (filtering `ql > 0`).
       * Require `len(q_lens_cap) == len(spans)` (raising `RuntimeError` if mismatched so unexpected concurrent requests or multi-chunk splits never silently corrupt captured slices!).
       * Split `query, key, value` along token dimension by `q_lens_cap` (`offset .. offset + ql`), run `F.scaled_dot_product_attention` per item (or batched if padded/same-len; since `K <= 16` and `ql <= 200`, even a loop of `K` fast cuDNN SDPA calls or a single block-diagonal/per-item SDPA inside one model forward pass avoids `K - 1` full 24-layer model + Gated DeltaNet + Python scheduler passes!), and invert RoPE on `k_cur[:, span_start_i:span_end_i, :]` from `span_start_i` for each item `i`!
  3. **Chunked-Prefill Token Budget Guard in `_rehydrate_candidates_vllm`:**
     * vLLM V1's default `max_num_batched_tokens` is `2,048`. If `sum(len(full_ids))` across all `chosen` records exceeds `1,536`, partition `chosen` into sub-batches whose total prompt tokens are `<= 1,536` (so `10` records of `~145` tokens = `1,450` tokens run in **1 single prefill step** without vLLM splitting the last request across 2 chunked-prefill steps!).
     * Add a unit test in `tests/test_vllm_runner.py` covering `begin_rehydration_capture_batch` (both happy-path multi-record capture and mismatch `RuntimeError`).

---

## 5. Final Milestone Wrap-Up Checklist

Once the kept workpackages converge:

1. Re-run all static and unit test gates (`Section 3.1`).
2. Refresh all three benchmark logs on the final commit:
   * Update `benchmarks/vllm_throughput_log.md` with the exact `vllm bench throughput` output.
   * Run `VLLM_ENABLE_V1_MULTIPROCESSING=0 .venv-vllm/bin/python scripts/bench_vllm_recall.py` (updates `benchmarks/vllm_recall_log.md`; verify every non-OFF-mid probe is `PASS`).
   * Run `VLLM_ENABLE_V1_MULTIPROCESSING=0 .venv-vllm/bin/python scripts/bench_vllm_concurrency.py` (updates `benchmarks/vllm_concurrency_log.md`; verify `32/32` recall and flat `1,064.2 MB` SGF VRAM).
3. Sync the headline throughput and recall numbers in `README.md` so documentation matches the logged benchmarks.
