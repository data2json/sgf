# Semantic Gravity Fields (SGF) — Clean-Room Technical Specification (`SPEC.md`)

**Reference:** Curtis Siemens, *"Fixed Memory, Long Context: Semantic Gravity Fields for Unmodified Language Models"*, `arXiv:2612.17084v1` (2026-12-10).
**Target Hardware & Stack:** `thegreenbox` (NVIDIA RTX 4090 24 GB, Python >= 3.12 via `uv`, PyTorch + Triton, Hugging Face `transformers`, SQLite3).
**License Policy:** Permissive FOSS only (`Apache-2.0` / `MIT` / `BSD`). Zero `GPLv3` or `AGPLv3` dependencies.

---

## 1. Scope & Clean-Room Disclosure Boundary

SGF replaces the linearly growing KV cache of an unmodified pretrained transformer with two inference-time tiers inside the cache layer:

1. **Resident Field (GPU VRAM):** A fixed-capacity per-head buffer representing the entire token history (exact anchor, merged pre-RoPE gist centroids, turn-local recalled KV pool, absorption bridge, and exact sliding window), projected at read time into a bounded rotary position frame $[0, A + S]$.
2. **Orbital Memory & Recall (RAM Index + Disk Store -> KV Rehydration):** A lightweight statement store gated by prefill token surprisal that saves unpredictable exact facts as text on disk and rehydrates relevant records back into the `[recalled pool]` as native KV states (re-prefilled from position `0` behind their original preceding span using shared model weights), without prompt injection, external embedding models, or vector databases.

### Disclosure Matrix (`arXiv:2612.17084v1`)

| Subsystem | Paper Status | Clean-Room Implementation Status |
| :--- | :--- | :--- |
| Per-layer read layout & hybrid layer targeting | Exact (Sec. 3.1) | Direct implementation; wraps unbounded full-attention layers only |
| Pre-RoPE de-rotation & mass-weighted centroid algebra | Exact (Sec. 3.1) | Direct implementation + additive $\ln M_i$ attention logit bias |
| Bounded read-position frame & monotonic gap pass | Exact (Sec. 3.2) | Direct implementation via vectorized `torch.cummax` |
| Shared-weight KV rehydration protocol & turn loop | Exact (Sec. 3.4-3.6) | Direct implementation using secondary prefill pass on shared model |
| Per-head slot budgets ($S, N_{\text{wells}}, W, B, R_{\max}$) | Withheld | Derived within ~5% from reported `[0, 1071]` frame and byte tables |
| Pairwise merge-cost function $C(i, j)$ | Partial (Sec. 3.1) | Parameterized clean-room cost in `heuristics.py` |
| Orbital memory write gates | Partial (Sec. 3.3) | Parameterized prefill-surprisal + entity/value gate in `heuristics.py` |
| Orbital recall candidate scorer | Partial (Sec. 3.4) | Two-stage BM25/IDF + 1-hop link + query-key attention reranker |

---

## 2. Derived Slot Geometry & Hybrid Layer Targeting

### 2.1 Slot Budget Derivation

Cross-checking the paper's Gemma 4 E2B `[0, 1071]` read frame (3 global KV-holding layers at $6,144\text{ B/tok}$, $18.6\text{ MB}$ resident minus $\sim 12\text{ MB}$ fixed sliding rings $\approx 1,072$ global slots) against Llama-3.2-1B ($16 \times 8$ KV heads at $32,768\text{ B/tok}$, $31.6\text{ MB}$ median resident $\approx 1,011$ slots/head) yields a canonical frame span of **$S = 1,024$ non-anchor slots per KV head**:

| Tier | Symbol | Default Budget | Storage Precision | Role |
| :--- | :--- | :--- | :--- | :--- |
| **Anchor** | $A$ | `len(sys_prompt)` | `bf16` / `fp16` | Leading system/instruction prefix; exact, never merged or evicted |
| **Gist Wells** | $N_{\text{wells}}$ | `384` (up to `576` if $R_{\text{cur}}=0$) | `bf16` KV + `fp32` meta | Pre-RoPE mass-weighted centroids representing compressed global history |
| **Recalled Pool** | $R_{\max}$ | `192` | `bf16` / `fp16` | Turn-ephemeral rehydrated KV blocks placed just behind the bridge |
| **Bridge** | $B$ | `64` | `bf16` / `fp16` | Tokens shifted out of `window` awaiting sink-filtering and batch absorption |
| **Window** | $W$ | `384` | `bf16` / `fp16` | Most recent contiguous tokens held exact ($N_{\text{wells}} + R_{\max} + B + W = 1,024 = S$) |

### 2.2 Target Model Architecture (`Qwen/Qwen3.5-0.8B` & `Qwen/Qwen3.5-4B`)

* **Hybrid Attention + Linear Recurrence:** `Qwen3.5` interleaves Gated DeltaNet linear-attention layers (fixed-size recurrent state) with periodic global full-attention layers. Just as SGF wraps only the 3 global-attention layers of Gemma 4 E2B while leaving its 12 sliding-window layers untouched, `SGFCache` intercepts **only** the global full-attention layers and delegates Gated DeltaNet / sliding-window state management unchanged to the base layer implementation.
* **Pure Full-Attention Models (`Llama`, `Qwen2.5`):** `SGFCache` wraps all causal self-attention layers uniformly.

---

## 3. Resident Field Mathematics & GPU State

All resident field buffers are pre-allocated once per global full-attention layer to prevent CUDA allocator fragmentation and keep `torch.cuda.memory_allocated()` strictly flat once true sequence length $L > A + S$. Zero host-device synchronizations (`.item()`, `.cpu()`, Python data-dependent branches on GPU scalars) are permitted inside token decode, absorption, or merge kernels.

### 3.1 Pre-RoPE Representation & Orthogonal De-Rotation (Sec. 3.1)

Let $\text{rot}(x) = [-x_{\dots, d_r/2:},\; x_{\dots, :d_r/2}]$ denote the rotate-half operator over rotary dimensions $d_r$, with non-rotated dimensions passed through unchanged, and $\theta_m$ denote the model's rotary inverse frequencies:

* **Forward RoPE to position $t \in \mathbb{R}$:**
  $$k_{\text{post}} = R(t) k_{\text{pre}} = k_{\text{pre}} \cos(t\theta) + \text{rot}(k_{\text{pre}}) \sin(t\theta)$$
* **Exact Inverse RoPE from position $t \in \mathbb{R}$:**
  $$k_{\text{pre}} = R(-t) k_{\text{post}} = k_{\text{post}} \cos(t\theta) - \text{rot}(k_{\text{post}}) \sin(t\theta)$$

**Implementation Rule:** Where model hooks allow intercepting keys prior to `apply_rotary_pos_emb`, cache $k_{\text{pre}}$ directly for all tiers (`anchor`, `gist`, `recalled`, `bridge`, `window`) and execute one fused batched RoPE kernel at read positions $x_{\text{frame}}$ per step. When wrapping post-RoPE cache interfaces, invert RoPE on absorption into `gist`, and shift `window`/`bridge` keys via a single composed rotation $R(x_{\text{frame}} - x_{\text{stored}})$.

### 3.2 Per-Layer Well Tensor Schema

For each global attention layer with $H_{\text{kv}}$ KV heads, head dimension $D_h$, and working capacity $C = N_{\text{wells}} + B$:

* `kappa`: `[H_kv, C, D_h]` (`bf16`) — pre-RoPE key centroids $\kappa_i$
* `nu`: `[H_kv, C, D_h]` (`bf16`) — value centroids $\nu_i$
* `mass`: `[H_kv, C]` (`fp32`) — represented token count $M_i \ge 1.0$
* `pos`: `[H_kv, C]` (`fp32`) — mass-weighted true token position $p_i$
* `attn_ema`: `[H_kv, C]` (`fp32`) — EMA of post-softmax attention weight received (averaged across GQA query heads sharing the KV head)
* `monopoly_steps`: `[H_kv, C]` (`int32`) — consecutive decode steps where a well captures $> \theta_{\text{monopoly}}$ of head attention mass
* `topic_id`: `[H_kv, C]` (`int16`) — nearest centroid index in an online EMA topic codebook `codebook: [H_kv, K_topics, D_h]` ($K_{\text{topics}} = 64$)
* `valid_mask`: `[H_kv, C]` (`bool`) — active well slot mask

### 3.3 Sink Filtering, Absorption & Mass-Weighted Merging (Sec. 3.1)

When `bridge` reaches capacity $B$ (or at chunk/turn boundaries when $L > A + W$):

1. **Sink Filter:** Drop tokens matching a precomputed boolean lookup table `sink_token_lut[vocab_size]` covering special tokens (`bos`, `eos`, `pad`, `<|im_start|>`, `<|im_end|>`), chat-template tags, and pure whitespace/punctuation tokens.
2. **Well Initialization:** Surviving bridge tokens enter unoccupied slots in `[H_kv, C]` with $M_i = 1.0$, $\kappa_i = k_{\text{pre}}$, $\nu_i = v$, $p_i = t_{\text{true}}$, `attn_ema = 0.0`, and `topic_id = argmax_k cos(kappa_i, codebook[k])` (updating the winning codebook vector via EMA rate $\eta_{\text{topic}} = 0.05$).
3. **Batch Pairwise Merge:** While active count $n > N_{\text{wells}}$, compute the upper-triangular pairwise merge cost $C(i, j)$ (`heuristics.py`, Sec. 4.1) and merge the $n - N_{\text{wells}}$ lowest-cost disjoint pairs in parallel per KV head:
   $$M' = M_i + M_j, \qquad p' = \frac{M_i p_i + M_j p_j}{M'}$$
   $$\kappa' = \frac{M_i \kappa_i + M_j \kappa_j}{M'}, \qquad \nu' = \frac{M_i \nu_i + M_j \nu_j}{M'}$$
   *(Subject to the sharpness-preservation override in Sec. 4.1 when merging an aged heavy well with a fresh unit well.)*
4. **Size-Aware Attention Logit Bias:** Assemble the step's active KV sequence `[anchor, gist, recalled, bridge, window, current]` and return an additive attention bias tensor where gist slots carry $+\ln(M_i)$ and all exact-token slots (`anchor`, `recalled`, `bridge`, `window`, `current`) carry $0.0$.

### 3.4 Bounded Read-Position Frame & Vectorized Gap Pass (Sec. 3.2)

Let $L$ be total true tokens ingested, $A$ anchor length, $S = 1024$ frame span, $W_{\text{cur}}$ current window count, $B_{\text{cur}}$ current bridge count, and $R_{\text{cur}}$ current recalled-pool token count.

* **Identity Regime ($L \le A + S$):** Every token retains its true position $x_{\text{frame}} = t_{\text{true}}$.
* **Bounded Regime ($L > A + S$):**
  1. **Anchor:** integer positions $0, 1, \dots, A - 1$.
  2. **Current Query Token(s) (length $Q$):** positions $A + S, \dots, A + S + Q - 1$.
  3. **Contiguous Tail (`[recalled] + [bridge] + [window]`, total length $T_{\text{tail}} = R_{\text{cur}} + B_{\text{cur}} + W_{\text{cur}}$):** integer positions $[A + S - T_{\text{tail}},\; A + S - 1]$.
  4. **Gist Band $[g_{\text{far}}, g_{\text{near}}]$:**
     $$g_{\text{far}} = A, \qquad g_{\text{near}} = A + S - T_{\text{tail}} - 1$$
  5. **Normalized True-Age Projection:** With $p_{\text{old}} = \min_k p_k$:
     $$a_i = \max(L - p_i,\; W_{\text{cur}} + B_{\text{cur}}), \qquad D = \max(L - p_{\text{old}} - W_{\text{cur}} - B_{\text{cur}},\; 1.0)$$
     $$u_i = \text{clamp}\!\left(\frac{a_i - (W_{\text{cur}} + B_{\text{cur}})}{D},\; 0.0,\; 1.0\right), \qquad \tilde{x}_i = g_{\text{near}} - u_i (g_{\text{near}} - g_{\text{far}})$$
  6. **Monotonic Minimum-Gap Pass ($O(n)$ via `torch.cummax`):** Sort the $n$ active wells per head by $\tilde{x}$ ascending ($\tilde{x}_0 \le \dots \le \tilde{x}_{n-1}$). With $\text{gap} = \min\!\big(1.0,\; \frac{g_{\text{near}} - g_{\text{far}}}{\max(n - 1, 1)}\big)$ and rank index $i \in \{0, \dots, n - 1\}$:
     $$x'_i = \text{clamp}\!\big(\tilde{x}_i,\; g_{\text{far}} + i \cdot \text{gap},\; g_{\text{near}} - (n - 1 - i) \cdot \text{gap}\big)$$
     $$x_i = \max_{j \le i}\!\big(x'_j - j \cdot \text{gap}\big) + i \cdot \text{gap}$$
     Rotate gist keys $\kappa_i$ directly to float32 positions $x_i$.

---

## 4. Clean-Room Formulations for Withheld Modules (`heuristics.py`)

All four patent-withheld heuristics are isolated inside `src/sgf/heuristics.py` behind a typed `Pydantic` v2 configuration (`SGFHeuristicsConfig`) so coefficients can be ablated without touching cache mechanics.

### 4.1 Merge-Cost Function, Sharpness Rule & Monopoly Release

* **Pairwise Cost Matrix:** For active wells $i < j$ in a KV head:
  $$C(i, j) = \left(1 - \frac{\kappa_i \cdot \kappa_j}{\|\kappa_i\|_2 \|\kappa_j\|_2 + \epsilon}\right) + \lambda_{\text{mass}} \ln(1 + M_i M_j) + \lambda_{\text{attn}} (\bar{\alpha}_i + \bar{\alpha}_j) + \lambda_{\text{topic}} \mathbb{I}[\tau_i \neq \tau_j]$$
  Default starting weights: $\lambda_{\text{mass}} = 0.08$, $\lambda_{\text{attn}} = 2.0$, $\lambda_{\text{topic}} = 0.25$.
* **Greedy Disjoint Batch Selection:** Flatten upper-triangular entries, sort ascending, and select up to $k = n - N_{\text{wells}}$ non-overlapping pairs in a single tensorized pass (or iterative sub-batches of $\le 32$ merges).
* **Sharpness Preservation:** When $M_{\text{heavy}} / M_{\text{young}} \ge \gamma_{\text{sharp}}$ ($\gamma_{\text{sharp}} = 16.0$) and $p_{\text{young}} > p_{\text{heavy}}$, set $\kappa' = \kappa_{\text{young}}$, $\nu' = \nu_{\text{young}}$, $p' = p_{\text{young}}$, and $M' = M_{\text{heavy}} + M_{\text{young}}$ so long-lived wells retain crisp key/value directions instead of averaging into diffuse blur.
* **Attention Monopoly Release:** If `monopoly_steps[h, i] >= 64` (capturing $> 0.50$ of gist attention mass for 64 consecutive decode tokens), reset $M_i \leftarrow 1.0$ (removing its $\ln M_i$ logit dominance) or mark the slot evictable on the next absorption.

### 4.2 Surprisal-Gated Orbital Memory Writer

* **Statement Segmentation:** Split ingested user text or document chunks on sentence, line, and semicolon boundaries into atomic spans of $4\text{--}96$ tokens, recording `(statement_text, true_token_pos, turn_id, preceding_128tok_text, turn_excerpt, created_ts)`.
* **Zero-Cost Prefill Surprisal Gate:** During `feed(chunk)`, extract token-level negative log-likelihoods $\ell_t = -\ln P(x_t \mid x_{<t})$ directly from the model's forward logits (`F.cross_entropy(..., reduction="none")`). Admit a statement unit $u$ to Orbital Memory if:
  1. $\max_{t \in u} \ell_t \ge \tau_{\text{max}}$ (default $\tau_{\text{max}} = 5.5\text{ nats}$), OR
  2. $\text{mean}_{t \in u} \ell_t \ge \tau_{\text{mean}}$ (default $\tau_{\text{mean}} = 2.8\text{ nats}$) AND $u$ contains structured payload signals (digits, Assignment/`=`/`:`, uppercase named entities, or UUID/passkey patterns).
* **Update & Superseding Links:** Extract normalized `(entity, attribute)` keys via lightweight regex/token heuristics. If a newly admitted record matches the `(entity, attribute)` key of an active record, set `old.is_active = False` and `new.supersedes_id = old.id`, preserving full temporal update chains.
* **RAM + SQLite Tiering & EOF Summary Record:** Hold a compact inverted token/entity index + LRU cache of recent records in RAM (capped at `4 MB`), backed by an on-disk SQLite WAL database (`orbital.sqlite3`). For chunked long-document ingestion (Sec. 3.5), accumulate streaming non-stopword token counts and write one synthetic top-$K$ frequency summary record at document EOF.

### 4.3 Two-Stage Orbital Recall & Shared-Weight KV Rehydration

Executed on the query/tail `text` **before** `feed(text)` runs (Sec. 3.4, Sec. 3.6):

1. **Follow-Up & Live-Window Bypass:** Skip recall if `text` is a bare conversational continuation with zero content-word cues and no reminder cue, and exclude any record whose `true_token_pos >= L - W_{\text{cur}}` (already exact inside `window`).
2. **Stage 1 — Lexical IDF + 1-Hop Graph Expansion:** Score records in the RAM inverted index by IDF-weighted content-token overlap with `text`. Expand the top candidates by following `supersedes_id` links (bringing both current and prior values with timestamps) and 1-hop shared-entity links (resolving multi-hop chains such as `X1 = 12 -> X2 = X1 -> ...`) up to $M = 16$ candidate records. Page any disk-only record payloads from SQLite before Stage 2.
3. **Stage 2 — Shared-Weight KV Rehydration & Attention Reranking:**
   * Format each candidate $r$ in its original local context: `[anchor_ids] + [r.preceding_128tok_ids] + [r.record_markup_ids]`.
   * Run a batched prefill from position `0` on the **same loaded model weights** using an ephemeral scratch cache (zero weight duplication), and slice out only the pre-RoPE $(k_{\text{pre}}, v)$ tensors corresponding to `r.record_markup_ids`.
   * Compute a relevance score for each candidate block by running a lightweight query-projection probe from `text` tokens against each candidate's global-layer keys (combining max query-key dot product with Stage 1 IDF + recency tie-breaking).
   * Pack top-ranked candidate KV slices into `[recalled pool]` up to $R_{\max} = 192$ tokens, rotate them to their contiguous frame slots immediately behind `bridge`, and clear `[recalled pool]` at the start of the next user turn.

---

## 5. Turn & Long-Document Control Flow (Sec. 3.5, Sec. 3.6)

```text
on_user_turn(raw_text):
  cache.clear_recalled_pool()
  if count_tokens(raw_text) > LONG_INPUT_THRESHOLD:
      body, tail = split_document_body_and_question_tail(raw_text)
      feed_chunks(body, chunk_size=2048, store=doc_orbital_store, track_word_freq=True)
      doc_orbital_store.write_eof_frequency_summary()
      query_text = tail
  else:
      query_text = raw_text

  candidates = orbital_recall.select_stage1(query_text, live_window_floor=L - W_cur)
  rehydrated_kv = orbital_recall.rehydrate_and_rerank(model, anchor_ids, query_text, candidates, max_tokens=R_max)
  cache.set_recalled_pool(rehydrated_kv)

  logits, token_surprisals = feed_chunks(query_text, chunk_size=512, return_surprisal=True)
  orbital_store.ingest_turn(query_text, token_surprisals, true_pos_start)

  answer = generate_autoregressive(model, cache)  # every step reads [anchor][gist][recalled][bridge][window][tok]
  orbital_store.page_lru_to_disk()
  return answer
```

---

## 6. Verification Metrics & Acceptance Thresholds

1. **Exact RoPE Round-Trip:** $\|k_{\text{pre}} - R(-t)R(t)k_{\text{pre}}\|_\infty < 10^{-5}$ in `fp32` ($< 5 \times 10^{-3}$ in `bf16`) and composed shift $\|R(t_2 - t_1)R(t_1)k_{\text{pre}} - R(t_2)k_{\text{pre}}\|_\infty < 10^{-5}$.
2. **Frame Invariants:** For all $L \in [4\text{K}, 10\text{M}]$ and $n \in [1, N_{\text{wells}}]$, `frame_positions` satisfy $g_{\text{far}} \le x_0 < x_1 < \dots < x_{n-1} \le g_{\text{near}}$ with $\min_i (x_{i+1} - x_i) \ge \text{gap} - 10^{-5}$, and no position shown to the model ever exceeds $A + S + Q$.
3. **Flat VRAM Plateau:** On `Qwen/Qwen3.5-0.8B` (RTX 4090), persistent `SGFCache` resident tensor bytes remain strictly constant ($\pm 0.5\text{ MB}$, $< 25\text{ MB}$ total cache state) across streaming inputs from $4\text{K}$ to $256\text{K}+$ tokens.
4. **Decoupled Recall Diagnostics:** Following Sec. 8-9 of the paper, every benchmark logs both:
   * `orbital_recall_hit_rate`: fraction of queries where ground-truth target token spans were placed inside `[recalled pool]`.
   * `end_to_end_accuracy`: exact/part string-match score of the model's generated answer across synthetic `niah_single`, `niah_multikey`, `niah_multivalue`, 5-hop `variable_tracking`, and competing-update conversational recall.
