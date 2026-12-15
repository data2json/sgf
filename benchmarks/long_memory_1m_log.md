# 1M+ Token Two-Tier SGF Long-Memory & 38-Turn Conversational Benchmark Log

- **Timestamp:** 2026-12-15 01:47:33 UTC
- **Git commit:** `e56128e`
- **Hardware & Model:** NVIDIA RTX 4090 (`24 GB`), `Qwen/Qwen3.5-0.8B` (`bfloat16`, native `max_position_embeddings = 262,144`)
- **Runner:** `SGFRunner` + `SGFCache` (continuous `fp32` prefill NLL surprisal gate, SQLite3 WAL Orbital Store, shared-weight pre-RoPE KV rehydration from `pos = 0`, zero prompt injection)
- **Corpus:** `65,536` distinct combinatorial natural-English sentences (non-repeating across `1,048,576` tokens — **`4.0x`** past `Qwen3.5-0.8B`'s `262,144` native position limit)

## 1. Flat-VRAM & Streaming Throughput Curve (`16K` → `1,048,576` Tokens)

| Checkpoint | True Tokens (`L`) | Bounded RoPE `q_pos` | `SGFCache` Resident (MB) | PyTorch Alloc (MB) | Drift vs `16K` (MB) | PyTorch Peak (MB) | Admitted Records | SQLite WAL (KB) | Stream `tok/s` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **16K** | `16,384` | `1043` | `16.63` | `1496.92` | `+0.000` | `2,952.0` | `62` | `201.0` | `14,345` |
| **64K** | `65,536` | `1043` | `16.63` | `1496.91` | `-0.004` | `2,952.0` | `263` | `776.3` | `12,792` |
| **128K** | `131,072` | `1043` | `16.63` | `1496.91` | `-0.009` | `2,952.0` | `524` | `1,500.6` | `13,113` |
| **256K** | `262,144` | `1043` | `16.63` | `1496.91` | `-0.005` | `2,952.0` | `1058` | `2,936.9` | `13,454` |
| **384K** | `393,216` | `1043` | `16.63` | `1496.90` | `-0.014` | `2,952.0` | `1604` | `6,059.5` | `12,560` |
| **512K** | `524,288` | `1043` | `16.63` | `1496.90` | `-0.014` | `2,952.0` | `2198` | `6,059.5` | `12,800` |
| **768K** | `786,432` | `1043` | `16.63` | `1496.91` | `-0.007` | `2,952.0` | `3425` | `8,111.5` | `12,580` |
| **1024K** | `1,048,576` | `1043` | `16.63` | `1496.90` | `-0.014` | `2,952.0` | `4670` | `10,231.5` | `12,867` |

## 2. Milestone Recall Probes (`256K` → `512K` → `1,048,576` Tokens: Orbital OFF `1/11` vs. Orbital ON `10/11`)

| Probe | Stream `L` | Distance Ago | Orbital | Recalled KV Tok | Recall Hit | Expected | Model Output | Result | Latency |
| :--- | ---: | ---: | :---: | ---: | :---: | :--- | :--- | :---: | ---: |
| `256K_niah_early (~237K ago)` | `262,144` | `237,144` | OFF | `0` | `False` | `914827` | `The deep_space cipher for Hyperion is **Hype` | MISS | 678.4 ms |
| `256K_niah_early (~237K ago)` | `262,144` | `237,144` | **ON** | `30` | `True` | `914827` | `The deep_space cipher for Hyperion is 914827` | **PASS** | 909.7 ms |
| `256K_competing_2x (ALPHA101->BETA202)` | `262,144` | `72,144` | OFF | `0` | `False` | `BETA202` | `The current master_cipher of Vanguard is **0` | MISS | 502.6 ms |
| `256K_competing_2x (ALPHA101->BETA202)` | `262,144` | `72,144` | **ON** | `27` | `True` | `BETA202` | `BETA202` | **PASS** | 389.2 ms |
| `512K_niah_early (~484K ago)` | `524,288` | `484,288` | OFF | `0` | `False` | `382759` | `The provided text does not contain informati` | MISS | 946.9 ms |
| `512K_niah_early (~484K ago)` | `524,288` | `484,288` | **ON** | `34` | `True` | `382759` | `382759` | **PASS** | 440.4 ms |
| `512K_competing_3x (->GAMMA303)` | `524,288` | `114,288` | OFF | `0` | `False` | `GAMMA303` | `The provided context does not contain inform` | MISS | 1127.7 ms |
| `512K_competing_3x (->GAMMA303)` | `524,288` | `114,288` | **ON** | `27` | `True` | `GAMMA303` | `GAMMA303` | **PASS** | 439.1 ms |
| `1M_niah_depth_3pct (~1.02M ago)` | `1,048,576` | `1,016,576` | OFF | `0` | `False` | `638205` | `The cryogenic_vault key for Titan is 559012.` | MISS | 817.6 ms |
| `1M_niah_depth_3pct (~1.02M ago)` | `1,048,576` | `1,016,576` | **ON** | `31` | `True` | `638205` | `638205` | **PASS** | 441.1 ms |
| `1M_niah_depth_50pct (~528K ago)` | `1,048,576` | `528,576` | OFF | `0` | `False` | `471936` | `559012` | MISS | 330.7 ms |
| `1M_niah_depth_50pct (~528K ago)` | `1,048,576` | `528,576` | **ON** | `32` | `True` | `471936` | `471936` | **PASS** | 440.8 ms |
| `1M_niah_depth_90pct (~108K ago)` | `1,048,576` | `108,576` | OFF | `0` | `False` | `825419` | `The provided text is a collection of unrelat` | MISS | 1132.6 ms |
| `1M_niah_depth_90pct (~108K ago)` | `1,048,576` | `108,576` | **ON** | `32` | `True` | `825419` | `825419` | **PASS** | 440.0 ms |
| `1M_vt_5hop_V5 (840K span, contested)` | `1,048,576` | `1,000,576` | OFF | `0` | `False` | `847291` | `559012` | MISS | 330.8 ms |
| `1M_vt_5hop_V5 (840K span, contested)` | `1,048,576` | `1,000,576` | **ON** | `109` | `True` | `847291` | `4` | MISS | 412.9 ms |
| `1M_vt_5hop_W5 (840K span, contested)` | `1,048,576` | `995,576` | OFF | `0` | `False` | `319042` | `5` | MISS | 109.3 ms |
| `1M_vt_5hop_W5 (840K span, contested)` | `1,048,576` | `995,576` | **ON** | `109` | `True` | `319042` | `319042` | **PASS** | 642.6 ms |
| `1M_competing_4x (OMEGA->...->KAPPA999)` | `1,048,576` | `128,576` | OFF | `0` | `False` | `KAPPA999` | `The current reactor code of Poseidon is **55` | MISS | 776.6 ms |
| `1M_competing_4x (OMEGA->...->KAPPA999)` | `1,048,576` | `128,576` | **ON** | `29` | `True` | `KAPPA999` | `KAPPA999` | **PASS** | 445.1 ms |
| `1M_live_window_exact (~180 tok ago)` | `1,048,576` | `180` | OFF | `0` | `False` | `559012` | `559012` | **PASS** | 330.5 ms |
| `1M_live_window_exact (~180 tok ago)` | `1,048,576` | `180` | **ON** | `190` | `False` | `559012` | `559012` | **PASS** | 1205.5 ms |

## 3. Multi-Turn Conversational & SQLite Disk-Paged Memory (`38` Turns, `262,302` Cumulative Tokens, `6/6` Exact)

- **RAM LRU Payload Budget:** `65,536` bytes (final resident LRU: `65,056` bytes; `1324` total records persisted across `3202.5 KB` SQLite WAL; `SGFCache` resident VRAM: `16.63 MB`)

| Query Turn | Source Turn | Probe | Cumulative Tokens | Paged from SQLite | Recall Hit | Expected | Model Output | Result | Latency |
| ---: | ---: | :--- | ---: | :---: | :---: | :--- | :--- | :---: | ---: |
| `33` | `1` | Turn-1 fact (~254K tok / 32 turns ago) | `262,157` | `True` | `True` | `54329` | `54329` | **PASS** | 456.1 ms |
| `34` | `4` | Turn-4 fact (~229K tok / 29 turns ago) | `262,186` | `True` | `True` | `GLACIER77` | `GLACIER77` | **PASS** | 460.4 ms |
| `35` | `7` | Turn-7 fact (~205K tok / 26 turns ago) | `262,216` | `True` | `True` | `409182` | `409182` | **PASS** | 503.8 ms |
| `36` | `2` | Cross-turn 5-hop K5 (Turns 2->8->15->22->29) | `262,245` | `True` | `True` | `763195` | `763195` | **PASS** | 710.7 ms |
| `37` | `30` | 4-stage update Helios (Turns 3->12->21->30) | `262,273` | `True` | `True` | `REL404` | `REL404` | **PASS** | 414.5 ms |
| `38` | `28` | 3-stage update Atlas (Turns 5->17->28) | `262,300` | `True` | `True` | `JORDAN` | `JORDAN` | **PASS** | 369.5 ms |
