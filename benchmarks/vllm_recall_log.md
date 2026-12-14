# vLLM Two-Tier SGF Recall & Speed Log

- **Timestamp:** 2026-12-14 07:06:31 UTC
- **Git commit:** `45a1445`
- **Model:** `Qwen/Qwen3.5-0.8B` (`bfloat16`, `--no-enable-prefix-caching`, `VLLM_ENABLE_V1_MULTIPROCESSING=0`)

| Probe | Orbital | Total Tokens | Latency | Throughput (tok/s) | Recalled | Resident VRAM (MB) | Expected | Output | Result |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | :---: |
| `1.5K_single_chunk_orbital_OFF` | OFF | 1,589 | 0.31 s | 5,170.5 | 0 | 282.69 | `BULK-CODE-3141` | `BULK-CODE-3141` | **PASS** |
| `1.5K_single_chunk_orbital_ON` | ON | 1,589 | 0.36 s | 4,372.8 | 1 | 282.69 | `BULK-CODE-3141` | `BULK-CODE-3141` | **PASS** |
| `32K_anchor_pos10` | ON | 32,428 | 2.12 s | 15,323.2 | 1 | 282.69 | `ANCHOR-CODE-7742` | `ANCHOR-CODE-7742` | **PASS** |
| `32K_mid_orbital_OFF` | OFF | 32,436 | 1.49 s | 21,752.8 | 0 | 299.32 | `MID-CODE-5519` | `5f8a9c2d1e3b7a6f4` | **MISS** |
| `32K_mid_orbital_ON` | ON | 32,428 | 2.24 s | 14,459.4 | 1 | 315.95 | `MID-CODE-5519` | `MID-CODE-5519` | **PASS** |
| `32K_recent_window_pos31K` | ON | 32,427 | 2.21 s | 14,689.3 | 1 | 332.58 | `RECENT-CODE-8834` | `RECENT-CODE-8834` | **PASS** |
| `128K_mid_orbital_pos64K` | ON | 128,431 | 8.97 s | 14,320.6 | 1 | 332.58 | `DEEP-ORBIT-9921` | `DEEP-ORBIT-9921` | **PASS** |
