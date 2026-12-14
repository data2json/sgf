# vLLM Two-Tier SGF Recall & Speed Log

- **Timestamp:** 2026-12-14 07:23:23 UTC
- **Git commit:** `1af4324`
- **Model:** `Qwen/Qwen3.5-0.8B` (`bfloat16`, `--no-enable-prefix-caching`, `VLLM_ENABLE_V1_MULTIPROCESSING=0`, non-repeating varied filler)

| Probe | Orbital | Total Tokens | Latency | Throughput (tok/s) | Recalled | Resident VRAM (MB) | Expected | Output | Result |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | :---: |
| `1.5K_single_chunk_orbital_OFF` | OFF | 1,719 | 0.31 s | 5,627.0 | 0 | 282.69 | `BULK-CODE-3141` | `BULK-CODE-3141` | **PASS** |
| `1.5K_single_chunk_orbital_ON` | ON | 1,719 | 0.36 s | 4,720.4 | 1 | 282.69 | `BULK-CODE-3141` | `BULK-CODE-3141` | **PASS** |
| `32K_anchor_pos10` | ON | 37,022 | 2.24 s | 16,521.2 | 1 | 282.69 | `ANCHOR-CODE-7742` | `ANCHOR-CODE-7742` | **PASS** |
| `32K_mid_orbital_OFF` | OFF | 37,013 | 1.27 s | 29,063.8 | 0 | 299.32 | `MID-CODE-5519` | `128` | **MISS** |
| `32K_mid_orbital_ON` | ON | 37,019 | 2.25 s | 16,479.8 | 1 | 315.95 | `MID-CODE-5519` | `MID-CODE-5519` | **PASS** |
| `32K_recent_window_pos31K` | ON | 37,016 | 2.24 s | 16,525.8 | 1 | 332.58 | `RECENT-CODE-8834` | `RECENT-CODE-8834` | **PASS** |
| `128K_mid_orbital_OFF` | OFF | 127,895 | 4.28 s | 29,864.3 | 0 | 349.21 | `DEEP-ORBIT-9921` | `479` | **MISS** |
| `128K_mid_orbital_ON` | ON | 127,902 | 7.75 s | 16,504.5 | 1 | 365.84 | `DEEP-ORBIT-9921` | `DEEP-ORBIT-9921` | **PASS** |
