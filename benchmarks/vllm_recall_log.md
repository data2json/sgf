# vLLM Two-Tier SGF Recall & Speed Log

- **Timestamp:** 2026-12-14 19:15:39 UTC
- **Git commit:** `3434d89`
- **Model:** `Qwen/Qwen3.5-0.8B` (`bfloat16`, `--no-enable-prefix-caching`, `VLLM_ENABLE_V1_MULTIPROCESSING=0`, non-repeating varied filler)

| Probe | Orbital | Total Tokens | Latency | Throughput (tok/s) | Recalled | Resident VRAM (MB) | Expected | Output | Result |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | :---: |
| `1.5K_single_chunk_orbital_OFF` | OFF | 1,719 | 0.33 s | 5,270.0 | 0 | 282.69 | `BULK-CODE-3141` | `BULK-CODE-3141` | **PASS** |
| `1.5K_single_chunk_orbital_ON` | ON | 1,719 | 0.36 s | 4,787.6 | 1 | 282.69 | `BULK-CODE-3141` | `BULK-CODE-3141` | **PASS** |
| `32K_anchor_pos10` | ON | 37,022 | 2.00 s | 18,499.7 | 1 | 282.69 | `ANCHOR-CODE-7742` | `ANCHOR-CODE-7742` | **PASS** |
| `32K_mid_orbital_OFF` | OFF | 37,013 | 1.26 s | 29,316.0 | 0 | 299.32 | `MID-CODE-5519` | `128` | **MISS** |
| `32K_mid_orbital_ON` | ON | 37,019 | 1.97 s | 18,782.1 | 1 | 315.95 | `MID-CODE-5519` | `MID-CODE-5519` | **PASS** |
| `32K_recent_window_pos31K` | ON | 37,016 | 1.97 s | 18,797.6 | 1 | 332.58 | `RECENT-CODE-8834` | `RECENT-CODE-8834` | **PASS** |
| `128K_mid_orbital_OFF` | OFF | 127,895 | 4.24 s | 30,179.9 | 0 | 349.21 | `DEEP-ORBIT-9921` | `479` | **MISS** |
| `128K_mid_orbital_ON` | ON | 127,902 | 6.33 s | 20,192.5 | 1 | 365.84 | `DEEP-ORBIT-9921` | `DEEP-ORBIT-9921` | **PASS** |
| `128K_vt_5hop_V5` | ON | 127,166 | 6.55 s | 19,429.0 | 10 | 365.84 | `847291` | `847291` | **PASS** |
| `128K_vt_5hop_W5` | ON | 127,166 | 6.54 s | 19,451.2 | 10 | 365.84 | `319042` | `319042` | **PASS** |
| `128K_competing_update` | ON | 127,328 | 6.21 s | 20,490.0 | 1 | 365.84 | `BETA-999` | `BETA-999` | **PASS** |
