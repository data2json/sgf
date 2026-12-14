# vLLM Two-Tier SGF Recall & Speed Log

- **Timestamp:** 2026-12-14 19:35:47 UTC
- **Git commit:** `14517d5`
- **Model:** `Qwen/Qwen3.5-0.8B` (`bfloat16`, `--no-enable-prefix-caching`, `VLLM_ENABLE_V1_MULTIPROCESSING=0`, non-repeating varied filler)

| Probe | Orbital | Total Tokens | Latency | Throughput (tok/s) | Recalled | Resident VRAM (MB) | Expected | Output | Result |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | :---: |
| `1.5K_single_chunk_orbital_OFF` | OFF | 1,719 | 0.31 s | 5,574.6 | 0 | 282.69 | `BULK-CODE-3141` | `BULK-CODE-3141` | **PASS** |
| `1.5K_single_chunk_orbital_ON` | ON | 1,719 | 0.36 s | 4,754.3 | 1 | 282.69 | `BULK-CODE-3141` | `BULK-CODE-3141` | **PASS** |
| `32K_anchor_pos10` | ON | 37,022 | 1.88 s | 19,681.4 | 1 | 282.69 | `ANCHOR-CODE-7742` | `ANCHOR-CODE-7742` | **PASS** |
| `32K_mid_orbital_OFF` | OFF | 37,013 | 1.28 s | 28,993.4 | 0 | 299.32 | `MID-CODE-5519` | `128` | **MISS** |
| `32K_mid_orbital_ON` | ON | 37,019 | 1.84 s | 20,104.6 | 1 | 315.95 | `MID-CODE-5519` | `MID-CODE-5519` | **PASS** |
| `32K_recent_window_pos31K` | ON | 37,016 | 1.85 s | 20,017.6 | 1 | 332.58 | `RECENT-CODE-8834` | `RECENT-CODE-8834` | **PASS** |
| `128K_mid_orbital_OFF` | OFF | 127,895 | 4.27 s | 29,934.4 | 0 | 349.21 | `DEEP-ORBIT-9921` | `479` | **MISS** |
| `128K_mid_orbital_ON` | ON | 127,902 | 5.93 s | 21,552.4 | 1 | 365.84 | `DEEP-ORBIT-9921` | `DEEP-ORBIT-9921` | **PASS** |
| `128K_vt_5hop_V5` | ON | 127,166 | 6.09 s | 20,890.9 | 10 | 365.84 | `847291` | `847291` | **PASS** |
| `128K_vt_5hop_W5` | ON | 127,166 | 6.05 s | 21,019.4 | 10 | 365.84 | `319042` | `319042` | **PASS** |
| `128K_competing_update` | ON | 127,328 | 5.75 s | 22,150.3 | 1 | 365.84 | `BETA-999` | `BETA-999` | **PASS** |
