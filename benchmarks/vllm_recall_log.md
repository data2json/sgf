# vLLM Two-Tier SGF Recall & Speed Log

- **Timestamp:** 2026-12-14 19:38:39 UTC
- **Git commit:** `7108de4`
- **Model:** `Qwen/Qwen3.5-0.8B` (`bfloat16`, `--no-enable-prefix-caching`, `VLLM_ENABLE_V1_MULTIPROCESSING=0`, non-repeating varied filler)

| Probe | Orbital | Total Tokens | Latency | Throughput (tok/s) | Recalled | Resident VRAM (MB) | Expected | Output | Result |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | :---: |
| `1.5K_single_chunk_orbital_OFF` | OFF | 1,719 | 0.30 s | 5,716.5 | 0 | 282.69 | `BULK-CODE-3141` | `BULK-CODE-3141` | **PASS** |
| `1.5K_single_chunk_orbital_ON` | ON | 1,719 | 0.35 s | 4,935.9 | 1 | 282.69 | `BULK-CODE-3141` | `BULK-CODE-3141` | **PASS** |
| `32K_anchor_pos10` | ON | 37,022 | 1.76 s | 21,044.4 | 1 | 282.69 | `ANCHOR-CODE-7742` | `ANCHOR-CODE-7742` | **PASS** |
| `32K_mid_orbital_OFF` | OFF | 37,013 | 1.26 s | 29,423.8 | 0 | 299.32 | `MID-CODE-5519` | `128` | **MISS** |
| `32K_mid_orbital_ON` | ON | 37,019 | 1.73 s | 21,410.5 | 1 | 315.95 | `MID-CODE-5519` | `MID-CODE-5519` | **PASS** |
| `32K_recent_window_pos31K` | ON | 37,016 | 1.74 s | 21,275.1 | 1 | 332.58 | `RECENT-CODE-8834` | `RECENT-CODE-8834` | **PASS** |
| `128K_mid_orbital_OFF` | OFF | 127,895 | 4.24 s | 30,190.2 | 0 | 349.21 | `DEEP-ORBIT-9921` | `479` | **MISS** |
| `128K_mid_orbital_ON` | ON | 127,902 | 5.56 s | 23,007.1 | 1 | 365.84 | `DEEP-ORBIT-9921` | `DEEP-ORBIT-9921` | **PASS** |
| `128K_vt_5hop_V5` | ON | 127,166 | 5.72 s | 22,221.3 | 10 | 365.84 | `847291` | `847291` | **PASS** |
| `128K_vt_5hop_W5` | ON | 127,166 | 5.68 s | 22,376.9 | 10 | 365.84 | `319042` | `319042` | **PASS** |
| `128K_competing_update` | ON | 127,328 | 5.40 s | 23,567.4 | 1 | 365.84 | `BETA-999` | `BETA-999` | **PASS** |
