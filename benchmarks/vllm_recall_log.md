# vLLM Two-Tier SGF Recall & Speed Log

- **Timestamp:** 2026-12-14 23:26:41 UTC
- **Git commit:** `2a938e8`
- **Model:** `Qwen/Qwen3.5-0.8B` (`bfloat16`, `--no-enable-prefix-caching`, `VLLM_ENABLE_V1_MULTIPROCESSING=0`, non-repeating varied filler)

| Probe | Orbital | Total Tokens | Latency | Throughput (tok/s) | Recalled | Resident VRAM (MB) | Expected | Output | Result |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | :---: |
| `1.5K_single_chunk_orbital_OFF` | OFF | 1,719 | 0.31 s | 5,614.7 | 0 | 282.69 | `BULK-CODE-3141` | `BULK-CODE-3141` | **PASS** |
| `1.5K_single_chunk_orbital_ON` | ON | 1,719 | 0.47 s | 3,675.7 | 1 | 282.69 | `BULK-CODE-3141` | `BULK-CODE-3141` | **PASS** |
| `32K_anchor_pos10` | ON | 37,022 | 1.29 s | 28,633.4 | 1 | 282.69 | `ANCHOR-CODE-7742` | `ANCHOR-CODE-7742` | **PASS** |
| `32K_mid_orbital_OFF` | OFF | 37,014 | 0.87 s | 42,478.0 | 0 | 299.32 | `MID-CODE-5519` | `1329` | **MISS** |
| `32K_mid_orbital_ON` | ON | 37,019 | 1.27 s | 29,088.3 | 1 | 315.95 | `MID-CODE-5519` | `MID-CODE-5519` | **PASS** |
| `32K_recent_window_pos31K` | ON | 37,016 | 1.27 s | 29,059.7 | 1 | 332.58 | `RECENT-CODE-8834` | `RECENT-CODE-8834` | **PASS** |
| `128K_mid_orbital_OFF` | OFF | 127,895 | 2.78 s | 46,000.5 | 0 | 349.21 | `DEEP-ORBIT-9921` | `499` | **MISS** |
| `128K_mid_orbital_ON` | ON | 127,902 | 3.90 s | 32,806.0 | 1 | 365.84 | `DEEP-ORBIT-9921` | `DEEP-ORBIT-9921` | **PASS** |
| `128K_vt_5hop_V5` | ON | 127,166 | 4.08 s | 31,150.1 | 10 | 365.84 | `847291` | `847291` | **PASS** |
| `128K_vt_5hop_W5` | ON | 127,166 | 4.06 s | 31,285.0 | 10 | 365.84 | `319042` | `319042` | **PASS** |
| `128K_competing_update` | ON | 127,328 | 3.77 s | 33,786.8 | 1 | 365.84 | `BETA-999` | `BETA-999` | **PASS** |
