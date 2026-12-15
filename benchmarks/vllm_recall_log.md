# vLLM Two-Tier SGF Recall & Speed Log

- **Timestamp:** 2026-12-15 02:05:35 UTC
- **Git commit:** `a12ae35`
- **Model:** `Qwen/Qwen3.5-0.8B` (`bfloat16`, `--no-enable-prefix-caching`, `VLLM_ENABLE_V1_MULTIPROCESSING=0`, non-repeating varied filler)

| Probe | Orbital | Total Tokens | Latency | Throughput (tok/s) | Recalled | Resident VRAM (MB) | Expected | Output | Result |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | :---: |
| `1.5K_single_chunk_orbital_OFF` | OFF | 1,719 | 0.31 s | 5,560.0 | 0 | 282.69 | `BULK-CODE-3141` | `BULK-CODE-3141` | **PASS** |
| `1.5K_single_chunk_orbital_ON` | ON | 1,719 | 0.34 s | 5,037.4 | 1 | 282.69 | `BULK-CODE-3141` | `BULK-CODE-3141` | **PASS** |
| `32K_anchor_pos10` | ON | 37,022 | 1.39 s | 26,710.6 | 1 | 282.69 | `ANCHOR-CODE-7742` | `ANCHOR-CODE-7742` | **PASS** |
| `32K_mid_orbital_OFF` | OFF | 37,014 | 1.00 s | 37,115.2 | 0 | 299.32 | `MID-CODE-5519` | `1334` | **MISS** |
| `32K_mid_orbital_ON` | ON | 37,019 | 1.36 s | 27,217.3 | 1 | 315.95 | `MID-CODE-5519` | `MID-CODE-5519` | **PASS** |
| `32K_recent_window_pos31K` | ON | 37,016 | 1.36 s | 27,208.6 | 1 | 332.58 | `RECENT-CODE-8834` | `RECENT-CODE-8834` | **PASS** |
| `128K_mid_orbital_OFF` | OFF | 127,895 | 3.10 s | 41,293.4 | 0 | 349.21 | `DEEP-ORBIT-9921` | `435` | **MISS** |
| `128K_mid_orbital_ON` | ON | 127,902 | 4.33 s | 29,506.3 | 1 | 365.84 | `DEEP-ORBIT-9921` | `DEEP-ORBIT-9921` | **PASS** |
| `128K_vt_5hop_V5` | ON | 127,166 | 4.57 s | 27,845.9 | 10 | 365.84 | `847291` | `847291` | **PASS** |
| `128K_vt_5hop_W5` | ON | 127,166 | 4.59 s | 27,708.7 | 10 | 365.84 | `319042` | `319042` | **PASS** |
| `128K_competing_update` | ON | 127,328 | 4.26 s | 29,906.5 | 1 | 365.84 | `BETA-999` | `BETA-999` | **PASS** |
