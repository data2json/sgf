# vLLM Two-Tier SGF Recall & Speed Log

- **Timestamp:** 2026-12-15 02:25:25 UTC
- **Git commit:** `7afe1f1`
- **Model:** `Qwen/Qwen3.5-0.8B` (`bfloat16`, `--no-enable-prefix-caching`, `VLLM_ENABLE_V1_MULTIPROCESSING=0`, non-repeating varied filler)

| Probe | Orbital | Total Tokens | Latency | Throughput (tok/s) | Recalled | Resident VRAM (MB) | Expected | Output | Result |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | :---: |
| `1.5K_single_chunk_orbital_OFF` | OFF | 1,719 | 0.31 s | 5,603.0 | 0 | 282.69 | `BULK-CODE-3141` | `BULK-CODE-3141` | **PASS** |
| `1.5K_single_chunk_orbital_ON` | ON | 1,719 | 0.34 s | 5,032.3 | 1 | 282.69 | `BULK-CODE-3141` | `BULK-CODE-3141` | **PASS** |
| `32K_anchor_pos10` | ON | 37,022 | 1.40 s | 26,401.2 | 1 | 282.69 | `ANCHOR-CODE-7742` | `ANCHOR-CODE-7742` | **PASS** |
| `32K_mid_orbital_OFF` | OFF | 37,014 | 0.96 s | 38,570.4 | 0 | 299.32 | `MID-CODE-5519` | `1334` | **MISS** |
| `32K_mid_orbital_ON` | ON | 37,019 | 1.37 s | 27,030.8 | 1 | 315.95 | `MID-CODE-5519` | `MID-CODE-5519` | **PASS** |
| `32K_recent_window_pos31K` | ON | 37,016 | 1.37 s | 27,051.8 | 1 | 332.58 | `RECENT-CODE-8834` | `RECENT-CODE-8834` | **PASS** |
| `128K_mid_orbital_OFF` | OFF | 127,895 | 3.11 s | 41,161.8 | 0 | 349.21 | `DEEP-ORBIT-9921` | `435` | **MISS** |
| `128K_mid_orbital_ON` | ON | 127,902 | 4.30 s | 29,714.1 | 1 | 365.84 | `DEEP-ORBIT-9921` | `DEEP-ORBIT-9921` | **PASS** |
| `128K_vt_5hop_V5` | ON | 127,166 | 4.50 s | 28,284.6 | 10 | 365.84 | `847291` | `847291` | **PASS** |
| `128K_vt_5hop_W5` | ON | 127,166 | 4.45 s | 28,560.6 | 10 | 365.84 | `319042` | `319042` | **PASS** |
| `128K_competing_update` | ON | 127,328 | 4.17 s | 30,509.6 | 1 | 365.84 | `BETA-999` | `BETA-999` | **PASS** |
