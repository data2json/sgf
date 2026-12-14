# vLLM SGF Multi-Stream Concurrency Log (1 / 2 / 4 / 8 / 16 / 32 Streams)

- **Timestamp:** 2026-12-14 19:56:30 UTC
- **Git commit:** `2e210cf`
- **Model:** `Qwen/Qwen3.5-0.8B` (`bfloat16`, `--no-enable-prefix-caching`, `~4K` tokens/stream, unique per-stream anchor passkey)

| Streams | Prompt Tokens | Output Tokens | Latency | Total Throughput (tok/s) | Output Throughput (tok/s) | Exact Recall | SGF VRAM (MB) | GPU Alloc (MB) | Host RAM RSS (MB) |
| ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| 1 | 3,989 | 12 | 0.39 s | 10,299.8 | 30.9 | **1/1** | 1064.2 | 4328.9 | 2810.4 |
| 2 | 7,978 | 24 | 0.38 s | 21,279.7 | 63.8 | **2/2** | 1064.2 | 4328.9 | 2813.7 |
| 4 | 15,956 | 48 | 0.59 s | 26,981.3 | 80.9 | **4/4** | 1064.2 | 4366.1 | 2814.6 |
| 8 | 31,912 | 96 | 1.06 s | 30,202.8 | 90.6 | **8/8** | 1064.2 | 4368.8 | 2816.6 |
| 16 | 63,836 | 192 | 1.94 s | 32,936.0 | 98.8 | **16/16** | 1064.2 | 4382.0 | 2819.0 |
| 32 | 127,692 | 384 | 3.95 s | 32,430.6 | 97.2 | **32/32** | 1064.2 | 4406.2 | 2822.2 |
