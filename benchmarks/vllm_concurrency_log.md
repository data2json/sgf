# vLLM SGF Multi-Stream Concurrency Log (1 / 2 / 4 / 8 / 16 / 32 Streams)

- **Timestamp:** 2026-12-14 07:10:44 UTC
- **Git commit:** `c27f2de`
- **Model:** `Qwen/Qwen3.5-0.8B` (`bfloat16`, `--no-enable-prefix-caching`, `~4K` tokens/stream, unique per-stream anchor passkey)

| Streams | Prompt Tokens | Output Tokens | Latency | Total Throughput (tok/s) | Output Throughput (tok/s) | Exact Recall | SGF VRAM (MB) | GPU Alloc (MB) | Host RAM RSS (MB) |
| ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| 1 | 3,989 | 12 | 0.39 s | 10,183.6 | 30.5 | **1/1** | 1064.2 | 4328.9 | 2808.6 |
| 2 | 7,978 | 24 | 0.38 s | 20,906.0 | 62.7 | **2/2** | 1064.2 | 4328.9 | 2811.9 |
| 4 | 15,956 | 48 | 0.59 s | 27,051.3 | 81.1 | **4/4** | 1064.2 | 4366.1 | 2812.8 |
| 8 | 31,912 | 96 | 1.02 s | 31,289.5 | 93.8 | **8/8** | 1064.2 | 4368.8 | 2814.8 |
| 16 | 63,836 | 192 | 1.95 s | 32,847.1 | 98.5 | **16/16** | 1064.2 | 4382.0 | 2817.2 |
| 32 | 127,692 | 384 | 3.97 s | 32,232.8 | 96.6 | **32/32** | 1064.2 | 4406.2 | 2820.4 |
