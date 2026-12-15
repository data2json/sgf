# vLLM Standard (`FLASH_ATTN`) vs SGF (`CUSTOM`) Concurrent Streaming Comparison

- **Timestamp:** 2026-12-14 23:35:18 UTC
- **Git commit:** `2a938e8`
- **Model:** `Qwen/Qwen3.5-0.8B` (`bfloat16`, `--enforce-eager`, `--no-enable-prefix-caching`, `--gpu-memory-utilization 0.5`)
- **Workload:** `~32,768` prompt tokens/stream, `32` output tokens/stream, line-0 anchor passkey in repeated filler (Resident Field tier)
- **Memory note:** `PyTorch Peak (MB)` reports `torch.cuda.max_memory_allocated()` (SGF peaks at `5,343.7 MB` vs. Stock's `2,205.0 MB` at 64 streams; SGF's 64-slot resident pool accounts for `1,064.2 MB` inside PyTorch plus prefill/decode buffers, whereas Stock vLLM's paged KV cache is allocated outside `torch.cuda.max_memory_allocated()`).

| Streams | Stock Latency | SGF Latency | Speedup | Stock tok/s | SGF tok/s | Stock PyTorch Peak (MB) | SGF PyTorch Peak (MB) | Stock Line-0 Recall | SGF Line-0 Recall |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| 1 | 0.73 s | 0.94 s | **0.78x** | 45,047.8 | 34,945.8 | 2,106.5 | 5,050.1 | 1/1 | **1/1** |
| 4 | 2.34 s | 2.95 s | **0.79x** | 56,130.2 | 44,480.5 | 2,205.0 | 5,263.7 | 4/4 | **4/4** |
| 8 | 4.49 s | 5.69 s | **0.79x** | 58,397.2 | 46,137.1 | 2,205.0 | 5,282.3 | 8/8 | **8/8** |
| 16 | 8.82 s | 11.21 s | **0.79x** | 59,532.1 | 46,834.4 | 2,205.0 | 5,308.7 | 16/16 | **16/16** |
| 32 | 17.49 s | 22.25 s | **0.79x** | 60,013.3 | 47,169.9 | 2,205.0 | 5,330.1 | 32/32 | **32/32** |
| 64 | 34.74 s | 44.13 s | **0.79x** | 60,428.7 | 47,576.6 | 2,205.0 | 5,343.7 | 64/64 | **64/64** |
