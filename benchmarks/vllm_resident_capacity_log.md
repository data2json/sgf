# vLLM SGF Resident Session Capacity Log (`--gpu-memory-utilization 0.85`, RTX 4090)

- **Timestamp:** 2026-12-15 00:19:10 UTC
- **Git commit:** `2a938e8` (with `SGF_VLLM_PREALLOC=1` upfront pool pre-allocation)
- **Hardware & Model:** NVIDIA RTX 4090 (`23.51 GiB` usable), `Qwen/Qwen3.5-0.8B` (`bfloat16`, `--enforce-eager`, `--no-enable-prefix-caching`, `--gpu-memory-utilization 0.85`)
- **Env knobs:** `SGF_VLLM_MAX_REQUESTS=<N>` and `SGF_VLLM_PREALLOC=1` (pre-allocates `SGFFieldLayer` slots upfront before vLLM locks PyTorch's post-warmup memory fraction)

| Mode | `max_model_len` | Resident Sessions | Active Batch | Exact Recall | Throughput (tok/s) | SGF Pool VRAM (MB) | PyTorch Peak (MB) | Free CUDA (MB) |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| Active decode batch (`32K`) | `33,824` | `256` | `256` | **256/256** | 27,199.9 | 4,257.0 | 12,494.2 | 3,343.7 |
| Active decode batch max (`32K`) | `33,824` | `320` | `320` | **320/320** | 26,894.2 | 5,321.2 | 15,076.6 | 3,565.7 |
| Pre-allocated resident pool (`128K`, balanced) | `131,072` | `512` | `64` | **64/64** | 32,876.5 | 8,514.0 | 13,170.7 | 3,705.7 |
| Pre-allocated resident pool (`128K`, high) | `131,072` | `768` | `64` | **64/64** | 32,264.0 | 12,771.0 | 17,776.4 | 3,695.7 |
| Pre-allocated resident pool max (`128K`) | `131,072` | `832` | `64` | **64/64** | 38,002.5 | 13,835.2 | 18,927.6 | 3,635.7 |
