# vLLM SGF Slot Pool & Active Batch Capacity Log (`--gpu-memory-utilization 0.85`, RTX 4090)

- **Timestamp:** 2026-12-15 01:11:41 UTC
- **Git commit:** `491cf4a`
- **Hardware & Model:** NVIDIA RTX 4090 (`23.51 GiB` usable), `Qwen/Qwen3.5-0.8B` (`bfloat16`, `--enforce-eager`, `--no-enable-prefix-caching`, `--gpu-memory-utilization 0.85`)
- **Workload note:** Active requests use `60`-line (`~1.5K`-token) prompts with a line-0 anchor passkey in repeated filler (`16` output tokens/req). `max_model_len` sets the engine ceiling (`33,824` or `131,072`); in the pre-allocated pool runs, `64` short requests execute actively while the remaining `SGFFieldLayer` slots sit pre-allocated (empty/parked) in GPU VRAM (`16.63 MB` fixed footprint per slot).
- **Env knobs:** `SGF_VLLM_MAX_REQUESTS=<N>` and `SGF_VLLM_PREALLOC=1` (pre-allocates `SGFFieldLayer` slots upfront before vLLM locks PyTorch's post-warmup memory fraction)

| Mode | `max_model_len` | Prompt Tok/Req | Allocated Slots | Active Reqs | Parked Empty Slots | Active Line-0 Recall | Throughput (tok/s) | SGF Pool VRAM (MB) | PyTorch Peak (MB) | Free CUDA (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| Active decode batch (`256` short reqs) | `33,824` | `~1,473` | `256` | `256` | `0` | **256/256** | 27,821.9 | 4,257.0 | 12,494.2 | 3,343.7 |
| Active decode batch max (`320` short reqs) | `33,824` | `~1,473` | `320` | `320` | `0` | **320/320** | 26,664.3 | 5,321.2 | 15,076.6 | 3,565.7 |
| Pre-allocated slot pool (`512` slots, balanced) | `131,072` | `~1,470` | `512` | `64` | `448` | **64/64** | 31,834.5 | 8,514.0 | 13,170.7 | 3,705.7 |
| Pre-allocated slot pool (`768` slots, high) | `131,072` | `~1,470` | `768` | `64` | `704` | **64/64** | 32,234.1 | 12,771.0 | 17,776.4 | 3,695.7 |
| Pre-allocated slot pool max (`832` slots) | `131,072` | `~1,470` | `832` | `64` | `768` | **64/64** | 37,390.7 | 13,835.2 | 18,927.6 | 3,635.7 |
