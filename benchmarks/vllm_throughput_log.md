# vLLM SGF vs Stock Throughput Log (`8 × 2,048 / 64`, Post-Hardening)

- **Timestamp:** 2026-12-15 01:08 UTC
- **Git commit:** `491cf4a`
- **Model:** `Qwen/Qwen3.5-0.8B` (`bfloat16`, `--enforce-eager`, `--language-model-only`, `--no-enable-prefix-caching`, `--max-num-seqs 64`, `--gpu-memory-utilization 0.5`)
- **Command:**
  ```bash
  vllm bench throughput \
    --model Qwen/Qwen3.5-0.8B \
    --dtype bfloat16 \
    --max-model-len 16384 \
    --max-num-seqs 64 \
    --gpu-memory-utilization 0.5 \
    --enforce-eager \
    --language-model-only \
    --no-enable-prefix-caching \
    --attention-config '{"backend":"CUSTOM"}' \
    --input-len 2048 \
    --output-len 64 \
    --num-prompts 8
  ```

| Backend | Workload | Prompt Tokens | Output Tokens | Requests/s | Total Throughput (tok/s) | Output Throughput (tok/s) | Relative Speed |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock (`FLASH_ATTN`) | `8 × 2,048 / 64` (random dataset) | 16,384 | 512 | 5.76 | 12,172.30 | 368.86 | 100.0% |
| SGF (`CUSTOM`) | `8 × 2,048 / 64` (random dataset) | 16,384 | 512 | 5.13 | **10,824.48** | 328.01 | **88.9%** |
