# vLLM SGF Throughput Log (`8 × 2,048 / 64`, Post-Hardening)

- **Timestamp:** 2026-12-14 19:56 UTC
- **Git commit:** `2e210cf`
- **Model:** `Qwen/Qwen3.5-0.8B` (`bfloat16`, `--enforce-eager`, `--language-model-only`, `--no-enable-prefix-caching`, `--max-num-seqs 64`, `--attention-config '{"backend":"CUSTOM"}'`)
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

| Workload | Prompt Tokens | Output Tokens | Requests/s | Total Throughput (tok/s) | Output Throughput (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `8 × 2,048 / 64` (random dataset) | 16,384 | 512 | 4.84 | **10,215.13** | 309.55 |
