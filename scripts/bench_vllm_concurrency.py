"""Multi-stream (1/2/4/8/16/32) vLLM SGF throughput, latency & recall sweep.

Logs results to benchmarks/vllm_concurrency_log.md.
Run with:
    VLLM_ENABLE_V1_MULTIPROCESSING=0 .venv-vllm/bin/python scripts/bench_vllm_concurrency.py
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import torch

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

from vllm import LLM, SamplingParams

from sgf.vllm_backend import get_active_sgf_impls

FILLER_LINE = (
    "Routine telemetry log: subsystem nominal, pressure stable, temperature within bounds, "
    "all sensors reporting standard baseline readings without anomalies.\n"
)


def _host_rss_mb() -> float:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    except OSError as exc:
        print(f"warning: could not read /proc/self/status VmRSS: {exc}", file=sys.stderr)
    return 0.0


def _git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"warning: could not resolve git revision: {exc}", file=sys.stderr)
        return "unknown"


def _build_stream_prompt(
    tokenizer: object, stream_idx: int, total_lines: int
) -> tuple[list[int], str]:
    code = f"STREAM-{stream_idx:02d}-KEY-{1000 + stream_idx * 137}"
    lines = [FILLER_LINE] * total_lines
    # Place unique per-stream passkey in the anchor zone (line 0) to verify zero cross-stream bleed
    lines[0] = f"The unique authorization passkey for stream {stream_idx} is {code}.\n"
    body = "".join(lines)
    q = (
        f"What is the unique authorization passkey for stream {stream_idx}? "
        "Reply with only the code."
    )
    msgs = [{"role": "user", "content": f"{body}\n\n{q}"}]
    prompt_text: str = tokenizer.apply_chat_template(  # type: ignore[attr-defined]
        msgs,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    prompt_ids: list[int] = tokenizer.encode(prompt_text, add_special_tokens=False)  # type: ignore[attr-defined]
    return prompt_ids, code


def main() -> None:
    model_name = "Qwen/Qwen3.5-0.8B"
    llm = LLM(
        model=model_name,
        dtype="bfloat16",
        max_model_len=16384,
        max_num_seqs=64,
        gpu_memory_utilization=0.5,
        enforce_eager=True,
        language_model_only=True,
        enable_prefix_caching=False,
        attention_config={"backend": "CUSTOM"},
    )
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=24)

    # Warmup 1 short request so JIT/Triton compile isn't counted in N=1
    w_ids, _ = _build_stream_prompt(tok, 99, 10)
    llm.generate([{"prompt_token_ids": w_ids}], sp, use_tqdm=False)

    stream_counts = [1, 2, 4, 8, 16, 32]
    total_lines = 165  # ~4,000 tokens per stream (bounded regime > S=1024)
    rows: list[str] = []

    for n_streams in stream_counts:
        prompts = []
        expected = []
        prompt_tok_total = 0
        for i in range(n_streams):
            p_ids, code = _build_stream_prompt(tok, i, total_lines)
            prompts.append({"prompt_token_ids": p_ids})
            expected.append(code)
            prompt_tok_total += len(p_ids)

        t0 = time.perf_counter()
        outs = llm.generate(prompts, sp, use_tqdm=False)
        dt = time.perf_counter() - t0

        out_tok_total = sum(len(o.outputs[0].token_ids) for o in outs)
        total_tok = prompt_tok_total + out_tok_total
        tot_tps = total_tok / max(dt, 1e-6)
        out_tps = out_tok_total / max(dt, 1e-6)
        hits = sum(
            1 for exp, o in zip(expected, outs, strict=True) if exp in o.outputs[0].text.strip()
        )
        impls = get_active_sgf_impls()
        sgf_vram_mb = sum(imp.pool.total_resident_bytes() for imp in impls) / (1024**2)
        gpu_alloc_mb = (
            torch.cuda.memory_allocated() / (1024**2) if torch.cuda.is_available() else 0.0
        )
        host_ram_mb = _host_rss_mb()

        print(
            f"streams={n_streams:2d} | {total_tok:7d} tok "
            f"({prompt_tok_total} in / {out_tok_total} out) "
            f"| {dt:5.2f}s | {tot_tps:8.1f} tok/s | {out_tps:6.1f} out/s "
            f"| recall={hits}/{n_streams} | sgf={sgf_vram_mb:6.1f}MB "
            f"| gpu={gpu_alloc_mb:6.1f}MB | ram={host_ram_mb:6.1f}MB"
        )
        rows.append(
            f"| {n_streams} | {prompt_tok_total:,} | {out_tok_total:,} | {dt:.2f} s "
            f"| {tot_tps:,.1f} | {out_tps:,.1f} | **{hits}/{n_streams}** "
            f"| {sgf_vram_mb:.1f} | {gpu_alloc_mb:.1f} | {host_ram_mb:.1f} |"
        )

    out_path = Path("benchmarks/vllm_concurrency_log.md")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    header = (
        f"# vLLM SGF Multi-Stream Concurrency Log (1 / 2 / 4 / 8 / 16 / 32 Streams)\n\n"
        f"- **Timestamp:** {ts}\n"
        f"- **Git commit:** `{_git_rev()}`\n"
        f"- **Model:** `{model_name}` (`bfloat16`, `--no-enable-prefix-caching`, "
        f"`~4K` tokens/stream, unique per-stream anchor passkey)\n\n"
        f"| Streams | Prompt Tokens | Output Tokens | Latency | Total Throughput (tok/s) "
        f"| Output Throughput (tok/s) | Exact Recall | SGF VRAM (MB) "
        f"| GPU Alloc (MB) | Host RAM RSS (MB) |\n"
        f"| ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |\n"
    )
    out_path.write_text(header + "\n".join(rows) + "\n", encoding="utf-8")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
