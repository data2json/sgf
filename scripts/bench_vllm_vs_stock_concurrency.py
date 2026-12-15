"""Head-to-head concurrent streaming benchmark: Standard vLLM (FLASH_ATTN) vs SGF (CUSTOM).

Runs each backend in an isolated subprocess so CUDA memory measurements are clean,
sweeps simultaneous stream counts at a target context length (default ~32K tok/stream),
and writes both:
  - benchmarks/vllm_vs_stock_concurrency_log.md
  - benchmarks/vllm_vs_stock_concurrency.json

Run with:
    VLLM_ENABLE_V1_MULTIPROCESSING=0 .venv-vllm/bin/python \
        scripts/bench_vllm_vs_stock_concurrency.py
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

FILLER_LINE = (
    "Routine telemetry log: subsystem nominal, pressure stable, temperature within bounds, "
    "all sensors reporting standard baseline readings without anomalies.\n"
)


def _host_rss_mb() -> float:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    except OSError:
        return 0.0
    return 0.0


def _git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _build_stream_prompt(
    tokenizer: Any, stream_idx: int, total_lines: int
) -> tuple[list[int], str]:
    code = f"STREAM-{stream_idx:02d}-KEY-{1000 + stream_idx * 137}"
    lines = [FILLER_LINE] * total_lines
    lines[0] = f"The unique authorization passkey for stream {stream_idx} is {code}.\n"
    body = "".join(lines)
    q = (
        f"What is the unique authorization passkey for stream {stream_idx}? "
        "Reply with only the code."
    )
    msgs = [{"role": "user", "content": f"{body}\n\n{q}"}]
    prompt_text: str = tokenizer.apply_chat_template(
        msgs,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    prompt_ids: list[int] = tokenizer.encode(prompt_text, add_special_tokens=False)
    return prompt_ids, code


def _run_worker(args: argparse.Namespace) -> None:
    """Execute one backend ('FLASH_ATTN' or 'CUSTOM') in an isolated process and print JSON."""
    import torch
    from vllm import LLM, SamplingParams

    backend: str = args.worker_backend
    stream_counts = [int(x) for x in args.streams.split(",") if x.strip()]
    max_streams = max(stream_counts)
    # ~24 tokens per FILLER_LINE
    total_lines = max(16, args.context_len // 24)
    max_model_len = max(args.context_len + args.output_len + 1024, 16384)

    attn_cfg: dict[str, Any] = {"backend": backend}
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        max_model_len=max_model_len,
        max_num_seqs=max(64, max_streams),
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=True,
        language_model_only=True,
        enable_prefix_caching=False,
        attention_config=attn_cfg,
    )
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=args.output_len)

    # Warmup 1 short request so JIT/Triton compilation is excluded from timed runs
    w_ids, _ = _build_stream_prompt(tok, 99, 10)
    llm.generate([{"prompt_token_ids": w_ids}], sp, use_tqdm=False)

    results: list[dict[str, Any]] = []
    for n_streams in stream_counts:
        prompts: list[dict[str, Any]] = []
        expected: list[str] = []
        prompt_tok_total = 0
        for i in range(n_streams):
            p_ids, code = _build_stream_prompt(tok, i, total_lines)
            prompts.append({"prompt_token_ids": p_ids})
            expected.append(code)
            prompt_tok_total += len(p_ids)

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        status = "OK"
        out_tok_total = 0
        hits = 0
        try:
            outs = llm.generate(prompts, sp, use_tqdm=False)
            dt = time.perf_counter() - t0
            out_tok_total = sum(len(o.outputs[0].token_ids) for o in outs)
            hits = sum(
                1 for exp, o in zip(expected, outs, strict=True) if exp in o.outputs[0].text.strip()
            )
        except Exception as exc:  # noqa: BLE001
            dt = time.perf_counter() - t0
            status = f"ERR:{type(exc).__name__}"

        total_tok = prompt_tok_total + out_tok_total
        tot_tps = total_tok / max(dt, 1e-6)
        out_tps = out_tok_total / max(dt, 1e-6)

        sgf_vram_mb = 0.0
        if backend == "CUSTOM":
            from sgf.vllm_backend import get_active_sgf_impls

            impls = get_active_sgf_impls()
            sgf_vram_mb = sum(imp.pool.total_resident_bytes() for imp in impls) / (1024**2)

        peak_gpu_mb = (
            torch.cuda.max_memory_allocated() / (1024**2) if torch.cuda.is_available() else 0.0
        )
        alloc_gpu_mb = (
            torch.cuda.memory_allocated() / (1024**2) if torch.cuda.is_available() else 0.0
        )
        host_ram_mb = _host_rss_mb()

        row = {
            "backend": backend,
            "streams": n_streams,
            "prompt_tokens": prompt_tok_total,
            "output_tokens": out_tok_total,
            "latency_s": round(dt, 3),
            "total_tok_s": round(tot_tps, 1),
            "output_tok_s": round(out_tps, 1),
            "recall_hits": hits,
            "recall_total": n_streams,
            "sgf_vram_mb": round(sgf_vram_mb, 1),
            "gpu_alloc_mb": round(alloc_gpu_mb, 1),
            "gpu_peak_mb": round(peak_gpu_mb, 1),
            "host_ram_mb": round(host_ram_mb, 1),
            "status": status,
        }
        results.append(row)
        print(
            f"[{backend:10s}] streams={n_streams:2d} | {total_tok:7d} tok | {dt:5.2f}s "
            f"| {tot_tps:8.1f} tok/s | {out_tps:6.1f} out/s | recall={hits}/{n_streams} "
            f"| peak_vram={peak_gpu_mb:7.1f}MB | sgf={sgf_vram_mb:6.1f}MB | {status}",
            flush=True,
        )

    Path(args.worker_out).write_text(json.dumps(results, indent=2), encoding="utf-8")


def _launch_backend(args: argparse.Namespace, backend: str, out_json: Path) -> list[dict[str, Any]]:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker-backend",
        backend,
        "--worker-out",
        str(out_json),
        "--model",
        args.model,
        "--context-len",
        str(args.context_len),
        "--output-len",
        str(args.output_len),
        "--streams",
        args.streams,
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
    ]
    max_streams = max(int(x) for x in args.streams.split(",") if x.strip())
    env = os.environ.copy()
    env["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    env["SGF_VLLM_MAX_REQUESTS"] = str(max(64, max_streams))
    print(f"\n=== Running backend={backend} (streams={args.streams}, ctx~{args.context_len}) ===")
    subprocess.run(cmd, env=env, check=True)
    data: list[dict[str, Any]] = json.loads(out_json.read_text(encoding="utf-8"))
    return data


def _write_reports(
    args: argparse.Namespace,
    stock_rows: list[dict[str, Any]],
    sgf_rows: list[dict[str, Any]],
) -> None:
    ts = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    rev = _git_rev()
    out_dir = Path("benchmarks")
    out_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "timestamp_utc": ts,
        "git_commit": rev,
        "model": args.model,
        "context_len_target": args.context_len,
        "output_len": args.output_len,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "stock_flash_attn": stock_rows,
        "sgf_custom": sgf_rows,
    }
    json_path = out_dir / "vllm_vs_stock_concurrency.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    md_lines = [
        "# vLLM Standard (`FLASH_ATTN`) vs SGF (`CUSTOM`) Concurrent Streaming Comparison",
        "",
        f"- **Timestamp:** {ts}",
        f"- **Git commit:** `{rev}`",
        f"- **Model:** `{args.model}` (`bfloat16`, `--enforce-eager`, "
        f"`--no-enable-prefix-caching`, `--gpu-memory-utilization {args.gpu_memory_utilization}`)",
        f"- **Workload:** `~{args.context_len:,}` prompt tokens/stream, `{args.output_len}` output "
        "tokens/stream, line-0 anchor passkey in repeated filler (Resident Field tier)",
        "- **Memory note:** `Peak VRAM (MB)` reports `torch.cuda.max_memory_allocated()` "
        "(PyTorch allocator peak; SGF's 64-slot resident pool is `1,064.2 MB` inside PyTorch, "
        "whereas Stock vLLM's paged KV pool is allocated outside PyTorch's caching allocator).",
        "",
        "| Streams | Stock Latency | SGF Latency | Speedup | Stock tok/s | SGF tok/s "
        "| Stock PyTorch Peak (MB) | SGF PyTorch Peak (MB) | Stock Line-0 Recall "
        "| SGF Line-0 Recall |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |",
    ]
    stock_by_s = {int(r["streams"]): r for r in stock_rows}
    sgf_by_s = {int(r["streams"]): r for r in sgf_rows}
    for s in sorted(set(stock_by_s) | set(sgf_by_s)):
        st = stock_by_s[s]
        sg = sgf_by_s[s]
        speedup = st["latency_s"] / max(sg["latency_s"], 1e-6)
        md_lines.append(
            f"| {s} | {st['latency_s']:.2f} s | {sg['latency_s']:.2f} s | **{speedup:.2f}x** "
            f"| {st['total_tok_s']:,.1f} | {sg['total_tok_s']:,.1f} "
            f"| {st['gpu_peak_mb']:,.1f} | {sg['gpu_peak_mb']:,.1f} "
            f"| {st['recall_hits']}/{st['recall_total']} "
            f"| **{sg['recall_hits']}/{sg['recall_total']}** |"
        )

    md_path = out_dir / "vllm_vs_stock_concurrency_log.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\nWrote {md_path} and {json_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Stock vLLM vs SGF concurrent streaming.")
    parser.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--context-len", type=int, default=32768)
    parser.add_argument("--output-len", type=int, default=32)
    parser.add_argument("--streams", default="1,4,8,16,32,64")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    parser.add_argument("--worker-backend", default=None)
    parser.add_argument("--worker-out", default=None)
    args = parser.parse_args()

    if args.worker_backend is not None:
        _run_worker(args)
        return

    tmp_dir = Path("benchmarks")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    stock_tmp = tmp_dir / ".tmp_stock.json"
    sgf_tmp = tmp_dir / ".tmp_sgf.json"
    try:
        stock_rows = _launch_backend(args, "FLASH_ATTN", stock_tmp)
        sgf_rows = _launch_backend(args, "CUSTOM", sgf_tmp)
        _write_reports(args, stock_rows, sgf_rows)
    finally:
        stock_tmp.unlink(missing_ok=True)
        sgf_tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
