"""Verify max active short-prompt decoding batch and max pre-allocated fixed-size SGF slots.

Active requests use 60 filler lines (~1.5K tokens/prompt with a line-0 anchor passkey in
repeated filler); `max_model_len` configures the vLLM engine ceiling (33,824 or 131,072),
while each pre-allocated `SGFFieldLayer` slot occupies a fixed 16.63 MB across the 6 global
layers regardless of sequence length.

Logs results to benchmarks/vllm_resident_capacity_log.md.
Run with:
    VLLM_ENABLE_V1_MULTIPROCESSING=0 .venv-vllm/bin/python \
        scripts/bench_vllm_resident_capacity.py
"""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path


def _git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _run_probe(max_model_len: int, max_seqs: int, sgf_cap: int, prealloc: bool) -> str:
    env = os.environ.copy()
    env["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    env["SGF_VLLM_MAX_REQUESTS"] = str(sgf_cap)
    env["SGF_VLLM_PREALLOC"] = "1" if prealloc else "0"

    code = f"""
import time, torch
from vllm import LLM, SamplingParams
from sgf.vllm_backend import get_active_sgf_impls
from scripts.bench_vllm_vs_stock_concurrency import _build_stream_prompt

llm = LLM(
    model="Qwen/Qwen3.5-0.8B",
    dtype="bfloat16",
    max_model_len={max_model_len},
    max_num_seqs={max_seqs},
    gpu_memory_utilization=0.85,
    enforce_eager=True,
    language_model_only=True,
    enable_prefix_caching=False,
    attention_config={{"backend": "CUSTOM"}},
)
tok = llm.get_tokenizer()
sp = SamplingParams(temperature=0.0, max_tokens=16)
prompts, expected = [], []
ptoks = 0
for i in range({max_seqs}):
    p_ids, k = _build_stream_prompt(tok, i, 60)
    prompts.append({{"prompt_token_ids": p_ids}})
    expected.append(k)
    ptoks += len(p_ids)
if {sgf_cap} > {max_seqs}:
    llm.generate(prompts, sp, use_tqdm=False)
    impls = get_active_sgf_impls()
    for imp in impls:
        s_i = 0
        while len(imp.pool._layers) < {sgf_cap}:
            imp.pool.get_or_create(imp.layer_idx, f"parked_session_{{s_i}}")
            s_i += 1
t0 = time.perf_counter()
outs = llm.generate(prompts, sp, use_tqdm=False)
dt = time.perf_counter() - t0
otoks = sum(len(o.outputs[0].token_ids) for o in outs)
hits = sum(1 for e, o in zip(expected, outs) if e in o.outputs[0].text)
impls = get_active_sgf_impls()
n_res = len(impls[0].pool._layers) + len(impls[0].pool._free_layers)
n_parked = max(0, n_res - {max_seqs})
tok_per_req = ptoks // max(1, {max_seqs})
pool_mb = sum(imp.pool.total_pool_bytes() for imp in impls) / (1024**2)
peak_mb = torch.cuda.max_memory_allocated() / (1024**2)
free_b, _ = torch.cuda.mem_get_info()
print(
    f"ROW|{{tok_per_req:,}}|{{n_res}}|{max_seqs}|{{n_parked}}|{{hits}}/{max_seqs}"
    f"|{{(ptoks+otoks)/dt:,.1f}}|{{pool_mb:,.1f}}|{{peak_mb:,.1f}}|{{free_b/(1024**2):,.1f}}"
)
"""
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Probe failed (seqs={max_seqs}, cap={sgf_cap}):\n{res.stderr[-800:]}")
    for ln in res.stdout.splitlines():
        if ln.startswith("ROW|"):
            return ln
    raise RuntimeError(f"Missing ROW output for seqs={max_seqs}, cap={sgf_cap}")


def main() -> None:
    configs = [
        # (label, max_model_len, max_seqs, sgf_cap, prealloc)
        ("Active decode batch (`256` short reqs)", 33824, 256, 256, False),
        ("Active decode batch max (`320` short reqs)", 33824, 320, 320, False),
        ("Pre-allocated slot pool (`512` slots, balanced)", 131072, 64, 512, True),
        ("Pre-allocated slot pool (`768` slots, high)", 131072, 64, 768, True),
        ("Pre-allocated slot pool max (`832` slots)", 131072, 64, 832, True),
    ]
    rows: list[str] = []
    for label, mlen, mseqs, scap, pre in configs:
        print(f"Running {label}: max_seqs={mseqs}, pool={scap}, prealloc={pre} ...", flush=True)
        raw = _run_probe(mlen, mseqs, scap, pre)
        _, ptok_req, n_res, act, parked, rec, tps, pool_mb, peak_mb, free_mb = raw.split("|")
        rows.append(
            f"| {label} | `{mlen:,}` | `~{ptok_req}` | `{n_res}` | `{act}` | `{parked}` "
            f"| **{rec}** | {tps} | {pool_mb} | {peak_mb} | {free_mb} |"
        )

    ts = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    out_path = Path("benchmarks/vllm_resident_capacity_log.md")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(
        [
            "# vLLM SGF Slot Pool & Active Batch Capacity Log "
            "(`--gpu-memory-utilization 0.85`, RTX 4090)",
            "",
            f"- **Timestamp:** {ts}",
            f"- **Git commit:** `{_git_rev()}`",
            "- **Hardware & Model:** NVIDIA RTX 4090 (`23.51 GiB` usable), `Qwen/Qwen3.5-0.8B` "
            "(`bfloat16`, `--enforce-eager`, `--no-enable-prefix-caching`, "
            "`--gpu-memory-utilization 0.85`)",
            "- **Workload note:** Active requests use `60`-line (`~1.5K`-token) prompts with a "
            "line-0 anchor passkey in repeated filler (`16` output tokens/req). `max_model_len` "
            "sets the engine ceiling (`33,824` or `131,072`); in the pre-allocated pool runs, "
            "`64` short requests execute actively while the remaining `SGFFieldLayer` slots sit "
            "pre-allocated (empty/parked) in GPU VRAM (`16.63 MB` fixed footprint per slot).",
            "- **Env knobs:** `SGF_VLLM_MAX_REQUESTS=<N>` and `SGF_VLLM_PREALLOC=1` "
            "(pre-allocates `SGFFieldLayer` slots upfront before vLLM locks PyTorch's "
            "post-warmup memory fraction)",
            "",
            "| Mode | `max_model_len` | Prompt Tok/Req | Allocated Slots | Active Reqs "
            "| Parked Empty Slots | Active Line-0 Recall | Throughput (tok/s) "
            "| SGF Pool VRAM (MB) | PyTorch Peak (MB) | Free CUDA (MB) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |",
            *rows,
            "",
        ]
    )
    out_path.write_text(content, encoding="utf-8")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
