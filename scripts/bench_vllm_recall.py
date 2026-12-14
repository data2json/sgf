"""Live vLLM Two-Tier SGF recall & speed benchmark -> benchmarks/vllm_recall_log.md.

Run with:
    VLLM_ENABLE_V1_MULTIPROCESSING=0 .venv-vllm/bin/python scripts/bench_vllm_recall.py
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

from vllm import LLM, SamplingParams

from sgf.config import SGFConfig
from sgf.vllm_runner import SGFVLLMRunner

_SUBSYSTEMS = (
    "thermal-loop",
    "power-bus",
    "coolant-pump",
    "gyro-array",
    "solar-wing",
    "comm-relay",
    "star-tracker",
    "battery-pack",
    "reaction-wheel",
    "propellant-valve",
)
_LOCATIONS = (
    "sector-alpha",
    "bay-north",
    "deck-three",
    "truss-east",
    "module-west",
    "node-four",
    "hull-aft",
    "core-central",
)
_TEMPLATES = (
    "Entry {i}: {sub} in {loc} reported steady pressure and nominal voltage during cycle {c}.\n",
    (
        "Log {i}: inspection of {sub} at {loc} confirmed balanced load "
        "and clean airflow in pass {c}.\n"
    ),
    (
        "Note {i}: scheduled check on {sub} ({loc}) recorded baseline drift "
        "within tolerance on run {c}.\n"
    ),
    (
        "Status {i}: {sub} operating normally near {loc}; telemetry packet {c} "
        "archived without alerts.\n"
    ),
)


def _make_doc(total_lines: int, needle_line: int, needle_text: str) -> str:
    return _make_multi_doc(total_lines, [(needle_line, needle_text)])


def _make_multi_doc(total_lines: int, needles: list[tuple[int, str]]) -> str:
    needle_map = dict(needles)
    lines: list[str] = []
    for i in range(total_lines):
        if i in needle_map:
            lines.append(needle_map[i] + "\n")
        else:
            tmpl = _TEMPLATES[i % len(_TEMPLATES)]
            sub = _SUBSYSTEMS[(i * 3 + 1) % len(_SUBSYSTEMS)]
            loc = _LOCATIONS[(i * 5 + 2) % len(_LOCATIONS)]
            lines.append(tmpl.format(i=i, sub=sub, loc=loc, c=100 + (i * 7) % 899))
    return "".join(lines)


def _git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"warning: could not resolve git revision: {exc}", file=sys.stderr)
        return "unknown"


def main() -> None:
    model_name = "Qwen/Qwen3.5-0.8B"
    llm = LLM(
        model=model_name,
        dtype="bfloat16",
        max_model_len=131072,
        max_num_seqs=16,
        gpu_memory_utilization=0.5,
        enforce_eager=True,
        language_model_only=True,
        enable_prefix_caching=False,
        attention_config={"backend": "CUSTOM"},
    )
    sp = SamplingParams(temperature=0.0, max_tokens=24)

    probes = [
        # Single-chunk bulk-prefill probe (~1.5K toks > 576, needle at line 15 -> outside 512w)
        (
            "1.5K_single_chunk_orbital_OFF",
            False,
            _make_doc(65, 15, "The secret vault passkey is BULK-CODE-3141."),
            "What is the secret vault passkey? Reply with only the code.",
            "BULK-CODE-3141",
        ),
        (
            "1.5K_single_chunk_orbital_ON",
            True,
            _make_doc(65, 15, "The secret vault passkey is BULK-CODE-3141."),
            "What is the secret vault passkey? Reply with only the code.",
            "BULK-CODE-3141",
        ),
        # Multi-chunk 32K probes
        (
            "32K_anchor_pos10",
            True,
            _make_doc(1350, 0, "The anchor passkey is ANCHOR-CODE-7742."),
            "What is the anchor passkey? Reply with only the code.",
            "ANCHOR-CODE-7742",
        ),
        (
            "32K_mid_orbital_OFF",
            False,
            _make_doc(1350, 675, "The mid-document passkey is MID-CODE-5519."),
            "What is the mid-document passkey? Reply with only the code.",
            "MID-CODE-5519",
        ),
        (
            "32K_mid_orbital_ON",
            True,
            _make_doc(1350, 675, "The mid-document passkey is MID-CODE-5519."),
            "What is the mid-document passkey? Reply with only the code.",
            "MID-CODE-5519",
        ),
        (
            "32K_recent_window_pos31K",
            True,
            _make_doc(1350, 1345, "The recent passkey is RECENT-CODE-8834."),
            "What is the recent passkey? Reply with only the code.",
            "RECENT-CODE-8834",
        ),
        # Multi-chunk 128K probes (orbital OFF control + orbital ON)
        (
            "128K_mid_orbital_OFF",
            False,
            _make_doc(4570, 2285, "The deep orbital passkey is DEEP-ORBIT-9921."),
            "What is the deep orbital passkey? Reply with only the code.",
            "DEEP-ORBIT-9921",
        ),
        (
            "128K_mid_orbital_ON",
            True,
            _make_doc(4570, 2285, "The deep orbital passkey is DEEP-ORBIT-9921."),
            "What is the deep orbital passkey? Reply with only the code.",
            "DEEP-ORBIT-9921",
        ),
        # Contested 5-hop variable tracking at ~128K (both V1..V5 & W1..W5 in doc)
        (
            "128K_vt_5hop_V5",
            True,
            _make_multi_doc(
                4550,
                [
                    (400, "Variable V1 = 847291."),
                    (700, "Variable W1 = 319042."),
                    (1100, "Variable V2 = V1."),
                    (1400, "Variable W2 = W1."),
                    (1900, "Variable V3 = V2."),
                    (2200, "Variable W3 = W2."),
                    (2700, "Variable V4 = V3."),
                    (3000, "Variable W4 = W3."),
                    (3400, "Variable V5 = V4."),
                    (3700, "Variable W5 = W4."),
                ],
            ),
            "What is the numeric value of variable V5? Reply with only the number.",
            "847291",
        ),
        (
            "128K_vt_5hop_W5",
            True,
            _make_multi_doc(
                4550,
                [
                    (400, "Variable V1 = 847291."),
                    (700, "Variable W1 = 319042."),
                    (1100, "Variable V2 = V1."),
                    (1400, "Variable W2 = W1."),
                    (1900, "Variable V3 = V2."),
                    (2200, "Variable W3 = W2."),
                    (2700, "Variable V4 = V3."),
                    (3000, "Variable W4 = W3."),
                    (3400, "Variable V5 = V4."),
                    (3700, "Variable W5 = W4."),
                ],
            ),
            "What is the numeric value of variable W5? Reply with only the number.",
            "319042",
        ),
        # Competing-value update at ~128K (early value superseded mid-document)
        (
            "128K_competing_update",
            True,
            _make_multi_doc(
                4550,
                [
                    (800, "The vault code for Project Orion is ALPHA-111."),
                    (2600, "Update: the vault code for Project Orion is now BETA-999."),
                ],
            ),
            "What is the current vault code for Project Orion? Reply with only the code.",
            "BETA-999",
        ),
    ]

    rows: list[str] = []
    for name, enable_orbital, doc, q, expected in probes:
        runner = SGFVLLMRunner(llm=llm, sgf_config=SGFConfig(enable_orbital=enable_orbital))
        try:
            t0 = time.perf_counter()
            res = runner.ask_document(doc, question=q, sampling_params=sp)
            dt = time.perf_counter() - t0
            tok_s = res.total_tokens / max(dt, 1e-6)
            hit = expected in res.answer
            status = "PASS" if hit else "MISS"
            print(
                f"{name:32s} | {res.total_tokens:7d} tok | {dt:5.2f}s | {tok_s:8.1f} tok/s "
                f"| rec={len(res.recalled_records)} | vram={res.resident_vram_mb:5.2f}MB "
                f"| {status} | out={res.answer!r}"
            )
            rows.append(
                f"| `{name}` | {'ON' if enable_orbital else 'OFF'} | {res.total_tokens:,} "
                f"| {dt:.2f} s | {tok_s:,.1f} | {len(res.recalled_records)} "
                f"| {res.resident_vram_mb:.2f} | `{expected}` | `{res.answer}` | **{status}** |"
            )
        finally:
            runner.close()

    out_path = Path("benchmarks/vllm_recall_log.md")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    header = (
        f"# vLLM Two-Tier SGF Recall & Speed Log\n\n"
        f"- **Timestamp:** {ts}\n"
        f"- **Git commit:** `{_git_rev()}`\n"
        f"- **Model:** `{model_name}` (`bfloat16`, `--no-enable-prefix-caching`, "
        f"`VLLM_ENABLE_V1_MULTIPROCESSING=0`, non-repeating varied filler)\n\n"
        f"| Probe | Orbital | Total Tokens | Latency | Throughput (tok/s) | Recalled "
        f"| Resident VRAM (MB) | Expected | Output | Result |\n"
        f"| --- | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- | :---: |\n"
    )
    out_path.write_text(header + "\n".join(rows) + "\n", encoding="utf-8")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
