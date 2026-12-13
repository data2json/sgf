"""Reproducible Qwen3.5 chat-template + Instruct sampling evaluation (18K / 21K / 128K)."""

from __future__ import annotations

import argparse
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from sgf.config import SGFConfig
from sgf.runner import SGFRunner

_BASE_PARA = (
    "The coastal weather station logged barometric readings every hour throughout the season. "
    "Technicians checked the anemometer bearings and calibrated the rain gauge before sunset. "
)
_SYS_PROMPT = (
    "<|im_start|>system\n"
    "You are a precise assistant. Answer concisely using recalled facts.<|im_end|>\n"
)


def _wrap_chat(question: str) -> str:
    return (
        f"<|im_start|>user\n{question}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def _run_probes(
    runner: SGFRunner,
    probes: list[tuple[str, str, str]],
) -> None:
    for name, q, exp in probes:
        res = runner.on_user_turn(
            _wrap_chat(q),
            max_new_tokens=32,
            temperature=0.7,
            top_p=0.8,
            top_k=20,
            presence_penalty=1.5,
            repetition_penalty=1.0,
        )
        rec_texts = [r.statement_text for r in res.recalled_records]
        print(
            f"[{name}] tokens={res.total_tokens} match={exp in res.answer} "
            f"answer={res.answer!r} recalled_n={len(rec_texts)}"
        )
        if "vt_5hop" in name:
            print(f"  recalled: {rec_texts}")


def _make_runner(seed: int) -> tuple[SGFRunner, Any]:
    torch.manual_seed(seed)
    model_id = "Qwen/Qwen3.5-0.8B"
    tok = AutoTokenizer.from_pretrained(model_id)
    model: Any = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
    model = model.to("cuda")
    model.eval()
    runner = SGFRunner(
        model,
        tok,
        SGFConfig(enable_orbital=True, enable_sink_filter=False),
        system_prompt=_SYS_PROMPT,
    )
    return runner, tok


def run_18k(seed: int = 42) -> None:
    runner, _ = _make_runner(seed)
    try:
        filler = _BASE_PARA * 200
        runner.feed_chunks(
            "Critical record: The secret vault passkey for Orion is 739104.\n"
            "Critical record: The telemetry beacon code for Lyra is 582910.\n",
            chunk_size=512,
        )
        runner.feed_chunks(filler, chunk_size=2048)
        runner.feed_chunks(
            "Status update: The launch_code of Apollo is ALPHA111.\n", chunk_size=512
        )
        runner.feed_chunks(filler, chunk_size=2048)
        runner.feed_chunks(
            "Status update: The launch_code of Apollo is BETA999.\n", chunk_size=512
        )
        runner.feed_chunks(filler, chunk_size=2048)
        _run_probes(
            runner,
            [
                ("niah_single", "What is the secret vault passkey for Orion?", "739104"),
                ("niah_multikey", "What is the telemetry beacon code for Lyra?", "582910"),
                ("competing_update", "What is the current launch_code of Apollo?", "BETA999"),
            ],
        )
    finally:
        runner.close()


def run_21k(seed: int = 42) -> None:
    runner, _ = _make_runner(seed)
    try:
        filler = _BASE_PARA * 70
        hops = [
            "Variable log: V1 = 847291.\n",
            "Variable log: W1 = 319042.\n",
            "Variable log: V2 = V1.\n",
            "Variable log: W2 = W1.\n",
            "Variable log: V3 = V2.\n",
            "Variable log: W3 = W2.\n",
            "Variable log: V4 = V3.\n",
            "Variable log: W4 = W3.\n",
            "Variable log: V5 = V4.\n",
            "Variable log: W5 = W4.\n",
        ]
        for h in hops:
            runner.feed_chunks(h, chunk_size=512)
            runner.feed_chunks(filler, chunk_size=2048)
        _run_probes(
            runner,
            [
                ("vt_5hop_V5", "What is the numeric value of V5?", "847291"),
                ("vt_5hop_W5", "What is the numeric value of W5?", "319042"),
            ],
        )
    finally:
        runner.close()


def run_128k(seed: int = 42) -> None:
    runner, tok = _make_runner(seed)
    try:
        base_len = len(tok.encode(_BASE_PARA, add_special_tokens=False))
        seg_filler = _BASE_PARA * (11000 // base_len + 1)

        events = [
            (
                "Critical record: The secret vault passkey for Orion is 739104.\n"
                "Critical record: The telemetry beacon code for Lyra is 582910.\n"
            ),
            "Status update: The launch_code of Apollo is ALPHA111.\n",
            "Variable log: V1 = 847291.\n",
            "Variable log: W1 = 319042.\n",
            "Variable log: V2 = V1.\n",
            "Variable log: W2 = W1.\n",
            "Variable log: V3 = V2.\n",
            "Variable log: W3 = W2.\n",
            "Variable log: V4 = V3.\n",
            "Variable log: W4 = W3.\n",
            "Variable log: V5 = V4.\n",
            (
                "Variable log: W5 = W4.\n"
                "Status update: The launch_code of Apollo is BETA999.\n"
            ),
        ]

        vram_early: int | None = None
        for i, ev in enumerate(events):
            runner.feed_chunks(ev, chunk_size=512)
            runner.feed_chunks(seg_filler, chunk_size=2048, track_word_freq=True)
            if i == 0:
                torch.cuda.synchronize()
                vram_early = torch.cuda.memory_allocated("cuda")

        torch.cuda.synchronize()
        vram_late = torch.cuda.memory_allocated("cuda")
        assert vram_early is not None
        vram_delta_mb = abs(vram_late - vram_early) / (1024 * 1024)
        resident_mb = runner.cache.resident_bytes() / (1024 * 1024)
        sqlite_kb = runner.store.sqlite_size_bytes() / 1024.0
        print(
            f"STREAM DONE: total_tokens={runner.cache.total_tokens} "
            f"resident_vram_mb={resident_mb:.2f} "
            f"vram_delta_mb={vram_delta_mb:.3f} sqlite_kb={sqlite_kb:.1f}"
        )

        _run_probes(
            runner,
            [
                ("niah_single", "What is the secret vault passkey for Orion?", "739104"),
                ("niah_multikey", "What is the telemetry beacon code for Lyra?", "582910"),
                ("competing_update", "What is the current launch_code of Apollo?", "BETA999"),
                ("vt_5hop_V5", "What is the numeric value of V5?", "847291"),
                ("vt_5hop_W5", "What is the numeric value of W5?", "319042"),
            ],
        )
    finally:
        runner.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["18k", "21k", "128k"], default="128k")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.mode == "18k":
        run_18k(seed=args.seed)
    elif args.mode == "21k":
        run_21k(seed=args.seed)
    else:
        run_128k(seed=args.seed)
