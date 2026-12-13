"""Gate 5 acceptance test: Decoupled recall & end-to-end NIAH, 5-hop VT, and competing updates."""

from __future__ import annotations

import gc
from typing import Any

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from sgf.config import SGFConfig
from sgf.runner import SGFRunner

_FILLER_PARAGRAPH = (
    "The coastal weather station logged barometric readings every hour throughout the season. "
    "Technicians checked the anemometer bearings and calibrated the rain gauge before sunset. "
    "Archived logs from prior months showed typical seasonal humidity along the harbor. "
)


def _build_filler(tokenizer: Any, target_tokens: int) -> str:
    base_len = len(tokenizer.encode(_FILLER_PARAGRAPH, add_special_tokens=False))
    reps = max(1, target_tokens // max(base_len, 1))
    return _FILLER_PARAGRAPH * reps


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required for Gate 5")
@pytest.mark.parametrize("context_tokens", [32_768, 131_072])
def test_end_to_end_niah_vt_and_competing_updates(context_tokens: int) -> None:
    """Run synthetic NIAH, 5-hop variable tracking, and competing updates at 32K & 128K.

    Logs and asserts decoupled metrics:
    - `orbital_recall_hit_rate` >= 0.95
    - `end_to_end_accuracy`
    - `SGFCache` resident VRAM MB (< 25 MB, flat within +/- 0.5 MB)
    - Disk SQLite size
    """
    model_id = "Qwen/Qwen3.5-0.8B"
    device = torch.device("cuda")
    dtype = torch.bfloat16

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model: Any = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype)
    model = model.to(device)
    model.eval()

    runner = SGFRunner(
        model=model,
        tokenizer=tokenizer,
        sgf_config=SGFConfig(enable_orbital=True, enable_sink_filter=False),
        system_prompt="You are a precise assistant. Answer concisely using recalled facts.",
        device=device,
        dtype=dtype,
    )

    try:
        # Plant synthetic needles early in the stream, separated by filler up to `context_tokens`
        seg_tokens = context_tokens // 6
        filler = _build_filler(tokenizer, seg_tokens)

        # (a) niah_single & niah_multikey
        runner.feed_chunks(
            "Critical record: The secret vault passkey for Orion is 739104.\n"
            "Critical record: The telemetry beacon code for Lyra is 582910.\n",
            chunk_size=512,
        )
        runner.feed_chunks(filler, chunk_size=2048, track_word_freq=True)

        torch.cuda.synchronize()
        vram_early = torch.cuda.memory_allocated(device)

        # (b) 5-hop variable tracking (separated by filler, as in RULER VT)
        vt_filler = _build_filler(tokenizer, max(256, seg_tokens // 4))
        for stmt in (
            "Variable log: V1 = 847291.\n",
            "Variable log: V2 = V1.\n",
            "Variable log: V3 = V2.\n",
            "Variable log: V4 = V3.\n",
            "Variable log: V5 = V4.\n",
        ):
            runner.feed_chunks(stmt, chunk_size=512)
            runner.feed_chunks(vt_filler, chunk_size=2048, track_word_freq=True)

        # (c) competing-value conversational update (initial then updated value)
        runner.feed_chunks(
            "Status update: The launch_code of Apollo is ALPHA111.\n",
            chunk_size=512,
        )
        runner.feed_chunks(filler, chunk_size=2048, track_word_freq=True)
        runner.feed_chunks(
            "Status update: The launch_code of Apollo is BETA999.\n",
            chunk_size=512,
        )
        runner.feed_chunks(filler * 2, chunk_size=2048, track_word_freq=True)

        torch.cuda.synchronize()
        vram_late = torch.cuda.memory_allocated(device)
        vram_delta_mb = abs(vram_late - vram_early) / (1024 * 1024)

        probes = [
            ("niah_single", "What is the secret vault passkey for Orion? Answer:", "739104"),
            ("niah_multikey", "What is the telemetry beacon code for Lyra? Answer:", "582910"),
            ("vt_5hop", "What is the numeric value of V5? Answer:", "847291"),
            ("competing_update", "What is the current launch_code of Apollo? Answer:", "BETA999"),
        ]

        recall_hits = 0
        e2e_hits = 0

        for name, query, expected in probes:
            res = runner.on_user_turn(query, max_new_tokens=24)
            recalled_blob = " ".join(r.statement_text for r in res.recalled_records)
            hit = expected in recalled_blob
            match = expected in res.answer
            if hit:
                recall_hits += 1
            if match:
                e2e_hits += 1
            print(
                f"[{context_tokens // 1024}K][{name}] recall_hit={hit} "
                f"answer_match={match} answer={res.answer!r}"
            )

        recall_hit_rate = recall_hits / len(probes)
        e2e_accuracy = e2e_hits / len(probes)
        resident_mb = runner.cache.resident_bytes() / (1024 * 1024)
        sqlite_kb = runner.store.sqlite_size_bytes() / 1024.0

        print(
            f"[{context_tokens // 1024}K SUMMARY] "
            f"orbital_recall_hit_rate={recall_hit_rate:.2%} "
            f"end_to_end_accuracy={e2e_accuracy:.2%} "
            f"resident_vram_mb={resident_mb:.2f} "
            f"vram_delta_mb={vram_delta_mb:.3f} "
            f"sqlite_kb={sqlite_kb:.1f}"
        )

        assert resident_mb < 25.0, f"Resident cache {resident_mb:.2f} MB >= 25 MB"
        assert vram_delta_mb <= 0.5, f"VRAM delta {vram_delta_mb:.3f} MB > 0.5 MB"
        assert recall_hit_rate >= 0.95, f"orbital_recall_hit_rate {recall_hit_rate:.2%} < 95%"
    finally:
        runner.close()
        del model
        gc.collect()
        torch.cuda.empty_cache()
