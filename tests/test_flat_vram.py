"""Gate 3 acceptance test: Qwen/Qwen3.5-0.8B 8K -> 128K streaming flat-VRAM & finite logits."""

from __future__ import annotations

import gc
from typing import Any

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from sgf.cache import SGFCache
from sgf.config import SGFConfig


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required for Gate 3")
def test_qwen35_flat_vram_streaming_128k() -> None:
    """Stream 128K tokens in 2,048-token chunks on Qwen/Qwen3.5-0.8B (orbital=False).

    Verifies:
    - Resident SGFCache bytes < 25 MB.
    - `torch.cuda.memory_allocated()` delta between 8K and 128K is within +/- 0.5 MB.
    - All logits remain finite across the entire 128K stream.
    - Greedy continuation produces coherent non-looping text.
    """
    model_id = "Qwen/Qwen3.5-0.8B"
    device = torch.device("cuda")
    dtype = torch.bfloat16

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model: Any = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype)
    model = model.to(device)
    model.eval()

    cfg = SGFConfig(enable_orbital=False, enable_sink_filter=False)
    cache = SGFCache(
        model_config=model.config,
        sgf_config=cfg,
        device=device,
        dtype=dtype,
        anchor_target=16,
    )
    cache.attach_to_model(model)

    # Confirm resident cache footprint < 25 MB
    resident_mb = cache.resident_bytes() / (1024 * 1024)
    assert resident_mb < 25.0, f"Resident cache {resident_mb:.2f} MB >= 25 MB"

    # Build a 2,048-token repeating prose chunk
    base_text = (
        "The observatory recorded steady atmospheric pressure across the northern ridge. "
        "Engineers inspected the optical mirrors and logged calibration offsets in the ledger. "
    )
    base_ids = tokenizer.encode(base_text, add_special_tokens=False)
    chunk_size = 2048
    repeats = (chunk_size // len(base_ids)) + 1
    chunk_ids = torch.tensor((base_ids * repeats)[:chunk_size], dtype=torch.long, device=device)
    chunk_input = chunk_ids.unsqueeze(0)  # [1, 2048]

    mem_at_8k: int | None = None
    mem_at_128k: int | None = None
    total_chunks = 64  # 64 * 2048 = 131,072 tokens (128K)

    with torch.inference_mode():
        for step in range(1, total_chunks + 1):
            cache.set_pending_token_ids(chunk_ids)
            out = model(input_ids=chunk_input, past_key_values=cache, use_cache=True)
            logits = out.logits
            assert torch.isfinite(logits).all(), f"Non-finite logits at chunk {step}"
            del out, logits

            tokens_seen = step * chunk_size
            if tokens_seen == 8192:
                torch.cuda.synchronize()
                mem_at_8k = torch.cuda.memory_allocated(device)
            elif tokens_seen == 131072:
                torch.cuda.synchronize()
                mem_at_128k = torch.cuda.memory_allocated(device)

        assert mem_at_8k is not None and mem_at_128k is not None
        delta_mb = abs(mem_at_128k - mem_at_8k) / (1024 * 1024)
        assert delta_mb <= 0.5, f"VRAM delta 8K->128K was {delta_mb:.3f} MB (> 0.5 MB)"

        # Greedy continuation (16 tokens) after 128K context
        prompt_ids = tokenizer.encode(
            " In summary, the engineers inspected", add_special_tokens=False
        )
        cur = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        generated: list[int] = []
        for _ in range(16):
            cache.set_pending_token_ids(cur[0])
            out = model(input_ids=cur, past_key_values=cache, use_cache=True)
            next_tok = int(out.logits[0, -1].argmax().item())
            assert torch.isfinite(out.logits[0, -1]).all()
            generated.append(next_tok)
            cur = torch.tensor([[next_tok]], dtype=torch.long, device=device)

    gen_text = tokenizer.decode(generated, skip_special_tokens=True)
    # Non-looping sanity check: at least 4 distinct tokens in 16-token continuation
    assert len(set(generated)) >= 4, f"Degenerate looping continuation: {gen_text!r}"

    cache.detach()
    del model, cache
    gc.collect()
    torch.cuda.empty_cache()
