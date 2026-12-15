"""1M+ Token Two-Tier SGF Long-Memory & 40-Turn Conversational Benchmark.

Executes two end-to-end memory suites on `Qwen/Qwen3.5-0.8B` (whose native
`max_position_embeddings` is `262,144`) using `SGFRunner` + `SGFCache`:

1. **Continuous `1,048,576`-Token (`1M`) Stream (`256K -> 512K -> 1M` checkpoints):**
   - Uses 65,536 distinct combinatorial natural-English sentences (non-repeating across 1M+
     tokens) with live continuous `fp32` prefill NLL surprisal gating.
   - Records an 8-point flat-VRAM & throughput curve from `16K` to `1,048,576` tokens (`4.0x`
     past Qwen3.5's 262K RoPE ceiling).
   - Evaluates isolated Orbital-OFF vs. Orbital-ON probes at `256K`, `512K`, and `1,048,576`
     tokens: multi-depth NIAH (`3%`, `50%`, `90%`), contested 5-hop variable tracking across
     `840,000` tokens (`V1..V5` vs. `W1..W5`), 4-stage superseding updates, and live exact
     `window` recall at `L = 1,048,576`.

2. **38-Turn Multi-Turn Conversational & SQLite Disk-Paged Memory (`~262K` cumulative tokens):**
    - `32` ingestion/discussion turns (`~8,192` tokens/turn) + 6 consecutive live `on_user_turn`
     query turns with a tight RAM LRU payload cap (`64 KB`) so early-turn facts are evicted
     from RAM to SQLite3 WAL and paged back on demand during Stage 1/2 KV rehydration.

Writes:
  - `benchmarks/long_memory_1m_log.md`
  - `benchmarks/long_memory_1m.json`

Run with:
    uv run python scripts/bench_long_memory_1m.py
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from transformers import AutoModelForCausalLM, AutoTokenizer

from sgf.config import SGFConfig, SGFHeuristicsConfig
from sgf.orbital_recall import filter_superseded_candidates
from sgf.runner import SGFRunner

_SYS_PROMPT = (
    "<|im_start|>system\n"
    "You are a precise assistant. Answer concisely using recalled facts.<|im_end|>\n"
)

# 16 x 16 x 16 x 16 = 65,536 distinct natural-English prose sentences (>1.34M unique tokens)
_DOMAINS = (
    "At the coastal meteorology station",
    "Inside the alpine seismic vault",
    "Along the northern estuary transect",
    "Within the botanical glasshouse",
    "Across the basalt plateau survey",
    "Near the tidal basin observatory",
    "Throughout the boreal canopy study",
    "Aboard the pelagic research vessel",
    "Beside the subarctic glacier camp",
    "Around the geothermal ridge outpost",
    "Under the desert skyward dome",
    "Within the limestone cavern laboratory",
    "Across the wetland watershed grid",
    "Inside the maritime acoustic buoy",
    "Along the canyon windward terrace",
    "Near the highland magnetometry hut",
)
_SUBJECTS = (
    "field technicians inspected the barometer housings",
    "archivists cataloged seasonal humidity charts",
    "surveyors aligned the optical leveling tripods",
    "analysts reviewed calm atmospheric waveforms",
    "engineers lubricated the anemometer bearings",
    "observers verified steady thermal gradients",
    "curators organized routine ledger summaries",
    "specialists recorded gentle prevailing breezes",
    "caretakers polished the brass compass gimbals",
    "researchers compared subtle barometric contours",
    "operators balanced the acoustic hydrophone cables",
    "attendants sealed the cedar specimen drawers",
    "naturalists sketched shifting cloud formations",
    "wardens checked the solar battery enclosures",
    "stewards tidied the instrument calibration bench",
    "chroniclers transcribed quiet morning observations",
)
_CONDITIONS = (
    "under clear skies along the valley",
    "while high cirrus drifted above the hills",
    "amid steady coastal air near the harbor",
    "as cool twilight settled across the moor",
    "during mild autumn weather on the slope",
    "beneath calm starlight over the basin",
    "while gentle mist lifted from the meadow",
    "amid tranquil barometric conditions outdoors",
    "as morning sunlight warmed the courtyard",
    "under crisp timberland air along the trail",
    "while soft currents moved past the jetty",
    "amid dry summer breezes across the plain",
    "as afternoon shadows lengthened by the wall",
    "under uniform cloud cover near the Sound",
    "while quiet tidewater lapped against the pier",
    "amid stable ambient humidity inside the hall",
)
_CLOSINGS = (
    "before the evening shift concluded.",
    "without noting any unusual fluctuations.",
    "following standard seasonal protocols.",
    "before archiving the weekly journal.",
    "and confirmed smooth mechanical motion.",
    "prior to locking the outer hatch.",
    "in accordance with routine maintenance.",
    "while preparing the next watch roster.",
    "and stored the clean charts on the shelf.",
    "before stepping back to the main cabin.",
    "with all analog dials resting at baseline.",
    "and noted ordinary background readings.",
    "prior to brewing tea in the messroom.",
    "while keeping the shelter doors latched.",
    "and signed the routine inspection card.",
    "before extinguishing the workbench lamp.",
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


def _wrap_chat(question: str) -> str:
    return f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


class _VariedProseGenerator:
    """Deterministic generator producing >65,000 non-repeating natural-English sentences."""

    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer
        self.cursor = 0

    def next_block(self, approx_tokens: int) -> str:
        # ~24 tokens per sentence on Qwen3.5 tokenizer
        n_sents = max(1, approx_tokens // 23)
        parts: list[str] = []
        base = self.cursor
        for k in range(n_sents):
            idx = base + k
            d = _DOMAINS[idx & 15]
            s = _SUBJECTS[((idx >> 4) * 3 + 1) & 15]
            c = _CONDITIONS[((idx >> 8) * 5 + 3) & 15]
            t = _CLOSINGS[((idx >> 12) * 7 + 2) & 15]
            parts.append(f"{d}, {s} {c} {t} ")
        self.cursor += n_sents
        return "".join(parts)


@dataclass
class _RunnerStateSnapshot:
    total_tokens: int
    recalled_len: int
    prev_last_logit: Tensor | None
    recent_context_text: str
    field_states: dict[int, dict[str, Any]]
    linear_states: dict[int, dict[str, Any]]


def _snapshot_runner_state(runner: SGFRunner) -> _RunnerStateSnapshot:
    """Snapshot `SGFCache` (global field layers + Gated DeltaNet states) in ~0.3 ms on GPU."""
    cache = runner.cache
    field_states: dict[int, dict[str, Any]] = {}
    for idx, ly in cache.field_layers.items():
        field_states[idx] = {
            "kappa": ly.kappa.clone(),
            "nu": ly.nu.clone(),
            "mass": ly.mass.clone(),
            "pos": ly.pos.clone(),
            "attn_ema": ly.attn_ema.clone(),
            "monopoly_steps": ly.monopoly_steps.clone(),
            "topic_id": ly.topic_id.clone(),
            "valid_mask": ly.valid_mask.clone(),
            "codebook": ly.codebook.clone(),
            "_codebook_tc": ly._codebook_tc.clone(),
            "_codebook_inv_norm": ly._codebook_inv_norm.clone(),
            "codebook_initialized": ly.codebook_initialized.clone(),
            "anchor_k": ly.anchor_k.clone(),
            "anchor_v": ly.anchor_v.clone(),
            "anchor_len": ly.anchor_len,
            "bridge_k": ly.bridge_k.clone(),
            "bridge_v": ly.bridge_v.clone(),
            "bridge_pos": ly.bridge_pos.clone(),
            "bridge_token_ids": ly.bridge_token_ids.clone(),
            "bridge_len": ly.bridge_len,
            "window_k": ly.window_k.clone(),
            "window_v": ly.window_v.clone(),
            "window_pos": ly.window_pos.clone(),
            "window_token_ids": ly.window_token_ids.clone(),
            "window_len": ly.window_len,
            "window_head": ly.window_head,
            "has_gist": ly.has_gist,
            "_max_active_wells": ly._max_active_wells,
            "gist_version": ly.gist_version,
            "tail_is_post_rope": ly.tail_is_post_rope,
            "total_tokens": ly.total_tokens,
            "_free_idx_buf": ly._free_idx_buf.clone(),
            "_free_idx_valid": ly._free_idx_valid,
        }

    linear_states: dict[int, dict[str, Any]] = {}
    for l_idx, layer_obj in enumerate(cache.layers):
        if l_idx in cache.field_layers:
            continue
        conv_d = {k: v.clone() for k, v in getattr(layer_obj, "conv_states", {}).items()}
        rec_d = {k: v.clone() for k, v in getattr(layer_obj, "recurrent_states", {}).items()}
        cum_lin = getattr(layer_obj, "cumulative_length_linear", None)
        linear_states[l_idx] = {
            "conv_states": conv_d,
            "recurrent_states": rec_d,
            "cumulative_length_linear": cum_lin.clone() if isinstance(cum_lin, Tensor) else cum_lin,
        }

    return _RunnerStateSnapshot(
        total_tokens=cache.total_tokens,
        recalled_len=cache.recalled_len,
        prev_last_logit=(
            runner._prev_last_logit.clone() if runner._prev_last_logit is not None else None
        ),
        recent_context_text=runner._recent_context_text,
        field_states=field_states,
        linear_states=linear_states,
    )


def _restore_runner_state(runner: SGFRunner, snap: _RunnerStateSnapshot) -> None:
    with torch.inference_mode():
        cache = runner.cache
        cache.clear_recalled_pool()
        cache.total_tokens = snap.total_tokens
        cache._last_q_probe.clear()
        cache._last_mask_row.clear()
        runner._prev_last_logit = (
            snap.prev_last_logit.clone() if snap.prev_last_logit is not None else None
        )
        runner._recent_context_text = snap.recent_context_text

        for idx, st in snap.field_states.items():
            ly = cache.field_layers[idx]
            for t_name in (
                "kappa",
                "nu",
                "mass",
                "pos",
                "attn_ema",
                "monopoly_steps",
                "topic_id",
                "valid_mask",
                "codebook",
                "_codebook_tc",
                "_codebook_inv_norm",
                "codebook_initialized",
                "anchor_k",
                "anchor_v",
                "bridge_k",
                "bridge_v",
                "bridge_pos",
                "bridge_token_ids",
                "window_k",
                "window_v",
                "window_pos",
                "window_token_ids",
                "_free_idx_buf",
            ):
                getattr(ly, t_name).copy_(st[t_name])
            for s_name in (
                "anchor_len",
                "bridge_len",
                "window_len",
                "window_head",
                "has_gist",
                "_max_active_wells",
                "gist_version",
                "tail_is_post_rope",
                "total_tokens",
                "_free_idx_valid",
            ):
                setattr(ly, s_name, st[s_name])

        for l_idx, lst in snap.linear_states.items():
            layer_obj: Any = cache.layers[l_idx]
            for k, v in lst["conv_states"].items():
                layer_obj.conv_states[k].copy_(v)
            for k, v in lst["recurrent_states"].items():
                layer_obj.recurrent_states[k].copy_(v)
            cum_lin = lst["cumulative_length_linear"]
            if isinstance(cum_lin, Tensor):
                layer_obj.cumulative_length_linear.copy_(cum_lin)


def _evaluate_probe_isolated(
    runner: SGFRunner,
    snap: _RunnerStateSnapshot,
    probe_name: str,
    question: str,
    expected: str,
    planted_pos: int,
    use_orbital: bool,
) -> dict[str, Any]:
    """Evaluate `(question, expected)` from `snap` without mutating the ongoing stream."""
    _restore_runner_state(runner, snap)
    query_wrapped = _wrap_chat(question)
    t0 = time.perf_counter()

    recalled_texts: list[str] = []
    if use_orbital:
        first_layer = next(iter(runner.cache.field_layers.values()))
        live_window_floor = max(0, runner.cache.total_tokens - first_layer.window_len)
        candidates = filter_superseded_candidates(
            runner.recall.select_stage1(
                query_text=question,
                store=runner.store,
                live_window_floor=live_window_floor,
            )
        )
        rehydrated_kv, recalled_recs = runner.recall.rehydrate_and_rerank(
            model=runner.model,
            tokenizer=runner.tokenizer,
            cache=runner.cache,
            anchor_ids=runner.anchor_ids,
            query_text=question,
            candidates=candidates,
        )
        runner.cache.set_recalled_pool(rehydrated_kv)
        recalled_texts = [r.statement_text for r in recalled_recs]

    runner.feed_chunks(query_wrapped, chunk_size=512, ingest_to_store=False)
    answer = runner.generate(max_new_tokens=24, temperature=0.0)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    recalled_len = runner.cache.recalled_len
    recall_hit = any(expected in t for t in recalled_texts)
    answer_match = expected in answer
    distance_tok = max(0, snap.total_tokens - planted_pos)

    _restore_runner_state(runner, snap)
    return {
        "probe": probe_name,
        "stream_tokens": snap.total_tokens,
        "planted_pos": planted_pos,
        "distance_tokens": distance_tok,
        "orbital": use_orbital,
        "recalled_records": len(recalled_texts),
        "recalled_kv_tokens": recalled_len,
        "recall_hit": recall_hit,
        "expected": expected,
        "answer": answer.strip(),
        "answer_match": answer_match,
        "query_latency_ms": round(dt_ms, 1),
    }


def _stream_filler_until(
    runner: SGFRunner,
    prose: _VariedProseGenerator,
    target_tokens: int,
    checkpoints: list[int],
    vram_curve: list[dict[str, Any]],
    t_stream_start: float,
    vram_at_16k_ref: list[float | None],
) -> None:
    """Advance `runner` with varied non-repeating prose up to `target_tokens`, logging curve."""
    while runner.cache.total_tokens < target_tokens:
        # Step toward the next unlogged checkpoint or target_tokens
        next_goal = target_tokens
        for cp in checkpoints:
            if runner.cache.total_tokens < cp < next_goal:
                next_goal = cp
                break
        rem = next_goal - runner.cache.total_tokens
        step_tok = min(rem, 16_384)
        block_text = prose.next_block(step_tok + 64)
        ids = runner.tokenizer.encode(block_text, add_special_tokens=False)[:rem]
        trimmed_text = runner.tokenizer.decode(ids, skip_special_tokens=True)
        runner.feed_chunks(
            trimmed_text, chunk_size=2048, ingest_to_store=True, track_word_freq=True
        )

        while checkpoints and runner.cache.total_tokens >= checkpoints[0]:
            cp_hit = checkpoints.pop(0)
            torch.cuda.synchronize()
            alloc_mb = torch.cuda.memory_allocated("cuda") / (1024 * 1024)
            peak_mb = torch.cuda.max_memory_allocated("cuda") / (1024 * 1024)
            res_mb = runner.cache.resident_bytes() / (1024 * 1024)
            if vram_at_16k_ref[0] is None:
                vram_at_16k_ref[0] = alloc_mb
            base_vram = vram_at_16k_ref[0]
            assert base_vram is not None
            drift_mb = alloc_mb - base_vram
            elapsed = time.perf_counter() - t_stream_start
            tps = runner.cache.total_tokens / max(elapsed, 1e-6)
            row = {
                "checkpoint_label": f"{cp_hit // 1024}K",
                "true_tokens": runner.cache.total_tokens,
                "frame_q_pos": runner.cache.get_seq_length(),
                "sgf_resident_mb": round(res_mb, 2),
                "gpu_alloc_mb": round(alloc_mb, 2),
                "vram_drift_vs_16k_mb": round(drift_mb, 3),
                "gpu_peak_mb": round(peak_mb, 1),
                "orbital_records": len(runner.store.meta),
                "ram_lru_kb": round(runner.store.ram_lru_bytes() / 1024.0, 1),
                "sqlite_kb": round(runner.store.sqlite_size_bytes() / 1024.0, 1),
                "host_rss_mb": round(_host_rss_mb(), 1),
                "elapsed_s": round(elapsed, 1),
                "stream_tok_s": round(tps, 0),
            }
            vram_curve.append(row)
            print(
                f"  [Curve {row['checkpoint_label']:>5s}] L={row['true_tokens']:>9,d} "
                f"| frame_pos={row['frame_q_pos']:4d} | SGF={res_mb:.2f}MB "
                f"| alloc={alloc_mb:.2f}MB (drift={drift_mb:+.3f}MB) "
                f"| records={row['orbital_records']:4d} | sqlite={row['sqlite_kb']:.1f}KB "
                f"| {tps:,.0f} tok/s",
                flush=True,
            )


def run_1m_continuous_suite(
    model: Any,
    tokenizer: Any,
    target_1m: int = 1_048_576,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Run the continuous `0 -> 256K -> 512K -> 1,048,576`-token memory & flat-VRAM suite."""
    print(f"\n=== Suite 1: Continuous {target_1m:,}-Token Two-Tier SGF Sweep ===", flush=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    runner = SGFRunner(
        model=model,
        tokenizer=tokenizer,
        sgf_config=SGFConfig(enable_orbital=True, enable_sink_filter=True),
        system_prompt=_SYS_PROMPT,
        device="cuda",
        dtype=torch.bfloat16,
    )
    prose = _VariedProseGenerator(tokenizer)
    checkpoints = [
        16_384,
        65_536,
        131_072,
        262_144,
        393_216,
        524_288,
        786_432,
        target_1m,
    ]
    vram_curve: list[dict[str, Any]] = []
    probe_rows: list[dict[str, Any]] = []
    vram_16k_ref: list[float | None] = [None]
    planted_pos: dict[str, int] = {}

    def _plant(tag: str, text: str) -> None:
        planted_pos[tag] = runner.cache.total_tokens
        runner.feed_chunks(text, chunk_size=512, ingest_to_store=True, track_word_freq=True)

    t_start = time.perf_counter()
    try:
        # --- Plant early needles & hop-1 seeds across 25K .. 70K ---
        _stream_filler_until(runner, prose, 25_000, checkpoints, vram_curve, t_start, vram_16k_ref)
        _plant(
            "256K_niah_early",
            "Critical archive: The deep_space cipher for Hyperion is 914827.\n",
        )

        _stream_filler_until(runner, prose, 32_000, checkpoints, vram_curve, t_start, vram_16k_ref)
        _plant(
            "1M_niah_depth_3pct",
            "Critical archive: The cryogenic_vault key for Titan is 638205.\n",
        )

        _stream_filler_until(runner, prose, 40_000, checkpoints, vram_curve, t_start, vram_16k_ref)
        _plant(
            "512K_niah_early",
            "Critical archive: The lunar_beacon code for Enceladus is 382759.\n",
        )

        _stream_filler_until(runner, prose, 48_000, checkpoints, vram_curve, t_start, vram_16k_ref)
        _plant("vt_hop1", "Variable log: V1 = 847291.\n")
        _stream_filler_until(runner, prose, 53_000, checkpoints, vram_curve, t_start, vram_16k_ref)
        _plant("wt_hop1", "Variable log: W1 = 319042.\n")

        _stream_filler_until(runner, prose, 60_000, checkpoints, vram_curve, t_start, vram_16k_ref)
        _plant(
            "vanguard_u1",
            "Status update: The master_cipher of Vanguard is ALPHA101.\n",
        )

        _stream_filler_until(runner, prose, 70_000, checkpoints, vram_curve, t_start, vram_16k_ref)
        _plant(
            "poseidon_u1",
            "Status update: The reactor_code of Poseidon is OMEGA111.\n",
        )

        # --- Advance toward 256K (262,144): Vanguard update #2 at 190K, VT hop #2 at 230K ---
        _stream_filler_until(runner, prose, 190_000, checkpoints, vram_curve, t_start, vram_16k_ref)
        _plant(
            "vanguard_u2",
            "Status update: The master_cipher of Vanguard is BETA202.\n",
        )

        _stream_filler_until(runner, prose, 225_000, checkpoints, vram_curve, t_start, vram_16k_ref)
        _plant("vt_hop2", "Variable log: V2 = V1.\n")
        _stream_filler_until(runner, prose, 235_000, checkpoints, vram_curve, t_start, vram_16k_ref)
        _plant("wt_hop2", "Variable log: W2 = W1.\n")

        _stream_filler_until(runner, prose, 262_144, checkpoints, vram_curve, t_start, vram_16k_ref)

        # === Milestone 1: 256K (262,144 tokens == 1.0x Qwen3.5 native limit) ===
        snap_256k = _snapshot_runner_state(runner)
        for p_name, q, exp, p_pos in [
            (
                "256K_niah_early (~237K ago)",
                "What is the deep_space cipher for Hyperion?",
                "914827",
                planted_pos["256K_niah_early"],
            ),
            (
                "256K_competing_2x (ALPHA101->BETA202)",
                "What is the current master_cipher of Vanguard?",
                "BETA202",
                planted_pos["vanguard_u2"],
            ),
        ]:
            for orb in (False, True):
                res = _evaluate_probe_isolated(runner, snap_256k, p_name, q, exp, p_pos, orb)
                probe_rows.append(res)
                tag = "ON " if orb else "OFF"
                print(
                    f"  [256K][Orbital {tag}] {p_name}: hit={res['recall_hit']} "
                    f"match={res['answer_match']} ans={res['answer']!r}",
                    flush=True,
                )
        del snap_256k

        # --- Advance toward 512K (524,288 == 2.0x Qwen3.5 native limit) ---
        _stream_filler_until(runner, prose, 350_000, checkpoints, vram_curve, t_start, vram_16k_ref)
        _plant(
            "poseidon_u2",
            "Status update: The reactor_code of Poseidon is SIGMA222.\n",
        )

        _stream_filler_until(runner, prose, 410_000, checkpoints, vram_curve, t_start, vram_16k_ref)
        _plant(
            "vanguard_u3",
            "Status update: The master_cipher of Vanguard is GAMMA303.\n",
        )

        _stream_filler_until(runner, prose, 435_000, checkpoints, vram_curve, t_start, vram_16k_ref)
        _plant("vt_hop3", "Variable log: V3 = V2.\n")
        _stream_filler_until(runner, prose, 445_000, checkpoints, vram_curve, t_start, vram_16k_ref)
        _plant("wt_hop3", "Variable log: W3 = W2.\n")

        _stream_filler_until(runner, prose, 520_000, checkpoints, vram_curve, t_start, vram_16k_ref)
        _plant(
            "1M_niah_depth_50pct",
            "Critical archive: The orbital transponder code for Callisto is 471936.\n",
        )

        _stream_filler_until(runner, prose, 524_288, checkpoints, vram_curve, t_start, vram_16k_ref)

        # === Milestone 2: 512K (524,288 tokens == 2.0x Qwen3.5 native limit) ===
        snap_512k = _snapshot_runner_state(runner)
        for p_name, q, exp, p_pos in [
            (
                "512K_niah_early (~484K ago)",
                "What is the lunar_beacon code for Enceladus?",
                "382759",
                planted_pos["512K_niah_early"],
            ),
            (
                "512K_competing_3x (->GAMMA303)",
                "What is the current master_cipher of Vanguard?",
                "GAMMA303",
                planted_pos["vanguard_u3"],
            ),
        ]:
            for orb in (False, True):
                res = _evaluate_probe_isolated(runner, snap_512k, p_name, q, exp, p_pos, orb)
                probe_rows.append(res)
                tag = "ON " if orb else "OFF"
                print(
                    f"  [512K][Orbital {tag}] {p_name}: hit={res['recall_hit']} "
                    f"match={res['answer_match']} ans={res['answer']!r}",
                    flush=True,
                )
        del snap_512k

        # --- Advance toward 1M (1,048,576 == 4.0x Qwen3.5 native limit) ---
        _stream_filler_until(runner, prose, 640_000, checkpoints, vram_curve, t_start, vram_16k_ref)
        _plant(
            "poseidon_u3",
            "Status update: The reactor_code of Poseidon is DELTA333.\n",
        )

        _stream_filler_until(runner, prose, 675_000, checkpoints, vram_curve, t_start, vram_16k_ref)
        _plant("vt_hop4", "Variable log: V4 = V3.\n")
        _stream_filler_until(runner, prose, 685_000, checkpoints, vram_curve, t_start, vram_16k_ref)
        _plant("wt_hop4", "Variable log: W4 = W3.\n")

        _stream_filler_until(runner, prose, 885_000, checkpoints, vram_curve, t_start, vram_16k_ref)
        _plant("vt_hop5", "Variable log: V5 = V4.\n")
        _stream_filler_until(runner, prose, 895_000, checkpoints, vram_curve, t_start, vram_16k_ref)
        _plant("wt_hop5", "Variable log: W5 = W4.\n")

        _stream_filler_until(runner, prose, 920_000, checkpoints, vram_curve, t_start, vram_16k_ref)
        _plant(
            "poseidon_u4",
            "Status update: The reactor_code of Poseidon is KAPPA999.\n",
        )

        _stream_filler_until(runner, prose, 940_000, checkpoints, vram_curve, t_start, vram_16k_ref)
        _plant(
            "1M_niah_depth_90pct",
            "Critical archive: The docking override key for Ganymede is 825419.\n",
        )

        # Leave ~180 tokens at the very end so the live-window probe sits inside `window` (W=384)
        _stream_filler_until(
            runner, prose, target_1m - 180, checkpoints, vram_curve, t_start, vram_16k_ref
        )
        _plant(
            "1M_live_window_exact",
            "Immediate telemetry: The bridge barometer code for Zenith is 559012.\n",
        )
        _stream_filler_until(
            runner, prose, target_1m, checkpoints, vram_curve, t_start, vram_16k_ref
        )

        # Write EOF word-frequency summary record across the 1M-token corpus
        eof_rec = runner.store.write_eof_frequency_summary(
            true_token_pos=runner.cache.total_tokens,
            turn_id=1,
            tokenizer=tokenizer,
        )

        # === Milestone 3: 1M (1,048,576 tokens == 4.0x Qwen3.5 native limit) ===
        snap_1m = _snapshot_runner_state(runner)
        for p_name, q, exp, p_pos in [
            (
                "1M_niah_depth_3pct (~1.02M ago)",
                "What is the cryogenic_vault key for Titan?",
                "638205",
                planted_pos["1M_niah_depth_3pct"],
            ),
            (
                "1M_niah_depth_50pct (~528K ago)",
                "What is the orbital transponder code for Callisto?",
                "471936",
                planted_pos["1M_niah_depth_50pct"],
            ),
            (
                "1M_niah_depth_90pct (~108K ago)",
                "What is the docking override key for Ganymede?",
                "825419",
                planted_pos["1M_niah_depth_90pct"],
            ),
            (
                "1M_vt_5hop_V5 (840K span, contested)",
                "What is the numeric value of V5?",
                "847291",
                planted_pos["vt_hop1"],
            ),
            (
                "1M_vt_5hop_W5 (840K span, contested)",
                "What is the numeric value of W5?",
                "319042",
                planted_pos["wt_hop1"],
            ),
            (
                "1M_competing_4x (OMEGA->...->KAPPA999)",
                "What is the current reactor_code of Poseidon?",
                "KAPPA999",
                planted_pos["poseidon_u4"],
            ),
            (
                "1M_live_window_exact (~180 tok ago)",
                "What is the bridge barometer code for Zenith?",
                "559012",
                planted_pos["1M_live_window_exact"],
            ),
        ]:
            for orb in (False, True):
                res = _evaluate_probe_isolated(runner, snap_1m, p_name, q, exp, p_pos, orb)
                probe_rows.append(res)
                tag = "ON " if orb else "OFF"
                print(
                    f"  [1M  ][Orbital {tag}] {p_name}: hit={res['recall_hit']} "
                    f"match={res['answer_match']} ans={res['answer']!r}",
                    flush=True,
                )

        summary_1m = {
            "final_tokens": runner.cache.total_tokens,
            "native_max_position_embeddings": 262_144,
            "extension_factor_over_native": round(runner.cache.total_tokens / 262_144.0, 2),
            "sgf_resident_mb": round(runner.cache.resident_bytes() / (1024 * 1024), 2),
            "max_abs_vram_drift_mb": round(
                max(abs(r["vram_drift_vs_16k_mb"]) for r in vram_curve), 3
            ),
            "total_orbital_records": len(runner.store.meta),
            "sqlite_kb": round(runner.store.sqlite_size_bytes() / 1024.0, 1),
            "eof_summary_written": eof_rec is not None,
        }
        return vram_curve, probe_rows, summary_1m
    finally:
        runner.close()


def run_multiturn_conversational_suite(
    model: Any,
    tokenizer: Any,
    num_context_turns: int = 32,
    tokens_per_turn: int = 8_192,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run a 38-turn (`~262K`-token) multi-turn conversation with SQLite WAL disk paging."""
    print(
        f"\n=== Suite 2: {num_context_turns + 6}-Turn Conversational & Disk-Paged Orbital Suite "
        f"(~{num_context_turns * tokens_per_turn // 1024}K tokens) ===",
        flush=True,
    )
    torch.cuda.empty_cache()

    # Set a 64 KB RAM LRU payload cap so older conversational turns page out to SQLite WAL
    h_cfg = SGFHeuristicsConfig(ram_index_budget_bytes=65_536)
    sgf_cfg = SGFConfig(enable_orbital=True, enable_sink_filter=True, heuristics=h_cfg)
    runner = SGFRunner(
        model=model,
        tokenizer=tokenizer,
        sgf_config=sgf_cfg,
        system_prompt=_SYS_PROMPT,
        device="cuda",
        dtype=torch.bfloat16,
    )
    prose = _VariedProseGenerator(tokenizer)
    prose.cursor = 40_000  # disjoint varied sentences from Suite 1

    # Turn-specific facts, 4-stage superseding updates, and cross-turn 5-hop chain
    turn_injections: dict[int, str] = {
        1: "Project memo: The database_port for Chronos is 54329.\n",
        2: "Dependency spec: K1 = 763195.\n",
        3: "Release log: The deployment_tag of Helios is REL100.\n",
        4: "Project memo: The archive_bucket for Meridians is GLACIER77.\n",
        5: "Roster log: The oncall_lead of Atlas is MORGAN.\n",
        7: "Project memo: The emergency_pin for Borealis is 409182.\n",
        8: "Dependency spec: K2 = K1.\n",
        12: "Release log: The deployment_tag of Helios is REL200.\n",
        15: "Dependency spec: K3 = K2.\n",
        17: "Roster log: The oncall_lead of Atlas is RILEY.\n",
        21: "Release log: The deployment_tag of Helios is REL300.\n",
        22: "Dependency spec: K4 = K3.\n",
        28: "Roster log: The oncall_lead of Atlas is JORDAN.\n",
        29: "Dependency spec: K5 = K4.\n",
        30: "Release log: The deployment_tag of Helios is REL404.\n",
    }

    t0 = time.perf_counter()
    try:
        for turn_idx in range(1, num_context_turns + 1):
            runner._turn_id = turn_idx
            fact = turn_injections.get(turn_idx, "")
            filler_body = prose.next_block(tokens_per_turn)
            turn_msg = (
                f"<|im_start|>user\nturn {turn_idx} log.\n{fact}{filler_body}<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n\n</think>\n\nAcknowledged.<|im_end|>\n"
            )
            ids = tokenizer.encode(turn_msg, add_special_tokens=False)[:tokens_per_turn]
            trimmed_turn = tokenizer.decode(ids, skip_special_tokens=True)
            runner.feed_chunks(trimmed_turn, chunk_size=2048, ingest_to_store=True)
            runner.store.page_lru_to_disk()

        ingest_dt = time.perf_counter() - t0
        print(
            f"  Completed {num_context_turns} discussion turns: "
            f"{runner.cache.total_tokens:,} tokens in {ingest_dt:.1f}s "
            f"({runner.cache.total_tokens / max(ingest_dt, 1e-6):,.0f} tok/s), "
            f"records={len(runner.store.meta)}, in_ram_lru={len(runner.store._lru)}, "
            f"sqlite={runner.store.sqlite_size_bytes() / 1024:.1f}KB",
            flush=True,
        )

        # Snapshot which record_ids are currently evicted to SQLite disk BEFORE query turns run
        in_ram_before_queries = set(runner.store._lru.keys())

        queries = [
            (
                "Turn-1 fact (~254K tok / 32 turns ago)",
                "What is the database_port for Chronos?",
                "54329",
                1,
            ),
            (
                "Turn-4 fact (~229K tok / 29 turns ago)",
                "What is the archive_bucket for Meridians?",
                "GLACIER77",
                4,
            ),
            (
                "Turn-7 fact (~205K tok / 26 turns ago)",
                "What is the emergency_pin for Borealis?",
                "409182",
                7,
            ),
            (
                "Cross-turn 5-hop K5 (Turns 2->8->15->22->29)",
                "What is the numeric value of K5?",
                "763195",
                2,
            ),
            (
                "4-stage update Helios (Turns 3->12->21->30)",
                "What is the current deployment_tag of Helios?",
                "REL404",
                30,
            ),
            (
                "3-stage update Atlas (Turns 5->17->28)",
                "Who is the current oncall_lead of Atlas?",
                "JORDAN",
                28,
            ),
        ]

        turn_rows: list[dict[str, Any]] = []
        for offset, (label, q_text, expected, source_turn) in enumerate(queries, start=1):
            q_turn_num = num_context_turns + offset
            t_q0 = time.perf_counter()
            # Execute a real, mutating conversational turn via `runner.on_user_turn`
            res = runner.on_user_turn(_wrap_chat(q_text), max_new_tokens=24, temperature=0.0)
            # Close the assistant turn cleanly in the transcript
            runner.feed_chunks("<|im_end|>\n", chunk_size=64, ingest_to_store=False)
            dt_ms = (time.perf_counter() - t_q0) * 1000.0

            paged_from_sqlite = any(
                (r.record_id not in in_ram_before_queries) and (expected in r.statement_text)
                for r in res.recalled_records
            )
            hit = any(expected in r.statement_text for r in res.recalled_records)
            match = expected in res.answer

            row = {
                "query_turn": q_turn_num,
                "source_turn": source_turn,
                "probe": label,
                "cumulative_tokens": res.total_tokens,
                "paged_from_sqlite": paged_from_sqlite,
                "recalled_records": len(res.recalled_records),
                "recall_hit": hit,
                "expected": expected,
                "answer": res.answer.strip(),
                "answer_match": match,
                "resident_vram_mb": round(res.resident_vram_mb, 2),
                "sqlite_kb": round(res.sqlite_size_bytes / 1024.0, 1),
                "latency_ms": round(dt_ms, 1),
            }
            turn_rows.append(row)
            print(
                f"  [Turn {q_turn_num:2d}] {label}: disk_paged={paged_from_sqlite} "
                f"hit={hit} match={match} ans={row['answer']!r}",
                flush=True,
            )

        mt_summary = {
            "total_turns": num_context_turns + len(queries),
            "final_cumulative_tokens": runner.cache.total_tokens,
            "total_orbital_records": len(runner.store.meta),
            "ram_lru_cap_bytes": h_cfg.ram_index_budget_bytes,
            "ram_lru_final_bytes": runner.store.ram_lru_bytes(),
            "sqlite_kb": round(runner.store.sqlite_size_bytes() / 1024.0, 1),
            "sgf_resident_mb": round(runner.cache.resident_bytes() / (1024 * 1024), 2),
            "recall_hits": sum(1 for r in turn_rows if r["recall_hit"]),
            "answer_matches": sum(1 for r in turn_rows if r["answer_match"]),
            "total_queries": len(turn_rows),
        }
        return turn_rows, mt_summary
    finally:
        runner.close()


def _write_reports(
    vram_curve: list[dict[str, Any]],
    probe_rows: list[dict[str, Any]],
    summary_1m: dict[str, Any],
    turn_rows: list[dict[str, Any]],
    mt_summary: dict[str, Any],
) -> None:
    ts = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    rev = _git_rev()
    out_dir = Path("benchmarks")
    out_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "timestamp_utc": ts,
        "git_commit": rev,
        "model": "Qwen/Qwen3.5-0.8B",
        "suite1_1m_summary": summary_1m,
        "suite1_vram_curve": vram_curve,
        "suite1_probes": probe_rows,
        "suite2_multiturn_summary": mt_summary,
        "suite2_multiturn_probes": turn_rows,
    }
    json_path = out_dir / "long_memory_1m.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    orb_on_rows = [r for r in probe_rows if r["orbital"]]
    orb_off_rows = [r for r in probe_rows if not r["orbital"]]
    on_hits = sum(1 for r in orb_on_rows if r["answer_match"])
    off_hits = sum(1 for r in orb_off_rows if r["answer_match"])

    md = [
        "# 1M+ Token Two-Tier SGF Long-Memory & 38-Turn Conversational Benchmark Log",
        "",
        f"- **Timestamp:** {ts}",
        f"- **Git commit:** `{rev}`",
        "- **Hardware & Model:** NVIDIA RTX 4090 (`24 GB`), `Qwen/Qwen3.5-0.8B` (`bfloat16`, "
        "native `max_position_embeddings = 262,144`)",
        "- **Runner:** `SGFRunner` + `SGFCache` (continuous `fp32` prefill NLL surprisal gate, "
        "SQLite3 WAL Orbital Store, shared-weight pre-RoPE KV rehydration from `pos = 0`, "
        "zero prompt injection)",
        "- **Corpus:** `65,536` distinct combinatorial natural-English sentences (non-repeating "
        f"across `{summary_1m['final_tokens']:,}` tokens — "
        f"**`{summary_1m['extension_factor_over_native']}x`** past `Qwen3.5-0.8B`'s `262,144` "
        "native position limit)",
        "",
        "## 1. Flat-VRAM & Streaming Throughput Curve (`16K` → `1,048,576` Tokens)",
        "",
        "| Checkpoint | True Tokens (`L`) | Bounded RoPE `q_pos` | `SGFCache` Resident (MB) "
        "| PyTorch Alloc (MB) | Drift vs `16K` (MB) | PyTorch Peak (MB) | Admitted Records "
        "| SQLite WAL (KB) | Stream `tok/s` |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for c in vram_curve:
        md.append(
            f"| **{c['checkpoint_label']}** | `{c['true_tokens']:,}` | `{c['frame_q_pos']}` "
            f"| `{c['sgf_resident_mb']:.2f}` | `{c['gpu_alloc_mb']:.2f}` "
            f"| `{c['vram_drift_vs_16k_mb']:+.3f}` | `{c['gpu_peak_mb']:,.1f}` "
            f"| `{c['orbital_records']}` | `{c['sqlite_kb']:,.1f}` | `{c['stream_tok_s']:,.0f}` |"
        )

    md.extend(
        [
            "",
            "## 2. Milestone Recall Probes (`256K` → `512K` → `1,048,576` Tokens: "
            f"Orbital OFF `{off_hits}/{len(orb_off_rows)}` vs. "
            f"Orbital ON `{on_hits}/{len(orb_on_rows)}`)",
            "",
            "| Probe | Stream `L` | Distance Ago | Orbital | Recalled KV Tok | Recall Hit "
            "| Expected | Model Output | Result | Latency |",
            "| :--- | ---: | ---: | :---: | ---: | :---: | :--- | :--- | :---: | ---: |",
        ]
    )
    for p in probe_rows:
        orb_s = "**ON**" if p["orbital"] else "OFF"
        res_s = "**PASS**" if p["answer_match"] else "MISS"
        ans_clean = p["answer"].replace("|", "\\|").replace("\n", " ")[:44]
        md.append(
            f"| `{p['probe']}` | `{p['stream_tokens']:,}` | `{p['distance_tokens']:,}` "
            f"| {orb_s} | `{p['recalled_kv_tokens']}` | `{p['recall_hit']}` "
            f"| `{p['expected']}` | `{ans_clean}` | {res_s} | {p['query_latency_ms']:.1f} ms |"
        )

    md.extend(
        [
            "",
            f"## 3. Multi-Turn Conversational & SQLite Disk-Paged Memory "
            f"(`{mt_summary['total_turns']}` Turns, "
            f"`{mt_summary['final_cumulative_tokens']:,}` Cumulative Tokens, "
            f"`{mt_summary['answer_matches']}/{mt_summary['total_queries']}` Exact)",
            "",
            f"- **RAM LRU Payload Budget:** `{mt_summary['ram_lru_cap_bytes']:,}` bytes "
            f"(final resident LRU: `{mt_summary['ram_lru_final_bytes']:,}` bytes; "
            f"`{mt_summary['total_orbital_records']}` total records persisted across "
            f"`{mt_summary['sqlite_kb']:.1f} KB` SQLite WAL; `SGFCache` resident VRAM: "
            f"`{mt_summary['sgf_resident_mb']:.2f} MB`)",
            "",
            "| Query Turn | Source Turn | Probe | Cumulative Tokens | Paged from SQLite "
            "| Recall Hit | Expected | Model Output | Result | Latency |",
            "| ---: | ---: | :--- | ---: | :---: | :---: | :--- | :--- | :---: | ---: |",
        ]
    )
    for tr in turn_rows:
        res_s = "**PASS**" if tr["answer_match"] else "MISS"
        ans_clean = tr["answer"].replace("|", "\\|").replace("\n", " ")[:44]
        md.append(
            f"| `{tr['query_turn']}` | `{tr['source_turn']}` | {tr['probe']} "
            f"| `{tr['cumulative_tokens']:,}` | `{tr['paged_from_sqlite']}` "
            f"| `{tr['recall_hit']}` | `{tr['expected']}` | `{ans_clean}` "
            f"| {res_s} | {tr['latency_ms']:.1f} ms |"
        )

    md_path = out_dir / "long_memory_1m_log.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nWrote {md_path} and {json_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 1M+ token & multi-turn SGF memory suite.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target-tokens", type=int, default=1_048_576)
    parser.add_argument("--multiturn-turns", type=int, default=32)
    parser.add_argument("--multiturn-tok-per-turn", type=int, default=8_192)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    model_id = "Qwen/Qwen3.5-0.8B"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model: Any = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
    model = model.to("cuda")
    model.eval()

    try:
        vram_curve, probe_rows, summary_1m = run_1m_continuous_suite(
            model=model,
            tokenizer=tokenizer,
            target_1m=args.target_tokens,
        )
        turn_rows, mt_summary = run_multiturn_conversational_suite(
            model=model,
            tokenizer=tokenizer,
            num_context_turns=args.multiturn_turns,
            tokens_per_turn=args.multiturn_tok_per_turn,
        )
        _write_reports(vram_curve, probe_rows, summary_1m, turn_rows, mt_summary)
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
