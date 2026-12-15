"""128K Head-to-Head Baselines, Gist Ablations, Paraphrased Queries & Real-Text Perplexity.

Directly tests whether SGF's gist wells contribute beyond Anchor+Window and compares
Full SGF against Stock 128K Full Attention, Window+Orbital (enable_gist=False), and
Plain Prompt RAG (pasting Stage-1 retrieved sentences into the query prompt):

Suite A (128K Recall & Paraphrased Query Ablation, Qwen/Qwen3.5-0.8B):
  - 5 exact-phrasing probes + 5 paraphrased / low-lexical-overlap probes at L = 131,072
  - 6 configurations:
      1. stock_full_attn      (native 128K DynamicCache ceiling)
      2. sgf_full             (Anchor + Gist + Bridge + Window + Orbital KV rehydration)
      3. window_plus_orbital  (enable_gist=False, Orbital KV rehydration)
      4. plain_prompt_rag     (enable_gist=False, Stage-1 text pasted into prompt)
      5. sgf_orbital_off      (Anchor + Gist + Bridge + Window, Orbital OFF)
      6. window_only          (Anchor + Bridge + Window, Gist OFF, Orbital OFF)

Suite B (Real Long-Context Language Modeling Perplexity, Orbital OFF):
  - B1: Real Python source code (src/sgf/*.py, 32,768 tokens)
  - B2: Real technical prose (SPEC.md + HILLCLIMB.md + README.md, non-repeating)
  - Compares Stock Full Attention vs. Full SGF (Gist ON) vs. Anchor+Window (Gist OFF)
    across token-position buckets (0-4K, 4K-8K, 8K-16K, 16K-32K).

Writes:
  - benchmarks/ablations_128k_log.md
  - benchmarks/ablations_128k.json
"""

from __future__ import annotations

import gc
import json
import math
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from sgf.cache import SGFCache
from sgf.config import SGFConfig
from sgf.orbital_recall import filter_superseded_candidates
from sgf.runner import SGFRunner, _build_default_sink_lut

MODEL_ID = "Qwen/Qwen3.5-0.8B"
DOC_TOKENS = 131_072
CHUNK_SIZE = 2048
MAX_NEW_TOKENS = 48

_ADJECTIVES = (
    "amber",
    "coastal",
    "granite",
    "hollow",
    "iron",
    "linen",
    "mossy",
    "northern",
    "ochre",
    "pewter",
    "quartz",
    "russet",
    "saffron",
    "tidal",
    "umber",
    "velvet",
)
_TOPICS = (
    "hydrology ledger",
    "orchard survey",
    "kiln logbook",
    "quarry register",
    "textile manifest",
    "cartography sheet",
    "botanical index",
    "glassworks note",
    "apiary bulletin",
    "foundry docket",
    "forestry memo",
    "observatory record",
)
_LOCATIONS = (
    "Bergen",
    "Lubeck",
    "Ghent",
    "Turku",
    "Dundee",
    "Aarhus",
    "Gdansk",
    "Riga",
    "Sligo",
    "Vigo",
    "Brest",
    "Setubal",
)
_ACTIONS = (
    "recorded steady barometric drift across the western ridge",
    "cataloged seasonal timber shipments along the lower canal",
    "verified stoneware glaze ratios after the autumn firing",
    "archived tide-table corrections from the outer breakwater",
    "measured mineral turbidity beneath the limestone footbridge",
    "logged wool-dye immersion times inside the courtyard vat",
    "compared wind-vane bearings against the hilltop semaphore",
    "documented grain moisture levels inside the dry granary",
)


@dataclass
class ProbeSpec:
    name: str
    group: str  # "exact" | "paraphrased"
    question: str
    expected_substrings: list[str]
    target_tokens_for_hit: list[str]
    insertions: list[tuple[int, str]]


@dataclass
class ProbeResult:
    mode: str
    name: str
    group: str
    recall_hit: bool | None
    recalled_tokens: int
    exact_match: bool
    expected: list[str]
    answer: str
    latency_ms: float


@dataclass
class ModeSummary:
    mode: str
    ingest_tok_s: float
    kv_cache_mb: float
    peak_vram_mb: float
    exact_pass: int
    exact_total: int
    para_pass: int
    para_total: int
    total_pass: int
    total_probes: int
    recall_hits: int | None
    recall_total: int | None
    mean_query_ms: float


@dataclass
class PPLResult:
    corpus: str
    total_tokens: int
    mode: str
    overall_nll: float
    overall_ppl: float
    post4k_nll: float
    post4k_ppl: float
    bucket_ppl: dict[str, float]
    peak_vram_mb: float
    tok_s: float


def _git_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def _build_filler_sentence(idx: int) -> str:
    adj = _ADJECTIVES[idx % len(_ADJECTIVES)]
    topic = _TOPICS[(idx // len(_ADJECTIVES)) % len(_TOPICS)]
    loc = _LOCATIONS[(idx // (len(_ADJECTIVES) * len(_TOPICS))) % len(_LOCATIONS)]
    act = _ACTIONS[(idx * 7 + 3) % len(_ACTIONS)]
    year = 1840 + (idx % 165)
    entry = 1000 + idx
    return f"Archive entry #{entry} ({year}, {loc} {adj} {topic}) {act}."


def _build_probes() -> list[ProbeSpec]:
    return [
        # --- 5 Standard Exact-Phrasing Probes ---
        ProbeSpec(
            name="exact_passkey_early",
            group="exact",
            question="What is the observatory cipher for Hyperion? Reply with only the code.",
            expected_substrings=["914827"],
            target_tokens_for_hit=["914827"],
            insertions=[
                (14_000, "Record: the observatory cipher for Hyperion is 914827."),
            ],
        ),
        ProbeSpec(
            name="exact_passkey_mid",
            group="exact",
            question="What is the vault serial for Enceladus? Reply with only the serial.",
            expected_substrings=["EX-4829"],
            target_tokens_for_hit=["EX-4829"],
            insertions=[
                (66_000, "Record: the vault serial for Enceladus is EX-4829."),
            ],
        ),
        ProbeSpec(
            name="competing_update_3x",
            group="exact",
            question=(
                "What is the current dispatch_code of Vanguard? Reply with only the latest code."
            ),
            expected_substrings=["GAMMA909"],
            target_tokens_for_hit=["GAMMA909"],
            insertions=[
                (22_000, "Status update: the dispatch_code of Vanguard is ALPHA111."),
                (58_000, "Status update: the dispatch_code of Vanguard is BETA222."),
                (96_000, "Status update: the dispatch_code of Vanguard is GAMMA909."),
            ],
        ),
        ProbeSpec(
            name="vt_5hop_chain",
            group="exact",
            question="What is the numeric value of K5? Reply with only the number.",
            expected_substrings=["763195"],
            target_tokens_for_hit=["763195"],
            insertions=[
                (18_000, "Assignment: K1 = 763195."),
                (38_000, "Assignment: K2 = K1."),
                (56_000, "Assignment: K3 = K2."),
                (78_000, "Assignment: K4 = K3."),
                (102_000, "Assignment: K5 = K4."),
            ],
        ),
        ProbeSpec(
            name="multikey_two_facts",
            group="exact",
            question=(
                "List the berth numbers for Freighter Calla and Tugboat Heron. "
                "Reply briefly with both berth codes."
            ),
            expected_substrings=["B14", "B87"],
            target_tokens_for_hit=["B14", "B87"],
            insertions=[
                (30_000, "Port docket: Freighter Calla is assigned to berth B14."),
                (85_000, "Port docket: Tugboat Heron is assigned to berth B87."),
            ],
        ),
        # --- 5 Paraphrased / Low-Lexical-Overlap Probes (Zero Surface Keyword Reuse) ---
        ProbeSpec(
            name="para_storage_location",
            group="paraphrased",
            question="Where was the maritime distress light stored? Reply briefly.",
            expected_substrings=["19"],
            target_tokens_for_hit=["vault 19"],
            insertions=[
                (26_000, "The harbor master locked the emergency beacon inside vault 19."),
            ],
        ),
        ProbeSpec(
            name="para_departure_time",
            group="paraphrased",
            question="When does the late-night boat leave for the Swedish island? Reply briefly.",
            expected_substrings=["23:45"],
            target_tokens_for_hit=["23:45"],
            insertions=[
                (44_000, "The midnight ferry to Gotland departs from Pier 4 at 23:45."),
            ],
        ),
        ProbeSpec(
            name="para_budget_limit",
            group="paraphrased",
            question=(
                "What is the maximum spending ceiling for the city water-channel repair? "
                "Reply briefly."
            ),
            expected_substrings=["4.7"],
            target_tokens_for_hit=["4.7 million"],
            insertions=[
                (72_000, "Treasury capped the municipal aqueduct renovation at 4.7 million euros."),
            ],
        ),
        ProbeSpec(
            name="para_allergy_note",
            group="paraphrased",
            question="Which tree nut must be kept away from the diplomat's meal? Reply briefly.",
            expected_substrings=["hazelnut"],
            target_tokens_for_hit=["hazelnuts"],
            insertions=[
                (
                    90_000,
                    "Chef Morita warned the kitchen that Ambassador Lindholm is "
                    "severely allergic to hazelnuts.",
                ),
            ],
        ),
        ProbeSpec(
            name="para_supervisor_name",
            group="paraphrased",
            question="Who is now leading the foundry metals team? Reply briefly.",
            expected_substrings=["Okafor"],
            target_tokens_for_hit=["Okafor"],
            insertions=[
                (
                    108_000,
                    "Starting Monday, Dr. Nadia Okafor replaces Henrik Holm as chief metallurgist.",
                ),
            ],
        ),
    ]


def _build_document_text_and_ids(
    tokenizer: Any, probes: list[ProbeSpec], target_tokens: int
) -> tuple[str, list[int]]:
    """Build a deterministic target_tokens document with probes planted at exact token offsets."""
    insertions: list[tuple[int, str]] = []
    for p in probes:
        insertions.extend(p.insertions)
    insertions.sort(key=lambda x: x[0])

    header = (
        "<|im_start|>system\n"
        "You are a precise archival assistant. Answer questions concisely using only "
        "facts from the provided compendium.<|im_end|>\n"
        "<|im_start|>user\n"
        "Archival Compendium — Northern Maritime & Industrial Records.\n\n"
    )
    ids: list[int] = list(tokenizer.encode(header, add_special_tokens=False))
    ins_idx = 0
    sent_idx = 0
    while len(ids) < target_tokens:
        while ins_idx < len(insertions) and len(ids) >= insertions[ins_idx][0]:
            ins_text = "\n" + insertions[ins_idx][1] + "\n"
            ids.extend(tokenizer.encode(ins_text, add_special_tokens=False))
            ins_idx += 1
        sent = _build_filler_sentence(sent_idx) + "\n"
        ids.extend(tokenizer.encode(sent, add_special_tokens=False))
        sent_idx += 1

    ids = ids[:target_tokens]
    doc_text = str(tokenizer.decode(ids, skip_special_tokens=False))
    return doc_text, ids


def _wrap_chat_query(question: str) -> str:
    return f"\n\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def _check_match(answer: str, expected: list[str]) -> bool:
    ans_low = answer.lower()
    return all(exp.lower() in ans_low for exp in expected)


# --- Snapshot / Restore Helpers ---


def _snapshot_sgf_runner(runner: SGFRunner) -> dict[str, Any]:
    cache = runner.cache
    field_snaps: dict[int, dict[str, Any]] = {}
    for idx, ly in cache.field_layers.items():
        field_snaps[idx] = {
            "kappa": ly.kappa.clone(),
            "nu": ly.nu.clone(),
            "mass": ly.mass.clone(),
            "pos": ly.pos.clone(),
            "attn_ema": ly.attn_ema.clone(),
            "monopoly_steps": ly.monopoly_steps.clone(),
            "topic_id": ly.topic_id.clone(),
            "valid_mask": ly.valid_mask.clone(),
            "codebook": ly.codebook.clone(),
            "codebook_initialized": ly.codebook_initialized.clone(),
            "anchor_k": ly.anchor_k.clone(),
            "anchor_v": ly.anchor_v.clone(),
            "anchor_len": ly.anchor_len,
            "recalled_k": ly.recalled_k.clone(),
            "recalled_v": ly.recalled_v.clone(),
            "recalled_len": ly.recalled_len,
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
            "total_tokens": ly.total_tokens,
            "gist_version": ly.gist_version,
        }
    linear_snaps: dict[int, dict[str, Any]] = {}
    for l_idx, layer_obj in enumerate(cache.layers):
        if l_idx in cache.field_layers:
            continue
        lo: Any = layer_obj
        linear_snaps[l_idx] = {
            "conv_states": {k: v.clone() for k, v in getattr(lo, "conv_states", {}).items()},
            "recurrent_states": {
                k: v.clone() for k, v in getattr(lo, "recurrent_states", {}).items()
            },
        }
    return {
        "fields": field_snaps,
        "linear": linear_snaps,
        "cache_total_tokens": cache.total_tokens,
    }


def _restore_sgf_runner(runner: SGFRunner, snap: dict[str, Any]) -> None:
    cache = runner.cache
    for idx, fs in snap["fields"].items():
        ly = cache.field_layers[idx]
        ly.kappa.copy_(fs["kappa"])
        ly.nu.copy_(fs["nu"])
        ly.mass.copy_(fs["mass"])
        ly.pos.copy_(fs["pos"])
        ly.attn_ema.copy_(fs["attn_ema"])
        ly.monopoly_steps.copy_(fs["monopoly_steps"])
        ly.topic_id.copy_(fs["topic_id"])
        ly.valid_mask.copy_(fs["valid_mask"])
        ly.codebook.copy_(fs["codebook"])
        ly.codebook_initialized.copy_(fs["codebook_initialized"])
        ly.anchor_k.copy_(fs["anchor_k"])
        ly.anchor_v.copy_(fs["anchor_v"])
        ly.anchor_len = fs["anchor_len"]
        ly.recalled_k.copy_(fs["recalled_k"])
        ly.recalled_v.copy_(fs["recalled_v"])
        ly.recalled_len = fs["recalled_len"]
        ly.bridge_k.copy_(fs["bridge_k"])
        ly.bridge_v.copy_(fs["bridge_v"])
        ly.bridge_pos.copy_(fs["bridge_pos"])
        ly.bridge_token_ids.copy_(fs["bridge_token_ids"])
        ly.bridge_len = fs["bridge_len"]
        ly.window_k.copy_(fs["window_k"])
        ly.window_v.copy_(fs["window_v"])
        ly.window_pos.copy_(fs["window_pos"])
        ly.window_token_ids.copy_(fs["window_token_ids"])
        ly.window_len = fs["window_len"]
        ly.total_tokens = fs["total_tokens"]
        ly.gist_version = fs["gist_version"]
        ly._free_idx_valid = False
    for l_idx, ls in snap["linear"].items():
        lo: Any = cache.layers[l_idx]
        for k, v in ls["conv_states"].items():
            lo.conv_states[k] = v.clone()
        for k, v in ls["recurrent_states"].items():
            lo.recurrent_states[k] = v.clone()
    cache.clear_recalled_pool()


def _snapshot_stock_cache(cache: DynamicCache, seq_len: int) -> dict[str, Any]:
    linear_snaps: dict[int, dict[str, Any]] = {}
    for l_idx, layer_obj in enumerate(cache.layers):
        lo: Any = layer_obj
        if hasattr(lo, "conv_states") or hasattr(lo, "recurrent_states"):
            linear_snaps[l_idx] = {
                "conv_states": {k: v.clone() for k, v in getattr(lo, "conv_states", {}).items()},
                "recurrent_states": {
                    k: v.clone() for k, v in getattr(lo, "recurrent_states", {}).items()
                },
            }
    return {"seq_len": seq_len, "linear": linear_snaps}


def _restore_stock_cache(cache: DynamicCache, snap: dict[str, Any]) -> None:
    seq_len: int = snap["seq_len"]
    for l_idx, layer_obj in enumerate(cache.layers):
        lo: Any = layer_obj
        if l_idx in snap["linear"]:
            ls = snap["linear"][l_idx]
            for k, v in ls["conv_states"].items():
                lo.conv_states[k] = v.clone()
            for k, v in ls["recurrent_states"].items():
                lo.recurrent_states[k] = v.clone()
        elif hasattr(lo, "keys") and lo.keys is not None and lo.keys.shape[-2] > seq_len:
            lo.keys = lo.keys[:, :, :seq_len, :].contiguous()
            lo.values = lo.values[:, :, :seq_len, :].contiguous()


def _stock_cache_bytes(cache: DynamicCache) -> int:
    total = 0
    for layer_obj in cache.layers:
        lo: Any = layer_obj
        if hasattr(lo, "keys") and lo.keys is not None:
            total += int(lo.keys.numel() * lo.keys.element_size())
            total += int(lo.values.numel() * lo.values.element_size())
    return total


@torch.no_grad()
def _greedy_generate_stock(
    model: Any,
    tokenizer: Any,
    cache: DynamicCache,
    prompt_ids: list[int],
    start_pos: int,
    max_new_tokens: int,
    device: torch.device,
) -> str:
    inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    pos_ids = torch.arange(start_pos, start_pos + len(prompt_ids), dtype=torch.long, device=device)
    out = model(
        input_ids=inp,
        position_ids=pos_ids.unsqueeze(0),
        past_key_values=cache,
        use_cache=True,
    )
    next_tok = int(out.logits[0, -1].argmax(dim=-1).item())
    gen: list[int] = []
    cur_pos = start_pos + len(prompt_ids)
    eos_ids = {tokenizer.eos_token_id} if tokenizer.eos_token_id is not None else set()
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)
    for _ in range(max_new_tokens):
        if next_tok in eos_ids:
            break
        gen.append(next_tok)
        step_in = torch.tensor([[next_tok]], dtype=torch.long, device=device)
        step_pos = torch.tensor([[cur_pos]], dtype=torch.long, device=device)
        out = model(
            input_ids=step_in,
            position_ids=step_pos,
            past_key_values=cache,
            use_cache=True,
        )
        next_tok = int(out.logits[0, -1].argmax(dim=-1).item())
        cur_pos += 1
    return str(tokenizer.decode(gen, skip_special_tokens=True)).strip()


# --- Suite A: 128K Head-to-Head Baselines & Ablations ---


@torch.no_grad()
def run_suite_a(
    model: Any,
    tokenizer: Any,
    device: torch.device,
) -> tuple[list[ModeSummary], list[ProbeResult]]:
    print("\n=== Suite A: 128K Head-to-Head Baselines, Gist Ablation & Paraphrased Queries ===")
    probes = _build_probes()
    doc_text, doc_ids = _build_document_text_and_ids(tokenizer, probes, DOC_TOKENS)
    print(
        f"Built {len(doc_ids):,}-token document with {len(probes)} probes (5 exact, 5 paraphrased)"
    )

    all_results: list[ProbeResult] = []
    summaries: list[ModeSummary] = []

    # 1. Stock 128K Full Attention Baseline
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    stock_cache = DynamicCache(config=model.config)
    t0 = time.perf_counter()
    for start in range(0, len(doc_ids), CHUNK_SIZE):
        chunk = doc_ids[start : start + CHUNK_SIZE]
        inp = torch.tensor([chunk], dtype=torch.long, device=device)
        pos_ids = torch.arange(start, start + len(chunk), dtype=torch.long, device=device)
        _ = model(
            input_ids=inp,
            position_ids=pos_ids.unsqueeze(0),
            past_key_values=stock_cache,
            use_cache=True,
        )
    torch.cuda.synchronize(device)
    ingest_dt = time.perf_counter() - t0
    stock_tok_s = len(doc_ids) / ingest_dt
    stock_kv_mb = _stock_cache_bytes(stock_cache) / (1024**2)
    stock_snap = _snapshot_stock_cache(stock_cache, len(doc_ids))

    stock_results: list[ProbeResult] = []
    for p in probes:
        _restore_stock_cache(stock_cache, stock_snap)
        q_ids = list(tokenizer.encode(_wrap_chat_query(p.question), add_special_tokens=False))
        tq = time.perf_counter()
        ans = _greedy_generate_stock(
            model, tokenizer, stock_cache, q_ids, len(doc_ids), MAX_NEW_TOKENS, device
        )
        torch.cuda.synchronize(device)
        lat_ms = (time.perf_counter() - tq) * 1000.0
        ok = _check_match(ans, p.expected_substrings)
        stock_results.append(
            ProbeResult(
                mode="stock_full_attn",
                name=p.name,
                group=p.group,
                recall_hit=None,
                recalled_tokens=0,
                exact_match=ok,
                expected=p.expected_substrings,
                answer=ans,
                latency_ms=lat_ms,
            )
        )
        print(f"  [stock_full_attn    ][{p.name:22s}] match={str(ok):5s} ans={ans[:60]!r}")
    stock_peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
    all_results.extend(stock_results)
    summaries.append(
        _summarize_mode("stock_full_attn", stock_tok_s, stock_kv_mb, stock_peak_mb, stock_results)
    )
    del stock_cache, stock_snap
    gc.collect()
    torch.cuda.empty_cache()

    # 2 & 5. Full SGF (enable_gist=True): evaluate Orbital ON + Orbital OFF
    torch.cuda.reset_peak_memory_stats(device)
    cfg_gist = SGFConfig(enable_gist=True, enable_orbital=True)
    runner_gist = SGFRunner(
        model, tokenizer, sgf_config=cfg_gist, device=device, dtype=torch.bfloat16
    )
    t0 = time.perf_counter()
    runner_gist.feed_chunks(
        doc_text, chunk_size=CHUNK_SIZE, ingest_to_store=True, track_word_freq=False
    )
    torch.cuda.synchronize(device)
    ingest_dt = time.perf_counter() - t0
    gist_tok_s = runner_gist.cache.total_tokens / ingest_dt
    gist_kv_mb = runner_gist.cache.resident_bytes() / (1024**2)
    snap_gist = _snapshot_sgf_runner(runner_gist)

    for mode_name, use_orb in (("sgf_full", True), ("sgf_orbital_off", False)):
        mode_res: list[ProbeResult] = []
        for p in probes:
            _restore_sgf_runner(runner_gist, snap_gist)
            tq = time.perf_counter()
            recalled_toks = 0
            hit: bool | None = None
            if use_orb:
                first_layer = next(iter(runner_gist.cache.field_layers.values()))
                live_floor = max(0, runner_gist.cache.total_tokens - first_layer.window_len)
                q_emb = runner_gist.encode_query_embedding(p.question)
                cands = filter_superseded_candidates(
                    runner_gist.recall.select_stage1(
                        query_text=p.question,
                        store=runner_gist.store,
                        live_window_floor=live_floor,
                        query_embedding=q_emb,
                    )
                )
                rehydrated_kv, recalled_recs = runner_gist.recall.rehydrate_and_rerank(
                    model=runner_gist.model,
                    tokenizer=runner_gist.tokenizer,
                    cache=runner_gist.cache,
                    anchor_ids=runner_gist.anchor_ids,
                    query_text=p.question,
                    candidates=cands,
                )
                runner_gist.cache.set_recalled_pool(rehydrated_kv)
                recalled_toks = int(
                    next(iter(rehydrated_kv.values()))[0].shape[1] if rehydrated_kv else 0
                )
                recalled_text = " ".join(r.statement_text for r in recalled_recs).lower()
                hit = all(tok.lower() in recalled_text for tok in p.target_tokens_for_hit)
            else:
                runner_gist.cache.clear_recalled_pool()
            runner_gist.feed_chunks(
                _wrap_chat_query(p.question), chunk_size=512, ingest_to_store=False
            )
            ans = runner_gist.generate(max_new_tokens=MAX_NEW_TOKENS, temperature=0.0).strip()
            torch.cuda.synchronize(device)
            lat_ms = (time.perf_counter() - tq) * 1000.0
            ok = _check_match(ans, p.expected_substrings)
            mode_res.append(
                ProbeResult(
                    mode=mode_name,
                    name=p.name,
                    group=p.group,
                    recall_hit=hit,
                    recalled_tokens=recalled_toks,
                    exact_match=ok,
                    expected=p.expected_substrings,
                    answer=ans,
                    latency_ms=lat_ms,
                )
            )
            print(
                f"  [{mode_name:19s}][{p.name:22s}] hit={str(hit):5s} "
                f"match={str(ok):5s} rec={recalled_toks:3d} ans={ans[:55]!r}"
            )
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
        all_results.extend(mode_res)
        summaries.append(_summarize_mode(mode_name, gist_tok_s, gist_kv_mb, peak_mb, mode_res))

    runner_gist.close()
    del runner_gist, snap_gist
    gc.collect()
    torch.cuda.empty_cache()

    # 3, 4 & 6. Zero-Gist Window (enable_gist=False):
    #   - window_plus_orbital (Orbital KV rehydration ON)
    #   - plain_prompt_rag    (Stage-1 retrieved text pasted into query prompt, Orbital KV OFF)
    #   - window_only         (Orbital OFF, no RAG)
    torch.cuda.reset_peak_memory_stats(device)
    cfg_nogist = SGFConfig(enable_gist=False, enable_orbital=True)
    runner_ng = SGFRunner(
        model, tokenizer, sgf_config=cfg_nogist, device=device, dtype=torch.bfloat16
    )
    t0 = time.perf_counter()
    runner_ng.feed_chunks(
        doc_text, chunk_size=CHUNK_SIZE, ingest_to_store=True, track_word_freq=False
    )
    torch.cuda.synchronize(device)
    ingest_dt = time.perf_counter() - t0
    ng_tok_s = runner_ng.cache.total_tokens / ingest_dt
    ng_kv_mb = runner_ng.cache.resident_bytes() / (1024**2)
    snap_ng = _snapshot_sgf_runner(runner_ng)

    for mode_name in ("window_plus_orbital", "plain_prompt_rag", "window_only"):
        mode_res = []
        for p in probes:
            _restore_sgf_runner(runner_ng, snap_ng)
            tq = time.perf_counter()
            recalled_toks = 0
            hit = None
            if mode_name == "window_plus_orbital":
                first_layer = next(iter(runner_ng.cache.field_layers.values()))
                live_floor = max(0, runner_ng.cache.total_tokens - first_layer.window_len)
                q_emb = runner_ng.encode_query_embedding(p.question)
                cands = filter_superseded_candidates(
                    runner_ng.recall.select_stage1(
                        query_text=p.question,
                        store=runner_ng.store,
                        live_window_floor=live_floor,
                        query_embedding=q_emb,
                    )
                )
                rehydrated_kv, recalled_recs = runner_ng.recall.rehydrate_and_rerank(
                    model=runner_ng.model,
                    tokenizer=runner_ng.tokenizer,
                    cache=runner_ng.cache,
                    anchor_ids=runner_ng.anchor_ids,
                    query_text=p.question,
                    candidates=cands,
                )
                runner_ng.cache.set_recalled_pool(rehydrated_kv)
                recalled_toks = int(
                    next(iter(rehydrated_kv.values()))[0].shape[1] if rehydrated_kv else 0
                )
                recalled_text = " ".join(r.statement_text for r in recalled_recs).lower()
                hit = all(tok.lower() in recalled_text for tok in p.target_tokens_for_hit)
                runner_ng.feed_chunks(
                    _wrap_chat_query(p.question), chunk_size=512, ingest_to_store=False
                )
                ans = runner_ng.generate(max_new_tokens=MAX_NEW_TOKENS, temperature=0.0).strip()
            elif mode_name == "plain_prompt_rag":
                runner_ng.cache.clear_recalled_pool()
                first_layer = next(iter(runner_ng.cache.field_layers.values()))
                live_floor = max(0, runner_ng.cache.total_tokens - first_layer.window_len)
                q_emb = runner_ng.encode_query_embedding(p.question)
                cands = filter_superseded_candidates(
                    runner_ng.recall.select_stage1(
                        query_text=p.question,
                        store=runner_ng.store,
                        live_window_floor=live_floor,
                        query_embedding=q_emb,
                    )
                )
                pasted_lines: list[str] = []
                used_toks = 0
                for rec, _score in cands:
                    t_ids = tokenizer.encode(rec.statement_text, add_special_tokens=False)
                    if used_toks + len(t_ids) > cfg_nogist.recalled_max and pasted_lines:
                        break
                    pasted_lines.append(f"- {rec.statement_text}")
                    used_toks += len(t_ids)
                recalled_toks = used_toks
                recalled_text = " ".join(pasted_lines).lower()
                hit = all(tok.lower() in recalled_text for tok in p.target_tokens_for_hit)
                rag_q = (
                    "Relevant excerpts:\n"
                    + ("\n".join(pasted_lines) if pasted_lines else "(none)")
                    + f"\n\n{p.question}"
                )
                runner_ng.feed_chunks(
                    _wrap_chat_query(rag_q), chunk_size=512, ingest_to_store=False
                )
                ans = runner_ng.generate(max_new_tokens=MAX_NEW_TOKENS, temperature=0.0).strip()
            else:
                runner_ng.cache.clear_recalled_pool()
                runner_ng.feed_chunks(
                    _wrap_chat_query(p.question), chunk_size=512, ingest_to_store=False
                )
                ans = runner_ng.generate(max_new_tokens=MAX_NEW_TOKENS, temperature=0.0).strip()
            torch.cuda.synchronize(device)
            lat_ms = (time.perf_counter() - tq) * 1000.0
            ok = _check_match(ans, p.expected_substrings)
            mode_res.append(
                ProbeResult(
                    mode=mode_name,
                    name=p.name,
                    group=p.group,
                    recall_hit=hit,
                    recalled_tokens=recalled_toks,
                    exact_match=ok,
                    expected=p.expected_substrings,
                    answer=ans,
                    latency_ms=lat_ms,
                )
            )
            print(
                f"  [{mode_name:19s}][{p.name:22s}] hit={str(hit):5s} "
                f"match={str(ok):5s} rec={recalled_toks:3d} ans={ans[:55]!r}"
            )
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
        all_results.extend(mode_res)
        summaries.append(_summarize_mode(mode_name, ng_tok_s, ng_kv_mb, peak_mb, mode_res))

    runner_ng.close()
    del runner_ng, snap_ng
    gc.collect()
    torch.cuda.empty_cache()

    return summaries, all_results


def _summarize_mode(
    mode: str,
    ingest_tok_s: float,
    kv_cache_mb: float,
    peak_vram_mb: float,
    results: list[ProbeResult],
) -> ModeSummary:
    exact_res = [r for r in results if r.group == "exact"]
    para_res = [r for r in results if r.group == "paraphrased"]
    hit_res = [r for r in results if r.recall_hit is not None]
    return ModeSummary(
        mode=mode,
        ingest_tok_s=ingest_tok_s,
        kv_cache_mb=kv_cache_mb,
        peak_vram_mb=peak_vram_mb,
        exact_pass=sum(1 for r in exact_res if r.exact_match),
        exact_total=len(exact_res),
        para_pass=sum(1 for r in para_res if r.exact_match),
        para_total=len(para_res),
        total_pass=sum(1 for r in results if r.exact_match),
        total_probes=len(results),
        recall_hits=sum(1 for r in hit_res if r.recall_hit) if hit_res else None,
        recall_total=len(hit_res) if hit_res else None,
        mean_query_ms=sum(r.latency_ms for r in results) / max(1, len(results)),
    )


# --- Suite B: Real Long-Context Language Modeling Perplexity (Orbital OFF) ---


def _load_real_corpora(tokenizer: Any) -> list[tuple[str, list[int]]]:
    root = Path(__file__).resolve().parents[1]
    code_files = [
        root / "src/sgf/config.py",
        root / "src/sgf/rope.py",
        root / "src/sgf/heuristics.py",
        root / "src/sgf/field.py",
        root / "src/sgf/cache.py",
        root / "src/sgf/orbital_store.py",
        root / "src/sgf/orbital_recall.py",
        root / "src/sgf/runner.py",
        root / "src/sgf/triton_attn.py",
    ]
    code_text = "\n\n".join(
        f"# === {p.name} ===\n{p.read_text(encoding='utf-8')}" for p in code_files if p.exists()
    )
    code_ids = list(tokenizer.encode(code_text, add_special_tokens=False))
    code_len = min(32_768, (len(code_ids) // CHUNK_SIZE) * CHUNK_SIZE)

    prose_files = [root / "SPEC.md", root / "HILLCLIMB.md", root / "README.md"]
    prose_text = "\n\n".join(
        f"# === {p.name} ===\n{p.read_text(encoding='utf-8')}" for p in prose_files if p.exists()
    )
    prose_ids = list(tokenizer.encode(prose_text, add_special_tokens=False))
    prose_len = min(32_768, (len(prose_ids) // CHUNK_SIZE) * CHUNK_SIZE)

    return [
        ("real_python_code", code_ids[:code_len]),
        ("real_tech_prose", prose_ids[:prose_len]),
    ]


@torch.no_grad()
def _eval_ppl_mode(
    model: Any,
    tokenizer: Any,
    corpus_name: str,
    token_ids: list[int],
    mode: str,
    device: torch.device,
) -> PPLResult:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    sgf_cache: SGFCache | None = None
    stock_cache: DynamicCache | None = None
    if mode == "stock_full_attn":
        stock_cache = DynamicCache(config=model.config)
    elif mode in ("sgf_gist_on", "window_only", "window_equal_832"):
        if mode == "window_equal_832":
            cfg = SGFConfig(
                n_wells=1,
                recalled_max=0,
                bridge_size=64,
                window_size=768,
                enable_gist=False,
                enable_orbital=False,
            )
        else:
            cfg = SGFConfig(enable_gist=(mode == "sgf_gist_on"), enable_orbital=False)
        sink_lut = _build_default_sink_lut(tokenizer, model.config, device)
        sgf_cache = SGFCache(
            model_config=model.config,
            sgf_config=cfg,
            device=device,
            dtype=torch.bfloat16,
            sink_token_lut=sink_lut,
            anchor_target=64,
        )
        sgf_cache.attach_to_model(model)
    else:
        raise ValueError(f"Unknown PPL mode: {mode}")

    bucket_edges = [(0, 4096), (4096, 8192), (8192, 16384), (16384, 32768)]
    bucket_sum: dict[str, float] = {}
    bucket_cnt: dict[str, int] = {}
    total_nll = 0.0
    total_cnt = 0
    post4k_nll = 0.0
    post4k_cnt = 0
    prev_last_logit: torch.Tensor | None = None

    t0 = time.perf_counter()
    try:
        for start in range(0, len(token_ids), CHUNK_SIZE):
            chunk = token_ids[start : start + CHUNK_SIZE]
            inp = torch.tensor([chunk], dtype=torch.long, device=device)
            if stock_cache is not None:
                pos_ids = torch.arange(start, start + len(chunk), dtype=torch.long, device=device)
                out = model(
                    input_ids=inp,
                    position_ids=pos_ids.unsqueeze(0),
                    past_key_values=stock_cache,
                    use_cache=True,
                )
            else:
                assert sgf_cache is not None
                sgf_cache.set_pending_token_ids(inp[0])
                out = model(input_ids=inp, past_key_values=sgf_cache, use_cache=True)
            logits = out.logits[0]  # [T, V]

            if prev_last_logit is not None:
                first_nll = float(
                    F.cross_entropy(
                        prev_last_logit.float().unsqueeze(0),
                        inp[0, 0:1],
                        reduction="sum",
                    ).item()
                )
                pos_list_nll = [first_nll]
                pos_start = start
            else:
                pos_list_nll = []
                pos_start = start + 1

            if logits.shape[0] > 1:
                inner_nll = F.cross_entropy(
                    logits[:-1].float(),
                    inp[0, 1:],
                    reduction="none",
                )
                pos_list_nll.extend(inner_nll.tolist())

            prev_last_logit = logits[-1].detach().clone()

            for offset, nll_val in enumerate(pos_list_nll):
                tok_pos = pos_start + offset
                total_nll += nll_val
                total_cnt += 1
                if tok_pos >= 4096:
                    post4k_nll += nll_val
                    post4k_cnt += 1
                for lo, hi in bucket_edges:
                    if lo <= tok_pos < hi:
                        bname = f"{lo // 1024}K-{hi // 1024}K"
                        bucket_sum[bname] = bucket_sum.get(bname, 0.0) + nll_val
                        bucket_cnt[bname] = bucket_cnt.get(bname, 0) + 1
                        break

        torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
    finally:
        if sgf_cache is not None:
            sgf_cache.detach()

    del sgf_cache, stock_cache
    gc.collect()
    torch.cuda.empty_cache()

    overall_nll = total_nll / max(1, total_cnt)
    post4k_mean = post4k_nll / max(1, post4k_cnt)
    bucket_ppl = {
        k: math.exp(bucket_sum[k] / bucket_cnt[k]) for k in bucket_sum if bucket_cnt[k] > 0
    }
    res = PPLResult(
        corpus=corpus_name,
        total_tokens=len(token_ids),
        mode=mode,
        overall_nll=overall_nll,
        overall_ppl=math.exp(overall_nll),
        post4k_nll=post4k_mean,
        post4k_ppl=math.exp(post4k_mean),
        bucket_ppl=bucket_ppl,
        peak_vram_mb=peak_mb,
        tok_s=len(token_ids) / dt,
    )
    print(
        f"  [{corpus_name:16s}][{mode:15s}] L={len(token_ids):5d} | "
        f"overall_ppl={res.overall_ppl:.3f} | post4K_ppl={res.post4k_ppl:.3f} "
        f"(nll={res.post4k_nll:.4f}) | peak={peak_mb:.1f}MB | {res.tok_s:,.0f} tok/s"
    )
    return res


def run_suite_b(model: Any, tokenizer: Any, device: torch.device) -> list[PPLResult]:
    print("\n=== Suite B: Real Long-Context Language Modeling Perplexity (Orbital OFF) ===")
    corpora = _load_real_corpora(tokenizer)
    results: list[PPLResult] = []
    for name, ids in corpora:
        print(f"\nCorpus: {name} ({len(ids):,} real non-repeating tokens)")
        for mode in ("stock_full_attn", "sgf_gist_on", "window_equal_832", "window_only"):
            results.append(_eval_ppl_mode(model, tokenizer, name, ids, mode, device))
    return results


def _write_reports(
    commit: str,
    summaries: list[ModeSummary],
    probe_results: list[ProbeResult],
    ppl_results: list[PPLResult],
) -> None:
    out_dir = Path(__file__).resolve().parents[1] / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")

    payload = {
        "timestamp": ts,
        "commit": commit,
        "model": MODEL_ID,
        "doc_tokens": DOC_TOKENS,
        "suite_a_summaries": [asdict(s) for s in summaries],
        "suite_a_probes": [asdict(r) for r in probe_results],
        "suite_b_ppl": [asdict(p) for p in ppl_results],
    }
    (out_dir / "ablations_128k.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# 128K Baselines, Gist Ablation, Paraphrased Queries & Real-Text Perplexity Log",
        "",
        f"- **Timestamp:** {ts}",
        (
            f"- **Git commit:** `{commit}` (development ablation log; `L=19` and novelty "
            "threshold were selected after probing this corpus)"
        ),
        f"- **Model & Hardware:** `{MODEL_ID}` (`bfloat16`, greedy) on NVIDIA RTX 4090",
        "",
        "## 1. Suite A — `128K` Head-to-Head Baselines & Ablations (`L = 131,072` Tokens)",
        "",
        (
            "| Mode | Exact Probes | Paraphrased Probes | Total Exact Match | "
            "Recall Hit Rate | Cache Size (MB) | PyTorch Peak (MB) | Ingest `tok/s` | "
            "Mean Query (ms) |"
        ),
        "| :--- | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: |",
    ]
    for s in summaries:
        hit_s = f"`{s.recall_hits}/{s.recall_total}`" if s.recall_hits is not None else "n/a"
        lines.append(
            f"| `{s.mode}` | `{s.exact_pass}/{s.exact_total}` | `{s.para_pass}/{s.para_total}` | "
            f"**{s.total_pass}/{s.total_probes}** | {hit_s} | `{s.kv_cache_mb:.2f}` | "
            f"`{s.peak_vram_mb:,.1f}` | `{s.ingest_tok_s:,.0f}` | `{s.mean_query_ms:.1f}` |"
        )

    lines.extend(
        [
            "",
            "### Suite A — Per-Probe Breakdown",
            "",
            (
                "| Probe | Group | Mode | Recalled Tok | Recall Hit | Expected | "
                "Model Output | Result |"
            ),
            "| :--- | :--- | :--- | ---: | :---: | :--- | :--- | :---: |",
        ]
    )
    for r in probe_results:
        out_clean = r.answer.replace("\n", " ").replace("|", "/")[:48]
        hit_s = str(r.recall_hit) if r.recall_hit is not None else "n/a"
        res_s = "**PASS**" if r.exact_match else "MISS"
        lines.append(
            f"| `{r.name}` | `{r.group}` | `{r.mode}` | `{r.recalled_tokens}` | `{hit_s}` | "
            f"`{', '.join(r.expected)}` | `{out_clean}` | {res_s} |"
        )

    lines.extend(
        [
            "",
            "## 2. Suite B — Real Long-Context Language Modeling Perplexity (Orbital OFF)",
            "",
            (
                "Evaluates causal next-token NLL and perplexity on real non-repeating text "
                "from this repository. `Post-4K` covers tokens `>= 4,096`, where "
                "`stock_full_attn`, `sgf_gist_on`, and `window_only` diverge."
            ),
            "",
            (
                "| Corpus | Tokens | Mode | Overall PPL | Post-4K NLL | Post-4K PPL | "
                "0-4K PPL | 4K-8K PPL | 8K-16K PPL | 16K-32K PPL | Peak VRAM (MB) | `tok/s` |"
            ),
            "| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for p in ppl_results:
        b0 = f"`{p.bucket_ppl['0K-4K']:.3f}`" if "0K-4K" in p.bucket_ppl else "n/a"
        b1 = f"`{p.bucket_ppl['4K-8K']:.3f}`" if "4K-8K" in p.bucket_ppl else "n/a"
        b2 = f"`{p.bucket_ppl['8K-16K']:.3f}`" if "8K-16K" in p.bucket_ppl else "n/a"
        b3 = f"`{p.bucket_ppl['16K-32K']:.3f}`" if "16K-32K" in p.bucket_ppl else "n/a"
        lines.append(
            f"| `{p.corpus}` | `{p.total_tokens:,}` | `{p.mode}` | `{p.overall_ppl:.3f}` | "
            f"`{p.post4k_nll:.4f}` | **{p.post4k_ppl:.3f}** | {b0} | {b1} | {b2} | {b3} | "
            f"`{p.peak_vram_mb:,.1f}` | `{p.tok_s:,.0f}` |"
        )

    (out_dir / "ablations_128k_log.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\nWrote benchmarks/ablations_128k_log.md and benchmarks/ablations_128k.json")


def main() -> None:
    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model: Any = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16)
    model = model.to(device).eval()

    summaries, probe_results = run_suite_a(model, tokenizer, device)
    ppl_results = run_suite_b(model, tokenizer, device)
    _write_reports(_git_head(), summaries, probe_results, ppl_results)


if __name__ == "__main__":
    main()
