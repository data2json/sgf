"""Frozen 3-Seed Unseen Paraphrased & Exact 128K Head-to-Head Evaluation.

Written AFTER freezing `src/sgf/` at `9e33a8e` (zero edits to `src/sgf/`).
First-run results are reported verbatim across 3 random seeds x 6 newly authored probes
(4 paraphrased zero-lexical-overlap + 2 exact update/multi-hop) = 18 trials per mode
on a brand-new disjoint geology/aviation/botany numbered-log corpus at L = 131,072 tokens.

Compares 3 configurations at equal active memory budget:
  1. `stock_full_attn`           — Native Qwen3.5-0.8B 128K DynamicCache (`1,536 MB` KV)
  2. `sgf_full`                  — Full SGF (`384 gist + 192 recalled + 64 bridge + 384 window`)
  3. `window_equal_832_orbital`  — Equal-budget zero-gist window + Orbital
                                   (`0 gist + 192 recalled + 64 bridge + 768 window`)

Writes:
  - benchmarks/unseen_paraphrase_128k_log.md
  - benchmarks/unseen_paraphrase_128k.json
"""

from __future__ import annotations

import gc
import json
import random
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from sgf.config import SGFConfig
from sgf.orbital_recall import filter_superseded_candidates
from sgf.runner import SGFRunner

MODEL_ID = "Qwen/Qwen3.5-0.8B"
DOC_TOKENS = 131_072
CHUNK_SIZE = 2048
MAX_NEW_TOKENS = 48
SEEDS = (707, 808, 909)

_STATIONS = (
    "Reykjavik",
    "Innsbruck",
    "Tromso",
    "Valdivia",
    "Ketchikan",
    "Hokkaido",
    "Dunedin",
    "Ushuaia",
    "Kangerlussuaq",
    "Svalbard",
    "Arequipa",
    "Thimphu",
)
_INSTRUMENTS = (
    "seismograph array",
    "barograph drum",
    "anemometer mast",
    "hygrometer sonde",
    "radiosonde beacon",
    "magnetometer coil",
    "glaciology stake",
    "lidar ceilometer",
    "pyranometer dome",
    "gravimeter plinth",
)
_OBSERVATIONS = (
    "logged nominal calibration drift during the dawn telemetry sweep",
    "transmitted routine thermal-gradient readings across the ridge relay",
    "completed scheduled desiccant cartridge inspection without fault",
    "confirmed stable battery voltage under sub-zero wind loading",
    "archived hourly snowfall accumulation along the eastern transect",
    "verified antenna azimuth alignment after overnight frost buildup",
    "recorded steady atmospheric pressure across the valley floor",
    "synchronized quartz clock offsets against the orbital reference pulse",
)
_FIRST_NAMES = ("Clara", "Mateo", "Soren", "Amina", "Tessa", "Kenji", "Freja", "Dario")
_LAST_NAMES = ("Bauer", "Vargas", "Lindqvist", "Mensah", "Kowalski", "Sato", "Nystrom", "Conti")


@dataclass
class ProbeSpec:
    name: str
    group: str  # "paraphrased" | "exact"
    question: str
    expected_substrings: list[str]
    target_tokens_for_hit: list[str]
    insertions: list[tuple[int, str]]


@dataclass
class TrialResult:
    seed: int
    mode: str
    name: str
    group: str
    recall_hit: bool | None
    recalled_tokens: int
    exact_match: bool
    expected: list[str]
    answer: str
    latency_ms: float


def _git_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def _build_filler_line(idx: int, rng: random.Random) -> str:
    st = _STATIONS[idx % len(_STATIONS)]
    inst = _INSTRUMENTS[(idx // len(_STATIONS)) % len(_INSTRUMENTS)]
    obs = _OBSERVATIONS[(idx * 5 + 1) % len(_OBSERVATIONS)]
    code = 20000 + idx
    temp = rng.randint(-18, 14)
    return f"Field log #{code} ({st} {inst}, {temp}C) {obs}."


def _build_seed_probes(seed: int) -> list[ProbeSpec]:
    rng = random.Random(seed)
    fuel_liters = rng.randint(1450, 8950)
    core_depth = rng.randint(210, 980)
    quarantine_days = rng.randint(11, 29)
    n_idx = rng.sample(range(len(_FIRST_NAMES)), 2)
    l_idx = rng.sample(range(len(_LAST_NAMES)), 2)
    old_name = f"{_FIRST_NAMES[n_idx[0]]} {_LAST_NAMES[l_idx[0]]}"
    new_name = f"{_FIRST_NAMES[n_idx[1]]} {_LAST_NAMES[l_idx[1]]}"
    new_last = _LAST_NAMES[l_idx[1]]

    old_tok = f"ORB-{rng.randint(100, 399)}"
    mid_tok = f"ORB-{rng.randint(400, 699)}"
    final_tok = f"ORB-{rng.randint(700, 999)}"
    chain_val = str(rng.randint(120000, 980000))

    # Randomized insertion depths spread across 12K..112K (all well outside 768-tok live window)
    depths = sorted(rng.sample(range(12_000, 112_000, 4_000), 11))

    return [
        # --- 4 Brand-New Paraphrased / Zero-Lexical-Overlap Probes ---
        ProbeSpec(
            name="para_fuel_reserve",
            group="paraphrased",
            question="How much spare jet fuel was loaded into the secondary depot? Reply briefly.",
            expected_substrings=[str(fuel_liters)],
            target_tokens_for_hit=[str(fuel_liters)],
            insertions=[
                (
                    depths[0],
                    f"Ground crew topped off the auxiliary kerosene tank in Hangar B "
                    f"to {fuel_liters} liters.",
                ),
            ],
        ),
        ProbeSpec(
            name="para_specimen_depth",
            group="paraphrased",
            question=(
                "At what underground distance was the volcanic rock cylinder extracted? "
                "Reply briefly."
            ),
            expected_substrings=[str(core_depth)],
            target_tokens_for_hit=[str(core_depth)],
            insertions=[
                (
                    depths[2],
                    f"Drillers recovered the basalt core sample from {core_depth} meters "
                    f"below the caldera floor.",
                ),
            ],
        ),
        ProbeSpec(
            name="para_curator_transfer",
            group="paraphrased",
            question="Who is taking over leadership of the dried-plant archive? Reply briefly.",
            expected_substrings=[new_last],
            target_tokens_for_hit=[new_last],
            insertions=[
                (
                    depths[5],
                    f"Effective Friday, {new_name} succeeds {old_name} as head of the "
                    f"herbarium vault.",
                ),
            ],
        ),
        ProbeSpec(
            name="para_quarantine_duration",
            group="paraphrased",
            question="How long were the imported oranges held back due to pests? Reply briefly.",
            expected_substrings=[str(quarantine_days)],
            target_tokens_for_hit=[str(quarantine_days)],
            insertions=[
                (
                    depths[8],
                    f"Port health officers isolated the citrus cargo for {quarantine_days} days "
                    f"after finding scale insects.",
                ),
            ],
        ),
        # --- 2 Brand-New Exact Update & Multi-Hop Probes ---
        ProbeSpec(
            name="exact_update_3x",
            group="exact",
            question=(
                "What is the current telemetry_key of Orbiter-7? Reply with only the latest code."
            ),
            expected_substrings=[final_tok],
            target_tokens_for_hit=[final_tok],
            insertions=[
                (depths[1], f"Status bulletin: the telemetry_key of Orbiter-7 is {old_tok}."),
                (depths[4], f"Status bulletin: the telemetry_key of Orbiter-7 is {mid_tok}."),
                (depths[9], f"Status bulletin: the telemetry_key of Orbiter-7 is {final_tok}."),
            ],
        ),
        ProbeSpec(
            name="exact_chain_4hop",
            group="exact",
            question="What is the numeric value of sig_4? Reply with only the number.",
            expected_substrings=[chain_val],
            target_tokens_for_hit=[chain_val],
            insertions=[
                (depths[3], f"Signal trace: sig_1 = {chain_val}."),
                (depths[6], "Signal trace: sig_2 = sig_1."),
                (depths[7], "Signal trace: sig_3 = sig_2."),
                (depths[10], "Signal trace: sig_4 = sig_3."),
            ],
        ),
    ]


def _build_doc(
    tokenizer: Any, probes: list[ProbeSpec], seed: int, target_tokens: int
) -> tuple[str, list[int]]:
    rng = random.Random(seed + 1337)
    insertions: list[tuple[int, str]] = []
    for p in probes:
        insertions.extend(p.insertions)
    insertions.sort(key=lambda x: x[0])

    header = (
        "<|im_start|>system\n"
        "You are a concise field-station assistant. Answer using only facts from the log."
        "<|im_end|>\n"
        "<|im_start|>user\n"
        "Geophysical & Botanical Expedition Logbook.\n\n"
    )
    ids: list[int] = list(tokenizer.encode(header, add_special_tokens=False))
    ins_idx = 0
    line_idx = 0
    while len(ids) < target_tokens:
        while ins_idx < len(insertions) and len(ids) >= insertions[ins_idx][0]:
            ids.extend(
                tokenizer.encode("\n" + insertions[ins_idx][1] + "\n", add_special_tokens=False)
            )
            ins_idx += 1
        ids.extend(
            tokenizer.encode(_build_filler_line(line_idx, rng) + "\n", add_special_tokens=False)
        )
        line_idx += 1
    ids = ids[:target_tokens]
    return str(tokenizer.decode(ids, skip_special_tokens=False)), ids


def _wrap_chat_query(question: str) -> str:
    return f"\n\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def _check_match(answer: str, expected: list[str]) -> bool:
    low = answer.lower()
    return all(e.lower() in low for e in expected)


def _snapshot_sgf(runner: SGFRunner) -> dict[str, Any]:
    cache = runner.cache
    fields: dict[int, dict[str, Any]] = {}
    for idx, ly in cache.field_layers.items():
        fields[idx] = {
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
    linear: dict[int, dict[str, Any]] = {}
    for l_idx, layer_obj in enumerate(cache.layers):
        if l_idx in cache.field_layers:
            continue
        lo: Any = layer_obj
        linear[l_idx] = {
            "conv_states": {k: v.clone() for k, v in getattr(lo, "conv_states", {}).items()},
            "recurrent_states": {
                k: v.clone() for k, v in getattr(lo, "recurrent_states", {}).items()
            },
        }
    return {"fields": fields, "linear": linear}


def _restore_sgf(runner: SGFRunner, snap: dict[str, Any]) -> None:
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


def _snapshot_stock(cache: DynamicCache, seq_len: int) -> dict[str, Any]:
    linear: dict[int, dict[str, Any]] = {}
    for l_idx, layer_obj in enumerate(cache.layers):
        lo: Any = layer_obj
        if hasattr(lo, "conv_states") or hasattr(lo, "recurrent_states"):
            linear[l_idx] = {
                "conv_states": {k: v.clone() for k, v in getattr(lo, "conv_states", {}).items()},
                "recurrent_states": {
                    k: v.clone() for k, v in getattr(lo, "recurrent_states", {}).items()
                },
            }
    return {"seq_len": seq_len, "linear": linear}


def _restore_stock(cache: DynamicCache, snap: dict[str, Any]) -> None:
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


@torch.no_grad()
def _greedy_stock(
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
        input_ids=inp, position_ids=pos_ids.unsqueeze(0), past_key_values=cache, use_cache=True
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
        out = model(
            input_ids=torch.tensor([[next_tok]], dtype=torch.long, device=device),
            position_ids=torch.tensor([[cur_pos]], dtype=torch.long, device=device),
            past_key_values=cache,
            use_cache=True,
        )
        next_tok = int(out.logits[0, -1].argmax(dim=-1).item())
        cur_pos += 1
    return str(tokenizer.decode(gen, skip_special_tokens=True)).strip()


@torch.no_grad()
def _run_sgf_mode(
    model: Any,
    tokenizer: Any,
    doc_text: str,
    probes: list[ProbeSpec],
    seed: int,
    mode_name: str,
    cfg: SGFConfig,
    device: torch.device,
) -> tuple[list[TrialResult], float, float]:
    gc.collect()
    torch.cuda.empty_cache()
    runner = SGFRunner(model, tokenizer, sgf_config=cfg, device=device, dtype=torch.bfloat16)
    t0 = time.perf_counter()
    runner.feed_chunks(doc_text, chunk_size=CHUNK_SIZE, ingest_to_store=True, track_word_freq=False)
    torch.cuda.synchronize(device)
    ingest_tok_s = runner.cache.total_tokens / (time.perf_counter() - t0)
    kv_mb = runner.cache.resident_bytes() / (1024**2)
    snap = _snapshot_sgf(runner)

    results: list[TrialResult] = []
    for p in probes:
        _restore_sgf(runner, snap)
        tq = time.perf_counter()
        first_layer = next(iter(runner.cache.field_layers.values()))
        live_floor = max(0, runner.cache.total_tokens - first_layer.window_len)
        q_emb = runner.encode_query_embedding(p.question)
        cands = filter_superseded_candidates(
            runner.recall.select_stage1(
                query_text=p.question,
                store=runner.store,
                live_window_floor=live_floor,
                query_embedding=q_emb,
            )
        )
        rehydrated_kv, recalled_recs = runner.recall.rehydrate_and_rerank(
            model=runner.model,
            tokenizer=runner.tokenizer,
            cache=runner.cache,
            anchor_ids=runner.anchor_ids,
            query_text=p.question,
            candidates=cands,
        )
        runner.cache.set_recalled_pool(rehydrated_kv)
        rec_toks = int(next(iter(rehydrated_kv.values()))[0].shape[1] if rehydrated_kv else 0)
        rec_blob = " ".join(r.statement_text for r in recalled_recs).lower()
        hit = all(t.lower() in rec_blob for t in p.target_tokens_for_hit)
        runner.feed_chunks(_wrap_chat_query(p.question), chunk_size=512, ingest_to_store=False)
        ans = runner.generate(max_new_tokens=MAX_NEW_TOKENS, temperature=0.0).strip()
        torch.cuda.synchronize(device)
        lat_ms = (time.perf_counter() - tq) * 1000.0
        ok = _check_match(ans, p.expected_substrings)
        results.append(
            TrialResult(
                seed=seed,
                mode=mode_name,
                name=p.name,
                group=p.group,
                recall_hit=hit,
                recalled_tokens=rec_toks,
                exact_match=ok,
                expected=p.expected_substrings,
                answer=ans,
                latency_ms=lat_ms,
            )
        )
        print(
            f"  [S={seed}][{mode_name:24s}][{p.name:24s}] hit={str(hit):5s} "
            f"match={str(ok):5s} rec={rec_toks:3d} ans={ans[:45]!r}"
        )

    runner.close()
    del runner, snap
    gc.collect()
    torch.cuda.empty_cache()
    return results, ingest_tok_s, kv_mb


@torch.no_grad()
def main() -> None:
    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model: Any = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16)
    model = model.to(device).eval()

    all_trials: list[TrialResult] = []
    ingest_speeds: dict[str, list[float]] = {
        "stock_full_attn": [],
        "sgf_full": [],
        "window_equal_832_orbital": [],
    }
    kv_sizes_mb: dict[str, float] = {}

    for seed in SEEDS:
        print(f"\n=== Frozen Unseen Seed {seed} (L = {DOC_TOKENS:,} tokens) ===")
        probes = _build_seed_probes(seed)
        doc_text, doc_ids = _build_doc(tokenizer, probes, seed, DOC_TOKENS)

        # 1. Stock 128K Full Attention
        gc.collect()
        torch.cuda.empty_cache()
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
        ingest_speeds["stock_full_attn"].append(len(doc_ids) / (time.perf_counter() - t0))
        kv_bytes = 0
        for layer_obj in stock_cache.layers:
            lo: Any = layer_obj
            if hasattr(lo, "keys") and lo.keys is not None:
                kv_bytes += int(lo.keys.numel() * lo.keys.element_size())
                kv_bytes += int(lo.values.numel() * lo.values.element_size())
        kv_sizes_mb["stock_full_attn"] = kv_bytes / (1024**2)
        snap_s = _snapshot_stock(stock_cache, len(doc_ids))
        for p in probes:
            _restore_stock(stock_cache, snap_s)
            q_ids = list(tokenizer.encode(_wrap_chat_query(p.question), add_special_tokens=False))
            tq = time.perf_counter()
            ans = _greedy_stock(
                model, tokenizer, stock_cache, q_ids, len(doc_ids), MAX_NEW_TOKENS, device
            )
            torch.cuda.synchronize(device)
            lat_ms = (time.perf_counter() - tq) * 1000.0
            ok = _check_match(ans, p.expected_substrings)
            all_trials.append(
                TrialResult(
                    seed=seed,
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
            print(
                f"  [S={seed}][stock_full_attn         ][{p.name:24s}] "
                f"match={str(ok):5s} ans={ans[:45]!r}"
            )
        del stock_cache, snap_s
        gc.collect()
        torch.cuda.empty_cache()

        # 2. Full SGF (384 gist + 192 recalled + 64 bridge + 384 window = 1024 non-anchor)
        sgf_res, sgf_tps, sgf_mb = _run_sgf_mode(
            model,
            tokenizer,
            doc_text,
            probes,
            seed,
            "sgf_full",
            SGFConfig(enable_gist=True, enable_orbital=True),
            device,
        )
        all_trials.extend(sgf_res)
        ingest_speeds["sgf_full"].append(sgf_tps)
        kv_sizes_mb["sgf_full"] = sgf_mb

        # 3. Equal-Budget Window + Orbital (0 gist + 192 recalled + 64 bridge + 768 window = 1024)
        win_cfg = SGFConfig(
            n_wells=1,
            recalled_max=192,
            bridge_size=64,
            window_size=768,
            enable_gist=False,
            enable_orbital=True,
        )
        win_res, win_tps, win_mb = _run_sgf_mode(
            model,
            tokenizer,
            doc_text,
            probes,
            seed,
            "window_equal_832_orbital",
            win_cfg,
            device,
        )
        all_trials.extend(win_res)
        ingest_speeds["window_equal_832_orbital"].append(win_tps)
        kv_sizes_mb["window_equal_832_orbital"] = win_mb

    # Write report
    out_dir = Path(__file__).resolve().parents[1] / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    commit = _git_head()

    modes = ("stock_full_attn", "sgf_full", "window_equal_832_orbital")
    summary_rows: list[dict[str, Any]] = []
    for m in modes:
        m_trials = [t for t in all_trials if t.mode == m]
        para = [t for t in m_trials if t.group == "paraphrased"]
        exact = [t for t in m_trials if t.group == "exact"]
        hits = [t for t in m_trials if t.recall_hit is not None]
        summary_rows.append(
            {
                "mode": m,
                "para_pass": sum(1 for t in para if t.exact_match),
                "para_total": len(para),
                "exact_pass": sum(1 for t in exact if t.exact_match),
                "exact_total": len(exact),
                "total_pass": sum(1 for t in m_trials if t.exact_match),
                "total_trials": len(m_trials),
                "recall_hits": sum(1 for t in hits if t.recall_hit) if hits else None,
                "recall_total": len(hits) if hits else None,
                "kv_cache_mb": round(kv_sizes_mb[m], 2),
                "mean_ingest_tok_s": round(sum(ingest_speeds[m]) / len(ingest_speeds[m]), 1),
                "mean_query_ms": round(
                    sum(t.latency_ms for t in m_trials) / max(1, len(m_trials)), 1
                ),
            }
        )

    (out_dir / "unseen_paraphrase_128k.json").write_text(
        json.dumps(
            {
                "timestamp": ts,
                "commit": commit,
                "model": MODEL_ID,
                "doc_tokens": DOC_TOKENS,
                "seeds": list(SEEDS),
                "summaries": summary_rows,
                "trials": [asdict(t) for t in all_trials],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    lines = [
        "# Frozen 3-Seed Unseen Paraphrased & Exact `128K` Head-to-Head Evaluation",
        "",
        f"- **Timestamp:** {ts}",
        (
            f"- **Git commit:** `{commit}` (written and run once with `src/sgf/` frozen at "
            f"`9e33a8e`; first-run results reported verbatim)"
        ),
        f"- **Model & Hardware:** `{MODEL_ID}` (`bfloat16`, greedy) on NVIDIA RTX 4090",
        (
            f"- **Protocol:** `3` seeds (`{list(SEEDS)}`) × `6` newly authored unseen probes "
            "(`4` paraphrased zero-lexical-overlap + `2` exact update/4-hop) = "
            f"**`18` trials/mode** at `{DOC_TOKENS:,}` tokens/seed on a disjoint "
            "geophysical/botanical numbered log corpus"
        ),
        "",
        "## 1. Aggregate Summary (Equal Active Slot Budget: `1,024` Non-Anchor Slots)",
        "",
        (
            "| Mode | Paraphrased (`12`) | Exact (`6`) | Total Match (`18`) | "
            "Recall Hits (`18`) | Cache (MB) | Mean Ingest `tok/s` | Mean Query (ms) |"
        ),
        "| :--- | :---: | :---: | :---: | :---: | ---: | ---: | ---: |",
    ]
    for s in summary_rows:
        hit_s = (
            f"`{s['recall_hits']}/{s['recall_total']}`" if s["recall_hits"] is not None else "n/a"
        )
        lines.append(
            f"| `{s['mode']}` | `{s['para_pass']}/{s['para_total']}` | "
            f"`{s['exact_pass']}/{s['exact_total']}` | "
            f"**{s['total_pass']}/{s['total_trials']}** | {hit_s} | "
            f"`{s['kv_cache_mb']:.2f}` | `{s['mean_ingest_tok_s']:,.0f}` | "
            f"`{s['mean_query_ms']:.1f}` |"
        )

    lines.extend(
        [
            "",
            "## 2. Per-Category Breakdown (3 Seeds Each)",
            "",
            (
                "| Probe | Group | `stock_full_attn` | `sgf_full` (Match / Hit) | "
                "`window_equal_832_orbital` (Match / Hit) |"
            ),
            "| :--- | :--- | :---: | :---: | :---: |",
        ]
    )
    probe_names = [
        ("para_fuel_reserve", "paraphrased"),
        ("para_specimen_depth", "paraphrased"),
        ("para_curator_transfer", "paraphrased"),
        ("para_quarantine_duration", "paraphrased"),
        ("exact_update_3x", "exact"),
        ("exact_chain_4hop", "exact"),
    ]
    for pname, grp in probe_names:
        st_m = sum(
            1
            for t in all_trials
            if t.mode == "stock_full_attn" and t.name == pname and t.exact_match
        )
        sg_m = sum(
            1 for t in all_trials if t.mode == "sgf_full" and t.name == pname and t.exact_match
        )
        sg_h = sum(
            1 for t in all_trials if t.mode == "sgf_full" and t.name == pname and t.recall_hit
        )
        wn_m = sum(
            1
            for t in all_trials
            if t.mode == "window_equal_832_orbital" and t.name == pname and t.exact_match
        )
        wn_h = sum(
            1
            for t in all_trials
            if t.mode == "window_equal_832_orbital" and t.name == pname and t.recall_hit
        )
        lines.append(
            f"| `{pname}` | `{grp}` | `{st_m}/3` | `{sg_m}/3` (`{sg_h}/3`) | "
            f"`{wn_m}/3` (`{wn_h}/3`) |"
        )

    lines.extend(
        [
            "",
            "## 3. All 54 Trials",
            "",
            (
                "| Seed | Mode | Probe | Recalled Tok | Recall Hit | Expected | "
                "Model Output | Result |"
            ),
            "| ---: | :--- | :--- | ---: | :---: | :--- | :--- | :---: |",
        ]
    )
    for t in all_trials:
        out_clean = t.answer.replace("\n", " ").replace("|", "/")[:44]
        hit_s = str(t.recall_hit) if t.recall_hit is not None else "n/a"
        res_s = "**PASS**" if t.exact_match else "MISS"
        lines.append(
            f"| `{t.seed}` | `{t.mode}` | `{t.name}` | `{t.recalled_tokens}` | `{hit_s}` | "
            f"`{', '.join(t.expected)}` | `{out_clean}` | {res_s} |"
        )

    (out_dir / "unseen_paraphrase_128k_log.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(
        "\nWrote benchmarks/unseen_paraphrase_128k_log.md "
        "and benchmarks/unseen_paraphrase_128k.json"
    )


if __name__ == "__main__":
    main()
