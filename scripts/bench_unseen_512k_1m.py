"""Frozen 2-Seed Unseen 512K -> 1M Four-Mode Head-to-Head Evaluation.

Written AFTER freezing `src/sgf/` at `9e33a8e` (zero edits to `src/sgf/`).
First-run results are reported verbatim across 2 random seeds x 8 newly authored unseen
templates at BOTH 512K (524,288 tok, 2x native) and 1M (1,048,576 tok, 4x native)
= 16 trials/mode at 512K + 16 trials/mode at 1M (128 total evaluations) on a disjoint
railway/meteorology/archaeology numbered-log corpus.

Compares 4 modes:
  1. `stock_yarn_rope`           — Native Qwen3.5-0.8B full attention extended via YaRN (factor=4.0)
  2. `plain_dense_rag`           — Equal-budget 832-slot window + pasted Stage-1 retrieved text
  3. `window_equal_832_orbital`  — 0 gist + 192 recalled + 64 bridge + 768 window + Orbital KV
  4. `sgf_full`                  — 384 gist + 192 recalled + 64 bridge + 384 window + Orbital KV

Writes:
  - benchmarks/unseen_512k_1m_log.md
  - benchmarks/unseen_512k_1m.json
"""

from __future__ import annotations

import argparse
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
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from sgf.config import SGFConfig
from sgf.orbital_recall import filter_superseded_candidates
from sgf.runner import SGFRunner

MODEL_ID = "Qwen/Qwen3.5-0.8B"
LEN_512K = 524_288
LEN_1M = 1_048_576
CHUNK_SIZE = 2048
MAX_NEW_TOKENS = 48
SEEDS = (1001, 2002)

_REGIONS = (
    "Silesia",
    "Lombardy",
    "Galicia",
    "Moravia",
    "Styria",
    "Jutland",
    "Savoie",
    "Navarre",
    "Thuringia",
    "Carelia",
    "Dalmatia",
    "Pomerania",
)
_ASSETS = (
    "signal gantry",
    "culvert gauge",
    "weather mast",
    "substation relay",
    "ballast sensor",
    "viaduct pier",
    "switchboard cabinet",
    "sluice actuator",
    "telemetry pylon",
    "pump manifold",
)
_EVENTS = (
    "completed routine insulation resistance verification without anomaly",
    "reported steady voltage across the auxiliary transformer windings",
    "logged nominal vibration spectra during the morning freight schedule",
    "recorded standard humidity equilibrium inside the concrete housing",
    "verified optical fiber attenuation along the northern trunk conduit",
    "archived barometric pressure telemetry from the ridge repeater",
    "confirmed normal lubrication pressure across the gear assembly",
    "synchronized timestamp drift against the central dispatch clock",
)
_FIRST_NAMES = ("Miriam", "Tomas", "Ingrid", "Rafael", "Nora", "Viktor", "Leila", "Oskar")
_LAST_NAMES = ("Novak", "Eriksen", "Moreau", "Keller", "Alvarez", "Holst", "Richter", "Petrov")


@dataclass
class ProbeSpec:
    checkpoint: str  # "512K" | "1M"
    name: str
    group: str  # "paraphrased" | "exact"
    question: str
    expected_substrings: list[str]
    target_tokens_for_hit: list[str]
    insertions: list[tuple[int, str]]


@dataclass
class TrialResult:
    seed: int
    checkpoint: str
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
    reg = _REGIONS[idx % len(_REGIONS)]
    asset = _ASSETS[(idx // len(_REGIONS)) % len(_ASSETS)]
    ev = _EVENTS[(idx * 7 + 2) % len(_EVENTS)]
    code = 50000 + idx
    mv = rng.randint(110, 240)
    return f"Telemetry log #{code} ({reg} {asset}, {mv}V) {ev}."


def _build_seed_probes(seed: int) -> tuple[list[ProbeSpec], list[ProbeSpec]]:
    rng = random.Random(seed)

    # --- 8 Probes evaluated at 512K (planted in 24K..490K) ---
    arch_m = rng.randint(42, 185)
    serum_c = rng.randint(40, 85)
    track_n = rng.randint(5, 19)
    n1 = rng.sample(range(len(_FIRST_NAMES)), 2)
    l1 = rng.sample(range(len(_LAST_NAMES)), 2)
    dig_old = f"{_FIRST_NAMES[n1[0]]} {_LAST_NAMES[l1[0]]}"
    dig_new = f"{_FIRST_NAMES[n1[1]]} {_LAST_NAMES[l1[1]]}"
    dig_last = _LAST_NAMES[l1[1]]
    sector_n = rng.randint(12, 48)
    freq_mhz = f"{rng.randint(121, 168)}.{rng.randint(1, 9)}"
    tok512_1 = f"RLY-{rng.randint(100, 399)}"
    tok512_2 = f"RLY-{rng.randint(400, 699)}"
    tok512_3 = f"RLY-{rng.randint(700, 999)}"
    val512_chain = str(rng.randint(140000, 960000))

    d512 = sorted(rng.sample(range(24_000, 490_000, 16_000), 13))
    probes_512k = [
        ProbeSpec(
            checkpoint="512K",
            name="p512_para_bridge_clearance",
            group="paraphrased",
            question="How high is the metal span above the canyon? Reply briefly.",
            expected_substrings=[str(arch_m)],
            target_tokens_for_hit=[str(arch_m)],
            insertions=[
                (
                    d512[0],
                    f"Civil engineers measured the steel arch clearance over the gorge "
                    f"at {arch_m} meters.",
                )
            ],
        ),
        ProbeSpec(
            checkpoint="512K",
            name="p512_para_vaccine_temp",
            group="paraphrased",
            question=(
                "What sub-zero temperature is required for the freeze-dried medicine? "
                "Reply briefly."
            ),
            expected_substrings=[str(serum_c)],
            target_tokens_for_hit=[str(serum_c)],
            insertions=[
                (
                    d512[2],
                    f"Clinic pharmacists keep the lyophilized serum vial at minus {serum_c} "
                    f"degrees Celsius.",
                )
            ],
        ),
        ProbeSpec(
            checkpoint="512K",
            name="p512_para_train_platform",
            group="paraphrased",
            question=(
                "Which railway bay does the overnight Alpine train depart from? Reply briefly."
            ),
            expected_substrings=[str(track_n)],
            target_tokens_for_hit=[f"Track {track_n}"],
            insertions=[
                (
                    d512[4],
                    f"The express sleeper bound for Innsbruck boards from Track {track_n} tonight.",
                )
            ],
        ),
        ProbeSpec(
            checkpoint="512K",
            name="p512_para_excavation_lead",
            group="paraphrased",
            question="Who is now in charge of the ancient archaeological site? Reply briefly.",
            expected_substrings=[dig_last],
            target_tokens_for_hit=[dig_last],
            insertions=[
                (
                    d512[6],
                    f"Starting autumn, {dig_new} replaces {dig_old} as director of the "
                    f"bronze-age dig.",
                )
            ],
        ),
        ProbeSpec(
            checkpoint="512K",
            name="p512_para_reservoir_valve",
            group="paraphrased",
            question=(
                "Which zone's dam overflow shutter was closed ahead of snowmelt? Reply briefly."
            ),
            expected_substrings=[str(sector_n)],
            target_tokens_for_hit=[f"Sector {sector_n}"],
            insertions=[
                (
                    d512[8],
                    f"Technicians sealed the spillway intake gate in Sector {sector_n} "
                    f"before the thaw.",
                )
            ],
        ),
        ProbeSpec(
            checkpoint="512K",
            name="p512_para_radio_freq",
            group="paraphrased",
            question=(
                "What broadcast band do search aircraft listen to for mayday signals? "
                "Reply briefly."
            ),
            expected_substrings=[freq_mhz],
            target_tokens_for_hit=[freq_mhz],
            insertions=[
                (
                    d512[10],
                    f"Rescue helicopters monitor emergency distress calls on {freq_mhz} megahertz.",
                )
            ],
        ),
        ProbeSpec(
            checkpoint="512K",
            name="p512_exact_update_3x",
            group="exact",
            question=(
                "What is the current access_token of Relay-9? Reply with only the latest code."
            ),
            expected_substrings=[tok512_3],
            target_tokens_for_hit=[tok512_3],
            insertions=[
                (d512[1], f"Status bulletin: the access_token of Relay-9 is {tok512_1}."),
                (d512[5], f"Status bulletin: the access_token of Relay-9 is {tok512_2}."),
                (d512[11], f"Status bulletin: the access_token of Relay-9 is {tok512_3}."),
            ],
        ),
        ProbeSpec(
            checkpoint="512K",
            name="p512_exact_chain_4hop",
            group="exact",
            question="What is the numeric value of node_a4? Reply with only the number.",
            expected_substrings=[val512_chain],
            target_tokens_for_hit=[val512_chain],
            insertions=[
                (d512[3], f"Signal trace: node_a1 = {val512_chain}."),
                (d512[7], "Signal trace: node_a2 = node_a1."),
                (d512[9], "Signal trace: node_a3 = node_a2."),
                (d512[12], "Signal trace: node_a4 = node_a3."),
            ],
        ),
    ]

    # --- 8 Probes evaluated at 1M (spanning 45K..980K, including ~1M-ago needles) ---
    tunnel_km = rng.randint(14, 58)
    cycles = rng.randint(2400, 7800)
    miles = rng.randint(18, 44)
    n2 = rng.sample(range(len(_FIRST_NAMES)), 2)
    l2 = rng.sample(range(len(_LAST_NAMES)), 2)
    dean_old = f"{_FIRST_NAMES[n2[0]]} {_LAST_NAMES[l2[0]]}"
    dean_new = f"{_FIRST_NAMES[n2[1]]} {_LAST_NAMES[l2[1]]}"
    dean_last = _LAST_NAMES[l2[1]]
    humid_pct = rng.randint(12, 34)
    lift_tonnes = rng.randint(65, 290)
    tok1m_1 = f"BCN-{rng.randint(100, 399)}"
    tok1m_2 = f"BCN-{rng.randint(400, 699)}"
    tok1m_3 = f"BCN-{rng.randint(700, 999)}"
    val1m_chain = str(rng.randint(140000, 960000))

    probes_1m = [
        ProbeSpec(
            checkpoint="1M",
            name="p1m_para_tunnel_length",
            group="paraphrased",
            question="How long is the underground rock passage for trains? Reply briefly.",
            expected_substrings=[str(tunnel_km)],
            target_tokens_for_hit=[f"{tunnel_km} kilometers"],
            insertions=[
                (
                    45_000,
                    f"Surveyors bored the granite railway tunnel to a total length of "
                    f"{tunnel_km} kilometers.",
                )
            ],
        ),
        ProbeSpec(
            checkpoint="1M",
            name="p1m_para_battery_cycles",
            group="paraphrased",
            question="How many times can the experimental power pack be refilled? Reply briefly.",
            expected_substrings=[str(cycles)],
            target_tokens_for_hit=[str(cycles)],
            insertions=[
                (
                    165_000,
                    f"Lab testing rated the solid-state sodium cell for {cycles} recharge cycles.",
                )
            ],
        ),
        ProbeSpec(
            checkpoint="1M",
            name="p1m_para_lighthouse_range",
            group="paraphrased",
            question="How far across the ocean is the coastal beacon visible? Reply briefly.",
            expected_substrings=[str(miles)],
            target_tokens_for_hit=[f"{miles} nautical"],
            insertions=[
                (
                    315_000,
                    f"The Fresnel lens atop Cape Wrath projects its beam {miles} nautical "
                    f"miles seaward.",
                )
            ],
        ),
        ProbeSpec(
            checkpoint="1M",
            name="p1m_para_dean_appointment",
            group="paraphrased",
            question=(
                "Who is taking over leadership of the sound-science department? Reply briefly."
            ),
            expected_substrings=[dean_last],
            target_tokens_for_hit=[dean_last],
            insertions=[
                (
                    565_000,
                    f"Next semester, {dean_new} succeeds {dean_old} as chair of the "
                    f"acoustics faculty.",
                )
            ],
        ),
        ProbeSpec(
            checkpoint="1M",
            name="p1m_para_seed_humidity",
            group="paraphrased",
            question=(
                "What moisture level is kept inside the heritage grain storage room? Reply briefly."
            ),
            expected_substrings=[str(humid_pct)],
            target_tokens_for_hit=[f"{humid_pct} percent"],
            insertions=[
                (
                    715_000,
                    f"Agronomists maintain the heirloom barley vault at {humid_pct} percent "
                    f"relative humidity.",
                )
            ],
        ),
        ProbeSpec(
            checkpoint="1M",
            name="p1m_para_crane_load",
            group="paraphrased",
            question=(
                "What is the heaviest cargo weight the harbor crane can safely raise? "
                "Reply briefly."
            ),
            expected_substrings=[str(lift_tonnes)],
            target_tokens_for_hit=[f"{lift_tonnes} tonnes"],
            insertions=[
                (
                    865_000,
                    f"Inspectors certified the gantry hoist on Dock West for a maximum lift of "
                    f"{lift_tonnes} tonnes.",
                )
            ],
        ),
        ProbeSpec(
            checkpoint="1M",
            name="p1m_exact_update_3x",
            group="exact",
            question=(
                "What is the current routing_pin of Beacon-4? Reply with only the latest code."
            ),
            expected_substrings=[tok1m_3],
            target_tokens_for_hit=[tok1m_3],
            insertions=[
                (125_000, f"Status bulletin: the routing_pin of Beacon-4 is {tok1m_1}."),
                (545_000, f"Status bulletin: the routing_pin of Beacon-4 is {tok1m_2}."),
                (925_000, f"Status bulletin: the routing_pin of Beacon-4 is {tok1m_3}."),
            ],
        ),
        ProbeSpec(
            checkpoint="1M",
            name="p1m_exact_chain_4hop",
            group="exact",
            question="What is the numeric value of reg_x4? Reply with only the number.",
            expected_substrings=[val1m_chain],
            target_tokens_for_hit=[val1m_chain],
            insertions=[
                (85_000, f"Signal trace: reg_x1 = {val1m_chain}."),
                (345_000, "Signal trace: reg_x2 = reg_x1."),
                (645_000, "Signal trace: reg_x3 = reg_x2."),
                (945_000, "Signal trace: reg_x4 = reg_x3."),
            ],
        ),
    ]
    return probes_512k, probes_1m


def _build_1m_doc_ids(
    tokenizer: Any,
    probes_512k: list[ProbeSpec],
    probes_1m: list[ProbeSpec],
    seed: int,
) -> list[int]:
    rng = random.Random(seed + 4242)
    insertions: list[tuple[int, str]] = []
    for p in probes_512k + probes_1m:
        insertions.extend(p.insertions)
    insertions.sort(key=lambda x: x[0])

    header = (
        "<|im_start|>system\n"
        "You are a concise infrastructure & science log assistant. Answer using only facts "
        "from the provided logbook.<|im_end|>\n"
        "<|im_start|>user\n"
        "Continental Infrastructure & Science Telemetry Logbook.\n\n"
    )
    ids: list[int] = list(tokenizer.encode(header, add_special_tokens=False))
    ins_idx = 0
    line_idx = 0
    while len(ids) < LEN_1M:
        while ins_idx < len(insertions) and len(ids) >= insertions[ins_idx][0]:
            ids.extend(
                tokenizer.encode("\n" + insertions[ins_idx][1] + "\n", add_special_tokens=False)
            )
            ins_idx += 1
        ids.extend(
            tokenizer.encode(_build_filler_line(line_idx, rng) + "\n", add_special_tokens=False)
        )
        line_idx += 1
    return ids[:LEN_1M]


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
    """Zero-copy slice restore for 12 GB 1M KV cache + clone restore for DeltaNet states."""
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
            lo.keys = lo.keys[:, :, :seq_len, :]
            lo.values = lo.values[:, :, :seq_len, :]


def _stock_kv_mb(cache: DynamicCache) -> float:
    kv_bytes = 0
    for layer_obj in cache.layers:
        lo: Any = layer_obj
        if hasattr(lo, "keys") and lo.keys is not None:
            kv_bytes += int(lo.keys.numel() * lo.keys.element_size())
            kv_bytes += int(lo.values.numel() * lo.values.element_size())
    return kv_bytes / (1024**2)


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
    del out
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
        del out
        cur_pos += 1
    return str(tokenizer.decode(gen, skip_special_tokens=True)).strip()


@torch.no_grad()
def _eval_sgf_probes(
    runner: SGFRunner,
    tokenizer: Any,
    snap: dict[str, Any],
    probes: list[ProbeSpec],
    seed: int,
    mode_name: str,
    device: torch.device,
    use_prompt_rag: bool = False,
) -> list[TrialResult]:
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
        if use_prompt_rag:
            runner.cache.clear_recalled_pool()
            pasted_lines: list[str] = []
            used_toks = 0
            for rec, _sc in cands:
                t_ids = tokenizer.encode(rec.statement_text, add_special_tokens=False)
                if used_toks + len(t_ids) > runner.config.recalled_max and pasted_lines:
                    break
                pasted_lines.append(f"- {rec.statement_text}")
                used_toks += len(t_ids)
            rec_toks = used_toks
            rec_blob = " ".join(pasted_lines).lower()
            hit = all(t.lower() in rec_blob for t in p.target_tokens_for_hit)
            rag_q = (
                "Relevant excerpts:\n"
                + ("\n".join(pasted_lines) if pasted_lines else "(none)")
                + f"\n\n{p.question}"
            )
            runner.feed_chunks(_wrap_chat_query(rag_q), chunk_size=512, ingest_to_store=False)
        else:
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
                checkpoint=p.checkpoint,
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
            f"  [S={seed}][{p.checkpoint:4s}][{mode_name:24s}][{p.name:26s}] "
            f"hit={str(hit):5s} match={str(ok):5s} rec={rec_toks:3d} ans={ans[:40]!r}"
        )
    _restore_sgf(runner, snap)
    return results


@torch.no_grad()
def _run_stock_yarn(
    tokenizer: Any,
    seed_data: list[tuple[int, list[int], list[ProbeSpec], list[ProbeSpec]]],
    device: torch.device,
) -> tuple[list[TrialResult], dict[str, dict[str, float]]]:
    print("\n=== Mode 1: stock_yarn_rope (YaRN factor=4.0, 512K -> 1M) ===")
    cfg = AutoConfig.from_pretrained(MODEL_ID)
    tc = cfg.get_text_config()
    tc.rope_parameters = {
        **tc.rope_parameters,
        "rope_type": "yarn",
        "factor": 4.0,
        "original_max_position_embeddings": 262_144,
    }
    tc.max_position_embeddings = LEN_1M
    model: Any = AutoModelForCausalLM.from_pretrained(MODEL_ID, config=cfg, dtype=torch.bfloat16)
    model = model.to(device).eval()

    trials: list[TrialResult] = []
    stats: dict[str, dict[str, float]] = {
        "512K": {"kv_mb": 0.0, "peak_mb": 0.0, "tok_s": 0.0},
        "1M": {"kv_mb": 0.0, "peak_mb": 0.0, "tok_s": 0.0},
    }
    tok_s_512: list[float] = []
    tok_s_1m: list[float] = []

    for seed, doc_ids, p512, p1m in seed_data:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        cache = DynamicCache(config=model.config)

        t0 = time.perf_counter()
        for start in range(0, LEN_512K, CHUNK_SIZE):
            chunk = doc_ids[start : start + CHUNK_SIZE]
            inp = torch.tensor([chunk], dtype=torch.long, device=device)
            pos = torch.arange(start, start + len(chunk), dtype=torch.long, device=device)
            _ = model(
                input_ids=inp, position_ids=pos.unsqueeze(0), past_key_values=cache, use_cache=True
            )
        torch.cuda.synchronize(device)
        dt_512 = time.perf_counter() - t0
        tok_s_512.append(LEN_512K / dt_512)
        stats["512K"]["kv_mb"] = _stock_kv_mb(cache)
        stats["512K"]["peak_mb"] = max(
            stats["512K"]["peak_mb"], torch.cuda.max_memory_allocated(device) / (1024**2)
        )
        print(
            f"  [Seed {seed}][512K] YaRN prefill {dt_512:.1f}s ({LEN_512K / dt_512:,.0f} tok/s), "
            f"KV={stats['512K']['kv_mb']:.1f}MB, peak={stats['512K']['peak_mb']:.1f}MB"
        )

        snap512 = _snapshot_stock(cache, LEN_512K)
        for p in p512:
            _restore_stock(cache, snap512)
            q_ids = list(tokenizer.encode(_wrap_chat_query(p.question), add_special_tokens=False))
            tq = time.perf_counter()
            ans = _greedy_stock(model, tokenizer, cache, q_ids, LEN_512K, MAX_NEW_TOKENS, device)
            torch.cuda.synchronize(device)
            lat_ms = (time.perf_counter() - tq) * 1000.0
            ok = _check_match(ans, p.expected_substrings)
            trials.append(
                TrialResult(
                    seed=seed,
                    checkpoint="512K",
                    mode="stock_yarn_rope",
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
                f"  [S={seed}][512K][stock_yarn_rope         ][{p.name:26s}] "
                f"match={str(ok):5s} ans={ans[:40]!r}"
            )
        _restore_stock(cache, snap512)
        del snap512

        # Continue streaming 512K -> 1M (use 512-tok chunks to keep 4D SDPA mask <= 1 GB)
        oom_1m = False
        t1 = time.perf_counter()
        try:
            for start in range(LEN_512K, LEN_1M, 512):
                chunk = doc_ids[start : start + 512]
                inp = torch.tensor([chunk], dtype=torch.long, device=device)
                pos = torch.arange(start, start + len(chunk), dtype=torch.long, device=device)
                _ = model(
                    input_ids=inp,
                    position_ids=pos.unsqueeze(0),
                    past_key_values=cache,
                    use_cache=True,
                )
                if (start - LEN_512K) % 131_072 == 0 and start > LEN_512K:
                    torch.cuda.empty_cache()
            torch.cuda.synchronize(device)
        except torch.OutOfMemoryError as exc:
            oom_1m = True
            print(f"  [Seed {seed}][1M  ] stock_yarn_rope OOM on 24GB GPU: {exc}")
            for p in p1m:
                trials.append(
                    TrialResult(
                        seed=seed,
                        checkpoint="1M",
                        mode="stock_yarn_rope",
                        name=p.name,
                        group=p.group,
                        recall_hit=None,
                        recalled_tokens=0,
                        exact_match=False,
                        expected=p.expected_substrings,
                        answer="CUDA_OOM",
                        latency_ms=0.0,
                    )
                )

        if not oom_1m:
            dt_1m = dt_512 + (time.perf_counter() - t1)
            tok_s_1m.append(LEN_1M / dt_1m)
            stats["1M"]["kv_mb"] = _stock_kv_mb(cache)
            stats["1M"]["peak_mb"] = max(
                stats["1M"]["peak_mb"], torch.cuda.max_memory_allocated(device) / (1024**2)
            )
            print(
                f"  [Seed {seed}][1M  ] YaRN prefill {dt_1m:.1f}s ({LEN_1M / dt_1m:,.0f} tok/s), "
                f"KV={stats['1M']['kv_mb']:.1f}MB, peak={stats['1M']['peak_mb']:.1f}MB"
            )

            snap1m = _snapshot_stock(cache, LEN_1M)
            for p in p1m:
                _restore_stock(cache, snap1m)
                q_ids = list(
                    tokenizer.encode(_wrap_chat_query(p.question), add_special_tokens=False)
                )
                tq = time.perf_counter()
                ans = _greedy_stock(model, tokenizer, cache, q_ids, LEN_1M, MAX_NEW_TOKENS, device)
                torch.cuda.synchronize(device)
                lat_ms = (time.perf_counter() - tq) * 1000.0
                ok = _check_match(ans, p.expected_substrings)
                trials.append(
                    TrialResult(
                        seed=seed,
                        checkpoint="1M",
                        mode="stock_yarn_rope",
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
                    f"  [S={seed}][1M  ][stock_yarn_rope         ][{p.name:26s}] "
                    f"match={str(ok):5s} ans={ans[:40]!r}"
                )
            del snap1m
        del cache
        gc.collect()
        torch.cuda.empty_cache()

    stats["512K"]["tok_s"] = sum(tok_s_512) / max(1, len(tok_s_512))
    stats["1M"]["tok_s"] = sum(tok_s_1m) / max(1, len(tok_s_1m)) if tok_s_1m else 0.0
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return trials, stats


@torch.no_grad()
def _run_sgf_and_window(
    model_id: str,
    tokenizer: Any,
    seed_data: list[tuple[int, list[int], list[ProbeSpec], list[ProbeSpec]]],
    device: torch.device,
    only_512k: bool = False,
) -> tuple[list[TrialResult], dict[str, dict[str, dict[str, float]]]]:
    model: Any = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
    model = model.to(device).eval()

    trials: list[TrialResult] = []
    all_stats: dict[str, dict[str, dict[str, float]]] = {}

    mode_specs = [
        ("sgf_full", SGFConfig(enable_gist=True, enable_orbital=True), False),
        (
            "window_equal_832_orbital",
            SGFConfig(
                n_wells=1,
                recalled_max=192,
                bridge_size=64,
                window_size=768,
                enable_gist=False,
                enable_orbital=True,
            ),
            True,  # also evaluate plain_dense_rag on the exact same ingested state
        ),
    ]

    for mode_name, cfg, also_rag in mode_specs:
        print(f"\n=== Mode: {mode_name} (512K -> 1M) ===")
        st: dict[str, dict[str, float]] = {
            "512K": {"kv_mb": 0.0, "peak_mb": 0.0, "tok_s": 0.0},
            "1M": {"kv_mb": 0.0, "peak_mb": 0.0, "tok_s": 0.0},
        }
        tps_512: list[float] = []
        tps_1m: list[float] = []

        for seed, doc_ids, p512, p1m in seed_data:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            runner = SGFRunner(
                model, tokenizer, sgf_config=cfg, device=device, dtype=torch.bfloat16
            )

            text_first = str(tokenizer.decode(doc_ids[:LEN_512K], skip_special_tokens=False))
            text_second = str(tokenizer.decode(doc_ids[LEN_512K:LEN_1M], skip_special_tokens=False))

            t0 = time.perf_counter()
            runner.feed_chunks(
                text_first, chunk_size=CHUNK_SIZE, ingest_to_store=True, track_word_freq=False
            )
            torch.cuda.synchronize(device)
            dt_512 = time.perf_counter() - t0
            tps_512.append(runner.cache.total_tokens / dt_512)
            st["512K"]["kv_mb"] = runner.cache.resident_bytes() / (1024**2)
            st["512K"]["peak_mb"] = max(
                st["512K"]["peak_mb"], torch.cuda.max_memory_allocated(device) / (1024**2)
            )
            print(
                f"  [Seed {seed}][512K] {mode_name} {dt_512:.1f}s "
                f"({runner.cache.total_tokens / dt_512:,.0f} tok/s), "
                f"records={len(runner.store.meta)}, KV={st['512K']['kv_mb']:.2f}MB"
            )

            snap512 = _snapshot_sgf(runner)
            trials.extend(
                _eval_sgf_probes(runner, tokenizer, snap512, p512, seed, mode_name, device, False)
            )
            if also_rag:
                trials.extend(
                    _eval_sgf_probes(
                        runner, tokenizer, snap512, p512, seed, "plain_dense_rag", device, True
                    )
                )
            del snap512

            if not only_512k:
                t1 = time.perf_counter()
                runner.feed_chunks(
                    text_second, chunk_size=CHUNK_SIZE, ingest_to_store=True, track_word_freq=False
                )
                torch.cuda.synchronize(device)
                dt_1m = dt_512 + (time.perf_counter() - t1)
                tps_1m.append(runner.cache.total_tokens / dt_1m)
                st["1M"]["kv_mb"] = runner.cache.resident_bytes() / (1024**2)
                st["1M"]["peak_mb"] = max(
                    st["1M"]["peak_mb"], torch.cuda.max_memory_allocated(device) / (1024**2)
                )
                print(
                    f"  [Seed {seed}][1M  ] {mode_name} {dt_1m:.1f}s "
                    f"({runner.cache.total_tokens / dt_1m:,.0f} tok/s), "
                    f"records={len(runner.store.meta)}, KV={st['1M']['kv_mb']:.2f}MB"
                )

                snap1m = _snapshot_sgf(runner)
                trials.extend(
                    _eval_sgf_probes(runner, tokenizer, snap1m, p1m, seed, mode_name, device, False)
                )
                if also_rag:
                    trials.extend(
                        _eval_sgf_probes(
                            runner, tokenizer, snap1m, p1m, seed, "plain_dense_rag", device, True
                        )
                    )
                del snap1m
            runner.close()
            del runner
            gc.collect()
            torch.cuda.empty_cache()

        st["512K"]["tok_s"] = sum(tps_512) / max(1, len(tps_512))
        st["1M"]["tok_s"] = sum(tps_1m) / max(1, len(tps_1m)) if tps_1m else 0.0
        all_stats[mode_name] = st
        if also_rag:
            all_stats["plain_dense_rag"] = st

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return trials, all_stats


def _write_reports(
    commit: str,
    model_id: str,
    seeds: tuple[int, ...],
    checkpoints: tuple[str, ...],
    modes: tuple[str, ...],
    out_prefix: str,
    trials: list[TrialResult],
    stats_by_mode: dict[str, dict[str, dict[str, float]]],
) -> None:
    out_dir = Path(__file__).resolve().parents[1] / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")

    summary_rows: list[dict[str, Any]] = []
    for ckpt in checkpoints:
        for m in modes:
            sub = [t for t in trials if t.checkpoint == ckpt and t.mode == m]
            para = [t for t in sub if t.group == "paraphrased"]
            exact = [t for t in sub if t.group == "exact"]
            hits = [t for t in sub if t.recall_hit is not None]
            st = stats_by_mode[m][ckpt]
            summary_rows.append(
                {
                    "checkpoint": ckpt,
                    "mode": m,
                    "para_pass": sum(1 for t in para if t.exact_match),
                    "para_total": len(para),
                    "exact_pass": sum(1 for t in exact if t.exact_match),
                    "exact_total": len(exact),
                    "total_pass": sum(1 for t in sub if t.exact_match),
                    "total_trials": len(sub),
                    "recall_hits": sum(1 for t in hits if t.recall_hit) if hits else None,
                    "recall_total": len(hits) if hits else None,
                    "kv_cache_mb": round(st["kv_mb"], 2),
                    "peak_vram_mb": round(st["peak_mb"], 1),
                    "ingest_tok_s": round(st["tok_s"], 1),
                    "mean_query_ms": round(sum(t.latency_ms for t in sub) / max(1, len(sub)), 1),
                }
            )

    (out_dir / f"{out_prefix}.json").write_text(
        json.dumps(
            {
                "timestamp": ts,
                "commit": commit,
                "model": model_id,
                "seeds": list(seeds),
                "checkpoints": list(checkpoints),
                "summaries": summary_rows,
                "trials": [asdict(t) for t in trials],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    n_per_ckpt = len(seeds) * 8
    n_para = len(seeds) * 6
    n_exact = len(seeds) * 2
    ckpt_label = " → ".join(checkpoints)
    lines = [
        f"# Frozen {len(seeds)}-Seed Unseen `{ckpt_label}` Head-to-Head (`{model_id}`)",
        "",
        f"- **Timestamp:** {ts}",
        (
            f"- **Git commit:** `{commit}` (run with `src/sgf/` frozen at "
            "`9e33a8e`; first-run results reported verbatim)"
        ),
        f"- **Model & Hardware:** `{model_id}` (`bfloat16`, greedy) on NVIDIA RTX 4090 (`24 GB`)",
        (
            f"- **Protocol:** `{len(seeds)}` seeds (`{list(seeds)}`) × `8` unseen templates "
            f"(`6` paraphrased zero-lexical-overlap + `2` exact update/4-hop) at "
            f"**`{ckpt_label}`** = **`{n_per_ckpt}` trials/mode per checkpoint "
            f"(`{len(trials)}` total evaluations)**"
        ),
        "",
        f"## 1. Aggregate Summary (`{ckpt_label}`)",
        "",
        (
            f"| Checkpoint | Mode | Paraphrased (`{n_para}`) | Exact (`{n_exact}`) | "
            f"Total Match (`{n_per_ckpt}`) | Recall Hits (`{n_per_ckpt}`) | "
            "KV Cache (MB) | Peak VRAM (MB) | Ingest `tok/s` | Mean Query (ms) |"
        ),
        "| :---: | :--- | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: |",
    ]
    for s in summary_rows:
        hit_s = (
            f"`{s['recall_hits']}/{s['recall_total']}`" if s["recall_hits"] is not None else "n/a"
        )
        lines.append(
            f"| **{s['checkpoint']}** | `{s['mode']}` | `{s['para_pass']}/{s['para_total']}` | "
            f"`{s['exact_pass']}/{s['exact_total']}` | "
            f"**{s['total_pass']}/{s['total_trials']}** | {hit_s} | "
            f"`{s['kv_cache_mb']:,.2f}` | `{s['peak_vram_mb']:,.1f}` | "
            f"`{s['ingest_tok_s']:,.0f}` | `{s['mean_query_ms']:.1f}` |"
        )

    lines.extend(
        [
            "",
            f"## 2. All {len(trials)} Trials",
            "",
            (
                "| Seed | Ckpt | Mode | Probe | Recalled Tok | Recall Hit | Expected | "
                "Model Output | Result |"
            ),
            "| ---: | :---: | :--- | :--- | ---: | :---: | :--- | :--- | :---: |",
        ]
    )
    for t in trials:
        out_clean = t.answer.replace("\n", " ").replace("|", "/")[:42]
        hit_s = str(t.recall_hit) if t.recall_hit is not None else "n/a"
        res_s = "**PASS**" if t.exact_match else "MISS"
        lines.append(
            f"| `{t.seed}` | `{t.checkpoint}` | `{t.mode}` | `{t.name}` | `{t.recalled_tokens}` | "
            f"`{hit_s}` | `{', '.join(t.expected)}` | `{out_clean}` | {res_s} |"
        )

    (out_dir / f"{out_prefix}_log.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nWrote benchmarks/{out_prefix}_log.md and benchmarks/{out_prefix}.json")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=MODEL_ID)
    parser.add_argument("--seeds", type=str, default="1001,2002")
    parser.add_argument("--only-512k", action="store_true")
    parser.add_argument("--skip-yarn", action="store_true")
    parser.add_argument("--out-prefix", type=str, default="unseen_512k_1m")
    args = parser.parse_args()

    model_id: str = args.model
    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    only_512k: bool = args.only_512k
    skip_yarn: bool = args.skip_yarn

    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    seed_data: list[tuple[int, list[int], list[ProbeSpec], list[ProbeSpec]]] = []
    for seed in seeds:
        p512, p1m = _build_seed_probes(seed)
        doc_ids = _build_1m_doc_ids(tokenizer, p512, p1m, seed)
        seed_data.append((seed, doc_ids, p512, p1m))
        print(f"Prepared Seed {seed}: {len(doc_ids):,} tokens (8 probes @ 512K, 8 probes @ 1M)")

    all_trials: list[TrialResult] = []
    all_stats: dict[str, dict[str, dict[str, float]]] = {}
    modes: list[str] = []
    if not skip_yarn:
        yarn_trials, yarn_stats = _run_stock_yarn(tokenizer, seed_data, device)
        all_trials.extend(yarn_trials)
        all_stats["stock_yarn_rope"] = yarn_stats
        modes.append("stock_yarn_rope")

    sgf_trials, sgf_stats = _run_sgf_and_window(
        model_id, tokenizer, seed_data, device, only_512k=only_512k
    )
    all_trials.extend(sgf_trials)
    all_stats.update(sgf_stats)
    modes.extend(["plain_dense_rag", "window_equal_832_orbital", "sgf_full"])

    checkpoints = ("512K",) if only_512k else ("512K", "1M")
    _write_reports(
        _git_head(),
        model_id,
        seeds,
        checkpoints,
        tuple(modes),
        args.out_prefix,
        all_trials,
        all_stats,
    )


if __name__ == "__main__":
    main()
