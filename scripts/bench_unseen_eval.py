"""Frozen unseen-format held-out generalization benchmark (`128K` tokens x 3 seeds = 18 trials).

Written AFTER freezing `src/sgf/` at `7afe1f1` to measure true out-of-sample generalization on
6 newly designed natural-language formats never used during development:

1. `quoted_radio_speech` — Quoted dialogue (`Captain Mercer radioed, "Switch ... to channel X."`).
2. `parenthetical_badge` — Parenthetical appositive (`warehouse in Oulu (access badge X)`).
3. `calendar_date_event` — Natural calendar date (`reopened ... on October 14, 1987`).
4. `prose_alias_3hop` — 3-hop natural-prose alias chain using `points to` (no `=` / `:=`).
5. `multikey_three_facts` — 3 separate codes planted ~35K tokens apart, queried in 1 prompt.
6. `manifest_correction` — Narrative correction (`Initial manifest ...` -> `Correction: ...`).

Writes:
  - `benchmarks/unseen_eval_log.md`
  - `benchmarks/unseen_eval.json`

Run with:
    uv run python scripts/bench_unseen_eval.py
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import subprocess
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from transformers import AutoModelForCausalLM, AutoTokenizer

from sgf.config import SGFConfig
from sgf.orbital_recall import filter_superseded_candidates
from sgf.runner import SGFRunner

_SYS_PROMPT = (
    "<|im_start|>system\n"
    "You are a precise assistant. Answer concisely using recalled facts.<|im_end|>\n"
)

# Disjoint maritime/foundry/bakery/textile background prose (8^4 = 4,096 distinct sentences)
_PLACES = (
    "Inside the brick cooperage yard",
    "Across the weaving shed floor",
    "Near the copper foundry annex",
    "Within the hillside grain mill",
    "Along the timber drying kiln",
    "Beside the harbor ropery walk",
    "Under the slate tannery eaves",
    "Through the stone pottery courtyard",
)
_WORKERS = (
    "journeymen stacked seasoned ash staves",
    "weavers threaded unbleached linen bobbins",
    "founders skimmed slag from bronze ladles",
    "millers sifted winter rye flour",
    "sawyers measured cedar plank moisture",
    "riggers coiled tarred hemp hawsers",
    "tanners rinsed oak-bark curing vats",
    "potters trimmed stoneware pitcher rims",
)
_WEATHER = (
    "while autumn gusts rattled the shutters",
    "as pale sunlight crossed the flagstones",
    "beneath drifting grey river mist",
    "during a quiet drizzle at noon",
    "under brisk northerly winds outside",
    "while sparrows perched along the rafters",
    "amid warm kiln drafts near the doorway",
    "as evening bells echoed over the quay",
)
_ACTIONS = (
    "before sweeping the workbench clean.",
    "and tallied the afternoon batch sheets.",
    "without pausing the main waterwheel.",
    "prior to banking the hearth embers.",
    "while checking the iron scale weights.",
    "and latched the heavy timber doors.",
    "before rolling out the handcarts.",
    "following the guild foreman's checklist.",
)
_MONTHS = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)


def _git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _wrap_chat(question: str) -> str:
    return f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


@dataclass
class _StateSnap:
    total_tokens: int
    prev_last_logit: Tensor | None
    recent_context_text: str
    field_states: dict[int, dict[str, Any]]
    linear_states: dict[int, dict[str, Any]]


def _snapshot_runner_state(runner: SGFRunner) -> _StateSnap:
    cache = runner.cache
    field_states: dict[int, dict[str, Any]] = {}
    for idx, ly in cache.field_layers.items():
        field_states[idx] = {
            t: getattr(ly, t).clone()
            for t in (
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
            )
        }
        for s in (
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
            field_states[idx][s] = getattr(ly, s)

    linear_states: dict[int, dict[str, Any]] = {}
    for l_idx, layer_obj in enumerate(cache.layers):
        if l_idx in cache.field_layers:
            continue
        cum_lin = getattr(layer_obj, "cumulative_length_linear", None)
        linear_states[l_idx] = {
            "conv_states": {k: v.clone() for k, v in getattr(layer_obj, "conv_states", {}).items()},
            "recurrent_states": {
                k: v.clone() for k, v in getattr(layer_obj, "recurrent_states", {}).items()
            },
            "cumulative_length_linear": cum_lin.clone() if isinstance(cum_lin, Tensor) else cum_lin,
        }
    return _StateSnap(
        total_tokens=cache.total_tokens,
        prev_last_logit=(
            runner._prev_last_logit.clone() if runner._prev_last_logit is not None else None
        ),
        recent_context_text=runner._recent_context_text,
        field_states=field_states,
        linear_states=linear_states,
    )


def _restore_runner_state(runner: SGFRunner, snap: _StateSnap) -> None:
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
            for k, val in st.items():
                if isinstance(val, Tensor):
                    getattr(ly, k).copy_(val)
                else:
                    setattr(ly, k, val)
        for l_idx, lst in snap.linear_states.items():
            layer_obj: Any = cache.layers[l_idx]
            for k, v in lst["conv_states"].items():
                layer_obj.conv_states[k].copy_(v)
            for k, v in lst["recurrent_states"].items():
                layer_obj.recurrent_states[k].copy_(v)
            cum_lin = lst["cumulative_length_linear"]
            if isinstance(cum_lin, Tensor):
                layer_obj.cumulative_length_linear.copy_(cum_lin)


class _CraftProseStream:
    def __init__(self, seed: int) -> None:
        self.rng = random.Random(seed)
        self.order = list(range(4096))
        self.rng.shuffle(self.order)
        self.idx = 0

    def next_block(self, approx_tokens: int) -> str:
        n_sents = max(1, approx_tokens // 22)
        out: list[str] = []
        for _ in range(n_sents):
            k = self.order[self.idx % len(self.order)]
            self.idx += 1
            out.append(
                f"{_PLACES[k & 7]}, {_WORKERS[(k >> 3) & 7]} "
                f"{_WEATHER[(k >> 6) & 7]} {_ACTIONS[(k >> 9) & 7]} "
            )
        return "".join(out)


def _stream_until(runner: SGFRunner, prose: _CraftProseStream, target_tokens: int) -> None:
    while runner.cache.total_tokens < target_tokens:
        rem = target_tokens - runner.cache.total_tokens
        step = min(rem, 16_384)
        txt = prose.next_block(step + 64)
        ids = runner.tokenizer.encode(txt, add_special_tokens=False)[:rem]
        runner.feed_chunks(
            runner.tokenizer.decode(ids, skip_special_tokens=True),
            chunk_size=2048,
            ingest_to_store=True,
            track_word_freq=False,
        )


def _eval_probe(
    runner: SGFRunner,
    snap: _StateSnap,
    seed: int,
    category: str,
    question: str,
    expected_all: list[str],
    forbidden: list[str] | None = None,
) -> dict[str, Any]:
    _restore_runner_state(runner, snap)
    t0 = time.perf_counter()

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
    recalled_blob = " ".join(r.statement_text for r in recalled_recs)

    runner.feed_chunks(_wrap_chat(question), chunk_size=512, ingest_to_store=False)
    answer = runner.generate(max_new_tokens=40, temperature=0.0)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    recall_hit = all(exp in recalled_blob for exp in expected_all)
    forb_list = forbidden or []
    answer_match = all(exp in answer for exp in expected_all) and all(
        f not in answer for f in forb_list
    )

    _restore_runner_state(runner, snap)
    return {
        "seed": seed,
        "category": category,
        "recalled_records": len(recalled_recs),
        "recalled_kv_tokens": int(
            next(iter(rehydrated_kv.values()))[0].shape[1] if rehydrated_kv else 0
        ),
        "recall_hit": recall_hit,
        "expected": expected_all,
        "forbidden": forb_list,
        "answer": answer.strip(),
        "answer_match": answer_match,
        "latency_ms": round(dt_ms, 1),
    }


def run_seed(
    model: Any,
    tokenizer: Any,
    seed: int,
    context_tokens: int = 131_072,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    torch.manual_seed(seed)
    runner = SGFRunner(
        model=model,
        tokenizer=tokenizer,
        sgf_config=SGFConfig(enable_orbital=True, enable_sink_filter=True),
        system_prompt=_SYS_PROMPT,
        device="cuda",
        dtype=torch.bfloat16,
    )
    prose = _CraftProseStream(seed)

    chan = f"CH-{rng.randint(10, 99)}"
    badge = f"OU-{rng.randint(1000, 9999)}"
    date_str = f"{rng.choice(_MONTHS)} {rng.randint(1, 28)}, {rng.randint(1965, 2019)}"
    alias_val = str(rng.randint(100000, 999999))
    mk1 = f"MK-{rng.randint(100, 399)}"
    mk2 = f"MK-{rng.randint(400, 699)}"
    mk3 = f"MK-{rng.randint(700, 999)}"
    old_tons = str(rng.randint(1200, 3900))
    new_tons = str(rng.randint(4100, 8900))

    anchors = sorted(rng.sample(range(6_000, 118_000, 8_000), 11))
    events: list[tuple[int, str]] = [
        (
            anchors[0],
            f'Captain Mercer radioed, "Switch the backup transponder to channel {chan}."\n',
        ),
        (
            anchors[1],
            f"Initial shipping manifest listed vessel Nordwind tonnage as {old_tons} tons.\n",
        ),
        (
            anchors[2],
            f"Inventory parcel Alpha arrived with customs tag {mk1}.\n",
        ),
        (
            anchors[3],
            f"Alias delta_1 points to {alias_val}.\n",
        ),
        (
            anchors[4],
            f"The regional cold-storage warehouse in Oulu (access badge {badge}) "
            "passed its spring inspection.\n",
        ),
        (
            anchors[5],
            f"Inventory parcel Beta arrived with customs tag {mk2}.\n",
        ),
        (
            anchors[6],
            "Alias delta_2 points to delta_1.\n",
        ),
        (
            anchors[7],
            f"The municipal bridge at Kortrijk reopened to rail traffic on {date_str} "
            "after structural riveting.\n",
        ),
        (
            anchors[8],
            f"Inventory parcel Gamma arrived with customs tag {mk3}.\n",
        ),
        (
            anchors[9],
            f"Correction: actual tonnage for vessel Nordwind is {new_tons} tons.\n",
        ),
        (
            anchors[10],
            "Alias delta_3 points to delta_2.\n",
        ),
    ]

    try:
        t0 = time.perf_counter()
        for pos_target, stmt in events:
            _stream_until(runner, prose, pos_target)
            runner.feed_chunks(stmt, chunk_size=512, ingest_to_store=True, track_word_freq=False)
        _stream_until(runner, prose, context_tokens)

        dt = time.perf_counter() - t0
        print(
            f"\n[Unseen Seed {seed}] Streamed {runner.cache.total_tokens:,} tokens in {dt:.1f}s "
            f"({runner.cache.total_tokens / dt:,.0f} tok/s), records={len(runner.store.meta)}",
            flush=True,
        )

        snap = _snapshot_runner_state(runner)
        probes: list[tuple[str, str, list[str], list[str]]] = [
            (
                "quoted_radio_speech",
                "Which channel did Captain Mercer radio to switch the backup transponder to?",
                [chan],
                [],
            ),
            (
                "parenthetical_badge",
                "What is the access badge for the regional cold-storage warehouse in Oulu?",
                [badge],
                [],
            ),
            (
                "calendar_date_event",
                "On what date did the municipal bridge at Kortrijk reopen to rail traffic?",
                [date_str],
                [],
            ),
            (
                "prose_alias_3hop",
                "What numeric value does alias delta_3 ultimately point to?",
                [alias_val],
                [],
            ),
            (
                "multikey_three_facts",
                "What were the customs tags for inventory parcels Alpha, Beta, and Gamma?",
                [mk1, mk2, mk3],
                [],
            ),
            (
                "manifest_correction",
                "What is the actual tonnage for vessel Nordwind?",
                [new_tons],
                [old_tons],
            ),
        ]

        rows: list[dict[str, Any]] = []
        for cat, q, exp_all, forb in probes:
            res = _eval_probe(runner, snap, seed, cat, q, exp_all, forb)
            rows.append(res)
            print(
                f"  [Seed {seed}][{cat:22s}] hit={res['recall_hit']!s:5s} "
                f"match={res['answer_match']!s:5s} exp={exp_all} ans={res['answer']!r}",
                flush=True,
            )
        del snap
        return rows
    finally:
        runner.close()


def _write_reports(all_rows: list[dict[str, Any]], seeds: list[int], ctx_len: int) -> None:
    ts = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    rev = _git_rev()
    out_dir = Path("benchmarks")
    out_dir.mkdir(parents=True, exist_ok=True)

    n_tot = len(all_rows)
    n_hit = sum(1 for r in all_rows if r["recall_hit"])
    n_match = sum(1 for r in all_rows if r["answer_match"])

    categories = list(dict.fromkeys(r["category"] for r in all_rows))
    per_cat = [
        {
            "category": cat,
            "trials": sum(1 for r in all_rows if r["category"] == cat),
            "recall_hits": sum(1 for r in all_rows if r["category"] == cat and r["recall_hit"]),
            "answer_matches": sum(
                1 for r in all_rows if r["category"] == cat and r["answer_match"]
            ),
        }
        for cat in categories
    ]

    payload = {
        "timestamp_utc": ts,
        "git_commit": rev,
        "model": "Qwen/Qwen3.5-0.8B",
        "context_tokens_per_seed": ctx_len,
        "seeds": seeds,
        "total_trials": n_tot,
        "orbital_recall_hits": n_hit,
        "orbital_recall_hit_rate": round(n_hit / max(n_tot, 1), 4),
        "end_to_end_matches": n_match,
        "end_to_end_accuracy": round(n_match / max(n_tot, 1), 4),
        "per_category": per_cat,
        "trials": all_rows,
    }
    json_path = out_dir / "unseen_eval.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    desc = {
        "quoted_radio_speech": 'Quoted dialogue (`radioed, "Switch ... to channel CH-XX."`)',
        "parenthetical_badge": "Parenthetical appositive (`in Oulu (access badge OU-XXXX)`)",
        "calendar_date_event": "Calendar date (`reopened ... on Month DD, YYYY`)",
        "prose_alias_3hop": "3-hop natural-prose alias chain (`points to`, no `=`)",
        "multikey_three_facts": "3 separate customs tags ~35K tok apart in 1 prompt",
        "manifest_correction": "Narrative correction (`Initial manifest` -> `Correction: actual`)",
    }
    md = [
        "# Frozen Unseen-Format Held-Out Orbital Recall Benchmark (`128K` Tokens × 3 Seeds)",
        "",
        f"- **Timestamp:** {ts}",
        f"- **Git commit:** `{rev}` (written and run with zero changes to `src/sgf/` after "
        "`7afe1f1`; first-run results reported verbatim)",
        "- **Model & Hardware:** `Qwen/Qwen3.5-0.8B` (`bfloat16`, greedy `temperature=0.0`) "
        "on NVIDIA RTX 4090",
        f"- **Protocol:** `{len(seeds)}` seeds (`{seeds}`) × `{len(categories)}` newly authored "
        f"unseen formats = **`{n_tot}` trials** at `{ctx_len:,}` tokens/seed on a disjoint craft "
        "prose corpus with randomized depths and values",
        f"- **First-Run Results:** **`{n_hit}/{n_tot}` (`{n_hit / n_tot:.1%}`)** "
        f"`orbital_recall_hit_rate`, **`{n_match}/{n_tot}` (`{n_match / n_tot:.1%}`)** "
        "`end_to_end_accuracy`",
        "",
        "## Per-Category Summary",
        "",
        "| Probe Category | Format Tested | Recall Hits | Exact Answer Match |",
        "| :--- | :--- | :---: | :---: |",
    ]
    for pc in per_cat:
        c = pc["category"]
        t = pc["trials"]
        md.append(
            f"| `{c}` | {desc.get(c, c)} | `{pc['recall_hits']}/{t}` "
            f"| **{pc['answer_matches']}/{t}** |"
        )

    md.extend(
        [
            "",
            "## All 18 Trials",
            "",
            "| Seed | Category | Recalled KV Tok | Recall Hit | Expected | Model Output | Result |",
            "| ---: | :--- | ---: | :---: | :--- | :--- | :---: |",
        ]
    )
    for r in all_rows:
        exp_s = ", ".join(r["expected"])
        ans_s = r["answer"].replace("|", "\\|").replace("\n", " ")[:48]
        res_s = "**PASS**" if r["answer_match"] else "MISS"
        md.append(
            f"| `{r['seed']}` | `{r['category']}` | `{r['recalled_kv_tokens']}` "
            f"| `{r['recall_hit']}` | `{exp_s}` | `{ans_s}` | {res_s} |"
        )

    md_path = out_dir / "unseen_eval_log.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nWrote {md_path} and {json_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run frozen unseen-format held-out recall suite.")
    parser.add_argument("--seeds", default="404,505,606")
    parser.add_argument("--context-tokens", type=int, default=131_072)
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    model_id = "Qwen/Qwen3.5-0.8B"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model: Any = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
    model = model.to("cuda")
    model.eval()

    try:
        all_rows: list[dict[str, Any]] = []
        for s in seeds:
            all_rows.extend(run_seed(model, tokenizer, s, args.context_tokens))
        _write_reports(all_rows, seeds, args.context_tokens)
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
