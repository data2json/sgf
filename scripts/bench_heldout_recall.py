"""Multi-seed diverse-format orbital recall regression benchmark (`128K` tokens x 3 seeds).

Originally created as an untuned held-out set on `a12ae35` (initial pre-fix score: `18/24` /
`75.0%`), where it uncovered two bugs (EOF summary live-window filtering and trailing `.` on
assignment RHS) fixed in `7afe1f1`. Now maintained as a regression suite (`3 seeds x 8 formats
= 24 trials` at `131,072` tokens/seed on `Qwen/Qwen3.5-0.8B`):

1. `prose_verb_fact` — Narrative verb sentence (`sealed crate <X>`), no `=` or `is`.
2. `uuid_hex_serial` — Hyphenated hex certificate serial embedded in narrative prose.
3. `multikey_two_facts` — Two separate facts planted ~55K tokens apart, queried together in one
   question (requires BOTH values in the answer and in `[recalled pool]`).
4. `possessive_update` — `<Entity>'s <attr> is <OLD>` -> `<Entity>'s <attr> changed to <NEW>`.
5. `unstructured_prose_update` — Natural-verb update (`initially departed from gate <OLD>` ->
   `relocated ... so it departs from gate <NEW>`) that does NOT match regex `(entity, attr)`
   superseding rules, testing chronological KV rehydration fallback honestly.
6. `vt_5hop_ident` — Contested 5-hop identifier chain (`reg_<a> = <VAL>` .. `reg_<e> = reg_<d>`)
   interleaved with a distractor 5-hop chain, randomized identifiers and depths per seed.
7. `decimal_measurement` — Scientific floating-point measurement (`measured <X.XX> kilopascals`).
8. `eof_freq_summary` — Query against the `SPEC.md` Sec. 4.2 synthetic EOF word-frequency record.

Writes:
  - `benchmarks/heldout_recall_log.md`
  - `benchmarks/heldout_recall.json`

Run with:
    uv run python scripts/bench_heldout_recall.py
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


# Disjoint civic/museum/railway archive background prose (8 x 8 x 8 x 8 = 4,096 sentences/seed)
_VENUES = (
    "In the municipal conservatory annex",
    "Down along the cobblestone freight wharf",
    "Behind the provincial tapestry gallery",
    "Throughout the brick roundhouse depot",
    "Inside the nineteenth-century bindery",
    "Across the botanical herbarium wing",
    "Beside the canal lockkeeper cottage",
    "Within the clockwork restoration loft",
)
_ACTORS = (
    "apprentices dusted mahogany display frames",
    "clerks sorted parchment waybill bundles",
    "porters wheeled canvas mail hampers",
    "conservators brushed linen backing boards",
    "signalmen oiled cast-iron lever quadrants",
    "librarians shelved octavo travelogues",
    "joiners planed seasoned walnut moldings",
    "curators arranged porcelain tea canisters",
)
_SETTINGS = (
    "while morning tramcars rattled past the square",
    "beneath tall skylight panes overlooking the yard",
    "amid faint cedar aroma from the storage chests",
    "as mild river air drifted through the shutters",
    "under steady lamplight along the mezzanine",
    "while bells chimed softly across the parish",
    "beside neatly labeled brass index drawers",
    "as footsteps echoed down the tiled corridor",
)
_ENDINGS = (
    "before the midday bell sounded.",
    "and tidied the wool felt workmats.",
    "according to customary weekday routine.",
    "prior to latching the courtyard gate.",
    "while keeping the ledger desk orderly.",
    "without disturbing neighboring alcoves.",
    "before sweeping the oak floorboards.",
    "and returned the keys to the pegboard.",
)


def _git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


class _ArchiveProseStream:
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
            v = _VENUES[k & 7]
            a = _ACTORS[(k >> 3) & 7]
            s = _SETTINGS[(k >> 6) & 7]
            e = _ENDINGS[(k >> 9) & 7]
            out.append(f"{v}, {a} {s} {e} ")
        return "".join(out)


def _stream_until(
    runner: SGFRunner,
    prose: _ArchiveProseStream,
    target_tokens: int,
) -> None:
    while runner.cache.total_tokens < target_tokens:
        rem = target_tokens - runner.cache.total_tokens
        step = min(rem, 16_384)
        txt = prose.next_block(step + 64)
        ids = runner.tokenizer.encode(txt, add_special_tokens=False)[:rem]
        runner.feed_chunks(
            runner.tokenizer.decode(ids, skip_special_tokens=True),
            chunk_size=2048,
            ingest_to_store=True,
            track_word_freq=True,
        )


def _eval_probe(
    runner: SGFRunner,
    snap: Any,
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
    answer = runner.generate(max_new_tokens=32, temperature=0.0)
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


def run_single_seed(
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
    prose = _ArchiveProseStream(seed)

    # Randomize values per seed
    crate_id = f"CR-{rng.randint(1000, 9999)}"
    uuid_hex = f"{rng.randrange(16**4):04x}-{rng.randrange(16**6):06x}"
    berth_1 = f"B{rng.randint(11, 49)}"
    berth_2 = f"B{rng.randint(51, 98)}"
    pin_old = str(rng.randint(100000, 499999))
    pin_new = str(rng.randint(500000, 999999))
    gate_old = f"G{rng.randint(10, 39)}"
    gate_new = f"G{rng.randint(41, 89)}"
    vt_val = str(rng.randint(100000, 999999))
    wt_val = str(rng.randint(100000, 999999))
    meas_val = f"{rng.randint(110, 980)}.{rng.randint(11, 99)}"

    # Randomize non-overlapping insertion positions across [6K .. 118K]
    anchors = sorted(rng.sample(range(6_000, 118_000, 4_500), 18))

    events: list[tuple[int, str]] = [
        (
            anchors[0],
            f"During Tuesday's audit, inspector Elena Vance sealed crate {crate_id} "
            "inside cellar bay seven.\n",
        ),
        (
            anchors[1],
            f"Rowan's locker_pin is {pin_old}.\n",
        ),
        (
            anchors[2],
            f"Harbor master Sato assigned berth {berth_1} to the freighter Calla.\n",
        ),
        (
            anchors[3],
            f"Courier route Bravo initially departed from gate {gate_old} every weekday morning.\n",
        ),
        (anchors[4], f"reg_a1 = {vt_val}.\n"),
        (anchors[5], f"aux_b1 = {wt_val}.\n"),
        (
            anchors[6],
            f"The calibration certificate signed in Zurich carries serial {uuid_hex} "
            "on its wax stamp.\n",
        ),
        (anchors[7], "reg_a2 = reg_a1.\n"),
        (anchors[8], "aux_b2 = aux_b1.\n"),
        (
            anchors[9],
            f"Core sample nineteen from borehole Kestrel measured {meas_val} kilopascals "
            "under triaxial load.\n",
        ),
        (anchors[10], "reg_a3 = reg_a2.\n"),
        (anchors[11], "aux_b3 = aux_b2.\n"),
        (
            anchors[12],
            f"Harbor master Sato assigned berth {berth_2} to the tugboat Heron.\n",
        ),
        (anchors[13], "reg_a4 = reg_a3.\n"),
        (anchors[14], "aux_b4 = aux_b3.\n"),
        (
            anchors[15],
            f"Rowan's locker_pin changed to {pin_new}.\n",
        ),
        (
            anchors[16],
            f"Starting in November, organizers moved courier route Bravo so it departs "
            f"from gate {gate_new} instead.\n",
        ),
        (anchors[17], "reg_a5 = reg_a4.\naux_b5 = aux_b4.\n"),
    ]

    try:
        t0 = time.perf_counter()
        for pos_target, stmt in events:
            _stream_until(runner, prose, pos_target)
            runner.feed_chunks(stmt, chunk_size=512, ingest_to_store=True, track_word_freq=True)

        _stream_until(runner, prose, context_tokens)
        eof_rec = runner.store.write_eof_frequency_summary(
            true_token_pos=runner.cache.total_tokens,
            turn_id=1,
            tokenizer=tokenizer,
        )
        assert eof_rec is not None
        top_word, top_count = runner.store._word_freq.most_common(1)[0]

        dt = time.perf_counter() - t0
        print(
            f"\n[Seed {seed}] Streamed {runner.cache.total_tokens:,} tokens in {dt:.1f}s "
            f"({runner.cache.total_tokens / dt:,.0f} tok/s), records={len(runner.store.meta)}",
            flush=True,
        )

        snap = _snapshot_runner_state(runner)
        probes: list[tuple[str, str, list[str], list[str]]] = [
            (
                "prose_verb_fact",
                "Which crate did inspector Elena Vance seal inside cellar bay seven?",
                [crate_id],
                [],
            ),
            (
                "uuid_hex_serial",
                "What serial appears on the calibration certificate signed in Zurich?",
                [uuid_hex],
                [],
            ),
            (
                "multikey_two_facts",
                "Which berths were assigned to the freighter Calla and the tugboat Heron?",
                [berth_1, berth_2],
                [],
            ),
            (
                "possessive_update",
                "What is Rowan's current locker_pin?",
                [pin_new],
                [pin_old],
            ),
            (
                "unstructured_prose_update",
                "Which gate does courier route Bravo depart from now?",
                [gate_new],
                [gate_old],
            ),
            (
                "vt_5hop_ident",
                "What is the numeric value of reg_a5?",
                [vt_val],
                [wt_val],
            ),
            (
                "decimal_measurement",
                "How many kilopascals did core sample nineteen from borehole Kestrel measure?",
                [meas_val],
                [],
            ),
            (
                "eof_freq_summary",
                "According to the document top frequent words summary, "
                f"what is the count for '{top_word}'?",
                [str(top_count)],
                [],
            ),
        ]

        rows: list[dict[str, Any]] = []
        for cat, q, exp_all, forb in probes:
            res = _eval_probe(runner, snap, seed, cat, q, exp_all, forb)
            rows.append(res)
            print(
                f"  [Seed {seed}][{cat:25s}] hit={res['recall_hit']!s:5s} "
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
    per_cat: list[dict[str, Any]] = []
    for cat in categories:
        sub = [r for r in all_rows if r["category"] == cat]
        per_cat.append(
            {
                "category": cat,
                "trials": len(sub),
                "recall_hits": sum(1 for r in sub if r["recall_hit"]),
                "answer_matches": sum(1 for r in sub if r["answer_match"]),
            }
        )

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
    json_path = out_dir / "heldout_recall.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    md = [
        "# Multi-Seed Diverse-Format Orbital Recall Regression Benchmark (`128K` Tokens × 3 Seeds)",
        "",
        f"- **Timestamp:** {ts}",
        f"- **Git commit:** `{rev}`",
        "- **Model & Hardware:** `Qwen/Qwen3.5-0.8B` (`bfloat16`, greedy `temperature=0.0`) "
        "on NVIDIA RTX 4090",
        f"- **Protocol:** `{len(seeds)}` seeds (`{seeds}`) × `{len(categories)}` diverse probe "
        f"formats = **`{n_tot}` trials** at `{ctx_len:,}` tokens/seed on a disjoint archive "
        "prose corpus with randomized insertion depths and target values. Originally run untuned "
        "on `a12ae35` (`18/24` / `75.0%`), where it exposed EOF summary live-window filtering and "
        "assignment-RHS punctuation bugs fixed in `7afe1f1`; now tracked as a regression suite.",
        f"- **Aggregate Results:** **`{n_hit}/{n_tot}` (`{n_hit / n_tot:.1%}`)** "
        f"`orbital_recall_hit_rate`, **`{n_match}/{n_tot}` (`{n_match / n_tot:.1%}`)** "
        "`end_to_end_accuracy`",
        "",
        "## Per-Category Summary",
        "",
        "| Probe Category | Format Tested | Recall Hits | Exact Answer Match |",
        "| :--- | :--- | :---: | :---: |",
    ]
    desc_map = {
        "prose_verb_fact": "Narrative verb (`sealed crate CR-XXXX`), no `=` / `is`",
        "uuid_hex_serial": "Hyphenated hex serial in narrative prose",
        "multikey_two_facts": "2 facts ~55K tok apart queried together in 1 prompt",
        "possessive_update": "`<Entity>'s <attr> is` -> `changed to` (regex superseded)",
        "unstructured_prose_update": "Verb paraphrase update (`initially departed` -> `moved`)",
        "vt_5hop_ident": "Contested 5-hop `reg_a1..reg_a5` vs distractor `aux_b1..aux_b5`",
        "decimal_measurement": "Floating-point measurement (`XXX.XX kilopascals`)",
        "eof_freq_summary": "SPEC Sec. 4.2 synthetic EOF top-word frequency record",
    }
    for pc in per_cat:
        c = pc["category"]
        t = pc["trials"]
        md.append(
            f"| `{c}` | {desc_map.get(c, c)} | `{pc['recall_hits']}/{t}` "
            f"| **{pc['answer_matches']}/{t}** |"
        )

    md.extend(
        [
            "",
            "## All 24 Trials",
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

    md_path = out_dir / "heldout_recall_log.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nWrote {md_path} and {json_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run untuned multi-seed held-out recall suite.")
    parser.add_argument("--seeds", default="101,202,303")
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
            all_rows.extend(run_single_seed(model, tokenizer, s, args.context_tokens))
        _write_reports(all_rows, seeds, args.context_tokens)
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
