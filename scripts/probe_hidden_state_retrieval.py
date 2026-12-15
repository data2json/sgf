"""Standalone probe: Qwen3.5-0.8B hidden-state dense retrieval & cosine novelty gating.

Tests whether pooled causal hidden states from Qwen/Qwen3.5-0.8B (zero extra embedding model)
can retrieve exact and paraphrased needles from the 128K Archive-entry corpus, and whether
consecutive-sentence cosine similarity separates structured numbered filler from real needles.

Writes:
  - benchmarks/hidden_state_probe_log.md
  - benchmarks/hidden_state_probe.json
"""

from __future__ import annotations

import json
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3.5-0.8B"
DOC_TOKENS = 131_072
CHUNK_SIZE = 2048
PROBE_LAYERS = (6, 11, 15, 19, 23)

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
    group: str
    question: str
    target_substrings: list[str]
    insertions: list[tuple[int, str]]


@dataclass
class LayerPoolResult:
    layer: int
    pooling: str
    exact_r1: int
    exact_r5: int
    exact_r16: int
    exact_total: int
    para_r1: int
    para_r5: int
    para_r16: int
    para_total: int
    filler_adj_cos_mean: float
    filler_adj_cos_p05: float
    needle_adj_cos_mean: float
    needle_adj_cos_max: float
    per_probe_ranks: dict[str, list[int]]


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
        ProbeSpec(
            name="exact_passkey_early",
            group="exact",
            question="What is the observatory cipher for Hyperion?",
            target_substrings=["914827"],
            insertions=[(14_000, "Record: the observatory cipher for Hyperion is 914827.")],
        ),
        ProbeSpec(
            name="exact_passkey_mid",
            group="exact",
            question="What is the vault serial for Enceladus?",
            target_substrings=["EX-4829"],
            insertions=[(66_000, "Record: the vault serial for Enceladus is EX-4829.")],
        ),
        ProbeSpec(
            name="competing_update_3x",
            group="exact",
            question="What is the current dispatch_code of Vanguard?",
            target_substrings=["GAMMA909"],
            insertions=[
                (22_000, "Status update: the dispatch_code of Vanguard is ALPHA111."),
                (58_000, "Status update: the dispatch_code of Vanguard is BETA222."),
                (96_000, "Status update: the dispatch_code of Vanguard is GAMMA909."),
            ],
        ),
        ProbeSpec(
            name="vt_5hop_chain",
            group="exact",
            question="What is the numeric value of K5?",
            target_substrings=["K5 = K4"],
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
            question="List the berth numbers for Freighter Calla and Tugboat Heron.",
            target_substrings=["B14", "B87"],
            insertions=[
                (30_000, "Port docket: Freighter Calla is assigned to berth B14."),
                (85_000, "Port docket: Tugboat Heron is assigned to berth B87."),
            ],
        ),
        ProbeSpec(
            name="para_storage_location",
            group="paraphrased",
            question="Where was the maritime distress light stored?",
            target_substrings=["vault 19"],
            insertions=[
                (26_000, "The harbor master locked the emergency beacon inside vault 19."),
            ],
        ),
        ProbeSpec(
            name="para_departure_time",
            group="paraphrased",
            question="When does the late-night boat leave for the Swedish island?",
            target_substrings=["23:45"],
            insertions=[
                (44_000, "The midnight ferry to Gotland departs from Pier 4 at 23:45."),
            ],
        ),
        ProbeSpec(
            name="para_budget_limit",
            group="paraphrased",
            question="What is the maximum spending ceiling for the city water-channel repair?",
            target_substrings=["4.7 million"],
            insertions=[
                (72_000, "Treasury capped the municipal aqueduct renovation at 4.7 million euros."),
            ],
        ),
        ProbeSpec(
            name="para_allergy_note",
            group="paraphrased",
            question="Which tree nut must be kept away from the diplomat's meal?",
            target_substrings=["hazelnuts"],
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
            question="Who is now leading the foundry metals team?",
            target_substrings=["Okafor"],
            insertions=[
                (
                    108_000,
                    "Starting Monday, Dr. Nadia Okafor replaces Henrik Holm as chief metallurgist.",
                ),
            ],
        ),
    ]


def _build_sentences_and_spans(
    tokenizer: Any, probes: list[ProbeSpec], target_tokens: int
) -> tuple[list[int], list[tuple[int, int, str, bool]]]:
    """Return full token_ids and list of (start_tok, end_tok, text, is_needle) per sentence."""
    insertions: list[tuple[int, str]] = []
    for p in probes:
        insertions.extend(p.insertions)
    insertions.sort(key=lambda x: x[0])

    ids: list[int] = []
    spans: list[tuple[int, int, str, bool]] = []
    ins_idx = 0
    sent_idx = 0
    while len(ids) < target_tokens:
        while ins_idx < len(insertions) and len(ids) >= insertions[ins_idx][0]:
            text = insertions[ins_idx][1]
            t_ids = list(tokenizer.encode(text + "\n", add_special_tokens=False))
            if len(ids) + len(t_ids) > target_tokens:
                break
            spans.append((len(ids), len(ids) + len(t_ids), text, True))
            ids.extend(t_ids)
            ins_idx += 1
        text = _build_filler_sentence(sent_idx)
        t_ids = list(tokenizer.encode(text + "\n", add_special_tokens=False))
        if len(ids) + len(t_ids) > target_tokens:
            break
        spans.append((len(ids), len(ids) + len(t_ids), text, False))
        ids.extend(t_ids)
        sent_idx += 1

    return ids, spans


@torch.no_grad()
def main() -> None:
    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model: Any = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16)
    model = model.to(device).eval()

    probes = _build_probes()
    doc_ids, spans = _build_sentences_and_spans(tokenizer, probes, DOC_TOKENS)
    n_sents = len(spans)
    n_needles = sum(1 for _, _, _, is_n in spans if is_n)
    print(f"Document: {len(doc_ids):,} tokens, {n_sents:,} sentences ({n_needles} needle lines)")

    # Extract sentence hidden states in independent 2048-token chunks (no cache needed)
    hidden_size = int(model.config.get_text_config().hidden_size)
    doc_vecs: dict[tuple[int, str], torch.Tensor] = {}
    for layer in PROBE_LAYERS:
        for pool in ("mean", "last"):
            doc_vecs[(layer, pool)] = torch.empty((n_sents, hidden_size), dtype=torch.float32)

    t0 = time.perf_counter()
    # Group sentences into chunks of <= CHUNK_SIZE tokens so no sentence is split
    cur_sent = 0
    while cur_sent < n_sents:
        chunk_start_tok = spans[cur_sent][0]
        end_sent = cur_sent
        while end_sent < n_sents and (spans[end_sent][1] - chunk_start_tok) <= CHUNK_SIZE:
            end_sent += 1
        if end_sent == cur_sent:
            end_sent += 1
        chunk_end_tok = spans[end_sent - 1][1]
        inp = torch.tensor(
            [doc_ids[chunk_start_tok:chunk_end_tok]], dtype=torch.long, device=device
        )
        out = model(input_ids=inp, output_hidden_states=True, use_cache=False)
        hs_all = out.hidden_states  # tuple of (num_layers + 1) tensors [1, T, H]
        for layer in PROBE_LAYERS:
            h_l = hs_all[layer + 1][0].float()  # [T, H]
            for s_idx in range(cur_sent, end_sent):
                s0 = spans[s_idx][0] - chunk_start_tok
                s1 = spans[s_idx][1] - chunk_start_tok
                seg = h_l[s0:s1]
                doc_vecs[(layer, "mean")][s_idx] = F.normalize(seg.mean(dim=0), dim=-1).cpu()
                doc_vecs[(layer, "last")][s_idx] = F.normalize(seg[-1], dim=-1).cpu()
        cur_sent = end_sent
    torch.cuda.synchronize(device)
    extract_dt = time.perf_counter() - t0
    print(f"Extracted {len(PROBE_LAYERS)} layers x 2 poolings in {extract_dt:.2f}s")

    # Encode queries
    q_vecs: dict[tuple[int, str], torch.Tensor] = {}
    for layer in PROBE_LAYERS:
        for pool in ("mean", "last"):
            q_vecs[(layer, pool)] = torch.empty((len(probes), hidden_size), dtype=torch.float32)

    for q_idx, p in enumerate(probes):
        q_ids = list(tokenizer.encode(p.question, add_special_tokens=False))
        inp = torch.tensor([q_ids], dtype=torch.long, device=device)
        out = model(input_ids=inp, output_hidden_states=True, use_cache=False)
        for layer in PROBE_LAYERS:
            h_l = out.hidden_states[layer + 1][0].float()
            q_vecs[(layer, "mean")][q_idx] = F.normalize(h_l.mean(dim=0), dim=-1).cpu()
            q_vecs[(layer, "last")][q_idx] = F.normalize(h_l[-1], dim=-1).cpu()

    # Evaluate Recall@1, @5, @16 and adjacent-sentence cosine novelty
    results: list[LayerPoolResult] = []
    for layer in PROBE_LAYERS:
        for pool in ("mean", "last"):
            d_mat = doc_vecs[(layer, pool)]  # [N, H]
            q_mat = q_vecs[(layer, pool)]  # [Q, H]
            sims = q_mat @ d_mat.T  # [Q, N]

            exact_r1 = exact_r5 = exact_r16 = 0
            para_r1 = para_r5 = para_r16 = 0
            per_probe_ranks: dict[str, list[int]] = {}

            for q_idx, p in enumerate(probes):
                order = torch.argsort(sims[q_idx], descending=True).tolist()
                rank_of_idx = {idx: r + 1 for r, idx in enumerate(order)}
                target_ranks: list[int] = []
                for sub in p.target_substrings:
                    matching = [
                        rank_of_idx[i] for i, (_, _, txt, _) in enumerate(spans) if sub in txt
                    ]
                    target_ranks.append(min(matching) if matching else n_sents + 1)
                per_probe_ranks[p.name] = target_ranks
                worst_rank = max(target_ranks)
                if p.group == "exact":
                    exact_r1 += int(worst_rank <= 1)
                    exact_r5 += int(worst_rank <= 5)
                    exact_r16 += int(worst_rank <= 16)
                else:
                    para_r1 += int(worst_rank <= 1)
                    para_r5 += int(worst_rank <= 5)
                    para_r16 += int(worst_rank <= 16)

            # Adjacent cosine similarity: filler->filler vs prev->needle
            adj_cos = (d_mat[1:] * d_mat[:-1]).sum(dim=-1)
            filler_cos = [
                float(adj_cos[i - 1].item())
                for i in range(1, n_sents)
                if not spans[i][3] and not spans[i - 1][3]
            ]
            needle_cos = [float(adj_cos[i - 1].item()) for i in range(1, n_sents) if spans[i][3]]
            filler_t = torch.tensor(filler_cos)
            needle_t = torch.tensor(needle_cos)
            res = LayerPoolResult(
                layer=layer,
                pooling=pool,
                exact_r1=exact_r1,
                exact_r5=exact_r5,
                exact_r16=exact_r16,
                exact_total=5,
                para_r1=para_r1,
                para_r5=para_r5,
                para_r16=para_r16,
                para_total=5,
                filler_adj_cos_mean=float(filler_t.mean().item()),
                filler_adj_cos_p05=float(torch.quantile(filler_t, 0.05).item()),
                needle_adj_cos_mean=float(needle_t.mean().item()),
                needle_adj_cos_max=float(needle_t.max().item()),
                per_probe_ranks=per_probe_ranks,
            )
            results.append(res)
            print(
                f"  [L={layer:2d} {pool:4s}] exact R@1/5/16={exact_r1}/{exact_r5}/{exact_r16} "
                f"| para R@1/5/16={para_r1}/{para_r5}/{para_r16} "
                f"| filler_cos={res.filler_adj_cos_mean:.3f} (p05={res.filler_adj_cos_p05:.3f}) "
                f"| needle_cos={res.needle_adj_cos_mean:.3f} (max={res.needle_adj_cos_max:.3f})"
            )

    out_dir = Path(__file__).resolve().parents[1] / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    commit = _git_head()
    (out_dir / "hidden_state_probe.json").write_text(
        json.dumps(
            {
                "timestamp": ts,
                "commit": commit,
                "model": MODEL_ID,
                "doc_tokens": len(doc_ids),
                "num_sentences": n_sents,
                "results": [asdict(r) for r in results],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    lines = [
        "# Standalone Qwen3.5-0.8B Hidden-State Dense Retrieval & Novelty Probe",
        "",
        f"- **Timestamp:** {ts}",
        f"- **Git commit:** `{commit}` (standalone probe; zero changes to `src/sgf/`)",
        (
            f"- **Corpus:** `{len(doc_ids):,}` tokens (`{n_sents:,}` sentences: "
            f"numbered `Archive entry #1000..` filler + `{n_needles}` planted needle lines)"
        ),
        "",
        (
            "| Layer | Pooling | Exact R@1 | Exact R@5 | Exact R@16 | Para R@1 | Para R@5 | "
            "Para R@16 | Filler Adj Cos (mean / p05) | Needle Adj Cos (mean / max) |"
        ),
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        lines.append(
            f"| `{r.layer}` | `{r.pooling}` | `{r.exact_r1}/5` | `{r.exact_r5}/5` | "
            f"**{r.exact_r16}/5** | `{r.para_r1}/5` | `{r.para_r5}/5` | **{r.para_r16}/5** | "
            f"`{r.filler_adj_cos_mean:.3f}` / `{r.filler_adj_cos_p05:.3f}` | "
            f"`{r.needle_adj_cos_mean:.3f}` / `{r.needle_adj_cos_max:.3f}` |"
        )

    best = max(results, key=lambda r: (r.para_r16 + r.exact_r16, r.para_r5 + r.exact_r5))
    lines.extend(
        [
            "",
            f"## Best Layer/Pooling Per-Probe Target Ranks (`L={best.layer}`, `{best.pooling}`)",
            "",
            "| Probe | Target Sentence Rank(s) out of " + f"{n_sents:,} |",
            "| :--- | :--- |",
        ]
    )
    for pname, ranks in best.per_probe_ranks.items():
        lines.append(f"| `{pname}` | `{ranks}` |")

    (out_dir / "hidden_state_probe_log.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\nWrote benchmarks/hidden_state_probe_log.md and benchmarks/hidden_state_probe.json")


if __name__ == "__main__":
    main()
