"""Two-stage Orbital Recall & Shared-Weight KV Rehydration (SPEC Sec. 4.3).

Stage 1: Lexical IDF overlap + bounded multi-hop closure (up to 5 hops across
         shared `entity_keys` and `supersedes_id` chains, capped at M=16),
         filtering out records already exact inside `window` (`true_token_pos >= L - W_cur`).
Stage 2: Shared-weight unpadded prefill from position 0 on
         `[anchor_ids] + [preceding_128tok_ids] + [record_markup_ids]` using an
         ephemeral scratch `DynamicCache` (never mutating live `SGFCache` or live
         Gated DeltaNet recurrent states), extracting pre-RoPE `(k_pre, v)` ONLY for
         global full-attention layers, reranking via query-key dot-product probe +
         IDF/recency tie-breaker, and packing chronologically into `[recalled pool]`.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor
from transformers.cache_utils import DynamicCache

from sgf.cache import SGFCache
from sgf.config import SGFHeuristicsConfig
from sgf.heuristics import score_stage2_candidate
from sgf.orbital_store import (
    OrbitalRecord,
    OrbitalStore,
    extract_content_tokens,
    extract_entity_and_attr,
)
from sgf.rope import invert_rope_pos

_REMINDER_CUES: frozenset[str] = frozenset(
    {"remember", "recall", "earlier", "previously", "before", "what", "which", "who", "value"}
)


def filter_superseded_candidates(
    candidates: list[tuple[OrbitalRecord, float]],
) -> list[tuple[OrbitalRecord, float]]:
    """Drop retired records whose `(entity, attr)` key has an active candidate (`A -> B -> C`)."""
    active_ea_keys = {
        rec.entity_attr_key
        for rec, _ in candidates
        if rec.is_active and rec.entity_attr_key is not None
    }
    superseded_ids = {
        rec.supersedes_id for rec, _ in candidates if rec.is_active and rec.supersedes_id
    }
    return [
        (rec, score)
        for rec, score in candidates
        if rec.is_active
        or (
            rec.record_id not in superseded_ids
            and (rec.entity_attr_key is None or rec.entity_attr_key not in active_ea_keys)
        )
    ]


class OrbitalRecall:
    """Two-stage lexical + shared-weight KV rehydration engine."""

    def __init__(self, heuristics: SGFHeuristicsConfig | None = None) -> None:
        self.heuristics = heuristics or SGFHeuristicsConfig()

    def select_stage1(
        self,
        query_text: str,
        store: OrbitalStore,
        live_window_floor: int,
        max_candidates: int | None = None,
        max_hops: int = 5,
        query_embedding: Tensor | None = None,
    ) -> list[tuple[OrbitalRecord, float]]:
        """Stage 1: Hybrid dense hidden-state + lexical IDF scoring with multi-hop closure.

        Returns list of `(OrbitalRecord, stage1_score)` paged from RAM or SQLite.
        """
        m_cap = max_candidates or self.heuristics.stage1_max_candidates
        h_cfg = self.heuristics

        q_tokens = extract_content_tokens(query_text)
        has_cue = any(t in _REMINDER_CUES for t in q_tokens)
        use_dense = query_embedding is not None and h_cfg.enable_dense_retrieval
        if not q_tokens and not has_cue and not use_dense:
            return []

        n_docs = max(len(store.meta), 1)
        lex_scores: dict[int, float] = {}

        for tok in set(q_tokens):
            postings = store.token_index.get(tok)
            if not postings:
                continue
            idf = math.log(1.0 + n_docs / (1.0 + len(postings)))
            for rid in postings:
                m = store.meta.get(rid)
                if m is None or (not m.is_synthetic and m.true_token_pos >= live_window_floor):
                    continue
                lex_scores[rid] = lex_scores.get(rid, 0.0) + idf

        _, q_entities = extract_entity_and_attr(query_text)
        for ent in q_entities:
            ent_postings = store.entity_index.get(ent)
            if not ent_postings:
                continue
            ent_idf = math.log(1.0 + n_docs / (1.0 + len(ent_postings)))
            for rid in ent_postings:
                m = store.meta.get(rid)
                if m is None or (not m.is_synthetic and m.true_token_pos >= live_window_floor):
                    continue
                lex_scores[rid] = lex_scores.get(rid, 0.0) + ent_idf

        dense_hits: list[tuple[int, float]] = []
        if use_dense and query_embedding is not None:
            dense_hits = store.search_dense(
                query_embedding=query_embedding,
                live_window_floor=live_window_floor,
                top_k=m_cap,
            )

        if dense_hits:
            scores: dict[int, float] = {}
            max_lex = max(lex_scores.values()) if lex_scores else 1.0
            lex_norm = {rid: sc / max_lex for rid, sc in lex_scores.items()} if max_lex > 0 else {}
            dw = h_cfg.dense_stage1_weight
            lw = h_cfg.lexical_stage1_weight
            for rid, cos_sim in dense_hits:
                scores[rid] = dw * max(0.0, cos_sim) + lw * lex_norm.get(rid, 0.0)
            for rid, l_sc in sorted(lex_norm.items(), key=lambda kv: kv[1], reverse=True)[:m_cap]:
                if rid in scores:
                    continue
                m = store.meta.get(rid)
                if m is not None and m.is_synthetic and l_sc >= 0.5:
                    scores[rid] = dw * 0.8 + lw * l_sc
                else:
                    scores[rid] = lw * l_sc
        else:
            scores = lex_scores

        if not scores:
            return []

        # Seed with top lexical/entity hits (pruning weak single-word noise below configured ratio)
        # and run bounded multi-hop expansion so large corpora never starve multi-hop chains.
        ranked_seeds = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        min_seed_score = h_cfg.stage1_min_seed_ratio * ranked_seeds[0][1]
        selected_scores: dict[int, float] = {
            rid: sc for rid, sc in ranked_seeds[:m_cap] if sc >= min_seed_score
        }
        max_visited = max(m_cap * 8, 64)
        n_hop_seeds = min(h_cfg.stage1_hop_seeds, len(ranked_seeds))

        frontier: set[int] = {
            rid for rid, _ in ranked_seeds[:n_hop_seeds] if rid in selected_scores
        }
        for hop in range(1, max_hops + 1):
            if not frontier or len(selected_scores) >= max_visited:
                break
            next_frontier: set[int] = set()
            decay = h_cfg.stage1_hop_decay**hop

            for rid in sorted(frontier, key=lambda r: selected_scores.get(r, 0.0), reverse=True):
                meta = store.meta.get(rid)
                if meta is None:
                    continue
                parent_score = selected_scores[rid]
                hop_score = parent_score * decay

                # 1. Supersedes chain (both directions; forward newer updates keep full score)
                if meta.supersedes_id is not None:
                    old_nb = meta.supersedes_id
                    old_meta = store.meta.get(old_nb)
                    if (
                        old_meta is not None
                        and (old_meta.is_synthetic or old_meta.true_token_pos < live_window_floor)
                        and hop_score > selected_scores.get(old_nb, -1.0)
                    ):
                        selected_scores[old_nb] = hop_score
                        next_frontier.add(old_nb)
                if rid in store.superseded_by:
                    new_nb = store.superseded_by[rid]
                    new_meta = store.meta.get(new_nb)
                    if (
                        new_meta is not None
                        and (new_meta.is_synthetic or new_meta.true_token_pos < live_window_floor)
                        and parent_score > selected_scores.get(new_nb, -1.0)
                    ):
                        selected_scores[new_nb] = parent_score
                        next_frontier.add(new_nb)

                # 2. Shared entity_keys (multi-hop variable tracking; skip high-degree hubs)
                for ent in meta.entity_keys:
                    ent_set = store.entity_index.get(ent)
                    if not ent_set or len(ent_set) > h_cfg.stage1_max_entity_degree:
                        continue
                    for nb in ent_set:
                        nb_meta = store.meta.get(nb)
                        if nb_meta is None or (
                            not nb_meta.is_synthetic and nb_meta.true_token_pos >= live_window_floor
                        ):
                            continue
                        if hop_score > selected_scores.get(nb, -1.0):
                            selected_scores[nb] = hop_score
                            next_frontier.add(nb)
                            if len(selected_scores) >= max_visited:
                                break
                    if len(selected_scores) >= max_visited:
                        break
                if len(selected_scores) >= max_visited:
                    break
            frontier = next_frontier

        # Page full payloads from RAM LRU or SQLite
        ordered = sorted(selected_scores.items(), key=lambda kv: kv[1], reverse=True)[:m_cap]
        return [(store.get_record(rid), sc) for rid, sc in ordered]

    def _extract_global_pre_rope_kv(
        self,
        model: Any,
        cache: SGFCache,
        input_ids: Tensor,
        slice_start: int,
        slice_end: int,
    ) -> dict[int, tuple[Tensor, Tensor]]:
        """Run unpadded scratch prefill from pos 0 and extract pre-RoPE `(k_pre, v)` slice."""
        scratch = DynamicCache(config=cache.text_config)
        seq_len = int(input_ids.shape[1])
        pos_ids = torch.arange(seq_len, device=cache.device, dtype=torch.long).unsqueeze(0)

        with torch.inference_mode():
            _ = model(
                input_ids=input_ids,
                position_ids=pos_ids,
                past_key_values=scratch,
                use_cache=True,
            )

        slice_pos = torch.arange(slice_start, slice_end, device=cache.device, dtype=torch.float32)
        extracted: dict[int, tuple[Tensor, Tensor]] = {}
        for layer_idx in cache.global_layer_indices:
            layer_cache: Any = scratch.layers[layer_idx]
            k_post: Tensor = layer_cache.keys[0, :, slice_start:slice_end, :]  # [H_kv, M, D_h]
            v_slice: Tensor = layer_cache.values[0, :, slice_start:slice_end, :]
            k_pre = invert_rope_pos(k_post, slice_pos, cache.inv_freq)
            extracted[layer_idx] = (k_pre.detach().clone(), v_slice.detach().clone())

        return extracted

    def _probe_query_keys(
        self,
        model: Any,
        cache: SGFCache,
        query_ids: Tensor,
    ) -> dict[int, Tensor]:
        """Extract normalized pre-RoPE query-side keys from `query_ids` on global layers."""
        q_kv = self._extract_global_pre_rope_kv(
            model=model,
            cache=cache,
            input_ids=query_ids,
            slice_start=0,
            slice_end=int(query_ids.shape[1]),
        )
        return {idx: k_pre.float() for idx, (k_pre, _) in q_kv.items()}

    def rehydrate_and_rerank(
        self,
        model: Any,
        tokenizer: Any,
        cache: SGFCache,
        anchor_ids: list[int],
        query_text: str,
        candidates: list[tuple[OrbitalRecord, float]],
        max_tokens: int | None = None,
    ) -> tuple[dict[int, tuple[Tensor, Tensor]], list[OrbitalRecord]]:
        """Stage 2: Shared-weight KV rehydration, attention reranking & chronological packing.

        Never mutates `cache` or live Gated DeltaNet recurrent states.
        """
        r_max = cache.sgf_config.recalled_max if max_tokens is None else max_tokens
        if not candidates or r_max <= 0:
            return {}, []

        # Build query probe on global layers
        q_toks = tokenizer.encode(query_text, add_special_tokens=False)
        if not q_toks:
            return {}, []
        q_ids = torch.tensor([q_toks[-64:]], dtype=torch.long, device=cache.device)
        q_probe = self._probe_query_keys(model, cache, q_ids)

        max_pos = max(rec.true_token_pos for rec, _ in candidates) or 1
        max_idf = max(sc for _, sc in candidates) or 1.0

        rehydrated_items: list[
            tuple[float, OrbitalRecord, dict[int, tuple[Tensor, Tensor]], int]
        ] = []

        for rec, idf_score in candidates:
            prec_ids = (
                tokenizer.encode(rec.preceding_128tok_text, add_special_tokens=False)
                if rec.preceding_128tok_text
                else []
            )
            markup = f"[Memory t={rec.true_token_pos}] {rec.statement_text}\n"
            markup_ids = tokenizer.encode(markup, add_special_tokens=False)
            if not markup_ids:
                continue

            prefix_ids = anchor_ids + prec_ids
            full_ids = prefix_ids + markup_ids
            slice_start = len(prefix_ids)
            slice_end = len(full_ids)

            inp = torch.tensor([full_ids], dtype=torch.long, device=cache.device)
            kv_dict = self._extract_global_pre_rope_kv(
                model=model,
                cache=cache,
                input_ids=inp,
                slice_start=slice_start,
                slice_end=slice_end,
            )

            # Compute global-layer query-key dot-product probe score
            attn_scores: list[float] = []
            for layer_idx, (k_pre, _) in kv_dict.items():
                qk_probe = q_probe[layer_idx]  # [H_kv, Q, D_h]
                k_f = k_pre.float()  # [H_kv, M, D_h]
                dots = torch.matmul(qk_probe, k_f.transpose(-1, -2)) / math.sqrt(cache.head_dim)
                attn_scores.append(float(dots.max().item()))
            mean_max_dot = sum(attn_scores) / max(len(attn_scores), 1)

            recency_norm = float(rec.true_token_pos) / float(max_pos)
            idf_norm = float(idf_score) / float(max_idf)
            total_score = score_stage2_candidate(
                attn_score=mean_max_dot,
                idf_score=idf_norm,
                recency_norm=recency_norm,
                cfg=self.heuristics,
            )
            rehydrated_items.append((total_score, rec, kv_dict, len(markup_ids)))

        # Select top-ranked candidates fitting within R_max
        rehydrated_items.sort(key=lambda item: item[0], reverse=True)
        chosen: list[tuple[OrbitalRecord, dict[int, tuple[Tensor, Tensor]]]] = []
        used_tokens = 0
        for _, rec, kv_dict, tok_len in rehydrated_items:
            if used_tokens + tok_len > r_max:
                continue
            chosen.append((rec, kv_dict))
            used_tokens += tok_len

        if not chosen:
            return {}, []

        # Order chronologically by ascending true_token_pos (newest closest to bridge/window)
        chosen.sort(key=lambda item: item[0].true_token_pos)

        packed: dict[int, tuple[Tensor, Tensor]] = {}
        for layer_idx in cache.global_layer_indices:
            k_list = [kv_dict[layer_idx][0] for _, kv_dict in chosen]
            v_list = [kv_dict[layer_idx][1] for _, kv_dict in chosen]
            packed[layer_idx] = (torch.cat(k_list, dim=1), torch.cat(v_list, dim=1))

        return packed, [rec for rec, _ in chosen]
