"""Batched in-process multi-episode SGF runner for high-throughput GRPO rollouts.

Steps `B` independent episodes simultaneously through a single shared `model` and
batched `SGFCache(batch_size=B)` while keeping each episode's `OrbitalStore` isolated.
"""

from __future__ import annotations

import inspect
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from sgf.cache import SGFCache, _resolve_text_backbone
from sgf.config import SGFConfig
from sgf.orbital_recall import OrbitalRecall, filter_superseded_candidates
from sgf.orbital_store import OrbitalStore
from sgf.runner import _build_default_sink_lut


class SGFBatchRunner:
    """Runs `B` isolated SGF episodes in lockstep batches on one shared model."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        batch_size: int,
        sgf_config: SGFConfig | None = None,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        anchor_target: int = 0,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.batch_size = max(1, int(batch_size))
        self.config = sgf_config or SGFConfig()
        self.device = torch.device(device)
        self.dtype = dtype

        sink_lut = (
            _build_default_sink_lut(tokenizer, model.config, self.device)
            if self.config.enable_sink_filter
            else None
        )
        self.cache = SGFCache(
            model_config=model.config,
            sgf_config=self.config,
            device=self.device,
            dtype=self.dtype,
            sink_token_lut=sink_lut,
            anchor_target=anchor_target,
            batch_size=self.batch_size,
        )
        self.stores: list[OrbitalStore] = [
            OrbitalStore(heuristics=self.config.heuristics) for _ in range(self.batch_size)
        ]
        self.recall = OrbitalRecall(heuristics=self.config.heuristics)

        self._prev_last_logits: list[Tensor | None] = [None] * self.batch_size
        self._recent_contexts: list[str] = [""] * self.batch_size
        self._turn_ids: list[int] = [0] * self.batch_size
        self._dense_hook_handle: Any = None
        self._capture_hidden: bool = False
        self._captured_hidden: Tensor | None = None
        try:
            sig = inspect.signature(self.model.forward)
            self._supports_logits_to_keep: bool = "logits_to_keep" in sig.parameters
        except (TypeError, ValueError):
            self._supports_logits_to_keep = False

        self.activate()

    def _attach_dense_hook(self) -> None:
        base_model = _resolve_text_backbone(self.model)
        layers_mod = getattr(base_model, "layers", None)
        if layers_mod is None or len(layers_mod) == 0:
            return
        num_layers = len(layers_mod)
        target_idx = min(
            num_layers - 1,
            max(0, int(round(self.config.heuristics.dense_layer_fraction * num_layers))),
        )
        global_indices = sorted(self.cache.field_layers.keys())
        layer_idx = (
            min(global_indices, key=lambda idx: (abs(idx - target_idx), idx))
            if global_indices
            else target_idx
        )

        def _hook(_mod: Any, _inp: Any, out: Any) -> None:
            if not self._capture_hidden:
                return
            h = out[0] if isinstance(out, tuple) else out
            if isinstance(h, Tensor):
                self._captured_hidden = h.detach()

        self._dense_hook_handle = layers_mod[layer_idx].register_forward_hook(_hook)

    def activate(self) -> None:
        """Attach batched `SGFCache` and dense hidden-state hook to `self.model`."""
        self.cache.attach_to_model(self.model)
        if (
            self.config.enable_orbital
            and self.config.heuristics.enable_dense_retrieval
            and self._dense_hook_handle is None
        ):
            self._attach_dense_hook()

    def deactivate(self) -> None:
        """Detach all hooks from `self.model`."""
        if self._dense_hook_handle is not None:
            self._dense_hook_handle.remove()
            self._dense_hook_handle = None
        self.cache.detach()

    def close(self) -> None:
        """Detach hooks and close all per-episode SQLite stores."""
        self.deactivate()
        for st in self.stores:
            st.close()

    def _gather_linear_states(self, active_indices: list[int]) -> dict[int, dict[str, Any]] | None:
        """Slice DeltaNet linear states to `active_indices` when `len(active) < batch_size`."""
        if len(active_indices) == self.batch_size:
            return None
        idx_t = torch.tensor(active_indices, dtype=torch.long, device=self.device)
        saved: dict[int, dict[str, Any]] = {}
        for l_idx, layer_obj in enumerate(self.cache.layers):
            if l_idx in self.cache.field_layers:
                continue
            lo: Any = layer_obj
            c_states = getattr(lo, "conv_states", None)
            r_states = getattr(lo, "recurrent_states", None)
            if not c_states and not r_states:
                continue
            saved[l_idx] = {
                "conv": dict(c_states) if c_states else {},
                "rec": dict(r_states) if r_states else {},
            }
            if c_states:
                for k, v in list(c_states.items()):
                    if isinstance(v, Tensor) and v.shape[0] == self.batch_size:
                        c_states[k] = v.index_select(0, idx_t)
            if r_states:
                for k, v in list(r_states.items()):
                    if isinstance(v, Tensor) and v.shape[0] == self.batch_size:
                        r_states[k] = v.index_select(0, idx_t)
        return saved

    def _scatter_linear_states(
        self, active_indices: list[int], saved: dict[int, dict[str, Any]] | None
    ) -> None:
        """Scatter updated `[B_act, ...]` DeltaNet linear states back into full `[B, ...]`."""
        if saved is None:
            return
        idx_t = torch.tensor(active_indices, dtype=torch.long, device=self.device)
        b_act = len(active_indices)
        with torch.inference_mode():
            for l_idx, layer_obj in enumerate(self.cache.layers):
                if l_idx in self.cache.field_layers:
                    continue
                lo: Any = layer_obj
                st = saved.get(l_idx, {})
                saved_conv: dict[Any, Any] = st.get("conv", {})
                saved_rec: dict[Any, Any] = st.get("rec", {})
                c_states = getattr(lo, "conv_states", None)
                r_states = getattr(lo, "recurrent_states", None)
                if c_states:
                    for k, cur_v in list(c_states.items()):
                        if isinstance(cur_v, Tensor) and cur_v.shape[0] == b_act:
                            prev = saved_conv.get(k)
                            if isinstance(prev, Tensor) and prev.shape[0] == self.batch_size:
                                full_v = prev.clone()
                            else:
                                full_v = torch.zeros(
                                    (self.batch_size, *cur_v.shape[1:]),
                                    dtype=cur_v.dtype,
                                    device=cur_v.device,
                                )
                            full_v.index_copy_(0, idx_t, cur_v)
                            c_states[k] = full_v
                if r_states:
                    for k, cur_v in list(r_states.items()):
                        if isinstance(cur_v, Tensor) and cur_v.shape[0] == b_act:
                            prev = saved_rec.get(k)
                            if isinstance(prev, Tensor) and prev.shape[0] == self.batch_size:
                                full_v = prev.clone()
                            else:
                                full_v = torch.zeros(
                                    (self.batch_size, *cur_v.shape[1:]),
                                    dtype=cur_v.dtype,
                                    device=cur_v.device,
                                )
                            full_v.index_copy_(0, idx_t, cur_v)
                            r_states[k] = full_v

    def encode_texts_embeddings(self, texts: list[str]) -> list[Tensor]:
        """Batch-encode short texts at pos=0 (`use_cache=False`) into L2-normalized `[H]` vecs."""
        if (
            not texts
            or self._dense_hook_handle is None
            or not self.config.heuristics.enable_dense_retrieval
        ):
            return []
        encoded = [self.tokenizer.encode(t, add_special_tokens=False) for t in texts]
        non_empty = [i for i, ids in enumerate(encoded) if ids]
        if not non_empty:
            return []
        pad_id = getattr(self.tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = getattr(self.tokenizer, "eos_token_id", 0) or 0
        max_len = max(len(encoded[i]) for i in non_empty)
        bsz = len(non_empty)
        inp = torch.full((bsz, max_len), int(pad_id), dtype=torch.long, device=self.device)
        attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=self.device)
        for row, i in enumerate(non_empty):
            seq = encoded[i]
            inp[row, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=self.device)
            attn_mask[row, : len(seq)] = 1

        self._captured_hidden = None
        self._capture_hidden = True
        try:
            with torch.inference_mode():
                fwd_kwargs: dict[str, Any] = {
                    "input_ids": inp,
                    "attention_mask": attn_mask,
                    "use_cache": False,
                }
                if self._supports_logits_to_keep:
                    fwd_kwargs["logits_to_keep"] = 1
                _ = self.model(**fwd_kwargs)
            h = self._captured_hidden
        finally:
            self._capture_hidden = False
            self._captured_hidden = None
        if h is None or h.ndim != 3:
            return []
        mask_f = attn_mask.unsqueeze(-1).to(dtype=torch.float32)
        pooled = (h.float() * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        normed = F.normalize(pooled, dim=-1).cpu()
        out_vecs = [torch.zeros((normed.shape[-1],), dtype=torch.float32)] * len(texts)
        for row, i in enumerate(non_empty):
            out_vecs[i] = normed[row]
        return out_vecs

    def prefill_batch(
        self,
        texts: list[str],
        active_indices: list[int],
        chunk_size: int = 2048,
        ingest_to_store: bool = True,
    ) -> None:
        """Stream `texts` for `active_indices` in batched left-padded chunks.

        Left-padding ensures every episode ends on its real final token at index
        `t_max - 1` so `causal_conv1d` / Gated DeltaNet recurrent states are never
        shifted through trailing zero-padded tokens before autoregressive decode.
        """
        if not active_indices:
            return
        encoded = [list(self.tokenizer.encode(t, add_special_tokens=False)) for t in texts]
        max_total = max((len(e) for e in encoded), default=0)
        if max_total == 0:
            return

        pad_id = getattr(self.tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = getattr(self.tokenizer, "eos_token_id", 0) or 0

        need_full_logits = bool(ingest_to_store and self.config.enable_orbital)
        # Cap [B_mb, T_max, V] lm_head peak to <= ~1 GB (2048 tokens * 248K vocab * 2B)
        max_prefill_tokens = 2048 if need_full_logits else 16384

        for start in range(0, max_total, chunk_size):
            # Keep only episodes that still have tokens in this chunk
            all_sub_rows = [
                (row_i, ep, encoded[row_i][start : start + chunk_size])
                for row_i, ep in enumerate(active_indices)
                if start < len(encoded[row_i])
            ]
            if not all_sub_rows:
                continue

            chunk_t_max = max(len(seq) for _, _, seq in all_sub_rows)
            mb_size = max(1, max_prefill_tokens // max(chunk_t_max, 1))
            for mb_start in range(0, len(all_sub_rows), mb_size):
                sub_rows = all_sub_rows[mb_start : mb_start + mb_size]
                sub_active = [ep for _, ep, _ in sub_rows]
                sub_seqs = [seq for _, _, seq in sub_rows]
                valid_lens = [len(seq) for seq in sub_seqs]
                t_max = max(valid_lens)
                pad_lefts = [t_max - vlen for vlen in valid_lens]
                b_cur = len(sub_active)

                inp = torch.full((b_cur, t_max), int(pad_id), dtype=torch.long, device=self.device)
                attn_mask = torch.zeros((b_cur, t_max), dtype=torch.long, device=self.device)
                pos_ids = torch.zeros((b_cur, t_max), dtype=torch.long, device=self.device)
                true_starts = [self.cache.batch_total_tokens[ep] for ep in sub_active]

                for r_i, (ep, seq, pad_l) in enumerate(
                    zip(sub_active, sub_seqs, pad_lefts, strict=True)
                ):
                    vlen = len(seq)
                    inp[r_i, pad_l:] = torch.tensor(seq, dtype=torch.long, device=self.device)
                    attn_mask[r_i, pad_l:] = 1
                    q0 = self.cache.get_seq_length_for(ep)
                    pos_ids[r_i, pad_l:] = torch.arange(q0, q0 + vlen, device=self.device)

                want_hs = (
                    need_full_logits
                    and self._dense_hook_handle is not None
                    and self.config.heuristics.enable_dense_retrieval
                )
                saved_lin = self._gather_linear_states(sub_active)
                self.cache.set_active_batch(sub_active, pad_lefts=pad_lefts)
                self.cache.set_pending_token_ids(inp)
                self._captured_hidden = None
                self._capture_hidden = want_hs
                try:
                    with torch.inference_mode():
                        fwd_kwargs: dict[str, Any] = {
                            "input_ids": inp,
                            "attention_mask": attn_mask,
                            "position_ids": pos_ids,
                            "past_key_values": self.cache,
                            "use_cache": True,
                        }
                        if not need_full_logits and self._supports_logits_to_keep:
                            fwd_kwargs["logits_to_keep"] = 1
                        out = self.model(**fwd_kwargs)
                        logits_b: Tensor = out.logits  # [B_cur, T_max or 1, V]
                        hs_b = self._captured_hidden if want_hs else None
                finally:
                    self._capture_hidden = False
                    self._captured_hidden = None
                    self.cache.set_active_batch(None, pad_lefts=None)
                    self._scatter_linear_states(sub_active, saved_lin)

                # Per-episode surprisals + orbital admission + batched pos=0 embeddings
                all_admitted: list[tuple[int, Any]] = []
                for r_i, (ep, seq, vlen, pad_l) in enumerate(
                    zip(sub_active, sub_seqs, valid_lens, pad_lefts, strict=True)
                ):
                    if not need_full_logits:
                        self._prev_last_logits[ep] = logits_b[r_i, -1].detach().clone()
                        continue

                    logits_i = logits_b[r_i, pad_l:]
                    tok_i = inp[r_i, pad_l:]
                    surp = torch.zeros((vlen,), dtype=torch.float32, device=self.device)
                    prev_l = self._prev_last_logits[ep]
                    if prev_l is not None:
                        surp[0] = F.cross_entropy(
                            prev_l.float().unsqueeze(0), tok_i[0:1], reduction="none"
                        )[0]
                    if vlen > 1:
                        for s in range(0, vlen - 1, 256):
                            e = min(s + 256, vlen - 1)
                            surp[s + 1 : e + 1] = F.cross_entropy(
                                logits_i[s:e].float(), tok_i[s + 1 : e + 1], reduction="none"
                            )
                    self._prev_last_logits[ep] = logits_i[-1].detach().clone()

                    chunk_text = str(self.tokenizer.decode(seq, skip_special_tokens=True))
                    hs_i = hs_b[r_i, pad_l:] if (hs_b is not None and hs_b.ndim == 3) else None
                    admitted = self.stores[ep].ingest_text(
                        text=chunk_text,
                        token_surprisals=surp,
                        true_pos_start=true_starts[r_i],
                        turn_id=self._turn_ids[ep],
                        tokenizer=self.tokenizer,
                        preceding_context_text=self._recent_contexts[ep],
                        track_word_freq=False,
                        hidden_states=hs_i,
                    )
                    for rec in admitted:
                        all_admitted.append((ep, rec))
                    self._recent_contexts[ep] = (self._recent_contexts[ep] + " " + chunk_text)[
                        -1024:
                    ]

                if all_admitted and want_hs:
                    clean_vecs = self.encode_texts_embeddings(
                        [rec.statement_text for _, rec in all_admitted]
                    )
                    for (ep, rec), vec in zip(all_admitted, clean_vecs, strict=True):
                        self.stores[ep].add_embedding(rec.record_id, vec)

    def recall_batch(self, queries: list[str], active_indices: list[int]) -> list[int]:
        """Run batched dense+lexical Stage 1 & Stage 2 KV rehydration for `active_indices`."""
        recalled_counts = [0] * len(active_indices)
        if not self.config.enable_orbital or not active_indices:
            return recalled_counts

        q_embs = self.encode_texts_embeddings(queries)
        for r_i, (ep, q_text) in enumerate(zip(active_indices, queries, strict=True)):
            store = self.stores[ep]
            if not q_text or len(store.meta) == 0:
                self.cache.clear_recalled_pool(batch_idx=ep)
                continue
            first_layer = next(iter(self.cache.batch_field_layers[ep].values()))
            live_floor = max(0, self.cache.batch_total_tokens[ep] - first_layer.window_len)
            q_emb = q_embs[r_i] if r_i < len(q_embs) else None
            cands = filter_superseded_candidates(
                self.recall.select_stage1(
                    query_text=q_text,
                    store=store,
                    live_window_floor=live_floor,
                    query_embedding=q_emb,
                )
            )
            if cands:
                rehydrated_kv, recalled_recs = self.recall.rehydrate_and_rerank(
                    model=self.model,
                    tokenizer=self.tokenizer,
                    cache=self.cache,
                    anchor_ids=[],
                    query_text=q_text,
                    candidates=cands,
                )
                self.cache.set_recalled_pool(rehydrated_kv, batch_idx=ep)
                recalled_counts[r_i] = len(recalled_recs)
            else:
                self.cache.clear_recalled_pool(batch_idx=ep)
        return recalled_counts

    def generate_batch_with_logprobs(
        self,
        active_indices: list[int],
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        presence_penalty: float = 0.0,
        repetition_penalty: float = 1.0,
        stop_token_ids: set[int] | None = None,
    ) -> tuple[list[str], list[list[int]], list[list[float]]]:
        """Lockstep `[B_act, 1]` autoregressive decode returning `(texts, token_ids, logprobs)`."""
        b_init = len(active_indices)
        gen_ids: list[list[int]] = [[] for _ in range(b_init)]
        gen_lps: list[list[float]] = [[] for _ in range(b_init)]
        if b_init == 0:
            return [], [], []

        eos_ids: set[int] = set(stop_token_ids) if stop_token_ids is not None else set()
        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        if eos_id is not None:
            eos_ids.add(int(eos_id))

        seen_per_row: list[set[int]] = [set() for _ in range(b_init)]
        # Track rows still generating: list of (local_row_idx, episode_idx)
        live: list[tuple[int, int]] = [
            (r_i, ep)
            for r_i, ep in enumerate(active_indices)
            if self._prev_last_logits[ep] is not None
        ]

        for _ in range(max_new_tokens):
            if not live:
                break

            next_tokens: list[int] = []
            still_live: list[tuple[int, int]] = []

            for r_i, ep in live:
                prev_l = self._prev_last_logits[ep]
                assert prev_l is not None
                logits = prev_l.float().clone()
                seen = seen_per_row[r_i]
                if seen:
                    idx = torch.tensor(list(seen), dtype=torch.long, device=logits.device)
                    if presence_penalty != 0.0:
                        logits[idx] -= presence_penalty
                    if repetition_penalty != 1.0:
                        vals = logits[idx]
                        logits[idx] = torch.where(
                            vals > 0, vals / repetition_penalty, vals * repetition_penalty
                        )

                if temperature <= 0.0:
                    log_probs = F.log_softmax(logits, dim=-1)
                    tok = int(logits.argmax().item())
                    lp = float(log_probs[tok].item())
                else:
                    scaled = logits / temperature
                    if top_k > 0 and top_k < scaled.numel():
                        kth = torch.topk(scaled, top_k).values[-1]
                        scaled = scaled.masked_fill(scaled < kth, float("-inf"))
                    if 0.0 < top_p < 1.0:
                        sorted_logits, sorted_idx = torch.sort(scaled, descending=True)
                        cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                        remove = cum_probs > top_p
                        remove[1:] = remove[:-1].clone()
                        remove[0] = False
                        scaled = scaled.scatter(
                            0, sorted_idx, sorted_logits.masked_fill(remove, float("-inf"))
                        )
                    log_probs = F.log_softmax(scaled, dim=-1)
                    probs = log_probs.exp()
                    tok = int(torch.multinomial(probs, num_samples=1).item())
                    lp = float(log_probs[tok].item())

                if tok in eos_ids:
                    continue
                gen_ids[r_i].append(tok)
                gen_lps[r_i].append(lp)
                seen.add(tok)
                next_tokens.append(tok)
                still_live.append((r_i, ep))

            live = still_live
            if not live:
                break

            # Single batched [B_live, 1] forward step for all surviving episodes!
            live_eps = [ep for _, ep in live]
            inp = torch.tensor(next_tokens, dtype=torch.long, device=self.device).unsqueeze(1)
            pos_ids = torch.tensor(
                [[self.cache.get_seq_length_for(ep)] for ep in live_eps],
                dtype=torch.long,
                device=self.device,
            )
            saved_lin = self._gather_linear_states(live_eps)
            self.cache.set_active_batch(live_eps, pad_lefts=[0] * len(live_eps))
            self.cache.set_pending_token_ids(inp)
            try:
                with torch.inference_mode():
                    out = self.model(
                        input_ids=inp,
                        position_ids=pos_ids,
                        past_key_values=self.cache,
                        use_cache=True,
                    )
                    logits_step: Tensor = out.logits[:, -1, :]  # [B_live, V]
            finally:
                self.cache.set_active_batch(None, pad_lefts=None)
                self._scatter_linear_states(live_eps, saved_lin)

            for k_i, ep in enumerate(live_eps):
                self._prev_last_logits[ep] = logits_step[k_i].detach().clone()

        texts = [str(self.tokenizer.decode(ids, skip_special_tokens=True)) for ids in gen_ids]
        return texts, gen_ids, gen_lps
