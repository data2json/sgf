"""Two-Tier SGF Runner for vLLM V1 (Resident Field + Orbital Memory KV Rehydration).

Architecture & Current Constraints:
- Tier 1 (Resident Field): Pre-allocated `SGFFieldLayer`s (`anchor + gist + recalled + bridge
  + window`) inside `SGFAttentionBackend` (`CUSTOM`).
- Tier 2 (Orbital Memory): `OrbitalStore` (statement segmentation, structured-payload gating,
  `(entity, attribute)` superseding chains, 4 MB RAM inverted index + SQLite WAL paging) +
  `OrbitalRecall.select_stage1()` (IDF + 5-hop entity/superseding closure) + Stage 2
  shared-weight vLLM KV rehydration directly into `[recalled pool]` with zero prompt injection.
- **No NLL surprisal gating on vLLM:** Because vLLM's `LLM.generate()` does not expose full
  per-token prefill logits for the document body, `_index_body_statements()` relies on
  `OrbitalStore`'s structured-payload gate (`has_structured_payload`) rather than NLL surprisal.
- **Single-request serialization & in-process EngineCore:** Run with
  `VLLM_ENABLE_V1_MULTIPROCESSING=0` so `SGFVLLMRunner` shares the process with `EngineCore`.
  `ask_document()` acquires a process-wide lock because Stage 2 capture and `[recalled pool]`
  injection are isolated single-request operations (`num_reqs == 1`).
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from sgf.config import SGFConfig
from sgf.orbital_recall import OrbitalRecall
from sgf.orbital_store import OrbitalRecord, OrbitalStore
from sgf.runner import TurnResult, split_document_body_and_question_tail
from sgf.vllm_backend import (
    begin_rehydration_capture,
    clear_vllm_recalled_pool,
    end_rehydration_capture,
    get_active_sgf_impls,
    set_vllm_recalled_pool,
)

_RUNNER_LOCK = threading.Lock()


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


class SGFVLLMRunner:
    """Two-tier SGF orchestrator for vLLM V1 (`SGFAttentionBackend` + `OrbitalStore`)."""

    def __init__(
        self,
        llm: Any,
        sgf_config: SGFConfig | None = None,
        system_prompt: str = "",
        db_path: str | Path | None = None,
    ) -> None:
        self.llm = llm
        self.tokenizer = llm.get_tokenizer()
        self.config = sgf_config or SGFConfig()
        self.system_prompt = system_prompt
        self.anchor_ids: list[int] = (
            self.tokenizer.encode(system_prompt, add_special_tokens=False) if system_prompt else []
        )
        self.store = OrbitalStore(heuristics=self.config.heuristics, db_path=db_path)
        self.recall = OrbitalRecall(heuristics=self.config.heuristics)
        self._turn_id: int = 0

    def close(self) -> None:
        clear_vllm_recalled_pool()
        self.store.close()

    def _index_body_statements(
        self,
        body_text: str,
        base_token_pos: int,
        approx_n_tokens: int | None = None,
        pretokenized_ids: list[int] | None = None,
    ) -> int:
        """Segment `body_text` into statements and admit structured spans into OrbitalStore.

        Note: vLLM `LLM.generate()` does not return per-token prefill logits for the full body,
        so this path uses `OrbitalStore`'s structured-payload gate (`has_structured_payload`)
        rather than NLL surprisal gating.
        """
        n_tok = (
            approx_n_tokens
            if approx_n_tokens is not None
            else len(self.tokenizer.encode(body_text, add_special_tokens=False))
        )
        if n_tok <= 0:
            return base_token_pos
        self.store.ingest_text(
            text=body_text,
            token_surprisals=torch.empty(0, dtype=torch.float32),
            true_pos_start=base_token_pos,
            turn_id=self._turn_id,
            tokenizer=self.tokenizer,
            track_word_freq=True,
            uniform_surprisal=self.config.heuristics.surprisal_mean_nats + 0.25,
            pretokenized_ids=pretokenized_ids,
        )
        end_pos = base_token_pos + n_tok
        self.store.write_eof_frequency_summary(
            true_token_pos=end_pos,
            turn_id=self._turn_id,
            tokenizer=self.tokenizer,
        )
        return end_pos

    def _rehydrate_candidates_vllm(
        self,
        candidates: list[tuple[OrbitalRecord, float]],
    ) -> tuple[list[tuple[Tensor, Tensor]], list[OrbitalRecord]]:
        """Stage 2: Rehydrate candidate records via shared-weight vLLM ephemeral scratch prefill."""
        impls = get_active_sgf_impls()
        if not impls:
            raise RuntimeError(
                "No active SGFAttentionImpl layers found in this process. "
                "SGFVLLMRunner requires VLLM_ENABLE_V1_MULTIPROCESSING=0 and "
                "attention_config={'backend': 'CUSTOM'}."
            )
        if not candidates:
            return [], []

        from vllm import SamplingParams

        r_max = self.config.recalled_max
        filtered = filter_superseded_candidates(candidates)
        # Sort by Stage 1 score descending to pick top candidates fitting R_max.
        ranked = sorted(filtered, key=lambda x: x[1], reverse=True)
        chosen: list[OrbitalRecord] = []
        tok_budget = 0
        for rec, _ in ranked:
            markup = f"\n[Memory] {rec.statement_text}\n"
            m_ids = self.tokenizer.encode(markup, add_special_tokens=False)
            if not m_ids:
                continue
            if tok_budget + len(m_ids) > r_max:
                if not chosen:
                    chosen.append(rec)
                    tok_budget += min(len(m_ids), r_max)
                break
            chosen.append(rec)
            tok_budget += len(m_ids)

        if not chosen:
            return [], []

        # Order selected records chronologically (newest closest to bridge/window).
        chosen.sort(key=lambda r: r.true_token_pos)
        n_layers = len(impls)
        per_layer_k: list[list[Tensor]] = [[] for _ in range(n_layers)]
        per_layer_v: list[list[Tensor]] = [[] for _ in range(n_layers)]

        sp_rehydrate = SamplingParams(temperature=0.0, max_tokens=1)
        for rec in chosen:
            markup = f"\n[Memory] {rec.statement_text}\n"
            markup_ids = self.tokenizer.encode(markup, add_special_tokens=False)
            prec_ids = (
                self.tokenizer.encode(rec.preceding_128tok_text, add_special_tokens=False)[-128:]
                if rec.preceding_128tok_text
                else []
            )
            prefix_ids = self.anchor_ids + prec_ids
            full_ids = prefix_ids + markup_ids
            span_start = len(prefix_ids)
            span_end = len(full_ids)

            begin_rehydration_capture(span_start, span_end)
            try:
                self.llm.generate(
                    [{"prompt_token_ids": full_ids}],
                    sp_rehydrate,
                    use_tqdm=False,
                )
            finally:
                captured = end_rehydration_capture()

            if len(captured) != n_layers:
                raise RuntimeError(
                    f"Incomplete Stage 2 KV capture for record {rec.record_id}: "
                    f"expected {n_layers} global layers, got {len(captured)}."
                )
            for l_idx, (k_pre, v_t) in enumerate(captured):
                per_layer_k[l_idx].append(k_pre)
                per_layer_v[l_idx].append(v_t)

        packed: list[tuple[Tensor, Tensor]] = []
        for l_idx in range(n_layers):
            if not per_layer_k[l_idx]:
                return [], []
            k_cat = torch.cat(per_layer_k[l_idx], dim=1)[:, :r_max, :]
            v_cat = torch.cat(per_layer_v[l_idx], dim=1)[:, :r_max, :]
            packed.append((k_cat, v_cat))

        return packed, chosen

    def ask_document(
        self,
        document_text: str,
        question: str | None = None,
        sampling_params: Any = None,
        enable_thinking: bool = False,
    ) -> TurnResult:
        """Run Two-Tier SGF long-document QA through vLLM with zero prompt injection.

        Serialized via `_RUNNER_LOCK` because Stage 2 capture and `[recalled pool]` injection
        operate on an isolated single-request batch (`num_reqs == 1`).
        """
        from vllm import SamplingParams

        with _RUNNER_LOCK:
            if self.config.enable_orbital and not get_active_sgf_impls():
                raise RuntimeError(
                    "No active SGFAttentionImpl layers found in this process. "
                    "SGFVLLMRunner requires VLLM_ENABLE_V1_MULTIPROCESSING=0 and "
                    "attention_config={'backend': 'CUSTOM'}."
                )

            clear_vllm_recalled_pool()
            self._turn_id += 1

            if question is None:
                body_text, q_text = split_document_body_and_question_tail(document_text)
            else:
                body_text, q_text = document_text, question

            # Build the unmodified chat prompt (recalled memories NEVER touch this prompt text)
            msgs = []
            if self.system_prompt:
                msgs.append({"role": "system", "content": self.system_prompt})
            user_content = f"{body_text}\n\n{q_text}" if q_text else body_text
            msgs.append({"role": "user", "content": user_content})
            prompt_text = self.tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
            prompt_ids = self.tokenizer.encode(prompt_text, add_special_tokens=False)
            total_prompt_tokens = len(prompt_ids)

            recalled_records: list[OrbitalRecord] = []
            try:
                if self.config.enable_orbital and q_text:
                    # 1. Index document body into OrbitalStore (structured-payload gate)
                    self._index_body_statements(
                        body_text,
                        base_token_pos=len(self.anchor_ids),
                        approx_n_tokens=max(1, total_prompt_tokens - len(self.anchor_ids)),
                    )

                    # 2. Stage 1 lexical IDF + 5-hop entity/superseding selection
                    live_window_floor = max(0, total_prompt_tokens - self.config.window_size)
                    stage1 = self.recall.select_stage1(
                        query_text=q_text,
                        store=self.store,
                        live_window_floor=live_window_floor,
                    )

                    # 3. Stage 2 shared-weight vLLM KV rehydration into [recalled pool]
                    if stage1:
                        packed_kv, recalled_records = self._rehydrate_candidates_vllm(stage1)
                        if packed_kv:
                            # Inject on the final chunk containing the question + decode steps
                            q_len_est = len(self.tokenizer.encode(q_text, add_special_tokens=False))
                            inject_at = max(1, total_prompt_tokens - q_len_est - 16)
                            set_vllm_recalled_pool(packed_kv, inject_at_token=inject_at)

                sp = sampling_params or SamplingParams(temperature=0.0, max_tokens=32)
                outs = self.llm.generate([{"prompt_token_ids": prompt_ids}], sp, use_tqdm=False)
                answer = outs[0].outputs[0].text.strip()

                impls = get_active_sgf_impls()
                resident_bytes = sum(imp.pool.total_resident_bytes() for imp in impls)
                self.store.page_lru_to_disk()
            finally:
                clear_vllm_recalled_pool()

            return TurnResult(
                answer=answer,
                recalled_records=recalled_records,
                total_tokens=total_prompt_tokens + len(outs[0].outputs[0].token_ids),
                resident_vram_mb=resident_bytes / (1024**2),
                sqlite_size_bytes=self.store.sqlite_size_bytes(),
            )
