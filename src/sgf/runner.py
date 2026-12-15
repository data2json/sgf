"""End-to-end SGF turn & long-document control flow (SPEC Sec. 5)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from sgf.cache import SGFCache
from sgf.config import SGFConfig
from sgf.field import build_sink_token_lut
from sgf.orbital_recall import OrbitalRecall, filter_superseded_candidates
from sgf.orbital_store import OrbitalRecord, OrbitalStore


def _build_default_sink_lut(tokenizer: Any, model_config: Any, device: torch.device) -> Tensor:
    """Build boolean sink-token LUT for special tokens and pure punctuation/whitespace."""
    tc = getattr(model_config, "text_config", None) or model_config
    cfg_vocab = int(getattr(tc, "vocab_size", 0) or 0)
    tok_vocab = int(getattr(tokenizer, "vocab_size", 0) or 0)
    tok_len = len(tokenizer) if hasattr(tokenizer, "__len__") else 0
    vocab_size = max(cfg_vocab, tok_vocab, tok_len, 256) + 64

    sink_ids: set[int] = set(int(i) for i in getattr(tokenizer, "all_special_ids", []) if i >= 0)
    for probe in (" ", "\n", "\t", "\r\n", ".", ",", ";", ":", "!", "?"):
        try:
            ids = tokenizer.encode(probe, add_special_tokens=False)
        except Exception:  # noqa: BLE001
            continue
        if len(ids) == 1 and ids[0] >= 0:
            sink_ids.add(int(ids[0]))
    return build_sink_token_lut(vocab_size, sorted(sink_ids), device=device)


def split_document_body_and_question_tail(raw_text: str) -> tuple[str, str]:
    """Split a long document into `(body, question_tail)` on the last paragraph boundary."""
    stripped = raw_text.rstrip()
    idx = stripped.rfind("\n\n")
    if idx != -1 and idx > len(stripped) // 2:
        return stripped[:idx].rstrip(), stripped[idx + 2 :].strip()
    idx_nl = stripped.rfind("\n")
    if idx_nl != -1 and idx_nl > len(stripped) // 2:
        return stripped[:idx_nl].rstrip(), stripped[idx_nl + 1 :].strip()
    return stripped, ""


@dataclass
class TurnResult:
    """Structured output and decoupled diagnostics for one SGF turn."""

    answer: str
    recalled_records: list[OrbitalRecord]
    total_tokens: int
    resident_vram_mb: float
    sqlite_size_bytes: int


class SGFRunner:
    """Orchestrates SGFCache, OrbitalStore, and OrbitalRecall for unmodified LLMs."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        sgf_config: SGFConfig | None = None,
        system_prompt: str = "",
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        db_path: str | Path | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.config = sgf_config or SGFConfig()
        self.device = torch.device(device)
        self.dtype = dtype

        self.anchor_ids: list[int] = (
            tokenizer.encode(system_prompt, add_special_tokens=False) if system_prompt else []
        )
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
            anchor_target=len(self.anchor_ids),
        )
        self.cache.attach_to_model(model)

        self.store = OrbitalStore(heuristics=self.config.heuristics, db_path=db_path)
        self.recall = OrbitalRecall(heuristics=self.config.heuristics)

        self._prev_last_logit: Tensor | None = None
        self._recent_context_text: str = ""
        self._turn_id: int = 0

        if self.anchor_ids:
            self._feed_token_ids(
                torch.tensor(self.anchor_ids, dtype=torch.long, device=self.device)
            )

    def close(self) -> None:
        self.cache.detach()
        self.store.close()

    def _feed_token_ids(self, token_ids: Tensor) -> tuple[Tensor, Tensor]:
        """Run one unpadded forward pass and return `(last_logit, token_surprisals_fp32)`.

        Carries `self._prev_last_logit` across chunk boundaries so token 0 of every
        chunk > 0 receives an exact fp32 NLL surprisal score.
        """
        n_tok = int(token_ids.numel())
        inp = token_ids.unsqueeze(0)  # [1, N]
        self.cache.set_pending_token_ids(token_ids)

        with torch.inference_mode():
            out = self.model(input_ids=inp, past_key_values=self.cache, use_cache=True)
            logits: Tensor = out.logits[0]  # [N, V]

        # Compute exact continuous fp32 NLL for all N tokens
        surprisals = torch.zeros((n_tok,), dtype=torch.float32, device=self.device)
        if self._prev_last_logit is not None:
            nll0 = F.cross_entropy(
                self._prev_last_logit.float().unsqueeze(0),
                token_ids[0:1],
                reduction="none",
            )
            surprisals[0] = nll0[0]
        if n_tok > 1:
            # Tile fp32 cross-entropy in 256-token slices to avoid a ~2 GB [N, V] fp32 spike
            for s in range(0, n_tok - 1, 256):
                e = min(s + 256, n_tok - 1)
                surprisals[s + 1 : e + 1] = F.cross_entropy(
                    logits[s:e].float(),
                    token_ids[s + 1 : e + 1],
                    reduction="none",
                )

        self._prev_last_logit = logits[-1].detach().clone()
        return self._prev_last_logit, surprisals

    def feed_chunks(
        self,
        text: str,
        chunk_size: int = 2048,
        ingest_to_store: bool = True,
        track_word_freq: bool = False,
    ) -> Tensor:
        """Stream `text` in unpadded chunks, ingesting into OrbitalStore with continuous NLL."""
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if not ids:
            return torch.zeros((0,), dtype=torch.float32, device=self.device)

        all_surprisals: list[Tensor] = []
        cursor = 0
        total_len = len(ids)

        while cursor < total_len:
            end = min(cursor + chunk_size, total_len)
            chunk_ids_list = ids[cursor:end]
            chunk_tensor = torch.tensor(chunk_ids_list, dtype=torch.long, device=self.device)
            true_pos_start = self.cache.total_tokens

            _, chunk_surp = self._feed_token_ids(chunk_tensor)
            all_surprisals.append(chunk_surp)

            if ingest_to_store and self.config.enable_orbital:
                chunk_text = self.tokenizer.decode(chunk_ids_list, skip_special_tokens=True)
                self.store.ingest_text(
                    text=chunk_text,
                    token_surprisals=chunk_surp,
                    true_pos_start=true_pos_start,
                    turn_id=self._turn_id,
                    tokenizer=self.tokenizer,
                    preceding_context_text=self._recent_context_text,
                    track_word_freq=track_word_freq,
                )
                self._recent_context_text = (self._recent_context_text + " " + chunk_text)[-1024:]

            cursor = end

        return torch.cat(all_surprisals, dim=0)

    def generate_greedy(self, max_new_tokens: int = 32) -> str:
        """Autoregressively decode up to `max_new_tokens` using greedy argmax."""
        return self.generate(max_new_tokens=max_new_tokens, temperature=0.0)

    def generate(
        self,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        presence_penalty: float = 0.0,
        repetition_penalty: float = 1.0,
    ) -> str:
        """Autoregressively decode up to `max_new_tokens` with optional sampling & penalties."""
        if self._prev_last_logit is None:
            return ""

        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        generated: list[int] = []
        seen: set[int] = set()
        logits = self._prev_last_logit.float().clone()

        for _ in range(max_new_tokens):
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
                next_tok = int(logits.argmax().item())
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
                probs = F.softmax(scaled, dim=-1)
                next_tok = int(torch.multinomial(probs, num_samples=1).item())

            if eos_id is not None and next_tok == eos_id:
                break
            generated.append(next_tok)
            seen.add(next_tok)
            tok_tensor = torch.tensor([next_tok], dtype=torch.long, device=self.device)
            last_logit, _ = self._feed_token_ids(tok_tensor)
            logits = last_logit.float().clone()

        return str(self.tokenizer.decode(generated, skip_special_tokens=True))

    def on_user_turn(
        self,
        raw_text: str,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        presence_penalty: float = 0.0,
        repetition_penalty: float = 1.0,
    ) -> TurnResult:
        """Execute one full SGF turn (SPEC Sec. 5)."""
        self._turn_id += 1
        self.cache.clear_recalled_pool()

        tok_count = len(self.tokenizer.encode(raw_text, add_special_tokens=False))
        if tok_count > self.config.long_input_threshold:
            body, tail = split_document_body_and_question_tail(raw_text)
            self.feed_chunks(
                body,
                chunk_size=self.config.body_chunk_size,
                ingest_to_store=True,
                track_word_freq=True,
            )
            if self.config.enable_orbital:
                self.store.write_eof_frequency_summary(
                    true_token_pos=self.cache.total_tokens,
                    turn_id=self._turn_id,
                    tokenizer=self.tokenizer,
                )
            query_text = tail if tail else raw_text[-256:]
        else:
            query_text = raw_text

        recalled_records: list[OrbitalRecord] = []
        if self.config.enable_orbital and query_text:
            first_layer = next(iter(self.cache.field_layers.values()))
            live_window_floor = max(0, self.cache.total_tokens - first_layer.window_len)
            candidates = filter_superseded_candidates(
                self.recall.select_stage1(
                    query_text=query_text,
                    store=self.store,
                    live_window_floor=live_window_floor,
                )
            )
            rehydrated_kv, recalled_records = self.recall.rehydrate_and_rerank(
                model=self.model,
                tokenizer=self.tokenizer,
                cache=self.cache,
                anchor_ids=self.anchor_ids,
                query_text=query_text,
                candidates=candidates,
            )
            self.cache.set_recalled_pool(rehydrated_kv)

        # Feed query_text (zero prompt text mutation) and ingest into orbital store
        self.feed_chunks(
            query_text,
            chunk_size=self.config.query_chunk_size,
            ingest_to_store=True,
            track_word_freq=False,
        )

        answer = self.generate(
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            presence_penalty=presence_penalty,
            repetition_penalty=repetition_penalty,
        )
        self.store.page_lru_to_disk()

        return TurnResult(
            answer=answer,
            recalled_records=recalled_records,
            total_tokens=self.cache.total_tokens,
            resident_vram_mb=self.cache.resident_bytes() / (1024 * 1024),
            sqlite_size_bytes=self.store.sqlite_size_bytes(),
        )
