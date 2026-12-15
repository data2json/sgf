"""Surprisal-gated Orbital Memory store with RAM inverted index + LRU and SQLite WAL.

Implements SPEC Sec. 4.2:
- Sentence/line/semicolon statement splitting (4–96 tokens).
- Prefill token NLL surprisal gate (via `heuristics.should_admit_statement`).
- `(entity, attribute)` superseding chains (`is_active=False`, `supersedes_id=old.id`).
- <= 4 MB RAM inverted index + LRU payload cache backed by SQLite3 WAL.
- Streaming non-stopword word frequency tracker + EOF top-K summary record.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import tempfile
import time
from collections import Counter, OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from sgf.config import SGFHeuristicsConfig
from sgf.heuristics import should_admit_statement

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "for",
        "from",
        "has",
        "have",
        "he",
        "her",
        "his",
        "i",
        "in",
        "is",
        "it",
        "its",
        "me",
        "my",
        "no",
        "not",
        "of",
        "on",
        "or",
        "our",
        "she",
        "so",
        "that",
        "the",
        "their",
        "them",
        "they",
        "this",
        "to",
        "us",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "you",
        "your",
    }
)

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_SPLIT_RE = re.compile(r"(?<=[.!?;])\s+|\n+")

# Assignment / entity-attribute patterns
_EQ_ASSIGN_RE = re.compile(r"\b([A-Za-z][A-Za-z0-9_]{0,31})\s*(?::=|=)\s*([A-Za-z0-9_.\-'\"]+)")
_COLON_ASSIGN_RE = re.compile(r"\b([A-Za-z][A-Za-z0-9_]{0,31})\s*:\s*([A-Za-z0-9_.\-'\"]+)")
_OF_IS_RE = re.compile(
    r"\b(?:the\s+)?([A-Za-z][A-Za-z0-9_ ]{1,24}?)\s+(?:of|for)\s+"
    r"([A-Za-z][A-Za-z0-9_ -]{1,31}?)\s+(?:is(?:\s+now)?|was|equals|now\s+is)\s+([^\s.,;]+)",
    re.IGNORECASE,
)
_POSSESSIVE_IS_RE = re.compile(
    r"\b([A-Za-z][A-Za-z0-9_-]{1,31})'s\s+([A-Za-z][A-Za-z0-9_]{1,24})\s+"
    r"(?:is|was|changed\s+to|updated\s+to)\s+([^\s.,;]+)",
    re.IGNORECASE,
)
_VAR_OR_ENTITY_RE = re.compile(r"\b(?:[A-Z][A-Za-z0-9_]{1,31}|[A-Za-z][A-Za-z0-9_]{0,30}\d+)\b")


def extract_content_tokens(text: str) -> list[str]:
    """Extract normalized lowercase non-stopword content tokens."""
    out: list[str] = []
    for tok in _TOKEN_RE.findall(text):
        low = tok.lower()
        if len(low) >= 2 and low not in _STOPWORDS:
            out.append(low)
    return out


def extract_entity_and_attr(text: str) -> tuple[tuple[str, str] | None, tuple[str, ...]]:
    """Extract normalized `(entity, attribute)` superseding key and linked `entity_keys`."""
    entities: set[str] = set()
    ea_key: tuple[str, str] | None = None

    # 1. Explicit `=` / `:=` assignment: V2 = V1, K1 := 763195 (takes priority over header colons)
    for m in _EQ_ASSIGN_RE.finditer(text):
        lhs = m.group(1).strip().lower()
        rhs = m.group(2).strip().rstrip(".,;:'\"").lower()
        if not rhs or rhs in _STOPWORDS:
            continue
        entities.add(lhs)
        if re.match(r"^[a-z][a-z0-9_]*$", rhs):
            entities.add(rhs)
        if ea_key is None and lhs not in _STOPWORDS:
            ea_key = (lhs, "value")

    # 2. "The <attr> of/for <entity> is [now] <val>"
    m_of = _OF_IS_RE.search(text)
    if m_of is not None:
        attr = re.sub(r"\s+", "_", m_of.group(1).strip().lower())
        ent = re.sub(r"\s+", "_", m_of.group(2).strip().lower())
        entities.add(ent)
        if ea_key is None:
            ea_key = (ent, attr)

    # 3. "<entity>'s <attr> is <val>"
    m_pos = _POSSESSIVE_IS_RE.search(text)
    if m_pos is not None:
        ent = m_pos.group(1).strip().lower()
        attr = m_pos.group(2).strip().lower()
        entities.add(ent)
        if ea_key is None:
            ea_key = (ent, attr)

    # 3b. Standalone `key: value` (only when no `=`, `of/for ... is`, or possessive matched)
    if ea_key is None:
        for m_col in _COLON_ASSIGN_RE.finditer(text):
            lhs = m_col.group(1).strip().lower()
            rhs = m_col.group(2).strip().rstrip(".,;:'\"").lower()
            if not rhs or rhs in _STOPWORDS:
                continue
            entities.add(lhs)
            if re.match(r"^[a-z][a-z0-9_]*$", rhs):
                entities.add(rhs)
            if lhs not in _STOPWORDS:
                ea_key = (lhs, "value")
                break

    # 4. Uppercase named entities & alphanumeric variable identifiers (V1, X2, etc.)
    for m_ent in _VAR_OR_ENTITY_RE.finditer(text):
        tok_raw = m_ent.group(0)
        is_leading = not text[: m_ent.start()].strip("([\"' ")
        if is_leading and not any(ch.isdigit() for ch in tok_raw) and not tok_raw.isupper():
            continue
        val = tok_raw.lower()
        if val not in _STOPWORDS:
            entities.add(val)

    return ea_key, tuple(sorted(entities))


def _segment_statements_with_ids(
    text: str,
    tokenizer: Any,
    min_tokens: int = 4,
    max_tokens: int = 96,
) -> tuple[list[tuple[str, int, int, int]], list[str]]:
    """Split text on sentence, line, and semicolon boundaries, returning spans and raw parts."""
    raw_parts = [p.strip() for p in _SPLIT_RE.split(text) if p.strip()]
    if not raw_parts:
        return [], []

    spans: list[tuple[str, int, int, int]] = []
    tok_cursor = 0

    if callable(tokenizer):
        batch_out = tokenizer(raw_parts, add_special_tokens=False)
        all_ids: list[list[int]] = batch_out["input_ids"]
    else:
        all_ids = [tokenizer.encode(part, add_special_tokens=False) for part in raw_parts]

    for part_idx, (part, ids) in enumerate(zip(raw_parts, all_ids, strict=True)):
        n_ids = len(ids)
        if n_ids == 0:
            continue

        if n_ids <= max_tokens:
            if n_ids >= min_tokens:
                spans.append((part, tok_cursor, tok_cursor + n_ids, part_idx))
            tok_cursor += n_ids
        else:
            # Sub-chunk overly long clauses into <= max_tokens spans
            sub_start = 0
            while sub_start < n_ids:
                sub_end = min(sub_start + max_tokens, n_ids)
                if sub_end - sub_start >= min_tokens:
                    sub_text = tokenizer.decode(ids[sub_start:sub_end], skip_special_tokens=True)
                    spans.append(
                        (sub_text.strip(), tok_cursor + sub_start, tok_cursor + sub_end, part_idx)
                    )
                sub_start = sub_end
            tok_cursor += n_ids

    return spans, raw_parts


def segment_statements(
    text: str,
    tokenizer: Any,
    min_tokens: int = 4,
    max_tokens: int = 96,
) -> list[tuple[str, int, int]]:
    """Split text on sentence, line, and semicolon boundaries into 4–96 token spans.

    Returns a list of `(span_text, tok_start, tok_end)` aligned to `tokenizer.encode(text)`.
    """
    spans, _ = _segment_statements_with_ids(
        text=text,
        tokenizer=tokenizer,
        min_tokens=min_tokens,
        max_tokens=max_tokens,
    )
    return [(s, a, b) for s, a, b, _ in spans]


@dataclass
class OrbitalRecord:
    """An admitted orbital memory statement record."""

    record_id: int
    statement_text: str
    true_token_pos: int
    turn_id: int
    preceding_128tok_text: str
    turn_excerpt: str
    created_ts: float
    entity_keys: tuple[str, ...]
    entity_attr_key: tuple[str, str] | None
    is_active: bool
    supersedes_id: int | None
    max_nll: float
    mean_nll: float
    token_count: int
    is_synthetic: bool = False

    def approx_payload_bytes(self) -> int:
        return (
            len(self.statement_text.encode("utf-8"))
            + len(self.preceding_128tok_text.encode("utf-8"))
            + len(self.turn_excerpt.encode("utf-8"))
            + 128
        )


@dataclass
class _RecordMeta:
    """Compact always-in-RAM metadata so disk-paged records remain selectable in Stage 1."""

    record_id: int
    true_token_pos: int
    turn_id: int
    is_active: bool
    supersedes_id: int | None
    entity_keys: tuple[str, ...]
    token_count: int
    is_synthetic: bool = False


class OrbitalStore:
    """Surprisal-gated statement store with <= 4 MB RAM index/LRU and SQLite WAL persistence."""

    def __init__(
        self,
        heuristics: SGFHeuristicsConfig | None = None,
        db_path: str | Path | None = None,
    ) -> None:
        self.heuristics = heuristics or SGFHeuristicsConfig()
        self._owns_temp_dir = False
        if db_path is None:
            self._tmp_dir = tempfile.TemporaryDirectory(prefix="sgf_orbital_")
            self._owns_temp_dir = True
            self.db_path = Path(self._tmp_dir.name) / "orbital.sqlite3"
        else:
            self.db_path = Path(db_path)
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._init_schema()

        # Compact RAM structures
        self.token_index: dict[str, set[int]] = {}
        self.entity_index: dict[str, set[int]] = {}
        self.meta: dict[int, _RecordMeta] = {}
        self.superseded_by: dict[int, int] = {}
        self._active_by_ea: dict[tuple[str, str], int] = {}

        # LRU payload cache in RAM
        self._lru: OrderedDict[int, OrbitalRecord] = OrderedDict()
        self._lru_bytes: int = 0

        # Streaming word frequency counter for long documents (SPEC Sec. 4.2)
        self._word_freq: Counter[str] = Counter()
        self._next_id: int = 1

        # Compact dense vector index in RAM (float16 rows, lazy-stacked float32 search matrix)
        self._emb_record_ids: list[int] = []
        self._emb_pos_by_id: dict[int, int] = {}
        self._emb_rows: list[Tensor] = []
        self._emb_matrix: Tensor | None = None
        self._recent_vecs: list[Tensor] = []

    def _init_schema(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS orbital_records (
                record_id INTEGER PRIMARY KEY,
                statement_text TEXT NOT NULL,
                true_token_pos INTEGER NOT NULL,
                turn_id INTEGER NOT NULL,
                preceding_128tok_text TEXT NOT NULL,
                turn_excerpt TEXT NOT NULL,
                created_ts REAL NOT NULL,
                entity_keys_json TEXT NOT NULL,
                entity_attr_json TEXT,
                is_active INTEGER NOT NULL,
                supersedes_id INTEGER,
                max_nll REAL NOT NULL,
                mean_nll REAL NOT NULL,
                token_count INTEGER NOT NULL
            )
            """
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()
        if self._owns_temp_dir:
            self._tmp_dir.cleanup()

    def sqlite_size_bytes(self) -> int:
        """Total on-disk size of SQLite DB + WAL/SHM files."""
        total = 0
        for suffix in ("", "-wal", "-shm"):
            p = Path(f"{self.db_path}{suffix}")
            if p.exists():
                total += os.path.getsize(p)
        return total

    def ram_lru_bytes(self) -> int:
        """Approximate bytes of full record payloads currently resident in RAM LRU."""
        return self._lru_bytes

    def is_in_ram_lru(self, record_id: int) -> bool:
        return record_id in self._lru

    def _insert_record(self, rec: OrbitalRecord, *, commit: bool = True) -> None:
        # Handle superseding chain on matching (entity, attribute)
        if rec.entity_attr_key is not None and rec.entity_attr_key in self._active_by_ea:
            old_id = self._active_by_ea[rec.entity_attr_key]
            rec.supersedes_id = old_id
            self.superseded_by[old_id] = rec.record_id
            if old_id in self.meta:
                self.meta[old_id].is_active = False
            if old_id in self._lru:
                self._lru[old_id].is_active = False
            self._conn.execute(
                "UPDATE orbital_records SET is_active = 0 WHERE record_id = ?",
                (old_id,),
            )

        if rec.entity_attr_key is not None:
            self._active_by_ea[rec.entity_attr_key] = rec.record_id

        # Persist to SQLite WAL
        self._conn.execute(
            """
            INSERT INTO orbital_records (
                record_id, statement_text, true_token_pos, turn_id,
                preceding_128tok_text, turn_excerpt, created_ts,
                entity_keys_json, entity_attr_json, is_active,
                supersedes_id, max_nll, mean_nll, token_count
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                rec.record_id,
                rec.statement_text,
                rec.true_token_pos,
                rec.turn_id,
                rec.preceding_128tok_text,
                rec.turn_excerpt,
                rec.created_ts,
                json.dumps(list(rec.entity_keys)),
                json.dumps(list(rec.entity_attr_key)) if rec.entity_attr_key else None,
                1 if rec.is_active else 0,
                rec.supersedes_id,
                rec.max_nll,
                rec.mean_nll,
                rec.token_count,
            ),
        )
        if commit:
            self._conn.commit()

        # Update RAM inverted index and compact metadata
        for tok in set(extract_content_tokens(rec.statement_text)):
            self.token_index.setdefault(tok, set()).add(rec.record_id)
        for ent in rec.entity_keys:
            self.entity_index.setdefault(ent, set()).add(rec.record_id)

        self.meta[rec.record_id] = _RecordMeta(
            record_id=rec.record_id,
            true_token_pos=rec.true_token_pos,
            turn_id=rec.turn_id,
            is_active=rec.is_active,
            supersedes_id=rec.supersedes_id,
            entity_keys=rec.entity_keys,
            token_count=rec.token_count,
            is_synthetic=rec.is_synthetic,
        )

        # Insert into RAM LRU
        self._lru[rec.record_id] = rec
        self._lru_bytes += rec.approx_payload_bytes()
        self.page_lru_to_disk()

    def page_lru_to_disk(self, max_ram_bytes: int | None = None) -> int:
        """Evict oldest full record payloads from RAM LRU down to `max_ram_bytes`.

        Compact inverted index and metadata remain in RAM so disk-paged records
        stay selectable in Stage 1. Returns the number of evicted records.
        """
        budget = self.heuristics.ram_index_budget_bytes if max_ram_bytes is None else max_ram_bytes
        evicted = 0
        while self._lru and self._lru_bytes > budget:
            _, rec = self._lru.popitem(last=False)
            self._lru_bytes = max(0, self._lru_bytes - rec.approx_payload_bytes())
            evicted += 1
        return evicted

    def get_record(self, record_id: int) -> OrbitalRecord:
        """Fetch full record from RAM LRU, or page it back from SQLite if evicted."""
        if record_id in self._lru:
            self._lru.move_to_end(record_id)
            return self._lru[record_id]

        row = self._conn.execute(
            """
            SELECT record_id, statement_text, true_token_pos, turn_id,
                   preceding_128tok_text, turn_excerpt, created_ts,
                   entity_keys_json, entity_attr_json, is_active,
                   supersedes_id, max_nll, mean_nll, token_count
            FROM orbital_records WHERE record_id = ?
            """,
            (record_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"OrbitalRecord {record_id} not found in SQLite")

        ea_raw = json.loads(row[8]) if row[8] is not None else None
        ea_key = (str(ea_raw[0]), str(ea_raw[1])) if ea_raw is not None else None
        rec = OrbitalRecord(
            record_id=int(row[0]),
            statement_text=str(row[1]),
            true_token_pos=int(row[2]),
            turn_id=int(row[3]),
            preceding_128tok_text=str(row[4]),
            turn_excerpt=str(row[5]),
            created_ts=float(row[6]),
            entity_keys=tuple(str(x) for x in json.loads(row[7])),
            entity_attr_key=ea_key,
            is_active=bool(row[9]),
            supersedes_id=int(row[10]) if row[10] is not None else None,
            max_nll=float(row[11]),
            mean_nll=float(row[12]),
            token_count=int(row[13]),
        )
        self._lru[record_id] = rec
        self._lru_bytes += rec.approx_payload_bytes()
        return rec

    def add_embedding(self, record_id: int, vec: Tensor) -> None:
        """Attach or replace an L2-normalized `[H]` embedding vector for `record_id`."""
        v = F.normalize(vec.detach().to(device="cpu", dtype=torch.float32).flatten(), dim=-1)
        v16 = v.to(dtype=torch.float16)
        if record_id in self._emb_pos_by_id:
            self._emb_rows[self._emb_pos_by_id[record_id]] = v16
        else:
            self._emb_pos_by_id[record_id] = len(self._emb_record_ids)
            self._emb_record_ids.append(record_id)
            self._emb_rows.append(v16)
        self._emb_matrix = None

    def search_dense(
        self,
        query_embedding: Tensor,
        live_window_floor: int,
        top_k: int = 16,
    ) -> list[tuple[int, float]]:
        """Return up to `top_k` `(record_id, cosine_sim)` pairs outside the live window."""
        if not self._emb_rows or top_k <= 0:
            return []
        if self._emb_matrix is None:
            self._emb_matrix = torch.stack(self._emb_rows, dim=0).to(dtype=torch.float32)
        q = F.normalize(
            query_embedding.detach().to(device="cpu", dtype=torch.float32).flatten(), dim=-1
        )
        if q.shape[0] != self._emb_matrix.shape[1]:
            return []
        sims = torch.mv(self._emb_matrix, q)  # [N]
        # Mask out non-synthetic records still inside the live window
        mask = torch.ones((len(self._emb_record_ids),), dtype=torch.bool)
        for i, rid in enumerate(self._emb_record_ids):
            m = self.meta.get(rid)
            if m is None or (not m.is_synthetic and m.true_token_pos >= live_window_floor):
                mask[i] = False
        sims = sims.masked_fill(~mask, -2.0)
        k = min(top_k, int(mask.sum().item()))
        if k <= 0:
            return []
        vals, idxs = torch.topk(sims, k=k, largest=True, sorted=True)
        return [
            (self._emb_record_ids[int(idx.item())], float(val.item()))
            for val, idx in zip(vals, idxs, strict=True)
        ]

    def ingest_text(
        self,
        text: str,
        token_surprisals: Tensor,
        true_pos_start: int,
        turn_id: int,
        tokenizer: Any,
        preceding_context_text: str = "",
        track_word_freq: bool = False,
        uniform_surprisal: float | None = None,
        pretokenized_ids: list[int] | None = None,
        hidden_states: Tensor | None = None,
    ) -> list[OrbitalRecord]:
        """Segment `text`, apply novelty/surprisal gate, and admit passing statements."""
        if track_word_freq:
            counts = Counter(_TOKEN_RE.findall(text.lower()))
            for w in [k for k in counts if len(k) < 2 or k in _STOPWORDS]:
                del counts[w]
            self._word_freq.update(counts)

        spans, _ = _segment_statements_with_ids(
            text=text,
            tokenizer=tokenizer,
            min_tokens=self.heuristics.statement_min_tokens,
            max_tokens=self.heuristics.statement_max_tokens,
        )
        if not spans:
            return []

        nll_list: list[float] | None = None
        n_nll = 0
        if uniform_surprisal is None:
            nll_cpu = token_surprisals.detach().to(device="cpu", dtype=torch.float32)
            nll_list = nll_cpu.tolist()
            n_nll = len(nll_list)

        admitted: list[OrbitalRecord] = []
        all_ids: list[int] | None = pretokenized_ids
        prev_ids: list[int] | None = None
        ctx_window = self.heuristics.preceding_context_tokens
        hs_cpu: Tensor | None = None
        n_hs = 0
        if hidden_states is not None and self.heuristics.enable_dense_retrieval:
            hs_raw = hidden_states.detach().to(device="cpu", dtype=torch.float32)
            # Center multi-sentence chunk hidden states to remove DeltaNet/RoPE DC offset
            hs_cpu = hs_raw - hs_raw.mean(dim=0, keepdim=True) if hs_raw.shape[0] > 64 else hs_raw
            n_hs = int(hs_cpu.shape[0])

        excerpt = text[:200]
        nov_thresh = self.heuristics.dense_novelty_cos_threshold
        nov_min_matches = self.heuristics.dense_novelty_min_matches
        nov_window = self.heuristics.dense_novelty_window

        for span_text, tok_start, tok_end, _ in spans:
            if uniform_surprisal is not None:
                max_nll = uniform_surprisal
                mean_nll = uniform_surprisal
            else:
                assert nll_list is not None
                s_idx = min(tok_start, max(0, n_nll - 1))
                e_idx = min(tok_end, n_nll)
                if e_idx <= s_idx:
                    continue
                seg = nll_list[s_idx:e_idx]
                max_nll = max(seg)
                mean_nll = sum(seg) / len(seg)

            span_vec: Tensor | None = None
            admit_by_novelty: bool | None = None
            if hs_cpu is not None and n_hs > 0:
                h_s = min(tok_start, max(0, n_hs - 1))
                h_e = min(tok_end, n_hs)
                if h_e > h_s:
                    span_vec = F.normalize(hs_cpu[h_s:h_e].mean(dim=0), dim=-1)
                    if len(self._recent_vecs) >= nov_min_matches:
                        sims_recent = [
                            float(torch.dot(span_vec, rv).item()) for rv in self._recent_vecs
                        ]
                        n_sim = sum(1 for sc in sims_recent if sc >= nov_thresh)
                        if n_sim >= nov_min_matches:
                            admit_by_novelty = False
                        elif max(sims_recent) < nov_thresh:
                            admit_by_novelty = True
                    self._recent_vecs.append(span_vec)
                    if len(self._recent_vecs) > nov_window:
                        self._recent_vecs.pop(0)

            ea_key, entity_keys = extract_entity_and_attr(span_text)
            if admit_by_novelty is False and ea_key is None:
                continue
            if (
                admit_by_novelty is None
                and ea_key is None
                and not should_admit_statement(max_nll, mean_nll, span_text, self.heuristics)
            ):
                continue

            if all_ids is None:
                all_ids = tokenizer.encode(text, add_special_tokens=False)
            if tok_start >= ctx_window:
                ctx_ids = all_ids[tok_start - ctx_window : tok_start]
            else:
                if prev_ids is None:
                    prev_ids = (
                        tokenizer.encode(preceding_context_text, add_special_tokens=False)
                        if preceding_context_text
                        else []
                    )
                need_prev = ctx_window - tok_start
                ctx_ids = prev_ids[-need_prev:] + all_ids[:tok_start]
            ctx_text = tokenizer.decode(ctx_ids, skip_special_tokens=True) if ctx_ids else ""

            rec = OrbitalRecord(
                record_id=self._next_id,
                statement_text=span_text,
                true_token_pos=true_pos_start + tok_start,
                turn_id=turn_id,
                preceding_128tok_text=ctx_text,
                turn_excerpt=excerpt,
                created_ts=time.time(),
                entity_keys=entity_keys,
                entity_attr_key=ea_key,
                is_active=True,
                supersedes_id=None,
                max_nll=max_nll,
                mean_nll=mean_nll,
                token_count=tok_end - tok_start,
            )
            self._next_id += 1
            self._insert_record(rec, commit=False)
            if span_vec is not None:
                self.add_embedding(rec.record_id, span_vec)
            admitted.append(rec)

        if admitted:
            self._conn.commit()
        return admitted

    def write_eof_frequency_summary(
        self,
        true_token_pos: int,
        turn_id: int,
        tokenizer: Any,
        top_k: int = 20,
    ) -> OrbitalRecord | None:
        """Write one synthetic top-K non-stopword frequency summary record at document EOF."""
        if not self._word_freq:
            return None
        top_items = self._word_freq.most_common(top_k)
        summary_parts = [f"{word}:{count}" for word, count in top_items]
        summary_text = "Document top frequent words summary: " + ", ".join(summary_parts) + "."
        tok_count = len(tokenizer.encode(summary_text, add_special_tokens=False))
        rec = OrbitalRecord(
            record_id=self._next_id,
            statement_text=summary_text,
            true_token_pos=true_token_pos,
            turn_id=turn_id,
            preceding_128tok_text="",
            turn_excerpt=summary_text[:200],
            created_ts=time.time(),
            entity_keys=("frequency", "summary", "words"),
            entity_attr_key=("document", "word_frequency_summary"),
            is_active=True,
            supersedes_id=None,
            max_nll=10.0,
            mean_nll=5.0,
            token_count=tok_count,
            is_synthetic=True,
        )
        self._next_id += 1
        self._insert_record(rec)
        return rec
