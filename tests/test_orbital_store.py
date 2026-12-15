"""Gate 4 acceptance tests for OrbitalStore and OrbitalRecall."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor
from transformers import PretrainedConfig

from sgf.cache import SGFCache
from sgf.config import SGFConfig, SGFHeuristicsConfig
from sgf.orbital_recall import OrbitalRecall
from sgf.orbital_store import OrbitalStore


class _WhitespaceTokenizer:
    """Deterministic lightweight tokenizer for unit tests."""

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {}
        self._inv: dict[int, str] = {}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        for word in text.split():
            if word not in self._vocab:
                idx = len(self._vocab) + 1
                self._vocab[word] = idx
                self._inv[idx] = word
            ids.append(self._vocab[word])
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(self._inv.get(i, "") for i in ids)


def test_surprisal_gate_admits_passkey_and_drops_filler() -> None:
    tok = _WhitespaceTokenizer()
    store = OrbitalStore(heuristics=SGFHeuristicsConfig())
    try:
        filler = "The weather was calm and steady across the valley all afternoon."
        needle = "The secret vault passkey for Orion is 739104."
        full = f"{filler} {needle}"
        n_filler = len(tok.encode(filler))
        n_needle = len(tok.encode(needle))

        # Low surprisal on filler (1.2 nats), high surprisal on passkey (7.5 nats)
        surprisals = torch.cat([torch.full((n_filler,), 1.2), torch.full((n_needle,), 7.5)])
        admitted = store.ingest_text(
            text=full,
            token_surprisals=surprisals,
            true_pos_start=100,
            turn_id=1,
            tokenizer=tok,
            track_word_freq=True,
        )
        assert len(admitted) == 1
        assert "739104" in admitted[0].statement_text
        assert admitted[0].true_token_pos == 100 + n_filler

        # EOF frequency summary record
        eof_rec = store.write_eof_frequency_summary(true_token_pos=500, turn_id=1, tokenizer=tok)
        assert eof_rec is not None
        assert "Document top frequent words summary:" in eof_rec.statement_text
        assert store.sqlite_size_bytes() > 0
    finally:
        store.close()


def test_superseding_chain_and_sqlite_paging() -> None:
    tok = _WhitespaceTokenizer()
    store = OrbitalStore(heuristics=SGFHeuristicsConfig())
    recall = OrbitalRecall(heuristics=SGFHeuristicsConfig())
    try:
        s1 = "The launch_code of Apollo is ALPHA111."
        s2 = "The launch_code of Apollo is BETA999."
        r1 = store.ingest_text(s1, torch.full((len(tok.encode(s1)),), 8.0), 100, 1, tok)[0]
        r2 = store.ingest_text(s2, torch.full((len(tok.encode(s2)),), 8.0), 500, 2, tok)[0]

        assert r2.supersedes_id == r1.record_id
        assert store.meta[r1.record_id].is_active is False
        assert store.meta[r2.record_id].is_active is True

        # Force eviction of all payloads from RAM LRU to SQLite
        evicted = store.page_lru_to_disk(max_ram_bytes=0)
        assert evicted == 2
        assert not store.is_in_ram_lru(r1.record_id)
        assert not store.is_in_ram_lru(r2.record_id)

        # Stage 1 must still select both records and page them back from SQLite
        selected = recall.select_stage1(
            query_text="What is the launch_code of Apollo?",
            store=store,
            live_window_floor=2000,
        )
        sel_ids = {rec.record_id for rec, _ in selected}
        assert r1.record_id in sel_ids
        assert r2.record_id in sel_ids
    finally:
        store.close()


def test_five_hop_variable_tracking_closure() -> None:
    tok = _WhitespaceTokenizer()
    store = OrbitalStore(heuristics=SGFHeuristicsConfig())
    recall = OrbitalRecall(heuristics=SGFHeuristicsConfig())
    try:
        hops = [
            "Assign variable V1 = 847291.",
            "Assign variable V2 = V1.",
            "Assign variable V3 = V2.",
            "Assign variable V4 = V3.",
            "Assign variable V5 = V4.",
        ]
        for idx, stmt in enumerate(hops):
            store.ingest_text(
                stmt,
                torch.full((len(tok.encode(stmt)),), 8.0),
                true_pos_start=1000 * (idx + 1),
                turn_id=1,
                tokenizer=tok,
            )

        selected = recall.select_stage1(
            query_text="What is the numeric value of V5?",
            store=store,
            live_window_floor=10000,
            max_hops=5,
        )
        texts = [rec.statement_text for rec, _ in selected]
        assert any("V5 = V4" in t for t in texts)
        assert any("V1 = 847291" in t for t in texts)
        assert len(selected) == 5

        # Header colons ("Variable log: K2 = K1.") must NOT hijack `entity_attr_key` as ('log',..)
        from sgf.orbital_recall import filter_superseded_candidates

        colon_hops = [
            "Variable log: K1 = 763195.",
            "Variable log: K2 = K1.",
            "Variable log: K3 = K2.",
            "Variable log: K4 = K3.",
            "Variable log: K5 = K4.",
        ]
        for idx, stmt in enumerate(colon_hops):
            store.ingest_text(
                stmt,
                torch.full((len(tok.encode(stmt)),), 8.0),
                true_pos_start=20000 + 1000 * idx,
                turn_id=2,
                tokenizer=tok,
            )
        sel_k = filter_superseded_candidates(
            recall.select_stage1(
                query_text="What is the numeric value of K5?",
                store=store,
                live_window_floor=50000,
                max_hops=5,
            )
        )
        k_texts = [rec.statement_text for rec, _ in sel_k]
        assert len(sel_k) == 5
        assert any("K1 = 763195" in t for t in k_texts)
        assert all(rec.is_active for rec, _ in sel_k)
    finally:
        store.close()


def _make_mock_config() -> Any:
    cfg: Any = PretrainedConfig()
    cfg.num_hidden_layers = 4
    cfg.num_attention_heads = 4
    cfg.num_key_value_heads = 2
    cfg.head_dim = 32
    cfg.hidden_size = 128
    cfg.layer_types = [
        "linear_attention",
        "full_attention",
        "linear_attention",
        "full_attention",
    ]
    cfg.rope_theta = 10000.0
    cfg.partial_rotary_factor = 0.5
    return cfg


class _MockHybridModel:
    """Minimal mock model that populates DynamicCache global layers without mutating SGFCache."""

    def __init__(self, cfg: PretrainedConfig) -> None:
        self.config = cfg

    def __call__(
        self,
        input_ids: Tensor,
        position_ids: Tensor,
        past_key_values: Any,
        use_cache: bool = True,
    ) -> Any:
        bsz, seq_len = input_ids.shape
        for idx in range(int(self.config.num_hidden_layers)):
            if self.config.layer_types[idx] == "full_attention":
                k = torch.randn(
                    bsz,
                    int(self.config.num_key_value_heads),
                    seq_len,
                    int(self.config.head_dim),
                    device=input_ids.device,
                    dtype=torch.float32,
                )
                v = torch.randn_like(k)
                past_key_values.update(k, v, idx)
        return None


def test_stage2_rehydration_shapes_and_chronological_order() -> None:
    tok = _WhitespaceTokenizer()
    cfg = _make_mock_config()
    sgf_cfg = SGFConfig(recalled_max=64)
    cache = SGFCache(
        model_config=cfg,
        sgf_config=sgf_cfg,
        device="cpu",
        dtype=torch.float32,
    )
    model = _MockHybridModel(cfg)
    store = OrbitalStore(heuristics=sgf_cfg.heuristics)
    recall = OrbitalRecall(heuristics=sgf_cfg.heuristics)
    try:
        s_early = "Fact early: Apollo passkey is 111111."
        s_late = "Fact late: Apollo passkey is 222222."
        store.ingest_text(s_early, torch.full((len(tok.encode(s_early)),), 8.0), 100, 1, tok)
        store.ingest_text(s_late, torch.full((len(tok.encode(s_late)),), 8.0), 900, 2, tok)

        cands = recall.select_stage1("What is Apollo passkey?", store, live_window_floor=5000)
        total_before = cache.total_tokens

        rehydrated_kv, chosen = recall.rehydrate_and_rerank(
            model=model,
            tokenizer=tok,
            cache=cache,
            anchor_ids=[1, 2],
            query_text="What is Apollo passkey?",
            candidates=cands,
        )

        # Live cache must NOT be mutated by scratch prefill
        assert cache.total_tokens == total_before
        assert len(chosen) == 2
        # Chronological ordering: ascending true_token_pos
        assert chosen[0].true_token_pos < chosen[1].true_token_pos
        # Only global layers populated with shape [H_kv, R_cur, D_h]
        assert set(rehydrated_kv.keys()) == {1, 3}
        for k_pre, v in rehydrated_kv.values():
            assert k_pre.shape[0] == cfg.num_key_value_heads
            assert k_pre.shape[2] == cfg.head_dim
            assert 0 < k_pre.shape[1] <= sgf_cfg.recalled_max
            assert k_pre.shape == v.shape

        # Loading into SGFCache recalled pool succeeds with zero prompt mutation
        cache.set_recalled_pool(rehydrated_kv)
        for idx in cache.global_layer_indices:
            assert cache.field_layers[idx].recalled_len == rehydrated_kv[idx][0].shape[1]
    finally:
        store.close()


def test_sgf_cache_ingest_ring_bypass_matches_small_steps() -> None:
    """Verify `SGFCache._ingest_tokens` ring-bypass matches `< window_size` chunked steps."""
    torch.manual_seed(777)
    cfg = _make_mock_config()
    sgf_cfg = SGFConfig(n_wells=32, bridge_size=8, window_size=24, recalled_max=16)
    c_bulk = SGFCache(
        model_config=cfg, sgf_config=sgf_cfg, device="cpu", dtype=torch.float32, anchor_target=6
    )
    c_step = SGFCache(
        model_config=cfg, sgf_config=sgf_cfg, device="cpu", dtype=torch.float32, anchor_target=6
    )

    total = 215
    k_all = torch.randn(2, total, 32, dtype=torch.float32)
    v_all = torch.randn(2, total, 32, dtype=torch.float32)
    t_all = torch.arange(total, dtype=torch.long)

    ly_b = c_bulk.field_layers[1]
    ly_s = c_step.field_layers[1]

    # Seed first 43 tokens (anchor=6, window=24, bridge=5 after 1 flush of 8) so bridge_len > 0
    c_bulk._ingest_tokens(ly_b, k_all[:, :43, :], v_all[:, :43, :], 0, t_all[:43])
    c_step._ingest_tokens(ly_s, k_all[:, :43, :], v_all[:, :43, :], 0, t_all[:43])
    assert ly_b.bridge_len == ly_s.bridge_len == 5

    # Bulk ingests remaining 172 tokens (>= window_size=24) in one call; step uses 11-token chunks
    c_bulk._ingest_tokens(ly_b, k_all[:, 43:, :], v_all[:, 43:, :], 43, t_all[43:])
    for s in range(43, total, 11):
        e = min(s + 11, total)
        c_step._ingest_tokens(ly_s, k_all[:, s:e, :], v_all[:, s:e, :], s, t_all[s:e])

    assert ly_b.total_tokens == ly_s.total_tokens == total
    assert ly_b.bridge_len == ly_s.bridge_len
    b_len = ly_b.bridge_len
    assert torch.equal(ly_b.valid_mask, ly_s.valid_mask)
    assert torch.allclose(ly_b.mass, ly_s.mass, atol=1e-5)
    assert torch.allclose(ly_b.kappa, ly_s.kappa, atol=1e-5)
    assert torch.allclose(ly_b.nu, ly_s.nu, atol=1e-5)
    assert torch.equal(ly_b.window_k, ly_s.window_k)
    assert torch.equal(ly_b.window_v, ly_s.window_v)
    assert torch.equal(ly_b.bridge_k[:, :b_len, :], ly_s.bridge_k[:, :b_len, :])
    assert torch.equal(ly_b.bridge_v[:, :b_len, :], ly_s.bridge_v[:, :b_len, :])


def test_eof_summary_recallable_at_eof_and_lowercase_var_closure() -> None:
    """Verify synthetic EOF summary bypasses live-window filter and lowercase_var chains link."""
    tok = _WhitespaceTokenizer()
    h_cfg = SGFHeuristicsConfig(statement_min_tokens=3)
    store = OrbitalStore(heuristics=h_cfg)
    recall = OrbitalRecall(heuristics=h_cfg)
    try:
        # 1. Synthetic EOF frequency summary written at pos == L must still be recallable
        #    immediately after streaming when live_window_floor == L - 384.
        doc = "lantern compass lantern barometer lantern compass."
        store.ingest_text(
            doc,
            torch.full((len(tok.encode(doc)),), 1.0),
            true_pos_start=100,
            turn_id=1,
            tokenizer=tok,
            track_word_freq=True,
        )
        eof_rec = store.write_eof_frequency_summary(true_token_pos=5000, turn_id=1, tokenizer=tok)
        assert eof_rec is not None
        assert eof_rec.is_synthetic is True

        eof_cands = recall.select_stage1(
            query_text="According to the document top frequent words summary, what is lantern?",
            store=store,
            live_window_floor=5000 - 384,
        )
        assert any(r.record_id == eof_rec.record_id for r, _ in eof_cands)

        # 2. Lowercase underscore assignments with trailing sentence periods (`reg_a2 = reg_a1.`)
        #    must strip the period from RHS and resolve all 5 hops.
        hops = [
            "reg_a1 = 402537.",
            "reg_a2 = reg_a1.",
            "reg_a3 = reg_a2.",
            "reg_a4 = reg_a3.",
            "reg_a5 = reg_a4.",
        ]
        for idx, stmt in enumerate(hops):
            store.ingest_text(
                stmt,
                torch.full((len(tok.encode(stmt)),), 8.0),
                true_pos_start=1000 * (idx + 1),
                turn_id=1,
                tokenizer=tok,
            )
        selected = recall.select_stage1(
            query_text="What is the numeric value of reg_a5?",
            store=store,
            live_window_floor=10000,
            max_hops=5,
        )
        texts = [rec.statement_text for rec, _ in selected]
        assert len(selected) == 5
        assert any("reg_a5 = reg_a4." in t for t in texts)
        assert any("reg_a1 = 402537." in t for t in texts)
    finally:
        store.close()


def test_dense_novelty_gate_and_paraphrased_stage1_retrieval() -> None:
    """Cosine novelty drops repetitive high-NLL filler and dense Stage-1 retrieves paraphrases."""
    tok = _WhitespaceTokenizer()
    cfg = SGFHeuristicsConfig(enable_dense_retrieval=True, dense_novelty_cos_threshold=0.90)
    store = OrbitalStore(heuristics=cfg)
    recall = OrbitalRecall(heuristics=cfg)
    try:
        # Orthogonal basis vectors for filler vs. needle
        e_filler = torch.zeros(16, dtype=torch.float32)
        e_filler[0] = 1.0
        e_needle = torch.zeros(16, dtype=torch.float32)
        e_needle[1] = 1.0

        # Feed 5 repetitive high-surprisal filler lines (like `Archive entry #1000..#1004`)
        admitted_filler = 0
        for i in range(5):
            line = f"Archive entry #{1000 + i} recorded steady barometric drift."
            n_tok = len(tok.encode(line))
            hs = e_filler.unsqueeze(0).expand(n_tok, -1).clone()
            recs = store.ingest_text(
                line,
                torch.full((n_tok,), 9.0),
                true_pos_start=i * 100,
                turn_id=1,
                tokenizer=tok,
                hidden_states=hs,
            )
            admitted_filler += len(recs)
        # First 2 warm up the recent window; lines 3..5 must be rejected despite NLL=9.0
        assert admitted_filler == 2

        # Now feed a semantically novel prose needle with LOW raw NLL (1.0 < threshold)
        needle = "The harbor master locked the emergency beacon inside vault 19."
        n_tok = len(tok.encode(needle))
        hs_n = e_needle.unsqueeze(0).expand(n_tok, -1).clone()
        admitted_n = store.ingest_text(
            needle,
            torch.full((n_tok,), 1.0),
            true_pos_start=1000,
            turn_id=1,
            tokenizer=tok,
            hidden_states=hs_n,
        )
        assert len(admitted_n) == 1

        # Query with ZERO lexical overlap using dense query embedding near e_needle
        cands = recall.select_stage1(
            query_text="Where was the maritime distress light stored?",
            store=store,
            live_window_floor=5000,
            query_embedding=e_needle,
        )
        assert cands
        assert cands[0][0].statement_text == needle
    finally:
        store.close()
