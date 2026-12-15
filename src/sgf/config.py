"""Typed Pydantic v2 configuration for Semantic Gravity Fields (SGF)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator


class SGFHeuristicsConfig(BaseModel):
    """Isolated clean-room hyperparameters for patent-withheld SGF heuristics.

    Covers:
    1. Pairwise merge cost C(i, j) weights and sharpness/monopoly rules (SPEC Sec. 4.1)
    2. Surprisal-gated orbital memory writer thresholds (SPEC Sec. 4.2)
    3. Two-stage orbital recall scoring weights (SPEC Sec. 4.3)
    """

    model_config = ConfigDict(frozen=True)

    # --- 4.1 Merge cost, sharpness preservation & monopoly release ---
    lambda_mass: float = Field(default=0.08, ge=0.0)
    lambda_attn: float = Field(default=2.0, ge=0.0)
    lambda_topic: float = Field(default=0.25, ge=0.0)
    cosine_eps: float = Field(default=1e-6, gt=0.0)
    sharpness_mass_ratio: float = Field(default=16.0, ge=1.0)
    monopoly_attn_threshold: float = Field(default=0.50, gt=0.0, le=1.0)
    monopoly_max_steps: int = Field(default=64, ge=1)
    attn_ema_decay: float = Field(default=0.10, gt=0.0, le=1.0)
    topic_ema_rate: float = Field(default=0.05, gt=0.0, le=1.0)
    num_topics: int = Field(default=64, ge=1)
    max_merges_per_batch: int = Field(default=32, ge=1)
    gist_logit_mass_cap: float | None = Field(default=16384.0, gt=0.0)

    # --- 4.2 Surprisal-gated orbital memory writer ---
    surprisal_max_nats: float = Field(default=5.5, ge=0.0)
    surprisal_mean_nats: float = Field(default=2.8, ge=0.0)
    statement_min_tokens: int = Field(default=4, ge=1)
    statement_max_tokens: int = Field(default=96, ge=4)
    preceding_context_tokens: int = Field(default=128, ge=0)
    ram_index_budget_bytes: int = Field(default=4 * 1024 * 1024, ge=64 * 1024)

    # --- 4.3 Two-stage orbital recall ---
    stage1_max_candidates: int = Field(default=16, ge=1)
    stage1_min_seed_ratio: float = Field(default=0.25, ge=0.0, le=1.0)
    stage1_hop_seeds: int = Field(default=4, ge=1)
    stage1_hop_decay: float = Field(default=0.90, gt=0.0, le=1.0)
    stage1_max_entity_degree: int = Field(default=12, ge=1)
    stage2_attn_weight: float = Field(default=1.0, ge=0.0)
    stage2_idf_weight: float = Field(default=0.35, ge=0.0)
    stage2_recency_weight: float = Field(default=0.10, ge=0.0)

    # --- 4.4 Dense hidden-state retrieval & semantic novelty gating ---
    enable_dense_retrieval: bool = Field(default=True)
    dense_layer_fraction: float = Field(default=0.75, gt=0.0, le=1.0)
    dense_novelty_cos_threshold: float = Field(default=0.52, ge=-1.0, le=1.0)
    dense_novelty_min_matches: int = Field(default=2, ge=1)
    dense_novelty_window: int = Field(default=8, ge=2)
    dense_stage1_weight: float = Field(default=1.0, ge=0.0)
    lexical_stage1_weight: float = Field(default=0.35, ge=0.0)


class SGFConfig(BaseModel):
    """Top-level configuration for Semantic Gravity Fields resident cache & orbital store.

    Default slot geometry matches SPEC Sec. 2.1:
        S = N_wells (384) + R_max (192) + B (64) + W (384) = 1024 non-anchor slots.
    """

    model_config = ConfigDict(frozen=True)

    # Resident field slot budgets (per KV head, per global full-attention layer)
    n_wells: int = Field(default=384, ge=1)
    recalled_max: int = Field(default=192, ge=0)
    bridge_size: int = Field(default=64, ge=1)
    window_size: int = Field(default=384, ge=1)
    max_anchor_size: int = Field(default=256, ge=0)

    # Feature flags
    enable_gist: bool = Field(default=True)
    enable_orbital: bool = Field(default=True)
    enable_sink_filter: bool = Field(default=True)

    # Chunking thresholds (SPEC Sec. 5)
    long_input_threshold: int = Field(default=4096, ge=256)
    body_chunk_size: int = Field(default=2048, ge=64)
    query_chunk_size: int = Field(default=512, ge=32)

    # Isolated heuristics configuration
    heuristics: SGFHeuristicsConfig = Field(default_factory=SGFHeuristicsConfig)

    @property
    def frame_span(self) -> int:
        """Total non-anchor frame span S = N_wells + R_max + B + W."""
        return self.n_wells + self.recalled_max + self.bridge_size + self.window_size

    @property
    def well_capacity(self) -> int:
        """Working well buffer capacity C = N_wells + B."""
        return self.n_wells + self.bridge_size

    @model_validator(mode="after")
    def _validate_budgets(self) -> SGFConfig:
        if self.frame_span < 16:
            raise ValueError(f"frame_span must be >= 16, got {self.frame_span}")
        return self
