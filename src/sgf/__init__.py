"""Semantic Gravity Fields (SGF) — Fixed-memory long-context KV cache for unmodified LLMs."""

from sgf.batch_runner import SGFBatchRunner
from sgf.cache import SGFCache, get_global_layer_indices
from sgf.config import SGFConfig, SGFHeuristicsConfig
from sgf.field import SGFFieldLayer, build_sink_token_lut, compute_gist_frame_positions
from sgf.orbital_recall import OrbitalRecall
from sgf.orbital_store import OrbitalRecord, OrbitalStore
from sgf.rope import apply_rope_pos, composed_rope_shift, invert_rope_pos
from sgf.runner import SGFRunner, TurnResult
from sgf.trl_grpo import (
    EnvStepResult,
    SGFGRPORolloutConfig,
    SGFGRPORolloutWrapper,
    make_env_reward_func,
)

__all__ = [
    "EnvStepResult",
    "OrbitalRecall",
    "OrbitalRecord",
    "OrbitalStore",
    "SGFBatchRunner",
    "SGFCache",
    "SGFConfig",
    "SGFGRPORolloutConfig",
    "SGFGRPORolloutWrapper",
    "SGFHeuristicsConfig",
    "SGFFieldLayer",
    "SGFRunner",
    "TurnResult",
    "apply_rope_pos",
    "build_sink_token_lut",
    "composed_rope_shift",
    "compute_gist_frame_positions",
    "get_global_layer_indices",
    "invert_rope_pos",
    "make_env_reward_func",
]
