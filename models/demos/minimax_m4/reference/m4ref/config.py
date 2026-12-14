"""MiniMax-M4 dims from the HF-style config (/data/handrews/minimax-m4/config.json), with test overrides."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, replace
from pathlib import Path

# Vendored copy (models/demos/minimax_m4/reference/m4ref): the default config is the in-tree one. M4_CONFIG overrides.
DEFAULT_CONFIG = Path(
    os.environ.get("M4_CONFIG") or Path(__file__).resolve().parents[2] / "configs" / "MiniMax-M4" / "config.json"
)


@dataclass(frozen=True)
class M4Config:
    hidden: int
    n_layers: int
    vocab: int
    eps: float
    n_heads: int
    head_dim: int
    v_head_dim: int
    rotary_dim: int
    rope_theta: float
    rope_factor: float
    rope_orig_max: int
    rope_beta_fast: float
    rope_beta_slow: float
    dense_inter: int
    moe_inter: int
    n_experts: int
    topk_experts: int
    routed_scale: float
    swiglu_alpha: float
    swiglu_limit: float
    moe_layers: tuple[int, ...]
    block: int
    topk_blocks: int
    init_blocks: int
    local_blocks: int
    idx_heads: int
    idx_dim: int
    idx_rotary_dim: int
    pool_ratio: int
    lookahead: int
    no_lookahead_layers: tuple[int, ...]

    def is_moe(self, layer: int) -> bool:
        return bool(self.moe_layers[layer])

    def query_source(self, layer: int) -> int:
        return layer if layer in self.no_lookahead_layers else layer - self.lookahead

    def with_(self, **kw) -> "M4Config":
        return replace(self, **kw)

    @classmethod
    def load(cls, path: Path | str = DEFAULT_CONFIG, **overrides) -> "M4Config":
        r = json.loads(Path(path).read_text())
        s = r["sparse_attention_config"]
        rs = r["rope_scaling"]
        assert r["num_key_value_heads"] == 1 and r["attention_k_eq_v"] and r["use_gemma_norm"]
        assert s["sparse_score_type"] == "max" and s["sparse_index_compress_type"] == "learned_query_softmax_pool"
        assert rs.get("mscale", 1.0) == 1.0 and rs.get("mscale_all_dim", 1.0) == 1.0
        cfg = cls(
            hidden=r["hidden_size"],
            n_layers=r["num_hidden_layers"],
            vocab=r["vocab_size"],
            eps=r["rms_norm_eps"],
            n_heads=r["num_attention_heads"],
            head_dim=r["head_dim"],
            v_head_dim=r["v_head_dim"],
            rotary_dim=r["rotary_dim"],
            rope_theta=float(r["rope_theta"]),
            rope_factor=rs["factor"],
            rope_orig_max=rs["original_max_position_embeddings"],
            rope_beta_fast=rs["beta_fast"],
            rope_beta_slow=rs["beta_slow"],
            dense_inter=r["dense_intermediate_size"],
            moe_inter=r["intermediate_size"],
            n_experts=r["num_local_experts"],
            topk_experts=r["num_experts_per_tok"],
            routed_scale=r["routed_scaling_factor"],
            swiglu_alpha=r["swiglu_alpha"],
            swiglu_limit=r["swiglu_limit"],
            moe_layers=tuple(r["moe_layer_freq"]),
            block=s["sparse_block_size"],
            topk_blocks=s["sparse_topk_blocks"],
            init_blocks=s["sparse_init_block"],
            local_blocks=s["sparse_local_block"],
            idx_heads=s["sparse_num_index_heads"],
            idx_dim=s["sparse_index_dim"],
            idx_rotary_dim=s["sparse_index_rotary_dim"],
            pool_ratio=s["sparse_index_compress_ratio"],
            lookahead=s["sparse_index_lookahead"],
            no_lookahead_layers=tuple(s["sparse_index_no_lookahead_layers"]),
        )
        return replace(cfg, **overrides)
