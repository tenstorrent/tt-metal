# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 (``glm_moe_dsa``) text config: dims, the per-layer schedule, and the DSA indexer reuse map.

``Glm53Config`` parses the checkpoint's flat ``config.json`` without importing transformers (``glm_moe_dsa`` is not
AutoConfig-loadable in the TT python env). Defaults are the zai-org/GLM-5.3 values, so the class also works with no
checkpoint at all (synthetic-weight tests).

How GLM-5.3 differs from GLM-5.3-Flash (``models/experimental/glm53_flash/tt/config.py``):

* every one of the 78 layers is MLA + DSA (no KDA, no mHC: a plain residual stream);
* MLA has a decoupled RoPE part (``qk_rope_head_dim = 64``, interleaved, theta 8e6) next to ``qk_nope_head_dim = 192``;
* the DSA indexer does not pool keys (``index_kpool = 1``) and runs only on ``full`` layers; ``shared`` layers reuse the
  most recent full layer's top-k (``indexer_types``: 21 full / 57 shared);
* hidden 6144, 256 routed experts, ``q_lora_rank = 2048``, no SwiGLU clamp (``swiglu_limit = inf``);
* text only, and layer ``num_hidden_layers`` (78) is the MTP layer.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, fields
from pathlib import Path

DENSE = "dense"
SPARSE = "sparse"
FULL = "full"
SHARED = "shared"


@dataclass
class Glm53Config:
    vocab_size: int = 154880
    hidden_size: int = 6144
    intermediate_size: int = 12288
    moe_intermediate_size: int = 2048
    num_hidden_layers: int = 78
    num_nextn_predict_layers: int = 1
    first_k_dense_replace: int = 3
    rms_norm_eps: float = 1e-5
    max_position_embeddings: int = 1048576

    # MLA
    num_attention_heads: int = 64
    num_key_value_heads: int = 64
    q_lora_rank: int = 2048
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 192
    qk_rope_head_dim: int = 64
    v_head_dim: int = 256
    rope_theta: float = 8_000_000.0
    rope_interleave: bool = True

    # DSA lightning indexer
    index_n_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 2048
    index_topk_freq: int = 4
    index_skip_topk_offset: int = 3
    indexer_rope_interleave: bool = True
    index_share_for_mtp_iteration: bool = True
    # GLM-5.3 does not pool indexer keys. Kept as a field (= 1) so the Flash-derived TP helpers that read
    # ``cfg.index_kpool`` (``tt.common.sparse_from``) give the right sparse boundary.
    index_kpool: int = 1

    # MoE
    n_routed_experts: int = 256
    n_shared_experts: int = 1
    num_experts_per_tok: int = 8
    n_group: int = 1
    topk_group: int = 1
    routed_scaling_factor: float = 2.5
    norm_topk_prob: bool = True
    scoring_func: str = "sigmoid"
    topk_method: str = "noaux_tc"
    # GLM-5.3 has no SwiGLU clamp; inf makes ``swiglu_clamped`` / ``fused_experts`` skip it.
    swiglu_limit: float = math.inf

    mlp_layer_types: list[str] | None = None
    indexer_types: list[str] | None = None

    def __post_init__(self):
        n = self.num_hidden_layers
        if self.mlp_layer_types is None:
            k = min(self.first_k_dense_replace, n)
            self.mlp_layer_types = [DENSE] * k + [SPARSE] * (n - k)
        if self.indexer_types is None:
            self.indexer_types = default_indexer_types(n, self.index_topk_freq, self.index_skip_topk_offset)
        assert len(self.mlp_layer_types) == n, (len(self.mlp_layer_types), n)
        assert len(self.indexer_types) == n, (len(self.indexer_types), n)
        assert set(self.mlp_layer_types) <= {DENSE, SPARSE}, self.mlp_layer_types
        assert set(self.indexer_types) <= {FULL, SHARED}, self.indexer_types
        assert self.indexer_types[0] == FULL, "the first layer must own an indexer (shared layers reuse a prior one)"
        assert self.qk_rope_head_dim > 0, "GLM-5.3 MLA has a RoPE part; NoPE MLA is GLM-5.3-Flash"
        assert self.index_kpool == 1, "GLM-5.3's indexer does not pool keys"

    # --- dims ---
    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    @property
    def mtp_layer_idx(self) -> int:
        """The MTP layer's checkpoint index (``model.layers.78``)."""
        return self.num_hidden_layers

    # --- per-layer schedule ---
    def is_moe(self, layer_idx: int) -> bool:
        if layer_idx >= self.num_hidden_layers:  # MTP layer: MoE
            return True
        return self.mlp_layer_types[layer_idx] == SPARSE

    def owns_indexer(self, layer_idx: int) -> bool:
        """True for a ``full`` layer (runs the indexer, has ``self_attn.indexer.*`` weights). The MTP layer has its
        own indexer weights."""
        if layer_idx >= self.num_hidden_layers:
            return True
        return self.indexer_types[layer_idx] == FULL

    def indexer_source(self, layer_idx: int) -> int:
        """The layer whose top-k selection ``layer_idx`` uses: itself if ``full``, else the most recent full layer."""
        if self.owns_indexer(layer_idx):
            return layer_idx
        return max(i for i in range(layer_idx) if self.indexer_types[i] == FULL)

    @property
    def full_indexer_layers(self) -> list[int]:
        return [i for i, t in enumerate(self.indexer_types) if t == FULL]

    def full_indexer_rank(self, layer_idx: int) -> int:
        """Number of full-indexer layers before ``layer_idx``: the compacted indexer-K cache slot of a full layer."""
        return sum(1 for t in self.indexer_types[:layer_idx] if t == FULL)

    # --- loading ---
    @classmethod
    def from_dict(cls, raw: dict) -> "Glm53Config":
        tc = dict(raw.get("text_config", raw))
        if tc.get("model_type") not in (None, "glm_moe_dsa"):
            raise ValueError(f"not a GLM-5.3 (glm_moe_dsa) config: model_type={tc.get('model_type')!r}")
        rope = tc.get("rope_parameters") or {}
        if "rope_theta" in rope:
            tc.setdefault("rope_theta", rope["rope_theta"])
        names = {f.name for f in fields(cls)}
        kw = {k: v for k, v in tc.items() if k in names}
        if kw.get("swiglu_limit") is None:
            kw.pop("swiglu_limit", None)
        return cls(**kw)

    @classmethod
    def from_json(cls, path: str | Path) -> "Glm53Config":
        """Load from a snapshot directory (its ``config.json``) or a config file."""
        p = Path(path)
        if p.is_dir():
            p = p / "config.json"
        return cls.from_dict(json.loads(p.read_text()))


def default_indexer_types(n: int, freq: int, skip_offset: int) -> list[str]:
    """The ``indexer_types`` GLM-5.3 ships when a config omits it: the first ``skip_offset`` layers are full, then each
    run of ``freq`` layers is ``freq - 1`` shared followed by one full (0-2, 6, 10, ..., 74 -> 21 full of 78)."""
    return [FULL if i < skip_offset or (i - skip_offset + 1) % freq == 0 else SHARED for i in range(n)]


def load_hf_config(snapshot_dir: str | Path) -> Glm53Config:
    return Glm53Config.from_json(snapshot_dir)
