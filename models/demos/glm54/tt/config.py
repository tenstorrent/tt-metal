# SPDX-FileCopyrightText: © 2027 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.4 (``GlmLoopForConditionalGeneration``, text tower): the published config and the execution order.

The checkpoint stores 78 decoder layers and one MTP layer. The loop runs layers 26-53 two times with the same weights:

    prelude (26 layers) -> cycle 0 (28) -> gate 0 -> cycle 1 (28) -> gate 1 -> coda (24) = 106 layer passes

Cycle 1 has no indexer pass and no full cache of its own: a layer attends its cycle-0 cache at the cycle-0 top-k, plus its
own last ``loop_swa_window`` positions, in one softmax.
"""

from __future__ import annotations

import json
from collections.abc import Collection
from dataclasses import dataclass, fields
from pathlib import Path


@dataclass(frozen=True)
class LayerPass:
    """One step of a forward pass. ``cycle`` is None outside the loop."""

    index: int  # position in the 106 passes
    layer: int  # checkpoint layer that holds the weights
    cycle: int | None
    runs_indexer: bool  # computes its own top-k
    topk_from: int  # the layer whose top-k (cycle 0, prelude or coda) this pass reads
    gate_after: int | None  # the damp gate that closes the cycle after this pass


@dataclass(frozen=True)
class GLM54Config:
    """Values of ``text_config`` in the published ``config.json``. The defaults are GLM-5.4's."""

    hidden_size: int = 6144
    vocab_size: int = 154880
    num_hidden_layers: int = 78
    num_nextn_predict_layers: int = 1
    max_position_embeddings: int = 1048576
    rms_norm_eps: float = 1e-5
    # loop
    loop_prelude_layers: int = 26
    loop_layers: int = 28
    loop_coda_layers: int = 24
    loop_cycles: int = 2
    loop_swa_window: int = 128
    # MLA
    num_attention_heads: int = 64
    q_lora_rank: int = 2048
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 192
    qk_rope_head_dim: int = 64
    v_head_dim: int = 256
    rope_theta: float = 8000000
    mrope_section: tuple[int, ...] = (8, 12, 12)
    # sparse attention indexer
    index_n_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 2048
    index_share_for_mtp_iteration: bool = True
    indexer_types: tuple[str, ...] = ("full",) * 3 + (("shared",) * 3 + ("full",)) * 18 + ("shared",) * 3
    # MLP / MoE
    first_k_dense_replace: int = 3
    intermediate_size: int = 12288
    moe_intermediate_size: int = 2048
    n_routed_experts: int = 256
    n_shared_experts: int = 1
    num_experts_per_tok: int = 8
    routed_scaling_factor: float = 2.5
    norm_topk_prob: bool = True
    # tokens
    pad_token_id: int = 154820
    eos_token_id: tuple[int, ...] = (154820, 154827, 154829)

    def __post_init__(self) -> None:
        regions = self.loop_prelude_layers + self.loop_layers + self.loop_coda_layers
        if regions != self.num_hidden_layers:
            raise ValueError(f"prelude + loop + coda = {regions} layers, num_hidden_layers = {self.num_hidden_layers}")
        if self.loop_cycles < 1 or self.loop_layers < 1 or self.loop_swa_window < 1:
            raise ValueError("loop_cycles, loop_layers and loop_swa_window must be 1 or more")
        if len(self.indexer_types) != self.num_hidden_layers or set(self.indexer_types) - {"full", "shared"}:
            raise ValueError("indexer_types needs one 'full' or 'shared' per hidden layer")
        for start in (0, self.loop_prelude_layers):
            if self.indexer_types[start] != "full":
                raise ValueError(f"layer {start} starts a region and must have its own indexer")

    @classmethod
    def from_hf(cls, path: str | Path) -> "GLM54Config":
        """Read a GLM-5.4 ``config.json`` (or the folder that holds it). Every field must be present."""
        path = Path(path)
        raw = json.loads((path / "config.json" if path.is_dir() else path).read_text())
        if raw.get("model_type") != "glm_loop":
            raise ValueError(f"expected model_type 'glm_loop', got {raw.get('model_type')!r}")
        text = dict(raw["text_config"])
        text.update({k: text["rope_parameters"][k] for k in ("rope_theta", "mrope_section")})
        as_tuple = {"mrope_section", "indexer_types", "eos_token_id"}
        return cls(**{f.name: tuple(text[f.name]) if f.name in as_tuple else text[f.name] for f in fields(cls)})

    @property
    def kvpe_dim(self) -> int:
        """Width of one cached row: the KV latent and the rotary part of the key."""
        return self.kv_lora_rank + self.qk_rope_head_dim

    @property
    def loop_range(self) -> range:
        return range(self.loop_prelude_layers, self.loop_prelude_layers + self.loop_layers)

    def is_sparse(self, layer: int) -> bool:
        """True for an MoE layer (the MTP layer is one)."""
        return layer >= self.first_k_dense_replace

    def has_indexer(self, layer: int) -> bool:
        """True if the checkpoint has indexer weights for ``layer`` (the MTP layer has them)."""
        return layer >= self.num_hidden_layers or self.indexer_types[layer] == "full"

    def topk_layer(self, layer: int) -> int:
        """The nearest layer at or before ``layer`` that computes a top-k."""
        return next(i for i in range(layer, -1, -1) if self.has_indexer(i))

    def layer_passes(self, layers: Collection[int] | None = None) -> list[LayerPass]:
        """The main model's passes in execution order (the MTP layer is not one of them). ``layers``: a part of the layers,
        for tests; it must have a loop layer, and the layer whose top-k another one shares."""
        kept = [i for i in range(self.num_hidden_layers) if layers is None or i in layers]
        loop = [i for i in kept if i in self.loop_range]
        if not loop or any(self.topk_layer(i) not in kept for i in kept):
            raise ValueError(f"{kept} has no loop layer, or not every layer whose top-k is shared")
        order = [(i, None) for i in kept if i < loop[0]]
        order += [(i, c) for c in range(self.loop_cycles) for i in loop]
        order += [(i, None) for i in kept if i > loop[-1]]
        return [
            LayerPass(
                index=n,
                layer=i,
                cycle=c,
                runs_indexer=self.has_indexer(i) and c in (None, 0),
                topk_from=self.topk_layer(i),
                gate_after=c if c is not None and i == loop[-1] else None,
            )
            for n, (i, c) in enumerate(order)
        ]
