# SPDX-FileCopyrightText: © 2027 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""One GLM-5.4 layer on the CPU, from the references in ``deepseek_v3_d_p``. A decode step is a chunk of one token."""

from __future__ import annotations

import torch

from models.demos.deepseek_v3_d_p.reference.cpu_deepseek_v32 import SparseMLAReference
from models.demos.deepseek_v3_d_p.reference.glm_5_3.block import glm_decoder_layer_reference
from models.demos.deepseek_v3_d_p.reference.glm_5_4.loop import (
    LoopPass2MLAReference,
    glm54_pass2_layer_reference,
    mla_weights_with_indexer,
)
from models.demos.deepseek_v3_d_p.reference.glm_5_4.ops import pass1_indices
from models.demos.deepseek_v3_d_p.reference.glm_5_4_config import glm_5_4_hf_config
from models.demos.glm54.tt.config import GLM54Config

PARTS = ("gate_proj", "up_proj", "down_proj")


class ReferenceLayer:
    """Keeps the caches of both cycles between calls. ``weights`` as ``Checkpoint.layer`` returns them."""

    def __init__(self, cfg: GLM54Config, layer: int, weights: dict[str, torch.Tensor], max_seq: int):
        if max_seq > cfg.index_topk:
            raise ValueError("above index_topk tokens a shared layer needs another layer's top-k")
        self.config = glm_5_4_hf_config(max_seq)
        self.norms = weights["input_layernorm.weight"], weights["post_attention_layernorm.weight"]
        attention = {k.removeprefix("self_attn."): v for k, v in weights.items() if k.startswith("self_attn.")}
        if "indexer.k_norm.bias" in attention:
            attention["indexer.k_norm_bias.weight"] = attention.pop("indexer.k_norm.bias")
        mlp = lambda at: {part: weights[f"{at}{part}.weight"] for part in PARTS}
        if cfg.is_sparse(layer):
            self.ffn = {
                "moe_weights": {
                    "gate_weights": {k: weights[f"mlp.gate.{k}"] for k in ("weight", "e_score_correction_bias")},
                    "routed_expert_weights": [mlp(f"mlp.experts.{e}.") for e in range(cfg.n_routed_experts)],
                    "shared_expert_weights": mlp("mlp.shared_experts."),
                }
            }
        else:
            self.ffn = {"ffn_weights": mlp("mlp.")}
        self.mla = SparseMLAReference(self.config, mla_weights_with_indexer(self.config, attention), seq_len=max_seq)
        self.cycle1 = LoopPass2MLAReference(self.mla, window=cfg.loop_swa_window, latent_dim=cfg.kv_lora_rank)
        self.topk, self.carry = None, None

    def forward(self, x: torch.Tensor, start: int, cycle: int = 0) -> torch.Tensor:
        """x [1, S, hidden] at positions ``start``... -> [1, S, hidden]. Cycle 1 of a chunk comes after its cycle 0."""
        if cycle == 0:
            out, _, topk = glm_decoder_layer_reference(
                self.config,
                None,
                *self.norms,
                x,
                x.shape[1],
                mla_ref=self.mla,
                actual_start=start,
                return_indexer_topk=True,
                **self.ffn,
            )
            self.topk = pass1_indices(topk, start, self.config.index_topk)
            return out
        result = glm54_pass2_layer_reference(
            self.config,
            self.cycle1,
            *self.norms,
            x,
            kvpe_a=self.mla.kvpe_cache,
            indices_a=self.topk,
            actual_start=start,
            window_carry=self.carry,
            **self.ffn,
        )
        self.carry = result.window_carry
        return result.output
