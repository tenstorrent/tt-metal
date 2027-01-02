# SPDX-FileCopyrightText: © 2027 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""One GLM-5.4 layer on the CPU, from the references in ``deepseek_v3_d_p``. A decode step is a chunk of one token."""

from __future__ import annotations

import torch

from models.demos.deepseek_v3_d_p.reference.cpu_deepseek_v32 import SparseMLAReference
from models.demos.deepseek_v3_d_p.reference.glm_5_3.block import glm_ffn_half_reference, rms_norm
from models.demos.deepseek_v3_d_p.reference.glm_5_4.loop import LoopPass2MLAReference, mla_weights_with_indexer
from models.demos.deepseek_v3_d_p.reference.glm_5_4.ops import pass1_indices
from models.demos.deepseek_v3_d_p.reference.glm_5_4_config import glm_5_4_hf_config
from models.demos.glm54.tt.config import GLM54Config

PARTS = ("gate_proj", "up_proj", "down_proj")


class ReferenceLayer:
    """Keeps the caches of both cycles between calls. ``weights`` as ``Checkpoint.layer`` returns them."""

    def __init__(self, cfg: GLM54Config, layer: int, weights: dict[str, torch.Tensor], max_seq: int):
        self.shares_topk = max_seq > cfg.index_topk and not cfg.has_indexer(layer)
        self.config = glm_5_4_hf_config(max_seq)
        self.experts_per_token = cfg.num_experts_per_tok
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
        # of cycle 0, for cycle 1 and (the top-k) for the layers that share it
        self.topk, self.kvpe = None, None
        self.carry = None
        # of the last call, MoE layers only. [S]: how far the last chosen expert is above the best one that was not chosen. At a
        # small margin, a small numeric difference makes the chip choose the other one. ``swapped``: for a call with one
        # token, the output with these two swapped.
        self.expert_margin, self.swapped = None, None
        self.after_attention = None  # of the last call: the input of its MLP or expert part

    def forward(self, x: torch.Tensor, start: int, cycle: int = 0, topk: torch.Tensor | None = None) -> torch.Tensor:
        """x [1, S, hidden] at positions ``start``... -> [1, S, hidden]. Cycle 1 of a chunk comes after its cycle 0.
        ``topk``: the ``topk`` of the layer whose selection this one shares (above ``index_topk`` tokens)."""
        normed = rms_norm(x, self.norms[0], self.config.rms_norm_eps)
        if cycle == 0:
            if self.shares_topk and topk is None:
                raise ValueError("this layer shares another layer's top-k")
            attention = self.mla.forward(normed, actual_start=start, indexer_topk=topk if self.shares_topk else None)
            self.topk, self.kvpe = self.mla.indexer_topk, self.mla.kvpe_cache
        else:
            attention, self.carry, _ = self.cycle1.forward(
                normed,
                kvpe_a=self.kvpe,
                indices_a=pass1_indices(self.topk, start, self.config.index_topk),
                actual_start=start,
                window_carry=self.carry,
            )
        h = self.after_attention = x + attention
        ffn = lambda weights: glm_ffn_half_reference(self.config, h, self.norms[1], **weights)
        if "moe_weights" in self.ffn:
            moe = self.ffn["moe_weights"]
            weight, bias = (moe["gate_weights"][k] for k in ("weight", "e_score_correction_bias"))
            normed = rms_norm(h, self.norms[1], self.config.rms_norm_eps)[0].float()
            best = (torch.sigmoid(normed @ weight.float().t()) + bias).topk(self.experts_per_token + 1, dim=-1)
            self.expert_margin = best.values[:, -2] - best.values[:, -1]
            if x.shape[1] == 1:
                bias = bias.clone()
                bias[best.indices[0, -2]] = -1e9  # without the last chosen expert, the next one takes its place
                gate = {"weight": weight, "e_score_correction_bias": bias}
                self.swapped = ffn({"moe_weights": {**moe, "gate_weights": gate}})
        return ffn(self.ffn)
