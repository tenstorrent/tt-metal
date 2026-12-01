# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 decoder layer, decode step, on one ``1 x tp`` stage (``modeling_glm_moe_dsa.GlmMoeDsaDecoderLayer``):

    h   = x + attn(rms_norm(x) * input_layernorm)
    out = h + mlp(rms_norm(h) * post_attention_layernorm)

``attn`` is :class:`~.attention.GLM53MLADecode` (MLA + DSA); ``mlp`` the dense SwiGLU (layers ``< first_k_dense_replace``,
:class:`~.mlp.GLM53MLP`) or the MoE (:class:`~.moe.GLM53MoE`). A ``shared``-indexer layer reuses the selection of its
``indexer_source`` layer, which must run earlier in the same step. Activations are ``[1, 1, 32, D]`` bf16 TILE,
replicated over the stage, with the token in row 0.
"""

from __future__ import annotations

from typing import Optional

import ttnn
from models.experimental.glm53.tt.common import DRAM, TPContext, WeightLoader
from models.experimental.glm53.tt.decode.attention import DecodeStep, GLM53MLADecode, IndexerState
from models.experimental.glm53.tt.decode.mlp import GLM53MLP
from models.experimental.glm53.tt.decode.moe import GLM53MoE


class GLM53DecoderLayer:
    def __init__(
        self,
        ctx: TPContext,
        cfg,
        layer_idx: int,
        src,
        load: WeightLoader,
        *,
        max_seq: int,
        indexer_source: Optional["GLM53DecoderLayer | IndexerState"] = None,
    ):
        self.ctx, self.cfg, self.layer_idx = ctx, cfg, layer_idx
        assert (indexer_source is None) == cfg.owns_indexer(layer_idx), (
            f"layer {layer_idx} is {cfg.indexer_types[layer_idx]}: a shared layer needs its indexer source "
            f"(layer {cfg.indexer_source(layer_idx)}), a full layer none"
        )
        assert not isinstance(indexer_source, GLM53DecoderLayer) or indexer_source.layer_idx == cfg.indexer_source(
            layer_idx
        )
        self.eps = cfg.rms_norm_eps
        norm = lambda name: load(name, lambda: src[f"{name}.weight"].reshape(1, 1, 1, -1))
        self.input_norm = norm("input_layernorm")
        self.post_norm = norm("post_attention_layernorm")
        self.attn = GLM53MLADecode(
            ctx,
            cfg,
            src,
            load,
            max_seq=max_seq,
            indexer_source=getattr(indexer_source, "attn", indexer_source),  # a layer's attention, or a mirror
        )
        self.is_moe = cfg.is_moe(layer_idx)
        if self.is_moe:
            self.mlp = GLM53MoE(ctx, cfg, src, load)
        else:
            self.mlp = GLM53MLP(ctx, src, "mlp", load, cfg.swiglu_limit, "mlp")

    def forward(self, x: ttnn.Tensor, step: DecodeStep) -> ttnn.Tensor:
        """x [1, 1, 32, D] (row 0 the token) -> the layer's output, same layout."""
        ctx = self.ctx
        a = ttnn.rms_norm(x, epsilon=self.eps, weight=self.input_norm, compute_kernel_config=ctx.hifi4)
        h = ttnn.add(x, self.attn.forward(a, step), memory_config=DRAM)  # attn's [1, 1, 1, D] row broadcasts
        m = ttnn.rms_norm(h, epsilon=self.eps, weight=self.post_norm, compute_kernel_config=ctx.hifi4)
        y = self.mlp.decode_forward(m, None) if self.is_moe else self.mlp.decode_forward(m)
        return ttnn.add(h, y, memory_config=DRAM)
