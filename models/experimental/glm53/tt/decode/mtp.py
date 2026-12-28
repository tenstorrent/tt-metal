# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 multi-token prediction (MTP) head, decode step, on the last pipeline stage.

The checkpoint's layer ``num_hidden_layers`` (78) is one DeepSeek-V3-style next-n predictor (``num_nextn_predict_layers
= 1``). At the step for position ``p`` the main model's final-normed hidden state ``h_p`` and the token it just
predicted, ``t_{p+1}``, give a draft of ``t_{p+2}`` (as vLLM's ``glm4_moe_mtp`` / ``deepseek_mtp``)::

    x     = eh_proj([enorm(embed(t_{p+1})) | hnorm(h_p)])        # [2D] -> [D]
    x     = decoder_layer_78(x, position p)                      # MLA + DSA indexer + MoE, its own caches
    draft = argmax(lm_head(shared_head.norm(x)))

The embedding and LM head are the main model's (the MTP layer has none of its own). The last stage holds the LM head
but not the embedding, and a replicated ``[V, D]`` table (1.9 GB a chip) does not fit next to 15 layers, so the MTP
keeps the table vocab-sharded: each chip looks the token up in its ``V / tp`` rows (a token outside them hits a zero
row appended to each shard) and an all-reduce sums the one non-zero row. ``eh_proj`` is K-split over the stage (each
chip its ``2D / tp`` input slice) and all-reduced into the decoder layer's residual row.
"""

from __future__ import annotations

import torch

import ttnn
from models.experimental.glm53.tt.common import (
    DRAM,
    RM,
    TL,
    TPContext,
    WeightLoader,
    row_all_reduce,
    row_norm,
    to_row,
    verify_mem,
)
from models.experimental.glm53.tt.decode.attention import DecodeStep, VerifyStep
from models.experimental.glm53.tt.decode.decoder_layer import GLM53DecoderLayer


class GLM53MTP:
    """The MTP layer on a stage that also holds the LM head (``lm_head`` ``[D, V / tp]`` per chip, ``vocab_offset``
    each chip's first vocab id as :func:`~.model.argmax_constants` makes them). ``moe_service`` (a
    :class:`~.persistent_moe.MoEService`): the layer's MoE runs on it if it serves the layer."""

    def __init__(
        self,
        ctx: TPContext,
        cfg,
        src,
        model_src,
        cache_dir,
        *,
        max_seq: int,
        verify: bool = False,
        moe_service=None,
        slots: int = 1,
    ):
        self.ctx, self.cfg = ctx, cfg
        self.hidden, self.eps = cfg.hidden_size, cfg.rms_norm_eps
        idx = cfg.mtp_layer_idx
        load = WeightLoader(ctx, cache_dir, f"L{idx}")
        norm = lambda name: load(name, lambda: src[f"{name}.weight"].reshape(1, 1, 1, -1))
        self.enorm = norm("enorm")
        self.hnorm = norm("hnorm")
        self.head_norm = norm("shared_head.norm")
        # eh_proj.weight [D, 2D] (out, in) -> [2D, D], rows split over the stage: chip c multiplies input slice c
        self.eh_proj = load(
            "eh_proj", lambda: src["eh_proj.weight"].t(), dtype=ttnn.bfloat8_b, shard_dim=0
        )  # [2D / tp, D] per chip
        tp, v = ctx.tp, cfg.vocab_size
        assert v % tp == 0, (v, tp)
        self.vocab_local = v // tp

        def sharded_embed():  # [tp * (V / tp + 1), D]: each chip's V / tp rows, then a zero row
            e = model_src.embedding().reshape(tp, self.vocab_local, -1)
            return torch.cat([e, torch.zeros(tp, 1, e.shape[-1], dtype=e.dtype)], 1).reshape(-1, e.shape[-1])

        self.embed = WeightLoader(ctx, cache_dir, "model")("embed_vshard", sharded_embed, layout=RM, shard_dim=0)
        self.layer = GLM53DecoderLayer(
            ctx, cfg, idx, src, load, max_seq=max_seq, verify=verify, moe_service=moe_service, slots=slots
        )

    def embed_row(self, tok: ttnn.Tensor, vocab_offset: ttnn.Tensor) -> ttnn.Tensor:
        """``tok`` [1, 1, 1, 1] int32 RM (replicated) -> its embedding as a residual row."""
        tok_f = ttnn.typecast(ttnn.to_layout(tok, TL), ttnn.float32)
        return row_all_reduce(self.ctx, self._embed_partial(tok_f, vocab_offset))

    def _embed_partial(self, tok_f: ttnn.Tensor, vocab_offset: ttnn.Tensor) -> ttnn.Tensor:
        """``tok_f`` [1, 1, 1, 1] fp32 TILE -> this chip's share of its embedding [1, 1, 1, D] RM (its row if the token
        is in this chip's vocab shard, else zeros): the shares sum to the embedding."""
        local = ttnn.subtract(tok_f, vocab_offset)  # this chip's row (exact below 2^24)
        inside = ttnn.logical_and(ttnn.ge(local, 0.0), ttnn.lt(local, float(self.vocab_local)))
        row = ttnn.where(inside, local, float(self.vocab_local))  # else the zero row
        row = ttnn.reshape(ttnn.to_layout(ttnn.typecast(row, ttnn.uint32), RM), (1, 1))
        e = ttnn.embedding(row, self.embed, layout=RM, dtype=ttnn.bfloat16)
        return ttnn.reshape(e, (1, 1, 1, self.hidden))

    def forward(
        self, h: ttnn.Tensor, tok: ttnn.Tensor, step: DecodeStep, lm_head: ttnn.Tensor, vocab_offset: ttnn.Tensor
    ) -> ttnn.Tensor:
        """``h`` the main model's final-normed hidden state ([1, 1, 32, D] TILE, row 0), ``tok`` the token it predicted
        ([1, 1, 1, 1] int32 RM) -> the draft of the token after it, [1, 1, 1, 1] int32 RM, replicated."""
        from models.experimental.glm53.tt.decode.model import vocab_sharded_argmax

        ctx = self.ctx
        e = row_norm(self.embed_row(tok, vocab_offset), self.enorm, self.eps, layout=TL)  # [1, 1, 32, D]
        hn = row_norm(to_row(ctx, h), self.hnorm, self.eps, layout=TL)
        eh = ctx.local_slice(ttnn.concat([e, hn], dim=3, memory_config=DRAM), dim=3)  # [1, 1, 32, 2D / tp]
        x = row_all_reduce(
            ctx, ttnn.matmul(eh, self.eh_proj, compute_kernel_config=ctx.hifi2, memory_config=DRAM)
        )  # the residual row
        x, pending = self.layer.forward_row(x, None, step)
        hm = row_norm(x, self.head_norm, self.eps, residual=pending, layout=TL)
        lg = ttnn.matmul(hm, lm_head, compute_kernel_config=ctx.hifi2, memory_config=DRAM)
        lg = ttnn.slice(lg, (0, 0, 0, 0), (1, 1, 1, lm_head.shape[-1]))
        return vocab_sharded_argmax(ctx, lg, vocab_offset)

    def forward_verify(
        self,
        h: ttnn.Tensor,
        toks: list[ttnn.Tensor],
        step: VerifyStep,
        lm_head: ttnn.Tensor,
        vocab_offset: ttnn.Tensor,
    ) -> list[ttnn.Tensor]:
        """The MTP head on an MTP verify step's T rows: ``h`` the main model's final-normed rows [1, 1, T, D] in
        [T, 32] tiles (:func:`~..common.verify_mem`), ``toks[t]`` the token at ``pos + t + 1`` ([1, 1, 1, 1] fp32 TILE)
        -> each row's draft of the token after it, [1, 1, 1, 1] int32 RM each. Row t runs the MTP layer at
        ``pos + t`` (its caches get every row; a row a later step overwrites is harmless)."""
        from models.experimental.glm53.tt.decode.model import vocab_sharded_argmax

        ctx, d, t = self.ctx, self.hidden, step.tokens
        mem = verify_mem(ctx, d, t)
        # embeddings: each chip's shares of the T rows, tiled into the stream's layout, then summed over the stage
        parts = ttnn.concat([self._embed_partial(tok, vocab_offset) for tok in toks], dim=2)  # [1, 1, T, D] RM
        e = ttnn.tilize(parts, tile=ttnn.Tile([t, 32]), memory_config=mem)
        e = ctx_all_reduce(ctx, e)
        en = row_norm(e, self.enorm, self.eps)  # [1, 1, T, D] RM DRAM
        hn = row_norm(h, self.hnorm, self.eps)
        eh = ctx.local_slice(ttnn.concat([en, hn], dim=3, memory_config=DRAM), dim=3)  # [1, 1, T, 2D / tp] RM
        xp = ttnn.matmul(ttnn.to_layout(eh, TL), self.eh_proj, compute_kernel_config=ctx.hifi2, memory_config=DRAM)
        x = ttnn.tilize(ttnn.to_layout(xp, RM), tile=ttnn.Tile([t, 32]), memory_config=mem)
        x = ctx_all_reduce(ctx, x)  # the MTP layer's residual stream
        x, pending = self.layer.forward_verify(x, None, step)
        hm = row_norm(x, self.head_norm, self.eps, residual=pending)  # [1, 1, T, D] RM DRAM
        lg = ttnn.matmul(ttnn.to_layout(hm, TL), lm_head, compute_kernel_config=ctx.hifi2, memory_config=DRAM)
        v = lm_head.shape[-1]
        return [
            vocab_sharded_argmax(ctx, ttnn.slice(lg, (0, 0, r, 0), (1, 1, r + 1, v)), vocab_offset) for r in range(t)
        ]


def ctx_all_reduce(ctx: TPContext, x: ttnn.Tensor) -> ttnn.Tensor:
    """All-reduce of a WIDTH_SHARDED L1 row block, in its own layout."""
    if ctx.tp == 1:
        return x
    return ttnn.experimental.deepseek.width_sharded_all_reduce(
        x, cluster_axis=ctx.axis, num_links=1, topology=ttnn.Topology.Linear
    )
