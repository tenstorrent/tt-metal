# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3-Flash's MTP layer (layer 45, ``num_nextn_predict_layers`` 1) on the last pipeline stage: the drafter of
MTP self-speculative decode (``spec_decode.py``), after the Blackhole port's ``ttnn/mtp.py``.

A plain decoder layer (no mHC: DSA attention and MoE with pre-norm residuals) on

    x = eh_proj(cat(enorm(embed(t[i + 1])), hnorm(h[i])))

``h[i]`` the main model's final normed hidden state at position ``i`` (what the LM head reads); its output goes
through ``shared_head.norm`` and the main model's LM head and predicts ``t[i + 2]``. ``eh_proj`` [8192 -> 4096] is
split by its output features over the stage's chips and all-gathered, the embedding by its hidden dim (as the
Blackhole port places both). The attention keeps its own DSA cache at the positions the main model's tokens take:
the prompt's rows are written during prefill (``prefill_chunk``; the MoE is left out there, only the cache is kept).
"""

from __future__ import annotations

import ttnn

from .common import (
    RM,
    ChunkInfo,
    TPContext,
    WeightLoader,
    decode_mm,
    decode_rms_norm,
    norm_gamma_rm,
    to_tile,
)
from .ffn import MoEEP
from .mla import MLAPrefill, MLAState


class MTPLayer:
    def __init__(self, ctx: TPContext, cfg, source, cache_dir=None):
        self.ctx = ctx
        self.idx = cfg.num_hidden_layers  # 45
        self.eps = cfg.rms_norm_eps
        self.hidden = cfg.hidden_size
        src = source.layer(self.idx)
        load = WeightLoader(ctx, cache_dir, f"L{self.idx}")
        rm = lambda k: load(f"{k}.rm", lambda: norm_gamma_rm(src[f"{k}.weight"]), dtype=ttnn.bfloat16, layout=RM)
        tile = lambda k: load(k, lambda: src[f"{k}.weight"].float().reshape(1, 1, 1, -1))
        self.enorm_rm, self.hnorm_rm = rm("enorm"), rm("hnorm")
        self.input_norm_rm, self.post_norm_rm = rm("input_layernorm"), rm("post_attention_layernorm")
        self.head_norm_rm = rm("shared_head.norm")
        self.enorm, self.hnorm, self.input_norm = tile("enorm"), tile("hnorm"), tile("input_layernorm")
        self.eh_proj = load("eh_proj", lambda: src["eh_proj.weight"].t(), dtype=ttnn.bfloat16, shard_dim=-1)
        self.attn = MLAPrefill(ctx, cfg, src, load)
        self.mlp = MoEEP(ctx, cfg, src, load)
        src.release()
        self.embed_tp = WeightLoader(ctx, cache_dir, "mtp")(
            "embed_tp", source.embedding, dtype=ttnn.bfloat16, layout=RM, shard_dim=-1
        )  # [V, D / tp] a chip
        self._zrows = {n: ctx.zeros_rm(32 - n, self.hidden) for n in (1, 2, 3)}  # made here: never inside a trace

    def new_state(self) -> MLAState:
        return MLAState()

    # ---------------------------------------------------------------------------------------------------------
    def _embed(self, ids: ttnn.Tensor) -> ttnn.Tensor:
        """uint32 RM [1, n] -> bf16 RM [1, 1, n, D] (the hidden-split table, all-gathered)."""
        n = ids.shape[-1]
        e = ttnn.embedding(ids, self.embed_tp, layout=RM, dtype=ttnn.bfloat16)  # [1, n, D / tp]
        e = ttnn.reshape(e, (1, 1, n, e.shape[-1]))
        return ttnn.all_gather(e, dim=3, cluster_axis=1, topology=ttnn.Topology.Linear)

    def _project(self, cat: ttnn.Tensor, decode: bool) -> ttnn.Tensor:
        ctx = self.ctx
        if decode:
            q = decode_mm(ctx, cat, self.eh_proj, ckc=ctx.hifi4)
        else:
            q = ttnn.matmul(
                cat,
                self.eh_proj,
                dtype=ttnn.bfloat16,
                compute_kernel_config=ctx.hifi4,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        return ttnn.all_gather(q, dim=3, cluster_axis=1, topology=ttnn.Topology.Linear)

    def decode_verify(self, ids: ttnn.Tensor, h: ttnn.Tensor, cache, info) -> ttnn.Tensor:
        """ids uint32 RM [1, n] (t[i + 1] of each row), h bf16 TILE [1, 1, 32, D] (rows 0 .. n - 1: h[i]) at the
        rows' positions ``info`` holds -> the head's input bf16 TILE [1, 1, 32, D] (rows 0 .. n - 1)."""
        ctx, eps = self.ctx, self.eps
        n = ids.shape[-1]
        e = self._embed(ids)  # RM [1, 1, n, D]
        e = to_tile(ttnn.concat([e, self._zrows[n]], dim=2), ttnn.bfloat16)
        cat = ttnn.concat(
            [decode_rms_norm(ctx, e, self.enorm_rm, eps), decode_rms_norm(ctx, h, self.hnorm_rm, eps)], dim=-1
        )
        x = self._project(cat, decode=True)  # [1, 1, 32, D]
        a = self.attn.decode_verify(decode_rms_norm(ctx, x, self.input_norm_rm, eps), cache, info)
        x = ttnn.add(x, a)
        m = self.mlp.decode_verify(decode_rms_norm(ctx, x, self.post_norm_rm, eps), n)
        y = ttnn.add(x, m)
        return decode_rms_norm(ctx, y, self.head_norm_rm, eps)

    def prefill_chunk(self, h: ttnn.Tensor, next_ids: ttnn.Tensor, state: MLAState, info: ChunkInfo) -> MLAState:
        """A prefill chunk's cache rows: h bf16 TILE [1, 1, T, D] the main model's final normed hidden states,
        next_ids uint32 RM [1, T] the token after each row; the first ``info.n_valid`` rows are written."""
        ctx = self.ctx
        hk = ctx.hifi4
        e = to_tile(self._embed(next_ids), ttnn.bfloat16)
        e = ttnn.rms_norm(e, weight=self.enorm, epsilon=self.eps, compute_kernel_config=hk)
        hn = ttnn.rms_norm(h, weight=self.hnorm, epsilon=self.eps, compute_kernel_config=hk)
        x = self._project(ttnn.concat([e, hn], dim=-1), decode=False)
        x = ttnn.rms_norm(x, weight=self.input_norm, epsilon=self.eps, compute_kernel_config=hk)
        a, state = self.attn.forward(x, state, info)
        ttnn.deallocate(a)
        return state
