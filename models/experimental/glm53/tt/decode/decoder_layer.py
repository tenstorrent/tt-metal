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
from models.experimental.glm53.tt.common import (
    DRAM,
    TL,
    TPContext,
    WeightLoader,
    row_all_reduce,
    row_norm,
    row_tile_mem,
    to_row,
)
from models.experimental.glm53.tt.decode.attention import (
    VERIFY_TOKENS,
    DecodeStep,
    GLM53MLADecode,
    IndexerState,
    VerifyStep,
)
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
        verify: "bool | int" = False,  # True: VERIFY_TOKENS rows a verify step; an int: that many
        moe_service=None,  # a persistent_moe.MoEService: this layer's MoE runs on it if it serves the layer
        slots: int = 1,  # conversations the caches hold, max_seq rows each (attention.CacheSlots)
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
        # [1, 1, 1, D] bf16 TILE gains, as sharded_rmsnorm reads them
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
            verify=verify,
            slots=slots,
        )
        self.is_moe = cfg.is_moe(layer_idx)
        if self.is_moe and moe_service is not None and moe_service.serves(layer_idx):
            from models.experimental.glm53.tt.decode.persistent_moe import ServedMoE

            tokens = VERIFY_TOKENS if verify is True else int(verify) or 1
            assert moe_service.rows == tokens, f"{tokens}-token steps on a server of {moe_service.rows}-row blocks"
            self.mlp = ServedMoE(moe_service, moe_service.requester_of(ctx.device), layer_idx)
        elif self.is_moe:
            self.mlp = GLM53MoE(ctx, cfg, src, load)
        else:
            self.mlp = GLM53MLP(ctx, src, "mlp", load, cfg.swiglu_limit, "mlp")

    def forward_row(
        self, x: ttnn.Tensor, pending: Optional[ttnn.Tensor], step: DecodeStep
    ) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """The decode step on the residual row (DeepSeek V4.1's layout, :func:`~..common.row_mem`).

        ``x`` is the residual row; ``pending`` the previous sublayer's all-reduced output not yet added to it (None at
        the start). Each norm is ``sharded_rmsnorm`` with that output as its fused residual add (``x += pending`` in
        place), so the stream never leaves L1 and never pads to 32 rows. Returns ``(x, pending)``: this layer's MLP
        output is still pending -- the next layer's input norm (or ``flush`` / the final norm) adds it."""
        ctx, d = self.ctx, x.shape[-1]
        a_mem = self.attn.input_mem()  # the split qkv matmul's activation spec: the norm writes TILE there
        if a_mem is not None:
            a = row_norm(x, self.input_norm, self.eps, residual=pending, memory_config=a_mem, layout=TL)
        else:
            a = row_norm(x, self.input_norm, self.eps, residual=pending)  # RM row, DRAM: qkv_decode's input
        r1 = row_all_reduce(ctx, self.attn.forward(a, step, reduce=False))
        if getattr(self.mlp, "served", False):  # the MoE server: its response is the whole MoE output, no all-reduce
            m = row_norm(x, self.post_norm, self.eps, residual=r1)  # ROW_MAJOR DRAM, one page: the request row
            return x, to_row(ctx, self.mlp.decode_row(m))
        if self.is_moe and getattr(self.mlp, "single_op", False):
            m = row_norm(x, self.post_norm, self.eps, residual=r1)  # ROW_MAJOR DRAM: the single MoE op's input
            return x, row_all_reduce(ctx, self.mlp.decode_row(m))
        if self.is_moe:
            m = row_norm(x, self.post_norm, self.eps, residual=r1, layout=TL)  # TILE DRAM, the MoE's input
        else:  # the DRAM-sharded gate_up's activation spec, in place
            m = row_norm(x, self.post_norm, self.eps, residual=r1, memory_config=row_tile_mem(ctx, d), layout=TL)
        return x, row_all_reduce(ctx, self.mlp.decode_partial(m))

    def forward_verify(
        self, x: ttnn.Tensor, pending: Optional[ttnn.Tensor], step: VerifyStep
    ) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """``forward_row`` for an MTP verify step's T token rows: ``x`` the residual stream [1, 1, T, D] in [T, 32]
        tiles (:func:`~..common.verify_mem`), ``pending`` as there. Every op writes the layout its consumer reads:

        * input norm (``x += pending``) -> TILE DRAM, qkv_decode's x;
        * attention verify -> all-reduced in ``x``'s layout (o_proj's weight cores), the post norm's fused residual;
        * post norm -> the dense MLP's gate / up activation cores, or TILE DRAM for the MoE;
        * MLP / MoE -> this chip's partial in ``x``'s layout -> all-reduce, left pending. On the MoE server: the post
          norm writes ``x``'s layout, the block request as it is, and the response is the whole output in it."""
        ctx, t = self.ctx, step.tokens
        a = row_norm(x, self.input_norm, self.eps, residual=pending, layout=TL)
        r1 = self.attn.forward_verify(a, step)
        ttnn.deallocate(a)
        if getattr(self.mlp, "served", False):
            m = row_norm(x, self.post_norm, self.eps, residual=r1, memory_config=x.memory_config(), layout=TL)
            ttnn.deallocate(r1)
            out = self.mlp.decode_rows(m)
            ttnn.deallocate(m)
            return x, out
        if self.is_moe:
            m = row_norm(x, self.post_norm, self.eps, residual=r1, layout=TL)
            part = self.mlp.decode_rows(m, x.memory_config())
        else:
            m = row_norm(x, self.post_norm, self.eps, residual=r1, memory_config=self.mlp.rows_a_mem(t), layout=TL)
            part = self.mlp.decode_rows(m)
        ttnn.deallocate(m)
        ttnn.deallocate(r1)
        if ctx.tp == 1:
            return x, part
        out = ttnn.experimental.deepseek.width_sharded_all_reduce(
            part, cluster_axis=ctx.axis, num_links=1, topology=ttnn.Topology.Linear
        )
        ttnn.deallocate(part)
        return x, out

    def forward(self, x: ttnn.Tensor, step: DecodeStep) -> ttnn.Tensor:
        """x [1, 1, 32, D] TILE (row 0 the token) -> the layer's output, same layout (``forward_row`` on its row)."""
        xr = to_row(self.ctx, x)
        xr, pending = self.forward_row(xr, None, step)
        flush(xr, pending, self.input_norm, self.eps)
        out = ttnn.to_layout(ttnn.to_memory_config(xr, DRAM), TL, memory_config=DRAM)
        return out


def flush(x: ttnn.Tensor, pending: Optional[ttnn.Tensor], gamma: ttnn.Tensor, eps: float) -> None:
    """``x += pending`` in place (a fused-residual ``sharded_rmsnorm`` whose norm is discarded)."""
    if pending is not None:
        ttnn.deallocate(row_norm(x, gamma, eps, residual=pending))
