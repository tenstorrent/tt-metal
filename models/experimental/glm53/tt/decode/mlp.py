# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 TP SwiGLU on a pipeline stage -- the dense MLP of layers 0-2 and the MoE's shared expert -- and its decode step.

gate / up column parallel, down row parallel; every forward returns the chip's partial sum or its all-reduce. This class
owns the weights (plus DRAM-sharded copies the decode step streams, :class:`~..common.DecodeLinear`);
:class:`~models.experimental.glm53.tt.prefill.mlp.GLM53PrefillMLP` adds the multi-token path on the same weights.
"""

from __future__ import annotations

import math

import torch

import ttnn
from models.experimental.glm53.tt.common import DecodeLinear, MatmulDecodeDram, TPContext, WeightLoader, swiglu_columns
from models.experimental.glm53.tt.mlp import swiglu_clamped


def _gate_up_tp(gate, up, tp):
    """[out, in] gate / up -> [in, tp * (2 * out / tp)] with each chip's [gate_c | up_c] adjacent."""
    g, u = gate.t().chunk(tp, 1), up.t().chunk(tp, 1)
    return torch.cat([torch.cat([g[i], u[i]], 1) for i in range(tp)], 1)


class GLM53MLP:
    """SwiGLU with gate / up column parallel and down row parallel (clamped only when ``limit`` is finite: GLM-5.3 has
    none). ``decode_forward`` all-reduces the chip's partial sum; ``decode_partial`` leaves it to the caller (the MoE
    sums it with the routed experts first). ``weights_in_l1`` is accepted for compatibility and ignored."""

    def __init__(
        self,
        ctx: TPContext,
        src,
        prefix: str,
        load: WeightLoader,
        limit: float,
        name: str,
        weights_in_l1: bool = False,
    ):
        self.ctx = ctx
        self.limit = limit
        tp = ctx.tp
        self.gate_up = load(
            f"{name}.gate_up",
            lambda: _gate_up_tp(src[f"{prefix}.gate_proj.weight"], src[f"{prefix}.up_proj.weight"], tp),
            dtype=ttnn.bfloat8_b,
            shard_dim=-1,
        )
        self.down = load(
            f"{name}.down", lambda: src[f"{prefix}.down_proj.weight"].t(), dtype=ttnn.bfloat8_b, shard_dim=0
        )
        self.inter = self.gate_up.shape[-1] // 2
        # decode: DRAM-sharded copies made once (the prefill subclass keeps using the interleaved weights)
        self.gate_up_mm = DecodeLinear(ctx, self.gate_up)
        self.down_mm = DecodeLinear(ctx, self.down)
        self._src, self._prefix, self._load, self._name = src, prefix, load, name
        self._rows_mm = None

    def _rows(self):
        """The verify step's two matmuls, made on first use: gate / up with SwiGLU fused into the matmul (each weight
        core's slab ``[gate_j | up_j]``, see :func:`~..common.swiglu_columns`), then down reading that output where it
        is (its activation cores = gate / up's weight cores)."""
        if self._rows_mm is None:
            ctx, tp, src, prefix = self.ctx, self.ctx.tp, self._src, self._prefix
            assert self.limit is None or not math.isfinite(self.limit), "the fused SwiGLU has no clamp"
            cores = MatmulDecodeDram.swiglu_cores(ctx, self.inter)

            def build():
                g, u = src[f"{prefix}.gate_proj.weight"].t().chunk(tp, 1), src[f"{prefix}.up_proj.weight"].t().chunk(
                    tp, 1
                )
                return torch.cat([swiglu_columns(g[c], u[c], cores) for c in range(tp)], 1)

            w = self._load(f"{self._name}.gate_up_swiglu{cores}", build, dtype=ttnn.bfloat8_b, shard_dim=-1)
            k_tiles = w.shape[-2] // 32
            gu = MatmulDecodeDram(ctx, w, a_cores=k_tiles if k_tiles <= 64 else 64, swiglu=True)
            ttnn.deallocate(w)
            dn = MatmulDecodeDram(ctx, self.down, a_cores=cores)
            assert dn.a_grid == gu.b_grid, "down reads gate / up's output in place"
            self._rows_mm = (gu, dn)
        return self._rows_mm

    def rows_a_mem(self, t: int) -> ttnn.MemoryConfig:
        """The layout :meth:`decode_rows` reads x in (its producer, the norm, writes it there)."""
        return self._rows()[0].a_mem(t)

    def decode_rows(self, x: ttnn.Tensor) -> ttnn.Tensor:
        """The MTP verify step's dense MLP on T token rows: x [1, 1, T, D] in [T, 32] tiles as :meth:`rows_a_mem` ->
        this chip's partial sum [1, 1, T, D] WIDTH_SHARDED on down's weight cores (the caller all-reduces it). Two ops:
        the SwiGLU is fused into gate / up. No clamp: GLM-5.3's dense MLP has none."""
        gu, dn = self._rows()
        h = gu(x)
        out = dn(h)
        ttnn.deallocate(h)
        return out

    def decode_partial(self, x: ttnn.Tensor) -> ttnn.Tensor:
        gu = self.gate_up_mm(x)
        act = swiglu_clamped(gu, self.inter, self.limit)
        return self.down_mm(act)

    def decode_forward(self, x, valid=None):
        return self.ctx.all_reduce(self.decode_partial(x))

    def decode_verify(self, x, n: int):
        return self.decode_forward(x)  # every row computed: rows 0 .. n - 1 the tokens'
