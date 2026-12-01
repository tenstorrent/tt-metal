# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 TP SwiGLU on a pipeline stage -- the dense MLP of layers 0-2 and the MoE's shared expert -- and its decode step.

gate / up column parallel, down row parallel; every forward returns the chip's partial sum or its all-reduce. This class
owns the weights (plus the ``matmul_decode`` wrapper the decode step runs gate_up through);
:class:`~models.experimental.glm53.tt.prefill.mlp.GLM53PrefillMLP` adds the multi-token path on the same weights.
"""

from __future__ import annotations

import torch

import ttnn
from models.experimental.glm53.tt.common import MatmulDecode, TPContext, WeightLoader, decode_mm
from models.experimental.glm53.tt.mlp import swiglu_clamped


def _gate_up_tp(gate, up, tp):
    """[out, in] gate / up -> [in, tp * (2 * out / tp)] with each chip's [gate_c | up_c] adjacent."""
    g, u = gate.t().chunk(tp, 1), up.t().chunk(tp, 1)
    return torch.cat([torch.cat([g[i], u[i]], 1) for i in range(tp)], 1)


class GLM53MLP:
    """SwiGLU with gate / up column parallel and down row parallel (clamped only when ``limit`` is finite: GLM-5.3 has
    none). ``decode_forward`` all-reduces the chip's partial sum; ``decode_partial`` leaves it to the caller (the MoE
    sums it with the routed experts first). ``weights_in_l1`` keeps the decode gate_up weight resident in L1 rather
    than copying it there from DRAM on every step."""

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
        self.gate_up_mm = MatmulDecode(ctx, self.gate_up, resident=weights_in_l1)

    def decode_partial(self, x: ttnn.Tensor) -> ttnn.Tensor:
        gu = self.gate_up_mm(x)
        act = swiglu_clamped(gu, self.inter, self.limit)
        return decode_mm(self.ctx, act, self.down)

    def decode_forward(self, x, valid=None):
        return self.ctx.all_reduce(self.decode_partial(x))

    def decode_verify(self, x, n: int):
        return self.decode_forward(x)  # every row computed: rows 0 .. n - 1 the tokens'
