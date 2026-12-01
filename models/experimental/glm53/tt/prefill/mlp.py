# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 TP SwiGLU, prefill: the multi-token counterpart of :class:`~..decode.mlp.GLM53MLP`, on its weights."""

from __future__ import annotations

import ttnn
from models.experimental.glm53.tt.common import DRAM
from models.experimental.glm53.tt.decode.mlp import GLM53MLP
from models.experimental.glm53.tt.mlp import swiglu_clamped


class GLM53PrefillMLP(GLM53MLP):
    """``forward`` returns the all-reduced output for a [1, 1, T, D] chunk; ``partial`` the chip's partial sum."""

    def partial(self, x: ttnn.Tensor) -> ttnn.Tensor:
        ctx = self.ctx
        gu = ttnn.matmul(x, self.gate_up, dtype=ttnn.bfloat16, compute_kernel_config=ctx.hifi2, memory_config=DRAM)
        act = swiglu_clamped(gu, self.inter, self.limit)
        ttnn.deallocate(gu)
        y = ttnn.matmul(act, self.down, dtype=ttnn.bfloat16, compute_kernel_config=ctx.hifi2, memory_config=DRAM)
        ttnn.deallocate(act)
        return y

    def forward(self, x, valid=None):
        return self.ctx.all_reduce(self.partial(x))
