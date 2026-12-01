# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 MoE, prefill: the multi-token counterpart of :class:`~..decode.moe.GLM53MoE`, on its weights.

The routed experts run through ``fused_experts_prefill`` on the decode op's weight layout by default
(``GLM_PP_FUSED_EXPERTS=0``: grouped ``sparse_matmul`` blocks over the expert-sliced copy), the shared expert through
:class:`~.mlp.GLM53PrefillMLP`. Padding rows (``valid`` 0) route nowhere.
"""

from __future__ import annotations

import ttnn
from models.experimental.glm53.tt.common import DRAM, RM
from models.experimental.glm53.tt.decode.moe import GLM53MoE
from models.experimental.glm53.tt.mlp import swiglu_clamped
from models.experimental.glm53.tt.moe import _sparse_matmul_config
from models.experimental.glm53.tt.prefill.mlp import GLM53PrefillMLP

EXPERT_BLOCK = 256  # tokens per grouped sparse_matmul (bounds the [E_local, block, D] intermediates)
PREFILL_K_BLOCK = 4  # K tiles per block of the prefill expert matmuls (8 tile rows of tokens)
FUSED_PREFILL_TOKENS = 1024  # fused_experts_prefill's per-call token cap


class GLM53PrefillMoE(GLM53MoE):
    """``forward`` runs a [1, 1, T, D] chunk (``valid`` [1, 1, T, 1] masks padding rows) and returns the all-reduced
    output. Inherits the decode step, so a layer that prefills and then decodes holds one copy of the weights."""

    mlp_class = GLM53PrefillMLP

    def route(self, x: ttnn.Tensor, valid=None, decode: bool = False) -> ttnn.Tensor:
        """x [1, 1, T, D] bf16 -> routing weights [1, 1, T, E] fp32 (0 = not selected). Rows where ``valid``
        ([1, 1, T, 1]) is 0 route nowhere, so padding rows activate no experts."""
        scores, choice = self._route_scores(x, decode)
        top_vals, top_idx = ttnn.topk(choice, k=self.top_k, dim=-1, largest=True, sorted=True)
        ttnn.deallocate(top_idx)
        t = x.shape[-2]
        kth = ttnn.slice(top_vals, (0, 0, 0, self.top_k - 1), (1, 1, t, self.top_k))
        w = ttnn.multiply(scores, ttnn.ge(choice, kth))
        w = ttnn.multiply(ttnn.div(w, ttnn.add(ttnn.sum(w, dim=-1, keepdim=True), 1e-20)), self.scaling)
        if valid is not None:
            w = ttnn.multiply(w, valid)
        return ttnn.slice(w, (0, 0, 0, 0), (1, 1, t, self.E))

    def _routed_block(self, x: ttnn.Tensor, w: ttnn.Tensor) -> ttnn.Tensor:
        """x [1, 1, C, D] bf16, w [1, 1, C, E] fp32 -> partial [1, 1, C, D] bf16 (this chip's slice of every expert).
        Each expert chosen by any of the C rows computes all C rows (the others carry weight 0), so its weight slice
        is read once a block instead of once per 32-row group."""
        ctx = self.ctx
        c = x.shape[-2]
        e = self.E_local
        w_bf = ttnn.typecast(w, ttnn.bfloat16)
        expert_mask = ttnn.to_layout(ttnn.max(w_bf, dim=2, keepdim=True), RM)  # [1, 1, 1, E]
        gu = ttnn.sparse_matmul(
            x,
            self.gate_up,
            sparsity=expert_mask,
            nnz=None,
            memory_config=DRAM,
            output_tile=ttnn.Tile([32, 32]),
            program_config=_sparse_matmul_config(c, 2 * self.inter, self.grid, in0_block_w=PREFILL_K_BLOCK),
            compute_kernel_config=ctx.hifi2,
            dtype=ttnn.bfloat16,
        )
        gu = ttnn.reshape(gu, (1, e, c, 2 * self.inter))
        act = swiglu_clamped(gu, self.inter, self.limit)  # [1, E, C, I / tp]; unchosen experts' rows are zero
        ttnn.deallocate(gu)
        act = ttnn.multiply(act, ttnn.permute(w, (0, 3, 2, 1)), dtype=ttnn.bfloat16)  # routing weights, per row
        # down summed over the experts inside one matmul's accumulation: [C, E I / tp] @ [E I / tp, D]
        # [1, E, C, s] -> [1, 1, C, E s] as two tile transposes around a free reshape (a direct permute + reshape
        # re-tilizes the whole tensor)
        act = ttnn.reshape(ttnn.transpose(act, -2, -1), (1, 1, e * self.inter, c))
        act = ttnn.transpose(act, -2, -1)
        out = ttnn.matmul(act, self.down_flat, dtype=ttnn.bfloat16, compute_kernel_config=ctx.hifi2, memory_config=DRAM)
        ttnn.deallocate(act)
        return out

    def forward(self, x: ttnn.Tensor, valid=None) -> ttnn.Tensor:
        if self.fused is not None:
            return self._prefill_fused(x, valid)
        t = x.shape[-2]
        w = self.route(x, valid)
        parts = []
        for s0 in range(0, t, EXPERT_BLOCK):
            s1 = min(t, s0 + EXPERT_BLOCK)
            xs = x if (s0, s1) == (0, t) else ttnn.slice(x, (0, 0, s0, 0), (1, 1, s1, self.hidden))
            ws = w if (s0, s1) == (0, t) else ttnn.slice(w, (0, 0, s0, 0), (1, 1, s1, self.E_local))
            parts.append(self._routed_block(xs, ws))
        routed = parts[0] if len(parts) == 1 else ttnn.concat(parts, dim=2)
        y = ttnn.add(routed, self.shared.partial(x))
        return self.ctx.all_reduce(y)

    def _prefill_fused(self, x: ttnn.Tensor, valid=None) -> ttnn.Tensor:
        """Prefill through ``fused_experts_prefill`` on the decode op's weight layout: the top 8 of the biased scores
        (``ttnn.topk`` in fp32, so the ~7 .. 15 correction bias costs no resolution), weighted on device by the
        unbiased scores (normalized, x2.5). Padding rows (``valid`` 0) get expert id E, which the op skips."""
        ctx, E, D = self.ctx, self.E, self.hidden
        t = x.shape[-2]
        scores, choice = self._route_scores(x, decode=False)  # fp32 [1, 1, T, 320]
        _, ids = ttnn.topk(choice, k=self.top_k, dim=-1, largest=True, sorted=True)  # [1, 1, T, k]
        ttnn.deallocate(choice)
        if valid is not None:
            ids = ttnn.typecast(ids, ttnn.float32)
            ids = ttnn.add(ttnn.multiply(ids, valid), ttnn.multiply(ttnn.rsub(valid, 1.0), float(E)))
        if ids.dtype != ttnn.uint16:
            ids = ttnn.typecast(ids, ttnn.uint16)
        weights = ttnn.typecast(ttnn.slice(scores, (0, 0, 0, 0), (1, 1, t, E)), ttnn.bfloat16)
        ttnn.deallocate(scores)
        x_rm = ttnn.to_layout(x, RM, memory_config=DRAM)
        parts = []
        for s0 in range(0, t, FUSED_PREFILL_TOKENS):
            s1 = min(t, s0 + FUSED_PREFILL_TOKENS)
            cut = lambda a, w: a if (s0, s1) == (0, t) else ttnn.slice(a, (0, 0, s0, 0), (1, 1, s1, w))
            parts.append(
                ttnn.experimental.deepseek_prefill.fused_experts_prefill(
                    cut(x_rm, D),
                    cut(weights, E),
                    self.fused.gate_up,
                    self.fused.down,
                    self.inter,
                    self.limit,
                    self.top_k,
                    self.scaling,
                    1e-20,
                    memory_config=DRAM,
                    routing_indices=cut(ids, self.top_k),
                )
            )
        ttnn.deallocate(x_rm)
        routed = parts[0] if len(parts) == 1 else ttnn.concat(parts, dim=2)
        y = ttnn.add(routed, self.shared.partial(x))
        return ctx.all_reduce(y)
