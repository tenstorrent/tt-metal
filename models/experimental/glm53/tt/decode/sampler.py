# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Sampling on device, inside the last stage's decode trace: temperature, top-k, top-p and the draw.

The draft head needs the chosen token in the same step, so the choice cannot wait for the host. Its randomness can come
from there: the host writes one Gumbel number per candidate (``tt/sampling.gumbel_noise``, a function of the request's
seed and the token's position) and the parameters before each step, and the token is the argmax of ``logit / temperature
+ noise`` over the kept candidates -- an exact draw from their softmax. So one trace serves every request's parameters,
and a request's tokens do not depend on what else runs or on how the drafts fell.

The candidates are each chip's ``MAX_TOP_K`` largest logits. ``tt/sampling.noise_sample_reference`` is this on the host.
"""

from __future__ import annotations

import torch

import ttnn
from models.experimental.glm53.tt.common import DRAM, RM, TL, TPContext
from models.experimental.glm53.tt.sampling import MAX_TOP_K, SamplingParams, step_noise, warp_values

TOPK_WIDTHS = [1 << n for n in range(13, 16)]  # what ttnn.topk spreads over the cores: powers of two in 8192 .. 32768
DROPPED = -1.0e30


class CandidateSampler:
    """Draws the tokens of ``rows`` logits rows, vocab-sharded over the stage (``vocab_local`` columns a chip)."""

    def __init__(self, ctx: TPContext, vocab_local: int, vocab_offset: ttnn.Tensor, rows: int):
        self.ctx, self.vocab_local, self.vocab_offset, self.rows = ctx, vocab_local, vocab_offset, rows
        self.n = n = ctx.tp * MAX_TOP_K
        self.width = next((w for w in TOPK_WIDTHS if w >= vocab_local), vocab_local)
        fp32 = lambda v: ctx.upload(v.float(), ttnn.float32, TL)
        self.noise = fp32(torch.zeros(1, rows, n, 1))  # written by the host before each step
        self.values = fp32(torch.zeros(1, 3, 1, 1))  # likewise: 1 / temperature, top_k, top_p
        self.iota = fp32(torch.arange(n).reshape(1, 1, 1, n))
        # [i, j] = 1 where candidate j comes before i: among equal logits the earlier one ranks higher
        self.before = ctx.upload(torch.ones(n, n).tril(-1).reshape(1, 1, n, n))

    def write(self, params: SamplingParams, position: int) -> None:
        """The next step's parameters and noise; row r draws the token at ``position + r``."""
        noise = step_noise(params.seed, position, self.rows, self.n)
        for v, dst in ((noise.reshape(1, self.rows, self.n, 1), self.noise), (warp_values(params), self.values)):
            host = ttnn.from_torch(
                v.reshape(tuple(dst.shape)), dtype=ttnn.float32, layout=TL, mesh_mapper=self.ctx.replicate()
            )
            ttnn.copy_host_to_device_tensor(host, dst)

    def candidates(self, lg: ttnn.Tensor) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """``lg`` [1, 1, T, V / tp] bf16 TILE -> every chip's top ``MAX_TOP_K``: ``(logits, token ids)``, fp32 TILE
        [1, 1, T, n] each, replicated."""
        ctx, t = self.ctx, self.rows
        if self.width > self.vocab_local:
            lg = ttnn.pad(lg, [(0, 0), (0, 0), (0, 0), (0, self.width - self.vocab_local)], float("-inf"))
        val, idx = ttnn.topk(lg, k=MAX_TOP_K, dim=3, largest=True, sorted=True, memory_config=DRAM)
        ids = ttnn.add(ttnn.typecast(idx, ttnn.float32), self.vocab_offset)  # exact below 2^24
        val = ttnn.typecast(val, ttnn.float32)
        if ctx.tp == 1:
            return val, ids
        both = ttnn.all_gather(
            ttnn.concat([val, ids], dim=1),
            dim=3,
            cluster_axis=ctx.axis,
            topology=ttnn.Topology.Linear,
            memory_config=DRAM,
        )
        part = lambda c: ttnn.slice(both, (0, c, 0, 0), (1, c + 1, t, self.n))
        return part(0), part(1)

    def __call__(self, lg: ttnn.Tensor) -> list[ttnn.Tensor]:
        """``lg`` [1, 1, T, V / tp] TILE -> each row's token, [1, 1, 1, 1] int32 RM, replicated."""
        t, n, ckc = self.rows, self.n, self.ctx.hifi4
        val, ids = self.candidates(lg)
        # a batch of T: candidates as the columns of `row` and the rows of `col`
        batch = lambda v: ttnn.to_layout(ttnn.reshape(ttnn.to_layout(v, RM), (1, t, 1, n)), TL)
        row, ids = ttnn.typecast(batch(val), ttnn.bfloat16), batch(ids)  # bf16: the logits' own precision
        col = ttnn.transpose(row, 2, 3)
        value = lambda i: ttnn.slice(self.values, (0, i, 0, 0), (1, i + 1, 1, 1))

        # above[i, j] = 1 where candidate j ranks above i, so no sort: its row sums are the ranks, and its product with
        # the probabilities the mass above each candidate
        above = ttnn.add(ttnn.gt(row, col), ttnn.multiply(ttnn.eq(row, col), self.before))  # [1, T, n, n]
        rank = ttnn.typecast(ttnn.sum(above, dim=3, keepdim=True), ttnn.float32)
        top = ttnn.typecast(ttnn.max(row, dim=3, keepdim=True), ttnn.float32)
        x = ttnn.multiply(ttnn.subtract(ttnn.typecast(col, ttnn.float32), top), value(0))  # logit / temperature, <= 0
        in_k = ttnn.lt(rank, value(1))
        p = ttnn.multiply(ttnn.exp(x), in_k)
        mass = ttnn.matmul(above, p, compute_kernel_config=ckc, dtype=ttnn.float32, memory_config=DRAM)
        total = ttnn.sum(p, dim=2, keepdim=True, compute_kernel_config=ckc)
        keep = ttnn.logical_and(in_k, ttnn.lt(mass, ttnn.multiply(total, value(2))))  # always the first

        score = ttnn.where(keep, ttnn.add(x, self.noise), DROPPED)
        score = ttnn.to_layout(ttnn.transpose(score, 2, 3), RM, memory_config=DRAM)  # [1, T, 1, n]
        best = ttnn.argmax(score, dim=3, keepdim=True)  # [1, T, 1, 1] uint32
        hot = ttnn.eq(self.iota, ttnn.typecast(ttnn.to_layout(best, TL), ttnn.float32))
        tok = ttnn.sum(ttnn.multiply(hot, ids), dim=3, keepdim=True, compute_kernel_config=ckc)  # the one id
        tok = ttnn.to_layout(ttnn.typecast(tok, ttnn.int32), RM)
        return [ttnn.slice(tok, (0, r, 0, 0), (1, r + 1, 1, 1)) for r in range(t)]
