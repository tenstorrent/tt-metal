# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Embedding head: chunk-span mean pooling, contextual projection and int8 tanh quantization
(HF `PplxContextualModel._pool` + the quantization in `encode` / `encode_images`), all on device.

HF semantics (modeling_pplx_contextual.py), hidden = last_hidden_state.float():
  query     pooled = masked mean over every valid token (prefix included)  -> project
  document  pooled = mean over each chunk's token span [start, end)        -> project
  image     project every token first, then the span mean per row band     (no second projection);
            the projection has no bias, so the mean of projections is the projection of the mean: we pool first
  encode    vectors = round(tanh(projected) * 127).clamp(-128, 127); optional L2 normalize
A query is pooled as one span [0, n) per row, so all three tasks use the same span pooling.

Device contract (packed rows: row b*S_pad + t is token t of sequence b, see text_model.py)
  pool(hidden [1, 1, B*S_pad, H] fp32, PoolPlan) -> [1, B, C_pad, H] fp32 span means
      span sums = sum_k mask_k @ hidden_k over token blocks k (mask 0/1 bfloat16, exact), with hidden
      split into two bfloat16 parts (hi + lo, ~16 mantissa bits) because the matmul truncates fp32
      operands to ~10 bits; then x inv_len (fp32 elementwise, 0 for empty spans like HF's
      clamp_min(1) division of a zero sum).
  project(x [..., M, H] fp32) -> [..., M, D] fp32: x @ W^T with W in 3 bfloat16 parts and x split in
      3 parts (the 6 leading products, ~fp32 operands), fp32 accumulation; HF keeps W fp32.
  quantize(x) -> round(tanh(x) * 127) clamped to [-128, 127] (fp32 integer values).
  normalize(x) -> x / max(||x||_2, 1e-12) (F.normalize); the squared norm is summed from 2 bfloat16
      parts of x*x (hi + lo, exact for the integer squares of int8 vectors).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

import ttnn
from models.common.lazy_weight import LazyWeight
from models.common.lightweightmodule import LightweightModule
from models.demos.pplx_embed_v2_context.tt.config import TILE, round_up
from models.demos.pplx_embed_v2_context.tt.vision.linear import add_into, split_bf16
from models.demos.pplx_embed_v2_context.tt.weights import linear_weight

PROJ_PARTS = 3  # bfloat16 parts of the projection weight and of its fp32 input (HEAD_FAST=False)
POOL_PARTS = 2  # bfloat16 parts of the hidden state entering the span-sum matmul (HEAD_FAST=False)
# HEAD_FAST : one matmul with the fp32 operands as they are (pool: bf16 0/1 mask x fp32
# hidden; project: fp32 x @ fp32 W), HiFi4 fp32 acc, instead of the bf16-split products.
# Head timing (real weight, random hidden): 32x2048 head 9.83 -> 2.01 ms, 8x512 1.75 -> 0.80 ms;
# vs torch fp32 proj cos min 0.9999999 -> 0.9999997, int8 cos min 0.9999898 -> 0.9999637.
import os  # noqa: E402

HEAD_FAST = os.environ.get("PPLX_HEAD_FAST", "1") == "1"  #: env A/B switch


def _ckc() -> ttnn.WormholeComputeKernelConfig:
    return ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
    )


@dataclass
class PoolPlan:
    """Device-side pooling inputs for one call (built on host by `build_pool_plan`)."""

    batch: int
    num_chunks: int  # C (max chunks per row)
    c_pad: int  # C rounded up to TILE
    s_pad: int
    blocks: tuple[tuple[int, int], ...]  # token blocks (start, length) within a row
    masks: tuple[ttnn.Tensor, ...]  # per block: bfloat16 [1, B, C_pad, length] TILE, 1 on span tokens
    inv_len: ttnn.Tensor  # float32 [1, B, C_pad, 1] TILE: 1 / span length (0 for empty / padding spans)
    joint: bool = False  # one mask [1, 1, B * C_pad, B * S_pad] over all packed rows (`EmbeddingHead._pool_joint`)

    def deallocate(self) -> None:
        for t in (*self.masks, self.inv_len):
            ttnn.deallocate(t)


def build_pool_plan(device, spans: torch.Tensor, s_pad: int, token_block: int | None, joint: bool = False) -> PoolPlan:
    """spans: int [B, C, 2] token spans [start, end) per chunk (HF chunk_token_spans; a query row is
    one span [0, n)); unused / empty spans have end <= start. token_block: tokens per pooling matmul
    (a multiple of 32; None = the whole row). joint: one matmul over the whole batch if it fits the grid."""
    batch, num_chunks, _ = spans.shape
    c_pad = round_up(max(num_chunks, 1), TILE)
    starts, ends = spans[..., 0].long(), spans[..., 1].long()
    if int(ends.max()) > s_pad or int(starts.min()) < 0:
        raise ValueError("chunk span outside the sequence")
    lengths = (ends - starts).clamp_min(0)
    block = s_pad if token_block is None else min(token_block, s_pad)
    blocks = tuple((a, min(block, s_pad - a)) for a in range(0, s_pad, block))
    pos = torch.arange(s_pad)
    full = (pos[None, None, :] >= starts[..., None]) & (pos[None, None, :] < ends[..., None])  # [B, C, S_pad]
    masks = []
    joint = joint and len(blocks) == 1 and batch * c_pad // TILE <= device.compute_with_storage_grid_size().y
    if joint:
        m = torch.zeros(1, 1, batch * c_pad, batch * s_pad, dtype=torch.bfloat16)
        for b in range(batch):
            m[0, 0, b * c_pad : b * c_pad + num_chunks, b * s_pad : (b + 1) * s_pad] = full[b].to(torch.bfloat16)
        masks.append(ttnn.from_torch(m, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device))
    for a, n in () if joint else blocks:
        m = torch.zeros(1, batch, c_pad, n, dtype=torch.bfloat16)
        m[0, :, :num_chunks] = full[:, :, a : a + n].to(torch.bfloat16)
        masks.append(ttnn.from_torch(m, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device))
    inv = torch.zeros(1, batch, c_pad, 1, dtype=torch.float32)
    inv[0, :, :num_chunks, 0] = torch.where(lengths > 0, 1.0 / lengths.clamp_min(1).float(), torch.zeros(()))
    inv_dev = ttnn.from_torch(inv, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    return PoolPlan(batch, num_chunks, c_pad, s_pad, blocks, tuple(masks), inv_dev, joint)


def _pool_program_config(mask: ttnn.Tensor, part: ttnn.Tensor):
    """Batched span-sum matmul [1, B, C_pad, n] x [1, B, n, W] with one output row
    block (all W) per core when B * C_pad / 32 fits the grid; None (ttnn default) otherwise."""
    g = mask.device().compute_with_storage_grid_size()
    mt = math.prod(tuple(mask.padded_shape)[:-1]) // TILE
    kt, nt = mask.padded_shape[-1] // TILE, part.padded_shape[-1] // TILE
    if mt > g.x * g.y or nt > 32:
        return None
    kb = next(k for k in (4, 2, 1) if kt % k == 0)
    sw = next(w for w in (4, 2, 1) if nt % w == 0)
    return ttnn.MatmulMultiCoreReuseProgramConfig(
        compute_with_storage_grid_size=g,
        in0_block_w=kb,
        out_subblock_h=1,
        out_subblock_w=sw,
        per_core_M=1,
        per_core_N=nt,
    )


def _inner_block(kt: int) -> int:
    return next(k for k in range(min(kt, 16), 0, -1) if kt % k == 0)


def _one_row_config(grid, kt: int):
    """1D matmul of one tile row with `kt` inner tiles: one output column per core, the row is multicast."""
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=grid,
        in0_block_w=_inner_block(kt),
        out_subblock_h=1,
        out_subblock_w=1,
        per_core_M=1,
        per_core_N=1,
        fuse_batch=True,
        fused_activation=None,
        mcast_in0=True,
    )


@dataclass
class EmbeddingHeadConfig:
    weights: tuple[LazyWeight, ...]  # contextual_projection.weight [D, H] as PROJ_PARTS bf16 parts [1, 1, H, D]
    hidden_size: int
    embedding_dim: int


class EmbeddingHead(LightweightModule):
    def __init__(self, config: EmbeddingHeadConfig):
        super().__init__()
        self.config = config
        self.weights = None
        self.ckc = _ckc()

    @classmethod
    def from_weight(cls, weight: torch.Tensor, device, cache_dir=None) -> "EmbeddingHead":
        """weight: contextual_projection.weight [embedding_dim, hidden] (fp32, no bias)."""
        w = weight.float()
        if HEAD_FAST:
            part = linear_weight(w, device, ttnn.float32, cache_dir, "contextual_projection.fp32")
            return cls(EmbeddingHeadConfig((part,), hidden_size=w.shape[1], embedding_dim=w.shape[0]))
        parts, r = [], w
        for i in range(PROJ_PARTS):
            p = r.to(torch.bfloat16).float()
            parts.append(linear_weight(p, device, ttnn.bfloat16, cache_dir, f"contextual_projection.bf16x3.{i}"))
            r = r - p
        return cls(EmbeddingHeadConfig(tuple(parts), hidden_size=w.shape[1], embedding_dim=w.shape[0]))

    def load_device_weights(self) -> None:
        if self.weights is None:
            self.weights = [w.get_device_weight() for w in self.config.weights]

    # ---- projection ----------------------------------------------------------------------------
    def project(self, x: ttnn.Tensor, spread: bool = False) -> ttnn.Tensor:
        """fp32 x [..., M, H] -> x @ W^T [..., M, D] fp32 (input not freed). spread: a single tile row is computed with
        one output column per core instead of the default split."""
        self.load_device_weights()
        if HEAD_FAST:
            # one 2D matmul over all rows on the full grid instead of the batched
            # [1, B, M, H] matmul
            shape = tuple(x.shape)
            rows = math.prod(shape[:-1])
            g = x.device().compute_with_storage_grid_size()
            how = dict(core_grid=ttnn.CoreGrid(y=g.y, x=g.x))
            if spread and rows <= TILE and self.config.embedding_dim // TILE <= g.x * g.y:
                how = dict(program_config=_one_row_config(g, shape[-1] // TILE))
            y = ttnn.matmul(
                ttnn.reshape(x, (1, 1, rows, shape[-1])),
                self.weights[0],
                compute_kernel_config=self.ckc,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                dtype=ttnn.float32,
                **how,
            )
            return ttnn.reshape(y, (*shape[:-1], y.shape[-1]))
        xs = split_bf16(x, PROJ_PARTS)
        y = None
        for i, xp in enumerate(xs):
            for j, wp in enumerate(self.weights):
                if i + j >= PROJ_PARTS:
                    continue
                part = ttnn.matmul(
                    xp, wp, compute_kernel_config=self.ckc, memory_config=ttnn.DRAM_MEMORY_CONFIG, dtype=ttnn.float32
                )
                y = part if y is None else add_into(y, part)
        for xp in xs:
            ttnn.deallocate(xp)
        return y

    # ---- span pooling --------------------------------------------------------------------------
    def pool(self, hidden: ttnn.Tensor, plan: PoolPlan) -> ttnn.Tensor:
        """hidden [1, 1, B*S_pad, H'] fp32 -> span means [1, B, C_pad, H'] fp32 (input not freed)."""
        width = hidden.shape[-1]
        if plan.joint:
            return self._pool_joint(hidden, plan)
        h4 = ttnn.reshape(hidden, (1, plan.batch, plan.s_pad, width))
        acc = None
        for (a, n), mask in zip(plan.blocks, plan.masks):
            hk = h4 if n == plan.s_pad else ttnn.slice(h4, (0, 0, a, 0), (1, plan.batch, a + n, width))
            for part in [hk] if HEAD_FAST else split_bf16(hk, POOL_PARTS):
                s = ttnn.matmul(
                    mask,
                    part,
                    compute_kernel_config=self.ckc,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    dtype=ttnn.float32,
                    program_config=_pool_program_config(mask, part),
                )
                if part is not hk:
                    ttnn.deallocate(part)
                acc = s if acc is None else add_into(acc, s)
            if hk is not h4:
                ttnn.deallocate(hk)
        out = ttnn.multiply(acc, plan.inv_len, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(acc)
        return out

    def _pool_joint(self, hidden: ttnn.Tensor, plan: PoolPlan) -> ttnn.Tensor:
        """`pool` with the output columns spread over the grid. The mask is the second source of the matmul and its
        values 0 and 1 have no low mantissa bits, so HiFi2 computes what HiFi4 does."""
        mask, width = plan.masks[0], hidden.shape[-1]
        g = mask.device().compute_with_storage_grid_size()
        mt, kt, nt = mask.shape[-2] // TILE, mask.shape[-1] // TILE, width // TILE
        kb = _inner_block(kt)
        if mt == 1 and nt <= g.x * g.y:
            pc = _one_row_config(g, kt)
        elif mt == 1:
            pc = None
        else:
            pn = -(-nt // g.x)
            pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                compute_with_storage_grid_size=g,
                in0_block_w=kb,
                out_subblock_h=1,
                out_subblock_w=next(w for w in (4, 3, 2, 1) if pn % w == 0),
                per_core_M=1,
                per_core_N=pn,
                transpose_mcast=False,
                fused_activation=None,
            )
        s = ttnn.matmul(
            mask,
            ttnn.reshape(hidden, (1, 1, plan.batch * plan.s_pad, width)),
            program_config=pc,
            compute_kernel_config=ttnn.WormholeComputeKernelConfig(
                math_fidelity=ttnn.MathFidelity.HiFi2,
                math_approx_mode=False,
                fp32_dest_acc_en=True,
                packer_l1_acc=False,
            ),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            dtype=ttnn.float32,
        )
        out = ttnn.multiply(
            ttnn.reshape(s, (1, plan.batch, plan.c_pad, width)), plan.inv_len, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        ttnn.deallocate(s)
        return out

    # ---- quantization --------------------------------------------------------------------------
    @staticmethod
    def quantize(x: ttnn.Tensor) -> ttnn.Tensor:
        """round(tanh(x) * 127).clamp(-128, 127), fp32 (input not freed), as one op. |tanh| <= 1 keeps the product
        within [-127, 127], so the clamp never acts."""
        op, p = ttnn.UnaryOpType, ttnn.UnaryWithParam
        return ttnn.unary_chain(
            x, [p(op.TANH, 0.0), p(op.MUL_UNARY_SFPU, 127.0), p(op.ROUND, 0)], memory_config=ttnn.DRAM_MEMORY_CONFIG
        )

    @staticmethod
    def normalize(x: ttnn.Tensor, eps: float = 1e-12) -> ttnn.Tensor:
        """x / max(||x||_2, eps) along the last dim (input not freed)."""
        sq = ttnn.multiply(x, x, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        # hi + lo, each exactly representable in the reduction's ~10-bit operand format
        hi16 = ttnn.typecast(sq, ttnn.bfloat16)
        hi = ttnn.typecast(hi16, ttnn.float32)
        ttnn.deallocate(hi16)
        lo = ttnn.subtract(sq, hi, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(sq)
        total = None
        for part in (hi, lo):
            s = ttnn.sum(part, dim=-1, keepdim=True, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(part)
            total = s if total is None else add_into(total, s)
        norm = ttnn.sqrt(total, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(total)
        clamped = ttnn.clamp(norm, min=eps, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(norm)
        out = ttnn.divide(x, clamped, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(clamped)
        return out
