# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""C3: hyper-connection read / write for M tokens (prefill: M = T/4 per chip under SP4), stock ttnn ops only.

``HCStock`` (decode) is wired to exactly one tile row (32 users): its flat view ``[1,4,32,2048] -> [1,1,32,8192]`` only
exists for 32 rows.  For M tokens the same maths runs per branch on ``[1,4,M,2048]`` tensors:

    unit  = rms_norm(R)                          per branch
    nws   = unit * norm_scale[b]                 norm_scale = (1 + w) / 4, a [1,4,1,2048] row broadcast over the tokens
    p     = sum_b nws[b] @ down_inject[b]        batched [4, M, 2048] x [4, 2048, 288], fp32 accumulate, fast_reduce_nc over b
    inj   = 2 * sigmoid(p[:, 256:260])           the 4 write coefficients
    gate  = sigmoid(silu(p) @ up[b])             silu(p) repeated over the 4 branches, [4, M, 288] x [4, 288, 2048]
    block = sum_b gate[b] * nws[b]               fast_reduce_nc over b
    write: R'[b] = R[b] + inj[b] * block         permute, multiply (broadcast), add

The weights are the SAME host tensors as the decode chain (``hc_stock.prepare_from``): the flat K / N index of
``down_inject`` / ``up`` is ``branch * 2048 + hidden``, so the per-branch slices are plain reshapes (no data duplicated).
"""

from __future__ import annotations

import os

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import (
    BRANCHES,
    EPS,
    HIDDEN,
    INJECT_COLS,
    PARTIAL_WIDTH,
    RANK,
)

DTYPES = {"bf16": ttnn.bfloat16, "bf8": ttnn.bfloat8_b}


class HCPrefill:
    """Resident per-branch weights of one HC instance (``inject=False`` = the final mixer: N = 256, no write)."""

    def __init__(self, mesh, host_w: dict[str, torch.Tensor], *, wdtype: str = "bf16", inject: bool = True):
        self.mesh, self.inject = mesh, inject
        n = PARTIAL_WIDTH if inject else RANK
        self.n = n
        rep = dict(device=mesh, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        wdt = DTYPES[wdtype]
        self.norm_scale = ttnn.from_torch(
            host_w["norm_scale"].reshape(1, BRANCHES, 1, HIDDEN).contiguous(), dtype=ttnn.float32, **rep
        )
        self.down = ttnn.from_torch(
            host_w["down_inject"].reshape(1, BRANCHES, HIDDEN, n).contiguous(), dtype=wdt, **rep
        )
        up = host_w["up"].reshape(n, BRANCHES, HIDDEN).permute(1, 0, 2).reshape(1, BRANCHES, n, HIDDEN).contiguous()
        self.up = ttnn.from_torch(up, dtype=wdt, **rep)
        fid = ttnn.MathFidelity.HiFi4 if wdtype == "bf16" else ttnn.MathFidelity.HiFi2
        mk = lambda f: ttnn.init_device_compute_kernel_config(  # noqa: E731
            mesh.arch(), math_fidelity=f, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
        )
        self.ckc_w, self.ckc = mk(fid), mk(ttnn.MathFidelity.HiFi4)
        self.dram = ttnn.DRAM_MEMORY_CONFIG
        # K1-HC: QWEN4_HC_FUSED_PREFILL=1 swaps read / write for the fused programs (ttnn/fused/hc_prefill); default = this stock chain
        self.fused = None
        if inject and os.environ.get("QWEN4_HC_FUSED_PREFILL", "0") == "1":
            from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.hc_prefill import HCPrefillFused

            self.fused = HCPrefillFused(self, host_w)

    def read(self, R):
        """R [1,4,M,2048] bf16 TILE -> (block [1,1,M,2048] bf16, injection [1,1,M,4] bf16 | None)."""
        if self.fused is not None:
            return self.fused.read(R)
        dram = self.dram
        unit = ttnn.rms_norm(R, epsilon=EPS, memory_config=dram, compute_kernel_config=self.ckc)
        nws = ttnn.multiply(unit, self.norm_scale, dtype=ttnn.bfloat16, memory_config=dram)
        ttnn.deallocate(unit)
        p4 = ttnn.matmul(
            nws, self.down, dtype=ttnn.float32, memory_config=dram, compute_kernel_config=self.ckc_w
        )  # [1,4,M,n]
        p = ttnn.experimental.fast_reduce_nc(
            p4, dims=[1], output=None, compute_kernel_config=self.ckc, memory_config=dram
        )
        ttnn.deallocate(p4)
        p_bf = ttnn.typecast(p, ttnn.bfloat16, memory_config=dram)
        ttnn.deallocate(p)
        m = int(p_bf.shape[2])
        injection = None
        if self.inject:
            inj_rows = ttnn.slice(p_bf, (0, 0, 0, RANK), (1, 1, m, RANK + INJECT_COLS), memory_config=dram)
            injection = ttnn.multiply(  # 2*sigmoid (SIGMOID param 4.0 = vector mode RC, as HCStock)
                inj_rows,
                2.0,
                input_tensor_a_activations=[ttnn.UnaryWithParam(ttnn.UnaryOpType.SIGMOID, 4.0, 0.0)],
                memory_config=dram,
            )
            ttnn.deallocate(inj_rows)
        lr = ttnn.silu(p_bf, memory_config=dram)  # cols >= 256 hit zero rows of `up`: inert
        ttnn.deallocate(p_bf)
        lr4 = ttnn.repeat(lr, ttnn.Shape((1, BRANCHES, 1, 1)), memory_config=dram)
        ttnn.deallocate(lr)
        g = ttnn.matmul(
            lr4, self.up, dtype=ttnn.bfloat16, memory_config=dram, compute_kernel_config=self.ckc_w
        )  # [1,4,M,2048]
        ttnn.deallocate(lr4)
        gate = ttnn.sigmoid(g, memory_config=dram)
        ttnn.deallocate(g)
        gated = ttnn.multiply(nws, gate, memory_config=dram)
        ttnn.deallocate(gate)
        ttnn.deallocate(nws)
        block = ttnn.experimental.fast_reduce_nc(
            gated, dims=[1], output=None, compute_kernel_config=self.ckc, memory_config=dram
        )
        ttnn.deallocate(gated)
        return block, injection

    def write(self, block, injection, R):
        """R'[b] = R[b] + injection[b] * block (block [1,1,M,2048], injection [1,1,M,4], R [1,4,M,2048])."""
        if self.fused is not None:
            return self.fused.write(block, injection, R)
        coef = ttnn.permute(injection, (0, 3, 2, 1), memory_config=self.dram)  # [1,4,M,1]
        upd = ttnn.multiply(block, coef, memory_config=self.dram)
        ttnn.deallocate(coef)
        out = ttnn.add(R, upd, memory_config=self.dram)
        ttnn.deallocate(upd)
        return out

    def deallocate(self):
        if self.fused is not None:
            self.fused.deallocate()
        for t in (self.norm_scale, self.down, self.up):
            ttnn.deallocate(t)


def reference(host_w: dict[str, torch.Tensor], R: torch.Tensor, block_out: torch.Tensor | None = None):
    """Torch oracle of the same maths in fp32 on ``R`` [4, M, 2048] (= ``hc_stock.host_chain`` for any M).  Returns
    (block [M,2048], injection [M,4] | None, R' [4,M,2048] | None when ``block_out`` [M,2048] is None)."""
    unit = R.float()
    unit = unit * torch.rsqrt(unit.square().mean(-1, keepdim=True) + EPS)
    flat = unit.permute(1, 0, 2).reshape(R.shape[1], -1)  # [M, (branch, hidden)]
    nws = flat * host_w["norm_scale"].reshape(1, -1)
    p = nws @ host_w["down_inject"].reshape(flat.shape[1], -1)
    gate = torch.sigmoid(torch.nn.functional.silu(p) @ host_w["up"].reshape(p.shape[1], -1))
    block = (gate * nws).reshape(-1, BRANCHES, HIDDEN).sum(1)
    inj = 2 * torch.sigmoid(p[:, RANK : RANK + INJECT_COLS]) if p.shape[1] > RANK else None
    out = (
        None if block_out is None or inj is None else R.float() + inj.t().unsqueeze(-1) * block_out.float().unsqueeze(0)
    )
    return block, inj, out
