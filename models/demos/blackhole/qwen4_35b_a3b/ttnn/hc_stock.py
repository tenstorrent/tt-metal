# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Hyper-connection read/write on a REPLICATED residual, stock ttnn ops only (B2-HCDENSE part A, passes P0/P1).

Adapted from main qwen38_flash_next/ttnn/gr.py ``read_rows(flat_views=True)`` / ``write_rows`` minus both TP4 collectives
(rms stats all_gather, partial all_gather+fast_reduce): the residual ``[1,4,32,2048]`` is whole on the chip, so the plain
``rms_norm`` replaces pre/post-all-gather, and the down|inject matmul sees the full K=8192. Weight layout (flat K/N index =
branch*2048 + hidden, as reference.py ``unflatten``):  norm_scale=(1+w)/4 fp32 [1,1,1,8192];  down_inject [8192, 288]
(256 rank | 4 inject | 28 zero);  up [288, 8192] (rows 256.. zero, so the inject/pad columns of silu(partial) are inert).
"""
from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import (
    BRANCHES,
    EPS,
    FLAT,
    FLAT_SHAPE,
    HIDDEN,
    INJECT_COLS,
    PARTIAL_WIDTH,
    RANK,
    RESIDUAL_SHAPE,
    ROWS,
)

# Provenance: main's DRAM-sharded decode matmul helper (qwen38_flash_next/ttnn/decode_matmul.py), loaded in place from this checkout
# (never edited here; file-loaded so the heavy qwen38_flash_next package __init__ is not imported).
_DM = str(Path(__file__).resolve().parents[2] / "qwen38_flash_next" / "ttnn" / "decode_matmul.py")
if "decode_matmul" in sys.modules:
    dm = sys.modules["decode_matmul"]
else:
    _spec = importlib.util.spec_from_file_location("decode_matmul", _DM)
    dm = importlib.util.module_from_spec(_spec)
    sys.modules["decode_matmul"] = dm
    _spec.loader.exec_module(dm)

DTYPES = {"bf16": ttnn.bfloat16, "bf8": ttnn.bfloat8_b, "bf4": ttnn.bfloat4_b}


@dataclass(frozen=True)
class HCOpts:
    """One pass of the chain: every field is a P1 knob; the defaults are P0 (= main's gr.py read_rows minus the CCLs)."""

    wdtype: str = "bf16"  # down_inject / up weight dtype (main keeps the GR mixers bf16)
    down_nc: int = 32  # L1 storage cores of the K=8192 activation (8 K tiles each)
    up_nc: int = 3  # K=288 -> 3 cores x 3 tiles
    readers: int = 1  # 1 = single-reader DRAM-sharded program; 2/3 = multi-core pipeline with that many readers/bank
    down_out_fp32: bool = True  # P0 keeps main's fp32 partial then typecast; P1: write bf16 straight from the packer
    mid_l1: bool = False  # P1: interleaved intermediates in L1 instead of DRAM
    skip_to_dram: bool = False  # P1: feed the L1-sharded matmul outputs straight to the next op
    inject: bool = True  # False = final mixer (no inject column: N=256 = one tile per bank)
    gamma_bf16: bool = (
        False  # P1: (1+w)/4 resident in bf16 instead of fp32 (faster broadcast multiply, 2^-9 rounding of gamma)
    )
    kbatch: bool = False  # P1: K=8192 split over the 8 DRAM banks (batched DRAM-sharded matmul, weight [1,8,1024,n]), sum the partials
    kb_ibw: int = 8  # K tiles per block of the kbatch program (1024/32 = 32 tiles per bank)
    kb_bf16_part: bool = False  # kbatch partials in bf16 (reduce emits bf16 directly, no typecast)
    norm_sharded: bool = (
        False  # P1: residual R block-sharded over an 8x4 L1 grid ([32,256] shards), sharded rms_norm (+1 s2i op)
    )


def _ckc(device, fidelity):
    return ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=fidelity, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
    )


def prepare_host_weights(norm_w, down_w, up_w, inject_w=None) -> dict[str, torch.Tensor]:
    """Checkpoint-layout tensors (norm [8192], down [256,8192], up [8192,256], inject [4,8192]) -> device layouts."""
    n = PARTIAL_WIDTH if inject_w is not None else RANK
    di = torch.zeros(FLAT, n, dtype=torch.float32)
    di[:, :RANK] = down_w.float().t()
    if inject_w is not None:
        di[:, RANK : RANK + INJECT_COLS] = inject_w.float().t()
    up = torch.zeros(n, FLAT, dtype=torch.float32)
    up[:RANK] = up_w.float().t()
    return {
        "norm_scale": ((1.0 + norm_w.float()) / BRANCHES).reshape(1, 1, 1, FLAT).contiguous(),
        "down_inject": di.reshape(1, 1, FLAT, n),
        "up": up.reshape(1, 1, n, FLAT),
    }


def prepare_from(w) -> dict[str, torch.Tensor]:
    """tt/gr.py GatedResidualWeights (checkpoint layout) -> device layouts."""
    return prepare_host_weights(w.norm, w.down, w.up, w.inject)


def host_chain(host_w, residual_rows: torch.Tensor):
    """Torch emulation of exactly the device layout (CPU S0 check of prepare_host_weights): -> (block [32,2048], inject [32,4])."""
    unit = residual_rows.float()  # [4, 32, 2048]
    unit = unit * torch.rsqrt(unit.square().mean(-1, keepdim=True) + EPS)
    flat = unit.permute(1, 0, 2).reshape(ROWS, FLAT)  # [32, (branch,hidden)]
    nws = flat * host_w["norm_scale"].reshape(1, FLAT)
    p = nws @ host_w["down_inject"].reshape(FLAT, -1)
    lr = torch.nn.functional.silu(p)
    gate = torch.sigmoid(lr @ host_w["up"].reshape(-1, FLAT))
    block = (gate * nws).reshape(ROWS, BRANCHES, HIDDEN).sum(1)
    inj = 2 * torch.sigmoid(p[:, RANK : RANK + INJECT_COLS]) if p.shape[1] > RANK else None
    return block, inj


class HCStock:
    """Resident weights + read/write chain for one HC instance on one chip (device = 1x1 mesh)."""

    def __init__(self, device, host_w: dict[str, torch.Tensor], opts: HCOpts = HCOpts()):
        self.dev, self.o = device, opts
        wdt = DTYPES[opts.wdtype]
        self.fid = getattr(ttnn.MathFidelity, dm.dense_math_fidelity_name(wdt))
        self.ckc_w = _ckc(device, self.fid)  # matmul fidelity follows the weight format (HiFi4/HiFi2/LoFi)
        self.ckc = _ckc(device, ttnn.MathFidelity.HiFi4)  # norm / reduce: fp32 accumulate
        n = PARTIAL_WIDTH if opts.inject else RANK
        self.n = n
        rep = dict(device=device, layout=ttnn.TILE_LAYOUT)
        self.norm_scale = ttnn.from_torch(
            host_w["norm_scale"],
            dtype=ttnn.bfloat16 if opts.gamma_bf16 else ttnn.float32,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            **rep,
        )
        banks = dm._dram_bank_count(device)
        if opts.kbatch:
            kb = FLAT // banks
            workers = device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.RISCV_0_default)
            wgrid = ttnn.CoreRangeSet(
                [ttnn.CoreRange(ttnn.CoreCoord(c.x, c.y), ttnn.CoreCoord(c.x, c.y)) for c in workers]
            )
            dgrid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(banks - 1, 0))})

            def hs(grid, bt, shape):
                return ttnn.MemoryConfig(
                    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                    bt,
                    ttnn.ShardSpec(grid, shape, ttnn.ShardOrientation.ROW_MAJOR),
                )

            self.kb_act_mc = hs(wgrid, ttnn.BufferType.L1, (ROWS, kb))
            self.kb_out_mc = hs(wgrid, ttnn.BufferType.L1, (ROWS, n))
            self.kb_view = (1, banks, ROWS, kb)
            self.pc_kb = ttnn.MatmulMultiCoreReuseMultiCastBatchedDRAMShardedProgramConfig(
                in0_block_w=opts.kb_ibw, per_core_M=1, per_core_N=n // 32, fused_activation=None
            )
            self.norm_scale_b = ttnn.experimental.view(self.norm_scale, (1, banks, 1, kb))
            self.down = ttnn.from_torch(
                host_w["down_inject"].reshape(1, banks, kb, n),
                dtype=wdt,
                memory_config=hs(dgrid, ttnn.BufferType.DRAM, (kb, n)),
                **rep,
            )
            self.down_act_mc = self.kb_act_mc
            pc_d = None
        else:
            self.down = ttnn.from_torch(
                host_w["down_inject"],
                dtype=wdt,
                memory_config=dm.dram_sharded_weight_memory_config(device, FLAT, n),
                **rep,
            )
        self.up = ttnn.from_torch(
            host_w["up"], dtype=wdt, memory_config=dm.dram_sharded_weight_memory_config(device, n, FLAT), **rep
        )
        if not opts.kbatch:
            self.down_act_mc, pc_d = dm.dram_sharded_matmul_configs(device, FLAT, n, num_cores=opts.down_nc)
        self.up_act_mc, pc_u = dm.dram_sharded_matmul_configs(device, n, FLAT, num_cores=opts.up_nc)
        self.pc_d, self.pc_u = (None if pc_d is None else self._pipe(pc_d)), self._pipe(pc_u)
        self.mid = ttnn.L1_MEMORY_CONFIG if opts.mid_l1 else ttnn.DRAM_MEMORY_CONFIG
        self.r_mc = self.mid  # where the residual lives between sub-blocks (read input, write output)
        if opts.norm_sharded:
            shard = (ROWS, HIDDEN // 8)  # branches stack on the grid rows: [4*32, 2048] over 8 (x) by 4 (y) cores
            self.r_mc = ttnn.create_sharded_memory_config(
                shard,
                ttnn.CoreGrid(x=8, y=BRANCHES),
                ttnn.ShardStrategy.BLOCK,
                ttnn.ShardOrientation.ROW_MAJOR,
                use_height_and_width_as_shard_shape=True,
            )
            self.norm_pc = ttnn.LayerNormShardedMultiCoreProgramConfig(
                compute_with_storage_grid_size=(8, BRANCHES),
                subblock_w=2,
                block_h=1,
                block_w=shard[1] // 32,
                inplace=False,
            )
        # bytes: logical weight tiles vs what the bank shards stream (N padded to whole tiles per bank)
        tb = {"bf16": 2048, "bf8": 1088, "bf4": 576}[opts.wdtype]
        self.bytes_logical = (FLAT // 32) * (n // 32) * tb + (n // 32) * (FLAT // 32) * tb
        down_streamed = (
            (FLAT // 32) * (n // 32) * tb if opts.kbatch else (FLAT // 32) * dm.bank_tiles(device, FLAT, n) * banks * tb
        )
        self.bytes_streamed = down_streamed + (n // 32) * dm.bank_tiles(device, n, FLAT) * banks * tb

    def _pipe(self, pc):
        if self.o.readers == 1:
            return pc
        return ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
            in0_block_w=pc.in0_block_w,
            per_core_M=1,
            per_core_N=pc.per_core_N,
            fused_activation=None,
            num_workers_per_dram_bank=self.o.readers,
            use_multicore_pipeline=True,
        )

    def read(self, R, upto: int | None = None):
        """R [1,4,32,2048] bf16 TILE -> (block [1,1,32,2048], injection [1,1,32,4] | None). ``upto`` stops after that stage
        (prefix timing: returns whatever the stage produced, deallocation of the rest is the caller's job)."""
        o, mid = self.o, self.mid
        if o.norm_sharded:
            unit_s = ttnn.rms_norm(  # 1 (+ s2i): 18.7 us interleaved (4 tile rows = 4 cores) -> 5.9 us on 32 cores
                R, epsilon=EPS, memory_config=self.r_mc, program_config=self.norm_pc, compute_kernel_config=self.ckc
            )
            unit = ttnn.sharded_to_interleaved(unit_s, mid)
            ttnn.deallocate(unit_s)
        else:
            unit = ttnn.rms_norm(R, epsilon=EPS, memory_config=mid, compute_kernel_config=self.ckc)  # 1
        if upto == 1:
            return unit, None
        if o.kbatch:  # [1,4,32,2048] -> [1,8,32,1024]: same tile pages (one tile row), batch s = K slice s
            nws = ttnn.multiply(  # 2
                ttnn.experimental.view(unit, self.kb_view),
                self.norm_scale_b,
                dtype=ttnn.bfloat16,
                memory_config=self.kb_act_mc,
            )
        else:
            unit_flat = ttnn.experimental.view(unit, FLAT_SHAPE)
            nws = ttnn.multiply(unit_flat, self.norm_scale, dtype=ttnn.bfloat16, memory_config=self.down_act_mc)  # 2
        ttnn.deallocate(unit)
        if upto == 2:
            return nws, None
        part_fp32 = o.down_out_fp32 and not (o.kbatch and o.kb_bf16_part)
        if o.kbatch:
            p = ttnn.linear(  # 3: batched DRAM-sharded, one K slice per bank
                nws,
                self.down,
                memory_config=self.kb_out_mc,
                program_config=self.pc_kb,
                dtype=ttnn.float32 if part_fp32 else ttnn.bfloat16,
                compute_kernel_config=self.ckc_w,
            )
        else:
            p = ttnn.linear(  # 3
                nws,
                self.down,
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                program_config=self.pc_d,
                dtype=ttnn.float32 if o.down_out_fp32 else ttnn.bfloat16,
                compute_kernel_config=self.ckc_w,
            )
        if upto == 3:
            return p, nws
        if o.kbatch:  # 4: partials to interleaved, sum the 8 K slices (2 ops)
            pi = ttnn.sharded_to_interleaved(p, mid)
            ttnn.deallocate(p)
            p = ttnn.experimental.fast_reduce_nc(
                pi, dims=[1], output=None, compute_kernel_config=self.ckc, memory_config=mid
            )
            ttnn.deallocate(pi)
        elif not o.skip_to_dram:
            p2 = ttnn.to_memory_config(p, mid)  # 4
            ttnn.deallocate(p)
            p = p2
        if upto == 4:
            return p, nws
        p_bf = ttnn.typecast(p, ttnn.bfloat16, memory_config=mid) if part_fp32 else p  # 5
        if part_fp32:
            ttnn.deallocate(p)
        if upto == 5:
            return p_bf, nws
        injection = None
        if o.inject:
            inj_rows = ttnn.slice(p_bf, (0, 0, 0, RANK), (1, 1, ROWS, RANK + INJECT_COLS), memory_config=mid)  # 6
            injection = ttnn.multiply(  # 7: 2*sigmoid (SIGMOID param 4.0 = vector mode RC, as main gr.py)
                inj_rows,
                2.0,
                input_tensor_a_activations=[ttnn.UnaryWithParam(ttnn.UnaryOpType.SIGMOID, 4.0, 0.0)],
                memory_config=mid,
            )
            ttnn.deallocate(inj_rows)
        if upto == 7:
            return p_bf, (nws, injection)
        lr = ttnn.silu(p_bf, memory_config=self.up_act_mc)  # 8
        ttnn.deallocate(p_bf)
        if upto == 8:
            return lr, (nws, injection)
        up_ws = ttnn.linear(  # 9
            lr,
            self.up,
            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            program_config=self.pc_u,
            compute_kernel_config=self.ckc_w,
        )
        ttnn.deallocate(lr)
        if upto == 9:
            return up_ws, (nws, injection)
        if not o.skip_to_dram:
            up2 = ttnn.to_memory_config(up_ws, mid)  # 10
            ttnn.deallocate(up_ws)
            up_ws = up2
        if upto == 10:
            return up_ws, (nws, injection)
        gate = ttnn.sigmoid(up_ws, memory_config=mid)  # 11
        ttnn.deallocate(up_ws)
        if upto == 11:
            return gate, (nws, injection)
        if o.kbatch:
            gated = ttnn.multiply(nws, ttnn.experimental.view(gate, self.kb_view), memory_config=mid)  # 12
        else:
            gated = ttnn.multiply(nws, gate, memory_config=mid)  # 12
        ttnn.deallocate(gate)
        ttnn.deallocate(nws)
        if upto == 12:
            return gated, (None, injection)
        gated4 = ttnn.experimental.view(gated, RESIDUAL_SHAPE)
        block = ttnn.experimental.fast_reduce_nc(
            gated4, dims=[1], output=None, compute_kernel_config=self.ckc, memory_config=mid
        )  # 13
        ttnn.deallocate(gated)
        return block, injection

    def write(self, block, injection, R, upto: int | None = None):
        """R'[b] = R[b] + injection[b] * block: permute, multiply (broadcast), add (3 ops)."""
        mid = self.mid
        coef = ttnn.permute(injection, (0, 3, 2, 1), memory_config=mid)  # [1,4,32,1]
        if upto == 1:
            return coef
        upd = ttnn.multiply(block, coef, memory_config=mid)
        ttnn.deallocate(coef)
        if upto == 2:
            return upd
        out = ttnn.add(R, upd, memory_config=self.r_mc)
        ttnn.deallocate(upd)
        return out

    def deallocate(self):
        for t in (self.norm_scale, self.down, self.up):
            ttnn.deallocate(t)


READ_STAGES = {
    1: "rms_norm",
    2: "gamma multiply -> act shard",
    3: "down|inject linear",
    4: "to_memory_config(partial)",
    5: "typecast bf16 (kbatch: after s2i + 8-slice sum)",
    7: "inject slice+2*sigmoid (2 ops)",
    8: "silu -> up act shard",
    9: "up linear",
    10: "to_memory_config(up)",
    11: "sigmoid",
    12: "gate multiply",
    13: "fast_reduce_nc (branch mean)",
}
