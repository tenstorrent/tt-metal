# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Greedy DFlash for 32 users at once (batch 32) on the batched gpt-oss-20b decode model (batched_decode.py, dense MoE).

A round, for every user u: the drafter proposes 7 tokens after the user's last token; the target checks the 8-row
block [last token, 7 drafts] of every user in one 256-row verify pass and keeps the drafts up to the first mismatch plus
its own next token. Every pass uses the same row order: row 32 i + u is row i of user u's block, at position
start_u + i, so a 32-row step i holds one row of each user (the batched decode's layout: one K/V cache write per step).

Passes (device tensors throughout; one trace per round, the acceptance on device):
  draft: the noise block [last token, mask x 7] through the drafter's 8 layers (256-row matmuls; per-head Q / K norms
      and RoPE for all 256 rows in one program; block attention: each user's 8 rows attend its whole block and cached
      history, not causal), its LM head on rows 32 .. 255, a per-device argmax;
  verify: the block [last token, 7 drafts] through the target: QKV over all 256 rows, Q / K RoPE and the BFP8 K / V
      cache writes in two programs, block attention (causal within the block; windowed on the sliding-window layers),
      o_proj, the residual add + RMSNorm (+ router logits) in one program per add, the grouped MoE on the routed
      (row, expert) pairs only (grouped_moe.py), the target's LM head, a per-device argmax; the residuals of target
      layers 1, 6, 11, 16, 21 kept for the drafter;
  context: those features of all 256 rows into the drafter's K/V cache at positions start_u + i (rows past the
      accepted ones are rewritten by the next round's block before they are read).
"""

import copy
import math
import os
import struct
import time

import torch
from loguru import logger

import ttnn

# (vllm_batched.py DFLASH_LANE_EARLY) cap each user's accepted drafts at its last allocated KV position
LANE_KCAP = os.environ.get("DFLASH_LANE_KCAP", os.environ.get("DFLASH_LANE_EARLY", "0")) == "1"
# the lane round's tail (input unpack, both argmax combines, draft -> verify glue, acceptance) as one-core programs
# (fused_decode/kernels/tail_fuse.cpp, _tail_* below); off: the op chains
TAIL_FUSE = os.environ.get("DFLASH_TAIL_FUSE", "0") == "1"
# DFLASH_SAMPLE: temperature / top-k / top-p verify draws on the lanes (_LaneSample; the tail fusion stays off)
SAMPLE = os.environ.get("DFLASH_SAMPLE", "0") == "1"
# DFLASH_SAMPLE_LEV (with DFLASH_SAMPLE): lane drafts sampled from the drafter's distribution and verified by Leviathan
# speculative sampling (accept min(1, p / q), else the residual): more accepted drafts than the one-hot rule at T > 0
# (DFLASH_SAMPLE_LEV_LANE: the lanes' Leviathan drafts on their own; default DFLASH_SAMPLE_LEV. The batch-1 / two-user
# merges follow DFLASH_SAMPLE_LEV, dflash/verify.py)
SAMPLE_LEV = SAMPLE and os.environ.get("DFLASH_SAMPLE_LEV_LANE", os.environ.get("DFLASH_SAMPLE_LEV", "0")) == "1"
# DFLASH_SAMPLE_RESTACK: the lane topk input built by one program (kernels/lane_restack_*) instead of typecast + slices
RESTACK = os.environ.get("DFLASH_SAMPLE_RESTACK", "0") == "1"
# DFLASH_SAMPLE_FOLD=F (2 / 4): the lane topk over the vocabulary folded F times by an elementwise maximum
# (kernels/lane_fold_*: y[j] = max_k x[j + k 65536 / F], topk(y) -> the top-32 positions, their F candidates fetched
# and the row's exact top 32 kept): F times less topk work, the same per-device lists
FOLD = int(os.environ.get("DFLASH_SAMPLE_FOLD", "0") or 0)
# DFLASH_SAMPLE_MERGE: the fold fetch writes values and columns into one [R, 2 K] tensor (one all-gather per list, not two)
MERGE = os.environ.get("DFLASH_SAMPLE_MERGE", "0") == "1"
# DFLASH_SAMPLE_ENCIN: the LEV verify reads d_tok / look itself (lane_sample.cpp ENC_IN) in place of a 7-op enc build
ENCIN = os.environ.get("DFLASH_SAMPLE_ENCIN", "0") == "1"
# DFLASH_SAMPLE_NOX16: the fold writes no BF16 copy of the logits; the fetch reads (BFP8: decodes) the logits as stored
NOX16 = os.environ.get("DFLASH_SAMPLE_NOX16", "0") == "1"
# DFLASH_SAMPLE_2RISC: the row-bound sampler kernels (lane_fold_fetch, lane_sample) on both data-movement RISCs of
# each core (unit u: core u // 2, RISCV_(u % 2), each with its own CB): twice the row parallelism
TWO_RISC = os.environ.get("DFLASH_SAMPLE_2RISC", "0") == "1"
# DFLASH_SAMPLE_SEG=S: the fold's y written segment-major [S R, H / S] (ttnn.topk is cheaper on taller, narrower
# rows); the fetch merges each row's S x 32 segment winners (lane_fold_fetch.cpp SEG)
SEG = int(os.environ.get("DFLASH_SAMPLE_SEG", "0") or 0)
# DFLASH_LANE_TREE (with DFLASH_SAMPLE_LEV, DFLASH_LANE_KCAP, not ENCIN): block-8 lanes verify an 8-row draft tree
# [t0, a, a2, a3, a3', a2', b, b2] (fused_decode/kernels/lane_tree.hpp) in place of the 7-draft chain for users whose
# drafter's depth-1 top weight is below DFLASH_LANE_TREE_GATE (default 0.95) of its kept mass; exact (recursive
# rejection over siblings drawn without replacement). _lane_tree_* below.
LANE_TREE = os.environ.get("DFLASH_LANE_TREE", "0") == "1"
LANE_TREE_GATE = float(os.environ.get("DFLASH_LANE_TREE_GATE", "0.95"))


def _risc_split(units, allc, mk_kernel, mk_cb):
    """Per-row units -> (kernels, cbs): one unit per core on RISCV_0 or, with DFLASH_SAMPLE_2RISC, unit u on core
    u // 2's RISCV_(u % 2) (NOC_(u % 2)). mk_kernel(cores, runtime_args, processor, noc, cb_index) -> KernelDescriptor;
    mk_cb(cores, cb_index) -> CBDescriptor."""
    if not TWO_RISC:
        core_list = allc[: len(units)]
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in core_list])
        ra = ttnn.RuntimeArgs()
        for c, un in zip(core_list, units):
            ra[c.x][c.y] = list(un)
        return [mk_kernel(cores, ra, ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_0, 0)], [mk_cb(cores, 0)]
    kernels, cbs = [], []
    for k, (proc, noc) in enumerate(((ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_0),
                                     (ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_1))):  # fmt: skip
        mine = units[k::2]
        if not mine:
            continue
        core_list = allc[: len(mine)]
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in core_list])
        ra = ttnn.RuntimeArgs()
        for c, un in zip(core_list, mine):
            ra[c.x][c.y] = list(un)
        kernels.append(mk_kernel(cores, ra, proc, noc, k))
        cbs.append(mk_cb(cores, k))
    return kernels, cbs


from models.demos.gpt_oss.tt.topo import ring_topology as _ring_topology
from models.tt_transformers.tt.load_checkpoints import reverse_permute, reverse_permute_1d

from ..weight_source import dense_rounded_tag
from . import devlook as _devlook
from .draft import draft_snapshot, load_draft_config

TILE = ttnn.TILE_SIZE
U32 = 32  # rows per attention step: one row per user


def _row_grid(rows):
    """(core rows, 32-row tiles per core) of a pass's row-tiled layouts: one row tile per core row up to 8 row tiles
    (256 rows), then 8 core rows of rows / 256 row tiles each (512 / 1024-row passes)."""
    rt = rows // TILE
    gy = min(rt, 8)
    assert rt % gy == 0, rows
    return gy, rt // gy


def _residual_mc(rows, hidden):
    """A pass's residual: block sharded on 10 x gy cores, [mpc 32 rows, hidden / 10] each (_row_grid)."""
    gy, mpc = _row_grid(rows)
    return ttnn.create_sharded_memory_config(
        (mpc * TILE, hidden // 10), ttnn.CoreGrid(x=10, y=gy), ttnn.ShardStrategy.BLOCK,
        ttnn.ShardOrientation.ROW_MAJOR, use_height_and_width_as_shard_shape=True,
    )  # fmt: skip


def _replicate(mesh, t, dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=True):
    return ttnn.from_torch(
        t, dtype=dtype, layout=layout, device=mesh if device else None, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)
    )


def _copy(mesh, dst, t, dtype):
    """Write host tensor t into the persistent device tensor dst (a trace input)."""
    ttnn.copy_host_to_device_tensor(_replicate(mesh, t, dtype, device=False), dst)


def hold_prefill_l1(model):
    """The batched runners' resident L1 (persistent buffers, captured traces' outputs) stays allocated across prefills:
    the model's prefill ops fit their circular buffers below the lowest of it (Model.set_prefill_l1_end, as
    dflash/runner.py does for batch 1). Called after each allocation of resident L1 (it only moves down)."""
    if hasattr(model, "set_prefill_l1_end"):
        # DFLASH_PF_L1END_FORCE=B (default 0 = off): prefill keeps the l1_end B (the agent profile with DFLASH_B1_DEAD
        # keeps the floor of the profile without it: same prefill programs and numerics)
        forced = int(os.environ.get("DFLASH_PF_L1END_FORCE", "0") or "0")
        model.set_prefill_l1_end(forced or (model.mesh_device.lowest_occupied_compute_l1_address() or 0))


class _Parts(list):
    """An all-reduce output of a pass of more than _TPAllReduce.PART rows: one width-sharded tensor per PART rows."""

    def deallocate(self, force=True):
        for t in self:
            t.deallocate(force)


class _TPAllReduce:
    """TP all-reduce of [rows, hidden] partial sums over the mesh row with all_reduce_async: persistent scratch and a
    global semaphore per slot, two slots used alternately (each call is an all-rank synchronization, so no device reuses
    a slot before every device is done with it). ttnn.all_reduce, run back to back with other ops, now and then left a
    wrong tile on one device (verify outputs differed between identical runs); this one is repeatable. Inputs go in as
    BF8 (the batched decode's all-reduce precision) on 90 cores, so the [rows, 4 x hidden] scratch fits L1."""

    CORES, LINKS = 90, 2
    # rows per all_reduce_async call: its link workers' CB holds 45 shards' rows (391 KB at 256 rows). A 512 / 1024-row
    # pass runs one call per 256 rows, each part straight from the interleaved input's rows. (One 512-row call, with
    # the CB capped, was 0.14 ms per round faster on a Galaxy, but at 128 users on QuietBox 2 with the release settings
    # the drafter's gate / up matmul CBs then clashed with an L1 buffer, most likely this larger persistent scratch:
    # All Model Tests run 46102423647.)
    # width-shard cores per row count (rows per call), DFLASH_AR_CORES="32:18,64:30" (default: 90 at every row count):
    # at 32 / 64 rows the 90-core all_reduce_async is latency-bound (2 links: 32 rows 19.2 us on 90 cores, 9.7 on 18;
    # 64 rows 20.3 on 90, 14.2 on 30; tt-model-manager tests/bench_ar32.py)
    CORES_BY_ROWS = {
        int(k): int(v) for k, v in (p.split(":") for p in os.environ.get("DFLASH_AR_CORES", "").split(",") if p)
    }
    PART = 256
    _instances = {}

    def __init__(self, mesh, rows, hidden):
        from ..fused_decode.config import width_sharded_memory_config

        D = mesh.shape[1]
        self.mesh, self.hidden = mesh, hidden
        self.parts = max(1, rows // self.PART)
        rows = rows // self.parts
        cores = self.cores_for(rows)
        self.memory_config = width_sharded_memory_config(mesh, hidden, cores, rows=rows)
        grid = self.memory_config.shard_spec.grid.bounding_box()
        self.grid = ttnn.CoreCoord(grid.end.x - grid.start.x + 1, grid.end.y - grid.start.y + 1)
        self.shard = list(self.memory_config.shard_spec.shape)
        scratch = width_sharded_memory_config(mesh, hidden * D, cores, rows=rows)
        grid = mesh.compute_with_storage_grid_size()
        cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
        self.slots = [
            (
                ttnn.empty([1, 1, rows, hidden * D], dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=scratch),
                ttnn.create_global_semaphore(mesh, cores, 0),
            )
            for _ in range(2)
        ]  # fmt: skip
        self.calls = 0
        # DFLASH_AR_PAD_KB (diagnostic, default 0): an extra resident L1 allocation of this many KB per core, made here
        # (the lockstep allocator reserves a range on every core), to test whether a lower resident L1 alone changes
        # the served text (the smaller-core all-reduce scratch lowers it ~64 KB in the serve)
        pad = int(os.environ.get("DFLASH_AR_PAD_KB", "0")) * 1024 // 2048
        self.pad = None
        if pad and rows <= 64:  # (the 32 / 64-row instances: where 32:18,64:30 grows the scratch)
            c0 = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
            pmc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1,
                                    ttnn.ShardSpec(c0, (TILE, pad * TILE), ttnn.ShardOrientation.ROW_MAJOR))  # fmt: skip
            self.pad = ttnn.empty([1, 1, TILE, pad * TILE], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                                  memory_config=pmc)  # fmt: skip

    @classmethod
    def cores_for(cls, rows):
        """Width-shard cores of the all-reduce output for a pass of `rows` rows (one call per PART rows past PART)."""
        rows = rows // max(1, rows // cls.PART)
        return cls.CORES_BY_ROWS.get(rows, cls.CORES)

    @classmethod
    def get(cls, x):
        mesh, rows, hidden = x.device(), x.shape[-2], x.shape[-1]
        key = (id(mesh), rows, hidden)
        if key not in cls._instances:
            cls._instances[key] = cls(mesh, rows, hidden)
        return cls._instances[key]

    @classmethod
    def reset(cls):
        """Start every pass on slot 0 (each pass makes an even number of calls: the slot order is the same in every
        captured trace and replay)."""
        for inst in cls._instances.values():
            inst.calls = 0

    def __call__(self, x):
        if "ar" in _ABL and self.parts == 1:
            return ttnn.to_memory_config(x, self.memory_config, dtype=ttnn.bfloat16)
        outs = _Parts()
        for i in range(self.parts):
            if self.parts == 1:
                xs = ttnn.to_memory_config(x, self.memory_config, dtype=ttnn.bfloat8_b)
            else:
                xs = ttnn.interleaved_to_sharded_partial(
                    x, self.grid, self.shard, self.parts, i, ttnn.TensorMemoryLayout.WIDTH_SHARDED,
                    ttnn.ShardOrientation.ROW_MAJOR, output_dtype=ttnn.bfloat8_b,
                )  # fmt: skip
            scratch, semaphore = self.slots[self.calls % 2]
            self.calls += 1
            outs.append(
                ttnn.experimental.all_reduce_async(
                    xs,
                    scratch,
                    cluster_axis=1,
                    mesh_device=self.mesh,
                    multi_device_global_semaphore=semaphore,
                    memory_config=self.memory_config,
                    dtype=ttnn.bfloat16,
                    topology=_ring_topology(),
                    num_links=self.LINKS,
                )
            )
            xs.deallocate(True)
        return outs[0] if self.parts == 1 else outs


class _ResNorm:
    """The residual add and the RMSNorm in one program (fused_decode/kernels/resnorm_*.cpp): the all-reduce output
    (its [rows, hidden] width shards, _TPAllReduce.memory_config) + the residual (block sharded on GX x rows / 32 cores,
    [32, hidden / GX] each) -> the new residual (same layout) and its RMSNorm (L1 interleaved, BF16). Replaces the
    reshard of the all-reduce output to the residual, the add, the sharded norm and the norm output's copy to L1
    interleaved. Each core sums its rows' squares over its 9 column tiles; the row's 10 partials are exchanged
    (every core of a row gets all 10)."""

    GX = 10

    def __init__(self, mesh, rows, hidden, res_mc, ar_mc):
        self.mesh, self.rows, self.hidden, self.res_mc = mesh, rows, hidden, res_mc
        self.nt = hidden // TILE
        self.nb = self.nt // self.GX
        grid = ar_mc.shard_spec.grid.bounding_box()
        gw = grid.end.x - grid.start.x + 1
        # (the all-reduce output: arw column tiles per width shard, tile (m, c) on shard core c // arw)
        self.arw = ar_mc.shard_spec.shape[1] // TILE
        n_ar = gw * (grid.end.y - grid.start.y + 1)
        assert ar_mc.shard_spec.shape[1] % TILE == 0 and n_ar * self.arw == self.nt
        ar_cores = [ttnn.CoreCoord(grid.start.x + c % gw, grid.start.y + c // gw) for c in range(n_ar)]
        self.gy, self.mpc = _row_grid(rows)  # (mpc row tiles per core: the kernels loop over them, RN_MPC)
        res_cores = [ttnn.CoreCoord(x, y) for y in range(self.gy) for x in range(self.GX)]

        def nocs(cores):
            w = []
            for c in cores:
                p = mesh.worker_core_from_logical_core(c)
                w.append((p.x << 8) | p.y)
            w += [0] * (len(w) % 2)
            return [w[i] | (w[i + 1] << 16) for i in range(0, len(w), 2)]

        self.ar_noc, self.res_noc = nocs(ar_cores), nocs(res_cores)
        self.cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.GX - 1, self.gy - 1))])
        self.gammas = {}

    def gamma(self, norm):
        """norm's weights (an RMSNorm module, or its weights tensor [1, 1, hidden / 32, 32]) as [32, hidden] BF16 tiles
        (every row the weights; DRAM), cached per module / tensor."""
        if id(norm) not in self.gammas:
            wt = norm.tt_weight if hasattr(norm, "tt_weight") else norm
            w = ttnn.to_torch(ttnn.get_device_tensors(wt)[0]).float().reshape(-1)
            assert w.numel() == self.hidden
            self.gammas[id(norm)] = ttnn.from_torch(
                w[None, None, None, :].expand(1, 1, TILE, self.hidden).contiguous(), dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT, device=self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            )  # fmt: skip
        return self.gammas[id(norm)]

    @staticmethod
    def _ck(f32_res, cb_r):
        ck = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True,
                                          math_approx_mode=False)  # fmt: skip
        if f32_res:  # (the FP32 residual straight to DST: its add on the SFPU keeps every bit)
            modes = [ttnn.UnpackToDestMode.Default] * 64
            modes[cb_r] = ttnn.UnpackToDestMode.UnpackToDestFp32
            ck.unpack_to_dest_mode = modes
        return ck

    def router_bias(self, r):
        """The router's bias as a [32, 32] BF16 tile with every row the bias (DRAM), cached per router."""
        key = ("rb", id(r))
        if key not in self.gammas:
            b = ttnn.to_torch(ttnn.get_device_tensors(r.bias)[0]).float().reshape(-1)[:TILE]
            self.gammas[key] = ttnn.from_torch(
                b[None, None, None, :].expand(1, 1, TILE, TILE).contiguous(), dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT, device=self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            )  # fmt: skip
        return self.gammas[key]

    def row_tiles(self, t):
        """A [1, hidden] (or [1, 1, 1, hidden]) bias as [32, hidden] BF16 tiles, every row the bias (DRAM), cached."""
        key = ("bias", id(t))
        if key not in self.gammas:
            b = ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float().reshape(-1)[: self.hidden]
            self.gammas[key] = ttnn.from_torch(
                b[None, None, None, :].expand(1, 1, TILE, self.hidden).contiguous(), dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT, device=self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            )  # fmt: skip
        return self.gammas[key]

    def __call__(self, y, res, norm, out_bf16=True, x8=False, router=None, eps=None, bias=None, out_dtype=None):
        """y: the all-reduce output (width shards); res: the residual. Returns [res + y, then the outputs asked for:
        rmsnorm(res + y) in BF16 (out_bf16), in BFP8 (x8), and router (the MoE router module): its logits
        rmsnorm(res + y) W + b ([rows, 32] BF16; each core's 9 K tiles, the row's 10 partials summed in FP32)].
        An FP32 residual (the drafter's) is added in FP32 on the SFPU; bias: a [1, hidden] tensor added with y (row_tiles);
        out_dtype: the normed output's dtype (BF16 default, FP32)."""
        from ..fused_decode.boundary import KERNEL_DIR

        g = self.gamma(norm)
        shape = [1, 1, self.rows, self.hidden]
        mk = lambda shp, dt: ttnn.empty(shp, dtype=dt, layout=ttnn.TILE_LAYOUT, device=self.mesh,
                                         memory_config=ttnn.L1_MEMORY_CONFIG)  # fmt: skip
        f32_res = res.dtype == ttnn.float32
        out_dtype = out_dtype or ttnn.bfloat16
        eps = norm.eps if eps is None else eps
        res2 = ttnn.empty(shape, dtype=res.dtype, layout=ttnn.TILE_LAYOUT, device=self.mesh, memory_config=self.res_mc)
        out = mk(shape, out_dtype) if out_bf16 else None
        out8 = mk(shape, ttnn.bfloat8_b) if x8 else None
        logits = mk([1, 1, self.rows, TILE], ttnn.bfloat16) if router is not None else None
        (cb_y, cb_r, cb_g, cb_sc, cb_all, cb_r2, cb_sq, cb_part, cb_rs, cb_t, cb_n, cb_n8, cb_nm, cb_w, cb_lp, cb_lall,
         cb_lb, cb_lo, cb_b) = range(19)  # fmt: skip
        f32 = lambda v: struct.unpack("<I", struct.pack("<f", v))[0]
        cores = self.cores
        defines = ([("RN_OUT_BF16", "1")] if out_bf16 else []) + ([("RN_X8", "1")] if x8 else [])
        defines += ([("RN_F32", "1")] if f32_res else []) + ([("RN_BIAS", "1")] if bias is not None else [])
        if self.mpc > 1:
            defines.append(("RN_MPC", str(self.mpc)))
        if self.arw > 1:
            defines.append(("RN_ARW", str(self.arw)))
        reader_ct = [cb_y, cb_r, cb_g, cb_sc, cb_all, self.nb, self.GX, cb_w, cb_lb, cb_lall, cb_b]
        reader_ct += ttnn.TensorAccessorArgs(g).get_compile_time_args()
        ys = list(y) if isinstance(y, _Parts) else [y]
        reader_args = [ys[0].buffer_address(), g.buffer_address()]
        io = ys + [res, g, res2]
        if router is not None:
            defines.append(("RN_ROUTER", "1"))
            lb = self.router_bias(router)
            reader_ct += ttnn.TensorAccessorArgs(router.weight).get_compile_time_args()
            reader_ct += ttnn.TensorAccessorArgs(lb).get_compile_time_args()
            reader_args += [router.weight.buffer_address(), lb.buffer_address()]
            io += [router.weight, lb]
        if bias is not None:
            bt = self.row_tiles(bias)
            reader_ct += ttnn.TensorAccessorArgs(bt).get_compile_time_args()
            reader_args.append(bt.buffer_address())
            io.append(bt)
        n_tile = 4096 if out_dtype == ttnn.float32 else 2048
        writer_ct = [cb_part, cb_all, cb_n, self.nb, self.GX, self.nt, cb_n8, cb_lp, cb_lall, cb_lo, n_tile]
        for t in (out, out8, logits):
            if t is not None:
                writer_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
                io.append(t)
        writer_args = [t.buffer_address() if t is not None else 0 for t in (out, out8, logits)] + self.res_noc
        dm = ttnn.DataMovementConfigDescriptor
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "resnorm_reader.cpp"), core_ranges=cores, compile_time_args=reader_ct,
                runtime_args=[], common_runtime_args=reader_args + self.ar_noc + [t.buffer_address() for t in ys[1:]],
                defines=defines + ([("RN_YPARTS", str(len(ys))),
                                    ("RN_YPART_ARG", str(len(reader_args) + len(self.ar_noc))),
                                    ("RN_YPART_RT", str(ys[0].shape[-2] // TILE))] if len(ys) > 1 else []),
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "resnorm_writer.cpp"), core_ranges=cores, compile_time_args=writer_ct,
                runtime_args=[], common_runtime_args=writer_args, defines=defines,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "resnorm_compute.cpp"), core_ranges=cores,
                compile_time_args=[cb_y, cb_r, cb_g, cb_sc, cb_all, cb_r2, cb_sq, cb_part, cb_rs, cb_t, cb_n, self.nb,
                                   self.GX, f32(1.0 / self.hidden), f32(eps), cb_n8, cb_nm, cb_w, cb_lp, cb_lall,
                                   cb_lb, cb_lo, cb_b],
                runtime_args=[], defines=defines, config=self._ck(f32_res, cb_r),
            ),
        ]  # fmt: skip

        def cb(i, dtype, page, pages):
            return ttnn.CBDescriptor(total_size=page * pages, core_ranges=cores,
                                     format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=dtype,
                                                                                 page_size=page)])  # fmt: skip

        bf, fp, b8 = ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b
        nb = self.nb
        cbs = [
            cb(cb_y, bf, 2048, nb),
            ttnn.cb_descriptor_from_sharded_tensor(cb_r, res),
            cb(cb_g, bf, 2048, nb),
            cb(cb_sc, bf, 2048, 1),
            cb(cb_all, fp, 4096, self.GX * self.mpc),  # (a slot per (row tile, core of the row))
            ttnn.cb_descriptor_from_sharded_tensor(cb_r2, res2),
            # (x^2 and x rs in one allocation: x^2 is consumed before x rs is written)
            ttnn.CBDescriptor(total_size=4096 * nb, core_ranges=cores, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=cb_sq, data_format=fp, page_size=4096),
                ttnn.CBFormatDescriptor(buffer_index=cb_t, data_format=fp, page_size=4096)]),
            cb(cb_part, fp, 4096, 1),
            cb(cb_rs, fp, 4096, 1),
        ]  # fmt: skip
        if out_bf16:
            cbs.append(cb(cb_n, out_dtype, n_tile, 2))
        if bias is not None:
            cbs.append(cb(cb_b, bf, 2048, nb))
        if x8:
            cbs.append(cb(cb_n8, b8, 1088, 2))
        if router is not None:
            cbs += [cb(cb_nm, bf, 2048, nb), cb(cb_w, bf, 2048, nb), cb(cb_lp, fp, 4096, 1),
                    cb(cb_lall, fp, 4096, self.GX * self.mpc), cb(cb_lb, bf, 2048, 1), cb(cb_lo, bf, 2048, 1)]  # fmt: skip
        sems = [ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, cores, 0) for i in range(2)]
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs))
        return [res2] + [t for t in (out, out8, logits) if t is not None]


# DFLASH_AR_RN=1: the lane passes' TP all-reduces fused into the residual add + RMSNorm programs (_TPAllReduceResNorm);
# default off (then this file runs exactly the _TPAllReduce + _ResNorm programs as before)
AR_RN = os.environ.get("DFLASH_AR_RN", "0") == "1"
AR_RN_WHERE = os.environ.get("DFLASH_AR_RN_WHERE", "both")  # (diagnostic: both / draft / verify passes)


def _arrn_knobs():
    """_TPAllReduceResNorm's transport knobs (read per instance, so a test can sweep them in one process). Every knob
    moves bytes only: the 4-device sum keeps its ring order (arrn_compute.cpp), so outputs are bit-identical to the
    defaults (tests/test_arrn_tune.py checks). Defaults (unset / empty) = the behavior before these knobs existed.
      DFLASH_ARRN_LINKS  fabric links (routing planes) used, one sender core each (default min(2, _TPAllReduce.LINKS))
      DFLASH_ARRN_TP     BF8 tiles per fabric packet (default: as many as the max payload holds, capped at NB = 9)
      DFLASH_ARRN_HOPS   21: every core's partial forward multicast over 2 hops + backward 1 hop (default);
                         bal: alternate cores of each link mirrored (forward 1 + backward 2): both directions of a link
                         carry 1.5 partial-halves instead of 2 forward / 1 backward; 12: every core mirrored
      DFLASH_ARRN_SNOC   NOCs of the forward / backward sender RISCs, two digits (default 01: NOC_0 / NOC_1)
      DFLASH_ARRN_SND    sender cores "x,y;x,y" (logical, one per link, outside the resnorm grid; default (GX, link))
      DFLASH_ARRN_DIAG   diagnostic only (wrong outputs): noar = no fabric traffic (the peers' slots are not waited
                         for: resnorm + pack + local sum only); aronly = the all-reduce only (its BF16/FP32 sum lands
                         in the new residual; no residual add / norm / exchange, other outputs unwritten)
    Resnorm-side knobs (kernels arrn_*.cpp, resnorm_writer.cpp; unset = the default kernels, unchanged):
      DFLASH_ARRN_RN_PROG  1: progressive CB waits between the compute's phases (each phase starts on the previous
                           phase's first packed block) + unpacker reconfigs only on a format change + the writer hands
                           cb_own back before its sender increment. Same ops in the same order: bit-exact
      DFLASH_ARRN_RN_P1    init: the 4-device sum's FPU / SFPU add inits once instead of per DST round (bit-exact);
                           acc: the sum as two FPU adds, the second accumulating into DST (no SFPU add; same order,
                           FPU rounding of the last add: BITS UNVERIFIED, diagnostic)
      DFLASH_ARRN_RN_XCH   faces: the row's square-sum partials exchanged as faces 0 and 2 only (2 KB, not 4 KB, per
                           peer; the receivers zero faces 1 and 3: the same tiles); mcast: those faces multicast once
                           to the row (loopback) instead of GX unicasts. Bit-exact
      DFLASH_ARRN_RN_F32B  1: the FP32-residual add (drafter) two tiles per DST round, fewer reconfigs / inits. Bit-exact
      DFLASH_ARRN_RN_LSUM  1: the router logits' partial sum (core 0) with batched copy / SFPU inits. Bit-exact"""
    e = lambda k: os.environ.get(k, "").strip()
    hops = e("DFLASH_ARRN_HOPS") or "21"
    snoc = e("DFLASH_ARRN_SNOC") or "01"
    diag = e("DFLASH_ARRN_DIAG")
    assert hops in ("21", "bal", "12"), hops
    assert len(snoc) == 2 and set(snoc) <= {"0", "1"}, snoc
    assert diag in ("", "noar", "aronly"), diag
    rn_p1, rn_xch = e("DFLASH_ARRN_RN_P1"), e("DFLASH_ARRN_RN_XCH")
    assert rn_p1 in ("", "init", "acc"), rn_p1
    assert rn_xch in ("", "faces", "mcast"), rn_xch
    flag = lambda k: {"": False, "0": False, "1": True}[e(k)]
    snd = [tuple(int(v) for v in c.split(",")) for c in e("DFLASH_ARRN_SND").split(";") if c]
    return dict(links=int(e("DFLASH_ARRN_LINKS") or 0), tp=int(e("DFLASH_ARRN_TP") or 0),
                mirror={"21": 0, "bal": 1, "12": 2}[hops], snoc=snoc, snd=snd, diag=diag,
                rn_prog=flag("DFLASH_ARRN_RN_PROG"), rn_p1=rn_p1, rn_xch=rn_xch, rn_f32b=flag("DFLASH_ARRN_RN_F32B"),
                rn_lsum=flag("DFLASH_ARRN_RN_LSUM"))  # fmt: skip


class _TPAllReduceResNorm(_ResNorm):
    """The TP all-reduce of a [rows, hidden] partial sum, the residual add and the RMSNorm in ONE program per boundary
    (DFLASH_AR_RN=1; replaces _TPAllReduce + _ResNorm in the lane passes, rows 32 .. 256, ring of 4 devices).

    Per device, on _ResNorm's GX x rows / 32 resnorm cores (core (x, y): row tile y, column tiles x NB .. x NB + NB - 1)
    plus one sender core per fabric link:
      reader (kernels/arrn_reader.cpp): the core's NB tiles of this device's partial (any tile layout) -> cb_in;
      compute (kernels/arrn_compute.cpp): cb_in -> BF8 (cb_snd); writer (kernels/arrn_writer.cpp) tells the link's
        sender (program semaphore SEM_READY) and hands the tiles back to the compute as cb_own;
      senders (kernels/arrn_sender.cpp, BRISC forward / NCRISC backward per link): each core's BF8 partial in fabric
        packets (TP tiles each) to the same core of the peers: forward multicast d -> d + 1, d + 2 into receive slot
        d % 2, backward d -> d - 1 into slot 2; each core's last packet carries the receive semaphore's increment;
      reader: waits for the 3 increments (one per peer), resets the semaphore, publishes the 3 slots (cb_recv);
      compute: y = (p0 + p1) + (p2 + p3) in FP32 (device ring order: bitwise identical on every device) -> BF16 cb_y,
        then resnorm_compute.cpp's residual add + RMSNorm (+ router logits / BF8 copy) unchanged.
    Partials travel in BF8 (as _TPAllReduce's all_reduce_async inputs); the sum is BF16 like its output.

    Receive buffers: two (alternating per call, as _TPAllReduce's slots), each [3 slots x NB BF8 tiles] per resnorm core
    (29,376 B at hidden 2880), shared by every row count (one allocation on the full 10 x 8 grid), with a global
    semaphore each. Reuse without a handshake: device A sends call n + 2's partial for core k (same buffer as call n)
    only after A's core k finished call n + 1, which needed device B's core-k partial of call n + 1, which B's core k
    packs only after it finished call n (read the buffer, reset the semaphore). So no buffer or semaphore is written
    before its previous use is done, provided consecutive calls alternate buffers: every pass makes an even number of
    calls and starts on buffer 0 (reset(), which asserts it). _TPAllReduce's scratch is not allocated in this mode
    (published config: 2 x 65,280 B per core for the 32 / 64 / 128 / 256-row instances), so resident L1 drops."""

    SEM_READY = 2  # program semaphore on the sender cores: resnorm cores of the link whose BF8 partial is packed
    EXPECTED = 3  # receive-semaphore increments per resnorm core per call: one per peer device
    TILE8 = 1088
    calls = 0  # (class-wide: the receive buffers are shared by every row count)
    _bufs = {}

    @classmethod
    def make(cls, mesh, rows, hidden, res_mc, rn):
        """The fused boundary for a pass of `rows` rows sharing `rn`'s (its _ResNorm) weight tiles, or None (the
        unfused path) when DFLASH_AR_RN is off or the pass is not a 1 x 4 ring lane pass of 32 .. 256 rows."""
        if not AR_RN:
            return None
        if rows > int(os.environ.get("DFLASH_AR_RN_MAXROWS", "256")):  # (rows above the cap keep the unfused path)
            return None
        ok = (tuple(mesh.shape) == (1, 4) and rows % TILE == 0 and TILE <= rows <= 256 and hidden % (TILE * cls.GX) == 0
              and os.environ.get("GPT_OSS_LINE", "0") != "1")  # fmt: skip
        if not ok:
            logger.warning(f"gpt-oss batched DFlash: DFLASH_AR_RN off for rows {rows} mesh {tuple(mesh.shape)}")
            return None
        return cls(mesh, rows, hidden, res_mc, rn)

    @classmethod
    def reset(cls):
        """Start every pass on receive buffer 0 (see the class doc: an odd count would let two consecutive calls share
        a buffer)."""
        assert cls.calls % 2 == 0, f"DFLASH_AR_RN: a pass made an odd number of fused boundaries ({cls.calls})"
        cls.calls = 0

    def __init__(self, mesh, rows, hidden, res_mc, rn):
        from ..fused_decode.config import width_sharded_memory_config

        super().__init__(mesh, rows, hidden, res_mc,
                         width_sharded_memory_config(mesh, hidden, _TPAllReduce.cores_for(rows), rows=rows))  # fmt: skip
        self.gammas = rn.gammas  # (the weight tiles _ResNorm made at setup: shared, not duplicated)
        assert self.mpc == 1 and self.gy * self.GX <= 80, (rows, self.gy)
        self.D = mesh.shape[1]
        NB, T8 = self.nb, self.TILE8
        self.slot_bytes = NB * T8
        self.knobs = kn = _arrn_knobs()
        self.links = kn["links"] or max(1, min(_TPAllReduce.LINKS, 2))
        assert 1 <= self.links <= 4, self.links
        max_payload = int(ttnn.get_tt_fabric_max_payload_size_bytes())
        self.tp = min(NB, max_payload // T8)  # BF8 tiles per fabric packet
        if kn["tp"]:
            assert 1 <= kn["tp"] <= self.tp, (kn["tp"], self.tp)
            self.tp = kn["tp"]
        assert self.tp >= 1, max_payload
        self.mirror = kn["mirror"]  # (0: every core forward 2 hops / backward 1; 1: alternate cores mirrored; 2: all)
        self.diag = kn["diag"]
        grid = mesh.compute_with_storage_grid_size()
        # sender cores: outside the resnorm grid (x >= GX, else rows >= gy)
        if kn["snd"]:
            assert len(kn["snd"]) == self.links, (kn["snd"], self.links)
            snd = [ttnn.CoreCoord(x, y) for x, y in kn["snd"]]
            assert all(c.x >= self.GX or c.y >= self.gy for c in snd) and len(set(kn["snd"])) == self.links, kn["snd"]
        elif grid.x > self.GX:
            snd = [ttnn.CoreCoord(self.GX, i) for i in range(self.links)]
        else:
            assert grid.y > self.gy and grid.x >= self.links, grid
            snd = [ttnn.CoreCoord(i, self.gy) for i in range(self.links)]
        assert all(c.x < grid.x and c.y < grid.y for c in snd), grid
        self.snd = snd
        self.snd_cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in snd])
        res_cores = [ttnn.CoreCoord(x, y) for y in range(self.gy) for x in range(self.GX)]
        assert not any((c.x, c.y) in {(s.x, s.y) for s in snd} for c in res_cores)
        phys = lambda c: mesh.worker_core_from_logical_core(c)
        # resnorm core i (row-major) -> link i % links; each link's senders get their cores' NOC words (2 per word)
        self.assign = [[i for i in range(len(res_cores)) if i % self.links == l] for l in range(self.links)]
        self.assign_noc = []
        for l in range(self.links):
            w = [(phys(res_cores[i]).x << 8) | phys(res_cores[i]).y for i in self.assign[l]]
            w += [0] * (len(w) % 2)
            self.assign_noc.append([w[i] | (w[i + 1] << 16) for i in range(0, len(w), 2)])
        self.snd_noc = [(phys(c).x << 8) | phys(c).y for c in snd]
        self.fwd_hops, self.bwd_hops = 2, 1  # (a mirrored core: 1 / 2, see is_mirror)
        self.coords = [ttnn.MeshCoordinate(0, c) for c in range(self.D)]
        self._check_plan(len(res_cores))

    def is_mirror(self, i):
        """Resnorm core i (row-major) mirrored: its partial goes forward 1 hop (slot 2) and backward 2 hops (slot d % 2)
        instead of forward 2 (slot d % 2) / backward 1 (slot 2) (DFLASH_ARRN_HOPS; kernels: the same rule on the
        core's index q = i // links in its link's list)."""
        return self.mirror == 2 or (self.mirror == 1 and (i // self.links) % 2 == 1)

    def _check_plan(self, n_cores):
        """Host-side model of one call (before any program exists): every resnorm core of every device gets exactly
        EXPECTED increments, one per peer, each peer's partial into its own slot, the slots and packets inside the
        buffer, and the compute's slot of each source device equal to the sender's (a mismatch would hang or corrupt).
        """
        D, NB = self.D, self.nb
        assert D == 4 and self.fwd_hops + self.bwd_hops == D - 1
        chunks = [(t0, min(self.tp, NB - t0)) for t0 in range(0, NB, self.tp)]
        assert sum(n for _, n in chunks) == NB and all(n * self.TILE8 <= self.tp * self.TILE8 for _, n in chunks)
        assert sorted(i for a in self.assign for i in a) == list(range(n_cores))
        # (kernels/arrn_compute.cpp src_tile)
        compute_slot = lambda s, d, m: 2 if s == (d + (-1 if m else 1)) % D else s % 2
        assert all(self.assign[l][q] // self.links == q for l in range(self.links) for q in range(len(self.assign[l])))
        for d in range(D):
            for i in range(n_cores):
                incs, slots = {}, {}
                m = self.is_mirror(i)
                plan = (((self.bwd_hops, 2, 1), (self.fwd_hops, None, -1)) if m else
                        ((self.fwd_hops, None, 1), (self.bwd_hops, 2, -1)))  # fmt: skip
                for s in range(D):
                    if s == d:
                        continue
                    for hops, slot, step in plan:
                        slot = s % 2 if slot is None else slot
                        if d in [(s + step * h) % D for h in range(1, hops + 1)]:  # (one link carries core i)
                            incs[s] = incs.get(s, 0) + 1
                            slots[s] = slot
                assert sorted(incs) == [s for s in range(D) if s != d] and all(v == 1 for v in incs.values()), (d, i)
                assert sum(incs.values()) == self.EXPECTED and len(set(slots.values())) == D - 1, (d, slots)
                assert all(0 <= v < 3 and compute_slot(s, d, m) == v for s, v in slots.items()), (d, slots)
        assert 3 * self.slot_bytes == self._shard_bytes()

    def _shard_bytes(self):
        return 3 * self.nb * self.TILE8

    def _buffers(self):
        """The two receive buffers (BF8 [3 NB tiles] per core of the 10 x 8 grid) and their global semaphores, made at
        the first call (an eager run, before any trace capture, as _TPAllReduce's scratch)."""
        key = (id(self.mesh), self.hidden)
        if key not in _TPAllReduceResNorm._bufs:
            grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.GX - 1, 7))])
            w = 3 * self.nb * TILE
            mc = ttnn.create_sharded_memory_config((TILE, w), ttnn.CoreGrid(x=self.GX, y=8), ttnn.ShardStrategy.BLOCK,
                                                   ttnn.ShardOrientation.ROW_MAJOR, use_height_and_width_as_shard_shape=True)  # fmt: skip
            bufs = [ttnn.empty([1, 1, 8 * TILE, self.GX * w], dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT,
                               device=self.mesh, memory_config=mc) for _ in range(2)]  # fmt: skip
            sems = [ttnn.create_global_semaphore(self.mesh, grid, 0) for _ in range(2)]
            _TPAllReduceResNorm._bufs[key] = (bufs, sems)
            logger.info(f"gpt-oss batched DFlash: fused all-reduce + resnorm receive buffers {self._shard_bytes()} B per "
                        f"core x 2 (DFLASH_AR_RN)")  # fmt: skip
        return _TPAllReduceResNorm._bufs[key]

    def _sender(self, coord, program, link, fwd, recv, sem_addr, cb_snd, cb_stg):
        """Append link `link`'s forward (BRISC) or backward (NCRISC) sender with its one fabric connection."""
        d = coord[1]
        core = self.snd[link]
        slot = d % 2 if fwd else 2
        rt = ttnn.RuntimeArgs()
        base = [recv.buffer_address() + slot * self.slot_bytes, sem_addr]
        defines = []
        if self.mirror:  # (DFLASH_ARRN_HOPS: + the mirrored cores' slot, (d % 2 forward, 2 backward) swapped)
            base.append(recv.buffer_address() + (2 if fwd else d % 2) * self.slot_bytes)
            defines.append(("ARRN_MIRROR", str(self.mirror)))
        if self.diag == "noar":
            defines.append(("ARRN_NO_AR", "1"))
        rt[core.x][core.y] = base + self.assign_noc[link]
        noc = ttnn.NOC.NOC_1 if self.knobs["snoc"][0 if fwd else 1] == "1" else ttnn.NOC.NOC_0
        k = ttnn.KernelDescriptor(
            kernel_source=str(self._kdir / "arrn_sender.cpp"),
            core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(core, core)]),
            compile_time_args=[self.nb, self.tp, self.fwd_hops if fwd else self.bwd_hops, self.SEM_READY,
                               len(self.assign[link]), cb_snd, cb_stg, 1 if fwd else 0],
            runtime_args=rt, defines=defines,
            config=ttnn.DataMovementConfigDescriptor(
                processor=ttnn.DataMovementProcessor.RISCV_0 if fwd else ttnn.DataMovementProcessor.RISCV_1,
                noc=noc),
        )  # fmt: skip
        program.kernels = list(program.kernels) + [k]
        dst = ttnn.MeshCoordinate(coord[0], (d + (1 if fwd else -1)) % self.D)
        conn = ttnn.setup_fabric_connection(
            mesh_device=self.mesh, src_fabric_node_id=self.mesh.get_fabric_node_id(coord),
            dst_fabric_node_id=self.mesh.get_fabric_node_id(dst), link_idx=link, program_descriptor=program,
            worker_core=core,
        )  # fmt: skip
        fabric_args = [1] + list(conn) + [0] if fwd else [0, 1] + list(conn)
        program.kernels[len(program.kernels) - 1].runtime_args[core.x][core.y].extend(fabric_args)

    def __call__(self, x, res, norm, out_bf16=True, x8=False, router=None, eps=None, bias=None, out_dtype=None):
        """x: this device's partial sum [1, 1, rows, hidden] (any tile layout; BF16 / FP32 / BF8), not all-reduced;
        the rest as _ResNorm.__call__ (same outputs)."""
        from ..fused_decode.boundary import KERNEL_DIR

        self._kdir = KERNEL_DIR
        bufs, gsems = self._buffers()
        b = _TPAllReduceResNorm.calls % 2
        _TPAllReduceResNorm.calls += 1
        recv, gsem = bufs[b], gsems[b]
        sem_addr = ttnn.get_global_semaphore_address(gsem)
        g = self.gamma(norm)
        shape = [1, 1, self.rows, self.hidden]
        mk = lambda shp, dt: ttnn.empty(shp, dtype=dt, layout=ttnn.TILE_LAYOUT, device=self.mesh,
                                         memory_config=ttnn.L1_MEMORY_CONFIG)  # fmt: skip
        f32_res = res.dtype == ttnn.float32
        out_dtype = out_dtype or ttnn.bfloat16
        eps = norm.eps if eps is None else eps
        res2 = ttnn.empty(shape, dtype=res.dtype, layout=ttnn.TILE_LAYOUT, device=self.mesh, memory_config=self.res_mc)
        out = mk(shape, out_dtype) if out_bf16 else None
        out8 = mk(shape, ttnn.bfloat8_b) if x8 else None
        logits = mk([1, 1, self.rows, TILE], ttnn.bfloat16) if router is not None else None
        (cb_y, cb_r, cb_g, cb_sc, cb_all, cb_r2, cb_sq, cb_part, cb_rs, cb_t, cb_n, cb_n8, cb_nm, cb_w, cb_lp, cb_lall,
         cb_lb, cb_lo, cb_b) = range(19)  # fmt: skip
        cb_in, cb_snd, cb_recv, cb_stg0, cb_stg1, cb_own = 19, 20, 21, 22, 23, 24
        f32 = lambda v: struct.unpack("<I", struct.pack("<f", v))[0]
        cores = self.cores
        x_page = {ttnn.bfloat16: 2048, ttnn.float32: 4096, ttnn.bfloat8_b: 1088}[x.dtype]
        x_fmt = x.dtype
        defines = ([("RN_OUT_BF16", "1")] if out_bf16 else []) + ([("RN_X8", "1")] if x8 else [])
        defines += ([("RN_F32", "1")] if f32_res else []) + ([("RN_BIAS", "1")] if bias is not None else [])
        reader_ct = [cb_y, cb_r, cb_g, cb_sc, cb_all, self.nb, self.GX, cb_w, cb_lb, cb_lall, cb_b, cb_in, cb_recv,
                     self.nt, x_page, 3 * self.nb, self.EXPECTED]  # fmt: skip
        reader_ct += ttnn.TensorAccessorArgs(x).get_compile_time_args()
        reader_ct += ttnn.TensorAccessorArgs(g).get_compile_time_args()
        reader_args = [x.buffer_address(), g.buffer_address()]
        io = [x, res, g, res2, recv]
        if router is not None:
            defines.append(("RN_ROUTER", "1"))
            lb = self.router_bias(router)
            reader_ct += ttnn.TensorAccessorArgs(router.weight).get_compile_time_args()
            reader_ct += ttnn.TensorAccessorArgs(lb).get_compile_time_args()
            reader_args += [router.weight.buffer_address(), lb.buffer_address()]
            io += [router.weight, lb]
        if bias is not None:
            bt = self.row_tiles(bias)
            reader_ct += ttnn.TensorAccessorArgs(bt).get_compile_time_args()
            reader_args.append(bt.buffer_address())
            io.append(bt)
        reader_args.append(sem_addr)
        n_tile = 4096 if out_dtype == ttnn.float32 else 2048
        writer_ct = [cb_part, cb_all, cb_n, self.nb, self.GX, self.nt, cb_n8, cb_lp, cb_lall, cb_lo, n_tile]
        for t in (out, out8, logits):
            if t is not None:
                writer_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
                io.append(t)
        writer_args = [t.buffer_address() if t is not None else 0 for t in (out, out8, logits)] + self.res_noc
        writer_defines = defines + [("ARRN_CB_SND", str(cb_snd)), ("ARRN_CB_OWN", str(cb_own)), ("ARRN_NB", str(self.nb)),
                                    ("ARRN_GX", str(self.GX)), ("ARRN_SEM", str(self.SEM_READY)),
                                    ("ARRN_LINKS", str(self.links)), ("ARRN_SNDR_ARG", str(len(writer_args)))]  # fmt: skip
        writer_args = writer_args + self.snd_noc
        # (DFLASH_ARRN_HOPS / DFLASH_ARRN_DIAG: extra defines only off the defaults, so the default kernels are unchanged)
        reader_defines, compute_defines = list(defines), list(defines)
        if self.mirror:
            compute_defines += [("ARRN_MIRROR", str(self.mirror)), ("ARRN_LINKS", str(self.links))]
        if self.diag == "noar":
            reader_defines.append(("ARRN_NO_AR", "1"))
        if self.diag == "aronly":
            for dl in (reader_defines, compute_defines, writer_defines):
                dl.append(("ARRN_AR_ONLY", "1"))
        # (DFLASH_ARRN_RN_*: the same rule, extra defines only off the defaults)
        kn = self.knobs
        if kn["rn_prog"]:
            compute_defines.append(("ARRN_RN_PROG", "1"))
            writer_defines.append(("ARRN_RN_PROG", "1"))
        if kn["rn_p1"]:
            compute_defines.append(("ARRN_RN_P1", {"init": "1", "acc": "2"}[kn["rn_p1"]]))
        if kn["rn_xch"]:
            reader_defines.append(("ARRN_RN_XFACES", "1"))
            writer_defines.append(("ARRN_RN_XFACES", "1"))
            if kn["rn_xch"] == "mcast":
                writer_defines.append(("ARRN_RN_XMCAST", "1"))
        if kn["rn_f32b"] and f32_res:
            compute_defines.append(("ARRN_RN_F32B", "1"))
        if kn["rn_lsum"] and router is not None:
            compute_defines.append(("ARRN_RN_LSUM", "1"))
        compute_ct = [cb_y, cb_r, cb_g, cb_sc, cb_all, cb_r2, cb_sq, cb_part, cb_rs, cb_t, cb_n, self.nb, self.GX,
                      f32(1.0 / self.hidden), f32(eps), cb_n8, cb_nm, cb_w, cb_lp, cb_lall, cb_lb, cb_lo, cb_b,
                      cb_in, cb_own, cb_recv, cb_snd]  # fmt: skip
        dm = ttnn.DataMovementConfigDescriptor

        def cb(i, dtype, page, pages, core_ranges=cores):
            return ttnn.CBDescriptor(total_size=page * pages, core_ranges=core_ranges,
                                     format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=dtype,
                                                                                 page_size=page)])  # fmt: skip

        bf, fp, b8 = ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b
        nb, T8 = self.nb, self.TILE8
        rcv = ttnn.cb_descriptor_from_sharded_tensor(cb_recv, recv, core_ranges=cores)
        rcv.total_size = 3 * nb * T8
        rcv.format_descriptors = [ttnn.CBFormatDescriptor(buffer_index=cb_recv, data_format=b8, page_size=T8)]
        cbs = [
            cb(cb_y, bf, 2048, nb),
            ttnn.cb_descriptor_from_sharded_tensor(cb_r, res),
            cb(cb_g, bf, 2048, nb),
            cb(cb_sc, bf, 2048, 1),
            cb(cb_all, fp, 4096, self.GX),
            ttnn.cb_descriptor_from_sharded_tensor(cb_r2, res2),
            ttnn.CBDescriptor(total_size=4096 * nb, core_ranges=cores, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=cb_sq, data_format=fp, page_size=4096),
                ttnn.CBFormatDescriptor(buffer_index=cb_t, data_format=fp, page_size=4096)]),
            cb(cb_part, fp, 4096, 1),
            cb(cb_rs, fp, 4096, 1),
            cb(cb_in, x_fmt, x_page, nb),
            # (the BF8 partial: cb_snd packed by the compute, then cb_own (same bytes) back to it; on the sender cores
            # too, so its address is known there: one CB, one address)
            ttnn.CBDescriptor(total_size=T8 * nb, core_ranges=cores.merge(self.snd_cores), format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=cb_snd, data_format=b8, page_size=T8),
                ttnn.CBFormatDescriptor(buffer_index=cb_own, data_format=b8, page_size=T8)]),
            rcv,
            cb(cb_stg0, b8, T8, 2 * self.tp, self.snd_cores),
            cb(cb_stg1, b8, T8, 2 * self.tp, self.snd_cores),
        ]  # fmt: skip
        if out_bf16:
            cbs.append(cb(cb_n, out_dtype, n_tile, 2))
        if bias is not None:
            cbs.append(cb(cb_b, bf, 2048, nb))
        if x8:
            cbs.append(cb(cb_n8, b8, 1088, 2))
        if router is not None:
            cbs += [cb(cb_nm, bf, 2048, nb), cb(cb_w, bf, 2048, nb), cb(cb_lp, fp, 4096, 1),
                    cb(cb_lall, fp, 4096, self.GX), cb(cb_lb, bf, 2048, 1), cb(cb_lo, bf, 2048, 1)]  # fmt: skip

        mesh_program = ttnn.MeshProgramDescriptor()
        for coord in self.coords:
            kernels = [
                ttnn.KernelDescriptor(
                    kernel_source=str(KERNEL_DIR / "arrn_reader.cpp"), core_ranges=cores, compile_time_args=reader_ct,
                    runtime_args=[], common_runtime_args=reader_args, defines=reader_defines,
                    config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=str(KERNEL_DIR / "arrn_writer.cpp"), core_ranges=cores, compile_time_args=writer_ct,
                    runtime_args=[], common_runtime_args=writer_args, defines=writer_defines,
                    config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=str(KERNEL_DIR / "arrn_compute.cpp"), core_ranges=cores, compile_time_args=compute_ct,
                    runtime_args=[], common_runtime_args=[coord[1]], defines=compute_defines,
                    config=self._ck(f32_res, cb_r),
                ),
            ]  # fmt: skip
            sems = [ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, cores, 0) for i in range(2)]
            sems.append(ttnn.SemaphoreDescriptor(self.SEM_READY, ttnn.CoreType.WORKER, cores.merge(self.snd_cores), 0))
            program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
            for link in range(self.links):
                self._sender(coord, program, link, True, recv, sem_addr, cb_snd, cb_stg0)
                self._sender(coord, program, link, False, recv, sem_addr, cb_snd, cb_stg1)
            mesh_program[ttnn.MeshCoordinateRange(coord, coord)] = program
        ttnn.generic_op(io, mesh_program)
        return [res2] + [t for t in (out, out8, logits) if t is not None]


def _all_reduce(x):
    """TP all-reduce over the mesh row of a [1, 1, rows, hidden] partial (any layout): the BF16 sum in the all-reduce's
    width shards (_TPAllReduce.memory_config; _ResNorm reads them)."""
    return _TPAllReduce.get(x)(x)


# DFLASH_MM1D_RT: passes of at most this many 32-row tiles run _mm_config_256's projections 1D over up to 96 cores
# (tests/bench_mm_cfg.py MMCFG_ROWS=32: QKV 17.1 -> 14.3 us on 10 x 4, o_proj 13.2 -> 11.2 on 12 x 8; 0: off, default)
MM1D_MAX_RT = int(os.environ.get("DFLASH_MM1D_RT", "0"))


def _mm_config_256(k, n, rows=256, allow_1d=True):
    """Program config for the drafter's and the verify's [256, k] x [k, n] projections (None: the auto config).
    Measured on one device: the auto config spreads these narrow outputs over few cores with all 8 row tiles each;
    2D over 10 x 8 cores (one row tile, n / 10 columns each) is 1.4-2.5x faster (drafter QKV 74 -> 37 us, gate / up
    86 -> 49, down 73 -> 51, o_proj 45 -> 33; verify QKV BF8 68 -> 27); the drafter's fc (k = 14400) is fastest 1D
    over 90 cores (487 -> 293 us). rows (32 .. 256): one row tile per core row (rows / 32 core rows)."""
    kt, nt, mt = k // TILE, n // TILE, rows // TILE
    gy = min(mt, 8)  # (more than 8 row tiles, e.g. a 512-row pass: several row tiles per core row)
    pm = -(-mt // gy)
    if k == 14400 and nt == 90 and rows == 256:
        return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(11, 9), in0_block_w=10, out_subblock_h=1, out_subblock_w=1,
            out_block_h=8, out_block_w=1, per_core_M=8, per_core_N=1, fuse_batch=True, fused_activation=None,
            mcast_in0=True,
        )  # fmt: skip
    if (
        allow_1d and mt <= MM1D_MAX_RT
    ):  # a small pass: 1D, in0 multicast, the output columns over as many cores as divide them
        c = max(d for d in range(1, 97) if nt % d == 0)
        if c >= 16:
            gx = 12 if c > 60 else 10 if c % 10 == 0 else 8
            # (the 2D configs in0_block_w: the same K chunking, so the same accumulation order and bits)
            bw = {90: 10, 60: 12, 32: 8}.get(kt, max(d for d in range(1, 17) if kt % d == 0))
            return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                compute_with_storage_grid_size=ttnn.CoreCoord(gx, -(-c // gx)), in0_block_w=bw, out_subblock_h=1,
                out_subblock_w=1, out_block_h=mt, out_block_w=nt // c, per_core_M=mt, per_core_N=nt // c,
                fuse_batch=True, fused_activation=None, mcast_in0=True,
            )  # fmt: skip
    gx = 10
    if nt % 10:  # (the context pass's K / V projection, 12 tiles: 6 x 8 cores)
        gx = max(d for d in range(1, 12) if nt % d == 0)
        if gx < 4:
            return None
    pn = nt // gx
    bw = {90: 10, 60: 12, 32: 8}.get(kt, max(d for d in range(1, 17) if kt % d == 0))
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy), in0_block_w=bw, out_subblock_h=1,
        out_subblock_w=max(d for d in range(1, 5) if pn % d == 0), out_block_h=pm, out_block_w=pn, per_core_M=pm,
        per_core_N=pn, transpose_mcast=False, fused_activation=None,
    )  # fmt: skip


_SUBBLOCKS = [
    (4, 2),
    (2, 4),
    (8, 1),
    (1, 8),
    (7, 1),
    (1, 7),
    (3, 2),
    (2, 3),
    (6, 1),
    (1, 6),
    (5, 1),
    (1, 5),
    (2, 2),
    (4, 1),
    (1, 4),
    (3, 1),
    (1, 3),
    (2, 1),
    (1, 2),
    (1, 1),
]


def _subblock(m, n, fp32):
    return next(((h, w) for h, w in _SUBBLOCKS if (not fp32 or h * w <= 4) and m % h == 0 and n % w == 0), (1, 1))


def _matmul_config(x, w, out_dram, fp32=False, grid=(11, 10)):
    """The program config ttnn.matmul picks for interleaved [M, K] x [K, N] when L1 is free (matmul_program_config.cpp
    create_simple_matmul_program_config with every CB size fitting). ttnn sizes its blocks to the L1 free at the call, so
    the auto config, and with it the K blocking and the rounding, changed with whatever else was in L1 (DFlash lanes in
    lockstep); a fixed config keeps every call's result independent of the L1 state."""
    M, K, N = x.shape[-2], x.shape[-1], w.shape[-1]
    Mt, Kt, Nt = M // TILE, K // TILE, N // TILE
    in0_bw = 2
    pcM, pcN = min(16, Mt), min(16, Nt)
    nby, nbx = -(-Mt // pcM), -(-Nt // pcN)
    if (nby > 1 or nbx > 1) and Kt % in0_bw:
        in0_bw = 1
    dram = lambda t: t.memory_config().buffer_type == ttnn.BufferType.DRAM
    all_dram = dram(x) and dram(w) and out_dram
    narrow = max(M, N) // min(M, N) > 8 or (all_dram and min(M, N) <= TILE)
    wide, tall = narrow and N > M, narrow and N <= M
    gx, gy = grid
    if wide and Mt > 8 and not all_dram:
        # (a 512 / 1024-row LM head: every core all the rows, output blocks of up to 8 row tiles: the output CB holds a block,
        # not all per_core_M rows)
        pm, pn = Mt, -(-(-(-N // (gx * gy))) // TILE)
        ob = max(d for d in range(1, 9) if Mt % d == 0)
        sh, sw = _subblock(ob, pn, fp32)
        return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy), in0_block_w=2 if Kt % 2 == 0 else 1,
            out_subblock_h=sh, out_subblock_w=sw, out_block_h=ob, out_block_w=pn, per_core_M=pm, per_core_N=pn,
            fuse_batch=False, fused_activation=None, mcast_in0=True,
        )  # fmt: skip
    assert all_dram or (nbx * nby <= gx * gy and Kt % in0_bw == 0), "config outside the mirrored cases"
    cr = (nbx, nby) if not (nby == 1 and nbx == 1) and nby <= gy and nbx <= gx else (0, 0)
    if (cr[1] == 1 and not all_dram) or wide:
        pm, pn = Mt, -(-(-(-N // (gx * gy))) // TILE)
        sh, sw = _subblock(pm, pn, fp32)
        return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy), in0_block_w=2 if Kt % 2 == 0 else 1,
            out_subblock_h=sh, out_subblock_w=sw, out_block_h=pm, out_block_w=pn, per_core_M=pm, per_core_N=pn,
            fuse_batch=False, fused_activation=None, mcast_in0=True,
        )  # fmt: skip
    assert not ((cr[0] == 1 and not all_dram) or tall), "config outside the mirrored cases"
    if all_dram:
        in0_bw = Kt // gx if Kt % gx == 0 else 1
        pcM, pcN = -(-Mt // gy), -(-Nt // gx)
        sh, sw = _subblock(pcM, pcN, fp32)
    else:
        sh, sw = _subblock(pcM, pcN, fp32)
        if sh != 1 and sw != pcN:
            sh, sw = next(((h, w) for h, w in _SUBBLOCKS if not (fp32 and h * w > 4) and (h == 1 or w == pcN)
                           and pcM % h == 0 and pcN % w == 0), (1, 1))  # fmt: skip
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy), in0_block_w=in0_bw, out_subblock_h=sh,
        out_subblock_w=sw, out_block_h=pcM, out_block_w=pcN, per_core_M=pcM, per_core_N=pcN, transpose_mcast=False,
        fused_activation=None,
    )  # fmt: skip


def _even_lm_head(model):
    """The target's LM head [hidden, vocab] BF8, sharded evenly over the mesh columns (vocab / D columns per device). The
    model's copy pads the vocabulary to 65536 columns per device before sharding (ttnn.topk's power-of-two path), so
    every device multiplies 65536 columns (the last one holding 4480 real ones); the batch-32 LM heads (compute-bound at
    256 rows) and _Argmax need no padding. Built once from the model's copy (the BF8 values exactly: 50272 columns per
    device keep the 16-column exponent groups), cached under TT_CACHE_PATH; shared by the drafter and the verify."""
    if getattr(model, "_b32_lm_head_even", None) is not None:
        return model._b32_lm_head_even
    import glob

    mesh, D, V = model.mesh_device, model.mesh_device.shape[1], model.vocab_size
    per = V // D
    assert per * D == V and per % TILE == 0
    cache = os.environ.get("TT_CACHE_PATH")
    # named by the LM head values (checkpoint or GPTQ-rounded, weight_source.dense_rounded_tag) like the model's copy
    name = os.path.join(cache, f"b32_lm_head_even{dense_rounded_tag()}.weight") if cache else None
    full = None
    if name is not None and not glob.glob(name + "_dtype_*") and not os.access(cache, os.W_OK):
        name = None  # (a read-only cache, as CI mounts the shared one: built in memory, not cached)
    if name is None or not glob.glob(name + "_dtype_*"):
        w = model.lm_head_weight
        full = ttnn.to_torch(w, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=-1))
        full = full.reshape(-1, full.shape[-1])[:, :V].reshape(1, 1, -1, V)
    model._b32_lm_head_even = ttnn.as_tensor(
        full, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=-1), cache_file_name=name,
    )  # fmt: skip
    return model._b32_lm_head_even


class _Argmax:
    """Row argmax over a vocabulary split over the mesh columns: each device's best (value, index) on device; the host
    combines the devices (read after the pass)."""

    NCH = 13  # vocabulary chunks per 32-row tile row (8 x 13 = 104 cores)

    def __init__(self, per_dev, vocab):
        self.per_dev, self.vocab = per_dev, vocab

    def device(self, logits, out_rows=None, packed=False):
        """(values, indices) [1, 1, rows, 1] FLOAT32: each row's maximum over this device's columns and its first
        column index, by the per-row max / index kernels (fused_decode/kernels/b32_argmax_*: one pass over the logits,
        BFP8 or BF16 read as stored; ttnn.topk k = 1 took ~1.0 ms at 256 rows). out_rows: the outputs have out_rows
        rows, the logits being their last rows (the first ones left unwritten). packed (DFLASH_TAIL_FUSE): (one
        [1, 1, rows, 32] FLOAT32 tensor,): the value in column 0, the index in column 1 (one all-gather for both)."""
        mesh = logits.device()
        rows, width = logits.shape[-2], logits.shape[-1]
        RT, NT, NCH = rows // TILE, width // TILE, self.NCH
        out_rows = out_rows or rows
        r0 = out_rows // TILE - RT  # the output row tile of logits row tile 0
        f32 = ttnn.float32
        if packed:
            pk = ttnn.empty([1, 1, out_rows, TILE], dtype=f32, layout=ttnn.TILE_LAYOUT, device=mesh,
                            memory_config=ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
            for t0 in range(0, RT, 8):
                self._device_part(logits, pk, pk, t0, min(8, RT - t0), r0, packed=True)
            return (pk,)
        vals = ttnn.empty([1, 1, out_rows, 1], dtype=f32, layout=ttnn.TILE_LAYOUT, device=mesh,
                          memory_config=ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
        idx = ttnn.empty([1, 1, out_rows, 1], dtype=f32, layout=ttnn.TILE_LAYOUT, device=mesh,
                         memory_config=ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
        # one program per (up to) 8 row tiles x 13 chunks (104 cores; a 512 / 1024-row pass: 2 / 4 programs)
        for t0 in range(0, RT, 8):
            self._device_part(logits, vals, idx, t0, min(8, RT - t0), r0)
        return vals, idx

    def _device_part(self, logits, vals, idx, t0, nrt, r0, packed=False):
        """Row tiles t0 .. t0 + nrt - 1 of logits into rows (t0 + r0) 32 .. of vals / idx."""
        from ..fused_decode.boundary import KERNEL_DIR

        mesh = logits.device()
        NT, NCH = logits.shape[-1] // TILE, self.NCH
        grid = mesh.compute_with_storage_grid_size()
        # DFLASH_ARGMAX_FAST: the vocabulary over the whole grid and shorter reductions (b32_argmax_writer_fast.cpp; the
        # same values and indices: 91 -> ~25 us per call, round -0.11..-0.19 ms)
        fast = os.environ.get("DFLASH_ARGMAX_FAST", "0") == "1"
        if fast:
            NCH = min(grid.x * grid.y // nrt, NT)
            assert NCH >= 8
        core_list = [ttnn.CoreCoord(x, y) for y in range(grid.y) for x in range(grid.x)][: nrt * NCH]
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in core_list])
        f32 = ttnn.float32
        bounds = [NT * c // NCH for c in range(NCH + 1)]
        rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        noc = [mesh.worker_core_from_logical_core(c) for c in core_list]
        for i, c in enumerate(core_list):
            ch, rt = i // nrt, i % nrt
            col0, ncol = bounds[ch], bounds[ch + 1] - bounds[ch]
            rd[c.x][c.y] = [t0 + rt, col0, ncol]
            wa = [t0 + rt + r0, ch, (noc[rt].x << 8) | noc[rt].y]
            if fast:  # (+ the row tile's 8 mergers: chunks 0 .. 7)
                wa += [(noc[m * nrt + rt].x << 8) | noc[m * nrt + rt].y for m in range(8)]
            wr[c.x][c.y] = wa
            cp[c.x][c.y] = [col0, ncol]
        B, SEM = 8, 0
        cb_in, cb_part, cb_recv = 0, 1, 2
        tile = 2048 if logits.dtype == ttnn.bfloat16 else 1088
        rct = [cb_in, NT, B] + ttnn.TensorAccessorArgs(logits).get_compile_time_args()
        wct = [cb_part, cb_recv, NCH, SEM] + ([SEM + 1] if fast else [])
        for t in (vals, idx):
            wct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        dm = ttnn.DataMovementConfigDescriptor
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "b32_argmax_reader.cpp"), core_ranges=cores, compile_time_args=rct,
                runtime_args=rd, common_runtime_args=[logits.buffer_address()],
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / ("b32_argmax_writer_fast.cpp" if fast else "b32_argmax_writer.cpp")),
                core_ranges=cores, compile_time_args=wct,
                runtime_args=wr, common_runtime_args=[vals.buffer_address(), idx.buffer_address()],
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1),
                defines=[("ARGMAX_PACKED", "1")] if packed else [],
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "b32_argmax_compute.cpp"), core_ranges=cores,
                compile_time_args=[cb_in, cb_part], runtime_args=cp,
                config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True,
                                                    math_approx_mode=False),
            ),
        ]  # fmt: skip

        def cb(i, dtype, page, pages):
            return ttnn.CBDescriptor(total_size=page * pages, core_ranges=cores,
                                     format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=dtype,
                                                                                 page_size=page)])  # fmt: skip

        recv = (NCH * 32 + 8 * 32 if fast else NCH * 256) + 256 + 2 * 4096
        cbs = [cb(cb_in, logits.dtype, tile, 2 * B), cb(cb_part, f32, 4096, 4), cb(cb_recv, f32, recv, 1)]
        sems = [ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, cores, 0) for i in range(SEM, SEM + 1 + fast)]
        io = [logits, vals] if packed else [logits, vals, idx]
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs))

    def combine(self, out, mesh):
        """The devices' (value, index) combined on device: [1, 1, rows, 1] FLOAT32 global token ids, the same on every
        device (the host combine's choice: padded vocabulary columns excluded, ties to the first device)."""
        D = mesh.get_num_devices()
        if not hasattr(self, "offsets"):
            rep = ttnn.ReplicateTensorToMesh(mesh)
            put = lambda t: ttnn.from_torch(
                t, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep
            )
            self.offsets = put((torch.arange(D) * self.per_dev).float().reshape(1, 1, 1, D))
        vals, idxs = out
        g = []
        for t in (vals, idxs):
            f = ttnn.typecast(t, ttnn.float32) if t.dtype != ttnn.float32 else ttnn.clone(t)
            g.append(
                ttnn.all_gather(
                    f, dim=3, cluster_axis=1, num_links=1, topology=ttnn.Topology.Linear,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
            )  # fmt: skip
            f.deallocate(True)
        v, gi = g
        gi = ttnn.add(gi, self.offsets, output_tensor=gi)
        pad = ttnn.ge(gi, float(self.vocab))
        v = ttnn.where(pad, -1e30, v, output_tensor=v)
        pad.deallocate(True)
        best = ttnn.max(v, dim=-1, keepdim=True)
        hit = ttnn.eq(v, best)
        v.deallocate(True)
        best.deallocate(True)
        cand = ttnn.where(hit, gi, 1e9)
        hit.deallocate(True)
        gi.deallocate(True)
        tok = ttnn.min(cand, dim=-1, keepdim=True)
        cand.deallocate(True)
        return tok

    @staticmethod
    def read(tok):
        """Host copy of combine()'s token ids (device 0's)."""
        return ttnn.to_torch(ttnn.get_device_tensors(tok)[0]).reshape(-1).long().tolist()

    def host(self, out):
        vals, idxs = out
        v = torch.stack([ttnn.to_torch(t).float().reshape(-1) for t in ttnn.get_device_tensors(vals)])
        i = torch.stack([ttnn.to_torch(t).long().reshape(-1) for t in ttnn.get_device_tensors(idxs)])
        gi = i + torch.arange(v.shape[0])[:, None] * self.per_dev
        v = torch.where(gi < self.vocab, v, torch.full_like(v, -1e30))
        best = v.argmax(0)  # the first device with the maximum
        return gi[best, torch.arange(v.shape[1])].tolist()


class _Gathered(tuple):
    """_LaneSample.gather()'s lists; .rows: the real row count (padding rows may follow it)."""

    rows = None


class _LaneSample:
    """DFLASH_SAMPLE on the lanes: temperature / top-k / top-p verify draws instead of the argmax. device(): each
    device's top K = 32 logits per row (ttnn.topk over its vocabulary columns); sample(): the devices' lists
    all-gathered and one core per 32-row tile draws each row's token (fused_decode/kernels/lane_sample.cpp, the integer
    sampler of argmax_merge.cpp SAMPLE) -> [1, 1, rows, 1] FLOAT32 global ids, the combine's format and placement (the
    same on every device). The global top-32 is within the devices' top-32 lists. Row r = (step r / U, user r % U)
    draws with user r % U's [seed, inv_temp Q16, top_k, top_p Q16] (params: [1, 4 U] UINT32, host-written) at the
    position pos_rows[r] (its input token's position: each position commits once, so the draw is exact)."""

    K = 32
    FOLD_STOP = 0  # (bench only: _fold returns after stage 1 (fold) or 2 (+ topk))

    def __init__(self, per_dev, vocab):
        self.per_dev, self.vocab = per_dev, vocab

    def device(self, logits):
        """Each device's top 2 K candidates per row: ttnn.topk takes its multi-core path only at power-of-two widths
        (50272 columns: 6.6 ms single-core vs 0.30 ms at 32768), so the columns go in as two rows of H = 32768 (the
        tail padded with -inf) in one BF16 topk (BF16: its BFP8 output loses bits) -> ([rows, 2 K] FP32 values,
        [rows, 2 K] FP32 device-local column indices)."""
        mesh = logits.device()
        R, W = logits.shape[-2], logits.shape[-1]
        if FOLD and W > 32768:
            return self._fold(logits, R, W, FOLD)
        x = None if RESTACK and (1 << (W - 1).bit_length()) != W else ttnn.typecast(logits, ttnn.bfloat16)
        H = 1 << (W - 1).bit_length()
        if H == W:  # (a power of two: one row each)
            v, i = ttnn.topk(x, self.K, dim=-1, largest=True, sorted=True)
            x.deallocate(True)
            return tuple(ttnn.typecast(t, ttnn.float32) for t in (v, i))
        H //= 2
        assert H < W <= 2 * H and H <= 32768, W
        if not hasattr(self, "_c"):
            self._c = {}
        if R not in self._c:  # (persistent: allocated by the first, eager, pass)
            rep = ttnn.ReplicateTensorToMesh(mesh)
            neg = ttnn.from_torch(torch.full((1, 1, R, 2 * H - W), -1.0e30), dtype=ttnn.bfloat16,
                                  layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep)  # fmt: skip
            off = ttnn.from_torch(torch.cat([torch.zeros(1, 1, R, self.K), torch.full((1, 1, R, self.K), float(H))], -1),
                                  dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep)  # fmt: skip
            self._c[R] = (neg, off)
        neg, off = self._c[R]
        if RESTACK:
            st = self._restack(logits, R, W, H)
            v, i = ttnn.topk(st, self.K, dim=-1, largest=True, sorted=True)
            return self._post(v, i, R, off)
        a = ttnn.slice(x, [0, 0, 0, 0], [1, 1, R, H])
        b = ttnn.slice(x, [0, 0, 0, H], [1, 1, R, W])
        x.deallocate(True)
        b2 = ttnn.concat([b, neg], dim=-1)
        b.deallocate(True)
        st = ttnn.concat([a, b2], dim=-2)  # [2 R, H]: rows 0 .. R - 1 the head, R .. 2 R - 1 the tail
        a.deallocate(True)
        b2.deallocate(True)
        v, i = ttnn.topk(st, self.K, dim=-1, largest=True, sorted=True)
        st.deallocate(True)
        return self._post(v, i, R, off)

    def _post(self, v, i, R, off):
        """topk's [2 R, K] head / tail lists -> ([R, 2 K] FP32 values, [R, 2 K] FP32 device-local column indices)."""
        out = []
        for t, o in ((v, None), (i, off)):
            f = ttnn.typecast(t, ttnn.float32)
            t.deallocate(True)
            h = [ttnn.slice(f, [0, 0, 0, 0], [1, 1, R, self.K]), ttnn.slice(f, [0, 0, R, 0], [1, 1, 2 * R, self.K])]
            f.deallocate(True)
            c = ttnn.concat(h, dim=-1)  # [R, 2 K]
            for y in h:
                y.deallocate(True)
            if o is not None:
                c = ttnn.add(c, o, output_tensor=c)  # (the tail's columns from H)
            out.append(c)
        return tuple(out)

    def _fold(self, logits, R, W, F):
        """DFLASH_SAMPLE_FOLD: (values, columns) [R, K] FP32, each row's exact top K = 32 over this device's columns
        (ties at equal values: which tied columns are kept is topk's choice, as with the stacked path)."""
        from ..fused_decode.boundary import KERNEL_DIR

        mesh = logits.device()
        H = (1 << (W - 1).bit_length()) // F
        F = -(-W // H)  # (the groups that exist: e.g. W 50272, F 8 -> H 8192, 7 groups; the kernels take this count)
        assert 2 <= F <= 8 and H * (F - 1) < W <= H * F and W % TILE == 0 and H >= TILE, (W, F)
        RT, NT, HT = R // TILE, W // TILE, H // TILE
        if not hasattr(self, "_fb"):
            self._fb = {}
        if R not in self._fb:  # (persistent: the BF16 logits and the folded input)
            rep = ttnn.ReplicateTensorToMesh(mesh)
            mk = lambda w: ttnn.from_torch(torch.zeros(1, 1, R, w), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                           device=mesh, mesh_mapper=rep)  # fmt: skip
            self._fb[R] = (
                None if NOX16 else mk(W),
                ttnn.from_torch(
                    torch.zeros(1, 1, SEG * R, H // SEG),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=mesh,
                    mesh_mapper=rep,
                )
                if SEG
                else mk(H),
            )
        x16, y = self._fb[R]
        xsrc = logits if NOX16 else x16  # (the fetch's candidate source)
        xw = y if NOX16 else x16  # (NOX16: the writer's x16 accessor unused)
        fdef = [("NOX16", "1")] if NOX16 else []
        if SEG:
            assert 2 <= SEG <= 8 and HT % SEG == 0 and (H // SEG) % TILE == 0, (SEG, H)
        wdef = fdef + ([("SEG", str(SEG)), ("SEG_RT", str(RT))] if SEG else [])
        pb = {ttnn.bfloat8_b: 1088, ttnn.bfloat16: 2048}[logits.dtype]
        grid = mesh.compute_with_storage_grid_size()
        ncore = grid.x * grid.y
        allc = [ttnn.CoreCoord(xx, yy) for yy in range(grid.y) for xx in range(grid.x)]
        # 1. fold: one program over the positions (rt, ct < HT)
        P = RT * HT
        n = min(ncore, P)
        core_list = allc[:n]
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in core_list])
        ra = ttnn.RuntimeArgs()
        for k, c in enumerate(core_list):
            ra[c.x][c.y] = [P * k // n, P * (k + 1) // n]
        cb_in, cb_x, cb_y = 0, 1, 2
        dm = ttnn.DataMovementConfigDescriptor
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "lane_fold_reader.cpp"), core_ranges=cores,
                compile_time_args=[cb_in, pb, NT, HT, F] + ttnn.TensorAccessorArgs(logits).get_compile_time_args(),
                runtime_args=ra, common_runtime_args=[logits.buffer_address()],
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "lane_fold_writer.cpp"), core_ranges=cores,
                compile_time_args=[cb_x, cb_y, NT, HT, F] + ttnn.TensorAccessorArgs(xw).get_compile_time_args()
                + ttnn.TensorAccessorArgs(y).get_compile_time_args(),
                runtime_args=ra, common_runtime_args=[xw.buffer_address(), y.buffer_address()],
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1), defines=wdef,
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "lane_fold_compute.cpp"), core_ranges=cores,
                compile_time_args=[cb_in, cb_x, cb_y, NT, HT, F], runtime_args=ra,
                config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=False,
                                                    math_approx_mode=False), defines=fdef,
            ),
        ]  # fmt: skip
        fmt = lambda i, dt, ps, k: ttnn.CBDescriptor(total_size=k * ps, core_ranges=cores, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=ps)])  # fmt: skip
        cbs = [
            fmt(cb_in, logits.dtype, pb, 2 * F),
            fmt(cb_x, ttnn.bfloat16, 2048, F),
            fmt(cb_y, ttnn.bfloat16, 2048, 2),
        ]
        ttnn.generic_op(
            [logits, y] if NOX16 else [logits, x16, y], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
        )
        if self.FOLD_STOP == 1:
            return (y,)
        # 2. topk over the folded row: the top-32 positions
        v, i = ttnn.topk(y, self.K, dim=-1, largest=True, sorted=True)
        if not SEG:  # (SEG: the fetch merges the segments by value)
            v.deallocate(True)
        if i.dtype != ttnn.uint16:
            i2 = ttnn.typecast(i, ttnn.uint16)
            i.deallocate(True)
            i = i2
        if self.FOLD_STOP == 2:
            return (i,)
        # 3. fetch: each row's 32 F candidates -> its exact top 32 (rows over cores, as the sampler)
        if MERGE:  # ([R, 2 K]: row tile rt's values in tile 2 rt, its columns in tile 2 rt + 1)
            assert self.K == TILE
            vals = ttnn.empty([1, 1, R, 2 * self.K], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh,
                              memory_config=ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
            cols = vals
        else:
            vals = ttnn.empty([1, 1, R, self.K], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh,
                              memory_config=ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
            cols = ttnn.empty([1, 1, R, self.K], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh,
                              memory_config=ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
        cap = ncore * (2 if TWO_RISC else 1)
        rpc = next(r for r in (1, 2, 4, 8, 16, 32) if RT * (TILE // r) <= cap)
        units = [(t, r0, r0 + rpc) for t in range(RT) for r0 in range(0, TILE, rpc)]
        io = [i, xsrc, vals, cols] + ([v] if SEG else [])
        ct = [0, NT, H, W, F]
        for t in io:
            ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        fdefs = ([("MERGE", "1")] if MERGE else []) + ([("SRC_BFP8", "1")] if xsrc.dtype == ttnn.bfloat8_b else [])
        if SEG:
            fdefs += [("SEG", str(SEG)), ("SEG_RT", str(RT)), ("SEG_HS", str(H // SEG))]
        size = 64 + 2048 + 32 * F * 128 + 2 * 4096 + 32 * 8 + 32 * F * 4 + 128
        mk_k = lambda cores, ra, proc, noc, cbi: ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "lane_fold_fetch.cpp"), core_ranges=cores, compile_time_args=[cbi] + ct[1:],
            runtime_args=ra, common_runtime_args=[t.buffer_address() for t in io],
            config=dm(processor=proc, noc=noc), defines=fdefs,
        )  # fmt: skip
        mk_c = lambda cores, cbi: ttnn.CBDescriptor(total_size=size, core_ranges=cores, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=cbi, data_format=ttnn.float32, page_size=size)])  # fmt: skip
        kernels, cbs = _risc_split(units, allc, mk_k, mk_c)
        ttnn.generic_op(
            [t for k, t in enumerate(io) if not (MERGE and k == 3)],
            ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs),
        )
        i.deallocate(True)
        if SEG:
            v.deallocate(True)
        return (vals,) if MERGE else (vals, cols)

    def _restack(self, logits, R, W, H):
        """DFLASH_SAMPLE_RESTACK: the logits (BFP8 / BF16) -> a persistent [2 R, H] BF16 topk input in one program
        (kernels/lane_restack_*: unpack, pack BF16, tile (rt, ct >= H / 32) written to row tile RT + rt), in place of
        typecast + 2 slices + 2 concats; the tail's padding columns are -inf from the allocation."""
        from ..fused_decode.boundary import KERNEL_DIR

        mesh = logits.device()
        if not hasattr(self, "_st"):
            self._st = {}
        if R not in self._st:  # (persistent: allocated and padded by the first, eager, pass)
            self._st[R] = ttnn.from_torch(torch.full((1, 1, 2 * R, H), -1.0e30), dtype=ttnn.bfloat16,
                                          layout=ttnn.TILE_LAYOUT, device=mesh,
                                          mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip
        st = self._st[R]
        RT, NT, HT = R // TILE, W // TILE, H // TILE
        assert W % TILE == 0
        pb = {ttnn.bfloat8_b: 1088, ttnn.bfloat16: 2048}[logits.dtype]
        grid = mesh.compute_with_storage_grid_size()
        P = RT * NT
        n = min(grid.x * grid.y, P)
        core_list = [ttnn.CoreCoord(x, y) for y in range(grid.y) for x in range(grid.x)][:n]
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in core_list])
        rd, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for k, c in enumerate(core_list):
            p0, p1 = P * k // n, P * (k + 1) // n
            rd[c.x][c.y] = [p0, p1]
            cp[c.x][c.y] = [p1 - p0]
        cb_in, cb_out = 0, 1
        dm = ttnn.DataMovementConfigDescriptor
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "lane_restack_reader.cpp"), core_ranges=cores,
                compile_time_args=[cb_in, pb] + ttnn.TensorAccessorArgs(logits).get_compile_time_args(),
                runtime_args=rd, common_runtime_args=[logits.buffer_address()],
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "lane_restack_writer.cpp"), core_ranges=cores,
                compile_time_args=[cb_out, NT, HT, RT] + ttnn.TensorAccessorArgs(st).get_compile_time_args(),
                runtime_args=rd, common_runtime_args=[st.buffer_address()],
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "lane_restack_compute.cpp"), core_ranges=cores,
                compile_time_args=[cb_in, cb_out], runtime_args=cp,
                config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=False,
                                                    math_approx_mode=False),
            ),
        ]  # fmt: skip
        cbs = [
            ttnn.CBDescriptor(total_size=2 * pb, core_ranges=cores,
                              format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cb_in, data_format=logits.dtype,
                                                                          page_size=pb)]),
            ttnn.CBDescriptor(total_size=2 * 2048, core_ranges=cores,
                              format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cb_out, data_format=ttnn.bfloat16,
                                                                          page_size=2048)]),
        ]  # fmt: skip
        ttnn.generic_op([logits, st], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
        return st

    @staticmethod
    def param_words(samp):
        """samp: per user (seed, temperature, top_k, top_p) -> 4 UINT32 words each (greedy: top_k 1; top_k above 32 or
        unrestricted: 32, dflash/argmax.py sample_top_k)."""
        from . import argmax as _argmax_mod

        w = []
        for seed, t, k, p in samp:
            greedy = t is None or t <= 0.0 or k == 1
            k = 1 if greedy else _argmax_mod.sample_top_k(k)
            inv = 65536 if greedy else max(1, min(round(65536.0 / t), 0x7FFFFFFF))
            pq = 65536 if p is None or p >= 1.0 else max(1, round(p * 65536.0))
            w += [int(seed) & 0x7FFFFFFF, inv, k, pq]
        return w

    GATHER_ROWS = 256  # (every lane / drafter candidate list is padded to this many rows before its all-gather)

    @classmethod
    def gather(cls, out):
        """The devices' candidate lists ([R, K] each) all-gathered: ([R', D K] FP32 values, [R', D K] FP32 indices),
        R' = GATHER_ROWS (zero rows after the R real ones) when R is below it. One all-gather shape for all lanes and
        the drafter: each new ttnn.all_gather program keeps its semaphores in the 16 KB L1_SMALL for good, and the
        per-R shapes left too little of it for batched prefill's warmup at T > 0. The result's .rows is R: sample()
        never reads the padding rows."""
        R = out[0].shape[-2]
        pad = R < cls.GATHER_ROWS
        if pad:
            out = [ttnn.pad(t, padding=[(0, 0), (0, 0), (0, cls.GATHER_ROWS - R), (0, 0)], value=0.0) for t in out]
        g = _Gathered(ttnn.all_gather(t, dim=3, cluster_axis=1, num_links=1, topology=ttnn.Topology.Linear,
                                      memory_config=ttnn.DRAM_MEMORY_CONFIG) for t in out)  # fmt: skip
        if pad:
            for t in out:
                t.deallocate(True)
        g.rows = R
        return g

    DRAFT_SALT = 0x2545F491  # (the drafter's draws: a stream of their own)

    def sample(self, g, mesh, pos_rows, params, users, rows=None, row0=0, salt=0, lev=None, tree=None):
        """g: gather()'s lists for output rows row0 .. row0 + R - 1 -> [1, 1, rows, 1] FLOAT32 draws (rows below row0:
        0). lev (DFLASH_SAMPLE_LEV): (the drafter's gathered lists for output rows drow0 .., drow0, enc [1, rows]
        UINT32: each row's proposed draft | 1 << 20 for a lookup draft): rows verifying drafter-sampled drafts take
        Leviathan's accept / residual (kernels/lane_sample.cpp LEV). tree (DFLASH_LANE_TREE): "draft" (the drafter's
        draws: TREE_DRAFT, a [1, 1, rows, 32] output with the siblings / gate in columns 1, 2), or with lev the block
        attention's user-major positions carrying the tree flags (LANE_TREE: tree users' rows verified as tree nodes;
        pos_rows: the logical positions)."""
        from ..fused_decode.boundary import KERNEL_DIR

        lrows, width = getattr(g, "rows", None) or g[0].shape[-2], g[0].shape[-1]
        rows = rows or row0 + lrows
        assert rows % TILE == 0 and width % TILE == 0 and row0 % TILE == 0 and rows % users == 0, (rows, width, row0)
        merged = len(g) == 1  # (DFLASH_SAMPLE_MERGE: [values | columns] tile pairs per device, one tensor)
        nrt, nct = rows // TILE, width // (2 * TILE if merged else TILE)
        K = width // mesh.get_num_devices() // (2 if merged else 1)  # (candidates per device)
        if merged:
            assert K == TILE, width
            g = (g[0], g[0])
        tree_draft = isinstance(tree, str)
        assert not tree_draft or (tree == "draft" and lev is None)
        tok = ttnn.empty([1, 1, rows, TILE if tree_draft else 1], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                         device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
        grid = mesh.compute_with_storage_grid_size()
        # rows per core: the RISC-bound per-row work (list merge, weights, draw: ~38 us a row) over as many cores as
        # the grid has (DFLASH_SAMPLE_RPC caps it; 32: one core per row tile)
        ncore = grid.x * grid.y
        cap = ncore * (2 if TWO_RISC else 1)
        rpc = int(os.environ.get("DFLASH_SAMPLE_RPC", "0")) or next(r for r in (1, 2, 4, 8, 16, 32)
                                                                      if nrt * (TILE // r) <= cap)  # fmt: skip
        units = [(t, r0, r0 + rpc) for t in range(nrt) for r0 in range(0, TILE, rpc)]
        allc = [ttnn.CoreCoord(x, y) for y in range(grid.y) for x in range(grid.x)]
        drow0, dlrows = (lev[1], getattr(lev[0], "rows", None) or lev[0][0].shape[-2]) if lev is not None else (0, 0)
        ct = [nct, users, self.per_dev, self.vocab, rows, K, 0, rows // users, row0, drow0, lrows, dlrows]
        io = [g[0], g[1], pos_rows, params, tok]
        encin = lev is not None and len(lev) == 4  # ((dg, drow0, d_tok, look): ENC_IN, the kernel builds enc)
        if lev is not None:
            dg = lev[0]
            assert (len(dg) == 1) == merged and dg[0].shape[-1] == width
            io += [dg[0], dg[-1]] + list(lev[2:])
        if tree is not None and not tree_draft:  # (LANE_TREE: the flags, common arg 8)
            assert lev is not None and not encin, "lane tree verify: LEV with the enc tensor"
            io.append(tree)
        for t in io:
            ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        al = lambda n: (n + 63) // 64 * 64
        size = 64 + 2 * 4096 + al(rows * 4) + al(users * 16) + 4096 + 32 * 32 * 8 + 384 + 256  # (+ packed words)
        if lev is not None:
            size += al(rows * 4) + 32 * 32 * 8 + 384 + 512  # (+ lev_row's q table)
        if tree is not None and not tree_draft:
            size += al(rows * 4) + 64  # (+ the tree flags)
        defines = [("SEED_SALT", f"{salt}u")] if salt else []
        if lev is not None:
            defines.append(("LEV", "1"))
        if encin:
            defines.append(("ENC_IN", "1"))
        if merged:
            defines.append(("MERGE", "1"))
        if tree_draft:
            defines += [("TREE_DRAFT", "1"), ("TREE_GATE", f"{int(round(LANE_TREE_GATE * 65536))}ull")]
        elif tree is not None:
            defines.append(("LANE_TREE", "1"))
        from .argmax import LEV_QSCALE  # (DFLASH_LEV_QTEMP: the drafter's draws and the verify's q, same scale)

        if LEV_QSCALE and salt == self.DRAFT_SALT:
            defines.append(("QSCALE_MAIN", f"{LEV_QSCALE}u"))
        if LEV_QSCALE and lev is not None:
            defines.append(("LEV_QSCALE", f"{LEV_QSCALE}u"))
        cargs = [t.buffer_address() for t in io[:4]] + [tok.buffer_address()] + [t.buffer_address() for t in io[5:]]
        mk_k = lambda cores, ra, proc, noc, cbi: ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "lane_sample.cpp"), core_ranges=cores,
            compile_time_args=ct[:6] + [cbi] + ct[7:], runtime_args=ra, common_runtime_args=cargs,
            config=ttnn.DataMovementConfigDescriptor(processor=proc, noc=noc), defines=defines,
        )  # fmt: skip
        mk_c = lambda cores, cbi: ttnn.CBDescriptor(total_size=size, core_ranges=cores, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=cbi, data_format=ttnn.float32, page_size=size)])  # fmt: skip
        kernels, cbs = _risc_split(units, allc, mk_k, mk_c)
        io_ = []  # (the output last; each tensor once: MERGE passes one tensor as values and indices)
        for t in io[:4] + io[5:]:
            if not any(t is x for x in io_):
                io_.append(t)
        io_.append(tok)
        ttnn.generic_op(io_, ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
        return tok


class BatchedKVWrite:
    """Every user's block rows (rotated K / V heads in the prefill layout [1, kv_heads, rows, 64], L1 interleaved) ->
    the users' paged BF16 (drafter) or BFP8_b (target) caches, one core per user (fused_decode/kernels/b32_kv_write.cpp: K on BRISC, V on NCRISC),
    one or several layers per program: replaces the 8 per-step head splits + paged_fused_update_cache calls."""

    def __init__(self, mesh, users, block, kv_heads, head_dim, block_size, head_split=False):
        """head_split: one core per (user, kv head) (the BFP8 path's row packing is RISC-bound: 35 us per layer on one
        core per user)."""
        self.mesh, self.users, self.block = mesh, users, block
        self.kv_heads, self.head_tiles, self.block_size = kv_heads, head_dim // TILE, block_size
        self.hpc = 1 if head_split else kv_heads  # kv heads per core
        grid = mesh.compute_with_storage_grid_size()
        n = users * kv_heads // self.hpc
        # more (user, head) units than cores (more than 32 users): consecutive units per core
        self.max_cores = min(grid.x * grid.y, 100)
        n = min(n, self.max_cores)
        self.core_list = [ttnn.CoreCoord(x, y) for y in range(grid.y) for x in range(grid.x)][:n]
        self.cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in self.core_list])
        # (par_split, DFLASH_LOOK2: the even users' rows, then the odd users' in a second program: a row's two slots
        # are adjacent users whose blocks may share a cache tile, which two cores must not patch at once)
        self.par_split, self._par = False, None

    def _n_users(self):
        return self.users if self._par is None else (self.users - self._par + 1) // 2

    def _par_defines(self):
        return [] if self._par is None else [("KV_PAR", str(self._par))]

    def _units(self, hpc):
        """Per core of core_list: (u0, u1, h_lo, h_hi): users [u0, u1) of kv heads [h_lo, h_hi)."""
        per = self.kv_heads // hpc
        nu = self._n_users()
        n_units = nu * per
        if n_units <= len(self.core_list):
            return [(i // per, i // per + 1, (i % per) * hpc, (i % per) * hpc + hpc) for i in range(n_units)]
        # every head per core, users split evenly
        n = len(self.core_list)
        return [(nu * i // n, nu * (i + 1) // n, 0, self.kv_heads) for i in range(n)]

    def __call__(self, ks, vs, caches, pos_ui, page_table, src_head_stride=0):
        """ks / vs: per layer [1, kv_heads, rows, hd]; caches: per layer (k_cache, v_cache). src_head_stride: ks / vs
        are one tensor each for all layers, layer l's heads from head l src_head_stride."""
        if self.par_split and self._par is None:
            for par in (0, 1):
                self._par = par
                try:
                    self(ks, vs, caches, pos_ui, page_table, src_head_stride)
                finally:
                    self._par = None
            return
        from ..fused_decode.boundary import KERNEL_DIR

        n = len(caches)
        k0, v0 = caches[0]
        if k0.dtype == ttnn.bfloat8_b and n == 1 and self.hpc == 1 and not src_head_stride:
            return self._call_pack(ks[0], vs[0], k0, v0, pos_ui, page_table)
        ct = [0, self.block, self.kv_heads, self.head_tiles, self.block_size, page_table.shape[-1] * 4, self.users]
        for t in (k0, v0, pos_ui, page_table, ks[0]):
            ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        rt = ttnn.RuntimeArgs()
        more = [a for l in range(1, n) for a in (caches[l][0].buffer_address(), caches[l][1].buffer_address(),
                                                  ks[l].buffer_address(), vs[l].buffer_address())]  # fmt: skip
        units = self._units(self.hpc)
        cores = self.core_list[: len(units)]
        for c, (u0, u1, h0, h1) in zip(cores, units):
            arg0 = u0 | (u1 << 10) | (h0 << 20) | (h1 << 26)
            rt[c.x][c.y] = [arg0, ks[0].buffer_address(), vs[0].buffer_address(), k0.buffer_address(),
                            v0.buffer_address(), pos_ui.buffer_address(), page_table.buffer_address()] + more  # fmt: skip
        defines = ([("KV_LAYERS", str(n))] if n > 1 else []) + self._par_defines()
        if src_head_stride:
            defines.append(("KV_SRC_HSTRIDE", str(src_head_stride)))
        bf8 = k0.dtype == ttnn.bfloat8_b  # the target's cache: rows packed to BFP8_b in the kernel
        if bf8:
            defines.append(("KV_BF8", "1"))
        core_set = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "b32_kv_write.cpp"),
                core_ranges=core_set,
                compile_time_args=ct,
                runtime_args=rt,
                config=ttnn.DataMovementConfigDescriptor(
                    processor=(ttnn.DataMovementProcessor.RISCV_0, ttnn.DataMovementProcessor.RISCV_1)[sel],
                    noc=(ttnn.NOC.NOC_0, ttnn.NOC.NOC_1)[sel],
                ),
                defines=[("KV_SEL", str(sel))] + defines,
            )
            for sel in (0, 1)
        ]
        tile_bytes = 1088 if bf8 else 2048
        stage = 2 * n * self.block * self.kv_heads * self.head_tiles * 64 if bf8 else 0
        scratch = 512 + n * 2 * 2 * self.kv_heads * self.head_tiles * tile_bytes + stage
        cb = ttnn.CBDescriptor(
            total_size=scratch,
            core_ranges=core_set,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=scratch)],
        )
        io = [pos_ui, page_table] + [t for l in range(n) for t in (ks[l], vs[l], caches[l][0], caches[l][1])]
        io = [t for i, t in enumerate(io) if all(t is not u for u in io[:i])]
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=[cb]))

    def joint(self, qk, v0, v1, cache, pos_ui, page_table, k_head0):
        """The pack path from nlp_create_qkv_heads(num_heads = q + kv heads, num_kv_heads = 1)'s split: K = heads
        k_head0 .. of qk (Q and K rotated by one RoPE op), V heads 0 / 1 = the one-head tensors v0 / v1."""
        assert self.kv_heads == 2 and self.hpc == 1
        if self.par_split and self._par is None:
            for par in (0, 1):
                self._par = par
                try:
                    self._call_pack(qk, v0, cache[0], cache[1], pos_ui, page_table, joint=(v1, k_head0))
                finally:
                    self._par = None
            return
        self._call_pack(qk, v0, cache[0], cache[1], pos_ui, page_table, joint=(v1, k_head0))

    def _call_pack(self, k, v, k_cache, v_cache, pos_ui, page_table, joint=None):
        """The BFP8_b caches with the packing on the compute core (fused_decode/kernels/b32_kv_write_pack*.cpp: the
        RISC-V row packing took ~15 of b32_kv_write.cpp's ~20 us per layer). One layer, one core per (user, kv head)."""
        from ..fused_decode.boundary import KERNEL_DIR

        cb_scr, cb_old, cb_new, cb_mask, cb_out = 0, 1, 3, 5, 6  # (old / new / out: K at the index, V at index + 1)
        ct = [cb_scr, self.block, self.kv_heads, self.head_tiles, self.block_size, page_table.shape[-1] * 4,
              self.users, cb_old, cb_new, cb_mask, cb_out]  # fmt: skip
        for t in (k_cache, v_cache, pos_ui, page_table, k):
            ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        rt, rtc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        P = self._n_users() * self.kv_heads  # (user, kv head) pairs p = u kv_heads + h, consecutive ranges per core
        nc = min(P, len(self.core_list))
        cores = self.core_list[:nc]
        for i, c in enumerate(cores):
            p0, p1 = P * i // nc, P * (i + 1) // nc
            rt[c.x][c.y] = [p0 | (p1 << 16), k.buffer_address(), v.buffer_address(), k_cache.buffer_address(),
                            v_cache.buffer_address(), pos_ui.buffer_address(), page_table.buffer_address()]  # fmt: skip
            if joint is not None:
                rt[c.x][c.y].append(joint[0].buffer_address())
            rtc[c.x][c.y] = [p1 - p0]
        core_set = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
        dm = [
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "b32_kv_write_pack.cpp"), core_ranges=core_set, compile_time_args=ct,
                runtime_args=rt,
                config=ttnn.DataMovementConfigDescriptor(
                    processor=(ttnn.DataMovementProcessor.RISCV_0, ttnn.DataMovementProcessor.RISCV_1)[sel],
                    noc=(ttnn.NOC.NOC_0, ttnn.NOC.NOC_1)[sel],
                ),
                defines=[("KV_SEL", str(sel))] + ([("KV_QK_JOINT", str(joint[1]))] if joint is not None else [])
                + self._par_defines(),
            )
            for sel in (0, 1)
        ]  # fmt: skip
        comp = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "b32_kv_write_pack_compute.cpp"), core_ranges=core_set,
            compile_time_args=[cb_old, cb_new, cb_mask, cb_out, self.head_tiles], runtime_args=rtc,
            config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True,
                                                math_approx_mode=False),
        )  # fmt: skip
        n = 2 * self.head_tiles  # tiles per kv at most (2 groups)

        def cb(i, dtype, page, pages):
            return ttnn.CBDescriptor(total_size=page * pages, core_ranges=core_set,
                                     format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=dtype,
                                                                                 page_size=page)])  # fmt: skip

        bf8, bf16 = ttnn.bfloat8_b, ttnn.bfloat16
        cbs = [cb(cb_scr, bf16, 512, 1), cb(cb_old, bf8, 1088, n), cb(cb_old + 1, bf8, 1088, n), cb(cb_new, bf16, 2048, n),
               cb(cb_new + 1, bf16, 2048, n), cb(cb_mask, bf16, 2048, 2), cb(cb_out, bf8, 1088, n),
               cb(cb_out + 1, bf8, 1088, n)]  # fmt: skip
        io = [pos_ui, page_table, k, v, k_cache, v_cache] + ([joint[0]] if joint is not None else [])
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=dm + [comp], semaphores=[], cbs=cbs))


def _gu_joint(gT, uT, D, gx):
    """[K, D I] gate / up weights -> [K, 2 D I], per device d and core column j the gate columns of block j then the up
    ones (I / gx columns each)."""
    I = gT.shape[1] // D
    w = I // gx
    return torch.cat(
        [torch.cat([gT[:, d * I + j * w : d * I + (j + 1) * w], uT[:, d * I + j * w : d * I + (j + 1) * w]], dim=1)
         for d in range(D) for j in range(gx)], dim=1)  # fmt: skip


# DFLASH_DRAFT_GU_WIDE=<ncores> (20 / 30 / 60; unset: off): the joint gate / up weights in ncores column blocks
# (_gu_joint), passes of at most GU_WIDE_ROWS rows run the joint matmul 1D (in0 multicast) into width shards on ncores
# cores ([rows, 2 k tiles] each, k = I / 32 / ncores) and silu * up on those cores; larger passes keep the 10-column
# grid (draft_silu_mul_compute.cpp SM_GRP reads the k-tile groups), same act bits
GU_WIDE = int(os.environ.get("DFLASH_DRAFT_GU_WIDE", "0"))
GU_WIDE_ROWS = 64


def _qkv_rope(mesh, trans, qkv, cos, sin, na, nb, rope_heads, headnorm=None):
    """A QKV projection [1, 1, rows, heads 64] -> its heads in three heads-layout tensors (heads 0 .. na - 1, the next
    nb, the rest), heads < rope_heads rotated (rotary_embedding_llama's prefill mode, the rotation tile trans), in one
    program (fused_decode/kernels/qkv_rope_*.cpp): one core per (32-row tile, 2 heads). headnorm = (gq, gk, nq, eps):
    the rotated heads RMS-normed per head first (heads < nq with the weight tiles gq [1, 1, 32, 64], the others gk), as
    ttnn.rms_norm on the heads layout."""
    from ..fused_decode.boundary import KERNEL_DIR

    rows, nt = qkv.shape[-2], qkv.shape[-1] // TILE
    heads, hd = nt // 2, 2 * TILE
    hpc = 2
    gx = heads // hpc
    gy, mpc = _row_grid(rows)  # (mpc row tiles per core: QR_MPC)
    assert gx * hpc == heads and gx <= 11
    mk = lambda n: ttnn.empty([1, n, rows, hd], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                              memory_config=ttnn.L1_MEMORY_CONFIG)  # fmt: skip
    a, b, c = mk(na), mk(nb), mk(heads - na - nb)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
    cb_x, cb_cos, cb_sin, cb_t, cb_out, cb_g, cb_sc, cb_sq, cb_rs, cb_tn, cb_nrm = range(11)
    rin = [qkv, cos, sin, trans] + ([headnorm[0], headnorm[1]] if headnorm else [])
    rct = [cb_x, cb_cos, cb_sin, cb_t, hpc, nt, cb_g, cb_sc, rope_heads]
    for t in rin:
        rct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
    wct = [cb_out, hpc, na, rows // TILE, nb]
    for t in (a, b, c):
        wct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
    f32 = lambda v: struct.unpack("<I", struct.pack("<f", v))[0]
    defines = [("QR_HEADNORM", "1"), ("QR_NQ", str(headnorm[2]))] if headnorm else []
    if mpc > 1:
        defines.append(("QR_MPC", str(mpc)))
    dm = ttnn.DataMovementConfigDescriptor
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "qkv_rope_reader.cpp"), core_ranges=cores, compile_time_args=rct,
            runtime_args=[], common_runtime_args=[t.buffer_address() for t in rin], defines=defines,
            config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
        ),
        ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "qkv_rope_writer.cpp"), core_ranges=cores, compile_time_args=wct,
            runtime_args=[], common_runtime_args=[t.buffer_address() for t in (a, b, c)], defines=defines,
            config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
        ),
        ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "qkv_rope_compute.cpp"), core_ranges=cores,
            compile_time_args=[cb_x, cb_cos, cb_sin, cb_t, cb_out, hpc, rope_heads, cb_g, cb_sc, cb_sq, cb_rs, cb_tn,
                               cb_nrm, f32(1.0 / hd), f32(headnorm[3] if headnorm else 0.0)],
            runtime_args=[], defines=defines,
            config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True,
                                                math_approx_mode=False),
        ),
    ]  # fmt: skip

    def cb(i, pages, dt=ttnn.bfloat16, page=2048):
        return ttnn.CBDescriptor(total_size=page * pages, core_ranges=cores,
                                 format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt,
                                                                             page_size=page)])  # fmt: skip

    cbs = [cb(cb_x, 2 * hpc), cb(cb_cos, 2), cb(cb_sin, 2), cb(cb_t, 1), cb(cb_out, 2)]
    if headnorm:
        cbs += [cb(cb_g, 2 * hpc), cb(cb_sc, 1), cb(cb_sq, 2, ttnn.float32, 4096), cb(cb_rs, 1, ttnn.float32, 4096),
                cb(cb_tn, 2, ttnn.float32, 4096), cb(cb_nrm, 2)]  # fmt: skip
    ttnn.generic_op(rin + [a, b, c], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return a, b, c


_DLM_BF8_MIN = int(os.environ.get("DFLASH_DLM_BF8", "0") or 0) or 1 << 30


class BatchedDraft:
    """The z-lab drafter (8 layers, TP like a dense target layer) for `users` sequences, each with its own paged BF16
    K/V cache; draft and context passes over all users' rows at once."""

    def __init__(self, mesh_device, target, max_positions, users, window=None, block_size=64, cache_users=None,
                 ring=None, block=None, share=None):  # fmt: skip
        """users: the rows' users (a pass: users x block rows); cache_users: the users with a K/V cache (lanes of `users`
        each: the page table rows of a lane's users are set before its passes, BatchedDFlashRunner); ring: each user's
        cache a ring of `ring` blocks (logical block b at physical block b mod ring; with the window the drafter reads
        only the last `window` positions, add_prompt_context fills only those). share: another BatchedDraft whose
        weights and K / V caches (with their prompt context) this one uses, with its own block and users per pass."""
        from safetensors.torch import load_file

        self.mesh_device = mesh_device
        self.target = target
        self.path = draft_snapshot()
        c = load_draft_config(self.path)
        D = mesh_device.shape[1]
        self.hidden, self.hd = c["hidden_size"], c["head_dim"]
        self.nq, self.nkv = c["num_attention_heads"] // D, c["num_key_value_heads"] // D
        self.layers = c["num_hidden_layers"]
        self.eps = c["rms_norm_eps"]
        # the draft block: the last token + block - 1 masks (the checkpoint's 8, or fewer: more users per pass)
        self.block = block or c["block_size"]
        self.mask_token_id = c["dflash_config"]["mask_token_id"]
        self.target_layer_ids = c["dflash_config"]["target_layer_ids"]
        self.ctx_in = len(self.target_layer_ids) * self.hidden
        self.window = window
        self.users = users
        self.rows = users * self.block
        if share is not None:
            for k in ("fc_full", "hidden_norm", "norm", "L", "kv_joint", "kv_joint_b", "knorm_joint", "block_size",
                      "num_blocks", "ring", "user_tables", "caches", "rope", "ck", "fc_ck", "act_mc", "mm_ck", "lm_head",
                      "lm_head4", "lm_head8", "logits_dt", "argmax", "sampler"):  # fmt: skip
                setattr(self, k, getattr(share, k))
            self.lm_head = self.lm_head8 if users >= _DLM_BF8_MIN else self.lm_head4
            self.page_table = _replicate(mesh_device, self.user_tables[:users].contiguous(), ttnn.int32)
            self._setup_passes(mesh_device, users, window)
            return
        w = load_file(str(self.path / "model.safetensors"))
        mesh = mesh_device
        rep = ttnn.ReplicateTensorToMesh(mesh)

        # BFP8 weights (with the HiFi2 matmuls, mm_ck): round 27.3 -> 26.6 ms at ISL 256, 28.1 -> 27.5 at 1024, the
        # acceptance within its run-to-run spread (4.92 / 4.98 -> 4.93 / 5.01 tokens per round)
        wdt = ttnn.bfloat8_b

        def put(t, mapper=rep, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
            return ttnn.from_torch(
                t.contiguous(),
                dtype=dtype,
                layout=layout,
                device=mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=mapper,
            )

        def norm_w(t):
            return put(t.float().reshape(1, 1, -1, TILE), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)

        cols = ttnn.ShardTensorToMesh(mesh, dim=-1)
        rows = ttnn.ShardTensorToMesh(mesh, dim=-2)
        hd, nq, nkv = self.hd, self.nq, self.nkv

        def per_device(parts):
            """[q | k | v]-style row blocks: each device's slice of every part, side by side."""
            return torch.cat(
                [torch.cat([p[d * (p.shape[0] // D) : (d + 1) * (p.shape[0] // D)] for p in parts]) for d in range(D)]
            )

        # replicated: the features are replicated on every device; BFP8 (the context pass's 83 MB BF16 read: round
        # unchanged within 0.1 ms, acceptance in its spread)
        self.fc_full = put(w["fc.weight"].T, dtype=ttnn.bfloat8_b)
        self.hidden_norm = norm_w(w["hidden_norm.weight"])
        self.norm = norm_w(w["norm.weight"])
        self.L = []
        for i in range(self.layers):
            p, a, m = f"layers.{i}.", f"layers.{i}.self_attn.", f"layers.{i}.mlp."
            q = reverse_permute(w[a + "q_proj.weight"], D * nq, D * nq * hd, self.hidden)
            k = reverse_permute(w[a + "k_proj.weight"], D * nkv, D * nkv * hd, self.hidden)
            v = w[a + "v_proj.weight"]
            qb = reverse_permute(w[a + "q_proj.bias"][:, None], D * nq, D * nq * hd, 1)[:, 0]
            kb = reverse_permute(w[a + "k_proj.bias"][:, None], D * nkv, D * nkv * hd, 1)[:, 0]
            vb = w[a + "v_proj.bias"]
            g, u = w[m + "gate_proj.weight"], w[m + "up_proj.weight"]
            self.L.append(
                dict(
                    ln1=norm_w(w[p + "input_layernorm.weight"]),
                    ln2=norm_w(w[p + "post_attention_layernorm.weight"]),
                    qkv=put(per_device([q, k, v]).T, cols, dtype=wdt),
                    qkv_b=put(per_device([qb, kb, vb]).reshape(1, -1), cols),
                    k_norm=norm_w(reverse_permute_1d(w[a + "k_norm.weight"])),  # (the prompt context's K norm)
                    # (the per-head norm weights as [32, 64] tiles, every row the weights: _qkv_rope's headnorm)
                    q_norm_t=put(
                        reverse_permute_1d(w[a + "q_norm.weight"]).float()[None, :].expand(TILE, -1).contiguous()
                    ),
                    k_norm_t=put(
                        reverse_permute_1d(w[a + "k_norm.weight"]).float()[None, :].expand(TILE, -1).contiguous()
                    ),
                    o=put(w[a + "o_proj.weight"].T, rows, dtype=wdt),
                    o_b=put(w[a + "o_proj.bias"].reshape(1, -1)),
                    # gate and up as one matmul, its columns interleaved per core column of the 10 x 8 grid: core
                    # column j's 2 x 6 output tiles = gate tiles 6 j .. 6 j + 5, then the up ones of the same columns
                    gu=put(_gu_joint(g.T, u.T, D, GU_WIDE or 10), cols, dtype=wdt),
                    down=put(w[m + "down_proj.weight"].T, rows, dtype=wdt),
                )
            )
            if GU_WIDE:  # (k = I / 32 / ncores tiles per block: k must divide the 10-column grid's I / 320)
                it = g.shape[0] // D // TILE
                assert it % GU_WIDE == 0 and (it // 10) % (it // GU_WIDE) == 0, (GU_WIDE, it)
                self.L[-1]["gu_wide"] = GU_WIDE
        # the context pass's joint K / V projection for every layer: [q stubs (nkv heads per layer) | k | v], each part
        # layer-major (nlp_create_qkv_heads with L nkv heads of each), one matmul + one heads op + one norm + one
        # RoPE for the 8 layers instead of 8 of each; the per-layer k_norm weights as a per-head multiplier
        parts = [[], [], []]
        bparts = [[], [], []]
        knw = []
        for i in range(self.layers):
            a = f"layers.{i}.self_attn."
            q = reverse_permute(w[a + "q_proj.weight"], D * nq, D * nq * hd, self.hidden)
            k = reverse_permute(w[a + "k_proj.weight"], D * nkv, D * nkv * hd, self.hidden)
            v = w[a + "v_proj.weight"]
            qb = reverse_permute(w[a + "q_proj.bias"][:, None], D * nq, D * nq * hd, 1)[:, 0]
            kb = reverse_permute(w[a + "k_proj.bias"][:, None], D * nkv, D * nkv * hd, 1)[:, 0]
            vb = w[a + "v_proj.bias"]
            qh, kh = nq * hd, nkv * hd
            for j, (t, tb) in enumerate(((q, qb), (k, kb), (v, vb))):
                rows_per = qh if j == 0 else kh
                parts[j].append([t[d * rows_per : d * rows_per + kh] for d in range(D)])
                bparts[j].append([tb[d * rows_per : d * rows_per + kh] for d in range(D)])
            knw.append(reverse_permute_1d(w[a + "k_norm.weight"]).float())
        joint = torch.cat([torch.cat([parts[j][i][d] for j in range(3) for i in range(self.layers)]) for d in range(D)])
        jb = torch.cat([torch.cat([bparts[j][i][d] for j in range(3) for i in range(self.layers)]) for d in range(D)])
        self.kv_joint = put(joint.T, cols, dtype=wdt)
        self.kv_joint_b = put(jb.reshape(1, -1), cols)
        kn = torch.stack([knw[i] for i in range(self.layers) for _ in range(nkv)]).reshape(1, self.layers * nkv, 1, hd)
        self.knorm_joint = put(kn, dtype=ttnn.bfloat16)
        self.block_size = block_size
        self.num_blocks = -(-(-(-(max_positions + self.block) // block_size)) // 8) * 8  # (32-byte page-table rows)
        cache_users = cache_users or users
        self.ring = ring
        if ring:
            # the window's positions plus the block (and a block of alignment) never wrap onto each other
            assert window and ring * block_size >= window + self.block + block_size
            phys = ring
            user_tables = (torch.arange(cache_users)[:, None] * ring + torch.arange(self.num_blocks)[None] % ring).int()
        else:
            phys = self.num_blocks
            user_tables = torch.arange(cache_users * phys, dtype=torch.int32).reshape(cache_users, phys)
        self.user_tables = user_tables
        self.page_table = _replicate(
            mesh, user_tables[:users].contiguous(), ttnn.int32
        )  # row u: user u (each 32-row step)
        heads_split = ttnn.ShardTensorToMesh(mesh, dim=1)
        self.caches = []
        for _ in range(self.layers):
            z = torch.zeros(cache_users * phys, D * nkv, block_size, hd)
            self.caches.append(
                tuple(
                    ttnn.from_torch(
                        z,
                        dtype=ttnn.bfloat16,
                        layout=ttnn.TILE_LAYOUT,
                        device=mesh,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        mesh_mapper=heads_split,
                    )
                    for _ in range(2)
                )
            )
        from ..model import create_rope_setup

        # a round anchored at the last position (max_positions - 1) runs its block past it: the table covers every row
        # of that block (YaRN's cos / sin of a position do not depend on the table's length)
        rope_config = target.hf_config
        rope_len = max_positions + self.block
        if getattr(rope_config, "max_position_embeddings", 131072) < rope_len:
            rope_config = copy.copy(rope_config)
            rope_config.max_position_embeddings = -(-rope_len // 32) * 32
        self.rope = create_rope_setup(mesh, rope_config, max_local_batch_size=U32, datatype=ttnn.bfloat16)
        # all rows' Q / K norms and RoPE at once (prefill layout, per-row cos / sin); K / V written by BatchedKVWrite,
        # attention by the block-attention kernels
        self.ck = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
        )
        # the context pass's fc (compute-bound: 21 GFLOP per pass) at LoFi: round 23.0 -> 22.9 ms at ISL 256, acceptance
        # 5.02 / 5.01 tokens per round (in its spread)
        self.fc_ck = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
        )
        # the pass activations between ops in L1
        self.act_mc = ttnn.L1_MEMORY_CONFIG
        # (with BF16 weights HiFi2 / LoFi were no faster; with the BFP8 ones HiFi2 is: 26.8 -> 26.6 ms, LoFi as HiFi2)
        self.mm_ck = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
        )
        # the drafter's LM head on a BFP4 copy of the target's (unpadded, _even_lm_head) with BF8 rows: 0.89 -> 0.52 ms
        # per pass, live-like acceptance on a fixed text 3.07 (BF16 rows x BF8 weight: 3.05 / 3.10 in two runs)
        lm8 = _even_lm_head(target)
        # (DFLASH_DLM_BF8=N: passes of N or more users use the target's BF8 head itself instead of the BFP4 copy;
        # +0.13 ms per lane round, natural b8 +5.6% greedy)
        self.lm_head4 = ttnn.typecast(lm8, ttnn.bfloat4_b)
        self.lm_head8 = lm8
        self.lm_head = self.lm_head8 if users >= _DLM_BF8_MIN else self.lm_head4
        # BFP8 logits (the argmax reads them as stored; half the 26 MB BF16 write and read): round 23.3 -> 23.2 ms at
        # ISL 256, acceptance in its spread
        self.logits_dt = ttnn.bfloat8_b
        self.argmax = _Argmax(lm8.shape[-1], target.vocab_size)
        self.sampler = _LaneSample(lm8.shape[-1], target.vocab_size) if SAMPLE_LEV else None
        self._setup_passes(mesh, users, window)

    def _setup_passes(self, mesh, users, window):
        """The passes' block-dependent pieces (rows = users x block)."""
        nq, nkv, hd, block_size = self.nq, self.nkv, self.hd, self.block_size
        from ..batched_decode import sharded_norm_program_config
        from ..fused_decode.config import width_sharded_memory_config

        # the FP32 residual block sharded on 10 x 8 cores, one 32-row tile x 9 column tiles each, as the verify's: the
        # sharded norm reduces over 10 cores per row tile
        self.res_mc = _residual_mc(self.rows, self.hidden)
        self.norm_pc = sharded_norm_program_config(self.res_mc)
        # each residual add (+ the o_proj bias) and the norm after it in one program (_ResNorm, FP32 residual, FP32 norm
        # outputs as the sharded norm's); the all-reduces' outputs stay in their width shards
        self.rn = _ResNorm(mesh, self.rows, self.hidden, self.res_mc,
                           width_sharded_memory_config(mesh, self.hidden, _TPAllReduce.cores_for(self.rows), rows=self.rows))  # fmt: skip
        # (DFLASH_AR_RN=1) each all-reduce + residual add + norm in one program instead (None: off)
        self.arrn = (
            _TPAllReduceResNorm.make(mesh, self.rows, self.hidden, self.res_mc, self.rn)
            if AR_RN_WHERE in ("both", "draft")
            else None
        )  # (DFLASH_AR_RN_WHERE: diagnostic)
        self.kv_write = BatchedKVWrite(mesh, users, self.block, nkv, hd, block_size)
        # (the context pass's 8-layer write: one core per (user, kv head))
        self.kv_write_ctx = BatchedKVWrite(mesh, users, self.block, nkv, hd, block_size, head_split=True)
        # attention: block attention (b1's kernels, uniform), as many users per program as the grid holds on 1 history
        # slice each (the window bounds every core's history to ~33 chunks; 16 x 1 vs 8 x 3: round 25.0 -> 24.8 ms at ISL
        # 256, 25.8 -> 25.4 at 1024; the whole grid vs 64 cores: 256 users' round at 8K 65.9 -> 65.3 ms)
        from .block_attention import BlockAttention

        grid = mesh.compute_with_storage_grid_size()
        per = min(users, grid.x * grid.y // BlockAttention.cores_needed(nkv, self.block, 1))
        self.ba = _UserBlockAttention(
            mesh, users, self.block, nq, nkv, hd, block_size, per, 1, uniform=True, window=window or 0
        )
        for L in self.L:  # (the weights' tiles made here, not during a trace capture)
            self.rn.gamma(L["ln1"])
            self.rn.gamma(L["ln2"])
            self.rn.row_tiles(L["o_b"])
        self.rn.gamma(self.norm)

    # -- pieces ----------------------------------------------------------------------------------------------------
    def _linear(self, x, w, bias=None, ck=None):
        pc = _mm_config_256(w.shape[-2], w.shape[-1], self.rows) if x.shape[-2] == self.rows else None
        # (a pass's 256-row activations in L1; the prompt context's chunks in DRAM)
        mc = self.act_mc if x.shape[-2] == self.rows else ttnn.DRAM_MEMORY_CONFIG
        if pc is None:  # (the auto config, fixed: _matmul_config)
            pc = _matmul_config(x, w, mc.buffer_type == ttnn.BufferType.DRAM, fp32=True)
        return ttnn.linear(
            x,
            w,
            bias=bias,
            program_config=pc,
            dtype=ttnn.bfloat16,
            compute_kernel_config=ck or self.mm_ck,
            memory_config=mc,
        )

    def _gate_up(self, x, L):
        """act = silu(x W_gate) * (x W_up) [rows, I] BF16 (L1 interleaved): one joint matmul into 10 x 8 block shards and
        one silu * up program on them (fused_decode/kernels/draft_silu_mul_*.cpp)."""
        from ..fused_decode.boundary import KERNEL_DIR

        K, N2 = L["gu"].shape[-2], L["gu"].shape[-1]
        nw = L.get("gu_wide", 0)
        if nw and self.rows <= GU_WIDE_ROWS:  # (DFLASH_DRAFT_GU_WIDE: 1D, width shards [rows, 2 nh tiles] on nw cores)
            gx = 12 if nw % 12 == 0 else 10 if nw % 10 == 0 else max(d for d in range(1, 13) if nw % d == 0)
            gy, mpc, nh = nw // gx, self.rows // TILE, N2 // 2 // TILE // nw
            grid = self.mesh_device.compute_with_storage_grid_size()
            assert gx <= grid.x and gy <= grid.y, (nw, grid)
            sm_def = ([("SM_MPC", str(mpc))] if mpc > 1 else []) + [("SM_WIDE", str(gx))]
            gu_mc = ttnn.create_sharded_memory_config((self.rows, 2 * nh * TILE), ttnn.CoreGrid(x=gx, y=gy),
                                                      ttnn.ShardStrategy.WIDTH, ttnn.ShardOrientation.ROW_MAJOR,
                                                      use_height_and_width_as_shard_shape=True)  # fmt: skip
            kt = K // TILE  # (the 2D config's K chunking: the same accumulation order per output tile)
            pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy),
                in0_block_w={90: 10, 60: 12, 32: 8}.get(kt, max(d for d in range(1, 17) if kt % d == 0)),
                out_subblock_h=1, out_subblock_w=max(d for d in range(1, 5) if 2 * nh % d == 0), out_block_h=mpc,
                out_block_w=2 * nh, per_core_M=mpc, per_core_N=2 * nh, fuse_batch=True, fused_activation=None,
                mcast_in0=True,
            )  # fmt: skip
        else:
            gx = 10
            gy, mpc = _row_grid(self.rows)  # (mpc row tiles per core: SM_MPC)
            nh = N2 // 2 // TILE // gx
            sm_def = [("SM_MPC", str(mpc))] if mpc > 1 else []
            if nw and N2 // 2 // TILE // nw != nh:  # (DFLASH_DRAFT_GU_WIDE weights: k-tile gate / up groups)
                sm_def.append(("SM_GRP", str(N2 // 2 // TILE // nw)))
            gu_mc = ttnn.create_sharded_memory_config((mpc * TILE, N2 // gx), ttnn.CoreGrid(x=gx, y=gy), ttnn.ShardStrategy.BLOCK,
                                                      ttnn.ShardOrientation.ROW_MAJOR, use_height_and_width_as_shard_shape=True)  # fmt: skip
            pc = _mm_config_256(K, N2, self.rows, allow_1d=False)
        gu = ttnn.linear(x, L["gu"], program_config=pc, dtype=ttnn.bfloat16, compute_kernel_config=self.mm_ck,
                         memory_config=gu_mc)  # fmt: skip
        act = ttnn.empty([1, 1, self.rows, N2 // 2], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.mesh_device,
                         memory_config=ttnn.L1_MEMORY_CONFIG)  # fmt: skip
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
        cb_gu, cb_act = 0, 1
        dm = ttnn.DataMovementConfigDescriptor
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "draft_silu_mul_reader.cpp"), core_ranges=cores,
                compile_time_args=[cb_gu, nh], runtime_args=[], defines=sm_def,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "draft_silu_mul_writer.cpp"), core_ranges=cores,
                compile_time_args=[cb_act, nh, N2 // 2 // TILE] + ttnn.TensorAccessorArgs(act).get_compile_time_args(),
                runtime_args=[], common_runtime_args=[act.buffer_address()], defines=sm_def,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "draft_silu_mul_compute.cpp"), core_ranges=cores,
                compile_time_args=[cb_gu, cb_act, nh], runtime_args=[], defines=sm_def,
                config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True,
                                                    math_approx_mode=False),
            ),
        ]  # fmt: skip
        cbs = [
            ttnn.cb_descriptor_from_sharded_tensor(cb_gu, gu),
            ttnn.CBDescriptor(total_size=2048 * 2, core_ranges=cores,
                              format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cb_act, data_format=ttnn.bfloat16,
                                                                          page_size=2048)]),
        ]  # fmt: skip
        ttnn.generic_op([gu, act], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
        gu.deallocate(True)
        return act

    def rows_cos_sin(self, pos_rows):
        """Per-row cos / sin [1, 1, rows, hd] for positions pos_rows (device [1, rows] UINT32)."""
        out = []
        for m in (self.rope.cos_matrix, self.rope.sin_matrix):
            t = ttnn.embedding(pos_rows, m, layout=ttnn.TILE_LAYOUT)
            out.append(ttnn.reshape(t, [1, 1, self.rows, self.hd]))
        return out

    # -- prompt context ---------------------------------------------------------------------------------------------
    def use_small_hidden_norm(self):
        """The prompt context's hidden norm with a TILE-layout weight (ttnn.rms_norm then streams the row when its
        full-width circular buffers do not fit below a batch-1 DFlash runner's resident L1; rms_norm.tile_weight).
        Call before any trace capture."""
        from ..rms_norm import tile_weight

        self.small_hidden_norm = tile_weight(self.hidden_norm)

    def add_prompt_context(self, features, user, n, chunk=2048, start=0, skip=False, extra=0):
        """The prompt's context K / V (prefill-style, paged_fill_cache of block-aligned chunks). features: the target
        features of prompt positions start .. n - 1, [1, 1, >= n - start rows, ctx_in] BF16 on the device
        (TargetCapture.on_device: rows past n, and the chunk's padding up to a block, are past the prompt: the rounds
        rewrite those positions before they are read). start: a multiple of block_size, at most the first position the
        context needs (with the ring, the window's first block; else 0)."""
        mesh = self.mesh_device
        pt_host = self.user_tables[user][None]
        qw, kvw = self.nq * self.hd, self.nkv * self.hd
        assert start % self.block_size == 0, f"add_prompt_context: start {start} is not block aligned"
        avail = start + features.shape[2]  # (positions the features reach)
        first = 0
        if self.ring:
            # only the positions a round can read (the last `window` before the first block), block aligned, in one
            # chunk (a chunk's blocks must not wrap onto each other)
            first = max(0, (n - self.window - extra) // self.block_size * self.block_size)
            if skip:  # (lv DRING: the ring already holds the window's positions before `start`, from a snapshot)
                first = max(first, start)
            chunk = n - first + self.block_size
            assert chunk <= self.ring * self.block_size
        assert start <= first, f"add_prompt_context: features start at {start}, past the first needed position {first}"
        src = features.buffer_address()

        def free(t):  # (a slice of the whole tensor is the tensor itself: the caller's features stay allocated)
            if t.buffer_address() != src:
                t.deallocate(True)

        for s0 in range(first, n, chunk):
            rows = min(chunk, -(-(n - s0) // self.block_size) * self.block_size)
            tx = ttnn.slice(features, [0, 0, s0 - start, 0], [1, 1, min(s0 + rows, avail) - start, self.ctx_in])
            if s0 + rows > avail:
                txp = ttnn.pad(tx, [(0, 0), (0, 0), (0, s0 + rows - avail), (0, 0)], value=0.0)
                free(tx)
                tx = txp
            if rows > 2176:  # (a window past 2048: the projection in 2048-row pieces, whose programs fit L1)
                parts = []
                for r0 in range(0, rows, 2048):
                    tp = ttnn.slice(tx, [0, 0, r0, 0], [1, 1, min(rows, r0 + 2048), self.ctx_in])
                    parts.append(self._linear(tp, self.fc_full))
                    tp.deallocate(True)
                ctx = ttnn.concat(parts, dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                for t_ in parts:
                    t_.deallocate(True)
            else:
                ctx = self._linear(tx, self.fc_full)
            free(tx)
            w = getattr(self, "small_hidden_norm", None)
            from ..norm import rms_norm as blocksq_rms_norm  # (TT_LN_RMS_BLOCKSQ=1: tt/norm; else ttnn.rms_norm)

            normed = blocksq_rms_norm(ctx, epsilon=self.eps, weight=self.hidden_norm if w is None else w,
                                      compute_kernel_config=self.ck)  # fmt: skip
            ctx.deallocate(True)
            ctx = normed
            rg = getattr(self, "_rope_rm", None)
            if rg is not None and s0 > 0:  # (rows by index: no programme per start position)
                idx = _replicate(mesh, torch.arange(s0, s0 + rows, dtype=torch.int32)[None], ttnn.uint32)
                cos, sin = (ttnn.reshape(ttnn.embedding(idx, m, layout=ttnn.TILE_LAYOUT), [1, 1, rows, m.shape[-1]])
                            for m in rg)  # fmt: skip
                idx.deallocate(True)
                gathered = (cos, sin)
            else:
                cos = self.rope.cos_matrix_prefill[:, :, s0 : s0 + rows, :]
                sin = self.rope.sin_matrix_prefill[:, :, s0 : s0 + rows, :]
                gathered = ()
            trans = self.rope.get_both_trans_mats()["prefill"]
            b0 = s0 // self.block_size
            chunk_pt = _replicate(mesh, pt_host[:, b0 : b0 + rows // self.block_size].contiguous(), ttnn.int32)
            for i in range(self.layers):
                L = self.L[i]
                qkv = self._linear(ctx, L["qkv"], L["qkv_b"])
                for j, cache in enumerate(self.caches[i]):
                    t = ttnn.slice(qkv, (0, 0, 0, qw + j * kvw), (1, 1, rows, qw + (j + 1) * kvw))
                    t = ttnn.transpose(ttnn.reshape(t, [1, rows, self.nkv, self.hd]), 1, 2)
                    if j == 0:
                        t = ttnn.rms_norm(t, epsilon=self.eps, weight=L["k_norm"], compute_kernel_config=self.ck)
                        t = ttnn.experimental.rotary_embedding_llama(t, cos, sin, trans, is_decode_mode=False)
                    ttnn.experimental.paged_fill_cache(cache, t, chunk_pt, batch_idx=0)
                    t.deallocate(True)
                qkv.deallocate(True)
            chunk_pt.deallocate(True)
            ctx.deallocate(True)
            for m in gathered:
                m.deallocate(True)

    def use_rope_gather(self):
        """add_prompt_context's RoPE rows from a start past 0 by index (ttnn.embedding over row-major copies of the
        prefill tables) instead of a slice, whose programme depends on the start: before any trace capture."""
        self._rope_rm = tuple(ttnn.to_layout(m, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                              for m in (self.rope.cos_matrix_prefill, self.rope.sin_matrix_prefill))  # fmt: skip

    # -- passes -----------------------------------------------------------------------------------------------------
    def context(self, features, pos, rot):
        """features: device [1, 1, rows, 5 * hidden] (row 32 i + u); pos: per-step positions; rot: per-row (cos, sin)."""
        ctx = self._linear(features, self.fc_full, ck=self.fc_ck)
        # the hidden norm on the residual's shards (interleaved: 8 cores, 44 us)
        cs = ttnn.to_memory_config(ctx, self.res_mc)
        ctx.deallocate(True)
        n = ttnn.rms_norm(
            cs, epsilon=self.eps, weight=self.hidden_norm, program_config=self.norm_pc, memory_config=self.res_mc,
            compute_kernel_config=self.ck,
        )  # fmt: skip
        cs.deallocate(True)
        ctx2 = ttnn.to_memory_config(n, self.act_mc)
        n.deallocate(True)
        # every layer's K / V of the context rows in one projection (kv_joint), heads op, norm, RoPE and cache write
        L, nkv = self.layers, self.nkv
        qkv = self._linear(ctx2, self.kv_joint, self.kv_joint_b)
        ctx2.deallocate(True)
        q, k, v = ttnn.experimental.nlp_create_qkv_heads(
            qkv, num_heads=L * nkv, num_kv_heads=L * nkv, transpose_k_heads=False, memory_config=ttnn.L1_MEMORY_CONFIG
        )
        qkv.deallocate(True)
        q.deallocate(True)
        n = ttnn.rms_norm(k, epsilon=self.eps, compute_kernel_config=self.ck)
        k.deallocate(True)
        nw = ttnn.multiply(n, self.knorm_joint, memory_config=ttnn.L1_MEMORY_CONFIG)
        n.deallocate(True)
        trans = self.rope.get_both_trans_mats()["prefill"]
        k2 = ttnn.experimental.rotary_embedding_llama(nw, rot[0], rot[1], trans, is_decode_mode=False,
                                                      memory_config=ttnn.L1_MEMORY_CONFIG)  # fmt: skip
        nw.deallocate(True)
        self.kv_write_ctx([k2] * L, [v] * L, self.caches, pos[self.block], self.page_table, src_head_stride=nkv)
        k2.deallocate(True)
        v.deallocate(True)

    def draft(self, tokens, pos, rot, bound):
        """tokens: device [1, rows] UINT32 noise block (row 32 i + u: user u's last token for i = 0, else the mask).
        Returns the per-device argmax of every row (rows 32 i + u, i >= 1: the draft of position start_u + i)."""
        _TPAllReduce.reset()
        if AR_RN:
            _TPAllReduceResNorm.reset()
        emb = ttnn.embedding(tokens, self.target.embedding_weight, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
        # the FP32 residual stays block-sharded: the residual adds and the norms run on its shards (_ResNorm)
        h = ttnn.to_memory_config(ttnn.reshape(emb, [1, 1, self.rows, self.hidden]), self.res_mc, dtype=ttnn.float32)
        n = ttnn.rms_norm(
            h, epsilon=self.eps, weight=self.L[0]["ln1"], program_config=self.norm_pc, memory_config=self.res_mc,
            compute_kernel_config=self.ck,
        )  # fmt: skip
        x = ttnn.to_memory_config(n, self.act_mc)
        n.deallocate(True)
        rn, f32 = self.rn, ttnn.float32
        trans = self.rope.get_both_trans_mats()["prefill"]
        for li in range(self.layers):
            L = self.L[li]
            qkv = self._linear(x, L["qkv"], L["qkv_b"])
            x.deallocate(True)
            # heads split + per-head norms + RoPE in one program (_qkv_rope)
            q_rows, k, v = _qkv_rope(self.mesh_device, trans, qkv, *rot, self.nq, self.nkv, self.nq + self.nkv,
                                     headnorm=(L["q_norm_t"], L["k_norm_t"], self.nq, self.eps))  # fmt: skip
            qkv.deallocate(True)
            self.kv_write([k], [v], [self.caches[li]], pos[self.block], self.page_table)
            k.deallocate(True)
            v.deallocate(True)
            kc, vc = self.caches[li]
            heads = self.ba(q_rows, kc, vc, pos[self.block], self.page_table, None, self.hd**-0.5)
            q_rows.deallocate(True)
            partial = self._linear(heads, L["o"])
            heads.deallocate(True)
            if self.arrn is not None:  # (DFLASH_AR_RN: the all-reduce inside the residual add + norm program)
                h2, x = self.arrn(partial, h, L["ln2"], eps=self.eps, bias=L["o_b"], out_dtype=f32)
                partial.deallocate(True)
                h.deallocate(True)
            else:
                o = _all_reduce(partial)
                partial.deallocate(True)
                h2, x = rn(o, h, L["ln2"], eps=self.eps, bias=L["o_b"], out_dtype=f32)
                o.deallocate(True)
                h.deallocate(True)
            act = self._gate_up(x, L)
            x.deallocate(True)
            partial = self._linear(act, L["down"])
            act.deallocate(True)
            last = li + 1 == self.layers
            if self.arrn is not None:  # (DFLASH_AR_RN)
                if last:
                    h, x8 = self.arrn(partial, h2, self.norm, out_bf16=False, x8=True, eps=self.eps)
                else:
                    h, x = self.arrn(partial, h2, self.L[li + 1]["ln1"], eps=self.eps, out_dtype=f32)
                partial.deallocate(True)
                h2.deallocate(True)
                continue
            mlp = _all_reduce(partial)
            partial.deallocate(True)
            if last:  # the final norm straight to BFP8 (the LM head's input)
                h, x8 = rn(mlp, h2, self.norm, out_bf16=False, x8=True, eps=self.eps)
            else:
                h, x = rn(mlp, h2, self.L[li + 1]["ln1"], eps=self.eps, out_dtype=f32)
            mlp.deallocate(True)
            h2.deallocate(True)
        h.deallocate(True)
        # rows 0 .. users - 1 (each user's last token, i = 0) draft nothing: the LM head on the other rows only, from
        # a whole row tile (fewer than 32 users: every row)
        s0 = (self.users // TILE) * TILE
        if s0:
            x8r = ttnn.slice(x8, [0, 0, s0, 0], [1, 1, self.rows, self.hidden])
            x8.deallocate(True)
        else:
            x8r = x8
        logits = ttnn.matmul(
            x8r, self.lm_head, dtype=self.logits_dt, program_config=_matmul_config(x8r, self.lm_head, True)
        )
        x8r.deallocate(True)
        if self.sampler is not None:  # (DFLASH_SAMPLE_LEV: each device's top-32 drafter logits per row)
            out = self.sampler.device(logits)
        else:
            out = self.argmax.device(logits, self.rows, packed=getattr(self, "argmax_pack", False))
        logits.deallocate(True)
        return out


class _UserBlockAttention:
    """Block attention for the verify's full-attention layers (b1's dflash/block_attention.py kernels, one instance per
    user): each user's K / V history is read once for its 8 block rows (causal within the block, sinks), not once per
    row as 8 decode-SDPA steps do. `per_program` users run side by side in one program, each on its own
    4 x slices cores (kv head x packed Q tile x history slice); 32 / per_program programs per layer."""

    WAIT_SEM = 8  # the kernels' wait semaphore (count 0: Q and the block's K / V are written by earlier ops)

    def __init__(self, mesh, users, block, n_heads, n_kv, head_dim, block_size, per_program, slices, min_chunks=4, uniform=False, window=0, swin=0, fill=None, tq2=False):  # fmt: skip
        """uniform (the drafter): every row of a block attends [start, start + 7]'s history up to start + 7 (no causal
        mask inside the block, no sinks), within the last `window` positions. swin (the verify's sliding-window layers):
        row r attends [pos_r + 1 - swin, pos_r] (causal, with the sinks)."""
        from .block_attention import BlockAttention

        self.mesh, self.users, self.block, self.P = mesh, users, block, per_program
        grid = mesh.compute_with_storage_grid_size()
        per = BlockAttention.cores_needed(n_kv, block, slices, tq2)
        cores = [ttnn.CoreCoord(x, y) for y in range(grid.y) for x in range(grid.x)]
        assert per * per_program <= len(cores)
        # one kernel set for the program's users (a set per user: 3 x per_program kernel groups to dispatch, the
        # sliding-window program 57 us); the last program may hold fewer users: more history slices per user, up to
        # the cores of a full program (its users' histories split over the same number of cores)
        full = max(
            fill or 0, per * per_program
        )  # (fill: a program's core budget, used by fewer users with more slices)
        self.programs = []
        for p0 in range(0, users, per_program):
            n = min(per_program, users - p0)
            s = slices
            while s < 8 and BlockAttention.cores_needed(n_kv, block, s + 1, tq2) * n <= full:
                s += 1
            self.programs.append((p0, n, s))
        self.inst = {
            (n, s): BlockAttention(
                mesh,
                block,
                n_heads,
                n_kv,
                head_dim,
                block_size,
                cores[: BlockAttention.cores_needed(n_kv, block, s, tq2) * n],
                s,
                q_rows=True,
                min_chunks=min_chunks,
                uniform=uniform,
                window=window,
                swin=swin,
                users=n,
                shared_mask_lib=True,  # (fixed contents: one per mesh for every runner's instances)
                io_buffers=False,  # (q and out are always passed in)
                tq2=tq2,
            )
            for n, s in sorted({(n, s) for _, n, s in self.programs})
        }

    def __call__(self, q, k_cache, v_cache, pos_ui, page_table, sinks, scale, q_heads=None):
        """q: the rotated queries in the heads layout [1, heads, rows, hd] (the RoPE output; row 32 i + u; q_heads: its
        first q_heads heads are the queries, e.g. Q and K in one RoPE output); pos_ui: INT32 [rows] (8 u + i: start_u +
        i); page_table: INT32 [users, blocks]. Returns the output [1, 1, rows, heads * hd] (o_proj's input, L1)."""
        shape = [1, 1, q.shape[2], (q_heads or q.shape[1]) * q.shape[3]]
        out = ttnn.empty(shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.mesh,
                         memory_config=ttnn.L1_MEMORY_CONFIG)  # fmt: skip
        if "ba" in _ABL:
            return out
        for p0, n, s in self.programs:
            inst = self.inst[(n, s)]
            kernels, cbs, tio = inst.parts(
                q, k_cache, v_cache, pos_ui, page_table, sinks, scale, wait=(self.WAIT_SEM, 0),
                user=(p0, self.users), out=out,
            )  # fmt: skip
            sems = inst.semaphores() + [ttnn.SemaphoreDescriptor(self.WAIT_SEM, ttnn.CoreType.WORKER, inst.cores, 0)]
            io = [t for t in tio if t is not out]
            ttnn.generic_op(io + [out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs))
        return out


class BatchedVerify:
    """The target's 256-row verify pass for 32 users on the batched decode model's layers (DecoderLayer.batched_decode):
    every op over all 256 rows at once, the residual block sharded on 10 x 8 cores."""

    def __init__(self, model, page_table, kv_cache, users, block, capture_layers, moe_copies=True, sinks=None):
        """moe_copies: the interleaved MoE weight copies GroupedMoE relays out (False: the grouped MoE is shared).
        sinks: another BatchedVerify's L1 copies of the heads' sink tiles (runners sharing a drafter)."""
        self.model = model
        self.mesh = model.mesh_device
        self.users, self.block = users, block
        self.rows = users * block
        self.page_table = page_table
        self.swa_page_table = page_table  # (DFLASH_SWR: the sliding-window layers' ring tables)
        self.kv_cache = kv_cache
        self.capture_layers = list(capture_layers)
        self.hidden = model.hf_config.hidden_size
        # every layer's MoE weights in DRAM interleaved (the grouped MoE relays them out at init, GroupedMoE)
        self.moe = []
        for layer in model.layers:
            assert layer.batched_decode, "BatchedVerify runs on the batched decode model (batch 32, dense MoE)"
            if not moe_copies:
                continue
            dw = layer.mlp.experts.dense_decode_weights
            n_act = dw.gate.shape[-1]

            def il_copy(w):  # (DFLASH_KVX: a DeferredDense stays one; GroupedMoE loads it with its layer)
                if hasattr(w, "load"):
                    return w
                return ttnn.to_memory_config(w, ttnn.DRAM_MEMORY_CONFIG)

            self.moe.append(
                dict(
                    gate=il_copy(dw.gate),
                    up=il_copy(dw.up),
                    down=il_copy(dw.down),
                    gate_bias=ttnn.slice(dw.gate_bias, [0, 0, 0, 0], [1, 1, 1, n_act]),
                    up_bias=ttnn.slice(dw.up_bias, [0, 0, 0, 0], [1, 1, 1, n_act]),
                    down_bias=dw.down_bias,
                    tile_transposed=dw.tile_transposed,
                )
            )
        self.lm_head = _even_lm_head(model)
        self.argmax = _Argmax(self.lm_head.shape[-1], model.vocab_size)
        self.sampler = _LaneSample(self.lm_head.shape[-1], model.vocab_size) if SAMPLE else None
        # the grouped MoE (dflash/grouped_moe.py: only the routed (row, expert) pairs), set by the runner
        self.grouped = None
        from ..fused_decode.config import width_sharded_memory_config

        attn0 = model.layers[0].self_attn
        mc = model.layers[0].self_attn.mesh_config
        self.local_heads = mc.shard_size(attn0.config.num_heads)
        self.local_kv_heads = mc.shard_size(attn0.config.num_kv_heads)
        hd = self.head_dim = attn0.config.head_dim
        # the residual block sharded on 10 x 8 cores, one 32-row tile x 9 column tiles each: the sharded norm reduces
        # over 10 cores per row tile instead of 30 per 8 (standalone 14.6 -> 6.4 us per norm, 49 per pass)
        self.residual_mc = _residual_mc(self.rows, self.hidden)
        # each residual add and the norm after it in one program (_ResNorm); the post-attention one also computes the
        # router's logits (split K over its 10 cores of a row, FP32 sums) and the BFP8 copy for the grouped MoE's gather
        self.resnorm = _ResNorm(self.mesh, self.rows, self.hidden, self.residual_mc,
                                width_sharded_memory_config(self.mesh, self.hidden, _TPAllReduce.cores_for(self.rows), rows=self.rows))  # fmt: skip
        for l in model.layers:  # (the weights' tiles made here, not during a trace capture)
            self.resnorm.gamma(l.input_layernorm)
            self.resnorm.gamma(l.post_attention_layernorm)
            self.resnorm.router_bias(l.mlp.router)
        self.resnorm.gamma(model.norm)
        # (DFLASH_AR_RN=1) each all-reduce + residual add + norm in one program instead (None: off)
        self.arrn = (
            _TPAllReduceResNorm.make(self.mesh, self.rows, self.hidden, self.residual_mc, self.resnorm)
            if AR_RN_WHERE in ("both", "verify")
            else None
        )  # (DFLASH_AR_RN_WHERE: diagnostic)
        # the unpadded decode o_proj (batched_decode.BatchedOProj) is DRAM width-sharded: interleaved copies
        self.oproj_w = [
            ttnn.to_memory_config(layer.self_attn.batched_oproj.weight, ttnn.DRAM_MEMORY_CONFIG)
            for layer in model.layers
        ]
        # QKV / o_proj over 256 rows: the batched decode's compute config (HiFi2, BF16 accumulation in L1)
        self.qkv_ck = attn0.batched_qkv.compute_kernel_config
        # full-attention layers: block attention (each user's K / V read once for its 8 rows), 8 users per program on 3
        # history slices each (96 cores): 24 layers' attention at 16K context 47.9 -> 18.1 ms (16 x 1: 20.3, 4 x 6:
        # 20.6), at 300 11.3 -> 10.9 ms
        # the heads' sink tiles in L1 (every slice-0 core of a program reads them: one DRAM page each)
        self.sinks = sinks or [
            ttnn.to_memory_config(l.self_attn.weights.decode_sinks, ttnn.L1_MEMORY_CONFIG) for l in model.layers
        ]
        # (users x slices measured at ISL 256 / 4K / 16K: 8 x 3 18.9 / 21.4 / 26.4 ms per round, 12 x 2 18.5 / 21.0 /
        # 26.6, 16 x 1 18.4 / 21.2 / 28.7)
        from .block_attention import BlockAttention

        # (block 8: 8 users per program on 3 history slices each, 96 cores: 4 equal programs for 32 users (the whole
        # grid, 9 + 9 + 9 + 5 users: round 21.5 -> 21.8 ms at ISL 4K); otherwise as many users per program as the grid
        # holds: 3 slices at 32 users (plain step at 4K 10.36 -> 9.76 ms vs 96 cores), else 1 (64 users at ISL 16K
        # 23.3 -> 22.2 ms, 256 at 8K 43.4 -> 40.7); 2 or 3 slices for every user: slower, e.g. 64 users at 16K 24.2 /
        # 24.6 ms)
        slices = 3 if users <= 32 else 1  # (more users per pass, e.g. a 512 / 1024-row pass: 1 slice, the grid's width)
        grid = self.mesh.compute_with_storage_grid_size()
        budget = (
            min(grid.x * grid.y, int(os.environ.get("DFLASH_BA_BUDGET", "96")))
            if block == 8 and users <= 32
            else grid.x * grid.y
        )  # (DFLASH_BA_BUDGET: the full-attention programs' cores, tuned at <= 16K context)
        # (img_ba, DFLASH_BA_TQ2=1, ported from img_ba2: both packed Q tiles of a (kv head, slice) on one core: half
        # the cores per user, e.g. 16 users x 3 slices in one 96-core program; needs BA_LMM=1)
        # (DFLASH_TQ2_MIN_USERS: lanes narrower than this keep the base kernel; 0 = off, default)
        tq2 = (
            os.environ.get("DFLASH_BA_TQ2", "0") == "1"
            and block == 8
            and users <= 32
            and users >= int(os.environ.get("DFLASH_TQ2_MIN_USERS", "0"))
            and users * BlockAttention.cores_needed(self.local_kv_heads, block, 8, True) >= budget
        )
        per = min(users, budget // BlockAttention.cores_needed(self.local_kv_heads, block, slices, tq2))
        fill = budget if os.environ.get("DFLASH_BA_FILL", "1") == "1" and users <= 32 else None
        self.block_attn = _UserBlockAttention(
            self.mesh,
            users,
            block,
            self.local_heads,
            self.local_kv_heads,
            hd,
            kv_cache[1][0].shape[2],
            per,
            slices,
            fill=fill,
            tq2=tq2,
        )
        if os.environ.get("DFLASH_BA_LANE_PIPE", "0") == "1" and not tq2 and block == 8 and users <= 32:
            for inst in self.block_attn.inst.values():
                inst.lane_pipe = True  # (lanes below DFLASH_TQ2_MIN_USERS: base kernel with FIXM + PIPE, 9-13% faster at lanes 4 / 8)
        # sliding-window layers: the same block attention, windowed (row r attends [pos_r + 1 - window, pos_r]: at most
        # 6 chunks), as many users per program as the grid holds on 1 slice each (vs 64 cores: 256 users' plain step
        # 16.6 -> 16.3 ms), instead of one decode SDPA per 32-row step (8 SDPA calls + 8 Q slices + the concat per layer)
        windows = {l.self_attn.config.sliding_window for l in model.layers if l.self_attn.config.sliding_window}
        (window,) = windows
        self.swin_attn = _UserBlockAttention(
            self.mesh,
            users,
            block,
            self.local_heads,
            self.local_kv_heads,
            hd,
            kv_cache[0][0].shape[2],
            min(users, grid.x * grid.y // BlockAttention.cores_needed(self.local_kv_heads, block, 1)),
            1,
            swin=window,
        )
        # heads, RoPE and the K / V cache writes once per layer for all 256 rows (prefill-layout heads, per-row cos / sin,
        # the multi-user BFP8_b write kernel) instead of per 32-row step (interleaved_to_sharded_partial, decode heads,
        # fused-QK RoPE, paged_fused_update_cache: 4 x 8 ops per layer): round 42.2 -> 41.0 ms at ISL 256. The kernel
        # packs the exact BF16 rows (round half up, as the device packer); the per-step path stored ~10% of the values
        # one BFP8 step larger in magnitude (tests/_scratch_b32_verify.py test_kvwrite). trans_rows (the prefill RoPE
        # transformation matrix of the target's RoPE) is set by the runner.
        self.trans_rows = None
        # the activations between the attention's ops in L1
        self.attn_mc = ttnn.L1_MEMORY_CONFIG
        # the drafter's context features in BFP8 (the context fc multicasts them to its 90 cores: 275 -> 218 us;
        # acceptance in its spread)
        self.feat_dt = ttnn.bfloat8_b
        self.kv_write = BatchedKVWrite(self.mesh, users, block, self.local_kv_heads, hd, kv_cache[1][0].shape[2],
                                       head_split=True)  # fmt: skip

    def _attention(self, li, layer, x, pos, rot):
        """The layer's attention for all rows: QKV, the attention core (_attention_rows) and o_proj (+ all-reduce), each
        once over the 256 rows. x: the input norm's output (deallocated here); rot: every row's cos / sin [1, 1, rows,
        hd]. Returns the all-reduce output (its width shards: _ResNorm adds it to the residual)."""
        attn_mod = layer.self_attn
        w = attn_mod.weights
        amc = self.attn_mc
        qkv = ttnn.linear(
            x,
            w.wqkv,
            bias=w.wqkv_bias,
            program_config=_mm_config_256(w.wqkv.shape[-2], w.wqkv.shape[-1], self.rows),
            dtype=ttnn.bfloat16,
            compute_kernel_config=self.qkv_ck,
            memory_config=amc,
        )
        x.deallocate(True)
        heads = self._attention_rows(li, attn_mod, qkv, pos, rot)
        qkv.deallocate(True)
        # the bias inside the matmul (BF16 output; the all-reduce converts it to its BFP8 input shards)
        o = ttnn.linear(heads, self.oproj_w[li], bias=attn_mod.batched_oproj.bias,
                        program_config=_mm_config_256(heads.shape[-1], self.oproj_w[li].shape[-1], self.rows),
                        dtype=ttnn.bfloat16, compute_kernel_config=self.qkv_ck, memory_config=amc)  # fmt: skip
        heads.deallocate(True)
        if self.arrn is not None:  # (DFLASH_AR_RN: the partial; the fused boundary all-reduces it)
            return o
        out = _all_reduce(o)
        o.deallocate(True)
        return out

    def _attention_rows(self, li, attn_mod, qkv, pos, cos_sin):
        """The attention core for all 256 rows at once: the QKV heads split into Q and K in one heads-layout tensor
        [1, nh + nkv, rows, hd] (rotated per row) and V heads 0 / 1, by one program (_qkv_rope); K / V into the BFP8_b
        caches by one multi-user kernel; then block attention (windowed on the sliding-window layers). Returns the
        concatenated heads [1, 1, rows, heads * hd] (row 32 i + u): the block attention reads Q in the RoPE output's heads
        layout and writes o_proj's input layout itself (no transposes, no concat-heads op)."""
        cfg = attn_mod.config
        nh, nkv = self.local_heads, self.local_kv_heads
        k_cache, v_cache = self.kv_cache[li]
        cos, sin = cos_sin
        qk2, v0, v1 = _qkv_rope(self.mesh, self.trans_rows, qkv, cos, sin, nh + nkv, 1, nh + nkv)
        pt = self.swa_page_table if cfg.sliding_window else self.page_table
        self.kv_write.joint(qk2, v0, v1, (k_cache, v_cache), pos[self.block], pt, nh)
        v0.deallocate(True)
        v1.deallocate(True)
        ba = self.swin_attn if cfg.sliding_window else self.block_attn
        pba = getattr(self, "pos_ba", None)  # (DFLASH_LANE_TREE: the positions with the tree flags)
        out = ba(qk2, k_cache, v_cache, pos[self.block] if pba is None else pba, pt, self.sinks[li], cfg.scaling,
                 q_heads=nh)  # fmt: skip
        qk2.deallocate(True)
        return out

    def forward(self, tokens, pos, rot):
        """tokens: device [1, rows] UINT32 (row 32 i + u). pos[i]: step i's [32] INT32 positions (pos[block]: every
        row's, user-major); rot: every row's cos / sin [1, 1, rows, hd] (BatchedDraft.rows_cos_sin). Returns (per-device
        argmax of every row, device features [1, 1, rows, 5 hidden]). Each residual add and the norm after it run in one
        program (_ResNorm): the attention's and the MoE's all-reduce outputs stay in their width shards, the norms'
        outputs land in L1 interleaved."""
        _TPAllReduce.reset()
        if AR_RN:
            _TPAllReduceResNorm.reset()
        model = self.model
        emb = ttnn.embedding(tokens, model.embedding_weight, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
        x = ttnn.reshape(emb, [1, 1, self.rows, self.hidden])
        res = ttnn.to_memory_config(x, self.residual_mc, dtype=ttnn.bfloat16)
        x.deallocate(True)
        n0 = model.layers[0].input_layernorm.forward_sharded(res)
        xin = ttnn.to_memory_config(n0, self.attn_mc)
        n0.deallocate(True)
        feats = []
        _lp("v_embed", self.mesh)
        L = len(model.layers)
        for li, layer in enumerate(model.layers):
            y = self._attention(li, layer, xin, pos, rot)  # (deallocates xin)
            _lp("v_attn_swa" if layer.self_attn.config.sliding_window else "v_attn_full", self.mesh)
            # the MoE input in BFP8 and the router's logits from the same program; the routing + plan in one program
            # (GroupedMoE.route), the combine adds the down bias
            if self.arrn is not None:  # (DFLASH_AR_RN: y is the attention's partial, all-reduced in this program)
                res2, x8, logits = self.arrn(y, res, layer.post_attention_layernorm, out_bf16=False, x8=True,
                                             router=layer.mlp.router)  # fmt: skip
            else:
                res2, x8, logits = self.resnorm(y, res, layer.post_attention_layernorm, out_bf16=False, x8=True,
                                                router=layer.mlp.router)  # fmt: skip
            y.deallocate(True)
            res.deallocate(True)
            _lp("v_resnorm_router", self.mesh)
            self.grouped.route(logits, li)
            logits.deallocate(True)
            _lp("v_moe_route", self.mesh)
            down = ttnn.typecast(x8, ttnn.bfloat16) if "moe" in _ABL else self.grouped.from_x8(li, x8)
            x8.deallocate(True)
            _lp("v_moe_experts", self.mesh)
            nxt = model.layers[li + 1].input_layernorm if li + 1 < L else model.norm
            if self.arrn is not None:  # (DFLASH_AR_RN)
                res, xin = self.arrn(down, res2, nxt)
                down.deallocate(True)
                res2.deallocate(True)
            else:
                y = _all_reduce(down)
                down.deallocate(True)
                _lp("v_moe_allreduce", self.mesh)
                res, xin = self.resnorm(y, res2, nxt)
                y.deallocate(True)
                res2.deallocate(True)
            _lp("v_resnorm", self.mesh)
            if li in self.capture_layers:
                feats.append(ttnn.to_memory_config(res, ttnn.DRAM_MEMORY_CONFIG, dtype=self.feat_dt))
        features = ttnn.concat(feats, dim=-1) if feats else None
        _lp("v_features", self.mesh)
        for t in feats:
            t.deallocate(True)
        res.deallocate(True)
        normed8 = ttnn.typecast(xin, ttnn.bfloat8_b)
        xin.deallocate(True)
        logits8 = ttnn.matmul(  # as the batched decode's LM head
            normed8, self.lm_head, dtype=ttnn.bfloat8_b, program_config=_matmul_config(normed8, self.lm_head, True)
        )
        normed8.deallocate(True)
        _lp("v_lm_head", self.mesh)
        if self.sampler is not None:  # (DFLASH_SAMPLE: each device's top 32 per row)
            out = self.sampler.device(logits8)
        else:
            out = self.argmax.device(logits8, packed=getattr(self, "argmax_pack", False))  # (the BFP8 logits as stored)
        logits8.deallocate(True)
        _lp("v_argmax", self.mesh)
        return out, features


# (diagnosis, DFLASH_LANE_PROF=N in vllm_batched: every Nth lane round also runs eagerly with a device sync between
# its stages) per-stage ms of the eager round while LP is a dict
_HOSTBUF = __import__("os").environ.get("DFLASH_HOSTBUF", "0") == "1"


def _hostbuf_read(owner, key, t, nbuf=int(os.environ.get("DFLASH_HOSTBUF_N", "32"))):
    """(DFLASH_HOSTBUF) a non-blocking device -> host read of t into one of nbuf preallocated host tensors (rotating:
    a round still in flight never shares its buffer with the next nbuf - 1 reads) instead of t.cpu(blocking=False),
    which allocates the host tensor every round."""
    bufs = owner.__dict__.setdefault("_hostbufs", {})
    ent = bufs.get(key)
    if ent is None or tuple(ent[0][0].shape) != tuple(t.shape) or ent[0][0].dtype != t.dtype:
        hs = [ttnn.allocate_tensor_on_host(t.shape, t.dtype, t.layout, t.device()) for _ in range(nbuf)]
        ent = bufs[key] = [hs, 0]
    h = ent[0][ent[1]]
    ent[1] = (ent[1] + 1) % nbuf
    ttnn.copy_device_to_host_tensor(t, h, blocking=False)
    return h


LP = None
_LPT = [0.0]
_ABL = set()  # (diagnosis, DFLASH_BLOCKBENCH_ABL) parts skipped in captured rounds: ar, ba, moe (timing only)


def _lp(label, mesh):
    if LP is None:
        return
    import time as _t

    ttnn.synchronize_device(mesh)
    t = _t.perf_counter()
    if label:
        LP[label] = LP.get(label, 0.0) + (t - _LPT[0]) * 1e3
    _LPT[0] = t


def _dram_il(t):
    mc = t.memory_config()
    return mc.buffer_type == ttnn.BufferType.DRAM and mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED


def _tail_supported(r):
    """DFLASH_TAIL_FUSE's shapes (else the op chains): U <= 32 users in multiples of 4, whole 32-row tiles, at most 8
    devices, every input DRAM interleaved (one accessor per layout)."""
    U, B = r.users, r.block
    ts = [r.in_i, r.in_u, r.look, r.limit] + [t for t, _ in r.unpack_i + r.unpack_u] + ([r.kcap] if r.kcap is not None else [])  # fmt: skip
    return U % 4 == 0 and U <= 32 and (U * B) % TILE == 0 and r.mesh.get_num_devices() <= 8 and all(map(_dram_il, ts))


def _tail_op(kind, r, am, io, tile_t, rt, scratch, defines=()):
    """One tail_fuse.cpp program (TAIL_KIND kind) on core (0, 0) of every device; scratch: one transient CB."""
    from ..fused_decode.boundary import KERNEL_DIR

    c = ttnn.CoreCoord(0, 0)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c)])
    ct = [r.users, r.block, r.rows, r.mesh.get_num_devices(), am.per_dev, r.in_i.shape[-1], r.in_u.shape[-1],
          int(r.draft.mask_token_id)]  # fmt: skip
    ct += (
        ttnn.TensorAccessorArgs(r.in_i).get_compile_time_args()
        + ttnn.TensorAccessorArgs(tile_t).get_compile_time_args()
    )
    args = ttnn.RuntimeArgs()
    args[c.x][c.y] = rt
    k = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "tail_fuse.cpp"), core_ranges=cores, compile_time_args=ct, runtime_args=args,
        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
        defines=[("TAIL_KIND", str(kind))] + list(defines),
    )  # fmt: skip
    cb = ttnn.CBDescriptor(total_size=scratch, core_ranges=cores,
                           format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=scratch)])  # fmt: skip
    ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[cb]))


def _tail_gather(r, am, out):
    """The devices' (value, index) [1, 1, rows, 1] FP32 all-gathered as _Argmax.combine does (the same all-gather
    configuration, so the same cached programs and their L1_SMALL semaphores: a new shape costs 16 B of L1_SMALL per
    core for good, and the serve's L1_SMALL is full): ([1, 1, rows, D] values, indexes) (column d: device d); the
    per-device thresholds of the padded vocabulary (FP32 bits of vocab - d per_dev, 0: no real column)."""
    g = tuple(ttnn.all_gather(t, dim=3, cluster_axis=1, num_links=1, topology=ttnn.Topology.Linear,
                              memory_config=ttnn.DRAM_MEMORY_CONFIG) for t in out)  # fmt: skip
    D = r.mesh.get_num_devices()
    thr = [struct.unpack("<I", struct.pack("<f", float(max(0, am.vocab - d * am.per_dev))))[0] for d in range(D)]
    return g, thr, D


def _tail_unpack(r):
    """_unpack in one program: in_i / in_u's parts into their tensors."""
    rt, io = [r.in_i.buffer_address(), r.in_u.buffer_address(), 0], [r.in_i, r.in_u]
    for k, parts in enumerate((r.unpack_i, r.unpack_u)):
        off = 0
        for dst, shape in parts:
            n = math.prod(shape)
            rt += [dst.buffer_address(), k, off, n]
            io.append(dst)
            off += n
    rt[2] = (len(rt) - 3) // 4
    scratch = (r.in_i.shape[-1] + r.in_u.shape[-1]) * 8 + 64 * (rt[2] + 3)
    _tail_op(0, r, r.draft.argmax, io, r.look, rt, scratch)


def _tail_draft(r, pk):
    """_draft_tail in one gather + one program: the drafter's packed argmax -> (d_tok, verify token input)."""
    am = r.draft.argmax
    g, thr, D = _tail_gather(r, am, pk)
    mesh, rows = r.mesh, r.rows
    d_tok = ttnn.empty([1, 1, rows, 1], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh,
                       memory_config=ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    v_tokens = ttnn.empty([1, rows], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                          memory_config=ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    # (DFLASH_DEV_LOOK: the lookup drafts from the round's device lookup result rows, not the host-written look)
    look, dfs = (r.lane.dl_res, [("TAIL_DEVLOOK", "1")]) if getattr(r.lane, "dl", None) is not None else (r.look, [])
    rt = [g[0].buffer_address(), look.buffer_address(), r.d_tokens.buffer_address(), d_tok.buffer_address(),
          v_tokens.buffer_address(), g[1].buffer_address()] + thr  # fmt: skip
    _tail_op(1, r, am, [*g, look, r.d_tokens, d_tok, v_tokens], g[0], rt, 2 * 2048 + 4096 + 2048 + rows * 8 + 128, dfs)
    for t in g:
        t.deallocate(True)
    return d_tok, v_tokens


def _tail_accept(r, pk, d_tok):
    """verify argmax combine + _next_inputs in one gather + one program: -> v_tok; in_i / in_u rewritten."""
    am = r.verify.argmax
    g, thr, D = _tail_gather(r, am, pk)
    mesh, rows = r.mesh, r.rows
    v_tok = ttnn.empty([1, 1, rows, 1], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh,
                       memory_config=ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    kcap = r.kcap if LANE_KCAP else None
    rt = [g[0].buffer_address(), d_tok.buffer_address(), r.in_i.buffer_address(), r.in_u.buffer_address(),
          v_tok.buffer_address(), r.limit.buffer_address(), (kcap if kcap is not None else r.limit).buffer_address(),
          g[1].buffer_address()] + thr  # fmt: skip
    io = [*g, d_tok, r.in_i, r.in_u, r.limit] + ([kcap] if kcap is not None else []) + [v_tok]
    scratch = 2 * 2048 + 4096 + 256 + rows * 8 + (2 * r.in_i.shape[-1] + r.in_u.shape[-1]) * 4 + 256
    _tail_op(2, r, am, io, g[0], rt, scratch, [("TAIL_KCAP", "1")] if kcap is not None else [])
    for t in g:
        t.deallocate(True)
    return v_tok


def _lane_tree_prog(r, kernel, io, ct, cargs, size, ncores=1, rargs=None, acc=None):
    """One generic_op of a DFLASH_LANE_TREE kernel: `ncores` cores (rargs: per-core runtime args), one CB of size bytes;
    acc: the tensors whose accessor args follow ct (default io)."""
    from ..fused_decode.boundary import KERNEL_DIR

    grid = r.mesh.compute_with_storage_grid_size()
    cl = [ttnn.CoreCoord(x, y) for y in range(grid.y) for x in range(grid.x)][:ncores]
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cl])
    ra = ttnn.RuntimeArgs()
    for i, c in enumerate(cl):
        ra[c.x][c.y] = list(rargs[i]) if rargs is not None else []
    for t in io if acc is None else acc:
        ct = ct + ttnn.TensorAccessorArgs(t).get_compile_time_args()
    k = ttnn.KernelDescriptor(kernel_source=str(KERNEL_DIR / kernel), core_ranges=cores, compile_time_args=ct,
                              runtime_args=ra, common_runtime_args=cargs,
                              config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0,
                                                                       noc=ttnn.NOC.NOC_0))  # fmt: skip
    c = ttnn.CBDescriptor(total_size=size, core_ranges=cores, format_descriptors=[
        ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.float32, page_size=size)])  # fmt: skip
    uniq = []
    for t in io:
        if not any(t is x for x in uniq):
            uniq.append(t)
    ttnn.generic_op(uniq, ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[c]))


def _lane_tree_glue(r, d_samp):
    """(DFLASH_LANE_TREE) the drafter's tree draws [1, 1, rows, 32] -> the drafts [1, 1, rows, 1] FLOAT32 (tree users:
    slots 4 .. 7 = a3', a2', b, b2), r.vpos_rows (logical positions) and r.pos_ba (flagged user-major positions)
    (kernels/lane_tree_glue.cpp)."""
    out = ttnn.empty([1, 1, r.rows, 1], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=r.mesh,
                     memory_config=ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    io = [d_samp, r.look, r.kcap, r.pos_rows, r.pos[r.block], out, r.vpos_rows, r.pos_ba]
    nrt = r.rows // TILE
    al = lambda n: (n + 63) // 64 * 64
    size = 64 + 2 * nrt * 4096 + 4096 + 2 * al(r.rows * 4)
    _lane_tree_prog(r, "lane_tree_glue.cpp", io, [r.users, r.rows, 0], [t.buffer_address() for t in io], size)
    return out


def _lane_tree_walk(r, d_tok, v_tok):
    """(DFLASH_LANE_TREE) tree users' accepted paths rewritten as chains in d_tok / v_tok (in place); r.tree_mv: the K / V
    moves (kernels/lane_tree_walk.cpp)."""
    io = [r.pos_ba, d_tok, v_tok, r.tree_mv]
    nrt = r.rows // TILE
    al = lambda n: (n + 63) // 64 * 64
    size = 64 + al(r.rows * 4) + al(r.users * 64) + 2 * nrt * 4096
    _lane_tree_prog(r, "lane_tree_walk.cpp", io, [r.users, r.rows, 0], [t.buffer_address() for t in io], size)


def _lane_kv_move(r):
    """(DFLASH_LANE_TREE) the moves r.tree_mv applied to every target and drafter layer's K / V caches
    (kernels/lane_kv_move.cpp; units (layer, user) over the grid)."""
    v = r.verify
    tc = [v.kv_cache[li] for li in range(len(r.model.layers))]
    dc = list(r.draft.caches)
    assert all(k.dtype == ttnn.bfloat8_b for k, _ in tc) and all(k.dtype == ttnn.bfloat16 for k, _ in dc)
    swa = 0
    for li, layer in enumerate(r.model.layers):
        if layer.self_attn.config.sliding_window:
            swa |= 1 << li
    nt, nd, U = len(tc), len(dc), r.users
    assert nt <= 32
    grid = r.mesh.compute_with_storage_grid_size()
    units = (nt + nd) * U
    ncores = min(units, grid.x * grid.y)
    rargs = [(c * units // ncores, (c + 1) * units // ncores) for c in range(ncores)]
    bt, bd = tc[0][0].shape[2], dc[0][0].shape[2]
    nkv_t, nkv_d = v.local_kv_heads, r.draft.nkv
    pt, ps, pd = v.page_table, v.swa_page_table, r.draft.page_table
    io = [r.tree_mv, tc[0][0], pt, dc[0][0], pd]
    cargs = [r.tree_mv.buffer_address(), pt.buffer_address(), ps.buffer_address(), pd.buffer_address(), swa]
    for k, vv in tc + dc:
        cargs += [k.buffer_address(), vv.buffer_address()]
    ct = [U, nt, nd, nkv_t, nkv_d, bt, bd, pt.shape[-1] * 4, pd.shape[-1] * 4, 0]
    size = 64 + (U * 64 + 63) // 64 * 64 + 64 + 2 * 2 * max(nkv_t, nkv_d) * 2 * 2048
    # (every cache is an input: the program's buffers; the same accessor layout for each layer's)
    _lane_tree_prog(
        r, "lane_kv_move.cpp", io + [ps] + [t for kv in tc + dc for t in kv], ct, cargs, size, ncores, rargs, acc=io
    )


class _Lane:
    """One lane's persistent per-round state (BatchedDFlashRunner: 32 users per lane)."""


class BatchedDFlashRunner:
    """Greedy DFlash for `users` sequences (each prefilled into its own KV slot) on the batched decode model. More than
    32 users run as lanes of 32: every lane's round (draft, verify, context, acceptance: the batch-32 passes on the
    lane's users) in one trace, the weights and the passes' buffers shared."""

    ROWS = 256  # rows per pass: users per lane x block

    def __init__(self, generator, model, page_table, kv_cache, users=32, window=1024, eos_ids=(200002, 200012),
                 ring=None, block=None, share=None, rows_per_pass=None, cache_users=None):  # fmt: skip
        """ring: the drafter's per-user cache as a ring of `ring` blocks (BatchedDraft; with more than one lane, 24 by
        default: the window's 1024 positions + a block). share: a runner over the same users (prefilled) whose drafter
        (weights, caches with the prompt context) and grouped MoE weights this one uses, with its own block.
        cache_users: drafter caches to allocate when more than `users` (spare caches for rows that hold no user)."""
        from .capture import TargetCapture

        self.generator, self.model, self.kv_cache = generator, model, kv_cache
        mesh = model.mesh_device
        self.mesh = mesh
        self.total_users = users
        # rows per verify / draft pass: 256, or 512 from 128 users (one pass of 128 users x 4 rows / 256 x 2; measured at
        # ISL 256, 512 new tokens: 128 users 101.5 tok/s/user vs 89.4 with 2-row blocks in 256-row passes, 256 users
        # 55.7 vs 45.2 with two 256-row passes; at 64 users 8 rows in a 512-row pass 155 vs 167 with 4 rows in 256)
        self.ROWS = rows_per_pass or (512 if users >= 128 else self.ROWS)
        # block: the draft / verify block per user; a lane holds ROWS / block users. Default: the largest block that keeps
        # every user in one pass, at least 2 and at most the checkpoint's 8: 8 rows at 32 users, 4 at 64 and 128, 2 at 256
        # (256-row passes, ISL 256, 256 new tokens: 32 users 8 rows 247 vs 4 rows 207 tok/s/user; 64 users 4 rows 169 vs
        # 8 rows 124)
        if block is None:
            ckpt = load_draft_config(draft_snapshot())["block_size"]
            block = max(2, min(ckpt, self.ROWS // max(users, 1)))
            block = 1 << (block.bit_length() - 1)  # (a power of 2: the block attention's row counts)
        self.LANE = self.ROWS // block
        lanes = max(1, users // self.LANE)
        assert users == self.LANE * lanes or (lanes == 1 and users <= self.LANE)
        users = min(users, self.LANE)  # (a lane's users)
        self.users = users
        self.page_table_host = page_table
        self.V = model.vocab_size
        self.eos_ids = set(eos_ids)
        max_pos = page_table.shape[-1] * 64
        if ring is None and self.total_users > 32:  # (more users: the drafter's cache only holds its window)
            ring = 24
        if share is not None:
            ring = share.draft.ring
        self.draft = BatchedDraft(mesh, model, max_pos, users, window=window, ring=ring,
                                  cache_users=max(self.total_users, cache_users or 0),
                                  block=block, share=share.draft if share is not None else None)  # fmt: skip
        self.block = B = self.draft.block
        self.rows = users * B
        if share is not None:
            self.capture = share.capture
        else:
            self.capture = TargetCapture(model, self.draft.target_layer_ids)
            self.capture.on_device = True  # (the prompt features stay on the device: no host round trip per user)
        kv = kv_cache[0] if isinstance(kv_cache[0][0], list) else kv_cache
        self.page_table = _replicate(mesh, page_table[:users].contiguous(), ttnn.int32)
        swr = os.environ.get("DFLASH_SWR", "0") == "1"
        self.swa_page_table = (_replicate(mesh, torch.zeros_like(page_table[:users]).contiguous(), ttnn.int32) if swr
                               else self.page_table)  # fmt: skip
        self.verify = BatchedVerify(model, self.page_table, kv, users, B, self.draft.target_layer_ids,
                                    moe_copies=share is None,
                                    sinks=share.verify.sinks if share is not None else None)  # fmt: skip
        self.verify.trans_rows = self.draft.rope.get_both_trans_mats()["prefill"]  # (the target's RoPE)
        from .grouped_moe import GroupedMoE

        # the verify MoE on only the routed (row, expert) pairs
        if share is not None:
            self.verify.grouped = GroupedMoE(mesh, None, self.verify.hidden, rows=self.rows, share=share.verify.grouped)
            for t in self.verify.oproj_w:  # (the share's copies)
                t.deallocate(True)
            self.verify.oproj_w = share.verify.oproj_w
        else:
            self.verify.grouped = GroupedMoE(mesh, self.verify.moe, self.verify.hidden, rows=self.rows)
            for W in self.verify.moe:  # (the interleaved copies were only the relayout's source)
                for k in ("gate", "up", "down"):
                    W.pop(k).deallocate(True)
        # the plain batched decode's dense MoE streams the same relaid gate|up pages (experts/decode.py
        # _dense_gate_up_stream: gate, up and SwiGLU in one program)
        for li, layer in enumerate(model.layers):
            layer.mlp.experts.gu_relaid = (self.verify.grouped.layers[li]["gate_up"], self.verify.grouped.gu_split)
        U = users
        put = lambda t: ttnn.from_torch(t, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip
        self.lanes = []
        for l in range(lanes):
            lane = _Lane()
            u0 = l * U
            lane.u0 = u0
            lane.page_table = (
                self.page_table if l == 0 else _replicate(mesh, page_table[u0 : u0 + U].contiguous(), ttnn.int32)
            )
            lane.swa_page_table = (
                self.swa_page_table
                if l == 0 or not swr
                else _replicate(mesh, torch.zeros_like(page_table[u0 : u0 + U]).contiguous(), ttnn.int32)
            )
            lane.draft_page_table = (self.draft.page_table if l == 0 else
                                     _replicate(mesh, self.draft.user_tables[u0 : u0 + U].contiguous(), ttnn.int32))  # fmt: skip
            # persistent per-round inputs (the traces' inputs)
            z = torch.zeros(users, dtype=torch.int32)
            lane.d_tokens = _replicate(mesh, torch.zeros(1, self.rows, dtype=torch.int32), ttnn.uint32)
            lane.v_tokens = _replicate(mesh, torch.zeros(1, self.rows, dtype=torch.int32), ttnn.uint32)
            # per-step positions, then (entry B) every row's position user-major (8 u + i: start_u + i, block attention)
            lane.pos = [_replicate(mesh, z, ttnn.int32) for _ in range(B)] + [
                _replicate(mesh, torch.zeros(self.rows, dtype=torch.int32), ttnn.int32)
            ]
            lane.bound = _replicate(mesh, z, ttnn.int32)
            lane.pos_rows = _replicate(mesh, torch.zeros(1, self.rows, dtype=torch.int32), ttnn.uint32)
            # the per-round inputs travel as two packed host writes (int32: per-step positions, user-major positions,
            # the draft bound; uint32: the draft tokens, per-row positions), unpacked on device into the tensors above
            # at the start of a pass (one host-to-device copy each instead of 11)
            lane.unpack_i = [(t, [U]) for t in lane.pos[:B]] + [(lane.pos[B], [self.rows]), (lane.bound, [U])]
            lane.unpack_u = [(lane.d_tokens, [1, self.rows]), (lane.pos_rows, [1, self.rows])]
            n_i = sum(math.prod(shape) for _, shape in lane.unpack_i)
            n_u = sum(math.prod(shape) for _, shape in lane.unpack_u)
            lane.in_i = _replicate(mesh, torch.zeros(1, n_i, dtype=torch.int32), ttnn.int32)
            lane.in_u = _replicate(mesh, torch.zeros(1, n_u, dtype=torch.int32), ttnn.uint32)
            # each user's last start position (its token budget; put: FLOAT32)
            lane.limit = put(torch.zeros(1, 1, 1, U))
            if LANE_KCAP:  # each user's last allocated KV position: the device's accepted drafts stop there, as the
                # host's commit does when a row's later KV slots are not allocated yet
                lane.kcap = put(torch.full((1, 1, 1, U), 1.0e7))
            # lookup drafts written by the host: row i * U + u >= 0 replaces the drafter's token there (-1: keep)
            lane.look = put(torch.full((1, 1, self.rows, 1), -1.0))
            lane.look_on = False
            # DFLASH_SAMPLE: each lane user's [seed, inv_temp Q16, top_k, top_p Q16] (host-written; greedy by default)
            lane.samp = _replicate(
                mesh, torch.tensor([0, 65536, 1, 65536] * U, dtype=torch.int32).reshape(1, 4 * U), ttnn.uint32
            )
            lane.samp_w = None
            lane.round_out = None
            if LANE_TREE and B == 8 and SAMPLE_LEV and LANE_KCAP and not ENCIN:
                # (DFLASH_LANE_TREE) the round's logical positions, the block attention's flagged positions, the moves
                lane.vpos_rows = _replicate(mesh, torch.zeros(1, self.rows, dtype=torch.int32), ttnn.uint32)
                lane.pos_ba = _replicate(mesh, torch.zeros(self.rows, dtype=torch.int32), ttnn.int32)
                lane.tree_mv = _replicate(mesh, torch.zeros(1, 16 * U, dtype=torch.int32), ttnn.int32)
            self.lanes.append(lane)
        # the next round's inputs are computed on device at the end of a round (acceptance on device): every traced
        # round is queued before the previous round's result is read
        self.iota8 = put(torch.arange(B).float().reshape(1, 1, B, 1).expand(1, 1, B, U).contiguous())  # row i: i
        self.mask_rest = put(torch.full((1, 1, 1, self.rows - U), float(self.draft.mask_token_id)))
        self.first_step = ttnn.from_torch(
            (torch.arange(self.rows) < users).float().reshape(1, 1, 1, self.rows),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        self.lane_tree = getattr(self.lanes[0], "pos_ba", None) is not None
        if self.lane_tree:
            if self.rows % TILE:
                self.lane_tree = False
                for lane in self.lanes:
                    del lane.vpos_rows, lane.pos_ba, lane.tree_mv
            else:
                for ba in (self.verify.block_attn, self.verify.swin_attn):
                    for inst in ba.inst.values():
                        inst.lane_tree = True  # (BA_LANE_TREE: a no-op for chain users)
                logger.info(f"DFLASH_LANE_TREE: {users}-user lanes, gate {LANE_TREE_GATE}")
        for lane in self.lanes:  # (DFLASH_TAIL_FUSE where its shapes fit)
            self._use(lane)
            lane.tail_ok = TAIL_FUSE and not SAMPLE and _tail_supported(self)
        self._use(self.lanes[0])
        self.traces = None
        hold_prefill_l1(model)

    def _use(self, lane):
        """The passes read lane's inputs and page tables (the attributes they use are set to lane's tensors)."""
        for k in (
            "d_tokens",
            "v_tokens",
            "pos",
            "bound",
            "pos_rows",
            "unpack_i",
            "unpack_u",
            "in_i",
            "in_u",
            "limit",
            "look",
            "samp",
        ):
            setattr(self, k, getattr(lane, k))
        self.kcap = getattr(lane, "kcap", None)
        for k in ("vpos_rows", "pos_ba", "tree_mv"):  # (DFLASH_LANE_TREE)
            setattr(self, k, getattr(lane, k, None))
        self.page_table = lane.page_table
        self.verify.page_table = lane.page_table
        self.swa_page_table = lane.swa_page_table
        self.verify.swa_page_table = lane.swa_page_table
        self.draft.page_table = lane.draft_page_table
        self.lane = lane

    def prefill(self, prompts, u0=0):
        """prompts: users u0, u0 + 1, ...; returns their first tokens."""
        hold_prefill_l1(self.model)
        firsts = []
        for u, p in enumerate(prompts, start=u0):
            logits = self.generator.prefill_forward_text(
                torch.tensor([p]),
                # the generator takes the page table rows of the prompts it is given (row 0 for a one-prompt call):
                # this user's row (the whole table wrote every user's K/V into user 0's blocks)
                page_table=self.page_table_host[u : u + 1],
                kv_cache=self.kv_cache,
                prompt_lens=[len(p)],
                empty_slots=[u % 32],  # (the model's batch: 32 slots; the page table row picks the blocks)
                enable_trace=False,
                warmup_prefill=False,
            )
            firsts.append(int(logits.reshape(-1)[: self.V].float().argmax()))
            features = self.capture.prefill_features_device()
            self.draft.add_prompt_context(features, user=u, n=len(p))
            features.deallocate(True)
        return firsts

    # -- passes (eager, or captured once and replayed) ----------------------------------------------------------------
    def _rot_mats(self):
        return self.draft.rows_cos_sin(self.pos_rows)

    def _unpack(self):
        """The packed per-round inputs into their tensors (slices of the two packed rows)."""
        if getattr(self.lane, "tail_ok", False):
            return _tail_unpack(self)
        for pack, parts in ((self.in_i, self.unpack_i), (self.in_u, self.unpack_u)):
            off = 0
            for dst, shape in parts:
                n = math.prod(shape)
                part = ttnn.reshape(ttnn.slice(pack, [0, off], [1, off + n]), shape)
                ttnn.copy(part, dst)
                part.deallocate(True)
                off += n

    def _draft_pass(self):
        self._unpack()
        rot = self._rot_mats()
        out = self.draft.draft(self.d_tokens, self.pos, rot, self.bound)
        for t in rot:
            t.deallocate(True)
        return out

    def _verify_pass(self):
        self._unpack()  # (the step-by-step path may run verify without a draft pass)
        rot = self._rot_mats()  # every verify row's cos / sin: the target's layers and the drafter's context
        out, features = self.verify.forward(self.v_tokens, self.pos, rot)
        self.draft.context(features, self.pos, rot)
        features.deallocate(True)
        for t in rot:
            t.deallocate(True)
        return out

    def _round_pass(self):
        """A whole round on the device: draft, the devices' argmax combined, the verify block [last token, 7 drafts]
        built from it, verify + context. Returns the draft and verify token ids ([1, 1, rows, 1] FLOAT32)."""
        if getattr(self.lane, "tail_ok", False):
            return self._round_pass_fused()
        _lp(None, self.mesh)
        self._unpack()
        dl = getattr(self.lane, "dl", None) is not None
        if dl:  # (DFLASH_DEV_LOOK on the unfused / DFLASH_SAMPLE path: the device lookup writes the look tile itself)
            _devlook.start(self)
        rot = self._rot_mats()  # (the draft block's positions are the verify block's: one cos / sin for the round)
        _lp("unpack_rot", self.mesh)
        d_out = self.draft.draft(self.d_tokens, self.pos, rot, self.bound)
        _lp("draft", self.mesh)
        d_tok, v_tokens = self._draft_tail(d_out)
        _lp("draft_combine_glue", self.mesh)
        tree = getattr(self, "lane_tree", False)
        if tree:  # (DFLASH_LANE_TREE: the verify rows at their logical positions, the tree's masks)
            for t in rot:
                t.deallocate(True)
            rot = self.draft.rows_cos_sin(self.vpos_rows)
            self.verify.pos_ba = self.pos_ba
        out, features = self.verify.forward(v_tokens, self.pos, rot)
        self.verify.pos_ba = None
        v_tokens.deallocate(True)
        self.draft.context(features, self.pos, rot)
        features.deallocate(True)
        for t in rot:
            t.deallocate(True)
        _lp("draft_context", self.mesh)
        if self.verify.sampler is not None:
            g = self.verify.sampler.gather(out)
            lev = None
            encr = None
            if getattr(self, "_dg", None) is not None and ENCIN:  # (the kernel reads d_tok / look itself)
                lev = (self._dg, self._dg_row0, d_tok, self.look)
            elif getattr(self, "_dg", None) is not None:  # (DFLASH_SAMPLE_LEV) each row's proposed draft, lookup flag
                flag = ttnn.ge(self.look, 0.0)
                enc = ttnn.add(d_tok, ttnn.multiply(flag, 1048576.0))
                flag.deallocate(True)
                encr = ttnn.reshape(ttnn.to_layout(ttnn.typecast(ttnn.transpose(enc, -2, -1), ttnn.uint32),
                                                   ttnn.ROW_MAJOR_LAYOUT), [1, self.rows])  # fmt: skip
                enc.deallocate(True)
                lev = (self._dg, self._dg_row0, encr)
            if tree:
                v_tok = self.verify.sampler.sample(g, self.mesh, self.vpos_rows, self.samp, self.users, lev=lev,
                                                   tree=self.pos_ba)  # fmt: skip
            else:
                v_tok = self.verify.sampler.sample(g, self.mesh, self.pos_rows, self.samp, self.users, lev=lev)
            for t in g:
                t.deallocate(True)
            if lev is not None:
                for t in self._dg:
                    t.deallocate(True)
                if encr is not None:
                    encr.deallocate(True)
                self._dg = None
        else:
            v_tok = self.verify.argmax.combine(out, self.mesh)
        for t in out:
            t.deallocate(True)
        _lp("verify_argmax_combine", self.mesh)
        if tree:  # (DFLASH_LANE_TREE: the accepted path as a chain, its K / V to the logical positions)
            _lane_tree_walk(self, d_tok, v_tok)
            _lane_kv_move(self)
            _lp("tree_walk_move", self.mesh)
        self._next_inputs(d_tok, v_tok)
        if dl:  # (DFLASH_DEV_LOOK: the emitted tokens (sampled or argmax) into the history, the gate EMAs)
            _devlook.end(self, d_tok, v_tok, self.kcap if LANE_KCAP else None)
        _lp("next_inputs", self.mesh)
        return d_tok, v_tok

    def _draft_tail(self, d_out, free=True):
        """The drafter's per-device argmax (d_out; freed after the combine with free) -> d_tok [1, 1, rows, 1] FLOAT32
        (the drafts; host lookup drafts where written) and the verify token input [1, rows] UINT32 [last tokens,
        drafts]."""
        if self.draft.sampler is not None:  # (DFLASH_SAMPLE_LEV) the drafts drawn from the drafter's top-32
            dg = self.draft.sampler.gather(d_out)
            row0 = (self.users // TILE) * TILE  # (the drafter's LM head skips the first row tile)
            tree = getattr(self, "lane_tree", False)
            d_dr = self.draft.sampler.sample(dg, self.mesh, self.pos_rows, self.samp, self.users, rows=self.rows,
                                             row0=row0, salt=_LaneSample.DRAFT_SALT,
                                             tree="draft" if tree else None)  # fmt: skip
            if tree:  # (DFLASH_LANE_TREE: the gate, the tree's slots 4 .. 7, logical / flagged positions)
                d_samp = d_dr
                d_dr = _lane_tree_glue(self, d_samp)
                d_samp.deallocate(True)
            self._dg, self._dg_row0 = dg, row0
        else:
            d_dr = self.draft.argmax.combine(d_out, self.mesh)
        if free:
            for t in d_out:
                t.deallocate(True)
        om = ttnn.ge(self.look, 0.0)  # (host lookup drafts replace the drafter's where written)
        d_tok = ttnn.where(om, self.look, d_dr)
        om.deallocate(True)
        d_dr.deallocate(True)
        row = ttnn.transpose(d_tok, -2, -1)  # [1, 1, 1, rows]
        lasts = ttnn.typecast(ttnn.to_layout(self.d_tokens, ttnn.TILE_LAYOUT), ttnn.float32)  # rows 0-31: last tokens
        vt = ttnn.where(self.first_step, ttnn.reshape(lasts, [1, 1, 1, self.rows]), row)
        row.deallocate(True)
        lasts.deallocate(True)
        v_tokens = ttnn.reshape(ttnn.to_layout(ttnn.typecast(vt, ttnn.uint32), ttnn.ROW_MAJOR_LAYOUT), [1, self.rows])
        vt.deallocate(True)
        return d_tok, v_tokens

    def _round_pass_fused(self):
        """_round_pass with DFLASH_TAIL_FUSE: the unpack, each argmax combine (+ the glue / the acceptance) in one
        program each (one all-gather of the packed (value, index) per combine); the same outputs bit for bit."""
        _lp(None, self.mesh)
        _tail_unpack(self)
        dl = getattr(self.lane, "dl", None) is not None
        if dl:  # (DFLASH_DEV_LOOK: this round's lookup from the device history, before the draft tail reads it)
            _devlook.start(self)
        rot = self._rot_mats()
        _lp("unpack_rot", self.mesh)
        pk = self.draft.draft(self.d_tokens, self.pos, rot, self.bound)
        _lp("draft", self.mesh)
        d_tok, v_tokens = _tail_draft(self, pk)
        for t in pk:
            t.deallocate(True)
        _lp("draft_combine_glue", self.mesh)
        pk, features = self.verify.forward(v_tokens, self.pos, rot)
        v_tokens.deallocate(True)
        self.draft.context(features, self.pos, rot)
        features.deallocate(True)
        for t in rot:
            t.deallocate(True)
        _lp("draft_context", self.mesh)
        v_tok = _tail_accept(self, pk, d_tok)
        for t in pk:
            t.deallocate(True)
        if dl:  # (DFLASH_DEV_LOOK: the accepted tokens into the history, the gate EMAs)
            _devlook.end(self, d_tok, v_tok, self.kcap if LANE_KCAP else None)
        _lp("verify_tail", self.mesh)
        return d_tok, v_tok

    def _next_inputs(self, d_tok, v_tok):
        """The acceptance on device: per user the drafts up to the first mismatch with the target (k), the next start
        start + k + 1 (capped at the user's budget: finished users repeat their block), the target's token at row k as
        the next last token; the next round's packed inputs written from them (FLOAT32 math: ids < 2^24 are exact)."""
        U, B = self.users, self.block
        d8, v8 = (ttnn.reshape(ttnn.transpose(t, -2, -1), [1, 1, B, U]) for t in (d_tok, v_tok))  # [row i, user u]
        m = ttnn.eq(ttnn.slice(d8, [0, 0, 1, 0], [1, 1, B, U]), ttnn.slice(v8, [0, 0, 0, 0], [1, 1, B - 1, U]))
        run = ttnn.slice(m, [0, 0, 0, 0], [1, 1, 1, U])
        k = ttnn.clone(run)
        for i in range(1, B - 1):  # leading matches: the running product of the row matches
            run = ttnn.multiply(run, ttnn.slice(m, [0, 0, i, 0], [1, 1, i + 1, U]), output_tensor=run)
            k = ttnn.add(k, run, output_tensor=k)
        run.deallocate(True)
        m.deallocate(True)
        if not LANE_KCAP:  # (the op order of the tree before LANE_KCAP)
            last = ttnn.sum(
                ttnn.multiply(ttnn.eq(self.iota8, k), v8), dim=2, keepdim=True
            )  # the target's token at row k
        bound = ttnn.slice(self.in_i, [0, 2 * self.rows], [1, 2 * self.rows + U])  # start + B - 1 (int32)
        start = ttnn.typecast(ttnn.to_layout(ttnn.reshape(bound, [1, 1, 1, U]), ttnn.TILE_LAYOUT), ttnn.float32)
        if LANE_KCAP:
            if self.kcap is not None:  # k <= last allocated position - anchor (anchor = start + B - 1 - (B - 1))
                cap = ttnn.add(ttnn.subtract(self.kcap, start), float(B - 1))  # (FLOAT32: exact positions)
                if cap.dtype != k.dtype:  # (k <= B - 1: a cap below B is exact in any dtype)
                    cap = ttnn.typecast(cap, k.dtype)
                k = ttnn.minimum(k, cap, output_tensor=k)
                cap.deallocate(True)
            last = ttnn.sum(
                ttnn.multiply(ttnn.eq(self.iota8, k), v8), dim=2, keepdim=True
            )  # the target's token at row k
        start = ttnn.minimum(ttnn.add(start, k, output_tensor=start) - float(B - 2), self.limit)  # + k + 1
        steps = ttnn.add(self.iota8, start)  # [i, u]: start_u + i
        rows_i = ttnn.reshape(steps, [1, 1, 1, self.rows])
        rows_u = ttnn.reshape(ttnn.transpose(steps, -2, -1), [1, 1, 1, self.rows])
        vi = ttnn.concat([rows_i, rows_u, start + float(B - 1)], dim=-1)
        vu = ttnn.concat([last, self.mask_rest, rows_i], dim=-1)
        for src, dst, dtype in ((vi, self.in_i, ttnn.int32), (vu, self.in_u, ttnn.uint32)):
            t = ttnn.reshape(ttnn.to_layout(ttnn.typecast(src, dtype), ttnn.ROW_MAJOR_LAYOUT), list(dst.shape))
            ttnn.copy(t, dst)
            t.deallocate(True)

    def capture_traces(self):
        """One trace for the whole round (draft, verify, context and the acceptance: no host round trip between draft
        and verify; every lane's round, one after the other), replayed by generate."""
        mesh = self.mesh
        self.release_traces()
        for lane in self.lanes:  # (compile)
            self._use(lane)
            for i, t in enumerate(self._round_pass()):
                if getattr(lane, "out_bufs", None) is not None:
                    ttnn.copy(t, lane.out_bufs[i])
                t.deallocate(True)
        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
        for lane in self.lanes:
            self._use(lane)
            outs = self._round_pass()
            if getattr(lane, "out_bufs", None) is not None:  # (alloc_round_out: the ids copied into resident tensors)
                for o, b in zip(outs, lane.out_bufs):
                    ttnn.copy(o, b)
                    o.deallocate(True)
                outs = lane.out_bufs
            lane.round_out = outs
        ttnn.end_trace_capture(mesh, tid, cq_id=0)
        self._use(self.lanes[0])
        self.round_out = self.lanes[0].round_out
        self.traces = (tid,)
        hold_prefill_l1(self.model)  # (the passes' first run allocated more resident L1: all-reduce scratch, outputs)

    def alloc_round_out(self):
        """Resident tensors for the traced round's token ids (one eager round's outputs, kept), allocated before any
        trace is captured: with several runners sharing a drafter (one trace each), an output allocated by a later
        capture could sit in memory an earlier trace's intermediates use when it replays."""
        for lane in self.lanes:
            self._use(lane)
            lane.out_bufs = self._round_pass()
        self._use(self.lanes[0])

    def release_traces(self):
        if self.traces is not None:
            ttnn.synchronize_device(self.mesh)
            for t in self.traces:
                ttnn.release_trace(self.mesh, t)
        self.traces = None

    def _set_inputs(self, starts, lasts):
        """starts / lasts: per user (all lanes' users, or one lane's)."""
        mesh, U, B = self.mesh, self.users, self.block
        lanes = self.lanes if len(starts) == self.total_users else [self.lane]
        for l, lane in enumerate(lanes):
            toks = torch.full((1, self.rows), self.draft.mask_token_id, dtype=torch.int32)
            toks[0, :U] = torch.tensor(lasts[l * U : (l + 1) * U], dtype=torch.int32)
            st = torch.tensor(starts[l * U : (l + 1) * U], dtype=torch.int32)
            steps = st[None] + torch.arange(B)[:, None]  # [step i, user u]: start_u + i
            vi = torch.cat([steps.reshape(-1), steps.T.reshape(-1), st + B - 1])
            vu = torch.cat([toks.reshape(-1), steps.reshape(-1)])
            _copy(mesh, lane.in_i, vi.reshape(1, -1), ttnn.int32)
            _copy(mesh, lane.in_u, vu.reshape(1, -1), ttnn.uint32)

    def set_look(self, look):
        """look: torch [1, 1, rows, 1] float (-1: the drafter's token) for the current lane, or None (all -1)."""
        lane = self.lane
        if look is None:
            if not lane.look_on:
                return
            look = torch.full((1, 1, self.rows, 1), -1.0)
        lane.look_on = look is not None and bool((look >= 0).any())
        ttnn.copy_host_to_device_tensor(
            _replicate(self.mesh, look, ttnn.float32, layout=ttnn.TILE_LAYOUT, device=False), lane.look
        )

    def _accept(self, ids, accept, done, dr, post, u0=0):
        """Each user's drafts up to the first mismatch with the target's tokens, plus the target's next token (the
        lane of users u0 .. u0 + 31)."""
        U, B = self.users, self.block
        for u in range(U):
            d = [dr[i * U + u] for i in range(1, B)]
            p = [post[i * U + u] for i in range(B)]
            k = 0
            while k < B - 1 and d[k] == p[k]:
                k += 1
            if not done(u0 + u):
                ids[u0 + u] += d[:k] + [p[k]]
                accept[u0 + u].append(k + 1)

    def _enqueue_round(self):
        """Queue one traced round and non-blocking reads of its token ids. Returns (host tensors, event)."""
        ttnn.execute_trace(self.mesh, self.traces[0], cq_id=0, blocking=False)
        if _HOSTBUF:
            host = [_hostbuf_read(self, (id(lane), i), t) for lane in self.lanes for i, t in enumerate(lane.round_out)]
        else:
            host = [t.cpu(blocking=False) for lane in self.lanes for t in lane.round_out]
        return host, ttnn.record_event(self.mesh, 0)

    def _generate_queued(self, ids, lens, accept, done, times, max_new_tokens):
        """Traced rounds with the acceptance on device (b1's queued rounds): round r + 1 is queued before round r's
        result is read (the device writes its inputs), so the host's read and bookkeeping overlap the next round."""
        U, N = self.users, self.total_users
        for lane in self.lanes:
            us = range(lane.u0, lane.u0 + U)
            limit = torch.tensor([lens[u] + max_new_tokens for u in us], dtype=torch.float32).reshape(1, 1, 1, U)
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(limit, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh)),
                lane.limit,
            )  # fmt: skip
        t = time.perf_counter()
        pending = [self._enqueue_round()]
        while pending:
            # a round adds at most B tokens: queue the next one unless every user may finish with this one
            if len(pending) == 1 and any(len(ids[u]) - lens[u] + self.block < max_new_tokens for u in range(N)):
                pending.append(self._enqueue_round())
            host, event = pending.pop(0)
            ttnn.event_synchronize(event)
            for l, lane in enumerate(self.lanes):
                dr, post = (ttnn.to_torch(ttnn.get_device_tensors(h)[0]).reshape(-1).long().tolist()
                            for h in host[2 * l : 2 * l + 2])  # fmt: skip
                self._accept(ids, accept, done, dr, post, lane.u0)
            now = time.perf_counter()
            times.append((now - t, now - t, 0.0, 0.0))
            t = now
            if all(done(u) for u in range(N)):
                break
            if not pending:
                pending.append(self._enqueue_round())
        if pending:  # a round queued past the end: let it finish
            ttnn.synchronize_device(self.mesh)

    def generate(self, prompts, max_new_tokens, firsts):
        """Returns (per-user new tokens, per-user accepted counts, per-round seconds). A user's new tokens (the first one
        is the prefill's) are at most max_new_tokens, up to and including its first EOS, as in the batch-1 runner (a
        round appends its whole accepted block, which can pass either limit); the accepted counts keep every round."""
        mesh = self.mesh
        U = len(prompts)
        lens = [len(p) for p in prompts]
        ids = [list(p) + [f] for p, f in zip(prompts, firsts)]
        accept = [[] for _ in range(U)]
        times = []

        def done(u):
            return len(ids[u]) - lens[u] >= max_new_tokens or bool(set(ids[u][lens[u] :]) & self.eos_ids)

        while not all(done(u) for u in range(U)):
            t0 = time.perf_counter()
            starts = [len(ids[u]) - 1 for u in range(U)]
            lasts = [ids[u][-1] for u in range(U)]
            self._set_inputs(starts, lasts)
            t1 = time.perf_counter()
            if self.traces is not None:  # traced rounds, queued
                self._generate_queued(ids, lens, accept, done, times, max_new_tokens)
                break
            assert len(self.lanes) == 1, "more than one lane: traced rounds only"
            # eager: the draft pass, the verify block from its drafts on the host, verify + context
            d_out = self._draft_pass()
            dr = self.draft.argmax.host(d_out)
            t2 = time.perf_counter()
            for t in d_out:
                t.deallocate(True)
            vt = torch.tensor(lasts + dr[U:], dtype=torch.int32).reshape(1, self.rows)
            _copy(mesh, self.v_tokens, vt, ttnn.uint32)
            t3 = time.perf_counter()
            v_out = self._verify_pass()
            post = self.verify.argmax.host(v_out)
            t4 = time.perf_counter()
            for t in v_out:
                t.deallocate(True)
            self._accept(ids, accept, done, dr, post)
            t5 = time.perf_counter()
            times.append((t5 - t0, t2 - t1, t4 - t3, (t1 - t0) + (t3 - t2) + (t5 - t4)))  # round, draft, verify, host
        out = []
        for u in range(U):
            toks = ids[u][lens[u] : lens[u] + max_new_tokens]
            out.append(toks[: next((i + 1 for i, t in enumerate(toks) if t in self.eos_ids), len(toks))])
        return out, accept, times
