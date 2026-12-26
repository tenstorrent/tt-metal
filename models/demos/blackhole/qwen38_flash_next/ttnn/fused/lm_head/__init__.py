# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``lm_head``: the decode LM head (hidden all-gather 640 -> 2560 and the 2560 x 62080 vocabulary matmul, written
straight into the logits) as ONE program.

The BF8 weight is stored bank-blocked (``blocked_host``): the 485 four-column groups of a device's vocabulary slice are
dealt to the 8 DRAM banks in contiguous runs of GROUPS_PER_BANK, and each group's 80 x 4 tiles are contiguous in its
bank, so a worker's groups are one contiguous run and every read is KB x NC tiles (34.8 KB). An exchange core
all-gathers row 0 of the four 640-wide hidden slices over the TP4 line from inside the program (``kernels/xchg.cpp`` on
``halfprog``) and multicasts the row; WORKERS_PER_BANK cores per bank stream their groups from program start
(``mm_reader.cpp``), run the matmul (``mm_compute.cpp``, fp32 dest, HiFi2 as the chunk linears) and write each output
tile at its vocabulary position (``mm_writer.cpp``). Replaces the all_gather, the interleaved-to-sharded copy, the eight
chunk linears, their sharded-to-interleaved copies and the concat (19 programs). The tiles are the chunk weights' tiles,
so the BF8 quantization is identical. Opt-in: ``QWEN38_FUSED=lm_head``; the blocked weight is a model I/O artifact
built only when the kernel is on; the per-mesh buffers are created at LM-head construction, before any capture.
``QWEN38_LM_HEAD_STAMPS=1`` writes per-core stage stamps to ``resources(mesh).stamps``.
"""

from __future__ import annotations

import os

import ttnn

from .. import halfprog
from .. import program as fp
from ..registry import BITWISE, FusedKernel, register

NAME = "lm_head"
TP_SIZE = 4
HIDDEN = 2560
LOCAL_HIDDEN = HIDDEN // TP_SIZE
TILES = LOCAL_HIDDEN // fp.TILE
CHUNK = TILES * 64  # row 0 of a BF16 tile: the face-0 and face-1 halves, 2 x 32 B
SLOT = TP_SIZE * CHUNK
K_TILES = HIDDEN // fp.TILE
KB = 8
NC = 4  # columns per group
W_DEPTH_BLOCKS = 3
LOCAL_VOCAB = 62080
VOCAB_TILES = LOCAL_VOCAB // fp.TILE
GROUPS = VOCAB_TILES // NC  # 485
BANKS = 8
GROUPS_PER_BANK = -(-GROUPS // BANKS)  # 61; the last bank's tail groups are zero padding, never read
BLOCK_ROWS = GROUPS_PER_BANK * HIDDEN  # rows of a bank shard: [group][k] x NC tiles wide
BLOCK_WIDTH = BANKS * NC * fp.TILE  # 1024 columns per device
WORKERS_PER_BANK_ENV = "QWEN38_LM_HEAD_WORKERS_PER_BANK"
DEFAULT_WORKERS_PER_BANK = 4
SEM_PACKED, SEM_READY, SEM_ROW = 0, 1, 2
CB_IN0, CB_W, CB_STAMP, CB_XSCRATCH, CB_STAGING, CB_OUT = 0, 1, 7, 8, 9, 16
STAMPS_ENV = "QWEN38_LM_HEAD_STAMPS"
XCHG = fp.kernel_source(NAME, "xchg.cpp")
MM_READER = fp.kernel_source(NAME, "mm_reader.cpp")
MM_COMPUTE = fp.kernel_source(NAME, "mm_compute.cpp")
MM_WRITER = fp.kernel_source(NAME, "mm_writer.cpp")
_RESOURCES: dict[int, "Resources"] = {}


def blocked_host(columns):
    """``columns``: per device the [HIDDEN, LOCAL_VOCAB] slice of the LM head (bf16). Returns the global bank-blocked
    host tensor [1, 1, BLOCK_ROWS, devices x BLOCK_WIDTH]: device d's bank b shard holds, for each of its groups g
    (global group b x GROUPS_PER_BANK + g), the group's [HIDDEN, NC x 32] columns."""

    import torch

    out = []
    pad = GROUPS_PER_BANK * BANKS * NC * fp.TILE - LOCAL_VOCAB
    for slice_ in columns:
        if tuple(slice_.shape) != (HIDDEN, LOCAL_VOCAB):
            raise ValueError(f"LM-head device slice must be [{HIDDEN}, {LOCAL_VOCAB}], got {tuple(slice_.shape)}")
        padded = torch.nn.functional.pad(slice_, (0, pad))
        blocked = padded.reshape(HIDDEN, BANKS, GROUPS_PER_BANK, NC * fp.TILE).permute(2, 0, 1, 3)
        out.append(blocked.reshape(BLOCK_ROWS, BLOCK_WIDTH))
    return torch.cat(out, dim=1).reshape(1, 1, BLOCK_ROWS, len(columns) * BLOCK_WIDTH).contiguous()


def blocked_memory_config(mesh) -> ttnn.MemoryConfig:
    banks = int(mesh.dram_grid_size().x)
    if banks != BANKS:
        raise ValueError(f"the bank-blocked LM head expects {BANKS} DRAM banks, got {banks}")
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(BANKS - 1, 0))})
    spec = ttnn.ShardSpec(grid, (BLOCK_ROWS, NC * fp.TILE), ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, spec)


def split(items, parts: int):
    """``items`` into ``parts`` contiguous runs whose lengths differ by at most one."""

    base, extra = divmod(len(items), parts)
    runs, start = [], 0
    for i in range(parts):
        size = base + (1 if i < extra else 0)
        runs.append(items[start : start + size])
        start += size
    return runs


class Resources:
    """Per mesh: the group, the placement, each worker's group run and the persistent buffers the program addresses."""

    def __init__(self, mesh, weight) -> None:
        if tuple(int(v) for v in weight.shape) != (1, 1, BLOCK_ROWS, BLOCK_WIDTH) or weight.dtype != ttnn.bfloat8_b:
            raise ValueError(f"lm_head needs the bank-blocked BF8 weight [1,1,{BLOCK_ROWS},{BLOCK_WIDTH}]")
        if weight.memory_config() != blocked_memory_config(mesh):
            raise ValueError(f"lm_head weight is not bank-blocked: {weight.memory_config()}")
        self.workers_per_bank = int(os.environ.get(WORKERS_PER_BANK_ENV, "") or DEFAULT_WORKERS_PER_BANK)
        self.group = halfprog.Group(mesh)
        self.placement = halfprog.Placement(mesh, self.workers_per_bank, roles={"xchg": 1})
        self.xchg = self.placement.role_cores["xchg"][0]
        self.out_tiles = VOCAB_TILES
        self.worker_groups = {}  # core -> (bank, first local group, groups)
        for bank in range(self.placement.banks):
            real = [g for g in range(GROUPS_PER_BANK) if bank * GROUPS_PER_BANK + g < GROUPS]
            cores = [c for c, b, _ in self.placement.workers if b == bank]
            for core, run in zip(cores, split(real, len(cores))):
                self.worker_groups[core] = (bank, run[0] if run else 0, len(run))
        covered = sum(n for _, _, n in self.worker_groups.values())
        if covered != GROUPS:
            raise AssertionError(f"LM-head workers cover {covered} of {GROUPS} groups")
        self.stamps_on = os.environ.get(STAMPS_ENV, "") == "1"
        self.round = halfprog.RoundBuffers(mesh, self.xchg, SLOT)
        # Ready on global semaphores (a raise on a program semaphore can be wiped by the caster's later launch)
        self.ready = halfprog.ready_globals(
            mesh, (NAME, tuple(self.xchg), self.placement.ncores - 1), self.placement.full
        )
        self.stage = halfprog.CastBuffer(self.placement, SLOT)
        self.stamps = halfprog.Stamps(self.placement)

    def read_stamps(self):
        return self.stamps.read({"xchg": [self.xchg], "workers": self.placement.worker_cores})


def resources(mesh, weight=None) -> Resources:
    """The mesh's resources; the first call (LM-head construction, before any capture) passes the blocked weight."""

    key = id(mesh)
    if key not in _RESOURCES:
        if weight is None:
            raise RuntimeError("lm_head resources are created at LM-head construction, with the blocked weight")
        _RESOURCES[key] = Resources(mesh, weight)
    return _RESOURCES[key]


def program(hidden, weight, out, res: Resources):
    """The mesh program: ``hidden`` local [1,1,1,640] bf16 (interleaved), ``weight`` the bank-blocked BF8 LM head,
    ``out`` local [1,1,1,62080] bf16 interleaved."""

    pl = res.placement
    xn = pl.noc(res.xchg)
    workers = pl.worker_cores
    w_set, x_set = halfprog.core_set(workers), halfprog.core_set([res.xchg])
    tile_bytes = fp.TILE_BYTES[ttnn.bfloat8_b]
    cbs = [
        fp.cb_descriptor(CB_IN0, ttnn.bfloat16, 2048, K_TILES, w_set),
        fp.cb_descriptor(CB_W, ttnn.bfloat8_b, tile_bytes, W_DEPTH_BLOCKS * KB * NC, w_set),
        fp.cb_descriptor(CB_OUT, ttnn.bfloat16, 2048, 2 * NC, w_set),
        fp.cb_descriptor(CB_STAGING, ttnn.bfloat16, 2048, NC, w_set),
        fp.cb_descriptor(CB_STAMP, ttnn.bfloat16, 64, 1, halfprog.core_set(workers + [res.xchg])),
        fp.cb_descriptor(CB_XSCRATCH, ttnn.bfloat16, TILES * 576, 1, x_set),
    ]
    semaphores = [fp.semaphore_descriptor(i, pl.full) for i in (SEM_PACKED, SEM_READY, SEM_ROW)]
    stamps = int(res.stamps_on)
    group = res.group
    xchg_ct = [group.devices, group.code, TILES, CHUNK, SEM_PACKED, SEM_READY, SEM_ROW, pl.ncores - 1]
    xchg_ct += [CB_STAMP, CB_XSCRATCH, stamps] + fp.accessor_args(hidden) + res.stamps.accessor_args()
    reader_ct = [CB_W, K_TILES, KB, NC, tile_bytes, SEM_READY]
    reader_rt, compute_rt, writer_rt = [], [], []
    stage = res.stage.address()
    for core, _, _ in pl.workers:
        bank, g0, groups = res.worker_groups[core]
        c = ttnn.CoreCoord(*core)
        reader_rt.append((c, [bank, g0, groups, weight.buffer_address(), xn.x, xn.y]))
        compute_rt.append((c, [groups]))
        first = (bank * GROUPS_PER_BANK + g0) * NC
        writer_rt.append((c, [stage, out.buffer_address(), groups, res.stamps.address(), pl.page(core), first]))
    compute_ct = [CB_IN0, CB_W, CB_OUT, K_TILES, KB, NC]
    writer_ct = [CB_IN0, CB_OUT, K_TILES, KB, SEM_ROW, NC, CB_STAMP, stamps, CB_STAGING]
    writer_ct += fp.accessor_args(out) + res.stamps.accessor_args()
    fixed = [
        fp.reader_kernel(MM_READER, w_set, reader_ct, reader_rt),
        fp.compute_kernel(MM_COMPUTE, w_set, compute_ct, compute_rt, fidelity=ttnn.MathFidelity.HiFi2, fp32_dest=True),
        fp.writer_kernel(MM_WRITER, w_set, writer_ct, writer_rt),
    ] + pl.filler_kernel(SEM_READY, res.xchg)
    core = ttnn.CoreCoord(*res.xchg)

    def exchange(rank, backward, forward):
        base = [rank, *res.round.args(), hidden.buffer_address(), stage, *pl.full_rect_args(), res.stamps.address()]
        base += [pl.page(res.xchg)]
        return [
            fp.reader_kernel(XCHG, x_set, xchg_ct, [(core, base + list(backward))], defines=group.defines()),
            fp.writer_kernel(XCHG, x_set, xchg_ct, [(core, base + list(forward))], defines=group.defines()),
        ]

    return halfprog.mesh_program(
        group, fixed, cbs, semaphores, exchange_core=res.xchg, exchange_kernels=exchange, ready=res.ready
    )


def run(hidden, weight, out, res: Resources):
    io = [hidden, res.round.land, res.stage.tensor, weight, res.stamps.tensor, out]
    return fp.run_program(
        io, program(hidden, weight, out, res), meta=fp.program_meta(NAME, "decode", outputs=[(out, 3)])
    )


def lm_head(head, hidden_shard):
    """Local logits [1,1,1,LOCAL_VOCAB] bf16 TILE in DRAM, as the chain's concat returns them."""

    mesh = hidden_shard.device()
    res = head.fused_lm_head_resources
    out = fp.allocate(
        (1, 1, 1, res.out_tiles * fp.TILE), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    run(hidden_shard, head.weights.lm_head_blocked, out, res)
    return out


def lm_head_composed(head, hidden_shard):
    return head._logits_chain(hidden_shard)


def admits(head, hidden_shard) -> bool:
    weights = head.weights
    mesh = hidden_shard.device()
    return (
        tuple(hidden_shard.shape) == (1, 1, 1, LOCAL_HIDDEN)
        and hidden_shard.dtype == ttnn.bfloat16
        and hidden_shard.layout == ttnn.TILE_LAYOUT
        and not hidden_shard.is_sharded()
        and weights.lm_head_dtype == ttnn.bfloat8_b
        and getattr(weights, "lm_head_blocked", None) is not None
        and tuple(int(v) for v in mesh.shape) == (1, TP_SIZE)
        and int(mesh.dram_grid_size().x) == 8
        and getattr(head, "fused_lm_head_resources", None) is not None
    )


register(
    FusedKernel(
        name=NAME,
        replaces="the decode LM head's all_gather 640 -> 2560, interleaved-to-sharded copy, chunk linears, their "
        "sharded-to-interleaved copies and the logits concat as one program with an in-kernel line exchange; BITWISE "
        "(the device test: equal to the chain on 4 devices x 3 instances), on by default",
        tolerance=BITWISE,
        fused=lm_head,
        composed=lm_head_composed,
        gate=None,
        admits=admits,
    )
)
