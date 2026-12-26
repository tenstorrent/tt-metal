# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``gdn_out``: the GDN decode output projection (1536 x 2560 BF8, row-parallel) and its reduce-scatter as ONE program.

An RS core reads row 0 of the gated input and multicasts it; 8 x WORKERS_PER_BANK workers stream their weight columns
from the nearest DRAM bank from program start and matmul (gdn_in's reader and compute kernels); each writes row 0 of
its output tiles into the RS core's outbox; the RS core sends each peer its 640-wide chunk inside the kernel
(``halfprog`` round, fabric unicast per peer, line or ring), sums the four chunks in rank order on its FPU (fp32 dest)
and writes this device's [1,1,1,640] slice. Replaces ``_out_project``'s linear + reduce_scatter (2 programs -> 1);
the S2 stage folds it into the fused GDN half. Opt-in: ``QWEN38_FUSED=gdn_out``.
"""

from __future__ import annotations

import os

import ttnn

from .. import gdn_in
from .. import halfprog
from .. import program as fp
from ..registry import ULP, FusedKernel, register

NAME = "gdn_out"
TP_SIZE = 4
HIDDEN = 2560
LOCAL_HIDDEN = HIDDEN // TP_SIZE
VALUE_WIDTH = 1536
K_TILES = VALUE_WIDTH // fp.TILE
TOTAL_TILES = HIDDEN // fp.TILE
OUT_TILES = LOCAL_HIDDEN // fp.TILE
CHUNK = OUT_TILES * 64
SLOT = TP_SIZE * CHUNK
BANK_TILES = 10  # decode_matmul's two-reader layout of the 1536 x 2560 weight: 320 columns per bank, no padding
WORKERS_PER_BANK = 5
NC = 2
KB = 8
W_DEPTH_BLOCKS = 3
SEM_READY, SEM_ROW, SEM_PACKED, SEM_OUTBOX = 0, 1, 2, 3
CB_IN0, CB_W, CB_STAMP, CB_SCRATCH, CB_GROW, CB_SUM, CB_STAGING, CB_ZERO, CB_OUT, CB_RES = (
    0,
    1,
    7,
    8,
    9,
    10,
    11,
    12,
    16,
    17,
)
RS_CORE = fp.kernel_source(NAME, "rs_core.cpp")
RS_SUM = fp.kernel_source(NAME, "rs_sum.cpp")
W_WRITER = fp.kernel_source(NAME, "w_writer.cpp")
_RESOURCES: dict[int, "Resources"] = {}
# the fused-half hooks off (the standalone program)
NO_HOOKS = {
    "gated_semaphore": gdn_in.NONE,
    "gated_count": 0,
    "ready_semaphore": gdn_in.NONE,
    "ready_x": 0,
    "ready_y": 0,
    "sum_cores": 0,
    "sum_go_semaphore": 0,
    **{f"sum_{a}{i}": 0 for a in "xy" for i in range(4)},
    "gated_box": 0,
}


class Resources:
    def __init__(self, mesh) -> None:
        self.group = halfprog.Group(mesh)
        self.placement = halfprog.Placement(mesh, WORKERS_PER_BANK, roles={"rs": 1})
        self.rs = self.placement.role_cores["rs"][0]
        self.per = BANK_TILES // WORKERS_PER_BANK
        self.chunks = self.per // NC
        self.stamps_on = os.environ.get(gdn_in.STAMPS_ENV, "") == "1"
        self.round = halfprog.RoundBuffers(mesh, self.rs, SLOT)
        self.outbox = halfprog.CoreBuffer(mesh, self.rs, SLOT)
        self.stage = halfprog.CastBuffer(self.placement, K_TILES * 64)
        self.stamps = halfprog.Stamps(self.placement)

    def read_stamps(self):
        return self.stamps.read({"rs": [self.rs], "workers": self.placement.worker_cores})


def resources(mesh) -> Resources:
    key = id(mesh)
    if key not in _RESOURCES:
        _RESOURCES[key] = Resources(mesh)
    return _RESOURCES[key]


def program(gated, weight, out, res: Resources):
    pl = res.placement
    rn = pl.noc(res.rs)
    workers = pl.worker_cores
    w_set, r_set = halfprog.core_set(workers), halfprog.core_set([res.rs])
    bf8 = fp.TILE_BYTES[ttnn.bfloat8_b]
    cbs = [
        fp.cb_descriptor(CB_IN0, ttnn.bfloat16, 2048, K_TILES, w_set),
        fp.cb_descriptor(CB_W, ttnn.bfloat8_b, bf8, W_DEPTH_BLOCKS * KB * NC, w_set),
        fp.cb_descriptor(CB_OUT, ttnn.bfloat16, 2048, 2 * NC, w_set),
        fp.cb_descriptor(CB_STAMP, ttnn.bfloat16, 64, 2, halfprog.core_set(workers + [res.rs])),
        fp.cb_descriptor(CB_SCRATCH, ttnn.bfloat16, K_TILES * 576, 1, r_set),
        fp.cb_descriptor(CB_GROW, ttnn.bfloat16, K_TILES * 64, 1, r_set),
        fp.cb_descriptor(CB_SUM, ttnn.bfloat16, 2048, TOTAL_TILES, r_set),
        fp.cb_descriptor(CB_STAGING, ttnn.bfloat16, 2048, 4, r_set),
        fp.cb_descriptor(CB_ZERO, ttnn.bfloat16, 2048, 1, r_set),
        fp.cb_descriptor(CB_RES, ttnn.bfloat16, 2048, OUT_TILES, r_set),
    ]
    semaphores = [fp.semaphore_descriptor(i, pl.full) for i in (SEM_READY, SEM_ROW, SEM_PACKED, SEM_OUTBOX)]
    stamps = int(res.stamps_on)
    group = res.group
    rs_ct = [group.devices, group.code, K_TILES, OUT_TILES, TOTAL_TILES, SEM_READY, SEM_ROW, SEM_PACKED, SEM_OUTBOX]
    rs_ct += [pl.ncores - 1, CB_SCRATCH, CB_GROW, CB_SUM, CB_RES, CB_STAGING, CB_STAMP, stamps, CB_ZERO]
    rs_ct += fp.accessor_args(gated) + fp.accessor_args(out) + res.stamps.accessor_args()
    reader_ct = [CB_W, K_TILES, KB, res.chunks, NC, BANK_TILES, bf8, 1, SEM_READY, CB_STAMP]
    reader_rt = [(ttnn.CoreCoord(*c), [weight.buffer_address(), b, i * res.per, rn.x, rn.y]) for c, b, i in pl.workers]
    compute_ct = [CB_IN0, CB_W, CB_OUT, K_TILES, KB, res.chunks, NC, 1]
    writer_ct = [CB_IN0, CB_OUT, K_TILES, KB, SEM_ROW, res.chunks, NC, SEM_OUTBOX, CB_STAMP, stamps]
    writer_ct += res.stamps.accessor_args()
    stage = res.stage.address()
    writer_rt = [
        (
            ttnn.CoreCoord(*c),
            [stage, b * BANK_TILES + i * res.per, res.outbox.address(), rn.x, rn.y, res.stamps.address(), pl.page(c)],
        )
        for c, b, i in pl.workers
    ]
    fixed = [
        fp.reader_kernel(
            gdn_in.MM_READER,
            w_set,
            reader_ct,
            reader_rt,
            named={"start_semaphore": gdn_in.NONE, "blocked": 0, "depth": 1},
        ),
        fp.compute_kernel(gdn_in.MM_COMPUTE, w_set, compute_ct, fidelity=ttnn.MathFidelity.HiFi2, fp32_dest=True),
        fp.writer_kernel(W_WRITER, w_set, writer_ct, writer_rt),
        fp.compute_kernel(RS_SUM, r_set, [CB_SUM, CB_ZERO, CB_RES, OUT_TILES, group.devices], fp32_dest=True),
    ] + pl.filler_kernel(SEM_READY, res.rs)
    core = ttnn.CoreCoord(*res.rs)

    def exchange(rank, backward, forward):
        base = [rank, *res.round.args(), gated.buffer_address(), stage, *pl.full_rect_args(), res.outbox.address()]
        base += [out.buffer_address(), res.stamps.address(), pl.page(res.rs)]
        return [
            fp.reader_kernel(
                RS_CORE, r_set, rs_ct, [(core, base + list(backward))], defines=group.defines(), named=NO_HOOKS
            ),
            fp.writer_kernel(
                RS_CORE, r_set, rs_ct, [(core, base + list(forward))], defines=group.defines(), named=NO_HOOKS
            ),
        ]

    return halfprog.mesh_program(group, fixed, cbs, semaphores, exchange_core=res.rs, exchange_kernels=exchange)


def run(gated, weight, out, res: Resources):
    io = [gated, res.round.land, res.outbox.tensor, res.stage.tensor, weight, res.stamps.tensor, out]
    return fp.run_program(
        io, program(gated, weight, out, res), meta=fp.program_meta(NAME, "decode", outputs=[(out, 3)])
    )


def gdn_out(gdn, gated):
    """The block output [1,1,1,640] DRAM (hidden-sharded), as ``_out_project``'s reduce-scatter returns it."""

    mesh = gated.device()
    out = fp.allocate((1, 1, 1, LOCAL_HIDDEN), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)
    run(gated, gdn.weights.out, out, resources(mesh))
    return out


def admits(gdn, gated) -> bool:
    weights = gdn.weights
    mesh = gated.device()
    return (
        tuple(gated.shape) == (1, 1, 1, VALUE_WIDTH)
        and gated.dtype == ttnn.bfloat16
        and gated.layout == ttnn.TILE_LAYOUT
        and weights.projection_dtype == ttnn.bfloat8_b
        and weights.decode_dram_workers_per_bank == 2
        and tuple(int(v) for v in mesh.shape) == (1, TP_SIZE)
        and int(mesh.dram_grid_size().x) == 8
    )


def _composed(gdn, gated):
    raise RuntimeError("gdn_out's composed form is Qwen38TTNNGDN._out_project's own chain")


register(
    FusedKernel(
        name=NAME,
        replaces="the GDN decode's out-projection linear and reduce_scatter as one program with an in-kernel "
        "reduce-scatter (fixed rank-order sum); ULP class, opt-in",
        tolerance=ULP,
        fused=gdn_out,
        composed=_composed,
        gate=None,
        admits=admits,
    )
)
