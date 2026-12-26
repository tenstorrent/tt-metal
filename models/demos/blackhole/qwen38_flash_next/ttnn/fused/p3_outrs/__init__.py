# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``p3_outrs``: the GDN out-projection + reduce-scatter as P3 phases (kind 3; P3-PHASE-INTERFACE.md), device functions
in kernels/phase_outrs.h (data movement) and kernels/phase_outrs_compute.h (compute), a stand-alone harness with P3's
release / round protocol (kernels/harness_*.cpp), the spec P3 places them from, and the reference.

Two phases per GDN layer (P3's round is an all-gather of one chunk per device, so the reduce-scatter is that gather plus
a local sum):
- ``outproj`` (EXTERNAL + ROUND, ``POSTS_OUT`` posts, ``ROUND_BYTES`` per device): 40 workers, 5 per DRAM bank (in P3
  the in-projection workers with index 0-4, reusing its CBs 26 / 27 / 28), 2 output tiles each (gdn_out's layout: tile
  10 b + 2 i + c), the gated row (K tiles, row 0) times this layer's bank-blocked BF8 out-projection (the worker's whole
  slice read ahead under the lookahead gate), row 0 of each output tile into this device's place of the round slot.
- the sum: P3's kind 15 (the MoE reduction's code, FLAG_MIX into block_out_mix) on its 20 reducers; the harness has its
  own ``sum`` role (4 cores x 5 tiles, rank-order fp32) with the same result.
R = 1.
"""

from __future__ import annotations

import os

import torch

import ttnn

from .. import halfprog
from .. import program as fp
from .. import started as fused_started
from ..gdn_out import BANK_TILES, HIDDEN, K_TILES, KB, LOCAL_HIDDEN, NC, OUT_TILES, TOTAL_TILES, TP_SIZE, VALUE_WIDTH
from ..gdn_out import WORKERS_PER_BANK

NAME = "p3_outrs"
KIND = 3
FAMILY = "outrs"
SEM = 13  # family outrs (unused by the phases themselves: every hand-off is release / ext / the round slot)
ROLE_NONE, ROLE_WORKER, ROLE_SUM = 0, 1, 2
BANKS = 8
WORKERS = BANKS * WORKERS_PER_BANK  # 40
SUM_CORES, SUM_TILES = 4, OUT_TILES // 4  # 4 cores x 5 tiles of this device's 20
DEVICES = TP_SIZE
PIECE = 64  # row 0 of one BF16 tile: face 0 row 0 (32 B) + face 1 row 0 (32 B)
ROUND_BYTES = TOTAL_TILES * PIECE  # 5120 B per device
POSTS_OUT, POSTS_SUM = WORKERS, SUM_CORES
SLOT_STRIDE, SLOT_BYTES = 8192, 4 * 8192  # P3 section 11: per-device stride 8192 B, slot = 4 x 8192
LOOKAHEAD = int(
    os.environ.get("QWEN38_P3_OUTRS_LOOKAHEAD", "2")
)  # phases before the release a worker may stream weights
ARGS = 14  # outrs_phase::Args
ARG_BASE = 280  # P3 token_dm words 280-295, combo_compute args 9-16 (P3 section 12)
TBF8, T16 = 1088, 2048
# workers: P3's in-projection CBs (ids and ring sizes as P3 has them; the phase pushes whole rings, see phase_outrs_cbs.h)
W_W, W_IN0, W_OUT = 26, 27, 28
W_PAGES, IN0_PAGES, OUT_PUSH, OUT_PAGES = 240, 80, 3, 6
S_PIECES, S_ZERO, S_OUT = 29, 30, 31
WORKER_CBS = {
    W_W: (ttnn.bfloat8_b, TBF8, W_PAGES),
    W_IN0: (ttnn.bfloat16, T16, IN0_PAGES),
    W_OUT: (ttnn.bfloat16, T16, OUT_PAGES),
}
DEFINES = [
    ("OUTRS_CB_W", str(W_W)),
    ("OUTRS_CB_IN0", str(W_IN0)),
    ("OUTRS_CB_OUT", str(W_OUT)),
    ("OUTRS_W_PAGES", str(W_PAGES)),
    ("OUTRS_IN0_PAGES", str(IN0_PAGES)),
    ("OUTRS_OUT_PUSH", str(OUT_PUSH)),
]
SUM_CBS = {
    S_PIECES: (ttnn.bfloat16, T16, SUM_TILES * DEVICES),
    S_ZERO: (ttnn.bfloat16, T16, 1),
    S_OUT: (ttnn.bfloat16, T16, SUM_TILES),
}
assert K_TILES == 48 and NC == 2 and KB == 8 and BANK_TILES == 10 and WORKERS_PER_BANK * NC == BANK_TILES

HARNESS_DM = fp.kernel_source(NAME, "harness_dm.cpp")
HARNESS_COMPUTE = fp.kernel_source(NAME, "harness_compute.cpp")
HARNESS_XCHG = fp.kernel_source(NAME, "harness_xchg.cpp")
H_RELEASE, H_EXT, H_GO = 3, 4, 5  # the harness's own semaphores (P3 core family ids)
H_SCRATCH = 0  # harness scratch CB (64 B: e0 and BRISC's marks), every non-exchange core
X_TIMELINE_CB = 1
MAX_ITERATIONS = 60
GAP_US = float(os.environ.get("QWEN38_P3_OUTRS_GAP_US", "0"))  # harness: wait before each outproj release


def cb_bytes(table) -> int:
    return sum(page * pages for _, page, pages in table.values())


def weight_blocked(host_local: torch.Tensor) -> torch.Tensor:
    """One device's out-projection [1536, 2560] in the bank-blocked layout the workers read: a width-sharded [WPB x 48 x
    32, 8 x 2 x 32] tensor whose bank-b shard holds, per reader i, its 48 x 2 tiles contiguous ([k][c] tile order), so one
    KB-block of a reader is one contiguous read (halfprog.block_weight's order with one chunk)."""

    k, n = host_local.shape
    assert (k, n) == (VALUE_WIDTH, HIDDEN)
    t = host_local.reshape(K_TILES, 32, BANKS, WORKERS_PER_BANK, NC, 32)  # k, r, b, i, c, cc
    return t.permute(3, 0, 1, 2, 4, 5).reshape(WORKERS_PER_BANK * K_TILES * 32, BANKS * NC * 32)


def upload_weight(mesh, host: torch.Tensor):
    """``host`` [devices, 1536, 2560] (device d's local out-projection) -> the bank-blocked DRAM weight, one shard per
    device, and its dequantized values [devices, 1536, 2560] (the BF8 tiles the workers read)."""

    blk = torch.cat([weight_blocked(host[d]) for d in range(host.shape[0])], dim=1)  # device d's columns at d x 512
    grid8 = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(BANKS - 1, 0))})
    shard = (WORKERS_PER_BANK * K_TILES * 32, NC * 32)
    w = ttnn.from_torch(
        blk.reshape(1, 1, *blk.shape).bfloat16(),
        dtype=ttnn.bfloat8_b,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.DRAM,
            ttnn.ShardSpec(grid8, shard, ttnn.ShardOrientation.ROW_MAJOR),
        ),
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=3),
    )
    back = []
    for s in ttnn.get_device_tensors(w):
        b = ttnn.to_torch(s).float()[0, 0].reshape(WORKERS_PER_BANK, K_TILES, 32, BANKS, NC, 32)
        back.append(b.permute(1, 2, 3, 0, 4, 5).reshape(VALUE_WIDTH, HIDDEN))
    return w, torch.stack(back)


def reference(gated_rows: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """gated_rows [devices, 1536] (bf16 values), w [devices, 1536, 2560] (dequantized) -> block_out rows [devices, 640]:
    device r's columns of sum_d gated_d @ w_d, the partials rounded to bf16 as the workers pack them, summed in rank
    order in fp32, rounded to bf16."""

    partial = torch.stack([(gated_rows[d].float() @ w[d].float()).bfloat16().float() for d in range(w.shape[0])])
    total = torch.zeros(HIDDEN)
    for d in range(w.shape[0]):
        total = total + partial[d]
    total = total.bfloat16().float()
    return total.reshape(w.shape[0], LOCAL_HIDDEN)


class Placement:
    """Harness placement on a 1 x 4 mesh: workers = the 5 cores nearest each bank (halfprog.Placement's rule), the
    exchange core and the 4 sum cores nearest the grid centre, every other core idle (it raises started and exits)."""

    def __init__(self, mesh) -> None:
        self.hp = halfprog.Placement(mesh, WORKERS_PER_BANK, roles={"xchg": 1, "sum": SUM_CORES})
        self.gx, self.gy = self.hp.gx, self.hp.gy
        self.xchg = tuple(self.hp.role_cores["xchg"][0])
        self.sums = [tuple(c) for c in self.hp.role_cores["sum"]]
        self.workers = {tuple(c): (b, i) for c, b, i in self.hp.workers}
        self.all = [(x, y) for y in range(self.gy) for x in range(self.gx)]

    def noc(self, core):
        n = self.hp.noc(core)
        return int(n.x), int(n.y)

    def role(self, core):
        if core in self.workers:
            b, i = self.workers[core]
            return ROLE_WORKER, b * WORKERS_PER_BANK + i, b, i
        if core in self.sums:
            return ROLE_SUM, self.sums.index(core), 0, 0
        return ROLE_NONE, 0, 0, 0


def spec(mesh=None, placement=None) -> dict:
    """What P3 needs to place kind 3 (interface sections 5, 6, 8, 11)."""

    return dict(
        kind=KIND,
        phases=dict(
            outproj=dict(kind=KIND, flags="EXTERNAL | ROUND", posts=POSTS_OUT, round_bytes=ROUND_BYTES),
            rs_mix=dict(kind=15, flags="EXTERNAL | MIX", posts=20, round_bytes=0, owner="P3"),
        ),
        rows=(1,),
        roles=dict(worker=WORKERS),
        placement="workers: the in-projection workers with index 0-4 in each bank (P3 section 12); the sum is P3's kind 15",
        semaphore=SEM,
        cbs=dict(worker="the in-projection's 26 / 27 / 28, reused (no new L1)"),
        defines=DEFINES,
        fidelity=dict(worker="HiFi2"),
        args_words=ARGS,
        arg_base=ARG_BASE,
        lookahead=LOOKAHEAD,
        weight_bytes_per_bank=WORKERS_PER_BANK * K_TILES * NC * TBF8,
        inputs=dict(gated="L1-interleaved [1, 1, 32, 1536] bf16 TILE (48 tiles, row 0), written by the units (kind 2)"),
        outputs=dict(block_out="this device's [1, 1, 32, 640] bf16 TILE (20 tiles, row 0; rows 1-31 zero)"),
    )


class Harness:
    """Kind 3 alone, one program per call, on a 1 x 4 mesh (P3's exchange-core protocol reduced to these phases)."""

    def __init__(self, mesh) -> None:
        self.mesh = mesh
        self.group = halfprog.Group(mesh)
        if self.group.devices != DEVICES:
            raise RuntimeError(f"p3_outrs runs on a TP line of {DEVICES} devices, got {self.group.devices}")
        self.pl = Placement(mesh)
        self.round = halfprog.RoundBuffers(mesh, self.pl.xchg, SLOT_BYTES)
        others = [c for c in self.pl.all if c != self.pl.xchg]
        self.started = fused_started.started_globals(
            mesh, ("p3_outrs_harness", self.pl.xchg, len(others)), halfprog.core_set([self.pl.xchg])
        )

    def program(self, t, iterations: int):
        pl, group = self.pl, self.group
        others = [c for c in pl.all if c != pl.xchg]
        o_set, x_set = halfprog.core_set(others), halfprog.core_set([pl.xchg])
        workers, sums = list(pl.workers), list(pl.sums)
        sems = [fp.semaphore_descriptor(i, halfprog.core_set(pl.all)) for i in (H_RELEASE, H_EXT, H_GO)]
        xn = pl.noc(pl.xchg)
        land, _slot, counter = self.round.args()

        def args(core, rank):
            role, index, bank, reader = pl.role(core)
            a = [
                role,
                index,
                rank,
                xn[0],
                xn[1],
                land,
                SLOT_BYTES,
                SLOT_STRIDE,
                bank,
                reader,
                t["gated"].buffer_address(),
                t["weight"].buffer_address(),
                t["block_out"].buffer_address(),
                K_TILES,
            ]
            assert len(a) == ARGS
            return a + [self.started[0], t["stamps"].buffer_address(), core[1] * pl.gx + core[0]]

        ct = [H_RELEASE, H_EXT, iterations, LOOKAHEAD, H_SCRATCH, SLOT_BYTES, 2 * SLOT_BYTES]
        for name in ("gated", "block_out", "stamps"):
            ct += fp.accessor_args(t[name])
        computes = [
            fp.compute_kernel(
                HARNESS_COMPUTE,
                halfprog.core_set(workers),
                [iterations],
                [(ttnn.CoreCoord(*c), [ROLE_WORKER, K_TILES]) for c in workers],
                DEFINES,
                fidelity=ttnn.MathFidelity.HiFi2,
                fp32_dest=True,
            ),
            fp.compute_kernel(
                HARNESS_COMPUTE,
                halfprog.core_set(sums),
                [iterations],
                [(ttnn.CoreCoord(*c), [ROLE_SUM, K_TILES]) for c in sums],
                DEFINES,
                fidelity=ttnn.MathFidelity.HiFi4,
                fp32_dest=True,
            ),
        ]
        x_ct = [group.devices, group.code, H_RELEASE, H_EXT, H_GO, len(others), iterations, SLOT_BYTES, SLOT_STRIDE]
        x_ct += [POSTS_OUT, POSTS_SUM, ROUND_BYTES, X_TIMELINE_CB, int(GAP_US * 1350)] + fp.accessor_args(t["timeline"])
        xcore = ttnn.CoreCoord(*pl.xchg)
        grid = [*pl.noc((0, 0)), *pl.noc((pl.gx - 1, pl.gy - 1)), pl.gx * pl.gy]
        cbs = [
            fp.cb_descriptor(i, dt, page, pages, halfprog.core_set(workers))
            for i, (dt, page, pages) in WORKER_CBS.items()
        ]
        cbs += [
            fp.cb_descriptor(i, dt, page, pages, halfprog.core_set(sums)) for i, (dt, page, pages) in SUM_CBS.items()
        ]
        cbs += [
            fp.cb_descriptor(H_SCRATCH, ttnn.uint32, 64, 1, o_set),
            fp.cb_descriptor(X_TIMELINE_CB, ttnn.uint32, 1024, 1, x_set),
        ]
        mesh_desc = ttnn.MeshProgramDescriptor()
        for rank, (coordinate, node) in group.ranks():
            dm_rt = [(ttnn.CoreCoord(*c), args(c, rank)) for c in others]
            base = [rank, land, counter, *self.started, *grid, t["timeline"].buffer_address()]

            def kernels(backward, forward):
                return [
                    fp.reader_kernel(HARNESS_DM, o_set, ct, dm_rt, defines=DEFINES),
                    fp.writer_kernel(HARNESS_DM, o_set, ct, dm_rt, defines=DEFINES),
                    *computes,
                    fp.reader_kernel(
                        HARNESS_XCHG, x_set, x_ct, [(xcore, base + list(backward))], defines=group.defines()
                    ),
                    fp.writer_kernel(
                        HARNESS_XCHG, x_set, x_ct, [(xcore, base + list(forward))], defines=group.defines()
                    ),
                ]

            seed = fp.program_descriptor(kernels([], []), cbs=cbs, semaphores=sems)
            back_rank, fwd_rank = group.neighbours(rank)
            backward = (
                ttnn.setup_fabric_connection(self.mesh, node, group.nodes[back_rank], 0, seed, xcore)
                if back_rank is not None
                else []
            )
            forward = (
                ttnn.setup_fabric_connection(self.mesh, node, group.nodes[fwd_rank], 0, seed, xcore)
                if fwd_rank is not None
                else []
            )
            back_route, fwd_route = group.route(rank)
            mesh_desc[ttnn.MeshCoordinateRange(coordinate, coordinate)] = ttnn.ProgramDescriptor(
                kernels=kernels(back_route + list(backward), fwd_route + list(forward)),
                semaphores=list(seed.semaphores),
                cbs=list(cbs),
            )
        return mesh_desc

    def run(self, t: dict, iterations: int = 1) -> None:
        """``t``: gated (L1, row 0 per device), weight (upload_weight), block_out, timeline, stamps."""

        if iterations > MAX_ITERATIONS:
            raise ValueError(f"the timeline holds {MAX_ITERATIONS} iterations")
        io = [t[k] for k in ("gated", "weight", "block_out", "timeline", "stamps")]
        ttnn.generic_op(io + [self.round.land], self.program(t, iterations))


def phase_us(row: list, iterations: int, mhz: float = 1350.0) -> dict:
    """The harness timeline row -> per iteration µs: outproj (release -> posts), round, sum (round -> posts)."""

    out = dict(outproj=[], round=[], sum=[])
    for i in range(iterations):
        m = [int(v) & 0xFFFFFFFF for v in row[1 + 4 * i : 5 + 4 * i]]
        d = lambda a, b: ((b - a) & 0xFFFFFFFF) / mhz
        out["outproj"].append(d(m[0], m[1]))
        out["round"].append(d(m[1], m[2]))
        out["sum"].append(d(m[2], m[3]))
    return out
