# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``gdn_core``: the GDN decode core as ONE program: block all-gather + input projection (gdn_in's
phases), the recurrent step (gdn_step's 48 units), the output projection + reduce-scatter (gdn_out's phases).

Roles (disjoint cores, ``halfprog.Placement``): the exchange core (R3 all-gather, then the "projection complete"
release), 8 x IN_WORKERS_PER_BANK in-proj workers, 8 x OUT_WORKERS_PER_BANK out-proj workers (their whole weight slice
streams into L1 from program start, off the in-proj's critical reads), 48 units (gdn_step, one (head, block) each), the
RS core (R4 reduce-scatter on its own fabric link), fillers. Hand-offs, all point to point:
  in-proj workers -> projected (L1) + post PROJ to the exchange core -> cast PROJ_READY -> units read projected
  units -> gated (L1) + post GATED to the RS core -> RS reads the gated row, casts it -> out-proj workers -> outbox ->
  in-kernel reduce-scatter -> this device's [1,1,1,640] block output.
Replaces gdn_in + gdn_step + gdn_out (3 programs; the chain's 6). Opt-in ``QWEN38_FUSED=gdn_core`` (needs gdn_step on).
"""

from __future__ import annotations

import itertools
import os

import ttnn
from loguru import logger

from .. import gdn_in, gdn_out, gdn_step, gr_head, halfprog
from .. import program as fp
from ..registry import COMPONENT, FusedKernel, register

NAME = "gdn_core"
IN_WORKERS_PER_BANK = 3
# lane measurement knobs (as gdn_in's): in-proj readers per bank, in-proj weight CB depth ("full")
IN_WORKERS_ENV, IN_DEPTH_ENV = "QWEN38_GDN_CORE_IN_WORKERS", "QWEN38_GDN_CORE_IN_DEPTH"  # depth: full (default) | ring
OUT_WORKERS_PER_BANK = 2
UNITS = gdn_step.HEADS * gdn_step.SPLIT
SEM_READY, SEM_ROW_A, SEM_PACKED_A, SEM_PROJ, SEM_PROJ_READY = 1, 2, 3, 4, 5
SEM_ROW_B, SEM_PACKED_B, SEM_OUTBOX, SEM_GATED = 6, 7, 8, 9
SEM_UNIT_O, SEM_UNIT_QK, SEM_UNIT_READY = 0, 10, 13  # the units' o / q/k exchanges and peers-started handshake
# the GR head in front (QWEN38_GDN_CORE_GR=1, ttnn/fused/gr_head): its grid-wide flag (the exchange core casts 1, 2, 3)
# and the exchange core's staged counter (ids past the units' 10: the grid-wide flag also lands on unit cores)
SEM_GR_FLAG, SEM_GR_STAGED = 11, 12
GR_ENV = "QWEN38_GDN_CORE_GR"
CB_IN0, CB_W, CB_STAMP, CB_XSCRATCH, CB_STAGING, CB_OUT = 0, 1, 7, 8, 9, 16
CB_RS_SCRATCH, CB_RS_GROW, CB_RS_SUM, CB_RS_STAGING, CB_RS_ZERO, CB_RS_RES = 8, 9, 10, 11, 12, 17
IN_LINK, OUT_LINK = 0, 1
CB_IN0B, CB_W2, CB_OUT2 = 2, 3, 18  # the out-proj phase's CBs on the shared weight workers
# "split" (default): separate out-proj workers (gdn_in's and gdn_out's kernels); "shared": the in-proj workers also run
# the out-proj (phase-sequenced kernels, kernels/w2_*.cpp). Measured on 4x p150: shared cuts the
# out-proj from 8 to 4 µs but its 40 out-proj readers slow the units (their DRAM reads) by about 9 µs, so split wins.
LAYOUT_ENV = "QWEN38_GDN_CORE_LAYOUT"
# the reduce-scatter sum on 4 cores carved out of the units (strips): the RS core only gathers and hands the round slot
# over (gdn_out rs_core sum_cores); each sum core sums 5 of this device's 20 tiles (kernels/rs_sum_dm.cpp, p3_outrs' sum)
RS_SUM_ENV = "QWEN38_GDN_CORE_RS_SUM_CORES"
# the units write the packed gated row straight into the RS core's gated box (row tail only); 0: they write `gated`
# and the RS core reads its row 0 back
GATED_DIRECT_ENV = "QWEN38_GDN_CORE_GATED_DIRECT"
IDLE_UNITS_ENV = "QWEN38_GDN_CORE_IDLE_UNITS"  # split (default): units without items become fillers; keep
SEM_SUM_GO = 15
RS_SUM_DM = fp.kernel_source(NAME, "rs_sum_dm.cpp")
RS_SUM4_COMPUTE = fp.kernel_source(NAME, "rs_sum4_compute.cpp")
# the NoC whose bank -> nearest worker assignment places the weight strips, and the NoC the in-proj readers (NCRISC)
# issue on (their writers take the other one); defaults: placement for NoC 0, readers on NoC 0 (ReaderConfigDescriptor's)
ASSIGN_NOC_ENV = "QWEN38_GDN_CORE_ASSIGN_NOC"
IN_READER_NOC_ENV = "QWEN38_GDN_CORE_IN_READER_NOC"
OUT_WORKERS_ENV = "QWEN38_GDN_CORE_OUT_WORKERS"  # out-proj readers per bank (split: 1, 2, 5; strips: 1, 2, 5, 10)
OUT_EXTRA = 3
OUT_EXTRA_ENV = "QWEN38_GDN_CORE_OUT_EXTRA"  # strips: out-proj readers per bank added from the idle cores (0 or 3)
# weight blocks in flight per reader (gdn_in mm_reader "depth"; > 1 needs the reader's whole slice in its CB): with one
# 8 x 3-tile block per reader, banks far from their strip stream below their rate (in context: last in-proj push 28-37 µs
# per bank at 1, 28-33 at 4; 8 gives no more)
IN_READ_DEPTH, OUT_READ_DEPTH = 4, 4
IN_READ_DEPTH_ENV = "QWEN38_GDN_CORE_IN_READ_DEPTH"
OUT_READ_DEPTH_ENV = "QWEN38_GDN_CORE_OUT_READ_DEPTH"  # the out-proj readers (strips / split layouts)
# gdn_core's per-core kernel config does not fit the default kernel-config ring next to the previous programs': it then
# waits for them to drain (33.8 µs per half in context). Opening the mesh with worker_l1_size lowered by RING_GROWTH
# grows the ring by as much (in-context bench: 258 -> 234 µs per half at 24 KB, 228 µs from 48 KB on). On whenever
# gdn_core is; QWEN38_GDN_CORE_RING=0 keeps the default ring. With the bigger ring the next program is preloaded and its
# kernels start right after this one's, so every kernel here must finish its NoC reads before it returns.
RING_GROWTH = 48 * 1024
BH_WORKER_L1_SIZE = 1_460_288  # Blackhole's default worker_l1_size (ttnn's DEFAULT_WORKER_L1_SIZE is 0: "the default")
WORKER_L1_ENV = "QWEN38_WORKER_L1_SIZE"  # explicit worker_l1_size in bytes (0: the default ring)
RING_ENV = "QWEN38_GDN_CORE_RING"


def worker_l1_size(environ=os.environ) -> int | None:
    """The mesh's worker_l1_size for this process: None keeps the default ring."""

    explicit = environ.get(WORKER_L1_ENV, "")
    if explicit:
        return int(explicit) or None
    from ..registry import enabled

    grow = environ.get(RING_ENV, "1") != "0" and enabled(NAME, environ)
    return BH_WORKER_L1_SIZE - RING_GROWTH if grow else None


# 1 (default): the first PREFETCH_BLOCKS of each in-proj reader's weight blocks stream into its weight CB during the GR
# read in front (the merged read carries this program's in-proj reader on these cores, at the same CB layout); the
# reader here pushes them unread when its tag (weight address, CB base) matches and streams the rest (strips layout,
# whole-slice weight CB; the strips then avoid the GR read's cores). The tag also carries the read's sequence number,
# which gdn_core expects only when no device operation was enqueued between the read and gdn_core (else it streams).
PREFETCH_ENV = "QWEN38_GDN_CORE_PREFETCH"
# 1: the in-proj compute runs one matmul_block call per K tile over its nc output columns (in0 unpacked once per K tile)
IN_CT_ENV = "QWEN38_GDN_CORE_IN_CT"


# measurement only: gdn_core's reader takes the prefetched slice without the tag check (a miss shows in the bits)
PREFETCH_TRUST_ENV = "QWEN38_GDN_CORE_PREFETCH_TRUST"
# the prefetch covers each in-proj reader's first N weight blocks (of chunks x K/KB = 20); gdn_core streams the rest.
# GDN half bench at the model's ring, per half: N 6 -2.7, 8 -2.3, 10 -4.4, 12 -2.6, 14 +0.5, 20 +9.4 µs
PREFETCH_BLOCKS = 10
PREFETCH_BLOCKS_ENV = "QWEN38_GDN_CORE_PREFETCH_BLOCKS"
# the prefetch's start after the read's start (µs; it then leaves the read's own early reads alone) and its blocks in
# flight (2..8; the layout does not depend on it). Per GDN half vs no delay at N=10: D 3 +2.2, 6 -3.1, 10 -5.9 / -5.2,
# 13 -2.5, 16 -0.1; 2 in flight +1.9
PREFETCH_DELAY_US = 10
PREFETCH_DELAY_ENV, PREFETCH_DEPTH_ENV = "QWEN38_GDN_CORE_PREFETCH_DELAY_US", "QWEN38_GDN_CORE_PREFETCH_DEPTH"
# measurement only: the strips avoid the GR read's cores without the prefetch (the placement's own cost)
AVOID_GR_ENV = "QWEN38_GDN_CORE_AVOID_GR"


def prefetch_on(environ=os.environ) -> bool:
    return environ.get(PREFETCH_ENV, "1") == "1"


W2_READER = fp.kernel_source(NAME, "w2_reader.cpp")
W2_COMPUTE = fp.kernel_source(NAME, "w2_compute.cpp")
W2_WRITER = fp.kernel_source(NAME, "w2_writer.cpp")
_RESOURCES: dict[int, "Resources"] = {}
_SEQUENCE = itertools.count()
# the last prefetching read's (sequence, weight address, device operation id once it is enqueued)
_PENDING: list[tuple[int, int, int]] = []


def _operation_id() -> int:
    return ttnn._ttnn.get_device_operation_id()


def expected_sequence(in_weight) -> int:
    """The prefetch sequence gdn_core accepts: the last read's when it carried ``in_weight``'s prefetch and no device
    operation was enqueued since, else 0 (no read writes 0: the consumer streams the whole slice)."""

    if not _PENDING:
        return 0
    sequence, address, operation = _PENDING.pop()
    return sequence if address == in_weight.buffer_address() and operation == _operation_id() else 0


class Resources:
    def __init__(self, mesh) -> None:
        self.group = halfprog.Group(mesh)
        grid = mesh.compute_with_storage_grid_size()
        # the GR head (L3) lives in the shared layout's w2 kernels for now: it picks that layout unless one is named
        self.layout = os.environ.get(LAYOUT_ENV, "") or ("shared" if os.environ.get(GR_ENV, "") == "1" else "strips")
        if self.layout not in ("strips", "shared", "split"):
            raise ValueError(f"{LAYOUT_ENV} must be strips, shared or split, got {self.layout!r}")
        default_in = 6 if self.layout == "shared" and grid.x * grid.y >= 2 + 8 * 6 + UNITS else IN_WORKERS_PER_BANK
        self.in_wpb = int(os.environ.get(IN_WORKERS_ENV, "") or default_in)
        # strips: out-proj readers per bank (2: 5 columns each, one at a time; 5: 2 columns in one pass, needs 2 + 8 x 8 + 48
        # cores: a 120-core grid, not one of 110)
        strip_out = int(os.environ.get(OUT_WORKERS_ENV, "") or OUT_WORKERS_PER_BANK) if self.layout == "strips" else 0
        if strip_out and gdn_out.BANK_TILES % strip_out:
            raise ValueError(f"{OUT_WORKERS_ENV} must divide {gdn_out.BANK_TILES}, got {strip_out}")
        assign_noc = int(os.environ.get(ASSIGN_NOC_ENV, "") or 0)
        self.prefetch = prefetch_on() and self.layout == "strips" and os.environ.get(IN_DEPTH_ENV, "full") == "full"
        self.placement = None
        if self.prefetch or os.environ.get(AVOID_GR_ENV, "") == "1":
            from .. import gr_recip_last

            try:
                avoid = tuple(sorted(gr_recip_last.merged_cells(mesh)))
                self.placement = halfprog.Placement(
                    mesh,
                    self.in_wpb,
                    roles={"xchg": 1, "rs": 1},
                    strip_out=strip_out,
                    reader_noc=assign_noc,
                    avoid=avoid,
                )
            except RuntimeError as error:  # a grid without room for strips beside the GR read: no prefetch
                logger.warning(f"gdn_core: in-proj prefetch off on this grid: {error}")
                self.prefetch = False
        if self.placement is None:
            self.placement = halfprog.Placement(
                mesh, self.in_wpb, roles={"xchg": 1, "rs": 1}, strip_out=strip_out, reader_noc=assign_noc
            )
        pl = self.placement
        self.xchg, self.rs = pl.role_cores["xchg"][0], pl.role_cores["rs"][0]
        self.in_workers = pl.workers
        if self.layout == "strips":
            # each bank: a 1 x 3 in-proj strip and a 1 x 2 out-proj strip in its reader core's row; every other core
            # is a unit (gdn_step items on the first 48, none on the rest): no filler cores, few rectangles per role
            self.out_wpb = strip_out
            self.out_workers = pl.out_workers
        elif self.layout == "shared":
            # out-proj columns on the first out_wpb workers of each bank (10 tiles per bank: 5 or 2 readers)
            self.out_wpb = 5 if self.in_wpb >= 5 else 2
            self.out_workers = [(c, b, i) for c, b, i in self.in_workers if i < self.out_wpb]
        else:
            # 5 out-proj readers per bank (2 tiles each) where the grid has room (LB 12x10), else 2 (5 tiles each)
            room = grid.x * grid.y - 2 - 8 * self.in_wpb - UNITS
            self.out_wpb = int(os.environ.get(OUT_WORKERS_ENV, "") or (5 if room >= 8 * 5 else OUT_WORKERS_PER_BANK))
            self.out_workers = pl.add_workers(self.out_wpb)
        self.units = list(pl.fillers) if self.layout == "strips" else pl.take(UNITS)
        self.sum_cores = []
        # default 4 in strips (ctx20: gdn_core span 90.96 -> 87.33 µs, bench 216.00 -> 213.63 µs per half); 0 turns it off
        rs_sum = int(os.environ.get(RS_SUM_ENV, "") or (4 if self.layout == "strips" else 0))
        if rs_sum:
            if self.layout != "strips" or rs_sum != 4:
                raise ValueError(f"{RS_SUM_ENV}=4 needs the strips layout, got {rs_sum} / {self.layout}")
            rx, ry = self.rs
            self.sum_cores = sorted(self.units, key=lambda c: (abs(c[0] - rx) + abs(c[1] - ry), c))[:rs_sum]
            self.units = [c for c in self.units if c not in self.sum_cores]
        if self.layout == "strips":
            pl.fillers = []
            # default split (ctx21: gdn_core span 85.75 -> 83.41 µs, bench 214.81 -> 212.55 µs per half); "keep" restores
            if os.environ.get(IDLE_UNITS_ENV, "split") == "split":
                # the units without items (gdn_step gives item i to core i) leave the units' kernel group and CBs and
                # become fillers (idle.cpp: raise ready, exit): free cores for the GR phase (stage 2)
                pl.fillers, self.units = self.units[UNITS:], self.units[:UNITS]
            # more out-proj readers per bank from the idle cores, after the strips and the units are placed (the
            # in-proj strips and the units keep their cores; in context the out-proj ends ~4 µs sooner with 3 more);
            # a grid without 8 x extra idle cores (p300c) keeps the strips' readers
            extra = int(os.environ.get(OUT_EXTRA_ENV, "") or OUT_EXTRA)
            wpb = self.out_wpb + extra
            if extra and gdn_out.BANK_TILES % wpb == 0 and len(pl.fillers) >= pl.banks * extra:
                self.out_workers += [(c, b, self.out_wpb + i) for c, b, i in pl.add_workers(extra)]
                self.out_wpb = wpb
        self.gr = os.environ.get(GR_ENV, "") == "1"
        self.gr_roles = {}  # weight worker core -> ("down" | "gate", index)
        if self.gr:
            if self.layout != "shared" or len(self.in_workers) < gr_head.DOWN_WORKERS + gr_head.GATE_WORKERS:
                raise RuntimeError(f"{GR_ENV}=1 needs the shared layout with >= 32 weight workers")
            ordered = [c for c, _, _ in self.in_workers]
            spread = ordered[:: len(ordered) // gr_head.DOWN_WORKERS][: gr_head.DOWN_WORKERS]
            for i, c in enumerate(spread):
                self.gr_roles[c] = ("down", i)
            rest = [c for c in ordered if c not in self.gr_roles]
            for j, c in enumerate(rest[: gr_head.GATE_WORKERS]):
                self.gr_roles[c] = ("gate", j)
            self.leads = pl.take(gr_head.B)
            self.round_g = halfprog.RoundBuffers(mesh, self.xchg, gr_head.TP_SIZE * gr_head.SLOT)
            self.gr_staging = halfprog.CoreBuffer(mesh, self.xchg, gr_head.STG_BYTES)
            self.gr_cast = halfprog.CastBuffer(pl, gr_head.CAST_BYTES)
        self.in_per = gdn_in.BANK_TILES // self.in_wpb
        self.out_per = gdn_out.BANK_TILES // self.out_wpb
        self.out_w_pages = gdn_out.K_TILES * self.out_per
        self.in_nc = gdn_in.NC
        self.in_w_pages = (
            gdn_in.K_TILES * self.in_per
            if os.environ.get(IN_DEPTH_ENV, "full") == "full" or os.environ.get(GR_ENV, "") == "1"
            else gdn_in.W_DEPTH_BLOCKS * gdn_in.KB * self.in_nc
        )
        full_depth = self.in_w_pages == gdn_in.K_TILES * self.in_per
        self.in_read_depth = int(os.environ.get(IN_READ_DEPTH_ENV, "") or IN_READ_DEPTH) if full_depth else 1
        out_full_depth = self.out_w_pages == gdn_out.K_TILES * self.out_per
        self.out_read_depth = int(os.environ.get(OUT_READ_DEPTH_ENV, "") or OUT_READ_DEPTH) if out_full_depth else 1
        self.out_nc = 1 if self.layout == "split" or self.out_per % 2 else 2
        self.stamps_on = os.environ.get(gdn_in.STAMPS_ENV, "") == "1"
        self.round_a = halfprog.RoundBuffers(mesh, self.xchg, gdn_in.SLOT)
        self.round_b = halfprog.RoundBuffers(mesh, self.rs, gdn_out.SLOT)
        self.outbox = halfprog.CoreBuffer(mesh, self.rs, gdn_out.SLOT)
        self.gated_box = halfprog.CoreBuffer(mesh, self.rs, gdn_out.K_TILES * 64)
        self.stage_a = halfprog.CastBuffer(pl, gdn_in.SLOT)
        self.stage_b = halfprog.CastBuffer(pl, gdn_out.K_TILES * 64)
        self.stamps = halfprog.Stamps(pl)
        self.tags = None
        if self.prefetch:
            if self.in_read_depth < 2:
                raise RuntimeError(f"{PREFETCH_ENV}=1 needs the whole-slice in-proj weight CB")
            in_set = halfprog.core_set([c for c, _, _ in self.in_workers])
            self.tags = [ttnn.create_global_semaphore(mesh, in_set, 0) for _ in range(3)]

    def tag_defines(self, role: str) -> list:
        """The in-proj reader's prefetch tag defines (role PRODUCE or CONSUME); none without the prefetch."""

        if self.tags is None:
            return []
        w, l1, seq = (int(ttnn.get_global_semaphore_address(t)) for t in self.tags)
        trust = role == "CONSUME" and os.environ.get(PREFETCH_TRUST_ENV, "") == "1"
        delay = float(os.environ.get(PREFETCH_DELAY_ENV, "") or PREFETCH_DELAY_US) if role == "PRODUCE" else 0
        blocks = os.environ.get(PREFETCH_BLOCKS_ENV, "") or str(PREFETCH_BLOCKS)
        return (
            [
                (f"GDN_W_TAG_{role}", "1"),
                ("GDN_W_TAG_W", str(w)),
                ("GDN_W_TAG_L1", str(l1)),
                ("GDN_W_TAG_SEQ", str(seq)),
            ]
            + ([("GDN_W_TAG_TRUST", "1")] if trust else [])
            + ([("GDN_W_PREFETCH_BLOCKS", str(int(blocks)))] if blocks else [])
            + ([("GDN_W_PREFETCH_DELAY", str(int(delay * 1350)))] if delay > 0 else [])
        )

    def read_stamps(self):
        return self.stamps.read(
            {
                "xchg": [self.xchg],
                "in_workers": [c for c, _, _ in self.in_workers],
                "out_workers": [c for c, _, _ in self.out_workers],
                "rs": [self.rs],
            }
        )


def resources(mesh) -> Resources:
    key = (id(mesh), prefetch_on(), os.environ.get(AVOID_GR_ENV, "") == "1")
    if key not in _RESOURCES:
        _RESOURCES[key] = Resources(mesh)
    return _RESOURCES[key]


def program(hidden, in_weight, projected, step_tensors, gated, out_weight, out, res: Resources, gr=None):
    """``step_tensors`` = (older (3), newest, taps (4), constants, norm, recurrent) as gdn_step.run takes them.

    ``gr`` (with ``res.gr``) = (residual, gamma rows, down_inject, up, block, injection): the GR read runs at the head
    (gr_head's phases: leads on four fillers, the down and gate phases on 12 + 20 weight workers before their in-proj,
    its exchanges on the R3 exchange core) and its block row feeds R3 directly; ``hidden`` is then unused."""

    pl, group = res.placement, res.group
    xn, rn = pl.noc(res.xchg), pl.noc(res.rs)
    in_cores = [c for c, _, _ in res.in_workers]
    out_cores = [c for c, _, _ in res.out_workers]
    in_set, out_set = halfprog.core_set(in_cores), halfprog.core_set(out_cores)
    x_set, r_set = halfprog.core_set([res.xchg]), halfprog.core_set([res.rs])
    bf8 = fp.TILE_BYTES[ttnn.bfloat8_b]
    stamps = int(res.stamps_on)
    in_chunks = res.in_per // res.in_nc
    out_chunks = res.out_per // res.out_nc
    in_cbs = [
        fp.cb_descriptor(CB_IN0, ttnn.bfloat16, 2048, gdn_in.K_TILES, in_set),
        fp.cb_descriptor(CB_W, ttnn.bfloat8_b, bf8, res.in_w_pages, in_set),
        fp.cb_descriptor(CB_OUT, ttnn.bfloat16, 2048, 2 * res.in_nc, in_set),
        fp.cb_descriptor(CB_STAGING, ttnn.bfloat16, 2048, res.in_nc, in_set),
    ]
    if res.layout == "shared":
        # the out-proj phase's own CBs on the workers that own out-proj columns (whole slice: streams under the units)
        worker_cbs = in_cbs + [
            fp.cb_descriptor(CB_IN0B, ttnn.bfloat16, 2048, gdn_out.K_TILES, out_set),
            fp.cb_descriptor(CB_W2, ttnn.bfloat8_b, bf8, res.out_w_pages, out_set),
            fp.cb_descriptor(CB_OUT2, ttnn.bfloat16, 2048, 2 * res.out_nc, out_set),
        ]
        stamp_cores = in_cores + [res.xchg, res.rs]
    else:
        worker_cbs = in_cbs + [
            fp.cb_descriptor(CB_IN0, ttnn.bfloat16, 2048, gdn_out.K_TILES, out_set),
            # the whole out-proj slice: it streams in during the units
            fp.cb_descriptor(CB_W, ttnn.bfloat8_b, bf8, res.out_w_pages, out_set),
            fp.cb_descriptor(CB_OUT, ttnn.bfloat16, 2048, 2 * res.out_nc, out_set),
        ]
        stamp_cores = in_cores + out_cores + [res.xchg, res.rs]
    cbs = worker_cbs + [
        fp.cb_descriptor(CB_STAMP, ttnn.bfloat16, 64, 2, halfprog.core_set(stamp_cores)),
        fp.cb_descriptor(CB_XSCRATCH, ttnn.bfloat16, gdn_in.TILES * 576, 1, x_set),
        fp.cb_descriptor(CB_RS_SCRATCH, ttnn.bfloat16, gdn_out.K_TILES * 576, 1, r_set),
        fp.cb_descriptor(CB_RS_GROW, ttnn.bfloat16, gdn_out.K_TILES * 64, 1, r_set),
        fp.cb_descriptor(CB_RS_SUM, ttnn.bfloat16, 2048, gdn_out.TOTAL_TILES, r_set),
        fp.cb_descriptor(CB_RS_STAGING, ttnn.bfloat16, 2048, 4, r_set),
        fp.cb_descriptor(CB_RS_ZERO, ttnn.bfloat16, 2048, 1, r_set),
        fp.cb_descriptor(CB_RS_RES, ttnn.bfloat16, 2048, gdn_out.OUT_TILES, r_set),
    ]
    semaphores = [
        fp.semaphore_descriptor(i, pl.full)
        for i in (
            SEM_READY,
            SEM_ROW_A,
            SEM_PACKED_A,
            SEM_PROJ,
            SEM_PROJ_READY,
            SEM_ROW_B,
            SEM_PACKED_B,
            SEM_OUTBOX,
            SEM_GATED,
        )
        + ((SEM_GR_FLAG, SEM_GR_STAGED) if res.gr else ())
    ]
    gr_kernels, gr_cbs = [], []
    sum_kernels, sum_cbs = [], []
    if res.sum_cores:
        from .. import p3_outrs

        s_set = halfprog.core_set(res.sum_cores)
        semaphores.append(fp.semaphore_descriptor(SEM_SUM_GO, s_set))
        sum_cbs = [fp.cb_descriptor(i, dt, page, pages, s_set) for i, (dt, page, pages) in p3_outrs.SUM_CBS.items()]
        sn = [pl.noc(c) for c in res.sum_cores]
        rn_ = pl.noc(res.rs)
        xn_ = pl.noc(res.xchg)
        s_ct = [SEM_READY, SEM_SUM_GO, gdn_out.CHUNK] + fp.accessor_args(out)
        s_rt = [
            (ttnn.CoreCoord(*c), [i, rn_.x, rn_.y, xn_.x, xn_.y, out.buffer_address()])
            for i, c in enumerate(res.sum_cores)
        ]
        sum_kernels = [
            fp.reader_kernel(RS_SUM_DM, s_set, s_ct, s_rt),
            fp.writer_kernel(RS_SUM_DM, s_set, s_ct, s_rt),
            fp.compute_kernel(RS_SUM4_COMPUTE, s_set, [], fidelity=ttnn.MathFidelity.HiFi4, fp32_dest=True),
        ]
    if res.gr:
        if gr is None:
            raise ValueError(f"gdn_core with {GR_ENV}=1 needs the GR read's tensors")
        residual, gamma_rows, down_inject, up, _block, injection = gr
        down_cores = [c for c, (role, _) in res.gr_roles.items() if role == "down"]
        gate_cores = [c for c, (role, _) in res.gr_roles.items() if role == "gate"]
        gr_cbs = gr_head.worker_cbs(halfprog.core_set(down_cores), halfprog.core_set(gate_cores), down_inject, up)
        lead_kernels, lead_cbs = gr_head.leads_parts(
            res.leads,
            (xn.x, xn.y),
            residual,
            gamma_rows,
            injection,
            staging_addr=res.gr_staging.address(),
            cast_addr=res.gr_cast.address(),
            ready_sem=SEM_READY,
            flag_sem=SEM_GR_FLAG,
            staged_sem=SEM_GR_STAGED,
        )
        gr_kernels, gr_cbs = lead_kernels, gr_cbs + lead_cbs
    stage_a, stage_b = res.stage_a.address(), res.stage_b.address()
    stamps_args = res.stamps.accessor_args()

    in_reader_ct = [
        CB_W,
        gdn_in.K_TILES,
        gdn_in.KB,
        in_chunks,
        res.in_nc,
        gdn_in.BANK_TILES,
        bf8,
        1,
        SEM_READY,
        CB_STAMP,
    ]
    sequence = expected_sequence(in_weight) if res.tags is not None else 0
    in_reader_rt = [
        (ttnn.CoreCoord(*c), [in_weight.buffer_address(), b, i * res.in_per, xn.x, xn.y, sequence])
        for c, b, i in res.in_workers
    ]
    in_compute_ct = [CB_IN0, CB_W, CB_OUT, gdn_in.K_TILES, gdn_in.KB, in_chunks, res.in_nc, 1]
    in_writer_ct = [CB_IN0, CB_OUT, gdn_in.K_TILES, gdn_in.KB, SEM_ROW_A, in_chunks, res.in_nc, 1, CB_STAMP, stamps]
    in_writer_ct += [gdn_in.OUT_TILES, CB_STAGING] + fp.accessor_args(projected) + stamps_args
    in_writer_rt = [
        (
            ttnn.CoreCoord(*c),
            [
                stage_a,
                projected.buffer_address(),
                b * gdn_in.BANK_TILES + i * res.in_per,
                res.stamps.address(),
                pl.page(c),
            ],
        )
        for c, b, i in res.in_workers
    ]
    out_reader_ct = [
        CB_W,
        gdn_out.K_TILES,
        gdn_out.KB,
        out_chunks,
        res.out_nc,
        gdn_out.BANK_TILES,
        bf8,
        1,
        SEM_READY,
        CB_STAMP,
    ]
    out_reader_rt = [
        (ttnn.CoreCoord(*c), [out_weight.buffer_address(), b, i * res.out_per, xn.x, xn.y])
        for c, b, i in res.out_workers
    ]
    out_compute_ct = [CB_IN0, CB_W, CB_OUT, gdn_out.K_TILES, gdn_out.KB, out_chunks, res.out_nc, 1]
    out_writer_ct = [
        CB_IN0,
        CB_OUT,
        gdn_out.K_TILES,
        gdn_out.KB,
        SEM_ROW_B,
        out_chunks,
        res.out_nc,
        SEM_OUTBOX,
        CB_STAMP,
    ]
    out_writer_ct += [stamps] + stamps_args
    out_writer_rt = [
        (
            ttnn.CoreCoord(*c),
            [
                stage_b,
                b * gdn_out.BANK_TILES + i * res.out_per,
                res.outbox.address(),
                rn.x,
                rn.y,
                res.stamps.address(),
                pl.page(c),
            ],
        )
        for c, b, i in res.out_workers
    ]
    older, newest, taps, constants, norm, recurrent = step_tensors
    direct = os.environ.get(GATED_DIRECT_ENV, "1") != "0" and gdn_step.row_tail(recurrent)
    gated_box = res.gated_box.address() if direct else 0
    unit_kernels, unit_cbs, unit_semaphores, _ = gdn_step.parts(
        projected,
        older,
        newest,
        taps,
        constants,
        norm,
        recurrent,
        gated,
        split=gdn_step.SPLIT,
        cores=res.units,
        in_ready_semaphore=SEM_PROJ_READY,
        post=(SEM_GATED, rn.x, rn.y),
        ready=(SEM_READY, xn.x, xn.y),
        semaphores=(SEM_UNIT_O, SEM_UNIT_QK, SEM_UNIT_READY),
        stamps=(res.stamps.address(), pl.page) if stamps else None,
        gated_box=gated_box,
    )
    if res.layout == "shared":
        worker_kernels = _shared_worker_kernels(res, in_weight, out_weight, projected, stamps, stamps_args, xn, rn, gr)
    else:
        in_noc = int(os.environ.get(IN_READER_NOC_ENV, "") or 0)
        worker_kernels = [
            fp.data_kernel(
                gdn_in.MM_READER,
                in_set,
                in_reader_ct,
                in_reader_rt,
                processor=1,
                noc=in_noc,
                named={"start_semaphore": gdn_in.NONE, "blocked": 0, "depth": res.in_read_depth},
                defines=res.tag_defines("CONSUME"),
            ),
            fp.compute_kernel(
                gdn_in.MM_COMPUTE,
                in_set,
                in_compute_ct,
                fidelity=ttnn.MathFidelity.HiFi2,
                fp32_dest=True,
                defines=[("GDN_MM_CT", "1")] if os.environ.get(IN_CT_ENV, "") == "1" else [],
            ),
            fp.data_kernel(
                gdn_in.MM_WRITER,
                in_set,
                in_writer_ct,
                in_writer_rt,
                processor=0,
                noc=1 - in_noc,
                named={"post_semaphore": SEM_PROJ, "post_x": xn.x, "post_y": xn.y},
            ),
            fp.reader_kernel(
                gdn_in.MM_READER,
                out_set,
                out_reader_ct,
                out_reader_rt,
                named={"start_semaphore": SEM_PROJ_READY, "blocked": 0, "depth": res.out_read_depth},
            ),
            fp.compute_kernel(
                gdn_in.MM_COMPUTE, out_set, out_compute_ct, fidelity=ttnn.MathFidelity.HiFi2, fp32_dest=True
            ),
            fp.writer_kernel(gdn_out.W_WRITER, out_set, out_writer_ct, out_writer_rt),
        ]
    rs_sum_kernel = (
        []
        if res.sum_cores
        else [
            fp.compute_kernel(
                gdn_out.RS_SUM,
                r_set,
                [CB_RS_SUM, CB_RS_ZERO, CB_RS_RES, gdn_out.OUT_TILES, group.devices],
                fp32_dest=True,
            )
        ]
    )
    fixed = (
        worker_kernels
        + rs_sum_kernel
        + [*unit_kernels]
        + gr_kernels
        + sum_kernels
        + pl.filler_kernel(SEM_READY, res.xchg)
    )

    xchg_ct = [group.devices, group.code, gdn_in.TILES, gdn_in.CHUNK, 1, SEM_PACKED_A, SEM_READY, SEM_ROW_A]
    xchg_ct += [pl.ncores - 1, CB_STAMP, CB_XSCRATCH, stamps] + fp.accessor_args(hidden) + stamps_args
    xchg_named = {"proj_semaphore": SEM_PROJ, "proj_count": len(res.in_workers), "proj_ready_semaphore": SEM_PROJ_READY}
    xchg_named.update(gr_head.xchg_named(SEM_GR_STAGED, SEM_GR_FLAG) if res.gr else gdn_in.GR_OFF)
    rs_ct = [group.devices, group.code, gdn_out.K_TILES, gdn_out.OUT_TILES, gdn_out.TOTAL_TILES, SEM_READY, SEM_ROW_B]
    rs_ct += [SEM_PACKED_B, SEM_OUTBOX, 0, CB_RS_SCRATCH, CB_RS_GROW, CB_RS_SUM, CB_RS_RES, CB_RS_STAGING, CB_STAMP]
    rs_ct += [stamps, CB_RS_ZERO] + fp.accessor_args(gated) + fp.accessor_args(out) + stamps_args
    rs_named = {
        "gated_semaphore": SEM_GATED,
        "gated_count": len(res.units),
        "ready_semaphore": SEM_READY,
        "ready_x": xn.x,
        "ready_y": xn.y,
        "sum_cores": len(res.sum_cores),
        "sum_go_semaphore": SEM_SUM_GO,
        "gated_box": gated_box,
    }
    for i in range(4):
        sc = pl.noc(res.sum_cores[i]) if i < len(res.sum_cores) else None
        rs_named[f"sum_x{i}"], rs_named[f"sum_y{i}"] = (sc.x, sc.y) if sc else (0, 0)
    x_core, r_core = ttnn.CoreCoord(*res.xchg), ttnn.CoreCoord(*res.rs)

    def xchg_kernels(rank, backward, forward):
        base = [rank, *res.round_a.args(), hidden.buffer_address(), stage_a, *pl.full_rect_args(), res.stamps.address()]
        base += [pl.page(res.xchg)]
        if res.gr:
            base += [*res.round_g.args(), res.gr_staging.address(), res.gr_cast.address()]
        return [
            fp.reader_kernel(
                gdn_in.XCHG,
                x_set,
                xchg_ct,
                [(x_core, base + list(backward))],
                defines=group.defines(),
                named=xchg_named,
            ),
            fp.writer_kernel(
                gdn_in.XCHG, x_set, xchg_ct, [(x_core, base + list(forward))], defines=group.defines(), named=xchg_named
            ),
        ]

    def rs_kernels(rank, backward, forward):
        base = [rank, *res.round_b.args(), gated.buffer_address(), stage_b, *pl.full_rect_args(), res.outbox.address()]
        base += [out.buffer_address(), res.stamps.address(), pl.page(res.rs)]
        return [
            fp.reader_kernel(
                gdn_out.RS_CORE,
                r_set,
                rs_ct,
                [(r_core, base + list(backward))],
                defines=group.defines(),
                named=rs_named,
            ),
            fp.writer_kernel(
                gdn_out.RS_CORE, r_set, rs_ct, [(r_core, base + list(forward))], defines=group.defines(), named=rs_named
            ),
        ]

    return halfprog.mesh_program(
        group,
        fixed,
        cbs + unit_cbs + gr_cbs + sum_cbs,
        semaphores + unit_semaphores,
        exchanges=[(res.xchg, IN_LINK, xchg_kernels), (res.rs, OUT_LINK, rs_kernels)],
        ready=halfprog.ready_globals(group.mesh, (NAME, tuple(res.xchg), pl.ncores - 1), pl.full),
    )


def _shared_worker_kernels(res, in_weight, out_weight, projected, stamps, stamps_args, xn, rn, gr=None):
    """kernels/w2_*.cpp on the weight workers: phase A (in-proj) everywhere, phase B (out-proj) on the first out_wpb
    workers of each bank (has_b 1 / 0), and with the GR head the GR phase first on its down and gate workers (one kernel
    group per (has_b, GR role))."""

    pl = res.placement
    bf8 = fp.TILE_BYTES[ttnn.bfloat8_b]
    in_chunks, out_chunks = res.in_per // res.in_nc, res.out_per // res.out_nc
    phase_a_r = [CB_W, gdn_in.K_TILES, gdn_in.KB, in_chunks, res.in_nc, gdn_in.BANK_TILES, bf8]
    phase_b_r = [CB_W2, gdn_out.K_TILES, gdn_out.KB, out_chunks, res.out_nc, gdn_out.BANK_TILES, bf8]
    phase_a_c = [CB_IN0, CB_W, CB_OUT, gdn_in.K_TILES, gdn_in.KB, in_chunks, res.in_nc]
    phase_b_c = [CB_IN0B, CB_W2, CB_OUT2, gdn_out.K_TILES, gdn_out.KB, out_chunks, res.out_nc]
    phase_a_w = [CB_IN0, CB_OUT, gdn_in.K_TILES, gdn_in.KB, SEM_ROW_A, in_chunks, res.in_nc, gdn_in.OUT_TILES, SEM_PROJ]
    phase_b_w = [CB_IN0B, CB_OUT2, gdn_out.K_TILES, gdn_out.KB, SEM_ROW_B, out_chunks, res.out_nc, SEM_OUTBOX]
    owners = {c for c, _, _ in res.out_workers}
    if gr is not None:
        _, _, down_inject, up, _, _ = gr
        weights = {"down": down_inject, "gate": up, "off": in_weight}
        staging, cast = res.gr_staging.address(), res.gr_cast.address()
    else:
        weights, staging, cast = {"off": in_weight}, 0, 0
    kernels = []
    for has_b in (1, 0):
        for role in ("down", "gate", "off"):
            group = [
                (c, b, i)
                for c, b, i in res.in_workers
                if (c in owners) == bool(has_b) and res.gr_roles.get(c, ("off", 0))[0] == role
            ]
            if not group:
                continue
            cores = halfprog.core_set([c for c, _, _ in group])
            named = gr_head.worker_named(role, flag_sem=SEM_GR_FLAG, staged_sem=SEM_GR_STAGED)
            extra = {
                c: gr_head.worker_runtime(role, res.gr_roles.get(c, ("off", 0))[1], weights[role], staging, cast)
                for c, _, _ in group
            }
            reader_rt = [
                (
                    ttnn.CoreCoord(*c),
                    [
                        xn.x,
                        xn.y,
                        in_weight.buffer_address(),
                        b,
                        i * res.in_per,
                        out_weight.buffer_address(),
                        b,
                        i * res.out_per if has_b else 0,
                    ]
                    + extra[c][0],
                )
                for c, b, i in group
            ]
            writer_rt = [
                (
                    ttnn.CoreCoord(*c),
                    [
                        res.stage_a.address(),
                        projected.buffer_address(),
                        b * gdn_in.BANK_TILES + i * res.in_per,
                        xn.x,
                        xn.y,
                        res.stage_b.address(),
                        b * gdn_out.BANK_TILES + i * res.out_per if has_b else 0,
                        res.outbox.address(),
                        rn.x,
                        rn.y,
                        res.stamps.address(),
                        pl.page(c),
                    ]
                    + extra[c][1],
                )
                for c, b, i in group
            ]
            unpack = (gr_head.W_NORM, gr_head.W_UP, gr_head.W_GATE) if role == "gate" else ()
            kernels += [
                fp.reader_kernel(
                    W2_READER,
                    cores,
                    [SEM_READY, CB_STAMP, has_b, SEM_PROJ_READY, *phase_a_r, *phase_b_r]
                    + fp.accessor_args(weights[role]),
                    reader_rt,
                    named=named["reader"],
                ),
                fp.compute_kernel(
                    W2_COMPUTE,
                    cores,
                    [has_b, *phase_a_c, *phase_b_c],
                    named=named["compute"],
                    fidelity=ttnn.MathFidelity.HiFi2,
                    fp32_dest=True,
                    unpack_to_dest_fp32=unpack,
                ),
                fp.writer_kernel(
                    W2_WRITER,
                    cores,
                    [has_b, CB_STAMP, stamps, CB_STAGING, *phase_a_w, *phase_b_w]
                    + fp.accessor_args(projected)
                    + stamps_args,
                    writer_rt,
                    named=named["writer"],
                ),
            ]
    return kernels


class Prefetch:
    """The in-proj weight prefetch the GR read in front carries: its kernel and CBs on ``cells`` (the in-proj workers)."""

    def __init__(self, in_weight, res: Resources) -> None:
        in_cores = [c for c, _, _ in res.in_workers]
        in_set = halfprog.core_set(in_cores)
        bf8 = fp.TILE_BYTES[ttnn.bfloat8_b]
        xn = res.placement.noc(res.xchg)
        self.cells = set(in_cores)
        self.tensors = [in_weight]
        # gdn_core's first two CBs on these cores, so the weight CB lands at the address its reader checks
        self.cbs = [
            fp.cb_descriptor(CB_IN0, ttnn.bfloat16, 2048, gdn_in.K_TILES, in_set),
            fp.cb_descriptor(CB_W, ttnn.bfloat8_b, bf8, res.in_w_pages, in_set),
        ]
        ct = [CB_W, gdn_in.K_TILES, gdn_in.KB, res.in_per // res.in_nc, res.in_nc, gdn_in.BANK_TILES, bf8, 1]
        ct += [gdn_in.NONE, gdn_in.NONE]
        self.address = in_weight.buffer_address()
        self.sequence = 1 + next(_SEQUENCE) % 0x7FFFFFFF
        rt = [
            (ttnn.CoreCoord(*c), [self.address, b, i * res.in_per, xn.x, xn.y, self.sequence])
            for c, b, i in res.in_workers
        ]
        in_noc = int(os.environ.get(IN_READER_NOC_ENV, "") or 0)
        depth = int(os.environ.get(PREFETCH_DEPTH_ENV, "") or res.in_read_depth)
        if not 2 <= depth <= 8:
            raise ValueError(f"{PREFETCH_DEPTH_ENV} must be 2..8, got {depth}")
        named = {"start_semaphore": gdn_in.NONE, "blocked": 0, "depth": depth}
        self._kernel = (in_set, ct, rt, in_noc, named, res.tag_defines("PRODUCE"))

    def kernels(self) -> list:
        """A fresh descriptor per call (a mesh program's ranks each get their own)."""

        in_set, ct, rt, in_noc, named, defines = self._kernel
        return [fp.data_kernel(gdn_in.MM_READER, in_set, ct, rt, processor=1, noc=in_noc, named=named, defines=defines)]

    def enqueued(self) -> None:
        """Called once the read carrying this prefetch is enqueued: the next gdn_core of the weight may take it."""

        _PENDING[:] = [(self.sequence, self.address, _operation_id())]


def decode_prefetch(gdn, mesh):
    """The GR read's in-proj prefetch for ``gdn``'s next decode (None unless QWEN38_GDN_CORE_PREFETCH=1 fits)."""

    if not prefetch_on():
        return None
    try:
        res = resources(mesh)
    except RuntimeError:
        return None
    if not res.prefetch or gdn.weights.projection_dtype != ttnn.bfloat8_b:
        return None
    return Prefetch(gdn.weights.qkvzab, res)


def run(hidden, in_weight, step_tensors, out_weight, res: Resources, gr=None):
    """Returns this device's block output [1,1,1,640] (DRAM, hidden-sharded).  With ``res.gr`` and ``gr`` =
    (residual, gamma rows, down_inject, up) the GR read runs at the head (``hidden`` is ignored; pass the residual) and
    the result is ``(block output, injection)``."""

    mesh = hidden.device()
    projected = fp.allocate(
        (1, 1, 1, gdn_in.PROJECTION_WIDTH), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.L1_MEMORY_CONFIG
    )
    gated = fp.allocate((1, 1, 1, gdn_out.VALUE_WIDTH), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.L1_MEMORY_CONFIG)
    out = fp.allocate((1, 1, 1, gdn_out.LOCAL_HIDDEN), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)
    older, newest, taps, constants, norm, recurrent = step_tensors
    io = [hidden, in_weight, projected, *older, *taps, constants, norm, recurrent, newest, gated, out_weight]
    io += [
        res.round_a.land,
        res.round_b.land,
        res.outbox.tensor,
        res.gated_box.tensor,
        res.stage_a.tensor,
        res.stage_b.tensor,
    ]
    gr_full, injection = None, None
    if res.gr:
        if gr is None:
            raise ValueError(f"gdn_core with {GR_ENV}=1 needs gr=(residual, gamma rows, down_inject, up)")
        residual, gamma_rows, down_inject, up = gr
        injection = fp.allocate((1, 1, 1, gr_head.B), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh)
        gr_full = (residual, gamma_rows, down_inject, up, None, injection)
        io += [residual, gamma_rows, down_inject, up, res.round_g.land, res.gr_staging.tensor, res.gr_cast.tensor]
        io += [injection]
    io += [res.stamps.tensor, out]
    descriptor = program(hidden, in_weight, projected, step_tensors, gated, out_weight, out, res, gr=gr_full)
    outputs = [(out, 3)] + ([(injection, None)] if injection is not None else [])
    fp.run_program(io, descriptor, meta=fp.program_meta(NAME, "decode", outputs=outputs))
    ttnn.deallocate(projected)
    ttnn.deallocate(gated)
    return (out, injection) if res.gr else out


def gdn_core(gdn, hidden_sharded, window, state):
    """The block output at the chain site; updates ``state.recurrent`` and the newest conv slot in place."""

    step_tensors = (
        window[:3],
        window[3],
        gdn.weights.conv_taps,
        gdn_step._constants(gdn),
        gdn.weights.norm,
        state.recurrent,
    )
    return run(hidden_sharded, gdn.weights.qkvzab, step_tensors, gdn.weights.out, resources(hidden_sharded.device()))


def prepare(mesh) -> bool:
    """Allocate the per-mesh resources before any capture; False (logged once) on a grid the placement does not fit."""

    try:
        resources(mesh)
    except RuntimeError as error:
        _refuse_once(mesh, error)
        return False
    return True


def admits(gdn, hidden_sharded, window, state) -> bool:
    mesh = hidden_sharded.device()
    grid = mesh.compute_with_storage_grid_size()
    try:
        res = resources(mesh)
    except RuntimeError as error:  # a grid the layout does not fit: the composed GDN chain runs instead
        _refuse_once(mesh, error)
        return False
    needed = 2 + 8 * res.in_wpb + (8 * res.out_wpb if res.layout != "shared" else 0) + UNITS + len(res.sum_cores)
    return (
        gdn_in.admits(gdn, hidden_sharded)
        and gdn.weights.projection_dtype == ttnn.bfloat8_b
        and state.batch_size == 1
        and (
            tuple(state.recurrent.shape) == (1, gdn_step.HEADS, gdn_step.HEAD_DIM, gdn_step.HEAD_DIM)
            # gdn_step's slice-order state (SFPU recurrence + row tail)
            or tuple(state.recurrent.shape) == (1, 1, gdn_step.SLICE_ROWS, gdn_step.SLICE_WORDS)
        )
        and grid.x * grid.y >= needed
    )


_REFUSED: set = set()


def _refuse_once(mesh, error) -> None:
    if id(mesh) not in _REFUSED:
        _REFUSED.add(id(mesh))
        logger.warning(f"gdn_core refused on this mesh, composed GDN chain instead: {error}")


def _composed(gdn, hidden_sharded, window, state):
    raise RuntimeError("gdn_core's composed form is Qwen38TTNNGDN.forward_decode's own chain")


register(
    FusedKernel(
        name=NAME,
        replaces="the GDN decode from the block all-gather to the reduce-scatter (gdn_in, gdn_step, gdn_out) as one "
        "program with point-to-point hand-offs; COMPONENT class (gdn_step's rounding)",
        tolerance=COMPONENT,
        fused=gdn_core,
        composed=_composed,
        component_proof="test_gdn_core_device: the fused half against the composed gdn_in, gdn_step and gdn_out chain on "
        "real inputs (gdn_step's own proof covers the step against the CPU oracle)",
        gate=None,
        admits=admits,
    )
)
