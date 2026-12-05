# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""PACKED_GATHER_HIDE=on (PB.3H, OWNER 2026-11-19 20:55): a packed chunk's per-segment history all-gathers run
CONCURRENT with the attention, on a sub-device of their own.

Off (PB.3A): every segment's history prefetch (tt/history_gather.prefetch: each KV source's served history [0, c hs)
of the segment's slot packed to 4-bit records and all-gathered over the whole mesh into the lane's buffer) runs serially
at the chunk's first engram wait, and each segment's tail (the chunk's own periods, written by the source layer's
compressor) serially at the source layer's table. On one command queue these add up on the device's critical path.

On (this file; deepseek_v3_d_p's sparse_sdpa-beside-push pattern, tt/mla/sparse_kv_push.py + mla._beside_prefetch):
``Split`` is one sub-device manager per mesh: sub-device 0 = the matmul grid (MAX_WORKER_CORES: 11 x 10 from (0, 0) on
the Galaxy, where every matmul and every bring-up fork with ``max_grid`` runs), sub-device 1 = the rest of the grid
(the 12th column: 10 cores, the full-mesh gather's 2 rings x 2 directions x 2 links workers + 2 copy cores). A
``region`` loads it, enqueues gathers on sub-device 1 (high_bw_all_gather's subdevice_id / sub_core_grids, with the
caller-owned semaphores: its allocation-free path for concurrent sub-device dispatch), runs a compute block on
sub-device 0 (every stock non-matmul op's ``sub_cores()`` moved to the matmul grid for the block,
cores.nonmm_on_mm_grid; the block has no fabric op) and clears the manager, which joins both.

Per packed chunk (``Hide``, made by tt/packed_onecall.OneCall when the switch is on and the grid has a free column):
- the history prefetch of every (source, segment) is a pending item instead of an engram-wait job. Each layer's
  attention phase (wq_b, rope chain, sparse_sdpa, rope chain, wo_a, wo_b: ~1.2 ms a layer at 8192 rows) is a region
  that gathers the most urgent source's next items, spread over the layers before that source's first reader
  (source 2's four at layers 0-1, 8's at 2-7, 14's at 8-13). The items' packs (local, sub-device 0's grid) run just
  before the region into record buffers of their own (``_loc``), so no gather reads a buffer a pack writes.
- at a source layer the tails of every segment are gathered beside the indexer's gates and query (matmuls and a rope
  chain), right after the compressor's writes: pack + slice before, the slice_writes after the region; the table
  step then finds them done (history_gather.tail_finish / ``ready``).
- an item not gathered by its source's table (a shorter layer list) is gathered there serially (``flush``).
Same bytes at the same rows as off (data moves; the compute block's ops are row-local on any core count).

Dispatch is in order (one command queue): a program's launch waits for the previous program of ITS sub-device only,
but nothing behind it launches meanwhile. So a region's first gather goes before its compute steps and each further
gather between two steps (its launch waits for the gather before it, while the steps already launched run): a
region of k gathers and n steps puts gather j >= 1 before step min(n - 1, ceil(j n / k)).

Measurement (diagnostic, the walls' profiled run: history_gather.TRACE on): the real-time profiler keeps one open
record a command queue (a program's end is stamped while dispatch waits for workers), so it cannot show two
sub-devices' programs at once. ``Stamps`` instead: a one-core program that writes the chip's wall clock to a slot, on
sub-device 0 before every further gather (its launch waits for the step before: that step's end) and right after it
(launched once the gather before is done: the dispatch stall of the compute = their difference), and at the region's
end on sub-device 0 (the compute's end) then sub-device 1 (the last gather's end, at least the compute's): the
exposed gather time of a region = its stalls + max(0, last gather end - compute end); the rest of the gathers' time
ran beside the compute (``LOG``).

Boxes without a matmul cap (every box but the Galaxy) have no free column: ``Split.of`` is None and the switch does
nothing there (the serial path)."""

from __future__ import annotations

import importlib as _importlib
import time
from collections import defaultdict

import ttnn
from models.demos.common.bringup.testing import profiler

# DS41-311 (PB.HG): the package attribute fresh after a runner reload
_importlib.import_module(__package__ + ".history_gather")
from . import gather_engine, history_gather
from .cores import nonmm_on_mm_grid, worker_grid
from .settings import settings


def _as_sends(fn):
    """``fn()`` booked to the profile's history_gather section, then the section before it again (GE.1: the engine's
    signals and drains, and the serial flushes of the plan before it, never charged to a compute section)."""
    prev = getattr(profiler, "_P", {}).get("current")
    profiler.signpost("history_gather")
    try:
        return fn()
    finally:
        if prev:
            profiler.signpost(prev)


def hide_on() -> bool:
    """PACKED_GATHER_HIDE=on (call-time, bringup/hooks.py batch_call_settings)."""
    return settings.get("PACKED_GATHER_HIDE") == "on"


def _rect(x0: int, y0: int, x1: int, y1: int) -> ttnn.CoreRangeSet:
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))})


STATS = {"regions": 0, "prefetch": 0, "tails": 0, "flushed": 0}  # since load (diagnostic, tests)
LAST_PLAN: dict = {}  # PB.6L (diagnostic): the last packed chunk's piece plan (regions, unplaced, cover)
LOG: list = []  # (diagnostic, with history_gather.TRACE on) per region: (lanes of its gathers, [(kind, slot), ...])
DRAIN_LOG: list = (
    []
)  # (diagnostic, GE.1, with history_gather.TRACE on) per deadline drain: (source, slot before, after)
DRAIN_KINDS: list = []  # (diagnostic, GZ.1) DRAIN_LOG's deadline kinds ("k" / "h" / "all"), the packed drains'

K_STAMP = 7  # P1.8: ttnn.bringup.ds41.chunk_program's STAMP kind (chunk_program_device_operation_types.hpp)


class Stamps:
    """(diagnostic) The chip wall clock into slot ``i`` of a [1, 1, SLOTS, 16] uint32 DRAM buffer, every chip, from one
    core of sub-device 0 (``compute``) or 1 (``gather``): one native program each (P1.8: ttnn.bringup.ds41.chunk_program kind
    STAMP, ds41/chunk_program/device/kernels/stamp.cpp), the slot a runtime value. CU.2 removed the Python kernel
    string and ``_build`` (tests/native/test_native_p18.py's generic_op reference; bringup/REMOVED.md)."""

    SLOTS = 4096

    def __init__(self, mesh, split: "Split"):
        self.mesh, self.n = mesh, 0
        self.buf = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, self.SLOTS, 16]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        g = mesh.compute_with_storage_grid_size()
        self.cores = {"compute": (0, 0), "gather": (g.x - 1, 0)}
        self._pp = {}

    def __call__(self, where: str) -> int:
        """Stamp now (in queue order) from ``where``'s core; returns the slot."""
        plan = self._pp.get(where)
        if plan is None:
            from .page_copy import native_plan

            plan = self._pp[where] = native_plan(self.mesh, K_STAMP, list(self.cores[where]))
        i = self.n % self.SLOTS
        self.n += 1
        ttnn.bringup.ds41.chunk_program([self.buf], plan, [i])
        return i

    def read(self) -> list:
        """[chip] -> uint64 wall clock per slot (host; after a sync)."""
        import torch

        out = []
        for d in ttnn.get_device_tensors(self.buf):
            t = ttnn.to_torch(d).reshape(self.SLOTS, 16).to(torch.int64) & 0xFFFFFFFF
            out.append((t[:, 1] << 32) | t[:, 0])
        return out


_STAMPS: dict = {}


def warm_stamps(mesh) -> None:
    """(diagnostic) Both stamp programs built and run once in a region (their first use compiles: not inside a
    measured run)."""
    st, split = stamps(mesh), Split.of(mesh)
    if st is None:
        return
    mesh.load_sub_device_manager(split.mgr)
    try:
        st("compute")
        st("gather")
    finally:
        mesh.clear_loaded_sub_device_manager()


def stamps(mesh) -> "Stamps | None":
    """(diagnostic) The mesh's Stamps (made on first use) where the grid has a gather sub-device."""
    split = Split.of(mesh)
    if split is None:
        return None
    hit = _STAMPS.get(id(mesh))
    if hit is None or hit[0] is not mesh:
        hit = _STAMPS[id(mesh)] = (mesh, Stamps(mesh, split))
    return hit[1]


class Split:
    """The compute / gather sub-device manager of a mesh (made once, kept for the process)."""

    _BY: dict = {}

    @classmethod
    def of(cls, mesh) -> "Split | None":
        hit = cls._BY.get(id(mesh))
        if hit is None or hit[0] is not mesh:
            g, w = mesh.compute_with_storage_grid_size(), worker_grid(mesh)
            split = cls(mesh, w, g) if (w.y == g.y and w.x < g.x) else None
            hit = cls._BY[id(mesh)] = (mesh, split)
        return hit[1]

    def __init__(self, mesh, w, g):
        self.mesh = mesh
        self.compute = _rect(0, 0, w.x - 1, g.y - 1)
        self.gather = _rect(w.x, 0, g.x - 1, g.y - 1)
        self.mgr = mesh.create_sub_device_manager([ttnn.SubDevice([self.compute]), ttnn.SubDevice([self.gather])], 0)
        self.sub = dict(subdevice_id=ttnn.SubDeviceId(1), sub_core_grids=self.gather)

    def region(self, gathers: list, steps: list, section: str, after_last: bool = False, cover=None, own=None):
        """``gathers`` [(lane, fn(sub))] (each enqueues one gather on sub-device 1) beside the compute ``steps`` (each
        fn(previous result), sub-device 0); returns the last step's result. The first gather before the steps
        (its fence waits for the other chips, the compute needs no one: V3's order), gather j >= 1 before step
        min(n - 1, ceil(j n / k)). ``section``: the profile section the steps are charged to (the gathers: "history_gather").
        PB.6L: ``after_last`` lets a gather go after the last step (n: a 1-step region); ``cover`` (the steps' estimated
        ms, gathers given as (lane, fn, est ms)): gather j >= 1 before the step at which the gathers before it are
        estimated done (the steps taken as equally long), so its launch does not hold the compute launches behind it.
        """
        mesh = self.mesh
        k, n = len(gathers), len(steps)
        at = {}
        if cover is not None:  # PB.6L: by estimated time over the first ``own`` steps (the rest: packs, after them)
            done, m = 0.0, n if own is None else own
            for j, (lane, g, ms) in enumerate(gathers):
                pos = (
                    0 if j == 0 else max(j, min(m, -(-int(round(done * m * 1000)) // max(1, int(round(cover * 1000))))))
                )
                pos = min(pos, n)  # (one gather a step where the steps allow: its launch waits for the one before)
                at.setdefault(pos, []).append((lane, g))
                done += ms
            gathers = [(lane, g) for lane, g, _ in gathers]
        for j, g in enumerate(gathers if cover is None else ()):
            if (
                after_last
            ):  # PB.6L: gather j >= 1 before step ceil(j n / k), or after the last step (n: a 1-step region)
                at.setdefault(0 if j == 0 else max(1, min(n, -(-j * n // k))), []).append(g)
            else:
                at.setdefault(0 if j == 0 or n < 2 else max(1, min(n - 1, -(-j * n // k))), []).append(g)
        st = stamps(mesh) if history_gather.TRACE is not None else None
        log = []
        mesh.load_sub_device_manager(self.mgr)
        try:
            out = None
            if st is not None:
                log.append(("start", None, st("compute")))
            with nonmm_on_mm_grid():
                for i, step in enumerate(steps):
                    for j, (lane, g) in enumerate(at.get(i, ())):
                        stall = st is not None and (i > 0 or j > 0)
                        if stall:
                            log.append(("before", lane, st("compute")))
                        profiler.signpost("history_gather")
                        a = ttnn._ttnn.get_device_operation_id() if st is not None else None
                        g(self.sub)
                        if st is not None:
                            log.append(("ids", lane, (a, ttnn._ttnn.get_device_operation_id())))
                        if stall:
                            log.append(("after", lane, st("compute")))
                    profiler.signpost(section)
                    out = step(out)
                    if st is not None and own is not None and i == own - 1 and own < n:
                        log.append(("end_own", None, st("compute")))  # (GE.1: the region's own steps, packs after)
                for j, (lane, g) in enumerate(at.get(n, ())):  # (PB.6L: after the last step)
                    if st is not None:
                        log.append(("before", lane, st("compute")))
                    profiler.signpost("history_gather")
                    a = ttnn._ttnn.get_device_operation_id() if st is not None else None
                    g(self.sub)
                    if st is not None:
                        log.append(("ids", lane, (a, ttnn._ttnn.get_device_operation_id())))
                        log.append(("after", lane, st("compute")))
            if st is not None:
                log.append(("end_compute", None, st("compute")))
                log.append(("end_gather", gathers[-1][0], st("gather")))
                LOG.append(log)
            return out
        finally:
            mesh.clear_loaded_sub_device_manager()  # (joins both sub-devices)
            STATS["regions"] += 1


DEC_WEIGHT = 0.5  # the index-key decodes' region against an attention phase (PB.3H walls: ~0.6-1 vs ~1.3-1.5 ms)

# PACKED_LONG_HIDE=on (PB.6L): the planning estimates (ms; they place work, the bytes never depend on them). Measured
# on the 8x4 at 1M (tests/packed/test_long_hide_probe.py: bench and region stamps): a history gather on the gather
# column ~0.15 ms + its bytes at ~64 MB/ms alone, ~2x slower beside a DRAM-bound step (the decodes, the top-k), as
# fast beside the attention phase (sparse_sdpa, matmuls); serially (every core, next to the links) ~2.4x faster.
# A region's cover = the ms of gathering (at the alone rate) it hides: attention phase ~1.7-1.8 ms of compute -> 1.6
# (1M stamps: a 1.5 ms piece beside it, 0.00 ms past on every one of 12; 1.8: 0.03-0.14 past, two pieces 0.4-0.6:
# an overrun on the gather column costs ~2.4x the same rows gathered serially at the table, so the plan under-fills); the tails region at layers 8 / 14 is ~0.27 ms of compute, the
# tail gather fills it -> 0; the index top-k ~3.1e-6 ms a position of the longest lane, half of it (one 9k-row piece
# beside a 3.2 ms top-k: 0.00 past); the decodes (~200 rows/us on 11 x 10 cores, ~17.6 on 4 x 2; the region measured
# 7.8 ms at 1M beside 1.75 ms of pieces, 0 past) at the alone rate.
GATHER_FIXED_MS, GATHER_BYTES_MS = 0.15, 64e6
# PB.HG (PACKED_HIST_OWNED=on): the owned send's rate in bytes a chip RECEIVES (one history, its own segment's): 4 x 8
# chips at a 1M slot (80 MiB a chip) in 3.52 ms on the gather column (tests/packed/test_owned_send_ops.py; the four
# whole-mesh gathers it replaces 5.57 ms): fabric unicasts, several hops each, link-bound
OWNED_BYTES_MS = 24e6
COVER_ATTN_MS, COVER_TAILS_MS = 1.6, 0.0
DEC_COVER = 1.2  # the decodes' region measured 5.3-8.5 ms at 1M against ~3.9 ms of decodes
# the items' packs (slice + tilize + ckv_bfp4 of a whole history: ~0.4 ms at 1M, DRAM-bound) as compute steps of an
# earlier region: at most this many a region, each adding this much cover
PACKS_A_REGION, PACK_COVER_MS = 2, 0.2
TOPK_MS_A_POSITION, DEC_ROWS_US_WIDE, DEC_ROWS_US_NARROW = 3.1e-6, 200.0, 17.6
DRAM_BOUND_SLOWDOWN = 2.0  # (the top-k's)
BSEL_TOPK_COVER_MS = 0.5  # PB.BM: the block pre-selected top-k's region (probe: ~1 ms of steps at 1M, mostly not DRAM)
MIN_PIECE_ROWS = 512  # a smaller remainder of a region's cover is left unused; of an item, goes with its last piece
# at most a region: a later gather's launch waits for the one before it (and holds the compute launches behind it)
REGION_GATHERS = {"attn": 2, "dec": 4, "topk": 2, "tails": 1}


def long_on() -> bool:
    """PACKED_LONG_HIDE=on (PB.6L; call-time, bringup/hooks.py batch_call_settings)."""
    return settings.get("PACKED_LONG_HIDE") == "on"


# GH.1 (GATHER_PLAN, OWNER 2026-12-01): the plan's fixes, letters (settings.py GATHER_PLAN). Measured (results/
# GH.1_report.md, stamps per region at 4x2k 131k / 1M, 4x1792s 786k): the exposed regions were the ones the index-key
# send pieces (PB.KR, tt/owned_keys.Keys.make_plan) were laid on top of a history plan that had already filled their
# cover (attn 1: +3.4 ms of key sends beside a 1.6 ms cover, attn 3 / 5 / 9 +1-2 ms, tails 2 a 1.4 ms piece beside
# 0.2 ms of compute); the owned sends (PB.HG) run on the gather column at the alone rate beside the decodes and the
# top-k too (the dec region's 4.6 ms of planned sends ended 0.19 ms past its 3.73 ms of decodes at 1M).
# what GATHER_PLAN=on means: (b) only. One load, walls median of 12 / 16 runs, off -> b: 4x2k 131k -0.3 / -0.2 ms,
# 4x2k 1M -3.1 / -2.4, 4x1792s 786k -2.9 / -2.8; bc / abc / ab within 0.5 ms of b (c: an owned send serially costs
# what its overrun did, the column's alone rate either way; a: 786k stamps -0.7 ms, walls flat)
GATHER_PLAN_ON = "b"
DEC_COVER_A = 1.0  # (a) the decodes' region: the owned sends there at the alone rate, cover = the decodes' estimate
TOPK_COVER_A = 0.6  # (a) the block pre-selected top-k's region: 0.62-0.64 ms of steps at 786k-1M, 0 past beside 0.49
# (b) at most this many gathers (history + key pieces) a region of the joint plan
REGION_GATHERS_JOINT = {"attn": 3, "dec": 4, "topk": 2, "tails": 1}


# GE.1 (GATHER_ENGINE_SKIP=est): when a region is worth an engine launch. The walk's estimate at the engine's rate
# (tests/packed/test_gather_engine_op.py: a 1M slot's 81 MB a chip received in 2.75 ms alone, ~29.5 MB/ms); each
# launched region's cover, below its measured compute (GH.1 stamps: attention phases 0.95-1.5 ms, block-select top-k
# ~0.64, tails 0.20-0.22; the decodes their estimate): an underestimate only launches a region more (host ~0.25 ms)
ENGINE_BYTES_MS = 29e6
ENGINE_COVER_ATTN_MS, ENGINE_COVER_TOPK_MS, ENGINE_COVER_TAILS_MS, ENGINE_COVER_DEC = 1.0, 0.4, 0.15, 0.8
# GZ.1 (GATHER_ENGINE_SCORE=on): the packed indexer score's cover a 1M-token longest history (GE.1 profile: the
# indexer section 23 ms at 4x2k 1M, 18 at 786k over the source layers' scores and top-ks; set below it)
ENGINE_COVER_SCORE_MS_M = 4.0


def plan_flags() -> str:
    """GATHER_PLAN's letters (GATHER_PLAN=on, its only value since CU.1, GH.1)."""
    return GATHER_PLAN_ON


def _balance(items: list, slots: list, chunk: int) -> dict:
    """{region key: items} of one source (``slots``: [(key, weight)]): the largest histories first, each to the region
    with the least gathered rows a unit of weight after taking it (a gather's time grows with its rows); within a
    region the largest first (the steps after it hide the rest)."""
    rows = lambda it: (int(it[1].start) // int(chunk)) * (it[2].stripe // it[2].ratio)  # noqa: E731
    load = {k: 0 for k, _ in slots}
    out = {k: [] for k, _ in slots}
    for it in sorted(items, key=rows, reverse=True):
        k = min(slots, key=lambda kw: ((load[kw[0]] + rows(it)) / kw[1], str(kw[0])))[0]
        load[k] += rows(it)
        out[k].append(it)
    return out


_LOC: dict = {}  # (id(mesh), rows, k) -> (mesh, HistoryBuffer): record buffers of the region's k-th pack
_SMALL: dict = {}  # (id(mesh), rows, owners, bfp4, k) -> (mesh, HistoryBuffer): the k-th tail's gather output


def _held(store: dict, key, mesh, make):
    hit = store.get(key)
    if hit is None or hit[0] is not mesh or not hit[1].tensor.is_allocated():
        hit = store[key] = (mesh, make())
    return hit[1]


class Hide:
    """The hidden history gathers of one packed chunk (tt/packed_onecall.OneCall.hide)."""

    def __init__(self, oc, split: Split):
        self.oc, self.split = oc, split
        m = oc.model
        self.mesh, self.chunk = m.mesh, int(m.chunk)
        self.sources = sorted(m.history_sources())
        skipped = m._decoder_set if m.skip_mode == "decode" else frozenset()
        self.order = [i for i in sorted(m.blocks) if i not in skipped]  # (the layers whose attention phase runs)
        self.items = []  # (source, SegRun, compressed cache), source then lane order
        # PB.HG (PACKED_HIST_OWNED=on, a chip-aligned chunk: GluedCall.owned): ONE item a source, every segment's cache
        # (history_gather.OwnedGroup): one program moves every segment's rows to its own chips only
        self.groups = {}
        for s in self.sources:
            g = history_gather.owned_group(s) if getattr(oc, "owned", False) else None
            if g is not None:
                self.groups[s] = g
                self.items.append((s, history_gather.OwnedRun(max(g.starts)), g))
                continue
            for r in oc.pk.segs:
                c = r.state.compress.get(s)
                if c is not None and s not in r.state.shared_compress:
                    self.items.append((s, r, c.ckv))
        for r in oc.pk.segs:  # (no history prefetch at the engram wait: the items here; the index keys stay there)
            r.fields["_pf_start"] = None
        self.plan = {}  # source -> {region key: items}
        engram = getattr(m, "engram", None) or {}
        self.dec_layer = min(engram) if engram else None  # (the index keys are decoded at this layer's engram wait)
        self.dec_done = False
        self.flags = plan_flags()  # GH.1 (GATHER_PLAN)
        self.kplan = None  # GH.1 (b): the key send pieces of the joint plan {region key: [(source, a, b)]}
        # PB.6L: the pieces' plan over every cover region (``_long_plan``) when an item is longer than one attention
        # phase hides whole (a ~1M lane); shorter histories keep PB.3H's plan (whole items: no piece, pack or region
        # beyond it; 4 x 2k at 139k A/B: the pieces' plan +1.0 ms wall, PB.3H's 0)
        self.long = long_on() and self._long_items()
        # GE.1 (PACKED_GATHER_ENGINE=on): an owned chunk's sends as ONE engine launch a region over a static table
        # (``_e_init``); the plans below are not made then. Only when its longest segment history (the largest start,
        # runtime data) reaches GATHER_ENGINE_MIN_HIST (gather_engine.use); shorter chunks keep GH.1's plan
        self.eng = None
        if (
            self.groups
            and all(isinstance(it[2], history_gather.OwnedGroup) for it in self.items)
            and gather_engine.use(max(int(st) for g in self.groups.values() for st in g.starts))
        ):
            t_init = time.perf_counter()
            self._e_init()
            gather_engine._host("init", t_init)  # (diagnostic: the table's build, its write included)
        if self.eng is not None:
            self.long = False
        elif self.long:
            self._long_plan()
        # RS.1 (PACKED_REGION_PREP=ahead): the first region's plan and packs now (begin_packed, before layer 0 is queued)
        self.ahead = {}
        if self.eng is None and not self.long and self.items and self.order:
            from .owned_gather import prep_ahead

            if prep_ahead():
                i0 = self.order[0]
                self.ahead[("attn", i0)] = self._plans(self._take(i0))

    # ------------------------------------------------------------------ buffers
    def _loc(self, ckv, k: int):
        if not history_gather.bfp4_on():
            return None
        R = int(ckv.slab.rows)
        return _held(
            _LOC, (id(self.mesh), R, k), self.mesh, lambda: history_gather.HistoryBuffer(self.mesh, R, None, True)
        )

    def _loc_item(self, ckv, j: int):
        """PB.6L: item j's own record buffer for the chunk (its pieces may run regions after other items' packs)."""
        if not history_gather.bfp4_on():
            return None
        R = int(ckv.slab.rows)
        return _held(
            _LOC,
            (id(self.mesh), R, "item", j),
            self.mesh,
            lambda: history_gather.HistoryBuffer(self.mesh, R, None, True),
        )

    def _locs(self, group, key) -> list:
        """PB.HG: a group's record buffers (one an entry) for ``key`` (a region slot, an item, the tails)."""
        R = int(group.slab.rows)
        return [
            _held(
                _LOC,
                (id(self.mesh), R, "own", key, e),
                self.mesh,
                lambda: history_gather.HistoryBuffer(self.mesh, R, None, True),
            )
            for e in range(len(group.ckvs))
        ]

    def _prep(self, ckv, start: int, key):
        """``prefetch_prepare`` of an item (an owned group: every entry packed into its own record buffer)."""
        if isinstance(ckv, history_gather.OwnedGroup):
            return history_gather.owned_prepare(ckv, self.chunk, self._locs(ckv, key))
        loc = self._loc_item(ckv, key[1]) if key[0] == "item" else self._loc(ckv, key[1])
        return history_gather.prefetch_prepare(ckv, start, self.chunk, loc=loc)

    @staticmethod
    def _range(plan, a: int, b: int, sub=None) -> None:
        if isinstance(plan, history_gather.OwnedPlan):
            history_gather.owned_range(plan, a, b, sub)
        else:
            history_gather.prefetch_gather_range(plan, a, b, sub)

    def _bw(self, j: int) -> float:
        """Item j's planning rate (bytes a chip receives a ms)."""
        return OWNED_BYTES_MS if isinstance(self.items[j][2], history_gather.OwnedGroup) else GATHER_BYTES_MS

    @staticmethod
    def _owners(plan) -> int:
        return plan.owners if isinstance(plan, history_gather.OwnedPlan) else plan[4]

    def _small(self, plans: list):
        """The combined tail gather's output: [owners M, width] (M: every plan's rows together)."""
        buf, owners = plans[0][1], plans[0][5]
        rows = owners * sum(p[4] - p[3] for p in plans)
        from .page_copy import dyn

        if dyn("hist"):  # PB.7C: one size for every layout (history_gather.tails_max_rows)
            rows = owners * history_gather.tails_max_rows(plans)
        key = (id(self.mesh), rows, owners, buf.bfp4)
        return _held(_SMALL, key, self.mesh, lambda: history_gather.HistoryBuffer(self.mesh, rows, owners, buf.bfp4))

    # ------------------------------------------------------------------ prefetch items
    def _take(self, i: int) -> list:
        """The items of layer i's region: the most urgent source's, spread evenly over the attention phases left
        before its first reader (the source layer itself)."""
        if not self.items:
            return []
        s = self.items[0][0]
        if s <= i:
            return []  # (its reader runs now or ran: flush)
        return self._slot(("attn", i), i)

    def _slot(self, key, i: int) -> list:
        """The items of region ``key`` (("attn", layer) or ("dec",): the index-key decodes at the first engram wait)
        at layer i: the most urgent source's plan (made at its first region: its items balanced over the regions
        before its reader, the decodes' region weighted DEC_WEIGHT)."""
        if not self.items:
            return []
        s = self.items[0][0]
        if s <= i:
            return []
        if s not in self.plan:
            slots = [(("attn", j), 1.0) for j in self.order if i <= j < s]
            if self.dec_layer is not None and not self.dec_done and i <= self.dec_layer < s:
                slots.append((("dec",), DEC_WEIGHT))
            self.plan[s] = _balance([it for it in self.items if it[0] == s], slots or [(key, 1.0)], self.chunk)
        take = self.plan[s].get(key, [])
        ids = {id(it) for it in take}
        self.items = [it for it in self.items if id(it) not in ids]
        return take

    def decodes(self, steps: list) -> None:
        """The first engram wait's index-key decodes (``steps``: one a segment; local fork ops) as a region beside
        the prefetch gathers planned there."""
        self.dec_done = True
        if self.eng is not None:  # GE.1: the engine beside the decodes; the key pieces ready from the next region
            self._e_region(("dec",), steps, "attention")
            self._e_keys_ready()
            return
        self.attention(self.dec_layer, steps, key=("dec",))
        keys = getattr(self.oc, "keys", None)
        if keys is not None:  # PB.KR: the decoded histories' key sends, as pieces over the regions before each reader
            if self.kplan is not None:  # GH.1 (b): the joint plan's pieces (made with the history pieces)
                keys.use_plan(self.kplan, self.oc.model.index_sources())
            else:
                keys.make_plan(self.order, self.dec_layer, self.oc.model.index_sources(), spread="b" in self.flags)
                if "c" in self.flags and self.long:
                    self._trim_keys(keys)

    def keys_early(self) -> bool:
        """GZ.1 (GATHER_ENGINE_KEYS_EARLY=on, the engine's chunk): the decodes source by source (``decodes_src``)."""
        return self.eng is not None and getattr(self, "e_kearly", False) and self._e_live()

    def decodes_src(self, groups: list) -> None:
        """GZ.1: the index-key decodes as ``groups`` [(source, its steps: one a segment)] in index-source order, one
        engine region (the walk reads the device ready word): after each source's decodes are enqueued, its key piece's
        ready bit (queue order: the engine sends rows the decodes have written)."""
        self.dec_done = True
        eng, bits, steps = self.eng, 0, []
        for s, ss in groups:
            steps += ss
            if s in self.e_kbit:
                bits |= 1 << self.e_kbit[s]
                steps.append(lambda prev, b=bits: (_as_sends(lambda: eng.ready_bits(b)), prev)[1])
        self._e_region(("dec",), steps, "attention", dyn=True)
        self._e_keys_ready()

    def _trim_keys(self, keys) -> None:
        """GH.1 (c) without (b): each region's key pieces cut to the cover the history plan left there; the rest sent
        serially at the source's indexer (Keys.finish), not past the region's compute."""
        pos = {k: t for t, k in enumerate(self._order)}
        left = dict(self.cover_left)
        for key in sorted([k for k in keys.plan if k in pos], key=lambda k: pos[k]):
            keep = []
            for s, a, b in keys.plan[key]:
                per = keys.ms_a_row(s)
                room = left.get(key, 0.0) - GATHER_FIXED_MS
                take = b - a if room >= (b - a) * per else max(0, int(room / per) // 32 * 32)
                if take >= MIN_PIECE_ROWS or take == b - a:
                    keep.append((s, a, a + take))
                    left[key] = left.get(key, 0.0) - GATHER_FIXED_MS - take * per
                else:
                    take = 0
                if a + take < b:
                    keys.plan.setdefault(("serial", s), []).append((s, a + take, b))
            keys.plan[key] = keep
        LAST_PLAN["keys"] = {str(k): list(v) for k, v in keys.plan.items()}

    def _key_gathers(self, key) -> list:
        """PB.KR (PACKED_KEYS_OWNED=on): region ``key``'s index-key send pieces [(lane, fn(sub), est ms)]."""
        keys = getattr(self.oc, "keys", None)
        return keys.gathers(key) if keys is not None else []

    def attention(self, i: int, steps: list, key=None):
        """Layer i's attention phase (``steps``: fn(previous result) each) as a region beside its share of the
        pending prefetch gathers; returns the last step's result."""
        if self.eng is not None:
            return self._e_region(("attn", i) if key is None else key, steps, "attention")
        if self.long:
            return self._long_region(("attn", i) if key is None else key, steps, "attention")
        hit = self.ahead.pop(("attn", i), None) if key is None else None
        plans = hit if hit is not None else self._plans(self._take(i) if key is None else self._slot(key, i))
        kg = [(lane, g) for lane, g, _ in self._key_gathers(("attn", i) if key is None else key)]
        if not plans and kg:
            return self.split.region(kg, steps, "attention")
        if not plans:
            out = None
            for step in steps:
                out = step(out)
            return out
        STATS["prefetch"] += len(plans)
        gathers = [(lane, lambda sub, p=p: self._send_plan(sub, p)) for lane, p in plans] + kg
        return self.split.region(gathers, steps, "attention")

    @staticmethod
    def _send_plan(sub, p) -> None:
        if isinstance(p, history_gather.OwnedPlan):  # PB.HG: every segment's whole history, its chips only
            history_gather.owned_range(p, 0, None, sub)
            history_gather.owned_mark(p)
        else:
            history_gather.prefetch_gather(p, sub)

    def _plans(self, items: list) -> list:
        """[(lane, prefetch plan)] of a region's items, each packed into the region's k-th record buffers."""
        plans = []
        for k, (s, r, ckv) in enumerate(items):
            p = self._prep(ckv, r.start, ("slot", k))
            if p is not None:
                plans.append((r.lane, p))
        return plans

    def flush(self, s: int) -> None:
        """Source s's items not gathered yet (its first reader is here): serially, as off."""
        if self.eng is not None:  # GE.1: the deadline's drain (what the regions left of it)
            self.drain_for(s)
            return
        if self.long:
            _as_sends(lambda: self._long_flush(s))  # (GE.1: booked to history_gather, as the region gathers)
            return
        for key in list(self.ahead):  # RS.1: an ahead region that never ran (its layer had no phase): serially here
            for _, p in self.ahead.pop(key):
                self._send_plan(None, p)
                STATS["flushed"] += 1
        rest = [it for it in self.items if it[0] == s]
        if not rest:
            return
        self.items = [it for it in self.items if it[0] != s]
        for _, r, ckv in rest:
            if isinstance(ckv, history_gather.OwnedGroup):
                history_gather.owned_prefetch(ckv, self.chunk, self._locs(ckv, ("flush",)))
            else:
                history_gather.prefetch(ckv, r.start, self.chunk)
        STATS["flushed"] += len(rest)

    # ------------------------------------------------------------------ tails
    def tails_here(self, block) -> bool:
        """Layer ``block`` is a gathered KV source's own layer (its tails are gathered there)."""
        return block.kv_src == block.layer and block.layer in self.sources

    def tails(self, block, steps: list):
        """At a KV source layer whose history is gathered: every segment's tail (the chunk's own periods, just written
        by the compressor) gathered beside ``steps`` (the indexer's gates and query); returns the last step's result."""

        def serial():
            out = None
            for step in steps:
                out = step(out)
            return out

        s, i = block.kv_src, block.layer
        if self.eng is not None:
            return self._e_tails(s, i, steps)
        if s != i or s not in self.sources:
            return serial()
        if self.long:  # PB.6L: the source's items packed (their markers set); their pieces may still run at the top-k
            for j in [j for j, it in enumerate(self.items) if it is not None and it[0] == s]:
                self._pack(j)
        else:
            self.flush(s)
        group = self.groups.get(s)
        if group is not None:  # PB.HG: every segment's tail to its own chips, in place (no tail buffer / slice_write)
            plan = history_gather.owned_tails_prepare(group, self.chunk, self._locs(group, ("tail",)))
            pieces = [(lane, g) for lane, g, _ in self._long_gathers(("tails", i))] if self.long else []
            pieces += [(lane, g) for lane, g, _ in self._key_gathers(("tails", i))]
            STATS["tails"] += len(group.ckvs)
            gathers = [(-1, lambda sub: history_gather.owned_tails_send(plan, sub))] + pieces
            return self.split.region(gathers, steps, "indexer", after_last=self.long)
        plans = []
        for k, r in enumerate(self.oc.pk.segs):
            c = r.state.compress.get(s)
            if c is None or s in r.state.shared_compress:
                continue
            ckv = c.ckv
            nb = -(-(r.start + self.chunk) // self.chunk)
            local_rows = nb * ckv.stripe // ckv.ratio  # (tt/sparse_attention._compressed's gather rows)
            p = history_gather.tail_prepare(ckv, r.start, local_rows, loc=self._loc(ckv, k))
            if p is not None:
                plans.append(p)
        pieces = [(lane, g) for lane, g, _ in self._long_gathers(("tails", i))] if self.long else []
        if not plans:
            if pieces:
                return self.split.region(pieces, steps, "indexer", after_last=True)
            return serial()
        STATS["tails"] += len(plans)
        # ONE gather for every segment's tail (each owner's rows of every segment, segment after segment): a tail is
        # latency-bound (~0.45 ms on the gather column for 1.3 MB, PB.3H stamps), four back to back stalled the steps
        small = self._small(plans)
        x = history_gather.tails_input(plans)
        gathers = [(-1, lambda sub: history_gather.tails_gather(plans, x, small, sub))] + pieces
        out = self.split.region(gathers, steps, "indexer", after_last=self.long)
        history_gather.tails_finish(plans, small)
        return out

    def topk(self, i: int, steps: list):
        """PB.6L: layer i's index top-k (local, its own 110 cores) as a region beside the pieces planned there."""
        if self.eng is not None:
            return self._e_region(("topk", i), steps, "indexer")
        if not self.long:
            out = None
            for step in steps:
                out = step(out)
            return out
        return self._long_region(("topk", i), steps, "indexer")

    # ------------------------------------------------------------------ PB.6L: pieces over every cover region
    def _long_plan(self) -> None:
        """Every item's history planned as pieces over the cover regions before its source's reader: regions in time
        order (per layer: its tails region at a source layer, its index top-k, its attention phase; the decodes at the
        first engram layer), each given rows worth its estimated cover (``cover``: ms of gathering it hides), the most
        urgent source first, its items largest first, an item cut where a region's cover ends (a piece = an owner's
        row range: history_gather.owned_range; CU.2 removed the non-owned bfp4 range gather). What no region before the reader takes is
        gathered serially at the source's table (``_long_flush``: next to the links, ~2.4x faster than on the
        gather column)."""
        m = self.oc.model
        segs = self.oc.pk.segs
        self.packs = {}  # j -> prefetch_prepare plan (None: nothing to gather)
        self.left = {}  # j -> pieces not gathered yet
        rec = self._rec = history_gather.REC if history_gather.bfp4_on() else history_gather.WIDTH * 2
        top = max((int(r.start) for r in segs), default=0)
        cover, order = {}, []
        for i in self.order:
            blk = m.blocks.get(i)
            if blk is not None and i in self.sources and getattr(blk, "kv_src", None) == i:
                order.append(("tails", i))
                cover[("tails", i)] = COVER_TAILS_MS
            if blk is not None and getattr(blk, "indexer", None) is not None and m.cfg.is_index_source(i):
                order.append(("topk", i))
                cover[("topk", i)] = TOPK_MS_A_POSITION * top / DRAM_BOUND_SLOWDOWN
                ix = blk.indexer
                if ix.__dict__.get("_kbuf"):  # PB.BM: the block path's top-k is shorter (INDEXER_BLOCK_SELECT)
                    from .indexer import use_block_select

                    t = max(ix._kbuf)
                    if use_block_select(ix, ix.kv_len_of(top, t), t, packed=True):
                        bsel = TOPK_COVER_A if "a" in self.flags else BSEL_TOPK_COVER_MS
                        cover[("topk", i)] = min(cover[("topk", i)], bsel)
            if self.dec_layer == i:
                order.append(("dec",))
            order.append(("attn", i))
            cover[("attn", i)] = COVER_ATTN_MS
        if self.dec_layer is not None:
            from . import index_keys

            us = 0.0
            for r in segs:
                for i in m.index_sources():
                    c = r.state.compress.get(i)
                    if c is None or not getattr(c.index_k, "k_served", False):
                        continue
                    lo, _ = index_keys._span(c.index_k, r.start)
                    wide = lo >= index_keys.DECODE_WIDE_ROWS
                    us += lo / (DEC_ROWS_US_WIDE if wide else DEC_ROWS_US_NARROW)
            cover[("dec",)] = (DEC_COVER_A if "a" in self.flags else DEC_COVER) * us / 1e3

        def allowed(key, s: int) -> bool:
            if key[0] == "attn":
                return key[1] < s
            if key[0] in ("topk", "tails"):
                return key[1] <= s
            return self.dec_layer < s

        by_src = defaultdict(list)
        for j, (s, r, ckv) in enumerate(self.items):
            key = getattr(ckv, "history_key", None)
            h = (int(r.start) // self.chunk) * (ckv.stripe // ckv.ratio) if isinstance(key, tuple) else 0
            if h > 0:
                by_src[s].append((h, j, int(ckv.owners)))

        def place(cover: dict):
            lplan, unplaced, left = defaultdict(list), [], dict(cover)
            for s in sorted(by_src):
                queue = [[j, 0, h, owners] for h, j, owners in sorted(by_src[s], reverse=True)]
                for key in order:
                    if not queue:
                        break
                    if not allowed(key, s):
                        continue
                    while queue and len(lplan[key]) < REGION_GATHERS[key[0]]:
                        j, a, h, owners = queue[0]
                        room = (left[key] - GATHER_FIXED_MS) * self._bw(j) / (owners * rec)
                        if not history_gather.bfp4_on():  # (a bf16 history moves whole: the slab is ND-sharded)
                            room = h - a if room >= (h - a) else 0
                        take = h - a if room >= h - a else int(room) // 32 * 32
                        if h - a - take < MIN_PIECE_ROWS:  # (no tiny last piece: its fixed cost and launch wait)
                            take = h - a if room + MIN_PIECE_ROWS >= h - a else take - MIN_PIECE_ROWS
                        if take < min(MIN_PIECE_ROWS, h - a):
                            break
                        lplan[key].append((j, a, a + take))
                        left[key] -= GATHER_FIXED_MS + owners * take * rec / self._bw(j)
                        if a + take >= h:
                            queue.pop(0)
                        else:
                            queue[0][1] = a + take
                for j, a, h, owners in queue:
                    unplaced.append((j, a, h))
            return lplan, unplaced, left

        # GH.1 (b): the index-key sends (PB.KR) in the same budget: {source: (rows an owner, ms a row)}; a source's key
        # pieces go after the decodes' region, up to its tails region (its indexer scores after it)
        kdem = {}
        keys = getattr(self.oc, "keys", None)
        if "b" in self.flags and keys is not None and self.dec_layer is not None and ("dec",) in order:
            kdem = keys.demand(m.index_sources())
        tpos = {k: t for t, k in enumerate(order)}
        tdec = tpos.get(("dec",), len(order))

        def key_allowed(key, s: int) -> bool:
            if tpos[key] <= tdec:
                return False
            return key[1] < s if key[0] in ("attn", "topk") else (key[0] == "tails" and key[1] <= s)

        def place_joint(cover: dict):
            """Earliest reader first; in each region a source's key pieces (the earlier deadline: its indexer) then
            its history items (largest first), each cut where the region's cover ends. What no region takes: history
            serially at the table (``unplaced``), keys serially at the indexer with (c), else in their last region."""
            lplan, kplan, unplaced, left = defaultdict(list), defaultdict(list), [], dict(cover)
            for s in sorted(set(by_src) | set(kdem)):
                dem = []
                if s in kdem:
                    dem.append(["k", s, 0, kdem[s][0], kdem[s][1]])
                for h, j, owners in sorted(by_src.get(s, ()), reverse=True):
                    dem.append(["h", j, 0, h, owners * rec / self._bw(j)])
                for key in order:
                    for d in dem:
                        if d[2] >= d[3] or not (key_allowed(key, s) if d[0] == "k" else allowed(key, s)):
                            continue
                        while d[2] < d[3] and len(lplan[key]) + len(kplan[key]) < REGION_GATHERS_JOINT[key[0]]:
                            rem, per = d[3] - d[2], d[4]
                            room = (left[key] - GATHER_FIXED_MS) / per
                            take = rem if room >= rem else int(room) // 32 * 32
                            if rem - take < MIN_PIECE_ROWS:
                                take = rem if room + MIN_PIECE_ROWS >= rem else take - MIN_PIECE_ROWS
                            if take < min(MIN_PIECE_ROWS, rem):
                                break
                            (kplan if d[0] == "k" else lplan)[key].append((d[1], d[2], d[2] + take))
                            left[key] -= GATHER_FIXED_MS + take * per
                            d[2] += take
                for d in dem:
                    if d[2] >= d[3]:
                        continue
                    if d[0] == "h":
                        unplaced.append((d[1], d[2], d[3]))
                    elif "c" in self.flags:
                        kplan[("serial", s)].append((s, d[2], d[3]))
                    else:  # (the plan before GH.1's (c): the rest in the last region it may use, past its cover)
                        last = [k for k in order if key_allowed(k, s)]
                        if last:
                            kplan[last[-1]].append((s, d[2], d[3]))
                            left[last[-1]] -= GATHER_FIXED_MS + (d[3] - d[2]) * d[4]
                        else:
                            kplan[("serial", s)].append((s, d[2], d[3]))
            self.kplan = kplan
            return lplan, unplaced, left

        if kdem:
            place = place_joint  # noqa: F811

        def firsts(lplan) -> dict:
            """item -> the time index of its first piece's region (its source's attention, the table, if none)"""
            out = {}
            for t, key in enumerate(order):
                for j, _, _ in lplan.get(key, ()):
                    out.setdefault(j, t)
            for s_ in by_src:
                for _, j, _ in by_src[s_]:
                    out.setdefault(j, order.index(("attn", s_)) if ("attn", s_) in order else len(order))
            return out

        # the items' packs as leading compute steps of earlier regions (``pack_at``): each at least one region before
        # its first piece (the region's join orders it before the gather), the earliest needed first; they add cover
        lplan, unplaced, left = place(cover)
        first = firsts(lplan)
        self.pack_at = defaultdict(list)
        if history_gather.bfp4_on():
            todo = sorted(first, key=lambda j: (first[j], j))
            for t, key in enumerate(order):
                if key[0] == "tails":
                    continue
                for j in [j for j in todo if first[j] > t][:PACKS_A_REGION]:
                    self.pack_at[key].append(j)
                    todo.remove(j)
            cover2 = {k: v + PACK_COVER_MS * len(self.pack_at.get(k, ())) for k, v in cover.items()}
            lplan, unplaced, left = place(cover2)
            first = firsts(lplan)
            for t, key in enumerate(order):  # (an item whose first piece moved up to its pack's region: packed at use)
                self.pack_at[key] = [j for j in self.pack_at.get(key, ()) if first[j] > t]
            cover = cover2
        self.lplan, self.unplaced = lplan, unplaced
        for key, units in self.lplan.items():
            for j, a, b in units:
                self.left[j] = self.left.get(j, 0) + 1
        for j, a, b in self.unplaced:
            self.left[j] = self.left.get(j, 0) + 1
        self.cover, self.cover_left, self._order = cover, left, order
        LAST_PLAN.clear()  # (diagnostic: the last chunk's plan)
        LAST_PLAN.update(
            regions={str(k): [(j, a, b) for j, a, b in v] for k, v in self.lplan.items()},
            unplaced=list(self.unplaced),
            cover={str(k): round(v, 3) for k, v in cover.items()},
            packs={str(k): list(v) for k, v in self.pack_at.items() if v},
            flags=self.flags,
        )
        if self.kplan is not None:
            LAST_PLAN["keys"] = {str(k): list(v) for k, v in self.kplan.items() if v}
            LAST_PLAN["key_rows"] = {s: v[0] for s, v in kdem.items()}

    def _long_items(self) -> bool:
        """An item whose history (an owner's rows) is more than one attention phase's cover gathers (its gather on the
        gather column would outlast the phase it sits beside)."""
        if not history_gather.bfp4_on():
            return False
        for s, r, ckv in self.items:
            if not isinstance(getattr(ckv, "history_key", None), tuple):
                continue
            h = (int(r.start) // self.chunk) * (ckv.stripe // ckv.ratio)
            bw = OWNED_BYTES_MS if isinstance(ckv, history_gather.OwnedGroup) else GATHER_BYTES_MS
            if GATHER_FIXED_MS + int(ckv.owners) * h * history_gather.REC / bw > COVER_ATTN_MS:
                return True
        return False

    def _pack(self, j: int):
        """Item j packed into its own record buffer (once a chunk) and its prefetch marker set; returns its plan."""
        if j in self.packs:
            return self.packs[j]
        s, r, ckv = self.items[j]
        plan = self._prep(ckv, r.start, ("item", j))
        if plan is not None:
            if isinstance(plan, history_gather.OwnedPlan):
                history_gather.owned_mark(plan)
            else:
                history_gather.prefetch_mark(plan)
        self.packs[j] = plan
        return plan

    def _long_gathers(self, key) -> list:
        """The planned pieces of region ``key`` as region gathers [(lane, fn(sub))], their items packed now."""
        gathers = []
        for j, a, b in self.lplan.pop(key, []):
            if not self.left.get(j):
                continue
            plan = self._pack(j)
            if plan is None:
                continue

            def g(sub, plan=plan, j=j, a=a, b=b):
                self._range(plan, a, b, sub)
                self.left[j] -= 1

            ms = GATHER_FIXED_MS + self._owners(plan) * (b - a) * self._rec / self._bw(j)
            gathers.append((self.items[j][1].lane, g, ms))
        STATS["prefetch"] += len(gathers)
        return gathers

    def _long_region(self, key, steps: list, section: str):
        # (the packs after the region's own steps, passing its result through: the gathers are placed by the own
        # steps' time, and the packs' DRAM-bound time covers the last of them)
        packs = [lambda prev, j=j: (self._pack(j), prev)[1] for j in self.pack_at.pop(key, ())]
        n = len(steps)
        steps = list(steps) + packs
        gathers = self._long_gathers(key) + self._key_gathers(key)
        if not gathers:
            out = None
            for step in steps:
                out = step(out)
            return out
        return self.split.region(
            gathers, steps, section, after_last=True, cover=self.cover.get(key, 0.0) - PACK_COVER_MS * len(packs), own=n
        )

    def _long_flush(self, s: int) -> None:
        """Source s's pieces not gathered yet (a region of the plan did not run): serially, before its reader."""
        rest = 0
        for key in list(self.lplan):
            keep = []
            for j, a, b in self.lplan[key]:
                if self.items[j][0] != s:
                    keep.append((j, a, b))
                    continue
                plan = self._pack(j)
                if plan is not None and self.left.get(j):
                    self._range(plan, a, b)
                    self.left[j] -= 1
                    rest += 1
            self.lplan[key] = keep
        keep = []
        for j, a, b in self.unplaced:  # (pieces the plan did not place)
            if self.items[j][0] != s:
                keep.append((j, a, b))
                continue
            plan = self._pack(j)
            if plan is not None and self.left.get(j):
                self._range(plan, a, b)
                self.left[j] -= 1
                rest += 1
        self.unplaced = keep
        STATS["flushed"] += rest

    # ------------------------------------------------------------------ GE.1: the gather engine
    def _e_init(self) -> None:
        """The chunk's piece table, written once (tt/gather_engine.py). Per source s (sources in reader order, one
        deadline slot pair each: 2 k for its history and key pieces, 2 k + 1 for its tails):
            H(s)  every segment's history [0, h) of the owned group (its pack's ready bit: packed before the first
                  region for the first source, as a trailing step of an earlier region for the others),
            K(s)  every segment's decoded index keys [0, top) (PB.KR's rows the decodes hold, index_keys._span;
                  ready bit 1: after the decodes' region),
            T(s)  every segment's tails [h, local rows) (out of band: sent whole by the tails region's launch).
        In table order; the engine moves to s+1's pieces only once s's are sent (no lookahead past a deadline). The
        drain at s's first reader (``drain_for``: the key finish, else the table) sends what the regions left."""
        from . import index_keys, owned_keys

        m = self.oc.model
        eng = gather_engine.engine(self.mesh)
        if eng.place != "col11":  # (the regions' compute ops start at (0, 0): only the last column is free)
            return
        q_us = float(settings.get("GATHER_ENGINE_QUANTUM_US"))
        chunk = self.chunk
        keys = getattr(self.oc, "keys", None)
        kdem = {}
        if keys is not None and self.dec_layer is not None:
            for s in sorted(m.index_sources()):
                ents = keys._entries(s)
                if not ents:
                    continue
                tops = [int(index_keys._span(ik, r.start)[0]) // 32 * 32 for (ik, _), r in zip(ents, keys.segs)]
                if max(tops) > 0:
                    kdem[s] = (ents, tops)
        srcs = sorted(set(self.groups) | set(kdem))
        # GZ.1 (GATHER_ENGINE_ORDER): consumer = K(s), H(s), T(s) a source, each its own deadline slot (the keys
        # drained before the score, the history and tails before sparse_sdpa); source = GE.1's H(s), K(s), T(s), H and
        # K in one slot drained before the score
        cons = True  # (GATHER_ENGINE_ORDER=consumer, its only value since CU.1)
        per = 3 if cons else 2
        if per * len(srcs) > gather_engine.NSLOT:
            return
        pieces = []
        # DT.1 (GATHER_TABLE_SOURCE=device): the table's static rows a device template a plan shape, every entry's row
        # range derived on the device from its segment's actual_start in the chunk header (tt/glued_derive's); the
        # host keeps only what decides the launches (the h / key rows below: the region estimates, the key finish)
        dv = getattr(self.oc, "dv", None)
        hdr = getattr(dv, "hdr", None) if dv is not None else None
        dev = gather_engine.table_on_device() and hdr is not None
        host = not dev or gather_engine.CHECK is not None  # (CHECK: the host-built table too, to compare)
        dps = []
        npc = [0]  # (pieces in table order)

        def put(host_args, dev_args, **kw) -> None:
            if host:
                pieces.append(eng.piece(*host_args(), **kw))
            if dev:
                dps.append(eng.dpiece(*dev_args(), **kw))
            npc[0] += 1

        est = 0.0  # (the walk's estimated ms a chip at the engine's rate: when a region is worth a launch)
        self.e_sim = []  # GATHER_ENGINE_SKIP=est: [est ms left, ready bit] a walked piece, table order
        self.packs = {}  # (``_pack``'s: item -> its prefetch plan, once a chunk)
        self.e_slot, self.e_end, self.e_tail, self.e_hbit, self.e_hj = {}, {}, {}, {}, {}
        self.e_kpred, self.e_tents = {}, {}
        self.e_dl = []  # GZ.1: the deadlines in table order [(kind "k" / "h" / "all", source, upto, slot mask)]
        self.e_tslot, self.e_hslot = {}, {}
        pinfo = []  # (diagnostic) the walked pieces in table order: (kind, source, est ms, ready bit)
        # ready bits: 0 always; GZ.1: 1 + j the j-th index source's keys (each its own: GATHER_ENGINE_KEYS_EARLY marks
        # them ready one by one on the device; < 8, the device ready word's bits); then the history packs
        self.e_kbit = {s_: 1 + j for j, s_ in enumerate(sorted(kdem))}
        assert len(self.e_kbit) < 8, self.e_kbit
        bit = 1 + len(self.e_kbit) if self.e_kbit else 2
        for k, s in enumerate(srcs):
            kslot, hslot, tslot = (per * k, per * k + 1, per * k + 2) if cons else (per * k, per * k, per * k + 1)
            self.e_slot[s], self.e_hslot[s], self.e_tslot[s] = kslot, hslot, tslot

            def add_keys():
                ents, tops = kdem[s]
                ik0 = ents[0][0]
                tb, band = owned_keys._page(int(ik0.width))
                out = keys._out(ents)
                kb = self.e_kbit[s]
                KR = int(ik0.crows) // 32 * band
                # (DT.1: rows [0, ((start // geo.chunk) (geo.w // ratio) >> 5) band): index_keys._span's, in pages)
                put(
                    lambda: (out, KR, 1, tb, [(b_.tensor, 0, t // 32 * band) for (_, b_), t in zip(ents, tops)]),
                    lambda: (
                        out,
                        KR,
                        1,
                        tb,
                        [
                            (
                                b_.tensor,
                                gather_engine.D_RANGE,
                                int(r_.lane),
                                ik.geo.chunk,
                                ik.geo.w // ik.ratio,
                                5,
                                band,
                            )
                            for (ik, b_), r_ in zip(ents, keys.segs)
                        ],
                    ),
                    dest=keys.dest,
                    ready=kb,
                    slot=kslot,
                    quantum_us=q_us,
                )
                self.e_kpred[s] = tops
                ms_ = (eng.R_mesh - 1) * (max(tops) // 32 * band) * tb / ENGINE_BYTES_MS
                self.e_sim.append([ms_, kb])
                pinfo.append(("K", s, round(ms_, 3), kb))
                return ms_

            if cons and s in kdem:
                est += add_keys()
                self.e_dl.append(("k", s, npc[0], 1 << kslot))
            g = self.groups.get(s)
            if g is not None:
                j = next(t for t, it in enumerate(self.items) if it[0] == s)
                buf = history_gather._buffer(g.mesh, g.history_key)
                # (PF.2: R = the owner slots' stride of this call, history_gather.stride)
                R = history_gather.stride(buf, int(g.slab.rows))
                axis, page = history_gather._owned_axis(g.ckvs[0]), int(buf.tensor.shape[-1])
                hs = [(int(st) // chunk) * (ckv.stripe // ckv.ratio) for ckv, st in zip(g.ckvs, g.starts)]
                Ms = [ckv.stripe // ckv.ratio for ckv in g.ckvs]
                if max(hs) > 0:
                    locs = self._locs(g, ("item", j))
                    # (DT.1: rows [0, (start // chunk) M) of each entry, its start the header's segment g.lanes[e])
                    put(
                        lambda: (buf.tensor, R, axis, page, [(loc.tensor, 0, h) for loc, h in zip(locs, hs)]),
                        lambda: (
                            buf.tensor,
                            R,
                            axis,
                            page,
                            [
                                (loc.tensor, gather_engine.D_RANGE, ln, chunk, M, 0, 1)
                                for loc, ln, M in zip(locs, g.lanes, Ms)
                            ],
                        ),
                        dest=g.dest,
                        ready=bit,
                        slot=hslot,
                        quantum_us=q_us,
                    )
                    self.e_hbit[s], self.e_hj[s] = bit, j
                    G = eng.n if axis == 0 else eng.R_mesh
                    est += (G - 1) * max(hs) * page / ENGINE_BYTES_MS
                    self.e_sim.append([(G - 1) * max(hs) * page / ENGINE_BYTES_MS, bit])
                    pinfo.append(("H", s, round((G - 1) * max(hs) * page / ENGINE_BYTES_MS, 3), bit))
                    bit += 1
            if not cons and s in kdem:
                est += add_keys()
            if g is not None:
                tents = []
                tlocs = self._locs(g, ("tail",))
                for ckv, st, loc, h in zip(g.ckvs, g.starts, tlocs, hs):
                    nb = -(-(int(st) + chunk) // chunk)
                    tents.append((loc.tensor, h, nb * ckv.stripe // ckv.ratio))
                self.e_tail[s], self.e_tents[s] = npc[0], [(h, lr) for _, h, lr in tents]
                if dev:  # (DT.1: the tails' [c M, nb M) is nb stripe // ratio only when the ratio divides the stripe)
                    assert all(ckv.stripe % ckv.ratio == 0 for ckv in g.ckvs), [(c.stripe, c.ratio) for c in g.ckvs]
                put(
                    lambda: (buf.tensor, R, axis, page, tents),
                    lambda: (
                        buf.tensor,
                        R,
                        axis,
                        page,
                        [
                            (loc.tensor, gather_engine.D_TAIL, ln, chunk, M, 0, 1)
                            for loc, ln, M in zip(tlocs, g.lanes, Ms)
                        ],
                    ),
                    dest=g.dest,
                    ready=0,
                    slot=tslot,
                    quantum_us=q_us,
                    oob=True,
                )
            self.e_end[s] = npc[0]
            if g is not None or not cons:
                self.e_dl.append(("h" if cons else "all", s, npc[0], 1 << hslot))
        assert bit <= 32, bit
        if dev:  # DT.1: the template of this shape (made once) + the chunk header -> the table, on the device
            eng.write_table_derived(dps, hdr, 0, check=pieces if host else None, kind="packed")
        else:
            eng.write_table(pieces)
        self.eng = eng
        self.e_ready = 1  # (bit 0: always; e_kbit: the keys; then the history packs)
        self.e_kmask = sum(1 << b_ for b_ in self.e_kbit.values())
        self.e_packs = [s for s in srcs if s in self.e_hbit]  # (in reader order: the first packed before region 1)
        self.e_drained, self.e_tsent = set(), set()  # (drained: GZ.1 deadline indices into e_dl)
        # GZ.1 (OV-108): GATHER_ENGINE_LOOKAHEAD / _SCORE / _KEYS_EARLY on, _BACKOFF none (their only values since CU.1)
        self.e_look = True
        self.e_score = True
        self.e_kearly = bool(self.e_kbit)
        self.e_backoff = ()
        # GATHER_ENGINE_SKIP=est: a region is launched only while the host's simulation of the walk (each piece's
        # estimate, in table order, up to the first piece not ready: ``_e_sim_left``) has work left; each launch takes
        # its region's estimated cover off it (a tails region with its tails always); what the estimate misses is
        # drained at the deadline
        self.e_skip = True  # (GATHER_ENGINE_SKIP=est, its only value since CU.1)
        self.e_merge = True  # GR.1 (GATHER_ENGINE_MERGE=on, its only value since CU.1)
        self.e_open = None  # GR.1: a region held open for the one that follows back to back (``_e_region``)
        self.e_cover = {"attn": ENGINE_COVER_ATTN_MS, "topk": ENGINE_COVER_TOPK_MS, "tails": ENGINE_COVER_TAILS_MS}
        hmax = max(int(st) for g in self.groups.values() for st in g.starts)
        self.e_cover["score"] = ENGINE_COVER_SCORE_MS_M * hmax / 1e6
        us = 0.0
        if self.dec_layer is not None:  # (the decodes' cover, gather_hide._long_plan's estimate)
            for r in self.oc.pk.segs:
                for i in m.index_sources():
                    c = r.state.compress.get(i)
                    if c is None or not getattr(c.index_k, "k_served", False):
                        continue
                    lo, _ = index_keys._span(c.index_k, r.start)
                    us += lo / DEC_ROWS_US_WIDE  # (GE.1: the wide rate: 131k 0.6 vs 0.75 measured, 1M 4.6 vs 3.73)
        self.e_cover["dec"] = ENGINE_COVER_DEC * us / 1e3
        LAST_PLAN.clear()
        LAST_PLAN.update(
            engine=[(str(s), self.e_slot[s], self.e_end[s]) for s in srcs],
            deadlines=[(kd, s_, up) for kd, s_, up, _ in self.e_dl],
            order="consumer" if cons else "source",
            piece_est=pinfo,
            pieces=npc[0],
            quantum_us=q_us,
            est_ms=round(est, 3),
            cover_dec=round(self.e_cover["dec"], 3),
        )
        STATS["engine_chunks"] = STATS.get("engine_chunks", 0) + 1

    def _e_pack(self, s: int) -> None:
        """Source s's history items packed (their markers set) and its ready bit on from the next launch."""
        if s not in self.e_hbit or (self.e_ready >> self.e_hbit[s]) & 1:
            return
        self._pack(self.e_hj[s])
        self.e_ready |= 1 << self.e_hbit[s]
        if s in self.e_packs:
            self.e_packs.remove(s)

    def _e_keys_ready(self) -> None:
        """After the decodes' region: the key pieces' bit on; Keys sends at its finish only the rows past what the
        table sends (the rows each segment's decodes held, to the table's predicted rows)."""
        self.e_ready |= self.e_kmask
        keys = getattr(self.oc, "keys", None)
        if keys is None:
            return
        keys.plan.clear()
        for s in sorted(self.oc.model.index_sources()):
            ents = keys._entries(s)
            if not ents:
                continue
            held = [keys._holds(ik, b_) for ik, b_ in ents]
            pred = self.e_kpred.get(s, [0] * len(held))
            keys.held[s] = [min(h, p) for h, p in zip(held, pred)]

    def _e_sim_left(self) -> float:
        """The simulated walk's ready work left (ms): the pieces from the first unfinished one up to the first whose
        ready bit is not set."""
        tot = 0.0
        for left, bit in self.e_sim:
            if left <= 0.0:
                continue
            if not (self.e_ready >> bit) & 1:
                if self.e_look:  # GZ.1 (OV-108): the walk passes over it
                    continue
                break
            tot += left
        return tot

    def _e_sim_take(self, cover: float) -> None:
        """A launched region's estimated cover off the simulated walk (in table order, ready pieces only)."""
        for p in self.e_sim:
            if cover <= 0.0:
                return
            if p[0] <= 0.0:
                continue
            if not (self.e_ready >> p[1]) & 1:
                if self.e_look:
                    continue
                return
            t = min(p[0], cover)
            p[0] -= t
            cover -= t

    def _e_live(self) -> bool:
        return len(self.e_drained) < len(self.e_dl)

    def merge_on(self) -> bool:
        """GR.1 (GATHER_ENGINE_MERGE=on, the engine's chunk): a region may be held open for the region that follows it
        back to back (``_e_region(hold=...)``)."""
        return self.eng is not None and getattr(self, "e_merge", False)

    def _e_region(self, key, steps: list, section: str, oob: int | None = None, dyn: bool = False, hold=None):
        """One region: the engine launched beside ``steps`` (sub-device 1), the next history pack after them (the
        engine runs beside it too; its bit from the next launch), then the STOP word; the clear joins both.

        GR.1 (GATHER_ENGINE_MERGE): ``hold`` = the key of the region that follows back to back (the caller launches
        no device op in between): the region stays open (no STOP, no clear) and that region's ``_e_region`` runs its
        steps in it (one launch, one sub-device load / clear for both; the boundary writes a control word only where
        the back-off state changes). Any other engine call first closes a held region (``_e_close_held``)."""
        op = getattr(self, "e_open", None)
        if op is not None:
            if op["join"] == key:
                return self._e_join(op, key, steps, section)
            self._e_close_held()
        if self.e_packs and not (self.e_ready >> self.e_hbit[self.e_packs[0]]) & 1:  # (the first source: before)
            self._e_pack(self.e_packs[0])
        packs = [] if key[0] == "tails" else list(self.e_packs[:PACKS_A_REGION])
        if not self._e_live() or (self.e_skip and oob is None and self._e_sim_left() <= 0.0):
            out = None
            for step in steps:
                out = step(out)
            for s_ in packs:  # (a skipped region still packs: the drain reads the records)
                self._e_pack(s_)
            STATS["engine_skipped"] = STATS.get("engine_skipped", 0) + 1
            return out
        self._e_sim_take(self.e_cover.get(key[0], 0.0))
        mesh, eng = self.mesh, self.eng
        st = stamps(mesh) if history_gather.TRACE is not None else None
        log = []
        t_load = time.perf_counter()
        mesh.load_sub_device_manager(self.split.mgr)
        # GE.1 (DS41-440; GATHER_ENGINE_STALL=compute, its only value since CU.1): a host write / read / event inside
        # the region (ENGRAM_ASYNC's worker uploads a later engram layer's rows at any time) waits for the compute
        # sub-device only, not for the engine's walk (by default it waits for every sub-device: the whole queue then
        # waited 5-8 ms for the walk's ready work)
        mesh.set_sub_device_stall_group([ttnn.SubDeviceId(0)])
        gather_engine._host("load", t_load)
        held = False
        try:
            if st is not None:
                log.append(("key", str(key), None))  # (diagnostic: the region's key, tests)
                log.append(("start", None, st("compute")))
            profiler.signpost("history_gather")
            gen = eng.region(self.e_ready, oob, look=self.e_look, dyn=dyn)
            back = key[0] in self.e_backoff
            out = None
            with nonmm_on_mm_grid():
                if back:
                    eng.signal(gather_engine.ST_BACKOFF, gen)
                for step in steps:
                    profiler.signpost(section)
                    out = step(out)
            state = dict(join=hold, gen=gen, back=back, packs=packs, st=st, log=log, key=key)
            if hold is not None:
                self.e_open = state
                held = True
                STATS["engine_held"] = STATS.get("engine_held", 0) + 1
                return out
            self._e_end(state)
            return out
        finally:
            if not held:
                self._e_clear()

    def _e_join(self, op: dict, key, steps: list, section: str):
        """GR.1: region ``key``'s steps in the held region ``op`` (no launch, no sub-device switch), then its end."""
        self.e_open = None
        eng = self.eng
        try:
            self._e_sim_take(self.e_cover.get(key[0], 0.0))
            back = key[0] in self.e_backoff
            out = None
            with nonmm_on_mm_grid():
                if back != op["back"]:  # (the boundary's control word: only where the back-off state changes)
                    _as_sends(lambda: eng.signal(gather_engine.ST_BACKOFF if back else gather_engine.ST_RUN, op["gen"]))
                for step in steps:
                    profiler.signpost(section)
                    out = step(out)
            op["back"], op["key"] = back, (op["key"], key)
            if op["log"]:
                op["log"][0] = ("key", str(op["key"]), None)
            STATS["engine_joined"] = STATS.get("engine_joined", 0) + 1
            self._e_end(op)
            return out
        finally:
            self._e_clear()

    def _e_end(self, op: dict) -> None:
        """A region's end on the compute side: the back-off lifted, its trailing packs, the STOP word (the caller
        clears the sub-device manager)."""
        eng, st, log, gen = self.eng, op["st"], op["log"], op["gen"]
        with nonmm_on_mm_grid():
            if st is not None and op["packs"]:
                log.append(("end_own", None, st("compute")))  # (diagnostic: the region's own steps, packs after)
            if op["back"]:
                _as_sends(lambda: eng.signal(gather_engine.ST_RUN, gen))
            for s_ in op["packs"]:
                self._e_pack(s_)
            if st is not None:
                log.append(("end_compute", None, st("compute")))
            _as_sends(lambda: eng.signal(gather_engine.ST_STOP, gen))
        if st is not None:
            log.append(("end_gather", -1, st("gather")))
            LOG.append(log)

    def _e_clear(self) -> None:
        t_clear = time.perf_counter()
        self.mesh.clear_loaded_sub_device_manager()  # (joins both sub-devices)
        gather_engine._host("clear", t_clear)
        STATS["regions"] += 1

    def _e_close_held(self) -> None:
        """GR.1: a held region whose follower did not come (another engine call came first): its end now."""
        op = getattr(self, "e_open", None)
        if op is None:
            return
        self.e_open = None
        STATS["engine_held_closed"] = STATS.get("engine_held_closed", 0) + 1
        try:
            self._e_end(op)
        finally:
            self._e_clear()

    def _e_tails(self, s: int, i: int, steps: list):
        """At source s's layer (after its compressor's writes): every segment's tails packed, then sent whole by the
        region's launch (out of band) beside ``steps``, then the rest of the walk."""
        g = self.groups.get(s)
        if g is None or s != i or s in self.e_tsent or self._e_hdone(s):
            return self._e_region(("tails", i), steps, "indexer")
        self._e_pack(s)  # (its markers: the tails start where the history ends)
        plan = history_gather.owned_tails_prepare(g, self.chunk, self._locs(g, ("tail",)))
        got = [(int(h), int(lr)) for ckv, loc, h, lr, st in plan[2]]
        assert got == self.e_tents[s], ("GE.1: the tails the table holds", got, self.e_tents[s])
        out = self._e_region(("tails", i), steps, "indexer", oob=self.e_tail[s])
        self._e_tails_sent(s, plan)
        return out

    def _e_tails_sent(self, s: int, plan) -> None:
        group, buf, ents = plan
        for ckv, loc, h, lr, st in ents:
            buf.own[id(ckv)] = ("ready", st, ckv.version, lr)
            history_gather.STATS["tail"] += 1
        buf.owner = None
        self.e_tsent.add(s)

    def _e_hdone(self, s: int) -> bool:
        """Source s's history deadline (GZ.1: "h", or GE.1's "all") is drained."""
        return any(t in self.e_drained for t, d in enumerate(self.e_dl) if d[1] == s and d[0] != "k")

    def drain_for(self, s: int, kind: str = "h") -> None:
        """Source s's deadline ``kind`` (GZ.1, GATHER_ENGINE_ORDER=consumer: "k" before its indexer score, "h" before
        its sparse_sdpa; source: one deadline a source, at the first of them): every deadline up to it drained, in
        table order (each history deadline: its pack if no region ran it, its tails' slot if a tails region sent
        them, then one drain launch; a keys deadline: one drain launch)."""
        if self.eng is None or s not in self.e_slot:
            return
        self._e_close_held()  # (GR.1: a drain never runs inside a held region)
        want = None
        for t, (kd, s2, _, _) in enumerate(self.e_dl):
            if s2 == s and (kd == kind or kd == "all" or (kind == "h" and kd == "k" and want is None)):
                want = t
        if want is None:
            return
        st = stamps(self.mesh) if history_gather.TRACE is not None else None
        for t in range(want + 1):
            if t in self.e_drained:
                continue
            kd, s2, upto, mask = self.e_dl[t]
            if kd != "k":
                self._e_pack(s2)
                if s2 in self.e_tsent:
                    mask |= 1 << self.e_tslot[s2]
                # (else: no tails region ran; the reader's gather sends the tails itself, _owned_complete)
            a = st("compute") if st is not None else None
            _as_sends(lambda: self.eng.drain(upto, mask, None))
            if st is not None:
                DRAIN_LOG.append((s2, a, st("compute")))
                DRAIN_KINDS.append(kd)
            self.e_drained.add(t)
            STATS["flushed"] += 1

    def before_keys(self, s: int) -> None:
        """Before source s's owned key finish (tt/owned_keys.Keys.finish, its first reader of the keys): GE.1's drain
        of the deadline (the engine's key pieces of s are in its table; GZ.1 consumer order: the keys' deadline only,
        the history's at sparse_sdpa); a no-op off the engine (GH.1's plan sends the rest at finish)."""
        if self.eng is not None:
            self.drain_for(s, "k")

    def score(self, i: int, steps: list, then=None):
        """GZ.1 (GATHER_ENGINE_SCORE=on): layer i's packed indexer score (the ring scorer on keys already gathered,
        11 x 10, no fabric) as an engine region, after its keys' drain; else the steps alone. GR.1: ``then`` = the key
        of the region that follows back to back (``_e_region(hold=)``; GATHER_ENGINE_MERGE=on only)."""
        if self.eng is not None and self.e_score:
            return self._e_region(("score", i), steps, "indexer", hold=then if self.merge_on() else None)
        out = None
        for step in steps:
            out = step(out)
        return out

    def close(self) -> None:
        if self.eng is not None:
            self._e_close_held()
        if self.eng is not None:  # (every slot drained: the arrival counters back at 0 for the next chunk)
            for s in sorted(self.e_slot):
                self.drain_for(s, "h")
        self.items = []
        if self.long:
            self.lplan, self.unplaced, self.pack_at = defaultdict(list), [], defaultdict(list)
