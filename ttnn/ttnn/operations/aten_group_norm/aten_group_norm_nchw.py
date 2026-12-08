# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""aten_group_norm, NCHW path (Refinement 3): torch's own contiguous (N, C, *) TILE tensor, rank >= 4, tile-aligned.

One `ttnn.generic_op` program, its plan, CBs, kernels and runtime arguments. Why a program of its own and not the
engine's (aten_group_norm_engine.py): in TILE layout an NCHW channel is P = prod(spatial[:-2]) * H/32 * W/32 WHOLE
tiles and a group a contiguous run of Tg = C/G * P tiles of the flat tile order, so the statistics are full-tile
sums and the affine is a per-channel SCALAR. The engine's kernels are built around the channels-last layout (a
channel is a tile column: per-column row broadcasts, group-spread matrices, groups straddling tile columns); none of
that applies, and threading a second layout through its three kernels would fork every phase anyway.

Blocking model (op_design.md, *NCHW path*):
- Work split: the flat tile range [0, T) of x is cut into contiguous runs, one per core, balanced to within one
  tile (the first `T % cores` cores take one more), row-major over the device grid (split_work_to_cores'
  row_wise order). A run may cut groups: the cores holding one group are a contiguous run of cores.
- Combine (one per group): every core sums sum(d), sum(d*d) over its tiles of the group, d = x - pivot, in fp32
  (SFPU, DEST); the group's first core (its root) gathers the other cores' partials, solves (e = sum d / L,
  var = sum d^2 / L - e^2, rstd = 1 / sqrt(var + eps), mean = pivot + e) and sends (e, rstd) back. The pivot is
  the mean of the group's first face row of 16 elements, rounded to x's step (bfloat16): every core of the group
  reads those 32 bytes and gets the same bits, so no pivot hand-over is needed.
- Normalize: y = (x - pivot) * a + c, a = rstd * w[c], c = b[c] - e * a, on the SFPU in fp32 (a, c formed once per
  tile), rounded once by the packer.
- Residency: a core's run stays in L1 when it fits (`resident`): x crosses DRAM once. The L1 budget is the L1 free at
  call time (L1_BUDGET_BYTES None, Refinement 6; ~1.375 MiB on an empty Blackhole core). Otherwise (`streamed`) the
  run's first `prefix_tiles` tiles (as many as the L1 budget holds beside the ring) stay resident and the rest
  streams through a ring twice: pass 1 statistics, pass 2 normalize. Pass 2 re-reads only the tail, and the
  prefix is normalized while the tail is read (DRAM traffic 1R + 1W + (run - prefix) R; `RESIDENT_PREFIX` off:
  2R + 1W).
- mean / rstd: each root sends its groups' float32 (mean, rstd) to core 0, whose reader (idle by then, Perf 1)
  assembles the (N, G) TILE tensors (zero padding) and writes them whole while the writer stores.
- Reads (Perf 1): each x tile on its own NoC transaction id, handed to compute as soon as it lands; the pivots and the
  [w, b] table are computed behind the first batch; compute reads [p, e, rstd] from the reader's own group records.
- NoCs (Refinement 6, Perf 1): each core's read NoC and write NoC follow its grid position (_core_nocs): odd grid
  columns read on NoC1, the others on NoC0; the top WRITE_NOC1_TOP_ROWS grid rows write on NoC1, every other core on
  the NoC its reads do not use. The resident phases are read-only then write-only; reads are DRAM-bound (zero-sum
  across cores), writes are starved by NoC merges, not by DRAM (Perf 1, changelog).

Every knob below is a module constant read only by `_plan`; everything downstream derives from the plan.
"""

from __future__ import annotations

import math
import struct
from pathlib import Path

import ttnn

from . import aten_group_norm_engine as _engine

KERNEL_DIR = Path(__file__).parent / "kernels"
TILE = 32
TILE_ELEMS = TILE * TILE
FACE_ROW_ELEMS = 16

# ---------------------------------------------------------------------------------------------------------------
# Knobs (single source; the plan derives every extent from them)
# ---------------------------------------------------------------------------------------------------------------
LOAD_BATCH_TILES = 8  # x tiles read per batch (each on its own transaction id 1..batch: at most 14)
STORE_BATCH_TILES = 8  # output tiles written per writer barrier
OUTPUT_DEPTH_BATCHES = 2  # cb_out depth in store batches (writes of one batch overlap the next batch's compute)
STREAM_RING_BATCHES = 8  # cb_x_ring depth in load batches when a core's run does not stay resident
RESIDENT_PREFIX = True  # streamed: keep the run's first tiles resident in the L1 the ring leaves (pass 2 skips them)
MIN_TILES_PER_CORE = 4  # fewest x tiles a core takes: a smaller shape uses fewer cores (the combine is a fixed cost)
PIVOT_ELEMS = FACE_ROW_ELEMS  # elements of a group's first face row its pivot is the mean of
# Refinement 5: a float32 x is unpacked straight to DEST (cb_x, cb_x_ring: every consumer is a CopyTile into the SFPU
# passes), so no element loses its low 13 mantissa bits in SrcA (tf32). Off: through SrcA, tf32-grade.
FP32_X_TO_DEST = True
# Per-core L1 the NCHW plan's CBs may take. Refinement 6: None = the L1 free at call time (below the lowest L1
# allocation) less L1_FREE_MARGIN_BYTES, quantised (~1.38 MiB on an empty Blackhole core, against the engine's 1 MiB):
# (1, 256, 512, 512) bfloat16 then stays resident and (1, 128, 1024, 1024) keeps a larger prefix. An int caps it.
L1_BUDGET_BYTES = None
# The NoC a core reads x on and the NoC it writes out on, by its logical grid position (_core_nocs).
# Reads (Refinement 6): odd grid columns on NoC1, the others on NoC0 — one NoC alone serves its cores unevenly (reads
# arrive row by row); measured fastest of every-reader-on-NoC0 / odd rows / odd columns / checkerboard, and in Perf 1
# no other read map beat it: the read phase is DRAM-bound at ~500 GB/s, so its per-core spread is zero-sum.
# Writes (Perf 1): the top WRITE_NOC1_TOP_ROWS grid rows on NoC1, every other core on the NoC its reads do not use
# (0 = Refinement 6's map). The write phase is NOT DRAM-bound: ~500 GB/s while >= 45 cores write, then a ~150-200 GB/s
# tail of starved writers — the NoC0 writers of the top rows, whose southbound traffic merges into the DRAM columns
# behind every core below them. On NoC1 they finish with the rest: focus write phase 57.8 -> 47.7 us, whole op
# 104.6 -> 96.2 us; 1 / 3 / 4 rows measured slower than 2 (perf_experiments/noc_phase_assignment).
# A core whose read NoC equals its write NoC runs both data-movement kernels in dynamic NoC mode: two RISCs never
# share a dedicated NoC (same command-buffer ids and hardware counters); dynamic mode gives each its own.
WRITE_NOC1_TOP_ROWS = 2
# Refinement 6: the NoC(s) the output tiles are written on by the writer RISC: "fixed" (the core's write NoC), "spread"
# (alternate tiles on both NoCs), "bank" (per tile by the side of the chip its DRAM bank is on: the NoC whose route to
# the bank is the short one). "spread" and "bank" run the data-movement kernels in dynamic NoC mode; a tensor not in
# DRAM takes "spread" for "bank". Measured slower than "fixed" (parked). The reads' twin of this knob is gone (Perf 1):
# the reader waits on per-tile transaction ids, which count one NoC.
WRITE_NOC_POLICY = "fixed"
_NOC_POLICY_IDS = {"fixed": 0, "spread": 1, "bank": 2}
# Perf ablation only (wrong output by design; never set outside a profiling run): bit 0 skips the x tile reads,
# bit 1 the output tile writes, bit 3 the compute payload (moments copy / SFPU / collapse; the normalize chains through
# CKL_ELTWISE_CHAIN_SKIP_COMPUTE); every CB / barrier / semaphore step stays.
ABLATE = 0

# DRAM / L1 NoC alignment of the small reads (face rows of x, weight, bias): one aligned 64-byte run each.
NOC_ROW_READ_BYTES = 64
SLOT_BYTES = 16  # one gathered / scattered record: 4 float32 words, the NoC's L1 write alignment

# CB indices
CB_X = 0  # x tiles resident for both passes: the core's whole run (resident) or its first prefix_tiles (streamed)
CB_OUT = 1  # normalized tiles, compute -> writer
CB_PARTIALS = 2  # compute -> reader: per group segment, two float32 tiles whose element [0][0] is sum(d), sum(d*d)
CB_PIVOTS = 3  # reader -> compute: one float32 pivot per group segment
CB_COEFS = 4  # reader -> compute: per channel segment [w, b] (float32 bits), pushed behind the first x batch
CB_STAGE = 5  # reader scratch: face rows of x (pivots), weight and bias
CB_SEGS = 6  # reader -> compute: per group segment [pivot, e, rstd, mean], pushed once the combine is done
CB_GATHER = 7  # root scratch: the contributors' partials, one 16-byte slot per rank
CB_RESULT = 8  # contributor scratch: (e, rstd) from the root
CB_STATS_INBOX = 9  # core 0: (mean, rstd) of every group, one 16-byte slot per group (written by the roots)
CB_STATS_TILES = 10  # core 0's writer: the mean and rstd tiles before they are written
CB_X_RING = 11  # streamed: the run's tiles past the prefix, through a ring (pass 1, then pass 2)
X_CBS = (CB_X, CB_X_RING)  # x's tiles; read only by CopyTile (unpacked straight to DEST for float32)
NUM_CB_SLOTS = 64  # length of the per-CB unpack-to-dest table

SEM_GATHER = 0  # root: contributor partials arrived
SEM_RESULT = 1  # contributor: the root's (e, rstd) arrived
SEM_STATS = 2  # core 0: groups whose (mean, rstd) arrived

COEF_WORDS = 2  # words per channel segment in cb_coefs: [w, b]
SEG_WORDS = 4  # words per group segment in cb_segs


def _round_up(value, multiple):
    return -(-value // multiple) * multiple


def _float_bits(value):
    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


def _geometry(shape, num_groups):
    n_samples, channels = int(shape[0]), int(shape[1])
    spatial = [int(d) for d in shape[2:]]
    h, w = spatial[-2], spatial[-1]
    depth = math.prod(spatial[:-2])
    h_tiles, w_tiles = -(-h // TILE), -(-w // TILE)
    plane_tiles = depth * h_tiles * w_tiles  # P: tiles of one channel
    group_channels = channels // num_groups
    return dict(
        n_samples=n_samples,
        channels=channels,
        num_groups=num_groups,
        plane_tiles=plane_tiles,
        group_channels=group_channels,
        group_tiles=group_channels * plane_tiles,  # Tg
        total_tiles=n_samples * channels * plane_tiles,  # T
        group_elems=group_channels * depth * h * w,  # L: the LOGICAL element count (tile padding excluded)
        # Refinement 4: the (H, W) plane's tile grid and the valid rows / columns of its last tile row / column
        # (32 when aligned). A tile's padding never enters a statistic and comes out zero.
        h_tiles=h_tiles,
        w_tiles=w_tiles,
        last_rows=h - TILE * (h_tiles - 1),
        last_cols=w - TILE * (w_tiles - 1),
    )


def _work_split(total_tiles, num_cores):
    """(start, count) per core: contiguous runs of the flat tile range, the first total % cores one tile longer."""
    base, extra = divmod(total_tiles, num_cores)
    runs, start = [], 0
    for i in range(num_cores):
        count = base + (1 if i < extra else 0)
        runs.append((start, count))
        start += count
    return runs


def _wb_row_reads(start, count, plane_tiles, channels):
    """Face-row reads of weight / bias a core issues: one per change of (channel // 16) along its channel run."""
    ch_first, ch_last = start // plane_tiles, (start + count - 1) // plane_tiles
    reads, last = 0, None
    for ch in range(ch_first, ch_last + 1):
        row = (ch % channels) // FACE_ROW_ELEMS
        if row != last:
            reads += 1
            last = row
    return reads


def _plan(shape, dtype, num_groups, grid, has_weight, has_bias, write_stats, l1_budget_bytes):
    if not 1 <= LOAD_BATCH_TILES <= 14:
        raise ValueError(
            f"aten_group_norm: LOAD_BATCH_TILES {LOAD_BATCH_TILES} outside 1..14 (one transaction id each)"
        )
    geo = _geometry(shape, num_groups)
    tg, pt, total = geo["group_tiles"], geo["plane_tiles"], geo["total_tiles"]
    gx, gy = int(grid.x), int(grid.y)
    num_cores = max(1, min(gx * gy, total // MIN_TILES_PER_CORE))
    runs = _work_split(total, num_cores)
    starts = [s for s, _ in runs]
    coords = [(i % gx, i // gx) for i in range(num_cores)]  # row-major over the grid

    def core_of_tile(t):
        lo, hi = 0, num_cores - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if starts[mid] <= t:
                lo = mid
            else:
                hi = mid - 1
        return lo

    cores = []
    for i, (s, n) in enumerate(runs):
        e = s + n
        g_first, g_last = s // tg, (e - 1) // tg
        rank, root = 0, i
        if s % tg:
            root = core_of_tile(g_first * tg)
            rank = i - root
        # The last group this core roots (its first tile is in the run) and the later cores it spills onto.
        remote = []
        g_root_last = g_last if g_last * tg >= s else None
        if g_root_last is not None and (g_root_last + 1) * tg > e:
            last_core = core_of_tile((g_root_last + 1) * tg - 1)
            remote = list(range(i + 1, last_core + 1))
        cores.append(
            dict(
                core=coords[i],
                start=s,
                count=n,
                rank=rank,
                root=coords[root],
                remote=[coords[j] for j in remote],
                group_segments=g_last - g_first + 1,
                channel_segments=(e - 1) // pt - s // pt + 1,
                wb_reads=_wb_row_reads(s, n, pt, geo["channels"]) if (has_weight or has_bias) else 0,
            )
        )

    tile_bytes = ttnn.tile_size(dtype)
    fp32_tile = ttnn.tile_size(ttnn.float32)
    max_tiles = max(c["count"] for c in cores)
    max_k = max(c["group_segments"] for c in cores)
    max_j = max(c["channel_segments"] for c in cores)
    max_wb = max(c["wb_reads"] for c in cores)
    max_remote = max(len(c["remote"]) for c in cores)
    n_groups_total = geo["n_samples"] * num_groups
    stat_tiles = -(-geo["n_samples"] // TILE) * -(-num_groups // TILE)

    def inventory(resident, prefix_tiles):
        # Streamed: compute emits every segment's partials before the reader (busy pushing x) takes any.
        partial_segments = 2 if resident else max_k
        inv = [
            # (cb, pages, page bytes, dtype)
            (CB_X, max(1, prefix_tiles), tile_bytes, dtype),
            (CB_OUT, OUTPUT_DEPTH_BATCHES * STORE_BATCH_TILES, tile_bytes, dtype),
            (CB_PARTIALS, 2 * partial_segments, fp32_tile, ttnn.float32),
            (CB_PIVOTS, 1, _round_up(4 * max_k, NOC_ROW_READ_BYTES), ttnn.float32),
            (CB_COEFS, 1, _round_up(4 * COEF_WORDS * max_j, NOC_ROW_READ_BYTES), ttnn.float32),
            (CB_STAGE, 1, NOC_ROW_READ_BYTES * (max_k + 2 * max_wb), ttnn.float32),
            (CB_SEGS, 1, _round_up(4 * SEG_WORDS * max_k, NOC_ROW_READ_BYTES), ttnn.float32),
            (CB_GATHER, 1, _round_up(SLOT_BYTES * max(1, max_remote), NOC_ROW_READ_BYTES), ttnn.float32),
            (CB_RESULT, 1, NOC_ROW_READ_BYTES, ttnn.float32),
        ]
        if not resident:
            inv.append((CB_X_RING, STREAM_RING_BATCHES * LOAD_BATCH_TILES, tile_bytes, dtype))
        if write_stats:
            inv += [
                (CB_STATS_INBOX, 1, _round_up(SLOT_BYTES * n_groups_total, NOC_ROW_READ_BYTES), ttnn.float32),
                (CB_STATS_TILES, 2 * stat_tiles, tile_bytes, dtype),
            ]
        return inv

    def l1_of(inv):
        return sum(p * b for _, p, b, _ in inv)

    resident, prefix_tiles = True, max_tiles
    inv = inventory(True, prefix_tiles)
    if l1_of(inv) > l1_budget_bytes:
        resident = False
        spare = l1_budget_bytes - l1_of(inventory(False, 0)) + tile_bytes  # the 1-page placeholder of CB_X
        prefix_tiles = max(0, min(max_tiles - 1, spare // tile_bytes)) if RESIDENT_PREFIX else 0
        inv = inventory(False, prefix_tiles)
    l1_bytes = l1_of(inv)
    if l1_bytes > l1_budget_bytes:
        raise ValueError(f"aten_group_norm: the NCHW plan needs {l1_bytes} B of L1 per core (budget {l1_budget_bytes})")
    return dict(
        geo,
        regime="resident" if resident else "streamed",
        prefix_tiles=prefix_tiles,
        cores=cores,
        num_cores=num_cores,
        max_tiles=max_tiles,
        max_group_segments=max_k,
        max_channel_segments=max_j,
        max_wb_reads=max_wb,
        max_remote=max_remote,
        stat_tiles=stat_tiles,
        cb_inventory=inv,
        l1_bytes_per_core=l1_bytes,
        tile_bytes=tile_bytes,
    )


def _free_budget(device):
    """The L1 the CBs may take now: below the lowest L1 allocation, less the margin, quantised (one program per
    quantum, not per byte; the engine's rule)."""
    free = _engine._l1_free_bytes(device)
    quantum = _engine.L1_BUDGET_QUANTUM
    return max(0, free - _engine.L1_FREE_MARGIN_BYTES) // quantum * quantum


def _budget(device):
    """The budget a call plans with: L1_BUDGET_BYTES, or (None) the free L1."""
    return _free_budget(device) if L1_BUDGET_BYTES is None else L1_BUDGET_BYTES


def plan_nchw(x, num_groups, *, has_weight=False, has_bias=False, write_stats=False, l1_budget_bytes=None):
    """The plan a call would run (tests may assert its regime and split)."""
    device = x.device()
    return _plan(
        tuple(int(d) for d in x.shape),
        x.dtype,
        int(num_groups),
        device.compute_with_storage_grid_size(),
        has_weight,
        has_bias,
        write_stats,
        _budget(device) if l1_budget_bytes is None else l1_budget_bytes,
    )


def _core_nocs(core):
    """(read NoC, write NoC) of the core at logical (x, y): see WRITE_NOC1_TOP_ROWS."""
    x, y = core
    read_noc = x % 2
    write_noc = 1 if y < WRITE_NOC1_TOP_ROWS else 1 - read_noc
    return read_noc, write_noc


_BANK_SIDES = {}


def _dram_bank_sides(device):
    """(per DRAM bank: is it on the chip's east side, first logical grid column east of the east banks) from the
    device's optimal worker per bank (the core next to the bank's NoC endpoint: x 0 for the west column, the last
    column before the east banks for the others); ([], inf) when the device has no such query."""
    key = device.id()
    if key not in _BANK_SIDES:
        try:
            workers = device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_1)
            xs = [int(w.x) for w in workers]
            west = min(xs)
            _BANK_SIDES[key] = ([x != west for x in xs], max(xs) + 1)
        except Exception:  # noqa: BLE001  no such query: the "bank" policy falls back to "spread"
            _BANK_SIDES[key] = ([], 1 << 30)
    return _BANK_SIDES[key]


_ABLATE_BANKS = {}


def _ablate_bank(device, core):
    """Perf ablation only (ABLATE bit 2): a DRAM bank per core, each bank the ~1/8 of the grid nearest its NoC1
    worker (greedy, balanced)."""
    if not ABLATE & 4:
        return 0
    key = device.id()
    if key not in _ABLATE_BANKS:
        grid = device.compute_with_storage_grid_size()
        workers = device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_1)
        anchors = [(int(w.x), int(w.y)) for w in workers]
        free = {(x, y) for x in range(int(grid.x)) for y in range(int(grid.y))}
        bank_of = {}
        while free:
            for b, (ax, ay) in enumerate(anchors):
                if not free:
                    break
                best = min(free, key=lambda c: (abs(c[0] - ax) + abs(c[1] - ay), c))
                bank_of[best] = b
                free.remove(best)
        _ABLATE_BANKS[key] = bank_of
    return _ABLATE_BANKS[key][tuple(core)]


def _core_range_set(cores):
    ranges = []
    for x, y in sorted(cores, key=lambda c: (c[1], c[0])):
        if ranges and ranges[-1][2] == y and ranges[-1][1] + 1 == x:
            ranges[-1][1] = x
        else:
            ranges.append([x, x, y])
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x0, y), ttnn.CoreCoord(x1, y)) for x0, x1, y in ranges])


READER_COMMON = ("x", "weight", "bias", "mean", "rstd")
WRITER_COMMON = ("out",)


def _create_program_descriptor(x, out, weight, bias, stats, *, plan, epsilon, cfg):
    device = x.device()
    mean, rstd = stats if stats is not None else (None, None)
    all_cores = _core_range_set([c["core"] for c in plan["cores"]])
    write_stats = stats is not None
    elem_bytes = 4 if x.dtype == ttnn.float32 else 2

    cbs = [
        ttnn.CBDescriptor(
            total_size=pages * page_bytes,
            core_ranges=all_cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cb, data_format=dt, page_size=page_bytes)],
        )
        for cb, pages, page_bytes, dt in plan["cb_inventory"]
    ]

    # The writer's NoC policy (WRITE_NOC_POLICY); "bank" needs a DRAM tensor and the device's bank sides.
    dram_sides, east_from = _dram_bank_sides(device)

    def policy(name, tensor):
        pid = _NOC_POLICY_IDS[name]
        if pid == 2 and (not dram_sides or tensor.memory_config().buffer_type != ttnn.BufferType.DRAM):
            pid = 1
        return pid

    write_policy = policy(WRITE_NOC_POLICY, out)
    named = [
        ("cb_x", CB_X),
        ("cb_out", CB_OUT),
        ("cb_partials", CB_PARTIALS),
        ("cb_pivots", CB_PIVOTS),
        ("cb_coefs", CB_COEFS),
        ("cb_stage", CB_STAGE),
        ("cb_segs", CB_SEGS),
        ("cb_gather", CB_GATHER),
        ("cb_result", CB_RESULT),
        ("cb_stats_inbox", CB_STATS_INBOX),
        ("cb_stats_tiles", CB_STATS_TILES),
        ("cb_x_ring", CB_X_RING),
        ("sem_gather", SEM_GATHER),
        ("sem_result", SEM_RESULT),
        ("sem_stats", SEM_STATS),
        ("plane_tiles", plan["plane_tiles"]),
        ("group_tiles", plan["group_tiles"]),
        ("channels", plan["channels"]),
        ("num_groups", plan["num_groups"]),
        ("n_samples", plan["n_samples"]),
        ("group_elems", plan["group_elems"]),
        ("prefix_tiles", plan["prefix_tiles"]),
        ("has_weight", 1 if weight is not None else 0),
        ("has_bias", 1 if bias is not None else 0),
        ("write_stats", 1 if write_stats else 0),
        ("eps_bits", _float_bits(epsilon)),
        ("elem_bytes", elem_bytes),
        ("load_batch_tiles", LOAD_BATCH_TILES),
        ("store_batch_tiles", STORE_BATCH_TILES),
        # the pivot is the mean of the group's first face row: its valid elements only (W may be < 16)
        ("pivot_elems", min(PIVOT_ELEMS, plan["last_cols"] if plan["w_tiles"] == 1 else PIVOT_ELEMS)),
        ("h_tiles", plan["h_tiles"]),
        ("w_tiles", plan["w_tiles"]),
        ("last_rows", plan["last_rows"]),
        ("last_cols", plan["last_cols"]),
        ("row_read_bytes", NOC_ROW_READ_BYTES),
        ("slot_bytes", SLOT_BYTES),
        ("coef_words", COEF_WORDS),
        ("seg_words", SEG_WORDS),
        ("max_group_segments", plan["max_group_segments"]),
        ("stat_tiles", plan["stat_tiles"]),
        ("write_noc_policy", write_policy),
        ("out_banks", max(1, len(dram_sides))),
        ("ablate", ABLATE),
    ]
    policy_dynamic = bool(write_policy)  # "spread" / "bank": both NoCs from one RISC

    reader_ct = []
    for t in (x, weight, bias, mean, rstd):
        reader_ct.extend(
            (ttnn.TensorAccessorArgs(t) if t is not None else ttnn.TensorAccessorArgs()).get_compile_time_args()
        )
    writer_ct = []
    writer_ct.extend(ttnn.TensorAccessorArgs(out).get_compile_time_args())

    stats_core = device.worker_core_from_logical_core(ttnn.CoreCoord(*plan["cores"][0]["core"]))
    # One reader and one writer kernel per (read NoC, write NoC) pair (_core_nocs): the same sources on disjoint core
    # sets.
    noc_sets = {}
    for c in plan["cores"]:
        noc_sets.setdefault(_core_nocs(c["core"]), []).append(c["core"])
    reader_rt = {swap: ttnn.RuntimeArgs() for swap in noc_sets}
    writer_rt = {swap: ttnn.RuntimeArgs() for swap in noc_sets}
    compute_rt = ttnn.RuntimeArgs()
    for c in plan["cores"]:
        x0, y0 = c["core"]
        swap = _core_nocs(c["core"])
        root = device.worker_core_from_logical_core(ttnn.CoreCoord(*c["root"]))
        args = [c["start"], c["count"], c["rank"], root.x, root.y, stats_core.x, stats_core.y, len(c["remote"])]
        core_east = c["core"][0] >= east_from
        for rx, ry in c["remote"]:
            noc = device.worker_core_from_logical_core(ttnn.CoreCoord(rx, ry))
            args += [noc.x, noc.y]
        reader_rt[swap][x0][y0] = args
        writer_rt[swap][x0][y0] = [
            c["start"],
            c["count"],
            _ablate_bank(device, c["core"]),
            # WRITE_NOC_POLICY "bank": a bank on the core's own side over NoC1, across over NoC0
            sum(1 << b for b, east in enumerate(dram_sides) if east == core_east),
        ]
        compute_rt[x0][y0] = [c["start"], c["count"]]

    compute_config = ttnn.ComputeConfigDescriptor(
        math_fidelity=cfg.math_fidelity,
        math_approx_mode=cfg.math_approx_mode,
        fp32_dest_acc_en=cfg.fp32_dest_acc_en,
        dst_full_sync_en=cfg.dst_full_sync_en,
    )
    if x.dtype == ttnn.float32 and FP32_X_TO_DEST and cfg.fp32_dest_acc_en:
        unpack_to_dest_mode = [ttnn.UnpackToDestMode.Default] * NUM_CB_SLOTS
        for cb in X_CBS:
            unpack_to_dest_mode[cb] = ttnn.UnpackToDestMode.UnpackToDestFp32
        compute_config.unpack_to_dest_mode = unpack_to_dest_mode
    kernels = []
    nocs = (ttnn.NOC.NOC_0, ttnn.NOC.NOC_1)
    for swap, cores in noc_sets.items():
        read_noc, write_noc = swap
        noc_mode = (
            ttnn.NOC_MODE.DM_DYNAMIC_NOC if policy_dynamic or read_noc == write_noc else ttnn.NOC_MODE.DM_DEDICATED_NOC
        )
        reader_cfg = ttnn.DataMovementConfigDescriptor(
            processor=ttnn.DataMovementProcessor.RISCV_1,
            noc=nocs[read_noc],
            noc_mode=noc_mode,
        )
        writer_cfg = ttnn.DataMovementConfigDescriptor(
            processor=ttnn.DataMovementProcessor.RISCV_0,
            noc=nocs[write_noc],
            noc_mode=noc_mode,
        )
        ranges = _core_range_set(cores)
        kernels += [
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "nchw_group_norm_reader.cpp"),
                core_ranges=ranges,
                compile_time_args=reader_ct,
                named_compile_time_args=named,
                runtime_args=reader_rt[swap],
                common_runtime_args=[0] * len(READER_COMMON),
                config=reader_cfg,
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "nchw_group_norm_writer.cpp"),
                core_ranges=ranges,
                compile_time_args=writer_ct,
                named_compile_time_args=named,
                runtime_args=writer_rt[swap],
                common_runtime_args=[0] * len(WRITER_COMMON),
                config=writer_cfg,
            ),
        ]
    kernels.append(
        ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "nchw_group_norm_compute.cpp"),
            core_ranges=all_cores,
            compile_time_args=[],
            named_compile_time_args=named,
            defines=[("CKL_ELTWISE_CHAIN_SKIP_COMPUTE", "1")] if ABLATE & 8 else [],
            runtime_args=compute_rt,
            config=compute_config,
        )
    )
    descriptor = ttnn.ProgramDescriptor(
        kernels=kernels,
        semaphores=[
            ttnn.SemaphoreDescriptor(id=sem, core_ranges=all_cores, initial_value=0)
            for sem in (SEM_GATHER, SEM_RESULT, SEM_STATS)
        ],
        cbs=cbs,
    )
    return {"descriptor": descriptor, "plan": plan}


def _patch(cached, x, out, weight, bias, stats):
    mean, rstd = stats if stats is not None else (None, None)
    descriptor = cached["descriptor"]
    reader_common = [
        x.buffer_address(),
        weight.buffer_address() if weight is not None else 0,
        bias.buffer_address() if bias is not None else 0,
        mean.buffer_address() if mean is not None else 0,
        rstd.buffer_address() if rstd is not None else 0,
    ]
    writer_common = [out.buffer_address()]
    # kernels: [reader, writer] per NoC assignment, then compute
    for i in range(0, len(descriptor.kernels) - 1, 2):
        descriptor.kernels[i].common_runtime_args = reader_common
        descriptor.kernels[i + 1].common_runtime_args = writer_common
    return descriptor


_PROGRAMS = {}
_PLANS = {}


def _key(x, weight, bias, stats, num_groups, epsilon, output_memory_config, cfg):
    device = x.device()
    grid = device.compute_with_storage_grid_size()
    return (
        device.id(),
        (int(grid.x), int(grid.y)),
        tuple(int(d) for d in x.shape),
        str(x.dtype),
        str(x.memory_config()),
        None if weight is None else str(weight.memory_config()),
        None if bias is None else str(bias.memory_config()),
        None if stats is None else tuple(str(t.memory_config()) for t in stats),
        int(num_groups),
        struct.pack("<f", float(epsilon)),
        str(output_memory_config),
        str(cfg.math_fidelity),
        bool(cfg.math_approx_mode),
        bool(cfg.fp32_dest_acc_en),
        _knobs(),
    )


def _knobs():
    """Every module knob a plan or a program depends on (part of both cache keys: a knob turned between calls in
    one process gets its own plan and program)."""
    return (
        LOAD_BATCH_TILES,
        STORE_BATCH_TILES,
        OUTPUT_DEPTH_BATCHES,
        STREAM_RING_BATCHES,
        RESIDENT_PREFIX,
        MIN_TILES_PER_CORE,
        PIVOT_ELEMS,
        FP32_X_TO_DEST,
        WRITE_NOC1_TOP_ROWS,
        WRITE_NOC_POLICY,
        ABLATE,
    )


def nchw_group_norm(x, weight, bias, num_groups, epsilon, *, stats_outputs, output_memory_config, cfg):
    """The NCHW program: one generic_op. Returns out; `stats_outputs` (mean, rstd) are written when given."""
    device = x.device()
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([int(d) for d in x.shape]), x.dtype, ttnn.TILE_LAYOUT, device, output_memory_config
    )

    def program(budget):
        # Plans per budget (cheap); programs per plan outcome, so budgets that give the same plan (every budget a
        # resident run fits) share one compiled program.
        key = _key(x, weight, bias, stats_outputs, num_groups, epsilon, output_memory_config, cfg)
        plan = _PLANS.get((key, budget))
        if plan is None:
            plan = _plan(
                tuple(int(d) for d in x.shape),
                x.dtype,
                int(num_groups),
                device.compute_with_storage_grid_size(),
                weight is not None,
                bias is not None,
                stats_outputs is not None,
                budget,
            )
            _PLANS[(key, budget)] = plan
        program_key = (key, plan["regime"], plan["prefix_tiles"])
        cached = _PROGRAMS.get(program_key)
        if cached is None:
            cached = _create_program_descriptor(
                x, out, weight, bias, stats_outputs, plan=plan, epsilon=float(epsilon), cfg=cfg
            )
            _PROGRAMS[program_key] = cached
        return cached

    cached = program(_budget(device))
    # The CBs must not reach an L1 buffer allocated now (an L1 x or output): then the plan for the L1 that is free,
    # as the engine does (one program per budget quantum).
    if cached["plan"]["l1_bytes_per_core"] > _engine._l1_free_bytes(device):
        cached = program(_free_budget(device))
    descriptor = _patch(cached, x, out, weight, bias, stats_outputs)
    io = [x]
    if weight is not None:
        io.append(weight)
    if bias is not None:
        io.append(bias)
    io.append(out)
    if stats_outputs is not None:
        io.extend(stats_outputs)
    ttnn.generic_op(io, descriptor)
    return out
