# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Metal 2.0 program artifacts for argmax: the split of the work, the blocks, the buffers and the program.

One data-movement kernel, `argmax_scan`, with SCAN_THREADS threads on every engaged cluster; no compute
kernel (there is no index-carrying max on Quasar's NEOs). Thread plan (R, C, W) = (SCAN_THREADS, 0, 0):
each thread is the reader, the scanner and the writer of its own contiguous range of units.

Two regimes, chosen by `select_regime()` from the grid and the shape:

    ROWS       a unit is one row; a scanner scans whole rows and writes their indices itself.
    SEGMENTED  a unit is one (row, segment) of `spr` segments per row; where the read binds (plan.deal) a
               cluster's units are dealt at run time among its threads in blocks (a counter in L1,
               fetch-and-add; a short deal keeps one unit a thread, as a scanner-bound call does); every thread
               folds each row it touched into the cluster's shared packs (atomic max of (key, -index)) and
               counts itself in, and the last to count writes the rows the cluster holds whole; a row that
               straddles clusters goes to the finalizer (the cluster holding unit 0, thread 0).

Every knob is defined once below (host constants) or derived once in `derive_blocks()`; the kernel takes
them as compile-time or runtime arguments and sizes its loops from them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"
E = ttnn.experimental

# --- The thread plan and the blocking knobs, each defined once, here -------------------------------------
SCAN_THREADS = 6  # DM threads per cluster: the thread plan (6, 0, 0). User DM harts on Quasar: 6.
IN_DEPTH = 2  # input block slots per thread (effective depth min(IN_DEPTH, blocks per scanner))
OUT_DEPTH = 2  # output index staging slots per thread
MIN_SEGMENT_BYTES = 2048  # smallest row segment SEGMENTED deals to one scanner
# The streamed block: a scanner walks its range in blocks of at most this many bytes, IN_DEPTH in flight, so the
# read of the next block runs under the scan of this one, and the start (the first block's read) and the drain
# (the last block's scan) stay short. A block costs its scanner a fixed CPU path, so a call bound by the scanners'
# CPU wants fewer, larger blocks. On Qwen's decode call (32 rows of the 151,936-wide vocabulary, bound by its
# read) 2,048 B was the fastest of the block sizes tried (1,024 B and up), and IN_DEPTH 3 and 4 were slower at each
# of them; on two such rows on a two-cluster device (bound by the scanners' CPU) 2,048 B was faster than 1,024 B.
STREAM_BLOCK_BYTES = 2048
L1_RESERVE_BYTES = 65536  # kept free of this op's scratchpads
RECORD_BYTES = 16  # one partial record {key, index, tag, blocks}
# SEGMENTED dealing: a long deal (4 big blocks a thread or more) ends with TAIL_SMALL small blocks of
# block_cols / SMALL_DIV, so no thread is left holding a big block when its siblings are done. The pair is the
# fastest of a sweep (SMALL_DIV 2 to 8, TAIL_SMALL 12 to 48) on Qwen's decode call, 32 x 151936. Dealing is taken
# where the read binds (plan_call).
SMALL_DIV = 4
TAIL_SMALL = 24
# Which side binds a call, its DRAM read or its busiest scanner: a call that reads at least this many bytes of
# input for every element its busiest scanner scans is bound by its read (read_bound). An empirical threshold.
# The model's calls sit far from it on both sides: Qwen's decode call, 32 x 151936 on the full grid, reads 384
# bytes an element of its busiest scanner; two such rows on a two-cluster device read 24.
READ_HIDES_SCAN_BYTES = 229
# A DM hart reads and writes L1 through a write-back cache of 64-B lines (internal/tt-2xx/quasar/cache.h,
# overlay_addresses.h L2_CACHE_LINE_SIZE). Every slot one thread writes with the CPU is spaced and aligned
# to a line, so a flush never writes back bytes another thread owns; each scratchpad is padded by one line
# and its base aligned up in the kernel. Python has no query for it.
DM_CACHE_LINE_BYTES = 64
USER_TRIDS = 8  # NoC user transaction ids 0..7 on Quasar (noc.h: DFB_TXN_ID_BASE = 8)

ROWS, SEGMENTED = "ROWS", "SEGMENTED"

# Transaction ids: reads 0..IN_DEPTH-1, output writes next OUT_DEPTH, records the last.
READ_TRID_BASE = 0
WRITE_TRID_BASE = READ_TRID_BASE + IN_DEPTH
RECORD_TRID = WRITE_TRID_BASE + OUT_DEPTH
assert RECORD_TRID < USER_TRIDS, "IN_DEPTH + OUT_DEPTH + 1 user transaction ids must fit 0..7"
assert 1 <= SCAN_THREADS <= 6, "a DM KernelSpec takes at most 6 threads on Quasar"


def line_bytes():
    """The spacing of every per-thread CPU-written slot and the alignment pad of each scratchpad: one DM cache
    line, never below the L1 alignment. The single source for the host sizes and the kernel's CT arg."""
    return max(ttnn.get_l1_alignment(), DM_CACHE_LINE_BYTES)


def _align_up(x, a):
    return (x + a - 1) // a * a


def _align_down(x, a):
    return x // a * a


@dataclass(frozen=True)
class Regime:
    name: str  # ROWS or SEGMENTED
    spr: int  # segments per row (1 for ROWS)
    seg_cols: int  # columns per segment (tensor_w for ROWS); the last segment may be shorter
    num_units: int  # U


def select_regime(tensor_rows, tensor_w, elem_bytes, num_clusters, scan_threads=SCAN_THREADS):
    """ROWS, or SEGMENTED when ROWS would leave more than half of the scanners idle: when
    spr = min(S_total // rows, row bytes // MIN_SEGMENT_BYTES) >= 2, that is two segments of at least
    MIN_SEGMENT_BYTES a row and a scanner thread a segment (U <= S_total)."""
    s_total = num_clusters * scan_threads
    spr = min(s_total // tensor_rows, (tensor_w * elem_bytes) // MIN_SEGMENT_BYTES)
    if spr >= 2:
        seg_cols = math.ceil(tensor_w / spr)
        spr = math.ceil(tensor_w / seg_cols)  # every segment non-empty
        assert spr >= 2 and (spr - 1) * seg_cols < tensor_w
        return Regime(SEGMENTED, spr, seg_cols, tensor_rows * spr)
    return Regime(ROWS, 1, tensor_w, tensor_rows)


def _grid(device, sub_core_grids):
    """The clusters the program may run on: `sub_core_grids` if given, else the device's whole grid."""
    if sub_core_grids is not None:
        return sub_core_grids
    g = device.compute_with_storage_grid_size()
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])


def split_units(grid, num_units, scan_threads=SCAN_THREADS):
    """Contiguous unit ranges to clusters (split_work_to_cores, row-wise), then contiguously to threads.

    Returns (engaged core set, [core in dealing order], {core: (start, count)}, {core: [start per thread]},
    {core: [count per thread]}).
    """
    _, all_cores, group_1, group_2, per_core_1, per_core_2 = ttnn.split_work_to_cores(grid, num_units, row_wise=True)
    cores, ranges, start = [], {}, 0
    for group, per_core in ((group_1, per_core_1), (group_2, per_core_2)):
        if per_core == 0:
            continue
        for core in ttnn.corerange_to_cores(group, None, True):
            cores.append(core)
            ranges[core] = (start, per_core)
            start += per_core
    assert start == num_units
    t_start, t_count = {}, {}
    for core in cores:
        c_start, c_count = ranges[core]
        base, extra = divmod(c_count, scan_threads)
        counts = [base + (1 if t < extra else 0) for t in range(scan_threads)]
        starts = [c_start + t * base + min(t, extra) for t in range(scan_threads)]
        t_start[core], t_count[core] = starts, counts
    return all_cores, cores, ranges, t_start, t_count


@dataclass(frozen=True)
class Blocks:
    block_bytes: int  # one input block slot
    block_cols: int  # elements per row piece in a block
    block_rows: int  # row pieces per block (1 when a piece spans several blocks)
    row_pitch: int  # bytes between row pieces in a slot
    in_depth: int  # effective input depth
    max_blocks: int  # most blocks any scanner walks
    out_stage_rows: int  # indices one staging slot holds
    stage_bytes: int  # one staging slot
    partials_bytes: int  # landing zone + send slots (without the alignment pad)
    send_base: int  # offset of the send slots in sp_partials
    send_stride: int  # bytes between two threads' send slots
    line_bytes: int  # slot spacing and per-scratchpad alignment pad (line_bytes())


def derive_blocks(
    regime,
    tensor_rows,
    elem_bytes,
    num_clusters,
    max_units_per_scanner,
    scan_threads=SCAN_THREADS,
    block_bytes_cap=None,
):
    """The streamed block: block_bytes = min(need, cap, STREAM_BLOCK_BYTES), where `need` holds a scanner's whole
    range and `cap` is what the L1 budget leaves a slot.

    `block_bytes_cap` (tests only) lowers the cap, so a scanner walks several blocks.
    """
    l1_align = ttnn.get_l1_alignment()
    line = line_bytes()
    assert RECORD_BYTES >= l1_align and RECORD_BYTES % l1_align == 0
    s_total = num_clusters * scan_threads
    send_base = _align_up(s_total * RECORD_BYTES, line)  # landing zone: one record per unit, U <= S_total
    # a thread's line: one record per row of its cluster (a SEGMENTED cluster touches at most cluster_rows_max rows)
    send_stride = _align_up(cluster_rows_max(scan_threads) * RECORD_BYTES, line)
    # + the cluster's shared state (SEGMENTED): the packs and the arrival count, the probe tags, the claim counter
    partials_bytes = send_base + scan_threads * send_stride + 3 * line
    budget = ttnn.get_max_worker_l1_unreserved_size() - L1_RESERVE_BYTES
    # per thread: IN_DEPTH block slots + OUT_DEPTH staging slots of at most block_bytes/4 each
    pads = 3 * line  # one alignment pad per scratchpad
    cap = _align_down((budget - partials_bytes - pads) * 4 // scan_threads // (4 * IN_DEPTH + OUT_DEPTH), line)
    if block_bytes_cap is not None:
        cap = min(cap, max(line, _align_down(block_bytes_cap, line)))
    piece_cols = regime.seg_cols
    need = _align_up(max_units_per_scanner * _align_up(piece_cols * elem_bytes, l1_align), line)
    block_bytes = min(need, cap, STREAM_BLOCK_BYTES)  # a slot; slots are line-aligned
    block_cols = min(piece_cols, block_bytes // elem_bytes)
    row_pitch = _align_up(block_cols * elem_bytes, l1_align)
    assert block_cols >= 1 and row_pitch <= block_bytes
    if block_cols == piece_cols:
        block_rows = max(1, min(max_units_per_scanner, block_bytes // row_pitch))
        blocks_per_piece = 1
    else:
        block_rows = 1
        blocks_per_piece = math.ceil(piece_cols / block_cols)
    max_blocks = math.ceil(max_units_per_scanner / block_rows) * blocks_per_piece
    in_depth = max(1, min(IN_DEPTH, max_blocks))
    out_stage_rows = block_rows if regime.name == ROWS else tensor_rows
    stage_bytes = _align_up(out_stage_rows * 4, line)
    total = scan_threads * (in_depth * block_bytes + OUT_DEPTH * stage_bytes) + partials_bytes + pads
    assert total <= budget, f"argmax: L1 footprint {total} B exceeds the budget {budget} B"
    return Blocks(
        block_bytes,
        block_cols,
        block_rows,
        row_pitch,
        in_depth,
        max_blocks,
        out_stage_rows,
        stage_bytes,
        partials_bytes,
        send_base,
        send_stride,
        line,
    )


def cluster_rows_max(scan_threads=SCAN_THREADS):
    """Most rows a SEGMENTED cluster touches: scan_threads contiguous units of spr >= 2 segments a row."""
    return 1 + -(-(scan_threads - 1) // 2)


def deal_table(plan, scan_threads=SCAN_THREADS):
    """SEGMENTED: how the kernel cuts each cluster's span into blocks, `{core: [(row, lo, hi, tail_lo, n_big,
    n_small)]}`, one entry a row the cluster touches: columns [lo, hi) of the row, big blocks of block_cols from lo
    up to tail_lo, then small blocks of block_cols // SMALL_DIV up to hi (the cluster's last row, in a long deal
    only). A long deal (4 big blocks a thread or more) is dealt at run time; a short one keeps thread t on unit
    cl_start + t. The kernel derives the same from its arguments; first_blocks() and the tests read it here."""
    reg, bc = plan.regime, plan.blocks.block_cols
    spr, seg_cols, w, T = reg.spr, reg.seg_cols, plan.tensor_w, scan_threads
    small_cols = max(1, bc // SMALL_DIV)
    out = {}
    for core in plan.cores:
        start, count = plan.t_start[core][0], sum(plan.t_count[core])
        r_first, u_end = start // spr, start + count
        r_last = (u_end - 1) // spr
        rows = []
        for j, r in enumerate(range(r_first, r_last + 1)):
            lo = (start - r_first * spr) * seg_cols if j == 0 else 0
            hi = min((u_end - r_last * spr) * seg_cols, w) if r == r_last else w
            rows.append([r, lo, hi, hi, -(-(hi - lo) // bc), 0])
        if not plan.deal or sum(x[4] for x in rows) < 4 * T:  # not dealt: each thread streams its own unit
            for x in rows:
                x[4] = 0
            for u in range(start, u_end):
                r, c0 = u // spr, (u % spr) * seg_cols
                rows[r - r_first][4] += -(-(min(c0 + seg_cols, w) - c0) // bc)
        else:
            r, lo, hi = rows[-1][:3]
            tail = small_cols * TAIL_SMALL
            tl = lo + ((hi - lo - tail) // bc * bc if hi - lo > tail else 0)
            rows[-1] = [r, lo, hi, tl, -(-(tl - lo) // bc), -(-(hi - tl) // small_cols)]
        out[core] = [tuple(x) for x in rows]
    return out


def first_blocks(plan, scan_threads=SCAN_THREADS):
    """SEGMENTED where the read binds (plan.deal): every thread's first in_depth blocks, `{core: [row, col, n] per
    (thread, slot), flat}` (n = 0: none), the reads a thread issues before it reads any other argument, so the DRAM
    serves from the kernel's first cycles instead of waiting for its set-up. They are the blocks the kernel's deal
    gives the thread, from the same cut (deal_table): in a dealt cluster blocks t, T + t, ... in (row, column) order;
    otherwise the first blocks of the thread's own unit cl_start + t. Every other call gets all zeros and the
    kernel's takes read those blocks themselves: where the scanners bind, the early reads were slower, and no model
    call that runs ROWS is bound by its read."""
    T, d = scan_threads, plan.blocks.in_depth
    if plan.regime.name == ROWS or not plan.deal:
        return {core: [0] * (3 * T * d) for core in plan.cores}
    reg, bc = plan.regime, plan.blocks.block_cols
    small = max(1, bc // SMALL_DIV)
    out = {}
    for core, rows in deal_table(plan, T).items():
        start, count = plan.t_start[core][0], sum(plan.t_count[core])
        dealt = sum(-(-(hi - lo) // bc) for _, lo, hi, *_ in rows) >= 4 * T  # the kernel's `dealt`
        blocks = []  # the cluster's blocks in (row, column) order, as the kernel's take() cuts them
        for r, lo, hi, tl, _, _ in rows:
            blocks += [(r, c, min(bc, tl - c)) for c in range(lo, tl, bc)]
            blocks += [(r, c, min(small, hi - c)) for c in range(tl, hi, small)]
        flat = []
        for t in range(T):
            for s in range(d):
                if dealt:
                    k = s * T + t
                    flat += list(blocks[k]) if k < len(blocks) else [0, 0, 0]
                elif t < count:
                    u = start + t
                    r, c0 = u // reg.spr, (u % reg.spr) * reg.seg_cols
                    c, end = c0 + s * bc, min(c0 + reg.seg_cols, plan.tensor_w)
                    flat += [r, c, min(bc, end - c)] if c < end else [0, 0, 0]
                else:
                    flat += [0, 0, 0]
        out[core] = flat
    return out


def straddle_plan(cores, t_start, t_count, spr):
    """SEGMENTED: {core: (cl_start, cl_count, gslot)} and the number of straddle records the finalizer merges.

    A cluster's leader (thread 0) merges its own units; it sends one record to the finalizer for each row it
    touches but does not hold whole. Slots are numbered in dealing order, so they are sorted by (row, column)."""
    out, g = {}, 0
    for core in cores:
        start, count = t_start[core][0], sum(t_count[core])
        assert all(c <= 1 for c in t_count[core]), "SEGMENTED deals at most one unit a thread"
        assert all(t_start[core][t] == start + t for t in range(count))
        out[core] = (start, count, g)
        for r in range(start // spr, (start + count - 1) // spr + 1):
            g += 0 if (r * spr >= start and (r + 1) * spr <= start + count) else 1
    return out, g


@dataclass(frozen=True)
class CallPlan:
    """Everything the program of one call is built from."""

    tensor_rows: int
    tensor_w: int
    elem_bytes: int
    num_clusters: int  # clusters the program may run on (the grid or sub_core_grids)
    regime: Regime
    core_set: object  # engaged clusters (CoreRangeSet)
    cores: list  # engaged clusters in dealing order
    t_start: dict  # {core: [first unit per thread]}
    t_count: dict  # {core: [units per thread]}
    blocks: Blocks
    out_rows_per_page: int
    deal: bool = False  # SEGMENTED: blocks dealt at run time inside each cluster (read_bound)


def read_bound(read_bytes, busiest_elements) -> bool:
    """Whether a call that reads `read_bytes` is bound by its read rather than by its busiest scanner, which scans
    `busiest_elements` (READ_HIDES_SCAN_BYTES). SEGMENTED deals its blocks at run time only where the read binds
    (plan_call)."""
    return read_bytes >= READ_HIDES_SCAN_BYTES * busiest_elements


def plan_call(input_tensor, out_shape, *, sub_core_grids=None, block_bytes_cap=None):
    """The regime (select_regime), the split of units over clusters and threads, and the blocks of one call. No
    program is built and nothing runs on the device."""
    device = input_tensor.device()
    shape = tuple(input_tensor.shape)
    tensor_w = shape[-1]
    tensor_rows = math.prod(shape[:-1])
    elem_bytes = input_tensor.element_size()
    grid = _grid(device, sub_core_grids)
    num_clusters = grid.num_cores()
    T = SCAN_THREADS

    regime = select_regime(tensor_rows, tensor_w, elem_bytes, num_clusters, T)
    core_set, cores, _, t_start, t_count = split_units(grid, regime.num_units, T)
    max_units = max(max(c) for c in t_count.values())
    blocks = derive_blocks(regime, tensor_rows, elem_bytes, num_clusters, max_units, T, block_bytes_cap)
    assert regime.num_units <= num_clusters * T or regime.name == ROWS
    out_shape = tuple(out_shape)
    out_rows_per_page = out_shape[-1] if len(out_shape) >= 1 else 1
    # Dealing pays where the read binds: a thread the DRAM serves late is then left with work its siblings could
    # take (Qwen's decode call, 32 x 151936, is faster dealt). Where the scanners bind, the static split is already
    # even and a claim a block is pure cost (two such rows on one or two clusters are slower dealt). A SEGMENTED
    # thread holds at most one unit, so its elements are seg_cols.
    deal = regime.name != ROWS and read_bound(tensor_rows * tensor_w * elem_bytes, regime.seg_cols)
    return CallPlan(
        tensor_rows,
        tensor_w,
        elem_bytes,
        num_clusters,
        regime,
        core_set,
        cores,
        t_start,
        t_count,
        blocks,
        out_rows_per_page,
        deal,
    )


def create_program_artifacts(
    input_tensor, output, *, sub_core_grids=None, probe_scanner_ids=False, block_bytes_cap=None
):
    """(ProgramSpec, ProgramRunArgs, tensor indices) of one argmax call along the last dimension.

    probe_scanner_ids  (tests only) ROWS: each index is replaced by the global scanner id
                       g = cluster_ordinal * SCAN_THREADS + thread of the thread that scanned the row.
                       SEGMENTED: each index is replaced by the number of blocks folded into the row (over
                       all of its clusters' threads): the blocks the deal cut it into, each folded once.
    block_bytes_cap    (tests only) an upper bound on block_bytes: streams several blocks
                       per scanner (depth IN_DEPTH) and splits a row piece over column blocks.
    """
    device = input_tensor.device()
    plan = plan_call(input_tensor, tuple(output.shape), sub_core_grids=sub_core_grids, block_bytes_cap=block_bytes_cap)
    tensor_w, tensor_rows, elem_bytes = plan.tensor_w, plan.tensor_rows, plan.elem_bytes
    regime, core_set, cores, t_start, t_count, blocks = (
        plan.regime,
        plan.core_set,
        plan.cores,
        plan.t_start,
        plan.t_count,
        plan.blocks,
    )
    out_rows_per_page = plan.out_rows_per_page
    T = SCAN_THREADS

    segmented = regime.name == SEGMENTED
    small_cols = max(1, blocks.block_cols // SMALL_DIV)
    if segmented:  # level 1 in every cluster; level 2 (the finalizer) only for rows that straddle clusters
        per_core, num_records = straddle_plan(cores, t_start, t_count, regime.spr)
        assert num_records * RECORD_BYTES <= blocks.send_base
        max_rows = max((s + n - 1) // regime.spr - s // regime.spr + 1 for s, n, _ in (per_core[c] for c in cores))
    else:
        per_core, num_records = {c: (0, 0, 0) for c in cores}, 0
        max_rows = 1
    assert max_rows * RECORD_BYTES <= blocks.send_stride, "a thread's line holds one record per row of its cluster"
    finalizer = cores[0]  # holds unit 0; its thread 0 owns unit 0
    fin_noc = device.worker_core_from_logical_core(finalizer)

    kernel = E.KernelSpec(
        unique_id="argmax_scan",
        source=str(KERNEL_DIR / "argmax_scan.cpp"),
        hw_config=E.create_reader_datamovement_config(),
        num_threads=T,
        scratchpad_bindings=[
            E.KernelSpec.ScratchpadBinding(scratchpad_spec_name=n, accessor_name=n)
            for n in ("sp_blocks", "sp_out_stage", "sp_partials")
        ],
        semaphore_bindings=[
            E.KernelSpec.SemaphoreBinding(semaphore_spec_name=n, accessor_name=n)
            for n in ("records_arrived", "local_arrived")
        ],
        tensor_bindings=[
            E.TensorBinding(tensor_parameter_name="input", accessor_name="input"),
            E.TensorBinding(tensor_parameter_name="output", accessor_name="output"),
        ],
        compile_time_args={
            "scan_threads": T,
            "in_depth": blocks.in_depth,
            "out_depth": OUT_DEPTH,
            "read_trid_base": READ_TRID_BASE,
            "write_trid_base": WRITE_TRID_BASE,
            "record_trid": RECORD_TRID,
            "elem_bytes": elem_bytes,
            "segmented": int(regime.name == SEGMENTED),
            "probe_ids": int(bool(probe_scanner_ids)),
            "line_bytes": blocks.line_bytes,
            "record_bytes": RECORD_BYTES,
            "max_rows": max_rows,
        },
        runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(
            runtime_arg_names=["is_finalizer", "cluster_ordinal", "cl_start", "cl_count", "gslot"],
            common_runtime_arg_names=[
                "tensor_w",
                "tensor_rows",
                "spr",
                "seg_cols",
                "block_bytes",
                "block_cols",
                "block_rows",
                "row_pitch",
                "stage_bytes",
                "out_rows_per_page",
                "num_records",
                "finalizer_noc_x",
                "finalizer_noc_y",
                "send_base",
                "send_stride",
                "small_cols",
                "tail_small",
                "deal",
            ],
            runtime_array_args=[
                E.KernelSpec.RuntimeArgSchema.ArrayArgDecl(name="unit_start", size=T),
                E.KernelSpec.RuntimeArgSchema.ArrayArgDecl(name="unit_count", size=T),
                E.KernelSpec.RuntimeArgSchema.ArrayArgDecl(name="first_blocks", size=3 * T * blocks.in_depth),
            ],
        ),
    )
    pad = blocks.line_bytes  # the kernel aligns each base up to a line; derive_blocks counted these pads
    spec = E.ProgramSpec(
        name="argmax",
        kernels=[kernel],
        scratchpads=[
            E.ScratchpadSpec(unique_id="sp_blocks", size_per_node=T * blocks.in_depth * blocks.block_bytes + pad),
            E.ScratchpadSpec(unique_id="sp_out_stage", size_per_node=T * OUT_DEPTH * blocks.stage_bytes + pad),
            E.ScratchpadSpec(unique_id="sp_partials", size_per_node=blocks.partials_bytes + pad),
        ],
        semaphores=[
            E.SemaphoreSpec(unique_id="records_arrived", target_nodes=core_set),
            E.SemaphoreSpec(unique_id="local_arrived", target_nodes=core_set),
        ],
        tensor_parameters=[
            E.TensorParameter(unique_id="input", spec=input_tensor.spec),
            E.TensorParameter(unique_id="output", spec=output.spec),
        ],
        work_units=[E.WorkUnitSpec(name="main", kernels=["argmax_scan"], target_nodes=core_set)],
    )
    run_args = E.ProgramRunArgs(
        kernel_run_args=[
            E.KernelRunArgs(
                kernel="argmax_scan",
                runtime_arg_values={
                    "is_finalizer": {c: int(c == finalizer) for c in cores},
                    "cluster_ordinal": {c: i for i, c in enumerate(cores)},
                    "cl_start": {c: per_core[c][0] for c in cores},
                    "cl_count": {c: per_core[c][1] for c in cores},
                    "gslot": {c: per_core[c][2] for c in cores},
                },
                common_runtime_arg_values={
                    "tensor_w": tensor_w,
                    "tensor_rows": tensor_rows,
                    "spr": regime.spr,
                    "seg_cols": regime.seg_cols,
                    "block_bytes": blocks.block_bytes,
                    "block_cols": blocks.block_cols,
                    "block_rows": blocks.block_rows,
                    "row_pitch": blocks.row_pitch,
                    "stage_bytes": blocks.stage_bytes,
                    "out_rows_per_page": out_rows_per_page,
                    "num_records": num_records,
                    "finalizer_noc_x": fin_noc.x,
                    "finalizer_noc_y": fin_noc.y,
                    "send_base": blocks.send_base,
                    "send_stride": blocks.send_stride,
                    "small_cols": small_cols,
                    "tail_small": TAIL_SMALL,
                    "deal": int(plan.deal),
                },
                runtime_array_arg_values={
                    "unit_start": t_start,
                    "unit_count": t_count,
                    "first_blocks": first_blocks(plan, T),
                },
            )
        ]
    )
    return spec, run_args, {"input": 0, "output": 1}
