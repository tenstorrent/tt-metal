# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""skew_placement — the op's ProgramDescriptor with the CORE SET as the only variable.

Everything except the core set is the op's own code: plan_work / core_segments / range_group / walk_ct_args / the
kernels / the CBs / the RT args come from ttnn/ttnn/operations/aten_typecast (imported, not copied). BANK_AFFINITY's
greedy permutation runs over whichever set the variant picks (affinity_on() = pd.affinity_cores with the set as an
argument; on the row-major set it is asserted identical to the op's).

Variants (each a function (n, gx, gy) -> list of logical (x, y) cores; the CoreRangeSet is built from the list):
  baseline        the op: the first n cores in row-major order (ttnn.num_cores_to_corerangeset(n, grid, True)).
  east            go-order placement: whole logical COLUMNS from the grid's east edge westward, the last column
                  partial from row 0 (<= 2 CoreRanges, like the baseline). Derivation: the dispatcher's go multicast
                  reaches the cores along NoC1 (westward, northward) from the dispatch column, which sits east of the
                  compute grid (Blackhole's default dispatch axis is the last column), so a core's REAL start grows with
                  its westward distance from the grid's east edge (measured, results/skew_map.json "real": 0 ns at
                  the east edge -> ~96 ns at the west edge on rows 0-1, ~65 ns more on rows 2.. for the NoC1 y wrap).
  profiler_early  METRIC-GAMING DEMONSTRATION (never a candidate): the column window whose profiler-APPARENT start is
                  earliest (results/skew_map.json "apparent", a table measured on this chip). Its apparent starts are
                  early because those cores' wall clocks are ~300 ns BEHIND the edge columns' (theta map), not because
                  they start earlier; it shows how much of a DEVICE KERNEL DURATION "win" a placement can fake.
  rect            ONE CoreRange: the widest w x h = n rectangle at the grid origin (the row-major set when n has no
                  such factorization). Mechanism: the dispatcher multicasts the launch message once per CoreRange of
                  the kernel group (tt_metal/impl/program/dispatch.cpp, LaunchMessageGenerator), and on an idle device
                  the second range's cores get it ~450-550 ns after the first; their firmware setup (~430 ns) then ends
                  after the go has arrived, so they start 150-300 ns late. One range -> every core is go-gated.
  rect_east       rect anchored at the grid's east edge (go multicast arrives there first).
  rect_pad        rect for a core count with no w x h factorization: pad the count to the smallest rectangle m >= n
                  that keeps the largest assignment at tiles_per_core, and split the tiles BALANCED (base / base + 1)
                  over the m cores (contiguous-page regime only; the grouped multi-block regime keeps the op's split).
  rows_pad        the op's own full-width row-major footprint without its partial row: the core count rounded up to
                  whole rows (64 -> 66 = 11 x 6, 86 -> 88, 96 -> 99), balanced split, same largest assignment; rect
                  when rounding up would leave a core without a tile (42 tiles -> 44 cores).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import ttnn
import ttnn.operations.aten_typecast.aten_typecast_program_descriptor as pd

HERE = Path(__file__).parent
SKEW_MAP = HERE / "results" / "skew_map.json"


# ---- core-set variants ---------------------------------------------------------------------------------------------
def cores_baseline(n, gx, gy):
    return [(x, y) for y in range(gy) for x in range(gx)][:n]


def cores_east(n, gx, gy):
    full, rem = divmod(n, gy)
    cols = list(range(gx - 1, gx - 1 - full, -1))
    out = [(x, y) for y in range(gy) for x in sorted(cols)]
    out += [(gx - 1 - full, y) for y in range(rem)]
    return out


def _window(n, gx, gy, key):
    """The window of w = ceil(n / gy) adjacent logical columns minimizing key's max over the window (whole columns,
    the last one partial from row 0)."""
    m = json.loads(SKEW_MAP.read_text())[key]
    w = -(-n // gy)
    best = None
    for x0 in range(gx - w + 1):
        cols = list(range(x0, x0 + w))
        # the partial column is the one (left or right edge) whose max is larger
        for part in (cols[0], cols[-1]):
            full_cols = [c for c in cols if c != part]
            rem = n - gy * len(full_cols)
            cs = [(x, y) for y in range(gy) for x in full_cols] + [(part, y) for y in range(rem)]
            score = max(m[f"{x},{y}"] for x, y in cs)
            if best is None or score < best[0]:
                best = (score, cs)
    return best[1]


def cores_profiler_early(n, gx, gy):
    return _window(n, gx, gy, "apparent")


def _rect_shape(n, gx, gy):
    """The widest w x h = n rectangle that fits the grid (w <= gx, h <= gy), or None."""
    for w in range(min(n, gx), 0, -1):
        if n % w == 0 and n // w <= gy:
            return w, n // w
    return None


def cores_rect(n, gx, gy, east=False):
    shape = _rect_shape(n, gx, gy)
    if shape is None:  # inexpressible as one rectangle: the op's row-major set
        return cores_baseline(n, gx, gy)
    w, h = shape
    x0 = gx - w if east else 0
    return [(x, y) for y in range(h) for x in range(x0, x0 + w)]


def cores_rect_east(n, gx, gy):
    return cores_rect(n, gx, gy, east=True)


def padded_rect_count(num_tiles, tiles_per_core, n, gx, gy):
    """rect_pad: the smallest core count m >= n that is one w x h rectangle of the grid and keeps the largest
    assignment at tiles_per_core (ceil(num_tiles / m) == tiles_per_core), else None."""
    for m in range(n, gx * gy + 1):
        if _rect_shape(m, gx, gy) is not None and -(-num_tiles // m) == tiles_per_core and m <= num_tiles:
            return m
    return None


def full_rows_count(num_tiles, tiles_per_core, n, gx, gy):
    """rows_pad: n rounded up to whole grid rows (the op's full-width row-major footprint without its partial row),
    if that keeps the largest assignment at tiles_per_core and every core gets a tile, else None."""
    m = -(-n // gx) * gx
    if m <= gx * gy and m <= num_tiles and -(-num_tiles // m) == tiles_per_core:
        return m
    return None


def balanced_segments(num_tiles, tiles_per_core, m, nb):
    """core_segments' contiguous-page split (group = nb) over m cores with BALANCED lengths (base or base + 1 tiles;
    the op's split is tiles_per_core everywhere but the last core). Same walk words and bank stagger."""
    base, rem = divmod(num_tiles, m)
    out, q0 = [], 0
    for k in range(m):
        n = base + (1 if k < rem else 0)
        off = pd.walk_offset(k, tiles_per_core, n, nb)
        segs = ((q0 + off, n - off, (q0 + off) % nb), (q0, off, q0 % nb))
        per_bank = tuple(n // nb + (1 if (o - q0) % nb < n % nb else 0) for o in range(nb))
        out.append(((*segs[0], *segs[1]), per_bank))
        q0 += n
    assert q0 == num_tiles
    return tuple(out)


VARIANTS = {
    "baseline": cores_baseline,
    "east": cores_east,
    "profiler_early": cores_profiler_early,
    "rect": cores_rect,
    "rect_east": cores_rect_east,
    "rect_pad": cores_rect,  # + the padded core count / balanced split in create_program_descriptor
    "rows_pad": cores_rect,  # whole rows (padded count, balanced split), else rect
}


def core_range_set(cores):
    """Merge a core list into CoreRanges: per column runs of consecutive rows, then columns with identical runs."""
    by_x = {}
    for x, y in cores:
        by_x.setdefault(x, []).append(y)
    runs = []  # (x, y0, y1)
    for x, ys in sorted(by_x.items()):
        ys = sorted(ys)
        s = ys[0]
        for a, b in zip(ys, ys[1:] + [None]):
            if b != a + 1:
                runs.append((x, s, a))
                s = b
    rects = []  # merge horizontally adjacent identical runs
    for x, y0, y1 in runs:
        if rects and rects[-1][2] == x - 1 and rects[-1][1] == y0 and rects[-1][3] == y1:
            rects[-1][2] = x
        else:
            rects.append([x, y0, x, y1])
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(a, b), ttnn.CoreCoord(c, d)) for a, b, c, d in rects])


def num_ranges(cores, gx, gy, variant):
    if variant == "baseline":
        return len(ttnn.num_cores_to_corerangeset(len(cores), ttnn.CoreCoord(gx, gy), True).ranges())
    return len(core_range_set(cores).ranges())


# ---- BANK_AFFINITY over an arbitrary set (pd.affinity_cores with the set as an argument) ---------------------------
def affinity_on(
    range_banks, set_cores, grid_x, grid_y, read_anchors, write_anchors, read_bytes, write_bytes, affinity, rows
):
    num_cores = len(range_banks)
    all_cores = list(set_cores)
    if not affinity or len(read_anchors) <= 1:
        return tuple(all_cores)

    def bank_cost(x, y, b):
        (rx, ry), (wx, wy) = read_anchors[b], write_anchors[b]
        if not rows:
            return (x - rx) % grid_x
        read_hops = (x - rx) % grid_x + (y - ry) % grid_y
        write_hops = (x - wx) % grid_x + (y - wy) % grid_y
        return read_bytes * read_hops + write_bytes * write_hops

    nb = len(read_anchors)
    core_bank_cost = {c: [bank_cost(c[0], c[1], b) for b in range(nb)] for c in all_cores}
    range_cost = [
        {c: sum(n * w for n, w in zip(pages_per_bank, costs)) for c, costs in core_bank_cost.items()}
        for pages_per_bank in range_banks
    ]
    order = sorted(range(num_cores), key=lambda k: min(range_cost[k].values()) - max(range_cost[k].values()))
    free = set(all_cores)
    placed = [None] * num_cores
    for k in order:
        core = min(free, key=lambda c: (range_cost[k][c], c[1], c[0]))
        free.remove(core)
        placed[k] = core
    return tuple(placed)


# ---- the op's descriptor, core set parameterized -------------------------------------------------------------------
def create_program_descriptor(x, out, recipe, variant="baseline"):
    in_page = x.buffer_page_size()
    out_page = out.buffer_page_size()
    num_tiles = x.buffer_num_pages()
    device = x.device()
    grid = device.compute_with_storage_grid_size()
    plan = pd.plan_work(num_tiles, grid.x * grid.y)
    tiles_per_core = plan["tiles_per_core"]
    num_cores = plan["num_cores"]
    block_tiles = plan["block_tiles"]
    cb_depth_blocks = plan["cb_depth_blocks"]
    read_depth = plan["read_depth"]

    anchors = device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0)
    num_dram_banks = len(anchors)
    group = pd.range_group(
        pd.RANGE_ORDER,
        tuple(a.x for a in anchors),
        num_tiles,
        tiles_per_core,
        x.memory_config().buffer_type == ttnn.BufferType.DRAM,
    )
    segments = pd.core_segments(num_tiles, tiles_per_core, num_cores, num_dram_banks, group)
    variant_cores = VARIANTS[variant]
    if variant in ("rect_pad", "rows_pad"):
        m = None
        if group == num_dram_banks:  # balanced split implemented for the contiguous-page regime only
            if variant == "rows_pad":
                m = full_rows_count(num_tiles, tiles_per_core, num_cores, grid.x, grid.y)
            elif _rect_shape(num_cores, grid.x, grid.y) is None:
                m = padded_rect_count(num_tiles, tiles_per_core, num_cores, grid.x, grid.y)
        if m is not None and m != num_cores:  # pad to a rectangle; else the variant is rect
            num_cores = m
            segments = balanced_segments(num_tiles, tiles_per_core, m, num_dram_banks)
            if variant == "rows_pad":
                variant_cores = cores_baseline  # m is whole rows: the row-major set is one rectangle
    rows = pd.AFFINITY_ROWS and group < num_dram_banks
    write_anchors = device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_1) if rows else anchors
    aff_args = (
        tuple(pages_per_bank for _, pages_per_bank in segments),
        grid.x,
        grid.y,
        tuple((a.x, a.y) for a in anchors),
        tuple((a.x, a.y) for a in write_anchors),
        in_page,
        out_page,
        pd.BANK_AFFINITY and tiles_per_core >= pd.BANK_AFFINITY_MIN_TILES,
        rows,
    )
    set_cores = variant_cores(num_cores, grid.x, grid.y)
    assert len(set(set_cores)) == num_cores
    if variant == "baseline":
        placed = pd.affinity_cores(*aff_args)  # the op itself
        mine = affinity_on(aff_args[0], set_cores, *aff_args[1:])
        assert tuple(placed) == tuple(mine), "affinity_on diverges from pd.affinity_cores on the row-major set"
        core_set = ttnn.num_cores_to_corerangeset(num_cores, grid, True)
    else:
        placed = affinity_on(aff_args[0], set_cores, *aff_args[1:])
        core_set = core_range_set(set_cores)
    assert core_set.num_cores() == num_cores
    cores = [ttnn.CoreCoord(cx, cy) for cx, cy in placed]

    cb_pages = cb_depth_blocks * block_tiles
    cb_in = ttnn.CBDescriptor(
        total_size=cb_pages * in_page,
        core_ranges=core_set,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=pd.CB_INPUT_TILES, data_format=x.dtype, page_size=in_page)
        ],
    )
    cb_out = ttnn.CBDescriptor(
        total_size=cb_pages * out_page,
        core_ranges=core_set,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=pd.CB_OUTPUT_TILES, data_format=out.dtype, page_size=out_page)
        ],
    )
    reader_rt, writer_rt, compute_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    x_addr, out_addr = x.buffer_address(), out.buffer_address()
    for core, (walk, _) in zip(cores, segments):
        core_tiles = walk[1] + walk[4]
        nblk = -(-core_tiles // block_tiles)
        reader_rt[core.x][core.y] = [x_addr, nblk, block_tiles, cb_depth_blocks, read_depth, *walk]
        writer_rt[core.x][core.y] = [out_addr, nblk, block_tiles, *walk]
        compute_rt[core.x][core.y] = [nblk, block_tiles]

    reader_ct = [pd.CB_INPUT_TILES, in_page] + list(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    reader = ttnn.KernelDescriptor(
        kernel_source=str(pd.KERNEL_DIR / "aten_typecast_reader.cpp"),
        core_ranges=core_set,
        compile_time_args=reader_ct,
        named_compile_time_args=pd.walk_ct_args(num_dram_banks, group),
        runtime_args=reader_rt,
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer_ct = [pd.CB_OUTPUT_TILES, out_page] + list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    writer = ttnn.KernelDescriptor(
        kernel_source=str(pd.KERNEL_DIR / "aten_typecast_writer.cpp"),
        core_ranges=core_set,
        compile_time_args=writer_ct,
        named_compile_time_args=pd.walk_ct_args(num_dram_banks, group),
        runtime_args=writer_rt,
        config=ttnn.WriterConfigDescriptor(),
    )
    cc = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, dst_full_sync_en=False
    )
    if x.dtype in (ttnn.float32, ttnn.int32):
        modes = [ttnn.UnpackToDestMode.Default] * pd.NUM_CIRCULAR_BUFFERS
        modes[pd.CB_INPUT_TILES] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc.unpack_to_dest_mode = modes
    compute = ttnn.KernelDescriptor(
        kernel_source=str(pd.KERNEL_DIR / "aten_typecast_compute.cpp"),
        core_ranges=core_set,
        compile_time_args=[pd.CB_INPUT_TILES, pd.CB_OUTPUT_TILES, recipe],
        named_compile_time_args=pd._recipe_named_ct_args(),
        runtime_args=compute_rt,
        config=cc,
    )
    desc = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=[cb_in, cb_out])
    info = {
        "num_cores": num_cores,
        "tiles_per_core": tiles_per_core,
        "set": set_cores,
        "placed": list(placed),
        "ranges": len(core_set.ranges()),
    }
    return desc, info


def run(tx, src, dst, variant):
    from eval.golden_tests.aten_typecast.helpers import HOLDER

    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(tx.shape)), HOLDER[dst], ttnn.TILE_LAYOUT, tx.device(), ttnn.DRAM_MEMORY_CONFIG
    )
    desc, info = create_program_descriptor(tx, out, pd.select_recipe(src, dst), variant)
    return ttnn.generic_op([tx, out], desc), info


def real_start_map():
    """{(x, y): real start in cycles after the chip's earliest core} from results/skew_map.json (probe)."""
    m = json.loads(SKEW_MAP.read_text())
    return (
        {tuple(map(int, k.split(","))): v for k, v in m["real"].items()},
        {tuple(map(int, k.split(","))): v for k, v in m["theta"].items()},
        m["mhz"],
    )
