# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""write_stream bake-off: the op's own ProgramDescriptor (aten_typecast_program_descriptor.create_program_descriptor,
imported, not copied) with ONLY the write stream varied:

  writer kernel   kernels/ws_writer.cpp (the op's writer with defines; all off = the op's writer)
  write NoC       per-page NoC choice (WS_XNOC + a per-core bank mask appended to the writer's runtime args)
  placement       which range runs on which core of the op's row-major set (op_pd.affinity_cores swapped for the
                  descriptor build only); the core SET, the ranges, the CBs and every other kernel stay the op's.

Variant "base" is the op's descriptor untouched (the honest baseline).

Levers: (a) placement / range cut: "grp" (DRAM-column range order from 2 tiles per core: op_pd.range_group without
its tiles_per_core > group gate), "rows" / "rev" / "pw" (affinity cost variants); (b) write NoC: "xnoc" (every
cross-DRAM-column page on NoC0), "xe" (east cores' cross pages only), "xnoc_all" (every page on NoC0); (c) write
pipelining: "noflush" (flush only a reused slot), "tridlag" (per-block write trids, pop lagged one block).
Recommended (BH p150b, chip 5, 3 alternated runs): "grp" — host-only. (64, 4096) f32 -> f32 5893 -> 5094 ns (-13.6%),
bf16 -> f32 4831 -> 4084 (-15.5%), every other cell flat; the writer kernel levers are flat, the NoC0 levers lose to
it and are not additive with it.

Geometry (BH, NoC0 physical coordinates): DRAM columns at x = 0 (banks of the west column) and x = 9; the torus is
17 wide. NoC0 runs east then south, NoC1 north then west. A write from core column cx to DRAM column bx runs
(cx - bx) % 17 columns west on NoC1 and (bx - cx) % 17 columns east on NoC0.
"""

from __future__ import annotations

import contextlib
import json
from pathlib import Path

import ttnn

from ttnn.operations.aten_typecast import aten_typecast_program_descriptor as op_pd
from ttnn.operations.aten_typecast.aten_typecast import HOLDER

HERE = Path(__file__).parent
KDIR = HERE / "kernels"
WRITER = str(KDIR / "ws_writer.cpp")
# Logical -> device-log (NoC0 physical) coordinates on chip 5, measured by the sibling skew_placement probe
# (read-only); verified against every measured op's device log by the test.
PHYSMAP = HERE.parent / "skew_placement" / "results" / "physmap.json"
SKEW_MAP = HERE.parent / "skew_placement" / "results" / "skew_map.json"
NOC_W = 17  # BH NoC torus width
DRAM_COLS = (0, 9)  # BH physical x of the DRAM columns


def physmap():
    m = json.loads(PHYSMAP.read_text())
    return m["phys_x_by_logical_x"], m["phys_y_by_logical_y"]


# ---- placement variants (drop-in replacements for op_pd.affinity_cores) ---------------------------------------------
def _greedy(range_banks, all_cores, cost):
    """op_pd.affinity_cores' greedy, generalized to any cost(core, b): strongest preference first, cheapest free core."""
    n = len(range_banks)
    nb = len(range_banks[0])
    cb = {c: [cost(c, b) for b in range(nb)] for c in all_cores}
    rc = [{c: sum(k * w for k, w in zip(ppb, cs)) for c, cs in cb.items()} for ppb in range_banks]
    order = sorted(range(n), key=lambda k: min(rc[k].values()) - max(rc[k].values()))
    free = set(all_cores)
    placed = [None] * n
    for k in order:
        core = min(free, key=lambda c: (rc[k][c], c[1], c[0]))
        free.remove(core)
        placed[k] = core
    return tuple(placed)


def make_affinity(mode):
    """An affinity_cores replacement. mode:
    "write_xnoc"  column cost = read (NoC0 east from the bank's column) + write (the shorter of NoC1 west / NoC0
                  east to the bank's column), in physical columns: the placement the per-page NoC choice wants.
    "rows"        the op's own route-length model (rows on: NoC0 read anchors + NoC1 write anchors, byte-weighted)
                  applied to contiguous ranges too (the op uses it only for grouped ranges, and only as a knob).
    """
    px, _ = physmap()

    def bank_col(read_anchors, b):
        # the anchor is the worker nearest bank b's NoC0 port (just east of its DRAM column)
        ax = px[read_anchors[b][0]]
        return max(c for c in DRAM_COLS if c < ax)

    orig = op_pd.affinity_cores

    def fn(range_banks, grid_x, grid_y, read_anchors, write_anchors, read_bytes, write_bytes, affinity, rows):
        num_cores = len(range_banks)
        all_cores = [(x, y) for y in range(grid_y) for x in range(grid_x)][:num_cores]
        if not affinity or len(read_anchors) <= 1:
            return tuple(all_cores)
        if mode == "rev":  # the op's model, greedy ties broken by DEScending range index (the last group first)
            n = len(range_banks)
            placed = orig(
                tuple(reversed(range_banks)),
                grid_x,
                grid_y,
                read_anchors,
                write_anchors,
                read_bytes,
                write_bytes,
                affinity,
                rows,
            )
            return tuple(reversed(placed))
        if mode == "rows":
            return orig(
                range_banks, grid_x, grid_y, read_anchors, _WRITE_ANCHORS[0], read_bytes, write_bytes, affinity, True
            )
        if mode == "write_xnoc":

            def cost(c, b):
                cx, bx = px[c[0]], bank_col(read_anchors, b)
                rd = (cx - bx) % NOC_W
                wr = min((cx - bx) % NOC_W, (bx - cx) % NOC_W)
                return read_bytes * rd + write_bytes * wr

        else:
            raise ValueError(mode)
        return _greedy(range_banks, all_cores, cost)

    return fn


_WRITE_ANCHORS = [None]  # NoC1 anchors, queried once per device (the device caches one NoC's anchors at a time)


def _grouped_from_2(order, anchor_xs, num_tiles, tiles_per_core, dram_input):
    """op_pd.range_group without its tiles_per_core > group gate: a range is cut from the DRAM-column-ordered pages
    from 2 tiles per core on (a contiguous range of 2..4 pages straddles the two DRAM columns at 1/2..3/4 of the
    range starts), so its reads and writes stay on one DRAM column (one range per column boundary excepted)."""
    nb = len(anchor_xs)
    if not dram_input or tiles_per_core < 2:
        return nb
    group = next((i for i in range(1, nb) if anchor_xs[i] != anchor_xs[0]), nb)
    if nb % group or any(anchor_xs[b] != anchor_xs[b - b % group] for b in range(nb)):
        return nb
    base, _ = divmod(num_tiles, nb)
    if tiles_per_core > group * base:
        return nb
    return group


@contextlib.contextmanager
def patches(variant, device):
    """The variant's host-side changes, applied to op_pd for the duration (the descriptor build and core_info)."""
    v = VARIANTS[variant]
    saved = (op_pd.affinity_cores, op_pd.range_group)
    try:
        if v.get("place") == "rows" and _WRITE_ANCHORS[0] is None:
            wa = device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_1)
            _WRITE_ANCHORS[0] = tuple((a.x, a.y) for a in wa)
            device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0)  # re-cache NoC0's
        if v.get("place"):
            op_pd.affinity_cores = make_affinity(v["place"])
        if v.get("split") == "grouped":
            op_pd.range_group = _grouped_from_2
        yield
    finally:
        op_pd.affinity_cores, op_pd.range_group = saved


# ---- variants -------------------------------------------------------------------------------------------------------
# name -> dict(defines=writer defines (None: the op's writer), mask=per-page NoC rule, place=placement mode)
VARIANTS = {
    "base": dict(defines=None),
    "ws_off": dict(defines={}),
    "noflush": dict(defines={"WS_FLUSH": 1}),
    "tridlag": dict(defines={"WS_FLUSH": 2}),
    "xnoc": dict(defines={"WS_XNOC": 1}, mask="shorter"),
    "xnoc_nf": dict(defines={"WS_XNOC": 1, "WS_FLUSH": 1}, mask="shorter"),
    "xnoc_all": dict(defines={"WS_XNOC": 1, "WS_FLUSH": 1}, mask="all"),
    "xe_nf": dict(defines={"WS_XNOC": 1, "WS_FLUSH": 1}, mask="east_cross"),
    "xe": dict(defines={"WS_XNOC": 1}, mask="east_cross"),
    "pw": dict(defines={}, place="write_xnoc"),
    "pw_xnoc_nf": dict(defines={"WS_XNOC": 1, "WS_FLUSH": 1}, mask="shorter", place="write_xnoc"),
    "rows": dict(defines=None, place="rows"),
    "rows_nf": dict(defines={"WS_FLUSH": 1}, place="rows"),
    "grp": dict(defines=None, split="grouped"),
    "grp_nf": dict(defines={"WS_FLUSH": 1}, split="grouped"),
    "grp_rows": dict(defines=None, split="grouped", place="rows"),
    "grp_x": dict(defines={"WS_XNOC": 1}, mask="shorter", split="grouped"),
    "grp_xe": dict(defines={"WS_XNOC": 1}, mask="east_cross", split="grouped"),
    "grp_rev": dict(defines=None, split="grouped", place="rev"),
    "rev": dict(defines=None, place="rev"),
}


def core_info(x: ttnn.Tensor, out: ttnn.Tensor, variant="base"):
    """What the op's descriptor derives, per range k: its logical core and its pages (the PageWalk order)."""
    with patches(variant, x.device()):
        return _core_info(x, out)


def _core_info(x, out):
    device = x.device()
    grid = device.compute_with_storage_grid_size()
    num_tiles = x.buffer_num_pages()
    plan = op_pd.plan_work(num_tiles, grid.x * grid.y)
    anchors = device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0)
    nb = len(anchors)
    dram_in = x.memory_config().buffer_type == ttnn.BufferType.DRAM
    group = op_pd.range_group(
        op_pd.RANGE_ORDER, tuple(a.x for a in anchors), num_tiles, plan["tiles_per_core"], dram_in
    )
    segments = op_pd.core_segments(num_tiles, plan["tiles_per_core"], plan["num_cores"], nb, group)
    rows = op_pd.AFFINITY_ROWS and group < nb
    placed = op_pd.affinity_cores(
        tuple(ppb for _, ppb in segments),
        grid.x,
        grid.y,
        tuple((a.x, a.y) for a in anchors),
        tuple((a.x, a.y) for a in anchors),
        x.buffer_page_size(),
        out.buffer_page_size(),
        op_pd.BANK_AFFINITY and plan["tiles_per_core"] >= op_pd.BANK_AFFINITY_MIN_TILES,
        rows,
    )
    skip = nb - group
    res = []
    for core, (walk, _) in zip(placed, segments):
        pages = []
        for p0, cnt, run in (walk[0:3], walk[3:6]):
            p = p0
            for _ in range(cnt):
                pages.append(p)
                p += 1
                if skip:
                    run += 1
                    if run == group:
                        run = 0
                        p += skip
        res.append({"core": core, "walk": list(walk), "pages": pages})
    return {"plan": plan, "nb": nb, "group": group, "anchors": [(a.x, a.y) for a in anchors], "ranges": res}


def _mask(rule, core, anchors):
    px, _ = physmap()
    cx = px[core[0]]
    m = 0
    for b, (ax, _) in enumerate(anchors):
        bx = max(c for c in DRAM_COLS if c < px[ax])
        shorter = (bx - cx) % NOC_W < (cx - bx) % NOC_W
        if rule == "all" or (rule == "shorter" and shorter) or (rule == "east_cross" and shorter and cx > DRAM_COLS[1]):
            m |= 1 << b
    return m


def descriptor(x: ttnn.Tensor, out: ttnn.Tensor, src: str, dst: str, variant: str) -> ttnn.ProgramDescriptor:
    v = VARIANTS[variant]
    with patches(variant, x.device()):
        desc = op_pd.create_program_descriptor(x, out, op_pd.select_recipe(src, dst))
    info = core_info(x, out, variant)
    if v["defines"] is None:
        return desc
    kernels = list(desc.kernels)
    w = kernels[1]
    for r in info["ranges"]:  # core_info reproduces the descriptor's placement exactly
        assert list(w.runtime_args[r["core"][0]][r["core"][1]])[3:9] == r["walk"], (variant, r)
    assert Path(str(w.kernel_source)).name == "aten_typecast_writer.cpp", w.kernel_source
    w.kernel_source = WRITER
    defines = dict(v["defines"])
    defines["WS_NB"] = info["nb"]
    defines["WS_CB_BLOCKS"] = info["plan"]["cb_depth_blocks"]
    existing = list(w.defines) if w.defines else []
    w.defines = existing + [(n, str(val)) for n, val in defines.items()]
    if defines.get("WS_XNOC"):
        dram_out = out.memory_config().buffer_type == ttnn.BufferType.DRAM
        rt = w.runtime_args
        for r in info["ranges"]:
            cx, cy = r["core"]
            m = _mask(v["mask"], r["core"], info["anchors"]) if dram_out else 0
            rt[cx].append(cy, m)
    kernels[1] = w
    desc.kernels = kernels
    return desc


def prefilled_output(shape, dst: str, device, memory_config=None) -> ttnn.Tensor:
    """The output, prefilled with a sentinel no expected value equals: a page a variant fails to write (or writes
    late) shows up as a mismatch instead of passing on a previous launch's data at a re-used address."""
    import torch

    holder = HOLDER[dst]
    if holder == ttnn.int32:
        fill = torch.full(tuple(shape), -1234567, dtype=torch.int32)
    else:
        fill = torch.full(tuple(shape), -3.0e38, dtype=torch.float32 if holder == ttnn.float32 else torch.bfloat16)
    return ttnn.from_torch(
        fill,
        dtype=holder,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=memory_config if memory_config is not None else ttnn.DRAM_MEMORY_CONFIG,
    )


def run(tx, out, src, dst, variant):
    return ttnn.generic_op([tx, out], descriptor(tx, out, src, dst, variant))
