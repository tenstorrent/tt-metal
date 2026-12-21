# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""ttnn.bringup.grouped_matmul: a batched matmul with one weight per batch (group), y[g] = x[g] @ w[g], laid out one
grid row per group (deepseek_v41_flash_d_p P.81, ATTN_ROOFLINE: the attention's grouped wo_a, 8 groups x [160, 4096] @
[4096, 1024] a chip).

Why: the stock 2D multicast matmul (fuse_batch=False) splits only M over the grid rows and N over the columns and loops
the groups on every core; at M = 160 (5 row tiles) it runs on 5 x 11 = 55 cores, each core 8 x 3 x 128 tile products,
compute-bound (0.175 ms at HiFi2 vs a ~0.1 ms DRAM floor). Here every core holds ONE group:

    grid      G rows (one a group) x GX columns (GX <= the grid width, <= Nt); core (cx, g): all MT row tiles x the
              PN(cx) column tiles from n0(cx) of group g (column_split: as even as possible)
    in0       x[g] streamed in K blocks of BW tiles: the row's column-0 core reads the [MT x BW] block from DRAM and
              multicasts it along its row (READY / VALID semaphores, double-buffered CB)
    in1       each core reads its own [BW x PN] weight block (no weight tile is read twice: every (g, n) on one core)
    compute   per K block and row tile: fp32 DST accumulates the BW products, the packer adds them to Float32 partials
              in L1 (an fp32 sum over the blocks); at the end one copy + pack to the output dtype
    out       y[g] tiles written by each core (NCRISC, NoC 1)

row_split R > 1 (a group of fewer rows than the grid has, e.g. one group of M = 1280): R grid rows a group, each its own
MT / R row tiles (R divides MT); the column's first row core reads the [BW x PN] weight block and multicasts it
down the column (W_READY / W_VALID semaphores), each row's column-0 core reads and multicasts its own rows of x. Every
output tile is computed by one core with the same K blocks, DST sums and packer additions as at R = 1 (bit-identical);
R = 1 builds the kernels without the GMM_ROWS define, the program before row_split.

On the 8x4 (G 8, MT 5, Kt 128, Nt 32, 11 x 10 grid): 8 x 11 = 88 cores (<= 110, the PSU matmul cap: agent rule 18),
5 x 3 x 128 tile products a core. Always dispatched as a prepared program (ttnn.bringup.prepare_program / run_prepared,
the three addresses patched; OV-23).
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import ttnn

KERNELS = Path(__file__).parent / "kernels"
CB_IN0, CB_IN1, CB_PART, CB_OUT = 0, 1, 2, 16
NUM_CB_SLOTS = 64
L1_BUDGET = 1024 * 1024
_PREPARED_CAP = 64
_PREPARED = OrderedDict()  # key -> (mesh device, PreparedProgram), LRU
_TILE_BYTES = {}


def _tile_bytes(dtype) -> int:
    if dtype not in _TILE_BYTES:
        _TILE_BYTES[dtype] = ttnn.tile_size(dtype)
    return _TILE_BYTES[dtype]


def column_split(nt: int, gx: int) -> list[int]:
    """Output column tiles per grid column, as even as possible (the wider ones first)."""
    base, rem = divmod(nt, gx)
    return [base + (1 if i < rem else 0) for i in range(gx)]


def _grid(device, max_grid=None) -> tuple[int, int]:
    g = device.compute_with_storage_grid_size()
    if max_grid is None:
        return g.x, g.y
    mx, my = (max_grid.x, max_grid.y) if hasattr(max_grid, "x") else tuple(max_grid)
    return max(1, min(g.x, mx)), max(1, min(g.y, my))


def plan(x_shape, w_shape, x_dtype, w_dtype, out_dtype, device, max_grid=None, block_w=None, w_k0=0, row_split=1):
    """(G, MT, KT, NT, GX, pns, BW, mts) of a call, or None when the layout does not apply (more group rows than grid
    rows, a batch shape other than [1, G], dims not tile multiples, nothing fits L1). ``w_k0``: the weight's first w_k0
    rows of each group are skipped (w [1, G, w_k0 + K, N]; a multiple of 32). ``row_split``: grid rows a group (mts: the
    row tiles of each: MT / row_split, row_split a divisor of MT)."""
    if len(x_shape) != 4 or len(w_shape) != 4 or x_shape[0] != 1 or w_shape[0] != 1:
        return None
    G, M, K = x_shape[1], x_shape[2], x_shape[3]
    if w_k0 < 0 or w_k0 % 32:
        return None
    if w_shape[1] != G or w_shape[2] != K + w_k0 or M % 32 or K % 32 or w_shape[3] % 32:
        return None
    MT, KT, NT = M // 32, K // 32, w_shape[3] // 32
    gx, gy = _grid(device, max_grid)
    R = int(row_split)
    # (an even split: every row's CB_IN0 blocks tile its FIFO exactly; the multicast CBs sit at one address on every core)
    if R < 1 or MT % R or G * R > gy:
        return None
    mts = [MT // R] * R
    mt = mts[0]
    GX = min(gx, NT)
    pns = column_split(NT, GX)
    pn = max(pns)
    a, b, o = _tile_bytes(x_dtype), _tile_bytes(w_dtype), _tile_bytes(out_dtype)
    part = mt * pn * _tile_bytes(ttnn.float32)
    for bw in (block_w,) if block_w else (32, 16, 8, 4, 2, 1):
        if KT % bw:
            continue
        if 2 * mt * bw * a + 2 * bw * pn * b + part + mt * pn * o <= L1_BUDGET:
            return G, MT, KT, NT, GX, pns, bw, mts
    return None


_SUPPORTED = {}


def supported(
    x_shape, w_shape, x_dtype, w_dtype, out_dtype, device, max_grid=None, block_w=None, w_k0=0, row_split=1
) -> bool:
    """Whether the call has a layout (``plan``); cached by its arguments (a model asks on every call)."""
    mg = None if max_grid is None else ((max_grid.x, max_grid.y) if hasattr(max_grid, "x") else tuple(max_grid))
    key = (tuple(x_shape), tuple(w_shape), str(x_dtype), str(w_dtype), str(out_dtype), device.id(), mg, block_w, w_k0)
    key = key + (row_split,) if row_split != 1 else key
    hit = _SUPPORTED.get(key)
    if hit is None:
        hit = _SUPPORTED[key] = (
            plan(x_shape, w_shape, x_dtype, w_dtype, out_dtype, device, max_grid, block_w, w_k0, row_split) is not None
        )
    return hit


def max_row_split(x_shape, device, max_grid=None) -> int:
    """The most grid rows a group of ``x_shape`` [1, G, M, K] can take: the largest divisor of M / 32 that is at most
    grid rows // G."""
    _, gy = _grid(device, max_grid)
    mt, cap = int(x_shape[2]) // 32, gy // max(1, int(x_shape[1]))
    return max([r for r in range(1, max(1, min(cap, mt)) + 1) if mt % r == 0])


def program(
    x, w, out, ckc, max_grid=None, block_w=None, depth=2, rt=1, w_k0=0, row_split=1, wsplit=False
) -> ttnn.ProgramDescriptor:
    dev = x.device()
    p = plan(tuple(x.shape), tuple(w.shape), x.dtype, w.dtype, out.dtype, dev, max_grid, block_w, w_k0, row_split)
    assert p is not None, f"grouped_matmul: no layout for {tuple(x.shape)} x {tuple(w.shape)} (row_split {row_split})"
    G, MT, KT, NT, GX, pns, BW, mts = p
    R = len(mts)
    if R > 1:
        return _program_rows(x, w, out, ckc, p, depth, rt, w_k0, wsplit)
    n0s = [sum(pns[:i]) for i in range(GX)]
    a, b, o = _tile_bytes(x.dtype), _tile_bytes(w.dtype), _tile_bytes(out.dtype)
    pn_max = max(pns)
    allc = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(GX - 1, G - 1))])

    def cb(idx, dtype, page, pages):
        return ttnn.CBDescriptor(
            total_size=page * pages,
            core_ranges=allc,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=page)],
        )

    # (the multicast target CB_IN0 has the same size and position on every core of the grid)
    cbs = [
        cb(CB_IN0, x.dtype, a, depth * MT * BW),
        cb(CB_IN1, w.dtype, b, depth * BW * pn_max),
        cb(CB_PART, ttnn.float32, _tile_bytes(ttnn.float32), MT * pn_max),
        cb(CB_OUT, out.dtype, o, MT * pn_max),
    ]
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=allc, initial_value=0) for i in range(2)]
    phys = {(cx, g): dev.worker_core_from_logical_core(ttnn.CoreCoord(cx, g)) for cx in range(GX) for g in range(G)}
    x_ct = list(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    w_ct = list(ttnn.TensorAccessorArgs(w).get_compile_time_args())
    y_ct = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    assert depth >= 2, f"grouped_matmul: depth {depth} (>= 2)"
    fp32 = bool(getattr(ckc, "fp32_dest_acc_en", True))
    rt = max(1, min(rt, MT))
    dst = (4 if fp32 else 8) * (2 if rt * pn_max > (4 if fp32 else 8) else 1)
    assert rt * pn_max <= dst, f"grouped_matmul: rt {rt} x {pn_max} column tiles exceed DEST ({dst} tiles)"
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=getattr(ckc, "math_fidelity", ttnn.MathFidelity.HiFi2),
        fp32_dest_acc_en=fp32,
        math_approx_mode=bool(getattr(ckc, "math_approx_mode", False)),
        dst_full_sync_en=rt * pn_max > (4 if fp32 else 8),
    )
    if fp32:
        modes = [ttnn.UnpackToDestMode.Default] * NUM_CB_SLOTS
        modes[CB_PART] = ttnn.UnpackToDestMode.UnpackToDestFp32  # exact fp32 copies of the partials into DEST
        cfg.unpack_to_dest_mode = modes
    groups = {}
    for cx, pn in enumerate(pns):
        groups.setdefault(pn, []).append(cx)
    kernels = []
    for pn, cols in groups.items():
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(cx, 0), ttnn.CoreCoord(cx, G - 1)) for cx in cols])
        rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for cx in cols:
            for g in range(G):
                s = phys[(0, g)]
                if GX > 1:
                    lo, hi = phys[(1, g)], phys[(GX - 1, g)]
                    mc = [lo.x, hi.x, lo.y]
                else:
                    mc = [0, 0, 0]
                rd[cx][g] = [g, n0s[cx], 1 if cx == 0 else 0] + mc + [s.x, s.y]
                wr[cx][g] = [g, n0s[cx]]
                cp[cx][g] = []
        kernels += [
            ttnn.KernelDescriptor(
                kernel_source=str(KERNELS / "gmm_reader.cpp"),
                core_ranges=crs,
                compile_time_args=[MT, KT, NT, BW, pn, GX, CB_IN0, CB_IN1, a, b, pn_max] + x_ct + w_ct,
                runtime_args=rd,
                common_runtime_args=[x.buffer_address(), w.buffer_address()],
                config=ttnn.ReaderConfigDescriptor(),
                # (w_k0: the weight row tiles skipped a group; a define, so the w_k0 = 0 kernel is the one before)
                defines=[("GMM_W_K0T", str(w_k0 // 32))] if w_k0 else [],
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(KERNELS / "gmm_writer.cpp"),
                core_ranges=crs,
                compile_time_args=[MT, NT, pn, CB_OUT, o] + y_ct,
                runtime_args=wr,
                common_runtime_args=[out.buffer_address()],
                config=ttnn.WriterConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(KERNELS / "gmm_compute.cpp"),
                core_ranges=crs,
                compile_time_args=[MT, BW, pn, KT // BW, CB_IN0, CB_IN1, CB_PART, CB_OUT, rt, pn_max],
                runtime_args=cp,
                config=cfg,
            ),
        ]
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)


def _compute_cfg(ckc, rt, pn_max):
    fp32 = bool(getattr(ckc, "fp32_dest_acc_en", True))
    dst = (4 if fp32 else 8) * (2 if rt * pn_max > (4 if fp32 else 8) else 1)
    assert rt * pn_max <= dst, f"grouped_matmul: rt {rt} x {pn_max} column tiles exceed DEST ({dst} tiles)"
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=getattr(ckc, "math_fidelity", ttnn.MathFidelity.HiFi2),
        fp32_dest_acc_en=fp32,
        math_approx_mode=bool(getattr(ckc, "math_approx_mode", False)),
        dst_full_sync_en=rt * pn_max > (4 if fp32 else 8),
    )
    if fp32:
        modes = [ttnn.UnpackToDestMode.Default] * NUM_CB_SLOTS
        modes[CB_PART] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes
    return cfg


def _program_rows(x, w, out, ckc, p, depth, rt, w_k0, wsplit=False) -> ttnn.ProgramDescriptor:
    """row_split R > 1: grid row g R + r holds row tiles [m0(r), m0(r) + mts[r]) of group g. Kernels built with GMM_ROWS
    (reader: x rows from the core's row base, the weight block multicast down the column from the group's first row;
    writer: output rows from the row base); the compute kernel is the R = 1 one with the core's row tile count. ``wsplit``
    (GMM_WSPLIT): the weight half (read, column multicast) runs on the writer RISC / NoC 1, beside the reader's x half.
    """
    dev = x.device()
    G, MT, KT, NT, GX, pns, BW, mts = p
    R = len(mts)
    m0s = [sum(mts[:i]) for i in range(R)]
    n0s = [sum(pns[:i]) for i in range(GX)]
    a, b, o = _tile_bytes(x.dtype), _tile_bytes(w.dtype), _tile_bytes(out.dtype)
    pn_max, mt_max = max(pns), max(mts)
    rows = G * R
    allc = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(GX - 1, rows - 1))])

    def cb(idx, dtype, page, pages):
        return ttnn.CBDescriptor(
            total_size=page * pages,
            core_ranges=allc,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=page)],
        )

    # (both multicast targets, CB_IN0 along a row and CB_IN1 down a column, have the same size and position on every core)
    cbs = [
        cb(CB_IN0, x.dtype, a, depth * mt_max * BW),
        cb(CB_IN1, w.dtype, b, depth * BW * pn_max),
        cb(CB_PART, ttnn.float32, _tile_bytes(ttnn.float32), mt_max * pn_max),
        cb(CB_OUT, out.dtype, o, mt_max * pn_max),
    ]
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=allc, initial_value=0) for i in range(4)]
    phys = {
        (cx, gy): dev.worker_core_from_logical_core(ttnn.CoreCoord(cx, gy)) for cx in range(GX) for gy in range(rows)
    }
    x_ct = list(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    w_ct = list(ttnn.TensorAccessorArgs(w).get_compile_time_args())
    y_ct = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    assert depth >= 2, f"grouped_matmul: depth {depth} (>= 2)"
    groups = {}
    for cx, pn in enumerate(pns):
        for r, mt in enumerate(mts):
            groups.setdefault((pn, mt), []).append((cx, r))
    kernels = []
    split = [("GMM_WSPLIT", "1")] if wsplit else []
    defines = [("GMM_ROWS", str(R))] + ([("GMM_W_K0T", str(w_k0 // 32))] if w_k0 else []) + split
    for (pn, mt), cells in groups.items():
        crs = ttnn.CoreRangeSet(
            [
                ttnn.CoreRange(ttnn.CoreCoord(cx, g * R + r), ttnn.CoreCoord(cx, g * R + r))
                for cx, r in cells
                for g in range(G)
            ]
        )
        rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for cx, r in cells:
            for g in range(G):
                gy = g * R + r
                s = phys[(0, gy)]
                if GX > 1:
                    lo, hi = phys[(1, gy)], phys[(GX - 1, gy)]
                    mc = [lo.x, hi.x, lo.y]
                else:
                    mc = [0, 0, 0]
                ws = phys[(cx, g * R)]
                wlo, whi = phys[(cx, g * R + 1)], phys[(cx, g * R + R - 1)]
                rb = g * MT + m0s[r]
                rd[cx][gy] = (
                    [g, n0s[cx], 1 if cx == 0 else 0]
                    + mc
                    + [s.x, s.y, rb, 1 if r == 0 else 0, wlo.x, wlo.y, whi.y, ws.x, ws.y]
                )
                wa = [rb, n0s[cx]]
                if wsplit:  # (NoC 1 walks the grid the other way: its multicast rectangle comes end first)
                    w_row0 = g * (KT + w_k0 // 32) * NT + (w_k0 // 32) * NT + n0s[cx]
                    wa += [1 if r == 0 else 0, whi.x, whi.y, wlo.x, wlo.y, ws.x, ws.y, w_row0]
                wr[cx][gy] = wa
                cp[cx][gy] = []
        kernels += [
            ttnn.KernelDescriptor(
                kernel_source=str(KERNELS / "gmm_reader.cpp"),
                core_ranges=crs,
                compile_time_args=[mt, KT, NT, BW, pn, GX, CB_IN0, CB_IN1, a, b, pn_max] + x_ct + w_ct,
                runtime_args=rd,
                common_runtime_args=[x.buffer_address(), w.buffer_address()],
                config=ttnn.ReaderConfigDescriptor(),
                defines=defines,
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(KERNELS / "gmm_writer.cpp"),
                core_ranges=crs,
                compile_time_args=[mt, NT, pn, CB_OUT, o]
                + y_ct
                + ([KT, BW, pn_max, CB_IN1, b, R] + w_ct if wsplit else []),
                runtime_args=wr,
                common_runtime_args=[out.buffer_address()] + ([w.buffer_address()] if wsplit else []),
                config=ttnn.WriterConfigDescriptor(),
                defines=[("GMM_ROWS", str(R))] + split,
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(KERNELS / "gmm_compute.cpp"),
                core_ranges=crs,
                compile_time_args=[mt, BW, pn, KT // BW, CB_IN0, CB_IN1, CB_PART, CB_OUT, max(1, min(rt, mt)), pn_max],
                runtime_args=cp,
                config=_compute_cfg(ckc, max(1, min(rt, mt)), pn_max),
            ),
        ]
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)


def _ckc_key(ckc):
    return tuple(str(getattr(ckc, k, None)) for k in ("math_fidelity", "fp32_dest_acc_en", "math_approx_mode"))


def _prepared(x, w, out, ckc, max_grid=None, block_w=None, depth=2, rt=1, w_k0=0, row_split=1, wsplit=False):
    mesh = x.device()
    mg = None if max_grid is None else ((max_grid.x, max_grid.y) if hasattr(max_grid, "x") else tuple(max_grid))
    key = (
        mesh.id(),
        tuple(x.shape),
        tuple(w.shape),
        str(x.dtype),
        str(w.dtype),
        str(out.dtype),
        str(x.memory_config()),
        str(w.memory_config()),
        str(out.memory_config()),
        mg,
        block_w,
        depth,
        rt,
        _ckc_key(ckc),
        w_k0,
    ) + ((row_split, bool(wsplit)) if row_split != 1 else ())
    hit = _PREPARED.get(key)
    if hit is not None:
        _PREPARED.move_to_end(key)
        return hit[1]
    desc = program(x, w, out, ckc, max_grid, block_w, depth, rt, w_k0, row_split, wsplit)
    shape = mesh.shape
    md = ttnn.MeshProgramDescriptor()
    md[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, 0), ttnn.MeshCoordinate(shape[0] - 1, shape[1] - 1))] = desc
    pp = ttnn.bringup.prepare_program(md, [x, w, out])
    # the common address slots of each kernel group (x, w: reader; y (+ w with wsplit): writer); anything else matched a frozen value
    want = (4 if (wsplit and row_split != 1) else 3) * (len(desc.kernels) // 3)
    assert pp.patch_count == want, f"grouped_matmul: {pp.patch_count} patched slots, {want} expected"
    if len(_PREPARED) >= _PREPARED_CAP:
        _PREPARED.popitem(last=False)
    _PREPARED[key] = (mesh, pp)
    return pp


def grouped_matmul(
    x: ttnn.Tensor,
    w: ttnn.Tensor,
    *,
    dtype=None,
    compute_kernel_config=None,
    output_tensor: ttnn.Tensor | None = None,
    memory_config=None,
    max_grid=None,
    block_w: int | None = None,
    depth: int = 2,
    rt: int = 1,
    w_k0: int = 0,
    row_split: int = 1,
    wsplit: bool = False,
) -> ttnn.Tensor:
    """x [1, G, M, K] @ w [1, G, K, N] -> [1, G, M, N] (TILE, DRAM interleaved; any tile dtypes, e.g. bfloat8_b
    operands and output). ``dtype`` (default x's): the output dtype. ``compute_kernel_config``: its math fidelity,
    fp32 DEST and approx mode (default HiFi2, fp32 DEST). ``output_tensor``: the caller's buffer of exactly that spec,
    returned as is. ``max_grid`` (default the whole compute grid): the cores come from (0, 0) .. (max_grid - 1) (a
    Galaxy's 110-core matmul cap). ``block_w`` (default the widest of 32 / 16 / 8 / .. tiles that fits L1): K tiles a
    block. ``depth`` (default 2): K blocks of x and of w buffered a core. ``rt`` (default 1): row tiles a DST block
    (rt x the core's column tiles; full-sync DEST when that exceeds half of it). ``w_k0`` (default 0; a multiple of
    32): w is [1, G, w_k0 + K, N] and its first w_k0 rows of each group are skipped (y[g] = x[g] @ w[g, w_k0:]: a
    weight with leading rows the input has no columns for, e.g. zeros, read in place). ``row_split`` (default 1): grid
    rows a group, its M rows split over them and its weight blocks multicast down each column (``max_row_split``: the
    most a call can take); the same output bits as row_split 1. ``wsplit`` (row_split > 1): the weight half on the writer
    RISC (NoC 1) beside the x half. Needs G x row_split <= the grid's rows (``supported``)."""
    for t in (x, w):
        assert t.layout == ttnn.TILE_LAYOUT, t.layout
        mc = t.memory_config()
        assert mc.buffer_type == ttnn.BufferType.DRAM and mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED, mc
    odt = dtype or x.dtype
    shape = [1, x.shape[1], x.shape[2], w.shape[3]]
    if output_tensor is None:
        output_tensor = ttnn.allocate_tensor_on_device(
            ttnn.Shape(shape), odt, ttnn.TILE_LAYOUT, x.device(), memory_config or ttnn.DRAM_MEMORY_CONFIG
        )
    else:
        o = output_tensor
        assert o.dtype == odt and o.layout == ttnn.TILE_LAYOUT and list(o.shape) == shape, (o.dtype, o.shape)
        assert o.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED, o.memory_config()
    pp = _prepared(x, w, output_tensor, compute_kernel_config, max_grid, block_w, depth, rt, w_k0, row_split, wsplit)
    ttnn.bringup.run_prepared(pp, [x, w, output_tensor])
    return output_tensor
