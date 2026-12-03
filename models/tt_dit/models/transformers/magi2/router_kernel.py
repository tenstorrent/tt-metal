# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 MoE router logits as one `ttnn.generic_op` (kernels mhc_kernels/*_router*.cpp):

    logits[h, t, e] = sum_j x[h, t, j] * g[h, j, e]      x bf16 [1, H, R, d], g fp32 [H, d, E] -> fp32 [1, H, R, E]

with the same fp32 arithmetic as CoreMultiHeadMoE._router_lanes' ~45 ttnn ops (permute, slices, multiply, addcmuls,
pairwise lane sums): `lanes` accumulator lanes, lane l sums j = l, l + lanes, ... (SFPU multiply, then SFPU addcmul),
then the lanes summed pairwise; so the logits are bit-identical. The work unit is one output tile (head, row-tile,
expert-tile), dealt over the compute grid; the two data-movement kernels build each step's broadcast source tiles
(x column j, g row j) and the compute kernel broadcasts them into dest with the exact fp32 unpack-to-dest broadcasts.
"""

from __future__ import annotations

import os
import zlib

import ttnn

from .mhc_mix import KERNEL_DIR, TILE, _plan

CB_GRAW, CB_GB, CB_XRAW, CB_XB, CB_OUT = 0, 1, 2, 3, 16
F32_TILE, BF16_TILE = TILE * TILE * 4, TILE * TILE * 2
SOURCE_PAGES = 8  # broadcast source tiles in flight per operand

_PROGRAMS: dict[tuple, tuple] = {}


CB_LANE = 4


CB_BIAS, CB_OUT2 = 5, 17
# a38: the pair kernels' per-step products as one SFPI pass over all accumulators of a unit (mhc_kernels/
# magi_router_sfpu.hpp) instead of 2 x rows mul_binary_tile / addcmul_tile calls; the same SFPU multiply / SFPMAD per
# element in the same order (bit-identical). MAGI2_ROUTER_SFPI=1; toggled by the pass test's A/B ("rsfpi").
# "compact" (MAGI2_ROUTER_SFPI=compact): the data-movement kernels write compact operand tiles (4 steps per tile,
# each SFPU plane holding its broadcast operand) unpacked as they are, instead of 2 + rows broadcast unpacks per
# step; the same arithmetic. A/B "rcompact" (rejected: 2.5x slower, the DM kernels' replication).
# Default on: SFPI + DMB + GC + XB16 (A/B "rgc"): 252698 same-job alternated, CFG step 0.4357 -> 0.4260 s and
# 0.4364 -> 0.4240 s, outputs bit-identical, the a36 first-call self-checks bitwise at 928 / 960 / 1888 rows; the
# router kernel alone (test_router_sfpi) 1072 -> 648 us at 1888 rows, 640 -> 432 us at 928. "0" = the tile calls.
SFPI = {"on": os.environ.get("MAGI2_ROUTER_SFPI", "1") in ("1", "compact"),
        "compact": os.environ.get("MAGI2_ROUTER_SFPI", "1") == "compact", "diag": 0,
        # "dmb" (MAGI2_ROUTER_DMB=1): the pair kernels' data-movement loops with their L1 loads batched before the
        # stores (the kernel is data-movement bound: test_router_sfpi RT_DIAG); data movement only. A/B "rdmb".
        "dmb": os.environ.get("MAGI2_ROUTER_DMB", "1") == "1",
        # "b4" (MAGI2_ROUTER_B4=1, with "on"): 4 steps per circular-buffer transaction (16 source pages)
        "b4": os.environ.get("MAGI2_ROUTER_B4", "0") == "1",
        # "gc" (MAGI2_ROUTER_GC=1, with "on"): g from compact tiles precomputed once per gate tensor (_g_compact: 4
        # steps per tile, one unpack instead of 8 ROW-broadcast unpacks), x by COLUMN broadcast per step. A/B "rgc".
        "gc": os.environ.get("MAGI2_ROUTER_GC", "1") == "1",
        # "xb16" (MAGI2_ROUTER_XB16=1, with "gc"): the x broadcast sources as bf16 tiles (exact widening in the dest)
        "xb16": os.environ.get("MAGI2_ROUTER_XB16", "1") == "1",
        # "gres" (a42, MAGI2_ROUTER_GRES=1, with "gc"): units (head, expert pair)-major and the pair's 64 compact g
        # pages read once per (head, pair) into a resident CB (256 KB) with one barrier, instead of 64 barriered 4 KB
        # reads per unit (348 units x 256 KB = 89 MB per call at 928 rows); data movement only. A/B "rgres".
        # router2 only (gr = 1): with router4 it was slower (a42k2: 928 rows router2 0.386 -> 0.345 ms, router4
        # 0.409 -> 0.426; 1888 rows router2 0.776 -> 0.605, router4 0.567 -> 0.603). On with MAGI2_A42=1.
        "gres": os.environ.get("MAGI2_ROUTER_GRES", os.environ.get("MAGI2_A42", "1")) == "1",
        # "gc4" (a42, MAGI2_ROUTER_GC4=1, router2 with gc): 4 steps per SFPI pass, accumulators in LREGs
        "gc4": os.environ.get("MAGI2_ROUTER_GC4", "0") == "1",
        # a42 timing diagnostics of the gc kernels (wrong results; tests only): bit mask 1 no SFPU, 2 no x broadcast
        # unpacks, 4 no x source building (writer)
        "diagb": 0,
        # "xsb4" (a42, MAGI2_ROUTER_XSB4=1, with gc): the x sources of a 4-step chunk in one CB transaction
        "xsb4": os.environ.get("MAGI2_ROUTER_XSB4", "0") == "1"}  # fmt: skip
_GC: dict = {}  # (id(gate), lanes) -> (gate, compact tensor)


def _g_compact(gate: ttnn.Tensor, lanes: int) -> ttnn.Tensor:
    """The gate [H, d, E] fp32 (per device) as compact tiles for the RT_GC kernels, made once per gate tensor (host
    round trip, exact copies): ROW_MAJOR fp32 [H * EP * lanes * C, 1024] per device (EP = E / 64 expert-tile pairs,
    C = d / lanes / 4 chunks of 4 steps); page ((hh * EP + ep) * lanes + lane) * C + ch holds, for step s of the chunk
    (j = lane + lanes * (4 ch + s)), expert tile k of the pair and fcp = 2 fc + par: plane q = 8 s + 4 k + fcp with
    lane (i, c) = g[hh, j, (2 ep + k) * 32 + 16 fc + 2 c + par] (i = 0..3), at element
    (q // 8) * 256 + ((q % 8) // 2 * 4 + i) * 16 + 2 c + q % 2 (magi_router_sfpu.hpp)."""
    import torch

    hit = _GC.get((id(gate), lanes))
    if hit is not None and hit[0] is gate:
        return hit[1]
    mesh = gate.device()
    h, d, e = gate.shape
    ep_n, steps = e // 64, d // lanes
    c_n = steps // 4
    hh, ep, ln, ch, s, k, fcp, i, c = torch.meshgrid(
        *[torch.arange(n) for n in (h, ep_n, lanes, c_n, 4, 2, 4, 4, 8)], indexing="ij")
    q = 8 * s + 4 * k + fcp
    page = ((hh * ep_n + ep) * lanes + ln) * c_n + ch
    pos = (q // 8) * 256 + ((q % 8) // 2 * 4 + i) * 16 + 2 * c + q % 2
    j = ln + lanes * (4 * ch + s)
    col = (2 * ep + k) * 32 + 16 * (fcp // 2) + 2 * c + fcp % 2
    parts = []
    for t in ttnn.get_device_tensors(gate):
        g = ttnn.to_torch(t).float().reshape(h, d, e)
        out = torch.zeros(h * ep_n * lanes * c_n, 1024)
        out[page.flatten(), pos.flatten()] = g[hh.flatten(), j.flatten(), col.flatten()]
        parts.append(out)
    full = torch.cat(parts)
    gc = ttnn.from_torch(full, dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                         memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))  # fmt: skip
    _GC[(id(gate), lanes)] = (gate, gc)
    return gc


def router_logits(x_heads: ttnn.Tensor, gate: ttnn.Tensor, lanes: int = 16, pair: bool = False,
                  bias: ttnn.Tensor | None = None):  # fmt: skip
    """x_heads [1, H, R, d] bf16, gate [H, d, E] fp32 (both TILE, interleaved) -> logits [1, H, R, E] fp32 in DRAM.
    pair (a36): two expert tiles per work unit sharing each step's x operand (compute_router2.cpp), bit-identical.
    bias (a36 "rte", with pair): the expert bias [1, H, 1, E] fp32 -> (sigmoid(logits), sigmoid(logits) + bias)
    instead of the logits (route()'s sigmoid and bias add in the kernel's epilogue, the same SFPU ops)."""
    if bias is not None:
        assert pair and bias.dtype == ttnn.float32 and bias.layout == ttnn.TILE_LAYOUT, (pair, bias.dtype)
        assert list(bias.padded_shape) == [1, x_heads.shape[1], TILE, gate.shape[-1]], bias.padded_shape
    assert x_heads.dtype == ttnn.bfloat16 and gate.dtype == ttnn.float32, (x_heads.dtype, gate.dtype)
    for t in (x_heads, gate):
        assert t.layout == ttnn.TILE_LAYOUT and not t.memory_config().is_sharded()
    assert lanes in (1, 2, 4, 8, 16, 32), lanes
    _, h, r, d = x_heads.shape
    e = gate.shape[-1]
    rp = x_heads.padded_shape[2]
    assert list(gate.shape) == [h, d, e] and d % (TILE * 1) == 0 and e % TILE == 0 and rp % TILE == 0, (gate.shape, d, e)
    assert (d // lanes) >= 1 and d % lanes == 0
    device = x_heads.device()
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, h, r, e]), ttnn.float32, ttnn.TILE_LAYOUT, device,
                                         ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    assert out.padded_shape[2] == rp, (out.padded_shape, rp)
    io = [x_heads, gate, out]
    gr = 2 if pair == 4 else 1  # pair=4: 2 row tiles x 2 expert tiles per unit (a36 router4)
    pair = bool(pair) and (e // TILE) % 2 == 0
    assert bias is None or pair, "rte needs the pair kernels"
    out2 = None
    if bias is not None:
        out2 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, h, r, e]), ttnn.float32, ttnn.TILE_LAYOUT, device,
                                              ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
        io = [x_heads, gate, bias, out, out2]
    sfpi = ("compact" if SFPI["compact"] else SFPI["diag"] or True) if pair and SFPI["on"] else False
    gc = None
    if sfpi is True and SFPI["gc"] and (d // lanes) % 4 == 0:
        sfpi = "gc16" if SFPI["xb16"] else "gc"
        gc = _g_compact(gate, lanes)
        io = io[:2] + [gc] + io[2:]
    key = (id(device), h, rp, d, e, lanes) + tuple(t.memory_config().buffer_type for t in io) + (
        (("pair", gr),) if pair else ()) + ((("epi",),) if bias is not None else ()) + ((("sfpi", sfpi),) if sfpi else ()) + (
        (("dmb",),) if pair and SFPI["dmb"] else ()) + ((("b4",),) if sfpi is True and SFPI["b4"] else ()) + (
        (("gres",),) if gc is not None and SFPI["gres"] and gr == 1 else ()) + (
        (("gc4",),) if gc is not None and SFPI["gc4"] and gr == 1 else ()) + (
        (("diagb", int(SFPI["diagb"])),) if gc is not None and SFPI["diagb"] else ()) + (
        (("xsb4",),) if gc is not None and SFPI["xsb4"] and gr == 1 else ())
    if pair:
        kernels, cbs, phash = _PROGRAMS.get(key) or _build2(key, x_heads, gate, out, h, rp, d, e, lanes, gr,
                                                            bias=bias, out2=out2, sfpi=sfpi, gc=gc)  # fmt: skip
    else:
        kernels, cbs, phash = _PROGRAMS.get(key) or _build(key, x_heads, gate, out, h, rp, d, e, lanes)
    kernels[0].common_runtime_args = [gate.buffer_address()] + ([bias.buffer_address()] if bias is not None else []) + (
        [gc.buffer_address()] if gc is not None else [])
    kernels[1].common_runtime_args = [x_heads.buffer_address(), out.buffer_address()] + (
        [out2.buffer_address()] if bias is not None else [])
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    program.custom_program_hash = phash
    ttnn.generic_op(io, program)
    return (out, out2) if bias is not None else out


def _build(key, x, gate, out, h, rp, d, e, lanes):
    device = x.device()
    dt, et, rt = d // TILE, e // TILE, rp // TILE
    log_lanes = lanes.bit_length() - 1
    total = h * rt * et
    grid = device.compute_with_storage_grid_size()
    _, cores = _plan(total, grid)
    ncores = min(total, grid.x * grid.y)
    wd = [("RT_TOTAL", str(total)), ("RT_NCORES", str(ncores)), ("RT_GRID_Y", str(grid.y))]

    def cb(index, tiles, dtype, page):
        return ttnn.CBDescriptor(
            total_size=tiles * page,
            core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)],
        )

    cbs = [
        cb(CB_GRAW, dt, ttnn.float32, F32_TILE),
        cb(CB_GB, SOURCE_PAGES, ttnn.float32, F32_TILE),
        cb(CB_XRAW, dt, ttnn.bfloat16, BF16_TILE),
        cb(CB_XB, SOURCE_PAGES, ttnn.float32, F32_TILE),
        cb(CB_OUT, 2, ttnn.float32, F32_TILE),
    ]
    reader_ct = [CB_GRAW, CB_GB, dt, et, rt, lanes, log_lanes] + ttnn.TensorAccessorArgs(gate).get_compile_time_args()
    writer_ct = [CB_XRAW, CB_XB, CB_OUT, dt, et, lanes, log_lanes]
    writer_ct += ttnn.TensorAccessorArgs(x).get_compile_time_args() + ttnn.TensorAccessorArgs(out).get_compile_time_args()
    compute_ct = [CB_GB, CB_XB, CB_OUT, dt, lanes]
    compute_cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
    compute_cfg.dst_full_sync_en = True  # 8 fp32 dest tiles: operands + the lane-sum stack
    modes = [ttnn.UnpackToDestMode.Default] * 64
    for index in (CB_GB, CB_XB):
        modes[index] = ttnn.UnpackToDestMode.UnpackToDestFp32
    compute_cfg.unpack_to_dest_mode = modes
    kernels = [
        ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "reader_router_gate.cpp"), core_ranges=cores,
                              compile_time_args=reader_ct, runtime_args=ttnn.RuntimeArgs(), common_runtime_args=[0],
                              config=ttnn.ReaderConfigDescriptor(), defines=wd),
        ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_router_x.cpp"), core_ranges=cores,
                              compile_time_args=writer_ct, runtime_args=ttnn.RuntimeArgs(), common_runtime_args=[0, 0],
                              config=ttnn.WriterConfigDescriptor(), defines=wd),
        ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "compute_router.cpp"), core_ranges=cores,
                              compile_time_args=compute_ct, runtime_args=ttnn.RuntimeArgs(), config=compute_cfg,
                              defines=wd),
    ]  # fmt: skip
    phash = zlib.crc32(repr(("magi2_router",) + key[1:]).encode()) | (0x6D686302 << 32)
    _PROGRAMS[key] = (kernels, cbs, phash)
    return _PROGRAMS[key]


def _build2(key, x, gate, out, h, rp, d, e, lanes, gr=1, bias=None, out2=None, sfpi=False, gc=None):
    """router_logits(pair=True): unit = (head, row-tile, expert-tile pair); gr = 2 (pair=4): two row tiles.
    bias / out2 (a36 "rte"): the sigmoid + bias epilogue (RT_EPI)."""
    device = x.device()
    dt, et, rt = d // TILE, e // TILE, rp // TILE
    log_lanes = lanes.bit_length() - 1
    total = h * ((rt + gr - 1) // gr) * (et // 2)
    grid = device.compute_with_storage_grid_size()
    _, cores = _plan(total, grid)
    ncores = min(total, grid.x * grid.y)
    wd = [("RT_TOTAL", str(total)), ("RT_NCORES", str(ncores)), ("RT_GRID_Y", str(grid.y)), ("RT_GR", str(gr)),
          ("RT_ROWS", str(rt))] + ([("RT_COMPACT", "1")] if sfpi == "compact" else [("RT_SFPI", "1")] if sfpi
                                   else [])  # fmt: skip
    if sfpi is not True and isinstance(sfpi, int) and sfpi > 1:  # timing diagnostics (wrong results): RT_DIAG
        wd.append(("RT_DIAG", str(sfpi - 1)))
    dmb = ("dmb",) in key
    if dmb:
        wd.append(("RT_DMB", "1"))
    b4 = ("b4",) in key
    if b4:
        wd.append(("RT_B4", "1"))
        dmb = (dmb, "b4")  # (in the program hash)
    pages = 16 if b4 else SOURCE_PAGES
    gres = ("gres",) in key and gc is not None
    if gres:  # a42: the (head, pair) compact g pages resident (d / 4 pages of 4 KB)
        wd.append(("RT_GRES", "1"))
        pages = d // 4
        dmb = (dmb, "gres")  # (in the program hash)
    xb16 = sfpi == "gc16"
    if xb16:
        wd.append(("RT_XB16", "1"))

    def cb(index, tiles, dtype, page):
        return ttnn.CBDescriptor(
            total_size=tiles * page,
            core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)],
        )

    cbs = [
        cb(CB_GRAW, 2 * dt, ttnn.float32, F32_TILE),
        cb(CB_GB, pages, ttnn.float32, F32_TILE),
        cb(CB_XRAW, gr * dt, ttnn.bfloat16, BF16_TILE),
        cb(CB_XB, pages, ttnn.bfloat16, BF16_TILE) if xb16 else cb(CB_XB, pages, ttnn.float32, F32_TILE),
        cb(CB_LANE, 2 * gr * lanes, ttnn.float32, F32_TILE),
        cb(CB_OUT, 2, ttnn.float32, F32_TILE),
    ]
    reader_ct = [CB_GRAW, CB_GB, dt, et, rt, lanes, log_lanes] + ttnn.TensorAccessorArgs(gate).get_compile_time_args()
    writer_ct = [CB_XRAW, CB_XB, CB_OUT, dt, et, lanes, log_lanes]
    writer_ct += ttnn.TensorAccessorArgs(x).get_compile_time_args() + ttnn.TensorAccessorArgs(out).get_compile_time_args()
    epi = bias is not None
    if epi:
        reader_ct += ttnn.TensorAccessorArgs(bias).get_compile_time_args()
        writer_ct += ttnn.TensorAccessorArgs(out2).get_compile_time_args()
        cbs += [cb(CB_BIAS, 4, ttnn.float32, F32_TILE), cb(CB_OUT2, 2, ttnn.float32, F32_TILE)]
        wd = wd + [("RT_EPI", "1"), ("RT_CB_BIAS", str(CB_BIAS)), ("RT_CB_OUT2", str(CB_OUT2))]
    if gc is not None:  # a38 RT_GC: the compact g tensor's accessor after the others, its address last
        wd = wd + [("RT_GC", "1"), ("RT_GC_CTA", str(len(reader_ct))), ("RT_GC_RTA", "2" if epi else "1")]
        # two steps per SFPI pass with one row tile (magi_router_gc2_t): no clear gain (a38rt9), opt-in
        if gr == 1 and os.environ.get("MAGI2_ROUTER_GC2", "0") == "1":
            wd.append(("RT_GC2", "1"))
        # a42 "rgc4" (one row tile): the 4 steps of a g tile in one SFPI pass, accumulators kept in LREGs
        if gr == 1 and ("gc4",) in key:
            wd.append(("RT_GC4", "1"))
        for item in key:
            if isinstance(item, tuple) and item[:1] == ("diagb",):
                wd.append(("RT_DIAGB", str(item[1])))
        if ("xsb4",) in key:
            wd.append(("RT_XSB4", "1"))
        reader_ct += ttnn.TensorAccessorArgs(gc).get_compile_time_args()
    compute_ct = [CB_GB, CB_XB, CB_OUT, dt, lanes, CB_LANE, log_lanes]
    compute_cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
    compute_cfg.dst_full_sync_en = True  # 8 fp32 dest tiles
    modes = [ttnn.UnpackToDestMode.Default] * 64
    for index in (CB_GB, CB_LANE) + (() if xb16 else (CB_XB,)) + ((CB_BIAS,) if epi else ()):
        modes[index] = ttnn.UnpackToDestMode.UnpackToDestFp32
    compute_cfg.unpack_to_dest_mode = modes
    kernels = [
        ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "reader_router_gate2.cpp"), core_ranges=cores,
                              compile_time_args=reader_ct, runtime_args=ttnn.RuntimeArgs(),
                              common_runtime_args=[0] * (1 + int(epi) + int(gc is not None)),
                              config=ttnn.ReaderConfigDescriptor(), defines=wd),
        ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_router_x2.cpp"), core_ranges=cores,
                              compile_time_args=writer_ct, runtime_args=ttnn.RuntimeArgs(),
                              common_runtime_args=[0, 0, 0] if epi else [0, 0],
                              config=ttnn.WriterConfigDescriptor(), defines=wd),
        ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "compute_router2.cpp"), core_ranges=cores,
                              compile_time_args=compute_ct, runtime_args=ttnn.RuntimeArgs(), config=compute_cfg,
                              defines=wd),
    ]  # fmt: skip
    phash = zlib.crc32(repr(("magi2_router2", gr, sfpi, dmb) + key[1:]).encode()) | (0x6D686342 << 32)
    _PROGRAMS[key] = (kernels, cbs, phash)
    return _PROGRAMS[key]


SQ_X, SQ_OUT = 0, 16


def row_sumsq(x: ttnn.Tensor) -> ttnn.Tensor:
    """sum over the last dim of x^2 in fp32 (one generic_op, kernels mhc_kernels/*sumsq*.cpp): x [..., R, W] bf16
    (TILE, interleaved, W a multiple of 32) -> [..., R, 1] fp32 in x's memory config. Exact fp32 SFPU arithmetic
    (squares exact, sequential sums per column, then the 32 columns pairwise), unlike ttnn.sum's FPU reduce."""
    assert x.dtype == ttnn.bfloat16 and x.layout == ttnn.TILE_LAYOUT and not x.memory_config().is_sharded()
    w = x.padded_shape[-1]
    assert w % TILE == 0 and w == x.shape[-1], (x.shape, x.padded_shape)
    rows = 1
    for s in list(x.padded_shape)[:-1]:
        rows *= s
    assert rows % TILE == 0, x.padded_shape
    wt, rt = w // TILE, rows // TILE
    from .a36_kernels import A36

    # a36 ("dm"): up to 32 tiles per read barrier (data movement only; the same summation order)
    block = next(b for b in ((32, 24, 16, 12, 8, 4, 2, 1) if A36["dm"] else (8, 4, 2, 1)) if wt % b == 0)
    device = x.device()
    out = ttnn.allocate_tensor_on_device(ttnn.Shape(list(x.shape)[:-1] + [1]), ttnn.float32, ttnn.TILE_LAYOUT, device,
                                         x.memory_config())  # fmt: skip
    io = [x, out]
    key = ("sumsq", id(device), rt, wt) + tuple(t.memory_config().buffer_type for t in io) + (
        (("block", block),) if block > 8 else ())
    hit = _PROGRAMS.get(key)
    if hit is None:
        grid = device.compute_with_storage_grid_size()
        _, cores = _plan(rt, grid)
        ncores = min(rt, grid.x * grid.y)
        wd = [("MHC_TOTAL", str(rt)), ("MHC_NCORES", str(ncores)), ("MHC_GRID_Y", str(grid.y))]

        def cb(index, tiles, dtype, page):
            return ttnn.CBDescriptor(
                total_size=tiles * page,
                core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)],
            )

        cbs = [cb(SQ_X, 2 * block, ttnn.bfloat16, BF16_TILE), cb(SQ_OUT, 2, ttnn.float32, F32_TILE)]
        reader_ct = [SQ_X, wt, block] + ttnn.TensorAccessorArgs(x).get_compile_time_args()
        writer_ct = [SQ_OUT, 1, 1] + ttnn.TensorAccessorArgs(out).get_compile_time_args()
        compute_cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        kernels = [
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "reader_sumsq.cpp"), core_ranges=cores,
                                  compile_time_args=reader_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0], config=ttnn.ReaderConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_mhc_mix.cpp"), core_ranges=cores,
                                  compile_time_args=writer_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0], config=ttnn.WriterConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "compute_sumsq.cpp"), core_ranges=cores,
                                  compile_time_args=[SQ_X, SQ_OUT, wt, block], runtime_args=ttnn.RuntimeArgs(),
                                  config=compute_cfg, defines=wd),
        ]  # fmt: skip
        phash = zlib.crc32(repr(key[:1] + key[2:]).encode()) | (0x6D686303 << 32)
        hit = _PROGRAMS[key] = (kernels, cbs, phash)
    kernels, cbs, phash = hit
    kernels[0].common_runtime_args = [x.buffer_address()]
    kernels[1].common_runtime_args = [out.buffer_address()]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    program.custom_program_hash = phash
    return ttnn.generic_op(io, program)
