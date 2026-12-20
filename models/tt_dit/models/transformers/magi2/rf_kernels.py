# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 refiner kernels, each one `ttnn.generic_op` with fp32 SFPU arithmetic (kernels in `kernels/`):

- `add_sumsq`: the residual add h = x + d (x fp32, d bf16 widened exactly) and the next norm's row sums of squares
  of h (eltwise_kernel.row_sumsq's order) in one pass, instead of typecast + add + row_sumsq reading h back.
- `add_norm`: the residual add and the next sublayer's one-modality RMS norm over TP in one op: add_sumsq's h and
  sums of squares, the TP devices' sums exchanged over the fabric inside the op, then norm_apply's arithmetic on the
  kept h (bit-identical to add_sumsq, the TP all-gather and norm_apply).
- `side_merge`: the merge of the window attention's per-device side-query partials.
- `sum_parts`: x [1, P, R, C] summed over its P parts in order (the order norm_apply sums the norms' row statistics
  gathered over TP in), instead of P slices and P - 1 adds.
"""

from __future__ import annotations

import os
import zlib

import ttnn

from .eltwise_kernel import alloc_parts, split_pages
from .mhc_mix import KERNEL_DIR, TILE, _plan, _work_defines, f32_bits

F32_TILE, BF16_TILE = TILE * TILE * 4, TILE * TILE * 2
AS_X, AS_D, AS_ACC, AS_H, AS_SS = 0, 1, 2, 16, 17
_PROGRAMS: dict[tuple, tuple] = {}


def _cb(cores, index, tiles, dtype, page):
    return ttnn.CBDescriptor(
        total_size=tiles * page,
        core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)],
    )


def _ok(t: ttnn.Tensor, dtype) -> bool:
    return t.dtype == dtype and t.layout == ttnn.TILE_LAYOUT and not t.memory_config().is_sharded()


def add_sumsq(x: ttnn.Tensor, d: ttnn.Tensor | list[ttnn.Tensor]) -> tuple[ttnn.Tensor, ttnn.Tensor]:
    """x [1, 1, R, C] fp32, d [1, 1, R, C] bf16 (or its two row parts, `eltwise_kernel.split_pages`) -> (h = x + d fp32
    [1, 1, R, C], ss = sum_c h^2 fp32 [1, 1, R, 1], column 0 of each tile)."""
    ds, d_split = split_pages(d)
    d = ds[0]
    assert _ok(x, ttnn.float32) and _ok(d, ttnn.bfloat16), (x.dtype, d.dtype)
    dshape = list(d.padded_shape)
    dshape[-2] *= len(ds)
    assert list(x.padded_shape) == dshape and x.shape[-1] == x.padded_shape[-1], (x.shape, d.shape)
    c = x.padded_shape[-1]
    rows = 1
    for s in list(x.padded_shape)[:-1]:
        rows *= s
    wt, rt = c // TILE, rows // TILE
    block = next(b for b in (8, 4, 2, 1) if wt % b == 0)
    device = x.device()
    h = ttnn.allocate_tensor_on_device(x.shape, ttnn.float32, ttnn.TILE_LAYOUT, device, x.memory_config())
    ss = ttnn.allocate_tensor_on_device(ttnn.Shape(list(x.shape)[:-1] + [1]), ttnn.float32, ttnn.TILE_LAYOUT, device,
                                        x.memory_config())  # fmt: skip
    io = [x, *ds, h, ss]
    key = ("rf_addss", id(device), rt, wt, block, d_split) + tuple(t.memory_config().buffer_type for t in io)
    hit = _PROGRAMS.get(key)
    if hit is None:
        grid = device.compute_with_storage_grid_size()
        _, cores = _plan(rt, grid)
        ncores = min(rt, grid.x * grid.y)
        wd = [("MHC_TOTAL", str(rt)), ("MHC_NCORES", str(ncores)), ("MHC_GRID_Y", str(grid.y))]
        cbs = [_cb(cores, AS_X, 2 * block, ttnn.float32, F32_TILE), _cb(cores, AS_D, 2 * block, ttnn.bfloat16, BF16_TILE),
               _cb(cores, AS_ACC, 2, ttnn.float32, F32_TILE), _cb(cores, AS_H, 2 * block, ttnn.float32, F32_TILE),
               _cb(cores, AS_SS, 2, ttnn.float32, F32_TILE)]  # fmt: skip
        reader_ct = [AS_X, AS_D, wt, block] + ttnn.TensorAccessorArgs(x).get_compile_time_args()
        reader_ct += ttnn.TensorAccessorArgs(d).get_compile_time_args()
        writer_ct = [AS_H, AS_SS, wt, block] + ttnn.TensorAccessorArgs(h).get_compile_time_args()
        writer_ct += ttnn.TensorAccessorArgs(ss).get_compile_time_args()
        cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[AS_X] = modes[AS_ACC] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes
        kernels = [
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "reader_rf_addss.cpp"), core_ranges=cores,
                                  compile_time_args=reader_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0] * (1 + len(ds)), config=ttnn.ReaderConfigDescriptor(),
                                  defines=wd + ([("D_SPLIT", str(d_split))] if d_split else [])),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_rf_addss.cpp"), core_ranges=cores,
                                  compile_time_args=writer_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0, 0], config=ttnn.WriterConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "compute_rf_addss.cpp"), core_ranges=cores,
                                  compile_time_args=[AS_X, AS_D, AS_ACC, AS_H, AS_SS, wt, block],
                                  runtime_args=ttnn.RuntimeArgs(), config=cfg, defines=wd),
        ]  # fmt: skip
        phash = zlib.crc32(repr(key[:1] + key[2:]).encode()) | (0x6D686345 << 32)
        hit = _PROGRAMS[key] = (kernels, cbs, phash)
    kernels, cbs, phash = hit
    kernels[0].common_runtime_args = [x.buffer_address()] + [t.buffer_address() for t in ds]
    kernels[1].common_runtime_args = [h.buffer_address(), ss.buffer_address()]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    program.custom_program_hash = phash
    ttnn.generic_op(io, program)
    return h, ss


SP_X, SP_OUT = 0, 16


def sum_parts(x: ttnn.Tensor) -> ttnn.Tensor:
    """x [1, P, R, C] fp32 -> ((x[:, 0] + x[:, 1]) + x[:, 2]) + ... [1, 1, R, C] fp32 (one tile column, C <= 32)."""
    assert _ok(x, ttnn.float32) and x.padded_shape[-1] == TILE and x.padded_shape[0] == 1, (x.dtype, x.padded_shape)
    p, r = x.padded_shape[1], x.padded_shape[2]
    rt = r // TILE
    device = x.device()
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, x.shape[2], x.shape[3]]), ttnn.float32, ttnn.TILE_LAYOUT,
                                         device, x.memory_config())  # fmt: skip
    io = [x, out]
    key = ("rf_parts", id(device), p, rt) + tuple(t.memory_config().buffer_type for t in io)
    hit = _PROGRAMS.get(key)
    if hit is None:
        grid = device.compute_with_storage_grid_size()
        _, cores = _plan(rt, grid)
        wd = _work_defines(rt, grid)
        cbs = [_cb(cores, SP_X, 2 * p, ttnn.float32, F32_TILE), _cb(cores, SP_OUT, 2, ttnn.float32, F32_TILE)]
        cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[SP_X] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes
        reader_ct = [SP_X, p, rt] + ttnn.TensorAccessorArgs(x).get_compile_time_args()
        writer_ct = [SP_OUT, 1, 1] + ttnn.TensorAccessorArgs(out).get_compile_time_args()
        kernels = [
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "reader_rf_parts.cpp"), core_ranges=cores,
                                  compile_time_args=reader_ct, runtime_args=ttnn.RuntimeArgs(), common_runtime_args=[0],
                                  config=ttnn.ReaderConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_mhc_mix.cpp"), core_ranges=cores,
                                  compile_time_args=writer_ct, runtime_args=ttnn.RuntimeArgs(), common_runtime_args=[0],
                                  config=ttnn.WriterConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "compute_rf_parts.cpp"), core_ranges=cores,
                                  compile_time_args=[SP_X, SP_OUT, p], runtime_args=ttnn.RuntimeArgs(), config=cfg,
                                  defines=wd),
        ]  # fmt: skip
        phash = zlib.crc32(repr(key[:1] + key[2:]).encode()) | (0x6D686347 << 32)
        hit = _PROGRAMS[key] = (kernels, cbs, phash)
    kernels, cbs, phash = hit
    kernels[0].common_runtime_args = [x.buffer_address()]
    kernels[1].common_runtime_args = [out.buffer_address()]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    program.custom_program_hash = phash
    ttnn.generic_op(io, program)
    return out


SM_O, SM_ST, SM_MX, SM_W, SM_RD, SM_WN, SM_WHI, SM_WLO, SM_OUT = 0, 1, 2, 3, 4, 5, 6, 7, 16


def side_merge(g: ttnn.Tensor, heads: int, scale: float) -> ttnn.Tensor:
    """The gathered side partials g [1, SP * H, Ts, D + 64] bf16 (shard-major heads; per row the partial output, then
    the (max, sum) stats tiles with the values in column 0) -> [1, H, Ts, D] bf16 = sum_s O_s w_s / sum_s w_s,
    w_s = l_s exp(scale (m_s - max_s m_s)) over the partials with l_s > 0, in fp32 (compute_rf_side_merge.cpp)."""
    from .mhc_mix import f32_bits

    assert _ok(g, ttnn.bfloat16), (g.dtype, g.layout)
    sph, ts, w = g.padded_shape[1], g.padded_shape[2], g.padded_shape[3]
    sp, d = sph // heads, w - 2 * TILE
    assert sp * heads == sph and d % TILE == 0 and ts % TILE == 0, g.padded_shape
    dt, tt = d // TILE, ts // TILE
    device = g.device()
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, heads, ts, d]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device,
                                         g.memory_config())  # fmt: skip
    io = [g, out]
    total = heads * tt
    key = ("rf_side_merge", id(device), sp, heads, tt, dt, scale) + tuple(t.memory_config().buffer_type for t in io)
    hit = _PROGRAMS.get(key)
    if hit is None:
        grid = device.compute_with_storage_grid_size()
        _, cores = _plan(total, grid)
        ncores = min(total, grid.x * grid.y)
        wd = [("MHC_TOTAL", str(total)), ("MHC_NCORES", str(ncores)), ("MHC_GRID_Y", str(grid.y))]
        bf, f32 = (ttnn.bfloat16, BF16_TILE), (ttnn.float32, F32_TILE)
        cbs = [_cb(cores, SM_O, sp * dt, *bf), _cb(cores, SM_ST, 2 * sp, *bf), _cb(cores, SM_MX, 1, *f32),
               _cb(cores, SM_W, sp, *f32), _cb(cores, SM_RD, 1, *f32), _cb(cores, SM_WN, sp, *f32),
               _cb(cores, SM_WHI, sp, *bf), _cb(cores, SM_WLO, sp, *f32), _cb(cores, SM_OUT, dt, *bf)]  # fmt: skip
        reader_ct = [SM_O, SM_ST, sp, heads, tt, dt] + ttnn.TensorAccessorArgs(g).get_compile_time_args()
        writer_ct = [SM_OUT, dt, 1] + ttnn.TensorAccessorArgs(out).get_compile_time_args()
        cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for i in (SM_MX, SM_W, SM_RD, SM_WN):
            modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes
        bits = lambda v: f"{f32_bits(v)}u"  # noqa: E731
        cd = wd + [("BM1", bits(-1.0)), ("BBIG", bits(1.0e30)), ("BSCALE", bits(scale))]
        kernels = [
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "reader_rf_side_merge.cpp"), core_ranges=cores,
                                  compile_time_args=reader_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0], config=ttnn.ReaderConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_mhc_mix.cpp"), core_ranges=cores,
                                  compile_time_args=writer_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0], config=ttnn.WriterConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "compute_rf_side_merge.cpp"), core_ranges=cores,
                                  compile_time_args=[SM_O, SM_ST, SM_MX, SM_W, SM_RD, SM_WN, SM_WHI, SM_WLO, SM_OUT,
                                                     sp, dt],
                                  runtime_args=ttnn.RuntimeArgs(), config=cfg, defines=cd),
        ]  # fmt: skip
        phash = zlib.crc32(repr(key[:1] + key[2:]).encode()) | (0x6D686346 << 32)
        hit = _PROGRAMS[key] = (kernels, cbs, phash)
    kernels, cbs, phash = hit
    kernels[0].common_runtime_args = [g.buffer_address()]
    kernels[1].common_runtime_args = [out.buffer_address()]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    program.custom_program_hash = phash
    ttnn.generic_op(io, program)
    return out


# add_norm: worker CBs, the receive region (first: the same address in every add_norm program), forwarder CBs
AN_RECV, AN_X, AN_D, AN_ACC, AN_W, AN_RB, AN_RS, AN_STG, AN_HDR = 0, 1, 2, 3, 4, 5, 6, 7, 8
AN_HOUT, AN_SS, AN_KEEP, AN_OUT = 16, 17, 18, 19
AN_SEM_GO, AN_SEM_ARR = 0, 1  # arrival semaphores: AN_SEM_ARR + slot
AN_LOOK = 1  # norms run this many row-tiles behind the adds
AN_SLOTS = 2 * AN_LOOK + 2  # receive slots: a slot is rewritten only after every reader is done with it
AN_FORWARDERS = 2  # one per fabric link
AN_STICKS = 16  # sticks (128 bytes: a row-tile's 32 sums) per fabric packet
AN_HDR_BYTES = 128


class _AddNormState:
    """Per mesh device and forwarder count: the forwarders' hello and data semaphores (global semaphores, never
    reset) and, per forwarder, the counts they reached by the end of the last launch (the same on every device; the
    next launch waits for counts past them)."""

    def __init__(self, device, cores, nf: int):
        # held: while this state lives, no other mesh device can take the id it is keyed by (and _PROGRAMS' keys,
        # whose programs carry these semaphores' addresses, stay unique too)
        self.device = device
        self.sems = [ttnn.create_global_semaphore(device, cores, 0) for _ in range(2)]
        self.hello_addr, self.data_addr = (ttnn.get_global_semaphore_address(g) for g in self.sems)
        self.hello = [0] * nf
        self.data = [0] * nf


_AN_STATE: dict[tuple, _AddNormState] = {}


def _peer_core(device, coord, core):
    exp = getattr(getattr(ttnn, "_ttnn", None), "multi_device", None)
    fn = getattr(getattr(exp, "experimental", None), "worker_core_from_logical_core", None)
    return fn(device, coord, core) if fn is not None else device.worker_core_from_logical_core(core)


def add_norm(x: ttnn.Tensor, d: ttnn.Tensor | list[ttnn.Tensor], wb: ttnn.Tensor, *, inv_dim: float, eps: float,
             tp_axis: int, parts: int = 2, num_links: int = AN_FORWARDERS) -> tuple[ttnn.Tensor, list[ttnn.Tensor]]:
    """x [1, 1, R, C] fp32 (this device's columns of the residual), d bf16 (or its two row parts), wb [1, 1, 32, C]
    fp32 (a one-modality norm's weight on these columns) -> (h = x + d fp32, bf16 norm(h) as `parts` row parts), the
    norm's row statistics summed over the mesh's `tp_axis` (add_sumsq's sums, gathered in TP order and summed as
    norm_apply does, rsqrt(ss * inv_dim + eps)). Every TP device must run it (the same shapes).

    Workers: all cores but the last `num_links` of the column-major grid, the row-tiles dealt over them as `_plan`;
    each row-tile's sums go as a stick to the worker's forwarder (one per fabric link, G workers each), which sends its
    group's sticks of that round to the forwarders of the other TP devices and lets its workers go once theirs are in.
    The forwarders exchange hellos first: a device writes into a peer's receive slots (a CB of the program) only once
    the peer runs the launch. Receive slots are reused within a launch: slot j % AN_SLOTS holds round j; a device sends
    round j only after its workers' add of row-tile j, which follows their norm of j - LOOK - 1, which needed every
    peer's round j - LOOK - 1, sent after the peer's workers' add of it, which followed their norm (their reads) of
    round j - 2 LOOK - 2 = j - AN_SLOTS: the last reader of that slot is done."""
    ds, d_split = split_pages(d)
    assert _ok(x, ttnn.float32) and _ok(ds[0], ttnn.bfloat16) and _ok(wb, ttnn.float32), (x.dtype, ds[0].dtype)
    c = x.padded_shape[-1]
    rows = x.padded_shape[-2]
    assert list(x.padded_shape)[:2] == [1, 1] and x.shape[-1] == c and x.shape[-2] == rows, x.shape
    assert ds[0].padded_shape[-1] == c and ds[0].padded_shape[-2] * len(ds) == rows, (x.shape, ds[0].shape)
    assert list(wb.padded_shape)[-2:] == [TILE, c], wb.padded_shape
    wt, rt = c // TILE, rows // TILE
    block = next(b for b in (8, 4, 2, 1) if wt % b == 0)
    device = x.device()
    mesh = tuple(device.shape)
    tp = mesh[tp_axis]
    assert tp > 1, mesh
    grid = device.compute_with_storage_grid_size()
    nf = num_links
    assert nf < grid.y, (nf, grid.y)
    nw = grid.x * grid.y - nf
    gsz = -(-nw // nf)
    assert AN_SLOTS * tp * gsz * 128 <= 128 * 1024, (tp, gsz)
    fcores = [ttnn.CoreCoord(grid.x - 1, grid.y - nf + i) for i in range(nf)]
    fset = ttnn.CoreRangeSet([ttnn.CoreRange(fcores[0], fcores[-1])])
    wset = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 2, grid.y - 1)),
                              ttnn.CoreRange(ttnn.CoreCoord(grid.x - 1, 0), ttnn.CoreCoord(grid.x - 1, grid.y - nf - 1))])  # fmt: skip
    allset = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    st = _AN_STATE.get((id(device), nf))
    if st is None or st.device is not device:
        st = _AN_STATE[(id(device), nf)] = _AddNormState(device, fset, nf)

    h = ttnn.allocate_tensor_on_device(x.shape, ttnn.float32, ttnn.TILE_LAYOUT, device, x.memory_config())
    outs = alloc_parts(x.shape, ttnn.bfloat16, device, x.memory_config(), parts)
    o_split = split_pages(outs)[1]
    io = [x, *ds, wb, h, *outs]
    key = ("rf_addnorm", id(device), rt, wt, block, d_split, o_split, tp_axis, nf, f32_bits(inv_dim),
           f32_bits(eps)) + tuple(t.memory_config().buffer_type for t in io)  # fmt: skip
    hit = _PROGRAMS.get(key)
    if hit is None:
        hit = _PROGRAMS[key] = _add_norm_build(device, key, x, ds, wb, h, outs, d_split, o_split, wt, rt, block, tp,
                                               tp_axis, grid, nf, nw, gsz, fcores, wset, fset, allset, st, inv_dim,
                                               eps)  # fmt: skip
    progs, phash = hit
    mpd = ttnn.MeshProgramDescriptor()
    for coord, me, prog in progs:
        prog.kernels[0].common_runtime_args = [x.buffer_address(), ds[0].buffer_address(), wb.buffer_address(),
                                               ds[-1].buffer_address()]  # fmt: skip
        prog.kernels[1].common_runtime_args = [h.buffer_address(), outs[0].buffer_address(), outs[-1].buffer_address(),
                                               me]  # fmt: skip
        prog.kernels[3].common_runtime_args = [me] + [v for f in range(nf) for v in (st.hello[f], st.data[f])]
        prog.custom_program_hash = phash
        mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
    ttnn.generic_op(io, mpd)
    # what every device's forwarder f counted (hellos, its group's packets from the other TP devices): the next bases
    base, rem = divmod(rt, nw)
    for f in range(nf):
        g0, gn = f * gsz, min(gsz, nw - f * gsz)
        st.hello[f] = (st.hello[f] + tp - 1) & 0xFFFFFFFF
        for j in range(base + (1 if rem else 0)):
            pc = gn if j < base else max(0, min(rem - g0, gn))
            st.data[f] = (st.data[f] + (tp - 1) * -(-pc // AN_STICKS)) & 0xFFFFFFFF
    return h, outs


def _add_norm_build(device, key, x, ds, wb, h, outs, d_split, o_split, wt, rt, block, tp, tp_axis, grid, nf, nw, gsz,
                    fcores, wset, fset, allset, st, inv_dim, eps):  # fmt: skip
    """One ProgramDescriptor per device of the mesh (they differ in the forwarders' runtime args: TP index, peers,
    fabric connections) and the programs' hash: [(coordinate, TP index, program)], hash."""
    bf, f32 = (ttnn.bfloat16, BF16_TILE), (ttnn.float32, F32_TILE)
    recv = AN_SLOTS * tp * gsz * 128
    cbs = [ttnn.CBDescriptor(total_size=recv, core_ranges=allset, format_descriptors=[
               ttnn.CBFormatDescriptor(buffer_index=AN_RECV, data_format=ttnn.float32, page_size=recv)]),
           _cb(wset, AN_X, 2 * block, *f32), _cb(wset, AN_D, 2 * block, *bf), _cb(wset, AN_ACC, 2, *f32),
           _cb(wset, AN_W, wt, *f32), _cb(wset, AN_RB, 2 * tp, *f32), _cb(wset, AN_RS, 2, *f32),
           _cb(wset, AN_STG, 1, *f32), _cb(wset, AN_HOUT, 2 * block, *f32), _cb(wset, AN_SS, 2, *f32),
           _cb(wset, AN_KEEP, (AN_LOOK + 1) * wt, *f32), _cb(wset, AN_OUT, 2 * block, *bf),
           ttnn.CBDescriptor(total_size=2 * AN_HDR_BYTES, core_ranges=fset, format_descriptors=[
               ttnn.CBFormatDescriptor(buffer_index=AN_HDR, data_format=ttnn.uint32, page_size=AN_HDR_BYTES)])]  # fmt: skip
    wd = [("MHC_TOTAL", str(rt)), ("MHC_NCORES", str(nw)), ("MHC_GRID_Y", str(grid.y))]
    reader_ct = [AN_X, AN_D, AN_W, wt, block] + ttnn.TensorAccessorArgs(x).get_compile_time_args()
    reader_ct += ttnn.TensorAccessorArgs(ds[0]).get_compile_time_args() + ttnn.TensorAccessorArgs(wb).get_compile_time_args()
    writer_ct = [AN_HOUT, AN_SS, AN_RB, AN_OUT, AN_RECV, AN_STG, wt, block, tp, AN_LOOK, AN_SLOTS, gsz, AN_SEM_ARR,
                 AN_SEM_GO] + ttnn.TensorAccessorArgs(h).get_compile_time_args()  # fmt: skip
    writer_ct += ttnn.TensorAccessorArgs(outs[0]).get_compile_time_args()
    compute_ct = [AN_X, AN_D, AN_ACC, AN_HOUT, AN_SS, AN_KEEP, AN_RB, AN_RS, AN_W, AN_OUT, wt, block, tp, AN_LOOK,
                  f32_bits(inv_dim), f32_bits(eps)]  # fmt: skip
    fwd_ct = [AN_RECV, AN_HDR, tp, AN_SLOTS, gsz, nw, rt, AN_STICKS, AN_SEM_ARR, AN_SEM_GO, grid.y]
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
    modes = [ttnn.UnpackToDestMode.Default] * 64
    for i in (AN_X, AN_ACC, AN_KEEP, AN_RB, AN_RS, AN_W):
        modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = modes
    rdef = wd + ([("D_SPLIT", str(d_split))] if d_split else [])
    wdef = wd + ([("OUT_SPLIT", str(o_split))] if o_split else [])
    phash = zlib.crc32(repr(key[:1] + key[2:]).encode()) | (0x6D686348 << 32)

    rows, cols = tuple(device.shape)
    progs = []
    for r in range(rows):
        for cc in range(cols):
            coord = ttnn.MeshCoordinate(r, cc)
            me = (r, cc)[tp_axis]

            def at(t):
                return ttnn.MeshCoordinate(*[(t if a == tp_axis else v) for a, v in enumerate((r, cc))])

            fwd_rt = ttnn.RuntimeArgs()
            for f, core in enumerate(fcores):
                args = [f, st.hello_addr, st.data_addr]
                for t in range(tp):
                    if t != me:
                        v = _peer_core(device, at(t), core)
                        args += [v.x, v.y, int(t > me), abs(t - me)]
                fwd_rt[core.x][core.y] = args
            kernels = [
                ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "reader_rf_addnorm.cpp"), core_ranges=wset,
                                      compile_time_args=reader_ct, runtime_args=ttnn.RuntimeArgs(),
                                      common_runtime_args=[0] * 4, config=ttnn.ReaderConfigDescriptor(), defines=rdef),
                ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_rf_addnorm.cpp"), core_ranges=wset,
                                      compile_time_args=writer_ct, runtime_args=ttnn.RuntimeArgs(),
                                      common_runtime_args=[0] * 4, config=ttnn.WriterConfigDescriptor(), defines=wdef),
                ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "compute_rf_addnorm.cpp"),
                                      core_ranges=wset, compile_time_args=compute_ct, runtime_args=ttnn.RuntimeArgs(),
                                      config=cfg, defines=wd),
                ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "fwd_rf_addnorm.cpp"), core_ranges=fset,
                                      compile_time_args=fwd_ct, runtime_args=fwd_rt,
                                      common_runtime_args=[0] * (1 + 2 * nf), config=ttnn.WriterConfigDescriptor()),
            ]  # fmt: skip
            sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=allset, initial_value=0) for i in range(1 + AN_SLOTS)]
            prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
            src = device.get_fabric_node_id(coord)
            for f, core in enumerate(fcores):
                ref = prog.kernels[3].runtime_args[core.x][core.y]
                for t in (me + 1, me - 1):  # forward, backward neighbours on the TP axis
                    if 0 <= t < tp:
                        ref.append(1)
                        ref.extend(ttnn.setup_fabric_connection(device, src, device.get_fabric_node_id(at(t)), f,
                                                                prog, core))  # fmt: skip
                    else:
                        ref.append(0)
            progs.append((coord, me, prog))
    return progs, phash
