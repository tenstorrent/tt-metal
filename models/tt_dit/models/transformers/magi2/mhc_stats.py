# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""The mHC statistics of a MAGI-2 preview layer's streams in one pass over them (kernels mhc_kernels/*mhc_stats*.cpp):

    ss[t] = sum_k s[t, k]^2          (fp32, exact squares: router_kernel.row_sumsq's arithmetic)
    p[t, :] = s[t, :] @ phi          (fp32, ttnn.matmul's HiFi4 / fp32-dest arithmetic)

for s [1, 1, R, K] bf16 (the 4 x 3072 streams) and phi [K, W] fp32 (the folded mHC projection, W = 24 or 3 x 32).
`PreviewLayer._h` used row_sumsq (one core per row tile, 29 cores) and a narrow matmul (36 cores), each reading the
streams once. Here K is split into NQ chunks: core (q, j) keeps phi's chunk q in L1 and takes the row tiles
r = j, j + J, ...; per (row tile, chunk) it packs fp32 partials (32 lanes of squares, WT projection tiles). A second
small generic_op sums the NQ partials in chunk order and folds the lanes. Only the fp32 summation order differs from
the separate ops (lossless).
"""

from __future__ import annotations

import os
import zlib

import ttnn

from .mhc_mix import KERNEL_DIR, TILE, _plan, _work_defines

F32_TILE, BF16_TILE = TILE * TILE * 4, TILE * TILE * 2
CB_S, CB_PHI, CB_OUT = 0, 1, 16
CB_P, CB_FOUT = 0, 16
CB_X, CB_Y, CB_RAW, CB_COL, CB_PHI2, CB_SN, CB_BCAST, CB_OUT2, CB_PART = 0, 1, 2, 3, 4, 5, 6, 16, 17
NQ_CHOICES = (24, 16, 12, 8, 6, 4, 3, 2, 1)
NQ_DIRECT = 2  # mhc_post_stats(direct=...): K chunks whose partials are gathered over TP as they are

_PROGRAMS: dict[tuple, tuple] = {}


def _split(kt: int, rt: int, ncores: int) -> tuple[int, int]:
    """(NQ chunks of K, J cores per chunk) with NQ * J <= ncores."""
    for nq in NQ_CHOICES:
        if kt % nq == 0 and nq <= ncores:
            return nq, max(1, min(rt, ncores // nq))
    return 1, max(1, min(rt, ncores))


def _cb(index, tiles, dtype, page, cores):
    return ttnn.CBDescriptor(
        total_size=tiles * page,
        core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)],
    )


def mhc_stats(s: ttnn.Tensor, phi: ttnn.Tensor, gather=None) -> tuple[ttnn.Tensor, ttnn.Tensor]:
    """s [1, 1, R, K] bf16, phi [K, W] fp32 (TILE, interleaved) -> (ss [1, 1, R, 1] fp32, p [1, 1, R, W] fp32).
    `gather` (column-split streams): s / phi are this TP device's share of K; ss / p summed over TP (_finish_tp)."""
    assert s.dtype == ttnn.bfloat16 and phi.dtype == ttnn.float32, (s.dtype, phi.dtype)
    for t in (s, phi):
        assert t.layout == ttnn.TILE_LAYOUT and not t.memory_config().is_sharded()
    sp, pp = list(s.padded_shape), list(phi.padded_shape)
    assert all(d == 1 for d in sp[:-2]) and all(d == 1 for d in pp[:-2]), (sp, pp)
    rp, k = sp[-2], sp[-1]
    assert k == s.shape[-1] and pp[-2] == k and rp % TILE == 0 and k % TILE == 0, (s.shape, sp, pp)
    rt, kt, wt = rp // TILE, k // TILE, pp[-1] // TILE
    assert 1 <= wt <= 3, pp
    device = s.device()
    grid = device.compute_with_storage_grid_size()
    nq, j = _split(kt, rt, grid.x * grid.y)
    kc, u = kt // nq, 1 + wt
    part, ss, p = _alloc_out(s, phi, nq, wt)

    key = ("stats", id(device), rt, kt, wt) + tuple(t.memory_config().buffer_type for t in (s, phi, part))
    hit = _PROGRAMS.get(key)
    if hit is None:
        _, cores = _plan(nq * j, grid)
        wd = [("MHC_GRID_Y", str(grid.y))]
        cbs = [_cb(CB_S, 2 * kc, ttnn.bfloat16, BF16_TILE, cores), _cb(CB_PHI, kc * wt, ttnn.float32, F32_TILE, cores),
               _cb(CB_OUT, 2 * u, ttnn.float32, F32_TILE, cores)]  # fmt: skip
        reader_ct = [CB_S, CB_PHI, kt, kc, wt, rt, j]
        reader_ct += ttnn.TensorAccessorArgs(s).get_compile_time_args()
        reader_ct += ttnn.TensorAccessorArgs(phi).get_compile_time_args()
        writer_ct = [CB_OUT, nq, wt, rt, j] + ttnn.TensorAccessorArgs(part).get_compile_time_args()
        compute_ct = [CB_S, CB_PHI, CB_OUT, kc, wt, rt, j]
        compute_cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        kernels = [
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "reader_mhc_stats.cpp"), core_ranges=cores,
                                  compile_time_args=reader_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0, 0], config=ttnn.ReaderConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_mhc_stats.cpp"), core_ranges=cores,
                                  compile_time_args=writer_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0], config=ttnn.WriterConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "compute_mhc_stats.cpp"), core_ranges=cores,
                                  compile_time_args=compute_ct, runtime_args=ttnn.RuntimeArgs(), config=compute_cfg,
                                  defines=wd),
        ]  # fmt: skip
        phash = zlib.crc32(repr(key[:1] + key[2:]).encode()) | (0x6D686310 << 32)
        hit = _PROGRAMS[key] = (kernels, cbs, phash)
    kernels, cbs, phash = hit
    kernels[0].common_runtime_args = [s.buffer_address(), phi.buffer_address()]
    kernels[1].common_runtime_args = [part.buffer_address()]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    program.custom_program_hash = phash
    part = ttnn.generic_op([s, phi, part], program)
    if gather is None:
        _finish(part, ss, p, rt, nq, wt)
    else:
        _finish_tp(part, ss, p, rt, nq, wt, gather)
    return ss, p


def _alloc_out(s: ttnn.Tensor, phi: ttnn.Tensor, nq: int, wt: int):
    """The partials [R, NQ * (1 + WT) tiles] and the outputs ss [R, 1], p [R, W] (fp32, s's memory config)."""
    device, mem, rp, r = s.device(), s.memory_config(), s.padded_shape[-2], s.shape[-2]
    alloc = lambda shape: ttnn.allocate_tensor_on_device(ttnn.Shape(shape), ttnn.float32, ttnn.TILE_LAYOUT, device,  # noqa: E731
                                                         mem)  # fmt: skip
    part, ss, p = alloc([1, 1, rp, nq * (1 + wt) * TILE]), alloc([1, 1, r, 1]), alloc([1, 1, r, phi.shape[-1]])
    assert ss.padded_shape[-2] == rp and p.padded_shape[-1] == wt * TILE, (ss.padded_shape, p.padded_shape)
    return part, ss, p


def _finish_tp(part: ttnn.Tensor, ss: ttnn.Tensor, p: ttnn.Tensor, rt: int, nq: int, wt: int, gather) -> None:
    """`_finish` for column-split streams (a TP device holds 1 / tp of K): the NQ chunks summed WITHOUT the lane fold
    into one [R, (1 + WT) tiles] fp32 partial (the layout of one chunk of `part`), `gather` (an all-gather over TP
    along the last dim, data movement) -> [R, tp * (1 + WT) tiles] = tp chunks, then the normal finish with NQ = tp:
    the TP partials summed in device order and the lanes folded. One small collective for ss and p together; only the
    fp32 summation order differs (lossless), and every TP device finishes the same gathered bits."""
    device, mem, r = part.device(), part.memory_config(), ss.shape[-2]
    u = 1 + wt
    own = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, r, u * TILE]), ttnn.float32, ttnn.TILE_LAYOUT, device, mem)
    _finish(part, own, own, rt, nq, wt, partial=True)
    g = gather(own)
    ttnn.deallocate(own)
    assert g.padded_shape[-1] % (u * TILE) == 0 and g.padded_shape[-2] == rt * TILE, (g.padded_shape, u)
    _finish(g, ss, p, rt, g.padded_shape[-1] // (u * TILE), wt)


def _finish(part: ttnn.Tensor, ss: ttnn.Tensor, p: ttnn.Tensor, rt: int, nq: int, wt: int, *,
            partial: bool = False) -> None:  # fmt: skip
    """The finish generic_op: one row tile per core, the NQ chunks' partials summed, the lanes folded, into ss / p.
    `partial`: no lane fold, the 1 + WT tiles written to `p` [R, (1 + WT) tiles] (`ss` unused; see _finish_tp)."""
    device = part.device()
    u = 1 + wt
    key = ("stats_fin", id(device), rt, nq, wt, partial) + tuple(t.memory_config().buffer_type for t in (part, ss, p))
    hit = _PROGRAMS.get(key)
    if hit is None:
        grid = device.compute_with_storage_grid_size()
        _, fcores = _plan(rt, grid)
        fwd = _work_defines(rt, grid) + ([("MHC_FIN_PARTIAL", "1")] if partial else [])
        fcbs = [_cb(CB_P, 2 * u, ttnn.float32, F32_TILE, fcores), _cb(CB_FOUT, 2 * u, ttnn.float32, F32_TILE, fcores)]
        freader_ct = [CB_P, nq, u] + ttnn.TensorAccessorArgs(part).get_compile_time_args()
        fwriter_ct = [CB_FOUT, wt] + ttnn.TensorAccessorArgs(ss).get_compile_time_args()
        fwriter_ct += ttnn.TensorAccessorArgs(p).get_compile_time_args()
        fcfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        fcfg.dst_full_sync_en = True  # 8 fp32 dest tiles: U accumulators + scratch
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[CB_P] = ttnn.UnpackToDestMode.UnpackToDestFp32
        fcfg.unpack_to_dest_mode = modes
        fkernels = [
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "reader_mhc_stats_fin.cpp"),
                                  core_ranges=fcores, compile_time_args=freader_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0], config=ttnn.ReaderConfigDescriptor(), defines=fwd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_mhc_stats_fin.cpp"),
                                  core_ranges=fcores, compile_time_args=fwriter_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0, 0], config=ttnn.WriterConfigDescriptor(), defines=fwd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "compute_mhc_stats_fin.cpp"),
                                  core_ranges=fcores, compile_time_args=[CB_P, CB_FOUT, nq, u],
                                  runtime_args=ttnn.RuntimeArgs(), config=fcfg, defines=fwd),
        ]  # fmt: skip
        fphash = zlib.crc32(repr(key[:1] + key[2:] + tuple(map(str, fwriter_ct))).encode()) | (0x6D686311 << 32)
        hit = _PROGRAMS[key] = (fkernels, fcbs, fphash)
    fkernels, fcbs, fphash = hit
    fkernels[0].common_runtime_args = [part.buffer_address()]
    fkernels[1].common_runtime_args = [ss.buffer_address(), p.buffer_address()]
    fprogram = ttnn.ProgramDescriptor(kernels=fkernels, semaphores=[], cbs=fcbs)
    fprogram.custom_program_hash = fphash
    ttnn.generic_op([part, ss] if ss is p else [part, ss, p], fprogram)
    ttnn.deallocate(part)


def mhc_post_stats(s: ttnn.Tensor, h_res: ttnn.Tensor, y: ttnn.Tensor, post: ttnn.Tensor, phi: ttnn.Tensor, *,
                   post_off: int, n: int = 4, fma: bool = False, gather=None, direct: int = 0,
                   pair: bool = False, defer: bool = False, deep: bool = False,
                   v3ss: bool = False, rbatch: bool = False, rmajor: bool = False,
                   diag: int = 0, philate: bool = False, rot: bool = False, out_mem=None) -> tuple:  # fmt: skip
    """The mHC post mix s'_o = sum_i h_res[o, i] s_i + h_post[o] y (as mhc_mix(s, h_res, n, y=y, post=post, n_out=n,
    post_off=post_off), bit-identical) and mhc_stats(s', phi), the new streams read once. `fma`: the mix terms as
    mhc_mix mode 3 (one SFPU addcmul per term after the first; bit-identical by construction). `pair` (a36, n = 4):
    True: two output streams per dest acquire with the stream tiles unpacked once per pair, mode 3 arithmetic;
    "v2": the whole mix of a column tile as one SFPI pass (magi_post_v2_sfpu.hpp), mode 0's order.
    s [1, 1, R, n*C] bf16, h_res [.., R, n*n] bf16, y [1, 1, R, C] bf16, post [.., R, >= post_off + n] bf16 (one tile
    wide), phi [n*C, W] fp32 -> (s' bf16 like s, ss [1, 1, R, 1] fp32, p [1, 1, R, W] fp32). `gather`: as mhc_stats
    (column-split streams: ss / p summed over TP). `direct` with `gather`: 0 never, 1 when it fills most cores, 2
    always: K split in NQ_DIRECT chunks and the chunk partials gathered as they are (no per-device partial finish).
    defer (a36 "fincoef", without `gather`): (s', PendingStats, None), the finish op not run."""
    for name, t in (("s", s), ("h_res", h_res), ("y", y), ("post", post)):
        assert t.dtype == ttnn.bfloat16 and t.layout == ttnn.TILE_LAYOUT, name
        assert not t.memory_config().is_sharded(), name
    assert phi.dtype == ttnn.float32 and phi.layout == ttnn.TILE_LAYOUT and not phi.memory_config().is_sharded()
    sp, pp = list(s.padded_shape), list(phi.padded_shape)
    rp, k = sp[-2], sp[-1]
    assert k == s.shape[-1] and pp[-2] == k and k % (n * TILE) == 0 and rp % TILE == 0, (sp, pp)
    assert h_res.padded_shape[-2] == rp and h_res.padded_shape[-1] == TILE and h_res.shape[-1] == n * n
    assert post.padded_shape[-2] == rp and post.padded_shape[-1] == TILE and post_off + n <= post.shape[-1]
    assert list(y.padded_shape)[-2:] == [rp, k // n], y.padded_shape
    rt, ct, wt = rp // TILE, k // (n * TILE), pp[-1] // TILE
    assert 1 <= wt <= 3, pp
    device = s.device()
    grid = device.compute_with_storage_grid_size()
    ncores = grid.x * grid.y
    nq, j = _split(ct, rt, ncores)
    # direct (column-split streams): K in only NQ_DIRECT chunks, so the chunk partials themselves are gathered over TP
    # and finished once (no per-device partial finish: one op less); auto when that still fills most cores
    nqd = NQ_DIRECT if ct % NQ_DIRECT == 0 else 1
    use_direct = gather is not None and (direct == 2 or (direct == 1 and nqd * min(rt, ncores // nqd) >= 0.6 * ncores))
    if use_direct:
        nq, j = nqd, max(1, min(rt, ncores // nqd))
    cc = ct // nq
    kc = n * cc
    # a42 "sl1": out_mem (e.g. L1 interleaved): the new streams kept in L1 (read by the next pre mix and post)
    out = ttnn.allocate_tensor_on_device(s.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, device,
                                         out_mem if out_mem is not None else s.memory_config())  # fmt: skip
    part, ss, p = _alloc_out(s, phi, nq, wt)
    io = [s, y, h_res, post, phi, part, out]
    key = ("post_stats", id(device), rt, ct, n, wt, post_off, nq) + tuple(t.memory_config().buffer_type for t in io)
    v2 = pair == "v2" and n == 4
    v3 = pair == "v3" and n == 4  # a42: SFPI pair passes from compact coefficient tiles (magi_post_v3_sfpu.hpp)
    pair = bool(pair) and not v2 and not v3 and n == 4
    # a42 "postdeep": the stream / y CBs hold two whole units (the reader runs a unit ahead through the stats phase)
    depth = 2 * cc if (deep or rbatch) else 2
    if rbatch:  # a42 "postrb": a unit's reads / writes under one barrier each (data movement only)
        key += ("rbatch",)
    if fma:
        key += ("fma",)
    if pair:
        key += ("pair",)
    if v2:
        key += ("v2",)
    if v3:
        key += ("v3",)
    if deep:
        key += ("deep",)
    v3ss = bool(v3ss) and kc == 16 and n == 4  # a42: the sum of squares as SFPI passes (16 tiles per unit)
    if v3ss:
        key += ("v3ss",)
    # a42 "postrm": units (row tile, chunk) dealt row-major over the cores (coefficient setup once per row tile); one
    # projection tile only (each unit's phi chunk resident: units per core x KC tiles)
    rmajor = bool(rmajor) and wt == 1 and not (v2 or v3 or pair or rbatch or deep)
    units = rt * nq
    upc = -(-units // ncores)
    if rmajor:
        key += ("rmajor",)
    if diag:  # timing diagnostics only (wrong statistics)
        key += (("diag", diag),)
    philate = bool(philate) and not rmajor  # a42 "postpl": phi read after the first unit's stream tiles
    if philate:
        key += ("philate",)
    # a42 "postrot": each core's column order rotated (DRAM bank spread across the cores in step); mode 0 / 3 only
    rot = bool(rot) and not (v2 or v3 or pair or rmajor)
    if rot:
        key += ("rot",)
    hit = _PROGRAMS.get(key)
    if hit is None:
        _, cores = _plan(units if rmajor else nq * j, grid)
        wd = [("MHC_GRID_Y", str(grid.y))] + ([("MHC_V2", "1")] if v2 else []) + ([("MHC_V3", "1")] if v3 else []) + (
            [("MHC_PRB", "1")] if rbatch else []) + (
            [("MHC_RMAJOR", "1"), ("MHC_NQ", str(nq))] + _work_defines(units, grid)[:2] if rmajor else []) + (
            [("MHC_PHILATE", "1")] if philate else []) + ([("MHC_ROT", "1")] if rot else [])
        cwd = wd + [("MHC_FMA", str(int(bool(fma)))), ("MHC_PAIR", str(int(pair)))] + (
            [("MHC_V3SS", "1")] if v3ss else []) + ([("MHC_DIAG", str(diag))] if diag else [])
        n_coef = n * n + n
        cbs = [_cb(CB_X, depth * n, ttnn.bfloat16, BF16_TILE, cores),
               _cb(CB_Y, depth, ttnn.bfloat16, BF16_TILE, cores),
               _cb(CB_RAW, 2, ttnn.bfloat16, BF16_TILE, cores), _cb(CB_COL, n_coef, ttnn.bfloat16, BF16_TILE, cores),
               _cb(CB_PHI2, kc * wt * (upc if rmajor else 1), ttnn.float32, F32_TILE, cores),
               _cb(CB_SN, kc, ttnn.bfloat16, BF16_TILE, cores),
               _cb(CB_OUT2, 2 * n * (cc if rbatch else 1), ttnn.bfloat16, BF16_TILE, cores),
               _cb(CB_PART, 2 * (1 + wt), ttnn.float32, F32_TILE, cores),
               _cb(CB_BCAST, n_coef, ttnn.bfloat16, BF16_TILE, cores)]  # fmt: skip
        reader_ct = [CB_X, CB_Y, CB_RAW, CB_COL, CB_PHI2, n, ct, cc, wt, rt, j, post_off]
        for t in (s, y, h_res, post, phi):
            reader_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        writer_ct = [CB_OUT2, CB_PART, n, ct, cc, nq, wt, rt, j]
        writer_ct += ttnn.TensorAccessorArgs(out).get_compile_time_args() + ttnn.TensorAccessorArgs(part).get_compile_time_args()
        compute_ct = [CB_X, CB_Y, CB_COL, CB_PHI2, CB_SN, CB_OUT2, CB_PART, n, cc, wt, rt, j, CB_BCAST]
        compute_cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        if pair or v2 or v3 or v3ss:
            compute_cfg.dst_full_sync_en = True  # 8 fp32 dest slots
        kernels = [
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "reader_mhc_post_stats.cpp"),
                                  core_ranges=cores, compile_time_args=reader_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0] * 5, config=ttnn.ReaderConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_mhc_post_stats.cpp"),
                                  core_ranges=cores, compile_time_args=writer_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0, 0], config=ttnn.WriterConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "compute_mhc_post_stats.cpp"),
                                  core_ranges=cores, compile_time_args=compute_ct, runtime_args=ttnn.RuntimeArgs(),
                                  config=compute_cfg, defines=cwd),
        ]  # fmt: skip
        phash = zlib.crc32(repr(key[:1] + key[2:]).encode()) | (0x6D686312 << 32)
        hit = _PROGRAMS[key] = (kernels, cbs, phash)
    kernels, cbs, phash = hit
    kernels[0].common_runtime_args = [s.buffer_address(), y.buffer_address(), h_res.buffer_address(),
                                      post.buffer_address(), phi.buffer_address()]  # fmt: skip
    kernels[1].common_runtime_args = [out.buffer_address(), part.buffer_address()]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    program.custom_program_hash = phash
    out = ttnn.generic_op(io, program)
    if defer and gather is None:
        return out, PendingStats(part, ss, p, rt, nq, wt), None
    if gather is None:
        _finish(part, ss, p, rt, nq, wt)
    elif use_direct:  # [R, nq * U tiles] per device -> [R, tp * nq * U tiles] = tp * nq chunks in (device, chunk) order
        g = gather(part)
        ttnn.deallocate(part)
        assert g.padded_shape[-1] % ((1 + wt) * TILE) == 0 and g.padded_shape[-2] == rp, (g.padded_shape, wt)
        _finish(g, ss, p, rt, g.padded_shape[-1] // ((1 + wt) * TILE), wt)
    else:
        _finish_tp(part, ss, p, rt, nq, wt, gather)
    return out, ss, p


class PendingStats:
    """mhc_post_stats(defer=True)'s statistics before the finish op (a36 "fincoef"): the partials; `finish()` runs
    the finish op once and gives (ss, p); mhc_fincoef finishes them inside mhc_coef's pass instead."""

    def __init__(self, part, ss, p, rt, nq, wt):
        self.part, self.ss, self.p, self.rt, self.nq, self.wt = part, ss, p, rt, nq, wt
        self.done = False

    def finish(self):
        if not self.done:
            _finish(self.part, self.ss, self.p, self.rt, self.nq, self.wt)
            self.done = True
        return self.ss, self.p

    def release(self):
        if not self.done:
            ttnn.deallocate(self.part)
            self.done = True


def mhc_fincoef(pend: PendingStats, consts: ttnn.Tensor, res: bool = False):
    """a36 "fincoef": mhc_coef(*pend.finish(), consts, res) as ONE op: the finish op's partial sums / lane fold and
    the coefficient pass per row tile in one kernel, ss / p through L1 (bit-identical). One projection tile only."""
    part, ss, p = pend.part, pend.ss, pend.p
    assert pend.wt == 1 and not pend.done, (pend.wt, pend.done)
    nc = COEF_RES_CONSTS if res else COEF_CONSTS
    assert consts.padded_shape[-1] == nc * TILE, consts.padded_shape
    device, mem = p.device(), p.memory_config()
    h = ttnn.allocate_tensor_on_device(p.shape, ttnn.float32, ttnn.TILE_LAYOUT, device, mem)
    hp = ttnn.allocate_tensor_on_device(p.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, device, mem)
    hr = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, p.shape[-2], TILE]), ttnn.float32, ttnn.TILE_LAYOUT, device,
                                        mem) if res else None  # fmt: skip
    outs = (h, hp, hr) if res else (h, hp)
    kernels, cbs, phash = _fincoef_build(part, consts, outs, pend.rt, pend.nq, res, nc)
    kernels[0].common_runtime_args = [part.buffer_address(), consts.buffer_address()]
    kernels[1].common_runtime_args = [t.buffer_address() for t in outs]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    program.custom_program_hash = phash
    ttnn.generic_op([part, consts, *outs], program)
    return outs


def _fincoef_build(part, consts, outs, rt, nq, res, nc, split=None, signal=None):
    """mhc_fincoef's kernel and CB descriptors (cached). split = (ncores, 0): the deal over the first ncores cores;
    signal (a42 pfuse): ttnn.RuntimeArgs for the writer's per-row semaphore signals (PF_SIGNAL)."""
    device = part.device()
    key = ("fincoef", id(device), rt, nq, res) + tuple(t.memory_config().buffer_type for t in (part, consts) + outs) + (
        (("split",) + tuple(split) + ("signal",)) if split else ())
    hit = _PROGRAMS.get(key)
    if hit is None:
        grid = device.compute_with_storage_grid_size()
        if split:
            from .mhc_mix import _split_defines

            cores, wd = _split_defines(rt, split[0], split[1], grid)
        else:
            _, cores = _plan(rt, grid)
            wd = _work_defines(rt, grid)
        cbs = [_cb(CB_FP, 4, ttnn.float32, F32_TILE, cores), _cb(CB_CC, nc, ttnn.float32, F32_TILE, cores),
               _cb(CB_FIN, 2, ttnn.float32, F32_TILE, cores), _cb(CB_CRS, 2, ttnn.float32, F32_TILE, cores),
               _cb(CB_CH, 2, ttnn.float32, F32_TILE, cores), _cb(CB_CHP, 2, ttnn.bfloat16, BF16_TILE, cores)]  # fmt: skip
        if res:
            cbs.append(_cb(CB_CHR, 2, ttnn.float32, F32_TILE, cores))
            wd = wd + [("COEF_RES", "1")]
        reader_ct = [CB_FP, CB_CC, nq, 2, nc]
        for t in (part, consts):
            reader_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        writer_ct = [CB_CH, CB_CHP] + ([CB_CHR] if res else []) + ttnn.TensorAccessorArgs(outs[0]).get_compile_time_args()
        writer_ct += ttnn.TensorAccessorArgs(outs[1]).get_compile_time_args()
        if res:
            writer_ct += ttnn.TensorAccessorArgs(outs[2]).get_compile_time_args()
        wwd = wd + ([("PF_SIGNAL", "1")] if signal is not None else [])
        cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        cfg.dst_full_sync_en = True
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for idx in (CB_FP, CB_CC, CB_FIN, CB_CRS):
            modes[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes
        compute_ct = [CB_FP, CB_CC, CB_FIN, CB_CRS, CB_CH, CB_CHP, nq, nc] + ([CB_CHR] if res else [])
        kernels = [
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "reader_a36_fincoef.cpp"), core_ranges=cores,
                                  compile_time_args=reader_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0, 0], config=ttnn.ReaderConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_mhc_coef.cpp"), core_ranges=cores,
                                  compile_time_args=writer_ct,
                                  runtime_args=signal if signal is not None else ttnn.RuntimeArgs(),
                                  common_runtime_args=[0, 0] + ([0] if res else []),
                                  config=ttnn.WriterConfigDescriptor(), defines=wwd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "compute_a36_fincoef.cpp"), core_ranges=cores,
                                  compile_time_args=compute_ct, runtime_args=ttnn.RuntimeArgs(), config=cfg,
                                  defines=wd),
        ]  # fmt: skip
        phash = zlib.crc32(repr(key[:1] + key[2:]).encode()) | (0x6D686345 << 32)
        hit = _PROGRAMS[key] = (kernels, cbs, phash)
    return hit


PF_SEMS = 4  # a42 pfuse: semaphores per waiting core (rows of that core)


def mhc_fincoef_presk(pend: PendingStats, consts: ttnn.Tensor, s: ttnn.Tensor, n: int, sk, nn: int, *,
                      coef_cores: int = 29, sk_cores: int = 29, mode: int = 0):
    """a42 "pfuse": mhc_fincoef(pend, consts, res=True) and mhc_mix.mhc_mix_sk(s, hp, n, hr, None (skmx), ...) as ONE
    op: the coefficient kernels on the first `coef_cores` cores (one row tile at a time), the pre mix on the next
    cores and the Sinkhorn (half tiles, row maxima in the kernel) on the last `sk_cores`; after writing row tile r's
    h / hp / hr the coefficient core increments a semaphore on every mix / Sinkhorn core that reads row r, which waits
    for it before reading hp / hr. The same kernels and arithmetic as the separate ops (bit-identical).
    Returns (h, hp, hr, pre-mix output, h_res)."""
    from .mhc_mix import _build as mix_build
    from .mhc_mix import _check, _sk_build

    part, ss, p = pend.part, pend.ss, pend.p
    assert pend.wt == 1 and not pend.done, (pend.wt, pend.done)
    nc = COEF_RES_CONSTS
    assert consts.padded_shape[-1] == nc * TILE, consts.padded_shape
    _check("s", s)
    device, mem = p.device(), p.memory_config()
    grid = device.compute_with_storage_grid_size()
    ncores, gy = grid.x * grid.y, grid.y
    rt, nq = pend.rt, pend.nq
    oc = min(rt, coef_cores)
    n_mix = ncores - oc - sk_cores
    assert n_mix > 0, (ncores, oc, sk_cores)
    h = ttnn.allocate_tensor_on_device(p.shape, ttnn.float32, ttnn.TILE_LAYOUT, device, mem)
    hp = ttnn.allocate_tensor_on_device(p.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, device, mem)
    hr = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, p.shape[-2], TILE]), ttnn.float32, ttnn.TILE_LAYOUT, device,
                                        mem)  # fmt: skip
    T, C = s.padded_shape[-2], s.padded_shape[-1] // n
    ct = C // TILE
    x = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, s.shape[-2], C]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device,
                                       s.memory_config())  # fmt: skip
    h_res = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, p.shape[-2], nn]), ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                           device, mem)  # fmt: skip
    key = ("pfuse", id(device), rt, nq, T, C, n, oc, sk_cores, mode) + tuple(
        t.memory_config().buffer_type for t in (part, consts, s, h, x))
    hit = _PROGRAMS.get(key)
    if hit is None:

        def deal(total, cores_n):
            nc_ = min(total, cores_n)
            base, rem = divmod(total, nc_)
            return [(i * base + min(i, rem), base + (1 if i < rem else 0)) for i in range(nc_)]

        def noc(i):
            c = device.worker_core_from_logical_core(ttnn.CoreCoord(i // gy, i % gy))
            return c.x, c.y

        mix_deal = deal(rt * ct, n_mix)  # positions r * ct + c
        sk_deal = deal(2 * rt, sk_cores)  # half row tiles
        targets = {r: [] for r in range(rt)}
        for m, (st, cnt) in enumerate(mix_deal):
            r0, r1 = st // ct, (st + cnt - 1) // ct
            assert r1 - r0 < PF_SEMS, (r0, r1)
            for r in range(r0, r1 + 1):
                targets[r].append(noc(oc + m) + (r - r0,))
        for k, (st, cnt) in enumerate(sk_deal):
            r0, r1 = st // 2, (st + cnt - 1) // 2
            assert r1 - r0 < PF_SEMS, (r0, r1)
            for r in range(r0, r1 + 1):
                targets[r].append(noc(oc + n_mix + k) + (r - r0,))
        signal = ttnn.RuntimeArgs()
        for o, (st, cnt) in enumerate(deal(rt, oc)):
            args = []
            for r in range(st, st + cnt):
                args.append(len(targets[r]))
                for t in targets[r]:
                    args += list(t)
            signal[o // gy][o % gy] = args
        fk, fcbs, fhash = _fincoef_build(part, consts, (h, hp, hr), rt, nq, True, nc, split=(oc, 0), signal=signal)
        mkey = ("pfuse_mix", id(device), T, C, n, mode, oc, n_mix)
        mk, mcbs, mhash = mix_build(mkey, s, s, hp, hp, x, n, 1, False, mode, split=(n_mix, oc))
        mk = list(mk)
        mk[0] = ttnn.KernelDescriptor(kernel_source=mk[0].kernel_source, core_ranges=mk[0].core_ranges,
                                      compile_time_args=mk[0].compile_time_args, runtime_args=ttnn.RuntimeArgs(),
                                      common_runtime_args=[0, 0, 0, 0], config=ttnn.ReaderConfigDescriptor(),
                                      defines=list(mk[0].defines) + [("PF_WAIT", "1")])  # fmt: skip
        sio = [hr, sk.col_sum, sk.row_sum, h_res]
        sk_k, scbs, shash = _sk_build(device, T, sio, sk.num_iters, sk.eps, True, True, split=(sk_cores, oc + n_mix),
                                      mxk=True)  # fmt: skip
        sk_k = list(sk_k)
        sk_k[0] = ttnn.KernelDescriptor(kernel_source=sk_k[0].kernel_source, core_ranges=sk_k[0].core_ranges,
                                        compile_time_args=sk_k[0].compile_time_args, runtime_args=ttnn.RuntimeArgs(),
                                        common_runtime_args=[0, 0, 0], config=ttnn.ReaderConfigDescriptor(),
                                        defines=list(sk_k[0].defines) + [("PF_WAIT", "1")])  # fmt: skip
        all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, gy - 1))])
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=all_cores, initial_value=0) for i in range(PF_SEMS)]
        phash = zlib.crc32(repr((key[:1] + key[2:], fhash, mhash, shash)).encode()) | (0x6D686346 << 32)
        hit = _PROGRAMS[key] = (list(fk), list(mk), sk_k, list(fcbs) + list(mcbs) + list(scbs), sems, phash)
    fk, mk, sk_k, cbs, sems, phash = hit
    fk[0].common_runtime_args = [part.buffer_address(), consts.buffer_address()]
    fk[1].common_runtime_args = [h.buffer_address(), hp.buffer_address(), hr.buffer_address()]
    mk[0].common_runtime_args = [s.buffer_address(), s.buffer_address(), hp.buffer_address(), hp.buffer_address()]
    mk[1].common_runtime_args = [x.buffer_address()]
    sk_k[0].common_runtime_args = [hr.buffer_address(), sk.col_sum.buffer_address(), sk.row_sum.buffer_address()]
    sk_k[1].common_runtime_args = [h_res.buffer_address()]
    program = ttnn.ProgramDescriptor(kernels=fk + mk + sk_k, semaphores=sems, cbs=cbs)
    program.custom_program_hash = phash
    ttnn.generic_op([part, consts, s, sk.col_sum, sk.row_sum, h, hp, hr, h_res, x], program)
    return h, hp, hr, x, h_res


HR_X, HR_C, HR_ONE, HR_K, HR_RAW, HR_M0R, HR_M0C, HR_MX, HR_AMM, HR_ACP, HR_OUT = 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 16


def hres_consts(device_put, scale: float, bias, col_sum, row_sum) -> tuple[ttnn.Tensor, ttnn.Tensor]:
    """mhc_hres' constant tiles: ([1, 1, 32, 96] fp32 = scale everywhere | bias row (row-broadcast) | ones (the reduce
    scaler), [1, 1, 32, 64] fp32 = column-sum | row-sum matrices). bias host [32], col_sum / row_sum host [32, 32]."""
    import torch

    c = torch.zeros(32, 3 * TILE, dtype=torch.float32)
    c[:, :TILE] = torch.tensor(scale, dtype=torch.float32)
    c[:, TILE : 2 * TILE] = bias.float().view(1, TILE)
    c[:, 2 * TILE :] = 1.0
    k = torch.cat([col_sum.float().view(TILE, TILE), row_sum.float().view(TILE, TILE)], dim=1)
    return device_put(c.view(1, 1, TILE, 3 * TILE)), device_put(k.view(1, 1, TILE, 2 * TILE))


def mhc_hres(h: ttnn.Tensor, consts: ttnn.Tensor, ks: ttnn.Tensor, iters: int, eps: float, *, off: int = 8,
             nn: int = 16) -> ttnn.Tensor:  # fmt: skip
    """bf16(MHCSinkhorn(h[..., off:off + nn], fused=True)) in one generic_op: h [1, 1, R, W <= 32] fp32 ->
    h_res [1, 1, R, nn] bf16 (one row tile per core)."""
    from .mhc_mix import f32_bits

    assert h.dtype == ttnn.float32 and h.layout == ttnn.TILE_LAYOUT and h.padded_shape[-1] == TILE
    rp = h.padded_shape[-2]
    device = h.device()
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, h.shape[-2], nn]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device,
                                         h.memory_config())  # fmt: skip
    rt = rp // TILE
    key = ("hres", id(device), rt, iters, float(eps), off, nn) + tuple(
        t.memory_config().buffer_type for t in (h, consts, ks, out))
    hit = _PROGRAMS.get(key)
    if hit is None:
        grid = device.compute_with_storage_grid_size()
        _, cores = _plan(rt, grid)
        wd = _work_defines(rt, grid)
        f = lambda i, n: _cb(i, n, ttnn.float32, F32_TILE, cores)  # noqa: E731
        cbs = [f(HR_X, 2), f(HR_C, 2), f(HR_ONE, 1), f(HR_K, 2), f(HR_RAW, 1), f(HR_M0R, 2), f(HR_M0C, 2), f(HR_MX, 2),
               f(HR_AMM, 2), f(HR_ACP, 2), _cb(HR_OUT, 2, ttnn.bfloat16, BF16_TILE, cores)]  # fmt: skip
        reader_ct = [HR_X, HR_C, HR_ONE, HR_K, HR_RAW, off, nn]
        for t in (h, consts, ks):
            reader_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        writer_ct = [HR_OUT, 1, 1] + ttnn.TensorAccessorArgs(out).get_compile_time_args()
        compute_ct = [HR_X, HR_C, HR_ONE, HR_K, HR_M0R, HR_M0C, HR_MX, HR_AMM, HR_ACP, HR_OUT, 2 * iters, f32_bits(eps)]
        cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for idx in (HR_X, HR_C, HR_M0C, HR_MX, HR_ACP):
            modes[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes
        kernels = [
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "reader_mhc_hres.cpp"), core_ranges=cores,
                                  compile_time_args=reader_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0, 0, 0], config=ttnn.ReaderConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_mhc_mix.cpp"), core_ranges=cores,
                                  compile_time_args=writer_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0], config=ttnn.WriterConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "compute_mhc_hres.cpp"), core_ranges=cores,
                                  compile_time_args=compute_ct, runtime_args=ttnn.RuntimeArgs(), config=cfg,
                                  defines=wd),
        ]  # fmt: skip
        phash = zlib.crc32(repr(key[:1] + key[2:]).encode()) | (0x6D686315 << 32)
        hit = _PROGRAMS[key] = (kernels, cbs, phash)
    kernels, cbs, phash = hit
    kernels[0].common_runtime_args = [h.buffer_address(), consts.buffer_address(), ks.buffer_address()]
    kernels[1].common_runtime_args = [out.buffer_address()]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    program.custom_program_hash = phash
    return ttnn.generic_op([h, consts, ks, out], program)


CB_CIN, CB_CC, CB_CRS, CB_CH, CB_CHP = 0, 1, 2, 16, 17
COEF_CONSTS = 5


def coef_consts(device_put, inv_dim: float, eps: float, scale, bias, factor) -> ttnn.Tensor:
    """The constant tiles of mhc_coef: [1, 1, 32, 5 * 32] fp32 = 1/dim, eps (every element), then the scale, bias and
    factor rows (row-broadcast: every row of the tile the same 1 x W values, zeros / ones past W). `device_put`
    maps a host tensor to a replicated device tensor; scale / bias / factor are host [W] fp32."""
    import torch

    t = torch.zeros(32, COEF_CONSTS * TILE, dtype=torch.float32)
    t[:, 0:TILE] = torch.tensor(inv_dim, dtype=torch.float32)
    t[:, TILE : 2 * TILE] = torch.tensor(eps, dtype=torch.float32)
    t[:, 4 * TILE : 5 * TILE] = 1.0
    for k, row in ((2, scale), (3, bias), (4, factor)):
        t[:, k * TILE : k * TILE + row.numel()] = row.float().view(1, -1)
    return device_put(t.view(1, 1, 32, COEF_CONSTS * TILE))


CB_CHR = 18
CB_FP, CB_FIN = 3, 4  # a36 fincoef: the partials, the finished ss / p (CB_CIN, CB_CC, CB_CRS: 0, 1, 2)
COEF_RES_CONSTS = 7


def coef_res_consts(device_put, inv_dim: float, eps: float, scale, bias, factor, res_scale: float, res_bias,
                    off: int = 8) -> ttnn.Tensor:  # fmt: skip
    """coef_consts plus two tiles for mhc_coef(res=True): res_scale everywhere and the Sinkhorn bias row res_bias
    (host [nn]) at columns off ... off + nn - 1 (row-broadcast), zeros elsewhere."""
    import torch

    base = ttnn.to_torch(ttnn.get_device_tensors(coef_consts(device_put, inv_dim, eps, scale, bias, factor))[0])
    t = torch.zeros(32, COEF_RES_CONSTS * TILE, dtype=torch.float32)
    t[:, : COEF_CONSTS * TILE] = base.float().reshape(32, COEF_CONSTS * TILE)
    t[:, COEF_CONSTS * TILE : (COEF_CONSTS + 1) * TILE] = torch.tensor(res_scale, dtype=torch.float32)
    nn_ = res_bias.numel()
    t[:, (COEF_CONSTS + 1) * TILE + off : (COEF_CONSTS + 1) * TILE + off + nn_] = res_bias.float().view(1, -1)
    return device_put(t.view(1, 1, 32, COEF_RES_CONSTS * TILE))


def mhc_coef(ss: ttnn.Tensor, p: ttnn.Tensor, consts: ttnn.Tensor, res: bool = False, masks=None, width: int = 0):
    """PreviewLayer._h's tail and _hp in one generic_op: ss [1, 1, R, 1] fp32, p [1, 1, R, W <= 32] fp32 ->
    (h = p * rsqrt(ss / dim + eps) fp32, hp = bf16(sigmoid(h * scale + bias) * factor)), both [1, 1, R, W].
    res (a36; consts from coef_res_consts): also hr [1, 1, R, 32] fp32 = MHCSinkhorn's logits pad(h[:, 8:24]) *
    res_scale + res_bias (columns 16-31 zero): (h, hp, hr).
    masks (a36 "coef3"): M fp32 [1, 1, R, 1] 0/1 row masks; p [1, 1, R, M * 32] holds one block per modality and the
    kernel first selects as select_rows (sum_m p_m * mask_m, the same fp32 ops); h / hp [1, 1, R, width]."""
    nm = len(masks) if masks is not None else 0
    for t in (ss, p, consts) + tuple(masks or ()):
        assert t.dtype == ttnn.float32 and t.layout == ttnn.TILE_LAYOUT and not t.memory_config().is_sharded()
    rp = p.padded_shape[-2]
    assert p.padded_shape[-1] == TILE * max(1, nm) and ss.padded_shape[-2] == rp and rp % TILE == 0, (
        p.padded_shape, ss.padded_shape)  # fmt: skip
    assert nm in (0, 1, 2, 3) and all(m.padded_shape[-2] == rp for m in masks or ()), nm
    nc = COEF_RES_CONSTS if res else COEF_CONSTS
    assert consts.padded_shape[-1] == nc * TILE, consts.padded_shape
    device, mem = p.device(), p.memory_config()
    oshape = ttnn.Shape([1, 1, p.shape[-2], width]) if nm else p.shape
    h = ttnn.allocate_tensor_on_device(oshape, ttnn.float32, ttnn.TILE_LAYOUT, device, mem)
    hp = ttnn.allocate_tensor_on_device(oshape, ttnn.bfloat16, ttnn.TILE_LAYOUT, device, mem)
    hr = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, p.shape[-2], TILE]), ttnn.float32, ttnn.TILE_LAYOUT, device,
                                        mem) if res else None  # fmt: skip
    outs = (h, hp, hr) if res else (h, hp)
    rt = rp // TILE
    mlist = (list(masks) * 3)[:3] if nm else []
    key = ("coef", id(device), rt) + tuple(t.memory_config().buffer_type for t in (ss, p, consts) + outs) + (
        (("sel", nm),) if nm else ())
    hit = _PROGRAMS.get(key)
    if hit is None:
        grid = device.compute_with_storage_grid_size()
        _, cores = _plan(rt, grid)
        wd = _work_defines(rt, grid)
        cbs = [_cb(CB_CIN, 2 * (1 + 2 * nm) if nm else 4, ttnn.float32, F32_TILE, cores),
               _cb(CB_CC, nc, ttnn.float32, F32_TILE, cores),
               _cb(CB_CRS, 2, ttnn.float32, F32_TILE, cores), _cb(CB_CH, 2, ttnn.float32, F32_TILE, cores),
               _cb(CB_CHP, 2, ttnn.bfloat16, BF16_TILE, cores)]  # fmt: skip
        if res:
            cbs.append(_cb(CB_CHR, 2, ttnn.float32, F32_TILE, cores))
            wd = wd + [("COEF_RES", "1")]
        if nm:
            wd = wd + [("COEF_SEL", str(nm))]
        reader_ct = [CB_CIN, CB_CC, nc]
        for t in (ss, p, consts) + tuple(mlist):
            reader_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        writer_ct = [CB_CH, CB_CHP] + ([CB_CHR] if res else []) + ttnn.TensorAccessorArgs(h).get_compile_time_args()
        writer_ct += ttnn.TensorAccessorArgs(hp).get_compile_time_args()
        if res:
            writer_ct += ttnn.TensorAccessorArgs(hr).get_compile_time_args()
        cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        cfg.dst_full_sync_en = True
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for idx in (CB_CIN, CB_CC, CB_CRS):
            modes[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes
        kernels = [
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "reader_mhc_coef.cpp"), core_ranges=cores,
                                  compile_time_args=reader_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0] * (6 if nm else 3), config=ttnn.ReaderConfigDescriptor(),
                                  defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_mhc_coef.cpp"), core_ranges=cores,
                                  compile_time_args=writer_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0, 0] + ([0] if res else []),
                                  config=ttnn.WriterConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "compute_mhc_coef.cpp"), core_ranges=cores,
                                  compile_time_args=[CB_CIN, CB_CC, CB_CRS, CB_CH, CB_CHP, nc] + ([CB_CHR] if res else []),
                                  runtime_args=ttnn.RuntimeArgs(), config=cfg, defines=wd),
        ]  # fmt: skip
        phash = zlib.crc32(repr(key[:1] + key[2:]).encode()) | ((0x6D686344 if res else 0x6D686314) << 32)
        hit = _PROGRAMS[key] = (kernels, cbs, phash)
    kernels, cbs, phash = hit
    kernels[0].common_runtime_args = [ss.buffer_address(), p.buffer_address(), consts.buffer_address()] + [
        m.buffer_address() for m in mlist]
    kernels[1].common_runtime_args = [t.buffer_address() for t in outs]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    program.custom_program_hash = phash
    ttnn.generic_op([ss, p, consts, *mlist[:nm], *outs], program)
    return outs
