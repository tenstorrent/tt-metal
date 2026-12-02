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


def mhc_stats(s: ttnn.Tensor, phi: ttnn.Tensor) -> tuple[ttnn.Tensor, ttnn.Tensor]:
    """s [1, 1, R, K] bf16, phi [K, W] fp32 (TILE, interleaved) -> (ss [1, 1, R, 1] fp32, p [1, 1, R, W] fp32)."""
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
    _finish(part, ss, p, rt, nq, wt)
    return ss, p


def _alloc_out(s: ttnn.Tensor, phi: ttnn.Tensor, nq: int, wt: int):
    """The partials [R, NQ * (1 + WT) tiles] and the outputs ss [R, 1], p [R, W] (fp32, s's memory config)."""
    device, mem, rp, r = s.device(), s.memory_config(), s.padded_shape[-2], s.shape[-2]
    alloc = lambda shape: ttnn.allocate_tensor_on_device(ttnn.Shape(shape), ttnn.float32, ttnn.TILE_LAYOUT, device,  # noqa: E731
                                                         mem)  # fmt: skip
    part, ss, p = alloc([1, 1, rp, nq * (1 + wt) * TILE]), alloc([1, 1, r, 1]), alloc([1, 1, r, phi.shape[-1]])
    assert ss.padded_shape[-2] == rp and p.padded_shape[-1] == wt * TILE, (ss.padded_shape, p.padded_shape)
    return part, ss, p


def _finish(part: ttnn.Tensor, ss: ttnn.Tensor, p: ttnn.Tensor, rt: int, nq: int, wt: int) -> None:
    """The finish generic_op: one row tile per core, the NQ chunks' partials summed, the lanes folded, into ss / p."""
    device = part.device()
    u = 1 + wt
    key = ("stats_fin", id(device), rt, nq, wt) + tuple(t.memory_config().buffer_type for t in (part, ss, p))
    hit = _PROGRAMS.get(key)
    if hit is None:
        grid = device.compute_with_storage_grid_size()
        _, fcores = _plan(rt, grid)
        fwd = _work_defines(rt, grid)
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
        fphash = zlib.crc32(repr(key[:1] + key[2:]).encode()) | (0x6D686311 << 32)
        hit = _PROGRAMS[key] = (fkernels, fcbs, fphash)
    fkernels, fcbs, fphash = hit
    fkernels[0].common_runtime_args = [part.buffer_address()]
    fkernels[1].common_runtime_args = [ss.buffer_address(), p.buffer_address()]
    fprogram = ttnn.ProgramDescriptor(kernels=fkernels, semaphores=[], cbs=fcbs)
    fprogram.custom_program_hash = fphash
    ttnn.generic_op([part, ss, p], fprogram)
    ttnn.deallocate(part)


def mhc_post_stats(s: ttnn.Tensor, h_res: ttnn.Tensor, y: ttnn.Tensor, post: ttnn.Tensor, phi: ttnn.Tensor, *,
                   post_off: int, n: int = 4) -> tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor]:  # fmt: skip
    """The mHC post mix s'_o = sum_i h_res[o, i] s_i + h_post[o] y (as mhc_mix(s, h_res, n, y=y, post=post, n_out=n,
    post_off=post_off), bit-identical) and mhc_stats(s', phi), the new streams read once.
    s [1, 1, R, n*C] bf16, h_res [.., R, n*n] bf16, y [1, 1, R, C] bf16, post [.., R, >= post_off + n] bf16 (one tile
    wide), phi [n*C, W] fp32 -> (s' bf16 like s, ss [1, 1, R, 1] fp32, p [1, 1, R, W] fp32)."""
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
    nq, j = _split(ct, rt, grid.x * grid.y)
    cc = ct // nq
    kc = n * cc
    out = ttnn.allocate_tensor_on_device(s.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, device, s.memory_config())
    part, ss, p = _alloc_out(s, phi, nq, wt)
    io = [s, y, h_res, post, phi, part, out]
    key = ("post_stats", id(device), rt, ct, n, wt, post_off) + tuple(t.memory_config().buffer_type for t in io)
    hit = _PROGRAMS.get(key)
    if hit is None:
        _, cores = _plan(nq * j, grid)
        wd = [("MHC_GRID_Y", str(grid.y))]
        n_coef = n * n + n
        cbs = [_cb(CB_X, 2 * n, ttnn.bfloat16, BF16_TILE, cores), _cb(CB_Y, 2, ttnn.bfloat16, BF16_TILE, cores),
               _cb(CB_RAW, 2, ttnn.bfloat16, BF16_TILE, cores), _cb(CB_COL, n_coef, ttnn.bfloat16, BF16_TILE, cores),
               _cb(CB_PHI2, kc * wt, ttnn.float32, F32_TILE, cores), _cb(CB_SN, kc, ttnn.bfloat16, BF16_TILE, cores),
               _cb(CB_OUT2, 2 * n, ttnn.bfloat16, BF16_TILE, cores),
               _cb(CB_PART, 2 * (1 + wt), ttnn.float32, F32_TILE, cores),
               _cb(CB_BCAST, n_coef, ttnn.bfloat16, BF16_TILE, cores)]  # fmt: skip
        reader_ct = [CB_X, CB_Y, CB_RAW, CB_COL, CB_PHI2, n, ct, cc, wt, rt, j, post_off]
        for t in (s, y, h_res, post, phi):
            reader_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        writer_ct = [CB_OUT2, CB_PART, n, ct, cc, nq, wt, rt, j]
        writer_ct += ttnn.TensorAccessorArgs(out).get_compile_time_args() + ttnn.TensorAccessorArgs(part).get_compile_time_args()
        compute_ct = [CB_X, CB_Y, CB_COL, CB_PHI2, CB_SN, CB_OUT2, CB_PART, n, cc, wt, rt, j, CB_BCAST]
        compute_cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        kernels = [
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "reader_mhc_post_stats.cpp"),
                                  core_ranges=cores, compile_time_args=reader_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0] * 5, config=ttnn.ReaderConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_mhc_post_stats.cpp"),
                                  core_ranges=cores, compile_time_args=writer_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0, 0], config=ttnn.WriterConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "compute_mhc_post_stats.cpp"),
                                  core_ranges=cores, compile_time_args=compute_ct, runtime_args=ttnn.RuntimeArgs(),
                                  config=compute_cfg, defines=wd),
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
    _finish(part, ss, p, rt, nq, wt)
    return out, ss, p
