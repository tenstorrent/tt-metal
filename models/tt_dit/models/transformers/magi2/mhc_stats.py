# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""The mHC statistics of a MAGI-2 preview layer's streams in one pass over them (kernels kernels/*mhc_stats*.cpp):

    ss[t] = sum_k s[t, k]^2          (fp32, exact squares: eltwise_kernel.row_sumsq's arithmetic)
    p[t, :] = s[t, :] @ phi          (fp32, ttnn.matmul's HiFi4 / fp32-dest arithmetic)

for s [1, 1, R, K] bf16 (the 4 x 3072 streams) and phi [K, W] fp32 (the folded mHC projection, W = 24 or 3 x 32).
K is split into NQ chunks: core (q, j) keeps phi's chunk q in L1 and takes the row tiles r = j, j + J, ...; per (row
tile, chunk) it packs fp32 partials (32 lanes of squares, WT projection tiles). A second small generic_op sums the NQ
partials in chunk order and folds the lanes.

`mhc_post_stats` makes the statistics of the post mix's new streams in the mix's own pass; `mhc_coef` (and
`mhc_fincoef`, which also finishes deferred partials) turns them into the layer's h, h_pre / h_post and Sinkhorn
logits.
"""

from __future__ import annotations

import os
import zlib

import ttnn

from .mhc_mix import KERNEL_DIR, TILE, _cores_range, _plan, _work_defines, set_args, words_define

F32_TILE, BF16_TILE = TILE * TILE * 4, TILE * TILE * 2
CB_S, CB_PHI, CB_OUT = 0, 1, 16
CB_P, CB_FOUT = 0, 16
CB_X, CB_Y, CB_RAW, CB_COL, CB_PHI2, CB_SN, CB_BCAST, CB_OUT2, CB_PART = 0, 1, 2, 3, 4, 5, 6, 16, 17
NQ_CHOICES = (24, 16, 12, 8, 6, 4, 3, 2, 1)

_PROGRAMS: dict[tuple, tuple] = {}


def _split(kt: int, ncores: int) -> tuple[int, int]:
    """(NQ chunks of K, J cores per chunk) with NQ * J <= ncores, whatever the rows (the row tiles are a length
    word: a core whose j is past them gets none)."""
    for nq in NQ_CHOICES:
        if kt % nq == 0 and nq <= ncores:
            return nq, ncores // nq
    return 1, ncores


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
    nq, j = _split(kt, grid.x * grid.y)
    kc, u = kt // nq, 1 + wt
    part, ss, p = _alloc_out(s, phi, nq, wt)

    key = ("stats", id(device), kt, wt) + tuple(t.memory_config().buffer_type for t in (s, phi, part))
    hit = _PROGRAMS.get(key)
    if hit is None:
        cores = _cores_range(0, nq * j, grid)
        wd = [("MHC_GRID_Y", str(grid.y)), ("MHC_NCORES", str(nq * j))]
        cbs = [_cb(CB_S, 2 * kc, ttnn.bfloat16, BF16_TILE, cores), _cb(CB_PHI, kc * wt, ttnn.float32, F32_TILE, cores),
               _cb(CB_OUT, 2 * u, ttnn.float32, F32_TILE, cores)]  # fmt: skip
        reader_ct = [CB_S, CB_PHI, kt, kc, wt, 0, j]  # 0: the row tiles' former slot (a length word now)
        reader_ct += ttnn.TensorAccessorArgs(s).get_compile_time_args()
        reader_ct += ttnn.TensorAccessorArgs(phi).get_compile_time_args()
        writer_ct = [CB_OUT, nq, wt, 0, j] + ttnn.TensorAccessorArgs(part).get_compile_time_args()
        compute_ct = [CB_S, CB_PHI, CB_OUT, kc, wt, 0, j]
        compute_cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        kernels = [
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "reader_mhc_stats.cpp"), core_ranges=cores,
                                  compile_time_args=reader_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0, 0], config=ttnn.ReaderConfigDescriptor(),
                                  defines=wd + [words_define(2)]),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_mhc_stats.cpp"), core_ranges=cores,
                                  compile_time_args=writer_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0], config=ttnn.WriterConfigDescriptor(),
                                  defines=wd + [words_define(1)]),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "compute_mhc_stats.cpp"), core_ranges=cores,
                                  compile_time_args=compute_ct, runtime_args=ttnn.RuntimeArgs(), config=compute_cfg,
                                  defines=wd + [words_define(0)]),
        ]  # fmt: skip
        phash = zlib.crc32(repr(key[:1] + key[2:]).encode()) | (0x6D686310 << 32)
        hit = _PROGRAMS[key] = (kernels, cbs, phash)
    kernels, cbs, phash = hit
    set_args(kernels, [[s, phi], [part], None], [rt, rt])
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
    key = ("stats_fin", id(device), nq, wt) + tuple(t.memory_config().buffer_type for t in (part, ss, p))
    hit = _PROGRAMS.get(key)
    if hit is None:
        grid = device.compute_with_storage_grid_size()
        _, fcores = _plan(None, grid)
        fwd = _work_defines(None, grid)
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
                                  common_runtime_args=[0], config=ttnn.ReaderConfigDescriptor(),
                                  defines=fwd + [words_define(1)]),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_mhc_stats_fin.cpp"),
                                  core_ranges=fcores, compile_time_args=fwriter_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0, 0], config=ttnn.WriterConfigDescriptor(),
                                  defines=fwd + [words_define(2)]),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "compute_mhc_stats_fin.cpp"),
                                  core_ranges=fcores, compile_time_args=[CB_P, CB_FOUT, nq, u],
                                  runtime_args=ttnn.RuntimeArgs(), config=fcfg, defines=fwd + [words_define(0)]),
        ]  # fmt: skip
        fphash = zlib.crc32(repr(key[:1] + key[2:] + tuple(map(str, fwriter_ct))).encode()) | (0x6D686311 << 32)
        hit = _PROGRAMS[key] = (fkernels, fcbs, fphash)
    fkernels, fcbs, fphash = hit
    set_args(fkernels, [[part], [ss, p], None], [rt, rt])
    fprogram = ttnn.ProgramDescriptor(kernels=fkernels, semaphores=[], cbs=fcbs)
    fprogram.custom_program_hash = fphash
    ttnn.generic_op([part, ss, p], fprogram)
    ttnn.deallocate(part)


def mhc_post_stats(s: ttnn.Tensor, h_res: ttnn.Tensor, y: ttnn.Tensor, post: ttnn.Tensor, phi: ttnn.Tensor, *,
                   post_off: int, n: int = 4, defer: bool = False) -> tuple:  # fmt: skip
    """The mHC post mix s'_o = sum_i h_res[o, i] s_i + h_post[o] y (as mhc_mix(s, h_res, n, y=y, post=post, n_out=n,
    post_off=post_off), bit-identical) and mhc_stats(s', phi), the new streams read once (a unit's reads / writes
    under one barrier each).
    s [1, 1, R, n*C] bf16, h_res [.., R, n*n] bf16, y [1, 1, R, C] bf16, post [.., R, >= post_off + n] bf16 (one tile
    wide), phi [n*C, W] fp32 -> (s' bf16 like s, ss [1, 1, R, 1] fp32, p [1, 1, R, W] fp32).
    defer: (s', PendingStats) without the finish op (mhc_fincoef finishes the partials)."""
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
    nq, j = _split(ct, ncores)
    cc = ct // nq
    kc = n * cc
    out = ttnn.allocate_tensor_on_device(s.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, device, s.memory_config())
    part, ss, p = _alloc_out(s, phi, nq, wt)
    io = [s, y, h_res, post, phi, part, out]
    key = ("post_stats", id(device), ct, n, wt, post_off, nq) + tuple(t.memory_config().buffer_type for t in io)
    hit = _PROGRAMS.get(key)
    if hit is None:
        cores = _cores_range(0, nq * j, grid)
        wd = [("MHC_GRID_Y", str(grid.y)), ("MHC_NCORES", str(nq * j))]
        n_coef = n * n + n
        bf16 = lambda index, tiles: _cb(index, tiles, ttnn.bfloat16, BF16_TILE, cores)  # noqa: E731
        f32 = lambda index, tiles: _cb(index, tiles, ttnn.float32, F32_TILE, cores)  # noqa: E731
        cbs = [bf16(CB_X, 2 * cc * n), bf16(CB_Y, 2 * cc), bf16(CB_RAW, 2), bf16(CB_COL, n_coef),
               f32(CB_PHI2, kc * wt), bf16(CB_SN, kc), bf16(CB_OUT2, 2 * n * cc), f32(CB_PART, 2 * (1 + wt)),
               bf16(CB_BCAST, n_coef)]  # fmt: skip
        reader_ct = [CB_X, CB_Y, CB_RAW, CB_COL, CB_PHI2, n, ct, cc, wt, 0, j, post_off]  # 0: the row tiles' slot
        for t in (s, y, h_res, post, phi):
            reader_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        writer_ct = [CB_OUT2, CB_PART, n, ct, cc, nq, wt, 0, j]
        writer_ct += (
            ttnn.TensorAccessorArgs(out).get_compile_time_args() + ttnn.TensorAccessorArgs(part).get_compile_time_args()
        )
        compute_ct = [CB_X, CB_Y, CB_COL, CB_PHI2, CB_SN, CB_OUT2, CB_PART, n, cc, wt, 0, j, CB_BCAST]
        compute_cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        kernels = [
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "reader_mhc_post_stats.cpp"),
                                  core_ranges=cores, compile_time_args=reader_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0] * 5, config=ttnn.ReaderConfigDescriptor(),
                                  defines=wd + [words_define(5)]),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_mhc_post_stats.cpp"),
                                  core_ranges=cores, compile_time_args=writer_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0, 0], config=ttnn.WriterConfigDescriptor(),
                                  defines=wd + [words_define(2)]),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "compute_mhc_post_stats.cpp"),
                                  core_ranges=cores, compile_time_args=compute_ct, runtime_args=ttnn.RuntimeArgs(),
                                  config=compute_cfg, defines=wd + [words_define(0)]),
        ]  # fmt: skip
        phash = zlib.crc32(repr(key[:1] + key[2:]).encode()) | (0x6D686312 << 32)
        hit = _PROGRAMS[key] = (kernels, cbs, phash)
    kernels, cbs, phash = hit
    set_args(kernels, [[s, y, h_res, post, phi], [out, part], None], [rt, rt])
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    program.custom_program_hash = phash
    out = ttnn.generic_op(io, program)
    if defer:
        return out, PendingStats(part, ss, p, rt, nq, wt)
    _finish(part, ss, p, rt, nq, wt)
    return out, ss, p


class PendingStats:
    """mhc_post_stats(defer=True)'s statistics before the finish op: the per-chunk partials (and the ss / p tensors
    the finish op would fill). `finish()` runs it; mhc_fincoef finishes them inside the coefficient pass instead."""

    def __init__(self, part, ss, p, rt, nq, wt):
        self.part, self.ss, self.p, self.rt, self.nq, self.wt = part, ss, p, rt, nq, wt

    def finish(self) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        _finish(self.part, self.ss, self.p, self.rt, self.nq, self.wt)
        return self.ss, self.p


CB_CIN, CB_CC, CB_CRS, CB_CH, CB_CHP, CB_CHR = 0, 1, 2, 16, 17, 18
CB_FP, CB_FIN = 3, 4  # mhc_fincoef: the partials, the finished ss / p
COEF_CONSTS = 7


def coef_consts(device_put, inv_dim: float, eps: float, scale, bias, factor, res_scale: float, res_bias,
                off: int = 8) -> ttnn.Tensor:  # fmt: skip
    """The constant tiles of mhc_coef: [1, 1, 32, 7 * 32] fp32 = 1/dim, eps (every element), the scale, bias and factor
    rows (row-broadcast: every row of the tile the same 1 x W values, zeros / ones past W), res_scale (every element)
    and the Sinkhorn bias row res_bias at columns off ... off + nn - 1. `device_put` maps a host tensor to a replicated
    device tensor; scale / bias / factor are host [W] fp32, res_bias host [nn]."""
    import torch

    t = torch.zeros(32, COEF_CONSTS * TILE, dtype=torch.float32)
    t[:, 0:TILE] = torch.tensor(inv_dim, dtype=torch.float32)
    t[:, TILE : 2 * TILE] = torch.tensor(eps, dtype=torch.float32)
    t[:, 4 * TILE : 5 * TILE] = 1.0
    for k, row in ((2, scale), (3, bias), (4, factor)):
        t[:, k * TILE : k * TILE + row.numel()] = row.float().view(1, -1)
    t[:, 5 * TILE : 6 * TILE] = torch.tensor(res_scale, dtype=torch.float32)
    t[:, 6 * TILE + off : 6 * TILE + off + res_bias.numel()] = res_bias.float().view(1, -1)
    return device_put(t.view(1, 1, 32, COEF_CONSTS * TILE))


def _coef_outputs(p: ttnn.Tensor, width: int):
    device, mem = p.device(), p.memory_config()
    shape = ttnn.Shape([1, 1, p.shape[-2], width])
    h = ttnn.allocate_tensor_on_device(shape, ttnn.float32, ttnn.TILE_LAYOUT, device, mem)
    hp = ttnn.allocate_tensor_on_device(shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, device, mem)
    hr = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, p.shape[-2], TILE]), ttnn.float32, ttnn.TILE_LAYOUT, device,
                                        mem)  # fmt: skip
    return h, hp, hr


def _coef_writer(cores, outs, wd):
    h, hp, hr = outs
    writer_ct = [CB_CH, CB_CHP, CB_CHR]
    for t in outs:
        writer_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
    return ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_mhc_coef.cpp"), core_ranges=cores,
                                 compile_time_args=writer_ct, runtime_args=ttnn.RuntimeArgs(),
                                 common_runtime_args=[0, 0, 0], config=ttnn.WriterConfigDescriptor(),
                                 defines=wd + [words_define(3)])  # fmt: skip


def mhc_fincoef(pend: PendingStats, consts: ttnn.Tensor):
    """mhc_coef(*pend.finish(), consts) as ONE op: the finish op's partial sums / lane fold and the coefficient pass
    per row tile in one kernel, ss / p through L1 (bit-identical). One projection tile only."""
    part, p = pend.part, pend.p
    assert pend.wt == 1, pend.wt
    nc = COEF_CONSTS
    assert consts.padded_shape[-1] == nc * TILE, consts.padded_shape
    device = p.device()
    outs = _coef_outputs(p, p.shape[-1])
    rt, nq = pend.rt, pend.nq
    key = ("fincoef", id(device), nq) + tuple(t.memory_config().buffer_type for t in (part, consts) + outs)
    hit = _PROGRAMS.get(key)
    if hit is None:
        grid = device.compute_with_storage_grid_size()
        _, cores = _plan(None, grid)
        wd = _work_defines(None, grid)
        f32 = lambda index, tiles: _cb(index, tiles, ttnn.float32, F32_TILE, cores)  # noqa: E731
        cbs = [f32(CB_FP, 4), f32(CB_CC, nc), f32(CB_FIN, 2), f32(CB_CRS, 2), f32(CB_CH, 2),
               _cb(CB_CHP, 2, ttnn.bfloat16, BF16_TILE, cores), f32(CB_CHR, 2)]  # fmt: skip
        reader_ct = [CB_FP, CB_CC, nq, 2, nc]
        for t in (part, consts):
            reader_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        cfg.dst_full_sync_en = True
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for idx in (CB_FP, CB_CC, CB_FIN, CB_CRS):
            modes[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes
        compute_ct = [CB_FP, CB_CC, CB_FIN, CB_CRS, CB_CH, CB_CHP, nq, nc, CB_CHR]
        kernels = [
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "reader_mhc_fincoef.cpp"), core_ranges=cores,
                                  compile_time_args=reader_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0, 0], config=ttnn.ReaderConfigDescriptor(),
                                  defines=wd + [words_define(2)]),
            _coef_writer(cores, outs, wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "compute_mhc_fincoef.cpp"), core_ranges=cores,
                                  compile_time_args=compute_ct, runtime_args=ttnn.RuntimeArgs(), config=cfg,
                                  defines=wd + [words_define(0)]),
        ]  # fmt: skip
        phash = zlib.crc32(repr(key[:1] + key[2:]).encode()) | (0x6D686345 << 32)
        hit = _PROGRAMS[key] = (kernels, cbs, phash)
    kernels, cbs, phash = hit
    set_args(kernels, [[part, consts], list(outs), None], [rt, rt])
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    program.custom_program_hash = phash
    ttnn.generic_op([part, consts, *outs], program)
    ttnn.deallocate(part)
    return outs


def mhc_coef(ss: ttnn.Tensor, p: ttnn.Tensor, consts: ttnn.Tensor, masks=None, width: int = 0):
    """PreviewLayer._h's tail in one generic_op: ss [1, 1, R, 1] fp32, p [1, 1, R, W <= 32] fp32, consts from
    coef_consts -> (h = p * rsqrt(ss / dim + eps) fp32 [1, 1, R, W], hp = bf16(sigmoid(h * scale + bias) * factor)
    [1, 1, R, W], hr = MHCSinkhorn's logits pad(h[:, 8:24]) * res_scale + res_bias [1, 1, R, 32] fp32, columns 16-31
    zero).
    masks (multi-modality layers): M fp32 [1, 1, R, 1] 0/1 row masks; p [1, 1, R, M * 32] holds one block per modality
    and the kernel first selects as select_rows (sum_m p_m * mask_m, the same fp32 ops); h / hp [1, 1, R, width]."""
    nm = len(masks) if masks is not None else 0
    for t in (ss, p, consts) + tuple(masks or ()):
        assert t.dtype == ttnn.float32 and t.layout == ttnn.TILE_LAYOUT and not t.memory_config().is_sharded()
    rp = p.padded_shape[-2]
    assert p.padded_shape[-1] == TILE * max(1, nm) and ss.padded_shape[-2] == rp and rp % TILE == 0, (
        p.padded_shape, ss.padded_shape)  # fmt: skip
    assert nm in (0, 1, 2, 3) and all(m.padded_shape[-2] == rp for m in masks or ()), nm
    nc = COEF_CONSTS
    assert consts.padded_shape[-1] == nc * TILE, consts.padded_shape
    device = p.device()
    outs = _coef_outputs(p, width if nm else p.shape[-1])
    rt = rp // TILE
    mlist = (list(masks) * 3)[:3] if nm else []
    key = (
        ("coef", id(device))
        + tuple(t.memory_config().buffer_type for t in (ss, p, consts) + outs)
        + ((("sel", nm),) if nm else ())
    )
    hit = _PROGRAMS.get(key)
    if hit is None:
        grid = device.compute_with_storage_grid_size()
        _, cores = _plan(None, grid)
        wd = _work_defines(None, grid)
        f32 = lambda index, tiles: _cb(index, tiles, ttnn.float32, F32_TILE, cores)  # noqa: E731
        cbs = [f32(CB_CIN, 2 * (1 + 2 * nm) if nm else 4), f32(CB_CC, nc), f32(CB_CRS, 2), f32(CB_CH, 2),
               _cb(CB_CHP, 2, ttnn.bfloat16, BF16_TILE, cores), f32(CB_CHR, 2)]  # fmt: skip
        rwd = wd + ([("COEF_SEL", str(nm))] if nm else [])
        reader_ct = [CB_CIN, CB_CC, nc]
        for t in (ss, p, consts) + tuple(mlist):
            reader_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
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
                                  defines=rwd + [words_define(6 if nm else 3)]),
            _coef_writer(cores, outs, wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "compute_mhc_coef.cpp"), core_ranges=cores,
                                  compile_time_args=[CB_CIN, CB_CC, CB_CRS, CB_CH, CB_CHP, nc, CB_CHR],
                                  runtime_args=ttnn.RuntimeArgs(), config=cfg, defines=rwd + [words_define(0)]),
        ]  # fmt: skip
        phash = zlib.crc32(repr(key[:1] + key[2:]).encode()) | (0x6D686344 << 32)
        hit = _PROGRAMS[key] = (kernels, cbs, phash)
    kernels, cbs, phash = hit
    set_args(kernels, [[ss, p, consts, *mlist], list(outs), None], [rt, rt])
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    program.custom_program_hash = phash
    ttnn.generic_op([ss, p, consts, *mlist[:nm], *outs], program)
    return outs
