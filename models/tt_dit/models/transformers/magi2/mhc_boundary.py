# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""A MAGI-2 preview layer's mHC sublayer boundary in one generic_op (kernels/*mhc_boundary*.cpp): the post mix of
the finished sublayer, the new streams' statistics, the next sublayer's coefficients, its pre mix and its pre-norm,

    s' = mhc_post_stats(s, h_res, y, post)       -> s' (bf16), partial statistics
    h, hp, hr = mhc_fincoef(partials, consts)    -> h_pre | h_post (bf16), Sinkhorn logits (fp32)
    x = mhc_mix_norm(s', hp, ...)                -> the next sublayer's normed input (bf16)

with the same arithmetic in the same order (bit-identical), the new streams read once (kept in L1 for the pre mix).
The statistics and the norm's sum of squares need whole rows, while a core holds a column chunk of a row tile:
core (q, j) owns chunk q of the row tiles of group j, and each row's leader core (rotating over the group) gathers
the group's partials / pre-mix tiles through L1, sums them in the separate ops' order and sends the row's h_pre and
rs back. The cores run the stages of several rows at once (compute_mhc_boundary.cpp); semaphores count arrivals.
`mhc_sinkhorn` normalises the logits afterwards (mhc_mix_sk's Sinkhorn kernels on every core)."""

from __future__ import annotations

import os
import zlib

import ttnn

from .mhc_mix import KERNEL_DIR, TILE, _plan, _sk_build, f32_bits
from .mhc_stats import COEF_CONSTS, NQ_CHOICES, _cb

F32_TILE, BF16_TILE = TILE * TILE * 4, TILE * TILE * 2
(CB_X, CB_Y, CB_RAW, CB_COL, CB_PHI, CB_SN, CB_BCAST, CB_SKEEP, CB_GP, CB_CC, CB_FIN, CB_CRS, CB_HP, CB_HR, CB_HPRE,
 CB_PCOL, CB_OUT2, CB_PBCAST, CB_XKEEP, CB_XSEND, CB_GX, CB_SS, CB_RB, CB_RSOUT, CB_RS, CB_W, CB_FLAG, CB_MRAW,
 CB_PART, CB_OUTN) = range(30)  # fmt: skip
SEM_GP, SEM_GX, SEM_HP, SEM_RS = 0, 1, 2, 5  # SEM_HP / SEM_RS: 3 each
MIN_GROUP = 4  # a leader's receive buffers are reused after NQ rows; the group cores run at most 3 rows apart

_PROGRAMS: dict[tuple, tuple] = {}


def _group(ct: int, ncores: int) -> tuple[int, int]:
    """(NQ chunks per stream, J groups) as mhc_post_stats's split (its partials' summation order)."""
    nq = next(n for n in NQ_CHOICES if ct % n == 0 and n <= ncores)
    return nq, ncores // nq


def mhc_boundary(s: ttnn.Tensor, h_res: ttnn.Tensor, y: ttnn.Tensor, post: ttnn.Tensor, phi: ttnn.Tensor,
                 consts: ttnn.Tensor, wb: ttnn.Tensor, masks=None, *, post_off: int, inv_dim: float, eps: float,
                 n: int = 4) -> tuple[ttnn.Tensor, ...]:  # fmt: skip
    """s [1, 1, R, n*C] bf16, h_res [.., R, n*n] bf16, y [1, 1, R, C] bf16, post [.., R, >= post_off + n] bf16 (the
    finished sublayer's h_post at post_off), phi [n*C, W <= 32] fp32 (the next sublayer's folded projection), consts
    (coef_consts of the next sublayer), wb [1, 1, 32 * M, C] fp32 (its pre-norm's weight, MultiModalityRMSNorm.
    _weight_bcast), masks: M fp32 [.., R, 1] row masks (M > 1) or None; inv_dim / eps: the pre-norm's.
    Returns (s' bf16 like s, hp [1, 1, R, W] bf16 (h_pre | h_post), hr [1, 1, R, 32] fp32 (the Sinkhorn logits),
    x [1, 1, R, C] bf16 (the next sublayer's normed input))."""
    for name, t in (("s", s), ("h_res", h_res), ("y", y), ("post", post)):
        assert t.dtype == ttnn.bfloat16 and t.layout == ttnn.TILE_LAYOUT, name
        assert not t.memory_config().is_sharded(), name
    for name, t in (("phi", phi), ("consts", consts), ("wb", wb)) + tuple((f"m{i}", m) for i, m in enumerate(masks or ())):
        assert t.dtype == ttnn.float32 and t.layout == ttnn.TILE_LAYOUT and not t.memory_config().is_sharded(), name
    sp, pp = list(s.padded_shape), list(phi.padded_shape)
    rp, k = sp[-2], sp[-1]
    assert k == s.shape[-1] and pp[-2] == k and k % (n * TILE) == 0 and rp % TILE == 0, (sp, pp)
    assert h_res.padded_shape[-2] == rp and h_res.padded_shape[-1] == TILE and h_res.shape[-1] == n * n
    assert post.padded_shape[-2] == rp and post.padded_shape[-1] == TILE and post_off + n <= post.shape[-1]
    assert list(y.padded_shape)[-2:] == [rp, k // n], y.padded_shape
    assert pp[-1] == TILE and n == 4, (pp, n)  # one projection tile; the 4-stream mixes
    assert consts.padded_shape[-1] == COEF_CONSTS * TILE, consts.padded_shape
    rt, ct = rp // TILE, k // (n * TILE)
    nm = len(masks) if masks is not None else 0
    assert list(wb.padded_shape)[-2:] == [TILE * max(nm, 1), k // n] and nm in (0, 2, 3), (wb.padded_shape, nm)
    mlist = (list(masks) * 3)[:3] if nm else []
    rtm = mlist[0].padded_shape[-2] // TILE if nm else 1
    assert not nm or rt % rtm == 0, (rt, rtm)
    device = s.device()
    grid = device.compute_with_storage_grid_size()
    nq, jg = _group(ct, grid.x * grid.y)
    assert nq >= MIN_GROUP, nq
    cc, wt, u = ct // nq, 1, 2
    kc = n * cc
    mem = s.memory_config()
    alloc = lambda shape, dtype: ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dtype, ttnn.TILE_LAYOUT, device,  # noqa: E731
                                                                 mem)  # fmt: skip
    r = s.shape[-2]
    s_new = alloc(list(s.shape), ttnn.bfloat16)
    hp = alloc([1, 1, r, phi.shape[-1]], ttnn.bfloat16)
    hr = alloc([1, 1, r, TILE], ttnn.float32)
    xn = alloc([1, 1, r, k // n], ttnn.bfloat16)
    ins = [s, y, h_res, post, phi, consts, wb] + mlist[:nm]
    outs = [s_new, hp, hr, xn]
    key = ("boundary", id(device), rt, ct, post_off, nm, rtm, f32_bits(inv_dim), f32_bits(eps)) + tuple(
        t.memory_config().buffer_type for t in ins + outs)  # fmt: skip
    hit = _PROGRAMS.get(key)
    if hit is None:
        _, cores = _plan(nq * jg, grid)
        wd = [("MHC_GRID_Y", str(grid.y))]
        n_coef = n * n + n
        bf = lambda index, tiles: _cb(index, tiles, ttnn.bfloat16, BF16_TILE, cores)  # noqa: E731
        f32 = lambda index, tiles: _cb(index, tiles, ttnn.float32, F32_TILE, cores)  # noqa: E731
        cbs = [bf(CB_X, 2 * cc * n), bf(CB_Y, 2 * cc), bf(CB_RAW, 2), bf(CB_COL, n_coef), f32(CB_PHI, kc * wt),
               bf(CB_SN, kc), bf(CB_BCAST, n_coef), bf(CB_SKEEP, 3 * kc), f32(CB_GP, nq * u), f32(CB_CC, COEF_CONSTS),
               f32(CB_FIN, 2), f32(CB_CRS, 2), bf(CB_HP, 2), f32(CB_HR, 2), bf(CB_HPRE, 3), bf(CB_PCOL, n),
               bf(CB_OUT2, 2 * n * cc), bf(CB_PBCAST, n), bf(CB_XKEEP, 3 * cc), bf(CB_XSEND, 2 * cc), bf(CB_GX, ct),
               f32(CB_SS, 1), f32(CB_RB, 1), f32(CB_RSOUT, 1), f32(CB_RS, 3), f32(CB_W, 2),
               _cb(CB_FLAG, 2, ttnn.uint32, 32, cores), f32(CB_MRAW, 7), f32(CB_PART, 2 * u),
               bf(CB_OUTN, 2 * cc)]  # fmt: skip
        reader_ct = [CB_X, CB_Y, CB_RAW, CB_COL, CB_PHI, n, ct, cc, wt, rt, jg, post_off, nq, CB_CC, COEF_CONSTS,
                     CB_GP, CB_HPRE, CB_PCOL, CB_GX, CB_RS, CB_FLAG, CB_W, CB_MRAW, max(nm, 1), rtm, int(nm > 0),
                     SEM_GP, SEM_GX, SEM_HP, SEM_RS]  # fmt: skip
        for t in [s, y, h_res, post, phi, consts, wb] + (mlist if nm else [wb] * 3):
            reader_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        writer_ct = [CB_OUT2, CB_PART, CB_GP, CB_HP, CB_HR, CB_HPRE, CB_XSEND, CB_GX, CB_SS, CB_RB, CB_RSOUT, CB_RS,
                     CB_OUTN, n, ct, cc, wt, rt, jg, nq, SEM_GP, SEM_GX, SEM_HP, SEM_RS]  # fmt: skip
        for t in outs[:1] + outs[1:]:
            writer_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        compute_ct = [CB_X, CB_Y, CB_COL, CB_PHI, CB_SN, CB_OUT2, CB_PART, n, cc, wt, jg, CB_BCAST, CB_SKEEP, nq,
                      CB_GP, CB_CC, CB_FIN, CB_CRS, CB_HP, CB_HR, COEF_CONSTS, CB_PCOL, CB_PBCAST, CB_XKEEP, CB_XSEND,
                      CB_GX, ct, CB_SS, CB_RB, CB_RSOUT, f32_bits(inv_dim), f32_bits(eps), CB_RS, CB_W, CB_FLAG,
                      CB_OUTN, rt]  # fmt: skip
        cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for index in (CB_GP, CB_CC, CB_FIN, CB_CRS, CB_RB, CB_RS, CB_W):
            modes[index] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in range(SEM_RS + 3)]
        kernels = [
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "reader_mhc_boundary.cpp"), core_ranges=cores,
                                  compile_time_args=reader_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0] * 10, config=ttnn.ReaderConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_mhc_boundary.cpp"), core_ranges=cores,
                                  compile_time_args=writer_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0] * 4, config=ttnn.WriterConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "compute_mhc_boundary.cpp"),
                                  core_ranges=cores, compile_time_args=compute_ct, runtime_args=ttnn.RuntimeArgs(),
                                  config=cfg, defines=wd),
        ]  # fmt: skip
        phash = zlib.crc32(repr(key[:1] + key[2:]).encode()) | (0x6D686360 << 32)
        hit = _PROGRAMS[key] = (kernels, cbs, sems, phash)
    kernels, cbs, sems, phash = hit
    kernels[0].common_runtime_args = [t.buffer_address() for t in (s, y, h_res, post, phi, consts, wb)] + [
        t.buffer_address() for t in (mlist if nm else [wb] * 3)]  # fmt: skip
    kernels[1].common_runtime_args = [t.buffer_address() for t in outs]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
    program.custom_program_hash = phash
    ttnn.generic_op(ins + outs, program)
    return s_new, hp, hr, xn


def mhc_sinkhorn(hr: ttnn.Tensor, sk) -> ttnn.Tensor:
    """The Sinkhorn normalisation of the logits hr [.., R, 32] fp32 (mhc_boundary's / mhc_coef's) with an
    ops_magi2.MHCSinkhorn's constants, as mhc_mix_sk's (row maxima made in the kernel): h_res bf16 [.., R, 16], on
    every core."""
    assert hr.dtype == ttnn.float32 and hr.padded_shape[-1] == TILE and sk.n * sk.n == 16
    device = hr.device()
    grid = device.compute_with_storage_grid_size()
    out = ttnn.allocate_tensor_on_device(ttnn.Shape(list(hr.shape)[:-1] + [16]), ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                         device, hr.memory_config())  # fmt: skip
    T = hr.padded_shape[-2]
    sio = [hr, hr, sk.col_sum, sk.row_sum, out]
    kernels, cbs, shash = _sk_build(device, T, sio, sk.num_iters, sk.eps, split=(grid.x * grid.y, 0), row_max=True)
    kernels[0].common_runtime_args = [hr.buffer_address(), sk.col_sum.buffer_address(), sk.row_sum.buffer_address(),
                                      hr.buffer_address()]  # fmt: skip
    kernels[1].common_runtime_args = [out.buffer_address()]
    program = ttnn.ProgramDescriptor(kernels=list(kernels), semaphores=[], cbs=list(cbs))
    program.custom_program_hash = (shash ^ (0x6D686361 << 32)) & ((1 << 64) - 1)
    ttnn.generic_op([hr, sk.col_sum, sk.row_sum, out], program)
    return out
