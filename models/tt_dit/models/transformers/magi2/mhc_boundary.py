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
rs back; it also reads the row's compact coefficient tiles from DRAM once (an iteration ahead) and sends them to the
group. The cores run the stages of several rows at once (compute_mhc_boundary.cpp); semaphores count arrivals.
The mixes run as SFPI passes from compact coefficient tiles (per row tile: h_res rows 0..3 and h_post, element (t, c)
= coefficient 2 (c / 16) + c % 2 of row t): `mhc_compact` makes them from h_res / hp, or the previous boundary
(h_post) and `mhc_sinkhorn` (h_res) do, which normalises the logits afterwards (mhc_mix_sk's Sinkhorn kernels on every
core)."""

from __future__ import annotations

import os
import zlib

import ttnn

from .mhc_mix import KERNEL_DIR, TILE, _plan, _sk_build, _work_defines, f32_bits
from .mhc_stats import COEF_CONSTS, NQ_CHOICES, _cb

F32_TILE, BF16_TILE = TILE * TILE * 4, TILE * TILE * 2
(CB_X, CB_Y, CB_RAW, CB_COL, CB_PHI, CB_SN, CB_SEL, CB_SKEEP, CB_GP, CB_CC, CB_FIN, CB_CRS, CB_HP, CB_HR, CB_HPRE,
 CB_PCOL, CB_OUT2, _CB_UNUSED2, CB_XKEEP, CB_XSEND, CB_GX, CB_SS, CB_RB, CB_RSOUT, CB_RS, CB_W, CB_FLAG, CB_MRAW,
 CB_PART, CB_OUTN) = range(30)  # fmt: skip
SEM_GP, SEM_GX, SEM_HP, SEM_RS, SEM_COL = 0, 1, 2, 5, 8  # SEM_HP / SEM_RS: 3 each, SEM_COL: COL_SLOTS
COL_SLOTS = 4  # CB_COL rows: a row's slot is overwritten 4 rows later (reader_mhc_boundary.cpp, at least 4)
CB_SK_IN_MM, CB_SK_IN_CP, CB_SK_K, CB_SK_A_MM, CB_SK_A_CP, CB_SK_OUT = range(30, 36)  # mhc_boundary(sk=...)
MIN_GROUP = 4  # a leader's receive buffers are reused after NQ rows; the group cores run at most 3 rows apart

_PROGRAMS: dict[tuple, tuple] = {}


def _group(ct: int, ncores: int) -> tuple[int, int]:
    """(NQ chunks per stream, J groups) as mhc_post_stats's split (its partials' summation order)."""
    nq = next(n for n in NQ_CHOICES if ct % n == 0 and n <= ncores)
    return nq, ncores // nq


def _compact_shape(r: int, n: int) -> list[int]:
    return [1, 1, r, (n + 1) * TILE]


def mhc_compact(h_res: ttnn.Tensor, post: ttnn.Tensor, *, post_off: int, n: int = 4) -> ttnn.Tensor:
    """The post mix's coefficients as compact tiles (kernels/dm_mhc_compact.cpp): h_res [.., R, n*n] bf16, post
    [.., R, >= post_off + n] bf16 -> hc [1, 1, R, (n + 1) * 32] bf16, row tile r's tile k < n = h_res row k, tile n =
    h_post (post columns post_off ...), element (t, c) = coefficient 2 (c / 16) + c % 2 of row t."""
    for name, t in (("h_res", h_res), ("post", post)):
        assert t.dtype == ttnn.bfloat16 and t.layout == ttnn.TILE_LAYOUT and not t.memory_config().is_sharded(), name
        assert t.padded_shape[-1] == TILE, (name, t.padded_shape)
    assert n == 4 and h_res.shape[-1] == n * n and post_off % 4 == 0 and post_off + n <= 16, (h_res.shape, post_off)
    rp = h_res.padded_shape[-2]
    assert post.padded_shape[-2] == rp
    device = h_res.device()
    hc = ttnn.allocate_tensor_on_device(ttnn.Shape(_compact_shape(h_res.shape[-2], n)), ttnn.bfloat16,
                                        ttnn.TILE_LAYOUT, device, h_res.memory_config())  # fmt: skip
    rt = rp // TILE
    key = ("compact", id(device), rt, post_off) + tuple(t.memory_config().buffer_type for t in (h_res, post, hc))
    hit = _PROGRAMS.get(key)
    if hit is None:
        grid = device.compute_with_storage_grid_size()
        _, cores = _plan(rt, grid)
        ct = [0, n, post_off]
        for t in (h_res, post, hc):
            ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        kernels = [ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "dm_mhc_compact.cpp"),
                                         core_ranges=cores, compile_time_args=ct, runtime_args=ttnn.RuntimeArgs(),
                                         common_runtime_args=[0, 0, 0], config=ttnn.ReaderConfigDescriptor(),
                                         defines=_work_defines(rt, grid))]  # fmt: skip
        cbs = [_cb(0, 3 + n, ttnn.bfloat16, BF16_TILE, cores)]
        phash = zlib.crc32(repr(key[:1] + key[2:]).encode()) | (0x6D686362 << 32)
        hit = _PROGRAMS[key] = (kernels, cbs, phash)
    kernels, cbs, phash = hit
    kernels[0].common_runtime_args = [h_res.buffer_address(), post.buffer_address(), hc.buffer_address()]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    program.custom_program_hash = phash
    ttnn.generic_op([h_res, post, hc], program)
    return hc


def mhc_row_codes(masks) -> ttnn.Tensor:
    """The rows' modality codes of M fp32 [1, 1, R, 1] row masks (kernels/dm_mhc_codes.cpp): uint32 row-major [RT, 32],
    row t of row tile r = the last k with masks[k] nonzero there, M for none (norm_apply's rule)."""
    masks = list(masks)
    nm = len(masks)
    assert nm in (2, 3), nm
    for m in masks:
        assert m.dtype == ttnn.float32 and m.layout == ttnn.TILE_LAYOUT and not m.memory_config().is_sharded()
    rt = masks[0].padded_shape[-2] // TILE
    assert all(m.padded_shape[-2] == rt * TILE for m in masks)
    device = masks[0].device()
    codes = ttnn.allocate_tensor_on_device(ttnn.Shape([rt, TILE]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, device,
                                           masks[0].memory_config())  # fmt: skip
    mlist = (masks * 3)[:3]
    key = ("codes", id(device), rt, nm) + tuple(t.memory_config().buffer_type for t in (mlist[0], codes))
    hit = _PROGRAMS.get(key)
    if hit is None:
        grid = device.compute_with_storage_grid_size()
        _, cores = _plan(rt, grid)
        ct = [0, nm]
        for t in mlist + [codes]:
            ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        kernels = [ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "dm_mhc_codes.cpp"), core_ranges=cores,
                                         compile_time_args=ct, runtime_args=ttnn.RuntimeArgs(),
                                         common_runtime_args=[0] * 4, config=ttnn.ReaderConfigDescriptor(),
                                         defines=_work_defines(rt, grid))]  # fmt: skip
        cbs = [_cb(0, nm + 1, ttnn.float32, F32_TILE, cores)]
        phash = zlib.crc32(repr(key[:1] + key[2:]).encode()) | (0x6D686363 << 32)
        hit = _PROGRAMS[key] = (kernels, cbs, phash)
    kernels, cbs, phash = hit
    kernels[0].common_runtime_args = [t.buffer_address() for t in mlist + [codes]]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    program.custom_program_hash = phash
    ttnn.generic_op(masks + [codes], program)
    return codes


def mhc_boundary(s: ttnn.Tensor, hc: ttnn.Tensor, y: ttnn.Tensor, phi: ttnn.Tensor, consts: ttnn.Tensor,
                 wb: ttnn.Tensor, codes: ttnn.Tensor | None = None, *, inv_dim: float, eps: float, n: int = 4,
                 post_off: int = 4, sk=None) -> tuple[ttnn.Tensor, ...]:  # fmt: skip
    """s [1, 1, R, n*C] bf16, hc [1, 1, R, (n + 1) * 32] bf16 (the finished sublayer's h_res / h_post as compact
    tiles: mhc_compact, or the previous mhc_boundary + mhc_sinkhorn), y [1, 1, R, C] bf16, phi [n*C, W <= 32] fp32
    (the next sublayer's folded projection; with an M-modality mHC norm [n*C, M * 32], one 32-column block per
    modality, the rows' blocks selected as mhc_coef(masks=...) by `codes`, which must then be given: one-hot masks),
    consts (coef_consts of the next sublayer), wb [1, 1, 32 * M, C] fp32
    (its pre-norm's weight, MultiModalityRMSNorm._weight_bcast), codes: the rows' modality codes (mhc_row_codes of its
    M > 1 masks) or None;
    inv_dim / eps: the pre-norm's; post_off: h_post's columns in hp.
    Returns (s' bf16 like s, hp [1, 1, R, W] bf16 (h_pre | h_post; W = 2 n + n n with M blocks), hr [1, 1, R, 32]
    fp32 (the Sinkhorn logits), x [1, 1, R, C] bf16 (the next sublayer's normed input), hc' (the next boundary's
    compact coefficients: h_post written here, the h_res tiles by mhc_sinkhorn(hr, sk, hc')).
    sk (the next sublayer's ops_magi2.MHCSinkhorn): the Sinkhorn inside this op instead, on each row's leader core,
    its steps spread over the leader's next iterations (compute_mhc_boundary.cpp MHC_B_SK, mhc_sinkhorn's arithmetic):
    the third output is h_res bf16 [1, 1, R, 16] (as mhc_sinkhorn(hr, sk)), hc' complete, the logits not written."""
    for name, t in (("s", s), ("hc", hc), ("y", y)):
        assert t.dtype == ttnn.bfloat16 and t.layout == ttnn.TILE_LAYOUT, name
        assert not t.memory_config().is_sharded(), name
    for name, t in (("phi", phi), ("consts", consts), ("wb", wb)):
        assert t.dtype == ttnn.float32 and t.layout == ttnn.TILE_LAYOUT and not t.memory_config().is_sharded(), name
    sp, pp = list(s.padded_shape), list(phi.padded_shape)
    rp, k = sp[-2], sp[-1]
    assert k == s.shape[-1] and pp[-2] == k and k % (n * TILE) == 0 and rp % TILE == 0, (sp, pp)
    assert list(hc.padded_shape)[-2:] == [rp, (n + 1) * TILE], hc.padded_shape
    assert list(y.padded_shape)[-2:] == [rp, k // n], y.padded_shape
    assert pp[-1] % TILE == 0 and n == 4 and post_off % 4 == 0 and post_off + n <= 16, (pp, n, post_off)
    assert consts.padded_shape[-1] == COEF_CONSTS * TILE, consts.padded_shape
    rt, ct = rp // TILE, k // (n * TILE)
    nm = wb.padded_shape[-2] // TILE if codes is not None else 0
    assert list(wb.padded_shape)[-2:] == [TILE * max(nm, 1), k // n] and nm in (0, 2, 3), (wb.padded_shape, nm)
    assert codes is None or (codes.dtype == ttnn.uint32 and codes.layout == ttnn.ROW_MAJOR_LAYOUT)
    mlist = [codes] if nm else []
    rtm = codes.shape[0] if nm else 1
    assert not nm or rt % rtm == 0, (rt, rtm)
    wt = pp[-1] // TILE  # projection tiles: 1, or one per modality of the mHC norm (selected per row by the codes)
    assert wt == 1 or wt == nm, (pp, nm)
    device = s.device()
    grid = device.compute_with_storage_grid_size()
    nq, jg = _group(ct, grid.x * grid.y)
    assert nq >= MIN_GROUP, nq
    cc, u = ct // nq, 2
    kc = n * cc
    mem = s.memory_config()
    def alloc(shape, dtype):
        return ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dtype, ttnn.TILE_LAYOUT, device, mem)

    r = s.shape[-2]
    s_new = alloc(list(s.shape), ttnn.bfloat16)
    hp = alloc([1, 1, r, phi.shape[-1] if wt == 1 else 2 * n + n * n], ttnn.bfloat16)
    if sk is not None:
        assert sk.n == n and sk.col_sum.dtype == ttnn.float32 and sk.row_sum.dtype == ttnn.float32
        hr = alloc([1, 1, r, n * n], ttnn.bfloat16)  # h_res
    else:
        hr = alloc([1, 1, r, TILE], ttnn.float32)
    xn = alloc([1, 1, r, k // n], ttnn.bfloat16)
    hc_next = alloc(_compact_shape(r, n), ttnn.bfloat16)
    ks = [sk.col_sum, sk.row_sum] if sk is not None else []
    ins = [s, y, hc, phi, consts, wb] + mlist + ks
    outs = [s_new, hp, hr, xn, hc_next]
    key = ("boundary", id(device), rt, ct, wt, post_off, nm, rtm, f32_bits(inv_dim), f32_bits(eps)) + tuple(
        t.memory_config().buffer_type for t in ins + outs)  # fmt: skip
    if sk is not None:
        key += ("sk", sk.num_iters, f32_bits(sk.eps))
    hit = _PROGRAMS.get(key)
    if hit is None:
        _, cores = _plan(nq * jg, grid)
        wd = [("MHC_GRID_Y", str(grid.y))] + ([("MHC_B_SK", "1")] if sk is not None else [])
        bf = lambda index, tiles: _cb(index, tiles, ttnn.bfloat16, BF16_TILE, cores)  # noqa: E731
        f32 = lambda index, tiles: _cb(index, tiles, ttnn.float32, F32_TILE, cores)  # noqa: E731
        cbs = [bf(CB_X, 2 * cc * n), bf(CB_Y, 2 * cc), bf(CB_RAW, 2), bf(CB_COL, COL_SLOTS * (n + 1)),
               f32(CB_PHI, kc * wt), bf(CB_SN, kc), bf(CB_SKEEP, 3 * kc), f32(CB_GP, nq * u), f32(CB_CC, COEF_CONSTS), f32(CB_FIN, 2),
               f32(CB_CRS, 2), bf(CB_HP, 2), f32(CB_HR, 2), bf(CB_HPRE, 3), bf(CB_PCOL, 2), bf(CB_OUT2, 2 * n * cc),
               bf(CB_XKEEP, 3 * cc), bf(CB_XSEND, 2 * cc), bf(CB_GX, ct), f32(CB_SS, 1), f32(CB_RB, 1),
               f32(CB_RSOUT, 1), f32(CB_RS, 3), f32(CB_W, 2 * cc), _cb(CB_FLAG, 2, ttnn.uint32, 32, cores),
               f32(CB_MRAW, 7), f32(CB_PART, 2 * u), bf(CB_OUTN, 2 * cc)]  # fmt: skip
        if wt > 1:  # the rows' modality masks (column 0) for the projection's selection
            cbs.append(f32(CB_SEL, 2 * wt))
        if sk is not None:  # the leader's Sinkhorn (two half token-tiles in flight; mhc_mix._sk_build's CBs)
            cbs += [f32(CB_SK_IN_MM, 2), f32(CB_SK_IN_CP, 2), f32(CB_SK_K, 2), f32(CB_SK_A_MM, 2),
                    f32(CB_SK_A_CP, 2), bf(CB_SK_OUT, 2)]  # fmt: skip
        reader_ct = [CB_X, CB_Y, CB_SEL, CB_COL, CB_PHI, n, ct, cc, wt, rt, jg, SEM_COL, nq, CB_CC, COEF_CONSTS,
                     CB_GP, CB_HPRE, CB_PCOL, CB_GX, CB_RS, CB_FLAG, CB_W, CB_MRAW, max(nm, 1), rtm, int(nm > 0),
                     SEM_GP, SEM_GX, SEM_HP, SEM_RS]  # fmt: skip
        for t in [s, y, hc, phi, consts, wb] + (mlist if nm else [wb]):
            reader_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        if sk is not None:
            reader_ct += [CB_SK_K]
            for t in ks:
                reader_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        writer_ct = [CB_OUT2, CB_PART, CB_GP, CB_HP, CB_HR, CB_HPRE, CB_XSEND, CB_GX, CB_SS, CB_RB, CB_RSOUT, CB_RS,
                     CB_OUTN, n, ct, cc, u, rt, jg, nq, SEM_GP, SEM_GX, SEM_HP, SEM_RS]  # fmt: skip
        for t in outs[:4] + [hc_next]:
            writer_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        writer_ct += [CB_RAW, post_off]
        if sk is not None:
            writer_ct += [CB_SK_IN_MM, CB_SK_IN_CP, CB_SK_OUT]
        compute_ct = [CB_X, CB_Y, CB_COL, CB_PHI, CB_SN, CB_OUT2, CB_PART, n, cc, wt, jg, CB_SEL, CB_SKEEP, nq,
                      CB_GP, CB_CC, CB_FIN, CB_CRS, CB_HP, CB_HR, COEF_CONSTS, CB_PCOL, 0, CB_XKEEP, CB_XSEND,
                      CB_GX, ct, CB_SS, CB_RB, CB_RSOUT, f32_bits(inv_dim), f32_bits(eps), CB_RS, CB_W, CB_FLAG,
                      CB_OUTN, rt]  # fmt: skip
        if sk is not None:
            compute_ct += [CB_SK_IN_MM, CB_SK_IN_CP, CB_SK_K, CB_SK_A_MM, CB_SK_A_CP, CB_SK_OUT, 2 * sk.num_iters,
                           f32_bits(sk.eps)]  # fmt: skip
        cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        cfg.dst_full_sync_en = True  # 8 fp32 dest tiles: the SFPI post / pre mixes
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for index in (CB_GP, CB_CC, CB_FIN, CB_CRS, CB_RB, CB_RS, CB_W, CB_SEL) + (
                (CB_SK_IN_MM, CB_SK_IN_CP, CB_SK_A_CP) if sk is not None else ()):  # fmt: skip
            modes[index] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in range(SEM_COL + COL_SLOTS)]
        kernels = [
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "reader_mhc_boundary.cpp"), core_ranges=cores,
                                  compile_time_args=reader_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0] * (7 + len(ks)), config=ttnn.ReaderConfigDescriptor(),
                                  defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_mhc_boundary.cpp"), core_ranges=cores,
                                  compile_time_args=writer_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0] * 5, config=ttnn.WriterConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "compute_mhc_boundary.cpp"),
                                  core_ranges=cores, compile_time_args=compute_ct, runtime_args=ttnn.RuntimeArgs(),
                                  config=cfg, defines=wd),
        ]  # fmt: skip
        phash = zlib.crc32(repr(key[:1] + key[2:]).encode()) | (0x6D686360 << 32)
        hit = _PROGRAMS[key] = (kernels, cbs, sems, phash)
    kernels, cbs, sems, phash = hit
    kernels[0].common_runtime_args = [t.buffer_address() for t in (s, y, hc, phi, consts, wb)] + [
        (mlist[0] if nm else wb).buffer_address()] + [t.buffer_address() for t in ks]  # fmt: skip
    kernels[1].common_runtime_args = [t.buffer_address() for t in outs]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
    program.custom_program_hash = phash
    ttnn.generic_op(ins + outs, program)
    return s_new, hp, hr, xn, hc_next


def mhc_sinkhorn(hr: ttnn.Tensor, sk, hc: ttnn.Tensor | None = None) -> ttnn.Tensor:
    """The Sinkhorn normalisation of the logits hr [.., R, 32] fp32 (mhc_boundary's / mhc_coef's) with an
    ops_magi2.MHCSinkhorn's constants, as mhc_mix_sk's (row maxima made in the kernel): h_res bf16 [.., R, 16], on
    every core; with hc (mhc_boundary's hc') also its compact h_res tiles."""
    assert hr.dtype == ttnn.float32 and hr.padded_shape[-1] == TILE and sk.n * sk.n == 16
    device = hr.device()
    grid = device.compute_with_storage_grid_size()
    out = ttnn.allocate_tensor_on_device(ttnn.Shape(list(hr.shape)[:-1] + [16]), ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                         device, hr.memory_config())  # fmt: skip
    T = hr.padded_shape[-2]
    sio = [hr, hr, sk.col_sum, sk.row_sum, out]
    kernels, cbs, shash = _sk_build(device, T, sio, sk.num_iters, sk.eps, split=(grid.x * grid.y, 0), row_max=True,
                                    compact=hc)  # fmt: skip
    kernels[0].common_runtime_args = [hr.buffer_address(), sk.col_sum.buffer_address(), sk.row_sum.buffer_address(),
                                      hr.buffer_address()]  # fmt: skip
    kernels[1].common_runtime_args = [out.buffer_address()] + ([hc.buffer_address()] if hc is not None else [])
    program = ttnn.ProgramDescriptor(kernels=list(kernels), semaphores=[], cbs=list(cbs))
    program.custom_program_hash = (shash ^ (0x6D686361 << 32)) & ((1 << 64) - 1)
    ttnn.generic_op([hr, sk.col_sum, sk.row_sum] + ([hc] if hc is not None else []) + [out], program)
    return out
