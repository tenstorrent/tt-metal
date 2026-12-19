# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""The mHC stream mixes of a MAGI-2 preview layer as one `ttnn.generic_op` each (kernels in `kernels/`, after
models/demos/glm53_flash/custom_ops/mhc_post_mix v1, with bf16 io):

    out[t, o, c] = sum_i comb[t, o*n + i] * x[t, i, c]  (+ post[t, o] * y[t, c])

x [1, 1, T, n*C] bf16 (stream i in columns i*C:(i+1)*C), y [1, 1, T, C] bf16, comb [.., T, n_out*n] / post
[.., T, n_out] bf16 (one tile wide), out [1, 1, T, n_out*C] bf16. Every multiply / add is an fp32 SFPU op in the fp32
dest; the result is rounded to bf16 once (round-to-nearest-even, as ttnn.typecast). The work unit is a (token-tile,
column-tile) position, dealt over the compute grid like `split_work_to_cores`; it reads the n stream tiles (+ y) once
and writes the n_out output tiles.

pre-mix: n_out = 1, no y (comb = h_pre); post-mix: n_out = n, y = the sublayer output (comb = h_res row-major,
post = h_post). `mhc_mix_sk` runs the pre mix and the layer's Sinkhorn normalisation side by side in one op.
"""

from __future__ import annotations

import os
import struct
import zlib

import ttnn

KERNEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
TILE = 32
BF16_TILE_BYTES = TILE * TILE * 2
CB_X, CB_Y, CB_RAW, CB_COL, CB_BCAST, CB_OUT = 0, 1, 2, 3, 4, 16
_PLANS: dict[tuple, tuple] = {}


def _plan(total: int, grid) -> tuple[list[tuple[ttnn.CoreCoord, int, int]], ttnn.CoreRangeSet]:
    """(core, start, count) per core, column-major over the grid, the first total % ncores cores one more; and the
    cores as at most two rectangles."""
    key = (total, grid.x, grid.y)
    if key not in _PLANS:
        ncores = min(total, grid.x * grid.y)
        base, rem = divmod(total, ncores)
        work, start = [], 0
        for i in range(ncores):
            count = base + (1 if i < rem else 0)
            work.append((ttnn.CoreCoord(i // grid.y, i % grid.y), start, count))
            start += count
        full_cols, part = divmod(ncores, grid.y)
        ranges = []
        if full_cols:
            ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(full_cols - 1, grid.y - 1)))
        if part:
            ranges.append(ttnn.CoreRange(ttnn.CoreCoord(full_cols, 0), ttnn.CoreCoord(full_cols, part - 1)))
        _PLANS[key] = (work, ttnn.CoreRangeSet(ranges))
    return _PLANS[key]


def _work_defines(total: int, grid) -> list[tuple[str, str]]:
    """The kernels compute their own share of `_plan`'s deal from their logical core coordinates (no per-core runtime
    args: on the 4x8 mesh a generic_op's host time grows with cores x kernels x devices of runtime args)."""
    ncores = min(total, grid.x * grid.y)
    return [("MHC_TOTAL", str(total)), ("MHC_NCORES", str(ncores)), ("MHC_GRID_Y", str(grid.y))]


def _check(name: str, t: ttnn.Tensor) -> None:
    assert t.dtype == ttnn.bfloat16, f"mhc_mix: {name} must be bfloat16 (got {t.dtype})"
    assert t.layout == ttnn.TILE_LAYOUT, f"mhc_mix: {name} must be TILE layout"
    assert not t.memory_config().is_sharded(), f"mhc_mix: {name} must be interleaved"


def mhc_mix(x: ttnn.Tensor, comb: ttnn.Tensor, n: int, y: ttnn.Tensor | None = None,
            post: ttnn.Tensor | None = None, *, n_out: int | None = None, comb_off: int = 0,
            post_off: int = 0) -> ttnn.Tensor:  # fmt: skip
    """See the module docstring. Returns a new [1, 1, T, n_out*C] bf16 tensor in x's memory config (SFPU multiplies
    and adds on operands copied to dest). `n_out` (default comb's width / n) with `comb_off` / `post_off`: the
    coefficients are columns comb_off ... and post_off ... of wider comb / post tensors (one tile wide)."""
    mode = 0
    has_y = y is not None
    if n_out is None:
        n_out = comb.shape[-1] // n
        assert comb.shape[-1] == n_out * n and n_out in (1, n), comb.shape
        assert not has_y or post.shape[-1] == n_out
    assert n_out in (1, n) and comb_off + n_out * n <= comb.shape[-1], (comb.shape, n_out, comb_off)
    assert (post is not None) == has_y and (not has_y or post_off + n_out <= post.shape[-1])
    for name, t in (("x", x), ("comb", comb)) + ((("y", y), ("post", post)) if has_y else ()):
        _check(name, t)
    T, Cn = x.padded_shape[-2], x.padded_shape[-1]
    C = Cn // n
    assert T % TILE == 0 and C % TILE == 0 and Cn == n * C, x.padded_shape
    assert comb.padded_shape[-2] == T and comb.padded_shape[-1] == TILE, comb.padded_shape
    if has_y:
        assert list(y.padded_shape)[-2:] == [T, C], y.padded_shape
        assert post.padded_shape[-2] == T and post.padded_shape[-1] == TILE, post.padded_shape
    y_t = y if has_y else x
    post_t = post if has_y else comb

    device = x.device()
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, x.shape[-2], n_out * C]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, x.memory_config()
    )
    io = [x, y_t, comb, post_t, out] if has_y else [x, comb, out]
    offs = (comb_off, post_off)
    key = (id(device), T, C, n, n_out, has_y, mode) + tuple(t.memory_config().buffer_type for t in io)
    if offs != (0, 0):
        key += offs
    kernels, cbs, phash = _PROGRAMS.get(key) or _build(key, x, y_t, comb, post_t, out, n, n_out, has_y, mode, offs)
    # per launch only the buffer addresses change (common runtime args); a cache hit rewrites them in place
    kernels[0].common_runtime_args = [x.buffer_address(), y_t.buffer_address(), comb.buffer_address(),
                                      post_t.buffer_address()]  # fmt: skip
    kernels[1].common_runtime_args = [out.buffer_address()]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    program.custom_program_hash = phash
    return ttnn.generic_op(io, program)


_PROGRAMS: dict[tuple, tuple] = {}

F32_TILE_BYTES = TILE * TILE * 4
SK_IN_MM, SK_IN_CP, SK_K, SK_A_MM, SK_A_CP, SK_OUT = 0, 1, 2, 3, 4, 16
SK_BATCH = 4  # Sinkhorn units through the steps together
SK_CMP = 5  # the writer's compact-tile scratch (mhc_boundary.mhc_sinkhorn)


def _cores_range(off: int, count: int, grid) -> ttnn.CoreRangeSet:
    """Cores off ... off + count - 1 of the column-major order (core i = (i // grid.y, i % grid.y)) as rectangles."""
    gy, ranges, i, end = grid.y, [], off, off + count
    while i < end:
        x, y = divmod(i, gy)
        if y == 0 and end - i >= gy:
            ncol = (end - i) // gy
            ranges.append(ttnn.CoreRange(ttnn.CoreCoord(x, 0), ttnn.CoreCoord(x + ncol - 1, gy - 1)))
            i += ncol * gy
            continue
        y_end = min(gy, y + (end - i))
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y_end - 1)))
        i += y_end - y
    return ttnn.CoreRangeSet(ranges)


def _split_defines(units: int, ncores: int, off: int, grid) -> tuple[ttnn.CoreRangeSet, list[tuple[str, str]]]:
    """(cores, work defines) of a deal of `units` over at most `ncores` cores starting at core `off` (two programs'
    kernels side by side in one op)."""
    nc = min(units, ncores)
    return _cores_range(off, nc, grid), [("MHC_TOTAL", str(units)), ("MHC_NCORES", str(nc)),
                                          ("MHC_GRID_Y", str(grid.y)), ("MHC_CORE_OFF", str(off))]  # fmt: skip


def _sk_build(device, T, io, iters, eps, split, row_max=False, compact=None):
    """The Sinkhorn kernels of mhc_mix_sk on `split` = (ncores, first core), cached. Work units are half token-tiles
    (16 rows, SFPU ops on one face), SK_BATCH of them per pass through the steps. row_max: the reader makes the row maxima (io's mx slot is unused)."""
    m, col_sum, row_sum, out = io[0], io[-3], io[-2], io[-1]
    key = (
        ("sinkhorn", id(device), T, iters, float(eps)) + tuple(t.memory_config().buffer_type for t in io) + tuple(split)
    )
    if row_max:
        key += ("row_max",)
    if compact is not None:
        key += ("compact", compact.memory_config().buffer_type)
    hit = _PROGRAMS.get(key)
    if hit is None:
        grid = device.compute_with_storage_grid_size()
        cores, wd = _split_defines(2 * (T // TILE), split[0], split[1], grid)
        rwd = wd + ([("SK_ROW_MAX", "1")] if row_max else [])

        def cb(index, tiles, dtype=ttnn.float32, page=F32_TILE_BYTES):
            return ttnn.CBDescriptor(total_size=tiles * page, core_ranges=cores,
                                     format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype,
                                                                                 page_size=page)])  # fmt: skip

        na = max(2, SK_BATCH)
        cbs = [cb(SK_IN_MM, 2), cb(SK_IN_CP, 2), cb(SK_K, 2), cb(SK_A_MM, na), cb(SK_A_CP, na),
               cb(SK_OUT, 2 * SK_BATCH, ttnn.bfloat16, BF16_TILE_BYTES)]  # fmt: skip
        reader_ct = [SK_IN_MM, SK_IN_CP, SK_K]
        for t in (m, col_sum, row_sum):
            reader_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        writer_ct = [SK_OUT] + ttnn.TensorAccessorArgs(out).get_compile_time_args()
        wwd = wd
        if compact is not None:  # the compact h_res tiles too (writer_mhc_sinkhorn.cpp SK_COMPACT)
            writer_ct += ttnn.TensorAccessorArgs(compact).get_compile_time_args() + [SK_CMP]
            cbs.append(cb(SK_CMP, 4, ttnn.bfloat16, BF16_TILE_BYTES))
            wwd = wd + [("SK_COMPACT", "1")]
        compute_ct = [SK_IN_MM, SK_IN_CP, SK_K, SK_A_MM, SK_A_CP, SK_OUT, 2 * iters, f32_bits(eps), SK_BATCH]
        compute_cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        compute_cfg.dst_full_sync_en = True  # 2 fp32 dest tiles per unit of a batch
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for index in (SK_IN_CP, SK_A_CP, SK_IN_MM):
            modes[index] = ttnn.UnpackToDestMode.UnpackToDestFp32
        compute_cfg.unpack_to_dest_mode = modes
        kernels = [
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "reader_mhc_sinkhorn.cpp"), core_ranges=cores,
                                  compile_time_args=reader_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0, 0, 0, 0], config=ttnn.ReaderConfigDescriptor(), defines=rwd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_mhc_sinkhorn.cpp"),
                                  core_ranges=cores, compile_time_args=writer_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0] * (2 if compact is not None else 1),
                                  config=ttnn.WriterConfigDescriptor(), defines=wwd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "compute_mhc_sinkhorn.cpp"), core_ranges=cores,
                                  compile_time_args=compute_ct, runtime_args=ttnn.RuntimeArgs(), config=compute_cfg,
                                  defines=wd),
        ]  # fmt: skip
        phash = zlib.crc32(repr(key[:1] + key[2:]).encode()) | (0x6D686301 << 32)
        hit = _PROGRAMS[key] = (kernels, cbs, phash)
    return hit


def mhc_mix_sk(
    x: ttnn.Tensor,
    comb: ttnn.Tensor,
    n: int,
    h: ttnn.Tensor,
    mx: ttnn.Tensor | None,
    col_sum: ttnn.Tensor,
    row_sum: ttnn.Tensor,
    iters: int,
    eps: float,
    nn: int,
    sk_cores: int,
) -> tuple[ttnn.Tensor, ttnn.Tensor]:
    """The 4-stream pre mix mhc_mix(x, comb, n, n_out=1) and the Sinkhorn normalisation of the layer's h_res as ONE
    op, on disjoint cores (the Sinkhorn on the last `sk_cores` cores, the mix on the others).
    h [.., T, 32] fp32: the Sinkhorn logits (mhc_coef(res=True)), mx [.., T, 1] fp32 their row maxima (None: the
    kernel takes the max of columns 0 ... 15 itself, exact, as MHCSinkhorn.row_max); the Sinkhorn
    computes exp(h - mx), `iters` x (m /= m @ col_sum + eps; m /= m @ row_sum + eps) (ops_magi2.MHCSinkhorn's steps)
    and rounds to bf16. Returns (mix output bf16 [1, 1, T, C], h_res bf16 [.., T, nn])."""
    _check("x", x)
    _check("comb", comb)
    row_max = mx is None
    assert not row_max or nn == 16, nn
    mx = h if row_max else mx
    for name, t in (("h", h), ("mx", mx), ("col_sum", col_sum), ("row_sum", row_sum)):
        assert t.dtype == ttnn.float32 and t.layout == ttnn.TILE_LAYOUT and not t.memory_config().is_sharded(), name
    T, Cn = x.padded_shape[-2], x.padded_shape[-1]
    C = Cn // n
    assert n == 4 and T % TILE == 0 and C % TILE == 0 and Cn == n * C, x.padded_shape
    assert comb.padded_shape[-2] == T and comb.padded_shape[-1] == TILE and comb.shape[-1] >= n, comb.shape
    assert h.padded_shape[-1] == TILE and h.padded_shape[-2] == T and list(mx.padded_shape) == list(h.padded_shape)
    assert mx.memory_config().buffer_type == h.memory_config().buffer_type  # the reader uses h's accessor for mx
    device = x.device()
    grid = device.compute_with_storage_grid_size()
    n_mix = grid.x * grid.y - sk_cores
    assert 0 < n_mix and sk_cores > 0, (sk_cores, grid)
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, x.shape[-2], C]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device,
                                         x.memory_config())  # fmt: skip
    sk_out = ttnn.allocate_tensor_on_device(ttnn.Shape(list(h.shape)[:-1] + [nn]), ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                            device, h.memory_config())  # fmt: skip
    mio = [x, comb, out]
    mkey = (id(device), T, C, n, 1, False, 4) + tuple(t.memory_config().buffer_type for t in mio) + (("split", n_mix),)
    mk, mcbs, mhash = _PROGRAMS.get(mkey) or _build(mkey, x, x, comb, comb, out, n, 1, False, 4, split=(n_mix, 0))
    sio = [h, mx, col_sum, row_sum, sk_out]
    sk, scbs, shash = _sk_build(device, T, sio, iters, eps, split=(sk_cores, n_mix), row_max=row_max)
    mk[0].common_runtime_args = [x.buffer_address(), x.buffer_address(), comb.buffer_address(), comb.buffer_address()]
    mk[1].common_runtime_args = [out.buffer_address()]
    sk[0].common_runtime_args = [h.buffer_address(), col_sum.buffer_address(), row_sum.buffer_address(),
                                 mx.buffer_address()]  # fmt: skip
    sk[1].common_runtime_args = [sk_out.buffer_address()]
    program = ttnn.ProgramDescriptor(kernels=list(mk) + list(sk), semaphores=[], cbs=list(mcbs) + list(scbs))
    program.custom_program_hash = (zlib.crc32(repr((mhash, shash)).encode()) | (0x6D686342 << 32)) & ((1 << 64) - 1)
    ttnn.generic_op([x, comb, h] + ([] if row_max else [mx]) + [col_sum, row_sum, sk_out, out], program)
    return out, sk_out


def f32_bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def _build(key, x, y_t, comb, post_t, out, n, n_out, has_y, mode, offs=(0, 0), split=None):
    """The kernel and CB descriptors of one configuration (everything but the buffer addresses), cached. mode 0: SFPU
    multiplies and adds per term; mode 4: the 4-stream pre mix as one SFPI pass per column tile from a compact
    coefficient tile (the same per-element ops). split = (ncores, first core) (mhc_mix_sk): the deal over those cores.
    """
    device = x.device()
    T, C = x.padded_shape[-2], x.padded_shape[-1] // n
    Ct = C // TILE
    n_coef = n_out * n + (n_out if has_y else 0)
    grid = device.compute_with_storage_grid_size()
    units = (T // TILE) * Ct
    if split:
        cores, wd = _split_defines(units, split[0], split[1], grid)
    else:
        _, cores = _plan(units, grid)
        wd = _work_defines(units, grid)

    def cb(index, tiles):
        return ttnn.CBDescriptor(
            total_size=tiles * BF16_TILE_BYTES,
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=index, data_format=ttnn.bfloat16, page_size=BF16_TILE_BYTES)
            ],
        )

    cbs = [cb(CB_X, 2 * n), cb(CB_Y, 2), cb(CB_RAW, 2), cb(CB_COL, n_coef), cb(CB_BCAST, n_coef), cb(CB_OUT, 2 * n_out)]
    reader_ct = [CB_X, CB_Y, CB_RAW, CB_COL, n, n_out, int(has_y), Ct]
    for t in (x, y_t, comb, post_t):
        reader_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
    reader_defines = wd + [("MHC_COMB_OFF", str(offs[0])), ("MHC_POST_OFF", str(offs[1]))]
    writer_ct = [CB_OUT, n_out, Ct] + ttnn.TensorAccessorArgs(out).get_compile_time_args()
    compute_ct = [CB_X, CB_Y, CB_COL, CB_BCAST, CB_OUT, n, n_out, int(has_y), Ct]
    compute_cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
    if mode == 4:  # 5 fp32 dest slots: full sync
        assert n == 4 and n_out == 1 and not has_y, (n, n_out, has_y)
        compute_cfg.dst_full_sync_en = True
        reader_defines = reader_defines + [("MHC_PRE_V3", "1")]
    kernels = [
        ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "reader_mhc_mix.cpp"), core_ranges=cores,
                              compile_time_args=reader_ct, runtime_args=ttnn.RuntimeArgs(),
                              common_runtime_args=[0, 0, 0, 0], config=ttnn.ReaderConfigDescriptor(),
                              defines=reader_defines),
        ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_mhc_mix.cpp"), core_ranges=cores,
                              compile_time_args=writer_ct, runtime_args=ttnn.RuntimeArgs(), common_runtime_args=[0],
                              config=ttnn.WriterConfigDescriptor(), defines=wd),
        ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "compute_mhc_mix.cpp"), core_ranges=cores,
                              compile_time_args=compute_ct, runtime_args=ttnn.RuntimeArgs(), config=compute_cfg,
                              defines=[("MHC_MODE", str(mode))] + wd),
    ]  # fmt: skip
    # a fixed program hash per configuration (the generic op skips hashing the descriptor); the key's device id
    # and buffer types make it unique among these programs, the prefix among other generic ops
    phash = zlib.crc32(repr(("magi2_mhc_mix",) + key[1:]).encode()) | (0x6D686300 << 32)
    _PROGRAMS[key] = (kernels, cbs, phash)
    return _PROGRAMS[key]



MN_X, MN_RAW, MN_COL, MN_XN, MN_SS, MN_RB, MN_RS, MN_W, MN_FLAG, MN_WRAW, MN_OUT = 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 16


def _mn_build(device, T, C, n, io, mlist, nm, split, inv_dim: float, eps: float):
    """The pre mix + RMSNorm kernels of mhc_mix_norm on `split` = (ncores, first core), cached. A unit is a row
    tile. nm: the norm's modalities (masks mlist, padded to 3) or 0."""
    x, comb, wb, out = io
    ct = C // TILE
    block = next(b for b in (4, 3, 2, 1) if ct % b == 0)  # column tiles per reader barrier
    ab = 3 if ct % 3 == 0 else 1  # column tiles per apply pass (and writer block)
    rtm = mlist[0].padded_shape[-2] // TILE if nm else 1
    key = ("mix_norm", id(device), T, C, n, nm, rtm, f32_bits(inv_dim), f32_bits(eps)) + tuple(
        t.memory_config().buffer_type for t in io + mlist[:1]) + tuple(split)  # fmt: skip
    hit = _PROGRAMS.get(key)
    if hit is None:
        grid = device.compute_with_storage_grid_size()
        cores, wd = _split_defines(T // TILE, split[0], split[1], grid)

        def cb(index, tiles, dtype=ttnn.float32, page=F32_TILE_BYTES):
            return ttnn.CBDescriptor(total_size=tiles * page, core_ranges=cores,
                                     format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype,
                                                                                 page_size=page)])  # fmt: skip

        bf = lambda index, tiles: cb(index, tiles, ttnn.bfloat16, BF16_TILE_BYTES)  # noqa: E731
        cbs = [bf(MN_X, 2 * block * n), bf(MN_RAW, 1), bf(MN_COL, 2), bf(MN_XN, ct), cb(MN_SS, 1), cb(MN_RB, 1),
               cb(MN_RS, 1), cb(MN_W, 2 * ab), cb(MN_FLAG, 2, ttnn.uint32, 32), cb(MN_WRAW, 7),
               bf(MN_OUT, 2 * ab)]  # fmt: skip
        reader_ct = [MN_X, MN_RAW, MN_COL, n, ct, block]
        for t in (x, comb):
            reader_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        writer_ct = [MN_OUT, MN_SS, MN_RB, MN_W, ct, ab, MN_FLAG, MN_WRAW, max(nm, 1), rtm, int(nm > 0)]
        for t in [out, wb] + (mlist if nm else [wb] * 3):
            writer_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        compute_ct = [MN_X, MN_COL, MN_XN, MN_SS, MN_RB, MN_RS, MN_W, MN_OUT, n, ct, f32_bits(inv_dim), f32_bits(eps),
                      MN_FLAG, ab]  # fmt: skip
        cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        cfg.dst_full_sync_en = True  # 8 fp32 dest slots: the sum-of-squares passes
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for index in (MN_RB, MN_RS, MN_W):
            modes[index] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes
        kernels = [
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "reader_mhc_mix_norm.cpp"), core_ranges=cores,
                                  compile_time_args=reader_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0, 0], config=ttnn.ReaderConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_mhc_mix_norm.cpp"), core_ranges=cores,
                                  compile_time_args=writer_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0] * 5, config=ttnn.WriterConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "compute_mhc_mix_norm.cpp"), core_ranges=cores,
                                  compile_time_args=compute_ct, runtime_args=ttnn.RuntimeArgs(), config=cfg,
                                  defines=wd),
        ]  # fmt: skip
        phash = zlib.crc32(repr(key[:1] + key[2:]).encode()) | (0x6D686350 << 32)
        hit = _PROGRAMS[key] = (kernels, cbs, phash)
    return hit


def mhc_mix_norm(x: ttnn.Tensor, comb: ttnn.Tensor, n: int, h: ttnn.Tensor | None, col_sum: ttnn.Tensor,
                 row_sum: ttnn.Tensor, iters: int, eps: float, nn: int, sk_cores: int, wb: ttnn.Tensor,
                 masks: list[ttnn.Tensor] | None = None, *, inv_dim: float,
                 norm_eps: float) -> tuple[ttnn.Tensor, ttnn.Tensor]:  # fmt: skip
    """mhc_mix_sk(x, comb, n, h, None, ...) with the sublayer's RMSNorm of the mix output in the same op: returns
    (norm_apply(m, row_sumsq(m), wb, masks, bf16, inv_dim, norm_eps) for m the pre mix, bit-identical, and h_res bf16
    [.., T, nn]). wb: MultiModalityRMSNorm._weight_bcast() ([1, 1, 32 * M, C] fp32), masks: M fp32 [1, 1, Rm, 1] row
    masks (M > 1) or None. The mix and norm take one row tile per core (all C columns: the row's sum of squares stays
    on the core), the Sinkhorn the last `sk_cores` cores. h None: no Sinkhorn (h_res None), the mix and norm on every
    core."""
    _check("x", x)
    _check("comb", comb)
    nm = len(masks) if masks is not None else 0
    has_sk = h is not None
    for name, t in ((("h", h), ("col_sum", col_sum), ("row_sum", row_sum)) if has_sk else ()) + (("wb", wb),) + tuple(
            (f"mask{i}", m) for i, m in enumerate(masks or ())):  # fmt: skip
        assert t.dtype == ttnn.float32 and t.layout == ttnn.TILE_LAYOUT and not t.memory_config().is_sharded(), name
    T, Cn = x.padded_shape[-2], x.padded_shape[-1]
    C = Cn // n
    assert n == 4 and nn == 16 and T % TILE == 0 and C % TILE == 0 and Cn == n * C, (x.padded_shape, n, nn)
    assert comb.padded_shape[-2] == T and comb.padded_shape[-1] == TILE and comb.shape[-1] >= n, comb.shape
    assert not has_sk or (h.padded_shape[-1] == TILE and h.padded_shape[-2] == T), h.padded_shape
    assert list(wb.padded_shape)[-2:] == [TILE * max(nm, 1), C] and nm in (0, 2, 3), (wb.padded_shape, nm)
    mlist = (list(masks) * 3)[:3] if nm else []
    assert all(m.padded_shape[-2] == mlist[0].padded_shape[-2] for m in mlist)
    assert not nm or (T // TILE) % (mlist[0].padded_shape[-2] // TILE) == 0, (T, mlist[0].padded_shape)
    device = x.device()
    grid = device.compute_with_storage_grid_size()
    n_mix = grid.x * grid.y - (sk_cores if has_sk else 0)
    assert 0 < n_mix and (sk_cores > 0 or not has_sk), (sk_cores, grid)
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, x.shape[-2], C]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device,
                                         x.memory_config())  # fmt: skip
    mk, mcbs, mhash = _mn_build(device, T, C, n, [x, comb, wb, out], mlist, nm, (n_mix, 0), inv_dim, norm_eps)
    mk[0].common_runtime_args = [x.buffer_address(), comb.buffer_address()]
    mk[1].common_runtime_args = [out.buffer_address(), wb.buffer_address()] + [
        t.buffer_address() for t in (mlist if nm else [wb] * 3)]  # fmt: skip
    if not has_sk:
        program = ttnn.ProgramDescriptor(kernels=list(mk), semaphores=[], cbs=list(mcbs))
        program.custom_program_hash = mhash
        ttnn.generic_op([x, comb, wb, *mlist[:nm], out], program)
        return out, None
    sk_out = ttnn.allocate_tensor_on_device(ttnn.Shape(list(h.shape)[:-1] + [nn]), ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                            device, h.memory_config())  # fmt: skip
    sio = [h, h, col_sum, row_sum, sk_out]
    sk, scbs, shash = _sk_build(device, T, sio, iters, eps, split=(sk_cores, n_mix), row_max=True)
    sk[0].common_runtime_args = [h.buffer_address(), col_sum.buffer_address(), row_sum.buffer_address(),
                                 h.buffer_address()]  # fmt: skip
    sk[1].common_runtime_args = [sk_out.buffer_address()]
    program = ttnn.ProgramDescriptor(kernels=list(mk) + list(sk), semaphores=[], cbs=list(mcbs) + list(scbs))
    program.custom_program_hash = (zlib.crc32(repr((mhash, shash)).encode()) | (0x6D686351 << 32)) & ((1 << 64) - 1)
    ttnn.generic_op([x, comb, wb, *mlist[:nm], h, col_sum, row_sum, sk_out, out], program)
    return out, sk_out
