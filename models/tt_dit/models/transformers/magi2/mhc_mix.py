# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""The mHC stream mixes of a MAGI-2 preview layer as one `ttnn.generic_op` each (kernels in `mhc_kernels/`, after
models/demos/glm53_flash/custom_ops/mhc_post_mix v1, with bf16 io):

    out[t, o, c] = sum_i comb[t, o*n + i] * x[t, i, c]  (+ post[t, o] * y[t, c])

x [1, 1, T, n*C] bf16 (stream i in columns i*C:(i+1)*C), y [1, 1, T, C] bf16, comb [.., T, n_out*n] / post
[.., T, n_out] bf16 (one tile wide), out [1, 1, T, n_out*C] bf16. Every multiply / add is an fp32 SFPU op in the fp32
dest; the result is rounded to bf16 once (round-to-nearest-even, as ttnn.typecast). The work unit is a (token-tile,
column-tile) position, dealt over the compute grid like `split_work_to_cores`; it reads the n stream tiles (+ y) once
and writes the n_out output tiles.

pre-mix: n_out = 1, no y (comb = h_pre); post-mix: n_out = n, y = the sublayer output (comb = h_res row-major,
post = h_post).
"""

from __future__ import annotations

import os
import struct
import zlib

import ttnn

KERNEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mhc_kernels")
TILE = 32
BF16_TILE_BYTES = TILE * TILE * 2
CB_X, CB_Y, CB_RAW, CB_COL, CB_BCAST, CB_OUT = 0, 1, 2, 3, 4, 16
MODE = int(os.environ.get("MAGI2_MHC_MODE", "0"))
# The mixes' default mode, read per call. Mode 2 (FPU column-broadcast products into fresh dest tiles, then mode 0's
# SFPU adds) is NOT bit-identical to mode 0 (job 250941: 64 / 1248 differing values of 2.9M, up to 1 bf16 ulp), so
# it is opt-in (MAGI2_MHC_MIX2=1); post mix 0.26 -> 0.20 ms there.
MIX = {"mode": 2 if os.environ.get("MAGI2_MHC_MIX2", "0") == "1" else MODE,
       # a25: mode 0's terms acc + c * x as one SFPU addcmul each (mode 3 here, MHC_FMA in mhc_post_stats). c and x
       # are bf16, so c * x is exact in fp32 and both round acc + c * x once: bit-identical by construction, checked
       # bitwise against mode 0 on the first call per shape (_FMA_CHECKED; off for good if they differ).
       # MAGI2_MIX_FMA=1; toggled by the pass A/B (MAGI2_AB=mixfma).
       "fma": os.environ.get("MAGI2_MIX_FMA", "0") == "1",
       # a42 "mixrb": positions per read barrier (rb) / write barrier (wb) in the mix kernels (data movement only;
       # MAGI2_MIX_RB / MAGI2_MIX_WB, 0 = one per position as before)
       "rb": int(os.environ.get("MAGI2_MIX_RB", "0")), "wb": int(os.environ.get("MAGI2_MIX_WB", "0"))}
_BAD_MODES: set = set()
_FMA_CHECKED: dict = {}  # (shape, n_out, has y, offsets) -> mode 3 was bitwise mode 0 on the first call


def _bitwise_equal(a: ttnn.Tensor, b: ttnn.Tensor) -> bool:
    """a and b (bf16, same shape) bitwise equal on the first device (as the other first-call self-checks)."""
    import torch

    ta, tb = (ttnn.to_torch(ttnn.get_device_tensors(t)[0]) for t in (a, b))
    return list(ta.shape) == list(tb.shape) and bool((ta.view(torch.int16) == tb.view(torch.int16)).all())


def _mix_fma(x, comb, n, y, post, n_out, comb_off, post_off) -> ttnn.Tensor | None:
    """mhc_mix in mode 3, checked bitwise against mode 0 on the first call per configuration. None: not used."""
    from loguru import logger

    try:
        out = mhc_mix(x, comb, n, y, post, 3, n_out=n_out, comb_off=comb_off, post_off=post_off)
        key = (tuple(x.padded_shape), n_out, y is not None, comb_off, post_off)
        if key not in _FMA_CHECKED:
            ref = mhc_mix(x, comb, n, y, post, 0, n_out=n_out, comb_off=comb_off, post_off=post_off)
            same = _bitwise_equal(out, ref)
            _FMA_CHECKED[key] = same
            logger.info(f"mhc_mix fma self-check {key}: bitwise equal to mode 0: {same}")
            if not same:
                MIX["fma"] = False
                ttnn.deallocate(out)
                return ref
            ttnn.deallocate(ref)
        return out
    except Exception as e:  # noqa: BLE001 - e.g. a kernel build error: mode 0 from then on
        _BAD_MODES.add(3)
        MIX["fma"] = False
        logger.warning(f"mhc_mix fma (mode 3) failed, using mode 0: {type(e).__name__}: {e}")
        return None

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
            post: ttnn.Tensor | None = None, mode: int | None = None, *, n_out: int | None = None, comb_off: int = 0,
            post_off: int = 0) -> ttnn.Tensor:  # fmt: skip
    """See the module docstring. Returns a new [1, 1, T, n_out*C] bf16 tensor in x's memory config. `mode`: 0 SFPU
    multiplies and adds (operands copied to dest), 1 FPU column-broadcast multiply-accumulate into dest, 2 exact FPU
    products then mode 0's SFPU adds (bit-identical to 0); None = MIX["mode"].
    `n_out` (default comb's width / n) with `comb_off` / `post_off`: the coefficients are columns comb_off ... and
    post_off ... of wider comb / post tensors (one tile wide)."""
    if mode is None:
        mode = MIX["mode"]
        if mode in _BAD_MODES:
            mode = MODE
        elif mode != MODE:
            try:
                return mhc_mix(x, comb, n, y, post, mode, n_out=n_out, comb_off=comb_off, post_off=post_off)
            except Exception as e:  # noqa: BLE001 - e.g. a kernel build error: MAGI2_MHC_MODE from then on
                _BAD_MODES.add(mode)
                from loguru import logger

                logger.warning(f"mhc_mix mode {mode} failed, using mode {MODE}: {type(e).__name__}: {e}")
                mode = MODE
        if mode == 0 and MIX["fma"] and 3 not in _BAD_MODES:
            got = _mix_fma(x, comb, n, y, post, n_out, comb_off, post_off)
            if got is not None:
                return got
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
    rb, wb = int(MIX["rb"]), int(MIX["wb"])
    if rb > 1 or wb > 1:
        key += (("rbwb", rb, wb),)
    kernels, cbs, phash = _PROGRAMS.get(key) or _build(key, x, y_t, comb, post_t, out, n, n_out, has_y, mode, offs,
                                                       rb=rb, wb=wb)  # fmt: skip
    # per launch only the buffer addresses change (common runtime args); a cache hit rewrites them in place
    kernels[0].common_runtime_args = [x.buffer_address(), y_t.buffer_address(), comb.buffer_address(),
                                      post_t.buffer_address()]  # fmt: skip
    kernels[1].common_runtime_args = [out.buffer_address()]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    program.custom_program_hash = phash
    return ttnn.generic_op(io, program)


CB_SS, CB_PART = 5, 17


def mhc_mix_ss(x: ttnn.Tensor, comb: ttnn.Tensor, n: int, q: int = 4) -> tuple[ttnn.Tensor, ttnn.Tensor]:
    """a36 "pmss": the pre mix (mhc_mix(x, comb, n, n_out=1), modes 0 / 3 as MIX selects, the same output) that also
    returns the fp32 partial row sums of squares of its bf16 output, [1, 1, T, q * 32]: tile (r, k) holds the 32 lane
    sums over quarter k of row-tile r's column tiles (compute_sumsq.cpp's first stage), for
    eltwise_kernel.norm_apply(parts=q). Work units are quarter row-tiles (Ct / q positions each)."""
    mode = 3 if MIX["fma"] and 3 not in _BAD_MODES and all(_FMA_CHECKED.values()) else 0
    _check("x", x)
    _check("comb", comb)
    T, Cn = x.padded_shape[-2], x.padded_shape[-1]
    C = Cn // n
    assert T % TILE == 0 and C % TILE == 0 and Cn == n * C and (C // TILE) % q == 0, (x.padded_shape, q)
    assert comb.padded_shape[-2] == T and comb.padded_shape[-1] == TILE and comb.shape[-1] >= n, comb.shape
    device = x.device()
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, x.shape[-2], C]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device,
                                         x.memory_config())  # fmt: skip
    parts = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, T, q * TILE]), ttnn.float32, ttnn.TILE_LAYOUT, device,
                                           x.memory_config())  # fmt: skip
    io = [x, comb, out, parts]
    key = (id(device), T, C, n, 1, False, mode) + tuple(t.memory_config().buffer_type for t in io) + (("ss", q),)
    kernels, cbs, phash = _PROGRAMS.get(key) or _build(key, x, x, comb, comb, out, n, 1, False, mode, (0, 0),
                                                       ss_parts=q, parts=parts)  # fmt: skip
    kernels[0].common_runtime_args = [x.buffer_address(), x.buffer_address(), comb.buffer_address(),
                                      comb.buffer_address()]  # fmt: skip
    kernels[1].common_runtime_args = [out.buffer_address(), parts.buffer_address()]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    program.custom_program_hash = phash
    ttnn.generic_op(io, program)
    return out, parts


_PROGRAMS: dict[tuple, tuple] = {}

F32_TILE_BYTES = TILE * TILE * 4
SK_IN_MM, SK_IN_CP, SK_K, SK_A_MM, SK_A_CP, SK_OUT = 0, 1, 2, 3, 4, 16


def mhc_sinkhorn_steps(m: ttnn.Tensor, col_sum: ttnn.Tensor, row_sum: ttnn.Tensor, iters: int,
                       eps: float, mx: ttnn.Tensor | None = None, nn: int = 16,
                       half: bool | None = None) -> ttnn.Tensor:  # fmt: skip
    """The Sinkhorn normalisations of ops_magi2.MHCSinkhorn as one generic_op: m [.., T, 32] fp32 (exp of the
    logits, one tile wide) -> iters x (m /= m @ col_sum + eps; m /= m @ row_sum + eps), fp32, same shape. One
    token-tile per core.
    mx (a36 "hsk"): m holds the logits h and mx [.., T, 1] fp32 their row maxima (ttnn.max(h, -1, keepdim=True));
    the kernel starts from exp(h - mx) and ends with the bf16 rounding: returns bf16 [.., T, nn] (MHCSinkhorn.
    from_affine + to_bf16 in one op, the same SFPU ops).
    half (a36 "skq"; None: A36["skq"]): half a token-tile (16 rows) per work unit, SFPU ops on one face: twice the
    cores, a quarter of the SFPU work per unit; the same per-element ops (rows are independent)."""
    logits = mx is not None
    for name, t in (("m", m), ("col_sum", col_sum), ("row_sum", row_sum)) + ((("mx", mx),) if logits else ()):
        assert t.dtype == ttnn.float32 and t.layout == ttnn.TILE_LAYOUT, f"mhc_sinkhorn: {name} must be fp32 TILE"
        assert not t.memory_config().is_sharded(), f"mhc_sinkhorn: {name} must be interleaved"
    T = m.padded_shape[-2]
    assert m.padded_shape[-1] == TILE and T % TILE == 0, m.padded_shape
    device = m.device()
    if logits:
        assert list(mx.padded_shape) == list(m.padded_shape), (mx.padded_shape, m.padded_shape)
        assert mx.memory_config().buffer_type == m.memory_config().buffer_type  # the reader uses m's accessor for mx
        out = ttnn.allocate_tensor_on_device(ttnn.Shape(list(m.shape)[:-1] + [nn]), ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                             device, m.memory_config())  # fmt: skip
        io = [m, mx, col_sum, row_sum, out]
    else:
        out = ttnn.allocate_tensor_on_device(m.shape, ttnn.float32, ttnn.TILE_LAYOUT, device, m.memory_config())
        io = [m, col_sum, row_sum, out]
    if half is None:
        from . import a36_kernels as a36k

        # checked bitwise against the whole-tile kernel on the first call per shape; with the logits only (the fp32
        # output's pad columns 16-31 are zeros there, not the whole-tile kernel's values)
        if a36k.A36["skq"] and logits:
            args = (m, col_sum, row_sum, iters, eps, mx, nn)
            got = a36k.checked("skq", (T, logits), lambda: mhc_sinkhorn_steps(*args, half=True),
                               lambda: mhc_sinkhorn_steps(*args, half=False))  # fmt: skip
            if got is not None:
                return got
        half = False
    kernels, cbs, phash = _sk_build(device, T, io, iters, eps, logits, half)
    kernels[0].common_runtime_args = [m.buffer_address(), col_sum.buffer_address(), row_sum.buffer_address()] + (
        [mx.buffer_address()] if logits else [])
    kernels[1].common_runtime_args = [out.buffer_address()]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    program.custom_program_hash = phash
    return ttnn.generic_op(io, program)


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
    """(cores, work defines) of a deal of `units` over at most `ncores` cores starting at core `off` (a42: two
    programs' kernels side by side in one op)."""
    nc = min(units, ncores)
    return _cores_range(off, nc, grid), [("MHC_TOTAL", str(units)), ("MHC_NCORES", str(nc)),
                                          ("MHC_GRID_Y", str(grid.y)), ("MHC_CORE_OFF", str(off))]  # fmt: skip


def _sk_build(device, T, io, iters, eps, logits, half, split=None):
    """mhc_sinkhorn_steps' kernel and CB descriptors (cached); split = (ncores, first core) or None (whole grid)."""
    m, col_sum, row_sum, out = io[0], io[-3], io[-2], io[-1]
    key =("sinkhorn", id(device), T, iters, float(eps)) + tuple(t.memory_config().buffer_type for t in io) + (
        ("logits",) if logits else ()) + (("half",) if half else ()) + ((("split",) + tuple(split)) if split else ())
    hit = _PROGRAMS.get(key)
    if hit is None:
        grid = device.compute_with_storage_grid_size()
        units = (2 if half else 1) * (T // TILE)
        if split:
            cores, wd = _split_defines(units, split[0], split[1], grid)
        else:
            _, cores = _plan(units, grid)
            wd = _work_defines(units, grid)

        def cb(index, tiles):
            return ttnn.CBDescriptor(
                total_size=tiles * F32_TILE_BYTES,
                core_ranges=cores,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=index, data_format=ttnn.float32, page_size=F32_TILE_BYTES)
                ],
            )

        cbs = [cb(SK_IN_MM, 2), cb(SK_IN_CP, 2), cb(SK_K, 2), cb(SK_A_MM, 2), cb(SK_A_CP, 2)]
        if logits:
            cbs.append(ttnn.CBDescriptor(total_size=2 * BF16_TILE_BYTES, core_ranges=cores, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=SK_OUT, data_format=ttnn.bfloat16, page_size=BF16_TILE_BYTES)]))
        else:
            cbs.append(cb(SK_OUT, 2))
        reader_ct = [SK_IN_MM, SK_IN_CP, SK_K]
        for t in (m, col_sum, row_sum):
            reader_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        writer_ct = ([SK_OUT] if half else [SK_OUT, 1, 1]) + ttnn.TensorAccessorArgs(out).get_compile_time_args()
        compute_ct = [SK_IN_MM, SK_IN_CP, SK_K, SK_A_MM, SK_A_CP, SK_OUT, 2 * iters, f32_bits(eps)]
        rts = [ttnn.RuntimeArgs() for _ in range(3)]
        compute_cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for index in (SK_IN_CP, SK_A_CP) + ((SK_IN_MM,) if logits else ()):
            modes[index] = ttnn.UnpackToDestMode.UnpackToDestFp32
        compute_cfg.unpack_to_dest_mode = modes
        kd = wd + ([("SK_LOGITS", "1")] if logits else []) + ([("SK_HALF", "1")] if half else [])
        writer = "writer_mhc_sinkhorn_half.cpp" if half else "writer_mhc_mix.cpp"
        kernels = [
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "reader_mhc_sinkhorn.cpp"), core_ranges=cores,
                                  compile_time_args=reader_ct, runtime_args=rts[0],
                                  common_runtime_args=[0, 0, 0, 0] if logits else [0, 0, 0],
                                  config=ttnn.ReaderConfigDescriptor(), defines=kd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, writer), core_ranges=cores,
                                  compile_time_args=writer_ct, runtime_args=rts[1], common_runtime_args=[0],
                                  config=ttnn.WriterConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "compute_mhc_sinkhorn.cpp"), core_ranges=cores,
                                  compile_time_args=compute_ct, runtime_args=rts[2], config=compute_cfg, defines=kd),
        ]  # fmt: skip
        phash = zlib.crc32(repr(key[:1] + key[2:]).encode()) | (0x6D686301 << 32)
        hit = _PROGRAMS[key] = (kernels, cbs, phash)
    return hit


def mhc_mix_sk(x: ttnn.Tensor, comb: ttnn.Tensor, n: int, h: ttnn.Tensor, mx: ttnn.Tensor, col_sum: ttnn.Tensor,
               row_sum: ttnn.Tensor, iters: int, eps: float, nn: int, sk_cores: int,
               half: bool = True, mode: int = 0) -> tuple[ttnn.Tensor, ttnn.Tensor]:  # fmt: skip
    """a42 "presk": the pre mix mhc_mix(x, comb, n, n_out=1) (mode 0) and the Sinkhorn kernel
    mhc_sinkhorn_steps(h, col_sum, row_sum, iters, eps, mx=mx, nn=nn, half=half) as ONE op: the same kernels side by
    side on disjoint cores (the Sinkhorn's on the last `sk_cores` cores, the mix on the others). Returns (mix output,
    h_res bf16 [.., T, nn]); both bit-identical to the separate ops (per-element work, no reduction across cores)."""
    _check("x", x)
    _check("comb", comb)
    for name, t in (("h", h), ("mx", mx), ("col_sum", col_sum), ("row_sum", row_sum)):
        assert t.dtype == ttnn.float32 and t.layout == ttnn.TILE_LAYOUT and not t.memory_config().is_sharded(), name
    T, Cn = x.padded_shape[-2], x.padded_shape[-1]
    C = Cn // n
    assert T % TILE == 0 and C % TILE == 0 and Cn == n * C, x.padded_shape
    assert comb.padded_shape[-2] == T and comb.padded_shape[-1] == TILE and comb.shape[-1] >= n, comb.shape
    assert h.padded_shape[-1] == TILE and h.padded_shape[-2] == T and list(mx.padded_shape) == list(h.padded_shape)
    assert mx.memory_config().buffer_type == h.memory_config().buffer_type
    device = x.device()
    grid = device.compute_with_storage_grid_size()
    n_mix = grid.x * grid.y - sk_cores
    assert 0 < n_mix and sk_cores > 0, (sk_cores, grid)
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, x.shape[-2], C]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device,
                                         x.memory_config())  # fmt: skip
    sk_out = ttnn.allocate_tensor_on_device(ttnn.Shape(list(h.shape)[:-1] + [nn]), ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                            device, h.memory_config())  # fmt: skip
    mio = [x, comb, out]
    assert mode in (0, 4), mode  # 4: a42 prev3 (bit-identical to 0)
    rb, wb = int(MIX["rb"]), int(MIX["wb"])
    mkey = (id(device), T, C, n, 1, False, mode) + tuple(t.memory_config().buffer_type for t in mio) + (
        ("split", n_mix, rb, wb),)
    mk, mcbs, mhash = _PROGRAMS.get(mkey) or _build(mkey, x, x, comb, comb, out, n, 1, False, mode, split=(n_mix, 0),
                                                    rb=rb, wb=wb)  # fmt: skip
    sio = [h, mx, col_sum, row_sum, sk_out]
    sk, scbs, shash = _sk_build(device, T, sio, iters, eps, True, half, split=(sk_cores, n_mix))
    mk[0].common_runtime_args = [x.buffer_address(), x.buffer_address(), comb.buffer_address(), comb.buffer_address()]
    mk[1].common_runtime_args = [out.buffer_address()]
    sk[0].common_runtime_args = [h.buffer_address(), col_sum.buffer_address(), row_sum.buffer_address(),
                                 mx.buffer_address()]  # fmt: skip
    sk[1].common_runtime_args = [sk_out.buffer_address()]
    program = ttnn.ProgramDescriptor(kernels=list(mk) + list(sk), semaphores=[], cbs=list(mcbs) + list(scbs))
    program.custom_program_hash = (zlib.crc32(repr((mhash, shash)).encode()) | (0x6D686342 << 32)) & ((1 << 64) - 1)
    ttnn.generic_op([x, comb, h, mx, col_sum, row_sum, sk_out, out], program)
    return out, sk_out


def f32_bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def _build(key, x, y_t, comb, post_t, out, n, n_out, has_y, mode, offs=(0, 0), ss_parts=0, parts=None, split=None,
           rb=0, wb=0):  # fmt: skip
    """The kernel and CB descriptors of one configuration (everything but the buffer addresses), cached.
    ss_parts = q (a36 "pmss", mhc_mix_ss): quarter row-tile work units, partial square sums to `parts`.
    split = (ncores, first core) (a42 mhc_mix_sk): the deal over those cores only."""
    device = x.device()
    T, C = x.padded_shape[-2], x.padded_shape[-1] // n
    Ct = C // TILE
    n_coef = n_out * n + (n_out if has_y else 0)
    grid = device.compute_with_storage_grid_size()
    units = (T // TILE) * (ss_parts if ss_parts else Ct)
    if split:
        cores, wd = _split_defines(units, split[0], split[1], grid)
    else:
        _, cores = _plan(units, grid)
        wd = _work_defines(units, grid)
    if ss_parts:
        assert n_out == 1 and not has_y and mode in (0, 3) and Ct % ss_parts == 0
        wd = wd + [("MHC_UNIT", str(Ct // ss_parts)), ("MHC_CB_SS", str(CB_SS)), ("MHC_CB_PART", str(CB_PART))]

    def cb(index, tiles):
        return ttnn.CBDescriptor(
            total_size=tiles * BF16_TILE_BYTES,
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=index, data_format=ttnn.bfloat16, page_size=BF16_TILE_BYTES)
            ],
        )

    rbx, wbx = max(1, rb), max(1, wb)  # a42 "mixrb": positions per read / write barrier (CBs hold two batches)
    cbs = [cb(CB_X, 2 * n * rbx), cb(CB_Y, 2 * rbx), cb(CB_RAW, 2), cb(CB_COL, n_coef), cb(CB_BCAST, n_coef),
           cb(CB_OUT, 2 * n_out * wbx)]  # fmt: skip
    reader_ct = [CB_X, CB_Y, CB_RAW, CB_COL, n, n_out, int(has_y), Ct]
    for t in (x, y_t, comb, post_t):
        reader_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
    reader_defines = wd + [("MHC_COMB_OFF", str(offs[0])), ("MHC_POST_OFF", str(offs[1]))] + (
        [("MHC_RB", str(rb))] if rb > 1 else [])
    writer_ct = [CB_OUT, n_out, Ct] + ttnn.TensorAccessorArgs(out).get_compile_time_args()
    writer_defines = wd + ([("WR_BATCH", str(wb))] if wb > 1 and not ss_parts else [])
    if ss_parts:
        assert rb <= 1 and wb <= 1, (rb, wb)
        writer_defines = wd + [("MHC_PART_ARGS", str(len(writer_ct)))]
        writer_ct += ttnn.TensorAccessorArgs(parts).get_compile_time_args()
        for index in (CB_SS, CB_PART):
            cbs.append(ttnn.CBDescriptor(total_size=2 * TILE * TILE * 4, core_ranges=cores, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=index, data_format=ttnn.float32, page_size=TILE * TILE * 4)]))
    compute_ct = [CB_X, CB_Y, CB_COL, CB_BCAST, CB_OUT, n, n_out, int(has_y), Ct]

    reader_rt, writer_rt, compute_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()

    compute_cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
    if mode == 4:  # a42 prev3: the 4-stream pre mix, one SFPI pass (5 fp32 dest slots: full sync)
        assert n == 4 and n_out == 1 and not has_y and not ss_parts, (n, n_out, has_y, ss_parts)
        compute_cfg.dst_full_sync_en = True
        reader_defines = reader_defines + [("MHC_PRE_V3", "1")]
    if ss_parts:
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[CB_SS] = ttnn.UnpackToDestMode.UnpackToDestFp32
        compute_cfg.unpack_to_dest_mode = modes
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(KERNEL_DIR, "reader_mhc_mix.cpp"),
            core_ranges=cores,
            compile_time_args=reader_ct,
            runtime_args=reader_rt,
            common_runtime_args=[0, 0, 0, 0],
            config=ttnn.ReaderConfigDescriptor(),
            defines=reader_defines,
        ),
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(KERNEL_DIR, "writer_mhc_mix.cpp"),
            core_ranges=cores,
            compile_time_args=writer_ct,
            runtime_args=writer_rt,
            common_runtime_args=[0, 0] if ss_parts else [0],
            config=ttnn.WriterConfigDescriptor(),
            defines=writer_defines,
        ),
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(KERNEL_DIR, "compute_mhc_mix.cpp"),
            core_ranges=cores,
            compile_time_args=compute_ct,
            runtime_args=compute_rt,
            config=compute_cfg,
            defines=[("MHC_MODE", str(mode))] + wd,
        ),
    ]
    # a fixed program hash per configuration (the generic op skips hashing the descriptor); the key's device id
    # and buffer types make it unique among these programs, the prefix among other generic ops
    phash = zlib.crc32(repr(("magi2_mhc_mix",) + key[1:]).encode()) | (0x6D686300 << 32)
    _PROGRAMS[key] = (kernels, cbs, phash)
    return _PROGRAMS[key]
