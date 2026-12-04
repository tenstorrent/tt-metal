# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Elementwise chains of the MAGI-2 preview layer as one `ttnn.generic_op` each (kernels in `mhc_kernels/`), same
arithmetic as the ttnn ops they replace:

- `norm_apply`: MultiModalityRMSNorm.exact after the row statistics, round((x * rs) * w_row) with w_row the row's
  modality weight. Replaces typecast(x), multiply(x, rs), the per-row weight select (3 multiplies + 2 adds with the
  0/1 masks) and the final multiply (7 ops, fp32 [R, C] in DRAM between them). fp32 SFPU multiplies as
  ttnn.multiply; bit-identical.
- `mask_kcat`: MagiLinear's K-concatenated input concat([x * m_k for k], -1) with 0/1 row masks: x where the row is
  of modality k, zeros elsewhere (data movement only; 3 multiplies + concat).

Work unit: one (row-tile, column-tile) position, dealt over the compute grid as mhc_mix (`_plan`).
"""

from __future__ import annotations

import os
import zlib

import ttnn

from .mhc_mix import KERNEL_DIR, TILE, _plan, _work_defines

F32_TILE, BF16_TILE = TILE * TILE * 4, TILE * TILE * 2
NA_X, NA_RB, NA_W, NA_RAW, NA_FLAG, NA_RS, NA_OUT = 0, 1, 2, 3, 4, 5, 16
# norm_apply reads only the weight row of one-modality row-tiles (the compute kernel broadcasts it exactly): 128 bytes
# instead of a 4 KB tile per position. Toggled by tests (same-job A/B); MAGI2_NORM_WROW=0 reads whole tiles.
WROW = {"on": os.environ.get("MAGI2_NORM_WROW", "1") != "0"}
# a46: mixed row-tiles (rows of several modalities: the audio / text boundaries on the last SP device) built from row
# runs by NoC copies (a46_runs.hpp) in norm_apply and mask_kcat, instead of word loops on the reader. At full size the
# word loops made those ops ~3.5x slower on the 4 devices holding the audio / text rows, and every other device waited
# for them at the next collective. Data movement only (bit-identical). MAGI2_MIXROWS=0: the word loops.
MIXROWS = {"on": os.environ.get("MAGI2_MIXROWS", "1") != "0"}
KC_OUT, KC_RAW = 16, 0

_PROGRAMS: dict[tuple, tuple] = {}


def _cb(cores, index, tiles, dtype, page):
    return ttnn.CBDescriptor(
        total_size=tiles * page,
        core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)],
    )


def _interleaved(name: str, t: ttnn.Tensor, dtype) -> None:
    assert t.dtype == dtype, f"eltwise_kernel: {name} must be {dtype} (got {t.dtype})"
    assert t.layout == ttnn.TILE_LAYOUT and not t.memory_config().is_sharded(), f"{name}: TILE, interleaved"


def _rows(t: ttnn.Tensor) -> int:
    rows = 1
    for s in list(t.padded_shape)[:-1]:
        rows *= s
    return rows


def norm_apply(x: ttnn.Tensor, rs: ttnn.Tensor, wb: ttnn.Tensor, masks: list[ttnn.Tensor] | None,
               dtype=ttnn.bfloat16, ss: tuple[float, float] | None = None, parts: int = 0) -> ttnn.Tensor:  # fmt: skip
    """x [..., R, C] bf16, rs [..., R, 1] fp32 (rsqrt(mean(x^2) + eps), column 0), wb [1, 1, 32 * M, C] fp32 (tile
    row k: modality k's weight (1 + w) in all 32 rows), masks: M fp32 [1, 1, Rm, 1] 0/1 row masks (row t of x uses
    mask row t mod Rm), None with M = 1 -> round((x * rs) * w_row) [..., R, C] in `dtype` (bf16 or fp32), x's memory
    config. ss = (1 / dim, eps) (a36 "nrs"): `rs` holds the row sums of squares and the kernel makes
    rsqrt(ss * (1 / dim) + eps) itself, once per row-tile (the SFPU ops of exact's multiply + rsqrt).
    parts = Q > 0 (a36 "pmss", with ss): `rs` is the pre mix's [1, 1, R, Q * 32] fp32 partial square sums (32 lanes
    per quarter row-tile, mhc_mix(ss_parts=Q)); summed in order and folded here (a different fp32 order than
    row_sumsq: not bit-identical)."""
    xf32 = x.dtype == ttnn.float32  # a45: the refiner's fp32 residual (unpacked to dest exactly)
    _interleaved("x", x, ttnn.float32 if xf32 else ttnn.bfloat16)
    _interleaved("rs", rs, ttnn.float32)
    _interleaved("wb", wb, ttnn.float32)
    assert dtype in (ttnn.bfloat16, ttnn.float32)
    assert not parts or ss is not None
    C = x.padded_shape[-1]
    assert C == x.shape[-1] and C % TILE == 0, x.shape
    M = wb.padded_shape[-2] // TILE
    assert list(wb.padded_shape)[-2:] == [TILE * M, C], (wb.padded_shape, C)
    assert (masks is None) == (M == 1) or (masks is not None and len(masks) == M), (M, masks is None)
    has_masks = masks is not None
    rows = _rows(x)
    assert rows % TILE == 0 and _rows(rs) == rows and rs.padded_shape[-1] == TILE * max(1, parts), (
        x.padded_shape, rs.padded_shape)  # fmt: skip
    mlist = list(masks) if has_masks else [rs]
    for i, m in enumerate(mlist if has_masks else []):
        _interleaved(f"mask{i}", m, ttnn.float32)
    rtm = _rows(mlist[0]) // TILE if has_masks else 1
    assert not has_masks or (rows // TILE) % rtm == 0, (rows, rtm)
    mlist = (mlist * 3)[:3]
    device = x.device()
    out = ttnn.allocate_tensor_on_device(x.shape, dtype, ttnn.TILE_LAYOUT, device, x.memory_config())
    io = [x, rs, wb, *mlist[:M if has_masks else 0], out]
    wrow = bool(WROW["on"])
    from .a36_kernels import A36

    batch = 4 if A36["dm"] else 1  # a36: positions per read / write barrier (data movement only)
    runs = bool(MIXROWS["on"]) and has_masks
    key = ("norm_apply", id(device), rows // TILE, C // TILE, M, rtm, has_masks, dtype == ttnn.bfloat16, wrow) + ((
        ("runs",) if runs else ())) + tuple(
        t.memory_config().buffer_type for t in [x, rs, wb, mlist[0], out]) + ((("batch", batch),) if batch > 1 else ())
    if ss is not None:
        from .mhc_mix import f32_bits

        key = key + (("ss", f32_bits(ss[0]), f32_bits(ss[1]), parts),)
    if xf32:
        key = key + (("xf32",),)
    hit = _PROGRAMS.get(key)
    if hit is None:
        grid = device.compute_with_storage_grid_size()
        ct = C // TILE
        total = (rows // TILE) * ct
        _, cores = _plan(total, grid)
        wd = _work_defines(total, grid)
        out_page = BF16_TILE if dtype == ttnn.bfloat16 else F32_TILE
        cbs = [
            _cb(cores, NA_X, 2 * batch, x.dtype, F32_TILE if xf32 else BF16_TILE),
            _cb(cores, NA_RB, 2 * max(1, parts), ttnn.float32, F32_TILE),
            _cb(cores, NA_W, 2 * batch, ttnn.float32, F32_TILE),
            _cb(cores, NA_RAW, 8, ttnn.float32, F32_TILE),
            _cb(cores, NA_FLAG, 2, ttnn.uint32, 32),
            _cb(cores, NA_OUT, 2 * batch, dtype, out_page),
        ]
        reader_ct = [NA_X, NA_RB, NA_W, NA_RAW, M, ct, rtm, int(has_masks)]
        for t in [x, rs, wb, *mlist]:
            reader_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        writer_ct = [NA_OUT, 1, ct] + ttnn.TensorAccessorArgs(out).get_compile_time_args()
        compute_ct = [NA_X, NA_RB, NA_W, NA_OUT, ct, int(dtype == ttnn.bfloat16), NA_FLAG]
        nd = wd + [("NA_WROW", str(int(wrow))), ("NA_CB_FLAG", str(NA_FLAG))] + ([("A46_RUNS", "1")] if runs else [])
        if ss is not None:
            from .mhc_mix import f32_bits

            compute_ct += [f32_bits(ss[0]), f32_bits(ss[1]), NA_RS]
            cbs.append(_cb(cores, NA_RS, 1, ttnn.float32, F32_TILE))
            nd = nd + [("NA_SS", "1")] + ([("NA_PART", str(parts))] if parts else [])
        wdw = wd
        if batch > 1:
            nd = nd + [("NA_BATCH", str(batch))]
            wdw = wd + [("WR_BATCH", str(batch))]
        compute_cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for index in (NA_RB, NA_W, NA_RS) + ((NA_X,) if xf32 else ()):
            modes[index] = ttnn.UnpackToDestMode.UnpackToDestFp32
        compute_cfg.unpack_to_dest_mode = modes
        kernels = [
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "reader_norm_apply.cpp"), core_ranges=cores,
                                  compile_time_args=reader_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0] * 6, config=ttnn.ReaderConfigDescriptor(), defines=nd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_mhc_mix.cpp"), core_ranges=cores,
                                  compile_time_args=writer_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0], config=ttnn.WriterConfigDescriptor(), defines=wdw),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "compute_norm_apply.cpp"), core_ranges=cores,
                                  compile_time_args=compute_ct, runtime_args=ttnn.RuntimeArgs(), config=compute_cfg,
                                  defines=nd),
        ]  # fmt: skip
        phash = zlib.crc32(repr(key[:1] + key[2:]).encode()) | (0x6D686304 << 32)
        hit = _PROGRAMS[key] = (kernels, cbs, phash)
    kernels, cbs, phash = hit
    kernels[0].common_runtime_args = [x.buffer_address(), rs.buffer_address(), wb.buffer_address()] + [
        m.buffer_address() for m in mlist]
    kernels[1].common_runtime_args = [out.buffer_address()]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    program.custom_program_hash = phash
    return ttnn.generic_op(io, program)


RP_IN, RP_OUT = 0, 16
# PartialRope.apply (bf16 out) as one generic_op; MAGI2_ROPE_KERNEL=0 for the ttnn ops; toggled by tests.
ROPE = {"on": os.environ.get("MAGI2_ROPE_KERNEL", "1") != "0"}
# The RoPE rotation (rotate_half, a +-1 permutation) built exactly inside rope_apply's reader from x's own tiles
# (16-wide face columns), instead of PartialRope's fp32 matmul with the permutation matrix (which runs x through the
# FPU's narrower operand registers and costs two matmuls per attention); MAGI2_ROPE_ROT=0 for the matmul. Toggled by
# tests (same-job A/B).
ROPE_ROT = {"on": os.environ.get("MAGI2_ROPE_ROT", "1") != "0"}


def rope_apply(x: ttnn.Tensor, rot: ttnn.Tensor | None, cos: ttnn.Tensor, sin: ttnn.Tensor,
               half: int = 0) -> ttnn.Tensor:  # fmt: skip
    """round(x * cos + rot * sin) to bf16 with the fp32 arithmetic of PartialRope.apply's ttnn ops: x / rot fp32
    [..., R, D] (rot = x @ the rotation), cos / sin fp32 [1, 1, Rt, D] (row t of x uses table row t mod Rt).
    rot None: the rotation is made in the reader, exactly: rot[:, k] = x[:, k + half] (k < half), x[:, k - half]
    (half <= k < 2 half), 0 after; the -1 of rotate_half's first half must be in `sin` (half a multiple of 16)."""
    in_place_rot = rot is None
    if in_place_rot:
        assert half > 0 and half % 16 == 0, half
        rot = x
    for name, t in (("x", x), ("rot", rot), ("cos", cos), ("sin", sin)):
        _interleaved(name, t, ttnn.float32)
    D = x.padded_shape[-1]
    assert D == x.shape[-1] and D % TILE == 0 and list(rot.padded_shape) == list(x.padded_shape), x.padded_shape
    assert not in_place_rot or 2 * half <= D, (half, D)
    assert cos.padded_shape[-1] == D and list(sin.padded_shape) == list(cos.padded_shape), cos.padded_shape
    rows, rtm = _rows(x), _rows(cos) // TILE
    assert rows % TILE == 0 and (rows // TILE) % rtm == 0, (rows, rtm)
    device = x.device()
    out = ttnn.allocate_tensor_on_device(x.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, device, x.memory_config())
    io = [x, cos, sin, out] if in_place_rot else [x, rot, cos, sin, out]
    key = ("rope", id(device), rows // TILE, D // TILE, rtm, half if in_place_rot else 0) + tuple(
        t.memory_config().buffer_type for t in io)
    hit = _PROGRAMS.get(key)
    if hit is None:
        grid = device.compute_with_storage_grid_size()
        ct = D // TILE
        total = (rows // TILE) * ct
        _, cores = _plan(total, grid)
        wd = _work_defines(total, grid)
        cbs = [_cb(cores, RP_IN, 8, ttnn.float32, F32_TILE), _cb(cores, RP_OUT, 2, ttnn.bfloat16, BF16_TILE)]
        reader_ct = [RP_IN, ct, rtm]
        for t in (x, rot, cos, sin):
            reader_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        writer_ct = [RP_OUT, 1, ct] + ttnn.TensorAccessorArgs(out).get_compile_time_args()
        compute_cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[RP_IN] = ttnn.UnpackToDestMode.UnpackToDestFp32
        compute_cfg.unpack_to_dest_mode = modes
        rd = wd + [("RP_ROT", str(int(in_place_rot))), ("RP_HALF_F", str(half // 16 if in_place_rot else 0))]
        kernels = [
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "reader_rope.cpp"), core_ranges=cores,
                                  compile_time_args=reader_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0] * 4, config=ttnn.ReaderConfigDescriptor(), defines=rd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_mhc_mix.cpp"), core_ranges=cores,
                                  compile_time_args=writer_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0], config=ttnn.WriterConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "compute_rope.cpp"), core_ranges=cores,
                                  compile_time_args=[RP_IN, RP_OUT], runtime_args=ttnn.RuntimeArgs(),
                                  config=compute_cfg, defines=wd),
        ]  # fmt: skip
        phash = zlib.crc32(repr(key[:1] + key[2:]).encode()) | (0x6D686306 << 32)
        hit = _PROGRAMS[key] = (kernels, cbs, phash)
    kernels, cbs, phash = hit
    kernels[0].common_runtime_args = [t.buffer_address() for t in (x, rot, cos, sin)]
    kernels[1].common_runtime_args = [out.buffer_address()]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    program.custom_program_hash = phash
    return ttnn.generic_op(io, program)


def _remap(rows, rt_src: int) -> tuple[int, list[tuple[str, str]], tuple]:
    """a52: rows = (n0, d0, d1, n_out) (row-tile ranges [d0, d0 + n0) and [d1, d1 + n_out - n0) of the source, as
    patch_rows) or None -> (output row-tiles, kernel defines, key part)."""
    if rows is None:
        return rt_src, [], ()
    n0, d0, d1, n_out = (int(v) for v in rows)
    assert 0 < n0 <= n_out and d0 + n0 <= rt_src and (n0 == n_out or d1 + n_out - n0 <= rt_src), (rows, rt_src)
    defs = [("A52_REMAP", "1"), ("A52_N0", f"{n0}u"), ("A52_D0", f"{d0}u"), ("A52_D1", f"{d1}u")]
    return n_out, defs, (("remap", n0, d0, d1, n_out),)


def moe_kcat(a: ttnn.Tensor, b: ttnn.Tensor, c: ttnn.Tensor, masks: list[ttnn.Tensor], rows=None) -> ttnn.Tensor:
    """a [1, H, R, Da] bf16 (heads), b [1, 1, R, Cb] bf16, c [1, 1, R, Cc] bf16, masks: M fp32 [1, 1, R, 1] 0/1 row
    masks -> [1, 1, R, H * Da + Cb + M * Cc] bf16 = concat([a's heads side by side, b, c * mask_0, ..., c * mask_M-1])
    (MultiHeadMoELayer's K-concatenated input: merge_heads(a), the shared hidden, mask_kcat(c)), c's memory config.
    a52: rows = (n0, d0, d1, n_out): only those row-tiles of the inputs (see `_remap`), output [1, 1, n_out * 32, ..]."""
    for name, t in (("a", a), ("b", b), ("c", c)):
        _interleaved(name, t, ttnn.bfloat16)
    M = len(masks)
    assert 1 <= M <= 3
    for i, m in enumerate(masks):
        _interleaved(f"mask{i}", m, ttnn.float32)
    H, R = a.padded_shape[1], a.padded_shape[2]
    assert a.padded_shape[0] == 1 and list(b.padded_shape)[:3] == [1, 1, R] and list(c.padded_shape)[:3] == [1, 1, R]
    for t in (a, b, c):
        assert t.shape[-1] == t.padded_shape[-1] and t.shape[-1] % TILE == 0 and t.shape[-2] == R, t.shape
    dt, cb, cc = a.padded_shape[-1] // TILE, b.padded_shape[-1] // TILE, c.padded_shape[-1] // TILE
    rt, rtm = R // TILE, _rows(masks[0]) // TILE
    assert R % TILE == 0 and rt % rtm == 0, (R, masks[0].padded_shape)
    ct = H * dt + cb + M * cc
    mlist = (list(masks) * 3)[:3]
    device = c.device()
    rt_out, rdefs, rkey = _remap(rows, rt)
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, rt_out * TILE, ct * TILE]), ttnn.bfloat16,
                                         ttnn.TILE_LAYOUT, device, c.memory_config())  # fmt: skip
    io = [a, b, c, *masks, out]
    key = ("moe_kcat", id(device), H, dt, cb, cc, rt, M, rtm) + tuple(
        t.memory_config().buffer_type for t in [a, b, c, masks[0], out]) + rkey
    hit = _PROGRAMS.get(key)
    if hit is None:
        grid = device.compute_with_storage_grid_size()
        _, cores = _plan(rt_out, grid)  # one row-tile per work unit
        wd = _work_defines(rt_out, grid)
        cbs = [_cb(cores, KC_OUT, 2 * ct, ttnn.bfloat16, BF16_TILE), _cb(cores, KC_RAW, 5, ttnn.float32, F32_TILE)]
        reader_ct = [KC_OUT, KC_RAW, M, H, dt, cb, cc, rt, rtm]
        for t in [a, b, c, *mlist]:
            reader_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        writer_ct = [KC_OUT, ct, 1] + ttnn.TensorAccessorArgs(out).get_compile_time_args()
        kernels = [
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "reader_moe_kcat.cpp"), core_ranges=cores,
                                  compile_time_args=reader_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0] * 6, config=ttnn.ReaderConfigDescriptor(),
                                  defines=wd + rdefs),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_mhc_mix.cpp"), core_ranges=cores,
                                  compile_time_args=writer_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0], config=ttnn.WriterConfigDescriptor(), defines=wd),
        ]  # fmt: skip
        phash = zlib.crc32(repr(key[:1] + key[2:]).encode()) | (0x6D686307 << 32)
        hit = _PROGRAMS[key] = (kernels, cbs, phash)
    kernels, cbs, phash = hit
    kernels[0].common_runtime_args = [a.buffer_address(), b.buffer_address(), c.buffer_address()] + [
        m.buffer_address() for m in mlist]
    kernels[1].common_runtime_args = [out.buffer_address()]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    program.custom_program_hash = phash
    return ttnn.generic_op(io, program)


def mask_kcat(x: ttnn.Tensor, masks: list[ttnn.Tensor], rows=None) -> ttnn.Tensor:
    """x [1, 1, R, C] bf16, masks: M fp32 [1, 1, R, 1] 0/1 row masks -> [1, 1, R, M * C] bf16 (block k = x on the
    rows of modality k, zeros elsewhere), x's memory config. a52: rows = (n0, d0, d1, n_out): only those row-tiles
    of x and the masks (see `_remap`; x [1, 1, R, C]), output [1, 1, n_out * 32, M * C]."""
    remap = rows
    _interleaved("x", x, ttnn.bfloat16)
    M = len(masks)
    assert 1 <= M <= 3
    for i, m in enumerate(masks):
        _interleaved(f"mask{i}", m, ttnn.float32)
    C = x.padded_shape[-1]
    assert C == x.shape[-1] and C % TILE == 0, x.shape
    rows = _rows(x)
    rtm = _rows(masks[0]) // TILE
    assert rows % TILE == 0 and (rows // TILE) % rtm == 0, (x.padded_shape, masks[0].padded_shape)
    mlist = (list(masks) * 3)[:3]
    device = x.device()
    if remap is not None:
        assert list(x.padded_shape)[:2] == [1, 1], x.padded_shape
    rt_out, rdefs, rkey = _remap(remap, rows // TILE)
    shape = list(x.shape)[:-1] + [M * C] if remap is None else [1, 1, rt_out * TILE, M * C]
    out = ttnn.allocate_tensor_on_device(ttnn.Shape(shape), ttnn.bfloat16, ttnn.TILE_LAYOUT, device,
                                         x.memory_config())  # fmt: skip
    io = [x, *masks, out]
    runs = bool(MIXROWS["on"])
    key = ("mask_kcat", id(device), rows // TILE, C // TILE, M, rtm) + (("runs",) if runs else ()) + tuple(
        t.memory_config().buffer_type for t in [x, masks[0], out]) + rkey
    hit = _PROGRAMS.get(key)
    if hit is None:
        grid = device.compute_with_storage_grid_size()
        ct = C // TILE
        total = rt_out * ct
        _, cores = _plan(total, grid)
        wd = _work_defines(total, grid)
        rd = wd + ([("A46_RUNS", "1")] if runs else []) + rdefs
        cbs = [_cb(cores, KC_OUT, 2 * M, ttnn.bfloat16, BF16_TILE), _cb(cores, KC_RAW, 5, ttnn.float32, F32_TILE)]
        reader_ct = [KC_OUT, KC_RAW, M, ct, rtm]
        for t in [x, *mlist]:
            reader_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        writer_ct = [KC_OUT, M, ct] + ttnn.TensorAccessorArgs(out).get_compile_time_args()
        kernels = [
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "reader_mask_kcat.cpp"), core_ranges=cores,
                                  compile_time_args=reader_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0] * 4, config=ttnn.ReaderConfigDescriptor(), defines=rd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_mhc_mix.cpp"), core_ranges=cores,
                                  compile_time_args=writer_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0], config=ttnn.WriterConfigDescriptor(), defines=wd),
        ]  # fmt: skip
        phash = zlib.crc32(repr(key[:1] + key[2:]).encode()) | (0x6D686305 << 32)
        hit = _PROGRAMS[key] = (kernels, cbs, phash)
    kernels, cbs, phash = hit
    kernels[0].common_runtime_args = [x.buffer_address()] + [m.buffer_address() for m in mlist]
    kernels[1].common_runtime_args = [out.buffer_address()]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    program.custom_program_hash = phash
    return ttnn.generic_op(io, program)


def patch_rows(dst: ttnn.Tensor, src: ttnn.Tensor, n0: int, d0: int, d1: int) -> ttnn.Tensor:
    """a46: in place, dst's row-tiles d0 .. d0 + n0 - 1 = src's row-tiles 0 .. n0 - 1 and dst's row-tiles d1 .. =
    src's row-tiles n0 .. (both [1, 1, R, C], same dtype, tiled, interleaved, same C). Returns dst."""
    assert src.dtype == dst.dtype and src.layout == ttnn.TILE_LAYOUT and dst.layout == ttnn.TILE_LAYOUT
    assert not src.memory_config().is_sharded() and not dst.memory_config().is_sharded()
    C = dst.padded_shape[-1]
    assert src.padded_shape[-1] == C and list(src.padded_shape)[:2] == [1, 1] and list(dst.padded_shape)[:2] == [1, 1]
    ct, rts = C // TILE, src.padded_shape[-2] // TILE
    page = {ttnn.bfloat16: BF16_TILE, ttnn.float32: F32_TILE}[dst.dtype]
    device = dst.device()
    batch = 8
    key = ("patch_rows", id(device), ct, rts, n0, d0, d1, str(dst.dtype)) + tuple(
        t.memory_config().buffer_type for t in [src, dst])
    hit = _PROGRAMS.get(key)
    if hit is None:
        grid = device.compute_with_storage_grid_size()
        total = rts * ct
        _, cores = _plan(total, grid)
        wd = _work_defines(total, grid)
        cbs = [_cb(cores, KC_RAW, batch, dst.dtype, page)]
        ct_args = [KC_RAW, ct, n0, d0, d1, batch]
        for t in (src, dst):
            ct_args += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        kernels = [
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "a46_patch_rows.cpp"), core_ranges=cores,
                                  compile_time_args=ct_args, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0, 0], config=ttnn.ReaderConfigDescriptor(), defines=wd),
        ]  # fmt: skip
        phash = zlib.crc32(repr(key[:1] + key[2:]).encode()) | (0x6D686346 << 32)
        hit = _PROGRAMS[key] = (kernels, cbs, phash)
    kernels, cbs, phash = hit
    kernels[0].common_runtime_args = [src.buffer_address(), dst.buffer_address()]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    program.custom_program_hash = phash
    return ttnn.generic_op([src, dst], program)
