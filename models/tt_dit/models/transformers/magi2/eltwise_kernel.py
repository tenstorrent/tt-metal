# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Elementwise chains of the MAGI-2 layers as one `ttnn.generic_op` each (kernels in `kernels/`), same
arithmetic as the ttnn ops they replace:

- `norm_apply`: MultiModalityRMSNorm.exact after the row sums of squares, round((x * rsqrt(ss / dim + eps)) * w_row)
  with w_row the row's modality weight (fp32 SFPU ops as the ttnn chain; bit-identical).
- `rope_apply`: PartialRope.apply, the rotation built in the reader from x's own tiles.
- `mask_kcat`: MagiLinear's K-concatenated input concat([x * m_k for k], -1) with 0/1 row masks: x where the row is
  of modality k, zeros elsewhere (data movement only); `moe_kcat` the MoE layer's output-linear input.
- `patch_rows` / `patch_row_blocks`: row-tiles of one tensor written over another's in place.

Row parts: a [1, 1, R, C] tensor may be held as two [1, 1, R / 2, C] tensors of one layout (`split_pages`), read or
written by page index (kernels/split_pages.hpp) instead of slicing or concatenating rows around the kernel.

Mixed row-tiles (rows of several modalities, at the audio / text boundaries) are built from row runs by NoC copies
(row_runs.hpp). Work unit: one (row-tile, column-tile) position, dealt over the compute grid as mhc_mix (`_plan`).
"""

from __future__ import annotations

import math
import os
import zlib

import ttnn

from .mhc_mix import KERNEL_DIR, TILE, _plan, _work_defines, f32_bits

F32_TILE, BF16_TILE = TILE * TILE * 4, TILE * TILE * 2
NA_X, NA_RB, NA_W, NA_RAW, NA_FLAG, NA_RS, NA_OUT = 0, 1, 2, 3, 4, 5, 16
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


def split_pages(t: ttnn.Tensor | list[ttnn.Tensor]) -> tuple[list[ttnn.Tensor], int]:
    """A tensor or its two row parts -> (the parts, the first part's pages: the kernels' split define; 0 for one
    tensor). The parts are [1, 1, R / 2, C] each, of one dtype, layout and memory config."""
    parts = list(t) if isinstance(t, (list, tuple)) else [t]
    if len(parts) == 1:
        return parts, 0
    a, b = parts
    assert len(parts) == 2 and list(a.padded_shape) == list(b.padded_shape) and a.dtype == b.dtype, (
        a.padded_shape, b.padded_shape)  # fmt: skip
    assert a.memory_config() == b.memory_config() and not a.memory_config().is_sharded()
    assert all(d == 1 for d in list(a.padded_shape)[:-2]) and a.shape[-2] == a.padded_shape[-2], a.shape
    return parts, (a.padded_shape[-2] // TILE) * (a.padded_shape[-1] // TILE)


def alloc_parts(shape, dtype, device, mc, parts: int) -> list[ttnn.Tensor]:
    """`parts` (1 or 2) tensors holding shape's rows ([1, 1, R / parts, C] each)."""
    shape = list(shape)
    assert parts in (1, 2) and shape[-2] % (parts * TILE) == 0, (shape, parts)
    rows = [*shape[:-2], shape[-2] // parts, shape[-1]]
    return [ttnn.allocate_tensor_on_device(ttnn.Shape(rows), dtype, ttnn.TILE_LAYOUT, device, mc) for _ in range(parts)]


def _launch(io, kernels, cbs, phash, reader_addrs, writer_addrs=None):
    """Runs a cached program: the tensors' addresses as the reader's (and the writer's) common runtime args."""
    kernels[0].common_runtime_args = [t.buffer_address() for t in reader_addrs]
    if writer_addrs is not None:
        kernels[1].common_runtime_args = [t.buffer_address() for t in writer_addrs]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    program.custom_program_hash = phash
    return ttnn.generic_op(io, program)


def norm_apply(x: ttnn.Tensor, ss: ttnn.Tensor, wb: ttnn.Tensor, masks: list[ttnn.Tensor] | None,
               dtype=ttnn.bfloat16, *, inv_dim: float, eps: float, parts: int = 1) -> ttnn.Tensor | list[ttnn.Tensor]:  # fmt: skip
    """x [..., R, C] bf16 or fp32, ss [..., R, 1] fp32 (row sums of squares, column 0; or [1, P, R, 1]: P partial sums,
    summed here in part order as rf_kernels.sum_parts, bit-identical), wb [1, 1, 32 * M, C] fp32
    (tile row k: modality k's weight (1 + w) in all 32 rows; one row is read for one-modality row-tiles), masks: M
    fp32 [1, 1, Rm, 1] 0/1 row masks (row t of x uses mask row t mod Rm), None with M = 1 ->
    round((x * rsqrt(ss * inv_dim + eps)) * w_row) [..., R, C] in `dtype` (bf16 or fp32), x's memory config; `parts`
    2: as its two row parts (a list)."""
    xf32 = x.dtype == ttnn.float32
    rs = ss
    _interleaved("x", x, ttnn.float32 if xf32 else ttnn.bfloat16)
    _interleaved("ss", rs, ttnn.float32)
    _interleaved("wb", wb, ttnn.float32)
    assert dtype in (ttnn.bfloat16, ttnn.float32)
    C = x.padded_shape[-1]
    assert C == x.shape[-1] and C % TILE == 0, x.shape
    M = wb.padded_shape[-2] // TILE
    assert list(wb.padded_shape)[-2:] == [TILE * M, C], (wb.padded_shape, C)
    assert (masks is None) == (M == 1) or (masks is not None and len(masks) == M), (M, masks is None)
    has_masks = masks is not None
    rows = _rows(x)
    ss_parts = _rows(rs) // rows
    assert rows % TILE == 0 and _rows(rs) == rows * ss_parts and rs.padded_shape[-1] == TILE, (
        x.padded_shape, rs.padded_shape)  # fmt: skip
    assert ss_parts == 1 or list(rs.padded_shape)[:2] == [1, ss_parts], (rs.padded_shape, ss_parts)
    mlist = list(masks) if has_masks else [rs]
    for i, m in enumerate(mlist if has_masks else []):
        _interleaved(f"mask{i}", m, ttnn.float32)
    rtm = _rows(mlist[0]) // TILE if has_masks else 1
    assert not has_masks or (rows // TILE) % rtm == 0, (rows, rtm)
    mlist = (mlist * 3)[:3]
    device = x.device()
    outs = alloc_parts(x.shape, dtype, device, x.memory_config(), parts)
    out, out_split = outs[0], split_pages(outs)[1]
    io = [x, rs, wb, *mlist[: M if has_masks else 0], *outs]
    key = (
        "norm_apply",
        id(device),
        rows // TILE,
        C // TILE,
        M,
        rtm,
        has_masks,
        dtype == ttnn.bfloat16,
        xf32,
        out_split,
        ss_parts,
        f32_bits(inv_dim),
        f32_bits(eps),
    ) + tuple(t.memory_config().buffer_type for t in [x, rs, wb, mlist[0], out])
    hit = _PROGRAMS.get(key)
    if hit is None:
        grid = device.compute_with_storage_grid_size()
        ct = C // TILE
        total = (rows // TILE) * ct
        _, cores = _plan(total, grid)
        wd = _work_defines(total, grid)
        out_page = BF16_TILE if dtype == ttnn.bfloat16 else F32_TILE
        cbs = [
            _cb(cores, NA_X, 2, x.dtype, F32_TILE if xf32 else BF16_TILE),
            _cb(cores, NA_RB, 2 * ss_parts, ttnn.float32, F32_TILE),
            _cb(cores, NA_W, 2, ttnn.float32, F32_TILE),
            _cb(cores, NA_RAW, 7 + ss_parts, ttnn.float32, F32_TILE),
            _cb(cores, NA_FLAG, 2, ttnn.uint32, 32),
            _cb(cores, NA_OUT, 2, dtype, out_page),
            _cb(cores, NA_RS, 1, ttnn.float32, F32_TILE),
        ]
        reader_ct = [NA_X, NA_RB, NA_W, NA_RAW, M, ct, rtm, int(has_masks), ss_parts, rows // TILE]
        for t in [x, rs, wb, *mlist]:
            reader_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        writer_ct = [NA_OUT, 1, ct] + ttnn.TensorAccessorArgs(out).get_compile_time_args()
        compute_ct = [NA_X, NA_RB, NA_W, NA_OUT, ct, int(dtype == ttnn.bfloat16), NA_FLAG, f32_bits(inv_dim),
                      f32_bits(eps), NA_RS, ss_parts]  # fmt: skip
        nd = wd + [("NA_CB_FLAG", str(NA_FLAG))] + ([("MIX_ROW_RUNS", "1")] if has_masks else [])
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
                                  common_runtime_args=[0] * len(outs), config=ttnn.WriterConfigDescriptor(),
                                  defines=wd + ([("OUT_SPLIT", str(out_split))] if out_split else [])),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "compute_norm_apply.cpp"), core_ranges=cores,
                                  compile_time_args=compute_ct, runtime_args=ttnn.RuntimeArgs(), config=compute_cfg,
                                  defines=nd),
        ]  # fmt: skip
        phash = zlib.crc32(repr(key[:1] + key[2:]).encode()) | (0x6D686304 << 32)
        hit = _PROGRAMS[key] = (kernels, cbs, phash)
    kernels, cbs, phash = hit
    _launch(io, kernels, cbs, phash, [x, rs, wb, *mlist], outs)
    return outs if parts > 1 else out


RP_IN, RP_OUT = 0, 16


def rope_apply(x: ttnn.Tensor, cos: ttnn.Tensor, sin: ttnn.Tensor, half: int) -> ttnn.Tensor:
    """round(x * cos + rotate_half(x) * sin) to bf16 with the fp32 arithmetic of PartialRope's ttnn ops: x fp32
    [..., R, D], cos / sin fp32 [1, 1, Rt, D] (row t of x uses table row t mod Rt). The rotation is made in the
    reader, exactly: rot[:, k] = x[:, k + half] (k < half), x[:, k - half] (half <= k < 2 half), 0 after; the -1 of
    rotate_half's first half must be in `sin` (half a multiple of 16)."""
    assert half > 0 and half % 16 == 0, half
    rot = x
    for name, t in (("x", x), ("rot", rot), ("cos", cos), ("sin", sin)):
        _interleaved(name, t, ttnn.float32)
    D = x.padded_shape[-1]
    assert D == x.shape[-1] and D % TILE == 0 and list(rot.padded_shape) == list(x.padded_shape), x.padded_shape
    assert 2 * half <= D, (half, D)
    assert cos.padded_shape[-1] == D and list(sin.padded_shape) == list(cos.padded_shape), cos.padded_shape
    rows, rtm = _rows(x), _rows(cos) // TILE
    assert rows % TILE == 0 and (rows // TILE) % rtm == 0, (rows, rtm)
    device = x.device()
    out = ttnn.allocate_tensor_on_device(x.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, device, x.memory_config())
    io = [x, cos, sin, out]
    key = ("rope", id(device), rows // TILE, D // TILE, rtm, half) + tuple(t.memory_config().buffer_type for t in io)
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
        rd = wd + [("RP_HALF_F", str(half // 16))]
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
    return _launch(io, kernels, cbs, phash, [x, rot, cos, sin], [out])


def _remap(rows, rt_src: int) -> tuple[int, list[tuple[str, str]], tuple]:
    """rows = (n0, d0, d1, n_out) (row-tile ranges [d0, d0 + n0) and [d1, d1 + n_out - n0) of the source, as
    patch_rows) or None -> (output row-tiles, kernel defines, key part)."""
    if rows is None:
        return rt_src, [], ()
    n0, d0, d1, n_out = (int(v) for v in rows)
    assert 0 < n0 <= n_out and d0 + n0 <= rt_src and (n0 == n_out or d1 + n_out - n0 <= rt_src), (rows, rt_src)
    defs = [("ROW_REMAP", "1"), ("ROW_REMAP_N0", f"{n0}u"), ("ROW_REMAP_D0", f"{d0}u"), ("ROW_REMAP_D1", f"{d1}u")]
    return n_out, defs, (("remap", n0, d0, d1, n_out),)


def moe_kcat(a: ttnn.Tensor, b: ttnn.Tensor, c: ttnn.Tensor, masks: list[ttnn.Tensor]) -> ttnn.Tensor:
    """a [1, H, R, Da] bf16 (heads), b [1, 1, R, Cb] bf16, c [1, 1, R, Cc] bf16, masks: M fp32 [1, 1, R, 1] 0/1 row
    masks -> [1, 1, R, H * Da + Cb + M * Cc] bf16 = concat([a's heads side by side, b, c * mask_0, ..., c * mask_M-1])
    (MultiHeadMoELayer's K-concatenated input: merge_heads(a), the shared hidden, mask_kcat(c)), c's memory config."""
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
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, rt * TILE, ct * TILE]), ttnn.bfloat16,
                                         ttnn.TILE_LAYOUT, device, c.memory_config())  # fmt: skip
    io = [a, b, c, *masks, out]
    key = ("moe_kcat", id(device), H, dt, cb, cc, rt, M, rtm) + tuple(
        t.memory_config().buffer_type for t in [a, b, c, masks[0], out]
    )
    hit = _PROGRAMS.get(key)
    if hit is None:
        grid = device.compute_with_storage_grid_size()
        _, cores = _plan(rt, grid)  # one row-tile per work unit
        wd = _work_defines(rt, grid)
        cbs = [_cb(cores, KC_OUT, 2 * ct, ttnn.bfloat16, BF16_TILE), _cb(cores, KC_RAW, 5, ttnn.float32, F32_TILE)]
        reader_ct = [KC_OUT, KC_RAW, M, H, dt, cb, cc, rt, rtm]
        for t in [a, b, c, *mlist]:
            reader_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        writer_ct = [KC_OUT, ct, 1] + ttnn.TensorAccessorArgs(out).get_compile_time_args()
        kernels = [
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "reader_moe_kcat.cpp"), core_ranges=cores,
                                  compile_time_args=reader_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0] * 6, config=ttnn.ReaderConfigDescriptor(),
                                  defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_mhc_mix.cpp"), core_ranges=cores,
                                  compile_time_args=writer_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0], config=ttnn.WriterConfigDescriptor(), defines=wd),
        ]  # fmt: skip
        phash = zlib.crc32(repr(key[:1] + key[2:]).encode()) | (0x6D686307 << 32)
        hit = _PROGRAMS[key] = (kernels, cbs, phash)
    kernels, cbs, phash = hit
    return _launch(io, kernels, cbs, phash, [a, b, c, *mlist], [out])


def mask_kcat(x: ttnn.Tensor, masks: list[ttnn.Tensor], rows=None) -> ttnn.Tensor:
    """x [1, 1, R, C] bf16, masks: M fp32 [1, 1, R, 1] 0/1 row masks -> [1, 1, R, M * C] bf16 (block k = x on the
    rows of modality k, zeros elsewhere), x's memory config. rows = (n0, d0, d1, n_out): only those row-tiles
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
    key = (
        ("mask_kcat", id(device), rows // TILE, C // TILE, M, rtm)
        + tuple(t.memory_config().buffer_type for t in [x, masks[0], out])
        + rkey
    )
    hit = _PROGRAMS.get(key)
    if hit is None:
        grid = device.compute_with_storage_grid_size()
        ct = C // TILE
        total = rt_out * ct
        _, cores = _plan(total, grid)
        wd = _work_defines(total, grid)
        rd = wd + [("MIX_ROW_RUNS", "1")] + rdefs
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
    return _launch(io, kernels, cbs, phash, [x, *mlist], [out])


def patch_rows(dst: ttnn.Tensor, src: ttnn.Tensor, n0: int, d0: int, d1: int) -> ttnn.Tensor:
    """In place, dst's row-tiles d0 .. d0 + n0 - 1 = src's row-tiles 0 .. n0 - 1 and dst's row-tiles d1 .. =
    src's row-tiles n0 .. (both [1, 1, R, C], same dtype, tiled, interleaved, same C). Returns dst."""
    return _patch(dst, src, (n0, d0, d1), [])


def patch_row_blocks(dst: ttnn.Tensor | list[ttnn.Tensor], src: ttnn.Tensor, starts: list[int],
                     block: int) -> ttnn.Tensor | list[ttnn.Tensor]:  # fmt: skip
    """In place, src's row-tile blocks of `block` row-tiles (block i: row-tiles i * block ...) over dst's row-tiles
    starts[i] ... (row-tiles counted over all leading dims, e.g. head h's row-tile r of [1, H, R, C] is h * R / 32 +
    r; same dtype and C, tiled, interleaved; len(starts) * block = src's row-tiles). dst may be two row parts
    (`split_pages`; starts count over both). Returns dst."""
    assert len(starts) * block * TILE * src.padded_shape[-1] == math.prod(src.padded_shape), (starts, block, src.shape)
    return _patch(dst, src, (0, 0, 0), [("ROW_BLOCK_TILES", str(block)),
                                         ("ROW_BLOCK_STARTS", ",".join(str(s) for s in starts))])  # fmt: skip


def _patch(dst: ttnn.Tensor | list[ttnn.Tensor], src: ttnn.Tensor, ranges: tuple[int, int, int],
           defines: list) -> ttnn.Tensor | list[ttnn.Tensor]:  # fmt: skip
    dsts, d_split = split_pages(dst)
    if d_split:
        defines = defines + [("D_SPLIT", str(d_split))]
    dst0 = dsts[0]
    assert src.dtype == dst0.dtype and src.layout == ttnn.TILE_LAYOUT and dst0.layout == ttnn.TILE_LAYOUT
    assert not src.memory_config().is_sharded() and not dst0.memory_config().is_sharded()
    C = dst0.padded_shape[-1]
    assert src.padded_shape[-1] == C
    ct, rts = C // TILE, math.prod(src.padded_shape) // (C * TILE)  # row-tiles over all leading dims
    page = {ttnn.bfloat16: BF16_TILE, ttnn.float32: F32_TILE}[dst0.dtype]
    device = dst0.device()
    batch = 8
    key = ("patch_rows", id(device), ct, rts, *ranges, str(dst0.dtype), tuple(defines)) + tuple(
        t.memory_config().buffer_type for t in [src, dst0]
    )
    hit = _PROGRAMS.get(key)
    if hit is None:
        grid = device.compute_with_storage_grid_size()
        total = rts * ct
        _, cores = _plan(total, grid)
        wd = _work_defines(total, grid) + defines
        cbs = [_cb(cores, KC_RAW, batch, dst0.dtype, page)]
        ct_args = [KC_RAW, ct, *ranges, batch]
        for t in (src, dst0):
            ct_args += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        kernels = [
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "patch_rows.cpp"), core_ranges=cores,
                                  compile_time_args=ct_args, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0] * (1 + len(dsts)), config=ttnn.ReaderConfigDescriptor(),
                                  defines=wd),
        ]  # fmt: skip
        phash = zlib.crc32(repr(key[:1] + key[2:]).encode()) | (0x6D686346 << 32)
        hit = _PROGRAMS[key] = (kernels, cbs, phash)
    kernels, cbs, phash = hit
    _launch([src, *dsts], kernels, cbs, phash, [src, *dsts])
    return dst


SQ_X, SQ_OUT = 0, 16


def row_sumsq(x: ttnn.Tensor) -> ttnn.Tensor:
    """sum over the last dim of x^2 in fp32 (one generic_op, kernels kernels/*sumsq*.cpp): x [..., R, W] bf16 or
    fp32 (TILE, interleaved, W a multiple of 32) -> [..., R, 1] fp32 in x's memory config. Exact fp32 SFPU arithmetic
    (squares exact for bf16, rounded to fp32 as torch's x * x for fp32; sequential sums per column, then the 32
    columns pairwise), unlike ttnn.sum's FPU reduce."""
    f32 = x.dtype == ttnn.float32
    assert x.dtype in (ttnn.bfloat16, ttnn.float32) and x.layout == ttnn.TILE_LAYOUT
    assert not x.memory_config().is_sharded()
    w = x.padded_shape[-1]
    assert w % TILE == 0 and w == x.shape[-1], (x.shape, x.padded_shape)
    rows = _rows(x)
    assert rows % TILE == 0, x.padded_shape
    wt, rt = w // TILE, rows // TILE
    block = next(b for b in (8, 4, 2, 1) if wt % b == 0)  # tiles per read barrier
    device = x.device()
    out = ttnn.allocate_tensor_on_device(ttnn.Shape(list(x.shape)[:-1] + [1]), ttnn.float32, ttnn.TILE_LAYOUT, device,
                                         x.memory_config())  # fmt: skip
    io = [x, out]
    key = ("sumsq", id(device), rt, wt, f32) + tuple(t.memory_config().buffer_type for t in io)
    hit = _PROGRAMS.get(key)
    if hit is None:
        grid = device.compute_with_storage_grid_size()
        _, cores = _plan(rt, grid)
        wd = _work_defines(rt, grid)
        cbs = [_cb(cores, SQ_X, 2 * block, x.dtype, F32_TILE if f32 else BF16_TILE),
               _cb(cores, SQ_OUT, 2, ttnn.float32, F32_TILE)]  # fmt: skip
        reader_ct = [SQ_X, wt, block] + ttnn.TensorAccessorArgs(x).get_compile_time_args()
        writer_ct = [SQ_OUT, 1, 1] + ttnn.TensorAccessorArgs(out).get_compile_time_args()
        compute_cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        if f32:
            modes = [ttnn.UnpackToDestMode.Default] * 64
            modes[SQ_X] = ttnn.UnpackToDestMode.UnpackToDestFp32
            compute_cfg.unpack_to_dest_mode = modes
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
    return _launch(io, kernels, cbs, phash, [x], [out])
