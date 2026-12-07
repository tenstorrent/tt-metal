# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Fused elementwise kernels of the MAGI-2 layers, each one `ttnn.generic_op` that replaces a chain of ttnn ops with the
same fp32 SFPU arithmetic (bit-identical to the chain):

- `swiglu7`: swiglu7 of the de-interleaved [gate | up] halves, fp32 math, bf16 out.
- `gate_mul`, `gate_mul_g`, `gate_mul_gseg`: the attention output gate bf16(out * sigmoid(gate)); `_g` expands the
  per-head gate in the reader, `_gseg` also reads the ring SDPA's per-segment outputs.
- `qk_norm_rope`: per-head q / k RMSNorm and RoPE of a one-modality attention; `qkv_heads_norm_rope` also splits the
  qkv matmul output into heads and CFG segments.
- `route_weights`: the MoE router's tail after top-k (mask, L1 normalisation, scale).
- `embed_rows`: the preview PreAdapter's elementwise tail.
"""

from __future__ import annotations

import os
import zlib

import ttnn

from .mhc_mix import KERNEL_DIR, TILE, _plan, _work_defines, f32_bits

F32_TILE, BF16_TILE = TILE * TILE * 4, TILE * TILE * 2
_PROGRAMS: dict[tuple, tuple] = {}


def _cb(cores, index, tiles, dtype, page):
    return ttnn.CBDescriptor(
        total_size=tiles * page,
        core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)],
    )


def _ok(t: ttnn.Tensor, dtype) -> bool:
    return t.dtype == dtype and t.layout == ttnn.TILE_LAYOUT and not t.memory_config().is_sharded()


def _rows(t: ttnn.Tensor) -> int:
    rows = 1
    for s in list(t.padded_shape)[:-1]:
        rows *= s
    return rows


def _launch(io, kernels, cbs, phash, reader_addrs, writer_addrs):
    kernels[0].common_runtime_args = [t.buffer_address() for t in reader_addrs]
    kernels[1].common_runtime_args = [t.buffer_address() for t in writer_addrs]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    program.custom_program_hash = phash
    return ttnn.generic_op(io, program)


EW_A, EW_B, EW_OUT = 0, 1, 16
OP_SWIGLU, OP_GATE = 1, 2


def _pair_op(op: int, a: ttnn.Tensor, b: ttnn.Tensor, ct: int, a_stride: int, a_off: int, b_stride: int, b_off: int,
             out_shape) -> ttnn.Tensor:  # fmt: skip
    """Per position p = r * ct + c: compute(A page r * a_stride + a_off + c, B page r * b_stride + b_off + c) -> out
    page p (bf16)."""
    device = a.device()
    rt = _rows(a) // TILE
    out = ttnn.allocate_tensor_on_device(ttnn.Shape(out_shape), ttnn.bfloat16, ttnn.TILE_LAYOUT, device,
                                         a.memory_config())  # fmt: skip
    io = [a, out] if a is b else [a, b, out]
    key = ("pair", op, id(device), rt, ct, a_stride, a_off, b_stride, b_off, a.dtype, b.dtype) + tuple(
        t.memory_config().buffer_type for t in (a, b, out)
    )
    hit = _PROGRAMS.get(key)
    if hit is None:
        grid = device.compute_with_storage_grid_size()
        total = rt * ct
        _, cores = _plan(total, grid)
        wd = _work_defines(total, grid)
        page = lambda t: F32_TILE if t.dtype == ttnn.float32 else BF16_TILE  # noqa: E731
        cbs = [_cb(cores, EW_A, 2, a.dtype, page(a)), _cb(cores, EW_B, 2, b.dtype, page(b)),
               _cb(cores, EW_OUT, 2, ttnn.bfloat16, BF16_TILE)]  # fmt: skip
        reader_ct = [EW_A, EW_B, ct, a_stride, a_off, b_stride, b_off]
        reader_ct += (
            ttnn.TensorAccessorArgs(a).get_compile_time_args() + ttnn.TensorAccessorArgs(b).get_compile_time_args()
        )
        writer_ct = [EW_OUT, 1, ct] + ttnn.TensorAccessorArgs(out).get_compile_time_args()
        cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for idx, t in ((EW_A, a), (EW_B, b)):
            if t.dtype == ttnn.float32:
                modes[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes
        bits = lambda v: f"{f32_bits(v)}u"  # noqa: E731
        cd = wd + [("EW_OP", str(op)), ("B7", bits(7.0)), ("BM7", bits(-7.0)), ("B1702", bits(1.702)),
                   ("B1", bits(1.0))]  # fmt: skip
        kernels = [
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "reader_pair.cpp"), core_ranges=cores,
                                  compile_time_args=reader_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0, 0], config=ttnn.ReaderConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_mhc_mix.cpp"), core_ranges=cores,
                                  compile_time_args=writer_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0], config=ttnn.WriterConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "compute_pair.cpp"), core_ranges=cores,
                                  compile_time_args=[EW_A, EW_B, EW_OUT], runtime_args=ttnn.RuntimeArgs(),
                                  config=cfg, defines=cd),
        ]  # fmt: skip
        phash = zlib.crc32(repr(key[:2] + key[3:]).encode()) | (0x6D686340 << 32)
        hit = _PROGRAMS[key] = (kernels, cbs, phash)
    kernels, cbs, phash = hit
    return _launch(io, kernels, cbs, phash, [a, b], [out])


def swiglu7(h: ttnn.Tensor) -> ttnn.Tensor:
    """layers_magi2.swiglu7_halves(h) (fp32 math, bf16 out) as one op: h [1, 1, R, 2n] bf16 -> [1, 1, R, n] bf16."""
    assert _ok(h, ttnn.bfloat16), (h.dtype, h.layout)
    w = h.padded_shape[-1]
    assert w == h.shape[-1] and w % (2 * TILE) == 0, h.shape
    ct = w // (2 * TILE)
    return _pair_op(OP_SWIGLU, h, h, ct, 2 * ct, 0, 2 * ct, ct, list(h.shape)[:-1] + [w // 2])


def gate_mul(out: ttnn.Tensor, gate: ttnn.Tensor) -> ttnn.Tensor:
    """ttnn.multiply(to_f32(out), gate, input_tensor_b_activations=[sigmoid], dtype=bf16) as one op: out bf16,
    gate fp32, both [1, 1, R, C] -> bf16."""
    assert _ok(out, ttnn.bfloat16) and _ok(gate, ttnn.float32), (out.dtype, gate.dtype)
    assert list(out.padded_shape) == list(gate.padded_shape) and out.shape[-1] == out.padded_shape[-1], (
        out.padded_shape, gate.padded_shape)  # fmt: skip
    ct = out.padded_shape[-1] // TILE
    return _pair_op(OP_GATE, out, gate, ct, ct, 0, ct, 0, list(out.shape))


EW_G = 2


def gate_mul_g(out: ttnn.Tensor, g: ttnn.Tensor, head_tiles: int) -> ttnn.Tensor:
    """gate_mul(out, float(g) @ expand): out [1, 1, R, C] bf16, g [1, 1, R, 32] bf16 (column h: local head h's gate,
    h < C / (32 * head_tiles)), each head head_tiles column tiles of out -> bf16 [1, 1, R, C]."""
    assert _ok(out, ttnn.bfloat16) and _ok(g, ttnn.bfloat16), (out.dtype, g.dtype)
    ct = out.padded_shape[-1] // TILE
    assert out.shape[-1] == out.padded_shape[-1] and g.padded_shape[-1] == TILE and ct % head_tiles == 0
    assert ct // head_tiles <= TILE and _rows(g) == _rows(out), (out.padded_shape, g.padded_shape)
    device = out.device()
    rt = _rows(out) // TILE
    res = ttnn.allocate_tensor_on_device(out.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, device, out.memory_config())
    io = [out, g, res]
    key = ("gexp", id(device), rt, ct, head_tiles) + tuple(t.memory_config().buffer_type for t in io)
    hit = _PROGRAMS.get(key)
    if hit is None:
        grid = device.compute_with_storage_grid_size()
        total = rt * ct
        _, cores = _plan(total, grid)
        wd = _work_defines(total, grid) + [("GEXP_COPY", "1")]
        cbs = [_cb(cores, EW_A, 2, ttnn.bfloat16, BF16_TILE), _cb(cores, EW_B, 2, ttnn.float32, F32_TILE),
               _cb(cores, EW_G, 1, ttnn.bfloat16, BF16_TILE), _cb(cores, EW_OUT, 2, ttnn.bfloat16, BF16_TILE)]  # fmt: skip
        reader_ct = [EW_A, EW_B, EW_G, ct, head_tiles]
        reader_ct += (
            ttnn.TensorAccessorArgs(out).get_compile_time_args() + ttnn.TensorAccessorArgs(g).get_compile_time_args()
        )
        writer_ct = [EW_OUT, 1, ct] + ttnn.TensorAccessorArgs(res).get_compile_time_args()
        cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[EW_B] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes
        bits = lambda v: f"{f32_bits(v)}u"  # noqa: E731
        cd = wd + [("EW_OP", str(OP_GATE)), ("B7", bits(7.0)), ("BM7", bits(-7.0)), ("B1702", bits(1.702)),
                   ("B1", bits(1.0))]  # fmt: skip
        kernels = [
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "reader_gate_expand.cpp"), core_ranges=cores,
                                  compile_time_args=reader_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0, 0], config=ttnn.ReaderConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_mhc_mix.cpp"), core_ranges=cores,
                                  compile_time_args=writer_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0], config=ttnn.WriterConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "compute_pair.cpp"), core_ranges=cores,
                                  compile_time_args=[EW_A, EW_B, EW_OUT], runtime_args=ttnn.RuntimeArgs(),
                                  config=cfg, defines=cd),
        ]  # fmt: skip
        phash = zlib.crc32(repr(key[:1] + key[2:]).encode()) | (0x6D686352 << 32)
        hit = _PROGRAMS[key] = (kernels, cbs, phash)
    kernels, cbs, phash = hit
    return _launch(io, kernels, cbs, phash, [out, g], [res])


QK_X, QK_CS, QK_W, QK_RS, QK_N, QK_NR, QK_ROT, QK_Z, QK_OUT = 0, 1, 2, 3, 4, 5, 6, 7, 16


def qk_norm_rope(q: ttnn.Tensor, k: ttnn.Tensor, wq: ttnn.Tensor, wk: ttnn.Tensor, cos: ttnn.Tensor,
                 sin_s: ttnn.Tensor, *, eps: float, half: int) -> tuple[ttnn.Tensor, ttnn.Tensor]:  # fmt: skip
    """rope.apply(norm.exact(x), dtype=bf16) for x = q (weight wq) and k (wk) in one op (one-modality norms, RoPE with
    the in-reader rotation): q / k [1, H, R, D] bf16 (D = 128), wq / wk [1, 1, 32, D] fp32 (the norms' _weight_bcast),
    cos / sin_s [1, 1, R, D] fp32 (PartialRope.cos / sin_s) -> (q', k') bf16 like q / k."""
    for t in (q, k):
        assert _ok(t, ttnn.bfloat16), (t.dtype, t.layout)
    for t in (wq, wk, cos, sin_s):
        assert _ok(t, ttnn.float32), (t.dtype, t.layout)
    D = q.padded_shape[-1]
    # k may have fewer heads than q (GQA, kv heads not repeated); the kernels address k units from UT on
    qp, kp = list(q.padded_shape), list(k.padded_shape)
    assert D == q.shape[-1] and D == 4 * TILE and kp[0] == qp[0] and kp[2:] == qp[2:], (q.shape, k.shape)
    assert list(wq.padded_shape)[-2:] == [TILE, D] and list(wk.padded_shape)[-2:] == [TILE, D]
    assert half > 0 and half % 16 == 0 and 2 * half <= D, half
    assert cos.padded_shape[-1] == D and list(sin_s.padded_shape) == list(cos.padded_shape)
    ut = _rows(q) // TILE  # row tiles per tensor (heads x row tiles)
    utk = _rows(k) // TILE
    rtm = _rows(cos) // TILE
    assert ut % rtm == 0 and utk % rtm == 0, (ut, utk, rtm)
    device = q.device()
    alloc = lambda t: ttnn.allocate_tensor_on_device(t.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, device,  # noqa: E731
                                                     t.memory_config())  # fmt: skip
    oq, ok = alloc(q), alloc(k)
    io = [q, k, wq, wk, cos, sin_s, oq, ok]
    # units row-tile-major (q heads, then k heads, per row tile): each row tile's fp32 cos / sin read once
    key = ("qknr", id(device), ut, utk, rtm, half, f32_bits(eps)) + tuple(t.memory_config().buffer_type for t in io)
    hit = _PROGRAMS.get(key)
    if hit is None:
        grid = device.compute_with_storage_grid_size()
        total = ut + utk
        _, cores = _plan(total, grid)
        wd = _work_defines(total, grid) + [("QK_RMAJ", "1"), ("QK_RTM", str(rtm))]
        if utk != ut:
            wd.append(("QK_HK", str(utk // rtm)))
        f = lambda i, n: _cb(cores, i, n, ttnn.float32, F32_TILE)  # noqa: E731
        cbs = [_cb(cores, QK_X, 8, ttnn.bfloat16, BF16_TILE), f(QK_CS, 16), f(QK_W, 8), f(QK_RS, 1), f(QK_N, 4),
               f(QK_NR, 4), f(QK_ROT, 4), f(QK_Z, 1), _cb(cores, QK_OUT, 2, ttnn.bfloat16, BF16_TILE)]  # fmt: skip
        reader_ct = [QK_X, QK_CS, QK_W, QK_NR, QK_ROT, QK_Z, ut, rtm, half // 16]
        for t in (q, k, wq, wk, cos, sin_s):
            reader_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        writer_ct = [QK_OUT, ut] + ttnn.TensorAccessorArgs(oq).get_compile_time_args()
        writer_ct += ttnn.TensorAccessorArgs(ok).get_compile_time_args()
        compute_ct = [QK_X, QK_CS, QK_W, QK_RS, QK_N, QK_NR, QK_ROT, QK_OUT, ut, f32_bits(1.0 / D), f32_bits(eps)]
        cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for idx in (QK_CS, QK_W, QK_RS, QK_N, QK_ROT):
            modes[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes
        kernels = [
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "reader_qk_norm_rope.cpp"), core_ranges=cores,
                                  compile_time_args=reader_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0] * 6, config=ttnn.ReaderConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_qk_norm_rope.cpp"), core_ranges=cores,
                                  compile_time_args=writer_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0, 0], config=ttnn.WriterConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "compute_qk_norm_rope.cpp"), core_ranges=cores,
                                  compile_time_args=compute_ct, runtime_args=ttnn.RuntimeArgs(), config=cfg,
                                  defines=wd),
        ]  # fmt: skip
        phash = zlib.crc32(repr(key[:1] + key[2:]).encode()) | (0x6D686341 << 32)
        hit = _PROGRAMS[key] = (kernels, cbs, phash)
    kernels, cbs, phash = hit
    _launch(io, kernels, cbs, phash, [q, k, wq, wk, cos, sin_s], [oq, ok])
    return oq, ok


QK_V = 8


def qkv_heads_norm_rope(qkv: ttnn.Tensor, heads: int, r0: int, wq: ttnn.Tensor, wk: ttnn.Tensor, cos: ttnn.Tensor,
                        sin_s: ttnn.Tensor, *, eps: float, half: int) -> list[ttnn.Tensor]:  # fmt: skip
    """nlp_create_qkv_heads(qkv, heads, heads) -> q, k, v [1, H, R, 128]; q / k = qk_norm_rope(q, k, ...);
    then each sliced to the row segments [0, r0) and [r0, R) (r0 = R: one segment) as one op. qkv [1, 1, R, 3 H 128]
    bf16 -> [q_0, k_0, v_0] (+ [q_1, k_1, v_1]) bf16 [1, H, R_s, 128]; the same values (qk_norm_rope's compute kernel).
    """
    for t in (wq, wk, cos, sin_s):
        assert _ok(t, ttnn.float32), (t.dtype, t.layout)
    assert _ok(qkv, ttnn.bfloat16), (qkv.dtype, qkv.layout)
    D = 4 * TILE
    R = qkv.padded_shape[-2]
    assert list(qkv.padded_shape) == [1, 1, R, 3 * heads * D] and qkv.shape[-1] == 3 * heads * D, qkv.shape
    assert qkv.shape[-2] == R and R % TILE == 0 and r0 % TILE == 0 and 0 < r0 <= R, (qkv.shape, r0)
    assert half > 0 and half % 16 == 0 and 2 * half <= D, half
    assert list(cos.padded_shape)[-2:] == [R, D] and list(sin_s.padded_shape) == list(cos.padded_shape)
    assert list(wq.padded_shape)[-2:] == [TILE, D] and list(wk.padded_shape)[-2:] == [TILE, D]
    rt, r0t = R // TILE, r0 // TILE
    ut = heads * rt
    device = qkv.device()
    mc = qkv.memory_config()
    segs = [(0, r0)] + ([(r0, R)] if r0 < R else [])
    outs = [[ttnn.allocate_tensor_on_device(ttnn.Shape([1, heads, b - a, D]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device,
                                            mc) for _ in range(3)] for a, b in segs]  # fmt: skip
    q0, k0, v0 = outs[0]
    q1, k1, v1 = outs[-1]  # one segment: the same tensors (never addressed: r < R0T always)
    io = [qkv, wq, wk, cos, sin_s] + [t for o in outs for t in o]
    key = ("qkh", id(device), rt, r0t, heads, half, f32_bits(eps)) + tuple(
        t.memory_config().buffer_type for t in io[:6]
    )
    hit = _PROGRAMS.get(key)
    if hit is None:
        grid = device.compute_with_storage_grid_size()
        total = 2 * ut
        _, cores = _plan(total, grid)
        wd = _work_defines(total, grid) + [("V_TOTAL", str(ut)), ("QK_RMAJ", "1"), ("QK_RTM", str(rt))]
        f = lambda i, n: _cb(cores, i, n, ttnn.float32, F32_TILE)  # noqa: E731
        cbs = [_cb(cores, QK_X, 8, ttnn.bfloat16, BF16_TILE), f(QK_CS, 16), f(QK_W, 8), f(QK_RS, 1), f(QK_N, 4),
               f(QK_NR, 4), f(QK_ROT, 4), f(QK_Z, 1), _cb(cores, QK_V, 4, ttnn.bfloat16, BF16_TILE),
               _cb(cores, QK_OUT, 2, ttnn.bfloat16, BF16_TILE)]  # fmt: skip
        reader_ct = [QK_X, QK_CS, QK_W, QK_NR, QK_ROT, QK_Z, ut, rt, half // 16, QK_V, r0t]
        for t in (qkv, wq, wk, cos, sin_s, v0, v1):
            reader_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        writer_ct = [QK_OUT, ut, rt, r0t]
        for t in (q0, k0, q1, k1):
            writer_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        compute_ct = [QK_X, QK_CS, QK_W, QK_RS, QK_N, QK_NR, QK_ROT, QK_OUT, ut, f32_bits(1.0 / D), f32_bits(eps)]
        cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for idx in (QK_CS, QK_W, QK_RS, QK_N, QK_ROT):
            modes[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes
        kernels = [
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "reader_qkv_heads.cpp"), core_ranges=cores,
                                  compile_time_args=reader_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0] * 7, config=ttnn.ReaderConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_qkv_heads.cpp"), core_ranges=cores,
                                  compile_time_args=writer_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0] * 4, config=ttnn.WriterConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "compute_qk_norm_rope.cpp"), core_ranges=cores,
                                  compile_time_args=compute_ct, runtime_args=ttnn.RuntimeArgs(), config=cfg,
                                  defines=wd),
        ]  # fmt: skip
        phash = zlib.crc32(repr(key[:1] + key[2:]).encode()) | (0x6D686368 << 32)
        hit = _PROGRAMS[key] = (kernels, cbs, phash)
    kernels, cbs, phash = hit
    _launch(io, kernels, cbs, phash, [qkv, wq, wk, cos, sin_s, v0, v1], [q0, k0, q1, k1])
    return [t for o in outs for t in o]


def gate_mul_gseg(outs: list[ttnn.Tensor], g: ttnn.Tensor, head_tiles: int) -> ttnn.Tensor:
    """gate_mul_g(nlp_concat_heads(concat(outs, dim=2)), g, head_tiles) as one op: outs = the SDPA's
    per-segment outputs [1, H, R_s, 128] bf16 (one or two), g [1, 1, R, 32] bf16 -> bf16 [1, 1, R, H * 128]."""
    assert 1 <= len(outs) <= 2 and _ok(g, ttnn.bfloat16), (len(outs), g.dtype)
    for t in outs:
        assert _ok(t, ttnn.bfloat16) and t.shape[-1] == t.padded_shape[-1] == head_tiles * TILE, t.padded_shape
        assert t.shape[-2] == t.padded_shape[-2] and t.shape[-2] % TILE == 0, t.shape
    H = outs[0].shape[1]
    assert all(t.shape[1] == H for t in outs) and H <= TILE
    R = sum(t.shape[-2] for t in outs)
    r0 = outs[0].shape[-2]
    assert g.padded_shape[-1] == TILE and _rows(g) == R, (g.padded_shape, R)
    ct = H * head_tiles
    device = g.device()
    res = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, R, ct * TILE]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device,
                                         outs[0].memory_config())  # fmt: skip
    a0, a1 = outs[0], outs[-1]
    io = list(outs) + [g, res]
    rt = R // TILE
    key = ("gseg", id(device), rt, r0 // TILE, ct, head_tiles) + tuple(t.memory_config().buffer_type for t in io)
    hit = _PROGRAMS.get(key)
    if hit is None:
        grid = device.compute_with_storage_grid_size()
        total = rt * ct
        _, cores = _plan(total, grid)
        wd = _work_defines(total, grid)
        cbs = [_cb(cores, EW_A, 2, ttnn.bfloat16, BF16_TILE), _cb(cores, EW_B, 2, ttnn.float32, F32_TILE),
               _cb(cores, EW_G, 1, ttnn.bfloat16, BF16_TILE), _cb(cores, EW_OUT, 2, ttnn.bfloat16, BF16_TILE)]  # fmt: skip
        reader_ct = [EW_A, EW_B, EW_G, ct, head_tiles, rt, r0 // TILE]
        for t in (a0, a1, g):
            reader_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        writer_ct = [EW_OUT, 1, ct] + ttnn.TensorAccessorArgs(res).get_compile_time_args()
        cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[EW_B] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes
        bits = lambda v: f"{f32_bits(v)}u"  # noqa: E731
        cd = wd + [("EW_OP", str(OP_GATE)), ("B7", bits(7.0)), ("BM7", bits(-7.0)), ("B1702", bits(1.702)),
                   ("B1", bits(1.0))]  # fmt: skip
        kernels = [
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "reader_gate_expand_segments.cpp"), core_ranges=cores,
                                  compile_time_args=reader_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0, 0, 0], config=ttnn.ReaderConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_mhc_mix.cpp"), core_ranges=cores,
                                  compile_time_args=writer_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0], config=ttnn.WriterConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "compute_pair.cpp"), core_ranges=cores,
                                  compile_time_args=[EW_A, EW_B, EW_OUT], runtime_args=ttnn.RuntimeArgs(),
                                  config=cfg, defines=cd),
        ]  # fmt: skip
        phash = zlib.crc32(repr(key[:1] + key[2:]).encode()) | (0x6D686369 << 32)
        hit = _PROGRAMS[key] = (kernels, cbs, phash)
    kernels, cbs, phash = hit
    return _launch([a0, a1, g, res] if len(outs) == 2 else [a0, g, res], kernels, cbs, phash, [a0, a1, g], [res])


RT_S, RT_M, RT_RAW, RT_D, RT_OUT, RT_PK = 0, 1, 2, 3, 16, 4


def route_weights(scores: ttnn.Tensor, indices: ttnn.Tensor, k: int, scale: float, pack: bool = False) -> ttnn.Tensor:
    """The MoE router's tail after ttnn.topk as one op: scores [1, h, S, E] fp32 (sigmoid of the logits), indices
    [1, h, S, k] uint16 / uint32 TILE (top-k of scores + bias) -> fp32 [1, h, S, E] = scores * mask /
    clamp(sum(scores * mask), 1e-12) * scale (mask: 1 at the top-k experts), the row sum in ttnn.sum's SFPU order.
    pack: instead of the dense weights a [1, h, S, 2k] bf16 tile per row tile (the top-k ids, then their weights
    rounded to bf16, nearest even), packed by the writer from the weight tiles in L1."""
    import numpy as np

    assert _ok(scores, ttnn.float32), (scores.dtype, scores.layout)
    idx32 = indices.dtype in (ttnn.uint32, ttnn.int32)
    assert (
        (indices.dtype == ttnn.uint16 or idx32)
        and indices.layout == ttnn.TILE_LAYOUT
        and not indices.memory_config().is_sharded()
    ), (indices.dtype, indices.layout, indices.memory_config())
    E = scores.padded_shape[-1]
    assert E == scores.shape[-1] and E % TILE == 0 and indices.padded_shape[-1] == TILE and k <= TILE
    assert list(indices.padded_shape)[:-1] == list(scores.padded_shape)[:-1], (
        indices.padded_shape,
        scores.padded_shape,
    )
    units, et = _rows(scores) // TILE, E // TILE
    device = scores.device()
    if pack:
        out = ttnn.allocate_tensor_on_device(ttnn.Shape(list(scores.shape)[:-1] + [2 * k]), ttnn.bfloat16,
                                             ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    else:
        out = ttnn.allocate_tensor_on_device(
            scores.shape, ttnn.float32, ttnn.TILE_LAYOUT, device, scores.memory_config()
        )
    io = [scores, indices, out]
    key = ("route", id(device), units, et, k, f32_bits(scale), idx32, pack) + tuple(
        t.memory_config().buffer_type for t in io
    )
    hit = _PROGRAMS.get(key)
    if hit is None:
        grid = device.compute_with_storage_grid_size()
        _, cores = _plan(units, grid)
        wd = _work_defines(units, grid)
        f = lambda i, n: _cb(cores, i, n, ttnn.float32, F32_TILE)  # noqa: E731
        cbs = [f(RT_S, 2 * et), f(RT_M, 2 * et), f(RT_RAW, 2), f(RT_D, 1), f(RT_OUT, 2 * et)]
        if pack:  # the writer's private index tile + packed tile
            cbs.append(ttnn.CBDescriptor(total_size=TILE * TILE * (4 if idx32 else 2) + BF16_TILE, core_ranges=cores,
                                         format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=RT_PK,
                                         data_format=ttnn.bfloat16, page_size=BF16_TILE)]))  # fmt: skip
        reader_ct = [RT_S, RT_M, RT_RAW, et, k, E, TILE * TILE * (4 if idx32 else 2)]
        reader_ct += ttnn.TensorAccessorArgs(scores).get_compile_time_args()
        reader_ct += ttnn.TensorAccessorArgs(indices).get_compile_time_args()
        writer_ct = [RT_OUT, et, 1] + ttnn.TensorAccessorArgs(out).get_compile_time_args()
        if pack:
            writer_ct = [RT_OUT, RT_PK, et, k, TILE * TILE * (4 if idx32 else 2)]
            writer_ct += ttnn.TensorAccessorArgs(indices).get_compile_time_args()
            writer_ct += ttnn.TensorAccessorArgs(out).get_compile_time_args()
        fmax = float(np.finfo(np.float32).max)
        compute_ct = [RT_S, RT_M, RT_D, RT_OUT, et, f32_bits(1e-12), f32_bits(fmax), f32_bits(scale)]
        cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        cfg.dst_full_sync_en = True
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for idx in (RT_S, RT_M, RT_D):
            modes[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes
        kernels = [
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "reader_route.cpp"), core_ranges=cores,
                                  compile_time_args=reader_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0, 0], config=ttnn.ReaderConfigDescriptor(),
                                  defines=wd + [("RT_IDX32", str(int(idx32)))]),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_route_pack.cpp" if pack else "writer_mhc_mix.cpp"),
                                  core_ranges=cores, compile_time_args=writer_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0, 0] if pack else [0], config=ttnn.WriterConfigDescriptor(),
                                  defines=wd + [("RT_IDX32", str(int(idx32)))]),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "compute_route.cpp"), core_ranges=cores,
                                  compile_time_args=compute_ct, runtime_args=ttnn.RuntimeArgs(), config=cfg,
                                  defines=wd),
        ]  # fmt: skip
        phash = zlib.crc32(repr(key[:1] + key[2:]).encode()) | (0x6D686342 << 32)
        hit = _PROGRAMS[key] = (kernels, cbs, phash)
    kernels, cbs, phash = hit
    return _launch(io, kernels, cbs, phash, [scores, indices], [indices, out] if pack else [out])


EM_IN, EM_MB, EM_RV, EM_RAW, EM_OUT = 0, 1, 2, 3, 16


def embed_rows(v, a, text, m0, m1, m2, noisy, keep, e_t, e_0) -> ttnn.Tensor:
    """Magi2PreviewTransformer.embed's elementwise tail as one op: v / a / text fp32 [1, 1, R, C], masks
    m0 / m1 / m2 / noisy fp32 [1, 1, R, 1], keep / e_t / e_0 fp32 [1, 1, 1, C] -> bf16((v * m0 + a * m1 + text) * keep
    + (noisy * e_t + m2 * e_0)) [1, 1, R, C], the same fp32 ops in the same order (9 binary ops + typecast on
    [R, C] fp32 -> one op)."""
    for t in (v, a, text, m0, m1, m2, noisy, keep, e_t, e_0):
        assert _ok(t, ttnn.float32), (t.dtype, t.layout)
    C = v.padded_shape[-1]
    assert C == v.shape[-1] and C % TILE == 0
    for t in (a, text):
        assert list(t.padded_shape) == list(v.padded_shape), (t.padded_shape, v.padded_shape)
    rows = _rows(v)
    for t in (m0, m1, m2, noisy):
        assert _rows(t) == rows and t.padded_shape[-1] == TILE, t.padded_shape
    for t in (keep, e_t, e_0):
        assert _rows(t) == TILE and t.padded_shape[-1] == C, t.padded_shape
    device = v.device()
    out = ttnn.allocate_tensor_on_device(v.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, device, v.memory_config())
    ins = [v, a, text, m0, m1, m2, noisy, keep, e_t, e_0]
    io = ins + [out]
    ct = C // TILE
    key = ("emb", id(device), rows // TILE, ct) + tuple(t.memory_config().buffer_type for t in io)
    hit = _PROGRAMS.get(key)
    if hit is None:
        grid = device.compute_with_storage_grid_size()
        total = (rows // TILE) * ct
        _, cores = _plan(total, grid)
        wd = _work_defines(total, grid)
        f = lambda i, n: _cb(cores, i, n, ttnn.float32, F32_TILE)  # noqa: E731
        cbs = [f(EM_IN, 6), f(EM_MB, 8), f(EM_RV, 6), f(EM_RAW, 4), _cb(cores, EM_OUT, 2, ttnn.bfloat16, BF16_TILE)]
        reader_ct = [EM_IN, EM_MB, EM_RV, EM_RAW, ct]
        for t in ins:
            reader_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        writer_ct = [EM_OUT, 1, ct] + ttnn.TensorAccessorArgs(out).get_compile_time_args()
        cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        cfg.dst_full_sync_en = True
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for idx in (EM_IN, EM_MB, EM_RV):
            modes[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes
        kernels = [
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "reader_embed.cpp"), core_ranges=cores,
                                  compile_time_args=reader_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0] * 10, config=ttnn.ReaderConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_mhc_mix.cpp"), core_ranges=cores,
                                  compile_time_args=writer_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0], config=ttnn.WriterConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "compute_embed.cpp"), core_ranges=cores,
                                  compile_time_args=[EM_IN, EM_MB, EM_RV, EM_OUT, ct],
                                  runtime_args=ttnn.RuntimeArgs(), config=cfg, defines=wd),
        ]  # fmt: skip
        phash = zlib.crc32(repr(key[:1] + key[2:]).encode()) | (0x6D686343 << 32)
        hit = _PROGRAMS[key] = (kernels, cbs, phash)
    kernels, cbs, phash = hit
    return _launch(io, kernels, cbs, phash, ins, [out])
