# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Layer-chain kernels of the MAGI-2 preview layer (stage 4, a36), each one `ttnn.generic_op` replacing a chain of
ttnn ops with the same fp32 SFPU arithmetic (bit-identical by construction; each is self-checked bitwise against the
ttnn chain on its first call per shape by the caller and switched off for good on a mismatch):

- `swiglu7`: swiglu7_halves on fp32 math (typecast, two slices, two multiplies with input activations) -> one op.
- `gate_mul`: the attention output gate bf16(out * sigmoid(gate)) (typecast + multiply) -> one op.
- `qk_norm_rope`: q and k of a one-modality attention: row_sumsq, (x / D + eps), rsqrt, norm_apply, rope_apply
  (5 ops per tensor, fp32 [R, 128] in DRAM between them) -> one op for both tensors.
- `route_probs` / `route_divide`: MultiHeadMoE.route()'s tail after top-k (9 ops -> 4).
- `embed_rows`: the PreAdapter's elementwise tail (9 binary ops + typecast on fp32 [R, 12288] -> one op).
- elsewhere, switched here: mhc_coef's Sinkhorn logits (coefres), the Sinkhorn kernel from the logits (hsk, skq),
  norm_apply's own rsqrt (nrs), the router kernel's sigmoid / bias epilogue (rte), the post-stats finish inside the
  coefficient pass (fincoef), the coefficient pass on multi-modality layers (coef3), router logits pairs (router2/4).

Switches (ALL_SET and NEW_SET on by default; MAGI2_A36=0 turns them off, MAGI2_A36_<NAME>=0/1 each).
"""

from __future__ import annotations

import os
import zlib

import ttnn

from .mhc_mix import KERNEL_DIR, TILE, _plan, _work_defines, f32_bits

_ALL = os.environ.get("MAGI2_A36", "1") == "1"  # on by default (stage 4 lead: 252272 / 252282, bit-identical)
# MAGI2_A36=1 turns on all but "dm" (no gain, job 252018), "postpair" and "postv2" (bit-identical but slower in the
# pass: 252066 postv2 0.4656 -> 0.4719 s, postpair 0.4711 -> 0.4748)
ALL_SET = ("swiglu", "gate", "qk", "coefres", "router2", "router4")
# nrs: MultiModalityRMSNorm.exact's (ss / dim + eps) and rsqrt inside norm_apply; hsk: MHCSinkhorn.from_affine's max,
# subtract, exp, Sinkhorn steps, slice and bf16 typecast as one op (mhc_mix.mhc_sinkhorn_steps(logits=True))
# skq: hsk's Sinkhorn kernel on half token-tiles (SFPU on one face, twice the cores; mhc_mix.mhc_sinkhorn_steps)
# rtw: route()'s tail after top-k (mask, normalisation, scale) in 4 ops instead of 9 (bit-identical)
# emb: the PreAdapter's elementwise tail (row select, text rows, time channels, bf16) as one op
# pmss (not in the set: rejected, job 252232): the pre mix also makes its output's partial row sums of squares and
# the pre-norm folds them (no row_sumsq); another fp32 order: the norm differs by 1 bf16 ulp in ~1e-5 of the values,
# which after 40 layers' routing gave PCC 0.986 vs off in the pass, and no measurable gain
# rte: route()'s sigmoid and bias add in the router kernel's epilogue (router2 / router4)
# fincoef: the post-stats finish op and the coefficient pass (mhc_coef) as one op (mhc_stats.mhc_fincoef)
# coef3: the coefficient pass (and coefres) on the multi-modality layers too (select_rows in the kernel)
NEW_SET = ("nrs", "hsk", "skq", "rtw", "emb", "rte", "fincoef", "coef3")
# a42 (stage 4, layer-chain rewrite), opt-in until measured (MAGI2_A42=1 or MAGI2_A36_<NAME>=1 each):
# postv3: mhc_post_stats' mix as two SFPI passes of two outputs per column tile from compact coefficient tiles (no
# per-tile coefficient broadcasts or operand copies per term; mode 0's arithmetic, bit-identical, self-checked)
# postdeep: mhc_post_stats' stream / y CBs two units deep (reads overlap the stats phase; data movement only)
# presk: the pre mix and the Sinkhorn kernel (hsk) as one op on disjoint cores (mhc_mix.mhc_mix_sk); bit-identical
# prev3: the pre mix as one SFPI pass per column tile from a compact coefficient tile (mhc_mix mode 4); bit-identical
# postv3ss: with postv3, the stats' sum of squares as SFPI passes over 7 + 7 + 2 tiles (same order; bit-identical)
# Shared host a42k1: presk bitwise and faster (0.143 -> 0.098 ms at 928 rows); prev3 bitwise, ~no gain (the pre mix
# is DRAM bound: 0.088 -> 0.086 ms); postv3 / postv3ss NOT bitwise and no faster (0.262 -> 0.281 ms: the post mix
# is DRAM bound too, 0.185 ms without the stats), postdeep bitwise but slower (0.334 ms): those three stay out.
# postrb: mhc_post_stats' unit reads / writes under one barrier each (a42dm1: bitwise, 0.266 -> 0.253 ms at 928 rows,
# 0.474 -> 0.453 at 1888)
A42_SET = ("presk", "prev3", "postrb")
# postrm (opt-in until measured): mhc_post_stats' units dealt row-major (coefficient setup once per row tile per core)
# a50 (ported from a42's branch, opt-in until measured at full size): postrot = mhc_post_stats' per-core column
# order rotated (DRAM bank spread); qkrm = qk_norm_rope's units row-tile-major, cos / sin read once per row tile
A42_OFF = ("postv3", "postdeep", "postv3ss", "postrm", "postrot", "qkrm")
# A42_SET (+ router gres) default on since 253568: CFG step 0.4174 -> 0.4004 s, bit-identical; MAGI2_A42=0 turns it off
_A42 = os.environ.get("MAGI2_A42", "1") == "1"
# Session 18 defaults at full size (254710, 160 W, with MAGI2_ROWSPLIT): qkrm on (bit-identical, -8..-15 ms per step);
# router4 off so router2 + MAGI2_ROUTER_GC4 runs (bit-identical, -10..-15 ms)
S18_ON, S18_OFF = ("qkrm",), ("router4",)
A36 = {k: os.environ.get(f"MAGI2_A36_{k.upper()}",
                         "1" if k in S18_ON or (k not in S18_OFF and ((_ALL and k in ALL_SET + NEW_SET) or (_A42 and k in A42_SET)))
                         else "0") == "1"
       for k in ALL_SET + NEW_SET + ("postv2", "postpair", "dm", "pmss") + A42_SET + A42_OFF}  # fmt: skip
# a73 "qkrmg": qkrm also with GQA k (the refiner's 8 q + 2 kv heads; qk_norm_rope). Default on: bit-identical
# (velocity maxdiff 0), refiner CFG pass 9.96-10.03 -> 9.83-9.97 s (256911, functional c03u14, 3x alternated)
A36["qkrmg"] = os.environ.get("MAGI2_A36_QKRMG", "1") == "1"
# a73 "gexpc": gate_mul_g's reader builds a head's fp32 gate tile once and copies it in L1 for the head's other column
# tiles (1024 scalar stores per tile before). Opt-in until measured; with the refiner's gexp (MAGI2_RF_GEXP).
A36["gexpc"] = os.environ.get("MAGI2_A36_GEXPC", "0") == "1"
CHECKED: dict = {}  # (name, shape key) -> bitwise equal to the ttnn chain on the first call
# MAGI2_A36_SELFCHECK=0: no first-call comparison against the ttnn chains (each costs the chain's ops, their first
# compile and a device-to-host read of device 0's shards; the kernels are bit-identical in test_a36_kernels)
SELFCHECK = os.environ.get("MAGI2_A36_SELFCHECK", "1") != "0"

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
        t.memory_config().buffer_type for t in (a, b, out))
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
        reader_ct += ttnn.TensorAccessorArgs(a).get_compile_time_args() + ttnn.TensorAccessorArgs(b).get_compile_time_args()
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
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "reader_a36_pair.cpp"), core_ranges=cores,
                                  compile_time_args=reader_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0, 0], config=ttnn.ReaderConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_mhc_mix.cpp"), core_ranges=cores,
                                  compile_time_args=writer_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0], config=ttnn.WriterConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "compute_a36_pair.cpp"), core_ranges=cores,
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


# a52: gate_mul with the gate expanded in the reader from linear_g's [R, 32] bf16 output (column h = local head h,
# broadcast over the head's columns) instead of the expand matmul's fp32 [R, C] (the same fp32 values: exact).
# MAGI2_A52_GEXP=0: the expand matmul + gate_mul.
A36["gexp"] = os.environ.get("MAGI2_A52_GEXP", "1") != "0"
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
    gcopy = bool(A36.get("gexpc", False))  # a73: a head's gate tile copied in L1 for its other column tiles
    key = ("gexp", id(device), rt, ct, head_tiles, gcopy) + tuple(t.memory_config().buffer_type for t in io)
    hit = _PROGRAMS.get(key)
    if hit is None:
        grid = device.compute_with_storage_grid_size()
        total = rt * ct
        _, cores = _plan(total, grid)
        wd = _work_defines(total, grid) + ([("GEXP_COPY", "1")] if gcopy else [])
        cbs = [_cb(cores, EW_A, 2, ttnn.bfloat16, BF16_TILE), _cb(cores, EW_B, 2, ttnn.float32, F32_TILE),
               _cb(cores, EW_G, 1, ttnn.bfloat16, BF16_TILE), _cb(cores, EW_OUT, 2, ttnn.bfloat16, BF16_TILE)]  # fmt: skip
        reader_ct = [EW_A, EW_B, EW_G, ct, head_tiles]
        reader_ct += ttnn.TensorAccessorArgs(out).get_compile_time_args() + ttnn.TensorAccessorArgs(g).get_compile_time_args()
        writer_ct = [EW_OUT, 1, ct] + ttnn.TensorAccessorArgs(res).get_compile_time_args()
        cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[EW_B] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes
        bits = lambda v: f"{f32_bits(v)}u"  # noqa: E731
        cd = wd + [("EW_OP", str(OP_GATE)), ("B7", bits(7.0)), ("BM7", bits(-7.0)), ("B1702", bits(1.702)),
                   ("B1", bits(1.0))]  # fmt: skip
        kernels = [
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "reader_a52_gexp.cpp"), core_ranges=cores,
                                  compile_time_args=reader_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0, 0], config=ttnn.ReaderConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_mhc_mix.cpp"), core_ranges=cores,
                                  compile_time_args=writer_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0], config=ttnn.WriterConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "compute_a36_pair.cpp"), core_ranges=cores,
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
    # a51: k may have fewer heads than q (GQA: kv heads not repeated); the kernels address k units from UT on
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
    # a42 "qkrm": units row-tile-major, the cos / sin tables read once per row tile. Its unit order assumes as many k
    # heads as q heads, so not with a51's GQA k (utk != ut: the refiner's unrepeated kv heads)
    # a73 "qkrmg": the row-tile-major order with GQA k too (period q heads + k heads per row tile, QK_HK): each row
    # tile's fp32 cos / sin tables are read from DRAM once instead of once per head (10x at the refiner's 8 + 2)
    rmaj = bool(A36["qkrm"]) and (utk == ut or bool(A36.get("qkrmg", False)))
    key = ("qknr", id(device), ut, rtm, half, f32_bits(eps)) + tuple(t.memory_config().buffer_type for t in io) + (
        ("rmaj",) if rmaj else ())
    if utk != ut:
        key = key + ("utk", utk)
    hit = _PROGRAMS.get(key)
    if hit is None:
        grid = device.compute_with_storage_grid_size()
        total = ut + utk
        _, cores = _plan(total, grid)
        wd = _work_defines(total, grid) + ([("QK_RMAJ", "1"), ("QK_RTM", str(rtm))] if rmaj else [])
        if rmaj and utk != ut:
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
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "reader_a36_qknr.cpp"), core_ranges=cores,
                                  compile_time_args=reader_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0] * 6, config=ttnn.ReaderConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_a36_qknr.cpp"), core_ranges=cores,
                                  compile_time_args=writer_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0, 0], config=ttnn.WriterConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "compute_a36_qknr.cpp"), core_ranges=cores,
                                  compile_time_args=compute_ct, runtime_args=ttnn.RuntimeArgs(), config=cfg,
                                  defines=wd),
        ]  # fmt: skip
        phash = zlib.crc32(repr(key[:1] + key[2:]).encode()) | (0x6D686341 << 32)
        hit = _PROGRAMS[key] = (kernels, cbs, phash)
    kernels, cbs, phash = hit
    _launch(io, kernels, cbs, phash, [q, k, wq, wk, cos, sin_s], [oq, ok])
    return oq, ok


# a68 (stage 4 session 19, small ops around the preview attention), bit-identical data movement:
# qkh: qk_norm_rope reading q / k from the qkv matmul's output and writing q / k / v per CFG segment in the layout
#   ring SDPA reads (no nlp_create_qkv_heads, no per-segment slices); the compute kernel is qk_norm_rope's.
# gseg: gate_mul_g reading the SDPA's per-segment outputs (no concat, no nlp_concat_heads).
# MAGI2_A68=0 turns both off, MAGI2_A68_QKH / MAGI2_A68_GSEG each.
_A68 = os.environ.get("MAGI2_A68", "1") == "1"
# rtp: with ring2, rtw1 writing ring2.pack_routing's packed ids / bf16 weights (no dense weights, no pack op)
# rtw1: route()'s tail after top-k (route_probs, ttnn.sum, clamp, route_divide) as one op (route_weights mode 3)
for _k in ("qkh", "gseg", "rtw1", "rtp"):
    A36[_k] = os.environ.get(f"MAGI2_A68_{_k.upper()}", "1" if _A68 else "0") == "1"
QK_V = 8


def qkv_heads_norm_rope(qkv: ttnn.Tensor, heads: int, r0: int, wq: ttnn.Tensor, wk: ttnn.Tensor, cos: ttnn.Tensor,
                        sin_s: ttnn.Tensor, *, eps: float, half: int) -> list[ttnn.Tensor]:  # fmt: skip
    """a68 "qkh": nlp_create_qkv_heads(qkv, heads, heads) -> q, k, v [1, H, R, 128]; q / k = qk_norm_rope(q, k, ...);
    then each sliced to the row segments [0, r0) and [r0, R) (r0 = R: one segment) as one op. qkv [1, 1, R, 3 H 128]
    bf16 -> [q_0, k_0, v_0] (+ [q_1, k_1, v_1]) bf16 [1, H, R_s, 128]; the same values (qk_norm_rope's compute kernel)."""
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
    rmaj = bool(A36["qkrm"])
    key = ("qkh", id(device), rt, r0t, heads, half, f32_bits(eps), rmaj) + tuple(
        t.memory_config().buffer_type for t in io[:6])
    hit = _PROGRAMS.get(key)
    if hit is None:
        grid = device.compute_with_storage_grid_size()
        total = 2 * ut
        _, cores = _plan(total, grid)
        wd = _work_defines(total, grid) + [("V_TOTAL", str(ut))] + (
            [("QK_RMAJ", "1"), ("QK_RTM", str(rt))] if rmaj else [])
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
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "reader_a68_qkh.cpp"), core_ranges=cores,
                                  compile_time_args=reader_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0] * 7, config=ttnn.ReaderConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_a68_qkh.cpp"), core_ranges=cores,
                                  compile_time_args=writer_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0] * 4, config=ttnn.WriterConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "compute_a36_qknr.cpp"), core_ranges=cores,
                                  compile_time_args=compute_ct, runtime_args=ttnn.RuntimeArgs(), config=cfg,
                                  defines=wd),
        ]  # fmt: skip
        phash = zlib.crc32(repr(key[:1] + key[2:]).encode()) | (0x6D686368 << 32)
        hit = _PROGRAMS[key] = (kernels, cbs, phash)
    kernels, cbs, phash = hit
    _launch(io, kernels, cbs, phash, [qkv, wq, wk, cos, sin_s, v0, v1], [q0, k0, q1, k1])
    return [t for o in outs for t in o]


def gate_mul_gseg(outs: list[ttnn.Tensor], g: ttnn.Tensor, head_tiles: int) -> ttnn.Tensor:
    """a68 "gseg": gate_mul_g(nlp_concat_heads(concat(outs, dim=2)), g, head_tiles) as one op: outs = the SDPA's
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
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "reader_a68_gexps.cpp"), core_ranges=cores,
                                  compile_time_args=reader_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0, 0, 0], config=ttnn.ReaderConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_mhc_mix.cpp"), core_ranges=cores,
                                  compile_time_args=writer_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0], config=ttnn.WriterConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "compute_a36_pair.cpp"), core_ranges=cores,
                                  compile_time_args=[EW_A, EW_B, EW_OUT], runtime_args=ttnn.RuntimeArgs(),
                                  config=cfg, defines=cd),
        ]  # fmt: skip
        phash = zlib.crc32(repr(key[:1] + key[2:]).encode()) | (0x6D686369 << 32)
        hit = _PROGRAMS[key] = (kernels, cbs, phash)
    kernels, cbs, phash = hit
    return _launch([a0, a1, g, res] if len(outs) == 2 else [a0, g, res], kernels, cbs, phash, [a0, a1, g], [res])


RT_S, RT_M, RT_RAW, RT_D, RT_OUT, RT_PK = 0, 1, 2, 3, 16, 4


def route_probs(scores: ttnn.Tensor, indices: ttnn.Tensor, k: int) -> ttnn.Tensor:
    """a36 "rtw" part 1: scores * mask (mask: 1 at the top-k experts of `indices`) as one op instead of typecast,
    untilize, scatter, tilize, multiply; bit-identical (the same 0/1 mask, the fp32 SFPU multiply)."""
    return route_weights(scores, indices, k, 1.0, mode=1)


def route_divide(probs: ttnn.Tensor, denom: ttnn.Tensor, scale: float) -> ttnn.Tensor:
    """a36 "rtw" part 2: probs / denom * scale (denom [1, h, S, 1] fp32: ttnn.sum + clamp of probs) as one op
    instead of divide, multiply; bit-identical (the fp32 SFPU divide with the column broadcast, scalar multiply)."""
    return route_weights(probs, denom, 0, scale, mode=2)


def route_weights(scores: ttnn.Tensor, indices: ttnn.Tensor, k: int, scale: float, mode: int = 0,
                  pack: bool = False) -> ttnn.Tensor:  # fmt: skip
    """a36 "rtw": MultiHeadMoE.route()'s tail after ttnn.topk as one op: scores [1, h, S, E] fp32 (sigmoid of the
    logits), indices [1, h, S, k] uint16 / uint32 TILE (top-k of scores + bias) -> fp32 [1, h, S, E] = scores * mask
    / clamp(sum(scores * mask), 1e-12) * scale (mask: 1 at the top-k experts). Replaces typecast, untilize, scatter,
    tilize, multiply, sum, clamp, divide, multiply. The row sum is exact fp32 adds (ttnn.sum's reduce rounds the
    terms otherwise): close, not bit-identical (and the pass's routing then diverges: use modes 1 + 2).
    mode 1: route_probs; mode 2: route_divide (indices = the denominator); mode 3 (a68 "rtw1"): mode 0 with the
    row sum as ttnn.sum's own SFPU path (running tile sum + sfpu_reduce ROW): bit-identical to modes 1 + 2.
    pack (a68 "rtp", mode 3 only): instead of the dense weights, ring2.pack_routing(indices, weights)'s [1, h, S, 2k]
    bf16 tile (ids, bf16 weights rounded to nearest even), packed by the writer from the weight tiles in L1."""
    import numpy as np

    assert _ok(scores, ttnn.float32), (scores.dtype, scores.layout)
    idx32 = indices.dtype in (ttnn.uint32, ttnn.int32)
    if mode == 2:
        assert _ok(indices, ttnn.float32) and indices.padded_shape[-1] == TILE, (indices.dtype, indices.padded_shape)
    else:
        assert (indices.dtype == ttnn.uint16 or idx32) and indices.layout == ttnn.TILE_LAYOUT and \
            not indices.memory_config().is_sharded(), (indices.dtype, indices.layout, indices.memory_config())
    E = scores.padded_shape[-1]
    assert E == scores.shape[-1] and E % TILE == 0 and indices.padded_shape[-1] == TILE and k <= TILE
    assert list(indices.padded_shape)[:-1] == list(scores.padded_shape)[:-1], (indices.padded_shape, scores.padded_shape)
    units, et = _rows(scores) // TILE, E // TILE
    device = scores.device()
    assert not pack or mode == 3, mode
    if pack:
        out = ttnn.allocate_tensor_on_device(ttnn.Shape(list(scores.shape)[:-1] + [2 * k]), ttnn.bfloat16,
                                             ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    else:
        out = ttnn.allocate_tensor_on_device(scores.shape, ttnn.float32, ttnn.TILE_LAYOUT, device, scores.memory_config())
    io = [scores, indices, out]
    key = ("route", id(device), units, et, k, f32_bits(scale), idx32, mode, pack) + tuple(
        t.memory_config().buffer_type for t in io)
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
        reader_ct = [RT_S, RT_M, RT_RAW, et, k, E, TILE * TILE * (4 if idx32 or mode == 2 else 2)]
        wd = wd + [("RT_MODE", str(mode))]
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
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "reader_a36_route.cpp"), core_ranges=cores,
                                  compile_time_args=reader_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0, 0], config=ttnn.ReaderConfigDescriptor(),
                                  defines=wd + [("RT_IDX32", str(int(idx32)))]),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_a68_rtp.cpp" if pack else "writer_mhc_mix.cpp"),
                                  core_ranges=cores, compile_time_args=writer_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0, 0] if pack else [0], config=ttnn.WriterConfigDescriptor(),
                                  defines=wd + [("RT_IDX32", str(int(idx32)))]),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "compute_a36_route.cpp"), core_ranges=cores,
                                  compile_time_args=compute_ct, runtime_args=ttnn.RuntimeArgs(), config=cfg,
                                  defines=wd),
        ]  # fmt: skip
        phash = zlib.crc32(repr(key[:1] + key[2:]).encode()) | (0x6D686342 << 32)
        hit = _PROGRAMS[key] = (kernels, cbs, phash)
    kernels, cbs, phash = hit
    return _launch(io, kernels, cbs, phash, [scores, indices], [indices, out] if pack else [out])


EM_IN, EM_MB, EM_RV, EM_RAW, EM_OUT = 0, 1, 2, 3, 16


def embed_rows(v, a, text, m0, m1, m2, noisy, keep, e_t, e_0) -> ttnn.Tensor:
    """a36 "emb": Magi2PreviewTransformer.embed's elementwise tail as one op: v / a / text fp32 [1, 1, R, C], masks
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
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "reader_a36_emb.cpp"), core_ranges=cores,
                                  compile_time_args=reader_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0] * 10, config=ttnn.ReaderConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_mhc_mix.cpp"), core_ranges=cores,
                                  compile_time_args=writer_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0], config=ttnn.WriterConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "compute_a36_emb.cpp"), core_ranges=cores,
                                  compile_time_args=[EM_IN, EM_MB, EM_RV, EM_OUT, ct],
                                  runtime_args=ttnn.RuntimeArgs(), config=cfg, defines=wd),
        ]  # fmt: skip
        phash = zlib.crc32(repr(key[:1] + key[2:]).encode()) | (0x6D686343 << 32)
        hit = _PROGRAMS[key] = (kernels, cbs, phash)
    kernels, cbs, phash = hit
    return _launch(io, kernels, cbs, phash, ins, [out])


def bitwise(a: ttnn.Tensor, b: ttnn.Tensor) -> bool:
    """Device 0's shards of a and b bit-identical (same shape and dtype)."""
    import torch

    x, y = (ttnn.to_torch(ttnn.get_device_tensors(t)[0]) for t in (a, b))
    if list(x.shape) != list(y.shape) or x.dtype != y.dtype:
        return False
    view = torch.int16 if x.dtype == torch.bfloat16 else torch.int32
    return bool((x.contiguous().view(view) == y.contiguous().view(view)).all())


def close_enough(a: ttnn.Tensor, b: ttnn.Tensor) -> tuple[bool, dict]:
    """Device 0's shards of a and b: same shape, max |a - b| <= max |b| / 128 (a bf16 ulp of the largest value) and
    PCC >= 0.99999 (for kernels that only reorder an fp32 sum)."""
    import torch

    x, y = (ttnn.to_torch(ttnn.get_device_tensors(t)[0]).double() for t in (a, b))
    if list(x.shape) != list(y.shape):
        return False, {"shape": [list(x.shape), list(y.shape)]}
    d = (x - y).abs()
    xc, yc = x.flatten() - x.mean(), y.flatten() - y.mean()
    pcc = float((xc @ yc) / ((xc.norm() * yc.norm()) + 1e-300))
    stats = {"max_diff": float(d.max()), "max_ref": float(y.abs().max()), "frac_diff": float((d > 0).double().mean()),
             "pcc": pcc}  # fmt: skip
    return bool(torch.isfinite(x).all()) and stats["max_diff"] <= stats["max_ref"] / 128 and pcc >= 0.99999, stats


def checked(name: str, key, fast, ref, close: bool = False) -> ttnn.Tensor | tuple | None:
    """fast() once checked bitwise (close: close_enough) against ref() on the first call per (name, key); None (and
    A36[name] off for good) on a mismatch or an exception. ref's result is returned on that first call when they
    differ."""
    from loguru import logger

    ck = (name, key)
    try:
        got = fast()
    except Exception as e:  # noqa: BLE001 - any rejection: the ttnn chain from then on
        A36[name] = False
        logger.warning(f"a36 {name} failed, using the ttnn ops: {type(e).__name__}: {e}")
        return None
    if ck not in CHECKED and SELFCHECK:
        want = ref()
        pairs = list(zip(got, want)) if isinstance(got, tuple) else [(got, want)]
        if close:
            res = [close_enough(a, b) for a, b in pairs]
            same = all(ok for ok, _ in res)
            logger.info(f"a36 {name} self-check {key}: close {same} {[s for _, s in res]}")
        else:
            same = all(bitwise(a, b) for a, b in pairs)
            logger.info(f"a36 {name} self-check {key}: bitwise {same}")
        CHECKED[ck] = same
        if not same:
            A36[name] = False
            return want
    return got
