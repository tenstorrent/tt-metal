"""The checkpoint config's fp8 indexer inputs (default, NEMOCHONK_MQA_FP8IDX = cache.IDX_FP8, =0 off: kI cache in bf16 holding
fp8-qdq'd keys, qI quantized before scoring; one switch for prefill, decode and the cache format).

reference/model.py Reference.mqa with act_quant: qI = fp8_qdq_groups(qI, 128, floor=1e-10) (per token and head),
kI = fp8_qdq_groups(bf16(kI), 128, floor=1e-10) (per token): e4m3 with a power-of-two scale per 128 values,
s = 2^ceil(log2(max(amax, 1e-10) / 448)), q = e4m3(clamp(x / s, +-448)) (RNE, subnormal step 2^-9), x' = q * s.

qdq_rows(x)    torch reference (the single one for prefill and decode; all-zero group -> 0).
qdq_rows_tt(x) device, ttnn ops, on a TILE tensor [..., N, 128] (bf16 or fp32) -> bf16 (x' has 4 significant bits
               times a power of two: exact in bf16, so the kI cache stores it as bf16 and keeps no scale).

The device scale is exact without log2: for amax = m * 2^e (1 <= m < 2), amax / 448 = (m / 1.75) 2^(e - 8), so
ceil(log2(amax / 448)) = e - 8 if m <= 1.75 else e - 7. 2^e is amax with the mantissa bits masked (bitcast); 2^-e is
the masked reciprocal of 1.5 * 2^e (exact for any reciprocal error below 1/3).
"""
from __future__ import annotations

import os

import ttnn

E4M3_MAX = 448.0
EXP_MASK = 0x7F800000
GROUP = 128


def enabled() -> bool:
    return os.environ.get("NEMOCHONK_MQA_FP8IDX", "1") != "0"


def qdq_rows(x):
    """torch reference: fp8_qdq_groups(x, 128, floor=1e-10) in fp32 (x as given: kI callers pass bf16(kI))."""
    from ...reference.model import fp8_qdq_groups

    return fp8_qdq_groups(x.float(), GROUP, floor=1e-10)


def _pow2_part(t):
    """2^floor(log2 t) of a positive fp32 tensor (mantissa bits cleared)."""
    u = ttnn.bitcast(t, ttnn.uint32)
    return ttnn.bitcast(ttnn.bitwise_and(u, EXP_MASK), ttnn.float32)


def scales_tt(amax):
    """amax fp32 [..., N, 1] -> (s, 1 / s) fp32, exact powers of two."""
    a = ttnn.maximum(amax, 1e-10)
    p = _pow2_part(a)  # 2^e
    small = ttnn.le(a, ttnn.multiply(p, 1.75))  # m <= 1.75
    inv_p = _pow2_part(ttnn.multiply(ttnn.reciprocal(p), 1.5))  # 2^-e
    s = ttnn.where(small, ttnn.multiply(p, 2.0**-8), ttnn.multiply(p, 2.0**-7))
    inv = ttnn.where(small, ttnn.multiply(inv_p, 2.0**8), ttnn.multiply(inv_p, 2.0**7))
    return s, inv


SUB_MIN = 2.0**-6  # smallest normal e4m3


def _rne3(w):
    """Round a non-negative fp32 tensor to 3 mantissa bits, nearest-even, on its bits (int32):
    (u + 0x7FFFF + bit20(u)) & 0xFFF00000."""
    u = ttnn.bitcast(ttnn.bitcast(w, ttnn.uint32), ttnn.int32)
    odd = ttnn.bitwise_and(ttnn.bitwise_right_shift(u, 20), 1)
    r = ttnn.bitwise_and(ttnn.add(ttnn.add(u, 0x7FFFF), odd), -0x100000)  # 0xFFF00000
    return ttnn.bitcast(ttnn.bitcast(r, ttnn.uint32), ttnn.float32)


def rne_bf16_tt(x):
    """fp32 TILE -> bf16, rounded to nearest-even on the bits (int32: (u + 0x7FFF + bit16(u)) & 0xFFFF0000; the sign
    bit is untouched for finite x), independent of typecast's rounding mode (the result is exact in bf16)."""
    u = ttnn.bitcast(ttnn.bitcast(x, ttnn.uint32), ttnn.int32)
    odd = ttnn.bitwise_and(ttnn.bitwise_right_shift(u, 16), 1)
    r = ttnn.bitwise_and(ttnn.add(ttnn.add(u, 0x7FFF), odd), -0x10000)  # 0xFFFF0000
    return ttnn.typecast(ttnn.bitcast(ttnn.bitcast(r, ttnn.uint32), ttnn.float32), ttnn.bfloat16)


MAGIC = 1.5 * 2.0**23  # (z + MAGIC) - MAGIC: z rounded to an integer, nearest-even, in one fp32 rounding (|z| < 2^22)


def e4m3_round_tt(y):
    """e4m3fn rounding of fp32 y with |y| <= 448 (TILE; ttnn's FP8_E4M3 dtype is ROW_MAJOR only): RNE to 3 mantissa
    bits on the bits; below 2^-6 (subnormal step 2^-9): z = |y| 2^9 (exact), RNE to an integer by the magic number
    (one rounding, so exact for any fp32 y; needs the device's fp32 add to round to nearest-even, checked by
    test_fp8idx), times 2^-9."""
    a = ttnn.abs(y)
    sub = ttnn.lt(a, SUB_MIN)
    zs = ttnn.subtract(ttnn.add(ttnn.multiply(a, 2.0**9), MAGIC), MAGIC)
    r = ttnn.where(sub, ttnn.multiply(zs, 2.0**-9), _rne3(a))
    return ttnn.where(ttnn.lt(y, 0.0), ttnn.neg(r), r)


def qdq_rows_tt(x, out_dtype=ttnn.bfloat16, cast=None):
    """x TILE [..., N, 128] (bf16 or fp32) -> fp8 e4m3 quant-dequant per row of 128 (= qdq_rows).
    cast: the e4m3 rounding of y (|y| <= 448) fp32 -> fp32; default e4m3_round_tt.
    NEMOCHONK_MQA_FP8QDQ_FUSED=1 (bf16 out, default cast): the one-program qdq_rows_fused instead."""
    if fused_enabled() and out_dtype == ttnn.bfloat16 and cast is None and len(x.shape) == 4 and int(x.shape[0]) == 1:
        return qdq_rows_fused(x)
    xf = x if x.dtype == ttnn.float32 else ttnn.typecast(x, ttnn.float32)
    amax = ttnn.max(ttnn.abs(xf), dim=-1, keepdim=True)
    s, inv = scales_tt(amax)
    y = ttnn.clamp(ttnn.multiply(xf, inv), -E4M3_MAX, E4M3_MAX)
    q = (cast or e4m3_round_tt)(y)
    return ttnn.multiply(q, s, dtype=out_dtype)


def fused_enabled() -> bool:
    """qdq_rows_tt as one data-movement program (qdq_rows_fused): default since fp8qdq_t1 (bit-exact on every check of
    test_fp8idx; kI [1,1,8192,128] 1.70 -> 0.66 ms, qI fp32 [1,4,8192,128] 2.70 -> 1.35 ms, [1,4,1024,128] 1.59 ->
    0.48 ms); NEMOCHONK_MQA_FP8QDQ_FUSED=0: the ttnn-op path."""
    return os.environ.get("NEMOCHONK_MQA_FP8QDQ_FUSED", "1") != "0"


def qdq_rows_fused(x):
    """x TILE [1, H, T, 128] (bf16 or fp32, DRAM interleaved), T % 32 == 0 -> bf16 TILE, = qdq_rows (bit-exact): one
    program, sparse_prefill/kernels/fp8_qdq.cpp (the decode stage's integer qdq, kernels/mqa_fp8.h), a tile row
    (32 rows x 128) per work item on BRISC / NCRISC of every core."""
    from ..fused.program import FusedProgram, Role, Variant

    mesh = x.device()
    shp = [int(d) for d in x.shape]
    assert len(shp) == 4 and shp[0] == 1 and shp[3] == GROUP and shp[2] % 32 == 0, shp
    assert x.dtype in (ttnn.float32, ttnn.bfloat16) and x.layout == ttnn.TILE_LAYOUT
    es = 4 if x.dtype == ttnn.float32 else 2
    items = shp[1] * shp[2] // 32
    g = mesh.compute_with_storage_grid_size()
    cores = [ttnn.CoreCoord(cx, cy) for cy in range(g.y) for cx in range(g.x)]
    per = -(-items // len(cores))
    rows = {(c.x, c.y): [min(items, i * per), max(0, min(items, (i + 1) * per) - min(items, i * per))]
            for i, c in enumerate(cores)}
    out = ttnn.allocate_tensor_on_device(ttnn.Shape(shp), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh,
                                         ttnn.DRAM_MEMORY_CONFIG)
    half = 4 * 1024 * es + 4 * 2048  # kernels/fp8_qdq.cpp HALF
    P = FusedProgram(mesh, "fp8_qdq")
    cb = dict(cb_bs=P.cb("bs", cores, ttnn.uint32, 1, page=2 * half))
    common = [x.buffer_address(), out.buffer_address()]
    pc = lambda chip, c: rows[(c.x, c.y)]  # noqa: E731
    kdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sparse_prefill", "kernels")
    P.add_role(Role(name="fp8_qdq", source=f"{kdir}/fp8_qdq.cpp", named=dict(ES=es, **cb), variants=[Variant(cores)],
                    common={"brisc": common, "ncrisc": common}, per_core={"brisc": pc, "ncrisc": pc}))
    P.run(extra_tensors=[x, out])
    return out
