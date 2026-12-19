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
    cast: the e4m3 rounding of y (|y| <= 448) fp32 -> fp32; default e4m3_round_tt."""
    xf = x if x.dtype == ttnn.float32 else ttnn.typecast(x, ttnn.float32)
    amax = ttnn.max(ttnn.abs(xf), dim=-1, keepdim=True)
    s, inv = scales_tt(amax)
    y = ttnn.clamp(ttnn.multiply(xf, inv), -E4M3_MAX, E4M3_MAX)
    q = (cast or e4m3_round_tt)(y)
    return ttnn.multiply(q, s, dtype=out_dtype)
