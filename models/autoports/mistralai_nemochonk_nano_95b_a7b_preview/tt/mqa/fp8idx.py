"""The checkpoint config's fp8 indexer inputs (opt-in NEMOCHONK_MQA_FP8IDX=1 = cache.IDX_FP8: kI cache in bf16 holding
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
    return os.environ.get("NEMOCHONK_MQA_FP8IDX", "0") != "0"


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


def qdq_rows_tt(x, out_dtype=ttnn.bfloat16, cast=None):
    """x TILE [..., N, 128] (bf16 or fp32) -> fp8 e4m3 quant-dequant per row of 128 (= qdq_rows).
    cast: the e4m3 rounding of y (|y| <= 448) fp32 -> fp32; default ttnn.typecast through fp8_e4m3."""
    xf = x if x.dtype == ttnn.float32 else ttnn.typecast(x, ttnn.float32)
    amax = ttnn.max(ttnn.abs(xf), dim=-1, keepdim=True)
    s, inv = scales_tt(amax)
    y = ttnn.clamp(ttnn.multiply(xf, inv), -E4M3_MAX, E4M3_MAX)
    q = cast(y) if cast is not None else ttnn.typecast(ttnn.typecast(y, ttnn.fp8_e4m3), ttnn.float32)
    return ttnn.multiply(q, s, dtype=out_dtype)
