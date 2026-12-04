# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-side exhaustive check of the fused int32 -> bf16 / int32 -> e4m3 algorithms (no device).

bf16 (two roundings, torch x.to(bfloat16) on int32 = RNE(int -> fp32) then RNE(fp32 -> bf16)):
    f = fp32(|v|)                      SFPCAST, RNE (|v| < 2^31; INT_MIN is fixed separately on device)
    G = RN(f * 65537)                  Veltkamp split constant 2^16 + 1 (MAD adding -0: a standalone multiply)
    D = RN(G - f)                      (MAD, standalone add)
    H = RN(G - D)                      = f rounded to 8 significant bits, ties to even (checked here)
  The SFPMAD adds of +-0 / standalone adds and multiplies are IEEE RNE for normal operands (ISA: "If multiplying by
  one or adding zero, then the partially fused operation is equivalent to a standalone add or standalone multiply"),
  so numpy float32 arithmetic is a bit-exact model here (every operand >= 1, no denormals).
  Checked over every magnitude 0..2^31 - 1 (as distinct fp32 values: all ints < 2^24, every fp32 in [2^24, 2^31]).

e4m3: int -> fp32 by the magic-add trick (exact for |v| <= 2^22, else |x| > 464 / inf / NaN):
    sum = (v + 0x4B400000) mod 2^32    integer add (SFPIADD)
    x   = RN(F(sum) - 1.5 * 2^23)      (MAD; a denormal F(sum) is read as zero)
  Checked over all 2^32 int32 values: x == v exactly when |v| <= 464, |x| > 464 (or inf / NaN) otherwise.
"""
import sys

import numpy as np


def bf16_rne_bits(u):  # u: uint32 fp32 bits (finite, non-negative here)
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    return (u + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)


def veltkamp(f):
    C = np.float32(65537.0)
    G = (f * C).astype(np.float32)
    D = (G - f).astype(np.float32)
    return (G - D).astype(np.float32)


def check_bf16():
    bad = 0
    total = 0
    # all ints below 2^24 (exact in fp32)
    v = np.arange(0, 1 << 24, dtype=np.int64)
    f = v.astype(np.float32)
    h = veltkamp(f)
    ref = bf16_rne_bits(f.view(np.uint32))
    bad += int((h.view(np.uint32) != ref).sum())
    total += v.size
    # every fp32 in [2^24, 2^31] (= every value fp32(int) can take there)
    for e in range(24, 31):
        u = (np.uint32((e + 127) << 23) + np.arange(1 << 23, dtype=np.uint32)).astype(np.uint32)
        f = u.view(np.float32)
        h = veltkamp(f)
        ref = bf16_rne_bits(u)
        b = h.view(np.uint32) != ref
        bad += int(b.sum())
        total += u.size
        if b.any():
            i = np.nonzero(b)[0][:5]
            print("bf16 mismatch e", e, [hex(int(x)) for x in u[i]], [hex(int(x)) for x in h.view(np.uint32)[i]])
    f = np.array([2.0**31], dtype=np.float32)
    bad += int((veltkamp(f).view(np.uint32) != bf16_rne_bits(f.view(np.uint32))).sum())
    total += 1
    # the first rounding: numpy int -> float32 is RNE; spot-check it against the integer definition
    v = np.random.default_rng(0).integers(1 << 24, 1 << 31, 1 << 22, dtype=np.int64)
    f = v.astype(np.float32)
    e = np.floor(np.log2(v.astype(np.float64))).astype(np.int64)
    step = np.int64(1) << (e - 23)
    q, r = np.divmod(v, step)
    half = step >> 1
    up = (r > half) | ((r == half) & (q & 1 == 1))
    exp_f = (q + up) * step
    bad_cast = int((f.astype(np.float64) != exp_f.astype(np.float64)).sum())
    print(
        f"bf16 veltkamp: {total} magnitudes checked, {bad} mismatches; numpy cast RNE spot-check mismatches {bad_cast}"
    )
    return bad == 0 and bad_cast == 0


def check_e4m3_magic():
    K = np.uint32(0x4B400000)
    CF = np.float32(12582912.0)
    bad_small = 0
    bad_large = 0
    chunk = 1 << 27
    for start in range(0, 1 << 32, chunk):
        u = np.arange(start, start + chunk, dtype=np.uint64).astype(np.uint32)
        v = u.view(np.int32).astype(np.int64)
        s = (u + K).astype(np.uint32)
        expo = (s >> np.uint32(23)) & np.uint32(0xFF)
        s = np.where(expo == 0, s & np.uint32(0x80000000), s)  # denormal read as (signed) zero
        with np.errstate(invalid="ignore", over="ignore"):
            x = (s.view(np.float32) - CF).astype(np.float32)
        small = np.abs(v) <= 464
        bad_small += int((small & (x.astype(np.float64) != v.astype(np.float64))).sum())
        with np.errstate(invalid="ignore"):
            ok_large = ~np.isfinite(x) | (np.abs(x) > 464)
        bad_large += int((~small & ~ok_large).sum())
    print(f"e4m3 magic int->fp32: |v|<=464 inexact {bad_small}; |v|>464 landing in [-464, 464] {bad_large}")
    return bad_small == 0 and bad_large == 0


if __name__ == "__main__":
    ok = check_bf16()
    if "--bf16-only" not in sys.argv:
        ok &= check_e4m3_magic()
    print("ALL OK" if ok else "FAIL")
    sys.exit(0 if ok else 1)
