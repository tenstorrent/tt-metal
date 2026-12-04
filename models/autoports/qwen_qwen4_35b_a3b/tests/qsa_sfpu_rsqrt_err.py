# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Exhaustive fp32 emulation of the SFPU rsqrt (ckernel_sfpu_sqrt.h _calculate_sqrt_body_<APPROX=false, RECIPROCAL=true>)
over x in [1, 4) (the relative error repeats every exponent pair): max relative error vs the exact 1 / sqrt(x), with
round-to-nearest and with truncating fp32 ops. Feeds RK_BOUND in test_qsa_prefill.py. No device.
Run: python models/autoports/qwen_qwen4_35b_a3b/tests/qsa_sfpu_rsqrt_err.py"""
import numpy as np


def rn(v):
    return np.asarray(v, dtype=np.float64).astype(np.float32)


def rz(v):
    v = np.asarray(v, dtype=np.float64)
    r = v.astype(np.float32)
    over = np.abs(r.astype(np.float64)) > np.abs(v)
    return (r.view(np.uint32) - over.astype(np.uint32)).view(np.float32)


def max_rel(rnd):
    d = np.float64
    fma = lambda a, b, c: rnd(a.astype(d) * b.astype(d) + c.astype(d))  # noqa: E731
    bits = np.arange(0x3F800000, 0x40800000, dtype=np.uint32)
    x = bits.view(np.float32)
    y = (np.uint32(0x5F1110A0) - (bits >> 1)).view(np.float32)
    p1, p2 = np.float32(2.2825186), np.float32(2.2533049)
    xy = rnd(x.astype(d) * y)
    c = rnd(-y.astype(d) * xy)
    t = fma(c, rnd(c.astype(d) + p2), np.full_like(c, p1))
    y = rnd(y.astype(d) * t)
    xy = rnd(x.astype(d) * y)
    om = fma(-y, xy, np.ones_like(y))
    y = fma(om, y * np.float32(0.5), y)
    return (np.abs(y.astype(d) * np.sqrt(x.astype(d)) - 1)).max()


if __name__ == "__main__":
    for name, f in (("round-to-nearest", rn), ("truncating", rz)):
        e = max_rel(f)
        print(f"SFPU rsqrt max relative error ({name}): {e:.4g} = {e / 2.0**-23:.4f} fp32 ulp")
