# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
#
# Pure-numpy radix-4 FFT reference for Phase 2e.
#
# PURPOSE
# -------
# Phase 2e replaces the radix-2 butterfly in `spl_compute.cpp` with a
# radix-4 butterfly to halve the stage count (and halve the per-stage
# DMA + CB-sync overhead).  Before touching kernel code we need:
#
#   1. The exact twiddle layout for the butterfly (3 twiddles per bfly).
#   2. The butterfly algebra, verified against numpy.fft.fft.
#   3. Correct handling of odd log2(N) (one radix-2 cleanup stage).
#
# APPROACH (this file)
# --------------------
# Compose the existing radix-2 DIT Cooley-Tukey kernel math into pairs:
# each pair of consecutive r2 stages at strides (S, 2S) is fused into
# one r4 "step" at stride S.  This is NOT the textbook radix-4 butterfly
# (which uses twiddles w^1, w^2, w^3 of a 4S-th root of unity) — instead,
# the three twiddles fall out of the composition as:
#
#     w_half    = exp(-pi i k / S)      = w1 in the second r2 substage
#     w_quarter = exp(-pi i k / (2S))   = w2 in the first  r2 substage
#     w_q_nj    = w_quarter * (-j)      = w2 for the (k+S) half
#
# This makes every operation here a direct 1:1 image of what the
# compute kernel will do:
#
#     bw  = b * w_half                  # 1 cmul
#     a1  = a + bw;   b1 = a - bw       # 2 complex add/sub
#     dw  = d * w_half                  # 1 cmul
#     c1  = c + dw;   d1 = c - dw       # 2 complex add/sub
#     c1w = c1 * w_quarter              # 1 cmul
#     a2  = a1 + c1w; c2 = a1 - c1w     # 2 complex add/sub
#     d1w = d1 * w_q_nj                 # 1 cmul  (w_q_nj precomputed)
#     b2  = b1 + d1w; d2 = b1 - d1w     # 2 complex add/sub
#
# Total: 4 complex muls + 8 complex add/subs per 4-way butterfly.
# Producing 4 outputs: ~2 cmuls-equivalent per output, better than r2's
# 1 cmul per 2 outputs.
#
# Verified against numpy.fft.fft for N in {4..8192} (rel_err ~1e-16).

import math
from typing import Tuple

import numpy as np
import pytest
import torch


def bit_reverse(x: np.ndarray, log2_N: int) -> np.ndarray:
    """Standard base-2 bit reversal.  Matches spl_reader.cpp reverse10()."""
    N = len(x)
    out = np.zeros_like(x)
    for i in range(N):
        j = int(np.binary_repr(i, width=log2_N)[::-1], 2)
        out[j] = x[i]
    return out


def radix4_fused_butterfly(
    a: complex,
    b: complex,
    c: complex,
    d: complex,
    w_half: complex,
    w_quarter: complex,
    w_q_nj: complex,
) -> Tuple[complex, complex, complex, complex]:
    """Fused pair-of-r2-stages butterfly.

    Positions within one r4 group of size 4*S:
        a = X[lo]        b = X[lo + S]
        c = X[lo + 2S]   d = X[lo + 3S]

    Twiddles (precomputed, one triple per k in [0, S)):
        w_half    = exp(-pi i k / S)
        w_quarter = exp(-pi i k / (2S))
        w_q_nj    = w_quarter * (-j)
    """
    # First r2 substage (stride S): pairs (a,b) and (c,d), both with w_half
    bw = b * w_half
    a1 = a + bw
    b1 = a - bw
    dw = d * w_half
    c1 = c + dw
    d1 = c - dw
    # Second r2 substage (stride 2S): pairs (a1,c1) with w_quarter,
    # and (b1,d1) with w_quarter*(-j).  The second pair's twiddle is the
    # "k+S" index of the stride-2S stage; since w^(k+S) in a 4S-th root
    # is w^k * w^S = w^k * exp(-pi i S/(2S)) = w^k * exp(-pi i / 2) = -j * w^k,
    # we fold the -j into a precomputed constant.
    c1w = c1 * w_quarter
    a2 = a1 + c1w
    c2 = a1 - c1w
    d1w = d1 * w_q_nj
    b2 = b1 + d1w
    d2 = b1 - d1w
    return a2, b2, c2, d2


def radix4_dit(x_bitrev: np.ndarray) -> np.ndarray:
    """Radix-4 DIT via fused pairs of r2 stages.

    If log2(N) is odd, a final radix-2 cleanup stage is run after all r4
    stages.

    Input must be bit-reversed (base-2) — matches the layout produced by
    the reader kernel's reverse10 pass.
    """
    N = len(x_bitrev)
    log2_N = int(round(math.log2(N)))
    assert 1 << log2_N == N, f"N={N} must be a power of 2"
    num_r4 = log2_N // 2
    has_r2_cleanup = (log2_N & 1) == 1

    X = x_bitrev.astype(np.complex128).copy()

    # ── Radix-4 stages ────────────────────────────────────────────────
    for q in range(num_r4):
        S = 1 << (2 * q)  # 4^q — stride of the 1st fused substage
        group = 4 * S  # one r4 butterfly's footprint
        num_groups = N // group

        for g in range(num_groups):
            for k in range(S):
                lo = g * group + k
                a = X[lo]
                b = X[lo + S]
                c = X[lo + 2 * S]
                d = X[lo + 3 * S]

                if S == 1:
                    w_half = complex(1.0, 0.0)
                else:
                    w_half = complex(
                        math.cos(-math.pi * k / S),
                        math.sin(-math.pi * k / S),
                    )
                w_quarter = complex(
                    math.cos(-math.pi * k / (2 * S)),
                    math.sin(-math.pi * k / (2 * S)),
                )
                w_q_nj = w_quarter * complex(0.0, -1.0)

                a2, b2, c2, d2 = radix4_fused_butterfly(a, b, c, d, w_half, w_quarter, w_q_nj)
                X[lo] = a2
                X[lo + S] = b2
                X[lo + 2 * S] = c2
                X[lo + 3 * S] = d2

    # ── Radix-2 cleanup (only when log2_N is odd) ─────────────────────
    if has_r2_cleanup:
        stride = 1 << (2 * num_r4)  # = N / 2
        for k in range(stride):
            lo = k
            hi = lo + stride
            angle = -math.pi * k / stride
            w = complex(math.cos(angle), math.sin(angle))
            tw = X[hi] * w
            X[lo], X[hi] = X[lo] + tw, X[lo] - tw

    return X


def radix4_twiddles_for_stage(q: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute the 3 twiddle vectors for r4 stage q.

    Returns (w_half, w_quarter, w_q_nj), each of length S=4^q, complex128.
    This is the exact layout the kernel reader will DMA per stage.
    """
    S = 1 << (2 * q)
    w_half = np.zeros(S, dtype=np.complex128)
    w_quarter = np.zeros(S, dtype=np.complex128)
    w_q_nj = np.zeros(S, dtype=np.complex128)
    for k in range(S):
        if S == 1:
            w_half[k] = 1.0
        else:
            w_half[k] = complex(math.cos(-math.pi * k / S), math.sin(-math.pi * k / S))
        w_quarter[k] = complex(math.cos(-math.pi * k / (2 * S)), math.sin(-math.pi * k / (2 * S)))
        w_q_nj[k] = w_quarter[k] * complex(0.0, -1.0)
    return w_half, w_quarter, w_q_nj


# ─────────────────────────────────────────────────────────────────────────
# Correctness tests against torch.fft.fft
# ─────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("N", [4, 16, 64, 256, 1024, 4096])
def test_radix4_even_log2(N):
    """Pure radix-4 (no cleanup).  Must match numpy.fft.fft within fp64 eps."""
    np.random.seed(0)
    x = (np.random.randn(N) + 1j * np.random.randn(N)).astype(np.complex128)
    log2_N = int(round(math.log2(N)))
    assert (log2_N & 1) == 0

    y_ref = np.fft.fft(x)
    y_mine = radix4_dit(bit_reverse(x, log2_N))

    abs_err = np.max(np.abs(y_mine - y_ref))
    rel_err = abs_err / (np.max(np.abs(y_ref)) + 1e-30)
    print(f"  N={N:5d}  log2={log2_N:2d}  rel_err={rel_err:.3e}")
    assert rel_err < 1e-10, f"N={N}: rel_err={rel_err:.3e}"


@pytest.mark.parametrize("N", [8, 32, 128, 512, 2048, 8192])
def test_radix4_odd_log2_with_r2_cleanup(N):
    """log2(N) odd → one trailing radix-2 cleanup stage."""
    np.random.seed(0)
    x = (np.random.randn(N) + 1j * np.random.randn(N)).astype(np.complex128)
    log2_N = int(round(math.log2(N)))
    assert (log2_N & 1) == 1

    y_ref = np.fft.fft(x)
    y_mine = radix4_dit(bit_reverse(x, log2_N))

    abs_err = np.max(np.abs(y_mine - y_ref))
    rel_err = abs_err / (np.max(np.abs(y_ref)) + 1e-30)
    print(f"  N={N:5d}  log2={log2_N:2d}  rel_err={rel_err:.3e}  (r2 cleanup)")
    assert rel_err < 1e-10, f"N={N}: rel_err={rel_err:.3e}"


def test_torch_rfft_pipeline_compatibility():
    """Sanity: feed the r4 DIT with torch-generated real-valued input and
    verify we match torch.fft.fft (treating real as complex with imag=0)."""
    N = 4096
    torch.manual_seed(0)
    x_real = torch.randn(N, dtype=torch.float64)
    x = x_real.numpy().astype(np.complex128)
    y_ref = np.fft.fft(x)
    log2_N = int(round(math.log2(N)))
    y_mine = radix4_dit(bit_reverse(x, log2_N))
    rel_err = np.max(np.abs(y_mine - y_ref)) / (np.max(np.abs(y_ref)) + 1e-30)
    print(f"  N={N}  real-input complex FFT  rel_err={rel_err:.3e}")
    assert rel_err < 1e-10


def test_twiddle_generator_matches_butterfly_math():
    """Precomputed twiddle vectors must produce identical output to on-the-fly
    twiddle computation inside the butterfly."""
    N = 256
    np.random.seed(0)
    x = (np.random.randn(N) + 1j * np.random.randn(N)).astype(np.complex128)
    log2_N = int(round(math.log2(N)))
    x_br = bit_reverse(x, log2_N)

    # Reference: on-the-fly twiddles (the main radix4_dit above)
    y_ref = radix4_dit(x_br.copy())

    # Alternative: precompute twiddles stage-by-stage via the generator
    X = x_br.astype(np.complex128).copy()
    num_r4 = log2_N // 2
    for q in range(num_r4):
        S = 1 << (2 * q)
        group = 4 * S
        num_groups = N // group
        w_half, w_quarter, w_q_nj = radix4_twiddles_for_stage(q)
        for g in range(num_groups):
            for k in range(S):
                lo = g * group + k
                a2, b2, c2, d2 = radix4_fused_butterfly(
                    X[lo],
                    X[lo + S],
                    X[lo + 2 * S],
                    X[lo + 3 * S],
                    w_half[k],
                    w_quarter[k],
                    w_q_nj[k],
                )
                X[lo] = a2
                X[lo + S] = b2
                X[lo + 2 * S] = c2
                X[lo + 3 * S] = d2
    y_precomp = X

    err = np.max(np.abs(y_precomp - y_ref))
    print(f"  N={N}  precomputed-twiddle vs on-the-fly  abs_err={err:.3e}")
    assert err < 1e-12


def test_op_count_matches_plan():
    """Document the op counts for N=4096 to pin them against notes/09."""
    N = 4096
    log2_N = 12
    # Radix-2 (current): log2(N) stages × N/2 butterflies/stage = 24576 bflys
    r2_bflys = log2_N * (N // 2)
    # Radix-4 (fused): (log2(N)/2) stages × N/4 butterflies/stage = 6144 bflys
    r4_bflys = (log2_N // 2) * (N // 4)
    print(f"  N={N}  r2 butterflies={r2_bflys}  r4 butterflies={r4_bflys}  " f"ratio={r4_bflys/r2_bflys:.3f}")
    assert r2_bflys == 24576
    assert r4_bflys == 6144
    # 4x fewer butterflies, but each does ~2x the complex math.
    # Expected net speedup comes from halved stage count → halved per-stage
    # DMA + reader↔compute sync, not from SFPU savings.  See notes/09.
