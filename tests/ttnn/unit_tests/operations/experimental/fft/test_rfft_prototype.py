# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
#
# test_rfft_prototype.py — Phase 1 rfft prototype.
#
# Goal: verify that we can implement a half-length complex FFT + unscramble
# and get bit-close agreement with torch.fft.rfft, using our existing
# ttnn.experimental.fft (complex) as the inner engine.
#
# This is a PURE PYTHON prototype.  Pack and unscramble run on host (torch).
# If this is correct and competitive, Phases 2/3 move pack to the SPL reader
# and unscramble to a device kernel.
#
# The math (N must be even):
#
#   Given real x[0..N-1]:
#     z[n] = x[2n] + i * x[2n+1]   for n in [0, N/2)       # pack
#     Z[k] = FFT_{N/2}(z[0..N/2-1])                         # inner FFT
#     X[k]       = ½(Z[k] + conj(Z[N/2-k])) − i·½·W^k·(Z[k] − conj(Z[N/2-k]))
#     X[0]       = Re(Z[0]) + Im(Z[0])
#     X[N/2]     = Re(Z[0]) − Im(Z[0])
#
#   where W = exp(-2πi/N), so W^k = exp(-2πik/N).
#
#   Hermitian symmetry gives X[N-k] = conj(X[k]), so we only need to return
#   X[0..N/2] (N/2+1 entries) — matches torch.fft.rfft output shape.

import time

import numpy as np
import pytest
import torch

import ttnn


def rfft_python_prototype(x_real_torch: torch.Tensor, device, verbose: bool = False):
    """
    Half-length complex FFT + unscramble.  Host does pack/unscramble;
    the length-N/2 complex FFT runs on device via ttnn.experimental.fft.

    Input:  x_real_torch of shape (B, N),  N even, fp32
    Return: (spec_re, spec_im) torch tensors of shape (B, N/2 + 1), fp32
    """
    assert x_real_torch.dtype == torch.float32
    B, N = x_real_torch.shape
    assert N % 2 == 0, "rfft requires even N"
    half = N // 2

    # ── Pack: z[n] = x[2n] + i*x[2n+1] ───────────────────────────────────
    x_even = x_real_torch[:, 0::2].contiguous()  # (B, N/2)
    x_odd = x_real_torch[:, 1::2].contiguous()  # (B, N/2)

    # ── Inner length-(N/2) complex FFT on device ─────────────────────────
    tt_re = ttnn.from_torch(x_even, dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    tt_im = ttnn.from_torch(x_odd, dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    tt_Zr, tt_Zi = ttnn.experimental.fft(tt_re, tt_im)
    Z_re = ttnn.to_torch(tt_Zr).to(torch.float32)  # (B, N/2)
    Z_im = ttnn.to_torch(tt_Zi).to(torch.float32)  # (B, N/2)

    # ── Unscramble on host ──────────────────────────────────────────────
    # For k in [1, N/2 - 1]:
    #   X[k] = ½(Z[k] + Z*[half-k]) − i·½·W^k·(Z[k] − Z*[half-k])
    # where W^k = exp(-2πik/N)
    #
    # Compute A = ½(Z + Z*_mirror) (Hermitian even part)
    #         D = ½(Z − Z*_mirror) (Hermitian odd part)
    #         X = A − i·W^k·D
    #
    # Z*_mirror[k] = conj(Z[half-k])

    # Shift Z by one so mirror aligns: index half-k for k in [1, half-1]
    # Z_mirror[1..half-1] = Z[half-1..1]  (reversed)
    Z_re_mirror = torch.cat([Z_re[:, :1], Z_re[:, 1:].flip(dims=[-1])], dim=-1)  # Z[0], Z[half-1], ..., Z[1]
    Z_im_mirror = torch.cat([Z_im[:, :1], Z_im[:, 1:].flip(dims=[-1])], dim=-1)

    # Conjugate mirror: (Z_re_mirror, -Z_im_mirror)
    A_re = 0.5 * (Z_re + Z_re_mirror)
    A_im = 0.5 * (Z_im - Z_im_mirror)
    D_re = 0.5 * (Z_re - Z_re_mirror)
    D_im = 0.5 * (Z_im + Z_im_mirror)

    # Twiddle W^k = exp(-2πik/N) for k in [0, half)
    k_idx = torch.arange(half, dtype=torch.float32)
    angle = -2.0 * np.pi * k_idx / float(N)
    W_re = torch.cos(angle)  # (half,)
    W_im = torch.sin(angle)

    # i · W^k = i·(W_re + i·W_im) = -W_im + i·W_re
    iW_re = -W_im
    iW_im = W_re

    # i·W^k · D = (iW_re + i·iW_im)(D_re + i·D_im)
    #           = (iW_re·D_re - iW_im·D_im) + i·(iW_re·D_im + iW_im·D_re)
    iWD_re = iW_re * D_re - iW_im * D_im
    iWD_im = iW_re * D_im + iW_im * D_re

    # X[k] = A - i·W^k·D  (for k in [0, half))
    X_re = A_re - iWD_re
    X_im = A_im - iWD_im

    # X[0] and X[half] are special (DC and Nyquist, both real)
    #   X[0]    = Re(Z[0]) + Im(Z[0])
    #   X[half] = Re(Z[0]) − Im(Z[0])
    X_re[:, 0] = Z_re[:, 0] + Z_im[:, 0]
    X_im[:, 0] = 0.0

    # Append X[half] as the last entry
    X_re_nyquist = (Z_re[:, 0] - Z_im[:, 0]).unsqueeze(-1)
    X_im_nyquist = torch.zeros_like(X_re_nyquist)
    X_re_out = torch.cat([X_re, X_re_nyquist], dim=-1)  # (B, half+1)
    X_im_out = torch.cat([X_im, X_im_nyquist], dim=-1)

    if verbose:
        print(f"[rfft_prototype]  B={B}  N={N}  half={half}  out_shape={X_re_out.shape}")

    return X_re_out, X_im_out


@pytest.mark.parametrize("N", [2048, 4096, 8192])
@pytest.mark.parametrize("B", [16])
def test_rfft_correctness(device, N, B):
    torch.manual_seed(42)
    x = torch.randn(B, N, dtype=torch.float32)

    # Ground truth
    X_ref = torch.fft.rfft(x, dim=-1)  # (B, N/2+1) complex64

    # Our prototype
    X_re, X_im = rfft_python_prototype(x, device, verbose=True)
    X_got = torch.complex(X_re, X_im)

    # Compare
    abs_err = (X_got - X_ref).abs().max().item()
    rel_err = ((X_got - X_ref).norm() / X_ref.norm()).item()
    print(f"  N={N:5d}  B={B:3d}  abs_err={abs_err:.3e}  rel_err={rel_err:.3e}")

    assert rel_err < 1e-5, f"rfft prototype mismatch at N={N}: rel_err={rel_err:.3e}"


def bench_rfft(device, N=4096, B=16, n_iter=100):
    """Quick perf comparison vs torch.fft.rfft (CPU) and ttnn complex fft."""
    torch.manual_seed(0)
    x = torch.randn(B, N, dtype=torch.float32)

    # ── torch.fft.rfft (CPU, threaded) ──
    for _ in range(10):
        torch.fft.rfft(x, dim=-1)
    t0 = time.perf_counter()
    for _ in range(n_iter):
        torch.fft.rfft(x, dim=-1)
    cpu_rfft_us = (time.perf_counter() - t0) / n_iter * 1e6

    # ── ttnn complex fft (our baseline — redundant work) ──
    tx = ttnn.from_torch(x, dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    for _ in range(3):
        ttnn.experimental.fft(tx)
    ttnn.synchronize_device(device)
    t0 = time.perf_counter()
    for _ in range(n_iter):
        ttnn.experimental.fft(tx)
    ttnn.synchronize_device(device)
    ttnn_fft_us = (time.perf_counter() - t0) / n_iter * 1e6

    # ── Our rfft prototype (host pack/unscramble + device fft) ──
    for _ in range(3):
        rfft_python_prototype(x, device)
    ttnn.synchronize_device(device)
    t0 = time.perf_counter()
    for _ in range(n_iter):
        rfft_python_prototype(x, device)
    ttnn.synchronize_device(device)
    rfft_us = (time.perf_counter() - t0) / n_iter * 1e6

    print(f"\nbench  N={N}  B={B}  ({n_iter} iters)")
    print(
        f"  torch.fft.rfft (CPU threaded)                      {cpu_rfft_us:8.1f} us/call   {cpu_rfft_us*1000/(B*N):5.2f} ns/pt"
    )
    print(
        f"  ttnn.experimental.fft    (complex, baseline)       {ttnn_fft_us:8.1f} us/call   {ttnn_fft_us*1000/(B*N):5.2f} ns/pt"
    )
    print(
        f"  rfft_python_prototype    (host pack + half FFT)    {rfft_us:8.1f} us/call   {rfft_us*1000/(B*N):5.2f} ns/pt"
    )
    print(f"  speedup (rfft vs complex fft):  {ttnn_fft_us/rfft_us:.2f}x")
