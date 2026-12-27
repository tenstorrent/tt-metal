# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
#
# test_rfft_device.py — Phase 2b-E tests for the fused device-resident
# half-length rfft (ttnn.experimental.rfft).
#
# What this covers that test_rfft_prototype.py does NOT:
#   - Exercises the real device op RfftDeviceOperation (not host pack).
#   - Uses scipy output packing: (B, N/2) with
#         out_real[0] = DC            (real)
#         out_imag[0] = Nyquist       (real, packed into imag slot)
#         out[k]      = X[k]           for k in [1, N/2 - 1]
#     Caller trivially unpacks DC/Nyquist to reconstruct the standard
#     one-sided torch.fft.rfft output of shape (B, N/2 + 1).
#
# Scope:
#   - fp32 only
#   - N_logical in {4096, 8192}   (N_inner = 2048 or 4096; both SPL range)
#   - B pow-2 in {16, 1024}
#
# Perf target: ~11-12 ns/point (roughly 2x over complex SPL at 23-24 ns/pt).

import time

import numpy as np
import pytest
import torch

import ttnn


# ─────────────────────────────────────────────────────────────────────
# Reference helpers
# ─────────────────────────────────────────────────────────────────────


def scipy_packed_to_full(out_re: torch.Tensor, out_im: torch.Tensor) -> torch.Tensor:
    """
    Convert our scipy-packed (B, N/2) output back to a torch-style
    one-sided complex spectrum of shape (B, N/2 + 1), so we can diff
    against torch.fft.rfft.
    """
    assert out_re.shape == out_im.shape
    B, half = out_re.shape

    dc = out_re[:, 0]  # (B,) — real
    nyquist = out_im[:, 0]  # (B,) — real
    body_re = out_re[:, 1:half].clone()  # (B, half-1)
    body_im = out_im[:, 1:half].clone()  # (B, half-1)

    full = torch.zeros(B, half + 1, dtype=torch.complex64)
    full[:, 0] = dc.to(torch.complex64)
    full[:, half] = nyquist.to(torch.complex64)
    full[:, 1:half] = torch.complex(body_re, body_im)
    return full


# ─────────────────────────────────────────────────────────────────────
# Correctness
# ─────────────────────────────────────────────────────────────────────


# Phase 2c-2 scope: N_logical ∈ {4096, 8192}.  Compute kernel loops over
# HALF_TILES ∈ {1, 2} using indexed copy_tile/pack_tile — see notes/07.
@pytest.mark.parametrize("N", [4096, 8192])
@pytest.mark.parametrize("B", [16])
def test_rfft_device_correctness(device, N, B):
    torch.manual_seed(42)
    x = torch.randn(B, N, dtype=torch.float32)

    # Ground truth (CPU, double-check with torch — same answer torch.fft.rfft
    # gives for any backend).
    X_ref = torch.fft.rfft(x, dim=-1)  # (B, N/2+1) complex64

    # Device rfft.
    tx = ttnn.from_torch(x, dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    tt_re, tt_im = ttnn.experimental.rfft(tx)
    out_re = ttnn.to_torch(tt_re).to(torch.float32)  # (B, N/2)
    out_im = ttnn.to_torch(tt_im).to(torch.float32)

    assert out_re.shape == (B, N // 2), f"shape mismatch: got {tuple(out_re.shape)}"

    # Reconstruct the (B, N/2+1) one-sided spectrum to diff.
    X_got = scipy_packed_to_full(out_re, out_im)

    abs_err = (X_got - X_ref).abs().max().item()
    rel_err = ((X_got - X_ref).norm() / X_ref.norm()).item()
    print(f"  N={N:5d}  B={B:3d}  abs_err={abs_err:.3e}  rel_err={rel_err:.3e}")

    assert rel_err < 5e-5, f"rfft device mismatch at N={N}: rel_err={rel_err:.3e}"


# 1024 rows put two or more rows on each core, so a core's later rows are checked too
# (Blackhole rfft-r4 path at N=4096).
@pytest.mark.parametrize("N", [4096])
@pytest.mark.parametrize("B", [1024])
def test_rfft_device_correctness_multi_row(device, N, B):
    test_rfft_device_correctness(device, N, B)


# ─────────────────────────────────────────────────────────────────────
# Perf
# ─────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("N", [4096, 8192])
@pytest.mark.parametrize("B", [16])
def test_rfft_vs_spl_inner(device, N, B):
    """
    Direct comparison against the SPL inner engine at N/2.

    Our rfft routes the half-length complex FFT through the SPL compute
    kernel at N_inner = N/2.  This test asks: what is SPL alone at that
    same N_inner?  If rfft ≈ SPL(N/2) + small ε, the unscramble/pack is
    cheap.  If rfft >> SPL(N/2), we have a serialization bug.
    """
    n_iter = 100
    N_inner = N // 2

    torch.manual_seed(0)
    # Complex input at half length for direct SPL comparison.
    xr = torch.randn(B, N_inner, dtype=torch.float32)
    xi = torch.randn(B, N_inner, dtype=torch.float32)
    tr = ttnn.from_torch(xr, dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    ti = ttnn.from_torch(xi, dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)

    # SPL via the prim entry (large_single_pass=True).  Note this bypasses
    # fft_dispatch — fft_dispatch would route to fft_two_pass at N>1024.
    try:
        for _ in range(3):
            ttnn._ttnn.operations.experimental.fft.prim.fft(tr, False, ti, "precise", True)
    except Exception as e:
        pytest.skip(f"prim.fft direct call unavailable: {e}")
    ttnn.synchronize_device(device)
    t0 = time.perf_counter()
    for _ in range(n_iter):
        ttnn._ttnn.operations.experimental.fft.prim.fft(tr, False, ti, "precise", True)
    ttnn.synchronize_device(device)
    spl_us = (time.perf_counter() - t0) / n_iter * 1e6

    # Our rfft on a 2x-length real input (same inner FFT size).
    x_real = torch.randn(B, N, dtype=torch.float32)
    tx = ttnn.from_torch(x_real, dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    for _ in range(3):
        ttnn.experimental.rfft(tx)
    ttnn.synchronize_device(device)
    t0 = time.perf_counter()
    for _ in range(n_iter):
        ttnn.experimental.rfft(tx)
    ttnn.synchronize_device(device)
    rfft_us = (time.perf_counter() - t0) / n_iter * 1e6

    print(f"\ndiag  N_logical={N}  N_inner={N_inner}  B={B}  ({n_iter} iters)")
    print(f"  SPL complex at N_inner={N_inner}    {spl_us:8.1f} us/call   {spl_us*1000/(B*N_inner):5.2f} ns/pt_inner")
    print(f"  rfft at N_logical={N}                 {rfft_us:8.1f} us/call   {rfft_us*1000/(B*N):5.2f} ns/pt_logical")
    overhead_us = rfft_us - spl_us
    overhead_pct = 100.0 * overhead_us / spl_us
    print(f"  overhead vs SPL(N_inner):    {overhead_us:+8.1f} us ({overhead_pct:+.1f}%)")


@pytest.mark.parametrize("N", [4096, 8192])
@pytest.mark.parametrize("B", [16])
def test_rfft_device_perf(device, N, B):
    """Perf comparison: torch.fft.rfft (CPU) vs ttnn complex fft vs ttnn rfft."""
    n_iter = 100
    torch.manual_seed(0)
    x = torch.randn(B, N, dtype=torch.float32)

    # ── torch.fft.rfft (CPU threaded) ──
    for _ in range(10):
        torch.fft.rfft(x, dim=-1)
    t0 = time.perf_counter()
    for _ in range(n_iter):
        torch.fft.rfft(x, dim=-1)
    cpu_rfft_us = (time.perf_counter() - t0) / n_iter * 1e6

    # ── ttnn complex fft (existing SPL, baseline) ──
    tx = ttnn.from_torch(x, dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    for _ in range(3):
        ttnn.experimental.fft(tx)
    ttnn.synchronize_device(device)
    t0 = time.perf_counter()
    for _ in range(n_iter):
        ttnn.experimental.fft(tx)
    ttnn.synchronize_device(device)
    ttnn_fft_us = (time.perf_counter() - t0) / n_iter * 1e6

    # ── ttnn device rfft (this PR) ──
    for _ in range(3):
        ttnn.experimental.rfft(tx)
    ttnn.synchronize_device(device)
    t0 = time.perf_counter()
    for _ in range(n_iter):
        ttnn.experimental.rfft(tx)
    ttnn.synchronize_device(device)
    rfft_us = (time.perf_counter() - t0) / n_iter * 1e6

    print(f"\nperf  N={N}  B={B}  ({n_iter} iters)")
    print(
        f"  torch.fft.rfft (CPU threaded)                      "
        f"{cpu_rfft_us:8.1f} us/call   {cpu_rfft_us*1000/(B*N):5.2f} ns/pt"
    )
    print(
        f"  ttnn.experimental.fft    (complex, baseline SPL)   "
        f"{ttnn_fft_us:8.1f} us/call   {ttnn_fft_us*1000/(B*N):5.2f} ns/pt"
    )
    print(
        f"  ttnn.experimental.rfft   (device half-length)      "
        f"{rfft_us:8.1f} us/call   {rfft_us*1000/(B*N):5.2f} ns/pt"
    )
    print(f"  speedup (rfft vs complex fft):  {ttnn_fft_us/rfft_us:.2f}x")


# ─────────────────────────────────────────────────────────────────────
# Spot checks on the scipy packing (not a speed test — just verifies
# the DC / Nyquist convention matches what we document).
# ─────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("N", [4096, 8192])
@pytest.mark.parametrize("B", [16])
def test_rfft_dc_and_nyquist_packing(device, N, B):
    torch.manual_seed(7)
    x = torch.randn(B, N, dtype=torch.float32)
    X_ref = torch.fft.rfft(x, dim=-1)  # (B, N/2+1) complex64

    tx = ttnn.from_torch(x, dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    tt_re, tt_im = ttnn.experimental.rfft(tx)
    out_re = ttnn.to_torch(tt_re).to(torch.float32)
    out_im = ttnn.to_torch(tt_im).to(torch.float32)

    # DC bin → out_real[0]; expect X_ref[0].real, X_ref[0].imag == 0.
    dc_err = (out_re[:, 0] - X_ref[:, 0].real).abs().max().item()
    # Nyquist bin → out_imag[0]; expect X_ref[N/2].real, X_ref[N/2].imag == 0.
    nyq_err = (out_im[:, 0] - X_ref[:, N // 2].real).abs().max().item()

    print(f"  DC packing err = {dc_err:.3e}    Nyquist packing err = {nyq_err:.3e}")
    assert dc_err < 1e-3, f"DC bin not packed into out_real[0]"
    assert nyq_err < 1e-3, f"Nyquist bin not packed into out_imag[0]"
