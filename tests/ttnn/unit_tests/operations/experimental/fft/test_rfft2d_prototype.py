# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
#
# test_rfft2d_prototype.py — Phase 2d first draft: 2D real FFT by composition.
#
# Strategy (device-only, no host round-trips in the hot path):
#
#   1. Row pass:  ttnn.experimental.rfft on each row of (B*N1, N2)
#                 →  (B*N1, N2/2) real + imag, scipy-packed along N2.
#
#   2. Reshape to (B, N1, N2/2), transpose last two dims via
#      ttnn.experimental.transpose_rm → (B, N2/2, N1).
#
#   3. Column pass:  ttnn.experimental.fft(real, imag) on (B*N2/2, N1)
#                    → full complex FFT along N1.  No separate op needed.
#
#   4. Transpose back to (B, N1, N2/2) — this is our final output,
#      KEPT IN scipy packing along N2 (matches our 1D rfft API).
#
# Output layout:
#   out_re, out_im: (B, N1, N2/2) fp32 each.
#   For k2 ∈ [1, N2/2 - 1]:
#       X[k1, k2] = out_re[:,:,k2] + i · out_im[:,:,k2]       (plain complex bin)
#
#   Column 0 packs X[k1, 0] and X[k1, N2/2] together because the row rfft
#   stuffed DC into real[:,0] and Nyquist into imag[:,0].  The column FFT
#   then produced:
#       Y[k1] := out_re[:,:,0] + i · out_im[:,:,0]
#              = FFT(DC_row)[k1] + i · FFT(Nyquist_row)[k1]
#
#   Both FFT(DC_row) and FFT(Nyquist_row) are complex-valued in general
#   (their inputs are real, but the DFT of a real sequence is complex).
#   The host-side helper `scipy2d_to_torch_rfft2` below splits them back
#   via conjugate symmetry:
#       X[k1,   0]    = (Y[k1] + conj(Y[N1-k1])) / 2
#       X[k1, N2/2]  = −i · (Y[k1] − conj(Y[N1-k1])) / 2
#
#   (This is the standard "two reals into one complex rfft" trick in
#   reverse — same identity we use for the 1D row pack, just applied
#   post-hoc on column 0 instead of at the start.)
#
# Scope v0.1:
#   - N1, N2 ∈ {4096, 8192}         (so row rfft hits Phase 2c-2)
#   - B ∈ {1, 2, 4}                 (cryo-EM 4096²: B=1 per frame)
#   - fp32 only
#   - ROW_MAJOR layout
#   - All intermediate tensors live on device; only output comes back
#     to host for the correctness diff.
#
# Perf target for cryo-EM 4096² (B=1):
#   complex 2D baseline (naive): ~2 × 384 ms = ~768 ms
#   rfft2d (this)              : ~2× speedup → ~400 ms
#   torch.fft.rfft2 (CPU)      : baseline to beat

import time

import pytest
import torch

import ttnn


# ─────────────────────────────────────────────────────────────────────
# The op itself — pure Python composition of existing device kernels.
# ─────────────────────────────────────────────────────────────────────

def rfft2d_proto_device(tx: "ttnn.Tensor") -> "tuple[ttnn.Tensor, ttnn.Tensor]":
    """
    2D rfft by composition.  Takes an on-device real tensor of shape
    (B, N1, N2) and returns (out_re, out_im) on device of shape
    (B, N1, N2//2) each, scipy-packed along N2.

    Nothing round-trips to host inside this function.  Reshape calls
    are view-only on ROW_MAJOR layout.
    """
    # Shape introspection — use .shape (logical) since our row-major fp32
    # tensors here are expected to have no padding (dims are multiples of 32).
    shape = tx.shape
    assert len(shape) == 3, f"rfft2d expects (B, N1, N2); got {shape}"
    B, N1, N2 = int(shape[0]), int(shape[1]), int(shape[2])
    assert N1 % 32 == 0 and N2 % 32 == 0, "transpose_rm requires inner dims multiple of 32"
    half2 = N2 // 2

    # ── Step 1: Row pass (rfft along N2) ──
    # Flatten to (B*N1, N2) for the 1D rfft op.
    tx_flat = ttnn.reshape(tx, [B * N1, N2])
    re_s, im_s = ttnn.experimental.rfft(tx_flat)
    # re_s, im_s: (B*N1, N2/2) each, scipy-packed along the last dim.

    # ── Step 2: Reshape + transpose to (B, N2/2, N1) ──
    re_s3 = ttnn.reshape(re_s, [B, N1, half2])
    im_s3 = ttnn.reshape(im_s, [B, N1, half2])
    re_t = ttnn.experimental.transpose_rm(re_s3)  # (B, N2/2, N1)
    im_t = ttnn.experimental.transpose_rm(im_s3)

    # ── Step 3: Column pass (complex FFT along N1) ──
    re_t_flat = ttnn.reshape(re_t, [B * half2, N1])
    im_t_flat = ttnn.reshape(im_t, [B * half2, N1])
    col_re, col_im = ttnn.experimental.fft(re_t_flat, im_t_flat)
    # col_re, col_im: (B*N2/2, N1) each.

    # ── Step 4: Transpose back to (B, N1, N2/2) ──
    col_re3 = ttnn.reshape(col_re, [B, half2, N1])
    col_im3 = ttnn.reshape(col_im, [B, half2, N1])
    out_re = ttnn.experimental.transpose_rm(col_re3)  # (B, N1, N2/2)
    out_im = ttnn.experimental.transpose_rm(col_im3)
    return out_re, out_im


# ─────────────────────────────────────────────────────────────────────
# Host-side helper: unpack our scipy-along-N2 layout to torch.fft.rfft2
# layout for the correctness diff.  NOT on the perf hot path.
# ─────────────────────────────────────────────────────────────────────

def scipy2d_to_torch_rfft2(
    out_re: torch.Tensor, out_im: torch.Tensor
) -> torch.Tensor:
    """
    Convert our (B, N1, N2/2) scipy-packed-along-N2 output to
    torch.fft.rfft2's (B, N1, N2/2+1) complex layout.

    Column 0 of our output encodes Y[k1] = X[k1, 0] + i·X[k1, N2/2],
    which we split via conjugate symmetry:

        X[k1,   0]   = ( Y[k1] + conj(Y[N1-k1]) ) / 2
        X[k1, N2/2]  = -i · ( Y[k1] - conj(Y[N1-k1]) ) / 2

    Columns 1..N2/2-1 are already plain complex bins.
    """
    assert out_re.shape == out_im.shape
    B, N1, half2 = out_re.shape

    Y = torch.complex(out_re[:, :, 0], out_im[:, :, 0])  # (B, N1)
    # Y_rev[:, k1] = conj(Y[:, N1 - k1]), with Y_rev[:, 0] = conj(Y[:, 0]).
    Y_rev = torch.cat([Y[:, 0:1], Y[:, 1:].flip(-1)], dim=-1).conj()

    X_0    = (Y + Y_rev) / 2.0
    X_nyq  = -1j * (Y - Y_rev) / 2.0

    full = torch.zeros(B, N1, half2 + 1, dtype=torch.complex64)
    full[:, :, 0]      = X_0
    full[:, :, half2]  = X_nyq
    full[:, :, 1:half2] = torch.complex(
        out_re[:, :, 1:half2].to(torch.float32),
        out_im[:, :, 1:half2].to(torch.float32),
    )
    return full


# ─────────────────────────────────────────────────────────────────────
# Correctness — Phase 2d v0.1 scope: N1=N2 ∈ {4096, 8192}, B ∈ {1, 2}
# ─────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("N1,N2", [(4096, 4096), (4096, 8192), (8192, 8192)])
@pytest.mark.parametrize("B", [1, 2])
def test_rfft2d_correctness(device, B, N1, N2):
    torch.manual_seed(42)
    x = torch.randn(B, N1, N2, dtype=torch.float32)

    # Ground truth: torch.fft.rfft2
    X_ref = torch.fft.rfft2(x, dim=(-2, -1))  # (B, N1, N2/2+1) complex64

    # Device rfft2d.
    tx = ttnn.from_torch(x, dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    tt_re, tt_im = rfft2d_proto_device(tx)
    out_re = ttnn.to_torch(tt_re).to(torch.float32)  # (B, N1, N2/2)
    out_im = ttnn.to_torch(tt_im).to(torch.float32)

    X_got = scipy2d_to_torch_rfft2(out_re, out_im)

    abs_err = (X_got - X_ref).abs().max().item()
    rel_err = ((X_got - X_ref).norm() / X_ref.norm()).item()
    print(f"  B={B:2d}  N1={N1:5d}  N2={N2:5d}  abs_err={abs_err:.3e}  rel_err={rel_err:.3e}")

    # fp32, two FFT passes composed — looser tolerance than 1D (~5e-5 floor).
    assert rel_err < 5e-4, f"rfft2d mismatch at (B={B},N1={N1},N2={N2}): rel_err={rel_err:.3e}"


# ─────────────────────────────────────────────────────────────────────
# Perf — cryo-EM 4096² target (B=1 per frame, ~40 frames per movie)
# ─────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("N1,N2", [(4096, 4096)])
@pytest.mark.parametrize("B", [1])
def test_rfft2d_perf_cryoem(device, B, N1, N2):
    """Cryo-EM 4096² baseline.  Compare 3 implementations:
         1. torch.fft.rfft2 (CPU, multi-threaded)
         2. Naive: two complex 1D ffts with transpose in between
         3. rfft2d_proto (this PR)
    """
    n_iter = 30  # 4096² is big — 30 iters is plenty
    torch.manual_seed(0)
    x = torch.randn(B, N1, N2, dtype=torch.float32)

    # ── 1. torch CPU reference ──
    for _ in range(3):
        torch.fft.rfft2(x, dim=(-2, -1))
    t0 = time.perf_counter()
    for _ in range(n_iter):
        torch.fft.rfft2(x, dim=(-2, -1))
    torch_ms = (time.perf_counter() - t0) / n_iter * 1e3

    # ── 2. Naive composition with complex FFT (no rfft) ──
    tx = ttnn.from_torch(x, dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    def naive_complex_2d(tx_):
        shape = tx_.shape
        B_, N1_, N2_ = int(shape[0]), int(shape[1]), int(shape[2])
        # Row pass: complex FFT of real signal (imag=0)
        tx_flat = ttnn.reshape(tx_, [B_ * N1_, N2_])
        r1, i1 = ttnn.experimental.fft(tx_flat)
        r1_3 = ttnn.reshape(r1, [B_, N1_, N2_])
        i1_3 = ttnn.reshape(i1, [B_, N1_, N2_])
        r1_t = ttnn.experimental.transpose_rm(r1_3)
        i1_t = ttnn.experimental.transpose_rm(i1_3)
        r1_t_flat = ttnn.reshape(r1_t, [B_ * N2_, N1_])
        i1_t_flat = ttnn.reshape(i1_t, [B_ * N2_, N1_])
        r2, i2 = ttnn.experimental.fft(r1_t_flat, i1_t_flat)
        return r2, i2

    for _ in range(2):
        naive_complex_2d(tx)
    ttnn.synchronize_device(device)
    t0 = time.perf_counter()
    for _ in range(n_iter):
        naive_complex_2d(tx)
    ttnn.synchronize_device(device)
    naive_ms = (time.perf_counter() - t0) / n_iter * 1e3

    # ── 3. rfft2d_proto ──
    for _ in range(2):
        rfft2d_proto_device(tx)
    ttnn.synchronize_device(device)
    t0 = time.perf_counter()
    for _ in range(n_iter):
        rfft2d_proto_device(tx)
    ttnn.synchronize_device(device)
    rfft2d_ms = (time.perf_counter() - t0) / n_iter * 1e3

    # Points processed per call: B * N1 * N2 (full 2D domain).
    npts = B * N1 * N2
    print(f"\n2D rfft perf  B={B}  {N1}x{N2}  ({n_iter} iters)")
    print(f"  torch.fft.rfft2 (CPU threaded)            {torch_ms:9.2f} ms  {torch_ms*1e6/npts:6.2f} ns/pt")
    print(f"  ttnn naive complex 2D fft (baseline)      {naive_ms:9.2f} ms  {naive_ms*1e6/npts:6.2f} ns/pt")
    print(f"  ttnn rfft2d_proto (this PR)               {rfft2d_ms:9.2f} ms  {rfft2d_ms*1e6/npts:6.2f} ns/pt")
    print(f"  speedup (rfft2d vs naive complex 2D):     {naive_ms/rfft2d_ms:.2f}x")
    print(f"  slowdown vs torch CPU rfft2:              {rfft2d_ms/torch_ms:.2f}x")
