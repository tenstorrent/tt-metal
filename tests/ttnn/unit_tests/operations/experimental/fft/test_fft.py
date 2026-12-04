# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
#
# SPDX-License-Identifier: Apache-2.0
#
# PR-gate smoke for ttnn.experimental.fft / ifft on Wormhole B0.
# Full N / prim / cache / trace coverage lives in
# tests/ttnn/nightly/unit_tests/operations/experimental/fft/.

import pytest
import torch

import ttnn


def _rel_err(got_complex, ref_complex):
    return (torch.linalg.norm(got_complex - ref_complex) / torch.linalg.norm(ref_complex).clamp_min(1e-12)).item()


def _from_torch(t, device, dtype):
    return ttnn.from_torch(t, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)


@pytest.mark.parametrize("N", [1024, 4096])
def test_fft_returns_correct_shape_and_dtype(device, N):
    torch_in = torch.randn(N, dtype=torch.float32)
    tt_in = _from_torch(torch_in, device, ttnn.float32)
    real, imag = ttnn.experimental.fft(tt_in)
    assert real.shape == tt_in.shape, "real spectrum shape must match input"
    assert imag.shape == tt_in.shape, "imag spectrum shape must match input"
    assert real.dtype == ttnn.float32
    assert imag.dtype == ttnn.float32


@pytest.mark.parametrize(
    "N, dtype, tol",
    [
        (256, ttnn.float32, 5e-4),  # Stockham
        (4096, ttnn.float32, 1e-3),  # two-pass
        (7, ttnn.float32, 5e-3),  # Bluestein
        (256, ttnn.bfloat16, 5e-2),
    ],
)
def test_fft_matches_torch(device, N, dtype, tol):
    torch_in = torch.randn(N, dtype=torch.float32)
    tt_in = _from_torch(torch_in, device, dtype)
    tt_re, tt_im = ttnn.experimental.fft(tt_in)
    got = torch.complex(
        ttnn.to_torch(tt_re).reshape(-1).to(torch.float32),
        ttnn.to_torch(tt_im).reshape(-1).to(torch.float32),
    )
    rel = _rel_err(got, torch.fft.fft(torch_in))
    assert rel < tol, f"fft N={N} dtype={dtype} rel err {rel:.2e} exceeds {tol:.0e}"


@pytest.mark.parametrize("N, dtype, tol", [(256, ttnn.float32, 5e-4), (256, ttnn.bfloat16, 3e-2)])
def test_fft_ifft_roundtrip(device, N, dtype, tol):
    torch_in = torch.randn(N, dtype=torch.float32)
    tt_in = _from_torch(torch_in, device, dtype)
    spec_re, spec_im = ttnn.experimental.fft(tt_in)
    rec_re, rec_im = ttnn.experimental.ifft(spec_re, spec_im)
    got = ttnn.to_torch(rec_re).reshape(-1).to(torch.float32)
    err_imag = ttnn.to_torch(rec_im).reshape(-1).abs().max().item()
    rel = (torch.linalg.norm(got - torch_in) / torch.linalg.norm(torch_in)).item()
    assert rel < tol, f"roundtrip N={N} dtype={dtype} rel err {rel:.2e} exceeds {tol:.0e}"
    assert err_imag < tol, f"reconstructed imag should be ~0 (got {err_imag:.2e})"


@pytest.mark.parametrize("dtype, tol", [(ttnn.float32, 5e-4), (ttnn.bfloat16, 1.5e-1)])
def test_cache_hit_complex_fft_uses_fresh_args(device, dtype, tol):
    """Second complex FFT of the same shape must read the second imag buffer."""
    torch.manual_seed(116)
    N = 16
    ar, ai = torch.randn(1, N), torch.randn(1, N)
    br, bi = torch.randn(1, N), torch.randn(1, N)

    ttnn.experimental.fft(_from_torch(ar, device, dtype), _from_torch(ai, device, dtype))
    n_after_warmup = device.num_program_cache_entries()
    re, im = ttnn.experimental.fft(_from_torch(br, device, dtype), _from_torch(bi, device, dtype))
    n_after_hit = device.num_program_cache_entries()
    assert (
        n_after_hit == n_after_warmup
    ), f"expected a cache HIT on the 2nd complex fft; got {n_after_warmup} → {n_after_hit}"

    got = torch.complex(
        ttnn.to_torch(re).reshape(-1).to(torch.float32),
        ttnn.to_torch(im).reshape(-1).to(torch.float32),
    )
    ref = torch.fft.fft(torch.complex(br, bi).reshape(-1).to(torch.complex64))
    rel = _rel_err(got, ref)
    assert rel < tol, f"cache-hit output wrong: rel {rel:.2e} (tol {tol:.0e})"


def test_fft_perf_n2048_r4_vs_r2(device):
    """Phase 2f-A decision test: does the r4+r2-cleanup path at N=2048
    actually beat the shipped r2 SPL path?

    If YES → commit to the big rfft-r4 kernel refactor (notes/14 Phase 2f-B+),
    projected ~1.4× end-to-end cryo-EM win.
    If NO (r4 slower or parity due to 50% SFPU util at NUM_TILES=2) → pivot;
    the rfft-r4 refactor's upper bound is tiny, not worth the kernel work.

    N=2048, B=16 fp32 complex FFT through the SPL dispatcher.  Runs the
    same workload twice — first with the default (r2 SPL), then with
    TT_FFT_R4_N2048=1 (r4 SPL + HAS_R2_CLEANUP) — and prints the ratio.
    Correctness also asserted at both configurations."""
    import os
    import time

    B, N = 16, 2048
    n_iter = 50
    tol = 1e-3
    torch.manual_seed(0)
    torch_in = torch.randn(B, N, dtype=torch.float32)
    ref = torch.fft.fft(torch_in, dim=-1)

    def run_and_time(label):
        tt_in = _from_torch(torch_in, device, ttnn.float32)
        for _ in range(3):
            ttnn.experimental.fft(tt_in)
        ttnn.synchronize_device(device)
        t0 = time.perf_counter()
        for _ in range(n_iter):
            r, i = ttnn.experimental.fft(tt_in)
        ttnn.synchronize_device(device)
        ms = (time.perf_counter() - t0) / n_iter * 1e3
        got = torch.complex(ttnn.to_torch(r).to(torch.float32), ttnn.to_torch(i).to(torch.float32))
        rel = _rel_err(got, ref)
        assert rel < tol, f"{label} rel err {rel:.2e} > {tol:.0e}"
        return ms, rel

    # Clearing device.program_cache is what forces select_program_factory
    # to re-run (and thus re-read TT_FFT_R4_N2048).  clear_fft_device_caches
    # also exists in some builds but is optional — skip it.
    # ── r2 SPL (default) ──
    os.environ.pop("TT_FFT_R4_N2048", None)
    device.clear_program_cache()
    r2_ms, r2_err = run_and_time("r2")

    # ── r4 SPL + HAS_R2_CLEANUP (Phase 2f-A) ──
    os.environ["TT_FFT_R4_N2048"] = "1"
    device.clear_program_cache()
    r4_ms, r4_err = run_and_time("r4")
    os.environ.pop("TT_FFT_R4_N2048", None)

    npts = B * N
    print(f"\n1D complex FFT perf  B={B}  N={N}  ({n_iter} iters)")
    print(f"  r2 SPL (shipped)                    {r2_ms:9.3f} ms  {r2_ms*1e6/npts:6.2f} ns/pt  rel_err {r2_err:.2e}")
    print(f"  r4 SPL + HAS_R2_CLEANUP (2f-A)      {r4_ms:9.3f} ms  {r4_ms*1e6/npts:6.2f} ns/pt  rel_err {r4_err:.2e}")
    if r4_ms < r2_ms:
        print(f"  → r4 FASTER by {r2_ms/r4_ms:.2f}x  →  commit to rfft-r4 refactor (notes/14)")
    else:
        print(f"  → r4 SLOWER by {r4_ms/r2_ms:.2f}x  →  pivot; rfft-r4 refactor not worth it")


@pytest.mark.parametrize("N, tol", [(2048, 1e-3), (4096, 1e-3)])
def test_fft_matches_torch_single_pass_large(device, N, tol):
    """Pow-2 B >= 16 with pow-2 N in (1024, 8192] routes through the
    single-pass-large path (fp32 only).  Exercises SinglePassLargeStockhamFactory
    at N=2048 by default and SinglePassLargeR4Factory at N=4096 by default.
    Phase 2f-A canary: `TT_FFT_R4_N2048=1 pytest -k single_pass_large -v`
    reroutes the N=2048 case through the r4 + HAS_R2_CLEANUP path."""
    torch.manual_seed(0)
    B = 16
    torch_in = torch.randn(B, N, dtype=torch.float32)
    tt_in = _from_torch(torch_in, device, ttnn.float32)
    real, imag = ttnn.experimental.fft(tt_in)
    got = torch.complex(
        ttnn.to_torch(real).to(torch.float32),
        ttnn.to_torch(imag).to(torch.float32),
    )
    rel = _rel_err(got, torch.fft.fft(torch_in, dim=-1))
    assert rel < tol, f"single-pass-large B={B} N={N} rel err {rel:.2e} exceeds {tol:.0e}"


@pytest.mark.parametrize("B, N", [(3, 1024), (5, 256), (3, 4096), (6, 2048)])
def test_non_pow2_batch_is_auto_padded(device, B, N):
    """Leading-dim product is not a power of two: op must auto-pad to next pow-2,
    run the transform, and slice the padding off so the caller sees shape (B, N)."""
    torch_in = torch.randn(B, N, dtype=torch.float32)
    tt_in = _from_torch(torch_in, device, ttnn.float32)
    real, imag = ttnn.experimental.fft(tt_in)
    assert real.shape == tt_in.shape, f"expected shape {tt_in.shape}, got {real.shape}"
    got = torch.complex(
        ttnn.to_torch(real).to(torch.float32),
        ttnn.to_torch(imag).to(torch.float32),
    )
    rel = _rel_err(got, torch.fft.fft(torch_in, dim=-1))
    assert rel < 2e-3, f"non-pow2 batch B={B} N={N} rel err {rel:.2e}"


def test_rank3_non_pow2_batch_is_auto_padded(device):
    """A rank-3 input (5, 7, 64) has leading-dim product 35, not pow-2. Auto-pad path
    must restore the original rank-3 shape on the way back."""
    torch_in = torch.randn(5, 7, 64, dtype=torch.float32)
    tt_in = _from_torch(torch_in, device, ttnn.float32)
    real, imag = ttnn.experimental.fft(tt_in)
    assert real.shape == tt_in.shape
    got = torch.complex(
        ttnn.to_torch(real).to(torch.float32),
        ttnn.to_torch(imag).to(torch.float32),
    )
    rel = _rel_err(got, torch.fft.fft(torch_in, dim=-1))
    assert rel < 2e-3, f"rank-3 non-pow2 batch rel err {rel:.2e}"


@pytest.mark.parametrize("N", [256, 1024, 4096])
def test_tile_layout_is_auto_converted(device, N):
    """TILE input used to be rejected; now auto-converts to ROW_MAJOR for the FFT
    and converts back on return so the caller gets a TILE output."""
    torch_in = torch.randn(1, N, dtype=torch.float32)
    tt_in = ttnn.from_torch(
        torch_in, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device
    )
    real, imag = ttnn.experimental.fft(tt_in)
    assert real.layout == ttnn.TILE_LAYOUT, "output layout must match input layout"
    assert imag.layout == ttnn.TILE_LAYOUT
    got = torch.complex(
        ttnn.to_torch(real).reshape(-1).to(torch.float32),
        ttnn.to_torch(imag).reshape(-1).to(torch.float32),
    )
    ref = torch.fft.fft(torch_in.reshape(-1))
    rel = _rel_err(got, ref)
    assert rel < 2e-3, f"TILE auto-convert N={N} rel err {rel:.2e}"


@pytest.mark.parametrize("N", [44100, 48000, 22050])
def test_large_unaligned_length_works(device, N):
    """Common audio lengths (not pow-2 and not a multiple of 1024) go through
    Bluestein's chirp-Z. The Case-B / zero_pad_to_m paths now use single-core
    ttnn.pad (clamped-CB) instead of the 17x multicore pad, so lengths up to
    ~128 K (fp32) work without a dedicated streaming kernel."""
    torch_in = torch.randn(1, N, dtype=torch.float32)
    tt_in = _from_torch(torch_in, device, ttnn.float32)
    real, imag = ttnn.experimental.fft(tt_in)
    assert real.shape == tt_in.shape, f"N={N}: shape {real.shape} != input {tt_in.shape}"
    got = torch.complex(
        ttnn.to_torch(real).reshape(-1).to(torch.float32),
        ttnn.to_torch(imag).reshape(-1).to(torch.float32),
    )
    rel = _rel_err(got, torch.fft.fft(torch_in.reshape(-1)))
    # Bluestein tolerance: single-precision chirp-Z accumulates more
    # rounding error than a plain radix-2 pass, especially for long N.
    assert rel < 5e-3, f"N={N} rel err {rel:.2e} exceeds 5e-3"


def test_rank3_large_n_keeps_input_shape(device):
    """The large-page merge path must restore leading dimensions, not return a flat (B, N)."""
    torch_in = torch.randn(2, 2, 32768, dtype=torch.float32)
    tt_in = _from_torch(torch_in, device, ttnn.float32)
    real, imag = ttnn.experimental.fft(tt_in)
    assert real.shape == tt_in.shape
    assert imag.shape == tt_in.shape
    got = torch.complex(
        ttnn.to_torch(real).to(torch.float32),
        ttnn.to_torch(imag).to(torch.float32),
    )
    rel = _rel_err(got, torch.fft.fft(torch_in, dim=-1))
    assert rel < 1e-3, f"rank-3 fft rel err {rel:.2e}"
