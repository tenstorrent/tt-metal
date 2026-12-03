# rfft Design — Phase 2+3 fused into SPL

Status: **Phase 2a → 2b-E implemented; correctness ✅; perf blocked on
NCRISC software-FP bottleneck**.  Next step: see
[`07-rfft-phase2c-sfpu-unscramble.md`](07-rfft-phase2c-sfpu-unscramble.md)
for the 2× fix (SFPU vector unscramble in the compute kernel).

### Phase progress

- ✅ Phase 1 — Python prototype (host pack + host unscramble), proved math.
- ✅ Phase 2a — scaffolding, reader-rfft kernel, factory stub.
- ✅ Phase 2b-A — outer twiddle host helper.
- ✅ Phase 2b-B — writer kernel with in-place scalar unscramble.
- ✅ Phase 2b-C — `RfftDeviceOperation` + public `ttnn.experimental.rfft` API.
- ✅ Phase 2b-E — device-resident correctness tests, `rel_err = 1.7e-7`.
- 🔴 Phase 2b-Perf — measured 51 ns/pt (2.2× slower than two-pass).  Skip
  diagnostic proved the gap is entirely NCRISC software-FP (~2600 us of
  pair-loop FP math per call).  With unscramble skipped: **11.5 ns/pt =
  1.98× speedup over two-pass — proven achievable.**
- ⏳ Phase 2c — move unscramble to compute kernel (SFPU).  Design doc at
  `07-rfft-phase2c-sfpu-unscramble.md`.

## Original draft (below)

## Goal

A true half-length rfft for real-valued input, fused into the existing
SPL kernel.  Target: cryo-EM frames (N = 4096 fp32), ~2× over the
current `ttnn.experimental.fft(x_real)` path (which wastes half the work
by multiplying a zero imag tensor).

Measured today (Phase 1 prototype, host pack + host unscramble):

| N    | ttnn complex SPL | Python rfft prototype | Ratio |
|-----:|-----------------:|----------------------:|------:|
| 2048 | 709 µs           | 1055 µs               | 0.67× |
| 4096 | 1502 µs          | 1470 µs               | 1.02× |
| 8192 | 3113 µs          | 2625 µs               | 1.19× |

Host pack/unscramble + 4 `from_torch/to_torch` calls per iter eat
~750–1100 µs of overhead.  Target after Phases 2+3: ~1.9–2.0× over
complex SPL.

## Math

For real x[0..N-1] (N even, N_logical in this doc):

```
z[n]   = x[2n] + i * x[2n+1],     n ∈ [0, N/2)              (pack)
Z[k]   = FFT_{N/2}(z)                                        (inner)
X[k]   = ½(Z[k] + Z*[half-k]) − i·½·W^k·(Z[k] − Z*[half-k])  (unscramble)
X[0]   = Re(Z[0]) + Im(Z[0])                                 (DC)
X[N/2] = Re(Z[0]) − Im(Z[0])                                 (Nyquist)
W^k    = exp(-2πik/N_logical),    k ∈ [1, N/2 − 1]
```

Hermitian symmetry gives X[N − k] = conj(X[k]), so the unique spectrum
is X[0..N/2] (N/2 + 1 complex values).

## Shape convention

Standard torch returns (B, N/2 + 1) complex.  N/2 + 1 is not pow-2,
which is awkward for our tile-based tensors.  Instead we use the scipy
RFFT convention:

```
output shape: (B, N/2)  real + imag tensors
output[0]: complex with  .re = X[0].re,   .im = X[N/2].re  (both real)
output[k]: X[k]  for k ∈ [1, N/2 − 1]
```

This keeps the output tile-friendly.  Caller can split out X[0] and
X[N/2] trivially:  `X0 = re[0]; XN2 = im[0]; X_middle = re[1:] + 1j·im[1:]`.

## Public API

```python
spec_re, spec_im = ttnn.experimental.rfft(x_real, precision="precise")
# x_real:  (B, N_logical) fp32 ROW_MAJOR, N_logical ∈ {2048, 4096, 8192}, pow-2
# spec_re: (B, N_logical / 2) fp32 ROW_MAJOR, scipy convention
# spec_im: same shape
```

Gate (initial impl):
- fp32 only
- forward only
- N_logical ∈ {2048, 4096, 8192} (inner N ∈ {1024, 2048, 4096})
- B ≥ 16
- ROW_MAJOR
- any case outside falls back to `fft(x_real)` (complex SPL path)

Later: bf16, inverse (irfft), BH, larger N.

## Kernel changes

### spl_reader.cpp — new compile-time flag `REAL_INPUT_RFFT=1`

When set:

1. Only ONE input tensor (`in_r_gen`); no `in_i_gen`.
2. Logical row = 2 × N_inner fp32.  Page_size = 2N_inner · 4 B.
3. Add new CB `STAGING_RFFT` with 1 slot of 2N_inner · 4 B
   (= 16 KB at N_logical = 4096).  Holds the raw interleaved row.
4. Load loop:
   ```cpp
   for (uint32_t t = 0; t < 2 * NUM_TILES_INNER; ++t) {
       noc.async_read(in_r_gen, cb_staging, kTileBytes,
                      {.page_id = row, .offset_bytes = t * kTileBytes},
                      {.offset_bytes = t * kTileBytes});
   }
   noc.async_read_barrier();
   ```
5. Pack: scalar in-L1 interleave
   ```cpp
   for (uint32_t i = 0; i < N_inner; ++i) {
       state_r[i] = staging[2*i];
       state_i[i] = staging[2*i + 1];
   }
   ```
   Cost at N_inner = 2048: ~4-8 µs (one-shot per batch row).
6. Proceed with existing bit-reversal + stages, UNCHANGED.

### spl_writer.cpp — new compile-time flag `UNSCRAMBLE_RFFT=1`

When set:

1. New tensor param: `OUT_TW_R`, `OUT_TW_I` — the outer unscramble
   twiddle table (shape `(N_inner,)`, broadcast across batch).
   Precomputed on host via existing cache pattern.
2. Instead of writing STATE directly, read STATE + mirror and compute
   X[k] before writing:
   ```cpp
   for (uint32_t k = 1; k < N_inner; ++k) {
       const uint32_t km = N_inner - k;  // mirror index
       const float Zr_k = state_r[k], Zi_k = state_i[k];
       const float Zr_m = state_r[km], Zi_m = state_i[km];
       // Hermitian even part A, odd part D
       const float Ar = 0.5f * (Zr_k + Zr_m);
       const float Ai = 0.5f * (Zi_k - Zi_m);
       const float Dr = 0.5f * (Zr_k - Zr_m);
       const float Di = 0.5f * (Zi_k + Zi_m);
       // i · W^k · D
       const float Wr = tw_r[k], Wi = tw_i[k];
       const float iWr = -Wi, iWi = Wr;
       const float iWDr = iWr * Dr - iWi * Di;
       const float iWDi = iWr * Di + iWi * Dr;
       // X[k] = A − i·W^k·D
       out_r[k] = Ar - iWDr;
       out_i[k] = Ai - iWDi;
   }
   // k = 0 (scipy packing)
   out_r[0] = state_r[0] + state_i[0];   // X[0].re
   out_i[0] = state_r[0] - state_i[0];   // X[N/2].re (packed into im slot)
   ```
   Then DMA the output row back to DRAM.

Cost of scalar unscramble at N_inner = 2048: ~15-25 µs per row (one-shot).

### spl_compute.cpp — NO changes

Inner FFT is unchanged.  Compute runs exactly as today.

## Host side

- New `SinglePassLargeRfftFactory` OR add `rfft_mode` to existing SPL
  factory.  Preference: separate factory for clarity; shared helpers.
- Twiddle generation adds `outer_rfft_twiddles(N_logical)`:
  `W[k] = exp(-2πik/N_logical)` for k ∈ [0, N_inner].  Cached per
  `(device, N_logical)` via same `leak_static_map` pattern.
- New `fft_single_pass_large_rfft()` dispatch in `fft.cpp`.
- New public `rfft()` C++ op + nanobind binding.

## Implementation order (3 commits, 2-3 days)

1. **Commit 1 — Phase 2a: reader pack**
   - Add `REAL_INPUT_RFFT` flag + STAGING_RFFT CB + pack loop
   - Writer still outputs raw Z, unscramble on host (Python wrapper)
   - Correctness vs torch.fft.rfft at all three N
   - Measure perf: should remove 1-2 `from_torch` host trips

2. **Commit 2 — Phase 2b: writer unscramble**
   - Add `UNSCRAMBLE_RFFT` flag + outer twiddle load + unscramble loop
   - Correctness unchanged, now zero host unscramble
   - Measure perf: should hit ~2× over complex SPL

3. **Commit 3 — Phase 2c: public API**
   - `ttnn.experimental.rfft(x)` with nanobind binding + docstring
   - Gate + two-pass fallback
   - Unit tests merged into `test_fft.py`

## Open questions for reviewer

1. **Shape convention**: scipy (X[N/2] in im[0]) or full (B, N/2 + 1)?
   Default proposed: scipy (keeps pow-2).

2. **Separate factory or flag on SPL?**  Default proposed: separate
   factory `SinglePassLargeRfftFactory`, because the reader/writer
   diverge enough that a shared factory would be messy.

3. **Gate**: should N_logical = 1024 go through rfft too (using inner
   N = 512)?  Would need a different inner engine (single-tile batch
   FFT at N = 512).  Default proposed: NO, keep rfft gated to
   N_logical > 1024 so we always use SPL as the inner engine.

4. **bf16 and inverse**: scope now or defer?  Default proposed: defer,
   this PR is fp32 forward only.
```

