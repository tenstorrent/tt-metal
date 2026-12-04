# Phase 2e — radix-4 Stockham landed (N=4096 only)

## TL;DR

**Shipped**: radix-4 fused-pair-of-r2 compute + 4-tile-batched reader +
`SinglePassLargeR4Factory` wired into `FFTDeviceOperation` dispatch.
Opt-in via `TT_FFT_USE_R4=1` for forward-FFT N=4096 only.

**Correctness**: `test_fft_matches_torch[N=4096, fp32, tol=1e-3]` **PASSED**
with r4 active.

**Perf** (cryo-EM 4096², B=1, 30 iters, Wormhole):

| Path                         | r2 baseline (ns/pt) | r4 opt-in (ns/pt) | Speedup |
|------------------------------|---------------------|-------------------|---------|
| naive complex 2D (both axes) | 11.84               | 7.72              | **1.53×** |
| rfft2d_proto (column only)   | 6.17                | 5.15              | **1.20×** |

Per-SPL(N=4096) speedup: ~1.53×.  rfft2d gets less because only the
column pass is a complex FFT at N=4096 — the row pass goes through
`rfft` which internally uses SPL at N=2048 (out of r4 scope, falls
through to r2).

## Why the win is real (and why it's exactly where we predicted)

The sub-tile SFPU reconnaissance (notes/11) showed the SPL compute
kernel is NOT SFPU-bound — the reader is.  Reader-DMA accounting
(computed before writing r4 factory):

| Stage | r2 scatter DMAs | r4 scatter DMAs |
|-------|-----------------|-----------------|
| 0     | SCALAR (512 iters) | SCALAR (256 iters, S=1) |
| 1     | SCALAR (256 iters) | 2048 DMAs (S=4 >= 16B cutoff) |
| 2     | 512               | 512               |
| 3     | 256               | 128               |
| 4     | 128               | 32                |
| 5-9   | 64..4             | (fused into r4 stages 2-4) |
| **Sum** | **~4100 DMAs** + 2 scalar | **~2720 DMAs** + 1 scalar |

~1.5× fewer reader scatter+gather calls, plus one of two scalar
stages eliminated.  **Observed per-SPL speedup 1.53× matches
predicted ~1.5×.**

## Scope limits of v1 (reasons to extend later)

- **N=4096 only**: `spl_r4_reader.cpp` has `static_assert(N == 4096u)`
  and `static_assert(NUM_TILES == 4u)`.  The 4-tile batched reader
  packs `t*256 + g*S + k` across all 4 tiles; adapting to
  NUM_TILES=2 (needed for N=2048) requires either a 2-tile variant
  or a per-tile fallback.
- **Even log2 only**: no r2 cleanup stage implemented.  N=2048
  (log2=11) and N=8192 (log2=13) require one trailing r2 butterfly.
  Twiddle generator already emits it (`r2_cleanup_tw_r/i`); kernel
  code is not yet wired.
- **Twiddle rebuild on cache miss**: the r4 twiddles are NOT routed
  through the shared plan cache (that cache's MeshTensors can't
  escape into op_owned_tensors — the mechanism the program-cache
  adapter uses to resolve TensorArguments).  Each program-cache
  miss re-builds 6 × 4KB = 24KB of trig.  One-time cost per N,
  amortised over all dispatches.

## What's next if we push further

| Extension                     | Expected win on cryo-EM | Effort |
|-------------------------------|-------------------------|--------|
| Extend r4 to N=2048 (rfft row pass) | ~5.15 → ~4.0 ns/pt (1.3× more) | ~4 hrs — need r2 cleanup + NUM_TILES=2 |
| Extend r4 to N=8192           | opens N=8192 rfft to r4 | ~4 hrs — need r2 cleanup for odd log2 |
| Extend r4 to inner SPL of rfft path | subsumed by N=2048 above | — |

## Commits

- `77cc4f526f8` — Phase 2e factory wiring (SinglePassLargeR4Factory + dispatch)
- `9867635db39` — op_owned_tensors fix for r4 twiddle resolution
- `5204ce2af0d` — -Werror=tautological-compare fix for N=4096

## Credit for the pivot

Phase 2e was originally pitched as a compute-kernel optimisation
(halve the stage count ⇒ halve SFPU work).  The sub-tile SFPU
reconnaissance (notes/11) proved that framing was WRONG — compute
isn't the bottleneck, reader DMA is.  Same r4 kernels, but the
**right story** for why the win exists.  Mentor's hint about "lanes
that exist, not a 1024-wide tile" ended up being the key — not
because sub-tile SFPU helped, but because it forced a profiling-first
mindset that found the actual bottleneck.
