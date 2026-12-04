# Phase 2e radix-4 — mentor check-in (Dec 4 2026)

## Where we are

**Status**: 6 commits in on branch `pkorhale/fft-correctness-fixes`
(tip `3d8a4acf416`), all pre-WH (no builds consumed yet).

**Shipped before this phase (Phase 2c + 2d, on WH)**:

| Workload             | Perf          | Speedup vs baseline |
|----------------------|---------------|---------------------|
| 1D rfft N=4096       | 12.68 ns/pt   | 1.81x               |
| 1D rfft N=8192       | 13.27 ns/pt   | 1.79x               |
| 2D rfft 4096² cryo   | 6.17 ns/pt    | 1.92x (vs naive)    |

The 2D is a pure Python composition of existing device ops (notes/08);
hit the theoretical ceiling, no dedicated C++ op needed.

## Phase 2e — radix-4 attempt, what's written

All six commits derisked via local tests:

1. **notes/09** — plan + cost model
2. **test_radix4_reference.py** — pure-numpy radix-4 Stockham, verified
   bit-identical to `numpy.fft.fft` for N in {4..8192} (rel_err ~1e-16)
3. **stockham_host.hpp radix4_twiddles** — host twiddle generator in
   tile-replicated layout (1 tile per stage per component), verified
   standalone
4. **spl_r4_compute.cpp** — TRISC compute kernel, direct line-by-line
   port of python reference.  4-in/4-out butterfly, 4 cmuls + 8 complex
   add/subs, uses `pack_tile<true, oi>` for 4-slot Y_OUT writes
5. **spl_r4_reader.cpp** — BRISC reader with 4-tile batching
6. **spl_r4_program_spec.hpp** — 31 of 32 CB budget

## Design choice I want to sanity-check

### Twiddle layout
Fused pair of r2 stages, NOT textbook r4:
```
w_half    = exp(-pi i k / S)       (2nd r2 substage twiddle)
w_quarter = exp(-pi i k / (2S))    (1st r2 substage twiddle)
w_q_nj    = w_quarter * (-j)       (folds the "+S" shift)
```
This gives uniform SFPU code (no branches for -j swizzle) at the cost of
4 cmuls per butterfly vs textbook r4's 3.  The uniformity matters
because our SFPU primitive is push-heavy (8 pushes per cmul).

**Q1 to mentor**: textbook r4 w/ runtime real/imag swizzle for the -j
term — worth it?  Would save 1 cmul per butterfly (~25% SFPU).

### 4-tile batching
Each compute call processes ALL 4 tiles of a row at once by packing
`t*256 + g*S + k` into X0..X3 CBs (1024 element-bflys per call, 100%
SFPU util).  Per batch row:

| Approach       | Compute calls | SFPU util |
|----------------|---------------|-----------|
| r2 (current)   | 44            | 50%       |
| r4 per-tile    | 21            | 25%       |
| r4 4-tile batched (what I'm building) | **6** | 100%     |

**Q2 to mentor**: for N=8192 (NUM_TILES=8), the clean approach is
2 batches of 4-tiles per in-tile stage → 10 in-tile + 1 cross-tile r4 +
1 r2 cleanup = 12 calls.  Alternative is 8-tile batching for a single
call per stage.  Worth the extra CB complexity?

### Cross-tile r4 (N=4096 only)
Replaces 2 r2 cross-tile stages (4 calls) with 1 r4 cross-tile stage
(1 call).  Reader does 4 full-tile DMAs into X0..X3.  No special
compute code path — same butterfly as in-tile.

## What remains to run on WH

1. `single_pass_large_r4_factory.cpp` — ~200 lines of mostly-boilerplate
   that:
   - Fetches `Radix4TwiddlesPlan` from cache
   - Binds 6 twiddle TensorParams + in/out
   - Builds ProgramSpec with r4 kernels
2. Add `use_radix4` flag to `FFTParams`
3. Dispatch case in `fft_device_operation.cpp` + composite router hook
4. Writer kernel unchanged — existing `spl_writer.cpp` just drains STATE

Then WH build + correctness test + perf comparison.

## Honest revised perf estimate

Original estimate (notes/09): 1.3x → 2D cryo ~77ms
Revised after cost deep-dive: **1.5-2x** on 1D → **2D cryo ~50-65ms**

The win is almost entirely in **halved stage count = halved per-stage
orchestration overhead**, not SFPU savings (SFPU ops are identical to
r2 at 4-tile batching).

**Q3 to mentor**: before I spend another 2-3 hours on factory +
dispatch + WH iteration, is this a sensible ROI vs:
  (a) Stopping Phase 2e, calling 1.92x cryo-EM done, moving to K3 sizes
      (5760, 4092) with mixed radix
  (b) Switching to SFPU micro-opts on the existing r2 kernel
      (fuse cmul + butterfly add/sub into fewer DST register sessions)
  (c) Any other direction they'd prioritize given the cryo-EM target?

## Specific review requests

Files to look at (in priority order if time is short):
1. `tests/ttnn/unit_tests/operations/experimental/fft/test_radix4_reference.py` — the algorithm
2. `ttnn/cpp/ttnn/operations/experimental/fft/device/kernels/compute/spl_r4_compute.cpp` — butterfly code
3. `ttnn/cpp/ttnn/operations/experimental/fft/device/kernels/dataflow/spl_r4_reader.cpp` — scatter/gather
4. `ttnn/cpp/ttnn/operations/experimental/fft/device/stockham_host.hpp` — radix4_twiddles
5. `ttnn/cpp/ttnn/operations/experimental/fft/device/spl_r4_program_spec.hpp` — CB layout

Branch: `pkorhale/fft-correctness-fixes` (tip `3d8a4acf416`)
