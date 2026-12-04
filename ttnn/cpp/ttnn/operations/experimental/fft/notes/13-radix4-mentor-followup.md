# Phase 2e radix-4 — mentor follow-up (Dec 4 2026)

Follow-up to `10-radix4-mentor-checkin.md`.  Phase 2e has landed; this
is the measurement + what-next.

## Headline

Radix-4 is the default for N=4096 forward complex FFT.  Measured on WH:

| Workload                         | Pre-Phase-2e | Phase 2e (default) | Speedup |
|----------------------------------|--------------|--------------------|---------|
| Complex FFT N=4096 (per call)    | 11.84 ns/pt  | **7.72 ns/pt**     | **1.53×** |
| 2D rfft cryo-EM 4096² (ns/pt)    | 6.17         | **5.14**           | 1.20×   |
| 2D rfft cryo-EM 4096² (ms/frame) | 103.6        | **86.3**           | 1.20×   |
| Slowdown vs torch CPU rfft2      | 6.5×         | **5.4×**           | —       |

Landed on `pkorhale/fft-correctness-fixes`, tip `b3668dd588c`.
Correctness: `test_fft_matches_torch[N=4096,fp32,tol=1e-3]` PASSED.
Escape hatch: `TT_FFT_USE_R2=1` reverts for A/B.

## Answers to the three questions I asked you

**Q1 (textbook r4 w/ runtime swizzle, save 1 cmul/bfly, ~25% SFPU):
NO, don't bother.**  Sub-tile SFPU recon (notes/11) proved compute
isn't the bottleneck.  I prototyped `VectorMode::R` to double per-op
SFPU throughput and got **0% end-to-end speedup** — reader DMA saturates
the pipeline, compute idles waiting.  Saving an SFPU cmul would save
nothing we can measure.

**Q2 (8-tile batching for N=8192):** deferred, haven't built it yet.
The current r4 kernel is `NUM_TILES=4` only.  Would only help if
we extend r4 beyond N=4096.

**Q3 (is this worth the ROI?):**  Yes, in retrospect.  Final cost was
~3 days of WH iteration (vs my 2-3 hour original estimate 😬).  The
1.53× per-call is a solid win that cascades through any 2D composition.
The sub-tile recon that looked like a detour turned out to be what
unlocked the "it's the reader, not the SFPU" insight — without that,
I'd have kept chasing SFPU micro-opts (option Q3-b) and gotten nowhere.

## Why the shipped mechanism isn't what the plan said

Original plan (notes/09): *radix-4 halves stage count ⇒ halves DMA +
sync overhead ⇒ ~1.3× speedup.*

What actually shipped: **4-tile batched r4** reader that packs all
4 tiles of a row into X0..X3 CBs in one scatter DMA burst, compute
processes 1024 element-butterflies per call at 100% SFPU util, reader
gathers back.

| Metric                  | r2 (shipped)       | r4 (shipped)              | Ratio |
|-------------------------|--------------------|---------------------------|-------|
| In-tile stages          | 10                 | 5                         | 0.50× |
| In-tile compute calls   | 40 (10 × 4 tiles)  | 5 (4-tile batched)        | 0.125× |
| SFPU util per call      | 50% (EVEN/ODD)     | 100% (X0..X3 full)        | 2.0× |
| Scatter+gather DMA ops  | ~4100 + 2 scalar   | ~2720 + 1 scalar          | 0.67× |
| **Observed per-SPL**    | —                  | —                         | **1.53×** |

The win is **reader DMA call count**, not SFPU throughput or stage
count per se.  Your "lanes that exist, not a 1024-wide tile" hint is
what pushed me toward profiling the pipeline shape rather than
counting SFPU ops — that reframing is the one lesson I most want
to keep for Phase 3+.

## Scope limits of what's shipped

- **N=4096 only**: `spl_r4_reader.cpp` has `static_assert(N == 4096u)`
  and `static_assert(NUM_TILES == 4u)`.
- **Even log2 only**: no r2 cleanup stage implemented (N=2048, N=8192
  need it since LOG2_N is odd).
- **Only hits complex FFT**: the rfft op (used for rfft2d row pass)
  has its own factory + compute kernel (`spl_rfft_compute.cpp`); r4
  doesn't apply there yet.  That's why the 1.53× per complex FFT
  attenuates to 1.20× at the rfft2d level — only the column pass
  (complex FFT) benefits; the row pass (rfft) is still r2.
- **Twiddle rebuild on cache miss**: r4 twiddles not routed through
  the shared plan cache (bypassed via `op_owned_tensors`).  Each
  program-cache miss re-generates 6 × 4KB = 24KB of trig.  One-time
  per N, amortised.

## What next (where I want your input)

**Q4**: For another ~1 day of kernel work, I can push cryo-EM further.
The highest-ROI options are:

| Option                                | Expected cryo-EM | Scope |
|---------------------------------------|------------------|-------|
| (a) R4-ify `spl_rfft_compute.cpp` so the ROW pass of rfft2d also benefits (+ `spl_reader_rfft_r4.cpp`) | 5.14 → **~4.0 ns/pt** | Just cryo-EM 4096² |
| (b) Extend r4 to N=8192 (r2 cleanup + NUM_TILES=8 reader) | no change on 4096² | Opens N=8192 workloads |
| (c) Profile first with DPRINT timers — know where the remaining ms live before chasing another kernel | — | Low cost, informs (a) / (b) |
| (d) Call Phase 2e done, write up for the paper, move to K3 detector sizes (5760, 4092) which need Bluestein / mixed-radix | — | Broadens scope beyond pow-2 |

My lean is **(c) then (a)** — (a) is where the next cryo-EM win lives,
but I don't want to commit another day without confirming the
bottleneck is actually in the row pass compute kernel vs somewhere
else (transpose_rm?  reshape overhead?  SPL cross-tile stage?).

**Specific asks:**
1. Sanity-check Q1 answer — am I right that sub-tile SFPU is dead until
   something changes in the reader?
2. Preference between (a) and (b) for the next day of work?
3. Any obvious thing I'm missing in the per-SPL(N=4096) 1.53× that
   suggests there's more to extract from the r4 kernel itself before
   moving on?

Branch: `pkorhale/fft-correctness-fixes` (tip `b3668dd588c`).  All
measurements reproducible with:
```
pytest tests/ttnn/unit_tests/operations/experimental/fft/test_rfft2d_prototype.py::test_rfft2d_perf_cryoem -s
```
