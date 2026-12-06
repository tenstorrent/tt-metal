# Phase 2f-B+ — unblocked on Blackhole

**Status**: 2f-A LANDED (canary, 1.25× on N=2048 complex FFT).
2f-B through 2f-F previously **BLOCKED on WH CB budget**, now **UNBLOCKED on BH**.

## The blocker (from notes/14)

The combined rfft r4 kernel needs ~42 circular buffers:
- 14 structural r4 CBs (X0..X3, W_HALF, W_Q, W_NJ, TMP, etc.)
- 10 r4 scratch CBs
- 4 r4 twiddle CBs
- 2 Y_OUT CBs
- 11 rfft PASS B CBs that CANNOT reuse r4's (endpoint-type mismatches)

Total after all legal CB reuse: **~42 CBs needed**.

| Arch | CB limit | Status |
|------|---------|--------|
| Wormhole B0 | **32** | overflow by 10 — kernel refactor required |
| **Blackhole** | **64** | **22 CBs of headroom — fits naively** |

## What this means for the roadmap

The 5 options we deferred in notes/14 (a: refactor r4 CBs, b: two-program chain,
c: per-tile r4, d: refactor PASS B CBs, e: combined a+d) — **none are needed
anymore on BH**. We can take the naive "copy both kernels, stitch into one"
approach that was originally rejected.

| Approach | Needed on WH | Needed on BH |
|----------|--------------|--------------|
| Naive stitch (fastest to implement, ~2.5-3 days) | ❌ overflow | ✅ fits |
| Kernel refactor (6-8 weeks hard engineering) | required | not needed |

## Updated 2f-B+ plan (BH-first)

Skip all the WH CB-budget acrobatics. Build the rfft-r4 kernel for BH first,
land it, then back-port to WH via one of options (a)-(e) as a separate
follow-up if WH perf parity is needed.

### Phase 2f-B (BH): generalize r4 reader to NUM_TILES=2
- ~3-4 hrs
- Remove `static_assert(NUM_TILES == 4u)` in `spl_r4_reader.cpp`
- 4-tile batched scatter → 2-tile batched scatter
- Gated behind BH-only dispatch initially

### Phase 2f-C (BH): `spl_rfft_r4_compute.cpp`
- ~4-6 hrs
- Copy `spl_rfft_compute.cpp`, swap PASS A (r2 butterfly) → r4 butterfly
- Keep PASS B (SFPU unscramble) unchanged
- **No CB reuse acrobatics needed on BH** — just allocate both sets

### Phase 2f-D (BH): `spl_rfft_r4_reader.cpp`
- ~4-5 hrs
- Copy `spl_reader_rfft.cpp`, swap butterfly reader logic for r4 scatter
- Keep real-row pack preamble unchanged

### Phase 2f-E (BH): factory + dispatch gate
- ~3 hrs
- `single_pass_large_rfft_r4_factory.cpp` with r4 twiddle generation
- Gate: on BH, N=4096 rfft → r4 factory; on WH, keep r2 factory

### Phase 2f-F (BH): correctness + perf
- ~2-4 hrs incl. debug
- Target: `test_rfft2d_perf_cryoem` at 4096² drops from 61 ms → ~30-40 ms
- Correctness: rel_err within 2× of current (~1e-7)

## Projected impact on BH at 4096² 2-D FFT

| | Current BH | After 2f-B+ on BH |
|---|---|---|
| row_rfft | ~34 ms (BH-scaled from 48 ms WH) | **~15-22 ms** |
| col_fft | ~22 ms (already r4) | ~22 ms |
| corner-turn | ~5 ms | ~5 ms |
| **total** | **~61 ms** | **~45-50 ms** |

That lands Milestone M1 in the Monday status doc: **~25-30 ms** target is
roughly met once Hermitian (M2) is added on top.

## Total scope (BH-only path)

~16-22 hrs = **~2-3 days** focused work on BH box. Much lower than the
original 19-26 hrs estimate because the CB refactor acrobatics are dropped.

## Risk

Only one real risk: the "naive stitch" may still have subtle bugs in
CB double-buffering coordination since 42 CBs is a lot to manage.
Mitigation: land each sub-phase (B, C, D, E) with its own test before
moving on; use the WH version as reference for correctness A/B.

## WH back-port (optional, deferred)

If/when WH perf parity matters, pick ONE of the CB-reduction options
(probably (d) — merge Z_K+Z_MK and UNSCR_K+UNSCR_MK) and restructure
only the rfft PASS B to drop CB count from 11 to ~6. That brings the
total down to ~37, still 5 over WH's 32, but a further pass at option
(a) r4 compute-scratch reuse closes the gap. Follow-up work.

## Immediate next commits

1. **Phase 2f-B (BH)** — generalize reader to NUM_TILES=2
2. **Phase 2f-C (BH)** — stitch rfft_r4 compute kernel
3. **Phase 2f-D (BH)** — stitch rfft_r4 reader
4. **Phase 2f-E (BH)** — factory + BH-gated dispatch
5. **Phase 2f-F (BH)** — measure, commit, update Monday status doc

Branch: continue `pkorhale/fft-correctness-fixes`.
