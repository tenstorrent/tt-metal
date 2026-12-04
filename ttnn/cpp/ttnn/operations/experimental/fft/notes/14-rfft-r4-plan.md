# Phase 2f — r4 for the rfft row pass (plan)

Status: **Phase 2f-A IMPLEMENTED (scaffolded)** — compute + reader +
factory + dispatch gate all wired; awaiting WH build + correctness
validation.  Phases 2f-B through 2f-F still PLAN (blocked on CB budget
decision — see appendix).

## Phase 2f-A decision: COMMIT to rfft-r4 refactor (2026-12-05 ~02:15 IST)

**Measurement** (`test_fft_perf_n2048_r4_vs_r2`, WH, B=16, N=2048, fp32):

| path                                | time     | ns/pt  | rel_err  |
|-------------------------------------|----------|--------|----------|
| r2 SPL (shipped)                    | 0.709 ms | 21.63  | 1.67e-07 |
| r4 SPL + HAS_R2_CLEANUP (2f-A)      | 0.566 ms | 17.28  | 1.67e-07 |
| **r4 win**                          | **1.25×** | | bit-identical accuracy |

Verdict: **r4 at NUM_TILES=2 is 1.25× faster than r2 at the same workload**,
and accuracy is literally identical (both 1.67e-7).  The DMA-reduction
benefit wins against the 50% SFPU-util cost.  The CB budget battle for
the rfft-r4 refactor is justified.

**Projected cryo-EM end-to-end impact** (applying measured 1.25× to the
row_rfft stage, PASS A dominated):

| stage        | current | after rfft-r4 | notes |
|--------------|---------|---------------|-------|
| row_rfft     | 48.6 ms | ~40 ms        | measured 1.25× on inner butterfly |
| col_fft      | 30.8 ms | 30.8 ms       | already r4 (Phase 2e) |
| corner-turn  | 7.4 ms  | 7.4 ms        | separate item (notes/13 #4) |
| other        | 0.4 ms  | 0.4 ms        | |
| **total**    | **~87 ms** | **~79 ms** | **1.10× end-to-end** |

Combined with killing corner-turn (notes/13 item 4): ~72 ms → 1.21×
end-to-end total.  Beyond that we need a fundamentally different lever
(bf16, 2D blocked FFT, chipset change).

Decision: proceed with Phase 2f-B+ (rfft-r4 kernel refactor) when fresh.

## Phase 2f-A landed (2026-12-05 ~01:40 IST)

Scope: extend the r4 kernels to handle **odd LOG2_N** (needed for the
rfft inner N=2048).  Narrow canary: N=2048 complex FFT behind
`TT_FFT_R4_N2048=1` so we can prove the HAS_R2_CLEANUP branch before
applying it to the rfft kernel.

Files touched:

- `kernels/compute/spl_r4_compute.cpp` — removed N=4096 / NUM_TILES=4
  static_asserts, added `if constexpr (HAS_R2_CLEANUP)` r2 butterfly
  branch at end of per-row loop (reuses X0/X1 as even/odd, W_HALF as
  r2 twiddle, Y_OUT slots 0,1 — zero new CBs).
- `kernels/dataflow/spl_r4_reader.cpp` — removed N/NUM_TILES asserts,
  added r2 cleanup scatter/gather after the r4 loops (loads r2 twiddle
  from `tensor::r2_tw_r/i` into W_HALF CB, full-tile scatter of the
  cross-tile pair into X0/X1, gathers 2 Y_OUT slots).
- `device/spl_r4_program_spec.hpp` — `R2_TW_R_T` / `R2_TW_I_T` tensor
  params already declared; no change needed.
- `device/single_pass_large_r4_factory.cpp` — relaxed `N == 4096u` to
  `N ∈ {2048, 4096}`; generates r2 cleanup twiddle for N=2048 (uses
  `radix4_twiddles(N).r2_cleanup_r/i`, already computed) + binds dummy
  zero tile for N=4096 so ProgramSpec shape is stable.
- `device/fft_device_operation.cpp` — dispatch gate: N=2048 routes to
  SinglePassLargeR4Factory iff `TT_FFT_R4_N2048=1`.

Regression safety for N=4096:
- Compute: `if constexpr (HAS_R2_CLEANUP)` evaluates false at
  compile-time → cleanup loop body is dead code.  r4 butterfly logic
  unchanged.
- Reader: same HAS_R2_CLEANUP guard → cleanup block dead code.  Main
  r4 loops unchanged.
- Factory: binds dummy tensor for r2 cleanup slot → never read.
- Dispatch: N=4096 still goes to r4 by default; N=2048 still goes to
  r2 unless env var set.

### Validation plan for Phase 2f-A

On WH (not Mac):
```bash
./build_metal.sh --build-type Release --enable-ccache  # or incremental
# Regression gate: existing N=4096 cryo-EM perf must still show ~86 ms
pytest tests/ttnn/.../test_rfft2d_prototype.py::test_rfft2d_cryoem -v
# Canary for new path:
TT_FFT_R4_N2048=1 pytest tests/ttnn/.../test_fft.py -k "2048" -v
```

Expected:
- N=4096: no change in behaviour, no perf regression.
- N=2048 canary: correctness PASSES (rel_err < 2e-5 fp32).  Perf:
  roughly on par with r2 at best — NUM_TILES=2 runs SFPU at 50% util.
  Perf parity is NOT the goal; proving the r2-cleanup code path IS.

Once 2f-A validates, the r2-cleanup pattern is ready to be applied to
`spl_rfft_compute.cpp`'s PASS A (where 1024-pt rows with NUM_TILES=2
inside the rfft kernel will benefit similarly from the r4 + cleanup
combo).

---

## Phase 2f-B+ status: PLAN (blocked)

Phases 2f-B through 2f-F below remain planning only — blocked on the
CB budget decision documented in the appendix at the end of this file.

## Context

Profiling `rfft2d_proto` at cryo-EM 4096² (notes/13 follow-up data):

| Step          | ms   | % of total |
|---------------|------|------------|
| row_rfft      | 48.6 | 55.7%  ← **TARGET** |
| col_fft       | 30.8 | 35.3%  (already r4) |
| corner-turn   | 7.4  | 8.5% |
| other         | 0.4  | 0.5% |
| **TOTAL**     | 87.3 | 100% |

The rfft row pass is the single biggest contributor to cryo-EM time
and is the only remaining stage still on radix-2.  Mentor's item 4
(fused 2D op / drop corner-turn) ceiling is 1.09×; this is 1.25×.

## Problem scope

The rfft op dispatches through `single_pass_large_rfft_factory`, which
has its own compute kernel `spl_rfft_compute.cpp`.  That kernel has
two phases:

- **PASS A**: butterfly loop at `N_inner = N_logical/2 = 2048`, 
             `NUM_TILES_inner = 2`.  Copied verbatim from spl_compute.cpp
             (radix-2 Stockham).  **This is what we want to r4-ify.**
- **PASS B**: SFPU unscramble suffix (Phase 2c kernel, specific to rfft).
             Stays untouched.

Two complications the complex-FFT r4 didn't have:

1. **Odd LOG2_N**: log2(2048) = 11 is odd.  Need one r2 cleanup stage
   after the 5 r4 stages.  The HAS_R2_CLEANUP branch currently
   static_asserts OUT in `spl_r4_compute.cpp`.
2. **NUM_TILES=2 not 4**: the 4-tile batched scatter from the complex-FFT
   r4 doesn't apply. 2-tile batched gives 50% SFPU util per call but
   still halves the reader DMA stage count.

## Projected gain

Per-row DMA call count (hand-counted from reader loop structure):

| Reader         | Stages | Per-stage DMA ops  | Total (approx) |
|----------------|--------|--------------------|----------------|
| r2 at N=2048, NUM_TILES=2 (current) | 11 | ~400 scatter+gather + 2 scalar | ~4500 |
| r4 at N=2048, NUM_TILES=2 (new)     | 5 + 1 r2 cleanup | ~270 | ~1700 |

~2.6× reduction in DMA call count → row_rfft projected: **48.6 → ~22 ms (2.2×)**
This is MORE optimistic than I initially said; the exact number depends
on whether the compute-side overhead becomes visible at this stage.

End-to-end projection:

| | Current | After Phase 2f | Speedup |
|---|---|---|---|
| row_rfft | 48.6 ms | ~22–33 ms | 1.5–2.2× |
| rfft2d_proto total | 86.3 ms | **~60–71 ms** | **1.2–1.4× end-to-end** |
| ns/pt | 5.14 | **~3.6–4.2** | — |

## Six-phase implementation plan

Each phase is independently compilable + testable.

### Phase 2f-A — HAS_R2_CLEANUP in `spl_r4_compute.cpp`

- Remove the `static_assert(!HAS_R2_CLEANUP)` 
- Add one extra butterfly iteration at the end (r2 cross-tile butterfly
  across the first/last tiles, stride N/2)
- Add the matching reader support in `spl_r4_reader.cpp` (full-tile r2
  butterfly scatter on the cleanup stage)
- **TEST**: existing N=4096 test should still pass (LOG2_N even, cleanup
  branch skipped).  N=8192 complex FFT can now be tested too if we
  temporarily relax the N static_assert.  Correctness only; we'd gate
  the dispatch to not actually ship this until benchmarked.

**Est**: 3–4 hrs.
**Deliverable**: r4 kernels work at odd LOG2_N too.

### Phase 2f-B — Generalize `spl_r4_reader.cpp` for NUM_TILES=2

- Remove `static_assert(NUM_TILES == 4u)`
- The 4-tile batched scatter loop uses `t * 256 * 4` offsets — for
  NUM_TILES=2 this fills only the first 512 elements of each X CB,
  leaving 512 of garbage.  Compute processes all 1024 lanes; reader
  only gathers back valid 512.  Simplest adaptation.
- **TEST**: at N=4096, NUM_TILES=4 unchanged → existing tests pass.
  N=2048, NUM_TILES=2 case can be tested via a temporary dispatch gate
  that routes N=2048 complex FFT through r4 (not shipping, just
  validation).

**Est**: 3–4 hrs.
**Deliverable**: r4 works at NUM_TILES=2 with 50% SFPU util per call.

### Phase 2f-C — `spl_rfft_r4_compute.cpp`: PASS A (r4) + PASS B (existing unscramble)

- Copy `spl_rfft_compute.cpp` to `spl_rfft_r4_compute.cpp`
- Replace PASS A (r2 butterfly loop) with r4 butterfly loop from
  `spl_r4_compute.cpp`
- Keep PASS B (SFPU unscramble) identical — reuses dfb::z_k_r etc.
- The CB layout changes significantly (r4 uses X0..X3, W_HALF/W_Q/W_NJ
  vs r2's EVEN/ODD/TWIDDLE) — need a merged program spec that supports
  both PASS A's r4 CBs and PASS B's unscramble CBs.

**Est**: 4–6 hrs.
**Risk**: CB budget (r4 complex used 31/32; adding PASS B's CBs may
overflow).  Mitigation: reuse PASS A's X0/X1 CBs for PASS B scratch
after butterfly loop completes.

**Deliverable**: compute kernel that does the rfft work using r4 butterflies.

### Phase 2f-D — `spl_rfft_r4_reader.cpp` or shared r4 reader

Two options:

(a) **New dedicated reader** copied from `spl_reader_rfft.cpp` with the
    butterfly-loop portion swapped for r4's scatter/gather pattern.
    Keeps the staging→pack→bit-reversal preamble unchanged.
(b) **Extend `spl_r4_reader.cpp`** to support a "pack real row from
    staging" preamble gated on a CTA flag.

Lean (a) — less coupling.

**Est**: 4–5 hrs.
**Deliverable**: reader that scatters r4-style but loads a real row.

### Phase 2f-E — `single_pass_large_rfft_r4_factory.cpp` + dispatch gate

- Copy `single_pass_large_rfft_factory.cpp`, rename
- Twiddle generation: reuse `radix4_twiddles(N_inner)` from
  stockham_host.hpp (same mechanism the complex-FFT r4 factory uses)
- Add gate in `rfft_device_operation.cpp` (or wherever rfft dispatches):
  `if (N_logical == 4096) → SinglePassLargeRfftR4Factory{}`
- Env var escape: `TT_FFT_USE_RFFT_R2=1` to force the old path for A/B
- Use `op_owned_tensors` mechanism (same as complex-FFT r4 factory) to
  park the r4 twiddles

**Est**: 3 hrs.
**Deliverable**: `ttnn.experimental.rfft` at N=4096 uses r4 internally.

### Phase 2f-F — WH build + correctness + perf

- Build: 1 incremental cycle.  Remember `./build_metal.sh` not just
  `cmake --build --target ttnn` (we got burned by this in Phase 2e; see
  notes/12).
- Correctness: `test_rfft_matches_torch` at N=4096.  Expect rel_err
  within 2× of current (SFPU unscramble unchanged, butterfly accumulation
  order changes slightly but still fp32-accurate).
- Perf: `test_rfft2d_perf_cryoem`.  Target: 60–71 ms total,
  row_rfft 22–33 ms.  Also re-run the profiling test to verify
  the per-step breakdown.

**Est**: 2–4 hrs including debug loop.

## Total scope

~19–26 hrs = **~2.5–3.5 days** of focused work.

## REVISION after re-reading the specs (Dec 5 ~01:30 IST)

**CB budget problem discovered**:
- r4 uses 30 CBs (14 structural + 10 scratch + 4 twiddle + 2 Y_OUT)
- rfft PASS B needs 11 CBs that CANNOT reuse r4's because of endpoint-type
  mismatches:
    - Z_K/MK R/I: writer-produced, compute-consumed (r4's X0..X3 are
      reader-produced — can't repurpose mid-program)
    - UNSCR_K/MK R/I: compute-produced, writer-consumed
    - OUTER_TW R/I: reader-produced lifetime-persistent, compute-consumed
    - CONST_HALF: reader-produced lifetime-persistent, compute-consumed
- Compute-local scratch (INT_A/D R/I) CAN reuse r4's TW/TMP scratch (both
  compute self-loops, both empty after butterfly loop finishes) — saves 4 CBs.
- **Total after reuse: ~42 CBs. WH limit: 32. Overflow: ~10.**

This kills the naive "copy both kernels, stitch into one" approach.
Options to explore tomorrow:

| Option | Pros | Cons |
|---|---|---|
| (a) Refactor r4 to use fewer CBs (fuse A1/B1/C1/D1 scratch, maybe eliminate TW/TMP by keeping values in tile_regs DST between ops) | In-place solution, keeps one kernel | High-risk kernel rewrite; r4 SFPU pipeline would need re-thinking |
| (b) Two-program chain: program 1 = r4 butterfly loop, program 2 = unscramble + DMA out | Clean separation, each kernel fits | Loses in-L1 benefit between passes — the whole STATE row has to round-trip L1→DRAM→L1 between programs → probably eats the r4 win |
| (c) Use PART of r4 — per-tile r4 (not 4-tile batched) — needs only 4 X CBs instead of 8 (X0,X1,X2,X3 each half-used). Saves 4 CBs → total ~38. Still over. | Simpler reader | Still overflows; and 25% SFPU util on top |
| (d) Refactor the rfft PASS B to use FEWER CBs (merge Z_K+Z_MK by alternating slots in one CB; merge UNSCR_K+UNSCR_MK similarly). Could save 4 CBs → total 38. | Isolated change | Writer re-pack logic becomes trickier; still overflows |
| (e) Combined (a) + (d): both r4 and PASS B get CB-trimmed. Target: fit in 32. | Best-case workable | Both kernels need major refactor |

**Decision deferred to tomorrow after a night's sleep.**

## Minimum-viable progress tonight: Phase 2f-A only

Skip the full rfft-r4 push until tomorrow.  Tonight's work is just
**Phase 2f-A** — add HAS_R2_CLEANUP branch to the EXISTING r4 kernels so
they work at odd LOG2_N (N=2048, N=8192).  This is a required prerequisite
regardless of which CB-budget strategy we pick tomorrow.

Scope:
1. `spl_r4_compute.cpp`: remove `static_assert(LOG2_N == 12u)` and
   `static_assert(!HAS_R2_CLEANUP)`.  Add one r2 butterfly code path that
   runs NUM_TILES/2 iterations after the r4 loop (when HAS_R2_CLEANUP).
2. `spl_r4_reader.cpp`: remove N and NUM_TILES asserts.  Add r2 cleanup
   scatter/gather after the r4 loops.
3. `spl_r4_program_spec.hpp`: wire the already-declared `R2_TW_R_T` /
   `R2_TW_I_T` tensor params into reader_bindings if needed.
4. `single_pass_large_r4_factory.cpp`: generate r2 cleanup twiddle when
   LOG2_N is odd; build as another `op_owned_tensor`.
5. `fft_device_operation.cpp`: allow N=8192 to dispatch to r4 (behind
   the TT_FFT_USE_R4 env var or similar opt-in, since we want to A/B
   this before flipping default).

Testable by: temporarily dispatching N=8192 complex FFT through r4 with
`TT_FFT_USE_R4=1` and running `test_fft_matches_torch[N=8192]` for
correctness.

## Risks + mitigations

| Risk | Mitigation |
|---|---|
| CB budget overflow (PASS A r4 + PASS B unscramble together) | Reuse PASS A's X0..X3 CBs as scratch for PASS B after butterfly loop |
| r2 cleanup correctness tricky | First validate on N=8192 complex FFT where we can diff against existing r2; only then layer on top of rfft |
| 50% SFPU util might not translate to full 2× reader DMA win | Profile the first working version — if row_rfft doesn't drop at least 1.3×, re-evaluate before completing Phase 2f-E |
| 2-tile batched r4 scatter has off-by-one in the empty-half slots | Keep X CBs size at 1024 (standard tile) but only gather first 512; add assertion |

## Testability checkpoints

- After **2f-A**: `test_fft_matches_torch -k 4096` (regression gate, no behavior change)
- After **2f-B**: temporary test routing N=2048 complex FFT through r4
                 (toss-away validation, not shipped)
- After **2f-C**: compile-only; r4-rfft compute kernel exists
- After **2f-D**: compile-only; r4-rfft reader exists
- After **2f-E**: `test_rfft_matches_torch -k 4096` + `test_rfft2d_perf_cryoem`
                 (real deliverable gate)
- After **2f-F**: perf number logged, commit sequence pushed, mentor update drafted

## Branch + commit strategy

Branch: continue on `pkorhale/fft-correctness-fixes` (no need to fork).
Commits:
- One per sub-phase (A, B, C, D, E) — so if F uncovers a bug in C we
  can bisect
- Final F commit: "Phase 2f LANDED — rfft r4 + measured numbers"

Design docs:
- Append measured numbers section to this file (notes/14) after F
- Add notes/15-phase2f-landed.md as the shipped summary (same template
  as notes/12)
