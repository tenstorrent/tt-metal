# Verification Report: gen_avg_pool2d

Board: Blackhole p150, 110-core compute grid. Golden runs: `eval/eval_test_runner.sh eval/golden_tests/gen_avg_pool2d/`,
before and after the review fixes, with identical results. `verifier_report.json` is committed next to this file.

## Code Review

### Fixed
- **DRY: CB capacities had two sources (blocking-model fidelity).** `_r1_footprint` / `_r2_footprint` (the L1
  budget solve) and the CB descriptors in `create_program_descriptor` each restated every CB size expression, so
  the budget check and the allocation could drift whenever a refinement turned a knob. Now one function per regime
  (`_r1_cb_plan` / `_r2_cb_plan`) produces `(cb, total, page, format)` rows. The footprint is the sum of those rows, and the
  CB descriptors are built from the same rows. The derived R1 extents (`R`, `W_span`, `L`, ring row bytes) have one
  definition, `_r1_block_dims()`, which both the plan and the kernel CT args use. `_solve_r2`'s per-chunk byte cost is
  derived from the plan instead of being restated. `cb_gacc`'s literal `2·C_t` is now the named knob `GACC_DEPTH`.
  Behaviour is unchanged: golden timings and results match before and after.
- **L1 ledger currency** (`l1_ledger.md`): removed the `+64 B` ring slack, which the code never allocates (the CB allocator
  already aligns bases to 64 B). The TILE-output CBs (`cb_z`, `cb_tile_stream`, `cb_out_tiles`, and R2's TILE-output CBs) are now marked as
  planned for Refinement 1 and not allocated in Phase 0. Added `GACC_DEPTH`, the single-source note, and the measured L1 peaks.

### Reviewed, no change needed
- **Registry conformance**: the six `INPUT_TAGGERS` all take `(inputs, axes)`. Every gated axis is in `SUPPORTED`,
  `EXCLUSIONS = []`, and `validate()` checks SUPPORTED and then EXCLUSIONS, raising `UnsupportedAxisValue` / `ExcludedCell`.
  All three entry points call `validate()` before any device work. The op file does **not** declare `INVALID`.
- **Design conformance**: algorithm (R1 separable stick-sum with rotating accumulators; R2 group-sum, collapse, scale),
  RISC ownership, and the work split (`split_work_to_cores(row_wise=True)` over the full grid, grid-fill-then-coarsen
  for R1) all match `op_design.md`. Block knobs (`C_t`, `block_wo`, `max_run_rows`, `chunk`, the depth constants) are host
  parameters passed as CT args, with no inlined block counts in kernels. No CB scales unconditionally with an op dimension:
  `cb_h_acc` scales with `n_open ≤ min(ceil(kH/sH), max_run_rows)`, which is bounded by the L1 solve and exercised by the capped-run test.
- **Expression**: the reader batches every stick read of an input row under one trid and one barrier, with the next row
  prefetched (`ring_rows=2`). The writer issues a whole output row and then one barrier. R2 does one barrier per chunk. The W-sum's
  pairwise streaming (`cb_wslabs`, 2 tiles) is the planned live set for the dependent `kw` axis, not a collapsed knob.
- **Helper usage**: compute uses `reduce` (AccumulateViaAdd + Skip/Collapse, `Accumulate` across chunks), `eltwise_chain`
  (CopyTile / BinaryFpu / DestReuseBinary / MulUnary / PackTile), `tilize`, and `untilize`. Dataflow uses
  `dataflow_kernel_lib::zero_tile` and `fill_l1_range`. Raw NoC calls are only used for the phase-permuted ring placement, which
  no helper expresses (op_design "Helpers considered and rejected"). I confirmed the R2 TILE `post_reduce_op = 1/D` passed on
  every chunk runs only on `Accumulate.last` (`reduce_helpers_compute.hpp:434-439`), so it is correct.
- **Correctness hygiene**: `TensorAccessor` throughout, `void kernel_main()`, and `api/dataflow/dataflow_api.h`
  includes. CB push/wait counts are balanced per regime, and the ring-end landing rules are documented in the ledger implementation notes.
- **Prompt rules (MUST)**: no OOM on the 2×1024×1024×32 input (bounded L1, streaming) ✓. TILE input is untilized on
  device ✓. Unaligned C is handled natively ✓. `compute_kernel_config` is passed through unchanged ✓ (the regression fidelity rows
  pass). The global/adaptive-same-kernel, block-float pack-once and sharded-in-place rules are not armed yet because those axes
  are not in SUPPORTED; they are re-stated in Refinements 1, 2 and 4.

### Findings carried into refinements (not fixable without the refinement's own work)
- **Pad-lane hygiene** (→ Refinement 1): with `C % 32 ≠ 0`, the pad-channel lanes of the last channel block may hold stale
  L1. This happens in the R1 ring (written by an earlier wider channel block on the same core) and in R2 `cb_groups`, which is never zeroed
  even though op_design specifies "zeroed once". Stale bytes also sit beyond `eff·S_in` in the last W-slab chunk. All of this is lane-local
  (position-wise adds), and the RM writer writes only valid bytes, so Phase 0 output is correct. Block-float TILE output, however,
  shares one exponent across 16 lanes, so these lanes must be zeroed before tilize.
- **Occupancy on R2** (→ Refinement 5): `(n, c_blk)` units cap 001 at 64 of 110 cores with `C_t = 1` (64 B stick reads).
  op_design defers R2_split for this reason.

### Minor (no action)
- CB indices and the 2048 B flat-tile constant are written in both the host and the kernel header. They are physical constants, not
  block factors, and passing them as CT args would add noise.

## Registry Conformance
- Confirmed: INPUT_TAGGERS, SUPPORTED, EXCLUSIONS and validate() are present and correctly wired. No `INVALID` symbol is in the op file.
- No XPASS evidence, so SUPPORTED needed no auto-fix (`xpass_drift = 0`).
- **INVALID audit** (`feature_spec.py`): all 11 entries are well-formed.
  - The canonical `{dtype: bf8_b, layout: RM}` entry is present.
  - The output block-float × output-RM entries are single-tensor.
  - Sharded × DRAM is single-tensor.
  - The global / adaptive entry × output form entries are canonicalizations of a fixed-output entry point.
  - No cross-tensor couplings, and no entry encodes "not built yet".
  - One gap, for completeness only: `{"entry": "avg_pool2d", "input_form": "hwc"}` (and the same for adaptive) is not listed, though
    the prompt defines `hwc` for the global entry only. No golden cell exercises it (INPUTS is empty), so it has no effect today.
    If wanted, update via `/golden-tests`.

## L1 Ledger Audit
- **Ledger currency**: after the fixes above, every allocated CB has a row and each row's size expression matches `_r1_cb_plan` /
  `_r2_cb_plan`. Planned-only rows are marked as such.
- **Capacity vs live set**:
  - *Over*: none unexplained. Every slack is named: double buffers, the rotate slot in `cb_h_acc`, Accumulate's reload slack in
    `cb_gacc`, the parity rule for `cb_wslabs`, and the lookahead in `cb_in_sticks`.
  - *Under*: buffers that span `wo` / `c` / `kh` scale with `R` / `C_t` / `n_open`.
  - R2 `cb_out_sticks` holds a full untilized tile-row of which one stick is valid. That is inherent to `untilize<C_t>` and recorded.
- **Page format vs DEST width**: DEST-width pages (`cb_y_rows`, `cb_h_acc`, `cb_gacc`, `cb_gtiles`) follow `fp32_dest_acc_en`. The bf16 pages
  are dataflow payloads that never traversed DEST (ring, `cb_wslabs`, `cb_groups`, `cb_in_sticks`, `cb_wscale`) or the RM output ABI
  (`cb_out_sticks`). There is no Float32 page under 16-bit DEST and no 16-bit page carrying an fp32 accumulation.
- **Disjoint lifetimes**: `cb_out_sticks` / `cb_z` and `cb_groups` / `cb_in_tiles` are compile-time exclusive. R2's sum and
  collapsed-row roles share `cb_gacc`. Every other pair is stated as concurrent with a reason.
- **Bounds / closed form**: `F_R1`, `F_R2` are closed-form in symbols that all appear in the symbol table with predicates.
- **Block-size defaults**: R1 takes the coarsest block (`C_blk = C`, `block_wo = Wo`, uncapped runs), then refines only to fill
  the grid (threshold 1.125). R2 takes the coarsest chunk that fits half the budget. Departures are driven by the fill rule, not by the
  budget. Measured peaks: 010 386 KB, 001 362 KB (includes the L1-interleaved input), everything else ≤ 190 KB, against
  `L1_CB_BUDGET` = 768 KiB.
- **Per-core footprint**: `F_R1` is affine in `block_wo` (ring), linear in `R = ceil(block_wo·C_t/32)` (Y rows, accumulators,
  out sticks, wscale), linear in `n_open` (accumulators), and linear in `C_t` (TILE-input buffers). `F_R2` is linear in `chunk·C_t`
  (the input chunk) plus `C_t` terms.
- **Data-movement budget**: present and consistent with the implemented splits. Input crosses DRAM once (plus halo at
  run / wo-block boundaries) and output once. The cheapest-traffic split is implemented. R2_split is the same traffic, deferred
  for occupancy, and is now Refinement 5.

## Precision Baseline

`tests/ttnn/unit_tests/operations/gen_avg_pool2d/test_gen_avg_pool2d_precision_baseline.py` (bf16 in/out, RM, DRAM).
Relative RMS = RMS error / std(reference). Ratio = got / true over |ref| > 1e-3.

| Shape (NHWC) / window | DEST | PCC | Max Abs Err | Mean Abs Err | Relative RMS | Ratio median [p5, p95] |
|---|---|---|---|---|---|---|
| (1,8,8,32) 2×2 s2 | bf16 (default) | 0.999998 | 6.84e-3 | 1.08e-3 | 2.94e-3 | 1.0013 [0.9959, 1.0073] |
| (1,64,64,64) 3×3 s2 p1 ceil | bf16 (default) | 0.999992 | 9.87e-3 | 9.82e-4 | 4.41e-3 | 1.0018 [0.9917, 1.0113] |
| (2,47,47,290) 9×9 s2 p1 excl | fp32 (default) | 0.999998 | 1.94e-3 | 1.62e-4 | 2.15e-3 | 1.0010 [0.9970, 1.0048] |
| (1,48,48,320) 36×36 s2 p1 excl | fp32 (default) | 0.999998 | 4.40e-4 | 4.47e-5 | 2.23e-3 | 1.0002 [0.9950, 1.0048] |
| (1,32,64,2048) global (R2) | fp32 (default) | 0.999999 | 1.88e-4 | 2.65e-5 | 1.72e-3 | 0.9996 [0.9968, 1.0026] |
| (1,64,64,64) 3×3 s1 p1 | bf16 (forced) | 0.999995 | 9.77e-3 | 7.55e-4 | 3.25e-3 | 0.9992 [0.9895, 1.0080] |

Golden ULP (bf16, p99 from `test_results.json`): 2–9 for most cells. The highest are 16 on 010 (3×3, 16-bit DEST) and 15 on the
16-bit-DEST regression / fidelity rows. Fidelity has no effect on accuracy, by design: LoFi, HiFi2, HiFi3 and HiFi4 all give PCC 0.999999,
because every add is `add_tiles` and every scale is SFPU `mul_unary`.

**Assessment**: output-rounding-limited. Every ratio distribution is centred on 1.0 with a spread of about ±1 bf16 ulp, so there is no scale or structural
signature. 16-bit DEST windows of up to 9 elements stay inside the bf16 band, and the default turns fp32 DEST on above 32 elements.
**Recommended tolerances**: bf16 defaults hold (PCC ≥ 0.999; relative RMS ≤ 0.02 has 4× headroom over the worst measured 4.4e-3).
For bf8_b / bf4_b (Refinement 1), use `helpers.TOLERANCES` as is.

## Verifier CLI Summary
- supported_pass: 21 (8 golden cases: 001, 009, 010, 012, 013, 014, 016, 017; 8 regression rows; 5 fidelity rows)
- xfail_expected: 41 (13 golden cases + 28 regression rows; every one maps to Refinement 1, 2 or 4)
- invalid_skipped: 0
- supported_fail: 0
- xpass_drift: 0
- xfail_wrong_mode: 4 — **harness gap, not the op.** These `test_regression.py` rows call `ttnn.Op2DDRAMSliceHeight` /
  `ttnn.Op2DDRAMSliceWidth` / `ttnn.Op2DSliceConfig` to build `dram_slice_config`, and those types do not exist in this
  checkout (`AttributeError` before the op is invoked). The op accepts `dram_slice_config` and ignores it, as specified, so
  the rows would run if the harness could construct the argument. This needs a harness/feature-owner fix and cannot be done from the op file.
- no_axes_found: 3 — **harness gap.** `test_float32_input_refused[avg|global|adaptive]` fails under the eval runner's L1
  profiler with `peak_total=0`, because the op correctly refuses before allocating anything. All three pass under
  `scripts/run_safe_pytest.sh`, verified this session.

Acceptance: `tests/ttnn/unit_tests/operations/gen_avg_pool2d/` 62 / 62 pass (dev mode), including the new precision baseline.

## Device time (golden, Phase 0)

| Case | Role / bar | Measured | Status |
|---|---|---|---|
| 001 global 1×32×64×2048 (L1) | PERF FOCUS 4: floor 26.4, target 17.0 µs | 57.2 µs (64 cores) | below floor → Refinement 5 |
| 010 3×3 s2 ceil 2×1024×1024×32 | PERF FOCUS 5: floor 437, target 386 µs | 5082 µs | below floor → Refinement 6 |
| 009 8×8 s8 | latency bar 107.2 µs | 81.0 µs | meets |
| 012 36×36 s2 | latency bar 3158 µs | 544 µs | meets (5.8× faster than tt-metal) |
| 013 C=1 7×7 s2 | latency bar 20.5 µs | 30.7 µs | **misses** → Refinement 6 secondary |
| 014 tiny 7×7 | latency bar 50.2 µs | 9.3 µs | meets |
| 016 C=290 7×7 s2 | latency bar 65.7 µs | 18.4 µs | meets |
| 017 9×9 s2 ceil | latency bar 104.3 µs | 102.7 µs | meets (thin margin) |

## Recommendations
- **Queue** (`op_requirements.md`):
  - R1 TILE output + bf8_b/bf4_b + global/adaptive/hwc. This is the anchor that brings every flagged perf case into SUPPORTED.
  - R2 HEIGHT/BLOCK sharding (cross-core halo, hardest first).
  - R3 perf on 002/005.
  - R4 WIDTH sharding (local, zero-copy).
  - R5 perf on R2_split for 008/001.
  - R6 perf on 010 (reader issue-bound, 64 B sticks).
  - Every `TARGET − SUPPORTED` value is covered by R1, R2 or R4.
- **017 is within 1.5 % of its bar.** Any R1-path change must keep it on the guard set.
- **Harness owner**: provide `ttnn.Op2DSliceConfig` / `Op2DDRAMSlice{Height,Width}` (or stub them in `test_regression.py`)
  and exempt refusal-only tests from the L1-peak assertion. Otherwise 7 cells stay loud regardless of the op.
- **L1**: no shape in the corpus approaches the budget. The widest R1 ring (010, `block_wo = 513`, 64 B slots) is about 130 KB.
  A future 8K-wide RM row with large C would shrink `C_blk`, then `block_wo`, through the solve, so it has no OOM path.
