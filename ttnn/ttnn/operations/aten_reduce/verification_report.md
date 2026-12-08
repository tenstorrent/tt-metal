# Verification Report: aten_reduce (Phase 0)

Board: Blackhole p150b, 11×10 compute grid (P = 110). Date: 2026-12-04.

Phase 0 is float32 `sum` / `mean` over the last dim with `keepdim=True`, tile-aligned x. It is one `generic_op`
dispatch with two built regimes: `row_split` (G = 1) and `w_split_gather` (G ≥ 2; contributors send their partials to
the group root over the NoC with a semaphore, and the root combines them in float32).

## Code Review

### Fixed in this pass

| # | Finding | Fix |
|---|---------|-----|
| 1 | **`cb_output_tiles` was larger than its live set.** It was sized `OUTPUT_BUFFER_DEPTH = 2` on every program, but W-split roots store exactly 1 output tile and contributors store none. The same holds for row splits with one row per core (`56 ≤ T ≤ 110`). That is one dead 4 KiB page per core (L1 audit check 2, *over*). | `_plan_last_dim` now sizes it `min(OUTPUT_BUFFER_DEPTH, max core_rows over storing cores)`. Only the CB size depends on this value; no kernel argument does. So the fix adds no kernel binary and has no perf effect. The knob constant stays the single source. |
| 2 | **The L1 ledger disagreed with the code in three places.** (a) The data-movement budget said the reader generates the scaler; the writer does. (b) The `cb_input_tiles` live set was stated as the full window, with no reason for keeping the full window on short streams. (c) The `cb_output_tiles` capacity and the footprint table predated fix 1. | `l1_ledger.md` rows, symbol table, footprint expression and table updated. See *L1 Ledger Audit* below. |
| 3 | There was no precision baseline. | Added `tests/ttnn/unit_tests/operations/aten_reduce/test_aten_reduce_precision_baseline.py`: 6 shapes covering both regimes, G ∈ {2, 6, 10, 13}, both combine DEST-group paths, and multi-row row-split cores. |

### Reviewed and confirmed (no change needed)

- **Kernel hygiene.** All three kernels use `void kernel_main()`, `api/dataflow/dataflow_api.h` includes, and a
  `TensorAccessor` for every DRAM page. There is no `InterleavedAddrGen`.
- **CB sync: push count equals wait/pop count on every CB.**
  - `cb_input_tiles`: the reader pushes `ceil(L/q)·q`; compute pops `L` through the helper (per tile) and then the
    `pad`.
  - `cb_reduce_scaler`: 1 push (writer) and 1 pop (compute).
  - `cb_partial_tiles`: 1 push. It has one consumer kernel per core: the writer on contributors, compute on the root.
  - `cb_gathered_partials`: the root reader reserves and pushes `gather_tiles`; root compute waits for and pops
    `gather_tiles`.
  - `cb_output_tiles`: compute pushes `core_rows` (row split) or 1 (root); the writer pops `num_out_tiles`, which is
    the same number.
- **Inter-core contract.**
  - Data before signal: two 1 KiB face writes, then `noc_async_write_barrier`, then `Semaphore::up`, then
    `noc_async_atomic_barrier`.
  - Gather slots are disjoint: two partials per compact tile, indexed by `member − 1`.
  - The slot address is valid on the root because every CB is one descriptor over all cores.
  - The single-shot invariant `T·G ≤ P` is enforced by `select_cores_per_row` and pinned by the acceptance test.
- **Helper usage.**
  - Slice: the `compute_kernel_lib::reduce` helper (`ReduceFp32Mode::Accurate`, `ReduceTile`, `WaitAndPopPerTile`)
    folds float32 on the SFPU.
  - Scaler: `prepare_reduce_scaler`. Reader pipeline: the `set_read_trid` / `async_read_barrier_with_trid` helpers.
  - Two raw-LLK spots are documented at the compute kernel head with the helper gap each closes:
    - `zero_right_faces`: the helper's SFPU REDUCE_ROW leaves faces 1/3 holding input, so tile column 16 leaked into
      the output padding.
    - The column-0 combine: the helper re-folds whole tiles one at a time. That was measured at about 2× the
      contributors' time, and the design's "Combine weight" perf lamp names this alternative.
  - Per the scope boundary these are the implementer's choice of mechanism. Their effects are correct (padding is
    zero, the fold order is deterministic, and the combine is faster).
  - `ttnn.Mcast` is correctly *not* used: it is one-to-many, and this is a many-to-one gather (op_design.md "Helpers
    considered and rejected").
- **Design conformance.**
  - Algorithm: SFPU float32 fold, sfpu_reduce collapse, and a float32 1/W post-op multiply.
  - Phases and RISC ownership match.
  - Work split: `select_cores_per_row`, row-major placement, with roots at member 0.
  - The deliberately sub-grid W split (24 / 40 / 26 cores) is the design's own "Grid synchronization" perf lamp, not
    idle silicon left by accident.
  - The deviations (scaler fill on the writer, trid-pipelined reader with block 1 / depth 12, compact column-0 combine)
    are each recorded in `changelog.md` with the measurement behind them. Each one improves an effect.
- **Blocking-model fidelity.**
  - Every knob (`READ_BATCH_TILES`, `INPUT_BUFFER_DEPTH`, `OUTPUT_BUFFER_DEPTH`, `COMBINE_WEIGHT`,
    `MAX_CORES_PER_ROW`, `PARTIALS_PER_GATHER_TILE`) is defined once in Python. Every dependent quantity (CB pages,
    the trid count, the ring modulus, `gather_tiles`, the pad drain) is derived from it and passed as a CT argument.
  - The kernels `static_assert` the two mechanism caps (the transaction-id count, and the compact layout `== 2`)
    rather than restating them.
  - The host-side `_NOC_MAX_TRANSACTION_ID = 15` mirrors a hardware constant, which is `0xF` on both Wormhole and
    Blackhole. It is guarded by the kernel's `static_assert` against `NOC_MAX_TRANSACTION_ID`, so it is a defensive
    mirror, not a second source of a block value.
  - Expression: compute issues one `reduce()` per core over the whole `core_rows × core_w_tiles` block. The reader
    keeps 12 single-tile blocks in flight under distinct transaction ids, so units are not acquired and retired
    serially. `read_batch_tiles = 1` is a measured optimum (a sweep of 8/2, 4/2, 2/2, 2/6, 1/8, 1/12), not a
    collapsed knob.
  - The writer flushes each output tile before popping it. This is not an expression failure: output tiles arrive one
    per folded tile row (1/Wt of the input bytes, at most `ceil(T/P)` per core), so batching them would only delay
    the stores.
- **Prompt rules (`eval/prompts/aten_reduce.txt` `## Rules`).** Every MUST that applies to Phase 0 holds:
  - one program per call;
  - float32 accumulation on the vector unit, with no float32 operand through SrcA/SrcB (`UnpackToDestFp32` on every
    CB that compute unpacks);
  - 1/n in float32;
  - zeros in the output padding, checked by the golden suite and the acceptance test;
  - per-core L1 bounded (nothing scales with `Wt`; the gather is ≤ 32 tiles);
  - each op is a compile-time variant (`REDUCE_OP_*`);
  - the program cache hits on a repeat call (acceptance `test_program_cache_hit`).

  The masking MUSTs (select, never multiply) apply from Refinement 1 on. Soft rule "size the grid to the work": held.
  Advisory: `inv_n_bits` rounds 1/W to float64 and then to float32 (double rounding). It can differ from the
  correctly rounded value by 1 ULP in rare cases, which is far inside the bound. No change.

### Deferred (architectural, filed as refinements)

None of the review items needs architectural rework. The perf headroom against the prompt's cycle gates is queued as
Refinements 3, 6 and 8.

## Registry Conformance

- `INPUT_TAGGERS` (`dim_kind`, `alignment`), both with `(inputs, axes)` signatures and copied verbatim from the prompt.
- `SUPPORTED` covers every axis the kernel gates on: op, dtype, layout, keepdim, dim_kind, alignment.
- `EXCLUSIONS = []`.
- `validate()` runs the 9 contract `ValueError` checks first (never `NotImplementedError`), then `SUPPORTED` per axis
  (`UnsupportedAxisValue`), then `EXCLUSIONS` (`ExcludedCell`). The entry point calls it first.
- The op file does **not** declare `INVALID`.
- No SUPPORTED auto-fixes were needed: `xpass_drift = 0`.

**INVALID audit** (`eval/golden_tests/aten_reduce/feature_spec.py`): all 8 entries are torch's own definitions, so the
universe would have to change for them to become valid:

- mean of int32 / bool (torch raises "could not infer output dtype");
- argmax / argmin of bool;
- max / min over `last_two` / `mixed` (max.dim / min.dim take exactly one dim).

Each entry couples the `op` argument with x's dtype or with x's dims, so each couples a single tensor. There is no
cross-tensor coupling and no "kernel can't yet" entry. The canonical bf8b + ROW_MAJOR entry does not apply: neither
`bfloat8_b` nor `ROW_MAJOR` is in TARGET. The op is not norm-like, so no weight-canonicalization cells apply.
`invalid_skipped = 0` is expected: INPUTS is empty and no hand-pinned LOOSE_CASE lands in an INVALID cell.

## L1 Ledger Audit

- **Ledger currency.** Every declared CB has a row:
  - `cb_input_tiles` (0), `cb_reduce_scaler` (1), `cb_output_tiles` (4) always;
  - `cb_partial_tiles` (2) and `cb_gathered_partials` (3) only when G ≥ 2.

  Every size expression now matches `create_program_descriptor`. Three stale entries were fixed (Code Review #2).
- **Capacity vs live set.**
  - *Over*: `cb_output_tiles`. **Fixed in place** (Code Review #1).
  - `cb_input_tiles` keeps its 12-page window on streams shorter than 12 tiles, and the ledger now records why.
    `INPUT_BUFFER_DEPTH` is a reader CT argument (the transaction-id count and ring modulus). Clamping it per shape
    would mint one reader binary per short stream length, to save at most 44 KiB on shapes whose total is under
    80 KiB.
  - *Under*: `cb_gathered_partials` is the only buffer that spans an axis (`partials`). Its capacity scales with it
    (`ceil((G−1)/2)`), bounded by `G ≤ 64`.
  - No streaming buffer is inflated to span an axis it only walks.
- **Page format vs DEST width.** `fp32_dest_acc_en = True`. Every page compute unpacks is Float32, and so is the
  output. The bf16 scaler page is a dataflow-only payload that the SFPU path never reads; the helper only waits on it.
  No findings.
- **Disjoint lifetimes.** Every row's "Shares with / why not" cell carries a mechanism reason:
  - the gather buffer is live from launch, because contributors can write before the root has streamed;
  - the partial and output CBs on the root have different consumer kernels.

  No findings.
- **Bounds.** `read_batch_tiles ≤ 1`, `INPUT_BUFFER_DEPTH ≤ 15`, `OUTPUT_BUFFER_DEPTH ≤ 2`, `1 ≤ G ≤ 64` with
  `T·G ≤ P`. `core_rows` and `core_w_tiles` appear only in trip counts. The total is in closed form.
- **Data-movement budget.** Present and consistent with the code: x crosses DRAM once, the output once, and 2 KiB of
  NoC traffic per contributor partial (faces 0 and 2). The cheapest-traffic split (`row_split`) is implemented. The W
  split's extra traffic is on-chip only, and it is selected only when `2T ≤ P`, to buy occupancy. The deferred
  regimes each carry a positive reason:
  - `w_split_tree_combine`: G ≤ 13 on every Phase 0 to R2 shape;
  - `multi_row_groups`: unreachable by the selection function;
  - `face_sparse_read`: needs R1's output-row zeroing.
- **Block-size defaults.** Row split takes `ceil(T/P)` rows per core, which is the coarsest block at full occupancy.
  The W split departs from full-grid occupancy on purpose (design perf lamp). The implementer measured
  `COMBINE_WEIGHT` at 0.5 vs 1.0: within noise, so the design value was kept. The reader's departure from the
  design's 8/2 to 1/12 was justified by a measured sweep, not by the budget.
- **Per-core footprint:**

  ```text
  L1(G) = 4096·(INPUT_BUFFER_DEPTH·read_batch_tiles + min(OUTPUT_BUFFER_DEPTH, rows_per_core) + [G≥2]·(1 + ceil((G−1)/2))) + 2048
  ```

  | Configuration | Footprint |
  |---|---|
  | Row split (≥ 2 rows per core) | 59,392 B |
  | RMSNorm, G = 6 | 71,680 B |
  | Worst case, G = 64 | 190,464 B |

  The input term scales with `READ_BATCH_TILES × INPUT_BUFFER_DEPTH`, the output term with `OUTPUT_BUFFER_DEPTH`, and
  the gather term with G. No term scales with `Wt`, `core_w_tiles` or `core_rows`.

## Precision Baseline

`test_aten_reduce_precision_baseline.py`. Reference: torch in float64. Relative RMS = RMS error / std of the
reference. The ULP distance is to the float64 reference rounded to float32. The bound ratio is
`max |out − ref| / (2·√n·2⁻²³·M)`, the golden per-element rule (≤ 1 passes).

| Shape (op, regime) | PCC | Max Abs Err | Mean Abs Err | Relative RMS Err | ULP p50 / p99 / max | Bound ratio (max) | got/true median [p5, p95] |
|---|---|---|---|---|---|---|---|
| (32,128) sum, W split G=2 | 0.999999998 | 6.40e-06 | 1.90e-06 | 7.0e-08 | 1 / 8.7 / 9 | 0.057 | 0.999999997 [0.99999977, 1.00000034] |
| (1,128,1024) mean, G=6 (RMSNorm) | 0.999999999 | 1.07e-06 | 3.22e-07 | 1.0e-06 | 0 / 1.0 / 1 | 0.015 | 0.999999999 [0.99999993, 1.00000008] |
| (1,128,3072) sum, G=10 (big sum) | 0.999999990 | 4.64e-05 | 1.25e-05 | 1.1e-07 | 1 / 42 / 74 | 0.021 | 0.999999983 [0.99999933, 1.00000052] |
| (64,5120) mean, G=13 | 1.000000000 | 1.22e-06 | 4.34e-07 | 2.7e-06 | 0 / 1.0 / 1 | 0.008 | 1.000000018 [0.99999994, 1.00000011] |
| (1,16,128,128) sum, row split | 1.000000000 | 8.96e-06 | 2.02e-06 | 7.4e-08 | 1 / 55 / 423 | 0.095 | 1.000000000 [0.99999956, 1.00000050] |
| (128,64,128) mean, row split (3 rows/core) | 1.000000000 | 9.82e-08 | 1.55e-08 | 7.4e-08 | 1 / 58 / 7280 | 0.107 | 1.000000001 [0.99999957, 1.00000041] |

**Assessment.**

- Float32-exact accumulation. The worst element on any shape sits at 0.107 of the golden float32 bound, about 9×
  margin.
- The positive-term means (RMSNorm's x²) are within 1 ULP of the correctly rounded result.
- The large ULP maxima on `randn` sums are cancellation: a reference near 0, where ULP inflates. The bound ratio, which
  scales with ‖row‖₂, shows them well inside the rule.
- The got/true ratio is centred on 1.0 with a ±5e-7 spread. That is rounding noise, not a scale bug.
- NaN / ±inf propagation is exact: acceptance `test_nan_inf_propagation` and golden `test_nan_propagation[sum]`.

**Recommended tolerances.** The defaults hold. `DEFAULT_TOLERANCES[(float32, True)]` = PCC ≥ 0.999, relative RMS ≤ 0.01,
and the op is many orders of magnitude inside both. The governing check is the golden suite's own
`helpers.check_reduce` (2·√n·2⁻²³·M per element plus PCC ≥ 0.9999). It needs no change.

## Verifier CLI Summary

Run: `eval/eval_test_runner.sh eval/golden_tests/aten_reduce/` + `python3 -m eval.verify_supported`. The report is
copied to `ttnn/ttnn/operations/aten_reduce/verifier_report.json`.

- supported_pass: 4. These are RMSNorm mean (1,128,1024), big sum (1,128,3072), mean (64,5120) d1 and
  test_nan_propagation sum (32,128).
- xfail_expected: 46. All 46 are mapped to a refinement in `op_requirements.md`:
  - R1: 4
  - R2: 7
  - R4: 17
  - R5: 4
  - R7: 14
- invalid_skipped: 0 (no golden case lands in an INVALID cell).
- supported_fail: 0
- xpass_drift: 0
- xfail_wrong_mode: 0

Acceptance + precision suites: `tests/ttnn/unit_tests/operations/aten_reduce/` has 50 passing (40 acceptance, 4 perf,
6 precision) under `--dev`.

### TARGET − SUPPORTED coverage

| Axis | Missing values | Where |
|---|---|---|
| alignment | non_aligned | Refinement 1 |
| dim_kind | second_last, last_two, outer, mixed | Refinement 2 |
| keepdim | False | Refinement 2 |
| op | amax, amin, max, min, argmax, argmin | Refinement 4 |
| dtype | bfloat16 | Refinement 5 |
| dtype | int32, bool | Refinement 7 |
| op | prod, all, any | Refinement 7 |
| layout | — (TARGET is TILE only) | — |

No value is omitted. Structural `INVALID` covers only the cells listed above. Nothing in TARGET is in
`INVALID_FOR_ARCH`.

## Performance baseline (device kernel duration, Tracy, `test_aten_reduce_perf.py`)

| Shape | Regime / cores | Device kernel ns | ≈ cycles @ 1350 MHz | Prompt gate | DRAM floor |
|---|---|---|---|---|---|
| RMSNorm mean (1,128,1024) | W split G=6, 24 cores | 4065 | 5490 | ≤ 4400 cycles | 1430–1640 cycles |
| big sum (1,128,3072) | W split G=10, 40 cores | 7114 | 9600 | ≤ 7200 cycles | 4190–4810 cycles |
| mean (64,5120) | W split G=13, 26 cores | 7369 | 9950 | — | — |
| sum (1,16,128,128) | row split, 64 cores | 4750 | 6410 | — | — |

The gated shapes are 1.25× and 1.33× over their gates, with clear headroom to the DRAM floor. These are Refinement 3's
targets.

## Recommendations

- **Upstream kernel_lib friction** (recorded in the implementer's breadcrumbs; not this op's to fix):
  - The `reduce` helper's Accurate-fp32 REDUCE_ROW leaves faces 1/3 holding the folded input, and the REDUCE_ROW
    pack mask passes tile column 16. The op works around it with `zero_right_faces`, and any refinement adding a
    REDUCE_ROW variant must keep that.
  - On Blackhole, `prepare_reduce_scaler`'s zero-fill ends in a `noc_async_read_barrier` on the caller's NoC. That is
    why the scaler fill lives on the writer. Keep it there when the reader grows.
- **Refinement 1 must keep the tile-aligned path untouched.** The masking for the last W tile has to land after that
  block's trid barrier and before its push, on one core per tile row, and only when `W mod 32 ≠ 0`. Gate it at
  compile time, or with the per-core RT role, so RMSNorm and the big sum do not regress.
- **Compile-variant count.** Every distinct `(G, gather_tiles, op)` is its own kernel set. Long-tail torch-tt shapes
  pay one JIT compile on first call and then hit the program cache. That is acceptable under the prompt's cache rule,
  and it is why the input CB depth is not clamped per shape (see the L1 audit).
- **Grid sizing vs dispatch cost.** The prompt reports dispatch grows from about 1.5 µs on 1 core to 5–5.6 µs on
  96–110 cores. The W split's sub-grid choice already respects this. When Refinement 3 retunes G, measure the whole
  call, not only the kernel.
- **No L1 pressure today.** The worst-case footprint is 190 KiB of 1.5 MB. The only buffer that grows with the shape
  is the gather buffer, through G, and it is capped. When Refinement 4 doubles the partial payload (value and index),
  re-derive the `MAX_CORES_PER_ROW` cap.
