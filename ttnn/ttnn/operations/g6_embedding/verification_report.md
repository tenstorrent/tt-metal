# Verification Report: g6_embedding

Board: Blackhole p150 (single chip, 110-core compute grid). Date: 2026-11-28.

## Code Review

Fixes applied in this pass:

1. **Package exports (golden-suite blocker).** `ttnn.operations.g6_embedding.__init__` exported only
   `g6_embedding / plan_for / validate`. The golden harness (`axes.py`) and `eval.verify_supported`
   import `INPUT_TAGGERS` / `SUPPORTED` / `EXCLUSIONS` from the package, so the golden suite failed to
   collect (2 collection errors) and the verifier CLI aborted. The package now re-exports the registry
   declarations.
2. **BB-07 / design conformance: the program descriptor was rebuilt on every call.** The design says
   "cached program descriptor … on a cache hit the host only rewrites the three buffer addresses".
   The entry point called `create_program_descriptor` unconditionally. Added a bounded host-side
   LRU cache in `g6_embedding.py` (`_descriptor_cache`). Its key covers everything that changes the
   program: index shape and layout, weight shape and dtype, grid, and every blocking knob. A hit
   patches only the index, weight and output addresses in the per-core runtime args
   (`patch_buffer_addresses`). The device-side `generic_op` hash already excludes RT-arg values.
   New test `test_g6_embedding_program_cache.py` covers it: 3 calls, 3 distinct output addresses,
   1 cache entry, all bit-exact.
3. **DRY: page-size constants restated in two files.** `TILE_BYTES` and `INDEX_SLOT_BYTES` were
   defined both in the op module and in the descriptor module. The plan now carries `tile_bytes`
   and `index_slot_bytes`, and the descriptor reads them from the plan. Every CB size now traces
   to one definition.
4. **BB-21 zones incomplete.** The design asks for every block operation and blocking wait to be
   in a named zone. These were outside any zone: the reader's first index wait and its
   `cb_reserve_back`, the whole compute kernel, and the writer's `cb_wait_front` and tile writes.
   Added `fetch_index_block0_wait`, `gather_reserve_back`, `tilize_block`, `store_wait_front` and
   `store_tiles_block`. The compute kernel now includes `api/debug/kernel_profiler.hpp`. The
   profiled build (`--profile`) compiles and stays bit-exact on all 14 kernel-ns cases. The plain
   build is unchanged (the zones compile out).
5. **Stale tests.** `test_g6_embedding_kernel_ns.py` and `test_g6_embedding_device_time.py` imported
   a non-existent `select_plan`, and `test_zone_build` monkeypatched a non-existent `DEVICE_ZONES`.
   Both files now use `plan_for`. `test_zone_build` was removed: zones are a build flavour
   (`--profile`), not a module flag.

Reviewed with no change needed:
- Kernel syntax and includes are correct (`void kernel_main()`, `api/dataflow/dataflow_api.h`, `TensorAccessor`).
- CB sync balances. `cb_gathered_rows` gets one reserve/push of `units_in_block·w` per block, and
  the compute helper pops `w` per tile-row, `num_units·w` in total. `cb_output_tiles` gets `w` per
  unit on both sides. Only a core's last block is short, and it starts on a slot boundary.
- Helper usage is at full extent. One `compute_kernel_lib::tilize<w>` call per core with
  init/uninit once. The raw gather reads and tile writes are justified in the design's
  "helpers considered and rejected" table.
- BB-03 holds: a final read barrier in the reader and a final write barrier in the writer.

Deferred: nothing architectural.

## Prompt rules (eval/prompts/g6_embedding.txt)

| Rule | Status |
|------|--------|
| MUST pick table rows on the device from the index values, read only the named rows, no host index read | ✓ Index values are read only in L1 by the reader and used as page ids. RT args hold addresses, unit ranges and shape scalars only. Trace replay with in-place-overwritten indices passes (L1-capture-off run). |
| MUST be bit-exact incl. −0.0 / subnormals / ±inf / NaN payloads | ✓ UInt16 CB route, no float conversion. `special_rows` loose cases pass on both Qwen tables. |
| TILE index: padding MUST NOT address the table | Not yet armed (TILE ∉ SUPPORTED). Re-arms with Refinement 1, and the poisoned-padding loose cases gate it. |
| RM / non-aligned handled natively, no host transforms | ✓ No `to_layout` / `pad` / `slice` anywhere. `h_non_aligned` is handled by `valid`-row gathers plus `MEM_ZEROS` padding. |
| OOM shapes MUST NOT be excluded | ✓ No OOM cells. `EXCLUSIONS = []`. |
| Core count is the blocking decision's choice | ✓ `plan_for` load-balance rule. |
| Own kernels/program only | ✓ |
| *consider* reading a B = 1 index page once per group of cores (RB-010) | **Advisory, not followed.** R1b cases with B = 1 read the index slice once per chunk-unit tile-row per core. The design defers the multicast (regime R3) with a positive reason: index bytes are ≤ 0.2 % of row bytes, and every index read after the first is lifted under row traffic. p4 `[1,3844]` measures 57 µs. Kept as a recommendation below, not queued, because no flagged perf shape uses R1b. |
| Model-wide BB-01..BB-22 | BB-07 fixed (item 2), BB-21 fixed (item 4). The rest hold as designed: one `generic_op`, rectangular core groups from `split_work_to_cores(row_wise=True)`, `plan_for` reports the plan, and the output is allocated before dispatch. |

## Registry Conformance

- `INPUT_TAGGERS` (`layout`, `alignment`), `SUPPORTED`, `EXCLUSIONS = []` and `validate()` are all
  present. `validate()` runs the SUPPORTED per-axis check (`UnsupportedAxisValue`), then EXCLUSIONS
  (`ExcludedCell`), then the structural ValueErrors. It is the first line of `g6_embedding`.
  Taggers have the `(inputs, axes)` signature.
- The op file does not declare `INVALID`.
- No XPASS drift, so no SUPPORTED auto-fix was needed.
- **INVALID audit** (`feature_spec.py`): `INVALID = []`. This is correct. The only dtype is
  bfloat16, so no bf8b×ROW_MAJOR cell exists. There are no cross-tensor couplings and no weight
  canonicalization (this is not a norm op).

## L1 Ledger Audit

- **Currency**: ledger rows match the three declared CBs and their size expressions.
- **Capacity vs live set**: no finding in either direction.
- **Page format vs DEST**: 16-bit pages with `fp32_dest_acc_en` off. No arithmetic.
- **Disjoint lifetimes**: none. All pairs are concurrent and justified.
- **Bounds / closed form**: closed form in knobs only. `S`, `B`, `V` size nothing. Footprint is
  asserted ≤ 1 347 776 B.
- **Block-size defaults**: coarsest-that-fits held. A cap sweep {None, 8, 4, 2} was flat on p1 and on D=64 `[16,4096]`.
- **Footprint**: `index_slot_depth·btr·128 + row_cb_depth·btr·w·2048 + out_cb_depth·w·2048`. The
  `cb_gathered_rows` term dominates and scales with `btr·w`. p1 = 1 312 512 B.
- **Data-movement budget**: present and consistent with the code (R1a/R1b). The cheapest-traffic
  split (R1a) is implemented. The R3 index-mcast row is `deferred` with a positive reason.

## Precision Baseline

`tests/ttnn/unit_tests/operations/g6_embedding/test_g6_embedding_precision_baseline.py`

| Shape (idx × table) | PCC | Max Abs Err | Mean Abs Err | Relative RMS Err | Max ULP | Bit mismatches | got/true ratio median (p5..p95) |
|---|---|---|---|---|---|---|---|
| [1,1] × [248320,1280] | 1.0 | 0 | 0 | 0 | 0 | 0 | 1.0 (1.0..1.0) |
| [1,77] × [262144,64] | 1.0 | 0 | 0 | 0 | 0 | 0 | 1.0 (1.0..1.0) |
| [1,512] × [131072,2560] | 1.0 | 0 | 0 | 0 | 0 | 0 | 1.0 (1.0..1.0) |
| [16,1024] × [248320,1280] | 1.0 | 0 | 0 | 0 | 0 | 0 | 1.0 (1.0..1.0) |

**Assessment**: bit-exact. The integer (UInt16) tilize route preserves every bf16 pattern. The
`special_rows` golden loose cases add −0.0, subnormals, ±inf and NaN payloads.
**Recommended tolerances**: exact (as `helpers.TOLERANCES = ("exact", None)`).

## Verifier CLI Summary

Two golden runs on the final code (artifacts in `golden_results/`):

| Category | Graded run (`EVAL_CAPTURE_L1=1`, default) | L1 capture off |
|---|---|---|
| supported_pass | 53 | 54 |
| xfail_expected | 4 (TILE index: FLUX 42/45 cartesian + poisoned loose) | 4 |
| invalid_skipped | 0 | 0 |
| supported_fail | 1 (harness, see below) | **0** |
| xpass_drift | 0 | 0 |
| xfail_wrong_mode | 0 | 0 |
| no_axes_found | 4 (`test_regression.py`, untagged by design) | 4 |

**Harness finding (not an op defect; reported, not edited).** With `EVAL_CAPTURE_L1=1`,
`eval/l1_profiling.start_for_item` calls `device.disable_and_clear_program_cache()` for the
duration of every graded test. That causes three failures, and none can be fixed from the op:
- `test_op_loose[idx1x4096 … reuse_program, trace]` (supported_fail): the warm-up calls cannot
  populate the disabled cache, so `begin_trace_capture` → `generic_op` must load binaries, and
  that hits `TT_FATAL !is_capturing_trace`. Any op would fail this way. With L1 capture off the
  same case passes: reuse plus two trace replays on in-place-overwritten indices, all bit-exact.
- `test_regression.py::test_runtime_rows_true_refused` and
  `::test_rank3_weight_leading_extent_refused`: the op raises the expected
  `UnsupportedAxisValue` / `ValueError` before allocating anything, and the L1 fixture then raises
  `L1ProfilingError: peak_total=0`. A host refusal never allocates.

The harness owner should skip L1 capture for tests that refuse or trace, or leave the program
cache enabled.

## Device performance (BH, 110 cores; `--profile`, DEVICE KERNEL DURATION)

| Case | Cores | µs |
|---|---|---|
| **p1** [16,4096] × D1280 (flagged) | 110 | 755–762 (stock 765.07, roofline 728.18 → 1.04×) |
| p2 [8,4096] × D1280 | 110 | 393 |
| p3 [16,1024] × D1280 | 110 | 195 |
| p4 [1,3844] × D1280 (R1b) | 110 | 57 |
| [1,4096] × D1280 | 110 | 61 |
| [16,4096] × D64 | 110 | 150 |
| [1,4096] × D64 | 110 | 11.4 |
| [1,512] × D2560 | 80 | 15.9 |
| [1,1] × D64 / D1280 | 1 / 5 | 1.8 / 2.5 |

## Recommendations

- **D = 64 `[16,4096]` (150 µs for ≈ 17 MB moved)** is far from DRAM bandwidth. It is not an
  overlap problem: the `block_tile_rows` sweep is flat. Each core issues ~600 random 128 B row
  reads, so the cost is per-transaction (bank request rate or issue rate). The design's "reader
  issue rate" lamp (catalog `split_reader`) applies. Not queued, because the only flagged perf
  shape is p1. Worth a perf phase if a D = 64 shape is ever flagged.
- **RB-010 advisory (B = 1 index page shared by many cores)**: the design's R3 multicast stays
  deferred. Revisit only if a profiled B = 1 R1b case shows the late-starting-core signature in
  `fetch_index_block0_wait`.
- **Harness**: see above. The graded run cannot pass the trace loose case for any op while L1
  capture disables the program cache.
