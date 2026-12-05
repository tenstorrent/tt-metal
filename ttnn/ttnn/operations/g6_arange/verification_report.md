# Verification Report: g6_arange

Phase 0 scope: `SUPPORTED = {dtype: [float32], layout: [TILE_LAYOUT]}`, `EXCLUSIONS = []`.
One data-movement kernel (`g6_arange_writer.cpp`, BRISC/NoC1) per used core, dispatched once per
call through `ttnn.generic_op` (SPMD over every device of the mesh). No reader, no compute kernel.

## Code Review

### Prompt rules (`eval/prompts/g6_arange.txt` § Rules) — every MUST that applies to Phase 0 holds

| Rule | Status |
|------|--------|
| Every logical element written with its dtype bit pattern, +0.0 for zero | ✓ integer-only RNE int64→binary32 in the kernel; dirty-destination test (poisoned freed range) passes twice; `test_g6_arange_positive_zero` passes |
| New tensor per call | ✓ `ttnn.allocate_tensor_on_device` inside `_dispatch`; `test_new_storage` passes |
| Own program; no delegation; no host-made values; only start/step/N (+ derived per-core first unit) as args | ✓ common RT args = `out_addr, start_lo, start_hi, step_lo, step_hi, N`; per-core RT = `first_unit, units_this_core` |
| TILE: element i at row 0 of tile i//32 in face geometry (not one contiguous run) | ✓ two 64-B writes per tile, to face-0 row 0 and face-1 row 0 (offset `FACE_BYTES`); `test_face_position` passes |
| Cache replay with other scalars uses the call's scalars | ✓ scalars are common RT args (value not hashed by generic_op); `test_cache_order_*` passes |
| Mesh: allocate and write on every device | ✓ generic_op SPMD + `allocate_tensor_on_device(mesh)`; checks read every device tensor |
| Exactly one program per accepted call; refused calls raise on host before allocation | ✓ `validate()` is the first line, before allocation |
| Core count is the blocking decision's choice | ✓ `MIN_UNITS_PER_CORE` knob → `cores_used`, `split_work_to_cores(row_wise=True)` |
| No size/length/value/rank axis, no extra tagger, no EXCLUSIONS | ✓ |
| BB-03 (no NoC transaction in flight at return) | ✓ one `noc_async_write_barrier()` as the last action |
| BB-05 (≤ 1347776 B L1) | ✓ ≤ 64 KiB staging (clamped) |
| BB-07 (no descriptor rebuild on repeat) | ✓ `_DESCRIPTOR_CACHE` keyed on `(device, grid, tensor_units, dtype, layout, knobs)`; only common RT values are rewritten per call |
| BB-16 (trace replay) | ✓ `test_trace_capture_replay` passes when the runner's L1 instrumentation is off (see Verifier CLI Summary) |
| BB-17 (few rectangular core ranges) | ✓ one kernel descriptor over a `num_cores_to_corerangeset(row_wise=True)` set |

The ROW_MAJOR rule ("write RM natively, no host transform") doesn't apply yet because RM isn't in SUPPORTED. The kernel already has a native RM store branch, so the rule will hold when Refinement 1 lands.

### Fixes applied

1. **DRY: element width and faces-per-tile.** The kernel restated the 4-byte element width as
   `sizeof(uint32_t)` in three places. The host already defines it as `ELEM_BYTES`. The kernel
   also derived the tile page size as `face_bytes * 4` with a bare literal. Changes: `ELEM_BYTES`
   is now passed as CT arg 7 (the TensorAccessor args moved to offset 8). Every byte quantity in
   the kernel (`unit_bytes`, the RM page size, the RM run size) now derives from it, and a
   `static_assert` pins it to the 32-bit staging word. The `4` is now the named
   `faces_per_tile`. Acceptance (24 passed + 5 xfailed incl. the new baseline) and the golden
   suite were re-run after the change.

No other defects were found. Registry wiring, validation order, CB usage, includes,
`kernel_main()` syntax and TensorAccessor use are all correct.

### Design conformance (`op_design.md`)

- **Algorithm**: matches. Values are made in L1 (int64 ramp with the integer RNE encode from the
  design) and written with async NoC writes. There is no compute engine (R-ENGINE rejected) and
  no host-made values.
- **Pipeline/RISC ownership**: single writer kernel on BRISC/NoC1, as designed.
- **Work distribution**: the `elem` axis is dealt over the grid by
  `split_work_to_cores(row_wise=True)`, with `cores_used = min(grid, ceil(tensor_units / MIN_UNITS_PER_CORE))`.
  c1 runs on 2 cores with 1 tile each, as the design says. The grid is filled for large N: the
  1.14M-element baseline case spreads over the full grid with 2 blocks per core.
- **Blocking-model fidelity**:
  - `MAX_BLOCK_UNITS`, `STAGING_DEPTH` and `MIN_UNITS_PER_CORE` are single-source host constants.
  - `block_units` and `staging_depth_eff` are derived once and passed as CT args. The CB size,
    slot size and per-core block count all derive from them.
  - No CB scales with N beyond the clamp.
  - The per-core loop iterates blocks, not single units. Inside a block there is one flush
    (only when a slot is reused) and no per-unit barrier. The TILE store is necessarily 2
    writes per unit (face geometry), issued back-to-back inside the block.
  - The DRY duplicates above were fixed.
- **Inter-core communication**: none needed. The design is correct to reject both mcast and the
  dependent-axis split.

### Helper usage

No kernel-lib helper expresses a per-element ramp (`fill_l1_range` writes one constant). The
design's "helpers considered and rejected" table is accurate, and raw NoC writes with
`TensorAccessor::get_noc_addr(page, offset)` are the right tool for sub-page segments.

## Registry Conformance

- `INPUT_TAGGERS = {dtype: tag_dtype, layout: tag_layout}`, both with the `(inputs, axes)`
  signature. `SUPPORTED` has both axes. `EXCLUSIONS = []`.
- `validate()` runs the Validation-section `ValueError` checks, then SUPPORTED
  (`UnsupportedAxisValue`), then EXCLUSIONS (`ExcludedCell`). `g6_arange()` calls `validate()`
  first.
- The op file does **not** declare `INVALID`.
- No auto-fix of SUPPORTED: there was no XPASS evidence, since validate() refuses uint32/RM by
  design (Phase 0 per the prompt).
- **INVALID audit** (`feature_spec.py`): `INVALID = []`, which is correct. The taggers project
  both axes from the scenario, so only the two production pairs (float32 TILE, uint32 RM) are
  ever built, and both are storable. The op takes no activation tensor, so the canonical
  bf8b+ROW_MAJOR entry does not apply (bf8b is not in TARGET). No cross-tensor coupling exists.

## L1 Ledger Audit

- **Currency**: one CB (`cb_value_staging`, index 0). Its row matches the code:
  `total_size = staging_depth_eff * block_units * UNIT_STAGE_BYTES` and page size 128 B. The
  ledger is current, and the fix above changed no CB.
- **Capacity vs live set**: equal. The second slot only exists when a core has ≥ 2 blocks
  (`staging_depth_eff = min(STAGING_DEPTH, max_blocks_per_core)`). Axis accounting: the buffer
  spans `elem` by `block_units` per slot and streams over the blocks. Not inflated or collapsed.
- **Page format vs DEST**: Float32 (UInt32 after Refinement 1) on a dataflow-only payload that
  never passes DEST. This is a valid mechanism reason.
- **Disjoint lifetimes**: N/A, since there is a single CB.
- **Bounds**: `block_units ≤ 256`, `staging_depth_eff ≤ 2`, `tensor_units < 2**27` (host refuses
  `N ≥ 2**32`). The total is closed-form: `L1 ≤ 2·256·128 B = 64 KiB` per core (4.9 % of the
  model's 1347776 B). Only `block_units` and `STAGING_DEPTH` scale it.
- **Data-movement budget**: present and consistent with the code. TILE writes 128 B per tile
  (row 0 only) and RM writes exactly N·4 B. Nothing is read and there is no cross-core traffic.
  The cheapest-traffic split is the one implemented.
- **Block-size defaults**: held. The interleaved split spreads units over the grid, then takes
  the coarsest block that fits (`min(max_units_per_core, MAX_BLOCK_UNITS)`), which is the whole
  per-core assignment for every INPUTS case.

No ledger findings to fold into the queue.

## Precision Baseline

`tests/ttnn/unit_tests/operations/g6_arange/test_g6_arange_precision_baseline.py` (float32, TILE).
The gate is bit-exact, plus PCC, rel-RMS = 0 and max ULP = 0.

| Shape (start, end, step) | N | PCC | Max Abs Err | Mean Abs Err | Relative RMS Err | Max ULP | got/true ratio (median / p5 / p95) |
|---|---|---|---|---|---|---|---|
| (0, 64, 1) — c1 | 64 | 1.0 | 0 | 0 | 0 | 0 | 1 / 1 / 1 |
| (5, 133, 2) | 64 | 1.0 | 0 | 0 | 0 | 0 | 1 / 1 / 1 |
| (-7, 121, 4) | 32 | 1.0 | 0 | 0 | 0 | 0 | 1 / 1 / 1 |
| (-3000001, 5000000, 7) — full grid, 2 blocks/core, depth 2 | 1142858 | 1.0 | 0 | 0 | 0 | 0 | 1 / 1 / 1 |

**Assessment**: bit-exact on every shape. The op makes exact integers and does one integer RNE,
with no engine arithmetic.

**Recommended tolerances**: exact for float32 and uint32, as `helpers.TOLERANCES` already
specifies.

**Note (outside INPUTS)**: for magnitudes above 2**24, torch's float32 `arange` doesn't always
return the exact RNE of `start + i*step`. The implementer's probe saw 238 differing words at
2**40 magnitudes, where the device matched the exact RNE and torch did not. No golden case
reaches that range: every production value is ≤ 63. If such a case is ever added, the spec's
"RNE of the exact integer" and "bit for bit torch.arange" would conflict there, and the spec
owner must choose.

## Verifier CLI Summary

Run: `eval/eval_test_runner.sh eval/golden_tests/g6_arange/ /tmp/g6_arange_golden` +
`python3 -m eval.verify_supported … --output …/verifier_report.json`. A copy is at
`ttnn/ttnn/operations/g6_arange/verifier_report.json`.

- supported_pass: 5 (c1 + 4 float32 TILE loose cases incl. dirty destination and scalars)
- xfail_expected: 7 (c2/c3/c4 golden + 4 uint32 RM loose cases, all refused by validate() with
  `UnsupportedAxisValue`). They are covered by **Refinement 1**.
- invalid_skipped: 0 (INVALID is empty)
- supported_fail: 0
- xpass_drift: 0
- xfail_wrong_mode: 0
- no_axes_found: 10 (`test_regression.py`, not registry-driven)

**Runner instrumentation artifacts (not op defects).** Under the default runner
(`EVAL_CAPTURE_L1=1`), 5 regression tests fail:

- `test_trace_capture_replay` fails with `TT_FATAL: Cannot load new binaries during trace capture`.
  `eval/l1_profiling.start_for_item` calls `device.disable_and_clear_program_cache()` for the
  whole test body, so the eager warm-up call cannot populate the cache that the trace capture
  needs. No op could pass this test under that setting.
- `test_refused_calls[*]` (4 tests) fail with `L1ProfilingError: peak_total=0`. A refused call
  must allocate nothing, which the spec requires, and the profiler rejects a zero allocation
  peak.

With `EVAL_CAPTURE_L1=0` the full golden suite is **14 passed, 8 xfailed, 0 failed**
(`/tmp/g6_arange_golden_nol1`), and the regression file alone is 9 passed, 1 xfailed. The
harness owner should exempt trace tests from the cache-disabling capture and allow a zero peak
for refusal tests. The op cannot fix either without breaking a MUST rule.

Acceptance: `tests/ttnn/unit_tests/operations/g6_arange/` → 24 passed, 5 xfailed (uint32 RM, out
of Phase-0 SUPPORTED).

## Recommendations

- **Refinement 1 (uint32 + ROW_MAJOR)** is the only generality gap, and it is a double
  knob-turn. Both CT flags (`value_encoding`, `store_mapping`) and both kernel branches already
  exist and were probed bit-exact by the implementer. The remaining work is widening SUPPORTED
  and verifying c2–c4, the uint32 cache-order sequence and the RM dirty destination.
- **No measured perf refinement is filed.** Every golden cell, including the perf-flagged
  LOOSE_CASE c1 (2 tiles), is far below the 32-tile measurement floor of
  `eval/prompts/perf_rules.txt`, which overrides any other instruction to measure or target a
  smaller cell. A device-ns-gated refinement on c1 therefore cannot be met on this queue. The
  flagged case's real cost is the program's fixed cost, launch and host-visible time, not kernel
  time. For a trailing perf pass that measures host-visible or traced time instead, the design's
  perf lamps are the candidate levers:
  - `MIN_UNITS_PER_CORE = 2`, which puts c1 on 1 core instead of 2 (a knob-turn).
  - R-PAGE, one write per tile.
  - Python-side per-call overhead: `ProgramDescriptor` construction and the `_DESCRIPTOR_CACHE`
    lookup.

  The headroom on kernel time is near zero: 256 B written per device.
- **Watch-item for Refinement 1**: all RM writes target page 0, which is one DRAM bank. This is
  structural for a one-page RM tensor and doesn't matter at N = 1, but a very long RM arange
  would serialize on one bank. No golden case reaches that.
