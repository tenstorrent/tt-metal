# Verification Report: aten_compare

Verified on Blackhole p150b (11 × 10 compute grid), 2026-12-04, against commits `2f2de6b59af..f57b1973246` (planner +
implementer, Phase 0). Golden results dir: `/tmp/aten_compare_verify/golden1/`; the CLI report is copied to
`verification/verifier_report.json`.

## Code Review

Fixed in this pass:

| # | Finding | Fix |
|---|---------|-----|
| 1 | **Contract gap.** A host-resident `ttnn.Tensor` passed `_check_contract`. A host `a` then raised `TypeError` from `ttnn.allocate_tensor_on_device`; a host `b` raised a `TT_FATAL` (`device_storage != nullptr`) from the descriptor (probed). Neither is the contract's ValueError for a malformed call. | `_check_contract` now raises `ValueError("... must be on device ...")` for every host-resident tensor operand, after the holder check and before any tagging. New test `test_aten_compare_contract.py` (host `a`, host `b`). The planner's acceptance file is marked "do not modify", so the test lives in a separate file. |
| 2 | **Misleading kernel comment.** `aten_compare_compute.cpp` said "SFPCAST turns [the SM16 datum] into two's complement". On Blackhole, sfpi's `SM16` load is `INT16` load + `smag_to_int`, which negates under a `v_if`. `sfpi_lib.h:1183` notes that BH's SFPCAST cannot be used for this conversion, and the implementer's commit says the same. | Comment corrected. No code change. |
| 3 | **L1 ledger currency.** Rows for `cb_zero_fill` (R3) and `cb_out_staging` (row1_gather) sat in the live table, but the code declares only CB 0–2. The worst-case total used the design's `2 × 8` knobs, not the implemented `4 × 2`. The `cb_out_tiles` page-format note argued the 16-bit-page-under-fp32-DEST case, but the bf16 path runs a 16-bit DEST. | Planned rows moved to a separate "not allocated in Phase 0" table. Worst case recomputed at the implemented knobs (116,736 B; design knobs 198,656 B). Page-format note now covers both DEST widths. The device-measured peak was added (see the L1 Ledger Audit). |

Checked and found correct (no change needed):

- **CB sync.** The reader pushes `extent` per block on `cb_a_tiles` / `cb_b_tiles`. Compute waits `Upfront` and pops `AtEnd` for the same extent. Compute reserves and pushes `extent` on `cb_out_tiles`; the writer waits and pops `extent`. The ragged block is always the core's last, and all three kernels derive `num_blocks` / `extent` identically from `(core_tiles, block_tiles)`.
- **Read-ahead ring.** The trid read-ahead ring reserves `in_flight × block_tiles + extent` pages, at most `CB_DEPTH × block_tiles`, and lands block k at `in_flight` block slots past the write pointer, wrapped at the region end. `static_assert`s cover `READ_AHEAD_BLOCKS ≤ CB_DEPTH`, the trid range and the per-id counter. `test_aten_compare_blocking.py` covers six knob settings × many-block / ragged / sub-grid shapes, all bit-exact.
- **API hygiene.** `TensorAccessor` everywhere (no `InterleavedAddrGen`), `void kernel_main()`, `api/dataflow/dataflow_api.h` include paths, and the library trid helpers (`dataflow_kernel_lib::set_read_trid` / `async_read_barrier_with_trid`). Trid 0 is restored at kernel end.
- **Helper usage.** Compute is one `ckl::binary_sfpu<CompareBits, …>` chain call per block: `CopyTile` a→D0, b→D1, the element, then `PackTile`, with the block handshake paid once. The custom `CompareBits` chain element is a documented, justified deviation: the library comparison elements flush subnormals through `SFPMAD` and load the operands as floats. That is a mechanism choice, which is out of scope to flag. No multicast or semaphores exist, so no `McastArgs` migration applies.
- **Bit-level element correctness**, re-derived by hand for 16-bit keys `k = sign ? -mag : mag` with `INF_KEY = 0x7F80`:
  - `lt`: `(kx−ky) & ~((kx+INF) | (INF−ky))` excludes exactly the NaN pairs the first test admits.
  - `le`: `~((ky−kx) | (kx+INF) | (INF−ky))` behaves likewise.
  - `eq`: `kx == ky && |kx| ≤ INF`.
  - No overflow is possible, since keys lie in ±0x7FFF.
  - The result goes through the F16b store, so 1.0 packs as `0x3f80`, never `-0.0`.
  - Confirmed by the special-pair tests and the precision baseline.
- **Broadcast efficiency.** Not applicable in Phase 0: both operands are full tiles and the broadcast dim is `None`.
- **DRY.** `BLOCK_TILES_MAX`, `CB_DEPTH`, `READ_AHEAD_BLOCKS` and `MIN_TILES_PER_CORE` are each defined once on the host. `block_tiles` is one CT arg shared by all three kernels. Every CB page count is `block_tiles × CB_DEPTH`, and the reader's ring size comes from the `CB_DEPTH` CT arg. No literal restates a block value.

Deferred to refinements: nothing from code review. No architectural defect was found. The perf headroom on short streams is queued as Refinement 6.

Advisories (prompt `## Rules` soft guidance and design deviations; none blocks):

- **16-bit DEST for the bf16 holder.** The design binds `fp32_dest_acc_en = True` for every variant. The implementer probed that a UInt16 tile copied into a 32-bit DEST leaves datums only in rows 0–7 of face 0, so the bf16 holder runs a 16-bit DEST; the stock `binary_ng` UInt16 compares do the same. This is correct and documented in the ledger, and it becomes a real constraint for mixed bf16 × float32 calls (see Refinement 4).
- **16-bit keys instead of `bf16_bits << 16`.** For bf16 the two are order-isomorphic, and 16-bit keys make every subtraction overflow-free (~21 SFPU instructions per row). This does not carry over to the 32-bit holders (Refinement 2 notes).
- **Knob departures.** `BLOCK_TILES_MAX = 2`, `CB_DEPTH = 4`, `READ_AHEAD_BLOCKS = 3` instead of the design's 8 / 2 / –. The departure was justified by measurement (overlap lamp; ablation showed full ≈ DM-only + compute-only with one block per core), not by the budget solve, and the block is not collapsed to 1.
- **Prompt "size the grid to the work".** `MIN_TILES_PER_CORE = 1` already caps cores at the tile count, so 1-tile calls run on one core. Further grid sizing is Refinement 5's lever.

## Design Conformance

| Binding dimension | Status |
|---|---|
| Algorithm | ✓ Bit-level IEEE order on integer-loaded patterns. No float arithmetic on operand values. Subnormals are numbers, `+0 == -0`, NaN is unordered. |
| Pipeline topology | ✓ Reader on NCRISC / NoC0 (`load_operand_block`), compute on TRISC (`compare_block`), writer on BRISC / NoC1 (`store_block`). |
| Work distribution | ✓ S1 contiguous output-tile runs, `split_work_to_cores(..., row_wise=True)` over the **full** grid from `compute_with_storage_grid_size()`. The profiler shows 110 cores for ≥ 110 tiles and 32 cores for 32 tiles. |
| Inter-core communication | ✓ None, which is correct (elementwise, no dependent axis). |
| Blocking-model fidelity | ✓ Every knob is a parameter (host constant → CT arg). No CB scales with an op dimension. Block sizes depart from the design defaults by measurement. |
| Expression (block-scoped schedule) | ✓ Reader: all reads of a block issued under one trid, with one per-id barrier and one push per operand per block. Compute: one chain call per block. Writer: one wait, back-to-back page writes, one `writes_flushed` and one pop per block, plus one barrier per kernel. No kernel handshakes per tile. |
| Axis accounting | ✓ Each ledger row states span or stream per axis. `out_tiles` is spanned by `block_tiles × CB_DEPTH`, which scales with both knobs. |

## Registry Conformance

- **Op file declarations.** `INPUT_TAGGERS` (4 taggers, each `(inputs, axes)`, in prompt order), `SUPPORTED` (all 8 TARGET axes), `EXCLUSIONS = []` and `validate()` are present and correctly wired. `validate()` checks the contract first (ValueError), then SUPPORTED per axis (`UnsupportedAxisValue`), then EXCLUSIONS (`ExcludedCell`). `aten_compare()` calls `validate()` as its first line. The op file does **not** declare `INVALID`.
- **Drift fixes.** No SUPPORTED auto-fixes were needed: `xpass_drift = 0`, `xfail_wrong_mode = 0`, `supported_fail = 0`.
- **INVALID audit** (`eval/golden_tests/aten_compare/feature_spec.py`). `INVALID = [{"dtype": "int32", "promotion": "mixed"}]`.
  - *Single-tensor coupling:* both axes come from `promote()` over the same operand pair, so this is not a cross-tensor coupling.
  - *Universe-must-change:* `int32` means every tensor operand is INT32, so nothing converts.
  - *Canonicalization:* not applicable.
  - The canonical bf8b+ROW_MAJOR entry is not applicable: TARGET has neither bf8b nor ROW_MAJOR, and the dtype axis is the comparison dtype, not a storage format.
  - The no-weight entries are not applicable (not a norm op).
  - Tagger-level impossibilities (number + outer; outer with a `none` kind) never reach a generator, because `INPUTS` is empty.
  - Well-formed. No change requested.

## Harness findings (outside the op; not fixable in scope)

1. **`test_regression.py::test_invalid_call_raises_value_error` fails under `eval/eval_test_runner.sh` only.** The runner sets `EVAL_CAPTURE_L1=1`. `eval/l1_profiling.py:capture_for_item` raises `L1ProfilingError: peak_total=0` whenever a graded test allocates no L1. This test's purpose is that every call raises ValueError **before** any dispatch, so a zero peak is the correct outcome.
   - The test body passes under `scripts/run_safe_pytest.sh` (no L1 capture), both before and after this pass.
   - The verifier CLI files it under `no_axes_found`, not a loud category.
   - Fix belongs in the harness: skip or permit a zero peak for tests that dispatch no op. The op must not allocate to satisfy it.
2. **`merge_axes` "declared/captured axis mismatch (classify_call bug)" on `test_special_values[bfloat16-compare]`.** The item runs all six comparisons. The declared axes carry the group's first op (`eq`), while the captured axes are the last call's (`ge`). This is a benign artifact of one item covering six ops; `classify_call` is correct.

## L1 Ledger Audit

- **Ledger currency.** Fixed (Code Review #3). Live rows `cb_a_tiles`, `cb_b_tiles` and `cb_out_tiles` match the three `CBDescriptor`s: `block_tiles × CB_DEPTH` pages of `a` / `b` / `out` page size. Formats are UInt16 / UInt16 / Float16_b. R3 and row1_gather rows are now explicitly "planned".
- **Capacity vs live set.** *Over:* none. Depth is the overlap mechanism: up to `READ_AHEAD_BLOCKS = 3` blocks are in flight plus the one compute holds, which is exactly `CB_DEPTH = 4`. *Under:* none. `out_tiles` is spanned and capacity scales with `block_tiles`.
- **Page format vs DEST width.** The bf16 holder runs a 16-bit DEST.
  - Operand pages are UInt16 (2 B per datum). This is not an *over*, and it is mechanism-required: a float label would flush subnormals.
  - The output page is Float16_b, the same width as DEST.
  - For the future 32-bit holders, the bf16 output page under fp32 DEST is justified: the values are exactly 1.0 / +0.0, and the output ABI is BFLOAT16.
- **Disjoint lifetimes.** None. All three CBs are live together for the whole kernel (three-stage pipeline), and every row states why it cannot share.
- **Bounds and closed form.** All symbols are bounded in the symbol table (`block_tiles ≤ 2`, `CB_DEPTH = 4`, tile bytes ∈ {2048, 4096}). The total is closed-form, and no op dimension appears.
- **Block-size defaults.** Interleaved: the split spreads output tiles over the full grid (✓). The block is `min(2, tiles_per_core_g1)` rather than the coarsest that fits. This departure is **measured** on device, so it is the sanctioned overlap-lamp departure, not a budget-solve artifact.
- **Per-core footprint.** `CB_DEPTH × block_tiles × (a_tile_bytes + b_tile_bytes + out_tile_bytes)` = 49,152 B at the implemented knobs (bf16/bf16). It scales linearly with `block_tiles` and `CB_DEPTH`, and with the holder tile bytes from Refinement 2. Graph capture confirmed it: **49,152 B** peak per core on the multi-block cells and 24,576 B on the 2-tile item (`block_tiles` → 1).
- **Data-movement budget.** Present and consistent with S1: a, b and out each cross DRAM once, with zero cross-core traffic. The cheapest-traffic line is present. For none/none, S1 *is* the minimum. For broadcasts, S2/S3 save at most `num_cores × one tile's valid bytes`, which is bounded, while leaving 1-row outputs on one core. That is a positive reason (comparable bytes plus full occupancy), not "not measured". The deferred regimes (`row1_gather`, `batch_resident`, `bcast_operand_mcast`) each carry a positive reason.
- **Filing.** No ledger finding needed a refinement. All three were fixed in place.

## Precision Baseline

`tests/ttnn/unit_tests/operations/aten_compare/test_aten_compare_precision_baseline.py`: 4 shapes × 6 ops = 24 cases. Inputs mix ties, one-ULP neighbours, ±0 flips, subnormals, ±inf and NaN. PCC comes from `comp_pcc`, max abs from `comp_allclose`, mean abs from `compute_mean_abs_error` and ULP from `comp_ulp`. Relative RMS is RMS / std(ref), as in `eval/metrics.py`. The got/true ratio is taken over the true elements.

| Shape | Tiles | PCC | Max Abs Err | Mean Abs Err | Relative RMS Err | Max ULP | got/true ratio (p5 / median / p95) |
|-------|------:|-----|-------------|--------------|------------------|---------|-------------------------------------|
| (32, 32) | 1 | 1.0 | 0.0 | 0.0 | 0.0 | 0 | 1.0 / 1.0 / 1.0 |
| (2, 3, 64, 512) | 192 | 1.0 | 0.0 | 0.0 | 0.0 | 0 | 1.0 / 1.0 / 1.0 |
| (1, 128, 3072) | 384 | 1.0 | 0.0 | 0.0 | 0.0 | 0 | 1.0 / 1.0 / 1.0 |
| (4, 1024, 1024) | 4096 | 1.0 | 0.0 | 0.0 | 0.0 | 0 | 1.0 / 1.0 / 1.0 |

Each row holds for all six ops, with 0 mismatched bits out of up to 4.19 M elements per case. True fractions range from 0.25 (`eq`) to 0.76 (`ne`).

**Assessment:** bit-exact. The op has one right answer per element, so the scale-bug detector is trivially clean (every ratio is 1.0).

**Recommended tolerances:** exact. `helpers.check_compare` gates on bit equality with `0x3f80` / `0x0000`; this op has no PCC/RMS tolerance.

## Performance baseline (device kernel ns, `op=gt`, bf16, Tracy `--profile`, single run each)

| Shape | Tiles | Cores | Device kernel ns | DRAM floor @ 446–512 GB/s | Measured / floor |
|---|---:|---:|---:|---:|---:|
| (4, 1024, 1024) | 4096 | 110 | 62,079 | 49.2–56.4 µs | 1.10–1.26× (≈ 405 GB/s, DRAM-bound) |
| (1, 128, 3072) | 384 | 110 | 8,667 (golden capture 8,967–9,275) | 4.61–5.29 µs | 1.64–1.88× |
| (64, 4096) | 256 | 110 | 5,339 (golden 5,522–5,678) | 3.07–3.53 µs | 1.5–1.7× |
| (2, 3, 64, 512) | 192 | 110 | 4,884 (golden 4,770–4,926) | 2.30–2.65 µs | 1.8–2.1× |
| (1, 1, 128, 1024) | 128 | 110 | 3,783 | 1.54–1.76 µs | 2.1–2.5× |
| (1, 1, 32, 1024) | 32 | 32 | 2,306 | — (≤ 32 tiles: not a perf cell) | — |

The prompt quotes stock at 8.82 µs for the 384-tile cell. Phase 0 is at parity with stock there, about 1.7× above the DRAM floor. Short streams are bound by per-core fill/drain and fixed cost; the implementer's ablation at 384 tiles found the DM-only variant alone takes 7.3 µs. This is Refinement 6's region.

## Verifier CLI Summary

Golden run `eval/eval_test_runner.sh eval/golden_tests/aten_compare/` (46 items), then `python3 -m eval.verify_supported`:

- supported_pass: 4 — the 3 Phase 0 LOOSE_CASES and `test_special_values[bfloat16-compare]`.
- xfail_expected: 41 — 26 LOOSE_CASES and 15 numerics items. Every one is mapped to a refinement in `op_requirements.md` (coverage table below).
- invalid_skipped: 0. No case pins `int32 × mixed`.
- supported_fail: 0
- xpass_drift: 0
- xfail_wrong_mode: 0
- no_axes_found: 1 — `test_invalid_call_raises_value_error`. Its body passes; it fails only on the harness L1-capture hook (Harness findings #1).

Unit tests (`scripts/run_safe_pytest.sh --dev --run-all tests/ttnn/unit_tests/operations/aten_compare/`): 126 / 126 pass. That covers acceptance 58, blocking knobs 36, precision baseline 24, contract 2 and the perf harness 6.

### TARGET − SUPPORTED coverage

| Axis | Missing values | Where |
|---|---|---|
| `a_bcast` | batch, row, col, scalar | Refinement 1 |
| `b_bcast` | batch, row, col, scalar | Refinement 1 |
| `b_bcast` | number | Refinement 2 |
| `output` | outer | Refinement 1 |
| `alignment` | non_aligned | Refinement 1 |
| `dtype` | float32, int32 | Refinement 2 |
| `op` | logical_and, logical_or, logical_xor | Refinement 4 |
| `promotion` | mixed | Refinement 4 (`int32 × mixed` is INVALID) |
| `layout` | — | TARGET is TILE only |

Each of the 41 `xfail_expected` items is listed under exactly one refinement: 8 under R1, 18 under R2, 15 under R4.

## Recommendations

- **Queue shape.** 3 generality refinements plus 3 measured perf refinements on the 2:1 cadence.
  - No LOOSE_CASE carries an `attention:` perf flag, so perf targets are free-selected from the prompt's Performance section.
  - Refinement 3 targets the warpers (the headline: 172.8 µs stock → ≤ 30 µs target). R1 and R2 are anchored to land its full contract: float32, scalar / number, non_aligned, `lt` / `le`.
- **Mixed bf16 × float32 DEST conflict (Refinement 4).** The bf16 holder's UInt16 path needs a 16-bit DEST, while float32 / int32 need a 32-bit DEST with `UnpackToDestFp32`. A mixed bf16 × float32 call needs both in one program. Probe a bf16-under-fp32-DEST load path before writing the conversion element. Two things are forbidden: a Float16_b label, unless probed to keep subnormals and −0, and a second typecast dispatch.
- **32-bit keys (Refinement 2).** The overflow-free trick of 16-bit keys does not carry over. float32 keys span ±0x7FFFFFFF and int32 covers its full range, so the comparison must be overflow-safe: the `ckernel_sfpu_binary_comp.h:191-221` sequence, or SFPGT/SFPLE on sign-magnitude.
- **Harness.** Ask the eval-harness owner to stop `eval/l1_profiling.py` from failing tests that correctly dispatch nothing (Harness findings #1). Until then, the eval runner reports 1 failed item that is not an op failure.
- **L1.** No refinement in the queue is L1-bound. The worst case with every planned CB is about 114 KiB per core at the implemented knobs.
