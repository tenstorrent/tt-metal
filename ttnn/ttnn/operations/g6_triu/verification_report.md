# Verification Report: g6_triu

Board: Blackhole, 110-core compute grid (11 x 10). Verified at Phase 0 (commit 52df26b9e5e + this pass).

## Code Review

**Fixed in this pass**

- **Reader: element size hard-coded as bfloat16 (DRY).** `kernels/g6_triu_reader.cpp` restated the element
  size as `ELEM_BYTES = 2` next to the `page_bytes` CT arg it is a function of. `mask_edge_tile` is now
  templated on `ElemBytes`, which `kernel_main` derives as `page_bytes / (32*32)`, with a `static_assert`
  that the page is a whole 32x32 tile. The face/row strides come from that one value. Bit-exact before and
  after (33/33 unit tests, 23/23 golden); device time unchanged (c1 4.04–4.20 us, c2 36.0–36.7 us, within noise).

**Reviewed, no change needed**

- **One dispatch per call.** `g6_triu()` = `validate()` → host clamp of `diagonal` → `allocate_tensor_on_device`
  (the output, the only device tensor) → one `ttnn.generic_op`. No other ttnn op runs, no tensor value is read on
  the host, and there is no compute kernel.
- **Prompt `## Rules` (MUST / MUST NOT): every one is met.**
  - Bit copy: kept tiles are DRAM→L1→DRAM page copies. Zeros are RISC-V stores of 0x0000 or writes from a
    +0.0 page. Nothing is multiplied.
  - The mask is built in-kernel from `(tr, tc, d)`.
  - `d` is a common runtime arg, rewritten on every call and never part of the cache key
    (`test_diagonal_cache_alternation` covers this).
  - `d` is clamped to `[-H, W]` on the host, so 2**40 and -(2**31)-1 work.
  - Every call returns a new output and launches its program.
  - The classifier is general in `d` and in H != W (tests: 64x128 d3, 128x64 d-5, 512 d45 / d-37).
  - The core count is `min(grid, ceil(total_tiles / MIN_TILES_PER_CORE))`, a blocking knob. It is not tied to
    the shape: c3 has one tile and uses one core.
  - BB-03: one read barrier per block on the reader, one write barrier at the writer's end.
  - BB-05: `block_tiles` is capped so `L1 <= 1347776 B` for any shape.
  - BB-07: the descriptor is cached per `(plan, dtype)`; a repeat call patches only the addresses and `d`.
  - BB-08: `g6_triu_plan()` reports the plan.
- **Design conformance**:
  - Algorithm: the tile-class stream. Zero tiles are never read; edge tiles are cleared in L1; keep tiles are copied.
  - Topology: reader on NCRISC / NoC0, writer on BRISC / NoC1.
  - Split: cyclic over the flat tile index, on cores taken row-wise.
  - Grid: c1 / c2 / c4 fill all 110 cores; c3 uses 1 core because it has 1 tile.
  - Both halves batch per block: one reserve + one barrier + one push on the reader, one wait + one
    `writes_flushed` + one pop on the writer. Zero writes are issued before the writer waits on the reader
    (stall shadow).
- **Blocking-model fidelity**:
  - `BLOCK_TILES_REQUEST`, `CB_DEPTH_BLOCKS` and `MIN_TILES_PER_CORE` are each defined once in
    `g6_triu_program_descriptor.py`. Everything else derives from them: `block_tiles`, `eff_depth`,
    `num_cores`, the CB page count, per-core `(first_tile, core_tiles)`, and the kernels' `block_tiles` CT arg.
  - No CB is sized to a whole-op dimension. The per-core loop works at the block level, and the block is the
    whole per-core assignment, so this is not a half-turned knob.
  - The knobs really are live: `test_g6_triu_debug.py::test_knobs` turns all three (multi-block,
    double-buffered, ragged-last-block and fewer-core paths), and every case is bit-exact.
- **Expression**: the reader and writer each sync once per block. The tile loops inside a block issue NoC
  commands with no per-tile completion boundary.
- **Helpers**: `prepare_zero_tile` builds the zero page; `fill_l1_range<ElemBytes>` clears edge rows;
  `TensorAccessor` handles DRAM I/O. No helper exists for a class-skipping DRAM page loop. The design's
  rejection table covers this, and it is a mechanism choice (scope boundary).
- **Correctness**:
  - Push count = wait count by construction: both kernels push and pop the nominal `block_tiles`, and both run
    the same classifier on the same args.
  - Kernels use `void kernel_main()`, `api/dataflow/dataflow_api.h` and `TensorAccessor`.
  - Zero-tile slots of `cb_input_tiles` are never written out.
- **Minor, left as is**: `_DESCRIPTOR_CACHE` is unbounded. It holds one entry per (shape, grid, knobs) key, and
  production calls only 3 shapes.

**Deferred**: nothing architectural.

## Registry Conformance

- `INPUT_TAGGERS` (`tag_dtype`, `tag_layout`), `SUPPORTED`, `EXCLUSIONS = []` and `validate()` are all present.
  Taggers use the `(inputs, axes)` signature.
- `validate()` checks, in order:
  1. SUPPORTED per axis → `UnsupportedAxisValue`
  2. EXCLUSIONS → `ExcludedCell`
  3. Structural checks → `ValueError`
- `validate()` is the first line of `g6_triu()`.
- The op file does **not** declare `INVALID`.
- No auto-fixes to SUPPORTED: there is no XPASS evidence, and `SUPPORTED == TARGET`.
- **INVALID audit** (`feature_spec.py`): `INVALID = []`, which is correct.
  - TARGET holds one legal (bfloat16, TILE) pair.
  - There is no block format, so the canonical bf8b + ROW_MAJOR entry does not apply.
  - The op is not norm-like and has no weight axes.
  - No cross-tensor entries.

## L1 Ledger Audit

1. **Currency.** The two CBs, `cb_input_tiles` (`block_tiles * eff_depth` pages) and `cb_zero_tile` (1 page),
   match the descriptor exactly. Measured `device_l1_peak_bytes` matches the ledger's closed form:
   c2 79872 B = 2048·(38+1), c1/c4 8192 B, c3 4096 B.
2. **Capacity vs live set.**
   - `cb_input_tiles` capacity exceeds its keep/edge live set because zero-tile slots stay unused. The ledger
     states why: slot = list position keeps every push/pop at the nominal quantum (ring-wrap invariant).
     Accepted.
   - Axis accounting: it spans the flat-tile axis and scales with `block_tiles`. Correct.
   - `cb_zero_tile` streams over the axis with a fixed 1-page window. Correct.
3. **Page format vs DEST.** Both CBs carry dataflow-only bf16 payloads and never pass through DEST. No compute
   kernel exists. OK.
4. **Disjoint lifetimes.** None: both CBs live for the whole kernel. The "Shares with" cells are filled in.
5. **Bounds.** Every symbol has a bound and the predicate that establishes it. The total is closed-form:
   `2048·(block_tiles·eff_depth + 1) <= 1345536 B <= 1347776 B` for any shape.
- **Data-movement budget**: present and consistent with the code. x crosses DRAM once, keep+edge tiles only;
  out is written once; 0 cross-core bytes. The cheapest-traffic split (cyclic, at the DRAM minimum) is the one
  implemented.
- **Block-size defaults**: held. Interleaved fills the grid, then takes the coarsest block, which is the whole
  per-core assignment.
- **Footprint**: `L1 = page_bytes·(block_tiles·eff_depth + 1)`. The first term scales with `block_tiles` and
  `CB_DEPTH_BLOCKS`; the `+1` is constant.
- No findings to fix or fold.

## Precision Baseline

Measured by `test_g6_triu_precision_baseline.py` (randn, seed 0). The op is a copy, so the expected numbers are
0 error, 0 ULP and ratio == 1.

| Shape | d | PCC | Max Abs Err | Mean Abs Err | Relative RMS Err | Max ULP | Bit mismatches | got/true ratio p5/p50/p95 |
|-------|---|-----|-------------|--------------|------------------|---------|----------------|---------------------------|
| (1,1,32,32) | 0 | 1.0 | 0 | 0 | 0 | 0 | 0 | 1/1/1 |
| (1,1,512,512) | 1 | 1.0 | 0 | 0 | 0 | 0 | 0 | 1/1/1 |
| (1,1,512,512) | 0 | 1.0 | 0 | 0 | 0 | 0 | 0 | 1/1/1 |
| (1,1,2048,2048) | 1 | 1.0 | 0 | 0 | 0 | 0 | 0 | 1/1/1 |

**Assessment**: bit-identical. The special-value cases also pass bit-exact in both the acceptance tests and the
golden loose cases: NaN, ±inf, -0.0 and subnormal 0x0001, plus triu(full(-inf), 1).

**Recommended tolerances**: exact. This matches `helpers.TOLERANCES` (`("exact", None)`).

## Verifier CLI Summary

Run: `EVAL_CAPTURE_L1=0 eval/eval_test_runner.sh eval/golden_tests/g6_triu/` gives 23/23 passed. The report is
in `pipeline_logs/golden_verifier/verifier_report.json`, with a copy at `verifier_report.json`.

- supported_pass: 11
- xfail_expected: 0
- invalid_skipped: 0
- supported_fail: 0
- xpass_drift: 0
- xfail_wrong_mode: 0
- no_axes_found: 12 (`test_regression.py` rows: cache alternation, diagonal extremes, general diagonals, validation; all pass)

**Harness finding (not an op defect; please route to the eval owners).** With the runner's default
`EVAL_CAPTURE_L1=1`, the result is 20/23. Three cases fail with `L1ProfilingError: peak_total=0`:
`test_regression.py::test_validation[diagonal_bool, diagonal_float, rank5]`.

- In each of these, the op correctly raises `ValueError` before any device allocation. The input is in DRAM,
  so the test's graph capture records no L1 allocation, and `eval/l1_profiling.capture_for_item` turns the
  passing test into an error.
- `test_validation[l1]` passes only because its input lives in L1.
- The op cannot fix this without allocating device memory on a refused call, which the spec forbids.
- The fix belongs in `l1_profiling`: skip the positive-peak requirement for tests that launch no program. The
  graded numbers above come from `EVAL_CAPTURE_L1=0`. Every other row records `device_l1_peak_bytes` correctly
  under capture. The sibling `g6_gather` reported the same harness issue.

**Queue gap check**:
- `TARGET − SUPPORTED = ∅`: dtype {bf16} and layout {TILE} are already fully supported.
- `xfail_expected` is empty.
- So there are no generality refinements. The queue is all perf (see `op_requirements.md`).

## Performance baseline (device kernel ns, golden run)

| Case | Tiles | Cores | device ns | DRAM bytes (R + W) |
|------|-------|-------|-----------|--------------------|
| c1 (512², d1) — **perf focus** | 256 | 110 | 4038–4196 | 278528 + 524288 |
| c4 (512², d0) | 256 | 110 | 3998–4094 | 278528 + 524288 |
| c2 (2048², d1) | 4096 | 110 | 36016–36716 | 4259840 + 8388608 |
| c3 (32², d0) | 1 | 1 | 2956–2980 | 2048 + 2048 (below the >32-tile measurement floor) |

Headroom:
- **c1**: ~0.8 MB moves in ~4.1 us, which is ~0.2 TB/s. Even an optimistic DRAM-bandwidth bound is ~1.6 us.
  The one-tile read→mask→write chain alone costs ~3 us on one core, so c1 is latency- and fixed-cost-bound,
  not bandwidth-bound. Each core holds ~2–3 tiles, and its non-zero writes wait for all its reads to land.
- **c2**: ~12.6 MB in ~36 us is ~0.35 TB/s, below DRAM peak, so it has bandwidth headroom too.
- Both feed the perf refinements. The spec's goal ("within 1.35x of the hardware bound") is far off on c1.

## Recommendations

- The queue (op_requirements.md) is perf-only. TARGET equals SUPPORTED by design (feature_spec docstring:
  "the refinement queue is empty by design" for generality).
  - R1: host knob co-tune (T1).
  - R2: cross-RISC rebalance and edge-clear placement (T2).
  - R3: in-flight depth and issue order (T2).
  - All three target the flagged c1 shape; c2 / c4 are guards.
- c2 (36 us) has more absolute headroom than c1. It is in every refinement's guard set, and a lever that speeds
  up c1 without regressing c2 is the acceptance bar. If the queue runs dry on c1 with c2 still far from DRAM
  peak, note that in the changelog rather than shifting the target (the perf flag pins c1).
- **BB-04** (kernel-config fit in profiler / NoC-trace builds): not exercised here. The kernels are small (two
  DM kernels with ~2 RT args per core plus 2 common), so the risk is low. The perf passes run profiler builds and
  will expose it.
- `test_g6_triu_debug.py` uses one non-contract shape, (1,1,96,320), to exercise a ragged multi-block path on a
  non-square tensor. That is a rule-6 case the rules require, so it is acceptable under BB-22.
