# Verification Report: aten_where

Phase 0 (implemented by the incremental pipeline): `torch.where(cond != 0, a, b)` with a bool mask held in bfloat16,
two float32 tensors of the output's shape, TILE, tile-aligned, DRAM/L1 interleaved. One `generic_op` dispatch per
call, own reader / compute / writer kernels, the full 11×10 Blackhole grid.

Verdict: **ship Phase 0.** Every Phase 0 cell is bit-exact. The verifier's loud categories are all zero. The
design is followed on every binding dimension. Two deviations are measured and documented: the remainder-spread work
split and the per-tile handoff inside the block.

## Code Review

Fixes applied in this pass:

| # | File | Issue | Fix |
|---|------|-------|-----|
| 1 | `kernels/aten_where_compute.cpp` | DRY: the compute kernel had its own copies of `MODE_STREAM` and `PATH_V32_C16`, and its own inline block-extent formula, all restating values the shared header / host also define. | It now includes `aten_where_walk.hpp` and uses `aten_where::MODE_STREAM`, `aten_where::PATH_V32_C16`, `num_blocks()` and `block_extent()`. One kernel-side definition of each constant and of the block derivation for all three kernels. Also reflowed a mangled comment. |
| 2 | `kernels/aten_where_walk.hpp` | `num_blocks` = `ceil(core_tiles / block_tiles)` was written out separately in reader, compute and writer. Compute-path constants had no shared home. | Added `num_blocks()`, `PATH_V32_C16` and `stream_reads_per_tile<ModeCond, ModeA, ModeB>()`. The header is now the single kernel-side source shared by all three kernels. |
| 3 | `kernels/aten_where_reader.cpp` + `aten_where_program_descriptor.py` | DRY: the push-group bound was a literal `3` in the reader (`3 * push_tiles <= 255`) and `_READS_PER_TILE = 3` on the host. R1 (numbers / one-element tensors become persistent, zero reads per tile) would have changed one and not the other. | Both sides now derive reads-per-tile from the same CT operand modes: host `sum(mode == MODE_STREAM …)`, kernel `stream_reads_per_tile<…>()`. `push_tiles = min(PUSH_TILES, block_tiles, 255 // reads_per_tile)`. |
| 4 | `aten_where_program_descriptor.py` | Every call queried `ttnn.get_memory_view(device, DRAM).num_banks`, even though only the parked `STAGGER_BANKS` knob reads it. | The query is now guarded by `STAGGER_BANKS`, so there is no host query at the default. |
| 5 | `l1_ledger.md` | Ledger currency: the `push_tiles` symbol row restated the old `255 // 3`. | Row updated to the mode-derived bound. Graph-captured L1 peaks recorded (they equal the ledger expressions). |

Re-verified after the fixes (fresh JIT compile): acceptance + blocking + perf-harness unit tests 18/18 (`--dev`),
golden run unchanged.

Checks with no finding:
- **Kernel hygiene.** `void kernel_main()`, `api/dataflow/dataflow_api.h`, `TensorAccessor` throughout (no
  `InterleavedAddrGen`), `compute_kernel_hw_startup` once.
- **CB sync balance.** Each input CB gets `extent` pushes per block (in `push_tiles` groups) and `extent` pops (PerTile).
  `cb_out_tiles` gets `extent` pushes (PerTile) and one `pop_front(extent)` per block after a cumulative wait.
- **Ring-wrap.** Non-final blocks are exactly `block_tiles`, capacity is `cb_depth · block_tiles`, and the ragged block
  is the last transaction on every CB. The multi-block, ragged and trid-reuse paths are pinned by
  `test_aten_where_blocking.py`.
- **Helper usage.** `eltwise_chain` with `CopyTile`/`Where`/`PackTile` is used throughout. The one custom element,
  `CondBitsMask`, is a documented helper gap: kernel_lib has no "AND a DEST slot with a constant" element. Its
  rejection table in `op_design.md` and the kernel-head comment cover it, and it is a CRTP `UnaryOp` the chain still
  owns. The dataflow side uses the `set_read_trid` / `async_read_barrier_with_trid` helpers. No multicast exists that
  should be `McastArgs`.
- **Broadcast efficiency.** Not applicable at Phase 0 (no broadcast operand).

Deferred, with justification (no fix this pass):
- `number_bits()` runs twice for a number operand: once in `validate()` for the ValueError contract, once in the entry
  point. It costs a few µs of host CPU, and only on number cells, which Phase 0 refuses. It is noted for Refinement 1 to
  fold. A fix now would have to bypass the `validate()`-first contract shape.
- Empty tensors (a 0-sized dim) would reach `num_cores = 0` in `_split_walk`. This is outside TARGET and the golden
  suite, and `ttnn.from_torch` of empty TILE tensors is itself marginal. Noted as a known gap, not built.

### Prompt rules (`eval/prompts/aten_where.txt` § Rules)

Every rule is a MUST, and all apply to Phase 0's surface, or are trivially met:

| Rule | Status |
|------|--------|
| One program per call, own kernels, no other ttnn op from Python | ✓ one `ttnn.generic_op`. `allocate_tensor_on_device` is output setup. |
| Never materialize a broadcast operand / number in DRAM | ✓ (n/a until R1; the design's regimes forbid it) |
| Bit-exact; no lossy path (bf16 through the float unpacker/packer, float32 through srcA/srcB, int32 number through float32) | ✓ float32 values `UnpackToDestFp32`, 32-bit DEST, INT32-moved select. Specials (NaN payloads, ±0, subnormals, ±inf, 1+ulp) are bit-exact. |
| cond read as `!= 0` by its bits | ✓ the bf16 cond is a UInt16 raw page, `& 0x7FFF`. −0.0 is false; 2^-133 / NaN / inf are true (acceptance + `test_non_bool_condition[bfloat16_cond-float32]`). |
| Number converted as torch does | ✓ host conversion with torch's own scalar calls (exercised from R1) |
| Zeros in output tile padding; no operand padding leaks | ✓ vacuous at Phase 0 (tile-aligned only; R4 builds the epilogue) |
| Program-cache hit on a second same-shape call, whatever its numbers | ✓ shapes / tensors (acceptance test). Numbers are RT args by design (pinned by R1's Done-when). |
| Output: broadcast shape, holder dtype, TILE, memory_config placement, always a new buffer | ✓ including L1 placement (new `test_aten_where_memory_config.py`) |

No soft (prefer / consider / avoid) rules exist in the prompt.

## Registry Conformance

- `INPUT_TAGGERS` (5 taggers, all `(inputs, axes)`), `SUPPORTED` (all 8 TARGET axes), `EXCLUSIONS = []` and `validate()`
  are present and wired correctly. The taggers are verbatim from the prompt. `validate()` runs the contract
  (`ValueError`) first, then the SUPPORTED per-axis check (`UnsupportedAxisValue`), then EXCLUSIONS (`ExcludedCell`).
  `aten_where()` calls `validate()` on its first line.
- The op file does **not** declare `INVALID`.
- No SUPPORTED auto-fixes were needed: `xpass_drift` = 0.
- **INVALID audit** (`eval/golden_tests/aten_where/feature_spec.py`): `INVALID = []`, so it is well-formed by
  construction. Single-tensor coupling, universe-must-change and canonicalization-only hold vacuously. The canonical
  bf8b+ROW_MAJOR entry does not apply: TARGET has no `bfloat8_b` and `layout` is TILE only. The no-weight
  canonicalization does not apply either (not a norm). The docstring's reasoning is correct: unreachable tag
  combinations never arise from real shapes, and `output="outer"` is a refusal, not INVALID.

## Design Conformance (`op_design.md`)

| Dimension | Status |
|-----------|--------|
| Algorithm | ✓ per-tile `CopyTile` ×3 → `CondBitsMask` → `Where` → `PackTile` in one DEST window, no intermediate CB. Compute path V32·C16 as tabled. |
| Pipeline topology / RISC ownership | ✓ reader NCRISC/NoC0 (3 page reads per output tile), compute TRISCs, writer BRISC/NoC1 |
| Parallelization | ✓ the full grid: `num_cores = min(110, ceil(total_tiles / MIN_TILES_PER_CORE))`, contiguous walk ranges, row-wise placement. Both halves are batched: the reader issues all `3 · extent` reads before any barrier, and the writer issues all `extent` writes with one barrier per block. **Measured deviation:** remainder tiles are spread evenly along the core order (`SPREAD_REMAINDER`) instead of going to the first `rem` cores. That removes DRAM-bank clustering of the range starts: −4.2 µs at (1,128,3072) (changelog). |
| Inter-core communication | ✓ none (no dependent axis) |
| Blocking-model fidelity | ✓ `block_tiles`, `cb_depth`, `push_tiles`, `MIN_TILES_PER_CORE`, `CB_L1_BUDGET_BYTES`, `walk_order` are host parameters, each defined once. CB page counts, loop bounds and kernel CT args all derive from them (the DRY duplicates above are fixed). No CB scales with a whole-op dimension: `block_tiles ≤ block_tiles_cap`. Half-turned split: no. Each core's block is its whole range (`block_tiles = core_tiles_max`) up to the L1 cap. |
| Expression (block schedule) | ✓ The reader reserves the block, issues the whole block's reads back to back, and hands over each `push_tiles` group behind its own transaction-id barrier while later reads stay in flight. The writer does one barrier and one pop per block. Compute runs one chain invocation per block (inits amortized per block) with PerTile wait/pop. This is the design's overlap lamp (a), measured (−1.1 µs on top of the spread split), not an accidental unit-at-a-time loop: no unit is acquired, synchronized and retired before the next unit's reads are issued. |
| Axis accounting | ✓ every ledger row spans `walk → block_tiles × cb_depth`. The folded axes (mat / tile_row / tile_col) have no per-axis extent in any buffer, which is correct for a 1-D elementwise walk. |

## L1 Ledger Audit

- **Ledger currency.** 4 CBs are declared, and there are 4 ledger rows (plus the persistent-mode variants, which are
  not reachable yet). Size expressions match the code (`stream_pages = cb_depth · block_tiles`). The graph-captured
  per-core L1 peak equals the ledger's footprint exactly: 57,344 B (1,128,3072), 28,672 B (2,3,64,512), 43,008 B
  (64,4096). One stale symbol row (`push_tiles`) was fixed.
- **Capacity vs live set.** No over-capacity buffer: capacity is the live set at the reserve on group-1 cores.
  Group-2 cores leave one page unused, a mechanical consequence of one CB descriptor per core range, stated in the
  ledger. No under-scaling: every row that spans `walk` scales with `block_tiles × cb_depth`.
- **Page format vs DEST width.** `fp32_dest_acc_en = True`. The a/b/out Float32 pages match the DEST width. The cond
  page is UInt16 (16-bit) under 32-bit DEST, but it is a reader-produced raw-bits payload, not a packed accumulation.
  Its mechanism reason is stated: interoperability, since the bits must not pass a float conversion that flushes bf16
  subnormals. No finding.
- **Disjoint lifetime without justification.** None. All four CBs are live in the same DEST window per output tile, and
  every `Shares with / why not` cell is filled with a concrete reason.
- **Bounds / closed form.** Every symbol in a capacity expression (`block_tiles`, `block_tiles_cap`, `cb_depth`,
  `core_tiles_max`, `num_cores`, page sizes, `stream_bytes_per_tile`, `CB_L1_BUDGET_BYTES`) has a bound and an
  establishing predicate. Footprint = `cb_depth · block_tiles · stream_bytes_per_tile` (+ ≤ 12 KiB of persistent pages
  from R1) ≤ 1 MiB + 12 KiB. The `block_tiles` and `cb_depth` terms scale with the knobs. The persistent pages are
  constant.
- **Block-size defaults.** Held: full grid first, then the coarsest block that fits (the whole per-core range). The one
  departure is the sub-block handoff granularity (`push_tiles = 1`, no capacity change). It is justified by measurement
  (the changelog table), not by the budget solve.
- **Data-movement budget.** Present and consistent with the implemented split: each tensor crosses DRAM once at every
  Phase 0 cell. That is the minimum, so the implemented split is the cheapest.
- **Finding (folded into Refinement 3).** For the broadcast cells, the ledger defers the cheapest-traffic split
  (operand-tile-major: −220 KiB DRAM at masked_fill f32) mainly on an occupancy argument (16 vs 110 cores). Occupancy
  alone does not settle whether the mask crosses DRAM ≈ 7.9× or once. The ledger names the reuse-aligned perf lamp as
  the experiment. Refinement 3, the masked_fill perf slot, now requires that measurement. The row's reachability claim
  holds (a host knob-turn of `num_cores` and range boundaries, no kernel change).

## Precision Baseline

`tests/ttnn/unit_tests/operations/aten_where/test_aten_where_precision_baseline.py`. Inputs: a = 100·randn, b =
1e-3·randn (six decades apart, so any cross-selection would show), a random bool mask. Metrics: `comp_pcc`,
`comp_allclose`, `comp_ulp`.

| Shape | Tiles | Bit mismatches | PCC | Max Abs Err | Mean Abs Err | Relative RMS Err | Max ULP | got/true ratio (median / p5 / p95) |
|-------|-------|----------------|-----|-------------|--------------|------------------|---------|-------------------------------------|
| (32, 32) | 1 | 0 | 1.000000 | 0 | 0 | 0 | 0 | 1.0 / 1.0 / 1.0 |
| (2, 3, 64, 512) | 192 | 0 | 1.000000 | 0 | 0 | 0 | 0 | 1.0 / 1.0 / 1.0 |
| (1, 128, 3072) | 384 | 0 | 1.000000 | 0 | 0 | 0 | 0 | 1.0 / 1.0 / 1.0 |
| (1, 64, 2048, 64) | 8192 (two blocks per core, cb_depth 2) | 0 | 1.000000 | 0 | 0 | 0 | 0 | 1.0 / 1.0 / 1.0 |

Specials are bit-exact as well: NaN payloads, ±0, subnormals, ±inf, the largest finite and 1+2^-23. They are covered
by the acceptance specials test, `test_exact_selection[float32-tensors]` and the golden cells (whose inputs are random
bit patterns over every exponent).

**Assessment.** The op is exact: a pure selection with no arithmetic, which is what the design and the prompt require.
The scale-bug detector is identically 1.0. There is no precision surface to tune.

**Recommended tolerances.** Exact: bit equality, a float32 NaN matching any NaN, as `helpers.check_exact` enforces. No
PCC / RMS tolerance applies, and every future dtype path (bf16 / int32 / bool) must stay exact.

## Verifier CLI Summary

`eval/eval_test_runner.sh eval/golden_tests/aten_where/` → `python3 -m eval.verify_supported` (report copied to
`verifier_report.json` beside this file):

- supported_pass: **5**: the 3 Phase 0 loose cells, `test_exact_selection[float32-tensors]`,
  `test_non_bool_condition[bfloat16_cond-float32]`
- xfail_expected: **40**: every one is mapped to a refinement in `op_requirements.md` (R1: 14, R2: 21, R4: 5)
- invalid_skipped: 0 (`INVALID` is empty)
- supported_fail: **0**
- xpass_drift: **0**
- xfail_wrong_mode: **0**
- no_axes_found: 1, `test_regression.py::test_invalid_call_raises_value_error` (see the harness finding below)

Phase 0 device kernel time (golden run, Tracy, 110 cores):

| Cell | Tiles | Device ns | Speed of light (446-512 GB/s) | Gap |
|------|-------|-----------|-------------------------------|-----|
| (1,128,3072) f32 | 384 | 13,828 | 10.75-12.34 µs | 1.12-1.29× (prompt target ≤ 16.0 µs: **met**) |
| (64,4096) f32 | 256 | 9,736 | 7.17-8.23 µs | 1.18-1.36× |
| (2,3,64,512) f32 | 192 | 7,850 | 5.38-6.17 µs | 1.27-1.46× |

### Harness finding (not an op defect): `test_invalid_call_raises_value_error` under `eval_test_runner.sh`

Under the graded runner the test fails with `eval.l1_profiling.L1ProfilingError: L1 profiling returned peak_total=0;
expected a positive allocation peak from the graded operation`. The runner exports `EVAL_CAPTURE_L1=1`, and since
`tt_ops_code_gen` #187 every test with a `device` fixture must show a positive L1 allocation peak. This test only
uploads DRAM tensors and checks that 12 malformed calls raise `ValueError`. That happens before any program exists, by
the op's contract, so the peak is 0 by construction. The test **passes** under `scripts/run_safe_pytest.sh` (verified
this pass, together with `test_exact_selection` / `test_non_bool_condition`: 3 passed, 12 xfailed). The CLI puts it in
`no_axes_found`, not in a loud category.

The fix belongs in the harness: exempt non-graded contract tests from L1 capture, or skip capture when no program was
dispatched. Do **not** "fix" it in the op by allocating anything inside `validate()`. That would violate the contract
the test pins. The eval harness and `test_regression.py` are read-only for this pipeline, so this is reported here
rather than changed.

## Recommendations

- **Queue.** 3 generality refinements plus 2 perf refinements on the 2:1 cadence (`op_requirements.md`). R1 (operand
  broadcasts + Python numbers) and R2 (the bit-exact data-format paths: bf16 / int32 / bool values, float32 / int32
  conds) land the full contract of the masked_fill perf targets, which R3 then optimizes in both dtypes. R4
  (non-aligned) follows R2 because 3 of its 5 cells need R2's dtypes and its zeroing epilogue needs R2's element widths.
  R5 is the stream-regime perf slot (the bf16 large where).
- **Performance-conformance bar for R1/R2.** These refinements create the paths R3 optimizes. They must ship on the
  full grid with batched dataflow: fetch-once-per-block with the reuse-first `walk_order`, persistent number pages, and
  no per-output-tile re-read of a mask tile. A correct-but-naive broadcast reader would just be rewritten by R3.
- **Stream-regime residual headroom.** Phase 0 sits at 1.12-1.46× the DRAM floor. The implementer noted that an
  exact division whose range lengths share a factor with the 8 DRAM banks (e.g. 440 tiles = 4/core) has no remainder
  to spread and will re-cluster the range starts. R5 should measure such a shape and the parked `STAGGER_BANKS`
  variant that keeps slot 0 first.
- **L1 / memory pressure.** None. The largest Phase 0 footprint is 56 KiB/core, and the 1 MiB `CB_L1_BUDGET_BYTES` cap
  bounds every shape: 36 tiles/block at 14 KiB/tile, 32 at 16 KiB in V32·C32. Very large tensors run multi-block with
  `cb_depth = 2`, which is pinned by the blocking tests. No OOM is reachable in the golden corpus.
- **Numerics.** Nothing to tune (exact). Keep `check_exact`'s padding check in mind for R4. The golden fills cond
  padding with 0, so a broadcast cond read past its valid row / column selects b's NaN poison, which shows up as
  `leaked` in the failure message.
- **Helper-library gap (upstream, not this op).** A kernel_lib `BitwiseAnd<DF, Slot>{value}` chain element would
  replace the custom `CondBitsMask`. R2's V16·C32 half-swap (`SwapHalves`) will add a second custom element of the same
  kind.
