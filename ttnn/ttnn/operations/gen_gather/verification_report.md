# Verification Report: gen_gather

Board: Blackhole, 110-core compute grid (11×10), `window_bytes` = 64. Run date 2026-12-05.

## Code Review

Fixes made in this pass:

1. **BB-07 violation, fixed: the host rebuilt the program descriptor on every call.**
   `create_program_descriptor` built CBs, CT args, `TensorAccessorArgs` and both `KernelDescriptor`s
   per call. It now caches the descriptor per `(plan, dtype)` in `_DESCRIPTOR_CACHE`. The plan is the
   frozen dataclass that every CT arg, CB size and core range derives from. Index dtype and layout,
   and DRAM-interleaved placement of all three tensors, are fixed by `validate()`. On a hit, only the
   three buffer-address runtime-arg slots (`x`, `idx` in the reader; `out` in the writer) are rewritten,
   in place, through `RuntimeArgsView`. Measured host time per repeat call (device synchronized,
   median of 50): **432 µs → 147 µs** for both c2 and the c3 shape. Repeat-call, fresh-output and
   trace-replay cases still pass, and no new program-cache entries appear (golden `reuse_program`/`trace`
   case).
2. **Buffer-depth over-allocation, fixed (L1 ledger check 2, "over").** Depth 2 was allocated on every
   core, but in regime A every core of c1/c2 has exactly one block (`segments_per_block` = the core's
   whole assignment), so the second buffer bought no overlap. `compute_plan` now clamps each depth knob
   to `min(depth, max blocks per core)` (`_effective_depth`). The knob stays a single host constant,
   and CB sizes still derive from `plan.*_depth`. c1 drops 4352 → 2176 B and c2 drops 8704 → 4352 B.
   Regime B c3 (≤ 2 units per core) keeps depth 2. Device time is unchanged (c1 5.4–5.5 µs,
   c2 10.3–10.6 µs).
3. Reader: a redundant `regime != REGIME_WINDOW_LOOKUP ||` term in a `static_assert` that already sat
   inside the `if constexpr (regime == REGIME_WINDOW_LOOKUP)` branch was simplified.

Reviewed and found correct (no change):
- **Prompt rules (all MUST rules apply now):** Index values are read only by the reader kernel. Runtime
  args hold only addresses and unit ranges, so trace replay with new index values passes. The select is
  a RISC-V `uint16_t`/`uint32_t` load/store, so bits are preserved (specials case passes for bf16;
  fp32 is bit-exact in the baseline below). Index arithmetic is all `uint32_t`, with
  `clamp_index` = `min(i, W-1)` so no NoC fault is possible. x DRAM bytes are ≤ x's bytes in both
  regimes (A only when `K*window_bytes ≤ W*e`; B reads each row group once, on one core). The output
  is the only DRAM write. The op uses its own kernels, one `generic_op` per call (BB-01). BB-03: the
  reader ends on a read barrier and the writer on `noc_async_write_barrier`. BB-05: the footprint is
  bounded and the host refuses over-budget shapes. BB-08: `gen_gather_plan()` is exported.
- CB sync: A pushes and pops `nseg` pages per block on both CBs. Only the final block can be short, so
  the CB can't wrap mid-block. B pushes and pops 1 page per unit. In-place compaction (A: `j*e ≤
  j*window_bytes`; B: `j*e ≤ j*4`) reads each source before writing over it.
- `TensorAccessor`, `void kernel_main()`, `api/dataflow/dataflow_api.h` includes are all correct.
- Helper usage: no compute kernel exists (correct, nothing is computed, and the unpacker would
  break fp32/NaN bits). No `kernel_lib` helper does a data-dependent element select (design
  "Helpers considered and rejected"), so raw dataflow is the sanctioned custom block operation. No
  mcast or semaphores, so the `McastArgs` check doesn't apply.
- Design conformance: algorithm (two regimes, predicate `K*window_bytes ≤ W*e`), RISC ownership
  (reader reads, writer selects and stores), work distribution (`split_work_to_cores(row_wise=True)`
  over the full grid) and the block schedule all match `op_design.md`. Grid fill: c1 64 cores (64
  segments, the whole unit count); c2 and c3 use all 110 cores.
- Blocking-model fidelity: every knob (`segment_elems`, `segments_per_block`, `rows_per_group`, depths,
  `window_bytes`) is defined once in `G6GatherPlan` and reaches the kernels as a CT arg. CB sizes and
  trip counts derive from it. Literal 32/16/1024/256 appear only as tile/face geometry constants. No CB
  scales unconditionally with an op dimension: B's `R*W*e` is the predicate-guarded resident path,
  bounded by `fits_B` with a host refusal.
- Expression: regime A issues one idx read per out tile touched, one barrier per block for all
  windows, one handshake per block, and one write per out tile. Regime B issues all `2·Wt + 2·Kt` pieces
  of a unit before one barrier. The writer flushes once per unit. No per-unit handshake inside a block.

Deferred (architectural, filed as perf refinements): the regime-B select is RISC-V instruction-bound
(see Recommendations).

### Harness finding (not an op defect, escalated)

Under `eval/eval_test_runner.sh`'s default `EVAL_CAPTURE_L1=1`, `eval/l1_profiling.start_for_item`
calls `device.disable_and_clear_program_cache()` for the whole test body. The loose case
`{"reuse_program": True, "trace": True}` (c2) then fails inside `helpers._check_trace`:
`TT_FATAL: Cannot load new binaries during trace capture. This program is not yet in program cache`.
This happens because trace capture needs a cached program, and the warm-up call made outside the
capture never lands in a cache. The trace stays open, the next case (`index_range: top`) fails with
"Writes are not supported during trace capture", and the device then times out and segfaults on the
next device open. The same cases pass under `run_safe_pytest.sh` with every eval plugin loaded, and
under the runner with `EVAL_CAPTURE_L1=0`. Every op with a trace loose case would hit this. **The
fix belongs in the harness** (skip L1 capture, or re-enable the program cache, for items whose extras
carry `trace`), not in the op. The graded numbers below come from `EVAL_CAPTURE_L1=0`. Please route
this to the eval harness owners.

## Registry Conformance

- `INPUT_TAGGERS = {"alignment": tag_alignment}`, signature `(inputs, axes)`. Return values match the
  prompt and TARGET.
- `SUPPORTED` declares every gated axis: `dtype`, `layout`, `alignment`, `dim` (canonicalized
  `dim % 4`).
- `EXCLUSIONS = []`. `validate()` checks structural ValueErrors first (rank, idx dtype/layout, dim
  range, N/C/H, device and DRAM-interleaved placement), then SUPPORTED per axis
  (`UnsupportedAxisValue`), then EXCLUSIONS (`ExcludedCell`), then the plan (page-id cap, BB-05 bound).
  The entry point calls `validate()` first.
- The op file does **not** declare `INVALID`.
- No XPASS drift, so SUPPORTED needed no auto-fix.
- **INVALID audit** (`feature_spec.py`): `INVALID = []`. That's correct: TARGET holds no block format
  and no ROW_MAJOR layout, so the canonical bf8b+ROW_MAJOR entry doesn't apply. There's no weight
  tensor (no norm-style canonicalization), and no cross-tensor coupling. The two off-case dtype
  crossings are kept out by `INPUT_DTYPE`, not INVALID, which is correct.

## L1 Ledger Audit

- **Currency**: the ledger has one row per declared CB (regime A: `cb_index_seg` (0),
  `cb_x_windows` (1); regime B: `cb_index_rows` (0), `cb_x_rows` (1)). Size expressions match
  `_build_program_descriptor`. The symbol table and per-core totals were updated for the depth clamp.
- **Capacity vs live set**: one *over* finding (depth 2 on single-block cores) was fixed in place
  (item 2 above). `cb_x_windows` capacity is larger than the element bytes, justified by the 64 B
  DRAM read-alignment quantum, and the output is aliased in place. No *under* finding: B's live set
  spans R×W and R×K, and capacity scales with both.
- **Page format vs DEST**: no compute kernel and no DEST. The pages are raw dataflow payloads (UInt32
  idx, x dtype), so this check doesn't apply.
- **Disjoint lifetime**: none. Both CBs of each regime are live together during selection, and the
  ledger says so. The output buffer is aliased into an input CB in both regimes, so there's no
  `cb_out`.
- **Bounds**: every symbol is bounded (S, `window_bytes`, `segments_per_block` ≤ 2048/S, R, K/W via
  `fits_B` plus host refusal, depths, `L1_BUDGET`).
- **Block-size defaults**: interleaved spreads units over the full grid, then takes the coarsest
  block. A: whole assignment per block, capped at 2048 lookups. B: largest R with `units ≥ cores`. The
  B default leaves c3 at 128 units on 110 cores (18 cores do 2 units); that's filed in perf
  Refinement 2.
- **Per-core footprint**: A = `spb·S·(4·index_depth + window_bytes·window_depth)` (scales with the
  K-block knob only). B = `R·K·4·index_depth + R·W·e·x_rows_depth` (scales with R, K, W).
  c1 2176 B, c2 4352 B, c3 fp32 32768 B, c3 bf16 24576 B, all far below 1347776 B.
- **Data-movement budget**: present and consistent with the implementation. x crosses DRAM once
  (B) or only as the named windows (A); idx and out cross once each; there's no cross-core traffic.
  The cheapest-traffic split is implemented for every case, and the deferred rows (B-Wsplit,
  B-mcast, A-pack) carry positive reasons.

## Precision Baseline

`tests/ttnn/unit_tests/operations/gen_gather/test_gen_gather_precision_baseline.py` (randn x, uniform
indices). c3_fp32 is dispatched through plan + descriptor while float32 is outside SUPPORTED. It's the
same single program the entry point will dispatch.

| Shape (x / idx) | dtype | PCC | Max Abs Err | Mean Abs Err | Relative RMS Err | Max ULP | got/true ratio (median, p5..p95) |
|---|---|---|---|---|---|---|---|
| (1,1,32,2048) / (1,1,32,64) | bf16 | 1.000000 | 0 | 0 | 0 | 0 | 1.0, 1.0..1.0 |
| (1,1,32,32768) / (1,1,32,128) | bf16 | 1.000000 | 0 | 0 | 0 | 0 | 1.0, 1.0..1.0 |
| (1,1,1024,256) / (1,1,1024,256) | bf16 | 1.000000 | 0 | 0 | 0 | 0 | 1.0, 1.0..1.0 |
| (1,1,1024,256) / (1,1,1024,256) | fp32 | 1.000000 | 0 | 0 | 0 | 0 | 1.0, 1.0..1.0 |

**Assessment**: bit-exact on every production case and both regimes. That includes float32, which
isn't declared yet, and the bf16 special-pattern case (−0, subnormals, ±inf, qNaN/sNaN payloads) in
the golden suite. There's no scale bug (ratio identically 1.0).
**Recommended tolerances**: exact (`helpers.TOLERANCES` = `("exact", None)` for both dtypes). The
defaults hold.

## Device performance baseline (Tracy, DEVICE KERNEL DURATION)

| Case | Regime | Plan | Cores | Device ns |
|---|---|---|---|---|
| c1 bf16 (1,1,32,2048), K=64 | A | S=32, spb=1 | 64 | 5,420–5,510 |
| c2 bf16 (1,1,32,32768), K=128 | A | S=32, spb=2 | 110 | 10,300–10,580 |
| c3 shape bf16 (1,1,1024,256), K=256 | B | R=8, 128 units | 110 | ~104,000 |
| **c3 fp32 (perf-flagged)** | B | R=8, 128 units | 110 | **~90,300** |

c3 moves 2 MiB of reads and 1 MiB of writes, so its DRAM floor is roughly 7–8 µs (estimated from BH
DRAM bandwidth; not yet reconciled with `/perf-ceiling-dm`). The 1.35× goal is therefore ≈ 10 µs.
The implementer's zone data (bf16) shows the writer (BRISC) at ~104 µs against the reader (NCRISC) at
~9.5 µs: regime B is bound by the scalar select (~34 cycles per lookup, 262144 lookups), not by DRAM.
The `bench` file is `tests/ttnn/unit_tests/operations/gen_gather/_op_bench.py`
(`run_safe_pytest.sh --profile --no-py-zones`).

## Verifier CLI Summary

`EVAL_CAPTURE_L1=0 eval/eval_test_runner.sh eval/golden_tests/gen_gather/` → 12/15 passed, 3 xfailed.
`verifier_report.json` is copied next to this file.

- supported_pass: 7
- xfail_expected: 3 (every float32 cell: the c3 cartesian cell and the two float32 loose cases; all
  covered by Refinement 1)
- invalid_skipped: 0
- supported_fail: 0
- xpass_drift: 0
- xfail_wrong_mode: 0
- no_axes_found: 5 (`test_regression.py`, all passed)

## Recommendations

- **TARGET − SUPPORTED = {dtype: float32}** is the only generality gap, and it's Refinement 1. The
  kernels are already templated on `e`, and the float32 program is bit-exact on device (baseline
  above). The refinement is SUPPORTED plus verification and is deliberately small: there's no other
  TARGET gap to bundle it with.
- **Regime B select is instruction-bound** (perf Refinements 2 and 3, both on the flagged c3 fp32
  shape). Three causes: the core balance (128 units on 110 cores, so max/avg ≈ 1.7); the per-lookup
  instruction cost (volatile loads, div/mod per element); and a single RISC doing all selection while
  the reader sits idle after ~9.5 µs.
- **Regime A headroom (c1 5.5 µs, c2 10.6 µs) is not queued.** Only c3 is perf-flagged, so queued perf
  work must target it. Untried design lamps: cap the core count (grid-sync cost of two dependent DRAM
  round trips per core), split 64 B window issue across NCRISC/BRISC, `read_with_state` for
  fixed-size windows, and forcing B at the c1 byte tie. Revisit if c1/c2 get flagged.
- The trace-case harness clash above should be fixed before a runner-graded phase counts the trace
  case. With the default `EVAL_CAPTURE_L1=1` it fails and hangs the next case regardless of the op.
