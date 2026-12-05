# Verification Report: g6_squeeze

Arch: Blackhole p150 (110-core compute grid 11×10, 8 DRAM banks). Regime built: R-copy-bank (one program, reader + writer, no compute kernel).

## Code Review

### Fixed
1. **BB-07 violation: program description rebuilt on every call (MUST rule, fixed).** `create_program_descriptor` ran `split_work_to_cores`, the 110-core runtime-arg walk and `TensorAccessorArgs` on every call. Measured: 217 µs of descriptor build out of 368 µs host time per call, against ~67 µs of device time. Fix: `_DESCRIPTOR_CACHE` in `g6_squeeze_program_descriptor.py`, keyed by device id, grid, padded shape, dtype, layout, memory config, page count and aligned page size (everything the program depends on; `dim` never reaches the program). A repeat call rewrites only the two buffer addresses (the per-call common runtime args) and wraps the cached kernel and CB descriptors in a new `ProgramDescriptor`. Host time per call went from 368 µs to 128 µs (c1 and c6). New test `test_g6_squeeze_program_cache.py` covers it: interleaved shapes, fresh addresses on every call, one cache entry per signature, bit-exact.
2. **DRY note on bank count.** `_core_order` gets the bank count from `device.dram_grid_size().x`, while the kernel uses `NUM_DRAM_BANKS`. These are not two copies of one knob. The kernel value decides correctness; the host value only decides which core runs which q-range (a perf heuristic). On this board they match (probe: dram_grid 8×1, NB = 8). I added a comment saying so. No Python binding exposes the allocator's DRAM bank count cheaply: `MemoryView` is not reachable through `ttnn._ttnn.device`.
3. **L1 ledger brought current** with a verifier-audit section: measured L1 peaks against the formula, plus the reason for the second slot (below).

### Reviewed, no change needed
- **Registry conformance.** `INPUT_TAGGERS = {"layout": tag_layout}` has the `(inputs, axes)` signature. `SUPPORTED` covers every axis gated on (dtype, layout). `EXCLUSIONS = []`. `validate()` runs the contract checks (ValueError), then SUPPORTED per axis, then EXCLUSIONS, then the BB-05 page-budget refusal. The entry point calls it on its first line. The op file declares no `INVALID`.
- **Prompt MUST rules.** One program per call: `generic_op` once, no other ttnn op on input or output, no host read. The output is allocated once with the input's dtype, layout and memory config. Bit-exact: no compute kernel, raw NoC copies; special-value tests pass for NaN payloads, ±inf, −0.0 and denormals. ROW_MAJOR is handled natively. Core count is the split's choice, not a shape limit. BB-03: the writer ends with `noc_async_write_barrier()`; the reader barriers every read. BB-05: L1 ≤ 1 048 576 B, measured. BB-17: the row-wise split gives ≤ 2 rectangular ranges, and the transposed core order changes only which core gets which RT args. No violations.
- **Design conformance.** Algorithm, topology (NCRISC/NoC0 reader, BRISC/NoC1 writer), work split (full grid, bank-major contiguous q-ranges) and the per-block barrier and flush frequencies all match `op_design.md`. The shared `g6_squeeze_schedule.hpp` guarantees push count = wait count. Bank-boundary clipping and whole-slot reserve/push/wait/pop (with a short block at the front of its slot) are as designed. Both dataflow halves are batched: one NoC call per block on each side.
- **Blocking-model fidelity.** `block_pages` is derived once on the host from `STAGE_BUDGET_BYTES`, `STAGE_DEPTH` and `MIN_BLOCKS_PER_CORE`, and passed as one CT arg to both kernels. CB size is `STAGE_DEPTH · block_pages · A`, bounded by the budget and never by a whole-op dimension. No duplicate literals. The per-core loop moves whole blocks (not one page at a time), so this is not a half-turned split. Expression: each block is one acquire / transfer / retire, and the block factor sets the size of the NoC command, not just a trip count.
- **Helpers.** There is no compute phase. Dataflow helpers were rejected with reasons in the design: `local_copy` is single-packet L1→L1, and nothing is broadcast, so no mcast. Agreed.
- `num_pages` is a compile-time arg, so each distinct shape compiles its own binary (19 production shapes). That is acceptable: the program cache keys on it, and the constexpr bank arithmetic depends on it.

## Registry Conformance
- INPUT_TAGGERS, SUPPORTED, EXCLUSIONS and validate() are all present and wired in the order the template requires. The op file declares no INVALID.
- SUPPORTED needed no XPASS fixes (`xpass_drift = 0`).
- **INVALID audit** (`feature_spec.py`): `INVALID = []`. That is correct: TARGET has no block-float dtype, so the canonical bf8b+ROW_MAJOR entry does not apply. No cross-tensor entries (single input), and the op is not norm-like.

## L1 Ledger Audit
- **Currency**: one CB (`cb_stage`), and the row matches the code. Golden L1 capture equals the formula: c1 229 376 B = 2·56·2048; c18 4 096; c17 524 288; large RM cases 1 048 576.
- **Capacity vs live set**: one finding. On cores whose whole share fits one block (102 of 110 cores on c1), the second slot is idle, about 112 KiB/core on c1. A CB has one size across its core range. The ≤ NB−1 cores whose q-range crosses a bank boundary issue two segments and need depth 2, as does every core on the multi-block large cases. **Folded into Refinement 1**: the Overlap-lamp split (`block_pages = ceil(share/k)`) both trims the idle slot and buys read/write overlap, and is settled by measurement. Axis accounting is correct: the slot spans bank-local `j` and streams over banks.
- **Page format vs DEST**: n/a. Dataflow-only payload, no DEST, no `fp32_dest_acc_en`.
- **Disjoint lifetime**: single CB, no pairs.
- **Bounds**: every capacity symbol is bounded. Total `L1_op = STAGE_DEPTH · block_pages · A ≤ STAGE_BUDGET_BYTES = 1 MiB ≤ 1 347 776 B`. It scales with `block_pages` (extent knob) × `STAGE_DEPTH` (depth knob) × `A`.
- **Block-size defaults**: held. Interleaved data is spread over the full grid with the coarsest block that fits; `MIN_BLOCKS_PER_CORE = 1` was justified by the implementer's 1/4/8 × depth 2/3/4 sweep. That sweep predates the core-order change, so Refinement 1 re-measures it.
- **Data-movement budget**: present and matches the code (1 read + 1 write per page, no cross-core traffic). The cheapest split, R-view (0 crossings), is a `deferred` row with a positive reason (see Recommendations).

## Precision Baseline
`tests/ttnn/unit_tests/operations/g6_squeeze/test_g6_squeeze_precision_baseline.py` (randn bf16, seed 1234):

| Shape | Layout | PCC | Max Abs Err | Mean Abs Err | Relative RMS Err | Max ULP | got/true ratio (median, p95−p5) |
|-------|--------|-----|-------------|--------------|------------------|---------|-------------------------------|
| (1,1,32,2560) | TILE | 1.0 | 0 | 0 | 0 | 0 | 1.0, 0 |
| (1,1,256,3072) | TILE | 1.0 | 0 | 0 | 0 | 0 | 1.0, 0 |
| (1,1,2048,3072) | TILE | 1.0 | 0 | 0 | 0 | 0 | 1.0, 0 |
| (1,1,66,128,256) | ROW_MAJOR | 1.0 | 0 | 0 | 0 | 0 | 1.0, 0 |

**Assessment**: bit-exact, as the design requires (pure byte copy, no compute engine). The special-value tests (golden + acceptance) confirm that NaN payloads, ±inf, −0.0 and denormals survive.
**Recommended tolerances**: exact. This matches `helpers.TOLERANCES` (`("exact", None)`).

## Verifier CLI Summary
Results dir: `/tmp/g6sq_golden2` (copy: `eval_artifacts/verifier_report.json`). Run with `--no-precompile`, see note 2.
- supported_pass: 21 (19 INPUTS + 2 LOOSE_CASES)
- xfail_expected: 0 (TARGET == SUPPORTED)
- invalid_skipped: 0 (INVALID empty)
- supported_fail: 0
- xpass_drift: 0
- xfail_wrong_mode: 0
- no_axes_found: 14 (regression tests: 9 pass; 5 `test_refusals[...]` fail only under the eval harness, see note 1)

**Harness notes (not op defects, reported for the harness owners):**
1. `eval/l1_profiling.py` raises `L1ProfilingError: peak_total=0` for the 5 refusal tests whose input is in DRAM: `dim_of_size_32`, the three out-of-range dims, and `rank_2`. The op correctly refuses before allocating anything, so the graph capture holds no L1 allocation. The same tests pass under `scripts/run_safe_pytest.sh` (14/14 in `test_regression.py`). `l1_interleaved` passes in the harness only because its input lives in L1. The op cannot fix this without allocating L1 just to satisfy the profiler, which would be wrong. Suggested fix: the harness should skip L1 capture for tests that expect an exception.
2. Running the whole golden directory under precompile (the default for a directory) makes every cell fail with constant garbage. `test_no_host_round_trip` snapshots `ttnn.from_torch` and friends during the collect pass, when they are the precompile plugin's shape-only fakes, and restores those fakes into the real pass. The implementer recorded this in the breadcrumbs. Run the golden dir with `--no-precompile`.

## Measured device time (Phase 0, golden device-kernel ns)
TILE: c1 66.5 µs · c2 8.8 · c5 76.8 · c18 1.9 · c19 1.8 · c20 271 · c22 282.
RM: c6 3.4 · c7 24.2 · c23 11.9 · c10 89.8 · c13 185 · c12 369 · c15 367 · c14 763 · c27 1 692 · c29 1 715 · c28 3 517 · c17 9.2.
Throughput: the large TILE cases run at ~370–380 GB/s, the large RM cases at ~300–320 GB/s, against a nominal ~512 GB/s chip DRAM peak (an assumed figure, not measured here).

## Recommendations
- **Refinement queue** (`op_requirements.md`): `TARGET − SUPPORTED = ∅`, so there are no generality refinements. Per the cadence rule the queue is all perf: R1 c1 (flagged TILE: in-core overlap, trid, placement), R2 c6 (flagged RM: grid synchronization / cores-per-byte), R3 c28 (large members of the flagged RM class, 1.67× of bound). All three are knob-turns on the planner's exposed surface (block size, depth, core assignment); none is a scheme change.
- **R-view (no-program outcome), lead decision, not a refinement.** The cheapest regime, returning the input's buffer under shape `e`, moves 0 bytes and launches no program. The planner deferred it because the only Python route to a metadata view in this checkout is `Tensor.reshape` → `ttnn::reshape`, a ttnn op call the spec forbids. The c1 attention note's goal, "faster than the incumbent in every production case", cannot be met by any copy program if the incumbent is a zero-program view. This needs the lead's answer to DOSSIER Q1, or an allowed binding of `tt::tt_metal::view`. Once allowed, it is one branch in the entry point: `validate()` already checks its predicate. It is not filed as a refinement because no attempt on this board can meet it without that decision.
- **c17 is single-bank bound.** Its one 262 144 B input page and its output page sit in the same DRAM bank (same bank-local offset), so 524 KB through one bank at ~64 GB/s is ~8.2 µs, against 9.2 µs measured. Splitting the page across cores would not add bandwidth. No perf work is filed for c17.
- **BB-07 residual host cost.** 128 µs per call remains: validate, allocation, `generic_op` dispatch and the C++ copy of the cached descriptors. Under trace replay none of this runs.
