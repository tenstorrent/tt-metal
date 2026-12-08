# Verification Report: aten_strided_copy (Phase 0)

Board: Blackhole p150b, AICLK 1350 MHz. Regime built: `tile_copy`. Phase 0 cells: bfloat16, TILE, `view_kind = rows`,
`alignment = tile_aligned`.

## Code Review

### Fixed in this pass

| # | Finding | Fix |
|---|---------|-----|
| 1 | **DRY: the reader restated host constants as literals.** `MAX_WALK_RANK = 8`, `MAX_DATA_RUNS = 4`, `MAX_ZERO_RUNS = 4` and the partial-class bits (`ROW_PARTIAL = 1`, `COL_PARTIAL = 2`) were defined once in `aten_strided_copy_program_descriptor.py` and again in `aten_strided_copy_reader.cpp`. They fix the runtime-arg layout: walk-slot offsets, class-table offsets and the class index. If one copy drifted, the reader would silently misread the view geometry. The host's `_class_run_table` also used bare `cls & 1` / `cls & 2`. | The host passes all five to the reader as compile-time args 3–7. The src accessor's args moved to index 8 (`SRC_ACCESSOR_CT_ARG`). The reader derives every arg offset from the passed values, and the host uses the named bits. Block knobs were already single-source: `block_tiles` is derived once on the host and reaches both kernels as a CT arg. Re-verified: acceptance + edges 54/54 under `--dev` (watcher, NoC sanitizer), precision baseline 4/4, golden unchanged, device-ns unchanged (below). |
| 2 | **Dead file.** `kernels/aten_strided_copy_compute.cpp` had an empty `kernel_main()` and was attached to no program. It was a placeholder "slot for R4". | Deleted. The transpose refinement writes its own compute kernel. |
| 3 | **Stale L1 ledger.** The symbol table gave `block_tiles = min(core_out_tiles_max, BLOCK_TILES_CAP)`. The code uses the overlap-lamp knob: `min(ceil(core_out_tiles_max / TARGET_BLOCKS_PER_CORE), BLOCK_TILES_CAP)`. | Fixed the formula and added a `TARGET_BLOCKS_PER_CORE` row. |

Perf after the fixes (`--profile`, device kernel duration, one fresh run): Llama prefill head split 3.12 µs (64 cores);
Llama decode head split 2.35 µs (16 cores); `many_blocks` (4096 tiles) 39.86 µs (110 cores); `identity_unaligned`
2.46 µs (2 cores). The implementer measured 3.21 / 2.32 / 40.57 / 2.46 µs, so the change is within noise.

### Reviewed, no change needed

- **Kernel hygiene.** Both kernels use `void kernel_main()`, include `api/dataflow/dataflow_api.h`, and use
  `TensorAccessor` (no `InterleavedAddrGen`).
- **CB sync.** Each block, the reader calls `cb_reserve_back` / `cb_push_back` with the nominal `block_tiles`, and the
  writer calls `cb_wait_front` / `cb_pop_front` with the same count. Both compute `num_blocks` with the same formula,
  so push and pop counts match. A ragged last block narrows only its NoC transfers, which respects the CB ring-wrap
  invariant.
- **Race ordering.** Padding-band zero fills and data reads touch disjoint bytes and share one barrier. Column tails
  overwrite bytes the data reads wrote, so they come after the block's read barrier and get a second barrier before
  `cb_push_back`. The stateful `MEM_ZEROS` read state is set in pass 2 of the same block, and no other read is issued
  between pass 2 and pass 3, so pass 3's reuse of that state is valid. The writer calls `noc_async_writes_flushed()`
  before each pop and `noc_async_write_barrier()` once per core.
- **Alignment.**
  - Data reads land at the same in-tile offset they have in the source page, which satisfies the Blackhole 64-B DRAM
    rule.
  - Zero runs start at multiples of `face_row_bytes` (32 B or more), and column tails read
    `MEM_ZEROS_BASE + (dst & 15)`, which satisfies the 16-B loopback rule.
  - Zero pieces are 512 B or smaller (`MEM_ZEROS_SIZE`).
  - The acceptance and edge suites cover valid rows and columns at 1, 15, 16, 17, 31 and 33, every partial class,
    rank 1, rank 5, and multi-block ragged walks.
- **Helper usage.**
  - Phase 0 has no compute phase.
  - The dataflow helpers were considered and rightly rejected, as the design records. `zero_tile` /
    `prepare_zero_tile` barrier once per tile. `read_with_state` needs a compile-time transfer size, but the band and
    tail sizes are per-view runtime values.
  - There is no cross-core traffic, so the multicast helper does not apply.
  - The raw stateful `MEM_ZEROS` loopback read is the same primitive `Noc::async_write_zeros` wraps, with the source
    programmed once per block. The implementer measured it.
- **Broadcast efficiency.** Not applicable: there is no broadcast operand.
- **One native dispatch per call.** The entry point calls `validate()`, then `ttnn.allocate_tensor_on_device`
  (output setup), then exactly one `ttnn.generic_op`. It makes no other ttnn calls.

### Prompt rules (`eval/prompts/aten_strided_copy.txt` → `## Rules`)

Every MUST / MUST NOT rule whose condition applies to Phase 0 holds. None is violated.

| Rule | Status |
|------|--------|
| Bit-exact in every dtype; no data-changing path | ✓ No compute kernel, so no byte passes through unpack, DEST or pack. Special values (NaN payloads, ±inf, −0.0, subnormals) pass `test_bfloat16_special_values[head_split]`. |
| No ttnn op calls from the entry point | ✓ Only output allocation and `generic_op`. |
| No host round trip, no intermediate DRAM tensor | ✓ |
| Output tile padding is zeros | ✓ Every acceptance, edge, golden and precision case reads the padded output back. |
| src tile padding never reaches the output | ✓ src padding is NaN in every test. Rows at or past `valid_rows` are never read. |
| `general` is its own kernel; tile paths must not slow down | Not applicable yet (re-arms in Refinement 5). |
| A second identical call hits the program cache | ✓ `test_program_cache_hit`. View geometry is runtime args with fixed counts (`MAX_WALK_RANK` slots always emitted). |
| Output: shape `size`, src dtype, TILE, `memory_config` placement | ✓ Includes `test_l1_output_memory_config`. |

## Registry Conformance

- **Declarations.** `INPUT_TAGGERS` (`view_kind`, then `alignment`) are copied verbatim from the prompt, with the
  `(inputs, axes)` signature. `SUPPORTED` covers all four axes TARGET enumerates. `EXCLUSIONS = []`.
- **`validate()` order.** Contract `ValueError` checks 1–6 → tags → per-axis SUPPORTED (`UnsupportedAxisValue`) →
  32×32 tile-shape refusal → EXCLUSIONS (`ExcludedCell`). The entry point calls it first.
- **No `INVALID` in the op file.**
- **No auto-fixes to SUPPORTED were needed** (`xpass_drift = 0`).
- **`select_regime` is pinned to the design.** `_BUILT_REGIMES = {"tile_copy"}` guards dispatch, and `validate()` makes
  that guard unreachable.
- **INVALID audit** (`eval/golden_tests/aten_strided_copy/feature_spec.py`): `INVALID = []`, which is correct.
  - The op has one tensor (`src`), so no cross-tensor coupling can arise.
  - TARGET has neither `bfloat8_b` nor `ROW_MAJOR`, so the canonical bf8b + ROW_MAJOR entry does not apply.
  - The op is not norm-like.
  - The design independently confirms that no structural impossibility exists: every dtype moves through every view
    kind at every alignment.

## L1 Ledger Audit

| Check | Result |
|-------|--------|
| 1. Currency | One CB is declared (`cb_tile_block`, index 0) and the ledger has exactly one row. The capacity expression matches the code: `min(TILE_CB_DEPTH, num_blocks_max) · block_tiles · tile_bytes`. The symbol table's `block_tiles` formula was stale; fixed in place (Code Review #3). |
| 2. Capacity vs live set | Capacity equals the live set: depth 2 only while a core holds 2 or more blocks, else 1. Axis accounting covers every Blocking Model axis. `out_tile` spans `block_tiles × depth`; `tile_row` and `tile_col` span the whole page; `src_tile` and `repeat` stream. No over-sizing and no collapsed extent. |
| 3. Page format vs DEST | `Float16_b`, a dataflow-only payload that never traverses DEST. `fp32_dest_acc_en` is not applicable. |
| 4. Disjoint lifetimes | Not applicable: there is a single CB. The ledger records why there is no scratch buffer: pack-into-destination and transform-in-place, with zero source `MEM_ZEROS` (firmware region, not a CB). |
| 5. Bounds / closed form | `core_out_tiles_max` enters only through `min(·, BLOCK_TILES_CAP = 32)`. The total is closed-form: ≤ 128 KiB in bfloat16 and ≤ 256 KiB in 4-byte dtypes. |
| Data-movement budget | Present and consistent with the code. src crosses DRAM at most once (valid bands only); out crosses once; cross-core traffic is 0. The cheapest-traffic split (src-major) is recorded as a tie, with dst-major winning the tiebreaker. |
| Block-size defaults | **Interleaved, step 1 (spread):** the design set `MIN_TILES_PER_CORE = 8`; the implementer moved it to 4 using the design's own grid-synchronization lamp, measured as trace time per call (decode 2.94 µs at 4 vs 3.67 at 8). Large views fill all 110 cores. **Step 2 (coarsest block):** `block_tiles` is the whole core assignment, up to 32. Departures were justified by measurement. |

**Per-core footprint:** `L1_cb = min(TILE_CB_DEPTH, num_blocks_max) · block_tiles · tile_bytes`.

- It scales linearly with `block_tiles` (the `BLOCK_TILES_CAP` / `TARGET_BLOCKS_PER_CORE` knobs), with depth while a
  core holds 2 or more blocks, and with `tile_bytes` (dtype).
- Every perf shape uses 8 KiB or less; the golden runner recorded an `l1_peak` of 8192 B.
- `many_blocks` uses 2 × 32 × 2 KiB = 128 KiB.

No ledger finding needed a refinement.

## Precision Baseline

`tests/ttnn/unit_tests/operations/aten_strided_copy/test_aten_strided_copy_precision_baseline.py`: bfloat16
`torch.randn` storage with NaN-poisoned src padding. PCC comes from `comp_pcc`, max abs error from `comp_allclose`.
Relative RMS is the RMS error divided by the reference's std. ULP is the distance on the ordered bfloat16 integer
line. The got/true ratio is taken over finite non-zero reference elements.

| Shape (view → output) | PCC | Max Abs Err | Mean Abs Err | Relative RMS Err | Max ULP | got/true ratio median [p5, p95] |
|-------|-----|-------------|--------------|------------------|---------|------|
| `identity_unaligned` (2,46,50) → (2,46,50), 8 tiles, partial in both dims | 1.000000 | 0 | 0 | 0 | 0 | 1.0 [1.0, 1.0] |
| Llama decode head split (1,1,2048) → (1,16,1,128), 64 one-row tiles | 1.000000 | 0 | 0 | 0 | 0 | 1.0 [1.0, 1.0] |
| Llama prefill head split (1,128,2048) → (1,16,128,128), 256 tiles | 1.000000 | 0 | 0 | 0 | 0 | 1.0 [1.0, 1.0] |
| `many_blocks` batch swap (2,8,256,1024) → (8,2,256,1024), 4096 tiles | 1.000000 | 0 | 0 | 0 | 0 | 1.0 [1.0, 1.0] |

**Assessment:** bit-exact on every shape. Every output bit equals torch's and every padding element is zero. The ratio
is exactly 1.0, so there is no scale or structural signature. That is what we expect: no byte passes through a compute
engine.

**Recommended tolerances:** exact, for every `(dtype, fp32_dest_acc_en)`. The golden `helpers.check_exact` already
compares bits. This must stay true when Refinement 4 adds the first compute stage (UInt16 / 32-bit unpack-to-DEST
paths).

## Verifier CLI Summary

`eval/eval_test_runner.sh eval/golden_tests/aten_strided_copy/` → `python3 -m eval.verify_supported`. The report is
committed beside this file as `verifier_report.json`.

- supported_pass: 4
  - `llama_head_split`, `llama_head_split_decode`, `identity_unaligned` (loose cases)
  - `test_bfloat16_special_values[head_split]`
- xfail_expected: 28. Every cell maps to a refinement in `op_requirements.md`: R1 3, R2 7, R4 4, R5 3, R7 11.
- invalid_skipped: 0 (`INVALID = []`)
- supported_fail: 0
- xpass_drift: 0
- xfail_wrong_mode: 0
- no_axes_found: 1 (`test_malformed_view_raises_value_error`; see the harness finding below)

**Harness finding (not an op defect): `test_malformed_view_raises_value_error` is reported FAILED by
`eval_test_runner.sh`.**

- **The error:** `eval.l1_profiling.L1ProfilingError: L1 profiling returned peak_total=0; expected a positive
  allocation peak from the graded operation`.
- **Why the op cannot fix it:** by contract, every call in that test must raise `ValueError` before any device work,
  so nothing is ever allocated in L1. The runner's L1 graph capture (`EVAL_CAPTURE_L1=1`) treats a zero peak as an
  instrumentation failure.
- **The test itself passes:** `scripts/run_safe_pytest.sh eval/golden_tests/aten_strided_copy/test_regression.py`
  gives 2 passed, 2 xfailed.
- **No cell is affected:** the test has no axes, so `verify_supported` puts it in `no_axes_found`, and the completion
  gate's responsible-cell accounting skips it. The gate's acceptance bullet runs through `run_safe_pytest.sh`, so it
  is not affected either.
- **Fix belongs in the harness:** `eval/l1_profiling.py` should skip tests that dispatch no program, or that carry no
  registry axes. Reported for the eval maintainers.

**Tooling note:** `scripts/run_safe_pytest.sh --profile --no-py-zones` forwards `--no-py-zones` to pytest rather than
tracy, and then reports PASS with "no ops_perf_results CSV". Drop the flag, as this pass did. The implementer also
logged a `-k` quoting issue on the same path.

## Recommendations

- **Refinement priorities.** These follow the prompt's own R1–R7 order, bundled to five generality refinements plus
  perf at the 2:1 cadence; see `op_requirements.md`.
  - The h_non_aligned row gather comes first: it lands the perf-1 contract, the Qwen3 decode and prefill head splits.
  - Expand + slice comes second. It reuses that row gather for `bias_rows` and `last_token`.
  - Dtypes come last. Every kernel built before them already derives sizes from `tile_bytes` / `face_row_bytes`, so
    float32 / int32 becomes a SUPPORTED flip plus the transpose's 32-bit path.
- **R1 mechanism risk.** A Qwen3 prefill head-split output tile gathers 32 rows from 32 source tiles. As 32-B face-row
  pieces, that is 64 pieces per tile. At the measured per-issue cost (about 28–80 NCRISC cycles), per-piece local
  copies alone would cost around 1 µs per output tile per core, and 4 or more tiles per core blow the 4.6 µs target.
  R1 should settle the design's `row_gather` vs `row_gather_untilize_tilize` regime rows with the one experiment the
  design describes, and consider `split_reader` (master.md), before locking in the mechanism.
- **mcast_repeat margin narrowed.** The design defers `mcast_repeat` because `repeat_extent ≤ core share`, and stated
  that as "≤ 4 vs ≥ 8 tiles per core". With `MIN_TILES_PER_CORE = 4`, `repeat_kv_gqa4` has repeat extent 4 on 4-tile
  cores, so the margin is zero. Refinement 2 must keep repeat groups core-local by aligning core-range starts to repeat
  groups, or count the one re-read per cut boundary. The deferral still holds.
- **Program cache.** Every new regime must keep fixed runtime-arg counts per kernel. generic_op hashes arg counts, not
  values, and copies args element-wise on a hit. A variable-length walk or piece list would silently corrupt cached
  programs.
- **L1 headroom.** Phase 0 uses 8 KiB or less on every perf shape and 128 KiB in the worst case. R1's staging window
  and R4's reader→compute CB fit easily. No OOM risk is in sight for the shapes in the suite.
- **Decode fixed cost.** The Llama decode head split runs 2.35 µs kernel against the prompt's 1.5 µs target (stated
  for the same-output Qwen3 view). About 6 NoC issues per one-row tile (2 data, 4 zero pieces) dominate on NCRISC.
  This is filed as Refinement 3 (perf); the zero-fill placement and zero-source levers are named there.
