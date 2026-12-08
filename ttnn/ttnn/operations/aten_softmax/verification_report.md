# Verification Report: aten_softmax

Phase 0, regime `last_resident`: float32 softmax over the last dim, tile-aligned, short rows (≤ 128 tiles).
Board: Blackhole p150b, 11×10 compute grid, worker L1 unreserved 1,531,520 B.

## Code Review

### Fixed in place

1. **DRY: the resident-footprint formula was written twice.** `RESIDENT_BLOCK_BYTES` was the literal
   `LONG_ROW_TILES * 2 * FP32_TILE_BYTES + 2 * FP32_TILE_BYTES`. That literal assumes `X_DEPTH = 1` and a float32 x,
   and it restated the builder's separate `per_tile_row_bytes = row_tiles * (X_DEPTH * x + FP32) + 2 * FP32`. If a
   refinement turned `X_DEPTH`, the block size would move but the budget it is checked against would not. Now one
   function, `_resident_tile_row_bytes(row_tiles, x_tile_bytes)`, defines both, and the stats-tile count has a name
   (`STATS_TILES_PER_TILE_ROW = 2`). The numbers are unchanged at `X_DEPTH = 1`.
2. **Knob derivation moved into one function.** The work split and every block knob (`block_tile_rows`,
   `block_row_tiles`, `out_batch_tiles`, chain lanes) now come from `last_resident_blocking(shape, x_tile_bytes,
   grid_size)`. The builder and the new block test both read it, so the test checks the same numbers the op uses
   instead of re-deriving them. No change to the program descriptor or kernel CT args.
3. **Ledger currency** (`l1_ledger.md` symbol table):
   - `out_batch_tiles` cited `ttnn.find_max_divisor`, which has no Python binding; the code uses
     `_max_divisor_at_most`.
   - `block_extent` cited a nonexistent `last_block_extent`; it is derived in-kernel.
   - `RESIDENT_BLOCK_BYTES` / `STATS_TILES_PER_TILE_ROW` now match fix 1.
4. **Coverage gap: multi-row blocks had never run.** Every acceptance and golden shape has at most one tile row
   per core, or rows so long that one tile row fills `RESIDENT_BLOCK_BYTES`, so `block_tile_rows` was 1 everywhere.
   As a result, these were never executed: multi-row reduce/chain grids, the Col broadcast across several stats
   tiles, the ragged last block (short pushes), and chain lane groups that restart at each tile row with an odd
   row. Added `test_aten_softmax_blocks.py`, three items that all pass:
   - `(1,1,7040,128)`: one 2-row block per core.
   - `(14080,1024)`: blocks of 3 + 1, ragged, 2 blocks per core.
   - `(7072,160)`: 5-tile rows, a 3-row block plus ragged 2-row blocks, emit chain at 1 lane.

   Each item asserts from `last_resident_blocking` on the live grid that it covers what it names, so a grid change
   cannot quietly turn it into a single-tile-row test.
5. **Precision baseline test added** (`test_aten_softmax_precision_baseline.py`, see below).

### Reviewed, no change needed

- **Kernel basics:** `void kernel_main()`, `api/dataflow/dataflow_api.h` includes, and `TensorAccessor` everywhere
  (no `InterleavedAddrGen`). Reader on NCRISC/NoC0, writer on BRISC/NoC1.
- **CB sync, per block:**
  - `cb_input_tiles`: push `block_extent·row_tiles`, waited by MAX (no pop), popped AtEnd by the exp chain.
  - `cb_row_max`: reduce pushes `block_extent`, the exp chain's Col window waits and pops `block_extent`.
  - `cb_exp_tiles`: one Upfront reserve/push of the block, waited (no pop) by SUM, popped by the emit.
  - `cb_row_norm`: same pattern as `cb_row_max`.
  - `cb_output_tiles`: the emit pushes per lane group (`emit_chain_lanes | out_batch_tiles | row_tiles`); the
    writer pops `out_batch_tiles` against a `2·out_batch_tiles` ring.
  - `cb_reduce_scaler`: pushed once, popped once after the last block.
- **Ragged block:** the reader and compute both use the runtime `block_extent` for push and wait counts. The
  `blocking-model.md` §2 guideline ("keep nominal counts") does not fit here, because the reduce and chain helpers
  wait exactly `Ht × Wt`. The ragged block is always a core's last (contiguous assignment), and CB pointers reset
  per launch, so the short lap is harmless. The new block test exercises it.
- **Helper usage:**
  - Both reductions use `reduce<…, ReduceFp32Mode::Accurate>` (vector unit).
  - `recip` is fused as the reduce post-op in DEST (catalog `compute_fusion`: the consumer is SFPU).
  - sub + exp and mul run in one `eltwise_chain` each, with Col `UnaryBcast` for the col-0-valid REDUCE_ROW
    outputs.
  - No raw API that a helper covers, and no FPU binary on float32 data. Everything goes through
    `UnpackToDestFp32`, which `test_large_magnitude_rows` at ±3e4 confirms: a tf32 path would be off by 16.
- **Broadcast:** REDUCE_ROW output is col-0 valid, consumed with `BroadcastDim::Col` and Col mapping. No
  redundant fills: the scaler is one generated page.

### Design conformance (`op_design.md`)

- **Algorithm:** resident max → exp(x − max) → sum → ×1/sum on the vector unit, float32 in DEST. Matches.
- **Pipeline and RISC ownership:** reader, compute (4 block ops), writer. Matches.
- **Parallelization:** the `tile_row` split over the full grid, `split_work_to_cores(..., row_wise=True)`, matches.
  Grid fill is `min(total_tile_rows, 110)` cores, so shapes with few tile rows leave silicon idle:
  `(2,32,4096)` runs on 2 of 110 cores (307.7 µs against a 4.1–4.7 µs DRAM floor), and the prefill on 64 of 110.
  This does not contradict the design: it names the dependent-axis split `last_split_row` as a deferred regime
  with a positive reason, and as the occupancy successor. It is filed as **Refinement 2** (built for long rows)
  and **Refinement 6** (widened to under-filled short rows).
- **Inter-core:** none in this regime. Matches.
- **Blocking-model fidelity:**
  - `block_tile_rows`, `block_row_tiles`, `X_DEPTH`, `OUT_DEPTH`, `OUT_BATCH_MAX` and `CHAIN_LANES` are host
    constants or derivations, passed as CT args.
  - No CB scales with an unbounded op dimension. The `row_tiles` terms are bounded at 128 by the `short`
    predicate, which is the sanctioned residency case.
  - DRY is now single-source (fix 1).
  - Half-turned check: `tile_row` is split across cores (count) and coarsened per core (size =
    `min(core_tile_rows_max, fits)`).
- **Expression:**
  - Reader: one reserve, all page reads, one barrier and one push per block.
  - Compute: one helper call per block op.
  - Writer: one wait, a write burst, a flush and one pop per `out_batch_tiles`, which is the design's
    `store_row_block`.
  - The emit's per-lane-group push into the streaming `cb_output_tiles` window is the design's intended streaming
    quantum, not a per-unit completion boundary on a block.

### Prompt rules (`eval/prompts/aten_softmax.txt` → Rules)

| Rule | Applies at Phase 0 | Status |
|------|--------------------|--------|
| MUST be one program per call, no other ttnn op from Python | yes | ✓ one `ttnn.generic_op`; only `allocate_tensor_on_device` beside it |
| MUST subtract the max; x − max, exp, sums in float32 DEST on the vector unit; no tf32 operand; exp ≤ ~1e-6 | yes | ✓ Accurate SFPU reduce, SFPU sub/mul/exp, `Exp<Approx::Exact>`, `UnpackToDestFp32` on every float32 CB, `math_approx_mode=False` |
| MUST mask tile padding out of max/sum; zeros in output padding | no (tile_aligned only) | re-arms at Refinement 5 (non_aligned) |
| MUST give exactly 0 / −inf where x is −inf; 0 for an all −inf row in safe_softmax | partly (softmax only) | ✓ causal-mask items pass with exact 0; safe_softmax re-arms at Refinement 1 |
| Per-core L1 bounded for any shape | yes | ✓ long rows are refused by SUPPORTED (no OOM path); short rows ≤ 1,124,352 B, asserted on the host against `get_max_worker_l1_unreserved_size()` |
| Same spec hits the program cache | yes | ✓ `test_aten_softmax_program_cache_and_new_buffer` |
| Output: x's shape and dtype, TILE, memory_config placement, new buffer | yes | ✓ |

Advisory ("size the grid to the work", from the Performance section): the op already uses
`min(total_tile_rows, grid)` cores, so the decode-sized cells dispatch only the cores that have work.

## Registry Conformance

- `INPUT_TAGGERS`: `dim_kind`, `alignment`, `row_length`, verbatim from the prompt, all `(inputs, axes)`, in
  declaration order (`row_length` reads `dim_kind`).
- `SUPPORTED`: one entry for each of the 7 TARGET axes (`mode`, `dtype`, `layout`, `half_to_float`, `dim_kind`,
  `alignment`, `row_length`).
- `EXCLUSIONS = []`.
- `validate()`: contract `ValueError` first (mode, half_to_float, rank 0, dim range, sharded x / memory_config), then
  `UnsupportedAxisValue`, then `ExcludedCell`. The entry point calls `validate()` first.
- The op file does **not** declare `INVALID`.
- No SUPPORTED auto-fixes were needed: 0 XPASS.

**INVALID audit** (`eval/golden_tests/aten_softmax/feature_spec.py`): `INVALID = [{"half_to_float": True}]`.

- It is a single axis, so there is no cross-tensor coupling.
- It passes the universe-must-change test: float16 input, which ttnn and this op do not have.
- The bf8b+ROW_MAJOR canonical entry is not applicable: TARGET has neither bfloat8_b nor ROW_MAJOR.
- There are no weight axes, so no canonicalization entries are needed.

Well-formed; no change requested.

## L1 Ledger Audit

- **Currency:** 6 rows for the 6 declared CBs (0–5). Every capacity expression matches the descriptor. Stale
  symbol-table derivations are fixed (Code Review fix 3).
- **Capacity vs live set:**
  - Over: none. `cb_output_tiles` is 2× its live set by design (the writer drains batch k while compute packs
    k+1), and that is stated.
  - Under: none. Every CB whose live set spans `tile_row` / `row_tile` scales with `block_tile_rows` /
    `block_row_tiles`. The stats CBs stream `row_tile`, reduced to one tile per tile row.
- **Page format vs DEST width** (`fp32_dest_acc_en=True`): every compute-packed intermediate (`cb_row_max`,
  `cb_exp_tiles`, `cb_row_norm`) is Float32, so there is no truncation. `cb_reduce_scaler` is Float16_b, a
  dataflow-only payload that never goes through DEST, so that is fine. `cb_input_tiles` / `cb_output_tiles` follow
  x's dtype (input/output ABI).
- **Disjoint lifetimes:**
  - `cb_row_max` ↔ `cb_row_norm` (disjoint in softmax only): justified. log_softmax makes them concurrent; the
    saving is 4 KiB.
  - `cb_input_tiles` ↔ `cb_exp_tiles`: justified. Their lifetimes overlap in the exp pass, the alias would forfeit
    the reader's next-block prefetch, and the page sizes differ under bf16.
- **Bounds and closed form:** `row_tiles ≤ 128` (the `short` predicate); `block_tile_rows ≤ RESIDENT_BLOCK_BYTES //
  per_tile_row_bytes`. The total is closed-form, ≤ 1,124,352 B (73% of the 1,531,520 B worker L1).
- **Data-movement budget:** present and consistent with the code. x crosses DRAM once, out once, with 0
  cross-core bytes; the implemented `tile_row` split is the cheapest. The deferred `last_split_row` is recorded
  with its delta and a positive reason (long-row residency, occupancy).
- **Block-size defaults:**
  - Interleaved: work is spread over the full grid, then the coarsest block that fits.
  - "Fits" means fits `RESIDENT_BLOCK_BYTES` (1,056,768 B), a self-imposed cap at 69% of L1, not the real budget.
    So `(7040,2048)` (2 rows per core) runs 2 blocks of 1 even though one block of 2 fits (1,132,544 B).
  - That trades block amortization for the reader's next-block prefetch shadow. The design argues it; it has not
    been measured. It is **folded into Refinement 7** (co-tune `block_tile_rows` against the real L1 budget with
    `X_DEPTH`), not filed on its own.
- **Per-core footprint:** `block_tile_rows · (row_tiles · (X_DEPTH·x_tile + 4096) + 2·4096) + 2048 + OUT_DEPTH ·
  out_batch_tiles · x_tile`. The block term scales with `block_tile_rows × row_tiles` (and `X_DEPTH`); the output
  window with `OUT_DEPTH × out_batch_tiles` (≤ 64 KiB).

## Precision Baseline

`tests/ttnn/unit_tests/operations/aten_softmax/test_aten_softmax_precision_baseline.py`: float32 softmax over dim −1,
x = 3·randn (seed 0). The reference is torch in float64; ULPs are measured against it rounded to float32.

| Shape | PCC | Max Abs Err | Mean Abs Err | Relative RMS Err | Max Rel Err | ULP p50 / p99 / max | got/true median [p5, p95] |
|-------|-----|-------------|--------------|------------------|-------------|---------------------|---------------------------|
| (1,1,32,32) | 1.0000000 | 1.70e-07 | 1.68e-09 | 7.03e-08 | 9.5e-07 | 1 / 8 / 12 | 0.999999996 [0.99999957, 1.00000037] |
| (1,16,128,128) | 0.9999999990 | 2.16e-07 | 4.48e-10 | 6.98e-08 | 1.19e-06 | 1 / 8 / 19 | 1.000000000 [0.99999957, 1.00000043] |
| (1,16,128,1024) | 1.0000000 | 2.57e-07 | 6.25e-11 | 9.05e-08 | 1.38e-06 | 2 / 9 / 21 | 1.000000000 [0.99999953, 1.00000047] |
| (2,32,4096) | 0.999999998 | 1.97e-07 | 1.88e-11 | 1.27e-07 | 1.30e-06 | 2 / 11 / 21 | 1.000000002 [0.99999951, 1.00000050] |

**Assessment:** float32-accurate.

- The worst relative error (1.38e-6) is about 0.35 of the golden rtol (4e-6), and below torch's own float32 CPU
  softmax (1.7e-6). It is the float32 rounding of x − max that the prompt names as the floor.
- The got/true ratio is centered on 1.0 with a ±5e-7 spread, which is rounding noise, not a scale error.
- The ULP tail (max 21) sits on the smallest probabilities, where |x − max| is large.

**Recommended tolerances:** the defaults hold (`helpers.TOLERANCES` float32: PCC ≥ 0.9999, rtol 4e-6 / atol 1e-12;
`DEFAULT_TOLERANCES` float32 fp32-DEST relative RMS ≤ 0.01). bfloat16 keeps its "rounded once, ≥ 99% exact" gate
when Refinement 1 lands it.

## Verifier CLI Summary

Results dirs: `/tmp/aten_softmax_verify/golden0` (before fixes) and `golden1` (after; identical).
`verifier_report.json` is committed next to this report.

- supported_pass: 6
  - cartesian `(1,16,128,128)` softmax f32
  - loose `(1,16,128,1024)` and `(2,32,4096)`
  - regression: large, causal and ties (softmax f32)
- xfail_expected: 33 (every one is mapped to a refinement in `op_requirements.md`: R1 14, R2 1, R4 2, R5 16)
- invalid_skipped: 12 (`half_to_float=True`)
- supported_fail: 0
- xpass_drift: 0
- xfail_wrong_mode: 0

Unit tests (`scripts/run_safe_pytest.sh --dev --run-all tests/ttnn/unit_tests/operations/aten_softmax/`): 33 passed.

- acceptance: 22
- block coverage: 3
- precision baseline: 4
- perf driver: 4

## Performance baseline (implementer's device-kernel measurements)

These are the implementer's measurements (changelog.md, `CHAIN_LANES = 2`); this pass made no kernel changes.

| Shape (f32 softmax, dim −1) | Cores | Device µs | DRAM floor (446–512 GB/s) | Gap | Prompt target |
|-----------------------------|-------|-----------|----------------------------|-----|---------------|
| (1,16,128,128) | 64 | 15.74 | 4.1–4.7 | 3.4× | ≤ 8 µs |
| (1,16,128,1024) | 64 | 105.31 | 32.8–37.6 | 2.8× | ≤ 49 µs |
| (2,32,4096) | 2 | 307.7 | 4.1–4.7 | ~65× | — |
| (7040,2048) | 110 | 437.3 | 225–259 | 1.7× | — |

**Bound:** the vector unit. The math thread is busy for nearly the whole kernel. The exact float32 exp pass is 62%
of compute, about 1.5 µs/tile. The reader finishes early: 21 of 105 µs at S = 1024. The `(2,32,4096)` gap is
occupancy (2 tile rows means 2 cores).

## Recommendations

- **Queue shape** (`op_requirements.md`):
  - R1: modes + bfloat16. This lands the prefill perf contract: f32 safe_softmax (SDPA's call), f32 softmax, bf16.
  - R2: long rows via `last_split_row` + streamed segments (scheme-change; builds the elementwise fold block op).
  - R3: perf, prefill compute.
  - R4: second_last / outer.
  - R5: non_aligned across every regime.
  - R6: perf, occupancy.
  - R7: perf, DM overlap.
- **Shared building block:** `fold_tiles_elementwise<MAX|SUM>`, one DEST accumulator per tile with SFPU max/add and
  one within-tile finalize, is needed by R2 (online stats), R4 (`outer`) and R7 (chunked max fold for read
  overlap). R2 builds it once.
- **Don't use the reduce helper's SFPU MAX reload path.** The implementer flagged that
  `reload_accumulator_if_needed` reloads a col-0-masked tile, so columns 1–31 (zeros or stale data) would enter an
  all-negative row's max (breadcrumb, unverified on device). Use the custom fold above, or verify and fix the helper
  first.
- **Mode constants:** the compute kernel's `MODE_SOFTMAX = 0` restates the host's `MODE_ID["softmax"]`. When R1
  adds the safe and log branches, pass the mode ids as CT args or keep one table, so the kernel and host cannot
  drift.
- **L1 headroom:** the worst short row uses 73% of worker L1. `X_DEPTH = 2` does not fit at `row_tiles = 128`
  float32 (1,581,056 B against 1,531,520 B), so any depth-2 lever must be predicate-guarded (R7).
- **`op_design.md` reference:** it still cites `ttnn.find_max_divisor`, which has no Python binding. The ledger is
  corrected; the design text is the planner's record and was left as is.
