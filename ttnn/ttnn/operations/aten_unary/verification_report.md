# Verification Report: aten_unary

Phase 0 as verified: `op ∈ {neg, abs, relu, square}`, `dtype = bfloat16`, `layout = TILE`, `alignment = tile_aligned`.
Board: Blackhole p150b, 11×10 = 110-core compute grid. Date: 2026-12-04.

Summary: Phase 0 is correct and works as designed. The acceptance test passes 346/346 and the precision tests pass
362 (16 measured cells, all bit-exact). Golden: 5 supported cells pass and 44 strict-xfail as expected; none fail,
drift or fail in the wrong way. The one non-registry failure comes from the eval harness's L1 profiler, not from the
op (§ Verifier CLI Summary). Two code-review fixes went in. The queue has 4 generality refinements and 3 measured perf
refinements.

## Code Review

### Fixed in place

1. **Two copies of `TILE_DIM` (DRY).** `TILE_DIM = 32` was written as a literal in both `aten_unary.py` and
   `aten_unary_program_descriptor.py`. It is now defined once, in the program descriptor, and the op file imports it.
2. **A third hand-kept list of op names.** `OP_DEFINE` in the program descriptor was a dict with only the 4 Phase-0
   ops, kept by hand next to `OPS` and `SUPPORTED["op"]`. In every op-group refinement (R4, R5), a forgotten entry
   would have shown up as a host `KeyError` (a `supported_fail`). It is replaced by
   `op_define(op) = f"ATEN_UNARY_OP_{op.upper()}"`. The compute kernel's `#error` still catches an op that has no
   kernel branch. Adding an op now touches only `SUPPORTED["op"]` and the compute kernel.
3. **Precision baseline test added**
   (`tests/ttnn/unit_tests/operations/aten_unary/test_aten_unary_precision_baseline.py`). It reads the registry:
   every TARGET (op, dtype) cell × 5 shapes, skipping cells outside SUPPORTED, so it grows with each refinement and
   needs no edits. It skips measurement during the precompile collect pass, where the dispatch is captured but not
   run. Without that guard the pass printed meaningless numbers.
4. **Ledger currency.** `READ_RELEASE_TILES`, a knob the implementer added during Phase 0's perf pass, is now
   recorded in `l1_ledger.md` as a knob that does not appear in any capacity expression.

### Checked and found correct (nothing to fix)

- **CB synchronization.**
  - `cb_input_tiles`: the reader reserves `block_tiles` per block and pushes `block_extent` per block in groups of
    `release_tiles`. Compute waits for and pops 1 tile at a time. Totals match.
  - `cb_output_tiles`: compute reserves and pushes 1 tile at a time. The writer does a cumulative
    `cb_wait_front(j+1)` and pops `block_extent` per block. Totals match.
  - Ring wrap: capacity = `cb_depth · block_tiles`, which is a multiple of the reader's and writer's step size. The
    ragged last block is the last handshake on each CB, and the writer's `get_read_ptr` arithmetic assumes contiguous
    pages within a block, which holds because blocks start on block boundaries.
- **Reader transaction ids.** `set_read_trid` writes the id into NCRISC's read command buffer
  (`ncrisc_noc_set_transaction_id(noc, read_cmd_buf, …)`), so every later `noc_async_read_page` carries it.
  `async_read_barrier_with_trid` then waits on exactly that group. With `block_tiles ≤ 8 < NOC_MAX_TRANSACTION_ID
  (15)`, ids never wrap inside a block, and the id is reset to 0 at kernel end.
- **API hygiene.** Kernels use `TensorAccessor` (not `InterleavedAddrGen`), `void kernel_main()`, and the
  `api/dataflow/dataflow_api.h` include paths.
- **Helper usage.** Compute is one kernel-lib chain call over the whole per-core assignment (`ckl::unary<SfpuOp>`,
  or `eltwise_chain(CopyTile → SfpuOp → Typecast<F32,F16_b> → PackTile)` when the bf16 result needs rounding).
  `compute_kernel_hw_startup` runs once. The reader and writer use raw dataflow calls because no kernel-lib helper
  streams interleaved DRAM pages into or out of a CB (re-checked: `dfb_helpers_dataflow.hpp` and
  `local_copy_helpers_dataflow.hpp` do not). The reader's transaction-id pair does use the kernel-lib helper.
- **No broadcast operands**, so the broadcast-efficiency checks do not apply.

### Deferred (needs architectural work; filed in the queue)

None. Everything worth changing now is fixed. The open perf levers are measured refinements (R3, R6, R7).

## Prompt Rules (`eval/prompts/aten_unary.txt` `## Rules`)

| Rule | Applies at Phase 0? | Status |
|---|---|---|
| MUST be one program per call, no ttnn op compositions | yes | ✓ one `ttnn.generic_op` per call; the only other host call is `allocate_tensor_on_device` |
| MUST round each bf16 result once, to nearest even, from float32 | yes (square) | ✓ fp32 DEST; square bf16 does the SFPU round-to-nearest-even in DEST, and then the packer's conversion is exact. neg/abs/relu are exact. Gated by `test_round_half_to_even[square-bfloat16]` (passes) |
| MUST compute gelu_tanh as torch's tanh form in float32 | no (re-arms in R5) | — |
| MUST write zeros into output tile padding; x's padding must not reach the output | no (`non_aligned` not in SUPPORTED; re-arms in R2) | Phase-0 shapes have no padding |
| MUST compute int32 square with exact integer arithmetic | no (re-arms in R1) | probe confirms the current float SFPU path gives wrong int32 results, so R1 must add integer variants |
| Each op is its own compile-time compute variant; one op's change MUST NOT slow the others | yes | ✓ an `ATEN_UNARY_OP_<NAME>` define per op. The "don't slow the others" half is a no-regression requirement in every perf refinement |
| A repeated call MUST hit the program cache | yes | ✓ `test_program_cache_hit` passes; every shape-dependent value is a runtime arg |
| Output: x's shape and dtype, TILE, memory_config placement, always a new buffer | yes | ✓ `test_output_memory_config_l1` and `test_output_is_new_buffer_and_input_untouched` pass |
| validate(): ValueError (never NotImplementedError) for the contract rows | yes | ✓ `test_invalid_calls_raise_value_error` (acceptance) and `test_invalid_call_raises_value_error` (golden) pass |

No soft-guidance rules (prefer / consider / avoid) are in `## Rules`.

## Registry Conformance

- `INPUT_TAGGERS = {"alignment": tag_alignment}`, with the correct `(inputs, axes)` signature. Rank < 2 counts as
  `non_aligned`, as the spec requires.
- `SUPPORTED` declares all four TARGET axes (`op`, `dtype`, `layout`, `alignment`). Every axis the kernel depends on
  is listed.
- `EXCLUSIONS = []`.
- `validate()` checks, in order: the contract rows 1–5 (`ValueError`), then SUPPORTED per axis
  (`UnsupportedAxisValue`), then EXCLUSIONS (`ExcludedCell`). The public `aten_unary()` calls `validate()` first.
- The op file does **not** declare `INVALID`.
- No SUPPORTED changes from XPASS evidence were needed (`xpass_drift = 0`).

**INVALID audit** (`eval/golden_tests/aten_unary/feature_spec.py`):
`INVALID = [{"op": op, "dtype": int32} for the 13 float-only ops]`. It is well formed:
- One tensor: it crosses the `op` argument with x's dtype only.
- The universe must change: torch returns float32 for these ops on int32, or raises for silu/gelu, so the output
  contract (`y.dtype == x.dtype`) cannot hold. That is structural, not a kernel gap.
- No multi-axis canonicalization is involved.
- The canonical bf8b + ROW_MAJOR entry does not apply: TARGET has neither bfloat8_b nor ROW_MAJOR.
- The op is not norm-like, so the no-weight cells do not apply.
- No `INVALID_FOR_ARCH`.

Nothing to report upstream.

## Design Conformance (`op_design.md`)

| Dimension | Status |
|---|---|
| Algorithm | ✓ `y = f_op(x)` per element in fp32 DEST, the SFPU element chosen at compile time; SFPU (not FPU) square |
| Pipeline / RISC ownership | ✓ reader on NCRISC/NoC0 → compute → writer on BRISC/NoC1, two CBs (indices 0 and 16) |
| Work distribution (performance conformance) | ✓ the folded tile axis is spread over the **full** 110-core grid (`split_work_to_cores(..., row_wise=True)`). Reader and writer both batch: the reader issues every read of a block before any wait; the writer writes each page as soon as it is packed and flushes once per block. CBs are double-buffered when a core owns more than 8 tiles |
| Inter-core communication | ✓ none, as designed (no reuse-shared or dependent axis) |
| Blocking-model fidelity | ✓ `MAX_BLOCK_TILES`, `BUFFER_DEPTH` and `READ_RELEASE_TILES` are host constants, each defined once. `block_tiles`, `cb_depth`, `release_tiles`, `core_tiles` and `start_tile` are derived on the host and passed as runtime args. CB sizes are `cb_depth · block_tiles · page_bytes`. No whole-op dimension appears in any CB size, and no loop bound is a literal |
| Half-turned split | ✓ The per-core assignment is one block at every target shape (the cap of 8 does not bind there). The per-tile DEST window in compute is the planned shape (the streaming chain clamps it to 1 per `chain.hpp:504-507`; the catalog's `compute_fusion` entry shows ≤ 3% from multi-tile DEST windows), not a half-turned knob |
| Expression | ✓ Reader: one reserve per block, all reads issued before any wait, and only the push granularity is per tile (a measured lamp). Writer: one flush and one pop per block. Compute streams per tile by design. No stage acquires, syncs and retires each unit before starting the next |
| Axis accounting | ✓ The ledger rows account for `tile` (spans → `block_tiles × cb_depth`) and `face` (spans → whole page) |

**Deviation from the advisory part of the design (accepted).** The design's reader takes 1 barrier per block. The
implementer built the design's own perf lamp ("per-tile push via read transaction ids") instead and measured it:
neutral at 1–2 tiles/core, −5% at 384 tiles, −8% at 1024 tiles. `READ_RELEASE_TILES ≥ block_tiles` restores the
design's reader exactly. This is not a binding dimension.

## L1 Ledger Audit

- **Ledger currency.** Both CBs have rows (`cb_input_tiles` 0, `cb_output_tiles` 16). The capacity expression
  `cb_depth · block_tiles` pages matches the descriptor's `total_size = cb_pages * page_bytes`, and page sizes come
  from `buffer_page_size()`. The ledger's zero source for R2 is "not a CB", which is correct (Phase 0 allocates
  none). `READ_RELEASE_TILES` added (see Code Review item 4).
- **Size vs live set.**
  - *Over:* none. With `cb_depth = 1` the CB holds exactly one block, and the reader fills all of it before any
    wait, so the whole block is live. `cb_depth = 2` (more than 8 tiles/core) is stated as double buffering.
  - *Under:* none. Both rows span `tile` with capacity that scales with `block_tiles`.
- **Page format vs DEST width.** `fp32_dest_acc_en = True` with Float16_b pages for bf16. The under-direction check
  is answered by a concrete mechanism in both cases:
  - Input: the DRAM input format, bf16 ⊂ fp32, so unpacking into fp32 DEST is exact.
  - Output: the output ABI, and the single rounding at pack (pre-rounded to nearest even in DEST) *is* the contract.
  - f32/int32 pages are 32-bit under 32-bit DEST.
- **Disjoint lifetimes.** None. The two CBs are live for the whole launch at the same time (streaming pipeline), and
  aliasing them was considered and rejected with a clobber argument.
- **Bounds and closed form.** `L1_op = 2 · cb_depth · block_tiles · tile_bytes`. Every symbol has a bound and a
  predicate (`block_tiles ≤ 8`, `cb_depth ≤ 2`, `tile_bytes ∈ {2048, 4096}`). Upper bound 128 KiB (f32/int32),
  64 KiB (bf16). Nothing scales with tensor size.
- **Block-size defaults.** Held. First full-grid occupancy, then the coarsest block (the whole per-core assignment).
  The cap of 8 is justified by measurement: the implementer swept 2–16 at 1024 tiles and found it flat within noise
  with per-tile release.
- **Data-movement budget.** Present and consistent with the code: x and y each cross DRAM once, with no cross-core
  traffic.
  - The cheapest-traffic split (face-granular reads of edge tiles) is deferred to R2 for a positive reason: Phase 0
    has no edge tiles.
  - `half_tile_units` is a `deferred` regime row with its delta (−12.5% busiest-core SFPU work at silu 384 tiles)
    and a positive reason (it serves only compute-bound ops at ragged tile counts; Phase 0–R3 ops are DRAM-bound).
    It is folded into R7's levers.
- **Folded findings.** The ledger's "zero source — not a CB" row rejects a persistent zero page under
  inventory-before-solve. R3 and R6 (whose target shapes are 50–75% padding) are told to re-justify that decision
  with a measurement. If a zero page is built, it gets a ledger row.

## Precision Baseline

`test_aten_unary_precision_baseline.py`. Inputs: seeded `randn` scaled into each op's domain (`8·randn` for the exact
family). Measured on the 16 supported Phase-0 cells: {neg, abs, relu, square} × bf16 × 4 tile-aligned shapes. The
5th shape (non-aligned `(1,128,16,128)`) turns on with R2.

| Shape | Ops | PCC | Max Abs Err | Mean Abs Err | Relative RMS Err | ULP (max / p99) | got/true ratio (median, p5–p95) |
|---|---|---|---|---|---|---|---|
| (32, 32) — 1 tile | neg, abs, relu, square | 1.0000000 | 0 | 0 | 0 | 0 / 0 | 1.000000, 1.000000–1.000000 |
| (1, 16, 128, 64) — 128 tiles | neg, abs, relu, square | 1.0000000 | 0 | 0 | 0 | 0 / 0 | 1.000000, 1.000000–1.000000 |
| (1, 128, 3072) — 384 tiles | neg, abs, relu, square | 1.0000000 | 0 | 0 | 0 | 0 / 0 | 1.000000, 1.000000–1.000000 |
| (4, 8, 128, 256) — 1024 tiles, 2 blocks/core | neg, abs, relu, square | 1.0000000 | 0 | 0 | 0 | 0 / 0 | 1.000000, 1.000000–1.000000 |

**Assessment.** Every Phase-0 cell is bit-exact against torch, including square's ties-to-even rounding
(`test_round_half_to_even[square-bfloat16]` passes on its 1680 distinct tie and round-up values). The ratio is exactly
1.0, so there is no scale bug.

**Recommended tolerances.** Exact for neg / abs / relu / square in every dtype and for every int32 result, as in
`helpers.TOLERANCES` (`None`). The other ops use the per-element rule in `helpers.TOLERANCES` (per-op rtol/atol/xtol
against torch's float32 result). The generic `DEFAULT_TOLERANCES` are not the gate for this op; the baseline test
uses them only as a secondary PCC / relative-RMS floor.

**Probe evidence for R1** (no SUPPORTED change; in-process override of `SUPPORTED["dtype"]`):
- float32 neg / abs / relu / square at (1,128,1024) and `test_round_half_to_even[square-float32]` already **pass**
  on the current kernels. The f32 CB formats and `UnpackToDestFp32` on `cb_input_tiles` are already wired.
- int32 neg / abs / square give wrong results (`severity=bug`, e.g. `neg(1128409097) → -1019074551`). relu passes
  only by coincidence (`relu_min` on the sign bit). Integer SFPU variants are needed.

## Verifier CLI Summary

`python3 -m eval.verify_supported <results> ttnn.operations.aten_unary` →
`ttnn/ttnn/operations/aten_unary/verifier_report.json`:

- supported_pass: 5 (the 4 Phase-0 LOOSE_CASES + `test_round_half_to_even[square-bfloat16]`)
- xfail_expected: 44, all mapped to refinements: R1 8, R2 4, R4 19, R5 13
- invalid_skipped: 0 (no golden case pins an INVALID int32 × float-only cell)
- supported_fail: 0
- xpass_drift: 0
- xfail_wrong_mode: 0
- no_axes_found: 1, `test_regression.py::test_invalid_call_raises_value_error` (non-registry). **Harness artifact,
  not an op failure.** Under `eval_test_runner.sh` (`EVAL_CAPTURE_L1=1`), `eval/l1_profiling.py` raises
  `L1ProfilingError: peak_total=0` because every call in that test correctly raises `ValueError` before any
  allocation. The test's only tensors are DRAM inputs, so there is no L1 allocation to capture. The test **passes**
  on its own (`scripts/run_safe_pytest.sh --dev …::test_invalid_call_raises_value_error` → 1 passed). The op must not
  allocate for invalid calls, so this cannot be fixed in the op. It is reported for the eval-harness owners: exempt
  tests with no successful graded dispatch from L1 capture. It will stay at `no_axes_found = 1` in every phase.

Acceptance (`test_aten_unary.py`): 346 passed (`--dev`). Precision baseline: 16 measured, 174 skipped (not yet
supported).

## Performance (measured at verification; Blackhole p150b, DEVICE KERNEL DURATION, median of 3)

| Cell | Tiles (per core) | Measured | Note |
|---|---|---|---|
| neg (1,16,128,64) bf16 | 128 (1–2) | 1.97 µs | matches the implementer's 1965 ns |
| square (1,128,3072) bf16 | 384 (3–4) | 5.08 µs | implementer measured 4.78 µs, so run-to-run variance is about 6% |
| square (4,8,128,256) bf16 | 1024 (9–10) | 10.52 µs | 2 blocks/core |
| square (1,128,1024) f32 (direct dispatch) | 128 | 2.98 µs | R1 cell, already correct |
| **square (1,128,16,128) f32**, whole-tile path (direct dispatch, padding not zeroed) | 512 (4–5) | **11.69 µs (~15.8k cycles @ 1350 MHz)** | Perf-1 target before R2. Compute-stubbed floor: **10.85 µs** (4 MiB in 10.85 µs ≈ 387 GB/s). Stock `ttnn.square`: 11.60 µs. Prompt target ≤ 9.17 µs (12380 cycles), which whole-tile reads cannot reach. Reading only faces 0–1 (3 MiB) at the same 387 GB/s is ~8.1 µs |

Classification: data-movement bound at every Phase-0 shape. Compute adds 5–30%, mostly the pipeline tail; see the
implementer's ablation table in `changelog.md`.

## TARGET − SUPPORTED coverage

| Axis | Missing value(s) | Where |
|---|---|---|
| dtype | float32, int32 | Refinement 1 |
| alignment | non_aligned | Refinement 2 |
| op | rsqrt, sqrt, reciprocal, exp, sigmoid, silu | Refinement 4 |
| op | cos, sin, tanh, gelu_tanh, gelu, erf, log | Refinement 5 |
| layout | — | TARGET is TILE only |

int32 × the 13 float-only ops is covered by INVALID. No value is omitted.

## Recommendations

- **Queue order.** R1 (dtype) and R2 (non_aligned) together land the full config of perf target 1
  (`square (1,128,16,128) f32`: f32 + non_aligned + the fixed HiFi4 / fp32-DEST config), which R3 optimizes. R2 must
  build the design's face-granular edge reads: whole-tile reads cannot meet R3's gate (measured above).
- **Grouping vs the prompt's R1–R7.** float32 alone is a zero-kernel-change SUPPORTED widening (probe), so it is
  bundled with int32 into one dtype refinement. The prompt's R3+R4 and R5+R6 op groups are bundled pairwise (each op
  is an independent compute variant). The prompt's Qwen3 order is kept within that grouping.
- **bf16 rounding cost (compute-bound ops).** The `SfpuOp → Typecast<F32,F16_b>` chain re-issues both SFPU inits on
  every tile (both program ADDR_MOD_6) and costs a second SFPU pass: about 700 ns exposed for square bf16 at
  1–2 tiles/core. That is noise for DRAM-bound ops, but it is R7's first lever for silu bf16: fuse the rounding into
  the op's SFPU loop so one element's init can be hoisted.
- **Grid synchronization lamp.** At ≤ 2 tiles/core (rsqrt column 128 tiles, exp f32 256 tiles), `split_work_to_cores`
  over all 110 cores is unchanged in busiest-core load but pays launch and setup on every core. Measure it in R6.
- **No compute_kernel_config.** The prompt fixes the compute config (fp32 DEST, HiFi4, approx off). The
  `/numeric-formats-metal` step that exposes `compute_kernel_config` must not be applied (repeated in R1's notes).
