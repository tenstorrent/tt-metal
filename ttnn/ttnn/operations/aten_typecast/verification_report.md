# Verification Report: aten_typecast

Phase 0 checked on 2026-12-03, Blackhole p150b (11×10 compute grid). Phase 0 supports `src`, `dst` ∈ {float32,
bfloat16}, layout TILE, and alignment tile_aligned or non_aligned. The implementation is regime `stream_convert` from
`op_design.md`: contiguous ranges of the flattened tile axis, one reader / compute / writer binary over the whole core
set, and the recipes `copy` and `rne_bf16`.

## Code Review

### Fixed in place

| # | Finding | Fix |
|---|---------|-----|
| 1 | **The recipe ids were written in two places** (DRY). The host's `RECIPE_COPY = 0` / `RECIPE_RNE_BF16 = 1` were repeated as literals in the compute kernel's `namespace recipe { COPY = 0; RNE_BF16 = 1; }`, with only a "keep in sync" comment holding them together. Swapping two ids, or adding a recipe on one side only, would have compiled cleanly and run the wrong conversion. R1–R4 add about ten recipes, so this would get worse. | The host table `_RECIPE_IDS` is now the only definition. `create_program_descriptor` passes every id to the compute kernel as a named compile-time arg `recipe_<name>` (`_recipe_named_ct_args()`). The kernel reads them with `get_named_compile_time_arg_val("recipe_<name>")` and writes no numbers. A host-side assert keeps the ids distinct. The selected id is still positional CT arg 2. Acceptance 65/65 and golden 8/8 still pass afterwards. |
| 2 | **The perf driver timed cells of 32 tiles or fewer.** `test_aten_typecast_perf.py` timed the decode shapes `(1, 1, 1024)` (32 tiles) and `(1, 1, 16, 128)` (4 tiles). `eval/prompts/perf_rules.txt` overrides that: such cells only have to pass the golden suite. | Removed them from `PERF_SHAPES`, with a comment citing the rule. The driver now times `(1, 128, 3072)`, `(1, 128, 1024)` and `(1, 1, 2048, 2048)`. |
| 3 | **The perf driver's docstring told users to pass `--no-py-zones`.** This checkout's `run_safe_pytest.sh` does not accept that flag, and a profiled run with it silently produces no CSV. The implementer logged this as friction. | The docstring now says to run with `--profile` only. |

### Checked and found correct (no change)

- **Prompt `## Rules`** (`eval/prompts/aten_typecast.txt`). Every MUST holds for the Phase 0 surface:
  - **One program per call.** `aten_typecast` calls `validate()`, allocates the output, then makes exactly one `ttnn.generic_op`, also for `src == dst`. No other ttnn op is called.
  - **Ties go to even.** `rne_bf16` is `Typecast<Float32, Float16_b>` → `calculate_typecast_fp32_to_fp16b` (`ckernel_sfpu_typecast.h:265-280`). It does an integer round-to-nearest-even (`+0x7FFF + lsb`, then `&0xFFFF0000`) and stores fp32, so the Float16_b pack is exact. `test_round_half_to_even[float32-bfloat16]` passes, including the tie past bfloat16's largest value, which goes to ±inf.
  - **Exact values.** See the precision baseline below.
  - **Output.** x's shape, holder(dst), TILE, `memory_config` placement, and always a new buffer (`test_copy_is_a_new_buffer`).
- **Design conformance.**
  - Algorithm, pipeline, RISC ownership, work split and grid match `op_design.md`.
  - The grid is filled: (1, 128, 3072) runs on 96 cores at 4 tiles each, and (1, 1, 2048, 2048) on 108 cores at 38 tiles each.
  - Reads go on NoC0 (NCRISC) and writes on NoC1 (BRISC), with the core order row-wise.
- **Blocking-model fidelity.**
  - The knobs `MIN_TILES_PER_CORE`, `BLOCK_TILES_CAP` and `BUFFER_DEPTH_BLOCKS` are host constants, each defined once in `aten_typecast_program_descriptor.py`.
  - `block_tiles`, `num_blocks`, the CB page counts and `num_cores` are all derived from them in `plan_work()`. `block_tiles` reaches all three kernels as one runtime arg.
  - No CB scales with an unbounded op dimension. Overriding the knobs (the opt-in knob-sweep test) changes the block, the depth and the core count with no code edit, and stays exact.
- **Block expression.**
  - The reader reserves a block, issues all of the block's page reads, waits on one barrier, then pushes the block.
  - Compute makes one chain call per block (wait `Upfront`, pop `AtEnd`).
  - The writer waits for a block, issues all of its writes, waits once for the writes to flush, then pops the block. There is one write barrier at the end.
  - No kernel handshakes per tile. The short final block narrows only the NoC transfers, and the CB quantum stays `block_tiles`, so the ring closes correctly.
- **Helper usage.** `convert_block` uses `compute_kernel_lib::copy<>` and `typecast<>`. No `kernel_lib` dataflow helper streams TensorAccessor pages into or out of a CB: `grep` finds no `noc_async_read_page` / `noc_async_write_page` in `kernel_lib/`. So the raw reader and writer are the sanctioned choice the design records. There is no inter-core communication, so the mcast helper does not apply.
- **Correctness hygiene.**
  - Each CB's push count equals its wait count, because all three kernels take `num_blocks` and `block_tiles` from the same host values.
  - The kernels use `TensorAccessor`, `void kernel_main()`, and `api/dataflow/dataflow_api.h`.
  - `UnpackToDestFp32` is set on `cb_input_tiles` for Float32 input. Int32 is already wired for R1.
- **Broadcast.** Not applicable: the op has a single operand.

### Deferred (needs architectural rework)

None. The perf headroom I measured is filed as refinements 3 and 5, not deferred here.

## Registry Conformance

- **`INPUT_TAGGERS`.** `{"alignment": tag_alignment}`, with signature `(inputs, axes)`. A rank-1 `(W,)` counts as `(1, W)`, and the output spelling is `non_aligned`, as the prompt requires.
- **`SUPPORTED`.** Declares `src`, `dst`, `layout` and `alignment`, which are every axis that `validate()` and the tagger produce.
- **`EXCLUSIONS`.** `[]`.
- **`validate()` order.** `ValueError` for an unknown `src` / `dst` or a wrong holder, then `UnsupportedAxisValue` (SUPPORTED, per axis), then `ExcludedCell`. The entry point calls `validate()` first.
- **No `INVALID` symbol in the op file** (confirmed).
- **No auto-fixes needed.** `xpass_drift` is 0.
- **INVALID audit** (`eval/golden_tests/aten_typecast/feature_spec.py`). `INVALID = []`, which is correct: torch defines all 81 `(src, dst)` pairs, and the copies (same holder, every value kept) are cases, not impossibilities.
  - There are no cross-tensor couplings, because the op has a single tensor.
  - The canonical bf8b + ROW_MAJOR entry does not apply: `bfloat8_b` is not in TARGET, and TARGET's layout is TILE only.
  - The op is not norm-like, so it needs no no-weight canonicalization.
  - Nothing to report upstream.

## L1 Ledger Audit

The audit covers `l1_ledger.md` against the CBs `create_program_descriptor` actually declares.

1. **Currency.** Both rows match the code. `cb_input_tiles` is `cb_depth_blocks * block_tiles * x.buffer_page_size()` and `cb_output_tiles` is `cb_depth_blocks * block_tiles * out.buffer_page_size()`, and there are no other CBs. My change (named CT args) touched no CB.
2. **Capacity vs. live set.**
   - *Over:* none. The capacity is one block, or two when a core owns 2 or more blocks (the double-buffer slot, a recorded pipelining decision).
   - *Under:* none. Both CBs span `tile` by `block_tiles × cb_depth_blocks` and scale with it. `batch`, `tile_row` and `tile_col` are folded into `tile`, and `element` spans the whole page.
3. **Page format vs. DEST width.** `fp32_dest_acc_en = True`.
   - The Float16_b `cb_input_tiles` page is the DRAM input ABI. It widens exactly into fp32 DEST.
   - The Float16_b `cb_output_tiles` page is the DRAM output ABI. Every recipe makes the DEST value bf16-exact before the pack (`rne_bf16` masks the low 16 bits), so nothing is truncated.
   - Both are concrete mechanism reasons, so there is no finding.
4. **Disjoint lifetimes.** None. The two CBs are live at the same time (compute reads block *b* in one while packing block *b* into the other), and their formats differ. The "Shares with / why not" column says this.
5. **Bounds.** `block_tiles ≤ BLOCK_TILES_CAP = 32`, `cb_depth_blocks ≤ 2`, and the page sizes are 2048 or 4096. The total is in closed form: `cb_depth_blocks · block_tiles · (in_page + out_page) ≤ 512 KiB`.
6. **Data-movement budget.**
   - `x` and `out` each cross DRAM once, with 0 cross-core traffic. This matches the code.
   - The cheapest-traffic split (contiguous ranges of `tile`) is the implemented one, and no deferred split saves traffic.
   - The regimes `dm_copy` and `sharded_zero_copy` are `deferred` with positive reasons: torch-tt skips the copy pairs, and TARGET has no `memory_layout` axis.
7. **Block-size defaults.** These held. Work is spread over the grid first (the fewest cores that reach the full-grid makespan), then each core takes the coarsest block that fits (its whole assignment, up to the 32-tile L1 cap).

   No departure was justified by the budget solve. The knob sweep below confirms the defaults by measurement: finer blocks are slower with the Phase 0 reader, and the cap is flat from 8 to 64 tiles at 4096 tiles.

**Per-core footprint:** `L1 = cb_depth_blocks · block_tiles · (in_page + out_page)`. `block_tiles` scales with `BLOCK_TILES_CAP` (and with `tiles_per_core` below the cap), `cb_depth_blocks` with `BUFFER_DEPTH_BLOCKS`, and the page sum with the `(src, dst)` holders (4, 6 or 8 KiB).

At the target shapes this is 24 KiB for (1, 128, 3072) bf16 → f32 and 12 KiB for (1, 128, 1024) f32 → bf16. L1 has ample headroom: R3's deeper or finer pipelining has more than 1 MB to spend.

**Disposition.** There are no ledger findings, so nothing is folded into a refinement.

## Precision Baseline

`tests/ttnn/unit_tests/operations/aten_typecast/test_aten_typecast_precision_baseline.py` covers 4 shapes × 4 supported pairs × 2 input distributions. The distributions are `randn`, and `wide` (randn × 2^U[−40, 40], every binade). Metrics:

- PCC via `comp_pcc`, and max abs error via `comp_allclose`.
- Relative RMS = RMS error / std(reference).
- ULP: the maximum bit distance in dst's holder, on the integer line ordered like the values.
- The got/true ratio `r = actual / expected` over the finite, non-zero reference elements.

| Shape | Pairs × dists | PCC | Max Abs Err | Mean Abs Err | Relative RMS Err | Max ULP | ratio p5 / median / p95 |
|-------|---------------|-----|-------------|--------------|------------------|---------|-------------------------|
| (1, 1, 32, 32) | 4 × 2 | 1.0 | 0 | 0 | 0 | 0 | 1.0 / 1.0 / 1.0 |
| (1, 1, 16, 128) (non_aligned) | 4 × 2 | 1.0 | 0 | 0 | 0 | 0 | 1.0 / 1.0 / 1.0 |
| (1, 128, 1024) | 4 × 2 | 1.0 | 0 | 0 | 0 | 0 | 1.0 / 1.0 / 1.0 |
| (1, 128, 3072) | 4 × 2 | 1.0 | 0 | 0 | 0 | 0 | 1.0 / 1.0 / 1.0 |

**Assessment.** All 32 measurements are bit-exact against torch's `x.to(dst)`, for both copies, the exact bf16 → f32 widening, and the RNE f32 → bf16 rounding. A ratio of exactly 1.0 rules out any scale or structural bug. The scale-vs-precision triage has nothing to triage: there is no `supported_fail`.

**Recommended tolerances:** exact. The golden check is `helpers.check_exact` (value equality; any NaN matches any NaN; −0.0 == +0.0), and there is no `TOLERANCES` entry. Every later recipe (trunc, i2f, wraps, nonzero, e4m3) must also be exact; a non-zero ULP is a correctness failure, not a tolerance question.

## Verifier CLI Summary

`eval/eval_test_runner.sh eval/golden_tests/aten_typecast/` → `verify_supported`. Artifacts are in `ttnn/ttnn/operations/aten_typecast/verifier_results/` (`verifier_report.json`, `test_results.json`, `test_axes.json`).

- supported_pass: 8. These are the 7 Phase 0 LOOSE_CASES plus `test_round_half_to_even[float32-bfloat16]`.
- xfail_expected: 27. These are the R1 (5 golden + 4 numerics), R2 (9 golden + 4 numerics) and R3/float8 (4 golden + 1 numerics) cells. Every one is covered by refinement 1, 2 or 4 in `op_requirements.md`.
- invalid_skipped: 0. INVALID is empty.
- supported_fail: 0
- xpass_drift: 0
- xfail_wrong_mode: 0

Acceptance and unit tests (`scripts/run_safe_pytest.sh --dev`): 103 passed. That is 65 acceptance, 32 precision baseline and 6 perf-driver cases. The opt-in knob sweep adds 44 more cases; when enabled they all pass exactly under `--dev`, and they exercise multi-block cores, depth 2 and ragged tails.

### TARGET − SUPPORTED coverage

| Axis | Missing value | Where it goes |
|------|---------------|---------------|
| `src`, `dst` | `int32` | Refinement 1 |
| `src`, `dst` | `int64`, `int16`, `int8`, `uint8`, `bool` | Refinement 2 |
| `src`, `dst` | `float8_e4m3fn` | Refinement 4 |
| `layout` | — | complete (TILE) |
| `alignment` | — | complete |

## Performance measurements (device kernel duration, Tracy, BH p150b, production mode)

**Baseline (Phase 0 knobs).** I re-measured it, and it agrees with the implementer's changelog within 2%:

| Shape | tiles | cores | bf16 → f32 | f32 → bf16 | Target (prompt) | SOL @ 446–512 GB/s |
|-------|-------|-------|-----------|-----------|-----------------|--------------------|
| (1, 128, 3072) | 384 | 96 | 8.32 µs | 7.63 µs | ≤ 6.9 µs | 4.6–5.3 µs |
| (1, 128, 1024) | 128 | 64 | 3.21 µs | 3.17 µs | < stock 3.11 / 3.19 µs | 1.5–1.8 µs |
| (1, 1, 2048, 2048) | 4096 | 108 | 71.0 µs | 60.7 µs | — | 49–56 µs |

**Where the time goes**, at (1, 128, 3072). The first number is the per-RISC kernel span, the second the op-level kernel time.

| Direction | Reader (NCRISC) | Compute pack (TRISC2) | Writer (BRISC) | Kernel time |
|-----------|-----------------|-----------------------|----------------|-------------|
| bf16 → f32 | 3.28 µs | 3.50 µs | 8.30 µs | 8.32 µs |
| f32 → bf16 | 5.64 µs | 7.12 µs | 7.63 µs | 7.63 µs |

Each core owns one block, so read, convert and write run in sequence. In bf16 → f32 the writer starts only after the whole block is packed, and then writes 16 KiB of fp32 output per core.

**Knob-only sweep** (`test_aten_typecast_knob_sweep.py`, opt-in; two profiled runs each, µs). Cases with identical effective configs differ by up to about 5% within a run, so differences under about 5% are noise here.

| Knobs (min tiles/core, block cap, depth) | 3072 bf16→f32 | 3072 f32→bf16 | 1024 bf16→f32 | 1024 f32→bf16 |
|------------------------------------------|---------------|---------------|---------------|---------------|
| 1, 32, 2 (Phase 0) | 8.36 | 7.55 | 3.11 | 3.16–3.51 |
| 1, 2, 2 | 8.87 | 9.16 | 3.16 | 3.16 |
| 1, 1, 2 | 9.71 | 12.33 | 3.39 | 3.29 |
| 4, 32, 2 (fewer cores at 1024) | 8.20 | 7.52 | 3.71 | 4.11 |
| 8, 32, 2 | 8.17 | 8.64 | 3.95 | 5.70 |
| 8, 2, 2 | 9.14 | 9.92 | 3.44 | 5.14 |

| Knobs at (1, 1, 2048, 2048) | bf16→f32 | f32→bf16 |
|-----------------------------|----------|----------|
| cap 32, depth 2 (Phase 0) | 71.1 | 61.7 |
| cap 8 / 16 / 64, depth 2 | 69.5 / 70.6 / 70.5 | 58.9 / 62.6 / 66.0 |
| cap 8 / 16, depth 3 | 70.2 / 70.5 | 60.3 / 62.3 |

**Reading.**

- **No knob-only turn reaches the prefill target.**
  - Finer blocks are slower. With the Phase 0 reader, every block retires its reads on one barrier before the next block is reserved, so smaller blocks only add barriers.
  - Fewer cores are slower at 128 tiles.
  - The lever for refinement 3 is therefore a kernel change: issue all reads up front with per-block transaction-ID barriers, and push the output per DEST group so the writer overlaps.
- **At 4096 tiles the block-cap and depth knobs give no real win.** Every setting is within ±5% of Phase 0, except cap 64, which is about 7% slower for f32 → bf16. The writer is the bottleneck in bf16 → f32: BRISC 71.0 µs against NCRISC 30.1 µs, with fp32 output written at about 236 GB/s. That is refinement 5's region.

## Recommendations

- **Queue order.**
  1. R1 int32
  2. R2 narrow ints + bool
  3. R3 perf: prefill bf16 ↔ f32
  4. R4 float8_e4m3fn
  5. R5 perf: large tensors

  R1 → R2 → R4 is a true dependency chain. SUPPORTED is checked per axis, so adding a value to `src` / `dst` claims every pair it forms with values already supported. R2's float → narrow-int pairs need R1's `trunc`, and its int → float pairs need R1's `i2f`. R4's `int32 → float8` needs `i2f`, and its `float8 → int8` needs R2's `wrap8`.
- **A per-axis SUPPORTED claims the full square.** After R1 it claims {f32, bf16, int32}², 9 pairs. After R2 it claims 64 pairs, and after R4 all 81. The golden suite samples only 25 of them. Each generality refinement's acceptance test must therefore cover every pair its SUPPORTED change implies, exactly, on at least one aligned and one non-aligned shape. Use the design's recipe table (`op_design.md` → convert_block recipes) as the checklist.
- **R1 risk to watch.** `i2f` + `rne_bf16` puts two SFPU typecasts in one chain. Their inits program the same LREGs (`ckernel_sfpu_typecast.h:599-605`), so the chain must re-emit each element's init. Never use `Typecast<Int32, Float16_b>`: it rounds ties away from zero, which violates the prompt's MUST rule.
- **A possible later perf lever (needs proof first).** The prompt notes that stock `ttnn.typecast` gets RNE for normal values from the packer's Float32 → Float16_b path. If the packer is shown to be RNE on the regression ties, including the tie to ±inf, the `rne_bf16` SFPU step could be dropped. That would save the compute time visible in f32 → bf16 (the math thread finishes about 1.4 µs after the reads at (1, 128, 3072)).

  The design's risk table currently forbids relying on the packer. Only `test_round_half_to_even[float32-bfloat16]` can settle the question, and I would treat it as R3's last lever, not its first.
- **After R4, measure the SFPU-heavy recipes** (e4m3, `i2f`+`rne_bf16`, trunc+wrap) at the 192-tile `_GRID` shape and the prefill shapes. If compute becomes the long pole there, file a measured perf refinement then. There is no number yet, so it is not queued.
- **Edge case, not in TARGET.** An input whose padded shape exceeds tile rounding (a hand-padded tensor) gives a different page count for `out`. The descriptor's `assert` would then fire as an `AssertionError`, not a `ValueError`. It is unreachable from torch-tt and the golden suite.
