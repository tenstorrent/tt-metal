# Changelog: aten_typecast

## Phase 0 — Core Implementation (stream_convert, float32 / bfloat16 square)
- **Date**: 2026-12-03
- **What was done**: Initial implementation via incremental pipeline (planner → implementer → verifier).
  - **Regime.** `stream_convert`, as designed in `op_design.md`: contiguous ranges of the flattened tile axis over the
    fewest cores that reach the full-grid makespan, with one reader / compute / writer binary over the whole core set
    and every per-core value a runtime arg.
  - **Knobs.** `MIN_TILES_PER_CORE = 1`, `BLOCK_TILES_CAP = 32`, `BUFFER_DEPTH_BLOCKS = 2`, each a single source in
    `aten_typecast_program_descriptor.py`.
  - **Recipes.** `copy` (`compute_kernel_lib::copy`) and `rne_bf16` (`compute_kernel_lib::typecast` →
    `Typecast<Float32, Float16_b>`), with fp32 DEST and `UnpackToDestFp32` on `cb_input_tiles` for Float32 input.
  - **CBs.** The inventory and sizes are exactly the planner's `l1_ledger.md`.
- **SUPPORTED at Phase 0**: src=[float32, bfloat16], dst=[float32, bfloat16], layout=[TILE],
  alignment=[tile_aligned, non_aligned].
- **Accuracy achieved**: exact. PCC=1.0, max_abs_err=0, mean_abs_err=0, relative rms_err=0, max ULP=0, and got/true
  ratio 1.0 / 1.0 / 1.0 (p5 / median / p95). Measured over 32 combinations (4 shapes × 4 pairs × 2 input
  distributions) by `test_aten_typecast_precision_baseline.py`.
- **Golden suite at Phase 0**: 8 / 35 cells passing. `supported_pass` 8, `xfail_expected` 27, and `supported_fail` /
  `xpass_drift` / `xfail_wrong_mode` all 0 (`verifier_results/verifier_report.json`).
- **Issues encountered**: no drift. The verifier fixed three code-review items:
  - **Recipe ids defined once.** They live only in the host table `_RECIPE_IDS`, passed as named compile-time args.
    The compute kernel no longer restates the numbers.
  - **Perf driver shapes.** The driver no longer times cells of 32 tiles or fewer, per `perf_rules.txt`.
  - **Perf driver docstring.** It no longer recommends the `--no-py-zones` flag, which this checkout's script does not
    accept.
- **Tests added**:
  - `test_aten_typecast.py` (acceptance, 65) and `test_aten_typecast_perf.py` (perf driver), from the implementer;
  - `test_aten_typecast_precision_baseline.py` (32) and `test_aten_typecast_knob_sweep.py` (opt-in perf / knob
    driver, 44 cases, exact), from the verifier.

### Baseline device kernel time (Phase 0 knobs)

Measured on Blackhole p150b (11×10 compute grid) with `scripts/run_safe_pytest.sh --profile
tests/ttnn/unit_tests/operations/aten_typecast/test_aten_typecast_perf.py`, reading `DEVICE KERNEL DURATION [ns]`.
"Stock" means the `ttnn.typecast` numbers quoted in `eval/prompts/aten_typecast.txt`. The implementer measured first;
the verifier re-measured and agrees within 2%.

| Shape | tiles | cores | bf16 → f32 (impl. / verif.) | f32 → bf16 (impl. / verif.) | stock (bf16 → f32 / f32 → bf16) | SOL @ 446–512 GB/s |
|-------|-------|-------|-----------------------------|-----------------------------|----------------------------------|--------------------|
| (1, 128, 3072) | 384 | 96 | 8.45 / 8.32 µs | 7.76 / 7.63 µs | 7.69 / 8.20 µs | 4.6–5.3 µs (target ≤ 6.9 µs) |
| (1, 128, 1024) | 128 | 64 | 3.17 / 3.21 µs | 3.15 / 3.17 µs | 3.11 / 3.19 µs | 1.5–1.8 µs (target < stock) |
| (1, 1, 2048, 2048) | 4096 | 108 | 71.6 / 71.0 µs | 61.3 / 60.7 µs | — | 49–56 µs |

The decode shapes `(1, 1, 1024)` (32 tiles) and `(1, 1, 16, 128)` (4 tiles) are 32 tiles or fewer. Under
`eval/prompts/perf_rules.txt` they only have to pass the golden suite, so they are no longer timed.

**Gap at the prefill gate shape `(1, 128, 3072)`**: 1.11–1.21× of the 6.9 µs target.

**Classification** (verifier; tables in `verification_report.md` → Performance):
- With one block per core, read → convert → write run in sequence, and the writer is the long pole (bf16 → f32: BRISC
  8.30 µs against NCRISC 3.28 µs).
- Knob-only turns do not close the gap. Finer blocks are slower with the per-block-barrier reader, and fewer cores are
  slower at 128 tiles.
- Kernel-level overlap is Refinement 3. The large-tensor write / read path is Refinement 5.

## Refinement 1 — int32 source and destination
- **Date**: 2026-12-03
- **What was done**: `"int32"` added to `SUPPORTED["src"]` and `SUPPORTED["dst"]`, claiming the
  {float32, bfloat16, int32}² square (9 pairs). Recipe-only work on the existing `convert_block` slot: same CBs, same
  block structure (one chain call per block), same work split, no new kernel file or descriptor branch.
  - **Reused**: the `copy` recipe for int32 → int32 (raw Int32 bits reach DEST through the `UnpackToDestFp32` tag that
    Phase 0 already set for Int32 input; the Int32 pack writes them back); the `compute_kernel_lib::typecast<>` call
    (formats derived from the bound CBs) for `trunc` (`Typecast<Float32 | Float16_b, Int32>`) and `i2f`
    (`Typecast<Int32, Float32>`); the host `_RECIPE_IDS` → named-CT-arg mechanism; the CB formats (holder-derived) and
    the compute config, unchanged.
  - **Added**: recipe ids `trunc` (2), `i2f` (3), `i2f_rne_bf16` (4) in `_RECIPE_IDS`, five `_RECIPE` table entries,
    and three `if constexpr` branches. `i2f_rne_bf16` is one `eltwise_chain(CopyTile, Typecast<Int32, Float32>,
    Typecast<Float32, Float16_b>, PackTile)`: torch's two roundings, never the single ties-away
    `Typecast<Int32, Float16_b>`. The two Typecast types make the chain's SFPU cohort non-uniform
    (`chain_sfpu_inits_uniform` is false), so the chain re-emits each element's init per DEST group instead of
    hoisting; both inits program LREG12, so a hoisted init would break the first element.
  - **Guard**: the compute kernel now `static_assert`s each recipe against the bound CB formats (e.g. `i2f` ⇒
    Int32 → Float32), so a host table entry that maps a pair to the wrong recipe fails to compile instead of
    converting silently. The asserts are top-level implications: `kernel_main` is not a template, so a
    `static_assert` in a discarded `if constexpr` branch still fires (found on the first compile).
- **Accuracy achieved**: exact on all 9 pairs (0 differing elements, so PCC = 1.0 and relative RMS = 0), on
  `(1,1,32,32)`, `(1,1,64,128)`, `(1,1,96,64)`, `(2,3,64,512)`, `(1,128,1024)`, `(1,128,3072)`, `(1,1,1024)`,
  `(1,1,16,128)`, `(3,50,200)`, `(1,)` and `(1,1,2048,2048)` (multi-block cores, ragged tail). Also exact: int32 →
  bfloat16 ties and two-rounding cases (257 → 256, 2^24 + 2^16 + 1 → 2^24), int32 → float32 ties above 2^24,
  float → int32 truncation of ± fractions and ±2^31 boundaries, and int32 → int32 at ±2^31 and float-NaN/inf bit
  patterns. Each of these runs on two tiles and on `(1,1,1024,1024)` (~10 tiles per core, 3 DEST groups per block),
  which exercises the per-group init re-emission.
- **Golden test progress**: 13 / 35 passing (Phase 0's 8 + this refinement's 5 `test_op_loose` cells), plus the 4 R1
  `test_regression.py` items (`test_round_half_to_even[int32-bfloat16]`, `[int32-float32]`,
  `test_to_integer[float32-int32]`, `[bfloat16-int32]`). Targeted slice (`-k "int32 or 1x128x3072 or
  test_round_half_to_even"`): 11 passed, 5 xfailed (int32 with an R2 / R4 dtype on the other side, refused with
  `UnsupportedAxisValue`), 0 failed.
- **Device kernel time** (`--profile`, one fresh run each, Blackhole p150b) at `(2, 3, 64, 512)` (192 tiles), recorded
  as the "one R1 recipe" baseline of the R3 / R5 guard set:

  | Pair (recipe) | Device kernel | BRISC (writer) | NCRISC (reader) | TRISC1 (math) |
  |---------------|---------------|----------------|-----------------|---------------|
  | float32 → int32 (`trunc`) | 4.94 µs | 4.94 µs | 2.66 µs | 3.68 µs |
  | bfloat16 → int32 (`trunc`) | 5.10 µs | 5.10 µs | 1.67 µs | 2.60 µs |
  | int32 → float32 (`i2f`) | 4.58 µs | 4.58 µs | 3.03 µs | 3.52 µs |
  | int32 → bfloat16 (`i2f` + `rne_bf16`) | 4.11 µs | 4.11 µs | 2.61 µs | 3.68 µs |
  | int32 → int32 (`copy`) | 4.63 µs | 4.63 µs | 3.23 µs | 3.40 µs |

  The writer is the long pole on every pair, as in Phase 0 (R3 / R5 own that). The two-Typecast chain with per-group
  re-init is not on the critical path: its math thread (3.68 µs) is below its writer (4.11 µs), and the SFPU recipes
  cost the math thread little over the plain copy (3.40 µs).
- **Issues encountered**: one free compile failure (the discarded-branch `static_assert`s, above). No device failures.
- **Tests added**:
  - `test_aten_typecast.py`: the value test now covers all 9 pairs × 11 shapes, with int-appropriate inputs
    (`make_input`; float32 / bfloat16 → float pairs keep their Phase 0 inputs). New tests:
    `test_int32_to_bfloat16_rounds_twice_half_to_even`, `test_int32_to_float32_rounds_half_to_even`,
    `test_float_to_int32_truncates_toward_zero` and `test_int32_copy_keeps_raw_bits`, each on two tiles and on a
    multi-DEST-group shape. int32 was added to `test_copy_is_a_new_buffer`, and int32 → bfloat16 to
    `test_memory_config_l1_interleaved`. 129 passed, 3 skipped (the refusal items for pairs that are now supported).
  - `test_aten_typecast_perf.py`: `test_aten_typecast_perf_int32` (the 5 R1 pairs at `(2, 3, 64, 512)`).
  - `test_aten_typecast_precision_baseline.py` is unchanged (float pairs only), 32 / 32 exact.

## Refinement queue

See `op_requirements.md`:
1. R1: int32
2. R2: int64 / int16 / int8 / uint8 / bool
3. R3: perf, prefill bf16 ↔ f32
4. R4: float8_e4m3fn
5. R5: perf, large tensors
