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

## Refinement 2 — int64, int16, int8, uint8 and bool
- Date: 2026-12-03
- What was done: `"int64"`, `"int16"`, `"int8"`, `"uint8"` and `"bool"` added to `SUPPORTED["src"]` and
  `SUPPORTED["dst"]`, claiming the 64-pair square over {float32, bfloat16, bool, int64, int32, int16, int8, uint8}.
  Recipe-only work on the existing `convert_block` slot: same two CBs, same block structure (one chain call per block),
  same work split, same descriptor branch; no new holder (every new dtype sits in INT32 or BFLOAT16).
  - **Reused**: the recipes `copy` (same-holder pairs that keep every value: int64 ↔ int32, int8 → int16, bool →
    bfloat16 / float32 / bool, …), `trunc` (float → int64, bool → every integer), `i2f` and `i2f_rne_bf16` (every
    integer → float32 / bfloat16); the `_RECIPE_IDS` → named-CT-arg mechanism; the `CopyTile` / `PackTile` chain
    shape of R1's `i2f_rne_bf16`; the holder-derived CB formats and the compute config (unchanged).
  - **Added**: recipe ids `wrap16`, `wrap8`, `wrapu8`, `trunc_wrap16`, `trunc_wrap8`, `trunc_wrapu8`, `nonzero_f`,
    `nonzero_i` (5–12). The `(src, dst) → recipe` table is now derived by one rule function, `_recipe_name`, over the
    8 dtypes (it reproduces `op_design.md`'s recipe table cell for cell; `src` only picks a `copy` when its range fits
    dst's, never changing a result). Three custom DEST-only chain elements in the new
    `kernels/aten_typecast_elements.hpp`, each deriving `compute_kernel_lib::UnaryOp` and called through
    `SFPU_UNARY_CALL` on a small SFPI function:
    - `WrapInt<Bits, Signed>`: two's-complement narrowing in one SFPU pass, `((v & (2^b − 1)) ^ 2^(b−1)) − 2^(b−1)`
      (signed) or `v & 0xFF` (unsigned), on I32. The shift / bitwise LLK APIs would need 2–3 elements (passes); the
      xor/sub form needs no arithmetic right shift, so it is not Blackhole-only.
    - `NonzeroFloat`: F32 load, `(bits & 0x7FFFFFFF) != 0` as an integer test, F32 store of 1.0 / 0.0: NaN → True,
      −0.0 → False, as torch (`Nez<>` rejected per the design).
    - `NonzeroInt`: I32 load, `v != 0`, F32 store of 1.0 / 0.0 (`nez_tile_int32` writes integer 1 and would need an
      extra i2f pass).
  - **Chains**: `wrap*` / `nonzero_*` are `CopyTile → element → PackTile` (uniform SFPU cohort, init hoisted per
    chain call); `trunc_wrap*` is `CopyTile → Typecast<Float32 | Float16_b, Int32> → WrapInt → PackTile` (two SFPU
    types: the chain re-emits each init right before its element per DEST group; `Typecast` stores INT32, `WrapInt`
    loads INT32).
  - **Guard**: the kernel's per-recipe `static_assert`s now cover every recipe, `copy` included (same format or the
    exact Float16_b → Float32 widening).
- Accuracy achieved: exact on all 64 pairs (0 differing elements, so PCC = 1.0 and relative RMS = 0). The 55 new pairs
  run on `(2, 3, 64, 512)` (aligned), `(3, 50, 200)` (non-aligned, partial tiles on both dims) and `(1,)` (rank 1); one
  pair per new recipe also on `(1, 1, 2048, 2048)` (two blocks per core, several DEST groups each, ragged tail). Edge
  sets, each on two tiles and on `(1, 1, 1024, 1024)` (several DEST groups per block): int32 / int64 → int16 / int8 /
  uint8 wraparound at every boundary (±2^31, 0x12345678, 0x7FFF8080, …); every int8 / uint8 value (and an int16 sweep)
  into the other narrow types; float32 / bfloat16 → int16 / int8 / uint8 / int64 truncation at the type limits and on
  negative fractions; float → bool on NaN (quiet, negative, signaling), ±inf, ±0.0, the smallest normal and float32
  subnormals; integer → bool on 0, ±1, ±2^31 and float-subnormal-looking bit patterns; bool → all 8 dtypes.
- Golden test progress: 30 / 35 expected (21 / 25 `test_op_loose` cells, 9 / 10 `test_regression.py` items; the 5
  float8_e4m3fn items stay `xfail_expected` for R4). Targeted slice run (`-k "int16 or int8 or uint8 or int64 or bool
  or 1x128x3072"`): 14 passed (all 9 R2 `test_op_loose` cells, `test_to_integer[int32-int8]` / `[int32-uint8]`,
  `test_bool_and_float8_edges[float32-bool]` / `[bfloat16-bool]`, and the P0 prefill cell), 1 xfailed (float8).
  Acceptance file: 375 passed, 7 skipped (the refusal items for pairs that are now supported), 0 failed.
- Device kernel time (`--profile`, one fresh run each, Blackhole p150b) at `(2, 3, 64, 512)` (192 tiles, 96 cores), the
  "one R2 recipe" baseline of the R3 / R5 guard set:

  | Pair (recipe) | Device kernel | BRISC (writer) | NCRISC (reader) | TRISC0 / TRISC1 |
  |---------------|---------------|----------------|-----------------|-----------------|
  | int32 → int16 (`wrap16`) | 4.62 µs | 4.61 µs | 2.92 µs | 3.46 / 3.17 µs |
  | uint8 → int8 (`wrap8`) | 4.53 µs | 4.53 µs | 3.09 µs | 3.60 / 3.33 µs |
  | float32 → int8 (`trunc` + `wrap8`) | 5.45 µs | 5.44 µs | 2.62 µs | 3.93 / 2.85 µs |
  | bfloat16 → uint8 (`trunc` + `wrapu8`) | 5.28 µs | 5.27 µs | 1.67 µs | 2.78 / 1.80 µs |
  | bfloat16 → bool (`nonzero_f`) | 3.02 µs | 3.02 µs | 1.66 µs | 2.15 / 1.77 µs |
  | int64 → bool (`nonzero_i`) | 3.95 µs | 3.94 µs | 2.96 µs | 3.47 / 3.19 µs |

  The writer is the long pole on every pair, as in Phase 0 and R1 (read → convert → write serialize at one block per
  core; R3 / R5 own that). `wrap16` costs the same as R1's int32 `copy` (4.63 µs). `trunc` + `wrap*` is about 0.2–0.5
  µs above R1's `trunc` (4.94 / 5.10 µs). That is the second SFPU element plus its per-group init, which sits on the
  serialized path while compute and writer do not overlap.
- Issues encountered:
  - My own test-input guard tripped once: `hi + 0.5` rounds past the type limit in bfloat16 / float32. The generator now
    filters after rounding to src. No device failures, hangs or numerical mismatches.
  - **Finding (outside the golden contract, not a follow-up)**: a bfloat16 **subnormal** input is flushed to ±0 by the
    Float16_b unpacker, so bfloat16 → bool gives False where torch gives True. Measured both through srcA (the
    current path) and with `UnpackToDestFp32` on the Float16_b CB: both flush, and both also turn a bfloat16 NaN into
    ±inf, which keeps bool correct (inf ≠ 0). The same unpack behavior is why Phase 0's bfloat16 → float32 / bfloat16
    copies return ±0 for subnormals and ±inf for NaN. Golden inputs never contain bfloat16 subnormals or float NaN
    for float → float, and "bit patterns of subnormals are not required". The lever, if ever wanted: alias
    `cb_input_tiles` as UInt16 for that recipe and test the raw 16 bits in the element. float32 inputs are unaffected
    (raw bits via `UnpackToDestFp32`; float32 subnormals → True is in the acceptance test).
- Tests added:
  - `test_aten_typecast.py`: `test_aten_typecast_r2` (55 pairs × 3 shapes), `test_aten_typecast_r2_multi_block` (10
    pairs, one per new recipe family), `test_int_wraps_at_every_boundary`, `test_narrow_int_every_value`,
    `test_float_to_narrow_int_truncates`, `test_float_to_bool_is_nonzero`, `test_int_to_bool_is_nonzero`,
    `test_bool_to_every_dtype` (each on two tiles and on a multi-DEST-group shape); `make_input` generalized to all 8
    dtypes; `test_copy_is_a_new_buffer` over all 8 dtypes.
  - `test_aten_typecast_perf.py`: `test_aten_typecast_perf_r2` (the 6 pairs above at `(2, 3, 64, 512)`).
  - `probes/probe_*.py`: the bfloat16-subnormal experiments behind the finding above.

## Refinement 3 — Speed up the Qwen3 prefill casts (bfloat16 ↔ float32)
- Date: 2026-12-03
- What was done: a perf refinement; no SUPPORTED change, and the recipe slot is untouched. Every recipe goes through the
  same new pipeline.
  - **Reused**: the two CBs, the `(src, dst)` → recipe table, every chain element list, the contiguous-range work split
    and its row-major core set, and TensorAccessor page I/O.
  - **Added**, in `load_block`, `store_block`, the chain's sync policy and the host plan:
    1. **Transaction-id reader.** The reader keeps `read_depth` blocks in flight, one NoC trid per block (the
       kernel_lib's `set_read_trid` / `async_read_barrier_with_trid`). It retires the oldest block and pushes it. When
       the CB holds the core's whole assignment, every read is issued up front. The landing slot is
       `write_ptr + in_flight` blocks, wrapped (the `trid_double_issue` pattern).
    2. **Compute.** One chain call per core over `num_blocks × block_tiles`, with
       `block_size(block_tiles, FullBlock)` and `PerBlockSize` wait / pop / reserve / push. One block is one DEST
       group, so compute publishes per group and the writer starts after the first block. Init is paid once per core.
    3. **Bank stagger** (`BANK_STAGGER`). Reader and writer walk the same rotated page order:
       `start + (offset + i) % core_tiles`, with offset `((k // (nb / g)) % g)`, `g = gcd(tiles_per_core, nb)`. Without
       it, all 96 cores start on the same two DRAM banks.
    4. **Bank affinity** (`BANK_AFFINITY`, from `BANK_AFFINITY_MIN_TILES = 2` tiles per core). The ranges stay
       contiguous, but a cached greedy permutation gives each range the core of the row-major set nearest (eastward)
       to its banks' DRAM column. Anchors come from `get_optimal_dram_bank_to_logical_worker_assignment`.
    5. **Knobs.** `MIN_BLOCKS_PER_CORE = 4`, `BLOCK_TILES_CAP = 4`, `BUFFER_DEPTH_BLOCKS = 4`, and
       `MIN_TILES_PER_CORE = 1` (kept). New mechanism caps: `DEST_GROUP_TILES = 4` (fp32 half-sync) and
       `MAX_READ_DEPTH = 15`. The L1 worst case drops from 512 KiB to 128 KiB.
  - **How the bottleneck was found.**
    - *Ablation* at (1, 128, 3072) bf16 → f32, pipeline without affinity: all payloads stubbed 0.84 µs; writes alone
      5.83; reads alone 2.67; compute alone 1.11; full 7.17. The fp32 write stream binds.
    - *Per-core writer end times* (raw device log): a 3.5 → 7.1 µs gradient toward cores far from their banks' DRAM
      column. That is NoC1 route congestion, not DRAM; affinity removes it.
    - *f32 → bf16*: fp32 reads alone 4.83; compute alone 2.12 (`rne_bf16` SFPU ≈ 1.3 µs for 4 tiles); full 6.40.
  - **Measured and rejected, or kept as knobs.**
    - *Dual-NoC splitting* of reads and/or writes (`DM_DYNAMIC_NOC`): dynamic mode alone was +50% (7.15 → 10.94 µs)
      and no split beat dedicated NoCs. Removed.
    - *A column-shaped core set* for affinity: −20% device time at (1, 128, 1024), but +1.7 µs per traced call from
      dispatch. The core set stays row-major; affinity only permutes ranges within it.
    - *`MIN_TILES_PER_CORE = 4`*: −22–31% per traced call at 128–192 tiles, but +7–69% device time at (3, 50, 200)
      (fails the guard). Kept at 1; a live knob.
    - *Affinity at one tile per core*: +6% at (3, 50, 200). Gated off below 2 tiles per core.
- Accuracy achieved: exact. Every result is bit-equal to torch (PCC = 1.0, relative RMS = 0) on all 64 pairs and every
  acceptance shape. The acceptance and precision files: 407 passed, 7 skipped (the refusal items for supported pairs, as
  before).
- Device kernel time (Tracy `DEVICE KERNEL DURATION`, BH p150b, production mode, two runs each, µs; Phase 0 re-measured
  this session):

  | Shape | Direction | Phase 0 | R3 | Target | SOL (446–512 GB/s) | Gap vs 446 GB/s | Trace replay per call (Phase 0 → R3) |
  |-------|-----------|---------|----|--------|--------------------|-----------------|--------------------------------------|
  | (1, 128, 3072) | bf16 → f32 | 8.48 | 5.79 / 6.04 | ≤ 6.9 | 4.6–5.3 | 1.09–1.14× | 8.71 → 6.68 |
  | (1, 128, 3072) | f32 → bf16 | 7.89 | 6.24 / 6.59 | ≤ 6.9 | 4.6–5.3 | 1.18–1.24× | 7.93 → 6.81 |
  | (1, 128, 1024) | bf16 → f32 | 3.16 | 2.31 / 2.33 | < 3.11 | 1.5–1.8 | 1.28–1.29× | 4.76 → 4.78 |
  | (1, 128, 1024) | f32 → bf16 | 3.19 | 2.62 / 2.73 | < 3.19 | 1.5–1.8 | 1.46–1.52× | 4.75 → 4.77 |
  | (1, 1, 2048, 2048) | bf16 → f32 | 69.7 | 68.6 / 69.1 | no regression | 49–56 | — | — |
  | (1, 1, 2048, 2048) | f32 → bf16 | 60.2 | 58.9 / 61.4 | no regression | 49–56 | — | — |

  The stock op is 8.4 / 8.6 µs per traced call at both prefill shapes. At (1, 128, 1024) the traced call is
  dispatch-bound (64 cores, ~4.75 µs) and unchanged.

  **Guard set** (µs, Phase 0 pipeline → R3, two runs):
  - R1 at (2, 3, 64, 512):
    - f32 → int32: 4.94 → 4.14 / 4.21
    - bf16 → int32: 5.10 → 3.32 / 3.22
    - int32 → f32: 4.58 → 4.11 / 4.03
    - int32 → bf16: 4.11 → 3.58 / 3.59
    - int32 → int32: 4.63 → 4.14 / 4.23
  - R2 at (2, 3, 64, 512):
    - int32 → int16: 4.62 → 3.98 / 4.13
    - uint8 → int8: 4.53 → 4.07 / 4.22
    - f32 → int8: 5.45 → 4.25 / 4.25
    - bf16 → uint8: 5.28 → 3.47 / 3.48
    - bf16 → bool: 3.02 → 2.30 / 2.30
    - int64 → bool: 3.95 → 3.70 / 3.72
  - Non-aligned (3, 50, 200), one tile per core; within noise (≤ 4%) after the affinity gate:
    - int32 → bf16: 2.02–2.04 → 2.05–2.11
    - bf16 → f32: 1.54–1.57 → 1.59–1.64
  - L1-interleaved output at (1, 128, 3072):
    - bf16 → f32: 4.61 → 3.67 / 3.71
    - f32 → bf16: 7.30 → 4.85 / 4.82
- Golden test progress: 30 / 35 expected, unchanged; the 5 float8 cells stay `xfail_expected` for R4. Targeted slice
  `-k "1x128 or 3x50x200 or 1x1x16x128 or 64x4096 or round_half_to_even or to_integer"`: 12 passed.
- Issues encountered:
  - The first affinity placement (cores chosen anywhere on the grid, split into many column ranges) regressed trace
    replay from 4.76 to 8.25 µs per call at (1, 128, 1024), with no visible change in device time. Fixed by keeping the
    row-major core set. Lesson: check trace replay, not only device time, whenever the core footprint changes.
  - The `noc_estimate` CLI is not built in this checkout (tests not configured), so the ceiling used the DRAM-spec cap
    plus the measured ablation floors.
  - **Findings / headroom (not follow-ups):**
    - (a) f32 → bf16 at 3072 is bound by the fp32 read stream plus the `rne_bf16` SFPU tail (~1.3 µs per 4 tiles).
      The verifier's last-resort packer-rounding lever is the next step there; not taken, since targets are met and the
      design forbids relying on the packer until the tie-to-±inf case is proven.
    - (b) At 128–192 tiles the traced call is dispatch-bound. `MIN_TILES_PER_CORE = 4` gives −22–31% per call; a core
      count that depends on recipe cost could take that win without the (3, 50, 200) device-time loss.
    - (c) At (1, 1, 2048, 2048) a smaller in-flight window measured 2–4% better: `BLOCK_TILES_CAP = 2` or
      `BUFFER_DEPTH_BLOCKS = 2`, an 8-tile CB (R5's regime).
- Tests added:
  - `test_aten_typecast_trace.py`: opt-in trace-replay driver (`ATEN_TYPECAST_TRACE=1`, prints µs per call; knob
    overrides; exact).
  - `test_aten_typecast_perf.py::test_aten_typecast_perf_guard`: the non-aligned and L1-output guard cells.
  - `test_aten_typecast_knob_sweep.py` generalized to dict knob overrides covering the new knobs (opt-in, exact).

## Refinement 4 — float8_e4m3fn source and destination
- Date: 2026-12-03
- What was done:
  - **Support.** `"float8_e4m3fn"` added to `SUPPORTED["src"]` and `SUPPORTED["dst"]`, so SUPPORTED == TARGET: all 81
    pairs. The host's single `(src, dst) -> recipe` table covers all nine dtypes (`_RECIPE_DTYPES`).
  - **Reused.** float8 sources sit in BFLOAT16, so float8 joins `_FLOATS` and takes the bfloat16 recipes: `copy` to
    float32 / bfloat16 / float8, `nonzero_f` to bool, `trunc`(+`wrap*`) to integers. bool → float8 is a `copy`. Same
    pipeline, CBs, blocking, compute config and helper chain; no host or dataflow change beyond the table.
  - **Added.** Two recipe ids (`e4m3`, `i2f_e4m3`), one per `if constexpr` branch, each with a format `static_assert`.
    One custom DEST-only chain element, `aten_typecast::E4m3`, in `kernels/aten_typecast_elements.hpp`. It is torch's
    `fp8e4m3fn_from_fp32_value` in integer arithmetic only, on the magnitude bits (`setsgn(x, 0)`):
    - round to nearest even at bit `p = max(141 − e, 20)`: `(a + 2^(p−1) − 1 + odd) >> p << p`;
    - `odd` is bit `p` of `a | 0x800000`, which supplies the implicit one at `p = 23` (the binade 2^-9);
    - `p = 24` (`e = 117`) rounds up correctly through the exponent carry;
    - two fix-ups only: `|x| ≤ 2^-10 → 0` and `|x| > 464 → NaN`;
    - the sign is reattached with `copysgn`.
    `i2f_e4m3` is `Typecast<Int32, Float32>` then `E4m3` in one chain. torch converts the integer to float first; the
    chain re-emits both inits per DEST group (non-uniform SFPU cohort).
  - **Leaner element (measured).** The first version (and-mask, two clamps, three fix-ups, `>>` by register, which sfpi
    negates on every use) was 7–18% slower. The straight-line version keeps the shift amount negated. `#pragma GCC
    unroll 8` (as the other elements) gave a further 0–6%.
- Accuracy achieved: exact (PCC = 1.0, relative RMS = 0) on every finite case:
  - all 17 float8 pairs over (2, 3, 64, 512), (3, 50, 200) and (1,); five recipes at (1, 1, 2048, 2048);
  - every bfloat16 bit pattern → float8;
  - every float8 midpoint and its float32 / bfloat16 neighbours (ties to even, sticky bits), both signs;
  - the design's regression list: 2^-10 → 0, 3·2^-10 → 2^-8, 248 → 256, 464 → 448, 400 → 384, 432 → 448;
  - every integer in [−464, 464] from each integer dtype; every float8 value into all nine dtypes.
- Device kernel time (Tracy `DEVICE KERNEL DURATION`, BH p150b, one fresh run each, µs; final element):

  | Shape | f32 → f8 | bf16 → f8 | int32 → f8 | f8 → f32 | f32 → bf16 (reference) |
  |-------|----------|-----------|------------|----------|------------------------|
  | (2, 3, 64, 512), 192 tiles | 4.41 | 3.61 | 4.59 | 3.08 | 3.72 |
  | (1, 128, 3072), 384 tiles | 7.62 | 5.49 | 7.86 | 6.11 | 6.58 |

  First version: 5.29 / 4.50 / 5.52 at 192 tiles and 8.42 / 7.15 / 9.35 at 3072. The `e4m3` recipes are SFPU-bound:
  bf16 → f8 moves the fewest bytes, yet was slower than f32 → bf16 before the rewrite. At 3072, f32 → f8 still costs
  ~1 µs more than `rne_bf16` for 4 tiles per core. Float8 sources (`copy`, …) cost what the bfloat16 source does.
- Golden test progress: 35 / 35 expected (the 5 float8 cells now pass; no `xfail_expected` left). Targeted slice
  `-k "float8 or round_half_to_even or 3x50x200"`: 11 passed, including all 5 float8 cells and
  `test_bool_and_float8_edges[float32-float8_e4m3fn]`.
- Issues encountered:
  - **NaN in the bfloat16 holder (hardware limit, outside the contract).** torch gives NaN above 464 (and for inf /
    NaN). `E4m3` writes NaN to DEST, but the Float16_b packer writes any NaN as ±inf. Measured: every NaN pattern packs
    to 0x7F80 / 0xFF80, and the Float16_b unpack turns a NaN into −inf. So existing `copy` / `rne_bf16` paths do the
    same for a NaN, and float8 outputs above 464 read back as ±inf. The golden inputs stay within |x| ≤ 464 with no
    inf / NaN, so no golden cell is affected; the acceptance test pins those inputs as "non-finite". Packing the bf16
    bits as UInt16 from an integer DEST value would carry the NaN; not taken, since the input contract excludes it.
  - No hangs, no numerical misses.
- Tests added:
  - `test_aten_typecast.py`:
    - `test_aten_typecast_r4` (17 pairs × 3 shapes) and `test_aten_typecast_r4_multi_block` (5 recipes);
    - `test_float_to_float8_rounds_half_to_even`, `test_bfloat16_to_float8_every_value`,
      `test_float32_to_float8_above_464_is_not_finite`, `test_int_to_float8_every_value`,
      `test_float8_to_every_dtype`, and float8 in `test_copy_is_a_new_buffer`;
    - `assert_values_equal` factored out of `assert_exact`.
  - `test_aten_typecast_perf.py::test_aten_typecast_perf_r4`: the float8 recipes vs `rne_bf16` at 192 / 384 tiles.

## Refinement 5 — Speed up large tensors (multi-block cores)
- Date: 2026-12-03
- What was done: a perf refinement on the work split; no SUPPORTED change, and the recipe slot, CBs and blocking are
  untouched.
  - **Ceiling first.** The `noc_estimate` CLI is not built in this checkout (tests not configured), so the ceiling
    came from the DRAM spec plus measured per-stream ablations.
    - Phase 0 / R4 at `(1, 1, 2048, 2048)`: bf16 → f32 69.2 µs (25.2 MB at 364 GB/s), f32 → bf16 59.9 µs (420 GB/s),
      against 49–56 µs at 446–512 GB/s.
    - Per-core writer end times from the raw device log (contiguous ranges) spread 9 → 69 µs by position. Every 38-tile
      range touches all 8 banks, so every core reads from and writes to both DRAM columns, and half of its routes cross
      the chip. R3's affinity cannot localize such ranges (every range has the same per-bank mix).
  - **Reused**:
    - the reader / compute / writer kernels, the trid reader and per-block chain sync;
    - `plan_work` (tiles per core, blocks, depths);
    - R3's `walk_offset` (bank stagger) and `affinity_cores` greedy and its column-distance cost, now fed per-range
      bank histograms instead of recomputing them from contiguous ranges.
  - **Added**:
    - **One page walk for both kernels** (`kernels/aten_typecast_page_walk.hpp`, `PageWalk<group, skip>`): two
      `(page, count, run_pos)` segments as runtime args; `group` / `skip` as named compile-time args (`walk_ct_args`).
      R3's rotated contiguous walk is its `group = nb` (skip 0) case, with identical walk words and the same compiled
      loop (verified offline over 16 shapes: every page exactly once, histograms match).
    - **`core_segments(num_tiles, tiles_per_core, num_cores, nb, group)`**: ranges cut from the pages ordered by bank
      group. **`range_group(RANGE_ORDER, ...)`**: the group for this call.
    - **Knobs**: `RANGE_ORDER = "dram_column"` (alternatives `"page"`, `"bank"`) and `AFFINITY_ROWS = False`
      (route-length affinity, kept as a knob).
    - **Gate**: a grouped order applies to DRAM input when `tiles_per_core > group` (the banks per DRAM column, 4 on
      BH p150b): the multi-block regime, from ~440 tiles. Below it a contiguous range already sits in one DRAM column,
      so every golden / Qwen3 prefill cell keeps R3's split word for word.
  - **Measured and rejected (kept as knobs)**:
    - `RANGE_ORDER = "bank"` (one bank per range, 13 cores per bank): −14 to −18% on write-heavy pairs, but +4 to +17%
      on equal-page and read-heavy pairs. A bank's whole read stream turns into one or two worker columns.
    - `AFFINITY_ROWS = True` (route length over rows and columns, byte-weighted, NoC0 and NoC1 anchors): 78 / 93.5 µs
      vs 58 / 69 µs with bank-major ranges. It packs banks into row bands whose wrapped column routes overlap.
    - Bank-major without affinity: 107 / 117 µs. Placement is what carries the win.
    - Block / depth knobs on the new split (`BLOCK_TILES_CAP` 1–4, `BUFFER_DEPTH_BLOCKS` 2–8): all within ±3%, so they
      stay at R3's values.
  - **Not built**:
    - A writer transaction-id ring (the write twin of the trid reader). With the column order the write stream alone
      already runs at the DRAM rate (39.2 µs, 429 GB/s), and the per-block flush bubble is ~1% of a block's time.
    - `split_reader`: no data-movement RISC is issue-bound (the ablations are DRAM-rate-bound).
- Accuracy achieved: exact (bit-equal to torch: PCC = 1.0, relative RMS = 0).
  - Acceptance file: 464 passed, 9 skipped; it includes `(1, 1, 2048, 2048)` and `(1, 1, 1024, 1024)` on the new split
    for all recipe families.
  - The knob sweep: 92 cases, all exact. They cover every range order and both affinity models at 768 / 1024 / 4096 /
    6144 tiles, for f32 ↔ bf16, f32 → f32, bf16 → bf16, int32 → int32, bf16 → int32, int32 → bf16 and f32 → int32.
- Device kernel time (Tracy `DEVICE KERNEL DURATION`, BH p150b, µs, measured in one session). The first two rows
  compare the R4 commit's op files with R5, alternated three times. The other rows compare `RANGE_ORDER = "page"`
  (R4's contiguous split, on R5's code) with the shipped column order, one fresh run each:

  | Shape (tiles per core) | Pair | R4 | R5 | Change |
  |------------------------|------|----|----|--------|
  | (1, 1, 2048, 2048) (38) | bf16 → f32 | 68.1–70.7 (median 69.5) | 58.4–59.7 (median 59.3) | −14.6% |
  | (1, 1, 2048, 2048) | f32 → bf16 | 59.5–60.8 (median 60.2) | 60.0–60.7 (median 60.2) | 0.0% |
  | (1, 1, 2048, 2048) | f32 → f32 / bf16 → bf16 / int32 → int32 | 85.3 / 40.8 / 84.4 | 77.3 / 37.0 / 76.9 | −9.4 / −9.4 / −8.9% |
  | (1, 1, 2048, 2048) | bf16 → int32 / f32 → int32 / int32 → bf16 | 70.0 / 84.3 / 62.9 | 59.2 / 77.6 / 62.1 | −15.4 / −7.9 / −1.3% |
  | (1, 2048, 3072) (56) | bf16 → f32 / f32 → bf16 / f32 → f32 | 102.5 / 89.0 / 124.8 | 87.8 / 88.3 / 113.2 | −14 / −0.7 / −9% |
  | (1, 1, 1024, 1024) (10) | bf16 → f32 / f32 → bf16 / f32 → f32 | 18.8 / 17.6 / 21.2 | 15.6 / 16.2 / 20.1 | −17 / −8 / −5% |
  | (1, 1, 768, 1024) (7) | bf16 → f32 / f32 → bf16 / f32 → f32 | 13.6 / 12.2 / 16.3 | 11.1 / 12.2 / 14.2 | −18 / 0 / −13% |

  - **Ceiling.** SOL (25.2 MB at 446–512 GB/s) is 49–56 µs. R5 is 1.04–1.22× (bf16 → f32) and 1.07–1.24× (f32 → bf16)
    of it.
  - **Ablation** (column order, payloads stubbed, CB sync kept):
    - bf16 → f32: reads only 18.9, writes only 39.2, full 58.5, neither 2.4.
    - f32 → bf16: reads only 41.3, writes only 22.9, full 60.5, neither 14.8 (the `rne_bf16` compute).
    - Contiguous order, writes only: 55.9 (bf16 → f32).
    - Full ≈ reads alone + writes alone. Both streams share one saturated resource, **DRAM at ~416–430 GB/s** (81–84%
      of the 512 GB/s spec), which is also the rate each stream reaches alone. The op is DRAM-bound in both directions.
  - **Guard set** (whole perf driver, R4 ↔ R5 alternated twice in one session): R3's prefill targets, the R1 / R2 / R4
    recipe cells at 192 / 384 tiles, the L1-output cells and non-aligned `(3, 50, 200)` int32 → bf16 all stay within
    ±4% (noise).
    - Non-aligned `(3, 50, 200)` bf16 → f32 (1 tile per core) read 1.59–1.73 µs on R4 vs 1.64–1.77 µs on R5 over
      five pairs. Its per-core medians differ by ≤ 30 ns. The cell is dominated by ~0.5 µs of launch skew. That shape
      takes the unchanged contiguous split and the same compiled walk.
- Golden test progress: 35 / 35 expected, unchanged. No golden cell reaches the grouped order (largest: 384 tiles,
  4 per core), so the golden suite checks the shared walk's contiguous form. Targeted slice:
  `test_golden.py -k "4096 or 3072 or 200 or 16x128 or 1024"` 6 passed, and `test_regression.py` 10 passed.
- Issues encountered:
  - The `--profile` wrapper re-splits a spaced `-k` expression and any env value containing parentheses. Sweeps were
    selected by node id, and the temporary ablation hook took a `+`-separated string. The hook is reverted, not
    shipped.
  - **Findings / headroom (not follow-ups):**
    - (a) **Load balance.** Per-core finish times still spread 3–5× by position (NoC arbitration is unfair), so the last
      cores set the makespan. Balancing needs dynamic chunk claiming: a fetch-and-add (`NOC_AT_INS_INCR_GET` exists in
      hardware but not in the dataflow API), the claimed chunks forwarded to the writer, and a variable block count in
      compute. That is a scheme change, not taken here.
    - (b) **DRAM efficiency** above ~430 GB/s. The tech report's 92% recipe uses one DRAM reader / writer core per bank
      port, adjacent to it, with per-reader VCs, feeding compute cores over L1. Also a scheme change.
    - (c) **Harvested p150b imbalance.** It has 6 worker columns west of the east DRAM column and 5 east of it. With 54
      ranges per DRAM column, 6 east-column ranges run west of it; those cores are among the stragglers.
- Tests added:
  - `test_aten_typecast_knob_sweep.py`:
    - `RANGE_ORDER` / `AFFINITY_ROWS` cases in the large sweep;
    - `test_aten_typecast_knob_sweep_split` (8 pairs × 3 orders at 4096 tiles);
    - `test_aten_typecast_knob_sweep_regime` (768 / 1024 / 6144 tiles × 3 pairs × 2 orders);
    - int32 inputs in `_run`.
    All exact, all opt-in.
  - `test_aten_typecast_perf.py`: opt-in `ATEN_TYPECAST_PERF_KNOBS="NAME=value,..."` knob override for same-session
    A/B runs.
  - `probes/probe_009.py`, `probe_010.py`: the bank / anchor / coordinate topology probes behind the placement analysis.

## Perf 1 — SFPLOADMACRO rounding elements (e4m3, rne_bf16, trunc, fused int → bf16 / e4m3)
- Date: 2026-12-04
- Scope: perf tournament round 1 of 2. No SUPPORTED change. Every measured cell has more than 32 tiles.
- **Focus.** No LOOSE_CASES entry is perf-flagged, so the targets are free-selected: every golden cell of more than
  32 tiles (22 cells), the two unpinned prefill directions, and 10 guard cells. The guard cells cover the trunc_wrap
  chains, 4096-tile multi-block cores, L1-interleaved output and a non-aligned float8 cell.
- **Driver and tools.**
  - Driver: `tests/ttnn/unit_tests/operations/aten_typecast/test_aten_typecast_perf_tournament.py`.
  - Tools: `perf_experiments/_coordinator/` (`zones.py` per-zone table, `compare.py`, `ab.py` median-of-N A/B,
    `old_kernels/` the pre-Perf-1 compute kernel for A/B).
- **Measurements.** BH p150b, Tracy `DEVICE KERNEL DURATION`, one chip (CHIP 4).

### Instrumentation (permanent)
- **Header.** `ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp` (`MaybeDeviceZoneScope`) was missing from this
  checkout. It is restored from a0eb0c5ea51, unchanged.
- **Zones.** Every zone sits outside the per-block loops (3–4 per RISC per dispatch, far below the 125-zone budget):
  - reader: `reader_total` ⊃ `reader_issue` (issue loop, including per-trid retires past `read_depth`) +
    `reader_drain` (the final trid barriers, i.e. the read latency left after issuing);
  - writer: `writer_total` ⊃ `writer_wait_first` (starvation before the first output block, hoisted ahead of the
    loop) + `writer_stream` + `writer_barrier`;
  - compute: `compute_wait_first` (the first input block, hoisted; only unpack waits) + `compute_convert` (the chain).
- **Ablation knob.** `ABLATE` in the program descriptor, empty in production; the driver sets it from
  `ATEN_TYPECAST_ABLATE=reads+writes+sfpu+compute`. It stubs payloads and keeps every CB and barrier handshake:
  - `sfpu`: the recipe's SFPU elements, keeping unpack + pack;
  - `compute`: the whole chain (`CKL_ELTWISE_CHAIN_SKIP_COMPUTE`).

### Measured breakdown (before)
Cumulative peel, one fresh run per variant (ns). "−sfpu" stubs only the recipe element. "−cmp" stubs all compute.
"sync" stubs compute, reads and writes. "cmp only" stubs reads and writes.

| Cell | full | −sfpu | −cmp | −cmp −rd | −cmp −wr | sync | cmp only |
|---|---|---|---|---|---|---|---|
| (2,3,64,512) bf16 → f8 | 3881 | 2402 | 2547 | 1818 | 1750 | 1041 | 2954 |
| (2,3,64,512) f32 → f8 | 4690 | 3976 | 3771 | 1793 | 2624 | 1008 | 3104 |
| (2,3,64,512) int32 → f8 | 5032 | 3918 | 3627 | 1820 | 2712 | 1001 | 3390 |
| (3,50,200) int32 → bf16 | 2473 | 2078 | 1364 | 1210 | 1374 | 984 | 1680 |
| (2,3,64,512) bf16 → int32 | 3794 | 3409 | 3402 | 2879 | 1739 | 1089 | 1956 |
| (1,128,1024) f32 → bf16 | 2796 | 2479 | 2678 | 1569 | 2036 | 1049 | 1761 |
| (2,3,64,512) f32 → bf16 | 3941 | 3850 | 3504 | 1861 | 2557 | 1084 | 1799 |
| (2,3,64,512) int64 → int32 (copy) | 4239 | 4147 | 4390 | 2869 | 2573 | 1015 | 1331 |
| (1,128,3072) bf16 → f32 | 6144 | 6158 | 6221 | 4801 | 2524 | 1106 | 1380 |
| (64,4096) f32 → f32 | 6061 | 5944 | 5750 | 4521 | 3111 | 1059 | 1434 |

- **Sync floor, about 1.0–1.1 µs on every cell.** About 470 ns of it is the launch skew (`FIRST TO LAST START`);
  the rest is about 0.4–0.57 µs of per-core kernel overhead. It is not a kernel-level lever.
- **Data movement is at the roofline.**
  - With compute stubbed, the DRAM stream runs at 450–515 GB/s, measured as (−cmp − sync) against the bytes moved.
    The spec is 512 GB/s. The `noc_estimate` CLI is still not built here, so the DRAM-spec cap is the gate.
  - The reader and writer are therefore gated out of the portfolio.
  - Same-format copies (f32 → f32, int64 → int32) lose ≤ 5% (noise) when the whole compute pass is removed, so a
    "writer reads `cb_input_tiles` directly" bypass was not floated.
  - No input is re-read by several cores (pure elementwise), so the standing shared-input mcast idea does not apply.
- **SFPU on the critical path.** Measured as −sfpu vs full, confirmed by a repeat pair:
  - bf16 → f8: −1.48 µs (−38%);
  - int32 → f8: −1.1 µs (−22%);
  - f32 → f8: −0.7 to −0.96 µs (−15 to −20%);
  - (3,50,200) int32 → bf16: −0.4 µs (−16%; one tile per core, latency-bound);
  - bf16 → int32 / int64: −0.3 to −0.4 µs (−9 to −14%);
  - (1,128,1024) f32 → bf16: −0.32 µs (−11%).
- **Per-tile SFPU cost** (cmp only − sync, at 2 tiles per core): e4m3 ~1 µs, i2f + e4m3 ~1.2 µs, trunc ~0.45–0.53 µs,
  rne_bf16 ~0.36 µs, copy ~0.12–0.2 µs.
- **Ranked bottleneck**:
  1. the E4m3 element;
  2. the two-element i2f + X chains;
  3. trunc on bf16 input;
  4. rne_bf16 at 128 tiles.
- **Noise.** DRAM-bound 192-tile cells move ±5–8% run to run, and cells whose code is byte-identical move up to ±6%
  in a median of 3. SFPU-bound cells move < 1%.

### Portfolio and verdicts (5 floated, 5 WIN, 0 null)
Wave 1 ran on chips 5, 6 and 7; wave 2 on chips 5 and 6. Each idea was measured in its own
`perf_experiments/<slug>/` against the op's current approach.

| Idea (slug) | Verdict | Options measured (SFPU ns per tile, single-core bench; all exact unless noted) | Focus whole-op (bench) | Domain |
|---|---|---|---|---|
| Rewrite the e4m3 algorithm (`e4m3_lean_sfpu`) | WIN | see note 1 | bf16 → f8 3858 → 2661, f32 → f8 4738 → 3978, int32 → f8 5133 → 3854 | everywhere tested; BH only |
| SFPLOADMACRO e4m3 (`e4m3_loadmacro`) | WIN (algorithm); macro scheduling alone FLAT on the whole op | see note 2 | 3862 → 2566 / 4775 → 3713 / 5020 → 3690 | everywhere tested; macros BH only |
| Faster f32 → bf16 RNE (`rne_bf16_fast`) | WIN | see note 3 | (1,128,1024) 2824 → 2581 | all rne_bf16 cells and the int32 → bf16 second step; BH only |
| Faster truncation (`trunc_fast`) | WIN | see note 4 | (2,3,64,512) bf16 → int32 3696 → 3471 | Float32 and Float16_b sources, trunc_wrap*; BH only |
| Fuse i2f with the rounding (`fuse_i2f_round`) | WIN | see note 5 | (3,50,200) int32 → bf16 2257 → 2150 (over the improved two-element base; old op 2465) | all integer-source → bf16 / f8 pairs; BH only |

1. **`e4m3_lean_sfpu`**:
   - The new algorithm is SFPMAD magic-number rounding.
   - It proves BH SFPMAD rounds to nearest even exactly: every float32 |x| ≤ 464, both signs, on device, 0 mismatches.
   - Options (ns per tile): base 893; `magic` 418; `mad2` 301; `mad2_tile` 290 (raw TTI, bit-identical to base);
     `sfpi2_tile` 326 (plain sfpi, same bits); `sgn2_tile` 266 (±inf sign differs out of contract).
   - `*_nonan` 196–346 trades NaN above 464 for a finite value. It fails `test_float32_to_float8_above_464_is_not_finite`.
2. **`e4m3_loadmacro`**:
   - Algorithm mad3: `t = x & 0x7F800000`, `M = t·(2^20−32)+2^14`, `s = x+M`, `r = s−M`. Exact over all 2^32 inputs
     on the BH SFPMAD model.
   - Options (ns per tile): `mad3_plain` 165; `mad3_lm_tile` 106; **`mad3nan_lm_tile` 164 (NaN above 464 kept)**;
     `mad3nan_plain` 212.
   - The no-NaN variants fail the same above-464 test.
   - A macro init re-emitted per group costs ~25 ns.
3. **`rne_bf16_fast`**:
   - **Packer rounding is DISPROVED**: the BH packer rounds Float32 → Float16_b ties away from zero, wrong on 32,518
     of 65,031 ties. No packer setting gives RNE.
   - `SFP_STOCH_RND` nearest also rounds ties away.
   - Exact options (whole-op ns at the focus): `unroll` 1.23× / 2743; `raw6` 1.34× / 2736 (packer truncation);
     `m4_and` 1.49× / 2611 (no erratum); `m3_rz` 1.71× / 2607; **`m3t_rz` 1.82× / 2581**.
   - Round step: 241 → 85 ns per tile.
4. **`trunc_fast`**:
   - Options (ns per tile): base 401; `plain_cc` 259; `plain_cct` 253; `lm6` 194; **`lm6t` 155**. All are exact in
     range.
   - None of them saturates out of range (undefined in torch; no test pins it). Keeping saturation needs ≥ 7 slots per
     row, not built.
   - bf16 → int64 3737 → 3516. f32 → int32 is flat (DRAM-bound).
5. **`fuse_i2f_round`**:
   - Options: `fused_plain`; **`fused_lm6`** (bf16, Veltkamp split, 6 slots per row); **`fused_lm7`** (f8, magic
     int → float + mad3nan, 7 slots per row).
   - SFPU ns per tile: bf16 248 → 156, f8 327 → 182.
   - (3,50,200) int32 → f8 ~2370 → 2170.
   - Flat at (2,3,64,512), which is DRAM-bound.

### Aggregation (fastest non-conflicting set)
- **Fusions supersede components.** The two fusions supersede their components inside the int32 recipes:
  - `I2fRneBf16` replaces Typecast<Int32, Float32> + rne;
  - `I2fE4m3` replaces Typecast<Int32, Float32> + e4m3.
- **Standalone float-source recipes.** `RneBf16` and `E4m3` run alone there.
- **E4m3 choice.** `mad3nan_lm_tile` (164 ns per tile) over `mad2_tile` (290):
  - it is the fastest option that keeps NaN above 464;
  - it is the same algorithm family as `fused_lm7`, so both elements share constants and schedule conventions;
  - its whole-op gain over `mad2_tile` is inside the noise band on DRAM-bound cells, but on the L1-output cell it is
    not (see the guard table).
- **RneBf16 choice.** `m3t_rz` over `m4_and`: it is the fastest exact option. It relies on the BH SFP_STOCH_RND
  round-to-zero erratum, which is documented in the BH functional model and verified on device. `m4_and` (no erratum)
  is the fallback, at 1.49× instead of 1.82× on compute.
- **TruncInt32 choice.** `lm6t`.

### What graduated
Five SFPLOADMACRO chain elements are now in `kernels/aten_typecast_lm_elements.hpp`. Each is the op's **single,
unqualified path** for its recipe on every supported cell. There are **no carve-outs, no predicates and no fallback**.

| Recipe | Element | Domain | Replaced and deleted |
|---|---|---|---|
| rne_bf16 | `RneBf16` | every f32 → bf16 cell | the `typecast<>` → `Typecast<Float32, Float16_b>` call |
| trunc and the first step of trunc_wrap16 / 8 / u8 | `TruncInt32` | every f32 / bf16 / f8 / bool → int32, int64, int16, int8, uint8 cell | `Typecast<in_df, Int32>` in both recipes |
| i2f_rne_bf16 | `I2fRneBf16` | every integer → bf16 cell | the two-element `Typecast<Int32, Float32>` + `Typecast<Float32, Float16_b>` chain |
| e4m3 | `E4m3` | every f32 / bf16 → f8 cell | the R4 sfpi element `calculate_aten_typecast_e4m3`, deleted from `aten_typecast_elements.hpp` |
| i2f_e4m3 | `I2fE4m3` | every integer → f8 cell | the `Typecast<Int32, Float32>` + E4m3 chain |

- Recipe ids, the host table, CBs, blocking and the reader and writer are untouched.
- `op_design.md`'s recipe table and API mapping are updated.
- `copy`, `i2f` (already an LLK load macro), `wrap*` and `nonzero_*` keep their helper or sfpi paths.
- Out-of-contract behaviour changes (outside the golden contract, and no test pins them):
  - f32 / bf16 → int32 no longer saturates out of range: (−2^32, −2^31] → INT_MIN, [2^31, 2^32) → 0, beyond that
    arbitrary. Torch leaves this undefined.
  - int → f8 above ±464 is written as +inf (was ±inf). Torch gives NaN, which the bf16 holder cannot carry.
  - Negative e4m3 underflow is +0.0 in DEST. The holder never carried −0.0.

### Whole-op before / after and guard set
- **Method.** The same session alternated the pre-Perf-1 compute kernel (A, `_coordinator/old_kernels/`, with the
  same zones) with Perf 1 (B), A B A B A B, over all 34 cells. Values are medians of 3, in ns.

| Cell | A | B | Δ |
|---|---|---|---|
| (2,3,64,512) bf16 → f8 | 3873 | 2659 | **−31.3%** |
| (2,3,64,512) f32 → f8 | 4719 | 3467 | **−26.5%** |
| (2,3,64,512) int32 → f8 | 5154 | 3693 | **−28.3%** |
| (1,1,2048,2048) f32 → f8 | 74083 | 58901 | **−20.5%** |
| (1,128,3072) bf16 → f8, L1 out | 5739 | 3158 | **−45.0%** |
| (3,50,200) bf16 → f8 | 2762 | 2044 | **−26.0%** |
| (3,50,200) int32 → bf16 | 2456 | 2188 | **−10.9%** |
| (1,1,2048,2048) int32 → bf16 | 62857 | 58694 | **−6.6%** |
| (1,128,1024) f32 → bf16 | 2847 | 2584 | **−9.2%** |
| (1,128,3072) f32 → bf16, L1 out | 5121 | 4764 | **−7.0%** |
| (1,1,2048,2048) f32 → bf16 | 60304 | 57744 | **−4.2%** |
| (2,3,64,512) bf16 → uint8 (trunc_wrapu8) | 3960 | 3717 | **−6.1%** |
| (2,3,64,512) f32 → int8 (trunc_wrap8) | 4225 | 4096 | −3.1% |
| (2,3,64,512) f32 → bf16 | 3896 | 3806 | −2.3% (DRAM-bound) |
| (2,3,64,512) int32 → bf16 | 3654 | 3736 | +2.2% (DRAM-bound, noise) |
| (1,128,3072) f32 → bf16 | 6427 | 6553 | +2.0% (DRAM-bound, noise) |
| (2,3,64,512) bf16 → int32 / → int64 | 3573 / 3541 | 3547 / 3524 | −0.7 / −0.5% |
| (1,1,2048,2048) bf16 → int32 | 58347 | 59211 | +1.5% (noise) |
| (2,3,64,512) f32 → int32 | 3926 | 4120 | +4.9%, re-checked below |

- **Byte-identical cells** (the kernels are the same in A and B: copy, i2f, wrap*, nonzero_*) moved −6.2% (int32 →
  f32), −5.5% (int32 → int16), −5.0% (f8 → f32) and +4.2% ((1,128,3072) bf16 → f32). That is the noise envelope for
  DRAM-bound cells here.
- **f32 → int32 re-check**: two focused sessions of 3 pairs each, A/B alternated.
  - First session: 3973 → 4129 (+3.9%).
  - Second session, with a byte-identical control (int64 → int32, same 4 KB → 4 KB stream): f32 → int32 3998 → 4044
    (+1.2%); the control 4150 → 4119, with single runs swinging up to 7%.
  - Over all 9 pairs: median 3973 → 4115 (+3.6%), inside the control's envelope.
  - Compute-only A/B on that same cell (reads and writes stubbed): 2114 / 2093 → 1610 / 1623 (**−23%**). The element
    is faster; the cell is DRAM-bound.
  - Classified **flat**. That is not a measured material regression, so no carve-out was earned.
  - bf16 → int32 / int64 in the first focused session: −7.8% / −3.5%.
- **Golden** stays green throughout: `scripts/run_safe_pytest.sh eval/golden_tests/aten_typecast/` 35 / 35. The
  acceptance, precision and tournament files: 530 passed, 9 skipped (the skips are unchanged). That covers:
  - every bf16 → f8 value and every float8 midpoint;
  - the RNE ties;
  - every boundary of truncation and wrap;
  - multi-block (1,1,2048,2048) for every recipe family.
- **Remaining SFPU headroom (for round 2).** Full vs −sfpu on the final code: within noise on almost every cell. The
  exceptions are about 0.18–0.23 µs (7–9%), which is now about one tile of e4m3 per core:
  - (2,3,64,512) bf16 → f8;
  - (3,50,200) bf16 → f8;
  - (1,128,3072) bf16 → f8 with L1 output.

  The op is now at its data-movement floor on most cells. The sync floor (~1 µs, 470 ns of it launch skew) and DRAM
  (~450–515 GB/s) are what is left.

### Helper bypasses
- **Units.** "helper ns" / "raw ns" are whole-op DEVICE KERNEL DURATION medians from the A/B above, on the cell named.
- **Per-tile SFPU cost.** The per-tile SFPU cost from the single-core benches is in each row.
- **Kind.** Every row is a `capability` gap: the helper cannot express SFPLOADMACRO scheduling or a fused
  two-conversion element. The kernel-head justification is in `kernels/aten_typecast_lm_elements.hpp` and
  `kernels/aten_typecast_compute.cpp`.

| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| `compute_kernel_lib::Typecast<Float32, Float16_b>` (→ `calculate_typecast_fp32_to_fp16b`) | capability | Its LLK is a plain `unroll 0` loop of 7 serial SFPU instructions per row; its load macro was removed upstream (#46751), because it relied on a FP16B store truncating. Nothing in the helper or LLK can schedule round + mask on the MAD / Simple / Round / Store sub-units (SFPLOADMACRO), use SFPMUL24 for the lsb, or use SFP_STOCH_RND round-to-zero as the mask. Per tile: 241 → 85 ns. | 2847 ((1,128,1024) f32 → bf16) | 2584 | `aten_typecast_compute.cpp:158` |
| `compute_kernel_lib::Typecast<Float32 \| Float16_b, Int32>` (→ `calculate_typecast_fp32_to_int32`) | capability | 16 CC-predicated instructions per row, including a saturation tail. Predication cannot be pipelined across rows, and the helper has no CC-free formulation (denormal-flush multiply, SFPSHFT2, sign-magnitude SFPCAST) and no SFPLOADMACRO schedule. Per tile: 401 → 155 ns. | 3715 ((2,3,64,512) bf16 → int32, focused A/B) | 3424 | `aten_typecast_compute.cpp:164`, `:187` |
| `Typecast<Int32, Float32>` + `Typecast<Float32, Float16_b>` (two chain elements) | capability | No element performs two conversions in registers. Both inits program LREG12 and the load-macro slots, so the cohort is non-uniform: two inits per DEST group and two DEST round trips per tile. (`Typecast<Int32, Float16_b>` is not a substitute: one rounding, ties away from zero.) Per tile: 248 → 156 ns. | 2456 ((3,50,200) int32 → bf16) | 2188 | `aten_typecast_compute.cpp:175` |
| no helper covers this (`Typecast` family: no Float8_e4m3fn target) | capability | Nothing in the LLK or helpers rounds to the e4m3fn grid, and the packer's Fp8 formats are neither e4m3fn nor torch's rounding. This replaces R4's custom sfpi element (already a bypass) with an SFPMAD magic-number + SFPLOADMACRO element. Per tile: 893 → 164 ns. | 3873 ((2,3,64,512) bf16 → f8; "helper" = the R4 custom element) | 2659 | `aten_typecast_compute.cpp:206` |
| `Typecast<Int32, Float32>` + E4m3 (two chain elements) | capability | Same gap as the int32 → bf16 row; also needs an int → f32 that is exact only where the float8 result is finite (magic add / subtract), which no helper offers. Per tile: 327 → 182 ns. | 5154 ((2,3,64,512) int32 → f8; "helper" = Typecast + the R4 element) | 3693 | `aten_typecast_compute.cpp:210` |

- **Summary.** 5 ideas measured: 5 WIN, 0 null; all graduated (2 as supersets of their components); no carve-outs;
  no measured regression.
- **Whole op.** Faster on every SFPU-bound cell: f8 targets −26 to −45%, int32 → bf16 −7 to −11%, f32 → bf16 −4 to
  −9%, trunc_wrap −3 to −6%. DRAM-bound cells are flat.

## Perf 2 — latency chain, DRAM-column ranges from 2 tiles per core
- Date: 2026-12-04
- Scope: perf tournament round 2 of 2. No SUPPORTED change. Every measured cell has more than 32 tiles.
- **Focus.** No LOOSE_CASES entry is perf-flagged, so the targets were picked by measured headroom:
  - the 1-tile-per-core cells, `(3, 50, 200)`;
  - `(64, 4096)` f32 → f32, a golden cell whose write stream was the outlier;
  - the multi-block cells, `(1, 1, 2048, 2048)`;
  - bf16 → f8, which still had SFPU time left over from round 1.
- **Measurements.** BH p150b, Tracy `DEVICE KERNEL DURATION` through
  `tests/ttnn/unit_tests/operations/aten_typecast/test_aten_typecast_perf_tournament.py` (34 cells: the 24 golden
  cells of more than 32 tiles, plus 10 guard cells). Coordinator on CHIP 4; subagents on chips 5–7.
- **Tools** (in `perf_experiments/_coordinator/`):
  - `zones_table.py`: per-zone p50 / max;
  - `timeline.py`: per-core event timeline;
  - `coremap.py`: per-core start / end by physical x, y;
  - `test_range_gate.py`, `test_offset_ab.py`: in-process A/B on sentinel-prefilled outputs; the second repeats the
    A/B at 6 DRAM base offsets;
  - `perf1_kernels/`: the round-1 kernels, for A/B.

### Measured breakdown (before, the op at f22d0a26410)
Cumulative peel, one fresh run per variant, ns.
- −sfpu: the recipe element is stubbed.
- −cmp: the whole chain is stubbed.
- wr only / rd only: compute plus one stream is stubbed.
- sync: everything is stubbed.
- cmp only: reads and writes are stubbed.

| Cell | full | −sfpu | −cmp | wr only | rd only | sync | cmp only |
|---|---|---|---|---|---|---|---|
| (2,3,64,512) f32 → bf16 | 3749 | 3947 | 3594 | 1847 | 2539 | 1090 | 1470 |
| (2,3,64,512) f32 → int32 | 4036 | 4056 | 4135 | 2684 | 2621 | 1033 | 1616 |
| (2,3,64,512) bf16 → f8 | 2649 | 2412 | 2476 | 1746 | 1756 | 1024 | 1521 |
| (3,50,200) int32 → bf16 | 2175 | 2089 | 1370 | 1244 | 1366 | 980 | 1407 |
| (3,50,200) bf16 → f8 | 2024 | 1890 | 1233 | 1278 | 1233 | 960 | 1376 |
| (64,4096) f32 → f32 | 6239 | 5830 | 5845 | 4701 | 3227 | 1062 | 1436 |
| (1,128,3072) bf16 → f32 | 5981 | 5899 | 5866 | 4781 | 2523 | 1110 | 1384 |
| (1,128,3072) bf16 → f8, L1 out | 3179 | 2945 | 2541 | 2024 | 2618 | 1079 | 1965 |
| (1,1,2048,2048) f32 → bf16 | 58036 | 57395 | 55591 | 19859 | 36002 | 1409 | 8134 |
| (1,1,2048,2048) bf16 → f32 | 59110 | 58888 | 58397 | 39079 | 18644 | 1347 | 2587 |

- **SFPU is off the critical path** on every cell but bf16 → f8 (−7 to −9% when stubbed), as round 1 left it.
- **On 1-tile-per-core cells the non-SFPU compute latency is on the critical path.** At `(3, 50, 200)` it costs
  ~0.7–0.8 µs (full vs −cmp). The per-core timeline, read landed to output pushed, is 420–470 ns per tile; the SFPU
  element is only ~90 ns of that. The rest is a serial chain: read issue (~180 ns for one page), DRAM, unpack, math,
  pack, write and flush, then the barrier.
- **Data movement on 192 / 384-tile cells** (rate = stream time − sync, against bytes moved):
  - reads ~473–496 GB/s, writes ~413–433 GB/s;
  - `(64, 4096)` f32 → f32 writes at ~296 GB/s. The write-only map shows physical columns 14 / 15 finishing at
    3.7–4.5 µs while x = 1 finishes at 1.5–2.5 µs.
- **Multi-block cells (4096 tiles).**
  - Each stream alone runs ~435–441 GB/s, and reads + writes add up.
  - Per-core finish times spread ~4× by position. In f32 → bf16, rows y = 2–4 finish last (~58 µs) and y = 11 first
    (~12 µs).
- **Sync floor, ~1.0 µs.** About 520 ns of it is per-core. The other ~456 ns is the apparent first-to-last start.
  `skew_placement` resolved that: about 290 ns of it is a per-core wall-clock base offset, in ~103 ns rings around
  the chip center, stable across resets, so it is a timestamp artifact. Only about 170 ns is real go-signal
  propagation. `DEVICE KERNEL DURATION` therefore carries ~0.3 µs of artifact on every cell; it cancels in an A/B
  that uses the same columns.
- **Profiler markers** cost ~15–18 ns each, per `latency_chain`. About 8 of them sit on the 1-tile critical path.
- **Ranked bottleneck** (no roofline gate from `noc_estimate`, which is still not built; the DRAM spec and the measured
  per-stream rates gated instead):
  1. the multi-block tail;
  2. the 1-tile latency chain;
  3. the `(64, 4096)` write stragglers;
  4. bf16 → f8 SFPU;
  5. the start skew, until it was shown to be mostly an artifact.

### Portfolio and verdicts (7 floated, 6 measured, 1 dropped)
| Idea (slug, chip) | Verdict | Measured (baseline → candidate, ns) | Domain |
|---|---|---|---|
| Skew-aware placement on the earliest-starting cores (`skew_placement`, 5) | **REGRESSION** as posed (note 1) | 42-core int32 → bf16: dkd 2159 → 2211 (+2.4%), real makespan 1975 → 2125 (+7.6%) | — |
| Dynamic work claiming, multi-block (`dyn_claim`, 6) | WIN, small | 2048² f32 → bf16 58152 → 56394 (−3.0%), bf16 → f32 59487 → 56993 (−4.2%) | grouped regime; superseded by v2 (note 2) |
| Per-block latency chain (`latency_chain`, 7) | **WIN, graduated** | (3,50,200) int32 → bf16 2193 → 1919 (−12.5%), bf16 → f8 1996 → 1794 (−10.1%) | every cell, no exceptions |
| Write stream (`write_stream`, 5) | **WIN, graduated** (the range cut) | (64,4096) f32 → f32 5893 → 5094 (−13.6%), bf16 → f32 4831 → 4084 (−15.5%) | everything from 2 tiles per core |
| NaN tail of the e4m3 element (`e4m3_nan_lean`, 6) | element WIN, whole op **FLAT** (note 3) | element 162.1 → 131.1 ns per tile; whole op −1.0 / −1.3 / −0.3% (chip 6), −1.5 / −2.2 / −2.0% (chip 4) | every float → f8 cell; not graduated |
| Dynamic claiming on the latency-chain kernels (`dyn_claim_v2`, 7) | WIN with a measured carve-out; **not graduated** (note 2) | 2048² f32 → bf16 57848 → 56452 (−2.4%, noise band), bf16 → f32 59482 → 56676 (−4.7%) | grouped regime only |
| Per-core NoC selection, multi-block (`noc_select_large`) | dropped before fan-out | — | `dyn_claim` showed that fully balanced finish times are no faster: the regime is DRAM-bound at ~440 GB/s |

Notes:
1. **`skew_placement`.**
   - The probe pings the cores from 3 hub positions: start spread 450–460 ns apparent, 166–178 ns real.
   - "east" whole columns: +2.4 to +6.6% dkd.
   - A single-CoreRange core set (`rect`) cuts traced per-call time 0.84–0.92 µs (−14 to −24%). But it is +1.2 to
     +5.9% on device ns at 1–2 tiles per core, and +8 to +10% at 86 → 88 cores.
   - The tournament's signal is device ns, so it is not graduated. It is recorded for a dispatch-focused refinement.
2. **`dyn_claim` / `dyn_claim_v2`.**
   - Scheme:
     - a static share f = 0.6;
     - per-DRAM-column pools claimed with `noc_semaphore_inc`, reading the old value from the firmware's
       `MEM_NOC_ATOMIC_RET_VAL_ADDR`;
     - control CBs forward the claims to the writer and compute.
   - v2 found two races in v1: a stale control message (2 in 990 launches) and an atomic return arriving after its
     ack (1 in 6000). It fixed both with self-validating slots and a return-slot sentinel, and passed 7500 stress
     launches clean.
   - Pools in the contiguous regime: +14 to +34%, measured, which would earn the carve-out.
   - **Not graduated, on correctness grounds:**
     - the slots are invalidated once per launch, so a core that gets more than 16 messages in one launch re-opens
       the stale-read window;
     - fast cores on larger tensors reach that, and the stress set does not;
     - the claim depends on a firmware return slot outside the dataflow API, verified only on BH p150b;
     - what is left after Perf 2 is −4.7% on one guard pair (f32 → bf16 −2.4% and 1024² −2.2% are inside the noise
       band).
   - Kernels and stress tests are in `perf_experiments/dyn_claim_v2/`. The fix is to invalidate each slot on every
     reuse (or fence before every push) and stress with ring wrap.
3. **`e4m3_nan_lean`.**
   - lenan5 runs the overflow test (`SFPSHFT2` + `SFPLE` + `SFPOR`) off the MAD unit. It is proven exact over all
     2^32 float32 inputs on the BH MAD model.
   - At 131 ns per tile the math thread is about as fast as unpack / pack, so the saving is hidden.
   - It also flips the above-464 output from +inf to −inf and adds a scheduled-store hazard. Flat, so not forced in.

**`write_stream` options on `(64, 4096)` f32 → f32.**
- (a) grp, the range cut: −12.4%.
- (b) NoC choice:
  - xe (east cores' cross-column pages on NoC0): −10.3%;
  - xnoc: −6.4%;
  - every page on NoC0: +61%;
  - none of these is additive with grp.
- (c) Write pipelining: noflush +1.6%, tridlag −1.6% (flat).
- Write-aware affinity cost (`rows`): flat. A NoC1 write runs the same column distance as the NoC0 read.

### What graduated
1. **`latency_chain`** (e61f0e968ae): the op's single, unqualified path on every cell. The code it replaces is
   deleted.
   - **Reader.**
     - The core's first page goes out (trid 1, CB region start, no block-0 reserve) before the rest of the runtime
       args, walk and slot setup.
     - The trid advances by increment.
     - Pages are read one NoC packet each, through `kernels/aten_typecast_page_io.hpp`. It does what
       `noc_async_read_page` / `noc_async_write_page` do, minus the any-length loop, keeping the trace record and the
       R/W note.
     - Pages larger than one burst would keep the any-length path.
   - **Compute.**
     - For every recipe with at most one SFPU element, `copy_init` plus the element's init run in a new zone
       `compute_init`, before the hoisted first wait. The chain then runs with `InitReconfigOwner::Caller`.
     - Format reconfig is disabled: `compute_kernel_hw_startup` programs the only two CBs.
     - trunc + wrap* keeps the chain-owned setup. Its two element types re-init every DEST group, so it is not
       boot-hoistable. That is a feasibility exception, not a carve-out.
     - The `copy<>` / `typecast<>` convenience calls are replaced by the same chain with caller-owned setup.
   - **Writer.**
     - The first page's NoC address is computed before the first wait.
     - There is no second wait on block 0.
     - Page writes are one packet each.
     - The final block is not flushed; the barrier covers it.
   - **Zones.** All existing zones are kept; `compute_init` is new.
2. **The DRAM-column page order from 2 tiles per core** (1f4f583fb87). `range_group` gates the grouped order at
   `tiles_per_core >= BANK_AFFINITY_MIN_TILES` instead of `> group`.
   - R5's premise, that a shorter contiguous range sits inside one DRAM column, is false at 3 tiles per core. Half of
     those ranges cross bank 3 → 4 or 7 → 0 and are written across the chip on NoC1.
   - The change is host-only: kernels, core set and CoreRanges are unchanged. The traced footprint is identical, and
     `test_aten_typecast_trace.py` (opt-in) passes 18 / 18.
   - **Carve-out, measured, at 1 tile per core.**
     - Affinity is off there, so the grouped order only reshuffles pages over cores.
     - Across 6 DRAM placements (median): +6.2% at (3,50,200) int32 → bf16 (every grouped run slower than every
       contiguous one), +3.4% at bf16 → f8, +3.9% at (1,1,32,3200).
     - It is written as a narrow exclusion: `tiles_per_core < BANK_AFFINITY_MIN_TILES → contiguous`.

### Whole-op before / after and guard set
**Full driver** (34 cells): A = the op at f22d0a26410, B = HEAD. Order A B A B A B, median of 3, ns. Every run is
exact. One DRAM layout, the driver's.

| Cell | A | B | Δ |
|---|---|---|---|
| (3,50,200) int32 → bf16 | 2192 | 1967 | **−10.3%** |
| (3,50,200) bf16 → f8 | 2039 | 1786 | **−12.4%** |
| (64,4096) f32 → f32 | 5825 | 5187 | **−11.0%** |
| (1,128,1024) bf16 → f32 | 2693 | 2392 | **−11.2%** |
| (2,3,64,512) bf16 → int32 | 3578 | 3147 | **−12.0%** |
| (2,3,64,512) f8 → f32 | 3389 | 2969 | **−12.4%** |
| (2,3,64,512) bf16 → uint8 | 3778 | 3386 | **−10.4%** |
| (2,3,64,512) bf16 → f8 | 2603 | 2356 | **−9.5%** |
| (2,3,64,512) f32 → int32 / int32 → f32 | 4353 / 4319 | 3990 / 4001 | −8.3 / −7.4% |
| (2,3,64,512) bool → f32 / bf16 → int64 | 3345 / 3489 | 3090 / 3226 | −7.6 / −7.5% |
| (2,3,64,512) bf16 → f32 / f32 → bf16 | 3327 / 3811 | 3147 / 3676 | −5.4 / −3.5% |
| (1,128,3072) f32 → bf16, L1 out / bf16 → f8, L1 out | 4809 / 3170 | 4641 / 3093 | −3.5 / −2.4% |
| (1,128,1024) f32 → bf16 | 2576 | 2507 | −2.7% |
| (2,3,64,512) int32 → int16 / int16 → int8 / int8 → uint8 / uint8 → int8 / int64 → int32 / f32 → int8 | — | — | −1.0 / +3.6 / −1.0 / −3.3 / −0.2 / −2.5% |
| (1,128,3072) bf16 → f32 / f32 → bf16 | 6141 / 6492 | 6023 / 6436 | −1.9 / −0.9% |
| (1,1,2048,2048) × 5 pairs | 57858–59847 | 57789–59610 | −0.6 to +0.5% |
| (2,3,64,512) int32 → bf16 | 3466 | 3721 | +7.4%, resolved below |
| (2,3,64,512) int64 → bool | 3505 | 3779 | +7.8%, resolved below |
| (2,3,64,512) f32 → f8 | 3441 | 3960 | +15.1%, resolved below |
| (2,3,64,512) int32 → f8 | 3520 | 3741 | +6.3%, resolved below |

**Resolving the four apparent regressions.** These 2-tile-per-core cells are DRAM-bound and set by one straggler
core's reads. A focused driver re-run reproduced part of the swing: f32 → f8 +5.8 to +12.2%, int32 → f8 +3.5 to
+7.4%, int64 → bool +2.3 to +6.7%, int32 → bf16 −2.4 to +1.4%.
- **Which change.** A third variant, HEAD's kernels with R5's gate, splits it on f32 → f8 into kernels +5.0% and gate
  +6.9%. But the sentinel harness showed both changes flat on these cells.
- **The old op's own spread.** Over 9 driver runs its f32 → f8 ranged 3438–4030 ns. At 6 other placements it
  ranged 3659–4007.
- **So the A/B was repeated at 6 DRAM base offsets** (`test_offset_ab.py`: a dummy buffer shifts every bank's base),
  alternating, every run exact, median of 6:

| Cell | A, Perf 1 | B, HEAD | Δ | HEAD kernels + R5 gate |
|---|---|---|---|---|
| (2,3,64,512) f32 → f8 | 3836 | 3780 | −1.4% | −1.4% |
| (2,3,64,512) int64 → bool | 3814 | 3781 | −0.9% | +0.3% |
| (2,3,64,512) int32 → f8 | 3712 | 3780 | +1.8% | +0.4% |
| (2,3,64,512) int32 → bf16 | 3744 | 3748 | +0.1% | +2.3% |
| (2,3,64,512) f32 → bf16 | 3850 | 3662 | −4.9% | −6.3% |
| (2,3,64,512) bf16 → int32 | 3420 | 3204 | −6.3% | −6.3% |
| (2,3,64,512) int16 → int8 | 4068 | 4052 | −0.4% | −0.6% |
| (64,4096) f32 → f32 | 5838 | 5170 | **−11.5%** | −2.5% |

- **All four are flat** across placements. The driver's +6 to +15% came from its one allocation layout, where the old
  op happened to run in a fast mode it does not keep elsewhere.
- **No carve-out is earned there** (flat is not excluded).
- **The noise envelope** for these cells is the A column's own spread, ±5–8%.

**Correctness, throughout.**
- `scripts/run_safe_pytest.sh eval/golden_tests/aten_typecast/`: 35 / 35 after each graduation.
- `test_aten_typecast.py` + `test_aten_typecast_precision_baseline.py`: 496 passed, 9 skipped (the skips are
  unchanged).
- `latency_chain`'s sentinel-prefilled harness was exact on 15 cells × 3 variants × 3 sessions, including ragged
  643-tile cells, trunc + wrap, L1 output and 2048².
- The trace driver passes 18 / 18.

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| `compute_kernel_lib::eltwise_chain` (one-time setup), still used for the walk | ergonomics | The chain emits its setup only inside the call, after the caller's first wait. To overlap it with the first read, the caller has to take `InitReconfigOwner::Caller` and re-derive the chain's private setup by hand: `copy_init(cb)` for `CopyTile`, each element's `init()`, the fact that `PackTile` needs nothing once reconfig is disabled, and that `Caller` is legal only for a uniform cohort (not trunc + wrap). A `SetupTiming::BeforeFirstWait` option, or an `eltwise_chain_setup(elts...)` that emits exactly the chain's boot setup, would make this one line. | 2193 ((3,50,200) int32 → bf16, chain-owned setup) | 2139 (compute lever alone, −54; −73 on per-core chain end; inside noise alone, −274 with the reader / writer levers) | `aten_typecast_compute.cpp` (`convert`, zone `compute_init`) |
| no helper covers this (dataflow page I/O: `noc_async_read_page` / `noc_async_write_page`) | capability | There is no single-packet page read or write that keeps the op-to-op R/W note. `noc_async_read_page` / `noc_async_write_page` always take the any-length path (`noc_async_*_impl<NOC_MAX_BURST_SIZE + 1>`). The public `noc_async_{read,write}_one_packet` record the kernel as OPAQUE. So `page_io.hpp` calls `noc_async_*_one_packet_impl` with `tensor_accessor::detail::transfer_noc_addr` and `tt_buf_rw::note_if_bound` (internal headers). | 2193 / 1996 ((3,50,200) int32 → bf16 / bf16 → f8, op's reader + writer) | 1919 / 1794 (with the compute lever; reader alone −52 to −127, writer alone −58 to −94, each inside noise) | `kernels/aten_typecast_page_io.hpp` (used at `aten_typecast_reader.cpp` `read_page`, `aten_typecast_writer.cpp` `write_page`) |

### Summary
- **Ideas.** 6 measured: 3 WIN (2 graduated; `dyn_claim_v2` held back on correctness grounds), 1 element-only win that
  is flat on the whole op, 1 regression, plus 1 dropped before fan-out (`noc_select_large`).
- **Graduations.**
  - The latency chain: the op's single path, the old code deleted.
  - The DRAM-column range cut from 2 tiles per core, with one measured carve-out at 1 tile per core.
- **Whole op.**
  - `(3, 50, 200)` −10 to −12%.
  - `(64, 4096)` f32 → f32 −11 to −11.5%.
  - The bf16-source 2-tile cells −5 to −12%.
  - Every other cell flat or faster across DRAM placements, including the 2048² cells.
  - No regression, golden green.

## Refinement queue

See `op_requirements.md`:
1. R1: int32
2. R2: int64 / int16 / int8 / uint8 / bool
3. R3: perf, prefill bf16 ↔ f32
4. R4: float8_e4m3fn
5. R5: perf, large tensors (done: DRAM-column-major ranges)
