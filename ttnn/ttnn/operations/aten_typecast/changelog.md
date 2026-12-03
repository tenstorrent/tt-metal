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

## Refinement queue

See `op_requirements.md`:
1. R1: int32
2. R2: int64 / int16 / int8 / uint8 / bool
3. R3: perf, prefill bf16 ↔ f32
4. R4: float8_e4m3fn
5. R5: perf, large tensors
