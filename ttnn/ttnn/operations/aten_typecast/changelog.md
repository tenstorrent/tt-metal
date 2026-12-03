# aten_typecast changelog

## Phase 0 — stream_convert, float32 / bfloat16 square

Built as designed (op_design.md): regime `stream_convert`, contiguous ranges of the flattened tile axis, knobs
`MIN_TILES_PER_CORE = 1`, `BLOCK_TILES_CAP = 32`, `BUFFER_DEPTH_BLOCKS = 2` (single sources in
`aten_typecast_program_descriptor.py`), one reader / compute / writer binary over the whole core set, every per-core
value a runtime arg. Recipes `copy` (`compute_kernel_lib::copy`) and `rne_bf16` (`compute_kernel_lib::typecast` →
`Typecast<Float32, Float16_b>`), fp32 DEST, `UnpackToDestFp32` on `cb_input_tiles` for Float32 input. CB inventory
and sizes are exactly the planner's `l1_ledger.md`; no deviation.

Correctness: `tests/ttnn/unit_tests/operations/aten_typecast/test_aten_typecast.py` 65 passed (`--dev` and
production); `eval/golden_tests/aten_typecast/` 8 passed, 27 xfailed (strict, outside SUPPORTED).

### Baseline device kernel time (Phase 0 knobs)

Blackhole p150b (11×10 compute grid), `scripts/run_safe_pytest.sh --profile
tests/ttnn/unit_tests/operations/aten_typecast/test_aten_typecast_perf.py`, `DEVICE KERNEL DURATION [ns]`, one
fresh run per variant. Stock = `ttnn.typecast` numbers quoted in `eval/prompts/aten_typecast.txt`.

| Shape | tiles | cores | bf16 → f32 | f32 → bf16 | stock (bf16 → f32 / f32 → bf16) | SOL @ 446–512 GB/s |
|-------|-------|-------|-----------|-----------|----------------------------------|--------------------|
| (1, 128, 3072) | 384 | 96 | 8.45 µs | 7.76 µs | 7.69 / 8.20 µs | 4.6–5.3 µs (target ≤ 6.9 µs) |
| (1, 128, 1024) | 128 | 64 | 3.17 µs | 3.15 µs | 3.11 / 3.19 µs | 1.5–1.8 µs (target < stock) |
| (1, 1, 1024) | 32 | 32 | 1.57 µs | 1.83 µs | 1.93 / 1.97 µs | launch-bound (golden-only) |
| (1, 1, 16, 128) | 4 | 4 | 1.11 µs | 1.38 µs | 1.42 / 1.65 µs | launch-bound (golden-only) |
| (1, 1, 2048, 2048) | 4096 | 108 | 71.6 µs | 61.3 µs | — | 49–56 µs |

Gap at the prefill gate shape `(1, 128, 3072)`: 1.12–1.22× of the 6.9 µs target. Not addressed in Phase 0 (the perf
rounds follow R1–R3). Where the design's lamps point for the perf round: at 4 tiles per core `cb_depth_blocks = 1`, so
read → convert → write serialize on every core (overlap lamp: smaller blocks with all reads issued up front, trid
tagged), and 96 cores pay launch skew (grid-synchronization lamp: `MIN_TILES_PER_CORE ∈ {2, 4, 8}`). Neither has been
measured yet; the bottleneck is not yet classified (no ablation run).
