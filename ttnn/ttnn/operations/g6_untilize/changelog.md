# Changelog: g6_untilize

## Phase 0 — Core Implementation
- **Date**: 2026-11-27
- **What was done**: Initial implementation via incremental pipeline (planner → implementer → verifier).
  Regime `row_gather`: the reader (NCRISC/NoC0) and writer (BRISC/NoC1) gather 64-B face-row pieces of the
  TILE input straight into row-major positions of one CB, and the writer stores whole ROW_MAJOR pages with
  `write_sticks_after_untilize`. One `generic_op` dispatch on one 8×4 rectangle, no compute kernel.
  Implementer-measured device kernel duration on `(1,1,32,128)`: 2389 → 1910 ns (bank stagger) → 1601 ns
  (gather split across both RISCs and NoCs); incumbent 2.17 µs.
- **SUPPORTED at Phase 0**: dtype=[uint32], layout=[TILE]; no shape-derived or op-specific axes (TARGET
  reached).
- **Accuracy achieved**: bit-exact. 0 mismatches, max ULP 0, PCC = 1.0, max_abs_err = 0, rms_err = 0 on
  4 input distributions of the production shape (full range, odd values above 2^24, sign bit set,
  index-coded) via `test_g6_untilize_precision_baseline.py`. BB-22 limits tests to the production shape.
- **Golden suite at Phase 0**: 6 / 6 passing. Verifier CLI: 2 supported_pass, 0 loud categories
  (`verifier_results/verifier_report.json`).
- **Issues encountered** (fixed by the verifier):
  - `derive_block_tile_cols` bound `ROW_BLOCK_DEPTH` / `L1_OP_BUDGET_BYTES` as default arguments, so a
    tuned knob never reached the block-size derivation. Both are now passed at call time.
  - The descriptor cache key lacked `L1_OP_BUDGET_BYTES` (BB-07). `_knob_key()` is now the single list of
    program-shaping knobs.
  - `validate()` refuses non-32×32 input tiles. Kernel `static_assert`s pin the host tile counts to the CB
    tile and use `NOC_DRAM_READ_ALIGNMENT_BYTES`.
  - The reader's reserve wait has its own profiler zone. `l1_ledger.md` updated to match the code.
- **Tests added**: `test_g6_untilize.py` (acceptance, 11 cases), `test_g6_untilize_precision_baseline.py`
  (4 distributions).
- **Refinement queue**: empty. TARGET − SUPPORTED = ∅, and the only cell (4 tiles) is below the
  perf-measurement threshold of `perf_rules.txt` (see `op_requirements.md`).

## ttnn call signature and native fallback (2026-12-03)
- **Date**: 2026-12-03
- **What was done**: `g6_untilize` now takes every call form ttnn.untilize takes (same positional and keyword arguments). The generated entry point is kept as `_g6_untilize_strict`; the public `g6_untilize` wraps it.
  - A call the op cannot take (refused before any program is built: dtype, layout, rank, placement or an argument this op does not have) runs ttnn's own `untilize` and returns what ttnn returns, so the op never takes fewer calls than ttnn. `FALLBACK_CALLS` counts them; `NATIVE_FALLBACK = False` gives back the strict contract (a refusal raises). The golden suites and the unit tests of this op set it to False (conftest fixture `_strict_no_native_fallback`).
  - The signature helpers are named `_sig_refuse` / `_sig_same_placement`, so they cannot shadow an op's own `_refuse`.
- **Tests**: golden and unit suites unchanged in what they check (strict contract); ttnn's own unit tests run against the op through a shim: see the group 6 notes.

## Refinement 1 — g6_untilize answers every ttnn.untilize call itself (no native fallback)
- Date: 2026-12-03
- What was done:
  - **Call forms recorded.** A pytest plugin (`tests/.../g6_untilize/ttnn_calls/untilize_shim_plugin.py`) records
    every `ttnn.untilize` call of ttnn's own tests: `test_untilize.py`, `test_untilize_with_unpadding.py`,
    `test_tilize_with_val_padding.py`, `test_tilize.py::test_tilize_untilize_fp32_roundtrip`,
    `test_tilize_untilize_2D.py`, `test_untilize_bfloat8_b.py` and `test_to_layout.py::test_untilize_int32_t`.
    That is 1093 calls in 966 distinct forms, 9 of which stock raises on. With `G6U_SHIM=g6` the same plugin
    routes the calls to `g6_untilize` and counts refusals.
  - **Three regimes, one dispatch each** (see `op_design.md` § Refinement 1):
    - `row_gather` (Phase 0 gather): 4-byte dtypes up to 16 valid tiles.
    - `tile_untilize`: tile reader + compute `untilize` helper + writer.
    - `local_shard`: compute only, zero copy, CBs backed on the input and output shards.
    - Zero-volume inputs dispatch nothing and return an empty ROW_MAJOR tensor.
  - **Any placement.** Inputs are read through a TensorAccessor (interleaved, legacy-sharded or ND-sharded, DRAM
    or L1). Both writers share the new `g6_untilize_store.hpp`, which maps each row onto the output's pages:
    split across shard pages, with padded page rows skipped.
  - **dtypes.** SUPPORTED now covers uint32, int32, float32, bfloat16, bfloat8_b (output bfloat16), uint16 and
    uint8. uint8 and the 4-byte dtypes go through pack_untilize with `UnpackToDestFp32` + `fp32_dest_acc_en`,
    which is bit-exact (checked with NaN, ±inf, -0.0 and a subnormal).
  - **Arguments.** `use_multicore` is accepted (always multicore). `sub_core_grids` picks the cores (per-core
    runtime args replace the coordinate-derived split). `memory_config` sets the output placement; a
    WIDTH_SHARDED shard height becomes the physical height, as ttnn does. The call-level errors mirror ttnn's
    messages.
  - **CB budget against live L1.** The budget is `min(L1_OP_BUDGET_BYTES, lowest allocated L1 address)`, read
    per call from the memory view; the block shape is part of the cache key.
  - **Fallback removed.** `NATIVE_FALLBACK`, `FALLBACK_CALLS`, `_prefer_native` and the `ttnn.untilize` call are
    deleted, along with the conftest fixtures that toggled them (unit and golden). The public `g6_untilize` is
    the strict entry point.
- Accuracy achieved: bit-exact (PCC = 1.0, relative RMS = 0) against `ttnn.untilize` on all 957 non-raising call
  forms, covering shapes from `[1,1,32,128]` to `[4,4,256,512]` / `[1,1,2048,2048]`, ranks 2–5 and every
  placement pair. Exception: the two forms below have a padded-shape difference only.
- Golden test progress: 6/6 passing (the suite's cells are unchanged; `feature_spec.py` untouched, only the
  fallback fixture was removed from its conftest).
- ttnn's own tests with `ttnn.untilize` routed to `g6_untilize`: 2017 passed, 13 skipped, 0 failed; 1141 calls,
  0 refused. The 16 raises are all cases where stock raises too, with the same message.
- Issues encountered:
  - The CB region clashed with resident L1 buffers (sharded inputs, L1 outputs). Fixed with the live-L1 budget above.
  - uint8 tiles came out as zeros through srcA. Fixed with `UnpackToDestFp32`.
  - row_gather is about 3× slower than stock at 1024 tiles (one 64-B NoC read per face row). Fixed by routing 4-byte
    tensors above 16 tiles to `tile_untilize`. Measured crossover on uint32: 16 tiles gather 1923 ns vs tile
    2075 ns; 32 tiles gather 2689 ns vs tile 2273 ns.
  - Sharded→sharded on the same grid was 6–7× slower over the NoC. Fixed by the zero-copy `local_shard` regime.
  - Known difference (2 forms, `test_untilize_multicore_nd_shard_unaligned_height_to_legacy_shard[interleaved-*]`):
    for an ND-sharded input with an unaligned height written to an INTERLEAVED output, stock's output padded shape
    keeps the input's tile-padded height (e.g. `[4,127,128]` → padded `[4,128,128]`). The Python tensor-creation API
    cannot express a ROW_MAJOR padded shape, so g6 returns padded = logical there. Values, shape and memory config
    match, and ttnn's test passes.
  - Balancing the busiest core with narrower `tile_untilize` blocks was measured and reverted: `[4,4,256,512]`
    bf16 went from 1.00× to 1.76× stock, because per-block overhead dominates.
- A/B against stock, device kernel duration (median of 3 after a warm call, `TT_METAL_DEVICE_PROFILER`,
  `probes/perf_ab_probe.py`):
  - Production case (Qwen #2235) `[1,1,32,128]` uint32 DRAM: g6 1393 ns vs stock 2170 ns (0.64×). Phase 0 was
    1601 ns, so the flagged perf case improved.
  - Faster than stock: u32 `[1,1,1024,1024]` 0.95×, i32 `[1,1,256,2048]` 0.90×, f32 `[2,3,256,512]` 0.89×,
    bf16 `[1,1,32,128]` 0.90×, bf16 `[1,1,2048,2048]` 0.89×, bf16 `[2,3,50,70]` 0.88×, bfp8_b `[2,2,256,512]`
    0.94×, bf16 L1 `[1,1,1024,1024]` 0.75×, bf16 DRAM → height-sharded ×8 0.82×.
  - Ties (within 2%): bf16 `[4,4,256,512]` DRAM 1.00×; uint32 height-sharded ×8 `[1024,512]` 1.01×.
  - Losses: bf16 `[1,1,32,8192]` DRAM 1.15× (4.62 vs 4.04 µs; a single tile row split into 2-tile blocks over
    110 cores; balancing the split made it worse); bf16 height-sharded ×8 `[1024,512]` 1.06× (2.74 vs 2.58 µs) and
    width-sharded ×8 `[256,1024]` 1.11× (1.75 vs 1.58 µs), both `local_shard` (≈ 160 ns over stock; dropping the
    reader kernel did not move it). None of these is a production scenario. Before this refinement these calls ran
    stock through the fallback.
- Tests added: `test_g6_untilize_ttnn_calls.py`, which replays all 966 recorded forms against `ttnn.untilize`
  (values, shape, padded shape, dtype, layout, memory config, or the same error) and adds a no-fallback check of
  the module. It also adds `ttnn_calls/` (the shim plugin and `ttnn_untilize_call_forms.json.gz`). In
  `test_g6_untilize.py`, `test_rejects_keywords` / `test_rejects_inputs` became `test_accepts_ttnn_keywords`,
  `test_accepts_former_refusals` and `test_rejects_host_tensor`: refusals this refinement removes on purpose.
