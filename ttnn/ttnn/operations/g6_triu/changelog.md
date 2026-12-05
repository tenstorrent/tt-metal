# Changelog: g6_triu

## Phase 0 — Core Implementation
- **Date**: 2026-12-05
- **What was done**: Initial implementation via the incremental pipeline (planner → implementer → verifier).
  - **Regime**: the tile-class stream from op_design.md. Two data-movement kernels, no compute kernel.
  - **Reader** (NCRISC / NoC0): reads only the keep/edge tiles of its cyclic tile list, with one reserve/push and
    one read barrier per block. It clears edge-tile row prefixes in L1 with `fill_l1_range`.
  - **Writer** (BRISC / NoC1): writes zero tiles from a `prepare_zero_tile` page before waiting on the reader,
    then the block's keep/edge slots. It calls `writes_flushed` before each pop and issues one write barrier at
    kernel end.
  - **Knobs**: single source in `g6_triu_program_descriptor.py`:
    - `BLOCK_TILES_REQUEST`: None = the whole per-core assignment, clamped by the BB-05 L1 cap.
    - `CB_DEPTH_BLOCKS`: 2, effectively 1 when a core has one block.
    - `MIN_TILES_PER_CORE`: 1 = fill the grid.
  - **Diagonal**: clamped to [-H, W] on the host and passed as a common RT arg. The descriptor is cached per
    plan, and only the addresses and `d` are rewritten per call.
  - **Advisory deviation**: `tensor_w_tiles`, `tensor_h_tiles` and `num_cores` are CT args (they are part of
    the cache key anyway), and the classifier walks the cyclic list without divisions.
- **SUPPORTED at Phase 0**: dtype=[bfloat16], layout=[TILE_LAYOUT], which equals TARGET. `diagonal` takes any int.
- **Accuracy achieved**: bit-identical. PCC=1.0, max_abs_err=0, rel_rms_err=0, max ULP=0 and got/true ratio ≡ 1,
  measured on 4 shapes via test_g6_triu_precision_baseline.py. Special values (NaN, ±inf, -0.0, subnormals) are
  also bit-exact.
- **Golden suite at Phase 0**: 23 / 23 passing: 11 supported_pass + 12 regression rows; 0 supported_fail /
  xpass_drift / xfail_wrong_mode (`verifier_report.json`). Graded with `EVAL_CAPTURE_L1=0`.
- **Device kernel time** (110-core Blackhole): c1 ≈ 4.1 us, c4 ≈ 4.0 us, c2 ≈ 36.3 us, c3 ≈ 3.0 us.
- **Issues encountered**:
  - Verifier fix: the reader's element size was hard-coded to 2 B. It is now derived from the `page_bytes` CT
    arg (DRY), with a static_assert that the page is a whole 32x32 tile.
  - Harness: with the default `EVAL_CAPTURE_L1=1`, the three `test_regression.py::test_validation` cases with
    DRAM inputs fail with `L1ProfilingError: peak_total=0`. The op correctly raises before allocating anything.
    Escalated as a harness issue; not an op defect.
- **Tests added**: test_g6_triu.py (acceptance), test_g6_triu_debug.py (knob coverage),
  test_g6_triu_precision_baseline.py.
- **Refinement queue**: perf only (TARGET == SUPPORTED). R1 host-knob co-tune, R2 cross-RISC rebalance, R3
  in-flight depth / issue order. All target the flagged c1 profile.

## Refinement 1 — Co-tune the exposed host knobs on the flagged c1 profile
- Date: 2026-12-05
- What was done:
  - Added a host knob `CORE_ASSIGNMENT` ∈ {"cyclic", "contiguous"} in `g6_triu_program_descriptor.py` (single source).
    The plan carries `core_assignment` and `tile_stride` (num_cores for cyclic, 1 for contiguous), and `core_assignment()`
    derives each core's `first_tile`. The kernels' cursor stride CT arg was renamed `num_cores` → `tile_stride`; there
    is no other kernel change.
  - Swept on device: min_tiles {1, 2, 3, 4, 5, 6, 8} x assignment {cyclic, contiguous} on c1/c4/c2; block {whole, 2,
    4, 8, 16} x depth {2, 3} on c2 and c1.
  - New defaults: `MIN_TILES_PER_CORE = 4`, `CORE_ASSIGNMENT = "contiguous"`. `BLOCK_TILES_REQUEST = None` and
    `CB_DEPTH_BLOCKS = 2` are unchanged, because block and depth moved nothing beyond noise.
  - Device-ns medians of 3 runs, old → new:
    - c1: 3825 → 3525 (−7.8%)
    - c4: 3788 → 3493 (−7.8%)
    - c2: 36.0 → 33.8 us (−6.0%)
  - Contiguous beat cyclic on c2 as well, even though the design ranked cyclic first for read balance.
  - Single runs varied by about ±5% (one c1 run came in at 3292 ns), so the decision was made on repeated medians.
- Accuracy achieved: bit-exact (PCC=1.0, relative RMS=0) on every swept shape: 512², 2048², 96x320 and 32².
- Golden test progress: 23/23 passing.
- Issues encountered:
  - A tracy-capture crash (exit 3, no trace written) on an 84-op profile run. The tests passed, and the run
    succeeded at 48 ops.
  - Finding: c1 stays at ≈2.2x its bandwidth bound (≈1.6 us). Every core-count setting lands at 3.5–4.0 us, which
    points at fixed per-core latency (the serial read→barrier→write chain) rather than bandwidth. That is R2/R3
    territory.
- Tests added:
  - `test_g6_triu_sweep.py`: an env-driven knob sweep for profiling, bit-exact checked.
  - `test_g6_triu_debug.py::test_knobs`: now parametrized on assignment, with cyclic cases added and contiguous as
    the default path.
