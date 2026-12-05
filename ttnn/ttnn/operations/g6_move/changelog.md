# Changelog: g6_move

## Phase 0 — Core Implementation
- **Date**: 2026-12-05
- **What was done**: Initial implementation via the incremental pipeline (planner → implementer →
  verifier). The host releases the input, allocates the output with the input's spec, and returns
  without a program at d = 0. Otherwise it dispatches one `generic_op`: a single NCRISC dataflow
  kernel on the shard grid that memmoves each core's shard inside its own L1 with a self-aimed NoC
  read. The kernel uses `ordered_copy` (chunk ≤ |d|, direction by the sign of d, barrier per chunk)
  or `disjoint_copy`. There are zero CBs and no compute kernel.
- **SUPPORTED at Phase 0**: dtype=[bfloat8_b], layout=[TILE_LAYOUT], no shape-derived axes,
  no op-specific axes (== TARGET)
- **Accuracy achieved**: bit-exact. PCC=1.0, max_abs_err=0, rms_err=0, max ULP=0, measured on 6 cases
  (the 4 regime setups × randn plus 2 stress distributions on c1) via
  test_g6_move_precision_baseline.py.
- **Golden suite at Phase 0**: 9 / 9 cells passing (per `verifier_report.json`; every loud bucket 0)
- **Device time**:
  - perf-flagged c1 overlap-from-above (d = +4352): ≈ 873 ns median
  - disjoint: ≈ 790 ns
  - 64-core launch floor: ≈ 728 ns
- **Issues encountered** (verifier fixes):
  - Added the BB-21 profiler zones (`G6_MOVE_PLAN/COPY/BARRIER/RETIRE`) and verified them in the
    profiler build.
  - Replaced the hard-coded `16` in the kernel with `L1_ALIGNMENT`.
  - Added `MAX_CHUNK_BYTES` to the Python program-cache key.
  - Split the builder into `build_program_for(shard_bytes, grid, max_chunk_bytes)`, with the knob
    resolved in one place.
  - Removed an unused import.
  - No drift: `xpass_drift`, `supported_fail` and `xfail_wrong_mode` were all 0.
- **Tests added**:
  - test_g6_move.py (planner, acceptance)
  - test_g6_move_precision_baseline.py
  - test_g6_move_kernel_regimes.py: pinned-address kernel test covering d < 0, small |d| and the
    chunk knob, none of which the allocator can produce
  - perf/test_g6_move_perf_bench.py: device-ns bench run through `eval/eval_test_runner.sh`
