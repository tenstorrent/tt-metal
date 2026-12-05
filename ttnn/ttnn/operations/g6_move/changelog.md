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

## Refinement 1 — Speed up the perf-flagged production move (overlap from above, d = +4352)
- Date: 2026-12-05
- What was done:
  - Reused: the one kernel source, the regime selection from the common RT addresses, the
    MAX_CHUNK_BYTES knob, the BB-21 zones, the Python cache.
  - Added `NUM_MOVERS` (default 2, single host source → kernel count + CT args 3/4, in the cache
    key): the same kernel source is built for NCRISC/NoC0 (mover 0) and BRISC/NoC1 (mover 1). Bytes
    are partitioned with no cross-RISC dependency: two halves for `disjoint_copy`; for
    `ordered_copy` by residue modulo |d| along the copy order (a byte is written over the source of
    the byte |d| earlier, same residue), so each mover runs its own hazard chain.
  - Added `INFLIGHT_DEPTH` m (default 1, CT arg 2, in the cache key): ordered segments cut into
    `align_down(chunk/m, 16)` sub-chunks, W = min(m, sub-chunks per segment) reads in flight under
    trids 1..W via `dataflow_kernel_lib::set_read_trid` / `async_read_barrier_with_trid`, each
    trid wait in its own `G6_MOVE_TRID_BARRIER` zone. m = 1 keeps the untagged barrier-per-chunk
    schedule.
  - Copy loop rewritten as one flat item loop with incremental cursors (a nested-loop first draft
    cost ~15–20 cycles/item and put R=1 ~100 ns behind Phase 0 on up_tile).
- Perf (bench medians, ns, same-session A/B): up_half 847–868 → 809–817; down_half 905 → 826–843;
  up_full 782 → 768; up_tile 1208 → 1156–1201; golden L0 above_half 825, L2 above_full 716.
  - Trid depth sweep (R=1): up_half m=1/2/4/8 = 916/970/1175/1589; up_tile 1331/1712/2757/5133.
    Ablations: untagged no-wait ~25 ns/read (issue-bound), +set_read_trid ~15–20 ns/read, +trid
    wait ~25 ns/read. The hazard chain is RISC-issue-bound, so trids cost more than the latency
    they hide; lever parked at m = 1 as a live knob.
  - Remaining headroom: ~80 ns over the ~730 ns launch floor (≈40 ns copy + ≈40 ns one barrier
    round trip per mover). Next lever: drop the per-chunk barrier if NoC self-read request
    ordering can be proven; not attempted (contract forbids unproven ordering).
- Accuracy achieved: bit-exact (PCC=1.0, relative RMS=0) on c1 (1,1,2048,256) all regimes and the
  60 pinned-address kernel cases.
- Golden test progress: 9/9 passing
- Issues encountered: trid pipelining measured slower at every m > 1 (see above).
- Tests added:
  - test_g6_move_kernel_regimes.py: parametrized over `depth` m ∈ {1,2,4} × `movers` R ∈ {1,2}
    (60 cases; inverted-order mutation fails 42/60)
  - perf/test_g6_move_depth_sweep.py: device-ns sweep of m × R on up_half/down_half/up_tile/up_full
