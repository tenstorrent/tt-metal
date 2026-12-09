# Changelog: gen_move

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
  test_gen_move_precision_baseline.py.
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
  - test_gen_move.py (planner, acceptance)
  - test_gen_move_precision_baseline.py
  - test_gen_move_kernel_regimes.py: pinned-address kernel test covering d < 0, small |d| and the
    chunk knob, none of which the allocator can produce
  - perf/test_gen_move_perf_bench.py: device-ns bench run through `eval/eval_test_runner.sh`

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
  - test_gen_move_kernel_regimes.py: parametrized over `depth` m ∈ {1,2,4} × `movers` R ∈ {1,2}
    (60 cases; inverted-order mutation fails 42/60)
  - perf/test_gen_move_depth_sweep.py: device-ns sweep of m × R on up_half/down_half/up_tile/up_full

## Refinement 2 — gen_move answers every ttnn.move call itself
- Date: 2026-12-07
- What was done:
  - Signature is now ttnn.move's: `gen_move(input_tensor, *, memory_config=None)`.
    - Error kinds mirror stock:
      - TypeError for a bad argument, a positional memory_config or an unknown keyword (the
        optional `out` / `output_tensor` / `optional_tensor` outputs are not ttnn.move arguments);
      - RuntimeError for a host tensor, a released input, sharded → interleaved, sharded across
        buffer types, a ROW_MAJOR page cut, and a DRAM-sharded move that has to copy (stock
        refuses that one after the release; mirrored, `DRAM_SHARDED_MOVES` = False).
    - A sharded input given a sharded memory_config keeps its own shard spec, as stock does.
    - The output's tensor topology is the input's when a program runs, the fresh allocation's
      otherwise, as stock does.
    - SUPPORTED widened to every dtype (bf16, fp32, bf8b, bf4b, uint8/16/32, int32) and both
      layouts.
    - Every rank (0–8) and zero volume are handled (no program for an empty buffer).
  - Reused: the Phase 0 / R1 self-move kernel (`l1_self`).
    - Its region is now `B = TensorSpec.compute_consumed_memory_bytes_per_bank`.
    - Its grid is the shard grid (any sharding) or every L1 bank core (L1 interleaved, one bank
      per worker core).
  - Added (each a different mechanism, so its own kernel):
    - `dram_stage` / `l1_stage`: `gen_move_stage_reader/writer.cpp`. Every bank's region is
      memmoved through a 4 × 16 KiB L1 ring.
      - It uses the same hazard walk (shared header `gen_move_walk.hpp`): residue slices over up
        to 13 cores per DRAM bank.
      - When a bank has one mover, it walks sequentially with chunks ≫ |d|. This is legal once
        staged: every chunk is in L1 before any of it is written, and reads run ahead in batches
        of 2.
      - `l1_stage` is picked per call when B/|d| ≥ 4 and the ring lies below both buffers.
    - `relayout` (memory_config change), output page p ← input page p:
      - push (`gen_move_relayout_reader/writer.cpp`, strided page assignment): stream; or
        **stash** (each L1 bank core self-copies its source region, then a multicast-released
        global barrier) when an L1-interleaved source may be overwritten; or two-phase (DRAM
        source overlap);
      - **pull** (`gen_move_relayout_pull.cpp`): the shard cores read their own pages straight
        into their shards, for L1 outputs on ≤ 32 cores. Pushing into few shard cores was
        2–2.6× slower than stock.
    - Profiler zones are opt-in (`PROFILE_ZONES`, define `G6_MOVE_ZONES`). Compiled in, they cost
      ~35 % of the c1 kernel time (630 → 411 ns).
  - Knobs: one source each, all in the Python cache key, swept with
    `G6_MOVE_KNOBS=... perf/test_gen_move_vs_stock.py`.
    - STAGE_SLOT_BYTES 16384, RESIDUE_CHUNK_BYTES 4096, STAGE_DEPTH 4, STAGE_READ_BATCH 2,
      MIN_SEG_BYTES 4096, MOVERS_PER_BANK_MAX 13, STAGE_MIN_CHAIN 4.
    - RELAYOUT_BLOCK_PAGES 8, RELAYOUT_DEPTH 2, RELAYOUT_STRIDED 1.
    - PULL_BARRIER_PAGES 0, PULL_MAX_SHARD_CORES 32.
    - DRAM_LOCAL_CORES 0: bank-nearest cores measured 3–27 % slower; parked.
- Accuracy achieved: bit-exact (values compared bit for bit against the stored input and against
  stock's output) on every case of test_gen_move_ttnn_calls.py (202 cases) and the golden suite.
- Golden test progress: 9/9 passing.
- A/B vs stock, device kernel ns, median of 11, same session (`perf/test_gen_move_vs_stock.py` +
  `gen_move_vs_stock_report.py`), g6/stock:
  - Wins:
    - DRAM: small-d 0.57–0.59, small tensor 0.59.
    - L1 interleaved: 0.10–0.35. L1 height-sharded long chain: 0.49.
    - c1 production (bf8b BS, above_half): 0.86 (411 vs 487).
    - Relayout:
      - DRAM→L1 0.93, L1→DRAM 0.93;
      - DRAM→BS 0.94, DRAM→HS 0.52;
      - L1→HS (stash pull) 0.73, L1→BS (stash push) 0.87.
  - Ties (inside the ~3 % noise band):
    - intimg OFT32 bf16 DRAM 0.99, intimg OFT16 fp32 DRAM 1.03, DRAM 2 MB disjoint 1.02.
    - All three are disjoint DRAM moves at ~400 GB/s, DRAM-bandwidth bound like stock.
  - Losses: none. The previously supported case (c1) went from 1.29× stock to 0.86×.
- Shim: tests/ttnn/unit_tests/operations/reduce/test_intimg.py with ttnn.move → gen_move
  (shim/gen_move_shim_plugin.py): 12 calls, 0 refusals, 10 passed.
- Issues encountered:
  - Stock returns unrelated bytes for two forms, and the op returns the input's values instead:
    - DRAM interleaved → DRAM sharded (stock allocates at d = 0 and launches nothing);
    - DRAM ROW_MAJOR → width/block shards (page cut; the op raises, as stock does from L1).
  - Putting the relayout writer on NoC0 (both DM RISCs on one NoC) hangs; that knob was removed.
- Tests added:
  - test_gen_move_ttnn_calls.py: the refusal-file form, test_intimg's pattern, a dtype × layout ×
    DRAM/L1 × setup grid, ranks 0–8 and zero volume, L1/DRAM sharding, memory_config forms,
    long chains, argument errors, and every plan pinned; all compared with stock.
  - test_gen_move.py: `test_gen_move_rejects_non_block_sharded` became
    `test_gen_move_answers_non_block_sharded`. The refinement overturns that refusal.
  - perf/test_gen_move_vs_stock.py + perf/gen_move_vs_stock_report.py.
  - shim/gen_move_shim_plugin.py.
