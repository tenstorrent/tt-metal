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

## Perf 1 — perf tournament (round 1 of 1)
- Date: 2026-12-09. Chip 0, Blackhole p150b. SUPPORTED unchanged.
- Focus: LOOSE_CASES[0] (flagged), c1 (1,1,2048,256) bfloat8_b TILE, L1 BLOCK_SHARDED (0,0)-(7,7),
  shard (256,32), d = +4352 B per core. It holds 512 tiles. Guard set: c1_d0, c1_full and
  c1_lowest (the same cell under the other storage setups). Device = DEVICE KERNEL DURATION,
  median of launches 2..12 in one process. Host = wall time of the Python call alone, median of
  launches 2..12 (`generated/meta/gen_move/bench/bench_cases.py`).

### Measured breakdown (before)
- Device ablation: the l1_self kernel at pinned src/dst, 64 cores, R = 2
  (`perf_experiments/host_breakdown/test_device_ablation.py`):

  | case | ns | what it is |
  |---|---|---|
  | floor (src == dst) | 202 | launch + plan |
  | disjoint, d = +8704 | 333 | floor + one 4352-B self read per mover + one barrier |
  | **overlap, d = +4352 (focus)** | **404** | floor + two dependent read round trips per mover |
  | overlap, d = +1088 | 778 | floor + eight dependent read round trips |

  - The disjoint copy is ~130 ns over the floor: one NoC transfer's latency plus 4352 B at
    60 B/cycle. That is at its DM roofline, so no idea targeted it.
  - The focus case pays ~70 ns more: one extra dependent round trip (a full read barrier per
    chunk).
- Host, per step (`test_host_steps.py`, `test_dispatch_steps.py`, real pass):

  | case | gen_move | stock | gen_move's steps |
  |---|---|---|---|
  | d = 0 | 112 us | 54 us | allocate ~40, deallocate ~8, `_cache_key` 21 us × 2 per call, region_bytes ~11, validate ~7 |
  | d ≠ 0 | 167 us | 83 us | adds generic_op ~37 and descriptor rebuild 3–11 |

- Ranked bottlenecks:
  1. Host Python overhead, ~60 us per call on every case. It decides d = 0, where neither
     implementation launches a program.
  2. The overlap regime's second dependent round trip, ~70 ns.
  3. The disjoint copy, at roofline, so not targeted.
- Operator findings: confirmed. The device already beat stock, and the loss was host time.
- Instrumentation: the op's G6_ZONE scopes (opt-in, define `G6_MOVE_ZONES`) are kept. The
  `perf_instrumentation.hpp` header does not exist in this checkout. G6_MOVE_FLUSH replaces
  G6_MOVE_BARRIER on the new path.

### Portfolio and verdicts
- **host_fast_path** (operator candidate 1): **WIN**, host us per call:

  | variant | c1_d0 | c1_half | c1_full | c1_lowest |
  |---|---|---|---|---|
  | stock | 55.4 | 82.5 | 83.3 | 81.4 |
  | baseline | 115.2 | 167.6 | 167.6 | 162.0 |
  | one lookup | 64.5 | 109.8 | 110.4 | 106.8 |
  | + raw bindings | 58.7 | 105.7 | 107.2 | 105.1 |
  | + prebuilt descriptor + custom hash | 59.2 | 95.3 | 94.9 | 92.9 |
  | lean key | 56.8 | 92.7 | 92.6 | 90.6 |

  - Domain: everywhere. The l1_stage, dram_stage, L1 interleaved and RM height-sharded cells
    are all faster, by 70–110 us per call. Relayout was flat in isolation.
  - TensorSpec, Shape and Tile hash by id, so a value key plus spec equality is used.
  - Artifacts: `tests/ttnn/unit_tests/operations/gen_move/perf_experiments/host_fast_path/`.
- **overlap_write_flush** (operator candidate 2): **WIN**. A self-aimed write plus
  `writes_flushed` per chunk replaces the read plus read barrier.

  | variant | floor | up_half | up_full | up_tile | down_half |
  |---|---|---|---|---|---|
  | read (op) | 202 | 409 | 324 | 779 | 430 |
  | **write** | 205 | **376** | 330 | **650** | **396** |
  | write_state | — | 389 | 341 | 628 | — |
  | posted | — | 375 | 313 | 638 | — |
  | mixed | — | 403 | — | — | — |

  - posted is not graduatable: posted writes return no ack, so no guarantee the bytes have
    landed at exit.
  - Domain: everywhere. Overlap is 7–38 % faster for both signs of d, |d| from 16 B to S − 16,
    R = 1 and 2, and S = 2176, 8704 and 17408. Disjoint is flat (±2 %).
  - Correctness: 396/396 bit-exact. The watcher run was clean.
  - Caveat: a no-wait negative control also passed, so correctness rests on the API contract.
    `noc_async_writes_flushed` waits until the writes have departed, i.e. the source has left L1.
  - Artifacts: `perf_experiments/overlap_write_flush/`.
- Nulls: none were floated. Only two ideas had headroom; the disjoint copy is at roofline.

### Graduated (both non-conflicting: host vs kernel), each as the op's one path
1. **overlap_write_flush** (commit "Perf 1: gen_move l1_self overlap regime ...").
   - `gen_move_reader.cpp` now uses a self-aimed `async_write`, `async_writes_flushed` per
     overlapping chunk, and one `async_write_barrier` at the end.
   - Deleted: the read path, the INFLIGHT_DEPTH trid pipeline (CT arg, knob, tests' `depth`
     axis), and the `local_copy_helpers_dataflow` include.
   - No carve-out.
2. **host_fast_path** (commit "Perf 1: gen_move host fast path ...").
   - Every call goes through `_entry()`: one lookup by (memory_config, page count, knob tuple),
     verified by spec equality. validate() runs fully on a miss. The dynamic checks and the
     SUPPORTED re-check run on every hit.
   - The entry holds the out spec, region, plan, programs, the relayout src_info / key and the CB
     base.
   - `CachedProgram.descriptor()` builds its descriptor once, with `custom_program_hash`, and
     patches the common RT args in place.
   - Raw `deallocate` / `allocate_tensor_on_device` / `generic_op` bindings.
   - Deleted: the per-call double `_cache_key`, per-call region_bytes and the per-call descriptor
     rebuild. The relayout branch uses the same entry; no carve-out.

### Whole op, before → after (guard set)

| case | device ns, gen_move | device ns, stock | host us, gen_move | host us, stock |
|---|---|---|---|---|
| **c1_half (focus)** | **408 → 370 (374 re-run)** | 469 | **162.3 → 102.4** | 81.2 |
| c1_full | 321 → 321 (319) | 405 | 179.2 → 94.8 | 88.4 |
| c1_lowest | 321 → 321 | 401 | 158.6 → 84.3 | 109.7 (noisy) |
| c1_d0 | no program (unchanged) | no program | 113.4 → 56.8 (56.4 re-run) | 54.1 (54.3) |

- One program per call when d ≠ 0, none at d = 0, as before.
- The lead's move.csv A/B (Panoptic c1, disjoint) was not re-run. Its regime is c1_full's, which
  is unchanged on device.
- Golden 9/9 throughout. Op tests: 236 passed (ttnn_calls, acceptance, kernel regimes,
  precision).
- Remaining host gap to stock:
  - d = 0: +2.1–2.7 us (~4 %), just above the noise band. allocate + deallocate cost ~48 us
    both sides. The rest is ~6 binding calls, each ~1 us cold after a synchronize.
  - d ≠ 0: +6–21 us. Almost all of it is inside generic_op (~30 us), which Python cannot reach.
- Operator's lead goal: device time wins on every case, and programs per call tie. Host time
  still loses at d = 0 by ~4 % and at d ≠ 0 by 7–26 %. Host gaps were halved but not closed.

### Operator candidates
- operator candidate 1: graduated.
  - Host us: c1_d0 113.4 → 56.8, c1_half 162.3 → 102.4, c1_full 179.2 → 94.8,
    c1_lowest 158.6 → 84.3.
  - Guard-set device ns unchanged: c1_half 370 → 374, c1_full 321 → 319.
- operator candidate 2: graduated.
  - Guard-set device ns: c1_half 408 → 370, c1_full 321 → 321, c1_lowest 321 → 321; pinned
    d = +1088 778 → 653.
  - Host unchanged.

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| dataflow_kernel_lib local-copy helpers (`local_copy_helpers_dataflow.hpp`: `local_addr` / `set_read_trid` / read-based local copy) | capability | Only a self-aimed READ (destination = typed buffer) is offered for an in-L1 local copy. There is no self-aimed WRITE form with a "source departed" wait (writes_flushed), which is what a memmove hazard chain needs. The kernel uses the core `Noc` API (`async_write` with `CoreLocalMem` src/dst, `async_writes_flushed`, `async_write_barrier`), not raw LLK. | 409 (pinned up_half, read + barrier) | 376 (write + flush) | gen_move_reader.cpp:112 |

## Perf 2 — perf tournament (round 2 of 2): host time
- Date: 2026-12-09. Chip 0, Blackhole p150b. SUPPORTED unchanged. Metric of this round (the
  lead's): host us per call, with device ns and programs per call held. Focus: LOOSE_CASES[0]
  c1_half (flagged); guard set c1_d0, c1_full, c1_lowest. Host = median of launches 2..12 of a
  plain bench run, then the median of 3 runs; stock measured in the same session, as a black box.

### Measured breakdown (before, at efc9a02)
Per-step host us, median of 60 calls, real fast path timestamped inline
(`tests/.../perf_experiments/host_breakdown_r2/test_steps_r2.py`):

| step | c1_d0 | c1_half | c1_full |
|---|---|---|---|
| `_entry` (type/storage/allocated checks, key, knob tuple, spec compare) | 7.3 | 7.9 | 8.1 |
| device() + src buffer_address() | 0.9 | 1.1 | 1.0 |
| deallocate | 7.5 | 6.1 | 5.9 |
| allocate_tensor_on_device | 39.6 | 41.2 | 44.4 |
| dst buffer_address | 0.3 | 0.4 | 0.4 |
| l1_stage_wins + tensor_topology + descriptor patch + update_tensor_topology | — | 5.9 | 5.6 |
| generic_op | — | 25.0 | 25.3 |
| whole call gen / stock | 57.5 / 56.4 | 91.5 / 82.6 | 93.3 / 83.8 |

- Stock's whole d != 0 increment over d = 0 is ~26 us; gen_move's generic_op alone is 25 us, so
  the gap was the Python around it (~6 us) plus `_entry` (~8 us, of which stock pays a similar
  validation share, d = 0 being a near-tie).
- Ranked: (1) generic_op 25 us (headroom only if a cheaper dispatch form exists), (2) `_entry`
  ~8 us, (3) d != 0 glue ~6 us, (4) alloc + dealloc ~47 us (shared with stock; unknown headroom).
- No device stage was targeted (device already beats stock: Perf 1). Zones unchanged.

### Portfolio and verdicts
| idea | verdict | measured (host us, median of 3 runs) | domain |
|---|---|---|---|
| spec_dispatch (operator cand 1): ProgramSpec + ProgramRunArgs overload | **REGRESSION** | generic_op step 27.1 → 42.0 (c1_half), 28.9 → 42.8 (c1_full): a ProgramRunArgs must be rebuilt per call (bindings copy, no in-place patch, 11 us) and C++ rehashes the spec per call | not graduated anywhere |
| spec_dispatch sub-option: MeshProgramDescriptor built once, patched in place | **WIN** | generic_op step 27.1 → 25.0 (c1_half), 28.9 → 25.8 (c1_full), faster in 6/6 runs; device 372 → 369 ns | every CachedProgram (l1_self, l1_stage, dram_stage, relayout, pull) |
| dispatch_glue_trim: skip the descriptor patch when (src, dst) unchanged | **WIN** | whole call c1_half 92.8 → 90.6, c1_full 96.5 → 92.4 (12/12 pairs faster) | every CachedProgram; flat (one compare) when addresses change per call |
| dispatch_glue_trim others: stage-threshold precompute, tuple `_LAST_PLAN`, inlined `_dispatch` | NULL (flat) | inside noise | not graduated |
| entry_trim (operator cand 2): address read doubles as the storage/allocated check, memory_config key, knob setattr clears the cache, hit inlined | **WIN** (d = 0) | c1_d0 56.91 → 54.47, stock 55.45, below stock 3/3; c1_half flat in noise | every call |
| alloc_binding: cheaper allocate/deallocate binding | NULL | every path ends in `create_device_tensor`; force=False / Tensor method flat, shape overload / wrappers +2-4, ttnn.empty +16-21. Sharded alloc costs ~20-25 us more than interleaved inside C++ (sharding args, two Buffer objects) | — |

### Graduated (each its own commit, each the one path, no carve-out, replaced code deleted)
1. entry_trim (`Perf 2: gen_move entry trim ...`): `storage_type()`/`is_allocated()` before the
   release and the post-release `is_allocated()` re-check deleted (buffer_address() raises on host
   / released tensors → validate() raises the same error kind; deallocate(force=True) always
   releases). `_FAST` keyed by memory_config alone, buckets most-recent-first; the 16-knob read on
   a hit replaced by `_KnobWatch` (the descriptor module's `__setattr__`/`__delattr__` clear
   `_FAST`). Known limit: a knob written straight into the module `__dict__` (no repo code does).
2. patch skip (`Perf 2: gen_move CachedProgram skips ...`): `CachedProgram.descriptor()` patches
   only when (src, dst) differ from the last patched pair.
3. prebuilt mesh descriptor (`Perf 2: gen_move dispatches a prebuilt MeshProgramDescriptor ...`):
   `CachedProgram.mesh_descriptor(src, dst, device)` builds the MeshProgramDescriptor once and
   re-points the patcher at the descriptor inside it; both dispatch sites use it (the
   ProgramDescriptor overload's per-call `make_spmd_mesh_program_descriptor` copy is gone).
   `descriptor()` stays for the kernel tests and shares the same patched object.

### Whole op, before → after
Host us, median of 3 plain runs (before: operator r02 logs at efc9a02; after: logs
`generated/meta/gen_move/bench/logs/p2_after/`, stock re-measured in the same session):

| case | gen before | gen after | stock (before session / after session) | device ns gen after (before) | stock device ns |
|---|---|---|---|---|---|
| **c1_half (focus)** | 89.6 | **84.2** | 79.4 / 82.0 | 374 (370) | 467 |
| c1_full | 90.4 | 85.4 | 80.7 / 82.1 | 322 (324) | 400 |
| c1_lowest | 96.0 | 90.1 | 78.2 / 87.6 | 325 (321) | 406 |
| c1_d0 | 56.3 | **51.3** | 55.7 / 53.0 | no program | no program |

- Programs per call unchanged: 1 at d != 0, 0 at d = 0.
- H2 (d = 0): now below stock (51.3 vs 53.0; per-run 51.3/54.4/50.3 vs 53.7/53.0/52.3).
- H1 (d != 0): gap cut from +10-18 us to +2.2 / +3.3 / +2.5 us (+2.7 %, +4.0 %, +2.9 %), at
  or just over the noise band; NOT reproducibly below stock. What is left is inside generic_op's
  C++ dispatch (device_operation launch of a descriptor program, ~23-25 us vs stock's whole ~26 us
  increment), which a Python op cannot reach; the per-run spread (±5 us) exceeds the gap.
- Golden 9/9 at every commit; op tests 236 passed (ttnn_calls incl. all 10 pinned plans,
  kernel regimes, precision, acceptance).

### Operator candidates
- operator candidate 1: not graduated — the ProgramSpec path is +15 us per call (11 us building
  ProgramRunArgs in Python, which the bindings cannot patch in place, plus a per-call spec hash and
  copy in C++). Its sub-option (prebuilt MeshProgramDescriptor) graduated: host c1_half 89.6 →
  84.2 (with 2 and 3 above; generic_op step alone −2.1 us), c1_full 90.4 → 85.4, c1_lowest 96.0 →
  90.1; stock 82.0 / 82.1 / 87.6. Guard-set device ns 374 / 322 / 325 (stock 467 / 400 / 406).
- operator candidate 2: graduated — c1_d0 56.3 → 51.3, stock 53.0; d != 0 flat within noise on
  its own. Guard-set device ns unchanged (no program change).

### Helper bypasses — none
(Host Python only; no kernel changed this round.)

## Perf 3 — perf tournament (round 3 of 3): host time
- Date: 2026-12-09. Chip 0, Blackhole p150b. SUPPORTED unchanged. Metric (the lead's): host us per
  call, device ns and programs per call held. Focus: LOOSE_CASES[0] c1_half (flagged, its full
  config: (1,1,2048,256) bfloat8_b TILE, L1 BLOCK_SHARDED 8x8, shard (256,32), d = +4352); guard
  set c1_d0, c1_full, c1_lowest (512 tiles each). Host = median of launches 2..12 of a plain bench
  run, then the median of 3 runs; stock (black box) in the same session, runs interleaved.

### Measured breakdown (before, at fda0734)
Per-step host us, median of 60 calls, the real fast path timestamped at every C++ crossing
(`tests/ttnn/unit_tests/operations/gen_move/perf_experiments/host_breakdown_r3/test_steps_r3.py`):

| step | c1_d0 | c1_half | c1_full |
|---|---|---|---|
| src buffer_address | 1.45 | 1.52 | 1.52 |
| `x.spec` | 1.43 | 1.28 | 1.34 |
| entry hit (spec compare + registry re-check) | 1.96 | 2.30 | 2.26 |
| device() | 0.38 | 0.45 | 0.44 |
| deallocate | 7.3 | 6.8 | 6.0 |
| allocate_tensor_on_device | 38.9 | 47.0 | 44.3 |
| dst buffer_address | 0.36 | 0.43 | 0.43 |
| glue (l1_stage_wins, regime, plan dict) | — | 2.33 | 2.02 |
| tensor_topology() | — | 1.27 | 1.18 |
| mesh_descriptor() | — | 1.32 | 1.26 |
| update_tensor_topology | — | 0.98 | 0.97 |
| generic_op | — | 24.4 | 25.0 |
| whole call gen / stock | 55.1 / 58.9 | 89.2 / 86.6 | 94.5 / 88.4 |

- Device (one profiled run, unchanged since Perf 2): c1_half gen 372 ns vs stock 472. Kernels and
  their DeviceZoneScopedN zones (gen_move_zone.hpp) untouched this round; no device stage targeted.
- Ranked removable Python buckets: (1) spec read + hit check ~3.6 us, (2) glue + mesh_descriptor
  ~3.6 us, (3) topology carry ~2.2 us. allocate/deallocate (shared with stock, Perf 2 NULL) and
  generic_op's C++ (no Python lever) not targeted.

### Portfolio and verdicts
| idea | verdict | measured host us | domain |
|---|---|---|---|
| entry_memo (operator candidate 1): per-entry memo of the d != 0 decision keyed on (src, dst) — program, plan dict, ready MeshProgramDescriptor; dtype/layout canonicalised to the SUPPORTED objects | **WIN** | bench (median of 3): c1_half 83.3 → 80.5 (stock 83.5), faster 3/3; in-process A/B (3 alternated blocks of 60): half 88.4 → 84.5, full 88.8 → 85.0, d0 53.1 → 53.4 (flat) | every same-spec non-relayout d != 0 call (l1_self, l1_stage, dram_stage); carve-out: DRAM-sharded entries (correctness, see below) |
| spec_check: cheaper hit verification | **NULL** | registry-watch variant −0.6 us (d0) / −0.5..+0.7 (d != 0), noise; `x.spec` 225 ns + compare 132 ns in a hot loop and no binding compares in C++ from the tensor; TensorSpec hashes by id; a composite of attribute reads cannot be complete (alignment not exposed) | — |
| topology_callsite: topology carry + generic_op call form | **NULL** | inlined `_dispatch` −0.6 us in a tail micro-bench, whole call flat (−6.3 / +3.8 opposite signs); tuple io list, direct `__call__`, returning `out`, shorter descriptor (55-char path, no defines/runtime_args objects): flat; skip-if-equal topology +0.4..0.7 (never skips: from_torch gives MeshShape([1]) Replicate, allocate gives MeshShape([1,1]), so the carry is a real label change) | — |

### Graduated (its own commit, `Perf 3: gen_move memoizes ...`, the one path)
- entry_memo. `_Entry` gains `m_src/m_dst/m_plan/m_program/m_mesh`; a d != 0 call whose (src, dst)
  equals the entry's last pair AND whose (possibly shared) CachedProgram still holds that pair goes
  straight to topology carry + generic_op on the memoised MeshProgramDescriptor. The slow branch is
  unchanged code that also fills the memo; nothing was replaced to delete (the memo is the front of
  the same path). Knob writes still empty `_FAST` (`_KnobWatch`), so memos die with them.
- Carve-out (correctness, not measured): DRAM-sharded entries are never memoised, because
  `DRAM_SHARDED_MOVES` lives in gen_move.py, is not cache-watched, and a memo hit would skip its
  refusal after a toggle. Untested placements (dram_stage, l1_stage hit) ride the memo.
- `last_plan()` on a memo hit returns the previous call's dict object (same contents), the sharing
  `_NO_PROGRAM_PLAN` already has.

### Whole op, before → after
Host us, median of 3 plain runs. Before = Perf 2 after (p2_after logs, its own session); after =
`generated/meta/gen_move/bench/logs/p3_after/plain_<case>_<impl>_rep1..3.log`, stock interleaved in
the same session (this session was noisy: stock runs up to 139 us):

| case | gen before (P2) | gen after [runs] | stock this session [runs] | device ns gen after | stock device ns |
|---|---|---|---|---|---|
| **c1_half (focus)** | 84.2 | **78.5** [80.3, 78.5, 78.0] | 91.3 [80.5, 91.3, 139.1] | 376 | 472 |
| c1_full | 85.4 | **81.8** [97.7, 81.8, 81.2] | 90.4 [82.8, 90.4, 92.0] | 323 | 400 |
| c1_lowest | 90.1 | 89.0 [89.0, 87.3, 132.1] | 89.8 [90.6, 89.8, 79.0] | 324 | 406 |
| c1_d0 | 51.3 | 52.4 [56.8, 51.5, 52.4] | 58.7 [52.9, 58.7, 61.4] | no program | no program |

- Goal check: host at or below stock on every case's median (c1_lowest a tie within noise); the
  cross-session before/after is indicative only — the clean evidence of the memo's size is the
  in-process A/B (−3.8 to −3.9 us on d != 0, flat at d = 0). Device ns unchanged (one profiled run
  each, `p3_after/prof_<case>_gen.log`; 372 before on c1_half). Programs per call 1/1/1/0.
- Golden 9/9 before commit; op tests 236 passed (test_gen_move, ttnn_calls, kernel_regimes,
  precision_baseline).

### Operator candidates
- operator candidate 1: graduated — host c1_half 84.2 → 78.5 us (stock 91.3 same session; bench
  A/B 83.3 → 80.5 vs stock 83.5), c1_full 85.4 → 81.8 (stock 90.4), c1_lowest 90.1 → 89.0 (stock
  89.8), c1_d0 51.3 → 52.4 (stock 58.7; path untouched, noise). Guard-set device ns 376 / 323 / 324
  (stock 472 / 400 / 406); move.result.json i=0 not re-run (no kernel or descriptor change).
- Lead's destination-reuse idea: not built (golden contract, lead's call).

### Helper bypasses — none
(Host Python only; no kernel changed this round.)
