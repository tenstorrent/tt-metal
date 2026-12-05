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

## Refinement 2 — Rebalance c1's work across the two data-movement RISCs
- Date: 2026-12-05
- What was done:
  - Measured first: per-RISC kernel durations put BRISC (writer) on the critical path everywhere (c1: BRISC 3.53 /
    NCRISC 3.1 us; c2: 34.4 / 19.8 us). Ablation by moving the edge mask to the writer ("owner") dropped NCRISC to
    1.4 us with no change to the wall. So on c1 the RISC-V edge clear (≈1.8 us) on the diagonal cores was the
    critical stage, chained behind the read barrier.
  - New host knobs in `g6_triu_program_descriptor.py`, each with a single source and plumbed into the plan and kernel CT args:
    - `READER_ZERO_SHARE` / `READER_NZ_SHARE` (of `SHARE_DEN = 4`) give the share of zero tiles and of keep tiles
      whose output write the reader issues on NoC0. Zero tiles come from the reader's own zero page
      (`cb_zero_tile_reader`, CB 2), issued while its reads are in flight. Keep tiles go straight from the CB slot
      after the read barrier, with no hand-off. Ownership is `g6_triu::reader_owns` (Bresenham spread over
      per-class counters), shared by both kernels.
    - `EDGE_MASK_RISC` ∈ {"reader" (R1), "owner", "split"}. "split" halves every edge tile: the reader clears and
      writes rows 0–15 (faces 0–1) on NoC0, and the writer clears and writes rows 16–31 (faces 2–3) on NoC1. A
      face that is entirely zero is written from the zero page rather than cleared with RISC-V stores, which
      balances the two halves on the diagonal: for d=1, face 2 is all zero. The halves are disjoint in L1 and in
      DRAM, so no extra hand-off is needed.
    - The `mask_edge_tile` / `mask_face` / `store_edge_half` helpers moved into the shared `g6_triu_tile_class.hpp`.
  - BB-03: the reader flushes its own writes before a slot is refilled (`noc_async_writes_flushed` at the top of
    each later block) and issues a write barrier at kernel end. BB-06: each zero page is built and completed
    (`write_zeros_l1_barrier`) before its first use.
  - Defaults: `EDGE_MASK_RISC = "split"`, `READER_NZ_SHARE = 2`, `READER_ZERO_SHARE = 0`. Reader zero writes were
    +12–35% on c1, so that knob stays live but parked at its byte-identical 0.
  - Device-ns medians of 3 runs, R1 defaults → R2 defaults:
    - c1: 3570 → 2799 (−21.6%)
    - c4: 3493 → 2693 (−22.9%)
    - c2: 34.4 → 31.0 us (−10.1%)
  - The two levers move different shapes:
    - "split" alone: c1 −19%, c4 −19%, c2 flat.
    - nz share 2 alone: c2 −11%, c1/c4 flat.
- Accuracy achieved: bit-exact (PCC=1.0, relative RMS=0). Shapes: 512² (d 0, 1), 2048² (d 1, 17, −40), 96x320 (d 7, −20)
  and 32². Knob products swept: reader zero share {0..4} x reader keep share {0..4} x edge mask {reader, owner,
  split} x assignment {cyclic, contiguous} x min tiles {1, 4}; 192 + 144 + 72 variants, all bit-exact.
- Golden test progress: test_golden.py 11/11 passing (regression rows untouched by this change; the harness re-runs all).
- Issues encountered:
  - None blocking.
  - Finding: c1 now sits at ≈1.75x its ≈1.6 us bandwidth bound, with BRISC ≈ NCRISC ≈ 2.8 us. What binds is the
    per-core read-latency → barrier → write chain, which is R3 territory (per-tile / trid read retirement).
- Tests added:
  - `test_g6_triu_debug.py::test_rebalance_knobs`: 7 cases covering multi-block, single-buffer refill after the
    reader's own writes, ragged blocks, cyclic assignment, and two edge deltas per row.
  - `test_g6_triu_sweep.py`: now also sweeps `G6_RZ` / `G6_RNZ` / `G6_EM`, plus a c3 case.

## Refinement 3 — Keep more bytes in flight on c1 (barrier granularity + issue order)
- Date: 2026-12-05
- What was done:
  - Headroom gate first. Added `tests/.../g6_triu/test_g6_triu_ablation.py` + `ablation_kernels/`, which swap the op's
    kernels for floor kernels on the real plan/descriptor (same 64-core grid, CBs, args). c1 medians of 12:
    - empty: 0.2–0.34 us
    - read-only (4 tiles per core): 1.78 us
    - write-only (4 zero tiles per core): 2.52 us
    - memcpy chain (read 4 → barrier → write 4): 3.02 us
    c1's critical cores are the row-0 all-keep cores, which are exactly the memcpy chain. triu runs at 2.70–2.81 us,
    already at or below that floor.
  - Lever 1, per-tile / trid read retirement: measured on the floor kernels, null. Per-tile trid hand-off 3029 vs
    block barrier 3020 ns; reader writing each tile as its trid lands 4565 vs 4558 ns. The 4 x 2 KB reads land
    within noise of each other, so it was not ported into the op kernels.
  - Lever 2, bank-staggered issue order, landed. New host knob `BANK_STAGGER` (default True) with
    `plan.dram_banks` from `device.dram_grid_size()`. Each core's walk starts at list position
    `walk_rot = (first_tile // dram_banks) % core_tiles` (new RT arg 2 for both kernels, computed once in
    `core_assignment`) and wraps. Kernel side: a shared `g6_triu::Walk` cursor (`make_walk` / `advance` with one
    wrap) in `g6_triu_tile_class.hpp`, replacing `TileCursor` in both kernels, so the reader and writer still
    agree on slot order and ownership counters. False (or rot 0) = byte-identical R2 schedule.
  - Reused: the cursor/advance machinery, the per-core RT arg path and the plan cache key. Added: `Walk`, one RT
    arg, one knob.
  - Device-ns, stagger off → on:
    | case | reps | off | on | change |
    |---|---|---|---|---|
    | write-only floor | 12 | 2522 | 2218 | −12% |
    | memcpy floor | 12 | 3063 | 2851 | −7% |
    | c1 | 8 / 15 | 2810 / 2796 | 2809 / 2777 | flat |
    | c4 | 8 | 2818 | 2720 | −3.5% |
    | c2 | 8 | 31.35 us | 30.73 us | −2% |
    | all-zero 512² (d=512) | 12 | 2610 | 2282 | −12.6% |
    | all-keep 512² (d=−512) | 12 | 3106 | 3170 | +2%, noise band |
  - Also re-checked `MIN_TILES_PER_CORE` 2/4/8 x cyclic/contiguous with the stagger. MT2 (110 cores) was ≈ −3% on
    c1 in one 15-rep run, inside the noise band, so the R1 default was kept.
- Accuracy achieved: bit-exact (PCC=1.0, relative RMS=0) on 512² (d 1, 0, 512, −512), 2048² (d 1, 17, −40), 96x320 (d 7)
  and 32², including rotated walks across ragged multi-block, single-buffer and cyclic cases.
- Golden test progress: test_golden.py 11/11 passing (regression rows not touched; the harness re-runs all).
- Issues encountered:
  - Run-to-run noise on c1 is ±5%, so 3-rep medians flipped sign. Every decision was made on 8–15 rep medians.
  - Finding: c1 is now bound by the fixed DRAM read → write round trip on its all-keep cores (≈ the memcpy-chain
    floor), not by NoC occupancy, bank pressure or barrier granularity. Next lever: a cost-weighted core assignment
    (keep/edge tile = read + write, zero tile = write) so keep-heavy cores take fewer tiles. That is a
    work-distribution scheme change, out of this refinement's scope.
- Tests added:
  - `test_g6_triu_debug.py::test_bank_stagger` (4 cases).
  - `test_g6_triu_ablation.py` + `ablation_kernels/` (floor modes 0–9, profiling only).
  - `test_g6_triu_sweep.py`: new `G6_BS` axis and z512 / k512 shapes.
