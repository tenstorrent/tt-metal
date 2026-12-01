# GS.1: GE.1's gather engine on single requests (SINGLE_GATHER_ENGINE)

Owner task (2026-12-01): run the single path's serial history all-gather (0.95 ms at 139k, 4.9 ms at 1M at an 8192
chunk; C12.1) on the gather engine (ttnn.bringup.gather_engine, GE.1) beside the 110-core attention phases before its
readers (L2 / L8 / L14). The engine pauses across full-grid steps and drains at each reader. Single requests must stay
bit-identical. Measure off / on in one load at 8192 and 5120 (139264, 524288, 1024000), then apply the same change on
model_bringup.

## Answer

- **Bit-identical everywhere.** 0 of 21 layer outputs differ off vs on at every rung of both chunk sizes. Every chip's
  engine output equals high_bw_all_gather's byte for byte (op test). The cross-branch records are in section 4.
- **The engine's unicast send is too slow for a whole-mesh gather.** GE.1's port kernel sends one unicast per
  destination, so a byte crosses ~3.1 links on the 8x4 torus. A 1M single request's records (155 MB a chip): engine
  unicast 5.05 ms, the serial high_bw_all_gather it replaces 1.13 ms. Source 2 then cannot finish under layers 0-1, and
  its drain at L2 exposed as much as off did (first model run: exposed 3.78 -> 3.79 ms, wall -3 ms).
- **New op option F_MCAST (kernel only).** Each port sends its runs once, as its direction's branch of a 2D multicast
  (N / S half-rings with E / W teeth; E / W half-rows). Rate: 2.62 ms (60 MB/ms a chip), 1.9x the unicast. It stays
  X-link bound (24 of 31 crossings ride E / W links), about half the ring gather's rate alone.
- **Device time drops at long context; walls drop only at 8192 1M.**
  - 8192 at 1M: device -1.32 ms, exposed history work -1.51 ms, wall -2.00 ms.
  - Device -0.5 to -0.9 ms at 524k-786k at both chunk sizes.
  - Walls are worse below 1M at 8192 (-0.65 / -1.35 / -3.08 ms at 139k / 524k / 786k) and at every 5120 rung
    (-0.57 to -2.69 ms).
  - The cause is the engine's host work, ~2.5-4.5 ms a chunk: table + init 0.8-3.5 ms, contended for the GIL by the
    engram worker; ~0.25-0.35 ms a region; 0.1 ms a drain. At 5120 the shorter attention phases need more regions
    (11 at 1M vs 7 at 8192).
- **Default (owner rule: on only where walls and device drop, nothing worse elsewhere).** SINGLE_GATHER_ENGINE=on with
  SINGLE_GATHER_ENGINE_MIN_HIST=917504 and SINGLE_GATHER_MIN_CHUNK=8192: the engine takes only 8192 chunks at
  histories >= 896k (the measured 1M rung). Every other single chunk, including every 5120 chunk (the deployment's), runs
  the serial path as before. The switch, both thresholds and SINGLE_GATHER_MCAST are call-time settings.

## 1. Design as built

- **Op change.** `ttnn.bringup.gather_engine` (gather_engine_ttnn) gets piece flag F_MCAST (bit 1 of W_FLAGS).
  - Port kernel: the destination loop and a new multicast branch share the run sender. The branch is set by
    `fabric_set_mcast_route(me, e, w, n, s)`: N ny = Y / 2 with teeth (ex = X / 2, wx = X - 1 - ex), S Y - 1 - ny with
    teeth, E ex only, W wx only. On the 8x4: N 4 + teeth 2 / 1, S 3 + teeth, E 2, W 1.
  - The last packet of each (quantum, branch, link) carries the fused page-count increment to every chip of the branch.
  - Host side: `Engine.piece(mcast=True)`, allowed when `Engine.mcast_ok` holds (whole mesh, one entry, a 2D torus). No
    host C++ change. A piece without the flag runs the unicast path as before, which GE.1's packed path still uses.
- **Model** (tt/single_gather.py), per single chunk that `use()`s the engine:
  - At the first engram layer's wait (SINGLE_GATHER_AT=engram), the host writes one table, one piece per KV source in
    reader order: the source's history buffer, owner slots of R rows, the whole mesh, the source's own record buffer rows
    [0, h), deadline slot k, ready bit 1 + k, multicast. It also packs source 2 (full grid) and sets P.75's prefetch
    markers, so `history_gather.gather` at L2 / L8 / L14 still moves only the tail.
  - The host's wait for its engram rows is the first region (SINGLE_GATHER_IDLE): packs of sources 8 / 14, then the
    host wait while the engine walks, then STOP.
  - Every executed layer's attention phase is a region: wq_b + rope, sparse_sdpa, rope + wo_a + wo_b on the 11 x 10
    sub-device (`cores.nonmm_on_mm_grid`), the engine on column 11, STOP after.
  - GATHER_ENGINE_SKIP=est: a phase launches the engine only while a host estimate of the walk has work left.
  - Every other step runs with the engine stopped: the MoE, the indexer's ring score with its column-11 workers, and the
    window / engram all-gathers.
  - `history_gather.gather` of source s first drains every slot up to s (`before_read`). The next chunk's begin drains
    whatever a partial-layer chunk left (`finish`), so the arrival counters are 0 before any table, the packed path's
    included.
  - Stall group: compute only, inside every region (DS41-440).
- **Warm-up** (runners/adapter.compile): every kind with a history runs once more with every phase a region
  (`force("all")`) and once with the engine off. Both programs of every phase are built at startup, so the choice
  builds nothing on the request path (gs_program_builds 0).
- **Core map** (rule 18), unchanged from GE.1:
  - Engine: 9 cores of column 11 ((11, 0) home, (11, 1..8) ports), no matmul.
  - Signal: (0, 0), no matmul.
  - Attention phase: on the 11 x 10 grid, at most 110 matmul cores at once.

## 2. Op level (tests/test_single_gather_op.py, the resident runner's mesh, no model)

Unicast and multicast pieces, 64 / 2176 rows: three chunks in a row (regions, then drains), each byte-exact on all 32
chips. No program after the first row count. Timing at 16000 rows an owner (a 1M single request), drain alone, median of 5:

| path | ms | MB/ms a chip received |
|---|---|---|
| engine, unicast (GE.1) | 5.051 | 31.4 |
| engine, F_MCAST (GS.1) | 2.621 | 60.5 |
| high_bw_all_gather, serial (off) | 1.132 | 140.3 |

The unicast and multicast outputs are each equal to high_bw_all_gather's on every chip.

## 3. Model A/B (one load per chunk size, the engine at every rung on the on side: MIN_HIST 0, MIN_CHUNK 0)

Layers 0-20 run under DECODER_SKIP=decode. Each cell is test_section_jitter's single steady chunk (the real previous
chunk first). How each column is measured:

- Walls: median of 12 unprofiled walls a side, ABBA order.
- Device: the slowest chip's total over the real-time profiler's sections, median of 5 profiled runs. The next column
  leaves out the history_gather section (the engine's launches, signals and drains; K-83 books the gather sub-device's
  program over the region's span).
- Exposed: device-clock stamps, the worst chip, median of 6. Off is the serial prefetch at the engram wait (packs +
  gathers). On is the begin + the in-region packs + each region's overrun past its compute + the drains.

| rung | wall off | wall on | wall gain | device off | device on | device gain | device w/o history_gather, on | exposed off | exposed on | exposed gain | regions | layers differing |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 8192 at 139264 | 89.63 | 90.28 | -0.65 | 81.04 | 80.94 | +0.10 | 80.85 | 0.76 | 0.47 | +0.28 | 2 | 0 of 21 |
| 8192 at 524288 | 97.26 | 98.62 | -1.35 | 89.26 | 88.41 | +0.85 | 88.03 | 1.91 | 1.57 | +0.34 | 4 | 0 of 21 |
| 8192 at 786432 | 107.76 | 110.84 | -3.08 | 99.44 | 98.51 | +0.93 | 97.96 | 2.83 | 1.90 | +0.93 | 6 | 0 of 21 |
| 8192 at 1024000 | 115.28 | 113.28 | **+2.00** | 102.72 | 101.40 | **+1.32** | 100.37 | 3.64 | 2.13 | **+1.51** | 7 | 0 of 21 |
| 5120 at 139264 | 68.36 | 69.51 | -1.15 | 59.60 | 59.67 | -0.08 | 59.54 | 0.62 | 0.33 | +0.29 | 2 | 0 of 21 |
| 5120 at 524288 | 71.91 | 74.60 | -2.69 | 63.97 | 63.44 | +0.53 | 62.94 | 1.88 | 1.14 | +0.73 | 6 | 0 of 21 |
| 5120 at 786432 | 77.55 | 78.42 | -0.87 | 70.35 | 69.89 | +0.46 | 68.93 | 2.85 | 1.92 | +0.93 | 9 | 0 of 21 |
| 5120 at 1024000 | 77.79 | 78.36 | -0.57 | 71.55 | 70.84 | +0.71 | 69.51 | 3.62 | 2.52 | +1.10 | 11 | 0 of 21 |

The 786k rows (8192) come from a second request in the same load. Wall spreads (p10-p90) are 2-17 ms at 8192 1M / 786k
(off 111.8-128.0, on 110.9-116.6 at 1M) and 2-4 ms at 5120. What is left exposed on the on side is mostly source 2's
drain at L2 (8192 1M 0.76 ms, 5120 1M 1.09 ms): layers 0-1 give it the engram wait and L1's attention phase only. The
rest is the regions' overruns (a 60 us quantum past each STOP, 0.4-0.7 ms a chunk).

Variants decided in the same load (8192 at 1M, 8 walls a side):

| variant | wall gain | exposed gain | regions |
|---|---|---|---|
| unicast, begin at layer 0 (the first build) | -2.96 | -0.01 | 14 |
| multicast, begin at layer 0 | -4.84 | +1.49 | 7 |
| multicast, begin at layer 0, a region around the engram wait | -3.15 | +1.71 | 7 |
| **multicast, begin at the engram wait, a region around it (default)** | **+0.95** | +1.39 | 7 |
| the same, cover estimate 1.6 ms (fewer regions) | -0.36 | +1.06 | 5 |

Beginning at layer 0 puts the table build and the first pack on the host before any device work (DS41-442).

## 4. Cross-branch and model_bringup

Cross-branch records (test_cross_branch: one chunk at 40960, all 40 layers, DECODER_SKIP=off, 91 entries: every
layer output, final hidden, every served cache record, the engram tails):

| branch | record | engine | vs | entries differing |
|---|---|---|---|---|
| model_bringup_batching | bt_gs1_8192_engine | forced on (MIN_HIST 0, MIN_CHUNK 0; four KV sources) | final_bt_8192 | 0 of 91 |
| model_bringup_batching | bt_gs1_8192 (the gate) | defaults (serial at 40960) | final_bt_8192 | **0 of 91** |
| model_bringup | mb_gs1_5120 | defaults (serial at 5120) | mb_p9_5120 | **0 of 91** |
| model_bringup | mb_gs1_5120_engine | forced on (MIN_HIST 0, MIN_CHUNK 0) | mb_p9_5120 | **0 of 91** |

model_bringup_batching's 8192 ladder (the gate's test_skip_positions, shipped defaults: the engine at 1M only), steady
harness wall / device ms, before = P1.Z (the newest full 8192 single ladder; later picks GH.1 / GE.1 touched packed
chunks only):

| rung | wall before | wall after | device before | device after |
|---|---|---|---|---|
| 51200 | 89.3 | 92.3 | 79.98 | 79.37 |
| 131072 | 90.6 | 89.9 | 81.73 | 81.82 |
| 139264 | 91.2 | 90.4 | 81.39 | 81.35 |
| 262144 | 95.5 | 97.2 | 86.20 | 85.67 |
| 524288 | 97.4 | 97.4 | 90.09 | 88.96 |
| 786432 | 108.3 | 108.7 | 99.59 | 100.11 |
| 1024000 (engine) | 112.5 | 112.9 | 104.02 | 101.93 |

Gate GS.1 --check: PASS (cross_branch 0 of 91, repeat 0; every rung's steady_tok_s > 0; no_rebuild single8192 PASS,
0 builds after warm-up; determinism max |diff| 0).

model_bringup ran from a worktree at /scratch/$USER/gs1/tt-metal on dnijemcevic/model_bringup (28c8ff38e72; committed
there as 9bc9342fefc, not pushed; the worktree removed): the same
op, model and settings, applied and built there. Its own safe-runner processes ran there, since the resident runner
serves the other checkout. Its 5120 ladder (test_skip_positions, the MB.P9 gate's command and rungs, the shipped
defaults, so the serial path at 5120) is steady wall ms, harness:

| rung | before (MB.P9) | after (GS.1) | after, device ms |
|---|---|---|---|
| 51200 | 64.4 | 64.6 | 57.40 |
| 131072 | 67.4 | 67.3 | 59.28 |
| 139264 | 67.9 | 67.4 | 60.17 |
| 262144 | 68.8 | 70.0 (spread 24.3) | 61.51 |
| 524288 | 71.5 | 72.7 | 64.34 |
| 786432 | 76.7 | 76.9 | 70.85 |
| 1024000 | 78.0 | 78.8 | 71.76 |

The 5120 path is the serial one on both sides (SINGLE_GATHER_MIN_CHUNK=8192), so these are run-to-run differences
(spreads 0.5-24 ms). The engine at 5120 on the batching branch is in section 3.

## 5. Re-run

- Op level: `python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "BRINGUP_CHUNK=8192
  scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/test_single_gather_op.py"`
- The A/B: `GS_POS=139264,524288,786432,1024000 GS_N=12 GS_STAMPED=6 GS_PROF=5 BRINGUP_CHUNK=8192 (or 5120)
  DS41_POS_DYNAMIC=on DS41_ENGRAM_TABLE=resident BRINGUP_POS_TOKENS=agentic_cc DS41_DECODER_SKIP=decode
  scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_single_gather_ab.py`
  (knobs GS_SIDES, GS_RAW). Variants: GS_SIDES with SINGLE_GATHER_AT / SINGLE_GATHER_IDLE / SINGLE_GATHER_COVER_MS /
  SINGLE_GATHER_MCAST.
