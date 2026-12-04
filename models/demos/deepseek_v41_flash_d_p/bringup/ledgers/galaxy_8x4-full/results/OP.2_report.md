# OP.2: is 1x8k slower with FABRIC_PROGRAMS=mesh? (OP.1 follow-up)

Setup: galaxy_8x4, chunk 8192, layers 0-20 (DECODER_SKIP=decode), the gate's walls env, one model load on the
resident runner. The chunk is the ladder's 1x8k rung: one 8192-token segment, run as a `GluedChunk` with PACKED=on and
PACKED_GLUED=on. A lone segment at row 0 runs the single path (`PackedChunk.trivial`). The real previous chunk runs
untimed first. The clock starts at the engine input and stops at the sync after the last layer.
Sides: A = FABRIC_PROGRAMS=per_chip, B = mesh (the shipped default). The switch is call-time, and both programs were
warmed before timing. Program-cache misses were refused during timed runs: 0 builds after warm-up in every cell.
Test: `tests/perf/test_op2_ab.py`.

## Answer

- **1x8k is not slower with mesh programs: nothing changed.**
  - 7 of 8 cells are noise in every pass.
  - Resumed 262,144 leaned toward mesh being slower in fixed-order ABBA passes, but did not hold up with a shuffled side
    order: mesh slower in 72 of 144 pairs, pair-median +0.26 / -0.21 ms.
  - The brief's test ("median and a majority of pairs") fails, so no per-path choice was added.
- **Device time is the same.** Every cell: chunk device ms per_chip vs mesh within ±0.7 ms, no consistent sign. Per
  call, WINDOW_FUSED and SNAP_ONCE device time is unchanged (±8 us).
- **Host time drops with mesh, as OP.1 found.** WINDOW_FUSED 86-164 -> 45-92 us a call, SNAP_ONCE 89-183 -> 64-103 us,
  except one noisy cell. 1x8k's wall barely moves, because its host runs ~37 ms ahead of the device after the early
  layers (host enqueue ~55-60 ms, wall ~95 ms at 262,144).
- **The gather engine does not run in 1x8k.**
  - The ladder's 1x8k runs PACKED=on. Its lone segment takes the packed history gathers. `single_gather.begin` is only
    reached by the PACKED=off single chunk (`model._sg_start`), so no `gather_engine` call appears, even at 1,024,000.
  - The PACKED=off single path's engine was covered by OP.1's survey: single 1,024,000 region 153 -> 77 us, drain
    120 -> 38 us, wall +0.83 ms better.
- **Why the orchestrator's single A/B showed 1x8k lower in 7 of 8 cells.** Its two sides ran one after the other, not
  interleaved. The 1x8k walls are bimodal: each cell sits at one of two levels ~2.5 ms apart, with the device time the
  same (DS41-500). The gaps it saw (+0.7..+2.2 ms) are the size of that mode gap.

## Interleaved ABBA, per_chip (A) vs mesh (B)

Four passes on one load: 16 / 24 / 32 / 48 pairs. Passes 3 and 4 covered only 262,144 and 1,024,000 (pass 4 only
262,144). A pair runs A then B, or B then A (ABBA). Each pass's pair-median difference (mesh - per_chip) is listed with
how many pairs mesh was slower. Then the pooled side medians, the pooled pair-median, the pooled count, and the
two-sided sign-test p. tok/s = 8192 / pooled median wall.

| cell | per pass: diff (mesh slower) | wall per_chip | wall mesh | pair diff | mesh slower | p | tok/s per_chip | tok/s mesh |
|---|---|---|---|---|---|---|---|---|
| steady 51,200 | +0.21 (10/16) / -0.10 (12/24) | 89.39 | 90.29 | +0.14 | 22/40 | 0.64 | 91,648 | 90,725 |
| resumed 51,200 | +0.22 (9/16) / +0.30 (13/24) | 91.44 | 91.56 | +0.27 | 22/40 | 0.64 | 89,584 | 89,471 |
| steady 131,072 | +0.07 (8/16) / -0.06 (12/24) | 90.03 | 89.81 | -0.03 | 20/40 | 1.00 | 90,997 | 91,220 |
| resumed 131,072 | +0.36 (10/16) / +0.05 (13/24) | 92.16 | 92.27 | +0.13 | 23/40 | 0.43 | 88,889 | 88,788 |
| steady 262,144 | -0.01 (8/16) / -0.29 (9/24) / -0.20 (15/32) / +0.41 (29/48) | 95.25 | 95.39 | +0.13 | 61/120 | 0.93 | 86,001 | 85,879 |
| resumed 262,144 | +2.69 (13/16) / +0.41 (12/24) / +0.61 (18/32) / +1.21 (31/48) | 95.97 | 97.83 | +1.32 | 74/120 | 0.01 | 85,356 | 83,737 |
| steady 1,024,000 | +0.03 (8/16) / +1.50 (16/24) / -0.50 (10/32) | 112.31 | 112.41 | -0.08 | 34/72 | 0.72 | 72,944 | 72,879 |
| resumed 1,024,000 | -0.04 (8/16) / +0.16 (12/24) / +0.06 (17/32) | 114.07 | 114.03 | +0.05 | 37/72 | 0.91 | 71,816 | 71,838 |
| all | | | | +0.20 | 293/544 | 0.08 | | |

## Resumed 262,144: the one leaning cell

- **The walls have two modes on both sides.** One sits at ~95.3 ms, the other at ~97.8 ms, with the device the same
  (86.5 ms).
  - The wall tracks the host enqueue (the time to the last layer's enqueue): low-mode runs 54-58 ms, high-mode runs
    60-66 ms.
  - Share of runs in the slow mode over all ABBA passes: per_chip 67/152 (44%), mesh 100/152 (66%), Fisher p 0.0002.
  - Steady 262,144, the control: 57% vs 59%, p 0.73.
- **Locating it (W / S / WS sides).** These used a temporary switch, FABRIC_PROGRAMS_ONE_SEG, that kept one merged kind
  per-chip on one-segment calls. It was reverted.
  - W = mesh with WINDOW_FUSED per-chip.
  - S = mesh with SNAP_ONCE per-chip.
  - WS = mesh with both per-chip. On this path that is the same programs as A.

  | run | order | slow-mode share A / B / W / S / WS | pair diff vs A: B / W / S / WS (slower) |
  |---|---|---|---|
  | 32 rounds | fixed (A B W S WS, then reversed) | 14 / 20 / 22 / 14 / 20 of 32 | +1.55 (21) / +1.26 (20) / -0.09 (13) / +0.77 (19) |
  | 48 rounds | shuffled (seeded) | 27 / 30 / 33 / 25 / 27 of 48 | -0.21 (21) / +0.04 (25) / -0.33 (23) / +0.12 (26) |
  | 96 rounds | shuffled, A B S only | 50 / 62 / - / 54 / - of 96 | +0.26 (51) / - / -0.13 (45) / - |

- **WS carries the same programs as A, yet read +0.77 ms (19/32) in the fixed-order run.** That is the noise of a
  fixed-order A/B on these bimodal walls.
- **In shuffled order, mesh is slower in 72 of 144 pairs.** Its slow-mode share is 64% vs 53% (p ≈ 0.07). S
  (snapshot per-chip) reads 55%, A-like. That is too weak to call SNAP_ONCE the cause, and it fails the brief's test.
- **Decision: no per-path choice.** If it is real, the effect is bounded by (slow-mode share difference) x (mode gap):
  ~0.11 x 2.5 ≈ 0.3 ms on one cell of eight. Keeping SNAP_ONCE per-chip would give back its ~50-110 us a call of host
  time on every one-segment chunk.

## Per op, the merged kinds 1x8k runs (real-time profiler, median over passes, 2-3 profiled chunks a side a pass)

- host = the Python call (launch).
- device = the slowest chip's programs of the call.
- wait = the chip's idle gap before the call's first program (a device waiting on the host).
- WINDOW_FUSED (tt/window_send.fused) and SNAP_ONCE (tt/snapshot_send.once) each run 20 calls a chunk. 1x8k makes no
  gather_engine calls (see above).

| cell | op | host us a call per_chip -> mesh | device us a call | device wait us a call | chunk device ms |
|---|---|---|---|---|---|
| steady 51200 | WINDOW_FUSED | 112 -> 92 | 61.8 -> 68.7 | 6.1 -> 13.2 | 78.32 -> 78.41 |
| steady 51200 | SNAP_ONCE | 146 -> 64 | 54.9 -> 55.7 | 0.2 -> 0.2 |  |
| resumed 51200 | WINDOW_FUSED | 89 -> 46 | 61.5 -> 61.1 | 8.0 -> 5.4 | 79.90 -> 80.02 |
| resumed 51200 | SNAP_ONCE | 89 -> 65 | 57.5 -> 56.6 | 0.2 -> 0.2 |  |
| steady 131072 | WINDOW_FUSED | 95 -> 45 | 64.5 -> 63.1 | 7.2 -> 7.1 | 80.59 -> 80.43 |
| steady 131072 | SNAP_ONCE | 100 -> 69 | 54.6 -> 54.1 | 3.9 -> 3.9 |  |
| resumed 131072 | WINDOW_FUSED | 89 -> 67 | 67.2 -> 61.4 | 14.0 -> 8.8 | 81.94 -> 81.72 |
| resumed 131072 | SNAP_ONCE | 120 -> 84 | 51.1 -> 52.6 | 0.2 -> 0.2 |  |
| steady 262144 | WINDOW_FUSED | 105 -> 54 | 69.5 -> 67.1 | 13.2 -> 8.1 | 85.42 -> 85.09 |
| steady 262144 | SNAP_ONCE | 106 -> 103 | 53.6 -> 58.8 | 0.2 -> 3.2 |  |
| resumed 262144 | WINDOW_FUSED | 86 -> 60 | 65.8 -> 64.0 | 9.7 -> 5.3 | 86.69 -> 86.56 |
| resumed 262144 | SNAP_ONCE | 122 -> 72 | 50.1 -> 54.3 | 0.2 -> 2.1 |  |
| steady 1024000 | WINDOW_FUSED | 101 -> 153 | 102.2 -> 103.7 | 14.3 -> 4.1 | 102.62 -> 102.46 |
| steady 1024000 | SNAP_ONCE | 124 -> 66 | 49.9 -> 49.8 | 0.2 -> 0.2 |  |
| resumed 1024000 | WINDOW_FUSED | 164 -> 46 | 87.3 -> 95.6 | 9.3 -> 6.3 | 103.82 -> 103.57 |
| resumed 1024000 | SNAP_ONCE | 183 -> 70 | 50.7 -> 51.1 | 0.2 -> 0.2 |  |

- The host per-call numbers of a few profiled chunks are noisy: steady 1,024,000's WINDOW_FUSED 101 -> 153 reverses in
  the other cells.
- The device per call and the waits show no mesh penalty larger than a few us a call. 40 calls x < 8 us is < 0.3 ms
  of device time a chunk, inside the chunk device ms' run-to-run spread.

## Serving

- No model change: no per-chunk value touched; FABRIC_PROGRAMS stays mesh for every path.
- The temporary FABRIC_PROGRAMS_ONE_SEG switch (tt/settings.py, tt/window_send.py, tt/snapshot_send.py,
  bringup/hooks.py) was reverted. The tree differs from OP.1's only by the measurement test.

## Re-run

    ENV="<the gate's walls env>"
    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --task OP.2 --cmd \
      "$ENV OP2_POS=51200,131072,262144,1024000 OP2_PAIRS=24 OP2_PROF=3 OP2_OUT=/scratch/$USER/op2/ab.json \
       scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_op2_ab.py"
    # the order-balanced check of one cell:
    ... OP2_POS=262144 OP2_KINDS=resumed OP2_ORDER=shuffle OP2_PAIRS=96 OP2_PROF=0 ...
    python3 /scratch/$USER/op2/pool.py /scratch/$USER/op2/ab*.json   # the pooled table

Data: /scratch/dnijemcevic/op2/ab1..ab4.json (ABBA), loc1..loc3.json (the W / S / WS and shuffled runs).
