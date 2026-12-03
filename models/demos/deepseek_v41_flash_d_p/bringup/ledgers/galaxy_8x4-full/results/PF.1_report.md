# PF.1: a one-segment packed chunk's history through GS.1's single gather engine (REJECTED)

Restored by the overseer from its session (the reject deleted the agent's report, framework F337). OWNER 2026-12-03 perf
(PK.1 section 6 fix 2, DS41-484). galaxy_8x4, chunk 8192, layers 0-20 (DECODER_SKIP=decode), the gate's packed
switches. Switch: `PACKED_WHOLE_MESH_GATHER` (env `DS41_PACKED_WHOLE_MESH_GATHER`): engine = the change, serial = the
path before (kept). Read per packed chunk, so both sides share one load.

## What the change did (reverted)

- A one-segment packed chunk (`packed_device.PackedChunk.trivial`) runs the single path's attention steps; its history
  goes through P.75's serial prefetch at layer 1's engram wait: 3 x high_bw_all_gather (~1.05 ms each at 1M). GE.1's
  `gather_hide.Hide` never sees it (a trivial chunk has no GluedCall).
- The change: `PackedChunk.prefetch` entered the lone segment and called `single_gather.begin(model, start, packed=True)`
  under the single path's thresholds (start >= SINGLE_GATHER_ENGINE_MIN_HIST = 917504, chunk >= SINGLE_GATHER_MIN_CHUNK);
  the serial prefetch was skipped; warm-up built both programs; strict no-rebuild 0 builds; multi-segment untouched.

## Device time (A/B probe, one load, real-time profiler, slowest chip, median of 3; ABBA walls, 12 rounds), ms a chunk

| cell | side | engram_rows | history_gather | q_a | device total | wall median (p10-p90) | host enqueue |
|---|---|---|---|---|---|---|---|
| 1x8k 1M steady | serial | 4.59 | 0.00 | 48.63 | 106.84 | 114.87 (113.9-116.3) | 67.5 |
| 1x8k 1M steady | engine | 2.06 | 0.94 | 49.21 | 103.62 | 117.71 (116.3-122.6) | 72.3 |
| 1x8k 1M resumed | serial | 4.62 | 0.00 | 49.53 | 107.80 | 117.50 (116.9-119.4) | 70.8 |
| 1x8k 1M resumed | engine | 1.59 | 1.00 | 50.32 | 105.29 | 120.56 (119.4-122.6) | 71.7 |
| 1x8k 524k steady | serial / engine | 2.47 / 2.54 | - | 37.51 / 37.44 | 91.51 / 91.56 | 100.40 / 101.02 | 62.9 / 63.1 |
| 1x8k 524k resumed | serial / engine | 2.50 / 2.80 | - | 38.39 / 38.45 | 92.92 / 93.04 | 103.15 / 103.90 | 65.1 / 66.1 |
| 4x2k 1M steady | serial / engine | 0.08 / 0.08 | 0.42 / 0.26 | 1.52 / 1.53 | 108.41 / 109.25 | 120.79 / 120.33 | 80.7 / 79.7 |
| 8x1k 1M resumed | serial / engine | 0.09 / 0.09 | 0.22 / 0.20 | 1.53 / 1.53 | 116.30 / 117.15 | 129.46 / 129.33 | 88.9 / 88.7 |

- 1x8k at 1M: device -3.22 (steady) / -2.51 (resumed) ms; walls +2.84 / +3.05 ms. The engine's host work a chunk:
  init 2.2, table 1.1-1.5, region load / signal / clear ~1.9 over 7 regions, drains 0.4 (~5.5 ms). The serial
  gathers were mostly hidden already behind the host's wait for layer 1's engram rows (DS41-485).
- Bit identity: every cell, every layer output equal off vs on (0 of 21 differ). Program builds during timed rounds: 0.

## Reading

The device no longer serialises the 1M history gathers, but the wall does not follow: a wall gain needs the engine's
host work cut (the table write 1.1-1.5 ms vs 0.27 ms on 4x2k, the init with its first pack, the per-region load /
clear). The single path pays the same cost (PK.1 section 5). Overseer: rejected on the walls (a measured host
mechanism, not noise); A/B table runs/run1/ab/PF.1/table.md.
