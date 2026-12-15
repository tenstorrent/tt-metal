# AB.2: paired A/B of the shipped two-plan rule (GATHER_ENGINE_RULE=count) vs the old rule (longest)

OWNER 2026-12-15. Measurement only: no model code, setting default or fork changed. Code: HEAD 27a9c1bfcff + the probe
test's AB mode (tests/perf/test_gather_cutoff_probe.py, CP_MODE=ab2, the default now).

## Method
- One model load on the resident runner (gate unit AB.2): layers 0-20 under DECODER_SKIP=decode, the gate's packed env,
  BRINGUP_CHUNK=8192. Both rules unforced (GATHER_ENGINE_ALWAYS=off), switched in-process per chunk:
  `rule` = GATHER_ENGINE_RULE=count (shipped: longest >= 393216 OR >= 4 segments >= 229376), `longest` =
  GATHER_ENGINE_RULE=longest (longest >= 393216 only). Cutoffs at their shipped defaults (asserted: 393216 / 229376 / 4).
- Per cell and kind (steady; resumed = write_start start + 128): both sides warmed, then 16 rounds of both in seeded
  random order (CP.1's fresh traffic: untimed previous chunk, lanes rotate, position +0/512/1024/1536 chunk by chunk),
  3 stamped chunks a side (exposed gathers, median), one profiled chunk a side after one discarded (device ms, slowest
  chip). The difference is paired per round: wall(rule) - wall(longest).
- Every timed chunk asserted the plan it took (gather_engine.pick on the cell's histories under that side's rule):
  0 wrong plans. Program builds over the rounds and stamps: 0 in every cell-kind. 572 s for the 13 cells.
- Verdict (per cell, both kinds): win = paired median < 0 in steady and resumed with <= 4 of 16 rounds slower; loss = > 0
  in both with <= 4 rounds faster; else tie. Sign p: two-sided sign test on the 16 paired rounds.
- Raw record: results/AB.2_probe.json.gz (16 KB; every round, wall, host, stamps; /scratch/dnijemcevic/ab2/probe.json).

## Per cell (ms; walls are medians; device from one profiled chunk)
| cell | histories | plans (rule / longest) | kind | rule - longest ms (paired median) | IQR | rounds slower / faster | sign p | wall rule / longest | device rule / longest | exposed rule / longest | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4x2k@131072 | 131072 x4 | basic / basic | steady | -0.24 | 3.18 | 7 / 9 of 16 | 0.8036 | 86.53 / 86.31 | 76.28 / 76.52 | 0.757 / 0.705 | tie |
| 4x2k@131072 | 131072 x4 | basic / basic | resumed | -0.05 | 1.04 | 7 / 9 of 16 | 0.8036 | 86.06 / 85.94 | 77.23 / 77.03 | 0.706 / 0.708 |  |
| 4x2k@229376 | 229376 x4 | engine / basic | steady | -0.85 | 1.04 | 3 / 13 of 16 | 0.0213 | 89.06 / 89.70 | 79.09 / 79.66 | 0.58 / 2.356 | win |
| 4x2k@229376 | 229376 x4 | engine / basic | resumed | -1.43 | 3.00 | 4 / 12 of 16 | 0.0768 | 87.81 / 89.30 | 79.04 / 79.23 | 0.622 / 2.452 |  |
| 4x2k@262144 | 262144 x4 | engine / basic | steady | -1.36 | 2.34 | 4 / 12 of 16 | 0.0768 | 91.23 / 92.69 | 81.43 / 81.88 | 0.493 / 2.939 | win |
| 4x2k@262144 | 262144 x4 | engine / basic | resumed | -1.96 | 2.18 | 3 / 13 of 16 | 0.0213 | 91.12 / 92.23 | 81.92 / 82.37 | 0.453 / 2.892 |  |
| 4x2k@327680 | 327680 x4 | engine / basic | steady | -1.83 | 0.71 | 2 / 14 of 16 | 0.0042 | 93.09 / 95.08 | 82.95 / 84.20 | 0.463 / 4.326 | win |
| 4x2k@327680 | 327680 x4 | engine / basic | resumed | -1.81 | 0.95 | 3 / 13 of 16 | 0.0213 | 92.75 / 94.86 | 83.45 / 84.33 | 0.404 / 3.5 |  |
| 4x1792s@229376 | 229376 x5 | engine / basic | steady | -0.42 | 0.82 | 6 / 10 of 16 | 0.4545 | 89.70 / 90.19 | 79.45 / 80.18 | 0.516 / 1.788 | tie |
| 4x1792s@229376 | 229376 x5 | engine / basic | resumed | -1.34 | 0.70 | 2 / 14 of 16 | 0.0042 | 88.05 / 89.58 | 78.81 / 80.72 | 0.572 / 2.399 |  |
| 4x1792s@262144 | 262144 x5 | engine / basic | steady | -0.60 | 3.33 | 6 / 10 of 16 | 0.4545 | 91.91 / 92.03 | 82.83 / 81.91 | 0.496 / 3.021 | tie |
| 4x1792s@262144 | 262144 x5 | engine / basic | resumed | -1.17 | 0.78 | 0 / 16 of 16 | 0.0 | 90.70 / 91.89 | 82.57 / 81.52 | 0.559 / 3.053 |  |
| 4x1792s@327680 | 327680 x5 | engine / basic | steady | -2.55 | 1.45 | 0 / 16 of 16 | 0.0 | 92.97 / 95.46 | 82.82 / 83.89 | 0.46 / 3.429 | win |
| 4x1792s@327680 | 327680 x5 | engine / basic | resumed | -1.96 | 1.35 | 2 / 14 of 16 | 0.0042 | 93.03 / 95.30 | 83.48 / 84.49 | 0.456 / 3.41 |  |
| 8x1k@229376 | 229376 x8 | engine / basic | steady | -0.93 | 0.83 | 1 / 15 of 16 | 0.0005 | 90.99 / 91.98 | 80.66 / 81.64 | 0.475 / 2.357 | tie |
| 8x1k@229376 | 229376 x8 | engine / basic | resumed | -0.54 | 1.20 | 5 / 11 of 16 | 0.2101 | 91.44 / 91.98 | 81.51 / 81.97 | 0.45 / 1.78 |  |
| 8x1k@262144 | 262144 x8 | engine / basic | steady | -0.84 | 0.86 | 3 / 13 of 16 | 0.0213 | 92.43 / 93.03 | 81.38 / 84.27 | 1.595 / 3.021 | tie |
| 8x1k@262144 | 262144 x8 | engine / basic | resumed | -0.48 | 3.18 | 7 / 9 of 16 | 0.8036 | 93.13 / 93.36 | 82.28 / 83.03 | 0.452 / 2.243 |  |
| 8x1k@327680 | 327680 x8 | engine / basic | steady | -2.43 | 2.18 | 3 / 13 of 16 | 0.0213 | 94.47 / 97.03 | 82.96 / 85.65 | 0.467 / 3.342 | win |
| 8x1k@327680 | 327680 x8 | engine / basic | resumed | -2.13 | 1.06 | 1 / 15 of 16 | 0.0005 | 94.00 / 96.08 | 83.61 / 86.37 | 0.828 / 3.447 |  |
| 8x1k_n4@262144 | 262144/262144/262144/262144/8192/8192/8192/8192 | engine / basic | steady | -0.06 | 0.74 | 8 / 8 of 16 | 1.0 | 91.52 / 91.58 | 81.01 / 80.72 | 0.581 / 2.227 | tie |
| 8x1k_n4@262144 | 262144/262144/262144/262144/8192/8192/8192/8192 | engine / basic | resumed | -0.26 | 2.18 | 8 / 8 of 16 | 1.0 | 91.26 / 91.20 | 79.31 / 82.39 | 0.749 / 2.716 |  |
| 8x1k_n8@262144 | 262144 x8 | engine / basic | steady | -1.28 | 3.88 | 2 / 14 of 16 | 0.0042 | 92.03 / 93.14 | 81.63 / 83.83 | 0.683 / 3.072 | win |
| 8x1k_n8@262144 | 262144 x8 | engine / basic | resumed | -1.30 | 1.14 | 1 / 15 of 16 | 0.0005 | 91.84 / 92.99 | 81.33 / 83.27 | 0.493 / 3.042 |  |
| 4x2k@1024000 | 1024000 x4 | engine / engine | steady | +0.31 | 1.62 | 10 / 6 of 16 | 0.4545 | 104.69 / 104.31 | 93.42 / 95.42 | 0.724 / 0.725 | tie |
| 4x2k@1024000 | 1024000 x4 | engine / engine | resumed | +0.25 | 1.18 | 10 / 6 of 16 | 0.4545 | 105.09 / 104.58 | 93.52 / 95.77 | 0.755 / 0.714 |  |

`8x1k_n8|262144` is the same chunk as `8x1k|262144` (8 requests at 262144 = equal histories), built through the
mixed-cell path: a replicate. It gave -1.28 / -1.30 (win) where the first run gave -0.84 / -0.48 (tie): the two runs of
one cell differ by up to 0.8 ms in the paired median, so a single cell's verdict near the edge is not stable.

## Summary
- Controls (both rules take the same plan): 4x2k|131072 -0.24 / -0.05, 4x2k|1024000 +0.31 / +0.25 ms: the method's
  noise floor on a paired median is ~0.3 ms (IQR of the per-round differences 1-3 ms).
- Where the rules differ (11 cells x 2 kinds): rule - longest is negative in all 22 cell-kinds (sign test over the
  cell-kinds p ~ 5e-7). Mean of the paired medians -1.20 ms steady, -1.31 ms resumed (range -0.06 .. -2.55).
- Verdicts: win in 6 cells (4x2k 229376 / 262144 / 327680, 4x1792s 327680, 8x1k 327680, 8x1k_n8 262144), tie in 5
  (4x1792s 229376 / 262144: steady -0.42 / -0.60 with 6/16 slower, resumed a clear -1.34 / -1.17; 8x1k 229376 / 262144:
  resumed 5/16 and 7/16 slower; 8x1k_n4 262144: -0.06 / -0.26, 8/16, a true tie), loss in none.
- Where it comes from: the exposed history gathers drop from 1.8-4.3 ms (basic) to 0.4-0.8 ms (engine; 8x1k|262144
  steady 1.6) in every band cell, and grow with the history under basic. The wall gain is smaller than the exposure
  cut (the engine's host calls; the walls are host-heavy, CP.1). Device ms from one profiled chunk is too noisy for a
  per-cell effect: the 1024000 control, identical plans, read 93.4 vs 95.4 ms.
- The edges of the count term: at 229376 (GATHER_ENGINE_LONG_HIST) the rule wins on 4x2k and ties without a loss on
  4x1792s / 8x1k; at 4 long of 8 (GATHER_ENGINE_LONG_COUNT) it ties exactly (CP.2: -0.32 / 0.00). Both cutoffs sit at
  the point where the engine stops losing, as CP.2 chose them; nothing here argues for moving them.

## Effect per chunk on the serving path (DECODER_SKIP=decode, 4x2k steady)
| history | longest (basic) wall | rule (engine) wall | paired rule - longest | % of the chunk |
|---|---|---|---|---|
| 131072 (control) | 86.31 | 86.53 | -0.24 (noise) | 0 |
| 229376 | 89.70 | 89.06 | -0.85 | -0.9 % |
| 262144 | 92.69 | 91.23 | -1.36 | -1.5 % |
| 327680 | 95.08 | 93.09 | -1.83 | -1.9 % |
| 1024000 (control) | 104.31 | 104.69 | +0.31 (noise) | 0 |

Every chunk outside the band (fewer than 4 long segments, or longest >= 393216) runs the same plan under both rules: 0.

## Verdict
The shipped rule (count) is a clear win or a tie in every cell where it differs from the old rule, and a loss in none;
the effect is -0.85..-1.83 ms a 4x2k steady chunk in 229376..327680, -1.2 / -1.3 ms on average over the band.

## Non-model changes
None (tests/perf/test_gather_cutoff_probe.py and the ledger results only). results/NONMODEL_inventory.md unchanged.

## Re-run
`gate AB.2 --check` (the unit's default is CP_MODE=ab2), or `resident submit --cmd "<the gate's AB.2 line>"`;
CP_CELLS / CP_N / CP_SEED / CP_OUT override. CP.2's sweep: CP_MODE=cp2.
