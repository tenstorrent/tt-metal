# HG.1: distribution of the history_gather / indexer_keys spikes (measurement only)

Test: `tests/perf/test_section_jitter.py` (BATCH_SHARED, one load, layers 0-20 under DECODER_SKIP=decode, the gate's
switches). Each cell ran 40 iterations. Each iteration ran the real previous chunk, the timed chunk (unprofiled wall),
the previous chunk again, then the same chunk under the real-time profiler with `history_gather.TRACE` on, as the
ladder's profiled run does (the gather stamps run too). Every rt record is charged to (section, layer, chip).
Packed cells also read the gather_hide device clock stamps, which give the exposed gather time per chip
(test_packed_walls' rule). Two gate runs on the same model code: run A (`HG.1.check.log` before the stamp read was
added) and run B (final code, all numbers below unless marked A). 313 s of device time for the 4 cells (budget 1500 s).
The raw per-run data is at /tmp/hg1_section_jitter.json, which is outside the tree.

## 1. Distributions (ms, 40 profiled runs a cell; section value = its slowest chip; wall = unprofiled timed chunk)

| cell | wall median / p90 / max | chunk device (slowest chip) median / p90 / max | history_gather median / p90 / max | spikes > 2x median (A / B) | indexer_keys median / p90 / max | indexer_keys spikes | gathers exposed, stamps (worst chip) median / max |
|---|---|---|---|---|---|---|---|
| 4x2k p131072 | 101.1 / 102.4 / 106.5 | 89.18 / 89.51 / 89.77 | 0.21 / 0.31 / 0.36 | 8 / 0 (A: all <= 0.39 ms) | 0.53 / 0.56 / 0.57 | 0 / 0 | 1.01 / 2.36 |
| 4x2k p1024000 | 129.4 / 131.2 / 137.3 | 118.12 / 118.91 / 119.70 | 0.35 / 1.24 / 2.16 | 1 / 10 | 5.50 / 5.61 / 5.68 | 0 / 0 | 7.79 / 9.27 |
| 4x1792s p786432 | 124.9 / 126.5 / 130.5 | 114.75 / 115.75 / 117.72 | 0.99 / 2.09 / 3.79 | 12 / 7 | 3.87 / 3.99 / 4.20 | 0 / 0 | 5.77 / 8.84 |
| single 8192 p524288 | 98.1 / 101.8 / 102.9 | 89.27 / 89.92 / 90.45 | (no such section on the single path) | - | (no such section) | - | 0 (no hide regions) |

The largest sections are steady across the 40 runs (p90 / median <= 1.02): experts 34-37 ms, attention 25-33 ms,
indexer 4-24 ms. No program builds happened during any cell's runs.

## 2. Spikes are frequent, and they come from booking, not from device time

- **Frequent, not rare.** history_gather passes 2x its median in 18-30 % of profiled runs at the long rungs (4x2k 1M:
  10/40; 4x1792s 786k: 12/40 and 7/40). Run A's 1M median (0.77) was twice run B's (0.35), so even the median does not
  repeat between two runs on the same code. Phase 1's ladder takes one profiled run per rung, so "a 2-5 ms spike on one
  rung a run" is the expected draw from this distribution. It is not an event of that one run (e.g. P1.8's 4x2k 1M
  0.66 -> 3.54).
- **The wall does not move.** Correlation of history_gather with the unprofiled wall: -0.30 .. +0.29 (6 cell-runs).
  Correlation with the stamp-measured exposed gather time: -0.10 .. +0.12. Wall medians, runs with a spike vs runs
  without: 130.9 vs 129.3 (1M), 124.8 vs 124.9 (786k, B), 124.3 vs 126.4 (786k, A). Every one of these gaps is inside
  the walls' own p10-p90 spread (2.6-3 ms).
- **The per-chip device sum does move** (correlation +0.53 .. +0.81; 786k spiky vs clean +1.1 ms). That sum adds every
  program's own duration on the chip, so a gather on the gather sub-device that runs beside compute is counted twice.
- **Where they sit.** In each spike, one long history gather is launched inside a gather_hide region. Usually that is
  `gather src L14` placed in layer 6 (1.2-1.5 ms), sometimes `src L8` in layer 3 (0.9-1.1 ms), `src L2` in layer 1
  (2.7 ms, run B 786k #6) or `src L14` in layer 4. The same gather's per-layer median is 0.001 ms (layer 6: median
  0.001, p90 0.21-0.26, max 1.36-1.42). In most runs the profiler books **nothing** for it, and in a few runs it books
  the whole span. This matches DS41-331: the real-time profiler keeps one open record per command queue, so it cannot
  time a program on the gather sub-device beside the compute. A record that is not waited on takes the previous end,
  and one that is waited on spans the overlap.
- **Chip and link.** There is no fixed chip and no fixed link. The slowest chip of a spike changes from run to run
  (1M: chips 12 x 3, 30 x 2, 5 x 2, 29, 1, 13; 786k: chips 25 x 3, 9, 31, 5, 11). In 5 of run B's 17 spikes the
  section passes 2x on all 32 chips at once (one mesh-wide gather). Mesh rows 6-7 (chips 24-31) lead 4 of the 7 spikes
  at 786k but only 3 of the 10 at 1M. The chip-level counts (a chip's section > 2x that chip's own median) are spread
  evenly over all 32 chips: 2-16 runs each.
- **indexer_keys: no spike in 320 profiled runs** (runs A and B). p90 / median <= 1.03 and max / median <= 1.22 at
  every rung. The Phase 1 indexer_keys spikes (1.25 at P1.1, 2.94 at P1.7) were not reproduced. Here they are rarer
  than 1 in 160 profiled runs.
- Other sections show the same booking artifact too. Single 8192, run 1: indexer_bmax 3.79 ms against a 0.22 median,
  on all 32 chips at once, with the wall *lower* (96.7 vs 98.1) and the chunk device only +0.6 ms. The single path has
  no sub-devices, so not every rt outlier comes from gather_hide either.

## 3. How much of the packed walls they explain

- **The spikes explain about 0 ms** of the packed walls (see section 2: no relation to the wall at any rung).
- **What does cost wall time is the exposed history gathers**, which the history_gather section never shows. The
  device clock stamps of the gather_hide regions (the compute's launch stalls behind a gather, plus how far the last
  gather runs past the compute) give, per chunk: worst chip **7.8 ms at 4x2k 1M** (least chip 5.9), **5.8 ms at
  4x1792s 786k** (least 4.8), **1.0 ms at 4x2k 131k** (least 0.8). That is 6.0 % / 4.6 % / 1.0 % of the wall. It is
  steady, not spiky (786k p90 7.3, 1M p90 8.3 against medians 5.8 / 7.8), which is why its correlation with the wall
  is ~0 over 40 runs.
- By region layer (median of the worst chip), 1M: L1 2.95, L5 1.44, L2 1.08, L9 0.93, L3 0.79, L8 0.34, others
  <= 0.14. 786k: L1 3.06, L5 1.18, L2 0.83, L3 0.64, others <= 0.08. 131k: L1 0.98. The exposed layers 1 / 3 / 5 / 9
  are the layers that carry the indexer_keys section (1M: L1 2.43, L5 1.42, L9 0.82, L3 0.76 ms; 786k: L1 2.14, L5
  1.16, L3 0.62). The worst chip of the layer-1 region is mostly 31 or 15 (mesh column 3, rows 7 / 3): 22 and 31 of
  40 runs.
- Host exposed (wall - device sum, slowest chip): 10-12 ms per packed chunk, 8.8 ms single. This is separate from the
  gathers.

## 4. What would fix them (evidence above; nothing changed here)

1. **The spikes are a measurement problem.** Stop reading the rt `history_gather` section, or the per-chip device sum,
   as device time under PACKED_GATHER_HIDE. Report the stamp exposure instead (test_packed_walls' method, now also in
   test_section_jitter). Where a section number is compared between steps (phase1_compare), use the median of several
   profiled runs: one profiled run per rung drew a 2-4 ms "spike" in 18-30 % of the long rungs here. Nothing on the
   device needs fixing for the spikes themselves.
2. **The real gap is 5-8 ms per chunk of exposed gathers at 786k-1M**, about half of it in layer 1's region and the
   rest in layers 5 / 2 / 9 / 3. These are the regions beside the index-key work, a DRAM-bound step. tt/gather_hide.py
   (the PACKED_LONG_HIDE planning comment) already records that a gather beside a DRAM-bound step runs ~2x slower than
   alone, and that an overrun on the gather column costs ~2.4x the same rows gathered serially. Candidates, to measure
   in a perf step:
   - (a) plan the decode / index-key regions' cover at the beside-DRAM rate, so they are no longer overfilled;
   - (b) move layer 1's pieces into attention-phase regions, which hide pieces at the alone rate;
   - (c) gather the overrun part serially at the table (2.4x faster than an overrun).

   To confirm before choosing, dump `gather_hide.LAST_PLAN` per region next to these stamps: which pieces land in the
   L1 / L5 regions, and the planned cover against the measured exposure.

## Re-run

    BRINGUP_CHUNK=8192 DS41_PACKED=on DS41_PACKED_MOE=on DS41_PACKED_GATHER_HIDE=on DS41_PACKED_ATTN_ONECALL=on \
      DS41_PACKED_HOST_FAST=on DS41_PACKED_LANE_BALANCE=on DS41_PACKED_LONG_HIDE=on DS41_PACKED_GLUED=on \
      DS41_PACKED_GLUED_ONECALL=on DS41_PACKED_GLUED_DYNAMIC=on DS41_POS_DYNAMIC=on DS41_ENGRAM_TABLE=resident \
      BRINGUP_POS_TOKENS=agentic_cc DS41_DECODER_SKIP=decode scripts/run_safe_pytest.sh --run-all --no-precompile \
      models/demos/deepseek_v41_flash_d_p/tests/perf/test_section_jitter.py
    # knobs: JITTER_N (40), JITTER_MIN_N (10), JITTER_CELLS, JITTER_BUDGET_S (1500), JITTER_RAW
