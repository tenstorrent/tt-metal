# GH.1: the exposed history gathers of a packed chunk: plan per region, then the fix

Test: `tests/perf/test_gh1_gather_plan.py` (BATCH_SHARED, one resident load, layers 0-20 under DECODER_SKIP=decode, the
gate's switches). Cells: test_section_jitter's PackedCell (4x2k at 131072 and 1024000, 4x1792s at 786432, each
segment in its own serving slot, rotating lanes). Each side is a value of the new call-time setting `GATHER_PLAN`,
switched in-process (packed_common.switch). Every side is warmed first (testing/profile.warm_up), then the sides run
in turn each round. Walls: the real previous chunk untimed, then the timed chunk with no stamps. Stamped runs: the
gather_hide device clock stamps per region, with exposed = compute launch stalls + the last gather's end past the
compute (test_packed_walls' rule), plus each region's planned history / key pieces (a wrapper around gather_hide /
owned_keys). There were two A/B processes on the same model: round 1 (off, b, bc, c, abc; 12 walls and 6 stamped runs a
side) and round 2 (off, b, ab; 16 walls and 4 stamped runs). No program builds happened during any round on any side.
The raw data is in /tmp/gh1_ab1.json and /tmp/gh1_ab2.json (outside the tree).

## 1. Why the gathers were exposed (step 1: the plan per region next to the stamps)

- **The index-key sends are planned on top of the history plan.** Packed chunks run PACKED_HIST_OWNED and
  PACKED_KEYS_OWNED by default. `owned_keys.Keys.make_plan` (PB.KR) cuts each index source's decoded key history
  into ~1 ms pieces. It places them on attention phases from the decodes' layer (1) up to the reader, evenly
  spaced: `slots[k * len // n]`, so the first piece of every source lands on attn 1. It never looks at
  gather_hide's per-region cover, and `Hide._long_region` simply appends them to the history pieces that the PB.6L
  plan had already sized to that cover. At 1M, attn 1 carried 1.6 ms of history plus 3.4 ms of key sends
  (L2 1.42, L8 1.00, L14 1.00) beside 1.6 ms of cover, giving 3.0 ms exposed. attn 3 / 5 / 9 carry +1.0 / +2.0 /
  +1.0 ms of keys: 0.8 / 1.5 / 0.9 exposed. tails 2 carries a 1.42 ms key piece beside 0.22 ms of compute: 0.93
  exposed. These are exactly HG.1's exposed layers 1 / 3 / 5 / 9 (and 2), "the layers that carry indexer_keys".
  At 131k, all three sources' single key pieces sit on attn 1: 0.97 ms of stalls.
- **The "beside-DRAM rate" premise does not hold for the owned path.** The owned sends (PB.HG) run on the gather
  column's port cores and are bound by the fabric links, not by DRAM. Beside the decodes at 1M, 4.60 ms of planned
  sends ended 0.20 ms past 3.73 ms of decodes. Beside the block-select top-k, 0.49 ms pieces never ran past
  0.64 ms of steps. The only DRAM-region exposure is at 786k: the decodes region's second piece is launched after
  its last step (0.73-0.76 ms past).
- **Smaller remainders.** Full attention regions run 0.13-0.35 ms past on chip 31 (sometimes 28 / 30): their real
  compute is 1.29-1.45 ms against the 1.6 ms cover. Layer 1's attention is a window-only layer (compress ratio 0)
  with 0.95-1.1 ms of compute, so a full 1.6 ms piece there runs about 0.6 past.

Per region, off (the plan before GH.1) vs b (the default now), round 1:

### lanes4x2k_p131072: per region, off -> b (median of 6 stamped runs, worst chip; ms)

| region | off: history pieces (src, rows, est ms) | off: key pieces | off: est / cover | off: compute / stalls / past | **off exposed** | b: history pieces | b: key pieces | b: est / cover | b: compute / stalls / past | **b exposed** |
|---|---|---|---|---|---|---|---|---|---|---|
| ('attn', 0) |  |  | None / None | 1.26 / 0.00 / 0.00 | 0.00 |  |  | None / None | 1.32 / 0.00 / 0.02 | 0.02 |
| ('attn', 1) |  | L2 8192 rows 0.475; L8 8192 rows 0.475; L14 8192 rows 0.475 | None / None | 2.03 / 0.97 / 0.00 | 0.97 |  | L2 8192 rows 0.475 | None / None | 1.46 / 0.39 / 0.00 | 0.39 |
| ('tails', 2) |  |  | None / None | 0.94 / 0.00 / 0.03 | 0.03 |  |  | None / None | 1.14 / 0.00 / 0.03 | 0.03 |
| ('tails', 8) |  |  | None / None | 0.20 / 0.00 / 0.00 | 0.00 |  |  | None / None | 0.20 / 0.00 / 0.00 | 0.00 |
| ('attn', 10) |  |  | None / None | 1.34 / 0.00 / 0.00 | 0.00 |  |  | None / None | 1.34 / 0.00 / 0.00 | 0.00 |
| ('tails', 14) |  |  | None / None | 0.20 / 0.00 / 0.00 | 0.00 |  |  | None / None | 0.20 / 0.00 / 0.00 | 0.00 |
| ('attn', 7) | - | - | - | - | 0 |  | L8 8192 rows 0.475 | None / None | 1.56 / 0.00 / 0.00 | 0.00 |
| ('attn', 13) | - | - | - | - | 0 |  | L14 8192 rows 0.475 | None / None | 1.29 / 0.00 / 0.00 | 0.00 |
| sum of the regions' worst-chip exposure | | | | | **1.00** | | | | | **0.44** |

### lanes4x2k_p1024000: per region, off -> b (median of 6 stamped runs, worst chip; ms)

| region | off: history pieces (src, rows, est ms) | off: key pieces | off: est / cover | off: compute / stalls / past | **off exposed** | b: history pieces | b: key pieces | b: est / cover | b: compute / stalls / past | **b exposed** |
|---|---|---|---|---|---|---|---|---|---|---|
| ('attn', 0) | L2 4320 rows 1.993 |  | 1.993 / 1.6 | 2.22 / 0.00 / 0.00 | 0.00 | L2 4320 rows 1.993 |  | 1.993 / 1.6 | 2.32 / 0.00 / 0.00 | 0.00 |
| ('dec',) | L2 10432 rows 4.601 |  | 4.601 / 4.608 | 3.74 / 0.00 / 0.21 | 0.21 | L2 10432 rows 4.601 |  | 4.601 / 4.608 | 3.73 / 0.00 / 0.20 | 0.20 |
| ('attn', 1) | L2 1248 rows 0.682; L8 1792 rows 0.915 | L2 32000 rows 1.419; L8 21344 rows 0.997; L14 21344 rows 0.997 | 5.01 / 1.6 | 3.25 / 2.34 / 0.66 | 3.00 |  | L2 36544 rows 1.6 | 1.6 / 1.6 | 0.95 / 0.00 / 0.61 | 0.61 |
| ('tails', 2) |  | L2 32000 rows 1.419 | None / None | 0.22 / 0.00 / 0.93 | 0.93 |  | L2 27456 rows 1.239 | None / None | 0.22 / 0.00 / 0.79 | 0.79 |
| ('topk', 2) | L8 800 rows 0.491 |  | 0.491 / 0.5 | 0.65 / 0.00 / 0.00 | 0.00 | L2 1248 rows 0.682 |  | 0.682 / 0.5 | 0.64 / 0.00 / 0.11 | 0.11 |
| ('attn', 2) | L8 3392 rows 1.597 |  | 1.597 / 1.6 | 1.43 / 0.00 / 0.24 | 0.24 |  | L8 36544 rows 1.6 | 1.6 / 1.6 | 1.47 / 0.00 / 0.14 | 0.14 |
| ('attn', 3) | L8 3392 rows 1.597 | L8 21344 rows 0.997 | 2.594 / 1.6 | 1.54 / 0.11 / 0.70 | 0.81 |  | L8 27456 rows 1.239; L14 5312 rows 0.361 | 1.6 / 1.6 | 1.44 / 0.00 / 0.26 | 0.26 |
| ('attn', 4) | L8 3392 rows 1.597 |  | 1.597 / 1.6 | 1.44 / 0.00 / 0.14 | 0.14 | L8 3392 rows 1.597 |  | 1.597 / 1.6 | 1.44 / 0.00 / 0.14 | 0.14 |
| ('attn', 5) | L8 3232 rows 1.529 | L8 21312 rows 0.995; L14 21344 rows 0.997 | 3.521 / 1.6 | 2.31 / 0.83 / 0.65 | 1.48 | L8 3392 rows 1.597 |  | 1.597 / 1.6 | 1.44 / 0.00 / 0.14 | 0.14 |
| ('attn', 6) | L14 3392 rows 1.597 |  | 1.597 / 1.6 | 1.45 / 0.00 / 0.14 | 0.14 | L8 3392 rows 1.597 |  | 1.597 / 1.6 | 1.45 / 0.00 / 0.16 | 0.16 |
| ('attn', 7) | L14 3392 rows 1.597 |  | 1.597 / 1.6 | 1.45 / 0.00 / 0.14 | 0.14 | L8 3392 rows 1.597 |  | 1.597 / 1.6 | 1.45 / 0.00 / 0.17 | 0.17 |
| ('tails', 8) |  |  | None / None | 0.21 / 0.00 / 0.00 | 0.00 |  |  | None / None | 0.21 / 0.00 / 0.00 | 0.00 |
| ('topk', 8) | L14 800 rows 0.491 |  | 0.491 / 0.5 | 0.64 / 0.00 / 0.00 | 0.00 | L8 800 rows 0.491 |  | 0.491 / 0.5 | 0.64 / 0.00 / 0.01 | 0.01 |
| ('attn', 8) | L14 3392 rows 1.597 |  | 1.597 / 1.6 | 1.27 / 0.00 / 0.35 | 0.35 |  | L14 36544 rows 1.6 | 1.6 / 1.6 | 1.33 / 0.00 / 0.17 | 0.17 |
| ('attn', 9) | L14 3392 rows 1.597 | L14 21312 rows 0.995 | 2.593 / 1.6 | 1.56 / 0.26 / 0.67 | 0.92 | L14 960 rows 0.56 | L14 22144 rows 1.028 | 1.588 / 1.6 | 1.30 / 0.00 / 0.49 | 0.49 |
| ('attn', 10) | L14 1632 rows 0.846 |  | 0.846 / 1.6 | 1.33 / 0.00 / 0.00 | 0.00 | L14 3392 rows 1.597 |  | 1.597 / 1.6 | 1.29 / 0.00 / 0.29 | 0.29 |
| ('tails', 14) |  |  | None / None | 0.20 / 0.00 / 0.00 | 0.00 |  |  | None / None | 0.21 / 0.00 / 0.00 | 0.00 |
| ('attn', 11) | - | - | - | - | 0 | L14 3392 rows 1.597 |  | 1.597 / 1.6 | 1.27 / 0.00 / 0.31 | 0.31 |
| ('attn', 12) | - | - | - | - | 0 | L14 3392 rows 1.597 |  | 1.597 / 1.6 | 1.28 / 0.00 / 0.31 | 0.31 |
| ('attn', 13) | - | - | - | - | 0 | L14 3392 rows 1.597 |  | 1.597 / 1.6 | 1.29 / 0.00 / 0.29 | 0.29 |
| ('topk', 14) | - | - | - | - | 0 | L14 800 rows 0.491 |  | 0.491 / 0.5 | 0.64 / 0.00 / 0.10 | 0.10 |
| sum of the regions' worst-chip exposure | | | | | **8.36** | | | | | **4.70** |

### lanes4x1792s_p786432: per region, off -> b (median of 6 stamped runs, worst chip; ms)

| region | off: history pieces (src, rows, est ms) | off: key pieces | off: est / cover | off: compute / stalls / past | **off exposed** | b: history pieces | b: key pieces | b: est / cover | b: compute / stalls / past | **b exposed** |
|---|---|---|---|---|---|---|---|---|---|---|
| ('attn', 0) | L2 4320 rows 1.993 |  | 1.993 / 1.6 | 2.55 / 0.00 / 0.00 | 0.00 | L2 4320 rows 1.993 |  | 1.993 / 1.6 | 2.51 / 0.00 / 0.00 | 0.00 |
| ('dec',) | L2 7968 rows 3.55; L8 1696 rows 0.874 |  | 4.423 / 4.424 | 3.58 / 0.00 / 0.75 | 0.75 | L2 7968 rows 3.55; L8 1696 rows 0.874 |  | 4.423 / 4.424 | 3.58 / 0.00 / 0.73 | 0.73 |
| ('attn', 1) | L8 3392 rows 1.597 | L2 24576 rows 1.125; L8 16384 rows 0.8; L14 16384 rows 0.8 | 4.322 / 1.6 | 2.82 / 1.88 / 0.51 | 2.39 |  | L2 36544 rows 1.6 | 1.6 / 1.6 | 1.12 / 0.00 / 0.51 | 0.51 |
| ('tails', 2) |  | L2 24576 rows 1.125 | None / None | 0.22 / 0.00 / 0.71 | 0.71 |  | L2 12608 rows 0.65 | None / None | 0.80 / 0.10 / 0.26 | 0.36 |
| ('topk', 2) | L8 800 rows 0.491 |  | 0.491 / 0.5 | 0.61 / 0.00 / 0.00 | 0.00 |  | L8 8800 rows 0.499 | 0.499 / 0.5 | 0.62 / 0.00 / 0.00 | 0.00 |
| ('attn', 2) | L8 3392 rows 1.597 |  | 1.597 / 1.6 | 1.46 / 0.00 / 0.14 | 0.14 |  | L8 36544 rows 1.6 | 1.6 / 1.6 | 1.47 / 0.00 / 0.16 | 0.16 |
| ('attn', 3) | L8 3008 rows 1.433 | L8 16384 rows 0.8 | 2.233 / 1.6 | 1.44 / 0.00 / 0.65 | 0.65 | L8 2688 rows 1.297 | L8 3808 rows 0.301 | 1.598 / 1.6 | 1.44 / 0.00 / 0.28 | 0.28 |
| ('attn', 4) | L14 3392 rows 1.597 |  | 1.597 / 1.6 | 1.44 / 0.00 / 0.13 | 0.13 | L8 3392 rows 1.597 |  | 1.597 / 1.6 | 1.44 / 0.00 / 0.16 | 0.16 |
| ('attn', 5) | L14 3392 rows 1.597 | L8 16384 rows 0.8; L14 16384 rows 0.8 | 3.197 / 1.6 | 2.13 / 0.67 / 0.50 | 1.17 | L8 3392 rows 1.597 |  | 1.597 / 1.6 | 1.47 / 0.00 / 0.13 | 0.13 |
| ('attn', 6) | L14 3392 rows 1.597 |  | 1.597 / 1.6 | 2.62 / 0.00 / 0.00 | 0.00 | L8 1120 rows 0.628 | L14 20704 rows 0.971 | 1.599 / 1.6 | 1.44 / 0.00 / 0.45 | 0.45 |
| ('attn', 7) | L14 2112 rows 1.051 |  | 1.051 / 1.6 | 1.47 / 0.00 / 0.00 | 0.00 |  | L14 28448 rows 1.278 | 1.278 / 1.6 | 1.44 / 0.00 / 0.00 | 0.00 |
| ('tails', 8) |  |  | None / None | 0.20 / 0.00 / 0.00 | 0.00 |  |  | None / None | 0.20 / 0.00 / 0.00 | 0.00 |
| ('attn', 9) |  | L14 16384 rows 0.8 | 0.8 / 1.6 | 1.32 / 0.00 / 0.00 | 0.00 | L14 3392 rows 1.597 |  | 1.597 / 1.6 | 1.29 / 0.00 / 0.30 | 0.30 |
| ('tails', 14) |  |  | None / None | 0.20 / 0.00 / 0.00 | 0.00 |  |  | None / None | 0.21 / 0.00 / 0.00 | 0.00 |
| ('topk', 8) | - | - | - | - | 0 | L14 800 rows 0.491 |  | 0.491 / 0.5 | 0.61 / 0.00 / 0.00 | 0.00 |
| ('attn', 8) | - | - | - | - | 0 | L14 3392 rows 1.597 |  | 1.597 / 1.6 | 1.30 / 0.00 / 0.33 | 0.33 |
| ('attn', 10) | - | - | - | - | 0 | L14 3392 rows 1.597 |  | 1.597 / 1.6 | 1.29 / 0.00 / 0.25 | 0.25 |
| ('attn', 11) | - | - | - | - | 0 | L14 1312 rows 0.71 |  | 0.71 / 1.6 | 1.34 / 0.00 / 0.00 | 0.00 |
| sum of the regions' worst-chip exposure | | | | | **5.95** | | | | | **3.66** |

The stamps cover the regions only. With b, the plan leaves rows that no region before their reader can take. These
are sent serially at the table and do not show in the region sums: at 1M, L8 history rows 14368-16000 and L14
15328-16000 (est ~1.1 ms together); at 786k and 131k, none. Source 2 cannot be hidden completely at 1M: its
history (7.3 ms est) and key sends (2.8 ms) need ~10 ms, and only ~7.4 ms of compute runs before layer 2's reader
(attn 0, decodes, the window-only attn 1, top-k 2). Its L2 key remainder now runs past tails 2 and attn 1 instead of
stalling the attention launches.

## 2. The fixes (step 2), each a letter of `GATHER_PLAN` (call-time; off = the plan before GH.1)

- **(b)** One plan for both kinds of send (`gather_hide.Hide._long_plan` place_joint). Each region gets one budget,
  its cover. Sources go in reader order. In each region, a source's key pieces come first (earlier deadline: the
  indexer's score), then its history items, each cut where the region's cover ends. Key pieces are allowed after the
  decodes' region, up to the source's tails region; history pieces are allowed as before. `Keys.demand` predicts the
  key rows before the decodes (index_keys._span, the rows the decodes hold) and `Keys.use_plan` takes the pieces after
  them (rows past the prediction would go serially; none are expected). Short histories (no PB.6L pieces, e.g.
  131k): `Keys.make_plan(spread=True)` puts each source's piece on the attention phase with the fewest key sends,
  latest first, so it no longer sits on attn 1 with the others. This also moves layer 1's later-source pieces out of
  its region, which is task (b).
- **(c)** Whatever no region's cover takes goes serially at its reader (history at the table, as before; keys at the
  indexer via Keys.finish), instead of into the last allowed region past its cover. Without b, it trims make_plan's
  pieces to the cover the history plan left.
- **(a)** The regions beside DRAM-bound steps are planned at the measured rate: the decodes' cover is 1.0 x their
  estimate (was 1.2) and the block-select top-k's is 0.6 ms (was 0.5).

## 3. Walls per rung (ms, median; p10-p90 in the log)

| rung | off (r1 / r2) | b (r1 / r2) | bc (r1) | c (r1) | abc (r1) | ab (r2) |
|---|---|---|---|---|---|---|
| 4x2k p131072 | 99.41 / 101.14 | 99.10 / 100.99 (-0.31 / -0.15) | 99.30 (-0.10) | 99.52 (+0.12) | 100.09 (+0.68, one 124.7 outlier) | 101.15 (+0.01) |
| 4x2k p1024000 | 129.01 / 130.94 | 125.91 / 128.58 (**-3.09 / -2.37**) | 126.42 (-2.58) | 130.13 (+1.12) | 126.19 (-2.82) | 128.68 (-2.27) |
| 4x1792s p786432 | 125.97 / 124.99 | 123.10 / 122.16 (**-2.87 / -2.84**) | 123.53 (-2.44) | 125.83 (-0.14) | 122.69 (-3.28) | 122.08 (-2.91) |

Exposed gathers from the stamps (sum over regions, worst chip; median ms; regions only, serial sends excluded):

| rung | off | b | bc | c | abc | ab |
|---|---|---|---|---|---|---|
| 4x2k p131072 | 1.00 / 0.95 | 0.43 / 0.53 | 0.41 | 0.94 | 0.44 | 0.51 |
| 4x2k p1024000 | 7.95 / 7.86 | 4.23 / 4.34 | 3.40 | 2.08 | 3.32 | 4.31 |
| 4x1792s p786432 | 5.73 / 5.88 | 3.36 / 3.42 | 3.23 | 1.72 | 2.29 | 2.67 |

- c lowers the stamped exposure but not the walls: its sends only move out of the regions, and the owned send runs
  on the gather column's port cores either way, at the alone rate. A serial send therefore costs what its overrun
  cost. That is not true of the PB.6L high_bw_all_gather, where serial ran 2.4x faster.
- a lowers the 786k exposure by 0.7 ms (the decodes region no longer runs past), but the walls do not move beyond the
  noise (r2, ab vs b: 131k +0.16, 1M +0.10, 786k -0.08).
- Device time: the regions' compute spans rise at 131k (6.0 -> 8.6 ms) only because two more attention phases (7,
  13) become regions, beside their key piece. They are not slower: 1.56 / 1.29 ms, as in the other regions of
  their kind. At 1M / 786k the spans go 25.0 -> 26.2 / 22.2 -> 24.1 in r1 and 25.3 -> 25.9 / 20.6 -> 22.5 in r2;
  that includes the past-the-compute time of the new pieces. The plain profile in the orchestrator's A/B gives the
  per-section device time.

## 4. (d) Can the gather column take more work now that only matmul cores are capped?

No. The owner rule of 2026-12-01 caps matmul cores at 110. Inside a gather_hide region the compute sub-device is the
11 x 10 matmul grid, and every op of the compute block has to stay on it (DS41-382). The gather sub-device is the
12th column (10 cores), and the owned send already uses 1 home core + 4 directions x 2 links = 9 of them
(HIST_OWNED_LINKS=2 is the fabric's maximum per direction; DS41-315). Its rate (~24 MB/ms received a chip) is the
links' rate: the planned estimates match chip 31's measured gather ends to within 0.1-0.3 ms per region, and a send
runs as fast beside the DRAM-bound decodes as alone. Extra cores on the column would add no link. A wider gather
sub-device would take cores from the 110 matmul cores of the attention phase it hides behind. The cap change
therefore frees no gather capacity. What would hide more of source 2 at 1M is more compute to hide behind before
layer 2: layer 0's and layer 1's MoE (~1.7 ms each) as regions. Their dispatch / combine are fabric ops on the full
grid, so that is a separate design step.

## 5. Default chosen

`GATHER_PLAN=on` = **b** (`gather_hide.GATHER_PLAN_ON`). It is the best wall total over both rounds: -3.1 / -2.4 ms
at 1M, -2.9 / -2.8 at 786k and -0.3 / -0.2 at 131k (2-2.5 % of the packed wall at 786k-1M), and it cuts the stamped
exposure by 45-55 %. bc, abc and ab are within 0.5 ms of b on every rung, so the extra letters add nothing measurable
and are left off (still selectable). The bytes are the same at the same rows: the change only decides when, and
beside what, each piece is sent. Single requests never build a Hide (the cross-branch unit is unchanged).

## Re-run

    BRINGUP_CHUNK=8192 DS41_PACKED=on DS41_PACKED_MOE=on DS41_PACKED_GATHER_HIDE=on DS41_PACKED_ATTN_ONECALL=on \
      DS41_PACKED_HOST_FAST=on DS41_PACKED_LANE_BALANCE=on DS41_PACKED_LONG_HIDE=on DS41_PACKED_GLUED=on \
      DS41_PACKED_GLUED_ONECALL=on DS41_PACKED_GLUED_DYNAMIC=on DS41_POS_DYNAMIC=on DS41_ENGRAM_TABLE=resident \
      BRINGUP_POS_TOKENS=agentic_cc DS41_DECODER_SKIP=decode GH1_N=16 GH1_STAMPED=4 \
      GH1_SIDES=off:GATHER_PLAN=off,b:GATHER_PLAN=b,ab:GATHER_PLAN=ab scripts/run_safe_pytest.sh --run-all \
      --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_gh1_gather_plan.py
