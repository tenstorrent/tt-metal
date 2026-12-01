# Changelog: g6_to_memory_config

## Phase 0 — Core Implementation
- **Date**: 2026-11-27
- **What was done**: Initial implementation via incremental pipeline (planner → implementer → verifier). Owner-move design: `pull_shard`, `pull_bank`, `push_shard`, `push_bank` and `bounce` regimes. Each page is moved by a core that owns one side of it (one NoC transfer per page), or by `bounce` for DRAM→DRAM (two transfers, the minimum). One `generic_op` program per call, cached per placement pair, with the base addresses patched on a cache hit.
- **SUPPORTED at Phase 0**:
  - dtype = [bfloat16], layout = [TILE], rank = [2, 3, 4], alignment = [tile_aligned, h_non_aligned];
  - in_scheme / out_scheme = all four schemes; in_buffer / out_buffer = [dram, l1];
  - EXCLUSIONS = [{out_scheme: width_sharded, out_buffer: dram}].
- **Accuracy achieved**: bit-exact. PCC = 1.000000, max_abs_err = 0, rel_rms_err = 0, max ULP = 0, measured on 4 shapes (one per regime: Qwen 2058, 2105, 2071, Qwen 2077 shape) via `test_g6_to_memory_config_precision_baseline.py`. The 19 bf8b/bf4b cells are also bit-exact with the gate lifted in-process.
- **Golden suite at Phase 0**: 91 / 117 registry cells passing; 26 xfail_expected (bf8b, bf4b, DRAM width-sharded target); 0 supported_fail / xpass_drift / xfail_wrong_mode. Plus 88 / 88 regression tests, for 179 / 205 total (per `verifier_report.json`).
- **Device perf baseline**: PERF FOCUS Qwen 2183 (bf4b, gate lifted) runs in 307–318 µs. That beats stock's 348.36 µs but misses the lead's ≤ 276.48 µs; the target is Refinement 2. Qwen 2078 `pull_bank` runs in 53.5 µs (1.18× DRAM roofline). Full table in `verification_report.md`.
- **Issues encountered**: no drift. Verifier fixes:
  - DRY: one source for the per-kernel `movers_per_owner` / `mover_index` CT args;
  - removed the unreferenced compute-kernel stub;
  - corrected the stale bounce-CB maximum in `l1_ledger.md` (429696 B).
- **Tests added**: `test_g6_to_memory_config.py` (acceptance), `test_g6_to_memory_config_perf_knobs.py`, `test_g6_to_memory_config_precision_baseline.py`.

## Refinement 1 — Block formats and DRAM width-sharded targets
- **Date**: 2026-11-27
- **What was done**: Widened `SUPPORTED["dtype"]` to `[bfloat16, bfloat8_b, bfloat4_b]` and emptied `EXCLUSIONS` (the DRAM width-sharded target is gone), so `SUPPORTED == TARGET` on every axis. Zero kernel or descriptor changes: `page_size` from `buffer_aligned_page_size()` is the only dtype-dependent quantity and `cb_bounce_pages` already takes the input dtype as its data format. DRAM width-sharded targets run on the unchanged `bounce` regime through the target `TensorAccessor`. Reused: all five regimes, both kernels, the bounce CB and the BB-05 clamp. Added: nothing on the device side.
- **Accuracy achieved**: bit-exact (`torch.equal`; `helpers.TOLERANCES` is `"exact"` for every dtype). PCC = 1.0, relative RMS = 0, on Panoptic 11 bf8b (`push_shard`), Qwen 2178 bf4b (`bounce`, DRAM width-sharded on 8 banks), all 19 block-format golden cells and all 12 loose cases.
- **Golden test progress**: targeted slice 31 / 31 (12 bf8b + 7 bf4b `test_op` cells, 12 `test_op_loose` cases incl. the 7 formerly xfail). With EXCLUSIONS empty and SUPPORTED equal to TARGET, every cell is now a supported cell: expected 117 / 117 registry cells + 88 / 88 regression = 205 / 205 (the harness's full run is the confirmation of record).
- **BB-05**: every new cell is under the 1347776 B budget; max `l1_op_bytes` = 429696 B (Qwen 2183, `bounce_block_pages` 373). bf8b cells land on `push_shard` / `pull_bank`, bf4b cells on `bounce` with 110 movers (`probes/probe_016.py`).
- **Device perf**: Qwen 2183 (PERF FOCUS, bf4b `bounce`) 311.2 / 317.7 / 313.7 µs device kernel duration (median 313.7 µs) vs the Phase 0 band of 307–318 µs: no regression. Still 1.53× its 204.8 µs DRAM roofline, above the lead's 276.48 µs bound; the coalesced-write lever (`bounce_dram_shard`) is Refinement 2.
- **Issues encountered**: None. A previous run was interrupted after the code and test edits; this run re-verified them on device and closed the refinement out.
- **Tests added**: `test_g6_to_memory_config.py::test_block_format_case` (Panoptic 11 bf8b `push_shard`, Qwen 2178 bf4b `bounce`, regime and page size pinned); `test_refused_cells` re-targeted to float32 → `UnsupportedAxisValue` (no `ExcludedCell` remains); `test_g6_to_memory_config_precision_baseline.py` gains one bf8b and one bf4b exact case. Acceptance + precision baseline: 32 / 32.

## Refinement 2 — Speed up the perf-flagged profile: coalesce writes into the DRAM width-sharded target
- Date: 2026-11-27
- What was done: Knob-turn on the `bounce` regime; still one program per call. Each knob has one source of truth in the descriptor module and is part of the cache key.
  - Shipped, default on: `BOUNCE_WRITE_RUN_PAGES = 0`. The bounce writer issues one NoC write per run of pages contiguous in the target (a 64-page, 36 KB shard row on 2183) instead of one per page. Run lengths come from `num_contiguous_pages` on the target accessor, so the ragged last shard of 2184 is handled by the accessor. Runs never cross a CB block; adjacent runs merge by address. Interleaved targets still write per page.
  - Parked, default off (measured a loss): `BOUNCE_TARGET_ORDER`. Movers take contiguous ranges of a sharded DRAM target's storage order, `[storage_slot, core_pages]`, mapped on the host by `storage_slot_of` and walked on the device through `shard_pages` (`g6::for_each_storage_page`). Each mover then writes one bank, and movers are interleaved over the shards.
  - Parked, default off (noise): `BOUNCE_BANK_STAGGER`. Mover i's page-order walk is rotated so it starts on target shard i mod S (`g6::for_each_page_segment`).
  - `ABLATE_DEFINES` (default empty) compiles out the read or write payload for perf ablation.
  - Reused: the `bounce` regime, its CB, its block/depth knobs and the BB-05 clamp. Added: the `BounceFill` / `BounceDrain` block cursors shared by both walks, CT arg 8 `bounce_order`, a third bounce RT arg (`rotation`), and `plan_of` field `bounce_order`.
  - Removed the env-var debug hooks an interrupted earlier attempt had left in the descriptor.
- Device perf (Tracy, device kernel ns, median of 3, same session; per-page writes → coalesced runs):
  - 2183: 325.5 → 294.8 µs (Refinement 1 recorded 313.7 µs). That is 1.44× the 204.8 µs roofline, above the 276.48 µs goal and below stock's 348.36 µs.
  - 2184: 261.6 → 233.0; 2179: 178.6 → 157.7; 2182: 67.0 → 58.8; 2178: 26.3 → 25.2.
  - bf16 DRAM→DRAM interleaved: 30.5 → 31.2 (noise; no runs exist on an interleaved target).
  - Guard set, one per regime, HEAD vs new (ns): pull_shard 2933/3021, pull_bank 2881/2859, push_shard 3047/3144, push_bank 1658/1541. All within noise; the non-bounce kernel code is unchanged.
- Levers measured and not kept on:
  - storage-order assignment: 555 µs with row-clustered movers, 375 µs with movers interleaved over shards (vs 295–302 µs). Writes alone 211 vs 184 µs, reads alone 180 vs 165 µs. Per-core maps show the movers feeding one bank starving each other on NoC1.
  - bank stagger: 306.8 vs 302.2 µs. A host-side stagger of the read start banks also measured as noise (300.7 µs).
  - `bounce_depth` 3/4/8: 316/296/306 µs.
  - write caps of 8/28 pages: 295.6/296.6 µs. Past ~4.6 KB per write, size no longer matters.
- Bottleneck now (2183 ablation): reads alone 165 µs, writes alone 184 µs, sync floor about 1 µs, full 295–302 µs. Per-core read time ranges from 30 to 290 µs by grid row, but the aggregate read rate is flat at about 165 GB/s for the whole call. The op is DRAM-efficiency-bound on 576 B reads mixed with coalesced writes, not on per-core balance; bf16 with 2 KB pages reaches about 515 GB/s on the same path. The remaining lever is read coalescing from the interleaved source, which is Refinement 3's scope.
- Accuracy achieved: bit-exact (`torch.equal`, gate `"exact"`): PCC = 1.0, relative RMS = 0. Covered: every bf4b golden cell, all 12 loose cases, and the new knob matrix (2184 ragged width-sharded, 2178, bf16 interleaved, ragged DRAM height-sharded bf16, ragged DRAM block-sharded bf8b × 5 knob variants).
- Golden test progress: targeted slice `-k "BFLOAT4_B or test_op_loose"` 19 / 19. Unit directory 72 / 72 (acceptance + perf knobs + precision 47, bounce knob matrix 25).
- Issues encountered:
  - A first version of the drain computed a sharded `get_noc_addr` per page and regressed 2183 to about 323 µs. Feeding the drain one address per run restored the baseline.
  - Tracy capture crashed intermittently (exit 3, no CSV); those runs were repeated.
  - The NoC-estimator CLI is not built in this checkout, so the ceiling reasoning uses measured ablations.
- Tests added: `test_g6_to_memory_config_bounce_write_runs.py::test_bounce_knobs_exact` (25 cases). Probes: `probes/bench_bounce.py` (perf-only bench with knob and ablation switches), `probes/zones.py` and `probes/zone_map.py` (device-zone summaries and per-core maps).

## Refinement 3 — Close the remaining gap on the flagged bf4b DRAM→DRAM profile
- Date: 2026-11-27
- What was done: Knob-turns on the `bounce` reader on top of Refinement 2's write path; still one program per call. Every knob has one source of truth in the descriptor module and is part of the cache key.
  - Shipped, default on: staged coalesced reads (`BOUNCE_READ_COALESCE`). An interleaved source is read with one NoC read per bank run of the block (pages `p, p+8, …` are contiguous in one bank) into `cb_bounce_stage`. Self-aimed L1 reads then put each page in its page-order CB slot, so the writer's coalesced target runs are unchanged. An interrupted earlier attempt left this path in the tree, default on for every page size. It is now gated by `BOUNCE_STAGE_BELOW_PAGE_BYTES = 1024`: only 576 B (bf4b) pages are staged. Staging 1088 B and 2048 B pages measured as a loss: bf8b width-sharded target 114.8 → 119.5 µs, bf16 interleaved 31.8 → 33.4 µs.
  - Shipped, default on: `BOUNCE_STAGED_DEPTH = 6` blocks per core for a staged read. A staged block lands in one burst after its reorder, and once reads got faster the writer binds, so finer blocks let it start earlier. `BOUNCE_DEPTH = 2` stays for per-page reads, where 6 tiny blocks only add handshakes (bf16 16×128×1536: 30.5 → 33.9 µs).
  - Parked, default `"none"` (measured a loss): `BOUNCE_NOC_SWAP`. The bounce NoCs (reads NoC1, writes NoC0) are swapped on a grid subset, built as a second kernel group. On 2183 vs 268 µs: all cores 385, right half 289, odd columns 287, bottom half 283, odd rows 279, checker 278 µs.
  - Parked, default one block: `BOUNCE_STAGE_PAGES` (stage chunk smaller than a block). 64 or 128 pages measured as noise (265 / 263 vs 268 µs; with depth 6, 265 vs 256 µs).
  - Not built: `trid_double_issue` overlap of the L1 reorder with the next DRAM reads. Ablating the reorder entirely measured 274.2 vs 268.8 µs on 2183, so it is off the critical path and overlapping it cannot win. Bank-affine reads were not built either: per-bank movers break the writer's page-order target runs, and Refinement 2 measured one-bank-per-mover writes as a loss (375–555 µs).
  - Reused: the bounce regime, `BounceFill` / `BounceDrain`, the stage reorder in `read_pages`, the BB-05 clamp (which now counts the stage). Added: the page-size gate, the staged depth, the NoC-swap kernel groups, and plan fields `bounce_noc_swap` / `noc_swap_cores`. `plan_of(...)["bounce_depth"]` now reports the effective depth (0 outside `bounce`).
- Device perf (Tracy, device kernel ns, fresh-cache runs, median of 3; Refinement 2 → Refinement 3):
  - 2183: 294.8 → 260.2 µs, 1.27× the 204.8 µs roofline. Under the 276.48 µs goal and stock's 348.36 µs.
  - 2184: 233.0 → 203.2 µs (bound 218.2, 1.26× roofline); 2179: 157.7 → 141.3 (bound 155.5, 1.23×); 2182: 58.8 → 52.1 (bound 60.5, 1.16×); 2178: 25.2 → 22.4.
  - Unchanged paths, same session: bf16 DRAM→DRAM interleaved 31.2 → 31.0 µs. bf16 / bf8b → DRAM width-sharded at 20480 pages: 222.8 / 114.8 → 228.2 / 115.1 µs, within run-to-run noise (same per-page path).
  - Non-bounce regimes: kernels unchanged, and the descriptor builds the same single kernel group, so the Refinement 2 guard numbers stand.
- Bottleneck now (2183 ablation, depth 6): readers finish by 150 µs on every core. Writers bind: 259 µs max, 189 µs median, rising with grid x and y. Writes-only runs into targets on just DRAM banks 0–3 or 4–7 show the same distance gradient (15 → 103 µs per core). This is NoC arbitration unfairness between movers on shared paths, not DRAM bandwidth: aggregate 365 GB/s against the 460.8 GB/s roofline. Next lever: a rate-balanced or dynamic bounce assignment, where far cores take fewer pages or movers claim blocks from a shared counter. Not done here because it changes the work split, not a T1/T2 knob on the existing reader/writer pair.
- Accuracy achieved: bit-exact (`torch.equal`, gate `"exact"`): PCC = 1.0, relative RMS = 0. Covered: every bf4b golden cell, all 12 loose cases, and the knob matrix (2184 ragged width-sharded, 2178, bf16 interleaved, ragged DRAM height-sharded bf16, ragged DRAM block-sharded bf8b × 8 variants).
- Golden test progress: targeted slice `-k "BFLOAT4_B or test_op_loose"` 19 / 19. The harness's pre-refinement run of this tree was 205 / 205. Unit directory 87 / 87.
- Issues encountered:
  - The coalesced-read default inherited from an interrupted attempt regressed the bf16 DRAM→DRAM guard by about 10% (30.5 → 33.5 µs). The page-size gate removes that.
  - Tracy occasionally wrote no ops CSV; those runs were repeated.
- Tests added: `test_g6_to_memory_config_bounce_write_runs.py` gains `per_page_reads`, `staged_all` (stage every page size, 5-page ragged chunks) and `noc_swap` (checker) variants. Its plan checks now pin staging, effective depth, CB capacity and the NoC swap. Probes: `probes/bench_bounce.py` gains string knobs and the `banks0_3` / `banks4_7` / `bf16_ws` / `bf8b_ws` scenarios.

## Perf 1 — Beat stock on every production cell: owner walks, L1-shard pulls with a NoC plan, DRAM push/pull balance
- Date: 2026-11-28. Device kernel ns are bench medians of launches 2..12, one process per cell (`generated/meta/g6_to_memory_config/bench/bench_cases.py`, chip 1, p150b at 1350 MHz). `stock` is `ttnn.to_memory_config` timed the same way. Where only the A/B session's stock exists (`ab.json`), it is marked "A/B". SUPPORTED is unchanged.

### Measured breakdown (commit 0ecac32, before this pass)
- Stages: one mover kernel per owner (pull = NCRISC/NoC0, push = BRISC/NoC1, bank walkers on all 110 cores). Each stage is an owner/bank walk, then issue, then one barrier. There is no CB outside `bounce`. Zones were `G6_*_ISSUE`, `G6_*_DRAIN` and `G6_OWN_SCAN`.
- Cumulative peel, ns. "No zones" = stage zones compiled out. "Walk only" = transfers replaced by an asm sink that keeps the address walk. "Floor" = walk skipped as well.

  | cell (regime) | full | no zones | walk only | floor | stock |
  |---|---|---|---|---|---|
  | q2158 (pull, 1 core, 8 pages) | 384 | 304 | 162 | 33 | 353 |
  | q2121 (pull, 8 owners in an 11x2 box) | 1255 | 1174 | 598 | 415 | 1079 |
  | q2064 (pull, L1 interleaved, 17 pages/owner) | 1323 | 1244 | 780 | 387 | 1259 |
  | q2131 (pull, DRAM, 6 pages/owner) | 1042 | 966 | 523 | 389 | 1029 |
  | q2073 (push 40 -> 8 L1 WS) | 3661 | 3544 | 579 | 482 | 1296 |
  | p7 (push bf8b 80 owners -> DRAM) | 15778 | 15768 | 2153 | 485 | 15353 |
  | q2075 (pull_bank, 110 cores) | 45823 | 45829 | 2596 | 1107 (scan kept) | 45086 |
- Ranked by measured headroom:
  1. Group A writes: ~2950 ns of 3544 on q2073. Per-core issue time grows with the source's x. NoC1 routes y first, so every push climbs to the single target row and then shares that row's links.
  2. The owner walk (`shard_pages` + `get_noc_addr`): ~250 cycles fixed, ~31 per page.
  3. Stage zones: ~80 ns per owner kernel, profiled runs only.
  4. Bounding-box launch stagger: q2121, about 135 ns.
  5. DRAM fairness on D/E: equal work per core, finishing times 4.5k–21.5k cycles (p7) and 6.5k–61k cycles (q2075).
- Roofline gate: D and E sat at 1.6x and 1.18x their DRAM rooflines, with per-core imbalance as the measured cause; A, B, C and the small cells have no DRAM roofline ("L1 only" or launch floor), so stock was their bound.

### Portfolio and verdicts (4 parallel `perf-part-optimizer` subagents + 2 measured by the coordinator)
| idea | verdict | focus before -> after (stock) | notes |
|---|---|---|---|
| stage zones opt-in (`STAGE_ZONES`, coordinator) | WIN (profiled measurement only) | q2158 384 -> 304, q2064 1323 -> 1244, q2121 1255 -> 1174 | Zero effect without the profiler: the macro was already empty there. Stock's kernels carry no zones. |
| owner_walk_lean | WIN | q2064 1244 -> 1101 (1261), q2121 1152 -> 1112, q2063 1129 -> 981 | Coalescing alone (one 16 KB transfer) REGRESSION: q2158 548, q2067 3233 vs 2961. Rotated pull walks are mixed: q2121 -3%, q2131 / q2154 +5–8%. Two movers on pulls: 2D or single-core owners -30–40%, one-row owners +30–80%. None of these graduated. |
| reshard_l1_route (group A) | WIN | q2073 3547 -> 1108 (1289), q2070 3656 -> 1169 (1809) | Menu on q2073: push NoC0 1568; push NoC0 runs 1609; pull NoC0 runs 1419; pull runs with both RISCs on NoC0 (`DM_DYNAMIC_NOC`) 1446; pull runs with a per-run NoC plan 1108 (graduated). |
| push_dram_balance (group D) | WIN with carve-outs | p7 15703 -> 10367 (15486) | Menu on p7: 1 mover + rotation 14781; 2 movers 50/50 + rotation 13669; NoC1 share 9/10/11/12 of 16: 11747 / 10367 / 10653 / 11365; every mover on NoC0 26844 (null). One-row owners with 10/16 regress: q2071 +32%, q2069 +59%. |
| pull_bank_balance (group E) | WIN | q2075 45644 -> 36609 (44959), q2078 53710 -> 42724 (53648) | Alternate pages on 2 movers: 41582. Contiguous halves: 37341. Halves + window of 4: 36706. A host bank-hint lookup measured the same as the firmware-table scan on the focus cells and is not graduated (it needs a host map). A position-dependent NoC split: NULL. |
| launch on owner cores only (coordinator) | WIN | q2121 1110 -> 979 (1079), q2058 1431 -> 1428 (1520) | Flat wherever owners already fill their box. |

### Graduated (one commit each, in order; golden 205/205 and unit 87/87 at every commit)
1. `d1d0cd922ec` **Stage zones opt-in.** The `G6_*` zones compile only with `STAGE_ZONES = True` (define `G6_ZONES`). Owner-regime ablation defines added: `G6_ABLATE_READ` / `G6_ABLATE_WRITE` (keep the walk) and `G6_ABLATE_WALK`. Domain: every kernel. The zones are permanent and one knob away; this changes profiled numbers, not production device time.
2. `eb67b4dd26b` **Lean owner walk.** `g6::owner_walk` replaces the `shard_pages` walk in `pull_shard` and `push_shard` everywhere (the old walk is deleted). Per-mover RT args `[cols, first_page, r0, c0, count]` come from `owner_rects` / `owner_share_args`; transfers are one-packet. Domain: every owner cell, no carve-out.
3. `b8045f1b1dd` **L1-sharded targets always pull.** The pull reads one run per transfer when the source is sharded; the run rule (stop at the next source-shard column edge) is shared by host and kernel. For an L1-sharded source, `noc_choice` (greedy over a NoC0/NoC1 link-load model in logical coordinates) picks a NoC per run, and BRISC/NoC1 becomes a second mover that takes the NoC1 runs. The "more owners moves" tiebreak is deleted.
   - Carve-out (feasibility): no plan past 256 runs per owner or 1024 runs in total, because of mask words and host planner cost. Those runs stay on NoC0.
4. `47fa2766461` **Push into DRAM interleaved: bank rotation + uneven two movers.** Owner k's rows start at the column whose page is on DRAM bank `k mod NUM_DRAM_BANKS` (computed in the kernel). BRISC/NoC1 writes 10/16 of each shard when owners span ≥ 3 core rows, or 13/16 when they sit on one row with ≥ 32 KiB per owner; NCRISC/NoC0 writes the rest. Measured carve-outs, written as "else one mover":
   - Two-row owners: q2061 1477 -> 1555 (+5%), q2062 1480 -> 1545 (+4.4%). These would have tied stock. f314 was 1073 -> 954 with two movers and loses that by the carve-out.
   - One row under 32 KiB per owner: q2069 (30 KiB) 1245 -> 1386 (+11%).
   - q2096 (40 KiB) is flat with two movers (1412–1419 vs 1422–1432), so it keeps the new path; the threshold was lowered from the subagent's 64 KiB.
   - Three to seven owner rows are untested and take the many-rows split.
5. `6782a5cf68a` **pull_bank.** With P > L1 banks, two movers each read a contiguous half of the core's stripe, with at most 4 reads in flight per mover by transaction id. Window off vs on: q2078 44288 -> 42856, q2075 37343 -> 36799. The own-bank scan matches the firmware `l1_bank_to_noc_xy` table directly, for `push_bank` as well. Carve-out (measured): P ≤ banks keeps one mover (q2089, 96 pages: one mover 4.9% faster).
6. `fbf3f2576ee` **Owner kernels launch on the owner cores only.** `core_rects` replaces the bounding box (the box code is deleted). Domain: all shard regimes.

### Loss groups of the operator findings (bench, same chip; before = 0ecac32 as shipped, zones on)
- operator group A: q2073 3661 -> 1113, stock 1296; q2081 3661 -> 1115, stock 1295; q2136 3664 -> 1108, stock 1285; q2172 3650 -> 1107, stock 1288; q2070 3747 -> 1150, stock 1828; q2133 3767 -> 1118, stock 1820; q2166 3760 -> 1130, stock 1792
- operator group B: q2121 1249 -> 979, stock 1079; q2058 1568 -> 1428, stock 1520
- operator group C: q2064 1323 -> 1124, stock 1259; q2161 1332 -> 1130, stock 1260; q2127 1322 -> 1134, stock 1261
- operator group D: p7 15778 -> 10324, stock 15353; p5 8362 -> 5550, stock 8079; p2 15696 -> 10310, stock 15723
- operator group E: q2075 45823 -> 36821, stock 45086; q2078 53984 -> 42988, stock 53757
- Near-ties and the remaining losses: q2099 1600 -> 1526 (stock 1615); q2131 1042 -> 950 (1029); q2164 1044 -> 953 (1029); q2097 1053 -> 959 (1030); q2068 1052 -> 954 (1026); q2168 1569 -> 1514 (1596); q2158 384 -> 306 (353); q2157 384 -> 301 (355); q2154 706 -> 605 (707); q2063 1199 -> 1001 (1191).
- operator candidate 1 (`MOVERS_PER_OWNER = 2` per regime): graduated in changed form.
  - pull_bank: contiguous halves plus a 4-read window, not alternate pages (41.6 vs 36.6 us on q2075), and only when P > banks.
  - Push into DRAM: an uneven NoC1/NoC0 split with bank rotation, not 50/50 (13.7 vs 10.4 us on p7), with the carve-outs above.
  - L1-shard -> L1-shard pull: the second mover is driven by the NoC plan.
  - Not used for pulls from interleaved sources or pushes into L1 interleaved: one-row owners measured 30–80% slower with two movers (owner_walk_lean).
  - The knob now defaults to 0 (the plan decides); 1 and 2 still force it.
- operator candidate A (move the 40 -> 8/10 reshard by the target owners, one transfer per run): graduated (`b8045f1b1dd`), with a NoC plan per run. Pull by runs on NoC0 alone reached 1419 ns, which does not beat stock's 1289.
- operator candidate B and C (remove the fixed pull-issue setup; launch on the owner rectangles): graduated (`eb67b4dd26b`, `fbf3f2576ee`). The ~420-cycle G6_PULL_ISSUE was the `shard_pages` walk (walk-only ablation 598 vs 415 ns floor on q2121) plus the ~51-cycle zone.
- operator candidate D (per-owner start rotation over the DRAM banks on top of candidate 1): graduated (`47fa2766461`). Rotation is worth ~12% on p7 at a 10/16 split (11864 without vs 10367 with).

### Guard set / no-regression
- Every production cell, all 105, was re-measured on the final tree. 105/105 beat stock:
  - min 1.044x (q2094: 1529 vs bench stock 1596), median 1.233x.
  - Per regime min / median: pull_shard 1.044 / 1.115, push_shard 1.084 / 1.201, pull_bank 1.164 / 1.297, bounce 1.280 / 1.355.
  - Stock is from the bench for 37 cells (every cell within 6%) and from the A/B session for the rest.
- Thinnest margins of the findings: p0 1.004 -> 1.556 (19912 vs 30977 A/B); q2079 1.006 -> 1.24; q2092 1.007 -> 1.056 (1437 vs 1517 bench); q2071 1.009 -> 1.237.
- The thinnest now are DRAM interleaved -> L1 width-sharded on 40 cores (q2074, q2082, q2094, q2137, q2173), at 1.044–1.058x. Next lever there: two movers on owners spread over several rows. owner_walk_lean measured q2168 1504 -> 1459 with it, inside the noise band, so it was not graduated.
- PERF FOCUS Qwen 2183 (bounce, untouched): 256059 ns (A/B before 255821; stock 347516). Other bounce cells: q2184 201507, q2179 142348, q2178 22655. All within noise of their earlier numbers.
- Correctness: golden 205/205 and unit 87/87 at every commit; exact equality (BENCH_OK) on every bench run.

### Helper bypasses
No kernel_lib helper applies to this op (whole pages moved as bytes, no compute phase), and no raw LLK is used. The rows below record where a TensorAccessor-level API was replaced by plain arithmetic or a firmware table, as feedback for the accessor's owners.

| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| `TensorAccessor::shard_pages()` | capability | No cheap walk of a shard the caller holds locally. The iterator rebuilds each page's NoC address from its tensor coordinates (~250 cycles to start, ~31 per page), though a local shard's slot is `base + slot * page_size`. Missing: a local-shard iterator that yields (page id, L1 offset) incrementally | 1244 (q2064 whole op, zones off) | 1137 | `kernels/g6_to_memory_config_common.hpp:158` (`owner_walk`) |
| `TensorAccessor::get_noc_addr` + `noc_address_backend::is_local` (own-bank scan) | capability | No "which L1 bank is mine" query for an interleaved accessor. The scan built a full 64-bit address per bank, with an offset load, to compare node bits | 1108 (scan + launch, 110 cores, walk stubbed) | 752 | `kernels/g6_to_memory_config_common.hpp:96` (`find_own_bank`) |

### Issues
- The tracy post-process failed intermittently (exit 70) or kept only 5–6 of 12 launches. Those cells were rerun; BENCH_OK held in every run.
- Two `if constexpr` branches over non-dependent CT args failed `-Werror=div-by-zero` in their discarded form. Each divisor got a non-zero fallback constant.
- The subagents' benches imported torch at module level, which the ttnn pre-commit hook forbids under `ttnn/ttnn`. They now load it with `importlib`.

### Experiments (committed, `perf_experiments/`)
`owner_walk_lean/`, `reshard_l1_route/`, `push_dram_balance/`, `pull_bank_balance/`: each holds an op copy, its bench and its results.

## Refinement 4 — Speed up the bf4b DRAM -> DRAM width-sharded cases and the decode-size conversions
- Date: 2026-12-01
- What was done: four levers, each a knob with one source of truth in the descriptor module and part of the cache key. Still one program per call. The Refinement 6 early return (no program when the target placement equals the input's) is untouched.
  - **Dynamic bounce split** (`BOUNCE_CLAIM_PAGES = 16`, `BOUNCE_CLAIM_DEPTH = 3`; staged, i.e. bf4b, bounces only). This is the next lever Refinement 3 named: its writers on far cores bound the call under a static split.
    - The page range is cut into 16-page units, two pages per DRAM bank.
    - Each reader holds a free ring slot, then claims the next unit from a shared counter: a NoC atomic increment-and-get on semaphore 0 of the centre core, returning the old value at `MEM_NOC_ATOMIC_RET_VAL_ADDR`.
    - The reader fills that one block with the existing `BounceFill` (staged coalesced read plus L1 reorder). The unit id goes to the writer through a new 16 B-page `cb_bounce_ids`, and the writer drains the unit with the existing `BounceDrain` run coalescing. A claim past the last unit ends both kernels.
    - Every launch re-initializes the semaphore to 0. A unit test runs every variant twice on the cached program to pin this.
    - Per-page (bf16 / bf8b) bounces keep the static split: within noise on DRAM width-sharded targets (bf16 220.5 → 222.9, bf8b 113.1 → 111.6 µs).
  - **Bank hint** (`BANK_HINT = True`). pull_bank / push_bank cores get their L1 bank id as RT arg 0. The host reads it once per device from the allocator's map: `ttnn.reports.get_buffer_pages` over a scratch L1 interleaved tensor of `nb` pages, which is allocated and released with no program run. One firmware-table load confirms the hint; on a mismatch the core falls back to the scan.
  - **Per-page NoC plan for pushes into L1 interleaved** (`PUSH_BANK_NOC_PLAN`, owners on ≥ `PUSH_BANK_PLAN_MIN_ROWS = 3` core rows). The Perf 1 `noc_choice` planner runs over (owner → bank core) transfers. Both RISCs walk the owner's pages and write those of their NoC, using the existing noc-mask words, now also read on the per-page owner walk.
  - **Fan-out run cap** (`NOC_PLAN_FANOUT_RUN_PAGES = 1`). Planned L1-shard → L1-shard pulls with more target owners than source owners cap runs at one page (new CT arg `run_cap_pages`, mirrored by `shard_runs(cap=)`), so the plan splits each source's egress evenly over both NoCs.
  - Parked, default off, measured: `RUN_ADDRESS_MAX_RUNS` gives host-computed run source addresses, skipping the sharded accessor. It trims the 2163 walk (walk-only 349 → 299 ns) but the call is egress-bound (2163 / 2073 / 2067 / 2070 within noise). `SHARDED_TO_BANK_PULL` makes bank cores pull from an L1-sharded source: 2162 1268 → 1984 ns, a loss. `FANOUT_PUSH_RATIO` makes source owners push a fan-out reshard: 2163 995 → 1201 ns with one mover, 1800 with two, a loss.
  - Fixed a pre-existing ablation bug. `#if defined(G6_ABLATE_READ) && PULL` read the template parameter as 0 in the preprocessor, so `G6_ABLATE_READ` stubbed no owner transfer and `G6_ABLATE_WRITE` stubbed both directions. It is now `if constexpr`. Perf 1's owner "walk only" numbers were taken with both defines, so they stand.
  - Reused: the bounce regime, `BounceFill` / `BounceDrain`, the staged read, `noc_choice` and its mask words, `owner_walk`, `find_own_bank`. Added: CT args 18–23 (`bounce_units`, counter NoC x/y, `cb_bounce_ids`, `run_address_at`, `run_cap_pages`; accessor args now from 24), `cb_bounce_ids`, one semaphore, `bank_core_map`, `bank_push_masks`, `run_address_args`. Plan fields added: `bounce_units`, `counter_core`, `run_address_at`, `run_cap_pages`.
- Device perf: Tracy device kernel ns on chip 3 (p150, 1350 MHz). "Before" uses all four levers off (`BANK_HINT=0, PUSH_BANK_NOC_PLAN=0, NOC_PLAN_FANOUT_RUN_PAGES=0, BOUNCE_CLAIM_PAGES=0`), which reproduces the pre-refinement plans, measured in the same session. Small cells are medians of 19–20 launches after the first; bounce cells are medians of 2–3.
  - Q2179 143.5 → 124.3 µs (1.08× its 115.2 µs roofline). Q2181 63.7 → 57.8 (54.4). Q2180 67.8 → 61.1 (57.6).
  - Q2177 3274 → 3221 ns (an earlier session gave 3267 → 3196). Q2163 993 → 951 ns. Q2162 1230 → 1064 ns.
  - Other bf4b bounce cells: 2183 259.5 → 217.4 µs, 2184 203.4 → 176.4, 2182 52.3 → 47.9, 2178 22.8 → 22.5 (noise).
  - Other gains: Panoptic 36 1816 → 1221 ns, P28 1079 → 807, P25 1281 → 1059, Q2065 1170 → 1057, Q2089 983 → 886, Q2067 990 → 933, Q2130 974 → 944.
  - Guard set (off vs on, ns), all within noise: q2074 1201/1209, q2121 896/889, q2158 301/305, q2071 2654/2616, push_bank (2064 input → DRAM) 1321/1293, p7 10047/10021, q2073 1021/1010, q2063 746/742, q2164 686/681, q2078 42646/42699, q2075 36630/36232, p34 19052/19110.
  - Q2078 stays below its DRAM roofline (42.7 vs 45.5 µs).
- Bottleneck now (2179 ablation, dynamic): reads alone 71.0 µs, writes alone 94.6 µs, every payload stubbed 27.3 µs (claim round trips plus CB handshakes), full 124.3 µs. The writes bind, at 1.08× the two-crossing roofline. Next: prefetch the next claim (issue unit k+1's atomic before reading unit k) to hide the ~1 µs claim round trips. Not done because the reader is not the binding half.
  - 2177 is DRAM-bound (1.31 MB in ~2.7 µs of reads, ~485 GB/s) on top of a ~270 ns launch floor.
  - 2163 / 2162 are bound by source-core egress per NoC (~40 B/ns per NoC, measured from per-core kernel spans).
- Accuracy achieved: bit-exact (`torch.equal`, gate `"exact"`): PCC = 1.0, relative RMS = 0, on every bf4b bounce cell, the decode cells (2162, 2163, 2177), the knob matrix (2184, 2178, bf16 interleaved, ragged DRAM height- / block-sharded × 10 variants, each launched twice) and the golden slice.
- Golden test progress: targeted slice `-k "BFLOAT4_B or l1_interleaved or l1_width_sharded or BFLOAT8_B"` 182 / 182. Unit directory 103 / 103. The `g6_to_memory_config` half of `g6_slice/test_g6_zero_program_forms.py` 10 / 10, run from a temporary copy: the file imports `ttnn.operations.g6_slice`, which is not in this tree, so it cannot be collected here as-is.
- Issues encountered:
  - On this board the device profiler records nothing for bounces into a DRAM-interleaved target: empty `profile_log_device.csv`, also with the pre-refinement kernels. Those paths keep the static split and were not timed.
  - Tracy occasionally wrote a truncated ops CSV; the bench retries.
- Tests added:
  - `test_g6_to_memory_config_decode_plans.py`: plan pins plus two-launch exactness for 2162, 2063, Panoptic 36, 2163, 2073, 2177, including the bank hints.
  - `test_g6_to_memory_config_bounce_write_runs.py`: `static_split` and `claims_small` (5-page claims, depth 2) variants; every variant now runs twice, which pins the counter reset.
  - `probes/bench_bounce.py`: any Qwen / Panoptic case, `G6_REPEAT` with a profiler flush per launch, and `push_bank` / `bf16_interleaved_2d` scenarios.
