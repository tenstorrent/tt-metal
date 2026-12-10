# Changelog: gen_to_memory_config

## Phase 0 — Core Implementation
- **Date**: 2026-11-27
- **What was done**: Initial implementation via incremental pipeline (planner → implementer → verifier). Owner-move design: `pull_shard`, `pull_bank`, `push_shard`, `push_bank` and `bounce` regimes. Each page is moved by a core that owns one side of it (one NoC transfer per page), or by `bounce` for DRAM→DRAM (two transfers, the minimum). One `generic_op` program per call, cached per placement pair, with the base addresses patched on a cache hit.
- **SUPPORTED at Phase 0**:
  - dtype = [bfloat16], layout = [TILE], rank = [2, 3, 4], alignment = [tile_aligned, h_non_aligned];
  - in_scheme / out_scheme = all four schemes; in_buffer / out_buffer = [dram, l1];
  - EXCLUSIONS = [{out_scheme: width_sharded, out_buffer: dram}].
- **Accuracy achieved**: bit-exact. PCC = 1.000000, max_abs_err = 0, rel_rms_err = 0, max ULP = 0, measured on 4 shapes (one per regime: Qwen 2058, 2105, 2071, Qwen 2077 shape) via `test_gen_to_memory_config_precision_baseline.py`. The 19 bf8b/bf4b cells are also bit-exact with the gate lifted in-process.
- **Golden suite at Phase 0**: 91 / 117 registry cells passing; 26 xfail_expected (bf8b, bf4b, DRAM width-sharded target); 0 supported_fail / xpass_drift / xfail_wrong_mode. Plus 88 / 88 regression tests, for 179 / 205 total (per `verifier_report.json`).
- **Device perf baseline**: PERF FOCUS Qwen 2183 (bf4b, gate lifted) runs in 307–318 µs. That beats stock's 348.36 µs but misses the lead's ≤ 276.48 µs; the target is Refinement 2. Qwen 2078 `pull_bank` runs in 53.5 µs (1.18× DRAM roofline). Full table in `verification_report.md`.
- **Issues encountered**: no drift. Verifier fixes:
  - DRY: one source for the per-kernel `movers_per_owner` / `mover_index` CT args;
  - removed the unreferenced compute-kernel stub;
  - corrected the stale bounce-CB maximum in `l1_ledger.md` (429696 B).
- **Tests added**: `test_gen_to_memory_config.py` (acceptance), `test_gen_to_memory_config_perf_knobs.py`, `test_gen_to_memory_config_precision_baseline.py`.

## Refinement 1 — Block formats and DRAM width-sharded targets
- **Date**: 2026-11-27
- **What was done**: Widened `SUPPORTED["dtype"]` to `[bfloat16, bfloat8_b, bfloat4_b]` and emptied `EXCLUSIONS` (the DRAM width-sharded target is gone), so `SUPPORTED == TARGET` on every axis. Zero kernel or descriptor changes: `page_size` from `buffer_aligned_page_size()` is the only dtype-dependent quantity and `cb_bounce_pages` already takes the input dtype as its data format. DRAM width-sharded targets run on the unchanged `bounce` regime through the target `TensorAccessor`. Reused: all five regimes, both kernels, the bounce CB and the BB-05 clamp. Added: nothing on the device side.
- **Accuracy achieved**: bit-exact (`torch.equal`; `helpers.TOLERANCES` is `"exact"` for every dtype). PCC = 1.0, relative RMS = 0, on Panoptic 11 bf8b (`push_shard`), Qwen 2178 bf4b (`bounce`, DRAM width-sharded on 8 banks), all 19 block-format golden cells and all 12 loose cases.
- **Golden test progress**: targeted slice 31 / 31 (12 bf8b + 7 bf4b `test_op` cells, 12 `test_op_loose` cases incl. the 7 formerly xfail). With EXCLUSIONS empty and SUPPORTED equal to TARGET, every cell is now a supported cell: expected 117 / 117 registry cells + 88 / 88 regression = 205 / 205 (the harness's full run is the confirmation of record).
- **BB-05**: every new cell is under the 1347776 B budget; max `l1_op_bytes` = 429696 B (Qwen 2183, `bounce_block_pages` 373). bf8b cells land on `push_shard` / `pull_bank`, bf4b cells on `bounce` with 110 movers (`probes/probe_016.py`).
- **Device perf**: Qwen 2183 (PERF FOCUS, bf4b `bounce`) 311.2 / 317.7 / 313.7 µs device kernel duration (median 313.7 µs) vs the Phase 0 band of 307–318 µs: no regression. Still 1.53× its 204.8 µs DRAM roofline, above the lead's 276.48 µs bound; the coalesced-write lever (`bounce_dram_shard`) is Refinement 2.
- **Issues encountered**: None. A previous run was interrupted after the code and test edits; this run re-verified them on device and closed the refinement out.
- **Tests added**: `test_gen_to_memory_config.py::test_block_format_case` (Panoptic 11 bf8b `push_shard`, Qwen 2178 bf4b `bounce`, regime and page size pinned); `test_refused_cells` re-targeted to float32 → `UnsupportedAxisValue` (no `ExcludedCell` remains); `test_gen_to_memory_config_precision_baseline.py` gains one bf8b and one bf4b exact case. Acceptance + precision baseline: 32 / 32.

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
- Tests added: `test_gen_to_memory_config_bounce_write_runs.py::test_bounce_knobs_exact` (25 cases). Probes: `probes/bench_bounce.py` (perf-only bench with knob and ablation switches), `probes/zones.py` and `probes/zone_map.py` (device-zone summaries and per-core maps).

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
- Tests added: `test_gen_to_memory_config_bounce_write_runs.py` gains `per_page_reads`, `staged_all` (stage every page size, 5-page ragged chunks) and `noc_swap` (checker) variants. Its plan checks now pin staging, effective depth, CB capacity and the NoC swap. Probes: `probes/bench_bounce.py` gains string knobs and the `banks0_3` / `banks4_7` / `bf16_ws` / `bf8b_ws` scenarios.

## Perf 1 — Beat stock on every production cell: owner walks, L1-shard pulls with a NoC plan, DRAM push/pull balance
- Date: 2026-11-28. Device kernel ns are bench medians of launches 2..12, one process per cell (`generated/meta/gen_to_memory_config/bench/bench_cases.py`, chip 1, p150b at 1350 MHz). `stock` is `ttnn.to_memory_config` timed the same way. Where only the A/B session's stock exists (`ab.json`), it is marked "A/B". SUPPORTED is unchanged.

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
| `TensorAccessor::shard_pages()` | capability | No cheap walk of a shard the caller holds locally. The iterator rebuilds each page's NoC address from its tensor coordinates (~250 cycles to start, ~31 per page), though a local shard's slot is `base + slot * page_size`. Missing: a local-shard iterator that yields (page id, L1 offset) incrementally | 1244 (q2064 whole op, zones off) | 1137 | `kernels/gen_to_memory_config_common.hpp:158` (`owner_walk`) |
| `TensorAccessor::get_noc_addr` + `noc_address_backend::is_local` (own-bank scan) | capability | No "which L1 bank is mine" query for an interleaved accessor. The scan built a full 64-bit address per bank, with an offset load, to compare node bits | 1108 (scan + launch, 110 cores, walk stubbed) | 752 | `kernels/gen_to_memory_config_common.hpp:96` (`find_own_bank`) |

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
- Golden test progress: targeted slice `-k "BFLOAT4_B or l1_interleaved or l1_width_sharded or BFLOAT8_B"` 182 / 182. Unit directory 103 / 103. The `gen_to_memory_config` half of `gen_slice/test_gen_zero_program_forms.py` 10 / 10, run from a temporary copy: the file imports `ttnn.operations.gen_slice`, which is not in this tree, so it cannot be collected here as-is.
- Issues encountered:
  - On this board the device profiler records nothing for bounces into a DRAM-interleaved target: empty `profile_log_device.csv`, also with the pre-refinement kernels. Those paths keep the static split and were not timed.
  - Tracy occasionally wrote a truncated ops CSV; the bench retries.
- Tests added:
  - `test_gen_to_memory_config_decode_plans.py`: plan pins plus two-launch exactness for 2162, 2063, Panoptic 36, 2163, 2073, 2177, including the bank hints.
  - `test_gen_to_memory_config_bounce_write_runs.py`: `static_split` and `claims_small` (5-page claims, depth 2) variants; every variant now runs twice, which pins the counter reset.
  - `probes/bench_bounce.py`: any Qwen / Panoptic case, `G6_REPEAT` with a profiler flush per launch, and `push_bank` / `bf16_interleaved_2d` scenarios.

## Perf 2 — Bounce writes through the other NoC's DRAM endpoint, valid face rows only for H < 32, host run addresses
- Date: 2026-12-02. Chip 3 of bh-qb-15 (p150b, 1350 MHz, 11x10 workers unless "12x10" is stated). Every ns is a bench median of launches 2..12, one process per cell (`generated/meta/gen_to_memory_config/bench/bench_cases.py`, `run_safe_pytest.sh --profile --no-py-zones`, `bench_median.py`). "stock" = `ttnn.to_memory_config` timed the same way (BENCH_SIDE=stock) or, marked (ab), the operator's A/B session `ab.json`. Only cells above 32 tiles were measured. SUPPORTED is unchanged.

### Measured breakdown (commit f42856a4c5d, before this pass)
- Stages: bounce (DRAM -> DRAM) = per core a reader (claim a 16-page unit by NoC atomic, staged coalesced DRAM read, L1 reorder, push) and a writer (one ~9 KB NoC1 write per unit, flush, pop); owner / bank walks = one mover per owner, walk + issue + one barrier. Stage zones are the existing opt-in `G6_*` zones (`STAGE_ZONES`); this pass added no stage, so no zone was added.
- Focus Qwen 2183 (bf4b [5120, 16384] DRAM interleaved -> DRAM WIDTH_SHARDED), cumulative peel via `ABLATE_DEFINES`:

  | variant | ns |
  |---|---|
  | full | 220704 |
  | reads stubbed (writes only) | 162967 |
  | writes stubbed (reads only) | 124363 |
  | reads + writes stubbed (claims, CB handshakes, L1 reorder) | 47485 |
  | reorder stubbed | 220662 (no change) |
  | reorder + writes stubbed | 125082 |
  Ranked: the writes bind (163 us alone = ~290 GB/s, roofline 204.8 us for the whole call). The claim/handshake floor (47.5 us) and the reorder are hidden.
- Decode cells (peel: transfers stubbed = walk only; + walk stubbed = floor): q2163 981 / 416 / 194; q2172 1010 / 385 / 112; q2164 671 / 196 / 83. Transfers are 55–70% of each call: whole 2 KB tiles moved for 1–16 valid rows.
- Other baselines: q2179 123516, q2162 1058, q2177 3178, q2073 1008, q2137 1175.
- Roofline gate: G2 (q2177, pull_bank, DRAM-bound at 1.05x of limit_us) got no idea.

### Portfolio and verdicts (4 parallel `perf-part-optimizer` subagents)
| idea | verdict | focus before -> after | notes |
|---|---|---|---|
| bounce_claim_prefetch (reader: next claim in flight, 2 units per atomic) | NULL | q2183 220.6 -> 221.2 (prefetch), 217.7 (claim2), 224.8 (both); q2179 122.3 -> 126.9 (both, REGRESSION) | The claim wait is off the critical path (ring of 3 hides it). Reorder removal not built: stubbing it measured 0. |
| bounce_write_path | WIN | q2183 220.0 -> 211.2, q2179 123.0 -> 119.0 | Menu: write each DRAM bank through the endpoint the other NoC's bank table names (graduated); + unit->bank rotation 208.3 on 2183 but flat on 2179 and 5–12% slower on 2181/2180 (narrow shards force small units); slot release by trid: flat; `BOUNCE_NOC_SWAP` patterns +13..27%; alternate NoC per unit: incorrect; the bank's third endpoint: incorrect (fake 140–177 us win, caught by poisoning the output). |
| valid_face_rows (H < 32: move only the tile bytes holding logical rows) | WIN | q2163 979 -> 714 | Menu on 2163 / 2172: two 64 B segments per tile 776 / 1344 (fan-in REGRESSION: issue-bound); segments + stateful path 805 / 1070; one span per tile 873 (2172); one span + stateful one-packet path 714 / 849 (graduated). |
| fanin_reshard (G5, 40 -> 8 and the 12x10 loss) | WIN on the old op, not graduated as built | q2172 12x10 1167 -> 953, 11x10 1019 -> 963 (halves + host run addresses) | Root cause of the 12x10 loss: the greedy `noc_choice` plan changes with the wider row (target (0,0) gets 4 of 5 runs on NoC1, one NoC1 run wraps across row 0); the BRISC/NoC1 movers finish last (1454–1575 vs 1102–1375 cycles). On top of valid_face_rows the run halves REGRESS (2172 842 -> 1032, 2073 881 -> 1031), and valid_face_rows alone already removes the 12x10 loss (2172 831, 2073 871 vs stock 1050 / 1053). Host run addresses alone win and graduated. Plan search: flat; fan-in push 1907; single-RISC dual NoC 992: losses. |

### Graduated (one commit each; golden 205/205 and unit 103/103 at every commit)
1. `463ed3f924f` **Bounce writes through the other NoC's DRAM endpoint.** `drain_pages` writes `dst.get_noc_addr(page, 0, 1 - noc_index)`: same bank memory, the endpoint the readers use; the coordinates are translated, so the writer's NoC reaches it. Domain: every bounce drain (bounce targets are always DRAM), no carve-out, old addressing deleted. q2183 220704 -> 210753, q2179 123516 -> 118078. Not covered: the target-storage-order walk (`BOUNCE_TARGET_ORDER`, off by default) still uses the shard iterator's address.
2. `0ad06615c76` **Valid face rows only when shape[-2] < 32.** `valid_segments()` (host) computes one 64 B-aligned span per tile from the first to the last byte holding logical rows (exponent section included for bf8b/bf4b); `move_valid` (kernel) moves it through `noc_async_{read,write}_one_packet_set_state` / `_with_state`, coordinate and length set once per run. CT args 24..33 added (accessor args from 34); `shape[-2]` joins the cache key. Domain: pull_shard, push_shard, pull_bank, push_bank, all dtypes. Falls back to whole pages where the span is the whole page (bf16 H = 31: q2092, q2094, q2097, q2098 build the same program as before). Bounce untouched (no production bounce cell has H < 32).
   - Semantics: the target's pad rows are no longer copied from the source; they keep whatever the target memory held. The golden suite and every unit test compare `to_torch` values, which drop padding (checked by the subagent). A downstream consumer that reads pad rows (a reduction along a padded H) would see stale data. Knob `VALID_FACE_ROWS = False` restores whole pages.
3. `ae23b31b1ef` **Host run addresses for planned L1-shard pulls** (`RUN_ADDRESS_MAX_RUNS` 0 -> 32, existing Refinement 4 path). With the transfers shrunk, the walk's sharded-accessor math is on the critical path. Domain: every planned L1-shard -> L1-shard pull with at most 32 runs per owner (the existing feasibility cap: two RT words per run). 11x10: q2172 842 -> 794, q2073 881 -> 810, q2081 847 -> 777, q2163 721 -> 686, q2130 717 -> 690, q2067 748 -> 727, q2070 773 -> 768 (flat). 12x10: q2172 831 -> 784, q2073 871 -> 821.

### Operator groups (before = this session at f42856a4c5d, or (ab) / (sub) = the A/B session or the subagent's same-form baseline; after = final tree; stock)
- operator group 1: q2163 981 -> 686, stock 2981; q2162 1058 -> 776, stock 1381; q2130 983 (sub) -> 690, stock 2976 (ab); q2128 1053 (sub) -> 801, stock 1290 (ab)
- operator group 2: q2177 3178 -> 3165, stock 4561; q2174 2839 (ab) -> 2819, stock 3736 (ab); q2176 1237 (ab) -> 1247, stock 1843 (ab). Untouched (DRAM-bound).
- operator group 3: q2183 220704 -> 210753, stock 347774; q2179 123516 -> 118078, stock 182827; q2181 58379 (ab) -> 56472, stock 86314 (ab); q2180 61171 (ab) -> 58993, stock 92107 (ab); also q2184 175040 (ab) -> 168597, q2182 47239 (ab) -> 46739, q2178 21616 (ab) -> 20822
- operator group 4: q2164 671 -> 624, stock 738; q2131 667 (sub) -> 631, stock 734 (ab); q2137 1175 -> 799, stock 1253 (ab); q2082 1199 (ab) -> 787; q2074 1204 (ab) -> 856; q2173 1180 (ab) -> 796; q2168 1193 (ab) -> 789; q2094 (H = 31, unchanged program) 1190 (ab) -> 1192, stock 1257
- operator group 5: q2172 1010 -> 783, stock 1057; q2073 1008 -> 807, stock 1053; q2081 1032 (ab) -> 781, stock 1044 (ab); q2136 1004 (ab) -> 798, stock 1042 (ab). 12x10: q2172 1167 (sub) -> 784, stock 1050 (sub); q2073 1135 (sub) -> 821, stock 1053.
- operator candidate 1 (G1/G4 valid face rows): graduated (`0ad06615c76`), as one span per tile with the stateful one-packet path; two segments per tile regress fan-in.
- operator candidate 2 (G3 claim prefetch, then the writer half): prefetch not graduated - NULL (221.2 vs 220.6 us; with claim-by-2 a 3.8% regression on 2179); the writer half graduated (`463ed3f924f`, other NoC's DRAM endpoint).
- operator candidate 3 (G5 on 12x10): cause measured (greedy NoC plan changes with grid width, NoC1 movers finish last); the loss is gone via candidate 1 plus host run addresses (`ae23b31b1ef`); the fan-in run halves not graduated - regression on top of candidate 1.
- Focus vs bound: q2183 210.8 us = 1.03x the lead's 204.8 us roofline.

### Guard set / no-regression (final tree)
- New / stock ratios (stock from this bench where marked *, else ab): q2098 1251 / 1316* (1.052), q2094 1192 / 1257* (1.055), q2092 1184 / 1268* (1.071), q2097 667 / 741* (1.11), q2131 1.163, q2164 1.17, q2075 36462 (1.28), q2073 1.30, q2136 1.31, q2078 42878 (1.31), q2174 1.33, q2172 1.33, q2081 1.34, q2058 853 (1.39), q2069 915 (1.44), q2177 1.45, q2132 908 (1.45), q2176 1.48, q2074 1.49, q2184 1.53, q2181 1.53, q2180 1.56, q2137 1.57, q2173 1.58, q2065 804 (1.59), q2082 1.61, q2168 1.61, q2128 1.61, p7 9996 (1.67), q2171 2400 (1.72), q2062 764 (1.92), q2061 721 (2.02), q2178 3.94, q2182 4.57. Every guard-set case of the findings (the 20 under 1.10x) was re-measured; none is slower than stock. The four cells now under 1.10x are the H = 31 cells, whose program this pass did not change (q2098 1250 vs 1219 (ab) is session variance on an identical program).
- Not re-measured this pass: the other ~65 production cells. Their regimes are covered by the cells above (pull_shard, push_shard, pull_bank, push_bank, bounce), and every change is either identical code for them or measured faster on its regime.
- Correctness: golden 205/205 and unit 103/103 after each commit; BENCH_OK (exact) on every bench run. The early-return forms (Refinement 6) are untouched.

### Helper bypasses
No kernel_lib helper applies (whole pages moved as bytes, no compute phase) and no raw LLK is used. The `noc_async_*_one_packet_set_state` / `_with_state` calls are the dataflow API. One row records where a TensorAccessor call is replaced by host data, as feedback to the accessor's owners:

| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| `TensorAccessor::get_noc_addr` (sharded remote, per run) | capability | No incremental address for consecutive runs over a sharded remote: each run recomputes page -> (shard, bank, offset) and the bank's NoC xy from scratch, though run i + 1 is usually run i's shard offset plus a constant. Missing: a run/shard-row stepping iterator (or `get_noc_addr` with a cached shard cursor) | 842 (q2172 whole op) | 794 | `kernels/gen_to_memory_config_common.hpp` (`owner_walk`, `run_address_at` branch) |

### Issues
- Poisoned-output finding (bounce_write_path): the allocator gives each variant's output the address of the previous one, so a variant whose writes never land can pass the reference check. The third-endpoint "win" was caught only by filling the output before the call. Benches that compare variants in one process must poison outputs.
- Pre-existing, non-default config: with 5-page claims and depth 2 (`claims_small` of `test_gen_to_memory_config_bounce_write_runs.py`) and a poisoned output, the unmodified op was sometimes not bit-exact on q2183 and once on q2180. Defaults (16-page claims, depth 3) passed every poisoned run; the unit test, which does not poison, passes. Not investigated in this pass.
- Tracy capture failed (exit 70 / 3) on roughly a third of the processes; they were rerun. Some ops CSVs label the op's rows `TypecastDeviceOperation` or leave the op code empty; the 12 rows are the bench's 12 launches.

### Experiments (committed, `perf_experiments/`)
`bounce_claim_prefetch/` (null), `bounce_write_path/` (bench with output poisoning, `test_bw_exact.py`), `valid_face_rows/` (op copy, pad probe `BENCH_PAD=1`, `test_vfr_synthetic.py`: bf16/bf8b/bf4b x H 1/5/16/20/31 x 4 regimes), `fanin_reshard/` (12x10 hook `BENCH_GRID`, per-core span and plan tools).

## Refinement 5 — Beat stock on the three INTERLEAVED L1 -> WIDTH_SHARDED L1 decode cases (Q2064, Q2127, Q2161)
- Date: 2026-12-02
- What was done: Ablation first: an empty owner kernel takes 87 ns, the address walk with reads stubbed 385 ns, the full call 970 ns, and h = 1 costs the same as h = 16. So the 12-20 ns gap to stock was not setup: the pull was bound per transaction, with 17 serial one-packet reads on one RISC per owner, each address going through the interleaved accessor (a divide by 110 L1 banks). Two levers, both limited to a pull_shard from an L1 interleaved source:
  (1) `PULL_L1_BANK_MOVERS = 2`: each owner's pages are split between NCRISC/NoC0 and BRISC/NoC1, reusing the existing two-mover pull config and owner_share_args. Measured with the accessor walk: 976/1004/1009 -> 891/766/685 ns. The same change on DRAM-interleaved sources was mixed, up to +68 % (Q2092 1186 -> 1950, Q2099 1253 -> 2109) because NoC1 DRAM reads are slow, so DRAM sources keep one mover.
  (2) `PULL_L1_BANK_ADDRESSES`: per page of the mover's walk, the host passes the bank core's NoC xy and the byte offset as RT args (reusing run_address_args, at most RUN_ADDRESS_MAX_RUNS pages per mover). The page walk of g6::owner_walk now reads them when run_address_at != 0, and ASSERTs them against the accessor under --dev. Measured: one mover 970 -> 925 ns; on top of two movers 1-2 %.
  Tried and dropped: a push by every L1 bank core (push_bank into the sharded target) took 1728 / 1391 / 1158 ns, because of the full-grid launch and the sharded accessor's address math.
  Measurement tools: perf_experiments/decode_pull_interleaved/ (the knob-settable A/B harness wrapper, a summarizer, run.sh).
- Accuracy achieved: bit-exact (the golden "exact" check) on [1,1,16,4352], [1,1,8,4352] and [1,1,1,4352], L1 interleaved -> width-sharded 8c 32x544
- Golden test progress: slice -k l1_interleaved 86/86 passed, plus the DRAM-interleaved 31x4352 representative. Unit dir 103/103. The to_memory_config half of the gen_slice zero-program test passes, 10/10, run from a temporary copy: ttnn.operations.gen_slice is not in this checkout, so the file itself cannot be collected here.
- Perf (device ns medians, 3 sessions x 61 launches, alternating side order): Q2064 stock ~958 -> ours 883-887 (0.92-0.93x), Q2127 ~958 -> 753 (0.785x), Q2161 ~958 -> 668-670 (0.698x). Full A/B with 21 launches: all 105 cases faster than stock, none more than 3 % slower than ab_final.json.
- Issues encountered: tests/ttnn/unit_tests/operations/gen_slice/test_gen_zero_program_forms.py does not import in this checkout (no ttnn.operations.gen_slice). This is a checkout issue that predates this refinement.
- Tests added: none. The existing golden cells cover the new path, and the --dev run exercises the address ASSERT.

## Refinement 6 — Accept uint32 (and every dtype the models pass)
- Date: 2026-12-02
- What was done: SUPPORTED["dtype"] widened with ttnn.uint32 and ttnn.int32; `_FACE_FORMAT` gains their face layout (64 B rows, no exponent section) so the shape[-2] < 32 valid-face-row path covers them. Reused: every regime, kernel, CB and the equal-placement early return unchanged. Added: two dtype entries + one test file. The only refused model form — Qwen uint32 TILE [1,1,32,128] DRAM interleaved -> DRAM interleaved (5 calls/run) — is a zero-program form in native (returns the input); ours returns the input with no program too (tie). Zero-program forms: uint32 [1,1,32,128] DRAM interleaved -> identical config. float32 kept refused (acceptance test pins it; no model passes it).
- Accuracy achieved: exact (torch.equal vs input and vs native ttnn.to_memory_config) for uint32 and int32 on 9 cases spanning pull_shard (H=1, H=16, L1-interleaved source), pull_bank (H=77), push_shard (uneven, H=6), bounce (DRAM width sharded, DRAM interleaved) and push_bank.
- Golden test progress: golden TARGET dtypes are bf16/bfp8/bfp4 only, so no new cells; bfp slice 26/26 re-run green, rest untouched code.
- Issues encountered: None. No int-dtype model form launches a program, so there was nothing new to A/B on device; bf16/bfp code paths are byte-identical.
- Tests added: tests/ttnn/unit_tests/operations/gen_to_memory_config/test_gen_to_memory_config_int_dtypes.py (19 cases: zero-program uint32 Qwen form + 9 regimes x {uint32, int32} vs native).

## ttnn call signature and native fallback (2026-12-03)
- **Date**: 2026-12-03
- **What was done**: `gen_to_memory_config` now takes every call form ttnn.to_memory_config takes (same positional and keyword arguments). The generated entry point is kept as `_gen_to_memory_config_strict`; the public `gen_to_memory_config` wraps it.
  - A call the op cannot take (refused before any program is built: dtype, layout, rank, placement or an argument this op does not have) runs ttnn's own `to_memory_config` and returns what ttnn returns, so the op never takes fewer calls than ttnn. `FALLBACK_CALLS` counts them; `NATIVE_FALLBACK = False` gives back the strict contract (a refusal raises). The golden suites and the unit tests of this op set it to False (conftest fixture `_strict_no_native_fallback`).
  - The signature helpers are named `_sig_refuse` / `_sig_same_placement`, so they cannot shadow an op's own `_refuse`.
- **Tests**: golden and unit suites unchanged in what they check (strict contract); ttnn's own unit tests run against the op through a shim: see the group 6 notes.

## Refinement 7 — gen_to_memory_config answers every ttnn.to_memory_config call itself (no native fallback)
- Date: 2026-12-03
- What was done:
  - Native fallback removed: `NATIVE_FALLBACK`, `FALLBACK_CALLS`, `_prefer_native` and the `ttnn.to_memory_config` call are gone. The public `gen_to_memory_config(input_tensor, memory_config, dtype=None, output_tensor=None)` is the op (ttnn's signature); the conftest fixtures that switched the fallback off (unit dir and golden suite) are dropped.
  - New **general path**, one program per call, for every supported call outside the tile-grid regimes' domain: a flat range of items (logical row × output page × piece) split evenly over the grid. The reader reads each source page (or the page segments an output page overlaps) through the source TensorAccessor into `cb_general_read`, 8 pages per barrier and CB handshake; the writer writes each output page (or piece) through the target TensorAccessor, 8 per flush. Both sides are addressed by page id over their own padded row grid (logical row coordinates map through each side's padded dims), so interleaved, legacy 2D shards in either orientation and ND shards (both sides) work at any rank (1-8), in ROW_MAJOR (row pages, or shard-width row segments; sharded ROW_MAJOR pads W to the shard width, as ttnn's spec does) and in TILE. ROW_MAJOR pages of different widths are gathered per segment; a segment whose source and slot addresses are not congruent mod 64 B is read aligned into `cb_general_scratch` and copied into place. A ROW_MAJOR page larger than an L1 slot (ttnn's 256 KiB-page large-row tests) moves in 64 B-multiple pieces. The CB budget is 64 KiB per core, so the path also runs beside large resident L1 tensors.
  - **dtype conversion** (TILE, between bf16 / f32 / bf8b / bf4b): a compute kernel built on the kernel_lib `copy` chain (`cb_general_read` in the input format → `cb_general_write` in the target format). It uses 16-bit source registers and no fp32 DEST (`GENERAL_CONVERT_FP32_DEST = False`), because ttnn truncates fp32 → bf16: an fp32 DEST with UnpackToDestFp32 rounds to nearest even and was one ulp off on about half the values. With the knob at False the output is bit-exact with ttnn for all four conversions.
  - **output_tensor**: written in place and returned, through the tile-grid regimes when the call is in their domain, else through the general path. As in ttnn, a target placement equal to the input's still launches a program when output_tensor is given. A memory_config that differs from output_tensor's raises RuntimeError (ttnn's TT_FATAL).
  - Zero-program forms unchanged: without output_tensor, a memory_config equal to the input's returns the input itself, whatever dtype is passed (measured: ttnn does the same).
  - Contract: SUPPORTED widened to every dtype (+ float32, uint16, uint8, fp8_e4m3), both layouts, ranks 1-8, scheme `nd_sharded`; `validate()` / `plan_of()` remain the gate and plan of the tile-grid regimes; calls outside their domain go to the general path. EXCLUSIONS empty. Refused now only: integer ↔ float or ROW_MAJOR dtype conversions, which no ttnn test makes.
  - Reused: the tile-grid regimes, their plans, kernels and program cache are untouched for the production cases (identical program hash), as are `core_rects`, `patch_addresses` and the descriptor cache. Added: 3 general kernels (reader, writer, compute) plus a shared header; `build_general_plan` / `create_general_program_descriptor`; the routing in the public entry point.
- Accuracy achieved: bit-exact (torch.equal vs ttnn.to_memory_config, plus equal shape, padded shape, dtype, layout and memory config) on all 59 call forms of test_gen_to_memory_config_ttnn_calls.py, all 7 output_tensor forms and all 16 dtype-conversion cases (bf8b included).
- ttnn's own tests through the shim (G6_SHIM=1, G6_SHIM_NOFB=1, to_memory_config only, the 2168 test ids of r19): 2168/2168 passed. 3426 calls were answered by gen_to_memory_config (the same 3426 as r19), with 0 refused (r19: 2377 refused). Results are in generated/nofb/v_*.jsonl.
- Golden test progress: 9 cells added (ttnn call forms: ROW_MAJOR uneven / 25-element width shards, COL_MAJOR block target and input, float32 TILE and ROW_MAJOR, rank 5, ND column-major TILE target, ND ROW_MAJOR input); TARGET widened accordingly. The helpers now build and check ND shards and take the input layout. Slice run: 18/18 (the 9 new cells and production representatives, including the perf-focus Qwen 2183).
- A/B against stock (ab_harness.py from campaign/group6/ab/to_memory_config_r7, one tracy session on this chip, 12 launches per side): all 105 production scenarios are faster than stock, none ties or loses. Speedup median 1.48×, min 1.05× (the previous final had 3 cases at or below stock on chip 3; here every case is faster). Production cases run the same programs as before: new/previous-final median 1.000. Q2136 816 → 844 ns and Q2159 819 → 844 ns (+3.4 %, +3.0 %) are at the session/chip noise edge, on an unchanged program, and still 1.24× / 1.10× faster than stock. Flagged perf case Q2183: 210.9 µs vs stock 349.0 µs (previously 211.1 µs).
- Issues encountered: (1) fp32 → bf16 rounding (see above). (2) The 256 KiB ROW_MAJOR pages of ttnn's large-row test overflowed a page-sized slot (CB clash); fixed by pieces plus a 64 KiB budget. (3) fp8_e4m3 has no to_torch on a single device; its test compares specs and a typecast read-back. (4) When both outputs are large L1 tensors, ttnn's own program can clash with L1 held by our output, so the replay test frees ours before calling ttnn.
- Tests added: tests/ttnn/unit_tests/operations/gen_to_memory_config/test_gen_to_memory_config_ttnn_calls.py (59 call forms + fp8 + 7 output_tensor + 16 dtype conversions + equal-placement-with-dtype + program-cache hit). test_gen_to_memory_config.py: the refusal tests for float32, ROW_MAJOR, COL_MAJOR and rank 5 now compare with ttnn; the host tensor, a non-tile shard and a too-small grid still raise.

## Refinement 8 — ttnn.to_memory_config with a dtype conversion from an integer dtype
- Date: 2026-12-10
- What was done:
  - **Black-box survey of stock** (public API, graph capture for the op name): `ttnn.to_memory_config(dtype=...)` answers every ordered TILE pair of bfloat16, bfloat8_b, bfloat4_b, float32, uint32, int32, uint16, uint8 (56 pairs), and every one of them with its copy program (`CopyDeviceOperation`): **a plain format change, no pair is a typecast**. Integer <-> float pairs therefore reinterpret through the unpacker / packer instead of converting numerically (e.g. int32 -> bfloat16 of small integers gives 0 / -inf, uint16 -> bfloat16 gives denormals, bfloat16 -> uint32 gives bit patterns). Every ROW_MAJOR conversion is refused by stock (TT_FATAL: copy needs TILE; bf8b / bf4b need TILE), and fp8_e4m3 exists only in ROW_MAJOR, so it has no conversion.
  - **Widened the gate**: `_CONVERTIBLE` now holds the 8 TILE dtypes (was the 4 floats). The existing general-path conversion (unpack input format -> pack target format, 16-bit DEST, `GENERAL_CONVERT_FP32_DEST = False`) reproduces stock's bits for all 56 pairs unchanged; ROW_MAJOR conversions stay refused as stock refuses them.
  - **Fix (pre-existing, Refinement 7)**: a repeated conversion call (program-cache hit) raised IndexError: `patch_addresses` wrote common RT args 0/1 of the compute kernel, which has none. It now skips kernels without address args (`test_conversion_program_cache_hit`).
  - **Perf (the rule "never slower than stock where stock launches a program")**. Measured all 56 pairs x 3 placements at [1024, 1024] (perf_experiments/dtype_pairs/). Before: every pair whose output page is wider than its input's lost (bf16 -> f32 DRAM -> L1 1.19x, u16 -> f32 1.24x), L1 -> DRAM lost on all 56 (up to 1.45x), a DRAM -> height-sharded target up to 3.5x — the float pairs of these were already slower in Refinement 7. Ablations (compute stubbed / reads stubbed / writes stubbed): the losing cases were write-bound (remote NoC writes into L1 banks / 32 shard cores from all 110 cores), then (sharded target) read-latency-bound per 2-page block. Levers:
    1. *Target-local walk* (`GENERAL_BANK_LOCAL_SIDES = ("target",)`): a core's items are runs `first + k x run_stride` (RT args first, count, run length, run stride; `g6g::RunCursor`). Into L1 interleaved each bank core walks its own bank's pages (runs of 1, bank count apart); into a legacy 2D L1 shard (ROW_MAJOR orientation, TILE) each owner walks its own shard's rectangle. Every write is core-local. DRAM -> L1: 0.39-0.98x stock (was up to 1.24x); DRAM -> HS 0.83-0.99x (was up to 3.5x). "source" (core-local reads from an L1 interleaved source) is implemented but not in the default: it made L1 -> DRAM 2-12 % slower than the contiguous split.
    2. *Walk-sized reader blocks*: `GENERAL_CONVERT_BLOCK_PAGES` (8) cap, `ceil(longest walk / GENERAL_CONVERT_BLOCKS_PER_WALK (4))` from a DRAM source, `GENERAL_CONVERT_L1_SOURCE_BLOCK_PAGES = 1` from an L1 source, `GENERAL_CONVERT_CB_BLOCKS = 4` in flight within the 64 KiB budget. 10-page walks: 2-page blocks beat 8 by 3-15 %; 32-page walks: 8 beat 2 by 19-47 %; L1 -> DRAM: 1 page beats 8 by 3-30 %.
    3. Parked at trivial defaults (live knobs, measured): `GENERAL_CONVERT_WRITE_PAGES = None` (a 1-page writer: neutral to 20 % slower on sharded targets), `GENERAL_LOCAL_READS_WRITER_NOC0 = False` (writer on NoC0 with local reads: DRAM writes 1.3-1.9x slower). Tried and reverted (broken): a blocked compute chain (`block_size` + PerBlockSize) corrupted every tile after the first in a DEST window when one side is 32-bit with a 16-bit DEST; it was perf-neutral anyway, the compute stays per tile.
  - Pure moves (no dtype) keep their blocks and work split byte-for-byte in behaviour; the general kernels gained one CT arg (write_block_pages) and the run RT args. Tile-grid regimes untouched.
  - Which pairs stock answers by a typecast and which by a format change: all 56 by a plain format change (copy program), none by a typecast; this op does the same.
- Accuracy achieved: bit-exact vs ttnn.to_memory_config (dtype, layout, shape, padded shape, memory config, raw value bits) on all 56 pairs ([32, 64] DRAM -> L1, the grid's sample) and on int -> float / float -> int across rank 1 / 3 (unaligned H) / 4 / 5, DRAM / L1, height / width / block / ND shards, and multi-block walks ([512, 1024], 512x128 HS).
- Golden test progress: slice (float32 / ROW_MAJOR / nd_sharded / l1_interleaved / Q2183) 101/101; the golden suite never passes dtype=, so it has no conversion cells. Unit dir 363/363.
- Perf, final ([1024, 1024], 3 launches each, device kernel ns, one session): DRAM -> L1 56/56 faster (0.39-0.98x); DRAM -> HS (32 cores) 56/56 faster (0.83-0.99x); L1 -> DRAM 0.92-1.08x, at parity: DRAM-write-bound (writer is the long pole), re-measured worst cases with 6 launches 0.99-1.06x and in the knob session all within +-2 % of stock; CB depth 2/3/4/8 and a 1-page writer do not move it. Finding: L1 -> DRAM conversions sit at the DRAM write roofline with stock; the remaining lever would be splitting the DRAM writes over both RISCs / NoCs as the tile-grid `push` regimes do (NoC0 alone is 1.3-1.9x slower, so it needs a per-bank NoC plan) — not done here.
- Issues encountered: the blocked-compute corruption above; the Tracy wrapper's `-k` breaks on parentheses (the perf tests take GRID_PAIRS / GRID_PLACEMENTS env filters instead); perf tests run from a temporary copy under tests/ (importing from ttnn/ttnn/... double-registers ttnn ops).
- Tests added: tests/ttnn/unit_tests/operations/gen_to_memory_config/test_gen_to_memory_config_dtype_pairs.py (56 pairs DRAM -> L1, int -> float x 9 placements, float -> int x 7 placements, ROW_MAJOR refusal as stock, program-cache hit; 120 of its cases fail before the change, all pass after). perf_experiments/dtype_pairs/ (grid A/B, knob sweeps, summarizer).
