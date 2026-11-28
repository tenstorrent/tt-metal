# Changelog: all_gather_rms_norm

## Phase 0 — Core Implementation
- **Date**: 2026-11-23
- **What was done**: Initial implementation via incremental pipeline (planner → implementer → verifier). SF-GN scheme (stats-first, gather-normalized), one `ttnn.generic_op` / `MeshProgramDescriptor` per call; details below ("Phase 0 (ttnn-implementer)").
- **SUPPORTED at Phase 0**: dtype=[float32, bfloat16, bfloat8_b], fp32_dest_acc_en=[True], layout=[TILE], alignment=[tile_aligned, w_non_aligned, h_non_aligned], rank=[2, 3, 4], gamma_mode=[gamma, no_gamma], gamma_dtype=[float32, bfloat16, "none"], gamma_layout=[TILE, ROW_MAJOR, "none"], norm_type=[rms_norm, layer_norm], beta_mode=[beta, no_beta], memory_layout=[INTERLEAVED], cluster_axis=[0, 1], topology=[Linear, Ring], num_links=[1, 2]; EXCLUSIONS={float32 + fp32_dest_acc_en=False; bfloat8_b + w_non_aligned}
- **Accuracy achieved** (verifier, `test_all_gather_rms_norm_precision_baseline.py`, 10 cases / 7 shapes, 1×4 ring, 2 links): bf16 RMS PCC ≥ 0.999997, max_abs ≤ 0.088, rel_rms ≤ 0.0040; fp32 RMS PCC 1.000000, rel_rms 0.0017; bfloat8_b RMS PCC 0.999953, rel_rms 0.0097; bf16 LN PCC ≥ 0.999998, rel_rms ≤ 0.0019; fp32 LN rel_rms 0.0014.
- **Golden suite at Phase 0**: gate tier (1720 cells): 1080 supported_pass, 480 xfail_expected, 0 supported_fail / 0 xpass_drift / 0 xfail_wrong_mode after the verifier fixes (before: 404 supported_fail, 3 xfail_wrong_mode). `agent_logs/verifier_report_summary.json`.
- **Perf at Phase 0** (eval harness, 5 experiments, fastest / slowest chip): focus 640×384 RMS 35.56 / 35.94 µs (roofline 7.6, target 10.1); LN 640×32 + γ + β 29.60 / 29.88 µs (roofline 0.6, target 0.8). Not dispatch-bound.
- **Issues encountered**: see "Verifier (Phase 0 hardening)" below — persistent L1 stats-table leak (404 golden failures), the stats-table cap ignored by the split, non-fp32 RMS partial sums (prompt MUST), the base op's bf8b × h_non_aligned exclusion lifted.
- **Tests added**: test_all_gather_rms_norm.py (planner), test_all_gather_rms_norm_debug.py (implementer), test_all_gather_rms_norm_precision_baseline.py (verifier)

## Verifier (Phase 0 hardening)
- **Persistent L1 stats table leaked, then collided with the CB region** (fixed). `stats_table()` cached a mesh L1 tensor *per table size* and never freed it. L1 allocates top-down, so every new shape pushed a new table lower (probe: 1570624 → 1529664 → …) until programs failed with "Statically allocated circular buffers ... clash with L1 buffers" (49 cells). The golden conftest deallocates the device tensors a failed call's frames hold, which freed the cached table under the cache and failed every later call with "Tensor is not allocated" (321 cells). The 27 remaining cells are the next item. **Fix:** the table is now `cb_stats_table` (CB 25), a program-scoped CB on the full core range. Identical CB lists give it the same L1 address on every core of every chip, and peers write into it only after the ready fence, i.e. while the receiving program is live. No persistent L1 is left besides the global semaphores. The cached DRAM staging buffer is re-created if it is no longer allocated. Gate tier: 404 supported_fail → 0.
- **Stats-table cap not honoured by `select_split`** (fixed): LN at R = 64 picked k = 3, a 288 KiB table over `STATS_TABLE_CAP` (27 cells: 2048×1280, 2048×384, 4×1×512×512, LN). `stats_k_cap(R, G, nstats)` now clamps k; the RuntimeError remains only if k = 1 does not fit.
- **RMS partial sums were truncated to tf32 when summed** (fixed; prompt rule "per-row partial sums MUST stay fp32 on the wire and when summed"): the local collapse (`cb_sumsq`) and the cross-chip combine (`cb_gathered`) went through the FPU / AccumulateViaAdd path, which reads Float32 CBs through srcA as tf32. Under fp32 DEST both CBs are now UnpackToDestFp32-tagged and reduced with `ReduceFp32Mode::Accurate` (SFPU), the same pattern LN's S1 uses. Perf null within noise (35.542 → 35.557 µs, noise 0.050).
- **EXCLUSIONS re-measured**: `{bfloat8_b, h_non_aligned}` lifted (19/19 gate cells pass: H padding is never element-masked); `{bfloat8_b, w_non_aligned}` kept (19/19 severity=bug with it lifted).
- Docs: stale reader header comment (word-copy mean broadcast / column scatter, both gone) rewritten; `l1_ledger.md` and `op_design.md` updated for `cb_stats_table`.

## Phase 0 (ttnn-implementer)

**Built:** the SF-GN scheme of `op_design.md` end to end, one `ttnn.generic_op` (one `MeshProgramDescriptor`) per
call.

- Workers = grid − 2L port cores, row-groups × k W members (`select_split`, fused cost model), **common runtime args
  only** (identity from the logical position + the port list). Local stats → 128 B fp32 records into both link-0 hub
  tables → stats round over the fabric (relay, one fused increment per slot) → hub multicast "stats ready" →
  per-worker combine of the P = G·k partitions → normalize into the resident `cb_out_block` → own write.
- Ports pull the own normalized slice from worker L1 and send it into the peers' **final output pages** (bank-
  contiguous runs, up to 4 runs per scatter packet, relay with arrival counters, balanced ring far slot), ready fence
  per call, counters re-armed every call (trace-safe, determinism test passes).
- R_U (W_local % 32 ≠ 0): slot-contiguous DRAM staging + element-shifted assembly by the workers.
- LayerNorm: one stats round with shifted sums (m, T = Σ(x−K)², K = tf32(m)); exact combine in fp32 SFPU;
  centering as (x − K) − (mean − K).
- Gamma / beta: TILE `(1,1,1,W)` or ROW_MAJOR sticks `(1,1,ceil(W/32),32)`, this chip's global columns.

**Acceptance:** `tests/ttnn/unit_tests/operations/all_gather_rms_norm/test_all_gather_rms_norm.py` 15/15 (production
mode); debug matrix `test_all_gather_rms_norm_debug.py` 8/8. `--dev` (watcher): the cases that got a device passed;
on this box the device bring-up under `--dev` repeatedly stalls on "waiting for active ethernet core" (fixture
errors, environment, not the op).

**SUPPORTED (Phase 0):** dtype {fp32, bf16, bfp8_b}; fp32_dest_acc_en {True}; TILE; alignment all three; rank 2–4;
gamma / beta all formats; norm_type both; memory_layout {INTERLEAVED} (DRAM input, DRAM-interleaved output);
cluster_axis {0, 1}; topology {Linear, Ring}; num_links {1, 2}.

**Not landed from the from-base list (one generality refinement, base op mechanisms):**
- `memory_layout` HEIGHT_SHARDED / WIDTH_SHARDED: zero-copy `cb_x` on the shard (base op
  `cb_descriptor_from_sharded_tensor`, its `RMS_SHARDED` reader path), port cores chosen off the shard grid, k = shard
  count for WIDTH, W-tail masked (not zeroed) in the caller's shard; sharded output landing walks shard cores
  instead of DRAM banks (the walk's `nb` / page→core mapping).
- `fp32_dest_acc_en=False` (bf16 / bfp8): the LN SFPU paths use UnpackToDestFp32 (needs fp32 DEST); the design's
  16-bit-DEST variant (FPU centering, row 12' of Block Operation Realization) is not built. RMS would only need the
  tag list emptied (the gather transpose would then truncate the partial sums to tf32 — base op Refinement 1
  tolerances).

**Perf (eval `perf_measure.py`, 5 experiments, fastest chip, QB2 1×4 ring, 2 links):**

| Step | focus 640×384 RMS | LN 640×32 + γ + β |
|------|-------------------|-------------------|
| first correct version | 52.63 µs | 37.86 µs |
| scatter packets (4 runs) + x before gamma + gather zeroing off the critical path | 38.41 | 33.19 |
| row-form gather + exact DEST transpose + stats-ready multicast | 35.54 | 32.22 |
| LN centering by the local shift K (no fp32 mean broadcast) | 35.54 | 29.58 |
| roofline / target | 7.6 / 10.1 | 0.6 / 0.8 |

Not dispatch-bound (max gap 0.6 µs). Measured nulls / rejects (knobs kept at the design values): scatter runs 1 / 2
(49.2 / 44.0 µs), batch 2 / 6 / 8 (36.0 / 37.0 / 39.0), inc_every 4 / 16 (38.7 / 38.4, pre-gather-change base
38.4); own entry from DRAM instead of the L1 pull 34.85 (−0.7 µs, the pull is not the bottleneck); aligned slice
forced through the staging regime 40.3 µs (final-address landing stays).

**Where the time goes now (focus, chip without launch-skew wait, single profiled call):** local stats done ~2.3 µs;
stats round to ~6 µs; gather + combine + normalize + own write to ~11 µs; **bulk own entry ~15 µs** (240 KB per
port at ~16 GB/s: interleaved final pages give only 1–2-page bank runs per row, so a 4-run scatter packet is ~6
pages / 4 DRAM writes), relay ~4 µs, landing tail ~3 µs. LN 640×32: local stats ~3 µs (x → partial), records
1.4 µs, combine + normalize ~7 µs of compute for one tile-row, bulk ~11 µs for a 20-tile slot.

**Refinement candidates (ranked by the breakdown):**
1. TRANSPORT — bulk packet efficiency on interleaved final pages (the dominant term): a destination-run layout with
   longer runs, or fewer / larger DRAM writes per packet; measure against `fabric_all_gather`'s long-run rate.
2. OVERLAP — bulk start granularity (lamp): the own entry waits for all 80 workers' own-ready; per-row-group
   readiness would start the first packets earlier.
3. local (LN) — the LN combine / normalize chain (~7 µs per tile-row on the critical path: many small chains and
   reduces with per-call init / reconfig).

## Refinement 1 — Port the base op's remaining input surface: HEIGHT_SHARDED + WIDTH_SHARDED input, and fp32_dest_acc_en=False
- Date: 2026-11-23
- What was done:
  - **fp32_dest_acc_en=False** (base op Refinement 1 mechanism): intermediate CB formats follow the DEST width (`T_acc`
    for `cb_sumsq`, `cb_inv`, `cb_rstd_b`, `cb_ln_sq`, `cb_mask`); the UnpackToDestFp32 tag list is empty under 16-bit
    DEST; LN reads `cb_x` directly (no Float32 copy) and every LN reduce runs Fast. Records stay Float32 pages (wire
    contract); the combine runs in the caller's 16-bit DEST (the hub-side fp32 combine stays `deferred`: not needed).
    The design's FPU-centering row 12' was not needed: the existing SFPU chains run in 16-bit DEST within tolerance.
  - **HEIGHT_SHARDED** (base op Refinement 4): k = 1, one row-group per shard (ragged last → `last_crt`), zero-copy
    `cb_x` (`cb_descriptor_from_sharded_tensor`, empty x accessor args), worker identity from a packed shard map in the
    common args (still no per-core RT args), ports placed off the input shard grid. HEIGHT output with one tile-row
    per shard on the same cores: `cb_out_block` is backed on the own slice of the output shard (no block, no own write).
  - **WIDTH_SHARDED** (base op Refinement 2): one group, k = #shards; the members meet in the stats table; LN combine
    generalized to several gather tiles (P > 32); ragged last shard at R = 1.
  - **Sharded output**: port walk mode `shard_w` (lanes = tile-rows, runs = a slot row inside one shard core, split at
    shard columns); host `Walk` replica in step; R_U keeps the DRAM staging and assembles into the sharded output.
  - **W tail on a sharded input**: masked in compute, never zeroed in the caller's shard — a mask block (row-0 masks,
    `prepare_reduce_mask`) applied with the gamma row-broadcast DestReuse multiply before plain reduces.
  - Reused: SF-GN schedule, stats round, relay / arrival counters, gather, compute chains, DestReuseRowBcast.
    Added: shard split + map, walk mode, mask block, multi-gather-tile LN combine, in-place output CB.
- Accuracy achieved: all gate cells within `helpers.TOLERANCES` (16-bit DEST bf16 (0.999, 0.015), bf8b (0.995, 0.05));
  new unit file 13/13 on shapes [640×384 HEIGHT/WIDTH RMS+LN, 640×1536 fp32 HEIGHT, 32×50 HEIGHT LN, 32×384 WIDTH LN
  (P = 48), 2×1×128×100 WIDTH (tail, crt = 8), 32×8192 WIDTH (ragged, P = 344), 16-bit DEST interleaved + sharded].
- Golden test progress (gate tier, targeted slices): fp32_dest=False interleaved 188 passed / 98 xfailed (EXCLUSIONS);
  sharded 128 passed / 30 failed / 11 skipped / 6 xfailed of 175 (HEIGHT 71/72 runnable; WIDTH ≈ 57/86); interleaved
  fp32-DEST regression sample 91/91 + test_regression 32/32 + loose perf cases 2/2; unit dir green.
- Perf (eval harness, 5 experiments, fastest / slowest chip): focus 35.56 / 35.95 µs, LN 29.56 / 29.83 µs — unchanged.
- Issues encountered: (1) an UnpackToDestFp32-tagged CB cannot be read through srcA — hit twice (masked S1 on
  `cb_x32`, AccumulateViaAdd over several LN gather tiles); (2) AccumulateViaAdd's `only_partial` fold of a lone tail
  tile with several tile-rows accumulates onto an unseeded DEST (rel RMS 0.14), replaced by the mask-block multiply;
  (3) L1: HEIGHT output shards of the gathered shape are G× the input shard — fixed by the in-place output CB and by
  dropping the LN Float32 x copy on sharded input. Remaining (Refinement 1b): WIDTH at large R × k (stats table cap /
  per-row CBs, ≈ 29 cells, RuntimeError); 128×8192 bf8b HEIGHT LN (output shard alone exceeds L1).
- Tests added: `tests/ttnn/unit_tests/operations/all_gather_rms_norm/test_all_gather_rms_norm_sharded_numeric.py`

## Refinement 1b — WIDTH_SHARDED at large R × k: on-chip pre-combine of the k shard members + row-chunked stats CBs
- Date: 2026-11-23
- What was done:
  - **Row-owner pre-combine** (CT path `pre_combine`, WIDTH_SHARDED input only): member m owns tile-rows
    `[m·rpo, …)`. Every member writes its per-row records into the owners' `cb_pre_table` (+ `sem_pre`); the owner
    gathers the k records of its rows as gather-tile rows (the hub gather's placement), transposes and combines them
    into ONE record per (row, stat) — RMS Σ; LN (mean, M2, K = mean) by the existing chains — and publishes it to the
    hubs (stats table G·R·nstats, kt = 1, whatever k is). After the fabric round the owner runs the existing
    cross-chip combine (P = G) and writes the final records (inv | mean, rstd) into every member's `cb_final_table`
    (+ `sem_final`); members normalize with them. Hubs wait for `n_owners` record writers instead of `n_active`.
  - **Row-chunked per-row CBs**: `row_chunk` (largest divisor of R within `ROW_CHUNK_L1_BUDGET` = 320 KiB, knob) sizes
    every per-row Float32 CB; the local-stats pass pops `cb_x_stats` (second zero-copy view of the shard) per chunk
    while `cb_x` stays whole for the normalize. One block size per CB ring (owner rows a multiple of the chunk, LN final
    set padded to nstats): a block-indexed helper cannot read a block that wraps the ring (first cut: PCC 0 / inf).
  - **LN**: centering shift K = tf32(mean) of the row itself in both combines and the normalize; the combine collapse
    is the exact ReduceTile path for any gather-tile count (AccumulateViaAdd over tagged `cb_ln_tmp` with ≥ 2-row
    chunks gave PCC 0.82).
  - **Ragged WIDTH shards at R > 1** (128×8192: 256 tiles / 3): x addressed with the shard pitch (chain `Strided`,
    reduce `with_row_stride`, raw x² loop pitch); the RuntimeError is gone.
  - Reused: stats round + port kernels, hub gather placement (factored `place_records` / `gather_partials`),
    transpose, RMS / LN combine and normalize chains (factored into templates on gather tiles / partition-width CB),
    writer record extraction. Added: pre / final tables, 2 semaphores, 6 CBs, the PC block functions.
- Accuracy achieved: every WIDTH gate cell within `helpers.TOLERANCES` (fp32 DEST bf16 (0.999, 0.01), 16-bit DEST);
  unit pins on [2048×384 RMS/LN, 2048×384 RMS 16-bit DEST, 640×1792 RMS (k = 56), 640×32 LN (k = 1, R = 20),
  2×1×128×128 LN, 2×1×128×100 LN (tail + R_U), 128×8192 RMS/LN (ragged)].
- Golden test progress (gate tier, targeted slices): WIDTH_SHARDED 85 passed / 2 xfailed of 87 (was ≈ 57/86 + 29
  RuntimeError / L1); HEIGHT + interleaved sample 454 passed / 88 xfailed / 11 skipped / 1 failed (the known
  128×8192 bf8b HEIGHT LN output-shard L1 overflow from Refinement 1); test_regression 32/32; unit dir 55/55.
- Perf (eval harness, 5 experiments, fastest / slowest chip): focus 35.52 / 35.89 µs, LN 29.59 / 29.84 µs — unchanged
  (the interleaved path is the same code, refactored into templates).
- Issues encountered: CB ring wrap of mixed block sizes (fixed by uniform chunks); multi-row AccumulateViaAdd LN
  combine on tagged input (switched to ReduceTile); a name clash of the chunk variable with the port loop's `rc`.
- Tests added: `tests/ttnn/unit_tests/operations/all_gather_rms_norm/test_all_gather_rms_norm_width_precombine.py`

## Refinement 2 — TRANSPORT: bulk packet efficiency on interleaved final pages (focus case)
- Date: 2026-11-23
- What was done:
  - **Measured the premise first; it was wrong.** Ablations on the focus case (zone profile of a steady call): bulk
    packets landed as one contiguous write in the peer port's L1 (no scatter, no DRAM) → own entry unchanged (~15 µs);
    `fabric_all_gather` moves this slice (640×384, 1×4 ring, 2 links) in 22.2 µs with 1–2-page runs (dim 2) and
    22.6 µs with 7-page runs (dim 0). The own entry was instead bound by per-packet work on both port RISCs:
    ~1200 BRISC ticks per ~10 KiB packet (router slot wait ~40, flush ~15; the rest walk, header-builder address
    re-encoding per chunk, accessor lookups, waiting for a reader doing one NoC read per page and one barrier per
    4-packet batch). A minimal-CPU own entry of the same 24 packets at full size ran 2.5× faster.
  - **Sender**: router-side bank addresses computed once (`bank_base` / `bank_pitch`); non-increment packet headers
    written directly (scatter command fields as ten 32-bit stores, layout pinned by static_asserts); no packet walk
    (runs from the reader).
  - **Reader**: pipelined reads (one NoC transaction id per packet, `READ_DEPTH` = 4 ≤ `BATCH_CHUNKS`, each packet
    pushed as its own reads land; every read packet is handed over before blocking on a relay arrival — without that
    the ring deadlocks); own entry read back from the own output pages one read per bank run (`OWN_SRC_DST` = 1,
    0 = the old L1 pull); bank-table read addresses; writes each slot's runs to `cb_port_desc` (CB 32, 2·batch × 64 B).
  - Knobs: `READ_DEPTH`, `OWN_SRC_DST`, `SPLIT_RUNS` (0: measured +1.2 µs at 1 — fewer, fuller packets with more
    scatter chunks are slower here; host walk replica and device walk both implement it).
  - Measured and dropped: non-blocking header-only increments + a larger header ring (+0.4 µs); an own-entry run table
    walked during the local work with pre-built routed headers (2D route setter ~0.5 µs per header; loading
    precomputed runs is slower than re-walking: +3 µs); the reader writing the command fields into per-slot routed
    headers so the sender only sends (30.75 vs 30.52 µs — the work is already split about evenly over the two RISCs).
  - Reused: the walk, CB layout, arrival-counter protocol, header builders (increment packets); Added: `cb_port_desc`,
    the bank tables, the pipelined reader loop.
- Perf (eval harness, 5 experiments, `eval.ccl_perf compare` vs the pre-refinement build measured in this session):
  focus 640×384 RMS **35.514 → 30.452 µs** fastest (−5.06), slowest 35.889 → 31.354; LN 640×32 + γ + β
  **29.592 → 27.726 µs** fastest (−1.87), slowest 29.841 → 27.935; both "win" (noise 0.05). Not dispatch-bound.
- Accuracy achieved: unchanged (transport only moves bytes; same pages, same values) — unit dir 56/56 within
  `helpers.TOLERANCES` on all its shapes (focus 640×384 RMS/LN, 32×1792, fp32 2×1×128×256, R_U 17×50 / 32×50, sharded
  HEIGHT/WIDTH numerics, WIDTH pre-combine).
- Golden test progress: targeted slice of 254 cells (every 6th bf16 / fp32-DEST / RM-gamma cell over all shapes,
  layouts, topologies, links, cluster axes and alignments, plus bf8b, fp32, fp32_dest=False samples and both loose perf
  cases): 228 passed, 25 xfailed (EXCLUSIONS), 1 failed — 128×8192 bf8b HEIGHT_SHARDED LN, the known L1 overflow
  from Refinement 1 (CB region ends at 1.39 MB; the same failure on the pre-refinement build).
- Issues encountered: a ring deadlock with the pipelined reader (fixed: retire in-flight packets before an arrival
  wait); read depth above the batch size deadlocks (the sender pops whole groups: clamped and static_asserted).
- Remaining headroom (finding, not a queue item): own entry ≈ 11 µs for 24 packets per port (~450 ns per packet vs
  ~345 ns link floor for a full packet), bound about evenly by both port RISCs; the bigger share of the call is now the
  serial chain before the bulk starts (~11 µs: stats → normalize → own-ready) — Refinement 3.
- Tests added: `tests/ttnn/unit_tests/operations/all_gather_rms_norm/test_all_gather_rms_norm_perf_probe.py`
  (no-check profiling helper for zone timelines).

## Refinement 3 — OVERLAP: start the bulk before the slowest worker finishes, and shorten the stats → normalize → own-entry chain
- Date: 2026-11-23
- What was done:
  - **Measured the chain first** (zones, focus case): stats ready → gather 0.55–2.4 µs (80 workers × G reads hitting
    the 2 hub cores: the hot spot set the slowest worker) → combine ≈ 0.9 → normalize ≈ 1.0 → own DRAM write
    1.1–2.3 → own-ready → first packet +1.6 µs (the port reader pushed only after `READ_DEPTH` packets were issued).
  - **Stats-table multicast** (kept): the hub readers multicast each completed slot into the same `cb_stats_table`
    address on the whole program grid (the fwd hub the own slot after `records_local`, each hub its upstream slots as
    they land). The last slot is linked to the stats-ready flag (kernel_lib mcast pipe Flag protocol), and the reader
    re-arms `stats_arrived` after the sender's `done`. Workers gather from local L1: a flat 0.25 µs, and
    `cb_record_landing` is deleted. The first cut (unlinked + barrier before the flag) won only 0.28 µs on focus and
    regressed LN.
  - **Eager push** (kept, `EAGER_PUSH = 1`): the port reader pushes every in-flight packet whose reads already
    landed after each issue (non-blocking trid check). Own-ready → first packet dropped from 1.6 to 0.8 µs, and every
    relay entry starts sooner.
  - **Own-ready bands** (`OWN_BANDS`, parked at 1): a persistent global-semaphore counter per band of row-groups on
    every port core, re-armed every call; the own entry waits per packet only for its runs' bands. At 16 bands it
    measured +1.4 / +2.4 µs: the own entry's DRAM read-backs started during the workers' 480 KiB own-write burst, and
    the entry ran ~1.5 µs longer.
  - **x·γ in the stats shadow** (`XG_PRE`, parked at 0): x·γ → `cb_xg` during the stats round, then one multiply
    after it. Normalize 1.03 → 0.65 µs in the zone profile, call time unchanged (29.21 vs 29.18 µs). The precision
    baseline passes with it on.
  - Measured and dropped: the L1 own pull (`OWN_SRC_DST = 0`, so own-ready could precede the DRAM write) at +4.5 µs.
  - Reused: hub reader / sender stats protocol, the gather placement (`place_records`), the reader pipeline, the
    RMS chains. Added: slot multicast + runtime args (stats address, slot bytes, own / received slots), band counters
    + args, `EAGER_PUSH` / `OWN_BANDS` / `XG_PRE` / `XG_L1_BUDGET` knobs, `cb_xg`, `ps_own_pkt0` profiling marker.
- Perf (eval harness, 5 experiments, `eval.ccl_perf compare` vs the post-R2 build measured in this session):
  focus 640×384 RMS **30.448 → 29.205 µs** fastest (−1.24), slowest 31.377 → 30.001; LN 640×32 + γ + β
  **27.727 → 26.322 µs** fastest (−1.41), slowest 27.935 → 26.711; both "win" (noise 0.05). Not dispatch-bound.
- Accuracy achieved: unchanged numerics on the default path (the multicast moves the same records); unit dir green
  within `helpers.TOLERANCES` (focus 640×384 RMS/LN, R_U, fp32, sharded HEIGHT/WIDTH, WIDTH pre-combine, precision
  baseline incl. `XG_PRE = 1` and `OWN_BANDS = 16` runs of the main file).
- Golden test progress: targeted slice of 63 cells (perf shapes, interleaved RMS/LN aligned, w/h non-aligned, Linear,
  1 link, cluster_axis 0, HEIGHT/WIDTH sharded, fp32, bf8b, fp32_dest=False, no gamma): 57 passed, 2 skipped,
  4 xfailed (EXCLUSIONS); test_regression 32/32.
- Issues encountered: the per-slot unlinked multicast + write barrier before the flag cost ~1.7 µs between the last
  arrival and stats-ready (LN regressed) — fixed by the linked last payload; band gating loses while the own entry
  reads its source from DRAM during the own-write burst.
- Remaining headroom (finding): the bulk (own entry + relays ≈ 14 µs) is still port-CPU bound (Refinement 2), and the
  chain before it is ≈ 10 µs, of which the own DRAM write burst + read-back is the largest piece left. A cheaper L1
  source for the own entry would make both bands and x·γ pay.
- Tests added: none (existing unit files cover the paths; `ps_own_pkt0` marker for zone timelines).

## Refinement 4 — LN critical-path compute chain (indexer-k case)
- Date: 2026-11-23
- What was done:
  - **Measured first** (zones, LN 640×32 + γ + β, one tile per row, k = 1, 20 workers): after the gather, transpose
    0.8 µs, mean chain + reduce 1.2, d chain + broadcast 0.85, M2 chain (17 elements) 2.4 + reduce / finalize 0.7,
    rstd broadcast 0.2, normalize 1.2. Local stats 2.8 µs before the records. Each chain element costs ~0.1–0.15 µs
    on one tile: the cost is element count.
  - **One-pass fused combine** (`ln_combine_fused`, `gather_tiles == 1`, fp32 DEST): shift c = K_own,
    A = n(m − c), B = T − n(m − K)² + n(m − c)², d = ΣA/W, M2 = ΣB − W d², rstd in a column-0 finalize. One chain:
    the row-form gather tiles are copied from `cb_gather_rows` and transposed in DEST (no `transpose_gathered` pass),
    two fused SFPU passes (faces 0/2 only when P ≤ 16), two SFPU in-tile row sums, two packs (d → `cb_ln_m`,
    rstd → `cb_inv`).
  - **Normalize**: d / rstd broadcast inside the chain (`UnaryBcast`, same FPU column broadcast as the old
    `unary_bcast`), and ((x − K) − d)·rstd as one SFPU pass (`LnCenterScale`, every LN path).
  - **Local stats, cw == 1** (fp32 DEST): S1 is one exact row sum packed into both `cb_partial` and `cb_ln_m`, which
    drops the duplicate reduce without an srcA copy. T is (x − K)² + row sum in the same chain when the member has
    no W tail.
  - Gates: 16-bit DEST, `gather_tiles > 1`, pre_combine, `cw > 1` and W-tail members keep the previous chains.
  - Reused: the record format, reader placement, `cb_ln_m` / `cb_inv` / `cb_ln_shift`, the γ / β dest-reuse elements,
    the FinalizeInvRms SFPU style, the transpose_dest mechanism. Added: chain elements `LnCombCenter`, `LnCombTerms`,
    `LnCombFinalize`, `LnCenterScale`, `SfpuRowSum`, `TransposeDestElem`, `MulScalarElem`; no CB, kernel or host
    change.
- Perf (eval harness, 5 experiments, compared step by step with `eval.ccl_perf compare`): LN **26.324 → 23.269**
  (fused combine) **→ 22.090** (local stats + in-chain broadcast + fused normalize) **→ 21.417 µs** (in-DEST
  transpose) fastest; slowest 26.714 → 21.820. Focus 29.217 → 29.207 µs (null). Not dispatch-bound.
- Accuracy achieved: LN 640×32 bf16 PCC 0.999998 / rel RMS 0.0020; LN fp32 offset 50 (128×384 Linear) PCC 1.000000 /
  0.0015; LN 640×32 fp32 offset 50 PCC 1.000000 / 0.0015 (limits: bf16 0.999 / 0.01, fp32 0.9999 / 0.005).
- Golden test progress: targeted LN slices — 1x1x640x32, 32x17, 17x64, 1x1x32x50, 1x1x17x1280: 179 passed, 45
  xfailed (EXCLUSIONS); 128x8192, 1x640x1792, 640x384: 185 passed, 2 skipped, 27 xfailed; test_regression 32/32
  (`test_layer_norm_distribution[big_offset]` included); unit dir 57/57.
- Issues encountered: none blocking. The DEST limit (4 fp32 slots, half sync) splits the combine into two SFPU passes.
- Remaining headroom (finding): after the gather, combine 2.2 µs → normalize 1.1 → own write 1.1, then the bulk
  (~7 µs, port-CPU bound). The stats round (~7 µs records → stats-ready) is now the largest serial term in the LN call.
- Tests added: `test_perf_probe_ln` in `test_all_gather_rms_norm_perf_probe.py` (no-check LN profiling helper for zone
  timelines).

## Refinement 4b — LN critical-path compute chain (indexer-k case) (debug: fix gate violations)
- Date: 2026-11-23
- What was done: ran the full golden suite to find the gate's regressions. One R4 regression:
  `1x1x64x1000` w_non_aligned LN WIDTH_SHARDED (fp32 DEST) hit `Program size (71536) too large for kernel config
  buffer (70656)`: R4's one-tile-column local-stats fast path (S1 once, T in-chain) was a runtime `cw == 1` branch, so
  every fp32-DEST LN build compiled both it and the general reduce paths. Member cw = min(cw_nom, Wlt − m·cw_nom), so
  "every member has cw == 1" ⇔ `cw_nom == 1`: `ln_fused_local` is now `DST_ACCUM_MODE && cw_nom == 1` and the S1
  branch is `if constexpr`. The LN perf case (cw_nom == 1) compiles the same fast path as before.
- Perf (eval harness, 5 experiments): LN 640×32 + γ + β 21.273 µs fastest / 21.674 slowest (R4: 21.42 / 21.82);
  focus 640×384 RMS 29.196 / 29.997 µs. Not dispatch-bound.
- Accuracy achieved: unchanged numerics (same chains; only the build gate moved).
- Golden test progress: FULL suite: 1457 passed, 139 skipped, 123 xfailed, 1 failed, 0 hangs. Unit dir 57/57.
- Issues encountered: `128x8192` bf8b HEIGHT_SHARDED LN (cluster_axis 0, γ + β) fails with a static-CB / L1-buffer
  clash. This predates R4: it fails identically with the R3 compute kernel, and the host CB plan has not changed since
  R3. The caller's input (272 KB) and output (544 KB) shards leave about 540 KB for CBs. The op needs about 1.2 MB:
  `cb_ln_sq` 512 KB (bf16, cw = 256), `cb_gamma` / `cb_beta` 256 KB each. Finding: wide-row sharded LN needs a
  column-chunked T (chain + accumulating reduce per column window) and a γ / β-streaming column-chunked normalize to
  fit. That is a scheme change outside R4's scope.
- Tests added: none.

## Perf 1
- Date: 2026-11-23
- **Focus cases** (LOOSE_CASES, both perf-flagged, both measured; QB2 1×4 ring, FABRIC_2D_TORUS_XY, 2 links, bf16,
  fp32 DEST, γ ROW_MAJOR sticks, interleaved DRAM): RMS 640×384 (960 output tiles) and LN 640×32 + γ + β (80 tiles).
  The config was optimized exactly as declared (every knob in SUPPORTED); no proxy.
- **Instrumentation**: the op's permanent `AGRN_ZONE` scopes (agrn_common.hpp; free unless `AGRN_PROFILE_ZONES=1`;
  `perf_instrumentation.hpp` / `MaybeDeviceZoneScope` does not exist in this tree, AGRN_ZONE is its equivalent) cover
  every stage; added `wr_stage`, `wr_stage_bar`, `wr_stage_inc`, `pr_stage_wait`, `pr_push0` for the new path.
  Ablation switches (`AGRN_ABLATE=NO_BULK,NO_OWN_WAIT` → kernel defines, output garbage) + harness copy
  `tests/.../all_gather_rms_norm/perf_ablate/perf_ablate.py` (eval ccl_perf protocol, golden check skipped when ablated).

### Measured breakdown (eval harness, traced, fastest chip; zone timelines from the perf probe)
| case | full | chain alone (`NO_BULK`) | bulk unblocked (`NO_OWN_WAIT`) | overlap loss (full − slowest part) |
|---|---|---|---|---|
| focus 640×384 RMS | 29.18 µs (slowest 29.99) | 10.39 | 25.58 | 3.6 |
| LN 640×32 | 21.27 µs (slowest 21.68) | 12.58 | 17.05 | 4.2 |

| part (focus) | measured | part SOL | gap |
|---|---|---|---|
| bulk (own entry 10 µs / 24 pkts per port at ~420 ns, relay ~5 µs / 12 pkts, landing tail ~3 µs) | ~18.5 | 7.6 (links, roofline) | ~11 |
| chain: x read 1.7 → records 3.2 → stats round → 7.0 → combine + normalize → 8.3 → own DRAM write → 10.4 → first packet 11.2 | 10.4 | ~4.5 (x 0.49 MB + 1 relay hop + compute + own write 0.49 MB) | ~6 |
| LN bulk (2-hop store-and-forward of 40 KB slots) | ~8.6–10 | 0.6 link + ~1 hop latency | ~8 |
| LN chain (local stats 2.6, stats round ~3.5, combine 2.0, normalize 1.0, own write 1.1, hand-off 1.0) | 12.6 | ~6 | ~6.5 |

Ranked: (1) bulk relay + tail (TRANSPORT, both cases); (2) the own write → own_ready → DRAM read-back hand-off into
the own entry (OVERLAP, both cases, ~3 µs on focus); (3) stats-round relay; (4) LN compute chain.
The chain and the bulk are strictly serial (the bulk waits for own_ready): the whole overlap loss is that hand-off.

### Portfolio (cap: 2 experiments)
1. **fabric_mcast_relay** (TRANSPORT): replace the store-and-forward relay of the far slot (and the stats round) by
   2D chip-level multicast.
2. **own_entry_port_l1_staging** (OVERLAP): workers write their normalized pages straight into L1 staging in the
   port's packet order, so the own entry needs no DRAM read-back after the own write.
Not tested (cap): interleaving relay packets with the own entry, bidirectional stats round, LN combine chain.

### Verdicts
| idea | kind | verdict | before → after (fastest / slowest, µs) | domain |
|---|---|---|---|---|
| fabric_mcast_relay | TRANSPORT | WIN in isolation on LN-size slots only; **not graduated** | isolated bulk bench: 640×32 10.68 → 9.15 (−14.8 %); 640×384 19.72 → 19.57 (flat); 2 KB stats-size slot 5.97 → 6.51 (+9 %, the 2-hop ready in the fence) | QB2's 1×4 ring is a 2×2 square: every hop turns, and the 2D router only turns N/S → E/W, so straight 2-chip ranges are **inexpressible** here; each chip has one direction with an expressible 2-chip path, so the busiest link carries 2 lanes instead of 1.5 (why the focus is flat). Galaxy torus rings untested. Not graduated this round: the integration is a scheme change of the transport (per-chip route direction from `get_eth_forwarding_direction`, 2-hop ready fence, arrival thresholds per segment, new sender) for a ~1.5 µs LN-only gain; the subagent's sketch is in `perf_experiments/fabric_mcast_relay/` — a round-2 candidate. |
| own_entry_port_l1_staging, staging on the 4 port cores | OVERLAP | REGRESSION | focus 29.21 → 36.61 | 80 workers into 4 cores: ~30 GB/s ingress per core, staging 6.4 µs median vs 1–2 µs DRAM write |
| own_entry_port_l1_staging, **distributed staging** (chunks of run_pages on the active workers, one readiness counter per port) | OVERLAP | **WIN — graduated** | see below | everywhere (feasibility carve-out only: L > 4 or interleaved nb > 16, the CT tables) |
Other measured options of the staging bench (focus): per-chunk counters 29.56–29.60 (atomics ~0.7 µs); chunks on the
first 36 workers 30.45; chunk 4 pages 28.87 (flat vs 7); first 14 pages on the ports 30.03; first packet handed over
early 29.56; no atomic barrier before the DRAM own write: worse on Linear (43.56).

### Graduated: own-entry staging on the active workers (one path, no dual path)
- Each port's own walk is cut into `run_pages`-page chunks; chunk g = lane·nch + c lives in `cb_stage` (CB 34) of
  active worker g·n_active/(L·nch) (round-robin with slots once chunks outnumber workers). Each worker computes every
  page's walk position from compile-time args (per-bank lane offsets, no per-core runtime args), writes it to its
  chunk home (NoC1), barriers, increments one readiness counter on every port (a new global semaphore), atomic
  barrier, then the unchanged DRAM own write + own_ready. The port reader waits the counter once and reads each own
  packet with ≤ 2 L1 reads instead of ≤ 4 DRAM bank runs; it re-arms the counter every call (trace-safe). Past
  `STAGE_L1_BUDGET` (128 KiB of `cb_stage` per core) a lane's walk tail keeps the DRAM read-back.
- Replaced code: the per-packet DRAM read-back is gone from every staged packet; it survives only for an unstaged
  walk tail and the CT-table carve-out. No knob, no predicate on shape / topology / placement.
- Carve-outs: none earned by measurement (the subagent's Linear 640×384 +3.9 % did not reproduce on the graduated
  code: +0.8 % fastest, −2.7 % slowest).
- Precision: transport only (same pages, same values) — no numeric change.

| cell (bf16, RMS, γ RM, cluster_axis 1, 2 links) | before (fastest / slowest) | after | Δ fastest |
|---|---|---|---|
| **focus 640×384 Ring, interleaved** | 29.182 / 29.993 | **28.365 / 28.777** | −0.82 (−2.8 %), slowest −1.22; `ccl_perf compare`: win |
| **LN 640×32 + γ + β Ring** | 21.268 / 21.675 | **20.784 / 21.154** | −0.48 (−2.3 %), slowest −0.52; `ccl_perf compare`: win |
| 640×384 Linear | 40.972 / 44.241 | 41.295 / 43.046 | +0.8 % (noise), slowest −2.7 % |
| 640×384 HEIGHT_SHARDED Ring | 31.618 / 32.338 | 31.852 / 32.546 | +0.7 % (noise) |
| 640×1792 Ring | 105.192 / 107.982 | 79.198 / 81.397 | **−24.7 %** |
| 640×1792 Linear | 127.812 / 148.281 | 108.856 / 114.216 | **−14.8 %** |
| 640×1792 HEIGHT_SHARDED Ring | 127.431 / 130.908 | 127.445 / 129.483 | flat |
| 2048×1280 Ring | 255.224 / 259.626 | 181.869 / 184.154 | **−28.7 %** |
| 2048×1280 Linear | 342.733 / 391.715 | 314.538 / 344.234 | **−8.2 %** |
| 2048×1280 HEIGHT_SHARDED Ring | 197.518 / 201.849 | 195.423 / 198.350 | −1.1 % |
(5 experiments each, same session; before = commit b018d64bbba. Subagent sweep on its copy, also flat: cluster_axis 0,
1 link, R_U 64×1000.) Not dispatch-bound.

- Golden: gate tier 1425 passed, 123 xfailed, 11 skipped, 1 failed — the pre-existing `128x8192` bf8b HEIGHT_SHARDED
  LN L1 clash (CB region still ends at 1,389,248 B, identical to R4b: staging adds nothing there);
  test_regression + test_ring_mock 32 passed / 128 skipped.
- Summary: all ideas measured; 1 graduated, 1 isolated win deferred (mcast, LN-only, scheme change), 1 variant
  regression; focus −0.82 µs (−2.8 %), LN −0.48 µs (−2.3 %), wide slices −8…−29 %; no regression on the guard set.
- Remaining headroom for round 2: bulk relay + tail (~8 µs focus; LN relay turnaround — the mcast sketch), stats round
  (~3.5 µs), LN compute chain (~5.6 µs on one tile per row).
- Artifacts: `perf_experiments/{fabric_mcast_relay, own_entry_port_l1_staging, coordinator_round1}/`,
  `tests/.../all_gather_rms_norm/{perf_ablate, perf_experiments}/`.

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| no helper covers this (dataflow "scatter block pages to per-chunk L1 homes in a consumer's walk order" — would belong with `kernel_lib/ccl` / `local_copy_helpers_dataflow`) | capability | no helper maps a block page to its position in another core's packet walk or scatters pages to per-chunk L1 homes with a single completion counter; the path is raw `noc_async_write` + `noc_semaphore_inc` | — (no helper path) | focus 28365 (vs 29182 DRAM read-back) | `kernels/agrn_worker_args.hpp` `stage_dist_block` |
| no helper covers this (port-side chunked L1 gather into the fabric packet CB) | capability | the port reader's chunk reads (≤ 2 L1 pieces per packet, chunk-home arithmetic) have no kernel_lib counterpart; raw `noc_async_read` under the existing transaction-id pipeline | — | as above | `kernels/all_gather_rms_norm_port_reader.cpp` staged branch of the own entry |
No raw LLK (compute) was added this round.

## Perf 2
- Date: 2026-11-24
- **Focus cases** (LOOSE_CASES, both perf-flagged, both measured exactly as declared, every knob in SUPPORTED): RMS
  640×384 (960 output tiles) and LN 640×32 + γ + β (80 output tiles). QB2 1×4 ring, FABRIC_2D_TORUS_XY, 2 links,
  bf16, fp32 DEST, γ ROW_MAJOR sticks, interleaved DRAM.
- **Instrumentation**: unchanged; the existing `AGRN_ZONE` scopes cover every stage. One ablation fix: `NO_OWN_WAIT`
  now also skips the staging-counter wait (and the unstaged-tail own-ready wait). After Perf 1 the own entry waits on
  the staging counter, not own_ready, so the old switch no longer unblocked the bulk (it measured 28.36 = full).

### Measured breakdown (eval harness, traced, 5 experiments, fastest chip, µs)
| case | full (fastest / slowest) | chain alone (`NO_BULK`) | bulk unblocked (`NO_OWN_WAIT`) | both | overlap loss (full − bulk unblocked) |
|---|---|---|---|---|---|
| focus 640×384 RMS | 28.371 / 28.772 | 11.394 | 25.097 | 11.395 | 3.3 |
| LN 640×32 + γ + β | 20.792 / 21.157 | 13.334 | 16.979 | 13.335 | 3.8 |

Zone timeline (probe, untraced, earliest chip; `perf_experiments/coordinator_round2/zones_{focus,ln}.txt`):
- **Focus:** stats ready 6.7 → normalized 8.3 → staged 10.0 → first own packet 10.7 → own entry 24 packets per port at
  ~430 ns (10.4 µs) → relay starts 21.1 → relay ~5 µs → ~2 µs waiting for the last arrivals.
- **LN:** records 4.1 → stats ready 6.7 → rstd 9.5 → normalized 10.5 → first own packet 12.1 → bulk ~7.5 µs, which
  is latency (1–2 packets per port).

| part | measured | part SOL | gap |
|---|---|---|---|
| focus bulk (port per-packet CPU) | ~17.7 in op, 19.7 isolated | 7.6 (links, roofline) | ~10 |
| LN bulk after the chain | ~7.5 | ~1.5 (fabric_ring_exchange relay data path) | ~6 |
| focus chain | 11.4 | ~4.5 | ~7 (hidden except the 3.3 overlap loss) |
| LN chain | 13.3 | ~6 | ~7 |

Ranked bottlenecks:
1. Bulk TRANSPORT, port per-packet CPU (focus).
2. OVERLAP: the bulk runs strictly after the chain (both cases).
3. The chain itself.

### Portfolio (cap: 2 experiments)
1. **parallel_packet_builders** (TRANSPORT): helper cores build whole packets (header and payload) into a ring on
   the port core, and the port only forwards them to the router. The router has exactly one worker channel in 2D
   fabric (channel 0, VC0), so a forwarding core stays; for the same reason a fabric mux was not built.
2. **gather_raw_first** (OVERLAP): stage and send raw x right after the fence, keep the stats round in the bulk's
   shadow, and have each chip normalize every landed slot itself, woken once per landed slot.

Not tested (cap): LN chain compression, Perf 1's deferred fabric mcast relay, interleaving relay and own-entry packets.

### Verdicts
| idea | kind | verdict | before → after (fastest / slowest, µs) | domain |
|---|---|---|---|---|
| parallel_packet_builders (ppbo4: 4 helpers per port build the own entry; relays unchanged) | TRANSPORT | **NULL in the op**; isolated win | isolated bulk: focus 19.69 / 20.35 → 19.02 / 20.05; LN 10.67 / 11.05 → 9.99 / 10.96; 640×1792 79.11 → 73.44 (−7 %). **In the op:** focus 28.37 / 28.77 → 28.70 / 29.24 (+1.2 %; `compare` rejects on both chips); H = 2 30.85 / 31.30; LN 20.79 / 21.15 → 20.74 / 21.03 (flat) | Correct everywhere it ran (bit-exact). 640×1792 inexpressible with idle cores: 6 idle allow H = 1, and H = 2 is already helper-bound. Why it does not reach the call: with the CPU off the packet path, ~150 of ~450 cycles per packet go to waiting for a free router slot, so the router becomes the bound. The helper hand-off delays the first own packet by ~0.9 µs. The 2.6 µs faster own entry is absorbed by the relay / arrival tail. |
| gather_raw_first, variant (b): raw remote slots land in a DRAM scratch, then a per-slot flag, a remote normalize and a final write | OVERLAP | **REGRESSION** | focus 28.368 / 28.770 → 32.629 / 36.013 (+15 %); LN 20.785 / 21.148 → 21.259 / 22.791 (+2.3 %); 640×1792 79.26 → 106.19 (+34 %); 640×384 Linear 41.30 → 48.13; 16-bit DEST 28.11 → 32.69; bf8b 26.06 → 27.26 | Correct (640×384 interleaved golden slice 168 passed / 56 xfailed; RMS bit-identical; LN within 1 bf16 ulp because the receiver centers with its own shift K). Slower on every regime measured. Ablations of the copy (focus / LN): raw bulk with no remote work 26.84 / 18.25; remote normalize with no DRAM traffic 28.26 / 20.29. The remote DRAM read and rewrite of 3 slots costs +4.4 µs and doubles the relay phase through DRAM contention. Flags, remote compute and the far-slot tail cost +1.4 / +2.0 µs. The raw bulk itself is 1.3–1.7 µs above the unblocked bulk, because the hub ports still wait for the stats round. Variant (a), normalize in place, moves the same bytes and was not built. Variant (c), land in worker L1, is bounded at flat to −0.5 µs (focus) and −0.5…−2.5 µs (LN) by those ablations, and would need a transport rework. |

### Graduated: none — op unchanged
- Whole op (eval harness, 5 experiments, golden-checked first): focus **28.371 → 28.369 µs** fastest
  (28.772 → 28.761 slowest); LN **20.792 → 20.787 µs** (21.157 → 21.151). Not dispatch-bound.
- Guard set: no kernel path changed. The only kernel edit is under `#if !defined(AGRN_ABL_NO_OWN_WAIT)`, which is
  off unless the ablation env is set. test_regression passed; both perf cases passed the golden check.
- Summary: **all ideas measured; 0 graduated, 1 null (isolated win only), 1 regression; op unchanged, no regression.**
- Findings for a later round (measured, not acted on):
  - The bulk is now router-slot bound, not CPU bound, once packets are prebuilt. The next transport lever is fewer or
    fuller packets: a bench with `SPLIT_RUNS = 1` gave 19.44 / 19.95 vs 19.69 / 20.35, which contradicts R2's in-op
    +1.2 µs, so re-check it in the op.
  - Filling γ pages by NoC copies only (aligned W) cuts `rd_gamma` from 2.66 to 0.61 µs. It sits in the stats-wait
    shadow, so it does not move the call by itself.
  - Any raw-first scheme must avoid the DRAM round trip of the remote slots.
- Artifacts:
  - `perf_experiments/{parallel_packet_builders, gather_raw_first, coordinator_round2}/`
  - `tests/.../all_gather_rms_norm/perf_experiments/gather_raw_first/`
  - The two experiment dirs have no `__init__.py`, so `ttnn.operations`' package walk does not import their
    eval-dependent test files.

### Helper bypasses — none
Nothing graduated, so no raw LLK or helper bypass was added.

## Refinement 5 — L1 INTERLEAVED output (the real call of the MLA q_a norm)
- Date: 2026-11-24
- What was done:
  - `SUPPORTED["output_placement"]` gains `"l1_interleaved"`. `validate()` accepts an interleaved output in DRAM or L1
    (`memory_config=ttnn.L1_MEMORY_CONFIG` or a preallocated L1 interleaved `output_tensor`). An interleaved INPUT
    must still be in DRAM.
  - Host: `nb` is the destination's bank count (`_num_banks`): 110 L1 banks for an L1 interleaved output, and the
    DRAM count for DRAM, R_U staging and sharded outputs, which stay byte-identical. The kernels were already generic
    (`dst.get_noc_addr`; `fast_banks` turns off above 16 banks). The compute kernel, the exchange protocol and every
    kernel file are unchanged.
  - Lever: an aligned L1 interleaved output walks row-major (the sharded walk with `shard_w = 1`: lanes are tile-rows,
    each run one page) instead of bank-major over 110 banks. This removes the ports' per-bank modulo walk and turns
    the own-entry staging back on. Knob `L1I_BANK_WALK_MAX_NB` = 16.
  - L1 fit guard `_check_l1_interleaved_fit`: if the static CB region would reach the output's L1 address, the call
    is refused with `UnsupportedAxisValue` and the numbers, instead of a CB clash throw. Every golden INPUTS shape fits
    (worst case 2048×1280 fp32 LN + γ + β: 377 KB free), so no EXCLUSIONS entry.
- Perf, eval harness (`CCL_PERF_CASES=0,2`, 5 experiments), 640×384 RMS, ring, 2 links, fastest chip:
  - DRAM output: 28.36 µs.
  - L1 output, bank-major walk: 58.27 µs.
  - L1 output, row-major walk: **35.88 µs**. Slowest chip 36.33 µs. Not dispatch-bound.
  - The L1 call is **+26% (7.5 µs) slower than DRAM**. This is TRANSPORT packet fill. An L1 interleaved run is one
    2 KiB page, and a fabric scatter packet holds at most 4 chunks (`NOC_SCATTER_WRITE_MAX_CHUNKS`), so bulk packets
    are 8 KiB instead of 14 KiB (7-page DRAM bank runs).
  - Next lever, not done: land contiguous chunks in a receiver-side staging buffer and scatter locally, or pair
    same-bank pages across rows (P, P + 110).
- Accuracy achieved:
  - 640×384 RMS bf16: min PCC = 0.999971, max relative RMS = 0.0043.
  - 640×32 LN + γ + β bf16: min PCC = 0.999997, max relative RMS = 0.0019.
  - Measured per device, L1 output.
- Golden test progress:
  - Gate tier, every `output_placement=l1_interleaved` cell: 86/86 pass, plus 4 xfails from existing EXCLUSIONS
    (fp32 × 16-bit DEST, bf8b × w_non_aligned).
  - All 3 loose cases pass, including the real call. Sharded and R_U DRAM regression slice: 27/27 pass.
- Issues encountered: `test_all_gather_rms_norm_sharded_numeric.py::...640x1536-HEIGHT_SHARDED-rms_norm-FLOAT32-fp32dest1`
  fails with a CB clash (program.cpp:2535). It fails the same way with this refinement's changes stashed, so it was
  already failing; not touched here.
- Tests added:
  - `test_all_gather_rms_norm.py`: `test_l1_interleaved_output` (8 cases: RMS / LN + γ + β, bf16 / fp32 DEST, 640×384,
    640×32, 640×512, fp32 128×384, non-aligned 17×50 and 100×512), `test_l1_interleaved_preallocated_output`, and
    `test_l1_interleaved_input_refused`.
  - `test_all_gather_rms_norm_l1_fit_debug.py`: the largest golden shapes, fp32 / bf16 LN, with an L1 output.

## Refinement 5b — L1 INTERLEAVED output: gate fix (CB clash on 640×1536 fp32 HEIGHT_SHARDED)
- Date: 2026-11-24
- What was done: the harness gate failed `test_sharded_and_16bit_dest[1x1x640x1536-HEIGHT_SHARDED-rms_norm-FLOAT32-fp32dest1]`
  with `Statically allocated circular buffers ... clash with L1 buffers` (program.cpp:2535). It is not new in Refinement 5
  (the pre-Refinement-5 descriptor fails the same way): Perf 1's own-entry staging CB (`cb_stage`, up to 128 KiB/core) was
  sized without looking at the L1 the caller's big output shard leaves free. The fix: the CB list is built by one closure
  (`make_cbs(p, stage_pages)`), its non-staging static bytes are measured against the room below the lowest allocated L1
  buffer (memory-view block table, `_l1_cb_room`), and the staging budget is min(`STAGE_L1_BUDGET`, what is left); a
  budget below one chunk turns staging off (the existing read-back path). The Refinement 5 L1-interleaved fit guard is
  generalized into `_check_l1_fit` (any L1 tenant, shard-backed CBs excluded) — refuses with `UnsupportedAxisValue` and
  the numbers instead of a CB clash. No kernel change; the staging cap binds (as before) on every other shape.
- Accuracy achieved: unchanged (helpers.TOLERANCES; the failing cell now passes).
- Golden test progress: full suite 1543 passed, 138 skipped, 128 xfailed, 0 failed, 0 hangs.
- Issues encountered: running the whole unit-test directory in one pytest process mixes the
  `perf_experiments/fabric_mcast_relay` bench's own mesh fixture with the op tests (`devices_still_open`); that bench
  (Perf 2 record) fails on its own with or without this change. Every op test file passes run on its own.
- Tests added: none (the gate's failing case pins it).

## Refinement 2 — 16-bit-DEST LN local-stats prefix: fused one-tile-column stats and a cheaper record hand-off
- Date: 2026-11-27
- What was done (reiterate run, case `73e2c368790d`, LN 640×32 + γ + β, 16-bit DEST):
  - Compute: `ln_fused_local` (Refinement 4's one-tile-column local stats) is gated on `cw_nom == 1` only, no longer on
    `DST_ACCUM_MODE`. `SfpuRowSum` takes its DEST format from the build (Float32 / Float16_b). Under 16-bit DEST the
    m row sum is one SFPU chain packed to `cb_partial` and `cb_ln_m` (was two FPU reduces) and T is formed in one chain
    with the SFPU row sum (was the `cb_ln_sq` round trip + AccumulateViaAdd reduce). Still a compile-time gate: the
    general path is compiled out of cw_nom == 1 builds (R4b kernel-config lesson).
  - Record hand-off: the writer publishes each stat as soon as compute pushes it (cb_partial is stat-major), one barrier
    at the end, instead of waiting for all stats. Under 16-bit DEST (new host define `AGRN_DEST16`, compute
    static_asserts it mirrors `DST_ACCUM_MODE`) K = Col-bcast(m) equals m bit for bit, so (non-pre_combine LN) compute
    no longer pushes the K tiles and the writer publishes m's record as the K record too (`ln_k_is_m`,
    `nstats_pushed` in agrn_worker_args.hpp). The stats-table layout (nstats = 3) is unchanged.
  - Reused: the fp32-DEST fused chains, writer publish loop, record staging. Added: format-parametric SfpuRowSum,
    `AGRN_DEST16` define, per-stat streaming publish.
- Perf (traced, ccl_perf, 5 experiments): fastest 25.588 → 24.169 µs, slowest 25.951 → 24.615 µs (−1.42 / −1.34 µs,
  noise 0.05; fused local stats alone −0.66 µs, record hand-off −0.76 µs more).
- Accuracy achieved: target and every LN 16-bit-DEST golden cell within helpers.TOLERANCES (PCC / RMS not separately
  logged by the runner).
- Golden test progress: LN × fp32_dest_acc_en=False slice (175 cells, every one this change can reach) 106 passed,
  69 xfailed (registry, unchanged); broader slice incl. fp32-DEST LN and RMS representatives 248 passed, 3 skipped,
  73 xfailed, 0 failed; eval.regression on a target + loose-case slice: clean.
- Issues encountered: running test_all_gather_rms_norm.py in one process hits `open_mesh_device` "Resource temporarily
  unavailable" after ~11 tests (host resource limit on the shared node); the remaining 14 pass when run in batches.
  One transient board wedge (a tilize from from_torch hung in firmware init on a freshly reset device) cleared on its own.
- Tests added: none (the golden 16-bit LN cells and test_l1_interleaved_output's bf16acc case cover the new paths).

## Refinement 3 — rstd → first own packet: shorten the normalize / stage / own-write hand-off
- Date: 2026-11-27
- What was done (reiterate run, case `73e2c368790d`, LN 640×32 + TILE γ/β, 16-bit DEST, HiFi2; 20 workers × 1 tile):
  - **Direct own-entry staging** (OVERLAP, knob `STAGE_DIRECT`=1, all-or-nothing by default): when every lane's own
    entry fits the port CB (≤ 2·`BATCH_CHUNKS` packets) and the own slot is ≤ `STAGE_DIRECT_MAX_PAGES` (64) pages,
    each worker writes its normalized pages **straight into their packet slots of the lane ports' `cb_port_chunks`**.
    A host table maps each page to its lane and port-CB page: `Walk.packet_pages`, a page-level replica of
    `for_each_packet`, checked against `Walk.chunks` on 3000 random geometries. The port pushes those packets
    without reading them, gated by one program semaphore (`sem_direct`, one increment per writer of its lane).
    With every page direct, `cb_stage` and the persistent readiness counter (`st_ctr` increments and re-arm) drop
    out. Gone from the chain: the chunk-home hop, the port's staged L1 read, and the `stage_pos` walk math.
  - **Direct copies split over both NoCs** (`STAGE_DIRECT_SPLIT_NOC`=1). The ablation showed the two copies of a lane
    (fwd and bwd port, neighbouring cores) sharing NoC1 were the bound: barrier max ~1.1 µs with both copies,
    ~0.55 µs with one. Now the writer (NoC1) writes the fwd copies, and the worker's reader (NoC0, idle by then)
    writes the bwd copies. The writer sends the reader one local semaphore once the block is packed
    (`sem_out_local`). `cb_out_block` is resident, so the reader is not a second CB consumer.
  - **rstd broadcast in the normalize chain** (compute, every non-fused LN build = 16-bit DEST): `UnaryBcast<Col>` of
    `cb_inv` inside the normalize chain. This replaces the `unary_bcast` pass into `cb_rstd_b`, the same broadcast
    the fused fp32 path already uses.
  - Parked lever (correct, measured slower): **own pull** (`OWN_PULL`=0). Each worker announces own-ready before its
    DRAM own write, and the ports pull the own entry page by page from the workers' `cb_out_block`. Target
    24.168 → 24.656 µs, because the per-page pull on the port cost ~0.6 µs more than the hop it removed.
  - Parked lever: **direct prefix** (`STAGE_DIRECT_PACKETS` > 0). Only the first packets go direct, the rest stay
    staged. 1 packet: 24.125 µs, 2 packets: 24.071 µs, vs 23.802 µs all direct (pre-split build). The staged rest
    still needs every worker plus a port read before its packet.
  - Reused: the stage_on protocol, cb_port_chunks, the port reader's own-entry loop, the fused path's in-chain
    broadcast element. Added: `Walk.packet_pages`, the direct table and the `sem_direct` / `sem_out_local` program
    semaphores, `stage_direct_bwd` (reader), and `inc_direct`.
- Perf (traced, eval ccl_perf, 5 experiments, fastest / slowest chip):
  - Before this refinement (R2 build): 24.168 / 24.612 µs.
  - Direct staging: 23.734 / 24.171. All-or-nothing default: 23.754 / 24.173.
  - rstd in chain: 23.523 / 23.974.
  - NoC split: **23.113 / 23.590 µs** (−1.06 / −1.02 µs).
  - `compare` vs the harness baseline 25.580 / 25.957: delta −2.467 / −2.367 µs, verdict win. Not dispatch-bound.
- Accuracy achieved: target config (row offset 2.0) PCC = 0.999987, relative RMS = 0.0050 on all 4 devices
  (bf16, 16-bit DEST tolerance).
- Golden test progress, slices of baseline-passing cells, 0 failures:
  - After step 1: a stratified direct-path slice (topology × placement × layout × norm, small and wide shapes, misc
    tests), 293/293.
  - After the compute change: every LN × fp32_dest_acc_en=False cell + misc, 138/138.
  - After the NoC split: the direct-eligible slice, 250/250.
  - Op unit tests: 47/47 (25 main + 13 sharded + 9 width-precombine).
- Issues encountered: two runs died with a device timeout. Triage showed a `from_torch` tilize program on device 1
  stuck in Tensix init before this op ran, plus uncorrected GDDR EDC errors on device 1 (board, not op; same
  transient as R2). Both reruns were clean.
- Tests added: `test_all_gather_rms_norm_perf_probe.py::test_perf_probe_ln_dest16` (zone-profile driver for the target
  config) and `::test_accuracy_ln_dest16` (prints per-device PCC / RMS of the target config).
- Remaining headroom (finding, final zone profile, per worker): normalize chain ~1.07 µs for one tile (7 chain
  elements, fixed init/reconfig cost), then the fwd direct copy + barrier ~0.5 µs, then the increment round trip
  ~0.36 µs. The direct copies of a chip all converge on ONE lane: the own slot's pages for chip p sit in DRAM banks
  p and p+4 of 8, both the same parity, so link (p mod 2) carries the whole own entry and the other link carries none.
  Balancing the own entry over both links is a walk / lane-assignment (TRANSPORT) change shared with the relay
  protocol, so it is left for the bulk refinement.

## Refinement 4 — Stats round latency for tiny LN records
- Date: 2026-11-28
- What was done (TRANSPORT + OVERLAP on the stats round; one native dispatch, no SUPPORTED change):
  - **Diagnosis** (zone profiles, per-core clocks): the LN stats slot is 20 tile-rows × 3 stats × 128 B = 7.7 KB,
    **one** packet at the 14 KiB payload. The round was bound by three latencies, not by relay turnaround alone:
    (a) one link serializes two 7.7 KB packets: a far send queued behind the near send on the same hub took ~1 µs;
    (b) every port sender spent ~1.9–2.2 µs before its fence ready left, because a 2D `fabric_set_unicast_route`
    costs ~0.35 µs (it walks the routing table) and ran once per bulk header (4 headers = 1.4 µs), plus
    `conn.open()` 0.3 µs. Any 2-hop fence pays that on the far chip;
    (c) the hub's final stats-table multicast (one slot plus the stats-ready flag) over the whole 110-core grid took
    ~0.8 µs, but only the 20 active workers read it.
  - **Lever 1: direct far slot** (`STATS_DIRECT_FAR` = 1, a 4-chip ring under 2D fabric). Every chip sends its own
    slot straight to the ring-opposite chip as a 2-hop unicast routed by the fabric table, replacing the relay by
    the fwd hub. The send goes from the port whose link is the table's first hop (`get_eth_forwarding_direction`; on
    QB2's 2×2 square only the N/S-first direction is expressible). It uses the **link-1** port of that direction
    (`STATS_FAR_LINK` = 1, clamped to num_links − 1), in parallel with the hub's near send on link 0. Workers
    publish their records to that port as well (new worker common arg `CRT_FAR_PORT`). The far chip's far port
    sends one 2-hop ready (new global semaphore) at kernel start, and the far slot lands on its own arrival counter
    (second new global semaphore), so the hub reader waits per slot on the right counter and re-arms both.
    Measured alone (with lever 2 in place): 23.127/23.446 (relay) → 22.591/23.162 µs.
  - **Lever 2: port-sender startup.** The connection handshake reads are issued first (`open_start`), and the far
    route, then the peer route, are computed under them (`open_finish` after). The far ready is sent before the
    near ready. The peer route is computed once and copied by words into the other bulk headers, and the far route
    gets a dedicated pool header. Every port's fence ready now leaves ~1 µs earlier. This is what made lever 1
    pay: the first direct build, with per-header routes, measured 23.37/24.99 (far on link 0) and 23.69/24.73 (far
    on link 1), both slower than the relay.
  - **Lever 3: stats multicast over the active workers' bounding box** (`STATS_MC_ACTIVE` = 1). The hub readers
    multicast the table slots and the stats-ready flags over the bounding rectangle of the active workers, the
    only readers (inactive workers return at once), with the destination count adjusted for whether the hub lies
    inside: 22.591/23.162 → 22.493/22.779 µs.
  - Live knob kept at its default: `STATS_PKT_BYTES` (0 = router max). Measured 2 KB: 22.73/23.52, 4 KB:
    22.52/23.21, max: 22.59/23.16. Pipelining the far slot's 2 hops is not what binds.
  - Reused: the stats schedule, hub tables, `publish_to_hubs` / `inc_hubs_records`, fused write + increment
    packets, the hub reader's per-slot multicast and Flag protocol. Added: `stats_direct_far_plan` (host),
    `route_far` (sender), the per-send item layout (slot, relay wait, destination hub, far chip), the far ready /
    far arrival global semaphores, `CRT_FAR_PORT`, and the multicast rectangle.
- Perf (traced, eval ccl_perf, 5 experiments, fastest / slowest chip): baseline (R3 build) 23.121 / 23.576 →
  **22.494 / 22.778 µs** (−0.627 / −0.798, noise 0.050; `compare` verdict win). Spread 0.46 → 0.28 µs. Not
  dispatch-bound. `STATS_DIRECT_FAR=0` (relay, with lever 2): 23.127 / 23.446.
- Accuracy achieved: the target's golden check in `perf_measure.py` passes (bf16, 16-bit DEST tolerance). Stats bytes
  and the combine are unchanged, so the numerics are bit-identical to R3 (the records move, their values do not).
- Golden test progress: a stratified slice of 100 baseline-passing tests passed with a clean `eval.regression`
  check: every (num_links × cluster_axis × memory_layout × norm × topology × fp32_dest) group of `test_op`, 3 per
  Ring group, plus all `test_op_loose` and `test_regression` tests. Op unit tests 81/81 (main 25, sharded 13,
  width-precombine 9, debug 8, precision 10, l1-fit 16).
- Issues encountered: two runs out of ~25 died at `synchronize_device` inside `global_semaphores` (dispatch timeout
  before this op launched; triage showed only dispatch firmware and idle fabric routers), each on the first open
  after a full board reset; reruns were clean (4/4 back-to-back stress runs passed). One unit-test batch hit the
  node's per-user process limit (`posix_spawn` / `Resource temporarily unavailable` in kernel builds); per-file
  runs were clean.
- Tests added: none (the existing `test_perf_probe_ln_dest16` drives the zone profiles; new zones `ps_far_ready`,
  `pr_last_wait`, `pr_done_wait`, `pr_last_mc`, `ps_zopen` are compiled only under `AGRN_PROFILE_ZONES`).
- Remaining headroom (finding, late-chip zone profile): from records published to the workers' gather is now
  ~2.7–3 µs. A 1-hop ready → data round trip costs ~2.5 µs and a 2-hop one ~3.8 µs, so the stats round is bound by
  the fence round trips, which start only after each sender's setup (~1 µs, two 2D route computations + open). The
  hub's final hand-off (last arrival → flag at the workers) is ~0.8 µs, ~0.3 µs of it the multicast. Next levers:
  (1) drop the K record under 16-bit DEST (nstats 3 → 2, −1/3 of the slot bytes on every hop and multicast; a stats
  table layout change shared with the combine, noted since R2); (2) let the workers poll the arrival counters
  instead of the hub's re-multicast of the last (far) slot; (3) skip the far fence by re-using a fence that
  already covers the far chip. Not done here: (1) is a table and combine scheme change; (2) and (3) change the
  trace-safety protocol, which needs its own validation.

## Perf 1 (reiterate, case `73e2c368790d`)
- Date: 2026-11-28
- **Target** (only target): `73e2c368790d` indexer_k_640x32: LN 640×32 per chip + TILE γ/β bf16, DRAM interleaved,
  1×4 ring (QB2 2×2 square), FABRIC_2D_TORUS_XY, 2 links, fp32_dest_acc_en=False, HiFi2, approx off. 80 output tiles
  per chip. Every knob is in SUPPORTED; optimized as declared, no proxy. Precision contract untouched.

### Measured breakdown (before)
- Harness (traced, 5 exp): **22.486 / 22.785 µs** (fastest / slowest), not dispatch-bound.
- Cumulative ablation (harness): NO_BULK 15.230 / 15.932; NO_OWN_WAIT (bulk runs from the fence, chain still runs;
  the direct-staging wait is now covered by the ablation switch too) 15.339 / 15.954; both 15.238 / 15.913. The chain
  (to the first own packet) and the bulk tail are serial by data dependency: full ≈ chain + bulk tail.
- Zones (late chip, µs from kernel start): records published 2.83, stats ready 5.45, gather 5.66–6.29, transposed
  6.65, mean 7.69, d 8.69, M2 11.67, rstd 11.69, normalize ~12.3–13.3, stage + own write to 14.86, first own packet
  15.07, last arrival 22.27.

| part | measured | part SOL | gap |
|---|---|---|---|
| LN combine, 16-bit DEST (stats ready → rstd) | 6.2 | ~0.3 (one tile of SFPU work) | 5.9 |
| bulk tail (first own packet → last arrival), TRANSPORT | 7.2–7.4 | ~2.5 (2 hops + 40 KB per link) | ~5 |
| rstd → first own packet (normalize, direct copies, sem_direct), OVERLAP | 3.4 | ~0.5 | 2.9 |
| stats round (records → stats ready), TRANSPORT | 2.6 | ~2.5 (one fence round trip, R4) | ~0.1 |

Ranked: (1) LN combine; (2) bulk tail; (3) rstd → first packet; (4) stats round.

### Portfolio and verdicts
| idea | kind | verdict | whole op, fastest / slowest µs | domain |
|---|---|---|---|---|
| ln_combine_dest16 (b9): one-pass fused combine under 16-bit DEST, chain tuned for K == m (12 elements, 1 SFPU terms pass) | local compute | **WIN, graduated** | 22.491 / 22.773 → 18.049 / 18.345 (option a, gate-only: 18.249 / 18.534). Domain sweep: 640×128 29.97 → 25.39, 2048×64 35.30 → 30.50 | every 16-bit-DEST LN with gather_tiles == 1, not pre_combine. PCC 0.999984 / rel RMS 0.0057 (limits 0.999 / 0.015). Combine + normalize in one chain: inexpressible (d / rstd need a CB round trip for the column broadcast) |
| bulk_far_direct: far slot as a 2-hop unicast duplicate of each own packet (far copy first, reuses the stats far fence) + LANE_BLOCK own-entry balance over both links | TRANSPORT | **WIN, graduated** | (b) alone 21.180 / 21.552; (a) alone 20.533 / 20.805; (a)+(b) 19.717 / 20.055; fabric multicast (c)+(b) 19.600 / 19.965 (equal within noise; needs a port-coordinate coincidence, not graduated) | 4-chip 2D ring with the stats far route and an unbalanced far slot (< 64 tiles); LANE_BLOCK where it strictly lowers the largest per-link page count and every own entry is direct |
| stats_handoff: drop the K record from the stats table under 16-bit DEST (nstats_t = 2) + one 128 B write per record (REC1) | TRANSPORT (handshake) | **WIN, graduated** | standalone 20.895 / 21.192 (mostly via the old M2 chain, superseded by b9); on top of b9 + far: 15.201 / 15.561 → 14.743 / 15.102 (−3.0 %) | LN 16-bit DEST not pre_combine (drop K); REC1 where KT == 1. Bit-identical outputs (m − K == 0 exactly). Parked: GB_LATE (flat), REC_BATCH (worse), NO_DONE (flat), 2560 B packets (flat) |
| own_handoff: per-packet readiness in sem_direct, flushed (not acked) writes before the inc, NoC parity balance, reader polls cb_out_block, early rstd wait | OVERLAP | **NULL in combination, not graduated** | standalone 22.494 / 22.778 → 21.949 / 22.234 (−2.4 %); on top of b9 + far: 15.201 / 15.561 → 15.031 / 15.382 (−1.1 %, inside the 2–3 % noise band). Its early-rstd part only applies to the non-fused combine, which b9 replaced on the target | patch kept in `perf_experiments/own_handoff/` (port-reader loop codegen-sensitive: re-check 640×384 on any change) |

### Graduated (one path each, replaced code deleted where superseded)
- **Fused 16-bit-DEST combine** (`all_gather_rms_norm_compute.cpp`): `ln_fused_comb = gather_tiles == 1` in both DEST
  widths; under `ln_k_is_m` the chain is `LnCombTerms16` + 2× `SfpuRowSum` + `LnCombFinalize16`. The transpose / mean /
  d / M2 chain path is now used only for gather_tiles > 1. New zone `c_comb16_in`.
- **Bulk far-direct + LANE_BLOCK** (host descriptor, `agrn_port_common.hpp`, port sender): default on (`BULK_FAR = 1`,
  `LANE_BLOCK = 1`, compile-time `AGRN_FAR_MODE`: a runtime mode cost +0.3 µs on the unchanged path). The experiment's
  near-first and multicast modes were removed (measured slower / equal). Carve-outs, each earned:
  (1) no stats far route (G ≠ 4, Linear, 1D fabric): inexpressible; (2) balanced far slot (≥ BALANCE_MIN_TILES tiles per
  slot): **measured** slower with the far duplicate: RMS 640×384 28.07 → 29.89 µs (+6.5 %), loose case 3 (640×384)
  35.44 → 41.83 µs (+18 %), so those keep the two half relays. The relay path stays for those cells.
- **Drop K + REC1** (host slot bytes, worker args `nstats_t`, writer, reader, compute): the stats table, gather and both
  combine paths read `nstats_t`. New writer zones `wr_wait_T`, `wr_rec_bar`.
- Whole op on the target (harness, 5 exp): **22.486 / 22.785 → 14.743 / 15.102 µs** (−7.74 / −7.68 µs, −34 %;
  `ccl_perf compare`: win, noise 0.05). Steps: b9 18.046 / 18.331 → + far / lane 15.201 / 15.561 → + drop K 14.743 / 15.102.

### Guard set / regression check
- Golden: all **1544** baseline-passing tests re-run in 15 chunks with `eval_test_runner.sh` → 1544 passed, `eval.regression
  --only-present` clean on every chunk.
- All perf loose cases (harness, 5 exp, HEAD → new, fastest / slowest): RMS 640×384 27.949 / 28.323 → 28.070 / 28.447
  (+0.4 %, flat; neither mechanism is active there); LN fp32 640×32 19.404 / 19.670 → 16.455 / 16.695 (far-direct);
  **target 22.528 / 22.804 → 14.766 / 15.110**; case 3 35.447 / 35.995 → 35.435 / 36.010 (flat).
- Perf-guarded test (target): 25580 / 25957 ns harness baseline → 14743 / 15102 ns.

### Remaining headroom (zones of the final build)
- Gather → rstd ~1.3 µs, normalize ~0.4, stage + own write ~1.5, bulk tail ~4.4 µs (SOL ~2.5), stats round ~2.6.
  Next: the own hand-off levers (parked patch: −0.17 µs here), the bulk tail's 2-hop far copies sharing one direction.

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| eltwise_chain elements (no kernel_lib element) | capability | no chain element runs one fused SFPU body over several DEST slots (m, c, T, n → A, B) or a column-0 finalize (d, rstd) as one pass; the helper-built path needs transpose_gathered + 3 chains + 2 reduces + a broadcast | 22491 | 18049 | all_gather_rms_norm_compute.cpp:203 (LnCombTerms16), :271 (LnCombFinalize16) |
| no helper (2D fabric duplicate / multi-hop packet send) | capability | no kernel_lib / fabric helper sends the same port-CB slot as a second packet on a 2-hop route with its own header pool and arrival counter; headers are filled raw as in the existing port sender | 22486 (relay) | 20533 (far duplicate) | all_gather_rms_norm_port_sender.cpp:509 (far_copy) |

- Summary: **all 4 ideas measured; 3 graduated, 1 null in combination; target −34 % (22.49 → 14.74 µs); no regression.**
- Artifacts: `perf_experiments/{ln_combine_dest16, bulk_far_direct, stats_handoff, own_handoff, coordinator_reit_p1}/`,
  `tests/ttnn/unit_tests/operations/all_gather_rms_norm/perf_experiments/bulk_far_direct/`; ablation harness
  `tests/.../perf_ablate/perf_ablate.py` refreshed from the current `perf_measure.py`.

## Perf 2 (reiterate, case `73e2c368790d`)
- Date: 2026-11-28
- **Target** (only target): `73e2c368790d` indexer_k_640x32: LN 640×32 per chip + TILE γ/β bf16, DRAM interleaved,
  1×4 ring (QB2 2×2 square, FABRIC_2D_TORUS_XY), 2 links, fp32_dest_acc_en=False, HiFi2, approx off. Every knob is in
  SUPPORTED. It was optimized exactly as declared, with no proxy config. The precision contract was not changed.
- Instrumentation: the op's permanent zones are `AGRN_ZONE` (= `DeviceZoneScopedN` under `AGRN_PROFILE_ZONES`; this tree has
  no `kernel_lib/perf_instrumentation.hpp`). This round adds the zones `rd_consts`, `wr_consts`, `wr_affine_issue`, `wr_affine`,
  `c_cnc_pre`, `c_cnc_tr`, `c_cnc_sfpu`, `pr_slot_mc`, `pr_raw_rd`, `ps_raw`, `rd_land`, `c_comb_rem` and `c_x_in`, and the ablation
  switches `AGRN_ABL_NO_STATS_WAIT` (reader) and `NO_GAMMA`. `NO_GAMMA` lapsed when the gamma load moved to the writer.

### Measured breakdown (before; HEAD bc1ca56a9bb)
- Harness (traced, 5 exp): **14.744 / 15.103 µs** (fastest / slowest), not dispatch-bound.
- Zones, late chip (no stats wait; ≈ the harness fastest chip), µs from kernel start:
  - rd_x ends 0.63, rd_consts 0.65–2.21, rd_gamma 2.73–5.19.
  - Records published 3.0, stats seen 5.45, gather ends 6.12, rstd 7.62, cb_out_block ready 8.59.
  - Staging 8.62–9.41, first own packet 9.77, last arrival 14.03 (median) / 15.03 (max).
- Cumulative ablation (harness), fastest / slowest µs:
  - NO_GAMMA: 14.723 / 15.081.
  - NO_STATS_WAIT: 13.229 / 14.835.
  - Both: **11.369 / 12.164**.
  - The reader prefix (constants 1.56 µs plus γ/β 2.5 µs) is overlap-hidden behind the stats round. The two are balanced, and ~1.9 µs
    is exposed once the stats round is peeled off.

| part | measured | part SOL | gap |
|---|---|---|---|
| stats seen → cb_out_block (gather 0.47 + combine 1.5 + normalize/pack 1.0, ONE tile) | 3.1 | ~0.4 | 2.7 |
| bulk tail (first own packet → last arrival), TRANSPORT | 4.3–5.3 | ~2.5 | ~2.3 |
| reader prefix (x, constants, γ/β) ‖ records (x → records published 2.35) + stats round (~2.3) | 5.2 ‖ 5.4 | 0.8 ‖ ~1 + ~1.5 | both paths ~3 |
| own hand-off (out ready → first packet) | 1.2 | ~0.3 | 0.9 |

Ranked: (1) the combine + normalize chain; (2) the bulk tail; (3) the stats-seen prefix (three balanced paths); (4) the hand-off.

### Portfolio and verdicts (two waves; whole-op harness, fastest / slowest µs)
| idea | kind | verdict | measured | domain |
|---|---|---|---|---|
| comb_norm_chain: combine + normalize in ONE DEST window and ONE SFPU pass. An SFPI lane-rotate all-reduce (`subvec_shflror1`) column-broadcasts d / rstd in registers. x, K, n, γ, β are preloaded into DEST before the gather. | local compute | **WIN, graduated** | 14.743 / 15.089 → 13.281 / 13.613. Part 2.97 → ~1.53 µs. PCC 0.999984 → 0.999995, rel RMS 0.0057 → 0.0034 (limits 0.999 / 0.015). | LN 16-bit DEST, gather_tiles == 1, cw == 1, not pre_combine. fp32 DEST is inexpressible (7 DEST tiles, the half-sync fp32 DEST holds 4). cw > 1 is not implemented and keeps the R1 chain. |
| local_stats FUSED16: m, K and T from one raw SFPU body in one DEST window | local compute | **WIN, graduated** | 14.748 / 15.089 → 14.261 / 14.580. Helper-only reorder (BCAST_T) 14.420 / 14.693. T at the writer 2.44 → 1.34 µs. | LN 16-bit DEST, cw == 1, crt == 1, no W-tail member (inexpressible otherwise: cb_partial is stat-major, and tail padding would enter T). REC1 / NOBAR options were flat and were not graduated. |
| bulk_tail MERGE_RUNS: bank-contiguous runs merge, so a lane is 2 plain-write packets instead of 3 scatters | TRANSPORT | **WIN, graduated** | 14.751 / 15.087 → 14.261 / 14.615. LN fp32 640×32 −3.1 %. Measured null or worse: 3-page caps, near-first, fabric multicast (+0.23 µs), far-all-first (−0.09, flat). | Everywhere the walk changes. It is compiled in only where it changes a packet: always-on measured +0.67 µs (+2.4 %) on RMS 640×384 through codegen alone. |
| stats_round PROG_GATHER: each hub multicasts a per-slot stats-ready count, and workers place each slot as it lands | OVERLAP | **WIN, graduated** | 14.731 / 15.082 → 14.481 / 14.768. All 4 loose cases win (LN fp32 −0.40, RMS −0.17 / −0.13). Measured flat: NOFENCE, FAR_FIRST / DONE_LATE / STATS_EARLY, 2.5 KB packets. Regression: LAST_REMOTE (+0.19). | everywhere |
| reader_prefix: the scaler and the γ/β loads move to the idle writer (direct row-0 reads into the CB page). Zeroing is done with one zero-engine tile plus 4 KB local copies. | OVERLAP (local DM) | **NULL standalone; kept as the stats round's overlap partner** | Full 14.741 / 15.085 → 14.778 / 15.132 (flat). NO_STATS_WAIT 13.238 / 14.833 → 10.828 / 11.081 (−2.4 / −3.8). The reader reaches the stats wait at 1.84 instead of 5.61 µs. | everywhere, bit-identical (56 golden cells dump-compared). It is kept because the gather-first path below needs the reader free early; no separate leave-one-out number is claimed. |
| **gather_first** (wave 2): send RAW x over the fabric from kernel start, in parallel with the stats round. It lands in the peers' worker `cb_x`. A (fwd, 1) notifier port wakes each remote slice's 20 workers with one multicast. Every chip normalizes all G slices locally: the combine runs before x lands, and only the normalize waits for x. Every output page is written locally. | OVERLAP (T3 restructure) | **WIN, graduated** | 12.205 / 12.512 → **9.285 / 9.857**. Output bit-identical to the live op on all 4 chips. Intermediate versions: 1-tile packets 15.29; 4-tile scatter + notifier 11.12; plus a shift pick from the gathered means 10.95; plus combine-before-x 9.42; plus rectangle blocks / one multicast 9.28. | LN 16-bit DEST, k == 1, gather_tiles == 1, interleaved and aligned, 4-chip 2D ring with the stats far route, L ≥ 2, G·active ≤ workers, R ≥ L. Each condition is a structural requirement of the implementation (notifier = (fwd, 1) port, rectangles per slice, one tile per worker). Every other cell keeps the normalize-then-gather path. Guards are flat. Wide shapes are untested; every chip normalizes G× the tiles there. |
| tail_v2 (wave 2): (A) no up-front own_ready wait under staging. The LANE_BLOCK lanes had left an all-direct port waiting for the own DRAM write, a bug. (FLUSH) staging writes are flushed, not acked, before the increments. (PREWALK) direct-packet descriptors are written before the data wait. | TRANSPORT / OVERLAP | **WIN, graduated** | 12.208 / 12.504 → 10.750 / 11.035 (alone). LN fp32 640×32 15.527 → 13.935. RMS 640×384 / case 3 flat. | Everywhere. PREWALK is compiled only where direct staging is on: always-on measured +0.53 µs on RMS 640×384 through codegen. On the target, gather_first supersedes it (the target no longer stages an own entry). |
| stats_round_v2 (wave 2): fence-free stats, flushed record increments, half-slot sends, smaller packets, CPU record placement | TRANSPORT | **NULL** | Best 12.183 / 12.500 vs 12.208 / 12.517 (flat). HALVES +0.28, 1280 B packets +0.29, CPU_PLACE +1.0 (regressions). Even a 128 B slot would still expose ~2.08 µs: fixed fabric / NoC latency plus the hand-off. A fabric packet cannot carry a NoC multicast write (router `ASSERT(false)` on `NOC_MULTICAST_WRITE`). bf16 records are lossless only on the target, so they were not built. | — |

### Graduated
- Commits `a75ab5efe01` (wave 1: comb_norm_chain + FUSED16 + MERGE_RUNS + PROG_GATHER + reader_prefix) and `141da6dcc7d`
  (wave 2: gather_first + tail_v2). Merge conflict: PROG_GATHER's progressive reader gather was kept and comb_norm_chain's
  "split push" was dropped. The split push was measured at 0.07 µs, inside noise.
- No dual paths were added beyond the earned exceptions above. The R1 16-bit combine chain (`LnCombTerms16` / `LnCombFinalize16`) stays
  only for cw > 1, where the one-pass body is not implemented. The normalize-then-gather bulk stays for every cell outside the gather_first
  requirements. Both are feasibility limits, not perf allow-lists.
- **Whole op on the target (harness, 5 exp, final HEAD): 14.744 / 15.103 → 9.284 / 9.859 µs (−5.46 / −5.24, −37 %;
  `ccl_perf compare`: win, noise 0.05).** By wave: 14.744 / 15.103 → 12.206 / 12.518 → 9.280 / 9.905. The spread grew 0.36 → 0.57 µs
  (the far-direction ports carry near + far raw traffic).
- Perf-guarded test (target): harness baseline 25580 / 25957 ns → 9284 / 9859 ns.

### Guard set / regression check
- Golden: all **1544** baseline-passing tests were re-run on `141da6dcc7d` in 16 chunks with `eval_test_runner.sh`: 1544 passed,
  and `eval.regression --only-present` was clean on every chunk.
- All perf loose cases (harness, 5 exp, start of round → final, fastest / slowest µs):
  - **target 14.744 / 15.103 → 9.280 / 9.905**
  - LN fp32 640×32: 16.455 / 16.695 (Perf 1 end) → 13.903 / 14.158
  - RMS 640×384: 28.070 / 28.447 → 27.959 / 28.292 (flat)
  - case 3 (640×384): 35.435 / 36.010 → 35.408 / 35.983 (flat)

### Remaining headroom (final zones, late chip)
- Stats seen ~5.9 µs. Raw slices land at 6.0 / 7.6 / 7.95 µs. The last page is written at 9.36 µs.
- The far-direction ports carry near + far raw traffic, about twice the bytes of the other direction. Relaying half of the far slice through the
  other direction is the next lever (not built).
- The stats round is ~2 µs of fixed fabric / NoC latency (stats_round_v2). Only payload size is left there (≤ 0.22 µs for a half slot).

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| eltwise_chain `SfpuRowSum` + `LnCombFinalize16` + the `ln_normalize` chain (`UnaryBcast` + FPU γ/β) | capability | No element fuses a row sum with its column broadcast. `sfpu_reduce` writes column 0 only, and the LLK SFPU broadcast reads a stored column 0, so d / rstd force a pack + CB round trip + broadcast before the normalize. | 14743 | 13281 | all_gather_rms_norm_compute.cpp:235 (cnc_body), :1317 (ln_cnc) |
| eltwise_chain CopyTile + SfpuRowSum + MulScalarElem, then `unary_bcast`, then CopyTile×2 + SubBinary + Square + SfpuRowSum | capability | No helper computes a row mean AND the row sum of squared deviations from that mean (column-broadcast in DEST) in one DEST window. The helper chain must pack K to L1 and unpack it again for T. | 14748 (helper-only reorder: 14420) | 14261 | all_gather_rms_norm_compute.cpp:569 (LnLocalStats16), :938 (call site) |
| `noc.async_write_zeros` per gather tile (dataflow zero engine) | capability | The zero helper issues 512 B requests (~40 RISC cycles each) and has no "zero one tile, replicate by local copy" mode. It also shares `write_zeros_l1_barrier` with reads, so zeroing after DRAM reads waits for them. | part 0.72 µs (whole op flat) | part 0.38 µs | all_gather_rms_norm_reader.cpp:208 |
| kernel_lib mcast pipe Flag protocol (linked payload + flag) | capability | The linked flag is one-shot. There is no counted variant (value i + 1 after slot i), so a consumer cannot consume a multi-slot multicast progressively. The count was written by hand following the Flag protocol. | 14731 | 14481 | all_gather_rms_norm_port_reader.cpp:203 |
| no helper (fabric per-tile scatter to different destination cores over two routes; arrival counter → notifier multicast wake) | capability | No fabric helper scatters a packet's chunks into several worker cores' CBs on the peer, or turns a fabric arrival counter into a NoC multicast wake-up of a core rectangle. | 12205 | 9285 | all_gather_rms_norm_port_sender.cpp:98, :322; all_gather_rms_norm_port_reader.cpp:31 |
| eltwise_chain one-hot column pick + split combine / normalize across a CB wait (gather_first remote slices) | capability | No element picks column j of a gathered tile by a one-hot mask, exactly, and nothing keeps an fp32 value in 16-bit DEST across a CB wait (stored as two raw 16-bit halves). | (in the gather_first row above) | (in the gather_first row above) | all_gather_rms_norm_compute.cpp:243, :361 |

- Summary: **all 8 ideas measured (two waves). 6 graduated (5 wins plus reader_prefix as an overlap partner, null alone), 2 null
  (reader_prefix standalone, stats_round_v2). Target −37 % (14.74 → 9.28 µs fastest chip). Golden 1544/1544, no guard regressed.**
- Artifacts: `perf_experiments/{coordinator_round2_p2, comb_norm_chain, local_stats_records, bulk_tail, stats_round_p2,
  reader_prefix, gather_first, stats_round_v2, tail_v2}/` (raw > 400 KB logs replaced by `.summary` greps), and harnesses under
  `tests/ttnn/unit_tests/operations/all_gather_rms_norm/perf_experiments/`.
