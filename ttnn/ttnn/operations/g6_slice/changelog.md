# Changelog: g6_slice

## Phase 0 — Core Implementation
- **Date**: 2026-11-27
- **What was done**: Initial implementation via incremental pipeline (planner → implementer → verifier). One `generic_op` program per call: reader (NCRISC/NoC0) → `cb_slice_pages` → writer (BRISC/NoC1), no compute kernel; three host-selected regimes (`page_copy`, `row_runs`, `col_realign`); contiguous output-page ranges over the full grid; begins as runtime args so one compiled program serves every begin.
- **SUPPORTED at Phase 0**: dtype=[bfloat16], layout=[TILE], memory_config=[dram_interleaved], alignment=[tile_aligned, w_non_aligned, h_non_aligned], rank=[2, 3, 4], begins_source=[host_list], step_mode=[unit_step]; EXCLUSIONS=[]
- **Accuracy achieved**: PCC=1.0, max_abs_err=0, rms_err=0, max ULP=0, got/true ratio ≡ 1 (bit copy) — measured on 5 shapes covering all three regimes via `test_g6_slice_precision_baseline.py`
- **Golden suite at Phase 0**: 881 supported_pass / 449 xfail_expected / 0 supported_fail / 0 xpass_drift / 0 xfail_wrong_mode, 1349 collected (per `verifier_report.json`; run with `EVAL_CAPTURE_L1=0`, see `verification_report.md` Harness findings)
- **Perf at Phase 0** (Blackhole, 110 cores, 1350 MHz, same session): flagged case 703 2669.6 µs (1.078 × the 2475.8 µs roofline; 1.20 × faster than stock `ttnn.slice` in a same-session pair); 587 (single row) 6.9 µs, ~3 × slower than stock
- **Issues encountered** (verifier fixes):
  - Tile-derived quantities were derived twice (plan and descriptor, with a second `tile = 32` literal); now one source in `_plan()`.
  - `cb_slice_pages` allocated a second slot that is never live when each core holds a single block; depth is now `min(CB_DEPTH, num_blocks_max)`.
  - The kernels' run-list build (~710 cycles each) ran outside every profiler zone (BB-21); added `G6_SETUP`.
  - A host `input_tensor` failed deep in planning; now a structural `ValueError`.
  - The default golden runner (`EVAL_CAPTURE_L1=1`) disables the program cache, so the `Qwen703_trace` loose case fails for any implementation and leaves the device in trace capture for the rest of the run — reported as a harness issue, not an op defect.
- **Tests added**: `test_g6_slice_precision_baseline.py`; in `test_g6_slice.py`: `col_realign` with several blocks per core, single-block CB depth, host-tensor refusal (acceptance tests `test_g6_slice.py`, `test_g6_slice_debug.py`, `test_g6_slice_perf_knobs.py` from the implementer)

## Refinement 1 — ROW_MAJOR layout (`stick_copy`)
- Date: 2026-11-28
- What was done: `ttnn.ROW_MAJOR_LAYOUT` added to `SUPPORTED["layout"]` through the `stick_copy` regime, native in the existing reader and writer (no tilize/untilize, no second program). Reused: the same `out_page` axis (pages = sticks), the `OutPageWalk` (wt = 1, ht = sticks per image), the full-grid `split_work_to_cores(row_wise=True)` contiguous split, `cb_slice_pages`, the one-handshake-per-block reader/writer and the `block_pages` / `cb_depth` knobs. Added: CT flag `STICKS` (compiled out of every TILE program; TILE CT/RT layout only grew by trailing args), per stick one read of exactly the selected `M[-1]·es` bytes at byte `b[-1]·es` of its input stick, landing in a 64-B-multiple slot at the source offset mod the NoC read alignment (`stick_read_land`), a RISC slide-down (`shift_bytes_down`) only when the byte begin is not 16-B aligned, one write per output stick. Everything is in bytes with `es = x.element_size()`, so Refinement 4's int32/uint32 are a declaration. New knob `STICK_BLOCK_BYTES_CAP` (sticks per block = cap // slot, single source); default 16 KB, measured best or tied in one session over 4 KB…64 KB and the L1 bound. TileGeometry / col-realign static_asserts no longer fire for non-tile page sizes in compiled-out branches.
- Perf (BH, 110 cores, same session, device kernel ns): c714 (1×4096×2560 out, 5120-B sticks) 101.4 µs vs stock `ttnn.slice` 105.6 µs; 64-B sticks (64×4096 sticks) 558 µs vs stock 642 µs (request-rate bound); c713 (48 sticks) 3.3 µs ≈ stock 3.2 µs.
- Accuracy achieved: bit-exact on every shape (helpers.TOLERANCES bf16 = exact).
- Golden test progress: all 190 bf16 ROW_MAJOR dram_interleaved cells pass (+ 703/587/795 TILE representatives: 193 passed, 1 xfailed = the RM `l1_interleaved` cell, Refinement 2); loose cases 13 passed / 7 xfailed; unit suite 54 + 12 pass.
- Issues encountered: a `--precompile` golden run over `-k "... or Qwen587"` hung in the precompile *collect* pass on loose case `Qwen587_nan_inf` (every worker core in reset, no kernel running); the same loose cases run green without precompile — a harness collect-pass interaction, not the op.
- Tests added: `test_g6_slice_layout_matrix.py` (TILE and RM × 8 matrix shapes, 10 stick-path cases incl. realigned byte begins, short/long sticks, rank 2/4, multi-block cores, full-grid spread); `test_g6_slice_stick_perf.py` (profile probe: block-cap arms + stock).

## Refinement 1b — ROW_MAJOR layout (`stick_copy`) (debug: fix gate violations)
- Date: 2026-11-28
- What was done: Diagnosed the gate failure ("golden responsible cells 0/1071"). It was not caused by the op. The Refinement 1 golden run aborted in the runner's precompile collect pass: `test_op_loose[Qwen703_trace]` began a trace capture under NO_DISPATCH, the pytest process segfaulted, and the board was left unreadable (`Read 0xffffffff over PCIe ID 1: the board should be reset`). Every one of the 1349 tests ERRORed (PASSED=0). The harness fix is commit 07a02a69698 (`tests/plugins/up_front_collect.py` refuses trace/graph capture inside the collect window). No op, kernel or SUPPORTED change was needed.
- Accuracy achieved: bit-exact (unchanged from Refinement 1).
- Golden test progress (re-run with `--precompile`, `EVAL_CAPTURE_L1=0`): `Qwen703_trace` / `Qwen703_repeat` / `Qwen587_nan_inf` + ROW_MAJOR dram_interleaved Qwen71x cells: 10/10 passed. All loose cases + `test_regression.py`: 32 passed, 7 xfailed (device_tensor / L1 placements = Refinement 2), 0 failed, no hang.
- Issues encountered: None beyond the harness collect-pass trace hang above.
- Tests added: None.

## Refinement 2 — L1 placements and device-resident begins
- Date: 2026-11-28
- What was done: `"l1_interleaved"` and `"l1_width_sharded"` added to `SUPPORTED["memory_config"]`, `"device_tensor"` to `SUPPORTED["begins_source"]`; EXCLUSIONS gains `{l1_width_sharded, ROW_MAJOR}` (a width-sharded RM page is a shard-width row segment, not a stick; no production case). Reused: the same reader/writer, `OutPageWalk`, run lists, `cb_slice_pages` and all three tile regimes plus `stick_copy`. Added:
  - `l1_interleaved`: no kernel change (accessors); `_plan()` now charges `out_l1_bytes_per_core = ceil(total_out_pages / num_l1_banks) × aligned_page_bytes` against the BB-05 budget.
  - `shard_gather` (CT `SHARDED`): core set = output shard owners (34 of 36 cores for 1153), one block = the whole output shard (depth 1). The walk width is the shard width, starting at output column `col_base = k·shard_wt`; padding columns of a partial last shard are skipped. Source tiles in the core's own x shard are read in place from `cb_x_shard` (CB on x's shard via `cb_descriptor_from_sharded_tensor`), other shards' tiles (column begin crossing shards, `col_realign`'s right tile) through the sharded accessor; the writer stores into `cb_out_shard` (CB on out's shard). Both CBs are rebound with `set_buffer_from_cb` on a plan-cache hit.
  - `device_begin_copy` (CT `DEVICE_BEGIN`): a reader prologue reads the `starts` page into `cb_slice_pages` slot 0 and adds `min(idx // 32, (N_sd − L) // 32)` begin quanta (pages, or for ROW_MAJOR last dim `32·es` bytes of the stick) to the walk; the `starts` address is a patched common RT arg, `ends` is never read, the clamp keeps every read inside x. Works for every dim and for ROW_MAJOR.
  - All new paths are `if constexpr`-compiled out of DRAM host-list programs (the page_copy hot loop is byte-identical in codegen intent: `src_addr` folds to `x.get_noc_addr`, `col_base` to 0), so 703 is not re-measured here.
- Accuracy achieved: bit-exact (PCC=1.0, relative RMS=0) on every shape — 12 l1_interleaved cells, 7 width-sharded scenarios, 6 device-form scenarios + clamp.
- Golden test progress: targeted slice (`EVAL_CAPTURE_L1=0 --precompile`, `-k "l1_interleaved or l1_width_sharded or device_tensor or test_op_loose or test_regression or Qwen1891- or Qwen1189-"`): 67 passed, 3 xfailed (the 2 bfloat8_b l1_interleaved cells = Refinement 4, and the strided rule case), 0 failed, 0 XPASS. Covers the 22 bf16 TILE l1_interleaved cells, the RM l1_interleaved cell (1936), 2 width-sharded + `new_tensor`, 2 device-form cells + 5 device-form loose cases (incl. `trace_begin`). Unit dir: 144 passed.
- Issues encountered: None.
- Tests added: `test_g6_slice_placements.py` (l1_interleaved production cells; width-sharded: production cells, column begin inside a shard / across shards (remote reads) / inside a tile (`col_realign`), row begin inside a tile, partial last output shard, new-tensor check, core-set check; device form on the row dim, last dim, a leading dim, ROW_MAJOR rows and last dim, and a begin beyond the clamp).

## Refinement 3 — Speed up the perf-flagged profile (case 703)
- Date: 2026-11-28
- What was done: the three named master.md levers built as live knobs in the shared reader/writer (single source in `g6_slice.py`, all in the plan-cache key), each defaulted to the previous behaviour:
  - `trid_double_issue` (`READ_TRIDS = T`, CT `read_trids`): reader ring tags block k with id `(k % T) + 1` and retires only the oldest block with `dataflow_kernel_lib::async_read_barrier_with_trid`; block k lands `in_flight` slots past the lagging CB write pointer (hand-wrapped), reserving `in_flight + 1` blocks; `cb_slice_pages` deepens to `T + 1`. Gated off for `col_realign` (one-block right scratch) and where a block's reads exceed the per-id counter (255). Stick / column realign moved into a shared `finish_block` run when a block retires.
  - `bank_stagger` (`BANK_STAGGER_STRIDE`, CT `STAGGER`, RT `rot`): core k issues each block starting at page `(k·stride) % block_pages` and wraps — landing slots unchanged; the writer twin rotates its stores the same way (`Pos` cursor struct).
  - `noc_placement` (`SPLIT_ROW_WISE`, `SWAP_NOCS`): core ordering of the contiguous ranges and per-stream NoC choice.
  - Reused: the whole per-page fetch/store bodies, `OutPageWalk`, run lists, CB, work split. Added: per-page lambdas `fetch_page`/`store_page` so a block can be issued in rotated order, the trid branch, three host knobs.
- Perf (BH, 110 cores, 1350 MHz, same session, device kernel ns, 2 reps each): 703 base 2540.6/2543.1 µs; trid2 2534/2536, trid3 2537/2533, trid4 2532/2538, stagger1 2539/2543, stagger5 2541/2540, colwise 2542/2536, trid3+stagger1 2532/2537 — all within ±0.4 % (noise); swapnoc 3296/3303 (+30 %). Ablation: reads only 1440 µs, writes only 1855 µs, both 2540 µs → 449 GB/s combined, 1.026× the 2475.8 µs roofline: DRAM-bandwidth bound, no headroom outside the noise band. Defaults left at the trivial values.
- Guard set old vs new kernels (same session): 703 2542→2535, 795 1274→1270, 730 21.9→21.9, 587 6.6–6.7→6.7–7.1, 1175 10.2–10.5→10.2–10.5, 1112 375–376→373–376, c714 RM 101.8→102.1, RM realign 154.4→154.3, l1_interleaved 5.4→5.2 µs — no regression.
- Accuracy achieved: bit-exact (PCC=1.0, relative RMS=0) on every arm × 10 shapes (page_copy, narrow last column, row_runs single row / wide, rows-in-tile, RM aligned + realigned sticks, l1_interleaved).
- Golden test progress: targeted slice `-k "Qwen703 or device_tensor or l1_width_sharded or Qwen795 or Qwen587 or Qwen714"` 20/20 passed (incl. 703 trace/repeat loose cases); unit dir files test_g6_slice / placements / layout_matrix / debug 111/111 passed.
- Issues encountered: a `% read_trids` in the discarded `if constexpr` branch tripped `-Werror=div-by-zero` (kernel_main is not a template) — fixed with a never-zero `ring` constant.
- Tests added: `test_g6_slice_r3_levers.py` (lever arms × guard shapes, bit-exact; same-session A/B under `--profile`, env `G6_R3_CASES` / `G6_R3_ARMS` / `G6_R3_REPS`).

## Refinement 4 — Element formats: float32, int32, uint32, bfloat8_b, bfloat4_b
- Date: 2026-11-28
- What was done: `SUPPORTED["dtype"]` widened to bfloat16, float32, int32, uint32, bfloat8_b, bfloat4_b; every value moves in x's own storage format (no compute kernel, no conversion anywhere — int32/uint32 never touch a float path).
  - Reused: the 32-bit TILE regimes (`page_copy` / `row_runs` / `col_realign` / narrow last column, 64-B face rows from `page_bytes = 4096`, `copy_tile_column<…, uint32_t>`) and the `stick_copy` ROW_MAJOR path (byte-sized sticks) unchanged; `cb_right_col_tile` as the second-input-tile scratch; the whole-page writer path; shard_gather / l1_interleaved / device_begin_copy unchanged.
  - Fixed: block-format `page_copy` did not compile (1088 / 576-B pages) — `TileGeometry` is now instantiated with the real page size only when the program builds tile runs (`ROW_RUNS || LEFT_HALF_LAST_COL`), in reader and writer.
  - Added: native `block_rows` regime (block format, row begin / height not tile-aligned, column-aligned): the reader fetches the whole upper input tile into the page slot and, only when the output tile draws from it, the whole tile below into `cb_right_col_tile`; `BlockTileRows::realign` (g6_slice_runs.hpp) re-composes the rows in place — each row = 2 face rows, each with its own shared-exponent byte (64 exponent bytes, then mantissas, face by face) — so a row shift is bit-exact, never requantized. Writer stores whole pages. Reader CT arg 31 `BLOCK_ROWS`; trids gated off for it (one-block scratch), like col_realign.
  - EXCLUSIONS: `{bfloat8_b | bfloat4_b, w_non_aligned}` — a column begin/width not a multiple of 32 splits or re-pairs the 16-element shared-exponent groups (requantizing); no production case has one. (A begin that is a multiple of 16 but not 32 could be done by moving whole face rows across column halves — the natural next lever if a case ever needs it.)
- Accuracy achieved: bit-exact (32-bit formats: PCC=1.0, relative RMS=0) and within one block step for bfloat8_b / bfloat4_b (rendered-input comparison; block_rows moves raw bits so it is exact w.r.t. the input tiles) on every shape of test_g6_slice_formats.py.
- Golden test progress: targeted slice (all 225 non-bf16 cells: 98 float32 TILE, 110 int32 RM, 11 uint32 RM, 4 bfloat4_b DRAM, 2 bfloat8_b l1_interleaved + bf16 representatives 587/1153/189) 237/237 passed. Unit dir 314/314 passed (incl. the new file).
- Issues encountered: None beyond the block-format compile fix above.
- Tests added: `test_g6_slice_formats.py` (production cells per format class; 32-bit TILE × every regime × fp32/int32/uint32; block formats × page_copy + five block_rows shapes (two-tile, partial height, row 31, upper-tile-only, lead dims + column begin) × DRAM/L1; 32-bit ROW_MAJOR; width-sharded fp32/int32/bfp8/bfp4 incl. block_rows on a shard; device-tensor begins; the block w_non_aligned exclusion).

## Refinement 5 — Second perf pass on the flagged profile (case 703)
- Date: 2026-11-28
- What was done: re-measured 703 at 2538 µs (no regression from Refinements 1/2/4; same as Refinement 3's 2540 µs). Implemented the bank-affine core assignment (master.md `read_coalescing`, "bank affinity") as a live knob, on both halves: `_bank_segments()` re-reads each core's split range in bank-major page order (≤ 2 bank segments per core, the second start decomposed on the host); reader and writer walk it through `g6_slice::SegmentedWalk<W, STRIDE>` (stride = DRAM bank count; `UnsegmentedWalk` keeps the plain walk when off). Two sub-knobs: `AFFINE_COALESCE` (whole-page programs fetch/store a run of consecutive slots of one bank in one NoC transfer — reader runs end at a tile-row change, writer runs span the block) and `AFFINE_SPREAD_CORES` (bank groups interspersed over the grid vs on consecutive cores). Applies to DRAM-interleaved tile programs with host-list begins; disables bank_stagger when on. Reused: OutPageWalk, Pos, fetch_page/store_page, split_work_to_cores counts. Added: SegmentedWalk/UnsegmentedWalk, `_bank_segments`, 3 CT args per kernel, 5/4 RT args per core when on.
- Measurements (BH, 110 cores, same session, device kernel ns): 703 contiguous 2539 µs; affinity grouped 4831 (coalesced) / 5053 (per page); spread 3722 (coalesced) / 3334 (per page); spread + CB depth 4 3334, + trid ×3 3570, block 8 × depth 8 3236. 795: 1268 vs 2423–2526 grouped. Every affinity arm loses ≥ 27 %, and deeper in-flight work does not recover it, so the loss is the bank→core traffic pattern, not per-core latency. `BANK_AFFINITY=False` (byte-identical default); its sub-knobs default to the best affine setting (spread, per page). 703 stays at 1.025× its 2475.8 µs DRAM roofline — inside the noise band (Refinement 3's `/perf-ceiling-dm` evidence: reads and writes overlap at 449 GB/s).
- Guard set at default (same session): 703 2541, 795 1273 (was 1268), 730 21.8, 587 6.7, 1175 10.5, 1112 376, rows_in_tile 288, RM c714 102, RM realign 155, l1_interleaved 5.7 µs — unchanged.
- Accuracy achieved: bit-exact (PCC=1.0, relative RMS=0) on every affinity arm: c730, c587, c1112, rows_in_tile, col_realign, ragged (897 pages), float32 pages, bfloat8_b pages and rows, 703, 795.
- Golden test progress: targeted slice 8/8 (Qwen703, Qwen703_repeat, Qwen730, Qwen795, Qwen1703, loose variants); unit regression net 214/214.
- Issues encountered: the lever is a structural loss on this board (see Measurements). Next would be a NoC trace (tt-npe) of the affine arm to see whether a DRAM endpoint's link saturates; not done because 703's own ceiling leaves ≤ 2.5 %.
- Tests added: `tests/ttnn/unit_tests/operations/g6_slice/test_g6_slice_r5_affinity.py` (bit-exact affinity net by default; perf arms via G6_R5_CASES / G6_R5_ARMS).

## Perf 1 — fixed-cost tournament on the small-cell loss groups (A–E), flagged 703 as guard
- Date: 2026-11-29. Board: Blackhole p150b, 1350 MHz, 110 workers, chip 0. Start: b074c10ca05.
- Measurement: the meta bench (`generated/meta/g6_slice/bench/bench_cases.py`, suite runner + reference check, 12
  launches), DEVICE KERNEL DURATION [ns], median of launches 2..12, **summed over the programs of a launch**.
  Every production case was swept in one process per chunk (`p1/sweep.sh`, `sweep_parse.py`), and new and stock
  ran in the same session. Stock `ttnn.slice` was treated as a black box only.
- Disagreements with the operator findings (I followed my own measurement):
  - **Stock program count.** Stock runs some TILE row-shift cells as 3 programs (untilize + ROW_MAJOR slice +
    tilize). `bench/median.py` keeps only the `Slice` row, so it understates stock there. Example: w1390 reads
    4.5 µs through median.py, but stock is 52.8 µs with all programs counted.
  - **Starting loss count.** Same-session stock vs the starting op (zones already off) gives 149 losses of 1308
    host-list cells, not 556. That count is after the zones-off build (graduation 1 below); the zoned starting
    build was not swept over every cell.
  - **The unmeasured prologue gap.** The operator's "~500 cycles/RISC of prologue" is not prologue. Measured on
    a1478, args plus accessor cost 30 ns in total. The rest is the read→CB→write chain itself, i.e. the
    reader/writer handshake plus two NoC round trips.

### Measured breakdown (step 1)
- **Ablation ladder on a1478** (1 page, 1 core, zones off; early returns that keep the sync):
  - empty kernels: 19 ns
  - plus args and TensorAccessor: 30
  - plus the device run-list build: 476
  - full kernel: 1465 (zones on: 1648); stock: 744
- **Stage costs.** Zones cost ~183 ns per launch on a1478 and 240 ns on c857. The run-list build (G6_SETUP) took
  300–830 ns per RISC: a1478 833/619, d1929 408/455, b1160 301/323, d1474 494/501 ns (BRISC/NCRISC).
- **L1 congestion on e12.** On e12 (19 pages per core, ONE block) reads and writes never overlap on a core:
  the writer CB_WAIT is 5.5 µs, and all 110 cores read, then all write, so the L1 banks congest.
- **Ranked bottleneck.** (1) Zones in the timed build; (2) the device run-list build; (3) the two-kernel
  handshake chain on 1–8-page cores; (4) L1 single-block congestion. The roofline (3–13 ns for A–C) is
  irrelevant: everything above is fixed cost.

### Portfolio and verdicts (one perf-part-optimizer each, `perf_experiments/<slug>/`)
| idea | verdict | key measured ns (before → after; stock) | domain |
|---|---|---|---|
| zones out of the timed build (mine; G6_ZONE, define G6_ZONES) | WIN, graduated | a1478 1648→1465, c857 1018→778 (912), c908 1081→819 (968), b1160 1487→1231 | every program |
| whole_page: row offset 0 → whole tiles; narrow last column moved whole | WIN, graduated with a carve-out | a1478 1475→720 (738), b1160 1231→857 (936), d1474 4280→3069 (3195), w1153 1741→1041 | 16/32-bit TILE, tile-aligned begins |
| shift_runs: run lists off the device; merged reads, 64-B aligned writes | WIN, graduated (host RT variant) | 77 row-shift cells 0.651x geomean (CT variant 0.619x); w1390 10187→6685; w191 1427→941 | every run-list program |
| block_pipeline: blocks sized for read/write overlap | WIN on L1, graduated; NULL on DRAM | e12 7847→3687 (stock 6804); w13 7132→3671 (6868) | L1-interleaved |
| lean_tiny: one fused kernel per core with ≤ 8 pages; NoC auto; L1 owner core | WIN, graduated | a1478 720→638 (743), a1941 593→250 (612), b1454 803→646 (827), c857 778→686 (904), d1929 1189→335 (1339) | page_copy / stick_copy, interleaved, host-list |
| core_split: fewer cores / pages-per-core floor / core order | NULL | full grid best: d1929 whole-page 1199 at 110 cores vs 1225 at 64 vs 1519 at 16; w1390 10212 at 110 vs 94127 at 2 | — |
| l1_addr: incremental bank math, stateful NoC issue | NULL | e12 7685 base / 7850 incremental / 7933 raw issue. Divide-by-110 is a mul-high (26 cycles/page); e12's spread is L1 read completion, not issue | — |

### What graduated (one commit each), with domain and carve-outs
1. **Zones gated** (0a25a44dfe3). `G6_ZONE(...)` compiles in only with `G6_ZONES` (`ZONES = True` or env
   `G6_SLICE_ZONES=1`). The instrumentation is permanent and extended to every new path (G6_LEAN_*).
2. **whole_page** (9dee9c199c3).
   - *Domain:* every 16/32-bit TILE selection with tile-aligned row and column begins. Rows and columns past
     the logical end land in output padding, as the contract already allowed.
   - *Carve-out (measured):* whole_page is skipped when it would add more than 192 KiB or 1/32 of the program's
     bytes (DRAM), or more than 512 KiB (L1). Unguarded, it measured w710 11967→23797, w709 7779→11420, and
     1390-class H=1 cells 10185→19285.
   - *Result:* 149 of 185 affected cells take it, at 0.755x geomean.
3. **shift_runs** (7be43b4ce6f compile-time lists, then afadebb463e host RT lists).
   - *Change:* the device build is deleted. The host builds the lists (`_run_lists` in the descriptor) and packs
     them as common runtime args (reader slot 9, writer slot 3). Reads merge over junk gaps ≤ 496 B; writes
     widen to 64 B.
   - *Why the CT variant was replaced:* it compiled one program per in-tile offset, which op_design rejects
     ("begins baked into CT args") and `test_one_program_for_two_begins` pins. The cost of the RT choice is
     ~5% on those cells: 0.651x vs 0.619x geomean.
   - *Carve-outs:* none.
4. **block_pipeline** (b5224af2da3).
   - *Rule:* block = min(cap, max(3, round(core_pages / 6))) on L1-interleaved programs.
   - *Carve-out (measured):* DRAM keeps the plain block; smaller blocks regressed p1333 1.13x, p942 1.10x and
     p1328 1.10x. Width-sharded keeps one shard per block by construction.
   - *Dropped:* the 2–3-page trid / no-flush sub-variant (−3%, inside noise).
5. **lean** (7e2a7d085cb, then 9a3e48c3749).
   - *Change:* new `kernels/g6_slice_lean.cpp`. Cores with ≤ 8 whole pages run one fused kernel. One NoC is
     used when there are ≤ 2 cores and ≤ 16 KB per core; otherwise writes go on NoC1 in dynamic-NoC mode.
     For L1-interleaved output, each page is read straight into its owner core's output slot (bank→core table
     from `ttnn._ttnn.reports.get_buffer_pages`; no allocator binding exists).
   - *Carve-out 1 (measured, found by the whole-op sweep):* 16 KB per core for one NoC. 1429/900 (2 × one
     32-KB int32 stick) measured 1939 on one NoC vs 1663 split (1716 before Perf 1).
   - *Carve-out 2:* a narrow last column that whole_page's guard kept on face-half runs stays two-kernel.
   - *Not graduated:* per-page streaming (mixed ±5%) and hand-written bank math (flat).

### Whole-op result (same session; all 1310 production cells; every reference check passed)
- **1308 host-list cells vs stock:**
  - Start (zones-off build): 149 losses (104 below 0.95); geomean speedup 1.244.
  - Now: **1269 wins, 39 losses**, 0 below 0.95 and 4 below 0.97; geomean speedup **1.381**.
- **The 2 device-tensor cells** have no stock comparator (the stock bench refuses them).
- **New/start geomean 0.901.** No cell is more than 5% slower than at the start.
- **Remaining losses** (stock/new): 623 0.965, 1895 0.965, 647 0.969, 625 0.970, 1860 0.973, 1968 0.974, …,
  1169 0.995.
  - 37 of the 39 are unchanged vs the start (DRAM page_copy, 3–7 pages per core; families
    (x,1,4096,256)→(1,1,4096,192), (x,12,128,128)→(3|4|13,…), (1,100|128|129,·)→(·,2560|2048)).
  - No idea of this round moved them; core_split and DRAM block sizes were measured null or worse there.
  - They are the open item for a next round.
- **Golden:** 1348 passed, 1 xfailed (unchanged) after every graduation. Unit net
  (`tests/ttnn/unit_tests/operations/g6_slice/`): 341 passed. Four regime expectations in `test_g6_slice.py`
  were updated from row_runs to page_copy (the whole_page routing).
- **Guard:** g703 2535037 ns vs stock 2974128 (start 2535525–2538367). w1973 266310 (stock 330180), w827 153293
  (177292), w802 100025 (105742): all flat vs start.

### Bench numbers for the operator (new / stock, ns, same session)
| id | before (start, zones on) | after | stock (before session / after session) |
|---|---|---|---|
| a1478 | 1648 | 638 | 744 / 743 |
| b1160 | 1487 | 847 | 936 / 939 |
| c857 | 1018 | 686 | 912 / 904 |
| d1474 | 4165 | 2941 | 3195 / 3177 |
| e12 | 7844 (spread 6485–8013) | 3687 | 6794 / 6804 |
| g703 | 2538367 | 2535037 | 2972156 / 2974128 |

### Operator candidates
- **A, B, D (remove the device run-list build): graduated.** whole_page covers offset-0 cells and shift_runs
  (host-built runtime lists) covers true shifts. a1478 1648→638, b1160 1487→847, d1474 4165→2941;
  w1390 10187→6685.
- **A, B, C, D (zones out of the timed build): graduated,** as a define (the zones stay in source, off by
  default). a1478 1648→1465, c857 1018→778, b1160 1487→1231 (zones alone).
- **C (measure the stick prologue): graduated through zones off + lean.** The prologue is 30 ns; the gap was the
  zones plus the CB chain. c857 1018→686 (stock 904); all 193 C cells win (worst 1.052).
- **D (smaller core count): not graduated** — measured null (core_split). Fewer cores was slower on every D
  cell: d1929 whole-page 1199 at 110 cores vs 1225 at 64; d1474 2996 at 110 vs 3123 at 64. D went
  d1929 1608→335 and d1474 4280→2941 through whole_page + lean instead.
- **E (pair new vs stock first): graduated for L1** (block_pipeline): e12 7844→3687 vs stock 6804.
  - *DRAM, not graduated:* e917 50487 vs stock 50146 is a tie; block sizes regressed DRAM and the cell is
    DRAM-bound.
  - *e12 noise:* it came from single-block L1 congestion and is gone (launches now stable).

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| no helper covers this (kernel_lib dataflow page gather/scatter family) | capability | no helper reads N interleaved pages (TensorAccessor) into plain L1 scratch and writes them to another interleaved tensor from ONE RISC without a CB producer/consumer pair; nor one that reads an interleaved page straight into the local slot of an L1-interleaved output page (owner core) | 721 (two-kernel CB path, a1478); 593 (a1941) | 633 (a1478); 245 (a1941) | g6_slice_lean.cpp:62 (L1 owner), :79 / :89 (gather), :112 (scatter) |
| no helper covers this (byte-run gather/scatter from TensorAccessor pages) | capability | no helper issues a precomputed list of (src offset, dst offset, bytes) runs per page against a TensorAccessor with one address lookup per tile; pre-existing bypass, Perf 1 changed only where the lists come from (host runtime args, not a device build) | — (no helper) | w1390 10187 (device-built lists) → 6685 (host lists, merged/aligned) | g6_slice_reader.cpp issue_runs, g6_slice_writer.cpp issue_runs |

### Notes
- `perf_experiments/` has no `__init__.py`. `ttnn.operations` imports every module under a package, and scripts
  inside the experiment packages broke `import ttnn` for sibling runs twice during the round. To re-run an
  experiment, add the `__init__.py` back and set `BENCH_OP_MODULE`.
- **Sweep tools** (git-ignored, under `generated/meta/g6_slice/bench/p1/`): `sweep.sh`, `sweep_all.sh`,
  `sweep_parse.py`, `analyze_final.py`, `golden_chunks.sh`.
  - The device profiler holds ~1000 ops per process: use chunks of ≤ 75 cases for new and ≤ 20 for stock
    (3 programs per launch).

## Perf 2 — loss groups G1–G3 (DRAM page_copy), every cell vs stock in the same session
- Date: 2026-11-29. Board: Blackhole p150b, 1350 MHz, 110 workers, chip 0. Start: 76919a71a1b.
- Measurement: the meta bench (`generated/meta/g6_slice/bench/bench_cases.py`, suite runner + reference check, 12
  launches), DEVICE KERNEL DURATION [ns], median of launches 2..12. Sweeps: `bench/r02/sweep.sh` (one process per
  id list), `r02/sweep_pair.sh` (all 1310 production cells in chunks of 20, new then stock per chunk, same
  session), `r02/analyze.py`. Zones: `G6_SLICE_ZONES=1` + `r02/timeline.py` / `r02/percore.py`.
- Disagreements with the operator findings (I followed my own measurement):
  - Same-session stock vs the start, 3 interleaved runs of each of the 25 G1–G3 cells: only 1895 lost (1.009).
    1968, 958 (0.991) and 1157 (0.984) were within noise. Everything else was already ≤ 0.977.
  - The removable part on G2/G3 is **not** the per-core read-then-write serialization (candidate 1). Overlapping
    inside a core measured null both ways (below). The lever is the **write stream's NoC**.
  - `perf_instrumentation.hpp` / `MaybeDeviceZoneScope` do not exist in this tree. The op's permanent zones are
    `G6_ZONE` (compiled only with `G6_ZONES`); the new path reuses them unchanged on both NoC groups.

### Measured breakdown (step 1)
- **Cumulative ablation** (temporary defines that stub the NoC payload but keep every barrier/CB handshake; zones
  off; full / reads stubbed = write-only / writes stubbed = read-only / both stubbed):

  | cell | full | write-only | read-only | empty |
  |---|---|---|---|---|
  | 1063 (G1) | 1261 | 839 | 764 | 214 |
  | 1352 (G1) | 1292 | 824 | 1002 | 219 |
  | 1520 (G1) | 2648 | 1050 | 2048 | 219 |
  | 1157 (G2) | 3550 | 2676 | 2082 | 213 |
  | 1895 (G2) | 3439 | 2599 | 1995 | 213 |
  | 959 (G2) | 8463 | 6296 | 4492 | 214 |
  | 958 (G3) | 50440 | 34452 | 26852 | 301 |
  | 925 (G3) | 43439 | 29421 | 22744 | 298 |

- **Readings:**
  - On G2/G3 the **write stream is the slower half**: 958 writes alone run at 296 GB/s, reads alone at 380 GB/s.
    Reads and writes overlap only partly (958: 34.5 + 26.9 = 61.3 µs serial vs 50.4 full).
  - **Zoned 958** shows reads completing in a strong per-row gradient (row y=11 cores ≈ 4 µs, y=2 ≈ 37 µs),
    followed by a write-only tail on the late rows (38 → 51 µs).
  - **G1** is a latency chain: launch ≈ 210 ns, plus one read ≈ 550 ns, plus one write ≈ 625 ns.
    1520's reads hit 2 DRAM banks (input tile columns 0–1 of 8), so it is bank-bound.
- **Roofline** (DRAM bytes / 460.8 GB/s): 958 ≈ 44 µs (start 1.14×); 959 6.8 µs (1.24×); 1895 2.85 µs (1.2×).
- **Ranked:**
  1. G2/G3 write-stream throughput.
  2. G2/G3 incomplete per-core read/write overlap.
  3. G1 latency chain and kernel-start skew (≈ 200 ns), plus bank hot spots.

### Portfolio and verdicts (one perf-part-optimizer each, `perf_experiments/<slug>/`)
| idea | verdict | key measured ns (before → after; stock same session) | domain |
|---|---|---|---|
| `trid_overlap_lean`: all reads up front, one read trid per page group, write each group as it lands (one RISC); lean extended to G3 (≤ 32 pages) | NULL | 958 50256 → 50287–50690 (50525); 1325 28147 → 28698 (+2.0%); 1330 +2.6%; 942 +2.5%; 959 8659 → 8377 (−3.3%, edge); 1895 / 1968 / 1157 flat; guard 1162 5074 → 5203 (+2.5%). Lean-32 with one barrier: flat on G3 | — |
| `trid_overlap_rw`: same overlap in the reader/writer pair (per-trid push, writer waits per group) | NULL | 958 50412 → 50672 (g=2); 925 43227 → 43099; 1325 27840 → 28716–28830 (+3.1–3.6%); 959 8698 → 8441 (−3.0%, edge); 703 / 1355 flat. Zoned: the writer starts at 2.4 µs instead of 3.7 µs, but reads end no earlier; the overlap only reorders traffic under shared DRAM bandwidth | — |
| `write_noc_balance`: per-core NoC mix — a minority of cores read on NoC1 and write on NoC0 | **WIN, graduated** | all cores swapped: 958 74.8k (+47%). 1/3 swapped: 958 50401 → 46694, 925 43337 → 39333, 959 8545 → 7606, 1895 3450 → 3110, 1063 1212 → 1130, 703 2534800 → 2479500. ~45% swapped flat, ≥ 64% regresses | ≥ 64-core programs (measured carve-out below) |
| `g1_chain`: G1 core count, one vs split NoC, core placement, bank-bound order | NULL | 32 / 16 cores slower (1063 1238–1434); one NoC 15–20% slower except 1520 (−3–4%); bottom-rows placement −1–4.5% on G1 but 1922 +5.9%, 713 +2.8%, full-grid +4.9%: a per-cell lottery, not a rule | — |

### What graduated (commit 706c2e81e56)
- **noc_mix.** In every program with ≥ `NOC_MIX_MIN_CORES` = 64 cores, the core with assignment index
  k % 3 == `NOC_MIX_PHASE` (2) runs on the swapped NoC pair; all other cores are unchanged.
  - *Two-kernel path:* a second (reader, writer) kernel pair on dedicated swapped NoCs. There is no kernel change;
    `_patch_address` walks every pair.
  - *Lean path:* the single kernel gains a `READ_NOC` compile-time arg (ct 14; the accessors move to 15), plus a
    second kernel group.
  - *Unchanged:* one-NoC lean (≤ 2 cores) and the L1-owner path are reads-only or single-NoC and keep one group.
    The global `SWAP_NOCS` knob still flips both groups.
  - *Domain:* every regime, layout, dtype and placement with ≥ 64 cores. Nothing replaced was deleted: the old
    path is the same kernels on the same NoCs, which the majority group still runs.
- **Carve-out (measured):** fewer than 64 cores keep one kernel group. The second group's dispatch costs 26–65 ns
  (a two-group / no-swap control); ungated it measured 1160 836 → 871, 1153 1039 → 1084, 191 942 → 970 and
  1435 2281 → 2359 ns, all under 64 cores. With the gate, those cells run today's program (1160 848 → 845,
  1153 1032 → 1034).
- **Phase choice (measured; same-session A/B of 23 at-risk cells, new/stock geomean | worst):**
  - phase 0: 0.927 | 1.007
  - phase 1: 0.915 | 1.021 — the (x,1,4096,256) → 192 family, 7 pages per core, lands at 1.00–1.02
  - phase 2: **0.924 | 0.987**, graduated
  - logical columns {4,5,6}: 1.013 vs no mix; {0,1,2}: 0.987 (20-cell set)
- **Known cost, no carve-out:** on some 2-page column slices of (x,1,1024,256) / (x,6,128,256), phase 2 is 3–14%
  slower than no mix (e.g. 1902 2347 → 2671, 1597 2230 → 2466, 1407 2006 → 2158; stock 3084 / 2908 / 2552).
  - Every one of these still beats stock by ≥ 7%.
  - Their bucket (DRAM page_copy, 2 pages per core, 138 cells) is a net win: geomean 0.950 vs the start.
  - A carve-out on that bucket would give the win up, and no principled predicate separates the losers.
  - Recorded as the open item for a next round.

### Whole-op result (one session; all 1310 production cells; every reference check passed)
- **Stock vs this op**, 1308 host-list cells, interleaved per chunk:
  - Start: 1267 wins, 41 losses, geomean speedup 1.380.
  - Now: **1305 wins, 3 losses**, geomean **1.442**.
  - The 3 losses are 1916 0.988, 1585 0.990 and 1169 0.991. All are ~1.1 µs cells under 64 cores, so their
    program is unchanged and the gap is noise.
- **New/start:** geomean 0.957; 617 cells faster by > 3%, 42 slower by > 3%.
  - The slower cells are the family above, plus < 64-core cells (unchanged program, ±5% noise at ~0.9 µs:
    232, 1775, 1525).
  - L1 buckets: 1.000–1.012 (12: 3726 → 3796, 13: 3741 → 3759).
- **Guards:**
  - 703: 2537918 → 2491268 (stock 2970368)
  - 795: 1267126 → 1244258
  - 1355: 49011 → 45778
  - 1162: 5115 → 4319
  - 1973: 267299 → 246702
  - 827: 152864 → 147056
  - 802 (ROW_MAJOR): 99614 → 97607
  - 1153 (width-sharded): 1032 → 1034
- **Golden:** 1348 passed, 1 xfailed (unchanged), run in 4 chunks with `EVAL_CAPTURE_L1=0 --precompile`.
  Unit net `tests/ttnn/unit_tests/operations/g6_slice/`: 341 passed.

### G1–G3 after the pass (ns; start and new from the same day, stock from the same session as new; ab.json = the user's A/B stock)
| group | cell | start | new | stock | new/stock | ab.json stock | new/ab.json |
|---|---|---|---|---|---|---|---|
| G1 | 1352 | 1296 | 1281 | 1332 | 0.962 | 1314 | 0.975 |
| G1 | 1063 | 1219 | 1084 | 1311 | 0.827 | 1267 | 0.856 |
| G1 | 1051 | 1221 | 1077 | 1310 | 0.822 | 1271 | 0.847 |
| G1 | 1659 | 1219 | 1088 | 1307 | 0.832 | 1273 | 0.855 |
| G1 | 1656 | 1248 | 1094 | 1303 | 0.840 | 1273 | 0.859 |
| G1 | 1057 | 1246 | 1079 | 1320 | 0.817 | 1271 | 0.849 |
| G1 | 1060 | 1256 | 1087 | 1304 | 0.834 | 1297 | 0.838 |
| G1 | 1146 | 1395 | 1334 | 1434 | 0.930 | 1399 | 0.954 |
| G1 | 1520 | 2654 | 2660 | 2682 | 0.992 | 2636 | 1.009 |
| G2 | 1157 | 3542 | 3067 | 3651 | 0.840 | 3522 | 0.871 |
| G2 | 959 | 8444 | 7688 | 9260 | 0.830 | 7907 | 0.972 |
| G2 | 1579 | 8604 | 7676 | 9334 | 0.822 | 7993 | 0.960 |
| G2 | 1968 | 3479 | 3160 | 3369 | 0.938 | 3456 | 0.914 |
| G2 | 1495 | 8641 | 7792 | 9353 | 0.833 | 8065 | 0.966 |
| G2 | 916 | 8702 | 7723 | 9190 | 0.840 | 8144 | 0.948 |
| G2 | 1538 | 6853 | 6005 | 7063 | 0.850 | 6763 | 0.888 |
| G2 | 1895 | 3424 | 3127 | 3367 | 0.929 | 3427 | 0.912 |
| G2 | 1359 | 4291 | 3776 | 4610 | 0.819 | 4396 | 0.859 |
| G3 | 958 | 50543 | 46513 | 50449 | 0.922 | 49873 | 0.933 |
| G3 | 1325 | 27979 | 25385 | 33047 | 0.768 | 27838 | 0.912 |
| G3 | 1330 | 37876 | 33524 | 47935 | 0.699 | 35359 | 0.948 |
| G3 | 925 | 43336 | 38936 | 44036 | 0.884 | 43512 | 0.895 |
| G3 | 942 | 37847 | 33803 | 47359 | 0.714 | 35519 | 0.952 |
| G3 | 962 | 55175 | 50044 | 66296 | 0.755 | 54379 | 0.920 |
| G3 | 914 | 55497 | 50101 | 66198 | 0.757 | 54280 | 0.923 |

- **1520 is unchanged** (2654 → 2660). Its reads hit 2 DRAM banks (bank-bound). It beats same-session stock at
  0.992 (inside noise) and sits at 1.009 against ab.json's fast stock level.
- No noc_mix phase or placement measured better on it except one-NoC (−3–4%), which is 15–20% slower on every
  other G1 cell (`g1_chain`).

### Operator candidates
- operator candidate 1: not graduated - built both ways (`trid_overlap_lean`, `trid_overlap_rw`); the overlap
  works mechanically (writer starts 1.3 µs earlier on 958) but only reorders traffic under shared DRAM bandwidth
  - 958 50412 → 50672 (stock 50534), 1325 27840 → 28716 (+3.1%, stock 33212), 959 8698 → 8441 (−3.0%, edge,
  stock 9395), 1895 3424 → 3403 (stock 3379). G2/G3 were instead moved by noc_mix: 958 50543 → 46513
  (stock 50449), 1895 3424 → 3127 (stock 3367).
- operator candidate 2: not graduated - not built as bank ordering: in the col-slice family each core's ≤ 6
  consecutive pages already fall on distinct banks, and the zones showed the write NoC, not banks, as the
  limit. 1968 / 1895 / 1538 now beat stock through noc_mix: 1968 3479 → 3160 (stock 3369), 1895 3424 → 3127
  (3367), 1538 6853 → 6005 (7063).
- operator candidate 3: not graduated - measured (`g1_chain`): one NoC is 15–20% slower on G1 (1063 1489–1538 on
  NoC0 vs 1240), 32 cores slower (1063 1238–1296, 1352 1456 vs 1300), 16 cores slower (1421–1434). G1 moved via
  noc_mix instead: 1063 1219 → 1084 (stock 1311), 1352 1296 → 1281 (1332).

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| no helper covers this (kernel_lib dataflow page gather/scatter family) | capability | unchanged from Perf 1. noc_mix only adds a compile-time read NoC to the existing raw lean gather/scatter. No helper reads N interleaved pages into plain L1 scratch and writes them to another interleaved tensor from one RISC with a chosen NoC per direction (DM_DYNAMIC_NOC) | 3424 (lean today, 1895) | 3127 (lean + noc_mix, 1895) | g6_slice_lean.cpp:82 / :92 (reads on `rnoc`), :115 (writes on `wnoc`) |

The two-kernel noc_mix group is host-only (kernel NoC config) and uses no new raw path.

### Notes
- **Raw device logs** (`*.device.csv` over 1 MB, ~300 MB in `g1_chain/results`) stay on disk, uncommitted.
- **perf_experiments/ still has no `__init__.py`.** `g1_chain/g1exp/` has one, but it is unreachable from
  `ttnn.operations`.
- **Ablation:** the stub defines used for the breakdown were temporary and are not in the op.
  `write_noc_balance/exp` keeps its `G6X_NOREAD` / `G6X_NOWRITE` copies.

## Perf 3 — the 12x10 losses (1352, 1547, 1148) and 834, measured the lead's way
- Date: 2026-11-29/30. Board: Blackhole p150b, 1350 MHz, chip 0. Start: 485bd2d3411 (+ breadcrumbs 935036ad685).
- This round resumed one that stopped at the org spend limit. Its breadcrumbs and two experiment dirs
  (`lean_one_page_trim`, `rt_noc_one_group`) were read as evidence. Every number below was re-measured in this
  pass.
- Measurement:
  - **Bench:** `generated/meta/g6_slice/bench/bench_cases.py`. Lead form (`BENCH_LEAD=1`) means a 12x10 grid,
    stock and new in one process, program support 20000. The scope form is 11x10 with `BENCH_SIDE=both
    BENCH_FORM=ab`. Medians of launches 2..12.
  - **Sweeps:** `bench/r03d/sweep/sweep.sh` (production ids, one process per chunk) and `sweep_parse.py`, plus
    the tables `compare.py`, `fin_table.py` and `sr_table.py`.
  - **Lead harness:** `test_ab_harness.py` + `ab_parse.py` (26 launches per side) + `r03d/abmed.py`.
  - **Toggles:** the bench env `BENCH_NOC_MIX_ROW_SKEW`, `BENCH_LEAN_NARROW_COL` and `BENCH_LEAN_SHORT_ROW`
    A/B each change inside one build.
- **Noise:** 1-page cells are bimodal per process (1547 at HEAD: 1508–1673). Every verdict compares ≥ 3
  interleaved processes, and a difference within about 2–3% counts as noise.
- **Bench fix:** the override must bind the module through `importlib.import_module`. `import
  ttnn.operations.g6_slice.g6_slice as m` binds the exported function, so 17 early "k % 3" runs were silently
  running the new rule; they were discarded.

### Measured breakdown (step 1)
- **Cumulative ablation, 1547, 12x10, lead form** (from this round's first attempt, reproduced at HEAD), in ns:

  | variant | ns |
  |---|---|
  | full | 1653 |
  | reads stubbed | 862 |
  | writes stubbed | 1046 |
  | both stubbed | 223 |
  | noc_mix off | 1453 |
  | stock | 1505 |

  - These are 1-page-per-core latency chains: launch, then one read, then one write.
  - The reads are DRAM-bank-bound. 1547 / 1148 / 1146 read 6 of 8 banks, 16–18 reads each. 1352 / 834 read
    only the 4 odd banks, because column 129 of a 130-tile-wide row lands on bank (2r+1) % 8.
- **Zones** (`G6_SLICE_ZONES=1`, 1547): read barrier median 540 ns, max 946 ns on 12x10 vs 789 ns on 11x10.
  Write barrier median 263 ns, max 480 ns. The slow mode is the cores reading bank 7 on NoC1.
- **Ranked:**
  1. On the 12-wide grid, noc_mix's swapped cores coincide with whole banks: 1547 +200 ns, bimodal.
  2. Read bytes on the hot banks: every page moves a whole 2 KB tile, though 1352/834 carry data in 12 of 32
     columns and 1148/1146 in 6 and 1 of 32 rows.
  3. Fixed per-core overhead of about 220 ns: launch plus args.
- **Roofline:** the cells sat at 5–7x their roofline. 1352's 4 hot banks × 16 reads × 2 KB at 47.2 B/cycle is
  about 520 ns of reads alone, so halving the read bytes is the lever with headroom.

### Portfolio and verdicts
- Ideas:
  - (a) noc_mix by core position;
  - (b) noc_mix row rule (a perf-part-optimizer, `perf_experiments/noc_mix_rule`);
  - (c) face trim of a narrow last tile column (a perf-part-optimizer, `perf_experiments/half_tile_narrow_col`);
  - (d) face trim of a short last tile row (built by the coordinator, the row twin of (c));
  - (e) one kernel group for 1-page programs, and (f) a trimmed 1-page lean kernel, both from the stopped
    first attempt (`rt_noc_one_group`, `lean_one_page_trim`).
- Verdicts (ns, medians of 3 processes):

| idea | verdict | before → after (stock), 12x10 | domain |
|---|---|---|---|
| (a) noc_mix_xy: swap when (x + 2y) % 3 == 2, not k % 3 | **WIN, graduated** | 1547 1599/1650/1656 → 1479/1461/1484 (1532); 1148 1520/1371/1507 → 1396/1401/1388 (1431). Cost: about 3.5% on the 2-bank 1024×64 column family (1017 1899 → 1965, 1029, 1573, 1637, 1649), still 1.031–1.045x stock | all noc_mix programs; identical to k % 3 on 11-wide grids by construction |
| (b) noc_mix row rule (swap output tile rows r % 3 == 2 in 1-page programs, 12-wide only) | **not graduated** | 834 1650 → 1485, 1547 1474 → 1418, 1148 1399 → 1344, 1146 → −5%; but 1456 1224 → 1369, 1481 1179 → 1329, 1442 1238 → 1381, 1509 1230 → 1380, 192 1193 → 1337 (+11–12%: < 3 tile rows → no swapped core at all), 1033/1036/1653 +5%. On 11x10 it lost 1547 +2.3%, 1520 +2.4% | fitted to the focus shapes; code removed |
| (c) narrow last tile column (≤ 16 cols): read faces 0..2 in one request, write faces 0 and 2 | **WIN, graduated** | 1352 1279 → 1159 (1326); 834 2178 → 1705 (2201); 1874 2290 → 1758; 1332 (fp32) 1253 → 1077; 1353 1293 → 1233. Option menu: 2-face reads lose 2% on 1352; a whole write loses 6% on 834; trimming only the write is flat | lean page_copy, 16/32-bit, not the L1-owner path; carve-out below |
| (d) short last tile row (≤ 16 rows): faces 0..1 (contiguous) in one read and one write; face 0 only when also narrow | **WIN, graduated** | 1148 1372 → 1046 (1453); 1146 1371 → 1050 (1448); 1547 1427 → 1330 (1522); 1598 1929 → 1804 (1981); 178 short-row cells: on/off geomean 0.973 (12x10), 0.974 (11x10) | lean page_copy, 16/32-bit, not the L1-owner path; same carve-out |
| (e) one kernel group / runtime NoC for 1-page programs | null (first attempt) | 1547 rtb 1587 vs base 1646 but 1148 1414 vs 1380; mix off: 834 0.944x, 1063 1.028x vs 1.16x | — |
| (f) 1-page lean trim (pre-armed write, host addresses) | null (first attempt) | acc_raw: 1352 +2.8%, 1148 −4.4%, 1146 −7%, 1598 +3% vs base, within session noise both ways | — |

- **Precision:** every idea is a pure data move. Outputs match the reference exactly (BENCH_OK on every run).
  Output padding faces 1/3 (or 2/3) are no longer written; before, they carried the input's out-of-slice
  columns or rows, so their content was never zero-defined.

### Graduated, domain, carve-outs
- **(a)** is the op's only noc_mix rule (`_noc_groups`, `NOC_MIX_ROW_SKEW = 2`); the k-order rule is deleted.
  The ~3.5% cost on the 2-bank 1024×64 family is recorded, not carved out:
  - a guard would have to be shaped to that family;
  - those cells stay 1.03–1.05x stock;
  - (d) and (c) pay back far more elsewhere.
- **(c) + (d)** are one compile-time bitmask `FACE_TRIM` (ct 15) of the lean kernel, which now trims every
  lean page_copy program in 16/32-bit dtypes. Not covered, and not applicable:
  - block formats, where a shared exponent forces the whole tile;
  - the L1-owner path, which has no write;
  - stick copies.
- **Carve-out (measured):** a program with ≤ `LEAN_FACE_TRIM_MAX_FEW` = 8 trimmed pages (at most one per DRAM
  bank, so no bank queues) keeps whole tiles. With trims, 237 went 787 → 834, 182 806 → 832, 1563 768 → 792 and
  1966 790 → 806 (1, 1, 3 and 4 narrow pages). With the carve-out the same cells measure 806 / 799 / 769 / 784
  vs HEAD 797 / 790 / 770 / 783.
- **Instrumentation:** the new reads and writes sit inside the existing `G6_LEAN_READ_ISSUE` and
  `G6_LEAN_WRITE_ISSUE` zones.

### Whole op, after the pass (ns, median of 3 processes; new / stock)
| cell | 12x10 HEAD | 12x10 after | 12x10 stock | ×stock | 11x10 HEAD | 11x10 after | 11x10 stock | ×stock |
|---|---|---|---|---|---|---|---|---|
| 1352 | 1279 | 1174 | 1319 | 1.12 | 1270 | 1178 | 1322 | 1.12 |
| 1547 | 1662 | 1330 | 1522 | 1.14 | 1364 | 1272 | 1529 | 1.20 |
| 1148 | 1396 | 1046 | 1453 | 1.39 | 1317 | 1026 | 1435 | 1.40 |
| 834 | 2178 | 1691 | 2211 | 1.31 | 2218 | 1686 | 2734 | 1.62 |
| w1146 | 1390 | 1050 | 1448 | 1.38 | 1320 | 1019 | 1452 | 1.42 |
| w1598 | 1912 | 1804 | 1981 | 1.10 | 1879 | 1770 | 1996 | 1.13 |
| w1063 | 1114 | 1114 | 1310 | 1.18 | 1079 | 1080 | 1315 | 1.22 |
| 1520 | 2586 | 2565 | 2679 | 1.04 | 2644 | 2662 | 2681 | 1.01 (unchanged path) |
| g703 | 2482430 | 2486480 | 2829k | 1.14 | path identical by construction | | | |

- **Lead harness** (26 launches per side, 3 sessions, stock/new):
  - 1352: 1.141 / 1.120 / 1.142 (HEAD 0.92).
  - 1547: 1.126 / 1.120 / 1.126 (HEAD 0.91).
  - 1148: 1.353 / 1.360 / 1.347 (HEAD ~1.0).
  - 834: 1.359 / 1.339 / 1.341 (HEAD 1.02).
- **Guard sweep:** 337 production cells, chosen as ≥ 64 pages or a narrow column, under 1.15x in ab.json, plus
  the 19 named at-risk cells (659 … 1639).
  - Run on both grids, new tree (with stock, same process) vs HEAD, after (a) and (c). No cell slower than
    stock: minimum 1.023x on 12x10, and 1520 at 1.008x on 11x10, which was 1.006x at HEAD.
  - Geomean new/HEAD 0.992 (12x10) and 0.999 (11x10).
  - The cells slower than HEAD by more than 3% were each re-measured 3x with toggles (table above). Only (b)
    and the pre-carve-out trims caused real regressions, and both were resolved.
  - The 178-cell short-row sweep (d) found no cell on the trimmed path slower.
- **Golden:** 1348 passed + 1 xfailed of 1349 (the step-2 refusal), after every graduation.
- **Unit tests:** `tests/ttnn/unit_tests/operations/g6_slice/` 341 passed. `SUPPORTED` and the signature are
  unchanged.

### Operator candidates
- operator candidate 1: graduated - swap by position (x + 2y) % 3 == 2. It equals k % 3 on 11-wide grids and
  staggers on 12-wide ones (no bank's readers all on NoC1).
  - 12x10: 1547 1599/1650/1656 → 1479/1461/1484 (stock 1532); 1148 1520/1371/1507 → 1396/1401/1388 (1431);
    1352 flat (1310 vs 1325).
  - 11x10: identical by construction.
  - The re-chosen-pattern variant (row rule) was measured and rejected (table above).
- operator candidate 2: not graduated - one kernel group (noc_mix off) for 1-page lean programs.
  - Measured in the stopped first attempt (`rt_noc_one_group`, lead form, 12x10): 1547 1484 vs 1646 base but
    vs 1474 with (a); 834 0.944x stock (base 1.025x); 1063 1.028x (base 1.155x); 1148 1.041x (base 1.038x).
  - The 1547 loss was the swap pattern, not the second group's dispatch. A runtime NoC choice in one binary
    (rtb) gave 1063 1109 = base, 1547 1587, 1148 1414 vs 1380 (worse).
  - 11x10 control: 1547 mix0 0.988x vs base 1.113x.
- operator candidate 3: not graduated as a kernel trim - measured in `lean_one_page_trim`, 12x10 lead form.
  - Pre-armed write / host addresses: 1547 (mix off) 1463 → 1415. Full op: 1352 +2.8%, 1148 −4.4%,
    1146 −7%, 1598 +3% (session noise both ways).
  - The real per-call excess turned out to be bytes on hot DRAM banks. Graduated as the face trims (c) and
    (d) instead:
    - 1352 1279 → 1174 (12x10, stock 1319) and 1270 → 1178 (11x10, 1322);
    - 1148 1396 → 1046 (1453) and 1317 → 1026 (1435).

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| no helper covers this (kernel_lib dataflow page gather/scatter family) | capability | Perf 1's raw lean gather/scatter, extended. No helper can move a sub-tile byte range of an interleaved TILE page (faces 0..2, faces 0..1, face 0) on read and a different face subset (faces 0 and 2) on write, per page, from one RISC on chosen NoCs. A helper would need a per-page (offset, bytes) read span and a list of write spans | 1279 (1352, whole tiles = Perf 2 path) | 1159 (1352, face trim) | g6_slice_lean.cpp:97-103 (face reads), :147-155 (face writes) |

(a) is host-only and adds no raw path.

### Notes
- **Experiment dirs committed:** `half_tile_narrow_col`, `noc_mix_rule`, `lean_one_page_trim` and
  `rt_noc_one_group`. Raw profiler CSVs and logs stay on disk, uncommitted (> 500 KB each, ~210 MB).
  `noc_mix_grid` from the stopped attempt was never written to disk; its result (xy2) is re-measured here as (a).
- **Remaining near-ties vs stock** (not regressed by this pass):
  - 1520 on 11x10 (1.006–1.013x, an unchanged path). It is bank-bound on 2 banks, its rows and columns are
    whole tiles, and no trim applies.
  - The 2-bank 1024×64 family on 12x10 (1.031–1.045x).


## Refinement 6 — g6_slice and g6_to_memory_config must not launch a program where stock ttnn returns its input (Qwen3.8-27B device time)
- Date: 2026-12-01
- What was done: ported the native identity rules. Native slice (slice.cpp) returns its input when every step is 1,
  every RAW begin is 0 and every RAW end equals the logical extent (no wrap/clamp first); with no memory_config the
  follow-up to_memory_config/to_layout target the input's own placement/layout and are no-ops. Native to_memory_config
  (to_memory_config_op.cpp) returns its input when the target MemoryConfig equals the input's and no output tensor is
  given. `g6_slice` now returns `input_tensor` when `stock_slice_is_identity()` holds (host lists only; device-tensor
  begins never), and `g6_to_memory_config` returns `input_tensor` when `input_tensor.memory_config() == memory_config`.
  Both checks sit after validate() (refusals unchanged) and before any allocation. The copy path is byte-identical.
  Reused: validate(), the whole copy path. Added: the two early returns + test_g6_zero_program_forms.py.
- Other ops in the Qwen windows: embedding and copy are NOT this defect — stock launches >=1 program for every Qwen
  embedding/copy form (qwen_baseline.json: EmbeddingsDeviceOperation [+Tilize], CopyDeviceOperation); their single
  extra program in the prefill window is a window-attribution difference, not a no-op we serve with a copy.
  to_layout: all 40 zero-program forms (target layout == input layout) are refused by g6_to_layout and run natively
  (0 programs). reshape: the 259 zero-program forms launch none since Refinement 5; prefill's 3 extra reshape programs
  are not identity/view forms per the probe (left as is). Ties with stock (0 programs each): slice 148 forms,
  to_memory_config 47 forms (probe), reshape 259, pad 5.
- Accuracy achieved: identity — bit-exact equal to native (values, shape, padded shape, dtype, layout, memory config,
  buffer, topology) on 18 slice + 10 to_memory_config forms.
- Golden test progress: targeted slice 11/11 (slice Qwen703 / Qwen1703 / Qwen703_repeat / Qwen703_trace,
  to_memory_config 5120x16384 bfloat4_b and 1x16x1x256 cells). No golden cell is an identity case.
- Issues encountered: the first golden attempt failed at device open (chip 1 memory-barrier timeout, cores in reset)
  during the precompile collect pass; re-run after the wrapper's reset passed. Tracy is not in this build, so the
  flagged copy-path cells were not re-profiled — their kernels/descriptors are untouched. Not run here: the Qwen3.8-27B,
  FLUX.2-dev and Panoptic-DeepLab device-time runs (multi-chip, 30+ min each, 45-67 GB dumps).
- Probe (zp_run.sh): slice 148/148 and to_memory_config 47/47 identity forms now 0 programs (before 1 each; before-file
  saved as /localdev/pmilojevic/e2e/results/zp_probe_before_r6.json).
- Tests added: tests/ttnn/unit_tests/operations/g6_slice/test_g6_zero_program_forms.py (fails 23/28 before, 28/28 after).

## Refinement 6 — g6_slice and g6_to_memory_config must not launch a program where stock ttnn returns its input (Qwen3.8-27B device time) — gate retry (6b)
- Date: 2026-12-01
- What was done: diagnosed the gate's "golden responsible cells 0/1329": the full golden run hung in the up-front collect (precompile) pass before any test ran. Cause: the previous attempt's commit fbc36d70313 removed the trace-capture guard from tests/plugins/up_front_collect.py, so the golden helper's begin_trace_capture/execute_trace(blocking=True) ran under NO_DISPATCH and hung the device. Restored the guard (revert of fbc36d70313). With it, the two trace cells skip capture in collect and pass in the real pass (the "Cannot load new binaries during trace capture" the earlier attempt saw did not reproduce). The identity-return change of Refinement 6 is unchanged.
- Accuracy achieved: unchanged (golden gates exact / helpers.TOLERANCES; all pass)
- Golden test progress: g6_slice 1348/1348 passed + 1 xfail (strided, not in SUPPORTED); g6_to_memory_config 205/205 — full suites, no hang
- Issues encountered: device-time model runs (Qwen, FLUX, PDL) still not run in this session (see Refinement 6 Outcome).
- Tests added: none (unit dirs g6_slice + g6_to_memory_config: 456/456)

## Launch cost in a replayed trace (2026-12-03)
- Finding: the Qwen3.8-27B demo replays its prefill and decode as traces; with the 22 g6 ops in place its decode ran 4.4 % slower on the host
  clock (364 against 380 tokens/s) although the device kernel time of the replaced calls fell. tt-metal writes the launch data once per core
  range of a program, about 0.8 us per range, at every launch, and a short program waits for it (DEVICE KERNEL DURATION does not see it).
- Cause here: the noc_mix (Perf 2 / 3) puts every third core in a second kernel group: 74 + 36 cores, 76 single-core ranges. A [16,12,128,128] float32
  slice costs 66 us per call in a trace against 5.7 us for ttnn.slice (host-clock probe, 16 calls per trace, replayed); 492 of 1,139 production forms
  were slower than ttnn's by more than 10 %, 25.5 ms of excess for one call of each.
- Change: `NOC_MIX_MIN_BYTES` = 16 MiB (about 100 us of kernel time on the full grid; the knob is in the cache key): a program whose output is smaller
  runs one kernel group on the default NoCs. 99 % of the production cases are smaller. `NOC_MIX_PATTERN` ("diag", the Perf 3 diagonal; "rows" or
  "cols") selects the swapped cores of the programs that keep the mix; "rows" (7 ranges) measured 78 cases behind stock, so "diag" stays.
- Replayed trace, 90 forms (30 of the slower and the rest): ttnn 465 us, before 3,996 us, now 449 us (the mix off). Qwen demo decode: 364 tokens/s before,
  381.7 now (stock 380.1).
- Device time (A/B against stock, 1,310 production scenarios, same session): 1,271 faster, 39 slower (before: 1,306 and 4). The worst is 0.949x (Q1968
  3.31 -> 3.49 us), the median of the 39 is 0.976x, together they cost 8.8 us. They are the cases the mix made faster than stock by a few percent
  (one core in three on the other NoCs adds capacity to the DRAM write stream); the cost of the launch is 60 us per call in a trace. 4 MiB and
  64 MiB as the threshold: 38 and 37 slower. Accepted by the owner: every case faster than stock is given up for 39 short cases (2.9 %).
- New test: test_g6_slice_launch_cost.py (three Qwen slices within 1.5x + 8 us of ttnn's).

## ttnn call signature and native fallback (2026-12-03)
- **Date**: 2026-12-03
- **What was done**: `g6_slice` now takes every call form ttnn.slice takes (same positional and keyword arguments). The generated entry point is kept as `_g6_slice_strict`; the public `g6_slice` wraps it.
  - A call the op cannot take (refused before any program is built: dtype, layout, rank, placement or an argument this op does not have) runs ttnn's own `slice` and returns what ttnn returns, so the op never takes fewer calls than ttnn. `FALLBACK_CALLS` counts them; `NATIVE_FALLBACK = False` gives back the strict contract (a refusal raises). The golden suites and the unit tests of this op set it to False (conftest fixture `_strict_no_native_fallback`).
  - The signature helpers are named `_sig_refuse` / `_sig_same_placement`, so they cannot shadow an op's own `_refuse`.
  - Slices whose start/end/step are tensors run ttnn's own slice (`_prefer_native`).
- **Tests**: golden and unit suites unchanged in what they check (strict contract); ttnn's own unit tests run against the op through a shim: see the group 6 notes.


## Refinement 7 — g6_slice answers every ttnn.slice call itself (no native fallback)
- Date: 2026-12-03
- What was done:
  - New gather program (`kernels/g6_slice_gather.cpp`, host `g6_slice_gather.py`), one kernel per data-movement RISC: any
    rank <= 8, any positive step, 1/2/4-byte dtypes (uint8 / uint16 included), ROW_MAJOR or TILE, any interleaved or
    sharded (height / width / block / ND, L1 or DRAM) input and output through TensorAccessor; memory_config,
    output_tensor, sub_core_grids and pad_value calls; empty selections return an empty tensor (no program). ROW_MAJOR
    has chunk / batch / runs modes, TILE gathers per output-row band (see op_design.md, l1_ledger.md).
  - The streaming programs keep the production calls and now also take uint16 (TILE / RM), uint8 (RM) and
    interleaved -> other-interleaved placements (`_plan(out_memory=...)`; the L1-owner lean path only when both are
    L1-interleaved). Production-form calls route on the input alone (host +7-9 us over the bare streaming path; the
    first routing cost +24 us).
  - Output placement as ttnn.slice: memory_config verbatim, output_tensor in place, inherited sharded specs rescaled
    (ND: shard count per dim kept, CONTIGUOUS_1D fixed by fewer cores or a grown shard; legacy 2D likewise).
    Exception: width-sharded L1 TILE inputs keep x's shard spec — the golden suite (lead's contract) requires it, stock
    rescales. One replayed form (test_slice_sharded_auto_shard_spec_recomputation, width case) differs from stock in its
    memory config only (values and shape equal).
  - Index tensors: the device-begin program takes the uint32 slice_dim / num_devices form (begin quantum now 1 on a lead
    dim — ttnn.slice's exact begin, test_slice_tensor_args_upper_dim_offset was wrong before — and 32 on the last two,
    the golden contract); every other index-tensor form (int32, other length, with steps, sub_core_grids, host tensors)
    is read back to the host and runs as lists.
  - Errors as ttnn.slice: RuntimeError for steps <= 0, num_devices <= 0, device index tensors without slice_dim +
    num_devices, rank-1 sub-aligned ND row-major shards, explicit CONTIGUOUS_1D configs the grid cannot split, a
    mismatched output_tensor, a block format with a step; TypeError for slice_dim / num_devices with lists.
  - Native fallback removed: `NATIVE_FALLBACK`, `FALLBACK_CALLS`, `_prefer_native` and the `ttnn.slice` call are gone;
    the public `g6_slice` is the op. `eval/golden_tests/g6_slice/conftest.py` (read-only here) still reads and restores
    the retired `NATIVE_FALLBACK` switch around every golden test, so the module answers a read of that one name with
    False (module `__getattr__`); nothing in the op reads it. The conftest fixture should be dropped from the golden
    suite (proposed change, not made: the golden suite is read-only for the implementer). The unit-test conftest
    fixture was removed.
  - SUPPORTED: dtype + uint16, uint8; memory_config + every sharded kind (l1/dram × height/width/block/nd); rank 1..8;
    step_mode + strided. EXCLUSIONS: block formats with w_non_aligned or a step (ttnn.slice refuses steps too), and
    block formats at ranks 1/5-8 or on sharded kinds other than l1_width_sharded (the gather program moves 1/2/4-byte
    elements; no ttnn test slices a block format there).
- Accuracy achieved: bit-exact against ttnn.slice on every replayed form (466 forms: values, shape, padded shape, dtype,
  layout, memory config); golden gates unchanged (exact / block_step).
- Golden test progress: targeted slices 57/57 and 48/48 (all loose cases incl. step2 — now supported and passing —
  device-begin, width-sharded, trace / repeat; Qwen / FLUX production samples; numerics). Full run left to the harness.
- ttnn's own tests through the shim (`g6_slice_shim.py`, ttnn.slice -> g6_slice; test_slice.py, test_getitem.py,
  test_fold_op.py, test_zero_divisor_guards.py, fused parallel/sequential): 10,624 calls, 0 refusals, 36 calls both ops
  reject; 1015 passed, 298 skipped (final code). Compare mode (every answered call re-run on stock and compared) found
  0 mismatches over test_slice.py mid-session; after the last changes the replay test does that comparison for every
  recorded form. Run r19 had 936 refusals in 54 reasons.
- Perf (device kernel time, BH, same profiler session, harness generated/ab_g6_slice and perf_experiments/gather_ab):
  - Production (20 scenarios sampled; their programs are unchanged — the only kernel edit on that path is a
    compile-time begin quantum in the device-begin branch): 703 2,502,697 ns vs stock 2,981,841 (0.839; before this
    refinement 2,486-2,493k, noise), 704 0.832, 795 0.836, 189 0.280, 224 0.281, 1153 0.349, 587 0.005, 231 0.066,
    179 0.798, 1355 0.878, 1106 0.936, 1125 0.903, 925 0.994, 958 0.997, 585 0.756, 853 0.782, 1730 0.813, 730 0.751.
    Tie / lose vs stock: 753 (8,758 vs 8,572 ns, 1.022) and 1968 (3,453 vs 3,354 ns, 1.030) — both among the 39 cases
    the launch-cost change (NOC_MIX_MIN_BYTES, 2026-12-03) already left slower than stock; no case that was faster
    before is slower now in the sample. Full 1,310-case A/B not rerun (programs unchanged).
  - New paths (ttnn test forms): strided RM 0.19x stock (18.3 vs 95.8 us), strided TILE 0.59x (68 vs 115 us),
    42753 regression TILE 0.32x; uint16 / interleaved placement forms now on the streaming programs 0.93-0.97x;
    rank-5 ROW_MAJOR (test_slice_index) 1.47 vs 0.98 us (1.5x); height-sharded ROW_MAJOR (the 504-call family):
    598 us -> 250 (batch) -> 95 (no-copy landing + incremental index) -> 16-18 us (runs mode), stock 2.4-4 us.
- Issues encountered: MemoryConfig.to_json cannot serialize an ND shard shape (the shim spells ND specs out); stock
  ttnn.slice returns a [0, 0] tensor for test_slice_subcores' calls (graded against torch in the replay test).
- Remaining headroom (finding): height-sharded ROW_MAJOR gather is 4-7x stock. Next lever: assign each output shard's
  rows to the core that owns that output shard (local writes) and overlap run reads with writes under transaction ids;
  not taken: these are unit-test forms, no production scenario uses them.
- Tests added: `test_g6_slice_ttnn_calls.py` + `ttnn_call_forms.json` (466 call forms of ttnn's tests replayed against
  ttnn.slice; every one was refused before this refinement), `g6_slice_shim.py` (pytest plugin: ttnn.slice -> g6_slice,
  refusal / mismatch counter, form recorder), test_g6_slice.py updated (step 2, empty selection and the answered
  index-tensor forms assert the answer instead of a refusal).
