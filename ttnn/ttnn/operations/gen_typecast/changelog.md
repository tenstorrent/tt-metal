# Changelog: gen_typecast

## Phase 0 — Core Implementation
- **Date**: 2026-11-27
- **What was done**: Initial implementation via incremental pipeline (planner → implementer → verifier). Regime
  R1 `tile_stream`: interleaved TILE in → eltwise-chain typecast → interleaved TILE out, contiguous tile ranges
  over the full compute grid, one CB handshake + one reader barrier per block.
- **SUPPORTED at Phase 0**: dtype=[bfloat16], output_dtype=[float32, bfloat8_b, int32], layout=[TILE],
  buffer=[dram, l1], alignment=[tile_aligned, w_non_aligned, h_non_aligned], rank=[3, 4]
- **Accuracy achieved**: float32 / int32 destinations bit-exact (PCC=1.0, max_abs_err=0, 0 ULP); bfloat8_b
  PCC=0.999975, max_abs_err=0.03125, rel_rms_err=0.0076, ≤ 1 quantization step vs host rendering (measured on
  6 production shapes via test_gen_typecast_precision_baseline.py)
- **Golden suite at Phase 0**: 42 supported_pass / 27 xfail_expected / 0 supported_fail / 0 xpass_drift /
  0 xfail_wrong_mode (44/71 incl. 2 untagged regression tests; per `verifier_report.json`)
- **Issues encountered**: verifier fix — program-cache key now includes the block knobs (`BUFFER_DEPTH`,
  `BLOCK_TILES_CAP`, `L1_OP_BUDGET_BYTES`, `L1_SLACK_BYTES`) so a turned knob never replays a stale program (BB-07).
- **Tests added**: test_gen_typecast.py, test_gen_typecast_blocking.py, test_gen_typecast_precision_baseline.py

## Refinement 1 — ROW_MAJOR regime (R2 `rm_pseudo_tile_stream`) with its conversion arms
- Date: 2026-11-27
- What was done: Regime R2 built natively (no to_layout / tilize wrapper; one program). Selected by
  `input_tensor.layout` and reported in `last_plan["regime"]`. Contiguous row ranges over the full grid
  (`split_work_to_cores(row_wise=True)`); per block of `rows_per_block` rows the reader issues ONE NoC read
  per bank run (rows r, r+nb, ... are adjacent in a bank at the aligned-page stride; nb =
  `TensorAccessor::contiguous_page_stride()`) into a 64 B-aligned staging CB, one barrier, then compacts the
  rows densely into `cb_input_tiles` as 1024-value pseudo-tiles; compute runs the unchanged R1 chain; the
  writer expands dense rows back into bank-run order and issues ONE write per bank run (flush before
  staging reuse). `block_tiles` stays the single block knob (`plan_rm_blocks` derives rows_per_block from
  it, `BLOCK_TILES_CAP` caps it). New arms: bf16→uint8 (SFPU truncation), uint32→int32 and int32→uint32
  (unpack-to-DEST, no SFPU, all 32 bits). 32-bit sources tag `cb_input_tiles` `UnpackToDestFp32`;
  `fp32_dest_acc_en` also for uint8 destinations and 32-bit sources (Phase 0 pairs unchanged).
  SUPPORTED: dtype += uint32, int32; output_dtype += uint8, uint32; layout += ROW_MAJOR; rank += 1, 2.
  `validate()` refuses pairs with no arm (`CONVERSION_ARMS`) and bf8b + ROW_MAJOR with ValueError;
  EXCLUSIONS stays empty.
  Reused: compute kernel (unchanged), reader/writer files (rm_mode `if constexpr` branch), split/plan/
  cache. Added: `_create_rm_program_descriptor`, `plan_rm_blocks`, 2 staging CBs, `_compute_config`.
- Accuracy achieved: bit-exact (0 differing values) on [1,3844], [1,31], [1], [3,77,33], [2,50,3] (L1),
  [1,1024,1024,3], [1,2048,2048,3], TILE [1,1,32,128] u32→i32 and [1,1,64,96] i32→u32.
- Golden test progress: targeted slice (all 14 ROW_MAJOR cells + loose F322/F317 + Q2230 + TILE
  representatives Q2185/P39/Q2229): 23 passed, 1 xfailed (Q2228, int32→bf16 = Refinement 2). Unit dir:
  test_gen_typecast.py + test_gen_typecast_blocking.py 30/30.
- Perf baseline (device kernel ns, one fresh run): F322 2 330 848 ns (stock 14 563 310; target 110 590),
  F317 952 224 ns; BRISC (writer) is the longest RISC (F322: writer 2.33 ms, reader 1.71 ms) — the
  per-row RISC-V expansion/compaction (byte copies of 3 B / 6 B rows) binds, not the NoC. Refinement 3
  levers: wider copy units / fewer per-row ops, overlap staging reuse (double staging), bank-local core
  assignment. TILE shapes unchanged (Q2185 36.1 µs, P39 74.7 µs).
- Issues encountered: None (first run green).
- Tests added: tests/ttnn/unit_tests/operations/gen_typecast/test_gen_typecast_rm.py (regime pins for TILE and
  ROW_MAJOR, new arms, forced multi-block / ragged RM via BLOCK_TILES_CAP, L1 RM, host refusals).

## Refinement 2 — 32-bit and 16-bit sources on TILE: float32 / int32 / uint16 sources, bfloat16 destination
- Date: 2026-11-27
- What was done: Reused the R1 `tile_stream` reader/writer/CBs unchanged (page size + format already come from
  the tensors), plus the existing chain and the `fp32_dest_acc_en` / `UnpackToDestFp32` compute-config path.
  Added: `float32`, `uint16` to SUPPORTED["dtype"]; `bfloat16` to SUPPORTED["output_dtype"]; three
  CONVERSION_ARMS (fp32->bf16, int32->bf16, uint16->int32); `UnpackToDestFp32` also for the uint16 source
  (integer source, so it must not go through SRCA). Compute kernel: an arm switch. int32->bf16 runs as
  `Typecast<Int32,Float32> -> Typecast<Float32,Float16_b>` in ONE chain. The direct Int32->Float16_b LLK arm
  rounds its fp32->bf16 step half-away (SFP_STOCH_RND), so it is wrong on ties: 257->258, 33685505->33816576,
  2^24+2^16+1->16908288. The fp32->bf16 LLK arm is a software RNE. The two-step chain has two distinct SFPU
  inits, so it cannot be boot-hoisted. It keeps `InitReconfigOwner::Chain` every block and re-inits per tile.
  That costs a little on int32->bf16 only (decode-size cells). Every other arm is still hoisted.
- Accuracy achieved: bit-exact (gate `exact`) on F315, F316, F318, F319, F320, F323, F324 (fp32->bf16, incl.
  w_non_aligned), Q2228 (int32->bf16, two-rounding witnesses), Q2231 (uint16->int32).
- Golden test progress: targeted slice 12/12. All golden (src,dst) pairs now have an arm and every TARGET axis
  value is in SUPPORTED, so xfail_expected should be 0. The harness full run is the confirmation of record.
- Issues encountered: hardware finding — fp32 subnormals and -0.0 come out of the fp32->bf16 path as +0
  (Tensix flush-to-zero). No golden input contains them (randn + exact ties). Pinned as a non-strict xfail.
- Tests added: tests/ttnn/unit_tests/operations/gen_typecast/test_gen_typecast_sources.py (fp32->bf16 with RNE
  tie witnesses, DRAM/L1, non-aligned; int32->bf16 with the two-rounding witnesses; uint16->int32; FTZ xfail).

## Refinement 3 — Speed up the perf-flagged profile (F322, with F317)
- Date: 2026-11-27
- What was done: R2 (`rm_pseudo_tile_stream`) perf, both dataflow halves.
  (1) Row movers rewritten as a shared header `kernels/gen_typecast_rm_rows.hpp`. They walk the dense order and
  funnel groups of G rows (G·row_bytes ≡ 0 mod 4) through a 64-bit accumulator with compile-time shifts.
  Only whole-word loads and stores are used: the reader compacts 2 bf16 rows into 3 words, the writer expands
  3 words into 4 uint8 slots. Before, each byte was a separate load and store. Word-sized rows are plain word
  copies; large odd rows and the leftover rows of a block keep the byte/halfword copy.
  (2) `STAGING_DEPTH` knob (default 2): reader issues block b+1's bank-run reads into the other staging slot
  before compacting block b; writer expands block b while block b−1's writes drain, flushes after the
  expansion. Only one block is in flight per direction, so the plain barrier/flush retire exactly one block
  (no trids).
  (3) `RM_BLOCK_TILES` knob (default 2, sweep-chosen) caps the R2 block for a short pipeline fill/drain.
  All knobs are in the program-cache key. Reused: reader/writer rm_mode branches, `plan_rm_blocks`,
  staging CBs. Added: the shared row-mover header, two knobs, one CT arg per dataflow kernel.
- Perf (device kernel ns, BH 110 cores): F322 2 320 µs → 1 562 µs; F317 958 µs → 361 µs. Q2185 35.9 µs and
  P39 68.9 µs unchanged. F322 ablation: row moves only 782 µs, NoC only 1 476 µs, both stubbed 38 µs. The op
  is now NoC/DRAM-bound on 537 MB of physical traffic (64 B-aligned page per 6 B / 3 B row; floor ≈ 1.05 ms
  at the DRAM peak). The 110.59 µs target assumes logical bytes and is unreachable with this page geometry.
  See the Outcome line in op_requirements.md.
- Accuracy achieved: bit-exact (gate `exact`) on F322, F317, [1,7,13,3], [5,3], [1,333,77,3], [2,50,6], plus
  every existing RM/TILE unit case.
- Golden test progress: targeted slice (F322, F317, Q2189, F321, Q2185, P39, Q2228, F315) 12/12; unit dir 61
  passed + 1 expected xfail.
- Issues encountered: None (`--profile` on the golden harness emits no CSV; guard timings came from unit-test
  equivalents of Q2185/P39).
- Tests added: tests/ttnn/unit_tests/operations/gen_typecast/test_gen_typecast_perf.py (F322/F317 profile pins,
  odd / tiny / ragged / 6 B-row shapes for the funnel and tail paths).

## Refinement 4 — Speed up the flagged TILE profiles (Q2185, P39): read/convert/write overlap
- Date: 2026-11-27
- What was done:
  - New R1 knob `TILE_BLOCK_TILES = 4`, min'd into `plan_blocks` together with `BLOCK_TILES_CAP` (single source).
    Each core now walks its range in 4-tile blocks at depth 2, so read, convert and write overlap. Before, the
    whole range was one block, so the three stages ran serially.
  - Sweep (cap None/16/8/6/4/3/2 × depth 2/3/4): P39 69.5/38.6/20.4/18.1/17.4/17.2/20.3; Q2185 is flat around 35 µs.
    Depth 3 is within noise of depth 2, so `BUFFER_DEPTH` stays 2 and R2 is unchanged.
  - New knob `READ_INFLIGHT` (reader TILE path): a transaction-id sliding window that keeps N blocks of reads on the
    wire (catalog `trid_double_issue`), clamped to the effective depth. It does not win (P39 slows with more reads in
    flight), so it ships at 1, which issues the same reads and barriers as before.
  - Writer twin: already in place. The writer flushes per block and does a single final barrier, so its writes stay
    on the wire.
  - Also measured and not kept: NoC swap (Q2185 53 µs, much worse) and `UnpackToDestFp32` on the bf16 source (flat).
  - `bank_stagger` analysis: core starts are already spread over banks (see the Outcome line).
  - Both knobs are in the program-cache key.
  - Reused: reader block loop (refactored into issue/finish lambdas), `plan_blocks`, CBs, compute, writer.
  - Added: 2 knobs and 2 reader CT args (inert on R2).
- Perf (device kernel ns, BH 110 cores):
  - P39 69.5 → 17.3 µs; Q2185 36.6 → 35.2 µs.
  - Guards: Q2187 7.6 → 7.5, i32 DRAM [8,1024,256] 38.8 → 35.3, f32 L1 [4,512,512] 9.3 → 8.4, Q2191 1.28 → 1.25 µs.
  - R2 F322 1.55 ms and F317 0.36–0.37 ms are unchanged.
- Remaining headroom (finding):
  - Q2185 is DRAM-bound. Ablation: writes only 28.9 µs, reads only 11.9 µs, compute only 1.5 µs; about 366 GB/s on
    12.6 MB of physical traffic.
  - P39 is limited by NoC/L1-bank congestion.
- Accuracy achieved: Q2185 bit-exact (gate `exact`); P39 within the `bfp8_group` gate. Unit cases bit-exact or bfp8-group.
- Golden test progress: targeted slice (Q2185, P39, P46, P50, Q2187, Q2191, Q2227, Q2228, Q2229, F315, F317, F322)
  16/16. Unit dir: 79 passed, 1 expected xfail. Forced `READ_INFLIGHT=3, BUFFER_DEPTH=3` on the blocking and main
  unit tests: 30/30.
- Issues encountered:
  - `tracy-capture` occasionally crashes (exit 3); a re-run works.
  - A `-k` filter with spaces is mangled under `--profile`, so the sweep test filters by the `G6_CASES` environment
    variable instead.
- Tests added: tests/ttnn/unit_tests/operations/gen_typecast/test_gen_typecast_tile_perf.py. It covers the flagged
  TILE shapes and guards at the shipped knobs, plus a forced trid window (cap 3, depth 3, 2 or 3 in flight, ragged
  tails). `G6_SWEEP` / `G6_CASES` drive knob sweeps for profiling.

## Perf 1 — perf tournament: every production case faster than stock `ttnn.typecast`
- Date: 2026-11-28. Board: p150b (Blackhole), chip 1, 1350 MHz, 110 worker cores. Times are `DEVICE KERNEL
  DURATION` in ns: the median of launches 2..12 of the case bench, one profiler session per case
  (`perf_experiments/_coord/bench.sh`, which wraps `generated/meta/gen_typecast/bench/bench_cases.py`). Stock is timed
  as a black box (`BENCH_SIDE=stock`). Raw runs: `perf_experiments/_coord/{baseline_op,baseline_stock,final2_op}.txt`.
- **Outcome:** all 7 ideas measured. 7 graduated (counting zone gating) and 0 were null as whole ideas; the
  nulls were sub-options (listed below). Before, the op lost to stock on 49 of the 65 production cases. Now it is
  faster than stock on 65 of 65; the smallest margin is Q2218 at 1.05× (a guard). SUPPORTED, EXCLUSIONS and the
  precision contract are unchanged. Golden 71/71 after every commit. Unit dir: 111 passed, 1 xfail.

### Measured breakdown (Step 1) and ranked bottleneck
- **Instrumentation:** this tree has no `perf_instrumentation.hpp`. `DeviceZoneScopedN` costs about 51 cycles per
  execution whenever the profiler is on, and that is exactly when the A/B is timed. The per-block zones (READ_BLOCK,
  READ_WAIT_SPACE, CONVERT, WRITE_BLOCK, WRITE_WAIT_DATA) are therefore now `G6_ZONE(...)`
  (`kernels/gen_typecast_zones.hpp`). They compile in only with `G6_TYPECAST_ZONES=1`; they stay in the source
  permanently, and every new path has its own zones.
  - Measured cost of the zones, on → off: Q2198 1047→946, Q2221 1212→1101, F318 1627→1536, Q2228 1504→1413.
    The operator's inference is confirmed.
- **Cumulative ablation, Q2198** (bf16→fp32, 1 core, 1 tile, zones off): full 946; compute stubbed 502; + reads
  stubbed 455; + writes stubbed 132. Removing one stage alone: no write 662, no read 707, compute only 421.
  - The lean-compute subagent's per-RISC timeline later corrected the reading of this ablation. The compute
    startup is mostly hidden behind the DRAM read. Stubbing compute also let the reads and writes overlap, so
    the 444 ns overstates the cost of compute.
- **Ablation, Q2185** (110 cores): full 35293; write only 28370; read only 11788; compute only 1280. The write
  side binds, as the operator found.
- **Ranked bottleneck:**
  1. G1 (RM u32↔i32): per-value row moves on 1 core.
  2. G4: DRAM writes of whole fp32 tiles of which 2 of 4 faces are padding (W=12).
  3. G3: fixed per-core latency (DRAM read placement, NoC call overhead, redundant compute reconfig, zones).
  4. G2: the int32→bf16 SFPU chain re-inits per tile; math thread 1082 vs 818.

### Portfolio and verdicts (per idea; experiment dirs under `perf_experiments/`)
| idea | verdict | focus before → after (stock) | domain / exceptions |
|---|---|---|---|
| zone gating (coordinator) | WIN | Q2198 1047→946 | all kernels |
| `pure_copy_arms`: u32↔i32 as a byte copy, no compute | WIN | Q2220 57563→739 (2285), F321 918→491 (879), Q2230 1052→636 (1086) | both arms, every layout/rank/buffer; none |
| `tile_face_skip`: read/write only live faces | WIN | Q2185 34926→16745 (33859), Q2188 2870→1778 (2653) | every TILE dtype incl. bf8b, DRAM/L1; none (flat where no face is dead) |
| `lean_compute_startup`: inits once + single-packet NoC | WIN (small) | Q2198 946→935 (compute), →880 with face skip + one-packet | every arm; none |
| `int32_bf16_fused_sfpu`: one-init RNE element | WIN (partial) | Q2228 1413→1246 (1130) | int32→bf16 only |
| `bank_adjacent_placement` | WIN | Q2198 880→801, Q2221 1064→993, F320 1681→1532 | DRAM, fewer tiles than cores; carve-outs below |
| `subtile_split`: NF faces of one tile per core | WIN | Q2228 1150→1015 (1130), Q2229 1264→1009 (1397), F318 1439→1287 | SFPU arms whose unit count fits the grid; carve-out below |

Nulls and options measured but not graduated:
- writer in-flight: deeper output CB (d4) flat; flush every 2 blocks flat to +5% (tile_face_skip).
- raw-LLK compute (`lcs_compute_raw.hpp`): equal to the helper chain owned by the caller, so the helper was kept.
- skipping the SFPU init on the packer-only arms: 0 ns.
- issuing the reads before `cb_reserve_back`: 0 ns.
- int32→bf16 options:
  - Precision-trading options, recorded and NOT graduated: `packer_round`, 1217 ns, 8/4096 wrong; `direct_llk`
    (stock's arm), 1141–1219 ns, inexact. On Blackhole both the packer and the SFPU round fp32→bf16 ties away
    from zero.
  - Exact variants slower than the one graduated: fused_plain 1430; twopass 1435; veltkamp_plain 1412;
    veltkamp_fused_x2 1356.
- pure copy:
  - Reader and writer pair in chunk mode: slower (F321 614 vs 499).
  - Both RISCs on NoC0: NOT bit-exact.
  - One kernel reading on NoC0 and writing on NoC1: hangs (dedicated-NoC mode).
- placement: `noc0` piling at 2–16 tiles was slower (Q2216 1113 vs 1047); a column-major control was flat or slower.
- subtile split:
  - A 16x32 half tile packs bf8b wrong; incorrect, so 32x16 is used.
  - Packer-only arms regress (see the carve-out).

### What graduated, how widely, carve-outs (one commit each, "Perf 1: ...")
1. **Zone gating.** Applies to all kernels.
2. **Regime R0 `pure_copy`** (`_create_copy_program_descriptor`, `gen_typecast_copy_{mover,reader,writer}.cpp`):
   - Applies to every (uint32, int32) and (int32, uint32) cell in either layout. Those cells no longer touch
     R1/R2 at all; no carve-out.
   - Page mode (pages ≥ cores): reader on NoC0 and writer on NoC1 share a 2-slot CB.
   - Chunk mode (fewer pages than cores): one BRISC/NoC0 mover per core, with ~1 KB chunks aligned to 64 B
     (16 B in L1), on the DRAM bank's row.
3. **Int32ToBf16Rne** (`gen_typecast_sfpu_elements.hpp`): replaces the two-element chain. The old code is deleted.
4. **Compute inits once**, Caller-owned from block 0, for every arm. The chain-owned first block is deleted.
5. **Live-face TILE reader/writer + single-packet NoC** (`gen_typecast_tile_faces.hpp`):
   - The whole-tile per-page reads/writes are replaced on every TILE cell.
   - The bf8b whole-face zeroing is deleted: dead faces are never read.
   - The null `READ_INFLIGHT` trid window (it shipped at 1) is deleted, together with its knob, CT args and
     forced tests.
6. **Bank-adjacent placement** (`_tile_core_order`). Two carve-outs, written as exceptions:
   - The split fills the whole grid: measured +3..10% (Q2188 +8–10%, Q2219 +8–10%, Q2187 +3–4.5%, Q2209 +3–3.5%).
     Reads got faster but writes got slower.
   - L1 buffers: a DRAM bank has no meaning there. (0,0) was measured fast; (5,5) was ~850 vs 635 ns.
7. **Sub-tile split** (`_create_split_program_descriptor`, `gen_typecast_split_{reader,writer}.cpp`, compute CT arg
   `NF`):
   - Applies to the SFPU arms (int32→bf16, bf16→int32, uint16→int32, fp32→bf16, bf16→uint8) when the quarter or
     half units fit the grid.
   - bf16→uint8 is untested for speed (no production TILE cell) and rides the rule. It is correct
     (`test_gen_typecast_split.py`).
   - Carve-out, measured regression: the packer-only arms bf16→fp32 and bf16→bf8b (Q2221 half +3.7%, Q2194
     quarter +6%, Q2227/Q2195 half +5..7%).
   - Cells whose quarter and half unit counts both exceed the grid run whole tiles. One unit per core is the only
     form built.

### Whole-op result: all 65 production cases (op before → after, stock; full table: perf_experiments/_coord/final_table.md)
- **operator group G1: graduated** (R0 pure_copy). Bench op before → after (stock):
  - Q2220 57563→746 (2285)
  - Q2189 54130→735 (2268)
  - Q2226 15057→567 (1000)
  - Q2211 14737→567 (996)
  - Q2205 4510→530 (909)
  - Q2214 2785→519 (899)
  - Q2234 2751→518 (891)
  - Q2223 2384→518 (892)
  - Q2208 2085→512 (893)
  - Q2196 1890→512 (896)
  - Q2202 1466→498 (890)
  - Q2199 1443→498 (878)
  - F321 1001→492 (879)
- **operator group G2: graduated** (Int32ToBf16Rne + placement + sub-tile split). Q2228 1504→1010 (1130).
  Stock stays inexact (3/4096); the op is bit-exact.
- **operator group G3: graduated** (zone gating + inits once + live faces + single packet + placement + split).
  - Q2198 1047→810 (919)
  - Q2227 707→516 (595)
  - Q2221 1212→981 (1072)
  - Q2194 1139→932 (1002)
  - Q2203 1327→1119 (1240)
  - F318 1627→1277 (1579)
  - F320 1851→1409 (1779)
  - F323 1653→1330 (1599)
  - F324 1849→1416 (1758)
  - Q2229 1453→1010 (1397)
  - Q2230 1130→626 (1086)
  - Q2231 1150→930 (1089)
  - All 29 G3 cells: 1.07–1.75×.
- **operator group G4: graduated** (live-face transfers).
  - Q2185 35371→16841 (33859)
  - Q2188 2870→1756 (2653)
  - Q2186 18170→8745 (17401)
  - Q2215 5336→3051 (5014)
  - Q2219 2871→1793 (2779)
- **Guards** (the 20 cases already won), all still faster than stock:
  - F322 1564309→1557320 (14602223)
  - F317 366625→365347
  - P39 17331→16951
  - Q2187 7387→7389
  - Q2218 7957→7771 (8174; smallest margin, 1.05)
  - P22 2462→2214
  - Q2219, Q2215, Q2186, Q2192: see above or the run files
  - Nothing regressed beyond noise.

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| `Typecast` (kernel_lib eltwise, int32→bf16) | capability | (a) No LLK/kernel_lib Typecast rounds int32→bf16 to nearest-even: Int32→Float16_b (and the Blackhole packer) round fp32→bf16 ties away from zero. (b) The exact two-element composition cannot keep its inits hoisted: both inits write vConstIntPrgm0 (LREG12: −31 vs 1), so the chain re-inits both every tile, and the chain cannot tell that one element's constant clobbers the other's. | 1449–1484 (two-element chain) | 1316–1320 | `kernels/gen_typecast_sfpu_elements.hpp:128` (`Int32ToBf16Rne`) |
| `Typecast` / `typecast_tile` | capability | The SFPU vector mode is hard-coded to `VectorMode::RC`. There is no way to run the SFPU over only the 1 or 2 faces a tiny-tile CB holds (R / None), so a 16x16 or 32x16 tile pays 4 faces of SFPU work. | 1262 (Q2229 whole tiles, 4 cores) | ~1006 (16 cores, 1 face each, NF-restricted) | `kernels/gen_typecast_sfpu_elements.hpp:149` (`TypecastNF`) |
| `eltwise_chain` (InitReconfigOwner::Chain) | ergonomics | Not bypassed; worked around. The obvious "let the chain own init on the first block" re-emits `reconfig_data_format_srca` + `pack_reconfig_data_format` right after `compute_kernel_hw_startup` programmed the same CBs. Getting "init once" without that cost means calling each element's init yourself and running Caller-owned from block 0, a contract only the `.inl` reveals. | 903 (Q2198, Chain first block) | 884 (Caller-owned, or raw LLK: equal) | `kernels/gen_typecast_compute.cpp:77` |
| no helper (DM page/chunk copy) | capability | No kernel_lib data-movement helper copies an untransformed page range or byte chunk src→L1→dst. The raw TensorAccessor loops in the copy kernels and the live-face reader/writer bypass nothing. | n/a | n/a | `kernels/gen_typecast_copy_mover.cpp`, `kernels/gen_typecast_reader.cpp` |

## Refinement 5 — Speed up the uint8 ROW_MAJOR cases (F317, F322) and the decode-size typecasts
- Date: 2026-12-01
- What was done:
  - R2 row movers (`kernels/gen_typecast_rm_rows.hpp`) now walk linearly. The dense pseudo-tile order is the staging (bank-run) order. The conversion is elementwise, and the writer's staging has the same bank-run layout, so the permutation cancels. The old dense-order `SlotWalker`, with its per-row branch and multiply, is deleted, and every slot offset in a group is a compile-time constant.
  - The bank-run loop is shared by reader and writer as `gen_rm::for_each_run`.
  - New live knobs, all in the program-cache key:
    - `RM_READ_GRANULE` / `RM_WRITE_GRANULE`: per-row stateful single-packet transfers of only the row's granule. Default 0 (bank runs).
    - `RM_RUN_STAGGER`: per-core rotation of the bank-run issue order. Default 0. It adds RT arg 2 on the R2 reader/writer.
  - Reused: reader/writer rm branches, CBs, plan, compute. Added: 1 CT arg per dataflow kernel (inert 0 on TILE), 3 knobs, 1 header helper.
- Perf (device kernel ns, BH p150b, 110 cores, one fresh run, median of launches 2..12):
  - F322 1 528.6 -> 1 487.9 us.
  - F317 360-366 -> 352.5 us.
  - Q2218 7.7-7.9 -> 7.8 us (flat). TILE block 2/3/5/10 and depth 3 were measured and none beat block 4 at depth 2.
  - Guard Q2185 16.7 us (unchanged).
  - F317 ablations:

    | variant | us |
    |---|---|
    | full (before) | 366 |
    | no reads | 315 |
    | no writes | 224 |
    | no NoC at all | 199 |
    | compaction only, before / after | 184 / 120 |
    | expansion only, before / after | 95 / 68 |
    | compute only | 9.5 |
    | NoC only, after | 332 |
    | reads only, after | 170 |

  - Measured nulls / losses:
    - 16 B per-row writes: 873 us.
    - 16 B per-row reads: 3 017 us.
    - 32 B per-row reads + writes: 3 504 us.
    - Bank stagger: 355 vs 360 us.
    - Posted writes: 354 us.
    - RM block 1 / 4: 358 / 377 us.
- Finding: R2 is now bound by DRAM writes of the 64 B row slots (about 220 GB/s). Per-row partial transfers cost more per transaction than they save in bytes. Q2218 runs at about 415 GB/s, near its 7.0 us roofline.
- Accuracy achieved: bit-exact (gate `exact`) on F322, F317 and all R2 unit shapes, including forced granule and stagger knobs. TILE cases unchanged.
- Golden test progress: targeted slice (F322, F317, Q2189, F321, Q2218, Q2232, Q2185, P39, every ROW_MAJOR cell) 23/23. Unit dir: 120 passed, 1 expected xfail.
- Issues encountered: the `noc_estimate` CLI is not built in this checkout, so the DM ceiling comes from device ablations only.
- Tests added: `test_gen_typecast_rm_row_knobs` in test_gen_typecast_perf.py (granule and stagger knobs forced on: ragged / w6 / odd-row shapes).

## Perf 2 — perf tournament, round 2: the uint8 ROW_MAJOR focus (F322, F317)
- Date: 2026-12-02. Board: p150b (Blackhole), chip 0, 1350 MHz, 110 worker cores.
- How times were taken: `DEVICE KERNEL DURATION` in ns, the median of launches 2..12 of the case bench, one profiler
  session per case, stage zones off (`perf_experiments/_coord2/bench.sh`, which wraps
  `generated/meta/gen_typecast/bench/bench_cases.py`). Stock is timed as a black box (`BENCH_SIDE=stock`).
- Only cells of more than 32 tiles were timed. Raw runs are in `perf_experiments/_coord2/`.
- **Outcome:** 6 ideas measured. 2 graduated, 1 was a narrow win that the graduated pair beat, 1 was a small TILE win
  not graduated (it needs a carve-out), and 2 were null or regressions.
  - F322: 1 495 318 → 1 205 677 ns (−19.4 %; stock 14.6 ms).
  - F317: 353 381 → 312 088 ns (−11.7 %).
  - Golden 71/71 after every commit. Unit dir: 120 passed, 1 expected xfail. SUPPORTED, EXCLUSIONS and the precision
    contract are unchanged.

### Measured breakdown (Step 1) and ranked bottleneck — F322, cumulative ablation (stubbed payload, sync kept)
| variant | ns |
|---|---|
| full | 1 486 809 |
| no row moves (NoC only) | 1 280 863 |
| no writes | 950 858 |
| no reads | 1 102 719 |
| writes only (reads + moves stubbed) | 917 723 (≈ 292 GB/s on 268 MB of 64 B slots) |
| reads only (writes + moves stubbed) | 676 641 (≈ 397 GB/s) |
| row moves only (no NoC) | 577 563 |
| everything stubbed | 36 516 |

- **Roofline gate:** DRAM at the measured chip peak (376 B/cycle ≈ 508 GB/s) moves the 537 MB of slot traffic in
  ≈ 1.06 ms. The NoC-only run is at 82 % of that, so headroom remains.
- **Ranked bottleneck:**
  1. DRAM write throughput: writes alone run at 0.74× the read rate on the same slots.
  2. The row moves: 578 µs on their own, of which ≈ 206 µs lands on the critical path.
  3. DMA queues drain at every block boundary.
- **This confirms the operator's diagnosis (the writes bind),** and adds that the moves are the second cost.
- **Instrumentation:** the existing `G6_ZONE` stage zones (READ_BLOCK, READ_WAIT_SPACE, WRITE_BLOCK, WRITE_WAIT_DATA,
  CONVERT). The new TRISC mover paths get `RM_COMPACT_HELP` (TRISC0/1) and `RM_EXPAND_HELP` (TRISC2), one per block.
  The DM kernels get no new zone: at 2 zones per block × 56 blocks they are near the 125-marker per-RISC budget on
  F322, and a third zone would drop records silently.

### Portfolio and verdicts (experiment dirs under `perf_experiments/`)
| idea | verdict | focus before → after | domain / exceptions |
|---|---|---|---|
| `rm_write_two_noc`: writer (and reader twin) alternate bank runs over NoC0/NoC1 (DM_DYNAMIC_NOC) | REGRESSION | F322 1 494 051 → 1 515 407 (wr2), 1 500 739 (rd+wr); F317 353 063 → 382 463..389 781 (+8.5..9.8 %) | none. Dynamic NoC mode fixes the Perf 1 hang and costs nothing (base_dyn flat) |
| `rm_dram_multi_endpoint`: writer alternates each bank's two correct NoC1 entry nodes | **WIN, graduated** | F322 1 495 318 → 1 316 980; F317 353 381 → 322 067 | every NoC1 writer. NoC0 has no correct alternate node (inexpressible: reads, R0 chunk mover) |
| `rm_continuous_inflight`: transaction-id retire of the oldest block only, S staging slots, both directions | NULL | F322 1 489 021 → 1 485 734 (S3) / 1 498 664 (S4). Only S8 + RM_BLOCK_TILES 1 wins (1 427 735, −4.1 %; F317 −5.8 %) | S8 BT1 regresses fp32→bf16 RM W=3 +8.6 % and bf16→u8 W=64 +5.6 %. Not graduated |
| `rm_dm_only_convert`: no compute; RISC-V integer/LUT convert, reader and writer each convert half the bank runs | WIN alone, superseded | F322 1 486 507 → 1 231 381 alone. On the graduated op: 1 233 686 (1 281 270 with the endpoint split) vs op 1 198 956..1 205 293; F317 318 521 / 312 233 vs 313 648 | only bf16→u8 with W ≤ 3, large tensors (W ≥ 5 and 16K-row tensors regress). Loses to the graduated pair, so not graduated |
| `rm_faster_movers`: each block's compaction on NCRISC + TRISC0 + TRISC1, expansion on BRISC + TRISC2 | **WIN, graduated** | alone: F322 1 489 596 → 1 356 495, F317 354 627 → 340 400. On top of the endpoint split: F322 1 321 182 / 1 314 264 → 1 204 817 / 1 200 881, F317 322 241 / 323 808 → 312 740 / 312 213 | every R2 cell (6 arms × W 1..1000, ragged blocks, L1, tiny), bit-exact. No exception |
| `tile_bank_affine` (operator candidate 2): bank-major TILE split + one NoC transfer per block | small WIN, not graduated | on the graduated op: Q2218 7 926 / 7 989 → 7 756 / 7 744 (−2.6 %, inside noise); Q2224 2 565 / 2 510 → 2 426 / 2 416 (−4.6 %); Q2187 flat | measured regression on dead-face shapes: Q2185 16 944..17 020 → 19 368 / 19 770 (+15 %), Q2186 +4.8 %. L1 inexpressible |

Options measured, not graduated:
- **Endpoint choice per core instead of per transfer:** F317 335 263 vs 323 747, Q2215 2 764 vs 2 264. Worse.
- **Endpoint by fewest hops:** F322 1 446 776. Round-robin over all 3 nodes corrupts output (33–62 % wrong), because
  the third node aliases other memory.
- **Reader moved to NoC1 to use two nodes:** F322 1 575 471. Regression.
- **Batched loads in the movers (faster asm):** compaction alone 476 → 363 µs, but the full op is flat (1 475 167),
  and the batching adds nothing on top of the parallel split.
- **LUT variants of the DM-only convert:** 1 223 655..1 240 058. A 64 KiB table costs ≈ 18 µs per launch to load.
- **Precision:** no option traded precision. This op has no compute-config knob, and every variant was bit-exact.

### What graduated, how widely, carve-outs (one commit each)
1. **`Perf 2: writer DRAM writes alternate between two NoC endpoints per bank`** (`kernels/gen_typecast_dram_endpoint.hpp`).
   - Every writer issuing on NoC1 alternates, per DRAM transfer, between the bank's NoC1-preferred node and its
     NoC0-preferred node: the R1/R2 writer, the R0 page-mode copy writer, and the split writer.
   - L1 and non-DRAM addresses pass through unchanged.
   - No carve-out. Large whole-tile DRAM cells read +2–3 % in repeated alternating runs, inside the 2–3 % noise
     band (see the guard table):
     - Q2218 7 855 / 7 834 → 8 058 / 7 998 / 8 059
     - F316 4 818 / 4 787 / 4 849 → 4 944 / 4 924 / 4 873
     - Q2186 8 854 / 8 704 / 8 819 → 9 056 / 9 036 / 8 859
     - F324 1 413 / 1 405 / 1 419 → 1 447 / 1 457 / 1 451
     - Q2203 1 123 / 1 116 / 1 114 → 1 155 / 1 150 / 1 153
   - Correctness: the third node aliases other memory, and DRAM is not cleared between processes, so a lost write
     could read back an earlier correct result. All 65 production cases therefore also pass with the output buffer
     poisoned with random bytes before the launch (`_coord2/test_poison_golden.py`). Control: the same test fails
     F317 when its writes are stubbed.
2. **`Perf 2: R2 row moves split across the DM RISC and the idle TRISCs`** (`kernels/gen_typecast_rm_rows.hpp`
   `lead_block` / `help_block` / `compact_part` / `expand_part`, compute `G6_RM_MOVERS`, mailbox CB 4).
   - It replaces the single-RISC compact/expand calls on every R2 cell. The old calls are deleted; no dual path.
   - The GO/DONE counters are the tiles_received registers of the unused CB ids 8..13. BRISC firmware has the TRISCs
     zero every CB register (`RUN_SYNC_MSG_INIT_SYNC_REGISTERS`) before any kernel starts, so a stale counter from
     the previous launch cannot be seen.

### Whole-op result and guard set (every cell > 32 tiles; base = d04372e, final = 5b975e7 + zones; stock where checked)
| case | base | final | stock |
|---|---|---|---|
| F322 | 1 495 318 | 1 205 677 (−19.4 %) | 14 603 734 (operator) |
| F317 | 353 381 | 312 088 (−11.7 %) | 3 642 431 (operator) |
| Q2215 | 3 050 | 2 291 (−24.9 %) | |
| Q2188 | 1 761 | 1 484 (−15.7 %) | |
| Q2219 | 1 798 | 1 546 (−14.0 %) | 2 830 (operator) |
| Q2192 | 1 255 | 1 164 (−7.3 %) | |
| Q2209 | 2 488 | 2 430 | |
| Q2185 / Q2187 / Q2190 / Q2224 | 16 852 / 7 443 / 4 913 / 2 516 | 16 928 / 7 436 / 4 883 / 2 496 | Q2187 8 431 |
| Q2218 | 7 917 (rechecks 7 855, 7 834) | 7 987 | 8 112 (margin 1.016; was ≈ 1.03) |
| Q2186 | 8 699 (rechecks 8 854, 8 704, 8 819) | 8 984 | 17 483 |
| Q2203 / Q2212 | 1 118 / 1 053 | 1 153 / 1 048 | 1 243 / 1 110 |
| F315 / F316 / F319 / F320 / F323 / F324 | 1 659 / 4 798 / 1 647 / 1 415 / 1 331 / 1 411 | 1 689 / 4 869 / 1 687 / 1 447 / 1 348 / 1 446 | F316 5 192, F324 1 770 |
| Q2189 / Q2220 (R0 copy) | 724 / 744 | 725 / 738 | |
| P22 / P31 / P39 / P46 / P50 (L1, nothing changed for them) | 2 187 / 5 006 / 16 849 / 3 112 / 9 101 | 2 239 / 5 030 / 16 715 / 3 116 / 9 136 | |

- **No regression beyond the noise band.** P22 moved +2.4 % with no effective change (L1: the endpoint rewrite is a
  pass-through, and the movers are R2 only), which sizes the band on this board.
- **Every cell checked against stock still beats it.** The thinnest margin is still Q2218, now 7 987 vs 8 112. This
  is the one cell to watch in the operator's paired re-measure. `tile_bank_affine` would win back about 2.6 % there,
  at the price of a second TILE split path with a carve-out.

### Operator candidates
- operator candidate 1a (writes on the second NoC): not graduated - regression; split writes/reads across NoC0/NoC1 measured F322 1 494 051 -> 1 500 739..1 559 096, F317 353 063 -> 382 463..389 781 - the writes are not NoC-link bound.
- operator candidate 1b (each DRAM bank through more than one NoC endpoint): graduated - F322 1 495 318 -> 1 316 980 (endpoint alone), 1 205 677 final; F317 353 381 -> 322 067, 312 088 final.
- operator candidate 2 (bank-affine TILE assignment): not graduated - affinity alone is flat (Q2218 7 982 -> 7 924..8 153) and spatially grouped cores are +9..10 %; with one transfer per block: Q2218 7 926/7 989 -> 7 756/7 744 (inside noise), Q2224 -4.6 %, Q2185 +15 % (needs a carve-out and a second split path).

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| `TensorAccessor::get_noc_addr` (DRAM interleaved) | capability | It always routes a bank's traffic through the ONE NoC node that `dram_bank_to_noc_xy[noc][bank]` names. No API selects or rotates among a bank's other valid entry nodes. On Blackhole, NoC1 can also reach the bank through its NoC0-preferred node, and the third node aliases other memory, so the valid alternates need per-NoC knowledge the accessor does not expose. | 1 495 318 (F322) | 1 316 980 | `kernels/gen_typecast_dram_endpoint.hpp:40` (`WriteEndpointSplit`), used at `kernels/gen_typecast_writer.cpp:106,142`, `gen_typecast_copy_writer.cpp:37`, `gen_typecast_split_writer.cpp:41-44` |
| no helper (cross-RISC work sharing of one CB block) | capability | No kernel_lib primitive lets a data-movement kernel hand part of a block's software work to the compute TRISCs and wait for it. That needs a mailbox, GO/DONE counters each written by one RISC, a launch-safe reset, and the MATH thread's lack of a CB interface (it gets the mailbox address through `get_tile_address`). The raw stream-register handshake is in `gen_rm::lead_block` / `help_block`. | 1 321 182 / 1 314 264 (single-RISC movers, F322) | 1 204 817 / 1 200 881 | `kernels/gen_typecast_rm_rows.hpp:240,264`; `kernels/gen_typecast_compute.cpp:107,123` |

## Launch cost in a replayed trace (2026-12-02)
- Finding: the Qwen3.8-27B demo replays its prefill and decode as traces, and with the 22 g6 ops in place it ran slower on the host clock (time to first
  token 6.0 -> 7.3 ms, decode 380 -> 364 tokens/s) although the device kernel time of the replaced calls fell. DEVICE KERNEL DURATION does not
  see the launch: tt-metal writes the binaries, launch message and configuration once per core range of a program, about 0.8 us per range, at
  every launch, and a short program waits for it.
- Cause here: the Perf 1 bank-adjacent placement (`_tile_core_order`) put a small cast (25 tiles) on cores scattered over the grid, one
  single-core range per core: 22.7 us per call in a trace against 3.6 us for ttnn.typecast (host-clock probe, 16 calls per trace, replayed).
- Change: `BANK_PLACEMENT = False` (the knob is in the cache key): the cores of a small cast stay in the row-major order (one or two ranges).
  Replayed trace, us per call, ttnn / g6 before / g6 now: Qwen 2221 3.63 / 22.74 / 3.95; 2210 3.66 / 22.73 / 3.98; 2232 3.62 / 22.76 / 3.97.
  Over 60 production forms (sum of one call each): ttnn 331.8 us, before 494.5 us (30 forms slower than ttnn), now 273.2 us (7 slower).
- Device time (A/B against stock, 65 production scenarios, same session): 65 of 65 faster before and after; sum of the g6 times 1,654.8 -> 1,646.1 us.
- New test: test_gen_typecast_launch_cost.py (the launch of four decode casts is within 1.3x + 4 us of ttnn's).

## ttnn call signature and native fallback (2026-12-03)
- **Date**: 2026-12-03
- **What was done**: `gen_typecast` now takes every call form ttnn.typecast takes (same positional and keyword arguments). The generated entry point is kept as `_gen_typecast_strict`; the public `gen_typecast` wraps it.
  - A call the op cannot take (refused before any program is built: dtype, layout, rank, placement or an argument this op does not have) runs ttnn's own `typecast` and returns what ttnn returns, so the op never takes fewer calls than ttnn. `FALLBACK_CALLS` counts them; `NATIVE_FALLBACK = False` gives back the strict contract (a refusal raises). The golden suites and the unit tests of this op set it to False (conftest fixture `_strict_no_native_fallback`).
  - The signature helpers are named `_sig_refuse` / `_sig_same_placement`, so they cannot shadow an op's own `_refuse`.
- **Tests**: golden and unit suites unchanged in what they check (strict contract); ttnn's own unit tests run against the op through a shim: see the group 6 notes.

## Refinement 6 — gen_typecast answers every ttnn.typecast call itself (no native fallback)
- Date: 2026-12-03
- What was done:
  - **No fallback.** `NATIVE_FALLBACK`, `FALLBACK_CALLS`, `_prefer_native` and the `ttnn.typecast` call are gone; the public
    `gen_typecast` is the strict entry point (`_gen_typecast_strict` is an alias). The frozen golden conftest still saves /
    restores the old flag around every test, so the module answers a read of that one legacy name with `False` (module
    `__getattr__`, no behaviour behind it). The unit-test conftest no longer touches it.
  - **Argument forms** (as ttnn.typecast): `(x, dtype)`, `(x, dtype=...)`, `(x, input_dtype, output_dtype)` (a wrong
    `input_dtype` raises, as ttnn does), `memory_config=` (output placement; a different memory layout kind raises, as
    ttnn does), `output_tensor=` (written and returned; a dtype mismatch raises RuntimeError "dtype should match", as
    ttnn), `sub_core_grids=` (the op runs on exactly those cores).
  - **Host tensors**: converted on the host (truncate, then saturate to the integer range — ttnn's host semantics), no
    device program. **Empty tensors**: output allocated, no program (ttnn skips the launch too).
  - **dtypes**: SUPPORTED dtype / output_dtype = bf16, fp32, bfloat8_b, bfloat4_b, int32, uint32, uint16, uint8, int8,
    fp8_e4m3; rank 1..8. Every integer / float pair runs ONE compute element (typecast_tile per pair; the custom int32→bf16
    RNE element kept); bit-identical pairs (uint32↔int32, a dtype to itself) take the R0 byte copy when both tensors are
    interleaved in one buffer type. int8 tensors sit in UInt8 CBs with the Int8 arm passed to compute as `G6_IN_DF` /
    `G6_OUT_DF` (typecast.h's Wormhole/Blackhole convention). fp8_e4m3 (ROW_MAJOR-only) converts to / from bf16 / fp32 in the
    unpacker / packer. Compute config: 32-bit DEST for any integer or fp8 side (fp8: program.cpp requires it), except
    uint16 → bf16 / bfloat8_b / bfloat4_b, which needs 16-bit DEST (measured: 32-bit DEST is off by 2^16 on half the values;
    16-bit DEST matches ttnn bit for bit). Block-float outputs mask the padding columns for 2- and 4-byte sources.
  - **Placements**: new regime **R7 `shard_resident`** — TILE, input and output 2D-sharded in L1 with one shard spec: both CBs
    are the resident shards (`cb_descriptor_from_sharded_tensor`), compute converts the shard in one block, zero NoC bytes.
    New regime **R6 `rm_page_stream`** — ROW_MAJOR placements R2 does not take (sharded / ND-sharded / DRAM-sharded, a
    placement change, sub_core_grids, rows too long for R2's staging): one page per slot of pseudo-tiles, long pages in
    chunks (`RM_PAGE_CHUNK_TILES`), `RM_PAGE_BLOCK_PAGES` pages per block, CB budget `RM_PAGE_L1_CB_BYTES` when a tensor
    is in L1. R1 takes every other TILE call through the TensorAccessor (sharded, ND-sharded, DRAM-sharded, placement
    change, sub_core_grids via `split_over_cores`). Production calls (interleaved, same buffer type, no sub_core_grids) take
    exactly the R0 / R1 / R1-split / R2 programs of Refinement 5 (device code unchanged for them).
  - Program cache key: placements are keyed by (layout, buffer type) when interleaved, by the full memory config otherwise;
    R7 descriptors are not cached (the CBs carry the tensors' buffers).
  - Reused: R0/R1/R2 regimes and kernels, the compute chain, the R1 reader / writer (TensorAccessor). Added: page reader /
    writer (R6), shard handshake kernel (R7), argument handling, host conversion, the refusal-counting shim
    (`tests/plugins/gen_typecast_shim.py`, `-p tests.plugins.gen_typecast_shim`).
- Accuracy achieved: bit-exact against ttnn.typecast for every integer destination and the bit-identical pairs; float
  destinations within ttnn's own test tolerances (int32 → bf16 is rounded once by stock and twice — exactly as torch — here;
  block floats within one quantization step). ttnn's own typecast tests pass with gen_typecast in place of ttnn.typecast.
- ttnn's own tests through the shim (ttnn.typecast → gen_typecast, refusals counted, no fallback):
  - test_eltwise_typecast / test_typecast_int / test_typecast_sharded / test_typecast_program_cache: 1465 calls, 0 refused
    (real pass 653 passed, 452 skipped by ttnn itself); one later rerun counted 1 L1 OOM inside the precompile collect pass
    (allocations accumulate across stashed bodies there), none in the real pass.
  - every other test that calls ttnn.typecast (unary, math, binary_int32, ternary, mixed_dtype, tiebreak, conv3d,
    comparison_mode, torch_conversion, copy, nightly copy_ops / layernorm / kda / sparse sdpa / generated bf8b unary /
    dram_reads_large): 564 calls, every one answered; the only raises are the two the tests expect (mismatched
    preallocated output dtype). Not run: the multi-device all_gather tests and the moe single-card helper (no mesh here).
- Golden test progress: 71/71 (65 production cells + regression tests). Unit dir: 124 passed + 49 in the new replay test.
- A/B against stock, 65 production scenarios (device kernel ns, BH chip3, in-process profiler, median of launches 2..5;
  `bench_r6_ab.py`): 57 faster than stock (F322 1.193 ms vs 14.60 ms, F317 0.313 ms vs 3.645 ms, Q2185 16.7 vs 33.7 µs, P39
  17.0 vs 26.0 µs, ...). Ties / losses, all < 32 tiles and about 1 µs: Q2194 1023–1039 vs 1003–1020, Q2197 938–997 vs
  951–956, Q2198 937–960 vs 906–932, Q2200 1016–1023 vs 1010–1014, Q2203 ≈ 1234 vs 1236–1244, Q2206 1062–1064 vs 1062,
  Q2207 974–984 vs 969–986, Q2212 1144–1159 vs 1116–1122, Q2221 1104–1127 vs 1080–1102, Q2232 1093–1118 vs 1066–1078.
  **None of them changed with this refinement**: an A/B with this refinement's kernel edits reverse-applied measured the
  same (Q2198 953 vs 959, Q2232 1093 vs 1110, Q2212 1144 vs 1156, all within the ±2 % band); Refinement 5's "65 of 65
  faster" was measured with Tracy on chip1, and on this chip the decode-size bf16 → bf8b / fp32 casts sit at stock's time.
- Issues encountered: uint16 → 16-bit floats needed 16-bit DEST; an ND-sharded ROW_MAJOR row with W not a multiple of the
  shard width has ceil(W / shard_w) pages; a 1.28 MB L1 row page leaves too little L1 under it for 147 KB of CBs (R6 L1
  budget); stock ttnn rejects sub_core_grids on ROW_MAJOR, fp8 has no torch conversion (the replay test reads fp8 back
  through bf16).
- Tests added: `test_gen_typecast_ttnn_calls.py` (48 call forms, one per refusal reason of ttnn_unit_test_refusals.md and
  their dtype / placement variants, each compared with ttnn.typecast on the same input + a regime pin test);
  `bench_r6_ab.py` (A/B bench, not collected); `tests/plugins/gen_typecast_shim.py`. Updated: test_gen_typecast.py /
  test_gen_typecast_rm.py refusal tests (sub_core_grids, rank 5, uint32 → uint8 are supported now; the refusals left are
  ttnn's own).

## Perf 3 — perf tournament, round 3: the small-cell losses to stock (LA bf16 → bfloat8_b, LB bf16 → float32)

Goal (user's acceptance rule): every production case at or below stock `ttnn.typecast` in device kernel time. Before
this pass (operator table, cc700a3) the op lost 9 of 65, all ~1 µs cells with one tile per core. Every number below is
DEVICE KERNEL DURATION, median of launches 2..12, op and stock (or op before / after) in ONE profiler session on chip 1;
zones off in every timed run. Raw logs: `perf_experiments/_coord3/` (tables), subagent dirs below.

### Measured breakdown (Step 1) and ranked bottleneck
- Zones on (G6_TYPECAST_ZONES=1), Q2198 (1 tile, 1 core), cycles from BRISC firmware start: NCRISC kernel start 540 →
  DRAM read issued 695, landed 1244 → writer's `cb_wait_front` returns 1414 (compute leg ~170) → write issue
  1443..1710 → write barrier, BRISC kernel end 1968. The BRISC kernel starts at 622 but reaches its first CB wait only at
  1084: ~460 cycles of writer setup (endpoint-split init loop included). One tile = no overlap: the chain is serial, so the
  timeline IS the cumulative ablation (nothing hides behind anything).
- Whole-op ablation (all three kernels stubbed at once): Q2198 82 ns, Q2212 (40 cores) 193 ns. With EMPTY kernels the
  40-core program still shows the same first-to-last kernel start skew (1013..1236 cycles) as the full op (1006..1241):
  **the start skew is placement / dispatch, not binary size** — this refutes the operator's inference that the 2x writer
  binary drives the LA skew. Stock (black box, profiler core list) places LA cells column-major (40 cores = 4 full
  columns, skew ~120..150 cycles); the op places them row-major (~210..235).
- Ranked (no DRAM / NoC roofline applies: cases_roofline 0.005..0.22 µs, launch-bound): (1) writer tail on the serial
  chain (setup + per-write address rewrite + ack), (2) start skew of LA (placement), (3) compute leg ~170..200 cycles,
  (4) reader head (already minimal: NCRISC span op 435 vs stock 447 ns).

### Portfolio and verdicts
| idea | owner / dir | verdict | measured (before → after, ns) | domain |
|---|---|---|---|---|
| lean TILE writer: no DRAM endpoint split | subagent, `perf_experiments/lean_tile_dataflow/` | **WIN** (with a measured carve-out, below) | Q2198 952→876, 945→887, 945→889; Q2207 970→912; LA Q2197 950→905, Q2194 1032→987, Q2200 1008→983, Q2206 1058→1027, Q2221 1107→1057, Q2232 1113→1064, Q2212 1141→1104; Q2227 (L1) 565→529 | TILE writer; carve-out where writes/bank ≥ 14 |
| — same, other trims (address table before wait, stateful writes, no last-block flush, single write spanning live faces, reader twin) | same dir | NULL | each within noise of `noep` or slower (Q2198: pre 921, state 892..902, lean 899, wspan 890) | — |
| — posted writes | same dir | not usable | Q2198 672..680 but breaks the exit rule (no write ack before exit) | — |
| lean compute leg for packer-only arms (raw copy+pack, push before release, skip no-op typecast init) | subagent, `perf_experiments/lean_pack_compute/` | NULL | leg 198→183 cycles at best (push-before-release, ~8 ns); kernel times flip sign between sessions (Q2198 950/939 → 942/947) | bit-exact everywhere; not graduated (gain < noise, would add a raw-LLK bypass) |
| split writer (R1 sub-tile split) without the endpoint split | coordinator (spread of idea 1) | **WIN** | 2+2 alternating sessions: F320 1475/1472→1451/1455, F323 1385/1384→1360/1368, F324 1478/1479→1461/1452, Q2231 1003/1003→985/981, F318 1361/1367→1352/1354 | split cells (all < 14 writes/bank) |
| column-major core placement (R1, whole-tile and split) | coordinator | NULL (mixed) | skew drops to stock's (105..139 cycles) but kernel time does not follow: stock/op over 2+2 sessions Q2197 1.057/1.058 → 1.027/1.014 (**worse**), Q2221 1.006/1.007 → 1.020/1.019, others within noise | reverted |
| fewer cores (2 / 4 tiles per core), operator candidate 2 | coordinator | REGRESSION | Q2194 993 → 1039 / 1230, Q2206 1022 → 1119 / 1299, Q2212 1099 → 1174 / 1336, Q2232 1075 → 1141 / 1290 | — |

Operator candidates:
- **operator candidate 1 (lean whole-tile path for one tile per core): graduated in part** — the measurable component is
  the writer's endpoint split (init loop + per-write rewrite), now off on TILE except the carve-out; reader trimming had no
  headroom, a lean pack-thread start measured null (compute leg row above). Before → after: Q2198 954 → 881..887,
  Q2207 977 → 909..916, LA 950..1145 → 916..1106 (table below).
- **operator candidate 2 (fewer cores for small bf16 → bfloat8_b): not graduated — REGRESSION** — 2 tiles/core +5..10 %,
  4 tiles/core +20..25 % (row above); the start-skew saving it targets is also not convertible into kernel time (the
  column-major placement removes the skew and measured mixed).

### What graduated, how widely, carve-out (one commit: "Perf 3: ...")
- R1 writer (`gen_typecast_writer.cpp`, TILE branch) and R1 split writer (`gen_typecast_split_writer.cpp`): plain DRAM
  writes are now the default; the endpoint split (Perf 2) runs only under a new compile-time switch `ep_split`. The RM
  writer keeps it unconditionally (Perf 2's measured win). The R0 page-mode copy writer is untouched: no production cell
  runs it, and its nearest measured regime is large RM traffic, where the split won.
- **Carve-out, earned by a measured material regression**: the first whole-sweep after removing the split everywhere on
  TILE showed Q2215 [8,1024,12] +34 %, Q2188 +17 %, Q2219 +15 %, Q2192 +14 % (all bf16 → fp32, several writes per bank).
  Confirmed in 2+2 alternating sessions (with split / without): Q2192 1199/1204 → 1362/1381, Q2188 1507/1494 →
  1775/1779, Q2219 1556/1559 → 1759/1750, Q2215 2284/2253 → 3044/3013, Q2190 4930/4886 → 5018/5008. The separator
  across every measured cell is DRAM write transfers per bank: without the split faster up to 12.25 (Q2210 8, Q2203 8,
  F319 8, F320 / F324 12.25), slower from 16 (Q2192 16, Q2188 30, Q2219 32, Q2215 64), flat from 128 (Q2185, Q2186,
  Q2218). Host: `ep_split = DRAM output and writes >= EP_SPLIT_MIN_WRITES_PER_BANK (14) x num_banks`
  (`_ep_split`, `_tile_write_transfers` count live-face segments exactly). Written as the exception (high write traffic
  keeps the old path), so the lean path covers every small and every L1 cell.
- Carve-out verified (HEAD vs final, 2+2 alternating sessions): Q2192 1204/1210 → 1198/1199, Q2215 2301/2288 →
  2247/2265, Q2188 1496/1487 → 1474/1513, Q2219 1553/1547 → 1560/1550, Q2190 4961/4945 → 4904/4902; wins kept: Q2198
  948/962 → 891/887, Q2210 1144/1154 → 1076/1086, Q2203 1224/1239 → 1187/1183, Q2212 1153/1144 → 1102/1113, F320
  1473/1469 → 1452/1454, F324 1458/1467 → 1444/1439, Q2231 999/997 → 981/991.
- Instrumentation: no new stage; the existing G6_ZONEs of both writers are unchanged and cover both arms of the switch.

### Whole-op result: LA and LB, stock/op in three sessions (BENCH_IMPL=ab; s1 = the final 65-case sweep)
| case | shape | stock / op ns (s1; s2; s3) | stock/op (s1; s2; s3) | before (operator) |
|---|---|---|---|---|
| Q2197 | [1,1,31,256] bf8b, 8 t | –; 992/919; 956/916 | ≥1.0 (sweep); 1.079; 1.044 | 0.974..1.010 |
| Q2194 | [1,1,64,256], 16 t | 996/995; 1003/996; 1001/996 | 1.001; 1.007; 1.005 | 0.970..0.984 |
| Q2200 | [1,1,33,256], 16 t | 997/980; 1004/973; 1004/980 | 1.017; 1.032; 1.024 | 0.980..1.002 |
| Q2206 | [1,1,77,256], 24 t | 1044/1045; 1051/1031; 1041/1031 | 0.999; 1.019; 1.010 | 0.978..0.992 |
| Q2221 | [1,1,100,256], 32 t | 1079/1064; 1084/1065; 1081/1067 | 1.014; 1.018; 1.013 | 0.967..0.979 |
| Q2232 | [1,1,128,256], 32 t | 1068/1061; 1086/1073; 1070/1060 | 1.007; 1.012; 1.009 | 0.966..0.979 |
| Q2212 | [1,1,129,256], 40 t | 1113/1106; 1115/1106; 1110/1101 | 1.006; 1.008; 1.008 | 0.965..0.973 |
| Q2198 | [1,31,12] fp32, 1 t | –; 922/881; 921/887 | ≥1.0 (sweep); 1.047; 1.038 | 0.952..0.971 |
| Q2207 | [1,77,12] fp32, 3 t | –; 969/909; 970/916 | ≥1.0 (sweep); 1.066; 1.059 | 0.991..1.005 |
(s1 values for Q2197 / Q2198 / Q2207 are in `perf_experiments/_coord3/sweep_final_table.txt`, all ≥ 1.03.)
Q2206 reads 0.999 in one session and 1.010..1.019 in the other two: parity within the 2..3 % noise band, no loss.
The LA cells sit near parity, not below it: the remaining gap to a clear win is the row-major start skew, which the
placement experiment showed is not convertible into kernel time here.

### Guard set (no regression)
- Full 65-case A/B vs stock with the final code (`_coord3/sweep_final_table.txt`): 64 above stock, Q2206 at 0.999 (see
  above); min stock/op 0.999; F322 still ~12x.
- Cross-session drift vs the operator's table reached ±3 % (Q2209 +3.6 %, P50 +3.3 %, P39 +3.1 %; Q2209 runs a kernel
  identical to HEAD since its split stays on). Same-session HEAD vs final, 2+2 alternating: P39 16719/16999 →
  16886/16946, P50 9127/9326 → 9141/8864, Q2209 2424/2476 → 2450/2420, Q2218 8079/8043 → 7953/7976, Q2190 4899/4862 →
  4958/4863, P22 2255/2252 → 2222/2207, P31 4976/4993 → 4958/4984, P46 3144/3124 → 3113/3102: all within noise.
- Golden suite: 71 passed (before and after the carve-out).

### Helper bypasses — none
No raw-LLK path was added this round. The graduated change removes a raw NoC-address rewrite (Perf 2's endpoint split,
recorded in Perf 2's table) from the small TILE cells and narrows it to high write traffic per bank; its kernel-head
justification in `gen_typecast_dram_endpoint.hpp` stands. The only raw-LLK candidate (push-before-release compute,
`lean_pack_compute`) measured within noise and was not graduated.
