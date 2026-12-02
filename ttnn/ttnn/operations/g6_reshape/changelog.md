# Changelog: g6_reshape

## Phase 0 — Core Implementation
- **Date**: 2026-11-27
- **What was done**: initial implementation via the incremental pipeline (planner → implementer → verifier, two verifier passes). Output-stationary face-row gather: one `generic_op`, one data-movement kernel source run as two movers per core (RISCV_1/NoC0, RISCV_0/NoC1), gather → await → permute → store per block. Regimes: `tile_face_row` and `tile_element_run`.
- **SUPPORTED at Phase 0**: dtype=[bfloat16, float32], layout=[TILE_LAYOUT], DRAM interleaved, rank 1..4 on both sides, any last two dims. The second verifier pass added float32: the tile kernel already moved 4-byte elements bit-exactly, and TILE is float32's production layout.
- **Accuracy achieved**: bit-exact. PCC=1.000000, max_abs_err=0, mean_abs_err=0, rel_rms_err=0, max ULP=0, got/true ratio exactly 1.0. Measured on 5 shapes with `test_g6_reshape_precision_baseline.py`: 3 bf16 `tile_face_row`, 1 bf16 `tile_element_run`, 1 fp32 `tile_element_run`.
- **Golden suite at Phase 0**: with `EVAL_CAPTURE_L1=0`, 28 / 28 supported cells pass, out of 59 total (25 `xfail_expected`, all int32/uint32 ROW_MAJOR; 6 regression tests without axes, all passing). In the graded default run, 27 / 28 pass; the trace cell and 4 validation regression tests fail for harness reasons H1/H2 (`verification_report.md`). Both runs show 0 xpass_drift and 0 xfail_wrong_mode.
- **Issues encountered**: none in the kernel. Verifier fixes, first pass:
  - one sizing helper feeds the BB-05 cap, the CB sizes and the plan report;
  - one `MOVERS` placement table;
  - new `MAX_BLOCK_ATOMS` knob;
  - knobs added to the descriptor-cache key (BB-07);
  - tile-table `--dev` ASSERT;
  - `max_blocks_per_mover` in `describe_plan`;
  - dead constant removed.

  Second pass:
  - float32 added to SUPPORTED on probe + golden evidence (7 cells xfail → pass);
  - plan-CB tile table sized by `block_atoms` instead of `block_atoms·atom_rows`. The ledger had claimed the wrong bound; bf16 L1 peaks drop, e.g. 12672 → 12416 B on `(1,1,16,4608)→(16,1,4608)`;
  - ledger and design CB table corrected;
  - acceptance and precision tests made dtype-generic, with fp32 FLUX, fp32 special-value and fp32 multi-block knob coverage.
- **Tests added**:
  - `test_g6_reshape.py`: acceptance, including `test_block_knobs` (multi-block, depth-2, one-mover and one-core paths, bf16 and fp32) and `test_float32_*`;
  - `test_g6_reshape_debug.py`;
  - `test_g6_reshape_precision_baseline.py`.
- **Perf reference (profiler build, device kernel ns)**:
  - bf16 `(16,1,5120)→(1,1,16,5120)` 8783, `(1,1,16,4608)→(16,1,4608)` 6974.
  - fp32 FLUX cells 1.8–2.2 µs on 110 cores.
  - Small bf16 cells ≈ 2.0 µs on 8–48 cores.

  The mover is RISC-V-cycle-bound, about 250 ns per output face-row (zone profile in `verification_report.md`).

## Refinement 1 — Integer ROW_MAJOR regime (int32, uint32; ROW_MAJOR)
- Date: 2026-11-27
- What was done:
  - SUPPORTED: dtype += int32, uint32; layout += ROW_MAJOR_LAYOUT (one change, per the spec rule). No EXCLUSIONS.
  - New regime `rm_row_gather`, chosen on the host for ROW_MAJOR inputs; still exactly one `generic_op` per call. Kernel `kernels/g6_reshape_rm_mover.cpp` uses the same skeleton (gather → await → permute → store, two movers per core on RISCV_1/NoC0 and RISCV_0/NoC1).
    - Atom = one `A`-byte (DRAM alignment) chunk of an output page slot.
    - Atoms are folded bank-affine on the device, ordered by (bank, page/NB, chunk) using `NUM_DRAM_BANKS`, so a mover's block is consecutive bytes of one bank. It stores as one write per (block, bank).
    - Reads are A-aligned covering runs inside one input page, with a read-through gap of up to `RM_READ_GAP_BYTES` (new knob, default `A`, part of the cache key). For `[1,W]→[W,1]` each mover's strided elements come in as one read.
    - Permute is a strided copy: one plan entry per input-row piece, no per-element 64-bit math. It is generic over element sizes 2 and 4, so bf16/fp32 ROW_MAJOR work through the same code.
  - Reused: the mover skeleton, `MOVERS` placement, block knobs, descriptor cache and `describe_plan`. The core/mover split is now `_split_atoms`; the BB-05 block fit is now `_fit_block_atoms`, called by both regimes; the core-range and stage/image byte logic is in `_CoreRangesMixin`. The permute block operation was moved to `kernels/g6_reshape_permute.hpp` and is shared by both kernels; the tile kernel's behavior is unchanged.
  - Added: `_RmPlan`, `_rm_slot_bytes` (one source for the BB-05 cap, the CB sizes and `l1_bytes_per_core`), `_rm_compile_args`, the RM kernel, and RM rows in `l1_ledger.md`.
  - Why a second kernel source: the RM gather walk and store geometry share nothing with the tile path, and the compile-time-arg layouts don't overlap. The shared operation (permute) is shared code.
- **Harness fix (`tests/plugins/up_front_collect.py`)**: this hang is what failed the previous attempts' gates. It reproduces on the untouched Phase 0 tree and with a stock `ttnn.relu`.
  - The precompile warmup runs test bodies under NO_DISPATCH, with `torch.randn` replaced by zeros and shape-only `from_torch`.
  - The bf16 trace loose case's eager exact check can then pass on zeroed DRAM. `run_g6_reshape` goes on to capture an empty trace and `execute_trace` it, which hangs the device.
  - The plugin's `_drives_capture` only scans the test function's own source, so it misses the helper's trace path. After the warmup hang, the graded run errored on all 59 cells.
  - Fix: inside the collect window, the plugin's capture markers (`begin_trace_capture`, …) now raise. The body aborts after its eager ops are stashed, the exception is swallowed like any collect-pass failure, and the trace still compiles cold in the real pass. This is the skip behavior the plugin's docstring already describes.
- Accuracy achieved: bit-exact (exact gate) on every case. That includes full-range int32 (`int32_extremes`), uint32 with the high bit set, bf16/fp32 ROW_MAJOR, and int32/uint32 TILE.
- Golden test progress, harness runner `eval/eval_test_runner.sh` with precompile, graded default:
  - 54/59 passed, 0 hangs.
  - All 25 previously `xfail_expected` cells pass: 15 int32 RM, 5 uint32 RM, and 5 loose cases.
  - The 5 failures are the known harness caveats from Phase 0: H1 (the bf16 trace cell under `EVAL_CAPTURE_L1=1`: "program not in program cache during trace capture") and H2 (4 `test_validation_errors`, L1 peak 0).
- Perf baseline for Refinement 2 (profiler build, device kernel ns, 110 cores): `[1,4096]→[4096,1]` int32 **4610 ns**; `[1,3844]→[3844,1]` int32 4280 ns. Incumbent: 362.12 µs.
- Issues encountered: the precompile trace hang above. No kernel issues; first device run was bit-exact.
- Tests added: `test_g6_reshape_row_major.py`, 49 cases, plain and `--dev`:
  - every int32/uint32 RM production shape and the `[16]→[4,4]` sequence;
  - bf16/fp32/uint32 RM general geometries, including odd widths, wide rows and column→row;
  - int32/uint32 TILE;
  - the flagged-plan pin (`regime == rm_row_gather`, `num_cores > 1`, within the L1 budget) with extremes and `-1`;
  - an RM block-knob matrix: multi-block, depth 2, one mover, one core, no read gap.

## Refinement 2 — Speed up the perf-flagged int32 row-to-column profile (knob co-tune)
- Date: 2026-11-27
- What was done:
  - **Diagnosis** (device zones, flagged `[1,4096]→[4096,1]` int32, 110 cores × 2 movers): the read barrier (`g6.await`) dominated, at 1.2–1.3 µs median and 2.2–2.5 µs max. The input is ONE 16 KB page in ONE DRAM bank. The bank-affine fold gives each mover output pages NB apart, i.e. input elements 32 B apart, so 220 movers read ≈ 133 KB (8× amplification) from that hot bank.
  - **Lever 1, `RM_FOLD` (new knob, default `"linear"`; read_coalescing + bank grouping)**: atoms fold in stream order, so a block is one contiguous input range and each input byte is read once (≈ 28 KB total). The permute lays the image out bank-grouped (pages `p0+g, p0+g+NB, …` per group), so the store stays ≤ NB writes per block (the design's "~NB writes per mover"). The bank-affine path is kept as `RM_FOLD="bank"` (byte-identical to Refinement 1) and covered in the knob matrix.
  - **Lever 2, pre-issued reads (reader/writer pair with lever 1)**: under the linear fold a block's covering reads (one A-aligned run per input row) are known before the walk. They are issued first, and the walk overlaps their DRAM latency; the walk only re-derives the staging layout and ASSERTs that it matches. Await median 1.2 µs → 0.2–0.3 µs.
  - **Knob co-tune** (fresh descriptor per setting; a warm-up call absorbs a ~200–300 ns first-call-in-module penalty):
    - `MAX_CORES` 8/16/32/64/110: full grid best (64 cores: 3.6 µs).
    - `MOVERS_PER_CORE` 1: 4.4 µs (worse).
    - `MAX_BLOCK_ATOMS=10` at depth 1 or 2: ~4.3 µs (worse; per-block fixed cost).
    - `MOVER_NOCS` (noc_placement, new knob in the cache key; `MOVERS` no longer hardcodes the NoC): swapped placement is ~6% slower on the flagged shape and ~10% slower on tile `(16,1,5120)`, so the native `(NOC_0, NOC_1)` stays the default.
    - `bank_stagger`: no extra mechanism needed. Linear-fold movers start at different banks and write groups in bank order from their own start bank.
  - Reused: the RM mover skeleton, permute block op, cursor/advance, CB sizing (`_rm_slot_bytes`, unchanged bounds) and the knob/cache-key plumbing. Added: the `kLinearFold` CT arg (index 16), group offset/size computation, the pre-issue loop, the group store, and the `RM_FOLD` / `MOVER_NOCS` knobs.
- Perf (device kernel ns, profiler build, 110 cores, warm call):

  | Shape | Bank fold (R1 path) | Refinement 2 | Change |
  |---|---|---|---|
  | `[1,4096]→[4096,1]` int32 (flagged) | ≈ 4250–4400 | **≈ 2900** (2892 / 2898 / 2907 / 2932) | −33%; −37% vs R1's recorded 4610 |
  | `[1,3844]→[3844,1]` int32 | ≈ 4150–4350 | ≈ 2875–2920 | −32% |

  Tile guards are unchanged (no tile-kernel change): `(16,1,5120)→(1,1,16,5120)` 8.5–8.7 µs, `(1,1,16,4608)→(16,1,4608)` 6.83–6.87 µs. Incumbent 362.12 µs.
- Remaining profile (flagged, per mover; median ns):
  - launch to kernel start ≈ 500;
  - issue 100;
  - walk (`g6.gather`) ≈ 500;
  - await 200–300 (max ≈ 800, the hot bank);
  - permute ≈ 620 (19 one-word copies, ~45 cycles each);
  - store ≈ 320 (8 writes);
  - drain ≈ 185.

  The critical path is now the mover's per-unit RISC-V work (walk + permute ≈ 1.1 µs of ~2.3 µs kernel time). That is exactly Refinement 3's scope: plan-free permute for the linear fold, image-free stores, and roles split.
- Accuracy achieved: bit-exact (exact gate) on every case, including `int32_extremes`, the `-1` variant, uint32 high bit, bf16/fp32 RM, and int32/uint32 TILE.
- Golden test progress: targeted slice (`EVAL_CAPTURE_L1=0`, `-k "ROW_MAJOR or 16x1x5120"`) 26/26 pass: all 20 int32/uint32 RM cells, the 5 RM loose cases and a tile representative. The full suite is left to the harness gate.
- Issues encountered:
  - The first sweep's NoC "swap" patched `MOVERS`, which was not in the descriptor-cache key, so it re-ran the default program. The fake "win" was the first-call penalty. Fixed by making the NoC a cache-keyed knob (`MOVER_NOCS`) and adding a warm-up entry to the sweep.
  - The Tracy capture tool sometimes exits with code 3 (no new CSV); re-running is enough.
- Tests added:
  - `test_g6_reshape_perf_sweep.py`: guard-set correctness pin by default; `G6_PERF_SWEEP=1` / `G6_PERF_SWEEP2=1` run the knob sweeps under `--profile`.
  - `test_g6_reshape_row_major.py` knob matrix: `bank_fold`, `bank_fold_block5` and `linear_block7` settings, plus an fp32 `(2,33,40)→(66,40)` case (3 atoms per page; blocks start/end mid-page and span > NB pages). 66/66 pass under `--dev` (kernel ASSERTs on).

## Refinement 3 — Speed up the perf-flagged profile, phase 2 (per-unit mover cost)
- Date: 2026-11-27
- What was done (rm_row_gather, linear fold; tile kernel behaviour unchanged):
  - **Floor check** (Done-when clause): an empty kernel on the same 110 cores measures ≈ 290 ns; a reads-only ablation (R2's per-mover covering reads + barrier, then return) ≈ 1600 ns. R2's ≈ 2900 ns was far from it, so code changed.
  - **Lever 1 — plan-free permute ("store realization"/per-unit cost)**: under the linear fold the staged range is the input stream at a uniform row pitch (row r0's run starts at `lo0`, later rows at 0, every run but the last ends at the pitch), so stream element (r, c) sits at `stage − lo0 + (r − r0)·pitch + c·e`. The gather walk, the plan entries written to L1 and read back, and the plan CB are deleted; the copies run directly off the fold cursor after the barrier, bank group by bank group, each group fenced and written as soon as it is copied. A compile-time fast path for whole-page atoms inside one input row (`[1,W]→[W,1]` family) does one compile-time-sized copy per atom with an incremental in-row index (no per-atom division). Group write addresses are computed between issue and barrier (in the read-latency shadow). Effect: flagged ≈ −5% (the walk had already been overlapped with the DRAM latency by R2), `[1,3844]` −7%. An incremental-cursor variant for the general path measured slower than recomputing divmod per atom and was dropped; a single-fence-before-all-writes variant was within noise and dropped in favour of per-group write/copy overlap.
  - **Lever 2 — shared per-core read (`RM_SHARED_READ`, "mover roles" lamp)**: per-core await profiles showed a strong spatial gradient (90 ns near → 1.4 µs far) and, with NoC1's reads removed, NoC0's await was unchanged: the tail is a per-NoC request queue at the single DRAM bank holding the 16 KB input page. Now one mover per core issues the covering read of the whole core range into a pooled staging CB (mover 0's stage CB, both slots; mover 1's not allocated), and hands it to its partner through a local semaphore. Readers alternate NoCs by core checkerboard → 55 requests per NoC instead of 110. Applies when every mover has a single block (else falls back to per-mover reads). −25%.
  - **Lever 3 — bank split (`RM_BANK_SPLIT`)**: with the core's range staged once, mover m takes bank groups m, m+2, … of the whole core range instead of a stream half, so each issues ≤ NB/2 writes (4 instead of 8 on Blackhole) with the same atom count (exact for even NB; kernel static_assert + ASSERT). Whole-page atoms only. −8%.
  - Shared code: `copy_run`, `begin_image`, `fence_image` factored out of `permute_block` in `g6_reshape_permute.hpp` (tile kernel calls the same `permute_block`, unchanged semantics).
  - Reused: the RM mover skeleton, linear fold / bank-group image layout, `_split_atoms`, `_fit_block_atoms`, `_rm_slot_bytes`, the knob/cache-key plumbing, `describe_plan`. Added: `stream_range`/`issue_range` lambdas, the plan-free copy loop, CT args 17–21 (shared read, semaphore id, bank split, mover index, movers), RT args 2–4 under the shared read (core range, role), `_RmPlan.mover_runtime_args`, knobs `RM_SHARED_READ`, `RM_BANK_SPLIT` (both in the cache key, both reported by `describe_plan`), a semaphore descriptor.
- Perf (device kernel ns, profiler build, 110 cores, warm call, same session):

  | Shape | R2 | + lever 1 | + lever 2 | + lever 3 (shipped) |
  |---|---|---|---|---|
  | `[1,4096]→[4096,1]` int32 (flagged) | 2915 | ≈ 2750–2880 | 2036 | **1878** |
  | `[1,3844]→[3844,1]` int32 | 2897 | 2691 | 2010 | **1844** |
  | bf16 `(16,1,5120)→(1,1,16,5120)` | 8561 | — | — | 8516 (unchanged path) |
  | bf16 `(1,1,16,4608)→(16,1,4608)` | 6821 | — | — | 6812 (unchanged path) |

  Incumbent 362.12 µs.
- Remaining profile (flagged, per mover, median / max ns): issue ≈ 115 (readers only), await 450 / 900 (NoC0 readers' hot-bank tail), permute+store ≈ 490 (19 one-word copies, 4 fences, 4 writes), drain ≈ 190. Remaining headroom is the hot-bank tail: next lever would be fewer readers per NoC (core-pair read + L1→L1 forward) or spreading requests over the bank's alternate NoC endpoints; not attempted (separate scheme change, uncertain net win).
- Accuracy achieved: bit-exact (exact gate) on every case: `int32_extremes`, the `-1` variant, uint32 high bit, bf16/fp32 RM, int32/uint32 TILE.
- Golden test progress: targeted slice (`EVAL_CAPTURE_L1=0`, `-k "ROW_MAJOR or 16x1x5120 or loose"`) 35/35 pass; the full suite is left to the harness gate.
- Issues encountered: the Tracy capture tool intermittently exits with code 3 (no CSV); re-running is enough. `G6_ABLATION=1` added to the perf-sweep harness so stubbed-kernel ablation runs record timing without the bit-exact assert.
- Tests added: `test_g6_reshape_row_major.py` knob matrix += `per_mover_read`, `no_bank_split`, `shared_8_cores` settings and two cases (`(3,10)→(5,6)` int32: whole-page atoms straddling input rows under the bank split; `(1,4095)→(1365,3)` bf16: 6-byte half-word copies); the flagged-plan pin asserts `shared_read` and `bank_split`. 100/100 under `--dev`; unit directory 173 passed.

## Perf 1 — fan-out perf tournament on the tile mover (focus: q553; guard: L0)
- Date: 2026-11-28. Board: Blackhole p150b, chip 0, 1350 MHz. Times are `DEVICE KERNEL DURATION [ns]`, profiler build, median of launches 2..12 (`generated/meta/g6_reshape/bench/bench_cases.py`, BENCH_CASES form), one process per case. Differences within ~2–3 % are treated as noise.
- Focus: INPUTS q553, bf16 TILE DRAM-interleaved (1,1,6,256)→(1,1,1536), `tile_face_row`, 48 atoms on 48 cores, one per core (the only production case not faster than stock in the operator's A/B). Mandatory guard: the flagged loose case L0 (int32 RM [1,4096]→[4096,1], 1886 ns, must not grow). SUPPORTED unchanged.
- The operator's findings are confirmed: before this pass q553 was op 1735 / stock 1739 ns (my run), a tie.

### Measured breakdown (q553, before)
- Only mover 0 (NCRISC) works; mover 1 (BRISC) runs an empty 101 ns kernel. BRISC and NCRISC kernels start together, so the idle kernel does not lengthen the span. Start skew across cores is about 170 ns.
- NCRISC per-core zone timeline (median ns): kernel start→gather 65, `g6.gather` 440 (walk + plan writes + issuing 2 × 32 B reads), `g6.await` 275 (DRAM read latency), `g6.permute` 186 (2 face-row copies + flush/invalidate/fence), `g6.store` 273 (re-reading the tile table + 2 × 32 B writes), `g6.drain` 180 (write acks). Kernel total 1531 ns.
- The stages run in series on one RISC with nothing overlapping except reads in flight at the end of the gather, so the timeline itself is the ablation. The host_move_list experiment confirmed it with peeled floors: an empty kernel on the same cores is 185 ns; compile-time-constant transfers alone are 856 ns, or 805 ns split over both RISCs.
- Roofline (/perf-ceiling-dm): about 13 ns DRAM bound. No NoC or DRAM resource binds. The headroom is about 900 ns of RISC-V overhead in walk/plan/permute/store on top of one DRAM read round trip plus one write-ack round trip (about 460 ns, irreducible).
- Ranked bottleneck: gather walk (440) > store (273) ≈ await (275, irreducible) > permute (186) > drain (180, irreducible).

### Portfolio floated (3 perf-part-optimizer subagents, in parallel)
1. `planfree_tile_mover`: plan-free / lean tile mover with closed-form sources, cheaper arithmetic, direct stores from staging, and write lists built in the read shadow (operator candidate 1).
2. `two_mover_split`: use both movers when a core owns one atom (sub-atom half split, 24×2 cores, lone mover on BRISC, drop the idle kernel) (operator candidate 2).
3. `host_move_list`: the host precomputes every transfer into runtime args, so the device does no walk; this also measures the launch floor.

### Per-idea verdicts (q553 unless noted; each subagent's own baseline run in its session)
- **planfree_tile_mover: WIN.** Menu: `pf_image` (fully plan-free walk replayed after the barrier) 1845 vs 1734, and q349 3810 vs 3304 — **measured regression**, because re-walking costs more than reading the plan back. `pf_direct` 1419. `lean` (direct path, lambdas outlined by GCC) 1499; with `always_inline` lambdas 1205. Single-packet NoC calls flat (1210). `lean_pre` (write list built before the read barrier) 1091. **`lean_pre_all`** (same, plus a pre-barrier store list on the image path) 1091, and faster on every guard: q364 6796→3894, q508 1739→1051, q349 3304→3079, q370 8612→8332, q490 2237→2103, f120 1609→1454, f168 1706→1652.
- **two_mover_split: WIN** with the `half_tiles` rule. Measured on the old mover: q553 1781→1494, q508 −12.5 %, q494 −13.8 %, q349 −7.5 %, q370/q490/f120 flat. Nulls: `drop_idle` 1766 (flat), `solo_brisc` 1734 (within noise), `cores_half` (24×2) 1787 (flat). Blanket `half_all` measured regressions: q364 +13 % (8121 vs 7164) and f120 +14 % (1853 vs 1620).
- **host_move_list: WIN, not graduated.** `hml_bank_split` q553 1741→1026, q508 1017, q494 1192, q490 1885, f120 1144, q349 2937. The always-zero-copy variant regresses q349 (3341 vs 2937). Floor: 805 ns (compile-time constants, both RISCs), 897 ns with zones compiled out. Reasons it was not graduated:
  - It replaces the device walk only up to the runtime-arg cap: 4096 words per core, about 1360 transfers per mover. The (1,n,6,256)→(1,1,n,1536) family passes the cap at n=2048, so the op would have to keep the device mover as a fallback, i.e. carry two tile movers.
  - On the focus case it ties the graduated single path: 1026 vs 1029 ns.
  - Its remaining margins (f120 1144 vs 1472, q494 1192 vs 1465, q490 1885 vs 2024) are all on cells already 1.9–3.6× ahead of stock.
  - Recorded as the top candidate for a later round (it would need the fallback, or a move list read from DRAM past the cap).

### Graduated
- **G1, `lean_pre_all`** (commit "Perf 1: lean tile mover …"). One mover source, with two realizations chosen at compile time from geometry (`kStoreDirect`, host `_store_direct`):
  - Direct, plan-free path for `tile_face_row` with H_out == 1. Closed-form sources with add-only steps. Read runs coalesce. Face-rows are written straight from staging: no plan, no permute copy, no invalidate or fence. The write list is built between read issue and read barrier.
  - Image path for every other geometry, with its store list now also built in the read shadow. The old in-loop store code was deleted.
  - Carve-out, written as one: `tile_element_run` pieces are element-granular, so they are inexpressible without the image. On H_out > 1, per-face-row writes lose the image path's 2–16-face-row merged writes; the measured evidence is host_move_list's zero-copy variant on q349, 3341 vs 2937 ns.
  - The plan CB grows by 64 B per atom for the store list (`STORE_ENTRY_BYTES_PER_ATOM`, inside `_fit_block_atoms`' L1 budget).
  - Zones: direct path g6.gather / g6.await / g6.store / g6.drain; image path unchanged (5).
- **G2, `half_tiles` sub-atom split** (commit "Perf 1: split a core's atom halves …"). Both movers of a core take the core's atom range and mover m does face-column half m (runtime args 2–3 `half_lo`/`half_hi`). This applies wherever the core's last atom has two halves and either the core has one atom or dst H > atom_rows.
  - Carve-outs, each a measured regression: single-half atoms (f120 +14 % under the blanket split, mover 1 would idle); one atom per output tile with several atoms per core (q364 +13 %).
  - CT arg `kHalfSplit` folds the half range to [0,2) when no core of the program splits. With the runtime bound, f78 measured 1660 vs 1606 ns (+3.4 %, repeated twice); folded it is 1607–1610.
  - `describe_plan` reports `half_lo`/`half_hi`; the debug test's plan invariant now counts half-atoms.
- Kept: the RM path (`g6_reshape_rm_mover.cpp`) is untouched.

### Whole-op before/after (final = HEAD, one sweep; "before" and stock from the operator's ab.json, same board)
| case | op before (ab.json) | after G1 | after G1+G2 (final) | stock (ab.json) | final vs stock |
|---|---|---|---|---|---|
| q553 | 1744 | 1094 | **1029** | 1707 (my run: 1737) | 1.66x |
| L0 | 1886 | 1870 | **1851** | 366510 | 198x |
| q349 | 3627 | 3073 | **2873** | 10452 | 3.64x |
| q353 | 1969 | 1745 | **1513** | 9782 | 6.47x |
| q357 | 3745 | 3213 | **3006** | 10470 | 3.48x |
| q364 | 6384 | 3913 | **3896** | 29104 | 7.47x |
| q367 | 1898 | 1205 | **1034** | 4411 | 4.27x |
| q370 | 9641 | 8305 | **8184** | 25284 | 3.09x |
| q382 | 2573 | 2310 | **2141** | 8399 | 3.92x |
| q490 | 2450 | 2095 | **2024** | 5839 | 2.88x |
| q494 | 1868 | 1667 | **1465** | 5319 | 3.63x |
| q498 | 2454 | 2093 | **2078** | 5859 | 2.82x |
| q505 | 4073 | 2302 | **2304** | 22750 | 9.87x |
| q508 | 1805 | 1045 | **1045** | 3991 | 3.82x |
| q511 | 5364 | 4776 | **4661** | 13696 | 2.94x |
| f78 | 1738 | 1606 | **1610** | 3299 | 2.05x |
| f120 | 1601 | 1444 | **1472** | 3150 | 2.14x |
| f123 | 1648 | 1456 | **1476** | 3141 | 2.13x |
| f168 | 1859 | 1660 | **1591** | 3082 | 1.94x |
| f172 | 1800 | 1651 | **1606** | 3152 | 1.96x |

- **q553: op 1029 ns, stock 1737 ns** (medians of 11, same session, chip 0). Op range 1018–1086 and stock range 1702–1771 no longer overlap.
- Guard-set no-regression: every TILE production case is faster than before or flat (f120 +2 % vs G1 alone, inside noise). L0 1851 ≤ 1886. The RM cases are untouched (RM path unchanged).
- Correctness: golden suite 59/59 after each graduation. `tests/ttnn/unit_tests/operations/g6_reshape/` 173/173 under `--dev` (ASSERTs on). Bit-exact.

### Operator candidates
- operator candidate 1: graduated - as `lean_pre_all`: plan-free direct stores from staging for `tile_face_row` H_out == 1 (q553's case), store lists built in the read shadow everywhere. The fully plan-free walk replay is a measured regression (q553 1845, q349 +15 %) and was not taken - q553 1735 → 1094 ns.
- operator candidate 2: graduated - as the `half_tiles` sub-atom half split (24×2 cores and a lone BRISC mover measured flat) - q553 1094 → 1029 ns (on the old mover: 1781 → 1494).

### Helper bypasses — none
No raw LLK was graduated. Both graduated paths use the dataflow_api NoC calls and TensorAccessor; the direct path uses `noc_async_read_one_packet` / `noc_async_write_one_packet`. The host_move_list experiment used `get_noc_addr_from_bank_id` directly, but it was not graduated.

## Refinement 4 — FLUX.2-dev hangs on a 2x2 mesh when the group-6 ops are switched in: find the op and fix it
- Date: 2026-11-30
- What was done: found the culprit by FLUX bisection over `G6_SHIM_OPS` (7 runs, `/localdev/pmilojevic/e2e/flux_bisect_run.sh`):
  **`g6_permute`**, the VAE decoder's latent unpatchify `ttnn.permute(x, (0, 1, 4, 2, 5, 3))` on bf16 ROW_MAJOR
  `[1, 32, 64, 32, 2, 2]` (regime blocks_rm, grouped writes). Its writer issued `noc_async_write_one_packet_with_trid`
  and exited with `NOC_PACKET_TAG = trid 1` on BRISC's write command buffer (NoC1); the tag is sticky, so every later
  "untagged" write on every core carried trid 1, and the native `RingJointSDPA` writer — which barriers on trids 1..3 —
  hung in `noc_async_write_barrier_with_trid` at the next denoising step (always the step after the first VAE decode,
  hence "the warm-up call passes, the next one hangs"). Fix in `ttnn/ttnn/operations/g6_permute/kernels/
  g6_permute_blocks_writer.cpp`: `noc_async_write_set_trid(0)` after the last group. g6_reshape itself was not at fault
  and is unchanged. Full write-up: `flux_hang_findings.md` (this folder).
- Accuracy achieved: bit-exact vs native for every FLUX g6 call form (76/76, two calls each with shifted DRAM addresses,
  `test_flux_forms_cache_rebind.py`); FLUX spec check (`flux_spec_run.sh flux_fix_spec`): 0 output-spec mismatches.
- Golden test progress: g6_permute golden ROW_MAJOR slice 7/7; g6_permute unit (`test_g6_permute.py`, `test_g6_permute_blocks_rm.py`) 70/70. g6_reshape untouched.
- FLUX.2-dev: `flux_spec_run.sh flux_fix_spec` (all 22 ops, 1 step) passes; `flux_devtime_run.sh flux_fix_dev_on_b on 2` and
  `flux_fix_dev_on_c on 2` pass (rc=0). With/without device-time table: `results/flux_fix_devtime_with_without.txt`
  (measured pass without markers: stock 2.380 s, all g6 on 2.972 s; the difference is g6_reshape copying what stock
  serves as views, ~1.17 s in 1366 programs). No op needs to stay switched off for correctness.
- Issues encountered: (1) a first device-time run (`flux_fix_dev_on`) completed the model (test PASSED) but the device
  profiler aborted at teardown ("End marker found without a corresponding start marker", 10 native Tilize TRISC zones +
  1 g6_reshape mover zone) and wrote no CSV; the rerun passed. With g6 switched in the pass launches ~11% more programs (5177 vs 4654 per measured pass)
  (views become programs) and per-block DeviceZoneScopedN zones of g6 kernels add markers; with the default
  `TT_METAL_PROFILER_PROGRAM_SUPPORT_COUNT=20000` the marker windows come back incomplete (2429 of 2755), so the per-op
  attribution of that table is not reliable (unchanged with the count raised to 40000, which flux_devtime_run.sh now
  accepts as an override).
  (2) The per-trid NIU counters are back at 0 when the permute ends: a counter-only probe misses this defect; the
  packet tag is what persists.
- Tests added: `tests/ttnn/unit_tests/operations/g6_reshape/noc_trid_probe.py` + `kernels/noc_trid_probe.cpp` (reusable:
  `dirty_trid_counters(device)` reads the per-trid NIU counters and NOC_PACKET_TAG of all cmd bufs, both NoCs, every core),
  `test_flux_noc_trid_hygiene.py` (76 FLUX forms; permute-2709 fails before the fix with the tag set on all 110 cores,
  passes after), `test_flux_forms_cache_rebind.py`, `flux_g6_call_forms.json`.

## Refinement 4 — FLUX.2-dev hangs on a 2x2 mesh when the group-6 ops are switched in: find the op and fix it (debug attempt: gate 0/53)
- Date: 2026-11-30
- What was done: the gate's "golden responsible cells 0/53" was a session-wide hang, not wrong outputs. The harness runs
  the golden suite with precompile on (`eval_test_runner.sh` default). In the precompile collect pass every body runs under
  NO_DISPATCH; the plugin (`tests/plugins/up_front_collect.py`) skips bodies that capture a trace only when the marker
  (`begin_trace_capture`, ...) appears in the test function's own source. g6_reshape's BB-16 trace-replay case captures
  inside `helpers.run`, so it was collected: capture under NO_DISPATCH, then `execute_trace(blocking=True)` -> dispatch
  timeout -> device unrecoverable -> every cell lost. Reproduced with a native `ttnn.add` behind a helper (same hang), so
  the op is not at fault. Fix: a runtime guard in the plugin's collect window (`_capture_guard_patches`):
  `begin_trace_capture` / `begin_mesh_trace_capture` raise `_TraceCaptureInCollect`, the body's collect failure is
  neutralized like any other, and the body runs for real in pass 2. The plugin now counts it as `skipped-capture 1`.
  g6_reshape's op code is unchanged; the g6_permute fix from the first attempt stays.
- Accuracy achieved: unchanged (bit-exact; exact gate).
- Golden test progress: 59/59 (53 test_golden + 6 test_regression) through `eval/eval_test_runner.sh` with precompile on;
  also 59/59 via `run_safe_pytest.sh` on the directory. Unit dir `tests/ttnn/unit_tests/operations/g6_reshape/` PASS (precompile on).
- Issues encountered: the shell environment points `TT_METAL_HOME` at `/localdev/pmilojevic/tt-metal` (not this checkout);
  irrelevant to the hang (it reproduced and was fixed with `TT_METAL_HOME` set to this checkout) but worth fixing in the
  launcher env.
- Tests added: none committed (the repro was a throwaway helper-wrapped trace test, removed); the golden BB-16 cell under
  precompile is the regression check.

## Refinement 5 — g6_reshape, g6_unsqueeze and g6_pad must not copy where stock ttnn returns a view (FLUX.2-dev device time)
- Date: 2026-11-30
- What was done: read native `reshape_dispatch` (reshape_view/reshape.cpp) for its view rule. With the output config =
  the input's own (all g6_reshape ever produces) the native op launches no program when (a) logical and padded shape
  are unchanged (returns the input), or (b) the last dim is unchanged AND the layout is ROW_MAJOR, or the
  second-to-last dim is unchanged, or both second-to-last dims are multiples of 32; it then returns `PerformView`
  (same buffer and tensor topology, padded shape recomputed for a TILE shape whose last two dims are not tile
  multiples). Native `unsqueeze` is `reshape` of the shape with a 1 inserted; native `pad` returns the input when every
  (low, high) pair is zero (`pad_with_route`), before looking at value or memory config.
  - `g6_reshape`: new `stock_reshape_is_view(in_shape, out_shape, layout)` implements that rule; after `validate()` a
    view call returns `_stock_view` = the input itself (case a) or `ttnn.view(...)` (native's own PerformView entry,
    so the spec / padded shape / topology are native's by construction). Copy path untouched. `describe_plan` reports
    `stock_view`.
  - `g6_pad`: all-zero padding returns the input tensor (after `validate()`), no program. Real padding unchanged.
  - `g6_unsqueeze`: inside its accepted domain (new last axis, one logical row) the only stock-view call is a
    single-element input (W == 1); it now returns `ttnn.view` there. The front-axis dims FLUX calls (dim 0 / 1, 1867
    calls per 1-step run) stay REFUSED: the golden `test_regression.py::test_validation_errors` pins exactly those
    refusals (1x512 dim 0, 1, -2, -3), and the refinement requires the golden suites green. The G6 shim's fallback
    runs native unsqueeze on them, which is the same zero-program view, so the pass ties stock. Proposal for a human:
    if g6_unsqueeze should serve front-axis views itself, move those four cases out of `_REFUSED` in the golden
    regression test, then route them through the same `ttnn.view`.
  - Other g6 ops in the FLUX trace: none copies where stock does not (stock launches a program for every concat,
    slice, typecast, to_layout, clone, embedding, expand, fill, permute call it makes; table below).
  - A tie with stock is the best a view can do: view calls launch 0 programs on both sides.
- Accuracy achieved: bit-exact (exact gate); FLUX spec check `r5_spec` 0 output-spec mismatches (shape, padded shape,
  dtype, layout, memory, topology).
- Golden test progress: g6_reshape + g6_unsqueeze + g6_pad golden suites 167/167 (chips reset by run_safe_pytest.sh);
  g6_reshape unit dir 381/381; g6_pad (test_g6_pad, _extra_cases, _row_major) + test_g6_unsqueeze 74/74. No golden
  case of the three suites is a stock-view call, so their copy-path A/B against stock is unchanged (copy path
  byte-identical); the cases where stock launches none and we tie are the FLUX view forms listed in
  `test_flux_forms_stock_view.py` (reshape: 35 of the 36 FLUX forms, all but (1,512)->(1,1,512,1), e.g. (1,1,6144,N)->(6144,N), (1,S,D)<->(1,1,S,D),
  (1,1,H*W,C)->(1,H,W,C); pad: the 4 zero-padding forms; unsqueeze: the front-axis fallbacks).
- FLUX.2-dev (2x2 mesh, 2 denoising steps, `flux_devtime_run.sh r5_dev_on on 2`): completes with all 22 ops; whole pass
  2,372,989.5 us vs stock 2,379,942.5 us (-0.29 %, within noise; was 2,972,067 us in Refinement 4). 22-op calls
  7,120 us in 306 programs vs stock 14,042 us in 308; reshape 1550 calls / 1 program / 1.6 us (stock 3.3 us); pad 84 /
  0. The "windows vs logged calls" warning is gone (2755 == 2755): it was profiler capacity overflowed by the 1366
  copying reshape programs and their per-block zones. Table: `results/r5_devtime_with_without.txt` (here and in
  `/localdev/pmilojevic/e2e/results/`).
- Issues encountered: the agent tool's 10-minute command cap killed the first foreground FLUX spec run mid-load; reran
  detached (nohup) and polled. The ttnn op wrapper re-stamps `tensor_id` on whatever native returns (the input itself
  included), so the unit test compares buffer address + spec + topology rather than object identity.
- Tests added: `tests/ttnn/unit_tests/operations/g6_reshape/test_flux_forms_stock_view.py` (56 cases: every FLUX
  reshape / unsqueeze / pad form of `flux_g6_call_forms.json` + view-rule edges + the refused FLUX unsqueeze forms;
  asserts zero programs exactly where native launches zero, one otherwise, and native-equal values / shape / padded
  shape / dtype / layout / memory config / topology / buffer). 45 cases fail on the pre-change ops, 56/56 pass after.
