# swa_halo_attention changelog

## Phase 0 — fused halo exchange + window attention + ring update

- **SUPPORTED**: dtype bfloat16, ring_dtype bfloat8_b, fp32_dest_acc_en True (= TARGET). INPUT_TAGGERS {}, EXCLUSIONS [].
- **Design**: one generic_op dispatch over a MeshProgramDescriptor; per chip 116 worker cores (4 streams = kv group ×
  head half, bands of 2-3 query tiles), a ring core (old ring → bf16 scratch rows, then the bf8 ring write with a
  per-row merge), 2 fabric cores (ready handshake, the peer's halo / new-ring rows into its persistent DRAM scratch,
  arrived inc). All chunk geometry (runs, halo sources, masks, ring rows) is derived on the device from start / end.
- **Accuracy**: PCC 0.999998 over all 8 chips' real rows (composite: 0.999998); rel-RMS 0.0024; max abs 0.009; ring
  rows within one bf8 step, untouched rows bit-identical.
- **Golden**: 8/8 under `scripts/run_safe_pytest.sh` (golden cell, perf loose case, chunk sequence, back-to-back bit
  identity, trace replay with restaged scalars, 3 contract refusals). Under `eval/eval_test_runner.sh` 7/8: the trace
  replay test cannot capture because the runner's L1 profiler disables the program cache (harness issue).
- **Perf**: ~274-278 us per chip (device kernel duration, perf-focus case); SOL 57.9 us; composite 315-335 us.
- **Issues found and fixed during build**:
  - FABRIC_2D routes by (mesh id, chip id); a hop count sent every chip's packets to chip 0 (hang).
  - The bf8 packer rounds a 16-value group's max across the binade (1.99 → 2.0), coarsening the group to 2× the step;
    values are truncated to 6 fraction bits in DEST first (SFPU bitwise AND as a custom chain element).
  - The fabric write helper reuses one packet header and sends it with a non-blocking NoC write: flush after every
    write, or a packet can leave with the next packet's destination (intermittent wrong ring / halo rows).
- **Tests added**: `test_swa_halo_attention.py` (acceptance: 6 chunk geometries, a 3-call sequence, default config +
  refusals), `test_swa_halo_attention_precision_baseline.py`, `test_swa_halo_attention_perf.py`,
  `test_swa_halo_attention_debug.py`.

## Refinement 1 — Head-blocked window attention compute
- Date: 2026-12-08
- What was done: one QK matmul per query tile with M = 4 heads (cb_k stored [dt][row] so the window is a base offset
  of transposed tiles), softmax on [4 × 6] blocks (strided packs place the sink column), PV with M = 4 straight from
  the exp output (no copy), sink term accumulated into the row sum; HEADS_BLOCK knob. Found with per-kernel profiler
  zones that the ring core bound the op (277 us): full ring tiles are now written without read-modify-write and the
  partial-tile merge uses plain word copies.
- Calculator: opgraph Phase-0 estimate 97.8 us (tile math only, no per-call overhead) — the device was 278 us, so the
  graph's compute term was not the binder; the measured binder was the ring core.
- Measured: 278.4 → 197.6 us per chip (perf-focus case, max over chips).
- Accuracy achieved: PCC=0.999998 (all chips), ring rows within one bf8 step, on the acceptance chunks.
- Golden test progress: acceptance 8/8; golden slice not re-run (same paths covered by the acceptance chunks).
- Issues encountered: none.
- Tests added: none (per-kernel DeviceZoneScopedN zones kept in every kernel for profiling).

## Refinement 2 — Cheaper softmax passes
- Date: 2026-12-08
- What was done: measured two levers, kept neither. Fast exp: 160.0 us but PCC 0.99978 < 0.99999 (rejected). Scale
  folded into the mask chain: 194.2 us vs 197.6 (-1.7%, noise) with slightly lower precision (reverted).
- Accuracy achieved: unchanged (PCC 0.999998).
- Golden test progress: unchanged.
- Issues encountered: the exact fp32 exp is ~1240 cycles per tile (~66 us per call per core): inherent at HiFi4 /
  math_approx_mode=False.
- Tests added: none.

## Refinement 3 — Read each kv row once per kv group
- Date: 2026-12-08
- What was done: head-half core pairs share a band: the leader reads rows from DRAM / scratch and signals a ROWS
  semaphore on the follower per query tile; the follower NoC-copies the rows from the leader's L1 (cb_k / cb_v at the
  same addresses). Reader feeds K and q before V. New program semaphore SEM_ROWS.
- Calculator prediction: opgraph kv ×5 → ×2: 97.8 → 85.8 us (DRAM-bound model). Measured 197.6 → 198.0 us: the device
  is compute-bound (exp ~22 us, QK ~13 us per query tile), so the DRAM saving is absorbed. The calculator's compute
  term misses the per-tile exp and QK operand-reuse costs.
- Accuracy achieved: PCC=0.999998, ring rows exact, acceptance 8/8 (also --dev on first / SP-wrapped: watcher clean).
- Golden test progress: acceptance 8/8.
- Issues encountered: a CT-arg list edit silently missed (black-formatted list) — caught by the --dev watcher.
- Tests added: none.

## Refinement 4 — Hide the halo wait
- Date: 2026-12-08
- What was done: the shorter bands go to the first cores of each stream (the steady-state chunk's halo-dependent
  query tiles). Measured and dropped: q double-buffering, a two-call QK split. Whole-op ablation: DM floor 116 us.
- Measured: 198.0 → 192.8 us per chip (perf-focus case, median of max over 5 calls).
- Accuracy achieved: PCC=0.999998; acceptance 8/8.
- Golden test progress: 8/8 under run_safe_pytest.sh; eval runner 7/8 (trace replay: harness disables the program cache).
- Issues encountered: none in the op.
- Tests added: none.

## Perf 1 — perf tournament round 1 (focus: LOOSE_CASES[0], slot 1 start 5120 end 10240; bf16 / bf8 rings, fp32 DEST, HiFi4, exact exp)
- Date: 2026-12-08. Board: Blackhole LoudBox 8 × p150b, mesh 2×4, FABRIC_2D. Metric: DEVICE KERNEL DURATION, the max over
  the 8 chips per call, median over the measured calls (call 0 = first dispatch excluded). SOL 57,940 ns (DRAM).
- **Whole op: 192,450 → 151,136 ns (−21.5%)**, 3.32× → 2.61× SOL. Golden 8/8 (run_safe_pytest), acceptance 8/8,
  PCC 0.9999979 / rel-RMS 0.0025 on every chunk (before: 0.999998 / 0.0024).

### Measured breakdown (before)
Instrumentation added (permanent): `MaybeDeviceZoneScope` zones on every worker stage, splitting the waits from the
work: C-WAIT-K / C-WAIT-Q / C-WAIT-V, C-QK, C-MASK, C-MAX, C-EXP, C-SUM, C-ZERO, C-PV, C-RES-OUT, C-NORM; R-SETUP,
R-META, R-CONST(-COL0), R-ROWS, R-ROWS-V, R-WAIT-ROWS / HALO / RING, R-MASK, R-RES-Q, R-Q; W-WAIT, W-WRITE. Plus
`SWA_ABLATE=compute,exp,softmax,read,write` (payload stubbed, sync kept; measurement only). The header
`kernel_lib/perf_instrumentation.hpp` was brought in from the branch that defines it.

| run (focus case) | ns | − floor | part SOL | headroom |
|---|---|---|---|---|
| full (unzoned / zoned) | 192,450 / 195,364 | | | |
| sync floor (compute + read + write stubbed) | 29,641 | | | |
| compute alone (read + write stubbed) | 133,356 | 103,715 | 28,400 (matmul only: 600 HiFi4 tile products on the busiest core; the SFPU / softmax phases have no SOL yet: incomplete) | ≥ 75,300 |
| DM alone (compute stubbed) | 102,467 | 72,826 | 67,400 (~34.5 MB / chip at 512 GB/s) | 5,400 (gap 1.08) |
| no exp | 151,677 | | | exp costs 43.7 us in place |
| **overlap loss** = full − compute alone | **62,008** | | | |

Per query-tile block (4 heads), math thread: 39.5 us = exp 21.9, QK 5.7 (SOL 5.7), PV 3.6 (SOL 3.8), sum 2.4,
max 2.2, mask 1.8, norm 1.7. The busiest cores run 3 blocks. The slowest core (a 3-tile follower) started its
first QK at ~71 us. On the way there: R-SETUP took 8-19 us (all 116 workers read the same 5 mask pages); the leader's
first-window reads took 36-40 us in the front-loaded DRAM burst; then the follower waited for the leader (52 us).
**Ranked:** overlap loss 62 us > softmax SFPU / FPU passes (exp 66 us per critical core) > DM alone 5 us > matmuls 0.
Perf calculator: `pipeline_spec.py --sweep` refuses the op (key_ring ND-sharded), so the DM ideas went out
unranked. There is no `dm_estimates.json`, so there is nothing to `estimate.py measure` / `report`.

### Portfolio (5 ideas, one perf-part-optimizer each) and verdicts
| idea | stage | verdict | focus ns (before → after, the experiment's own A/B) | domain |
|---|---|---|---|---|
| startup_critical_first | reader setup + first-window order; compute K / V waits split | **WIN** | 199.0k → 176.5k (a: local consts 194.7k; b: K+q first, V last 183.1k; ab 176.2-176.8k) | everywhere |
| follower_decouple | band sharing (leader → follower rows) | **WIN** | 196.4k → 179.3k with push (leader noc-writes the rows into the follower). selffirst 193.4k; split 179.9k; splitpush 180.2k; ksigfq 185.9k | everywhere (6 chunk shapes + sequence 21/21) |
| exp_fast_accurate | exp SFPU implementation | **WIN** | 198.1k → 184.3k (j6). Per tile 913 → 661 ns; C-EXP 21.9 → 15.8 us/block | everywhere (x > 88.7 → finite instead of inf: unreachable, scale > 0) |
| sink_in_dead_col | softmax width 6 → 5 tiles | **WIN** | 198.2k → 185.3k (deadcol2); block 39.6 → 35.8 us. sinkseed: noise; sinkexcl: numeric-range limit, rejected | everywhere (first / ring follow-on / partial / SP-wrapped all checked) |
| softmax_pass_fusion | FPU passes around the exp | WIN (as measured), **not graduated** | 197.4k → 188.6k (sum_seed + sink_c + mask_qk). norm_pv: measured regression (+0.46 us/block) | — |

Precision menu (exp_fast_accurate; all PCC 0.999998): fold_exact (bit-identical to stock, 811 ns/tile), **j6 (graduated,
661 ns/tile, max rel err 9.1e-8 ≈ 1.5 ulp vs stock 6.8e-8)**, m5 (589 ns/tile, 1.8e-7 ≈ 3 ulp), m4 (542 ns/tile,
5.4e-6 = 80× the stock error). m5 and m4 are options with a precision cost, recorded here and not graduated.
softmax_pass_fusion's `exp_scale` truncates the scale to bf16 (0.13% error); it is a precision trade, not graduated.

### Aggregation and graduation
- **Graduated, all four as the op's one unqualified path (no predicate, no dual path; replaced code deleted):**
  1. sink_in_dead_col (deadcol2): the sink rides in column 0 of key tile 0. That key is outside every row's window,
     so the FIRST / FULL mask kills that column on every path. Deleted: the 6th sink tile, the sink copy chain, the
     sink exp chain, the sink reduce + accumulate seed, and cb_acc.
  2. exp_fast_accurate j6: `kernels/swa_exp_nonpos.hpp` (op-local; only the graduated variant). The fp32 scale is
     folded in, the overflow guard dropped, and −inf → 0 handled branch-free. It replaces MulUnary + Exp in the exp chain.
  3. startup_critical_first: every constant tile is built in each worker's L1. The `masks` DRAM tensor, its accessor
     CT args and RT arg are deleted, and the sink is read as one 64 B datum row. Per query tile the order is K + q
     under one barrier, then masks, then V. The compute waits K before QK and V before PV.
  4. follower_decouple push: the leader writes K, then V, into the follower's L1 and incs ROWS after each (2 counts
     per row: the follower waits 2·r0 + n_new for K and 2·(r0 + n_new) for V). The follower issues no row reads.
     This merges with critical-first's two-count rule.
- **Superseded / not graduated:** softmax_pass_fusion's sum_seed and sink_c attack the separate sink column that
  deadcol2 deletes. mask_qk (−0.56 us/block, about 1% of the op, under the noise band) puts the mask add in the QK
  matmul's post-compute hook, which conflicts with deadcol2's key tile 0 path (S·Z + msink). Left for a later round.
- **Carve-outs: none.**
- Merge-time cost found: the key tile 0 constants (cb_col0 = [E0, Z, FIRST0, FULL0], 16 faces by NCRISC stores) take
  10.8 us (`R-CONST-COL0`). They run under the first window's DRAM flight (it lands at ~59 us), so the cost is hidden
  today. It will be exposed once the startup burst shrinks (noted in the kernel).

### Whole op after (focus + domain sweep, the one kernel path × layout × placement the op has)
| chunk (slot, start, end) | before (subagents' baselines) | after |
|---|---|---|
| (1, 5120, 10240) focus | 192,450 (coordinator; 195-201k across the subagents' runs) | **151,136** (repeat 150,831; 151,495) |
| (1, 0, 5120) first chunk, FULL0 path | 195,416 / 198,600 | 151,248 |
| (0, 1280, 6400) SP-wrapped, two runs | 201,927 / 200,400 | 151,613 |
| (1, 5120, 9120) partial end | 196,500 | 150,891 |
No regression on any chunk.

After-state for round 2: compute alone 115,854 ns, so the overlap loss is now 35.6 us (was 62). Per block on the
math thread: 30.7 us (exp 13.1, QK 5.7, PV 3.8, mask 2.5, sum 1.7, max 1.8, norm 1.7, zero 0.2). The slowest core's
first QK still starts at ~59 us, behind the leaders' first-window DRAM burst (K + q of 116 cores at ~190 GB/s) and an
R-SETUP of ~8 us (all workers read the same 2 scalar pages).

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| `compute_kernel_lib::MulUnary` + `compute_kernel_lib::Exp<Approx::Exact>` (`exp_tile<false>`) | capability | `exp_tile`'s SCALE_EN only takes an fp16b (bf16-truncated) immediate, so an fp32 scale needs a separate MulUnary SFPU pass, and the chain then re-runs both SFPU inits on every tile. No exp variant is restricted to x ≤ 0 (no overflow guard, branch-free −inf → 0). | 913 / tile (C-EXP 21.9 us per block) | 661 / tile (15.8 us per block) | `kernels/swa_exp_nonpos.hpp:137` (used at `swa_halo_attention_compute.cpp:282`) |
| `compute_kernel_lib::eltwise_chain` (in-place mul) | capability | The chain cannot pack its result back onto the front tiles of the CB it reads (in place, at strided positions). Zeroing column 0 of P's key tile 0 before PV needs `mul_tiles` + `pack_tile<true>` at explicit indices, plus a pop / reserve / push round trip to order the packs before the PV unpack. | not measured (no helper form: it would need an extra CB plus a copy of the 20 P tiles) | 0.6 us / block math, 2.2 unpack | `swa_halo_attention_compute.cpp:314` |
| no helper covers this (dataflow constant-tile fill: the `prepare_reduce_scaler` family) | capability | No kernel_lib dataflow helper writes a patterned constant tile (triangular / column masks, 0 / 1 / −inf) into L1. The alternative was 116 cores reading the same DRAM pages at t = 0. | R-SETUP 8-19 us reading the shared `masks` tensor (a hot spot) | R-CONST 1.9 us + R-CONST-COL0 10.8 us, both hidden under the DRAM flight | `swa_halo_attention_reader.cpp:30` (builders), `:164` / `:175` |

## Perf 2 — perf tournament round 2 (focus: LOOSE_CASES[0], slot 1 start 5120 end 10240; bf16 / bf8 rings, fp32 DEST, HiFi4, exact exp)
- Date: 2026-12-08. Board: Blackhole LoudBox 8 × p150b, mesh 2×4, FABRIC_2D. Metric: DEVICE KERNEL DURATION, the max over
  the 8 chips per call, median over the measured calls (call 0 excluded). SOL 57,940 ns (DRAM).
- **Whole op: 150,850 → 117,961 ns (−21.8%)** (repeat after the C-KVZERO zone was added: 119,276, which is noise),
  2.60× → 2.04× SOL. Golden 8/8 (run_safe_pytest, run twice), acceptance 8/8, PCC 0.9999980 / rel-RMS 0.0024
  (before: 0.9999979 / 0.0025).

### Measured breakdown (before; the Perf 1 zones + SWA_ABLATE, one profiled run each)
| run (focus case) | ns | − floor | part SOL | headroom |
|---|---|---|---|---|
| full | 150,850 | | | |
| sync floor (compute + read + write stubbed) | 44,300-48,600 (noisy: fabric handshake / ring core; median chip 34,300) | | | |
| compute alone (read + write stubbed) | 111,305 | ~65,000 | 28,400 matmul on the 3-block core (600 HiFi4 tile products); SFPU / FPU softmax passes have no SOL (incomplete) | ≥ 36,000 |
| DM alone (compute stubbed) | 95,605 | ~49,000 | 67,400 (34.5 MB / chip at 512 GB/s) | ~0 (the floor overlaps it) |
| reads stubbed / writes stubbed | 120,627 / 150,590 | | | writes are overlap-hidden |
| exp stubbed (MulUnary kept) / softmax stubbed / softmax + read + write stubbed | 121,744 / 105,687 / 62,584 | | | exp costs 29 us in place |
| **overlap loss** = full − compute alone | **39,545** | | | |

The critical path was startup plus 3 blocks of 30.7 us (QK 5.7, mask 2.5, max 1.8, exp 13.1, sum 1.8, zero 0.8, PV 3.8,
norm 1.7). The latest cores started their first QK at ~59 us. R-SETUP ended anywhere from 2.9 to 21 us, because every
worker reads the same scalar and sink pages. Leaders that started late took ~36 us to land their 108 KB first window
(K + q under one barrier, plus 12.8 us of constant-tile stores). The follower waited for the leader's barrier and then
for its push.
**Ranked:** overlap loss / startup 39.5 us > exp 13.1 us per block × 3 > the other softmax passes 8.6 us per block × 3 >
DM ~0.
Perf calculator: `estimate.py sweep` id 3dc29795 (`perf/sweep_first_window_p2.json`). The first-window burst (9.3 MB)
was modelled on 110 cores, the tool's cap; the device uses 116. It estimates 25.2 us on NoC 0 and 22.3 us split over
both NoCs, against ~50 us measured. The gap was implementation, not schedule, and the split candidate was within ~12%
with the part-grid split caveat, so no DM idea went out from the sweep alone. The handoff idea built a split anyway
(q on the writer's NoC 1, K on NoC 0). Measured: the first window lands at 27.7 us (median end of the first R-ROWS),
recorded with `estimate.py measure`.
`estimate.py report`: 2 sweeps (one refused: cores > 110), 20 candidates evaluated, 1 built and measured; the predicted
best (`noc=split batch=16`) was the one built, measured rank 1, selection slowdown 0%.

### Portfolio (4 ideas, one perf-part-optimizer each) and verdicts
| idea | stage | verdict | focus ns (the experiment's own A/B) | domain |
|---|---|---|---|---|
| first_window_handoff | first window: the writer (NoC 1) reads the first q block; leader and follower each read half of K and cross-push it; the 2-block cores wait until their kv group's 3-block leaders have their first window; constants built inside the HALO / RING waits | **WIN** | 151,260 → 124,186. Menu: K-barrier split 150,919 (flat); half-K 145,306; defer 2-block 146,024; writer q 138,033; writer reads every q block 153,218 (regression: the halo / ring-old signals land at ~75 us) | everywhere (4 chunks: −10.5 to −17.9%; 6 geometries bit-identical to baseline) |
| setup_burst_shrink | R-SETUP hot spot (ring core multicasts scalars + sink) + cheaper cb_col0 build | WIN as measured, **superseded** | 151,300 → 133,566. Its scalar multicast alone was **flat** (151,858). Most of its gain came from also moving q to NoC 1, which handoff does better (124k); col0 at 7 of 16 distinct faces 10.8 → 5.9 us, now hidden in the waits | — |
| exp_loadmacro | exp SFPU implementation: the same j6 math, software-pipelined over two rows, with 2 SFPLOADMACROs | **WIN** | 150,425 → 139,628. C-EXP 13.14 → 9.11 us / block; 660.7 → 453.9 ns / tile. Menu: sp (pipelined, no macros) 545 ns / tile, 144,138; splm 452.5 ns / tile, 139,836. Max rel err 9.09e-8 on all of them, the same as j6 | everywhere (4 chunks −7.3 to −8.1%) |
| softmax_pass_fusion2 | FPU passes around the exp: zero K / V row 0 of key tile 0 (the dead sink key) in L1, so S col 0 = 0 and no S·Z or C-ZERO; QK packs into cb_sm and the mask is fixed in place on only the non-zero-mask key tiles; recip on VectorMode::C | **WIN** | 151,396 → 145,956; block 34.25 → 32.44 us. Menu: maskqk 148,086; kvzero 149,213; kvzero + maskip 147,257; + recipC 146,067; + kvearly 145,443; **summm (row sum as P·E0 on the matmul engine) NULL** (151,697); normmm BLOCKED (hang, ≤ 0.45 us / block upside) | everywhere (4 chunks); PCC 0.9999980, more accurate than before |

### Aggregation and graduation
- **Graduated, as the op's one unqualified path (no predicate, no dual path; the replaced code is deleted):**
  first_window_handoff (reader, writer, descriptor: semaphores SEM_DEFER = 4, SEM_QW = 5), exp_loadmacro (a full
  replacement of `kernels/swa_exp_nonpos.hpp`; j6 deleted), softmax_pass_fusion2 (compute kernel: the S·Z chain and C-ZERO are
  deleted). They touch disjoint files. One interaction was checked: kvzero zeroes only rows that are never pushed again
  (the cross-push moves new rows only, and cb_k is pushed after both halves land).
- **Not graduated:** setup_burst_shrink. Its NoC-1 q move is superseded by handoff's. Its scalar multicast measured flat
  on its own. Its cheaper col0 build is now hidden in the waits, where handoff builds the constants (the cost reappears
  if a core ever builds constants with nothing in flight).
- **Carve-outs: none.**
- New zone: `C-KVZERO` (the unpack thread's dead-row stores; ~0.78 us per core in total). New handoff zones:
  `W-Q0`, `R-WAIT-DEFER`, `R-WAIT-QW`.
- Left for later: CB_S (20 fp32 tiles, 80 KB) and cb_col0's Z tile are now unused. The SP-wrapped chunk's halo / ring-old
  signals land later (~30-33 us) because the ring core and the fabric cores make one DRAM round trip at a time (ring core
  52 us, was 30). The focus case does not feel it.

### Whole op after (focus + domain sweep; the op has one kernel path × layout × placement)
| chunk (slot, start, end) | before | after |
|---|---|---|
| (1, 5120, 10240) focus | 150,850 | **117,766** (`test_chunk_perf`); 117,961 / 119,276 (perf test) |
| (1, 0, 5120) first chunk, FULL0 path | 151,248 (Perf 1) / ~151,200 (subagents' baselines) | 117,120 |
| (0, 1280, 6400) SP-wrapped | 151,613 / ~151,600 | 117,967 |
| (1, 5120, 9120) partial end | 150,891 / ~151,500 | 116,672 |
No regression on any chunk. After state: compute alone 92,613, DM alone 97,320, overlap loss (full − slowest part) ~20.6 us
(was 39.5). The 3-block cores' first QK starts at 21-31 us (was up to 59). Per block on the math thread: exp 9.1, QK 5.4,
PV 3.6, max 1.9, norm 1.7, sum 1.3, mask 1.0. DM alone is now the slowest part.

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| `compute_kernel_lib::MulUnary` + `compute_kernel_lib::Exp<Approx::Exact>` (`exp_tile<false>`) | capability | Carried over from Perf 1. There is no fp32-scale-folded exp for x ≤ 0, and no SFPU helper offers SFPLOADMACRO / two-row software pipelining for an accurate fp32 exp: each SFPMAD is 2 cycles on Blackhole, and the row-at-a-time chain stalls on every dependent MAD | 660.7 / tile (j6, Perf 1 raw); stock helper 913 / tile | 453.9 / tile (C-EXP 13.14 → 9.11 us / block) | `kernels/swa_exp_nonpos.hpp` (head comment), used at `swa_halo_attention_compute.cpp:289` |
| `compute_kernel_lib::eltwise_chain` (in-place add) | capability | The chain cannot pack its result back to strided indices of the CB it reads (no in-place / pack-to-index form). The in-place mask fix-up of 2-5 key tiles of cb_sm needs `add_tiles` + `pack_tile<true>` at explicit indices. This replaces Perf 1's C-ZERO bypass, which is deleted | 2.48 us / block (the 20-tile S + M chain plus the S·Z chain) | 1.02 us / block | `swa_halo_attention_compute.cpp:231` (C-MASK) |
| no helper covers this (partial-tile L1 write on the compute side) | capability | No compute API or kernel_lib helper writes part of a tile already in L1 (zero one row of a resident K / V tile). The unpack thread does raw stores after the last unpack of the old row | not expressible (it would need a reader-side rewrite of shared rows, or a copied K / V window) | C-KVZERO ~0.78 us / core in total | `swa_halo_attention_compute.cpp:61` (`zero_tile_row0`) |
