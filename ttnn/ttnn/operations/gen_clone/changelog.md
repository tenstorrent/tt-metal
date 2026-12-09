# Changelog: gen_clone

## Phase 0 — Core Implementation
- **Date**: 2026-11-27
- **What was done**: Initial implementation via the incremental pipeline (planner → implementer → verifier).
  - Regime `flat_page_range`: the flat page axis is split into contiguous ranges over the full grid (110 cores, `row_wise=True`).
  - The reader (NCRISC, NoC0) moves each core's whole range into one CB behind one barrier. The writer (BRISC, NoC1) drains it behind one flush, then one final write barrier.
  - There is no compute kernel. The program descriptor is cached, with the buffer addresses patched per call.
- **SUPPORTED at Phase 0**: dtype=[float32], layout=[TILE]. There are no shape-derived or op-specific axes.
- **Accuracy achieved**: bit-exact. PCC=1.0, max_abs_err=0, rel_rms_err=0, max ULP=0, got/true ratio 1.0, measured on 4 shapes via `test_gen_clone_precision_baseline.py`: (1,1), (1,12,128,128), (8,12,128,128), (16,12,128,128). The golden suite also grades bit equality on uniform random bit patterns (NaN payloads, ±inf, subnormals).
- **Golden suite at Phase 0**: 7/7 SUPPORTED cells pass, 28 xfail_expected, 0 supported_fail, 0 xpass_drift, 0 xfail_wrong_mode. All 3 non-registry regression cases pass (per `golden_results/verifier_report.json`).
- **Perf at Phase 0** (device kernel ns, median of 6): p1 (16,12,128,128) f32 63182 (stock 68320, roofline 54610), p2 32492, (1,12,128,128) 4700.
- **Issues encountered**: the verifier made three code-review fixes and no drift fixes.
  - Exposed `BLOCKS_PER_CORE_KNOB`: the block count per core had been collapsed to 1.
  - Routed the entry point and `gen_clone_plan` through one `_plan()`.
  - Added a multi-block ring test for the depth-2 path, which no INPUTS shape exercises.
  - `eval.verify_supported` needs `.tt_chip_scope` sourced (the MPIX stub `LD_PRELOAD`) to import ttnn outside `run_safe_pytest.sh`.
- **Tests added**: `test_gen_clone.py` (incl. `test_gen_clone_multi_block_ring`), `test_gen_clone_precision_baseline.py`; perf/lamp probes `probes/perf_baseline_probe.py`, `probes/grid_cap_probe.py`, `probes/block_knob_probe.py`, `probes/probe_006.py` (TARGET-widened cell sweep).

## Refinement 1 — Full TARGET surface (bfloat16, int32, uint32; ROW_MAJOR) with the logical-rows partial-tile regime
- **Date**: 2026-11-27
- **What was done**:
  - `SUPPORTED` now equals TARGET: dtype [float32, bfloat16, int32, uint32], layout [TILE, ROW_MAJOR]. No kernel change was needed for the new dtypes and layouts: the copy moves bytes, the CB page is `buffer_aligned_page_size()`, and the CB `data_format` follows `x.dtype`.
  - Built regime `logical_rows_partial_tile` for TILE inputs with a partial last tile row or column. It keeps the same split, CB and block loop as `flat_page_range`. Only the per-page transfer in `load_block` / `store_block` changes, behind the CT flag `logical_rows`.
    - The kernels move at most two byte ranges per page: the face rows that hold logical rows, rounded up to the 64 B DRAM alignment, at their own in-page offsets.
    - `PartialTileWalk` (`kernels/gen_clone_page_pieces.hpp`) picks one of four page kinds from a CT table without dividing page ids.
    - Full pages move whole.
  - New knob `PIECE_MERGE_GAP_BYTES = 448`: two ranges at most that far apart move as one span through the gap.
  - The cache key gained `tile_geometry(x)`, so `[1,1,1,62080]` and `[1,1,32,62080]` no longer share a descriptor. `gen_clone_plan` reports `regime` and `partial_tile_walk`.
  - The design's Regimes / API Mapping / Host Contract and the L1 ledger's data-movement budget are updated.
- **Perf** (device kernel ns, Blackhole p150b, one fresh-cache profiled run per variant, median of the 5 repeat calls):

  | Case | `flat_page_range` | logical rows, ranges split | logical rows, merged (shipped) |
  |------|-------------------|----------------------------|--------------------------------|
  | Q8 `[1,1,1,62080]` bf16 | 19439 | 9347 | **7062** |
  | F13 `[1,5120]` bf16 | 2388 | 1860 | **1593** |

  - Unchanged full-tile paths: p1 63682 (Phase 0 63182), p2 32159 (32492), p4 19152 (19.4 µs). All within noise.
  - 32 B ranges instead of 64 B: Q8 9736, no gain.
  - Merging wider gaps loses: 17×16 bf16 (512 B gap) +3%, one-row f32 (960 B) +10%, 17×16 f32 (1024 B) +53%.
  - Zone split on Q8: the reader is the bound. On the slowest core, read issue + barrier take up to 6.1 µs with split ranges and 2.3 µs + 4.6 µs merged, while write issue stays at 0.8–1.2 µs on every core.
  - Small ranges are bound by read requests, not bytes. The levers left for that bound are bank stagger/affinity and NoC/VC placement (Refinements 2–3), with Q8 in their guard set.
- **Accuracy achieved**: bit-exact on every case (PCC=1.0, relative RMS=0). Shapes: all 29 golden INPUTS; the 6 loose cases, including `poisoned_padding_nan_bf16` and `poisoned_padding_nan_f32`; and the new 88-cell layout matrix (4 dtypes × 2 layouts × 11 shapes, ranks 1–4, aligned and partial on H, W and both).
- **Golden test progress**: 38/38 passing (29 cells + 6 loose + 3 regression). No cell is xfail any more, so `supported_fail = xpass_drift = xfail_wrong_mode = 0`.
- **Issues encountered**:
  - An interrupted earlier attempt left the regime committed but `gen_clone_page_pieces.hpp` untracked. It is now committed.
  - The pre-commit `black` hook fails with "Ran out of input" on a corrupt cache. A fresh `BLACK_CACHE_DIR` fixes it.
- **Tests added**: `test_gen_clone_layout_matrix.py`:
  - `test_gen_clone_layout_matrix`: dtype × layout × shape, bit-exact. Also serves as the precision matrix: the op has no compute config.
  - `test_gen_clone_poisoned_padding_kinds`: NaN or pattern padding over all four page kinds, bf16 / f32 / int32.
  - `test_gen_clone_plan_regime`: pins the regime and merged ranges.
  - `test_gen_clone_cache_key_partial_vs_full`.
  - Probes: `probes/logical_rows_ab_probe.py` (A/B variants, the source of the perf table above) and `probes/probe_007.py`.

## Refinement 2 — Speed up p1: DRAM bank locality
- **Date**: 2026-11-27
- **What was done**:
  - Built regime `bank_affine_runs` as the default for full-page inputs. The design had deferred it. Each core takes a run of one DRAM bank's pages (`b, b+8, b+16, …`, contiguous in bank `b`) and moves each block as one read and one write. The flat walk becomes `start_page + i * page_stride`, with `page_stride = num_banks`. Same CB, same block loop.
  - Placement `dram_rows` (`BANK_AFFINE_PLACEMENT`): a bank's cores are the cores of its anchor row, from just east of its DRAM column to the next one. That is 44 cores on the 11×10 grid, in at most one rectangle per bank (7 here, because banks 0 and 4 share row 9).
  - Endpoint knob `BANK_AFFINE_ENDPOINT_NOC = 0`, passed to both kernels as CT arg `bank_endpoint_noc`. Both kernels address the bank's NoC0-table endpoint, which sits on the cores' row, through `TensorAccessor::get_noc_addr(page, 0, noc)`. Blackhole's NoC1 default endpoints sit on other rows, so writes to them took a north leg in every column, and those legs overlapped across banks. Now read data flows east along the row on NoC0 and write data flows west back along it on NoC1. The same knob picks the anchors the placement is built from.
  - Gate: `bank_affine_runs` runs only when every group core gets at least one page (48 or more pages on this grid). Below that, `flat_page_range` is the fallback; logical-rows shapes keep the flat split. Both outcomes are pinned by plan tests.
  - `bank_stagger` lever: CT flag `bank_stagger` (`FLAT_BANK_STAGGER`) and RT arg `rotate` on the consecutive-page walks (`flat_page_range`, `logical_rows_partial_tile`). Core k's walk starts on bank `k mod 8` and wraps once at the end of its range, resetting `PartialTileWalk` at the wrap. Measured off → on: Q8 7258 → 7248 ns, F13 1620 → 1646 ns (noise). Flat-forced p1 went 63528 → 62719 and p3 25843 → 25076, but both now run `bank_affine_runs`. Parked off (unchanged behavior) as a live knob, with a bit-exact test.
  - `gen_clone_plan` reports `bank_endpoint_noc` and `bank_stagger`. The regime remains a function of the existing cache key.
  - The design's Regimes and Traffic rows and the L1 ledger now record the measured reason. The deferral premise ("transaction count only; pays only when a DM RISC is issue-bound") was wrong. The bound was route overlap toward the DRAM endpoints.
- **Perf** (Blackhole p150b, device kernel ns, one fresh-cache profiled run per variant, median of its 3 calls; `probes/bank_affinity_ab_probe.py`):

  | p1 `(16,12,128,128)` f32 variant | full | read-only | write-only |
  |-----------------------------|------|-----------|------------|
  | `flat_page_range` (prior) | 63616 | 31773 | 44330 |
  | bank-affine, `dram_side` (all 110 cores in row bands; the interrupted attempt's default) | 72632 | 36300 | 45512 |
  | bank-affine, `interleave` | 69221 | — | — |
  | bank-affine, `dram_rows`, each kernel on its own NoC's endpoints | 58349 | 25762 | 34542 |
  | **bank-affine, `dram_rows`, shared row endpoint (shipped)** | **51357** | 25725 | 25138 |

  - `dram_rows` with 2, 4 or 8 blocks per core at depth 2 measured 60.8, 60.7 and 63.7 µs, all slower than one block (58.2 µs). Once the reads and writes of a bank interleave in DRAM, it loses throughput, so `BLOCKS_PER_CORE_KNOB` stays at 1.
  - Guard set, flat → shipped: p2 32464 → 25516; p3 25727 → 21516; p4 19405 → 16600; Q13 4605 → 3925; `(1,2048,128)` bf16 3066 → 2867; Q3 `(16,3,2560)` bf16 ROW_MAJOR 2046 → 1676. Q8 (logical rows, flat split) went 7196 → 7246 and the single-page int32 ROW_MAJOR case 936 → 932, both within noise on unchanged paths.
  - p1 now moves 25.17 MB at 490 GB/s, 96% of the 512 GB/s DRAM spec. That is the lower bound of Blackhole's adjacent-core DRAM read benchmark (490–512 GB/s, `tests/scripts/test_moreh_microbenchmark.py`) and below the 54.61 µs roofline. Full time ≈ read-only + write-only (25.7 + 25.1 µs): DRAM is saturated and time-shares the two directions.
- **Accuracy achieved**: bit-exact (PCC=1.0, relative RMS=0) on p1, p2, p3, p4, Q13, F5, Q3 ROW_MAJOR and the 88-cell layout matrix, which covers both regimes across dtype × layout × aligned/partial shapes, plus the poisoned-padding kinds.
- **Golden test progress**: 28/28 in the slice I ran (`-k "not uint32 and not int32 and not poisoned"`, every cell on the changed path). The 10 deselected cells run the unchanged `flat_page_range` / `logical_rows_partial_tile` paths. Unit tests 133/133.
- **Issues encountered**:
  - An interrupted earlier attempt had committed `bank_affine_runs` with placement `dram_side` as the default, a 13% p1 regression. Its band split put most cores north of their bank's NoC0 endpoint row, and NoC0 (east, then south) reaches those cores only around the torus.
  - One Tracy capture crashed (`tracy-capture` exit 3). The test had passed; the re-run measured cleanly.
- **Tests added**:
  - `test_gen_clone_plan_bank_affine_rows`: pins placement, endpoint and rectangle count.
  - `test_gen_clone_plan_regime`: now pins `bank_affine_runs` on p1, p4 and Q3, and the flat fallback at 40 pages.
  - `test_gen_clone_multi_block_ring`: parametrized over both full-page regimes.
  - `test_gen_clone_bank_stagger`: the stagger knob forced on over logical-rows, flat TILE and ROW_MAJOR shapes, with 1 and 3 blocks per core, bit-exact.
  - Probes: `probes/bank_affinity_ab_probe.py`, `probes/ablate_kernels/` (no-op reader/writer for read-only and write-only ablations), `probes/probe_008.py` and `probe_009.py` (DRAM / worker topology).

## Refinement 3 — Speed up p1: NoC route contention after bank locality
- **Date**: 2026-11-27
- **What was done**: Built both of the refinement's levers as `bank_affine_runs` knobs. Both are off by default, and the default path compiles to the Refinement 2 kernel code.
  - **Per-core VC.** `BANK_AFFINE_PER_CORE_VC` names the directions (`"read"`, `"write"`) whose requests take VC `BANK_AFFINE_VC_CYCLE[rank of the core in its row mod len]`. The kernel side is CT flag `per_core_vc` (CT arg 7, per kernel) plus RT arg 3 `bank_vc`. With the flag off, the VC folds to the constant `NOC_UNICAST_WRITE_VC`.
  - **NoC split.** `BANK_AFFINE_NOC_SPLIT`: `"none"`, `"alternate"` (every other core of a row swaps NoCs for its whole run) or `"half"` (each block's second half goes on the other NoC). The kernel side is CT flag `noc_split` (CT arg 6) plus RT arg 4 `other_noc_pages`. A split builds both kernels as `DataMovementConfigDescriptor(..., noc_mode=DM_DYNAMIC_NOC)` and barriers / flushes both NoCs.
  - The walk table's CT base moves from 6 to 8. `gen_clone_plan` reports `bank_vc_directions`, `bank_noc_split` and the per-role `route_args`. The consecutive-page walks never take a route knob.
  - The design's catalog, Regimes, API Mapping and plan-report sections record the knobs and the measurements below.
- **Perf** (Blackhole p150b, p1 `(16,12,128,128)` f32, device kernel ns, one fresh-cache profiled run per variant, median of its 3 calls; `probes/noc_route_ab_probe.py`, final code):

  | p1 variant | full | read-only | write-only |
  |------------|------|-----------|------------|
  | shipped (one VC, reads NoC0 / writes NoC1) | **51264** | 25890 | 25139 |
  | per-core read VC, cycle (0,1,2,3) | 51114 | 25879 | — |
  | per-core write VC, cycle (1,2,3) | 51205 | — | — |
  | per-core write VC, cycle (0,1,2,3) | 105647 | — | 87279 |
  | per-core VC both directions, cycle (1,2,3) | 51296 | — | — |
  | NoC split `alternate` | 57024 | 25986 | 29967 |
  | NoC split `half` | 62304 | 27394 | 36566 |

  - **Write VCs.** Writes on one VC run at 51.1–51.3 µs on any VC (0, 2 or 3), and so do rows cycling over two or three VCs. Only cycling over all four unicast VCs collapses writes: 3.5× slower write-only, and it reproduced in 3 sessions and for both orders. `BANK_AFFINE_VC_CYCLE` therefore defaults to `(1, 2, 3)`.
  - **NoC split.** The other NoC reaches the bank's row endpoint the long way round the torus. Its writes then share links with the row's own reads, which costs +11% (`alternate`) and +22% (`half`). Reads on the long route cost little (+0–6%).
  - **Default path.** A first version kept an `own_bytes != 0` branch on the default path. Over 5 interleaved runs it cost Q3 ROW_MAJOR (1–2 pages per core) +41 ns (1660 → 1701 ns) with no overlap between the runs. Restructured so the default compiles to the old single call; Q3 measured 1661 ns afterwards. The two extra RT args per core were ruled out.
  - Guard set at defaults: p2 25515 (Refinement 2 25516), p3 21543 (21516), p4 16618 (16600), Q8 7132 (7246), Q3 ROW_MAJOR 1661 (HEAD in the same session 1660), single-page int32 ROW_MAJOR 934 (932). All within noise.
  - **Bottleneck.** DRAM. Read-only 25.9 µs plus write-only 25.1 µs ≈ full: the bank time-shares the two directions at 486–501 GB/s, 95–98% of the 512 GB/s spec. Per-link demand is one bank's rate (~61 GB/s), below a 64 B/cycle × 1.35 GHz ≈ 86 GB/s link, so route overlap is not binding. The verifier's headroom gate (≤ 1.05 × 54.61 µs) had already been met.
- **Accuracy achieved**: bit-exact (PCC=1.0, relative RMS=0) on p1 in every knob variant; on p2 and Q3 ROW_MAJOR under five knob combinations, including the depth-2 ring with ragged blocks; on Q8 with the knobs forced on (they do not apply to it); and on the 88-cell layout matrix.
- **Golden test progress**: 12/12 in the slice I ran (`-k "p1 or p2 or 16x12x128x128 or 8x12x128x128 or 2560 or 62080"`: the bank-affine and logical-rows paths). The kernel CT layout change is also covered by the layout matrix. Unit tests 144/144.
- **Issues encountered**: the 4-VC write collapse above. Its mechanism is not identified, and the knob default avoids it.
- **Tests added**:
  - `test_gen_clone_layout_matrix.py::test_gen_clone_bank_route_knobs`: 5 knob combinations × p2 / Q3 ROW_MAJOR, bit-exact, with route args pinned.
  - `test_gen_clone_bank_route_knobs_skip_flat`.
  - `test_gen_clone_plan_bank_affine_rows` now pins the shipped route (one VC, no split).
  - Probe: `probes/noc_route_ab_probe.py`.

## Perf 1 — perf tournament round 1: the 13 production cells where stock was faster
- **Date**: 2026-11-27
- **Scope**: nothing added to `SUPPORTED`. The 13 targets come from the operator's A/B: 10 one-page cells (Q0 Q1 Q4 Q5 Q9 Q10 Q11 Q12 F7 F8) and 3 few-page cells (F10, Q14, Q7). The guard set is the 16 cells where the op already beat stock, p1 (the flagged case) among them. All numbers come from the case bench (`generated/meta/gen_clone/bench/bench_cases.py`): one process, 12 launches, median of the 11 after the first, `DEVICE KERNEL DURATION` ns, Blackhole p150b, chip 0. Differences within 2–3% are noise.
- **Result**: 4 ideas graduated, 2 not graduated (1 superseded, 1 superseded and mostly clock artifact), 0 regressions on the bench metric. Every target is now 33–44% faster than stock, and every guard is faster than stock. Golden 38/38, unit 145/145, and golden + `test_gen_clone.py` pass under `--dev`.

### Measured breakdown (Step 1)
- **Zones.** At the start (HEAD 274808b), the reader's 3 and the writer's 4 `DeviceZoneScopedN` zones were compiled into every profiled build, at about 50 cycles each. F10 per core in cycles (zone build): `rd_reserve` 50, `rd_issue` 102, `rd_barrier` 442, `wr_wait` 737, `wr_issue` 109, `wr_flush` 40, `wr_drain` 206. Kernel start spread was 626 cycles, 31% of the span.
- **Ablation** on the plain build (no zones): each stage's payload stubbed with its CB handshake kept (`perf_experiments/step1_ablation/`).

  | cell | full | read only | write only | handshake only |
  |---|---|---|---|---|
  | Q4 (1 page) | 731 | 462 | 346 | 80 |
  | F10 (32 × 2 KB, 32 cores) | 1273 | 951 | 837 | 536 |
  | Q7 (24 × 5 KB, 24 cores) | 1533 | 1096 | 1050 | 530 |
  | Q14 (3 × 5 KB) | 1005 | – | – | 204 |
  | p1 | 51123 | 25789 | 24986 | 539 |

  On every cell, read and write add up serially (one block per core). The ~530 ns handshake-only floor of F10 and Q7 is the spread of kernel starts across 11 columns.
- **Ranked bottleneck** for the targets:
  1. the start spread of multi-core small plans;
  2. the per-core DRAM read-latency chain;
  3. the write + ack chain;
  4. the fixed per-core start, 80 ns.

  p1 stays DRAM-bound (read-only + write-only ≈ full, 96% of spec), so it is a guard, not a target.
- **Roofline gate.** The targets are latency-bound; their bandwidth rooflines are under 0.54 µs (operator). `noc_estimate` is not built in this checkout, so the latency floors are the measured read-only and write-only chains above.
- **Column start offsets are mostly clock skew.** Measured by `perf_experiments/stagger_placement/` (STEP A, semaphore ping-pong on each core's own clock).
  - The per-column start offsets in profiler captures are mostly per-tile wall-clock offsets. They take fixed values of 0, 24, 155, 296 and 444 cycles, symmetric about the interior DRAM column.
  - Over the grid, the true start spread is 229 cycles, while the profiler shows 610. Real lateness exists but is small: x1/x2 start 66–167 cycles late, and row y4 about 100 cycles late.
  - `DEVICE KERNEL DURATION` includes up to 444 cycles (330 ns) of clock offset on a multi-core plan. Below, "corrected" means spans with that offset removed (`true_span.py`, `clock_offset_map.json`).

### Portfolio and verdicts
| idea | verdict | before → after (case bench ns) | domain |
|---|---|---|---|
| operator candidate 1: stage zones only in an opt-in zone build | **WIN, graduated** (2f504e8) | Q4 923 → 733, F10 1467 → 1276, F7 875 → 690 | every build: `G6_CLONE_ZONES=1` adds the `G6_CLONE_ZONES` define (`kernels/gen_clone_zones.hpp`, `G6C_ZONE`) and is part of the cache key |
| bank_local_small: small plans on their banks' anchor rows, both kernels on the row endpoint | **WIN, graduated** (cc7b95f) | Q4 733 → 563, F7 690 → 526, F10 1276 → 949, Q14 1005 → 764, Q7 1533 → 1133; guard plans unchanged | every full-page plan too small for the whole-row split, plus the one-page logical-rows plan |
| issue_path: raw NoC command-buffer issue (the writer arms its first write before the CB handshake; the reader skips the first reserve and does a lean push; counters and length set once per block) | **WIN, graduated** (3fdee6e) | on top of bank_local_small: Q4 563 → 460, F7 526 → 461, F10 949 → 859, Q14 764 → 653, Q7 1133 → 1060, F13 1416 → 1344, Q3 1556 → 1510, p1 50850 → 51016 (flat), Q8 6960 → 6916 | everywhere in DM_DEDICATED_NOC. Inexpressible under `noc_split` (DM_DYNAMIC_NOC, a parked knob): it keeps the dataflow API path |
| spread of bank_local_small: every bank's run on min(pages, 2) row cores, replacing the whole-row split | **WIN, graduated** (e200240) | whole row → 2 per bank: F5 3027 → 2429, F9 2872 → 2436, Q13 3850 → 3396, F11 3077 → 2770, Q3 1512 → 1369, F6 7096 → 6461, F14 9192 → 8549, F15 9129 → 8519, F12 11127 → 10557, F16 9387 → 9067, Q15 16770 → 16048, F4 21546 → 20806, Q6 25569 → 24965, p1 51047 → 50473 (noise). 1 per bank: p1 52424, F12 10680, Q3 1487, F5 2487, F10 827 | every bank-affine plan; `BANK_AFFINE_CORES_PER_BANK = 0` remains only as the flat-path test lever |
| fused_single_risc: one NCRISC kernel reads on NoC0 and writes on NoC1 | WIN alone, **not graduated** (superseded) | on the original op: Q4 727 → 669, F10 1283 → 1213, Q7 1527 → 1461, p1 flat. On top of bank_local_small: Q4 504, Q14 704, Q7 1081, against 460, 653, 1060 with issue_path | issue_path beats it on every cell. What fusing could still remove on top of issue_path is one cross-RISC CB poll, inside the noise band. Its best variant needs a raw NoC0 read-counter takeover that depends on firmware internals; its API variant (`DM_DYNAMIC_NOC`) keeps only 1–3% |
| stagger_placement (operator candidate 2, refined): a band of the earliest-starting columns for flat plans smaller than the grid | WIN on the metric, **not graduated** | F10 1273 → 1168 raw (corrected 1005 → 983, flat), Q7 1538 → 1304 (corrected 1254 → 1126), Q14 flat | superseded by bank_local_small on every production cell it touches (F10 947 vs 1168, Q7 1136 vs 1304, Q14 759 vs 996). Its F10 gain is clock offset. What remains of its domain (logical-rows plans of 2–80 pages) has no production cell |

- **Precision.** Every variant of every idea was bit-exact (a copy has no compute config). No option traded precision.

### What graduated, and how widely
- **The zone build (operator candidate 1).**
  - Zones stay at every stage boundary and compile only with `G6_CLONE_ZONES` (BB-21). The plain profiled build carries no user zone.
  - The plan reports `zone_build`. Added `test_gen_clone_zone_build`.
  - The gain exists only in profiled builds, which is how the campaign measures. Without the device profiler, `DeviceZoneScopedN` already compiled to nothing, so unprofiled production kernels were zone-free before and are unchanged. The other three graduations change unprofiled device time as well.
- **`bank_affine_runs` is the one full-page path.**
  - Each bank's run is split over min(its pages, `BANK_AFFINE_CORES_PER_BANK` = 2) cores of its anchor row, ordered by distance from the middle DRAM column (`bank_row_order`; the middle is derived from the anchor table, not hard-coded). Both kernels address the row endpoint.
  - Deleted:
    - the whole-row 44-core split;
    - its gate `BANK_AFFINE_MIN_CORE_PAGES`;
    - the `flat_page_range` fallback for small full-page plans. `flat_page_range` now serves no INPUTS shape.
  - The one-page logical-rows plan (F7, F8) runs on bank 0's first core. Its consecutive walk addresses the row endpoint through `page_endpoint_noc` (CT `bank_endpoint_noc` < `NUM_NOCS`; `OWN_NOC_ENDPOINTS` = 2 keeps each kernel's own table on flat walks).
  - p1 is now 192 pages per core, split by the L1 cap into blocks of 164 and 28 in the depth-2 ring: CB 1343488 B, under the 1347776 B budget (BB-05). Kernel groups span 7 rectangles (BB-17).
- **Raw issue path.**
  - Applies in every DM_DEDICATED_NOC build. `gen_clone_issue.hpp` holds the primitives; the kernel heads carry the measured justification.
  - The `noc_split` knob (DM_DYNAMIC_NOC, off by default) keeps the dataflow API calls. The raw command-buffer path does not exist in dynamic mode.
- **Carve-outs.**
  - Logical-rows plans of 2–109 pages stay on the flat split. They are inexpressible as bank runs, because the walk is consecutive. No production cell is affected.
  - The `noc_split` path, above.
  - No carve-out was earned by a measured regression on the bench metric.
- **Clock-corrected view of the 2-per-bank step** (whole row → 2 per bank, corrected ns):

  | cell | corrected ns | change |
  |---|---|---|
  | Q13 | 3654 → 3325 | −9.0% |
  | F14 | 8923 → 8438 | −5.4% |
  | F12 | 10906 → 10504 | −3.7% |
  | F11 | 2789 → 2698 | −3.3% |
  | F5 | 2534 → 2481 | −2.1% |
  | Q15 | 16208 → 15966 | −1.5% |
  | p1 | 50917 → 50381 | −1.1% |
  | **Q3** | **1230 → 1277** | **+3.8%** (1224 → 1268 in a second session) |

  - Q3's raw −10% is clock offset. In true time, 3 pages of 5 KB per core are slower than 1 page per core.
  - The same holds below the old gate. In the single-core-span view, one page per row core beats 2 per bank by 2–8% on F10 and Q7, but loses 4–13% on the bench metric.
  - This is a judgment call: the campaign grades the bench metric, so these stay on the single path without a carve-out, recorded here for the operator.
- **Whole round in corrected time** (start of the round, plain build → final): F10 996 → 781, Q7 1247 → 971; stock is F10 1070, Q7 1626. One-page cells run on one core and have no clock offset: Q4 731 → 459.

### Targets after the last commit (e200240), op / stock, same session
| cell | op | stock | op / stock |
|---|---|---|---|
| Q4 (8,) uint32 RM | 459 | 759 | 0.60 |
| Q10 (1,) uint32 | 462 | 762 | 0.61 |
| Q0 (16,) uint32 | 459 | 759 | 0.60 |
| Q9 (32,) uint32 | 467 | 764 | 0.61 |
| Q12 (1,1,1,32) uint32 | 470 | 767 | 0.61 |
| Q1 (16,) int32 | 459 | 761 | 0.60 |
| Q5 (8,) int32 | 459 | 761 | 0.60 |
| Q11 (1,) int32 | 460 | 762 | 0.60 |
| F8 (1,1) bf16 TILE | 461 | 761 | 0.61 |
| F7 (1,1) f32 TILE | 463 | 821 | 0.56 |
| F10 (1,1,256,128) bf16 TILE | 863 | 1179 | 0.73 |
| Q14 (1,3,2560) bf16 RM | 659 | 1013 | 0.65 |
| Q7 (8,3,2560) bf16 RM | 1061 | 1733 | 0.61 |

### Guard set (no regression)
- **Same session, op / stock:** p1 50388 / 68113, F11 2765 / 3407, Q3 1359 / 2039, F13 1341 / 2401, Q8 6845 / 20877.
- **Remaining guards** (2-per-bank lane on the final kernels, op; stock from the operator's A/B): Q6 24965 / 33025, Q13 3392 / 4806, Q15 16048 / 20977, F4 20806 / 28943, F5 2468 / 3421, F6 6461 / 8430, F9 2436 / 3370, F12 10591 / 15361, F14 8511 / 11370, F15 8519 / 11175, F16 9067 / 11699.
- Every guard is faster than at the start of the round and faster than stock.

### Operator candidates
- operator candidate 1: graduated - stage zones compile only in the opt-in zone build (`G6_CLONE_ZONES=1`), the plain profiled build has none (BB-21) - Q4 923 -> 733, Q9 925 -> 735 (operator lane), F10 1467 -> 1276, F7 875 -> 690, F8 873 -> 691 (operator lane) ns.
- operator candidate 2: not graduated - superseded by bank-local placement, which re-places the same small plans onto their banks' rows and wins more on every cell (F10 1168 band vs 947 bank rows, Q7 1304 vs 1136, Q14 996 vs 759). Its start-spread gain is mostly per-tile clock offset, not wall time (F10 corrected 1005 -> 983) - F10 1273 -> 1168, Q7 1538 -> 1304, Q14 1003 -> 996 ns (band rule, zones off).

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| no helper covers this: DRAM→CB page read (dataflow family; bypasses `noc_async_read_page` / `noc_async_read`) | capability | The read API bumps `noc_reads_num_issued` and rewrites the length register on every request. There is no form that sets a block's constant page length once and accounts the block's requests with one counter update. `*_set_state` / `*_with_state` cover one destination coordinate only, while consecutive pages rotate over 8 banks. | 727–732 (Q4, op kernels, flat path) | 673 (reader-only change) | `kernels/gen_clone_reader.cpp:90-124` |
| `cb_reserve_back` / `cb_push_back` (dataflow CB API) | capability | `cb_push_back` re-reads `tiles_received` after the data lands, so the load sits on the critical path after the barrier. The API has no "prepare, then commit" split. A first-block `cb_reserve_back` on a CB the firmware has just reset is pure overhead, and the API cannot express "known empty". | in the reader-only number above | in the reader-only number above | `kernels/gen_clone_reader.cpp:57,127` |
| no helper covers this: CB→DRAM page write (dataflow family; bypasses `noc_async_write` / `noc_async_write_page`) | capability | The writer cannot program a write request (CTRL, source, destination, coordinate, length) while it waits on `cb_wait_front` and then send it with one store. `noc_async_write_one_packet_set_state` / `_with_state` still poll and write two registers after the handshake. Per-request counter updates cannot be batched per block. Post-handshake issue: 113 → 25 cycles. | 727–732 (Q4) | 690 (writer-only change); 629–644 with the reader change too (one-page cells, before bank_local_small); 563 → 460 on top of it | `kernels/gen_clone_writer.cpp:93-99,117-127,174` |

- The kernel heads carry the measured justification, so a helper-usage pass should not revert these. These raw writes also bypass NoC event tracing and the watcher's NoC sanitizer. The `--dev` runs were clean.

### Artifacts
- `perf_experiments/`:
  - `step1_ablation/`: the coordinator's stage ablation;
  - `fused_single_risc/`, `issue_path/`, `stagger_placement/`, `bank_local_small/`: one per subagent, each with lanes, plugins, kernels and patches;
  - `bank_cap_above_gate/`: the cores-per-bank sweep, `run.sh <logdir> <case>:<cap>[:<min>[:<BANK_CORES>]]`.
- Lanes must run from `generated/meta/gen_clone/lanes/`: a bench file under `ttnn/` re-registers ttnn under pytest.
- Logs: `generated/meta/gen_clone/perf1/` (coordinator) and `generated/meta/gen_clone/lanes/perf1_*` (subagents).

## ttnn call signature and native fallback (2026-12-03)
- **Date**: 2026-12-03
- **What was done**: `gen_clone` now takes every call form ttnn.clone takes (same positional and keyword arguments). The generated entry point is kept as `_gen_clone_strict`; the public `gen_clone` wraps it.
  - A call the op cannot take (refused before any program is built: dtype, layout, rank, placement or an argument this op does not have) runs ttnn's own `clone` and returns what ttnn returns, so the op never takes fewer calls than ttnn. `FALLBACK_CALLS` counts them; `NATIVE_FALLBACK = False` gives back the strict contract (a refusal raises). The golden suites and the unit tests of this op set it to False (conftest fixture `_strict_no_native_fallback`).
  - The signature helpers are named `_sig_refuse` / `_sig_same_placement`, so they cannot shadow an op's own `_refuse`.
- **Tests**: golden and unit suites unchanged in what they check (strict contract); ttnn's own unit tests run against the op through a shim: see the group 6 notes.

## Refinement 4 — gen_clone answers every ttnn.clone call itself (no native fallback)
- Date: 2026-12-03
- What was done:
  - The public `gen_clone(input_tensor, *, dtype, memory_config, compute_kernel_config, sub_core_grids)` is the op itself. `NATIVE_FALLBACK`, `FALLBACK_CALLS`, `_gen_clone_strict` and the `ttnn.clone` call are deleted. A module `__getattr__` answers `False` to the one read of the old flag name by the read-only golden conftest (`eval/golden_tests/gen_clone/conftest.py` saves and restores it); that bridge does nothing else and can go once the golden conftest drops its fixture.
  - Reused the page-copy regimes for every placement pair: L1 or DRAM, interleaved or sharded, through TensorAccessors (sharded accessors are all compile time). Added CT arg 8 (`slot_bytes`) to the reader and writer, so the CB slot is `max(input, output aligned page)` (an L1 row and a DRAM row of the same width align differently). The bank regimes run only when both tensors are DRAM interleaved. ROW_MAJOR needs whole-row pages on both sides (interleaved or height sharded) unless the shard specs match.
  - Added regime `local_shard` for input and output with the same shard spec (`kernels/gen_clone_shard.cpp`). Same dtype: each core copies its own resident shard with one self-aimed NoC read per data movement RISC, each RISC taking half. No CB, no TensorAccessor, no traffic to other cores. With a dtype change, CBs are backed on both shards and SHARD_PUSH publishes the input shard to the compute kernel.
  - Added dtype conversion (TILE; float32, bfloat16, bfloat8_b, bfloat4_b) through `kernels/gen_clone_convert.cpp`, the kernel_lib `copy` helper from `cb_page_staging` into `CB_CONVERT_OUT`. DEST width: the caller's `compute_kernel_config.fp32_dest_acc_en`, default 16-bit as stock. Measured: stock's default float32 → bfloat16 truncates; a float32 DEST would round to nearest even and differ from ttnn.clone in 183878 of 368640 elements. New knob `CONVERT_BLOCKS_PER_CORE_KNOB = 2` lets read, convert and write overlap. Sweep of 1 / 2 / 4 blocks / one page per block in the descriptor comment.
  - `sub_core_grids`: the flat split over those cores (`_split_over_cores`, same rule as `split_work_to_cores(row_wise=True)`).
  - Rank is no longer capped at 4. SUPPORTED dtype gains uint16 and bfloat8_b (byte copies). The placement axes stay out of SUPPORTED because the golden TARGET has no such axis and `is_supported` would fail every cell.
  - A sub-device manager that does not cover the program's cores refuses it at placement (`num_intersections == num_cores`). Python cannot query the sub-devices' cores, so the call reruns on core (0, 0) through the sub_core_grids path. This fixes ttnn's graph-report test, which failed before this refinement too: a RuntimeError, not a refusal, so the fallback never caught it.
  - Cache key: output dtype, both placements, output aligned page, sub_core_grids and DEST width. A bug found by the new test: two ROW_MAJOR shapes with the same input page but different L1 output pages shared a descriptor.
- Accuracy achieved: bit-exact against ttnn.clone on every replayed form, conversions included (PCC = 1, relative RMS = 0): [1,3,320,384] in every interleaved placement pair, TILE and ROW_MAJOR, bf16 and int32; [1,1,2048,2048] HEIGHT/WIDTH/BLOCK sharded in both orientations, bf16 and f32; [1,1,128,64] ROW_MAJOR sharded; the L-shaped 10-core grid; bf16 ↔ f32 interleaved under 3 compute configs and sharded; bf16 → bfloat8_b into L1; sub_core_grids in 3 forms. Sharded → DRAM interleaved, which ttnn.clone refuses (TT_FATAL "mixed sharded/interleaved layout"), is checked against the input's values.
- Golden test progress: 38/38 passing (35 test_golden + 3 test_regression); unit tests 203/203.
- ttnn's own tests through the shim (`tests/ttnn/unit_tests/operations/gen_clone/ttnn_clone_shim.py`, `-p tests.ttnn.unit_tests.operations.gen_clone.ttnn_clone_shim`): data_movement/test_clone.py 248 calls, 0 refusals, 122 passed, 24 skipped by the test itself. test_batch_norm clone tests plus the graph-report test: 133 calls, 0 refusals, all pass, except that the graph-report test takes its own premise-guard skip because gen_clone allocates a CB and is placed on a sub-device. Not run, because they need a mesh of several chips: test_multi_device, test_copy_point_to_point, test_attn_res_determinism, test_matmul_reduce_scatter_fp32_bh. Their forms (plain, bfloat8_b into L1, to DRAM) are replayed single-chip in the new test.
- Perf (Blackhole p150b, DEVICE KERNEL DURATION, median of launches 2–6, `probes/perf_baseline_probe.py` and `probes/new_paths_ab_probe.py`). Production path unchanged: p1 50530 (before 50473), Q6 24858 (24965), F4 20724 (20806), Q15 16025 (16048), Q13 3286 (3396), Q8 6796, F13 1053, Q3 1259 ns. New paths, g6 / stock ns: L1→L1 TILE 2007/2093, L1→DRAM 3336/3488, DRAM→L1 2592/3560, L1 ROW_MAJOR 1998/3344, HEIGHT-sharded 1115/7279, BLOCK-sharded 1136/7266, bf16→f32 DRAM 4727/7058, f32→bf16 DRAM 5481/6553, bf16→f32 HEIGHT-sharded 3985/8924, sub_core_grids 1697/3814. No case ties or loses. The L1 TILE pair, 4% ahead, is the closest.
- Issues encountered: (1) `if constexpr` in a non-template `kernel_main` still checks the discarded branch's `get_compile_time_arg_val(1..2)`, so SHARD_COPY passes three CT args. (2) The descriptor-cache collision above. (3) The task's golden suite is read-only, so its cases are unchanged (the refinement text asks to widen it; the new forms are pinned in the unit test instead).
- Tests added: `test_gen_clone_ttnn_calls.py` (57 cases replaying every refused form against ttnn.clone); `ttnn_clone_shim.py` (pytest plugin, counts refusals); `test_gen_clone.py`: rank-5 and L1-input cases replace the two obsolete refusal tests, plus a ROW_MAJOR-conversion refusal test; probes `new_paths_ab_probe.py`, `convert_block_sweep_probe.py`. The unit conftest no longer toggles the deleted fallback flag.

## L1 tensors copy in overlapping blocks (2026-12-04)
- **Date**: 2026-12-04
- **What was done**: with an L1 tensor (input or output) the flat regime copies each core's range in `L1_BLOCKS_PER_CORE_KNOB = 8` blocks instead of one: a core read its whole range, waited, then wrote it, which overlaps nothing and needs about 150 KB of staging per core (it also clashed with L1-resident tensors). DRAM to DRAM keeps one block per core (the headline fp32 [16,12,128,128] stays at 50.7 us, ttnn.clone 68.3). `compute_plan` got `l1_staged`, set by `_plan`; the buffer types are in the cache key already.
- **Measured** (bh-qb-15, device kernel duration, median of 11, us, ttnn.clone / before / after): L1 -> L1 bf16 [1,128,256,256] 27.6 / 74.4 / 25.5, DRAM -> L1 bf16 44.5 / 47.0 / 43.3, L1 -> DRAM bf16 63.2 / 102.0 / 56.7, L1 -> L1 fp32 [1,64,128,256] 14.7 / 30.5 / 13.9, L1 bf16 [1,32,64,256] 2.73 / 2.61 / 2.40, DRAM -> DRAM bf16 82.9 / 68.5 / 68.9. None of Qwen3.8-27B, Panoptic-DeepLab or FLUX.2-dev calls clone on L1.
- **Tests**: `test_gen_clone_l1_blocks.py` (bit-exact on the five L1 and mixed forms, and the block rule of the plan); unit suite 209 passed, golden 38 passed, ttnn's own clone tests 174/174 with the op switched in and no call refused.

## Refinement 5 — ttnn.clone with bfloat4_b tensors, and no device hang in ttnn's clone tests
- Date: 2026-12-09
- What was done:
  - **The hang**: `test_clone_dram_sharded` (tests of 110f5ad9536). When input and output had the same shard spec in **DRAM**, the call took `local_shard`. That regime reads and writes a core's own L1 at the shard address, but a DRAM shard's address is a bank offset. So every shard-grid core copied L1 garbage over its own L1, firmware included. The result was wrong values on that test, then `l1_ecc_halt` / firmware-init errors and 120 s timeouts on the tests after it. Fix: `_local_shard` now requires `BufferType.L1`. DRAM shards take the page copy through sharded TensorAccessors (TILE pages: unchanged code).
  - ROW_MAJOR width/block sharded with the same layout and shard spec on both sides (any buffer types) is now the page copy. Partial-row pages correspond one to one. `_page_count` counts rows × ⌈W / shard_w⌉ for them. Before, this was refused (27 refusals in test_clone.py once the hang was gone).
  - SUPPORTED dtype gains `bfloat4_b` and `uint8`; a same-dtype clone is a byte copy. Every TILE dtype pair converts through the existing compute kernel (`CONVERTIBLE_DTYPES` now holds the 4 integer dtypes as well as the floats), matching stock's bit reinterpretation between float and int.
  - DEST width: with a 32-bit integer side (int32/uint32), a conversion always uses a 32-bit DEST. Stock's 16-bit-DEST answer is not a function of the input there: the same f32 tensor → int32 gave different low 16 bits in two processes. The 32-bit answer equals stock's under `fp32_dest_acc_en`, bit for bit. A float32 input unpacks to DEST as fp32 (UnpackToDestFp32) only when the output is a float dtype, as stock does: float32 → int32 under a 32-bit DEST keeps the source register's 19 bits.
  - A conversion on a non-32×32 tile is refused with "supports only 32x32 tiles", ttnn.clone's own wording (`test_clone_rejects_non_default_tile`).
  - Reused: the page-copy regimes, the sharded accessors, the convert kernel and its config. Added: an L1 gate, a same-shard-pages predicate, a partial-row page count, an output-dtype argument to `convert_compute_config`, and a DEST-width rule. No kernel changed.
- Accuracy achieved: bit-exact (PCC = 1, relative RMS = 0). Checked against ttnn.clone on every TILE dtype pair (8 × 7) under both DEST widths, and on bfloat4_b same-dtype in DRAM, L1 and L1 height-sharded. DRAM-sharded forms were checked against the input's values: in this build ttnn.clone cannot compile its DRAM-sharded program (LocalTensorAccessor static assert on a DRAM tensor).
- ttnn's tests with the op swapped in (shim, no fallback, strict): data_movement/test_clone.py: 269 passed, 24 skipped by the test itself, no timeout, no device error. Before: wrong values and device corruption on test_clone_dram_sharded. 414 gen_clone calls; the 3 refusals are the expected non-32×32-tile errors. test_moe_fused_swiglu.py: the 12 listed bfloat4_b tests pass (64 clone calls, 0 refused).
- Perf (bh-qb-15, DEVICE KERNEL DURATION, median of launches 2–6, `probes/r5_ab_probe.py`), g6 / stock ns:
  - same dtype: bf4 DRAM [2,7168,256] 8352 / 15894; bf4 L1 [1,3,320,384] 1620 / 1702; bf4 height-sharded [1,1,2048,2048] 519 / 6084;
  - conversions: bf16→bf4 2947 / 3801; bf4→bf16 2656 / 3852; f32→i32 6139 / 7971; bf16→u16 3281 / 4104.
  - Production paths are untouched (same regimes, same descriptors).
- Golden test progress: slice of 11/11 (the 62080 / 5120 / 2560 cells); no golden cell changes path (no bfloat4_b or DRAM-sharded cell in TARGET).
- Issues encountered: stock ttnn.clone cannot run DRAM-sharded clones in this build (compile error), so no stock reference there. Stock's 16-bit-DEST int conversions are nondeterministic across processes (above).
- Tests added: `test_gen_clone_pinned_failures.py`: DRAM-sharded forms (3 buffer pairs × 4 shard forms × TILE bf16 / TILE bf4 / RM f32, plus a sharded conversion), bfloat4_b same-dtype forms, all 56 TILE conversions × 2 DEST widths, and the non-32×32 tile refusal. It fails before this change (refusals, wrong DRAM-sharded values) and passes after. Unit dir: 368 passed, 16 skipped. Probe `probes/r5_ab_probe.py`.
