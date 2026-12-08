# Changelog: g6_split

## Phase 0 — Core Implementation
- **Date**: 2026-12-05
- **What was done**: Initial implementation through the incremental pipeline (planner → implementer → verifier).
  - One `generic_op` program: an interleaved-DRAM page permutation with a reader (NCRISC/NoC0) and a writer (BRISC/NoC1), and no compute kernel.
  - One double-buffered CB (`block_tiles = 16`, depth 2, 64 KiB).
  - Contiguous flat-page ranges over the full grid.
  - Writer-side carry-cursor decode to `(piece, page)`.
  - Addresses travel in common RT args and are patched on every call. A Python descriptor cache is keyed by shape, dtype, layout, memcfg, split_size, dim and device.
- **SUPPORTED at Phase 0**: dtype=[bfloat16], layout=[TILE], alignment=[tile_aligned]; every dim in [-4, 3]; any split_size ≥ 1 with tile-boundary cuts; K ≤ 256; DRAM interleaved.
- **Accuracy achieved**: bit-exact. PCC = 1.0, max_abs_err = 0, rel_rms_err = 0, 0 ULP, got/true ratio exactly 1.0. Measured on 4 shapes with `test_g6_split_precision_baseline.py`.
- **Device perf (flagged production case)**: 72.7 µs (110 cores), about 437 GB/s, ≈ 1.17× of the BH DRAM bound. The time is flat from 44 to 110 cores and across block/depth knobs, so the case is DRAM-bound.
- **Golden suite at Phase 0**: 10 / 10 pass. Per `verifier_report.json`: 7 supported_pass and 3 untagged regression tests; 0 supported_fail, 0 xpass_drift and 0 xfail_wrong_mode.
- **Issues encountered**: one verifier fix. `validate()` no longer re-runs `split_work_to_cores` on every call for the L1 check; it checks the knob-ceiling bound instead. No drift fixes were needed.
- **Tests added**: test_g6_split.py (acceptance), test_g6_split_precision_baseline.py, test_g6_split_perf_bench.py (device-perf bench for the flagged case).

## Refinement 1 — Speed up the perf-flagged production split
- **Date**: 2026-12-05
- **What was done**: Measured every named DRAM-side lever on the flagged shape `(1,1,32,248320)`, split_size 62080, dim 3, with `test_g6_split_perf_bench.py` under `--profile`. Each lever is kept as a live host knob, single-source in `g6_split_program_descriptor.py`, defaulted to the old behaviour:
  - **`READ_TRIDS`** (catalog `trid_double_issue`, lamp L4): the reader runs a transaction-id sliding window that retires the oldest block with a per-id barrier. Sweep: depth 2/3/4 × block 4/8/16 → 72.1–74.1 µs (flat).
  - **`WRITE_TRIDS`** (writer-barrier granularity, the writer twin): the writer runs a write-trid window, so a slot is popped once its own writes have left L1 rather than after a flush-all per block. 16/2/w2 → 73.7 µs; r3+w3 → 74.6–75.0 µs; bt32 r4+w4 → 73.8 µs (flat).
  - **`BANK_AFFINE`** (catalog `bank_stagger` / bank affinity): a stride-#banks walk, bank class by bank class (`walk_start_page()` on the host and a matching cursor in both kernels), with in-bank contiguous runs coalesced into wide reads and writes.
    - Bank classes on clustered cores: 103 µs.
    - Bank classes dealt to spread cores: 89 µs.
    - Spread cores with coalescing disabled: 89 µs.
    - Conclusion: a 20–40% regression, caused by the affinity itself. Parked off.
  - Posted writes (throwaway): 72.6 µs, flat, so not kept, because posted writes give no completion guarantee to DRAM.
  - The coalescing and wrap logic is compile-time gated on `bank_stride > 1`, so the default path issues the original per-page stream. `effective_cb_depth_blocks()` sizes the CB ring for both trid windows; the default is unchanged at 2.
- **Device perf**:
  - Flagged case: HEAD 72.7 µs vs new default 73.1–73.4 µs (noise band).
  - K = 1 guard: 72.7 vs 72.8 µs.
  - Ablation: read-only (writes stubbed) 41 µs, about 388 GB/s. Write-only (reads stubbed) 52 µs, about 306 GB/s. Both together 72.5 µs, about 438 GB/s, 86% of the 512 GB/s spec.
  - Verdict: DRAM / NoC-endpoint bound. No issue-side or barrier lever moves it.
- **Accuracy achieved**: bit-exact (PCC = 1.0, rel RMS = 0) on all acceptance shapes. This holds at the default and with every lever on (BANK_AFFINE, READ_TRIDS=3, WRITE_TRIDS=3, block 4).
- **Golden test progress**: 10/10 passing.
- **Issues encountered**: Tracy capture intermittently produced no CSV, so those variants were re-run. No kernel issues.
- **Tests added**: the `prod_k1` guard case (`split_size = 248320`) in `test_g6_split_perf_bench.py`.

## Refinement 2 — g6_split answers every ttnn.split call itself
- Date: 2026-12-07
- What was done:
  - **API.** `g6_split(input_tensor, split_size, dim=0, *, memory_config=None)`, the signature of `ttnn.split`.
    - `split_size` takes an int (numpy ints included) or a list/tuple. `dim` takes any value in [-rank, rank-1].
    - Error forms raise what `ttnn.split` raises: RuntimeError for zero/negative sizes, empty or non-covering lists, a zero-size split dim, an out-of-range dim, uint8 or bfloat4_b TILE cuts inside a tile, and invalid shard specs. TypeError for float or None arguments, a positional memory_config, and output-tensor kwargs.
    - A host input (stock segfaults) raises RuntimeError.
  - **Output specs** follow the stock rules, reverse-engineered black-box: padded shape, the bfp→bf16 dtype for pieces that start inside a tile, the memory config (inherit / rescale / DRAM fallback / synthesized shard spec) and zero-volume outputs (no program).
  - **Regime A (permute).** The Phase 0 reader/writer is generalised to any rank, dtype and layout, list sizes, and sharded or interleaved tensors.
    - Pieces are reached through ≤ 4 TensorAccessor groups plus a shared piece table (`kernels/g6_split_pieces.hpp`).
    - The stage page stride is now explicit. `get_tile_size()` was wrong for ROW_MAJOR rows.
  - **Regime B (gather, new `kernels/g6_split_gather.cpp`).** It handles TILE element shifts (incl. the bfp8/bfp4 → bf16 decode), ROW_MAJOR last-dim cuts, page-width changes and very wide rows.
    - It runs two instances per core (NCRISC and BRISC).
    - The ROW_MAJOR path is batched: alignment-matched reads land directly in the stage, the rest use a funnel-shift copy, one read barrier per batch, and writes are overlapped with write trids.
  - **Program cache.** The key was `repr(tensor.spec)`, which is an object address: it never hit and could collide on a reused address. It is now an explicit (shape, padded shape, dtype, layout, memory-config) key.
  - Reused: the reader, the writer's carry cursor and the work split. Added: the piece table and accessor groups, the gather kernel, and the output-spec rules.
- Accuracy achieved: bit-exact against `ttnn.split` (and torch) on every grid case. PCC = 1.0, relative RMS = 0 for every bf16/fp32/int case, and bfp8 pieces equal stock's bit for bit. The 135 call forms of `test_g6_split_ttnn_calls.py` cover ranks 1–6, 8 dtypes, TILE/ROW_MAJOR, aligned and non-aligned cuts, DRAM/L1, H/W/B sharded in and out, nospec memory configs, zero volume and the error forms.
- Golden test progress: 10/10 passing.
- `ttnn_unit_test_refusals.md` lists no refused call: no test in ttnn's unit suite calls `ttnn.split`. ttnn's nightly `test_universal_input_tm_split.py` with `ttnn.split` shimmed to `g6_split` gives 88/88 passing, 182 calls answered and 0 forwarded.
- A/B device kernel time vs stock (median of 11 launches per side, same session; `test_g6_split_ab_stock.py` + `ab_stock_report.py`), in ns, g6 vs stock:

  | Case | g6 (ns) | stock (ns) | g6/stock |
  |---|---|---|---|
  | prod | 72 859 | 88 087 (4 slices) | 0.83 |
  | tile_w_aligned | 10 672 | 11 981 | 0.89 |
  | tile_h_aligned | 10 712 | 12 754 | 0.84 |
  | tile_batch | 5 341 | 7 883 | 0.68 |
  | tile_list | 8 194 | 9 185 | 0.89 |
  | tile_w_nonal | 31 032 | 43 818 | 0.71 |
  | tile_h_nonal | 23 179 | 34 335 | 0.68 |
  | tile_fp32 | 10 619 | 14 639 | 0.73 |
  | tile_bfp8 | 3 003 | 5 321 | 0.56 |
  | tile_l1_to_dram | 1 466 | 1 856 | 0.79 |
  | rm_w | 5 826 | 9 051 | 0.64 |
  | rm_w_odd | 22 207 | 27 997 | 0.79 |
  | rm_h | 5 396 | 7 899 | 0.68 |
  | rm_small | 964 | 1 884 | 0.51 |
  | rm_hs_in | 1 089 | 1 314 | 0.83 |
  | many_chunks (130 pieces) | 3 888 | 53 571 (91 programs) | 0.07 |

  - **Ties / losses:** `tile_hs_in` (H-sharded 128×64 TILE, split 32 on W) ties at 724 vs 711 ns (+2%). `tile_small` (64×64 L1 TILE, split 32) loses at 711 vs 616 ns (+95 ns, 1.15×). It is fixed-latency: one tile per core through reader → CB → writer. Fewer cores is worse (`MIN_PAGES_PER_CORE` 4 → 1037 ns, 16 → 1039 ns), so the knob stays at 1.
  - The flagged production case did not regress: 72.7 µs before, 72.7–73.2 µs now.
  - `prod_k1` (K = 1) has no stock baseline because stock `ttnn.split` segfaults on it.
- Issues encountered:
  - ROW_MAJOR permute used `get_tile_size(cb)` as the L1 stride (wrong for rows). Fixed with an explicit CT arg.
  - The `repr`-based cache key collided (see above).
  - Stock quirks matched rather than "fixed":
    - bfp8 pieces at a non-aligned offset come back as bf16;
    - bfp4 and uint8 non-aligned TILE cuts raise;
    - a nospec sharded memory_config with a non-tile-aligned piece width falls back to DRAM.
  - One structural limit: at most 4 distinct output accessor specs per call and ≤ 330 runtime words for the piece table (equal splits: ~329 pieces; unequal lists: ~109 pieces). Beyond that, g6_split raises RuntimeError where stock answers.
- Tests added:
  - `test_g6_split_ttnn_calls.py`: 135 grid cases + 5 call-style tests, each against `ttnn.split` on the same input.
  - `test_g6_split_ab_stock.py` + `ab_stock_report.py`: the A/B device-time bench.
  - `test_g6_split.py`: Phase 0 refusal tests turned into positive tests (rank 3, L1 input, list split_size, non-aligned cut). Error-kind tests now match stock (float → TypeError).

## Perf 1
- Date: 2026-12-08. Board: Blackhole p150b, 1350 MHz. Metric: `DEVICE KERNEL DURATION [ns]`, median of the 11 calls after the first. Stock `ttnn.split` and g6_split ran in the same process (`generated/meta/g6_split/bench/bench_cases.py`, `BENCH_IMPL=both`), stock as a black box.
- Targets, by the user's exception for this round: `tile_small` (4 tiles) and `tile_hs_in` (8 tiles), the two forms where g6_split did not beat stock. The flagged LOOSE_CASES entry (prod) is a guard.

### Measured breakdown (before)
Path: permute regime. Reader (NCRISC) NoC-reads each x page into `cb_page_stage`, then a barrier, then a push. Writer (BRISC) waits, decodes the destination, NoC-writes, then a barrier. One tile per core.

Ablation on `tile_small`; stubs keep the CB sync:

| run | ns |
|---|---|
| full | 704 |
| reads stubbed | 431 |
| writes stubbed | 429 |
| both stubbed (launch + CB handoff floor) | 133 |

`tile_hs_in`: full 723, reads stubbed 473, writes stubbed 457, both stubbed 176. First-to-last core start was 127 ns (stock ~70).

Zones on `tile_small` (each zone adds ~38 ns):

| zone | ns |
|---|---|
| reader_reserve | 35 |
| reader_issue | 82 |
| reader_barrier | 216 |
| writer_wait | 357 (starved by the reader) |
| writer_issue | 135 |
| writer_flush | 27 |
| writer_barrier | 73 |

- **Ranked bottleneck:**
  1. The L1→L1 read (~285 ns), which runs serially in front of the write.
  2. The write (~285 ns).
  3. Launch plus handoff (~133 ns).
- **Roofline:** none applies. These are 2 KiB transfers, one per core, so the cost is fixed latency, not bandwidth.
- **Operator's inference:** I confirm the serial chain. The extra ~90 ns over stock is not the CB handoff, though. Ideas B and C measured it as core placement (row 1×4 vs stock's 2×2: distance to the banks) plus ~30 ns of issue-path software.
- **Instrumentation:** `kernels/g6_split_zones.hpp` `G6_ZONE("<stage>")` is permanent in the reader, writer and owner kernels. It compiles in only with `G6_SPLIT_ZONES=1`, so profiled benches measure zone-free kernels. `perf_instrumentation.hpp` does not exist on this checkout.

### Portfolio and verdicts
Experiment dirs are under `perf_experiments/`.

| idea | verdict | tile_small (stock / before / cand) | tile_hs_in (stock / before / cand) | domain |
|---|---|---|---|---|
| A `source_owner_copy`: the owner core NoC-writes its resident pages straight to the pieces; no read, no CB. Variant br2: pages split BRISC/NCRISC, one-page cores on BRISC | **WIN, graduated** | 604 / 702 / 461 | 706 / 720 / 219 | every L1 x in the permute regime; carve-outs below |
| B `self_contained_dual_risc`: each RISC reads and writes its own pages from one L1 slot, no cross-RISC CB | REGRESSION on interleaved (tile_small 721, tile_l1_to_dram 1874, tile_batch +13–18%, prod +4–5%). WIN on HS only with owner placement (385 ns). **Superseded by A** (219 ns) | 607 / 704 / 721 | 707 / 720 / 385 | — |
| C `cheap_issue_path`: one-packet read, skip first reserve, host-decoded cursor, hoisted accessor, one-packet write, no last flush | small WIN on <32-tile forms (all levers 670 / 692). Only one-packet read is individually real. Flat on >32-tile cells (prod 72992 vs 73270, tile_batch 5327 vs 5300). **Not graduated** | 605 / 702 / 670 | 708 / 719 / 692 | after A, its path only serves DRAM x, where every measured >32-tile cell is flat |

Other single-kernel variants measured in C:
- read+write on one RISC: 751 ns (slower).
- `nbar` (end on writes flushed, no ack wait): 467 ns. It is **unsafe**: a late ack lands in the next kernel. Rejected as a hazard, not as a precision option.

### What graduated: A (commit "Perf 1: source-owner copy for L1 inputs")
- **New kernel `kernels/g6_split_owner.cpp`, with `build_program_owner` and `l1_page_owners`.**
  - Page→owner comes from the allocator's page table, `ttnn._ttnn.reports.get_buffer_pages`. It is read once per program-cache key. Only offsets from the buffer base are kept, so cached programs are patched per call as before.
  - It is the unqualified path for every L1-resident x in the permute regime: interleaved, and height/width/block/ND sharded.
- **Carve-outs.** Both are narrow `if cannot: legacy` checks returning `None`:
  1. **x in DRAM.** There is no owner core, so the pattern has no meaning there. The reader/writer pipeline stays for DRAM x, which keeps it alive; no code was deleted.
  2. **A core's run table exceeds the runtime-arg budget** (`OWNER_MAX_RT_WORDS` = 300). This is inexpressible as written: a width/block shard taller than ~70 tiles gives one run per shard row. A 2D run encoding would remove the carve-out.
  - There are no measured-regression carve-outs; A regressed no cell.
- **Domain sweep (idea A, ns: stock / g6 before / A):**

  | cell | stock | g6 before | A |
  |---|---|---|---|
  | big_l1_w [512,1024] | 3507 | 2754 | 1184 |
  | big_l1_h [1024,512] | 5425 | 2702 | 1067 |
  | big_hs4 [4096,64], HS on 4 cores | 5565 | 3226 | 1454 |
  | big_hs32 [4096,256], HS on 32 cores | 11561 | 11953 | 939 |
  | rm_l1_h [1024,256], ROW_MAJOR | 3244 | 1802 | 697 |

  - Using only the owner cores does not hurt few-core sharded inputs.
- **Correctness:** golden 10/10. `test_g6_split_ttnn_calls.py` + `test_g6_split.py`: 158/158, including H/W/B-sharded and L1 inputs. Bench forms are bit-exact against `torch.split`.
- **Whole op after graduation** (same-run BENCH_RATIO g6/stock, one program per call everywhere):

  | case | stock ns | g6_split ns | BENCH_RATIO |
  |---|---|---|---|
  | tile_small (target) | 607 | 459 | **0.756** |
  | tile_hs_in (target) | 708 | 218 | **0.308** |
  | prod (flagged guard) | 87156 (4 progs) | 72916 | 0.837 |
  | rm_small | 1843 (2 progs) | 967 | 0.525 |
  | rm_hs_in | 1309 (2 progs) | 1073 | 0.820 |
  | tile_l1_to_dram | 1821 | 1108 | 0.608 |
  | tile_batch | 7889 (4 progs) | 5362 | 0.680 |

- **Guard set: no regression.**
  - DRAM-input cells (prod, tile_batch) keep the unchanged pipeline and are flat (72.9 µs, 5.36 µs).
  - rm_small and rm_hs_in take the gather regime, which is unchanged; both are flat.
  - tile_l1_to_dram improved by 24%.
- **Breakdown after** (`tile_small`, zones on): owner_issue 114 ns, owner_barrier 198 ns. What remains is one write round trip per page.

### Operator candidates
- operator candidate 1 (source-owner copy for L1 inputs): **graduated**.
  - tile_small 699 → 459 ns (stock 607).
  - tile_hs_in 719 → 218 ns (stock 708).
- operator candidate 2 (single-RISC tiny path, no cross-RISC CB wait): **not graduated**.
  - It is slower when it does both read and write on one RISC: tile_small 704 → 717–751 ns, tile_hs_in 720 → 738–790 ns (ideas B and C).
  - The handoff it removes is worth less than the reader/writer overlap it loses.
  - The no-read part of the idea lives on in candidate 1 for L1 inputs.

### Helper bypasses — none
No kernel_lib helper was bypassed. The owner kernel uses the raw `noc_async_write` / `noc_async_write_barrier`, as the op's reader and writer already use the raw page API. kernel_lib has no helper for "write resident pages to a permuted destination", and with no CB there is nothing for a stream helper to wrap. That is a missing helper family, not a bypass of an existing helper.

### Notes
- Tracy capture intermittently failed (exit 3, no CSV) on some profiled runs. Reruns were clean.
- The experiment benches import torch inside their test functions; the ttnn global-torch-import hook requires it.
