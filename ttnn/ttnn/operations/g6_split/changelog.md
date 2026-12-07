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
