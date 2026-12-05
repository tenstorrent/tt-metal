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
