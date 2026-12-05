# Changelog: g6_chunk

## Phase 0 — Core Implementation
- **Date**: 2026-12-05
- **What was done**: Initial implementation via the incremental pipeline (planner → implementer → verifier).
  - Built the design's single device regime ("flat-page-range staged copy") plus the P = 1 identity path.
  - The reader (NCRISC/NoC0) streams contiguous flat-page ranges of x into `cb_page_stage`.
  - The writer (BRISC/NoC1) routes each page to (piece k, page q) with a carry cursor initialised once from `start_page`.
  - Work split: `split_work_to_cores(full grid, total_pages, row_wise=True)`.
  - Knobs `BLOCK_TILES = 16` and `CB_DEPTH_BLOCKS = 2` are single-source host constants; `block_tiles = min(BLOCK_TILES, core_pages_max)`.
  - Deviation from the design: `MAX_PIECES` lowered from 1024 to 256, because the portable runtime-arg floor is 341 words (BB-04).
- **SUPPORTED at Phase 0**:
  - dtype = [bfloat16], layout = [TILE], memory_config = [dram_interleaved], alignment = [tile_aligned].
  - Ranks 2–4, every dim, any chunks with tile-boundary cuts, P ≤ 256.
  - This equals TARGET.
- **Accuracy achieved**: bit-exact. PCC = 1.0, max_abs_err = 0, rel_rms_err = 0, 0 ULP, and got/true ratio ≡ 1.0. Measured on 4 shapes via `test_g6_chunk_precision_baseline.py`: c3, c1 at dim −1 and −2, and c2.
- **Device perf (Tracy, BH, 3 calls)**:
  - c1 85.9–86.2 µs (≈ 439 GB/s, 1.17× the DRAM floor);
  - c2 336.7–337.9 µs (≈ 448 GB/s);
  - c3 1.35–1.37 µs.
- **Golden suite at Phase 0**:
  - **L1 capture off**: 11/11 (supported_pass 8, loud categories 0), in `verifier_report_no_l1_capture.json`.
  - **Harness L1 capture on**: 10/11 (`verifier_report.json`). The `one_piece` loose case fails in the harness's `l1_profiling` teardown with `peak_total=0`. P = 1 must allocate and launch nothing by contract, so this was escalated to the harness owner rather than worked around.
- **Issues encountered**: no op defects. The verifier review found no code changes necessary. The single golden failure is the harness L1-capture conflict above.
- **Tests added**:
  - `test_g6_chunk.py` (acceptance, by the planner);
  - `test_g6_chunk_precision_baseline.py`;
  - `test_g6_chunk_perf_bench.py` (profiler bench for the production cases).
