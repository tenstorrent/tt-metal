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

## Refinement 1 — Speed up the perf-flagged production chunk (c1)
- **Date**: 2026-12-05
- **What was done**: Added four live host knobs, single-source in `g6_chunk_program_descriptor.py` and resolved in `plan_work()`. All are defaulted to Phase-0 behaviour.
  - **`BANK_STAGGER`**: each core's walk starts `walk_rotation()` pages into its own range and wraps, so core idx starts on DRAM bank idx % 8. It travels as a per-core RT arg `walk_rot`, and the reader and writer walk the identical order.
  - **`WRITE_BLOCK_ROTATE`**: CT arg `write_rot`. The writer issues each block from a slot offset and wraps, which de-correlates the write bank from the read bank (q ≡ p mod 8 on c1).
  - **`READER_NOC` / `WRITER_NOC`**: explicit NoC pinning.
  - **Existing knobs swept**: `BLOCK_TILES` and `CB_DEPTH_BLOCKS`.
  - **Writer refactor**: the carry cursor moved into a `PageCursor` struct, with wrap-aware `advance()` and `decode()`.
  - Reused the existing reader, writer, CB and descriptor; no new kernel or program branch.
- **Device perf, c1, Tracy, 3 calls each**:

  | Variant | Device time (µs) |
  |---|---|
  | default (16/2) | 85.9 |
  | stagger | 86.0 |
  | write-rotate 8 | 86.5 |
  | stagger + rotate 4 | 86.6 |
  | 8/2 | 85.6 |
  | 32/2 | 86.7 |
  | 42/2 | 87.4 |
  | 84/1 | 89.3 |
  | 16/3 | 87.6 |
  | 16/4 | 88.2 |
  | 32/3 | 87.5 |
  | 42/3 | 88.0 |

  - Every variant is within or under the noise band.
  - Guards under default, stagger, and stagger + rotate 4: c2 337–338 µs and c1 dim −2 86.3–87.4 µs, all flat.
- **Incumbent `ttnn.chunk`**:

  | Case | Device time | g6_chunk speedup |
  |---|---|---|
  | c1 | 100.2 µs (2 × Slice at ≈ 50 µs) | 1.17× |
  | c2 | 405 µs | 1.20× |
  | c3 | 2.37 µs | 1.77× |

- **Ablation on c1**:
  - Read-only: 48.8 µs (387 GB/s).
  - Write-only: 62.9 µs (300 GB/s).
  - Both: 86 µs (439 GB/s combined DRAM traffic).
  - Writer on NoC0: 106 µs write-only. Reader on NoC1: 76.7 µs read-only. The default (read NoC0, write NoC1) is optimal.
  - The NPE 110-core grid ceilings are ≈ 398 GB/s read on NoC0 and ≈ 312 GB/s write on NoC1, so both halves sit at their ceiling.
  - The op is DRAM/NoC-endpoint bound at its practical bound.
- **Accuracy achieved**: bit-exact (PCC = 1.0, relative RMS = 0). This holds on c1, c1 dim −2, c2, c3 and rank-3 (3, 96, 320) chunks 3 dim 1, under every knob combination swept.
- **Golden test progress**: 11/11 passing (`EVAL_CAPTURE_L1=0`). Unit dir 47/47.
- **Issues encountered**: None. The read-trid window (L4) was not tried: it is issue-side, the reader is not the binding half, and the sibling op measured it flat.
- **Tests added**: `test_g6_chunk_perf_sweep.py` covers a knob-sweep and bit-exact check over all knobs (env `G6_SWEEP` / `G6_CASES`), plus the stock `ttnn.chunk` incumbent bench.
