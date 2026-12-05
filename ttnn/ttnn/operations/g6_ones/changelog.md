# Changelog: g6_ones

## Phase 0 — Core Implementation
- **Date**: 2026-12-05
- **What was done**: Initial implementation via incremental pipeline (planner → implementer → verifier). Regime R-page: a writer-only program in which each active core fills one L1 page of ones and writes its contiguous range of output pages, with one barrier. Work is split over the full grid.
- **SUPPORTED at Phase 0**: dtype=[bfloat16], layout=[TILE_LAYOUT]. There are no other axes.
- **Accuracy achieved**: bit-exact. 0 mismatches. PCC=1.0, max_abs_err=0, rms_err=0. Measured on 2 shapes, c1 and c2, via `test_g6_ones_precision_baseline.py`. c3 and c4 are skipped until they are in SUPPORTED; a bypass probe showed them exact too.
- **Golden suite at Phase 0**: 14 / 20 cells passing (`verifier_report.json`). The other 6 are xfail_expected (c3 fp32, c4 uint32 RM). 0 loud categories.
- **Perf baseline**: device kernel ns: c2 12 073, c3 5 059 (validate() bypassed). Both on 110 cores.
- **Issues encountered**: no drift. Code review deleted the unreferenced comment-only `g6_ones_reader.cpp` and `g6_ones_compute.cpp` stubs.
- **Tests added**: `test_g6_ones.py` (planner), `test_g6_ones_precision_baseline.py`, `_op_bench.py` (Tracy device-ns bench; not collected by default).

## Refinement 1 — Numerical formats: float32 + uint32
- Date: 2026-12-05
- What was done: Added `ttnn.float32` and `ttnn.uint32` to `SUPPORTED["dtype"]`. No kernel or descriptor change was needed. The dtype reaches the writer only as the CT `one_word` (host `ONE_WORD` table) and the buffer's page size, and the `cb_ones_source` format already follows `out.dtype`. There is no compute kernel, so `compute_kernel_config` and intermediate-CB formats do not apply. No EXCLUSIONS. Reused: the existing writer, descriptor and ONE_WORD table. Added: two SUPPORTED entries.
- Accuracy achieved: bit-exact (PCC=1.0, relative RMS=0) on c1/c2 bf16 TILE and c3 (1,1,1,5120) fp32 TILE (`test_g6_ones_precision_baseline.py`).
- Golden test progress: 17/20 passing (14 prior + the 3 c3 fp32 cells: cartesian, loose0, loose6). The remaining 3 are c4 uint32 ROW_MAJOR, still xfail on the layout axis until Refinement 2.
- Issues encountered: None.
- Tests added: none. The existing precision baseline now runs c3 instead of skipping it.

## Refinement 2 — ROW_MAJOR layout
- Date: 2026-12-05
- What was done: Added `ttnn.ROW_MAJOR_LAYOUT` to `SUPPORTED["layout"]`. The op is pure data movement, so RM is native (§3.3 of /memory-layouts): a page is one row of the last dim, and the same writer writes it from the ones source. No tilize or host transform. One correctness fix for RM rows shorter than their bank slot: the writer's `TensorAccessor` now uses the aligned slot stride (`source_bytes`, derived from `out.buffer_aligned_page_size()`) instead of the logical page size. The NoC write length stays the logical `page_size_bytes`, so nothing is written past a row's end. In TILE the two sizes are equal, so the TILE path is unchanged. Reused: the writer kernel, descriptor, work split and CB. Added: one SUPPORTED entry, the stride fix, and a layout-matrix test.
- Accuracy achieved: bit-exact (0 wrong elements; PCC=1.0, relative RMS=0) on c4 (1,1,1024) uint32 RM and on the layout matrix: 10 shapes including non-aligned (17×47, 48×48, 96×80) × {bf16, fp32, uint32} × {TILE, RM}.
- Golden test progress: 20/20 passing.
- Issues encountered: None. c4 is one page and runs on one core, as the design intends.
- Tests added: `tests/ttnn/unit_tests/operations/g6_ones/test_g6_ones_layout_matrix.py` (60 cases).

## Refinement 3 — Speed up the perf-flagged c3 profile (cheap knobs)
- Date: 2026-12-05
- What was done: The ablation classified c3 as fill + write serialized (old kernel, c3: full 4990 ns; writes stubbed 1500; fill stubbed 2560; both stubbed 280). The 4 KB per-core RISC fill sat on the critical path ahead of every write. Levers:
  - **Unrolled fill** (won, on). A local 8-way unrolled volatile store loop replaces `fill_l1_range<4>`. The helper does one store per iteration with no unrolling; the substitution is justified at the kernel head. c3 4990 → ~3700 ns.
  - **`WRITE_CHUNK_BYTES` = 1024** (won, on, path-gated). Only 1 KB of ones is filled, and each page goes out as ⌈page/1 KB⌉ NoC writes from it. c3 → ~3000 ns. It is gated by `WRITE_CHUNK_MAX_CORE_PAGES` = 4, so c2 (14 pages per core, where it measured 1–3 % slower) keeps whole-page writes. Every page is still written exactly once.
  - **`POSTED_WRITES`** (new CT knob, parked False). Measured 2863 vs ~3000, which is noise, and the completion point weakens from acked to departed.
  - **`BANK_STAGGER`** (new CT knob plus `core_idx` RT arg, parked False). 2952, noise.
  - **`MIN_PAGES_PER_CORE`** ∈ {2, 4, 8} (existing knob, kept at 1). Worse or noise.
  - **`ROW_WISE`** = False (existing knob, kept True). Noise.
  - **Pipelined fill** (tried, removed). Writing each chunk while the next one fills reached ~3100. It was superseded by the simpler small-source lever.
  - Reused: the writer kernel, descriptor, work split and CB. Added: three knobs (chunk + gate, posted, stagger), the core_idx RT arg, the unrolled fill, and `G6_KNOBS` env overrides in `_op_bench.py`.
- Perf: c3 ~4990 → ~3000 ns (1.66×). Stock `ttnn.ones` on c3 is ~3900 ns. c2 is unchanged within noise (~11.1k). The remaining bottleneck is the write traffic itself: the fill-stubbed floor is ~2560 ns. Next: R4 (longer bank-run transfers, writes split over both RISCs).
- Accuracy achieved: bit-exact (PCC=1.0, relative RMS=0) on c1–c4 and the 60-case layout matrix.
- Golden test progress: 20/20 passing.
- Issues encountered: profiler-run noise is about ±5 % on c3, so each variant was repeated 2–4×. The Tracy capture tool exits with code 3, but the device-kernel summary line is still emitted.
- Tests added: none (existing unit suite: 88 passing). `_op_bench.py` gained `G6_KNOBS` knob overrides.

## Refinement 4 — Speed up c3 further: fewer, larger write transactions
- Date: 2026-12-05
- What was done: Both named levers were built as knobs in the single writer source and measured on device (fresh run per variant; c3 = (1,1,1,5120) fp32 TILE, c2 = (1,512,3072) bf16 TILE).
  - **Second writer on NCRISC/NoC0** (`NUM_WRITERS` = 2, won, on). The same kernel runs a second time as a `ReaderConfigDescriptor` instance with CT `writer_id` = 1. A core's work is core_pages × units_per_page write units, and writer w takes the contiguous unit range [w·U/2, (w+1)·U/2). Each writer fills its own region of `cb_ones_source`, so each region keeps a single producer and consumer. c3 3010 → 2490; c2 11.1k → 9.4k.
  - **`WRITE_CHUNK_BYTES` re-tuned 1024 → 512** (existing knob). On top of the second writer, c3 2490 → ~2360. 256 measured 2530. The gate stays at `WRITE_CHUNK_MAX_CORE_PAGES` = 4; chunking c2 as well measured the same, 9529.
  - **R-bankrun** (`BANK_MAJOR` + `SOURCE_PAGES`, built, parked off). The kernel enumerates pages bank by bank (`bank_major_page`, using `NUM_DRAM_BANKS`) and coalesces any walk-consecutive pages that are bank-contiguous (next page = page + NUM_DRAM_BANKS, page == slot) into one write of up to the source size. It measured slower in every setting: c3 chunked 3029; 2-page 8 KB runs on 80 cores 4530; 4-page 16 KB runs on 40 cores 6733; c2 14.1k. Bank-major ranges load 1–2 banks at a time, and a multi-page source fill costs more than the transactions it saves. It was checked bit-exact under several knob combinations by probe.
  - **`POSTED_WRITES`** on the new defaults: 2038 ns. It stays parked because the completion point weakens to departed (BB-03).
  - **`BANK_STAGGER`**: 2453. **`MIN_PAGES_PER_CORE`** = 2: 2778. Both are worse; the defaults are unchanged.
  - Reused: the writer kernel, descriptor, work split, chunk/posted/stagger knobs and the CB. Added: the `NUM_WRITERS` and `BANK_MAJOR` knobs, a unit-range walk with bank-contiguous coalescing, and per-writer source regions.
- Perf: c3 ~3010 → ~2360 ns (1.28×; stock `ttnn.ones` ~3900). c2 ~11.1k → ~9.4k ns (1.18×).
- Accuracy achieved: bit-exact (PCC=1.0, relative RMS=0) on c1–c4 and the 60-case layout matrix (88 unit tests). The probe also checked bit-exact output under the parked knob combinations.
- Golden test progress: 20/20 passing.
- Issues encountered: the Tracy profiler run occasionally emits no CSV, so the measurement script retries.
- Tests added: none. The existing unit suite covers the new default path, including 1-page cores where writer 0 gets no units, and RM pages shorter than the unit.
