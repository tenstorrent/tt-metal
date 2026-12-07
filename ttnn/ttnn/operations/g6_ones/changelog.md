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

## Perf 1 — host cost per call (common runtime args), measured breakdown, 3-idea tournament
- Date: 2026-12-05. Chip 3, Blackhole p150b, 110 worker cores. Base: commit 59bc498. Device ns = median of launches 2..12 of `DEVICE KERNEL DURATION [ns]` (Tracy, `--no-py-zones`). Host µs = `generated/meta/g6_ones/bench/host_breakdown.py` (no profiler; stock and op in the same process) unless marked "bench" (BENCH_HOST=1 under Tracy). Measured cells: c3 (160 tiles, PERF FOCUS) and c2 (1536 tiles). c1 and c4 are 4 tiles and 1 page; they are covered by the golden suite and listed only as a no-regression guard.
- Instrumentation (permanent): `DeviceZoneScopedN` zones `writer_fill`, `writer_write` and `writer_barrier` in `g6_ones_writer.cpp`. `perf_instrumentation.hpp` does not exist in this tree. The zones run 3 times per RISC per launch, far from the 125-zone cap. The zones add about 40–90 ns of profiler cost, so the zoned baselines below are higher than the operator's unzoned numbers.

### Measured breakdown (before)
- Device, cumulative ablation (writes stubbed / fill stubbed / both stubbed, profiler on):
  - c3: full 2506, no writes 601, no fill 2373, both 465 ns.
  - c2: full 9679, no writes 954, no fill 9254, both 464 ns.
  - Writes dominate: c3 ≈ 1.9 µs against a DRAM bound of 1.29 µs; c2 ≈ 8.8 µs against 6.20 µs. Fill is 130–450 ns. Launch overhead is fixed at about 465 ns.
  - Zones on c3: fill 177 ns per RISC; write zone mean 1.29 µs, max 2.15 µs. Per-core span balance is 1.29 on c3 (50 cores write 2 pages, 60 write 1) and 1.42 on c2, where every core writes the same number of pages, so the c2 imbalance comes from NoC/DRAM contention.
- Host per call, my measurement (the operator's figures confirmed):
  - c3: 169.4 µs vs stock 74.1. Split: validate 2.4, allocate 6.5, `get_program_descriptor` cache hit 75.5, `generic_op` 65.2.
  - c2: 177.8 µs vs stock 75.2. Split: descriptor hit 84.2, `generic_op` 69.5.
  - Cause, from reading the source: on a cache hit the Python loop wrote dst_addr into 110 cores × 2 kernels of per-core runtime args. `generic_op` has no buffer bindings for raw uint32 args, so on a hit it takes the slow path `apply_descriptor_runtime_args`, which copies every per-core vector.
- Ranked by headroom:
  1. Host per-core runtime-arg patching (~140 µs of ~170).
  2. Device writes (c3 1.47× the DRAM bound).
  3. Host fixed cost (~20 µs).
  4. Fill.

### Portfolio and verdicts
- **host_common_args** (operator candidate B): **WIN, graduated.**
  - dst_addr becomes the only runtime arg, one *common* runtime arg per kernel. There are no per-core runtime args. Each core derives start_page, core_pages and block size from `get_relative_logical_x/y()` plus compile-time split constants (grid_x, n_g1, pages_g1, pages_g2, max_block_pages). These depend only on page count and grid, which are already in the cache key, so no extra kernel compiles.
  - A host-only test checks that the in-kernel formula matches `split_work_to_cores` for 6 grids and page counts 1–599, 1536, 4096, 12345 and 65536.
  - Host (subagent): c3 169→28 µs, c2 173→28 µs.
  - A half-measure was also measured: keep the per-core vectors and move only dst_addr to common args. It gave 89 µs because `generic_op` still copies all 220 vectors. Not graduated.
  - Device: c3 2491→2439, c2 9670→9592 (flat).
- **host_fixed_trim** (operator candidate A): **WIN, partly graduated.**
  - Graduated:
    - (1) validate() resolves the device classes once and recognises `ttnn.DRAM_MEMORY_CONFIG` by identity: 2.85→1.09 µs on c3.
    - (2) Allocate from a cached `ttnn.TensorSpec`: 6.7→6.2.
    - (3) A per-call cache keyed on (device, shape, dtype, layout, grid, knobs) holds the spec and descriptor entry, so a repeat call skips the descriptor-key nanobind queries: about 4.1→1.2 µs on c1. The grid is still re-read on every call, so a reused `id(device)` cannot replay a stale core set.
  - Measured, not graduated:
    - (4) Calling the bound `.function` of `allocate_tensor_on_device` and `generic_op` directly saves about 2–3 µs, but it bypasses ttnn's FastOperation wrappers (logging, comparison mode, graph capture).
    - (5) `custom_program_hash`: 64.3→63.3 µs, inside noise, and it adds aliasing risk.
- **dev_unit_balance** (device; balance 512 B write units across cores instead of pages): **REGRESSION, not graduated.**
  - c3: 2502→2985 ns (+19%). c2: 9753→9865 ns (flat).
  - Controls with identical per-core page counts but different placement of the 2-page cores measured 2482–3139 ns. So c3 depends on where the traffic comes from on the grid (a row gradient on the NoC0 writer), not on how much the busiest core writes. The current split, with the heavy cores in the top rows, was the best arrangement measured.
  - Its only win is c4 (770→637 ns, 1 page on 8 cores). That cell is too small to target this round, so the win is recorded but not taken.
  - Domain: correct everywhere tested; measured regression wherever pages ≥ cores with uneven page counts.
- operator candidate B: graduated - common runtime arg dst_addr, in-kernel split, no per-core runtime args - c3 device 2506 → 2433 ns, host 169.4 → 26.0 µs (plain) / 30.4 (bench); c2 device 9679 → 9784 ns (noise), host 177.8 → 25.2 µs.
- operator candidate A: graduated (validate fast path, cached TensorSpec, per-call descriptor-entry cache; the wrapper bypass and custom_program_hash were not graduated) - included in the totals above; validate 2.4 → 2.0–2.2 µs, descriptor hit 75.5 → 2.9 µs on c3.

### Graduation and domain
- One path everywhere: per-core runtime-arg vectors, `_block_plan` and the per-hit patch loop are deleted. No carve-outs.
- The only limit is structural. The in-kernel derivation assumes `ROW_WISE=True` and a split from core (0,0), which is the op's only configuration. The descriptor asserts this at build time, so a different setting fails loudly rather than giving wrong output.

### Whole-op after (device ns zoned, before → after; host µs plain, op vs stock)
| case | device ns | host µs per call (op / stock) | programs per call |
|---|---|---|---|
| c3 (focus) | 2506 → 2433 | 169.4 → 26.0 / 75.8 | 1 |
| c2 | 9679 → 9784 (noise) | 177.8 → 25.2 / 73.5 | 1 |
| c1 (guard) | 719 → 682 | 34.2 → 25.9 / 25.1 | 1 |
| c4 (guard) | 769 → 727 | 31.1 → 26.4 / 15.9 | 1 |

- Goal check: on c2 and c3 the op is now faster than stock ttnn.ones on device (stock, unzoned, from the operator's figures: 17.0 / 4.05 µs) and about 2.9× faster on host.
- c1 is at stock's host time within noise. c4 stays about 10 µs above stock on host because stock launches no program there, while this op must launch exactly one (BB-01). c1 and c4 are 4 tiles and 1 page, below the measured-cell threshold.

### Guard-set no-regression
- Golden suite 20/20, including LOOSE_CASES[8] (one program, no rebuild) and LOOSE_CASES[10] (cache order).
- Unit suite 88/88, including the 60-case layout matrix: bf16, fp32 and uint32 × TILE and ROW_MAJOR, with non-aligned and short RM pages. Output is bit-exact.
- One kernel path × 2 layouts × DRAM interleaved; every representative (c1 to c4) is at or below its zoned baseline on device.

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| dataflow_kernel_lib::fill_l1_range<4> | capability | one volatile store per loop iteration with no unrolling; on c3 the fill is on the critical path ahead of every write (carried over from Refinement 3, unchanged this round) | ~0.2–0.4 µs slower per 4 KB (R3 measurement) | unrolled 8-way loop | g6_ones_writer.cpp:37 (fill_words_unrolled8), called at :124 |
| no helper covers this (DRAM page writer from a constant L1 source) | capability | no kernel_lib dataflow helper writes pages to DRAM from a fixed source region; raw `noc_async_write` + `TensorAccessor` (unchanged this round) | n/a | n/a | g6_ones_writer.cpp (store loop) |

No new bypass was added in Perf 1.


## Refinement 5 — g6_ones answers every ttnn.ones call itself
- Date: 2026-12-07
- What was done:
  - **Signature and defaults** match `ttnn.ones(shape, dtype=None, layout=None, device=None, memory_config=None)`.
    - It takes positional and keyword forms.
    - The shape may be a list, tuple, `ttnn.Shape` or `torch.Size` of ints (bool accepted), at any rank 0–6, and zero volume is accepted.
    - `dtype` defaults to bfloat16. `layout` defaults to ROW_MAJOR, or TILE for bfloat8_b/bfloat4_b. `memory_config` defaults to DRAM interleaved.
    - `queue_id` is honoured as in FastOperation.
    - Errors match stock's kind: TypeError where the binding cannot convert an argument (int shape, float or negative dim, torch dtype, a sixth positional, unknown kwargs, and `out`/`output_tensor`/`optional_tensor`, which stock also rejects). RuntimeError comes from the same TensorSpec checks (bfp in ROW_MAJOR, a sharded config without a shard spec).
  - **No device**: the op returns the host tensor stock returns (`from_torch` of torch ones; host-only, as the Goal allows).
  - **Zero volume**: the op allocates and launches no program.
  - **Dtypes**: all 9 dtypes ttnn.ones takes are in SUPPORTED (bf16, fp32, bfp8_b, bfp4_b, uint8, uint16, uint32, int32, int8).
    - The new patterns are stored words: uint16 0x00010001, (u)int8 0x01010101, and int32 1.
    - Block-float tiles store a 64 B exponent head (0x7F) followed by mantissas (bfp8 0x40, bfp4 0x44). The kernel fills a head + body per slot.
  - **Memory configs** add L1 interleaved, height/width/block/ND sharded in L1, and sharded/ND sharded in DRAM.
    - The one writer kernel gained an `addr_mode`. Mode 0 is the interleaved TensorAccessor path, now for DRAM or L1; it splits the aligned page stride from the source slot. Mode 1 is DRAM sharded: per-bank regions with the bank ids from the shard grid, split across the grid. Mode 2 is L1 sharded: each shard core fills its own resident region with local writes, with no accessor and no work split.
    - Region writes coalesce up to `REGION_SOURCE_BYTES` (8 KB, a knob in `knob_key`).
  - **Graph capture / python-io** records a call under `ttnn.ones` (`TRACE_NAME`), so ttnn's graph-report tests read the same with the op switched in.
  - Reused: the writer kernel, work split, chunk gate, descriptor cache and call cache. Added: address modes, head pattern, merge predicate per mode, host path and normalization.
- Accuracy achieved: exact (bit-identical to `ttnn.ones` readback) on every case of `test_g6_ones_ttnn_calls.py`.
- Golden test progress: 20/20 (test_golden 16/16, test_regression 4/4)
- Issues encountered: the first build divided by zero at compile time in the merge predicate when `region_pages == 0` (L1-interleaved path); the predicate is now `if constexpr`-gated per mode.
- Tests added: `test_g6_ones_ttnn_calls.py`, 128 cases. It replays the refusal-file forms and the ttnn test calls they come from, plus the call styles; the grid of 9 dtypes × 2 layouts × DRAM/L1 × 2 shapes; ranks 0–6 and zero volume; 13 sharded configs; and 12 rejected calls, each compared against `ttnn.ones`. In `test_g6_ones.py`, the rejection tests were updated to the ttnn.ones contract: rank 2/5, zero volume and L1 are now accepted, a host result comes back without a device, and the error kinds follow stock. A/B bench: `_ab_stock_bench.py` + `perf_experiments/r5_stock_ab/parse_ab.py`.
- ttnn's own tests with the op switched in through a shim that counts refusals: `test_creation.py::test_ones`, `test_manual_seed.py`, `test_math.py` and `test_graph_report.py` give 267 passed and 0 refusals across 19 calls.
- A/B vs stock (device kernel ns, median of 11, same session; op / stock):

| case | op | stock | stock programs/call |
|---|---|---|---|
| c1 bf16 TILE DRAM 4 tiles | 690 | — | 0 |
| c2 bf16 TILE DRAM 1536 tiles | 9635 | 17134 | 1 (Unary) |
| c3 fp32 TILE DRAM h1 160 tiles | 2461 | 4030 | 1 (Unary) |
| c4 u32 RM DRAM 1 page | 725 | — | 0 |
| bf16 TILE L1 1536 tiles | 3197 | 5708 | 1 (Unary) |
| bfp8 TILE DRAM 1536 tiles | 5443 | — | 0 |
| bfp4 TILE L1 1536 tiles | 1319 | — | 0 |
| bf16 RM DRAM 1024² | 7264 | — | 0 |
| u8 RM L1 1024² | 1549 | — | 0 |
| int32 TILE DRAM 1024² | 14295 | — | 0 |
| bf16 TILE L1 height-sharded 64 cores | 2420 | — | 0 |
| bf16 TILE DRAM width-sharded 8 banks | 11628 | — | 0 |

  Stock launches a program only for bf16/fp32 TILE, and there the op takes 0.56–0.61× stock's time. No case ties or loses. The prior cases c1–c4 are unchanged against Perf 1 (682 / 9784 / 2433 / 727 ns), within noise.
- Finding (headroom, not a follow-up): the DRAM-sharded fill runs at about 180 GB/s against about 330 GB/s interleaved. Neighbouring cores walk the same bank, and a bank-interleaved region walk would spread them. Stock launches no program there.
