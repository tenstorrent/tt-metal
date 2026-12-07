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

## Refinement 2 — g6_chunk answers every ttnn.chunk call itself
- Date: 2026-12-07
- What was done:
  - **Black-box contract of `ttnn.chunk`** (binding `(input_tensor, chunks: int, dim: int)`, no output-tensor arguments), probed and reproduced:
    - pieces as torch.chunk; `N_d == 0` → `[]`; other zero-volume shapes → empty pieces, no program; `P == 1` → `[x]`;
    - `dim == -(rank+1)` → views of x itself (count = chunks of the last dim); `dim < -(rank+1)` or `dim >= rank` → RuntimeError; `chunks == 0` → RuntimeError; negative / non-int `chunks`, non-int `dim` → TypeError; host tensor → RuntimeError;
    - TILE cut inside a tile: bfloat8_b pieces whose start is not tile-aligned come back **bfloat16**; rank-1 bfloat8_b TILE → every piece bfloat16; bfloat4_b / uint8 cut inside a tile (and every rank-1 bfloat4_b / uint8 TILE) → RuntimeError; sharded TILE cut inside a tile → RuntimeError;
    - sharded x → pieces sharded on the same grid / strategy / orientation with the shard re-derived per piece (`ceil(extent / cores along the sharded axis)`, tile-rounded for TILE).
  - **SUPPORTED** widened to every dtype (bf16, fp32, bfp8, bfp4, int32, uint32, uint16, uint8), TILE + ROW_MAJOR, DRAM/L1 interleaved and L1/DRAM height/width/block sharded, all three alignments, any rank ≥ 1. `validate()` reproduces the stock error kinds (`ChunkArgumentTypeError(TypeError, ValueError)`, `ChunkRuntimeError(RuntimeError, ValueError)`).
  - **Reused**: the Phase-0 page-permutation reader/writer, generalized as regime `page_route` (any rank; TILE / ROW_MAJOR page grid incl. width-sharded row segments; aligned page size as a CT arg instead of the CB tile size; a separate last-piece TensorAccessor CT set for sharded pieces).
  - **Added**: regime `row_split` (ROW_MAJOR cut on the last dim: same reader, new `g6_chunk_writer_rows.cpp` writes each row's segments, gathering misaligned ones through a scratch ring with word funnel-shift copies) and regime `tile_shift` (TILE cut inside a tile: `g6_chunk_reader_shift.cpp` stages the 1–2 source tiles per output tile, `g6_chunk_writer_shift.cpp` merges them into the shifted tile with word copies; bfloat8_b pairs converted to bfloat16 by a `copy` helper compute kernel). Still one program per call; no native ttnn op, no host upload.
  - **Perf levers** (measured, kept): L1-sharded x runs on its own shard cores (0.37× → 1.65× vs stock); unrolled word / funnel-shift L1 copies (tile_shift W 0.93× → 2.14×, bfp8 0.80× → 1.74×, row gather 0.60× → 1.65×); page_route block clamp `min(BLOCK_TILES, ceil(core_pages_max / CB_DEPTH_BLOCKS))` so short per-core ranges still pipeline (L1 fp32 0.94× → 1.18×; c1/c2 unchanged, block stays 16).
- **A/B vs stock** (device kernel time, median of 11 calls per side in the same session; stock = sum of its ops per call; `test_g6_chunk_ab_bench.py` + `ab_summary.py`):

  | Case | Stock ops/call | Stock µs | g6 µs | Speedup |
  |---|---|---|---|---|
  | c1 (1,1,512,18432) c2 d-1 | 2 | 101.1 | 86.3 | 1.17× |
  | c3 (1,1,32,2560) | 2 | 2.37 | 1.41 | 1.68× |
  | TILE rank-5 batch cut | 3 | 34.4 | 30.2 | 1.14× |
  | TILE fp32 L1 H cut ×4 | 4 | 9.84 | 8.33 | 1.18× |
  | RM batch cut (8,512,1024) | 2 | 41.0 | 39.3 | 1.04× (tie band) |
  | TILE L1 height-sharded W cut | 2 | 5.59 | 3.38 | 1.65× |
  | tile_shift W (1,1,512,18432) c5 | 13 | 1086 | 508 | 2.14× |
  | tile_shift H (1,1,1000,4096) c3 | 7 | 294 | 138 | 2.13× |
  | tile_shift bfp8 W (1,1,512,4096) c3 | 7 | 152.6 | 87.7 | 1.74× |
  | tile_shift fp32 (64,100) c3 | 7 | 32.2 | 13.7 | 2.36× |
  | row_split aligned (1,1,512,18432) c2 | 2 | 124.0 | 117.5 | 1.06× (tie band) |
  | row_split gather (1,1,512,18432) c5 | 5 | 337.6 | 204.2 | 1.65× |
  | row_split fp32 L1 tiny (test_chunk form) | 4 | 3.79 | 0.80 | 4.75× |
  | rank-1 fp32 L1 (50,) c7 | 7 | 3.72 | 0.72 | 5.14× |

  No case is slower than stock. Ties (inside ~6%): RM batch cut, row_split aligned — both are DRAM-bound page/row copies where stock is also a near-bandwidth copy.
- **Accuracy achieved**: bit-exact against `ttnn.chunk` (PCC = 1.0, relative RMS = 0) on every case of `test_g6_chunk_ttnn_calls.py` (275 cases: dtypes × layouts × cuts, ranks 1–6, DRAM/L1, height/width/block sharded incl. DRAM width-sharded and COL_MAJOR, zero volume, odd arguments, host tensor) and on c1/c2/c3.
- **Golden test progress**: 11/11 passing (`EVAL_CAPTURE_L1=0`). Unit dir: test_g6_chunk.py 14, ttnn_calls 275, precision baseline, perf bench/sweep, A/B bench — all green.
- **ttnn's own tests with the op switched in** (`-p tests.ttnn.unit_tests.operations.g6_chunk.g6_chunk_shim`, no fallback): base_functionality/test_chunk.py (20) + eltwise/test_ternary.py::test_ternary_addcmul_cache_hit_refreshes_operand_addresses — 21 passed, 42 calls answered, 0 refused.
- **Issues encountered**:
  - Two Phase-0 unit tests encoded refusals this refinement must lift; updated: `dim_minus5` (stock answers `dim = -(rank+1)` with views → new `test_g6_chunk_dim_minus_rank_minus1`; the error case is now `dim = -6`) and `test_g6_chunk_refuses_non_aligned` → `test_g6_chunk_non_aligned` (bit-exact answer).
  - `get_tile_size(cb)` returns the format's tile size, not a ROW_MAJOR page size → page sizes now travel as CT args.
  - The profiler drops device data when one `--profile` run holds too many ops; the A/B bench is run a few cases at a time.
  - **Remaining gaps vs "every call"** (follow-up Refinement 2b): `P > MAX_PIECES = 256` pieces (piece addresses are writer common RT args; stock answers), a ROW_MAJOR row whose double-buffered staging exceeds the L1 budget (≈ 650 KB rows), and an nd-sharded memory config with no 2D shard spec. All three raise RuntimeError today.
  - `dim` keeps its Phase-0 default `0` (stock requires `dim`; frozen public API, a superset).
- **Tests added**: `test_g6_chunk_ttnn_calls.py` (A/B correctness vs `ttnn.chunk`), `test_g6_chunk_ab_bench.py` + `ab_summary.py` (device-time A/B), `g6_chunk_shim.py` (pytest plugin switching `ttnn.chunk` to g6_chunk and counting refusals).

## Refinement 2b — chunk calls with more than 256 pieces, oversized rows, nd-only sharding
- Date: 2026-12-07
- What was done:
  - **P > 256 pieces.** The 256 cap came from `max_runtime_args = 341` (kernel_types.hpp), which is only the old portable floor. `kernel.cpp` enforces `max_runtime_args_tensix = 4096` words of unique + common RT args per Tensix kernel. A black-box P = 4000 call ran bit-exactly with common args.
    - `MAX_PIECES = RT_ARG_BUDGET - RT_ARG_RESERVE = 4080` common-arg addresses.
    - Above that, the writer is **windowed** (`kernels/g6_chunk_piece_addr.hpp`). Work walks pieces piece-major, so a core's range touches a contiguous piece range `[k0, k1]`, and only those addresses travel as per-core args. The host patches them per call (`CachedProgram.windows`) and checks every window against the budget.
    - Windowed paths:
      - tile_shift: already piece-major; got a `windowed` CT flag.
      - Tile-aligned TILE cut: runs on the tile_shift kernels as all-direct copies (`route_shift_geometry`, `S = 32·T`).
      - ROW_MAJOR: the new seg regime.
    - There is no P cap left.
  - **ROW_MAJOR rows above the L1 staging budget.** New regime `seg`: `g6_chunk_reader_seg.cpp`, `g6_chunk_writer_seg.cpp` and `g6_chunk_seg_cursor.hpp`.
    - A unit is a chunk of ≤ `SEG_CHUNK_BYTES = 32 KiB` of one piece row, walked piece-major. It covers both a last-dim cut and a batch-dim cut.
    - The reader reads each unit's source run from its aligned-down start: 64 B for DRAM, 16 B for an L1 x so it never reads past a page.
    - The writer realigns a misaligned run in place inside its own slot (forward funnel shift), then writes it to a 64 B-aligned piece offset.
    - One CB of `2 × block_units` slots, ≤ 131 KiB for any row length.
    - Path-gated (`_rows_oversized`): used only where whole-row staging would exceed the L1 budget, and for ROW_MAJOR calls above `MAX_PIECES`. Interleaved only.
  - **ND-only sharded memory configs** (`l1_nd_sharded`, `dram_nd_sharded` added to SUPPORTED).
    - Black-box rule of `ttnn.chunk`: same grid, orientation and distribution; the ND shard is re-derived per dim from the piece's own shape, `ceil(piece_i / ceil(x_i / x_shard_i))`, with the tile axes rounded up to 32 for TILE (`_piece_nd_memory_config`). An ND-created x that has a 2D shard spec keeps the 2D rule, as stock does.
    - A ROW_MAJOR batch cut whose pieces page their rows differently from x (piece shard width ≠ x's) runs the row writer's new **route mode** (`cut_last = 0`: each staged row is one whole-row segment of one piece).
    - Pages are addressed through TensorAccessor as before.
  - Reused: page_route / row_split / tile_shift kernels, the row writer's gather / segment writer (route mode), and the tile_shift kernels for windowed tile-aligned cuts. Added: the seg reader/writer/cursor, the `piece_addr` header, and the windowed-args host patching.
- **A/B vs stock** (device kernel time; `test_g6_chunk_ab_bench.py`, new cases; stock = sum of its ops per call):

  | Case | Stock ops/call | Stock µs | g6 µs | Speedup |
  |---|---|---|---|---|
  | seg rows split (2, 400000) c2 d-1 | 2 | 34.7 | 27.5 | 1.26× |
  | seg rows batch (4, 400000) c2 d0 | 2 | 76.7 | 43.2 | 1.78× |
  | seg misaligned (2, 400001) c3 d-1 | 3 | 362.0 | 52.3 | 6.92× |
  | TILE (32, 9600) c300 d-1 | 300 | 242.5 | 11.5 | 21× |
  | tile_shift (32, 4800) c300 d-1 | ≈550 | ≈1199 | ≈16.5 | ≈70× |
  | RM batch (300, 2048) c300 d0 | 300 | 301.0 | 24.4 | 12.3× |
  | RM row split (64, 600) c300 d-1 | 300 | 359.7 | 30.4 | 11.8× |

  - The P = 300 cases are 1 call per side, because the profiler drops data past a few thousand ops per run. For the two TILE cases the CSV lost its host columns, so they were split by row position. The tile_shift row is approximate, which is why it carries ≈.
  - The 15 Refinement 2 A/B cases run unchanged code (for P ≤ 4080 and stageable rows, every kernel compiles to the same paths), so they were not re-measured.
- **Accuracy achieved**: bit-exact (PCC = 1.0, relative RMS = 0) against `ttnn.chunk` on every new case. That covers ND-sharded L1/DRAM TILE/RM (30), P = 300–4100 (10), windowed writer forced at a small budget across every regime, DRAM/L1, bf16/fp32/bfp8/uint8 (20), and oversized rows bf16/fp32/uint8 with misaligned and odd-byte starts (6).
- **Golden test progress**: 11/11 passing (`EVAL_CAPTURE_L1=0`). Unit: `test_g6_chunk_ttnn_calls.py` 341 and `test_g6_chunk.py` 14, all green.
- **Issues encountered**:
  - On DRAM, an ND-sharded RM piece page (96 B) has the same *aligned* size as x's (128 B), so a gate on aligned page size alone sent it through page_route and copied whole x pages. The gate now compares logical and aligned page sizes.
  - Route-mode tile_shift has no shifted piece, so the shifted accessor CT set falls back to the direct one.
  - Not covered: ROW_MAJOR oversized rows or P > 4080 on a *sharded* x. These raise RuntimeError; seg is interleaved-only. No such call appears in ttnn's tests or the grid.
- **Tests added**: `test_g6_chunk_ttnn_calls.py` gains `test_nd_sharded` (30), `test_many_pieces` (10), `test_windowed_writer` (20; `MAX_PIECES` forced to 3) and `test_oversized_rows` (6). `test_g6_chunk_ab_bench.py` gains 7 cases (per-case call counts; `ab_summary.py` parses them).
