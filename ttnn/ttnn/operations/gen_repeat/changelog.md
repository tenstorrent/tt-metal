# Changelog: gen_repeat

## Phase 0 — Core Implementation
- **Date**: 2026-11-26
- **What was done**: Initial implementation via the incremental pipeline (planner → implementer → verifier).
  - Regime 1, `column_split_row_broadcast`: one data-movement kernel per core.
  - Each kernel loads the row-0 faces of its x tiles into the out-tile slots, replicates row 0 in
    place by NoC loopback, and writes each out page once.
  - Out tile columns are split over `min(Wt, grid)` cores.
- **SUPPORTED at Phase 0**: dtype=[bfloat16], layout=[TILE], alignment=[h_non_aligned]. Contract: x `(1,1,1,W)`, `W % 32 == 0`, reps `[1,1,R,1]`, `1 <= R < 32`, DRAM interleaved.
- **Accuracy achieved**: bit-exact. PCC=1.0, max_abs_err=0.0, mean_abs_err=0.0, rel_rms=0.0, max ULP=0, got/true ratio exactly 1.0. Measured on 4 shapes (W/R = 256/16, 64/17, 96/31, 9600/5) via `test_gen_repeat_precision_baseline.py`.
- **Golden suite at Phase 0**: 5 / 6 registry cells passing (`verifier_report.json`), plus 3 / 3 regression cases.
  - The one `supported_fail`, `poisoned_padding_nan`, is a golden-harness precondition failure:
    `ttnn.fill_implicit_tile_padding(x, nan)` lands +inf (`0x7F80`), and the case fails before the
    op runs.
  - The op is bit-exact with NaN-payload padding in the acceptance test.
- **Device time (incidental, golden rows)**: p1 ~1.76 µs on 8 cores, one program, 2048 B L1 per core.
- **Issues encountered**:
  - Verifier fixes:
    - The kernel's face-row stride now reuses CT `row0_faces_bytes` instead of re-deriving it (DRY).
    - The final write barrier is zoned (BB-21).
    - The host L1 NoC alignment comes from `ttnn.get_l1_alignment()`.
    - The acceptance NaN-padding cases are poisoned through a same-buffer `(1,1,32,W)` view instead
      of `fill_implicit_tile_padding`.
    - The ledger's page-size source is corrected.
  - Host environment: `/opt/openmpi-v5.0.7-ulfm` (the `libtt_metal.so` RUNPATH) is missing, so
    `import ttnn` fails on `MPIX_Comm_shrink`. Device runs used an uncommitted LD_PRELOAD stub
    (`generated/mpix_stub/`).
  - The refinement queue is empty. TARGET == SUPPORTED, and the only perf-flagged case (8 tiles)
    is below the perf-rules 32-tile floor.
- **Tests added**: `test_gen_repeat.py` (acceptance, 34 cases), `test_gen_repeat_debug.py`, `test_gen_repeat_precision_baseline.py`.

## ttnn call signature and native fallback (2026-12-03)
- **Date**: 2026-12-03
- **What was done**: `gen_repeat` now takes every call form ttnn.repeat takes (same positional and keyword arguments). The generated entry point is kept as `_gen_repeat_strict`; the public `gen_repeat` wraps it.
  - A call the op cannot take (refused before any program is built: dtype, layout, rank, placement or an argument this op does not have) runs ttnn's own `repeat` and returns what ttnn returns, so the op never takes fewer calls than ttnn. `FALLBACK_CALLS` counts them; `NATIVE_FALLBACK = False` gives back the strict contract (a refusal raises). The golden suites and the unit tests of this op set it to False (conftest fixture `_strict_no_native_fallback`).
  - The signature helpers are named `_sig_refuse` / `_sig_same_placement`, so they cannot shadow an op's own `_refuse`.
- **Tests**: golden and unit suites unchanged in what they check (strict contract); ttnn's own unit tests run against the op through a shim: see the group 6 notes.

## Refinement 1 — gen_repeat answers every ttnn.repeat call itself (no native fallback)
- Date: 2026-12-03
- What was done:
  - The public `gen_repeat` is the strict entry point; `NATIVE_FALLBACK`, `FALLBACK_CALLS` and the `ttnn.repeat` call are gone. Call forms: `reps` as list / tuple / `ttnn.Shape` (positional or `repeat_dims=`), shorter reps padded with leading 1s, longer reps adding leading dims, `memory_config=` (interleaved DRAM / L1), `optional_output_tensor=`.
  - Returns as native: a 0 in the out shape allocates the empty out with no program; all-ones reps with x's placement return x itself (same rank) or `ttnn.view` of its buffer (more dims); everything else is one program.
  - SUPPORTED: dtype bfloat16 / float32 / int32 / uint32 / uint16 / bfloat8_b (TILE only), layout TILE / ROW_MAJOR, alignment tile_aligned / h_non_aligned / w_non_aligned; any rank; interleaved DRAM or L1.
  - Regimes (`select_regime`): **column_split_row_broadcast** (reused, Phase 0 kernel; now also outer reps and a W repeat of a tile-aligned row, x col = out col mod Wt); **page_replicate** (new reader + writer: TILE whose repeated dims keep whole tiles, every ROW_MAJOR call; units (x page, repetition) split x-page-major, each x page read once per core, written to every out page that repeats it via odometers; ROW_MAJOR sticks widened in L1 by NoC loopback or RISC copy); **tile_gather** (new: TILE with a repeated H/W that carries tile padding; element gather from <= 3x3 x tiles, bfloat8_b shared-exponent blocks rebuilt (max exponent, mantissas shifted — exact whenever a block's sources share one exponent); few out tiles are split into up to 4 row bands over cores, knob `MAX_GATHER_ROW_PARTS`).
  - Knobs added (single source in the descriptor): `PAGE_BUFFER_DEPTH = 2`, `MAX_PAGE_BLOCK = 8`, `MAX_GATHER_ROW_PARTS = 4`.
  - Golden suite (submodule tt_ops_code_gen): conftest fallback fixture removed; TARGET widened to the docstring dtypes/layouts and all alignments; INPUTS + 5 call forms of ttnn's tests; INVALID bfloat8_b x ROW_MAJOR; helpers grade every dtype bit-exact (bfloat8_b against the quantized upload, inputs with one exponent).
- Accuracy achieved: bit-exact (PCC=1.0, relative RMS=0) on every shape tested: golden 6 INPUTS x 11 dtype/layout cells, `test_gen_repeat_ttnn_calls.py` (every call form of ttnn's tests, compared with ttnn.repeat incl. padded shape, memory config and buffer sharing).
- Golden test progress: 74/74 passing (6 skipped: INVALID bfloat8_b x ROW_MAJOR); previously failing `poisoned_padding_nan` now passes.
- ttnn's own tests with the shim (`-p tests.ttnn.unit_tests.operations.gen_repeat.gen_repeat_shim_plugin`): data_movement/test_repeat.py + sdpa/test_mla_prefill_v_embedding_space.py 169 passed / 294 skipped (ttnn's own skips), 614 ttnn.repeat calls answered by gen_repeat, 0 refused; docs_examples repeat calls 4/4.
- A/B vs stock (device kernel ns, real-time profiler, probe_006): p1 1.74 µs vs 10.9 µs (0.16x, production case, no regression vs Phase 0's 1.76 µs); (1,1,1,9600)x16 5.6 vs 20.9 µs; (1,1,256,384)x[64,1,1,1] TILE 46.9 vs 60.6 µs, ROW_MAJOR 47.1 vs 61.2 µs; MLA (1,1,256,512)x16 15.9 vs 20.3 µs, bfp8 (1,1,1024,512)x16 34.9 vs 41.7 µs; (4,16,3,1)x[4,3,2,1] RM 3.7 vs 14.0 µs; (1,1,30,30)x[1,2,1,2] TILE 7.6 vs 8.7 µs. Ties: (2,3)x[4,3,2,1] int32 RM 1.29 vs 1.32 µs, (1,1,256,384)x[1,1,1,4] RM 4.28 vs 4.36 µs, (1,)x[2048] fp32 RM 16.5 vs 17.7 µs (one RISC widens 2048 4-byte elements). Loses: (1,1,256,30)x[1,1,1,8] TILE gather 21.5 vs 20.1 µs (1.07x; RISC element gather, 64 out tiles on 64 cores — not a production scenario).
- Issues encountered: Tracy is not built here (`--profile` fails), so the A/B uses the real-time profiler callback (probe_006). Out of scope / not supported: sharded input or output (ttnn's nightly `test_universal_input_tm_repeat.py` uses them; ttnn's unit tests do not), bfloat4_b. tile_gather is RISC-bound (~11 cycles per element L1 access); next lever would be NoC-copying 16B-aligned runs, or untilize → widen → tilize in compute.
- Tests added: `test_gen_repeat_ttnn_calls.py` (replays ttnn's call forms vs ttnn.repeat), `test_gen_repeat_perf_ab.py` (A/B harness), `gen_repeat_shim_plugin.py` (the counting shim), `test_gen_repeat.py` beyond-Phase-0 cases; probes 004–006.

## No native ttnn op is called any more (2026-12-04)
- **Date**: 2026-12-04
- **What was done**: the view `ttnn.view` returned for reps of all 1 that adds dimensions is now the metadata view of the binding.
  - Needs the tt-metal change of `outside.patch` (binds the existing `tt::tt_metal::view` as `ttnn._ttnn.tensor.experimental_tensor_view`; the library's setup applies it). On a ttnn build without the binding the op refuses the call with a RuntimeError that names it, it does not call ttnn.
- **Tests**: unit suite unchanged and passing; ttnn's own tests that reach the op pass with the op switched in and the fallback off (the ones that pin ttnn's own program-cache routing aside).

## Refinement 2 — ttnn.repeat on sharded inputs and sharded output memory configs
- Date: 2026-12-09
- What was done:
  - **Placement contract**: x and `memory_config` / `optional_output_tensor` may be interleaved or sharded (height, width, block, ND; L1 and DRAM). `validate()` gate relaxed; SUPPORTED has no placement axis, so it is unchanged.
  - **Out placement matches ttnn.repeat** (rules from black-box probes of the public op on this board; `resolve_output_memory_config`). A spec'd sharded config is used as given. `memory_config=None` on a sharded x keeps x's layout and either rescales x's shard spec (TILE: any layout repeated along W; width-sharded repeated above W; ROW_MAJOR: height-sharded repeated along W; x evenly sharded and tile-aligned) or derives one. A spec-less sharded config gets ttnn's derived spec on the compute grid (TILE rounding; ROW_MAJOR WIDTH widened to an L1-aligned divisor or interleaved when none exists; ROW_MAJOR BLOCK tile-inflated when the direct split is unaligned or uneven; the grid shrinks to the populated shards; x's orientation is kept). An empty out of a sharded placement is interleaved.
  - **optional_output_tensor checks as ttnn's**: shard_spec / nd_shard_spec / allocation mode must match an explicit `memory_config`; the prealloc must not alias the input buffer (RuntimeError).
  - **Kernels**. Reused: every regime addresses sharded buffers through TensorAccessor. Added:
    - (a) ROW_MAJOR rows that span several width-shard pages. The reader stages each page at an aligned pitch, compacts the row, widens, and spreads it to the out page pitch; the writer stores one write per out page.
    - (b) **page_replicate_sharded_out** (`gen_repeat_shard_gather.cpp`, the native sharded-out path). Every out-shard core walks its own shards (`shard_pages`) and NoC-reads the x pages straight into the resident shard. There is no CB and no store. It runs on both data-movement RISCs, half of each shard on each NoC, and caches x page runs.
    - (c) **shard-stationary split**. A height-sharded L1 x on ≤ 8 shards is worked on by its own shard cores, so reads are local and those cores are not a read hotspot.
    - (d) **Live-L1 CB plan for wide ROW_MAJOR rows**. The CB is sized to the L1 free at dispatch, with widen-on-write and then single-slot fallbacks.
  - **Plan selection** (`_get_plan`): gather when the out is L1-sharded and either balanced (`GATHER_BALANCE`) or ≥ `GATHER_MIN_BYTES`; else shard-stationary when eligible; else the spread split.
  - **Knobs**: `SHARD_GATHER`, `GATHER_RISCS = 2`, `GATHER_BALANCE = 4`, `GATHER_MIN_BYTES = 256 KiB`, `SHARD_STATIONARY`, `STATIONARY_MAX_SHARDS = 8`, `STATIONARY_MIN_RM_BYTES = 64 KiB`, `LIVE_L1_CHECK_BYTES = 256 KiB`, `WIDEN_ON_WRITE` (parked off: measured no faster than the L1 widen; it is the pressure fallback). All are in the cache key.
- Accuracy achieved: bit-exact (PCC=1.0, relative RMS=0). `test_gen_repeat_sharded.py` compares with ttnn.repeat on the same input (values, shape, padded shape, memory config, buffer sharing): 53 call forms × bf16/fp32.
- Golden test progress: 74/74 passing (6 skipped, INVALID). Unit dir: 311 passed.
- ttnn's tests with the op swapped in (shim, fallback off, pinned tests of 110f5ad9536): 98 / 118 of the listed failing ids pass. `test_repeat.py`: 146 passed, 1 failed (the docstring test, below).
  - The 20 that still fail cannot pass for any op other than ttnn's native program:
    - 18 assert that ttnn routed the call to its own native program: the program cache must not grow after `repeat_force_native` primed it. These are test_repeat_codegen_demotion ×10, test_repeat_codegen_shard_row_read_hotspot (expect native) ×6, test_repeat_codegen_routing_wide_rm_exceeds_l1, and test_repeat_non_default_tile_routes_to_native[transposed_32x32]. gen_repeat answers each of them bit-exact, but any program it launches grows the cache, and calling native is forbidden.
    - test_repeat_non_default_tile_routes_to_native[shape_16x16] refuses 16x16 tiles. It carries the same cache assertion.
    - test_repeat_docstring_supported_inputs reads `ttnn.repeat.__doc__`. The shim's wrapper carries no `__doc__`, which is a shim artifact outside this checkout.
- A/B against stock (device kernel ns, real-time profiler, median of 11 launches, same session, bf16; stock / gen_repeat):
  - Sharded call forms of ttnn's tests (final plan selection): tile_height_last_dim 1375/1113, tile_width_upper_dim 1219/1182, tile_block_h_dim 1182/1162, tile_height_to_height 1433/907, tile_multi_dim 2419/1137, rm_height_last_dim 1156/951, rm_height_upper_dim 1102/1019, rm_block_last_dim 2178/1175, rm_width_last_dim 2249/1152, rm_block_upper_dim 2120/1114, rm_block_to_block 3198/1202, rm_width_to_width 3337/1571, rm_width_ld56 4177/2061, rm_width_ld24 4150/1850, rm_width_upper_f32 24791/4178, tile_width_to_width_nospec 1375/957, rm_height_to_height_nospec 1679/1490, tile_subtile_height 1185/776, i2s_tile_H 1235/1008, i2s_tile_W 1256/890, i2s_tile_B 1235/910, i2s_rm_B 3181/1420, i2s_rm_W 4302/2689, i2s_rm_B_C 3260/1391, i2s_rm_H 1164/880, i2s_rm_B_tile_fallback 3366/2129, i2s_shrink_B 2176/862, height_default 1449/905, width_default 1381/962, block_default 1208/822, rank5_height 1799/895, block_irregular_h 11804/835, block_uneven_h96 2454/903, height_C_3cores 1144/962, block_to_height_nospec 2485/1027, col_block_to_block 1260/779, col_block_to_height 1156/905, col_height_to_height 1523/1030, width_to_height 1240/1078, mismatched_grids 1302/1118, dram_height_sharded 1476/1290, hotspot_height_x8 2750/1924, hotspot_height_dram 3090/2827, i2nd_last_dim 2710/1010, i2nd_height 2722/1033, nd2nd_last_dim 3655/968, i2nd_round_robin 3254/1028, rm_i2nd 2611/1206, i2nd_dram 3446/1194, ones_height_to_width 844/770, ones_nd_to_nd 831/810. Views (ones_height, ones_rank_expand) launch no program on either side.
  - Larger sharded shapes: big_h8_W2 4285/4248, big_h8_N4 15977/8413, big_h64_N4 15935/15900, big_h8_W2_def 6573/2934, rm_h8_W3 6840/6832, rm_h4_W2_small 1659/1498, big_h8_HW_out_h 9146/2572, big_i2b 9944/5526, big_i2w 4345/3362, rm_i2h_N4 13588/5383, rm_h16_N2 7946/5010. Worst ratio of all sharded cases: rm_h8_W3 1.00x (a tie in the noise band; it was 1.57x before the two-RISC gather).
  - Interleaved production cases unchanged from Refinement 1: p1_il 10784/1762, il_9600 20962/5623, il_N64 61146/46378, il_mla 20572/16535, il_rm_N64 61169/47487.
  - Pre-existing interleaved losses, outside this refinement's paths and recorded as findings: (1,1,256,30)x[1,1,1,8] tile_gather 20149/21407 (1.06x; Refinement 1 recorded 1.07x), and ROW_MAJOR L1-interleaved (1,1,1024,256)x[1,1,1,2] 2671/2995 (1.12x; same at every knob setting of this refinement, so the RM page_replicate per-row cost is to blame).
- Issues encountered:
  - The spread split alone was 1.6–2.8x slower than stock on larger height-sharded inputs (few shard cores are a read and write hotspot). Fixed by the shard-stationary split and the two-RISC out-stationary gather.
  - The slot size counted the out row even when the writer widens. Fixed; this was found through the L1-pressure test.
  - The ttnn tests were run from /localdev/pmilojevic/rec13/pin under the chip flock (`/tmp/run_pin.sh` wrapper), as the refinement prescribes.
- Tests added: `test_gen_repeat_sharded.py` (114 cases: the sharded call forms vs ttnn.repeat; ND prealloc; prealloc mismatch / alias errors; sharded zero rep); probes 009–020 (black-box spec probes, A/B harnesses).

## Refinement 3 — gen_repeat: non-default tiles
- Date: 2026-12-09
- What was done:
  - **Contract**: TILE inputs may carry any tile ttnn builds. Checked: 16x16, 8x32, 32x16, 16x32, and transposed 32x32, 16x16 and 32x16. The out takes x's tile, shape and transpose flags (`_allocate_out` allocates through `TensorSpec(..., tile=x.tile)`; no native op). `optional_output_tensor` must carry x's tile. The one refusal is bfloat8_b across tile padding with a non-default tile, because the shared-exponent rebuild is written for 32x32 only.
  - **Reused**: page_replicate, page_replicate_sharded_out and the shard-stationary split already work in whole pages. Only the regime test (`select_regime`, now per tile height / width) and the cache key had to know the tile. `tile_key` carries the transpose flags because `ttnn.Tile.__eq__` ignores them, so a transposed and a plain 32x32 would otherwise share one cached program. The shard-spec derivation (`_flat_hw`, `_rescaled_spec`, `_derived_spec`) now rounds to x's tile instead of 32.
  - **Added, tile_gather**: page offsets now come from `TileGeometry`, the separable element offset `row_off(r) + col_off(c)` for any tile, face shape and transpose. A transposed tile is stored as the plain tile of its transpose. column_split_row_broadcast stays on the default tile; other tiles that need its shape take the gather.
  - **Perf, tile_gather** (all levers live; default tile benefits too):
    - (a) `TILE_GATHER_RISCS = 2`: each core's units are split over NCRISC and BRISC, each with its own scratch region.
    - (b) Run copy: along the unit-stride axis (columns, or rows for a transposed tile) an out tile splits into a few runs that are contiguous in both the out page and the source slot. Each line copies those runs, as 32-bit words when the alignment matches, instead of per-element halfword copies with per-element offset math.
- Accuracy achieved: bit-exact (PCC=1.0, relative RMS=0) vs torch on every case of `test_gen_repeat_non_default_tile.py`: 7 tiles × 8 shapes in bf16, 6 in fp32. bfloat8_b gather on 32x32 is still exact on shared-exponent data.
- Stock ttnn.repeat is not a value reference for these tiles. Black-box probes: for 16x16 / 8x32 / 32x16 / 16x32 / transposed 32x32 it returns a **32x32 tile** whose values differ from torch, and two calls on the same input can disagree. Unaligned shapes with 16x16 / 8x32 / 32x16 tiles TT_FATAL in its untilize_with_unpadding. gen_repeat matches stock's shape, padded shape, dtype, layout and memory config on the pinned forms, and keeps x's tile.
- ttnn's tests with the op swapped in: `test_repeat_non_default_tile_routes_to_native[shape_16x16]` and `[transposed_32x32]` are now answered by gen_repeat; there is no ValueError any more. They still fail on their one assertion, that the program cache must not grow after `repeat_force_native` primed it ("expected native fallback"). That assertion is a routing check that no replacing op that launches a program can satisfy. The test has no value assertion.
  - Whole file with the shim: 51 passed, 19 failed. Every failure is the cache-growth assertion, and each failing test's value assertion (`assert_equal`) passes before it. The 17 others:
    - `test_repeat_codegen_routing_wide_rm_exceeds_l1[1,1,1,3]` (×1): "auto routed an L1-overflowing case to codegen (program cache grew)".
    - `test_repeat_codegen_demotion` (×10, HEIGHT/WIDTH-sharded ROW_MAJOR, bf16/fp32): "auto routed a perf-demoted case to codegen (program cache grew)".
    - `test_repeat_codegen_shard_row_read_hotspot` (×6, the `expect_codegen=False` ids): `grew == expect_codegen`, "expected native, cache grew=True".
- A/B vs stock (device kernel ns, Tracy; stock is the sum of its programs; stock / gen_repeat):
  - Pinned form (1,1,32,64)×[1,1,3,1], page path: 16x16 1807/945, transposed 32x32 about 23000/925.
  - Gather shapes:
    - (1,8,50,200)×[1,1,3,2]: 16x16 63.1k/49.9k, transposed 32x32 63.5k/44.4k, default tile 19.0k/42.8k.
    - (1,1,256,30)×[1,1,1,8]: default 19.1k/13.8k, 16x16 18.6k/10.1k.
    - (1,1,30,30)×[1,2,1,2]: default 7.1k/5.8k, transposed 32x32 14.0k/11.8k.
  - Default-tile gather before → after this refinement: (1,8,50,200)×[1,1,3,2] 105.5k → 42.8k (2 RISCs alone: 65.1k). (1,1,256,30)×[1,1,1,8] 21.4k → 13.8k, which turns Refinement 1/2's recorded 1.06x loss into a win.
  - Finding: the default-tile (1,8,50,200)×[1,1,3,2] gather is still 2.25x stock (it was 5.5x; the loss predates this refinement). The next lever is to overlap the per-unit source loads (one read barrier per out tile) with the gather of the previous tile, or to NoC-copy 16B-aligned runs.
- Golden test progress: `non_aligned or bfloat8` slice 51 passed (6 skipped); full golden last measured 74/74. Unit dir: 376 passed (311 before plus 65 new).
- Issues encountered: none blocking. The transposed tile's in-page layout was taken as "the plain tile of the transpose", and device tests confirmed it for square and 32x16 tiles.
- Tests added: `test_gen_repeat_non_default_tile.py` (65 cases: tiles × whole-page and gather shapes, bf16 + fp32, the pinned routing forms vs stock's spec, prealloc tile mismatch).

## Perf 1 — round 1 of 1 (perf tournament)
- Date: 2026-12-10. Board: Blackhole p150b, chip 0 of bh-qb-15, 110 worker cores (11x10), 1350 MHz profiler clock.
- Instrument: `DEVICE KERNEL DURATION [ns]`, median of 11 launches after the first, one process per case and side
  (`generated/meta/gen_repeat/bench/bench_cases.py::test_bench_direct` + `bench_median.py`), summed over a call's
  programs. Profiled gen runs carry the kernels' `DeviceZoneScopedN` zones (~50 cyc each), so gen numbers below are
  slightly pessimistic; where a decision hinged on it, it was re-measured with the zones compiled out (marked "zones off").
  `ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp` does not exist in this tree, so the permanent zones are
  `DeviceZoneScopedN` (compiled out without the profiler).
- **Scope rule of this round**: only cells over 32 tiles were measured. Tile counts (largest tensor): p1 8, r0/r1 32,
  r4..r9 32, r10/r11 6 — **not measured, golden-only**. The flagged focus case p1 (8 tiles) is therefore out of
  measurement scope; in-scope losses at the start were r2 and r3 (128 out tiles). r12 (24576) and r13..r24 (below) are
  the guard set.
- No SUPPORTED change. No precision lever touched (pure data movement, bit-exact gate).

### Measured breakdown (r2: x [1,2,256,128] fp32 RM height-sharded L1 on 8 cores, reps [2,1,1,1], out L1 interleaved)
New zones: `reserve_wait` (reader CB reserve) and `front_wait` (writer CB wait), split off the payload zones.
| split | full | no NoC reads | no NoC writes | neither | dominant zone |
|---|---|---|---|---|---|
| shard-stationary (8 cores, the op's choice) | 8.18 us | 7.93 | 3.11 | — | BRISC `store_block` 9266 cyc / 128 writes = 72 cyc per write, identical for bf16 r3 (byte-independent issue cost); NCRISC waits 5.1k cyc |
| spread (110 cores, `SHARD_STATIONARY=0`) | 3.83 us | 1.18 | 3.22 | 0.50 | NCRISC `read_block` median 2.9k / max 3.76k cyc for ~5 pages (bf16 r3: max 2.1k) → byte-scaling read hotspot on the 8 shard cores; writer starved |
Ranked: (1) spread-split read hotspot, ~9-10 B/cyc per shard core vs 60 B/cyc per NoC port (far from the DM ceiling);
(2) per-write issue cost of the page writer (CPU-bound, byte-independent); (3) stationary split's single writing RISC.

### Portfolio and verdicts (one perf-part-optimizer each, in parallel)
| idea | verdict | measured | domain |
|---|---|---|---|
| `spread_read_coalesce`: one NoC read per bank-contiguous run of a sharded x's pages + cores laid column-major for a sharded x (also tried: reader/writer NoC swap, half-grid swap) | **WIN, graduated** | spread r2 3.84 → 2.09, r3 2.63 → 1.64, r14 9.38 → 7.83, r16 11.21 → 4.70, r17 18.24 → 15.53 us. Diagnosis: the reader is on NoC0 and all 8 shard cores sit in grid row 0, so every response crossed row 0's eastward links. Swap (reader NoC1) was faster on L1 out (r2 1.78) but a measured regression on DRAM out (r12 17.1 → 49.4, r17 → 24.9): recorded option, not graduated | coalesce: everywhere (compile-time no-op for interleaved x and for widened / segmented slots). Column-major: carve-out for interleaved x — measured regression r12 17.12 → 35.37 us (4 cores stacked in one column) |
| `writer_issue_cost`: batched software write counters + (bank, bank-row) repetition table for interleaved out + raw stateful command-buffer issue | **WIN, graduated** | write-loop bench 51 → 36 cyc per write (8 cores x 128 x 512 B); in-op stationary r2 8.17 → 6.62, r19 25.57 → 17.10 us; spread ~-3%. Stateful API alone was worse (58 cyc); trid double-buffering and two alternating cmd bufs null / regression | every page_replicate writer path; the table + raw issue compile only for interleaved out with one-packet pages (sharded out keeps the accessor + batched counters; pages over one packet keep `noc_async_write`) |
| `stationary_direct_write`: stationary split writing straight from the resident x shard, both RISCs, NoC chosen orthogonal to the shard line | WIN vs the old stationary split, **not graduated** | r2 8.18 → 3.19, r13 4.25 → 2.56, r14 8.18 → 6.69, r17 16.82 → 14.05, r16 15.75 → 5.68 us. Against the improved spread split it wins only TILE → DRAM out (r14 6.69 vs 7.88, r17 14.05 vs 15.47) and loses r2/r3/r15/r16/r19 | would need its own kernel (dynamic NoC mode, placement-dependent NoC rule, 2-D shard grids untested) and a routing predicate that keeps a second split alive for two cases that already beat stock 1.9x / 1.8x. Dual-path debt not paid this round; recorded as the next lever for height-sharded TILE → DRAM |
| (coordinator follow-up from the r23 breakdown) `MAX_PAGE_BLOCK` 8 → 4: finer read/write overlap on the 110-core split | **WIN, graduated** | zones off: r23 2.62 → 2.36, r16 4.26 → 3.99, r2 1.84 → 1.76, r3 1.40 → 1.38 (flat), r17 flat. Blocks of 2 and 1 were slower (2.59, 3.95 on r23) | everywhere (profiled-with-zones r3 showed +4.8%: zones-off flat, so it is zone overhead) |

### operator candidate 1: graduated — the shard-stationary split is deleted (`_shard_stationary_split`, `SHARD_STATIONARY`, `STATIONARY_MAX_SHARDS`, `STATIONARY_MIN_RM_BYTES`)
With the three changes above, the spread split beat the stationary split on every measured case (both with the new
reader/writer, us): r2 2.00 vs ~6.6, r13 2.58 vs 3.61, r14 7.91 vs 8.34, r15 3.03 vs 12.00, r16 4.52 vs 12.09,
r17 15.44 vs 16.80, r19 8.34 vs 16.96. The re-derived eligibility rule is empty, so the split is gone: one split for
every placement (no carve-out). r2 before → after: 7.81 (operator) / 8.18 (profiled with zones) → 2.00 us; r3 7.82 →
1.63 us (zones off 1.38).
- operator candidate B (fp32 RM per-byte cost): **not measured.** r9 and r0 hold 32 tiles, outside this round's scope.
  The r2 breakdown shows the same per-byte effect, and it was the read hotspot. Coalescing plus column-major order
  removes it there: r2 fp32 now lands near r3 bf16.
- operator candidate C (fixed cost of a tiny call): **not measured.** r10 and r11 hold 6 tiles, outside scope.

### Whole op, gen (final) vs stock, us (median of 11; gen profiled with zones)
| case | pre-round gen | final gen | stock | |
|---|---|---|---|---|
| p1 FLUX 75 (8 tiles) | 1.43 (operator) | not measured (≤32 tiles) | 9.46 | golden green |
| r0, r1, r4..r11 (≤32 tiles) | operator figures | not measured (≤32 tiles) | operator figures | golden green; r0 now takes the spread split (stationary deleted) |
| r2 fp32 RM HS8 → L1 | 7.81 | **2.01** | 5.89 | win (was 0.75x) |
| r3 bf16 RM HS8 → L1 | 7.82 | **1.63** | 5.80 | win (was 0.74x) |
| r12 RM DRAM W×3 | 17.13 | 17.14 | 37.25 | flat, win |
| r13 TILE bf16 HS8 W×2 → L1 | 4.25 | 2.55 | 3.91 | win |
| r14 TILE bf16 HS8 N×4 → DRAM | 8.18 | 7.88 | 15.07 (2 programs) | win |
| r15 RM bf16 HS8 N×2 → L1 | 15.76 | 2.75 | 11.02 | win |
| r16 RM fp32 HS8 N×2 → L1 | 15.75 | 4.21 | 11.65 | win |
| r17 TILE fp32 HS8 N×4 → DRAM | 16.82 | 15.47 | 27.59 | win |
| r18 RM bf16 HS8 W×3 (sharded-out gather) | 6.44 | 6.45 | 6.48 | unchanged path, tie |
| r19 RM bf16 HS8 N×4 → DRAM | 25.58 | 8.21 | 21.10 | win |
| r20 il_N64 TILE DRAM | 45.64 | 46.00 | 60.76 | flat, win |
| r21 il_rm_N64 RM DRAM | 47.23 | 47.45 | 60.70 | flat, win |
| r22 il_mla TILE DRAM | 15.79 | 15.99 | 19.90 | flat, win |
| r23 RM L1-interleaved (1,1,1024,256) W×2 | 2.88 | 2.51 (zones off 2.36) | 2.28 | **still a loss** (pre-existing since Refinement 2; 1.10x profiled, 1.04x zones off) |
| r24 il_9600 TILE DRAM H×16 | 5.35 | 5.39 | 20.38 | flat, win |
Pre-round values are from the operator's logs for r2, r3 and r12; from the subagents' bench for r13, r17 and r19 (old stationary
split); and from the pre-round kernels (`perf_experiments/writer_issue_cost/op_kernels_base`) for the interleaved rows.
Programs per call: 1 everywhere (stock: 2 on r14).
- Guard-set no-regression: every in-scope case is at or faster than before this round. The interleaved rows (r12, r20..r24)
  sit within the ~2-3% noise band. Golden 74 passed / 6 skipped (INVALID), bit-exact. Unit dir: 376 passed.
- Remaining finding: r23 (ROW_MAJOR L1-interleaved widen, ~9 pages per core) still trails stock by 0.08-0.23 us.
  Its BRISC waits on the reader's first block and then stores 1 KiB sticks. The next levers are widen-on-write
  (`WIDEN_ON_WRITE`, parked) or a deeper pipeline at 2-page blocks without the per-block handshake cost.

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| `noc_async_write_one_packet_set_state` / `_with_state` | capability | The state fixes the destination NoC coordinate, so it cannot serve an interleaved out whose consecutive pages sit on different banks. There is no per-write "coordinate + address" with-state variant, and kernel_lib has only a read-state helper. | 42.8 ns/write (accessor + set_state, bench) | 27.0 ns/write (raw cmd-buf regs + bank table + batched counters, bench) | gen_repeat_page_writer.cpp:191 |
| `noc_async_write` | capability | Every call does a read-modify-write of the software write counters between the NoC register stores, and there is no batched-count variant to bump them once per block before `noc_async_writes_flushed()`. | 37.6 ns/write (bench) | 33.4 ns/write (counters batched, bench) | gen_repeat_page_writer.cpp:212 |
| `TensorAccessor::get_noc_addr` (interleaved) | capability | It divides every page id by the bank count, and there is no incremental (bank, bank-row) walk for a strided page sequence. | 37.6 ns/write (bench) | 34.5 ns/write (walk alone, bench) | gen_repeat_page_writer.cpp:178 |
Justification comment at the writer's kernel head (`RAW-LLK BYPASS (Perf 1 ...)`). The reader's coalesced path uses no
new raw LLK: `num_contiguous_pages` and `contiguous_page_stride` are TensorAccessor API.

### Commits
`032afed126e` coalesced reads + column-major order · `2c4bc977ac6` writer issue cost · `b9b1e07a822` stationary split
deleted · `49e13b589e2` 4-page blocks. Experiment dirs: `perf_experiments/{spread_read_coalesce,writer_issue_cost,stationary_direct_write}`.
Summary: 3 subagent ideas measured plus 1 follow-up. 3 graduated plus the deletion (operator candidate 1); 1 was a WIN that was not
graduated (stationary_direct_write, superseded on most of its domain). r2 is 7.81 → 2.01 us and r3 is 7.82 → 1.63 us, both now
ahead of stock. No in-scope regression. r23 is a pre-existing loss that remains.

## Perf 2 — round 2 of 2 (perf tournament)
- Date: 2026-12-10. Board: Blackhole p150b, chip 0 of bh-qb-15, 110 worker cores (11x10), 1350 MHz.
- Instrument: `DEVICE KERNEL DURATION [ns]`, median of 11 launches after the first, one profiled process per case
  and side (`generated/meta/gen_repeat/bench/bench_cases.py::test_bench_direct` + `bench_median.py`), summed over a
  call's programs. One run per cell; a difference within 2–3 % is noise.
- Scope (operator): r0, r10, r11 and the control r25 (6 to 32 tiles), measured and targeted. The guard set is
  r1..r9, r12..r24. The flagged p1 was not a target of this round. No SUPPORTED change, and no precision lever
  touched: this is pure data movement under a bit-exact gate.
- `ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp` does not exist in this tree. The permanent zones are now
  `GEN_REPEAT_ZONE("<stage>")` (`kernels/gen_repeat_zones.hpp`, see graduation 1).

### Measured breakdown (zones off; ablation stubs the payload and keeps the CB sync, peeled cumulatively; us)
| case | full | no NoC writes | no NoC reads | neither | empty kernels |
|---|---|---|---|---|---|
| r10 (16x16 tile, 24 cores x 1 unit) | 0.890 | 0.684 | 0.604 | 0.399 | 0.184 |
| r25 (32x32, 6 cores x 1 unit) | 0.839 | 0.626 | 0.533 | 0.304 | 0.090 |
| r0 (110-core spread split) | 1.830 | 1.065 | 1.700 | 0.416 | 0.181 |

Ranked:
1. **r0: spread-split writes into the 4 out-shard cores (0.77 us).** The reads are hidden behind them: 0.65 us once the
   writes are gone. 110 cores store 32 KiB into each of 4 cores in grid row 0. Forcing today's out-stationary gather
   onto r0 gave 2.48 us (4.67 on one RISC): it was issue-bound at ~34 ns per 256 B local read.
2. **r10/r11/r25: a serial, latency-bound chain.** It runs launch → DRAM read round trip (~0.3 us) → CB handoff →
   write + ack (~0.23 us). The writer's non-NoC setup costs ~0.2 us on BRISC (r25 'neither' 0.255 vs empty 0.056),
   but it is hidden behind the read.

No DM roofline applies: r10/r25 move 16 KiB and are latency-bound. For the r0 write ingress, a link-width estimate
(no NPE binary on this host) gives a floor of 0.38 us on one NoC, against a 0.77 us measured cost.

### Portfolio and verdicts (one perf-part-optimizer each, in parallel; all variants bit-exact)
| idea | verdict | before → after (us) | domain / decision |
|---|---|---|---|
| operator candidate 1: stage zones compiled only on request (coordinator, no subagent) | **WIN, graduated** | r10 1.034 → 0.890, r11 0.985 → 0.846, r25 0.987 → 0.839, r0 1.996 → 1.830 | every kernel of every regime: removes instructions only |
| `shard_gather_issue_cost`: out-stationary gather with the read state set once, raw cmd-buf issue, the shard walk per run of pages, reads alternating over 2 command buffers (`k_dual3`) | **WIN, graduated** | r0 1.830 → **0.981**, r1 1.357 → 0.984, r18 6.45 → 2.587; subagent extras: one-core shard 16.13 → 5.93 (spread 7.22), s8 x in DRAM 2.10 → 1.32 | every sharded out (the GATHER_BALANCE / GATHER_MIN_BYTES rule is deleted). Measured regression s2 (TILE, H x2, sources on other cores) 3.91 → 4.05 (+3.6 %, still 2.7x faster than spread): accepted rather than a second walk path. Feasibility carve-out: sticks over NOC_MAX_BURST_SIZE go to the spread split. 3 or 4 command buffers measured slower (1.71 / 1.80) |
| `sharded_out_ingress_split`: per-core runtime NoC (rows ≥ grid.y/2: reader NoC1, writer NoC0), one kernel group, `noc_local_state_init` | WIN, **not graduated** | r0 1.824 → 1.227; guards r2 1.753 → 1.604, r7 2.05 → 1.72, r13 2.42 → 2.19, r14 7.81 → 7.35, r21 47.7 → 46.0, r3 1.378 → 1.413 (+2.5 %) | superseded on r0, the only target it served, by the gather (0.98). Its other wins are on guard cases outside this round's targets, and it needs firmware-internal NoC re-init in two kernels. Recorded as the next lever for the spread split. Per-core-group variants raised FW duration 2–3x |
| `dram_aware_placement`: per-unit core choice by a DRAM-port row model, reader + writer on NoC0 (host only) | WIN on kernel time, **not graduated: measured end-to-end regression** | kernel r25 0.843 → 0.759, r10 0.891 → 0.675, r11 0.841 → 0.758; but traced back-to-back calls (`perf_experiments/dram_aware_placement/test_e2e_trace.py`, 500 calls per trace) r25 1.74 → **4.40**, r10 3.05 → **8.83**, r11 1.75 → **4.45** us per call | scattered single-core ranges multiply dispatch cost (FW duration r25 1.31 → 2.67). Ungated NoC0+NoC0 also regresses busy grids (r20 45.6 → 82.6). The kernel-time win is not real end-to-end |
| `single_risc_small_core`: `tiny_smart`, a host page list and each RISC running read → write for its half of the units, BRISC-only on one-unit cores | WIN on kernel time, **not graduated** | kernel r25 0.842 → 0.774, r11 0.844 → 0.775, r10 0.891 → 0.844 (24 cores) / 0.807 (12); traced per call flat (r25 1.74 → 1.74, r10 3.05 → 3.05; at 12 cores 2.45 both) | it needs a second kernel path on top of the reader + writer pair. The one-path form (`split_smart`) is flat on the focus cases and a measured regression on r12 (17.0 → 45.0). The targets already meet stock after graduation 1, and the gain does not survive end-to-end, so the dual-path debt is not paid. Recorded option |

### Graduated
1. **operator candidate 1: graduated** — `46ad042ed1a`. Every `DeviceZoneScopedN` became `GEN_REPEAT_ZONE`, which is a
   zone only when the descriptor sets the define `GEN_REPEAT_STAGE_ZONES`. That happens with knob `STAGE_ZONES`,
   default from env `GEN_REPEAT_STAGE_ZONES=1` at import, and the knob is in the plan cache key; the define is in
   generic_op's program hash. Every zone stays in source. Before → after: r10 1.034 → 0.890, r11 0.985 → 0.846,
   r25 0.987 → 0.839, r0 1.996 → 1.830 us. Zones on, it reproduces the old numbers (r10 1.023). Golden is green
   with zones off and on.
2. **shard gather issue cost** — `82c0f61e71e`. It is the only sharded-out kernel, applied wherever the out shape
   allows it. The predicate that kept small sharded outs on the spread split is deleted. Carve-out (feasibility): a
   stick over NOC_MAX_BURST_SIZE (16 KiB on Blackhole) takes the spread split. It is now the path for r0 and r1 (4
   cores, one program), and r18 stays on it.

### Whole op, gen (final) vs stock, us (median of 11; gen zones off; stock from this round where marked *, else the operator's A/B)
| case | gen before Perf 2 (operator) | gen final | stock | |
|---|---|---|---|---|
| r0 fp32 RM HS4 → HS4, W x2 | 1.979 | **0.979** | 1.897* | win 1.94x (was 0.96x) |
| r1 bf16 twin of r0 | 1.54 | 0.980 | 1.86 | win |
| r2 | 2.03 | 1.764 | 5.90 | win |
| r3 | 1.65 | 1.381 | 5.81 | win |
| r4 | 2.16 | 1.998 | 2.226* | win |
| r5 | 2.20 | 2.038 | 2.328* | win |
| r6 | 2.18 | 2.014 | 2.178* | win |
| r7 | 2.21 | 2.041 | 2.260* | win |
| r8 | 2.42 | 2.259 | 2.75 | win |
| r9 | 2.73 | 2.590 | 2.91 | win |
| r10 16x16 tile | 1.042 | **0.888** | 0.903* | tie (1.7 %, inside noise; was 0.86x) |
| r11 transposed tile | 0.993 | **0.836** | 0.899* | win 1.08x (was 0.90x) |
| r12 | 17.14 | 17.005 | 37.08 | win |
| r25 control, default tile | 0.989 | **0.841** | 0.941* | win 1.12x (was 0.95x) |
Guard set (Perf 1 table → now): r13 2.55 → 2.375, r14 7.88 → 7.735, r15 2.75 → 2.536, r16 4.21 → 3.980,
r17 15.47 → 15.351, r18 6.45 → 2.579, r19 8.21 → 7.985, r20 46.00 → 45.887, r21 47.45 → 47.259, r22 15.99 → 15.839,
r23 2.51 → 2.347 (stock 2.274*: still trails, by 3.2 %, and it is no worse), r24 5.39 → 5.256. Programs per call:
1 everywhere. No case regressed. Every case that beat stock before still does.

- Traced end-to-end (`ttnn.execute_trace` of 500 back-to-back calls, us per call): gen r0 1.64, r10 3.05, r11 1.74,
  r25 1.74. Stock is r0 5.23, r10 5.22, r11 5.24. Finding for the operator: in a trace a tiny call is dispatch-bound,
  with a floor of ~1.74 us for ≤ 6 cores. On r10 the per-call cost follows the core count: 24 cores 3.05, 12 cores
  2.45, 11 cores 2.08, 6 cores 1.74. Fewer cores loses on kernel time (6 cores 0.956), so the core count was left
  alone under this round's kernel-time goal.
- Host time per call: not measured. The changes add one cache-key element and no per-call work.
- Golden: 74 passed / 6 skipped (INVALID), bit-exact. Unit dir `tests/ttnn/unit_tests/operations/gen_repeat/`: 376
  passed. A decoy-call gather check (output landing on stale L1) passes on r0, r1, r8, r9 and r18
  (`perf_experiments/shard_gather_issue_cost/test_gather_correct.py`).

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| `noc_async_read` (and `noc_async_read_one_packet_set_state` / `_with_state`) | capability | No stateful read that keeps the source coordinate across reads while only the source address and destination change. No batched-count variant: the read counter is bumped per read. No way to issue a read on a second command buffer (the RISC's idle `write_cmd_buf`) so that one buffer's ~25–35-cycle busy window is hidden; kernel_lib has no stateful or multi-buffer read helper. | 2476 (r0 gather, `noc_async_read`) | 980 (set state once + raw cmd-buf issue + per-run walk + 2 buffers) | gen_repeat_shard_gather.cpp:62 (issue_read / issue_read_on) |
| `TensorAccessor::shard_pages` iteration | ergonomics | Walking a shard page by page pays the iterator's per-page decomposition. To skip it the caller has to combine `num_contiguous_pages` with `page_in_shard()` and advance the iterator by a run by hand (`it += run`), clamped to a slice end. Nothing in the header says that this combination is the cheap way to stream a height shard. | 2401 (per-page walk, stateful issue) | 1679 (per-run walk, same issue) | gen_repeat_shard_gather.cpp:164 (the `out_runs` loop) |
The kernel-head `RAW-LLK BYPASS (Perf 2 ...)` comment in `gen_repeat_shard_gather.cpp` carries the justification. Graduation 1 bypasses
nothing: it wraps `DeviceZoneScopedN` in a macro.

### Commits
`46ad042ed1a` stage zones on request · `82c0f61e71e` shard gather issue cost + always-gather rule. Experiment dirs:
`perf_experiments/{ablation_r2,shard_gather_issue_cost,sharded_out_ingress_split,dram_aware_placement,single_risc_small_core}`.
Summary: 4 subagent ideas plus operator candidate 1 were measured. 2 graduated (candidate 1, shard_gather_issue_cost),
and 3 were kernel-time WINs not graduated: one superseded, one an end-to-end regression, one flat end-to-end with
dual-path debt. r0 is 1.979 → 0.979 us (stock 1.897), r11 0.993 → 0.836 (stock 0.899), r25 0.989 → 0.841
(stock 0.941), and r10 1.042 → 0.888 (stock 0.903, a tie). No regression.
