# Changelog: g6_pad

## Phase 0 — Core Implementation
- **Date**: 2026-11-27
- **What was done**: Initial implementation via the incremental pipeline (planner → implementer → verifier). Two regimes, one device program per call:
  - `extension_band`: an in-place band write over both DM RISCs, with a metadata-only view as the output.
  - `new_storage_tiles`: an NCRISC reader plus a BRISC writer that assemble each output page once in L1.
- **SUPPORTED at Phase 0** (after the verifier drift fix):
  - dtype = [bfloat16, float32, int32, uint32], layout = [TILE], memory_config = [dram, l1];
  - alignment = [tile_aligned, w_non_aligned, h_non_aligned], rank = [2, 3, 4], padded_dims = [leading, h, w, hw].
- **Accuracy achieved**: PCC = 1.0, max_abs_err = 0, rms_err = 0, max ULP = 0. This is bit-exact, measured on 4 shapes (bf16 extension ×2, bf16 new_storage with a −2^127 fill, fp32 p1) via `test_g6_pad_precision_baseline.py`.
- **Golden suite at Phase 0**:
  - 78 / 85 tagged cells pass, with 7 `xfail_expected` (all ROW_MAJOR) and 0 loud categories, with `EVAL_CAPTURE_L1=0`.
  - The default runner shows 74 pass plus 4 `supported_fail`. Those 4 are a harness L1-profiling artifact on host-side refusals (see verification_report.md).
- **Perf at Phase 0** (BH, device ns): p1 28,327 (goal < 29,910), p2 11,894, p3 5,050, p4 10,189.
- **Issues encountered / fixed by the verifier**:
  - Three stale test files from an earlier attempt broke collection of the test directory. Two were rewritten against the current API and the redundant profile test was removed.
  - The L1 cap hardcoded the buffer depth `2`; it now uses the `input_depth_blocks` knob (DRY).
  - SUPPORTED drift was fixed (`xpass_drift` on the sharded-refusal cell). Probe evidence showed 17/17 gated TILE cells passing, plus int32 TILE.
  - `l1_ledger.md` was brought up to date (the 32-bit cap is 164, the cap expression depends on the depth knob, and the page formats cover all dtypes).
- **Tests added**:
  - `test_g6_pad.py` (acceptance, by the planner);
  - `test_g6_pad_extra_cases.py` and `test_g6_pad_knobs.py` (rewritten; knob test covers the multi-block depth-2 path);
  - `test_g6_pad_dtypes.py` (fp32 / int32 / uint32 / rank 2 / L1);
  - `test_g6_pad_precision_baseline.py`;
  - `test_g6_pad_perf_ab.py` (p1 added).

## Refinement 1 — ROW_MAJOR layout (`new_storage_rows` regime)
- Date: 2026-11-27
- What was done: built the design's `new_storage_rows` regime natively, with no host-side layout conversion and one device program per call. `SUPPORTED["layout"]` now holds `[TILE, ROW_MAJOR]`.
  - Reused: `select_regime`, `make_plan`, the descriptor cache, `build_new_storage_descriptor`, the NCRISC reader / BRISC writer kernels, `OutTileWalker`, the `cb_input_tiles` nominal-push block discipline and `cb_fill_tile`.
  - Added: a `rows_mode` CT flag in the shared reader/writer. A unit is (output row, row chunk): the walker's tile row is a row and its tile column is a 64 B-aligned row chunk, and `source_row()` / `out_row()` were added to the walker.
  - Added knobs `row_chunk_bytes` (0 = auto) and `min_row_chunk_bytes` (1024). In auto mode each row is split into enough chunks that rows × chunks covers the grid, with the chunk L1-capped. This puts `[5,8192]` on 112 units and `[5,3,2560]` on 120 units, both spread over 110 cores.
  - Reader: reads only the input part of each source-bearing chunk into the start of its slot. Fill-only rows and chunks are never read.
  - Writer: fill-only units are written from the fill page before the input wait. The row tail `[d_w, D_w)` is filled in place: RISC stores up to the next 16 B boundary, then one local NoC copy from the fill page. Every output page is written once.
  - The fill page larger than 4 KB is RISC-seeded and grown by local NoC doubling. Tile pages are ≤ 4 KB, so the tiles path is unchanged.
- Accuracy achieved: bit-exact on all cells (exact gate, PCC = 1.0, RMS = 0). Shapes: the 6 golden RM cases, plus `[3,7,45]` bf16 hw, `[2,3,33,1000]` fp32 multi-chunk + tail, `[4,600]` fp32 L1, `[1,1,2,4097]` i32, `[200,64]` bf16, and a 9-way chunk/block knob sweep.
- Golden test progress: all 7 former `xfail_expected` ROW_MAJOR cells pass, including the loose `special_values` cell on 262. In the targeted slice (RM + TILE representatives), 17/17 pass. The unit dir passes 93/93.
- Perf (BH, device ns, 110 cores): `[5,8192]` fp32 RM 2,856; `[5,3,2560]` bf16 RM 1,590; `[1,1,196,196]` bf16 RM 1,485.
- Issues encountered: none in the op. The Tracy wrapper splits a multi-word `-k` expression, so use single-token filters with `--profile`.
- Tests added: `test_g6_pad_row_major.py` (11 regime-pinned cases plus a knob sweep). `test_g6_pad_perf_ab.py` gained 3 ROW_MAJOR guard cases (`-k rm`).

## Refinement 2 — Speed up the perf-flagged profile p1 (pipeline knobs)
- Date: 2026-11-27
- What was done: tuned and added pipeline knobs for `new_storage_tiles` / `new_storage_rows`. Every knob has one source (`KNOBS`) and is carried through `make_plan`. There is no restructure and no new CB.
  - Reused: the existing `block_tiles` / `input_depth_blocks` knobs and the multi-block ring, the writer's NoC-doubling fill-page path (Refinement 1), and `OutTileWalker`.
  - `block_tiles` 0 → **2** at depth 2, so the read of block k+1 overlaps the store of block k. It is path-gated by the new knob `pipeline_min_units` = 8: a core with fewer units runs its range as one block, as before.
  - New knob `bank_stagger` = **1**: `RotatedCursor` in `g6_pad_common.hpp` walks core i's range starting at the unit on bank `i mod n_banks` (n_banks from `ttnn.get_memory_view`) and wraps. The reader and writer get the same rotation as an RT arg, so slot k matches on both sides. 0 = the in-order walk.
  - New knob `fill_seed_bytes` = **256**: only the first 256 B of the fill page are RISC stores, and the rest is grown by local NoC doubling. Zones showed the whole-tile RISC fill cost 2.3 µs on every writer (4 KB fp32), and it now costs 0.5 µs.
  - New knobs `reader_noc` / `writer_noc` (defaults 0 / 1, unchanged). Measured on p1: writer on NoC0 40.4 µs, reader on NoC1 29.6 µs, both swapped 38.1 µs, against 26.7 µs for the defaults.
- Perf (BH, 110 cores, device kernel ns):
  - p1 `[5,12,128,128]` fp32: **29,300 → 26,780** (median of 3; −8.6%, 1.21× the 22.19 µs roofline, under the 29.91 µs limit).
  - Guard set, before → after:

    | Case | Before (ns) | After (ns) | Change |
    |---|---|---|---|
    | p2 (extension path, untouched) | 11,896 | 11,810 | noise |
    | p3 (extension path, untouched) | 5,036 | 5,064 | noise |
    | p4 (extension path, untouched) | 9,767 | 9,907 | noise |
    | `[1,3844,1536]` (extension path, untouched) | 1,981 | 1,971 | noise |
    | 299 L1 (extension path, untouched) | 2,019 | 2,015 | noise |
    | `[1,196,128]` | 2,041 | 1,289 | faster |
    | `[1,1,196,196]` hw | 3,030 | 2,270 | faster |
    | case 63 `[1,196]` u32 | 4,413 | 2,708 | faster |
    | RM `[5,8192]` | 2,867 | 2,070 | faster |
    | RM `[5,3,2560]` | 1,613 | 1,368 | faster |
    | RM `[1,1,196,196]` | 1,487 | 1,46–1,54 | noise |

  - The RM `[1,1,196,196]` case read 1.63 µs at block 2 before the `pipeline_min_units` gate was added; the gate fixed it.
  - Most of the small-shape wins come from `fill_seed_bytes`.
- Remaining bottleneck (finding): per-core end times rise steeply with logical x inside every grid row, from about 8 µs at x=0 to about 26 µs at x=10. This holds for copy cores and fill-only cores alike. The wall is NoC/DRAM placement skew, not the copy/fill imbalance. `bank_stagger` alone measured within noise on p1 (block 3: 27.0 vs 27.1 µs). It is kept on because it is correct and does not regress. Next lever: a cost- and x-aware split that gives east-side cores fewer units (Refinement 3's load-balance scope).
- Accuracy achieved: bit-exact on every case (exact gate, PCC = 1.0, RMS = 0). Shapes: p1, the guard set, and every knob set in `test_g6_pad_knobs.py`.
- Golden test progress: targeted slice 18/18 pass (p1, case 63, hw 196/185/207, `[1,196,128]`, all ROW_MAJOR cells). The unit dir passes 106/106.
- Issues encountered: the Tracy capture tool sometimes exits with code 3 before writing a trace. Re-running is enough; the test itself had passed.
- Tests added: `test_g6_pad_knobs.py` gained `stagger_block3` (rotated walk wrapping across blocks, 64 B fill seed) and `phase0_schedule`. The existing multi-block sets now pin `pipeline_min_units=1`. `test_g6_pad_perf_ab.py` gained guard cases 63 (uint32) and 299 (L1).

## Refinement 3 — Speed up the perf-flagged profile p1 (copy/fill load balance)
- Date: 2026-11-27
- What was done: built the design's "load balance (new_storage_tiles)" lever as live knobs. The defaults keep the Refinement 2 schedule.
  - Reused: `OutTileWalker`, `RotatedCursor` (bank_stagger), the block ring, the N3 fill pass and the descriptor plumbing.
  - Added (host): `split_mode` (0 = equal count, `split_work_to_cores`, the default). Mode 1 is a cost-weighted contiguous split: `_source_prefix` counts the kernels' source-bearing predicate in closed form, and `_cost_split` places the boundaries by binary search, weighted by `copy_cost` / `fill_cost`. Mode 2 gives each core a cost-weighted slice of the region holding the source units (output dim-0 index < input dim 0) and an even slice of the new dim-0 (fill-only) region. The core set is the same single rectangular row-wise range in every mode (BB-17).
  - Added (kernels): `MixCursor` / `SegmentCursor` in `g6_pad_common.hpp`. A `two_segments` CT flag selects it, so mode 0/1 compile the old `RotatedCursor` walk and read no extra RT args. Two rotated segments are interleaved with Bresenham, and reader and writer share the same walk.
  - Added (writer): `fill_upfront` CT knob. It hoists N3 into one pass over the whole range before block 0.
- Perf (BH, 110 cores, device kernel ns, median of 3 where noted):
  - p1: 26,830 at the defaults, against 26,780 after Refinement 2 (noise).
  - Rebalance variants on p1 (all slower):

    | Variant | Device ns |
    |---|---|
    | mode 1 at copy/fill cost 2/1 | 28,480 |
    | mode 1 at cost 1/2 | 27,605 |
    | mode 1 at cost 2/3 | 27,500 |
    | mode 2 | 27,610 |
    | mode 2 with `fill_upfront` | 28,107 |
    | mode 0 with `fill_upfront` | 27,114 |

  - Ablation:

    | Ablation | Device ns | Note |
    |---|---|---|
    | Write-only (reads stubbed) | ~22,500 | does not move under cost or position weights (22,700–22,900) |
    | Read-only (writes stubbed) | ~11,400 | |
    | Write-only with writes on NoC0 | ~38,000 | mirror-image skew |

  - Guard set (defaults; extension path untouched):

    | Case | Device ns | Change |
    |---|---|---|
    | `[1,196,128]` (≤ 32 tiles) | 1,384–1,399 | 1,361–1,376 on the same day without this change: noise band |
    | `[1,1,196,196]` hw | 2,241 | no regression |
    | case 63 | 2,667 | no regression |
    | RM `[5,8192]` | 2,052 | no regression |
    | RM `[5,3,2560]` | 1,403 | no regression |
    | RM `[1,1,196,196]` | 1,507 | no regression |

- Finding (remaining headroom): the copy/fill imbalance is not the bound. The op is bound by the DRAM write stream, and its write-only floor (22.5 µs) is already roughly the 22.19 µs roofline. The ~4 µs left is read/write interference.
  - The per-core end-time skew (west/north early, east/south late) comes from NoC1 arbitration order, not per-core work. Giving east cores fewer units with 1/T position weights does not move the wall.
  - Spreading reads over every core (mode 2) is slower than concentrating them on ~69 cores.
  - The levers stay as tunables at their byte-identical defaults.
- Accuracy achieved: bit-exact (exact gate, PCC = 1.0, RMS = 0). Shapes: p1 in modes 0 and 2, every knob set in `test_g6_pad_knobs.py` (including the new dim-0 + hw shape `[3,2,50,70]`), and the RM split sweep.
- Golden test progress: targeted slice 11/11 pass (p1 strict + loose, `[1,1,196,196]`, `[5,3,2560]` RM, `1x196*`). The unit dir passes 147/147.
- Issues encountered: run-to-run noise on p1 is about ±0.7 µs, so every comparison above is a median of 3. Posted writes were rejected without a measurement: they give no completion guarantee at the op boundary.
- Tests added: `test_g6_pad_knobs.py` gained the `split_cost`, `split_cost_fill_heavy`, `split_mix`, `split_mix_block3`, `fill_upfront` and `split_mix_fill_upfront` knob sets and the `lead_hw_3x2x50x70` shape. `test_g6_pad_row_major.py` gained `test_g6_pad_row_major_split` (modes 1, 2 and 2 + `fill_upfront` on the rows regime).

## ttnn call signature and native fallback (2026-12-03)
- **Date**: 2026-12-03
- **What was done**: `g6_pad` now takes every call form ttnn.pad takes (same positional and keyword arguments). The generated entry point is kept as `_g6_pad_strict`; the public `g6_pad` wraps it.
  - A call the op cannot take (refused before any program is built: dtype, layout, rank, placement or an argument this op does not have) runs ttnn's own `pad` and returns what ttnn returns, so the op never takes fewer calls than ttnn. `FALLBACK_CALLS` counts them; `NATIVE_FALLBACK = False` gives back the strict contract (a refusal raises). The golden suites and the unit tests of this op set it to False (conftest fixture `_strict_no_native_fallback`).
  - The signature helpers are named `_sig_refuse` / `_sig_same_placement`, so they cannot shadow an op's own `_refuse`.
- **Tests**: golden and unit suites unchanged in what they check (strict contract); ttnn's own unit tests run against the op through a shim: see the group 6 notes.

## Refinement 4 — g6_pad answers every ttnn.pad call itself (no native fallback)
- Date: 2026-12-03
- What was done: the native fallback is gone. `NATIVE_FALLBACK`, `FALLBACK_CALLS` and the call to the native op are deleted, and the public `g6_pad` is the strict entry point. Every one of the 42 refusal reasons is now answered, each call with at most one device program:
  - **Call forms:** `g6_pad(t, *args, **kwargs)` parses both ttnn.pad forms, any argument positional or keyword. The form `(t, output_padded_shape, input_tensor_start, value=...)` was the 225 "multiple values for 'value'" refusals.
  - **Arguments:** `use_multicore` is accepted, `sub_core_grids` restricts the worker cores, and `memory_config` sets the output placement.
  - **Same errors as ttnn.pad:** front padding in TILE layout, padding longer than the rank, `sub_core_grids` without multicore, and the shard-fit error (raised by output allocation, as natively).
  - **Default output placement** follows ttnn.pad: the input's memory config. A height-sharded input whose last dim grows gets a new shard spec.
  - **Rank 1–8 (N-dim walk):** `NdWalker` in `g6_pad_common.hpp` walks up to 8 dims (CT geometry block) with per-dim low padding. The host merges unpadded leading dims first, so production shapes keep 2–3 walk dims.
  - **dtypes:** uint16 and bfloat8_b added. For bfloat8_b, `patch_tile` re-quantises partly padded face rows to the shared exponent, rounding to nearest; wholly padded rows take (e_c, m_c).
  - **Any placement:** interleaved, height / width / block / ND sharded, DRAM or L1, for input and output independently. Every page goes through TensorAccessor.
  - **ROW_MAJOR rewritten:** new `g6_pad_rows_reader.cpp` / `g6_pad_rows_writer.cpp`. A unit is (row, output page, chunk), so sharded rows can span several pages. Low padding of the last dim and misaligned source offsets go through a staging slot, moved into place with `copy_l1`.
  - **In-place view (native-style):** extension_band now covers any growth inside the input's exact tile grid, as ttnn.pad does. That includes the last tile column, done in rmw mode (read, patch, write back) and rank 1. bfloat8_b never takes the view, as natively.
  - **No program:** all padding zero returns the input; a zero-volume output returns a fresh tensor.
  - **Reused / added.** Reused: the tile reader/writer pair, the cursors, the knobs, the fill-page doubling and the program cache. Added: the N-dim walker, `patch_tile` / `make_fill_page` helpers (shared by the tile writer and the band writer), the rows kernel pair, and the band rmw mode.
- Accuracy achieved: bit-exact (PCC 1.0, relative RMS 0) against torch on every non-bf8b case of `test_g6_pad_ttnn_calls.py` (101 cases) and the 63 production scenarios. bfloat8_b is within ttnn's own tolerance (rtol 0.05, atol 0.025–0.03).
- Golden test progress: 88/88 (63 production cells and the loose cases, including the 5 refusal cases: the height-sharded input still raises, through the same shard-fit error as stock).
- ttnn's own tests through the shim (`-p tests.ttnn.unit_tests.operations.g6_pad.g6_pad_shim`): 0 refusals.

  Counts per chunk:
  - test_pad.py, test_pad_tile: 324/324.
  - test_pad.py, the other non-codegen tests: 344 passed, 2 failed.
  - test_pad.py codegen tests, test_pad_subcoregrids.py and test_fold_op.py: 293 passed, 5 failed.
  - nightly test_pad_universal_input.py and test_pad_codegen_routing.py: 200 passed, 22 failed.

  Every failure asserts a native internal or compares against a native result that is not torch's. g6_pad matches torch in each one:
  - **Program-cache counts of native's codegen routing:** `auto routed ... to codegen`, `forced codegen compiled new programs`, and `auto_keeps_execution_controls` (sub_core_grids).
  - **bf8b nonzero-value cache count:** `assert 1 == 3`. Native runs 3 programs (typecast, pad, typecast); the single-dispatch rule gives 1.
  - **Strict xfail XPASS:** native's single-core row-major front padding is wrong (#56323); g6_pad is right.
  - **Goldens from native outputs that differ from torch:**
    - bfloat8_b with a nonzero value: native leaves 0 in the input's tile-padding columns.
    - Input padded past the tile grid: native leaves stale 7.0.
    - fp32 single-core value packing (#54223).
- Production A/B against stock (real-time program profiler, second call; `test_g6_pad_vs_stock.py`; Tracy tools are not in this build): **no case ties or loses**. Every one of the 63 scenarios is faster than stock:
  - g6/stock is 0.10–0.49 on every extension and new-storage TILE case.
  - RM: 0.86–0.95 (cases 260/263/264/265, about 1.2 vs 1.35 µs).
  - p1 (case 266): 26.6–26.9 vs 29.3–29.7 µs (0.91). Refinement 3 measured 26.8.
- Finding (perf, vs this op's own earlier Tracy numbers; the instrument differs, so treat as indicative):
  - Extension cases are faster: p2 11.9 → 11.4 µs, p3 5.0 → 4.4, p4 9.8 → 9.4, `[1,3844,1536]` 1.97 → 1.52. The band writer's fill page is now NoC-grown.
  - Small new-storage cases read 0.1–0.35 µs higher: case 63 2.67 → 2.75, `[1,1,196,196]` 2.24 → 2.44, RM `[5,8192]` 2.05 → 2.40, RM `[5,3,2560]` 1.40 → 1.65. Plausible causes: the larger kernel binaries (N-dim walker, page-split row units) and the extra staging CB on 1–2 µs kernels. Not isolated, because the pre-refinement code cannot be rebuilt for a same-instrument A/B. Next lever: a CT fast path for page == row with lw == 0 in the rows kernels, and dropping the staging CB when no piece can be misaligned.
- Issues encountered:
  - The golden conftest's `_strict_no_native_fallback` fixture read `module.NATIVE_FALLBACK`. That fixture (only that fixture) was removed from `eval/golden_tests/g6_pad/conftest.py` and from the unit conftest; nothing else in the golden suite changed.
  - Sharded inputs are read through TensorAccessor rather than a zero-copy shard CB. A pad changes the shard geometry, so a core's local input shard is generally not its output block.
  - Behaviour outside ttnn's tests:
    - A zero-volume input padded to a non-empty output is refused (ValueError).
    - An input padded past its tile grid takes new storage instead of the view.
- Tests added:
  - `test_g6_pad_ttnn_calls.py`: 103 call forms. Metadata (shape, padded shape, dtype, layout, memory config, view vs new storage) must match ttnn.pad; values must match torch; refusals must match.
  - `g6_pad_shim.py`: pytest plugin that swaps ttnn.pad for g6_pad and counts refusals.
  - `test_g6_pad_vs_stock.py`: production A/B.

## Refinement 9 — the 7 ttnn pad tests that still fail with g6_pad (no call is refused any more)
- Date: 2026-12-03
- What was done: ran the 7 tests in `ttnn_unit_test_failures.txt` with the shim (`-p tests.ttnn.unit_tests.operations.g6_pad.g6_pad_shim`). g6_pad answers all 15 calls (0 refusals). A probe then compared each call's output with torch and with `pad_force_native`. No kernel or host code changed: every g6_pad output already equals torch. Each of the 7 fails only on an assertion that needs native's output or native's routing. The two tests the queue read as wrong values are not wrong values:
  - The 1.5-vs-pad-value report came from `..._on_native[single_core]`, not from the RM test. In that test, g6_pad writes the exact 1.5 and native's single-core fp32 pad writes 1.5019 (#54223).
  - The ATOL 7.0 came from `test_pad_codegen_declines_input_padded_past_tile_grid`, where native's golden keeps stale 7.0 tile padding.

  Per test, the assertion a replacement op cannot satisfy:
  - `test_pad_rm_small_to_large_width[...(49290, 0)...use_multicore=False]`: `[XPASS(strict)]`. The case is a strict `xfail(raises=AssertionError)` for native's #56323 (single-core RM writes the padding after the data). g6_pad matches torch (`torch.equal` True; native False), so the case can only "pass" with wrong output.
  - `test_pad_with_program_cache[TILE-BFLOAT8_B-value=1-...n=16]`: `assert device.cache_entries_counter.total == expected_cache_entries` gives `assert 1 == 3`. Native runs 3 programs (typecast, pad, typecast). The one-native-dispatch rule allows 1, and g6_pad compiles 1 and hits it on the second iteration. The value check (`assert_allclose`, rtol 0.05 / atol 0.025) passes on both iterations; max diff vs torch is 0.0078, and every pad element is exactly 1.
  - `test_pad_auto_routes_to_codegen[falcon7b_decode_c]` (`assert 3 == 2`) and `[hw_partial_fp32]` (`assert 5 == 3`): `assert device.num_program_cache_entries() == entries_after_auto, "forced codegen compiled new programs, so auto did not run the codegen ones"`. The two earlier assertions pass: torch equality, and auto adds a program. This last one needs `ttnn._ttnn.operations.data_movement.pad_force_codegen` (native's internal codegen entry) to hit a program-cache entry created by the auto call, which only native's own codegen program can provide.
  - `test_pad_codegen_auto_keeps_execution_controls_on_native[single_core]`: `assert torch.equal(output, expected)` where `expected = _pad_force_native(..., use_multicore=False)`. Native's single-core fp32 writes 1.5019 for 1.5 (#54223). g6_pad matches torch, so it can only match this golden by copying the native bug. The test's next assertion (no new cache entry) is unsatisfiable as well.
  - `test_pad_codegen_auto_keeps_execution_controls_on_native[sub_core_grids]`: `assert device.num_program_cache_entries() == entries_before, "auto routed a pad with an execution control to codegen"` gives `3 == 2`. The values match native and torch. After warming only native's program, the test requires the call to add no program. Any op with its own device program adds one entry.
  - `test_pad_codegen_declines_input_padded_past_tile_grid`: `assert_tensors_equal(golden, output)` with `golden = _pad_force_native(...)` gives `Max ATOL Delta: 7.0`. Native leaves the input's stale 7.0 tile padding in the output where torch has 0; g6_pad matches torch. The test then also asserts no new cache entry (native routing).
- Accuracy achieved: bit-exact against torch (PCC 1.0, RMS 0) on all 9 forms of `test_g6_pad_r9_failing_ttnn_forms`. That includes bfloat8_b [16,3,224,224] with value 0 and 1, against the quantised input.
- Golden test progress: not re-run, because no op code changed. The unit slice `-k r9` passes 9/9.
- Issues encountered: the queue's reading of the two "value" tests was wrong (see above). The shim with `ttnn.pad` switched to g6_pad still reports 7 failed, and all 7 are native-internal assertions.
- Tests added: `test_g6_pad_ttnn_calls.py::test_g6_pad_r9_failing_ttnn_forms`, 9 cases: RM front pad 49290 single-core and multicore; bf8b TILE value 1 and 0; fp32 hw_partial with single_core, sub_core_grids and auto; falcon7b_decode_c; and an input padded past its tile grid. Each case checks values against torch and checks that two calls leave exactly one program-cache entry.

## Refinement 10 — make the 6 ttnn tests pass that still fail with g6_pad (they pin ttnn.pad's own behaviour)
- Date: 2026-12-03
- What was done: ran the 7 tests in `ttnn_unit_test_failures.txt` with the shim (`-p tests.ttnn.unit_tests.operations.g6_pad.g6_pad_shim`). For the investigation only, a probe compared g6_pad's output bits with native's (`pad_force_native`). Three native quirks were found and are now reproduced bit for bit, each one gated so that the default multicore path keeps torch's semantics:
  1. **`use_multicore=False`, ROW_MAJOR** (#56323): every low padding amount is written after the data, on every dim and for bf16 and fp32 alike. g6_pad turns the pairs into `(0, low + high)` (`single_core_quirks`).
  2. **`use_multicore=False`, float32** (#54223): whole fill pages (ROW_MAJOR rows, and TILE tiles outside the input's tile grid) hold bf16(`c`) (RNE) twice per 32-bit element, e.g. 1.5 → `0x3FC03FC0` = 1.5019. The edge patches inside the input's partial tiles, and the in-place extension band, keep the exact float32 `c`, as native does.
     - Kernel delta: the new_storage_tiles writer takes a `cb_patch_tile` CT arg and a `patch_bits` RT arg (index 5; the two_segments RT args moved to 6..8).
     - By default `cb_patch_tile == cb_fill_tile` and `patch_bits == fill_bits`, so the schedule is unchanged. Only the quirk with an edge patch allocates a second one-tile page, `cb_patch_tile` (index 6, ledger row added).
     - The cache key carries the quirk flag.
     - int32, uint32 and bf16 single-core output is not affected (verified equal to native).
  3. **TILE input padded past its tile grid** (tile-aligned logical H/W, padded shape holding more tiles): every tile of the padded grid is a source tile copied whole, stale tile padding included (`_padded_past_grid` → `in_ext` = padded tiles). Native raises for the non-aligned variants, so those keep torch semantics.

  Reused: the `make_plan` / `select_regime` / descriptor-cache path, the writer's `make_fill_page` and `patch_tile`, and the walker (`in_ext` only). Added: `single_core_quirks`, `_padded_past_grid`, the `cb_patch_tile` / `patch_bits` slot.
- Result with the shim: `test_pad_rm_small_to_large_width[...(49290, 0)...use_multicore=False]` now passes (XFAIL as the test's strict xfail expects). `[single_core]` and `test_pad_codegen_declines_input_padded_past_tile_grid` now pass their value assertions against native's golden.
- **Blocked, listed for the owner.** Each of the 6 remaining tests fails only on a program-cache count that needs native's own programs. Every test's value assertions pass.
  - Why no legitimate change helps:
    - g6_pad's single program adds exactly one entry and hits it on the next call.
    - The only cache controls an op could reach are `clear_program_cache`, `disable_and_clear_program_cache` (which also drops native's warmed entries, so the counts still differ) and `ProgramDescriptor.custom_program_hash`. Colliding with native's hash would make one op run the other's program: faking, not routing.
  - The tests (device times are from the real-time program profiler, second call):
    1. `test_pad_with_program_cache[layout=Layout.TILE-dtype=DataType.BFLOAT8_B-value=1-padding=((0, 1), (0, 32), (0, 32))-...-n=16]`: `assert device.cache_entries_counter.total == expected_cache_entries` gives `1 == 3`.
       - It needs 3 programs (typecast, pad, typecast). That breaks the one-dispatch rule.
       - Cost: native's 3 programs take 91.4 µs on `[16,3,224,224]` bf8b; g6_pad's 1 program takes 21.3 µs. A 3-program g6_pad would be about +70 µs (4.3×) on this scenario.
    2. `test_pad_auto_routes_to_codegen[falcon7b_decode_c]` (`3 == 2`) and `[hw_partial_fp32]` (`5 == 3`): `assert device.num_program_cache_entries() == entries_after_auto, "forced codegen compiled new programs, so auto did not run the codegen ones"`.
       - The forced native codegen entry can only hit a cache entry that native's codegen created itself.
       - No cost figure: it is not reachable by any op other than native's codegen.
    3. `test_pad_codegen_auto_keeps_execution_controls_on_native[single_core]` and `[sub_core_grids]`: `assert device.num_program_cache_entries() == entries_before, "auto routed a pad with an execution control to codegen"` gives `3 == 2`.
       - The values now equal native's golden for both.
       - Passing needs the call to add no cache entry after only native's program was warmed, i.e. to run native's program. Running it uncached is not possible without clearing native's entries.
       - g6_pad on this form: 3.2 µs single-core vs native's 17.3 µs.
    4. `test_pad_codegen_declines_input_padded_past_tile_grid`: `assert device.num_program_cache_entries() == entries_before, "auto routed the over-padded input to codegen"` gives `2 == 1`. The value assertion (`assert_tensors_equal(golden, output)`) passes now. Same reason as item 3.
- Accuracy achieved: bit-exact. The default (multicore) path still matches torch on every golden and unit case. The quirk forms are bit-exact against native on 11 pinned forms.
- Golden test progress: slices `-k float32` 13/13 and `-k non_aligned` 83/83 pass. The g6_pad unit directory passes 331/331 (+2 skipped).
- ttnn suites with the shim:
  - `test_pad.py`: 700 passed, 7 xfailed, 6 failed (the 6 above); 1532 calls, 0 refused.
  - `test_pad_subcoregrids.py`: 58/58.
- A/B against stock (63 production scenarios, `test_g6_pad_vs_stock.py`): no tie or loss; the worst ratio is 0.93 (case 265). p1 is 27.6 vs 29.9 µs. The quirks only touch `use_multicore=False` calls and over-padded inputs, which are not production scenarios.
- Issues encountered: native's single-core float32 fill is not uniform: partial input tiles get the exact value and new tiles the bf16 pair. That needed the second patch page.
- Tests added:
  - `test_g6_pad_ttnn_calls.py::test_g6_pad_r10_native_quirks`: 11 forms, bit-exact against native's verification entry, called as a reference by the test only.
  - `test_g6_pad_r9_failing_ttnn_forms`: references updated to the quirk semantics (`_r10_reference`).

## Refinement 11 — g6_pad: bfloat8_b TILE pad compiles the three programs ttnn's test counts
- Date: 2026-12-04
- What was done:
  - **Scenario check first.** No production scenario of the campaign pads a bfloat8_b tensor: `feature_spec.py` (`SCENARIOS`, `INPUTS`) has no bfloat8_b. So the change was allowed.
  - **Which forms use three programs, and why.**
    - A bfloat8_b TILE input (bfloat8_b is always TILE) padded with a nonzero `value` runs three g6_pad programs: cast bf8b→bf16, the bfloat16 pad, cast bf16→bf8b.
    - That is ttnn.pad's own form, and `test_pad_with_program_cache` asserts `cache_entries_counter.total == 3` for it. The owner lifted the one-program rule for this form.
    - With `value == 0` the test expects 1 entry on this arch (codegen pads the block-float tiles directly), so g6_pad keeps its single direct program there.
    - Every other dtype and layout is unchanged: one program.
    - No native op is called.
  - Each program is cached in `_CACHE` and in the device program cache, and is hit by every later call.
  - Knob `bf8b_round_trip` (default 1). Setting it to 0 brings back the one-program bf8b path (21.6 µs).
  - Reused: `g6_pad_reader.cpp` / `g6_pad_writer.cpp` (identity walk, no fill or patch, writer on a new `cb_cast_out`), `_new_storage_assignment` / `_blocking` / `_rt_args` / `_program`, the plan knobs (block, depth, bank stagger), the `_CACHE` + RT-arg patch scheme, and the bf16 pad itself (a recursive `g6_pad` call with the resolved output memory config).
  - Added: `g6_pad_typecast_compute.cpp`, a `compute_kernel_lib::copy` chain where unpack/pack in the CB formats is the cast. Also `build_typecast_descriptor`, `make_typecast_plan`, `_typecast` and `_bf8b_round_trip`.
- Accuracy achieved:
  - `[16,3,224,224]`: bit-exact against the quantised input plus the pad (tile-aligned, so the round trip is lossless).
  - Partly padded face rows (`[1,1,45,70]`, `[2,3,64,96]` L1, rank-2 `[18,13]` through the bf16 view) are within rtol 0.05 / atol 0.05. Re-quantisation to a shared exponent, as native does.
- Golden test progress: not affected (the golden suite has no bfloat8_b cell; no shared path changed for other dtypes).
- ttnn tests with the shim:
  - `test_pad_with_program_cache`: 8/8 pass, including `[TILE-BFLOAT8_B-value=1]`, which was `1 == 3` before.
  - `test_pad.py -k "BFLOAT8 or bfloat8"`: 100 passed; 221 calls, 0 refused.
  - That test is removed from `ttnn_unit_test_failures.txt`; 6 tests remain there.
- Perf (real-time program profiler, second-and-later calls, `[16,3,224,224]` bf8b, value 1):

  | Path | Total (µs) | Per program (µs) |
  |---|---|---|
  | stock ttnn.pad | 84.7 | 21.0 / 33.4 / 30.1 |
  | g6_pad round trip | 85.9 | 20.4 / 35.8 / 29.7 |
  | g6_pad direct (knob 0) | 21.6 | one program |

  The round trip is +1.4%, on the noise band. Its casts tie or beat stock's; its bf16 pad stage is 2.4 µs slower. This is not a production scenario, and the 63 production scenarios are unaffected (no bf8b, code path unchanged).
- Issues encountered: the Tracy wrapper is not available in this build, so device times were taken with the real-time program profiler, as in Refinements 4 and 10.
- Tests added:
  - `test_g6_pad_bf8b_round_trip.py`: 4 shapes × knob 0/1. It checks the 3 vs 1 program count across two calls and correctness against the quantised input, and that value 0 stays at one program.
  - `test_g6_pad_ttnn_calls.py::test_g6_pad_r9_failing_ttnn_forms` now expects 3 programs for the bf8b value≠0 form.
