# Changelog: g6_sharded_to_interleaved

## Phase 0 — Core Implementation
- **Date**: 2026-11-28
- **What was done**: Initial implementation via incremental pipeline (planner → implementer → verifier).
  - Regime `owner_writes`: one writer kernel (BRISC/NoC1) per shard-grid core walks its resident shard rectangle and issues one `noc_async_write_page` per tile to `first_page + r*C + c`, then one `noc_async_write_barrier`. The shard is read through the zero-copy `cb_input_shard` (`cb_descriptor_from_sharded_tensor`). The slot stride is the full `shard_col_tiles`.
  - Shard ↔ core order comes from `ttnn.corerange_to_cores(grid, row_wise=…)`. Grid cores with no shard exit immediately.
  - Knobs (`Knobs`, single source of truth): `blocks_per_shard = 1`, `writer_lanes = 1`.
  - Program cache keyed on shape / dtype / scheme / shard spec / buffer / knobs, with `custom_program_hash`. `last_plan()` and `roles()` cover BB-08 and BB-21; zones `S2I_STORE_BLOCK` / `S2I_DRAIN`.
- **SUPPORTED at Phase 0**: dtype=[bfloat16], layout=[TILE], in_scheme=[width_sharded], buffer=[dram]; EXCLUSIONS none
- **Accuracy achieved**: bit-exact. PCC=1.000000, max_abs_err=0, rel_rms_err=0, max ULP=0, 0 bit mismatches. Measured on 4 cases (p2 and p1, each on its production and other shard spec; p1 pre-claim with SUPPORTED widened) via `test_g6_sharded_to_interleaved_precision_baseline.py`.
- **Golden suite at Phase 0**: 13 / 17 cells passing (13 supported_pass, 4 xfail_expected, 0 supported_fail / xpass_drift / xfail_wrong_mode), per `verifier_report.json`
- **Perf baseline** (Blackhole, kernel ns median of calls 3–12; replay ns/op over 50 × 16-call trace):

  | Case | Kernel ns | Replay ns/op |
  |------|-----------|--------------|
  | p2 → DRAM, 1 lane | 1429.5 | ≈ 2820 |
  | p2 → DRAM, 2 lanes | 1319 | ≈ 2948 |
  | p1 → L1, 1 lane | 1939 | ≈ 5957 |
  | p1 → L1, 2 lanes | 1564.5 | ≈ 6168 |

- **Issues encountered**: no drift and no kernel defect. Verifier fixes:
  - the tile-edge literal in `validate()` was routed through the descriptor's `TILE`;
  - three stale test files left by an earlier interrupted run were deleted (they imported non-existent APIs and broke collection);
  - the ledger got a note on the knobs' 0 B L1 cost.
- **Tests added**: test_g6_sharded_to_interleaved.py (planner), test_g6_sharded_to_interleaved_trace_replay.py, test_g6_sharded_to_interleaved_precision_baseline.py, test_g6_sharded_to_interleaved_perf.py

## Refinement 1 — Claim the Panoptic production contract: bfloat8_b, height_sharded, L1 output
- Date: 2026-11-28
- What was done: Widened `SUPPORTED` to equal TARGET: dtype += bfloat8_b, in_scheme += height_sharded, buffer += l1. EXCLUSIONS stays `[]`. No kernel or descriptor change: the owner-writes path already moves raw page bytes (`buffer_page_size()` = 1088 B for bf8b, shared exponents copied verbatim), computes the shard origin on the host for either scheme, and takes the output buffer type from `TensorAccessorArgs(output)`. The input is still consumed through the zero-copy `cb_input_shard`.
  - Reused: the whole Phase 0 owner_writes path. Added: three SUPPORTED values.
  - Tests: removed the `monkeypatch` SUPPORTED widening (and the now-unused `op_module` / `sys` imports) from `test_..._precision_baseline.py` and `test_..._perf.py`. The acceptance helper `_assert_bits_equal` hard-coded `torch.bfloat16`, but bf8b's `to_torch` decodes to `torch.float32`, so it now bit-compares at the returned width (int16 or int32 view).
- Accuracy achieved: bit-exact. PCC=1.000000, relative RMS=0, max ULP=0, 0 bit mismatches on p2_production and p2_other_spec ((1,5120) bf16 width → DRAM) and on p1_production and p1_other_spec ((1,128,256,32) bf8b height → L1).
- Golden test progress: 17/17 passing (was 13 supported_pass + 4 xfail_expected).
- Issues encountered: the acceptance test's dtype assertion only accepted bf16 (a test-side bug, not an op defect).
- Tests added: none new. Unit acceptance file: 7 passed, 0 xfailed (the file has 7 cases; the "8 passed" in Done-when assumed one more). Precision baseline: 4/4 bit-exact. Perf eager: 4/4 exact.

## Refinement 2 — Speed up the perf-flagged profile: kernel-side write issue
- Date: 2026-11-28
- What was done: Three new `Knobs`, single source of truth, all in the cache key and `last_plan()`. Each is trivial by default (the Phase 0 plan):
  - `bank_stagger` (catalog `bank_stagger`): each lane's slot walk starts at the host-derived `start_slot = (first_page // num_output_banks) % lane_slots` (new RT arg 6) and wraps. On p1, pages 10k..10k+9 meant the 103 cores hit only 11 of the 110 L1 banks at each step; with the stagger they hit 103 distinct banks.
  - `dual_noc`: the lane's kernel runs in `DM_DYNAMIC_NOC` and alternates its page writes between its own NoC and the other one, then drains both. One RISC uses both NoCs' links without a second kernel instance.
  - `lane_nocs` (catalog `noc_placement`): explicit NoC per lane through `DataMovementConfigDescriptor`; the default `(1, 0)` matches the old Writer/Reader configs.
  - Host predicate `select_knobs(buffer_type, num_pages)`: an L1 output with ≥ `L1_OUTPUT_MIN_PAGES` (512) pages uses `L1_OUTPUT_KNOBS = Knobs(bank_stagger=True, dual_noc=True)`, everything else uses `DEFAULT_KNOBS`. `_knobs=None` (the default) means auto.
  - Reused: the single owner-writes kernel and descriptor. Added: a rotated walk (one division per lane), a dual-NoC CT switch, one RT arg, the predicate.
- Perf (Blackhole, kernel ns median of calls 3–12; replay ns/op over 50 × 16-call trace):

  | Case | Plan | Kernel ns | Replay ns/op |
  |------|------|-----------|--------------|
  | p1 bf8b → L1 (flagged) | before (Phase 0) | 1939–1960 | 5952–5960 |
  | p1 | **auto = dual_noc + stagger** | **1297–1307** | **5883–5887** |
  | p1 | lanes2 / lanes2+stagger / dual / stagger / NoC0 | 1570 / 1390 / 1710 / 2067 / 2397 | — |
  | p2 bf16 → DRAM (guard) | auto = default | 1442–1487 (noise vs 1429.5) | 2819–2822 |
  | p2 → L1 (guard) | auto = default | 992–1002 | 2782–2787 |

  The bottleneck was NoC congestion, not RISC issue cost. With one lane the issue zone took 1198 cycles p50 (2215 max) against 292 uncontended. Under the new plan the per-core end spread is tight (max 1821 vs 2812 cycles) and the remaining time is evenly spread NoC/bank throughput (~98 cycles/write) plus ~230 cycles of launch skew. On DRAM outputs, NoC0 / dual hurt (NoC0 doubles p2), and dual on p2 → L1 is a flat kernel and +1.5% replay; both stay on the Phase 0 plan.
- Accuracy achieved: bit-exact (PCC=1.0, relative RMS=0) on p1 production / other spec and p2 → DRAM / → L1, under every knob variant in the perf harness.
- Golden test progress: 17/17 passing.
- Issues encountered: the Tracy capture tool crashes intermittently (exit 3, no .tracy); re-run. `probes/zone_timeline.py` had stale zone names (fixed).
- Tests added: `test_g6_sharded_to_interleaved_plan_selection` (3 cases) in the acceptance file; perf harness gains an `auto` plan, the lever variants and a p2 → L1 guard case.

## Refinement 3 — Speed up the perf-flagged profile: per-call dispatch / launch cost
- Date: 2026-11-28
- What was done: new knob `Knobs.derive_core_args` (single source `DERIVE_CORE_ARGS`, on in both auto plans: `AUTO_DEFAULT_KNOBS` and `L1_OUTPUT_KNOBS`; part of the cache key and `last_plan()`). With it the writer kernel gets **no per-core RT args** (was 7 per core).
  - Each core derives its shard index k from `get_absolute_logical_x/y()` and the shard grid's ranges `[num_ranges, (x0, y0, x1, y1, k_base)*]`, sent as common RT args (multicast, cached with the build; only `out_addr` is patched per call). Ranges are walked row- or column-wise per orientation.
  - It then computes on device what the host used to send: the shard rectangle (ragged last shard clamped), `first_page`, the `bank_stagger` start slot `(first_page / num_banks) % slots`, and the `blocks_per_shard` split. The new CT args are `derive_core_args, height, shard_row_tiles, tensor_row_tiles, num_shards, num_banks, blocks_per_shard, bank_stagger, row_wise`, appended after the TensorAccessor args. The per-core branch is `if constexpr`-eliminated, so the binary stays small.
  - Host guard `_derived_ranges`: it falls back to per-core RT args when `writer_lanes=2` or when the coordinate → k formula does not reproduce the `corerange_to_cores` order (e.g. overlapping ranges).
  - Reused: the single owner-writes kernel, walk and store loop unchanged; same descriptor. Added: a derived-geometry prologue in the kernel, `_derived_ranges`, one knob.
- Perf (Blackhole; kernel ns = median of eager calls 3–12; replay = 50 × 16-call trace):

  | Case | Plan | Kernel ns | FW ns | Replay ns/op |
  |------|------|-----------|-------|--------------|
  | p1 bf8b → L1 (flagged) | R2 (dual+stagger, per-core args) | 1306 | 2267 | 5885–5886 |
  | p1 | **auto (+derive_core_args)** | **1285.5** | 2253.5 | **2593–2601** |
  | p2 bf16 → DRAM | R2 default | 1464.5 | 2011 | 2860 |
  | p2 | **auto** | 1455 | 1993 | **2102–2108** |
  | p2 → L1 | R2 default | 994.5 | 1558 | 2816–2859 |
  | p2 → L1 | **auto** | 991 | 1531.5 | **1624–1631** |

  Per-call cost was dominated by the per-core unique RT-arg writes, which scale with the core count. Replay now sits ≈ FW duration + ~350 ns. What remains is the kernel, launch skew and FW launch/teardown.
- Accuracy achieved: bit-exact (PCC=1.0, relative RMS=0) on every unit case (row/column-major, short last shard, multi-range grids, width/height, DRAM/L1), in both derived and per-core modes.
- Golden test progress: 17/17 passing.
- Issues encountered: `run_safe_pytest.sh --profile` breaks on `-k` expressions with parentheses (the shell splits them in the tracy wrapper); pass explicit test IDs instead.
- Tests added: the acceptance test asserts `last_plan()["derive_core_args"]` on every case and bit-compares against the per-core path (`_knobs=Knobs()`). The perf harness gains `derived` / `dual_stagger_derived` variants.

## ttnn call signature and native fallback (2026-12-03)
- **Date**: 2026-12-03
- **What was done**: `g6_sharded_to_interleaved` now takes every call form ttnn.sharded_to_interleaved takes (same positional and keyword arguments). The generated entry point is kept as `_g6_sharded_to_interleaved_strict`; the public `g6_sharded_to_interleaved` wraps it.
  - A call the op cannot take (refused before any program is built: dtype, layout, rank, placement or an argument this op does not have) runs ttnn's own `sharded_to_interleaved` and returns what ttnn returns, so the op never takes fewer calls than ttnn. `FALLBACK_CALLS` counts them; `NATIVE_FALLBACK = False` gives back the strict contract (a refusal raises). The golden suites and the unit tests of this op set it to False (conftest fixture `_strict_no_native_fallback`).
  - The signature helpers are named `_sig_refuse` / `_sig_same_placement`, so they cannot shadow an op's own `_refuse`.
- **Tests**: golden and unit suites unchanged in what they check (strict contract); ttnn's own unit tests run against the op through a shim: see the group 6 notes.

## Refinement 4 — g6_sharded_to_interleaved answers every ttnn.sharded_to_interleaved call itself (no native fallback)
- Date: 2026-12-03
- What was done:
  - **Native fallback removed.** The public `g6_sharded_to_interleaved(input_tensor, memory_config=None, output_dtype=None)` is the strict entry point: `NATIVE_FALLBACK`, `FALLBACK_CALLS` and every `ttnn.sharded_to_interleaved` call are gone, and so is the `_strict_no_native_fallback` fixture in both conftests (unit + golden). `memory_config` defaults to DRAM interleaved; `output_dtype` works positionally or by keyword, as ttnn's does.
  - **One writer walk for every layout and scheme** (Reused: the owner-writes kernel, its zero-copy `cb_input_shard`, the knobs and the derive-core-args path. Added: a *unit* abstraction plus a row-major segment write). A unit is a tile (TILE) or a stick and element (ROW_MAJOR). Each shard (i, j) is a clamped rectangle (row0, col0, rows, cols).
    - TILE writes one full page per unit.
    - ROW_MAJOR writes one contiguous segment per shard row, `cols*elem` bytes at byte offset `col0*elem` into output page `row0 + r`. The interleaved page is the logical row, so the shard-width padding is dropped exactly as ttnn drops it (`noc_async_write_page(page, acc, src, seg_bytes, dst_offset)`, with the accessor on the output's *aligned* page size).
    - The schemes differ only in how a core finds (i, j). Height and width use the k-th core of the grid walk, as before. Block uses the core's offset in the single-range grid, with shard row i along y for ROW_MAJOR orientation and along x for COL_MAJOR (verified against native, including the oob case whose grid has spare columns).
  - **FLOAT32** (and any other dtype) is a page-size change only. SUPPORTED now covers bf16, bf8b, bf4b, fp32, uint8/16/32 and int32, on TILE and ROW_MAJOR, height/width/block sharded.
  - **output_dtype conversion** (TILE): new compute kernel `g6_sharded_to_interleaved_convert.cpp`. It runs one `compute_kernel_lib::copy` block operation over the resident shard into a new CB `cb_converted`, which holds the shard in the output format. The writer pushes `cb_input_shard` once at launch and stores each slot as soon as it is packed (a streamed wait per slot).
    - Bit-exactness against ttnn depends on the DEST format: a bf16 output needs an fp16b DEST, because ttnn's result is the *truncated* fp32→bf16 value and an fp32 DEST would round to nearest. Every other output packs from fp32 DEST (`_convert_fp32_dest`).
  - **Two writer lanes derived on device.** `derive_core_args` now also covers `writer_lanes=2`: each kernel instance (CT `lane`) takes its `_lane_rects` half on device, so it still needs no per-core RT args.
  - **New plan `ROW_MAJOR_KNOBS` = two lanes + derive** for ROW_MAJOR inputs. The RM store is bound by per-write issue cost (one small segment per row), so the second RISC nearly halves it. `dual_noc` (part of the L1 plan) *hurts* RM: group_norm → L1 took 15.0 µs with it vs 8.9 µs on one plain lane.
  - The TILE plans are unchanged (p1/p2 auto plans: same knobs, same kernel path under `if constexpr`).
- Accuracy achieved: exact (bit-identical to `ttnn.sharded_to_interleaved` on values, shape, padded shape, dtype, layout and memory config) on every replayed call form; PCC=1.0, relative RMS=0.
- Golden test progress: 6/6 `test_op` cells (2 production + 4 new: RM height wide-shard → DRAM, RM block column-major 8x8 → L1, FP32 width → DRAM, TILE block → DRAM) + 15/15 loose/regression. TARGET widened with dtype `float32`, layout `ROW_MAJOR`, in_scheme `block_sharded`; helpers learn `block_sharded`, float32 and the layout-aware output contract (an RM output's padded shape equals its logical shape).
- ttnn's own unit tests via the shim (`g6_s2i_shim.py`, `-p tests.ttnn.unit_tests.operations.g6_sharded_to_interleaved.g6_s2i_shim`):
  - Files: test_sharded_to_interleaved_oob, test_core::test_bh_alignment_i2s, test_matmul_fp32_partials_reload, test_concatenate_heads, test_group_norm::test_group_norm_with_block_sharded_v2_8x8_grid and test_experimental.
  - Result: 82 passed, 34 skipped, **0 refusals**.
  - Not exercised on this board: test_comparison_mode_context's s2i case needs fast-runtime-mode off, and test_tilize_with_val_padding's sharded case is `skip_for_blackhole`. Both call forms are replayed in the new unit test instead.
- Perf A/B against stock (device kernel ns, in-process device profiler, median of 10 calls; Tracy tools are not built in this checkout):
  - Production scenarios (TILE plans untouched), kernel g6 vs native:
    - p1: 1279.5 vs 2019.5.
    - p2 → DRAM: 1453 vs 1496.5.
    - p2 → L1: 988.5 vs 1009 (median of 3 runs).
  - Production trace replay (ns/op) is unchanged from Refinement 3: p1 2594–2624, p2 2110–2167, p2 → L1 1626–1702.
  - New paths, kernel g6 vs native:
    - RM height 320x32 on 16 cores: 966 vs 1507.
    - RM 5280x16 on 1 core: 78.7 µs vs 172.5 µs.
    - RM wide-shard: 915 vs 1465.
    - RM block group_norm 2048x640 → L1: 4764 vs 9833.
    - RM block 8192x320: 17.6 µs vs 38.1 µs.
    - TILE block: 1496 vs 1540.
    - fp32 width 1280 tiles: 17.9 µs vs 18.2 µs.
    - Convert fp32 → bf8b (4 tiles, 1 core): 1009.5 vs 1009.
    - Convert bf16 → fp32 block: 5536 vs 6187.
  - **Ties** (within noise): TILE height bf16 5632x256 on 22 cores (10784 vs 10775), fp32 width (−1.5%), TILE block (−3%) and the 4-tile convert. **Losses**: none.
  - Before the two levers above, the first cut lost on RM block → L1 (1.54×) and on the 4-tile convert (+9%). The two-lane derived RM plan and the streamed convert wait fixed both.
- Issues encountered:
  - The shim's call count is twice the number of calls, because the up-front precompile collect pass also runs the test bodies.
  - A TILE input whose padded shape exceeds the tile-rounded logical shape is refused, as is a ROW_MAJOR width/block shard narrower than the row whose width is not a multiple of 16 B. No ttnn test makes either call. The output is allocated from the logical shape, and a sub-16-byte segment offset is not NoC-aligned.
- Tests added:
  - `test_g6_sharded_to_interleaved_ttnn_calls.py` (36 cases) replays every call form against `ttnn.sharded_to_interleaved`.
  - `g6_s2i_shim.py` is the pytest plugin that runs ttnn's tests through the op and counts refusals.
  - Golden INPUTS gained 4 cells.
