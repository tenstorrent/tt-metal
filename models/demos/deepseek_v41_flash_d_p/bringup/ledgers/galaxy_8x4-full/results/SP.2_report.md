# SP.2: ds41 sparse_sdpa = main's sparse_sdpa + a thin diff; ROW_BFP4 records inside main's KV staging

OWNER 2026-12-14 (agent rule 24): the fork = main's sparse_sdpa @ 05a10441d31 plus small deltas, every DS41 feature an
extension of main's own path. (1) ROW_BFP4 / ROW_BFP8 records as another KV format of main's gather and KV-staging
machinery, main's planner and cost model deciding per call; (2) kv_window, kv_lanes (incl. kv_lane_map_runtime),
max_grid and the sink on main's structure as options; (3) main's callers' programs unchanged.

## What changed (this task, vs SP.1's committed fork)

| Change | Files | Lines |
|---|---|---|
| ROW_BFP4 record gather reads a pick inside a staged block from its staged copy (main's `KvStage::staged_row` / `slot_src`), the rest from DRAM, as main's `trid_ring_gather_staged`; a record = a kv page = a staged slot | dataflow/sparse_sdpa_gather.hpp, sparse_sdpa_writer.cpp, sparse_sdpa_reader.cpp | +20 -7 (gather 18/5, writer 2/2) |
| Main's sampler reads the top-k part of a `[window | top-k]` list (`window_keys`: the window part indexes kv_window, not kv) | sparse_sdpa_reader.cpp | +9 -3 (with its gather call) |
| Main's plan stages any kv gathered row by row from its pages: `OpDims::stage_row_bytes` (scaled FP8 = main's packed page; ROW_BFP4 = the 320 B record page), the reader / writer `PACKED_ROW_BYTES` slot carries it; main's K FIFO depth sweep stays scaled-FP8 only (ROW_BFP4 has one fixed FIFO) | device/sparse_sdpa_program_factory.cpp | +12 -6 |
| `max_grid` left the device op (params, hash, `sparse_sdpa_worker_grid`): the host API cuts main's `sub_core_grids` (or the first sub-device's cores) to the rectangle and passes it as `sub_core_grids`: the same program | sparse_sdpa.cpp, device/sparse_sdpa_device_operation{.cpp,.hpp,_types.hpp} | net -15 with D6 below (device op 9 / 32, host API 31 / 6) |
| `kv_staging` (default True = main's plan; False: no staging, any format): the A/B switch, model Setting SDPA_KV_STAGING (on) | device/..._types.hpp, sparse_sdpa{.cpp,.hpp}, sdpa_nanobind.cpp (6 / 2), select_plan; tt/settings.py (10), tt/packed_onecall.py (1), tt/attention.py (1) | about +20 |
| README (`## How to call`, `## Used by`, the staging contract), CHANGELOG, INDEX.md; DS41-562 cut to 597 chars (SP.1 review items) | README.md, CHANGELOG.md, INDEX.md, known_issues.md | docs |

Main's callers (rule 24 (3)): with `kv_staging` at its default and no fork option, `stage_row_bytes` equals main's
`packed_page_bytes` for scaled FP8 and 0 for BF16 / FP8_E4M3 (main returns before staging for them), the reader / writer
get the same `PACKED_ROW_BYTES`, `window_keys` is 0 (the same `sample_picks<topk>(idx_ptr)`), the K FIFO sweep is main's:
the same compile-time args, defines and kernels. The program hash lost max_grid's two words (max_grid is now in
worker_core_grid, already hashed).

## The diff vs main (the upstream PR's shape)

Main = `git archive 05a10441d31 ttnn/cpp/ttnn/operations/transformer/sdpa` through fork_op's mechanical copy
(rewrite + isolate_namespaces + fix_relative_includes, `::bringup::ds41` nesting mapped back as DS41-559, the kernel
namespace `sparse_sdpa::tuning` un-nested as DS41-563, clang-format 19.1.4). Lines added / removed per file (the fork's
files; main's other SDPA ops are not in the fork):

| File | + | - | Deltas |
|---|---:|---:|---|
| device/kernels/compute/sparse_sdpa_compute.cpp | 204 | 20 | D1 unpacker conversion of row records, D2 K CB chosen per chunk, D4 window mask, D9 tilize include |
| device/kernels/dataflow/sparse_sdpa_gather.hpp | 126 | 0 | D3 record gathers (staged via main's KvStage) |
| device/kernels/dataflow/sparse_sdpa_reader.cpp | 184 | 4 | D3, D4, D5 (sampler's window_keys) |
| device/kernels/dataflow/sparse_sdpa_writer.cpp | 55 | 2 | D3, D4 |
| device/kernels/sparse_sdpa_common.hpp | 70 | 3 | D1 record geometry, D4 control / request words, CT / common arg counts |
| device/sparse_sdpa_program_factory.cpp | 128 | 14 | D1 CBs / args / defines, D4 window accessor, D5 stage_row_bytes, D6, D7 split-K off for fork options |
| device/sparse_sdpa_device_operation.cpp | 91 | 11 | D1 / D4 validation, window hash fields |
| device/sparse_sdpa_device_operation{.hpp,_types.hpp} | 17 | 4 | D1 format predicates, D4 kv_window, D6 kv_staging |
| device/sparse_sdpa_lanes_device_operation.{cpp,hpp} (new) | 223 | 0 | D8 kv_lanes: a wrapper device op over main's factory |
| sparse_sdpa.cpp / sparse_sdpa.hpp | 98 | 4 | D6, D8 dispatch, D10 max_grid -> sub_core_grids |
| sdpa_nanobind.cpp | 29 | 1210 | the fork's options' bindings; -1210 = main's other SDPA ops' bindings, not in the fork (DS.3) |
| compute_streaming.hpp, sdpa_streaming_qktv.hpp | 3 | 3 | none: namespace nesting of the mechanical copy |

One line per delta (what, why, measured effect):
- D1 ROW_BFP4 / ROW_BFP8 kv formats (enum values, validation, record geometry, CBs, the unpacker turning a gathered
  row-major block into bfloat4_b / bfloat8_b tiles): the reference's 4-bit compressed / 8-bit window caches stored at
  their width; FIX.8: +2.6 % a call at 0 vs BF16, table DRAM 2570 -> 817 MiB a chip at 1M.
- D2 K CB chosen per chunk (UNPACK from the runtime CB, MATH with cb_k_in's geometry, `in1_unpack_cb` / `k_rt`): one
  call reads bf16 window tiles and bfloat4_b top-k tiles; bit-identical (DS41-562).
- D3 record gathers: one read a 320 B record into a scratch + two local copies (exponents in their 64 B phase, values)
  - a record lands in two places of the unpacker's block, which main's one-destination row gather cannot express
  (two DRAM reads a row measured slower: a 32 B read costs nearly a row's values); bfloat8_b window records / 32-row
  blocks the same way. Staged picks come from main's KvStage (this task).
- D4 kv_window + `[window k_chunk | top-k]` lists (WINDOW_VALID in the control message, a `window` word in main's gather
  request, the window chunk's own sentinel tail and mask, the window's accessor / address after the fixed args), and
  KV_WINDOW (BF16): the model's window rows live apart from the compressed history; bit-identical to one table.
- D5 KV staging for the records (`stage_row_bytes`, the sampler's `window_keys`): this task; measured below.
- D6 `kv_staging` (A/B switch, default main's behaviour): may be dropped upstream.
- D7 split-K off for the fork options (one condition): their window chunk's own tail has no split-K merge.
- D8 kv_lanes / kv_lane_of_chip / kv_lane_map_runtime: a wrapper device op calling main's factory with each device's
  lane tensor (PB.3A / PB.9G packed prefill): one program a device, the lane map a runtime value.
- D9 the compute kernel includes ds41/common/kernel_lib/tilize_helpers.hpp (MT.1, self-contained model PR): same code.
- D10 max_grid: main's sub_core_grids cut to a rectangle in the host API (FIX.15, the Galaxy's 110-core matmul cap).
- The sink: main's (`attention_sink`), no delta.

## Probe (F340)

### Op level, synthetic picks (tests/perf/test_sp2_sdpa_probe.py: SP.1's cases and data, both sides one process)

8x4, 64 heads x 256 queries a chip, k_chunk 128, [window 128 | top-k 512], sink, max_grid 11 x 10, the model's
attention compute config; device ms a call (real-time profiler, slowest chip, 20 calls).

| case | SP.1 committed | kv_staging off | on | on vs off | plan (emulated): staged / blocks, picks inside |
|---|---:|---:|---:|---:|---|
| c131k (random picks, 32768 rows) | 0.4162 | 0.4171 | 0.4302 | +3.1 % | 17 / 32, 53 % |
| c1m (random, 261120 rows) | 0.4125 | 0.4129 | 0.4463 | +8.1 % | 22 / 255, 8.7 % |
| lanes131k (4 lanes, runtime map) | 0.4109 | 0.4092 | 0.4299 | +5.1 % | 23 / 32, 72 % |
| lanes1m | 0.4122 | 0.4092 | 0.4454 | +8.8 % | 20 / 255, 7.9 % |
| win (window-only BF16, not staged) | 0.1954 | 0.1949 | 0.1947 | -0.1 % | - |
| hot131k (every pick in rows 0-1023) | 0.4012 | 0.3997 | 0.4119 | +3.1 % | 1 / 32, 100 % |

Outputs: off == on byte for byte, and == SP.1's saved committed outputs (/tmp/sp1/probe/new.pt) on every case; rel L2
vs float32 0.0172 / 0.0167 / 0.0174 / 0.0173 / 0.0240 / 0.0166 (= SP.1). Off = SP.1 in time (within +-0.7 %).
On synthetic picks spread over a dense table the call is per-query bound (DS41-378), and main's staging (sample, plan,
copy, two 110-core barriers) only adds: even 100 % hits (hot131k) +3 %.

### Real picks (tests/perf/test_sp2_model_probe.py: layers 0-2, the gate's packed env, one load)

Layer 2's sdpa_lanes call captured inside a real 4x2k chunk (q, the 4 lane history buffers of 532480-row capacity,
the index, the window), per chip:

| position | distinct 1024-row blocks a chip | main's plan (emulated): staged blocks a chip | picks inside (median, range) | op alone off -> on | in the chunk off -> on |
|---|---|---|---|---|---|
| 131,072 | 8-17 | 2-4 | 50.3 % (50.0-50.6) | 0.6613 -> 0.5136 ms (-22 %) | 0.5679 -> 0.4414 ms (-22 %) |
| 1,024,000 | 11-20 | 1-8 | 49.9 % (12.4-75.1) | 0.6617 -> 0.6232 ms (-6 %) | 0.5665 -> 0.5444 ms (-4 %) |

"In the chunk": the op's programs in a profiler section around the call during real chunks (3 runs a side). Staging
engages on every chip. The real call is 0.57-0.66 ms against 0.41 on the synthetic table: the model's picks cluster in
few blocks of the owner-strided lane buffers and the call is DRAM-bank bound there; staging the hot blocks in L1
removes that (DS41-567). DS41-564 (SP.1: "staging cannot pay") came from synthetic picks and is contradicted.

### Model level (same load, 10 rounds a cell, sides in a seeded random order)

| cell (layers 0-2, 2 changed calls a chunk) | sync wall off -> on (median) | device end stamp off -> on | paired median on - off | layers differing | builds after warm-up |
|---|---|---|---|---|---|
| 4x2k steady @ 131,072 | 16.70 -> 16.81 | 16.51 -> 16.58 | -0.11 ms | 0 / 3 | 0 |
| 4x2k steady @ 1,024,000 | 25.20 -> 24.99 | 24.86 -> 24.66 | -0.15 ms | 0 / 3 | 0 |
| 1x8k steady @ 131,072 | 15.89 -> 15.81 | 15.62 -> 15.55 | -0.05 ms | 0 / 3 | 0 |

The round-to-round drift (+-0.8 ms) is larger than the 2-call effect (0.25 / 0.04 ms expected from the in-chunk op
times); expected on the ladder's 19 compressed calls: about -2.4 ms device a chunk at 131k, -0.4 ms at 1M.
Verdict pays (results/probes/SP.2.json).

## Gate

`gate SP.2 --check`: **PASS**, every unit (test_no_rebuild, test_packed_walls x 4 cases, test_skip_positions,
test_served_isolation, test_determinism, test_chunk8192_reference, test_packed_fast_tier, test_packed_deep_sweep;
4633 s); determinism_max_abs_diff 0.0; isolation reach (F339) met by test_packed_fast_tier / test_packed_deep_sweep /
test_served_isolation (3 changed functions). Accuracy: all 297 err / top5 / determinism metrics equal MO.2's (the
committed code) bit for bit; vs SP.1, 294 equal and the 3 that differ are MO.2's recorded output change
(err_state_topk_idx L28 / L32 / L36, DS41-566), not this task. err_final_hidden_c8192 from0 0.1387470026021835, last
0.13377364837023156 (= SP.1 = MO.2). 0 program builds after warm-up on every cell.

Ladder (SDPA_KV_STAGING=on, the default). b2b wall ms vs SP.1; steady device ms vs SP.1 / MO.2 (the committed code,
measured after SP.1); resumed wall ms vs SP.1; new programs b2b / resumed:

| cell | b2b wall SP.1 -> SP.2 | device SP.1 / MO.2 -> SP.2 (vs SP.1 / vs MO.2) | resumed wall SP.1 -> SP.2 | new programs |
|---|---|---|---|---|
| 1x8k @ 51,200 | 84.9 -> 85.7 (+0.8) | 76.55 / 76.12 -> 74.92 (-1.63 / -1.20) | 85.4 -> 84.6 (-0.8) | 0/0 |
| 1x8k @ 131,072 | 85.9 -> 85.7 (-0.2) | 77.76 / 78.54 -> 77.91 (+0.15 / -0.63) | 87.6 -> 86.7 (-0.9) | 0/0 |
| 1x8k @ 262,144 | 90.5 -> 90.4 (-0.1) | 82.51 / 82.00 -> 82.17 (-0.34 / +0.17) | 91.6 -> 91.3 (-0.3) | 0/0 |
| 1x8k @ 1,024,000 | 104.8 -> 104.7 (-0.1) | 95.10 / 94.20 -> 95.24 (+0.14 / +1.04) | 104.4 -> 103.7 (-0.7) | 0/0 |
| 4x2k @ 51,200 | 89.7 -> 90.7 (+1.0) | 76.55 / 76.51 -> 75.22 (-1.33 / -1.29) | 88.9 -> 87.7 (-1.2) | 0/0 |
| 4x2k @ 131,072 | 88.5 -> 88.5 (+0.0) | 77.93 / 77.66 -> 76.75 (-1.18 / -0.91) | 87.7 -> 87.9 (+0.2) | 0/0 |
| 4x2k @ 262,144 | 94.4 -> 94.0 (-0.4) | 84.24 / 83.82 -> 82.16 (-2.08 / -1.66) | 94.2 -> 92.6 (-1.6) | 0/0 |
| 4x2k @ 1,024,000 | 108.0 -> 108.6 (+0.6) | 95.54 / 95.82 -> 95.17 (-0.37 / -0.65) | 105.1 -> 106.2 (+1.1) | 0/0 |
| 4x1792s @ 51,200 | 90.1 -> 89.3 (-0.8) | 77.81 / 77.17 -> 75.77 (-2.04 / -1.40) | 89.1 -> 88.1 (-1.0) | 0/0 |
| 4x1792s @ 131,072 | 88.9 -> 88.0 (-0.9) | 78.19 / 78.15 -> 77.31 (-0.88 / -0.84) | 88.3 -> 87.6 (-0.7) | 0/0 |
| 4x1792s @ 262,144 | 93.7 -> 94.0 (+0.3) | 82.69 / 83.94 -> 81.87 (-0.82 / -2.07) | 92.5 -> 92.2 (-0.3) | 0/0 |
| 4x1792s @ 1,024,000 | 109.4 -> 109.6 (+0.2) | 96.84 / 96.88 -> 96.32 (-0.52 / -0.56) | 107.2 -> 107.5 (+0.3) | 0/0 |
| 8x1k @ 51,200 | 92.5 -> 90.7 (-1.8) | 79.62 / 78.88 -> 77.45 (-2.17 / -1.43) | 90.8 -> 89.7 (-1.1) | 0/0 |
| 8x1k @ 131,072 | 90.9 -> 89.1 (-1.8) | 78.87 / 79.73 -> 77.99 (-0.88 / -1.74) | 90.9 -> 87.7 (-3.2) | 0/0 |
| 8x1k @ 262,144 | 94.6 -> 93.5 (-1.1) | 84.15 / 85.21 -> 83.22 (-0.93 / -1.99) | 94.5 -> 91.6 (-2.9) | 0/0 |
| 8x1k @ 1,024,000 | 113.4 -> 113.0 (-0.4) | 102.45 / 101.80 -> 101.00 (-1.45 / -0.80) | 113.2 -> 113.1 (-0.1) | 0/0 |

Device time -1.02 ms a chunk on average vs SP.1 (14 of 16 cells lower), -1.00 vs MO.2 (14 of 16). Against the probe's
projection (layer 2's in-chunk gain times 19 compressed calls: ~-2.4 ms at 131k, ~-0.4 ms at 1M) the packed cells give
-0.8 to -1.7 at 131k (less: layer 2's picks need not stand for layers 3-20) and -0.6 to -0.8 at 1M (more), and -1.3 to
-1.4 at 51k. Walls stay within the ladder's +-1 ms noise per cell (mean vs SP.1: b2b -0.29 ms, 10 of 16 lower; resumed -0.83 ms, 13 of 16 lower). The 1x8k cells
move least and in both directions (vs MO.2: -1.2 at 51k, +1.0 at 1M): their compressed attention does not go through
sdpa_lanes (the probe captured none there).

## Non-model changes

None: every change is under ttnn/ttnn/bringup/ds41, ttnn/ttnn/bringup/INDEX.md and models/demos/deepseek_v41_flash_d_p
(results/NONMODEL_inventory.md unchanged).

## Open

- SDPA_KV_STAGING is read per call but is not in bringup/hooks.batch_call_settings (outside SP.2's paths): a held model
  keeps its load's value unless a test switches it (packed_common.switch); add it there for one-load A/Bs.
- Main's cost model (GLM-tuned, rows not bytes, no compute bound) stages on spread picks where it costs 3-9 %; the
  model's picks are clustered, so it pays there. A byte-aware copy cost or a per-call "gather share" input would let
  the planner skip the spread case; a main-side change, not made here.
