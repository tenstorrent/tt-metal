# SP.1: ds41 sparse_sdpa onto main's sparse_sdpa @ 05a10441d31

OWNER 2026-12-14: port our sparse_sdpa changes onto main's latest sparse_sdpa (#67681, #67925, #68789, #68547 and the
cleanups that touch the files), keeping every DS41 delta.

## Method

1. `git archive` of `ttnn/cpp/ttnn/operations/transformer/sdpa` at the base d8954a394ca and at main 05a10441d31, each
   through fork_op's mechanical copy (`rewrite` + `isolate_namespaces("bringup::ds41")` + `fix_relative_includes`,
   as DS.3; DS41-559). The base copy equals the fork byte for byte on every file the fork did not change, so the
   3-way merge base is exact.
2. `git merge-file` per file (ours = the fork, base, theirs = main): 2 clean, 9 with conflicts. Resolved by taking
   main's file and porting each fork delta onto it by hand (scripts in /tmp/sp1, not kept).
3. Namespace fix: main's new `sparse_sdpa::tuning` kept un-nested (DS41-563). clang-format 19.1.4 on the result.

## Delta table

| Piece | Main took over (now main's code in the fork) | Stays in the fork (why) |
|---|---|---|
| K gather | dual-NoC gather with requests as a struct (`gather_request::Message`), the first Q fetch split between reader and writer, trid ring depths in `sparse_sdpa_tuning.hpp` | ROW_BFP4 record gathers (`gather_bfp4_records`: one DRAM read a record into a scratch, two local copies), bfloat8_b window records / blocks (`gather_bfp4_rows`, `gather_bfp8_window_blocks`); a `window` word in the request struct picks the tensor (DS41's row records and window; KV_WINDOW) |
| Index rows | `count_valid_keys`, the control message | `[window k_chunk | top-k]` lists: two sentinel tails, WINDOW_VALID in the control message, the window chunk's mask (the model's window region) |
| Compute | QK / softmax / PV / SALAD batched over DEST columns, exp on MATH when one query group fits DEST, the sink-free normalize packed straight from DEST, `blocked_matmul_and_pack_at` / `qk_field` at an explicit fidelity, BF16 output | the unpacker conversion of row records to bfloat4_b / bfloat8_b tiles (`row_bfp4_unpack`, `row_bfp4_to_tiles`); the K CB chosen per chunk: UNPACK from it, MATH with cb_k_in's geometry (DS41-562); MT.1's tilize include (ds41/common/kernel_lib) |
| KV staging (#67925 / #68547) | taken whole: runs for scaled-FP8 interleaved kv (main's rule) | not enabled for ROW_BFP4 / ROW_BFP8 / KV_WINDOW: measured below (hot picks, DS41-564) |
| Split-K | main's plan (split-K first, then the ring) | the fork options keep the whole-token split (the window chunk's own tail; DS41's calls also carry a sink, which excludes split-K in main) |
| Program key | main's plan words (k_slabs, stage_pages, block_shift; 0 for the fork's formats) | max_grid, the window's memory config / dtype / row width; kv_lanes' lane map (unless kv_lane_map_runtime) |
| Host API | main's validation (alignments from the op's device, BF16 output) | ROW_BFP4 / ROW_BFP8 / kv_window validation, `max_grid` (`sparse_sdpa_worker_grid`), the `kv_lanes` device op (`sparse_sdpa_lanes_device_operation.*`, unchanged) |
| Runtime args | main's common args (+ KV_ROWS), refreshed on a cache hit | the window's address right after the fixed common args, refreshed on a hit; each device's kv re-bound to its lane by the lanes override (no program per position or layout) |
| Precision options | - | DROPPED: high_precision, fp32_output, fp32_scores, bf16_probs (no caller since FIX.8; main rewrote the softmax / normalize code they patched) and their fork test |

## Probe (F340)

Op level: `tests/perf/test_sp1_sdpa_probe.py` (mesh only, 8x4 Galaxy, 64 heads x 256 queries a chip = an 8192 chunk,
k_chunk 128, scale 1, the sink, the model's attention compute config, max_grid 11 x 10; device time a call, real-time
profiler, slowest chip, 20 calls). A C++ change cannot be switched inside one process, so the committed fork was built
and run in its own process (git stash of the fork, ./build_metal.sh), the same file, SP1_SIDE=old; chip 0's outputs
compared byte for byte across the sides.

| case | committed fork ms | main-synced ms | change | output |
|---|---:|---:|---:|---|
| ROW_BFP4 + bf16 window, 32768 history rows (131k) | 0.4295 | 0.4162 (0.4147 first run) | -3.1 % | bit-identical |
| ROW_BFP4 + bf16 window, 261120 rows (1M) | 0.4302 | 0.4125 (0.4130) | -4.1 % | bit-identical |
| kv_lanes, 4 lanes, runtime map, 131k | 0.4249 | 0.4109 (0.4107) | -3.3 % | bit-identical |
| kv_lanes, 4 lanes, runtime map, 1M | 0.4259 | 0.4122 (0.4114) | -3.2 % | bit-identical |
| window-only, BF16 region, TOPK 128 | 0.1984 | 0.1954 (0.1956) | -1.5 % | bit-identical |
| hot131k: every top-k pick in one 1024-row block | - | 0.4012 | -3.6 % vs random picks | - |

rel L2 vs a float32 golden on the stored values (8 query rows, every head): 0.0172 / 0.0167 / 0.0174 / 0.0173 /
0.0240, the same on both sides. Deterministic (two calls, the same bytes) on both.

KV staging on the row records (the task: "make it work with our row records, or keep our path for that format and say
why, measured"): our path kept. hot131k is the best case any staging of hot blocks could reach (every pick in one
block): 3.6 % below random picks, before staging's own sample / plan / copy (main's cost model: 2.5 us a 1K-row copy,
the plan on core 0 on the critical path). The call is per-query bound (DS41-378: ~47 us a query + ~21.6 us a 128-key
chunk, 3 queries on the busiest core), not gather bound, so staging cannot pay here (DS41-564).

Model level: `tests/perf/test_wd1_chunk_time.py` (layers 0-20, DECODER_SKIP=decode, the gate's packed env, 4x2k steady,
WD1_PROF=2), both sides measured in this task (one load each):

| cell | wall off -> on | device off -> on | builds after warm-up |
|---|---|---|---|
| 4x2k steady @ 131,072 | 87.8 -> 88.2 | 79.28 -> 79.26 | 0 / 0 |
| 4x2k steady @ 1,024,000 | 104.1 -> 104.1 | 96.69 -> 96.01 | 0 / 0 |

Expected on 21 layers: ~-0.3 ms device (19 compressed-layer calls x ~0.015 ms); measured flat at 131k, -0.7 ms at 1M;
walls flat (within noise). Verdict pays (results/probes/SP.1.json): the same outputs, less device time a call, no
launch or program added.

## Gate

`gate SP.1 --check`: **PASS**, every unit (test_no_rebuild, test_packed_walls x 4 cases, test_skip_positions,
test_served_isolation, test_determinism, test_chunk8192_reference, test_packed_fast_tier, test_packed_deep_sweep);
determinism_max_abs_diff 0.0; isolation reach (F339) met by test_packed_fast_tier / test_packed_deep_sweep /
test_served_isolation. Accuracy: 305 of the 306 err / top5 / determinism metrics are bit-identical to MG.2's (the one
that differs, determinism_s, is a duration); err_final_hidden_c8192 from0 0.1387470026021835, last 0.13377364837023156
(= MG.1 / MG.2). 0 program builds after warm-up on every cell (no_rebuild_pass, b2b and resumed new programs 0/0).

Ladder side by side (before = MG.2's gate on the same merged tree; MG.1 measured only 4x2k @ 1M: 106.8 b2b / 95.74
device). b2b wall ms, steady device ms, resumed wall ms, new programs b2b / resumed:

| cell | b2b wall MG.2 -> SP.1 | device MG.2 -> SP.1 | resumed wall MG.2 -> SP.1 | new programs |
|---|---|---|---|---|
| 1x8k @ 51,200 | 85.7 -> 84.9 (-0.8) | 76.63 -> 76.55 (-0.1) | 85.4 -> 85.4 (+0.0) | 0/0 -> 0/0 |
| 1x8k @ 131,072 | 85.6 -> 85.9 (+0.3) | 78.98 -> 77.76 (-1.2) | 86.9 -> 87.6 (+0.7) | 0/0 -> 0/0 |
| 1x8k @ 262,144 | 90.6 -> 90.5 (-0.1) | 82.07 -> 82.51 (+0.4) | 91.9 -> 91.6 (-0.3) | 0/0 -> 0/0 |
| 1x8k @ 1,024,000 | 104.0 -> 104.8 (+0.8) | 94.61 -> 95.10 (+0.5) | 103.7 -> 104.4 (+0.7) | 0/0 -> 0/0 |
| 4x2k @ 51,200 | 89.5 -> 89.7 (+0.2) | 77.47 -> 76.55 (-0.9) | 88.5 -> 88.9 (+0.4) | 0/0 -> 0/0 |
| 4x2k @ 131,072 | 89.6 -> 88.5 (-1.1) | 78.55 -> 77.93 (-0.6) | 88.6 -> 87.7 (-0.9) | 0/0 -> 0/0 |
| 4x2k @ 262,144 | 94.1 -> 94.4 (+0.3) | 83.87 -> 84.24 (+0.4) | 93.2 -> 94.2 (+1.0) | 0/0 -> 0/0 |
| 4x2k @ 1,024,000 | 108.2 -> 108.0 (-0.2) | 96.15 -> 95.54 (-0.6) | 105.4 -> 105.1 (-0.3) | 0/0 -> 0/0 |
| 4x1792s @ 51,200 | 90.0 -> 90.1 (+0.1) | 78.07 -> 77.81 (-0.3) | 90.1 -> 89.1 (-1.0) | 0/0 -> 0/0 |
| 4x1792s @ 131,072 | 89.1 -> 88.9 (-0.2) | 78.78 -> 78.19 (-0.6) | 88.6 -> 88.3 (-0.3) | 0/0 -> 0/0 |
| 4x1792s @ 262,144 | 94.6 -> 93.7 (-0.9) | 82.90 -> 82.69 (-0.2) | 92.4 -> 92.5 (+0.1) | 0/0 -> 0/0 |
| 4x1792s @ 1,024,000 | 109.9 -> 109.4 (-0.5) | 97.32 -> 96.84 (-0.5) | 107.7 -> 107.2 (-0.5) | 0/0 -> 0/0 |
| 8x1k @ 51,200 | 92.3 -> 92.5 (+0.2) | 80.02 -> 79.62 (-0.4) | 91.5 -> 90.8 (-0.7) | 0/0 -> 0/0 |
| 8x1k @ 131,072 | 92.3 -> 90.9 (-1.4) | 79.30 -> 78.87 (-0.4) | 89.0 -> 90.9 (+1.9) | 0/0 -> 0/0 |
| 8x1k @ 262,144 | 95.2 -> 94.6 (-0.6) | 85.45 -> 84.15 (-1.3) | 93.8 -> 94.5 (+0.7) | 0/0 -> 0/0 |
| 8x1k @ 1,024,000 | 114.0 -> 113.4 (-0.6) | 102.08 -> 102.45 (+0.4) | 113.3 -> 113.2 (-0.1) | 0/0 -> 0/0 |

Device time -0.34 ms a chunk on average over the 16 cells (12 of 16 lower; expected ~-0.3 on the 21 executed layers
from the op probe), inside the ladder's +-1 ms noise per cell; walls within noise. The change is a code sync whose
gain is per call (-3 to -4 % of each compressed layer's sparse_sdpa) with bit-identical outputs.

## Non-model changes

None: every change is under ttnn/ttnn/bringup/ds41, ttnn/ttnn/bringup/INDEX.md and models/demos/deepseek_v41_flash_d_p
(results/NONMODEL_inventory.md unchanged).
