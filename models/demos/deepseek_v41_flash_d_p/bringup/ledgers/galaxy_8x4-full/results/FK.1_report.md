# FK.1: every other ds41 fork of a main op = main @ 05a10441d31 + a thin diff

OWNER 2026-12-14 (agent rule 24): a fork of a main op is main's files at the branch's merged main (`05a10441d31`,
through fork_op.py's mechanical rewrite only) plus small, separable deltas, so the ops can be mainlined one by one.
IX.4 (indexer_score, topk_large_indices), SP.1 (sparse_sdpa) and MO.2 (moe_block) did this for their forks; FK.1 does
the rest.

## Step 1: every ds41 fork and its main source

| Fork (ttnn/ttnn/bringup/ds41/) | Main source | Synced to (before FK.1) | Main commits since, up to 05a10441d31 | FK.1 |
|---|---|---|---|---|
| embedding | ttnn/cpp/ttnn/operations/embedding | d8954a394ca (P1.5b) | none | already main @ 05a10441d31 + deltas; diff below |
| rotary_embedding_indexed | .../experimental/deepseek_prefill/rotary_embedding_indexed | d8954a394ca | none | already main @ 05a10441d31 + deltas; diff below |
| update_padded_kv_cache | .../experimental/deepseek_prefill/update_padded_kv_cache | d8954a394ca (P1.5a) | 7ec0a2f5ed7 (#67064, GLM-5.4 prefill: shared headers, UINT8 rows into FP8, read_padded_kv_cache) | **synced** |
| high_bw_all_gather | .../experimental/high_bw_all_gather | 31ede48ef96 (a model_bringup commit; main content = its merge base d8954a394ca, the path untouched on the branch) | 24f9e630fc0 (#66944), 0ca592301f0 (#67595), 8da6bb446b4 (#68624) | **synced** |
| indexer_score, topk_large_indices | experimental indexer_score / topk_large_indices | 05a10441d31 (IX.4) | - | done by IX.4 |
| sparse_sdpa | transformer/sdpa (sparse) | 05a10441d31 (SP.1) | - | done by SP.1 |
| moe_block | experimental/moe_block | 05a10441d31 (MO.2) | - | done by MO.2 (MoE not touched, owner) |

Own ops, no main source (out of scope; none of these paths exists on main @ 05a10441d31 under ttnn/cpp/ttnn/operations):
rms_norm (codegen drop-in for ttnn.rms_norm, not a copy of main's normalization/rmsnorm), fabric_reduce_scatter (from
`mstaletovic/mimo-v2-dp` examples, not on main), grouped_matmul (DS41's NC.1 native op), mhc_pre, mhc_post (codegen),
bfp_pack, ckv_bfp4_rows, pack_fp8_rows, unpack_fp8_rows, pair_pool, block_gather, block_keys, block_max_bf16,
gather_engine, chunk_program, layer_send (DS41-made). `common/` (kernel_lib copies, MT.1) and `host/` (Python helpers)
are not ops.

Method (as IX.4, DS41-559): main @ `d8954a394ca` (base) and @ `05a10441d31` (theirs) through fork_op.py's rewrite
(rewrite + isolate_namespaces + fix_relative_includes, no records; /tmp/fk1/tools/mkcopy.py), base diffed against the
committed fork first (= the fork's deltas), then `git merge-file` per file (ours = the committed fork).

## update_padded_kv_cache: main @ 05a10441d31 + deltas

Merge: 1 conflict (writer kernel: main moved `local_cache_offset` into cache_dataflow_helpers.hpp, the fork's PF.4
targets loop re-indented the same block). Resolved: the fork's loop kept, its two calls now main's shared
`kv_cache_dataflow::local_cache_offset` (the same function, moved). Everything else merged cleanly. Taken from main:
the shared headers (kv_cache_linearization.hpp, kv_cache_metadata.hpp, chip_table_mesh_workload.hpp), the UINT8-rows
plain copy into an FP8 cache, and `read_padded_kv_cache` (device op, kernel, binding; carried unchanged so the folder
stays main + deltas; DS41 does not call it). Its unqualified `chip_lookup_table` / `chip_mapping_hash` needed the same
copy-only qualification the fork's update op has (DS41-419).

Diff vs main @ 05a10441d31 (mechanical rewrite; tests, README, CHANGELOG aside), +514 -218 (whitespace-insensitive
+358 -61: the PF.4 loop re-indents the reader / writer bodies):

| File | + | - | -w + / - |
|---|---:|---:|---:|
| device/update_padded_kv_cache_device_operation.cpp | 155 | 18 | 155 / 18 |
| device/update_padded_kv_cache_device_operation.hpp | 13 | 1 | 13 / 1 |
| update_padded_kv_cache.cpp | 61 | 4 | 61 / 4 |
| update_padded_kv_cache.hpp | 28 | 2 | 28 / 2 |
| update_padded_kv_cache_nanobind.cpp | 50 | 4 | 50 / 4 |
| device/kernels/dataflow/writer_update_padded_kv_cache.cpp | 111 | 96 | 24 / 9 |
| device/kernels/dataflow/reader_update_padded_kv_cache.cpp | 93 | 80 | 21 / 8 |
| device/read_padded_kv_cache_device_operation.cpp | 3 | 2 | 3 / 2 |
| CMakeLists.txt | 3 | 13 | 3 / 13 |

- U1 row-granular stripes (DS41-116): on the ROW_MAJOR copy path a chip's stripe and the cache depth need only be
  whole rows (8x4 ratio-2 TP-dedup caches: 80-row stripes at chunk 5120). Measured: the stock op refuses the shape.
- U2 `max_grid` (FIX.15): the work split inside a rectangle (a gather-hide region). Measured: same bytes (probe).
- U3 the tensor form's input row window (`input_row_offset` / `input_rows`) also with `tp_axis` (PB.GAP).
- U4 option targets `update_padded_kv_cache_targets` (PF.4): n windowed writes in one program, values runtime args;
  PK.1: one call instead of one per segment and role (~25-50 us of host enqueue each).
- C1 copy-only (not for upstream): main's experimental names (`pack_scaled_fp8_kv_cache` in the kernels,
  `chip_lookup_table` / `chip_mapping_hash` in both device ops) kept fully qualified (the rewrite moves them into the
  fork's namespace); CMake line wrapping (the rewritten, shorter target names reformatted by the hooks).

## high_bw_all_gather: main @ 05a10441d31 + deltas

Merge: conflicts in 8 files, all where main's #68624 and the fork's PF.2 extended the same lists: main's
`gathered_active_below` (a new hashed param, geometry common-arg word 8, every kernel returns before its fence on an
inactive chunk) vs the fork's `output_rank_stride` (word 8 too). Resolved: main keeps word 8, the fork's word moves to
9 (factory geometry block 10 words, `read_chip_shard_geometry` reads `kFirstArg + 9`); #66944's placement rewrite (each
rank places its own chips' link workers, the ranks swap records; one host: the same placement) taken, the fork's
`send_noc` placement NoC carried in main's GatherPlan (`placement_noc`, read by main's placement lambda, whose capture
list stays main's). The fork's "cleaned to DS41's calls" Python / C++ entry point is
dropped: main's full API again (trace-safe metadata tensors, `full_mesh_outer_axis`, `gathered_active_below`) plus the
two fork options at the end, so the API diff is additions only.

Diff vs main @ 05a10441d31, +158 -49 (whitespace-insensitive +141 -32):

| File | + | - |
|---|---:|---:|
| device/high_bw_all_gather_device_operation.cpp | 75 | 22 |
| device/high_bw_all_gather_fabric_factory.cpp | 36 | 14 |
| device/high_bw_all_gather_device_operation.hpp | 9 | 2 |
| device/high_bw_all_gather_device_operation_types.hpp | 9 | 0 |
| high_bw_all_gather_nanobind.cpp | 12 | 1 |
| high_bw_all_gather.cpp | 6 | 2 |
| high_bw_all_gather.hpp | 5 | 5 |
| device/kernels/fabric/fabric_all_gather_chunk_walk.hpp | 4 | 2 |
| device/kernels/fabric/fabric_all_gather_common.hpp | 2 | 1 |

- H1 `send_noc` (NB.1): senders / local-copy writers on NoC0 or NoC1 (default 1 = main), readers on the other,
  link workers placed by the senders' NoC; hashed. Measured (probe, gather sub-device = grid column 11): records 2176
  rows 0.390 -> 0.187 ms a call, 8192 rows 1.354 -> 0.515 ms (NoC1 -> NoC0).
- H2 `output_rank_stride` (PF.2): rank r's slot at r x stride in a longer output (common-arg word 9, a runtime value);
  sparse_sdpa 0.70 -> 0.557 ms a layer at 51,200 with owner slots of R + 256 rows (tests/perf/test_pf2_sdpa_capacity.py).
- C2 copy-only: the source header's `ttnn::experimental` using-alias deleted (DS41-338).

## embedding: main @ 05a10441d31 + deltas (no main change since d8954a394ca)

Diff vs main @ 05a10441d31: +306 -1278, of which -1100 are main's code the fork removed (DS.2):
- E1 `max_grid` (FIX.15): an interleaved output's work split inside a rectangle; hashed.
- E2 server order (NC.9; `server_start` / `server_valid` / `clamp_max`): every mesh row's ids in the server's order in,
  each chip embeds its own natural-order rows (the fused program's reader; values are runtime args); replaces
  tt/page_copy.IdsReorder's kernel and ids tensor.
- E3 kernel_lib copy (MT.1): tilize_chunked.cpp includes ds41/common/kernel_lib/tilize_helpers.hpp (the branch's
  kernel_lib differs from main's; same code).
- R1 removed (DS.2, not for upstream): main's `runtime_rows` (its factory, 3 kernels, the custom program hash) and
  the tilized-indices program (TILE ids): no DS41 call.

## rotary_embedding_indexed: main @ 05a10441d31 + deltas (no main change since d8954a394ca)

Diff vs main @ 05a10441d31: +1039 -176:
- O1 `output_tensor` (P.16): the caller's buffer; 69.1 -> 50.8 us host a call (8x4, 136 calls a chunk).
- O2 `max_grid`: inside a gather-hide region's sub-device.
- O3 chain mode (P.22; `input_heads`, ROW_MAJOR input / `output_layout`, `output_dtype` bf8 / bf4, `group_heads`): a
  second device op in the folder (device/rope_chain_device_operation.*, kernels/chain/, ~900 lines) that folds split /
  layout / concat / cast around the RoPE, bit-identical to the unfused chain; warm wall 273.8 -> 250.1 ms (P.22). It is
  a separate program, not an option of main's program: the upstream shape is its own PR (a new op next to main's).
- O4 kernel_lib copy (MT.1) in compute_rope_chain.cpp.
- R2 removed (DS.2, not for upstream): main's `row_major_output` and the up_front_compile guard.

Not done here (the owner's word): restoring the removed main code (R1, R2) would make embedding / rotary pure
additions vs main (the literal "main's files + deltas"); DS.2 removed it under the cleaning rule and IX.4 kept the same
kind of removal. read_padded_kv_cache, by contrast, is carried (a new main op in the folder: keeping it is a zero diff).

## Step 2: probe (F340)

Only update_padded_kv_cache and high_bw_all_gather change bytes or programs (embedding / rotary: no file changed).
A C++ fork cannot switch in one process, so the two sides are two builds of the forks, each run on the resident
runner: committed = HEAD's two folders, rebased = FK.1's.

### (a) Op level: tests/perf/test_fk1_probe.py (8x4, mesh only)

The model's call forms: update_padded_kv_cache = test_upkv_resync.py's served-cache cases at chunks 8192 / 5120 (window
KV TP-dedup scalar, index keys, compressed KV ratio 2 metadata path, (slot, layer) slabs), max_grid 11 x 10, the PF.4
targets form; high_bw_all_gather = the history records over the whole mesh (uint8 320 B), a prefix of them, a bf16 tail
over SP, and PF.2's owner slots of R + 256 rows (with and without a prefix), each on the whole grid (send_noc 1) and on
the gather sub-device (send_noc 0 and 1), R 2176 and 8192. Sync wall a call, median of 5 rounds of 4 calls.

Bytes: all 26 hashed cases (every upkv case: the whole cache of every chip; every hbag case at R 2176: the whole
zero-filled output of every chip) are identical committed vs rebased (three rebased runs; the third on the final
code, after hbag's placement NoC moved into GatherPlan for a thinner diff: also 26 / 26). Reference checks on the
rebased build: test_upkv_resync.py (10 cases exact vs torch + deterministic), test_hbag_rank_stride.py (1024 chip
outputs exact), test_hbag_send_noc.py (every kind, both NoCs, grid and sub-device: 0 wrong).

| Case (ms a call) | committed | rebased (run 1 / run 2) | delta |
|---|---:|---:|---:|
| hbag records R2176 grid noc1 | 0.1791 | 0.1855 / 0.1862 | +3.7 % |
| hbag records R2176 sub noc0 | 0.1839 | 0.1872 / 0.1866 | +1.6 % |
| hbag records R8192 grid noc1 | 0.5567 | 0.5562 / 0.5583 | +0.1 % |
| hbag records R8192 sub noc0 | 0.5171 | 0.5145 / 0.5151 | -0.4 % |
| hbag records R8192 sub noc1 | 1.3544 | 1.3535 / 1.3566 | +0.0 % |
| hbag prefix R8192 sub noc0 | 0.2932 | 0.2908 / 0.2930 | -0.4 % |
| hbag tail_sp R8192 sub noc0 | 0.6818 | 0.6769 / 0.6830 | -0.3 % |
| hbag records_stride R2176 grid noc1 | 0.1862 | 0.1792 / 0.1845 | -2.3 % |
| hbag records_stride R8192 sub noc0 | 0.5175 | 0.5105 / 0.5149 | -0.9 % |
| hbag prefix_stride R8192 sub noc0 | 0.2947 | 0.2921 / 0.2913 | -1.0 % |
| hbag, all 30 cases summed | 13.031 | 13.010 (mean) | -0.2 % |
| upkv c8192 window KV scalar kv139264 | 0.0572 | 0.0551 / 0.0590 | -0.2 % |
| upkv c8192 compressed KV r2 metadata | 0.0645 | 0.0568 / 0.0603 | -9.1 % |
| upkv targets 4 windows | 0.0554 | 0.0560 / 0.0579 | +2.8 % |
| upkv, all 11 cases summed | 0.667 | 0.638 (mean) | -4 % (noise: single cases +-30 %) |

All rows: /scratch/dnijemcevic/fk1/probe_{committed,rebased,rebased2}.json. The upkv calls are ~55 us sync walls of a
~20 us host op; their spread is dispatch noise.

### (b) Model level: tests/perf/test_fk1_model_probe.py (layers 0-2, the gate's packed env, held model)

Sync wall / device-clock end stamp (worst chip), ms a chunk, median of 6; committed one load, rebased two runs on one
load (rebased / rebased_b); 0 program builds after warm-up everywhere.

| Cell | committed | rebased | rebased_b | IX.4's record of the same committed code (fbm) |
|---|---|---|---|---|
| steady 4x2k 1024000 | 24.23 / 23.83 | 25.67 / 25.25 | 25.31 / 24.90 | 25.43 / 25.00 |
| resumed 4x2k 1024000 | 24.90 / 24.53 | 25.43 / 25.02 | 25.24 / 24.89 | 24.23 / 23.84 |
| steady 1x8k 1024000 | 21.89 / 21.55 | 22.07 / 21.76 | 21.79 / 21.48 | 21.66 / 21.36 |
| resumed 1x8k 1024000 | 22.08 / 21.70 | 22.44 / 22.09 | 21.76 / 21.36 | 22.03 / 21.62 |
| steady 4x2k 131072 | 17.67 / 17.46 | 19.32 / 19.07 | 18.68 / 18.49 | 16.75 / 16.55 |
| resumed 4x2k 131072 | 17.89 / 17.68 | 18.13 / 17.89 | 17.83 / 17.61 | 16.85 / 16.66 |

The committed code itself moves -1.2 .. +1.2 ms per cell between loads (this load vs IX.4's); the rebased cells lie
-0.3 .. +1.6 ms from the committed load, inside that band, and the op level (which isolates the changed ops) is
neutral: no slowdown attributable to the merge. Layer bytes are not compared at this level: this test's layer
digests differ between two runs of the SAME build on the same held model (rebased vs rebased_b, 3 of 3 layers), i.e.
they depend on the state the variable warm-up leaves; bytes are judged at the op level (identical) and by the gate's
accuracy units.

A detour worth recording (DS41-571): the first rebased-side model run after the committed build hung the box and its
op probe gave per-run-different hbag bytes. Cause: the rebased sources were restored with `rsync -a`, which kept their
old mtimes, so ninja left the committed C++ in the host library while the JIT compiled the rebased kernels (content
hashed): the host wrote the committed common-arg layout (word 8 = the rank stride) to kernels that read word 8 as
main's active_below and word 9 as the stride. After `touch` + rebuild every check above passed. Those records are
kept apart (/scratch/dnijemcevic/fk1/invalid_mixed_build/), not used.

### Probe verdict: not written (the overseer's / owner's decision, as IX.4)

The change is a merge (owner rule 24): bytes identical at the op level, time neutral (op -0.2 % hbag; model cells
inside the load-to-load band). `core.probe write --verdict pays` needs a model metric faster on than off; none is
(by the means of the rebased runs), and picking rebased_b's faster cells alone would be cherry-picking. Writing
no_gain would make the orchestrator revert the owner-mandated rebase. The case the probe module reserves for an
owner / overseer `waived` record (a merge, no in-load on / off); agents never write waived. So no record.

## Step 3: the gate

`gate FK.1 --check` did not refuse without a probe record here and ran the full gate on the final code (after the
commit hooks): **PASS FK.1**, all 11 units, 319 metric checks ok: determinism_max_abs_diff 0.0; every err_layer /
err_final_hidden / top5_overlap within its noise-floor limit; no_rebuild_pass 1 and 0 program builds after warm-up;
slot isolation in the fast tier, the deep sweep and served isolation; isolation reach (F339): the 1 changed function
reached by the 3 isolation units. (A first `gate --check` client was cut by a 120 s shell timeout of mine after it had
submitted the performance units; they ran to the end in the resident runner (all passed), were not filed, and the
second `--check` ran them again: ~30 min of device time lost, no other effect.)

Serving walls (gate, agentic_cc) vs IX.4's gate (the committed code): steady 51200 96604 -> 95367 tok/s, 1024000
79457 -> 80078; resumed 51200 94982 -> 95432, 1024000 80000 -> 79059: within +-1.3 %, both signs (load-to-load
noise), as expected for an op-level byte-identical, time-neutral merge.

## Rule checks

- Per-chunk values (rule 20): none added or moved; hbag's `gathered_active_below` stays 0 (hashed, main's default);
  the fork's options keep their paths (send_noc hashed, output_rank_stride a common arg).
- Core map (rule 18): unchanged (no matmul in either op; main's placement change places the same link workers on one
  host).
- No model code changed (tt/ untouched); NON-MODEL: only ttnn/ttnn/bringup/INDEX.md (docs; NONMODEL_inventory.md).
- Fork regression suites not run on the 8x4 (brief): the model-shaped checks above instead.
