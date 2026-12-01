# indexer_fused in the sparse MLA layer

How the generated op runs inside main's sparse MLA layer (`models/demos/deepseek_v3_d_p/tt/mla/`), what was changed
to make it run, and what was measured. Branch `malimpic/indexer_fused_mla`: `origin/llk_helper_library` (main of
2026-11-25 plus the kernel helper library) with `origin/main` of 2026-11-28 (`be4b8a4a321`) merged in, plus this op
from eval run `2026_11_27_1352` (clone `cd482ff3d1e`, pushed as `malimpic/indexer_fused_generated`).

## What replaces what

`TtIndexerBase.score()` (`tt/mla/indexer.py`) now picks one of two stems; scoring, top-k and everything after are
unchanged.

| Stem | Ops per call | Selected by |
|---|---|---|
| `_chain_stem` (main's code, moved verbatim into a method) | K3.1: 7 programs (wk matmul_reduce_scatter_prefill, high_bw_all_gather, layer_norm writing bf8, update_padded_kv_cache, linear wq_b, nlp_create_qkv_heads, weights_proj matmul_reduce_scatter_prefill). GLM-5.3: 11 (adds indexed RoPE and the Hadamard matmul on k and on q) | default |
| `_fused_stem` | 1 program, `ttnn.operations.indexer_fused.indexer_fused` | `DS_INDEXER_FUSED=1`, TP > 1, not a key-only layer |

`_fused_stem` passes the layer's own tensors: `_idx_wk`, `_idx_knorm_w/_b`, `_idx_wq_b`, `_idx_wproj` (static scale
already folded in), the caller's index cache, the indexed RoPE tables and `_index_hadamard` (GLM-5.3), the compacted
cache slot (`_cache_slot`) and `_index_cache_layers`, `_index_k_norm_eps`, `tp_ccl_topology`, `ccl_num_links`.
Positions: traced calls pass the layer's metadata tensors (slot, kv_actual_global, valid_global); eager calls get
1-element uint32 device tensors memoized by value (so an eager call inside a trace capture writes nothing).

## Changes needed

No change to the op. MLA-side adapters only:

- `qr` and `hidden_states` must be DRAM interleaved (op contract). On main the q_a rows reach the indexer in DRAM
  (`_q_a_norm_rows` writes DRAM). `_fused_stem` copies either input to DRAM if it arrives in L1; whether a test hit
  that copy was not checked.
- Without `qr_tp_local` (merged q_a / kv_a path) `_fused_stem` takes this TP rank's rows with `mesh_partition`, as the
  chain does.
- Variants: main's Kimi-K3.1 runs NoPE without Hadamard (`index_hadamard=False`) = the op's `nope`; GLM-5.3 runs
  interleaved RoPE + Hadamard = the op's `rope_hadamard`. DeepSeek-V3.2 (half-split RoPE, `_rope_perm`) is asserted
  out: the permutation has to be folded into `wk` / `wq_b` columns first (the golden suite's DS case does that).

Merge fixes (llk_helper_library x main, host code only): `device_operation.hpp` (the up-front precompile collect hook
moved into main's new `create_and_cache_mesh_workload`), `generic_op.hpp` / `generic_op.cpp` (main's
`compile_generic_op` / `run_compiled_program` wrap the descriptor in llk's variant `operation_attributes_t`),
`program_spec.cpp` (main's 3-argument `BuildProgramFromSpec` with llk's `defer_compile`), `tt_metal.cpp`
(`CompileProgram` kept in `experimental`), `.github/CODEOWNERS`.

## Results (QuietBox 2, Blackhole, 2026-11-28)

Main's sparse MLA layer runs on the QuietBox only as 2x2: its full-mesh KVPE gather (`ring_attention_all_gather_async`,
program factory line 755) requires both mesh dimensions > 1, so `test_sparse_mla.py`'s 1x4 cases abort there with
either stem. Layer tests therefore ran on 2x2 (SP=2, TP=2); the stem alone also ran on the 1x4 ring
(`test_indexer_stem`: the stem only, no scoring or attention). Galaxy 8x4: next section.

Layer accuracy, `test_sparse_mla.py`, all 15 2x2 cases, against the CPU reference (`--no-precompile`: the precompile
warm pass writes CPU references from a no-dispatch run, and the graded pass then reads them back as PCC 0.0):

| | chain | fused |
|---|---|---|
| passed | 15 / 15 | 15 / 15 (each logs `indexer stem: _fused_stem`) |
| chunked index-cache PCC, GLM-5.3 / K3.1 | 0.999899 / 0.999922 | 0.999924 / 0.999934 |
| layer output PCC | 0.99478 - 0.99931 | equal or higher in every case (+0.00000 - +0.00015) |
| KVPE cache PCC | identical | identical |

Stem alone, `tests/sparse_mla/test_indexer_fused_bench.py::test_indexer_stem` (a 640-row chunk per SP chip after a
warm cache; trace of [spin, 5 calls], per call and chip the window from the first program's start to the last
program's end; medians over 850 - 1,350 chain calls and 8,300 fused calls per case, fastest / slowest chip, µs):

| mesh | model | chain | fused | speedup (slowest) | q / weights / cache PCC fused vs chain |
|---|---|---|---|---|---|
| 1x4 ring | Kimi-K3.1 | 99.8 / 101.3 | 27.3 / 29.5 | 3.44x | 0.99982 / 0.999997 / 0.99995 |
| 1x4 ring | GLM-5.3 | 129.1 / 131.2 | 49.6 / 51.2 | 2.57x | 0.99978 / 0.999997 / 0.99990 |
| 2x2 | Kimi-K3.1 | 154.7 / 157.0 | 43.3 / 46.1 | 3.41x | 0.99993 / 0.999999 / 0.99995 |
| 2x2 | GLM-5.3 | 239.9 / 242.8 | 84.9 / 85.5 | 2.84x | 0.99988 / 0.999999 / 0.99990 |

Whole layer, `test_indexer_layer` (2x2, warm, host ms through device sync):

| model | chain traced | fused traced | chain untraced | fused untraced |
|---|---|---|---|---|
| Kimi-K3.1 | 4.895 | 4.790 (-105 µs) | 5.00 | 6.51 |
| GLM-5.3 | 3.702 | 3.566 (-136 µs) | 3.66 | 4.96 |

- Traced, the layer saves about what the stem saves alone on 2x2 (111 / 157 µs).
- Untraced, the fused stem costs ~1.3-1.5 ms more host time per call: the op rebuilds its mesh program descriptor in
  Python on every call (plan and resources are cached, the descriptor is not). Prefill runs traced; eager callers pay it.
- The fused-vs-chain layer output PCC is 0.992 (K3.1) / 0.990 (GLM-5.3) on zero caches, where top-k ties make the
  selection sensitive to bf8 rounding; against the CPU reference both stems pass with the PCCs above.

## Results (Galaxy 8x4, 2026-11-30)

bh-glx-110-a07u14, SP=8 x TP=4, FABRIC_2D_TORUS_XY, tested at f459f67babe; runs, logs and per-case tables in
[`galaxy_results/README.md`](galaxy_results/README.md). The box is a low-power Galaxy (75 W TDP).

Layer accuracy, `test_sparse_mla.py` (the 18 8x4 cases; 35 sub-mesh cases skip on a 32-chip box in both runs):

| | chain | fused |
|---|---|---|
| passed | 18 / 18 | 18 / 18 (17 `indexer stem: _fused_stem` lines, no `_chain_stem`) |
| index-cache PCC, GLM-5.3 / K3.1 | 0.999898 / 0.999921 | 0.999923 / 0.999933 |
| layer output PCC | 0.99099 - 0.99846 | equal or higher in every case (+0.00000 - +0.00070) |
| KVPE cache PCC | identical | identical |

Stem alone, `test_indexer_stem[8x4-*]` (640 rows per SP chip, eight 4-chip TP rings at once; median µs, fastest /
slowest chip):

| model | chain | fused | speedup (slowest) | q / weights / cache PCC fused vs chain |
|---|---|---|---|---|
| Kimi-K3.1 | 99.0 / 103.8 | 26.8 / 30.3 | 3.43x | 0.99982 / 0.999996 / 0.99995 |
| GLM-5.3 | 128.4 / 133.7 | 49.4 / 52.5 | 2.55x | 0.99978 / 0.999997 / 0.99990 |

Within 1.3 µs of the QuietBox 1x4 ring (29.5 / 51.2 µs slowest): no contention between the eight rings. Same cache rows
written by both stems.

Whole layer, `test_indexer_layer[8x4-*]` (warm 5,120-token chunk, ms):

| model | chain traced | fused traced | chain untraced | fused untraced | output PCC fused vs chain |
|---|---|---|---|---|---|
| Kimi-K3.1 | 2.572 | 2.494 (-78 µs) | 3.15 | 26.89 | 0.9885 |
| GLM-5.3 | 2.578 | 2.500 (-78 µs) | 3.37 | 19.67 | 0.9878 |

- Traced, the layer saves about what the stem saves alone (73.5 / 81.2 µs).
- Untraced, the fused layer is 16-24 ms slower, not the QuietBox's ~1.5 ms: the per-call Python rebuild of the mesh
  program descriptor grows with the mesh (32 chips here). Traced prefill does not pay it; eager callers on a Galaxy do.

Main's perf gate (`test_sparse_mla_perf.py`) did not measure: it refuses a box below 130 W TDP (this one reports 75 W),
for both stems alike.

## Native C++ op (QuietBox 2, 2026-11-30)

Branch `malimpic/indexer_fused_native`: the native-migrate flow (`tt_ops_code_gen` `native_migrate/`, run
`nm-20261130T163238Z`) replaced the Python `generic_op` route with the C++ device operation `ttnn.indexer_fused`
(`ttnn/cpp/ttnn/operations/indexer_fused/`); `ttnn.operations.indexer_fused.indexer_fused` is now that op, so the MLA
wiring is unchanged. Golden suite 260 / 260, no case worse than the generic route (device time port / source, median
1.000, slowest 1.028). Main's `test_sparse_mla.py` on 2x2 with `DS_INDEXER_FUSED=1`: 15 / 15, every indexer on
`_fused_stem`. Stem device time unchanged (K3.1 1x4 slowest chip 101.3 -> 29.4 µs, GLM-5.3 131.3 -> 51.1 µs).

Host cost of the stem, `tests/sparse_mla/test_indexer_fused_host.py` (untraced, warm program cache, device idle at the
start of each call, median of 50, µs). dispatch = time inside the ttnn op calls (call to return); host = the stem call;
e2e = call to the end of `synchronize_device`; burst = 20 calls back to back then one sync, per call:

| mesh | model | stem | ops | dispatch | host | e2e | burst |
|---|---|---|---|---|---|---|---|
| 1x4 | K3.1 | chain | 7 | 63.9 | 81.4 | 126.6 | 107.0 |
| 1x4 | K3.1 | fused, generic_op | 1 | 1706.2 | 1712.3 | 1737.7 | 1716.9 |
| 1x4 | K3.1 | fused, native | 1 | 20.3 | 22.1 | 73.9 | 48.5 |
| 1x4 | GLM-5.3 | chain | 11 | 111.2 | 142.5 | 181.3 | 133.8 |
| 1x4 | GLM-5.3 | fused, generic_op | 1 | 1187.6 | 1193.7 | 1241.0 | 1187.9 |
| 1x4 | GLM-5.3 | fused, native | 1 | 21.1 | 23.0 | 91.7 | 64.8 |
| 2x2 | K3.1 | chain | 7 | 81.8 | 101.4 | 182.4 | 164.2 |
| 2x2 | K3.1 | fused, generic_op | 1 | 1656.2 | 1662.1 | 1706.4 | 1656.0 |
| 2x2 | K3.1 | fused, native | 1 | 20.7 | 22.7 | 91.0 | 49.3 |
| 2x2 | GLM-5.3 | chain | 11 | 111.3 | 142.0 | 285.9 | 247.5 |
| 2x2 | GLM-5.3 | fused, generic_op | 1 | 1222.4 | 1228.8 | 1308.2 | 1239.9 |
| 2x2 | GLM-5.3 | fused, native | 1 | 23.4 | 25.8 | 128.7 | 99.9 |

Chain dispatch per op, 1x4 K3.1, native build (µs): wk matmul_reduce_scatter_prefill 8.3, high_bw_all_gather 6.1,
layer_norm 9.8, update_padded_kv_cache 5.6, linear (wq_b) 13.3, nlp_create_qkv_heads 12.0, weights_proj
matmul_reduce_scatter_prefill 8.7; Python glue 15.6. GLM-5.3 adds rotary_embedding_indexed 9.0 / 8.7 and the Hadamard
matmul 13.1 / 11.2 (k / q). The chain rows are from the native build's session; the generic build's session measured
the same chain code 0.8-1.3x of these (session noise, same code).

Whole layer, `test_indexer_layer` (2x2, warm chunk, ms):

| model | chain traced | fused traced | chain untraced | fused untraced, generic_op | fused untraced, native |
|---|---|---|---|---|---|
| K3.1 | 4.909 | 4.785 | 5.036 | 6.455 | 4.896 |
| GLM-5.3 | 3.706 | 3.570 | 3.816 | 4.944 | 3.602 |

- Native: the fused stem dispatches in ~21 µs against the chain's 64-111 µs, and the untraced layer is now faster than
  the chain (-140 / -214 µs) instead of 1.1-1.4 ms slower.
- The generic route spent 1.2-1.7 ms per call rebuilding the mesh program descriptor in Python (16-24 ms on Galaxy 8x4);
  that is gone. Galaxy 8x4 untraced with the native op is not measured yet.

### One program per mesh (QuietBox 2, 2026-12-01)

The op now runs one program on the whole mesh instead of one per chip, as PR #65125 did for
`matmul_reduce_scatter_prefill` and others. `IndexerFusedMeshWorkloadFactory` builds each chip's descriptor
(`create_descriptor`, unchanged) and merges them with `ttnn::merge_per_device_program_descriptors`. The words that
differ per chip become per-device runtime args:
- the ring coordinates (`P`, `S`);
- each port's `ACTIVE`;
- the port senders' peer, ready core and fabric connection. An inactive Linear end port's shorter args are zero-padded.

A cache hit writes only words that are the same on every chip (tensor and scratch addresses, `layer_idx`,
`num_layers`). Where the merge is refused although the range supports per-device args, the op logs `indexer_fused: the
programs of the N chips of range ... do not merge` and falls back to one program per chip.

- Golden suite 260 / 260. Every call merged: 4 chips, 9 / 13 / 21 per-device fields.
- `test_sparse_mla.py` 2x2 with `DS_INDEXER_FUSED=1`: 15 / 15, all `_fused_stem`.
- Layer output unchanged: fused-vs-chain PCC identical to the per-chip build, traced vs untraced 1.0.

Host cost of the fused stem, per-chip vs merged, from the same session. The two builds ran alternately, twice each
(round 1 / round 2, median of 50 calls, µs):

| mesh | model | dispatch, per chip | dispatch, merged | e2e, per chip | e2e, merged | burst, per chip | burst, merged |
|---|---|---|---|---|---|---|---|
| 1x4 | K3.1 | 25.7 / 20.4 | 17.8 / 17.5 | 79.2 / 73.7 | 68.6 / 68.3 | 48.4 / 48.2 | 46.4 / 46.8 |
| 1x4 | GLM-5.3 | 21.2 / 21.3 | 18.8 / 18.8 | 91.1 / 91.4 | 86.2 / 85.9 | 64.8 / 65.2 | 62.8 / 63.3 |
| 2x2 | K3.1 | 19.7 / 20.5 | 17.5 / 17.4 | 89.4 / 91.2 | 85.3 / 85.3 | 48.4 / 49.8 | 48.2 / 48.8 |
| 2x2 | GLM-5.3 | 24.1 / 21.1 | 18.6 / 21.7 | 130.4 / 126.4 | 122.1 / 126.4 | 100.1 / 100.8 | 98.7 / 99.1 |

- On 4 chips the merge saves ~2.5-3 µs of host dispatch per call (~21 -> ~18 µs) and 3-5 µs end to end.
- burst (back-to-back calls) is unchanged: the device, not the host, sets the pace there.
- The layer (2x2, fused stem, ms, per chip -> merged) moves within run-to-run noise. The chain columns of the same runs
  varied by up to 0.09 ms.
  - K3.1: untraced 4.798 -> 4.785, traced 4.825 -> 4.773.
  - GLM-5.3: untraced 3.608 -> 3.523, traced 3.577 -> 3.568.
- The saving grows with the chip count. #65124's benchmark on Galaxy: 29.1 µs per enqueue for 32 programs vs 12.7 µs
  for one with 30 per-device fields. Galaxy 8x4 is not measured yet (`GALAXY_TEST.md`, run 2).

Open items:
- The op reports an out-of-range `layer_idx` as an `index_kv_cache` shape error (`validate()`).
- DeepSeek-V3.2 wiring (fold `_rope_perm` into the weights).
- Galaxy 8x4 with the native op (one program per mesh): untraced layer time and stem host cost not measured (the generic route cost 16-24 ms per call there); `GALAXY_TEST.md` run 2.
- Galaxy 8x4 (production): accuracy, stem and traced layer pass (2026-11-30, `galaxy_results/`); main's perf gate still to run on a high-power (>= 130 W) Galaxy.
