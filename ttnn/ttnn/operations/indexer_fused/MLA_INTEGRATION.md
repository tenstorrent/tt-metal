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

## Results (Galaxy 8x4, 2026-11-30 / 2026-12-01)

SP=8 x TP=4, FABRIC_2D_TORUS_XY. Accuracy: bh-glx-110-a07u14 at f459f67babe. Times: bh-glx-110-a08u08 at 851df38c567
(same op, bench holding the host CPU at full clock, `hold_full_cpu_clock`, schedutil, every thread clamped). Runs, logs
and per-case tables in [`galaxy_results/README.md`](galaxy_results/README.md). Both boxes are low-power Galaxies
(75 W TDP).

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
| Kimi-K3.1 | 99.1 / 103.8 | 26.8 / 30.3 | 3.43x | 0.99982 / 0.999996 / 0.99995 |
| GLM-5.3 | 128.5 / 133.7 | 49.4 / 52.5 | 2.55x | 0.99978 / 0.999997 / 0.99990 |

Within 1.3 µs of the QuietBox 1x4 ring (29.5 / 51.2 µs slowest): no contention between the eight rings. Same cache rows
written by both stems.

Whole layer, `test_indexer_layer[8x4-*]` (warm 5,120-token chunk, ms):

| model | chain traced | fused traced | chain untraced | fused untraced | output PCC fused vs chain |
|---|---|---|---|---|---|
| Kimi-K3.1 | 2.570 | 2.494 (-76 µs) | 3.06 | 26.17 | 0.9885 |
| GLM-5.3 | 2.555 | 2.476 (-78 µs) | 3.26 | 19.49 | 0.9878 |

- Traced, the layer saves about what the stem saves alone (73.5 / 81.2 µs).
- Untraced, the fused layer is 16-23 ms slower, not the QuietBox's ~1.5 ms, with the clock held (unheld, the first run
  measured 0.1-0.7 ms more on each path): the per-call Python rebuild of the mesh program descriptor grows with the mesh
  (32 chips here). Traced prefill does not pay it; eager callers on a Galaxy do.

Main's perf gate (`test_sparse_mla_perf.py`) did not measure: it refuses a box below 130 W TDP (both report 75 W), for
both stems alike.

Open items:
- The op reports an out-of-range `layer_idx` as an `index_kv_cache` shape error (`validate()`).
- DeepSeek-V3.2 wiring (fold `_rope_perm` into the weights).
- Host time of the eager path (cache the descriptor per plan, patch runtime args only): 16-23 ms per call on Galaxy 8x4.
- Galaxy 8x4 (production): accuracy, stem and traced layer pass (2026-11-30, `galaxy_results/`); main's perf gate still to run on a high-power (>= 130 W) Galaxy.
