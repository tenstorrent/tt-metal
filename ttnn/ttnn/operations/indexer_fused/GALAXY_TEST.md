# indexer_fused on Galaxy: what to run

The op and its MLA wiring (`MLA_INTEGRATION.md`) have run only on a 4-chip QuietBox: the stem on a 1x4 ring and on
2x2, the whole sparse MLA layer on 2x2. Production is Galaxy 8x4 (SP=8 on mesh axis 0, TP=4, `FABRIC_2D_TORUS_XY`).
This file lists the runs that close that gap, in order, and what each must show.

What only Galaxy tests:
- SP=8. The op computes each k row's cache position from the SP count (`row_position`, block-cyclic over `sp*S`); the
  QuietBox reaches SP=2 in the layer.
- Eight TP rings running at once on the torus, on Galaxy's links.
- The whole layer at the production shape, and the layer time against main's Galaxy perf targets.

## Setup

```bash
git fetch origin malimpic/indexer_fused_mla
git checkout malimpic/indexer_fused_mla
git submodule update --init --recursive
./build_metal.sh
source python_env/bin/activate
```

Leave `TT_MESH_GRAPH_DESC_PATH` unset (see `torus_xy_device_params`). Every test below detects the box from
`/dev/tenstorrent/*` and collects only its 8x4 cases on a 32-chip Galaxy.

`DS_INDEXER_FUSED=1` routes the indexer stem through `indexer_fused`; unset (or `0`) runs main's op chain. With either
setting each indexer logs its choice once at INFO:

```
indexer stem: _fused_stem (layer slot 23, tp 4, key_only False, DS_INDEXER_FUSED=1)
```

## 1. Layer accuracy (required)

Main's sparse MLA accuracy suite at 8x4, once with the chain and once with the fused stem:

```bash
scripts/run_safe_pytest.sh --run-all --no-precompile \
    models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla.py 2>&1 | tee chain.log
DS_INDEXER_FUSED=1 scripts/run_safe_pytest.sh --run-all --no-precompile \
    models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla.py 2>&1 | tee fused.log
```

- `--no-precompile` is required. The precompile warm pass runs every test without dispatching to the device, and the
  tests then write their CPU reference to `/tmp/{glm_5_3,kimi_k3_1}_mla_ref_cache/*.pt` from that run; the real pass
  reads it back and fails with PCC 0.0. If a precompile pass ever ran, delete those directories first.
- Pass: the fused run passes every case the chain run passes.
- Check `grep "indexer stem:" fused.log`: every line with `key_only False` must say `_fused_stem`. A `_chain_stem` with
  `key_only True` is expected (key-only layers keep the chain). Any other `_chain_stem` means the fused path did not run.
- Report the pass/fail lists of both runs and the `indexer stem:` lines.

On the QuietBox 2x2 all 15 cases pass both ways, and all 15 log `_fused_stem` with `DS_INDEXER_FUSED=1`; the fused stem's index-cache PCC is 0.999924 (GLM-5.3) and 0.999934
(K3.1) against the chain's 0.999899 / 0.999922.

## 2. Stem: correctness and time against the chain (required)

```bash
TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_MID_RUN_DUMP=1 TT_METAL_PROFILER_CPP_POST_PROCESS=1 \
TT_METAL_PROFILER_DISABLE_DUMP_TO_FILES=1 INDEXER_BENCH_EXPERIMENTS=20 \
scripts/run_safe_pytest.sh --run-all --no-precompile \
    models/demos/deepseek_v3_d_p/tests/sparse_mla/test_indexer_fused_bench.py -k test_indexer_stem
```

- Cases: `test_indexer_stem[8x4-kimi_k3_1]`, `test_indexer_stem[8x4-glm_5_3]`.
- The test first runs both stems on the same layer and inputs and asserts q, head weights and index-cache PCC > 0.99
  and the same written cache rows; then it times each stem in a trace of [spin, 5 calls] (median per call, fastest and
  slowest chip).
- Report `generated/indexer_fused_bench/stem_8x4_kimi_k3_1.json` and `stem_8x4_glm_5_3.json`.
- Expected: Galaxy's per-chip work equals the QuietBox 1x4 ring's (640 rows per SP chip, TP ring of 4), where the
  slowest chip took chain 101.3 / fused 29.5 µs (K3.1) and chain 131.2 / fused 51.2 µs (GLM-5.3). A fused time well above
  the ring numbers points at link contention between the eight TP rings.

## 3. Whole layer: time (required)

```bash
scripts/run_safe_pytest.sh --run-all --no-precompile \
    models/demos/deepseek_v3_d_p/tests/sparse_mla/test_indexer_fused_bench.py -k test_indexer_layer
```

- Cases: `test_indexer_layer[8x4-kimi_k3_1]`, `test_indexer_layer[8x4-glm_5_3]`. One warm chunk forward of main's layer
  with the chain, then with the fused stem: untraced (fastest of 10) and traced (median of 20 replays), and the output
  PCC between them.
- Report `generated/indexer_fused_bench/layer_8x4_kimi_k3_1.json` and `layer_8x4_glm_5_3.json`.
- Expected: traced fused faster than traced chain by about the stem saving. Untraced fused is slower (~1.3-1.5 ms on
  the QuietBox): the op rebuilds its program descriptor in Python every call. The fused-vs-chain output PCC was
  0.990-0.992 on the QuietBox (zero caches: tied top-k, sensitive to bf8 rounding); step 1 is the accuracy check.

## 4. Main's Galaxy perf gate (optional, high-power box)

```bash
scripts/run_safe_pytest.sh --run-all --no-precompile \
    models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla_perf.py -k test_sparse_mla_perf 2>&1 | tee perf_chain.log
DS_INDEXER_FUSED=1 scripts/run_safe_pytest.sh --run-all --no-precompile \
    models/demos/deepseek_v3_d_p/tests/sparse_mla/test_sparse_mla_perf.py -k test_sparse_mla_perf 2>&1 | tee perf_fused.log
```

- Gated two-sided against `_TARGETS_MS["Galaxy"]` (untraced ±5 %, traced ±3 %); traced K3.1 warm is 2.53 ms. A saving
  of ~0.1 ms fails the fused run with "faster than the target, re-centre it": expected, not a regression.
- `glm_5_3-no_indexer` runs no indexer: it must be the same in both runs.
- Report `measured_ms` per (case, scenario, mode) from both logs.

## If something fails

- A hang: the runner writes `generated/tt-triage/triage.txt`; send it with the log. Rerun the failing case with
  `--dev` for the watcher and kernel asserts.
- A `validate()` error naming `index_kv_cache`'s shape can also mean `layer_idx >= num_layers` (the op reports both
  the same way).
