# ttnn.experimental.indexer_fused on Galaxy 8x4 (PR #67901)

Box: bh-glx-110-a07u02, Blackhole Galaxy, 32 chips, FABRIC_2D_TORUS_XY. Tested SHA: 3bde12c27cb. Date: 2026-12-01.

Slurm job 247523, in the tt-sbatch dev container with this tree's build (C++ unchanged since e249e134873; 3bde12c27cb
only adds the clock hold to the bench and host test). All steps ran through `scripts/run_safe_pytest.sh --run-all`, with
`TT_MESH_GRAPH_DESC_PATH` unset.

Host clock: every timed test (steps 2 and 3) held the host CPU at full clock with `hold_full_cpu_clock`: governor
schedutil, `uclamp_min` 1024 on 294/294 (K3.1) and 358/358 (GLM-5.3) threads. Each JSON records it as `host_clock`.
The box is a low-power Galaxy (`TDP_LIMIT_MAX` 75 W, see step 4).

## Step 1: test_sparse_mla.py

| | chain | fused |
|---|---|---|
| passed / failed / skipped | 18 / 0 / 35 | 18 / 0 / 35 |

Same as run 1. The 35 skips are the `sp_axis_1` cases on 8- and 16-chip sub-meshes, in both runs.

Stem lines: 17 `_fused_stem`, 0 `_chain_stem` in the fused run (all `key_only False`; the chain run logs 17
`_chain_stem`). "do not merge" lines: 0 in every log.

| case | model | chain index-cache PCC | fused | chain output PCC | fused |
|---|---|---|---|---|---|
| rotated (3 chunks, rotated cache) | GLM-5.3 | 0.999898 | 0.999923 | 0.990987 (full) | 0.991690 (full) |
| accuracy | GLM-5.3 | - | - | 0.994714 | 0.994983 |
| indexer reuse (compute vs inject) | GLM-5.3 | - | - | 1.0 | 1.0 |
| chunked | GLM-5.3 | 0.999898 | 0.999923 | 0.995617 | 0.995734 |
| pad overflow | GLM-5.3 | 0.999898 | 0.999923 | 0.995734 | 0.995843 |
| kv_only | GLM-5.3 | 0.999898 | 0.999898 | - | - |
| accuracy | GLM-5.3 | - | - | 0.994400 | 0.994668 |
| chunked | K3.1 | 0.999921 | 0.999933 | 0.996724 | 0.996804 |
| pad overflow | K3.1 | 0.999921 | 0.999933 | 0.996820 | 0.996894 |
| kv_only | GLM-5.3 | 0.999898 | 0.999898 | - | - |
| accuracy | K3.1 | - | - | 0.997538 | 0.997778 |
| chunked | GLM-5.3 | 0.999898 | 0.999923 | 0.995337 | 0.995455 |
| pad overflow | GLM-5.3 | 0.999898 | 0.999923 | 0.995453 | 0.995562 |
| accuracy | K3.1 | - | - | 0.997877 | 0.998117 |
| chunked | K3.1 | 0.999921 | 0.999933 | 0.996440 | 0.996521 |
| pad overflow | K3.1 | 0.999921 | 0.999933 | 0.996536 | 0.996610 |
| accuracy | K3.1 | - | - | 0.998464 | 0.998464 |

- Fused output PCC is equal to or higher than chain's in every case (+0.000000 to +0.000703; rotated per-iteration
  valid-region PCC +0.000017, +0.001235, +0.001987). KVPE cache PCC is identical between the runs.
- The `kv_only` cases write the caches without scoring, so neither stem runs there; their index-cache PCC is identical.
- Every value matches run 1 (Python `generic_op`) to 6 digits.

## Step 2: stem device time (µs, median, fastest / slowest chip)

`test_indexer_stem[8x4-*]`, both passed. Trace of [spin, 5 calls]; 2,700 / 1,700 chain calls and 16,600 fused calls.

| model | chain | fused | q / weights / cache PCC | same cache rows |
|---|---|---|---|---|
| Kimi-K3.1 | 99.0 / 103.8 (7 programs) | 26.8 / 30.3 (1 program) | 0.99982 / 0.999996 / 0.99995 | yes |
| GLM-5.3 | 128.4 / 133.8 (11 programs) | 49.4 / 52.5 (1 program) | 0.99978 / 0.999997 / 0.99990 | yes |

- Slowest-chip speedup 3.43x (K3.1) and 2.55x (GLM-5.3).
- Fused is at run 1's numbers (30.3 / 52.5): the C++ op's per-device runtime args reach the kernels on time.
- Per-chip fused means span 28.5-29.4 µs (K3.1) and 47.2-52.7 µs (GLM-5.3).

## Step 3: host cost of the stem (µs, median of 50, round 1 / round 2)

| model | stem | dispatch | host | e2e | burst |
|---|---|---|---|---|---|
| Kimi-K3.1 | chain | 279.6 / 269.6 | 342.7 / 330.9 | 434.0 / 423.2 | 328.0 / 306.6 |
| Kimi-K3.1 | fused | 83.6 / 82.6 | 89.3 / 87.9 | 179.3 / 170.0 | 86.2 / 83.0 |
| GLM-5.3 | chain | 456.4 / 426.6 | 571.8 / 534.2 | 665.3 / 622.4 | 543.3 / 511.2 |
| GLM-5.3 | fused | 92.2 / 84.1 | 97.7 / 89.4 | 183.9 / 184.1 | 90.2 / 84.3 |

Chain dispatch per op (round 1):

- K3.1: matmul_reduce_scatter_prefill 49.9, high_bw_all_gather 27.5, layer_norm 42.3, update_padded_kv_cache 22.2,
  linear 50.3, nlp_create_qkv_heads 47.4, matmul_reduce_scatter_prefill 39.9; Python glue 52.0.
- GLM-5.3: matmul_reduce_scatter_prefill 53.4, high_bw_all_gather 31.3, layer_norm 42.8, rotary_embedding_indexed 35.0,
  matmul 47.1, update_padded_kv_cache 22.4, linear 46.6, nlp_create_qkv_heads 50.2, rotary_embedding_indexed 38.9,
  matmul 47.5, matmul_reduce_scatter_prefill 41.2; Python glue 81.6.

The fused stem is one `indexer_fused` dispatch of 83-92 µs plus 5 µs glue: 3.3-3.8x (K3.1) and 5.0-6.0x (GLM-5.3) less
host time than the chain.

## Step 3: full layer (ms, round 1 / round 2)

`test_indexer_layer[8x4-*]`, both passed. One warm 5,120-token chunk, cache 51,200. Untraced: fastest of 10; traced:
median of 20 replays.

| model | chain traced | fused traced | chain untraced | fused untraced | output PCC fused vs chain |
|---|---|---|---|---|---|
| Kimi-K3.1 | 2.457 / 2.456 | 2.389 / 2.386 | 2.998 / 2.975 | 2.737 / 2.712 | 0.98849 / 0.98849 |
| GLM-5.3 | 2.448 / 2.425 | 2.364 / 2.372 | 3.140 / 3.126 | 2.701 / 2.713 | 0.98781 / 0.98781 |

- Traced: fused saves 68 / 71 µs (K3.1) and 84 / 53 µs (GLM-5.3), about the step 2 stem saving (73.5 / 81.3 µs). The
  GLM-5.3 round-2 chain is 23 µs faster than round 1, which explains its smaller saving.
- Untraced: fused is now faster than chain, by 261 / 263 µs (K3.1) and 439 / 413 µs (GLM-5.3). Run 1's Python op was
  16-23 ms slower there; the C++ op removed that cost.
- Output PCC fused vs chain matches run 1 (0.9885 / 0.9878), on zero caches where top-k ties make the selection
  sensitive to bf8 rounding. Step 1 is the accuracy check.
- Traced vs untraced output PCC is 1.0 for both stems.
- Chain traced is 0.11-0.13 ms faster than run 1 (2.570 / 2.555 ms) on the newer main.

## Step 4: perf gate (ms, measured / target)

Skipped: `test_sparse_mla_perf` refused the box in both runs. All 22 gated cases (`test_sparse_mla_perf`,
`test_sparse_mla_real_data_perf`) fail before measuring with:

```
Failed: kimi_k3_1 sparse MLA Galaxy warm perf needs a high-power (>= 130 W TDP, 14kw) galaxy but TDP_LIMIT_MAX=75:
the runner is misrouted or mislabeled. PREFILL_PERF_IGNORE_POWER=1 runs anyway, for bring-up only.
```

The 14 passes are `test_mla_chunked_perf` (the `-k test_sparse_mla_perf` filter also matches the file name), which has
no power check. Logs: `perf_chain.log`, `perf_fused.log`.

## Failures and hangs

- Step 4, all 22 gated cases, both stems: high-power check, `TDP_LIMIT_MAX=75` W. A property of the box, not a result
  for the op.
- No hangs, no PCC failures, no "do not merge" fallbacks.

## Bench fixes

None. 3bde12c27cb adds `hold_full_cpu_clock` to `test_indexer_fused_bench.py` and `test_indexer_fused_host.py` (every
Galaxy measurement is taken with the host clock held): a measurement change, not a fix.

## Files

- `logs/accuracy_{chain,fused}.log`: step 1.
- `logs/stem.excerpt.log`: step 2. The full log is 130 MB of profiler output; the excerpt keeps the stem checks,
  timing JSON and the summary.
- `logs/host_r{1,2}.log`, `logs/layer_r{1,2}.log`: step 3.
- `logs/perf_{chain,fused}.log`: step 4.
- `results/stem/`, `results/host/`, `results/layer_r{1,2}/`: the JSON from steps 2 and 3.
