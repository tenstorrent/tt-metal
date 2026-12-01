# indexer_fused on Galaxy 8x4

Blackhole Galaxy, 32 chips, FABRIC_2D_TORUS_XY, two runs:

| run | steps | box | tested SHA | date | host clock |
|---|---|---|---|---|---|
| 1 | 1 (and 2-3, superseded) | bh-glx-110-a07u14 | f459f67babe | 2026-11-30 | not held |
| 2 | 2-4 | bh-glx-110-a08u08 | 851df38c567 | 2026-12-01 | governor schedutil; uclamp_min 1024 on 294/294 (K3.1) and 358/358 (GLM-5.3) threads |

Run 2 repeats the timed steps with the host CPU held at full clock (`hold_full_cpu_clock`); its files replace run 1's
for steps 2-4 here (run 1's are in this directory's history). The op and the layer are the same in both: between the
two SHAs only the bench (clock hold) and the docs changed. Run 1 was Slurm jobs 245532 and 245691, run 2 job 247145; all
ran inside the tt-sbatch dev container with the build of f459f67babe, through
`scripts/run_safe_pytest.sh --run-all --no-precompile`, with `TT_MESH_GRAPH_DESC_PATH` unset. Both boxes are low-power
Galaxies (`TDP_LIMIT_MAX` 75 W, see step 4); the step 2 and 3 times were measured on them.

## Step 1: test_sparse_mla.py (run 1)

| | chain | fused |
|---|---|---|
| passed / failed / skipped | 18 / 0 / 35 | 18 / 0 / 35 |

The 35 skips are the same in both runs: the `test_sparse_mla_sp_axis_1` and `test_sparse_mla_chunked_sp_axis_1`
cases on 8- and 16-chip sub-meshes ("Blackhole only supports 32-device mesh configs").

Stem log (fused run): 17 `_fused_stem` lines, 0 `_chain_stem` lines (all `key_only True`: n/a, there are none). Every
indexer the fused run built ran the op. The two `kv_only` cases log no stem line in either run and their index-cache PCC
is identical between the runs: that path writes the caches without scoring, so neither stem runs there.

PCC against the CPU reference, per case in run order (`accuracy_chain.log` / `accuracy_fused.log`). Index cache = the
indexer key cache; output = the layer output.

| case | model | chain index-cache PCC | fused index-cache PCC | chain output PCC | fused output PCC |
|---|---|---|---|---|---|
| rotated (3 chunks, rotated cache) | GLM-5.3 | 0.999898 | 0.999923 | 0.990987 (full) | 0.991690 (full) |
| accuracy | GLM-5.3 | - | - | 0.994714 | 0.994983 |
| indexer reuse (compute vs inject) | GLM-5.3 | - | - | 1.0 | 1.0 |
| chunked | GLM-5.3 | 0.999898 | 0.999923 | 0.995617 | 0.995734 |
| pad overflow | GLM-5.3 | 0.999898 | 0.999923 | 0.995734 | 0.995843 |
| kv_only | GLM-5.3 | 0.999898 | 0.999898 | - | - |
| accuracy | GLM-5.3 | - | - | 0.994401 | 0.994669 |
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

- Fused index-cache PCC: 0.999923 (GLM-5.3) and 0.999933 (K3.1), against the chain's 0.999898 / 0.999921. That is the
  same as on the QuietBox 2x2 (0.999924 / 0.999934).
- Fused output PCC is equal to or higher than the chain's in every case (+0.000000 to +0.000703 on the outputs; the
  rotated case's per-iteration valid-region PCCs: +0.000017, +0.001235, +0.001987).
- KVPE cache PCC is identical between the runs in every case.

## Step 2: stem (µs, median, fastest / slowest chip; run 2)

`test_indexer_stem[8x4-*]`, both passed. 640 rows per SP chip, 8 SP x 4 TP, trace of [spin, 5 calls]; 2,700 / 1,700
chain calls and 16,600 fused calls per case.

| model | chain | fused | speedup (slowest) | q / weights / cache PCC | same cache rows |
|---|---|---|---|---|---|
| Kimi-K3.1 | 99.1 / 103.8 | 26.8 / 30.3 | 3.43x | 0.99982 / 0.999996 / 0.99995 | yes |
| GLM-5.3 | 128.5 / 133.7 | 49.4 / 52.5 | 2.55x | 0.99978 / 0.999997 / 0.99990 | yes |

These are device times from traced replays, so the host clock does not enter: run 1 measured the same within 0.1 µs.

QuietBox 1x4 ring, slowest chip: K3.1 101.3 -> 29.5 µs, GLM-5.3 131.2 -> 51.2 µs. The Galaxy fused stem is within
1.3 µs of that: eight TP rings running at once on the torus show no contention. Per-chip medians across the 32 chips
span 28.6-29.5 µs (K3.1) and 47.2-47.6 µs (GLM-5.3).

## Step 3: layer (ms; run 2, clock held)

`test_indexer_layer[8x4-*]`, both passed. One warm 5,120-token chunk, cache 51,200.

| model | chain traced | fused traced | chain untraced | fused untraced | output PCC fused vs chain |
|---|---|---|---|---|---|
| Kimi-K3.1 | 2.570 | 2.494 (-76 µs) | 3.06 | 26.17 | 0.98850 |
| GLM-5.3 | 2.555 | 2.476 (-78 µs) | 3.26 | 19.49 | 0.98781 |

Run 1 (clock not held): traced 2.572 / 2.494 (K3.1) and 2.578 / 2.500 (GLM-5.3); untraced chain 3.15 / 3.37, fused
26.89 / 19.67. Holding the clock takes 0.1 ms off the chain's untraced time and 0.2-0.7 ms off the fused one; traced
times move by at most 0.02 ms.

- Traced: the layer saves 76-78 µs per call, about what the stem saves alone (73.5 / 81.2 µs, slowest chip).
- Untraced: the fused layer is 23.1 ms (K3.1) and 16.2 ms (GLM-5.3) slower than the chain, with the clock held, so the
  CPU frequency does not explain it. GALAXY_TEST.md's QuietBox 2x2 cost was ~1.3-1.5 ms. The eager path's host cost
  grows with the mesh: the op rebuilds its mesh program descriptor in Python on every call, here for 32 chips.
  Traced prefill does not pay it.
- Fused-vs-chain output PCC 0.9885 / 0.9878 (QuietBox 0.992 / 0.990), on zero caches where top-k ties make the
  selection sensitive to bf8 rounding. Step 1 is the accuracy check.

## Step 4: perf gate (ms, measured / target)

Not measured. `test_sparse_mla_perf` refuses both boxes: `TDP_LIMIT_MAX=75` W, and the gate needs a high-power Galaxy
(>= 130 W). All 22 gated cases (`test_sparse_mla_perf`, `test_sparse_mla_real_data_perf`) fail on that check with both
stems in both runs, before measuring; per GALAXY_TEST.md the step is skipped. The 14 passing cases are `test_mla_chunked_perf`
(the `-k test_sparse_mla_perf` filter also matches the file name), which has no power check.

| case | scenario | mode | chain | fused |
|---|---|---|---|---|
| all | all | all | refused (75 W box) | refused (75 W box) |

Run 1's first step 4 attempt (job 245532) failed this check with `TDP_LIMIT_MAX=None`: the job blocked every `tt-smi`
call (to keep resets out of the container), including the telemetry read. Job 245691 (run 1, bh-glx-110-a07u14) and
job 247145 (run 2, bh-glx-110-a08u08) let telemetry through and read 75 W; the logs here are run 2's.

## Failures and hangs

- Step 4, all 22 gated cases, both stems, both runs: high-power check, `TDP_LIMIT_MAX=75` W (`perf_chain.log`,
  `perf_fused.log`).
  A box property, not a result for the op.
- No hangs; no PCC failures.

## Bench fixes

None. (851df38c567 added the clock hold to `test_indexer_fused_bench.py`: a measurement change, not a fix.)

## Files

- `accuracy_chain.log`, `accuracy_fused.log`: step 1 (run 1). All other files are run 2's.
- `stem.excerpt.log`: step 2 (the full log is 133 MB of kernel-profiler build notes; the excerpt keeps the result lines,
  stem checks, timing JSON and summary).
- `stem_8x4_kimi_k3_1.json`, `stem_8x4_glm_5_3.json`: step 2 results.
- `layer.log`, `layer_8x4_kimi_k3_1.json`, `layer_8x4_glm_5_3.json`: step 3.
- `perf_chain.log`, `perf_fused.log`: step 4 (job 245691).
