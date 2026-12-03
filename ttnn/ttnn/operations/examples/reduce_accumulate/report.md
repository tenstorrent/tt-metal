# Reduce via accumulate + SFPU finalize vs the standard reduce library (single core)

box=bgd-lab-t3003-special-mstaletovic-for-reservation-40918  arch=WH_B0  cores=1  placement=single-core sharded-L1  N=5 (median)  kernel-iters=200 (steady-state)
problem: SUM/mean reduce of N tiles, built as pairwise add_tiles accumulate + SFPU finalize, vs the reduce library (FPU). Widths are the tile count reduced. Output fp32, input bf16, HiFi4.

variants: helper (standard reduce library) | fast (accumulate + SFPU finalize) | dispatch (fast when N >= per-dim threshold [row=4, col=8, scalar=8 in the code of this run; now per arch: WH B0 8/8/8, BH 16/8/8 tiles], else helper).
dims: row (reduce width, REDUCE_ROW) | col (reduce height, REDUCE_COL) | scalar (reduce both).
perf measured at accum=fp32 (data-independent; bf16 accum within noise).

## Perf — median ns per reduce; speedup vs helper

### dim = row

| variant | 1t | 2t | 4t | 8t | 16t | 32t |
|---|---|---|---|---|---|---|
| helper | 485±0% | 649±0% | 968±0% | 1587±0% | 2832±0% | 5328±0% |
| fast | 906±0%  (0.54x) | 917±0%  (0.71x) | 943±0%  (1.03x) | 1071±0%  (1.48x) | 1336±1%  (2.12x) | 1858±0%  (2.87x) |
| dispatch | 485±0%  (1.00x) | 652±0%  (1.00x) | 938±0%  (1.03x) | 1073±0%  (1.48x) | 1338±0%  (2.12x) | 1859±0%  (2.87x) |

### dim = col

| variant | 1t | 2t | 4t | 8t | 16t | 32t |
|---|---|---|---|---|---|---|
| helper | 383±0% | 472±0% | 641±0% | 978±0% | 1629±0% | 2962±0% |
| fast | 773±0%  (0.50x) | 793±0%  (0.60x) | 819±1%  (0.78x) | 951±0%  (1.03x) | 1200±0%  (1.36x) | 1731±0%  (1.71x) |
| dispatch | 386±0%  (0.99x) | 472±0%  (1.00x) | 640±0%  (1.00x) | 944±0%  (1.04x) | 1200±0%  (1.36x) | 1724±0%  (1.72x) |

### dim = scalar

| variant | 1t | 2t | 4t | 8t | 16t | 32t |
|---|---|---|---|---|---|---|
| helper | 474±0% | 648±0% | 1004±0% | 1696±0% | 3076±0% | 5850±0% |
| fast | 1031±0%  (0.46x) | 1066±1%  (0.61x) | 1073±0%  (0.94x) | 1214±0%  (1.40x) | 1472±0%  (2.09x) | 1990±0%  (2.94x) |
| dispatch | 465±0%  (1.02x) | 656±0%  (0.99x) | 1003±0%  (1.00x) | 1209±0%  (1.40x) | 1465±0%  (2.10x) | 1992±0%  (2.94x) |

## Accuracy — error vs fp64 mean  (cell = max_abs \| max ULP_bf16)

### dim = row

| variant.accum | 1t | 2t | 4t | 8t | 16t | 32t |
|---|---|---|---|---|---|---|
| helper.fp32 | 3.2e-04 \| 0.2u | 2.8e-04 \| 0.1u | 2.2e-04 \| 0.1u | 1.3e-04 \| 0.0u | 9.3e-05 \| 0.0u | 5.9e-05 \| 0.0u |
| fast.fp32 | 3.2e-04 \| 0.2u | 2.8e-04 \| 0.1u | 2.1e-04 \| 0.1u | 1.4e-04 \| 0.1u | 9.5e-05 \| 0.0u | 5.9e-05 \| 0.0u |
| dispatch.fp32 | 3.2e-04 \| 0.2u | 2.8e-04 \| 0.1u | 2.1e-04 \| 0.1u | 1.4e-04 \| 0.1u | 9.5e-05 \| 0.0u | 5.9e-05 \| 0.0u |
| helper.bf16 | 2.3e-03 \| 0.9u | 2.7e-03 \| 0.8u | 3.0e-03 \| 1.0u | 5.6e-03 \| 1.6u | 7.9e-03 \| 2.7u | 1.1e-02 \| 5.8u |
| fast.bf16 | 3.7e-03 \| 1.0u | 3.0e-03 \| 0.8u | 3.3e-03 \| 0.8u | 2.5e-03 \| 0.6u | 2.6e-03 \| 0.7u | 2.0e-03 \| 0.8u |
| dispatch.bf16 | 2.3e-03 \| 0.9u | 2.7e-03 \| 0.8u | 3.3e-03 \| 0.8u | 2.5e-03 \| 0.6u | 2.6e-03 \| 0.7u | 2.0e-03 \| 0.8u |

### dim = col

| variant.accum | 1t | 2t | 4t | 8t | 16t | 32t |
|---|---|---|---|---|---|---|
| helper.fp32 | 4.7e-04 \| 0.1u | 2.3e-04 \| 0.1u | 1.7e-04 \| 0.1u | 1.4e-04 \| 0.1u | 8.5e-05 \| 0.0u | 6.1e-05 \| 0.0u |
| fast.fp32 | 4.7e-04 \| 0.1u | 2.4e-04 \| 0.1u | 1.7e-04 \| 0.1u | 1.4e-04 \| 0.1u | 8.7e-05 \| 0.0u | 6.4e-05 \| 0.0u |
| dispatch.fp32 | 4.7e-04 \| 0.1u | 2.3e-04 \| 0.1u | 1.7e-04 \| 0.1u | 1.4e-04 \| 0.1u | 8.7e-05 \| 0.0u | 6.4e-05 \| 0.0u |
| helper.bf16 | 3.2e-03 \| 1.0u | 3.4e-03 \| 1.0u | 5.6e-03 \| 2.9u | 5.6e-03 \| 2.1u | 8.6e-03 \| 4.4u | 8.6e-03 \| 4.4u |
| fast.bf16 | 3.4e-03 \| 1.0u | 3.7e-03 \| 1.0u | 3.2e-03 \| 0.8u | 3.1e-03 \| 0.8u | 2.7e-03 \| 0.8u | 2.6e-03 \| 0.8u |
| dispatch.bf16 | 3.2e-03 \| 1.0u | 3.4e-03 \| 1.0u | 5.6e-03 \| 2.9u | 3.1e-03 \| 0.8u | 2.7e-03 \| 0.8u | 2.6e-03 \| 0.8u |

### dim = scalar

| variant.accum | 1t | 2t | 4t | 8t | 16t | 32t |
|---|---|---|---|---|---|---|
| helper.fp32 | 1.4e-03 \| 0.4u | 1.7e-03 \| 0.4u | 1.4e-03 \| 0.4u | 1.4e-03 \| 0.3u | 1.4e-03 \| 0.4u | 1.5e-03 \| 0.4u |
| fast.fp32 | 7.7e-06 \| 0.0u | 1.5e-05 \| 0.0u | 6.3e-06 \| 0.0u | 7.1e-06 \| 0.0u | 7.0e-06 \| 0.0u | 8.3e-06 \| 0.0u |
| dispatch.fp32 | 1.4e-03 \| 0.4u | 1.7e-03 \| 0.4u | 1.4e-03 \| 0.4u | 7.1e-06 \| 0.0u | 7.0e-06 \| 0.0u | 8.3e-06 \| 0.0u |
| helper.bf16 | 4.3e-03 \| 1.1u | 2.5e-03 \| 0.6u | 2.6e-03 \| 0.7u | 3.7e-04 \| 0.1u | 8.1e-04 \| 0.2u | 2.4e-03 \| 0.6u |
| fast.bf16 | 3.5e-03 \| 0.9u | 1.4e-03 \| 0.4u | 1.3e-03 \| 0.3u | 3.7e-04 \| 0.1u | 8.1e-04 \| 0.2u | 4.4e-04 \| 0.1u |
| dispatch.bf16 | 4.3e-03 \| 1.1u | 2.5e-03 \| 0.6u | 2.6e-03 \| 0.7u | 3.7e-04 \| 0.1u | 8.1e-04 \| 0.2u | 4.4e-04 \| 0.1u |

Notes: the fast path's crossover is DIM-DEPENDENT (`dispatch` thresholds in the code of this run: row=4, col=8, scalar=8 tiles; the code now uses WH B0 row/col/scalar 8/8/8 and BH 16/8/8 tiles, from the regime and Blackhole p150b sections below) — the FPU REDUCE_COL datapath is cheaper than REDUCE_ROW, so col needs more tiles and wins less (max ~1.7x vs ~2.9x for row/scalar). `dispatch` falls back to the library below the threshold, so it is never slower. It generalizes to all three dims (SFPU `sfpu_reduce` does REDUCE_ROW/COL; scalar is ROW then COL). Accuracy: fast ~= helper in fp32 and MORE accurate in bf16 (SFPU collapses columns in fp32 before one rounding); on **scalar** fast multiplies by 1/N once vs the library's AVG-scalar 1/sqrt(N)-twice, so it is ~100x more accurate in fp32.

## Regime measurements (Wormhole B0 n150)
Source: `test_reduce_accumulate_regimes` and a `test_reduce_accumulate_device_perf` sweep (`RA_ACCUMS=fp32`, 10 trials), single Tensix core, bf16 in, fp32 accumulation, 200 kernel iters. Median ns per reduce (min-max over 11 trials for the regime test); box = reservation n150.

| dim | tiles | helper | fast | dispatch | fast/helper speedup |
|---|---:|---:|---:|---:|---:|
| row | 1 | 472 | 937 | 472 | 0.50x |
| row | 2 | 583 | 917 | 584 | 0.64x |
| row | 4 | 788 | 922 | 945 | 0.85x |
| row | 8 | 1188 | 1077 | 1077 | 1.10x |
| row | 16 | 2012 | 1337 | 1332 | 1.51x |
| row | 32 | 3650 | 1862 | 1868 | 1.96x |
| col | 1 | 409 | 800 | 409 | 0.51x |
| col | 2 | 490 | 807 | 490 | 0.61x |
| col | 4 | 650 | 807 | 661 | 0.81x |
| col | 8 | 994 | 945 | 945 | 1.05x |
| col | 16 | 1652 | 1207 | 1216 | 1.37x |
| col | 32 | 2980 | 1746 | 1743 | 1.71x |
| scalar | 1 | 491 | 1079 | 498 | 0.46x |
| scalar | 2 | 673 | 1049 | 673 | 0.64x |
| scalar | 4 | 1017 | 1077 | 1012 | 0.94x |
| scalar | 8 | 1712 | 1220 | 1208 | 1.40x |
| scalar | 16 | 3096 | 1467 | 1469 | 2.11x |
| scalar | 32 | 5862 | 2008 | 1998 | 2.92x |

Three runs of the regime test gave identical speedups to +-0.01x: row32 1.96/1.96/1.96, col32 1.72/1.72/1.72, scalar32 2.93/2.93/2.93, row1 0.50/0.50/0.50, row4 0.83/0.83/0.83, col4 0.81/0.81/0.81, scalar4 0.95/0.95/0.95.
Differences from the table at the top of this file: the `helper` row numbers are ~30% lower now (row 32t 3650 vs 5328 ns), so the row win is 1.96x not 2.87x and the row crossover is 8 tiles, not 4. `dispatch` row at 4 tiles is 0.83x (this run's code still used the old row=4 threshold; it is now row=8 on WH B0). col and scalar match the old table.

## Blackhole p150b 11x10 — bh-50-special-adamjanovic-for-reservation-188663

| stamp | value |
|---|---|
| arch / board | Blackhole p150b, compute grid 11×10 = 110 Tensix cores (card 5, fw 19.7.0), AICLK 1350 MHz (this test uses 1 Tensix core) |
| build | Release, with the arch-agnostic regimes tests |
| metric / method | same as the blocks above: `test_reduce_accumulate_device_perf` (N=5 median, kernel-iters 200, bf16 in, fp32 out, HiFi4; perf at accum=fp32) and `test_reduce_accumulate_regimes` (11 interleaved trials, median, min-max; 3 passes) |

### Sweep (`test_reduce_accumulate_device_perf`) — median ns per reduce; speedup vs helper; `dispatch` uses the BH thresholds in the code, row=16, col=8, scalar=8

#### dim = row

| variant | 1t | 2t | 4t | 8t | 16t | 32t |
|---|---|---|---|---|---|---|
| helper | 230±0% | 271±0% | 347±0% | 490±0% | 780±0% | 1361±0% |
| fast | 462±0%  (0.50x) | 454±0%  (0.60x) | 469±0%  (0.74x) | 510±0%  (0.96x) | 581±0%  (1.34x) | 723±0%  (1.88x) |
| dispatch | 230±0%  (1.00x) | 271±0%  (1.00x) | 347±0%  (1.00x) | 490±0%  (1.00x) | 581±0%  (1.34x) | 723±0%  (1.88x) |

#### dim = col

| variant | 1t | 2t | 4t | 8t | 16t | 32t |
|---|---|---|---|---|---|---|
| helper | 230±0% | 295±0% | 421±0% | 664±0% | 1154±0% | 2134±0% |
| fast | 423±0%  (0.54x) | 414±0%  (0.71x) | 429±0%  (0.98x) | 471±0%  (1.41x) | 542±0%  (2.13x) | 684±0%  (3.12x) |
| dispatch | 230±0%  (1.00x) | 295±0%  (1.00x) | 421±0%  (1.00x) | 471±0%  (1.41x) | 542±0%  (2.13x) | 684±0%  (3.12x) |

#### dim = scalar

| variant | 1t | 2t | 4t | 8t | 16t | 32t |
|---|---|---|---|---|---|---|
| helper | 275±0% | 374±0% | 566±0% | 951±0% | 1721±0% | 3262±0% |
| fast | 535±0%  (0.51x) | 524±0%  (0.71x) | 543±0%  (1.04x) | 583±0%  (1.63x) | 655±0%  (2.63x) | 797±0%  (4.09x) |
| dispatch | 275±0%  (1.00x) | 374±0%  (1.00x) | 566±0%  (1.00x) | 583±0%  (1.63x) | 655±0%  (2.63x) | 797±0%  (4.09x) |

### Accuracy — error vs fp64 mean  (cell = max_abs \| max ULP_bf16)

#### dim = row

| variant.accum | 1t | 2t | 4t | 8t | 16t | 32t |
|---|---|---|---|---|---|---|
| helper.fp32 | 3.2e-04 \| 0.2u | 2.8e-04 \| 0.1u | 2.2e-04 \| 0.1u | 1.3e-04 \| 0.0u | 9.3e-05 \| 0.0u | 5.9e-05 \| 0.0u |
| fast.fp32 | 3.2e-04 \| 0.2u | 2.8e-04 \| 0.1u | 2.1e-04 \| 0.1u | 1.4e-04 \| 0.1u | 9.5e-05 \| 0.0u | 5.9e-05 \| 0.0u |
| dispatch.fp32 | 3.2e-04 \| 0.2u | 2.8e-04 \| 0.1u | 2.2e-04 \| 0.1u | 1.3e-04 \| 0.0u | 9.5e-05 \| 0.0u | 5.9e-05 \| 0.0u |
| helper.bf16 | 3.8e-03 \| 1.2u | 2.7e-03 \| 0.9u | 3.0e-03 \| 1.0u | 5.6e-03 \| 1.6u | 7.9e-03 \| 2.7u | 1.1e-02 \| 5.8u |
| fast.bf16 | 3.7e-03 \| 1.0u | 3.0e-03 \| 0.8u | 3.3e-03 \| 0.8u | 2.5e-03 \| 0.6u | 2.6e-03 \| 0.7u | 2.0e-03 \| 0.8u |
| dispatch.bf16 | 3.8e-03 \| 1.2u | 2.7e-03 \| 0.9u | 3.0e-03 \| 1.0u | 5.6e-03 \| 1.6u | 2.6e-03 \| 0.7u | 2.0e-03 \| 0.8u |

#### dim = col

| variant.accum | 1t | 2t | 4t | 8t | 16t | 32t |
|---|---|---|---|---|---|---|
| helper.fp32 | 4.7e-04 \| 0.1u | 2.3e-04 \| 0.1u | 1.7e-04 \| 0.1u | 1.4e-04 \| 0.1u | 8.5e-05 \| 0.0u | 6.1e-05 \| 0.0u |
| fast.fp32 | 4.7e-04 \| 0.1u | 2.4e-04 \| 0.1u | 1.7e-04 \| 0.1u | 1.4e-04 \| 0.1u | 8.7e-05 \| 0.0u | 6.4e-05 \| 0.0u |
| dispatch.fp32 | 4.7e-04 \| 0.1u | 2.3e-04 \| 0.1u | 1.7e-04 \| 0.1u | 1.4e-04 \| 0.1u | 8.7e-05 \| 0.0u | 6.4e-05 \| 0.0u |
| helper.bf16 | 3.2e-03 \| 1.0u | 3.4e-03 \| 1.0u | 5.6e-03 \| 2.9u | 5.6e-03 \| 2.1u | 8.6e-03 \| 4.4u | 8.6e-03 \| 4.4u |
| fast.bf16 | 3.4e-03 \| 1.0u | 3.7e-03 \| 1.0u | 3.2e-03 \| 0.8u | 3.1e-03 \| 0.8u | 2.7e-03 \| 0.8u | 2.6e-03 \| 0.8u |
| dispatch.bf16 | 3.2e-03 \| 1.0u | 3.4e-03 \| 1.0u | 5.6e-03 \| 2.9u | 3.1e-03 \| 0.8u | 2.7e-03 \| 0.8u | 2.6e-03 \| 0.8u |

#### dim = scalar

| variant.accum | 1t | 2t | 4t | 8t | 16t | 32t |
|---|---|---|---|---|---|---|
| helper.fp32 | 3.5e-04 \| 0.1u | 4.1e-04 \| 0.1u | 3.7e-04 \| 0.1u | 4.1e-04 \| 0.1u | 3.8e-04 \| 0.1u | 4.3e-04 \| 0.1u |
| fast.fp32 | 7.7e-06 \| 0.0u | 1.5e-05 \| 0.0u | 6.3e-06 \| 0.0u | 7.1e-06 \| 0.0u | 7.0e-06 \| 0.0u | 8.3e-06 \| 0.0u |
| dispatch.fp32 | 3.5e-04 \| 0.1u | 4.1e-04 \| 0.1u | 3.7e-04 \| 0.1u | 7.1e-06 \| 0.0u | 7.0e-06 \| 0.0u | 8.3e-06 \| 0.0u |
| helper.bf16 | 4.3e-03 \| 1.1u | 2.5e-03 \| 0.6u | 2.6e-03 \| 0.7u | 3.7e-04 \| 0.1u | 8.1e-04 \| 0.2u | 2.4e-03 \| 0.6u |
| fast.bf16 | 3.5e-03 \| 0.9u | 1.4e-03 \| 0.4u | 1.3e-03 \| 0.3u | 3.7e-04 \| 0.1u | 8.1e-04 \| 0.2u | 4.4e-04 \| 0.1u |
| dispatch.bf16 | 4.3e-03 \| 1.1u | 2.5e-03 \| 0.6u | 2.6e-03 \| 0.7u | 3.7e-04 \| 0.1u | 8.1e-04 \| 0.2u | 4.4e-04 \| 0.1u |


### Regimes (`test_reduce_accumulate_regimes` on BH p150b 11x10, 3 passes)

| regime | dim | tiles | helper ns (median, min-max over trials of all passes) | fast ns (median, min-max) | speedup (3 passes) | verdict |
|---|---|---:|---:|---:|---:|---|
| helps_row_32t | row | 32 | 1361 (1361-1363) | 723 (723-726) | 1.88x | helps |
| helps_col_32t | col | 32 | 2134 (2134-2144) | 684 (684-688) | 3.12x | helps |
| helps_scalar_32t | scalar | 32 | 3262 (3262-3263) | 797 (797-797) | 4.09x | helps |
| helps_col_8t | col | 8 | 664 | 471 | 1.41x | sweep only — not a regime — WH 1.05x |
| not_row_1t | row | 1 | 230 (230-230) | 462 (462-462) | 0.50x | does_not_help |
| not_row_4t | row | 4 | 347 (347-349) | 469 (469-472) | 0.74x | does_not_help |
| not_row_8t | row | 8 | 490 | 510 | 0.96x | sweep only — not a regime — WH 1.10x |
| not_col_4t | col | 4 | 421 (418-421) | 429 (429-434) | 0.98x | does_not_help |
| flat_scalar_4t | scalar | 4 | 566 (566-566) | 543 (542-543) | 1.04x | measure (flat; logged only) |

(helps_col_8t and not_row_8t ns are the device_perf sweep medians.) Every regime's speedup was identical to
±0.001x across the 3 passes.

### Reading it
- Crossovers move per dim: row needs 16 tiles on BH p150b (1.34x; 0.96x at 8) vs 8 on WH B0 n150; col and scalar
  pay from 8 tiles on both, but col much more strongly on BH p150b (1.41x at 8, 3.12x at 32 vs WH 1.05x / 1.71x).
  Scalar at 4 tiles is flat (1.04x), so it is a `measure` regime on BH.
- The WH ordering "REDUCE_COL is the cheaper library datapath" is reversed on BH p150b: library ~36 ns per reduced
  tile for row vs ~61 for col vs ~96 for scalar; `fast` is ~8.4 ns per tile for every dim on top of a ~420-535 ns
  fixed cost (its 1-tile time: row 462, col 423, scalar 535 ns).
- `dispatch` with BH thresholds row=16, col=8, scalar=8 is never slower than `helper` at the measured widths
  (1.00x below the threshold, the `fast` speedup at and above it).
- Accuracy matches the WH B0 n150 tables in fp32 for row/col; scalar helper fp32 error is ~4x lower on BH p150b
  (3.5e-04 – 4.3e-04 vs 1.4e-03 – 1.7e-03), so the scalar fp32 advantage of `fast` is ~50x here, not ~100x. bf16
  accumulation: `fast` still beats `helper` at ≥ 8 tiles (row 32t 2.0e-03 vs 1.1e-02).
